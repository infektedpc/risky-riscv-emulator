//! GDB remote serial protocol stub (Tier 2, Stage 1).
//!
//! Off by default: the CLI enables it with `--gdb-port <port>`
//! (system / kernel mode only). The stub listens on
//! `127.0.0.1:<port>`, accepts one client, and speaks the GDB
//! remote protocol over TCP (the `$payload#<checksum>` framing,
//! `+`/`-` acks, `QStartNoAckMode`, Ctrl-C interrupt).
//!
//! Supported packets (RISC-V rv64, 100 registers: x0-x31, pc,
//! f0-f31, fcsr, plus 34 CSRs — the layout real
//! `gdb-multiarch` expects for riscv64 when no target
//! description is supplied; the stub also answers
//! `qXfer:features:read:target.xml` with the same layout, and
//! serves the included `riscv-64bit-cpu.xml`,
//! `riscv-64bit-fpu.xml`, and `riscv-64bit-csr.xml` files):
//!
//! * `?` — halt reason (`S05`, SIGTRAP).
//! * `qSupported`, `QStartNoAckMode`, `qXfer:features:read:*`.
//! * Unknown packets (`vMustReplyEmpty`, `j*`, anything else
//!   not listed) get an empty reply (`$#00`, "not supported"),
//!   as the remote protocol requires — `E01` is only for a
//!   real failure of a recognised packet.
//! * `qfThreadInfo` / `qsThreadInfo`, `Hc` / `Hg`, `T` — harts
//!   are GDB threads (thread id = hart id + 1; GDB thread 0 is
//!   reserved, so hart 0 is thread 1). `Hc-1` / `Hg-1` mean all.
//! * `g` / `G`, `p` / `P` — register read/write (little-endian
//!   8-byte values, hex-encoded). Registers 66..99 are the CSRs
//!   in [`CSR_REGS`] order (`cycle`, `time`, `instret`,
//!   S CSRs, M CSRs); writes go through the CSR file's WARL /
//!   read-only rules, so writing `misa` or `cycle` is ignored
//!   and reads back the old value. `fflags` / `frm` are not
//!   separate registers — they are the two halves of `fcsr`
//!   (register 65).
//! * `m` / `M` — memory read/write **through Sv39 translation**
//!   (virtual addresses, as the guest sees them), byte by byte
//!   so a read may cross a page boundary.
//! * `X` — binary memory write, same target as `M` but with
//!   GDB's escaped binary payload (`0x7d` + byte^`0x20` escapes
//!   `$`, `#`, `}`, and `0x7d` itself). Added in Tier 2 Stage 3;
//!   the packet reader carries raw bytes for this packet so
//!   non-UTF-8 data is not mangled by a lossy string conversion.
//! * `c` / `s` / `vCont` — continue (all harts, round-robin,
//!   exactly the sequential runner's interleaving) and
//!   single-step (current hart only). `c` / `s` / `vCont;c` /
//!   `vCont;s` accept an optional thread (`c:2`, `vCont;s:1`);
//!   `vCont` also answers `t` (stop — a no-op while already
//!   stopped, this is all-stop mode) and returns `E01` for
//!   range stepping (`r`, not implemented). A continue stops on
//!   a breakpoint, a watchpoint, a Ctrl-C, a guest halt/failure,
//!   or the step budget.
//! * `Z0` / `z0`, `Z1` / `z1` — software breakpoints. They are
//!   **not** patched into guest memory (no `ebreak` overwrite, no
//!   restore dance): the stub records the address and stops the
//!   run when a hart's pc lands on it. That keeps a breakpoint
//!   invisible to the guest and correct across the decode cache.
//! * `Z2` / `z2` — hardware breakpoints: same pc-checked
//!   behaviour as `Z0`/`Z1` (there is no breakpoint unit in
//!   the CPU; from GDB's side the stop is identical — the
//!   guest stops with pc on the address). Added in Stage 7.
//! * `Z3` / `z3`, `Z4` / `z4` — read / write watchpoints
//!   (Stage 7): installed in the CPU's memory-access path
//!   (the translating bus checks every successful data
//!   load/store against them), not by pc-checking. A hit
//!   stops the guest after the triggering instruction has
//!   retired (pc points at the next instruction) with the
//!   correct stop reason (`T05rwatch:<addr>` /
//!   `T05watch:<addr>`). The stub's own `m` / `M` / `X`
//!   accesses do not trip a watchpoint; a faulting guest
//!   access does not latch a hit; an AMO reports as a read
//!   hit (its read is checked first); a multi-byte or vector
//!   access reports after the whole instruction retires.
//! * `qRcmd` monitor commands (the physical-memory diagnostic):
//!   `phys <addr> <len>` reads **physical** memory (no
//!   translation), `pte <va>` / `walk <va>` prints the Sv39
//!   PTE chain for a VA, `satp` prints the current hart's satp,
//!   `info` prints hart count + pcs, `watch` lists the
//!   installed breakpoints and watchpoints, `help` lists them.
//!   This is the diagnostic the Linux `__delay` stall needs:
//!   attach, `monitor pte 0xffffffff80c02f58`, then
//!   `monitor phys 0x80e02f58 4`.
//! * `k` / `D` — kill / detach: both end the run (the stub does
//!   not keep the guest running headless after detach in this
//!   stage — see the limits below).
//!
//! Limits (Stage 1, as updated in Stages 3 and 7):
//! single-threaded only — `--parallel` is ignored with a
//! warning when the stub is on, because the stub steps the
//! harts itself round-robin. No reverse execution, no
//! non-stop mode (`vCont;t` is answered only because the
//! target is already stopped — it is not non-stop), no symbol
//! lookup (`qSymbol` is answered `OK` and ignored), no
//! detach-keep-running from the client side. The host can
//! detach its own stub via `serve_interruptible` (GUI stage
//! 4): the guest state survives and the GUI resumes control.
//! The stub binds loopback only; do not
//! expose the port beyond the machine running the emulator.

use std::collections::{HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use rv_core::{
    PteWalk, Watchpoint, WatchpointHit, WatchpointKind, CSR_CYCLE, CSR_INSTRET, CSR_MARCHID,
    CSR_MCAUSE, CSR_MCOUNTEREN, CSR_MCOUNTINHIBIT, CSR_MEDELEG, CSR_MENVCFG, CSR_MEPC, CSR_MHARTID,
    CSR_MIDELEG, CSR_MIE, CSR_MIMPID, CSR_MIP, CSR_MISA, CSR_MSCRATCH, CSR_MSTATUS, CSR_MTVAL,
    CSR_MTVEC, CSR_MVENDORID, CSR_SATP, CSR_SCAUSE, CSR_SCOUNTEREN, CSR_SCOUNTOVF, CSR_SENVCFG,
    CSR_SEPC, CSR_SIE, CSR_SIP, CSR_SSCRATCH, CSR_SSTATUS, CSR_STIMECMP, CSR_STVAL, CSR_STVEC,
    CSR_TIME,
};

use crate::system::{SystemOutcome, SystemRunResult};

/// Register count in the `g` packet: 32 GPRs + pc + 32 FP regs
/// + fcsr + the CSRs in [`CSR_REGS`].
pub const GDB_REG_COUNT: usize = GDB_REG_CSR_BASE + CSR_REGS.len();
/// Index of `pc` in the register list.
pub const GDB_REG_PC: usize = 32;
/// Index of `fcsr` in the register list.
pub const GDB_REG_FCSR: usize = 65;
/// First CSR register number in the `g` packet (see [`CSR_REGS`]).
pub const GDB_REG_CSR_BASE: usize = 66;

/// The CSRs exposed to GDB as registers 66..99, in this order:
/// the live counters, then the S CSRs, then the M CSRs. Each
/// entry is (GDB name, CSR address). `fflags` / `frm` are not
/// listed — they are the halves of `fcsr` (register 65). Vector
/// CSRs (`vstart`/`vl`/`vtype`/…) and the VS/HS CSRs are not
/// exposed in this stage: GDB's CSR feature is a flat list and
/// the guest-visible VS values are the same storage the S CSRs
/// already show when virtualized.
pub const CSR_REGS: &[(&str, u16)] = &[
    ("cycle", CSR_CYCLE),
    ("time", CSR_TIME),
    ("instret", CSR_INSTRET),
    ("sstatus", CSR_SSTATUS),
    ("sie", CSR_SIE),
    ("stvec", CSR_STVEC),
    ("scounteren", CSR_SCOUNTEREN),
    ("senvcfg", CSR_SENVCFG),
    ("stimecmp", CSR_STIMECMP),
    ("sscratch", CSR_SSCRATCH),
    ("sepc", CSR_SEPC),
    ("scause", CSR_SCAUSE),
    ("stval", CSR_STVAL),
    ("sip", CSR_SIP),
    ("satp", CSR_SATP),
    ("scountovf", CSR_SCOUNTOVF),
    ("mstatus", CSR_MSTATUS),
    ("misa", CSR_MISA),
    ("medeleg", CSR_MEDELEG),
    ("mideleg", CSR_MIDELEG),
    ("mie", CSR_MIE),
    ("mtvec", CSR_MTVEC),
    ("mcounteren", CSR_MCOUNTEREN),
    ("menvcfg", CSR_MENVCFG),
    ("mcountinhibit", CSR_MCOUNTINHIBIT),
    ("mscratch", CSR_MSCRATCH),
    ("mepc", CSR_MEPC),
    ("mcause", CSR_MCAUSE),
    ("mtval", CSR_MTVAL),
    ("mip", CSR_MIP),
    ("mvendorid", CSR_MVENDORID),
    ("marchid", CSR_MARCHID),
    ("mimpid", CSR_MIMPID),
    ("mhartid", CSR_MHARTID),
];

/// The CSR feature XML, built from [`CSR_REGS`] so the file
/// and the `g` layout cannot drift apart. Served for
/// `qXfer:features:read:riscv-64bit-csr.xml`.
pub fn csr_xml() -> String {
    let mut s = String::from(
        "<?xml version=\"1.0\"?>\n<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n<feature name=\"org.gnu.gdb.riscv.csr\">\n",
    );
    for (i, (name, _)) in CSR_REGS.iter().enumerate() {
        s.push_str(&format!(
            "<reg name=\"{name}\" bitsize=\"64\" type=\"int\" regnum=\"{}\"/>\n",
            GDB_REG_CSR_BASE + i
        ));
    }
    s.push_str("</feature>\n");
    s
}

/// Minimal riscv64 target description, matching the `g` layout
/// above. Sent for `qXfer:features:read:target.xml`; it
/// includes the cpu / fpu / csr feature files below, which
/// GDB fetches with separate `qXfer:features:read:` requests.
pub const TARGET_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0" xmlns:xi="http://www.w3.org/2001/XInclude">
<architecture>riscv:rv64</architecture>
<xi:include href="riscv-64bit-cpu.xml"/>
<xi:include href="riscv-64bit-fpu.xml"/>
<xi:include href="riscv-64bit-csr.xml"/>
</target>"#;

/// The CPU feature file (`riscv-64bit-cpu.xml`): x0-x31 + pc.
pub const CPU_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.riscv.cpu">
<reg name="x0" bitsize="64" type="code_ptr" regnum="0"/>
<reg name="x1" bitsize="64" type="code_ptr" regnum="1"/>
<reg name="x2" bitsize="64" type="data_ptr" regnum="2"/>
<reg name="x3" bitsize="64" type="code_ptr" regnum="3"/>
<reg name="x4" bitsize="64" type="code_ptr" regnum="4"/>
<reg name="x5" bitsize="64" type="code_ptr" regnum="5"/>
<reg name="x6" bitsize="64" type="code_ptr" regnum="6"/>
<reg name="x7" bitsize="64" type="code_ptr" regnum="7"/>
<reg name="x8" bitsize="64" type="code_ptr" regnum="8"/>
<reg name="x9" bitsize="64" type="code_ptr" regnum="9"/>
<reg name="x10" bitsize="64" type="code_ptr" regnum="10"/>
<reg name="x11" bitsize="64" type="code_ptr" regnum="11"/>
<reg name="x12" bitsize="64" type="code_ptr" regnum="12"/>
<reg name="x13" bitsize="64" type="code_ptr" regnum="13"/>
<reg name="x14" bitsize="64" type="code_ptr" regnum="14"/>
<reg name="x15" bitsize="64" type="code_ptr" regnum="15"/>
<reg name="x16" bitsize="64" type="code_ptr" regnum="16"/>
<reg name="x17" bitsize="64" type="code_ptr" regnum="17"/>
<reg name="x18" bitsize="64" type="code_ptr" regnum="18"/>
<reg name="x19" bitsize="64" type="code_ptr" regnum="19"/>
<reg name="x20" bitsize="64" type="code_ptr" regnum="20"/>
<reg name="x21" bitsize="64" type="code_ptr" regnum="21"/>
<reg name="x22" bitsize="64" type="code_ptr" regnum="22"/>
<reg name="x23" bitsize="64" type="code_ptr" regnum="23"/>
<reg name="x24" bitsize="64" type="code_ptr" regnum="24"/>
<reg name="x25" bitsize="64" type="code_ptr" regnum="25"/>
<reg name="x26" bitsize="64" type="code_ptr" regnum="26"/>
<reg name="x27" bitsize="64" type="code_ptr" regnum="27"/>
<reg name="x28" bitsize="64" type="code_ptr" regnum="28"/>
<reg name="x29" bitsize="64" type="code_ptr" regnum="29"/>
<reg name="x30" bitsize="64" type="code_ptr" regnum="30"/>
<reg name="x31" bitsize="64" type="code_ptr" regnum="31"/>
<reg name="pc" bitsize="64" type="code_ptr" regnum="32"/>
</feature>
"#;

/// The FPU feature file (`riscv-64bit-fpu.xml`): f0-f31 + fcsr.
pub const FPU_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.riscv.fpu">
<reg name="f0" bitsize="64" type="ieee_double" regnum="33"/>
<reg name="f1" bitsize="64" type="ieee_double" regnum="34"/>
<reg name="f2" bitsize="64" type="ieee_double" regnum="35"/>
<reg name="f3" bitsize="64" type="ieee_double" regnum="36"/>
<reg name="f4" bitsize="64" type="ieee_double" regnum="37"/>
<reg name="f5" bitsize="64" type="ieee_double" regnum="38"/>
<reg name="f6" bitsize="64" type="ieee_double" regnum="39"/>
<reg name="f7" bitsize="64" type="ieee_double" regnum="40"/>
<reg name="f8" bitsize="64" type="ieee_double" regnum="41"/>
<reg name="f9" bitsize="64" type="ieee_double" regnum="42"/>
<reg name="f10" bitsize="64" type="ieee_double" regnum="43"/>
<reg name="f11" bitsize="64" type="ieee_double" regnum="44"/>
<reg name="f12" bitsize="64" type="ieee_double" regnum="45"/>
<reg name="f13" bitsize="64" type="ieee_double" regnum="46"/>
<reg name="f14" bitsize="64" type="ieee_double" regnum="47"/>
<reg name="f15" bitsize="64" type="ieee_double" regnum="48"/>
<reg name="f16" bitsize="64" type="ieee_double" regnum="49"/>
<reg name="f17" bitsize="64" type="ieee_double" regnum="50"/>
<reg name="f18" bitsize="64" type="ieee_double" regnum="51"/>
<reg name="f19" bitsize="64" type="ieee_double" regnum="52"/>
<reg name="f20" bitsize="64" type="ieee_double" regnum="53"/>
<reg name="f21" bitsize="64" type="ieee_double" regnum="54"/>
<reg name="f22" bitsize="64" type="ieee_double" regnum="55"/>
<reg name="f23" bitsize="64" type="ieee_double" regnum="56"/>
<reg name="f24" bitsize="64" type="ieee_double" regnum="57"/>
<reg name="f25" bitsize="64" type="ieee_double" regnum="58"/>
<reg name="f26" bitsize="64" type="ieee_double" regnum="59"/>
<reg name="f27" bitsize="64" type="ieee_double" regnum="60"/>
<reg name="f28" bitsize="64" type="ieee_double" regnum="61"/>
<reg name="f29" bitsize="64" type="ieee_double" regnum="62"/>
<reg name="f30" bitsize="64" type="ieee_double" regnum="63"/>
<reg name="f31" bitsize="64" type="ieee_double" regnum="64"/>
<reg name="fcsr" bitsize="64" type="int" regnum="65"/>
</feature>
"#;

/// The emulator surface the stub needs. Implemented for
/// [`crate::system::SystemEmulator`]; the protocol tests use a
/// fake target instead, so the framing and the machine stay
/// independently testable.
pub trait GdbTarget {
    /// Number of harts (GDB threads).
    fn hart_count(&self) -> usize;
    /// All 66 registers of `hart`, in `g`-packet order.
    fn regs(&self, hart: usize) -> Option<Vec<u64>>;
    /// Write one register; false when the number is out of range.
    fn set_reg(&mut self, hart: usize, n: usize, value: u64) -> bool;
    /// Read `len` bytes at virtual `addr` (Sv39 translation).
    fn read_va(&mut self, hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String>;
    /// Write bytes at virtual `addr` (Sv39 translation).
    fn write_va(&mut self, hart: usize, addr: u64, data: &[u8]) -> Result<(), String>;
    /// Read `len` bytes at physical `addr` (no translation).
    fn read_pa(&mut self, hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String>;
    /// Write bytes at physical `addr` (no translation).
    fn write_pa(&mut self, hart: usize, addr: u64, data: &[u8]) -> Result<(), String>;
    /// Read-only Sv39 walk for `va` on `hart`.
    fn walk_pte(&mut self, hart: usize, va: u64) -> PteWalk;
    /// Current `satp` of `hart`.
    fn satp(&self, hart: usize) -> u64;
    /// Current pc of `hart`.
    fn pc(&self, hart: usize) -> u64;
    /// One round-robin round over all started harts. Returns
    /// (`Some(outcome)`, retired) when the run ended (halt /
    /// failure), else (`None`, retired this round).
    fn step_round(&mut self) -> (Option<SystemOutcome>, u64);
    /// Step `hart` once (blocks off, so exactly one instruction).
    /// Returns (`Some(outcome)`, retired) when the run ended.
    fn step_single(&mut self, hart: usize, blocks: bool) -> (Option<SystemOutcome>, u64);
    /// `Some(hart)` when a hart's pc is in `breakpoints`.
    fn breakpoint_hit(&self, breakpoints: &HashSet<u64>) -> Option<usize>;
    /// Install `wps` as this target's watchpoints (Stage 7,
    /// Z3/Z4) on every hart's memory-access path. Replaces any
    /// previous set and clears a latched hit.
    fn set_watchpoints(&mut self, _wps: &[Watchpoint]) {}
    /// `Some((hart, hit))` when a hart's last data access hit
    /// an installed watchpoint, else `None`.
    fn watch_hit(&self) -> Option<(usize, WatchpointHit)> {
        None
    }
}

/// GDB packet checksum: sum of the payload bytes mod 256.
pub fn packet_checksum(payload: &[u8]) -> u8 {
    payload.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

/// Encode `payload` as one `$...#xx` packet (no ack handling).
pub fn encode_packet(payload: &str) -> Vec<u8> {
    encode_packet_bytes(payload.as_bytes())
}

/// Encode raw `payload` bytes as one `$...#xx` packet (no ack
/// handling). Needed for binary packets such as `X`, whose
/// payload is not valid UTF-8.
pub fn encode_packet_bytes(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.push(b'$');
    out.extend_from_slice(payload);
    out.push(b'#');
    let sum = packet_checksum(payload);
    out.extend_from_slice(format!("{sum:02x}").as_bytes());
    out
}

/// Unescape a GDB binary payload: `0x7d` followed by a byte
/// means that byte XOR `0x20`. Returns `None` on a trailing
/// escape with no following byte.
pub fn unescape_binary(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    let mut it = data.iter();
    while let Some(&b) = it.next() {
        if b == 0x7d {
            let escaped = *it.next()?;
            out.push(escaped ^ 0x20);
        } else {
            out.push(b);
        }
    }
    Some(out)
}

/// Escape binary data the way GDB does for `X` packets: `$`,
/// `#`, `}`, and `0x7d` itself are sent as `0x7d` followed by
/// the byte XOR `0x20`.
pub fn escape_binary(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for &b in data {
        if b == b'$' || b == b'#' || b == b'}' || b == 0x7d {
            out.push(0x7d);
            out.push(b ^ 0x20);
        } else {
            out.push(b);
        }
    }
    out
}

/// Hex-encode bytes (lowercase, as GDB expects).
pub fn hex_encode(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for &b in data {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Hex-decode; `None` on odd length or a non-hex digit.
pub fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(s.len() / 2);
    for pair in bytes.chunks(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

/// Parse a hex `u64` (no `0x` prefix); `None` on bad input.
pub fn parse_hex_u64(s: &str) -> Option<u64> {
    if s.is_empty() || s.len() > 16 {
        return None;
    }
    u64::from_str_radix(s, 16).ok()
}

/// Encode the registers as one `g`-packet payload: each
/// register little-endian, 8 bytes. `fcsr` is declared 64-bit
/// in the target description (it is architecturally 32-bit,
/// upper bits zero) so the `g` total matches the 8-bytes-per
/// register layout: gdb-multiarch rejects the reply outright
/// when the totals differ (it expected 796 bytes with a
/// 32-bit `fcsr` against the 800 the stub sends).
pub fn regs_to_hex(regs: &[u64]) -> String {
    let mut out = String::with_capacity(regs.len() * 16);
    for &r in regs {
        out.push_str(&hex_encode(&r.to_le_bytes()));
    }
    out
}

/// Decode a `G`-packet payload into registers; `None` when the
/// length is not exactly 66 registers.
pub fn regs_from_hex(payload: &str) -> Option<Vec<u64>> {
    let bytes = hex_decode(payload)?;
    if bytes.len() != GDB_REG_COUNT * 8 {
        return None;
    }
    let mut regs = Vec::with_capacity(GDB_REG_COUNT);
    for chunk in bytes.chunks(8) {
        regs.push(u64::from_le_bytes(chunk.try_into().ok()?));
    }
    Some(regs)
}

/// Format a [`PteWalk`] the way `monitor pte` prints it: one
/// line per level plus the result.
pub fn format_pte_walk(walk: &PteWalk) -> String {
    let mut out = String::new();
    out.push_str(&format!("va {:#x} satp {:#x}\n", walk.va, walk.satp));
    if walk.bare {
        out.push_str("translation off (Bare/M-mode): VA is physical\n");
    }
    for step in &walk.steps {
        out.push_str(&format!(
            "level {} pte@{:#x} = {:#018x} vpn {}\n",
            step.level, step.pte_addr, step.pte, step.vpn
        ));
    }
    match walk.pa {
        Some(pa) => out.push_str(&format!("pa {:#x}\n", pa)),
        None => out.push_str(&format!(
            "fault: {}\n",
            walk.fault.as_deref().unwrap_or("unknown")
        )),
    }
    out
}

/// What [`GdbServer::read_packet_timeout`] returned.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Incoming {
    /// A complete packet payload, as raw bytes. Text packets
    /// are UTF-8; binary packets (`X`) are not, so the payload
    /// must not go through a lossy string conversion here.
    Packet(Vec<u8>),
    /// A Ctrl-C byte (0x03) arrived outside a packet.
    Interrupt,
    /// The client closed the connection.
    Closed,
    /// No packet arrived within the read timeout (only from
    /// the interruptible serve loop, which polls a host
    /// detach flag between packets).
    Timeout,
}

/// The stub server: one accepted TCP connection plus the
/// breakpoint set and the current thread. Created by
/// [`GdbServer::listen`] (CLI path) or
/// [`GdbServer::from_stream`] (tests).
pub struct GdbServer {
    stream: TcpStream,
    /// Bytes already read from the socket but not yet consumed
    /// by the packet reader (interrupt polls may read ahead).
    pending: VecDeque<u8>,
    /// True after `QStartNoAckMode`: no `+`/`-` acks either way.
    no_ack: bool,
    /// Current thread for `g`/`m`/`s` (hart id).
    current_hart: usize,
    /// Breakpoint addresses (software, pc-checked — see the
    /// module docs).
    breakpoints: HashSet<u64>,
    /// Watchpoints (Stage 7): Z3 read / Z4 write ranges, in
    /// guest virtual addresses, installed in the target's
    /// memory-access path. Z2 hardware breakpoints live in
    /// `breakpoints` above (pc-checked, like Z0/Z1).
    watchpoints: Vec<Watchpoint>,
}

impl GdbServer {
    /// Bind `127.0.0.1:port`, print the wait message, and accept
    /// one client. Port 0 picks an ephemeral port (tests).
    pub fn listen(port: u16) -> std::io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let addr = listener.local_addr()?;
        eprintln!(
            "rv64-emu: GDB stub listening on 127.0.0.1:{} — waiting for a client...",
            addr.port()
        );
        let (stream, peer) = listener.accept()?;
        eprintln!("rv64-emu: GDB client connected from {peer}");
        Ok(Self::from_stream(stream))
    }

    /// Port this server accepted on (ephemeral-port tests).
    pub fn port(&self) -> u16 {
        self.stream.local_addr().map(|a| a.port()).unwrap_or(0)
    }

    pub fn from_stream(stream: TcpStream) -> Self {
        Self {
            stream,
            pending: VecDeque::new(),
            no_ack: false,
            current_hart: 0,
            breakpoints: HashSet::new(),
            watchpoints: Vec::new(),
        }
    }

    /// Read one raw byte, from the pending buffer first.
    /// `timeout` is applied to the socket read (None = block).
    /// `Ok(None)` is EOF; a read timeout is reported as an
    /// error of kind `TimedOut` so the interruptible serve
    /// loop can tell "client quiet" from "client gone".
    fn read_byte(&mut self, timeout: Option<Duration>) -> std::io::Result<Option<u8>> {
        if let Some(b) = self.pending.pop_front() {
            return Ok(Some(b));
        }
        self.stream.set_read_timeout(timeout)?;
        let mut buf = [0u8; 1];
        match self.stream.read(&mut buf) {
            Ok(0) => Ok(None), // EOF
            Ok(_) => Ok(Some(buf[0])),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "gdb read timeout",
            )),
            Err(e) => Err(e),
        }
    }

    /// Read one packet payload. With `timeout`, the wait for
    /// the packet's first byte is bounded and expiry returns
    /// [`Incoming::Timeout`]; once a packet starts, its bytes
    /// are read blocking (a half-sent packet is the client's
    /// to finish). Handles `+`/`-` acks from the client,
    /// checksum failures (NACK + retry), and a Ctrl-C byte
    /// arriving outside a packet.
    fn read_packet_timeout(&mut self, timeout: Option<Duration>) -> std::io::Result<Incoming> {
        loop {
            // Find the start of a packet, skipping acks.
            let b = match self.read_byte(timeout) {
                Ok(Some(b)) => b,
                Ok(None) => return Ok(Incoming::Closed),
                Err(e) if e.kind() == std::io::ErrorKind::TimedOut => return Ok(Incoming::Timeout),
                Err(e) => return Err(e),
            };
            match b {
                0x03 => return Ok(Incoming::Interrupt),
                b'$' => {}
                b'+' | b'-' => continue, // ack of our last packet
                _ => continue,           // stray byte: ignore
            }
            let mut payload = Vec::new();
            loop {
                match self.read_byte(None)? {
                    None => return Ok(Incoming::Closed),
                    Some(b'#') => break,
                    Some(b) => payload.push(b),
                }
            }
            let hi = self.read_byte(None)?.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "packet checksum EOF")
            })?;
            let lo = self.read_byte(None)?.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "packet checksum EOF")
            })?;
            let want = packet_checksum(&payload);
            let got = ((hi as char).to_digit(16).unwrap_or(0) << 4)
                | (lo as char).to_digit(16).unwrap_or(0);
            if got as u8 != want {
                if !self.no_ack {
                    let _ = self.stream.write_all(b"-");
                }
                continue; // client resends
            }
            if !self.no_ack {
                let _ = self.stream.write_all(b"+");
            }
            return Ok(Incoming::Packet(payload));
        }
    }

    /// Send one packet; wait for the client's ack unless
    /// no-ack mode is on (one resend on NACK).
    fn send_packet(&mut self, payload: &str) -> std::io::Result<()> {
        let bytes = encode_packet(payload);
        self.stream.write_all(&bytes)?;
        if self.no_ack {
            return Ok(());
        }
        // The ack is a single byte; give a slow client 5 s.
        self.stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        let mut buf = [0u8; 1];
        match self.stream.read(&mut buf) {
            Ok(1) if buf[0] == b'-' => {
                // NACK: resend once, then stop waiting.
                self.stream.write_all(&bytes)?;
            }
            Ok(_) => {}
            Err(_) => {}
        }
        let _ = self.stream.set_read_timeout(None);
        Ok(())
    }

    /// Non-blocking check for a Ctrl-C (or any client bytes)
    /// during a continue. Bytes read here go into `pending`,
    /// so the next packet read sees them. Returns true when
    /// anything arrived (an interrupt, or a packet to handle).
    fn poll_client(&mut self) -> bool {
        if !self.pending.is_empty() {
            return true;
        }
        let _ = self.stream.set_nonblocking(true);
        let mut buf = [0u8; 256];
        let got = self.stream.read(&mut buf);
        let _ = self.stream.set_nonblocking(false);
        match got {
            Ok(0) => false,
            Ok(n) => {
                self.pending.extend(&buf[..n]);
                true
            }
            Err(_) => false,
        }
    }

    /// Drop Ctrl-C bytes the interrupt poll already consumed
    /// into `pending`. The poll reads the interrupt that stopped
    /// a continue; if the byte stayed queued, the next
    /// the next packet read would report a second, stale interrupt and
    /// answer the client's next packet with a stop reply instead
    /// of an ack (found by the live RustOS proof: the `g` after
    /// a Ctrl-C got `$` where it expected `+`). Only leading
    /// 0x03 bytes are dropped — a `$` packet that arrived during
    /// the run stays queued for the next read.
    fn discard_pending_interrupts(&mut self) {
        while self.pending.front() == Some(&0x03) {
            self.pending.pop_front();
        }
    }

    /// Stop reply for the current hart: `S05` (SIGTRAP).
    fn stop_reply(&self) -> String {
        // GDB thread id = hart + 1 (thread 0 is reserved).
        format!("S05thread:{};", self.current_hart + 1)
    }

    /// Stop reply for a watchpoint hit on `hart`: the reason
    /// names the kind — `watch` for a write (Z4), `rwatch`
    /// for a read (Z3), `awatch` for an access watchpoint —
    /// and the address is the watchpoint's own address.
    fn stop_reply_watch(&self, hart: usize, hit: WatchpointHit) -> String {
        let reason = match hit.kind {
            WatchpointKind::Read => "rwatch",
            WatchpointKind::Write => "watch",
            WatchpointKind::Access => "awatch",
        };
        format!("T05{reason}:{:x};thread:{};", hit.addr, hart + 1)
    }

    /// Handle one `qRcmd` monitor command; returns the text to
    /// send back (hex-encoded by the caller).
    fn monitor<T: GdbTarget>(&mut self, target: &mut T, cmd: &str) -> String {
        let parts: Vec<&str> = cmd.split_whitespace().collect();
        match parts.as_slice() {
            [] => "empty monitor command".to_string(),
            ["help"] => {
                "monitor commands: phys <addr> <len> | pte <va> | walk <va> | satp | info | watch | help"
                    .to_string()
            }
            ["watch"] => {
                let mut out = String::new();
                let mut bps: Vec<u64> = self.breakpoints.iter().copied().collect();
                bps.sort_unstable();
                for addr in bps {
                    out.push_str(&format!("breakpoint {:#x}\n", addr));
                }
                for wp in &self.watchpoints {
                    let kind = match wp.kind {
                        WatchpointKind::Read => "read",
                        WatchpointKind::Write => "write",
                        WatchpointKind::Access => "access",
                    };
                    out.push_str(&format!(
                        "watchpoint {kind} {:#x} len {}\n",
                        wp.addr, wp.len
                    ));
                }
                if out.is_empty() {
                    out.push_str("no breakpoints or watchpoints\n");
                }
                out
            }
            ["satp"] => format!(
                "hart {} satp {:#x}",
                self.current_hart,
                target.satp(self.current_hart)
            ),
            ["info"] => {
                let mut out = format!("harts {}\n", target.hart_count());
                for h in 0..target.hart_count() {
                    out.push_str(&format!("hart {h} pc {:#x}\n", target.pc(h)));
                }
                out
            }
            ["phys", addr, len] => {
                let (Some(addr), Some(len)) = (parse_hex_u64(addr), len.parse::<usize>().ok())
                else {
                    return "usage: phys <hex-addr> <len>".to_string();
                };
                if len > 65536 {
                    return "phys: len > 65536 refused".to_string();
                }
                match target.read_pa(self.current_hart, addr, len) {
                    Ok(bytes) => {
                        format!("phys {:#x} ({} bytes): {}", addr, len, hex_encode(&bytes))
                    }
                    Err(e) => format!("phys read failed: {e}"),
                }
            }
            ["pte", va] | ["walk", va] => {
                let Some(va) = parse_hex_u64(va) else {
                    return "usage: pte <hex-va>".to_string();
                };
                format_pte_walk(&target.walk_pte(self.current_hart, va))
            }
            _ => format!("unknown monitor command: {cmd}"),
        }
    }

    /// Handle one packet that is not continue/step. Returns
    /// `Some(reply)` to send, or `None` when the packet starts
    /// a run (the run loop sends the stop reply itself).
    /// `Run` is returned for continue/step/vCont actions.
    fn handle_query<T: GdbTarget>(
        &mut self,
        target: &mut T,
        packet: &[u8],
    ) -> std::io::Result<QueryAction> {
        let reply = |s: &str| Ok(QueryAction::Reply(s.to_string()));
        // `X` is the one binary packet: handle it from the raw
        // bytes before any lossy UTF-8 conversion, or non-UTF-8
        // data would be mangled.
        if packet.first() == Some(&b'X') {
            return self.binary_write(target, &packet[1..]);
        }
        let packet = String::from_utf8_lossy(packet).into_owned();
        let packet = packet.as_str();
        if packet == "?" {
            return reply(&self.stop_reply());
        }
        if let Some(rest) = packet.strip_prefix("qSupported") {
            let _ = rest;
            return reply("PacketSize=4096;QStartNoAckMode+;QThreadInfo+;vContSupported+;swbreak+;hwbreak+;qXfer:features:read+");
        }
        if packet == "QStartNoAckMode" {
            self.no_ack = true;
            return reply("OK");
        }
        if packet == "!" {
            return reply("OK");
        }
        if let Some(rest) = packet.strip_prefix("qXfer:features:read:") {
            // `file:offset,length` — both HEX, per the remote
            // protocol (gdb sends e.g. `0,1000` for offset 0,
            // length 0x1000). Parsing them as decimal used to
            // return 1000-byte first chunks, and an offset like
            // `3e8` did not parse at all and fell back to 0, so
            // gdb reassembled duplicated chunks and the file
            // parsed as malformed XML. The target description is
            // split into `target.xml` (which includes the three
            // feature files) plus `riscv-64bit-cpu.xml`,
            // `riscv-64bit-fpu.xml`, and `riscv-64bit-csr.xml`
            // (Stage 7). The reply is chunked to the requested
            // length: `m<chunk>` while more follows, `l<chunk>`
            // for the last chunk (or `l` past the end).
            let Some((file, rest)) = rest.split_once(':') else {
                return reply("E01");
            };
            let mut it = rest.split(',');
            let offset: usize = it
                .next()
                .and_then(|s| usize::from_str_radix(s, 16).ok())
                .unwrap_or(0);
            let len: usize = it
                .next()
                .and_then(|s| usize::from_str_radix(s, 16).ok())
                .unwrap_or(4096);
            let content: String = match file {
                "target.xml" => TARGET_XML.to_string(),
                "riscv-64bit-cpu.xml" => CPU_XML.to_string(),
                "riscv-64bit-fpu.xml" => FPU_XML.to_string(),
                "riscv-64bit-csr.xml" => csr_xml(),
                _ => return reply("E01"),
            };
            if offset >= content.len() {
                return reply("l");
            }
            // Saturating: a huge hex length must not overflow
            // the addition (the min clamps it to the file end).
            let end = offset.saturating_add(len).min(content.len());
            let chunk = &content[offset..end];
            if end < content.len() {
                return reply(&format!("m{chunk}"));
            }
            return reply(&format!("l{chunk}"));
        }
        if packet == "qfThreadInfo" {
            let ids: Vec<String> = (1..=target.hart_count())
                .map(|t| format!("{t:x}"))
                .collect();
            return reply(&format!("m{}", ids.join(",")));
        }
        if packet == "qsThreadInfo" {
            return reply("l");
        }
        if packet == "qSymbol::" || packet.starts_with("qSymbol:") {
            return reply("OK");
        }
        if packet == "qOffsets" {
            return reply("Text=0;Data=0;Bss=0");
        }
        if let Some(rest) = packet.strip_prefix("qRcmd,") {
            let cmd = hex_decode(rest).unwrap_or_default();
            let text = String::from_utf8_lossy(&cmd).into_owned();
            let out = self.monitor(target, &text);
            return reply(&hex_encode(out.as_bytes()));
        }
        if let Some(rest) = packet.strip_prefix("Hg") {
            return self.select_thread(rest, true);
        }
        if let Some(rest) = packet.strip_prefix("Hc") {
            return self.select_thread(rest, false);
        }
        if let Some(rest) = packet.strip_prefix("T") {
            let tid = rest.parse::<usize>().unwrap_or(0);
            if tid >= 1 && tid <= target.hart_count() {
                return reply("OK");
            }
            return reply("E01");
        }
        if packet == "g" {
            let Some(regs) = target.regs(self.current_hart) else {
                return reply("E01");
            };
            return reply(&regs_to_hex(&regs));
        }
        if let Some(rest) = packet.strip_prefix("G") {
            let Some(regs) = regs_from_hex(rest) else {
                return reply("E01");
            };
            for (n, &v) in regs.iter().enumerate() {
                target.set_reg(self.current_hart, n, v);
            }
            return reply("OK");
        }
        if let Some(rest) = packet.strip_prefix("p") {
            let n = parse_hex_u64(rest).unwrap_or(usize::MAX as u64) as usize;
            let Some(regs) = target.regs(self.current_hart) else {
                return reply("E01");
            };
            if n >= regs.len() {
                return reply("E01");
            }
            return reply(&hex_encode(&regs[n].to_le_bytes()));
        }
        if let Some(rest) = packet.strip_prefix("P") {
            let Some((n, val)) = rest.split_once('=') else {
                return reply("E01");
            };
            let (Some(n), Some(val)) = (parse_hex_u64(n), parse_hex_u64(val)) else {
                return reply("E01");
            };
            if target.set_reg(self.current_hart, n as usize, val) {
                return reply("OK");
            }
            return reply("E01");
        }
        if let Some(rest) = packet.strip_prefix("m") {
            let Some((addr, len)) = rest.split_once(',') else {
                return reply("E01");
            };
            // Length is HEX, per the remote protocol — the
            // same decimal-parse bug as qXfer (fixed earlier)
            // used to live here: gdb's 0x1000-byte chunks came
            // back short, and a remainder length with a hex
            // letter (e.g. 0xc18) did not parse at all, so a
            // 128KB `dump memory` failed at the start address.
            let (Some(addr), Some(len)) =
                (parse_hex_u64(addr), usize::from_str_radix(len, 16).ok())
            else {
                return reply("E01");
            };
            if len > 65536 {
                return reply("E01");
            }
            return match target.read_va(self.current_hart, addr, len) {
                Ok(bytes) => reply(&hex_encode(&bytes)),
                Err(_) => reply("E01"),
            };
        }
        if let Some(rest) = packet.strip_prefix("M") {
            let Some((head, data)) = rest.split_once(':') else {
                return reply("E01");
            };
            let Some((addr, len)) = head.split_once(',') else {
                return reply("E01");
            };
            // Length is HEX, per the remote protocol (see the
            // `m` handler above — same decimal-parse bug).
            let (Some(addr), Some(len)) =
                (parse_hex_u64(addr), usize::from_str_radix(len, 16).ok())
            else {
                return reply("E01");
            };
            let Some(bytes) = hex_decode(data) else {
                return reply("E01");
            };
            if bytes.len() != len {
                return reply("E01");
            }
            return match target.write_va(self.current_hart, addr, &bytes) {
                Ok(()) => reply("OK"),
                Err(_) => reply("E01"),
            };
        }
        if let Some(rest) = packet.strip_prefix("Z0,") {
            return self.breakpoint(rest, true);
        }
        if let Some(rest) = packet.strip_prefix("z0,") {
            return self.breakpoint(rest, false);
        }
        if let Some(rest) = packet.strip_prefix("Z1,") {
            // No hardware breakpoints on this target; the
            // pc-checked software breakpoint behaves the same
            // for a client that only needs an address hit.
            return self.breakpoint(rest, true);
        }
        if let Some(rest) = packet.strip_prefix("z1,") {
            return self.breakpoint(rest, false);
        }
        if let Some(rest) = packet.strip_prefix("Z2,") {
            // Hardware breakpoint (Stage 7): pc-checked, like
            // Z0/Z1 — there is no breakpoint unit in the CPU,
            // but the stop a client sees is identical.
            return self.breakpoint(rest, true);
        }
        if let Some(rest) = packet.strip_prefix("z2,") {
            return self.breakpoint(rest, false);
        }
        if let Some(rest) = packet.strip_prefix("Z3,") {
            return self.watchpoint(target, rest, WatchpointKind::Read, true);
        }
        if let Some(rest) = packet.strip_prefix("z3,") {
            return self.watchpoint(target, rest, WatchpointKind::Read, false);
        }
        if let Some(rest) = packet.strip_prefix("Z4,") {
            return self.watchpoint(target, rest, WatchpointKind::Write, true);
        }
        if let Some(rest) = packet.strip_prefix("z4,") {
            return self.watchpoint(target, rest, WatchpointKind::Write, false);
        }
        if packet.starts_with('Z') || packet.starts_with('z') {
            return reply("E01"); // unknown Z type
        }
        if packet == "vCont?" {
            return reply("vCont;c;s;t");
        }
        if let Some(rest) = packet.strip_prefix("vCont;") {
            // First action wins (all-stop mode: only one thread
            // runs at a time in practice). `c`/`s` optionally
            // carry a thread (`c:1`, `s:2`, GDB thread id =
            // hart + 1); a thread outside 1..=hart_count is
            // E01. `t` is stop — a no-op while already stopped.
            // `r` (range step) is not implemented.
            let first = rest.split(';').next().unwrap_or("");
            let (action, tid) = match first.split_once(':') {
                Some((a, t)) => (a, t.parse::<usize>().ok()),
                None => (first, None),
            };
            if let Some(tid) = tid {
                if tid < 1 || tid > target.hart_count() {
                    return reply("E01");
                }
                self.current_hart = tid - 1;
            }
            match action {
                "c" => return Ok(QueryAction::Run(RunKind::Continue)),
                "s" => return Ok(QueryAction::Run(RunKind::Step)),
                "t" => return reply("OK"),
                _ => return reply("E01"),
            }
        }
        if packet == "c"
            || packet.starts_with("c:") && packet[2..].parse::<usize>().is_ok()
            || packet.starts_with("c") && parse_hex_u64(&packet[1..]).is_some()
        {
            if let Some(tid) = packet
                .strip_prefix("c:")
                .and_then(|t| t.parse::<usize>().ok())
            {
                if tid < 1 || tid > target.hart_count() {
                    return reply("E01");
                }
                self.current_hart = tid - 1;
            } else if packet.len() > 1 && !packet.starts_with("c:") {
                if let Some(addr) = parse_hex_u64(&packet[1..]) {
                    target.set_reg(self.current_hart, GDB_REG_PC, addr);
                }
            }
            return Ok(QueryAction::Run(RunKind::Continue));
        }
        if packet == "s"
            || packet.starts_with("s:") && packet[2..].parse::<usize>().is_ok()
            || packet.starts_with("s") && parse_hex_u64(&packet[1..]).is_some()
        {
            if let Some(tid) = packet
                .strip_prefix("s:")
                .and_then(|t| t.parse::<usize>().ok())
            {
                if tid < 1 || tid > target.hart_count() {
                    return reply("E01");
                }
                self.current_hart = tid - 1;
            } else if packet.len() > 1 && !packet.starts_with("s:") {
                if let Some(addr) = parse_hex_u64(&packet[1..]) {
                    target.set_reg(self.current_hart, GDB_REG_PC, addr);
                }
            }
            return Ok(QueryAction::Run(RunKind::Step));
        }
        if packet == "k" || packet == "vKill" || packet == "vKill;0" {
            return Ok(QueryAction::End(SystemOutcome::Failed(
                "killed by GDB".to_string(),
            )));
        }
        if packet == "D" || packet == "D;0" {
            // Detach ends the run in this stage (see module docs).
            return Ok(QueryAction::End(SystemOutcome::MaxSteps));
        }
        if packet == "vMustReplyEmpty" {
            // gdb-multiarch sends this on connect to check the
            // stub answers an empty reply to an unknown packet.
            // Answering `E01` here makes it abort the session
            // ("Remote replied unexpectedly to 'vMustReplyEmpty'").
            return reply("");
        }
        // Anything left is an unrecognised packet. The GDB
        // remote protocol requires an empty reply (`$#00`,
        // "not supported") for those — `E01` means a real
        // failure of a recognised packet (bad register number,
        // failed memory access, unknown Z type, ...), which
        // the branches above already answer, so it must never
        // be the fall-through here.
        reply("")
    }

    /// `Hc` / `Hg` thread selection. `rest` is the thread id
    /// (`-1` = all, else GDB thread id = hart + 1). `Hg` sets the
    /// current hart; `Hc` is accepted and ignored (continue
    /// always resumes all harts).
    fn select_thread(&mut self, rest: &str, general: bool) -> std::io::Result<QueryAction> {
        if rest == "-1" {
            if general {
                self.current_hart = 0;
            }
            return Ok(QueryAction::Reply("OK".to_string()));
        }
        let tid = rest.parse::<usize>().unwrap_or(0);
        if general && tid >= 1 {
            self.current_hart = tid - 1;
        }
        Ok(QueryAction::Reply("OK".to_string()))
    }

    /// `Z0`/`z0` (and `Z1`/`z1`/`Z2`/`z2`): `addr,kind` — record
    /// or drop the address in the breakpoint set.
    fn breakpoint(&mut self, rest: &str, insert: bool) -> std::io::Result<QueryAction> {
        let addr = rest.split(',').next().unwrap_or("");
        let Some(addr) = parse_hex_u64(addr) else {
            return Ok(QueryAction::Reply("E01".to_string()));
        };
        if insert {
            self.breakpoints.insert(addr);
        } else {
            self.breakpoints.remove(&addr);
        }
        Ok(QueryAction::Reply("OK".to_string()))
    }

    /// `Z3`/`z3` (read) / `Z4`/`z4` (write) watchpoints
    /// (Stage 7): `addr,len` — both hex. Insert records the
    /// range in the server's list and installs the whole list
    /// in the target's memory-access path; remove drops it and
    /// re-installs the rest. Length 0 or over 4096 is refused.
    fn watchpoint<T: GdbTarget>(
        &mut self,
        target: &mut T,
        rest: &str,
        kind: WatchpointKind,
        insert: bool,
    ) -> std::io::Result<QueryAction> {
        let reply = |s: &str| Ok(QueryAction::Reply(s.to_string()));
        let mut it = rest.split(',');
        let (Some(addr), Some(len)) = (
            it.next().and_then(parse_hex_u64),
            it.next().and_then(parse_hex_u64),
        ) else {
            return reply("E01");
        };
        if len == 0 || len > 4096 {
            return reply("E01");
        }
        if insert {
            let wp = Watchpoint { addr, len, kind };
            if !self.watchpoints.contains(&wp) {
                self.watchpoints.push(wp);
            }
        } else {
            self.watchpoints
                .retain(|wp| !(wp.addr == addr && wp.len == len && wp.kind == kind));
        }
        target.set_watchpoints(&self.watchpoints);
        reply("OK")
    }

    /// `X addr,length:data` — binary memory write (Tier 2
    /// Stage 3). `rest` is the raw bytes after the leading
    /// `X`: hex address, decimal length (same convention as
    /// the `M` handler in this file), a `:`, then the escaped
    /// binary payload. Returns `OK` on success, `E01` on a
    /// parse error, a length mismatch, or a target error.
    fn binary_write<T: GdbTarget>(
        &mut self,
        target: &mut T,
        rest: &[u8],
    ) -> std::io::Result<QueryAction> {
        let reply = |s: &str| Ok(QueryAction::Reply(s.to_string()));
        let Some(colon) = rest.iter().position(|&b| b == b':') else {
            return reply("E01");
        };
        let (head, data_raw) = rest.split_at(colon);
        let data_raw = &data_raw[1..];
        let head = match std::str::from_utf8(head) {
            Ok(h) => h,
            Err(_) => return reply("E01"),
        };
        let Some((addr, len)) = head.split_once(',') else {
            return reply("E01");
        };
        // Length is HEX, per the remote protocol (see the
        // `m` handler above — same decimal-parse bug).
        let (Some(addr), Some(len)) = (parse_hex_u64(addr), usize::from_str_radix(len, 16).ok())
        else {
            return reply("E01");
        };
        if len > 65536 {
            return reply("E01");
        }
        let Some(bytes) = unescape_binary(data_raw) else {
            return reply("E01");
        };
        if bytes.len() != len {
            return reply("E01");
        }
        match target.write_va(self.current_hart, addr, &bytes) {
            Ok(()) => reply("OK"),
            Err(_) => reply("E01"),
        }
    }

    /// Serve one client until the run ends or the client goes
    /// away. Sends the initial `S05` stop, then handles packets:
    /// queries get replies, continue/step run the target until
    /// a stop condition, and the stop reply is sent back.
    /// `blocks` is the bulk-run block setting restored after a
    /// single-step.
    pub fn serve<T: GdbTarget>(
        &mut self,
        target: &mut T,
        max_steps: u64,
        blocks: bool,
    ) -> SystemRunResult {
        self.serve_interruptible(target, max_steps, blocks, None)
    }

    /// [`GdbServer::serve`] with a host detach flag (GUI stage
    /// 4 Attach GDB): when `interrupt` is set, the loop
    /// returns promptly — between packets (200 ms read
    /// timeout) and during a continue (checked with the
    /// Ctrl-C poll) — with outcome
    /// `Failed("detached by host")`. The guest state is
    /// untouched; the caller tells a host detach from a
    /// client disconnect by the flag it owns. Without the
    /// flag this is exactly `serve`.
    pub fn serve_interruptible<T: GdbTarget>(
        &mut self,
        target: &mut T,
        max_steps: u64,
        blocks: bool,
        interrupt: Option<&std::sync::atomic::AtomicBool>,
    ) -> SystemRunResult {
        let interrupted = |interrupt: Option<&std::sync::atomic::AtomicBool>| {
            interrupt.is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst))
        };
        let mut steps: u64 = 0;
        let mut ended: Option<SystemOutcome> = None;
        // Initial stop: the client attached to a stopped target.
        if self.send_packet(&self.stop_reply()).is_err() {
            return SystemRunResult {
                outcome: SystemOutcome::Failed("GDB client disconnected".to_string()),
                steps: 0,
            };
        }
        loop {
            if interrupted(interrupt) {
                return SystemRunResult {
                    outcome: SystemOutcome::Failed("detached by host".to_string()),
                    steps,
                };
            }
            let incoming =
                match self.read_packet_timeout(interrupt.map(|_| Duration::from_millis(200))) {
                    Ok(i) => i,
                    Err(_) => {
                        return SystemRunResult {
                            outcome: SystemOutcome::Failed("GDB client disconnected".to_string()),
                            steps,
                        };
                    }
                };
            let packet = match incoming {
                Incoming::Timeout => continue,
                Incoming::Closed => {
                    return SystemRunResult {
                        outcome: SystemOutcome::Failed("GDB client disconnected".to_string()),
                        steps,
                    };
                }
                Incoming::Interrupt => {
                    // Ctrl-C while already stopped: ignore it and
                    // wait for the next packet. A stop reply here
                    // would desynchronize the client: the client
                    // sends Ctrl-C because it thinks the target
                    // is running, and if the run already ended
                    // (breakpoint / budget / halt) it already has
                    // a stop reply queued — an extra one here
                    // lands in front of the ack for its next
                    // packet (live-proof failure #2: the `g`
                    // after a late Ctrl-C got `$` where it
                    // expected `+`). While the target runs, the
                    // interrupt is handled by the continue poll,
                    // which does send the stop reply — this arm
                    // only ever fires while stopped.
                    continue;
                }
                Incoming::Packet(p) => p,
            };
            let action = match self.handle_query(target, &packet) {
                Ok(a) => a,
                Err(_) => {
                    return SystemRunResult {
                        outcome: SystemOutcome::Failed("GDB client disconnected".to_string()),
                        steps,
                    };
                }
            };
            match action {
                QueryAction::Reply(r) => {
                    if self.send_packet(&r).is_err() {
                        return SystemRunResult {
                            outcome: SystemOutcome::Failed("GDB client disconnected".to_string()),
                            steps,
                        };
                    }
                }
                QueryAction::End(outcome) => {
                    let _ = self.send_packet("OK");
                    return SystemRunResult { outcome, steps };
                }
                QueryAction::Run(kind) => {
                    if let Some(outcome) = &ended {
                        // Run already ended: report the stop again
                        // (queries still work; the guest is gone).
                        let _ = outcome;
                        if self.send_packet(&self.stop_reply()).is_err() {
                            return SystemRunResult {
                                outcome: SystemOutcome::Failed(
                                    "GDB client disconnected".to_string(),
                                ),
                                steps,
                            };
                        }
                        continue;
                    }
                    match kind {
                        RunKind::Step => {
                            let (outcome, retired) = target.step_single(self.current_hart, blocks);
                            steps += retired;
                            if let Some(o) = outcome {
                                ended = Some(o);
                            }
                            if steps >= max_steps && ended.is_none() {
                                ended = Some(SystemOutcome::MaxSteps);
                            }
                            // Stage 7: a single step over a load /
                            // store that hits a watchpoint stops
                            // with the watch reason, not plain S05.
                            let watch = target.watch_hit();
                            if watch.is_some() {
                                target.set_watchpoints(&self.watchpoints);
                            }
                            let reply = match watch {
                                Some((hart, hit)) => {
                                    self.current_hart = hart;
                                    self.stop_reply_watch(hart, hit)
                                }
                                None => self.stop_reply(),
                            };
                            if self.send_packet(&reply).is_err() {
                                return SystemRunResult {
                                    outcome: SystemOutcome::Failed(
                                        "GDB client disconnected".to_string(),
                                    ),
                                    steps,
                                };
                            }
                        }
                        RunKind::Continue => {
                            // Run in rounds; poll the client every
                            // 256 rounds so a Ctrl-C is noticed
                            // without a syscall per round.
                            let mut rounds: u64 = 0;
                            let mut watch_stop: Option<(usize, WatchpointHit)> = None;
                            loop {
                                if ended.is_some() {
                                    break;
                                }
                                let (outcome, retired) = target.step_round();
                                steps += retired;
                                rounds += 1;
                                if let Some(o) = outcome {
                                    ended = Some(o);
                                    break;
                                }
                                // Stage 7: a data access in this
                                // round hit a watchpoint — stop
                                // with the watch reason. Checked
                                // before the breakpoint / budget
                                // arms: the hit describes the
                                // access that just retired.
                                if let Some((hart, hit)) = target.watch_hit() {
                                    self.current_hart = hart;
                                    watch_stop = Some((hart, hit));
                                    // Re-install the list to clear
                                    // the latched hit (re-arms it).
                                    target.set_watchpoints(&self.watchpoints);
                                    break;
                                }
                                if let Some(hart) = target.breakpoint_hit(&self.breakpoints) {
                                    self.current_hart = hart;
                                    break;
                                }
                                if steps >= max_steps {
                                    ended = Some(SystemOutcome::MaxSteps);
                                    break;
                                }
                                if rounds.is_multiple_of(256)
                                    && (interrupted(interrupt) || self.poll_client())
                                {
                                    break;
                                }
                            }
                            // The poll consumed the Ctrl-C that
                            // stopped this run; drop it so it is
                            // not re-reported as a second interrupt.
                            self.discard_pending_interrupts();
                            let reply = match watch_stop {
                                Some((hart, hit)) => self.stop_reply_watch(hart, hit),
                                None => self.stop_reply(),
                            };
                            if self.send_packet(&reply).is_err() {
                                return SystemRunResult {
                                    outcome: SystemOutcome::Failed(
                                        "GDB client disconnected".to_string(),
                                    ),
                                    steps,
                                };
                            }
                        }
                    }
                }
            }
        }
    }
}

/// What a query packet asks the serve loop to do.
enum QueryAction {
    /// Send this payload back as a packet.
    Reply(String),
    /// Start a run (continue or single-step).
    Run(RunKind),
    /// End the run with this outcome (k / D).
    End(SystemOutcome),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunKind {
    Continue,
    Step,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn packet_framing_round_trip() {
        let bytes = encode_packet("g");
        assert_eq!(bytes, b"$g#67");
        // Checksum: 'g' = 0x67.
        assert_eq!(packet_checksum(b"g"), 0x67);
        assert_eq!(packet_checksum(b"qSupported"), 0x37);
        let bytes = encode_packet("qSupported");
        assert_eq!(bytes, b"$qSupported#37");
        assert_eq!(encode_packet(""), b"$#00");
    }

    #[test]
    fn hex_round_trip() {
        assert_eq!(hex_encode(&[0x00, 0xde, 0xad, 0xff]), "00deadff");
        assert_eq!(hex_decode("00deadff"), Some(vec![0x00, 0xde, 0xad, 0xff]));
        assert_eq!(hex_decode("0"), None);
        assert_eq!(hex_decode("zz"), None);
        assert_eq!(
            parse_hex_u64("ffffffff80c02f58"),
            Some(0xffff_ffff_80c0_2f58)
        );
        assert_eq!(parse_hex_u64(""), None);
        assert_eq!(parse_hex_u64("0x10"), None);
    }

    #[test]
    fn regs_hex_round_trip() {
        let mut regs = [0u64; GDB_REG_COUNT];
        regs[1] = 0xdead_beef;
        regs[GDB_REG_PC] = 0x8000_0000;
        regs[GDB_REG_FCSR] = 3;
        let hex = regs_to_hex(&regs);
        assert_eq!(hex.len(), GDB_REG_COUNT * 16);
        let back = regs_from_hex(&hex).unwrap();
        assert_eq!(back, regs.to_vec());
        assert!(regs_from_hex("00").is_none());
    }

    #[test]
    fn pte_walk_formats() {
        let walk = PteWalk {
            va: 0xffff_ffff_80c0_2f58,
            satp: (8u64 << 60) | 0x81000,
            bare: false,
            steps: vec![rv_core::PteStep {
                level: 2,
                pte_addr: 0x8100_0000,
                pte: 0x2000_0001,
                vpn: 510,
            }],
            pa: Some(0x80e0_2f58),
            fault: None,
        };
        let text = format_pte_walk(&walk);
        assert!(text.contains("va 0xffffffff80c02f58"));
        assert!(text.contains("pa 0x80e02f58"));
        assert!(text.contains("level 2"));
    }

    /// Fake target: 4 KiB of memory at VA == PA, pc advancing
    /// 4 bytes per step. Drives the protocol tests without an
    /// emulator. Each `step_round` simulates one guest store
    /// to 0x1000 (so a Z4 write watchpoint can fire) and each
    /// `step_single` simulates one guest load from 0x1000 (so
    /// a Z3 read watchpoint can fire) — the memory path the
    /// real target checks in its translating bus.
    struct FakeTarget {
        regs: [u64; GDB_REG_COUNT],
        mem: Vec<u8>,
        watchpoints: Vec<Watchpoint>,
        watch_hit: Option<WatchpointHit>,
    }

    impl FakeTarget {
        fn new() -> Self {
            let mut regs = [0u64; GDB_REG_COUNT];
            regs[GDB_REG_PC] = 0x1000;
            regs[10] = 0x42;
            Self {
                regs,
                mem: vec![0x11; 8192],
                watchpoints: Vec::new(),
                watch_hit: None,
            }
        }

        fn note_access(&mut self, addr: u64, len: u64, kind: WatchpointKind) {
            if self.watch_hit.is_some() {
                return;
            }
            for wp in &self.watchpoints {
                if wp.matches(addr, len, kind) {
                    self.watch_hit = Some(WatchpointHit {
                        addr: wp.addr,
                        kind: wp.kind,
                    });
                    return;
                }
            }
        }
    }

    impl GdbTarget for FakeTarget {
        fn hart_count(&self) -> usize {
            1
        }
        fn regs(&self, _hart: usize) -> Option<Vec<u64>> {
            Some(self.regs.to_vec())
        }
        fn set_reg(&mut self, _hart: usize, n: usize, value: u64) -> bool {
            if n >= GDB_REG_COUNT {
                return false;
            }
            if n != 0 {
                self.regs[n] = value;
            }
            true
        }
        fn read_va(&mut self, _hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String> {
            self.read_pa(_hart, addr, len)
        }
        fn write_va(&mut self, _hart: usize, addr: u64, data: &[u8]) -> Result<(), String> {
            self.write_pa(_hart, addr, data)
        }
        fn read_pa(&mut self, _hart: usize, addr: u64, len: usize) -> Result<Vec<u8>, String> {
            let off = addr as usize;
            if off + len > self.mem.len() {
                return Err("out of range".to_string());
            }
            Ok(self.mem[off..off + len].to_vec())
        }
        fn write_pa(&mut self, _hart: usize, addr: u64, data: &[u8]) -> Result<(), String> {
            let off = addr as usize;
            if off + data.len() > self.mem.len() {
                return Err("out of range".to_string());
            }
            self.mem[off..off + data.len()].copy_from_slice(data);
            Ok(())
        }
        fn walk_pte(&mut self, _hart: usize, va: u64) -> PteWalk {
            PteWalk {
                va,
                satp: 0,
                bare: true,
                steps: Vec::new(),
                pa: Some(va),
                fault: None,
            }
        }
        fn satp(&self, _hart: usize) -> u64 {
            0
        }
        fn pc(&self, _hart: usize) -> u64 {
            self.regs[GDB_REG_PC]
        }
        fn step_round(&mut self) -> (Option<SystemOutcome>, u64) {
            self.regs[GDB_REG_PC] = self.regs[GDB_REG_PC].wrapping_add(4);
            // Simulated guest store to 0x1000 (see the struct docs).
            self.mem[0x1000] = 0xaa;
            self.note_access(0x1000, 1, WatchpointKind::Write);
            (None, 1)
        }
        fn step_single(&mut self, _hart: usize, _blocks: bool) -> (Option<SystemOutcome>, u64) {
            self.regs[GDB_REG_PC] = self.regs[GDB_REG_PC].wrapping_add(4);
            // Simulated guest load from 0x1000 (see the struct docs).
            let _ = self.mem[0x1000];
            self.note_access(0x1000, 1, WatchpointKind::Read);
            (None, 1)
        }
        fn breakpoint_hit(&self, breakpoints: &HashSet<u64>) -> Option<usize> {
            if breakpoints.contains(&self.regs[GDB_REG_PC]) {
                Some(0)
            } else {
                None
            }
        }
        fn set_watchpoints(&mut self, wps: &[Watchpoint]) {
            self.watchpoints = wps.to_vec();
            self.watch_hit = None;
        }
        fn watch_hit(&self) -> Option<(usize, WatchpointHit)> {
            self.watch_hit.map(|hit| (0, hit))
        }
    }

    /// Minimal GDB client for the tests: sends a packet, reads
    /// the stub's ack handling (the stub acks our packet, we ack
    /// its replies).
    struct TestClient {
        stream: TcpStream,
    }

    impl TestClient {
        fn connect(port: u16) -> Self {
            let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            // Initial stop reply: read it (and ack it).
            let mut client = Self { stream };
            let _ = client.recv_packet();
            client
        }

        fn recv_packet(&mut self) -> String {
            // Skip acks, read $...#xx, ack it.
            let mut buf = [0u8; 1];
            loop {
                self.stream.read_exact(&mut buf).unwrap();
                match buf[0] {
                    b'$' => break,
                    _ => continue,
                }
            }
            let mut payload = Vec::new();
            loop {
                self.stream.read_exact(&mut buf).unwrap();
                if buf[0] == b'#' {
                    break;
                }
                payload.push(buf[0]);
            }
            let mut cks = [0u8; 2];
            self.stream.read_exact(&mut cks).unwrap();
            self.stream.write_all(b"+").unwrap();
            String::from_utf8(payload).unwrap()
        }

        fn send(&mut self, payload: &str) -> String {
            self.send_raw(payload.as_bytes())
        }

        fn send_raw(&mut self, payload: &[u8]) -> String {
            self.stream
                .write_all(&encode_packet_bytes(payload))
                .unwrap();
            // Stub acks our packet with '+'.
            let mut buf = [0u8; 1];
            self.stream.read_exact(&mut buf).unwrap();
            assert_eq!(buf[0], b'+', "expected ack for packet");
            self.recv_packet()
        }
    }

    /// Run a server on an ephemeral port in a thread, returning
    /// the port and the outcome once the client kills it.
    fn run_server() -> (u16, mpsc::Receiver<SystemRunResult>) {
        run_server_with_budget(1_000_000)
    }

    fn run_server_with_budget(max_steps: u64) -> (u16, mpsc::Receiver<SystemRunResult>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut server = GdbServer::from_stream(stream);
            let mut target = FakeTarget::new();
            let result = server.serve(&mut target, max_steps, false);
            let _ = tx.send(result);
        });
        (port, rx)
    }

    #[test]
    fn protocol_full_session_with_acks() {
        let (port, rx) = run_server();
        let mut client = TestClient::connect(port);
        assert_eq!(client.send("?"), "S05thread:1;");
        assert!(client.send("qfThreadInfo").starts_with('m'));
        assert_eq!(client.send("qsThreadInfo"), "l");
        assert_eq!(client.send("Hg0"), "OK");
        assert_eq!(client.send("T1"), "OK");
        assert_eq!(client.send("T9"), "E01");
        // Registers: pc 0x1000, a0 0x42.
        let g = client.send("g");
        let regs = regs_from_hex(&g).unwrap();
        assert_eq!(regs[GDB_REG_PC], 0x1000);
        assert_eq!(regs[10], 0x42);
        assert_eq!(client.send("p20"), hex_encode(&0x1000u64.to_le_bytes()));
        assert_eq!(client.send("Pa=4242424242424242"), "OK");
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap()[10], 0x4242_4242_4242_4242);
        // Memory: fake mem is 0x11-filled.
        assert_eq!(client.send("m1000,4"), "11111111");
        assert_eq!(client.send("M1000,4:deadbeef"), "OK");
        assert_eq!(client.send("m1000,4"), "deadbeef");
        assert_eq!(client.send("m9000,4"), "E01");
        // Memory lengths are HEX, per the remote protocol:
        // "10" is 16 bytes, "c" is 12, "ff" is 255. The stub
        // used to parse them as decimal, so gdb's 0x1000-byte
        // chunks came back short and a remainder length with a
        // hex letter (e.g. 0xc18) failed outright — a 128KB
        // `dump memory` died at the start address. Fake mem at
        // 0x1010 is untouched 0x11 fill.
        assert_eq!(client.send("m1010,10"), "11".repeat(16));
        assert_eq!(client.send("m1010,c"), "11".repeat(12));
        assert_eq!(client.send("m1010,ff").len(), 255 * 2);
        assert_eq!(
            client.send("M1010,10:22222222222222222222222222222222"),
            "OK"
        );
        assert_eq!(client.send("m1010,10"), "22".repeat(16));
        // Monitor: physical read + PTE walk.
        let rcmd = format!("qRcmd,{}", hex_encode(b"phys 1000 4"));
        let reply = client.send(&rcmd);
        let text = String::from_utf8(hex_decode(&reply).unwrap()).unwrap();
        assert!(text.contains("phys 0x1000"), "{text}");
        assert!(text.contains("deadbeef"), "{text}");
        let rcmd = format!("qRcmd,{}", hex_encode(b"pte 1000"));
        let reply = client.send(&rcmd);
        let text = String::from_utf8(hex_decode(&reply).unwrap()).unwrap();
        assert!(text.contains("pa 0x1000"), "{text}");
        // Breakpoint at pc+8 (0x1008): continue runs 0x1000 ->
        // 0x1004 -> 0x1008 and stops there with SIGTRAP.
        assert_eq!(client.send("Z0,1008,4"), "OK");
        let stop = client.send("c");
        assert_eq!(stop, "S05thread:1;");
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap()[GDB_REG_PC], 0x1008);
        // Remove it, single-step once: pc 0x100c.
        assert_eq!(client.send("z0,1008,4"), "OK");
        let stop = client.send("s");
        assert_eq!(stop, "S05thread:1;");
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap()[GDB_REG_PC], 0x100c);
        // vCont single-step, then kill.
        assert_eq!(client.send("vCont?"), "vCont;c;s;t");
        let stop = client.send("vCont;s");
        assert_eq!(stop, "S05thread:1;");
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap()[GDB_REG_PC], 0x1010);
        // Z2 hardware breakpoint (Stage 7): pc-checked like Z0.
        assert_eq!(client.send("Z2,1018,4"), "OK");
        let stop = client.send("c");
        assert_eq!(stop, "S05thread:1;");
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap()[GDB_REG_PC], 0x1018);
        assert_eq!(client.send("z2,1018,4"), "OK");
        let _ = client.send("k");
        let result = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            result.outcome,
            SystemOutcome::Failed("killed by GDB".to_string())
        );
    }

    #[test]
    fn unknown_packets_get_empty_reply_not_e01() {
        // Regression test for the on-box gdb-multiarch failure:
        // it sends `vMustReplyEmpty` on connect to check the
        // stub answers an empty reply to an unknown packet, and
        // the stub used to answer `E01`, which made gdb abort
        // the session ("Remote replied unexpectedly to
        // 'vMustReplyEmpty'"). Per the remote protocol an
        // unrecognised packet is "not supported" (`$#00`),
        // not an error — `E01` stays only for a real failure
        // of a recognised packet.
        let (port, rx) = run_server();
        let mut client = TestClient::connect(port);
        assert_eq!(client.send("vMustReplyEmpty"), "");
        assert_eq!(client.send("qFoo"), "");
        assert_eq!(client.send("jGetLoadedDynamicLibrariesInfos"), "");
        assert_eq!(client.send("vAttach;1"), "");
        // Genuine failures of recognised packets still E01.
        assert_eq!(client.send("p64"), "E01"); // reg 100: no such register
        assert_eq!(client.send("m9000,4"), "E01"); // out of range
        assert_eq!(client.send("Z9,1000,4"), "E01"); // unknown Z type
        assert_eq!(client.send("vCont;r"), "E01"); // range step: not implemented
        let _ = client.send("k");
        let _ = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn gdb_xml_features_and_csr_registers() {
        // The CSR table and the `g` layout agree by construction.
        assert_eq!(CSR_REGS.len(), 34);
        assert_eq!(GDB_REG_COUNT, 100);
        assert_eq!(GDB_REG_CSR_BASE, 66);
        assert!(csr_xml().contains("reg name=\"satp\""));
        assert!(csr_xml().contains("regnum=\"66\""));
        let (port, rx) = run_server();
        let mut client = TestClient::connect(port);
        // qSupported now advertises hardware breakpoints.
        let supported = client.send("qSupported");
        assert!(supported.contains("hwbreak+"), "{supported}");
        // target.xml includes the three feature files.
        let target = client.send("qXfer:features:read:target.xml:0,4096");
        assert!(target.starts_with('l'), "{target}");
        assert!(target.contains("riscv-64bit-cpu.xml"), "{target}");
        assert!(target.contains("riscv-64bit-fpu.xml"), "{target}");
        assert!(target.contains("riscv-64bit-csr.xml"), "{target}");
        // Each feature file serves separately.
        let cpu = client.send("qXfer:features:read:riscv-64bit-cpu.xml:0,4096");
        assert!(
            cpu.starts_with('l') && cpu.contains("reg name=\"x0\""),
            "{cpu}"
        );
        assert!(cpu.contains("reg name=\"pc\""), "{cpu}");
        let fpu = client.send("qXfer:features:read:riscv-64bit-fpu.xml:0,4096");
        assert!(
            fpu.starts_with('l') && fpu.contains("reg name=\"f0\""),
            "{fpu}"
        );
        assert!(fpu.contains("reg name=\"fcsr\""), "{fpu}");
        // Chunking: offsets/lengths are HEX (see the qXfer
        // handler) — a 0x100-byte first chunk is "more
        // follows", and the chunks reassemble to the whole
        // CSR file.
        let first = client.send("qXfer:features:read:riscv-64bit-csr.xml:0,100");
        assert!(first.starts_with('m'), "{first}");
        let rest = client.send("qXfer:features:read:riscv-64bit-csr.xml:100,4096");
        assert!(rest.starts_with('l'), "{rest}");
        assert_eq!(format!("{}{}", &first[1..], &rest[1..]), csr_xml());
        // Past the end is an empty last chunk.
        assert_eq!(
            client.send("qXfer:features:read:riscv-64bit-csr.xml:99999,100"),
            "l"
        );
        assert_eq!(
            client.send("qXfer:features:read:riscv-64bit-nope.xml:0,100"),
            "E01"
        );
        // CSR registers read/write through p/P: reg 66 is
        // `cycle` (0x42 in hex). The `g` packet is 100 regs.
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap().len(), GDB_REG_COUNT);
        assert_eq!(client.send("p42"), "0000000000000000");
        assert_eq!(client.send("P42=2a2a2a2a2a2a2a2a"), "OK");
        assert_eq!(client.send("p42"), "2a2a2a2a2a2a2a2a");
        assert_eq!(client.send("p63"), "0000000000000000"); // reg 99 (mhartid) exists
        assert_eq!(client.send("p64"), "E01"); // reg 100 does not exist
        let _ = client.send("k");
        let _ = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    /// Fetch a feature file the way gdb does: `qXfer` offsets
    /// and lengths are HEX, following `m` (more) replies with
    /// the next offset until the `l` (last) reply. Bounded so
    /// a stub that repeats chunks fails fast instead of
    /// looping forever.
    fn fetch_xfer(client: &mut TestClient, file: &str, chunk_hex: &str) -> String {
        let mut out = String::new();
        let mut offset = 0usize;
        for _ in 0..64 {
            let reply = client.send(&format!(
                "qXfer:features:read:{file}:{offset:x},{chunk_hex}"
            ));
            let (prefix, chunk) = reply.split_at(1);
            out.push_str(chunk);
            match prefix {
                "m" => offset += chunk.len(),
                "l" => return out,
                other => panic!("{file}: unexpected qXfer prefix {other:?}: {reply}"),
            }
        }
        panic!("{file}: qXfer did not finish in 64 chunks (stub repeating chunks?)");
    }

    #[test]
    fn qxfer_hex_offsets_reassemble_all_feature_files() {
        // Regression test for the on-box gdb-multiarch failure:
        // gdb sends qXfer offsets/lengths in HEX (remote
        // protocol), but the stub parsed them as decimal. With
        // gdb's usual 0x1000 chunk, "1000" parsed as 1000
        // bytes, and the next offset "3e8" did not parse at all
        // and fell back to 0 — so gdb reassembled the first
        // 1000 bytes twice and the file parsed as malformed
        // XML ("Parsing riscv-64bit-cpu.xml failed"); with the
        // description unloaded gdb fell back to its 33-register
        // set and the stub's 100-register `g` reply then looked
        // too long. That `g` error was a consequence, not a
        // second bug — the `g` layout stays at 100 registers.
        let files = [
            ("target.xml", TARGET_XML.to_string()),
            ("riscv-64bit-cpu.xml", CPU_XML.to_string()),
            ("riscv-64bit-fpu.xml", FPU_XML.to_string()),
            ("riscv-64bit-csr.xml", csr_xml()),
        ];
        let (port, rx) = run_server();
        let mut client = TestClient::connect(port);
        for (name, original) in &files {
            // gdb's chunk (0x1000) and a small chunk (0x100)
            // that forces several rounds on every file.
            for chunk_hex in ["1000", "100"] {
                let got = fetch_xfer(&mut client, name, chunk_hex);
                assert_eq!(got, *original, "{name} with chunk 0x{chunk_hex}");
            }
        }
        let _ = client.send("k");
        let _ = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    /// Minimal XML well-formedness check (no XML parser is
    /// available offline and none is added for this): balanced
    /// tags, quote-balanced attributes, matched open/close
    /// names. The three consts were also checked with a real
    /// parser (Python xml.etree) during development.
    fn assert_xml_well_formed(doc: &str, what: &str) {
        assert!(doc.starts_with("<?xml"), "{what}: missing xml declaration");
        let bytes = doc.as_bytes();
        let mut stack: Vec<String> = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] != b'<' {
                i += 1;
                continue;
            }
            if doc[i..].starts_with("<?") {
                let end = doc[i..]
                    .find("?>")
                    .unwrap_or_else(|| panic!("{what}: unterminated processing instruction"));
                i += end + 2;
                continue;
            }
            if doc[i..].starts_with("<!--") {
                let end = doc[i..]
                    .find("-->")
                    .unwrap_or_else(|| panic!("{what}: unterminated comment"));
                i += end + 3;
                continue;
            }
            if doc[i..].starts_with("<!DOCTYPE") {
                // Scan to '>' honouring quotes (no internal
                // subset in these documents).
                let mut j = i + 1;
                let mut quote = 0u8;
                while j < bytes.len() {
                    match bytes[j] {
                        b'"' | b'\'' if quote == 0 => quote = bytes[j],
                        b if b == quote => quote = 0,
                        b'>' if quote == 0 => break,
                        _ => {}
                    }
                    j += 1;
                }
                assert!(j < bytes.len(), "{what}: unterminated DOCTYPE");
                i = j + 1;
                continue;
            }
            if doc[i..].starts_with("</") {
                let end = doc[i..]
                    .find('>')
                    .unwrap_or_else(|| panic!("{what}: unterminated close tag"));
                let name = doc[i + 2..i + end].trim();
                assert_eq!(
                    stack.pop().as_deref(),
                    Some(name),
                    "{what}: mismatched close </{name}>"
                );
                i += end + 1;
                continue;
            }
            // Opening (possibly self-closing) tag: scan to '>'
            // honouring quotes so a '>' inside an attribute
            // value cannot end the tag early.
            let mut j = i + 1;
            let mut quote = 0u8;
            while j < bytes.len() {
                match bytes[j] {
                    b'"' | b'\'' if quote == 0 => quote = bytes[j],
                    b if b == quote => quote = 0,
                    b'>' if quote == 0 => break,
                    _ => {}
                }
                j += 1;
            }
            assert!(j < bytes.len(), "{what}: unterminated tag");
            let inner = &doc[i + 1..j];
            let self_closing = inner.trim_end().ends_with('/');
            let name: String = inner
                .trim_start()
                .chars()
                .take_while(|c| !c.is_whitespace() && *c != '/' && *c != '>')
                .collect();
            assert!(!name.is_empty(), "{what}: empty tag name in <{inner}>");
            if !self_closing {
                stack.push(name);
            }
            i = j + 1;
        }
        assert!(stack.is_empty(), "{what}: unclosed tags: {stack:?}");
    }

    /// The `regnum="N"` values in a feature file, in order.
    fn regnums(doc: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rest = doc;
        while let Some(pos) = rest.find("regnum=\"") {
            let after = &rest[pos + 8..];
            let end = after.find('"').unwrap();
            out.push(after[..end].parse().unwrap());
            rest = &after[end + 1..];
        }
        out
    }

    #[test]
    fn gdb_feature_xml_is_well_formed_and_regnums_contiguous() {
        let csr = csr_xml();
        for (what, doc) in [
            ("target.xml", TARGET_XML),
            ("riscv-64bit-cpu.xml", CPU_XML),
            ("riscv-64bit-fpu.xml", FPU_XML),
            ("riscv-64bit-csr.xml", csr.as_str()),
        ] {
            assert_xml_well_formed(doc, what);
        }
        // target.xml's includes name exactly the files served.
        for href in [
            "riscv-64bit-cpu.xml",
            "riscv-64bit-fpu.xml",
            "riscv-64bit-csr.xml",
        ] {
            assert!(
                TARGET_XML.contains(&format!("<xi:include href=\"{href}\"/>")),
                "target.xml is missing include for {href}"
            );
        }
        // Register numbers are contiguous and cover the whole
        // `g` layout: 0..=32 cpu, 33..=65 fpu, 66..=99 csr.
        assert_eq!(regnums(CPU_XML), (0..=32).collect::<Vec<_>>());
        assert_eq!(regnums(FPU_XML), (33..=65).collect::<Vec<_>>());
        assert_eq!(regnums(&csr), (66..=99).collect::<Vec<_>>());
    }

    #[test]
    fn gdb_watchpoints_stop_with_watch_reason() {
        let (port, rx) = run_server();
        let mut client = TestClient::connect(port);
        // Bad watchpoint requests are refused.
        assert_eq!(client.send("Z3,zzzz,4"), "E01");
        assert_eq!(client.send("Z3,1000,0"), "E01");
        // Length over 4096 is refused (0x5000 > 4096).
        assert_eq!(client.send("Z3,1000,5000"), "E01");
        // Z4 write watchpoint: the fake target's continue
        // simulates a guest store to 0x1000, so the run stops
        // with the watch reason after one round (pc 0x1004).
        assert_eq!(client.send("Z4,1000,4"), "OK");
        let stop = client.send("c");
        assert_eq!(stop, "T05watch:1000;thread:1;", "{stop}");
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap()[GDB_REG_PC], 0x1004);
        assert_eq!(client.send("z4,1000,4"), "OK");
        // The monitor lists installed watchpoints.
        assert_eq!(client.send("Z3,1000,4"), "OK");
        let rcmd = format!("qRcmd,{}", hex_encode(b"watch"));
        let reply = client.send(&rcmd);
        let text = String::from_utf8(hex_decode(&reply).unwrap()).unwrap();
        assert!(text.contains("watchpoint read 0x1000 len 4"), "{text}");
        // Z3 read watchpoint: the fake target's single-step
        // simulates a guest load from 0x1000, so the step stops
        // with the rwatch reason (pc 0x1008).
        let stop = client.send("s");
        assert_eq!(stop, "T05rwatch:1000;thread:1;", "{stop}");
        let g = client.send("g");
        assert_eq!(regs_from_hex(&g).unwrap()[GDB_REG_PC], 0x1008);
        // vCont with a thread suffix steps the same hart;
        // an out-of-range thread and range stepping are E01.
        assert_eq!(client.send("vCont;c:9"), "E01");
        assert_eq!(client.send("vCont;r"), "E01");
        let stop = client.send("vCont;s:1");
        assert_eq!(stop, "T05rwatch:1000;thread:1;", "{stop}");
        // Remove the watchpoint: the next step is a plain stop.
        assert_eq!(client.send("z3,1000,4"), "OK");
        let stop = client.send("s");
        assert_eq!(stop, "S05thread:1;", "{stop}");
        let rcmd = format!("qRcmd,{}", hex_encode(b"watch"));
        let reply = client.send(&rcmd);
        let text = String::from_utf8(hex_decode(&reply).unwrap()).unwrap();
        assert!(text.contains("no breakpoints or watchpoints"), "{text}");
        let _ = client.send("k");
        let result = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            result.outcome,
            SystemOutcome::Failed("killed by GDB".to_string())
        );
    }

    #[test]
    fn binary_escape_round_trip() {
        assert_eq!(unescape_binary(&[]), Some(vec![]));
        assert_eq!(unescape_binary(b"abc"), Some(b"abc".to_vec()));
        // $, #, }, and 0x7d itself are escaped as 0x7d, byte^0x20.
        let raw = vec![0x24, 0x23, 0x7d, 0x7e, 0x00, 0xff, 0x11];
        let escaped = escape_binary(&raw);
        assert_eq!(unescape_binary(&escaped), Some(raw));
        assert_eq!(unescape_binary(&[0x7d]), None); // trailing escape
        assert_eq!(unescape_binary(&[0x41, 0x7d]), None);
    }

    #[test]
    fn gdb_x_binary_write() {
        let (port, rx) = run_server();
        let mut client = TestClient::connect(port);
        // Plain binary bytes, including non-UTF-8 values.
        let mut packet = b"X1000,4:".to_vec();
        packet.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(client.send_raw(&packet), "OK");
        assert_eq!(client.send("m1000,4"), "deadbeef");
        // Escaped bytes: $ # } 0x7d 0x00 0xff must survive.
        let data = vec![0x24, 0x23, 0x7d, 0x00, 0xff, 0x41];
        let mut packet = b"X1000,6:".to_vec();
        packet.extend_from_slice(&escape_binary(&data));
        assert_eq!(client.send_raw(&packet), "OK");
        assert_eq!(client.send("m1000,6"), "24237d00ff41");
        // Length mismatch, bad address, and trailing escape.
        let mut packet = b"X1000,4:".to_vec();
        packet.extend_from_slice(&[0x01, 0x02]);
        assert_eq!(client.send_raw(&packet), "E01");
        assert_eq!(client.send_raw(b"Xzzzz,4:deadbeef"), "E01");
        let mut packet = b"X1000,1:".to_vec();
        packet.push(0x7d);
        assert_eq!(client.send_raw(&packet), "E01");
        // Out of range.
        let mut packet = b"X9000,4:".to_vec();
        packet.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]);
        assert_eq!(client.send_raw(&packet), "E01");
        let _ = client.send("k");
        let result = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            result.outcome,
            SystemOutcome::Failed("killed by GDB".to_string())
        );
    }

    #[test]
    fn ctrl_c_then_query_works() {
        // Regression test for a live-proof failure: the Ctrl-C
        // byte the continue poll consumed stayed queued, so the
        // next packet read re-reported it as a second interrupt
        // and the client's `g` got a stop packet (`$`) where it
        // expected its ack (`+`). The `g` after the interrupt
        // must return registers.
        let (port, rx) = run_server_with_budget(100_000_000);
        let mut client = TestClient::connect(port);
        let mut intr = client.stream.try_clone().unwrap();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            let _ = intr.write_all(b"\x03");
        });
        let stop = client.send("c");
        assert_eq!(stop, "S05thread:1;");
        let g = client.send("g");
        let regs = regs_from_hex(&g).unwrap();
        assert!(regs[GDB_REG_PC] > 0x1000);
        let _ = client.send("k");
        let _ = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn ctrl_c_after_run_already_ended_is_ignored() {
        // Live-proof failure #2: the run ended on its step
        // budget before the client's Ctrl-C arrived, so the
        // client already had a stop reply queued — and the
        // extra stop the stub sent for the late Ctrl-C landed
        // in front of the ack for its next packet (`g` got `$`
        // where it expected `+`). A late Ctrl-C must be
        // ignored, not answered with another stop.
        let (port, rx) = run_server_with_budget(10);
        let mut client = TestClient::connect(port);
        let stop = client.send("c");
        assert_eq!(stop, "S05thread:1;");
        // The run already ended (budget 10); send a late Ctrl-C,
        // then a query: it must be answered, not pre-empted by
        // a second stop reply.
        let mut intr = client.stream.try_clone().unwrap();
        intr.write_all(b"\x03").unwrap();
        let g = client.send("g");
        let regs = regs_from_hex(&g).unwrap();
        assert!(regs[GDB_REG_PC] > 0x1000);
        let _ = client.send("k");
        let _ = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}
