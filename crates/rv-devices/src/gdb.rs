//! GDB remote serial protocol stub (Tier 2, Stage 1).
//!
//! Off by default: the CLI enables it with `--gdb-port <port>`
//! (system / kernel mode only). The stub listens on
//! `127.0.0.1:<port>`, accepts one client, and speaks the GDB
//! remote protocol over TCP (the `$payload#<checksum>` framing,
//! `+`/`-` acks, `QStartNoAckMode`, Ctrl-C interrupt).
//!
//! Supported packets (RISC-V rv64, 66 registers: x0-x31, pc,
//! f0-f31, fcsr — the layout real `gdb-multiarch` expects for
//! riscv64 when no target description is supplied; the stub also
//! answers `qXfer:features:read:target.xml` with the same layout):
//!
//! * `?` — halt reason (`S05`, SIGTRAP).
//! * `qSupported`, `QStartNoAckMode`, `qXfer:features:read:target.xml`.
//! * `qfThreadInfo` / `qsThreadInfo`, `Hc` / `Hg`, `T` — harts
//!   are GDB threads (thread id = hart id + 1; GDB thread 0 is
//!   reserved, so hart 0 is thread 1). `Hc-1` / `Hg-1` mean all.
//! * `g` / `G`, `p` / `P` — register read/write (little-endian
//!   8-byte values, hex-encoded).
//! * `m` / `M` — memory read/write **through Sv39 translation**
//!   (virtual addresses, as the guest sees them), byte by byte
//!   so a read may cross a page boundary.
//! * `c` / `s` / `vCont` — continue (all harts, round-robin,
//!   exactly the sequential runner's interleaving) and
//!   single-step (current hart only). A continue stops on a
//!   breakpoint, a Ctrl-C, a guest halt/failure, or the step
//!   budget.
//! * `Z0` / `z0`, `Z1` / `z1` — software breakpoints. They are
//!   **not** patched into guest memory (no `ebreak` overwrite, no
//!   restore dance): the stub records the address and stops the
//!   run when a hart's pc lands on it. That keeps a breakpoint
//!   invisible to the guest and correct across the decode cache.
//! * `qRcmd` monitor commands (the physical-memory diagnostic):
//!   `phys <addr> <len>` reads **physical** memory (no
//!   translation), `pte <va>` / `walk <va>` prints the Sv39
//!   PTE chain for a VA, `satp` prints the current hart's satp,
//!   `info` prints hart count + pcs, `help` lists them. This is
//!   the diagnostic the Linux `__delay` stall needs: attach,
//!   `monitor pte 0xffffffff80c02f58`, then
//!   `monitor phys 0x80e02f58 4`.
//! * `k` / `D` — kill / detach: both end the run (the stub does
//!   not keep the guest running headless after detach in this
//!   stage — see the limits below).
//!
//! Limits (Stage 1): single-threaded only — `--parallel` is
//! ignored with a warning when the stub is on, because the
//! stub steps the harts itself round-robin. No hardware
//! breakpoints/watchpoints (`Z2`/`Z3`/`Z4` are refused), no
//! `X` binary-memory writes, no reverse execution, no
//! non-stop mode, no symbol lookup (`qSymbol` is answered
//! `OK` and ignored). The stub binds loopback only; do not
//! expose the port beyond the machine running the emulator.

use std::collections::{HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use rv_core::PteWalk;

use crate::system::{SystemOutcome, SystemRunResult};

/// Register count in the `g` packet: 32 GPRs + pc + 32 FP regs
/// + fcsr.
pub const GDB_REG_COUNT: usize = 66;
/// Index of `pc` in the register list.
pub const GDB_REG_PC: usize = 32;
/// Index of `fcsr` in the register list.
pub const GDB_REG_FCSR: usize = 65;

/// Minimal riscv64 target description, matching the `g` layout
/// above (x0-x31, pc, f0-f31, fcsr). Sent for
/// `qXfer:features:read:target.xml`.
pub const TARGET_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
<architecture>riscv:rv64</architecture>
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
<reg name="fcsr" bitsize="32" type="int" regnum="65"/>
</feature>
</target>"#;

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
}

/// GDB packet checksum: sum of the payload bytes mod 256.
pub fn packet_checksum(payload: &[u8]) -> u8 {
    payload.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

/// Encode `payload` as one `$...#xx` packet (no ack handling).
pub fn encode_packet(payload: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.push(b'$');
    out.extend_from_slice(payload.as_bytes());
    out.push(b'#');
    let sum = packet_checksum(payload.as_bytes());
    out.extend_from_slice(format!("{sum:02x}").as_bytes());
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

/// Encode the 66 registers as one `g`-packet payload: each
/// register little-endian, 8 bytes (`fcsr` is 32 bits in the
/// target description but is sent as 8 bytes — GDB reads the
/// low 4; QEMU does the same).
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

/// What [`GdbServer::read_packet`] returned.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Incoming {
    /// A complete packet payload.
    Packet(String),
    /// A Ctrl-C byte (0x03) arrived outside a packet.
    Interrupt,
    /// The client closed the connection.
    Closed,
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
        }
    }

    /// Read one raw byte, from the pending buffer first.
    /// `timeout` is applied to the socket read (None = block).
    fn read_byte(&mut self, timeout: Option<Duration>) -> std::io::Result<Option<u8>> {
        if let Some(b) = self.pending.pop_front() {
            return Ok(Some(b));
        }
        self.stream.set_read_timeout(timeout)?;
        let mut buf = [0u8; 1];
        match self.stream.read(&mut buf) {
            Ok(0) => Ok(None), // EOF
            Ok(_) => Ok(Some(buf[0])),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Read one packet payload (blocking). Handles `+`/`-` acks
    /// from the client, checksum failures (NACK + retry), and a
    /// Ctrl-C byte arriving outside a packet.
    fn read_packet(&mut self) -> std::io::Result<Incoming> {
        loop {
            // Find the start of a packet, skipping acks.
            let b = match self.read_byte(None)? {
                None => return Ok(Incoming::Closed),
                Some(b) => b,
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
            let text = String::from_utf8_lossy(&payload).into_owned();
            return Ok(Incoming::Packet(text));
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
    /// so the next `read_packet` sees them. Returns true when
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
    /// `read_packet` would report a second, stale interrupt and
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

    /// Handle one `qRcmd` monitor command; returns the text to
    /// send back (hex-encoded by the caller).
    fn monitor<T: GdbTarget>(&mut self, target: &mut T, cmd: &str) -> String {
        let parts: Vec<&str> = cmd.split_whitespace().collect();
        match parts.as_slice() {
            [] => "empty monitor command".to_string(),
            ["help"] => {
                "monitor commands: phys <addr> <len> | pte <va> | walk <va> | satp | info | help"
                    .to_string()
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
        packet: &str,
    ) -> std::io::Result<QueryAction> {
        let reply = |s: &str| Ok(QueryAction::Reply(s.to_string()));
        if packet == "?" {
            return reply(&self.stop_reply());
        }
        if let Some(rest) = packet.strip_prefix("qSupported") {
            let _ = rest;
            return reply("PacketSize=4096;QStartNoAckMode+;QThreadInfo+;vContSupported+;swbreak+;hwbreak-;qXfer:features:read+");
        }
        if packet == "QStartNoAckMode" {
            self.no_ack = true;
            return reply("OK");
        }
        if packet == "!" {
            return reply("OK");
        }
        if let Some(rest) = packet.strip_prefix("qXfer:features:read:target.xml:") {
            // `offset,length` after the colon; the whole xml fits
            // in one reply for any sane length.
            let mut it = rest.split(',');
            let offset: usize = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            let _len: usize = it.next().and_then(|s| s.parse().ok()).unwrap_or(4096);
            if offset >= TARGET_XML.len() {
                return reply("l");
            }
            return reply(&format!("l{}", &TARGET_XML[offset..]));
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
            let (Some(addr), Some(len)) = (parse_hex_u64(addr), len.parse::<usize>().ok()) else {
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
            let (Some(addr), Some(len)) = (parse_hex_u64(addr), len.parse::<usize>().ok()) else {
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
        if packet.starts_with('Z') || packet.starts_with('z') {
            return reply("E01"); // Z2/Z3/Z4: watchpoints unsupported
        }
        if packet == "vCont?" {
            return reply("vCont;c;s;t");
        }
        if let Some(rest) = packet.strip_prefix("vCont;") {
            // First action wins; `c`/`s` optionally carry a thread
            // (`c:1`, `s:2`) which this stub ignores (continue /
            // step always apply to the current hart / all harts).
            let first = rest.split(';').next().unwrap_or("");
            if first == "c" || first.starts_with("c:") {
                return Ok(QueryAction::Run(RunKind::Continue));
            }
            if first == "s" || first.starts_with("s:") {
                return Ok(QueryAction::Run(RunKind::Step));
            }
            if first == "t" {
                return reply("OK");
            }
            return reply("E01");
        }
        if packet == "c" || packet.starts_with("c") && parse_hex_u64(&packet[1..]).is_some() {
            if packet.len() > 1 {
                if let Some(addr) = parse_hex_u64(&packet[1..]) {
                    target.set_reg(self.current_hart, GDB_REG_PC, addr);
                }
            }
            return Ok(QueryAction::Run(RunKind::Continue));
        }
        if packet == "s" || packet.starts_with("s") && parse_hex_u64(&packet[1..]).is_some() {
            if packet.len() > 1 {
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
        if packet.starts_with('q') || packet.starts_with('Q') {
            return reply(""); // unknown query: not supported
        }
        reply("E01")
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

    /// `Z0`/`z0` (and `Z1`/`z1`): `addr,kind` — record or drop
    /// the address in the breakpoint set.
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
            let incoming = match self.read_packet() {
                Ok(i) => i,
                Err(_) => {
                    return SystemRunResult {
                        outcome: SystemOutcome::Failed("GDB client disconnected".to_string()),
                        steps,
                    };
                }
            };
            let packet = match incoming {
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
                            if self.send_packet(&self.stop_reply()).is_err() {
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
                                if let Some(hart) = target.breakpoint_hit(&self.breakpoints) {
                                    self.current_hart = hart;
                                    break;
                                }
                                if steps >= max_steps {
                                    ended = Some(SystemOutcome::MaxSteps);
                                    break;
                                }
                                if rounds.is_multiple_of(256) && self.poll_client() {
                                    break;
                                }
                            }
                            // The poll consumed the Ctrl-C that
                            // stopped this run; drop it so it is
                            // not re-reported as a second interrupt.
                            self.discard_pending_interrupts();
                            if self.send_packet(&self.stop_reply()).is_err() {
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
    /// emulator.
    struct FakeTarget {
        regs: [u64; GDB_REG_COUNT],
        mem: Vec<u8>,
    }

    impl FakeTarget {
        fn new() -> Self {
            let mut regs = [0u64; GDB_REG_COUNT];
            regs[GDB_REG_PC] = 0x1000;
            regs[10] = 0x42;
            Self {
                regs,
                mem: vec![0x11; 8192],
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
            (None, 1)
        }
        fn step_single(&mut self, _hart: usize, _blocks: bool) -> (Option<SystemOutcome>, u64) {
            self.regs[GDB_REG_PC] = self.regs[GDB_REG_PC].wrapping_add(4);
            (None, 1)
        }
        fn breakpoint_hit(&self, breakpoints: &HashSet<u64>) -> Option<usize> {
            if breakpoints.contains(&self.regs[GDB_REG_PC]) {
                Some(0)
            } else {
                None
            }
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
            self.stream.write_all(&encode_packet(payload)).unwrap();
            // Stub acks our packet with '+'.
            let mut buf = [0u8; 1];
            self.stream.read_exact(&mut buf).unwrap();
            assert_eq!(buf[0], b'+', "expected ack for {payload}");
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
        assert_eq!(client.send("Z2,1000,4"), "E01"); // watchpoint refused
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
        // next `read_packet` re-reported it as a second interrupt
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
