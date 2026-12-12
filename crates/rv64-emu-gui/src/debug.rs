//! Shared debug types (stage 4): the breakpoint / watchpoint
//! configuration the Debug pane owns, the snapshots the
//! emulator thread returns, and the monitor-line parsing
//! helpers. The pane owns the lists; the thread owns the
//! armed copies it checks while running.

use rv_core::WatchpointKind;

use crate::disasm::DisasmLine;

/// One instruction breakpoint, as configured in the pane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BreakpointCfg {
    pub id: u64,
    pub addr: u64,
    pub enabled: bool,
    pub hits: u64,
}

/// One data watchpoint, as configured in the pane. The range
/// is guest virtual addresses (the core checks the
/// translating bus's data path, exactly like the GDB stub's
/// Z3/Z4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchpointCfg {
    pub id: u64,
    pub addr: u64,
    pub kind: WatchpointKind,
    pub len: u64,
    pub enabled: bool,
    pub hits: u64,
}

impl WatchpointCfg {
    pub fn kind_label(&self) -> &'static str {
        match self.kind {
            WatchpointKind::Read => "read",
            WatchpointKind::Write => "write",
            WatchpointKind::Access => "access",
        }
    }
}

/// Why a debug run stopped. The guest is paused; the log
/// narrates this and the pane refreshes from a snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugStop {
    Breakpoint {
        id: u64,
        addr: u64,
        hart: usize,
    },
    Watchpoint {
        id: u64,
        addr: u64,
        kind: WatchpointKind,
        hart: usize,
        pc: u64,
    },
    RunUntil {
        addr: u64,
        hart: usize,
    },
}

impl DebugStop {
    pub fn describe(&self) -> String {
        match self {
            DebugStop::Breakpoint { addr, hart, .. } => {
                format!("Breakpoint hit at {addr:#x} on hart {hart} — paused.")
            }
            DebugStop::Watchpoint {
                addr,
                kind,
                hart,
                pc,
                ..
            } => {
                let kind = match kind {
                    WatchpointKind::Read => "read",
                    WatchpointKind::Write => "write",
                    WatchpointKind::Access => "access",
                };
                format!("Watchpoint hit: {kind} of {addr:#x} on hart {hart} (pc {pc:#x}) — paused.")
            }
            DebugStop::RunUntil { addr, hart } => {
                format!("Run-until reached {addr:#x} on hart {hart} — paused.")
            }
        }
    }
}

/// One hart's summary for the hart picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HartSummary {
    pub hart: usize,
    pub pc: u64,
    pub privilege: String,
    pub halted: bool,
    pub stopped: bool,
}

/// The selected hart's register state at snapshot time.
/// `regs` is the GDB layout: x0-x31, pc, f0-f31, fcsr, then
/// the CSRs in `rv_devices::gdb::CSR_REGS` order.
#[derive(Debug, Clone)]
pub struct HartDebug {
    pub hart: usize,
    pub pc: u64,
    pub privilege: String,
    pub cycles: u64,
    pub instret: u64,
    pub halted: bool,
    pub regs: Vec<u64>,
}

/// A hex memory window. `bytes` is per-byte optional:
/// unreadable / unmapped bytes are `None`, never zeros.
#[derive(Debug, Clone)]
pub struct MemoryWindow {
    pub addr: u64,
    pub physical: bool,
    pub bytes: Vec<Option<u8>>,
}

/// Everything the Debug pane renders, captured by the
/// emulator thread between chunks (so it is always a
/// consistent instant). `running` says whether the guest
/// was running when captured — the pane labels it honestly
/// instead of presenting stale numbers as current.
#[derive(Debug, Clone)]
pub struct DebugSnapshot {
    pub loaded: bool,
    pub system_mode: bool,
    pub running: bool,
    pub harts: Vec<HartSummary>,
    pub selected: Option<HartDebug>,
    pub disasm: Vec<DisasmLine>,
    pub disasm_anchor: u64,
    pub memory: Option<MemoryWindow>,
}

/// What the pane asks the thread to capture.
#[derive(Debug, Clone, Copy, Default)]
pub struct SnapshotRequest {
    pub hart: usize,
    /// Disassembly window start; `None` = follow the hart's pc.
    pub disasm_anchor: Option<u64>,
    pub mem_addr: u64,
    pub mem_physical: bool,
}

/// Parse an address the way the monitor and the pane fields
/// accept it: hex, with an optional `0x` prefix (the stub's
/// monitor is hex-only; this is the same rule, friendlier).
pub fn parse_addr(text: &str) -> Option<u64> {
    let text = text.trim();
    let hex = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    if hex.is_empty() {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Parse a length: decimal, as the stub's `phys` does.
pub fn parse_len(text: &str) -> Option<usize> {
    text.trim().parse::<usize>().ok()
}

/// Format bytes as hexdump lines: address, hex, ASCII.
/// Unreadable bytes show as `??` / `.`.
pub fn hexdump(addr: u64, bytes: &[Option<u8>]) -> Vec<String> {
    let mut lines = Vec::new();
    for (i, chunk) in bytes.chunks(16).enumerate() {
        let mut hex = String::new();
        let mut ascii = String::new();
        for (j, b) in chunk.iter().enumerate() {
            if j == 8 {
                hex.push(' ');
            }
            match b {
                Some(b) => {
                    hex.push_str(&format!("{b:02x} "));
                    ascii.push(if b.is_ascii_graphic() || *b == b' ' {
                        *b as char
                    } else {
                        '.'
                    });
                }
                None => {
                    hex.push_str("?? ");
                    ascii.push('.');
                }
            }
        }
        lines.push(format!(
            "{:#018x}  {:<49} |{}|",
            addr.wrapping_add((i * 16) as u64),
            hex.trim_end(),
            ascii
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_parse_hex_with_or_without_prefix() {
        assert_eq!(parse_addr("0x80200000"), Some(0x8020_0000));
        assert_eq!(parse_addr("ffffffff80c02f58"), Some(0xffff_ffff_80c0_2f58));
        assert_eq!(parse_addr(" 0X1000 "), Some(0x1000));
        assert_eq!(parse_addr(""), None);
        assert_eq!(parse_addr("0x"), None);
        assert_eq!(parse_addr("xyz"), None);
    }

    #[test]
    fn hexdump_marks_unreadable_bytes() {
        let bytes: Vec<Option<u8>> = vec![Some(b'h'), Some(b'i'), None, Some(0)];
        let lines = hexdump(0x1000, &bytes);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("68 69 ?? 00"), "{}", lines[0]);
        assert!(lines[0].contains("|hi..|"), "{}", lines[0]);
    }
}
