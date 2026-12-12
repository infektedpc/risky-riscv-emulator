//! Compact RV64 disassembler for the Debug pane (stage 4).
//!
//! No disassembler existed in the tree, so this formats
//! `rv_core::decode` output. Coverage, honestly: RV64I/M/A/F/D
//! and the B / Zicond / Zba / Zbb / Zbs / Zacas / Zabha /
//! Zicbom / Zicboz / H forms the core decodes get real
//! mnemonics; compressed instructions are shown in their
//! expanded form (`addi a0, a0, 1`, not `c.addi a0, 1`);
//! vector loads/stores get the common `vle`/`vse` family
//! names, vector arithmetic renders structured
//! (`vop funct6=…`) rather than guessing from a 64-entry
//! table; anything unknown or reserved renders as
//! `.word` / `.half`, never a guessed mnemonic.

use rv_core::{decode, expand_compressed, CsrOp, CsrSrc, Instruction};

/// ABI register names, x0..x31.
pub const REG_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

fn r(n: usize) -> &'static str {
    REG_NAMES.get(n).copied().unwrap_or("x?")
}

fn fr(n: usize) -> String {
    format!("f{n}")
}

/// One disassembled line. `text` is the formatted instruction
/// (or `.word` / `.half` / `<unreadable>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisasmLine {
    pub addr: u64,
    pub raw: u32,
    pub len: u64,
    pub text: String,
}

/// Disassemble a window of possibly-partial bytes starting at
/// `addr`. Stops at the first unreadable halfword (emitting
/// one `<unreadable>` line) or when the bytes run out.
pub fn disassemble(addr: u64, bytes: &[Option<u8>]) -> Vec<DisasmLine> {
    let mut lines = Vec::new();
    let mut off = 0usize;
    while off + 2 <= bytes.len() {
        let at = addr.wrapping_add(off as u64);
        let (Some(lo), Some(hi)) = (bytes[off], bytes[off + 1]) else {
            lines.push(DisasmLine {
                addr: at,
                raw: 0,
                len: 2,
                text: "<unreadable>".to_string(),
            });
            break;
        };
        let half = u16::from_le_bytes([lo, hi]);
        if half & 0x3 != 0x3 {
            // Compressed (or illegal 16-bit).
            let text = match expand_compressed(half) {
                Some(word) => format_instr(at, word),
                None => format!(".half {half:#06x}"),
            };
            lines.push(DisasmLine {
                addr: at,
                raw: half as u32,
                len: 2,
                text,
            });
            off += 2;
            continue;
        }
        if off + 4 > bytes.len() {
            lines.push(DisasmLine {
                addr: at,
                raw: half as u32,
                len: 2,
                text: format!(".half {half:#06x}"),
            });
            break;
        }
        let (Some(b2), Some(b3)) = (bytes[off + 2], bytes[off + 3]) else {
            lines.push(DisasmLine {
                addr: at,
                raw: half as u32,
                len: 2,
                text: "<unreadable>".to_string(),
            });
            break;
        };
        let raw = u32::from_le_bytes([lo, hi, b2, b3]);
        lines.push(DisasmLine {
            addr: at,
            raw,
            len: 4,
            text: format_instr(at, raw),
        });
        off += 4;
    }
    lines
}

/// CSR name for the common CSRs; hex for the rest (the same
/// thing objdump does for CSRs it does not know).
fn csr_name(csr: u16) -> String {
    if let Some((name, _)) = rv_devices::gdb::CSR_REGS.iter().find(|(_, a)| *a == csr) {
        return name.to_string();
    }
    let name = match csr {
        0x001 => "fflags",
        0x002 => "frm",
        0x003 => "fcsr",
        0x008 => "vstart",
        0x009 => "vxsat",
        0x00a => "vxrm",
        0x00f => "vcsr",
        0xc20 => "vl",
        0xc21 => "vtype",
        0xc22 => "vlenb",
        0x200 => "vsstatus",
        0x204 => "vsie",
        0x205 => "vstvec",
        0x240 => "vsscratch",
        0x241 => "vsepc",
        0x242 => "vscause",
        0x243 => "vstval",
        0x244 => "vsip",
        0x280 => "vsatp",
        0x600 => "hstatus",
        0x602 => "hedeleg",
        0x603 => "hideleg",
        0x604 => "hie",
        0x606 => "hcounteren",
        0x607 => "hgeie",
        0x60a => "henvcfg",
        0x643 => "htval",
        0x644 => "hip",
        0x645 => "hvip",
        0x64a => "htinst",
        0x680 => "hgatp",
        0xe12 => "hgeip",
        _ => return format!("{csr:#x}"),
    };
    name.to_string()
}

/// Format one 32-bit instruction word at `pc`. Unknown or
/// reserved encodings render as `.word`.
pub fn format_instr(pc: u64, raw: u32) -> String {
    let word = || format!(".word {raw:#010x}");
    match decode(raw) {
        Instruction::Lui { rd, imm } => format!("lui {}, {:#x}", r(rd), (imm >> 12) & 0xf_ffff),
        Instruction::Auipc { rd, imm } => format!("auipc {}, {:#x}", r(rd), (imm >> 12) & 0xf_ffff),
        Instruction::Jal { rd, imm } => {
            let target = pc.wrapping_add(imm as u64);
            if rd == 0 {
                format!("j {target:#x}")
            } else {
                format!("jal {}, {target:#x}", r(rd))
            }
        }
        Instruction::Jalr { rd, rs1, imm } => {
            if rd == 0 && rs1 == 1 && imm == 0 {
                "ret".to_string()
            } else if rd == 0 && imm == 0 {
                format!("jr {}", r(rs1))
            } else {
                format!("jalr {}, {imm}({})", r(rd), r(rs1))
            }
        }
        Instruction::Branch {
            funct3,
            rs1,
            rs2,
            imm,
        } => {
            let target = pc.wrapping_add(imm as u64);
            // Zero-compare pseudo forms, as objdump prints them.
            let pseudo = match (funct3, rs1, rs2) {
                (0, _, 0) => Some(format!("beqz {}, {target:#x}", r(rs1))),
                (1, _, 0) => Some(format!("bnez {}, {target:#x}", r(rs1))),
                (4, _, 0) => Some(format!("bltz {}, {target:#x}", r(rs1))),
                (5, _, 0) => Some(format!("bgez {}, {target:#x}", r(rs1))),
                (4, 0, _) => Some(format!("bgtz {}, {target:#x}", r(rs2))),
                (5, 0, _) => Some(format!("blez {}, {target:#x}", r(rs2))),
                _ => None,
            };
            if let Some(p) = pseudo {
                return p;
            }
            let name = match funct3 {
                0 => "beq",
                1 => "bne",
                4 => "blt",
                5 => "bge",
                6 => "bltu",
                7 => "bgeu",
                _ => return word(),
            };
            format!("{name} {}, {}, {target:#x}", r(rs1), r(rs2))
        }
        Instruction::Load {
            funct3,
            rd,
            rs1,
            imm,
        } => {
            let name = match funct3 {
                0 => "lb",
                1 => "lh",
                2 => "lw",
                3 => "ld",
                4 => "lbu",
                5 => "lhu",
                6 => "lwu",
                _ => return word(),
            };
            format!("{name} {}, {imm}({})", r(rd), r(rs1))
        }
        Instruction::Store {
            funct3,
            rs1,
            rs2,
            imm,
        } => {
            let name = match funct3 {
                0 => "sb",
                1 => "sh",
                2 => "sw",
                3 => "sd",
                _ => return word(),
            };
            format!("{name} {}, {imm}({})", r(rs2), r(rs1))
        }
        Instruction::OpImm {
            funct3,
            funct7,
            rd,
            rs1,
            imm,
        } => op_imm(funct3, funct7, rd, rs1, imm).unwrap_or_else(word),
        Instruction::OpImmW {
            funct3,
            funct7,
            rd,
            rs1,
            imm,
        } => op_imm_w(funct3, funct7, rd, rs1, imm).unwrap_or_else(word),
        Instruction::Op {
            funct3,
            funct7,
            rd,
            rs1,
            rs2,
        } => op(funct3, funct7, rd, rs1, rs2, false).unwrap_or_else(word),
        Instruction::OpW {
            funct3,
            funct7,
            rd,
            rs1,
            rs2,
        } => op(funct3, funct7, rd, rs1, rs2, true).unwrap_or_else(word),
        Instruction::Fence => "fence".to_string(),
        Instruction::FenceI => "fence.i".to_string(),
        Instruction::Ecall => "ecall".to_string(),
        Instruction::Ebreak => "ebreak".to_string(),
        Instruction::Mret => "mret".to_string(),
        Instruction::Sret => "sret".to_string(),
        Instruction::Wfi => "wfi".to_string(),
        Instruction::SfenceVma { rs1, rs2 } => {
            format!("sfence.vma {}, {}", r(rs1), r(rs2))
        }
        Instruction::Hret => "hret".to_string(),
        Instruction::Hfence { gvma, rs1, rs2 } => format!(
            "{} {}, {}",
            if gvma { "hfence.gvma" } else { "hfence.vvma" },
            r(rs1),
            r(rs2)
        ),
        Instruction::Hlv { kind, rd, rs1 } => {
            let name = match kind {
                0 => "hlv.b",
                1 => "hlv.bu",
                2 => "hlv.h",
                3 => "hlv.hu",
                4 => "hlv.w",
                5 => "hlv.wu",
                6 => "hlv.d",
                7 => "hlvx.hu",
                8 => "hlvx.wu",
                _ => return word(),
            };
            format!("{name} {}, ({})", r(rd), r(rs1))
        }
        Instruction::Hsv { kind, rs1, rs2 } => {
            let name = match kind {
                0 => "hsv.b",
                1 => "hsv.h",
                2 => "hsv.w",
                3 => "hsv.d",
                _ => return word(),
            };
            format!("{name} {}, ({})", r(rs2), r(rs1))
        }
        Instruction::Mop { rd } => format!("mop.r {}", r(rd)),
        Instruction::Csr { op, csr, rd, src } => {
            let base = match op {
                CsrOp::Write => "csrrw",
                CsrOp::Set => "csrrs",
                CsrOp::Clear => "csrrc",
            };
            match src {
                CsrSrc::Reg(rs1) => {
                    // csrr pseudo: csrrs rd, csr, zero.
                    if op == CsrOp::Set && rs1 == 0 {
                        format!("csrr {}, {}", r(rd), csr_name(csr))
                    } else {
                        format!("{base} {}, {}, {}", r(rd), csr_name(csr), r(rs1))
                    }
                }
                CsrSrc::Imm(zimm) => format!("{base}i {}, {}, {zimm}", r(rd), csr_name(csr)),
            }
        }
        Instruction::Amo {
            funct3,
            funct5,
            aq,
            rl,
            rd,
            rs1,
            rs2,
        } => {
            let width = match funct3 {
                0 => "b",
                1 => "h",
                2 => "w",
                3 => "d",
                4 => "q",
                _ => return word(),
            };
            let order = match (aq, rl) {
                (true, true) => ".aqrl",
                (true, false) => ".aq",
                (false, true) => ".rl",
                (false, false) => "",
            };
            match funct5 {
                2 => format!("lr.{width}{order} {}, ({})", r(rd), r(rs1)),
                3 => format!("sc.{width}{order} {}, {}, ({})", r(rd), r(rs2), r(rs1)),
                _ => {
                    let name = match funct5 {
                        0 => "amoadd",
                        1 => "amoswap",
                        4 => "amoxor",
                        5 => "amocas",
                        8 => "amoor",
                        12 => "amoand",
                        16 => "amomin",
                        20 => "amomax",
                        24 => "amominu",
                        28 => "amomaxu",
                        _ => return word(),
                    };
                    format!("{name}.{width}{order} {}, {}, ({})", r(rd), r(rs2), r(rs1))
                }
            }
        }
        Instruction::FloatLoad {
            rd,
            rs1,
            imm,
            is_double,
            is_half,
        } => {
            let name = if is_half {
                "flh"
            } else if is_double {
                "fld"
            } else {
                "flw"
            };
            format!("{name} {}, {imm}({})", fr(rd), r(rs1))
        }
        Instruction::FloatStore {
            rs1,
            rs2,
            imm,
            is_double,
            is_half,
        } => {
            let name = if is_half {
                "fsh"
            } else if is_double {
                "fsd"
            } else {
                "fsw"
            };
            format!("{name} {}, {imm}({})", fr(rs2), r(rs1))
        }
        Instruction::Fma {
            opcode,
            rd,
            rs1,
            rs2,
            rs3,
            is_double,
            ..
        } => {
            let name = match opcode {
                0x43 => "fmadd",
                0x47 => "fmsub",
                0x4b => "fnmsub",
                0x4f => "fnmadd",
                _ => return word(),
            };
            format!(
                "{name}.{} {}, {}, {}, {}",
                if is_double { "d" } else { "s" },
                fr(rd),
                fr(rs1),
                fr(rs2),
                fr(rs3)
            )
        }
        Instruction::FloatOp {
            funct7,
            funct3,
            rd,
            rs1,
            rs2,
        } => float_op(funct7, funct3, rd, rs1, rs2).unwrap_or_else(word),
        Instruction::Cbo { funct7, rs1 } => {
            let name = match funct7 {
                0 => "cbo.inval",
                1 => "cbo.clean",
                2 => "cbo.flush",
                4 => "cbo.zero",
                _ => return word(),
            };
            format!("{name} ({})", r(rs1))
        }
        Instruction::VSet {
            kind,
            rd,
            rs1,
            rs2,
            imm,
        } => match kind {
            0 => format!("vsetvli {}, {}, {:#x}", r(rd), r(rs1), imm),
            1 => format!("vsetivli {}, {}, {:#x}", r(rd), rs1, imm),
            2 => format!("vsetvl {}, {}, {}", r(rd), r(rs1), r(rs2)),
            _ => word(),
        },
        Instruction::VLoad {
            eew,
            nf,
            mop,
            vm,
            vd,
            rs1,
            vs2,
        } => vector_mem(true, eew, nf, mop, vm, vd, rs1, vs2),
        Instruction::VStore {
            eew,
            nf,
            mop,
            vm,
            vd,
            rs1,
            vs2,
        } => vector_mem(false, eew, nf, mop, vm, vd, rs1, vs2),
        Instruction::VOp {
            funct6,
            funct3,
            vm,
            vd,
            vs1,
            vs2,
        } => format!(
            "vop funct6={funct6} funct3={funct3} vd=v{vd} vs1={vs1} vs2=v{vs2} vm={}",
            vm as u8
        ),
        Instruction::Illegal(_) => word(),
    }
}

fn op_imm(funct3: u32, funct7: u32, rd: usize, rs1: usize, imm: i64) -> Option<String> {
    let shamt = imm & 63;
    let sel = imm & 31;
    Some(match funct3 {
        0 => {
            if rd == 0 && rs1 == 0 && imm == 0 {
                "nop".to_string()
            } else if imm == 0 {
                format!("mv {}, {}", r(rd), r(rs1))
            } else if rs1 == 0 {
                format!("li {}, {imm}", r(rd))
            } else {
                format!("addi {}, {}, {imm}", r(rd), r(rs1))
            }
        }
        2 => {
            if imm == 1 {
                format!("seqz {}, {}", r(rd), r(rs1))
            } else {
                format!("slti {}, {}, {imm}", r(rd), r(rs1))
            }
        }
        3 => {
            if imm == 1 {
                format!("snez {}, {}", r(rd), r(rs1))
            } else {
                format!("sltiu {}, {}, {imm}", r(rd), r(rs1))
            }
        }
        4 => {
            if imm == -1 {
                format!("not {}, {}", r(rd), r(rs1))
            } else {
                format!("xori {}, {}, {imm}", r(rd), r(rs1))
            }
        }
        6 => format!("ori {}, {}, {imm}", r(rd), r(rs1)),
        7 => format!("andi {}, {}, {imm}", r(rd), r(rs1)),
        1 => match funct7 {
            0x00 | 0x01 => format!("slli {}, {}, {shamt}", r(rd), r(rs1)),
            0x14 | 0x15 => format!("bseti {}, {}, {shamt}", r(rd), r(rs1)),
            0x24 | 0x25 => format!("bclri {}, {}, {shamt}", r(rd), r(rs1)),
            0x34 | 0x35 => format!("binvi {}, {}, {shamt}", r(rd), r(rs1)),
            0x30 => {
                let name = match sel {
                    0 => "clz",
                    1 => "ctz",
                    2 => "cpop",
                    4 => "sext.b",
                    5 => "sext.h",
                    _ => return None,
                };
                format!("{name} {}, {}", r(rd), r(rs1))
            }
            _ => return None,
        },
        5 => match funct7 {
            0x00 | 0x01 => format!("srli {}, {}, {shamt}", r(rd), r(rs1)),
            0x20 | 0x21 => format!("srai {}, {}, {shamt}", r(rd), r(rs1)),
            0x30 | 0x31 => format!("rori {}, {}, {shamt}", r(rd), r(rs1)),
            0x24 | 0x25 => format!("bexti {}, {}, {shamt}", r(rd), r(rs1)),
            0x14 if sel == 7 => format!("orc.b {}, {}", r(rd), r(rs1)),
            0x35 if sel == 24 => format!("rev8 {}, {}", r(rd), r(rs1)),
            _ => return None,
        },
        _ => return None,
    })
}

fn op_imm_w(funct3: u32, funct7: u32, rd: usize, rs1: usize, imm: i64) -> Option<String> {
    let shamt = imm & 31;
    let sel = imm & 31;
    Some(match (funct3, funct7) {
        (0, _) => format!("addiw {}, {}, {imm}", r(rd), r(rs1)),
        (1, 0x00) => format!("slliw {}, {}, {shamt}", r(rd), r(rs1)),
        (1, 0x04 | 0x05) => format!("slli.uw {}, {}, {}", r(rd), r(rs1), imm & 63),
        (1, 0x30) => {
            let name = match sel {
                0 => "clzw",
                1 => "ctzw",
                2 => "cpopw",
                _ => return None,
            };
            format!("{name} {}, {}", r(rd), r(rs1))
        }
        (5, 0x00) => format!("srliw {}, {}, {shamt}", r(rd), r(rs1)),
        (5, 0x20) => format!("sraiw {}, {}, {shamt}", r(rd), r(rs1)),
        (5, 0x30) => format!("roriw {}, {}, {shamt}", r(rd), r(rs1)),
        _ => return None,
    })
}

fn op(funct3: u32, funct7: u32, rd: usize, rs1: usize, rs2: usize, w: bool) -> Option<String> {
    let name = match (funct7, funct3) {
        (0x00, 0) => "add",
        (0x00, 1) => "sll",
        (0x00, 2) if !w => "slt",
        (0x00, 3) if !w => "sltu",
        (0x00, 4) if !w => "xor",
        (0x00, 5) => "srl",
        (0x00, 6) if !w => "or",
        (0x00, 7) if !w => "and",
        (0x20, 0) => "sub",
        (0x20, 5) => "sra",
        (0x20, 4) if !w => "xnor",
        (0x20, 6) if !w => "orn",
        (0x20, 7) if !w => "andn",
        (0x01, 0) => "mul",
        (0x01, 1) if !w => "mulh",
        (0x01, 2) if !w => "mulhsu",
        (0x01, 3) if !w => "mulhu",
        (0x01, 4) => "div",
        (0x01, 5) => "divu",
        (0x01, 6) => "rem",
        (0x01, 7) => "remu",
        (0x10, 2) => "sh1add",
        (0x10, 4) => "sh2add",
        (0x10, 6) => "sh3add",
        (0x05, 4) if !w => "min",
        (0x05, 5) if !w => "max",
        (0x05, 6) if !w => "minu",
        (0x05, 7) if !w => "maxu",
        (0x07, 5) if !w => "czero.eqz",
        (0x07, 7) if !w => "czero.nez",
        (0x14, 1) if !w => "bset",
        (0x24, 1) if !w => "bclr",
        (0x24, 5) if !w => "bext",
        (0x34, 1) if !w => "binv",
        (0x30, 1) => "rol",
        (0x30, 5) => "ror",
        (0x04, 0) if w => "add.uw",
        (0x04, 4) if w => {
            // zext.h: rs2 field is zero in the encoding.
            if rs2 != 0 {
                return None;
            }
            return Some(format!("zext.h {}, {}", r(rd), r(rs1)));
        }
        _ => return None,
    };
    let name = if w {
        match name {
            "add.uw" | "sh1add" | "sh2add" | "sh3add" => format!("{name}.uw"),
            other => format!("{other}w"),
        }
    } else {
        name.to_string()
    };
    // add.uw already carries its suffix; the match above would
    // double it, so fix that one case back.
    let name = name.replace("add.uw.uw", "add.uw");
    Some(format!("{name} {}, {}, {}", r(rd), r(rs1), r(rs2)))
}

fn float_op(funct7: u32, funct3: u32, rd: usize, rs1: usize, rs2: usize) -> Option<String> {
    let fmt = match funct7 & 0x3 {
        0 => "s",
        1 => "d",
        2 => "h",
        _ => return None,
    };
    let sel = funct7 >> 2;
    Some(match sel {
        0x00 => format!("fadd.{fmt} {}, {}, {}", fr(rd), fr(rs1), fr(rs2)),
        0x01 => format!("fsub.{fmt} {}, {}, {}", fr(rd), fr(rs1), fr(rs2)),
        0x02 => format!("fmul.{fmt} {}, {}, {}", fr(rd), fr(rs1), fr(rs2)),
        0x03 => format!("fdiv.{fmt} {}, {}, {}", fr(rd), fr(rs1), fr(rs2)),
        0x0b if rs2 == 0 => format!("fsqrt.{fmt} {}, {}", fr(rd), fr(rs1)),
        0x04 => {
            let name = match funct3 {
                0 => "fsgnj",
                1 => "fsgnjn",
                2 => "fsgnjx",
                _ => return None,
            };
            format!("{name}.{fmt} {}, {}, {}", fr(rd), fr(rs1), fr(rs2))
        }
        0x05 => {
            let name = match funct3 {
                0 => "fmin",
                1 => "fmax",
                _ => return None,
            };
            format!("{name}.{fmt} {}, {}, {}", fr(rd), fr(rs1), fr(rs2))
        }
        0x14 => {
            let name = match funct3 {
                0 => "fle",
                1 => "flt",
                2 => "feq",
                _ => return None,
            };
            format!("{name}.{fmt} {}, {}, {}", r(rd), fr(rs1), fr(rs2))
        }
        0x1c if rs2 == 0 => match funct3 {
            0 => format!(
                "fmv.x.{} {}, {}",
                if fmt == "d" { "d" } else { "w" },
                r(rd),
                fr(rs1)
            ),
            1 => format!("fclass.{fmt} {}, {}", r(rd), fr(rs1)),
            _ => return None,
        },
        0x1e if funct3 == 0 => match rs2 {
            0 => format!(
                "fmv.{}.x {}, {}",
                if fmt == "d" { "d" } else { "w" },
                fr(rd),
                r(rs1)
            ),
            1 => format!("fli.{fmt} {}, {}", fr(rd), rs1),
            _ => return None,
        },
        // FCVT int <- fp (funct7 0x60/0x61) and fp <- int
        // (0x68/0x69); rs2 selects w/wu/l/lu.
        0x18 => {
            let dst = match rs2 {
                0 => "w",
                1 => "wu",
                2 => "l",
                3 => "lu",
                _ => return None,
            };
            format!("fcvt.{dst}.{fmt} {}, {}", r(rd), fr(rs1))
        }
        0x1a => {
            let src = match rs2 {
                0 => "w",
                1 => "wu",
                2 => "l",
                3 => "lu",
                _ => return None,
            };
            format!("fcvt.{fmt}.{src} {}, {}", fr(rd), r(rs1))
        }
        // FCVT fp <- fp: funct7 0x20/0x21/0x22, rs2 = source fmt.
        0x08 => {
            let src = match rs2 {
                0 => "s",
                1 => "d",
                2 => "h",
                _ => return None,
            };
            if src == fmt {
                return None;
            }
            format!("fcvt.{fmt}.{src} {}, {}", fr(rd), fr(rs1))
        }
        _ => return None,
    })
}

// The eight parameters are the encoding's own fields.
#[allow(clippy::too_many_arguments)]
fn vector_mem(
    load: bool,
    eew: u32,
    nf: u32,
    mop: u32,
    vm: bool,
    vd: usize,
    rs1: usize,
    vs2: usize,
) -> String {
    let mask = if vm { "" } else { ", v0.t" };
    let seg = if nf > 0 {
        format!("seg{}", nf + 1)
    } else {
        String::new()
    };
    let (name, operands) = match (load, mop) {
        (true, 0) if vs2 == 0 => (
            format!("vl{seg}e{eew}.v"),
            format!("v{vd}, ({}){mask}", r(rs1)),
        ),
        (false, 0) if vs2 == 0 => (
            format!("vs{seg}e{eew}.v"),
            format!("v{vd}, ({}){mask}", r(rs1)),
        ),
        (true, 2) => (
            format!("vl{seg}se{eew}.v"),
            format!("v{vd}, ({}), {}{mask}", r(rs1), r(vs2)),
        ),
        (false, 2) => (
            format!("vs{seg}se{eew}.v"),
            format!("v{vd}, ({}), {}{mask}", r(rs1), r(vs2)),
        ),
        (true, 1) => (
            format!("vl{seg}uxei{eew}.v"),
            format!("v{vd}, ({}), v{vs2}{mask}", r(rs1)),
        ),
        (true, 3) => (
            format!("vl{seg}oxei{eew}.v"),
            format!("v{vd}, ({}), v{vs2}{mask}", r(rs1)),
        ),
        (false, 1) => (
            format!("vs{seg}uxei{eew}.v"),
            format!("v{vd}, ({}), v{vs2}{mask}", r(rs1)),
        ),
        (false, 3) => (
            format!("vs{seg}oxei{eew}.v"),
            format!("v{vd}, ({}), v{vs2}{mask}", r(rs1)),
        ),
        _ => {
            return format!(
                "{} eew={eew} nf={nf} mop={mop} vm={} vd=v{vd} rs1={} vs2={vs2}",
                if load { "vload" } else { "vstore" },
                vm as u8,
                r(rs1)
            )
        }
    };
    format!("{name} {operands}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_encodings_format() {
        assert_eq!(format_instr(0x8000_0000, 0x0055_8513), "addi a0, a1, 5");
        assert_eq!(format_instr(0x8000_0000, 0x8020_0537), "lui a0, 0x80200");
        assert_eq!(format_instr(0x8000_0000, 0x0080_00ef), "jal ra, 0x80000008");
        assert_eq!(
            format_instr(0x8000_0000, 0x00b5_0863),
            "beq a0, a1, 0x80000010"
        );
        assert_eq!(format_instr(0x8000_0000, 0x0081_3503), "ld a0, 8(sp)");
        assert_eq!(format_instr(0x8000_0000, 0x00a1_3423), "sd a0, 8(sp)");
        assert_eq!(format_instr(0x8000_0000, 0x0010_0073), "ebreak");
        assert_eq!(format_instr(0x8000_0000, 0x1805_9573), "csrrw a0, satp, a1");
        assert_eq!(format_instr(0x8000_0000, 0x02c5_8533), "mul a0, a1, a2");
        assert_eq!(format_instr(0x8000_0000, 0x0220_f053), "fadd.d f0, f1, f2");
        assert_eq!(format_instr(0x8000_0000, 0x0000_0013), "nop");
        assert_eq!(format_instr(0x8000_0000, 0x0000_8067), "ret");
    }

    #[test]
    fn unknown_encodings_render_as_word_never_guessed() {
        assert_eq!(format_instr(0, 0xffff_ffff), ".word 0xffffffff");
        assert_eq!(format_instr(0, 0x0000_0000), ".word 0x00000000");
    }

    #[test]
    fn window_decodes_compressed_and_stops_at_unreadable() {
        // c.addi a0, 1 ; c.nop ; addi a0, a1, 5 ; unreadable
        let mut bytes: Vec<Option<u8>> = vec![Some(0x05), Some(0x05), Some(0x01), Some(0x00)];
        bytes.extend(0x0055_8513u32.to_le_bytes().iter().map(|b| Some(*b)));
        bytes.extend([None, None, Some(0), Some(0)]);
        let lines = disassemble(0x8000_0000, &bytes);
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0].text, "addi a0, a0, 1");
        assert_eq!(lines[0].len, 2);
        assert_eq!(lines[1].text, "nop");
        assert_eq!(lines[2].addr, 0x8000_0004);
        assert_eq!(lines[2].text, "addi a0, a1, 5");
        assert_eq!(lines[3].text, "<unreadable>");
    }
}
