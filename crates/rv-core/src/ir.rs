//! Decoded IR for the JIT (Stage 9, DBT).
//!
//! The interpreter already has a decoded-block table (Stage 6,
//! `BlockCache` in `mmu.rs`): up to 32 decoded instructions per
//! block, validated against code-write epochs and the block
//! generation, so a block lookup never serves stale bytes. The
//! JIT does not start from raw bytes: it lowers a fetched
//! decoded block into this IR, and only then — if every
//! instruction in the block lowers — does it compile anything.
//! That gives the JIT a clean invalidation story for free: a
//! block that is not in the IR (or whose bytes changed) simply
//! never reaches the code generator, and the interpreter runs
//! it instead.
//!
//! The IR is deliberately small and close to the machine: one
//! [`IrOp`] per RISC-V instruction, with the pc and length of
//! that instruction, so the code generator can compute every
//! branch target at compile time (a block is straight-line
//! except for its last instruction, which is at most one
//! control transfer).
//!
//! Eligibility is conservative on purpose. The JIT compiles
//! only pure integer register operations (RV64IM core, plus
//! `LUI`/`AUIPC` and the block-final control transfer):
//!
//! * `Lui`, `Auipc`
//! * `OpImm` / `OpImmW` — ADDI/SLLI/SLTI/SLTIU/XORI/SRLI/SRAI/
//!   ORI/ANDI and their W forms, plus SLLI.UW. B-extension
//!   immediates (CLZ/CTZ/CPOP, BSETI/BCLRI/BINVI, BEXTI,
//!   ORC.B, REV8, RORI/RORIW) are NOT lowered: they have no
//!   cheap exact native form on every x86-64 host (LZCNT, for
//!   example, decodes as BSR on CPUs without ABM, with
//!   different semantics for a zero input), so they stay with
//!   the interpreter.
//! * `Op` / `OpW` — ADD/SUB/SLL/SLT/SLTU/XOR/SRL/SRA/AND/OR
//!   and MUL/MULH/MULHU/DIV/DIVU/REM/REMU (and the W forms).
//!   MULHSU is NOT lowered: signed-rs1 x unsigned-rs2 has no
//!   single native instruction. All B/Zicond register ops
//!   (SH*ADD, MIN/MAX, CZERO, BSET/BCLR/BEXT/BINV, ROL/ROR,
//!   ANDN/ORN/XNOR, ADD.UW, SH*.UW, ROLW/RORW, ZEXT.H) are
//!   NOT lowered.
//! * `Jal`, `Jalr`, `Branch` — only as the block's last
//!   instruction (the block builder guarantees that).
//!
//! Everything else — loads, stores, AMOs, CSR ops, fences,
//! FP, vector, ECALL/EBREAK, traps of any kind — is NOT
//! lowered, and a block containing any of them is executed
//! whole by the interpreter. A JIT-compiled block therefore
//! cannot trap, cannot touch memory, and cannot change any
//! state except the integer registers and `pc`: the native
//! code's only observable effects are register writes and
//! the exit pc. That is what makes the JIT safe to fall back
//! from at any block boundary.

use crate::decode::Instruction;
use crate::mmu::{BlockInfo, Decoded, BLOCK_INSTRS};

/// One JIT-compilable operation, lowered from a decoded
/// [`Instruction`]. `funct3`/`funct7` are kept so the code
/// generator can distinguish e.g. ADD from SUB and DIV from
/// DIVU without re-decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrOp {
    Lui {
        rd: usize,
        imm: u64,
    },
    Auipc {
        rd: usize,
        imm: u64,
    },
    Jal {
        rd: usize,
        imm: i64,
    },
    Jalr {
        rd: usize,
        rs1: usize,
        imm: i64,
    },
    Branch {
        funct3: u32,
        rs1: usize,
        rs2: usize,
        imm: i64,
    },
    OpImm {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        imm: i64,
    },
    OpImmW {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        imm: i64,
    },
    Op {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
    },
    OpW {
        funct3: u32,
        funct7: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
    },
}

/// One lowered instruction: the operation plus where it lives
/// in the guest (its pc and its length in bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrInstr {
    pub op: IrOp,
    pub pc: u64,
    pub len: u64,
}

/// A whole decoded block, lowered to IR. `end_pc` is the
/// fall-through pc after the last instruction; `ends_control`
/// says the last instruction is a control transfer (its
/// target is the successor block's start).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrBlock {
    pub start_pc: u64,
    pub instrs: Vec<IrInstr>,
    pub end_pc: u64,
    pub ends_control: bool,
}

impl IrBlock {
    /// The pc of the instruction at `index` (0-based).
    pub fn pc_of(&self, index: usize) -> u64 {
        self.instrs[index].pc
    }
}

/// Lower one decoded instruction to an [`IrOp`], or `None`
/// when it is not JIT-compilable (see the module docs).
fn lower_one(instr: &Instruction, is_last: bool) -> Option<IrOp> {
    match *instr {
        Instruction::Lui { rd, imm } => Some(IrOp::Lui { rd, imm }),
        Instruction::Auipc { rd, imm } => Some(IrOp::Auipc { rd, imm }),
        // Control transfers only end a block; a block builder
        // never puts one anywhere else, so a non-last one is
        // a bug in the caller, not a compilable block.
        Instruction::Jal { rd, imm } if is_last => Some(IrOp::Jal { rd, imm }),
        Instruction::Jalr { rd, rs1, imm } if is_last => Some(IrOp::Jalr { rd, rs1, imm }),
        Instruction::Branch {
            funct3,
            rs1,
            rs2,
            imm,
        } if is_last => Some(IrOp::Branch {
            funct3,
            rs1,
            rs2,
            imm,
        }),
        Instruction::OpImm {
            funct3,
            funct7,
            rd,
            rs1,
            imm,
        } => {
            // Shifts: funct7 0x00/0x01 are SLLI/SRLI (the low
            // bit is shamt[5] on RV64), 0x20/0x21 are SRAI.
            // Anything else in funct7 for funct3 1/5 is a
            // B-extension op — not lowered.
            let ok = match funct3 {
                1 | 5 => matches!(funct7, 0x00 | 0x01 | 0x20 | 0x21),
                _ => true,
            };
            if ok {
                Some(IrOp::OpImm {
                    funct3,
                    funct7,
                    rd,
                    rs1,
                    imm,
                })
            } else {
                None
            }
        }
        Instruction::OpImmW {
            funct3,
            funct7,
            rd,
            rs1,
            imm,
        } => {
            // funct3 0 (ADDIW) takes any funct7 (it is the
            // immediate, not an encoding field). Shifts take
            // 0x00 (SLLIW/SRLIW), 0x04/0x05 (SLLI.UW),
            // 0x20 (SRAIW, bit 5 is shamt[5]).
            let ok = match funct3 {
                0 => true,
                1 => matches!(funct7, 0x00 | 0x04 | 0x05),
                5 => matches!(funct7, 0x00 | 0x20),
                _ => false,
            };
            if ok {
                Some(IrOp::OpImmW {
                    funct3,
                    funct7,
                    rd,
                    rs1,
                    imm,
                })
            } else {
                None
            }
        }
        Instruction::Op {
            funct3,
            funct7,
            rd,
            rs1,
            rs2,
        } => {
            // Core RV64IM only: 0x00 (ADD/SLL/...), 0x20
            // (SUB/SRA/XNOR... — only SUB/SRA are core; the
            // B ops sharing 0x20 are funct3 4/6/7, which the
            // code generator refuses), 0x01 (M, except
            // MULHSU funct3 2).
            let ok = match funct7 {
                0x00 => true,
                0x20 => matches!(funct3, 0 | 5),
                0x01 => funct3 != 2,
                _ => false,
            };
            if ok {
                Some(IrOp::Op {
                    funct3,
                    funct7,
                    rd,
                    rs1,
                    rs2,
                })
            } else {
                None
            }
        }
        Instruction::OpW {
            funct3,
            funct7,
            rd,
            rs1,
            rs2,
        } => {
            // Core only: 0x00, 0x20 (SUBW/SRAW), 0x01 (MULW/
            // DIVW/DIVUW/REMW/REMUW). B W-ops (0x04 ADD.UW,
            // 0x10 SH*.UW, 0x30 ROLW/RORW) are not lowered.
            let ok = match funct7 {
                0x00 => true,
                0x20 => matches!(funct3, 0 | 5),
                0x01 => true,
                _ => false,
            };
            if ok {
                Some(IrOp::OpW {
                    funct3,
                    funct7,
                    rd,
                    rs1,
                    rs2,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Lower a fetched decoded block (the `len` instructions in
/// `decoded[0..info.len]`, starting at `start_pc`) to an
/// [`IrBlock`]. Returns `None` when any instruction in the
/// block is not JIT-compilable, or when the block is empty.
/// A fetch fault part-way through the block (`info.fault`)
/// makes the block uncompilable: the interpreter must run
/// the prefix and then take the fault in order.
pub fn lower_block(
    decoded: &[Decoded; BLOCK_INSTRS],
    info: &BlockInfo,
    start_pc: u64,
) -> Option<IrBlock> {
    if info.len == 0 || info.fault.is_some() {
        return None;
    }
    let mut instrs = Vec::with_capacity(info.len);
    let mut pc = start_pc;
    for (i, d) in decoded.iter().take(info.len).enumerate() {
        let is_last = i + 1 == info.len;
        let op = lower_one(&d.instr, is_last)?;
        instrs.push(IrInstr { op, pc, len: d.len });
        pc = pc.wrapping_add(d.len);
    }
    Some(IrBlock {
        start_pc,
        instrs,
        end_pc: pc,
        ends_control: info.ends_control,
    })
}

/// The raw instruction words of a block, for JIT-cache
/// validation: a compiled block is only reused when the
/// fetched block's raw words match the words it was compiled
/// from, so a code write that changes any byte in the block
/// (even one the block cache's epoch check somehow missed)
/// can never run stale native code.
pub fn block_raw_words(decoded: &[Decoded; BLOCK_INSTRS], info: &BlockInfo) -> [u32; BLOCK_INSTRS] {
    let mut words = [0u32; BLOCK_INSTRS];
    for (i, d) in decoded.iter().take(info.len).enumerate() {
        words[i] = d.raw;
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{decode, expand_compressed};

    fn dec(word: u32) -> Decoded {
        // Word 0 is a compressed-lookalike that does not
        // expand; use it only as an Illegal filler.
        if word == 0 {
            return Decoded {
                instr: Instruction::Illegal(0),
                raw: 0,
                len: 4,
                cached: false,
            };
        }
        let instr = if word & 0x3 != 0x3 {
            let expanded = expand_compressed(word as u16).unwrap();
            decode(expanded)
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

    fn block_info(len: usize, ends_control: bool) -> BlockInfo {
        BlockInfo {
            len,
            ends_control,
            ends_terminator: false,
            fault: None,
        }
    }

    #[test]
    fn lower_addi_loop() {
        // addi x1, x1, 1; bne x1, x2, -4 (the Stage 6 loop).
        let words = [0x0010_8093u32, 0xfe20_9ee3u32];
        let mut decoded = [dec(0); BLOCK_INSTRS];
        for (i, w) in words.iter().enumerate() {
            decoded[i] = dec(*w);
        }
        let ir = lower_block(&decoded, &block_info(2, true), 0x1000).unwrap();
        assert_eq!(ir.instrs.len(), 2);
        assert_eq!(ir.end_pc, 0x1008);
        assert!(ir.ends_control);
        assert_eq!(ir.instrs[0].pc, 0x1000);
        assert_eq!(ir.instrs[1].pc, 0x1004);
    }

    #[test]
    fn lower_rejects_load_and_csr() {
        let words = [0x0010_8093u32, 0x0000_a083u32]; // addi; lw
        let mut decoded = [dec(0); BLOCK_INSTRS];
        for (i, w) in words.iter().enumerate() {
            decoded[i] = dec(*w);
        }
        assert!(lower_block(&decoded, &block_info(2, false), 0x1000).is_none());
        let words = [0x3400_1073u32]; // csrrw
        let mut decoded = [dec(0); BLOCK_INSTRS];
        decoded[0] = dec(words[0]);
        assert!(lower_block(&decoded, &block_info(1, false), 0x1000).is_none());
    }

    #[test]
    fn lower_rejects_b_ops_and_mulhsu() {
        // SH1ADD (funct7 0x10, funct3 2) and MULHSU (0x01, 2).
        let words = [0x2011_02b3u32, 0x0221_42b3u32];
        let mut decoded = [dec(0); BLOCK_INSTRS];
        for (i, w) in words.iter().enumerate() {
            decoded[i] = dec(*w);
        }
        assert!(lower_block(&decoded, &block_info(1, false), 0x1000).is_none());
        assert!(lower_block(&decoded, &block_info(2, false), 0x1000).is_none());
    }

    #[test]
    fn lower_rejects_control_not_last() {
        // bne as the first of two instructions: the block
        // builder never produces this, so lowering refuses.
        let words = [0xfe20_9ee3u32, 0x0010_8093u32];
        let mut decoded = [dec(0); BLOCK_INSTRS];
        for (i, w) in words.iter().enumerate() {
            decoded[i] = dec(*w);
        }
        assert!(lower_block(&decoded, &block_info(2, true), 0x1000).is_none());
    }

    #[test]
    fn lower_rejects_empty_and_faulted() {
        let decoded = [dec(0); BLOCK_INSTRS];
        assert!(lower_block(&decoded, &block_info(0, false), 0x1000).is_none());
        let faulted = BlockInfo {
            len: 1,
            ends_control: false,
            ends_terminator: false,
            fault: Some((
                0x1004,
                crate::mmu::Trap::new(crate::mmu::TrapKind::InstructionAccessFault, 0x1004),
            )),
        };
        assert!(lower_block(&decoded, &faulted, 0x1000).is_none());
    }
}
