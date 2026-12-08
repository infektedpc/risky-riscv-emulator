//! Round 5 fuzz/invariant runs: a small deterministic pseudo-random
//! program generator (seeded xorshift, no external crates) that emits
//! random valid RV64 instruction sequences from the implemented set,
//! runs them bounded, and asserts invariants after each run:
//! no panic, no hang (bounded steps), x0 stays 0, pc stays 2-byte
//! aligned, fcsr fflags only gains bits (never clears), no
//! FlatMemory out-of-bounds access (the bus stays fully readable).
//!
//! There is no differential oracle (no QEMU, no cross-gcc, no
//! riscv-tests offline), so this checks invariants, not outputs.

use rv_core::decode::{decode, expand_compressed, Instruction};
use rv_linux_user::testelf as te;
use rv_linux_user::{RunOptions, UserEmulator};

/// xorshift64* — deterministic, no external crates.
struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn bit(&mut self) -> bool {
        self.next() & 1 == 1
    }

    fn choice<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len() as u64) as usize]
    }
}

/// Integer registers the generator uses (x0 weighted in: writes to
/// x0 must stay invisible).
fn reg(rng: &mut XorShift) -> u32 {
    const POOL: [u32; 17] = [
        5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31,
    ];
    if rng.below(5) == 0 {
        0
    } else {
        *rng.choice(&POOL)
    }
}

/// A base register for loads/stores/AMO: usually a0 (the data page)
/// or sp, sometimes a random register (faults are fine — the run
/// just ends).
fn base_reg(rng: &mut XorShift) -> u32 {
    match rng.below(10) {
        0..=6 => 10, // a0 = data page
        7..=8 => 2,  // sp = data page + 0x800
        _ => reg(rng),
    }
}

fn freg(rng: &mut XorShift) -> u32 {
    rng.below(8) as u32
}

fn small_imm(rng: &mut XorShift) -> i32 {
    *rng.choice(&[0, 1, -1, 4, 8, -8, 0x40, -0x40, 2047, -2048, 0x7ff])
}

/// Emit one random instruction (2 or 4 bytes) into `out`.
fn gen_insn(rng: &mut XorShift, out: &mut Vec<u8>) {
    match rng.below(100) {
        // OP / OPW: funct7 0x00 / 0x20 / 0x01 (M), any funct3.
        0..=24 => {
            let funct7 = *rng.choice(&[0x00, 0x20, 0x01]);
            let funct3 = rng.below(8) as u32;
            let opcode = if rng.bit() { 0x33 } else { 0x3b };
            let w = te::r_type(funct7, reg(rng), reg(rng), funct3, reg(rng), opcode);
            out.extend_from_slice(&w.to_le_bytes());
        }
        // OP-IMM / OP-IMM-32.
        25..=39 => {
            let funct3 = rng.below(8) as u32;
            let opcode = if rng.bit() { 0x13 } else { 0x1b };
            let imm = if funct3 == 1 || funct3 == 5 {
                // Shifts: funct7 0x00 (or 0x20 for SRAI), shamt 0..64.
                let sh = rng.below(64) as i32;
                let f7 = if funct3 == 5 && rng.bit() { 0x20 } else { 0x00 };
                (f7 << 5) | sh
            } else {
                small_imm(rng)
            };
            let w = te::i_type(imm, reg(rng), funct3, reg(rng), opcode);
            out.extend_from_slice(&w.to_le_bytes());
        }
        // Loads.
        40..=54 => {
            let funct3 = rng.below(8) as u32;
            let w = te::i_type(small_imm(rng), base_reg(rng), funct3, reg(rng), 0x03);
            out.extend_from_slice(&w.to_le_bytes());
        }
        // Stores.
        55..=64 => {
            let funct3 = rng.below(4) as u32;
            let w = te::s_type(small_imm(rng), reg(rng), base_reg(rng), funct3, 0x23);
            out.extend_from_slice(&w.to_le_bytes());
        }
        // Branches with small offsets (usually stay in the program).
        65..=74 => {
            let off = *rng.choice(&[-128, -64, -32, -16, -8, -4, 4, 8, 16, 32, 64, 128]);
            let w = te::b_type(off, reg(rng), reg(rng), rng.below(8) as u32);
            out.extend_from_slice(&w.to_le_bytes());
        }
        // JAL / JALR with small offsets.
        75..=79 => {
            if rng.bit() {
                let off = *rng.choice(&[-128, -64, -32, -16, -8, -4, 4, 8, 16, 32, 64, 128]);
                let w = te::jal(reg(rng), off);
                out.extend_from_slice(&w.to_le_bytes());
            } else {
                let w = te::jalr(reg(rng), base_reg(rng), small_imm(rng) & !1);
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        // AMO / LR / SC.
        80..=84 => {
            let funct5 = *rng.choice(&[0, 1, 2, 3, 4, 8, 12, 16, 20, 24, 28]);
            let funct3 = if rng.bit() { 3 } else { 2 };
            let rs2 = if funct5 == 2 { 0 } else { reg(rng) };
            let w = te::amo(
                funct5,
                rng.below(4) as u32,
                rs2,
                base_reg(rng),
                funct3,
                reg(rng),
            );
            out.extend_from_slice(&w.to_le_bytes());
        }
        // FP: FMA, FP-OP, FLW/FLD/FSW/FSD.
        85..=92 => match rng.below(3) {
            0 => {
                let opcode = *rng.choice(&[0x43, 0x47, 0x4b, 0x4f]);
                let w = te::fma(
                    opcode,
                    freg(rng),
                    freg(rng),
                    freg(rng),
                    rng.below(8) as u32,
                    freg(rng),
                    rng.bit(),
                );
                out.extend_from_slice(&w.to_le_bytes());
            }
            1 => {
                let funct7 = *rng.choice(&[
                    0x00, 0x01, 0x04, 0x05, 0x08, 0x09, 0x0c, 0x0d, 0x10, 0x11, 0x14, 0x15, 0x20,
                    0x21, 0x22, 0x23, 0x2d, 0x50, 0x51, 0x60, 0x61, 0x70, 0x71, 0x78,
                ]);
                let w = te::fop(
                    funct7,
                    rng.below(5) as u32,
                    freg(rng),
                    rng.below(8) as u32,
                    freg(rng),
                );
                out.extend_from_slice(&w.to_le_bytes());
            }
            _ => {
                let off = *rng.choice(&[0, 4, 8]);
                if rng.bit() {
                    let w = if rng.bit() {
                        te::flw(freg(rng), base_reg(rng), off)
                    } else {
                        te::fld(freg(rng), base_reg(rng), off)
                    };
                    out.extend_from_slice(&w.to_le_bytes());
                } else {
                    let w = if rng.bit() {
                        te::fsw(freg(rng), base_reg(rng), off)
                    } else {
                        te::fsd(freg(rng), base_reg(rng), off)
                    };
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        },
        // Compressed: a random halfword that expands to a legal
        // instruction (not ecall/ebreak); otherwise a 32-bit nop.
        _ => {
            let mut emitted = false;
            for _ in 0..8 {
                let half = (rng.next() & 0xffff) as u16;
                if half & 0x3 == 0x3 {
                    continue;
                }
                let Some(expanded) = expand_compressed(half) else {
                    continue;
                };
                if expanded == 0x0000_0073 || expanded == 0x0010_0073 {
                    continue;
                }
                if matches!(decode(expanded), Instruction::Illegal(_)) {
                    continue;
                }
                out.extend_from_slice(&half.to_le_bytes());
                emitted = true;
                break;
            }
            if !emitted {
                out.extend_from_slice(&te::addi(0, 0, 0).to_le_bytes());
            }
        }
    }
}

/// Build one fuzz program: prologue (registers + FP state + fflags
/// all set) followed by `n` random instructions.
fn gen_program(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = XorShift(seed);
    // f64 constants for the data segment.
    let mut data = vec![0u8; 0x100];
    for (i, v) in [1.5f64, -2.5, 1e300, f64::NAN, 0.0, -0.0, 1e-300, 3.5]
        .iter()
        .enumerate()
    {
        data[i * 8..i * 8 + 8].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    let mut p = te::GuestProgram::new(data, 0x1000);
    // Prologue: a0 = data page, sp = data + 0x800, interesting
    // integer constants, FP registers loaded, fflags all set.
    p.push32(te::lui(te::A0, 0x20));
    p.push32(te::lui(te::SP, 0x21));
    p.push32(te::addi(te::SP, te::SP, -2048));
    p.extend32(&te::li32(te::A1, 1));
    p.extend32(&te::li32(te::A2, 0xffff_ffff));
    p.extend32(&te::li64(13, te::T6, i64::MIN as u64)); // a3
    p.extend32(&te::li32(14, 0x1234_5678)); // a4
    p.extend32(&te::li32(15, 0x8000_0000)); // a5
    for f in 1..=6u32 {
        p.push32(te::fld(f, te::A0, ((f - 1) * 8) as i32));
    }
    // fflags = all set (0x1f), frm = 0: FP ops may only set bits.
    p.push32(te::addi(te::T0, 0, 0x1f));
    p.push32(te::csrrw(0, 0x003, te::T0));
    // Random body. The program has no exit: it runs until it traps
    // (illegal / fault / fall off the end into zeros) or the step
    // budget ends it.
    let mut body = Vec::new();
    for _ in 0..n {
        gen_insn(&mut rng, &mut body);
    }
    p.push_bytes(&body);
    p.to_elf()
}

#[test]
fn fuzz_invariants_64_seeds() {
    let mut trapped = 0;
    let mut max_steps = 0;
    let mut exited = 0;
    let mut ebreak = 0;
    for seed in 0..64u64 {
        let elf = gen_program(
            0x1234_5678_9abc_def0 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15),
            64,
        );
        let mut emu = UserEmulator::new();
        emu.load_elf(&elf, &["fuzz".to_string()], &[])
            .expect("load fuzz ELF");
        let result = emu.run(RunOptions {
            max_steps: 8192,
            trace: false,
        });
        match result.outcome {
            rv_linux_user::RunOutcome::Trapped(_) => trapped += 1,
            rv_linux_user::RunOutcome::MaxSteps => max_steps += 1,
            rv_linux_user::RunOutcome::Exited(_) => exited += 1,
            rv_linux_user::RunOutcome::Ebreak => ebreak += 1,
        }
        // Invariants (checked after every run):
        // x0 hardwired, pc 2-byte aligned, fflags only gained bits
        // (prologue set all of them, and nothing in the body may
        // clear them — no CSR instructions are generated).
        assert_eq!(emu.cpu.reg(0), 0, "seed {seed}: x0 != 0");
        assert_eq!(emu.cpu.pc % 2, 0, "seed {seed}: pc {:#x} odd", emu.cpu.pc);
        assert_eq!(
            emu.cpu.fcsr() & 0x1f,
            0x1f,
            "seed {seed}: fflags cleared: {:#x}",
            emu.cpu.fcsr() & 0x1f
        );
        // The bus is intact: the whole data page still reads.
        let mut buf = [0u8; 64];
        assert!(
            emu.cpu.bus.read_bytes(0x20000, &mut buf),
            "seed {seed}: data page unreadable after run"
        );
    }
    eprintln!(
        "fuzz: 64 seeds: trapped={trapped} max_steps={max_steps} exited={exited} ebreak={ebreak}"
    );
}
