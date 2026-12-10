//! Test-ELF generator: hand-assembled RV64 ELF binaries.
//!
//! There is no riscv64 cross toolchain in the sandbox, so tests and
//! the hello-world gate cannot use a real cross-compiled static musl
//! binary. This module stands in for one: it assembles tiny RV64
//! programs from raw instruction encodings and wraps them in a valid
//! ELF64 little-endian RISC-V file (ET_EXEC, one or more `PT_LOAD`
//! segments) that [`crate::elf`] can load.
//!
//! The encoders here are deliberately minimal and independent of
//! `rv-core`'s decoder — a bug shared between the two would hide
//! itself. Every encoding is checked by the tests that use it (the
//! hello program must print its message and exit with the right
//! code, which exercises AUIPC/ADDI/ECALL end to end).

use rv_core::TrapKind;

/// One segment of a generated ELF.
#[derive(Debug, Clone)]
pub struct SegmentSpec {
    /// Guest virtual address (must be page-aligned for the first
    /// segment; later segments are placed at page-aligned file
    /// offsets, so keep them page-aligned too).
    pub vaddr: u64,
    /// `p_flags` (see [`crate::elf::PF_R`] / `PF_W` / `PF_X`).
    pub flags: u32,
    /// File bytes of the segment.
    pub data: Vec<u8>,
    /// Bytes the segment occupies in memory (`>= data.len()`; the
    /// difference is zero-filled `.bss`).
    pub memsz: u64,
}

/// Size of the ELF header plus the program-header table for
/// `phnum` segments. The first `PT_LOAD` segment starts at file
/// offset 0, so its code/data begins at `vaddr + header_size(phnum)`
/// in guest memory — callers must add this to the first segment's
/// `vaddr` when computing `e_entry`.
pub fn header_size(phnum: usize) -> u64 {
    64 + 56 * phnum as u64
}

/// Build an ELF64 LE RISC-V executable with the given segments.
///
/// Layout mirrors a real linker: the ELF header (64 bytes) plus the
/// program-header table sit at the start of the first `PT_LOAD`
/// segment (`p_offset = 0`), and later segments start at
/// page-aligned file offsets. `entry` is the `e_entry` value.
pub fn build_elf(entry: u64, segments: &[SegmentSpec]) -> Vec<u8> {
    assert!(!segments.is_empty(), "build_elf needs at least one segment");
    let phnum = segments.len();
    let header_size = 64 + 56 * phnum;

    // File offsets: first segment starts at 0 (headers included);
    // later segments start at a page-aligned offset.
    let mut offsets: Vec<u64> = Vec::with_capacity(phnum);
    let mut file_size = header_size as u64;
    for (i, seg) in segments.iter().enumerate() {
        if i == 0 {
            offsets.push(0);
            file_size = header_size as u64 + seg.data.len() as u64;
        } else {
            let off = file_size.div_ceil(0x1000) * 0x1000;
            offsets.push(off);
            file_size = off + seg.data.len() as u64;
        }
    }

    let mut elf = vec![0u8; file_size as usize];

    // ELF header.
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // EI_CLASS: 64-bit
    elf[5] = 1; // EI_DATA: little-endian
    elf[6] = 1; // EI_VERSION
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // e_type: ET_EXEC
    elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // e_machine: RISC-V
    elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
    elf[24..32].copy_from_slice(&entry.to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[40..48].copy_from_slice(&0u64.to_le_bytes()); // e_shoff
    elf[48..52].copy_from_slice(&0u32.to_le_bytes()); // e_flags
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&(phnum as u16).to_le_bytes()); // e_phnum

    // Program headers + segment bytes.
    for (i, seg) in segments.iter().enumerate() {
        let ph = 64 + i * 56;
        let data_off = if i == 0 {
            header_size as u64
        } else {
            offsets[i]
        };
        let filesz = if i == 0 {
            header_size as u64 + seg.data.len() as u64
        } else {
            seg.data.len() as u64
        };
        let memsz = seg.memsz.max(filesz);
        elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // p_type: PT_LOAD
        elf[ph + 4..ph + 8].copy_from_slice(&seg.flags.to_le_bytes());
        elf[ph + 8..ph + 16].copy_from_slice(&offsets[i].to_le_bytes()); // p_offset
        elf[ph + 16..ph + 24].copy_from_slice(&seg.vaddr.to_le_bytes()); // p_vaddr
        elf[ph + 24..ph + 32].copy_from_slice(&seg.vaddr.to_le_bytes()); // p_paddr
        elf[ph + 32..ph + 40].copy_from_slice(&filesz.to_le_bytes()); // p_filesz
        elf[ph + 40..ph + 48].copy_from_slice(&memsz.to_le_bytes()); // p_memsz
        elf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align
        let dst = data_off as usize;
        elf[dst..dst + seg.data.len()].copy_from_slice(&seg.data);
    }
    elf
}

// --- Minimal instruction encoders (register numbers follow the ABI) ---

pub const A0: u32 = 10;
pub const A1: u32 = 11;
pub const A2: u32 = 12;
pub const A3: u32 = 13;
pub const A4: u32 = 14;
pub const A5: u32 = 15;
pub const A6: u32 = 16;
pub const A7: u32 = 17;

/// `auipc rd, imm20` — `rd = pc + sext(imm20) << 12`.
pub fn auipc(rd: u32, imm20: u32) -> u32 {
    ((imm20 & 0xfffff) << 12) | (rd << 7) | 0x17
}

/// `addi rd, rs1, imm` (12-bit signed immediate; funct3 = 0).
pub fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13
}

/// `ecall`.
pub fn ecall() -> u32 {
    0x0000_0073
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// The hello-world message.
pub const HELLO_MSG: &[u8] = b"hello from rv64-emu\n";

/// A minimal static program, loaded at `0x10000`:
///
/// ```text
/// auipc a1, 0            # a1 = pc (0x10000)
/// addi  a1, a1, msg_off  # a1 = address of the message
/// addi  a0, x0, fd       # fd
/// addi  a2, x0, len      # message length
/// addi  a7, x0, 64       # write
/// ecall
/// addi  a0, x0, code     # exit code
/// addi  a7, x0, 93       # exit_group
/// ecall
/// msg: "hello from rv64-emu\n"
/// ```
///
/// `exit_code` is the value passed to `exit_group`, `fd` is the file
/// descriptor the message is written to (1 = stdout, 2 = stderr).
pub fn hello_elf(exit_code: u32, fd: u32) -> Vec<u8> {
    let code_len = 9 * 4; // nine instructions before the message
    let code = words_to_bytes(&[
        auipc(A1, 0),
        addi(A1, A1, code_len),
        addi(A0, 0, fd as i32),
        addi(A2, 0, HELLO_MSG.len() as i32),
        addi(A7, 0, 64),
        ecall(),
        addi(A0, 0, exit_code as i32),
        addi(A7, 0, 93),
        ecall(),
    ]);
    let mut data = code;
    data.extend_from_slice(HELLO_MSG);
    // Entry is the code, which sits past the ELF + program headers
    // inside the first segment (see header_size()).
    let entry = 0x10000 + header_size(1);
    build_elf(
        entry,
        &[SegmentSpec {
            vaddr: 0x10000,
            flags: crate::elf::PF_R | crate::elf::PF_X,
            data,
            memsz: 0, // build_elf clamps to file size
        }],
    )
}

// --- Round 5: general encoders (shared by the corpus + fuzzer) ---
//
// These mirror the encoders in `rv-core`'s own tests, kept
// independent so a bug shared between the two would not hide itself.

pub const SP: u32 = 2;
pub const T0: u32 = 5;
pub const T1: u32 = 6;
pub const T2: u32 = 7;
pub const S0: u32 = 8;
pub const S1: u32 = 9;
pub const T6: u32 = 31;

/// R-type: funct7 | rs2 | rs1 | funct3 | rd | opcode.
pub fn r_type(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

/// I-type: imm[11:0] | rs1 | funct3 | rd | opcode.
pub fn i_type(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

/// S-type: imm[11:5] | rs2 | rs1 | funct3 | imm[4:0] | opcode.
pub fn s_type(imm: i32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) -> u32 {
    let imm = (imm as u32) & 0xfff;
    ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm & 0x1f) << 7) | opcode
}

/// B-type branch: imm[12|10:5] | rs2 | rs1 | funct3 | imm[4:1|11] | opcode.
pub fn b_type(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let imm = imm as u32;
    (((imm >> 12) & 1) << 31)
        | (((imm >> 5) & 0x3f) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (((imm >> 1) & 0xf) << 8)
        | (((imm >> 11) & 1) << 7)
        | 0x63
}

/// J-type: imm[20|10:1|11|19:12] | rd | opcode.
pub fn j_type(imm: i32, rd: u32) -> u32 {
    let imm = imm as u32;
    (((imm >> 20) & 1) << 31)
        | (((imm >> 1) & 0x3ff) << 21)
        | (((imm >> 11) & 1) << 20)
        | (((imm >> 12) & 0xff) << 12)
        | (rd << 7)
        | 0x6f
}

/// `lui rd, imm20`.
pub fn lui(rd: u32, imm20: u32) -> u32 {
    ((imm20 & 0xfffff) << 12) | (rd << 7) | 0x37
}

/// `add rd, rs1, rs2`.
pub fn add(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0, rs2, rs1, 0, rd, 0x33)
}

/// `sub rd, rs1, rs2`.
pub fn sub(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x20, rs2, rs1, 0, rd, 0x33)
}

/// `slli rd, rs1, shamt` (RV64: 6-bit shamt).
pub fn slli(rd: u32, rs1: u32, shamt: u32) -> u32 {
    i_type(shamt as i32, rs1, 1, rd, 0x13)
}

/// `addiw rd, rs1, imm` (32-bit add-immediate, sign-extended result).
pub fn addiw(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 0, rd, 0x1b)
}

/// `ld rd, imm(rs1)`.
pub fn ld(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 3, rd, 0x03)
}

/// `lw rd, imm(rs1)` (sign-extended).
pub fn lw(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 2, rd, 0x03)
}

/// `sd rs2, imm(rs1)`.
pub fn sd(rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 3, 0x23)
}

/// `sw rs2, imm(rs1)`.
pub fn sw(rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 2, 0x23)
}

/// `jal rd, imm`.
pub fn jal(rd: u32, imm: i32) -> u32 {
    j_type(imm, rd)
}

/// `jalr rd, imm(rs1)`.
pub fn jalr(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 0, rd, 0x67)
}

/// `beq rs1, rs2, imm`.
pub fn beq(rs1: u32, rs2: u32, imm: i32) -> u32 {
    b_type(imm, rs2, rs1, 0)
}

/// `bne rs1, rs2, imm`.
pub fn bne(rs1: u32, rs2: u32, imm: i32) -> u32 {
    b_type(imm, rs2, rs1, 1)
}

/// `ebreak`.
pub fn ebreak() -> u32 {
    0x0010_0073
}

/// `lui rd, hi; addi rd, rd, lo` loading a 32-bit value
/// (sign-extended to 64 bits). The low 12 bits are sign-adjusted so
/// `addi`'s sign extension lands on the right value.
pub fn li32(rd: u32, v: u32) -> Vec<u32> {
    let lo = (v & 0xfff) as i32;
    let lo_sext = if lo >= 0x800 { lo - 0x1000 } else { lo };
    let hi = ((v as i64 - i64::from(lo_sext)) >> 12) as u32 & 0xfffff;
    vec![lui(rd, hi), addi(rd, rd, lo_sext)]
}

/// `srli rd, rs1, shamt` (RV64: 6-bit shamt).
pub fn srli(rd: u32, rs1: u32, shamt: u32) -> u32 {
    i_type(shamt as i32, rs1, 5, rd, 0x13)
}

/// Load a 64-bit value into `rd`, using `tmp` as a scratch register
/// (built as high 32 bits, shift, low 32 bits, add).
pub fn li64(rd: u32, tmp: u32, v: u64) -> Vec<u32> {
    let mut out = li32(rd, (v >> 32) as u32);
    out.push(slli(rd, rd, 32));
    out.extend(li32(tmp, v as u32));
    // `li32` sign-extends the low 32 bits; zero-extend them before
    // adding, so a low part with its top bit set does not borrow
    // from the high part. (Round 5: adding the sign-extended low
    // part gave 0xfffffffeffffffff for `u64::MAX`.)
    out.push(slli(tmp, tmp, 32));
    out.push(srli(tmp, tmp, 32));
    out.push(add(rd, rd, tmp));
    out
}

// --- M extension (opcode 0x33, funct7 0x01; W forms opcode 0x3b) ---

/// `mul rd, rs1, rs2`.
pub fn mul(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 0, rd, 0x33)
}

/// `mulh rd, rs1, rs2` (signed x signed, high 64).
pub fn mulh(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 1, rd, 0x33)
}

/// `mulhsu rd, rs1, rs2` (signed x unsigned, high 64).
pub fn mulhsu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 2, rd, 0x33)
}

/// `mulhu rd, rs1, rs2` (unsigned x unsigned, high 64).
pub fn mulhu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 3, rd, 0x33)
}

/// `div rd, rs1, rs2`.
pub fn div(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 4, rd, 0x33)
}

/// `divu rd, rs1, rs2`.
pub fn divu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 5, rd, 0x33)
}

/// `rem rd, rs1, rs2`.
pub fn rem(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 6, rd, 0x33)
}

/// `remu rd, rs1, rs2`.
pub fn remu(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 7, rd, 0x33)
}

/// `mulw rd, rs1, rs2` (32-bit multiply, sign-extended).
pub fn mulw(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 0, rd, 0x3b)
}

/// `divw rd, rs1, rs2`.
pub fn divw(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 4, rd, 0x3b)
}

/// `remw rd, rs1, rs2`.
pub fn remw(rd: u32, rs1: u32, rs2: u32) -> u32 {
    r_type(0x01, rs2, rs1, 6, rd, 0x3b)
}

// --- A extension (opcode 0x2f) ---

/// AMO/LR/SC: funct5 in bits [31:27], aq/rl in bits [26:25].
/// `funct5`: 0 add, 1 swap, 2 lr, 3 sc, 4 xor, 8 or, 12 and,
/// 16 min, 20 max, 24 minu, 28 maxu. `aqrl`: bit 1 = aq, bit 0 = rl.
pub fn amo(funct5: u32, aqrl: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32) -> u32 {
    (funct5 << 27)
        | ((aqrl & 0x3) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (rd << 7)
        | 0x2f
}

/// `lr.d rd, (rs1)`.
pub fn lr_d(rd: u32, rs1: u32) -> u32 {
    amo(2, 0, 0, rs1, 3, rd)
}

/// `sc.d rd, rs2, (rs1)`.
pub fn sc_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(3, 0, rs2, rs1, 3, rd)
}

/// `amoadd.d rd, rs2, (rs1)` (`aqrl` 0; pass 2 for aq, 1 for rl).
pub fn amoadd_d(rd: u32, rs2: u32, rs1: u32, aqrl: u32) -> u32 {
    amo(0, aqrl, rs2, rs1, 3, rd)
}

/// `amoswap.d rd, rs2, (rs1)`.
pub fn amoswap_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(1, 0, rs2, rs1, 3, rd)
}

/// `amoxor.d rd, rs2, (rs1)`.
pub fn amoxor_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(4, 0, rs2, rs1, 3, rd)
}

/// `amoor.d rd, rs2, (rs1)`.
pub fn amoor_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(8, 0, rs2, rs1, 3, rd)
}

/// `amoand.d rd, rs2, (rs1)`.
pub fn amoand_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(12, 0, rs2, rs1, 3, rd)
}

/// `amomin.d rd, rs2, (rs1)`.
pub fn amomin_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(16, 0, rs2, rs1, 3, rd)
}

/// `amomax.d rd, rs2, (rs1)`.
pub fn amomax_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(20, 0, rs2, rs1, 3, rd)
}

/// `amominu.d rd, rs2, (rs1)`.
pub fn amominu_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(24, 0, rs2, rs1, 3, rd)
}

/// `amomaxu.d rd, rs2, (rs1)`.
pub fn amomaxu_d(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(28, 0, rs2, rs1, 3, rd)
}

/// `amoadd.w rd, rs2, (rs1)` (32-bit AMO, sign-extended result).
pub fn amoadd_w(rd: u32, rs2: u32, rs1: u32) -> u32 {
    amo(0, 0, rs2, rs1, 2, rd)
}

// --- Zicsr (opcode 0x73, I-type with the CSR address as imm) ---

/// `csrrw rd, csr, rs1` (funct3 1).
pub fn csrrw(rd: u32, csr: u16, rs1: u32) -> u32 {
    i_type(i32::from(csr), rs1, 1, rd, 0x73)
}

/// `csrrs rd, csr, rs1` (funct3 2).
pub fn csrrs(rd: u32, csr: u16, rs1: u32) -> u32 {
    i_type(i32::from(csr), rs1, 2, rd, 0x73)
}

/// `csrrc rd, csr, rs1` (funct3 3).
pub fn csrrc(rd: u32, csr: u16, rs1: u32) -> u32 {
    i_type(i32::from(csr), rs1, 3, rd, 0x73)
}

/// `csrrwi rd, csr, zimm` (funct3 5).
pub fn csrrwi(rd: u32, csr: u16, zimm: u32) -> u32 {
    i_type(i32::from(csr), zimm, 5, rd, 0x73)
}

// --- F/D extension ---

/// `flw rd, imm(rs1)` (opcode 0x07, funct3 2).
pub fn flw(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 2, rd, 0x07)
}

/// `fld rd, imm(rs1)` (opcode 0x07, funct3 3).
pub fn fld(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(imm, rs1, 3, rd, 0x07)
}

/// `fsw rs2, imm(rs1)` (opcode 0x27, funct3 2).
pub fn fsw(rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 2, 0x27)
}

/// `fsd rs2, imm(rs1)` (opcode 0x27, funct3 3).
pub fn fsd(rs2: u32, rs1: u32, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 3, 0x27)
}

/// Fused multiply-add: opcode 0x43 fmadd / 0x47 fmsub / 0x4b fnmsub /
/// 0x4f fnmadd; rs3 in bits [31:27], fmt in bit 25 (`is_double`).
pub fn fma(opcode: u32, rs3: u32, rs2: u32, rs1: u32, rm: u32, rd: u32, is_double: bool) -> u32 {
    (rs3 << 27)
        | (u32::from(is_double) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (rm << 12)
        | (rd << 7)
        | opcode
}

/// FP-OP (opcode 0x53): R-format with funct7 / funct3.
pub fn fop(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32) -> u32 {
    r_type(funct7, rs2, rs1, funct3, rd, 0x53)
}

// --- Compressed (16-bit) encoders ---
//
// Layouts are the inverse of `rv_core::decode::expand_compressed`.
// `rd_p`/`rs1_p`/`rs2_p` are compressed registers (x8..x15); pass the
// full register number and the encoder subtracts 8.

/// `c.addi4spn rd', sp, nzuimm` (nzuimm != 0, multiple of 4).
pub fn c_addi4spn(rd_p: u32, nzuimm: u32) -> u16 {
    ((((nzuimm >> 4) & 0x3) << 11)
        | (((nzuimm >> 6) & 0xf) << 7)
        | (((nzuimm >> 3) & 0x1) << 6)
        | (((nzuimm >> 2) & 0x1) << 5)
        | ((rd_p - 8) << 2)) as u16
}

/// `c.lw rd', uimm(rs1')`.
pub fn c_lw(rd_p: u32, rs1_p: u32, uimm: u32) -> u16 {
    ((((uimm >> 3) & 0x7) << 10)
        | (((uimm >> 2) & 0x1) << 6)
        | (((uimm >> 6) & 0x1) << 5)
        | ((rs1_p - 8) << 7)
        | ((rd_p - 8) << 2)
        | (2 << 13)) as u16
}

/// `c.sw rs2', uimm(rs1')`.
pub fn c_sw(rs2_p: u32, rs1_p: u32, uimm: u32) -> u16 {
    ((((uimm >> 3) & 0x7) << 10)
        | (((uimm >> 2) & 0x1) << 6)
        | (((uimm >> 6) & 0x1) << 5)
        | ((rs1_p - 8) << 7)
        | ((rs2_p - 8) << 2)
        | (6 << 13)) as u16
}

/// `c.ld rd', uimm(rs1')`.
pub fn c_ld(rd_p: u32, rs1_p: u32, uimm: u32) -> u16 {
    ((((uimm >> 3) & 0x7) << 10)
        | (((uimm >> 6) & 0x3) << 5)
        | ((rs1_p - 8) << 7)
        | ((rd_p - 8) << 2)
        | (3 << 13)) as u16
}

/// `c.sd rs2', uimm(rs1')`.
pub fn c_sd(rs2_p: u32, rs1_p: u32, uimm: u32) -> u16 {
    ((((uimm >> 3) & 0x7) << 10)
        | (((uimm >> 6) & 0x3) << 5)
        | ((rs1_p - 8) << 7)
        | ((rs2_p - 8) << 2)
        | (7 << 13)) as u16
}

/// `c.addi rd, imm` (6-bit signed imm).
pub fn c_addi(rd: u32, imm: i32) -> u16 {
    let imm = imm as u32;
    ((((imm >> 5) & 0x1) << 12) | (rd << 7) | ((imm & 0x1f) << 2) | 1) as u16
}

/// `c.addiw rd, imm` (6-bit signed imm, 32-bit result).
pub fn c_addiw(rd: u32, imm: i32) -> u16 {
    (u32::from(c_addi(rd, imm)) | (1 << 13)) as u16
}

/// `c.li rd, imm` (6-bit signed imm).
pub fn c_li(rd: u32, imm: i32) -> u16 {
    (u32::from(c_addi(rd, imm)) | (2 << 13)) as u16
}

/// `c.lui rd, imm6` (imm6 = bits [17:12] of the value, 6-bit signed).
pub fn c_lui(rd: u32, imm6: i32) -> u16 {
    let imm6 = imm6 as u32;
    ((((imm6 >> 5) & 0x1) << 12) | (rd << 7) | ((imm6 & 0x1f) << 2) | (3 << 13) | 1) as u16
}

/// `c.addi16sp imm` (10-bit signed imm, multiple of 16, != 0).
pub fn c_addi16sp(imm: i32) -> u16 {
    let imm = imm as u32;
    ((((imm >> 9) & 0x1) << 12)
        | (((imm >> 4) & 0x1) << 6)
        | (((imm >> 6) & 0x1) << 5)
        | (((imm >> 7) & 0x3) << 3)
        | (((imm >> 5) & 0x1) << 2)
        | (2 << 7)
        | (3 << 13)
        | 1) as u16
}

/// `c.srli rd', shamt`.
pub fn c_srli(rd_p: u32, shamt: u32) -> u16 {
    ((((shamt >> 5) & 0x1) << 12) | ((rd_p - 8) << 7) | ((shamt & 0x1f) << 2) | (4 << 13) | 1)
        as u16
}

/// `c.srai rd', shamt`.
pub fn c_srai(rd_p: u32, shamt: u32) -> u16 {
    (u32::from(c_srli(rd_p, shamt)) | (1 << 10)) as u16
}

/// `c.andi rd', imm` (6-bit signed imm).
pub fn c_andi(rd_p: u32, imm: i32) -> u16 {
    let imm = imm as u32;
    ((((imm >> 5) & 0x1) << 12)
        | ((rd_p - 8) << 7)
        | ((imm & 0x1f) << 2)
        | (4 << 13)
        | (2 << 10)
        | 1) as u16
}

/// `c.sub rd', rs2'`.
pub fn c_sub(rd_p: u32, rs2_p: u32) -> u16 {
    (((rd_p - 8) << 7) | ((rs2_p - 8) << 2) | (4 << 13) | (3 << 10) | 1) as u16
}

/// `c.xor rd', rs2'`.
pub fn c_xor(rd_p: u32, rs2_p: u32) -> u16 {
    (u32::from(c_sub(rd_p, rs2_p)) | (1 << 5)) as u16
}

/// `c.or rd', rs2'`.
pub fn c_or(rd_p: u32, rs2_p: u32) -> u16 {
    (u32::from(c_sub(rd_p, rs2_p)) | (2 << 5)) as u16
}

/// `c.and rd', rs2'`.
pub fn c_and(rd_p: u32, rs2_p: u32) -> u16 {
    (u32::from(c_sub(rd_p, rs2_p)) | (3 << 5)) as u16
}

/// `c.j imm` (12-bit signed byte offset).
pub fn c_j(imm: i32) -> u16 {
    let imm = imm as u32;
    ((((imm >> 11) & 0x1) << 12)
        | (((imm >> 4) & 0x1) << 11)
        | (((imm >> 8) & 0x3) << 9)
        | (((imm >> 10) & 0x1) << 8)
        | (((imm >> 6) & 0x1) << 7)
        | (((imm >> 7) & 0x1) << 6)
        | (((imm >> 1) & 0x7) << 3)
        | (((imm >> 5) & 0x1) << 2)
        | (5 << 13)
        | 1) as u16
}

/// `c.beqz rs1', imm` (9-bit signed byte offset).
pub fn c_beqz(rs1_p: u32, imm: i32) -> u16 {
    let imm = imm as u32;
    ((((imm >> 8) & 0x1) << 12)
        | (((imm >> 3) & 0x3) << 10)
        | ((rs1_p - 8) << 7)
        | (((imm >> 6) & 0x3) << 5)
        | (((imm >> 1) & 0x3) << 3)
        | (((imm >> 5) & 0x1) << 2)
        | (6 << 13)
        | 1) as u16
}

/// `c.bnez rs1', imm` (9-bit signed byte offset).
pub fn c_bnez(rs1_p: u32, imm: i32) -> u16 {
    (u32::from(c_beqz(rs1_p, imm)) | (1 << 13)) as u16
}

/// `c.slli rd, shamt`.
pub fn c_slli(rd: u32, shamt: u32) -> u16 {
    ((((shamt >> 5) & 0x1) << 12) | (rd << 7) | ((shamt & 0x1f) << 2) | 2) as u16
}

/// `c.lwsp rd, uimm(sp)` (rd != 0).
pub fn c_lwsp(rd: u32, uimm: u32) -> u16 {
    ((((uimm >> 5) & 0x1) << 12)
        | (rd << 7)
        | (((uimm >> 2) & 0x7) << 4)
        | (((uimm >> 6) & 0x3) << 2)
        | (2 << 13)
        | 2) as u16
}

/// `c.ldsp rd, uimm(sp)` (rd != 0).
pub fn c_ldsp(rd: u32, uimm: u32) -> u16 {
    ((((uimm >> 5) & 0x1) << 12)
        | (rd << 7)
        | (((uimm >> 3) & 0x3) << 5)
        | (((uimm >> 6) & 0x7) << 2)
        | (3 << 13)
        | 2) as u16
}

/// `c.swsp rs2, uimm(sp)`.
pub fn c_swsp(rs2: u32, uimm: u32) -> u16 {
    ((((uimm >> 2) & 0xf) << 9) | (((uimm >> 6) & 0x3) << 7) | (rs2 << 2) | (6 << 13) | 2) as u16
}

/// `c.sdsp rs2, uimm(sp)`.
pub fn c_sdsp(rs2: u32, uimm: u32) -> u16 {
    ((((uimm >> 3) & 0x7) << 10) | (((uimm >> 6) & 0x7) << 7) | (rs2 << 2) | (7 << 13) | 2) as u16
}

/// `c.jr rs1` (rs1 != 0).
pub fn c_jr(rs1: u32) -> u16 {
    ((rs1 << 7) | (4 << 13) | 2) as u16
}

/// `c.mv rd, rs2`.
pub fn c_mv(rd: u32, rs2: u32) -> u16 {
    ((rd << 7) | (rs2 << 2) | (4 << 13) | 2) as u16
}

/// `c.jalr rs1` (rs1 != 0; link goes to ra).
pub fn c_jalr(rs1: u32) -> u16 {
    ((1 << 12) | (rs1 << 7) | (4 << 13) | 2) as u16
}

/// `c.add rd, rs2`.
pub fn c_add(rd: u32, rs2: u32) -> u16 {
    ((1 << 12) | (rd << 7) | (rs2 << 2) | (4 << 13) | 2) as u16
}

/// `c.ebreak`.
pub fn c_ebreak() -> u16 {
    0x9002
}

// --- Round 5: guest-program builder + corpus ---

/// Code segment base address for corpus programs.
pub const CODE_BASE: u64 = 0x10000;
/// Data segment base address for corpus programs.
pub const DATA_BASE: u64 = 0x20000;

/// A hand-assembled guest program: a code segment (mixed 16/32-bit
/// instructions) plus a data segment. Conventions: `s0` points at
/// the data segment (`DATA_BASE`), `s1` at the results area
/// (`DATA_BASE + 0x100` unless the program says otherwise).
/// The program writes its results into the data segment and finishes
/// with [`GuestProgram::finish`], which writes a data range to
/// stdout and exits — so the expected stdout is just the expected
/// result bytes.
pub struct GuestProgram {
    code: Vec<u8>,
    data: Vec<u8>,
    /// Extra zeroed bytes after `data` in the RW segment (scratch /
    /// stack area).
    scratch: u64,
}

impl GuestProgram {
    pub fn new(data: Vec<u8>, scratch: u64) -> Self {
        Self {
            code: Vec::new(),
            data,
            scratch,
        }
    }

    /// Current byte offset in the code buffer (for branch targets).
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    pub fn push32(&mut self, w: u32) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    pub fn push16(&mut self, h: u16) {
        self.code.extend_from_slice(&h.to_le_bytes());
    }

    /// Append raw instruction bytes (fuzzer use: mixed 16/32-bit).
    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    /// Append a sequence of 32-bit instructions.
    pub fn extend32(&mut self, words: &[u32]) {
        for w in words {
            self.push32(*w);
        }
    }

    /// Overwrite the 32-bit word at byte offset `pos` (forward-jump
    /// fixups).
    pub fn patch32(&mut self, pos: usize, w: u32) {
        self.code[pos..pos + 4].copy_from_slice(&w.to_le_bytes());
    }

    /// Overwrite the 16-bit halfword at byte offset `pos`.
    pub fn patch16(&mut self, pos: usize, h: u16) {
        self.code[pos..pos + 2].copy_from_slice(&h.to_le_bytes());
    }

    /// `lui s0, 0x20` — point s0 at the data segment.
    pub fn set_data_ptr(&mut self) {
        self.push32(lui(S0, 0x20));
    }

    /// `lui s1, 0x20; addi s1, s1, 0x100` — point s1 at the results area.
    pub fn set_result_ptr(&mut self) {
        self.push32(lui(S1, 0x20));
        self.push32(addi(S1, S1, 0x100));
    }

    /// Write `len` bytes from data offset `off` to stdout (fd 1) and
    /// continue. `off`/`len` must fit a 12-bit signed immediate.
    pub fn emit_write(&mut self, off: i32, len: i32) {
        self.push32(lui(A1, 0x20));
        self.push32(addi(A1, A1, off));
        self.push32(addi(A0, 0, 1));
        self.push32(addi(A2, 0, len));
        self.push32(addi(A7, 0, 64));
        self.push32(ecall());
    }

    /// `exit_group(code)`; ends the program.
    pub fn emit_exit(&mut self, code: i32) {
        self.push32(addi(A0, 0, code));
        self.push32(addi(A7, 0, 93));
        self.push32(ecall());
    }

    /// Emit a write of the results area followed by `exit_group`.
    pub fn finish(&mut self, off: i32, len: i32, code: i32) {
        self.emit_write(off, len);
        self.emit_exit(code);
    }

    /// Build the ELF: code segment RX at `CODE_BASE`, data segment
    /// RW at `DATA_BASE` (`data.len() + scratch` bytes, zero-filled).
    pub fn to_elf(&self) -> Vec<u8> {
        build_elf(
            CODE_BASE + header_size(2),
            &[
                SegmentSpec {
                    vaddr: CODE_BASE,
                    flags: crate::elf::PF_R | crate::elf::PF_X,
                    data: self.code.clone(),
                    memsz: 0,
                },
                SegmentSpec {
                    vaddr: DATA_BASE,
                    flags: crate::elf::PF_R | crate::elf::PF_W,
                    data: self.data.clone(),
                    memsz: self.data.len() as u64 + self.scratch,
                },
            ],
        )
    }
}

/// One corpus program plus what a correct run must produce.
///
/// There is no differential oracle (no QEMU, no cross-gcc, no
/// riscv-tests offline), so expectations are recorded here: the
/// result bytes the guest must print, the exit code, and — for the
/// trap cases — the exact trap kind.
pub struct CorpusProgram {
    pub elf: Vec<u8>,
    pub expected_stdout: Vec<u8>,
    pub expected_exit: i32,
    pub expected_trap: Option<TrapKind>,
}

impl CorpusProgram {
    fn ok(elf: Vec<u8>, expected_stdout: Vec<u8>, expected_exit: i32) -> Self {
        Self {
            elf,
            expected_stdout,
            expected_exit,
            expected_trap: None,
        }
    }

    fn trap(elf: Vec<u8>, expected_stdout: Vec<u8>, kind: TrapKind) -> Self {
        Self {
            elf,
            expected_stdout,
            expected_exit: 1,
            expected_trap: Some(kind),
        }
    }
}

/// Pack `u64` results as little-endian bytes (the corpus stdout).
pub fn u64s(values: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// --- (a) M edge cases ---

/// M: div-by-zero, INT64_MIN/-1, MULH vs MULHSU vs MULHU, W forms.
/// Results are 14 `u64`s at data offset 0x100.
pub fn m_edge_prog() -> CorpusProgram {
    let mut p = GuestProgram::new(vec![0u8; 0x100], 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    // t0 = INT64_MIN, t1 = -1.
    p.extend32(&li64(T0, T6, i64::MIN as u64));
    p.extend32(&li64(T1, T6, u64::MAX));
    // div / rem INT64_MIN / -1.
    p.push32(div(T2, T0, T1));
    p.push32(sd(T2, S1, 0));
    p.push32(rem(T2, T0, T1));
    p.push32(sd(T2, S1, 8));
    // div / rem by zero (divisor x0).
    p.push32(div(T2, T0, 0));
    p.push32(sd(T2, S1, 16));
    p.push32(rem(T2, T0, 0));
    p.push32(sd(T2, S1, 24));
    p.push32(divu(T2, T0, 0));
    p.push32(sd(T2, S1, 32));
    p.push32(remu(T2, T0, 0));
    p.push32(sd(T2, S1, 40));
    // MULH / MULHSU / MULHU of INT64_MIN x -1 (the distinguishing case).
    p.push32(mulh(T2, T0, T1));
    p.push32(sd(T2, S1, 48));
    p.push32(mulhsu(T2, T0, T1));
    p.push32(sd(T2, S1, 56));
    p.push32(mulhu(T2, T0, T1));
    p.push32(sd(T2, S1, 64));
    // W forms: t0 = 0x7fffffff, t1 = 2 -> mulw -2; then INT32_MIN / -1.
    p.extend32(&li32(T0, 0x7fff_ffff));
    p.extend32(&li32(T1, 2));
    p.push32(mulw(T2, T0, T1));
    p.push32(sd(T2, S1, 72));
    p.extend32(&li32(T0, 0x8000_0000));
    p.extend32(&li32(T1, 0xffff_ffff));
    p.push32(divw(T2, T0, T1));
    p.push32(sd(T2, S1, 80));
    p.push32(remw(T2, T0, T1));
    p.push32(sd(T2, S1, 88));
    p.push32(divw(T2, T0, 0));
    p.push32(sd(T2, S1, 96));
    p.push32(remw(T2, T0, 0));
    p.push32(sd(T2, S1, 104));
    p.finish(0x100, 14 * 8, 0);

    // Expected values, computed with plain Rust wrapping arithmetic
    // (independent of the CPU under test). Note: `wrapping_div` /
    // `wrapping_rem` panic on a zero divisor, so the divide-by-zero
    // cases are literals: x/0 -> -1, x%0 -> x.
    let min = i64::MIN;
    let expected = u64s(&[
        min.wrapping_div(-1) as u64,
        min.wrapping_rem(-1) as u64,
        (-1i64) as u64, // div by zero
        min as u64,     // rem by zero
        u64::MAX,       // divu by zero
        min as u64,     // remu by zero
        ((-(min as i128)) >> 64) as u64,
        ((min as i128 * (u64::MAX as i128)) >> 64) as u64,
        (((min as u64) as u128 * (u64::MAX as u128)) >> 64) as u64,
        (0x7fff_ffffi64.wrapping_mul(2) as i32) as i64 as u64,
        (i32::MIN.wrapping_div(-1)) as i64 as u64,
        (i32::MIN.wrapping_rem(-1)) as i64 as u64,
        (-1i64) as u64,           // divw by zero
        (i32::MIN) as i64 as u64, // remw by zero
    ]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

// --- (b) A: AMO ops, LR/SC success + failure paths ---

/// A: all ten AMO ops (D + one W), LR/SC success, failure after an
/// intervening store, failure on a wrong address, aq bit accepted.
/// Results are 17 `u64`s at data offset 0x100; the cell is at 0x00
/// (starts 0x100), the W cell at 0x08 (starts 0).
pub fn a_amo_prog() -> CorpusProgram {
    let mut data = vec![0u8; 0x100];
    data[0..8].copy_from_slice(&0x100u64.to_le_bytes());
    let mut p = GuestProgram::new(data, 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    // t1 = 5; amoadd.d -> old 0x100, cell 0x105.
    p.push32(addi(T1, 0, 5));
    p.push32(amoadd_d(T2, T1, S0, 0));
    p.push32(sd(T2, S1, 0));
    // amoswap.d t1=5 -> old 0x105, cell 5.
    p.push32(amoswap_d(T2, T1, S0));
    p.push32(sd(T2, S1, 8));
    // amoxor.d t1=0xff -> old 5, cell 0xfa.
    p.push32(addi(T1, 0, 0xff));
    p.push32(amoxor_d(T2, T1, S0));
    p.push32(sd(T2, S1, 16));
    // amoor.d t1=0x100 -> old 0xfa, cell 0x1fa.
    p.extend32(&li32(T1, 0x100));
    p.push32(amoor_d(T2, T1, S0));
    p.push32(sd(T2, S1, 24));
    // amoand.d t1=0x0f -> old 0x1fa, cell 0x0a.
    p.push32(addi(T1, 0, 0x0f));
    p.push32(amoand_d(T2, T1, S0));
    p.push32(sd(T2, S1, 32));
    // amomin.d t1=-10 -> old 0x0a, cell -10.
    p.push32(addi(T1, 0, -10));
    p.push32(amomin_d(T2, T1, S0));
    p.push32(sd(T2, S1, 40));
    // amomax.d t1=100 -> old -10, cell 100.
    p.push32(addi(T1, 0, 100));
    p.push32(amomax_d(T2, T1, S0));
    p.push32(sd(T2, S1, 48));
    // amominu.d t1=3 -> old 100, cell 3.
    p.push32(addi(T1, 0, 3));
    p.push32(amominu_d(T2, T1, S0));
    p.push32(sd(T2, S1, 56));
    // amomaxu.d t1=7 -> old 3, cell 7.
    p.push32(addi(T1, 0, 7));
    p.push32(amomaxu_d(T2, T1, S0));
    p.push32(sd(T2, S1, 64));
    // Final cell value: 7.
    p.push32(ld(T2, S0, 0));
    p.push32(sd(T2, S1, 72));
    // W form: amoadd.w t1=-1 on the cell at +8 (starts 0) -> old 0,
    // cell low 32 = 0xffffffff, sign-extended on load.
    p.push32(addi(T1, 0, -1));
    p.push32(addi(T0, S0, 8));
    p.push32(amoadd_w(T2, T1, T0));
    p.push32(sd(T2, S1, 80));
    p.push32(ld(T2, S0, 8));
    p.push32(sd(T2, S1, 88));
    // LR/SC success: lr.d (7), sc.d 42 -> 0, cell 42.
    p.push32(lr_d(T2, S0));
    p.push32(addi(T1, 0, 42));
    p.push32(sc_d(T2, T1, S0));
    p.push32(sd(T2, S1, 96));
    p.push32(ld(T2, S0, 0));
    p.push32(sd(T2, S1, 104));
    // LR/SC failure after an intervening plain store.
    p.push32(lr_d(T2, S0));
    p.push32(sd(T1, S0, 0));
    p.push32(sc_d(T2, T1, S0));
    p.push32(sd(T2, S1, 112));
    // LR/SC failure on a wrong address: reserve (s0), sc to (s0+8).
    p.push32(lr_d(T2, S0));
    p.push32(addi(T0, S0, 8));
    p.push32(sc_d(T2, T1, T0));
    p.push32(sd(T2, S1, 120));
    // aq bit accepted: amoadd.d with aq=1 -> old 42.
    p.push32(amoadd_d(T2, T1, S0, 2));
    p.push32(sd(T2, S1, 128));
    p.finish(0x100, 17 * 8, 0);

    let expected = u64s(&[
        0x100,                 // amoadd old
        0x105,                 // amoswap old
        5,                     // amoxor old
        0xfa,                  // amoor old
        0x1fa,                 // amoand old
        0x0a,                  // amomin old
        (-10i64) as u64,       // amomax old
        100,                   // amominu old
        3,                     // amomaxu old
        7,                     // final cell
        0,                     // amoadd.w old
        0x0000_0000_ffff_ffff, // W cell: AMO.W writes only the low
        // 32 bits, so the 64-bit load is zero-extended, not
        // sign-extended (the sign extension applies to the value
        // returned in rd, not to memory)
        0,  // sc.d success
        42, // cell after sc.d
        1,  // sc.d after intervening store
        1,  // sc.d wrong address
        42, // amoadd.d aq old
    ]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

// --- (b) B: Zba/Zbb/Zbs/Zicond ---

/// B: Zba (sh1/2/3add, add.uw, slli.uw), Zbb (clz/ctz/cpop,
/// rol/ror, min/max/minu/maxu, andn/orn/xnor, sext.b/sext.h,
/// zext.h, orc.b, rev8), Zbs (bset/bclr/bext/binv + immediate
/// forms, including shamt >= 32), Zicond (czero.eqz/nez).
/// Results are 36 `u64`s at data offset 0x100. Expectations
/// are computed in plain Rust from the same input literals —
/// not from the CPU under test. (Stage 2: the riscv-tests
/// suite covers these too, but the corpus runs in `cargo test`
/// with no toolchain or suite download.)
pub fn b_prog() -> CorpusProgram {
    let data = vec![0u8; 0x100];
    let mut p = GuestProgram::new(data, 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    // Inputs: a = 0x8000_0000_0000_0001, b = 1, c = -5, d = 3,
    // e = 0xffff_ffff, f = 1.
    p.extend32(&li64(A0, T2, 0x8000_0000_0000_0001));
    p.extend32(&li64(A1, T2, 1));
    p.extend32(&li64(A2, T2, (-5i64) as u64));
    p.extend32(&li64(A3, T2, 3));
    p.extend32(&li64(A4, T2, 0xffff_ffff));
    p.extend32(&li64(A5, T2, 1));
    // A helper: run one op into T0 and store it at the next
    // result slot. (Written out longhand below so each line
    // reads as the instruction it is.)
    let mut off = 0i32;
    macro_rules! res {
        ($w:expr) => {{
            p.push32($w);
            p.push32(sd(T0, S1, off));
            off += 8;
        }};
    }
    res!(r_type(0x10, A1, A0, 2, T0, 0x33)); // sh1add
    res!(r_type(0x10, A1, A0, 4, T0, 0x33)); // sh2add
    res!(r_type(0x10, A1, A0, 6, T0, 0x33)); // sh3add
    res!(r_type(0x04, A5, A4, 0, T0, 0x3b)); // add.uw
    res!(i_type(0x85, A4, 1, T0, 0x1b)); // slli.uw x10, x6, 5
    res!(i_type(0x600, A0, 1, T0, 0x13)); // clz
    res!(i_type(0x601, A0, 1, T0, 0x13)); // ctz
    res!(i_type(0x602, A0, 1, T0, 0x13)); // cpop
    res!(r_type(0x30, A1, A0, 1, T0, 0x33)); // rol
    res!(r_type(0x30, A1, A0, 5, T0, 0x33)); // ror
    res!(r_type(0x05, A3, A2, 4, T0, 0x33)); // min
    res!(r_type(0x05, A3, A2, 6, T0, 0x33)); // max
    res!(r_type(0x05, A3, A2, 5, T0, 0x33)); // minu
    res!(r_type(0x05, A3, A2, 7, T0, 0x33)); // maxu
    res!(r_type(0x20, A3, A2, 7, T0, 0x33)); // andn
    res!(r_type(0x20, A3, A2, 6, T0, 0x33)); // orn
    res!(r_type(0x20, A3, A2, 4, T0, 0x33)); // xnor
                                             // Bit ops on x = 0b1010, bit index 2.
    p.push32(addi(A6, 0, 0b1010));
    p.push32(addi(A7, 0, 2));
    res!(r_type(0x14, A7, A6, 1, T0, 0x33)); // bset
    res!(r_type(0x24, A7, A6, 1, T0, 0x33)); // bclr
    res!(r_type(0x24, A7, A6, 5, T0, 0x33)); // bext
    res!(r_type(0x34, A7, A6, 1, T0, 0x33)); // binv
    res!(i_type(0x285, A6, 1, T0, 0x13)); // bseti 5
    res!(i_type(0x481, A6, 1, T0, 0x13)); // bclri 1
    res!(i_type(0x683, A6, 1, T0, 0x13)); // binvi 3
    res!(i_type(0x483, A6, 5, T0, 0x13)); // bexti 3
    res!(i_type(0x628, A6, 5, T0, 0x13)); // rori 40
    res!(i_type(0x2bf, A6, 1, T0, 0x13)); // bseti 63
                                          // czero.eqz zeroes when the condition (rs2) is 0, else
                                          // returns rs1; czero.nez zeroes when it is nonzero, else
                                          // returns rs1. Exercise both branches.
    p.push32(addi(A7, 0, 0));
    res!(r_type(0x07, A7, A6, 5, T0, 0x33)); // czero.eqz, cond 0
    res!(r_type(0x07, A7, A6, 7, T0, 0x33)); // czero.nez, cond 0
    p.push32(addi(A7, 0, 2));
    res!(r_type(0x07, A7, A6, 5, T0, 0x33)); // czero.eqz, cond 2
    res!(r_type(0x07, A7, A6, 7, T0, 0x33)); // czero.nez, cond 2
                                             // Unary ops: reload A6 each time.
    p.extend32(&li64(A6, T2, 0x80));
    res!(i_type(0x604, A6, 1, T0, 0x13)); // sext.b
    p.extend32(&li64(A6, T2, 0x8000));
    res!(i_type(0x605, A6, 1, T0, 0x13)); // sext.h
    p.extend32(&li64(A6, T2, 0x1234_5678));
    res!(r_type(0x04, 0, A6, 4, T0, 0x3b)); // zext.h
    p.extend32(&li64(A6, T2, 0x0102_0304_0506_0708));
    res!(i_type(0x287, A6, 5, T0, 0x13)); // orc.b
    res!(i_type(0x6b8, A6, 5, T0, 0x13)); // rev8
    p.finish(0x100, off, 0);

    let a: u64 = 0x8000_0000_0000_0001;
    let c: u64 = (-5i64) as u64;
    let d: u64 = 3;
    let x: u64 = 0b1010;
    let expected = u64s(&[
        a.wrapping_shl(1).wrapping_add(1), // sh1add
        a.wrapping_shl(2).wrapping_add(1), // sh2add
        a.wrapping_shl(3).wrapping_add(1), // sh3add
        0x1_0000_0000,                     // add.uw
        0x001f_ffff_ffe0,                  // slli.uw
        0,                                 // clz
        0,                                 // ctz
        2,                                 // cpop
        a.rotate_left(1),                  // rol
        a.rotate_right(1),                 // ror
        c,                                 // min
        d,                                 // max
        d,                                 // minu
        c,                                 // maxu
        c & !d,                            // andn
        c | !d,                            // orn
        !(c ^ d),                          // xnor
        x | 4,                             // bset bit 2
        x & !4,                            // bclr bit 2
        (x >> 2) & 1,                      // bext bit 2
        x ^ 4,                             // binv bit 2
        x | 32,                            // bseti 5
        x & !2,                            // bclri 1
        x ^ 8,                             // binvi 3
        (x >> 3) & 1,                      // bexti 3
        x.rotate_right(40),                // rori 40
        x | (1 << 63),                     // bseti 63
        0,                                 // czero.eqz, cond 0
        x,                                 // czero.nez, cond 0
        x,                                 // czero.eqz, cond 2
        0,                                 // czero.nez, cond 2
        0xffff_ffff_ffff_ff80,             // sext.b 0x80
        0xffff_ffff_ffff_8000,             // sext.h 0x8000
        0x5678,                            // zext.h 0x12345678
        0xffff_ffff_ffff_ffff,             // orc.b
        0x0807_0605_0403_0201,             // rev8
    ]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

// --- (b2) Zacas: amocas.d / amocas.w / amocas.q ---

/// Zacas: amocas.d (match + miss), amocas.w (match),
/// amocas.q (match + miss). rd is the compare value in and
/// the old value out; rs2 is the swap value. Results are 10
/// `u64`s at data offset 0x100.
pub fn zacas_prog() -> CorpusProgram {
    let mut data = vec![0u8; 0x100];
    data[0..8].copy_from_slice(&42u64.to_le_bytes());
    data[8..12].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    data[16..24].copy_from_slice(&0x1111_1111_1111_1111u64.to_le_bytes());
    data[24..32].copy_from_slice(&0x2222_2222_2222_2222u64.to_le_bytes());
    let mut p = GuestProgram::new(data, 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    let mut off = 0i32;
    // amocas.d match: compare 42, swap 99 -> mem 99, rd 42.
    p.extend32(&li64(A0, T2, 42));
    p.extend32(&li64(A1, T2, 99));
    p.push32(amo(5, 0, A1, S0, 3, A0)); // amocas.d a0, a1, (s0)
    p.push32(sd(A0, S1, off));
    off += 8;
    // amocas.d miss: compare 42, mem is 99 -> rd 99, mem stays.
    p.push32(amo(5, 0, A1, S0, 3, A0));
    p.push32(sd(A0, S1, off));
    off += 8;
    p.push32(ld(T0, S0, 0));
    p.push32(sd(T0, S1, off));
    off += 8;
    // amocas.w match: compare 0x80000000, swap 7 -> mem 7,
    // rd = sext(0x80000000).
    p.extend32(&li64(A0, T2, 0x8000_0000));
    p.extend32(&li64(A1, T2, 7));
    p.push32(addi(T1, S0, 8));
    p.push32(amo(5, 0, A1, T1, 2, A0)); // amocas.w a0, a1, (s0+8)
    p.push32(sd(A0, S1, off));
    off += 8;
    p.push32(lw(T0, S0, 8));
    p.push32(sd(T0, S1, off));
    off += 8;
    // amocas.q match: compare pair (0x1111.., 0x2222..),
    // swap pair (0x3333.., 0x4444..) at s0+16. The pair
    // registers must be even: rd = a2/a3, rs2 = a4/a5.
    p.extend32(&li64(A2, T2, 0x1111_1111_1111_1111));
    p.extend32(&li64(A3, T2, 0x2222_2222_2222_2222));
    p.extend32(&li64(A4, T2, 0x3333_3333_3333_3333));
    p.extend32(&li64(A5, T2, 0x4444_4444_4444_4444));
    p.push32(addi(T1, S0, 16));
    p.push32(amo(5, 0, A4, T1, 4, A2)); // amocas.q a2, a4, (s0+16)
    p.push32(sd(A2, S1, off));
    off += 8;
    p.push32(sd(A3, S1, off));
    off += 8;
    p.push32(ld(T0, S0, 16));
    p.push32(sd(T0, S1, off));
    off += 8;
    p.push32(ld(T0, S0, 24));
    p.push32(sd(T0, S1, off));
    off += 8;
    // amocas.q miss: compare pair is still (0x1111..,
    // 0x2222..), mem is now the swap pair -> rd pair = old.
    p.push32(amo(5, 0, A4, T1, 4, A2));
    p.push32(sd(A2, S1, off));
    off += 8;
    p.finish(0x100, off, 0);

    let expected = u64s(&[
        42,                    // amocas.d match: old
        99,                    // amocas.d miss: old
        99,                    // cell after miss
        0xffff_ffff_8000_0000, // amocas.w match: old, sext
        7,                     // W cell after match
        0x1111_1111_1111_1111, // amocas.q match: old low
        0x2222_2222_2222_2222, // amocas.q match: old high
        0x3333_3333_3333_3333, // Q cell low after match
        0x4444_4444_4444_4444, // Q cell high after match
        0x3333_3333_3333_3333, // amocas.q miss: old low
    ]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

// --- (c) C: compressed branches/jumps, c.addi4spn, sp-relative loads ---

/// C: c.addi4spn, c.li/c.addi/c.slli/c.srli/c.andi, CA arithmetic,
/// c.addiw, c.addi16sp, c.lw/c.sw, c.ld/c.sd, c.lwsp/c.swsp,
/// c.ldsp/c.sdsp, c.j, c.beqz/c.bnez (taken + not taken), c.jalr
/// (link = pc+2), c.jr, c.mv/c.add, c.lui.
/// Results are 20 `u64`s at data offset 0x100. `sp` is set to
/// `DATA_BASE + 0x800` (inside the 0x1000-byte scratch area).
pub fn c_prog() -> CorpusProgram {
    let mut p = GuestProgram::new(vec![0u8; 0x100], 0x1000);
    p.set_data_ptr();
    p.set_result_ptr();
    // sp = DATA_BASE + 0x800. (0x800 does not fit a 12-bit signed
    // addi immediate — 0x800 decodes as -2048 — so go via 0x21000.)
    p.push32(lui(SP, 0x21));
    p.push32(addi(SP, SP, -2048));
    // c.addi4spn a0, sp, 48 -> a0 = 0x20830.
    p.push16(c_addi4spn(A0, 48));
    p.push32(sd(A0, S1, 0));
    // c.li / c.addi / c.slli / c.srli / c.andi: 5 -> 8 -> 32 -> 8 -> 8.
    p.push16(c_li(A0, 5));
    p.push16(c_addi(A0, 3));
    p.push16(c_slli(A0, 2));
    p.push16(c_srli(A0, 2));
    p.push16(c_andi(A0, 0xf));
    p.push32(sd(A0, S1, 8));
    // CA arithmetic on a1/a2 (12, 10): sub 2, xor 6, or 14, and 8.
    p.push16(c_li(A1, 12));
    p.push16(c_li(A2, 10));
    p.push16(c_sub(A1, A2));
    p.push32(sd(A1, S1, 16));
    p.push16(c_li(A1, 12));
    p.push16(c_xor(A1, A2));
    p.push32(sd(A1, S1, 24));
    p.push16(c_li(A1, 12));
    p.push16(c_or(A1, A2));
    p.push32(sd(A1, S1, 32));
    p.push16(c_li(A1, 12));
    p.push16(c_and(A1, A2));
    p.push32(sd(A1, S1, 40));
    // c.addiw: 0x80000001 + 1 wraps in 32 bits, sign-extended.
    p.extend32(&li32(A1, 0x8000_0001));
    p.push16(c_addiw(A1, 1));
    p.push32(sd(A1, S1, 48));
    // c.addi16sp -32 -> sp = 0x207e0; restore with +32.
    p.push16(c_addi16sp(-32));
    p.push32(sd(SP, S1, 56));
    p.push16(c_addi16sp(32));
    // c.sw / c.lw at 16(s0): low 32 bits of a1 round-trip, sign-extended.
    p.push16(c_sw(A1, S0, 16));
    p.push16(c_lw(A2, S0, 16));
    p.push32(sd(A2, S1, 64));
    // c.sd / c.ld at 24(s0): full 64-bit round-trip.
    p.push16(c_sd(A1, S0, 24));
    p.push16(c_ld(A2, S0, 24));
    p.push32(sd(A2, S1, 72));
    // c.swsp / c.lwsp at 0(sp); c.sdsp / c.ldsp at 8(sp).
    p.push16(c_swsp(A1, 0));
    p.push16(c_lwsp(A2, 0));
    p.push32(sd(A2, S1, 80));
    p.push16(c_sdsp(A1, 8));
    p.push16(c_ldsp(A2, 8));
    p.push32(sd(A2, S1, 88));
    // c.j over one instruction: a1 stays 11.
    p.push16(c_li(A1, 11));
    let j_pos = p.pos();
    p.push16(c_j(0));
    p.push16(c_li(A1, 22)); // skipped
    let j_target = p.pos();
    p.patch16(j_pos, c_j((j_target - j_pos) as i32));
    p.push32(sd(A1, S1, 96));
    // c.beqz taken (a1 == 0): a1 stays 0.
    p.push16(c_li(A1, 0));
    let bz_pos = p.pos();
    p.push16(c_beqz(A1, 0));
    p.push16(c_li(A1, 22)); // skipped
    let bz_target = p.pos();
    p.patch16(bz_pos, c_beqz(A1, (bz_target - bz_pos) as i32));
    p.push32(sd(A1, S1, 104));
    // c.bnez taken (a1 == 7): a1 stays 7.
    p.push16(c_li(A1, 7));
    let bnz_pos = p.pos();
    p.push16(c_bnez(A1, 0));
    p.push16(c_li(A1, 22)); // skipped
    let bnz_target = p.pos();
    p.patch16(bnz_pos, c_bnez(A1, (bnz_target - bnz_pos) as i32));
    p.push32(sd(A1, S1, 112));
    // c.beqz not taken (a1 == 5): falls through to a1 = 9.
    p.push16(c_li(A1, 5));
    let bz2_pos = p.pos();
    p.push16(c_beqz(A1, 0));
    p.push16(c_li(A1, 9));
    let bz2_target = p.pos();
    p.patch16(bz2_pos, c_beqz(A1, (bz2_target - bz2_pos) as i32));
    p.push32(sd(A1, S1, 120));
    // c.jalr: t0 = address of the jalr target block (via auipc+addi);
    // link (ra) = address of the instruction after c.jalr.
    let auipc_pos = p.pos();
    p.push32(auipc(T0, 0));
    let addi_pos = p.pos();
    p.push32(addi(T0, T0, 0));
    let jalr_pos = p.pos();
    p.push16(c_jalr(T0));
    // Return lands here: c.jr test.
    let auipc2_pos = p.pos();
    p.push32(auipc(T0, 0));
    let addi2_pos = p.pos();
    p.push32(addi(T0, T0, 0));
    p.push16(c_jr(T0));
    // Skip the target blocks on the fall-through path.
    let jend_pos = p.pos();
    p.push16(c_j(0));
    // jr target block: a1 = 77, then jump to the end.
    let jr_target = p.pos();
    p.extend32(&li32(A1, 77));
    p.push32(sd(A1, S1, 136));
    let jrj_pos = p.pos();
    p.push16(c_j(0));
    // jalr target block: store the link register, return.
    let jalr_target = p.pos();
    p.push32(sd(1, S1, 128)); // ra
    p.push16(c_jr(1));
    let end = p.pos();
    // Fixups: auipc-relative target addresses, and the jumps to `end`.
    p.patch32(addi_pos, addi(T0, T0, (jalr_target - auipc_pos) as i32));
    p.patch32(addi2_pos, addi(T0, T0, (jr_target - auipc2_pos) as i32));
    p.patch16(jend_pos, c_j((end - jend_pos) as i32));
    p.patch16(jrj_pos, c_j((end - jrj_pos) as i32));
    // c.mv / c.add: a2 = 3, then 3 + 3 = 6.
    p.push16(c_li(A1, 3));
    p.push16(c_mv(A2, A1));
    p.push16(c_add(A2, A1));
    p.push32(sd(A2, S1, 144));
    // c.lui with imm6 = -1: a1 = 0xffff_ffff_ffff_f000.
    p.push16(c_lui(A1, -1));
    p.push32(sd(A1, S1, 152));
    p.finish(0x100, 20 * 8, 0);

    // The jalr link is the absolute address of the instruction after
    // c.jalr (entry + jalr_pos + 2).
    let entry = CODE_BASE + header_size(2);
    let expected = u64s(&[
        0x20830,                     // c.addi4spn
        8,                           // li/addi/slli/srli/andi
        2,                           // c.sub
        6,                           // c.xor
        14,                          // c.or
        8,                           // c.and
        0xffff_ffff_8000_0002,       // c.addiw
        0x207e0,                     // c.addi16sp
        0xffff_ffff_8000_0002,       // c.lw
        0xffff_ffff_8000_0002,       // c.ld
        0xffff_ffff_8000_0002,       // c.lwsp
        0xffff_ffff_8000_0002,       // c.ldsp
        11,                          // c.j
        0,                           // c.beqz taken
        7,                           // c.bnez taken
        9,                           // c.beqz not taken
        entry + jalr_pos as u64 + 2, // c.jalr link
        77,                          // c.jr target
        6,                           // c.mv / c.add
        0xffff_ffff_ffff_f000,       // c.lui -1
    ]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

// --- (d) F/D: FMA single-rounding, conversions with overflow, FCLASS,
// NaN-boxing round-trip ---

/// F: the Round 4a single-rounding FMA case, conversion overflow /
/// NaN saturation, RNE vs RTZ on 3.5, FCLASS across six classes,
/// NaN-boxing round-trip, final fcsr.
/// Results are 17 `u64`s at data offset 0x100.
pub fn f_prog() -> CorpusProgram {
    // f32 constants in the data segment (offsets 0..52).
    let mut data = vec![0u8; 0x100];
    let put32 = |data: &mut Vec<u8>, off: usize, bits: u32| {
        data[off..off + 4].copy_from_slice(&bits.to_le_bytes());
    };
    put32(&mut data, 0, 1.6875f32.to_bits());
    put32(&mut data, 4, 0x3fdd_1c50);
    put32(&mut data, 8, 0x8d80_0000); // -2^-100
    put32(&mut data, 12, 1e30f32.to_bits());
    put32(&mut data, 16, 0x7fc0_0000); // qNaN
    put32(&mut data, 20, (-1.0f32).to_bits());
    put32(&mut data, 24, 2.5f32.to_bits());
    put32(&mut data, 28, 0x7f80_0001); // sNaN
    put32(&mut data, 32, (-0.0f32).to_bits());
    put32(&mut data, 36, f32::INFINITY.to_bits());
    put32(&mut data, 40, f32::NEG_INFINITY.to_bits());
    put32(&mut data, 44, 0x0000_0001); // +subnormal
    put32(&mut data, 48, 3.5f32.to_bits());

    let mut p = GuestProgram::new(data, 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    // FMA single-rounding case (Round 4a values).
    p.push32(flw(1, S0, 0));
    p.push32(flw(2, S0, 4));
    p.push32(flw(3, S0, 8));
    p.push32(fma(0x43, 3, 2, 1, 0, 4, false)); // fmadd.s
    p.push32(fma(0x47, 3, 2, 1, 0, 5, false)); // fmsub.s
    p.push32(fma(0x4b, 3, 2, 1, 0, 6, false)); // fnmsub.s
    p.push32(fma(0x4f, 3, 2, 1, 0, 7, false)); // fnmadd.s
    p.push32(fop(0x70, 0, 4, 0, T2)); // fmv.x.w
    p.push32(sd(T2, S1, 0));
    p.push32(fop(0x70, 0, 5, 0, T2));
    p.push32(sd(T2, S1, 8));
    p.push32(fop(0x70, 0, 6, 0, T2));
    p.push32(sd(T2, S1, 16));
    p.push32(fop(0x70, 0, 7, 0, T2));
    p.push32(sd(T2, S1, 24));
    // Conversions with overflow: 1e30 -> i32::MAX, NaN -> i32::MAX,
    // -1.0 unsigned -> 0 with NV (Stage 2: the old code saturated
    // to u32::MAX, sign-extended).
    p.push32(flw(1, S0, 12));
    p.push32(fop(0x60, 0, 1, 0, T2)); // fcvt.w.s
    p.push32(sd(T2, S1, 32));
    p.push32(flw(1, S0, 16));
    p.push32(fop(0x60, 0, 1, 0, T2));
    p.push32(sd(T2, S1, 40));
    p.push32(flw(1, S0, 20));
    p.push32(fop(0x60, 1, 1, 0, T2)); // fcvt.wu.s
    p.push32(sd(T2, S1, 48));
    // 3.5: RNE -> 4, RTZ -> 3.
    p.push32(flw(1, S0, 48));
    p.push32(fop(0x60, 0, 1, 0, T2));
    p.push32(sd(T2, S1, 56));
    p.push32(fop(0x60, 0, 1, 1, T2)); // rm=RTZ
    p.push32(sd(T2, S1, 64));
    // FCLASS: -0 -> 8, +inf -> 128, -inf -> 1, +subnormal -> 32,
    // sNaN -> 256, qNaN -> 512.
    p.push32(flw(1, S0, 32));
    p.push32(fop(0x70, 0, 1, 1, T2)); // fclass.s
    p.push32(sd(T2, S1, 72));
    p.push32(flw(1, S0, 36));
    p.push32(fop(0x70, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 80));
    p.push32(flw(1, S0, 40));
    p.push32(fop(0x70, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 88));
    p.push32(flw(1, S0, 44));
    p.push32(fop(0x70, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 96));
    p.push32(flw(1, S0, 28));
    p.push32(fop(0x70, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 104));
    p.push32(flw(1, S0, 16));
    p.push32(fop(0x70, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 112));
    // NaN-boxing round-trip: canonical NaN through fmv.w.x, fadd.s,
    // fmv.x.w must come back canonical.
    p.extend32(&li32(T0, 0x7fc0_0000));
    p.push32(fop(0x78, 0, T0, 0, 1)); // fmv.w.x f1, t0
    p.push32(fop(0x00, 1, 1, 0, 2)); // fadd.s f2, f1, f1
    p.push32(fop(0x70, 0, 2, 0, T2)); // fmv.x.w
    p.push32(sd(T2, S1, 120));
    // Final fcsr: NX from the FMA/conversions, NV from the overflow
    // conversions — frm 0, so fcsr = 0x11.
    p.push32(csrrs(T2, 0x003, 0)); // csrrs fcsr, x0
    p.push32(sd(T2, S1, 128));
    p.finish(0x100, 17 * 8, 0);

    let expected = u64s(&[
        0x403a_8fe3, // fmadd.s single rounding
        0x403a_8fe4, // fmsub.s
        // FMV.X.W sign-extends the 32-bit result to 64 bits.
        0xffff_ffff_c03a_8fe4,  // fnmsub.s
        0xffff_ffff_c03a_8fe3,  // fnmadd.s
        i32::MAX as i64 as u64, // fcvt.w.s 1e30
        i32::MAX as i64 as u64, // fcvt.w.s NaN
        // FCVT.WU of a negative value is 0 with NV (Stage 2:
        // the old code saturated to u32::MAX).
        0,           // fcvt.wu.s -1.0
        4,           // fcvt.w.s 3.5 RNE
        3,           // fcvt.w.s 3.5 RTZ
        8,           // fclass -0
        128,         // fclass +inf
        1,           // fclass -inf
        32,          // fclass +subnormal
        256,         // fclass sNaN
        512,         // fclass qNaN
        0x7fc0_0000, // NaN-boxing round-trip
        0x11,        // fcsr (NX|NV)
    ]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

/// D: the Round 4b single-rounding FMA.D case, conversion overflow /
/// NaN saturation, RNE vs RTZ on 3.5, FCLASS.D, FCVT.S.D / FCVT.D.S
/// round-trip, final fcsr.
/// Results are 15 `u64`s at data offset 0x100.
pub fn d_prog() -> CorpusProgram {
    // f64 constants in the data segment (offsets 0..72).
    let mut data = vec![0u8; 0x100];
    let put64 = |data: &mut Vec<u8>, off: usize, bits: u64| {
        data[off..off + 8].copy_from_slice(&bits.to_le_bytes());
    };
    put64(&mut data, 0, 1.6875f64.to_bits());
    put64(&mut data, 8, 0x3ff0_0000_0000_0008); // 1 + 2^-49
    put64(&mut data, 16, (-2.0f64.powi(-52)).to_bits());
    put64(&mut data, 24, 1e30f64.to_bits());
    put64(&mut data, 32, f64::NAN.to_bits());
    put64(&mut data, 40, (-1.0f64).to_bits());
    put64(&mut data, 48, 3.5f64.to_bits());
    put64(&mut data, 56, 0x7ff0_0000_0000_0001); // sNaN
    put64(&mut data, 64, (-0.0f64).to_bits());
    put64(&mut data, 72, f64::INFINITY.to_bits());

    let mut p = GuestProgram::new(data, 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    // FMA.D single-rounding case (Round 4b values).
    p.push32(fld(1, S0, 0));
    p.push32(fld(2, S0, 8));
    p.push32(fld(3, S0, 16));
    p.push32(fma(0x43, 3, 2, 1, 0, 4, true)); // fmadd.d
    p.push32(fma(0x47, 3, 2, 1, 0, 5, true)); // fmsub.d
    p.push32(fma(0x4b, 3, 2, 1, 0, 6, true)); // fnmsub.d
    p.push32(fma(0x4f, 3, 2, 1, 0, 7, true)); // fnmadd.d
    p.push32(fop(0x71, 0, 4, 0, T2)); // fmv.x.d
    p.push32(sd(T2, S1, 0));
    p.push32(fop(0x71, 0, 5, 0, T2));
    p.push32(sd(T2, S1, 8));
    p.push32(fop(0x71, 0, 6, 0, T2));
    p.push32(sd(T2, S1, 16));
    p.push32(fop(0x71, 0, 7, 0, T2));
    p.push32(sd(T2, S1, 24));
    // Conversions with overflow.
    p.push32(fld(1, S0, 24));
    p.push32(fop(0x61, 0, 1, 0, T2)); // fcvt.w.d 1e30
    p.push32(sd(T2, S1, 32));
    p.push32(fld(1, S0, 32));
    p.push32(fop(0x61, 0, 1, 0, T2)); // fcvt.w.d NaN
    p.push32(sd(T2, S1, 40));
    p.push32(fld(1, S0, 40));
    p.push32(fop(0x61, 1, 1, 0, T2)); // fcvt.wu.d -1.0
    p.push32(sd(T2, S1, 48));
    // 3.5: RNE -> 4, RTZ -> 3.
    p.push32(fld(1, S0, 48));
    p.push32(fop(0x61, 0, 1, 0, T2));
    p.push32(sd(T2, S1, 56));
    p.push32(fop(0x61, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 64));
    // FCLASS.D: -0 -> 8, +inf -> 128, sNaN -> 256.
    p.push32(fld(1, S0, 64));
    p.push32(fop(0x71, 0, 1, 1, T2)); // fclass.d
    p.push32(sd(T2, S1, 72));
    p.push32(fld(1, S0, 72));
    p.push32(fop(0x71, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 80));
    p.push32(fld(1, S0, 56));
    p.push32(fop(0x71, 0, 1, 1, T2));
    p.push32(sd(T2, S1, 88));
    // FCVT.S.D / FCVT.D.S round-trip on 1.6875.
    p.push32(fld(1, S0, 0));
    p.push32(fop(0x20, 1, 1, 0, 2)); // fcvt.s.d f2, f1
    p.push32(fop(0x70, 0, 2, 0, T2)); // fmv.x.w
    p.push32(sd(T2, S1, 96));
    p.push32(fop(0x21, 0, 2, 0, 3)); // fcvt.d.s f3, f2
    p.push32(fop(0x71, 0, 3, 0, T2)); // fmv.x.d
    p.push32(sd(T2, S1, 104));
    // Final fcsr: NX|NV = 0x11.
    p.push32(csrrs(T2, 0x003, 0));
    p.push32(sd(T2, S1, 112));
    p.finish(0x100, 15 * 8, 0);

    let expected = u64s(&[
        0x3ffb_0000_0000_000c,  // fmadd.d single rounding
        0x3ffb_0000_0000_000e,  // fmsub.d
        0xbffb_0000_0000_000e,  // fnmsub.d
        0xbffb_0000_0000_000c,  // fnmadd.d
        i32::MAX as i64 as u64, // fcvt.w.d 1e30
        i32::MAX as i64 as u64, // fcvt.w.d NaN
        // FCVT.WU of a negative value is 0 with NV (Stage 2:
        // the old code saturated to u32::MAX).
        0,                   // fcvt.wu.d -1.0
        4,                   // fcvt.w.d 3.5 RNE
        3,                   // fcvt.w.d 3.5 RTZ
        8,                   // fclass.d -0
        128,                 // fclass.d +inf
        256,                 // fclass.d sNaN
        0x3fd8_0000,         // fcvt.s.d 1.6875
        1.6875f64.to_bits(), // fcvt.d.s back
        0x11,                // fcsr (NX|NV)
    ]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

// --- (e) CSR rules ---

/// CSR: `csrrw mstatus` from U-mode traps (privilege). The program
/// prints "U" first, so the marker survives in the captured stdout.
pub fn csr_illegal_prog() -> CorpusProgram {
    let mut data = vec![0u8; 0x100];
    data[0] = b'U';
    let mut p = GuestProgram::new(data, 0x100);
    p.emit_write(0, 1);
    p.push32(addi(T1, 0, 0));
    p.push32(csrrw(A0, 0x300, T1)); // mstatus needs M-mode
    p.emit_exit(0); // unreachable: the csrrw traps
    CorpusProgram::trap(p.to_elf(), b"U".to_vec(), TrapKind::IllegalInstruction)
}

/// CSR: `csrrs cycle` with a nonzero source traps — that is a write
/// to a read-only CSR. (Round 5 fix: only CSRRW was checked before.)
pub fn csr_readonly_prog() -> CorpusProgram {
    let mut data = vec![0u8; 0x100];
    data[0] = b'R';
    let mut p = GuestProgram::new(data, 0x100);
    p.emit_write(0, 1);
    p.push32(addi(T1, 0, 1));
    p.push32(csrrs(A0, 0xc00, T1)); // cycle, rs1 != x0 -> write -> fault
    p.emit_exit(0); // unreachable
    CorpusProgram::trap(p.to_elf(), b"R".to_vec(), TrapKind::IllegalInstruction)
}

/// CSR: `satp` WARL rejects Sv57 (write ignored, old value reads
/// back) and accepts Sv39; `fcsr` writes read back. Runs in S-mode:
/// the corpus test sets the CPU privilege to Supervisor before
/// running, since U-mode cannot touch `satp` at all.
/// Results are 3 `u64`s at data offset 0x100.
pub fn csr_satp_prog() -> CorpusProgram {
    let mut p = GuestProgram::new(vec![0u8; 0x100], 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    // Sv57 (mode 10): write ignored, reads back 0 (Bare).
    p.extend32(&li64(T0, T6, 10u64 << 60));
    p.push32(csrrw(0, 0x180, T0));
    p.push32(csrrs(T2, 0x180, 0));
    p.push32(sd(T2, S1, 0));
    // Sv39 (mode 8): accepted, reads back 8<<60.
    p.extend32(&li64(T0, T6, 8u64 << 60));
    p.push32(csrrw(0, 0x180, T0));
    p.push32(csrrs(T2, 0x180, 0));
    p.push32(sd(T2, S1, 8));
    // fcsr: write frm=5, fflags=0x13, read it back.
    p.push32(addi(T0, 0, 0b101_10011));
    p.push32(csrrw(0, 0x003, T0));
    p.push32(csrrs(T2, 0x003, 0));
    p.push32(sd(T2, S1, 16));
    // Reading a counter with a zero source is a plain read: must not
    // trap (the value is timing-dependent, so it is not stored).
    p.push32(csrrs(T2, 0xc00, 0));
    // No exit_group here: in S-mode an ECALL is EcallS, which the
    // user-mode runner treats as a trap, not a syscall. The program
    // ends with EBREAK instead; the test reads the results out of
    // guest memory at DATA_BASE + 0x100.
    p.push32(ebreak());

    let expected = u64s(&[0, 8u64 << 60, 0b101_10011]);
    CorpusProgram::ok(p.to_elf(), expected, 0)
}

// --- (f) decoder edge cases ---

/// Decoder: the all-zero word is an illegal instruction.
pub fn dec_illegal_prog() -> CorpusProgram {
    let mut data = vec![0u8; 0x100];
    data[0] = b'I';
    let mut p = GuestProgram::new(data, 0x100);
    p.emit_write(0, 1);
    p.push32(0x0000_0000);
    p.emit_exit(0); // unreachable
    CorpusProgram::trap(p.to_elf(), b"I".to_vec(), TrapKind::IllegalInstruction)
}

/// Decoder: `c.lwsp` with rd=x0 is a reserved compressed encoding.
pub fn dec_reserved_c_prog() -> CorpusProgram {
    let mut data = vec![0u8; 0x100];
    data[0] = b'C';
    let mut p = GuestProgram::new(data, 0x100);
    p.emit_write(0, 1);
    p.push16(0x4002); // c.lwsp x0, 0(sp): rd == 0 is reserved
    p.emit_exit(0); // unreachable
    CorpusProgram::trap(p.to_elf(), b"C".to_vec(), TrapKind::IllegalInstruction)
}

/// Decoder: JALR clears bit 0 of its target, so jumping to an odd
/// address lands on the even address below it instead of faulting.
/// (With C enabled, guest control flow cannot produce an odd pc at
/// all — JALR is the only indirect jump and it clears the bit — so a
/// genuinely misaligned fetch is reachable only via a trap return,
/// which is Round 6, or by setting pc directly, which the `rv-core`
/// `misaligned_pc_traps` unit test does.) The target block stores
/// 0x5A; if the jump had trapped or gone elsewhere, nothing would
/// be stored.
pub fn dec_jalr_clears_bit0_prog() -> CorpusProgram {
    let mut p = GuestProgram::new(vec![0u8; 0x100], 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    // t0 = target block address + 1 (odd); jalr clears bit 0.
    let auipc_pos = p.pos();
    p.push32(auipc(T0, 0));
    let addi_pos = p.pos();
    p.push32(addi(T0, T0, 0));
    p.push32(jalr(0, T0, 0));
    // Fall-through (not taken): skip the target block.
    let jend_pos = p.pos();
    p.push16(c_j(0));
    let target = p.pos();
    p.extend32(&li32(T2, 0x5a));
    p.push32(sd(T2, S1, 0));
    let end = p.pos();
    p.patch32(addi_pos, addi(T0, T0, (target + 1 - auipc_pos) as i32));
    p.patch16(jend_pos, c_j((end - jend_pos) as i32));
    p.finish(0x100, 8, 0);

    CorpusProgram::ok(p.to_elf(), u64s(&[0x5a]), 0)
}

/// Decoder: x0 is hardwired to 0 under every write path — `lui`,
/// `addi`, `add`, `lw`, AMO (rd=x0), `csrrw` (rd=x0), `jal`/`jalr`
/// (rd=x0, link discarded). Two probes store x0's value; both must
/// be 0. Data offset 0 holds a nonzero word so the `lw x0` really
/// has something to (not) write.
pub fn dec_x0_prog() -> CorpusProgram {
    let mut data = vec![0u8; 0x100];
    data[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let mut p = GuestProgram::new(data, 0x100);
    p.set_data_ptr();
    p.set_result_ptr();
    p.push32(lui(0, 0xfffff));
    p.push32(addi(0, 0, 5));
    p.push32(add(0, 0, 0));
    p.push32(lw(0, S0, 0));
    p.push32(addi(T1, 0, 7));
    // AMO with rd=x0: the cell at 0x40(s0) is updated, x0 stays 0.
    p.push32(addi(T0, S0, 0x40));
    p.push32(amoadd_d(0, T1, T0, 0));
    p.push32(csrrw(0, 0x003, T1)); // fcsr write, rd=x0
    p.push32(jal(0, 8)); // skip the next two instructions
    p.push32(addi(T2, 0, 99)); // skipped
    p.push32(addi(T2, 0, 55)); // skipped
    p.push32(add(T2, 0, 0)); // t2 = x0 = 0
    p.push32(sd(T2, S1, 0));
    // jalr with rd=x0: link discarded, jump to the target.
    let auipc_pos = p.pos();
    p.push32(auipc(T0, 0));
    let addi_pos = p.pos();
    p.push32(addi(T0, T0, 0));
    p.push32(jalr(0, T0, 0));
    let jend_pos = p.pos();
    p.push16(c_j(0)); // skip the target block on fall-through
    let target = p.pos();
    p.push32(add(T2, 0, 0));
    p.push32(sd(T2, S1, 8));
    let end = p.pos();
    p.patch32(addi_pos, addi(T0, T0, (target - auipc_pos) as i32));
    p.patch16(jend_pos, c_j((end - jend_pos) as i32));
    p.finish(0x100, 2 * 8, 0);

    CorpusProgram::ok(p.to_elf(), u64s(&[0, 0]), 0)
}
