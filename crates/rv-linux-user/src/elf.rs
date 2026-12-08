//! Minimal ELF64 little-endian loader for RISC-V.
//!
//! Adapted from the proven core's `elf.rs`
//! (`riscv-emulator-android/crates/rv64emu/src/elf.rs`): same
//! hand-written parsing over the byte slice, no external crates.
//! Differences from the proven core:
//!
//! * Segments carry their file offset, so the loader can copy bytes
//!   without re-parsing the program headers.
//! * `PT_INTERP` is rejected (`ElfError::DynamicUnsupported`) —
//!   dynamic binaries are not supported in this round; faking it
//!   would only produce a confusing failure later.
//! * `load()` writes segments into an [`rv_core::MemoryBus`] with
//!   page-granular permissions, zero-fills `.bss`
//!   (`p_memsz > p_filesz`), and computes the program-header address
//!   for auxv (`AT_PHDR`) plus the initial program break.

use rv_core::mmu::{FlatMemory, Perms};

/// ELF machine for RISC-V.
pub const EM_RISCV: u16 = 243;
pub const PT_LOAD: u32 = 1;
pub const PT_INTERP: u32 = 3;

/// Program-header flags (PF_X / PF_W / PF_R).
pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

/// One `PT_LOAD` segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// File offset of the segment's bytes.
    pub file_offset: u64,
    pub vaddr: u64,
    pub file_size: u64,
    pub mem_size: u64,
    pub flags: u32,
}

impl Segment {
    /// Page permissions derived from the segment's `p_flags`.
    pub fn perms(&self) -> Perms {
        Perms::new(
            self.flags & PF_R != 0,
            self.flags & PF_W != 0,
            self.flags & PF_X != 0,
        )
    }
}

/// Result of a successful load.
#[derive(Debug, Clone)]
pub struct LoadInfo {
    pub entry: u64,
    pub segments: Vec<Segment>,
    /// Address of the program-header table in guest memory, for
    /// auxv `AT_PHDR`. `None` when no loaded segment contains the
    /// header table (unusual; auxv then omits `AT_PHDR`).
    pub phdr_addr: Option<u64>,
    pub phentsize: u64,
    pub phnum: u64,
    /// Initial program break: page-aligned end of the highest
    /// `PT_LOAD` segment.
    pub brk: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElfError {
    TooShort,
    BadMagic,
    Not64Bit,
    NotLittleEndian,
    NotExecutableOrShared,
    BadMachine(u16),
    BadProgramHeader,
    SegmentOutOfBounds,
    SegmentOutOfRam,
    /// The binary needs a dynamic interpreter (`PT_INTERP`); dynamic
    /// binaries are unsupported — only static executables / static PIE.
    DynamicUnsupported,
}

impl std::fmt::Display for ElfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ElfError::TooShort => write!(f, "file too short to be an ELF"),
            ElfError::BadMagic => write!(f, "not an ELF file (bad magic)"),
            ElfError::Not64Bit => write!(f, "not a 64-bit ELF"),
            ElfError::NotLittleEndian => write!(f, "not a little-endian ELF"),
            ElfError::NotExecutableOrShared => {
                write!(f, "not an ET_EXEC or ET_DYN ELF")
            }
            ElfError::BadMachine(m) => write!(f, "not a RISC-V ELF (e_machine = {m})"),
            ElfError::BadProgramHeader => {
                write!(f, "program header table is truncated")
            }
            ElfError::SegmentOutOfBounds => {
                write!(f, "segment data runs past end of file")
            }
            ElfError::SegmentOutOfRam => write!(f, "segment does not fit in RAM"),
            ElfError::DynamicUnsupported => write!(
                f,
                "dynamic binary (PT_INTERP) unsupported — only static binaries"
            ),
        }
    }
}

impl std::error::Error for ElfError {}

fn u16le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn u32le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn u64le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Parse the ELF header and program headers without loading anything.
pub fn parse(data: &[u8]) -> Result<(u64, Vec<Segment>, u64, u64, u64), ElfError> {
    if data.len() < 64 {
        return Err(ElfError::TooShort);
    }
    if &data[0..4] != b"\x7fELF" {
        return Err(ElfError::BadMagic);
    }
    if data[4] != 2 {
        return Err(ElfError::Not64Bit);
    }
    if data[5] != 1 {
        return Err(ElfError::NotLittleEndian);
    }
    let e_type = u16le(data, 16);
    if e_type != 2 && e_type != 3 {
        return Err(ElfError::NotExecutableOrShared);
    }
    let e_machine = u16le(data, 18);
    if e_machine != EM_RISCV {
        return Err(ElfError::BadMachine(e_machine));
    }
    let entry = u64le(data, 24);
    let phoff = u64le(data, 32);
    let phentsize = u16le(data, 54) as u64;
    let phnum = u16le(data, 56) as u64;
    if phentsize < 56 {
        return Err(ElfError::BadProgramHeader);
    }
    let phoff_usize = phoff as usize;
    let ph_table_len = (phnum as usize).checked_mul(phentsize as usize);
    match ph_table_len {
        None => return Err(ElfError::BadProgramHeader),
        Some(len) => {
            if phoff_usize.checked_add(len).is_none() || phoff_usize + len > data.len() {
                return Err(ElfError::BadProgramHeader);
            }
        }
    }
    let mut segments = Vec::new();
    for i in 0..phnum as usize {
        let off = phoff_usize + i * phentsize as usize;
        let p_type = u32le(data, off);
        if p_type == PT_INTERP {
            return Err(ElfError::DynamicUnsupported);
        }
        if p_type != PT_LOAD {
            continue;
        }
        let flags = u32le(data, off + 4);
        let offset = u64le(data, off + 8);
        let vaddr = u64le(data, off + 16);
        let filesz = u64le(data, off + 32);
        let memsz = u64le(data, off + 40);
        if offset.checked_add(filesz).is_none() || offset as usize + filesz as usize > data.len() {
            return Err(ElfError::SegmentOutOfBounds);
        }
        segments.push(Segment {
            file_offset: offset,
            vaddr,
            file_size: filesz,
            mem_size: memsz,
            flags,
        });
    }
    Ok((entry, segments, phoff, phentsize, phnum))
}

/// Load `data` (a parsed ELF) into `mem`.
///
/// Every page outside the loaded segments is left unmapped
/// (`Perms::NONE`), so stray accesses fault instead of silently
/// touching zeroed memory; the caller maps the stack and lets
/// `brk`/`mmap` map pages as they grow. Returns [`LoadInfo`] with
/// the entry point, segment list, `AT_PHDR` address, and initial brk.
pub fn load(mem: &mut FlatMemory, data: &[u8]) -> Result<LoadInfo, ElfError> {
    let (entry, segments, phoff, phentsize, phnum) = parse(data)?;

    // Unmap the whole region first: only loaded segments are
    // accessible until brk/mmap/stack map more.
    let base = mem.base();
    let size = mem.size() as u64;
    mem.unmap(base, size);

    let mut brk = 0u64;
    for seg in &segments {
        let file_start = seg.file_offset as usize;
        let file_end = file_start + seg.file_size as usize;
        if !mem.write_bytes(seg.vaddr, &data[file_start..file_end]) {
            return Err(ElfError::SegmentOutOfRam);
        }
        // Zero-fill .bss (p_memsz > p_filesz). The backing store
        // starts zeroed, but be explicit — the memory may be reused.
        if seg.mem_size > seg.file_size {
            let bss_start = seg.vaddr + seg.file_size;
            let bss_len = (seg.mem_size - seg.file_size) as usize;
            let zeros = vec![0u8; bss_len];
            if !mem.write_bytes(bss_start, &zeros) {
                return Err(ElfError::SegmentOutOfRam);
            }
        }
        if !mem.map(seg.vaddr, seg.mem_size.max(1), seg.perms()) {
            return Err(ElfError::SegmentOutOfRam);
        }
        let end = seg.vaddr.saturating_add(seg.mem_size);
        brk = brk.max(end);
    }
    // Page-align the break upward.
    brk = brk.div_ceil(4096) * 4096;

    // AT_PHDR: the segment whose file range contains e_phoff.
    let mut phdr_addr = None;
    for seg in &segments {
        let seg_file_end = seg.file_offset + seg.file_size;
        if phoff >= seg.file_offset && phoff < seg_file_end {
            phdr_addr = Some(seg.vaddr + (phoff - seg.file_offset));
            break;
        }
    }

    Ok(LoadInfo {
        entry,
        segments,
        phdr_addr,
        phentsize,
        phnum,
        brk,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testelf::{self, SegmentSpec};
    use rv_core::MemoryBus;

    /// A two-segment ELF: RX code at 0x10000 (4 bytes of code + 8
    /// bytes of data in-file), RW data at 0x20000 with a 0x100-byte
    /// .bss tail.
    fn two_segment_elf() -> Vec<u8> {
        testelf::build_elf(
            0x10000 + testelf::header_size(2),
            &[
                SegmentSpec {
                    vaddr: 0x10000,
                    flags: PF_R | PF_X,
                    data: vec![
                        0x13, 0x01, 0x00, 0x00, 0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44,
                    ],
                    memsz: 12,
                },
                SegmentSpec {
                    vaddr: 0x20000,
                    flags: PF_R | PF_W,
                    data: vec![0xde, 0xad, 0xbe, 0xef],
                    memsz: 0x104,
                },
            ],
        )
    }

    #[test]
    fn loads_segments_with_right_perms_and_zeroed_bss() {
        let elf = two_segment_elf();
        let mut mem = FlatMemory::new(0, 0x1000_0000);
        let info = load(&mut mem, &elf).expect("load");
        assert_eq!(info.entry, 0x10000 + testelf::header_size(2));
        assert_eq!(info.segments.len(), 2);
        assert_eq!(info.brk, 0x21000); // 0x20000 + 0x104, page-aligned
        assert!(info.phdr_addr.is_some());

        // Code bytes landed at vaddr + header size (the first
        // segment starts with the ELF + program headers), and the
        // segment is RX (store faults).
        let code_addr = 0x10000 + testelf::header_size(2);
        let mut buf = [0u8; 12];
        assert!(mem.read_bytes(code_addr, &mut buf));
        assert_eq!(
            buf,
            [0x13, 0x01, 0x00, 0x00, 0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44]
        );
        assert!(mem.write_u32(code_addr, 0).is_err());

        // Data segment is RW with .bss zero-filled past p_filesz.
        let mut buf = [0u8; 0x104];
        assert!(mem.read_bytes(0x20000, &mut buf));
        assert_eq!(&buf[0..4], &[0xde, 0xad, 0xbe, 0xef]);
        assert!(buf[4..].iter().all(|&b| b == 0));
        assert!(mem.write_u32(0x20100, 0x1234_5678).is_ok());
        assert_eq!(mem.read_u32(0x20100), Ok(0x1234_5678));

        // Unmapped memory faults.
        assert!(mem.read_u8(0x30000).is_err());
    }

    #[test]
    fn phdr_points_at_program_headers() {
        let elf = two_segment_elf();
        let mut mem = FlatMemory::new(0, 0x1000_0000);
        let info = load(&mut mem, &elf).expect("load");
        // e_phoff is 64; the first segment starts at file offset 0,
        // so AT_PHDR = 0x10000 + 64.
        assert_eq!(info.phdr_addr, Some(0x10040));
        assert_eq!(info.phentsize, 56);
        assert_eq!(info.phnum, 2);
        // The phdr bytes in guest memory are the real program headers.
        let mut buf = [0u8; 4];
        assert!(mem.read_bytes(info.phdr_addr.unwrap(), &mut buf));
        assert_eq!(u32::from_le_bytes(buf), PT_LOAD);
    }

    #[test]
    fn rejects_bad_magic_wrong_machine_truncated() {
        let good = testelf::hello_elf(0, 1);
        // Bad magic.
        let mut bad = good.clone();
        bad[0] = 0;
        assert_eq!(parse(&bad), Err(ElfError::BadMagic));
        // Wrong machine (x86-64 = 62).
        let mut bad = good.clone();
        bad[18] = 62;
        bad[19] = 0;
        assert_eq!(parse(&bad), Err(ElfError::BadMachine(62)));
        // Not 64-bit.
        let mut bad = good.clone();
        bad[4] = 1;
        assert_eq!(parse(&bad), Err(ElfError::Not64Bit));
        // Not little-endian.
        let mut bad = good.clone();
        bad[5] = 2;
        assert_eq!(parse(&bad), Err(ElfError::NotLittleEndian));
        // Truncated file.
        assert_eq!(parse(&good[..32]), Err(ElfError::TooShort));
        // Truncated program headers.
        let mut bad = good.clone();
        bad.truncate(64 + 10);
        assert_eq!(parse(&bad), Err(ElfError::BadProgramHeader));
        // Not ET_EXEC/ET_DYN.
        let mut bad = good.clone();
        bad[16] = 1; // ET_REL
        bad[17] = 0;
        assert_eq!(parse(&bad), Err(ElfError::NotExecutableOrShared));
    }

    #[test]
    fn rejects_dynamic_binaries() {
        let mut elf = testelf::hello_elf(0, 1);
        // Rewrite the single program header as PT_INTERP.
        let phoff = 64usize;
        elf[phoff..phoff + 4].copy_from_slice(&PT_INTERP.to_le_bytes());
        assert!(matches!(parse(&elf), Err(ElfError::DynamicUnsupported)));
        let mut mem = FlatMemory::new(0, 0x1000_0000);
        assert!(matches!(
            load(&mut mem, &elf),
            Err(ElfError::DynamicUnsupported)
        ));
    }

    #[test]
    fn segment_out_of_ram_is_an_error() {
        // A segment whose vaddr lies outside the FlatMemory region.
        let elf = testelf::build_elf(
            0x10000,
            &[SegmentSpec {
                vaddr: 0x2000_0000,
                flags: PF_R | PF_X,
                data: vec![0x13, 0x00, 0x00, 0x00],
                memsz: 4,
            }],
        );
        let mut mem = FlatMemory::new(0, 0x1000_0000);
        assert!(matches!(
            load(&mut mem, &elf),
            Err(ElfError::SegmentOutOfRam)
        ));
    }
}
