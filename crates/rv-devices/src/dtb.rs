//! Minimal Flattened Device Tree (FDT) builder for booting a RISC-V
//! Linux kernel on this emulator's machine model.
//!
//! Produces a version-17 FDT with: root, `chosen` (bootargs +
//! linux,initrd-start/end), `memory@80000000`, `cpus` (one hart,
//! `rv64imafdcvh` plus `riscv,isa-extensions`, sv39 by default with
//! Sv48 opt-in), and `soc` with uart@10000000, virtio@10001000
//! (blk), virtio@10002000 (gpu), virtio@10003000 (input),
//! virtio@10004000 (net, device 1, gateway backend by default),
//! virtio@10005000 (rng, device 4), virtio@10006000 (snd,
//! device 25, sink backend by default), virtio@10007000
//! (console, device 3, single port), clint@2000000,
//! plic@c000000 (96 sources), and pci@30000000 (ECAM host
//! bridge, virtio-pci net dev 1 / PLIC IRQ 32 and virtio-pci
//! blk dev 2 / PLIC IRQ 33, INTx only — no `msi-parent`, see
//! the `pci` module). No external crates; the blob is built
//! byte by byte.
//!
//! `riscv,isa-extensions` lists exactly what the CPU implements
//! (Tier 1 / RVA22 work, plus the RVA23 small items, plus the
//! Stage 6 RVA22 gaps): Zba/Zbb/Zbs, Zicbom/Zicbop/Zicboz
//! (64-byte blocks, see the `riscv,cb*-block-size` properties),
//! Zicond, Zfhmin, Zfa, Zcb, Zimop, Zcmop, Zawrs, Zacas
//! (AMOCAS.W/D/Q), Zabha (byte/halfword AMOs and AMOCAS.B/H),
//! Sstc, Sv48 (opt-in; `mmu-type` stays `riscv,sv39`, the
//! default), Svade (a clear A bit faults on any access, a clear
//! D bit on a store — the old Svadu writeback is gone), Svinval,
//! Svnapot (64 KiB level-0 pages only), Svpbmt (PBMT bits
//! accepted; all modes behave as plain memory — the machine has
//! no caches and never speculates, so there is no observable
//! difference), Supm/Ssnpm (pointer masking via `senvcfg`.PMM),
//! Sscounterenw (scounteren writable in S-mode), Zihpm (HPM
//! counters 3-31 as non-counting storage; see `csr.rs`),
//! Ssccptr (flat coherent RAM: page-table reads are ordinary
//! RAM reads), Sstvecd (stvec direct mode), V (RVV 1.0, VLEN
//! 128, ELEN 64 — `zvl128b`), H (hypervisor extension v1.0:
//! HS/VS/VU modes, two-stage translation, HLV/HSV, HFENCE) —
//! plus Zicsr/Zifencei/Zicntr, which the emulator has always
//! implemented. Nothing unimplemented is advertised: no Sv57,
//! no Zkt (a hardware timing property, not claimed), no
//! Sstvala in the DTB yet (its tval wording is not fully met
//! for CSR-caused illegal instructions — see ROUNDLOG.md
//! Stage 6). See `crates/rv-core/src/versions.rs` for the
//! matching version statements.
//!
//! The DTB's `riscv,isa` / `riscv,isa-extensions` is the
//! guest-visible ISA statement. There is no standard DTB
//! property for the privileged spec version, so the DTB does
//! not state one: the privileged version (1.12 core, with
//! selected 1.13 features — not full 1.13) and the SBI
//! subset are stated in `rv64-emu --version` (single source
//! of truth: `crates/rv-core/src/versions.rs`) and in the
//! README's "Spec versions" section instead. Keep this list
//! in step with both of those when an extension lands.
//!
//! PMP (Stage 8) is the same story: there is no standard
//! DTB property for PMP, so the DTB advertises no PMP
//! property at all — firmware discovers the 16 entries by
//! probing `pmpcfg0`/`pmpcfg2` and `pmpaddr0-15`, exactly as
//! OpenSBI does. Do not invent a non-standard property here.

#[derive(Default)]
pub struct DtbBuilder {
    struct_block: Vec<u8>,
    strings: Vec<u8>,
    string_offsets: Vec<(String, u32)>,
}

fn align4(v: &mut Vec<u8>) {
    while !v.len().is_multiple_of(4) {
        v.push(0);
    }
}

impl DtbBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    fn string_off(&mut self, name: &str) -> u32 {
        if let Some((_, off)) = self.string_offsets.iter().find(|(n, _)| n == name) {
            return *off;
        }
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(name.as_bytes());
        self.strings.push(0);
        self.string_offsets.push((name.to_string(), off));
        off
    }

    pub fn begin_node(&mut self, name: &str) {
        self.struct_block.extend_from_slice(&1u32.to_be_bytes()); // FDT_BEGIN_NODE
        self.struct_block.extend_from_slice(name.as_bytes());
        self.struct_block.push(0);
        align4(&mut self.struct_block);
    }

    pub fn end_node(&mut self) {
        self.struct_block.extend_from_slice(&2u32.to_be_bytes()); // FDT_END_NODE
    }

    pub fn prop_str(&mut self, name: &str, value: &str) {
        let off = self.string_off(name);
        let mut data = value.as_bytes().to_vec();
        data.push(0);
        self.prop(name, &data, off);
    }

    pub fn prop_str_list(&mut self, name: &str, values: &[&str]) {
        let off = self.string_off(name);
        let mut data = Vec::new();
        for v in values {
            data.extend_from_slice(v.as_bytes());
            data.push(0);
        }
        self.prop(name, &data, off);
    }

    pub fn prop_u32(&mut self, name: &str, values: &[u32]) {
        self.prop_cells(name, values.iter().map(|v| v.to_be_bytes()));
    }

    pub fn prop_u64(&mut self, name: &str, values: &[u64]) {
        self.prop_cells(name, values.iter().map(|v| v.to_be_bytes()));
    }

    /// One big-endian cell-list property, whatever the cell width.
    fn prop_cells<const N: usize>(&mut self, name: &str, cells: impl Iterator<Item = [u8; N]>) {
        let off = self.string_off(name);
        let mut data = Vec::new();
        for cell in cells {
            data.extend_from_slice(&cell);
        }
        self.prop(name, &data, off);
    }

    pub fn prop_empty(&mut self, name: &str) {
        let off = self.string_off(name);
        self.prop(name, &[], off);
    }

    fn prop(&mut self, _name: &str, data: &[u8], name_off: u32) {
        self.struct_block.extend_from_slice(&3u32.to_be_bytes()); // FDT_PROP
        self.struct_block
            .extend_from_slice(&(data.len() as u32).to_be_bytes());
        self.struct_block.extend_from_slice(&name_off.to_be_bytes());
        self.struct_block.extend_from_slice(data);
        align4(&mut self.struct_block);
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.struct_block.extend_from_slice(&9u32.to_be_bytes()); // FDT_END
                                                                  // Layout: header (40) | mem-reservation block (16, just the
                                                                  // (0,0) terminator) | struct block | strings block. The old code
                                                                  // omitted the reservation block but still claimed struct_off=40,
                                                                  // so every header field after totalsize was shifted by 8 bytes
                                                                  // and a strict parser could not find mmu-type (the kernel then
                                                                  // defaulted to Sv57 and the satp write was rejected).
        let header_size = 40usize;
        let rsvmap_off = header_size;
        let rsvmap_len = 16usize;
        let struct_off = rsvmap_off + rsvmap_len;
        let strings_off = struct_off + self.struct_block.len();
        let total = strings_off + self.strings.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&0xd00dfeed_u32.to_be_bytes()); // magic
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(&(struct_off as u32).to_be_bytes());
        out.extend_from_slice(&(strings_off as u32).to_be_bytes());
        out.extend_from_slice(&(rsvmap_off as u32).to_be_bytes());
        out.extend_from_slice(&17u32.to_be_bytes()); // version
        out.extend_from_slice(&16u32.to_be_bytes()); // last compatible version
        out.extend_from_slice(&0u32.to_be_bytes()); // boot cpuid
        out.extend_from_slice(&(self.strings.len() as u32).to_be_bytes());
        out.extend_from_slice(&(self.struct_block.len() as u32).to_be_bytes());
        out.extend_from_slice(&0u64.to_be_bytes()); // rsvmap address (terminator)
        out.extend_from_slice(&0u64.to_be_bytes()); // rsvmap size (terminator)
        out.extend_from_slice(&self.struct_block);
        out.extend_from_slice(&self.strings);
        out
    }
}

/// Build a DTB for a Linux kernel boot.
///
/// * `ram_size` — RAM size in bytes (memory node).
/// * `bootargs` — kernel command line.
/// * `initrd` — (start, end) physical addresses of the initrd, if any.
pub fn build_dtb(ram_size: u64, bootargs: &str, initrd: Option<(u64, u64)>) -> Vec<u8> {
    build_dtb_multi(ram_size, bootargs, initrd, 1)
}

/// Which ISA the DTB advertises to the guest. The implementation
/// does not change — only what the kernel is told, so it picks
/// different code paths (alternatives patching, vector memcpy,
/// cbo.zero page clearing). This exists to discriminate the
/// Linux early-boot panic: risky advertises far more than QEMU
/// virt (V, B, H, Zicbo*, Sstc, Svpbmt, Supm, ...), and each
/// profile removes a layer of that delta.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum IsaProfile {
    /// Everything risky implements (the default).
    #[default]
    Full,
    /// Hide V and B (zba/zbb/zbs): kernel uses scalar
    /// memcpy/memset/string code.
    NoVb,
    /// Approximate QEMU virt's default CPU: no V/B/H, no
    /// Zicbo*/Zicond/Zacas/Zabha/Zawrs/Zfa/Zcb/Zimop/Zcmop,
    /// no Sstc/Svpbmt/Supm/Ssnpm/Svinval/Svnapot/Svade,
    /// no Smepmp. Keeps zicsr/zifencei/zicntr/zihpm/ssccptr/
    /// sstvecd/sscounterenw/sv48.
    QemuVirt,
}

impl IsaProfile {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "full" => Some(Self::Full),
            "no-vb" => Some(Self::NoVb),
            "qemu-virt" => Some(Self::QemuVirt),
            _ => None,
        }
    }

    fn isa_string(self) -> &'static str {
        match self {
            Self::Full => "rv64imafdcvh",
            Self::NoVb => "rv64imafdch",
            Self::QemuVirt => "rv64imafdc",
        }
    }

    fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::Full => &FULL_EXTENSIONS,
            Self::NoVb => &NO_VB_EXTENSIONS,
            Self::QemuVirt => &QEMU_VIRT_EXTENSIONS,
        }
    }

    fn cbo_block_sizes(self) -> bool {
        matches!(self, Self::Full | Self::NoVb)
    }
}

const FULL_EXTENSIONS: [&str; 40] = [
    "i",
    "m",
    "a",
    "f",
    "d",
    "c",
    "h",
    "v",
    "zvl128b",
    "zba",
    "zbb",
    "zbs",
    "zicbom",
    "zicbop",
    "zicboz",
    "zicond",
    "zicsr",
    "zifencei",
    "zicntr",
    "zfhmin",
    "zfa",
    "zcb",
    "zimop",
    "zcmop",
    "zawrs",
    "zacas",
    "zabha",
    "sstc",
    "ssccptr",
    "sstvecd",
    "sscounterenw",
    "zihpm",
    "sv48",
    "svade",
    "svinval",
    "svnapot",
    "svpbmt",
    "supm",
    "ssnpm",
    "smepmp",
];

const NO_VB_EXTENSIONS: [&str; 35] = [
    "i",
    "m",
    "a",
    "f",
    "d",
    "c",
    "h",
    "zicbom",
    "zicbop",
    "zicboz",
    "zicond",
    "zicsr",
    "zifencei",
    "zicntr",
    "zfhmin",
    "zfa",
    "zcb",
    "zimop",
    "zcmop",
    "zawrs",
    "zacas",
    "zabha",
    "sstc",
    "ssccptr",
    "sstvecd",
    "sscounterenw",
    "zihpm",
    "sv48",
    "svade",
    "svinval",
    "svnapot",
    "svpbmt",
    "supm",
    "ssnpm",
    "smepmp",
];

const QEMU_VIRT_EXTENSIONS: [&str; 15] = [
    "i",
    "m",
    "a",
    "f",
    "d",
    "c",
    "zicsr",
    "zifencei",
    "zicntr",
    "ssccptr",
    "sstvecd",
    "sscounterenw",
    "zihpm",
    "sv48",
    "zfhmin",
];

/// Build a DTB for `harts` harts: the `cpus` node lists one
/// `cpu@i` per hart (each with its own interrupt-controller child,
/// phandle `1 + i`), and the CLINT/PLIC `interrupts-extended`
/// properties name every hart's controller, as a real `virt` DTB
/// does. The rest of the tree (memory, uart, virtio slots, soc)
/// is identical to [`build_dtb`].
pub fn build_dtb_multi(
    ram_size: u64,
    bootargs: &str,
    initrd: Option<(u64, u64)>,
    harts: usize,
) -> Vec<u8> {
    build_dtb_profile(ram_size, bootargs, initrd, harts, IsaProfile::Full)
}

pub fn build_dtb_profile(
    ram_size: u64,
    bootargs: &str,
    initrd: Option<(u64, u64)>,
    harts: usize,
    profile: IsaProfile,
) -> Vec<u8> {
    let harts = harts.max(1);
    let mut b = DtbBuilder::new();
    b.begin_node("");
    b.prop_u32("#address-cells", &[2]);
    b.prop_u32("#size-cells", &[2]);
    b.prop_str("compatible", "rv64emu,virt");
    b.prop_str("model", "rv64emu-virt");
    // chosen
    b.begin_node("chosen");
    b.prop_str("bootargs", bootargs);
    if let Some((start, end)) = initrd {
        b.prop_u64("linux,initrd-start", &[start]);
        b.prop_u64("linux,initrd-end", &[end]);
    }
    b.end_node();
    // memory
    b.begin_node("memory@80000000");
    b.prop_str("device_type", "memory");
    b.prop_u64("reg", &[0x8000_0000, ram_size]);
    b.end_node();
    // cpus
    b.begin_node("cpus");
    b.prop_u32("#address-cells", &[1]);
    b.prop_u32("#size-cells", &[0]);
    b.prop_u32("timebase-frequency", &[10_000_000]);
    for hart in 0..harts {
        b.begin_node(&format!("cpu@{hart}"));
        b.prop_str("device_type", "cpu");
        b.prop_str("compatible", "riscv");
        b.prop_str("riscv,isa", profile.isa_string());
        // Modern kernels prefer riscv,isa-extensions +
        // riscv,isa-base over parsing riscv,isa; without the
        // base singles in the list (and isa-base), Linux 7.4
        // printed "base ISA extensions h" — its bitmap had no
        // i/m/a/f/d/c. QEMU virt advertises both properties
        // with the base singles listed first.
        b.prop_str("riscv,isa-base", "rv64i");
        b.prop_str_list("riscv,isa-extensions", profile.extensions());
        if profile.cbo_block_sizes() {
            b.prop_u32("riscv,cbom-block-size", &[64]);
            b.prop_u32("riscv,cboz-block-size", &[64]);
            b.prop_u32("riscv,cbop-block-size", &[64]);
        }
        b.prop_str("mmu-type", "riscv,sv39");
        b.prop_u32("reg", &[hart as u32]);
        b.prop_str("status", "okay");
        b.begin_node("interrupt-controller");
        b.prop_u32("#interrupt-cells", &[1]);
        b.prop_empty("interrupt-controller");
        b.prop_str("compatible", "riscv,cpu-intc");
        b.prop_u32("phandle", &[1 + hart as u32]);
        b.end_node();
        b.end_node();
    }
    b.end_node();
    // soc
    b.begin_node("soc");
    b.prop_u32("#address-cells", &[2]);
    b.prop_u32("#size-cells", &[2]);
    b.prop_str("compatible", "simple-bus");
    b.prop_empty("ranges");
    // uart
    b.begin_node("serial@10000000");
    b.prop_str("compatible", "ns16550a");
    b.prop_u64("reg", &[0x1000_0000, 0x100]);
    b.prop_u32("interrupts", &[10]);
    b.prop_u32("interrupt-parent", &[2]);
    b.prop_u32("clock-frequency", &[3686400]);
    b.end_node();
    // virtio blk
    b.begin_node("virtio@10001000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_1000, 0x1000]);
    b.prop_u32("interrupts", &[1]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio gpu
    b.begin_node("virtio@10002000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_2000, 0x1000]);
    b.prop_u32("interrupts", &[2]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio input
    b.begin_node("virtio@10003000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_3000, 0x1000]);
    b.prop_u32("interrupts", &[3]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio net (device 1, Stage 5): gateway backend by
    // default (ARP / ICMP echo for 10.0.2.2) — the DTB
    // advertises the device, not IP connectivity beyond it.
    b.begin_node("virtio@10004000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_4000, 0x1000]);
    b.prop_u32("interrupts", &[4]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio rng (device 4, Stage 5): host entropy via /dev/urandom.
    b.begin_node("virtio@10005000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_5000, 0x1000]);
    b.prop_u32("interrupts", &[5]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio snd (device 25, Stage 4): 1 jack, 1 output PCM
    // stream, 1 channel map; sink backend by default (PCM is
    // counted and dropped), `--sound-backend wav:<path>`
    // writes it to a .wav file instead.
    b.begin_node("virtio@10006000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_6000, 0x1000]);
    b.prop_u32("interrupts", &[6]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // virtio console (device 3, GUI stage 7): single port, no
    // SIZE/MULTIPORT/EMERG_WRITE features. Linux with
    // CONFIG_VIRTIO_CONSOLE exposes it as hvc0; the chosen
    // stdout-path stays the UART, so bootargs decide which
    // console the guest actually uses.
    b.begin_node("virtio@10007000");
    b.prop_str("compatible", "virtio,mmio");
    b.prop_u64("reg", &[0x1000_7000, 0x1000]);
    b.prop_u32("interrupts", &[7]);
    b.prop_u32("interrupt-parent", &[2]);
    b.end_node();
    // clint: one (phandle, irq) pair per hart for MSI (3) and MTI (7).
    b.begin_node("clint@2000000");
    b.prop_str("compatible", "riscv,clint0");
    b.prop_u64("reg", &[0x200_0000, 0x10000]);
    let mut clint_ext = Vec::with_capacity(harts * 4);
    for hart in 0..harts {
        clint_ext.push(1 + hart as u32);
        clint_ext.push(3);
        clint_ext.push(1 + hart as u32);
        clint_ext.push(7);
    }
    b.prop_u32("interrupts-extended", &clint_ext);
    b.end_node();
    // plic: one (phandle, irq) pair per hart for MEI (11) and SEI (9).
    b.begin_node("interrupt-controller@c000000");
    b.prop_str("compatible", "riscv,plic0");
    b.prop_u64("reg", &[0xc00_0000, 0x4000000]);
    b.prop_u32("#interrupt-cells", &[1]);
    b.prop_empty("interrupt-controller");
    b.prop_u32("phandle", &[2]);
    b.prop_u32("riscv,ndev", &[crate::plic::PLIC_NUM_SOURCES as u32]);
    let mut plic_ext = Vec::with_capacity(harts * 4);
    for hart in 0..harts {
        plic_ext.push(1 + hart as u32);
        plic_ext.push(11);
        plic_ext.push(1 + hart as u32);
        plic_ext.push(9);
    }
    b.prop_u32("interrupts-extended", &plic_ext);
    b.end_node();
    // pci host bridge (Stage 10): ECAM at 0x30000000 (QEMU
    // `virt` addresses), bus 0 only. `ranges` covers the I/O
    // window at 0x03000000 and the 64-bit MMIO window at
    // 0x4_0000_0000 only — the 32-bit MMIO window (0x40000000)
    // is the framebuffer, so it is deliberately not a PCI
    // window. `interrupt-map` routes each device's INTA to its
    // PLIC line (net dev 1 -> 32, blk dev 2 -> 33); there is no
    // `msi-parent` because this machine has no IMSIC/APLIC, so
    // Linux uses INTx (MSI/MSI-X registers exist and mask
    // correctly, but delivery is via the PLIC line).
    b.begin_node("pci@30000000");
    b.prop_str("compatible", "pci-host-ecam-generic");
    b.prop_str("device_type", "pci");
    b.prop_u64("reg", &[0x3000_0000, 0x1000_0000]);
    b.prop_u32("bus-range", &[0, 0]);
    b.prop_u32("#address-cells", &[3]);
    b.prop_u32("#size-cells", &[2]);
    b.prop_u32("#interrupt-cells", &[1]);
    b.prop_u32(
        "ranges",
        &[
            0x0100_0000,
            0,
            0, // I/O space, child addr 0
            0,
            0x0300_0000, // parent 0x03000000
            0,
            0x0001_0000, // size 0x10000
            0x0300_0000,
            0,
            0, // 64-bit MMIO, child addr 0
            4,
            0, // parent 0x4_0000_0000
            4,
            0, // size 0x4_0000_0000
        ],
    );
    b.prop_u32(
        "interrupt-map",
        &[
            0x800, 0, 0, 32, 2, // dev 1 INTA -> PLIC 32
            0x1000, 0, 0, 33, 2, // dev 2 INTA -> PLIC 33
        ],
    );
    b.prop_u32("interrupt-map-mask", &[0x1800, 0, 0, 7]);
    b.end_node();
    b.end_node(); // soc
    b.end_node(); // root
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Count occurrences of a byte pattern in the DTB blob (node
    /// names and property names appear as plain strings).
    fn count(dtb: &[u8], pat: &[u8]) -> usize {
        dtb.windows(pat.len()).filter(|w| *w == pat).count()
    }

    #[test]
    fn dtb_multi_lists_n_harts() {
        let dtb = build_dtb_multi(128 * 1024 * 1024, "console=ttyS0", None, 4);
        let magic = u32::from_be_bytes(dtb[0..4].try_into().unwrap());
        assert_eq!(magic, 0xd00dfeed);
        // One cpu@i node per hart, each with its own phandle'd
        // interrupt-controller child (phandle is a property value,
        // not a string — the node names are the check here).
        for h in 0..4 {
            assert_eq!(count(&dtb, format!("cpu@{h}\0").as_bytes()), 1);
        }
        assert_eq!(count(&dtb, b"cpu@4\0"), 0);
        // CLINT interrupts-extended: 4 harts x (phandle, 3),
        // (phandle, 7) = 8 cells; the property value is 8 u32s
        // = 32 bytes. PLIC: same shape with (phandle, 11),
        // (phandle, 9). The property NAME appears once in the
        // strings block (the builder dedups property names).
        assert_eq!(count(&dtb, b"interrupts-extended\0"), 1);
        // The interrupt-controller children: one per cpu node.
        // The string appears 4x as node names plus 1x as the
        // (deduped) empty property name in the cpu children and
        // the plic node.
        assert_eq!(count(&dtb, b"interrupt-controller\0"), 5);
    }

    #[test]
    fn dtb_memory_node_reports_chosen_ram_size() {
        // The memory node's reg is [base, size] as two big-endian
        // u64s; the size must be the RAM size the DTB was built
        // for — a 512 MiB guest must advertise 512 MiB, not the
        // old fixed 128 MiB.
        fn mem_reg(ram_size: u64) -> [u8; 16] {
            let mut pat = [0u8; 16];
            pat[0..8].copy_from_slice(&0x8000_0000u64.to_be_bytes());
            pat[8..16].copy_from_slice(&ram_size.to_be_bytes());
            pat
        }
        let dtb512 = build_dtb(512 * 1024 * 1024, "console=ttyS0", None);
        assert_eq!(count(&dtb512, &mem_reg(512 * 1024 * 1024)), 1);
        assert_eq!(count(&dtb512, &mem_reg(128 * 1024 * 1024)), 0);
        let dtb128 = build_dtb(128 * 1024 * 1024, "console=ttyS0", None);
        assert_eq!(count(&dtb128, &mem_reg(128 * 1024 * 1024)), 1);
        assert_eq!(count(&dtb128, &mem_reg(512 * 1024 * 1024)), 0);
    }

    #[test]
    fn dtb_advertises_pci_host_bridge() {
        let dtb = build_dtb(128 * 1024 * 1024, "console=ttyS0", None);
        // The ECAM host bridge node, its compatible string, and
        // the interrupt-map that routes the two virtio-pci
        // devices' INTA lines to the PLIC (net -> 32, blk -> 33).
        assert_eq!(count(&dtb, b"pci@30000000\0"), 1);
        assert_eq!(count(&dtb, b"pci-host-ecam-generic\0"), 1);
        assert_eq!(count(&dtb, b"interrupt-map\0"), 1);
        // No msi-parent: this machine has no IMSIC/APLIC, so
        // Linux must use INTx.
        assert_eq!(count(&dtb, b"msi-parent\0"), 0);
    }

    #[test]
    fn dtb_advertises_implemented_extensions_only() {
        let dtb = build_dtb(128 * 1024 * 1024, "console=ttyS0", None);
        // Every implemented extension is listed once per hart in the
        // riscv,isa-extensions string list.
        for ext in [
            "h",
            "v",
            "zvl128b",
            "zba",
            "zbb",
            "zbs",
            "zicbom",
            "zicbop",
            "zicboz",
            "zicond",
            "zicsr",
            "zifencei",
            "zicntr",
            "zfhmin",
            "zfa",
            "zcb",
            "zimop",
            "zcmop",
            "zawrs",
            "zacas",
            "zabha",
            "sstc",
            "ssccptr",
            "sstvecd",
            "sscounterenw",
            "zihpm",
            "sv48",
            "svade",
            "svinval",
            "svnapot",
            "svpbmt",
            "supm",
            "ssnpm",
            "smepmp",
        ] {
            // "h" is the first entry in the string list and also
            // the last letter of the `riscv,isa` string
            // ("rv64imafdcvh"); "v" is the second entry and also
            // appears as a letter of that string. Count each
            // together with its neighbour instead: "h\0v\0" and
            // "v\0zvl128b\0" occur exactly once each.
            let needle = if ext == "h" {
                b"h\0v\0".to_vec()
            } else if ext == "v" {
                b"v\0zvl128b\0".to_vec()
            } else {
                format!("{ext}\0").into_bytes()
            };
            assert_eq!(
                count(&dtb, &needle),
                1,
                "{ext} should be advertised exactly once"
            );
        }
        // Nothing unimplemented is advertised.
        for ext in ["sv57", "svadu", "zkt", "sstvala"] {
            assert_eq!(
                count(&dtb, format!("{ext}\0").as_bytes()),
                0,
                "{ext} must not be advertised"
            );
        }
        // "h"/"v" are implemented and advertised once each,
        // after the base singles i/m/a/f/d/c.
        assert_eq!(count(&dtb, b"i\0m\0a\0f\0d\0c\0h\0v\0zvl128b\0"), 1);
        // virtio-net (slot 3), virtio-rng (slot 4), virtio-snd
        // (slot 5) and virtio-console (slot 6) nodes; no
        // slot 7 exists.
        assert_eq!(count(&dtb, b"virtio@10004000\0"), 1);
        assert_eq!(count(&dtb, b"virtio@10005000\0"), 1);
        assert_eq!(count(&dtb, b"virtio@10006000\0"), 1);
        assert_eq!(count(&dtb, b"virtio@10007000\0"), 1);
        assert_eq!(count(&dtb, b"virtio@10008000\0"), 0);
        // CBO block sizes are advertised (64 bytes).
        assert_eq!(count(&dtb, b"riscv,cbom-block-size\0"), 1);
        assert_eq!(count(&dtb, b"riscv,cboz-block-size\0"), 1);
        assert_eq!(count(&dtb, b"riscv,cbop-block-size\0"), 1);
        // mmu-type stays sv39 (the default); Sv48 is opt-in via satp.
        assert_eq!(count(&dtb, b"riscv,sv39\0"), 1);
        assert_eq!(count(&dtb, b"riscv,sv48\0"), 0);
    }

    #[test]
    fn dtb_single_hart_is_unchanged() {
        let dtb = build_dtb(128 * 1024 * 1024, "console=ttyS0", None);
        assert_eq!(count(&dtb, b"cpu@0\0"), 1);
        assert_eq!(count(&dtb, b"cpu@1\0"), 0);
        // Identical bytes to build_dtb_multi(..., 1).
        assert_eq!(
            dtb,
            build_dtb_multi(128 * 1024 * 1024, "console=ttyS0", None, 1)
        );
    }

    #[test]
    fn dtb_isa_profiles_hide_extensions() {
        let ram = 128 * 1024 * 1024;
        let full = build_dtb_profile(ram, "console=ttyS0", None, 1, IsaProfile::Full);
        assert_eq!(full, build_dtb(ram, "console=ttyS0", None));
        let no_vb = build_dtb_profile(ram, "console=ttyS0", None, 1, IsaProfile::NoVb);
        assert_eq!(count(&no_vb, b"rv64imafdch\0"), 1);
        for ext in ["zvl128b", "zba", "zbb", "zbs"] {
            assert_eq!(
                count(&no_vb, format!("{ext}\0").as_bytes()),
                0,
                "{ext} hidden"
            );
        }
        // V/B gone, the rest stays.
        assert_eq!(count(&no_vb, b"zicboz\0"), 1);
        assert_eq!(count(&no_vb, b"sstc\0"), 1);
        let qemu = build_dtb_profile(ram, "console=ttyS0", None, 1, IsaProfile::QemuVirt);
        assert_eq!(count(&qemu, b"rv64imafdc\0"), 1);
        for ext in [
            "zvl128b", "zba", "zicboz", "zicond", "sstc", "svpbmt", "supm", "smepmp", "zacas",
            "svinval",
        ] {
            assert_eq!(
                count(&qemu, format!("{ext}\0").as_bytes()),
                0,
                "{ext} hidden"
            );
        }
        assert_eq!(count(&qemu, b"riscv,cboz-block-size\0"), 0);
        // Every profile lists the base singles and isa-base, so
        // the kernel's base-extension bitmap is complete.
        for dtb in [&full, &no_vb, &qemu] {
            assert_eq!(count(dtb, b"riscv,isa-base\0"), 1);
            assert_eq!(count(dtb, b"rv64i\0"), 1);
            assert_eq!(count(dtb, b"i\0m\0a\0f\0d\0c\0"), 1);
        }
        assert_eq!(count(&qemu, b"sv48\0"), 1);
        assert_eq!(IsaProfile::parse("no-vb"), Some(IsaProfile::NoVb));
        assert_eq!(IsaProfile::parse("bogus"), None);
    }
}
