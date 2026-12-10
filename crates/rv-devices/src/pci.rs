//! PCI / PCIe host bridge (GPEX-style, QEMU `virt` addresses) +
//! virtio-pci transport (Stage 10, the last authorised stage).
//!
//! Audit (Stage 10): before this file, risky had no PCI at all —
//! virtio-MMIO only (slots at 0x1000_1000, see `bus.rs`), no
//! ECAM, no MSI, no MSI-X, and the PLIC modelled only 31 sources.
//! This module adds a PCI host bridge and two virtio-pci devices
//! (net and blk) reusing the existing virtio device implementations
//! in [`crate::virtio`] — the device logic is not duplicated: a
//! [`VirtioPci`] wraps a [`VirtioMmio`] in modern mode and
//! translates the virtio-pci common / notify / ISR / device-config
//! registers onto its fields, and the queue processors
//! (`process_blk_queue`, `process_net_queues`) drain its queues.
//! virtio-MMIO stays the default transport; the PCI devices are
//! *additional* devices (a guest sees both the MMIO blk and the
//! PCI blk, each with its own disk image — see `load_disk`).
//!
//! Addresses (QEMU `virt`, `hw/riscv/virt.c` on QEMU master,
//! checked 2026-12-10):
//!
//! * ECAM: 0x3000_0000, 256 MiB (256 buses, 1 MiB per bus).
//! * PCI I/O: 0x0300_0000, 64 KiB. No device in this machine has
//!   an I/O BAR, so the window is advertised in the DTB but no
//!   access to it ever decodes — it faults, like any unmapped
//!   address.
//! * PCI MMIO (32-bit): 0x4000_0000, 1 GiB — **not used here**.
//!   That window is occupied in risky's machine model by the
//!   framebuffer (regs 0x4000_0000, pixels 0x4001_0000), so
//!   advertising it would hand guest BARs to the framebuffer.
//!   Only the high window is advertised, and the DTB says so.
//! * PCI MMIO (64-bit, high): 0x4_0000_0000, 16 GiB. QEMU
//!   computes this as `ROUND_UP(DRAM base + RAM size, 16 GiB)`;
//!   for any RAM below 16 GiB that is 0x4_0000_0000, so it is
//!   fixed here (RAM above 16 GiB is not a supported shape for
//!   this machine). All virtio-pci BARs are 64-bit and live in
//!   this window.
//! * PCI INTx: QEMU `virt` `PCIE_IRQ` = 32..35. The PCI net
//!   device raises PLIC source 32 (INTA), the PCI blk device
//!   source 33. That is why the PLIC was extended to 96 sources
//!   in this stage (see `plic.rs`).
//!
//! Interrupts — the honest limitation. This machine has no AIA /
//! IMSIC / APLIC, so there is no MSI target for an MSI write to
//! land in. The MSI and MSI-X capabilities are implemented in
//! full as *registers* (guest can enumerate them, program
//! address/data, mask and unmask vectors, read the MSI-X table
//! and PBA), and masking is honoured: a masked vector never
//! delivers, its pending bit is set in the PBA (MSI-X) or the
//! MSI pending bits, and unmasking it delivers the pending
//! interrupt. Delivery itself, however, is via the PLIC INTx
//! line for the device — an MSI/MSI-X interrupt is signalled by
//! raising the device's PLIC source, not by a memory write to
//! an IMSIC file (there is none). The DTB therefore advertises
//! no `msi-parent`, so Linux's PCI core will not enable MSI /
//! MSI-X and will use INTx, which is the path that actually
//! works end to end. A guest that enables MSI-X and waits for
//! an MSI write to an IMSIC will hang: real MSI delivery is
//! owed, pending an IMSIC/APLIC (AIA) implementation. Do not
//! advertise MSI delivery as working until that exists.
//!
//! virtio-pci layout (virtio 1.x, spec §4.1): one 64-bit BAR
//! (BAR0, 16 KiB) holds the common config at offset 0x0000,
//! the notify region at 0x1000, the ISR at 0x2000 and the
//! device-specific config at 0x3000; a second 64-bit BAR (BAR2,
//! 8 KiB) holds the MSI-X table at offset 0 and the PBA at
//! offset 0x1000. The capabilities in config space point at
//! those BARs/offsets, so a conforming driver finds them by
//! reading the caps, not by assuming BAR numbers.
//!
//! Devices: bus 0, device 0 is the host bridge (vendor 0x1b36,
//! device 0x0008, as QEMU's GPEX presents it), device 1 is
//! virtio-net-pci (transitional device id 0x1001), device 2 is
//! virtio-blk-pci (0x1002). Only function 0 exists on any
//! device, and only bus 0 is populated — an ECAM read of any
//! other bus/device/function returns 0xffffffff, and writes
//! there are ignored, as on real hardware.

use crate::bus::Ram;
use crate::snapshot::VirtioSlotSnapshot;
use crate::virtio::{process_blk_queue, process_net_queues, VirtioDeviceKind, VirtioMmio};

/// PCI ECAM base (QEMU `virt` `VIRT_PCIE_ECAM`).
pub const PCI_ECAM_BASE: u64 = 0x3000_0000;
pub const PCI_ECAM_END: u64 = PCI_ECAM_BASE + PCI_ECAM_SIZE - 1;
/// PCI ECAM size: 256 buses × 1 MiB.
pub const PCI_ECAM_SIZE: u64 = 0x1000_0000;
/// PCI I/O window base (QEMU `virt` `VIRT_PCIE_PIO`).
pub const PCI_PIO_BASE: u64 = 0x0300_0000;
/// PCI I/O window size: 64 KiB.
pub const PCI_PIO_SIZE: u64 = 0x10000;
/// PCI 64-bit MMIO window base (QEMU `virt` high MMIO for RV64:
/// `ROUND_UP(DRAM + RAM, 16 GiB)` = 0x4_0000_0000 for RAM < 16 GiB).
pub const PCI_MMIO64_BASE: u64 = 0x4_0000_0000;
pub const PCI_MMIO64_END: u64 = PCI_MMIO64_BASE + PCI_MMIO64_SIZE - 1;
/// PCI 64-bit MMIO window size: 16 GiB.
pub const PCI_MMIO64_SIZE: u64 = 0x4_0000_0000;
/// PLIC source for the PCI net device's INTA (QEMU `PCIE_IRQ` + 0).
pub const PCI_IRQ_NET: u32 = 32;
/// PLIC source for the PCI blk device's INTA (QEMU `PCIE_IRQ` + 1).
pub const PCI_IRQ_BLK: u32 = 33;

/// QEMU / Red Hat PCI vendor id (also the virtio vendor id).
pub const PCI_VENDOR_QEMU: u16 = 0x1b36;
/// virtio PCI vendor id.
pub const PCI_VENDOR_VIRTIO: u16 = 0x1af4;
/// Host bridge device id, as QEMU's GPEX presents it.
pub const PCI_DEVICE_HOST_BRIDGE: u16 = 0x0008;
/// Transitional virtio-net-pci device id (0x1000 + virtio id 1).
pub const PCI_DEVICE_VIRTIO_NET: u16 = 0x1001;
/// Transitional virtio-blk-pci device id (0x1000 + virtio id 2).
pub const PCI_DEVICE_VIRTIO_BLK: u16 = 0x1002;

/// Config-space offsets of the virtio-pci capabilities
/// (u64 so they can be `match` patterns on the u64 offset).
const CAP_COMMON: u64 = 0x40;
const CAP_NOTIFY: u64 = 0x50;
const CAP_ISR: u64 = 0x68;
const CAP_DEVICE: u64 = 0x78;
const CAP_MSI: u64 = 0x88;
const CAP_MSIX: u64 = 0xa0;

/// BAR0 layout: common / notify / ISR / device-config offsets.
const BAR0_COMMON_OFF: u64 = 0x0000;
const BAR0_NOTIFY_OFF: u64 = 0x1000;
const BAR0_ISR_OFF: u64 = 0x2000;
const BAR0_DEVICE_OFF: u64 = 0x3000;
/// BAR0 size: 16 KiB (four 4 KiB regions).
const BAR0_SIZE: u64 = 0x4000;
/// BAR2 layout: MSI-X table at 0, PBA at 0x1000.
const BAR2_MSIX_TABLE_OFF: u64 = 0x0000;
const BAR2_MSIX_PBA_OFF: u64 = 0x1000;
/// BAR2 size: 8 KiB.
const BAR2_SIZE: u64 = 0x2000;

/// One MSI-X table entry: message address, message data, and
/// the vector-control masked bit.
#[derive(Debug, Clone, Copy, Default)]
pub struct MsixEntry {
    pub addr: u64,
    pub data: u32,
    pub masked: bool,
}

/// Snapshot of one PCI virtio device (format version 5; see
/// [`crate::snapshot`]). The wrapped virtio device state is a
/// [`VirtioSlotSnapshot`], exactly as for an MMIO slot.
#[derive(Debug, Clone)]
pub struct PciDeviceSnapshot {
    pub slot: u32,
    pub device_id: u32,
    pub bars: [u64; 6],
    pub command: u16,
    pub interrupt_line: u8,
    pub msi_enabled: bool,
    pub msi_addr: u64,
    pub msi_data: u32,
    pub msi_mask: u32,
    pub msi_pending: u32,
    pub msix_enabled: bool,
    pub msix_table: Vec<MsixEntry>,
    pub msix_pending: u64,
    pub queue_vectors: Vec<u16>,
    pub config_vector: u16,
    pub virtio: VirtioSlotSnapshot,
}

/// A virtio device behind the PCI transport.
pub struct VirtioPci {
    /// PCI slot (device number) on bus 0: 1 = net, 2 = blk.
    pub slot: u32,
    /// PCI device id (0x1001 net, 0x1002 blk).
    pub device_id: u16,
    /// virtio device id (1 net, 2 blk) — the subsystem device id.
    pub subsystem_device: u16,
    /// PLIC source for this device's INTA line.
    pub intx_irq: u32,
    /// The virtio device itself (modern mode, `VIRTIO_F_VERSION_1`
    /// offered). Its MMIO register map is never used directly;
    /// the PCI common / notify / ISR / device-config registers
    /// translate onto its fields.
    pub mmio: VirtioMmio,
    /// Programmed BAR addresses (guest-written). BAR0 and BAR2
    /// are 64-bit (pairs 0/1 and 2/3); BAR4/5 are unused (0).
    pub bars: [u64; 6],
    /// BAR size mask, per BAR pair, for size probing: writing
    /// 0xffffffff to a BAR makes the next read return this mask.
    bar_sizes: [u64; 6],
    /// True while a BAR is answering a size probe (its low dword
    /// was written 0xffffffff and not yet reprogrammed).
    bar_probe: [bool; 6],
    /// PCI command register (bits 0/1/2/10 matter: I/O, memory,
    /// bus-master, INTx disable).
    pub command: u16,
    /// PCI interrupt line register (guest-writable, informational).
    pub interrupt_line: u8,
    /// MSI state.
    pub msi_enabled: bool,
    pub msi_addr: u64,
    pub msi_data: u32,
    /// MSI mask bits (one vector: bit 0). A masked MSI never
    /// delivers; its pending bit is set instead.
    pub msi_mask: u32,
    pub msi_pending: u32,
    /// MSI-X state.
    pub msix_enabled: bool,
    pub msix_table: Vec<MsixEntry>,
    /// MSI-X PBA pending bits, one per vector.
    pub msix_pending: u64,
    /// MSI-X vector per queue (0xffff = no vector assigned).
    pub queue_vectors: Vec<u16>,
    /// MSI-X vector for config changes (0xffff = none).
    pub config_vector: u16,
}

impl VirtioPci {
    /// Number of MSI-X vectors: one per queue plus one config
    /// vector.
    fn vector_count(&self) -> usize {
        self.mmio.queues.len() + 1
    }

    pub fn new(kind: VirtioDeviceKind) -> Self {
        let (slot, device_id, subsystem_device, intx_irq) = match kind {
            VirtioDeviceKind::Net => (1, PCI_DEVICE_VIRTIO_NET, 1, PCI_IRQ_NET),
            VirtioDeviceKind::Block => (2, PCI_DEVICE_VIRTIO_BLK, 2, PCI_IRQ_BLK),
            _ => panic!("VirtioPci only supports Net and Block"),
        };
        let mmio = VirtioMmio::new_modern(kind);
        let vectors = mmio.queues.len() + 1;
        let mut bar_sizes = [0u64; 6];
        bar_sizes[0] = BAR0_SIZE;
        bar_sizes[2] = BAR2_SIZE;
        Self {
            slot,
            device_id,
            subsystem_device,
            intx_irq,
            mmio,
            bars: [0; 6],
            bar_sizes,
            bar_probe: [false; 6],
            command: 0,
            interrupt_line: 0xff,
            msi_enabled: false,
            msi_addr: 0,
            msi_data: 0,
            msi_mask: 0,
            msi_pending: 0,
            msix_enabled: false,
            msix_table: vec![MsixEntry::default(); vectors],
            msix_pending: 0,
            queue_vectors: vec![0xffff; vectors - 1],
            config_vector: 0xffff,
        }
    }

    /// PCI class code: 0x020000 (network) / 0x010000 (mass storage).
    fn class_code(&self) -> u32 {
        match self.mmio.kind {
            VirtioDeviceKind::Net => 0x0002_0000,
            _ => 0x0001_0000,
        }
    }

    /// Is memory space enabled (command bit 1)? BAR accesses
    /// decode only then — a guest that never enables memory
    /// space gets no BAR response, as on real hardware.
    pub fn memory_enabled(&self) -> bool {
        self.command & 0x2 != 0
    }

    /// Is the device's interrupt currently asserted on its PLIC
    /// line? Level-triggered: true while the device has an
    /// unmasked, undelivered interrupt. Masked MSI/MSI-X vectors
    /// set their pending bits instead of delivering, and a
    /// pending vector delivers (and clears its pending bit) when
    /// it is unmasked. INTx delivery is suppressed by command
    /// bit 10 (INTx disable) and by MSI/MSI-X being enabled (the
    /// spec: enabling MSI/MSI-X disables INTx).
    pub fn interrupt_active(&mut self) -> bool {
        if self.mmio.interrupt_status == 0 {
            return false;
        }
        if self.msix_enabled {
            // Queue completions use vectors 0..n-1, config
            // changes use the config vector.
            let mut active = false;
            for (i, &vec) in self.queue_vectors.iter().enumerate() {
                let _ = i;
                if vec as usize >= self.msix_table.len() {
                    continue;
                }
                let entry = &self.msix_table[vec as usize];
                if entry.masked {
                    self.msix_pending |= 1 << vec;
                } else {
                    active = true;
                    self.msix_pending &= !(1 << vec);
                }
            }
            if self.mmio.interrupt_status & 0x2 != 0 {
                let vec = self.config_vector;
                if (vec as usize) < self.msix_table.len() {
                    if self.msix_table[vec as usize].masked {
                        self.msix_pending |= 1 << vec;
                    } else {
                        active = true;
                        self.msix_pending &= !(1 << vec);
                    }
                }
            }
            return active;
        }
        if self.msi_enabled {
            if self.msi_mask & 1 != 0 {
                self.msi_pending |= 1;
                return false;
            }
            self.msi_pending &= !1;
            return true;
        }
        // INTx: suppressed by command bit 10.
        self.command & 0x400 == 0
    }

    /// Status register bit 3 (interrupt status): set while the
    /// device's INTx line is asserted.
    fn status_interrupt_bit(&mut self) -> u16 {
        if self.mmio.interrupt_status != 0 && !self.msix_enabled && !self.msi_enabled {
            0x8
        } else {
            0
        }
    }

    // -- config space ------------------------------------------------

    /// Read a 32-bit word of this device's config space.
    pub fn config_read_u32(&mut self, offset: u64) -> u32 {
        match offset {
            0x00 => ((self.device_id as u32) << 16) | PCI_VENDOR_VIRTIO as u32,
            0x04 => {
                let status = 0x10 | self.status_interrupt_bit(); // bit 4: cap list
                ((status as u32) << 16) | self.command as u32
            }
            0x08 => (self.class_code() << 8) | 0x01, // revision 1
            0x0c => 0x00,                            // cacheline / latency / header type 0 / BIST
            0x10 | 0x14 | 0x18 | 0x1c | 0x20 | 0x24 => {
                let idx = ((offset - 0x10) / 4) as usize;
                self.bar_read(idx)
            }
            0x28 => 0, // CardBus CIS pointer
            0x2c => ((self.subsystem_device as u32) << 16) | PCI_VENDOR_VIRTIO as u32,
            0x30 => 0,                 // expansion ROM BAR (none)
            0x34 => CAP_COMMON as u32, // capabilities pointer
            0x3c => {
                // interrupt line (low byte), interrupt pin (INTA = 1).
                (1u32 << 8) | self.interrupt_line as u32
            }
            // virtio common cap (0x40): id 0x09, next 0x50,
            // len 16, cfg_type 1 (common), bar 0, offset 0, len 0x40.
            // The u32 packs (cap_vndr, cap_next, cap_len,
            // cfg_type) little-endian.
            CAP_COMMON => 0x01_10_50_09,
            0x44 => 0,                      // bar 0
            0x48 => BAR0_COMMON_OFF as u32, // offset 0
            0x4c => 0x40,                   // length 0x40
            // virtio notify cap (0x50): id 0x09, next 0x68,
            // len 20, cfg_type 2 (notify), bar 0, offset 0x1000,
            // length 0x1000, notify_off_multiplier 4.
            CAP_NOTIFY => 0x02_14_68_09,
            0x54 => 0, // bar 0
            0x58 => BAR0_NOTIFY_OFF as u32,
            0x5c => 0x1000,
            0x60 => 4, // notify_off_multiplier
            // virtio ISR cap (0x68): id 0x09, next 0x78, len 16,
            // cfg_type 3 (ISR), bar 0, offset 0x2000, len 4.
            CAP_ISR => 0x03_10_78_09,
            0x6c => 0, // bar 0
            0x70 => BAR0_ISR_OFF as u32,
            0x74 => 4,
            // virtio device-config cap (0x78): id 0x09, next 0x88,
            // len 16, cfg_type 4 (device), bar 0, offset 0x3000,
            // len = device config size (blk 8, net 12).
            CAP_DEVICE => 0x04_10_88_09,
            0x7c => 0, // bar 0
            0x80 => BAR0_DEVICE_OFF as u32,
            0x84 => self.device_config_len(),
            // MSI cap (0x88): id 0x05, next 0xa0, msg_control:
            // 64-bit capable (bit 7) + mask capable (bit 8).
            CAP_MSI => {
                let mut ctrl: u32 = (1 << 7) | (1 << 8);
                if self.msi_enabled {
                    ctrl |= 1;
                }
                ((ctrl) << 16) | 0xa0_05
            }
            0x8c => self.msi_addr as u32,
            0x90 => (self.msi_addr >> 32) as u32,
            0x94 => self.msi_data,
            0x98 => self.msi_mask,
            0x9c => self.msi_pending,
            // MSI-X cap (0xa0): id 0x11, next 0, msg_control:
            // table size (vectors - 1) in bits 0..10, enable bit 15.
            CAP_MSIX => {
                let mut ctrl: u32 = (self.vector_count() as u32 - 1) & 0x7ff;
                if self.msix_enabled {
                    ctrl |= 1 << 15;
                }
                (ctrl << 16) | 0x11
            }
            0xa4 => BAR2_MSIX_TABLE_OFF as u32 | 2, // table: BIR 2, offset 0
            0xa8 => BAR2_MSIX_PBA_OFF as u32 | 2,   // PBA: BIR 2, offset 0x1000
            _ => 0,
        }
    }

    /// Device-specific config size for the device cap: blk 8
    /// (capacity u64), net 12 (MAC 6 + status 2 + queues 2 + MTU 2).
    fn device_config_len(&self) -> u32 {
        match self.mmio.kind {
            VirtioDeviceKind::Block => 8,
            VirtioDeviceKind::Net => 12,
            _ => 0,
        }
    }

    /// A BAR register read: the programmed address, or the size
    /// mask while a size probe is in progress.
    fn bar_read(&self, idx: usize) -> u32 {
        if idx >= 6 {
            return 0;
        }
        if self.bar_probe[idx] {
            // Size probe: low dword of a 64-bit BAR returns the
            // size mask with the 64-bit type bits set; the high
            // dword returns 0xffffffff.
            if idx.is_multiple_of(2) {
                let size = self.bar_sizes[idx];
                let mask = (!(size - 1) & 0xffff_f000) as u32;
                mask | 0x4 // bit 2: 64-bit BAR (bits 2:1 = 10)
            } else {
                0xffff_ffff
            }
        } else if idx.is_multiple_of(2) {
            self.bars[idx] as u32
        } else {
            (self.bars[idx - 1] >> 32) as u32
        }
    }

    /// Write a 32-bit word of this device's config space.
    pub fn config_write_u32(&mut self, offset: u64, value: u32) {
        match offset {
            0x04 => {
                // Command: only bits 0 (I/O), 1 (memory), 2 (bus
                // master) and 10 (INTx disable) are meaningful
                // here; the rest are read-only 0.
                self.command = (value & 0x407) as u16;
            }
            0x10 | 0x14 | 0x18 | 0x1c | 0x20 | 0x24 => {
                let idx = ((offset - 0x10) / 4) as usize;
                self.bar_write(idx, value);
            }
            0x3c => {
                self.interrupt_line = value as u8;
            }
            CAP_MSI => {
                // MSI msg_control: only the enable bit (0) is
                // guest-writable; the capability bits are fixed.
                let was = self.msi_enabled;
                self.msi_enabled = value & 1 != 0;
                if self.msi_enabled && !was {
                    // Enabling MSI clears a stale pending bit:
                    // delivery is re-evaluated on the next sync.
                    self.msi_pending = 0;
                }
            }
            0x8c => {
                self.msi_addr = (self.msi_addr & 0xffff_ffff_0000_0000) | value as u64;
            }
            0x90 => {
                self.msi_addr = (self.msi_addr & 0xffff_ffff) | ((value as u64) << 32);
            }
            0x94 => {
                self.msi_data = value & 0xffff;
            }
            0x98 => {
                // MSI mask: writing 1 masks the vector.
                self.msi_mask = value & 1;
            }
            CAP_MSIX => {
                // MSI-X msg_control: only the enable bit (15).
                let was = self.msix_enabled;
                self.msix_enabled = value & (1 << 15) != 0;
                if self.msix_enabled && !was {
                    self.msix_pending = 0;
                }
            }
            // MSI-X table/PBA offsets and all virtio caps are
            // read-only; the table itself lives in BAR2.
            _ => {}
        }
    }

    /// Write a BAR register. Writing 0xffffffff starts a size
    /// probe (the next read returns the size mask); any other
    /// write programs the address (low/high dword separately
    /// for a 64-bit BAR) and ends the probe.
    fn bar_write(&mut self, idx: usize, value: u32) {
        // Unused BARs (4/5) and out-of-range registers: writes
        // are ignored, reads are 0.
        if idx >= 4 {
            return;
        }
        if idx % 2 == 1 {
            // High dword of a 64-bit BAR.
            let base = idx - 1;
            if value == 0xffff_ffff {
                self.bar_probe[base] = true;
            } else {
                self.bar_probe[base] = false;
                self.bars[base] = (self.bars[base] & 0xffff_ffff) | ((value as u64) << 32);
            }
            return;
        }
        if value == 0xffff_ffff {
            self.bar_probe[idx] = true;
        } else {
            self.bar_probe[idx] = false;
            self.bars[idx] =
                (self.bars[idx] & 0xffff_ffff_0000_0000) | (value & 0xffff_f000) as u64;
        }
    }

    // -- BAR (MMIO) access ------------------------------------------

    /// Which BAR (0 or 2) and offset within it does `addr` hit,
    /// if the device's memory space is enabled? `None` when the
    /// address is not one of this device's programmed BARs.
    pub fn bar_hit(&self, addr: u64) -> Option<(usize, u64)> {
        if !self.memory_enabled() {
            return None;
        }
        for (idx, &size) in self.bar_sizes.iter().enumerate().step_by(2) {
            if size == 0 {
                continue;
            }
            let base = self.bars[idx];
            if base != 0 && addr >= base && addr < base + size {
                return Some((idx, addr - base));
            }
        }
        None
    }

    /// Read a 32-bit word from this device's BAR space at BAR
    /// `bar` offset `off`. Reading the ISR clears the device's
    /// interrupt status (virtio-pci spec) — the bus re-syncs
    /// the PLIC line after the read.
    pub fn bar_read_u32(&mut self, bar: usize, off: u64) -> u32 {
        match bar {
            0 => match off {
                0x0000..=0x003f => self.common_read_u32(off),
                0x1000..=0x1fff => 0, // notify region: write-only
                0x2000..=0x2003 => {
                    let v = self.mmio.interrupt_status;
                    // ISR read clears the interrupt status.
                    self.mmio.interrupt_status = 0;
                    v
                }
                0x3000.. => self.mmio.read_device_config(off - BAR0_DEVICE_OFF),
                _ => 0,
            },
            2 => match off {
                0x0000..=0x0fff => {
                    // MSI-X table: 16 bytes per vector.
                    let idx = (off / 16) as usize;
                    let within = off % 16;
                    if idx >= self.msix_table.len() {
                        return 0;
                    }
                    let e = self.msix_table[idx];
                    match within {
                        0 => e.addr as u32,
                        4 => (e.addr >> 32) as u32,
                        8 => e.data,
                        12 => e.masked as u32,
                        _ => 0,
                    }
                }
                0x1000..=0x1007 => {
                    // PBA: pending bits, one bit per vector.
                    if off == BAR2_MSIX_PBA_OFF {
                        self.msix_pending as u32
                    } else {
                        (self.msix_pending >> 32) as u32
                    }
                }
                _ => 0,
            },
            _ => 0,
        }
    }

    /// Write a 32-bit word to this device's BAR space. Returns
    /// `Some(queue)` when the write is a queue notify for that
    /// queue — the bus drains it after the write.
    pub fn bar_write_u32(&mut self, bar: usize, off: u64, value: u32) -> Option<u16> {
        match bar {
            0 => match off {
                0x0000..=0x003f => {
                    self.common_write_u32(off, value);
                    None
                }
                0x1000..=0x1fff => {
                    // Notify: the value is the queue index to
                    // notify (low 16 bits), at offset
                    // queue_notify_off * 4.
                    Some((value & 0xffff) as u16)
                }
                0x2000..=0x2003 => None, // ISR: read-only
                0x3000.. => {
                    self.mmio.write_device_config(off - BAR0_DEVICE_OFF, value);
                    None
                }
                _ => None,
            },
            2 => {
                if (0x0000..=0x0fff).contains(&off) {
                    // MSI-X table write: 16 bytes per vector.
                    let idx = (off / 16) as usize;
                    let within = off % 16;
                    if idx < self.msix_table.len() {
                        let e = &mut self.msix_table[idx];
                        match within {
                            0 => e.addr = (e.addr & 0xffff_ffff_0000_0000) | value as u64,
                            4 => e.addr = (e.addr & 0xffff_ffff) | ((value as u64) << 32),
                            8 => e.data = value,
                            12 => {
                                let was_masked = e.masked;
                                e.masked = value & 1 != 0;
                                if was_masked && !e.masked {
                                    // Unmasking a vector with a
                                    // pending bit delivers it on
                                    // the next interrupt sync.
                                    self.msix_pending &= !(1 << idx);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // PBA writes are ignored (pending bits clear on
                // delivery, not by guest write).
                None
            }
            _ => None,
        }
    }

    // -- virtio-pci common config -----------------------------------

    /// Read a 32-bit word of the common config (BAR0 + 0x0000).
    /// Unaligned u16/u8 accesses are composed by the bus from
    /// these u32 reads, exactly like the MMIO transport.
    fn common_read_u32(&mut self, off: u64) -> u32 {
        let m = &self.mmio;
        match off {
            0x00 => m.feature_sel,
            0x04 => {
                if m.feature_sel == 0 {
                    m.features as u32
                } else {
                    (m.features >> 32) as u32
                }
            }
            0x08 => m.driver_feature_sel,
            0x0c => {
                if m.driver_feature_sel == 0 {
                    m.driver_features as u32
                } else {
                    (m.driver_features >> 32) as u32
                }
            }
            0x10 => {
                // msix_config (low u16) + num_queues (high u16).
                ((m.queues.len() as u32) << 16) | self.config_vector as u32
            }
            0x14 => {
                // device_status (byte 0) + config_generation
                // (byte 1) + queue_select (bytes 2..3).
                (m.status & 0xff) | ((m.config_gen) << 8) | ((m.queue_sel) << 16)
            }
            0x18 => {
                // queue_size (low u16) + queue_msix_vector (high).
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                let vec = self
                    .queue_vectors
                    .get(m.queue_sel as usize)
                    .copied()
                    .unwrap_or(0xffff);
                ((vec as u32) << 16) | q.num as u32
            }
            0x1c => {
                // queue_enable (low u16) + queue_notify_off (high).
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                ((m.queue_sel) << 16) | q.ready as u32
            }
            0x20 => {
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                q.desc_addr as u32
            }
            0x24 => {
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                (q.desc_addr >> 32) as u32
            }
            0x28 => {
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                q.avail_addr as u32
            }
            0x2c => {
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                (q.avail_addr >> 32) as u32
            }
            0x30 => {
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                q.used_addr as u32
            }
            0x34 => {
                let q = &m.queues[m.queue_sel as usize % m.queues.len()];
                (q.used_addr >> 32) as u32
            }
            0x38 => 0, // queue_reset: write-only, reads 0
            _ => 0,
        }
    }

    /// Write a 32-bit word of the common config.
    fn common_write_u32(&mut self, off: u64, value: u32) {
        // The selected queue, resolved once (queue_select writes
        // below change it for later writes, not this one).
        let sel = self.mmio.queue_sel as usize;
        match off {
            0x00 => self.mmio.feature_sel = value,
            0x04 => {
                // device_feature is read-only; ignore.
            }
            0x08 => self.mmio.driver_feature_sel = value,
            0x0c => {
                if self.mmio.driver_feature_sel == 0 {
                    self.mmio.driver_features =
                        (self.mmio.driver_features & 0xffff_ffff_0000_0000) | value as u64;
                } else {
                    self.mmio.driver_features =
                        (self.mmio.driver_features & 0xffff_ffff) | ((value as u64) << 32);
                }
            }
            0x10 => {
                // Low u16: msix_config. High u16 (num_queues) is
                // read-only.
                self.config_vector = value as u16;
            }
            0x14 => {
                // Byte 0: device_status. A 0 write resets the
                // device (like the MMIO status write); any other
                // value is stored. Bytes 1..3 are read-only.
                let status = value & 0xff;
                if status == 0 {
                    self.mmio.reset();
                    self.queue_vectors = vec![0xffff; self.mmio.queues.len()];
                    self.config_vector = 0xffff;
                } else {
                    self.mmio.status = status;
                }
            }
            0x18 => {
                // Low u16: queue_size. High u16 (queue_msix_vector)
                // is written at 0x18 as the high half.
                if sel < self.mmio.queues.len() {
                    self.mmio.queues[sel].num = (value & 0xffff) as u16;
                }
                if sel < self.queue_vectors.len() {
                    self.queue_vectors[sel] = (value >> 16) as u16;
                }
            }
            0x1c => {
                // Low u16: queue_enable. High u16 (notify_off) is
                // read-only (it is the queue index itself).
                if sel < self.mmio.queues.len() {
                    self.mmio.queues[sel].ready = value & 0xffff != 0;
                }
            }
            0x20 | 0x24 | 0x28 | 0x2c | 0x30 | 0x34 => {
                if sel >= self.mmio.queues.len() {
                    return;
                }
                let q = &mut self.mmio.queues[sel];
                match off {
                    0x20 => q.desc_addr = (q.desc_addr & 0xffff_ffff_0000_0000) | value as u64,
                    0x24 => q.desc_addr = (q.desc_addr & 0xffff_ffff) | ((value as u64) << 32),
                    0x28 => q.avail_addr = (q.avail_addr & 0xffff_ffff_0000_0000) | value as u64,
                    0x2c => q.avail_addr = (q.avail_addr & 0xffff_ffff) | ((value as u64) << 32),
                    0x30 => q.used_addr = (q.used_addr & 0xffff_ffff_0000_0000) | value as u64,
                    _ => q.used_addr = (q.used_addr & 0xffff_ffff) | ((value as u64) << 32),
                }
            }
            0x38 => {
                // queue_reset: a 1 write resets the selected queue.
                if value & 1 != 0 && sel < self.mmio.queues.len() {
                    self.mmio.queues[sel] = crate::virtio::VirtQueue::new();
                    self.mmio.queues[sel].num = 256;
                }
            }
            _ => {}
        }
    }

    /// Drain this device's queues after a notify, like the MMIO
    /// path's `process_virtio_locked` does for a slot. Returns
    /// true when a queue completed (interrupt status set).
    pub fn drain_queues(&mut self, ram: &Ram) -> bool {
        match self.mmio.kind {
            VirtioDeviceKind::Block => process_blk_queue(ram, &mut self.mmio),
            VirtioDeviceKind::Net => process_net_queues(ram, &mut self.mmio),
            _ => {}
        }
        self.mmio.interrupt_status != 0
    }

    /// Inject a frame into this device's virtio-net RX path
    /// (net only; a no-op `false` for blk). Host-side entry
    /// point, mirroring `VirtioMmio::inject_net_frame`.
    pub fn inject_net_frame(&mut self, frame: Vec<u8>) -> bool {
        self.mmio.inject_net_frame(frame)
    }

    // -- snapshot ---------------------------------------------------

    pub fn snapshot(&self) -> PciDeviceSnapshot {
        PciDeviceSnapshot {
            slot: self.slot,
            device_id: self.device_id as u32,
            bars: self.bars,
            command: self.command,
            interrupt_line: self.interrupt_line,
            msi_enabled: self.msi_enabled,
            msi_addr: self.msi_addr,
            msi_data: self.msi_data,
            msi_mask: self.msi_mask,
            msi_pending: self.msi_pending,
            msix_enabled: self.msix_enabled,
            msix_table: self.msix_table.clone(),
            msix_pending: self.msix_pending,
            queue_vectors: self.queue_vectors.clone(),
            config_vector: self.config_vector,
            virtio: crate::snapshot::virtio_slot_snapshot(&self.mmio),
        }
    }

    pub fn restore(&mut self, snap: &PciDeviceSnapshot) {
        self.bars = snap.bars;
        self.bar_probe = [false; 6];
        self.command = snap.command;
        self.interrupt_line = snap.interrupt_line;
        self.msi_enabled = snap.msi_enabled;
        self.msi_addr = snap.msi_addr;
        self.msi_data = snap.msi_data;
        self.msi_mask = snap.msi_mask;
        self.msi_pending = snap.msi_pending;
        self.msix_enabled = snap.msix_enabled;
        self.msix_table = snap.msix_table.clone();
        self.msix_pending = snap.msix_pending;
        self.queue_vectors = snap.queue_vectors.clone();
        self.config_vector = snap.config_vector;
        crate::snapshot::restore_virtio_slot(&mut self.mmio, &snap.virtio);
    }
}

/// The PCI host bridge: bus 0, host bridge at device 0 and the
/// virtio-pci devices at devices 1 (net) and 2 (blk).
pub struct PciHost {
    pub devices: Vec<VirtioPci>,
    /// Host bridge command register (only stored; the bridge has
    /// no BARs and no interrupts).
    pub host_command: u16,
}

impl PciHost {
    pub fn new() -> Self {
        Self {
            devices: vec![
                VirtioPci::new(VirtioDeviceKind::Net),
                VirtioPci::new(VirtioDeviceKind::Block),
            ],
            host_command: 0,
        }
    }

    /// Load the disk image into the PCI blk device (device 2).
    /// The same image backs the MMIO blk slot too (see
    /// `SharedBus::load_disk`); the two controllers share one
    /// disk, they do not each get a copy.
    pub fn load_disk(&mut self, image: Vec<u8>) {
        if let Some(blk) = &mut self.devices[1].mmio.blk {
            blk.set_disk(image);
        }
    }

    /// Decode an ECAM address to (bus, device, function, register
    /// offset). ECAM layout: bus << 20 | device << 15 |
    /// function << 12 | offset.
    pub fn ecam_decode(addr: u64) -> Option<(u32, u32, u32, u64)> {
        if !(PCI_ECAM_BASE..PCI_ECAM_BASE + PCI_ECAM_SIZE).contains(&addr) {
            return None;
        }
        let off = addr - PCI_ECAM_BASE;
        Some((
            ((off >> 20) & 0xff) as u32,
            ((off >> 15) & 0x1f) as u32,
            ((off >> 12) & 0x7) as u32,
            off & 0xfff,
        ))
    }

    /// Read a 32-bit config word via ECAM. Unpopulated
    /// bus/device/function reads as 0xffffffff.
    pub fn config_read_u32(&mut self, addr: u64) -> u32 {
        let Some((bus, dev, func, off)) = Self::ecam_decode(addr) else {
            return 0xffff_ffff;
        };
        if bus != 0 || func != 0 {
            return 0xffff_ffff;
        }
        match dev {
            0 => self.host_config_read_u32(off),
            1 | 2 => {
                let idx = (dev - 1) as usize;
                self.devices[idx].config_read_u32(off)
            }
            _ => 0xffff_ffff,
        }
    }

    /// Write a 32-bit config word via ECAM. Unpopulated
    /// bus/device/function writes are ignored.
    pub fn config_write_u32(&mut self, addr: u64, value: u32) {
        let Some((bus, dev, func, off)) = Self::ecam_decode(addr) else {
            return;
        };
        if bus != 0 || func != 0 {
            return;
        }
        match dev {
            0 => {
                if off == 0x04 {
                    self.host_command = (value & 0x407) as u16;
                }
            }
            1 | 2 => {
                let idx = (dev - 1) as usize;
                self.devices[idx].config_write_u32(off, value);
            }
            _ => {}
        }
    }

    /// Host bridge config space: vendor 0x1b36, device 0x0008,
    /// class 0x060000, no BARs, no capabilities, no interrupt pin.
    fn host_config_read_u32(&self, offset: u64) -> u32 {
        match offset {
            0x00 => ((PCI_DEVICE_HOST_BRIDGE as u32) << 16) | PCI_VENDOR_QEMU as u32,
            0x04 => self.host_command as u32, // status 0: no cap list
            0x08 => (0x0006_0000 << 8) | 0x01, // class host bridge, rev 1
            0x0c => 0x00,
            0x2c => ((0x0008u32) << 16) | PCI_VENDOR_QEMU as u32,
            _ => 0,
        }
    }

    /// Find the virtio-pci device (index into `devices`) whose
    /// programmed BAR contains `addr`, if memory space is enabled.
    pub fn bar_hit(&self, addr: u64) -> Option<(usize, usize, u64)> {
        for (i, dev) in self.devices.iter().enumerate() {
            if let Some((bar, off)) = dev.bar_hit(addr) {
                return Some((i, bar, off));
            }
        }
        None
    }

    /// Read a 32-bit word from a PCI BAR at `addr`.
    pub fn bar_read_u32(&mut self, addr: u64) -> Option<u32> {
        let (i, bar, off) = self.bar_hit(addr)?;
        Some(self.devices[i].bar_read_u32(bar, off))
    }

    /// Write a 32-bit word to a PCI BAR at `addr`. Returns the
    /// (device index, queue) notified, if this was a notify.
    pub fn bar_write_u32(&mut self, addr: u64, value: u32) -> Option<(usize, u16)> {
        let (i, bar, off) = self.bar_hit(addr)?;
        self.devices[i]
            .bar_write_u32(bar, off, value)
            .map(|q| (i, q))
    }

    /// Snapshot all PCI devices (format version 5).
    pub fn snapshot(&self) -> Vec<PciDeviceSnapshot> {
        self.devices.iter().map(|d| d.snapshot()).collect()
    }

    /// Restore all PCI devices from a version-5 snapshot. The
    /// device order is fixed by construction, so a length or
    /// slot mismatch is a corrupt file.
    pub fn restore(&mut self, snaps: &[PciDeviceSnapshot]) -> Result<(), String> {
        if snaps.len() != self.devices.len() {
            return Err(format!(
                "PCI snapshot has {} devices, this machine has {}",
                snaps.len(),
                self.devices.len()
            ));
        }
        for (dev, snap) in self.devices.iter_mut().zip(snaps.iter()) {
            if snap.slot != dev.slot {
                return Err(format!(
                    "PCI snapshot device slot {} does not match this machine's slot {}",
                    snap.slot, dev.slot
                ));
            }
            dev.restore(snap);
        }
        Ok(())
    }
}

impl Default for PciHost {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::VirtioDeviceKind;

    /// Program BAR0/BAR2 the way a guest (or Linux) would: size
    /// probe, then write the addresses in the high MMIO window.
    fn program_bars(dev: &mut VirtioPci) {
        dev.config_write_u32(0x10, 0xffff_ffff);
        assert_eq!(dev.config_read_u32(0x10) & 0xffff_f000, 0xffff_c000);
        dev.config_write_u32(0x10, (PCI_MMIO64_BASE + 0x1000) as u32);
        dev.config_write_u32(0x14, (PCI_MMIO64_BASE >> 32) as u32);
        dev.config_write_u32(0x18, 0xffff_ffff);
        dev.config_write_u32(0x18, (PCI_MMIO64_BASE + 0x20000) as u32);
        dev.config_write_u32(0x1c, (PCI_MMIO64_BASE >> 32) as u32);
        dev.config_write_u32(0x04, 0x2); // memory space enable
    }

    #[test]
    fn ecam_enumerates_host_bridge_and_virtio_devices() {
        let mut host = PciHost::new();
        // Host bridge at bus 0 dev 0.
        let base = PCI_ECAM_BASE;
        assert_eq!(host.config_read_u32(base), 0x0008_1b36);
        // Net at dev 1, blk at dev 2 (transitional ids).
        assert_eq!(host.config_read_u32(base + (1 << 15)), 0x1001_1af4);
        assert_eq!(host.config_read_u32(base + (2 << 15)), 0x1002_1af4);
        // Nothing at dev 3, bus 1, or function 1: all-ones.
        assert_eq!(host.config_read_u32(base + (3 << 15)), 0xffff_ffff);
        assert_eq!(host.config_read_u32(base + (1 << 20)), 0xffff_ffff);
        assert_eq!(
            host.config_read_u32(base + (1 << 15) + (1 << 12)),
            0xffff_ffff
        );
        // Class codes and capability pointer.
        assert_eq!(
            host.config_read_u32(base + (1 << 15) + 0x08) >> 8,
            0x0002_0000
        );
        assert_eq!(
            host.config_read_u32(base + (2 << 15) + 0x08) >> 8,
            0x0001_0000
        );
        assert_eq!(
            host.config_read_u32(base + (1 << 15) + 0x34),
            CAP_COMMON as u32
        );
        // Host bridge has no capability list.
        assert_eq!(host.config_read_u32(base + 0x04) >> 16 & 0x10, 0);
    }

    #[test]
    fn bar_size_probe_and_programming() {
        let mut dev = VirtioPci::new(VirtioDeviceKind::Net);
        // Unprogrammed BARs read 0 and do not decode.
        assert_eq!(dev.config_read_u32(0x10), 0);
        assert_eq!(dev.bar_hit(PCI_MMIO64_BASE + 0x1000), None);
        program_bars(&mut dev);
        assert_eq!(dev.bars[0], PCI_MMIO64_BASE + 0x1000);
        assert_eq!(dev.bars[2], PCI_MMIO64_BASE + 0x20000);
        assert_eq!(dev.bar_hit(PCI_MMIO64_BASE + 0x1000), Some((0, 0)));
        assert_eq!(
            dev.bar_hit(PCI_MMIO64_BASE + 0x20000 + 0x100),
            Some((2, 0x100))
        );
        // Memory space disabled: no BAR decodes.
        dev.config_write_u32(0x04, 0x0);
        assert_eq!(dev.bar_hit(PCI_MMIO64_BASE + 0x1000), None);
    }

    #[test]
    fn virtio_pci_common_config_negotiates_features() {
        let mut dev = VirtioPci::new(VirtioDeviceKind::Net);
        program_bars(&mut dev);
        let base = PCI_MMIO64_BASE + 0x1000;
        // device_feature_select 0 -> features low (MAC | STATUS).
        assert_eq!(dev.bar_read_u32(0, 0x04), 0x1_0020);
        // Select high features: VERSION_1 is bit 32.
        dev.bar_write_u32(0, 0x00, 1);
        assert_eq!(dev.bar_read_u32(0, 0x04), 1);
        // Driver negotiates VERSION_1.
        dev.bar_write_u32(0, 0x08, 1);
        dev.bar_write_u32(0, 0x0c, 1);
        assert_eq!(dev.mmio.driver_features & (1 << 32), 1 << 32);
        // num_queues = 2, config vector starts unassigned.
        assert_eq!(dev.bar_read_u32(0, 0x10) >> 16, 2);
        assert_eq!(dev.bar_read_u32(0, 0x10) & 0xffff, 0xffff);
        // Device config: MAC at 0x3000 (52:54:00:12:34:56).
        assert_eq!(dev.bar_read_u32(0, 0x3000), 0x1200_5452);
        assert_eq!(dev.bar_read_u32(0, 0x3004), 0x0001_5634);
        // Status: write FEATURES_OK (0x08) then DRIVER_OK (0x04).
        dev.bar_write_u32(0, 0x14, 0x08);
        assert_eq!(dev.mmio.status, 0x08);
        dev.bar_write_u32(0, 0x14, 0x0c);
        assert_eq!(dev.mmio.status, 0x0c);
        // Reset via status 0.
        dev.bar_write_u32(0, 0x14, 0x00);
        assert_eq!(dev.mmio.status, 0);
        let _ = base;
    }

    #[test]
    fn msi_and_msix_masking_honoured() {
        let mut dev = VirtioPci::new(VirtioDeviceKind::Net);
        program_bars(&mut dev);
        // No interrupt without completion.
        assert!(!dev.interrupt_active());
        dev.mmio.interrupt_status = 1;
        // INTx by default.
        assert!(dev.interrupt_active());
        // INTx disable (command bit 10) suppresses it.
        dev.config_write_u32(0x04, 0x402);
        assert!(!dev.interrupt_active());
        dev.config_write_u32(0x04, 0x2);
        assert!(dev.interrupt_active());
        // Enable MSI, mask it: pending, not delivered.
        dev.config_write_u32(0x88, 1);
        dev.config_write_u32(0x98, 1);
        assert!(!dev.interrupt_active());
        assert_eq!(dev.msi_pending, 1);
        // Unmask: delivers.
        dev.config_write_u32(0x98, 0);
        assert!(dev.interrupt_active());
        assert_eq!(dev.msi_pending, 0);
        // MSI-X: enable, mask vector 0 in the table.
        dev.config_write_u32(0x88, 0); // MSI off
        dev.config_write_u32(0xa0, 1 << 15);
        // Assign queue 0 to MSI-X vector 0 first (queue_select
        // defaults to 0; keep the queue size, set the vector in
        // the high half of 0x18) — with no vector assigned the
        // queue completion has nowhere to go and no pending bit
        // is ever set.
        let qsz = dev.bar_read_u32(0, 0x18);
        dev.bar_write_u32(0, 0x18, qsz & 0xffff);
        dev.bar_write_u32(2, 12, 1); // table entry 0, vector control = masked
        assert!(!dev.interrupt_active());
        assert_eq!(dev.msix_pending, 1);
        dev.bar_write_u32(2, 12, 0); // unmask
        assert!(dev.interrupt_active());
        assert_eq!(dev.msix_pending, 0);
    }

    #[test]
    fn snapshot_restore_preserves_bars_and_msi_state() {
        let mut host = PciHost::new();
        // Program the net device, enable MSI, set an interrupt.
        program_bars(&mut host.devices[0]);
        let net = &mut host.devices[0];
        net.config_write_u32(0x88, 1);
        net.config_write_u32(0x98, 1);
        net.mmio.interrupt_status = 1;
        net.mmio.status = 0x0c;
        let snaps = host.snapshot();
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].slot, 1);
        assert_eq!(snaps[1].slot, 2);
        // Restore into a fresh host: BARs, command, MSI state
        // and the virtio status all come back.
        let mut fresh = PciHost::new();
        fresh.restore(&snaps).expect("pci snapshot restores");
        let net = &fresh.devices[0];
        assert_eq!(net.bars[0], PCI_MMIO64_BASE + 0x1000);
        assert_eq!(net.command, 0x2);
        assert!(net.msi_enabled);
        assert_eq!(net.msi_mask, 1);
        assert_eq!(net.mmio.interrupt_status, 1);
        assert_eq!(net.mmio.status, 0x0c);
        // A mismatched snapshot is an error, not silent state.
        let mut bad = snaps.clone();
        bad.truncate(1);
        assert!(fresh.restore(&bad).is_err());
    }

    #[test]
    fn isr_read_clears_interrupt_status() {
        let mut dev = VirtioPci::new(VirtioDeviceKind::Net);
        program_bars(&mut dev);
        dev.mmio.interrupt_status = 1;
        assert_eq!(dev.bar_read_u32(0, 0x2000), 1);
        assert_eq!(dev.mmio.interrupt_status, 0);
        assert_eq!(dev.bar_read_u32(0, 0x2000), 0);
    }
}
