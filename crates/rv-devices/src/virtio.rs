//! Virtio-MMIO transport + devices (blk, gpu 2D, input, net, rng).
//!
//! Ported from the proven core's `devices.rs`: split virtqueue
//! (descriptor table, avail ring, used ring) shared by all five
//! devices. The transport is dual-mode, like QEMU's virtio-mmio:
//! legacy (version 1) by default — queues programmed with
//! QueueNum/QueueAlign/QueuePFN, one contiguous block per queue —
//! and modern (version 2) via `VirtioMmio::new_modern` — queues
//! programmed with Desc/Avail/Used + QueueReady, `VERSION_1`
//! offered. Slots at 0x1000_1000 + slot*0x1000: slot 0 =
//! virtio-blk (device 2), slot 1 = virtio-gpu (device 16),
//! slot 2 = virtio-input (device 18), slot 3 = virtio-net
//! (device 1), slot 4 = virtio-rng (device 4).
//!
//! Virtio-net (Stage 5) has two queues: RX (queue 0) and TX
//! (queue 1). Its default backend is a slirp-style gateway
//! peer: it answers ARP requests for 10.0.2.2 and ICMP echo
//! requests to 10.0.2.2, and drops everything else — the
//! QEMU user-networking behaviour the guest's net self-test
//! pings against. `--net-backend loopback` selects the old
//! behaviour instead: every transmitted frame is delivered
//! back to the guest on RX, byte-identical. That makes the
//! device fully testable at the virtqueue level (feature
//! negotiation, TX/RX, MAC, link status) without any host
//! network access — and it is also the limit: there is no IP
//! connectivity beyond the gateway peer, no DHCP, no DNS, no
//! NAT to the outside. The backend never bridges to the host
//! LAN: no tap/tun, no raw socket, no host interface is ever
//! opened.
//!
//! Virtio-rng (Stage 5) has one queue (queue 0). The guest
//! posts writable buffers; the device fills them with host
//! entropy from `/dev/urandom` and completes them. There is
//! no `--deterministic` flag in the CLI, so production fills
//! are always host entropy; a test-only seed
//! (`VirtioMmio::set_rng_test_seed`) makes fills deterministic
//! for unit tests only.
//
//! The register map is QEMU's (spec §4.2.2): Magic 0x000, Version
//! 0x004, DeviceID 0x008, VendorID 0x00c, DeviceFeatures 0x010,
//! DeviceFeaturesSel 0x014, DriverFeatures 0x020,
//! DriverFeaturesSel 0x024, GuestPageSize 0x028 (legacy),
//! QueueSel 0x030, QueueNumMax 0x034, QueueNum 0x038, QueueAlign
//! 0x03c (legacy), QueuePFN 0x040 (legacy), QueueReady 0x044
//! (modern), QueueNotify 0x050, InterruptStatus 0x060,
//! InterruptACK 0x064, Status 0x070, QueueDescLow/High
//! 0x080/0x084, QueueDriverLow/High 0x090/0x094,
//! QueueDeviceLow/High 0x0a0/0x0a4, ConfigGeneration 0x0fc,
//! Config 0x100+.
//!
//! Virtio-gpu implements the 2D command set only (GET_DISPLAY_INFO,
//! RESOURCE_CREATE_2D, ATTACH/DETACH_BACKING, SET_SCANOUT,
//! TRANSFER_TO_HOST_2D, RESOURCE_FLUSH, RESOURCE_UNREF). 3D/context
//! commands return VIRTIO_GPU_RESP_ERR_UNSPEC.
//!
//! Virtio-blk implements read (T_IN), write (T_OUT) and flush,
//! 512-byte sectors, backed by a disk image held in host memory.
//!
//! The queue processors operate on guest RAM through [`Ram`]
//! (lock-free atomic RAM); guest addresses in descriptors are
//! physical addresses into that RAM. Queue data is copied in/out
//! through `Ram::read_slice` / `write_slice` — no borrowed slice
//! of RAM is ever held, so the device lock is never held across a
//! RAM access and hart threads never block on a queue drain.

use std::collections::HashMap;
use std::collections::VecDeque;

use crate::bus::Ram;

// ---------------------------------------------------------------------------
// Split virtqueue helpers (operate on guest RAM through [`Ram`])
// ---------------------------------------------------------------------------

pub const VIRTQ_DESC_F_NEXT: u16 = 1;
pub const VIRTQ_DESC_F_WRITE: u16 = 2;

#[derive(Debug, Clone)]
pub struct Desc {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

/// Read one 16-byte descriptor from the table at `table + idx*16`.
/// RAM is the lock-free atomic RAM now, so the fields are read one
/// at a time (a torn read of a descriptor the guest is rewriting
/// concurrently is possible in principle; the guest only writes a
/// descriptor before publishing it in the avail ring, so a torn
/// read cannot name a buffer the device then acts on — the avail
/// index is the publication point).
fn read_desc(ram: &Ram, table: u64, idx: u16) -> Option<Desc> {
    let base = table.checked_add(idx as u64 * 16)?;
    let addr = ram.read_u64(base)?;
    let len = ram.read_u32(base + 8)?;
    let flags = ram.read_u16(base + 12)?;
    let next = ram.read_u16(base + 14)?;
    Some(Desc {
        addr,
        len,
        flags,
        next,
    })
}

/// Read a whole descriptor chain starting at `head`. Returns the list of
/// (guest physical address, length, writable) buffers.
pub fn read_chain(ram: &Ram, table: u64, head: u16) -> Option<Vec<(u64, u32, bool)>> {
    let mut out = Vec::new();
    let mut idx = head;
    for _ in 0..64 {
        let d = read_desc(ram, table, idx)?;
        out.push((d.addr, d.len, d.flags & VIRTQ_DESC_F_WRITE != 0));
        if d.flags & VIRTQ_DESC_F_NEXT == 0 {
            return Some(out);
        }
        idx = d.next;
    }
    None
}

/// Offset of the used ring inside a legacy queue block: the first
/// 4096-byte boundary after the descriptor table (`queue_size` ×
/// 16 bytes) and the avail ring (4 + `queue_size` × 2 + 2 bytes).
/// The legacy queue layout (one contiguous block per queue) puts
/// the descriptor table at +0, the avail ring right after it, and
/// the used ring here. Same formula as RustOS's
/// `legacy_used_offset` — the device and the driver must derive
/// the same address from the block's PFN.
pub const fn legacy_used_offset(queue_size: u16) -> usize {
    let desc = queue_size as usize * 16;
    let avail = 4 + queue_size as usize * 2 + 2;
    (desc + avail).div_ceil(4096) * 4096
}

/// A single split virtqueue (host side).
#[derive(Debug, Clone)]
pub struct VirtQueue {
    pub num: u16,
    pub ready: bool,
    pub desc_addr: u64,
    pub avail_addr: u64,
    pub used_addr: u64,
    /// Legacy queue alignment (QueueAlign register, default 4096).
    pub align: u32,
    pub last_avail_idx: u16,
    pub used_idx: u16,
}

impl Default for VirtQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtQueue {
    pub fn new() -> Self {
        Self {
            num: 256,
            ready: false,
            desc_addr: 0,
            avail_addr: 0,
            used_addr: 0,
            align: 4096,
            last_avail_idx: 0,
            used_idx: 0,
        }
    }

    pub fn avail_idx(&self, ram: &Ram) -> Option<u16> {
        ram.read_u16(self.avail_addr.checked_add(2)?)
    }

    pub fn avail_head(&self, ram: &Ram, index: u16) -> Option<u16> {
        let at = self
            .avail_addr
            .checked_add(4 + (index as u64 % self.num as u64) * 2)?;
        ram.read_u16(at)
    }

    pub fn push_used(&mut self, ram: &Ram, id: u32, len: u32) {
        let slot = 4 + (self.used_idx as u64 % self.num as u64) * 8;
        let Some(base) = self.used_addr.checked_add(slot) else {
            return;
        };
        if !ram.write_u32(base, id) || !ram.write_u32(base + 4, len) {
            return;
        }
        self.used_idx = self.used_idx.wrapping_add(1);
        ram.write_u16(self.used_addr.checked_add(2).unwrap_or(0), self.used_idx);
    }
}

// ---------------------------------------------------------------------------
// Virtio-MMIO transport
// ---------------------------------------------------------------------------

pub const VIRTIO_MAGIC: u32 = 0x7472_6976; // "virt"
/// Legacy transport version (virtio 0.9 queue layout).
pub const VIRTIO_VERSION_LEGACY: u32 = 1;
/// Modern transport version (virtio 1.x).
pub const VIRTIO_VERSION_MODERN: u32 = 2;
/// Feature bit 32: the device speaks the modern (1.x) transport.
/// A modern-mode device MUST offer it; a legacy device never does.
pub const VIRTIO_F_VERSION_1: u64 = 1 << 32;
/// virtio-blk feature bit 9: the device supports FLUSH requests.
pub const VIRTIO_BLK_F_FLUSH: u64 = 1 << 9;
/// virtio-net feature bit 5: the device has a MAC address in config.
pub const VIRTIO_NET_F_MAC: u64 = 1 << 5;
/// virtio-net feature bit 16: the device has a link-status field in config.
pub const VIRTIO_NET_F_STATUS: u64 = 1 << 16;
/// virtio-net config status bit 0: the link is up.
pub const VIRTIO_NET_S_LINK_UP: u16 = 1;
/// virtio-net default MAC: the QEMU OUI (52:54:00) with a fixed
/// locally-chosen tail. Fixed, not random, so a guest sees the
/// same MAC on every boot and `--stats` runs are reproducible.
pub const VIRTIO_NET_DEFAULT_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
/// The gateway peer's MAC (the slirp gateway's address in
/// QEMU user networking; RustOS's sim uses the same value).
pub const VIRTIO_NET_GATEWAY_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x57];
/// The gateway peer's IPv4 address: 10.0.2.2, QEMU
/// user-networking's default gateway — the only address
/// RustOS's net self-test pings.
pub const VIRTIO_NET_GATEWAY_IP: [u8; 4] = [10, 0, 2, 2];
/// virtio-net MTU advertised in config (Ethernet default).
pub const VIRTIO_NET_MTU: u16 = 1500;
/// virtio-net header size (spec §5.1.6): 10 bytes legacy, 12 bytes
/// modern (the extra `num_buffers` u16). The guest's header size
/// follows the negotiated transport, not the device's default.
pub const VIRTIO_NET_HDR_LEGACY: usize = 10;
pub const VIRTIO_NET_HDR_MODERN: usize = 12;
/// Largest queue size the device offers (QueueNumMax).
pub const VIRTIO_QUEUE_NUM_MAX: u16 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtioDeviceKind {
    Block,
    Gpu,
    Input,
    Net,
    Rng,
    Unused,
}

pub struct VirtioMmio {
    pub kind: VirtioDeviceKind,
    pub device_id: u32,
    /// True for the legacy transport (version 1): queues are
    /// programmed with QueueNum/QueueAlign/QueuePFN and the
    /// device reports version 1, like QEMU on Joel's box. False
    /// for the modern transport (version 2): queues are
    /// programmed with Desc/Avail/Used + QueueReady, and the
    /// device offers `VIRTIO_F_VERSION_1`.
    pub legacy: bool,
    /// `ctz32` of the last GuestPageSize write (legacy only): the
    /// device turns a QueuePFN into a queue address as
    /// PFN << guest_page_shift. 0 until the guest writes
    /// GuestPageSize, and reset to 0 by a device reset — QEMU's
    /// behaviour (a guest that never writes it gets its queues
    /// at the raw PFN).
    pub guest_page_shift: u32,
    /// The last GuestPageSize value written (legacy only), read
    /// back at 0x028; 0 until the guest writes it.
    pub guest_page_size: u32,
    pub features: u64,
    pub driver_features: u64,
    pub feature_sel: u32,
    pub driver_feature_sel: u32,
    pub queue_sel: u32,
    pub queues: Vec<VirtQueue>,
    pub status: u32,
    pub interrupt_status: u32,
    pub config_gen: u32,
    /// Device-specific state, owned by the transport.
    pub blk: Option<VirtioBlkState>,
    pub gpu: Option<VirtioGpuState>,
    pub input: Option<VirtioInputState>,
    pub net: Option<VirtioNetState>,
    pub rng: Option<VirtioRngState>,
}

impl VirtioMmio {
    /// A legacy (version 1) device — the default, matching QEMU
    /// on Joel's box (version 1 on every slot) and therefore the
    /// transport RustOS's drivers take on real hardware.
    pub fn new(kind: VirtioDeviceKind) -> Self {
        Self::new_mode(kind, true)
    }

    /// A modern (version 2) device, offering `VIRTIO_F_VERSION_1`.
    pub fn new_modern(kind: VirtioDeviceKind) -> Self {
        Self::new_mode(kind, false)
    }

    fn new_mode(kind: VirtioDeviceKind, legacy: bool) -> Self {
        let (device_id, features) = match kind {
            // Legacy blk offers FLUSH; modern blk offers FLUSH
            // plus VERSION_1. Gpu/input offer VERSION_1 only in
            // modern mode (no device-specific features either way).
            VirtioDeviceKind::Block => (
                2,
                if legacy {
                    VIRTIO_BLK_F_FLUSH
                } else {
                    VIRTIO_BLK_F_FLUSH | VIRTIO_F_VERSION_1
                },
            ),
            VirtioDeviceKind::Gpu => (16, if legacy { 0 } else { VIRTIO_F_VERSION_1 }),
            VirtioDeviceKind::Input => (18, if legacy { 0 } else { VIRTIO_F_VERSION_1 }),
            // Net offers MAC + STATUS either way (the guest reads
            // the MAC from config and the link bit from status);
            // no checksum / TSO / multiqueue offload is claimed,
            // because neither backend does any of it.
            // Rng offers no device-specific features.
            VirtioDeviceKind::Net => (
                1,
                if legacy {
                    VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS
                } else {
                    VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS | VIRTIO_F_VERSION_1
                },
            ),
            VirtioDeviceKind::Rng => (4, if legacy { 0 } else { VIRTIO_F_VERSION_1 }),
            VirtioDeviceKind::Unused => (0, 0),
        };
        Self {
            kind,
            device_id,
            legacy,
            guest_page_shift: 0,
            guest_page_size: 0,
            features,
            driver_features: 0,
            feature_sel: 0,
            driver_feature_sel: 0,
            queue_sel: 0,
            queues: vec![VirtQueue::new(), VirtQueue::new()],
            status: 0,
            interrupt_status: 0,
            config_gen: 0,
            blk: if kind == VirtioDeviceKind::Block {
                Some(VirtioBlkState::default())
            } else {
                None
            },
            gpu: if kind == VirtioDeviceKind::Gpu {
                Some(VirtioGpuState::new())
            } else {
                None
            },
            input: if kind == VirtioDeviceKind::Input {
                Some(VirtioInputState::default())
            } else {
                None
            },
            net: if kind == VirtioDeviceKind::Net {
                Some(VirtioNetState::default())
            } else {
                None
            },
            rng: if kind == VirtioDeviceKind::Rng {
                Some(VirtioRngState::default())
            } else {
                None
            },
        }
    }

    /// Header size of a virtio-net packet buffer for this device:
    /// 12 bytes once the guest negotiated `VIRTIO_F_VERSION_1`,
    /// 10 bytes on the legacy transport. Used by the net queue
    /// processors to strip / prepend the header.
    pub fn net_hdr_len(&self) -> usize {
        if self.driver_features & VIRTIO_F_VERSION_1 != 0 {
            VIRTIO_NET_HDR_MODERN
        } else {
            VIRTIO_NET_HDR_LEGACY
        }
    }

    /// Test-only: make virtio-rng fills deterministic (xorshift
    /// stream from `seed`) instead of host entropy. Production
    /// never calls this — there is no CLI flag for it, and the
    /// guest must get real host entropy.
    pub fn set_rng_test_seed(&mut self, seed: u64) {
        if let Some(r) = &mut self.rng {
            r.test_seed = Some(seed);
        }
    }

    /// Host-side injection of a frame into the virtio-net RX
    /// path: the frame is queued in `pending_rx` and delivered
    /// the next time the RX queue is drained (a host RX pump or
    /// the next queue notify). This is the seam a future
    /// userspace-NAT backend calls; today only tests and the
    /// loopback TX path use it. Returns false when this is not
    /// a net device.
    pub fn inject_net_frame(&mut self, frame: Vec<u8>) -> bool {
        if let Some(n) = &mut self.net {
            n.pending_rx.push_back(frame);
            true
        } else {
            false
        }
    }

    pub fn reset(&mut self) {
        let kind = self.kind;
        let legacy = self.legacy;
        // A device reset clears negotiated state, not the backend:
        // the block device keeps its disk image across a reset
        // (QEMU keeps the drive attached). Without this, the
        // guest's init reset — the first step of every driver's
        // bring-up — would unmount the disk it is about to use
        // (capacity back to 0, every read OutOfRange).
        let disk = self.blk.take().map(|b| (b.disk, b.capacity_sectors));
        // The net device likewise keeps its backend across a
        // reset: the MAC, the backend selection, and any frames
        // queued for delivery. The guest's init reset must not
        // change the address the stack already learned, and a
        // reply queued while the guest was resetting is still a
        // frame the guest is owed.
        let net = self.net.take();
        // The guest page shift/size are TRANSPORT state, not
        // device state: QEMU's soft reset (the Status=0 path,
        // `virtio_mmio_soft_reset`) leaves them alone — only a
        // full system reset clears them. Linux writes
        // GuestPageSize in `virtio_mmio_probe`, BEFORE the reset
        // in `register_virtio_device`, and never writes it again;
        // wiping the shift here made QueuePFN land at `PFN << 0`
        // and the queues never got processed, so Linux 7.4's
        // superblock read timed out with EIO (round 8).
        let (page_shift, page_size) = (self.guest_page_shift, self.guest_page_size);
        *self = Self::new_mode(kind, legacy);
        self.guest_page_shift = page_shift;
        self.guest_page_size = page_size;
        if let (Some(blk), Some((image, sectors))) = (&mut self.blk, disk) {
            blk.disk = image;
            blk.capacity_sectors = sectors;
        }
        if let Some(net) = net {
            self.net = Some(net);
        }
    }

    fn queue(&mut self) -> &mut VirtQueue {
        let idx = self.queue_sel as usize;
        if idx >= self.queues.len() {
            self.queues.resize_with(idx + 1, VirtQueue::new);
        }
        &mut self.queues[idx]
    }

    pub fn read(&mut self, offset: u64) -> u32 {
        match offset {
            0x000 => VIRTIO_MAGIC,
            0x004 => {
                if self.legacy {
                    VIRTIO_VERSION_LEGACY
                } else {
                    VIRTIO_VERSION_MODERN
                }
            }
            0x008 => self.device_id,
            0x00c => 0x554d, // "UM" vendor
            0x010 => {
                if self.feature_sel == 0 {
                    self.features as u32
                } else {
                    (self.features >> 32) as u32
                }
            }
            // Legacy-only registers: read back what the guest wrote
            // (0 / the default until then).
            0x028 => self.guest_page_size,
            0x034 => VIRTIO_QUEUE_NUM_MAX as u32,
            0x038 => self.queue().num as u32,
            0x03c => self.queue().align,
            0x044 => self.queue().ready as u32,
            0x060 => self.interrupt_status,
            0x070 => self.status,
            0x0fc => self.config_gen,
            0x100.. => self.read_config(offset - 0x100),
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u64, value: u32) {
        match offset {
            0x014 => self.feature_sel = value,
            0x020 => {
                if self.driver_feature_sel == 0 {
                    self.driver_features =
                        (self.driver_features & 0xffff_ffff_0000_0000) | value as u64;
                } else {
                    self.driver_features =
                        (self.driver_features & 0xffff_ffff) | ((value as u64) << 32);
                }
            }
            0x024 => self.driver_feature_sel = value,
            0x028 => {
                // GuestPageSize (legacy only): the shift the device
                // applies to a QueuePFN. A 0 write leaves the shift
                // at 0 (QEMU's ctz32(0) is 32, but no guest writes
                // 0 — and a shift of 32 would place every queue
                // out of reach).
                self.guest_page_size = value;
                if value != 0 {
                    self.guest_page_shift = value.trailing_zeros();
                }
            }
            0x030 => self.queue_sel = value,
            0x038 => self.queue().num = value as u16,
            0x03c => self.queue().align = value,
            0x040 => {
                // QueuePFN (legacy only): program the selected
                // queue from one contiguous block — the descriptor
                // table at the block, the avail ring right after
                // it, the used ring at the first 4096-byte
                // boundary after the avail ring — and activate
                // the queue. There is no QueueReady in legacy
                // mode; this write is the activation.
                if self.legacy {
                    let shift = self.guest_page_shift;
                    let q = self.queue();
                    let base = (value as u64) << shift;
                    let num = q.num;
                    q.desc_addr = base;
                    q.avail_addr = base + (num as u64) * 16;
                    q.used_addr = base + legacy_used_offset(num) as u64;
                    q.ready = true;
                }
            }
            0x044 => {
                // QueueReady (modern only): a legacy guest's
                // write here is ignored — its queues activate
                // through QueuePFN.
                if !self.legacy {
                    self.queue().ready = value != 0;
                }
            }
            0x050 => {
                // QueueNotify: the bus drains the queue after this
                // write (see `SystemBus::write_u32_mmio`). Nothing
                // to record here.
            }
            0x064 => self.interrupt_status &= !value,
            0x070 => {
                if value == 0 {
                    self.reset();
                } else {
                    self.status = value;
                }
            }
            0x080 => {
                let q = self.queue();
                q.desc_addr = (q.desc_addr & 0xffff_ffff_0000_0000) | value as u64;
            }
            0x084 => {
                let q = self.queue();
                q.desc_addr = (q.desc_addr & 0xffff_ffff) | ((value as u64) << 32);
            }
            0x090 => {
                let q = self.queue();
                q.avail_addr = (q.avail_addr & 0xffff_ffff_0000_0000) | value as u64;
            }
            0x094 => {
                let q = self.queue();
                q.avail_addr = (q.avail_addr & 0xffff_ffff) | ((value as u64) << 32);
            }
            0x0a0 => {
                let q = self.queue();
                q.used_addr = (q.used_addr & 0xffff_ffff_0000_0000) | value as u64;
            }
            0x0a4 => {
                let q = self.queue();
                q.used_addr = (q.used_addr & 0xffff_ffff) | ((value as u64) << 32);
            }
            0x100.. => self.write_config(offset - 0x100, value),
            _ => {}
        }
    }

    /// Device-specific config read, for the virtio-pci transport
    /// (its device-config capability maps here, at BAR0 + 0x3000).
    /// The MMIO transport uses the same function through its
    /// own `read` at 0x100+.
    pub fn read_device_config(&self, offset: u64) -> u32 {
        self.read_config(offset)
    }

    /// Device-specific config write, for the virtio-pci transport.
    pub fn write_device_config(&mut self, offset: u64, value: u32) {
        self.write_config(offset, value);
    }

    fn read_config(&self, offset: u64) -> u32 {
        match self.kind {
            VirtioDeviceKind::Block => {
                if let Some(b) = &self.blk {
                    b.read_config(offset)
                } else {
                    0
                }
            }
            VirtioDeviceKind::Gpu => {
                // virtio-gpu config: events_read (4), events_clear (4),
                // num_scanouts (4), num_capsets (4).
                match offset {
                    0 => 0,
                    4 => 0,
                    8 => 1,
                    12 => 0,
                    _ => 0,
                }
            }
            VirtioDeviceKind::Input => {
                if let Some(i) = &self.input {
                    i.read_config(offset)
                } else {
                    0
                }
            }
            VirtioDeviceKind::Net => {
                if let Some(n) = &self.net {
                    n.read_config(offset)
                } else {
                    0
                }
            }
            // virtio-rng has no config space.
            VirtioDeviceKind::Rng => 0,
            VirtioDeviceKind::Unused => 0,
        }
    }

    fn write_config(&mut self, offset: u64, value: u32) {
        if let Some(i) = &mut self.input {
            i.write_config(offset, value);
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-blk
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct VirtioBlkState {
    pub disk: Vec<u8>,
    pub capacity_sectors: u64,
}

impl VirtioBlkState {
    pub fn set_disk(&mut self, image: Vec<u8>) {
        self.capacity_sectors = (image.len() / 512) as u64;
        self.disk = image;
    }

    pub fn read_config(&self, offset: u64) -> u32 {
        // virtio_blk_config: capacity u64 at 0, size_max u32 at 8,
        // seg_max u32 at 12, geometry at 16...
        match offset {
            0 => self.capacity_sectors as u32,
            4 => (self.capacity_sectors >> 32) as u32,
            8 => 128,
            12 => 128,
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-gpu (2D)
// ---------------------------------------------------------------------------

pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x100;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x101;
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x102;
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x103;
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x104;
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x105;
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x106;
pub const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x107;
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;

#[derive(Debug, Default, Clone)]
pub struct GpuResource {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    /// Backing pages, as (guest physical address, length) pairs.
    pub backing: Vec<(u64, u32)>,
    /// Host-side pixel storage, XRGB8888.
    pub pixels: Vec<u8>,
}

#[derive(Default)]
pub struct VirtioGpuState {
    pub resources: HashMap<u32, GpuResource>,
    pub scanout_resource: u32,
    pub scanout_width: u32,
    pub scanout_height: u32,
    /// The frame a display view draws: XRGB8888.
    pub scanout_pixels: Vec<u8>,
    pub has_scanout: bool,
}

impl VirtioGpuState {
    pub fn new() -> Self {
        Self {
            scanout_width: 1024,
            scanout_height: 768,
            scanout_pixels: vec![0; 1024 * 768 * 4],
            ..Default::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-input
// ---------------------------------------------------------------------------

/// One Linux input event: type u16, code u16, value i32.
#[derive(Debug, Clone, Copy)]
pub struct InputEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

impl InputEvent {
    pub fn key(code: u16, pressed: bool) -> Self {
        Self {
            ev_type: 1,
            code,
            value: pressed as i32,
        }
    }
    pub fn abs_x(x: i32) -> Self {
        Self {
            ev_type: 3,
            code: 0,
            value: x,
        }
    }
    pub fn abs_y(y: i32) -> Self {
        Self {
            ev_type: 3,
            code: 1,
            value: y,
        }
    }
    pub fn touch(pressed: bool) -> Self {
        Self {
            ev_type: 1,
            code: 330, // BTN_TOUCH
            value: pressed as i32,
        }
    }
    pub fn rel_x(dx: i32) -> Self {
        Self {
            ev_type: 2,
            code: 0,
            value: dx,
        }
    }
    pub fn rel_y(dy: i32) -> Self {
        Self {
            ev_type: 2,
            code: 1,
            value: dy,
        }
    }
    pub fn syn() -> Self {
        Self {
            ev_type: 0,
            code: 0,
            value: 0,
        }
    }
    pub fn to_bytes(&self) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0..2].copy_from_slice(&self.ev_type.to_le_bytes());
        b[2..4].copy_from_slice(&self.code.to_le_bytes());
        b[4..8].copy_from_slice(&self.value.to_le_bytes());
        b
    }
}

#[derive(Default)]
pub struct VirtioInputState {
    pub select: u8,
    pub subsel: u8,
    pub pending: VecDeque<InputEvent>,
}

impl VirtioInputState {
    pub fn push(&mut self, ev: InputEvent) {
        self.pending.push_back(ev);
    }

    /// The payload for the current (select, subsel) pair: the
    /// bytes at config offset 8. A keyboard only: name, device
    /// IDs, EV_SYN + EV_KEY bitmaps. No REL/ABS bits — with ABS
    /// bits the guest's classifier would call this a mouse and
    /// route its key events to the compositor instead of the
    /// shell. A pointer needs its own slot (a tablet device),
    /// not a second capability on the keyboard.
    fn payload(&self) -> Vec<u8> {
        match (self.select, self.subsel) {
            (0x01, 0) => b"rv64emu keyboard\0".to_vec(),
            (0x03, 0) => {
                // virtio_input_devids: bustype, vendor, product,
                // version (u16 each).
                let mut p = Vec::with_capacity(8);
                p.extend_from_slice(&0x0006u16.to_le_bytes()); // BUS_VIRTUAL
                p.extend_from_slice(&0x1af4u16.to_le_bytes()); // vendor
                p.extend_from_slice(&0x0001u16.to_le_bytes()); // product
                p.extend_from_slice(&0x0001u16.to_le_bytes()); // version
                p
            }
            (0x11, 0) => vec![0x01],     // EV_SYN: SYN_REPORT
            (0x11, 1) => vec![0xff; 96], // EV_KEY: codes 0..=0x2ff
            _ => Vec::new(),
        }
    }

    pub fn read_config(&self, offset: u64) -> u32 {
        // virtio_input_config: select u8, subsel u8, size u8,
        // reserved[5], then the payload union at offset 8. The
        // size byte is what the guest's `select_config` reads to
        // learn how many payload bytes to copy.
        let payload = self.payload();
        let mut cfg = Vec::with_capacity(8 + payload.len());
        cfg.push(self.select);
        cfg.push(self.subsel);
        cfg.push(payload.len() as u8);
        cfg.extend_from_slice(&[0; 5]);
        cfg.extend_from_slice(&payload);
        let off = offset as usize;
        if off >= cfg.len() {
            return 0;
        }
        let mut word = [0u8; 4];
        let n = (cfg.len() - off).min(4);
        word[..n].copy_from_slice(&cfg[off..off + n]);
        u32::from_le_bytes(word)
    }

    pub fn write_config(&mut self, offset: u64, value: u32) {
        if offset == 0 {
            self.select = value as u8;
            self.subsel = (value >> 8) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-net (device 1, Stage 5)
// ---------------------------------------------------------------------------

/// What the net backend does with a transmitted frame.
///
/// * `Gateway` (default) — a slirp-style peer: it answers ARP
///   requests for the gateway (10.0.2.2) and ICMP echo requests
///   to the gateway, and drops everything else. That is the
///   whole of what RustOS generates today (its net self-test
///   pings 10.0.2.2 through ARP + ICMP), and it is the QEMU
///   user-networking behaviour the driver was written against.
/// * `Loopback` — every transmitted frame is delivered back to
///   the receive queue unchanged (byte-identical). The generic
///   path test: it proves TX + RX move frames without needing
///   to know what the frame means.
///
/// Neither backend touches a host interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NetBackend {
    #[default]
    Gateway,
    Loopback,
}

impl NetBackend {
    /// Parse a `--net-backend` value.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "gateway" => Some(NetBackend::Gateway),
            "loopback" => Some(NetBackend::Loopback),
            _ => None,
        }
    }
}

/// One's-complement internet checksum (RFC 1071) over `data`:
/// the 16-bit words summed, carries folded, then inverted.
/// Used for the IPv4 header and the ICMP payload of gateway
/// replies. `checksum` of a packet that already carries its
/// correct checksum returns 0 (the self-check the tests use).
fn inet_checksum(data: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    let (chunks, remainder) = data.as_chunks::<2>();
    for w in chunks {
        sum += u16::from_be_bytes(*w) as u32;
    }
    if let Some(&last) = remainder.first() {
        sum += (last as u32) << 8;
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

/// The gateway peer's answer to one transmitted Ethernet
/// frame: an ARP reply for 10.0.2.2, or an ICMP echo reply to
/// 10.0.2.2. Anything else (other ethertypes, other hosts,
/// malformed frames) gets `None` — dropped silently, like
/// slirp drops traffic for an unanswered host.
fn gateway_reply(frame: &[u8]) -> Option<Vec<u8>> {
    if frame.len() < 14 {
        return None;
    }
    let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
    let src_mac: [u8; 6] = frame[6..12].try_into().unwrap();
    match ethertype {
        0x0806 => {
            // ARP: 28-byte payload (htype, ptype, hlen, plen,
            // opcode, sender MAC/IP, target MAC/IP). Only an
            // ethernet / IPv4 / request (opcode 1) is answered.
            let arp = frame.get(14..42)?;
            if u16::from_be_bytes([arp[0], arp[1]]) != 1
                || u16::from_be_bytes([arp[2], arp[3]]) != 0x0800
                || arp[4] != 6
                || arp[5] != 4
                || u16::from_be_bytes([arp[6], arp[7]]) != 1
            {
                return None;
            }
            let target_ip: [u8; 4] = arp[24..28].try_into().unwrap();
            if target_ip != VIRTIO_NET_GATEWAY_IP {
                return None;
            }
            let sender_mac: [u8; 6] = arp[8..14].try_into().unwrap();
            let sender_ip: [u8; 4] = arp[14..18].try_into().unwrap();
            let mut reply = Vec::with_capacity(42);
            reply.extend_from_slice(&src_mac);
            reply.extend_from_slice(&VIRTIO_NET_GATEWAY_MAC);
            reply.extend_from_slice(&0x0806u16.to_be_bytes());
            reply.extend_from_slice(&1u16.to_be_bytes()); // htype ethernet
            reply.extend_from_slice(&0x0800u16.to_be_bytes()); // ptype ipv4
            reply.push(6);
            reply.push(4);
            reply.extend_from_slice(&2u16.to_be_bytes()); // opcode reply
            reply.extend_from_slice(&VIRTIO_NET_GATEWAY_MAC);
            reply.extend_from_slice(&VIRTIO_NET_GATEWAY_IP);
            reply.extend_from_slice(&sender_mac);
            reply.extend_from_slice(&sender_ip);
            Some(reply)
        }
        0x0800 => {
            // IPv4: ICMP echo request to the gateway.
            let ip = frame.get(14..)?;
            if ip.len() < 20 || ip[9] != 1 {
                return None; // not ICMP
            }
            let ihl = ((ip[0] & 0x0f) as usize) * 4;
            if ihl < 20 || ip.len() < ihl {
                return None;
            }
            let total = u16::from_be_bytes([ip[2], ip[3]]) as usize;
            if total < ihl + 8 || 14 + total > frame.len() {
                return None;
            }
            let dst_ip: [u8; 4] = ip[16..20].try_into().unwrap();
            if dst_ip != VIRTIO_NET_GATEWAY_IP {
                return None;
            }
            let icmp = &ip[ihl..total];
            if icmp[0] != 8 {
                return None; // not an echo request
            }
            let src_ip: [u8; 4] = ip[12..16].try_into().unwrap();
            // Echo reply: same id/seq/payload, type 0, fresh
            // ICMP checksum; IP src/dst swapped, fresh header
            // checksum; Ethernet src/dst swapped.
            let mut reply_icmp = icmp.to_vec();
            reply_icmp[0] = 0;
            reply_icmp[2] = 0;
            reply_icmp[3] = 0;
            let c = inet_checksum(&reply_icmp);
            reply_icmp[2..4].copy_from_slice(&c.to_be_bytes());
            let mut reply_ip = ip[..ihl].to_vec();
            reply_ip[12..16].copy_from_slice(&dst_ip);
            reply_ip[16..20].copy_from_slice(&src_ip);
            reply_ip[10] = 0;
            reply_ip[11] = 0;
            let c = inet_checksum(&reply_ip);
            reply_ip[10..12].copy_from_slice(&c.to_be_bytes());
            let mut reply = Vec::with_capacity(14 + total);
            reply.extend_from_slice(&src_mac);
            reply.extend_from_slice(&VIRTIO_NET_GATEWAY_MAC);
            reply.extend_from_slice(&0x0800u16.to_be_bytes());
            reply.extend_from_slice(&reply_ip);
            reply.extend_from_slice(&reply_icmp);
            Some(reply)
        }
        _ => None,
    }
}

/// Host-side state of the virtio-net device.
///
/// Queues: RX is queue 0, TX is queue 1 (no control queue — the
/// device does not offer `VIRTIO_NET_F_CTRL_VQ`, so the guest
/// never expects control commands).
///
/// Backend: [`NetBackend::Gateway`] by default (ARP + ICMP echo
/// for 10.0.2.2), [`NetBackend::Loopback`] on request. A
/// transmitted frame is answered by the backend and the reply
/// (if any) is appended to `pending_rx` and delivered back to
/// the guest on the RX queue by the next drain. No host socket,
/// tap/tun device, or raw socket is ever opened, so the guest
/// can never reach the host LAN. `pending_rx` is also the seam
/// a host-side injection plugs into: it appends received frames
/// here (via `VirtioMmio::inject_net_frame`) instead of TX
/// doing it. `pending_rx`, the MAC, and the backend are
/// snapshot state (see `snapshot.rs`); the counters are
/// statistics only and are not snapshotted.
pub struct VirtioNetState {
    pub mac: [u8; 6],
    /// The backend answering transmitted frames.
    pub backend: NetBackend,
    /// Frames waiting to be delivered on RX (backend replies
    /// and host-injected frames), in arrival order.
    pub pending_rx: VecDeque<Vec<u8>>,
    /// Frames transmitted by the guest (all time).
    pub tx_frames: u64,
    /// Frames delivered to the guest on RX (all time).
    pub rx_frames: u64,
    /// Frames dropped because no RX buffer was big enough.
    pub rx_dropped: u64,
}

impl VirtioNetState {
    /// Set the device MAC (CLI `--net-mac`, or a snapshot
    /// restore). The config generation does not change — the
    /// guest reads the MAC once at bring-up, before any
    /// traffic, so a later change is only visible to a guest
    /// that re-reads config.
    pub fn set_mac(&mut self, mac: [u8; 6]) {
        self.mac = mac;
    }

    /// `virtio_net_config` (spec §5.1.4): mac[6] at 0, status
    /// u16 at 6, max_virtqueue_pairs u16 at 8, mtu u16 at 10.
    /// Status is always LINK_UP: the link is never down.
    pub fn read_config(&self, offset: u64) -> u32 {
        let mut cfg = [0u8; 12];
        cfg[0..6].copy_from_slice(&self.mac);
        cfg[6..8].copy_from_slice(&VIRTIO_NET_S_LINK_UP.to_le_bytes());
        cfg[8..10].copy_from_slice(&1u16.to_le_bytes()); // one queue pair
        cfg[10..12].copy_from_slice(&VIRTIO_NET_MTU.to_le_bytes());
        let off = offset as usize;
        if off >= cfg.len() {
            return 0;
        }
        let mut word = [0u8; 4];
        let n = (cfg.len() - off).min(4);
        word[..n].copy_from_slice(&cfg[off..off + n]);
        u32::from_le_bytes(word)
    }
}

impl Default for VirtioNetState {
    fn default() -> Self {
        Self {
            mac: VIRTIO_NET_DEFAULT_MAC,
            backend: NetBackend::Gateway,
            pending_rx: VecDeque::new(),
            tx_frames: 0,
            rx_frames: 0,
            rx_dropped: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Virtio-rng (device 4, Stage 5)
// ---------------------------------------------------------------------------

/// Host-side state of the virtio-rng device. Stateless apart
/// from the test-only seed: every request is filled from host
/// entropy (`/dev/urandom`) at drain time, so there is nothing
/// to snapshot and nothing to reset.
#[derive(Default)]
pub struct VirtioRngState {
    /// Test-only deterministic fill (xorshift from this seed).
    /// `None` in production: fills come from `/dev/urandom`.
    pub test_seed: Option<u64>,
}

/// Fill `buf` with host entropy from `/dev/urandom`. On a read
/// failure (no urandom — not expected on Linux), fall back to a
/// xorshift stream seeded from the wall clock and the process
/// id, so the device still returns bytes instead of stalling
/// the guest. This is entropy for the guest's pool, not key
/// material for the host: the fallback is documented, not
/// silent.
pub fn fill_random(buf: &mut [u8]) {
    use std::io::Read;
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        if f.read_exact(buf).is_ok() {
            return;
        }
    }
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15)
        ^ (std::process::id() as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
    xorshift_fill(&mut seed, buf);
}

/// Deterministic xorshift64* fill, used only for the rng
/// test-seed path (and as the `/dev/urandom` fallback above).
/// The stream advances through `seed`, so successive fills
/// differ even with a fixed seed.
fn xorshift_fill(seed: &mut u64, buf: &mut [u8]) {
    if *seed == 0 {
        *seed = 0x9e37_79b9_7f4a_7c15;
    }
    for chunk in buf.chunks_mut(8) {
        let mut x = *seed;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *seed = x;
        let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let n = chunk.len();
        chunk.copy_from_slice(&v.to_le_bytes()[..n]);
    }
}

// ---------------------------------------------------------------------------
// Virtqueue processing (host side). Each function drains one queue's newly
// available descriptors and pushes used entries. Callers invoke these
// after a queue_notify write.
// ---------------------------------------------------------------------------

/// Process the virtio-blk request queue (queue 0).
pub fn process_blk_queue(ram: &Ram, mmio: &mut VirtioMmio) {
    let Some(blk) = &mut mmio.blk else {
        return;
    };

    if !mmio.queues[0].ready
        || mmio.queues[0].desc_addr == 0
        || mmio.queues[0].avail_addr == 0
        || mmio.queues[0].used_addr == 0
    {
        return;
    }
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => return,
    };
    while mmio.queues[0].last_avail_idx != avail_idx {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        // Request header: first readable buffer, 16 bytes.
        let mut total_len = 0u32;
        if let Some((addr, len, writable)) = chain.first().copied() {
            if !writable && len >= 16 {
                if let Some(hdr) = ram.read_slice(addr, 16) {
                    let req_type = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                    let sector = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                    let byte_off = (sector * 512) as usize;
                    // Data buffers are the middle descriptors; the last
                    // writable one is the status byte.
                    let mut data_bufs: Vec<(u64, u32, bool)> = chain[1..].to_vec();
                    let status_buf = data_bufs.pop();
                    let mut ok = true;
                    match req_type {
                        0 => {
                            // READ: copy disk -> guest data buffers.
                            // Data buffers are device-writable (WRITE flag).
                            let mut pos = byte_off;
                            for (daddr, dlen, dw) in &data_bufs {
                                if !*dw {
                                    continue;
                                }
                                let n = (*dlen) as usize;
                                if pos + n > blk.disk.len() {
                                    ok = false;
                                    break;
                                }
                                if !ram.write_slice(*daddr, &blk.disk[pos..pos + n]) {
                                    ok = false;
                                    break;
                                }
                                pos += n;
                            }
                        }
                        1 => {
                            // WRITE: copy guest data buffers -> disk.
                            let mut pos = byte_off;
                            for (daddr, dlen, dw) in &data_bufs {
                                if *dw {
                                    continue;
                                }
                                let n = (*dlen) as usize;
                                if let Some(src) = ram.read_slice(*daddr, n) {
                                    if pos + n > blk.disk.len() {
                                        blk.disk.resize(pos + n, 0);
                                    }
                                    blk.disk[pos..pos + n].copy_from_slice(&src);
                                } else {
                                    ok = false;
                                    break;
                                }
                                pos += n;
                            }
                            blk.capacity_sectors = (blk.disk.len() / 512) as u64;
                        }
                        4 => { /* FLUSH: nothing to do, image is in memory */ }
                        _ => {
                            ok = false;
                        }
                    }
                    if let Some((saddr, _slen, _)) = status_buf {
                        ram.store_u8(saddr, if ok { 0 } else { 1 });
                    }
                    // The used length is the bytes the device *wrote*
                    // into the chain (spec §2.6.8): the
                    // device-writable descriptors only (the data
                    // buffer on a read, plus the status byte) — not
                    // the readable request header. The guest checks
                    // `elem.len == buf_len + 1` on reads and `== 1`
                    // on writes/flush, so summing the whole chain
                    // made every request fail DeviceStatus.
                    total_len = chain
                        .iter()
                        .filter(|(_, _, w)| *w)
                        .map(|(_, l, _)| *l)
                        .sum();
                }
            }
        }
        let id = head as u32;
        // Borrow dance: q was borrowed via mmio.queues[0] above through
        // the blk borrow; re-borrow the queue to push the used entry.
        mmio.queues[0].push_used(ram, id, total_len);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
        // Refresh avail_idx in case the guest added more while we worked.
        let avail_idx = match mmio.queues[0].avail_idx(ram) {
            Some(i) => i,
            None => break,
        };
        if mmio.queues[0].last_avail_idx == avail_idx {
            break;
        }
    }
}

/// Process the virtio-gpu control queue (queue 0).
pub fn process_gpu_queue(ram: &Ram, mmio: &mut VirtioMmio) {
    // Take the GPU state out briefly so we can use it while also
    // accessing the queue through mmio.
    let Some(mut gpu) = mmio.gpu.take() else {
        return;
    };

    if !mmio.queues[0].ready
        || mmio.queues[0].desc_addr == 0
        || mmio.queues[0].avail_addr == 0
        || mmio.queues[0].used_addr == 0
    {
        mmio.gpu = Some(gpu);
        return;
    }
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => {
            mmio.gpu = Some(gpu);
            return;
        }
    };
    while mmio.queues[0].last_avail_idx != avail_idx {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        let mut total_len = 0u32;
        if let Some((addr, len, writable)) = chain.first().copied() {
            if !writable && len >= 24 {
                let hdr = ram.read_slice(addr, 24).unwrap_or_default();
                if hdr.len() == 24 {
                    let cmd = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                    let flags = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let fence = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                    let ctx = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
                    let _ = (flags, fence, ctx);
                    // Response buffer: first writable descriptor.
                    let resp = chain.iter().find(|(_, _, w)| *w).copied();
                    total_len = handle_gpu_cmd(&mut gpu, ram, &chain, cmd, resp);
                }
            }
        }
        mmio.queues[0].push_used(ram, head as u32, total_len);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
        let avail_idx = match mmio.queues[0].avail_idx(ram) {
            Some(i) => i,
            None => break,
        };
        if mmio.queues[0].last_avail_idx == avail_idx {
            break;
        }
    }
    mmio.gpu = Some(gpu);
}

fn gpu_resp(ram: &Ram, resp: Option<(u64, u32, bool)>, resp_type: u32) -> u32 {
    if let Some((addr, len, _)) = resp {
        if len as usize >= 24 {
            let mut buf = [0u8; 24];
            buf[0..4].copy_from_slice(&resp_type.to_le_bytes());
            // flags, fence_id, ctx_id, ring_idx, padding = 0
            if ram.write_slice(addr, &buf) {
                return 24;
            }
        }
    }
    0
}

fn handle_gpu_cmd(
    gpu: &mut VirtioGpuState,
    ram: &Ram,
    chain: &[(u64, u32, bool)],
    cmd: u32,
    resp: Option<(u64, u32, bool)>,
) -> u32 {
    let first = chain.first().copied();
    let read_cmd_bytes = |off: usize, n: usize| -> Vec<u8> {
        if let Some((addr, len, _)) = first {
            if (len as usize) >= off + n {
                if let Some(s) = ram.read_slice(addr + off as u64, n) {
                    return s;
                }
            }
        }
        Vec::new()
    };
    match cmd {
        VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
            // Response (spec §5.7.6): header (24) + num_scanouts
            // u32 + flags u32 + 16 display entries of 24 bytes
            // (rect x,y,w,h + enabled + flags) = 416 bytes.
            // Entry 0 is the scanout; entries 1..16 are disabled
            // zeros. (The old code wrote one 48-byte entry at the
            // wrong offsets — the guest reads entry 0 at offset
            // 32 and requires all 416 used bytes.)
            if let Some((addr, len, _)) = resp {
                if len as usize >= 416 {
                    let mut dst = [0u8; 416];
                    dst[0..4].copy_from_slice(&VIRTIO_GPU_RESP_OK_DISPLAY_INFO.to_le_bytes());
                    dst[24..28].copy_from_slice(&1u32.to_le_bytes()); // num_scanouts
                                                                      // Entry 0 at 32: rect x=0, y=0, w, h; enabled.
                    dst[40..44].copy_from_slice(&gpu.scanout_width.to_le_bytes());
                    dst[44..48].copy_from_slice(&gpu.scanout_height.to_le_bytes());
                    dst[48..52].copy_from_slice(&1u32.to_le_bytes()); // enabled
                    if ram.write_slice(addr, &dst) {
                        return 416;
                    }
                }
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_CREATE_2D => {
            // Request after the 24-byte header: resource_id, format,
            // width, height = 16 bytes.
            let b = read_cmd_bytes(24, 16);
            if b.len() == 16 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                let format = u32::from_le_bytes(b[4..8].try_into().unwrap());
                let width = u32::from_le_bytes(b[8..12].try_into().unwrap());
                let height = u32::from_le_bytes(b[12..16].try_into().unwrap());
                let res = GpuResource {
                    width,
                    height,
                    format,
                    pixels: vec![0; (width as usize) * (height as usize) * 4],
                    ..Default::default()
                };
                gpu.resources.insert(rid, res);
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_UNREF => {
            let b = read_cmd_bytes(24, 8);
            if b.len() == 8 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                gpu.resources.remove(&rid);
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_SET_SCANOUT => {
            let b = read_cmd_bytes(24, 24);
            if b.len() == 24 {
                // rect x,y,w,h at 24, scanout_id at 40, resource_id at 44.
                let w = u32::from_le_bytes(b[8..12].try_into().unwrap());
                let h = u32::from_le_bytes(b[12..16].try_into().unwrap());
                let rid = u32::from_le_bytes(b[20..24].try_into().unwrap());
                gpu.scanout_resource = rid;
                gpu.scanout_width = w;
                gpu.scanout_height = h;
                gpu.scanout_pixels = vec![0; (w as usize) * (h as usize) * 4];
                gpu.has_scanout = true;
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING => {
            let b = read_cmd_bytes(24, 8);
            if b.len() == 8 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                let nr = u32::from_le_bytes(b[4..8].try_into().unwrap());
                // Entries follow in the second readable descriptor:
                // (addr u64, length u32, padding u32) * nr.
                let mut entries = Vec::new();
                if let Some((addr, _, _)) = chain.get(1).copied() {
                    for i in 0..nr {
                        let off = addr + (i as u64) * 16;
                        if let Some(e) = ram.read_slice(off, 16) {
                            let a = u64::from_le_bytes(e[0..8].try_into().unwrap());
                            let l = u32::from_le_bytes(e[8..12].try_into().unwrap());
                            entries.push((a, l));
                        }
                    }
                }
                if let Some(res) = gpu.resources.get_mut(&rid) {
                    res.backing = entries;
                }
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING => {
            let b = read_cmd_bytes(24, 8);
            if b.len() == 8 {
                let rid = u32::from_le_bytes(b[0..4].try_into().unwrap());
                if let Some(res) = gpu.resources.get_mut(&rid) {
                    res.backing.clear();
                }
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D => {
            let b = read_cmd_bytes(24, 28);
            if b.len() == 28 {
                // Layout after the 24-byte header: rect x,y,w,h (16),
                // offset u64 (8), resource_id u32 (4), padding u32.
                let rid = u32::from_le_bytes(b[24..28].try_into().unwrap());
                let rx = u32::from_le_bytes(b[0..4].try_into().unwrap());
                let ry = u32::from_le_bytes(b[4..8].try_into().unwrap());
                let rw = u32::from_le_bytes(b[8..12].try_into().unwrap());
                let rh = u32::from_le_bytes(b[12..16].try_into().unwrap());
                if let Some(res) = gpu.resources.get(&rid) {
                    // Copy from guest backing pages into the resource pixels.
                    let mut pixels = res.pixels.clone();
                    let mut src_pos = 0usize;
                    for (addr, len) in &res.backing {
                        if let Some(src) = ram.read_slice(*addr, *len as usize) {
                            let n = (*len as usize).min(pixels.len().saturating_sub(src_pos));
                            pixels[src_pos..src_pos + n].copy_from_slice(&src[..n]);
                            src_pos += n;
                        }
                    }
                    // If this resource is the scanout, copy the rect into
                    // the scanout frame (clamped).
                    if rid == gpu.scanout_resource && gpu.has_scanout {
                        let sw = gpu.scanout_width as usize;
                        for y in 0..rh as usize {
                            let sy = ry as usize + y;
                            if sy >= res.height as usize {
                                break;
                            }
                            if sy >= gpu.scanout_height as usize {
                                break;
                            }
                            for x in 0..rw as usize {
                                let sx = rx as usize + x;
                                if sx >= res.width as usize || sx >= sw {
                                    break;
                                }
                                let sp = (sy * res.width as usize + sx) * 4;
                                let dp = (sy * sw + sx) * 4;
                                if sp + 4 <= pixels.len() && dp + 4 <= gpu.scanout_pixels.len() {
                                    gpu.scanout_pixels[dp..dp + 4]
                                        .copy_from_slice(&pixels[sp..sp + 4]);
                                }
                            }
                        }
                    }
                    if let Some(res) = gpu.resources.get_mut(&rid) {
                        res.pixels = pixels;
                    }
                }
                return gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA);
            }
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC)
        }
        VIRTIO_GPU_CMD_RESOURCE_FLUSH => {
            // Flush is a no-op for us: TRANSFER_TO_HOST_2D already updated
            // the scanout frame.
            gpu_resp(ram, resp, VIRTIO_GPU_RESP_OK_NODATA)
        }
        _ => gpu_resp(ram, resp, VIRTIO_GPU_RESP_ERR_UNSPEC),
    }
}

/// Deliver pending virtio-input events to the guest's event queue (queue 0).
/// Returns the number of events delivered.
pub fn process_input_queue(ram: &Ram, mmio: &mut VirtioMmio) -> usize {
    let Some(input) = &mut mmio.input else {
        return 0;
    };
    if input.pending.is_empty() {
        return 0;
    }

    if !mmio.queues[0].ready
        || mmio.queues[0].desc_addr == 0
        || mmio.queues[0].avail_addr == 0
        || mmio.queues[0].used_addr == 0
    {
        return 0;
    }
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => return 0,
    };
    let mut delivered = 0;
    while mmio.queues[0].last_avail_idx != avail_idx && !input.pending.is_empty() {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        // Write one event (8 bytes) into the first writable buffer.
        let mut wrote = false;
        for (addr, len, writable) in &chain {
            if *writable && *len >= 8 {
                if let Some(ev) = input.pending.pop_front() {
                    if ram.write_slice(*addr, &ev.to_bytes()) {
                        wrote = true;
                        delivered += 1;
                    }
                }
                break;
            }
        }
        if !wrote {
            break;
        }
        mmio.queues[0].push_used(ram, head as u32, 8);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
    }
    delivered
}

/// Drain the virtio-net queues (TX queue 1, then RX queue 0).
/// TX frames are answered by the backend (`Gateway` replies
/// to ARP / ICMP echo for 10.0.2.2, `Loopback` echoes the
/// frame); RX then delivers any reply to the guest's posted
/// buffers.
pub fn process_net_queues(ram: &Ram, mmio: &mut VirtioMmio) {
    process_net_tx_queue(ram, mmio);
    process_net_rx_queue(ram, mmio);
}

fn net_queue_ready(mmio: &VirtioMmio, q: usize) -> bool {
    mmio.queues.len() > q
        && mmio.queues[q].ready
        && mmio.queues[q].desc_addr != 0
        && mmio.queues[q].avail_addr != 0
        && mmio.queues[q].used_addr != 0
}

/// Process the virtio-net TX queue (queue 1): strip the
/// virtio-net header (10 bytes legacy, 12 modern) from each
/// submitted chain and answer the frame through the backend:
/// the gateway replies to ARP / ICMP echo for 10.0.2.2 and
/// drops anything else, loopback echoes the frame unchanged.
/// A TX completion writes nothing back, so the used length is
/// 0 (spec §2.6.8: the used length is the bytes the device
/// wrote — here, none).
fn process_net_tx_queue(ram: &Ram, mmio: &mut VirtioMmio) {
    // Presence / readiness / header size first (whole-`mmio`
    // borrows), then the disjoint `net` field borrow below —
    // the two cannot overlap or the borrow checker refuses.
    if mmio.net.is_none() || !net_queue_ready(mmio, 1) {
        return;
    }
    let hdr_len = mmio.net_hdr_len();
    let Some(net) = &mut mmio.net else {
        return;
    };
    let avail_idx = match mmio.queues[1].avail_idx(ram) {
        Some(i) => i,
        None => return,
    };
    while mmio.queues[1].last_avail_idx != avail_idx {
        let head = match mmio.queues[1].avail_head(ram, mmio.queues[1].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[1].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        // The whole readable chain is header + frame; the header
        // is normally its own first descriptor, but treating the
        // chain as one byte stream also handles a guest that
        // packs header and data into one buffer.
        let mut bytes: Vec<u8> = Vec::new();
        for (addr, len, writable) in &chain {
            if *writable {
                continue;
            }
            if let Some(b) = ram.read_slice(*addr, *len as usize) {
                bytes.extend_from_slice(&b);
            }
        }
        if bytes.len() > hdr_len {
            let frame = bytes[hdr_len..].to_vec();
            match net.backend {
                NetBackend::Gateway => {
                    if let Some(reply) = gateway_reply(&frame) {
                        net.pending_rx.push_back(reply);
                    }
                }
                NetBackend::Loopback => net.pending_rx.push_back(frame),
            }
            net.tx_frames += 1;
        }
        mmio.queues[1].push_used(ram, head as u32, 0);
        mmio.queues[1].last_avail_idx = mmio.queues[1].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
        let avail_idx = match mmio.queues[1].avail_idx(ram) {
            Some(i) => i,
            None => break,
        };
        if mmio.queues[1].last_avail_idx == avail_idx {
            break;
        }
    }
}

/// Process the virtio-net RX queue (queue 0): deliver each
/// pending frame into a posted writable chain, prefixed with a
/// zeroed virtio-net header. A frame that does not fit the
/// chain's writable capacity is dropped (counted in
/// `rx_dropped`) instead of being split — the guest posts
/// buffers sized for the MTU, so a too-small buffer is a
/// driver error, not a partial frame.
fn process_net_rx_queue(ram: &Ram, mmio: &mut VirtioMmio) {
    if mmio.net.is_none() || !net_queue_ready(mmio, 0) {
        return;
    }
    let hdr_len = mmio.net_hdr_len();
    let Some(net) = &mut mmio.net else {
        return;
    };
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => return,
    };
    while mmio.queues[0].last_avail_idx != avail_idx && !net.pending_rx.is_empty() {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        let frame = net.pending_rx.front().unwrap().clone();
        let capacity: u32 = chain
            .iter()
            .filter(|(_, _, w)| *w)
            .map(|(_, l, _)| *l)
            .sum();
        if (hdr_len + frame.len()) as u32 > capacity {
            net.pending_rx.pop_front();
            net.rx_dropped += 1;
            continue;
        }
        // Write header (all zeros: no checksum offload, no GSO,
        // one buffer) then the frame, across the writable
        // descriptors in chain order.
        let mut payload = vec![0u8; hdr_len];
        payload.extend_from_slice(&frame);
        let mut pos = 0usize;
        for (addr, len, writable) in &chain {
            if !*writable || pos >= payload.len() {
                continue;
            }
            let n = (*len as usize).min(payload.len() - pos);
            if !ram.write_slice(*addr, &payload[pos..pos + n]) {
                break;
            }
            pos += n;
        }
        if pos != payload.len() {
            // A RAM write failed mid-frame: drop the frame and
            // do not consume the buffer — the next drain retries
            // with the next posted buffer.
            net.pending_rx.pop_front();
            net.rx_dropped += 1;
            continue;
        }
        net.pending_rx.pop_front();
        net.rx_frames += 1;
        mmio.queues[0].push_used(ram, head as u32, payload.len() as u32);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
        let avail_idx = match mmio.queues[0].avail_idx(ram) {
            Some(i) => i,
            None => break,
        };
        if mmio.queues[0].last_avail_idx == avail_idx {
            break;
        }
    }
}

/// Process the virtio-rng request queue (queue 0): fill every
/// writable buffer in each submitted chain with host entropy
/// and complete it with the number of bytes written.
pub fn process_rng_queue(ram: &Ram, mmio: &mut VirtioMmio) {
    if mmio.rng.is_none() || !net_queue_ready(mmio, 0) {
        return;
    }
    // Deterministic test stream, advanced across buffers and
    // written back so successive fills differ.
    let mut test_seed = mmio.rng.as_ref().unwrap().test_seed;
    let avail_idx = match mmio.queues[0].avail_idx(ram) {
        Some(i) => i,
        None => return,
    };
    while mmio.queues[0].last_avail_idx != avail_idx {
        let head = match mmio.queues[0].avail_head(ram, mmio.queues[0].last_avail_idx) {
            Some(h) => h,
            None => break,
        };
        let chain = match read_chain(ram, mmio.queues[0].desc_addr, head) {
            Some(c) => c,
            None => break,
        };
        let mut written = 0u32;
        for (addr, len, writable) in &chain {
            if !*writable || *len == 0 {
                continue;
            }
            let mut buf = vec![0u8; *len as usize];
            match &mut test_seed {
                Some(seed) => xorshift_fill(seed, &mut buf),
                None => fill_random(&mut buf),
            }
            if ram.write_slice(*addr, &buf) {
                written += *len;
            }
        }
        if let Some(r) = &mut mmio.rng {
            r.test_seed = test_seed;
        }
        mmio.queues[0].push_used(ram, head as u32, written);
        mmio.queues[0].last_avail_idx = mmio.queues[0].last_avail_idx.wrapping_add(1);
        mmio.interrupt_status |= 1;
        let avail_idx = match mmio.queues[0].avail_idx(ram) {
            Some(i) => i,
            None => break,
        };
        if mmio.queues[0].last_avail_idx == avail_idx {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small RAM arena for queue tests, with helpers to lay out a
    /// descriptor table / avail ring / used ring and a one-buffer chain.
    struct QueueHarness {
        ram: Ram,
        mmio: VirtioMmio,
        /// Next avail-ring index to publish (each submitted command
        /// must use a fresh index, or the device sees nothing new).
        avail_next: u16,
        desc_base: u64,
        avail_base: u64,
        used_base: u64,
    }

    impl QueueHarness {
        // Layout (guest physical): desc table 0x80001000, avail
        // 0x80002000, used 0x80003000, buffers from 0x80004000.
        fn new(kind: VirtioDeviceKind) -> Self {
            let mut mmio = VirtioMmio::new(kind);
            mmio.queues[0].desc_addr = crate::RAM_BASE + 0x1000;
            mmio.queues[0].avail_addr = crate::RAM_BASE + 0x2000;
            mmio.queues[0].used_addr = crate::RAM_BASE + 0x3000;
            mmio.queues[0].ready = true;
            Self {
                ram: Ram::new(0x10000),
                mmio,
                avail_next: 0,
                desc_base: crate::RAM_BASE + 0x1000,
                avail_base: crate::RAM_BASE + 0x2000,
                used_base: crate::RAM_BASE + 0x3000,
            }
        }

        /// Program queue 0 the legacy way (QueueSel/QueueNum/
        /// QueueAlign/GuestPageSize/QueuePFN), as RustOS's
        /// `setup_queue_legacy` does. The block is RAM+0x4000; the
        /// harness's ring offsets follow the derived addresses.
        fn legacy_setup(&mut self, num: u16) {
            let block = crate::RAM_BASE + 0x4000;
            self.mmio.write(0x030, 0);
            self.mmio.write(0x038, num as u32);
            self.mmio.write(0x03c, 4096);
            self.mmio.write(0x028, 4096);
            self.mmio.write(0x040, (block >> 12) as u32);
            assert!(self.mmio.queues[0].ready);
            self.desc_base = block;
            self.avail_base = block + (num as u64) * 16;
            self.used_base = block + legacy_used_offset(num) as u64;
        }

        /// Write bytes into guest RAM at a physical address.
        fn poke(&mut self, pa: u64, data: &[u8]) {
            assert!(self.ram.write_slice(pa, data));
        }

        /// Copy bytes out of guest RAM at a physical address.
        fn peek(&self, pa: u64, len: usize) -> Vec<u8> {
            self.ram.read_slice(pa, len).unwrap()
        }

        /// One byte out of guest RAM at a physical address.
        fn peek_u8(&self, pa: u64) -> u8 {
            self.ram.load_u8(pa).unwrap()
        }

        /// Publish `head` as the next available descriptor.
        fn submit(&mut self, head: u16) {
            let idx = self.avail_next;
            self.avail_next = self.avail_next.wrapping_add(1);
            self.set_avail(idx, head);
        }

        /// Program a second queue (e.g. virtio-net TX, queue 1)
        /// at the given RAM addresses and mark it ready.
        fn setup_q(&mut self, q: usize, desc: u64, avail: u64, used: u64) {
            if self.mmio.queues.len() <= q {
                self.mmio.queues.resize_with(q + 1, VirtQueue::new);
            }
            self.mmio.queues[q].desc_addr = desc;
            self.mmio.queues[q].avail_addr = avail;
            self.mmio.queues[q].used_addr = used;
            self.mmio.queues[q].ready = true;
        }

        fn set_desc_q(&mut self, base: u64, idx: u16, addr: u64, len: u32, flags: u16, next: u16) {
            let at = base + idx as u64 * 16;
            assert!(self.ram.write_u64(at, addr));
            assert!(self.ram.write_u32(at + 8, len));
            assert!(self.ram.write_u16(at + 12, flags));
            assert!(self.ram.write_u16(at + 14, next));
        }

        fn set_avail_q(&mut self, base: u64, idx: u16, head: u16) {
            assert!(self.ram.write_u16(base + 2, idx + 1));
            assert!(self.ram.write_u16(base + 4 + (idx as u64 % 256) * 2, head));
        }

        fn used_entry_q(&self, used_base: u64, slot: usize) -> (u32, u32) {
            let base = used_base + 4 + slot as u64 * 8;
            (
                self.ram.read_u32(base).unwrap(),
                self.ram.read_u32(base + 4).unwrap(),
            )
        }

        fn used_idx_q(&self, used_base: u64) -> u16 {
            self.ram.read_u16(used_base + 2).unwrap()
        }

        fn set_desc(&mut self, idx: u16, addr: u64, len: u32, flags: u16, next: u16) {
            let base = self.desc_base + idx as u64 * 16;
            assert!(self.ram.write_u64(base, addr));
            assert!(self.ram.write_u32(base + 8, len));
            assert!(self.ram.write_u16(base + 12, flags));
            assert!(self.ram.write_u16(base + 14, next));
        }

        fn set_avail(&mut self, idx: u16, head: u16) {
            // avail ring: flags u16, idx u16, ring[] u16.
            assert!(self.ram.write_u16(self.avail_base + 2, idx + 1));
            assert!(self
                .ram
                .write_u16(self.avail_base + 4 + (idx as u64 % 256) * 2, head));
        }

        fn used_entry(&self, slot: usize) -> (u32, u32) {
            let base = self.used_base + 4 + slot as u64 * 8;
            (
                self.ram.read_u32(base).unwrap(),
                self.ram.read_u32(base + 4).unwrap(),
            )
        }

        fn used_idx(&self) -> u16 {
            self.ram.read_u16(self.used_base + 2).unwrap()
        }
    }

    const BUF: u64 = crate::RAM_BASE + 0x4000;

    #[test]
    fn transport_registers_identify_the_device() {
        // Legacy is the default: version 1, like QEMU on Joel's box.
        let mut blk = VirtioMmio::new(VirtioDeviceKind::Block);
        assert_eq!(blk.read(0x000), VIRTIO_MAGIC);
        assert_eq!(blk.read(0x004), VIRTIO_VERSION_LEGACY);
        assert_eq!(blk.read(0x008), 2);
        let mut gpu = VirtioMmio::new(VirtioDeviceKind::Gpu);
        assert_eq!(gpu.read(0x008), 16);
        let mut input = VirtioMmio::new(VirtioDeviceKind::Input);
        assert_eq!(input.read(0x008), 18);
        // QueueNumMax is the device's max, not the programmed size.
        blk.write(0x030, 0);
        blk.write(0x038, 128);
        assert_eq!(blk.read(0x038), 128);
        assert_eq!(blk.read(0x034), VIRTIO_QUEUE_NUM_MAX as u32);
        // QueueAlign round-trips; QueueReady is meaningless in
        // legacy mode (queues activate through QueuePFN).
        blk.write(0x03c, 4096);
        assert_eq!(blk.read(0x03c), 4096);
        assert_eq!(blk.read(0x044), 0);
        // Status lives at 0x070 now; write of 0 resets the device.
        blk.write(0x070, 0xf);
        assert_eq!(blk.status, 0xf);
        blk.write(0x070, 0);
        assert_eq!(blk.status, 0);
        // A reset restores the legacy defaults; the page
        // shift/size were never written here, so they stay 0. (A
        // GuestPageSize written before a reset SURVIVES it — see
        // the Linux legacy-blk test in system.rs — because QEMU's
        // soft reset leaves the transport registers alone.)
        assert_eq!(blk.guest_page_shift, 0);
        assert_eq!(blk.guest_page_size, 0);
        // Modern mode: version 2, VERSION_1 offered in the high bank.
        let mut modern = VirtioMmio::new_modern(VirtioDeviceKind::Block);
        assert_eq!(modern.read(0x004), VIRTIO_VERSION_MODERN);
        modern.write(0x014, 1);
        assert_eq!(modern.read(0x010), 1); // VERSION_1 is bit 32
        modern.write(0x014, 0);
        assert_eq!(modern.read(0x010), 1 << 9); // FLUSH is bit 9
                                                // QueueReady round-trips in modern mode.
        modern.write(0x030, 0);
        modern.write(0x044, 1);
        assert_eq!(modern.read(0x044), 1);
        // Legacy blk offers FLUSH but not VERSION_1.
        let mut legacy_blk = VirtioMmio::new(VirtioDeviceKind::Block);
        legacy_blk.write(0x014, 1);
        assert_eq!(legacy_blk.read(0x010), 0);
        legacy_blk.write(0x014, 0);
        assert_eq!(legacy_blk.read(0x010), 1 << 9);
    }

    #[test]
    fn legacy_used_offset_matches_the_driver() {
        // Same formula as RustOS's legacy_used_offset: the device
        // and the driver must derive the same used-ring address
        // from the block's PFN.
        assert_eq!(legacy_used_offset(16), 4096);
        assert_eq!(legacy_used_offset(64), 4096);
        assert_eq!(legacy_used_offset(8), 4096);
        assert_eq!(legacy_used_offset(256), 8192);
    }

    #[test]
    fn legacy_queue_pfn_programs_desc_avail_used() {
        let mut blk = VirtioMmio::new(VirtioDeviceKind::Block);
        // RustOS's setup_queue_legacy(0, 16, block): QueueSel,
        // QueueNum, QueueAlign, GuestPageSize, QueuePFN.
        blk.write(0x030, 0);
        blk.write(0x038, 16);
        blk.write(0x03c, 4096);
        assert_eq!(blk.read(0x028), 0); // not yet written
        blk.write(0x028, 4096);
        assert_eq!(blk.read(0x028), 4096);
        assert_eq!(blk.guest_page_shift, 12);
        let block = crate::RAM_BASE + 0x4000;
        blk.write(0x040, (block >> 12) as u32);
        let q = &blk.queues[0];
        assert!(q.ready);
        assert_eq!(q.desc_addr, block);
        assert_eq!(q.avail_addr, block + 16 * 16);
        assert_eq!(q.used_addr, block + 4096);
        // Without the GuestPageSize write the PFN is used raw
        // (QEMU's behaviour when the driver skips it — boot19's
        // timeouts: the queue lands at the raw PFN).
        let mut blk2 = VirtioMmio::new(VirtioDeviceKind::Block);
        blk2.write(0x030, 0);
        blk2.write(0x038, 16);
        blk2.write(0x040, (block >> 12) as u32);
        assert_eq!(blk2.queues[0].desc_addr, block >> 12);
    }

    #[test]
    fn blk_read_and_write_round_trip() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        // Request: header (desc 0) + data (desc 1, writable) + status
        // (desc 2, writable). Header: type READ (0), sector 2.
        // Buffers must not overlap: data spans 0x4100..0x4300, so the
        // status byte lives at 0x4300, not inside the data buffer.
        let hdr = BUF;
        let data = BUF + 0x100;
        let status = BUF + 0x300;
        h.poke(hdr, &{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&2u64.to_le_bytes());
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&h.ram, &mut h.mmio);
        assert_eq!(h.peek_u8(status), 0); // status OK
        assert!(h.peek(data, 512).iter().all(|&b| b == 0xaa));
        // Used length is the bytes the device *wrote* (spec §2.6.8):
        // the data buffer plus the status byte — not the readable
        // request header (the old code summed the whole chain,
        // 16 + 512 + 1, and the guest rejected every request).
        assert_eq!(h.used_entry(0), (0, 512 + 1));
        assert_eq!(h.used_idx(), 1);
        assert_eq!(h.mmio.interrupt_status & 1, 1);

        // Now a WRITE to sector 1: data buffer is readable.
        let hdr2 = BUF + 0x400;
        let data2 = BUF + 0x500;
        let status2 = BUF + 0x700;
        let pattern: Vec<u8> = (0..512).map(|i| (i & 0xff) as u8).collect();
        h.poke(data2, &pattern);
        h.poke(hdr2, &{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&1u32.to_le_bytes());
            b[8..16].copy_from_slice(&1u64.to_le_bytes());
            b
        });
        h.set_desc(3, hdr2, 16, VIRTQ_DESC_F_NEXT, 4);
        h.set_desc(4, data2, 512, VIRTQ_DESC_F_NEXT, 5);
        h.set_desc(5, status2, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(3);
        process_blk_queue(&h.ram, &mut h.mmio);
        assert_eq!(h.peek_u8(status2), 0);
        let disk = &h.mmio.blk.as_ref().unwrap().disk;
        assert_eq!(disk[512], 0);
        assert_eq!(disk[512 + 511], 255);
        // A write: the device wrote only the status byte.
        assert_eq!(h.used_entry(1), (3, 1));
        assert_eq!(h.used_idx(), 2);
    }

    #[test]
    fn blk_read_past_end_fails_with_status() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0; 512]);
        let hdr = BUF;
        let data = BUF + 0x100;
        let status = BUF + 0x300;
        h.poke(hdr, &{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&5u64.to_le_bytes()); // sector 5: past end
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&h.ram, &mut h.mmio);
        assert_eq!(h.peek_u8(status), 1);
    }

    /// Build a GPU command chain: desc 0 = request buffer, desc 1 =
    /// response buffer (writable). Returns the response buffer address.
    fn gpu_cmd(h: &mut QueueHarness, req: &[u8], resp_len: u32) -> u64 {
        let req_addr = BUF;
        let resp_addr = BUF + 0x1000;
        h.poke(req_addr, req);
        h.set_desc(0, req_addr, req.len() as u32, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, resp_addr, resp_len, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        resp_addr
    }

    fn gpu_hdr(cmd: u32) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..4].copy_from_slice(&cmd.to_le_bytes());
        b
    }

    #[test]
    fn gpu_2d_create_scanout_transfer() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Gpu);
        // CREATE_2D: resource 7, format 1 (BGRX), 4x2.
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_2D).to_vec();
        req.extend_from_slice(&7u32.to_le_bytes());
        req.extend_from_slice(&1u32.to_le_bytes());
        req.extend_from_slice(&4u32.to_le_bytes());
        req.extend_from_slice(&2u32.to_le_bytes());
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(h.peek(resp, 4).try_into().unwrap()),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        assert!(h.mmio.gpu.as_ref().unwrap().resources.contains_key(&7));

        // SET_SCANOUT: rect 4x2, resource 7.
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_SET_SCANOUT).to_vec();
        req.extend_from_slice(&0u32.to_le_bytes()); // rect x
        req.extend_from_slice(&0u32.to_le_bytes()); // rect y
        req.extend_from_slice(&4u32.to_le_bytes()); // rect w
        req.extend_from_slice(&2u32.to_le_bytes()); // rect h
        req.extend_from_slice(&0u32.to_le_bytes()); // scanout id
        req.extend_from_slice(&7u32.to_le_bytes()); // resource id
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(h.peek(resp, 4).try_into().unwrap()),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        let gpu = h.mmio.gpu.as_ref().unwrap();
        assert!(gpu.has_scanout);
        assert_eq!(gpu.scanout_width, 4);
        assert_eq!(gpu.scanout_height, 2);

        // ATTACH_BACKING: resource 7, 1 entry -> a 4x2x4 = 32-byte page.
        let backing = BUF + 0x2000;
        let pattern: Vec<u8> = (0..32).map(|i| (i + 1) as u8).collect();
        h.poke(backing, &pattern);
        let entries = BUF + 0x3000;
        h.poke(entries, &backing.to_le_bytes());
        h.poke(entries + 8, &32u32.to_le_bytes());
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING).to_vec();
        req.extend_from_slice(&7u32.to_le_bytes());
        req.extend_from_slice(&1u32.to_le_bytes());
        // Second descriptor: the entries array.
        let req_addr = BUF;
        h.poke(req_addr, &req);
        h.set_desc(0, req_addr, req.len() as u32, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, entries, 16, VIRTQ_DESC_F_NEXT, 2);
        let resp_addr = BUF + 0x1000;
        h.set_desc(2, resp_addr, 24, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_gpu_queue(&h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(h.peek(resp_addr, 4).try_into().unwrap()),
            VIRTIO_GPU_RESP_OK_NODATA
        );

        // TRANSFER_TO_HOST_2D: rect 4x2, resource 7.
        let mut req = gpu_hdr(VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D).to_vec();
        req.extend_from_slice(&0u32.to_le_bytes()); // x
        req.extend_from_slice(&0u32.to_le_bytes()); // y
        req.extend_from_slice(&4u32.to_le_bytes()); // w
        req.extend_from_slice(&2u32.to_le_bytes()); // h
        req.extend_from_slice(&0u64.to_le_bytes()); // offset
        req.extend_from_slice(&7u32.to_le_bytes()); // resource id
        req.extend_from_slice(&0u32.to_le_bytes()); // padding
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(h.peek(resp, 4).try_into().unwrap()),
            VIRTIO_GPU_RESP_OK_NODATA
        );
        let gpu = h.mmio.gpu.as_ref().unwrap();
        assert_eq!(gpu.scanout_pixels[0], 1);
        assert_eq!(gpu.scanout_pixels[31], 32);
    }

    #[test]
    fn gpu_display_info_and_3d_rejected() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Gpu);
        // GET_DISPLAY_INFO: 416-byte response (spec §5.7.6:
        // header + num_scanouts + flags + 16 entries of 24).
        let req = gpu_hdr(VIRTIO_GPU_CMD_GET_DISPLAY_INFO).to_vec();
        let resp = gpu_cmd(&mut h, &req, 416);
        process_gpu_queue(&h.ram, &mut h.mmio);
        let rtype = u32::from_le_bytes(h.peek(resp, 4).try_into().unwrap());
        assert_eq!(rtype, VIRTIO_GPU_RESP_OK_DISPLAY_INFO);
        assert_eq!(
            u32::from_le_bytes(h.peek(resp + 24, 4).try_into().unwrap()),
            1 // num_scanouts
        );
        // Entry 0 at offset 32: rect x, y, w, h, enabled, flags.
        assert_eq!(
            u32::from_le_bytes(h.peek(resp + 40, 4).try_into().unwrap()),
            1024
        );
        assert_eq!(
            u32::from_le_bytes(h.peek(resp + 44, 4).try_into().unwrap()),
            768
        );
        assert_eq!(
            u32::from_le_bytes(h.peek(resp + 48, 4).try_into().unwrap()),
            1 // enabled
        );
        assert_eq!(h.used_entry(0).1, 416); // used length is the full response
                                            // An unknown / 3D command returns ERR_UNSPEC.
        let req = gpu_hdr(0x200).to_vec(); // VIRTIO_GPU_CMD_CTX_CREATE
        let resp = gpu_cmd(&mut h, &req, 24);
        process_gpu_queue(&h.ram, &mut h.mmio);
        assert_eq!(
            u32::from_le_bytes(h.peek(resp, 4).try_into().unwrap()),
            VIRTIO_GPU_RESP_ERR_UNSPEC
        );
    }

    #[test]
    fn input_events_delivered_to_guest_queue() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Input);
        h.mmio
            .input
            .as_mut()
            .unwrap()
            .push(InputEvent::key(30, true)); // KEY_A press
        h.mmio.input.as_mut().unwrap().push(InputEvent::touch(true)); // BTN_TOUCH 330
                                                                      // Two writable buffers, one per event.
        let buf0 = BUF;
        let buf1 = BUF + 0x100;
        h.set_desc(0, buf0, 8, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, buf1, 8, VIRTQ_DESC_F_WRITE, 0);
        h.set_avail(0, 0);
        // avail idx must cover both buffers: two entries in the ring.
        assert!(h.ram.write_u16(crate::RAM_BASE + 0x2002, 2));
        assert!(h.ram.write_u16(crate::RAM_BASE + 0x2006, 1));
        let n = process_input_queue(&h.ram, &mut h.mmio);
        assert_eq!(n, 2);
        let ev0 = h.peek(buf0, 8);
        assert_eq!(u16::from_le_bytes([ev0[0], ev0[1]]), 1); // EV_KEY
        assert_eq!(u16::from_le_bytes([ev0[2], ev0[3]]), 30);
        assert_eq!(i32::from_le_bytes(ev0[4..8].try_into().unwrap()), 1);
        let ev1 = h.peek(buf1, 8);
        assert_eq!(u16::from_le_bytes([ev1[2], ev1[3]]), 330); // BTN_TOUCH
        assert_eq!(h.used_idx(), 2);
        assert!(h.mmio.input.as_ref().unwrap().pending.is_empty());
    }

    #[test]
    fn blk_disk_survives_a_device_reset() {
        // The guest's init reset (Status = 0) is the first step of
        // every driver's bring-up: it must clear negotiated state
        // without unmounting the disk. Before this fix the reset
        // recreated the block state empty, so the capacity read
        // back 0 and every read failed OutOfRange.
        let mut blk = VirtioMmio::new(VirtioDeviceKind::Block);
        blk.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        assert_eq!(blk.blk.as_ref().unwrap().capacity_sectors, 4);
        blk.write(0x070, 0); // Status = 0: reset
        assert_eq!(blk.status, 0);
        assert_eq!(blk.blk.as_ref().unwrap().capacity_sectors, 4);
        assert_eq!(blk.blk.as_ref().unwrap().disk.len(), 512 * 4);
        assert!(blk.blk.as_ref().unwrap().disk.iter().all(|&b| b == 0xaa));
    }

    #[test]
    fn blk_read_round_trip_through_legacy_queue_setup() {
        // The same READ as blk_read_and_write_round_trip, but the
        // queue is programmed the legacy way (QueuePFN), as
        // RustOS's setup_queue_legacy does. Buffers live at
        // 0x8000+ so they cannot overlap the queue block at 0x4000.
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        h.legacy_setup(16);
        let hdr = crate::RAM_BASE + 0x8000;
        let data = hdr + 0x100;
        let status = hdr + 0x300;
        h.poke(hdr, &{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&2u64.to_le_bytes());
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&h.ram, &mut h.mmio);
        assert_eq!(h.peek_u8(status), 0); // status OK
        assert!(h.peek(data, 512).iter().all(|&b| b == 0xaa));
        // Used length is the bytes the device wrote (data + status),
        // not the whole chain including the readable header.
        assert_eq!(h.used_entry(0), (0, 512 + 1));
        assert_eq!(h.used_idx(), 1);
        assert_eq!(h.mmio.interrupt_status & 1, 1);
    }

    #[test]
    fn blk_read_round_trip_through_modern_queue_setup() {
        // The same READ, programmed the modern way through the
        // registers (Desc/Avail/Used + QueueReady at the new
        // offsets), pinning the modern register map too.
        let mut h = QueueHarness::new(VirtioDeviceKind::Block);
        h.mmio = VirtioMmio::new_modern(VirtioDeviceKind::Block);
        h.mmio.blk.as_mut().unwrap().set_disk(vec![0xaa; 512 * 4]);
        h.mmio.write(0x030, 0);
        h.mmio.write(0x038, 16);
        h.mmio.write(0x080, (crate::RAM_BASE + 0x1000) as u32);
        h.mmio.write(0x084, 0);
        h.mmio.write(0x090, (crate::RAM_BASE + 0x2000) as u32);
        h.mmio.write(0x094, 0);
        h.mmio.write(0x0a0, (crate::RAM_BASE + 0x3000) as u32);
        h.mmio.write(0x0a4, 0);
        h.mmio.write(0x044, 1);
        assert!(h.mmio.queues[0].ready);
        let hdr = BUF;
        let data = BUF + 0x100;
        let status = BUF + 0x300;
        h.poke(hdr, &{
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&0u32.to_le_bytes());
            b[8..16].copy_from_slice(&2u64.to_le_bytes());
            b
        });
        h.set_desc(0, hdr, 16, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc(1, data, 512, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 2);
        h.set_desc(2, status, 1, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_blk_queue(&h.ram, &mut h.mmio);
        assert_eq!(h.peek_u8(status), 0);
        assert!(h.peek(data, 512).iter().all(|&b| b == 0xaa));
        assert_eq!(h.used_idx(), 1);
    }

    #[test]
    fn input_config_reports_a_keyboard() {
        let mut input = VirtioMmio::new(VirtioDeviceKind::Input);
        // ID_NAME: size 17, payload "rv64emu keyboard\0".
        input.write(0x100, 0x01);
        assert_eq!(input.read(0x100) & 0xff, 0x01);
        assert_eq!((input.read(0x100) >> 16) & 0xff, 17);
        assert_eq!(&input.read(0x108).to_le_bytes(), b"rv64");
        assert_eq!(&input.read(0x10c).to_le_bytes(), b"emu ");
        // EV_KEY bitmap: 96 bytes, every key code advertised.
        input.write(0x100, 0x11 | (1 << 8));
        assert_eq!((input.read(0x100) >> 16) & 0xff, 96);
        assert_eq!(input.read(0x108), 0xffff_ffff);
        assert_eq!(input.read(0x108 + 92), 0xffff_ffff);
        // EV_SYN bitmap: one byte, bit 0 (SYN_REPORT).
        input.write(0x100, 0x11);
        assert_eq!((input.read(0x100) >> 16) & 0xff, 1);
        assert_eq!(input.read(0x108) & 0xff, 0x01);
        // EV_ABS: nothing — a keyboard has no absolute axes, so
        // the guest classifies this as a keyboard, not a mouse.
        input.write(0x100, 0x11 | (3 << 8));
        assert_eq!((input.read(0x100) >> 16) & 0xff, 0);
        // Unknown selection: size 0.
        input.write(0x100, 0x42);
        assert_eq!((input.read(0x100) >> 16) & 0xff, 0);
    }

    // -- virtio-net / virtio-rng (Stage 5) --------------------

    #[test]
    fn net_device_identifies_and_negotiates_features() {
        let mut net = VirtioMmio::new(VirtioDeviceKind::Net);
        assert_eq!(net.read(0x008), 1);
        // Legacy: MAC + STATUS, no VERSION_1.
        net.write(0x014, 1);
        assert_eq!(net.read(0x010), 0);
        net.write(0x014, 0);
        assert_eq!(
            net.read(0x010),
            (VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS) as u32
        );
        // Modern: VERSION_1 in the high bank.
        let mut modern = VirtioMmio::new_modern(VirtioDeviceKind::Net);
        assert_eq!(modern.read(0x004), VIRTIO_VERSION_MODERN);
        modern.write(0x014, 1);
        assert_eq!(modern.read(0x010), 1);
        modern.write(0x014, 0);
        assert_eq!(
            modern.read(0x010),
            (VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS) as u32
        );
        // Config: MAC at 0, link-up status at 6, one queue
        // pair at 8, MTU 1500 at 10.
        assert_eq!(&net.read(0x100).to_le_bytes(), b"\x52\x54\x00\x12");
        assert_eq!(&net.read(0x104).to_le_bytes(), b"\x34\x56\x01\x00");
        assert_eq!(net.read(0x108) & 0xffff, 1); // max_virtqueue_pairs
        assert_eq!(net.read(0x108) >> 16, 1500); // mtu
        assert_eq!(net.read(0x10c), 0);
        // Config is read-only: a write does not change the MAC.
        net.write(0x100, 0xdead_beef);
        assert_eq!(&net.read(0x100).to_le_bytes(), b"\x52\x54\x00\x12");
    }

    #[test]
    fn rng_device_identifies() {
        let mut rng = VirtioMmio::new(VirtioDeviceKind::Rng);
        assert_eq!(rng.read(0x008), 4);
        rng.write(0x014, 0);
        assert_eq!(rng.read(0x010), 0); // no device features
        let mut modern = VirtioMmio::new_modern(VirtioDeviceKind::Rng);
        modern.write(0x014, 1);
        assert_eq!(modern.read(0x010), 1); // VERSION_1 only
                                           // No config space.
        assert_eq!(rng.read(0x100), 0);
        assert_eq!(rng.read(0x104), 0);
    }

    /// Net harness addresses for the TX queue (queue 1), kept
    /// clear of the queue-0 rings and the BUF buffers.
    const TX_DESC: u64 = crate::RAM_BASE + 0x5000;
    const TX_AVAIL: u64 = crate::RAM_BASE + 0x6000;
    const TX_USED: u64 = crate::RAM_BASE + 0x7000;

    #[test]
    fn net_tx_loops_back_to_rx() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Net);
        h.mmio.net.as_mut().unwrap().backend = NetBackend::Loopback;
        h.setup_q(1, TX_DESC, TX_AVAIL, TX_USED);
        // RX buffer (queue 0, writable, 2048 bytes) at BUF+0x800.
        let rx_buf = BUF + 0x800;
        h.set_desc(0, rx_buf, 2048, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        // TX chain (queue 1): 10-byte legacy header + a frame
        // split across two readable descriptors.
        let frame: Vec<u8> = (0..100u8).collect();
        let hdr = BUF;
        let data = BUF + 0x100;
        h.poke(hdr, &[0u8; 10]);
        h.poke(data, &frame);
        h.set_desc_q(TX_DESC, 0, hdr, 10, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc_q(TX_DESC, 1, data, 100, 0, 0);
        h.set_avail_q(TX_AVAIL, 0, 0);
        process_net_queues(&h.ram, &mut h.mmio);
        let net = h.mmio.net.as_ref().unwrap();
        assert_eq!(net.tx_frames, 1);
        assert_eq!(net.rx_frames, 1);
        assert!(net.pending_rx.is_empty());
        // TX completion writes nothing back.
        assert_eq!(h.used_entry_q(TX_USED, 0), (0, 0));
        assert_eq!(h.used_idx_q(TX_USED), 1);
        // RX got a zeroed 10-byte header plus the frame.
        assert_eq!(h.used_entry(0), (0, 10 + 100));
        assert_eq!(h.used_idx(), 1);
        let got = h.peek(rx_buf, 110);
        assert_eq!(&got[..10], &[0u8; 10]);
        assert_eq!(&got[10..], &frame[..]);
        assert_ne!(h.mmio.interrupt_status & 1, 0);
    }

    #[test]
    fn net_modern_header_is_12_bytes() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Net);
        h.mmio.net.as_mut().unwrap().backend = NetBackend::Loopback;
        // Negotiate VERSION_1 like a modern guest: the high
        // feature bank bit 32 lands in driver_features.
        h.mmio.write(0x024, 1);
        h.mmio.write(0x020, 1);
        assert_eq!(h.mmio.net_hdr_len(), 12);
        h.setup_q(1, TX_DESC, TX_AVAIL, TX_USED);
        let rx_buf = BUF + 0x800;
        h.set_desc(0, rx_buf, 2048, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        let frame = vec![0xabu8; 20];
        h.poke(BUF, &[0u8; 12]);
        h.poke(BUF + 0x100, &frame);
        h.set_desc_q(TX_DESC, 0, BUF, 12, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc_q(TX_DESC, 1, BUF + 0x100, 20, 0, 0);
        h.set_avail_q(TX_AVAIL, 0, 0);
        process_net_queues(&h.ram, &mut h.mmio);
        assert_eq!(h.used_entry(0), (0, 12 + 20));
        assert_eq!(&h.peek(rx_buf, 32)[12..], &frame[..]);
    }

    #[test]
    fn net_injected_frame_is_delivered_and_oversize_is_dropped() {
        // Inject path: a host/NAT backend would call this; the
        // frame must reach the guest's RX buffer, and nothing
        // else ever receives it (no host LAN: the only sink for
        // a frame is pending_rx -> RX).
        let mut h = QueueHarness::new(VirtioDeviceKind::Net);
        let frame = vec![0x11u8; 64];
        assert!(h.mmio.inject_net_frame(frame.clone()));
        let rx_buf = BUF + 0x800;
        h.set_desc(0, rx_buf, 2048, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_net_queues(&h.ram, &mut h.mmio);
        assert_eq!(h.used_entry(0), (0, 10 + 64));
        assert_eq!(&h.peek(rx_buf, 74)[10..], &frame[..]);
        assert!(h.mmio.net.as_ref().unwrap().pending_rx.is_empty());

        // Too-small RX buffer: the frame is dropped, the buffer
        // is not consumed, and the drop is counted.
        let mut h = QueueHarness::new(VirtioDeviceKind::Net);
        assert!(h.mmio.inject_net_frame(vec![0x22u8; 100]));
        h.set_desc(0, BUF + 0x800, 16, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_net_queues(&h.ram, &mut h.mmio);
        let net = h.mmio.net.as_ref().unwrap();
        assert_eq!(net.rx_dropped, 1);
        assert_eq!(net.rx_frames, 0);
        assert_eq!(h.used_idx(), 0);
        assert!(net.pending_rx.is_empty());
        // A non-net device refuses injection.
        let mut blk = VirtioMmio::new(VirtioDeviceKind::Block);
        assert!(!blk.inject_net_frame(vec![1, 2, 3]));
    }

    /// The guest's MAC / IP in the net tests (RustOS's static
    /// address plan: 10.0.2.15 via gateway 10.0.2.2).
    const GUEST_MAC: [u8; 6] = VIRTIO_NET_DEFAULT_MAC;
    const GUEST_IP: [u8; 4] = [10, 0, 2, 15];

    /// An ARP request for `target_ip` from the guest.
    fn arp_request(target_ip: [u8; 4]) -> Vec<u8> {
        let mut f = Vec::with_capacity(42);
        f.extend_from_slice(&[0xff; 6]); // broadcast
        f.extend_from_slice(&GUEST_MAC);
        f.extend_from_slice(&0x0806u16.to_be_bytes());
        f.extend_from_slice(&1u16.to_be_bytes()); // htype ethernet
        f.extend_from_slice(&0x0800u16.to_be_bytes()); // ptype ipv4
        f.push(6);
        f.push(4);
        f.extend_from_slice(&1u16.to_be_bytes()); // opcode request
        f.extend_from_slice(&GUEST_MAC);
        f.extend_from_slice(&GUEST_IP);
        f.extend_from_slice(&[0; 6]);
        f.extend_from_slice(&target_ip);
        f
    }

    /// An ICMP echo request to `dst_ip` with `payload`.
    fn icmp_echo_request(dst_ip: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut icmp = Vec::with_capacity(8 + payload.len());
        icmp.push(8); // echo request
        icmp.push(0);
        icmp.extend_from_slice(&[0, 0]); // checksum (filled below)
        icmp.extend_from_slice(&0x1234u16.to_be_bytes()); // id
        icmp.extend_from_slice(&0x0001u16.to_be_bytes()); // seq
        icmp.extend_from_slice(payload);
        let c = inet_checksum(&icmp);
        icmp[2..4].copy_from_slice(&c.to_be_bytes());
        let total = (20 + icmp.len()) as u16;
        let mut ip = Vec::with_capacity(20);
        ip.push(0x45);
        ip.push(0);
        ip.extend_from_slice(&total.to_be_bytes());
        ip.extend_from_slice(&0x0001u16.to_be_bytes()); // id
        ip.extend_from_slice(&0x4000u16.to_be_bytes()); // DF
        ip.push(64); // ttl
        ip.push(1); // ICMP
        ip.extend_from_slice(&[0, 0]); // checksum (filled below)
        ip.extend_from_slice(&GUEST_IP);
        ip.extend_from_slice(&dst_ip);
        let c = inet_checksum(&ip);
        ip[10..12].copy_from_slice(&c.to_be_bytes());
        let mut f = Vec::with_capacity(14 + total as usize);
        f.extend_from_slice(&VIRTIO_NET_GATEWAY_MAC);
        f.extend_from_slice(&GUEST_MAC);
        f.extend_from_slice(&0x0800u16.to_be_bytes());
        f.extend_from_slice(&ip);
        f.extend_from_slice(&icmp);
        f
    }

    /// Submit one TX frame on queue 1 (10-byte legacy header +
    /// frame, descriptors 0/1) as avail entry `tx_slot`, with
    /// the TX queue laid out at TX_DESC / TX_AVAIL / TX_USED.
    fn send_tx_frame(h: &mut QueueHarness, tx_slot: u16, frame: &[u8]) {
        h.poke(BUF, &[0u8; 10]);
        h.poke(BUF + 0x100, frame);
        h.set_desc_q(TX_DESC, 0, BUF, 10, VIRTQ_DESC_F_NEXT, 1);
        h.set_desc_q(TX_DESC, 1, BUF + 0x100, frame.len() as u32, 0, 0);
        h.set_avail_q(TX_AVAIL, tx_slot, 0);
    }

    /// Post one RX buffer (queue 0, descriptor `idx`) of 2048
    /// bytes at BUF + 0x800 + idx * 0x800.
    fn post_rx_buf(h: &mut QueueHarness, idx: u16) {
        let rx_buf = BUF + 0x800 + idx as u64 * 0x800;
        h.set_desc(idx, rx_buf, 2048, VIRTQ_DESC_F_WRITE, 0);
        h.submit(idx);
    }

    #[test]
    fn net_gateway_answers_arp_for_its_ip() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Net);
        assert_eq!(h.mmio.net.as_ref().unwrap().backend, NetBackend::Gateway);
        h.setup_q(1, TX_DESC, TX_AVAIL, TX_USED);
        post_rx_buf(&mut h, 0);
        send_tx_frame(&mut h, 0, &arp_request(VIRTIO_NET_GATEWAY_IP));
        process_net_queues(&h.ram, &mut h.mmio);
        let net = h.mmio.net.as_ref().unwrap();
        assert_eq!(net.tx_frames, 1);
        assert_eq!(net.rx_frames, 1);
        assert!(net.pending_rx.is_empty());
        // TX completion writes nothing back.
        assert_eq!(h.used_entry_q(TX_USED, 0), (0, 0));
        assert_eq!(h.used_idx_q(TX_USED), 1);
        // One RX completion: the 42-byte ARP reply (used
        // length = 10-byte header + 42).
        assert_eq!(h.used_entry(0), (0, 10 + 42));
        assert_eq!(h.used_idx(), 1);
        let reply = h.peek(BUF + 0x800, 10 + 42)[10..].to_vec();
        assert_eq!(reply.len(), 42);
        assert_eq!(&reply[0..6], &GUEST_MAC); // dst = guest
        assert_eq!(&reply[6..12], &VIRTIO_NET_GATEWAY_MAC);
        assert_eq!(u16::from_be_bytes([reply[12], reply[13]]), 0x0806);
        assert_eq!(u16::from_be_bytes([reply[20], reply[21]]), 2); // reply
        assert_eq!(&reply[22..28], &VIRTIO_NET_GATEWAY_MAC);
        assert_eq!(&reply[28..32], &VIRTIO_NET_GATEWAY_IP);
        assert_eq!(&reply[32..38], &GUEST_MAC);
        assert_eq!(&reply[38..42], &GUEST_IP);
        assert_ne!(h.mmio.interrupt_status & 1, 0);
    }

    #[test]
    fn net_gateway_answers_icmp_echo_to_its_ip() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Net);
        h.setup_q(1, TX_DESC, TX_AVAIL, TX_USED);
        // ARP first (the stack learns the gateway MAC), then
        // the echo request — both through the same queues.
        post_rx_buf(&mut h, 0);
        send_tx_frame(&mut h, 0, &arp_request(VIRTIO_NET_GATEWAY_IP));
        process_net_queues(&h.ram, &mut h.mmio);
        post_rx_buf(&mut h, 1);
        let echo = icmp_echo_request(VIRTIO_NET_GATEWAY_IP, b"hello");
        send_tx_frame(&mut h, 1, &echo);
        process_net_queues(&h.ram, &mut h.mmio);
        assert_eq!(h.used_idx_q(TX_USED), 2);
        assert_eq!(h.used_idx(), 2);
        let reply = h.peek(BUF + 0x1000, 10 + 14 + 20 + 13)[10..].to_vec();
        assert_eq!(u16::from_be_bytes([reply[12], reply[13]]), 0x0800);
        // IP: src/dst swapped, checksum valid (summing a
        // correct header, checksum included, gives 0).
        assert_eq!(&reply[26..30], &VIRTIO_NET_GATEWAY_IP); // src
        assert_eq!(&reply[30..34], &GUEST_IP); // dst
        assert_eq!(inet_checksum(&reply[14..34]), 0);
        // ICMP: type 0 (reply), same id/seq/payload,
        // checksum valid.
        let icmp = &reply[34..];
        assert_eq!(icmp[0], 0);
        assert_eq!(u16::from_be_bytes([icmp[4], icmp[5]]), 0x1234);
        assert_eq!(&icmp[8..], b"hello");
        assert_eq!(inet_checksum(icmp), 0);
    }

    #[test]
    fn net_gateway_ignores_other_hosts() {
        let mut h = QueueHarness::new(VirtioDeviceKind::Net);
        h.setup_q(1, TX_DESC, TX_AVAIL, TX_USED);
        post_rx_buf(&mut h, 0);
        // ARP for another host: TX completes, no reply.
        send_tx_frame(&mut h, 0, &arp_request([10, 0, 2, 3]));
        process_net_queues(&h.ram, &mut h.mmio);
        assert_eq!(h.used_idx_q(TX_USED), 1);
        assert_eq!(h.used_idx(), 0);
        // ICMP to another host: same.
        send_tx_frame(&mut h, 1, &icmp_echo_request([10, 0, 2, 3], b"hi"));
        process_net_queues(&h.ram, &mut h.mmio);
        assert_eq!(h.used_idx_q(TX_USED), 2);
        assert_eq!(h.used_idx(), 0);
        let net = h.mmio.net.as_ref().unwrap();
        assert_eq!(net.tx_frames, 2);
        assert_eq!(net.rx_frames, 0);
    }

    #[test]
    fn net_mac_and_backend_survive_reset() {
        let mut net = VirtioMmio::new(VirtioDeviceKind::Net);
        net.net
            .as_mut()
            .unwrap()
            .set_mac([0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]);
        net.net.as_mut().unwrap().backend = NetBackend::Loopback;
        net.write(0x070, 0x9); // FEATURES_OK etc.
        net.write(0x070, 0); // Status = 0: reset
        assert_eq!(net.status, 0);
        assert_eq!(
            net.net.as_ref().unwrap().mac,
            [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc]
        );
        assert_eq!(net.net.as_ref().unwrap().backend, NetBackend::Loopback);
        assert_eq!(net.read(0x100).to_le_bytes(), [0x52, 0x54, 0x00, 0xaa]);
    }

    #[test]
    fn rng_fills_buffers_with_test_seed_and_host_entropy() {
        // Deterministic path: the buffer must equal the
        // xorshift stream from the seed, and a second fill
        // must continue the stream (not repeat it).
        let mut h = QueueHarness::new(VirtioDeviceKind::Rng);
        h.mmio.set_rng_test_seed(42);
        h.set_desc(0, BUF, 64, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_rng_queue(&h.ram, &mut h.mmio);
        assert_eq!(h.used_entry(0), (0, 64));
        assert_eq!(h.used_idx(), 1);
        let mut seed = 42u64;
        let mut expected = vec![0u8; 64];
        xorshift_fill(&mut seed, &mut expected);
        assert_eq!(h.peek(BUF, 64), expected);
        // Second request continues the stream.
        h.set_desc(1, BUF + 0x100, 16, VIRTQ_DESC_F_WRITE, 0);
        h.submit(1);
        process_rng_queue(&h.ram, &mut h.mmio);
        let mut expected2 = vec![0u8; 16];
        xorshift_fill(&mut seed, &mut expected2);
        assert_eq!(h.peek(BUF + 0x100, 16), expected2);

        // Host-entropy path (no seed): fills the buffer; the
        // content is unchecked — only the length is asserted.
        let mut h = QueueHarness::new(VirtioDeviceKind::Rng);
        h.set_desc(0, BUF, 32, VIRTQ_DESC_F_WRITE, 0);
        h.submit(0);
        process_rng_queue(&h.ram, &mut h.mmio);
        assert_eq!(h.used_entry(0), (0, 32));
        assert_ne!(h.mmio.interrupt_status & 1, 0);
    }
}
