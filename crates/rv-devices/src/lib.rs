//! `rv-devices` — memory-mapped devices for `rv64-emu`.
//!
//! Machine model (QEMU `virt`-inspired, ported from the proven
//! core's `devices.rs` / `memory.rs`
//! (`riscv-emulator-android/crates/rv64emu/src/`)):
//!
//! * RAM at 0x8000_0000 (default 128 MiB)
//! * 16550 UART at 0x1000_0000 ([`uart`])
//! * CLINT at 0x0200_0000 (MSIP, MTIMECMP, MTIME) ([`clint`])
//! * PLIC at 0x0C00_0000 ([`plic`])
//! * Simple framebuffer at 0x4000_0000 (regs) / 0x4001_0000 (pixels)
//!   ([`fb`])
//! * virtio-MMIO slots at 0x1000_1000 (blk), 0x1000_2000 (gpu),
//!   0x1000_3000 (input), 0x1000_4000 (net), 0x1000_5000 (rng),
//!   0x1000_6000 (snd), 0x1000_7000 (console)
//!   ([`virtio`])
//! * PCI host bridge (ECAM 0x3000_0000, PIO 0x0300_0000, high
//!   MMIO 0x4_0000_0000) with virtio-pci net (bus 0 dev 1, PLIC
//!   IRQ 32) and virtio-pci blk (bus 0 dev 2, PLIC IRQ 33)
//!   ([`pci`]) — see that module for the QEMU `virt` address
//!   map and the MSI-delivery limitation (no IMSIC, so MSI is
//!   delivered via the PLIC line).
//!
//! [`bus::SystemBus`] composes them into the physical bus
//! (implementing [`rv_core::MemoryBus`]) that the CPU's
//! [`rv_core::Sv39Memory`] translates through. [`sbi`] is the SBI
//! handler the system runner invokes for ECALLs from S/U-mode,
//! [`dtb`] builds the Linux device tree, and [`system`] is the
//! system-mode runner (bare-metal ELF boot + Linux kernel boot).

//!
//! Front ends: the GUI's emulator thread and the CLI both own
//! a [`SystemEmulator`] and drive it with run/step calls.
//! Guest output reaches the UI as events (UART/console bytes
//! to the Serial/Console panes, scanout frames to the Display
//! pane, status snapshots to the title/status bars and the
//! Debug/Performance panes); UI input returns as UART/console
//! bytes, virtio-input events and power keys. Nothing in this
//! crate knows about windows or widgets.
pub mod bus;
pub mod clint;
pub mod dtb;
pub mod fb;
pub mod gdb;
pub mod pci;
pub mod plic;
pub mod sbi;
pub mod snapshot;
pub mod system;
pub mod uart;
pub mod virtio;

pub use bus::{
    HartState, HartSuspend, PowerRequest, PowerSnapshot, SharedBus, SystemSuspend, WakeSource,
};
pub use clint::{Clint, CLINT_MAX_HARTS};
pub use fb::{FbFormat, Framebuffer};
pub use gdb::{GdbServer, GdbTarget, GDB_REG_COUNT, GDB_REG_FCSR, GDB_REG_PC};
pub use pci::{
    PciHost, PCI_ECAM_BASE, PCI_ECAM_SIZE, PCI_IRQ_BLK, PCI_IRQ_NET, PCI_MMIO64_BASE,
    PCI_MMIO64_SIZE, PCI_PIO_BASE, PCI_PIO_SIZE,
};
pub use plic::{Plic, PLIC_NUM_SOURCES};
pub use sbi::{handle_sbi, SystemCpu};
pub use snapshot::{SnapshotError, SnapshotHeader};
pub use system::{
    DebugHartSummary, ExecutionEngine, LoadError, LoadInfo, PerfStats, Segment, SnapshotInfo,
    SystemEmulator, SystemOutcome, SystemRunOptions, SystemRunResult,
};
pub use uart::Uart;
pub use virtio::{
    InputEvent, NetBackend, SndStreamState, SoundBackend, VirtioDeviceKind, VirtioMmio,
    VirtioNetState, VirtioSndState, VIRTIO_NET_DEFAULT_MAC, VIRTIO_NET_GATEWAY_IP,
    VIRTIO_NET_GATEWAY_MAC,
};

/// Guest RAM base address.
pub const RAM_BASE: u64 = 0x8000_0000;
/// Default RAM size: 128 MiB.
pub const RAM_SIZE_DEFAULT: u64 = 128 * 1024 * 1024;
/// UART base address.
pub const UART_BASE: u64 = 0x1000_0000;
/// CLINT base address.
pub const CLINT_BASE: u64 = 0x0200_0000;
/// PLIC base address.
pub const PLIC_BASE: u64 = 0x0C00_0000;
/// Framebuffer register base address.
pub const FB_BASE: u64 = 0x4000_0000;
/// Framebuffer pixel buffer base address.
pub const FB_PIXEL_BASE: u64 = 0x4001_0000;
/// Maximum framebuffer pixels (1920x1080).
pub const FB_MAX_PIXELS: usize = 1920 * 1080;
/// Framebuffer pixel buffer end (exclusive).
pub const FB_PIXEL_END: u64 = FB_PIXEL_BASE + (FB_MAX_PIXELS * 4) as u64;
/// Virtio-MMIO slot 0 base address.
pub const VIRTIO_BASE: u64 = 0x1000_1000;
/// Virtio-MMIO slot size (0x1000 per slot).
pub const VIRTIO_SLOT_SIZE: u64 = 0x1000;
/// Virtio-MMIO slot count: 0 = blk, 1 = gpu, 2 = input,
/// 3 = net, 4 = rng, 5 = snd, 6 = console.
pub const VIRTIO_SLOT_COUNT: usize = 7;
/// Where the generated DTB is placed: 1 MiB below the top of RAM.
pub const DTB_OFFSET_FROM_TOP: u64 = 1024 * 1024;
