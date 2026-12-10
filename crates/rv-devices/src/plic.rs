//! Minimal Platform-Level Interrupt Controller (PLIC).
//!
//! Ported from the proven core's `memory.rs` (`Plic`). QEMU `virt`
//! IRQ numbering: UART0 = 10, virtio slots = 1..5, PCI INTA-D =
//! 32..35 (`PCIE_IRQ` in QEMU's `virt.h`, `VIRT_IRQCHIP_NUM_SOURCES`
//! = 96). Priorities, pending, enables, threshold, claim/complete
//! for the M and S contexts of every hart: context `2*hart + 0` is
//! M, `2*hart + 1` is S (the real PLIC's layout, as QEMU `virt`
//! presents it and the RustOS kernel driver programs it — see
//! `rustos-kernel/.../riscv64/plic.rs`). Sources wired so far: the
//! UART raises IRQ 10 while its input FIFO is non-empty (so a
//! Linux guest's 8250 driver gets receive interrupts), and the
//! virtio-MMIO slots raise their lines on queue completion (see
//! `SharedBus::process_virtio_locked`); PCI devices raise
//! 32/33 on completion (see [`crate::pci`]).
//!
//! Register layout (the real PLIC's): priorities at `0x0000 +
//! 4*irq` (96 sources, so up to `0x017c`), pending at `0x1000`
//! (three words: sources 1..32, 33..64, 65..95), enable bits for
//! context `C` at `0x2000 + 0x80*C` (three 32-bit words per
//! context: word `w` holds sources `32*w+1 .. 32*w+32`),
//! threshold at `0x200000 + 0x1000*C`, claim/complete at
//! `0x200004 + 0x1000*C`. The old code put the two enables at
//! adjacent words (`0x2000`/`0x2004`), so the kernel's write to
//! hart 0's S-mode enable (`0x2080`) was silently dropped and no
//! external interrupt could ever fire — the UART RX IRQ, and with
//! it all typed input, was dead (Bug F, Round 8). The pre-PCI
//! code also modelled only 31 sources with one enable word per
//! context, so `0x2004` was not a real register at all; with 96
//! sources it is enable word 1 for context 0, and the old test
//! asserting it does nothing is updated accordingly (see the
//! `pci_irq_32_claims_through_enable_word_1` test).

/// Number of interrupt sources the PLIC models (1..95 usable;
/// source 0 is never an interrupt, as on real hardware). Matches
/// QEMU `virt` (`VIRT_IRQCHIP_NUM_SOURCES` = 96).
pub const PLIC_NUM_SOURCES: usize = 96;

pub struct Plic {
    pub priorities: [u32; PLIC_NUM_SOURCES],
    pub pending: u128,
    /// Enable bits, three words per context (context `2*hart + 0`
    /// = M, `2*hart + 1` = S). Word `w` of a context holds
    /// sources `32*w+1 .. 32*w+32`.
    pub enable: Vec<[u32; 3]>,
    /// Priority threshold, one per context.
    pub threshold: Vec<u32>,
}

impl Default for Plic {
    fn default() -> Self {
        Self::with_harts(1)
    }
}

impl Plic {
    pub fn new() -> Self {
        Self::with_harts(1)
    }

    /// A PLIC for `harts` harts: `2 * harts` contexts.
    pub fn with_harts(harts: usize) -> Self {
        let contexts = harts.max(1) * 2;
        Self {
            priorities: [0; PLIC_NUM_SOURCES],
            pending: 0,
            enable: vec![[0; 3]; contexts],
            threshold: vec![0; contexts],
        }
    }

    /// Number of harts this PLIC models.
    pub fn hart_count(&self) -> usize {
        self.enable.len() / 2
    }

    /// Context id for `hart`'s `mode` (0 = M, 1 = S).
    pub fn context(hart: usize, mode: usize) -> usize {
        hart * 2 + mode
    }

    /// Enabled sources for `context` as a 96-bit mask.
    fn enabled_mask(&self, context: usize) -> u128 {
        let Some(words) = self.enable.get(context) else {
            return 0;
        };
        (words[0] as u128) | ((words[1] as u128) << 32) | ((words[2] as u128) << 64)
    }

    /// Set or clear a pending bit for an interrupt source (1..95).
    pub fn set_pending(&mut self, source: u32, pending: bool) {
        if (1..PLIC_NUM_SOURCES as u32).contains(&source) {
            if pending {
                self.pending |= 1u128 << source;
            } else {
                self.pending &= !(1u128 << source);
            }
        }
    }

    /// Is any enabled source above threshold pending for `context`
    /// (0 = M hart 0, 1 = S hart 0, 2 = M hart 1, ...)? Used to
    /// raise MEIP/SEIP on the owning hart.
    pub fn irq_pending(&self, context: usize) -> bool {
        let enabled = self.pending & self.enabled_mask(context);
        if enabled == 0 {
            return false;
        }
        let threshold = self.threshold.get(context).copied().unwrap_or(0);
        (1..PLIC_NUM_SOURCES as u32).any(|src| {
            enabled & (1u128 << src) != 0
                && self.priorities.get(src as usize).copied().unwrap_or(0) > threshold
        })
    }

    /// Claim the lowest-numbered pending, enabled, above-threshold
    /// source for `context`. Claiming clears its pending bit (the
    /// source re-arms itself when new data arrives).
    pub fn claim(&mut self, context: usize) -> u32 {
        let enabled = self.pending & self.enabled_mask(context);
        let threshold = self.threshold.get(context).copied().unwrap_or(0);
        for src in 1..PLIC_NUM_SOURCES as u32 {
            if enabled & (1u128 << src) != 0
                && self.priorities.get(src as usize).copied().unwrap_or(0) > threshold
            {
                self.pending &= !(1u128 << src);
                return src;
            }
        }
        0
    }

    /// Is `offset` a claim/complete register address? A read there
    /// claims (and clears) the pending source — a state mutation
    /// the bus tracks via its PLIC generation counter.
    pub fn is_claim_offset(offset: u64) -> bool {
        matches!(Self::context_at(offset), Some((_, 4, _)))
    }

    /// Decode a per-context register `offset` to (context id,
    /// kind, word): kind 0 = enable/threshold register, 4 =
    /// claim/complete register; `word` is the enable word
    /// (0..3) for enable registers and 0 otherwise. None when
    /// the offset is not a per-context register.
    fn context_at(offset: u64) -> Option<(usize, u64, usize)> {
        // Enable: 0x2000 + 0x80*C + 4*w, w = 0, 1, 2.
        if (0x2000..0x2000 + 0x80 * 256).contains(&offset) {
            let rel = offset - 0x2000;
            if rel.is_multiple_of(4) {
                let ctx = (rel / 0x80) as usize;
                let word = ((rel % 0x80) / 4) as usize;
                if word < 3 {
                    return Some((ctx, 0, word));
                }
            }
            return None;
        }
        // Threshold: 0x200000 + 0x1000*C; claim: +4.
        if (0x200000..0x200000 + 0x1000 * 256).contains(&offset) {
            let rel = offset - 0x200000;
            if rel.is_multiple_of(0x1000) {
                return Some(((rel / 0x1000) as usize, 0, 0));
            }
            if rel % 0x1000 == 4 {
                return Some(((rel / 0x1000) as usize, 4, 0));
            }
        }
        None
    }

    pub fn read(&mut self, offset: u64) -> u32 {
        match offset {
            0x0000..=0x017c => {
                let idx = (offset / 4) as usize;
                self.priorities.get(idx).copied().unwrap_or(0)
            }
            0x1000 | 0x1004 | 0x1008 => {
                let word = ((offset - 0x1000) / 4) as u32;
                ((self.pending >> (32 * word)) & 0xffff_ffff) as u32
            }
            _ => match Self::context_at(offset) {
                // Enable window (0x2000 + 0x80*C + 4*w) and
                // threshold window (0x200000 + 0x1000*C) both
                // decode to kind 0; the address tells them apart.
                Some((ctx, 0, word)) => {
                    if offset < 0x10000 {
                        self.enable.get(ctx).copied().unwrap_or([0; 3])[word]
                    } else {
                        self.threshold.get(ctx).copied().unwrap_or(0)
                    }
                }
                Some((ctx, 4, _)) => self.claim(ctx),
                _ => 0,
            },
        }
    }

    pub fn write(&mut self, offset: u64, value: u32) {
        match offset {
            0x0000..=0x017c => {
                let idx = (offset / 4) as usize;
                if idx < self.priorities.len() {
                    self.priorities[idx] = value & 0x7;
                }
            }
            _ => match Self::context_at(offset) {
                Some((ctx, 0, word)) => {
                    if offset < 0x10000 {
                        // Enable bits for context `ctx`, word `word`.
                        if let Some(e) = self.enable.get_mut(ctx) {
                            e[word] = value;
                        }
                    } else if let Some(t) = self.threshold.get_mut(ctx) {
                        *t = value & 0x7;
                    }
                }
                // claim/complete writes are accepted and ignored.
                Some((_, 4, _)) => {}
                _ => {}
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_returns_lowest_enabled_above_threshold() {
        let mut p = Plic::new();
        p.write(0x28, 1); // priority[10] = 1 (UART)
        p.write(0x04, 1); // priority[1] = 1 (virtio blk)
        p.write(0x2000, (1 << 10) | (1 << 1)); // enable M context: 1 + 10
        p.set_pending(10, true);
        p.set_pending(1, true);
        assert!(p.irq_pending(0));
        // Lowest-numbered first: 1, then 10, then 0 (nothing left).
        assert_eq!(p.claim(0), 1);
        assert_eq!(p.claim(0), 10);
        assert_eq!(p.claim(0), 0);
        assert!(!p.irq_pending(0));
    }

    #[test]
    fn threshold_blocks_low_priority_sources() {
        let mut p = Plic::new();
        p.write(0x28, 1); // priority[10] = 1
        p.write(0x2000, 1 << 10);
        p.write(0x200000, 1); // threshold 1: priority must be > 1
        p.set_pending(10, true);
        assert!(!p.irq_pending(0));
        assert_eq!(p.claim(0), 0);
        p.write(0x200000, 0);
        assert!(p.irq_pending(0));
        assert_eq!(p.claim(0), 10);
    }

    #[test]
    fn contexts_are_independent() {
        let mut p = Plic::new();
        p.write(0x28, 1);
        p.write(0x2000, 1 << 10); // M context enable
        p.write(0x2080, 0); // S context enable: nothing
        p.set_pending(10, true);
        assert!(p.irq_pending(0));
        assert!(!p.irq_pending(1));
        assert_eq!(p.claim(1), 0); // S claim sees nothing
        assert_eq!(p.claim(0), 10); // M claim gets it
    }

    #[test]
    fn s_context_enable_at_0x2080_gates_irq() {
        // Bug F (Round 8): the kernel programs hart 0's S-mode
        // enable at 0x2080 (0x2000 + 0x80*1), not at 0x2004.
        // The old adjacent-word layout silently dropped that
        // write, so the UART RX IRQ never fired and typed input
        // never reached the guest. This is the kernel's exact
        // sequence: priority 1 for IRQ 10, S enable bit 10,
        // threshold 0, then a pending UART byte.
        let mut p = Plic::new();
        p.write(0x28, 1); // priority[10] = 1
        p.write(0x2080, 1 << 10); // S context enable, IRQ 10
        p.write(0x201000, 0); // S threshold 0
        p.set_pending(10, true);
        assert!(p.irq_pending(1));
        assert_eq!(p.claim(1), 10);
        assert!(!p.irq_pending(1));
        // The M context was never enabled: it sees nothing.
        assert!(!p.irq_pending(0));
        // 0x2004 is enable word 1 for context 0 (sources
        // 33..64), not the S context: a write there with bit 10
        // enables source 42, not source 10, so source 10 stays
        // unclaimed — but source 42 does become visible.
        let mut q = Plic::new();
        q.write(0x28, 1);
        q.write(0xa8, 1); // priority[42] = 1 (offset 42*4)
        q.write(0x2004, 1 << 10); // enable word 1, bit 10 = source 42 (32+10)
        q.set_pending(10, true);
        assert!(!q.irq_pending(1));
        assert!(!q.irq_pending(0));
        q.set_pending(42, true);
        assert!(q.irq_pending(0));
        assert_eq!(q.claim(0), 42);
    }

    #[test]
    fn priority_and_pending_registers_read_back() {
        let mut p = Plic::new();
        p.write(0x28, 5);
        assert_eq!(p.read(0x28), 5);
        // Priorities keep only 3 bits.
        p.write(0x28, 0xff);
        assert_eq!(p.read(0x28), 7);
        p.set_pending(10, true);
        assert_eq!(p.read(0x1000), 1 << 10);
        // Source 0 and 96 are never pending (96 is past the
        // 95 sources); source 32 is a real source now (PCI
        // INTA) and reads back in pending word 1.
        p.set_pending(0, true);
        p.set_pending(96, true);
        assert_eq!(p.read(0x1000), 1 << 10);
        p.set_pending(32, true);
        assert_eq!(p.read(0x1000), 1 << 10);
        assert_eq!(p.read(0x1004), 1);
        p.set_pending(32, false);
        assert_eq!(p.read(0x1004), 0);
    }

    #[test]
    fn per_hart_contexts_are_isolated() {
        // Four harts: contexts 0..7 (M/S per hart). Hart 2's S
        // context (5) enables IRQ 10; hart 0's S context (1)
        // does not. Only hart 2 sees the interrupt, and its
        // claim does not steal it from anyone else.
        let mut p = Plic::with_harts(4);
        assert_eq!(p.hart_count(), 4);
        p.write(0x28, 1); // priority[10] = 1
        let s2 = Plic::context(2, 1);
        assert_eq!(s2, 5);
        // Enable window for context 5: 0x2000 + 0x80*5 = 0x2280.
        p.write(0x2000 + 0x80 * s2 as u64, 1 << 10);
        // Threshold window for context 5: 0x200000 + 0x1000*5.
        p.write(0x200000 + 0x1000 * s2 as u64, 0);
        p.set_pending(10, true);
        assert!(!p.irq_pending(Plic::context(0, 1)));
        assert!(!p.irq_pending(Plic::context(1, 1)));
        assert!(p.irq_pending(s2));
        assert!(!p.irq_pending(Plic::context(3, 1)));
        // Claim from hart 2's S context gets it; hart 0's gets 0.
        assert_eq!(p.claim(s2), 10);
        assert_eq!(p.claim(Plic::context(0, 1)), 0);
        // Thresholds are per-context: raising hart 0's S
        // threshold does not block hart 2.
        p.set_pending(10, true);
        p.write(0x201000, 1); // hart 0 S threshold 1
        assert!(!p.irq_pending(Plic::context(0, 1)));
        assert!(p.irq_pending(s2));
        assert_eq!(p.claim(s2), 10);
        // Out-of-range contexts read 0 and ignore writes.
        assert_eq!(p.read(0x2000 + 0x80 * 99), 0);
        p.write(0x2000 + 0x80 * 99, 1 << 10);
        assert!(!p.irq_pending(99));
    }

    #[test]
    fn claim_through_the_bus_addresses_per_hart_context() {
        // The exact offsets the RustOS kernel programs for a
        // non-zero boot hart: S context 2*hart+1.
        let mut p = Plic::with_harts(4);
        p.write(0x28, 1);
        let s3 = Plic::context(3, 1);
        assert_eq!(s3, 7);
        p.write(0x2000 + 0x80 * s3 as u64, 1 << 10);
        p.write(0x200000 + 0x1000 * s3 as u64, 0);
        p.set_pending(10, true);
        // Claim window for context 7: 0x200004 + 0x1000*7.
        assert_eq!(p.read(0x200004 + 0x1000 * s3 as u64), 10);
        assert_eq!(p.read(0x200004 + 0x1000 * s3 as u64), 0);
    }

    #[test]
    fn pci_irq_32_claims_through_enable_word_1() {
        // PCI INTA (QEMU virt IRQ 32) lives in enable word 1:
        // source 32 is word 1 bit 0. A guest enables it at
        // 0x2000 + 4 (context 0, word 1), not at 0x2000.
        let mut p = Plic::new();
        p.write(0x80, 1); // priority[32] = 1 (0x20 * 4)
        p.write(0x2004, 1); // M context enable word 1: source 32
        p.write(0x200000, 0); // M threshold 0
        p.set_pending(32, true);
        assert!(p.irq_pending(0));
        assert!(!p.irq_pending(1));
        assert_eq!(p.claim(0), 32);
        assert!(!p.irq_pending(0));
        // And the same source at the S context, via its own
        // word-1 enable at 0x2084.
        p.write(0x2084, 1);
        p.write(0x201000, 0); // S threshold 0
        p.set_pending(33, true); // source 33: word 1 bit 1 — not enabled
        assert!(!p.irq_pending(1));
        p.set_pending(32, true);
        assert!(p.irq_pending(1));
        assert_eq!(p.claim(1), 32);
    }
}
