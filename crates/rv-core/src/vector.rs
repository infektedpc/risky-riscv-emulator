//! Vector state for RVV 1.0 (Stage 3 — V).
//!
//! VLEN is 128 bits, ELEN is 64 bits (`vlenb` = 16). The register
//! file is a flat byte array of 32 registers x 16 bytes; an element
//! of a register *group* lives at byte offset `group_reg * 16 +
//! element * sew_bytes`, which is correct for LMUL >= 1 (the group
//! spans consecutive registers), for fractional LMUL (the elements
//! fit inside one register), and for widening/narrowing (the wide
//! side uses 2*sew bytes per element, so it spans twice as many
//! registers). Segment fields are just consecutive registers, so
//! field `f`, element `e` is at `(vd + f) * 16 + e * sew_bytes`.
//!
//! Mask bits live in v0: bit `i` is byte `i / 8`, bit `i % 8` of
//! register 0.
//!
//! `vtype` reset is vill (`1 << 63`): no vector instruction may
//! execute until software runs a `vset*` first, which is the
//! spec's reset behaviour (the reset value is implementation
//! defined; vill is the safe choice — a guest that uses V without
//! configuring it traps instead of running with a made-up SEW).

/// Vector register length in bits.
pub const VLEN: u64 = 128;
/// Vector register length in bytes (`vlenb`).
pub const VLENB: u64 = 16;
/// Maximum element width in bits.
pub const ELEN: u64 = 64;

/// The vector register file and the vector CSRs that live in the
/// CPU rather than in the CSR file (`vl`, `vtype` are also visible
/// as CSRs — see `crate::csr` — but the CPU owns the live values).
#[derive(Debug, Clone)]
pub struct VectorState {
    /// 32 vector registers, 16 bytes each, flat.
    pub regs: [u8; 512],
    /// First element to execute (set to a faulting element index
    /// by a trapping load/store, cleared to 0 by a successful
    /// vector instruction and by every `vset*`).
    pub vstart: u64,
    /// Current vector length (number of elements to process).
    pub vl: u64,
    /// Raw vtype: bit 63 is vill, bits 5:3 are SEW, bits 2:0 are
    /// LMUL, bit 6 is ta (tail agnostic), bit 7 is ma (mask
    /// agnostic). Reset value is vill.
    pub vtype: u64,
    /// Saturating-arithmetic flag (`vxsat`, CSR 0x009).
    pub vxsat: bool,
    /// Fixed-point rounding mode (`vxrm`, CSR 0x00A, 2 bits).
    pub vxrm: u64,
}

impl Default for VectorState {
    fn default() -> Self {
        Self::new()
    }
}

impl VectorState {
    pub fn new() -> Self {
        Self {
            regs: [0; 512],
            vstart: 0,
            vl: 0,
            vtype: 1 << 63,
            vxsat: false,
            vxrm: 0,
        }
    }

    /// True when vtype is illegal (vill set, or the fields do not
    /// describe a legal configuration).
    pub fn vill(&self) -> bool {
        self.vtype & (1 << 63) != 0
    }

    /// Tail-agnostic bit.
    pub fn ta(&self) -> bool {
        self.vtype & (1 << 6) != 0
    }

    /// Mask-agnostic bit.
    pub fn ma(&self) -> bool {
        self.vtype & (1 << 7) != 0
    }

    /// Selected element width in bits (8/16/32/64), or 0 when
    /// vtype is illegal.
    pub fn sew(&self) -> u64 {
        match parse_vtype(self.vtype) {
            Some((sew, _, _)) => sew,
            None => 0,
        }
    }

    /// LMUL as a fraction (numerator, denominator): (1,1), (2,1),
    /// (4,1), (8,1), (1,2), (1,4), (1,8). (0,0) when illegal.
    pub fn lmul(&self) -> (u64, u64) {
        match parse_vtype(self.vtype) {
            Some((_, n, d)) => (n, d),
            None => (0, 0),
        }
    }

    /// VLMAX = VLEN / SEW * LMUL, or 0 when vtype is illegal.
    pub fn vlmax(&self) -> u64 {
        let (sew, n, d) = match parse_vtype(self.vtype) {
            Some(v) => v,
            None => return 0,
        };
        (VLEN / sew) * n / d
    }

    /// Element `i` of the register group starting at `reg`, with
    /// element width `sew_bytes`. Bits above the element width
    /// are zero.
    pub fn elem(&self, reg: usize, sew_bytes: u64, i: u64) -> u64 {
        let off = reg * 16 + (i * sew_bytes) as usize;
        let mut v = 0u64;
        for b in 0..sew_bytes as usize {
            v |= (self.regs[off + b] as u64) << (b * 8);
        }
        v
    }

    /// Write element `i` of the register group starting at `reg`.
    /// Only the low `sew_bytes` bytes are written.
    pub fn set_elem(&mut self, reg: usize, sew_bytes: u64, i: u64, value: u64) {
        let off = reg * 16 + (i * sew_bytes) as usize;
        for b in 0..sew_bytes as usize {
            self.regs[off + b] = ((value >> (b * 8)) & 0xff) as u8;
        }
    }

    /// Element `i` at byte offset `off` in the register file
    /// (segment fields are EMUL registers apart, which may be
    /// a fraction of a register).
    pub fn elem_at(&self, off: usize, sew_bytes: u64, i: u64) -> u64 {
        let off = off + (i * sew_bytes) as usize;
        let mut v = 0u64;
        for b in 0..sew_bytes as usize {
            v |= (self.regs[off + b] as u64) << (b * 8);
        }
        v
    }

    pub fn set_elem_at(&mut self, off: usize, sew_bytes: u64, i: u64, value: u64) {
        let off = off + (i * sew_bytes) as usize;
        for b in 0..sew_bytes as usize {
            self.regs[off + b] = ((value >> (b * 8)) & 0xff) as u8;
        }
    }

    pub fn fill_tail_ones_at(&mut self, off: usize, sew_bytes: u64, from: u64) {
        if !self.ta() {
            return;
        }
        let vlmax = self.vlmax();
        for i in from..vlmax {
            let off = off + (i * sew_bytes) as usize;
            for b in 0..sew_bytes as usize {
                self.regs[off + b] = 0xff;
            }
        }
    }

    pub fn fill_masked_off_ones_at(&mut self, off: usize, sew_bytes: u64, vm: bool) {
        if vm || !self.ma() {
            return;
        }
        for i in 0..self.vl {
            if !self.mask_bit(i) {
                let off = off + (i * sew_bytes) as usize;
                for b in 0..sew_bytes as usize {
                    self.regs[off + b] = 0xff;
                }
            }
        }
    }

    /// Mask bit `i` (from v0).
    pub fn mask_bit(&self, i: u64) -> bool {
        let byte = self.regs[(i / 8) as usize];
        (byte >> (i % 8)) & 1 == 1
    }

    /// Set mask bit `i` in v0.
    pub fn set_mask_bit(&mut self, i: u64, bit: bool) {
        self.set_mask_bit_in(0, i, bit);
    }

    /// Set mask bit `i` in an arbitrary vector register `reg`
    /// (mask results land in `vd`, which is usually but not
    /// always v0).
    pub fn set_mask_bit_in(&mut self, reg: usize, i: u64, bit: bool) {
        let idx = reg * 16 + (i / 8) as usize;
        let b = (i % 8) as u8;
        if bit {
            self.regs[idx] |= 1 << b;
        } else {
            self.regs[idx] &= !(1 << b);
        }
    }

    /// Fill the tail of a register group — elements `from..vlmax`
    /// — with all-ones bytes, for tail-agnostic (`ta`) operation.
    /// A no-op when `ta` is clear (tails are undisturbed).
    pub fn fill_tail_ones(&mut self, reg: usize, sew_bytes: u64, from: u64) {
        if !self.ta() {
            return;
        }
        let vlmax = self.vlmax();
        for i in from..vlmax {
            let off = reg * 16 + (i * sew_bytes) as usize;
            for b in 0..sew_bytes as usize {
                self.regs[off + b] = 0xff;
            }
        }
    }

    /// Fill the masked-off body elements of a register group
    /// (elements `0..vl` whose mask bit is clear) with all-ones
    /// bytes, for mask-agnostic (`ma`) operation. A no-op when
    /// `ma` is clear (masked-off elements are undisturbed).
    /// Fill masked-off body elements (0..vl) with ones when
    /// `ma` is set — but only for a masked operation (`vm ==
    /// false`). For an unmasked operation there are no
    /// masked-off elements: v0 is not a mask there, so filling
    /// by v0's bits would clobber freshly written elements.
    pub fn fill_masked_off_ones(&mut self, reg: usize, sew_bytes: u64, vm: bool) {
        if vm || !self.ma() {
            return;
        }
        for i in 0..self.vl {
            if !self.mask_bit(i) {
                let off = reg * 16 + (i * sew_bytes) as usize;
                for b in 0..sew_bytes as usize {
                    self.regs[off + b] = 0xff;
                }
            }
        }
    }
}

/// Parse a raw vtype value: `Some((sew_bits, lmul_num, lmul_den))`,
/// or `None` when the configuration is illegal (vill).
///
/// vill when: the vill bit is set, the SEW field is > 3 (SEW >
/// 64 = ELEN), the LMUL field is 0b100 (reserved), or the
/// configuration would give VLMAX = 0 (fractional LMUL with a
/// SEW too wide to hold even one element).
pub fn parse_vtype(vtype: u64) -> Option<(u64, u64, u64)> {
    if vtype & (1 << 63) != 0 {
        return None;
    }
    let sew_code = (vtype >> 3) & 0x7;
    let sew = match sew_code {
        0 => 8,
        1 => 16,
        2 => 32,
        3 => 64,
        _ => return None,
    };
    let (n, d) = match vtype & 0x7 {
        0 => (1, 1),
        1 => (2, 1),
        2 => (4, 1),
        3 => (8, 1),
        // Fractional LMUL (assembler-verified): 101 = 1/8,
        // 110 = 1/4, 111 = 1/2.
        5 => (1, 8),
        6 => (1, 4),
        7 => (1, 2),
        _ => return None,
    };
    if (VLEN / sew) * n / d == 0 {
        return None;
    }
    Some((sew, n, d))
}

/// Build a vtype value from SEW (bits), LMUL (numerator,
/// denominator), ta and ma. Used by tests.
pub fn make_vtype(sew: u64, lmul_num: u64, lmul_den: u64, ta: bool, ma: bool) -> u64 {
    let sew_code = match sew {
        8 => 0,
        16 => 1,
        32 => 2,
        64 => 3,
        _ => panic!("bad sew {sew}"),
    };
    let lmul_code = match (lmul_num, lmul_den) {
        (1, 1) => 0,
        (2, 1) => 1,
        (4, 1) => 2,
        (8, 1) => 3,
        (1, 2) => 7,
        (1, 4) => 6,
        (1, 8) => 5,
        _ => panic!("bad lmul {lmul_num}/{lmul_den}"),
    };
    (sew_code << 3) | lmul_code | if ta { 1 << 6 } else { 0 } | if ma { 1 << 7 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtype_parse_and_vlmax() {
        // e32, m1: vlmax = 128/32 = 4.
        let mut v = VectorState::new();
        v.vtype = make_vtype(32, 1, 1, false, false);
        assert_eq!(v.vlmax(), 4);
        assert_eq!(v.sew(), 32);
        // e8, m2: vlmax = 16 * 2 = 32.
        v.vtype = make_vtype(8, 2, 1, false, false);
        assert_eq!(v.vlmax(), 32);
        // e64, m1/2: vlmax = 2 / 2 = 1.
        v.vtype = make_vtype(64, 1, 2, false, false);
        assert_eq!(v.vlmax(), 1);
        // e16, mf2: vlmax = 8 / 2 = 4.
        v.vtype = make_vtype(16, 1, 2, false, false);
        assert_eq!(v.vlmax(), 4);
        // e64, m1/8: vlmax would be 0 -> vill.
        v.vtype = make_vtype(64, 1, 8, false, false);
        assert!(parse_vtype(v.vtype).is_none());
        // Reserved LMUL 0b100 -> vill.
        assert!(parse_vtype(0b100).is_none());
        // SEW code 4 -> vill.
        assert!(parse_vtype(4 << 3).is_none());
        // Reset state is vill.
        assert!(VectorState::new().vill());
    }

    #[test]
    fn elem_and_mask_round_trip() {
        let mut v = VectorState::new();
        v.set_elem(3, 4, 2, 0xdead_beef);
        assert_eq!(v.elem(3, 4, 2), 0xdead_beef);
        assert_eq!(v.elem(3, 4, 1), 0);
        // Element 4 of an e32 group starting at v3 is in v4.
        v.set_elem(3, 4, 4, 0x1234);
        assert_eq!(v.regs[4 * 16], 0x34);
        v.set_mask_bit(5, true);
        assert!(v.mask_bit(5));
        assert!(!v.mask_bit(6));
    }
}
