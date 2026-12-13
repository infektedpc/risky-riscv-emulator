//! Spec versions this emulator implements — the single source
//! of truth, used by `rv64-emu --version` and documented in
//! the top-level README ("Spec versions" section).
//!
//! The honest summary, established by auditing the code (see
//! ROUNDLOG.md, Stage 4 per-profile status and the Stage 5
//! entry that added this module):
//!
//! * Unprivileged ISA: RV64GCVH (`rv64imafdcvh`, `misa` bits A/C/D/
//!   F/H/I/M/S/U/V) plus V (RVV 1.0, VLEN 128, ELEN 64, Zvl128b),
//!   B (Zba/Zbb/Zbs), Zicond, Zfhmin, Zfa, Zcb, Zimop, Zcmop,
//!   Zawrs, Zicbom/Zicbop/Zicboz, Zacas (AMOCAS.W/D/Q), Zabha
//!   (byte/halfword AMOs, AMOCAS.B/H), and H (hypervisor
//!   extension v1.0: HS/VS/VU modes, two-stage translation,
//!   HLV/HSV, HFENCE.VVMA/GVMA, virtual interrupts). That is
//!   RVA22 plus the RVA23 items and V — except Zkt, which is
//!   not claimed (see below).
//! * Privileged spec: a 1.12 core, with selected features that
//!   became mandatory in 1.13 (Sstc, Svnapot, Supm/Ssnpm, H).
//!   It is NOT full privileged 1.13: there is no Sv57, and
//!   the HPM counters are non-counting storage (see `csr.rs`).
//!   Svade, Sscounterenw and Zihpm are implemented (Stage 6).
//! * Zkt is NOT claimed: it is a hardware timing property
//!   (data-independent timing of certain instructions), not an
//!   ISA feature a software emulator can implement — the host
//!   timing varies. The RVA22 profile mandates Zkt, so RVA22
//!   is "complete except Zkt" in the honest sense: every
//!   implementable RVA22 item is done, Zkt is not claimed.
//! * Satisfied by the flat-RAM machine model (not separate
//!   features, and not in the DTB list): Ssccptr (page-table
//!   reads are ordinary coherent RAM reads), Zic64b (the CBO
//!   block size is 64 bytes), Za64rs (the LR/SC reservation
//!   names one exact address — within a 64-byte set), Ziccif /
//!   Ziccrse / Ziccamoa / Zicclsm (aligned accesses are atomic
//!   by construction; there are no caches and no speculation).
//!   Sstvecd is implemented (stvec direct mode, vectored for
//!   interrupts) and advertised. Sstvala is NOT advertised in
//!   the DTB yet: `*tval` is written on every trap path, but a
//!   CSR-caused illegal instruction reports the CSR address
//!   as tval instead of the faulting instruction, which the
//!   Sstvala wording does not allow.
//! * PMP (Stage 8) + Smepmp: 16 entries (pmpcfg0 + pmpcfg2 —
//!   the RV64 even-only layout — pmpaddr0-15), TOR/NA4/NAPOT
//!   matching, locked entries enforced for M-mode, unlocked
//!   entries bypassed by M-mode (legacy rules while
//!   `mseccfg` = 0). Smepmp is implemented: `mseccfg`
//!   MML/MMWP/RLB with sticky MML/MMWP, RLB lockout once an
//!   entry locks, the MML truth table (M-only / S/U-only /
//!   Shared-Region rules), rule 4b write rejection, and
//!   rule 4c M-fetch denial; `smepmp` is in the DTB list.
//!   Page-table-walk PTE reads are PMP-checked at effective
//!   privilege S (first-stage, G-stage, and VS PTE host
//!   reads), denial raising an access fault for the original
//!   access type. The firmware handoff installs one unlocked
//!   NAPOT RWX entry over the whole address space before
//!   entering S-mode, like OpenSBI, and leaves `mseccfg` at
//!   its reset value 0; firmware discovers the 16 entries by
//!   probing the CSRs (there is no standard DTB PMP
//!   property).
//! * SBI: BASE `get_spec_version` reports 2.0, but only a
//!   subset of SBI 2.0 is implemented (BASE, TIME, DBCN, HSM
//!   including hart_suspend, SRST, SUSP suspend-to-RAM, IPI,
//!   RFNC, plus legacy putchar/getchar/shutdown). PMU, NACL,
//!   STA, CPPC and the SBI 3.0 extensions (MPXY, SSE, DBTR,
//!   FWFT) are not implemented. This is not SBI 2.0
//!   compliance and not SBI 3.0.
//! * There is no standard DTB property for the privileged
//!   spec version, so the DTB only states the ISA
//!   (`riscv,isa` / `riscv,isa-extensions`); the privileged
//!   and SBI versions are stated here, in `--version`, and
//!   in the README instead.
//!
//! Do not change these strings to claim a version the code
//! does not implement. When a new extension lands, update
//! this module, the DTB list, and the README together, and
//! only advertise what is actually implemented.

/// Emulator name, as printed by `--version`.
pub const EMULATOR_NAME: &str = "rv64-emu";

/// Emulator version (matches the `rv-cli` Cargo package version).
pub const EMULATOR_VERSION: &str = "0.1.0";

/// Unprivileged ISA baseline, as in `misa` / the DTB `riscv,isa`.
pub const ISA_BASELINE: &str = "RV64GCVH (rv64imafdcvh)";

/// Extensions beyond the baseline, exactly the set the DTB's
/// `riscv,isa-extensions` lists. Keep this in step with
/// `crates/rv-devices/src/dtb.rs`.
pub const ISA_EXTENSIONS: &str =
    "h, v, zvl128b, zba, zbb, zbs, zicbom, zicbop, zicboz, zicond, zicsr, \
    zifencei, zicntr, zfhmin, zfa, zcb, zimop, zcmop, zawrs, zacas, zabha, sstc, ssccptr, \
    sstvecd, sscounterenw, zihpm, sv48, svade, svinval, svnapot, svpbmt, supm, ssnpm, smepmp";

/// Privileged spec version, honestly stated. See the module
/// docs above for what is and is not included.
pub const PRIVILEGED_SPEC: &str =
    "1.12 core, with selected 1.13 features (Sstc, Svnapot, Supm/Ssnpm, H)";

/// What the privileged-spec label deliberately does NOT cover.
pub const PRIVILEGED_NOT_IMPLEMENTED: &str = "not full privileged 1.13: no Sv57, \
    HPM counters are non-counting storage (Zihpm), Zkt not claimed (hardware timing property)";

/// PMP, honestly stated (Stage 8 + Smepmp). See the module
/// docs above for what is and is not included.
pub const PMP_SPEC: &str = "16 entries (pmpcfg0 + pmpcfg2, pmpaddr0-15), TOR/NA4/NAPOT, \
    locked entries enforced for M-mode, page-table-walk PTE reads PMP-checked at S-mode; \
    Smepmp mseccfg MML/MMWP/RLB (resets 0 = legacy rules); firmware handoff grants one \
    unlocked NAPOT RWX entry over all memory before entering S-mode";

/// What the PMP label deliberately does NOT cover.
pub const PMP_NOT_IMPLEMENTED: &str = "no Zkr (mseccfg.USEED reads 0); \
    no PMP granularity coarser than 4 bytes (NA4 supported)";

/// SBI version, honestly stated. `BASE get_spec_version`
/// reports 2.0, but only the listed subset is implemented.
pub const SBI_SPEC: &str =
    "2.0 as reported by BASE get_spec_version (subset only, not full SBI 2.0, not SBI 3.0)";

/// SBI extensions actually implemented.
pub const SBI_IMPLEMENTED: &str =
    "BASE, TIME, DBCN, HSM, SRST, SUSP, IPI, RFNC, legacy putchar/getchar/shutdown";

/// SBI extensions explicitly not implemented.
pub const SBI_NOT_IMPLEMENTED: &str = "PMU, NACL, STA, CPPC, and SBI 3.0 (MPXY, SSE, DBTR, FWFT)";

/// RVA22 / RVA23 profile status, per ROUNDLOG.md Stages 4, 6, 3 (V) and 4 (H).
pub const RVA_STATUS: &str = "RVA22: complete except Zkt (hardware timing property, not \
    claimed); RVA23: complete except Zkt (hardware timing property, not claimed)";

/// The full multi-line report printed by `rv64-emu --version`.
pub fn version_report() -> String {
    format!(
        "{EMULATOR_NAME} {EMULATOR_VERSION}\n\
        ISA: {ISA_BASELINE} + {ISA_EXTENSIONS}\n\
        Privileged spec: {PRIVILEGED_SPEC} ({PRIVILEGED_NOT_IMPLEMENTED})\n\
        PMP: {PMP_SPEC} ({PMP_NOT_IMPLEMENTED})\n\
        SBI: {SBI_SPEC}\n\
        SBI implemented: {SBI_IMPLEMENTED}\n\
        SBI not implemented: {SBI_NOT_IMPLEMENTED}\n\
        Profiles: {RVA_STATUS}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_report_states_the_honest_versions() {
        let report = version_report();
        assert!(report.contains("rv64-emu 0.1.0"), "{report}");
        assert!(report.contains("RV64GC"), "{report}");
        // The privileged label must not claim full 1.13.
        assert!(report.contains("1.12 core"), "{report}");
        assert!(report.contains("not full privileged 1.13"), "{report}");
        // Stage 6: Svade is implemented now, so it must be
        // advertised — and Zkt must still not be claimed.
        assert!(report.contains("svade"), "{report}");
        assert!(report.contains("zacas"), "{report}");
        assert!(report.contains("zabha"), "{report}");
        assert!(!report.contains("svadu"), "{report}");
        assert!(report.contains("Zkt not claimed"), "{report}");
        // Stage 3: V is implemented now, so it must be
        // advertised.
        assert!(report.contains("rv64imafdcvh"), "{report}");
        assert!(report.contains("v, zvl128b"), "{report}");
        assert!(!report.contains("missing V"), "{report}");
        // Stage 4: H is implemented now, so it must be
        // advertised — and it must no longer be listed as
        // missing or not implemented.
        assert!(report.contains("h, v, zvl128b"), "{report}");
        assert!(!report.contains("no H"), "{report}");
        assert!(!report.contains("missing H"), "{report}");
        // Stage 8 + Smepmp: PMP is stated, Smepmp is
        // implemented and advertised, PTE reads are checked.
        assert!(report.contains("PMP: 16 entries"), "{report}");
        assert!(report.contains("smepmp"), "{report}");
        assert!(!report.contains("no Smepmp"), "{report}");
        assert!(report.contains("PTE reads PMP-checked"), "{report}");
        assert!(!report.contains("not PMP-checked"), "{report}");
        // SBI must be stated as a subset, not a full version.
        assert!(report.contains("subset only"), "{report}");
        assert!(report.contains("not SBI 3.0"), "{report}");
        assert!(report.contains("RVA22: complete except Zkt"), "{report}");
        assert!(report.contains("RVA23: complete except Zkt"), "{report}");
    }
}
