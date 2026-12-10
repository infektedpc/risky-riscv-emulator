//! Round 5 corpus: hand-assembled guest programs exercising each
//! extension and edge case, driven through the real `UserEmulator`
//! with stdout captured, and compared against the recorded
//! expectations in `rv_linux_user::testelf`.
//!
//! There is no differential oracle (no QEMU, no cross-gcc, no
//! riscv-tests offline), so the expectations are recorded byte
//! strings computed in `testelf.rs` from plain Rust arithmetic —
//! not from the CPU under test.

use rv_core::PrivilegeMode;
use rv_linux_user::testelf::{self, CorpusProgram};
use rv_linux_user::{RunOptions, RunOutcome, UserEmulator};

/// Run a corpus program with stdout/stderr captured and check the
/// outcome against its recorded expectation.
fn check(prog: &CorpusProgram) {
    let mut emu = UserEmulator::new();
    emu.load_elf(&prog.elf, &["corpus".to_string()], &[])
        .expect("load corpus ELF");
    emu.enable_capture();
    let result = emu.run(RunOptions::default());
    match prog.expected_trap {
        Some(kind) => match result.outcome {
            RunOutcome::Trapped(trap) => assert_eq!(
                trap.kind, kind,
                "expected trap {kind:?}, got {:?} (tval {:#x}) after {} steps",
                trap.kind, trap.tval, result.steps
            ),
            other => panic!(
                "expected trap {kind:?}, got {other:?} after {} steps",
                result.steps
            ),
        },
        None => assert_eq!(
            result.outcome,
            RunOutcome::Exited(prog.expected_exit),
            "expected exit {}, got {:?} after {} steps",
            prog.expected_exit,
            result.outcome,
            result.steps
        ),
    }
    assert_eq!(
        emu.captured_stdout(),
        prog.expected_stdout.as_slice(),
        "stdout mismatch"
    );
    assert_eq!(emu.captured_stderr(), b"", "stderr must stay empty");
}

#[test]
fn corpus_m_edge_cases() {
    check(&testelf::m_edge_prog());
}

#[test]
fn corpus_a_amo_and_lr_sc() {
    check(&testelf::a_amo_prog());
}

#[test]
fn corpus_b_zba_zbb_zbs_zicond() {
    check(&testelf::b_prog());
}

#[test]
fn corpus_zacas_amocas() {
    check(&testelf::zacas_prog());
}

#[test]
fn corpus_c_compressed() {
    check(&testelf::c_prog());
}

#[test]
fn corpus_f_single_rounding_conversions_fclass() {
    check(&testelf::f_prog());
}

#[test]
fn corpus_d_single_rounding_conversions_fclass() {
    check(&testelf::d_prog());
}

#[test]
fn corpus_csr_illegal_from_u_mode() {
    check(&testelf::csr_illegal_prog());
}

#[test]
fn corpus_csr_readonly_write_faults() {
    check(&testelf::csr_readonly_prog());
}

#[test]
fn corpus_csr_satp_warl() {
    // satp is S-level: run this one in Supervisor mode. It ends with
    // EBREAK (an ECALL in S-mode is EcallS, not a syscall), so the
    // results are read out of guest memory at DATA_BASE + 0x100
    // instead of stdout; expected_stdout holds those bytes.
    let prog = testelf::csr_satp_prog();
    let mut emu = UserEmulator::new();
    emu.load_elf(&prog.elf, &["corpus".to_string()], &[])
        .expect("load corpus ELF");
    emu.cpu.privilege = PrivilegeMode::Supervisor;
    let result = emu.run(RunOptions::default());
    assert_eq!(
        result.outcome,
        RunOutcome::Ebreak,
        "expected EBREAK, got {:?} after {} steps",
        result.outcome,
        result.steps
    );
    let mut buf = vec![0u8; prog.expected_stdout.len()];
    assert!(emu.cpu.bus.read_bytes(0x20100, &mut buf));
    assert_eq!(buf, prog.expected_stdout, "satp WARL results mismatch");
}

#[test]
fn corpus_decoder_illegal_encoding() {
    check(&testelf::dec_illegal_prog());
}

#[test]
fn corpus_decoder_reserved_compressed() {
    check(&testelf::dec_reserved_c_prog());
}

#[test]
fn corpus_decoder_jalr_clears_bit0() {
    check(&testelf::dec_jalr_clears_bit0_prog());
}

#[test]
fn corpus_decoder_x0_hardwired() {
    check(&testelf::dec_x0_prog());
}
