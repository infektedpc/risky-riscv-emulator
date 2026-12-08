//! Differential mode (`--expect-*`): run a guest program, compare
//! stdout/stderr/exit code against expected files, exit 0 on match
//! and 3 on mismatch with a diff on stderr.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use rv_linux_user::testelf;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `bytes` to a temp file; returns the path. Caller removes it.
fn tmp_file(tag: &str, bytes: &[u8]) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let mut path = std::env::temp_dir();
    path.push(format!("rv64-emu-diff-{}-{}-{n}", std::process::id(), tag));
    std::fs::write(&path, bytes).expect("write temp file");
    path
}

fn run_with_expect(elf: &[u8], expect_args: &[String]) -> std::process::Output {
    let elf_path = tmp_file("prog.elf", elf);
    let bin = env!("CARGO_BIN_EXE_rv64-emu");
    let mut cmd = Command::new(bin);
    for a in expect_args {
        cmd.arg(a);
    }
    cmd.arg(&elf_path);
    cmd.stdin(Stdio::null());
    let out = cmd.output().expect("run rv64-emu");
    let _ = std::fs::remove_file(&elf_path);
    out
}

#[test]
fn differential_hello_passes_all_three() {
    let out_file = tmp_file("out", b"hello from rv64-emu\n");
    let err_file = tmp_file("err", b"");
    let out = run_with_expect(
        &testelf::hello_elf(0, 1),
        &[
            "--expect-stdout".into(),
            out_file.to_string_lossy().into_owned(),
            "--expect-stderr".into(),
            err_file.to_string_lossy().into_owned(),
            "--expect-exit".into(),
            "0".into(),
        ],
    );
    let _ = std::fs::remove_file(&out_file);
    let _ = std::fs::remove_file(&err_file);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"");
    assert_eq!(out.stderr, b"");
}

#[test]
fn differential_wrong_stdout_exits_3_with_diff() {
    let out_file = tmp_file("out", b"hello from rv64-emu!\n");
    let out = run_with_expect(
        &testelf::hello_elf(0, 1),
        &[
            "--expect-stdout".into(),
            out_file.to_string_lossy().into_owned(),
        ],
    );
    let _ = std::fs::remove_file(&out_file);
    assert_eq!(out.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("stdout mismatch"), "stderr was: {stderr}");
    assert!(
        stderr.contains("first difference at byte 19"),
        "stderr was: {stderr}"
    );
    assert!(stderr.contains("expected line 1"), "stderr was: {stderr}");
}

#[test]
fn differential_wrong_exit_exits_3() {
    let out = run_with_expect(
        &testelf::hello_elf(42, 1),
        &["--expect-exit".into(), "0".into()],
    );
    assert_eq!(out.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("exit code mismatch: expected 0, got 42"),
        "stderr was: {stderr}"
    );
}

#[test]
fn differential_prefix_stdout_reports_prefix() {
    let out_file = tmp_file("out", b"hello from rv64-emu\nand more\n");
    let out = run_with_expect(
        &testelf::hello_elf(0, 1),
        &[
            "--expect-stdout".into(),
            out_file.to_string_lossy().into_owned(),
        ],
    );
    let _ = std::fs::remove_file(&out_file);
    assert_eq!(out.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("one side is a prefix of the other"),
        "stderr was: {stderr}"
    );
}

#[test]
fn differential_trap_fails_exit_expectation() {
    // An illegal-encoding program traps; it can never satisfy an
    // exit-0 expectation.
    let prog = testelf::dec_illegal_prog();
    let out = run_with_expect(&prog.elf, &["--expect-exit".into(), "0".into()]);
    assert_eq!(out.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("guest trapped"), "stderr was: {stderr}");
    assert!(
        stderr.contains("expectations cannot be satisfied"),
        "stderr was: {stderr}"
    );
}

#[test]
fn differential_missing_expect_file_is_usage_error() {
    let out = run_with_expect(
        &testelf::hello_elf(0, 1),
        &[
            "--expect-stdout".into(),
            "/nonexistent/rv64-emu-nope".into(),
        ],
    );
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("cannot read expectation file"),
        "stderr was: {stderr}"
    );
}

#[test]
fn differential_bad_exit_code_is_usage_error() {
    let out = run_with_expect(
        &testelf::hello_elf(0, 1),
        &["--expect-exit".into(), "256".into()],
    );
    assert_eq!(out.status.code(), Some(2));
}
