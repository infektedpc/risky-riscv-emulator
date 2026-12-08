//! Hello-world gate: run hand-assembled RV64 ELFs through the real
//! `rv64-emu` binary and check stdout / stderr / exit code.
//!
//! There is no riscv64 cross toolchain in the sandbox, so the ELFs
//! come from `rv_linux_user::testelf` — a small assembler that stands
//! in for a cross-compiled static musl binary (see that module's
//! docs). The binary under test is the one cargo just built
//! (`CARGO_BIN_EXE_rv64-emu`).

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use rv_linux_user::testelf;

/// Unique temp-file suffix per call: integration tests in one binary
/// run in parallel threads of the same process, so the pid alone is
/// not unique.
static FIXTURE_SEQ: AtomicU64 = AtomicU64::new(0);

fn run_elf(elf: &[u8], extra_args: &[&str]) -> std::process::Output {
    let n = FIXTURE_SEQ.fetch_add(1, Ordering::SeqCst);
    let mut path = std::env::temp_dir();
    path.push(format!("rv64-emu-hello-{}-{n}.elf", std::process::id()));
    std::fs::write(&path, elf).expect("write fixture ELF");
    let bin = env!("CARGO_BIN_EXE_rv64-emu");
    let mut cmd = Command::new(bin);
    cmd.arg(&path);
    for a in extra_args {
        cmd.arg(a);
    }
    cmd.stdin(Stdio::null());
    let out = cmd.output().expect("run rv64-emu");
    let _ = std::fs::remove_file(&path);
    out
}

#[test]
fn hello_stdout_exit_zero() {
    let out = run_elf(&testelf::hello_elf(0, 1), &[]);
    assert!(
        out.status.success(),
        "rv64-emu failed: status={} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"hello from rv64-emu\n");
    assert_eq!(out.status.code(), Some(0));
}

#[test]
fn hello_exit_code_42() {
    let out = run_elf(&testelf::hello_elf(42, 1), &[]);
    assert_eq!(out.stdout, b"hello from rv64-emu\n");
    assert_eq!(out.status.code(), Some(42));
}

#[test]
fn hello_to_stderr() {
    let out = run_elf(&testelf::hello_elf(0, 2), &[]);
    assert_eq!(out.stdout, b"");
    assert_eq!(out.stderr, b"hello from rv64-emu\n");
    assert_eq!(out.status.code(), Some(0));
}

#[test]
fn guest_args_and_env_pass_through() {
    // The hello program ignores its arguments, so this only proves
    // the CLI accepts them and the guest still exits 0. (A guest
    // that echoes argv is a Round 3+ test, once syscalls exist to
    // observe argv with — here the stack layout is covered by
    // rv-linux-user's unit tests.)
    let out = run_elf(&testelf::hello_elf(0, 1), &["--env", "FOO=bar", "arg1"]);
    // NB: "--env" after the program name is a *guest* argument here,
    // not a CLI flag — flags must come before the program.
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(out.stdout, b"hello from rv64-emu\n");
}

#[test]
fn cli_env_flag_before_program() {
    let n = FIXTURE_SEQ.fetch_add(1, Ordering::SeqCst);
    let mut path = std::env::temp_dir();
    path.push(format!("rv64-emu-hello-env-{}-{n}.elf", std::process::id()));
    std::fs::write(&path, testelf::hello_elf(0, 1)).unwrap();
    let bin = env!("CARGO_BIN_EXE_rv64-emu");
    let out = Command::new(bin)
        .arg("--env")
        .arg("FOO=bar")
        .arg(&path)
        .arg("arg1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(out.stdout, b"hello from rv64-emu\n");
}

#[test]
fn missing_file_and_bad_elf_fail() {
    let bin = env!("CARGO_BIN_EXE_rv64-emu");
    let out = Command::new(bin)
        .arg("/nonexistent/rv64-emu-nope")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read"));

    let mut path = std::env::temp_dir();
    path.push(format!(
        "rv64-emu-bad-{}-{}.elf",
        std::process::id(),
        FIXTURE_SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    {
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(b"this is not an elf").unwrap();
    }
    let out = Command::new(bin).arg(&path).output().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot load"));
}

#[test]
fn no_args_prints_usage_and_fails() {
    let bin = env!("CARGO_BIN_EXE_rv64-emu");
    let out = Command::new(bin).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}
