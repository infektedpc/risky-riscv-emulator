//! System-mode CLI tests: boot the proven core's sample hello ELF
//! through `rv64-emu --system` and check the three UART lines reach
//! stdout and the exit code is 0.

use std::path::PathBuf;
use std::process::Command;

fn hello_elf() -> PathBuf {
    // Monorepo layout: this crate is crates/rv-cli, three levels
    // below the workspace parent, which holds
    // `riscv-emulator-android` as a sibling of the repo checkout.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../riscv-emulator-android/sample/hello/hello.elf")
}

fn rv64_emu() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rv64-emu"))
}

#[test]
fn system_boots_hello_elf_and_prints_three_lines() {
    let elf = hello_elf();
    assert!(elf.is_file(), "hello ELF missing at {}", elf.display());
    let out = rv64_emu()
        .arg("--system")
        .arg(&elf)
        .output()
        .expect("run rv64-emu --system");
    assert!(
        out.status.success(),
        "exit {} stderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        out.stdout,
        b"hello from rv64emu\r\nsbi: hello\r\ndbcn: hello\r\n"
    );
    assert!(out.stderr.is_empty(), "stderr: {:?}", out.stderr);
}

#[test]
fn system_rejects_bad_elf() {
    let out = rv64_emu()
        .arg("--system")
        .arg("/dev/null")
        .output()
        .expect("run rv64-emu --system");
    assert!(!out.status.success());
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot load"));
}

#[test]
fn kernel_rejects_non_kernel_file() {
    // /dev/null is neither an ELF nor a flat Image.
    let out = rv64_emu()
        .arg("--kernel")
        .arg("/dev/null")
        .output()
        .expect("run rv64-emu --kernel");
    assert!(!out.status.success());
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot load kernel"));
}

#[test]
fn system_and_kernel_are_mutually_exclusive() {
    let out = rv64_emu()
        .arg("--system")
        .arg("--kernel")
        .arg(hello_elf())
        .output()
        .expect("run rv64-emu");
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("mutually exclusive"));
}

#[test]
fn system_with_differential_is_a_usage_error() {
    let expect = {
        let mut p = std::env::temp_dir();
        p.push("rv64-emu-system-expect-stdout");
        std::fs::write(&p, b"").unwrap();
        p
    };
    let out = rv64_emu()
        .arg("--system")
        .arg("--expect-stdout")
        .arg(&expect)
        .arg(hello_elf())
        .output()
        .expect("run rv64-emu");
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("user-mode only"));
}
