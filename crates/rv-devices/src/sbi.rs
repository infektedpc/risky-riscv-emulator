//! SBI (Supervisor Binary Interface) handler.
//!
//! Ported from the proven core's `Cpu::handle_sbi`
//! (`riscv-emulator-android/crates/rv64emu/src/cpu.rs`). The
//! machine-mode firmware is not a guest program here: an ECALL from
//! S-mode traps to M with mtvec=0, the system runner intercepts the
//! `StepOutcome::Ecall` and calls [`handle_sbi`], then returns past
//! the ECALL with `Cpu::return_from_ecall`. (A delegated ECALL-U
//! never reaches M — it is a syscall to the S-mode kernel, and the
//! runner leaves it alone; see `SystemEmulator::run`.)
//!
//! Handled extensions: legacy putchar (0x01) / getchar (0x02) /
//! shutdown (0x08), DBCN (0x4442434E: write/read/write-byte),
//! TIME set_timer (0x54494D45), BASE (0x10: spec version 2.0,
//! impl id, probe), HSM (hart_start/stop/get_status/suspend),
//! SRST system reset (0x53525354: shutdown / cold / warm
//! reboot), SUSP system suspend (0x53555350: suspend-to-RAM),
//! IPI, RFNC no-op returning 0. Unknown EIDs and fids return
//! SBI_ERR_NOT_SUPPORTED (-2) in a0 (a1 = 0), never trap.
//! DBCN console reads/writes go through the CPU's bus, so
//! they translate under Sv39 like any other guest access.
//!
//! Power calls (SRST, SUSP, legacy shutdown) do not complete
//! here: they record the request in the bus power state and
//! the system runner ends the run with the matching outcome
//! (powered off / reboot / suspended) — the guest never
//! resumes past a successful call, exactly as the spec says
//! a return from these calls implies an error. HSM
//! hart_suspend parks the calling hart until a wake
//! interrupt; the runner applies the resume.

use rv_core::{
    Cpu, MemoryBus, PrivilegeMode, Sv39Memory, CSR_MSTATUS, CSR_STIMECMP, MIP_STIP,
    MSTATUS_MPP_MASK, MSTATUS_MPP_SHIFT,
};

use crate::bus::{HartState, HartSuspend, PowerRequest, SharedBus};

pub const SBI_LEGACY_PUTCHAR: u64 = 0x01;
pub const SBI_LEGACY_GETCHAR: u64 = 0x02;
pub const SBI_LEGACY_SHUTDOWN: u64 = 0x08;
pub const SBI_DBCN: u64 = 0x4442_434e; // "DBCN"
pub const SBI_TIME: u64 = 0x5449_4d45; // "TIME"
pub const SBI_BASE: u64 = 0x10;
pub const SBI_HSM: u64 = 0x0048_534d; // "HSM"
pub const SBI_IPI: u64 = 0x0073_5049; // "sPI"
pub const SBI_RFNC: u64 = 0x5246_4e43; // "RFNC"
pub const SBI_SRST: u64 = 0x5352_5354; // "SRST"
pub const SBI_SUSP: u64 = 0x5355_5350; // "SUSP"
/// SBI error values (spec table 3): success (0), failed (-1),
/// not supported (-2), invalid parameter (-3), invalid
/// address (-5), already started (-7), invalid state (-10).
/// (GUI stage 7 corrected ALREADY_STARTED from -5 — that
/// value is INVALID_ADDRESS in the spec; no guest could have
/// depended on the wrong code, since hart_start failure is
/// reported the same way either way.)
pub const SBI_ERR_FAILED: i64 = -1;
pub const SBI_ERR_NOT_SUPPORTED: i64 = -2;
pub const SBI_ERR_INVALID_PARAM: i64 = -3;
pub const SBI_ERR_INVALID_ADDRESS: i64 = -5;
pub const SBI_ERR_ALREADY_STARTED: i64 = -7;
pub const SBI_ERR_INVALID_STATE: i64 = -10;

/// The CPU type the system runner uses: a core over Sv39 translation
/// over the physical [`SystemBus`].
pub type SystemCpu = Cpu<Sv39Memory<SharedBus>>;

/// Handle an ECALL that reached M-mode as an SBI call. Returns
/// true when the ECALL was consumed here (the caller then advances
/// past it); false only when the caller is in M-mode, where there is
/// no SBI to call. Only ECALLs that trap to M ever reach this
/// function — the runner calls it only when the CPU is in M-mode
/// after the trap; a delegated ECALL-U is a syscall to the S-mode
/// kernel and is never passed here.
///
/// The caller mode is MPP, not the current privilege: the ECALL was
/// already taken as a trap by the time the runner calls this, so the
/// CPU is in M-mode and MPP holds the mode the ECALL came from. (A
/// direct call with the CPU still in S/U-mode — as in the unit tests
/// — reads the current privilege instead.)
pub fn handle_sbi(cpu: &mut SystemCpu) -> bool {
    let caller = if cpu.privilege == PrivilegeMode::Machine {
        match (cpu.csrs.raw(CSR_MSTATUS) & MSTATUS_MPP_MASK) >> MSTATUS_MPP_SHIFT {
            1 => PrivilegeMode::Supervisor,
            0 => PrivilegeMode::User,
            _ => return false, // MPP = M (or reserved): ECALL from M is not SBI
        }
    } else {
        cpu.privilege
    };
    if caller != PrivilegeMode::Supervisor && caller != PrivilegeMode::User {
        return false;
    }
    let a7 = cpu.reg(17);
    let a6 = cpu.reg(16);
    match a7 {
        SBI_LEGACY_PUTCHAR => {
            let ch = cpu.reg(10) as u8;
            cpu.bus.inner().uart_push_output(ch);
            cpu.set_reg(10, 0);
            true
        }
        SBI_LEGACY_GETCHAR => {
            let v = cpu
                .bus
                .inner()
                .uart_pop_input()
                .map(|b| b as i64)
                .unwrap_or(-1);
            cpu.set_reg(10, v as u64);
            true
        }
        SBI_LEGACY_SHUTDOWN => {
            // Legacy shutdown: the guest powers itself off.
            // Recorded for the runner, which ends the run as
            // powered off; the call never returns to the guest.
            cpu.bus.inner().request_power(PowerRequest::Shutdown);
            cpu.set_reg(10, 0);
            true
        }
        SBI_DBCN => {
            match a6 {
                0 => {
                    // Console write (SBI DBCN): a0 = num_bytes,
                    // a1 = addr_lo, a2 = addr_hi. Returns
                    // a0 = error, a1 = bytes written.
                    let len = cpu.reg(10) as usize;
                    let addr = cpu.reg(11) | (cpu.reg(12) << 32);
                    let mut out = Vec::new();
                    for i in 0..len {
                        match cpu.bus.read_u8(addr.wrapping_add(i as u64)) {
                            Ok(b) => out.push(b),
                            Err(_) => break,
                        }
                    }
                    let n = out.len() as u64;
                    for b in out {
                        cpu.bus.inner().uart_push_output(b);
                    }
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, n);
                    true
                }
                1 => {
                    // Console read: a0 = num_bytes, a1 = addr_lo,
                    // a2 = addr_hi. Fill from
                    // input. Pop the bytes first (dropping the bus
                    // borrow), then write them — the bus borrow
                    // cannot be held across the guest-memory write.
                    let len = cpu.reg(10) as usize;
                    let addr = cpu.reg(11) | (cpu.reg(12) << 32);
                    // Pop the bytes first (no bus guard is held
                    // across the guest-memory write below).
                    let input: Vec<u8> = (0..len)
                        .filter_map(|_| cpu.bus.inner().uart_pop_input())
                        .collect();
                    let mut n = 0usize;
                    for (i, b) in input.iter().enumerate() {
                        if cpu.bus.write_u8(addr.wrapping_add(i as u64), *b).is_ok() {
                            n += 1;
                        } else {
                            break;
                        }
                    }
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, n as u64);
                    true
                }
                2 => {
                    // Console write byte: a0 = byte.
                    let b = cpu.reg(10) as u8;
                    cpu.bus.inner().uart_push_output(b);
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, 0);
                    true
                }
                _ => {
                    cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                    cpu.set_reg(11, 0);
                    true
                }
            }
        }
        SBI_TIME => {
            if a6 == 0 {
                // set_timer: a0 = stime_value (mtimecmp) for the
                // CALLING hart only — each hart has its own
                // MTIMECMP register. Like OpenSBI, clear STIP: the
                // timer interrupt the kernel just handled must not
                // retake.
                let v = cpu.reg(10);
                let hart = cpu.hart_id;
                cpu.bus.inner().clint().set_mtimecmp(hart, v);
                // Sstc alignment: keep stimecmp on the same
                // deadline, so a guest that reads stimecmp (or
                // relies on the derived STIP) sees the SBI timer.
                cpu.csrs.write(CSR_STIMECMP, v);
                cpu.set_interrupt_pending(MIP_STIP, false);
                cpu.set_reg(10, 0);
                cpu.set_reg(11, 0);
                true
            } else {
                cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                cpu.set_reg(11, 0);
                true
            }
        }
        SBI_BASE => {
            // SBI BASE: value-returning calls report a0 = error
            // (0), a1 = value. Fids: 0 get_spec_version,
            // 1 get_impl_id, 2 get_impl_version,
            // 3 probe_extension, 4/5/6 get_mvendorid/marchid/
            // mimpid. (Previously probe sat at fid 2 with the
            // value in a0, so a spec-conforming guest probed
            // every extension absent and read spec version 0.0.)
            let value = match a6 {
                // Spec version 2.0: major in bits 30:24.
                0 => Some(2u64 << 24),
                // Impl id 0 = generic; impl version 0.
                1 | 2 => Some(0),
                3 => {
                    let ext = cpu.reg(10);
                    let present = matches!(
                        ext,
                        SBI_DBCN
                            | SBI_TIME
                            | SBI_BASE
                            | SBI_HSM
                            | SBI_IPI
                            | SBI_RFNC
                            | SBI_SRST
                            | SBI_SUSP
                    );
                    Some(present as u64)
                }
                // mvendorid / marchid / mimpid: unknown (0).
                4..=6 => Some(0),
                _ => None,
            };
            match value {
                Some(v) => {
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, v);
                }
                None => {
                    cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                    cpu.set_reg(11, 0);
                }
            }
            true
        }
        SBI_HSM => {
            // Hart State Management. hart_start queues a start
            // request in the shared bus; the runner applies it
            // before the target hart's next step (entering S-mode
            // at the given address, a0 = hartid, a1 = opaque —
            // see `SystemEmulator::apply_hart_start_requests`).
            match a6 {
                0 => {
                    // hart_start: a0 = hartid, a1 = start_addr,
                    // a2 = opaque. The state change and the
                    // request write are one atomic step inside
                    // `queue_hart_start`; the pre-checks only
                    // choose the error code.
                    let target = cpu.reg(10) as usize;
                    let start_addr = cpu.reg(11);
                    let opaque = cpu.reg(12);
                    let bus = cpu.bus.inner();
                    let result = if target >= bus.hart_count() {
                        SBI_ERR_INVALID_PARAM as u64
                    } else if bus.hart_state(target) != HartState::Stopped {
                        // Started or Suspended: neither can be
                        // hart_start-ed (a suspended hart wakes
                        // through its wake interrupt).
                        SBI_ERR_ALREADY_STARTED as u64
                    } else if bus.queue_hart_start(target, start_addr, opaque) {
                        0
                    } else {
                        // Raced with another hart starting it.
                        SBI_ERR_ALREADY_STARTED as u64
                    };
                    cpu.set_reg(10, result);
                    cpu.set_reg(11, 0);
                    true
                }
                1 => {
                    // hart_stop: the calling hart stops itself.
                    let me = cpu.hart_id;
                    cpu.bus.inner().stop_hart(me);
                    cpu.set_reg(10, 0);
                    cpu.set_reg(11, 0);
                    true
                }
                2 => {
                    // hart_get_status: 0 = started, 1 = stopped,
                    // 4 = suspended (the pending states 2/3/5/6
                    // are never observable here — transitions
                    // are applied by the runner between steps).
                    let target = cpu.reg(10) as usize;
                    let bus = cpu.bus.inner();
                    // a0 = error, a1 = status (spec convention).
                    if target >= bus.hart_count() {
                        cpu.set_reg(10, SBI_ERR_INVALID_PARAM as u64);
                        cpu.set_reg(11, 0);
                    } else {
                        let status = match bus.hart_state(target) {
                            HartState::Started => 0,
                            HartState::Stopped => 1,
                            HartState::Suspended => 4,
                        };
                        cpu.set_reg(10, 0);
                        cpu.set_reg(11, status);
                    }
                    true
                }
                3 => {
                    // hart_suspend: a0 = suspend_type,
                    // a1 = resume_addr, a2 = opaque. Type 0 =
                    // default retentive (resume past this ECALL,
                    // registers intact), 1 = default
                    // non-retentive (resume at resume_addr like
                    // a hart start). Reserved/platform types
                    // are not implemented: INVALID_PARAM. The
                    // runner parks the hart until a wake
                    // interrupt (mip & mie), WFI-style; on wake
                    // a0 reads 0 (success), set here now so the
                    // retentive resume sees it.
                    let suspend_type = cpu.reg(10);
                    let resume_addr = cpu.reg(11);
                    let opaque = cpu.reg(12);
                    let bus = cpu.bus.inner();
                    let (ram_base, ram_end) = bus.ram_range();
                    let result = match suspend_type {
                        0 => {
                            bus.suspend_hart(
                                cpu.hart_id,
                                HartSuspend {
                                    non_retentive: false,
                                    resume_addr: 0,
                                    opaque: 0,
                                },
                            );
                            0
                        }
                        1 => {
                            if resume_addr < ram_base || resume_addr >= ram_end {
                                SBI_ERR_INVALID_ADDRESS as u64
                            } else {
                                bus.suspend_hart(
                                    cpu.hart_id,
                                    HartSuspend {
                                        non_retentive: true,
                                        resume_addr,
                                        opaque,
                                    },
                                );
                                0
                            }
                        }
                        _ => SBI_ERR_INVALID_PARAM as u64,
                    };
                    cpu.set_reg(10, result);
                    cpu.set_reg(11, 0);
                    true
                }
                _ => {
                    cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                    cpu.set_reg(11, 0);
                    true
                }
            }
        }
        SBI_IPI => {
            // send_ipi (fid 0): a0 = hart_mask, a1 =
            // hart_mask_base. Set MSIP on every targeted hart
            // (mask all-ones = all harts). A hart IPI-ing itself
            // is harmless: its MSIP is set and delivered like any
            // other pending software interrupt.
            if a6 == 0 {
                let mask = cpu.reg(10);
                let base = cpu.reg(11) as usize;
                {
                    let bus = cpu.bus.inner();
                    let n = bus.hart_count();
                    if mask == u64::MAX {
                        for h in 0..n {
                            bus.clint().set_msip(h, true);
                        }
                    } else {
                        for i in 0..64 {
                            if (mask >> i) & 1 == 1 {
                                let h = base + i;
                                if h < n {
                                    bus.clint().set_msip(h, true);
                                }
                            }
                        }
                    }
                }
                cpu.set_reg(10, 0);
                cpu.set_reg(11, 0);
                true
            } else {
                cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                cpu.set_reg(11, 0);
                true
            }
        }
        SBI_RFNC => {
            // Remote fence: single hart, nothing to fence.
            cpu.set_reg(10, 0);
            cpu.set_reg(11, 0);
            true
        }
        SBI_SRST => {
            // System reset: fid 0, a0 = reset_type
            // (0 = shutdown, 1 = cold reboot, 2 = warm
            // reboot), a1 = reset_reason (0 = no reason,
            // 1 = system failure). Reserved types/reasons and
            // unimplemented platform-specific values return
            // INVALID_PARAM per the spec. On success the
            // request is recorded for the runner and the call
            // never returns to the guest (Linux poweroff /
            // reboot lands here).
            if a6 != 0 {
                cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                cpu.set_reg(11, 0);
                return true;
            }
            let reset_type = cpu.reg(10);
            let reset_reason = cpu.reg(11);
            let request = match (reset_type, reset_reason) {
                (0, 0 | 1) => Some(PowerRequest::Shutdown),
                (1, 0 | 1) => Some(PowerRequest::ColdReboot),
                (2, 0 | 1) => Some(PowerRequest::WarmReboot),
                _ => None,
            };
            match request {
                Some(req) => {
                    cpu.bus.inner().request_power(req);
                    cpu.set_reg(10, 0);
                }
                None => cpu.set_reg(10, SBI_ERR_INVALID_PARAM as u64),
            }
            cpu.set_reg(11, 0);
            true
        }
        SBI_SUSP => {
            // System suspend: fid 0, a0 = sleep_type
            // (0 = suspend-to-RAM, the only type this platform
            // implements), a1 = resume_addr, a2 = opaque.
            // Reserved/platform sleep types return
            // INVALID_PARAM; a resume address outside RAM
            // returns INVALID_ADDRESS; another hart not
            // HSM-stopped returns INVALID_STATE (the spec
            // requires the caller to stop the others first —
            // Linux's CPU hotplug suspend path does). On
            // success the runner parks the whole machine with
            // RAM preserved; wake resumes this hart in S-mode
            // at resume_addr, a0 = hartid, a1 = opaque. A
            // return from this call implies an error.
            if a6 != 0 {
                cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
                cpu.set_reg(11, 0);
                return true;
            }
            let sleep_type = cpu.reg(10);
            let resume_addr = cpu.reg(11);
            let opaque = cpu.reg(12);
            let bus = cpu.bus.inner();
            let (ram_base, ram_end) = bus.ram_range();
            let result = if sleep_type != 0 {
                SBI_ERR_INVALID_PARAM as u64
            } else if resume_addr < ram_base || resume_addr >= ram_end {
                SBI_ERR_INVALID_ADDRESS as u64
            } else if bus.try_system_suspend(cpu.hart_id, resume_addr, opaque) {
                0
            } else {
                SBI_ERR_INVALID_STATE as u64
            };
            cpu.set_reg(10, result);
            cpu.set_reg(11, 0);
            true
        }
        _ => {
            // Unknown extension: per the SBI spec, return
            // NOT_SUPPORTED rather than trapping to M-mode (whose
            // mtvec is 0 here, which would deadlock the guest).
            cpu.set_reg(10, SBI_ERR_NOT_SUPPORTED as u64);
            cpu.set_reg(11, 0);
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::SharedBus;
    use crate::{RAM_BASE, RAM_SIZE_DEFAULT};
    use rv_core::{PrivilegeMode, Sv39Memory};

    fn test_cpu() -> SystemCpu {
        test_cpu_harts(1)
    }

    fn test_cpu_harts(n: usize) -> SystemCpu {
        let mut cpu = SystemCpu::new(Sv39Memory::new(SharedBus::with_harts(RAM_SIZE_DEFAULT, n)));
        cpu.privilege = PrivilegeMode::Supervisor;
        cpu
    }

    /// Set up an SBI call: a7 = eid, a6 = fid, a0/a1 = args.
    fn sbi_call(cpu: &mut SystemCpu, eid: u64, fid: u64, a0: u64, a1: u64) {
        cpu.set_reg(17, eid);
        cpu.set_reg(16, fid);
        cpu.set_reg(10, a0);
        cpu.set_reg(11, a1);
    }

    #[test]
    fn legacy_putchar_captures_output() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_LEGACY_PUTCHAR, 0, b'H' as u64, 0);
        assert!(handle_sbi(&mut cpu));
        sbi_call(&mut cpu, SBI_LEGACY_PUTCHAR, 0, b'i' as u64, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().uart_output(), b"Hi");
        assert_eq!(cpu.reg(10), 0);
    }

    #[test]
    fn legacy_getchar_pops_input_or_minus_one() {
        let mut cpu = test_cpu();
        cpu.bus.inner().push_input(b'x');
        sbi_call(&mut cpu, SBI_LEGACY_GETCHAR, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), b'x' as u64);
        sbi_call(&mut cpu, SBI_LEGACY_GETCHAR, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), (-1i64) as u64);
    }

    #[test]
    fn dbcn_write_reads_guest_memory() {
        let mut cpu = test_cpu();
        let msg = b"dbcn: hello\r\n";
        assert!(cpu.bus.inner().write_ram(RAM_BASE + 0x1000, msg));
        // DBCN spec order: a0 = num_bytes, a1 = addr_lo.
        cpu.set_reg(12, 0); // a2 = addr_hi
        sbi_call(&mut cpu, SBI_DBCN, 0, msg.len() as u64, RAM_BASE + 0x1000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().uart_output(), msg);
        assert_eq!(cpu.reg(10), 0); // error
        assert_eq!(cpu.reg(11), msg.len() as u64); // bytes written
                                                   // Write byte.
        sbi_call(&mut cpu, SBI_DBCN, 2, b'!' as u64, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().uart_output()[msg.len()], b'!');
        assert_eq!(cpu.reg(10), 0);
    }

    #[test]
    fn dbcn_read_fills_guest_memory_from_input() {
        let mut cpu = test_cpu();
        cpu.bus.inner().uart_push_input_str("ab");
        cpu.set_reg(12, 0); // a2 = addr_hi
        sbi_call(&mut cpu, SBI_DBCN, 1, 4, RAM_BASE + 0x2000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 2); // only 2 bytes waited
        assert_eq!(
            cpu.bus.inner().ram_snapshot(RAM_BASE + 0x2000, 1).unwrap()[0],
            b'a'
        );
        assert_eq!(
            cpu.bus.inner().ram_snapshot(RAM_BASE + 0x2001, 1).unwrap()[0],
            b'b'
        );
    }

    #[test]
    fn time_set_timer_writes_mtimecmp() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_TIME, 0, 0x1234_5678, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.bus.inner().mtimecmp(0), 0x1234_5678);
        assert_eq!(cpu.reg(10), 0);
        // Unknown TIME fid -> -2.
        sbi_call(&mut cpu, SBI_TIME, 1, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
    }

    #[test]
    fn time_set_timer_is_per_hart() {
        // Hart 1's set_timer must not touch hart 0's MTIMECMP.
        let mut cpu = test_cpu_harts(2);
        cpu.hart_id = 1;
        sbi_call(&mut cpu, SBI_TIME, 0, 0xabcd, 0);
        assert!(handle_sbi(&mut cpu));
        let bus = cpu.bus.inner();
        assert_eq!(bus.mtimecmp(1), 0xabcd);
        assert_eq!(bus.mtimecmp(0), u64::MAX);
    }

    #[test]
    fn base_version_impl_and_probe() {
        let mut cpu = test_cpu();
        // Spec convention: a0 = error, a1 = value; probe is
        // fid 3, get_impl_version fid 2, mvendorid fid 4.
        sbi_call(&mut cpu, SBI_BASE, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 2 << 24); // spec version 2.0
        sbi_call(&mut cpu, SBI_BASE, 1, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(11), 0); // impl id: generic
        sbi_call(&mut cpu, SBI_BASE, 2, 0, 0); // get_impl_version
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, SBI_BASE, 3, SBI_DBCN, 0); // probe
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 1);
        sbi_call(&mut cpu, SBI_BASE, 3, 0xdead, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(11), 0);
        sbi_call(&mut cpu, SBI_BASE, 4, 0, 0); // get_mvendorid
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 0);
        sbi_call(&mut cpu, SBI_BASE, 9, 0, 0); // unknown fid
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
    }

    #[test]
    fn hsm_ipi_rfnc_and_unknown_eid() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_HSM, 2, 0, 0); // hart_get_status hart 0
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 0); // started, in a1
        sbi_call(&mut cpu, SBI_HSM, 2, 1, 0); // hart 1: no such hart
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_INVALID_PARAM as u64);
        // hart_start on the already-running hart 0: -5.
        sbi_call(&mut cpu, SBI_HSM, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_ALREADY_STARTED as u64);
        // hart_start on a non-existent hart: INVALID_PARAM.
        sbi_call(&mut cpu, SBI_HSM, 0, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_INVALID_PARAM as u64);
        sbi_call(&mut cpu, SBI_IPI, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, SBI_RFNC, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        sbi_call(&mut cpu, 0xdead_beef, 0, 0, 0); // unknown extension
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
        assert_eq!(cpu.reg(11), 0);
    }

    #[test]
    fn hsm_start_queues_request_for_a_stopped_hart() {
        let mut cpu = test_cpu_harts(2);
        // Hart 1 is stopped at boot.
        sbi_call(&mut cpu, SBI_HSM, 2, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 1); // stopped, in a1
                                    // Start it at 0x80200000 with opaque = DTB address.
        cpu.set_reg(12, 0x8700_0000); // a2 = opaque
        sbi_call(&mut cpu, SBI_HSM, 0, 1, 0x8020_0000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        {
            let bus = cpu.bus.inner();
            assert_eq!(bus.hart_state(1), HartState::Started);
            assert_eq!(bus.take_hart_start_req(1), Some((0x8020_0000, 0x8700_0000)));
        }
        // Starting it again: already started (-7 per spec).
        sbi_call(&mut cpu, SBI_HSM, 0, 1, 0x8020_0000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_ALREADY_STARTED as u64);
        // hart_get_status now reports started.
        sbi_call(&mut cpu, SBI_HSM, 2, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 0);
        // hart_suspend non-retentive with a resume address
        // outside RAM: INVALID_ADDRESS (suspend itself is
        // supported since GUI stage 7).
        sbi_call(&mut cpu, SBI_HSM, 3, 1, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_INVALID_ADDRESS as u64);
    }

    #[test]
    fn ipi_sets_msip_on_the_targeted_hart_only() {
        let mut cpu = test_cpu_harts(4);
        // Hart 0 sends an IPI to hart 2 only (mask bit 2, base 0).
        sbi_call(&mut cpu, SBI_IPI, 0, 1 << 2, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        let bus = cpu.bus.inner();
        assert_eq!(bus.clint().msip(0), 0);
        assert_eq!(bus.clint().msip(1), 0);
        assert_eq!(bus.clint().msip(2), 1);
        assert_eq!(bus.clint().msip(3), 0);
        // Mask all-ones targets every hart.
        sbi_call(&mut cpu, SBI_IPI, 0, u64::MAX, 0);
        assert!(handle_sbi(&mut cpu));
        let bus = cpu.bus.inner();
        assert_eq!(bus.clint().msip(0), 1);
        assert_eq!(bus.clint().msip(1), 1);
        assert_eq!(bus.clint().msip(2), 1);
        assert_eq!(bus.clint().msip(3), 1);
        // Mask with base: mask bit 0, base 3 -> hart 3 only.
        cpu.bus.inner().clint().clear_all_msip();
        sbi_call(&mut cpu, SBI_IPI, 0, 1, 3);
        assert!(handle_sbi(&mut cpu));
        let bus = cpu.bus.inner();
        assert_eq!(bus.clint().msip(0), 0);
        assert_eq!(bus.clint().msip(1), 0);
        assert_eq!(bus.clint().msip(2), 0);
        assert_eq!(bus.clint().msip(3), 1);
    }

    #[test]
    fn srst_records_power_requests_and_rejects_reserved() {
        let mut cpu = test_cpu();
        // Shutdown (type 0), cold reboot (1), warm reboot (2),
        // reasons 0/1: each records the matching request.
        for (ty, reason, want) in [
            (0, 0, PowerRequest::Shutdown),
            (0, 1, PowerRequest::Shutdown),
            (1, 0, PowerRequest::ColdReboot),
            (2, 1, PowerRequest::WarmReboot),
        ] {
            sbi_call(&mut cpu, SBI_SRST, 0, ty, reason);
            assert!(handle_sbi(&mut cpu));
            assert_eq!(cpu.reg(10), 0);
            assert_eq!(cpu.bus.inner().take_power_request(), Some(want));
        }
        // Reserved type, reserved reason, platform type: all
        // INVALID_PARAM, nothing recorded.
        for (ty, reason) in [(3, 0), (0, 2), (0x8000_0000, 0)] {
            sbi_call(&mut cpu, SBI_SRST, 0, ty, reason);
            assert!(handle_sbi(&mut cpu));
            assert_eq!(cpu.reg(10), SBI_ERR_INVALID_PARAM as u64);
            assert_eq!(cpu.bus.inner().power_request(), None);
        }
        // Unknown fid: NOT_SUPPORTED.
        sbi_call(&mut cpu, SBI_SRST, 1, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_NOT_SUPPORTED as u64);
    }

    #[test]
    fn legacy_shutdown_records_power_off() {
        let mut cpu = test_cpu();
        sbi_call(&mut cpu, SBI_LEGACY_SHUTDOWN, 0, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(
            cpu.bus.inner().take_power_request(),
            Some(PowerRequest::Shutdown)
        );
    }

    #[test]
    fn susp_records_system_suspend_and_validates() {
        // Two harts: hart 1 starts Stopped, so suspend is legal.
        let mut cpu = test_cpu_harts(2);
        cpu.set_reg(12, 0x1234); // opaque
        sbi_call(&mut cpu, SBI_SUSP, 0, 0, RAM_BASE + 0x2000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        let susp = cpu.bus.inner().system_suspend().unwrap();
        assert_eq!(susp.hart, 0);
        assert_eq!(susp.resume_addr, RAM_BASE + 0x2000);
        assert_eq!(susp.opaque, 0x1234);
        cpu.bus.inner().clear_system_suspend();
        // Reserved and platform sleep types: INVALID_PARAM.
        for ty in [1u64, 0x8000_0000] {
            sbi_call(&mut cpu, SBI_SUSP, 0, ty, RAM_BASE + 0x2000);
            assert!(handle_sbi(&mut cpu));
            assert_eq!(cpu.reg(10), SBI_ERR_INVALID_PARAM as u64);
            assert!(cpu.bus.inner().system_suspend().is_none());
        }
        // Resume address outside RAM: INVALID_ADDRESS.
        sbi_call(&mut cpu, SBI_SUSP, 0, 0, 0x1000_0000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_INVALID_ADDRESS as u64);
        // Another hart Started: INVALID_STATE.
        assert!(cpu.bus.inner().queue_hart_start(1, RAM_BASE, 0));
        sbi_call(&mut cpu, SBI_SUSP, 0, 0, RAM_BASE + 0x2000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_INVALID_STATE as u64);
        assert!(cpu.bus.inner().system_suspend().is_none());
    }

    #[test]
    fn hsm_hart_suspend_parks_and_reports_status() {
        let mut cpu = test_cpu_harts(2);
        // Retentive (type 0): parked, status reads 4.
        sbi_call(&mut cpu, SBI_HSM, 3, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.bus.inner().hart_state(0), HartState::Suspended);
        sbi_call(&mut cpu, SBI_HSM, 2, 0, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        assert_eq!(cpu.reg(11), 4); // suspended, in a1
                                    // A suspended hart cannot be hart_start-ed.
        sbi_call(&mut cpu, SBI_HSM, 0, 0, RAM_BASE);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_ALREADY_STARTED as u64);
        assert_eq!(SBI_ERR_ALREADY_STARTED, -7);
        // Wake clears the record and marks it Started.
        let rec = cpu.bus.inner().wake_hart(0).unwrap();
        assert!(!rec.non_retentive);
        assert_eq!(cpu.bus.inner().hart_state(0), HartState::Started);
        // Non-retentive (type 1) records resume addr/opaque.
        cpu.set_reg(12, 0x99);
        sbi_call(&mut cpu, SBI_HSM, 3, 1, RAM_BASE + 0x3000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), 0);
        let rec = cpu.bus.inner().hart_suspend(0).unwrap();
        assert!(rec.non_retentive);
        assert_eq!(rec.resume_addr, RAM_BASE + 0x3000);
        assert_eq!(rec.opaque, 0x99);
        cpu.bus.inner().wake_hart(0);
        // Bad resume address and reserved type.
        sbi_call(&mut cpu, SBI_HSM, 3, 1, 0x1000);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_INVALID_ADDRESS as u64);
        sbi_call(&mut cpu, SBI_HSM, 3, 2, 0);
        assert!(handle_sbi(&mut cpu));
        assert_eq!(cpu.reg(10), SBI_ERR_INVALID_PARAM as u64);
        assert_eq!(cpu.bus.inner().hart_state(0), HartState::Started);
    }

    #[test]
    fn probe_reports_srst_and_susp() {
        let mut cpu = test_cpu();
        for ext in [SBI_SRST, SBI_SUSP] {
            sbi_call(&mut cpu, SBI_BASE, 3, ext, 0); // probe fid
            assert!(handle_sbi(&mut cpu));
            assert_eq!(cpu.reg(10), 0);
            assert_eq!(cpu.reg(11), 1, "extension {ext:#x} probed present");
        }
    }

    #[test]
    fn m_mode_ecall_is_not_sbi() {
        let mut cpu = test_cpu();
        cpu.privilege = PrivilegeMode::Machine;
        // MPP = M: the ECALL came from M-mode itself.
        cpu.csrs
            .raw_write(rv_core::CSR_MSTATUS, 3 << rv_core::MSTATUS_MPP_SHIFT);
        sbi_call(&mut cpu, SBI_LEGACY_PUTCHAR, 0, b'A' as u64, 0);
        assert!(!handle_sbi(&mut cpu));
        assert!(cpu.bus.inner().uart_output().is_empty());
    }
}
