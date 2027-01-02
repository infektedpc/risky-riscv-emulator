# rv64-emu parallel harts — design

## Status (as built, 2026-12-08 ~01:40 MST — nothing pushed)
- Trees verified vs GitHub heads 2026-12-08: rv-core `74f66bab`, rv-devices `2425fdb4`
  (includes round-9 disk-attach fix), rv64-emu `07d8545e`, rv64-emu-gui `fde650eb`.
  Local trees matched; no sync needed. Remote heads unchanged at the end.
- Gates: rv-core 125/125, rv-devices 83/83, rv-cli 5/5, rv64-emu-gui 43/43.
- Measured (release CLI, round-11 kernel SHA `6e380a1a…`, round-11 disk, 100M steps,
  this machine, clean runs — see `bench.log`): sequential smp1 6.67M/s,
  sequential smp4 5.56M/s, parallel smp1 7.14M/s, parallel smp4 7.14M/s.
  Session-start baselines on the old code (smp1 1.074M/s, smp4 0.960M/s) were
  measured under load and are NOT a clean before/after; the honest comparison
  is sequential vs parallel on the new code, same machine, same workload:
  parallel is ~1.28x sequential for smp4 and ~1.07x for smp1. Caveat: this
  boot workload is effectively single-hart (secondary harts never start in
  the measured window — hart pcs `[2149739262, 0, 0, 0]`), so there is almost
  nothing to parallelize; a genuinely multi-hart-busy guest (Linux SMP boot)
  would show more, but no real vmlinux/rootfs exists in the sandbox to prove
  it. Note the sequential path itself got much faster than the old code's
  ~1M/s — mostly the lock-free RAM + derived clock, but the old baseline was
  also contended, so do not quote a 6x speedup.
- Boot proofs (2B-step release CLI runs, round-11 kernel + disk — see
  `boot2.log`): sequential smp1 reached the `rustos> ` prompt in 369 s
  (scheduler live, uptime ticks advancing, sh/compositor/terminal spawned);
  parallel smp4 reached it in 460 s (all 3 secondary harts up, "timer
  live"). Both runs ended on the step budget (rc 124), as expected — the
  prompt is the proof, not the exit code. Known kernel-side issue, NOT an
  emulator regression: terminal pid 7 deterministically faults in memcpy
  (scause=0xd, load from 0x40030) and init restarts it as pid 8 — the same
  finding round 11 already recorded. The first attempt (pre-STIP-fix)
  stalled after "scheduler live" in BOTH modes — see the STIP note below;
  that was a real regression from the redesign, not a kernel problem, and
  it is fixed + regression-tested.
- Gates (final, this session): rv-core 125/125, rv-devices 84/84 (83 + the
  STIP regression test), rv-cli 5/5, rv64-emu-gui 43/43.
- Shaped-kernel Linux path: not re-run in this session (no real vmlinux in
  the sandbox); the shaped kernel's loader path is unchanged by this work
  except for the shared-bus API it already used. Real-vmlinux proof to
  mount_root is still owed on the host machine.
- No real vmlinux / riscv_rootfs.img in the sandbox (only `linux-pi-repro/vmlinux-shaped`).
  Real-vmlinux proof to mount_root is owed on the host machine.
- Two pre-existing failures from the earlier session's bus rewrite were fixed
  along the way (they blocked the rv-devices gate): CLINT `msip`/`set_msip`
  guarded on `hart < 32` instead of the hart count (out-of-range hart 9 read
  back 1), and the virtio GPU harness wrote command bytes through `peek()`'s
  owned `Vec` copy, so the request never reached RAM (CREATE_2D/GET_DISPLAY_INFO
  returned ERR_UNSPEC). Also fixed: `Ram::new` built 128 MiB with one closure
  call per byte — 9.77 s in debug, which blew every GUI test's 5 s load timeout;
  it now uses a bulk zeroed (`calloc`) allocation (158 µs).

## Problem
Today the GUI runs emulation on ONE background thread and the harts step round-robin
on it; the CLI is single-threaded. `--smp 4` splits one thread's time four ways on
one CPU core. The bus is `SharedBus(Rc<RefCell<SystemBus>>)` — not thread-safe at all.

## Why a naive Arc<Mutex<SystemBus>> cannot win
Every instruction does 1-2 fetch calls plus loads/stores through the bus. A global
mutex would serialize all of that: total throughput ≈ single-threaded minus lock
overhead, and virtio-notify queue drains (long holds) would serialize badly.
Measured, don't assume — but the design must not start from a global lock.

## Design: lock-free RAM fast path + mutex-guarded devices
Split `SystemBus` into two parts behind one `SharedBus(Arc<...>)` handle:

1. **RAM: `Vec<AtomicU8>` (new `Ram` type), lock-free, `Ordering::Relaxed`.**
   Loads/fetches/stores to RAM never take a lock. Multi-byte accesses stay
   byte-wise (current behaviour). Bulk ops (loader `write_ram`/`zero_ram`,
   virtio queue copies) loop per byte. `Vec<AtomicU8>` is 1 byte/element on
   x86-64; Relaxed atomic u8 ops compile to plain `mov`.
2. **Devices: `Mutex<Devices>`** — UART, CLINT regs, PLIC, FB regs, virtio regs
   + disk image. MMIO is rare relative to RAM (per-instruction cost ~0).
   FB pixels are a second lock-free `Vec<AtomicU8>` (a guest blit must not
   pay a mutex per byte; torn reads during a blit are benign tearing).
3. **Atomics mutex: `Mutex<()>`** — guards AMO read-modify-write, LR load+register,
   SC check+store, and every RAM store's reservation invalidation (lock, write,
   invalidate, unlock). Stores are ~15% of instructions; uncontended cost ~20ns.
   Loads/fetches pay nothing.
4. **CLINT time becomes derived, not ticked:** per-hart padded `AtomicU64` step
   counters (one cache line each) + `mtime_base: AtomicU64` (MMIO writes to
   mtime re-base it). `mtime = max(hart_steps) + mtime_base` — the busiest
   hart sets the machine time, preserving the old 1-tick-per-round rate, and
   `time == mtime` exactly on every hart (load-bearing: a deadline read from
   `time` armed via SBI TIME must not land behind `mtime`). `mtimecmp`:
   per-hart `AtomicU64`; `msip`: `AtomicU32` bitmask. The `time` CSR reads the
   shared mtime (Cpu gains a time source; `mcycle` stays the per-hart
   counter). WFI: a sleeping hart sleeps in 100 µs slices and re-checks; when
   ALL running harts wait, one thread (under `advance_lock`) advances the
   time base 10,000 so a timer can wake a sleeper.
5. **PLIC delivery without a per-step lock:** a global `AtomicU64 plic_generation`
   bumped on every PLIC state mutation (under the device mutex). Each hart thread
   loads it once per step; only on change does it lock the device mutex and
   recompute its MEIP/SEIP bits. Timer (mtime/mtimecmp/msip atomics) is checked
   every step lock-free. External-interrupt latency ≤ 1 step after a change.
6. **Per-hart threads, spawned per chunk, joined at chunk end.** The supervisor
   (CLI `run()` once; GUI `run_chunk` per ~50ms tick) spawns one OS thread per
   STARTED hart, each thread owns its `Cpu` for the chunk and returns it with its
   result. Spawn cost ~30µs/thread is negligible against a chunk. Pause/Stop/
   Reset keep today's semantics for free (pause = don't call run; stop = drop).
   SBI (HSM start/IPI/TIME), trap-to-0 failure, EBREAK halt, and the M-interrupt
   forward all run on the owning hart's thread; `hart_start` only queues a
   request — the target hart applies it at its next chunk boundary.
   `mtip_forwarded_mtimecmp` moves into per-hart shared state (must survive
   across chunks — it cannot live in a per-chunk thread local). As built it is
   a `Vec<AtomicU64>` with `u64::MAX` = "none forwarded" (a genuine mtimecmp
   of MAX never fires, so the sentinel cannot collide with a real forward) —
   NOT a mutex: the table is read on every step, and a lock there taxed the
   hot path. The sequential pump keeps a PLIC generation cursor across
   rounds and recomputes a hart's MEIP/SEIP only when the generation moved
   (a moved generation forces a recompute for EVERY hart — the bits live in
   each hart's own mip, so a shared cursor would leave later harts stale);
   stopped harts are skipped outright (in an smp4 boot where only hart 0
   runs, refreshing them was three quarters of the pump's work). The
   sequential loop hoists its two `Arc` clones (shared state + bus) out of
   the per-step path — cloning them per retired instruction cost ~a third
   of the loop's time.

## What changes, guest-visible
- **Interleaving becomes nondeterministic.** Today the round-robin order is
  deterministic; threaded harts interleave by OS scheduling. Guest races that
  were hidden by the fixed interleaving can now show (that is also true on real
  hardware and on QEMU). The single-threaded path stays the DEFAULT until the
  threaded path proves faster AND correct; threaded mode is behind `--parallel`
  (CLI) and a GUI flag.
- Timer rate: mtime tracks the busiest hart's retired steps, as before
  (the old code ticked once per round-robin round = one tick per step of any
  single hart).
- External (PLIC) interrupt latency: ≤1 step after the line changes (was: next
  round's pump).
- No change to: pause/stop/reset, pause-on-fault, load paths, DTB, disk attach,
  UART echo, frame snapshots (taken between chunks, under the device mutex).

## The STIP stall (a real regression from the redesign, fixed)
The first boot proofs stalled after "scheduler live" in BOTH modes: 2B steps,
no `rustos> ` prompt, hart parked in the idle WFI loop. Root cause: the
redesign set STIP only via the MTIP forward, but the RustOS kernel never sets
MIE.MTIE — it enables the timer via sie.STIE only — so MTIP is never taken,
the forward never runs, and the tick never reaches S-mode. The OLD pump set
STIP = timer_pending every round (level-driven), which made the timer work
regardless of MTIE; the forward was dead code for this kernel. Fix:
`refresh_interrupts` sets STIP level-driven from the timer again (the SBI
set_timer clear + re-arm contract is unchanged), while MTIP keeps its
forwarded-suppression for guests that DO enable MTIE. Regression test:
`timer_tick_reaches_supervisor_without_mtie` (S-mode, sie.STIE only, no
MIE.MTIE — asserts STIP is set by a plain pump and the STI is taken to
stvec). The test also caught a trap of its own: `raw_write(CSR_SIE, …)`
bypasses the sie→mie aliasing (only `write` routes it), and without the
handoff mideleg the STI targets M-mode and fails the run — both fixed in
the test. Related fix in the same pass: the parallel WFI sleep loop only
re-checked interrupts every ~10 ms (the periodic break), so a guest idling
in WFI between virtio completions ran at half speed; it now breaks out as
soon as any mip bit is set (a spurious wake just re-enters WFI).

## As-built notes (what the plan got wrong, and why)
- The proactive M-interrupt forward must NOT step or `mret`: no trap was
  taken, so there is nothing to return from — it only clears the machine bit
  and sets the S-level bit, leaving the hart at its current pc. The taken-to-0
  case (a hart in S-mode whose machine interrupt lands on `mtvec == 0`) keeps
  the old cause-based forward + `mret`, since a trap WAS taken there. Both
  live in `system.rs` as free functions shared by the two runners
  (`forward_machine_interrupt` / `forward_taken_machine_interrupt`), with the
  per-outcome SBI / EBREAK / trap-to-0 logic in `handle_step_outcome`.
- `refresh_interrupts` suppresses MTIP while the current mtimecmp is the one
  already forwarded; without that, the cleared MTIP would be re-asserted on
  every step and an M-mode hart with `mtvec == 0` would retake forever.
- Parallel step accounting counts retired instructions (batched 4096-step
  claims keep `--max-instructions` total-step semantics); sequential counts
  step calls including WFI waits. The two numbers are not directly comparable
  as "steps", but the guest-visible behavior is identical (byte-identical UART
  output at 100M steps in both modes, smp1 and smp4).
- `run_chunk` needs no parallel variant: the GUI's `run_chunk` calls `run()`,
  which dispatches on the `parallel` flag.

## Files (changed)
- `rv-devices/src/bus.rs`: `Ram`, `Devices`, new `SharedBus(Arc<...>)`,
  `MemoryBus` impls, virtio queue signatures (`&mut [u8]` → `&Ram`).
- `rv-devices/src/clint.rs`: atomics, derived mtime.
- `rv-devices/src/plic.rs`: generation counter.
- `rv-devices/src/system.rs`: `run_parallel` / parallel `run_chunk`, `HartShared`,
  per-hart outcome handling extracted from `run()`.
- `rv-devices/src/sbi.rs`: SBI via the new bus API (no borrow guards).
- `rv-core/src/mmu.rs`: `MemoryBus` trait gains atomic RMW methods with
  read+write defaults (FlatMemory keeps working unchanged).
- `rv-core/src/cpu.rs`: AMO/LR/SC via the new atomic trait methods; `time` CSR
  from the shared mtime source.
- `rv64-emu/rv-cli/src/main.rs`: `--parallel` flag.
- `rv64-emu-gui/src/emu_thread.rs`: `Command::SetParallel(bool)` (no UI button
  yet — exists for tests and a future toggle), applied at load and on the next
  chunk; `frame()` via `gpu_scanout_snapshot()` / `framebuffer_snapshot()` /
  `with_devices` (the FB `enabled` check is preserved — the pixel buffer is
  preallocated even when disabled); input events via `push_input_event`.
- `rv-devices/src/bus.rs`: `Ram::new` bulk zeroed allocation; `ram_size()` and
  `reset_hart_states()` accessors; `read_u32_mmio_locked` takes `&mut Devices`
  (PLIC claim reads mutate); LR/SC trait-vs-inherent shadowing fixed with
  explicit UFCS calls to the inherent `&self` methods (inside `impl MemoryBus`,
  `self.register_reservation` etc. resolve to the trait's `&mut self` method,
  which the atomics lock forbids).
- `rv-devices/src/clint.rs`: `msip`/`set_msip` range guard is the hart count,
  not 32.
- `rv-devices/src/virtio.rs`: GPU harness writes go through `poke`, not the
  owned `Vec` from `peek`.
- Tests: everything that poked `bus.ram[...]`, `bus.uart.*`, `bus.plic.*`,
  `bus.clint.mtime`, `bus.hart_states`, `bus.hart_start_reqs` moved to the new
  API (`ram_snapshot`, `uart_input_len`, `plic_pending_bits`,
  `set_mtime`/`clint()`, `with_devices`, `SharedBus::clone()` + trait methods).
  The stdin test waits (bounded, 5 s) for the async drain thread instead of
  assuming `pump()` delivers.
- Tests that poke `bus.ram[...]`, `bus.uart.output`, `bus.plic.pending`,
  `bus.clint.mtime`, `bus.hart_states`, `bus.hart_start_reqs` move to the new API.

## Gates / proof (before reporting)
- Full suites green: rv-core, rv-devices, rv-cli, rv64-emu-gui (debug + the
  gate script where applicable; GUI tests run headless in the sandbox).
- RustOS round-11 kernel boots to `rustos> ` via CLI, smp1 (single-threaded
  path) and smp4 (threaded path). GUI proof needs a display — headless GUI
  tests + the on-box check.
- Linux path: shaped kernel runs at least as far as before; real vmlinux to
  mount_root is owed on the host machine (no vmlinux/rootfs in the sandbox).
- instr/sec BEFORE vs AFTER, same workload, release builds, this machine.
  Note: this VM has 4 vCPUs but the cell is 1.5 shared CPUs — sandbox numbers
  understate a 4-core box; say so.
