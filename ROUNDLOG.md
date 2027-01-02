# rv64-emu round log

One entry per round: what landed, test counts, known limits.

## Round 1 — Skeleton + RV64I core (2026-12-04)

**What landed**

- Workspace at `rv64-emu/` with four crates (resolver 2, edition 2021):
  `rv-core`, `rv-devices` (stub), `rv-linux-user` (stub), `rv-cli`
  (stub binary, prints usage).
- `rv-core` (the real work):
  - `src/decode.rs` — table-driven decoder: field extraction, all five
    sign-extended immediates (I/S/B/U/J), `Instruction` enum. Decoding
    and execution are separate steps. M/A/C/F/D and unknown encodings
    decode to `Instruction::Illegal`.
  - `src/cpu.rs` — `Cpu<B: MemoryBus>`: `regs`/`fregs` (x0 hardwired,
    f32 NaN-boxing per the proven core: canonical NaN `0x7fc00000`
    boxes to `0xffff_ffff_7fc00000`), `pc`, `privilege` (U/S/M),
    `reservation` (LR/SC, Round 3), `step()` returning `StepOutcome`
    (`Ran` / `Trapped` / `Ecall` / `Ebreak` / `Halted`), `run()`.
    Full RV64I execution: LUI, AUIPC, JAL, JALR (bit 0 cleared),
    all 6 branches, all 8 loads, all 4 stores, OP-IMM + OP-IMM-32,
    OP + OP-32, FENCE/FENCE.I (no-op), ECALL/EBREAK as events,
    Zicsr CSRRW/CSRRS/CSRRC + immediates.
  - `src/csr.rs` — `CsrFile` with the proven core's masking: `sstatus`
    / `sie` / `sip` as masked views, `fcsr` as packed `fflags`+`frm`,
    `satp` WARL (Bare/Sv39 only — the Sv57 trap from the kernel boot),
    `misa`/`mhartid`/etc. read-only, counters read live values.
    New vs the proven core: CSR privilege check (bits [9:8] of the
    address vs current mode → IllegalInstruction).
  - `src/mmu.rs` — `MemoryBus` trait (fault-returning, never panics),
    `Trap`/`TrapKind` with cause codes, `FlatMemory` (Vec-backed,
    page-granular R/W/X perms, unmapped = access fault, misaligned
    multi-byte = misaligned trap). `fetch_u32` is the Round 6 hook
    for the X-permission check + Sv39 translation.
- `rv-core/README.md`, workspace `README.md`, this log.

**Verification**

- `cargo test --workspace`: **48 passed, 0 failed** (decode 9,
  cpu 26, csr 7, mmu 6). All in `rv-core`; the three stub crates
  compile with 0 tests.
- `cargo clippy --workspace --all-targets`: **0 warnings, 0 errors**.
- `cargo fmt --check`: clean.
- `cargo run -p rv-cli`: prints usage, exits 0.

**Carried over from the proven core** (`riscv-emulator-android`,
which booted a real Debian kernel and had 17 CPU bugs fixed in the
process): LUI/AUIPC 20-bit sign-extension, shift-immediate `funct7`
validation (RV64 shamt is 6 bits), `satp` WARL, `sstatus`/`sie`/`sip`
masking, `fcsr` packing, `misa`/`mhartid` read-only, counter-CSR
read-only fault rule for CSRRW/CSRRWI, `medeleg`/`mideleg` register
slots (values set by the handoff code in a later round).

**Deliberate differences from the proven core**

- `FlatMemory` faults on misaligned multi-byte accesses; the proven
  core handled unaligned loads byte-wise. User-mode Linux binaries
  are normally aligned; revisit if a real binary trips it.
- Traps are *reported* (`StepOutcome::Trapped`, pc left at the
  faulting instruction), not taken — no `mtvec`/`stvec` redirection
  yet (Round 6).
- `TIME` reads the cycle count (no CLINT yet, Round 6).
- CSR privilege check added (the proven core did not have it).

**Known limits / deferred to later rounds**

- M (Round 3), A incl. LR/SC (Round 3), C (Round 3), F/D (Round 4)
  all decode to `Illegal` and trap.
- No RVC: fetch requires 4-byte-aligned pc
  (`InstructionAddressMisaligned` otherwise).
- MRET/SRET/WFI/SFENCE.VMA decode to `Illegal` (Round 6).
- No trap delegation handling, no Sv39 walk, no interrupts
  (Round 6).
- No ELF loader, no syscalls, no runner (Round 2).
- No devices (Round 6).
- FP state exists (regs + `fcsr` + NaN-boxing + FS-dirty marking)
  but no FP instructions execute yet (Round 5).

## Round 2 — User-mode hello world (2026-12-04)

**What landed**

- `rv-linux-user/src/elf.rs` — ELF64 LE RISC-V loader, adapted
  from the proven core's `elf.rs` (same hand-written parsing, plus
  file offsets on segments, `PT_INTERP` rejection, and the loader
  itself): validates the header (64-bit LE, e_machine 243,
  ET_EXEC/ET_DYN), loads `PT_LOAD` segments into `FlatMemory`
  with their `p_flags` permissions, zero-fills `.bss`
  (`p_memsz > p_filesz`), unmaps everything outside the segments
  (stray accesses fault), and returns `LoadInfo` (entry, segments,
  `AT_PHDR` address, `phentsize`/`phnum`, page-aligned initial brk).
- `rv-linux-user/src/stack.rs` — initial stack + auxv at the top
  of guest memory: argc/argv/envp pointers + strings, auxv
  (`AT_PHDR`, `AT_PHENT`, `AT_PHNUM`, `AT_PAGESZ=4096`,
  `AT_HWCAP=0`, `AT_CLKTCK=100`, `AT_RANDOM` → 16 bytes from
  `/dev/urandom` with a fixed-seed fallback, `AT_ENTRY`,
  `AT_NULL`), 16-byte-aligned `sp`, 8 MiB stack with an unmapped
  guard page above it. (Parity pad keeps `sp` 16-aligned for any
  argc/envp count.)
- `rv-linux-user/src/syscall.rs` — the Linux syscall bridge
  (`a7` = number, `a0`–`a5` = args, `a0` = return). Implemented:
  exit 93, exit_group 94, write 64, read 63, openat 56, close 57,
  fstat 80, newfstatat 79, lseek 62, mmap 222, mprotect 226,
  munmap 215, brk 214, uname 160, getrandom 278,
  clock_gettime 113, ioctl 29 (`TIOCGWINSZ` only), prlimit64 261.
  Guest errors return negative Linux errnos in `a0` (unknown
  syscall → `-ENOSYS`, bad pointer → `-EFAULT`); the emulator
  never crashes on a guest error. Guest buffers go through the
  `MemoryBus`. Guest fds 0/1/2 are host stdio; 3+ are host
  `File`s. `mmap` is anonymous + file-backed, allocated downward
  from below the stack, with `MAP_FIXED` / hint support and
  allocation tracking (partial `munmap` splits records). `brk`
  maps/unmaps heap pages as it grows/shrinks. `struct stat` is the
  riscv64 asm-generic 128-byte layout.
- `rv-linux-user/src/emu.rs` — `UserEmulator`: owns
  `Cpu<FlatMemory>` + bridge state, `load_elf(bytes, argv, envp)`
  (CPU to user mode at `e_entry`, `a0` = argc, `a1` = argv,
  `sp` set), `run(RunOptions)` (max steps, `--trace` logging)
  returning `Exited(code)` / `Trapped` / `Ebreak` / `MaxSteps`.
  Guest layout (256 MiB): segments low, heap up to `0x0800_0000`,
  mmap area down from `0x0F7F_F000`, 8 MiB stack to `0x0FFF_F000`.
- `rv-linux-user/src/testelf.rs` — hand-assembled test ELFs:
  minimal instruction encoders + a valid ELF64 builder + a
  hello-world program (`write` + `exit_group`). No riscv64 cross
  toolchain exists in the sandbox, so this stands in for a
  cross-compiled static musl binary.
- `rv-cli/src/main.rs` — real runner: `rv64-emu
  [--max-instructions N] [--trace] [--dump-regs] [--env KEY=VAL
  ...] [--] <program> [args...]`. Process exit code = guest exit
  code; traps / `EBREAK` exit 1, exhausted budget exits 124,
  usage/load errors exit 2/1 with a stderr message.

**Verification**

- `cargo test --workspace`: **77 passed, 0 failed** (rv-core 48
  unchanged, rv-linux-user 22 new, rv-cli 7 new integration
  tests). New coverage: ELF loader (two-segment load with right
  perms + zeroed `.bss`, `AT_PHDR` value, bad magic / wrong
  machine / truncated / dynamic-binary rejection, segment out of
  RAM), stack/auxv (sp alignment, argc/argv/envp readable from
  guest memory, `AT_PHDR`/`AT_ENTRY`/`AT_NULL` present), syscall
  bridge (file write/read round-trip + `fstat` size, brk grow/
  shrink/query, mmap/munmap/mprotect round-trip + file-backed
  mmap, uname/clock/getrandom/ioctl/prlimit64, unknown syscall →
  `-ENOSYS`, bad pointer → `-EFAULT`), emulator (hello exits 0 in
  9 steps, trap stops the run, spin loop hits `MaxSteps`).
- **Hello-world gate (direct runs of the built binary):**
  `rv64-emu hello0.elf` prints `hello from rv64-emu` + newline,
  exit 0 — stdout verified **byte-identical** to the expected 20
  bytes (`cmp` clean). `hello42.elf` exits 42 with the same
  stdout; `hello-err.elf` writes the message to stderr, stdout
  empty, exit 0. `--trace`, `--dump-regs`, `--max-instructions 3`
  (exit 124), and a bad ELF (exit 1, `file too short to be an
  ELF`) all behave as documented.
- `cargo clippy --workspace --all-targets`: **0 warnings,
  0 errors**.
- `cargo fmt --check`: clean.

**Known limits / deferred**

- Dynamic binaries unsupported: `PT_INTERP` is rejected at load
  (only static executables / static PIE).
- `mmap`: `MAP_SHARED` is treated as private (no shared-file
  semantics); no `MAP_FIXED_NOREPLACE`; `MAP_FIXED` is refused
  outside the mmap area (heap/segments/stack); no guard against a
  hint overlapping a loaded segment (hints are confined to the
  mmap area); file-backed mappings are a snapshot copy, not a
  live shared mapping.
- `openat`: guest-relative paths resolve against the host working
  directory (or a guest directory fd); no chroot/sandboxing —
  the guest can open any host path the process can.
- `read`/`write` on pipes/sockets have no special handling
  (plain host `read`/`write`); `stdin` reads block like the host.
- `ioctl`: only `TIOCGWINSZ` (24×80); everything else is
  `-ENOTTY`. `prlimit64`: only pid 0, stored limits only.
- `clock_gettime`: `CLOCK_REALTIME` / `CLOCK_MONOTONIC` /
  `CLOCK_MONOTONIC_RAW` only.
- **No real cross-compiled binary was run**: there is no riscv64
  cross-gcc or QEMU in the sandbox. All guest code is
  hand-assembled by `testelf.rs` (AUIPC/ADDI/ECALL only). A real
  static musl binary exercises far more (startup code, relocs,
  `set_tid_address`, `rt_sigaction`, ... ) and is untested.
- Syscall buffers are copied byte-by-byte through the bus (slow
  for large transfers); bulk fast paths are a later optimisation.
- `Cpu::run` is not used by the emulator loop (it stops at the
  first ECALL); the loop steps the CPU directly.

## Round 4a — F extension (2026-12-04)

**What landed** (all in `rv-core`, plus one stale-trap test updated
in `rv-linux-user`)

- `rv-core/src/decode.rs`: new `Instruction::FloatLoad` (FLW,
  opcode 0x07 funct3 2), `FloatStore` (FSW, 0x27 funct3 2),
  `Fma` (0x43/0x47/0x4b/0x4f, fmt=0 only, rm validated: 5/6
  reserved → `Illegal`), `FloatOp` (0x53, even funct7 only).
  Decoder validates the rest: FSQRT rs2==0, FSGNJ funct3 ≤ 2,
  FMIN/FMAX ≤ 1, FCMP ≤ 2, FCVT rs2 ≤ 3, FMV.X.W/FCLASS rs2 ≤ 1,
  FMV.W.X rs2==0. FLD/FSD, FMA.D (fmt=1), odd-funct7 FP-OP and
  FCVT.S.D (0x22/0x23) stay `Illegal` for the D round.
- `rv-core/src/cpu.rs`: `execute_fma` + `execute_fp_op` —
  FLW/FSW, FMADD.S/FMSUB.S/FNMSUB.S/FNMADD.S (single-rounding via
  `f32::mul_add`), FADD/SUB/MUL/DIV/SQRT.S, FSGNJ(N/X).S,
  FMIN/FMAX.S, FCVT.W/WU/L/LU.S, FEQ/FLT/FLE.S, FCLASS.S,
  FCVT.S.W/WU/L/LU, FMV.W.X/FMV.X.W. NaN-boxing via the existing
  `set_f32`; `misa` now reports F (bit 5). Stale tests updated:
  `illegal_instruction_traps` and `trap_stops_the_run` now use FLD,
  `misa_reports_mac` expects F set / D clear.
- Rounding: RNE is real (Rust f32/f64 ops are RNE); rm=1 (RTZ)
  truncates on conversions, rm=7 (DYN) reads `frm` from fcsr, other
  modes are accepted and treated as RNE.
- fflags: NV/DZ/OF/UF/NX actually accumulated into `fcsr.fflags`
  (the proven core's `set_fflags` was dead code). Exactness for NX
  uses exact f64 pairs (Knuth TwoSum) for add/sub/FMA, exact
  products for mul — a plain f64 intermediate can itself round
  across an f32 midpoint and set NX spuriously (the FMA test pins
  such a case). Signaling NaNs canonicalize to quiet (0x7fc00000)
  with NV; quiet-NaN results canonicalize too; FSGNJ preserves NaN
  payloads (bit op, no flags). Comparisons with NaN are false
  (sNaN also sets NV). FMIN/FMAX return the non-NaN operand,
  canonical NaN if both NaN, with the spec's signed-zero rules
  (FMIN(-0,+0)=-0, FMAX(-0,+0)=+0).

**Verification**

- `cargo test --workspace`: **113 passed, 0 failed** (rv-core 84,
  rv-linux-user 22, rv-cli 7) — up from 102. New: 10 F execution
  tests + 1 F decode test. New coverage: arithmetic incl. -0,
  infinities, NaN, sNaN/qNaN; FMA single-rounding (a=1.6875,
  b=0x3fdd1c50, c=-2^-100 → 0x403a8fe3, where double-rounding gives
  0x403a8fe4; FMSUB/FNMSUB/FNMADD bit patterns also pinned);
  conversions incl. RNE ties (2.5→2, 3.5→4), RTZ, overflow/NaN →
  max int + NV, int→float NX; comparisons + all ten FCLASS.S
  classes; sign-injection (incl. NaN-payload preservation), min/max
  NaN + signed-zero; fflags accumulation (DZ|OF|NX = 0x0d) and
  frm/DYN (RTZ via frm=1); NaN-boxing round-trip
  (FMV.W.X → FADD.S → FMV.X.W); FLW/FSW round-trip + misaligned
  traps; D forms still trap.
- `cargo test -p rv-cli`: **7 passed** — hello gate intact.
- `cargo clippy --workspace --all-targets`: **0 warnings, 0 errors**.
- `cargo fmt --check`: clean.

**Deliberate differences from the proven core**

- **FMA opcode mapping fixed.** The proven core negated the wrong
  operand for FMSUB/FNMSUB and treated FNMSUB/FNMADD (0x4b/0x4f)
  as double (its `is_double` tested the opcode, not fmt bits
  [26:25]). Here 0x43=a*b+c, 0x47=a*b-c, 0x4b=-(a*b)+c,
  0x4f=-(a*b)-c, fmt=0 only.
- **Conversions are rm-aware.** The proven core ignored rm (its
  float-to-int conversions always truncated, RTZ). Here RNE
  (`round_ties_even`) is the default, RTZ truncates.
- **fflags are accumulated** (see above); the proven core never set
  them. **MULH-style note:** like Round 3's MULH fix, porting
  surfaced real bugs in the source; the fixes are pinned by tests.

**Compressed FLW/FSW — NOT implemented, deliberately.** There are
no C.FLW/C.FSW encodings in RV64: they are RV32-only. In RV64 the
quadrant-0 funct3 1/5 slots (and quadrant-2 funct3 1/5) are
C.FLD/C.FSD/C.FLDSP/C.FSDSP — D-extension forms, which stay `None`
until the D round. Decoding them as FLW/FSW would mis-execute real
RV64 binaries. No compressed-F test exists for this reason; the
existing `compressed_illegal_traps_with_halfword_tval` test still
pins c.fld (0x2000) as trapping.

**Known limits / deferred to later rounds**

- D (Round 4b): FLD/FSD, FMA.D, all odd-funct7 FP-OP, FCVT.S.D/D.S,
  and the C.FLD/C.FSD/C.FLDSP/C.FSDSP expansions still trap / are
  `None`. `misa` bit 3 (D) still clear.
- Rounding is RNE-only in effect: RDN/RUP/RMM are accepted and
  treated as RNE; only RTZ (directly or via frm/DYN) changes
  behaviour, and only on conversions. FMA/arithmetic ignore rm
  beyond acceptance.
- FDIV/FSQRT NX uses the correctly-rounded f64 quotient/root, not
  an exact value: a pathological double-rounding case could mis-set
  NX there (add/sub/mul/FMA are exact via TwoSum/product).
- FCVT.S.LU for u64 > 2^53 goes through f64, so NX can be missed
  on huge unsigned inputs.
- **riscv-tests (RV64UF) NOT available offline** (same limit as
  Round 3): no `rv64u*` binaries, no cross-gcc, no QEMU.
  Coverage relies on the targeted tests above.

## Round 4b — D extension (2026-12-04)

**What landed** (all in `rv-core`, plus one stale-trap test updated
in `rv-linux-user`)

- `rv-core/src/decode.rs`: `FloatLoad` / `FloatStore` take funct3 3
  (FLD/FSD) with a new `is_double` flag; `Fma` accepts fmt=1 with
  `is_double` (fmt 2/3 still reserved); FP-OP accepts the odd
  `funct7` values (0x01/0x05/0x09/0x0d/0x11/0x15/0x21/0x2d/0x51/
  0x61/0x71) plus FCVT.S.D (0x22, rs2 must be 1) and FCVT.D.S (0x23,
  rs2 must be 0). funct7 0x79 (FMV.D.X) does not exist and stays
  `Illegal` — the proven core implemented it; it is deliberately NOT
  ported. Compressed: C.FLD/C.FSD (quadrant 0) and C.FLDSP/C.FSDSP
  (quadrant 2) now expand to FLD/FSD, ported from the proven core's
  layouts (incl. the c.fldsp immediate-field note); c.fldsp with
  rd=x0 is `None` (reserved, matching c.lwsp/c.ldsp).
- `rv-core/src/cpu.rs`: `execute_fma` takes `is_double` (D path:
  `f64::mul_add`, same corrected negation as 4a — 0x47 negates c,
  0x4b negates a, 0x4f negates both); new `execute_fp_op_d` —
  FADD/SUB/MUL/DIV/SQRT.D, FSGNJ(N/X).D (bit ops, NaN payloads
  preserved), FMIN/FMAX.D (non-NaN operand wins, signed-zero rules),
  FCVT.W/WU/L/LU.D, FCVT.S.D/FCVT.D.S, FCVT.D.W/WU/L/LU,
  FEQ/FLT/FLE.D, FCLASS.D, FMV.X.D (full 64 bits, no sign extension).
  f64 stored raw in `fregs` (no NaN-boxing for doubles); `misa` now
  reports D (bit 3). Stale tests updated: `illegal_instruction_traps`
  and `trap_stops_the_run` now use FMV.D.X, `misa_reports_mac`
  expects D set, `compressed_illegal_traps_with_halfword_tval` uses
  c.fldsp rd=x0.
- Rounding/fflags: same conventions as 4a — RNE real, other modes
  accepted-as-RNE, RTZ on conversions (incl. FCVT.S.D and int→D,
  where RTZ steps one ulp toward zero), fflags NV/DZ/OF/UF/NX
  accumulated, sNaN→canonical NaN + NV, comparisons with NaN false.
- Exactness for NX is exact in f64, not via f64 intermediates: FADD/
  FSUB use TwoSum, FMA.D uses TwoProd+TwoSum, and FMUL/FDIV/FSQRT
  use exact integer-mantissa comparison (`exact_mul_eq`: the 106-bit
  mantissa product is exact). Porting surfaced a real gap in the
  first attempt: Dekker TwoProd's intermediates round for subnormal
  operands, so 2^-1074 * 0.5 missed UF+NX until the integer check
  replaced it.

**Verification**

- `cargo test --workspace`: **123 passed, 0 failed** (rv-core 94,
  rv-linux-user 22, rv-cli 7) — up from 113. New: 10 D execution
  tests + D decode coverage in `decode.rs`. New coverage:
  arithmetic incl. -0, infinities, NaN, sNaN/qNaN; FMA.D
  single-rounding (a=1.6875, b=1+2^-49, c=-2^-52 → 0x3ffb00000000000c,
  where double-rounding gives ...000d; FMSUB/FNMSUB/FNMADD bit
  patterns also pinned, values checked against exact Fraction
  arithmetic); conversions D↔S (incl. 1e300 → +inf + OF|NX, RTZ
  truncation) and D↔int (incl. RNE ties, RTZ, overflow/NaN → max
  int + NV, int→D NX incl. 2^53+3 RNE→2^53+4 / RTZ→2^53+2 and
  u64::MAX RNE→2^64 / RTZ→2^64-2^11); comparisons + all ten
  FCLASS.D classes; sign-injection (incl. NaN-payload preservation),
  min/max NaN + signed-zero; fflags accumulation (DZ|OF|NX = 0x0d)
  and frm/DYN (RTZ via frm=1); FMV.X.D bit-exactness (incl. no
  sign-extension); FLD/FSD round-trip + misaligned traps;
  compressed FLD/FSD/FLDSP/FSDSP execution with 2-byte fall-through.
- `cargo test -p rv-cli`: **7 passed** — hello gate intact.
- `cargo clippy --workspace --all-targets`: **0 warnings, 0 errors**
  (one structural fix along the way: `execute_fma` takes its three
  source registers as `[usize; 3]` to stay under the argument-count
  lint).
- `cargo fmt --check`: clean.

**Deliberate differences from the proven core**

- **FMA.D opcode mapping fixed** (same bug class as 4a): the proven
  core negated the wrong operand for FMSUB/FNMSUB and read fmt off
  the opcode (0x4b/0x4f), so FNMSUB/FNMADD were always "double"
  and FMSUB was wrong. Here fmt comes from the decoder and the
  negation follows the opcode (0x47→c, 0x4b→a, 0x4f→both).
- **Conversions are rm-aware** (same fix as 4a): the proven core
  always truncated float-to-int and ignored rm on int-to-float.
- **FSGNJ.D is a bit op** (the proven core used float arithmetic,
  which mangles NaN payloads and -0 handling).
- **FMIN/FMAX.D use the spec's rules** (non-NaN operand wins,
  signed-zero rules) instead of Rust's `min`/`max`.
- **fflags are accumulated** (the proven core never set them), and
  **FMV.D.X is not implemented** (it does not exist).
- **NX is exact for D** via integer mantissas (see above); the
  proven core set no fflags at all.

## Round 4 — complete (F + D, 2026-12-04)

Round 4a (F) + Round 4b (D) together: full single- and
double-precision FP execution in `rv-core` — FLW/FLD, FSW/FSD,
FMA.S/D (single-rounding, corrected opcode mapping), all FP-OP
arithmetic / sign-injection / min-max / converts (S↔D, float↔int,
rm-aware RNE/RTZ) / compares / FCLASS / FMV, plus compressed
C.FLD/C.FSD/C.FLDSP/C.FSDSP, live fflags, and `misa` F+D bits set.
Test counts: **123 passed, 0 failed** (rv-core 94, rv-linux-user 22,
rv-cli 7), up from 102 at the end of Round 3 (113 after 4a, 123
after 4b). Clippy 0 warnings, fmt clean, hello gate intact.

**Known limits (whole of Round 4)**

- Rounding is RNE-only in effect: RDN/RUP/RMM are accepted and
  treated as RNE; only RTZ (directly or via frm/DYN) changes
  behaviour, and only on conversions. FMA/arithmetic ignore rm
  beyond acceptance.
- FADD/FSUB/FMA NX uses exact TwoSum/TwoProd pairs; FMUL/FDIV/
  FSQRT NX uses exact integer-mantissa comparison. The F-side
  FDIV/FSQRT NX caveat from 4a stands (correctly-rounded f64
  quotient/root, not exact) — the D side does not share it.
- FCVT.S.LU for u64 > 2^53 goes through f64, so NX can be missed
  on huge unsigned inputs (4a note, unchanged).
- FMA.D exactness (TwoProd + TwoSum) degrades for subnormal or
  overflowing intermediates, the same way the F side's does; no test
  pins such a case.
- **riscv-tests (RV64UF/RV64UD) NOT available offline** (same limit
  as Round 3): no `rv64u*` binaries, no cross-gcc, no QEMU.
  Coverage relies on the targeted tests above.

## Round 3 — M, A, C (2026-12-04)

**What landed** (all in `rv-core`, plus a trace-path update in
`rv-linux-user`)

- `rv-core/src/decode.rs`:
  - M: opcode 0x33/0x3b with `funct7` 0x01 now decode to `Op` /
    `OpW` (all eight funct3 values for 64-bit; 0/4/5/6/7 for W).
  - A: new `Instruction::Amo { funct3, funct5, aq, rl, rd, rs1,
    rs2 }` for opcode 0x2f; funct3 2 (W) / 3 (D) only, funct5 in
    {0,1,2,3,4,8,12,16,20,24,28}; aq/rl bits accepted.
  - C: new `expand_compressed(u16) -> Option<u32>`, ported from
    the proven core's `expand_compressed` with its fixed bugs
    carried over (c.addi4spn rd′ = bits[4:2], c.ldsp/c.lwsp
    immediate fields, CA-format selector bit 12, c.srli funct3 5,
    c.lui 6-bit sign extension, compressed control flow via the
    expanded instruction's next-pc). F/D compressed forms
    (c.fld/c.fsd/c.fldsp/c.fsdsp) expand to `None` until Round 4.
    Two stricter-than-proven-core reserved checks added:
    c.lwsp/c.ldsp with rd=x0 and c.jr with rs1=x0 are `None`
    (reserved per the C spec). C.SRLI/C.SRAI/C.SLLI with shamt=0
    are HINTs, not reserved — they expand to a no-op shift, as
    the proven core did (verified against the ratified C spec).
- `rv-core/src/cpu.rs`:
  - Fetch is in 16-bit halves (`fetch_u16`, new `MemoryBus`
    hook alongside `fetch_u32`): IALIGN=16, any 2-byte-aligned
    pc is a valid fetch address, 32-bit instructions may start
    on a 2-byte boundary, odd pcs still fault as
    `InstructionAddressMisaligned`. Compressed instructions
    expand and execute with a 2-byte fall-through (link values
    and branch targets are pc+2-relative); a reserved expansion
    traps as `IllegalInstruction` with the halfword as `tval`.
  - M execution in `Op`/`OpW`: MUL, MULH, MULHSU, MULHU, DIV,
    DIVU, REM, REMU + W variants, via 128-bit products and the
    spec edge cases: /0 → quotient all 1s (-1 / 0), remainder =
    dividend; INT64_MIN / -1 → INT64_MIN, remainder 0 (and the
    i32 equivalents for the W forms).
  - A execution in new `execute_amo`, through the `MemoryBus`
    (permission/alignment faults surface as traps; misaligned
    AMO/LR/SC fault as Store/AMO address misaligned, cause 6):
    all 10 AMO ops × W/D, LR sets `Cpu::reservation`, SC
    succeeds only while the reservation still names that
    address (0 on success, 1 on failure) and always clears it.
    Any store to the reserved address (plain store, AMO store)
    clears it, as does any exception (cleared in `step()` on
    every non-`Ran` outcome).
  - `misa` now reports A (bit 0), C (bit 2), M (bit 12) alongside
    I/S/U; F/D bits wait for Round 4.
- `rv-core/src/mmu.rs`: `MemoryBus::fetch_u16` added (default =
  plain read; Round 6 overrides it with `fetch_u32`).
- `rv-core/src/lib.rs`: `expand_compressed` re-exported.
- `rv-linux-user/src/emu.rs`: `--trace` now fetches in halves
  and prints the expanded form for compressed instructions
  (a 2-byte-aligned pc used to print `<unmapped>`).
- Tests updated for the new semantics: Round 1's
  `illegal_instruction_traps` (mul) and `misaligned_pc_traps`
  (pc 0x1002) and Round 2's `trap_stops_the_run` (MUL ELF) now
  use still-illegal examples (FLW / odd pc).

**Verification**

- `cargo test --workspace`: **102 passed, 0 failed** (rv-core
  73, rv-linux-user 22, rv-cli 7) — up from 77. New: M (3
  tests: mul/mulh/mulhsu/mulhu incl. the distinguishing
  INT64_MIN × -1 case, div/rem edge cases, W variants),
  A (7: all 10 AMO ops in D, W forms with sign-extension,
  aq/rl accepted, LR/SC success/failure/wrong-address/
  intervening-store, W variants, misaligned traps, unmapped
  LR trap), C (decode 2: expansion spot checks incl. the
  proven-core bug cases 0x0080/0x66a2/0x800d/0x8c05 and
  reserved encodings; execute 11: pc+2 advancement,
  addi4spn writing x8 not x9, load/store round-trips incl.
  c.ldsp/c.lwsp immediates, immediate/shift/CA arithmetic,
  addi16sp + lui sign extension, mv/add, c.j/beqz/bnez,
  c.jr/c.jalr with pc+2 link, c.ebreak, illegal halfword
  tval, mixed 16/32-bit fetch at a 2-byte boundary, misa
  bits).
- `cargo test -p rv-cli`: **7 passed** — hello gate intact.
- `cargo clippy --workspace --all-targets`: **0 warnings,
  0 errors** (two ported `as u32` casts removed).
- `cargo fmt --check`: clean.
- **riscv-tests (RV64UM/RV64UA/RV64UC): NOT available
  offline.** No `rv64u*` binaries, no riscv-tests tree, and
  nothing in the cargo registry in the sandbox; there is also
  no riscv64 cross-gcc or QEMU to build or run them with.
  Coverage relies on the targeted tests above. A real
  cross-compiled static binary remains untested (same limit
  as Round 2).

**Deliberate differences from the proven core**

- **MULH/MULHSU are architecturally correct here.** The proven
  core computed both as `(a as i128).wrapping_mul(b as i128)`
  — `u64 as i128` zero-extends, so both were MULHU semantics.
  Here MULH is signed×signed, MULHSU is signed rs1 × unsigned
  rs2, MULHU is unsigned×unsigned (128-bit products, high 64).
  The `mul_and_mulh_variants` test pins the difference:
  INT64_MIN × -1 gives MULH high 0, MULHSU high
  0x8000_0000_0000_0000, MULHU high 0x7fff_ffff_ffff_ffff.
- aq/rl bits are accepted and ignored (ordering is a no-op on
  this single-hart in-order emulator).
- LR/SC reservation granularity is exact-address: only a store
  to the exact reserved address clears it (not an overlapping
  store of a different size).
- The two extra reserved-encoding checks above (c.lwsp/c.ldsp
  rd=x0, c.jr rs1=x0) go beyond the proven core, which expanded
  them.

**Known limits / deferred to later rounds**

- F/D (Round 4): FLW/FSW and c.fld/c.fsd/c.fldsp/c.fsdsp still
  decode to `Illegal` / expand to `None`.
- No fence-acquire/release semantics beyond accepting aq/rl;
  no multi-hart (single hart only, so no real contention).
- `FlatMemory` still faults on misaligned multi-byte accesses
  (Round 1 difference, unchanged).
- Compressed fetch reads two halves through the bus; a 32-bit
  instruction straddling a page boundary faults on the second
  half as `InstructionAccessFault`.

## Round 5 — Differential harness & hardening (2026-12-04)

**What landed**

- `rv-cli` differential mode (`rv-cli/src/main.rs`): `--expect-stdout
  <file> --expect-stderr <file> --expect-exit <code>` runs the guest,
  captures its output, and compares. Match exits 0 silently; mismatch
  prints a diff (first differing byte, line number, expected vs actual
  line text) to stderr and exits 3. A guest that traps, hits EBREAK,
  or exhausts its step budget never satisfies an expectation. Missing
  expectation files and out-of-range exit codes are usage errors
  (exit 2). Documented in `rv-cli` usage, the workspace README (which
  also drops the stale "differential harness vs QEMU" wording), and
  `rv-cli/tests/differential.rs` (7 tests).
- Test-program corpus (`rv-linux-user/src/testelf.rs` encoders +
  `GuestProgram` builder, `rv-linux-user/tests/corpus.rs`, 12 tests):
  hand-assembled guest programs per extension/edge case, each with
  recorded expected stdout/exit or trap kind, driven in-process:
  - M: div-by-zero, INT64_MIN/-1, MULH vs MULHSU vs MULHU.
  - A: AMO ops (incl. W-form), LR/SC success + failure (wrong
    address, overlapping store).
  - C: compressed branches/jumps, c.addi4spn, sp-relative loads.
  - F/D: FMA single-rounding cases, conversions with overflow,
    FCLASS (all ten classes), NaN-boxing round-trip.
  - CSR: illegal CSR from U-mode, read-only CSR write fault,
    satp WARL (Sv57 rejected, Sv39 accepted, fcsr readback).
  - Decoder: illegal encodings trap, reserved compressed encoding,
    JALR clearing bit 0, x0 hardwired under every write path
    (lui/addi/add/lw/AMO/csrrw/jal/jalr).
- Fuzz/invariant runs (`rv-linux-user/tests/fuzz.rs`, 1 test, 64
  seeds): deterministic xorshift64 generator emitting random valid
  RV64 sequences (R/OP-IMM/loads/stores/branches/JAL/JALR/AMO/FP/
  compressed via `expand_compressed`), run bounded (8192 steps),
  asserting after each run: no panic, x0 == 0, pc 2-byte aligned,
  fcsr fflags only gains bits (prologue sets all of them; no CSR
  instructions are generated), data page still readable. 64 seeds:
  57 trapped, 7 max-steps. A one-off 2000-seed sweep also passed
  (1893 trapped, 107 max-steps) with no invariant violations.
- Syscall hardening (`rv-linux-user/src/syscall.rs`,
  `syscall_edge_cases_round5`): write/read count 0 (valid fd -> 0,
  bad/wrong-direction fd -> -EBADF), brk below heap start refused,
  mmap/munmap length 0 -> -EINVAL, munmap of unmapped range -> 0,
  munmap out-of-range/unaligned -> -EINVAL, openat nonexistent ->
  -ENOENT, read from a directory fd -> -EISDIR, open(O_RDWR) on a
  directory -> -EISDIR at open time, clock_gettime bad clockid ->
  -EINVAL and bad pointer -> -EFAULT, unknown syscall -> -ENOSYS.

**Bugs found and fixed (CPU/bridge — real)**

- **FCLASS decoder rejected genuine FCLASS.** The FP-OP arm
  required `funct3 == 0 && rs2 <= 1` for funct7 0x70/0x71, but real
  FCLASS.S/D has funct3=1, rs2=1 (FMV.X has funct3=0, rs2=0). The
  decoder accepted the reserved funct3=0/rs2=1 form and rejected
  real FCLASS. Fixed in `rv-core/src/decode.rs` (validation now
  `(funct3 == 0 && rs2 == 0) || (funct3 == 1 && rs2 == 1)`); the
  Round 4 FCLASS tests had encoded the reserved form and were
  corrected to funct3=1. Found by the corpus F/D programs.
- **CSRRS/CSRRC to a read-only CSR did not fault.** `execute_csr`
  only faulted CSRRW to counter CSRs; CSRRS/CSRRC with a nonzero
  source, and CSRRW to other read-only CSRs (e.g. mhartid), slipped
  through. Fixed with the general rule: fault IllegalInstruction
  when the instruction writes and CSR address bits [11:10] == 0b11.
  New test `csr_read_only_write_faults_for_all_write_forms`.
- **read/write with count 0 returned 0 for any fd.** Linux returns
  -EBADF for a bad or wrong-direction fd even with count 0. Both
  syscalls now validate the fd before the count-0 shortcut.
- **`load_elf` wiped stdout/stderr capture.** It replaces the
  syscall state, so capture enabled before loading (what the CLI
  does in differential mode) was silently discarded and every
  comparison saw 0 bytes. `load_elf` now preserves the capture
  setting across the state reset (`SyscallState::capturing()`).

**Bugs found in the test harness itself (not the CPU)**

- `li64` sign-extended the low 32 bits, borrowing from the high
  part (u64::MAX assembled as 0xfffffffeffffffff). Fixed by
  zero-extending the low part before the final add.
- C program used `addi(sp, sp, 0x800)`, which does not fit a
  12-bit immediate and decoded as -2048. Fixed to lui + addi -2048.
- F/D programs used funct7 0xe0/0xf0/0xe1 for FMV ops; those exceed
  7 bits and truncated to different instructions. Correct: FMV.X.W
  0x70, FMV.W.X 0x78, FMV.X.D 0x71.
- A program: W-form AMO used the wrong cell address; and AMO.W
  writes only 32 bits, so the 64-bit cell reads
  0x0000_0000_ffff_ffff, not u64::MAX.
- Corpus F/D expectations used the raw 32-bit FMV.X.W result;
  FMV.X.W sign-extends, so fnmsub/fnmadd expect
  0xffff_ffff_c03a_8fe4 / 0xffff_ffff_c03a_8fe3.
- The write-to-a-directory-fd expectation was -EISDIR; Linux
  returns -EBADF because the fd is O_RDONLY (access mode is
  checked before file type). Test corrected, plus the O_RDWR
  open-time -EISDIR case.
- Misaligned-fetch guest program replaced: JALR clears bit 0 of
  its target, so guest code with C enabled cannot produce an odd
  pc; replaced with a JALR-clears-bit-0 program. Odd-pc fetch is
  already covered by the rv-core `misaligned_pc_traps` unit test
  (direct pc set).

**Test counts**

- Total **145** (was 123 at the start of the round): rv-core 95,
  rv-linux-user lib 23, corpus 12, fuzz 1, rv-cli hello 7,
  rv-cli differential 7. All green.
- `cargo clippy --workspace --all-targets`: zero errors, zero
  warnings (three Round 5 warnings cleaned: empty line after a
  doc comment in csr.rs, `* -1` in testelf.rs, unused import in
  differential.rs).
- `cargo fmt --check`: clean.

**Known limits / deferred**

- **No differential oracle.** No QEMU, no cross-gcc, no
  riscv-tests offline (same as Rounds 3–4). The harness compares
  against recorded expectations and invariants only; nothing in
  this round claims a QEMU comparison.
- **Sv39 deferred to Round 6** (page-table walk not yet
  implemented): misaligned superpages, permission bits, A/D
  updates all wait for the walk.
- RNE-only rounding unchanged; FlatMemory still faults on
  misaligned multi-byte accesses; no real cross-compiled binary
  run yet (same limits as Rounds 2–4).
- JALR clears bit 0, so an odd pc is unreachable from guest code
  with C enabled; a genuinely misaligned fetch is reachable only
  via trap return (Round 6) or a direct pc set.
- Fuzz invariants are the ones the task listed (x0, pc alignment,
  fflags monotonicity, bus integrity, bounded steps); it does not
  check outputs, and CSR instructions are excluded from the
  generated body so the fflags invariant stays meaningful.

## Round 6a — Trap machinery + Sv39 (2026-12-04)

**What landed** (all in `rv-core`, plus a minimal bridge adaptation
in `rv-linux-user`)

- `rv-core/src/decode.rs`: `Instruction::Mret` / `Sret` / `Wfi` /
  `SfenceVma { rs1, rs2 }` (SYSTEM funct3-0 encodings 0x302 /
  0x102 / 0x105; SFENCE.VMA matched on funct7 0x09, not the whole
  immediate — the proven core's fix #11: 0x7b2 is DRET, not
  SFENCE.VMA, and DRET stays `Illegal` here, no debugger).
- `rv-core/src/cpu.rs` — traps are now *taken*, not reported:
  `step()` takes every synchronous exception via `take_trap`
  (`*epc` = faulting pc, `*cause`, `*tval`, MPP/SPP saved,
  MPIE/SPIE saved + MIE/SIE cleared, privilege to M — or S if
  delegated — pc to `*tvec` direct for exceptions). ECALL
  (cause 8/9/11 by mode, `*tval` 0) and EBREAK (cause 3, `*tval`
  the faulting pc) are taken traps too, and still return their
  `StepOutcome::Ecall` / `Ebreak` so the bridge keeps its hook.
  `take_interrupt` (cause bit 63 set, `*epc` = next instruction,
  `*tval` 0, vectored `*tvec` = base + 4*cause when mode is 1).
  `check_interrupts` at instruction boundaries in spec priority
  (MEI > MSI > MTI > SEI > SSI > STI), `Cpu::set_interrupt_pending`
  (mask, bool) as the CLINT/PLIC hook for 6b, `wfi` flag +
  `StepOutcome::Waiting` / `RunOutcome::Waiting` (sleeps until an
  enabled pending interrupt; wakes even when the interrupt cannot
  be taken yet, then resumes). MRET/SRET restore privilege + pc +
  interrupt-enable bits (`Cpu::mret` / `sret` are public so the
  bridge can reuse them); `return_from_ecall` advances MEPC past
  the 4-byte ECALL then MRETs. `run()` stops on the first trap /
  interrupt / WFI sleep (full-system loops should call `step()`
  directly). New outcomes: `StepOutcome::Interrupt(u64)`,
  `StepOutcome::Waiting`, `RunOutcome::Interrupted(u64)`,
  `RunOutcome::Waiting`.
- `rv-core/src/csr.rs`: `CsrFile::apply_handoff_delegation()`
  sets medeleg=0xb109 / mideleg=0x222 (the OpenSBI-style values
  from the proven core, README fix #15). Applied by the
  machine-mode firmware handoff (6b's boot code) — NOT at reset:
  a reset CPU leaves both at 0 (all traps to M), which is what
  the user-mode emulator relies on (it has no S-mode handler).
- `rv-core/src/mmu.rs`: `Sv39Memory<B>` — a translating bus over
  any physical bus. 3-level walk (VPN[2]/[1]/[0]), Bare (mode 0)
  passthrough, pointer-PTE check `!v || (!r && w)` (proven-core
  fix #17: R=W=X=0, V=1 descends), 1 GiB / 2 MiB superpages with
  misaligned-superpage faults (low 18 / 9 PPN bits must be 0),
  permission rules (U-mode only U pages; S-mode no U pages
  without SUM — loads/stores only, S fetch from a U page always
  faults; X for fetch, W for store, MXR loads from X pages),
  A/D bits written back through the bus (never faults on a
  missing A), non-canonical VAs fault, PTE-read / physical faults
  become access faults with `tval` = the VA. The CPU pushes
  satp/privilege/SUM/MXR into the bus via the new
  `MemoryBus::set_vm_state` hook (default no-op) at the top of
  every step. `FlatMemory` itself is unchanged for user mode,
  except its fetch hooks now report instruction-fetch trap kinds
  (so an Sv39 fetch page fault survives instead of being
  re-labelled an access fault).
- `rv-linux-user/src/emu.rs`: after a taken ECALL-U the bridge
  calls `cpu.return_from_ecall()` (MEPC += 4, MRET back to U);
  the non-U ECALL arm now reports MEPC (pc is the handler now);
  `Interrupt` / `Waiting` are stepped through (unreachable in
  user mode — no device raises interrupts there).

**Deliberate differences from the proven core**

- **`*epc` is the faulting instruction's address for ECALL/EBREAK
  too** (the handler advances it before returning) — the spec
  rule, and what the proven core's `take_trap(t, pc)` does. The
  task brief said "pc+4 for ECALL/EBREAK per spec"; that would be
  the *resume* address, not the `*epc` value — flagging here so
  the coordinator can confirm. The bridge path
  (`return_from_ecall`) is what advances past the ECALL.
- **Interrupt take rule fixed.** The proven core required
  MIE/SIE in S/U mode too; the spec takes an interrupt whenever
  its target privilege is *above* the current one, and only gates
  on xIE when target == current. So: S-mode takes a non-delegated
  interrupt regardless of MIE, U-mode takes any enabled pending
  interrupt regardless of SIE/MIE.
- **SSIP via `sip` feeds interrupts.** The proven core's
  effective-MIP read raw MIP only, so an SSIP set through `sip`
  never fired. Here `effective_mip()` ORs in sip.SSIP.
- **Superpage misalignment faults + U/SUM/MXR checks added** —
  the proven core computed superpage addresses without checking
  the low PPN bits and checked none of the U/SUM/MXR rules.
- MPRV and mstatus.TSR/TW are not implemented (both read 0, so
  SRET is always legal in S-mode and WFI is legal in U-mode);
  MRET does not clear MPRV. DRET stays illegal (no debugger).

**Tests adapted (traps-are-reported → traps-are-taken)**

- `ecall_reports_privilege`, `ebreak_reports_event`,
  `illegal_instruction_traps`,
  `compressed_illegal_traps_with_halfword_tval`: the `pc ==
  faulting pc` assertions became `*epc` / `*cause` / `*tval` /
  `pc == handler` assertions.
- `compressed_ebreak_advances_by_two` renamed to
  `compressed_ebreak_taken_as_trap` (a c.ebreak no longer
  advances pc by two — it traps to the handler).

**Verification**

- `cargo test --workspace`: **172 passed, 0 failed** (rv-core
  121, rv-linux-user lib 23, corpus 12, fuzz 1, rv-cli hello 7,
  rv-cli differential 7) — up from 145. New: 1 decode test
  (MRET/SRET/WFI/SFENCE.VMA/DRET-illegal), 1 csr test
  (handoff values), 9 mmu tests (Bare passthrough, 3-level walk,
  2 MiB + 1 GiB superpages, misaligned-superpage faults,
  permission faults U/S/SUM/MXR/fetch, A/D write-back, invalid
  PTE forms, non-canonical VAs, VA tvals), 15 cpu tests (trap
  entry M/S, vectored tvec, MRET/SRET restore + privilege
  faults, delegation to S incl. ECALL-U and mideleg, interrupt
  priority 11>3>7>9>1>5, masking + take rules per privilege,
  SSIP-via-sip, WFI sleep + wake + wake-without-take, SFENCE.VMA
  no-op + U-mode fault, ECALL trap + bridge return, Sv39 fetch /
  load through translation, Sv39 page-fault trap entry,
  Sv39 fetch from a non-X page, Sv57 WARL through the CPU).
- `cargo test -p rv-cli`: **7 passed** — hello gate intact
  (byte-identical `hello from rv64-emu\n`, exit 0; the ECALL
  trap + `return_from_ecall` round-trip still takes 9 steps).
- `cargo clippy --workspace --all-targets`: **0 warnings,
  0 errors**.
- `cargo fmt --check`: clean.

**Known limits / deferred to 6b**

- Devices + boot are 6b: no CLINT/PLIC/UART yet, so
  `set_interrupt_pending` has no caller and `TIME` still reads
  the cycle count; no SBI handling (an S-mode ECALL with no
  firmware traps to M with mtvec=0, same as the proven core's
  pre-SBI behaviour).
- No TLB is cached, so SFENCE.VMA is a pure no-op (ASID/address
  operands accepted, ignored).
- `FlatMemory` still faults on misaligned multi-byte accesses;
  no real cross-compiled binary run yet (same limits as
  Rounds 2–5).

## Round 6b — Devices, system bus, SBI, boot (2026-12-04)

**What landed** (all in `rv-devices`, plus the `--system` / `--kernel`
modes in `rv-cli`; `rv-core` needed no changes — every hook 6a left
already existed)

- `rv-devices/src/uart.rs` — NS16550A UART, ported from the proven
  core's `memory.rs`: THR/RBR, IER, LCR (DLAB), MCR, LSR (THRE/TEMT
  always set, DR when input waits), SCR, divisor latch. Output to a
  `Vec` + an optional host-stdout sink (`echo_stdout`, enabled by
  the system runner so guest output reaches the terminal live).
- `rv-devices/src/clint.rs` — CLINT, ported: MSIP, MTIMECMP, MTIME
  at 10 MHz (1 tick per 10 cycles, accumulated).
- `rv-devices/src/plic.rs` — PLIC, ported: priorities, pending,
  enables, threshold, claim/complete for the M (0) and S (1)
  contexts. UART IRQ 10 wired; virtio IRQs unwired (guests poll).
- `rv-devices/src/fb.rs` — simple framebuffer, ported: 1024x768
  XRGB8888 default, regs at 0x4000_0000, pixels at 0x4001_0000.
- `rv-devices/src/virtio.rs` — virtio-MMIO transport + devices,
  ported from the proven core's `devices.rs`: split virtqueue
  helpers, legacy virtio-mmio v2 (magic/version/device id, feature
  and queue registers, notify), blk (read/write/flush, 512-byte
  sectors, in-memory image), gpu 2D (GET_DISPLAY_INFO,
  CREATE_2D, UNREF, SET_SCANOUT, FLUSH, TRANSFER_TO_HOST_2D,
  ATTACH/DETACH_BACKING; 3D returns ERR_UNSPEC), input (device 18,
  EV_KEY/EV_REL/EV_ABS/EV_SYN, BTN_TOUCH 330).
- `rv-devices/src/bus.rs` — `SystemBus`, the physical bus
  implementing `MemoryBus`: RAM at 0x8000_0000 (default 128 MiB,
  plain `Vec`, byte-wise multi-byte access like the proven core —
  the Sv39 layer above enforces alignment/permissions), UART /
  CLINT / PLIC / framebuffer / virtio routing, 32-bit MMIO register
  fast paths (PLIC claim, virtio notify → queue processing),
  64-bit CLINT fast path. Unmapped addresses fault with an access
  fault (load/store/fetch kind by access) — never read as 0.
- `rv-devices/src/dtb.rs` — the proven core's DTB builder, verbatim
  (FDT v17: root, chosen, memory, cpus, soc with uart/virtio/
  clint/plic).
- `rv-devices/src/sbi.rs` — SBI handler, ported from the proven
  core's `Cpu::handle_sbi`: legacy putchar/getchar, DBCN
  write/read/write-byte, TIME set_timer, BASE (spec 2.0, impl id,
  probe), HSM hart_get_status, IPI/RFNC no-op returning 0. Unknown
  EIDs/fids return -2, never trap. DBCN memory access goes through
  the CPU's bus (translates under Sv39). One real difference from
  the proven core: the caller mode is read from MPP, not the
  current privilege — the ECALL was already taken as a trap by the
  time the runner calls the handler, so the CPU is in M-mode.
  TIME set_timer also clears STIP (OpenSBI parity: the handled
  timer interrupt must not retake).
- `rv-devices/src/system.rs` — `SystemEmulator`: bare-metal ELF
  loader (PT_LOAD to physical addresses, BSS zeroed, M-mode entry,
  SP = top of RAM, no delegation) and `load_linux_kernel` (ELF
  vmlinux or flat Image magic `RSC\x05` at 0x38 loaded at
  0x80200000; initrd just below the DTB; DTB 1 MiB below top of
  RAM; a0 = hartid 0, a1 = DTB address; delegation applied via
  `apply_handoff_delegation`; S-mode entry). The run loop pumps
  the CLINT (1 cycle/step) + PLIC bits into `set_interrupt_pending`
  each step (MTIP/MSIP/MEIP from the machine sources, SEIP straight
  from the PLIC S context — a kernel enables S-context sources and
  there is no M firmware to set M-context enables; STIP is
  level-driven from the timer), delivers pending virtio-input
  events, intercepts ECALL-S/U as SBI calls (then
  `return_from_ecall`), halts on the EBREAK convention (a0 =
  0xdead, exit code in a1), advances time 10,000 cycles per WFI
  wait, and fails loudly (instead of spinning) when a trap or
  interrupt lands on address 0 (no handler installed). Machine
  timer/external/software interrupts taken with no M handler are
  forwarded to the S-level pending bit + MRET (minimal M-mode
  firmware for a kernel); MTIP is suppressed after a forward until
  the guest programs a new mtimecmp, or the M-trap would retake
  forever and STI would never run.
- `rv-cli`: `--system <elf>` (bare-metal boot) and
  `--kernel <image> [--initrd FILE] [--bootargs ARGS]` (Linux
  boot, default bootargs `console=ttyS0`). Mutually exclusive;
  differential mode (`--expect-*`) stays user-mode only (usage
  error). `--max-instructions` / `--trace` / `--dump-regs` apply.
  Exit codes: guest halt code, 124 on budget exhaustion, 1 on
  guest failure / load error, 2 on usage errors.

**Bugs found while porting (in the new test harness, not the CPU)**

- The SBI handler first read the caller mode from the current
  privilege — but the trap already moved the CPU to M, so every
  SBI call looked like an M-mode ECALL and the hello boot failed
  with "SBI call not handled". Fixed by reading MPP (see above);
  pinned by the hello boot test.
- Two test-harness bugs, both in `virtio.rs` tests: the blk status
  byte was laid out inside the 512-byte data buffer (one zeroed
  byte failed the whole read), and `gpu_cmd` reused avail index 0
  for every command (the device saw nothing new after the first).
  Fixed with non-overlapping buffers and a fresh avail index per
  submit.

**Verification**

- `cargo test --workspace`: **224 passed, 0 failed** (rv-core 122
  unchanged, rv-linux-user lib 23, corpus 12, fuzz 1, rv-cli hello
  7, rv-cli differential 7, rv-cli system 5 new, rv-devices 47
  new) — up from 172. New coverage: UART registers + IRQ
  drop-on-drain, CLINT mtime/mtimecmp + byte access, PLIC
  claim/threshold/contexts, framebuffer pixels + resize, virtio
  transport registers, blk read/write/past-end, gpu 2D
  create/scanout/transfer + display-info + 3D rejection, input
  event delivery, system-bus routing incl. unmapped MMIO faults,
  SBI putchar/DBCN/TIME/BASE/HSM/IPI/RFNC/unknown-EID, DTB header,
  kernel flat-Image layout (entry, DTB magic, initrd placement,
  handoff registers), MTI forward + suppression + re-arm, trap-to-
  zero and EBREAK failure paths.
- **Hello-boot gate (direct runs of the built binary):**
  `rv64-emu --system sample/hello/hello.elf` prints exactly
  `hello from rv64emu\r\nsbi: hello\r\ndbcn: hello\r\n` to stdout,
  exit 0 — verified byte-identical (`od -c`) and by the
  `system_boots_hello_elf_and_prints_three_lines` CLI test.
- `cargo test -p rv-cli`: **19 passed** — hello gate intact.
- `cargo clippy --workspace --all-targets`: **0 warnings,
  0 errors**.
- `cargo fmt --check`: clean.

**Known limits / deferred**

- **Debian kernel boot (stretch goal): NOT attempted — no kernel
  image exists in the sandbox.** Searched the whole workspace: no
  vmlinuz, flat Image, or initrd anywhere (the proven core's
  README says its test image is the Debian trixie riscv64 netboot
  kernel, downloaded from deb.debian.org, and is not checked in).
  The kernel path itself is exercised by tests with a synthetic
  flat Image (magic detection, 0x80200000 load, DTB + initrd
  placement, S-mode handoff), and the proven core's own README
  records that the real kernel stalls before any UART output even
  in its harness — so a download would most likely reproduce a
  known stall, not a boot. A real kernel boot remains unproven on
  this emulator.
- The timer-interrupt forward is minimal M firmware: it forwards
  MTI/MEI/MSI to the S-level bits. A guest that enables M-context
  PLIC sources with no mtvec installed will spin on the forward
  (it fails only on unforwardable causes); a real M-mode guest is
  expected to install its own mtvec.
- The pump drives STIP level-wise from the timer (not only via the
  forward), so a kernel that never calls SBI set_timer after
  handling STI would retake STI — Linux always re-arms via
  set_timer, which clears it.
- `FlatMemory` still faults on misaligned multi-byte accesses;
  the system bus does not (byte-wise, like the proven core).
- No multi-hart: HSM hart_get_status returns started only for
  hart 0; IPI/RFNC are no-ops.

## Round 6 — complete (6a traps + Sv39, 6b devices + SBI + boot, 2026-12-04)

Round 6a (trap machinery, taken traps, delegation, interrupt
priority, WFI, Sv39 translation) + Round 6b (above) together: the
full-system half of `rv64-emu` — a CPU that takes traps and
interrupts, an Sv39 MMU, real devices on a QEMU-`virt`-like bus,
an SBI handler, a DTB builder, and a system runner that boots a
bare-metal ELF to a halt and can load a Linux kernel with the
OpenSBI-style handoff. Test counts: **224 passed, 0 failed**
(rv-core 122, rv-linux-user lib 23, corpus 12, fuzz 1, rv-cli 19,
rv-devices 47), up from 145 at the start of Round 6 (172 after
6a, 224 after 6b). Clippy 0 warnings, fmt clean, hello gate intact
in both user mode (`hello from rv64-emu`, exit 0) and system mode
(three UART lines, exit 0).

**Known limits (whole of Round 6)**

- Debian kernel boot unproven (see 6b stretch note above): no
  kernel image in the sandbox; the kernel path is tested only with
  a synthetic flat Image.
- No TLB is cached, so SFENCE.VMA is a pure no-op.
- `FlatMemory` still faults on misaligned multi-byte accesses; no
  real cross-compiled Linux binary run yet (same limits as
  Rounds 2–5).
- Virtio IRQs are unwired (guests poll); virtio-gpu is 2D only.

## Round 7 — RustOS RISC-V kernel boots to the shell prompt (2026-12-07)

First real guest OS on the system runner: the RustOS RISC-V
kernel (`rustos-kernel`, local head `aa4180c`, fix rounds 1–8,
NOT pushed) boots under `rv64-emu --kernel` and reaches the
`rustos> ` prompt with userspace alive — init (pid 3) spawns sh
(4), hello (5), compositor (6), terminal (7); `hello from
userspace (pid 5)` prints and the Batch 12 IPC exchange runs
(`hello: sent 16 bytes to pid 4`). Full UART log from the
200M-step run is the proof (`/tmp/rustos-emu-boot7.log`).

Three emulator bugs found and fixed on the way (all in the
sandbox copies; NOT pushed to GitHub):

- **Bug 1 — C.ADDI4SPN immediate bits swapped** (`rv-core/src/decode.rs`):
  `nzuimm[2]`/`nzuimm[3]` were transposed in `expand_compressed`,
  so `c.addi4spn` with halfword `0x1028` decoded as `addi sp, 36`
  instead of `addi sp, 40` and the first `riscv_println!` faulted
  in `SpinMutexGuard::deref_mut`. Regression assertion added.
- **Bug 2 — SSTATUS_MASK wrong** (`rv-core/src/csr.rs`):
  the mask `0x8000_0000_0000_603f` dropped SPP/SUM/MXR/XS/UXL and
  exposed MIE, so the kernel's `SUM` set never stuck (the userspace
  loader's copy into U-pages faulted) and `SPP` never read back
  (every S-mode fault took the U-mode path with sp=0 and looped in
  the trap prologue). Corrected to `0x8000_0003_000D_E122`;
  regression assertions added.
- **Bug 3 — delegated ECALL-U swallowed as SBI** (`rv-devices/src/system.rs`,
  the boot blocker): the system runner treated every `ECALL` as an
  SBI call. A user syscall (init's first `getpid`, a7=39) was
  answered NOT_SUPPORTED by `handle_sbi`, and `return_from_ecall`
  then jumped to the stale MEPC+4 (`0x8021a8d4`, the kernel's last
  SBI return address) in U-mode, faulting the next fetch. Fix: only
  an ECALL that actually trapped to M-mode is SBI; a delegated
  ECALL is already at the S-mode handler and the runner just keeps
  running (privilege after the step is the discriminator, so a
  guest that does not delegate ECALL-U still gets firmware SBI).
  `sbi.rs` docs corrected (a delegated ECALL-U never reaches M).
  Regression test added: `delegated_ecall_u_reaches_the_s_mode_handler`
  (hand-assembled S-mode guest + U-mode ECALL; asserts the handler
  prints `S` and the guest halts 0).

**Layout trap (re-learned):** the sandbox has two copies of each
sibling crate; the workspace builds from the siblings
(`~/workspace/rv-core/`, `~/workspace/rv-devices/`), NOT the nested
`~/workspace/rv64-emu/rv-core/` / `rv-devices/`. All three fixes
were applied to BOTH copies and verified identical except the
pre-existing hello-ELF test-path difference in `system.rs`.

**Verification:** rv-core 122 (debug; 120 in release — see below),
rv-devices 48, rv-linux-user lib 23, corpus 12, fuzz 1, rv-cli 19
(+ differential/hello/system suites green). Clippy clean,
fmt clean. Temporary diagnostic test (`rv-cli/tests/rustos_diag.rs`)
deleted after use. The two rv-core fixes are local-only, as are
this round's rv-devices fix and regression test — none pushed.

**Pre-existing, NOT fixed here:** rv-core release-mode failures
`cpu::tests::f_arith_specials_and_fflags` /
`d_arith_specials_and_fflags` — the host `sqrt(-1.0)` yields the
x86 indefinite QNaN `0xffc00000` while the tests expect the RISC-V
canonical NaN `0x7fc00000`. They PASS in debug mode, fail only in
release (host codegen), and are untouched by this round (float ops
are not on the RustOS boot path). Real fix is NaN
canonicalization in the F/D arithmetic — a separate round.

**Known limits (RustOS under rv64-emu)**
- No disk/GPU/net/input: the emulator's virtio reports version 2,
  RustOS's probe expects legacy version 1, so all four slots report
  `NoVersion1` (QEMU reports v1 and finds them). Non-fatal for the
  prompt; the compositor exits code 1 (no display) and init
  restarts it. A virtio-legacy mode (or a RustOS v2 probe) is a
  follow-up, not needed to boot.
- No interactive shell input from the CLI: the prompt is up, but
  `rv-cli` never forwards stdin to the UART (`push_input` exists,
  nothing calls it). Typing `help` at `rustos> ` is untested.
- No real Linux kernel boot yet (same standing limit as Round 6).

## Round 8 — Virtio legacy (v1) + interactive shell input (2026-12-07)

The project's "version 2": the two Round 7 follow-ups, in order — (1) a
legacy virtio mode so RustOS sees its devices, (2) interactive
shell input from the CLI. Both verified with real RustOS boots
(kernel `aa4180c`, fix rounds 1–8, local-only, NOT pushed).

**Item 1 — Virtio legacy (v1)** (`rv-devices`)

- `src/virtio.rs` — dual-mode transport: `VirtioMmio::new()` is
  now legacy (version 1, matching the reference QEMU), `new_modern()` is
  version 2 offering `VIRTIO_F_VERSION_1` (bit 32); blk offers
  FLUSH (bit 9) in both modes. The register map is now the
  correct QEMU one (the old modern map was wrong vs the spec:
  QueueReady 0x044, InterruptStatus 0x060, Status 0x070,
  QueueDesc 0x080/0x084, QueueDriver 0x090/0x094, QueueDevice
  0x0a0/0x0a4, ConfigGeneration 0x0fc, Config 0x100+;
  GuestPageSize 0x028, QueueSel 0x030, QueueNumMax 0x034,
  QueueNum 0x038, QueueAlign 0x03c, QueuePFN 0x040, QueueNotify
  0x050). QueueNumMax always returns 256; QueueNum is readable;
  GuestPageSize is stored (shift 0 until written, reset to 0 on
  device reset); QueuePFN derives desc/avail/used via
  `legacy_used_offset()` and activates the queue; QueueReady is
  ignored in legacy mode. `VirtQueue` gained `align` (4096).
  Input config rewritten to the real protocol (select/subsel/
  size/payload): name "rv64emu keyboard", ID_DEVIDS
  (BUS_VIRTUAL 0x06, vendor 0x1AF4, product 1, version 1),
  EV_SYN bitmap [0x01], EV_KEY 96-byte all-bits bitmap, EV_REL/
  EV_ABS empty — keyboard-only by design (a combined
  keyboard+touch device classifies Mouse in RustOS and its keys
  never reach the shell).
- `src/bus.rs` — QueueNotify trigger fixed from offset 0x040
  (which is QueuePFN) to 0x050; bus-level test proves a 0x050
  notify drains a legacy-programmed blk queue end-to-end.
- `rv-cli/src/main.rs` — new `--disk FILE` option (read the file
  → `emu.load_disk()`; unreadable file exits 1); USAGE + top doc
  updated; parse test `disk_option_parses`.

**Item 2 — Interactive shell input** (`rv-devices`, `rv-cli`)

- `src/system.rs` — `SystemEmulator::set_stdin_receiver
  (Receiver<u8>)`; `pump()` drains it with non-blocking
  `try_recv` into the UART (raising PLIC IRQ 10) once per step.
  Test `stdin_receiver_feeds_the_uart`.
- `rv-cli/src/main.rs` — stdin reader thread spawned in
  `run_system`: blocks on host stdin, forwards bytes over an
  mpsc channel, exits on EOF/error so headless (`/dev/null`)
  runs are unchanged.

**Bugs found and fixed during boot verification**

- **Bug A — device reset wiped the disk** (`virtio.rs`):
  `VirtioMmio::reset()` recreated the block state empty, so the
  guest's init reset (Status = 0, first step of every driver's
  bring-up) wiped the loaded disk image — capacity read back 0,
  every read OutOfRange. Fix: `reset()` preserves the blk disk
  image + `capacity_sectors` across reset (QEMU keeps the drive
  attached); gpu/input state still resets. Regression test
  `blk_disk_survives_a_device_reset`.
- **Bug B — GPU display-info too short** (`virtio.rs`):
  `GET_DISPLAY_INFO` returned a 48-byte response; the driver
  requires 416 bytes (spec §5.7.6: header 24 + num_scanouts +
  flags + 16 entries × 24; entry 0 at offset 32, width at 40,
  height at 44, enabled at 48). Fix: full 416-byte response,
  whole slice zeroed first, entry 0 = scanout, entries 1..16
  disabled zeros, used length 416.
- **Bug C — blk used-ring length wrong** (`virtio.rs`):
  `process_blk_queue` reported `total_len` = sum of ALL
  descriptor lengths (header 16 + data + status 1). The RustOS
  blk driver checks `elem.len == buf_len + 1` for reads and
  `== 1` for writes/flush — the spec's "bytes written by the
  device" (device-writable buffers only). Mismatch →
  `VirtioError::DeviceStatus(IOERR)` → mount fails
  `Disk(DeviceError)`. Fix: `total_len` = sum of lengths of
  WRITE-flagged descriptors only. Stale assertions updated in
  `blk_read_and_write_round_trip` and
  `blk_read_round_trip_through_legacy_queue_setup`. (The GPU
  handler already returned actual written bytes.)
- **Bug D — CLINT 1:1 with cycles** (`clint.rs`): the `time` CSR
  returns the CPU cycle count (1 per step), but the CLINT
  advanced mtime 1 tick per 10 cycles, so each SBI re-arm
  (deadline = `time` + 100,000) pushed the next tick 10x further
  out (geometric divergence; last re-arm at cycles ≈228M in a
  2G-step boot, init never ran). Fix: `tick()` now does
  `self.mtime = self.mtime.wrapping_add(cycles)` (1:1, so
  `time` == `mtime`); `cycle_accum` removed; module docs
  rewritten with the invariant. Tests updated
  (`mtime_advances_one_tick_per_cycle`,
  `mtimecmp_drives_timer_pending`). `rv-core/src/csr.rs` stale
  TIME doc corrected; `system.rs` WFI comment updated.
- **Bug E — WFI time advance starved init** (`system.rs`): on
  `StepOutcome::Waiting` the runner did `clint.tick(10_000)` but
  the CPU's `cycles` (which `time` reports) only advanced 1 per
  step, so each `wfi` wait pushed `mtime` 10,000 ticks ahead of
  `time`; once `mtime` was ~100,000 ahead, every SBI re-arm
  landed at or behind `mtime` and the tick fired immediately,
  forever — TOTAL_TICKS hit 193,907 in a 400M-step boot and the
  scheduler preempted every task every couple of steps, so init
  never got enough uninterrupted instructions to print
  "starting sh". Fix: on `Waiting`, advance BOTH the CLINT and
  the CPU cycle counter by 10,000, preserving `time` == `mtime`.
- **Bug F — PLIC enable layout wrong, UART IRQ never fired**
  (`plic.rs`, the Item 2 blocker): the PLIC put the two enable
  registers at adjacent words (`0x2000`/`0x2004`), but the real
  PLIC (and the RustOS kernel driver) uses one 32-bit word per
  context, 0x80 apart — context 0 (M, hart 0) at `0x2000`,
  context 1 (S, hart 0) at `0x2080`. The kernel's write to hart
  0's S-mode enable (`0x2080`) was silently dropped, so
  `enable[1]` stayed 0, `irq_pending(1)` was always false,
  `MIP_SEIP` was never set, and the UART RX interrupt never
  fired: typed bytes sat in the UART VecDeque forever
  (diagnostic: `input_queued=5 plic_pending=0x400` for "help\n",
  shell never echoed). Fix: enables at `0x2000`/`0x2080` in
  both `read` and `write`; threshold/claim were already correct
  (`0x200000`/`0x201000`, `0x200004`/`0x201004`). Regression
  test `s_context_enable_at_0x2080_gates_irq` (the kernel's exact
  sequence, plus a write to the old wrong offset must enable
  nothing); `contexts_are_independent` and the bus test
  `plic_claim_through_the_bus` updated to `0x2080`. Virtio IRQs
  are unwired (guests poll), so the UART was the only device
  affected — which is why everything else worked.

**Slow debug-build fills (diagnosed, not bugs):** the DEBUG
kernel's 3 MB framebuffer zero-fill (`fb_vec.resize(786432, 0)`)
and 8 MB partition-image fill (`image.resize(part_sectors *
SECTOR_SIZE, 0)`) run at ~123 steps/element through
per-element `copy_nonoverlapping` calls — ~100M steps for the
framebuffer, ~1,030M for the partition. Verification boots need
a 2,000,000,000-step budget (~12–18 min wall at ~2M steps/s);
200M is not enough to reach the prompt with a disk.

**Verification — Boot A (disk, no stdin, 2G steps, exit 124,
log `/tmp/rustos-emu-boot8.log` — LOST in the VM reboot that
wiped /tmp; the identical device/disk evidence survives in the
persistent typing-run log
`~/workspace/rv64-emu/boot8-input.log`, same 2G disk boot with
input piped, zero `NoVersion1`)**

- `fs: disk 16451 sectors, rustfs, 5 files, partition LBA 34,
  slot 0`; fs self-test FULLY passed (open → 3, read → 19
  "Hello from RustOS!\n", write round-trip open → 3 / write →
  9 / reopen → 3 / read → 9).
- `gpu: virtio-gpu 1024x768 (128 cols x 48 rows), framebuffer
  at 0x816f7400, slot 1 (irq 2)`, `gpu: console mirror live`.
- `net: no network (NoNet)` — expected, no virtio-net device.
- `input: virtio-input keyboard slot 2 (irq 3)`.
- Zero `NoVersion1` lines. Timer healthy (`tick 100`,
  worker B iterating, TOTAL_TICKS at the correct ~1-per-100k
  cadence). Init spawned all 4 services, `hello from userspace
  (pid 5)`, Batch 12 IPC exchange ran, `rustos> ` prompt up.
- Headless no-stdin case still reaches the prompt (this boot).

**Verification — Boot B (typing, disk, 2G steps, exit 124)**

- `help` answered with the full builtins list
  (`~/workspace/rv64-emu/boot8-input.log`).
- `ls /` answered: `README.txt`, `disk.txt`, `etc/`,
  `hello.txt`, `selftest.txt`
  (`~/workspace/rv64-emu/boot8-ls-cat.log`).
- `cat /hello.txt` answered: `Hello from RustOS!`
  (`~/workspace/rv64-emu/boot8-cat.log`).
- (The first 2G typing run was killed by a VM reboot at
  ~13.7 min after the shell had only echoed "h", "el" of
  "help"; re-run after the reboot, plus two focused single-
  command runs, produced all three answers. `/tmp` filled
  during the diagnosis (a 512M `/tmp/test-spawn` ELF from
  another task) and truncated one diagnostic log mid-register-
  dump — the boot logs for this round live in
  `~/workspace/rv64-emu/` instead.)

**Verification — test suites (after the PLIC fix, TEMP-DIAG
removed)**

- rv-devices **57 passed** (was 48 in Round 7; +9 new:
  legacy/modern/input-config, blk reset, legacy notify,
  stdin receiver, PLIC 0x2080 regression).
- rv-core **122 passed** (debug), clippy 0 warnings, fmt clean.
- rv64-emu workspace **56 passed** (rv-cli 1 + differential 7
  + hello 7 + system 5 + rv-linux-user 23 + corpus 12 + fuzz 1),
  clippy 0 warnings, fmt clean.
- rv-core release still fails the two known pre-existing F/D
  NaN tests (`f_arith_specials_and_fflags`,
  `d_arith_specials_and_fflags`) — out of scope, unchanged.
- Sibling vs nested copies verified identical except the
  pre-existing hello-ELF test-path difference in `system.rs`.

**NOT fixed here — RustOS guest bugs (found, diagnosed,
reported; RustOS source untouched)**

- **Compositor exits code 1, init restarts it (pids 6, 8, 9,
  10, 11, 12, then init gives up).** Root cause: the kernel's
  `current_hart()` reads the `tp` register for the hart id
  (`hart_id()` is `mv tp, <reg>`), and the trap entry never
  restores `tp` to the hart id — but rustc uses `tp` as a
  scratch register in userspace (the compositor binary has
  151 tp-writing instructions, including in `main` before the
  `fb_takeover` call). So when the compositor calls
  `fb_takeover`, `tp` holds a scratch value, `current_hart()`
  = `tp.min(7)` resolves to a non-boot hart's scheduler
  (empty, `current` = None), `current_pid()` returns
  KERNEL_PID (0), and `gpu::take_over(0)` returns `-EINVAL`
  → the compositor's only `return 1` path. Proved by
  COMPOSITOR_PID = 0 at budget exhaustion (no `take_over`
  ever succeeded) plus the binary scan. The RustOS authors
  already fixed this exact bug class once (Defect 1 in
  `add_user_task`, using `scheduler_for(boot_hart())`
  instead of `scheduler()`); the syscall path
  (`current_pid` → `scheduler()`) still has it. Would bite
  on QEMU too (same binary, same trap entry). Fix belongs in
  RustOS (save/restore `tp` in the trap entry, or resolve the
  hart from a per-hart kernel static instead of `tp`).
- **Kernel faults after init gives up on the compositor:**
  `riscv: FAULT scause=0xc (cause 12) sepc=0x40120
  stval=0x40120; halting` — an instruction page fault at a
  low address, in every disk boot, right after "compositor
  failed too often, not restarting". It cuts the shell session
  short (~1 min of useful life after the prompt); the
  `help`/`ls`/`cat` answers above all landed inside that
  window. Guest-side, needs a RustOS look.

**Known limits / remaining after Round 8**

- virtio-net device does not exist (RustOS net stays `NoNet`,
  `ping` -ENOSYS); virtio-input tablet as a second slot
  (pointer events for the compositor) is out of scope — the
  single input slot is keyboard-only by design.
- Compositor stays dead (RustOS `tp` bug above) — the desktop
  is not usable under the emulator until RustOS fixes it.
- Real Linux kernel boot (no image in sandbox); rv-core
  release F/D NaN canonicalization; QEMU differential (no
  QEMU in sandbox).
- GUI: the maintainer confirmed 2026-12-07 the GUI builds and runs
  on-box and the demo hello prints all three lines in the
  terminal panel. A kernel file dialog landed in the GUI
  (head `acf51808`); a disk picker is queued and starts once
  this round (virtio v1 + `--disk`) lands.

## Round 9 — Multi-hart (SMP) support (2026-12-07)

The maintainer asked for it directly ("can we make it multi hart"). The
emulator was single-hart, so the round-10 RustOS kernel's
multi-hart race (null trap-frame pointer, `sepc=0x80205484
stval=0x50`) could not reproduce there. This round makes the
emulator a real stand-in for QEMU's `-smp 4`. NOT pushed (no
local git in these repos; snapshot pushes need the maintainer at the
screen).

**CLI: `--smp N` (default 1, max 16).** `SystemEmulator::
with_harts(ram_size, n)` / `with_default_ram_harts(n)`; N CPUs
share one bus/devices. Stepping is deterministic round-robin:
one step per hart per round, in hart order, CLINT ticked once
per round (1 mtime tick per round — the real-hardware model:
4 harts retire ~4 instructions per mtime tick). No wall-clock
dependence in the core. `--dump-regs` dumps all harts and the
MaxSteps/Failed lines print every hart's pc when N > 1.
`SystemEmulator` keeps `pub cpu` (hart 0) and adds
`extra_cpus: Vec<SystemCpu>` for harts 1..N-1, so the GUI and
old callers are untouched except for the bus borrow (below).

**Shared bus (`SharedBus`, `Rc<RefCell<SystemBus>>`).**
`Cpu<Sv39Memory<SharedBus>>` — `Sv39Memory` has no TLB cache
(it walks page tables every access), so per-CPU translation
over one shared bus is safe. The runner steps harts strictly
one after another, so no access nests inside another; a
borrow held across a step would panic. `uart_output()` now
returns a `Vec<u8>` clone (was a borrow out of the bus).
`SystemBus::with_harts(ram_size, n)` (hart 0 Started, rest
Stopped, `hart_states` + `hart_start_reqs` on the bus);
`SystemBus::new` is the 1-hart wrapper.

**LR/SC + AMO.** Reservations live in the bus as
`Vec<(hart, addr)>`: LR registers in the bus, SC checks the
CPU's field AND bus validity; every RAM store invalidates all
entries naming that exact address (byte-wise, so multi-byte
stores and AMOs go through the same path). Cross-hart test:
a store by any hart clears every hart's reservation for that
address, a store elsewhere leaves them alone.

**CLINT: per-hart MSIP + MTIMECMP, shared MTIME.** MSIP at
`0x0000 + 4*hart`, MTIMECMP at `0x4000 + 8*hart`, MTIME at
`0xBFF8`; `timer_pending(hart)` per hart. SBI TIME set_timer
targets the calling hart only (`cpu.hart_id`); the MTIP
forward-suppression is per-hart too (`Vec<Option<u64>>`).

**PLIC: 2N contexts.** Enable at `0x2000 + 0x80*C`,
threshold at `0x200000 + 0x1000*C`, claim at `0x200004 +
0x1000*C`, context `2*hart + 0` (M) / `+1` (S). Per-context
thresholds; claim/complete isolated per context (tests pin
hart 2's S context against hart 0's).

**SBI HSM hart-start.** `hart_start` (fid 0) queues
`(start_addr, opaque)` in the bus and marks the hart
Started; the runner applies it before the target hart's next
step (S-mode entry, a0 = hartid, a1 = opaque, delegation
applied, `cycles` set to current `mtime` so `time` ==
`mtime`). `hart_stop` (fid 1, self), `hart_get_status`
(fid 2: 0 started / 1 stopped / -2 out of range),
`hart_suspend` stays NOT_SUPPORTED. Already-started is -5
(`SBI_ERR_ALREADY_STARTED`). Two real bugs found by the HSM
integration test and fixed in the round: (1) my hand-assembled
`lui a7, 0x485` dropped a digit (rd=11 not 17) and `lui a1,
0x80200` sign-extends bit 31 — the test now builds the address
with `auipc`; (2) `apply_hart_start_requests` used
`std::mem::take` on the whole req vec, which emptied it — a
later `hart_start` would index out of bounds (now takes each
entry in place); (3) a hart marked Started by `handle_sbi`
could step once with pc=0 before the next round's apply —
`step_hart` now returns Waiting while a start request is
pending. **SBI IPI:** `send_ipi` sets MSIP on the masked
harts (mask all-ones = all harts).

**DTB: `build_dtb_multi(..., harts)`.** One `cpu@i` per hart
(each with its own interrupt-controller child, phandle
`1+i`); CLINT/PLIC `interrupts-extended` name every hart's
controller (`(1+i, 3), (1+i, 7)` / `(1+i, 11), (1+i, 9)`).
`build_dtb` is the 1-hart wrapper, byte-identical to before
(test-pinned).

**GUI compile fix (only change to `rv64-emu-gui`).** The
`SharedBus` change required `.borrow()` / `.borrow_mut()` at
three `emu_thread.rs` sites (frame snapshot, virtio-input
delivery, blk-state helper) and `uart_output()`'s `Vec`
return needed nothing. No GUI behaviour change.

**Gate (2026-12-07):** rv-core 122/122, rv-devices 69/69
(57 + 12 new), rv-cli workspace 57 (rv-cli 21 incl. the new
`--smp` parse test, rv-linux-user 36), GUI 40/40. `cargo
build` clean everywhere; clippy 0 warnings, fmt clean on all
four repos. New tests: per-hart CLINT, PLIC per-context
isolation (x2), SBI per-hart TIME / HSM start queue / IPI
targeting, bus cross-hart reservation invalidation, DTB
multi-hart (x2), system 4-hart boot + DTB lists harts + HSM
start entering S-mode with a1=opaque.

**Acceptance — RustOS round-10 kernel under `--kernel
--smp 4` (log `~/workspace/rv64-emu/smp4-boot.log`, 2G-step
budget, release CLI, disk copy `/tmp/smp4-disk.img`):**
The first 4-hart run reached the prompt and the run was
re-done after a VM reboot wiped `/tmp` — the re-run
reproduced the first run byte-for-byte (same 93 lines, same
stack addresses, same tick counts, same final hart pcs),
which also proves the emulator's deterministic interleaving.
- Kernel sees the DTB: `isa rv64imafdc (sstc: no), 4 harts
  in DTB`.
- Disk mounts, fs self-test passes (`write -> 9`); GPU
  1024x768 with console mirror live; net `NoNet` (no
  virtio-net device in the emulator — pre-existing); keyboard
  found.
- `smp: 4 harts in DTB, starting 3 secondaries (boot hart
  0)`; all three start via SBI HSM; `smp: 3 secondary harts
  up, 0 failed`; each hart reports `up, stvec 0x80200100,
  timer live` and schedules workers.
- `rustos> ` prompt appears; init pid 3, sh pid 4, hello pid
  5, compositor pid 6, terminal pid 7 — correct pids, IPC
  works (`hello: sent 16 bytes to pid 4`); `init:
  supervising 4 services`.
- **The round-10 null-frame fault (`sepc=0x80205484
  stval=0x50`) did NOT reproduce in this 4-hart run.** The
  only fault is the known terminal `memcpy` fault
  (`scause=0xd sepc=0x870145c2 stval=0x40030`, pid 7, init
  restarts it as pid 8) — same family as the bug agent's
  finding, not the null-frame fault. Zero storm lines.
- Budget exhausted (exit 124) at hart pcs
  `[0x8600a04e, 0x80212742, 0x80215ae6, 0x80212742]` — hart 0
  in compositor userspace, harts 1–3 in kernel text; all four
  live.
- `--smp 1` regression boot of the same kernel: DONE —
  log `~/workspace/rv64-emu/smp1-boot.log`, same 2G budget:
  `1 hart in DTB`, `smp: 1 hart (single-hart boot)`,
  `rustos> ` prompt, `init: supervising 4 services`, the
  same terminal `memcpy` fault + restart (pid 8), no
  0x80205484 fault, no storm. (The first 1-hart attempt was
  killed mid-probe by the VM reboot; the re-run after the
  reboot proved it.) Demo hello also still works under
  `--smp 1` and `--smp 4` (exit 0, all three lines).

**Cost note (not a bug, but the reason a 4-hart boot takes
~20 min wall):** the kernel's virtio poll loop burns
`POLL_ITERS = 10_000_000` iterations per timed-out request,
so device probing alone eats ~1–2G steps in the emulator
(the diagnostic agent's 1-hart runs: 30M/100M/200M/600M/1G
budgets all die at the probe line; the 2G run reaches the
prompt). Release does ~1–10M steps/sec depending on
contention. Nothing in this round changed that; a faster
probe (or a release default for the CLI) is future work, not
this round.

**Known limits / remaining after Round 9**

- virtio-net device does not exist (RustOS net stays `NoNet`,
  `ping` -ENOSYS); virtio-input tablet as a second slot
  (pointer events for the compositor) is out of scope — the
  single input slot is keyboard-only by design.
- The null-frame fault did not reproduce in one 4-hart run —
  that is evidence, not proof: the fault is racy on QEMU
  (same file, different outcomes), so a single clean emulator
  run does not close it. Round 11 owns the fix.
- Real Linux kernel boot (no image in sandbox — the maintainer built
  vmlinux 2026-12-07, GUI load fails on its RAM-relative
  PT_LOADs; a fix round is running elsewhere); rv-core
  release F/D NaN canonicalization; QEMU differential (no
  QEMU in sandbox).
- GUI: display-window round landed (head `dc0f75ce`, pushed
  2026-12-07); the multi-hart change needed only the
  three-line borrow fix above, tests 40/40.

## Stage 2 — Snapshots / checkpoints (2026-12-09)

Save and restore the full emulator state to a versioned file, so
a boot can be paused mid-way and resumed later in a fresh process.
NOT pushed (coordinator pushes after the gates).

**Format (`crates/rv-devices/src/snapshot.rs`, new).** Hand-rolled
little-endian binary, zero new dependencies: 32-byte header
(`RV64SNAP` magic + version 1 + hart count + RAM size + payload
length), payload, FNV-1a-64 checksum. A wrong magic, a version
other than 1, a short file, or a checksum mismatch fails loudly
(`BadMagic` / `UnsupportedVersion` / `Truncated` / `Corrupt`)
instead of misloading.

**What is saved.** Per-hart CPU state (regs/fregs, pc, privilege,
LR/SC reservation, the whole 4096-entry CSR file, cycles/instret/
decode counters, halted/WFI), all of RAM, the derived clock
(per-hart step counters + `mtime` re-base), SBI HSM state (hart
states + queued start requests), LR/SC reservations, CLINT (MSIP
bits + MTIMECMP per hart), PLIC (priorities, pending, enables,
thresholds, generation), UART (registers + input FIFO + output
history), framebuffer (registers + pixels), and every virtio-MMIO
slot (transport registers, queues, blk capacity, gpu resources +
scanout, input pending events). Small accessors added where the
state was private: `CsrFile::raw_regs` / `restore_raw_regs`,
`Clint::snapshot_state` / `restore_state`,
`SharedBus::{ram_bytes, restore_ram, time_state, restore_time,
hsm_state, restore_hsm, reservation_state, restore_reservations,
set_plic_generation}`.

**What is NOT saved, by design.** The Tier 1 derived state — the
software TLB and the decode cache — is never serialized. Restore
drops both wholesale on every hart
(`Sv39Memory::invalidate_caches`, new) so they rebuild from the
restored RAM and page tables; a stale cache would serve
pre-restore translations/decodes for bytes that no longer exist
(a regression test proves this: restoring a 'Y' snapshot into an
emulator whose decode cache holds 'X' at the same address prints
'Y'). The virtio-blk disk image bytes are not embedded: the
snapshot records the disk path + capacity in sectors, and restore
requires the same disk loaded first (`--disk`), failing with
`Mismatch` when the loaded capacity differs. Host-side config is
not guest state: UART `echo_stdout`, `--parallel`, the GDB stub,
and the stdin drain thread are not in the file.

**CLI (`rv64-emu`).** `--snapshot-at N --snapshot-save FILE`
(system mode only): after N retired instructions the sequential
run saves and stops with a new `SystemOutcome::Snapshotted`
(exit 0). `--snapshot-load FILE` restores instead of booting (no
`<program>` needed; `--smp` must agree with the snapshot's hart
count when given). `--snapshot-at` refuses `--parallel` and
`--gdb-port` (the stub drives stepping there; the parallel
runner has no quiescent capture point — `run()` fails fast).
Restoring with `--gdb-port` re-listens fresh, detached: the stub
is not part of the file. The GUI gains a `Snapshotted` arm (dead
— it never arms a checkpoint) so its exhaustive match still
compiles.

**Verification**

- `cargo test --workspace`: **351 passed, 0 failed** (was 341:
  +5 snapshot format tests, +4 emulator round-trip tests, +1 CLI
  parse test). New tests: format encode/decode round-trip, bad
  magic / version-mismatch / truncated / checksum-corrupt
  rejection; small-guest save/restore round-trip (CPU+RAM+UART+
  CLINT+PLIC state identical to a control run, incl. `instret`);
  decode-cache invalidation; disk-capacity mismatch rejection;
  checkpoint-stops-run.
- `cargo clippy --workspace --all-targets`: the same 6
  pre-existing warnings, no new ones.
- `cargo fmt --check`: 47 diffs, all pre-existing
  (rustfmt-version drift); zero diffs in the touched regions.
- Round-trip proof (release, round-11 RustOS gate kernel, SHA
  `34801c57...`, `--disk disk-riscv.img`, stdin `/dev/null`):
  snapshot run `--snapshot-at 100000000 --snapshot-save
  snap1.bin` (140,544,293-byte file, saved after 100,000,001
  instructions, exit 0); control run `--max-instructions
  2000000000` and restore run `--snapshot-load snap1.bin
  --max-instructions 1899999999` both end budget-exhausted at
  pc `0x802004ac`, exit 124, final `instret` 1,999,999,136 in
  both — and `cat snap-run.log restore-run.log | cmp -
  control.log` is **byte-identical**. Both reach the `rustos> `
  prompt, `init: supervising 4 services`, and `fs: disk 16451
  sectors, rustfs, 5 files`. Only the known faults appear, in
  both runs identically: terminal `memcpy` fault pid 7 (then pid
  8 after restart), `scause=0xd`, and the known flaky RustOS Bug
  2, `scause=0xc sepc=0x40120`.
- Note: `--stats` translate/decode counters differ slightly
  between control and restored runs (e.g. translate_calls
  2,669,409,526 vs 2,521,809,404 + 147,600,147 at save) — the
  cold TLB/decode cache re-walks a few dozen translations after
  restore. Counters are profiling, not guest-visible state, and
  the guest-visible counters (`instret`, pc, UART output) match
  exactly.

**Known limits**

- Snapshots are sequential-mode only (`--snapshot-at` +
  `--parallel` / `--gdb-port` are usage errors).
- A snapshot is ~134 MiB for the default 128 MiB RAM (whole-RAM
  copy, uncompressed); snapshot files are local test artifacts,
  never pushed.
- The checkpoint fires at the first step boundary at or after N
  (a block retires up to 32 instructions per step, so the save
  point overshoots N by at most 31 — the 100M snapshot landed at
  100,000,001).
- `translate_calls` / `translate_walks` are not snapshotted
  (only `decode_calls` is), so `--stats` after a restore differs
  from a control run by the cold-cache re-walks (see above).

## Tier 2 — Stage 3 — GDB binary memory writes (X) (2026-12-09)

GDB Stage 1 left `X` binary-memory writes explicitly unimplemented
(`gdb.rs` limits: "no `X` binary-memory writes"). Stage 3 adds them,
as the first concrete step after Stage 2 snapshots. No Tier 3 was
defined in the docs, so this is filed as Tier 2 Stage 3, not a new
tier. Work done locally only, not pushed.

**Change (`crates/rv-devices/src/gdb.rs`).** `X addr,length:data`
writes through Sv39 translation, same target as `M`, with GDB's
escaped binary payload (`0x7d` + byte^`0x20` escapes `$`, `#`, `}`,
and `0x7d` itself). Length is decimal, same convention as the
existing `M` handler in this file. Reply `OK` on success, `E01`
on a parse error, a length mismatch, a trailing escape, a length
over 65536, or a target error.

The packet reader had to change first: it converted every payload
with `String::from_utf8_lossy`, which mangles non-UTF-8 binary
data. `Incoming::Packet` is now raw `Vec<u8>`; `handle_query`
takes `&[u8]`, handles `X` from the raw bytes before any lossy
conversion, and converts the remaining text packets the old way.
New helpers: `encode_packet_bytes`, `unescape_binary`,
`escape_binary` (the last two are `pub` for the tests).

**Also fixed in this batch.** README typo: `risky-ricv-emulator`
(missing the `s` in riscv) corrected to `risky-riscv-emulator`
in the title and the clone URL.

**Verification**

- Baseline before this change, `cargo test --workspace
  --no-fail-fast` (2026-12-09, Rust 1.100.1): **346 passed,
  4 failed**. All 4 failures are pre-existing and environmental:
  they need the sibling repo `riscv-emulator-android/sample/hello/hello.elf`,
  which is not in this clone — `rv-cli` system tests (2) and
  `rv-devices` system tests (2). No code change in this batch
  touches those paths.
- `cargo test -p rv-devices --lib gdb`: **10 passed, 0 failed**,
  including the 2 new tests: `binary_escape_round_trip`
  (plain bytes, escaped `$ # } 0x7d 0x00 0xff`, trailing-escape
  rejection) and `gdb_x_binary_write` (plain non-UTF-8 write +
  read-back via `m`, escaped write + read-back, length mismatch /
  bad address / trailing escape / out-of-range all `E01`).
- Full workspace re-run after the change, `cargo test
  --workspace --no-fail-fast`: **348 passed, 4 failed** —
  the same 4 pre-existing missing-ELF failures, no new
  failures. `rv-devices` went from 99 to 101 passed (the 2
  new GDB tests).
- `cargo fmt --check`: fails with 47 diffs, the same count
  recorded for Stage 2, none of them in `gdb.rs` — this
  change is fmt-clean. The diffs are pre-existing elsewhere
  (`rv-core`, `bus.rs`, `sbi.rs`, `system.rs`, `virtio.rs`).
- `cargo clippy -p rv-devices --all-targets`: exit 0, no
  warnings in `gdb.rs`. The lib warnings are pre-existing
  elsewhere (`bus.rs` collapsible_if, `Clint`
  new_without_default); the test warnings are duplicates
  of the 2 pre-existing `system.rs` warnings (`unused
  variable off` at 2912, `unused_mut` at 3144). Note:
  `rustfmt`/`clippy` were not in the minimal rustup
  install at first; they were added with `rustup component
  add rustfmt clippy` (rustfmt 1.11.0, clippy 0.1.100).

**Known limits (still open)**

- Watchpoints (`Z2`/`Z3`/`Z4`) are still refused (`E01`):
  they need CPU memory-access hooks, which do not exist yet.
- GDB detach (`D`) still ends the run; reverse execution and
  non-stop mode are still unimplemented.
- Snapshots are still sequential-mode only; snapshot files are
  still ~134 MiB uncompressed.

## Tier 2 — Stage 4 — ISA baseline: B, Sstc, Sv48, and the RVA22/RVA23 small items (2026-12-09/10)

This batch implements the Tier 1 ISA baseline from the research
page plus the remaining RVA22 items and the small RVA23 items, in
the order the maintainer set: B, Sstc, Sv48, then Zicbom/Zicbop/Zicboz,
Zfhmin, Zicond, Svinval, Svade/Svadu, Svpbmt, Svnapot, then Zfa,
Zimop/Zcmop, Zcb, Zawrs, Supm/Ssnpm, Sscofpmf (cheap part). V
(vector) and H (hypervisor) are explicitly deferred — nothing in
this batch implements them, and neither is advertised.

**B (Zba/Zbb/Zbs) + Zicond** — `crates/rv-core/src/decode.rs`,
`cpu.rs`. All 41 B instructions plus `czero.eqz`/`czero.nez`:
decode + execute + unit tests. Encodings verified against the
B v1.0.0 spec and the ISA Explorer match/mask table (including
`.w` variants, `sh*add.uw`, `slli.uw`, `clz/ctz/cpop`,
`rol/ror`, `sext/zext`, `bclr/bext/binv/bset` and immediate
forms). Reserved encodings trap as IllegalInstruction
(`zext.h` with rs2 != 0, `clz` rs2=3, `orc.b` rs2 != 7,
`rev8` rs2 != 24, ...).

**Sstc** — `crates/rv-core/src/csr.rs`, `cpu.rs`,
`crates/rv-devices/src/sbi.rs`. `stimecmp` CSR (0x14D, reset
`u64::MAX` = never pending); STIP is derived in
`effective_mip` and in CSR reads of `mip`/`sip` when
`time >= stimecmp`, and STIP is read-only in `mip` writes.
SBI TIME now also writes `stimecmp`, so SBI and Sstc stay
aligned. The `menvcfg.STCE` / `mcounteren.TM` gate is NOT
enforced (deliberate: the emulator's firmware leaves those
bits clear and Linux expects to use `stimecmp` anyway).
Note: `vstimecmp` is 0x24D (hypervisor only), not 0x15D —
0x15D is `stimecmph` (RV32 only) and is not implemented.

**Sv48 (opt-in, default Sv39)** — `crates/rv-core/src/csr.rs`,
`mmu.rs`. `satp` WARL now accepts modes 0/8/9 (Sv57 still
rejected); the walker is generic over levels (top level 3 for
Sv48, 512 GiB superpages), canonical check via the VA width.
DTB `mmu-type` stays `riscv,sv39`.

**Zicbom/Zicbop/Zicboz** — `decode.rs`, `cpu.rs`. CBO
(MISC-MEM funct3 2, funct7 0/1/2/4): clean/flush/inval are
NOPs except the address is still translated (a bad address
faults); `cbo.zero` really zeroes a 64-byte block (the block
size advertised in the DTB). Prefetch (Zicbop) needs no
decode: an ORI hint to x0 already executes as a no-op.

**Zfhmin** — `decode.rs`, `cpu.rs`. FLH/FSH, FMV.X.H/FMV.H.X,
FCVT.S.H/H.S/D.H/H.D, with half values NaN-boxed in the FP
registers and manual f16<->f32 conversion. This required
fixing a pre-existing FCVT encoding swap in the decoder and
executors (the old code had float<->int and FP-to-FP arms
backwards: FCVT.W.S is funct7 0x60, not 0x20; FCVT.S.W is
0x68, not 0x60; 0x20/0x21/0x22 are FP-to-FP to S/D/H). The
`rv-linux-user` corpus programs in `testelf.rs` were written
against the old wrong encodings and are fixed in this batch
too (fcvt.w.s 0x20 -> 0x60, fcvt.w.d 0x21 -> 0x61,
fcvt.s.d 0x22 rs2=1 -> 0x20 rs2=1, fcvt.d.s 0x23 rs2=0 ->
0x21 rs2=0) — without that fix the corpus F/D programs
trapped as IllegalInstruction. Why Linux still booted with
the swap is not established; the kernel's FP conversion use
in the boot path is presumably minimal.

**Svinval (corrected)** — `decode.rs`. The earlier Svinval
decode in this repo was wrong: it mapped funct7 0x0d to
SFENCE.INVAL.IR and missed SINVAL.VMA entirely, so a real
guest's `sinval.vma` / `sfence.inval.ir` trapped as illegal.
Verified against the ISA Explorer match/mask table: SINVAL.VMA
is funct7 0x0b (match 0x16000073), SFENCE.W.INVAL is funct7
0x0c rs2=0 (0x18000073), SFENCE.INVAL.IR is funct7 0x0c rs2=1
(0x18100073); funct7 0x0d is reserved. All three reuse the
SfenceVma execution path (TLB flush, S/M-mode only).

**Svnapot / Svpbmt** — `mmu.rs`. Svnapot: N=1 only on a
level-0 leaf with ppn[3:0] == 0b1000 (a 64 KiB page); any
other NAPOT encoding faults. Svpbmt: PBMT bits 61:62 are
accepted and ignored — the machine has no caches and never
speculates, so PMA/NC/IO all behave identically as plain
memory. Svade is NOT implemented (Svadu behaviour: a missing
A bit is set, never faulted) and is not advertised.

**Zfa** — `decode.rs`, `cpu.rs`. FMINM/FMAXM (.S/.D/.H),
FROUND/FROUNDNX (.S/.D/.H), FLEQ/FLTQ (.S/.D/.H),
FCVTMOD.W.D, FLI.S/D/H with the spec constant tables.
This also fixed a latent FLE/FLT bug: FLT/FLE are *signaling*
comparisons (NV on any NaN input, quiet or signaling); the
old code only set NV for signaling NaNs. FEQ and the quiet
FLEQ/FLTQ forms set NV only for signaling NaNs. The FLI.D
table is the FLI.S values as f64, except index 1 which is the
f64 min normal (2^-1022); FLI.H index 29 is +inf (65536 is
not representable in half).

**Zimop / Zcmop** — `decode.rs`, `cpu.rs`. MOP.R.n / MOP.RR.n
(SYSTEM funct3 4, funct7 bit 6 set, bits [4:3] clear) write 0
to x[rd]. C.MOP.n (c.lui xn, 0 with n odd) expands to a NOP
(ADDI x0, x0, 0).

**Zcb** — `decode.rs` (`expand_compressed`). c.lbu/c.lh/c.lhu/
c.sb/c.sh (quadrant 0 funct3 4) and c.mul, c.zext.b/h/w,
c.sext.b/h, c.not (quadrant 1 CA format). Encodings verified
against the ISA Explorer match/mask table.

**Zawrs** — `decode.rs`. WRS.NTO (funct12 0x00d) and WRS.STO
(funct12 0x01d) execute as WFI. Note the earlier note in this
file was wrong on two counts: the encodings are funct12, not
funct7 0x0d/0x0e, and there is no overlap with
SFENCE.INVAL.IR (funct12 0x181).

**Supm/Ssnpm** — `mmu.rs`, `cpu.rs`, `csr.rs`. `senvcfg`.PMM
(bits 33:32) is pushed to the bus each step via the new
`MemoryBus::set_pmm`; when nonzero and the privilege is S or
U, the top 7 VA bits are replaced by bit 56 (`sext(va, 57)`)
before the canonical check and the walk (M-mode is never
masked; the TLB is flushed when PMM changes). `menvcfg`.PMM
is M-mode only and is not applied.

**Sscofpmf (cheap part only)** — `csr.rs`. `scountovf`
(0xDA0) reads 0, writes ignored; `mcountinhibit` exists as
plain storage. Full HPM support (`mhpmevent` etc.) is owed
and `sscofpmf` is NOT advertised.

**DTB / README** — `crates/rv-devices/src/dtb.rs`, `README.md`.
`riscv,isa-extensions` now lists exactly what is implemented:
zba, zbb, zbs, zicbom, zicbop, zicboz, zicond, zicsr,
zifencei, zicntr, zfhmin, zfa, zcb, zimop, zcmop, zawrs,
sstc, sv48, svadu, svinval, svnapot, svpbmt, supm, ssnpm.
`riscv,isa` stays `rv64imafdc`; `mmu-type` stays
`riscv,sv39`. Not advertised: V, H, Sv57, Svade.

**Verification**

- `cargo test -p rv-core --lib`: **165 passed, 0 failed**
  (147 at the start of this batch + 18 new: B/Zicond/CBO/
  Zfhmin/Sstc/Sv48/Svnapot/Supm tests, Zfa tests, Zimop test,
  Svinval/Zawrs decode test, Zcb/Zcmop expansion test, and
  the FLE/FLT signalling fixes in the comparison tests).
- `cargo test -p rv-devices --lib`: **102 passed, 2 failed** —
  the same 2 pre-existing missing-hello-ELF failures.
- `cargo test -p rv-linux-user --test corpus`: **12 passed,
  0 failed** (after the testelf FCVT encoding fix above).
- Full workspace, `cargo test --workspace --no-fail-fast`
  (2026-12-10, Rust 1.100.1): **367 passed, 4 failed** — the
  same 4 pre-existing missing-ELF failures (2 rv-cli + 2
  rv-devices system tests). Baseline before this batch was
  348 passed, 4 failed.
- `cargo fmt --check`: the rv-core files touched are now
  fmt-clean (running rustfmt on the crate root also cleaned
  pre-existing diffs in those files, so the rv-core diff
  carries some formatting-only reflows). Remaining diffs are
  pre-existing in rv-devices files not touched here (`bus.rs`,
  `system.rs`, `virtio.rs`, `sbi.rs`). `dtb.rs` is fmt-clean.
- `cargo clippy -p rv-core -p rv-devices --all-targets`:
  only the pre-existing warnings remain (`mmu.rs` doc list,
  `bus.rs` collapsible_if, `Clint` new_without_default,
  `system.rs` unused `off` at 2912 and `unused_mut` at 3144).
  New clippy warnings this batch introduced and then fixed:
  OR-pattern ranges, one redundant `u32` cast, and
  no-effect `(0 << n)` shifts in test encodings.

**Per-profile status (RVA22 / RVA23)**

- RVA22-complete now: B (Zba/Zbb/Zbs), Sstc, Sv48 (optional
  in the profile, but done), Zicbom/Zicbop/Zicboz, Zfhmin,
  Zicond, Svinval, Svnapot, Svpbmt, Zihintpause (was already
  correct: PAUSE decodes as Fence, a NOP), and Svadu behaviour
  (a missing A bit is set, never faulted). Note the profile
  mandates Svade, not Svadu — see below.
- RVA22 still missing: Svade (mandatory in RVA22S64 — the
  A-bit fault is still not raised); Sscounterenw (`scounteren`
  CSR — not implemented); Zihpm (no HPM counters beyond
  cycle/time/instret); Zkt (a hardware timing property, not
  really an emulator feature — not claimed). Zacas/Zabha were
  not re-verified against the profile table in this batch;
  treat them as owed until checked.
- RVA23-complete now, beyond RVA22: Zfa, Zimop, Zcmop, Zcb,
  Zawrs, Supm, Ssnpm, Sscofpmf (cheap part only — `scountovf`
  reads 0; full HPM support is still owed, and Sscofpmf is
  mandatory in RVA23).
- RVA23 still missing: V (vector, RVV 1.0 — large, queued
  next), H (hypervisor — after V), Zacas, Zabha (not
  attempted), plus the RVA22 gaps above. Neither V nor H is
  advertised in the DTB or misa.

**Known limits (still open)**

- V and H are not implemented at all.
- virtio-net is not implemented.
- Watchpoints (`Z2`/`Z3`/`Z4`) are still refused (`E01`).
- GDB detach (`D`) still ends the run; reverse execution and
  non-stop mode are still unimplemented.
- Snapshots are still sequential-mode only; snapshot files are
  still ~134 MiB uncompressed.
- No real QEMU / real vmlinux boot proof on the host machine yet
  (nothing in this batch changes the boot path, but the
  corrected Svinval/FCVT encodings and the new DTB
  advertisement change what a guest kernel sees, so the next
  on-box boot is the real test).

## Tier 2 — Stage 5 — Spec versions stated: --version (2026-12-10)

The research behind the ISA baseline (RVA20 retroactively
standardised from RV64GC; RVA23 v1.0 ratified October 2024;
privileged manual now at 1.13) pointed out a gap: risky
nowhere stated which privileged version it implements, and
OpenSBI/Linux read the privileged behaviour and change what
they do. This batch fixes the gap by stating the audited
versions, honestly — it implements no new ISA feature.

**Audit (from the code, not from the profile tables).**
Unprivileged: RV64GC (`rv64imafdc`, `misa` A/C/D/F/I/M/S/U)
plus B, Zicond, Zfhmin, Zfa, Zcb, Zimop/Zcmop, Zawrs,
Zicbom/Zicbop/Zicboz — no V, no H. Privileged: a 1.12 core
with selected features that became mandatory in 1.13
(Sstc, Svnapot, Supm/Ssnpm). Not full 1.13: Svade is
missing (a missing A bit never faults — Svadu behaviour),
Sscounterenw is not implemented, there are no HPM counters
beyond cycle/time/instret (Zihpm), and there is no H and no
Sv57. `menvcfg`/`senvcfg` exist as plain storage (with
`senvcfg`.PMM applied); `scountovf` reads 0. SBI: BASE
`get_spec_version` reports 2.0, but only a subset is
implemented — BASE, TIME, DBCN, HSM, IPI, RFNC, plus
legacy putchar/getchar. Not implemented: SRST, SUSP, PMU,
NACL, STA, CPPC, and none of SBI 3.0 (MPXY, SSE, DBTR,
FWFT). RVA22 is incomplete (missing Svade, Sscounterenw,
Zihpm, Zkt, Zacas/Zabha); RVA23 is incomplete (missing V,
H, plus the RVA22 gaps). Neither profile is claimed.

**Change.** `crates/rv-core/src/versions.rs` (new) is the
single source of truth for these versions, re-exported from
`rv-core/src/lib.rs` and used by the CLI. `rv64-emu
--version` prints the emulator version, ISA baseline +
extensions, privileged spec (with the not-full-1.13
caveat), SBI spec (subset only) and implemented/not
implemented lists, and the RVA22/RVA23 status, then exits
0; it needs no program and works alongside other flags.
`--version` is in the `--help` text. README gains a "Spec
versions" section with the same audited statements,
including what is NOT implemented; it also notes the
Ubuntu 26.04 / RVA23 mapping as an unverified
secondary-source claim, not a verified fact. `dtb.rs`
module docs now note the DTB states only the ISA (there
is no standard DTB property for the privileged version)
and point at `--version` / README instead. Also fixed a
leftover typo in the README clone instructions (`cd
risky-ricv-emulator` -> `cd risky-riscv-emulator`).

**Verification**

- Full workspace, `cargo test --workspace --no-fail-fast`
  (2026-12-10, Rust 1.100.1): **369 passed, 4 failed** —
  367 before this batch + 2 new tests, and the same 4
  pre-existing missing-hello-ELF failures (2 rv-cli + 2
  rv-devices system tests).
- `cargo test -p rv-core --lib`: **166 passed, 0 failed**
  (165 before + 1 new `versions` test).
- `cargo test -p rv-cli`: bin tests **5 passed** (4 before
  + 1 new `version_option_parses`); the full rv-cli suite
  is 22 passed, 2 failed (the same 2 pre-existing
  missing-ELF failures).
- `cargo build -p rv-cli` then
  `./target/debug/rv64-emu --version` exits 0 and prints
  exactly:
  ```
  rv64-emu 0.1.0
  ISA: RV64GC (rv64imafdc) + zba, zbb, zbs, zicbom, zicbop, zicboz, zicond, zicsr, zifencei, zicntr, zfhmin, zfa, zcb, zimop, zcmop, zawrs, sstc, sv48, svadu, svinval, svnapot, svpbmt, supm, ssnpm
  Privileged spec: 1.12 core, with selected 1.13 features (Sstc, Svnapot, Supm/Ssnpm) (not full privileged 1.13: no Svade, no Sscounterenw, no HPM counters (Zihpm), no H, no Sv57)
  SBI: 2.0 as reported by BASE get_spec_version (subset only, not full SBI 2.0, not SBI 3.0)
  SBI implemented: BASE, TIME, DBCN, HSM, IPI, RFNC, legacy putchar/getchar
  SBI not implemented: SRST, SUSP, PMU, NACL, STA, CPPC, and SBI 3.0 (MPXY, SSE, DBTR, FWFT)
  Profiles: RVA22: incomplete (missing Svade, Sscounterenw, Zihpm, Zkt, Zacas/Zabha); RVA23: incomplete (missing V, H, plus the RVA22 gaps)
  ```
- `cargo fmt --check`: 44 diffs total, none in the files
  touched here (`versions.rs`, `lib.rs`, `main.rs`,
  `dtb.rs` are fmt-clean; rustfmt fixed 2 diffs I
  introduced in `versions.rs`/`lib.rs`). The 44 are
  pre-existing in files not touched here.
- `cargo clippy -p rv-core -p rv-cli --all-targets`:
  exit 0, no warnings in `versions.rs` or `main.rs`. Only
  the pre-existing warnings remain (`mmu.rs` doc list,
  `bus.rs` collapsible_if, `Clint` new_without_default).

## Tier 2 — Stage 6 — Remaining RVA22 gaps: Svade, Sscounterenw, Zihpm, Zacas/Zabha, full Sscofpmf/HPM (2026-12-10)

Stage 4 left RVA22 incomplete in five places; this batch
closes every one that is implementable in software. RVA22
is now complete except Zkt, which is not claimed (see
below). RVA23 is still missing V and H, plus Zkt.

**Profile audit first.** RVA22S64 mandatory, from the
RVA22 profile and the binutils profile table: RVA22U64
(I/M/A/F/D/C, Zicsr, Zicntr, Zihpm, Ziccif, Ziccrse,
Ziccamoa, Zicclsm, Zic64b, Za64rs, Zihintpause, Zba, Zbb,
Zbs, Zicbom, Zicbop, Zicboz, Zfhmin, Zkt) plus Zifencei,
Ss1p12, Ssccptr, Sscounterenw, Sstvala, Sstvecd, Svade,
Svbare, Svinval, Svpbmt. Verified in code during this
stage: `take_trap` writes `*tval` on every synchronous
exception and `*tvec` uses base `&!0x3`, so Sstvecd is
already implemented in behaviour. Sstvala holds for
page/access/misaligned/breakpoint/illegal-from-decode
paths — except the CSR privilege/read-only illegal path
reports the CSR address as `tval` (existing tests
explicitly assert tval == 0xc00 etc.), which does not
meet Sstvala's strict wording; Sstvala is therefore NOT
advertised in the DTB, and fixing that tval is owed
(it needs a deliberate decision and test updates).
Ssccptr holds by construction (flat coherent RAM:
page-table reads are ordinary RAM reads). Zic64b /
Za64rs / Ziccif / Ziccrse / Ziccamoa / Zicclsm are
memory-model properties satisfied by the flat-RAM model
(no caches, 64-byte CBO blocks, exact-address reservation
set, aligned accesses atomic) — documented, not features
to implement.

**Svade (`crates/rv-core/src/mmu.rs`).** The walker used
to set A/D bits in the PTE on access (Svadu, never
faulting). Now: a clear A bit faults as a page fault on
any access (load/store/fetch, correct cause via
`AccessKind::page_fault()`), a clear D bit faults as a
store page fault; the PTE is never written back. TLB hit
path: a store through an entry created by a load (A set,
D clear) now faults instead of setting D in RAM. The
TLB no longer needs the leaf PTE or its address, so
`TlbEntry` lost its `pte`/`pte_addr` fields (that also
fixed a clippy dead-field warning). Fixtures updated:
`sv39_setup()` leaf PTEs now carry A (and D on writable
pages), as a Svade OS sets them at map time; Sv48 test
leaves likewise; `cpu_sv39()` leaf PTEs in `cpu.rs` now
carry A|D. Tests that rewrote leaf PTEs directly had A|D
added. Risk: this changes what a guest kernel sees —
Linux handles A/D faults and sets the bits, but on-box
QEMU boot is the real test; RustOS's page-table
behaviour is not verified in this repo.

**Zihpm / Sscounterenw / Sscofpmf (`crates/rv-core/src/csr.rs`,
`cpu.rs`).** `mhpmcounter3-31` (0xB03-0xB1F) are M-mode
read/write storage; `mhpmevent3-31` (0x323-0x33F) plain
storage; `hpmcounter3-31` (0xC03-0xC1F) read back the
matching M counter. Counters are non-counting storage:
they hold whatever software writes and never increment,
so `scountovf` (0xDA0) reads 0 (a counter never
overflows) and the LCOF interrupt (mip bit 13) never
fires. `mcountinhibit` (0x320) is plain storage;
inhibiting a non-counting counter is a no-op.
`cycle`/`time`/`instret` stay live. Counter-enable
gating in `Cpu::execute_csr`: counter CSRs 0xC00-0xC1F,
privilege M never gated; S-mode requires the bit in
`mcounteren`; U-mode requires the bit in both
`mcounteren` and `scounteren` (bit n = counter n: CY=0,
TM=1, IR=2, HPMn=n), else illegal instruction.
`mcounteren` resets to all-ones (platform choice, as in
OpenSBI, so S-mode reads work without firmware setup);
`scounteren` resets to 0. Both writes are masked to 32
bits (WARL). No boot/handoff code anywhere sets
`mcounteren` — that is why the reset-to-all-ones choice
was made; otherwise S-mode counter reads (e.g. Linux
reading `time`) would fault. `scounteren` was already
plain storage writable in S-mode, so Sscounterenw is
satisfied once the counters exist and the bits are
writable.

**Zacas / Zabha (`crates/rv-core/src/decode.rs`,
`cpu.rs`, `mmu.rs`, `crates/rv-devices/src/bus.rs`,
`crates/rv-core/src/lib.rs`).** Encodings verified
against the ratified Zacas 1.0.0 and Zabha 1.0 specs:
AMOCAS.W/D/Q use funct5=5, funct3 2/3/4; `rd` is the
compare value (in) and old value (out), `rs2` is the
swap value, `rs1` is the address. RV64 W compares low
32 bits and sign-extends the loaded value to `rd`. Q
uses register pairs (rd/rd+1, rs2/rs2+1), even-numbered
required, odd is reserved; x0 pair reads as zero
(compare/swap) or discards the whole result (rd). Zabha
AMO.[B|H] use funct3 0/1, same funct5 ops as W/D,
sign-extend `rd`, ignore upper bits of `rs2`;
AMOCAS.[B|H] likewise. Zabha omits B/H LR/SC. All
AMO/LR/SC/AMOCAS require natural alignment; misaligned
faults as Store/AMO address misaligned (cause 6).
`decode.rs` 0x2f arm: funct3 0=B, 1=H, 2=W, 3=D, 4=Q
(AMOCAS only); funct5 0/1/4/8/12/16/20/24/28 = AMO ops
(funct3 0-3), 2=LR, 3=SC (funct3 2-3 only), 5=AMOCAS
(funct3 0-4). `mmu.rs`: `amo_apply8`/`amo_apply16`;
default `MemoryBus::amo` handles sizes 1, 2, 4, 8 with
sign extension; `MemoryBus::cas` (sizes 1/2/4/8, compare
low bytes only, store `swap` truncated on match) and
`MemoryBus::cas_q` (128-bit, two u64 halves). Note:
`Sv39Memory` does not override `amo`/`cas`, so in
system mode these go through the default translated
read/write path, not the `SharedBus` atomic override —
the same pre-existing property as AMO, not expanded
here. `bus.rs` (`SharedBus`): `amo` extended to sizes
1/2 (RAM path under the atomics lock via `load_u8`/
`read_u16`/`store_u8`/`write_u16`; MMIO via ordinary
path); `cas` and `cas_q` overrides with the same
locking on RAM and ordinary-path fallback on MMIO.
`cpu.rs` `execute_amo` restructured: size from funct3
(0->1, 1->2, 2->4, 3->8, 4->16); LR/SC only W/D; AMOCAS
funct5=5 with Q pair handling (even check, x0-pair
rules, reservation cleared only on a successful swap);
AMO ops use `bus.amo` for all widths. A successful CAS
clears the LR/SC reservation if it names that address.

**Zkt — not claimed.** It is a hardware
data-independent-timing property that a software emulator
cannot claim; host timing varies. It is the one honest
remaining RVA22 gap.

**DTB / versions / README.** `crates/rv-devices/src/dtb.rs`:
`riscv,isa-extensions` now lists zba, zbb, zbs, zicbom,
zicbop, zicboz, zicond, zicsr, zifencei, zicntr, zfhmin,
zfa, zcb, zimop, zcmop, zawrs, zacas, zabha, sstc,
ssccptr, sstvecd, sscounterenw, zihpm, sv48, svade,
svinval, svnapot, svpbmt, supm, ssnpm; `svadu` removed.
Module docs state explicitly: no V, no H, no Sv57, no
Zkt, and no Sstvala in the DTB yet. `versions.rs`:
ISA_EXTENSIONS matches the DTB; PRIVILEGED_NOT_IMPLEMENTED
now reads "no H, no Sv57, HPM counters are non-counting
storage (Zihpm), Zkt not claimed"; RVA_STATUS is
"RVA22: complete except Zkt; RVA23: incomplete (missing
V, H, plus Zkt)". README Status and Spec versions sections
updated to match, including the by-construction
properties (Ssccptr, Zic64b, Za64rs, Ziccif/Ziccrse/
Ziccamoa/Zicclsm) and the Sstvala tval caveat.

**Tests.** New: mmu Svade — 4 tests (missing A faults
on load and store with PTE untouched; missing D faults
on store but not load; store through a TLB hit with D
clear faults, no walk, PTE unchanged; A+D set accesses
succeed) plus `sv39_ad_bits_not_written_back` (renamed
from `sv39_ad_bits_written_back`, PTE byte-identical
after accesses); csr `hpm_counters_are_storage_with_
shadow_reads` and `counter_enables_reset_and_mask`; cpu
`counter_enable_gating`, `amo_ops_bh_sign_extend`,
`amocas_wd_success_and_failure`,
`amocas_q_pair_and_odd_reg_illegal`; decode
`amo_decode_bh_and_amocas` updated/extended. Test bugs
found and fixed during the run: one AMO test used the
wrong base register (`addi x11, x0, 0x10` should have
been `addi x11, x10, 0x10`), and an intermediate-memory
assertion was wrong (final mem byte is 0x7f after the
swap, not 0x81 after the add). Five mmu and three cpu
test failures during the Svade fixture updates were all
fixture PTEs missing A|D, fixed the same way.

**Verification**

- Full workspace, `cargo test --workspace --no-fail-fast`
  (2026-12-10, Rust 1.100.1): **378 passed, 4 failed** —
  369 before this batch + 9 new tests, and the same 4
  pre-existing missing-hello-ELF failures (2 rv-cli + 2
  rv-devices system tests).
- `cargo test -p rv-core --lib`: **175 passed, 0 failed**
  (166 before + 9 new).
- `cargo test -p rv-devices --lib`: **102 passed, 2
  failed** — the 2 failures are the same pre-existing
  missing-hello-ELF system tests.
- `cargo build -p rv-cli` then
  `./target/debug/rv64-emu --version` exits 0 and prints
  exactly:
  ```
  rv64-emu 0.1.0
  ISA: RV64GC (rv64imafdc) + zba, zbb, zbs, zicbom, zicbop, zicboz, zicond, zicsr, zifencei, zicntr, zfhmin, zfa, zcb, zimop, zcmop, zawrs, zacas, zabha, sstc, ssccptr, sstvecd, sscounterenw, zihpm, sv48, svade, svinval, svnapot, svpbmt, supm, ssnpm
  Privileged spec: 1.12 core, with selected 1.13 features (Sstc, Svnapot, Supm/Ssnpm) (not full privileged 1.13: no H, no Sv57, HPM counters are non-counting storage (Zihpm), Zkt not claimed (hardware timing property))
  SBI: 2.0 as reported by BASE get_spec_version (subset only, not full SBI 2.0, not SBI 3.0)
  SBI implemented: BASE, TIME, DBCN, HSM, IPI, RFNC, legacy putchar/getchar
  SBI not implemented: SRST, SUSP, PMU, NACL, STA, CPPC, and SBI 3.0 (MPXY, SSE, DBTR, FWFT)
  Profiles: RVA22: complete except Zkt (hardware timing property, not claimed); RVA23: incomplete (missing V, H, plus Zkt)
  ```
- `cargo fmt --check`: 37 diffs total, none in the files
  touched here (rustfmt was run on cpu.rs, csr.rs,
  decode.rs, lib.rs, mmu.rs, versions.rs, bus.rs,
  dtb.rs — all fmt-clean). The 37 are pre-existing in
  `sbi.rs` (2), `system.rs` (22), `virtio.rs` (13).
  Down from 44 at Stage 5 because the touched files are
  now clean.
- `cargo clippy -p rv-core -p rv-devices --all-targets`:
  exit 0. Three new warnings this batch introduced were
  fixed, not left: `TlbEntry.pte`/`pte_addr` dead fields
  (fields removed — the TLB no longer needs them under
  Svade), `is_multiple_of` manual implementation in
  `cpu.rs`, OR-pattern ranges and no-effect shifts in
  `decode.rs`. Only the pre-existing warnings remain
  (`mmu.rs` doc list, `bus.rs` collapsible_if, `Clint`
  new_without_default, `system.rs` unused `off` /
  unused_mut).

**Still owed.** Sstvala DTB advertisement pending a
fix/audit of the CSR-caused illegal-instruction `tval`
(currently the CSR address, not the faulting
instruction); existing tests assert the current
behaviour, so changing it needs a deliberate decision.
On-box QEMU boot is the real test for the Svade change
(Linux handles A/D faults; RustOS page-table behaviour
unverified). V and H remain the RVA23 gap, then
RISCOF/differential testing per the authorised order.

## Tier 2 — Stage 2 — RISCOF / riscv-arch-test harness + lockstep differential testing (2026-12-10)

The test-harness stage. The working harness is the riscv-tests
suite under `rv64-emu --system --tohost`; RISCOF and ACT4 files
are set up as far as the sandbox allows, with the limits stated
honestly below. No emulator behaviour changed except to fix bugs
the tests found (listed with failing-test-before/after).

**Harness set up.**

- `tests/differential/run-riscv-tests.sh` (new) — runs
  `rv64*-p-*` from a riscv-tests build under `rv64-emu
  --system --tohost <addr> --max-instructions 10000000`,
  finding the tohost address per ELF with `nm`; reports
  PASS/FAIL/ERROR/SKIP per test and a summary line; exits 1 on
  any fail/error. Skips `*.dump`/`*.o` and `hypervisor-*` (H not
  implemented); `-v-` (Spike) variants are not run (they expect
  Spike's HTIF, not the tohost protocol).
- `crates/rv-devices/src/system.rs` + `bus.rs` — `--tohost`:
  `SystemOutcome::Tohost(u64)`, `SystemEmulator::set_tohost`
  (validates the address lies in RAM), sequential-run polling
  after every hart step; refused with `--parallel`, `--gdb-port`,
  `--snapshot-at`. `crates/rv-cli/src/main.rs` — the `--tohost`
  flag and the result decoding (1 = pass; `(n<<1)|1` = test n
  failed; all-0x539-bits = unhandled exception; else unexpected).
- `crates/rv-cli/src/main.rs` + `crates/rv-devices/src/system.rs`
  — `--sig-dump BEGIN,END,FILE` (new): when a system run ends,
  write the RAM bytes `[BEGIN, END)` to FILE via
  `SystemEmulator::ram_snapshot` (the RISCOF/ACT signature dump;
  a failed dump exits 1). Verified with a probe ELF that writes
  a known 16-byte pattern to RAM and a tohost word: tohost pass
  after 25 instructions, exit 0, dumped bytes byte-exact.
- `tests/differential/diff.py` (new) — lockstep user-mode
  comparison: one ELF under `rv64-emu` and `qemu-riscv64`,
  comparing exit code, stdout, stderr byte for byte. Exit 0
  match, 3 mismatch, 2 QEMU/rv64-emu missing, 1 usage error.
- `tests/differential/fetch-toolchain.sh`,
  `fetch-suites.sh` (new, idempotent) — download the xPack
  GNU RISC-V Embedded GCC 15.2.0-1 and clone riscv-tests (+
  `env` submodule) and riscv-arch-test (branch act4) under
  `$RISKY_SCRATCH` (default `~/workspace/scratch`), build
  riscv-tests (`make -j4 isa`). Nothing under the scratch dir
  is committed.
- `tests/riscof/` (new) — RISCOF DUT plugin `riscof_risky.py`
  (from the `pluginTemplate`), `run-one.sh` (nm + rv64-emu
  `--tohost` + `--sig-dump` per test), `env/link.ld` +
  `env/rvmodel_macros.h`, `risky-rv64imc.yaml` +
  `risky-platform.yaml` (riscv-config), `config.ini`,
  `README.md`. Written, not run end-to-end: upstream
  riscv-arch-test has moved to ACT4 and no longer ships a
  RISCOF-era suite, and Sail is not installed here. The
  bundled riscv-config predates several of risky's extensions
  (Sstc, Svpbmt, Svinval, Sscounterenw, Ssccptr, Sstvecd,
  Svade, Supm, Ssnpm, Zfhmin, Zawrs, misa B bit), so it
  rejects the accurate ISA string — the file is kept accurate
  for a current riscv-config rather than trimmed to fit the
  old checker.
- `tests/act4/` (new) — ACT4 DUT files, the forward path:
  `risky-rv64-m/test_config.yaml`, `rvmodel_macros.h`
  (adapted from the Spike config; tohost halt pass 1 / fail 3,
  NS16550 UART at 0x10000000, CLINT/PLIC addresses matching
  risky's map), `link.ld` (RAM 128 MiB at 0x80000000,
  `.text.rvmodel` after `.data`), `run_cmd.txt` +
  `run-risky.sh` (nm for tohost, then `rv64-emu --system
  --tohost`; ACT4 tests are self-checking, so no `--sig-dump`
  is needed), `risky-rv64-m.yaml` (**DRAFT, NOT VALIDATED** —
  adapted from spike-rv64-max.yaml: 49 extensions kept, 93
  dropped, 159 params kept, 136 dropped; needs the UDB
  toolchain to validate — see its header comment for what is
  verified and what needs audit), `README.md`. No `sail.json`
  is included: it describes the reference model, and Sail
  (`sail_riscv_sim`) is not installed here.
- `crates/rv-linux-user/src/testelf.rs` +
  `tests/corpus.rs` — new `b_prog` (Zba/Zbb/Zbs/Zicond, 36
  results, expectations computed in plain Rust) and
  `zacas_prog` (amocas.d/w/q match + miss, 10 results).
  Toolchain-independent; runs in `cargo test`.

**Suite results (riscv-tests, `rv64*-p-*`, 237 tests).**
180 passed / 57 failed at the first run; 207/30 after Bugs
1–8 and 9–19; **210 passed / 27 failed, 0 errors, 0 skipped**
at the end of this stage. The 27 failures are all expected:
26 unimplemented extensions (Zbc clmul/clmulh/clmulr, Zbkb
brev8/pack/packh/packw, Zbkx xperm4/xperm8, Zknh sha256/512
sig/sum, full Zfh fadd/fclass/fcmp/fcvt/fcvt_w/fdiv/fmadd/
fmin/move — risky implements Zfhmin only) and 1 Sdtrig test
(`rv64mi-p-breakpoint` test 2 — tcontrol/tselect/tdata
CSRs do not exist; implementing Sdtrig is a significant
feature, deferred).

**Bugs the tests found and fixed (failing test before/after).**

- Bug 1 — SBI dispatch swallowed bare-metal guests' ECALLs
  (`system.rs`): SBI dispatch now applies only when the guest
  has no M-mode handler (`mtvec` base == 0). Before:
  `rv64ui-p-add`, `rv64uzba-p-sh1add`, `rv64uzacas-p-amocas_d`
  all failed with tohost 1337. After: they pass.
- Bug 2 — sh1add/sh2add/sh3add operands swapped (`cpu.rs`).
  Before: `rv64uzba-p-sh1add` test 4 (expected 0xd, got 17).
  After: passes.
- Bug 3 — andn/orn/xnor funct7 is 0x20, not 0x40
  (`decode.rs`, `cpu.rs`). Before: `rv64uzbb-p-andn`
  unhandled exception 0x53b. After: passes.
- Bug 4 — B immediate forms with shamt >= 32 rejected
  (`decode.rs`, `cpu.rs`). Before: `rv64uzbs-p-bseti` test 50
  (bseti shamt 63). After: passes.
- Bug 5 — c.lbu expanded to LB, not LBU (`decode.rs`).
  Before: `rv64uzcb-p-zcb` test 2. After: passes.
- Bug 6 — slli.uw wrongly sign-extended (`cpu.rs`). Before:
  `rv64uzba-p-slli_uw` test 6. After: passes.
- Bug 7 — FLI.S table entries 2 and 4 wrong (`cpu.rs`).
  Before: `rv64uzfa-p-fli` tests 4 and 6. After: passes.
  (Indices 28/29 were first "fixed" from a misremembered
  table and reverted — the original 2^15/2^16 were correct.)
- Bug 8 — c.lbu/c.sb 2-bit immediate bit-swapped, and
  c.zext.h/c.zext.w expansions wrong (`decode.rs`). Before:
  `rv64uzcb-p-zcb` tests 3 and 18. After: passes.
- Bug 9 — MPRV not implemented (`mmu.rs`, `cpu.rs`,
  `csr.rs`). Before: `rv64ssvnapot-p-napot` test 1 and
  `rv64si-p-dirty` test 2. After: both pass.
- Bug 10 — mstatus UXL/SXL reset to 0 instead of 2
  (`csr.rs`). Before: `rv64mi-p-csr` and `rv64si-p-csr`
  test 18. After: both pass test 18.
- Bug 11 — CBO decode read the operation from the wrong
  field (`decode.rs`, `cpu.rs`). Before:
  `rv64mzicbo-p-zero` unhandled exception 0x539. After: passes.
- Bug 12 — TVM/TSR not implemented (`cpu.rs`, `csr.rs`).
  Before: `rv64mi-p-illegal` test 2 (`sfence.vma` did not trap
  from S-mode with TVM=1). After: passes. In the same fix,
  CSR illegal-instruction `tval` changed from the CSR number
  to the faulting instruction word — this resolves the Stage 6
  Sstvala caveat for the CSR path (the old tests asserting
  tval == CSR number were updated); Sstvala is still not
  advertised in the DTB, pending a deliberate decision.
- Bug 13 — FMV.D.X wrongly rejected as illegal
  (`decode.rs`, `cpu.rs`). Before: `rv64ud-p-fclass`,
  `rv64ud-p-fcvt`, `rv64ud-p-move`, `rv64uf-p-fclass`
  (0x53b). After: fclass/fcvt pass.
- Bug 14 — FP instructions not gated on mstatus.FS
  (`cpu.rs`). Before: `rv64mi-p-csr` test 13 (`fsw` with FS
  off stored 0.0 instead of being a no-op). After: passes.
  The gate also broke the user-mode emulator (it starts with
  FS off and has no trap-and-enable, so every FP program
  trapped); fixed by starting the `UserEmulator` with FS
  Dirty, matching what Linux presents to a process.
- Bug 15 — FCLASS encoding wrong: rs2 must be 0, funct3
  selects the op (`decode.rs`, `cpu.rs`). Before:
  `rv64ud-p-fclass` / `rv64uf-p-fclass` still failing after
  Bug 13. After: both pass. The corpus f/d programs encoded
  FCLASS with the old rs2=1 form and were corrected here.
- Bug 16 — FCVT.WU/LU of a negative value returned the max,
  spec says 0 (`cpu.rs`). Before: `rv64ud-p-fcvt_w` and
  `rv64uf-p-fcvt_w` test 12. After: both pass. The corpus
  f/d expectations (which had encoded the max) were corrected.
- Bug 17 — FMIN/FMAX with a signaling NaN returned the
  canonical NaN (`cpu.rs`). Before: `rv64ud-p-fmin` and
  `rv64uf-p-fmin` test 20. After: both pass.
- Bug 18 — FCVTMOD.W.D never set NV for out-of-range finite
  values (`cpu.rs`). Before: `rv64uzfa-p-fcvtmod` test 8.
  After: passes (including test 19, which needs NV without
  NX when inexact and out of range).
- Bug 19 — f32/f16 reads ignored NaN-boxing (`cpu.rs`).
  Before: `rv64ud-p-move` test 40. After: passes. The first
  version also made FSW/FSH store the canonical NaN, which
  regressed `rv64ud-p-ldst` test 3 — stores are bit moves
  (raw low bits), only value reads canonicalize; fixed and
  pinned with a unit test.
- Bug 20 — misaligned loads/stores trapped instead of being
  handled in hardware (`mmu.rs`: Zicclsm, RVA22). Before:
  `rv64ui-p-ma_data` failed with unhandled exception 0x539
  at test 1 (`lh` at data+1). After: passes. Sv39Memory now
  handles misaligned loads/stores byte by byte (each byte
  translated separately, so page-crossing accesses work);
  AMO/LR/SC still fault on misaligned (the spec requires
  natural alignment). The user-mode FlatMemory path still
  traps on misaligned — a deliberate, documented split (its
  unit test pins the trap). misa bit B (bit 1) was also
  missing although B is implemented; set in `cpu.rs`
  (misa is now 0x800000000014112f) with the unit test updated.
- EBREAK runner fix (`system.rs`): a guest with its own
  `mtvec` owns the breakpoint. Before: `rv64mi-p-sbreak`
  and `rv64si-p-sbreak` failed. After: both pass.

**Verification.**

- `cargo test -p rv-core --lib`: 186 passed, 0 failed.
- `cargo test -p rv-linux-user`: lib 23 passed, corpus 14
  passed (incl. the new B and Zacas programs), 0 failed.
- `cargo test -p rv-cli --bin rv64-emu`: 7 passed
  (incl. `--tohost` and `--sig-dump` parse tests), 0 failed.
- `cargo test --workspace --no-fail-fast`: **397 passed / 4
  failed** — rv-cli bin 7, differential 7, hello 7, system 3/2,
  rv-core lib 186, rv-devices lib 106/2, rv-linux-user lib 23,
  corpus 14, fuzz 1, GUI 43. The 4 failures are the same
  pre-existing missing-hello.elf failures as every earlier gate
  (the sibling repo `riscv-emulator-android` is not in this
  clone); two of them read the file directly, the other two
  (`system_with_differential_is_a_usage_error`,
  `load_linux_kernel_elf_kernel_gets_sbi_handoff`) fail only
  because the file read comes before the check they exercise.
  The gate caught one real gap first: the GUI's `SystemOutcome`
  match did not cover the new `Tohost` variant (compile error);
  fixed with an unreachable-in-the-GUI arm in
  `crates/rv64-emu-gui/src/emu_thread.rs`.
- `cargo fmt --check`: 37 diffs, all pre-existing
  (`sbi.rs` 2, `system.rs` 22, `virtio.rs` 13 — the same 37 as
  Stage 6). The 27 new diffs this stage introduced in
  `main.rs`, `cpu.rs`, `decode.rs`, `testelf.rs` were fixed with
  `rustfmt` on those four files only.
- `cargo clippy -p rv-core -p rv-devices -p rv-cli
  -p rv-linux-user --all-targets`: 5 warnings remain, all
  pre-existing (`mmu.rs` doc list, `bus.rs` collapsible_if,
  `system.rs` unused `off` / unused_mut, `Clint`
  new_without_default). Five new warnings from this stage were
  fixed, not left: two hex-literal groupings (same values,
  regrouped), `map_or` → `is_none_or` in `set_tohost`,
  `too_many_arguments` on `check_perms` (allowed with a comment
  — the eight parameters are the honest shape of that check).
  Also removed the dead `rv-devices` dependency from
  `rv-linux-user/Cargo.toml` (nothing in the crate used it;
  the manifest warning is gone).
- riscv-tests: 210 passed / 27 failed / 0 errors / 0 skipped.
- `diff.py` on a static hello-world ELF: risky side runs
  (exit 42, expected stdout); QEMU side reports missing.

**Still owed.** QEMU/Spike differential comparison (QEMU
11.1.0, on the host machine — `diff.py` is ready); a full RISCOF
run (needs a pre-ACT4 suite checkout + Sail); ACT4 end-to-end
(needs Sail for expected signatures, the UDB toolchain to
validate the draft UDB config, and a `sail.json` for the
reference model); the ACT4 end-to-end validation step was
blocked in this stage when the fresh riscv-arch-test clone
failed an execution-risk check — processing that clone further
(build/run) needs the user's go-ahead. The 27 riscv-tests
failures are the unimplemented-extension backlog (Zbc, Zbkb,
Zbkx, Zknh, full Zfh) plus Sdtrig. After Stage 2, the
authorised order is: V, then H, then virtio-net + virtio-rng,
then block chaining, then GDB completeness, then PMP, then
JIT as optional backend, then PCI.

## Tier 2 — Stage 3 — Vector (RVV 1.0) (2026-12-10)

RVV 1.0 in the interpreter: VLEN 128, ELEN 64, `vlenb` 16. The
full OP-V surface — integer, FP, loads/stores, reductions,
slides, gathers, masks, widening/narrowing, segment and
strided/indexed access — plus `vsetvli`/`vsetvl`/`vsetivli`,
`mstatus.VS`, the vector CSRs, and snapshot format v2 for the
vector state. V is now advertised: DTB `riscv,isa` is
`rv64imafdcv`, `riscv,isa-extensions` lists `v` and `zvl128b`,
`misa` bit V is set, and `--version` reports RV64GCV with
RVA23 "incomplete (missing H, plus Zkt)". H is still not
implemented and not advertised.

**Design.**

- `crates/rv-core/src/vector.rs` (new) — `VectorState`: 32
  registers as a flat byte array (32 x 16 bytes); element `e`
  of a register group starting at `reg` is at byte offset
  `reg*16 + e*sew_bytes`, which is correct for LMUL >= 1,
  fractional LMUL, widening/narrowing, and segment fields.
  Mask bits live in v0. `parse_vtype` returns vill when the
  vill bit is set, SEW > 64, LMUL is the reserved code, or the
  configuration would give VLMAX 0 (fractional LMUL codes are
  mf2 = 7, mf4 = 6, mf8 = 5 — verified against the assembler,
  not from memory). `vtype` reset is vill: no vector
  instruction may execute until software runs a `vset*`.
- `crates/rv-core/src/csr.rs` — vector CSR addresses
  (vstart 0x008, vxsat 0x009, vxrm 0x00A, vcsr 0x00F, vl
  0xC20, vtype 0xC21, vlenb 0xC22), `mstatus.VS` bits 10:9
  with OFF/INITIAL/CLEAN/DIRTY, `SSTATUS_MASK` extended to
  include VS, `CsrFile::set_vs_dirty()`.
- `crates/rv-core/src/decode.rs` — `Instruction::VSet`,
  `VLoad`, `VStore`, `VOp`; decode arms for opcodes 0x07/0x27
  (vector loads/stores) and 0x57 (config + OP-V). `vsetvl`
  is funct7 0x40, `vsetivli` is funct7 0x60; the vtype
  immediate is masked to 0xff (the vsetivli marker bit sits
  in the reserved vtype bits and is dropped).
- `crates/rv-core/src/cpu.rs` — `Cpu.vec: VectorState`;
  misa V bit in `Cpu::new`; vector CSRs intercepted in
  `execute_csr` (vlenb readable even when VS is Off; every
  other vector CSR traps when VS is Off; vl/vtype/vlenb are
  read-only); vector instructions terminate the inline block
  loop. Execution engine (moved before `mod tests`, which
  clippy requires): `execute_vset`, `execute_vload` /
  `execute_vstore` (unit / strided / indexed / whole-register
  / mask / fault-only-first), `execute_vop` dispatch with
  `execute_vop_int` / `execute_vop_mv` / `execute_vop_fp`,
  plus shared helpers `v_widen_int` and `v_mclass`
  (vmul/vmulhu/vmulhsu/vmulh, vmadd/vnmsub/vmacc/vnmsac).
  Sources are read into temporaries before any destination
  element is written, so a destination overlapping a source
  group cannot corrupt unread elements. Loads/stores go
  through the bus, so misaligned element accesses are handled
  byte by byte (Zicclsm) and translation/faults behave as
  scalar. On a faulting load/store element `i`, `vstart` is
  set to `i` and the trap propagates; fault-only-first
  (`vle8ff.v`) truncates `vl` to `i` instead of trapping
  when `i > 0`. Widening with SEW 64 is illegal (result
  would need 128-bit elements, ELEN is 64). FP vector ops
  are computed in f64 and converted back to the element
  format (double-rounding edge cases accepted for this pass);
  `vfrsqrt7`/`vfrec7` use a 7-bit-mantissa-truncated
  reciprocal estimate in f64. The `f16` type is still
  unstable in this rustc (1.100.1, E0658), so half-precision
  vector FP uses the existing bit-level helpers
  (`f16_to_f32`, `f16_convert_f32`, `f16_is_signaling_nan`).
- `crates/rv-core/src/lib.rs` — `pub mod vector` and
  re-exports of `VectorState`, `parse_vtype`, `make_vtype`,
  `VLEN`/`VLENB`/`ELEN`, vector CSR constants, MSTATUS_VS_*.

**Encodings verified against the assembler, not memory.**
Every implemented mnemonic was assembled with
`riscv-none-elf-as -march=rv64gcv` and the (funct6, funct3)
decoded. The table caught real errors in the first draft:
the M class (multiply / multiply-accumulate / widening)
uses funct3 2 (.vv) and 6 (.vx), not 0/4; vsll is 100101
and vsmul 100111 (not the other way round); vsrl/vsra are
plain shifts and vssrl/vssra are the scaling shifts with
vxrm rounding; vnsrl/vnsra exist only as .wi (funct3 3);
the FMA groups were swapped (vfmadd family uses b*d +/- a,
vfmacc family uses b*a +/- d); vfsgnj takes its sign from
vs1 and magnitude from vs2; vfmv.f.s / vfmv.s.f were
unhandled; vfmerge.vfm (vm 0) had been misrouted to
vfmv.v.f (vm 1); vfwmul 111000 and vfwmsac/vfwnmsac
111110/111111 were missing. Nonexistent mnemonics the
first draft assumed (`vmne`, `vmnxor`, `vfwredsumu`,
`vfround`, `vfrint`, `vwmaccus`) were caught the same way.

**Bugs found by the tests (emulator, not tests).**

- `VectorState::fill_masked_off_ones` filled elements whose
  v0 mask bit was clear even for unmasked operations (vm 1),
  where v0 is irrelevant. With ma 1 and v0 all-zero it
  overwrote every freshly written element with 0xFF. Found
  by the end-to-end probe (vle32/vse32 round trip printed
  0xffffffff). Fixed: the helper takes `vm` and returns early
  when `vm` is true. Regression test
  `vector_unmasked_ma_does_not_clobber`.
- Mask results were written to v0 instead of the destination
  register `vd` (`v_write_mask` had no register parameter).
  Fixed with `VectorState::set_mask_bit_in`.
- `vmerge` (and vadc/vmadc/vsbc/vmsbc) were predicated by v0;
  v0 is the select / carry-in operand there, not a mask, so
  they now write every element.
- The first vtest run failed at check 7 (`vmul.vv`,
  IllegalInstruction) because the funct6/funct3 table was
  wrong (see above) — and the re-run after the fix still
  failed the same way because `run-vtest.sh` only rebuilds
  `rv64-emu` when the binary is missing; the stale binary
  was in use. Rebuilding `rv-cli` fixed it. (The script is
  unchanged; remember to rebuild after touching the CPU.)

**Bugs found in the test programs (not the emulator).**

- The vtest `_start` fell through into `putc`, and `ret`
  jumped to address 0 (InstructionAccessFault, tval 0x0).
  Fixed with `j main` after the prologue.
- `check_mem`/`puthex` called `putc` via `jal`, clobbering
  `ra`, so `ret` looped forever (step budget exhausted).
  Fixed by saving/restoring `ra` on the stack.
- The probe's first `vle32` ran with no prior `vsetvli`,
  so vtype was vill and it correctly trapped
  IllegalInstruction — the emulator was right.
- My hand-computed f16 expectation for 9.0 was wrong
  (0x4900 is 10.0; 9.0 is 0x4880) — in both the unit test
  and vtest check 38. The emulator was right both times.
- The vmulhu unit-test expectation used the unmasked 64-bit
  operand values instead of the 32-bit element values; the
  emulator was right.
- Check 48 (`vfmv.f.s`) trapped IllegalInstruction until
  `_start` also set `mstatus.FS` — FP registers need FS on,
  not just VS.

**Tests.**

- `cargo test -p rv-core --lib`: 210 passed, 0 failed
  (186 baseline + 24 vector tests: 22 in `cpu::tests`,
  2 in `vector::tests`). The vector tests cover vl/vtype
  configuration (vsetvli/vsetivli/vsetvl), VS gating and
  vill, masking, unit/strided/indexed/segment loads and
  stores, FP and integer ops, vstart resume and fault,
  reductions and widening, slides and gathers, merge/move,
  carry ops, M-class multiply/MAC, shifts and narrowing
  (including vsmul RNE rounding), FMA operand roles,
  vfsgnj/vfsgnjn/vfsgnjx, vfmv.f.s/vfmv.s.f, and the
  unmasked-ma regression.
- `tests/differential/vector/vtest.s` (new) + `link.ld` +
  `run-vtest.sh` — a bare-metal riscv-tests-style program
  (tohost pass/fail, '.' per passed check, 'F' + number on
  failure, UART 0x10000000): **51 checks, all passing**
  ("tohost pass after 2623 instructions"). Checks: vsetvli,
  vle32/vse32, vadd/vsub/vadd.vx/vadd.vi, vmul, vand/vor,
  vminu/vmaxu, vsll/vsrl/vsra, vlse32, vluxei32,
  vlseg2e32/vsseg2e32, vfadd/vfmul f32, vmseq + vfirst.m +
  vcpop.m + vmerge, vredsum, vwaddu, vslideup/vslidedown,
  vrgather, vsetivli, vsetvl, vstart resume, vlm/vsm,
  vnsrl.wi, vcompress, vfadd e16, vsetvli e8/mf2 (VLMAX 8),
  vlenb == 16, vmulh, vsmul, vmacc, vmadd, vfmadd, vfsgnj,
  vfmv.f.s/vfmv.s.f, vfmerge.vfm, vfwmul, vfwadd.
- `cargo test --workspace --no-fail-fast`: **422 passed,
  4 failed** (baseline 397 passed / 4 failed; +24 rv-core
  vector tests, +1 snapshot v1-compat test). The 4 failures
  are the same pre-existing missing-hello-ELF failures
  (sibling repo `riscv-emulator-android`, not in this clone).
- `tests/differential/run-riscv-tests.sh` (suite under
  `~/workspace/scratch/riscv-tests/isa`): **210 passed, 27
  failed, 237 run** — identical to the Stage 2 baseline,
  same failure set (unimplemented Zbc/Zbkb/Zbkx/Zknh/full
  Zfh + the breakpoint test). **There are no vector tests
  in riscv-tests** (0 `rv64uv` files); vector coverage here
  is the vtest program above. QEMU lockstep differential
  for V is still owed on the host machine (QEMU is not installed
  in this sandbox); riscv-arch-test ACTs are blocked
  pending maintainer go-ahead on the paused clone.
- `cargo fmt --check`: 15 diffs, all pre-existing, all in
  files this stage did not touch (`sbi.rs` x2,
  `virtio.rs` x13). My files are fmt-clean (the vector
  engine was formatted with rustfmt; the pre-existing
  diffs in `cpu.rs`/`system.rs` were fixed as a side effect
  of formatting those files).
- `cargo clippy -p rv-core -p rv-devices --all-targets`:
  no warnings in the vector code (the engine was moved
  before `mod tests`, OR patterns rewritten as ranges,
  range loops rewritten as iterators, `is_multiple_of`
  used, `#[allow(clippy::too_many_arguments)]` on the
  three dispatch fns, matching the existing style in this
  file). Remaining warnings are the pre-existing ones:
  `mmu.rs` doc list item, `bus.rs` collapsible_if, `clint.rs`
  new_without_default, `system.rs` unused `off` / unused
  `mut`. One new doc warning my snapshot reflow introduced
  (a doc line starting with `+` parses as a Markdown list
  item) was fixed by rewording, not by ignoring it.

**Snapshots — format v2.**

- `crates/rv-devices/src/snapshot.rs` — format version 1
  -> 2. `CpuSnapshot` gains `vregs: [u8; 512]`, `vstart`,
  `vl`, `vtype`, `vxsat`, `vxrm`; encode writes them after
  `decode_calls`, decode reads them when the header version
  is >= 2 and zeroes them (vtype vill) for version 1 files,
  which predate RVV. `peek_header` accepts versions 1..=2.
  `crates/rv-devices/src/system.rs` captures and restores
  them per hart. The round-trip test now asserts the vector
  fields, and a new test
  `version_1_file_decodes_with_vector_state_zeroed` builds
  a v1 file by splicing the 553-byte vector block out of a
  v2 file (using the module's own Reader to find the offset)
  and verifies the decode.

**Advertising (all four together, only now that V works).**

- `crates/rv-devices/src/dtb.rs` — `riscv,isa`
  `rv64imafdcv`; `riscv,isa-extensions` gains `v` and
  `zvl128b`; module docs updated; the test
  `dtb_advertises_implemented_extensions_only` lists them
  and asserts `h` is still not advertised. (Test note: "v"
  is the first list entry, so it is counted with its
  neighbour — `v\0zvl128b\0` — because it also appears as
  the last letter of `rv64imafdcv`.)
- `crates/rv-core/src/versions.rs` — baseline
  `RV64GCV (rv64imafdcv)`, extensions gain `v, zvl128b`,
  RVA23 status is now "incomplete (missing H, plus Zkt)";
  the version-report test asserts V is advertised and H is
  not.
- `README.md` — ISA baseline paragraph gains V, gaps line
  drops "no V", Spec versions section updated the same way.
- `rv64-emu --version` verified: prints
  `ISA: RV64GCV (rv64imafdcv) + v, zvl128b, ...` and
  `Profiles: RVA22: complete except Zkt ...; RVA23:
  incomplete (missing H, plus Zkt)`.

**Not done / still owed.**

- H (hypervisor) is next, per the authorised order; then
  virtio-net + virtio-rng, block chaining, GDB completeness,
  PMP, JIT as optional backend, PCI.
- QEMU lockstep differential for V on the host machine (QEMU
  >= 10, ideally 11.1.0); riscv-arch-test ACT4 end-to-end
  needs maintainer go-ahead on the paused clone.
- On-box QEMU boot of a vector guest (e.g. a Linux kernel
  with V enabled, or the vtest program under QEMU's
  `qemu-system-riscv64 -cpu rv64,v=true`) is the real test
  for the new encodings and DTB — the sandbox has no QEMU.
- Known limitations, recorded here rather than fixed:
  FP vector ops compute in f64 (double-rounding edge
  cases); `vfrsqrt7`/`vfrec7` are estimates, not the
  spec's exact 7-bit tables; the vector implementation is
  interpreter-only (no JIT, no block chaining — that is a
  later stage); `vlm`/`vsm` require vd == v0 and eew 8;
  segment vd must be field-aligned.
- The 4 pre-existing hello-ELF test failures, pushing to
  GitHub (blocked until the collaborator sends credentials after the maintainer
  adds her), and the real-QEMU / real-vmlinux proof are
  still owed, as before. Nothing was pushed or committed.

## Stage 4 — H, hypervisor extension v1.0 (2026-12-10)

**What it is.** HS/VS/VU privilege modes, two-stage address
translation, the h*/vs* CSR set, HFENCE.VVMA/GVMA, HLV/HSV
(including HLVX), virtual interrupts, and illegal/virtual-
instruction trapping for H ops in the wrong mode — the last
RVA23 item, so RVA23 is now complete except Zkt (a hardware
timing property, not claimed). Verified against the ratified
H chapter (docs.riscv.org, 20260120) and the 20240411
privileged spec CSR table, not from memory: two-stage
translation is active only when V=1 (HS-mode uses satp
directly, no G-stage); the G-stage U rule is that a leaf
must have U=1 (privilege is always taken as U at the
G-stage); there is no `htvec` CSR — 0x605 is `htimedelta`,
and HS-mode traps use the S CSRs directly.

**Changes.**

- `crates/rv-core/src/mmu.rs` — two-stage translation:
  `translate()` walks the VS-stage (vsatp when V=1, satp
  otherwise, Bare -> VA is GPA) then the G-stage
  (`translate_gpa`, Sv39x4/Sv48x4, superpages, Svnapot,
  A/D faults as guest-page faults, G-stage permission with
  HS-level MXR, U=1 leaf rule). First-stage faults are
  page faults with tval = VA; G-stage faults are
  guest-page faults (20/21/23) with tval = GPA. Combined
  TLB entries are tagged with first-stage root + hgatp
  root + V bit, use min(first, G) page size, and combined
  dirty = first-stage D AND G-stage D; a Bare first stage
  marks the entry so the TLB hit skips the first-stage
  U/SUM/MXR check (permissions were fully checked at walk
  time). `set_hypervisor_state(hgatp, vsatp, virt, mxr_g)`,
  `set_hlvx(bool)` and `AccessKind::Hlvx` (X required in
  place of R in both stages) support HLVX. New tests: 11
  two-stage tests (translation, hgatp Bare identity,
  HS-mode has no G-stage, first- vs G-stage fault kinds,
  G-stage U rule, GPA width, HFENCE flush, TLB tagging,
  Sv48x4, HLVX permission).
- `crates/rv-core/src/csr.rs` — VS CSRs (vsstatus 0x200,
  vsie 0x204, vstvec 0x205, vsscratch 0x240, vsepc 0x241,
  vscause 0x242, vstval 0x243, vsip 0x244, vstimecmp 0x24d,
  vsatp 0x280) and HS CSRs (hstatus 0x600, hedeleg 0x602,
  hideleg 0x603, hie 0x604, htimedelta 0x605, hcounteren
  0x606, hgeie 0x607, henvcfg 0x60a, htval 0x643, hip 0x644,
  hvip 0x645, htinst 0x64a, hgatp 0x680, hgeip 0xe12),
  plus mtinst 0x34a / mtval2 0x34b and mstatus TW (bit 21).
  vsstatus is independent masked storage; vsie/vsip are
  the VS views of mie/mip (shifted by one); hie/hip are
  the VS+SGEIP slices of mie/mip|hvip; hstatus writable
  mask drops trap-set GVA/SPV/SPVP; hgatp/vsatp WARL
  accept modes 0/8/9 only; mstatus MPV/GVA are trap-set
  read-only; vstimecmp resets to u64::MAX. New tests: 5
  (aliasing, hstatus mask, hgatp/vsatp WARL, MPV/GVA
  read-only, vstimecmp/htimedelta).
- `crates/rv-core/src/decode.rs` — `Hret` (funct12
  0x202), `Hfence { gvma, rs1, rs2 }` (HFENCE.VVMA 0x11,
  HFENCE.GVMA 0x31, HINVAL.VVMA 0x13, HINVAL.GVMA 0x33),
  `Hlv { kind, rd, rs1 }` / `Hsv { kind, rs1, rs2 }`
  (funct3 4, funct7 0x30/0x32/0x34/0x36 loads with rs2
  sub-opcode 0/1/3, 0x31/0x33/0x35/0x37 stores, checked
  before MOP). New test: decode of all of the above plus
  reserved sub-opcodes decoding Illegal and MOP still
  decoding as MOP.
- `crates/rv-core/src/cpu.rs` — `Cpu.virt` and
  `hlv_trap_gva`; three-level trap/interrupt handling
  (VS when V=1 and both medeleg+hedeleg / mideleg+hideleg
  bits set, guest-page faults 20/21/23 and virtual-
  instruction 22 never to VS; HS via medeleg; M otherwise),
  with hstatus SPV/SPVP/GVA, htval/mtval2 = GPA>>2 on
  guest-page faults, htinst/mtinst = 0, mstatus MPV/GVA;
  VS interrupt codes translated to the S codes (2->1,
  6->5, 10->9) in vscause; SRET in VS uses vsstatus/vsepc
  with V staying 1, SRET/HRET in HS set V from
  hstatus.SPV, MRET sets V from mstatus.MPV (MPP=3 keeps
  V=0); ECALL from VS is cause 10; HLV/HSV/HFENCE arms
  with VS -> virtual instruction, U with HU=0 -> illegal,
  GVMA in HS with TVM=1 -> illegal, VTVM/VTSR/VTW gating
  in VS; VS CSR access rules (direct VS/HS CSR addresses
  in VS -> virtual instruction, S CSRs redirect to their
  VS counterparts except senvcfg/scounteren/scontext);
  MPRV uses MPV as the virtualization mode; VSTIP derived
  from vstimecmp vs time + htimedelta; misa gains the H
  bit (1<<7). New tests: 11 (HLV read, HSV write, HLV
  traps in VS/U, U with HU=1, HFENCE privilege rules,
  virtual timer interrupt to VS, trap delegation to VS,
  guest-page fault to HS with htval, SRET/HRET to VS,
  MRET MPV, ECALL-VS, VS CSR access rules).
- `crates/rv-devices/src/snapshot.rs` / `system.rs` —
  snapshot format v3: `CpuSnapshot.virt` saved and
  restored; v1/v2 files still decode (v2 with virt
  false). New test: v2 file decodes with virt false;
  the v1 test was updated (its splice now also removes
  the trailing virt bool).
- `crates/rv-devices/src/dtb.rs`,
  `crates/rv-core/src/versions.rs`, `README.md` — H
  advertised together, only after the tests above
  passed: `riscv,isa` is now `rv64imafdcvh`,
  `riscv,isa-extensions` gains `h`, misa H bit set,
  `--version` prints `RV64GCVH (rv64imafdcvh) + h, v,
  ...` and `Profiles: RVA22: complete except Zkt;
  RVA23: complete except Zkt`.

**Verification (observed, 2026-12-10).**

- `cargo test -p rv-core --lib`: 238 passed, 0 failed
  (was 210 before this stage: +11 mmu, +5 csr, +11 cpu,
  +1 decode).
- `cargo test -p rv-devices --lib`: 108 passed, 2 failed
  (the 2 are the pre-existing missing-hello-ELF failures;
  snapshot tests 11 passed, including the new v2 test).
- `cargo test --workspace --no-fail-fast`: 451 passed,
  4 failed (was 422/4: +29 new tests; the 4 are the same
  pre-existing missing-hello-ELF failures).
- `cargo fmt --check`: 32 diffs, all pre-existing
  (cpu.rs, csr.rs, mmu.rs, sbi.rs, virtio.rs); the 24
  diffs this stage's new code introduced were fixed by
  hand — none remain in the new code.
- `cargo clippy -p rv-core -p rv-devices --all-targets`:
  no new warnings; the only errors under `-D warnings`
  are the pre-existing mmu.rs:363 doc-list-item one.
  One real clippy find from this stage (unused imports
  `CSR_HTIMEDELTA`/`MSTATUS_GVA` in the cpu tests) was
  fixed.
- `./target/debug/rv64-emu --version` verified: prints
  `ISA: RV64GCVH (rv64imafdcvh) + h, v, zvl128b, ...`
  and `Profiles: RVA22: complete except Zkt ...; RVA23:
  complete except Zkt ...`.

**Not done / still owed.**

- `htinst`/`mtinst` are written 0 on traps;
  transformed-instruction reporting (spec 14.1.6.3) is
  not implemented.
- `mideleg` bits 2/6/10 are not forced read-only one and
  `hideleg`/`hip`/`hie` are not masked by `mideleg`
  (medeleg/mideleg are plain storage).
- HRET funct12 0x202 is pattern-derived from SRET 0x102
  / MRET 0x302, not directly verified on the fileformats
  System page.
- `hstateen` CSRs and `henvcfg` beyond plain storage are
  not implemented; `hcounteren` is masked storage only.
- The TLB combined entry caches only the first-stage
  flags, so G-stage permission changes without an hgatp
  root change rely on the guest fencing (HFENCE/SFENCE),
  as with normal TLB staleness.
- QEMU differential is owed on the host machine (no QEMU in
  this sandbox): two-stage boot of a real hypervisor/KVM
  guest, HLV/HSV against QEMU, HFENCE behaviour, and an
  on-box QEMU boot of a guest that reads the new DTB
  (`rv64imafdcvh`, `h` in `riscv,isa-extensions`) — the
  real test for the new encodings and DTB.
- Next, per the authorised order: virtio-net + virtio-rng,
  then block chaining, then GDB completeness, then PMP,
  then JIT as optional backend, then PCI.
- The 4 pre-existing hello-ELF test failures, pushing to
  GitHub (blocked until the collaborator sends credentials after the maintainer
  adds her), and the real-QEMU / real-vmlinux proof are
  still owed, as before. Nothing was pushed or committed.

## Stage 5 — virtio-net (MMIO) + virtio-rng (2026-12-10)

Virtio-net (device 1) and virtio-rng (device 4) on the
existing MMIO virtio framework. Nothing in this stage
changes the ISA, the privileged spec, or the SBI subset
(`versions.rs` untouched).

**Machine model.** Two new slots: net is slot 3
(0x1000_4000, PLIC irq 4), rng is slot 4 (0x1000_5000,
PLIC irq 5); the slot count is now 5
(`VIRTIO_SLOT_COUNT` in `lib.rs`; the bus, DTB, and
snapshot code all derive from it). Both are in the DTB
as `virtio,mmio` nodes. The queue-notify PLIC raise in
`bus.rs` was generalised from `slot < 3` to every slot,
so net/rng completions raise their lines like blk/gpu/
input do.

**Virtio-net.** Two queues (RX 0, TX 1; no control queue
— `VIRTIO_NET_F_CTRL_VQ` is not offered). Features:
MAC + STATUS (bits 5, 16), plus `VERSION_1` in modern
mode; no checksum / TSO / multiqueue offload is claimed.
Config: MAC 52:54:00:12:34:56 (fixed QEMU OUI, same MAC
every boot), status LINK_UP, one queue pair, MTU 1500.
The virtio-net header is 10 bytes legacy, 12 bytes once
the guest negotiates `VERSION_1` (`net_hdr_len()`).
TX strips the header and loops the frame back; RX
delivers a pending frame prefixed with a zeroed header
into a posted writable chain. A frame that does not fit
the posted RX buffers is dropped and counted
(`rx_dropped`), not split.

**Backend — loopback only, and that is the limit.** The
backend is `VirtioNetState::pending_rx`: TX appends,
RX drains. No tap/tun device, no raw socket, no host
interface is ever opened, so the guest cannot reach the
host LAN — there is no bridge to audit. But there is
also no IP connectivity: no DHCP, no DNS, no NAT, no
address assignment. A guest can send and receive frames
to itself (driver-level TX/RX works end to end); it
cannot ping or fetch anything. A userspace-NAT
(SLIRP-like) backend is owed and plugs in at
`pending_rx` — `SharedBus::inject_net_frame` /
`pump_net` are the host-side entry points it would call.
Do not advertise net as working end-to-end until that
backend lands and a guest gets an address.

**Virtio-rng.** One queue (queue 0), no device features
(`VERSION_1` only in modern mode), no config space.
Each submitted chain's writable buffers are filled from
host `/dev/urandom` and completed with the byte count.
There is no `--deterministic` flag in the CLI (checked —
none exists), so production fills are always host
entropy. A test-only seed (`VirtioMmio::set_rng_test_seed`,
xorshift stream, advancing across fills) exists for unit
tests only. On a `/dev/urandom` read failure the fill
falls back to a clock/pid-seeded xorshift rather than
stalling the guest; the fallback is documented in
`fill_random`, not silent.

**Snapshots.** Format version 4 (was 3): 5 virtio slots
(net kind 4, rng kind 5 in the kind encoding) and a
per-slot pending-net-RX-frame list, saved and restored
for the net slot (rng has no state). Version 1–3 files
still decode: 4 slots, slot 3 unused, no pending-frame
field (covered by `version_3_file_decodes_with_four_slots`).
Pending loopback frames survive a snapshot round trip
(covered by the synthetic round trip). The rng test seed
is host-side test config and is not snapshotted.

**Verification**

- Baseline (before this stage, Rust 1.100.1):
  `cargo test --workspace --no-fail-fast` **451 passed,
  4 failed** — the same 4 pre-existing missing-ELF
  failures (2 rv-cli + 2 rv-devices system tests).
- After: `cargo test --workspace --no-fail-fast`
  **459 passed, 4 failed** (same 4). `cargo test -p
  rv-devices --lib`: 116 passed, 2 failed (was 108, 2).
- New tests (8): `net_device_identifies_and_negotiates_features`,
  `rng_device_identifies`, `net_tx_loops_back_to_rx`,
  `net_modern_header_is_12_bytes`,
  `net_injected_frame_is_delivered_and_oversize_is_dropped`,
  `rng_fills_buffers_with_test_seed_and_host_entropy`
  (virtio.rs), `virtio_net_and_rng_notify_raise_plic_irqs`
  (bus.rs: legacy queue programming through MMIO, TX
  loopback into the RX buffer, PLIC irq 4 for net and
  irq 5 for rng), `version_3_file_decodes_with_four_slots`
  (snapshot.rs). The DTB test now also asserts the
  net/rng nodes exist and no slot 5 does.
- `cargo fmt --check`: the touched rv-devices files are
  fmt-clean (rustfmt run on them); remaining diffs are
  pre-existing in rv-core files this stage did not touch
  (cpu.rs, csr.rs, mmu.rs).
- `cargo clippy -p rv-devices --all-targets`: only the
  pre-existing warnings remain (mmu.rs doc list, bus.rs
  collapsible_if, Clint new_without_default, system.rs
  unused `off` and `unused_mut`). No new warnings in the
  files touched here.
- QEMU is not installed in this sandbox, so no guest
  network test was possible here.

**Not done / still owed.**

- Userspace-NAT (SLIRP-like) backend for virtio-net:
  DHCP, ARP, DNS proxy, UDP/TCP NAT via host sockets.
  Until then, net is loopback-only.
- Guest-network testing on the host machine (no QEMU here):
  a Linux guest booting with the new DTB, virtio-net
  driver probing slot 3 (MAC in `ip link`, link up),
  a TX/RX loopback check from inside the guest, and
  virtio-rng feeding `/dev/urandom` / `rngtest` in the
  guest. The on-box QEMU boot is also the real test for
  the new DTB nodes and PLIC irqs 4/5.
- Next, per the authorised order: block chaining, then
  GDB completeness, then PMP, then JIT as optional
  backend, then PCI.
- The 4 pre-existing hello-ELF test failures, pushing to
  GitHub (blocked until the collaborator sends credentials after the maintainer
  adds her), and the real-QEMU / real-vmlinux proof are
  still owed, as before. Nothing was pushed or committed.

## Stage 6 — Block chaining + decoded-block dispatch (2026-12-10)

Interpreter optimisation, before any JIT. The audit confirmed
what the earlier report said: there was no JIT, no
translation-block cache, and no chaining — only the Tier 1
speed work (128-entry software TLB, 1024-entry decode cache,
and the inline block loop retiring up to 32 fall-through
instructions per `step()` call).

**What was implemented.**

- `crates/rv-core/src/mmu.rs`: a decoded-block table
  (`BlockCache`, 256 entries, direct-mapped by block-start
  PC) in both `FlatMemory` and `Sv39Memory`, plus a new
  `MemoryBus::fetch_block` (default: build the block on the
  spot via the shared `build_block` helper; the two
  translating/flat buses override it with the cache). A
  block is up to `BLOCK_INSTRS` = 32 decoded instructions,
  ending after a control transfer (Jal/Jalr/Branch — its
  target is the successor block), a block-terminating
  instruction (CSR write, fence, WFI, return, vector op —
  `is_block_terminator`, which `Cpu::block_terminates` now
  delegates to, so the builder and the CPU cannot drift),
  an ECALL/EBREAK, or an Illegal. A fetch fault part-way
  through a block is reported in `BlockInfo::fault`: the
  CPU executes the fetched prefix first, then takes the
  fault at its PC — a faulting instruction is never skipped.
- `crates/rv-core/src/cpu.rs`: `step_inner` now chains
  blocks when `block_enabled` — fetch a block, execute it
  from the bus's buffer, and on a control transfer jump
  straight to the successor block instead of returning to
  the dispatcher — up to `CHAIN_MAX` = 128 instructions
  per `step()`. A pending interrupt is checked at every
  block boundary, so chaining delays one by at most one
  block. The old single-instruction path is kept verbatim
  as `step_single` for `block_enabled == false`, so
  single-stepping (`step_hart`) and `--trace` still retire
  exactly one instruction per step. `retired_this_step`,
  `instret`, and `cycles` accounting are unchanged in
  meaning (one cycle per attempted instruction).
- Invalidation (the part that has to be right): a block
  entry stores its translation tag (satp/vsatp/hgatp/
  privilege/virt/pmm), the PA of its first and last
  instructions, the bus code generation, and per-page
  code-write epochs for those two pages. A lookup misses
  unless tag, PA, generation, and both epochs all match.
  Epochs are bumped on every store to that physical page,
  through the same paths that invalidate the decode cache
  (`dcache_invalidate_range`, `FlatMemory::store` /
  `write_ram`, AMO/SC); the generation is bumped on
  FENCE.I, SFENCE.VMA, satp / hypervisor-state / PMM
  changes, and snapshot restore (`invalidate_caches`
  flushes the table). A hash collision in the epoch table
  only causes a spurious rebuild, never a stale hit.
  Cross-hart code writes are not invalidated here, exactly
  as the per-hart decode cache is not today.
- `crates/rv-devices/src/system.rs`: one comment updated
  (`step_one` now retires up to CHAIN_MAX, not BLOCK_MAX).
- `README.md`: Speed section updated with the measured
  numbers below.

**Measured speed (same workload before/after, release
build, 100M instructions: 8 addi + bne loop, /tmp
chainbench harness — not a kernel boot, and the loop is
almost all hot code, so a real boot will gain less).**

- Sv39-bare (translation on, decode cache already
  present): baseline (clean worktree at 603fcc4)
  37.74 / 37.05M instr/s -> after 61.60 / 55.87 /
  57.94M instr/s — about 1.5x. Steps fell from
  11,111,112 (9/step) to 781,250 (128/step);
  `decode_calls` stayed 9 in both cases.
- FlatMemory (no decode cache before): baseline
  11.69M instr/s -> after 63.25 / 54.99 / 61.30M
  instr/s — about 5x, most of it the block cache
  replacing per-instruction decode (`decode_calls`
  100,000,008 -> 45). Do not quote the 5x for the
  system bus; the Sv39 number is the honest one.

**Verification (Rust 1.100.1, cargo at
<home>/.cargo/bin).**

- `cargo test -p rv-core --lib`: **245 passed, 0 failed**
  (238 before this stage + 7 new). New tests: chaining
  across a branch to a successor block, chaining across
  a 32-instruction fall-through boundary, chaining
  stopping at a block boundary on a pending interrupt
  (MTIP pending+enabled but not takeable — 32, then 9,
  then 1 retired per step), single-stepping after a
  chained step, code-write invalidation at CPU level
  (a stored `addi x1, x1, 2` over `addi x1, x1, 1` is
  what executes on the second pass), and `fetch_block`
  cache/invalidation tests in mmu.rs for FlatMemory and
  Sv39 (store invalidation, FENCE.I, and an SFENCE.VMA
  remap to a different PA returning the new code).
  Three pre-existing block tests were updated to the new
  semantics (a step now retires up to 128, not 32).
- Full workspace, `cargo test --workspace --no-fail-fast`:
  **466 passed, 4 failed** — the same 4 pre-existing
  missing-hello-ELF failures (2 rv-cli + 2 rv-devices
  system tests, sibling repo
  `riscv-emulator-android/sample/hello/hello.elf`).
  Baseline was 459 passed / 4 failed.
- `cargo fmt --check`: 17 diffs, all pre-existing (in
  cpu.rs/csr.rs/mmu.rs code this stage did not touch);
  the files and lines this stage added are fmt-clean.
- `cargo clippy -p rv-core -p rv-devices --all-targets`:
  rv-core lib has 1 warning (the pre-existing mmu.rs
  doc-list warning); rv-devices has its pre-existing
  warnings only (bus.rs collapsible_if, Clint
  new_without_default, system.rs unused `off` /
  `unused_mut`). Four warnings this stage introduced
  and then fixed: an unused assignment, a
  private-interface return type, an index-only loop
  variable, and a missing `Default` for `BlockCache`.

**Not done / still owed.**

- No JIT: the interpreter is still the only execution
  engine. A JIT (code generation, TB chaining in native
  code, register allocation) is a later, separate stage.
- No kernel-boot speed measurement yet: the numbers
  above are a synthetic loop, not the round-11 kernel
  Tier 1 used, and no real vmlinux exists in this
  sandbox. A boot-time comparison is owed on the host machine (or with a real kernel here when one is available).
- QEMU is not installed in this sandbox, so no guest
  differential check was possible here; the riscv-tests
  differential harness (Stage 2) still covers
  correctness, and it passed as part of the full
  workspace run above.
- Next, per the authorised order: GDB completeness,
  then PMP, then JIT as optional backend, then PCI.
- The 4 pre-existing hello-ELF test failures, pushing
  to GitHub (blocked until the collaborator sends credentials after
  the repository owner adds the collaborator), and the real-QEMU / real-vmlinux proof
  are still owed, as before. Nothing was pushed or
  committed.

## Tier 2 — Stage 7 — GDB completeness: FP/CSR XML, watchpoints, vCont (2026-12-10)

**What changed.**

- **FP + CSR XML (`crates/rv-devices/src/gdb.rs`,
  `crates/rv-devices/src/system.rs`).** The register set
  grew from 66 to **100 registers**: x0–x31, pc, f0–f31,
  fcsr, plus 34 CSRs in `CSR_REGS` order (cycle, time,
  instret, 13 S CSRs, 18 M CSRs; `fflags`/`frm` are not
  separate registers — they are the halves of fcsr, reg
  65; vector and VS/HS CSRs are not exposed in this
  stage). `target.xml` is now an XInclude form pulling
  in `riscv-64bit-cpu.xml`, `riscv-64bit-fpu.xml`, and
  `riscv-64bit-csr.xml`; the CSR file is generated from
  `CSR_REGS` by `csr_xml()`, so the file and the `g`
  layout cannot drift. `qXfer:features:read:` is
  generalised to all four files with proper `m`/`l`
  chunking to the requested length. `qSupported` now
  says `hwbreak+` (was `hwbreak-`). `SystemEmulator`
  reads CSRs via `csrs.read(addr, cycles, instret,
  time_value())` and writes them via `csrs.write`, so
  WARL/read-only rules apply (writing `misa`/`cycle` is
  accepted-but-ignored).
- **Watchpoints (`crates/rv-core/src/mmu.rs`,
  `crates/rv-core/src/cpu.rs`,
  `crates/rv-devices/src/gdb.rs`,
  `crates/rv-devices/src/system.rs`).** New
  `WatchpointKind` (Read/Write/Access), `Watchpoint
  { addr, len, kind }` with overlap `matches()`, and
  `WatchpointHit { addr, kind }` in the bus layer.
  `MemoryBus` gained default (no-op/None) methods
  `set_watchpoints`, `watch_hit`, `clear_watch_hit`,
  `set_watchpoints_enabled`; `FlatMemory` and
  `Sv39Memory` implement them with per-bus state (a hit
  latches only on a successful access, first hit wins).
  Fetches bypass the noting path (FlatMemory
  `fetch_u16`/`fetch_u32` now call `load` directly with
  the old trap-kind remapping preserved; Sv39 fetches
  never called the read path). `Cpu::step()` clears a
  stale hit at the start of each step; the chained block
  loop stops chaining after the instruction that latched
  a hit (pc already points at the next instruction). An
  AMO reports as a read hit (its read is checked first);
  multi-byte/vector accesses report after the
  instruction retires. The GDB stub suppresses
  recording during its own `m`/`M`/`X` accesses.
  Z2 = hardware breakpoint, pc-checked like Z0/Z1 (no
  breakpoint unit in the CPU; the stop GDB sees is
  identical). Z3 = read watchpoint, Z4 = write
  watchpoint, `addr,len` both hex, len 0 or >4096
  refused with `E01`. Stop replies:
  `T05watch:<addr>;thread:<n>;` (write),
  `T05rwatch:<addr>;` (read), `T05awatch:<addr>;`
  (access). `GdbTarget` gained `set_watchpoints` /
  `watch_hit` with default no-op/None implementations;
  `SystemEmulator` implements them (`gdb_set_watchpoints`
  on every hart's bus, `gdb_watch_hit` checking hart 0
  then extras). New `monitor watch` command lists
  installed breakpoints and watchpoints; help text
  updated.
- **vCont (`crates/rv-devices/src/gdb.rs`).** Now
  honours `c:tid`/`s:tid` (GDB thread id = hart + 1,
  out of range → `E01`), `t` is a no-op stop reply
  while already stopped (all-stop mode, not non-stop),
  `r` (range step) → `E01`; plain `c`/`s` also accept
  `:tid` and hex addresses as before.
- `crates/rv-core/src/lib.rs` exports `Watchpoint`,
  `WatchpointHit`, `WatchpointKind` and the CSR
  constants the stub needs (`CSR_MCOUNTINHIBIT`,
  `CSR_SCOUNTEREN`, `CSR_MARCHID`, `CSR_MHARTID`,
  `CSR_MIMPID`, `CSR_MVENDORID`).
- The `FakeTarget` in the gdb tests simulates a guest
  store to 0x1000 on each `step_round` (for Z4) and a
  guest load from 0x1000 on each `step_single` (for Z3).

**Verification (Rust 1.100.1, cargo at
<home>/.cargo/bin).**

- `cargo test -p rv-devices --lib gdb`: **12 passed, 0
  failed** (10 before this stage + 2 new:
  `gdb_xml_features_and_csr_registers`,
  `gdb_watchpoints_stop_with_watch_reason`). The XML
  test covers target.xml XIncludes, each feature file
  served separately, 100 registers in `g`, CSR reg 66
  = cycle, and 100-byte chunking reassembling to the
  whole CSR file. The watchpoint test covers Z2
  accepted (was E01), Z3/Z4 stop reasons
  `T05rwatch`/`T05watch`, and E01 for bad addr, len 0,
  and len > 4096.
- `cargo test -p rv-core --lib`: **251 passed, 0
  failed** (245 before this stage + 6 new: 5 mmu
  watchpoint tests — FlatMemory read/write/access
  hits, Sv39 virtual-address hit, fetch bypass, GDB
  suppression — and 1 cpu test proving a chained step
  stops after the triggering store). One existing test
  (`system::tests::gdb_accessors_read_write_regs_and_memory`)
  was updated: reg 66 is now a valid CSR (cycle) and
  out-of-range is now `GDB_REG_COUNT`; mscratch is CSR
  reg 91.
- `cargo test -p rv-devices --lib`: **118 passed, 2
  failed** — the 2 failures are the pre-existing
  hello-ELF ones.
- Full workspace, `cargo test --workspace
  --no-fail-fast`: **474 passed, 4 failed** — the same
  4 pre-existing missing-hello-ELF failures (2 rv-cli +
  2 rv-devices system tests, sibling repo
  `riscv-emulator-android/sample/hello/hello.elf`).
  Baseline was 466 passed / 4 failed.
- `cargo fmt --check`: 19 diffs, all pre-existing (in
  cpu.rs/csr.rs/mmu.rs code this stage did not touch —
  Stage 1 fetch trap remapping, H-stage walk, import
  ordering); the lines this stage added are fmt-clean.
  Nine diffs this stage introduced (import ordering and
  long lines in lib.rs/gdb.rs/system.rs) were fixed by
  hand; two `manual_saturating_arithmetic` clippy
  warnings in `Watchpoint::matches()` were fixed with
  `saturating_add`.
- `cargo clippy -p rv-core -p rv-devices
  --all-targets`: rv-core lib has 1 warning (the
  pre-existing mmu.rs doc-list warning); rv-devices has
  its pre-existing warnings only (bus.rs collapsible_if,
  Clint new_without_default, system.rs unused `off` /
  `unused_mut`). No warnings from this stage's code.

**Not done / still owed.**

- Non-stop mode, reverse execution, and
  detach-keep-running are NOT implemented and are not
  advertised. `vCont` `r` (range step) is not
  implemented.
- Vector CSRs and VS/HS CSRs are not exposed as GDB
  registers. `fflags`/`frm` are the halves of fcsr, not
  separate registers.
- Watchpoints are address-based only: no length-0 or
  >4096 watchpoints, no conditional watchpoints, and
  multi-byte/vector accesses report after the
  instruction retires rather than at the faulting byte.
- Next, per the authorised order: PMP, then JIT as
  optional backend (interpreter kept), then PCI.
- The 4 pre-existing hello-ELF test failures, pushing
  to GitHub (blocked until the collaborator sends credentials after
  the repository owner adds the collaborator), and the real-QEMU / real-vmlinux proof
  are still owed, as before. Nothing was pushed or
  committed.

## Stage 8 — PMP (Physical Memory Protection) (2026-12-10)

**Audit first.** There was no PMP at all in the tree: a grep
for `pmp` across `crates/`, `README.md`, `DESIGN.md` and
`ROUNDLOG.md` returned only ROUNDLOG mentions of PMP in the
authorised stage order. Nothing was advertised, nothing was
enforced — and no DTB property claims it, because there is
no standard DTB property for PMP.

**What changed.**

- **CSRs (`crates/rv-core/src/csr.rs`).** 16 entries, the
  RV64 even-only layout: `pmpcfg0` (0x3A0, entries 0-7)
  and `pmpcfg2` (0x3A2, entries 8-15); the odd `pmpcfg1` /
  `pmpcfg3` / ... / `pmpcfg15` do not exist, and
  `pmpcfg4-14` / `pmpaddr16-63` read 0 and ignore writes.
  Per-byte WARL mask `0x9f` (L, A bits 4:3, X/W/R; bits
  6:5 reserved, read 0 — the first draft of this stage
  used `0x8f`, which wrongly cleared the NAPOT A bit, and
  a test caught it), the reserved R=0,W=1 combination
  clamped to R=0,W=0, `pmpaddr` masked to 54 bits, locked
  config bytes and locked addresses immutable (a locked
  TOR entry also locks the previous entry's address).
  `mseccfg` (0x747) reads 0 and ignores writes: no
  Smepmp, and none is claimed. New `CsrFile` helpers
  `pmp_cfg_reg`, `pmp_cfg(i)`, `pmp_addr_locked(i)`, and
  `apply_firmware_pmp()` — one unlocked NAPOT RWX entry
  over the whole address space (`pmpcfg0` = 0x1f,
  `pmpaddr0` = 54-bit all-ones).
- **Enforcement (`crates/rv-core/src/mmu.rs`).** New
  `PmpEntry` (`cfg`, `addr`, `OFF`, `mode()`,
  `locked()`, `read()`/`write()`/`exec()`,
  `range(prev_addr)` for OFF/TOR/NA4/NAPOT,
  `permits(kind)`), free functions `pmp_match_range`
  (lowest-numbered matching entry, returns its range)
  and `pmp_entries_from_csrs`, and trait methods
  `MemoryBus::set_pmp` / `set_pmp_enabled` (default
  no-ops). Matching is lowest-numbered-entry-wins; no
  match denies S/U and allows M; a matching unlocked
  entry allows M-mode outright; a matching locked entry
  enforces its permissions on M too. `Sv39Memory` checks
  PMP in `translate()` on every return path (bare /
  M-mode early return, TLB hit, first-stage walk,
  two-stage walk) with fault causes Instruction /
  Load / Store Access Fault and tval = the VA, plus a
  range check in the aligned multi-byte accessors
  (`read_u16`/`u32`/`u64`, `write_u16`/`u32`/`u64`,
  `fetch_u16`/`u32`, `amo`, `lr`, `sc`) so an access
  straddling a region boundary faults instead of
  reading/writing half in and half out. Misaligned
  loads/stores already split byte-by-byte, so each byte
  is translated and checked separately. AMO/LR/SC are
  checked with the store kind, matching their existing
  translation. `FlatMemory` (the user-mode bus) does
  NOT enforce PMP: it has no M-mode firmware to
  configure it, and an all-OFF table would deny every
  U-mode access.
- **Cache invalidation (`crates/rv-core/src/mmu.rs`).**
  `Sv39Memory::set_pmp` marks the table configured and,
  on any change, flushes the TLB and the decode cache
  and bumps the block-table generation — the same
  treatment as a satp change. (The first draft used an
  "any entry non-OFF" fast path; that was wrong, because
  an all-OFF table is a real configuration that denies
  S/U — the flag now tracks "entries pushed at least
  once", and enforcement starts on the first push.)
- **CPU (`crates/rv-core/src/cpu.rs`).** `sync_vm_state`
  and `sync_hlv_state` push the PMP entries into the
  bus on every step, so a PMP CSR write is visible to
  the next access. `execute_csr` traps any access to an
  odd `pmpcfg` CSR (0x3A1, 0x3A3, ..., 0x3AF) as an
  illegal instruction, before the privilege check.
- **Firmware grant (`crates/rv-devices/src/system.rs`).**
  With PMP present, an S/U access with no matching
  entry faults — so the emulator, which IS the M-mode
  firmware, installs the grant before entering S-mode:
  in `apply_start`, in the `load_kernel_elf` handoff,
  and in `reset_cpu` (which `load_binary` and
  `load_elf` both go through). The grant is unlocked,
  so a payload can tighten PMP from M-mode afterwards.
  This mattered immediately: the hello demo drops
  itself to S-mode (`csrw mstatus; mret`) before its
  first SBI call, and without the grant in `reset_cpu`
  its first S-mode fetch faulted. `sync_vm_hart` pushes
  the PMP entries too, and `gdb_read_va` /
  `gdb_write_va` disable PMP enforcement for the
  duration (like the existing watchpoint suppression):
  a debugger access is not a guest access. GDB PA
  access already bypasses the translating bus entirely.
- **Versions / DTB / docs (`crates/rv-core/src/versions.rs`,
  `crates/rv-core/src/lib.rs`,
  `crates/rv-devices/src/dtb.rs`, `README.md`).**
  `versions.rs` gains `PMP_SPEC` (16 entries,
  TOR/NA4/NAPOT, locked entries enforced for M-mode,
  firmware grant at the handoff) and
  `PMP_NOT_IMPLEMENTED` (no Smepmp; PTW PTE reads not
  PMP-checked), both printed by `--version`.
  `lib.rs` exports the PMP constants and
  `pmp_entries_from_csrs` / `pmp_match_range` /
  `PmpEntry` / `PMP_ENTRIES`. The DTB docs note that no
  standard DTB property exists for PMP and none is
  invented — firmware discovers the 16 entries by
  probing the CSRs, exactly as OpenSBI does. README
  gains a PMP paragraph in "Spec versions" and a PMP
  bullet in "Status".

**Verification (observed, 2026-12-10).**

- `cargo test -p rv-core --lib`: **265 passed, 0
  failed** (baseline 251 + 14 new PMP tests: 3 CSR,
  8 MMU, 3 CPU). The new tests cover TOR/NAPOT/NA4
  boundary matching, no-match denies S/U and allows M,
  the firmware grant, R/W/X permissions, lowest-match
  -wins in both directions, locked entries enforced
  for M-mode and unlocked entries bypassed by M-mode,
  straddling 8-byte accesses faulting, a PMP change
  flushing the TLB with no SFENCE, the GDB bypass, the
  CSR round-trip, odd-`pmpcfg` and S-mode `pmpcfg0`
  trapping illegal, an S-mode load faulting without
  the grant, and the same program completing with it.
- Two real bugs found by the tests while writing them,
  both fixed in this stage: the `0x8f` WARL mask
  (above) and the all-OFF fast path (above). A third
  failure wave was the test harnesses, not the code:
  13 `cpu_sv39` / `cpu_hyp` tests failed until those
  helpers installed the firmware grant like the real
  handoff does, and 4 `rv-devices` + 2 GUI tests failed
  until `reset_cpu` did the same — all pass now.
- `cargo test --workspace --no-fail-fast`: **489
  passed, 4 failed** (baseline 474 passed / 4 failed).
  The 4 are the same pre-existing missing-hello-ELF
  failures (2 in `rv-cli` system tests, 2 in
  `rv-devices` lib); the new system test
  `load_linux_kernel_flat_image_installs_firmware_pmp`
  passes, asserting the kernel handoff installs
  `pmpcfg0` = 0x1f, `pmpaddr0` = 54-bit mask.
- `cargo fmt --check`: 17 diffs, all pre-existing
  (cpu.rs 10, csr.rs 3, mmu.rs 4 — in code this stage
  did not touch). The 15 diffs this stage's first
  draft introduced in its own code were fixed by
  hand; none remain in Stage 8 code.
- `cargo clippy -p rv-core --all-targets`: 1 warning,
  pre-existing (mmu.rs doc-list at 982). The 4 new
  warnings this stage's first draft introduced (doc
  list in the PMP module docs, `needless_range_loop`
  in `pmp_entries_from_csrs`, a no-op `0x42 | (0 << 8)`
  in a test) were fixed. `cargo clippy -p rv-devices
  --all-targets`: only the pre-existing warnings
  (bus.rs collapsible_if, Clint new_without_default,
  system.rs unused `off` / `unused_mut`).

**Not done / still owed.**

- Page-table-walk PTE reads are NOT PMP-checked. The
  spec applies PMP to them (effective privilege S);
  this emulator's walker reads PTEs straight from the
  inner bus. Explicit CPU accesses are checked; the
  walker is the gap.
- No Smepmp (`mseccfg` reads 0, no MML/MMWP/RLB).
- No PMP for the `FlatMemory` user-mode bus, by design
  (see above).
- The on-box QEMU / real-vmlinux boot is the real test
  for PMP: the firmware grant plus whatever PMP
  configuration OpenSBI/Linux does on top of it.
- Next, per the authorised order: JIT as optional
  backend (interpreter kept), then PCI.
- The 4 pre-existing hello-ELF test failures, pushing
  to GitHub (blocked until the collaborator sends credentials after
  the repository owner adds the collaborator), and the real-QEMU / real-vmlinux proof
  are still owed, as before. Nothing was pushed or
  committed.

## Tier 2 — Stage 9 — JIT (optional x86-64 backend, interpreter kept) (2026-12-10)

**What it is.** A real, narrow JIT — not a skeleton. A decoded
IR per block (`crates/rv-core/src/ir.rs`: `IrOp` / `IrInstr` /
`IrBlock`, `lower_block()`), lowered from the Stage 6 decoded
blocks, translated to native x86-64 code (`crates/rv-core/src/jit.rs`:
`JitState` / `JitCache` / `JitStats`, an `Emitter` with label
fixups for rel32 jumps, executable memory via `mmap`
`PROT_READ|PROT_WRITE|PROT_EXEC`). No new dependencies —
rv-core stays zero-dependency, no Cranelift/LLVM. Behind the
`jit` Cargo feature (on by default in rv-core) and the runtime
`--jit` flag (off by default, system mode only); Linux x86-64
only, a no-op elsewhere. The interpreter is untouched and is
the fallback for everything the JIT declines.

**What compiles.** Pure-integer RV64IM core blocks only:
Lui/Auipc, Jal/Jalr/Branch (only as a block's last
instruction), OpImm/OpImmW and Op/OpW incl. M (except
MULHSU), with the exact interpreter semantics for the div
edge cases (DIV /0 -> -1, INT64_MIN/-1 -> INT64_MIN, REM /0
-> dividend, REM overflow -> 0, and the W forms sign-extend
their 32-bit result — including DIVUW/REMUW). NOT lowered,
so the whole block runs on the interpreter: loads, stores,
AMOs, CSRs, fences, FP, vector, B/Zicond, ECALL/EBREAK,
traps. A compiled block therefore cannot trap, cannot touch
memory and cannot hit a watchpoint; its only effects are
register writes and its exit pc.

**Invalidation (the safety story).** A cache entry stores the
raw instruction words it was compiled from, and `run_block`
only calls it when the freshly fetched block's raw words
match exactly — a second line of defence under the Stage 6
epoch/generation machinery. A code write, FENCE.I, satp
remap or snapshot restore can never run stale native code;
at worst the block recompiles. The JIT cache is flushed on
snapshot restore (it is derived state, like the TLB and
decode cache, and is not serialized). Native execution is
budget-capped exactly like the interpreter: the compiled
function takes a per-call budget (`CHAIN_MAX - retired`),
checks it at every instruction label, and exits with reason
3 when it runs out, so a guest self-loop (`jal x0, 0`)
cannot spin forever in native code.

**Wiring.** `Cpu.jit_enabled` / `Cpu.jit_cache`;
`SystemEmulator.set_jit()` (mirrors `set_parallel`),
applied to every hart in both the sequential and parallel
runners; `--jit` in the CLI (help, parse, validation —
`--jit` needs `--system` or `--kernel`), `--stats` prints
`jit_compiled` / `jit_hits` / `jit_blocks_run` /
`jit_instrs_run` / `jit_fallbacks` (from `PerfStats`).
Tracing and single-stepping never use the JIT: blocks are
off there, so `step_hart` and the GDB stub are unaffected.
The GUI has no JIT toggle in this stage.

**Bugs found by testing (both real, both fixed).**

- `emit_div` used r10 as the scratch register for the
  INT64_MIN/-1 overflow check — but r10 is the budget
  register. After any DIV/REM, r10 became -1, the budget
  check never fired, and a block ending in a `jal`
  self-loop spun forever in native code. Found by
  disassembling the emitted bytes (`objdump -D -b binary`);
  fixed by using r8 as the div scratch register, with a
  comment in the code so nobody reintroduces it.
- `emit_div32` left the 32-bit result in eax (rax
  zero-extended) with no sign-extension, so DIVW/DIVUW/
  REMW/REMUW returned wrong values whenever bit 31 of the
  result was set. Found by the riscv-tests suite: JIT-only
  failures in rv64um-p-divw/divuw/remw/remuw. Fixed with
  `movsxd` after every `emit_div32`, like the other W ops;
  a unit test (`jit_w_div_sign_extension`) now covers the
  overflow, high-bit unsigned, and div/rem-by-zero cases.

**Verification (observed).**

- `cargo test -p rv-core --lib`: 278 passed, 0 failed
  (265 at Stage 8 + 13 new: 5 IR tests, 5 JIT tests, 3
  cpu.rs differential tests). `cargo test -p rv-core
  --lib --no-default-features`: 274 passed, 0 failed
  (the feature-gated native tests are compiled out; the
  differential tests still pass — with no backend the JIT
  declines and the interpreter runs).
- `cargo test -p rv-cli`: bin 8 passed (incl. the new
  `jit_option_parses_and_needs_system`), differential 7,
  hello 7, system 3 passed / 2 failed (the 2 are the
  pre-existing hello-ELF failures).
- `cargo test --workspace --no-fail-fast`: **503 passed /
  4 failed** (baseline at Stage 8: 489 passed / 4 failed;
  the 4 are the same pre-existing missing-hello-ELF
  failures — 2 in `rv-cli` system tests, 2 in `rv-devices`
  lib). rv-core 278, rv-devices 119, rv-linux-user 23 +
  corpus 14 + fuzz 1, gui 43.
- Differential vs the interpreter, riscv-tests suite
  (`tests/differential/run-riscv-tests.sh`, 237 tests,
  via the CLI): interpreter 208 passed / 28 failed /
  1 error; **JIT 208 passed / 28 failed / 1 error, with
  an identical failure list**. The failures are
  unimplemented Zbc/Zbkb/Zbkx/Zknh/full-Zfh, plus
  rv64mi-p-breakpoint (test 2), rv64ssvnapot-p-napot
  (test 1), and rv64si-p-dirty (step budget exhausted).
  Those three differ from Stage 2's 210/27 (Sdtrig now
  passes; breakpoint/napot/dirty now fail) — they fail
  identically with blocks off (`--trace`), so they are
  pre-existing interpreter semantics issues, not JIT or
  block-chaining regressions; diagnosing them is owed,
  not done here.
- CLI smoke test: the bundled hello ELF (decoded from
  `rv64-emu-gui/assets/hello.elf.b64`) prints the same
  three lines with and without `--jit`; `--jit` without
  `--system`/`--kernel` is a usage error (exit 2);
  `--stats` shows the JIT counters.
- `cargo fmt --check`: clean, 0 diffs (Stage 8 recorded 17
  pre-existing diffs; the later stages' rewrites landed
  fmt-clean, and this stage's files are fmt-clean too).
- `cargo clippy -p rv-core -p rv-devices -p rv-cli
  --all-targets`: only pre-existing warnings remain
  (mmu.rs doc-list at 980, bus.rs collapsible_if, Clint
  new_without_default, system.rs unused `off` /
  unused_mut). Two warnings this stage introduced were
  fixed: a duplicated `#[test]` attribute on the new CLI
  test, and two fmt diffs in the stage's own files
  (main.rs `--jit` indent, cpu.rs `run_block` line).

**Measured speed (observed, synthetic loop only — not a
kernel boot).** `jit_benchmark_synthetic_loop` (the Stage 6
synthetic loop: 8 addi + bne, 200,000 iterations = 1,800,064
instructions, FlatMemory): debug build interp 4.6M instr/s
-> JIT 37.7M (8.13x); release build interp 53.6M -> JIT
294.3M (5.49x). An earlier release run measured 45.8M ->
236.1M (5.15x) — run-to-run variance on this box. The
benchmark asserts both engines retire the same instructions
with the same final state; the loop is almost all hot code,
so a real kernel boot will gain less.

**Not done / still owed.**

- The JIT compiles integer ops only: FP, vector, AMO, CSR,
  B/Zicond, loads/stores and traps all fall back to the
  interpreter. Extending coverage (B ops first — they are
  the most common in compiled code after plain ALU) is the
  obvious next JIT step, with the same differential test
  bar: riscv-tests parity, not just unit tests.
- No Sv39/VM benchmark yet: the numbers above are the
  FlatMemory synthetic loop. A kernel-boot or
  riscv-tests-suite timing under `--jit` is owed.
- No non-x86-64 host backend: on any other host the JIT is
  a silent no-op (by design — the feature gate), but that
  has not been verified by building on another target.
- The three riscv-tests baseline drifts (breakpoint,
  napot, dirty) need diagnosis as interpreter work.
- Page-table-walk PTE reads are still NOT PMP-checked
  (Stage 8 gap), no Smepmp, virtio-net is still loopback
  only — unchanged by this stage.
- Next, per the authorised order: PCI. The 4 pre-existing
  hello-ELF test failures, pushing to GitHub (blocked until
  the collaborator sends credentials after the repository owner adds the collaborator), and the
  real-QEMU / real-vmlinux proof are still owed, as before.
  Nothing was pushed or committed.

## Tier 2 — Stage 10 — PCI / virtio-pci (ECAM host bridge, MSI/MSI-X, virtio-pci net + blk) (2026-12-10)

**What landed**

- Audit first: the repo had no PCI/ECAM/MSI anywhere (only
  MSIP/CLINT hits and one mmu.rs comment); virtio was MMIO
  only, slots at 0x1000_1000 + slot*0x1000. The QEMU `virt`
  machine map was verified against QEMU master source
  (`hw/riscv/virt.c`, `include/hw/riscv/virt.h`, crawled
  2026-12-10): ECAM 0x30000000 size 0x10000000 (256 buses),
  PIO 0x03000000 size 0x10000, MMIO32 0x40000000 size
  0x40000000, high MMIO for RV64 16 GiB at
  `ROUND_UP(DRAM base + RAM size, 16 GiB)`, PCIE_IRQ 0x20
  (32..35), VIRT_IRQCHIP_NUM_SOURCES 96, VIRTIO_IRQ 1..8,
  UART0 IRQ 10. Key conflict found and respected: QEMU's
  32-bit MMIO window 0x40000000 is occupied in this machine
  model by the framebuffer (regs 0x40000000, pixels
  0x40010000), so no PCI BAR uses the low MMIO window — all
  virtio-pci BARs are 64-bit in the high window
  (0x4_0000_0000).
- PLIC widened from 31 to 96 sources (`crates/rv-devices/
  src/plic.rs`): `PLIC_NUM_SOURCES = 96`, `priorities:
  [u32; 96]`, `pending: u128`, `enable: Vec<[u32; 3]>`
  (three enable words per context, word `w` holding sources
  `32*w+1..32*w+32` — bit `b` of word `w` is source
  `32*w+b`, source 0 unused, as on QEMU). Pending reads at
  0x1000/0x1004/0x1008, priorities up to 0x017c, claim
  iterates 1..96, manual `Default` impl (arrays >32 have no
  `Default` derive). A stale PLIC doc line ("Virtio IRQs
  are not yet wired") was wrong — the bus already wires
  them — and is corrected by the code, not just the doc.
- New `crates/rv-devices/src/pci.rs`: `PciHost` (bus 0;
  device 0 host bridge vendor 0x1b36 device 0x0008; device 1
  virtio-net-pci transitional id 0x1001, device 2
  virtio-blk-pci 0x1002; only function 0, only bus 0
  populated, other ECAM reads return 0xffffffff),
  `VirtioPci` wrapping a modern-mode `VirtioMmio`
  (translates virtio-pci common/notify/ISR/device-config
  onto its fields; `process_blk_queue`/`process_net_queues`
  drain its queues). ECAM decode (bus<<20 | dev<<15 |
  func<<12 | offset), BARs (BAR0 64-bit 16 KiB: common
  0x0000, notify 0x1000, ISR 0x2000, device config 0x3000;
  BAR2 64-bit 8 KiB: MSI-X table at 0, PBA at 0x1000), BAR
  size probing (write 0xffffffff -> size mask, 64-bit type
  bits), MSI cap at 0x88 (64-bit + mask capable) and MSI-X
  cap at 0xa0 (table/PBA in BAR2), virtio caps at 0x40
  (common), 0x50 (notify, len 20, multiplier 4), 0x68 (ISR),
  0x78 (device config), ISR read clears
  `interrupt_status`, `interrupt_active()` with MSI/MSI-X
  masking (masked vectors set PBA/MSI pending bits,
  unmasking delivers) and INTx disable (command bit 10).
- Bus wiring (`bus.rs`): `Devices.pci: PciHost`; ECAM and
  PCI BAR reads/writes in `read_u32_mmio_locked` /
  `write_u32_mmio_locked` and byte-wise `read_byte` /
  `write_byte` (RMW on the aligned word); a notify write
  drains that device's queues via `process_pci_virtio`
  and re-syncs its PLIC line; `sync_pci_irqs_locked`
  level-triggers INTx (net -> PLIC 32, blk -> PLIC 33)
  from live device state; `load_disk` loads the same image
  into the PCI blk device too (one disk, two controllers);
  `inject_pci_net_frame` mirrors `inject_net_frame` for
  the PCI net device.
- DTB (`dtb.rs`): `pci@30000000` node (`pci-host-ecam-
  generic`, reg ECAM, bus-range <0 0>, ranges for I/O
  0x03000000 and 64-bit MMIO 0x4_0000_0000 only — not the
  32-bit window — interrupt-map dev 1 INTA -> PLIC 32 and
  dev 2 INTA -> PLIC 33 with mask <0x1800 0 0 7>, no
  `msi-parent`), and PLIC `riscv,ndev` 31 -> 96.
- Snapshots are format version 5 (`snapshot.rs`,
  `system.rs`): PLIC 96 sources (96 priorities, u128
  pending, 3 enable words per context), PCI device
  snapshots appended at the end of the payload, decoder
  still reads versions 1-4 (old 32-source PLIC fields
  zero-expanded; v1/v2/v3 compat tests now build true
  old-layout payloads — 4 slots, old PLIC layout — instead
  of relabelling a current-layout payload). The virtio
  slot encode/decode was factored into shared helpers
  (`encode_virtio_slot` / `decode_virtio_slot`,
  `virtio_slot_snapshot` / `restore_virtio_slot`) used by
  both the MMIO slots and the PCI devices, so the two
  encodings cannot drift apart. A PCI restore with a
  device-count or slot mismatch is a restore error, not
  silently skipped state. `virtio.rs` gained public
  `read_device_config` / `write_device_config` wrappers
  for the PCI transport.
- README Status gained a PCI bullet; the gaps bullet now
  lists "no real MSI delivery (no IMSIC/APLIC)".

**Honest limit — MSI delivery.** This machine has no
AIA/IMSIC/APLIC, so there is no MSI target: MSI/MSI-X are
implemented as registers with masking honoured, but
delivery is via the PLIC INTx line, and the DTB advertises
no `msi-parent`, so Linux will use INTx. Real MSI delivery
is owed pending an IMSIC/APLIC implementation. (AIA itself
was on the never-build list; an IMSIC/APLIC is the
prerequisite, not the full AIA.)

**Verification**

- `cargo test -p rv-devices --lib`: **128 passed, 2
  failed** (the 2 are the pre-existing missing-hello-ELF
  failures). New tests: ECAM enumeration, BAR size probe /
  programming, virtio-pci common-config feature negotiation,
  MSI/MSI-X masking (including the queue-vector assignment
  the masking test needs — with no vector assigned a queue
  completion has nowhere to go), ISR read clears, PCI
  snapshot/restore round-trip (BARs, command, MSI state,
  virtio status; mismatched snapshot is an error),
  bus-level PCI enumeration + BARs through the MMIO path,
  DTB pci node (and no `msi-parent`), PLIC source-32 claim
  through enable word 1, PLIC source-42 enable/priority
  through enable word 1.
- `cargo test --workspace --no-fail-fast`: **512 passed /
  4 failed** (baseline at Stage 9: 503 passed / 4 failed;
  +9 new tests; the 4 are the same pre-existing
  missing-hello-ELF failures: rv-cli system 2, rv-devices
  lib 2). rv-core 278, rv-devices 128, rv-linux-user
  23+14+1, rv-cli 8+7+7+3, gui 43.
- `cargo fmt --check`: clean, 0 diffs.
- `cargo clippy -p rv-core -p rv-devices --all-targets`:
  only pre-existing warnings remain (mmu.rs doc-list at
  980, bus.rs collapsible_if, Clint new_without_default,
  system.rs unused `off` / unused_mut). The new file's
  own warnings were fixed in this stage (hex digit
  grouping on class codes, unused CAP_*/BAR0_* constants
  now used as match patterns / field values, u32->u32
  casts, `idx % 2` -> `is_multiple_of`, a `&mut &mut`
  in the snapshot test) and one pre-existing plic.rs
  `is_multiple_of` was fixed alongside.

**Bugs fixed while wiring PCI in (test bugs, not guest
bugs).** The pre-compaction `pci.rs` tests had three wrong
expectations, found by running them: the MAC low word is
0x1200_5452 not 0x0012_5452 (MAC bytes 52:54:00:12), the
MAC high word is 0x0001_5634 not 0x0000_5634 (the net
device-config status byte after the MAC is 1, LINK_UP),
and the MSI-X masking test never assigned a queue vector
(it now assigns queue 0 -> vector 0 via the common-config
0x18 high half before masking). The plic test for enable
word 1 first used the wrong bit (source 42 is word-1 bit
10, 32+10, not bit 9) and missed the priority write for
source 42.

**Not done / still owed.**

- Guest PCI testing on the host machine (QEMU is not installed
  in this sandbox): Linux enumerating the PCI bridge,
  virtio-net-pci and virtio-blk-pci, INTx interrupts 32/33,
  and a blk read through the PCI device. The local tests
  prove enumeration, BAR programming, feature negotiation,
  masking and queue draining through the bus; they do not
  prove a real guest driver binds.
- Real MSI delivery (needs IMSIC/APLIC — not built here).
- The three riscv-tests baseline drifts from Stage 9
  (rv64mi-p-breakpoint, rv64ssvnapot-p-napot,
  rv64si-p-dirty) still need diagnosis as interpreter
  semantics work, not JIT work.
- PMP PTE-walk check (page-table-walk PTE reads are still
  NOT PMP-checked), no Smepmp, virtio-net is still loopback
  only (PCI net shares that backend), JIT B-op coverage is
  still owed.
- The 4 pre-existing hello-ELF test failures, and the
  real-QEMU / real-vmlinux proof, are still owed, as before.
- This was the last authorised stage. The maintainer said on
  2026-12-09: "Wait for PCI to finish, then push
  everything" — so the push of all the local risky stages
  together is now unblocked from the PCI side. Nothing was
  pushed or committed in this stage.

## Linux boot stall investigation — __delay / calibrate_delay (2026-12-10)

On-box symptom (the host machine, release build of 950a87e): Linux
7.4.0-rc6 (`.../riscvlinux/linux/arch/riscv/boot/Image`,
`--disk .../riscvlinux/riscv_rootfs.img`,
`--bootargs "console=ttyS0 root=/dev/vda rw"`) exhausts its
step budget at pc `0xffffffff80c53a6c` (`__delay`+0x1e per
System.map) with zero kernel console output — interpreter
(2B instructions) and `--jit` (500M) alike. Same stall family
as the old known `__delay` stall at `0xffffffff80c02f5c`.

What was checked, in the code (no emulator bug found):

- The Sstc path end to end, in the shape Linux uses it: a
  future `stimecmp` deadline (rdtime + 1000) armed by an
  S-mode guest that enables `sie.STIE` + `sstatus.SIE` and
  spins in a `j .` loop. Two new regression tests in
  `crates/rv-devices/src/system.rs`, both passing:
  `sstc_future_deadline_tick_preempts_a_calibrate_like_loop`
  (Bare mode) and
  `sstc_tick_preempts_a_calibrate_like_loop_under_sv48`
  (Sv48 on, `stvec` a kernel-style VA
  `0xffffffff80000100` resolved through a 4-level Sv48 tree
  built in the test, 2 MB superpage leaves, A|D set). The
  tick is taken, the handler counts and re-arms, `scause`
  is the supervisor timer interrupt (5). CLINT mtimecmp
  stays MAX in both, so the tick can only come from Sstc.
- The pieces behind it, read not assumed: `mtime` is the
  busiest hart's retired steps (`bus.rs:467` `mtime`,
  `:490` `note_steps`, called with `retired_this_step` in
  `system.rs:428` `step_one`, so blocks and JIT advance time
  by the retired count, not by 1); `time_value()`
  (`cpu.rs:271`) reads that shared mtime; STIP is derived
  (`cpu.rs:910` `effective_mip`, `stimecmp <= time`) and
  OR'd with the stored mip bit, so the runner's
  level-driven STIP (`system.rs:639` `refresh_interrupts`,
  `timer_pending` = mtime >= mtimecmp) and the derived
  Sstc bit cannot mask each other; `check_interrupts`
  (`cpu.rs:1244`) takes delegated STIP from S-mode when
  `sstatus.SIE` is set, and `take_interrupt` (`cpu.rs:1117`)
  targets S when `mideleg` bit 5 is set (the OpenSBI-style
  handoff, `apply_handoff_delegation`, 0x222, applied by
  `load_linux_kernel` for both ELF vmlinux and flat Image,
  `system.rs:1093`/`1155`, S-mode + DTB in a1). SBI TIME
  `set_timer` (`sbi.rs:150`) writes both mtimecmp and
  stimecmp and clears STIP, so the SBI and Sstc paths agree
  on the deadline.
- The console silence is expected, not a second bug: the
  DTB `chosen` node (`dtb.rs:211`) has no `stdout-path`,
  so there is no earlycon; printks before the 8250 driver
  registers (which happens after `calibrate_delay`, in
  driver init) are buffered, not printed. DTB verified:
  `riscv,isa` `rv64imafdcvh`, `riscv,isa-extensions`
  includes `sstc`, `timebase-frequency` 10,000,000, UART
  `serial@10000000` ns16550a IRQ 10.
- Three failures on the way were the probe guest's own
  hand-encoded words, not the emulator (kept in the test
  comments so nobody re-learns them): `lui t0, 0x80000`
  sign-extends to `0xffffffff80000000` on RV64; the
  hand-written `auipc` word `0x2b7` is actually LUI
  (AUIPC is `0x297`); `sstatus` 0x100 is SPP, not SIE
  (SIE is 0x2). All guest words in the new tests are the
  `riscv-none-elf-as -march=rv64gc` outputs
  (`/tmp/sstc_guest.s`, `/tmp/sstc_sv48.s`).

Most likely cause (not proven — no vmlinux in this
sandbox, and the stall could not be reproduced here):
the stall is NOT in risky's timer machinery — every
timer path Linux can take (Sstc direct, SBI TIME via
CLINT) is proven to deliver a tick through the run loop,
in Bare and Sv48, interpreter path. What is still open
is whether this Image + rootfs boots anywhere at all:
the QEMU control boot of the same Image + disk was
asked for and never answered. If QEMU stalls too, it is
the kernel or rootfs, not risky; if QEMU boots, the
difference must be in something only the real kernel
exercises (a device interaction — virtio-blk/disk or
UART probe — past `calibrate_delay`, or a guest state
the synthetic guests do not reproduce).

On-box experiment to run next (the host machine, in order):

1. QEMU control boot, same files and args:
   `qemu-system-riscv64 -machine virt -cpu rv64 -m 128M
   -kernel /media/<user>/1TB/Workspace/riscvlinux/linux/arch/riscv/boot/Image
   -append "console=ttyS0 root=/dev/vda rw"
   -drive file=/media/<user>/1TB/Workspace/riscvlinux/riscv_rootfs.img,format=raw,if=virtio
   -nographic` — boots to a prompt, or stalls the same
   way? That one answer splits kernel/rootfs from risky.
2. If QEMU boots and risky still stalls: a GDB-stub
   session on risky (`--gdb-port 1234`, then from gdb:
   `info registers time stimecmp`, `print $mip`,
   `print $sie`, `print $sstatus`, `print $satp`) taken
   while it sits in `__delay`, to see whether a deadline
   is armed and STIP is pending-but-untaken, or no
   deadline was ever programmed.
3. If QEMU stalls too: the kernel/rootfs side — try
   the known-good RustOS kernel under risky, or a
   different rootfs / bootargs (`root=/dev/vda` vs the
   actual partition), before touching risky again.

**Verification.** `cargo test -p rv-core --lib`: 278
passed, 0 failed. `cargo test -p rv-devices --lib`:
130 passed, 2 failed (the same 2 pre-existing
missing-hello.elf failures). Full workspace: 514
passed, 4 failed (baseline 512/4 — the +2 are the new
tests; the 4 are the known hello.elf false positives).
`cargo fmt --check` clean. `cargo clippy -p rv-devices
--all-targets -- -D warnings` still fails on a
pre-existing doc nit in untouched code:
`clippy::doc-lazy-continuation` at
`crates/rv-core/src/mmu.rs:980` (a list-continuation
line in a doc comment, `atomic with respect to other
harts' stores.`); left unfixed, out of scope for this
investigation. Nothing pushed or committed.

## Linux boot stall investigation, follow-up — QEMU boots, risky stalls (2026-12-10)

Decisive new fact (on-box report, 2026-12-10): the same Image +
`riscv_rootfs.img`, same bootargs, 128M, 1 hart, **boots
in QEMU to a `UCanLinux login:` prompt, root login
works, fast**. The previous entry's "most likely outside
risky" conclusion is therefore wrong and is withdrawn:
the stall is risky-side. The QEMU log's key line is
`[0.024672] Calibrating delay loop (skipped), value
calculated using timer frequency.. 20.00 BogoMIPS
(lpj=40000)` — in QEMU calibration is SKIPPED because
`lpj_fine` is preset (`riscv_timebase / HZ` =
10,000,000 / 250 = 40000). In risky the kernel is
spinning in `__delay`, i.e. it is running the full
`calibrate_delay` doubling loop, which only exits when
a jiffy passes. Other QEMU log facts that bound the
difference: OpenSBI v1.6, SBI 2.0, hart ISA
`rv64imafdch` + sstc,zicntr,zihpm,zicboz,zicbom,sdtrig,
svadu (svadu, NOT svade; no B, no V, no Zicond);
`riscv-timer: Timer interrupt in S-mode is available via
sstc extension`; PLIC mapped 96 interrupts (same as
risky); PCI host bridge 30000000, virtio-blk-pci
`[1af4:1001]`, vda 1048576 blocks (537 MB); goldfish_rtc
101000 registered as rtc0 (risky has no RTC device);
memory 62152K/131072K available (128M, same as risky).

New tests this round, in `crates/rv-devices/src/system.rs`
(hand-encoded guest, no assembler in this sandbox; every
word was verified against the repo's own decoder first —
two first drafts were wrong, `addi t3, t3, -1` and
`bnez t3, -4`, and were caught that way):
`calibrate_delay_converge_exits_on_sstc_ticks` (Bare)
and `calibrate_delay_converge_exits_on_sstc_ticks_jit`
(same guest under the optional JIT). They run
`init/calibrate.c`'s doubling phase verbatim in an
S-mode guest — lpj = 1<<12, `__delay(lpj)` (a counted
`addi`/`bnez` loop, not the `j .` spinner the earlier
tests used), break when the jiffies counter changes —
with stimecmp armed one jiffy (40000 ticks) ahead and a
handler that re-arms `stimecmp = rdtime + 40000` and
bumps jiffies, preserving t0-t3 on the stack with
sd/ld (sw/lw would sign-extend the 64-bit RAM pointer
`0x80000200` to `0xffffffff80000200` on restore — that
was the first failure of this test, a guest bug, not an
emulator bug; the fault tval proved it). Both pass: the
converge loop exits, lpj in range, jiffies >= 1. So the
Sstc tick IS delivered and taken inside a counted
`__delay` loop in block mode and under the JIT — neither
engine starves interrupts in the shape Linux runs.

What this rules in and out (ranked):

1. **lpj_fine not set in risky's boot (most likely,
   unproven).** Linux sets `lpj_fine = riscv_timebase /
   HZ` in `time_init()` (`arch/riscv/kernel/time.c`),
   reading `timebase-frequency` from the `/cpus` DTB
   node; `calibrate_delay()` skips the loop when
   `lpj_fine` is set. Risky's DTB has what that needs
   (`dtb.rs:224-227`: `/cpus` node,
   `timebase-frequency` 10,000,000; `cpu@0` compatible
   `"riscv"`), so if `time_init` runs, calibration
   should skip in risky exactly as in QEMU. The kernel
   being in `__delay` therefore means either
   `time_init` did not run / did not set `lpj_fine`
   for a risky-specific reason, or the `__delay` is not
   `calibrate_delay_converge` at all. Only a live
   session on the real vmlinux can tell which.
2. **Cut off mid-calibration, not stuck forever.**
   The doubling loop's total iterations if jiffies never
   advance sum to ~2^31; at the 2B-instruction budget
   the interpreter is around the `__delay(2^29)` round,
   the 500M-instruction JIT run around
   `__delay(2^27)`. "Stuck forever" and "cut off
   mid-calibration" are the same observation while
   jiffies are frozen, since the loop only exits on a
   jiffy or on `loops_per_jiffy` overflowing to 0. A
   longer budget (e.g. 8B instructions) would
   distinguish them — but only by burning time; the
   GDB session below settles it directly.
3. **A different `__delay` caller.** Not just
   `calibrate_delay`: an early delay loop waiting on a
   device (virtio-blk read of the rootfs, PLIC, UART,
   a cache/TLB operation) would show the same pc. PCI
   enumeration cannot be the caller — it runs in driver
   init, after `calibrate_delay` — but a post-calibration
   `__delay` caller could involve PCI/virtio. The
   return address in the GDB session identifies the
   caller; `info symbol` on it is the first thing to
   read.
4. **Too-fast clock breaking the arithmetic
   (unlikely).** mtime advances 1 tick per retired
   instruction and the timebase is 10 MHz, so at JIT
   speed time runs ~30x fast. A too-fast clock makes
   `calibrate_delay_direct` measure a LARGE
   `loops_per_jiffy` (it counts loop iterations per
   jiffy), not a tiny one, and the doubling loop's
   exit depends only on a jiffy passing, not on the
   rate — so a fast clock cannot freeze it. A deadline
   armed in the past is also handled: the Sstc tick is
   level-derived (`stimecmp <= time`), so a past
   deadline is pending immediately, not lost.
5. **virtio-blk / multi-GB disk (deprioritised).**
   The stalled boot uses `riscv_rootfs.img` (537 MB,
   same size QEMU mounts as vda), not the >4 GB
   Debian image that OOMs risky's whole-disk-in-RAM
   load. RustOS boots prove virtio-blk works in risky
   (hello.txt read, selftest write/read). A virtio
   queue that never completes would stall in a
   different place (a virtio wait, not `__delay`)
   unless the kernel is polling it through a delay
   loop — again, the return address decides.
6. **No RTC / no AIA-IMSIC (unlikely).** QEMU's log
   shows goldfish_rtc registered as rtc0; risky has
   no RTC device. Nothing in the early boot path
   (`time_init` → `calibrate_delay`) reads an RTC —
   the riscv-timer is a clocksource driven by the
   `time` CSR — so a missing RTC cannot cause the
   `__delay` spin. AIA/IMSIC is likewise not on the
   path to `calibrate_delay`; Linux does not wait on
   MSI machinery before the timer is up.

On-box experiment to run next (the host machine, exact
commands — paste them; do not retype from memory):

```
cd /media/<user>/1TB/Workspace/risky-riscv-emulator
./target/release/rv64-emu --kernel --gdb-port 1234 \
  --bootargs "console=ttyS0 root=/dev/vda rw" \
  --disk /media/<user>/1TB/Workspace/riscvlinux/riscv_rootfs.img \
  --max-instructions 2000000000 \
  /media/<user>/1TB/Workspace/riscvlinux/linux/arch/riscv/boot/Image
```

In a second terminal, same box:

```
cd /media/<user>/1TB/Workspace/riscvlinux/linux
riscv64-linux-gnu-gdb -q vmlinux
(gdb) target remote :1234
(gdb) info registers pc ra sp
(gdb) info symbol $ra
(gdb) info symbol $pc
(gdb) print $time
(gdb) print $stimecmp
(gdb) print $mip
(gdb) print $sie
(gdb) print $sstatus
(gdb) print $satp
(gdb) print $mideleg
(gdb) print $medeleg
(gdb) print loops_per_jiffy
(gdb) print lpj_fine
(gdb) print preset_lpj
(gdb) print jiffies
(gdb) print riscv_timebase
(gdb) continue
```

How to read the answers:

- `info symbol $ra` says whether the `__delay` caller
  is `calibrate_delay_converge` (hypothesis 1/2) or
  something else (hypothesis 3). If it is not
  calibrate, stop here and report the symbol — the
  rest of this list is about a different bug.
- `lpj_fine` == 40000 and `loops_per_jiffy` == 40000
  means calibration was skipped and the `__delay`
  is NOT calibrate_delay (contradiction with the
  caller — report both). `lpj_fine` == 0 means
  `time_init` never set it (hypothesis 1): check
  `riscv_timebase` — 0 means the DTB read failed or
  `time_init` never ran; 10000000 means the DTB read
  worked but `lpj_fine` was not assigned, which
  points at the Linux 7.4 `time_init` path itself.
- `time` vs `stimecmp`: `stimecmp` far in the future
  with `mip` STIP clear means no deadline is armed
  (the tick was never programmed — check `sie` STIE
  and `sstatus` SIE: if either is 0, interrupts were
  never enabled for the tick). `stimecmp <= time`
  with STIP set in `mip` but the handler never
  entered means the interrupt is pending but not
  taken (check `sstatus` SIE and `mideleg` bit 5).
- `satp` tells whether the MMU is on (Sv39) when the
  stall happens; `jiffies` advancing between two
  `print jiffies` runs (with a `continue` + Ctrl-C
  between them) proves ticks are landing and the
  doubling loop is just slow (hypothesis 2).

**Verification.** New tests
`calibrate_delay_converge_exits_on_sstc_ticks` and
`..._jit` both pass in `cargo test -p rv-devices
--lib`. Full workspace: **516 passed, 4 failed**
(baseline 514/4 — the +2 are the new tests; the 4
are the known hello.elf false positives, 2 in
rv-devices lib and 2 in rv-cli system tests).
`cargo fmt --check` clean. `cargo clippy
-p rv-devices --all-targets -- -D warnings` still
fails only on the pre-existing doc nit in untouched
code: `clippy::doc-lazy-continuation` at
`crates/rv-core/src/mmu.rs:980`; left unfixed, out
of scope for this investigation. Nothing pushed or
committed; local only, HEAD still 950a87e.

## GDB stub: unknown packets must get an empty reply, not E01 (2026-12-10)

On-box, gdb-multiarch connecting to `--gdb-port 1234`
failed at once: `Remote replied unexpectedly to
'vMustReplyEmpty': E01`, and the client disconnected
(`guest failed: GDB client disconnected at pc
0x80200000 after 0 steps`). Per the remote protocol an
unrecognised packet gets an empty reply (`$#00`, "not
supported"), not `E01` — and gdb-multiarch probes that
with `vMustReplyEmpty` as one of its first packets.

The stub's dispatch (`crates/rv-devices/src/gdb.rs`,
`handle_query`) already answered unknown `q*`/`Q*`
with an empty reply, but anything else fell through
to a final `reply("E01")` — so `vMustReplyEmpty` (and
any unknown `v*`/`j*` packet, e.g.
`jGetLoadedDynamicLibrariesInfos`) got `E01`. Fixed:
the fall-through now returns an empty reply, with an
explicit `vMustReplyEmpty` branch documenting the
observed failure. `E01` is unchanged where it means
a real failure of a recognised packet (bad register
number, failed memory read/write, unknown Z type,
unimplemented `vCont` action) — those branches still
answer `E01` explicitly.

Checked the rest of the connect sequence: `qSupported`,
`QStartNoAckMode` (+ the `!` acknowledgement),
`qfThreadInfo`/`qsThreadInfo`, `qXfer:features:read:*`
(target.xml + the three feature files), `vCont?`,
`qSymbol::`, `qOffsets`, `Hg`/`Hc`/`T`/`?`/`g` are
all already handled; `qTStatus`/`qC`/`qAttached` and
`QNonStop`/`QAgent` fall through to the (now empty)
reply like any other unknown packet. The `(No
debugging symbols found in vmlinux)` on the on-box
gdb is expected — the vmlinux is stripped — not a
stub bug.

**Verification.** New test
`unknown_packets_get_empty_reply_not_e01` in gdb.rs:
`vMustReplyEmpty`, `qFoo`,
`jGetLoadedDynamicLibrariesInfos`, `vAttach;1` all
get `""`, while `p64`, `m9000,4`, `Z9,1000,4`,
`vCont;r` still get `E01`. Full workspace: **517
passed, 4 failed** (baseline 516/4 — the +1 is the
new test; the 4 are the known hello.elf false
positives). `cargo fmt --check` clean. `cargo clippy
-p rv-devices --all-targets -- -D warnings` still
fails only on the pre-existing doc nit in untouched
code (`clippy::doc-lazy-continuation` at
`crates/rv-core/src/mmu.rs:980`). No real gdb in
this sandbox, so no end-to-end gdb-multiarch check
here — the unit test drives the same framing/ack
exchange over a real TCP socket. Nothing pushed or
committed; local only, HEAD still 950a87e.

## GDB stub: qXfer offsets/lengths are hex, not decimal (2026-12-10)

On-box, after the `vMustReplyEmpty` fix, gdb-multiarch
got one step further and then failed loading the target
description:

```
warning: while parsing target description: not well-formed (invalid token)
warning: while parsing target description (at line 5): Parsing "riscv-64bit-cpu.xml" failed
warning: Could not load XML target description; ignoring
Remote 'g' packet reply is too long (expected 264 bytes, got 800 bytes)
```

Root cause: the `qXfer:features:read:` handler in
`crates/rv-devices/src/gdb.rs` parsed the offset and
length with `str::parse` — decimal — but the remote
protocol sends them in HEX. gdb asks for its usual
0x1000-byte chunk (`...:0,1000`); the stub read that
as 1000 bytes, and the next offset `3e8` (1000 in hex)
did not parse as decimal at all and fell back to 0.
So gdb reassembled the first 1000 bytes twice and the
file parsed as malformed XML. With the description
unloaded gdb fell back to its default 33-register set
(33 x 8 = 264 bytes) while the stub's `g` reply
correctly sends all 100 registers (800 bytes) — the
`g` error was a consequence, not a second bug, and
the `g` layout is unchanged at 100 registers.

Ruled out with evidence, not guesses: the three XML
consts are well-formed (checked with a real parser,
Python xml.etree, during development), the DOCTYPE
lines and the XInclude `href` form are the standard
ones, `csr_xml()` output is well-formed, and the
`m`/`l` chunk prefixes and the past-the-end `l` reply
already follow the protocol. Only the chunked
delivery was broken — and only for files over 1000
bytes (target.xml at 302 bytes always fitted in one
chunk, which is why it parsed and the first
`xi:include` at line 5 was where the failure showed).

Fix: the handler now parses offset and length with
`usize::from_str_radix(s, 16)`, and the end is
computed with `saturating_add` so a huge hex length
cannot overflow the addition. The earlier test that
fetched `csr.xml:0,100` / `100,4096` still passes —
under hex those are 0x100-byte chunks — but its
comment now says so explicitly.

**Verification.** Two new tests in gdb.rs:
`qxfer_hex_offsets_reassemble_all_feature_files`
fetches all four files the way gdb does (hex offsets,
0x1000 and 0x100 chunk sizes, following `m` replies)
and compares byte-for-byte with the originals — it
failed before the fix with a visibly scrambled
reassembly of target.xml (repeated prefixes) and
passes after; `gdb_feature_xml_is_well_formed_and_
regnums_contiguous` checks all four documents with a
stack-based well-formedness check, the XInclude hrefs
in target.xml, and that regnums are contiguous
0..=32 cpu, 33..=65 fpu, 66..=99 csr. Full workspace:
**519 passed, 4 failed** (baseline 517/4 — the +2
are the new tests; the 4 are the known hello.elf
false positives). `cargo fmt --check` clean. `cargo
clippy -p rv-devices --all-targets -- -D warnings`
still fails only on the pre-existing doc nit in
untouched code (`clippy::doc-lazy-continuation` at
`crates/rv-core/src/mmu.rs:980`). No real gdb in
this sandbox, so no end-to-end gdb-multiarch check
here — the unit tests drive the real handler over a
TCP socket. Nothing pushed or committed; local only,
HEAD still 950a87e.

## 2026-12-10 — GDB `m`/`M`/`X` lengths are hex, not decimal (on-box `dump memory` failure)

**Symptom.** On the host machine, after the qXfer and fcsr fixes, gdb-multiarch
connected and `x/16gx $sp` worked, but `dump memory /tmp/logbuf.bin
0xffffffff81c5dbe8 0xffffffff81c7dbe8` (the 128KB printk log buffer, to read
the panic message) failed at once: `Cannot access memory at address
0xffffffff81c5dbe8`.

**Root cause.** The `m`/`M`/`X` packet handlers in
`crates/rv-devices/src/gdb.rs` parsed the length with decimal
`str::parse`, but the GDB remote protocol sends it in hex — the same bug
family as the qXfer offsets fixed just before. With `PacketSize=4096`,
gdb asks for 0x1000-byte chunks; the stub read "1000" as decimal 1000 and
returned short, and gdb's re-request of the remainder (0xc18) did not
parse at all (hex letter) and got `E01`. The `x/16gx` read only worked by
accident: its remainders (0x30, 0x12, 6) are all decimal-parseable, so
gdb's re-request loop converged. All earlier tests used single-digit
lengths ("m1000,4"), where hex and decimal coincide, so the bug never
showed.

**Fix.** `m`, `M`, and `X` handlers now parse the length with
`usize::from_str_radix(len, 16)`. The `monitor phys` length is untouched
— that one is human-typed, decimal by its own usage text. New assertions
in the memory test: `m1010,10` returns 16 bytes, `m1010,c` 12 bytes,
`m1010,ff` 255 bytes, and an `M1010,10:` write with a hex length reads
back correctly.

**Verification.** rv-devices lib **135 passed / 2 failed** (the 2 are the
known hello.elf false positives); `cargo fmt --check -p rv-devices`
clean. Not yet on the host machine — patched in place there next, then the
`dump memory` retry reads the panic message out of `__log_buf`.

## Stage 4 — virtio-snd (MMIO) (2026-12-10)

Virtio-sound (device 25) on the existing MMIO virtio
framework, with a sink backend and a WAV-dump backend.
Nothing in this stage changes the ISA, the privileged
spec, or the SBI subset (`versions.rs` untouched). No
guest driver exists (RustOS has none) — this round is
the device + backends + gates only.

**Machine model.** One new slot: sound is slot 5
(0x1000_6000, PLIC irq 6); the slot count is now 6
(`VIRTIO_SLOT_COUNT` in `lib.rs`; the bus, DTB, and
snapshot code all derive from it). It is in the DTB
as a `virtio,mmio` node. Slot 4 is virtio-rng, not
free — the brief's slot-4 assignment was corrected
against `bus.rs`/`dtb.rs` before building. Four
queues: control (0), event (1), TX/PCM-out (2),
RX/PCM-in (3); `VirtioMmio::new_mode` builds 4
queues for Sound and 2 for everything else. Config
is 16 bytes (jacks 1, streams 1, chmaps 1, controls
0), matching current QEMU.

**Device.** Fixed topology: 1 output jack (connected),
1 output PCM stream (id 0, 1–2 channels, formats
S8/U8/S16/U16/S24_3/U24_3/S32/U32/FLOAT, rates
8 kHz–192 kHz), 1 output chmap (FL/FR). Implemented
control requests: R_JACK_INFO, R_PCM_INFO,
R_PCM_SET_PARAMS, R_PCM_PREPARE, R_PCM_START,
R_PCM_STOP, R_PCM_RELEASE, R_CHMAP_INFO. Stubbed
with S_NOT_SUPP (documented in the code): R_JACK_REMAP
(the jack is fixed) and R_CTL_* (no VIRTIO_SND_F_CTLS,
controls = 0); unknown codes also get S_NOT_SUPP.
Stream lifecycle: Idle →(SET_PARAMS)→ ParamsSet
→(PREPARE)→ Prepared →(START)→ Started →(STOP)→
Prepared; RELEASE from any state → Idle (params
cleared, WAV finalised). SET_PARAMS on a Started
stream is S_BAD_MSG; unsupported format/rate/channels
is S_NOT_SUPP; period > buffer or zero sizes is
S_BAD_MSG. TX only consumes on a Started stream
(otherwise S_IO_ERR, counted in `tx_dropped`); whole
frames only, trailing partial frame dropped. Used
length is 8 (`virtio_snd_pcm_status`: status +
latency 0). Each period boundary crossed enqueues
VIRTIO_SND_EVT_PCM_PERIOD_ELAPSED (data = stream id)
on the event queue. Completions raise PLIC irq 6
through the same path as the other virtio devices.
The RX queue is never completed: no input stream is
advertised, so no capture buffers are ever posted.

**Backends.** `SoundBackend::Sink` (default) counts
frames/bytes and drops the data; `SoundBackend::Wav(path)`
writes guest PCM to a .wav file, created lazily at the
first TX data, with a 44-byte RIFF header patched after
every append so the file is always valid, finalised on
RELEASE, and re-created/truncated if the stream params
change. CLI: `--sound-backend sink | wav:<path>`
(rejected at parse time otherwise; conflicts with
`--snapshot-load`). Reset keeps the backend, the WAV
writer, and the counters (host-side config, like the
net MAC/backend) and drops the streams. A real
PipeWire/PulseAudio backend would be a third
`SoundBackend` variant holding a stream opened at
START, fed from the TX drain where the WAV backend
appends, and closed at RELEASE; the device side is
unchanged. That belongs on the host machine, not the
sandbox; sink stays the default. See README.md.

**Snapshots.** Format bumped v6 → v7: `decode_virtio_slot`
rejects any slot whose queue count is not exactly 2,
and virtio-snd has 4 queues, so the version had to
move. v1–v6 files still decode (a v6 file restored
here leaves the sound slot at live defaults: Idle,
sink). Per-slot sound state is saved: backend + WAV
path, stream params/state/counters. WAV samples are
NOT in the file (path only, like the blk disk image);
restore reopens the file in append mode and resumes
from its size, truncating + writing a fresh header if
the stored header params mismatch, and degrades to
Sink on reopen failure. Pending period events are not
snapshotted (at most one period late after restore).

**Verification.** `cargo test --workspace`: **557
passed, 0 failed** (rv-cli 10, differential 7,
hello 7, system 5, rv-core 278, rv-devices 156,
rv-linux-user 23, corpus 14, fuzz 1, gui 56). The
brief's baseline was 529; this diff adds 12 tests
(all in rv-devices: 9 virtio-snd, 1 bus PLIC irq 6,
2 snapshot), and the remaining +16 is in crates this
stage did not touch — the baseline count was taken
on a different test-binary set, not a code change.
`cargo clippy --workspace --all-targets` exits 0
with 8 warnings, all pre-existing and none in new
code: doc list item `mmu.rs:980`, collapsible-if
`bus.rs:1606`, Clint Default `clint.rs:41`,
collapsible-into-match `pci.rs:810`, large enum
variant `emu_thread.rs:260`, unused `off`
`system.rs:3388`, unused `mut` `system.rs:3614`,
`manual_is_multiple_of` `host_ram.rs:71` (in
untouched code; not in the brief's list of 7).
`cargo fmt --check` clean except the one
pre-existing diff (`system.rs:2789` double blank
line). RustOS round-11 gate kernel boots to the
`rustos> ` prompt with the new device present
(`~/workspace/boot-rustos-stage4.log`): ping
10.0.2.2 in 4 ms, `init: supervising 4 services`,
zero FAULT lines; the first 62 log lines are
byte-identical to the rebase-gate boot. Exit 124 is
the documented step-budget-exhausted code
(`main.rs`: 124 on an exhausted step budget).

**Not done / still owed.** No guest driver (none
exists for RustOS); no capture backend (no input
stream advertised); no real audio backend in the
sandbox (PipeWire/PulseAudio attach is documented
only); no on-box proof that a guest driver sees the
device — that needs a driver first. Nothing pushed;
local only.

## Virtio-gpu scanout ordering fixes (2026-12-12)

The maintainer had never seen the Display pane show anything, so the
path was treated as broken until proven. The standard
create→attach→set-scanout→transfer→flush sequence already
worked (existing `gpu_2d_create_scanout_transfer` test),
but three other guest sequences silently produced a black
frame, each fixed with a regression test that failed
before and passes after (`crates/rv-devices/src/virtio.rs`):

- Page-flip: a guest that transfers into the back buffer
  and then SET_SCANOUTs it got a zeroed frame —
  SET_SCANOUT now presents the resource's current pixels
  (refreshed from backing), honours the rect origin, and
  resource 0 disables the scanout.
- Flush-only redraw: RESOURCE_FLUSH was a no-op; it now
  refreshes the resource from its backing and presents
  the flushed rect, so in-place redraw + flush reaches
  the scanout without a fresh transfer.
- Fences: responses zeroed the fence flag/id; they now
  echo flag, fence_id and ctx_id (spec §5.7.6), so a
  guest fence can actually signal.
- The cursor queue (queue 1) never completed commands;
  it now drains with zero used length.

Headless end-to-end proof in the GUI crate
(`guest_gpu_scanout_reaches_display_pane_screenshot`):
MMIO guest drive → scanout → emu-thread frame → Display
pane screenshot PPM, pixels asserted. Verification:
`cargo test -p rv-devices --lib` 176 passed / 2 failed
(same known hello.elf false positives);
`cargo test -p rv64-emu-gui` 163 passed / 0 failed; fmt
clean; clippy only pre-existing warnings in untouched
code. Wayland visual proof still owed on the host machine.
Local only, uncommitted, on top of `8f6376e`. See the GUI
ROUNDLOG entry of the same date for the accompanying
default-bootargs (`console=ttyS0 console=hvc0`) and
Display-attached-at-startup changes.

## JIT + diff vs interpreter (2026-12-12)

The project chose "Diff vs interpreter first" — an explicit
change to her GUI mockup spec, which labelled the third
Engine option "JIT + diff vs QEMU". QEMU diff is
deferred; this harness diffs the JIT against risky's own
interpreter, which is kept as oracle. Local only,
uncommitted, on top of `702f462`; pushes require maintainer approval
after the report.

Harness (`rv-core`): per-instruction lockstep. In diff
mode the native budget is forced to 1; each JIT-compiled
instruction runs natively from a snapshotted GPR/PC
state, the pre-state is restored, the same decoded
instruction is shadow-executed through the interpreter,
and exit PC + all 32 GPRs are compared. FPRs/CSRs are
not compared because lowered RV64IM ALU/control cannot
write them. Coverage is honest: only JIT-lowered
instructions (Lui/Auipc, block-final Jal/Jalr/Branch,
core OpImm/OpImmW/Op/OpW) are checked. A block
containing any load/store/AMO/CSR/fence/FP/vector/
B/Zicond/ECALL/EBREAK/trap op falls back whole-block to
the interpreter in both engines, cannot diverge, and is
unchecked and uncounted. So this catches JIT bugs —
including the never-ruled-out class where JIT integer
ops built the poisoned `0x89abcdef…` pointer in the
Linux `shmem_init` panic — but not bugs shared with the
interpreter or in fallback ops. Plain JIT/interpreter
paths are unchanged when diff is off (one flag check).
Diff mode runs at interpreter speed or slower.

First divergence stops the guest cleanly with the
divergent instruction uncommitted (registers/PC restored
to pre-instruction state, CPU halted at that PC,
`instret` excludes it, checked count includes it). The
report carries engine mode, hart, step count, checked
count before it, PC, raw encoding (expanded 32-bit form
for compressed), length, decoded instruction, JIT vs
interpreter exit PCs, native retired count, interpreter
outcome, and each differing register as
`xN (abi) JIT=… interpreter=…` (or "registers agree" for
a PC/outcome-only divergence). A test-only fault hook
XORs a mask into a native GPR result before comparison;
the fault-injection test proves catch/stop/report.
Agreement tests: core 100-iteration addi/add/mul/bne
loop checks every native instruction (>300 checked,
checked == instret); fallback-block test checks exactly
4 of 9 retired; system test checks exactly 152
(2 setup + 50×3), halt fallback unchecked, trace+diff
refused, reload clears the count.

System layer: `ExecutionEngine::{Interpreter,Jit,JitDiff}`
replaces the `jit: bool`; `SystemOutcome::JitDiffDiverged`
carries the boxed report; `PerfStats` gains
`jit_diff_checked` + first divergence across harts.
Sequential and parallel runners share the outcome
mapping, so parallel diff checks per hart and the first
divergence stops the run. Debug exact stepping and GDB
sessions disable/refuse diff rather than running
unchecked; trace+diff is refused. Checked count/report
are since-load session evidence: cleared by load/reset/
snapshot-restore, preserved across engine switches,
secondary-hart start, and non-retentive resume; not
serialized in snapshots.

CLI: `--jit-diff` (implies JIT; `--system`/`--kernel`/
`--snapshot-load` only; Linux x86-64 only, refused
elsewhere; refuses `--trace` and `--gdb-port`). On
divergence it prints the report plus the
stopped/not-committed message and checked count, honors
`--dump-regs`, and exits 70. `--stats` adds
`jit_diff_checked`. Help text states coverage and speed
honesty.

GUI: Engine is now the mockup's 3-option dropdown
(Interpreter / JIT / JIT + diff) in the toolbar and
Hardware → Harts, replacing the toggle buttons, live on
a loaded system guest. Config persists as `jit-diff`;
old `interpreter`/`jit` configs still load. Effective-
engine notes stay honest for user mode, armed debug
stops, GDB sessions, nothing loaded, and hosts with no
native backend (interpreter executes, nothing checked).
The Performance differential card is live: checked count
+ "in sync", `DIVERGED` + last report, "not checking"
when configured but not effective, or "off". Selecting
JIT + diff notes interpreter-speed-or-slower and
fallback-unchecked. See the GUI ROUNDLOG entry.

Verification (sandbox): `cargo test -p rv-core`
281 passed / 0 failed (was 278; +3 diff tests);
`cargo test -p rv-devices --lib` 177 passed / 2 failed
(was 176/2; same known hello.elf false positives);
`cargo test -p rv64-emu-gui` 170 passed / 0 failed
(was 168/0; +config round-trip, +diff-card states);
`cargo test -p rv-cli` unit 11/0, differential 7/0,
hello 7/0, system 3 passed / 2 failed (same hello.elf
false positives). Builds of `rv-cli` + `rv64-emu-gui`
clean, `cargo fmt --check` clean, clippy on touched
crates shows only pre-existing warnings in untouched
code (mmu doc list, bus collapsible-if, Clint Default,
two system.rs test lints). No ISA/DTB/versions changes.

Not done / owed: on-box verification on the host machine
after maintainer approval of the push and a maintainer pulls/builds —
Wayland dropdown visual, a real guest (RustOS/Linux) in
JIT + diff with the checked count growing, Performance
card behaviour, and using diff mode in the Linux
poisoned-pointer investigation to rule JIT integer ops
in or out (fallback/shared bugs remain possible).
Nothing pushed, nothing committed.

## riscv-tests drifts diagnosed: MPRV fetch privilege (2026-12-12)

The maintainer picked the three riscv-tests drifts recorded at the JIT
stage (208 passed / 28 failed / 1 error vs Stage 2's
210/27/0). Diagnosis: only two were drifts, with one root
cause; the third never moved.

- `rv64ssvnapot-p-napot` (test 1) and `rv64si-p-dirty`
  (step budget exhausted) — regression in
  `Cpu::sync_vm_state` (`crates/rv-core/src/cpu.rs`): it
  pushed the MPRV *effective data* privilege as the bus's
  fetch privilege. With MPRV=1/MPP=S, M-mode instruction
  fetch was translated through satp as S-mode, so code that
  is not identity-mapped faulted on every fetch and the
  guest crawled through its trap handler (dirty burned the
  whole step budget; napot failed its first check). Spec:
  MPRV affects loads/stores only, never fetch. Fix: push
  the current privilege for fetch; the MPRV data privilege
  is still pushed separately via `set_data_privilege`.
  Introduced after Stage 2, in the stages that rewrote
  `sync_vm_state` (H/PMP era); the snapshot history does
  not isolate the exact stage. Regression test
  `mprv_fetch_stays_bare_while_data_translates` covers the
  napot shape (MPRV load through Sv39, bare fetch after)
  and the dirty shape (store through a D=0 leaf faults
  cause 15); it fails before (instruction page fault at
  the code page) and passes after. Bare-metal repro
  programs built with clang reproduced both failures
  before the fix (step-budget crawl) and pass after.
- `rv64mi-p-breakpoint` (test 2) — not a drift: identical
  expected failure to Stage 2. Sdtrig is not implemented
  or advertised; the JIT-stage note "Sdtrig now passes"
  was a miscount (breakpoint *is* the Sdtrig test; the
  arithmetic 210/27/0 -> 208/28/1 is exactly napot
  pass->fail plus dirty pass->error). One honesty fix
  landed anyway: the trigger CSRs (tselect/tdata1/tdata2/
  tdata3/tinfo/tcontrol, 0x7A0-0x7A5) used to fall through
  to plain CSR storage, so a write read back verbatim and
  probing software believed a trigger existed that could
  never fire. They now trap illegal, like other
  non-existent CSRs; regression test
  `sdtrig_csrs_do_not_exist`. Implementing Sdtrig remains
  deferred, as recorded at Stage 2.

Verification (sandbox): `cargo test -p rv-core --lib`
283 passed / 0 failed (was 281/0; +2 regression tests,
both verified failing without the fixes);
`cargo test -p rv-devices --lib` 177 passed / 2 failed
(same known hello.elf false positives);
`cargo test -p rv64-emu-gui` 170 passed / 0 failed;
`cargo fmt --check -p rv-core` clean; clippy on rv-core
shows only the pre-existing mmu doc-list warning. The
full riscv-tests suite was NOT re-run here: the built
suite and toolchain live under `~/workspace/scratch`,
which was out of bounds for this task, so the expected
return to 210 passed / 27 failed / 0 errors is inferred
from the repro programs and unit tests, not observed.
Re-running `tests/differential/run-riscv-tests.sh` to
confirm the counts is still owed. No ISA/DTB/versions
changes (Sdtrig remains unadvertised). Nothing pushed,
nothing committed.

## PMP page-table-walk check + Smepmp (2026-12-12)

Stage 1 of the chosen project order (PMP walk check + Smepmp,
then JIT B-op coverage, then ACT4). Closes the gap recorded
since the PMP stage: page-table-walk PTE reads were not
PMP-checked, and there was no Smepmp.

**What landed**

- PTE reads PMP-checked: every PTE fetch in `mmu.rs` goes
  through `read_pte`, which now checks the 8-byte PTE as an
  S-mode load before reading it (privileged spec §3.7:
  "PMP checks are also applied to page-table accesses for
  virtual-address translation, for which the effective
  privilege mode is S"; §4.3.2: a PTE access violating a
  PMP check raises an access exception corresponding to the
  original access type). The one funnel covers first-stage
  walks, G-stage walks, and the host-PA read of a VS-stage
  PTE; callers remap the fault to the original access kind
  and faulting VA (G-stage PTE failure: access fault, not
  guest-page fault — PMP failure is a physical access
  failure, treated like the existing physical PTE-read
  failure path). The GDB bypass (`set_pmp_enabled(false)`)
  suppresses it like every PMP check. The firmware grant
  covers all of RAM, so normal guests (Linux/RustOS page
  tables in RAM) are unaffected.
- Smepmp `mseccfg` (0x747): MML/MMWP/RLB per spec.
  MML/MMWP sticky until reset; RLB locks to 0 once any
  entry (including OFF) has L=1, and RLB=1 makes locked
  entries editable; rule 4b (MML=1, RLB=0: writes creating
  M-executable rules LRWX 1001/1010/1011/1101 are ignored);
  rule 4c (MML=1: M fetch from a no-match region denied
  even with MMWP=0); MMWP flips the M no-match default to
  denied; MML replaces the permission rule with the spec
  truth table (M-only / S/U-only / Shared-Region rules, no
  M bypass). `mseccfg` resets 0 = legacy rules exactly, so
  guests that never touch it see no change. `mseccfgh`
  (0x757, RV32-only) traps illegal. `mseccfg.USEED` reads 0
  (no Zkr). `smepmp` added to the DTB `riscv,isa-extensions`
  and `--version`; README/versions updated.
- One behaviour change beyond Smepmp: `pmpcfg` RW=01 is now
  stored raw instead of clamped to R=0,W=0. RW=01 is
  reserved while MML=0 but must be storable for Smepmp
  Shared-Regions; with MML=0 the permission check applies
  the bits literally. Affects only reserved-encoding
  writes.
- `set_pmp` now pushes `mseccfg` alongside the entries; an
  mseccfg change flushes TLB/decode/block caches like an
  entry change. Snapshot format unchanged (mseccfg rides in
  the serialized CSR array).

**Tests**: 9 new — PTE denial first-stage (load/store/fetch
kinds, tval=VA, R-vs-W table grant proves it is a load
check, MPRV shape) and two-stage (G-table denial, VS-table
host-PA denial, data-PA denial); full 16-encoding MML
matrix x M/S/U x load/store/fetch; no-match defaults for
MML/MMWP combinations; mseccfg-change TLB flush; CSR-side
sticky bits/WARL, RLB lockout, RLB editable locked entries,
rule 4b rejection matrix. One existing CPU test updated:
`pmp_s_mode_load_faults_without_grant` now grants the page
tables too (without a table grant the first fetch faults
on its PTE read — the new correct behaviour).

Verification (sandbox): `cargo test -p rv-core --lib` 292
passed / 0 failed (was 283/0); `cargo test -p rv-devices
--lib` 177 passed / 2 failed (same known hello.elf false
positives); `cargo test -p rv64-emu-gui` 170 passed / 0
failed; full workspace shows only the 4 known hello.elf
failures. `cargo fmt --check` clean; clippy on rv-core /
rv-devices shows only pre-existing warnings, none in
touched code. Real riscv-tests suite re-run
(`run-riscv-tests.sh`, suite + xPack toolchain from
scratch): 210 passed / 27 failed / 0 errors maintained —
the 27 are exactly the known unimplemented set (Sdtrig,
Zbc, Zbkb, Zbkx, full Zfh, Zknh); `rv64mi-p-pmpaddr`
passes.

Known limits / owed: no Zkr (USEED reads 0); PMP
granularity is 4 bytes (NA4 supported, no coarser grain);
a guest that sets MML without reconfiguring PMP first
denies itself (the unlocked firmware grant becomes
S/U-only) — software's responsibility, as on real
hardware. On-box proof owed: Linux/RustOS boot unchanged
after pull (page tables under the firmware grant), and a
guest exercising mseccfg (e.g. OpenSBI with Smepmp) if
The maintainer wants one. Nothing pushed, nothing committed by the
worker; left ready to push.

## JIT B-op coverage (2026-12-12)

Stage 2 of the chosen project order (PMP/Smepmp, then JIT B-op
coverage, then ACT4). The JIT previously compiled RV64IM
core only; every B/Zicond op fell back whole-block to the
interpreter and was therefore also unchecked by JIT + diff.

**What landed**

- IR eligibility (`ir.rs`) now mirrors the decoder exactly
  for B/Zicond: OP-IMM BSETI/BCLRI/BINVI/BEXTI, RORI,
  CLZ/CTZ/CPOP, SEXT.B/SEXT.H, ORC.B, REV8; OP-IMM-32
  CLZW/CTZW/CPOPW, RORIW (SLLI.UW already compiled); OP
  SH1/2/3ADD, MIN/MINU/MAX/MAXU, CZERO.EQZ/NEZ,
  BSET/BCLR/BEXT/BINV, ROL/ROR, ANDN/ORN/XNOR; OP-32
  ADD.UW, ZEXT.H, SH1/2/3ADD.UW, ROLW/RORW. That is every
  B/Zicond integer op the interpreter implements; nothing
  in the set still falls back. MULHSU still falls back
  (not B; no single native form), as do loads/stores/AMO/
  CSR/FP/vector/traps.
- Code generation (`jit.rs`) uses only baseline x86-64 —
  the JIT does no host-feature detection, so no emitted
  instruction may need ABM/BMI/POPCNT. CLZ/CTZ are BSR/BSF
  with an explicit zero branch (LZCNT/TZCNT would decode
  as BSR/BSF on hosts without ABM/BMI1, with the wrong
  zero result); CPOP/CPOPW are SWAR sequences; ORC.B is a
  multiply trick; MIN/MAX/CZERO are CMOV; rotates and bit
  ops use baseline ROL/ROR/shift forms. W forms keep the
  sign-extension rules (ADD.UW/SH*.UW add full 64-bit rs2
  with no truncation).
- Coverage descriptions updated everywhere they were
  stale: README (JIT, JIT + diff, gaps), CLI `--jit-diff`
  help, `ExecutionEngine` docs, GUI Performance pane docs
  and GUI README. No ISA/DTB/versions changes — B was
  already advertised; this is engine coverage only.

**Tests**

- New `jit_b_zicond_ops_match_spec` (jit.rs): every op
  above run natively one instruction at a time against
  the spec formula, over edge operands (zero, sign
  extremes, shift amounts 0/1/31/32/63/64/65/127/-1,
  bit 63, W forms with dirty upper bits, CLZ/CTZ/CPOP of
  zero). `run_block` returning `Some` is asserted, so a
  silent fallback would fail the test.
- New `jit_diff_checks_b_zicond_ops` (cpu.rs): a 47-op
  B/Zicond program (plus setup and jal block separators)
  in JIT + diff mode checks 50 of 51 retired instructions
  — everything except the final ebreak — proving the ops
  are compiled and differentially checked, not falling
  back. IR eligibility test updated
  (`lower_accepts_b_ops_and_rejects_mulhsu`).
- Verification (sandbox): `cargo test -p rv-core --lib`
  294 passed / 0 failed (was 292/0); `cargo test
  -p rv-devices --lib` 177/2 (known hello.elf false
  positives); `cargo test -p rv64-emu-gui` 170/0.
  `cargo fmt --check` clean; clippy on touched crates
  shows only the pre-existing warnings in untouched code.
  Real riscv-tests suite re-run: 210 passed / 27 failed /
  0 errors maintained (27 = known unimplemented set).
  Extra evidence: the 42 rv64uzba/uzbb/uzbs/uzicond suite
  tests also pass under `--jit-diff` directly.

Known limits / owed: MULHSU still interpreter-only;
on-box proof owed (real guest in JIT / JIT + diff after
pull, checked count growing through B-heavy code).
Nothing pushed, nothing committed by the worker; left
ready to push.

## ACT4 stage — survey, config corrections, DUT-side proof (2026-12-12)

Stage 3 of the chosen project order (PMP/Smepmp, JIT B-ops, ACT4).
The maintainer approved processing the riscv-arch-test clone
(`0d4a90a`, 2026-12-10). End-to-end ACT4 did **not** run:
the sandbox has uv and the xPack GCC toolchain but no
`sail_riscv_sim` (compatible version 0.17.1; computes the
expected signatures, so no self-checking ELF can be built
without it), no Ruby/Bundler for the UDB gem, no mise, and
the framework Python packages are not installed. Each is a
hard dependency and obtaining them means external downloads,
which this stage did not do. `tests/act4/README.md` records
the exact install/run commands for the host machine.

What landed offline instead:

- Config factual corrections in
  `tests/act4/risky-rv64-m/risky-rv64-m.yaml`: PMP 16 entries
  NA4/NAPOT/TOR, granularity 2 (G+2, G=0) — the draft
  predated PMP and said 0; Smepmp added (50 extensions);
  trigger CSRs marked absent (Sdtrig unimplemented,
  `tselect`/`tdata*` trap illegal). YAML parses; UDB schema
  validation still owed. V/H are implemented in risky but
  deliberately not yet in the config (params dropped from
  the draft, not re-audited), so ACT4 would not generate
  V/H tests from it yet.
- `rvmodel_macros.h`: UART interrupt source 1 -> 10. Risky
  wires UART0 to PLIC source 10 (QEMU-virt numbering); the
  Spike-derived macro said 1, which would have broken every
  external-interrupt test.
- DUT-side proof: an ACT4-style self-checking ELF built with
  the config's macros + linker script runs through
  `run-risky.sh`, prints the RVCP-SUMMARY line on the UART,
  and exits 0 (tohost pass) / 1 (deliberate fail). Macros,
  linker, wrapper, and `--system --tohost` agree. Not an
  ACT4 run: no framework test, no Sail signature.

No emulator code changed; baselines untouched (rv-core
294/0, rv-devices 177/2 known false positives, gui 170/0,
riscv-tests 210/27/0 from stage 2). NOT VALIDATED markers
remain, correctly, until a suite actually runs with Sail.

## ACT4 end-to-end (2026-12-13, the project's order stage 3, downloads approved)

ACT4 ran for real: mise 2026.12.6, Ruby 3.4.13, uv 0.13.12,
Bundler 4.1.1, udb gem 0.1.18, Sail 0.17.1 against the
riscv-arch-test clone at 0d4a90a. Sandbox quirk: Ruby's gem
cannot use the egress proxy, so the 74 UDB gems were fetched
with curl into vendor/cache and installed `bundle install
--local`; make runs use uv directly (`MISE=` empty) to avoid
mise auto-install retrying the bundler gem.

UDB validation passed after config corrections (Zmmul added,
Sscofpmf dropped — UDB requires a counting HPM counter,
MISALIGNED_LDST true with granule 0, medeleg/mideleg
delegatable lists set to the no-H sets, PMLEN [0,7],
undefined params for unclaimed extensions removed).
`sail.json` authored from spike-rv64-max and audited:
unimplemented extensions disabled, delegatable bits aligned,
stateen CSRIND/CONTEXT/SRMCFG read-only-zero.

Results: 858 tests, 594 passed / 264 failed. All
unprivileged integer suites clean (I 51/51, M, A subsets,
B subsets, Zca/Zcb/Zcd/Zcmop/Zfa, Zicbo*, Zicclsm, Zicsr,
Zimop, ...). Failures cluster in FP rounding modes (F 69,
D 68 — RNE/RTZ only, documented limitation), non-counting
counters, CSR WARL walks, Sv/Svpbmt trap causes, and
Interrupts priority/trigger cases. Ssnpm signature
generation itself fails in Sail (envcfg/PMM audit owed);
V/H not in config yet. Full table and classification in
`tests/act4/README.md`.

Bugs found by ACT4 and fixed, each with a regression test:
medeleg/mideleg writes unmasked; mstatus SD bit stored
instead of derived from FS/VS/XS; mepc/sepc/vsepc bit 0
writable; CBO.INVAL/CLEAN/FLUSH faulting as loads instead
of stores (`MemoryBus::probe_store`).

Baselines: rv-core 297/0, rv-devices lib 177/2 (known
hello.elf false positives), gui 170/0, riscv-tests
210/27/0, fmt clean.

## GUI tab placement: title bar row (2026-12-16, the on-box report)

The maintainer reported from the host machine (photo) that the pop-out tabs
were not up in the title bar area: they sat in a strip below
the title area, with Serial detached in a separate window.
Audit against her settled spec found two deviations:

- Detached pane windows were server-decorated (KWin drew the
  title bar) with the pane label / machine / ⇥ Dock back in a
  separate in-content strip below it. Now client-decorated
  (`decorations: false`): the `widget::header_bar()` row IS
  the title bar — tab label + machine at the start, Dock back
  at the end, minimise / maximise / close appended by the
  header bar in the same row. Dragging the row moves the
  window; double-click still docks back and close still
  docks, so every dock route is preserved.
- Main window: the five tabs were in `header_center`, but
  libcosmic's header bar renders its centre title only when
  the centre region is empty, so the window title text never
  appeared in the row at all (empty start, tabs centre, mode
  pill + controls end). The title now rides in
  `header_start` as a heading — title, tabs, pill and window
  controls in the one title bar row, as the mockup draws it.

Hardware / Snapshots / Performance unchanged in the
main-area strip, never detachable; startup unchanged (main
window only, Display attached); tab order, labels, colours
and detach/dock behaviour unchanged.

Tests: gui 170/0 → 172/0 (two new placement tests: title
bar row carries title + five docked tabs + pill with the
main strip separate; detached windows client-decorated with
title-bar controls that no-op after docking). rv-core and
rv-devices untouched. fmt clean. Wayland presentation still
needs the on-box check after pull: one window at launch,
five tabs in the title bar row, pop Serial out and back.

## Display flashing black/grey with an undrawn guest (2026-12-16)

The maintainer, on-box: RustV in the GUI, Display header "virtio-gpu
1024x768 scanout live", picture black flashing black/grey.
RustV's compositor/hello/terminal/sh had failed to spawn
(embedded ELFs missing), so the guest likely never drew —
but the flashing was host-side. The emu thread re-sent the
identical black frame every 200 ms and `DisplayPane::set_frame`
minted a fresh iced image handle per arrival, so the
renderer re-uploaded the 1024x768 texture at 5 Hz and
showed the panel background between uploads: black frame /
dark-grey background, flashing. It would flash the same way
over a static drawn desktop.

Fixes, both layers: `maybe_frame`'s periodic path suppresses
a frame identical to the last one sent (forced frames —
load/reset/RequestFrame — still go out so a cleared pane
refills), and `set_frame` keeps the existing handle for an
unchanged frame. Regression tests failed before / pass
after at both layers (handle id Unique(0) -> Unique(1) per
identical frame; identical frame re-sent on the periodic
path).

Honest label, same stage: the header claimed "scanout live"
for any frame, including the never-touched framebuffer
fallback (enabled by default, all zeros). Frames now carry
their source; the device tracks `presented` (first
TRANSFER_TO_HOST_2D / RESOURCE_FLUSH; not serialized,
restore derives it from has_scanout). Header now reads
"scanout live · waiting for guest frame" when the guest
enabled scanout but never presented, "framebuffer · no gpu
scanout" for the fallback, and plain "scanout live" only
once the guest has presented. No layout change.

Tests: gui 172/0 -> 175/0, rv-devices lib 177/2 -> 178/2
(known hello.elf false positives), rv-core 297/0. fmt
clean, clippy unchanged (pre-existing warnings only).
On-box check owed: RustV boot — Display steady (no flash),
header says waiting-for-guest-frame if the compositor still
fails to spawn; Screenshot PPM all black in that case. A
guest that draws shows its frame steady; a PPM with a
picture while the screen flashes would point back at
Wayland presentation.

## Three-host programme, stage 1: portability audit + build proof (2026-12-17)

The maintainer: risky should be built entirely for riscv64, arm64 and
x86-64, JIT backends added over time. Sequence: (1) this
audit/proof, (2) arm64 JIT backend, (3) riscv64 JIT backend.

Audit findings — already portable, no code changes needed:

- Core crates (rv-core, rv-devices, rv-linux-user, rv-cli)
  are zero-dependency. The only arch-specific code in the
  tree is the JIT in rv-core/src/jit.rs, already cfg-gated
  `all(feature = "jit", target_os = "linux",
  target_arch = "x86_64")` with interpreter fallback stubs
  (mmap_exec/munmap/emit_block) elsewhere. Exec memory is
  raw mmap/munmap syscalls via inline asm, x86-64 only,
  inside that gate.
- Honesty already wired: `jit_backend_available()` feeds
  the GUI Engine dropdown (EngineNote::NoNativeBackend —
  JIT/JIT + diff selections run the interpreter and say
  so) and the CLI (`--jit-diff` refuses on hosts with no
  backend rather than running unchecked). No dead JIT
  option on arm64/riscv64.
- Endianness: explicit little-endian conversions
  throughout (guest order), no native-endian assumptions;
  all three hosts are little-endian regardless.
  Pointer-width: all three hosts are 64-bit; `usize` casts
  are register indices and small counts.
- Linux-only surface (/proc reads in GUI perf/host_ram,
  rv-linux-user syscalls, libc sysconf in GUI perf) is
  fine — all three targets are Linux. GUI deps are
  libcosmic (Wayland/wgpu) + serde/serde_json/libc.

Build proof (sandbox, rustc 1.100.1; targets added via
rustup):

- `cargo check -p rv-core -p rv-devices -p rv-linux-user
  -p rv-cli --all-targets` clean for
  aarch64-unknown-linux-gnu and riscv64gc-unknown-linux-gnu
  (2 pre-existing rv-devices test warnings, same as x86-64).
- GUI: plain cross-check fails in smithay-client-toolkit's
  build script (pkg-config has no cross sysroot) — a
  sysroot problem, not risky code. With
  PKG_CONFIG_ALLOW_CROSS=1 (host wayland .pc files answer;
  check-only, nothing links) `cargo check -p rv64-emu-gui`
  passes for both arm64 and riscv64: the GUI Rust code
  type-checks on all three hosts. Linking/running the GUI
  on arm64/riscv64 needs a target Wayland sysroot and
  real-hardware proof — owed, not claimed.
- No qemu-user in the sandbox, so no cross-run proof yet;
  stage 2/3 backends need diff-mode runs on real hardware
  (or qemu-user where available) before being trusted.

CI: `.github/workflows/hosts.yml` added — core crates
checked for all three targets on push/PR, rv-core tested
on x86-64 (devices/CLI suites carry the 4 known hello.elf
false positives and are not gated yet; GUI cross-check
needs a sysroot job). NOTE: snapshot pushes from the
sandbox cannot land workflow files (GitHub App lacks the
workflows permission) — this file must be pushed from
The host machine or via the web UI to take effect.

Roadmap: interpreter everywhere today, JIT x86-64 today;
arm64 JIT backend next (AArch64 codegen behind the same
IR + diff harness; exec memory via mmap syscalls, icache
flush required — AArch64 is not cache-coherent for JIT
code), riscv64 JIT backend after (same, fence.i). Each
backend is proven with JIT + diff lockstep (checked
counts, B-op program, riscv-tests under --jit-diff) on
its host before the Engine dropdown offers it there.

Baselines unchanged (docs/CI only): rv-core 297/0,
rv-devices lib 178/2 (known hello.elf), gui 175/0,
fmt clean. riscv-tests not re-run (no core code touched).

## Linux boot fix: vsetvli AVL=0 prime suspect (2026-12-17)

Competitor roadmap stage 1. The Linux 7.4.0-rc6 early-boot
panic (poisoned slab pointer 0x89abcdef89abcdef in
kmem_cache_alloc via shmem_init; same image boots in QEMU)
was investigated in a scratch tree; fixes ported here.

Prime suspect: `vsetvli`/`vsetivli` AVL cases. AVL=0 must
set vl=0; risky set vl=VLMAX, so a kernel vector memcpy
with n=0 copied a full vector past the buffer — memory
corruption of exactly the slab-poison shape seen. Keep-vl
case (rs1=x0, rd=x0) and the VLMAX idiom (rs1=x0, rd!=x0)
now handled per spec. Regression test
`vector_vset_avl_zero_and_keep_vl`.

Also fixed, found in the same audit:
- Segment load/store field stride now accounts for EMUL
  (`vector_segment_lmul2_field_stride`).
- Indexed load/store EEW taken from the index element
  width, not SEW (`vector_indexed_sew_differs_from_index_eew`).
- SBI DBCN console read/write argument order per spec
  (a0=num_bytes, a1=addr_lo, a2=addr_hi; was a0=addr,
  a1=len) and return values (a0=error, a1=bytes). The
  embedded GUI demo hello used the old wrong order and
  was rebuilt from new source in
  `crates/rv64-emu-gui/assets/hello.S` (+ hello.ld);
  three lines and exit 0 unchanged.
- `--dtb-isa-profile` CLI flag + DTB ISA profiles, so a
  boot can hide V/B from the guest as a discriminator
  (QEMU virt advertises neither) without a rebuild.

README honesty: header no longer claims "Boots Linux
7.4.0-rc6" — early init reached, panic fix landed, on-box
boot proof owed. SBI section now lists SRST and SUSP as
implemented (they were; the README undersold it).

Proof still owed on the host machine: pull, boot the Linux
image; success is past shmem_init to a login prompt. If
it still panics, discriminator order: (1) interpreter-only
boot + earlycon log, (2) `--dtb-isa-profile` hiding V/B,
(3) JIT+diff boot, (4) GDB reads at the known fault
addresses.

Baselines: rv-core 300/0, rv-devices lib 179/2 (known
hello.elf false positives), gui 175/0, fmt clean.

## Display black under rustos — virtio-gpu attach-backing (2026-12-21)

The maintainer: rustos runs fine in risky, Display draws nothing.
Cause: `RESOURCE_ATTACH_BACKING` read its entries array
from the second descriptor in the chain. Linux's
virtio-gpu driver sends header + resource_id + nr_entries
+ entries inline in ONE readable descriptor (entries at
offset 32); the second descriptor is the writable
response. Risky recorded zero/garbage backing, so
transfer/flush refreshed the scanout from nothing —
presented, but black. The old tests masked it by
constructing entries in a second readable descriptor,
a shape Linux never sends.

Fix: parse the readable side of the chain as one byte
stream (inline, following-descriptor, and split-across-
descriptors entries all work; the writable response is
never read as data). Truncated entries now return
ERR_UNSPEC and leave existing backing untouched.
Regression test
`gpu_attach_backing_linux_single_descriptor_shows_frame`
(two inline entries, Linux chain shape) failed before
(backing `[(4352, 0), (0, 0)]`), passes after.

Baselines: rv-devices lib 180/2 (known hello.elf false
positives), fmt clean. On-box proof owed: pull, rebuild,
boot rustos in the GUI — Display should show the desktop.

## FP rounding modes — all five, scalar + vector (2026-12-26)

**Reconcile first:** local tree was at `3116cf7` with a dirty
+777/-272 diff; fetched `origin/main` = `1806f53` (dedupe head)
and the dirty tree proved byte-identical to it (LICENSE
included), so `git reset --mixed origin/main` landed clean at
the head with zero work lost (backup patch kept outside the
repo). `fmv.d.x` does not trap (funct7 0x79 arm + test
`fmvdx_moves_bits`); the two stale "does not exist" comments
(cpu.rs header, D-executor doc) are fixed.

**What landed (local, unpushed):**

- All five rounding modes (RNE/RTZ/RDN/RUP/RMM, DYN via `frm`)
  for scalar F/D arithmetic (add/sub/mul/div/sqrt/FMA),
  conversions (float↔int, FCVT.S.D, FCVT.H.S/D direct from
  parts — no f32 double-rounding), and vector FP (binary ops,
  vfsqrt, vfcvt/vfwcvt/vfncvt incl. rod, widening, reductions;
  inactive elements do not accumulate fflags). Method: Rust
  gives the single-rounded RNE result; the exact residual
  against it (f64 pairs, integer-mantissa `Parts`,
  arbitrary-precision parts sums for FMA.D) adjusts it one ulp
  to the effective mode, with exact tie detection for RMM.
  Scalar and vector share `arith_f32`/`arith_f64`/`arith_f16`
  element helpers, so they round and flag identically.
- Reserved dynamic rounding mode (frm 5-7) traps illegal on
  rounding-dependent scalar/vector FP ops (spec-reserved
  behavior; trapping is explicitly valid and matches Sail).
- Overflow flagging per spec: directed rounding delivering
  MAX for an exact magnitude ≥ MAX+1 ulp sets OF+NX; between
  MAX and MAX+1 ulp delivered as MAX sets NX only.
- Bugs found on the way: `f16_to_f32` panicked (u32
  underflow) for normal halves below 1.0; vector
  `v_float_to_int` bounds used `(1f64).powi(n)` (= 1, not
  2^n) so almost every conversion saturated; FCVT.H.S
  underflowed 2^-25 to zero in every mode and dropped NX on
  exponent bump; FCVT.S.L/LU double-rounded through f64;
  vfncvt.rod forced the LSB after RNE instead of truncating
  first; vector compares set NV on the wrong NaN classes;
  vector FP ignored `frm` and OF/UF/NX entirely.
- Console-vs-serial dedupe: the two panes (~725 lines,
  near-identical) are now one `panes/terminal.rs`
  `TerminalPane` with per-instance config; `console.rs` /
  `serial.rs` are thin aliases (459 lines total).

**Verification (sandbox):** rv-core 305/0 (was 300/0; new
directed-rounding tests for scalar arith/conversions and
vector FP), rv-devices 185/0, rv-cli + rv-linux-user suites
pass, rv64-emu-gui 173/0, fmt clean, clippy clean except one
pre-existing mmu.rs doc warning. ACT4 not re-run (no arch-test checkout in this
sandbox): the F 69 / D 68 / Zfhmin 2 rounding failures are
expected to collapse, but that number is owed, not claimed.
Linux `shmem_init` boot proof still owed on the host machine.

## mcycle/minstret live + mcountinhibit (2026-12-27)

**Gap (ACT4 counters cluster):** `cycle`/`instret` were live,
but their M-mode views `mcycle` (0xB00) / `minstret` (0xB02)
had no constants and no read arm — plain CSR-array storage
that never incremented and whose writes moved nothing.
`mcountinhibit` (0x320) was likewise plain storage (TM bit
writable). Red tests first: mcycle old-value read 0 (want
41), mcountinhibit read back 0b111 (want 0b101).

**What landed (local, unpushed, on top of the FP-rounding
diff above):**

- `csr.rs`: `CSR_MCYCLE`/`CSR_MINSTRET` read-alias the live
  counters; array writes to them are ignored there (the CPU
  owns the counters). `mcountinhibit` writes/reads mask to
  `0xffff_fffd` (32-bit, TM read-only zero; HPM bits store).
- `cpu.rs`: guest writes to mcycle/minstret write through to
  `cycles`/`instret` in `execute_csr`, so the cycle/instret
  shadows move too. All 16 cycle/instret increment sites
  (single, block, JIT, JIT-diff) now go through
  `add_cycles`/`add_instret`, which honour mcountinhibit
  CY/IR. Runner step accounting uses `retired_this_step`,
  so `mtime`/budgets keep moving while IR is inhibited.
  Edge semantics, pinned by test: cycles tick at step start
  and instret at retire, so the instruction that sets CY+IR
  counts a cycle but not an instret, and the clearing
  instruction the mirror image. Host resyncs that assign
  `cycles` outright (WFI wake / hart start, snapshot
  restore) still land — there `cycle` tracks `mtime`.
- HPM counters remain non-counting storage; Sscofpmf still
  unclaimable. GDB CSR register list unchanged (no mcycle/
  minstret entries — adding them shifts GDB regnums).

**Verification (sandbox, tokproof receipts):** rv-core
307/0 (was 305/0; +`mcycle_minstret_are_live_and_writable`,
+`mcountinhibit_freezes_cycle_and_instret`, csr counter
test extended), rv-devices 185/0, rv-cli 12/0,
rv-linux-user 23/0, rv64-emu-gui 173/0, fmt clean, clippy
clean except the pre-existing mmu.rs doc warning. ACT4 not
re-run (no arch-test checkout): mcycle/minstret cases
expected to collapse alongside the FP cluster, owed not
claimed. Linux `shmem_init` boot proof still owed.

## Interrupt/trap CSR WARL + sip/mip SSIP alias (2026-12-29)

**Gap (ACT4 CSR WARL cluster):** `mie` and `hideleg` were plain
storage (a write of all-ones read back all-ones), a guest `mip`
write replaced the whole register (it could set or clear the
hardware-driven MSIP/MTIP/MEIP/STIP bits), `mtvec`/`stvec`/
`vstvec` stored reserved MODE values 2/3 raw, and `sip.SSIP`
did not alias `mip.SSIP` in either direction — a forwarded IPI
set in `mip` never read back in `sip`, and an S-mode handler
clearing `sip.SSIP` left `mip.SSIP` pending to retake after
SRET. Red tests first: mie read back `u64::MAX` (want
`0x1eee`), sip read 0 with mip.SSIP set, tvec stored `0x8002`.

**What landed (local, unpushed, on top of the FP-rounding +
counters diff above):**

- `csr.rs`: `MIE_MASK` (SS/MS/ST/MT/SE/ME + VS + SGEI; LCOFI
  excluded — Sscofpmf is not claimable, HPM counters do not
  count) masks `mie` writes and `mie`/`mip` reads.
  `MIP_WRITABLE` (SSIP|SEIP) is all a guest `mip` write
  touches; hardware pending bits survive it. `hideleg` takes
  only the VS bits (`HIDELEG_MASK` 0x444). `*tvec` MODE
  legalizes reserved 2/3 to direct, BASE preserved.
  `sip.SSIP`/`mip.SSIP` are kept in sync on writes through
  either CSR and OR-mirrored on reads (raw device writes to
  `mip` included).
- `cpu.rs`: the csrrwi-mtvec test now pins the WARL result
  (writing 7 legalizes to 4) instead of the old raw store.
- Not touched: `hedeleg`/`hgeie` masks (delegatable-exception
  set / GEILEN width not pinned in-tree — sail.json says
  GEILEN 31 while the hgeip test uses bit 0; needs a decision
  before masking), `mstatus` reserved bits, HPM counting.

**Verification (sandbox):** rv-core 310/0 (was 307/0; +3 WARL/
alias tests), rv-devices 185/0, rv-cli 12/0 (+7 differential,
7 hello, 5 system), rv-linux-user 23/0 (+14 corpus, 1 fuzz),
rv64-emu-gui 173/0, fmt clean, clippy clean except the
pre-existing mmu.rs doc warning. ACT4 not re-run (no arch-test
checkout): the CSR WARL cases for mie/mip/hideleg/tvec are
expected to collapse, owed not claimed. Linux `shmem_init`
boot proof + ACT4 re-run still owed on the host machine.

## hedeleg/hgeie GEILEN + mstatus WARL + guest-external firing (2026-12-29)

**Gap (ACT4 CSR WARL cluster, continued):** `hedeleg` and
`hgeie` were plain storage (all-ones read back all-ones, so a
hypervisor could "delegate" ecall-from-VS and guest-page
faults into the guest), `hgeip`/`hgeie` modelled guest
external #0 (bit 0, which does not exist), `mstatus` stored
reserved/WPRI and UBE/SBE/MBE endianness bits raw, an
`sstatus`/`vsstatus` all-ones write moved UXL to 3, and
SGEIP showed in `hip` but never reached `effective_mip`, so
the guest-external interrupt could not actually be taken.
Red tests first: hedeleg read back `u64::MAX` (want
`0x000c_b1ff`), SGEI step returned `Ran` (want Interrupt 12).

**What landed (local, unpushed, on top of the FP-rounding +
counters + interrupt-WARL diff above):**

- `csr.rs`: `HEDELEG_MASK` (0-8, 12, 13, 15, 18, 19; ecall
  HS/VS/M, double-trap, guest-page/virtual-instruction
  read-only zero; bit 0 writable per sail.json
  `hedeleg_zero_writable`). GEILEN=31 pinned to sail.json:
  `hgeie`/`hgeip` bits 31:1 only, `hstatus`.VGEIN WLRL
  0..=31 (63 legalizes to 31). `hip`/`vsip` VSEIP now also
  derives from the `hgeip` bit VGEIN selects. `mstatus`
  writes stick only in implemented fields
  (`MSTATUS_WRITABLE`; WPRI + UBE/SBE/MBE read zero,
  little-endian only; UXL/SXL fixed 2; MPP=2 legalizes to
  U). `sstatus`/`vsstatus` writes use `SSTATUS_WRITABLE`
  (UXL/SD read-only in the view); `vsstatus`.UXL resets to
  2 like `mstatus`.
- `cpu.rs`: `effective_mip` derives SGEIP (`hgeip & hgeie`)
  and VSEIP (VGEIN-selected `hgeip` bit), so both fire;
  a `mip` CSR read shows all derived pending bits.
- Not touched: envcfg (menvcfg/senvcfg/henvcfg) WARL —
  FIOM/CBIE/PMM writable-bit set vs UDB params still needs
  the per-CSR audit; HPM counting; Sv trap-cause triage.

**Verification (sandbox):** rv-core 312/0 (was 310/0; +2
tests, 3 stale tests updated to the corrected semantics),
rv-devices 185/0, rv-cli 12/0 (+7 differential, 7 hello, 5
system), rv-linux-user 23/0 (+14 corpus, 1 fuzz),
rv64-emu-gui 173/0, fmt clean, clippy clean except the
pre-existing mmu.rs doc warning. ACT4 not re-run (no
arch-test checkout): hedeleg/hgeie/mstatus WARL cases
expected to collapse, owed not claimed. Linux `shmem_init`
boot proof + ACT4 re-run still owed on the host machine.

## envcfg WARL + PMM encoding (2026-12-29)

**Gap (ACT4 CSR WARL cluster, continued):** `menvcfg` /
`senvcfg` / `henvcfg` were plain storage — an all-ones write
read back all-ones, so a guest could "enable" Svadu ADUE,
Smnpm PMM, CFI LPE/SSE and every WPRI bit. Worse, the PMM
encoding was wrong in the MMU: any nonzero `senvcfg`.PMM
masked the top 7 VA bits, but the spec encoding is
00=off, 01=reserved, 10=PMLEN 7, 11=PMLEN 16 — so the
reserved value masked and a guest probing PMLEN 16 got
PMLEN-7 masking while reading back 11. Red test first:
`menvcfg` all-ones read back `u64::MAX` (want
`0xc000_0000_0000_00f1`).

**What landed (local, unpushed, on top of the FP-rounding +
counters + interrupt-WARL + hedeleg/mstatus diff above):**

- `csr.rs`: `MENVCFG_MASK` / `SENVCFG_MASK` /
  `HENVCFG_MASK` + `legalize_envcfg`, applied on write and
  read (raw snapshot restore cannot resurrect reserved
  fields). Implemented fields only: FIOM/CBIE/CBCFE/CBZE
  in all three (FIOM writable per sail.json
  `writable_fiom`), PMM in senvcfg/henvcfg (Ssnpm;
  menvcfg.PMM is Smnpm, unimplemented, read-only zero),
  PBMTE (Svpbmt) / STCE (Sstc) in menvcfg/henvcfg. ADUE
  (Svadu — this hart is Svade), CDE, DTE, LPE, SSE and
  WPRI read zero. CBIE=0b10 (reserved) legalizes to 0b00
  (sail.json `Xenvcfg_ClearPermissions`); PMM sticks only
  at 00/10 — 01 reserved and 11 (PMLEN 16, not
  implemented; ACT4 `SUPPORTED_PMLEN_SSNPM` is [0, 7])
  legalize to 00.
- `mmu.rs`: `masked_va` masks only on PMM=0b10; the
  pointer-masking test now pins that 01/11 do not mask
  and 10 does. `cpu.rs` comment updated to match.
- `tests/act4/README.md`: envcfg moved from "remains" to
  locally fixed; the senvcfg.FIOM writable-vs-UDB-config
  mismatch stays a config question (risky follows Sail).
- Not touched: enable-bit gating (CBO ops, `stimecmp`,
  PBMT PTEs still execute regardless of CBIE/CBCFE/CBZE/
  STCE/PBMTE — firmware leaves envcfg clear and Linux
  expects the features; enforcing gates is a boot-risk
  decision, not a masking fix), PMM privilege selection
  (`senvcfg`.PMM still applied to S+U rather than U/VU
  only with henvcfg for VS), HPM counting, Sv trap-cause
  triage.

**Verification (sandbox):** rv-core 313/0 (was 312/0; +1
envcfg WARL test, mmu PMM test extended), rv-devices
185/0, rv-cli 12/0 (+7 differential, 7 hello, 5 system),
rv-linux-user 23/0 (+14 corpus, 1 fuzz), rv64-emu-gui
173/0 — full workspace green, fmt clean, clippy clean
except the pre-existing mmu.rs doc warning. ACT4 not
re-run (no arch-test checkout): envcfg CSR-walk cases
expected to collapse except the FIOM config mismatch,
owed not claimed. Linux `shmem_init` boot proof + ACT4
re-run still owed on the host machine.

## Pointer-masking privilege selection + exemptions (2026-12-29)

**Gap (Ssnpm, following the envcfg WARL round):** the PMM
value pushed to the bus was `senvcfg`.PMM alone and
`masked_va` applied it to every non-M access — so S/HS and
VS loads/stores were masked by the U-mode setting (S/HS
masking is Smnpm/`menvcfg`.PMM, unimplemented here; VS
masking is `henvcfg`.PMM, which was stored but never
applied). Masking also wrongly applied to instruction
fetch and HLVX, ignored the MXR exemption, and never
applied under satp=Bare (where the transform zeroes the
top bits of the physical address instead of
sign-extending). Red test first: S-mode tagged load with
`senvcfg`.PMM=0b10 returned `Ok` (want non-canonical page
fault).

**What landed (local, unpushed, on top of `3c30eb38`):**

- `mmu.rs`: `MemoryBus::set_pmm(senvcfg_pmm, henvcfg_pmm)`;
  selection by effective privilege (MPRV/SPVP included):
  U/VU → `senvcfg`.PMM, VS → `henvcfg`.PMM, S/HS/M never
  masked. Fetch and HLVX exempt; MXR in effect at VS
  exempts. Virtual addresses sign-extend from bit 56,
  physical/guest-physical (Bare first stage) addresses
  zero bits 63:57. Bus entry points shadow `addr` with the
  transformed address so fault `tval`s and watchpoint
  matches carry it; TLB/block tags carry both PMM fields.
- `cpu.rs`: both `sync_vm_state` and `sync_hlv_state` push
  `senvcfg`.PMM + `henvcfg`.PMM. `csr.rs`: doc updated.
- Not touched: `hstatus`.HUPMM (HLV/HSV executed in U-mode
  targeting VU — still read-only zero, HLV SPVP=0 uses the
  VU/`senvcfg` setting), enable-bit gating, HPM counting,
  Sv trap-cause triage.

**Verification (sandbox):** rv-core 314/0 (was 313/0; +1
privilege/fetch/Bare/VS/VU/MXR test), rv-devices 185/0,
rv-cli 12/0 (+7 differential, 7 hello, 5 system),
rv-linux-user 23/0 (+14 corpus, 1 fuzz), rv64-emu-gui
173/0 — full workspace green, fmt clean, clippy clean
except pre-existing warnings (mmu.rs doc list, rv-devices).
ACT4 not re-run (no arch-test checkout; Ssnpm suite was
not run at all — Sail signature overflow on the bare-mode
PMM cases): owed, not claimed. Linux `shmem_init` boot
proof + ACT4 re-run still owed on the host machine.

## hstatus.HUPMM pointer masking (2026-12-30)

**Gap (Ssnpm follow-up, the last "not touched" item of the
pointer-masking privilege-selection round):** `hstatus`.HUPMM
(bits 49:48) was read-only zero, and `sync_hlv_state` always
pushed `senvcfg`.PMM as the U/VU masking mode. So an HLV/HSV
executed in U-mode (HU=1) at VU effective privilege (SPVP=0)
was masked by the *U-mode* setting in `senvcfg` — in U-mode
that CSR holds the U setting, not the VU one, which is
exactly why HUPMM exists. Red tests first: a `hstatus` write
of HUPMM=0b10 read back 0, and a U-mode tagged HLV with
`senvcfg`.PMM=0b10 / HUPMM=0 ran (want non-canonical page
fault).

**What landed (local, unpushed, on top of `e2c0bf9e`):**

- `csr.rs`: `HSTATUS_HUPMM_SHIFT`/`HSTATUS_HUPMM_MASK`,
  HUPMM added to `HSTATUS_WRITABLE`, WARL-legalized on write
  and read like the envcfg PMM fields — only 00 (off) and 10
  (PMLEN 7) stick; 01 (reserved) and 11 (PMLEN 16,
  unimplemented) legalize to 00, so a raw snapshot restore
  cannot resurrect them. `lib.rs` re-exports the constants.
- `cpu.rs`: `sync_hlv_state` substitutes HUPMM into the
  bus's U/VU PMM slot only when the HLV/HSV executes in
  U-mode at SPVP=0; HS/M-executed HLV/HSV at SPVP=0 keeps
  `senvcfg`.PMM, and SPVP=1 (VS) keeps `henvcfg`.PMM
  regardless of executing privilege. `mmu.rs` `set_pmm`
  doc updated to match; no MMU logic change.
- `tests/act4/README.md`: HUPMM added to the locally-fixed
  CSR WARL list.
- Not touched: MXR exemption scope for HLV/HSV (existing
  VS-MXR behaviour kept; whether HS `sstatus`.MXR should
  also exempt a VU HLV is spec-ambiguous), enable-bit
  gating, HPM counting, Sv trap-cause triage.

**Verification (sandbox):** rv-core 315/0 (was 314/0; +1
HUPMM selection test covering U/HS × SPVP ×
senvcfg/henvcfg/HUPMM plus HSV, hstatus WARL test
extended), rv-devices 185/0, rv-cli 12/0 (+7 differential,
7 hello, 5 system), rv-linux-user 23/0 (+14 corpus, 1
fuzz), rv64-emu-gui 173/0 — full workspace green, fmt
clean, clippy clean except pre-existing warnings (mmu.rs
doc list, rv-devices). ACT4 not re-run (no arch-test
checkout; Ssnpm suite still not generated — Sail signature
overflow): owed, not claimed. Linux `shmem_init` boot
proof + ACT4 re-run still owed on the host machine.

## SBI IPI/RFNC hart-mask semantics (2026-12-30, excluded from `51eebe8a`; reconciled 2026-12-31)

**Gap:** `sbi.rs` treated an all-ones hart mask as "all harts",
silently dropped mask bits naming non-existent harts, and RFNC
returned success for any fid. Per SBI spec §3.1.1 the all-harts
encoding is `hart_mask_base == -1` (mask ignored); a mask naming
a non-existent hart is `SBI_ERR_INVALID_PARAM` with no partial
delivery; a zero mask is valid with any base.

**What landed (local, unpushed — this file was the concurrent
edit excluded from the `51eebe8a` push, so it is NOT on that
head):** `hart_mask_targets(mask, base, hart_count)` decodes the
pair (`checked_add`, so base near `u64::MAX` cannot wrap onto a
real hart); IPI `send_ipi` and RFNC fids 0..=6 validate through
it, RFNC fid >6 is `SBI_ERR_NOT_SUPPORTED`. Remote-fence itself
remains a no-op (remote TLB invalidation not modelled).
2026-12-31 morning round added the overflow edge to the test:
base `u64::MAX-1` + mask `0b10` is INVALID_PARAM for both IPI
and RFNC, nothing delivered (base `u64::MAX` is the sentinel,
`u64::MAX-1` an ordinary non-existent hartid).

**Verification (sandbox, 2026-12-31):** rv-devices 186/0
(tokproof fnv1a64:5b4657e826ff0bad; baseline before today's
assertions also 186/0). rv-core/GUI not re-run this round
(no core/GUI files touched; Dec-30 scores 315/173 stand).
ACT4 + Linux `shmem_init` boot proof still owed on the host machine.
Push readiness: `crates/rv-devices/src/sbi.rs` + this entry,
on top of `51eebe8a` — reconcile against remote head first.
