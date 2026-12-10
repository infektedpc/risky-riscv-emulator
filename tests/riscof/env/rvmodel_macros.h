/* rvmodel_macros.h — RISCOF-era DUT macros for risky.
 *
 * The RISCOF-era suite's tests include this header (via the -I
 * pluginpath/env in the compile command) and use RVMODEL_HALT to
 * end the test. Risky stops on a tohost write (see --tohost), so
 * the halt macros write the pass/fail word to `tohost` and spin;
 * the plugin then dumps the signature region with --sig-dump.
 *
 * The suite's own env (model_test.h / riscv_test.h, passed as
 * archtest_env) provides the trap handler, the signature section
 * contents, and RVTEST_SIG macros; this file only supplies the
 * DUT-specific pieces. This targets a pre-ACT4 riscv-arch-test
 * checkout — the current ACT4 suite does not use RISCOF.
 */
#ifndef _RVMODEL_MACROS_H
#define _RVMODEL_MACROS_H

#define RVMODEL_DATA_SECTION \
        .pushsection .tohost,"aw",@progbits; \
        .balign 8; .global tohost; tohost: .dword 0; \
        .popsection

#define RVMODEL_HALT_PASS \
  li x1, 1; \
  la t0, tohost; \
  write_tohost_pass: \
    sd x1, 0(t0); \
    j write_tohost_pass;

#define RVMODEL_HALT_FAIL \
  li x1, 3; \
  la t0, tohost; \
  write_tohost_fail: \
    sd x1, 0(t0); \
    j write_tohost_fail;

/* Risky's UART is an NS16550 at 0x10000000 (see the system
 * emulator's memory map); the suite's IO macros use it for the
 * RVCP summary lines. */
#define RVMODEL_UART_BASE 0x10000000

#endif /* _RVMODEL_MACROS_H */
