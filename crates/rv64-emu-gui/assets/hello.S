# Demo hello guest for the GUI "Load demo hello" button.
#
# Prints three lines, one per output path, then halts with exit 0:
#   1. "hello from rv64emu" via the UART MMIO directly
#   2. "sbi: hello" via legacy SBI putchar (a7=1)
#   3. "dbcn: hello" via SBI DBCN console write
#      (a7=0x4442434E, a6=0, a0=num_bytes, a1=addr_lo, a2=addr_hi
#      per the SBI spec; the previous embedded guest passed
#      a0=addr/a1=len, matching an emulator bug fixed 2026-12-17)
#
# Entry is M-mode at 0x80000000; _start drops to S-mode like the
# original guest so SBI calls trap into risky's SBI handler.
# Exit: a0=0xdead, a1=0, ebreak (risky's halt convention).
#
# Rebuild (xPack riscv-none-elf GCC):
#   riscv-none-elf-gcc -nostdlib -march=rv64gc -mabi=lp64 \
#     -T hello.ld -o hello.elf hello.S
#   base64 -w 76 hello.elf > hello.elf.b64
# The b64 text form is what ships: the GitHub snapshot-push
# route is UTF-8 only, so the binary ELF never reaches the repo.

    .section .text
    .globl _start
_start:
    li      sp, 17
    slli    sp, sp, 27          # sp = 0x88000000
    la      t0, main
    csrw    mepc, t0
    li      t1, 17
    slli    t1, t1, 7           # mstatus.MPP = 01 (S-mode)
    csrw    mstatus, t1
    mret

main:
    # 1. UART line
    la      a2, uart_msg
    li      a3, 20
1:  lbu     a0, 0(a2)
    li      t0, 0x10000000
2:  lbu     t1, 5(t0)           # LSR
    andi    t1, t1, 0x20        # THRE
    beqz    t1, 2b
    sb      a0, 0(t0)
    addi    a2, a2, 1
    addi    a3, a3, -1
    bnez    a3, 1b

    # 2. Legacy SBI putchar line
    la      a2, sbi_msg
    li      a3, 12
3:  lbu     a0, 0(a2)
    li      a7, 1
    ecall
    addi    a2, a2, 1
    addi    a3, a3, -1
    bnez    a3, 3b

    # 3. SBI DBCN console write line
    li      a0, 13              # num_bytes
    la      a1, dbcn_msg        # addr_lo
    li      a2, 0               # addr_hi
    li      a6, 0               # function: write
    li      a7, 0x4442434e      # extension: DBCN
    ecall

    # Halt, exit 0
    li      a0, 0xdead
    li      a1, 0
    ebreak
4:  wfi
    j       4b

    .section .rodata
uart_msg: .ascii "hello from rv64emu\r\n"
sbi_msg:  .ascii "sbi: hello\r\n"
dbcn_msg: .ascii "dbcn: hello\r\n"
