# Vector (RVV 1.0) validation program for risky, Stage 3.
#
# A bare-metal riscv-tests-style program: it runs under
#   rv64-emu --system --tohost <tohost addr>
# and writes 1 to `tohost` when every check passes, or
# (testnum << 1) | 1 when check `testnum` fails. It also prints
# '.' per passed check and 'F' + the failing test number to the
# UART (0x10000000) for debugging.
#
# Build with the xPack toolchain (see tests/differential/README.md):
#   riscv-none-elf-gcc -march=rv64gcv -mabi=lp64 -nostdlib -T link.ld -o vtest.elf vtest.s
#   riscv-none-elf-nm vtest.elf | grep ' tohost$'
#   rv64-emu --system --tohost <addr> vtest.elf
#
# The checks here are the ground truth for the vector unit:
# every expected value was computed by hand from the RVV 1.0
# spec, and the encodings are whatever the assembler produces
# (the assembler is the authority, not this file's author).
# If a check fails on risky but passes on QEMU, the emulator is
# wrong; if it fails on both, the program is wrong.

    .section .text.init
    .globl _start
_start:
    li      t1, 0x6600
    csrs    mstatus, t1          # VS = Initial (01), FS = Dirty (11)
                                 # (vfmv.f.s / vfmv.s.f touch f-regs,
                                 # which need FS on)
    li      s0, 0x10000000       # UART
    la      s1, tohost
    j       main

# putc: print the byte in a0.
putc:
    sb      a0, 0(s0)
    ret

# check_mem: a0 = actual, a1 = expected, a2 = word count,
# a3 = test number. Prints '.' and returns on match; on
# mismatch jumps to fail with a3. (Saves ra: putc is called
# with jal, which would otherwise clobber the return address.)
check_mem:
    addi    sp, sp, -8
    sd      ra, 0(sp)
    li      t0, 0
1:
    beq     t0, a2, 2f
    slli    t1, t0, 2
    add     t2, a0, t1
    add     t3, a1, t1
    lw      t4, 0(t2)
    lw      t5, 0(t3)
    bne     t4, t5, fail
    addi    t0, t0, 1
    j       1b
2:
    li      a0, '.'
    jal     putc
    ld      ra, 0(sp)
    addi    sp, sp, 8
    ret

# fail: a3 = test number. Prints 'F' + decimal number + '\n',
# writes (num << 1) | 1 to tohost, then halts.
fail:
    mv      s2, a3
    li      a0, 'F'
    jal     putc
    # Print s2 as decimal.
    li      t0, 10
    li      t1, 0                # digit count
    mv      t2, s2
1:
    beqz    t2, 2f
    rem     t3, t2, t0
    addi    t3, t3, '0'
    addi    sp, sp, -1
    sb      t3, 0(sp)
    addi    t1, t1, 1
    div     t2, t2, t0
    j       1b
2:
    beqz    t1, 3f
    lb      a0, 0(sp)
    addi    sp, sp, 1
    addi    t1, t1, -1
    jal     putc
    j       2b
3:
    li      a0, '\n'
    jal     putc
    slli    t0, s2, 1
    ori     t0, t0, 1
    sd      t0, 0(s1)
4:  j       4b

# pass: print "PASS\n", write 1 to tohost, halt.
pass:
    li      a0, 'P'
    jal     putc
    li      a0, 'A'
    jal     putc
    li      a0, 'S'
    jal     putc
    li      a0, 'S'
    jal     putc
    li      a0, '\n'
    jal     putc
    li      t0, 1
    sd      t0, 0(s1)
1:  j       1b

    .section .text
    .globl main
main:
    # --- 1: vsetvli e32/m1, avl 0 -> VLMAX 4 ---
    vsetvli t0, x0, e32, m1, ta, ma
    li      t1, 4
    li      a3, 1
    bne     t0, t1, fail

    # --- 2: vle32 / vse32 round trip ---
    la      a0, A
    vle32.v v1, (a0)
    la      a0, R
    vse32.v v1, (a0)
    la      a0, R
    la      a1, A
    li      a2, 4
    li      a3, 2
    jal     check_mem

    # --- 3: vadd.vv ---
    la      a0, A
    vle32.v v1, (a0)
    la      a0, B
    vle32.v v3, (a0)
    vadd.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_ADD
    li      a2, 4
    li      a3, 3
    jal     check_mem

    # --- 4: vsub.vv ---
    vsub.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_SUB
    li      a2, 4
    li      a3, 4
    jal     check_mem

    # --- 5: vadd.vx ---
    li      a0, 100
    vadd.vx v2, v1, a0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_ADDX
    li      a2, 4
    li      a3, 5
    jal     check_mem

    # --- 6: vadd.vi (-3) ---
    vadd.vi v2, v1, -3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_ADDI
    li      a2, 4
    li      a3, 6
    jal     check_mem

    # --- 7: vmul.vv ---
    vmul.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_MUL
    li      a2, 4
    li      a3, 7
    jal     check_mem

    # --- 8: vand / vor (v3 = 0xF0 broadcast) ---
    li      a0, 0xF0
    vmv.v.x v3, a0
    vand.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, ZERO4
    li      a2, 4
    li      a3, 8
    jal     check_mem
    vor.vv  v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_OR
    li      a2, 4
    li      a3, 9
    jal     check_mem

    # --- 10: vminu / vmaxu (v3 = 2,2,2,2) ---
    la      a0, TWO
    vle32.v v3, (a0)
    vminu.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_MINU
    li      a2, 4
    li      a3, 10
    jal     check_mem
    vmaxu.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_MAXU
    li      a2, 4
    li      a3, 11
    jal     check_mem

    # --- 12: vsll.vv (shifts 1,2,3,4) ---
    la      a0, A
    vle32.v v3, (a0)
    vsll.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_SLL
    li      a2, 4
    li      a3, 12
    jal     check_mem

    # --- 13: vsrl.vx by 1 ---
    la      a0, A
    vle32.v v1, (a0)
    li      a0, 1
    vsrl.vx v2, v1, a0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_SRL
    li      a2, 4
    li      a3, 13
    jal     check_mem

    # --- 14: vsra.vx by 1 on negatives ---
    la      a0, NEG
    vle32.v v1, (a0)
    li      a0, 1
    vsra.vx v2, v1, a0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_SRA
    li      a2, 4
    li      a3, 14
    jal     check_mem

    # --- 15: vlse32.v stride 8 ---
    la      a0, STRIDE
    li      a1, 8
    vlse32.v v2, (a0), a1
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_STRIDE
    li      a2, 4
    li      a3, 15
    jal     check_mem

    # --- 16: vluxei32.v indexed ---
    la      a0, IDX
    vle32.v v4, (a0)
    la      a0, STRIDE
    vluxei32.v v2, (a0), v4
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_STRIDE
    li      a2, 4
    li      a3, 16
    jal     check_mem

    # --- 17: vlseg2e32 / vsseg2e32 ---
    la      a0, C
    vlseg2e32.v v8, (a0)
    la      a0, R
    vse32.v v8, (a0)
    la      a0, R
    la      a1, EXP_SEG_A
    li      a2, 4
    li      a3, 17
    jal     check_mem
    la      a0, R
    vse32.v v9, (a0)
    la      a0, R
    la      a1, EXP_SEG_B
    li      a2, 4
    li      a3, 18
    jal     check_mem
    la      a0, R
    vsseg2e32.v v8, (a0)
    la      a0, R
    la      a1, C
    li      a2, 8
    li      a3, 19
    jal     check_mem

    # --- 20: vfadd.vv / vfmul.vv (f32) ---
    la      a0, F32A
    vle32.v v1, (a0)
    la      a0, F32B
    vle32.v v3, (a0)
    vfadd.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, F32ADD
    li      a2, 4
    li      a3, 20
    jal     check_mem
    vfmul.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, F32MUL
    li      a2, 4
    li      a3, 21
    jal     check_mem

    # --- 22: vmseq + vfirst.m + vcpop.m + vmerge ---
    la      a0, A
    vle32.v v1, (a0)
    la      a0, M3
    vle32.v v3, (a0)
    vmseq.vv v0, v1, v3
    vfirst.m t0, v0
    li      t1, 0
    li      a3, 22
    bne     t0, t1, fail
    vcpop.m t0, v0
    li      t1, 2
    li      a3, 23
    bne     t0, t1, fail
    la      a0, M3B
    vle32.v v3, (a0)
    vmerge.vvm v2, v1, v3, v0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_MERGE
    li      a2, 4
    li      a3, 24
    jal     check_mem

    # --- 25: vredsum.vs (acc 100 + 1+2+3+4 = 110) ---
    la      a0, A
    vle32.v v1, (a0)
    li      a0, 100
    vmv.v.x v3, a0
    vredsum.vs v2, v1, v3
    vmv.x.s t0, v2
    li      t1, 110
    li      a3, 25
    bne     t0, t1, fail

    # --- 26: vwaddu.vv (wide) ---
    la      a0, A
    vle32.v v1, (a0)
    la      a0, B
    vle32.v v3, (a0)
    vwaddu.vv v8, v1, v3
    la      a0, R
    vse64.v v8, (a0)
    la      a0, R
    la      a1, EXP_WIDE
    li      a2, 8
    li      a3, 26
    jal     check_mem

    # --- 27: vslideup / vslidedown ---
    la      a0, A
    vle32.v v1, (a0)
    li      a0, 9
    vmv.v.x v2, a0
    li      a0, 2
    vslideup.vx v2, v1, a0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_SLIDEUP
    li      a2, 4
    li      a3, 27
    jal     check_mem
    li      a0, 1
    vslidedown.vx v2, v1, a0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_SLIDEDN
    li      a2, 4
    li      a3, 28
    jal     check_mem

    # --- 29: vrgather.vv (indices 3,2,1,0) ---
    la      a0, REV
    vle32.v v3, (a0)
    vrgather.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_GATHER
    li      a2, 4
    li      a3, 29
    jal     check_mem

    # --- 30: vsetivli (avl 3, e8/m2 -> vl 3) ---
    vsetivli t0, 3, e8, m2, tu, mu
    li      t1, 3
    li      a3, 30
    bne     t0, t1, fail
    # --- 31: vsetvl (avl 5, e16/m1 -> vl 5) ---
    li      a0, 5
    li      a1, 8                # vtype e16, m1
    vsetvl  t0, a0, a1
    li      t1, 5
    li      a3, 31
    bne     t0, t1, fail

    # --- 32: vstart resume (elements 0,1 undisturbed) ---
    vsetvli t0, x0, e32, m1, ta, ma
    la      a0, A
    vle32.v v1, (a0)
    la      a0, B
    vle32.v v3, (a0)
    li      a0, 9
    vmv.v.x v2, a0
    li      a0, 2
    csrw    vstart, a0
    vadd.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_VSTART
    li      a2, 4
    li      a3, 32
    jal     check_mem
    csrr    t0, vstart
    li      t1, 0
    li      a3, 33
    bne     t0, t1, fail

    # --- 34: vlm.v / vsm.v round trip (mask 0b1010) ---
    la      a0, MASKB
    vlm.v   v0, (a0)
    vcpop.m t0, v0
    li      t1, 2
    li      a3, 34
    bne     t0, t1, fail
    la      a0, R
    vsm.v   v0, (a0)
    la      a0, R
    lbu     t0, 0(a0)
    li      t1, 0x0a
    li      a3, 35
    bne     t0, t1, fail

    # --- 36: vnsrl.wi (e32 [256,512,768,1024] >> 8, e16) ---
    vsetvli t0, x0, e32, m1, ta, ma
    la      a0, BIG
    vle32.v v4, (a0)
    vsetvli t0, x0, e16, m1, ta, ma
    vnsrl.wi v2, v4, 8
    la      a0, R
    vse16.v v2, (a0)
    la      a0, R
    la      a1, EXP_NSRL
    li      a2, 2
    li      a3, 36
    jal     check_mem

    # --- 37: vcompress.vm (mask 0b0101) ---
    vsetvli t0, x0, e32, m1, ta, ma
    la      a0, A
    vle32.v v1, (a0)
    la      a0, MASKB2
    vlm.v   v0, (a0)
    vcompress.vm v2, v1, v0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_COMPRESS
    li      a2, 2
    li      a3, 37
    jal     check_mem

    # --- 38: vfadd.vv e16 (1.0+1.0, 2.0+1.0, ... 8.0+1.0) ---
    vsetvli t0, x0, e16, m1, ta, ma
    la      a0, F16A
    vle16.v v1, (a0)
    la      a0, F16B
    vle16.v v3, (a0)
    vfadd.vv v2, v1, v3
    la      a0, R
    vse16.v v2, (a0)
    la      a0, R
    la      a1, F16ADD
    li      a2, 4
    li      a3, 38
    jal     check_mem

    # --- 39: vsetvli e8/mf2 -> VLMAX 8 ---
    vsetvli t0, x0, e8, mf2, ta, ma
    li      t1, 8
    li      a3, 39
    bne     t0, t1, fail

    # --- 40: vlenb CSR == 16 ---
    csrr    t0, vlenb
    li      t1, 16
    li      a3, 40
    bne     t0, t1, fail

    # --- 41: vmul.vv ---
    vsetvli t0, x0, e32, m1, ta, ma
    la      a0, A
    vle32.v v1, (a0)
    la      a0, B
    vle32.v v3, (a0)
    vmul.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_MUL
    li      a2, 4
    li      a3, 41
    jal     check_mem

    # --- 42: vmulh.vv (high bits, signed) ---
    la      a0, MULH_A
    vle32.v v1, (a0)
    la      a0, MULH_B
    vle32.v v3, (a0)
    vmulh.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_MULH
    li      a2, 4
    li      a3, 42
    jal     check_mem

    # --- 43: vsmul.vv (RNE rounding) ---
    vsmul.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_VSMUL
    li      a2, 4
    li      a3, 43
    jal     check_mem

    # --- 44: vmacc.vv (vd preset 100) ---
    la      a0, A
    vle32.v v1, (a0)
    la      a0, B
    vle32.v v3, (a0)
    li      a0, 100
    vmv.v.x v2, a0
    vmacc.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_VMACC
    li      a2, 4
    li      a3, 44
    jal     check_mem

    # --- 45: vmadd.vv (vd = vs1*vd + vs2) ---
    li      a0, 100
    vmv.v.x v2, a0
    vmadd.vv v2, v3, v1
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_VMADD
    li      a2, 4
    li      a3, 45
    jal     check_mem

    # --- 46: vfmadd.vv (vd = vs1*vd + vs2, f32) ---
    la      a0, F32A
    vle32.v v1, (a0)
    la      a0, F32B
    vle32.v v3, (a0)
    li      a0, 0x41200000       # 10.0f
    vmv.v.x v2, a0
    vfmadd.vv v2, v3, v1
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_FMADD
    li      a2, 4
    li      a3, 46
    jal     check_mem

    # --- 47: vfsgnj.vv (sign of vs1, magnitude of vs2) ---
    la      a0, F32A
    vle32.v v1, (a0)
    la      a0, SGN
    vle32.v v3, (a0)
    vfsgnj.vv v2, v1, v3
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_SGNJ
    li      a2, 4
    li      a3, 47
    jal     check_mem

    # --- 48: vfmv.f.s / vfmv.s.f round trip ---
    la      a0, F32A
    vle32.v v1, (a0)
    vfmv.f.s f10, v1
    li      a0, 0
    vmv.v.x v2, a0
    vfmv.s.f v2, f10
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    lw      t0, 0(a0)
    li      t1, 0x3fc00000       # 1.5f
    li      a3, 48
    bne     t0, t1, fail

    # --- 49: vfmerge.vfm (mask 0b0101, f10 = 7.5) ---
    li      a0, 0x40f00000       # 7.5f
    fmv.w.x f10, a0
    la      a0, F32A
    vle32.v v1, (a0)
    la      a0, MASKB2
    vlm.v   v0, (a0)
    vfmerge.vfm v2, v1, f10, v0
    la      a0, R
    vse32.v v2, (a0)
    la      a0, R
    la      a1, EXP_MERGEF
    li      a2, 4
    li      a3, 49
    jal     check_mem

    # --- 50: vfwmul.vv (e32 -> f64) ---
    la      a0, F32A
    vle32.v v1, (a0)
    la      a0, F32B
    vle32.v v3, (a0)
    vfwmul.vv v8, v1, v3
    la      a0, R
    vse64.v v8, (a0)
    la      a0, R
    la      a1, EXP_FWMUL
    li      a2, 8
    li      a3, 50
    jal     check_mem

    # --- 51: vfwadd.vv (e32 -> f64) ---
    vfwadd.vv v8, v1, v3
    la      a0, R
    vse64.v v8, (a0)
    la      a0, R
    la      a1, EXP_FWADD
    li      a2, 8
    li      a3, 51
    jal     check_mem

    j       pass

    .section .data
A:          .word 1, 2, 3, 4
B:          .word 10, 20, 30, 40
C:          .word 1, 10, 2, 20, 3, 30, 4, 40
STRIDE:     .word 100, 0, 200, 0, 300, 0, 400, 0
IDX:        .word 0, 8, 16, 24
NEG:        .word -8, -4, -2, -1
TWO:        .word 2, 2, 2, 2
M3:         .word 1, 99, 3, 99
M3B:        .word 10, 99, 30, 99
REV:        .word 3, 2, 1, 0
BIG:        .word 256, 512, 768, 1024
MASKB:      .byte 0x0a
MASKB2:     .byte 0x05
F32A:       .word 0x3fc00000, 0x40200000, 0x40600000, 0x40900000
F32B:       .word 0x40000000, 0x40000000, 0x40000000, 0x40000000
F16A:       .half 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800
F16B:       .half 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00
SGN:        .word 0xc0000000, 0x40000000, 0xc0000000, 0x40000000
MULH_A:     .word 0x40000000, 0x40000000, 0xc0000000, 0xc0000000
MULH_B:     .word 2, 3, 2, 3
EXP_MULH:   .word 0, 0, -1, -1
EXP_VSMUL:  .word 0, 1, 0, -1
EXP_VMACC:  .word 110, 140, 190, 260
EXP_VMADD:  .word 1001, 2002, 3003, 4004
EXP_FMADD:  .word 0x41ac0000, 0x41b40000, 0x41bc0000, 0x41c40000
EXP_SGNJ:   .word 0xbfc00000, 0x40200000, 0xc0600000, 0x40900000
EXP_MERGEF: .word 0x40f00000, 0x40200000, 0x40f00000, 0x40900000
EXP_FWMUL:  .word 0, 0x40080000, 0, 0x40140000, 0, 0x401c0000, 0, 0x40220000
EXP_FWADD:  .word 0, 0x400c0000, 0, 0x40120000, 0, 0x40160000, 0, 0x401a0000
ZERO4:      .word 0, 0, 0, 0
EXP_ADD:    .word 11, 22, 33, 44
EXP_SUB:    .word -9, -18, -27, -36
EXP_ADDX:   .word 101, 102, 103, 104
EXP_ADDI:   .word -2, -1, 0, 1
EXP_MUL:    .word 10, 40, 90, 160
EXP_OR:     .word 0xf1, 0xf2, 0xf3, 0xf4
EXP_MINU:   .word 1, 2, 2, 2
EXP_MAXU:   .word 2, 2, 3, 4
EXP_SLL:    .word 2, 8, 24, 64
EXP_SRL:    .word 0, 1, 1, 2
EXP_SRA:    .word -4, -2, -1, -1
EXP_STRIDE: .word 100, 200, 300, 400
EXP_SEG_A:  .word 1, 2, 3, 4
EXP_SEG_B:  .word 10, 20, 30, 40
F32ADD:     .word 0x40600000, 0x40900000, 0x40b00000, 0x40d00000
F32MUL:     .word 0x40400000, 0x40a00000, 0x40e00000, 0x41100000
EXP_MERGE:  .word 10, 2, 30, 4
EXP_WIDE:   .word 11, 0, 22, 0, 33, 0, 44, 0
EXP_SLIDEUP: .word 9, 9, 1, 2
EXP_SLIDEDN: .word 2, 3, 4, 0
EXP_GATHER: .word 4, 3, 2, 1
EXP_VSTART: .word 9, 9, 33, 44
EXP_NSRL:   .word 0x00020001, 0x00040003
EXP_COMPRESS: .word 1, 3
F16ADD:     .word 0x42004000, 0x45004400, 0x47004600, 0x48804800

    .section .bss
R:          .space 128

    .section .tohost
    .globl tohost
tohost:     .dword 0
