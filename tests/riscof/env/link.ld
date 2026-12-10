/* RISCOF-era linker script for risky. RAM is 128 MiB at
   0x80000000, matching the system emulator's default RAM size.
   The signature section sits between .data and the end so the
   DUT plugin can dump it with --sig-dump; .tohost holds the
   tohost word the test's RVMODEL_HALT writes. */
OUTPUT_ARCH( "riscv" )
ENTRY(rvtest_entry_point)

MEMORY
{
  ram (rwx) : ORIGIN = 0x80000000, LENGTH = 0x08000000
}

SECTIONS
{
  . = 0x80000000;
  .text.init : { *(.text.init) } > ram
  . = ALIGN(0x1000);
  .tohost : { *(.tohost) } > ram
  . = ALIGN(0x1000);
  .text : { *(.text) } > ram
  . = ALIGN(0x1000);
  .data : { *(.data) } > ram
  .data.string : { *(.data.string) } > ram
  .bss : { *(.bss) } > ram
  . = ALIGN(0x1000);
  .signature : {
    __begin_signature = .;
    *(.signature)
    __end_signature = .;
  } > ram
  _end = .;
}

/* The test's signature symbols (the RISCOF-era suite defines
   begin_signature/end_signature in its own headers); keep the
   linker-provided aliases as a fallback for run-one.sh. */
PROVIDE(begin_signature = __begin_signature);
PROVIDE(end_signature = __end_signature);
