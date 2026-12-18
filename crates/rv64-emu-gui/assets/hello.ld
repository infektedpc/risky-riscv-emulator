/* Linker script for the demo hello guest (see hello.S). */
ENTRY(_start)
SECTIONS
{
  . = 0x80000000;
  .text : { *(.text) }
  .rodata : { *(.rodata) }
}
