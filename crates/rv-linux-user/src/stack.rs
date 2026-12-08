//! Initial stack and auxv for a freshly loaded program.
//!
//! Standard Linux layout, built downward from the top of guest
//! memory (low addresses first):
//!
//! ```text
//! sp -> argc
//!        argv[0] ... argv[argc-1]
//!        NULL
//!        envp[0] ... envp[n-1]
//!        NULL
//!        auxv pairs (type, value) ... AT_NULL
//!        <padding to 16-byte alignment>
//!        argv / envp strings, 16 random bytes (AT_RANDOM)
//!        <- top of guest memory
//! ```
//!
//! The stack pointer is 16-byte aligned, as the RISC-V ABI requires.
//! `AT_RANDOM` points at 16 bytes read from `/dev/urandom` when
//! available; the fallback is a fixed seed (documented in the code —
//! randomness here is only used for stack canaries and the like, so a
//! fixed fallback degrades gracefully rather than failing the load).

use crate::elf::LoadInfo;
use rv_core::mmu::{FlatMemory, Perms};

/// Bytes reserved for the stack (mapped RW at load time).
pub const STACK_SIZE: u64 = 8 * 1024 * 1024;

/// auxv types (from `linux/elf.h`).
pub const AT_NULL: u64 = 0;
pub const AT_PHDR: u64 = 3;
pub const AT_PHENT: u64 = 4;
pub const AT_PHNUM: u64 = 5;
pub const AT_PAGESZ: u64 = 6;
pub const AT_ENTRY: u64 = 9;
pub const AT_HWCAP: u64 = 16;
pub const AT_CLKTCK: u64 = 17;
pub const AT_RANDOM: u64 = 25;

/// Page size reported to the guest.
pub const PAGE_SIZE: u64 = 4096;

/// Result of building the initial stack.
#[derive(Debug, Clone, Copy)]
pub struct InitialStack {
    /// Stack pointer (points at `argc`).
    pub sp: u64,
    /// Address of the `argv` array (`sp + 8`).
    pub argv: u64,
    /// Address of the 16 `AT_RANDOM` bytes.
    pub random_addr: u64,
}

/// 16 random bytes for `AT_RANDOM`: `/dev/urandom` when readable,
/// otherwise a fixed seed. The fallback is deterministic by design —
/// see the module docs. Note: `/dev/urandom` never EOFs, so read
/// exactly 16 bytes — never `std::fs::read` the whole file.
fn random_bytes() -> [u8; 16] {
    use std::io::Read;
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let mut out = [0u8; 16];
        if f.read_exact(&mut out).is_ok() {
            return out;
        }
    }
    // Fixed fallback seed (documented, deterministic).
    *b"rv64-emu-seed!\0\0"
}

/// A downward-growing stack builder over guest memory.
struct StackBuilder<'a> {
    mem: &'a mut FlatMemory,
    sp: u64,
}

impl<'a> StackBuilder<'a> {
    fn push_bytes(&mut self, bytes: &[u8]) -> u64 {
        self.sp -= bytes.len() as u64;
        let ok = self.mem.write_bytes(self.sp, bytes);
        debug_assert!(ok, "stack write out of range at {:#x}", self.sp);
        self.sp
    }

    fn push_u64(&mut self, value: u64) -> u64 {
        self.push_bytes(&value.to_le_bytes())
    }

    fn align_down(&mut self, align: u64) {
        self.sp &= !(align - 1);
    }
}

/// Build the initial stack at the top of guest memory and return the
/// stack pointer. `stack_top` is the (page-aligned) address the stack
/// grows down from — normally the top of the `FlatMemory` region minus
/// one guard page. `phdr_addr` is the `AT_PHDR` value from the ELF
/// loader (`None` omits the entry).
pub fn setup_stack(
    mem: &mut FlatMemory,
    stack_top: u64,
    argv: &[String],
    envp: &[String],
    info: &LoadInfo,
) -> InitialStack {
    // Map the stack pages RW before writing anything, and unmap the
    // guard page above the stack top (in the real flow the loader
    // already unmapped everything; this also holds when setup_stack
    // is used on fresh memory).
    mem.map(stack_top - STACK_SIZE, STACK_SIZE, Perms::RW);
    mem.unmap(stack_top, PAGE_SIZE);

    let mut b = StackBuilder { mem, sp: stack_top };

    // Strings first (highest addresses): random bytes, then env
    // strings, then argv strings. Keep their addresses for the
    // pointer arrays below.
    let random = random_bytes();
    let random_addr = b.push_bytes(&random);
    let mut env_addrs = Vec::with_capacity(envp.len());
    for env in envp.iter().rev() {
        let bytes = env.as_bytes();
        let mut s = Vec::with_capacity(bytes.len() + 1);
        s.extend_from_slice(bytes);
        s.push(0);
        env_addrs.push(b.push_bytes(&s));
    }
    env_addrs.reverse();
    let mut argv_addrs = Vec::with_capacity(argv.len());
    for arg in argv.iter().rev() {
        let bytes = arg.as_bytes();
        let mut s = Vec::with_capacity(bytes.len() + 1);
        s.extend_from_slice(bytes);
        s.push(0);
        argv_addrs.push(b.push_bytes(&s));
    }
    argv_addrs.reverse();

    // Align the (future) sp to 16 bytes. Everything pushed after
    // this point is 8 bytes, so keep the count even: the pushes are
    // 2 (AT_NULL pair) + 2 per auxv entry + 1 (envp NULL) + envp.len()
    // + 1 (argv NULL) + argv.len() + 1 (argc) — even iff
    // envp.len() + argv.len() is odd. Pad with one extra word when
    // it is even, so the final sp stays 16-byte aligned.
    b.align_down(16);
    if (envp.len() + argv.len()).is_multiple_of(2) {
        b.push_u64(0);
    }

    // auxv, pushed in reverse so AT_NULL ends up highest and the
    // first entry lowest.
    let mut auxv: Vec<(u64, u64)> = vec![
        (AT_PHENT, info.phentsize),
        (AT_PHNUM, info.phnum),
        (AT_PAGESZ, PAGE_SIZE),
        (AT_HWCAP, 0),
        (AT_CLKTCK, 100),
        (AT_RANDOM, random_addr),
        (AT_ENTRY, info.entry),
    ];
    if let Some(phdr) = info.phdr_addr {
        auxv.insert(0, (AT_PHDR, phdr));
    }
    b.push_u64(0);
    b.push_u64(AT_NULL);
    for (ty, val) in auxv.iter().rev() {
        b.push_u64(*val);
        b.push_u64(*ty);
    }

    // envp pointers + NULL terminator.
    b.push_u64(0);
    for addr in env_addrs.iter().rev() {
        b.push_u64(*addr);
    }
    // argv pointers + NULL terminator.
    b.push_u64(0);
    for addr in argv_addrs.iter().rev() {
        b.push_u64(*addr);
    }
    // argc.
    let argc_addr = b.push_u64(argv.len() as u64);

    InitialStack {
        sp: argc_addr,
        argv: argc_addr + 8,
        random_addr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rv_core::MemoryBus;

    fn mem() -> FlatMemory {
        FlatMemory::new(0, 0x1000_0000)
    }

    fn read_u64_at(mem: &FlatMemory, addr: u64) -> u64 {
        let mut buf = [0u8; 8];
        assert!(mem.read_bytes(addr, &mut buf), "read at {addr:#x}");
        u64::from_le_bytes(buf)
    }

    fn read_cstr(mem: &FlatMemory, addr: u64) -> String {
        let mut bytes = Vec::new();
        let mut a = addr;
        loop {
            let mut b = [0u8; 1];
            assert!(mem.read_bytes(a, &mut b));
            if b[0] == 0 {
                break;
            }
            bytes.push(b[0]);
            a += 1;
        }
        String::from_utf8(bytes).unwrap()
    }

    fn info(phdr_addr: Option<u64>, phnum: u64, entry: u64) -> LoadInfo {
        LoadInfo {
            entry,
            segments: vec![],
            phdr_addr,
            phentsize: 56,
            phnum,
            brk: 0,
        }
    }

    #[test]
    fn layout_sp_alignment_and_argv_envp() {
        let mut m = mem();
        let stack_top = 0x1000_0000 - 0x1000;
        let argv = vec!["prog".to_string(), "hello".to_string(), "world".to_string()];
        let envp = vec!["FOO=bar".to_string(), "BAZ=qux".to_string()];
        let st = setup_stack(
            &mut m,
            stack_top,
            &argv,
            &envp,
            &info(Some(0x10040), 2, 0x10000),
        );

        // sp is 16-byte aligned and points at argc.
        assert_eq!(st.sp % 16, 0);
        assert_eq!(read_u64_at(&m, st.sp), 3);
        // argv pointers + strings.
        assert_eq!(st.argv, st.sp + 8);
        let mut got = Vec::new();
        for i in 0..3 {
            got.push(read_cstr(&m, read_u64_at(&m, st.argv + (i * 8) as u64)));
        }
        assert_eq!(got, argv);
        assert_eq!(read_u64_at(&m, st.argv + 24), 0); // argv NULL
                                                      // envp follows the argv NULL.
        let envp_addr = st.argv + 32;
        let mut got_env = Vec::new();
        for i in 0..2 {
            got_env.push(read_cstr(&m, read_u64_at(&m, envp_addr + (i * 8) as u64)));
        }
        assert_eq!(got_env, envp);
        assert_eq!(read_u64_at(&m, envp_addr + 16), 0); // envp NULL
    }

    #[test]
    fn auxv_has_phdr_entry_and_null() {
        let mut m = mem();
        let stack_top = 0x1000_0000 - 0x1000;
        let st = setup_stack(
            &mut m,
            stack_top,
            &["prog".to_string()],
            &[],
            &info(Some(0x10040), 2, 0x10000),
        );
        // auxv starts after argc + argv[0] + NULL + envp NULL.
        let mut addr = st.sp + 8 + 8 + 8 + 8;
        let mut entries = Vec::new();
        loop {
            let ty = read_u64_at(&m, addr);
            let val = read_u64_at(&m, addr + 8);
            entries.push((ty, val));
            addr += 16;
            if ty == AT_NULL {
                break;
            }
            assert!(entries.len() < 32, "auxv ran away");
        }
        assert_eq!(entries.last(), Some(&(AT_NULL, 0)));
        let get = |ty| entries.iter().find(|(t, _)| *t == ty).map(|(_, v)| *v);
        assert_eq!(get(AT_PHDR), Some(0x10040));
        assert_eq!(get(AT_PHENT), Some(56));
        assert_eq!(get(AT_PHNUM), Some(2));
        assert_eq!(get(AT_PAGESZ), Some(4096));
        assert_eq!(get(AT_ENTRY), Some(0x10000));
        // AT_RANDOM points at 16 bytes inside the stack region.
        let rand = get(AT_RANDOM).expect("AT_RANDOM");
        assert!(rand >= st.sp && rand < stack_top);
        let mut buf = [0u8; 16];
        assert!(m.read_bytes(rand, &mut buf));
    }

    #[test]
    fn stack_is_writable_and_top_guard_unmapped() {
        let mut m = mem();
        let stack_top = 0x1000_0000 - 0x1000;
        setup_stack(
            &mut m,
            stack_top,
            &["p".to_string()],
            &[],
            &info(None, 1, 0x10000),
        );
        // The guard page above the stack top faults.
        assert!(m.read_u8(stack_top).is_err());
        // Stack pages are RW.
        assert!(m.write_u8(stack_top - 8, 0x42).is_ok());
    }
}
