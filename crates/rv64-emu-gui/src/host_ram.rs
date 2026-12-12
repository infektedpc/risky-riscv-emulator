//! Host RAM detection for the guest-RAM slider.
//!
//! The GUI is Linux-only, so the host's total RAM comes from
//! `/proc/meminfo` (`MemTotal`). The slider offers fixed steps up
//! to a cap derived from the host total, so the guest can never
//! be sized to eat the host OS's RAM.
//!
//! Reserve rule: the host keeps `max(2 GiB, 25% of total RAM)`.
//! The guest max is `total - reserve`, floored at the 128 MiB
//! default so the slider always has at least its first step.
//! When the host total cannot be read, the absolute step list
//! (up to 4 GiB) is offered as-is.

/// Guest RAM steps the slider offers, in MiB.
pub const RAM_STEPS_MB: &[u64] = &[128, 256, 512, 1024, 2048, 4096];

/// Default guest RAM, in MiB — the emulator's long-standing
/// fixed size, unchanged by the slider.
pub const RAM_DEFAULT_MB: u64 = 128;

/// Host RAM kept for the OS, in MiB: 2 GiB, or a quarter of the
/// host total, whichever is larger.
pub fn reserve_mb(total_mb: u64) -> u64 {
    (2 * 1024).max(total_mb / 4)
}

/// Largest guest RAM, in MiB, for a host with `total_mb` MiB.
/// Never below the default, so the slider always has a step.
pub fn max_guest_mb(total_mb: u64) -> u64 {
    total_mb
        .saturating_sub(reserve_mb(total_mb))
        .max(RAM_DEFAULT_MB)
}

/// Host RAM left over with a `guest_mb` guest on a `total_mb`
/// host — the Hardware → Memory "preserved for the host"
/// readout, which follows the slider while it drags. At the
/// max guest size this equals [`reserve_mb`] (unless the max
/// was floored at the default on a tiny host); a hand-edited
/// guest larger than the host saturates at zero rather than
/// wrapping.
pub fn preserved_for_host_mb(total_mb: u64, guest_mb: u64) -> u64 {
    total_mb.saturating_sub(guest_mb)
}

/// Slider steps for a host with `total_mb` MiB (`None` = the
/// host total could not be read): the fixed steps, capped at the
/// guest max. Unknown host RAM offers the full list — its top
/// step is 4 GiB, a sane absolute cap without host information.
pub fn steps_for_host(total_mb: Option<u64>) -> Vec<u64> {
    let max = total_mb.map_or(*RAM_STEPS_MB.last().unwrap(), max_guest_mb);
    RAM_STEPS_MB
        .iter()
        .copied()
        .filter(|&step| step <= max)
        .collect()
}

/// Parse `MemTotal` (kB) out of `/proc/meminfo` text, as MiB.
/// Returns `None` when the line is missing or unparsable.
pub fn parse_mem_total_mb(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        let Some(rest) = line.strip_prefix("MemTotal:") else {
            continue;
        };
        let kb: u64 = rest.trim().strip_suffix("kB")?.trim().parse().ok()?;
        return Some(kb / 1024);
    }
    None
}

/// Read the host's total RAM from `/proc/meminfo`, in MiB.
/// `None` when the file cannot be read or has no `MemTotal`.
pub fn host_total_mb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_total_mb(&text)
}

/// Short label for a size in MiB: "128 MiB", "512 MiB", "1 GiB",
/// "2 GiB", "12 GiB".
pub fn ram_label(mb: u64) -> String {
    if mb >= 1024 && mb.is_multiple_of(1024) {
        format!("{} GiB", mb / 1024)
    } else {
        format!("{mb} MiB")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mem_total_reads_kb_line() {
        let meminfo = "MemTotal:       16384000 kB\nMemFree:         1234567 kB\n";
        assert_eq!(parse_mem_total_mb(meminfo), Some(16000));
        // MemTotal need not be the first line: other lines are
        // skipped, not a reason to give up.
        let meminfo = "MemFree:         1234567 kB\nMemTotal:        8192000 kB\n";
        assert_eq!(parse_mem_total_mb(meminfo), Some(8000));
        // No MemTotal line, and a garbled one, both read as none.
        assert_eq!(parse_mem_total_mb("MemFree: 1 kB\n"), None);
        assert_eq!(parse_mem_total_mb("MemTotal: lots kB\n"), None);
        assert_eq!(parse_mem_total_mb("MemTotal: 16384000\n"), None);
    }

    #[test]
    fn reserve_keeps_two_gib_or_a_quarter() {
        // 16 GiB host: a quarter (4 GiB) beats the 2 GiB floor.
        assert_eq!(reserve_mb(16384), 4096);
        // 8 GiB host: a quarter is exactly the 2 GiB floor.
        assert_eq!(reserve_mb(8192), 2048);
        // 4 GiB host: the floor wins over the quarter (1 GiB).
        assert_eq!(reserve_mb(4096), 2048);
    }

    #[test]
    fn max_guest_leaves_the_reserve_and_floors_at_default() {
        assert_eq!(max_guest_mb(16384), 12288);
        assert_eq!(max_guest_mb(8192), 6144);
        assert_eq!(max_guest_mb(4096), 2048);
        // A tiny host still offers the default step, never zero.
        assert_eq!(max_guest_mb(1024), 128);
        assert_eq!(max_guest_mb(0), 128);
    }

    #[test]
    fn preserved_for_host_follows_the_guest_size() {
        // 16 GiB host: preserved shrinks as the guest grows,
        // and at the max guest it is exactly the reserve.
        assert_eq!(preserved_for_host_mb(16384, 128), 16256);
        assert_eq!(preserved_for_host_mb(16384, 512), 15872);
        assert_eq!(
            preserved_for_host_mb(16384, max_guest_mb(16384)),
            reserve_mb(16384)
        );
        assert_eq!(
            preserved_for_host_mb(4096, max_guest_mb(4096)),
            reserve_mb(4096)
        );
        // A hand-edited guest larger than the host saturates.
        assert_eq!(preserved_for_host_mb(2048, 4096), 0);
    }

    #[test]
    fn steps_capped_by_host_max() {
        // 16 GiB host: every step fits under the 12 GiB max.
        assert_eq!(
            steps_for_host(Some(16384)),
            vec![128, 256, 512, 1024, 2048, 4096]
        );
        // 4 GiB host: max guest is 2 GiB, so 4 GiB is cut.
        assert_eq!(steps_for_host(Some(4096)), vec![128, 256, 512, 1024, 2048]);
        // 2 GiB host: max guest floors at 128 MiB — one step.
        assert_eq!(steps_for_host(Some(2048)), vec![128]);
        // Unknown host: the full list, capped at 4 GiB by design.
        assert_eq!(steps_for_host(None), vec![128, 256, 512, 1024, 2048, 4096]);
    }

    #[test]
    fn ram_label_uses_gib_on_whole_gib() {
        assert_eq!(ram_label(128), "128 MiB");
        assert_eq!(ram_label(512), "512 MiB");
        assert_eq!(ram_label(1024), "1 GiB");
        assert_eq!(ram_label(2048), "2 GiB");
        assert_eq!(ram_label(12288), "12 GiB");
    }
}
