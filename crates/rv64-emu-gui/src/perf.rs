//! Performance sampling (stage 6): every number the
//! Performance tab and the status bar show, measured.
//!
//! One tracker feeds both, so they can never disagree:
//!
//! * **Throughput MIPS** — exponentially smoothed rate from
//!   total (all-hart) retired-instruction deltas between
//!   status snapshots, over wall time. This replaces the
//!   stage-1 status-bar tracker, which read hart 0 only;
//!   single-hart numbers are identical, multi-hart numbers
//!   are now the machine's total throughput.
//! * **Last-minute chart** — completed one-second buckets of
//!   measured MIPS (instructions retired in that second),
//!   newest last, at most [`CHART_SECONDS`] of them. Paused
//!   seconds close as 0: the chart is wall time, honestly.
//! * **Per-hart share** — each hart's share of instructions
//!   retired over a trailing window (up to
//!   [`SHARE_WINDOW`]), from per-hart counters snapshotted
//!   at bucket boundaries. It is a share of retired
//!   instructions, not a busy fraction; the UI labels it so.
//! * **Retired since load** — total retired minus the total
//!   at the first status after the load (a checkpoint
//!   restore therefore counts from the restore, not from
//!   the snapshot's original boot). Reset on load, Stop and
//!   machine switch: samples never blend two guests.
//! * **Host CPU** — this process's user+system CPU time from
//!   `/proc/self/stat` over wall time, as a percentage of
//!   one core (parallel harts can exceed 100%). The clock
//!   tick rate comes from `sysconf(_SC_CLK_TCK)`, not a
//!   guess.
//!
//! All methods take the current [`Instant`] so the math is
//! testable headlessly with synthetic time.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Seconds of throughput history the chart keeps.
pub const CHART_SECONDS: usize = 60;

/// Trailing window for per-hart retired-instruction shares.
pub const SHARE_WINDOW: Duration = Duration::from_secs(5);

/// Throughput / retired / per-hart / host-CPU sampler. The
/// shell feeds it every emulator status event
/// ([`PerfTracker::on_status`]) and ticks it on the UI poll
/// timer ([`PerfTracker::tick`]) so paused seconds still
/// close their chart buckets.
#[derive(Debug)]
pub struct PerfTracker {
    /// EMA throughput in MIPS (0 when not running / unprimed).
    mips: f64,
    /// A status baseline exists for the EMA.
    primed: bool,
    /// Total retired at the last status, and when.
    last_total: u64,
    last_at: Instant,
    /// Latest total retired (all harts).
    total: u64,
    /// Latest per-hart retired counters.
    last_hart: Vec<u64>,
    /// Total at the first status after load (retired-since-
    /// load base). `None` until that status arrives.
    base_total: Option<u64>,
    /// Completed one-second MIPS samples, oldest first.
    buckets: VecDeque<f64>,
    /// Start of the open bucket and the total then. Buckets
    /// only run while a guest is loaded (`bucket_primed`).
    bucket_start: Instant,
    bucket_start_total: u64,
    bucket_primed: bool,
    /// Per-hart counters at bucket boundaries (plus the
    /// prime), for trailing-window shares.
    hart_history: VecDeque<(Instant, Vec<u64>)>,
    host: HostCpu,
}

impl PerfTracker {
    pub fn new(now: Instant) -> Self {
        Self {
            mips: 0.0,
            primed: false,
            last_total: 0,
            last_at: now,
            total: 0,
            last_hart: Vec::new(),
            base_total: None,
            buckets: VecDeque::new(),
            bucket_start: now,
            bucket_start_total: 0,
            bucket_primed: false,
            hart_history: VecDeque::new(),
            host: HostCpu::new(),
        }
    }

    /// Forget the guest: load, Stop and machine switch all
    /// reset, so samples never blend two guests or two
    /// machines. The host-CPU sampler is process-wide truth
    /// and keeps its baseline.
    pub fn reset(&mut self, now: Instant) {
        self.mips = 0.0;
        self.primed = false;
        self.last_total = 0;
        self.last_at = now;
        self.total = 0;
        self.last_hart.clear();
        self.base_total = None;
        self.buckets.clear();
        self.bucket_start = now;
        self.bucket_start_total = 0;
        self.bucket_primed = false;
        self.hart_history.clear();
    }

    /// Feed one emulator status event: per-hart retired
    /// counters and whether the guest is running.
    pub fn on_status(&mut self, now: Instant, hart_instret: &[u64], running: bool) {
        let total: u64 = hart_instret.iter().sum();
        if self.primed && total < self.last_total {
            // Counter went backwards: a fresh guest arrived
            // without a reset reaching us first. Re-base
            // everything rather than showing a negative rate
            // or a blended chart.
            self.reset(now);
        }
        if !self.primed {
            self.primed = true;
            self.last_total = total;
            self.last_at = now;
            if self.base_total.is_none() {
                self.base_total = Some(total);
            }
            self.bucket_start = now;
            self.bucket_start_total = total;
            self.bucket_primed = true;
            self.hart_history.clear();
            self.hart_history.push_back((now, hart_instret.to_vec()));
        } else if running {
            let dt = now.duration_since(self.last_at).as_secs_f64();
            if dt > 0.0 && total >= self.last_total {
                let instant = (total - self.last_total) as f64 / dt / 1.0e6;
                self.mips = if self.mips == 0.0 {
                    instant
                } else {
                    self.mips * 0.7 + instant * 0.3
                };
            }
        }
        if !running {
            // Paused / finished: no live rate to show.
            self.mips = 0.0;
        }
        self.total = total;
        self.last_total = total;
        self.last_at = now;
        self.last_hart = hart_instret.to_vec();
        self.close_buckets(now);
    }

    /// UI poll tick: close any elapsed chart seconds (paused
    /// time closes as 0 MIPS) and sample host CPU.
    pub fn tick(&mut self, now: Instant) {
        self.close_buckets(now);
        self.host.sample(now);
    }

    /// Close whole elapsed seconds into chart buckets. When
    /// several seconds elapsed between calls (UI stall), the
    /// measured instructions are spread evenly over them —
    /// the average rate for the gap, repeated — rather than
    /// spiking one bucket and zeroing the rest.
    fn close_buckets(&mut self, now: Instant) {
        if !self.bucket_primed {
            return;
        }
        let whole = now.duration_since(self.bucket_start).as_secs();
        if whole == 0 {
            return;
        }
        let delta = self.total.saturating_sub(self.bucket_start_total);
        let rate = delta as f64 / whole as f64 / 1.0e6;
        for _ in 0..whole.min(CHART_SECONDS as u64) {
            self.buckets.push_back(rate);
        }
        while self.buckets.len() > CHART_SECONDS {
            self.buckets.pop_front();
        }
        self.bucket_start += Duration::from_secs(whole);
        self.bucket_start_total = self.total;
        self.hart_history.push_back((now, self.last_hart.clone()));
        // Keep a little more than the share window.
        while self.hart_history.len() > CHART_SECONDS + 6 {
            self.hart_history.pop_front();
        }
        while let Some((at, _)) = self.hart_history.front() {
            if now.duration_since(*at) > Duration::from_secs(CHART_SECONDS as u64 + 5)
                && self.hart_history.len() > 1
            {
                self.hart_history.pop_front();
            } else {
                break;
            }
        }
    }

    /// Current smoothed throughput in MIPS (0 unless running).
    #[cfg(test)]
    pub fn mips(&self) -> f64 {
        self.mips
    }

    /// Status-bar / card label: a live rate only while
    /// running, an em dash otherwise — a paused guest's last
    /// rate is never presented as current.
    pub fn mips_label(&self, running: bool) -> String {
        if running && self.mips > 0.0 {
            format!("{:.1} MIPS", self.mips)
        } else {
            "— MIPS".to_string()
        }
    }

    /// Completed one-second MIPS samples, oldest first.
    pub fn chart(&self) -> &VecDeque<f64> {
        &self.buckets
    }

    /// Peak sample in the chart window (0 when empty).
    pub fn chart_peak(&self) -> f64 {
        self.buckets.iter().copied().fold(0.0, f64::max)
    }

    /// Instructions retired since the guest loaded (since
    /// the restore, for a restored checkpoint). `None`
    /// before the first status after a load/reset.
    pub fn retired_since_load(&self) -> Option<u64> {
        self.base_total.map(|base| self.total.saturating_sub(base))
    }

    /// Hart count of the latest status (0 = no guest).
    #[cfg(test)]
    pub fn harts(&self) -> usize {
        self.last_hart.len()
    }

    /// Each hart's share (0.0..=1.0) of instructions retired
    /// over the trailing window, plus the window's actual
    /// span in seconds. All-zero shares when nothing retired
    /// in the window (paused, or every hart idle in WFI).
    pub fn hart_shares(&self, now: Instant) -> (Vec<f64>, f64) {
        if self.last_hart.is_empty() {
            return (Vec::new(), 0.0);
        }
        // Baseline: the oldest boundary snapshot inside the
        // window; if every snapshot is older (long stall),
        // the newest one, so the window shrinks instead of
        // reaching back past it.
        let window_start = now.checked_sub(SHARE_WINDOW).unwrap_or(now);
        let baseline = self
            .hart_history
            .iter()
            .find(|(at, _)| *at >= window_start)
            .or_else(|| self.hart_history.back());
        let Some((base_at, base)) = baseline else {
            return (vec![0.0; self.last_hart.len()], 0.0);
        };
        let deltas: Vec<u64> = self
            .last_hart
            .iter()
            .enumerate()
            .map(|(i, &now_count)| match base.get(i) {
                Some(&then) => now_count.saturating_sub(then),
                None => 0,
            })
            .collect();
        let total: u64 = deltas.iter().sum();
        let span = now.duration_since(*base_at).as_secs_f64();
        if total == 0 {
            return (vec![0.0; self.last_hart.len()], span);
        }
        (
            deltas.iter().map(|&d| d as f64 / total as f64).collect(),
            span,
        )
    }

    /// This process's CPU use, percent of one core, over the
    /// last sample interval. `None` until two samples exist
    /// or `/proc/self/stat` cannot be read.
    pub fn host_cpu_percent(&self) -> Option<f64> {
        self.host.percent
    }
}

/// Process CPU sampler over `/proc/self/stat`.
#[derive(Debug)]
struct HostCpu {
    last_ticks: Option<u64>,
    last_at: Option<Instant>,
    percent: Option<f64>,
    ticks_per_sec: f64,
}

impl HostCpu {
    fn new() -> Self {
        Self {
            last_ticks: None,
            last_at: None,
            percent: None,
            ticks_per_sec: clock_ticks_per_sec(),
        }
    }

    /// Sample at most about once a second (the UI ticks far
    /// more often than the number can meaningfully change).
    fn sample(&mut self, now: Instant) {
        if let Some(last) = self.last_at {
            if now.duration_since(last) < Duration::from_millis(900) {
                return;
            }
        }
        let Some(ticks) = read_self_stat_ticks() else {
            return;
        };
        if let (Some(prev_ticks), Some(prev_at)) = (self.last_ticks, self.last_at) {
            let dt = now.duration_since(prev_at).as_secs_f64();
            if dt > 0.0 && ticks >= prev_ticks {
                self.percent = Some(cpu_percent(ticks - prev_ticks, self.ticks_per_sec, dt));
            }
        }
        self.last_ticks = Some(ticks);
        self.last_at = Some(now);
    }
}

/// CPU percent of one core from a tick delta over wall time.
fn cpu_percent(delta_ticks: u64, ticks_per_sec: f64, dt_secs: f64) -> f64 {
    if ticks_per_sec <= 0.0 || dt_secs <= 0.0 {
        return 0.0;
    }
    delta_ticks as f64 / ticks_per_sec / dt_secs * 100.0
}

/// User+system CPU ticks from `/proc/self/stat` text.
/// `comm` (field 2) is parenthesized and may contain spaces
/// and parentheses, so fields are counted from the last
/// `)`: what follows starts at field 3 (state), putting
/// utime (14) at index 11 and stime (15) at index 12.
pub fn parse_self_stat_ticks(text: &str) -> Option<u64> {
    let close = text.rfind(')')?;
    let fields: Vec<&str> = text[close + 1..].split_whitespace().collect();
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    Some(utime + stime)
}

fn read_self_stat_ticks() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/stat").ok()?;
    parse_self_stat_ticks(&text)
}

/// Clock ticks per second for `/proc` CPU accounting, from
/// the kernel via `sysconf` — measured, not assumed. Falls
/// back to the near-universal 100 only if sysconf fails.
fn clock_ticks_per_sec() -> f64 {
    // SAFETY: sysconf is a plain query with no side effects.
    let value = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if value > 0 {
        value as f64
    } else {
        100.0
    }
}

/// Thousands-separated count for the retired card:
/// `1234567` → `1,234,567`.
pub fn format_count(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t0() -> Instant {
        Instant::now()
    }

    #[test]
    fn mips_reports_rate_only_while_running() {
        let start = t0();
        let mut perf = PerfTracker::new(start);
        assert_eq!(perf.mips_label(false), "— MIPS");
        perf.on_status(start, &[1_000_000], true);
        assert_eq!(perf.mips_label(true), "— MIPS"); // one sample: no rate yet
        perf.on_status(start + Duration::from_millis(100), &[2_000_000], true);
        // 1M instructions in 0.1 s = 10 MIPS.
        assert_eq!(perf.mips_label(true), "10.0 MIPS");
        // Paused: the rate is not shown as if it were live.
        perf.on_status(start + Duration::from_millis(200), &[2_000_000], false);
        assert_eq!(perf.mips_label(false), "— MIPS");
        assert_eq!(perf.mips(), 0.0);
        // A counter going backwards (reload) resets the tracker.
        perf.on_status(start + Duration::from_millis(300), &[5], true);
        assert_eq!(perf.mips_label(true), "— MIPS");
    }

    #[test]
    fn mips_sums_all_harts() {
        let start = t0();
        let mut perf = PerfTracker::new(start);
        perf.on_status(start, &[0, 0], true);
        // Hart 0 retires 1M, hart 1 retires 3M, in 0.1 s:
        // total throughput 40 MIPS, not hart 0's 10.
        perf.on_status(
            start + Duration::from_millis(100),
            &[1_000_000, 3_000_000],
            true,
        );
        assert_eq!(perf.mips_label(true), "40.0 MIPS");
    }

    #[test]
    fn chart_buckets_close_per_second_and_pause_reads_zero() {
        let start = t0();
        let mut perf = PerfTracker::new(start);
        perf.on_status(start, &[0], true);
        // 5M instructions in the first second.
        perf.on_status(start + Duration::from_millis(500), &[5_000_000], true);
        assert!(perf.chart().is_empty(), "second not complete yet");
        perf.tick(start + Duration::from_secs(1));
        assert_eq!(perf.chart().len(), 1);
        assert!((perf.chart()[0] - 5.0).abs() < 1e-9);
        // Paused: no more instructions; the next second
        // closes as an honest 0 via tick alone.
        perf.on_status(start + Duration::from_secs(1), &[5_000_000], false);
        perf.tick(start + Duration::from_secs(2));
        assert_eq!(perf.chart().len(), 2);
        assert_eq!(perf.chart()[1], 0.0);
        assert!((perf.chart_peak() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn chart_spreads_a_stall_evenly_and_caps_at_a_minute() {
        let start = t0();
        let mut perf = PerfTracker::new(start);
        perf.on_status(start, &[0], true);
        // UI stalls 4 s while 8M instructions retire: four
        // buckets of the 2 MIPS average, not one spike.
        perf.on_status(start + Duration::from_secs(4), &[8_000_000], true);
        assert_eq!(perf.chart().len(), 4);
        assert!(perf.chart().iter().all(|&v| (v - 2.0).abs() < 1e-9));
        // A 10-minute stall still caps the chart at 60.
        perf.tick(start + Duration::from_secs(4 + 600));
        assert_eq!(perf.chart().len(), CHART_SECONDS);
    }

    #[test]
    fn retired_since_load_bases_at_first_status() {
        let start = t0();
        let mut perf = PerfTracker::new(start);
        assert_eq!(perf.retired_since_load(), None);
        // Fresh boot: counters start at 0.
        perf.on_status(start, &[0, 0], false);
        assert_eq!(perf.retired_since_load(), Some(0));
        perf.on_status(
            start + Duration::from_secs(1),
            &[3_000_000, 1_000_000],
            true,
        );
        assert_eq!(perf.retired_since_load(), Some(4_000_000));
        // Checkpoint restore: counters arrive mid-timeline;
        // retired counts from the restore, not the snapshot's
        // original boot.
        perf.reset(start + Duration::from_secs(2));
        assert_eq!(perf.retired_since_load(), None);
        perf.on_status(start + Duration::from_secs(2), &[900_000_000], false);
        assert_eq!(perf.retired_since_load(), Some(0));
        perf.on_status(start + Duration::from_secs(3), &[901_500_000], true);
        assert_eq!(perf.retired_since_load(), Some(1_500_000));
    }

    #[test]
    fn hart_shares_are_retired_shares_over_the_window() {
        let start = t0();
        let mut perf = PerfTracker::new(start);
        perf.on_status(start, &[0, 0], true);
        // Over the window hart 0 retires 3M, hart 1 retires
        // 1M: shares 75% / 25%.
        perf.on_status(
            start + Duration::from_secs(2),
            &[3_000_000, 1_000_000],
            true,
        );
        let (shares, span) = perf.hart_shares(start + Duration::from_secs(2));
        assert_eq!(shares.len(), 2);
        assert!((shares[0] - 0.75).abs() < 1e-9, "{shares:?}");
        assert!((shares[1] - 0.25).abs() < 1e-9, "{shares:?}");
        assert!((span - 2.0).abs() < 1e-9);
        // Paused long enough for the window to slide past all
        // activity: shares read zero, not stale percentages.
        perf.on_status(
            start + Duration::from_secs(2),
            &[3_000_000, 1_000_000],
            false,
        );
        perf.tick(start + Duration::from_secs(10));
        let (shares, _) = perf.hart_shares(start + Duration::from_secs(10));
        assert_eq!(shares, vec![0.0, 0.0]);
    }

    #[test]
    fn reset_clears_guest_samples() {
        let start = t0();
        let mut perf = PerfTracker::new(start);
        perf.on_status(start, &[0], true);
        perf.on_status(start + Duration::from_secs(2), &[4_000_000], true);
        assert_eq!(perf.chart().len(), 2);
        perf.reset(start + Duration::from_secs(2));
        assert!(perf.chart().is_empty());
        assert_eq!(perf.retired_since_load(), None);
        assert_eq!(perf.harts(), 0);
        assert_eq!(perf.mips_label(true), "— MIPS");
        // Ticking with no guest closes no buckets.
        perf.tick(start + Duration::from_secs(30));
        assert!(perf.chart().is_empty());
    }

    #[test]
    fn parse_self_stat_handles_comm_with_parens_and_spaces() {
        // comm = "(risky (gui) x)"; fields after the last ')'
        // start at state. utime=111, stime=222.
        let text = "4242 (risky (gui) x) S 1 4242 4242 0 -1 4194560 100 0 0 0 \
                    111 222 0 0 20 0 4 0 1000 50000000 1000";
        assert_eq!(parse_self_stat_ticks(text), Some(333));
        assert_eq!(parse_self_stat_ticks("garbage"), None);
        assert_eq!(parse_self_stat_ticks("1 (x) S 1 2"), None);
    }

    #[test]
    fn cpu_percent_math() {
        // 50 ticks at 100 Hz over 1 s = half a core = 50%.
        assert!((cpu_percent(50, 100.0, 1.0) - 50.0).abs() < 1e-9);
        // 250 ticks over 1 s = 250% (parallel harts).
        assert!((cpu_percent(250, 100.0, 1.0) - 250.0).abs() < 1e-9);
        assert_eq!(cpu_percent(50, 0.0, 1.0), 0.0);
        assert_eq!(cpu_percent(50, 100.0, 0.0), 0.0);
    }

    #[test]
    fn host_cpu_reads_this_process() {
        // The test process itself: /proc/self/stat must parse
        // and the tick rate must be positive on this platform.
        assert!(read_self_stat_ticks().is_some());
        assert!(clock_ticks_per_sec() > 0.0);
    }

    #[test]
    fn format_count_separates_thousands() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1_000), "1,000");
        assert_eq!(format_count(1_234_567), "1,234,567");
        assert_eq!(format_count(12_345_678_901), "12,345,678,901");
    }
}
