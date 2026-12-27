//! Safeguards for training loops on a shared GPU: a finite check of the loss, a range check of
//! quantiser codes, a step-time watchdog, a total timeout, a cap on the memory pool and the
//! check for a lost device. Each ends the run with a clear [`GuardError`] before a runaway or
//! invalid run ties up the display's GPU.
//!
//! The checks must not stall the GPU, so none reads a device value per step. The loss and code
//! checks accumulate two flags on the device ([`Guard::record_loss`], [`Guard::record_codes`]);
//! every `CURSUS_CHECK_EVERY` steps ([`Guard::end_step`]) the device is synced and the flags are
//! read, the window's wall time is compared with the step limit and the pool with its cap. A bad
//! value is caught at most that many steps late.
//!
//! Environment knobs (all optional):
//!
//! - `CURSUS_CHECK_EVERY`: steps between checks (default 25 on CUDA builds, 1 on CPU builds).
//! - `CURSUS_STEP_BUDGET_MS`: a step may take at most this long on average over a check window
//!   (`0` turns the step watchdog off). Default: ten times the median of earlier windows' step
//!   times, at least 2000 ms. Until three steps are timed a warm-up limit applies
//!   (`CURSUS_STEP_WARMUP_MS`, default 300000: the first steps compile kernels).
//! - `CURSUS_TEST_TIMEOUT_S`: the whole run may take at most this long (default: none).
//! - `CURSUS_VRAM_CAP_GB`: the most memory the CUDA pool may hold (default 11; `0` leaves only the
//!   cap that [`crate::start::check_start`] derives from the free memory).
//!
//! The pre-rename names are still read for one release, with a warning ([`crate::env::renamed`]).
//!
//! A background thread ends the process (exit code 86 or 87) when a window overruns its limit by
//! a wide margin, which a loop stuck in a device call cannot notice itself. CPU runs without
//! those variables only get the finite and range checks, so a slow machine cannot trip them.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::env::renamed;

use burn::tensor::{Device, FloatDType, Int, Tensor};

use crate::loss::DeviceLost;
use crate::memory::gib;
use crate::probe::{BurnProbe, DeviceProbe};

/// Why a guarded run ended.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GuardError {
    #[error(transparent)]
    Lost(#[from] DeviceLost),
    #[error("the training guard stopped the run: {0}")]
    Stopped(String),
}

type Result<T> = std::result::Result<T, GuardError>;

const MIN_STEP_MS: f64 = 2000.0;
const MEDIAN_FACTOR: f64 = 10.0;
const DEFAULT_WARMUP_MS: f64 = 300_000.0;
const DEFAULT_VRAM_GB: f64 = 11.0;
/// Steps timed before the median-based limit replaces the warm-up limit.
const WARM_STEPS: u64 = 3;

/// The knobs, read once.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardConfig {
    /// Steps between checks.
    pub check_every: u64,
    /// A fixed step limit in ms (None: derived from the median; Some(0): off).
    pub step_budget_ms: Option<f64>,
    pub warmup_ms: f64,
    pub total_timeout: Option<Duration>,
    /// Bytes the device pool may hold (None: no cap).
    pub vram_cap: Option<u64>,
    /// Whether step timing is on at all.
    pub timing: bool,
}

impl GuardConfig {
    /// From the environment; see the module docs.
    pub fn from_env() -> Self {
        Self::from_vars(|k| std::env::var(k).ok(), cfg!(feature = "cuda"))
    }

    pub fn from_vars(get: impl Fn(&str) -> Option<String>, cuda: bool) -> Self {
        let num = |k: &str| renamed(k, &get).and_then(|v| v.trim().parse::<f64>().ok());
        let step_budget_ms = num("CURSUS_STEP_BUDGET_MS");
        let total = num("CURSUS_TEST_TIMEOUT_S").filter(|s| *s > 0.0);
        let cap_gb = num("CURSUS_VRAM_CAP_GB").unwrap_or(DEFAULT_VRAM_GB);
        let default_every = if cuda { 25.0 } else { 1.0 };
        Self {
            check_every: num("CURSUS_CHECK_EVERY").unwrap_or(default_every).max(1.0) as u64,
            step_budget_ms,
            warmup_ms: num("CURSUS_STEP_WARMUP_MS").unwrap_or(DEFAULT_WARMUP_MS),
            total_timeout: total.map(Duration::from_secs_f64),
            vram_cap: (cuda && cap_gb > 0.0).then_some((cap_gb * (1u64 << 30) as f64) as u64),
            timing: (cuda || step_budget_ms.is_some() || total.is_some())
                && step_budget_ms != Some(0.0),
        }
    }
}

/// What the watchdog thread reads.
struct Shared {
    /// Milliseconds since `origin` at which the open check window began; `u64::MAX` when none.
    window_start_ms: AtomicU64,
    /// The window's limit in ms.
    limit_ms: AtomicU64,
    stop: AtomicBool,
}

/// The per-run guard. Create one before the loop; call [`Guard::begin_step`], the `record_*`
/// methods and [`Guard::end_step`] around every optimiser step.
pub struct Guard {
    cfg: GuardConfig,
    origin: Instant,
    /// Average step times (ms) of the checked windows.
    window_avgs_ms: Vec<f64>,
    timed_steps: u64,
    /// Sticky device-side flags `[loss not finite, code out of range]` of the open window.
    flags: Option<Tensor<1>>,
    since_check: u64,
    window_t0: Instant,
    shared: Arc<Shared>,
    probe: Arc<dyn DeviceProbe>,
    watchdog: Option<std::thread::JoinHandle<()>>,
}

fn guard_err(msg: String) -> GuardError {
    GuardError::Stopped(msg)
}

impl Guard {
    pub fn new(cfg: GuardConfig) -> Self {
        Self::with_probe(cfg, Arc::new(BurnProbe))
    }

    /// A guard that asks `probe` about the device.
    pub fn with_probe(cfg: GuardConfig, probe: Arc<dyn DeviceProbe>) -> Self {
        // The stray-code flag is process-wide: clear one left by an earlier run.
        cursus_model::legacy::hybrid::take_stray_codes();
        let shared = Arc::new(Shared {
            window_start_ms: AtomicU64::new(u64::MAX),
            limit_ms: AtomicU64::new(u64::MAX),
            stop: AtomicBool::new(false),
        });
        let origin = Instant::now();
        let watchdog = (cfg.timing || cfg.total_timeout.is_some()).then(|| {
            let shared = shared.clone();
            let total = cfg.total_timeout;
            std::thread::spawn(move || watch(&shared, origin, total))
        });
        Self {
            cfg,
            origin,
            window_avgs_ms: Vec::new(),
            timed_steps: 0,
            flags: None,
            since_check: 0,
            window_t0: origin,
            shared,
            probe,
            watchdog,
        }
    }

    pub fn config(&self) -> &GuardConfig {
        &self.cfg
    }

    /// The limit for one step in ms: the fixed budget, or ten times the median of the earlier
    /// windows' step times, at least 2000 ms; the warm-up limit until three steps are timed.
    pub fn step_limit_ms(&self) -> f64 {
        if self.timed_steps < WARM_STEPS {
            return match self.cfg.step_budget_ms {
                Some(b) if b > 0.0 => b.max(self.cfg.warmup_ms),
                _ => self.cfg.warmup_ms,
            };
        }
        match self.cfg.step_budget_ms {
            Some(b) if b > 0.0 => b,
            _ => (MEDIAN_FACTOR * median(&self.window_avgs_ms)).max(MIN_STEP_MS),
        }
    }

    /// Before a step is queued (host only): the total timeout, and the window's clock.
    pub fn begin_step(&mut self, step: u64) -> Result<()> {
        if let Some(total) = self.cfg.total_timeout
            && self.origin.elapsed() > total
        {
            return Err(guard_err(format!(
                "the run passed its {:.0} s timeout (CURSUS_TEST_TIMEOUT_S) before step {step}",
                total.as_secs_f64()
            )));
        }
        if self.since_check == 0 {
            self.window_t0 = Instant::now();
            if self.cfg.timing {
                let limit = self.step_limit_ms() * self.cfg.check_every as f64;
                self.shared.limit_ms.store(limit as u64, Ordering::SeqCst);
                self.shared
                    .window_start_ms
                    .store(self.origin.elapsed().as_millis() as u64, Ordering::SeqCst);
            }
        }
        Ok(())
    }

    fn flag(&mut self, f: Tensor<1>) {
        self.flags = Some(match self.flags.take() {
            Some(a) => a.max_pair(f),
            None => f,
        });
    }

    /// Queues the finite check of a step's loss (no device read).
    pub fn record_loss(&mut self, loss: &Tensor<1>) {
        let l = loss.clone().detach().cast(FloatDType::F32).reshape([1]);
        let bad = (l.clone() - l).is_nan().float();
        self.flag(Tensor::cat(vec![bad, Tensor::zeros([1], &loss.device())], 0));
    }

    /// Queues the range check of a level's codes `[.., ..]` against its `entries` (no device
    /// read).
    pub fn record_codes(&mut self, codes: &Tensor<2, Int>, entries: usize) {
        let bad = codes
            .clone()
            .lower_elem(0)
            .bool_or(codes.clone().greater_equal_elem(entries as i64))
            .any()
            .float()
            .reshape([1]);
        self.flag(Tensor::cat(vec![Tensor::zeros([1], &bad.device()), bad], 0));
    }

    /// After a step is queued. Every `check_every` steps, or when `force`, syncs once: reads the
    /// flags, compares the window's average step time with the limit and the pool with the VRAM
    /// cap. Returns whether it synced.
    pub fn end_step(&mut self, step: u64, force: bool, device: &Device) -> Result<bool> {
        self.since_check += 1;
        if !force && self.since_check < self.cfg.check_every {
            return Ok(false);
        }
        self.check(step, device)
    }

    /// Closes the open window without a new step: for a caller about to read device state
    /// (an evaluation, a checkpoint, the end of the run). A no-op when no step is open.
    pub fn flush(&mut self, step: u64, device: &Device) -> Result<bool> {
        if self.since_check == 0 {
            return Ok(false);
        }
        self.check(step, device)
    }

    fn check(&mut self, step: u64, device: &Device) -> Result<bool> {
        self.probe.sync(device)?;
        // Codes the hybrid's training draws found outside their codebook (already on the host
        // there, so this costs nothing).
        if cursus_model::legacy::hybrid::take_stray_codes() {
            return Err(guard_err(format!(
                "the hybrid's training draws saw codes outside their codebook by step {step} (non-finite activations leave the nearest-entry search no valid answer)"
            )));
        }
        let flags = match self.flags.take() {
            Some(f) => read_flags(f)?,
            None => vec![],
        };
        let steps = std::mem::take(&mut self.since_check);
        let ms = self.window_t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        self.shared.window_start_ms.store(u64::MAX, Ordering::SeqCst);
        let from = step + 1 - steps;
        if flags.first().is_some_and(|&f| f > 0.0) {
            return Err(guard_err(format!(
                "the loss was not finite in steps {from}..={step}; stopping before it feeds a \
                 kernel further (lower the learning rate or check the data)"
            )));
        }
        if flags.get(1).is_some_and(|&f| f > 0.0) {
            return Err(guard_err(format!(
                "quantiser codes fell outside their codebook in steps {from}..={step} (non-finite \
                 activations leave the nearest-entry search no valid answer)"
            )));
        }
        if self.cfg.timing {
            let limit = self.step_limit_ms();
            if ms > limit {
                return Err(guard_err(format!(
                    "steps {from}..={step} averaged {ms:.0} ms, over the {limit:.0} ms limit \
                     (CURSUS_STEP_BUDGET_MS)"
                )));
            }
        }
        self.window_avgs_ms.push(ms);
        self.timed_steps += steps;
        self.check_vram(step, device)?;
        Ok(true)
    }

    /// Wall seconds of the window just closed by [`Guard::end_step`] (for callers that account
    /// run time only at sync points).
    pub fn last_window_seconds(&self) -> f64 {
        self.window_avgs_ms.last().copied().unwrap_or(0.0) / 1e3
    }

    fn check_vram(&self, step: u64, device: &Device) -> Result<()> {
        let Some(cap) = self.cfg.vram_cap else { return Ok(()) };
        let Some(reserved) = self.probe.reserved(device) else { return Ok(()) };
        if reserved > cap {
            return Err(guard_err(format!(
                "the GPU pool holds {:.2} GiB at step {step}, over its cap of {:.2} GiB; use a \
                 smaller micro-batch",
                gib(reserved),
                gib(cap),
            )));
        }
        Ok(())
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.watchdog.take() {
            let _ = h.join();
        }
    }
}

/// The median of a non-empty slice.
pub fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// The two flags on the host. A read that fails for a lost device says so.
fn read_flags(flags: Tensor<1>) -> Result<Vec<f32>> {
    let failed = |e: String| match DeviceLost::from_message(&e) {
        Some(lost) => GuardError::Lost(lost),
        None => guard_err(format!("the check of the step cannot be read: {e}")),
    };
    let data = flags.try_into_data().map_err(|e| failed(e.to_string()))?;
    data.convert::<f32>().try_to_vec::<f32>().map_err(|e| failed(format!("{e:?}")))
}

/// The watchdog thread: ends the process when a step or the whole run overruns, which a loop
/// stuck in a device call cannot notice itself.
fn watch(shared: &Shared, origin: Instant, total: Option<Duration>) {
    while !shared.stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(250));
        let now = origin.elapsed();
        let start = shared.window_start_ms.load(Ordering::SeqCst);
        if start != u64::MAX {
            let ran = now.as_millis() as u64 - start.min(now.as_millis() as u64);
            let limit = shared.limit_ms.load(Ordering::SeqCst);
            // A margin over the limit: the loop's own check reports an overrun that returns.
            if ran > limit.saturating_mul(2).saturating_add(5_000) {
                eprintln!(
                    "cursus watchdog: a check window has run {ran} ms (limit {limit} ms); exiting"
                );
                std::process::exit(86);
            }
        }
        if let Some(total) = total
            && now > total + Duration::from_secs(30)
        {
            eprintln!("cursus watchdog: the run passed its timeout of {total:?}; exiting");
            std::process::exit(87);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device that answers from a script.
    #[derive(Default)]
    struct Script {
        lost: bool,
        reserved: Option<u64>,
    }

    impl DeviceProbe for Script {
        fn sync(&self, _: &Device) -> std::result::Result<(), DeviceLost> {
            if self.lost { Err(DeviceLost::from_sync("reset")) } else { Ok(()) }
        }

        fn reserved(&self, _: &Device) -> Option<u64> {
            self.reserved
        }

        fn release_unused(&self, _: &Device) {}
    }

    #[test]
    fn a_lost_device_ends_the_run_as_such() {
        let probe = Arc::new(Script { lost: true, reserved: None });
        let mut g = Guard::with_probe(cfg(&[], false), probe);
        g.begin_step(1).unwrap();
        let e = g.end_step(1, false, &Device::flex()).unwrap_err();
        assert_eq!(e, GuardError::Lost(DeviceLost { reason: "reset".into() }));
    }

    #[test]
    fn a_pool_over_its_cap_ends_the_run() {
        for (reserved, over) in [(4u64 << 30, false), ((4u64 << 30) + 1, true)] {
            let probe = Arc::new(Script { lost: false, reserved: Some(reserved) });
            let mut g = Guard::with_probe(cfg(&[("CURSUS_VRAM_CAP_GB", "4")], true), probe);
            g.begin_step(1).unwrap();
            let r = g.end_step(1, true, &Device::flex());
            assert_eq!(r.is_err(), over);
            assert!(!over || r.unwrap_err().to_string().contains("over its cap of 4.00 GiB"));
        }
    }

    #[test]
    fn a_pre_rename_variable_is_still_read_and_the_new_name_wins() {
        assert_eq!(cfg(&[("NCM_CHECK_EVERY", "7")], true).check_every, 7);
        let both = [("NCM_CHECK_EVERY", "7"), ("CURSUS_CHECK_EVERY", "9")];
        assert_eq!(cfg(&both, true).check_every, 9);
    }

    #[test]
    fn a_slow_window_ends_the_run() {
        let vars = [("CURSUS_STEP_BUDGET_MS", "1"), ("CURSUS_STEP_WARMUP_MS", "1")];
        let mut g = Guard::with_probe(cfg(&vars, false), Arc::new(Script::default()));
        g.begin_step(1).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let e = g.end_step(1, false, &Device::flex()).unwrap_err().to_string();
        assert!(e.contains("over the 1 ms limit"), "{e}");
    }

    fn cfg(vars: &[(&str, &str)], cuda: bool) -> GuardConfig {
        GuardConfig::from_vars(
            |k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()),
            cuda,
        )
    }

    #[test]
    fn defaults_are_quiet_on_cpu_and_capped_on_cuda() {
        let cpu = cfg(&[], false);
        assert!(!cpu.timing && cpu.vram_cap.is_none() && cpu.total_timeout.is_none());
        assert_eq!(cpu.check_every, 1);
        let gpu = cfg(&[], true);
        assert!(gpu.timing);
        assert_eq!(gpu.check_every, 25);
        assert_eq!(gpu.vram_cap, Some(11 * (1u64 << 30)));
        assert_eq!(cfg(&[("CURSUS_CHECK_EVERY", "7")], true).check_every, 7);
        assert_eq!(cfg(&[("CURSUS_VRAM_CAP_GB", "0")], true).vram_cap, None);
        assert_eq!(cfg(&[("CURSUS_VRAM_CAP_GB", "4")], true).vram_cap, Some(4 * (1u64 << 30)));
        assert!(cfg(&[("CURSUS_STEP_BUDGET_MS", "500")], false).timing);
        assert!(!cfg(&[("CURSUS_STEP_BUDGET_MS", "0")], true).timing);
        assert_eq!(
            cfg(&[("CURSUS_TEST_TIMEOUT_S", "90")], false).total_timeout,
            Some(Duration::from_secs(90))
        );
    }

    #[test]
    fn step_limit_follows_the_median() {
        let mut g = Guard::new(cfg(&[], false));
        assert_eq!(g.step_limit_ms(), DEFAULT_WARMUP_MS);
        g.timed_steps = 9;
        g.window_avgs_ms = vec![100.0, 400.0, 300.0];
        assert_eq!(g.step_limit_ms(), 3000.0);
        g.window_avgs_ms = vec![10.0, 20.0, 15.0];
        assert_eq!(g.step_limit_ms(), MIN_STEP_MS);
        let mut fixed = Guard::new(cfg(&[("CURSUS_STEP_BUDGET_MS", "700")], false));
        fixed.timed_steps = 9;
        assert_eq!(fixed.step_limit_ms(), 700.0);
    }

    #[test]
    fn a_non_finite_loss_stops_the_run_at_the_check() {
        let device = Device::flex();
        let loss = |v: f32| Tensor::<1>::from_floats([v], &device);
        let mut g = Guard::new(cfg(&[("CURSUS_CHECK_EVERY", "3")], false));
        for step in 1..=2 {
            g.begin_step(step).unwrap();
            g.record_loss(&loss(if step == 1 { f32::NAN } else { 1.0 }));
            // No check yet: nothing is read before the window closes.
            assert!(!g.end_step(step, false, &device).unwrap());
        }
        g.begin_step(3).unwrap();
        g.record_loss(&loss(1.0));
        let e = g.end_step(3, false, &device).unwrap_err().to_string();
        assert!(e.contains("not finite"), "{e}");
        for bad in [f32::INFINITY, f32::NEG_INFINITY] {
            let mut g = Guard::new(cfg(&[], false));
            g.begin_step(1).unwrap();
            g.record_loss(&loss(bad));
            assert!(g.end_step(1, false, &device).is_err());
        }
        let mut ok = Guard::new(cfg(&[], false));
        ok.begin_step(1).unwrap();
        ok.record_loss(&loss(2.5));
        assert!(ok.end_step(1, false, &device).unwrap());
    }

    #[test]
    fn out_of_range_codes_are_reported() {
        let device = Device::flex();
        let codes = |v: Vec<i32>| {
            let n = v.len();
            Tensor::<2, Int>::from_data(burn::tensor::TensorData::new(v, [1, n]), &device)
        };
        for (v, bad) in [
            (vec![0, 4095], false),
            (vec![0, 4096], true),
            (vec![-1, 3], true),
            (vec![i32::MAX], true),
        ] {
            let mut g = Guard::new(cfg(&[], false));
            g.begin_step(1).unwrap();
            g.record_codes(&codes(v), 4096);
            let r = g.end_step(1, true, &device);
            assert_eq!(r.is_err(), bad);
        }
    }

    #[test]
    fn median_of_even_and_odd() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    }
}
