//! The learning-rate schedule and the run budget, both functions of progress.
//!
//! **Progress** is the fraction of the budget spent: tokens trained over the token budget, or
//! train seconds over the second budget. The schedule is a function of progress alone, so a run
//! with a seconds budget (8e arm B, 8j) warms up, holds and decays over the time it will run.

use std::cell::Cell;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Warmup-stable-decay: linear warmup from 0 over the first `warmup` of progress, the peak
/// until `1 - decay`, then a linear decay to `floor * peak` at progress 1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Wsd {
    pub peak: f64,
    /// Fraction of progress spent warming up.
    pub warmup: f64,
    /// Fraction of progress spent decaying, at the end.
    pub decay: f64,
    /// The final rate as a fraction of the peak.
    pub floor: f64,
}

impl Default for Wsd {
    fn default() -> Self {
        Self { peak: 1e-3, warmup: 0.02, decay: 0.2, floor: 0.1 }
    }
}

impl Wsd {
    pub fn validate(&self) -> Result<()> {
        let ok = self.peak > 0.0
            && (0.0..=1.0).contains(&self.warmup)
            && (0.0..=1.0).contains(&self.decay)
            && self.warmup + self.decay <= 1.0
            && (0.0..=1.0).contains(&self.floor);
        if ok { Ok(()) } else { Err(Error::Config(format!("unusable schedule {self:?}"))) }
    }

    /// The learning rate at `progress` (clamped to `[0, 1]`).
    pub fn lr(&self, progress: f64) -> f64 {
        let p = progress.clamp(0.0, 1.0);
        let decay_start = 1.0 - self.decay;
        if p < self.warmup {
            self.peak * p / self.warmup
        } else if p <= decay_start || self.decay == 0.0 {
            self.peak
        } else {
            let t = (p - decay_start) / self.decay;
            self.peak * (1.0 - (1.0 - self.floor) * t)
        }
    }
}

/// A [`Wsd`] that can restart part-way (a phase switch, 8e): progress is counted from `origin`
/// to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Schedule {
    pub wsd: Wsd,
    pub origin: f64,
}

impl Schedule {
    pub fn new(wsd: Wsd) -> Self {
        Self { wsd, origin: 0.0 }
    }

    pub fn lr(&self, progress: f64) -> f64 {
        let span = (1.0 - self.origin).max(f64::EPSILON);
        self.wsd.lr((progress - self.origin) / span)
    }

    /// Restarts the schedule at `progress`: warmup begins again, and the remaining budget is
    /// the schedule's whole length.
    pub fn restart(&mut self, progress: f64) {
        self.origin = progress.clamp(0.0, 1.0);
    }
}

/// How long the run trains.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
pub struct Budget {
    /// Training tokens (sequences times the sequence length).
    pub tokens: Option<u64>,
    /// GPU wall-clock seconds spent in training steps (evaluation and checkpoints excluded).
    pub seconds: Option<f64>,
}

impl Budget {
    pub fn validate(&self) -> Result<()> {
        match (self.tokens, self.seconds) {
            (Some(t), None) if t > 0 => Ok(()),
            (None, Some(s)) if s > 0.0 => Ok(()),
            _ => Err(Error::Config("set exactly one positive budget: tokens or seconds".into())),
        }
    }

    /// Fraction of the budget spent after `tokens` tokens and `seconds` train seconds.
    pub fn progress(&self, tokens: u64, seconds: f64) -> f64 {
        match (self.tokens, self.seconds) {
            (Some(t), _) => tokens as f64 / t as f64,
            (None, Some(s)) => seconds / s,
            (None, None) => 0.0,
        }
    }

    pub fn exhausted(&self, tokens: u64, seconds: f64) -> bool {
        self.progress(tokens, seconds) >= 1.0
    }
}

/// A source of seconds, so the seconds budget is testable without sleeping.
pub trait Clock {
    /// Seconds since an arbitrary fixed point; never goes back.
    fn now(&self) -> f64;
}

/// The wall clock.
pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self { start: Instant::now() }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}

/// A clock that moves only when told to; each [`Clock::now`] also advances it by `tick`.
pub struct ManualClock {
    time: Cell<f64>,
    tick: f64,
}

impl ManualClock {
    pub fn new(tick: f64) -> Self {
        Self { time: Cell::new(0.0), tick }
    }
}

impl Clock for ManualClock {
    fn now(&self) -> f64 {
        let t = self.time.get();
        self.time.set(t + self.tick);
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wsd() -> Wsd {
        Wsd { peak: 2.0, warmup: 0.1, decay: 0.2, floor: 0.25 }
    }

    #[test]
    fn wsd_values() {
        let w = wsd();
        assert_eq!(w.lr(0.0), 0.0);
        assert!((w.lr(0.05) - 1.0).abs() < 1e-12);
        assert_eq!(w.lr(0.1), 2.0);
        assert_eq!(w.lr(0.5), 2.0);
        assert_eq!(w.lr(0.8), 2.0);
        // Half-way through the decay: 2 * (1 - 0.75 * 0.5).
        assert!((w.lr(0.9) - 1.25).abs() < 1e-12);
        assert!((w.lr(1.0) - 0.5).abs() < 1e-12);
        assert!((w.lr(7.0) - 0.5).abs() < 1e-12, "progress past 1 is clamped");
        assert!(w.validate().is_ok());
        assert!(Wsd { warmup: 0.9, decay: 0.2, ..w }.validate().is_err());
    }

    #[test]
    fn a_restart_replays_the_schedule_over_the_rest() {
        let mut s = Schedule::new(wsd());
        assert_eq!(s.lr(0.5), 2.0);
        s.restart(0.5);
        assert_eq!(s.lr(0.5), 0.0, "warmup begins again");
        assert!((s.lr(0.525) - 1.0).abs() < 1e-12);
        assert!((s.lr(1.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn budgets_count_tokens_or_seconds() {
        let t = Budget { tokens: Some(1000), seconds: None };
        assert!(t.validate().is_ok());
        assert!(!t.exhausted(999, 1e9));
        assert!(t.exhausted(1000, 0.0));
        assert!((t.progress(250, 0.0) - 0.25).abs() < 1e-12);
        let s = Budget { tokens: None, seconds: Some(10.0) };
        assert!(!s.exhausted(u64::MAX, 9.9));
        assert!(s.exhausted(0, 10.0));
        assert!(Budget::default().validate().is_err());
        assert!(Budget { tokens: Some(1), seconds: Some(1.0) }.validate().is_err());
    }

    #[test]
    fn the_manual_clock_ticks() {
        let c = ManualClock::new(0.5);
        assert_eq!(c.now(), 0.0);
        assert_eq!(c.now(), 0.5);
    }
}
