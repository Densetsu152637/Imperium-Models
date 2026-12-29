use serde::{Deserialize, Serialize};

use crate::{Error, Result, manifest::Budget, state::StopReason};

use super::{Binding, Boundary, HostLimits, HostWindow, MAX_AGE_SECONDS};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HostBytes {
    pub(super) host: u64,
    pub(super) storage: u64,
}

impl HostBytes {
    fn add(self, other: Self) -> Result<Self> {
        let sum = |left: u64, right: u64| {
            left.checked_add(right).ok_or(Error::Admission("dense CPU resource bound overflow"))
        };
        Ok(Self { host: sum(self.host, other.host)?, storage: sum(self.storage, other.storage)? })
    }

    fn within(self, ceiling: Self) -> bool {
        self.host <= ceiling.host && self.storage <= ceiling.storage
    }
}

impl HostLimits {
    pub(super) fn check(&self) -> Result<()> {
        if self.threads == 0
            || self.session_ms == 0
            || self.reserve.host == 0
            || self.reserve.storage == 0
            || !self.reserve.within(self.ceiling)
            || self.schedule.evaluations != 0
            || self.schedule.exports != 0
        {
            return Err(Error::Admission("independent CPU bounds or reserves are invalid"));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Observation {
    window: HostWindow,
    observed_unix: u64,
    enforced_threads: usize,
    active_threads: usize,
    available: HostBytes,
    observed: HostBytes,
    pressure: Pressure,
    exclusive: bool,
    monitored: bool,
    cancelled: bool,
    withdrawn: bool,
    required_spill: bool,
    update_allowed: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pressure {
    fragmentation: HostBytes,
    cache_churn: HostBytes,
    interrupted_writes: HostBytes,
    collector: HostBytes,
    workers: Vec<HostBytes>,
    simultaneous_workers: usize,
}

impl Pressure {
    fn total(&self, threads: usize) -> Result<HostBytes> {
        if self.workers.len() != self.simultaneous_workers || self.simultaneous_workers > threads {
            return Err(Error::Admission("simultaneous CPU worker pressure is unknown"));
        }
        [self.fragmentation, self.cache_churn, self.interrupted_writes, self.collector]
            .into_iter()
            .chain(self.workers.iter().copied())
            .try_fold(HostBytes::default(), HostBytes::add)
    }
}

impl Observation {
    pub(super) fn check(
        &self,
        binding: &Binding,
        boundary: Boundary,
        budget: Budget,
        limits: &HostLimits,
        now: u64,
    ) -> Result<()> {
        if self.cancelled {
            return Err(Error::Stop(StopReason::Cancelled));
        }
        if self.withdrawn {
            return Err(Error::Admission("independent CPU FIT approval was withdrawn"));
        }
        if !self.monitored
            || !self.exclusive
            || self.window != binding.window
            || self.observed_unix < binding.window.starts_unix
            || self.observed_unix > now
            || now - self.observed_unix > MAX_AGE_SECONDS
            || self.enforced_threads != limits.threads
            || self.active_threads == 0
            || self.active_threads > limits.threads
        {
            return Err(Error::Admission("live CPU lease, threads or monitoring are unverified"));
        }
        if matches!(boundary, Boundary::Update { .. }) && !self.update_allowed {
            return Err(Error::Admission("this CPU optimizer update lacks permission"));
        }
        let peak = binding.peak.add(self.pressure.total(limits.threads)?)?;
        let required = peak.add(limits.reserve)?;
        if self.required_spill
            || !self.observed.within(peak)
            || !required.within(self.available)
            || !required.within(limits.ceiling)
            || !required.within(HostBytes { host: budget.host_bytes, storage: budget.ssd_bytes })
        {
            return Err(Error::Stop(StopReason::Resource));
        }
        Ok(())
    }
}
