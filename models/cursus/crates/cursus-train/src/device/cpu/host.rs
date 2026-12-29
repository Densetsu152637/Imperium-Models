use std::sync::Mutex;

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

    fn minimum(self, other: Self) -> Self {
        Self { host: self.host.min(other.host), storage: self.storage.min(other.storage) }
    }

    fn headroom(self, overhead: Self) -> Result<Self> {
        let remaining =
            |cap: u64, used: u64| cap.checked_sub(used).ok_or(Error::Stop(StopReason::Resource));
        Ok(Self {
            host: remaining(self.host, overhead.host)?,
            storage: remaining(self.storage, overhead.storage)?,
        })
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
    ) -> Result<HostBytes> {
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
        let pressure = self.pressure.total(limits.threads)?;
        let headroom = self
            .available
            .minimum(limits.ceiling)
            .minimum(HostBytes { host: budget.host_bytes, storage: budget.ssd_bytes })
            .headroom(pressure.add(limits.reserve)?)?;
        if self.required_spill
            || !self.observed.within(binding.peak.add(pressure)?)
            || !binding.peak.within(headroom)
        {
            return Err(Error::Stop(StopReason::Resource));
        }
        Ok(headroom)
    }
}

#[derive(Default)]
pub(crate) struct HostMeter(Mutex<OperationPeak>);

#[derive(Default)]
struct OperationPeak {
    headroom: HostBytes,
    peak: HostBytes,
}

impl HostMeter {
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, OperationPeak>> {
        self.0.lock().map_err(|_| Error::Admission("CPU FIT resource accounting is unavailable"))
    }

    pub(in crate::device) fn reset(&self) -> Result<()> {
        self.lock()?.peak = HostBytes::default();
        Ok(())
    }

    pub(super) fn survey(&self, headroom: HostBytes) -> Result<()> {
        let mut operation = self.lock()?;
        operation.headroom = headroom;
        operation.check()
    }

    pub(crate) fn observe(&self, host: u64, storage: u64) -> Result<()> {
        let mut operation = self.lock()?;
        operation.peak.host = operation.peak.host.max(host);
        operation.peak.storage = operation.peak.storage.max(storage);
        operation.check()
    }
}

impl OperationPeak {
    fn check(&self) -> Result<()> {
        if self.peak.within(self.headroom) {
            Ok(())
        } else {
            Err(Error::Stop(StopReason::Resource))
        }
    }
}
