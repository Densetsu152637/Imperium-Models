use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::{Error, Result, manifest::Budget, state::StopReason};

use super::{Binding, Boundary, HostLimits, HostWindow, MAX_AGE_SECONDS};

#[cfg(test)]
use crate::cpu_fit_control::{Fault, active, reject};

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
        let missing_storage_reserve = self.reserve.storage == 0;
        #[cfg(test)]
        let missing_storage_reserve = reject(missing_storage_reserve, Fault::ZeroStorageReserve);
        if self.threads == 0
            || self.session_ms == 0
            || self.reserve.host == 0
            || missing_storage_reserve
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
        let nonexclusive = !self.exclusive;
        #[cfg(test)]
        let nonexclusive = reject(nonexclusive, Fault::Nonexclusive);
        if !self.monitored
            || nonexclusive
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
        let overhead = pressure.add(limits.reserve)?;
        #[cfg(test)]
        let overhead = if active(Fault::RamReserve) {
            HostBytes { host: pressure.host, ..overhead }
        } else if active(Fault::StorageReserve) {
            HostBytes { storage: pressure.storage, ..overhead }
        } else if active(Fault::WorkerPressure) {
            let workers = self.pressure.workers.iter().map(|worker| worker.host).sum::<u64>();
            HostBytes { host: overhead.host - workers, ..overhead }
        } else {
            overhead
        };
        let headroom = self
            .available
            .minimum(limits.ceiling)
            .minimum(HostBytes { host: budget.host_bytes, storage: budget.ssd_bytes })
            .headroom(overhead)?;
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

    pub(super) fn clear_peak(&self) -> Result<()> {
        let mut operation = self.lock()?;
        let cleared = HostBytes::default();
        #[cfg(test)]
        let cleared = if active(Fault::KeepRam) {
            HostBytes { host: operation.peak.host, ..cleared }
        } else if active(Fault::KeepStorage) {
            HostBytes { storage: operation.peak.storage, ..cleared }
        } else {
            cleared
        };
        operation.peak = cleared;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn control_peak(&self, host: bool) -> Result<u64> {
        let peak = self.lock()?.peak;
        Ok(if host { peak.host } else { peak.storage })
    }

    #[cfg(test)]
    pub(crate) fn restore_control_peak(&self, host: bool, previous: u64) -> Result<()> {
        let mut operation = self.lock()?;
        if host {
            operation.peak.host = previous;
        } else {
            operation.peak.storage = previous;
        }
        Ok(())
    }

    pub(super) fn survey(&self, headroom: HostBytes) -> Result<()> {
        let mut operation = self.lock()?;
        operation.headroom = headroom;
        #[cfg(not(test))]
        {
            operation.check()
        }
        #[cfg(test)]
        {
            let result = operation.check();
            if matches!(result, Err(Error::Stop(StopReason::Resource))) {
                let ram = operation.peak.host > headroom.host;
                let storage = operation.peak.storage > headroom.storage;
                if ram && !storage && active(Fault::KeepRam) {
                    crate::cpu_fit_control::record_boundary(Fault::KeepRam);
                } else if storage && !ram && active(Fault::KeepStorage) {
                    crate::cpu_fit_control::record_boundary(Fault::KeepStorage);
                }
            }
            result
        }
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
