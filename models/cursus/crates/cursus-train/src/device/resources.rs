use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{Error, Result, ledger::MemoryLedger, manifest::Budget};

/// Decimal bytes physically on the deployment card, independently of the training budget.
pub const DEPLOYMENT_DEVICE_BYTES: u64 = 16_000_000_000;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Simultaneous device, host and storage byte limits or charges.
pub struct Bytes {
    pub device: u64,
    pub host: u64,
    pub storage: u64,
}

impl Bytes {
    pub(super) fn memory(memory: &MemoryLedger) -> Self {
        Self { device: memory.device_peak, host: memory.host_peak, storage: memory.ssd_peak }
    }

    pub(super) fn budget(budget: Budget) -> Self {
        Self { device: budget.device_bytes, host: budget.host_bytes, storage: budget.ssd_bytes }
    }

    pub(super) fn checked_add(self, other: Self) -> Result<Self> {
        let sum = |a: u64, b| {
            a.checked_add(b).ok_or(Error::Admission("simultaneous resource bound overflow"))
        };
        Ok(Self {
            device: sum(self.device, other.device)?,
            host: sum(self.host, other.host)?,
            storage: sum(self.storage, other.storage)?,
        })
    }

    pub(super) fn minimum(self, other: Self) -> Self {
        Self {
            device: self.device.min(other.device),
            host: self.host.min(other.host),
            storage: self.storage.min(other.storage),
        }
    }

    pub(super) fn maximum(self, other: Self) -> Self {
        Self {
            device: self.device.max(other.device),
            host: self.host.max(other.host),
            storage: self.storage.max(other.storage),
        }
    }

    pub(super) fn within(self, limit: Self) -> bool {
        self.device <= limit.device && self.host <= limit.host && self.storage <= limit.storage
    }
}

/// Independent worst-case additions beyond the base trainer envelope. Every category is required
/// in the checked wire object. A known zero is an assertion about that category.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Pressure {
    pub transfers: Bytes,
    pub pinned_buffers: Bytes,
    pub fragmentation: Bytes,
    pub cache_churn: Bytes,
    pub interrupted_writes: Bytes,
    pub harness: Bytes,
    pub workers: Vec<Bytes>,
    pub simultaneous_workers: usize,
}

impl Pressure {
    pub(super) fn total(&self) -> Result<Bytes> {
        if self.workers.len() != self.simultaneous_workers {
            return Err(Error::Admission("simultaneous worker peak is unknown"));
        }
        [
            self.transfers,
            self.pinned_buffers,
            self.fragmentation,
            self.cache_churn,
            self.interrupted_writes,
            self.harness,
        ]
        .into_iter()
        .chain(self.workers.iter().copied())
        .try_fold(Bytes::default(), Bytes::checked_add)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Experts {
    /// Simultaneous residency cost of each expert, including its workspaces.
    pub bytes: Vec<u64>,
    /// Independently bounded expert union by lane, including growth and swaps.
    pub routes: Vec<Vec<usize>>,
    pub active_on_host: bool,
}

impl Experts {
    pub(super) fn active_bytes(&self, batch: usize) -> Result<u64> {
        if self.active_on_host
            || self.bytes.is_empty()
            || self.bytes.contains(&0)
            || self.routes.len() != batch
            || self.routes.iter().any(Vec::is_empty)
        {
            return Err(Error::Admission("expert route or residency is unknown"));
        }
        self.routes.iter().flatten().copied().collect::<BTreeSet<_>>().into_iter().try_fold(
            0u64,
            |total, id| {
                self.bytes
                    .get(id)
                    .and_then(|bytes| total.checked_add(*bytes))
                    .ok_or(Error::Admission("expert union bound is invalid"))
            },
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Deployment {
    pub prompt_tokens: usize,
    pub answer_tokens: usize,
    pub logical_depth: u64,
    pub kv_heads: u64,
    pub head_width: u64,
    pub element_bytes: u64,
    pub internal_state: u64,
    pub shared_weights: u64,
    pub workspace: u64,
    pub required_state_on_host: bool,
}

impl Deployment {
    #[cfg(test)]
    pub(super) fn cache_bytes(&self, batch: usize) -> Result<u64> {
        self.cache_bytes_at(batch, self.element_bytes)
    }

    pub(super) fn conservative_cache(&self, batch: usize) -> Result<u64> {
        self.cache_bytes_at(batch, self.element_bytes.max(4))
    }

    fn cache_bytes_at(&self, batch: usize, element_bytes: u64) -> Result<u64> {
        if self.prompt_tokens == 0
            || self.answer_tokens == 0
            || self.internal_state == 0
            || self.shared_weights == 0
            || self.workspace == 0
            || self.required_state_on_host
        {
            return Err(Error::Admission("required deployment state is missing or offloaded"));
        }
        let positions = self
            .prompt_tokens
            .checked_add(self.answer_tokens)
            .ok_or(Error::Admission("deployment position overflow"))?;
        [
            batch as u64,
            positions as u64,
            self.logical_depth,
            self.kv_heads,
            self.head_width,
            element_bytes,
            2,
        ]
        .into_iter()
        .try_fold(1u64, |total, dimension| {
            total
                .checked_mul(dimension)
                .filter(|&bytes| bytes != 0)
                .ok_or(Error::Admission("deployment cache bound is unknown"))
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Workload {
    Dense,
    Sparse(Experts),
    Deployment { geometry: Deployment, experts: Experts },
}

impl Workload {
    pub(super) fn peak(&self, memory: &MemoryLedger, batch: usize) -> Result<Bytes> {
        let mut bytes = Bytes::memory(memory);
        match self {
            Self::Dense => {}
            Self::Sparse(experts) => {
                bytes = bytes.checked_add(device(experts.active_bytes(batch)?))?
            }
            Self::Deployment { .. } => {}
        }
        Ok(bytes)
    }

    pub(super) fn check(
        &self,
        peak: Bytes,
        reserve: Bytes,
        envelope: Bytes,
        available: Bytes,
        pressure: &Pressure,
    ) -> Result<()> {
        if reserve.device == 0 || reserve.host == 0 || reserve.storage == 0 {
            return Err(Error::Admission("independent resource reserve is absent"));
        }
        let needed = peak.checked_add(pressure.total()?)?.checked_add(reserve)?;
        if !needed.within(envelope)
            || !needed.within(available)
            || (matches!(self, Self::Deployment { .. }) && needed.device > DEPLOYMENT_DEVICE_BYTES)
        {
            return Err(Error::Admission("simultaneous peak and reserve exceed live limits"));
        }
        Ok(())
    }
}

fn device(device: u64) -> Bytes {
    Bytes { device, ..Bytes::default() }
}
