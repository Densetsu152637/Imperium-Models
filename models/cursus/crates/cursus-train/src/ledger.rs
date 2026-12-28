pub mod evidence;
mod measurement;
mod memory;
pub mod timing;
mod work;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{Error, Result, manifest::ArmId};

pub use measurement::{Measurements, PhasePeak, ResourceRecord};
pub use memory::MemoryLedger;
pub use timing::{TimingPair, validate_timing};
pub use work::{ControlLedger, Work, dense_250m};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// Charged time, work, storage and monetary totals.
pub struct Cost {
    pub wall_ms: u64,
    pub allocation_ms: u64,
    pub work_macs: u128,
    pub spend_microusd: u64,
    pub ssd_write_bytes: u64,
    pub reserved_write_bytes: u64,
}

impl Cost {
    pub(crate) fn total(self, next: Self) -> Self {
        Self {
            wall_ms: self.wall_ms.saturating_add(next.wall_ms),
            allocation_ms: self.allocation_ms.saturating_add(next.allocation_ms),
            work_macs: self.work_macs.saturating_add(next.work_macs),
            spend_microusd: self.spend_microusd.saturating_add(next.spend_microusd),
            ssd_write_bytes: self.ssd_write_bytes.saturating_add(next.ssd_write_bytes),
            reserved_write_bytes: self
                .reserved_write_bytes
                .saturating_add(next.reserved_write_bytes),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields)]
/// One independently assigned arm, source, task, length, seed and repeat.
pub struct Cell {
    pub arm: ArmId,
    pub task: String,
    pub length: usize,
    pub source: String,
    pub seed: u64,
    pub repeat: u32,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
/// Outcome used in reporting attempted and unrun assignments.
pub enum Outcome {
    Completed,
    Progress,
    Failed,
    TimedOut,
    Refused,
    Retried,
    RolledBack,
    Abandoned,
    Stopped,
    Unrun,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
/// A single outcome and its charged work.
pub struct Attempt {
    pub outcome: Outcome,
    pub reason: String,
    pub cost: Cost,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
/// Assigned, attempted and completed counts with all costs.
pub struct Denominators {
    pub assigned: usize,
    pub attempted: usize,
    pub completed: usize,
    pub attempts: usize,
    pub cost: Cost,
    pub cost_per_success_microusd: Option<f64>,
}

/// Reconciles against a separately preregistered list of cells. Missing assignments and outcomes
/// are refused. Every attempted outcome contributes its cost, including unsuccessful ones.
pub(crate) fn reconcile(
    assigned: &[Cell],
    entries: &BTreeMap<Cell, Vec<Attempt>>,
) -> Result<Denominators> {
    let cells: BTreeSet<_> = assigned.iter().collect();
    if cells.is_empty() || cells.len() != assigned.len() || !cells.into_iter().eq(entries.keys()) {
        return Err(Error::Invalid("assigned cell inventory differs"));
    }
    let mut totals = Denominators {
        assigned: assigned.len(),
        attempted: 0,
        completed: 0,
        attempts: 0,
        cost: Cost::default(),
        cost_per_success_microusd: None,
    };
    for (cell, attempts) in entries {
        if cell.length == 0 || cell.task.is_empty() || cell.source.is_empty() || attempts.is_empty()
        {
            return Err(Error::Invalid("cell identity or attempt list"));
        }
        if attempts.len() == 1 && attempts[0].outcome == Outcome::Unrun {
            if attempts[0].cost != Cost::default() || attempts[0].reason.is_empty() {
                return Err(Error::Invalid("unrun reason or cost"));
            }
            continue;
        }
        totals.attempted += 1;
        for (index, attempt) in attempts.iter().enumerate() {
            match attempt.outcome {
                Outcome::Completed if index + 1 == attempts.len() => totals.completed += 1,
                Outcome::Completed | Outcome::Unrun => {
                    return Err(Error::Invalid("terminal attempt ordering"));
                }
                _ if attempt.reason.trim().is_empty() => {
                    return Err(Error::Invalid("missing attempt reason"));
                }
                _ => (),
            }
            totals.attempts += 1;
            totals.cost = totals.cost.total(attempt.cost);
        }
    }
    totals.cost_per_success_microusd =
        (totals.completed > 0).then(|| totals.cost.spend_microusd as f64 / totals.completed as f64);
    Ok(totals)
}
