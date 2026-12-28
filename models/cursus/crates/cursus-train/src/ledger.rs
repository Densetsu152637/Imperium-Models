mod measurement;
mod memory;
mod work;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    manifest::{ArmId, is_digest},
};

pub use measurement::ResourceRecord;
pub use memory::MemoryLedger;
pub use work::{ControlLedger, Work, dense_250m};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Cost {
    pub wall_ms: u64,
    pub allocation_ms: u64,
    pub work_macs: u128,
    pub spend_microusd: u64,
}

impl Cost {
    pub(crate) fn total(self, next: Self) -> Self {
        Self {
            wall_ms: self.wall_ms.saturating_add(next.wall_ms),
            allocation_ms: self.allocation_ms.saturating_add(next.allocation_ms),
            work_macs: self.work_macs.saturating_add(next.work_macs),
            spend_microusd: self.spend_microusd.saturating_add(next.spend_microusd),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields)]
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
pub enum Outcome {
    Completed,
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
pub struct Attempt {
    pub outcome: Outcome,
    pub reason: String,
    pub cost: Cost,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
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
pub fn reconcile(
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

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TimingPair {
    pub source: String,
    pub seed: u64,
    pub pair: u32,
    pub candidate_first: bool,
    /// Reset contract covers allocations, RNG, cache and trainer state.
    pub reset_sha256: String,
}

/// At least six pairs with balanced order per source and seed and the same pinned reset.
pub fn validate_timing(schedule_seed: u64, pairs: &[TimingPair]) -> Result<()> {
    let mut groups: BTreeMap<(&str, u64), Vec<&TimingPair>> = BTreeMap::new();
    for pair in pairs {
        if pair.source.is_empty() || pair.seed == schedule_seed || !is_digest(&pair.reset_sha256) {
            return Err(Error::Invalid("timing schedule identity"));
        }
        groups.entry((&pair.source, pair.seed)).or_default().push(pair);
    }
    if groups.is_empty() {
        return Err(Error::Invalid("empty timing schedule"));
    }
    for group in groups.values() {
        let keys: BTreeSet<_> = group.iter().map(|pair| pair.pair).collect();
        let first = group.iter().filter(|pair| pair.candidate_first).count();
        if first < 3
            || first * 2 != group.len()
            || keys.len() != group.len()
            || group.iter().any(|pair| pair.reset_sha256 != group[0].reset_sha256)
        {
            return Err(Error::Invalid("incomplete pairs, timing order or reset"));
        }
    }
    Ok(())
}
