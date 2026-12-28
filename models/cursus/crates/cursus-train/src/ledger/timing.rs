use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::Digest;

use crate::{
    Error, Result,
    manifest::{is_digest, sha256},
    state::Rng,
};

/// Independent reset witnesses for every mutable resource used by the timing driver.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResetEvidence {
    pub allocation_sha256: String,
    pub rng_sha256: String,
    pub cache_sha256: String,
    pub state_sha256: String,
}

impl ResetEvidence {
    /// Compact fingerprint of the four required reset identities.
    pub fn fingerprint(&self) -> Result<String> {
        if [&self.allocation_sha256, &self.rng_sha256, &self.cache_sha256, &self.state_sha256]
            .into_iter()
            .any(|value| !is_digest(value))
        {
            return Err(Error::Invalid("missing timing reset identity"));
        }
        Ok(sha256(&serde_json::to_vec(self)?))
    }
}

/// One assigned pair, before any timing is attempted.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TimingPair {
    pub source: String,
    pub seed: u64,
    pub pair: u32,
    pub candidate_first: bool,
    pub reset_sha256: String,
}

/// A positive even count of at least six is paired and shuffled by the independent schedule seed.
pub fn schedule(
    schedule_seed: u64,
    source: &str,
    seed: u64,
    pairs: u32,
    reset: &ResetEvidence,
) -> Result<Vec<TimingPair>> {
    if pairs < 6 || !pairs.is_multiple_of(2) || source.is_empty() || seed == schedule_seed {
        return Err(Error::Invalid("invalid timing schedule seed, case or count"));
    }
    let orders = order(schedule_seed, source, seed, pairs)?;
    let reset_sha256 = reset.fingerprint()?;
    Ok(orders
        .into_iter()
        .enumerate()
        .map(|(index, candidate_first)| TimingPair {
            source: source.into(),
            seed,
            pair: index as u32,
            candidate_first,
            reset_sha256: reset_sha256.clone(),
        })
        .collect())
}

fn order(schedule_seed: u64, source: &str, seed: u64, pairs: u32) -> Result<Vec<bool>> {
    let hash = sha2::Sha256::digest(serde_json::to_vec(&(schedule_seed, source, seed))?);
    let mut prefix = [0; 8];
    prefix.copy_from_slice(&hash[..8]);
    let mut rng = Rng { state: u64::from_le_bytes(prefix), draws: 0 };
    let capacity = pairs as usize;
    let mut orders = Vec::new();
    orders.try_reserve_exact(capacity).map_err(|_| Error::Invalid("unbounded timing schedule"))?;
    orders.extend((0..pairs).map(|index| index.is_multiple_of(2)));
    for end in (1..orders.len()).rev() {
        orders.swap(end, (rng.draw() % (end as u64 + 1)) as usize);
    }
    Ok(orders)
}

/// Checks a preregistered timing list. Use [schedule] to generate its balanced order.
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
    for (&(source, seed), group) in &groups {
        let keys: BTreeSet<_> = group.iter().map(|pair| pair.pair).collect();
        let first = group.iter().filter(|pair| pair.candidate_first).count();
        let expected = order(
            schedule_seed,
            source,
            seed,
            u32::try_from(group.len()).map_err(|_| Error::Invalid("timing schedule count"))?,
        )?;
        if !group.iter().enumerate().all(|(index, pair)| {
            pair.pair as usize == index && pair.candidate_first == expected[index]
        }) || first < 3
            || first * 2 != group.len()
            || keys.len() != group.len()
            || group.iter().any(|pair| pair.reset_sha256 != group[0].reset_sha256)
        {
            return Err(Error::Invalid("incomplete pairs, timing order or reset"));
        }
    }
    Ok(())
}

/// Independent trial side, recorded in chronological rather than sorted order.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Control,
    Candidate,
}

/// An actual timing outcome. Successful CPU controls can remain unmeasured.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TimedResult {
    Completed { elapsed_ms: Option<u64> },
    Failed(String),
    Unrun,
}

/// Both observed trial sides or a reason for missing work, in execution order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PairObservation {
    pub assignment: TimingPair,
    pub results: [(Side, TimedResult); 2],
}

/// Resets allocations, RNG, cache and state before each side, verifies the reset receipt, and
/// retains failed and unrun sides without inventing an elapsed time.
pub fn execute(
    schedule_seed: u64,
    pairs: &[TimingPair],
    mut reset: impl FnMut(&TimingPair, Side) -> Result<ResetEvidence>,
    mut run: impl FnMut(&TimingPair, Side) -> Result<Option<u64>>,
) -> Result<Vec<PairObservation>> {
    validate_timing(schedule_seed, pairs)?;
    Ok(pairs
        .iter()
        .map(|pair| {
            let sides = if pair.candidate_first {
                [Side::Candidate, Side::Control]
            } else {
                [Side::Control, Side::Candidate]
            };
            let mut refused = false;
            let results = sides.map(|side| {
                let outcome = if refused {
                    TimedResult::Unrun
                } else {
                    let check = reset(pair, side).and_then(|observed| {
                        if observed.fingerprint()? != pair.reset_sha256 {
                            return Err(Error::Admission(
                                "timing reset differs from original state",
                            ));
                        }
                        run(pair, side)
                    });
                    match check {
                        Ok(elapsed_ms) => TimedResult::Completed { elapsed_ms },
                        Err(error) => {
                            refused = true;
                            TimedResult::Failed(error.to_string())
                        }
                    }
                };
                (side, outcome)
            });
            PairObservation { assignment: pair.clone(), results }
        })
        .collect())
}
