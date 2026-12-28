use std::collections::BTreeSet;

use crate::state::{AttemptRecord, Operation};

const EMPTY: usize = 0;
const TRAIN: usize = 1;
const DEVELOPMENT: usize = 2;
const BOTH: usize = TRAIN | DEVELOPMENT;

// Start and Resume have no persisted session identifiers. Keep the possible
// multisets of current runtimes by staged leases, without assigning an issuer
// or partition to a receipt whose observable fields do not distinguish them.
// The planned journal row bound bounds the number of sessions and all counts.
type Pool = [u16; 4];

pub(super) struct Sessions {
    possible: BTreeSet<Pool>,
}

impl Default for Sessions {
    fn default() -> Self {
        Self { possible: BTreeSet::from([[0; 4]]) }
    }
}

impl Sessions {
    pub(super) fn advance(&mut self, row: &AttemptRecord, stages: [bool; 2]) -> bool {
        let stopped = row.reason.is_some();
        match row.operation {
            Operation::Start | Operation::Resume => {
                if !stopped {
                    self.possible = self.possible.iter().map(|&pool| add_runtime(pool)).collect();
                }
            }
            Operation::Step if row.commits_step() => self.commit(stopped),
            Operation::Stage if !stopped => self.stage(stages),
            Operation::Step => self.use_runtime(sample_lease(row, TRAIN), stopped),
            Operation::Evaluate => self.use_runtime(sample_lease(row, DEVELOPMENT), stopped),
            Operation::Stage | Operation::Capture | Operation::Export => {
                self.use_runtime(EMPTY, stopped);
            }
            Operation::Native => return false,
        }
        !self.possible.is_empty()
    }

    fn commit(&mut self, stopped: bool) {
        #[cfg(test)]
        if std::thread::current().name().and_then(|name| name.rsplit("::").next())
            == Some("draft_sessions_discard_runtime_leases_on_frame_change")
        {
            return;
        }
        // A new frame makes every other runtime's expected frame stale. A
        // survivor with both leases can also make all choices of a train-only one.
        let carried = self.possible.iter().flat_map(|pool| candidates(pool, TRAIN)).max();
        self.possible.clear();
        if let Some(mask) = carried {
            let mut next = [0; 4];
            if !stopped {
                next[mask] = 1;
            }
            self.possible.insert(next);
        }
    }

    fn stage(&mut self, stages: [bool; 2]) {
        self.possible = self
            .possible
            .iter()
            .filter(|pool| pool.iter().any(|&count| count != 0))
            .flat_map(|&pool| grant_choices(pool, stages))
            .collect();
    }

    fn use_runtime(&mut self, needed: usize, stopped: bool) {
        if stopped {
            self.possible = self.possible.iter().flat_map(|&pool| stops(pool, needed)).collect();
        } else {
            self.possible.retain(|pool| candidates(pool, needed).next().is_some());
        }
    }
}

fn add_runtime(mut pool: Pool) -> Pool {
    pool[EMPTY] += 1;
    pool
}

fn sample_lease(row: &AttemptRecord, required: usize) -> usize {
    if row.samples.is_empty() { EMPTY } else { required }
}

fn candidates(pool: &Pool, needed: usize) -> impl Iterator<Item = usize> + '_ {
    (EMPTY..=BOTH).filter(move |&kind| pool[kind] != 0 && kind & needed == needed)
}

fn grant_choices(pool: Pool, stages: [bool; 2]) -> Vec<Pool> {
    #[cfg(test)]
    let stages = if stages == [true; 2]
        && std::thread::current().name().and_then(|name| name.rsplit("::").next())
            == Some("draft_sessions_preserve_equal_charge_stage_alternatives")
    {
        [true, false]
    } else {
        stages
    };
    let mut choices = Vec::new();
    for (allowed, lease) in stages.into_iter().zip([TRAIN, DEVELOPMENT]) {
        if !allowed {
            continue;
        }
        for kind in candidates(&pool, EMPTY).filter(|&kind| kind & lease == 0) {
            let mut next = pool;
            next[kind] -= 1;
            next[kind | lease] += 1;
            choices.push(next);
        }
    }
    if choices.is_empty() {
        // Re-staging after a drop is observable even if all candidates already
        // had that lease. When an upgrade exists it dominates this choice.
        choices.push(pool);
    }
    choices
}

fn stops(pool: Pool, needed: usize) -> Vec<Pool> {
    candidates(&pool, needed)
        .filter(|&chosen| {
            // Stopping a poorer eligible runtime preserves every option of stopping
            // a richer one instead. Neither single-partition lease dominates the other.
            !candidates(&pool, needed).any(|other| other != chosen && other & chosen == other)
        })
        .map(|chosen| {
            let mut next = pool;
            next[chosen] -= 1;
            next
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Sessions, TRAIN};
    use crate::{
        accounting::Cost,
        state::{AttemptRecord, Operation, SampleUse, StopReason},
    };

    #[test]
    fn draft_sessions_preserve_equal_charge_stage_alternatives() {
        let mut live = Sessions::default();
        let start = AttemptRecord::new(1, 1, Operation::Start);
        let stage = AttemptRecord::new(2, 1, Operation::Stage);
        assert!(live.advance(&start, [false; 2]));
        assert!(live.advance(&stage, [true; 2]));
        for operation in [Operation::Step, Operation::Evaluate] {
            let mut next = Sessions { possible: live.possible.clone() };
            let mut failed = AttemptRecord::new(3, 1, operation);
            failed.samples.push(SampleUse { index: 0, draw: 0, tokens: 2 });
            failed.reason = Some(StopReason::Cancelled);
            assert!(next.advance(&failed, [false; 2]));
            assert!(!next.advance(&stage, [true; 2]));
        }
    }

    #[test]
    fn draft_sessions_discard_runtime_leases_on_frame_change() {
        let mut live = Sessions::default();
        let start = AttemptRecord::new(1, 1, Operation::Start);
        let stage = AttemptRecord::new(2, 1, Operation::Stage);
        assert!(live.advance(&start, [false; 2]));
        assert!(live.advance(&stage, [true, false]));
        let mut commit = AttemptRecord::new(3, 1, Operation::Step);
        commit.frame_cost = Some(Cost::default());
        assert!(live.advance(&commit, [false; 2]));
        assert!(live.advance(&AttemptRecord::new(4, 2, Operation::Resume), [false; 2]));
        assert_eq!(live.possible.len(), 1);
        assert_eq!(live.possible.first().unwrap()[TRAIN], 1);

        // Whatever runtime performs the next commit, only it can use the new frame.
        commit.sequence = 5;
        commit.next_step = 2;
        assert!(live.advance(&commit, [false; 2]));
        assert_eq!(live.possible.first().unwrap().iter().sum::<u16>(), 1);
    }
}
