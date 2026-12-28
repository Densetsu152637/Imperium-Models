use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    accounting::{Cost, Work},
    admission::Plan,
    manifest::ArmId,
};

pub use crate::reason::StopReason;

const RNG_INCREMENT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Cumulative telemetry within one operation. The operator must return a fresh receipt
/// at the terminal phase, including when the operation failed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Observation {
    pub stop: Option<StopReason>,
    pub cost: Cost,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub ssd_bytes: u64,
}

/// Tells the operator whether the trainer requires a live poll or a final cost receipt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObservationPhase {
    /// Live stop, resource, and cumulative cost check.
    Live,
    /// Final costs after all model, reader and callback activity, before publication.
    Terminal,
}

/// Fallible telemetry for one operation. Errors or a panic at the terminal phase leave the
/// durable intent unresolved and prevent restart.
pub type Observe<'a> = dyn FnMut(ObservationPhase) -> Result<Observation> + 'a;

/// Operation named by a durable attempt or a crash-recovery intent.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Start,
    Resume,
    Stage,
    Step,
    Evaluate,
    Capture,
    Export,
    Native,
}

/// The solely owned sampling stream. Weight initialization uses its separate manifest seed.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Rng {
    pub state: u64,
    pub draws: u64,
}

impl Rng {
    pub(crate) fn draw(&mut self) -> u64 {
        self.draws = self.draws.saturating_add(1);
        self.state = self.state.wrapping_add(RNG_INCREMENT);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
}

/// The exact logical contents of a committed optimizer boundary.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub step: u64,
    pub cursor: u64,
    pub rng: Rng,
    pub cost: Cost,
    pub work: Work,
}

impl State {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            step: 0,
            cursor: 0,
            rng: Rng { state: seed, draws: 0 },
            cost: Cost::default(),
            work: Work::default(),
        }
    }

    pub(crate) fn validate(
        &self,
        plan: &Plan,
        arm: ArmId,
        [batch, tokens]: [usize; 2],
    ) -> Result<()> {
        let run = plan.run();
        let budget = run.budget(arm);
        let expected_draws = self.step.checked_mul(run.accumulation as u64);
        let lane_count = batch.min(plan.training_shards().count()) as u64;
        let expected_cursor = expected_draws.and_then(|draws| draws.checked_mul(lane_count));
        if batch == 0
            || tokens < 2
            || lane_count == 0
            || self.step > run.schedule.steps
            || Some(self.rng.draws) != expected_draws
            || Some(self.cursor) != expected_cursor
            || self.rng.state
                != run.seeds.data.wrapping_add(self.rng.draws.wrapping_mul(RNG_INCREMENT))
            || self.work.optimizer_steps != u128::from(self.step)
            || self.work.auxiliary_targets != 0
            || self.work.auxiliary_loss_bits != 0
            || self.work.macs() > self.cost.work_macs
            || self.cost.work_macs > budget.work_macs
            || self.cost.wall_ms > budget.wall_ms
            || self.cost.spend_microusd > budget.spend_microusd
            || self.cost.ssd_write_bytes.max(self.cost.reserved_write_bytes)
                > budget.ssd_write_bytes
        {
            return Err(Error::Invalid("checkpoint counters, sampling shape, RNG or budget"));
        }
        Ok(())
    }
}

/// Identifies one immutable sampled range and the exact selection draw.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SampleUse {
    pub index: usize,
    pub draw: u64,
    pub tokens: usize,
}

/// One attempt, including unsuccessful work. Its sequence is unique within the run and arm.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptRecord {
    pub sequence: u64,
    pub next_step: u64,
    pub reason: Option<StopReason>,
    pub cost: Cost,
    pub work: Work,
    pub samples: Vec<SampleUse>,
    pub operation: Operation,
    /// Number of prompt tokens when decoding actually began.
    pub prefill_tokens: Option<usize>,
}

impl AttemptRecord {
    pub(crate) fn new(sequence: u64, next_step: u64, operation: Operation) -> Self {
        Self {
            sequence,
            next_step,
            reason: None,
            cost: Cost::default(),
            work: Work::default(),
            samples: Vec::new(),
            operation,
            prefill_tokens: None,
        }
    }

    pub(crate) fn commits_step(&self) -> bool {
        self.operation == Operation::Step && self.reason.is_none()
    }

    pub(crate) fn roll_back(&mut self, reason: StopReason) {
        self.reason = Some(reason);
        self.work.skipped_steps = u128::from(self.operation == Operation::Step);
        self.work.optimizer_steps = 0;
        self.work.changed_values = 0;
        self.work.optimizer_states = 0;
    }
}
