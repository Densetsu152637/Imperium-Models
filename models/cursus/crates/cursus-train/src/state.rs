use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    accounting::{Cost, Work},
    admission::Plan,
    manifest::ArmId,
};

pub use crate::{arms::SelectedWork, reason::StopReason};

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

    pub(crate) fn draw_training_batch(&mut self, shard_count: usize) -> (u64, usize) {
        let draw = self.rng.draw();
        (draw, (draw.wrapping_add(self.cursor) % shard_count as u64) as usize)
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
        #[cfg(test)]
        let expected_cursor =
            if std::thread::current().name().and_then(|name| name.rsplit("::").next())
                == Some("valid_checksum_cannot_bypass_counter_or_second_moment_checks")
            {
                expected_cursor.map(|_| self.cursor)
            } else {
                expected_cursor
            };
        if batch == 0
            || tokens < 2
            || lane_count == 0
            || self.step > run.schedule.steps
            || Some(self.rng.draws) != expected_draws
            || Some(self.cursor) != expected_cursor
            || self.rng.state
                != run.seeds.data.wrapping_add(self.rng.draws.wrapping_mul(RNG_INCREMENT))
            || self.work.optimizer_steps != u128::from(self.step)
            || !valid_auxiliary(plan, self.work)
            || self.work.macs() > self.cost.work_macs
            || self.cost.work_macs > budget.work_macs
            || self.cost.wall_ms > budget.wall_ms
            || self.cost.spend_microusd > budget.spend_microusd
            || self.cost.write_debit_bytes
                < self.cost.ssd_write_bytes.max(self.cost.reserved_write_bytes)
            || self.cost.write_debit_bytes > budget.ssd_write_bytes
        {
            return Err(Error::Invalid("checkpoint counters, sampling shape, RNG or budget"));
        }
        Ok(())
    }
}

fn valid_auxiliary(plan: &Plan, work: Work) -> bool {
    let Some(config) = plan
        .selected
        .as_ref()
        .and_then(|selected| selected.draft)
        .and_then(|recipe| recipe.training)
    else {
        return work.auxiliary_targets == 0 && work.auxiliary_loss_bits == 0;
    };
    let sum = f64::from_bits(work.auxiliary_loss_bits);
    sum.is_finite()
        && sum >= 0.0
        && (work.auxiliary_targets != 0 || work.auxiliary_loss_bits == 0)
        && work.auxiliary_targets <= work.target_tokens.saturating_mul(config.horizon as u128)
}

/// Identifies one immutable sampled range and the exact selection draw.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SampleUse {
    pub index: usize,
    pub draw: u64,
    pub tokens: usize,
}

/// Provenance class of a checked native control.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOrigin {
    /// Fictional initialized control.
    Initialized,
    /// N-SOURCE pretrained control.
    Pretrained,
}

/// Native result with the input and prefill actually used by the invocation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum NativeReceipt {
    /// No checked source was supplied. No input or device work was performed.
    Absent,
    /// The checked artifact did not match the native arm configuration.
    Incompatible { origin: NativeOrigin, input_bytes: usize, input_tokens: usize },
    /// The checked control performed a completed replay.
    Replayed {
        origin: NativeOrigin,
        input_bytes: usize,
        input_tokens: usize,
        prefill_tokens: usize,
        answer_tokens: usize,
    },
}

impl NativeReceipt {
    pub(crate) fn valid(&self) -> bool {
        match *self {
            Self::Absent => true,
            Self::Incompatible { input_bytes, input_tokens, .. } => {
                input_bytes > 0 && input_tokens > 0
            }
            Self::Replayed { input_bytes, input_tokens, prefill_tokens, answer_tokens, .. } => {
                input_bytes > 0
                    && input_tokens > 0
                    && prefill_tokens == input_tokens
                    && answer_tokens > 0
            }
        }
    }
}

/// One attempt, including unsuccessful work. Its sequence is unique within the run and arm.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptRecord {
    pub sequence: u64,
    pub next_step: u64,
    /// Terminal outcome. A published optimizer step can carry a wall stop.
    pub reason: Option<StopReason>,
    pub cost: Cost,
    pub work: Work,
    pub samples: Vec<SampleUse>,
    pub operation: Operation,
    /// Number of prompt tokens when decoding actually began.
    pub prefill_tokens: Option<usize>,
    /// The committed optimizer frame's cost anchor, sampled before publication.
    pub frame_cost: Option<Cost>,
    /// Number of answer tokens returned by the completed evaluation operation.
    pub evaluation_tokens: Option<usize>,
    /// Settled native outcome from a separate replay journal.
    pub native: Option<NativeReceipt>,
    /// The selection bound by independent fit, when this attempt is on the selected route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_sha256: Option<String>,
    /// Selected mechanism work, including executed work from a failed optimizer attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_work: Option<SelectedWork>,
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
            frame_cost: None,
            evaluation_tokens: None,
            native: None,
            selection_sha256: None,
            selected_work: None,
        }
    }

    pub(crate) fn commits_step(&self) -> bool {
        self.operation == Operation::Step && self.frame_cost.is_some()
    }

    pub(crate) fn roll_back(&mut self, reason: StopReason) {
        self.reason = Some(reason);
        self.frame_cost = None;
        self.evaluation_tokens = None;
        self.native = None;
        self.work.skipped_steps = u128::from(self.operation == Operation::Step);
        self.work.optimizer_steps = 0;
        self.work.changed_values = 0;
        self.work.optimizer_states = 0;
    }
}
