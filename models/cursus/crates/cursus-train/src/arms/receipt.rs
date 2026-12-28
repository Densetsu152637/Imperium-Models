use cursus_model::halting::{Decision, Route};
use serde::{Deserialize, Serialize};

use super::ArmWork;
use crate::{Error, Result};

/// Realized work of one selected attempt, with per-position halting decisions when present.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedWork {
    pub gate_macs: u128,
    pub skipped_middle: u128,
    pub full_depth_macs: u128,
    pub feedback_macs: u128,
    pub feedback_provisional_blocks: u128,
    pub feedback_control_ops: u128,
    pub mix_macs: u128,
    pub mix_element_ops: u128,
    pub stratum: String,
    pub exits: Vec<SelectedExit>,
}

/// Work observed under a selected draft recipe. Zero-sized settings identify loss-off.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DraftTrainingWork {
    pub state_width: usize,
    pub horizon: usize,
    pub target_replay_macs: u128,
    pub head_starts: usize,
    pub head_scores: usize,
    pub head_transitions: usize,
    pub head_forward_macs: u128,
    pub head_backward_bound: u128,
    /// The head optimizer produced a candidate, including attempts that later rolled back.
    #[serde(default, skip_serializing_if = "is_false")]
    pub prepared_update: bool,
}

impl DraftTrainingWork {
    pub(crate) fn observed(
        config: Option<crate::optional::draft::TrainConfig>,
        work: crate::optional::draft::DraftWork,
        prepared_update: bool,
    ) -> Self {
        Self {
            state_width: config.map_or(0, |config| config.head.state_width),
            horizon: config.map_or(0, |config| config.horizon),
            target_replay_macs: work.target_replay_macs,
            head_starts: work.head_starts,
            head_scores: work.head_scores,
            head_transitions: work.head_transitions,
            head_forward_macs: work.head_forward_macs,
            head_backward_bound: work.head_backward_macs,
            prepared_update,
        }
    }
}

fn is_false(value: &bool) -> bool {
    !value
}

/// An actual selected exit, indexed by sampled shard and position before padding.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedExit {
    pub microbatch: usize,
    pub shard_index: usize,
    pub segment: usize,
    pub position: usize,
    pub depth: usize,
    pub gate_evaluations: usize,
    pub route: ExitRoute,
}

/// Recorded outcome of the adaptive gate or its fixed-depth control.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitRoute {
    Disabled,
    Fixed,
    Stop,
    Continue,
    Fallback,
    AtLimit,
}

impl From<Route> for ExitRoute {
    fn from(route: Route) -> Self {
        match route {
            Route::Disabled => Self::Disabled,
            Route::Fixed => Self::Fixed,
            Route::Adaptive(Decision::Stop) => Self::Stop,
            Route::Adaptive(Decision::Continue) => Self::Continue,
            Route::Adaptive(Decision::Fallback) => Self::Fallback,
            Route::Adaptive(Decision::AtLimit) => Self::AtLimit,
        }
    }
}

impl SelectedWork {
    pub(crate) fn new(stratum: String) -> Self {
        Self {
            gate_macs: 0,
            skipped_middle: 0,
            full_depth_macs: 0,
            feedback_macs: 0,
            feedback_provisional_blocks: 0,
            feedback_control_ops: 0,
            mix_macs: 0,
            mix_element_ops: 0,
            stratum,
            exits: Vec::new(),
        }
    }

    pub(crate) fn observe(
        &mut self,
        work: &ArmWork,
        microbatch: usize,
        samples: &[(usize, Vec<usize>)],
    ) -> Result<()> {
        self.gate_macs += work.gate_macs;
        self.skipped_middle += work.skipped_middle;
        self.full_depth_macs += work.full_depth_macs;
        self.feedback_macs += work.feedback_macs;
        self.feedback_provisional_blocks += work.feedback_provisional_blocks;
        self.feedback_control_ops += work.feedback_control_ops;
        self.mix_macs += work.mix_macs;
        self.mix_element_ops += work.mix_element_ops;
        for exit in &work.exits {
            let &(shard_index, _) = samples
                .get(exit.lane)
                .filter(|(_, ids)| exit.position < ids.len())
                .ok_or(Error::Invalid("arm receipt has an unknown source position"))?;
            self.exits.push(SelectedExit {
                microbatch,
                shard_index,
                segment: exit.segment,
                position: exit.position,
                depth: exit.depth,
                gate_evaluations: exit.gate_evaluations,
                route: exit.route.into(),
            });
        }
        Ok(())
    }
}
