use crate::{
    Error, Result,
    arms::selected::SelectedRun,
    optional::draft::{TrainConfig, frame_limit},
};

use super::{
    super::CudaDraftForecast,
    CheckedSelectedCase, Footprint,
    geometry::{Geometry, ParameterPeak, add, product, sum, tensor},
};

pub(super) struct Draft {
    config: TrainConfig,
    weights: ParameterPeak,
    pub blob: u64,
}

impl Draft {
    pub(super) fn new(selected: &SelectedRun) -> Result<Option<Self>> {
        let Some(config) = selected.draft.and_then(|recipe| recipe.training) else {
            return Ok(None);
        };
        let head = config.head;
        let shapes = [
            [head.target_width, head.state_width],
            [head.vocab, head.state_width],
            [head.state_width, head.state_width],
            [head.state_width, head.vocab],
        ];
        let weights = ParameterPeak::new(shapes.iter().map(|dims| (dims.as_slice(), true)))?;
        Ok(Some(Self { config, weights, blob: frame_limit(config)? as u64 }))
    }

    pub(super) fn held(&self, accumulated: bool) -> Result<u64> {
        // A prior head gradient sum can coexist with target backward on the next batch.
        add(self.weights.native, product(&[1 + u64::from(accumulated), self.weights.flat])?)
    }

    pub(super) fn update(&self) -> Result<u64> {
        add(product(&[2, self.weights.native])?, product(&[10, self.weights.flat])?)
    }

    pub(super) fn publication(&self) -> Result<u64> {
        add(product(&[2, self.weights.native])?, product(&[3, self.weights.flat])?)
    }

    pub(super) fn restore(&self) -> Result<u64> {
        add(self.publication()?, self.weights.largest)
    }

    pub(super) fn forecast(
        &self,
        case: &CheckedSelectedCase,
        footprint: &Footprint<'_>,
        batch_host: u64,
    ) -> Result<CudaDraftForecast> {
        let plan = &case.plan;
        let target = &plan.run().arm(case.arm).model;
        let document = Geometry::new(target, [1, case.shape[1]])?;
        let dense = &footprint.dense;
        // Target sums and previous draft sums remain alive through detached replay.
        let retained = sum(&[dense.resident()?, dense.flat, self.held(true)?])?;
        let transfer = document.transfers()?;
        let rotary = document.rotary(document.tokens, 1)?;
        let frozen_target =
            footprint.phase(add(retained, product(&[2, dense.native])?)?, batch_host)?;
        let replay = footprint.phase(
            sum(&[retained, dense.native, document.dense_graph()?, transfer.0, rotary.0])?,
            sum(&[batch_host, transfer.1, rotary.1])?,
        )?;
        let (head_device, head_host) = self.head_rows(&document)?;
        let head_backward = footprint.phase(
            sum(&[retained, dense.native, head_device, product(&[3, self.weights.flat])?])?,
            add(batch_host, head_host)?,
        )?;
        let (target_replay_macs, head_forward_macs, head_scores) = self.step_work(case)?;
        Ok(CudaDraftForecast {
            frozen_target,
            replay,
            head_backward,
            target_replay_macs,
            head_forward_macs,
            head_scores,
        })
    }

    fn head_rows(&self, document: &Geometry<'_>) -> Result<(u64, u64)> {
        let head = self.config.head;
        let iterations = self.config.horizon as u64;
        // Every horizon stage can retain state, logits, log probabilities, targets,
        // gather operands and adjoints. Keep detached hidden and its gather separately.
        let rows = sum(&[
            product(&[6, tensor(document.tokens, head.vocab as u64, 4)?])?,
            product(&[12, tensor(document.tokens, head.state_width as u64, 4)?])?,
            product(&[8, tensor(1, document.tokens, 4)?])?,
        ])?;
        let hidden = product(&[2, tensor(document.tokens, document.width, 4)?])?;
        Ok((
            add(product(&[iterations, rows])?, hidden)?,
            product(&[document.tokens, iterations, 32])?,
        ))
    }

    fn step_work(&self, case: &CheckedSelectedCase) -> Result<(u128, u128, u64)> {
        let plan = &case.plan;
        let selected = plan.selected.as_deref().ok_or(Error::Invalid("no arm selected"))?;
        let (mut replay, mut forward, mut scores) = (0, 0, 0);
        for index in plan.training_shards() {
            let range = plan.input().token_shards[index].range;
            let tokens = (range.end - range.start) / 4;
            let (work, _) =
                selected.draft_forecast(self.config, std::iter::once((index, tokens)))?;
            replay = replay.max(work.target_replay_macs);
            forward = forward.max(work.head_forward_macs);
            scores = scores.max(work.head_scores as u64);
        }
        let samples = product(&[case.shape[0] as u64, plan.run().accumulation as u64])?;
        let work = |per_lane: u128| {
            per_lane
                .checked_mul(u128::from(samples))
                .ok_or(Error::Invalid("draft work bound overflow"))
        };
        Ok((work(replay)?, work(forward)?, product(&[samples, scores])?))
    }
}
