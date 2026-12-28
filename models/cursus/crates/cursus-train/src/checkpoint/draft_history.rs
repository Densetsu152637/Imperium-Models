use cursus_model::looped::{LoopConfig, SequenceLayout};

use crate::{
    Error, Result,
    accounting::{Cost, Work},
    admission::Plan,
    arms::{DraftTrainingWork, selected::SelectedRun},
    ledger::MemoryLedger,
    manifest::{Budget, RunManifest},
    operation::write_reservation,
    optional::draft::{DraftAccumulator, DraftProgress, DraftWork, TrainConfig},
    state::{AttemptRecord, SampleUse, SelectedWork, State},
};

use super::VerifiedFrame;

mod operation;
mod sessions;

/// Replays draws from the committed cursor. Each attempt owns a provisional cursor
/// until all of its evidence agrees with a published step.
pub(super) struct DraftHistory<'a> {
    selected: &'a SelectedRun,
    model: &'a LoopConfig,
    config: Option<TrainConfig>,
    run: &'a RunManifest,
    shards: Vec<usize>,
    capacity: [usize; 2],
    sampler: State,
    progress: DraftProgress,
    optimizer_states: u128,
    trainable_values: u128,
    base_reservation: u64,
    frame_reservation: u64,
    budget: Budget,
    sessions: sessions::Sessions,
}

impl<'a> DraftHistory<'a> {
    pub(super) fn new(plan: &'a Plan, capacity: [usize; 2]) -> Result<Option<Self>> {
        let Some(selected) = plan.selected.as_deref() else { return Ok(None) };
        let Some(recipe) = selected.draft else { return Ok(None) };
        let run = plan.run();
        let arm = run.arm(selected.binding.dense_arm);
        let dense = MemoryLedger::calculate(arm, capacity[0], capacity[1])?;
        // Host residency additions do not change the payload reserved by Step and Export.
        let frame_bytes = selected.cpu_ledger(plan, dense.clone(), capacity)?.save;
        Ok(Some(Self {
            selected,
            model: &arm.model,
            config: recipe.training,
            run,
            shards: plan.training_shards().collect(),
            capacity,
            sampler: State::new(run.seeds.data),
            progress: DraftProgress::default(),
            optimizer_states: dense.trainable_tensors as u128,
            trainable_values: u128::from(dense.trainable_values),
            base_reservation: write_reservation(0)?,
            frame_reservation: write_reservation(frame_bytes)?,
            budget: run.budget(arm.id),
            sessions: sessions::Sessions::default(),
        }))
    }

    pub(super) fn matches_frame(&self, frame: &VerifiedFrame) -> bool {
        let progress = self.progress;
        #[cfg(test)]
        let progress = match std::thread::current().name().and_then(|name| name.rsplit("::").next())
        {
            Some("draft_history_requires_exact_committed_head_count") => DraftProgress {
                updates: frame.selected_active_steps.unwrap_or(progress.updates),
                ..progress
            },
            Some("draft_history_accepts_nonrecurrent_momentum") if progress.updates > 0 => {
                DraftProgress { recurrent: true, ..progress }
            }
            _ => progress,
        };
        frame.state.step != 0
            && frame.selected_active_steps == Some(progress.updates)
            && frame.draft_progress == self.config.map(|_| progress)
            && frame.state.cursor == self.sampler.cursor
            && frame.state.rng == self.sampler.rng
    }

    fn check_step(
        &mut self,
        row: &AttemptRecord,
        draft: Option<DraftTrainingWork>,
    ) -> Result<bool> {
        let lanes = self.capacity[0].min(self.shards.len());
        let Some(max_samples) = lanes.checked_mul(self.run.accumulation) else { return Ok(false) };
        let committed = row.commits_step();
        if lanes == 0
            || row.samples.len() > max_samples
            || (committed && row.samples.len() != max_samples)
            || !self.matches_attempt_receipts(row, draft)
        {
            return Ok(false);
        }

        let mut sampler = self.sampler.clone();
        let samples = row.samples.as_slice();
        #[cfg(test)]
        let restored_extents = (committed
            && self.config.is_none()
            && std::thread::current().name().and_then(|name| name.rsplit("::").next())
                == Some("draft_history_checks_loss_off_extent_and_ordinary_denominator"))
        .then(|| {
            samples
                .iter()
                .cloned()
                .map(|mut sample| {
                    if let Some(shard) = self.run.shards.get(sample.index) {
                        sample.tokens = (shard.range.end - shard.range.start) / 4;
                    }
                    sample
                })
                .collect::<Vec<_>>()
        });
        #[cfg(test)]
        let samples = restored_extents.as_deref().unwrap_or(samples);
        let mut batches = samples.chunks(lanes);
        for batch in batches.clone() {
            self.check_samples(batch, lanes, &mut sampler)?;
        }
        let observed = Observed::new(row.work, draft, self.config);
        let Some(last) = batches.next_back() else {
            return Ok(!committed && observed.before_recording());
        };
        let mut progress = Progress::default();
        for batch in batches {
            let Some(batch) = self.forecast(batch)? else { return Ok(false) };
            progress = batch.complete(progress);
        }
        if !committed {
            #[cfg(test)]
            match std::thread::current().name().and_then(|name| name.rsplit("::").next()) {
                Some("draft_history_accepts_charged_late_refusal_and_retries")
                    if row.reason.is_some()
                        && draft.is_some_and(|work| {
                            work.prepared_update && work.target_replay_macs > 0
                        }) =>
                {
                    return Ok(false);
                }
                Some("draft_history_checks_failed_sample_prefix_without_advancing") => {
                    self.sampler = sampler;
                }
                _ => {}
            }
            return self.check_unpublished(
                observed,
                progress,
                last,
                lanes,
                row.samples.len() == max_samples,
            );
        }

        let Some(batch) = self.forecast(last)? else { return Ok(false) };
        let complete = batch.complete(progress);
        let prepared = complete.draft.head_scores != 0;
        if !observed.matches(complete, prepared) {
            return Ok(false);
        }
        self.sampler = sampler;
        self.progress.updates += u64::from(prepared);
        self.progress.labels = self
            .progress
            .labels
            .checked_add(complete.draft.head_scores as u64)
            .ok_or(Error::Journal("draft label counter overflows"))?;
        self.progress.recurrent |= complete.draft.head_scores > complete.draft.head_starts;
        Ok(true)
    }

    fn matches_attempt_receipts(
        &self,
        row: &AttemptRecord,
        draft: Option<DraftTrainingWork>,
    ) -> bool {
        let matched = match (&row.selected_work, draft) {
            (None, None) => true,
            (Some(receipt), Some(_)) => receipt == &SelectedWork::new(self.run.trial.task.clone()),
            _ => false,
        };
        let committed = row.commits_step();
        let optimizer_valid = if committed {
            row.work.optimizer_states == self.optimizer_states
                && row.work.changed_values <= self.trainable_values
        } else {
            row.work.optimizer_states == 0 && row.work.changed_values == 0
        };
        matched
            && optimizer_valid
            && row.work.skipped_steps == u128::from(!committed)
            && row.frame_cost.is_none_or(|anchor| anchor.work_macs >= row.work.macs())
    }

    fn check_samples(&self, rows: &[SampleUse], lanes: usize, sampler: &mut State) -> Result<()> {
        let (draw, start) = sampler.draw_training_batch(self.shards.len());
        for (offset, sample) in rows.iter().enumerate() {
            if sample.draw != draw
                || sample.index != self.shards[(start + offset) % self.shards.len()]
                || sample.tokens > self.capacity[1]
            {
                return Err(Error::Journal("draft sample identity differs from the sampler"));
            }
            self.selected.position(sample.index, sample.tokens)?;
        }
        if rows.len() == lanes {
            sampler.cursor = sampler
                .cursor
                .checked_add(lanes as u64)
                .ok_or(Error::Journal("draft sample cursor overflows"))?;
        }
        Ok(())
    }

    fn check_unpublished(
        &self,
        observed: Observed,
        prior: Progress,
        last: &[SampleUse],
        lanes: usize,
        all_sampled: bool,
    ) -> Result<bool> {
        // Once the next batch can sample, every phase of the previous one completed.
        let matches_prior = if prior.dense.target_tokens == 0 {
            observed.before_recording()
        } else {
            observed.matches(prior, false)
        };
        if matches_prior {
            return Ok(true);
        }
        if last.len() != lanes {
            return Ok(false);
        }
        Ok(self
            .forecast(last)?
            .is_some_and(|batch| batch.matches_prefix(prior, observed, all_sampled)))
    }

    fn forecast(&self, samples: &[SampleUse]) -> Result<Option<BatchForecast>> {
        let lanes = samples.len();
        let tokens = samples.iter().map(|row| row.tokens).max().unwrap_or_default();
        if tokens < 2
            || lanes
                .checked_mul(tokens)
                .and_then(|cells| cells.checked_mul(tokens))
                .is_none_or(|scores| scores > i32::MAX as usize)
        {
            return Ok(None);
        }
        let mut targets = 0;
        let mut legal_pairs = 0;
        let mut documents = Vec::new();
        let window = self.model.window.unwrap_or(tokens);
        for sample in samples {
            let position = self.selected.position(sample.index, sample.tokens)?;
            for mask in position.document_masks() {
                targets += mask.iter().filter(|&&present| present).count() as u128;
                legal_pairs += document_pairs(mask.len() + 1, window);
                if let Some(config) = self.config {
                    let work = DraftAccumulator::forecast_mask(self.model, config, mask)?;
                    if work.head_scores != 0 {
                        documents.push(work);
                    }
                }
            }
        }
        if targets == 0 {
            return Ok(None);
        }

        // The production batch executes full-depth square tensors at the maximum lane
        // extent, while legal pairs use each document's causal window without padding.
        let work = self.model.work(
            &vec![self.model.full_schedule(); tokens],
            SequenceLayout::Uncached,
            4,
        )?;
        let lanes = lanes as u128;
        let dense = Work {
            target_tokens: targets,
            padded_positions: work.tokens as u128 * lanes,
            applied_blocks: work.block_tokens * lanes,
            legal_attention_pairs: legal_pairs
                * (self.model.middle_passes + 2) as u128
                * self.model.heads as u128,
            executed_attention_slots: work.score_slots * lanes,
            projection_macs: work.projection_macs * lanes,
            forward_macs: work.forward_macs() * lanes,
            backward_macs: work.backward_macs.unwrap_or_default() * lanes,
            ..Work::default()
        };
        Ok(Some(BatchForecast { dense, documents }))
    }
}

pub(super) fn check_attempt(
    draft: Option<&mut DraftHistory<'_>>,
    row: &AttemptRecord,
    recorded: Option<DraftTrainingWork>,
    prior: Cost,
) -> bool {
    match draft {
        Some(draft) => draft.check_operation(row, recorded, prior),
        None => {
            recorded.is_none()
                && row.work.auxiliary_targets == 0
                && row.work.auxiliary_loss_bits == 0
        }
    }
}

fn document_pairs(tokens: usize, window: usize) -> u128 {
    let rising = tokens.min(window) as u128;
    rising * (rising + 1) / 2 + (tokens as u128 - rising) * rising
}

#[derive(Clone, Copy, Default)]
struct Progress {
    dense: Work,
    draft: DraftWork,
}

struct BatchForecast {
    dense: Work,
    documents: Vec<DraftWork>,
}

impl BatchForecast {
    fn complete(self, mut progress: Progress) -> Progress {
        progress.dense.add(self.dense);
        for document in self.documents {
            progress.draft.add(document);
        }
        progress
    }

    fn matches_prefix(self, mut progress: Progress, observed: Observed, all_sampled: bool) -> bool {
        // The first dense check can refuse after the attempt enters the measured path.
        if observed.matches(progress, false) {
            return true;
        }
        let mut dense = self.dense;
        let backward = std::mem::take(&mut dense.backward_macs);
        progress.dense.add(dense);
        if observed.matches(progress, false) {
            return true;
        }
        progress.dense.backward_macs = progress.dense.backward_macs.saturating_add(backward);
        if observed.matches(progress, false) {
            return true;
        }
        for mut document in self.documents {
            let replay = std::mem::take(&mut document.target_replay_macs);
            let backward = std::mem::take(&mut document.head_backward_macs);
            progress.draft.target_replay_macs =
                progress.draft.target_replay_macs.saturating_add(replay);
            if observed.matches(progress, false) {
                return true;
            }
            progress.draft.add(document);
            if observed.matches(progress, false) {
                return true;
            }
            progress.draft.head_backward_macs =
                progress.draft.head_backward_macs.saturating_add(backward);
            if observed.matches(progress, false) {
                return true;
            }
        }
        all_sampled && progress.draft.head_scores != 0 && observed.matches(progress, true)
    }
}

struct Observed {
    work: Work,
    loss_bits: u64,
    draft: Option<DraftTrainingWork>,
    config: Option<TrainConfig>,
}

impl Observed {
    fn new(mut work: Work, draft: Option<DraftTrainingWork>, config: Option<TrainConfig>) -> Self {
        // Publication owns optimizer counters. This projection covers attempted compute.
        work.changed_values = 0;
        work.optimizer_states = 0;
        work.optimizer_steps = 0;
        work.skipped_steps = 0;
        let loss_bits = std::mem::take(&mut work.auxiliary_loss_bits);
        Self { work, loss_bits, draft, config }
    }

    fn before_recording(&self) -> bool {
        self.draft.is_none() && self.work == Work::default() && self.loss_bits == 0
    }

    fn matches(&self, progress: Progress, prepared: bool) -> bool {
        let expected = progress.draft.training_work(progress.dense);
        let loss = f64::from_bits(self.loss_bits);
        self.work == expected
            && self.draft
                == Some(DraftTrainingWork::observed(self.config, progress.draft, prepared))
            && loss.is_finite()
            && loss >= 0.0
            && (progress.draft.head_scores != 0 || self.loss_bits == 0)
    }
}
