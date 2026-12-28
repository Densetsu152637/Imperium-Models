use burn::module::Module;
use cursus_model::looped::{ArmTrainingBatch, SequenceLayout};

use super::{RunIo, Trainer};
use crate::{
    Error, Result,
    accounting::Work,
    admission::{AuthorityProvider, Plan, Purpose, StagedShards},
    arms::{SelectedInputs, decode::SelectedDecoder, runtime::ArmRuntime},
    device::VerifiedFit,
    evaluation::{DecodeRecord, Decoded, decode_with},
    ledger::MemoryLedger,
    operation::{Pending, guarded},
    parameters::{Values, finite},
    state::{Observe, SelectedWork, State, StopReason},
    step::Accumulated,
};

type Evaluation<'a, 'trace> = (&'a [usize], usize, Option<&'trace mut dyn FnMut(&DecodeRecord)>);

impl Trainer {
    /// Starts an explicit selected CPU run through the common signed FIT and checkpoint path.
    /// Candidate metadata must match the issuer's pinned identities and declared resource bounds.
    pub fn start_selected_cpu(
        plan: &Plan,
        selection: SelectedInputs<'_>,
        authority: &dyn AuthorityProvider,
        fit: &VerifiedFit,
        io: RunIo<'_>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        fit.check_selected_inputs(plan, &selection)?;
        let plan = plan.with_selection(selection)?;
        let arm =
            plan.selected.as_ref().ok_or(Error::Invalid("no arm selected"))?.binding.dense_arm;
        Self::open_cpu(&plan, authority, arm, false, fit, io, write_ledger)
    }

    /// Reopens a selected run with fresh fit authority and exactly the committed frame identity.
    /// The caller must stage the exact approved objects again in the new session.
    pub fn resume_selected_cpu(
        plan: &Plan,
        selection: SelectedInputs<'_>,
        authority: &dyn AuthorityProvider,
        fit: &VerifiedFit,
        io: RunIo<'_>,
        write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
    ) -> Result<Self> {
        fit.check_selected_inputs(plan, &selection)?;
        let plan = plan.with_selection(selection)?;
        let arm =
            plan.selected.as_ref().ok_or(Error::Invalid("no arm selected"))?.binding.dense_arm;
        Self::open_cpu(&plan, authority, arm, true, fit, io, write_ledger)
    }

    pub(super) fn accumulate_selected(
        &self,
        authority: &dyn AuthorityProvider,
        staged: &StagedShards,
        observe: &mut Observe<'_>,
        pending: &mut Pending,
        next: &mut State,
    ) -> Result<(Accumulated, Values)> {
        let selected = self.plan.selected.as_ref().ok_or(Error::Invalid("no arm selected"))?;
        let runtime = self.runtime()?;
        let arm = runtime.selected.as_ref().ok_or(Error::Invalid("selected runtime is absent"))?;
        let spec = selected.arm_spec()?;
        let config = runtime.model.config();
        let mut dense = Accumulated::default();
        let mut side = Values::new();
        for microbatch in 0..self.plan.run().accumulation {
            let samples = self.sample(authority, staged, next, &mut pending.record)?;
            let lanes = samples
                .iter()
                .map(|(index, ids)| selected.lane(*index, ids))
                .collect::<Result<Vec<_>>>()?;
            let batch = ArmTrainingBatch::new_bounded(config, &lanes, self.capacity)?;
            let before = pending.record.work.macs();
            let forecast = before.saturating_add(spec.forecast_macs(config, &batch)?);
            pending.forecast(forecast.max(pending.record.cost.work_macs))?;
            pending.poll(observe)?;
            pending.forecast(forecast.max(pending.record.cost.work_macs))?;
            self.live(authority, Purpose::Train)?;
            let report =
                guarded(|| arm.forward(&runtime.model, selected, &batch)).inspect_err(|_| {
                    pending.record.cost.work_macs = pending.record.cost.work_macs.max(forecast)
                })?;
            let mut work = report.work.dense;
            let backward = std::mem::take(&mut work.backward_macs);
            dense.work.add(work);
            pending.record.work = dense.work;
            pending.record.cost.work_macs = pending.record.cost.work_macs.max(dense.work.macs());
            let receipt = pending
                .record
                .selected_work
                .get_or_insert_with(|| SelectedWork::new(self.plan.run().trial.task.clone()));
            receipt.observe(&report.work, microbatch, &samples)?;
            if !finite(&report.output.loss_sum) {
                return Err(Error::Stop(StopReason::NonFiniteLoss));
            }
            self.live(authority, Purpose::Train)?;
            let projected = dense.work.macs().saturating_add(backward);
            pending.forecast(pending.record.cost.work_macs.max(projected))?;
            dense.work.backward_macs = dense.work.backward_macs.saturating_add(backward);
            pending.record.work = dense.work;
            pending.record.cost.work_macs = pending.record.cost.work_macs.max(projected);
            let gradients = report.output.loss_sum.backward();
            dense.add_gradients(&runtime.model, &gradients)?;
            selected.accumulate(&arm.values, &gradients, &batch, &mut side)?;
            pending.poll(observe)?;
        }
        Ok((dense, side))
    }

    pub(crate) fn decode_selected(
        &self,
        authority: &dyn AuthorityProvider,
        observe: &mut Observe<'_>,
        pending: &mut Pending,
        (prompt, steps, trace): Evaluation<'_, '_>,
        forecast: u128,
    ) -> Result<Decoded> {
        let selected = self.plan.selected.as_ref().ok_or(Error::Invalid("no arm selected"))?;
        let runtime = self.runtime()?;
        let arm = runtime.selected.as_ref().ok_or(Error::Invalid("selected runtime is absent"))?;
        self.live_at(authority, Purpose::Evaluate, crate::device::FitBoundary::Allocation)?;
        let model = runtime.model.valid();
        let limit = prompt.len() + steps - 1;
        let mut decoder =
            SelectedDecoder::new(arm.inference(&model, selected)?, pending.record.sequence, limit)?;
        let mut schedules = Vec::with_capacity(limit);
        let mut attempted = 0;
        let mut extra = 0u128;
        let result = guarded(|| {
            decode_with(prompt, steps, limit, trace, |position, token| {
                pending.poll(observe)?;
                pending.forecast(forecast.max(pending.record.cost.work_macs))?;
                self.live_at(authority, Purpose::Evaluate, crate::device::FitBoundary::Sample)?;
                attempted += 1;
                let output = decoder.step(token)?;
                if let Some(exact) = output.exact {
                    extra = extra.saturating_add(exact);
                } else {
                    schedules.push(output.trace.schedule);
                    extra = extra.saturating_add(output.extra);
                }
                debug_assert_eq!(attempted, position + 1);
                Ok((output.trace.logits, output.trace.schedule.executed))
            })
        });
        let actual = if schedules.is_empty() {
            extra
        } else {
            model
                .config()
                .work(&schedules, SequenceLayout::Streaming, 4)?
                .forward_macs()
                .saturating_add(extra)
        };
        pending.record.work.forward_macs = actual;
        let charged = if result.is_err() && attempted != 0 { forecast.max(actual) } else { actual };
        pending.record.cost.work_macs = pending.record.cost.work_macs.max(charged);
        pending.forecast(pending.record.cost.work_macs)?;
        result
    }

    pub(super) fn update_selected(
        &self,
        gradients: Values,
        work: &mut Work,
    ) -> Result<Option<ArmRuntime>> {
        let Some(arm) = &self.runtime()?.selected else {
            return Ok(None);
        };
        let run = self.plan.run();
        let active = gradients.len() as u128;
        let (values, optimizer) = arm.values.update(
            &arm.optimizer,
            gradients,
            work.target_tokens,
            run.optimizer,
            run.schedule.learning_rate,
        )?;
        let mut changed = 0;
        for (name, value) in &values.values {
            let old = &arm.values.values[name];
            let count = value.clone().not_equal(old.clone()).int().sum().into_scalar::<i64>();
            changed +=
                u128::try_from(count).map_err(|_| Error::Invalid("changed arm value count"))?;
        }
        work.optimizer_states += active;
        work.changed_values += changed;
        let active_steps = arm
            .active_steps
            .checked_add(u64::from(active != 0))
            .ok_or(Error::Invalid("selected optimizer time overflow"))?;
        Ok(Some(ArmRuntime { values, optimizer, active_steps, draft: None }))
    }
}
