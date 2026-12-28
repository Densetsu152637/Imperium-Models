use burn::tensor::{Device, Gradients};
use cursus_model::looped::{ArmTrainingBatch, LoopConfig, LoopLm};

use super::{
    ArmForward, ArmPeaks, ModelArm,
    selected::SelectedRun,
    weights::{ArmWeights, Inventory, inventory},
};
use crate::{
    Error, Result, admission::Plan, ledger::MemoryLedger, optional::draft::DraftRuntime,
    parameters::Values, step::Optimizer,
};

/// The extension state installed only alongside the committed dense state.
pub(crate) struct ArmRuntime {
    pub values: ArmWeights,
    pub optimizer: Optimizer,
    pub active_steps: u64,
    pub draft: Option<DraftRuntime>,
}

impl ArmRuntime {
    pub fn initialize(
        selected: &SelectedRun,
        config: &LoopConfig,
        device: &Device,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        let draft = if let Some(recipe) = selected.draft {
            DraftRuntime::initialize(recipe, &selected.digest, device, &mut check)?
        } else {
            None
        };
        Ok(Self {
            values: ArmWeights::initialized(
                &selected.inventory(config),
                selected.manifest.baseline().seeds.weights,
                device,
            ),
            optimizer: Optimizer::new(),
            active_steps: 0,
            draft,
        })
    }

    pub fn restore(
        values: Values,
        optimizer: Optimizer,
        active_steps: u64,
        draft: Option<DraftRuntime>,
    ) -> Self {
        Self {
            values: ArmWeights {
                values: values
                    .into_iter()
                    .map(|(name, tensor)| (name, tensor.require_grad()))
                    .collect(),
            },
            optimizer,
            active_steps,
            draft,
        }
    }

    pub fn evaluator<'a>(&self, model: &'a LoopLm, selected: &SelectedRun) -> Result<ModelArm<'a>> {
        ModelArm::bind(model, selected.arm_spec()?, &self.values)
    }

    pub fn inference<'a>(&self, model: &'a LoopLm, selected: &SelectedRun) -> Result<ModelArm<'a>> {
        ModelArm::bind(model, selected.arm_spec()?, &self.values.inference())
    }

    pub fn forward(
        &self,
        model: &LoopLm,
        selected: &SelectedRun,
        batch: &ArmTrainingBatch<'_>,
    ) -> Result<ArmForward> {
        let spec = selected.arm_spec()?;
        let active = spec.batch_gradients(batch);
        let arm = if active {
            self.evaluator(model, selected)?
        } else {
            ModelArm::bind(model, selected.arm_spec()?, &self.values.detached())?
        };
        arm.forward(model, batch, &selected.manifest.baseline().trial.task, spec.control)
    }

    pub fn export(
        &self,
        output: &mut impl std::io::Write,
        model: &LoopLm,
        selected: &SelectedRun,
        step: u64,
        bound: u64,
    ) -> Result<()> {
        super::export::write_export(
            output,
            model,
            &self.values,
            &selected.manifest,
            selected.arm_spec()?,
            step,
            bound,
        )
    }
}

impl SelectedRun {
    pub fn accumulate(
        &self,
        values: &ArmWeights,
        gradients: &Gradients,
        batch: &ArmTrainingBatch<'_>,
        into: &mut Values,
    ) -> Result<()> {
        values.accumulate(gradients, self.arm_spec()?.batch_gradients(batch), into)
    }

    pub fn inventory(&self, config: &LoopConfig) -> Inventory {
        self.arm_spec().map_or_else(|_| Inventory::new(), |spec| inventory(spec, config))
    }

    pub fn valid_activity(&self, step: u64, active_steps: u64) -> bool {
        if let Some(draft) = self.draft {
            active_steps <= step && (draft.training.is_some() || active_steps == 0)
        } else {
            self.arm_spec()
                .is_ok_and(|spec| super::checkpoint::valid_activity(spec, step, active_steps))
        }
    }

    pub fn cpu_ledger(
        &self,
        plan: &Plan,
        mut memory: MemoryLedger,
        capacity: [usize; 2],
    ) -> Result<MemoryLedger> {
        let arm = plan.run().arm(self.binding.dense_arm);
        if let Some(draft) = self.draft {
            return draft.ledger(arm, memory, capacity[1], self.metadata_bytes);
        }
        let spec = self.arm_spec()?;
        let base = MemoryLedger::calculate(arm, capacity[0], capacity[1])?.on_host()?;
        let peaks = ArmPeaks::calculate(&self.manifest, spec, capacity)?;
        let extra_workspace = peaks
            .host_peak_bytes
            .checked_sub(base.host_peak)
            .ok_or(Error::Invalid("selected peak is smaller than the dense peak"))?;
        let extra_weights = peaks.weight_bytes.checked_sub(base.weights).ok_or(Error::Invalid(
            "selected weight inventory is smaller than the dense inventory",
        ))?;
        let inventory = self.inventory(&arm.model);
        let add = |left: u64, right: u64| {
            left.checked_add(right).ok_or(Error::Invalid("selected ledger extent overflow"))
        };
        let count = if spec.side_gradients(true) { inventory.len() } else { 0 };
        let active = if count == 0 { 0 } else { extra_weights };
        // The shared binary frame uses three f32 payloads per active value. Export can also
        // encode unsigned float bits in JSON with up to 11 bytes per value and a small directory.
        let payload = add(4 * extra_weights, 1_024 * inventory.len() as u64)?;
        let retained_receipts = if matches!(spec.options, super::ArmOptions::AdaptiveHalting { .. })
        {
            let units = plan.step_receipt_units(capacity)? as u64;
            let row =
                units.checked_mul(128).ok_or(Error::Invalid("selected receipt size overflow"))?;
            let steps = plan.run().schedule.steps.min(crate::accounting::JOURNAL_LIMIT / row);
            row * steps
        } else {
            0
        };
        let host =
            add(add(extra_workspace, self.metadata_bytes)?, add(3 * payload, retained_receipts)?)?;
        let decoder = spec.decoder_payload();
        memory = memory.with_input(add(host, decoder)?)?;
        memory.weights = peaks.weight_bytes;
        memory.optimizer = add(base.optimizer, 2 * active)?;
        memory.gradients = add(base.gradients, active)?;
        memory.accumulation = add(base.accumulation, active)?;
        memory.optimizer_scratch = add(base.optimizer_scratch, 10 * active)?;
        memory.trainable_values = add(base.trainable_values, active / 4)?;
        memory.trainable_tensors = base
            .trainable_tensors
            .checked_add(count)
            .ok_or(Error::Invalid("selected trainable inventory overflow"))?;
        memory.frozen_values = add(base.frozen_values, (extra_weights - active) / 4)?;
        memory.activations = peaks.workspace_bytes;
        memory.evaluation = add(peaks.evaluation_bytes, decoder)?;
        memory.save = add(memory.save, payload)?;
        memory.reload = add(memory.reload, 2 * payload)?;
        memory.ssd_peak = add(memory.ssd_peak, 2 * payload)?;
        Ok(memory)
    }
}
