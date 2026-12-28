use burn::tensor::{Device, Gradients};
use cursus_model::looped::{ArmTrainingBatch, LoopConfig, LoopLm};

use super::{
    ArmForward, ArmPeaks, ModelArm,
    selected::SelectedRun,
    weights::{ArmWeights, Inventory, inventory},
};
use crate::{
    Error, Result, admission::Plan, ledger::MemoryLedger, parameters::Values, step::Optimizer,
};

/// The extension state installed only alongside the committed dense state.
pub(crate) struct ArmRuntime {
    pub values: ArmWeights,
    pub optimizer: Optimizer,
    pub active_steps: u64,
}

impl ArmRuntime {
    pub fn initialize(selected: &SelectedRun, config: &LoopConfig, device: &Device) -> Self {
        Self {
            values: ArmWeights::initialized(
                &selected.inventory(config),
                selected.manifest.baseline().seeds.weights,
                device,
            ),
            optimizer: Optimizer::new(),
            active_steps: 0,
        }
    }

    pub fn restore(values: Values, optimizer: Optimizer, active_steps: u64) -> Self {
        Self {
            values: ArmWeights {
                values: values
                    .into_iter()
                    .map(|(name, tensor)| (name, tensor.require_grad()))
                    .collect(),
            },
            optimizer,
            active_steps,
        }
    }

    pub fn evaluator<'a>(&self, model: &'a LoopLm, selected: &SelectedRun) -> Result<ModelArm<'a>> {
        ModelArm::bind(model, &selected.spec, &self.values)
    }

    pub fn inference<'a>(&self, model: &'a LoopLm, selected: &SelectedRun) -> Result<ModelArm<'a>> {
        // Match the autodiff context of the dense validation snapshot.
        let weights = ArmWeights {
            values: self
                .values
                .values
                .iter()
                .map(|(name, tensor)| (name.clone(), tensor.clone().without_autodiff()))
                .collect(),
        };
        ModelArm::bind(model, &selected.spec, &weights)
    }

    pub fn forward(
        &self,
        model: &LoopLm,
        selected: &SelectedRun,
        batch: &ArmTrainingBatch<'_>,
    ) -> Result<ArmForward> {
        let active = selected.spec.batch_gradients(batch);
        let arm = if active {
            self.evaluator(model, selected)?
        } else {
            ModelArm::bind(model, &selected.spec, &self.values.detached())?
        };
        arm.forward(model, batch, &selected.manifest.baseline().trial.task, selected.spec.control)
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
            &selected.spec,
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
        values.accumulate(gradients, self.spec.batch_gradients(batch), into)
    }

    pub fn inventory(&self, config: &LoopConfig) -> Inventory {
        inventory(&self.spec, config)
    }

    pub fn valid_activity(&self, step: u64, active_steps: u64) -> bool {
        super::checkpoint::valid_activity(&self.spec, step, active_steps)
    }

    pub fn cpu_ledger(
        &self,
        plan: &Plan,
        mut memory: MemoryLedger,
        capacity: [usize; 2],
    ) -> Result<MemoryLedger> {
        let arm = plan.run().arm(self.binding.dense_arm);
        let base = MemoryLedger::calculate(arm, capacity[0], capacity[1])?.on_host()?;
        let peaks = ArmPeaks::calculate(&self.manifest, &self.spec, capacity)?;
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
        let count = if self.spec.side_gradients(true) { inventory.len() } else { 0 };
        let active = if count == 0 { 0 } else { extra_weights };
        // The shared binary frame uses three f32 payloads per active value. Export can also
        // encode unsigned float bits in JSON with up to 11 bytes per value and a small directory.
        let payload = add(4 * extra_weights, 1_024 * inventory.len() as u64)?;
        let retained_receipts =
            if matches!(self.spec.options, super::ArmOptions::AdaptiveHalting { .. }) {
                let units = plan.step_receipt_units(capacity)? as u64;
                let row = units
                    .checked_mul(128)
                    .ok_or(Error::Invalid("selected receipt size overflow"))?;
                let steps = plan.run().schedule.steps.min(crate::accounting::JOURNAL_LIMIT / row);
                row * steps
            } else {
                0
            };
        let host =
            add(add(extra_workspace, self.metadata_bytes)?, add(3 * payload, retained_receipts)?)?;
        let decoder = self.spec.decoder_payload();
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
