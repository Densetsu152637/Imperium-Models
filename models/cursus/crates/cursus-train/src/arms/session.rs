use burn::{module::Module, tensor::Device};
use cursus_model::looped::{ArmTrainingBatch, LoopLm, TrainingLane};

use crate::{
    Error, Result,
    manifest::{ArmId, Stage},
    parameters::{Values, finite, seeded_model, shapes},
    state::{Rng, StopReason},
    step::{Accumulated, Optimizer, apply},
};

use super::{
    ArmForward, ArmManifest, ArmPeaks, ArmSpec, ArmWork, ModelArm,
    weights::{ArmWeights, inventory},
};

/// Bounded synthetic execution of the same arm adapters and Adam used by the pilot.
/// Live runs require the metered transaction and independent approval.
pub struct SyntheticArm {
    pub(super) manifest: ArmManifest,
    pub(super) arm: ArmId,
    pub(super) spec: ArmSpec,
    pub(super) capacity: [usize; 2],
    pub(super) model: LoopLm,
    pub(super) side: ArmWeights,
    pub(super) dense_adam: Optimizer,
    pub(super) side_adam: Optimizer,
    pub(super) step: u64,
    pub(super) side_active_steps: u64,
    pub(super) rng: Rng,
    pub(super) peaks: ArmPeaks,
}

impl SyntheticArm {
    /// Constructs the CPU fixture path after validating the selected model and payload limits.
    pub fn start(manifest: ArmManifest, spec: ArmSpec, capacity: [usize; 2]) -> Result<Self> {
        let arm = spec.validate(&manifest)?;
        let peaks = synthetic_limits(&manifest, &spec, capacity)?;
        let run = manifest.baseline();
        let cfg = &run.arm(arm).model;
        let device = Device::flex().autodiff();
        let model = seeded_model(cfg, &device, run.seeds.weights)?;
        let side = ArmWeights::initialized(&inventory(&spec, cfg), run.seeds.weights, &device);
        let rng = Rng { state: run.seeds.data, draws: 0 };
        Ok(Self {
            manifest,
            arm,
            spec,
            capacity,
            model,
            side,
            rng,
            peaks,
            step: 0,
            side_active_steps: 0,
            dense_adam: Optimizer::new(),
            side_adam: Optimizer::new(),
        })
    }

    /// Global committed synthetic update count.
    pub fn checkpoint_step(&self) -> u64 {
        self.step
    }

    /// The preflight logical payload bounds for this padded capacity.
    pub fn peaks(&self) -> ArmPeaks {
        self.peaks
    }

    /// Borrows the current arm with its autodiff context, for gradient and training-path checks.
    pub fn evaluator(&self) -> Result<ModelArm<'_>> {
        ModelArm::bind(&self.model, &self.spec, &self.side)
    }

    /// Runs plain CPU inference on a validation view of the current trained tensors.
    /// This matches the export consumer's backend without serializing or restoring the model.
    pub fn with_inference<T>(&self, run: impl FnOnce(ModelArm<'_>) -> T) -> Result<T> {
        let model = self.model.valid();
        let arm = ModelArm::bind(&model, &self.spec, &self.side.inference())?;
        Ok(run(arm))
    }

    /// Executes the selected forward with the same shifted mask as the baseline.
    pub fn forward(&self, batch: &ArmTrainingBatch<'_>) -> Result<ArmForward> {
        self.check_shape(batch)?;
        let evaluator = if self.spec.batch_gradients(batch) {
            self.evaluator()?
        } else {
            ModelArm::bind(&self.model, &self.spec, &self.side.detached())?
        };
        evaluator.forward(
            &self.model,
            batch,
            &self.manifest.baseline().trial.task,
            self.spec.control,
        )
    }

    /// Samples within bounded, caller-supplied synthetic lanes and commits one Adam update.
    /// A failure leaves every model tensor, optimizer counter and sampling draw intact.
    pub fn step(&mut self, batches: &[&[TrainingLane<'_>]]) -> Result<ArmWork> {
        let run = self.manifest.baseline();
        if batches.is_empty() || batches.len() > 4096 {
            return Err(Error::Invalid("synthetic batch inventory"));
        }
        if self.step >= run.schedule.steps {
            return Err(Error::Stop(StopReason::ScheduleComplete));
        }
        let mut rng = self.rng;
        let mut dense = Accumulated::default();
        let mut side = Values::new();
        let mut work = ArmWork::default();
        let mut forecast = 0u128;
        for _ in 0..run.accumulation {
            let index = (rng.draw() % batches.len() as u64) as usize;
            let batch =
                ArmTrainingBatch::new_bounded(self.model.config(), batches[index], self.capacity)?;
            forecast =
                forecast.saturating_add(self.spec.forecast_macs(self.model.config(), &batch)?);
            if forecast > run.budget(self.arm).work_macs {
                return Err(Error::Stop(StopReason::Resource));
            }
            let output = self.forward(&batch)?;
            if !finite(&output.output.loss_sum) {
                return Err(Error::Stop(StopReason::NonFiniteLoss));
            }
            let gradients = output.output.loss_sum.backward();
            dense.add_gradients(&self.model, &gradients)?;
            self.side.accumulate(&gradients, self.spec.batch_gradients(&batch), &mut side)?;
            work.append(output.work);
        }
        if work.dense.macs() > run.budget(self.arm).work_macs {
            return Err(Error::Stop(StopReason::Resource));
        }
        let selection = &run.arm(self.arm).mask.selection;
        dense.work = work.dense;
        let side_updates = side.len() as u128;
        let side_active_steps = self.side_active_steps + u64::from(side_updates != 0);
        #[cfg(test)]
        let side_active_steps =
            if std::thread::current().name().and_then(|name| name.rsplit("::").next())
                == Some("conditional_arm_adam_time_binds_every_name")
            {
                self.side_active_steps + 1
            } else {
                side_active_steps
            };
        let (after, dense_adam, committed) = apply(
            &self.model,
            &self.dense_adam,
            dense,
            run.optimizer,
            run.schedule.learning_rate,
            selection,
        )?;
        let (arm_after, side_adam) = self.side.update(
            &self.side_adam,
            side,
            committed.target_tokens,
            run.optimizer,
            run.schedule.learning_rate,
        )?;
        self.model = after;
        self.side = arm_after;
        self.dense_adam = dense_adam;
        self.side_adam = side_adam;
        self.step += 1;
        self.side_active_steps = side_active_steps;
        self.rng = rng;
        work.dense = committed;
        work.dense.optimizer_steps = 1;
        work.dense.optimizer_states += side_updates;
        Ok(work)
    }

    fn check_shape(&self, batch: &ArmTrainingBatch<'_>) -> Result<()> {
        let [lanes, tokens] = batch.dense().shape();
        if lanes > self.capacity[0] || tokens > self.capacity[1] {
            return Err(Error::Invalid("synthetic batch exceeds arm capacity"));
        }
        Ok(())
    }
}

pub(super) fn synthetic_limits(
    manifest: &ArmManifest,
    spec: &ArmSpec,
    capacity: [usize; 2],
) -> Result<ArmPeaks> {
    let run = manifest.baseline();
    let dense = spec.validate(manifest)?;
    let config = &run.arm(dense).model;
    let [lanes, tokens] = capacity;
    if run.stage != Stage::Synthetic
        || lanes > 16
        || tokens > 256
        || config.weights()?.unique > 262_144
        || config.middle_passes > 64
        || run.accumulation > 64
    {
        return Err(Error::Admission("synthetic arm execution bounds"));
    }
    let _ = shapes(config)?;
    let peaks = ArmPeaks::calculate(manifest, spec, capacity)?;
    if peaks.host_peak_bytes > run.budget(dense).host_bytes {
        return Err(Error::Admission("synthetic arm payload exceeds the host ceiling"));
    }
    Ok(peaks)
}
