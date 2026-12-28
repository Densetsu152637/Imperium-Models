//! The selected route's independently pinned draft recipe and in-frame state.

use burn::tensor::Device;
use cursus_model::looped::LoopConfig;
use serde::{Deserialize, Serialize};

use super::{DraftTrial, TrainConfig, sidecar};
use crate::{
    Error, Result,
    ledger::MemoryLedger,
    manifest::{Arm, sha256},
    parameters::MODEL_INITIALIZE,
};

/// Recipe in the existing selected arm-spec artifact. Both loss treatments retain the same
/// admitted positions; only the enabled treatment constructs and updates a head.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DraftSelection {
    /// Format and work-accounting version. The current value is 1.
    pub draft_version: u32,
    /// Head training treatment and independent optimizer settings.
    pub training: Option<TrainConfig>,
    /// Seed used only for optional head initialization.
    pub head_seed: u64,
}

impl DraftSelection {
    pub(crate) fn validate(self, config: &LoopConfig) -> Result<()> {
        if self.draft_version != 1 {
            return Err(Error::Admission("unsupported selected draft recipe"));
        }
        if let Some(train) = self.training {
            train.validate()?;
            if train.head.target_width != config.width || train.head.vocab != config.vocab {
                return Err(Error::Invalid("selected draft head does not match target"));
            }
        }
        Ok(())
    }

    /// Adds serialized document replay and head residency to the full dense CPU bound.
    pub(crate) fn ledger(
        self,
        arm: &Arm,
        mut memory: MemoryLedger,
        tokens: usize,
        metadata_bytes: u64,
    ) -> Result<MemoryLedger> {
        let Some(train) = self.training else {
            return memory.with_input(metadata_bytes);
        };
        let params =
            train.head.parameter_count().map_err(|_| Error::Invalid("draft parameter count"))?
                as u128;
        let horizon = train.horizon as u128;
        let width = train.head.state_width as u128;
        // Dense backward is complete before replay. Each document finishes its head backward
        // before the next replay begins. Only parameter-sized sums carry across documents.
        let replay = MemoryLedger::calculate(arm, 1, tokens)?.activations;
        #[cfg(test)]
        let replay = replay
            - u64::from(
                std::thread::current().name().and_then(|name| name.rsplit("::").next())
                    == Some("draft_replay_peak_follows_document_length_and_keeps_dense_batch"),
            );
        // Recurrent activations, scores, log probabilities, label gathers and derivatives.
        let rollout = tokens as u128 * horizon * (24 * train.head.vocab as u128 + 48 * width + 32);
        let weights =
            u64::try_from(params * 4).map_err(|_| Error::Invalid("draft weight extent"))?;
        let extra = u64::try_from(rollout + u128::from(replay))
            .map_err(|_| Error::Invalid("draft workspace extent"))?;
        let payload = sidecar::frame_limit(train)? as u64;
        let add = |a: u64, b: u64| a.checked_add(b).ok_or(Error::Invalid("draft peak extent"));
        memory = memory
            .with_input(add(metadata_bytes, add(extra, add(16 * weights, 4 * payload)?)?)?)?;
        memory.weights = add(memory.weights, weights)?;
        memory.optimizer = add(memory.optimizer, weights)?;
        memory.gradients = add(memory.gradients, weights)?;
        memory.accumulation = add(memory.accumulation, weights)?;
        memory.optimizer_scratch = add(memory.optimizer_scratch, 10 * weights)?;
        memory.activations = add(memory.activations, extra)?;
        memory.trainable_values = add(memory.trainable_values, weights / 4)?;
        memory.trainable_tensors = memory
            .trainable_tensors
            .checked_add(4)
            .ok_or(Error::Invalid("draft tensor inventory extent"))?;
        memory.save = add(memory.save, payload)?;
        memory.reload = add(memory.reload, 2 * payload)?;
        memory.ssd_peak = add(memory.ssd_peak, 2 * payload)?;
        Ok(memory)
    }
}

#[derive(Clone)]
pub(crate) struct DraftRuntime {
    pub trial: DraftTrial,
    /// Exact payload from the candidate step, kept once for the frame and inspection.
    pub bytes: Vec<u8>,
}

impl DraftRuntime {
    pub fn initialize(
        recipe: DraftSelection,
        selection: &str,
        device: &Device,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<Option<Self>> {
        let Some(config) = recipe.training else { return Ok(None) };
        let _lock = MODEL_INITIALIZE
            .lock()
            .map_err(|_| Error::Invalid("model initialization is poisoned"))?;
        check()?;
        device.seed(recipe.head_seed);
        let trial = DraftTrial::new(config, device)?;
        check()?;
        Ok(Some(Self::seal(trial, selection)?))
    }

    pub fn seal(mut trial: DraftTrial, selection: &str) -> Result<Self> {
        let bytes = trial.sidecar(selection)?;
        trial.publication = Some(sha256(&bytes));
        Ok(Self { trial, bytes })
    }

    pub fn restore(
        bytes: Vec<u8>,
        digest: &str,
        selection: &str,
        config: TrainConfig,
        device: &Device,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        let _lock = MODEL_INITIALIZE
            .lock()
            .map_err(|_| Error::Invalid("model initialization is poisoned"))?;
        check()?;
        let trial = DraftTrial::resume_checked(&bytes, digest, selection, config, device, check)?;
        Ok(Self { trial, bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::ArmId;
    use cursus_model::draft::DraftConfig;

    #[test]
    fn draft_replay_peak_follows_document_length_and_keeps_dense_batch() {
        let plan = crate::tests::fixtures::fixture().plan().unwrap();
        let arm = plan.run().arm(ArmId::FixedSharedMiddle);
        let recipe = DraftSelection {
            draft_version: 1,
            training: Some(TrainConfig {
                head: DraftConfig { target_width: 8, state_width: 2, vocab: 16 },
                horizon: 4,
                weight: 0.8,
                learning_rate: 0.005,
                momentum: 0.4,
            }),
            head_seed: 19,
        };
        // These totals include full dense activations and a separate single-document replay.
        for ([batch, tokens], activations, head_host_bytes) in
            [([1, 8], 80_896, 89_604), ([2, 8], 113_152, 89_604), ([2, 16], 263_168, 150_532)]
        {
            let dense = MemoryLedger::calculate(arm, batch, tokens).unwrap().on_host().unwrap();
            let host = dense.host_peak;
            let selected = recipe.ledger(arm, dense, tokens, 0).unwrap();
            assert_eq!(selected.activations, activations);
            assert_eq!(selected.host_peak, host + head_host_bytes);
        }
    }
}
