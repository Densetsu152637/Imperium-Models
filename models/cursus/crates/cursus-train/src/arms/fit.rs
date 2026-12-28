use std::collections::{BTreeMap, BTreeSet};

use burn::tensor::{Device, Int, Tensor, TensorData, activation::log_softmax};
use cursus_model::{
    halting::{
        AdaptivePolicy, AffineScore, DecisionRule, DepthBounds, FrozenScorer, HaltingPair,
        collect_pairs,
    },
    looped::{ArmTrainingBatch, LoopLm},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{ArmManifest, Mechanism};
use crate::{
    Error, Result,
    manifest::{Partition, Stage, sha256},
    parameters::finite,
    step::update,
};

/// A frozen synthetic policy, tied to the exact train and development evidence and sidecar.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenPolicy {
    pub policy: AdaptivePolicy,
    pub horizon: usize,
    pub input_sha256: String,
    pub fit_scope_sha256: String,
    pub training_sha256: String,
    pub development_sha256: String,
    pub sha256: String,
}

impl FrozenPolicy {
    pub(super) fn digest(&self) -> Result<String> {
        Ok(sha256(&serde_json::to_vec(&(
            1u32,
            &self.policy,
            self.horizon,
            &self.input_sha256,
            &self.fit_scope_sha256,
            &self.training_sha256,
            &self.development_sha256,
        ))?))
    }
}

/// A validated batch and its trainer-visible partition.
pub struct FitPartition<'a> {
    pub partition: Partition,
    pub batch: &'a ArmTrainingBatch<'a>,
}

/// Fixed scope for the paired objective and selection replay.
pub struct FitSettings {
    pub bounds: DepthBounds,
    pub rule: DecisionRule,
    pub horizon: usize,
    pub updates: usize,
}

/// Fits detached gains on the synthetic training partition and freezes a checked development replay.
/// The selected language-model update never differentiates through this policy.
pub fn fit_synthetic_policy(
    model: &LoopLm,
    manifest: &ArmManifest,
    training: FitPartition<'_>,
    development: FitPartition<'_>,
    settings: FitSettings,
) -> Result<FrozenPolicy> {
    let dense = manifest.baseline_arm(Mechanism::AdaptiveHalting, None)?;
    let run = manifest.baseline();
    if run.stage != Stage::Synthetic
        || model.config() != &run.arm(dense).model
        || training.partition != Partition::Train
        || development.partition != Partition::Development
        || training.batch.shape_positions() > 4096
        || development.batch.shape_positions() > 4096
        || settings.horizon == 0
        || settings.updates == 0
        || settings.updates > 1024
        || settings.rule.incremental_price(settings.bounds).is_err()
    {
        return Err(Error::Admission("synthetic halting fit partition or bounds"));
    }
    let train_examples = super::manifest::examples_digest(training.batch)?;
    let dev_examples = super::manifest::examples_digest(development.batch)?;
    let training_sources = source_identities(training.batch, settings.horizon)?;
    let development_sources = source_identities(development.batch, settings.horizon)?;
    if !training_sources.is_disjoint(&development_sources) {
        return Err(Error::Admission("development and training example inventory coincide"));
    }
    let train = collect(model, training.batch, &settings)?;
    let dev = collect(model, development.batch, &settings)?;
    let device = Device::flex().autodiff();
    let width = model.config().width + 1;
    let train_tensors = PairTensors::new(&train, width, &device);
    let mut weights = Tensor::zeros([width * 4], &device).require_grad();
    let mut moments = None;
    for _ in 0..settings.updates {
        let loss = train_tensors.loss(weights.clone());
        let gradients = loss.backward();
        let gradient =
            weights.grad(&gradients).ok_or(Error::Invalid("missing halting objective gradient"))?;
        let (next, state) = update(
            weights.detach(),
            gradient,
            moments.as_ref(),
            run.optimizer,
            run.schedule.learning_rate,
        )?;
        weights = next.detach().require_grad();
        moments = Some(state);
    }
    let dev_loss = PairTensors::new(&dev, width, &device).loss(weights.clone());
    if !finite(&dev_loss) {
        return Err(Error::Invalid("nonfinite halting development objective"));
    }
    let coeffs = weights
        .into_data()
        .try_into_vec::<f32>()
        .map_err(|_| Error::Invalid("halting coefficient payload"))?;
    let projection = |head: usize| AffineScore {
        weights: coeffs
            .as_chunks::<4>()
            .0
            .iter()
            .take(width - 1)
            .map(|row| f64::from(row[head]))
            .collect(),
        bias: f64::from(coeffs[(width - 1) * 4 + head]),
    };
    let scorer = FrozenScorer {
        signed: projection(0),
        repair: projection(1),
        damage: projection(2),
        later: projection(3),
    };
    let policy = AdaptivePolicy { bounds: settings.bounds, rule: settings.rule, scorer };
    let mut result = FrozenPolicy {
        policy,
        horizon: settings.horizon,
        input_sha256: run.input_sha256.clone(),
        fit_scope_sha256: manifest.fit_scope_sha256()?,
        training_sha256: sha256(&serde_json::to_vec(&(train_examples, &train))?),
        development_sha256: sha256(&serde_json::to_vec(&(dev_examples, &dev))?),
        sha256: String::new(),
    };
    result.sha256 = result.digest()?;
    result.validate(model.config(), manifest)?;
    Ok(result)
}

fn source_identities(batch: &ArmTrainingBatch<'_>, horizon: usize) -> Result<BTreeSet<String>> {
    let required = horizon.checked_add(1).ok_or(Error::Invalid("halting suffix horizon"))?;
    let mut lanes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut identities = BTreeSet::new();
    for segment in batch.segments() {
        identities.insert(sha256(&serde_json::to_vec(segment.tokens)?));
        let mut prefix = Sha256::new();
        let mut observed_run = 0;
        for (position, &id) in segment.tokens.iter().enumerate() {
            prefix.update((id as u64).to_le_bytes());
            if position != 0 {
                observed_run =
                    if segment.target(position - 1).is_some() { observed_run + 1 } else { 0 };
            }
            // A training feature at query q and its horizon use the causal
            // prefix through the target at q + horizon + 1. Extra masked
            // suffix IDs cannot give this same example a new identity.
            if observed_run >= required {
                identities.insert(hex::encode(prefix.clone().finalize()));
            }
        }
        lanes.entry(segment.lane).or_default().extend_from_slice(segment.tokens);
    }
    for tokens in lanes.into_values() {
        identities.insert(sha256(&serde_json::to_vec(&tokens)?));
    }
    Ok(identities)
}

fn collect(
    model: &LoopLm,
    batch: &ArmTrainingBatch<'_>,
    settings: &FitSettings,
) -> Result<Vec<HaltingPair>> {
    let pairs = collect_pairs(model, batch, settings.bounds, settings.horizon)
        .map_err(|_| Error::Invalid("halting labelled pair replay"))?;
    if pairs.is_empty() {
        return Err(Error::Invalid("no eligible halting pairs"));
    }
    Ok(pairs)
}

struct PairTensors {
    input: Tensor<2>,
    event: Tensor<2, Int>,
    signed: Tensor<2>,
    later: Tensor<2>,
}

impl PairTensors {
    fn new(pairs: &[HaltingPair], width: usize, device: &Device) -> Self {
        let count = pairs.len();
        let input: Vec<_> =
            pairs.iter().flat_map(|pair| pair.features.iter().copied().chain([1.0])).collect();
        let event: Vec<_> = pairs.iter().map(|pair| pair.event).collect();
        let signed: Vec<_> = pairs.iter().map(|pair| pair.signed).collect();
        let later: Vec<_> = pairs.iter().map(|pair| pair.later).collect();
        Self {
            input: Tensor::from_data(TensorData::new(input, [count, width]), device),
            event: Tensor::from_data(TensorData::new(event, [count, 1]), device),
            signed: Tensor::from_data(TensorData::new(signed, [count, 1]), device),
            later: Tensor::from_data(TensorData::new(later, [count, 1]), device),
        }
    }

    fn loss(&self, weights: Tensor<1>) -> Tensor<1> {
        let [count, width] = self.input.dims();
        let scores = self.input.clone().matmul(weights.reshape([width, 4]));
        let signed = (scores.clone().narrow(1, 0, 1).tanh() - self.signed.clone()).square().mean();
        let later = (scores.clone().narrow(1, 3, 1).tanh() - self.later.clone()).square().mean();
        let logits = Tensor::cat(
            vec![Tensor::zeros([count, 1], &scores.device()), scores.narrow(1, 1, 2)],
            1,
        );
        let event = -log_softmax(logits, 1).gather(1, self.event.clone()).mean();
        signed + later + event
    }
}
