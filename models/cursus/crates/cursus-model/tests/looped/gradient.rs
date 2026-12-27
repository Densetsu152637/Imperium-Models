use std::collections::BTreeMap;

use burn::module::Module;
use burn::optim::{GradientsParams, SgdConfig};
use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::{LoopError, LoopLm, LoopWeights, MiddleWeights, SequenceOutput};
use cursus_model::{TokConfig, TokenLm};

use super::fixture::{
    FORWARD, GRADIENT, IDS, assigned, close, config, initialized, inventory, tensor_close,
    token_baseline_inventory, token_tensor,
};
use super::oracle::{Oracle, assert_unroll};

const LR: f32 = 0.025;

#[test]
fn one_pass_matches_existing_token_model() {
    let device = Device::flex();
    let cfg = config(1, None, MiddleWeights::Shared);
    let ordinary = TokConfig {
        vocab_size: cfg.vocab,
        d_model: cfg.width,
        n_layers: 3,
        n_heads: cfg.heads,
        n_kv_heads: cfg.kv_heads,
        head_dim: cfg.head_dim,
        ff_dim: cfg.ff,
        full_every: 1,
        rope_base_full: cfg.rope_base,
        rope_scale_full: cfg.rope_scale,
        norm_eps: cfg.norm_eps,
        ..TokConfig::default()
    };
    let ordinary = initialized(TokenLm::new(&ordinary, &device), &device, false);
    let shared = initialized(LoopLm::new(cfg, &device).unwrap(), &device, false);
    let canonical = inventory(&shared, None);
    let baseline = token_baseline_inventory(&ordinary);
    assert_eq!(canonical.len(), 20);
    assert_eq!(baseline.keys().collect::<Vec<_>>(), canonical.keys().collect::<Vec<_>>());
    for (name, weights) in canonical {
        close(&baseline[&name], &weights, (0.0, 0.0), &name);
    }
    let out = shared.forward(&IDS).unwrap();
    tensor_close(&out.hidden, &ordinary.hidden(token_tensor(&IDS, &device), None));
    tensor_close(&out.logits, &ordinary.forward(token_tensor(&IDS, &device), None));
}

fn loss(logits: Tensor<3>) -> Tensor<1> {
    let shape = logits.dims();
    let count = shape.into_iter().product::<usize>();
    let factors: Vec<_> = (0..count).map(|i| ((i * 17 % 31) as f32 - 12.0) / 17.0).collect();
    let weight = Tensor::from_data(TensorData::new(factors, shape), &logits.device());
    (logits * weight).sum()
}

fn summed_gradients(
    tied: &BTreeMap<String, Vec<f32>>,
    oracle: &BTreeMap<String, Vec<f32>>,
) -> BTreeMap<String, Vec<f32>> {
    let mut witnessed = false;
    let mut sums = BTreeMap::new();
    for (name, actual) in tied {
        let expected = if let Some(suffix) = name.strip_prefix("middle.0.") {
            let passes = [0, 1, 2].map(|pass| &oracle[&format!("middle.{pass}.{suffix}")]);
            (0..actual.len())
                .map(|index| {
                    let parts = [passes[0][index], passes[1][index], passes[2][index]];
                    let sum = parts.into_iter().sum::<f32>();
                    let tolerance = GRADIENT.0 + GRADIENT.1 * sum.abs();
                    witnessed |= parts
                        .iter()
                        .all(|term| term.abs() > tolerance && (sum - term).abs() > tolerance);
                    sum
                })
                .collect()
        } else {
            oracle[name].clone()
        };
        close(actual, &expected, GRADIENT, name);
        sums.insert(name.clone(), expected);
    }
    assert!(witnessed, "no element receives three distinguishable pass gradients");
    sums
}

#[test]
fn repeated_middle_gradients_sum_and_one_sgd_update_round_trips() {
    let device = Device::flex().autodiff();
    let cfg = config(3, None, MiddleWeights::Shared);
    let shared = initialized(LoopLm::new(cfg.clone(), &device).unwrap(), &device, false);
    let oracle = initialized(Oracle::new(&cfg, &device), &device, true);
    let weights = inventory(&shared, None);
    assert_eq!(shared.num_params(), 1_632);
    assert_eq!(weights.len(), 20);
    let middle: Vec<_> = weights.keys().filter(|name| name.starts_with("middle.")).collect();
    assert_eq!(middle.len(), 6);
    assert!(middle.iter().all(|name| name.starts_with("middle.0.")));
    assert_eq!(middle.iter().map(|name| weights[*name].len()).sum::<usize>(), 496);

    let shared_out = shared.forward(&IDS).unwrap();
    let reference = oracle.full(&IDS, &cfg, &device);
    assert_unroll(&shared_out, &reference);
    let shared_grads = loss(shared_out.logits).backward();
    let oracle_grads = loss(reference.logits).backward();
    let tied = inventory(&shared, Some(&shared_grads));
    let independent = inventory(&oracle, Some(&oracle_grads));
    let sums = summed_gradients(&tied, &independent);
    let expected: BTreeMap<_, Vec<f32>> = weights
        .iter()
        .map(|(name, values)| {
            let gradients = &sums[name];
            let updated = values.iter().zip(gradients).map(|(&w, &grad)| w - LR * grad).collect();
            (name.clone(), updated)
        })
        .collect();

    let grads = GradientsParams::from_grads(shared_grads, &shared);
    let updated = SgdConfig::new().init().step(f64::from(LR), shared, grads);
    for (name, values) in inventory(&updated, None) {
        close(&values, &expected[&name], GRADIENT, &name);
    }

    let cpu = Device::flex();
    let oracle = assigned(Oracle::new(&cfg, &cpu), &cpu, &expected);
    let updated = updated.valid();
    let updated_out = updated.forward(&IDS).unwrap();
    assert_unroll(&updated_out, &oracle.full(&IDS, &cfg, &cpu));
    assert_checkpoint(&updated, &updated_out, &cpu);
}

fn assert_checkpoint(updated: &LoopLm, expected: &SequenceOutput, device: &Device) {
    let cfg = updated.config().clone();
    let saved = updated.save_weights().unwrap();
    let header_len = u64::from_le_bytes(saved.tensors[..8].try_into().unwrap()) as usize;
    let header = &saved.tensors[8..8 + header_len];
    let header: serde_json::Value = serde_json::from_slice(header).unwrap();
    let names = header.as_object().unwrap();
    assert_eq!(names.keys().filter(|name| *name != "__metadata__").count(), 20);
    assert_eq!(names.keys().filter(|name| name.starts_with("middle.0.")).count(), 6);
    assert!(!names.keys().any(|name| name.starts_with("middle.1.")));

    let wrong_schedule = config(1, None, MiddleWeights::Shared);
    assert!(matches!(
        LoopLm::restore_weights(wrong_schedule, saved.clone(), device),
        Err(LoopError::WeightDescriptor)
    ));
    let changed_mask = config(3, Some(3), MiddleWeights::Shared);
    assert!(matches!(
        LoopLm::restore_weights(changed_mask, saved.clone(), device),
        Err(LoopError::WeightDescriptor)
    ));
    let wrong_version = LoopWeights { version: saved.version + 1, ..saved.clone() };
    assert!(matches!(
        LoopLm::restore_weights(cfg.clone(), wrong_version, device),
        Err(LoopError::WeightDescriptor)
    ));
    let loaded = LoopLm::restore_weights(cfg, saved, device).unwrap();
    let weights = inventory(updated, None);
    let restored = inventory(&loaded, None);
    assert_eq!(weights.keys().collect::<Vec<_>>(), restored.keys().collect::<Vec<_>>());
    for (name, values) in weights {
        close(&restored[&name], &values, (0.0, 0.0), &name);
    }
    let out = loaded.forward(&IDS).unwrap();
    for (actual, reference) in out.activations.iter().zip(&expected.activations) {
        tensor_close(actual, reference);
    }
    close(
        &super::fixture::values(&out.logits),
        &super::fixture::values(&expected.logits),
        FORWARD,
        "restored logits",
    );
}
