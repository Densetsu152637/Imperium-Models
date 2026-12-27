use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::{Device, FloatDType};

use super::*;
use crate::looped::MiddleWeights;

fn config() -> LoopConfig {
    LoopConfig {
        vocab: 7,
        width: 4,
        heads: 2,
        kv_heads: 1,
        head_dim: 2,
        ff: 6,
        middle_passes: 2,
        middle_weights: MiddleWeights::Untied,
        window: Some(4),
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

fn logits(model: &LoopLm) -> Vec<f32> {
    let output = model.forward(&[1, 2, 3]).unwrap();
    output.logits.into_data().try_into_vec::<f32>().unwrap()
}

#[test]
fn a_checkpoint_file_round_trips() {
    let device = Device::flex();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.safetensors");
    let model = LoopLm::new(config(), &device).unwrap();
    let expected = logits(&model);
    model.save_checkpoint(&path).unwrap();

    let metadata = weights::read_metadata(&path).unwrap();
    assert_eq!(metadata[FORMAT_KEY], "cursus-loop-v1");
    assert_eq!(serde_json::from_str::<LoopConfig>(&metadata[CONFIG_KEY]).unwrap(), config());
    assert_eq!(LoopLm::read_checkpoint_config(&path).unwrap(), Some(config()));
    let loaded = LoopLm::load_checkpoint(&path, FloatDType::F32, &device).unwrap();
    assert_eq!(logits(&loaded), expected);
}

#[test]
fn a_wrong_version_or_a_missing_key_is_refused() {
    let device = Device::flex();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.safetensors");
    let model = LoopLm::new(config(), &device).unwrap();
    let json = serde_json::to_string(&config()).unwrap();
    let write = |entries: &[(&str, &str)]| {
        let mut store = SafetensorsStore::from_file(&path).overwrite(true);
        for &(key, value) in entries {
            store = store.metadata(key, value);
        }
        model.save_into(&mut store).unwrap();
    };
    let load = || LoopLm::load_checkpoint(&path, FloatDType::F32, &device);

    write(&[(FORMAT_KEY, "cursus-loop-v2"), (CONFIG_KEY, &json)]);
    assert!(matches!(load(), Err(LoopError::WeightDescriptor)));
    write(&[(FORMAT_KEY, "cursus-loop-v1")]);
    assert!(load().unwrap_err().to_string().contains(CONFIG_KEY));
    write(&[(CONFIG_KEY, &json)]);
    assert!(load().unwrap_err().to_string().contains(FORMAT_KEY));
    write(&[]);
    assert!(load().unwrap_err().to_string().contains(FORMAT_KEY));
    assert_eq!(LoopLm::read_checkpoint_config(&path).unwrap(), None);
}

#[test]
fn header_sizes_the_file_cannot_back_are_refused_before_a_model_is_built() {
    let device = Device::flex();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.safetensors");
    let model = LoopLm::new(config(), &device).unwrap();
    let refusal = |config: LoopConfig| {
        let json = serde_json::to_string(&config).unwrap();
        let mut store = SafetensorsStore::from_file(&path)
            .overwrite(true)
            .metadata(FORMAT_KEY, "cursus-loop-v1")
            .metadata(CONFIG_KEY, json);
        model.save_into(&mut store).unwrap();
        LoopLm::load_checkpoint(&path, FloatDType::F32, &device).unwrap_err().to_string()
    };

    let huge = i32::MAX as usize;
    for oversized in [
        LoopConfig { middle_passes: huge, ..config() },
        LoopConfig { vocab: huge, ..config() },
        LoopConfig { ff: huge, ..config() },
    ] {
        assert!(refusal(oversized).contains("bytes of tensors"));
    }
    // Shared weights have the same tensors at any depth, so only the pass limit stops them.
    let deep =
        LoopConfig { middle_weights: MiddleWeights::Shared, middle_passes: huge, ..config() };
    assert!(refusal(deep).contains("middle passes"));
}
