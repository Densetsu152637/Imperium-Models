use std::collections::BTreeMap;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::{LoopConfig, LoopLm, MiddleWeights};
use serde_json::{Value, json};

use super::admission::{BenchmarkExposure, Manifest, Redistribution, TeacherExposure};
use super::checkpoint::{DType, TensorSpec};
use super::native_tokenizer::NativeTokenizerSpec;
use super::*;

const FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../experiments/princeps-text/fixture/tokenizer.json"
));

struct FixedWeights<'a> {
    device: &'a Device,
    offset: usize,
}

impl ModuleMapper for FixedWeights<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.shape().dims::<D>();
        let start = self.offset;
        self.offset += shape.into_iter().product::<usize>();
        let values: Vec<_> = (start..self.offset)
            .map(|index| {
                let sample = (index * 17 % 41) as f32 / 100.0;
                if D == 1 { 0.8 + sample } else { sample - 0.2 }
            })
            .collect();
        Param::initialized(param.id, Tensor::from_data(TensorData::new(values, shape), self.device))
    }
}

fn native_tokenizer() -> Value {
    let mut tokenizer: Value = serde_json::from_str(FIXTURE).unwrap();
    tokenizer["model"]["vocab"]["<|endoftext|>"] = json!(1);
    tokenizer["model"]["vocab"]["<|pad|>"] = json!(0);
    tokenizer["added_tokens"][0]["id"] = json!(1);
    tokenizer["added_tokens"][1]["id"] = json!(0);

    let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    let old_id = vocab.remove("ab").unwrap();
    vocab.insert("fixture_native_only".into(), old_id);
    tokenizer["model"]["merges"]
        .as_array_mut()
        .unwrap()
        .retain(|merge| *merge != json!(["a", "b"]));
    tokenizer["padding"] = json!({
        "strategy": { "Fixed": 8 },
        "direction": "Right",
        "pad_to_multiple_of": null,
        "pad_id": 0,
        "pad_type_id": 0,
        "pad_token": "<|pad|>"
    });
    tokenizer
}

fn native_config(vocab: usize) -> LoopConfig {
    LoopConfig {
        vocab,
        width: 4,
        heads: 2,
        kv_heads: 1,
        head_dim: 2,
        ff: 6,
        middle_passes: 2,
        middle_weights: MiddleWeights::Shared,
        window: None,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

struct Fixture {
    original: LoopLm,
    manifest: Manifest,
    checkpoint: Vec<u8>,
    tokenizer: Vec<u8>,
}

impl Fixture {
    fn new() -> Self {
        let tokenizer_json = native_tokenizer();
        let tokenizer = serde_json::to_vec(&tokenizer_json).unwrap();
        let config = native_config(tokenizer_json["model"]["vocab"].as_object().unwrap().len());
        let device = Device::flex();
        let original = LoopLm::new(config.clone(), &device)
            .unwrap()
            .map(&mut FixedWeights { device: &device, offset: 0 });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("synthetic.safetensors");
        original.save_checkpoint(&path).unwrap();
        let checkpoint = std::fs::read(path).unwrap();

        let special_ids = tokenizer_json["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| {
                (item["content"].as_str().unwrap().into(), item["id"].as_u64().unwrap() as u32)
            })
            .collect();
        let manifest = Manifest {
            version: 1,
            source: "synthetic/initialized-loop".into(),
            revision: hex::encode(digest(&checkpoint)),
            kind: SourceKind::InitializedFixture,
            stage: Stage::Correctness,
            license: "Apache-2.0".into(),
            local_use_permitted: true,
            redistribution: Redistribution::Permitted,
            provenance: "Deterministic synthetic weights and fixture vocabulary".into(),
            teacher_exposure: TeacherExposure::Initialized,
            claims_teacher_free: false,
            benchmark_exposure: BenchmarkExposure::Initialized,
            known_limits: "Offline correctness fixture".into(),
            checkpoint_sha256: hex::encode(digest(&checkpoint)),
            tokenizer_sha256: hex::encode(digest(&tokenizer)),
            config,
            position_encoding: "cursus_rope_absolute_v1".into(),
            cache_layout: "cursus_kv_per_logical_depth_v1".into(),
            tied_input_output: true,
            tokenizer: NativeTokenizerSpec { special_ids, pad_id: 0 },
            tensors: inventory(&checkpoint),
        };
        Self { original, manifest, checkpoint, tokenizer }
    }

    fn check(&self) -> Result<CheckedSource, SourceError> {
        let document = serde_json::to_vec(&self.manifest).unwrap();
        check_local_source(&document, Some(digest(&document)), self.manifest.stage, || {
            Ok((self.checkpoint.clone(), self.tokenizer.clone()))
        })
    }
}

fn split_checkpoint(bytes: &[u8]) -> (Value, &[u8]) {
    let header_size = u64::from_le_bytes(*bytes.first_chunk::<8>().unwrap()) as usize;
    let (header, payload) = bytes[8..].split_at(header_size);
    (serde_json::from_slice(header).unwrap(), payload)
}

fn inventory(bytes: &[u8]) -> BTreeMap<String, TensorSpec> {
    let (header, _) = split_checkpoint(bytes);
    header
        .as_object()
        .unwrap()
        .iter()
        .filter(|(name, _)| *name != "__metadata__")
        .map(|(name, info)| {
            let dtype = serde_json::from_value::<DType>(info["dtype"].clone()).unwrap();
            let shape = serde_json::from_value(info["shape"].clone()).unwrap();
            (name.clone(), TensorSpec { dtype, shape })
        })
        .collect()
}

fn checkpoint_with_mutation(bytes: &[u8], change: impl FnOnce(&mut Value)) -> Vec<u8> {
    let (mut header, payload) = split_checkpoint(bytes);
    change(&mut header);
    let mut json = serde_json::to_vec(&header).unwrap();
    json.resize(json.len().next_multiple_of(8), b' ');
    let mut result = (json.len() as u64).to_le_bytes().to_vec();
    result.extend(json);
    result.extend(payload);
    result
}

#[test]
fn untouched_checkpoint_restores_and_replays_with_and_without_padding() {
    let fixture = Fixture::new();
    let checked = fixture.check().unwrap();
    assert_eq!(checked.kind(), SourceKind::InitializedFixture);
    assert_eq!(checked.revision(), fixture.manifest.revision);
    assert_eq!(checked.native_tokenizer_bytes(), fixture.tokenizer);

    let cases = [("abababab", vec![80, 81, 80, 81, 80, 81, 80, 81]), ("aba", vec![80, 81, 80])];
    let device = Device::flex();
    let replay_ids: Vec<_> = cases
        .into_iter()
        .map(|(text, expected)| {
            let encoding = checked.tokenizer.encode(text, false).unwrap();
            assert_eq!(encoding.get_ids().len(), 8);
            assert_eq!(
                encoding.get_attention_mask().iter().filter(|&&value| value == 1).count(),
                expected.len()
            );
            let ids = checked.causal_tokens(text).unwrap();
            assert_eq!(ids, expected);
            ids
        })
        .collect();
    let weights = checked.into_weights();
    assert_eq!(weights.tensors, fixture.checkpoint);
    let model = LoopLm::restore_weights(fixture.manifest.config, weights, &device).unwrap();

    for ids in replay_ids {
        let sequence = model.forward(&ids).unwrap();
        let original = fixture.original.forward(&ids).unwrap();
        assert_eq!(values(sequence.logits.clone()), values(original.logits));

        let (last, prefix) = ids.split_last().unwrap();
        let mut state = model.new_state(17, ids.len()).unwrap();
        let schedule = model.config().full_schedule();
        let before_step = model.prefill(&mut state, prefix, schedule).unwrap();
        assert_eq!(before_step.len(), prefix.len());
        assert_eq!(state.position(), prefix.len());
        let trace = model.step(&mut state, *last, schedule).unwrap();
        let position = ids.len() - 1;
        assert_close(&values(trace.logits), &values(sequence.logits.narrow(1, position, 1)));
        let token = state.tokens().back().unwrap();
        let rows =
            std::iter::once(&token.lead).chain(&token.middle).chain(std::iter::once(&token.tail));
        assert_eq!(sequence.rows.len(), token.middle.len() + 2);
        for (row, (key, value)) in rows.zip(sequence.rows) {
            assert_eq!(row.tag.position, position);
            assert_eq!(row.tag.request, 17);
            assert_close(&values(row.key.clone()), &values(key.narrow(2, position, 1)));
            assert_close(&values(row.value.clone()), &values(value.narrow(2, position, 1)));
        }
    }
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_into_vec::<f32>().unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
    }
}

#[test]
fn approval_and_eligibility_refusals_do_not_read_local_inputs() {
    let mut fixture = Fixture::new();
    let approved = serde_json::to_vec(&fixture.manifest).unwrap();
    for digest in [None, Some([0; 32])] {
        let denied =
            check_local_source(&approved, digest, Stage::Correctness, || panic!("unapproved read"));
        assert!(matches!(denied, Err(SourceError::Approval)));
    }
    let denied =
        check_local_source(&approved, Some(digest(&approved)), Stage::PretrainedControl, || {
            panic!("fixture used as pretrained")
        });
    assert!(matches!(denied, Err(SourceError::Stage)));

    fixture.manifest.teacher_exposure = TeacherExposure::KnownDistilled;
    let refused = |manifest: &Manifest| {
        let bytes = serde_json::to_vec(manifest).unwrap();
        check_local_source(&bytes, Some(digest(&bytes)), Stage::Correctness, || {
            panic!("ineligible read")
        })
    };
    assert!(matches!(refused(&fixture.manifest), Err(SourceError::Distilled)));
    fixture.manifest.teacher_exposure = TeacherExposure::Initialized;
    fixture.manifest.local_use_permitted = false;
    assert!(matches!(refused(&fixture.manifest), Err(SourceError::License)));
    fixture.manifest.local_use_permitted = true;
    fixture.manifest.claims_teacher_free = true;
    assert!(matches!(refused(&fixture.manifest), Err(SourceError::TeacherFreeClaim)));
}

#[test]
fn unknown_lineage_remains_explicit_and_a_missing_local_source_stays_unavailable() {
    let mut fixture = Fixture::new();
    // The synthetic control exercises the metadata policy for a hypothetical pretrained source.
    fixture.manifest.source = "synthetic/hypothetical-base".into();
    fixture.manifest.provenance = "Stand-in for a candidate with no upstream disclosure".into();
    fixture.manifest.kind = SourceKind::Pretrained;
    fixture.manifest.stage = Stage::PretrainedControl;
    fixture.manifest.teacher_exposure = TeacherExposure::Unknown;
    fixture.manifest.benchmark_exposure = BenchmarkExposure::Unknown;
    let document = serde_json::to_vec(&fixture.manifest).unwrap();
    assert!(fixture.check().is_ok());
    let missing =
        check_local_source(&document, Some(digest(&document)), Stage::PretrainedControl, || {
            Err(std::io::Error::from(std::io::ErrorKind::NotFound))
        });
    assert!(matches!(missing, Err(SourceError::LocalInput(_))));
}

#[test]
fn single_field_model_mismatches_refuse_before_read_or_native_restore() {
    let mut fixture = Fixture::new();
    let contract_mismatches: [fn(&mut Manifest); 3] = [
        |manifest| manifest.position_encoding = "different-position".into(),
        |manifest| manifest.cache_layout = "different-cache".into(),
        |manifest| manifest.tied_input_output = false,
    ];
    let approved = serde_json::to_vec(&fixture.manifest).unwrap();
    for change in contract_mismatches {
        let mut manifest: Manifest = serde_json::from_slice(&approved).unwrap();
        change(&mut manifest);
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let denied = check_local_source(&bytes, Some(digest(&bytes)), Stage::Correctness, || {
            panic!("incompatible read")
        });
        assert!(matches!(denied, Err(SourceError::Checkpoint(_))));
    }
    fixture.manifest.config.rope_scale = 2.0;
    assert!(
        matches!(fixture.check(), Err(SourceError::Checkpoint(message)) if message.contains("architecture"))
    );
}

#[test]
fn tensor_inventory_detects_missing_extra_wrong_shape_and_wrong_dtype() {
    let mut fixture = Fixture::new();
    let intact = fixture.checkpoint.clone();
    let cases: [(fn(&mut Value), &str); 4] = [
        (
            |header| {
                header.as_object_mut().unwrap().remove("emb.weight").unwrap();
            },
            "inventory count",
        ),
        (
            |header| {
                header["extra"] = header["emb.weight"].clone();
            },
            "inventory count",
        ),
        (
            |header| {
                header["emb.weight"]["shape"].as_array_mut().unwrap().reverse();
            },
            "shape or dtype",
        ),
        (
            |header| {
                header["emb.weight"]["dtype"] = json!("BF16");
            },
            "shape or dtype",
        ),
    ];
    for (change, expected) in cases {
        fixture.checkpoint = checkpoint_with_mutation(&intact, change);
        fixture.manifest.checkpoint_sha256 = hex::encode(digest(&fixture.checkpoint));
        assert!(
            matches!(fixture.check(), Err(SourceError::Checkpoint(message)) if message.contains(expected))
        );
    }
}

#[test]
fn same_size_tokenizer_substitutions_and_wrong_padding_are_refused() {
    let mut fixture = Fixture::new();
    let mut swapped = native_tokenizer();
    let a = swapped["model"]["vocab"]["a"].clone();
    swapped["model"]["vocab"]["a"] = swapped["model"]["vocab"]["b"].clone();
    swapped["model"]["vocab"]["b"] = a;
    let swapped = serde_json::to_vec(&swapped).unwrap();
    assert_eq!(swapped.len(), fixture.tokenizer.len());
    fixture.tokenizer = swapped;
    assert!(matches!(fixture.check(), Err(SourceError::Identity("native tokenizer"))));

    let mut wrong_padding = native_tokenizer();
    wrong_padding["padding"]["direction"] = json!("Left");
    fixture.tokenizer = serde_json::to_vec(&wrong_padding).unwrap();
    fixture.manifest.tokenizer_sha256 = hex::encode(digest(&fixture.tokenizer));
    assert!(
        matches!(fixture.check(), Err(SourceError::Tokenizer(message)) if message.contains("padding"))
    );
}

#[test]
fn synthetic_32k_comparison_uses_identical_bytes_and_checks_rows_work_and_exposure() {
    let fixture = Fixture::new();
    let source = fixture.check().unwrap();
    let mut layout: Value = serde_json::from_str(FIXTURE).unwrap();
    let vocab = layout["model"]["vocab"].as_object_mut().unwrap();
    for next in vocab.len()..32_000 {
        vocab.insert(format!("fixture_target_only_{next}"), json!(next));
    }
    let bytes = serde_json::to_vec(&layout).unwrap();
    let target_digest = hex::encode(digest(&bytes));
    let text = b"aba";
    assert!(matches!(
        source.compare_reference_32k(&bytes, text),
        Err(SourceError::Identity("32k target tokenizer"))
    ));

    let proof = conversion::compare(&source, &bytes, text, &target_digest).unwrap();
    assert_eq!(proof.sample_sha256, digest(text));
    assert_eq!(proof.checkpoint_sha256, fixture.manifest.checkpoint_sha256);
    assert_eq!(proof.source_revision, fixture.manifest.revision);
    assert_eq!(proof.native_ids, [80, 81, 80]);
    assert_eq!(proof.target_ids, [273, 80]);
    assert_eq!(proof.native_row_by_target.len(), 32_000);
    assert_eq!(proof.native_row_by_target[0], Some(1));
    assert_eq!(proof.native_row_by_target[1], Some(0));
    assert_eq!(proof.native_row_by_target[80], Some(80));
    assert_eq!(proof.native_row_by_target[273], None);
    assert_eq!(proof.new_rows_exposed_in_sample, [273]);
    assert_eq!(proof.native_row_parameters, 286 * 4);
    assert_eq!(proof.target_row_parameters, 32_000 * 4);
    assert_eq!(proof.native_readout_macs, 3 * 286 * 4);
    assert_eq!(proof.target_readout_macs, 2 * 32_000 * 4);
    assert_eq!(proof.copied_scalars, 285 * 4);
    assert_eq!(proof.copied_scalars + proof.new_scalars, proof.target_row_parameters);
}
