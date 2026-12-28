use std::collections::BTreeMap;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::{LoopConfig, LoopLm, MiddleWeights};
use serde_json::{Value, json};

use super::admission::{Manifest, Redistribution};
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
        Self::with_middle(MiddleWeights::Shared)
    }

    fn with_middle(middle_weights: MiddleWeights) -> Self {
        let tokenizer_json = native_tokenizer();
        let tokenizer = serde_json::to_vec(&tokenizer_json).unwrap();
        let mut config = native_config(tokenizer_json["model"]["vocab"].as_object().unwrap().len());
        config.middle_weights = middle_weights;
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

    fn set_tokenizer(&mut self, tokenizer: &Value) {
        self.tokenizer = serde_json::to_vec(tokenizer).unwrap();
        self.manifest.tokenizer_sha256 = hex::encode(digest(&self.tokenizer));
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

type InventoryMutation = fn(&mut Value);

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

    let cases = [
        ("abababab", [80, 81, 80, 81, 80, 81, 80, 81], [1; 8], 8),
        ("aba", [80, 81, 80, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0], 3),
    ];
    let device = Device::flex();
    let replay_ids: Vec<_> = cases
        .into_iter()
        .map(|(text, expected_ids, expected_mask, active_len)| {
            let encoding = checked.tokenizer.encode_padded_fixture(text).unwrap();
            assert_eq!(encoding.get_ids(), expected_ids);
            assert_eq!(encoding.get_attention_mask(), expected_mask);

            let ids = checked.causal_tokens(text).unwrap();
            let expected_active: Vec<_> =
                expected_ids[..active_len].iter().map(|&id| id as usize).collect();
            assert_eq!(ids, expected_active);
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

    fixture.manifest.stage = Stage::PretrainedControl;
    let scope = serde_json::to_vec(&fixture.manifest).unwrap();
    let reads = std::cell::Cell::new(0);
    let read = || {
        reads.set(reads.get() + 1);
        Ok((fixture.checkpoint.clone(), fixture.tokenizer.clone()))
    };
    let denied = check_local_source(&scope, Some(digest(&scope)), Stage::PretrainedControl, read);
    assert!(matches!(denied, Err(SourceError::Stage)));
    assert_eq!(reads.get(), 0);

    fixture.manifest.stage = Stage::Correctness;
    let scope = serde_json::to_vec(&fixture.manifest).unwrap();
    let checked =
        check_local_source(&scope, Some(digest(&scope)), Stage::Correctness, read).unwrap();
    assert_eq!(reads.get(), 1);
    assert_eq!(checked.kind(), SourceKind::InitializedFixture);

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
    let checked = fixture.check().unwrap();
    assert_eq!(checked.teacher_exposure(), TeacherExposure::Unknown);
    assert_eq!(checked.benchmark_exposure(), BenchmarkExposure::Unknown);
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
    let cases: [(InventoryMutation, &str); 4] = [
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

    fixture.set_tokenizer(&native_tokenizer());
    assert!(fixture.check().is_ok());

    let mut wrong_padding = native_tokenizer();
    wrong_padding["padding"]["direction"] = json!("Left");
    fixture.set_tokenizer(&wrong_padding);
    assert!(
        matches!(fixture.check(), Err(SourceError::Tokenizer(message)) if message.contains("padding"))
    );
    fixture.set_tokenizer(&native_tokenizer());
    assert!(fixture.check().is_ok());
}

#[test]
fn re_pinned_inventory_must_still_match_native_names_and_shapes() {
    let mut fixture = Fixture::new();
    let intact = fixture.checkpoint.clone();
    let changes: [InventoryMutation; 2] = [
        |header| {
            let tensors = header.as_object_mut().unwrap();
            let tensor = tensors.remove("tail.attn.o.weight").unwrap();
            tensors.insert("tail.attn.spare.weight".into(), tensor);
        },
        |header| header["tail.attn.o.weight"]["shape"] = json!([16]),
    ];
    for change in changes {
        fixture.checkpoint = checkpoint_with_mutation(&intact, change);
        fixture.manifest.checkpoint_sha256 = hex::encode(digest(&fixture.checkpoint));
        fixture.manifest.tensors = inventory(&fixture.checkpoint);
        assert!(
            matches!(fixture.check(), Err(SourceError::Checkpoint(message)) if message.contains("native architecture"))
        );
    }
    fixture.checkpoint = intact;
    fixture.manifest.checkpoint_sha256 = hex::encode(digest(&fixture.checkpoint));
    fixture.manifest.tensors = inventory(&fixture.checkpoint);
    assert!(fixture.check().is_ok());
    assert!(Fixture::with_middle(MiddleWeights::Untied).check().is_ok());
}

#[test]
fn re_pinned_added_token_id_cannot_be_renumbered_on_load() {
    let mut fixture = Fixture::new();
    let mut changed = native_tokenizer();
    changed["added_tokens"][0]["id"] = json!(0);
    fixture.set_tokenizer(&changed);
    assert!(
        matches!(fixture.check(), Err(SourceError::Tokenizer(message)) if message.contains("added-token IDs"))
    );
    fixture.set_tokenizer(&native_tokenizer());
    let repaired = fixture.check().unwrap();
    assert_eq!(repaired.causal_tokens("aba").unwrap(), [80, 81, 80]);
}

#[test]
fn normalization_and_bpe_dropout_are_refused_before_literal_encoding() {
    let mut fixture = Fixture::new();
    let mut changed = native_tokenizer();
    changed["normalizer"] = json!({"type": "Lowercase"});
    fixture.set_tokenizer(&changed);
    assert!(
        matches!(fixture.check(), Err(SourceError::Tokenizer(message)) if message.contains("deterministic BPE"))
    );

    let mut changed = native_tokenizer();
    changed["model"]["dropout"] = json!(0.25);
    fixture.set_tokenizer(&changed);
    assert!(
        matches!(fixture.check(), Err(SourceError::Tokenizer(message)) if message.contains("deterministic BPE"))
    );
    changed["model"]["dropout"] = json!(0.0);
    fixture.set_tokenizer(&changed);
    let repaired = fixture.check().unwrap();
    let ids = repaired.causal_tokens("bc").unwrap();
    assert_eq!(ids.len(), 1, "the native bc merge remains active");
    assert_eq!(repaired.causal_tokens("bc").unwrap(), ids);
}

#[test]
fn excessive_fixed_length_and_padding_multiple_are_refused_before_padding() {
    let mut fixture = Fixture::new();
    for (strategy, multiple) in [
        (json!({"Fixed": 2_000_000}), Value::Null),
        (json!("BatchLongest"), json!(2_000_000)),
        (json!("BatchLongest"), json!(0)),
        (json!({"Fixed": 1_048_575}), json!(1000)),
    ] {
        let mut changed = native_tokenizer();
        changed["padding"]["strategy"] = strategy;
        changed["padding"]["pad_to_multiple_of"] = multiple;
        fixture.set_tokenizer(&changed);
        assert!(
            matches!(fixture.check(), Err(SourceError::Tokenizer(message)) if message.contains("padding"))
        );
        fixture.set_tokenizer(&native_tokenizer());
        assert!(fixture.check().is_ok());
    }
    let mut changed = native_tokenizer();
    changed["padding"]["strategy"] = json!("BatchLongest");
    changed["padding"]["pad_to_multiple_of"] = json!(4);
    fixture.set_tokenizer(&changed);
    let repaired = fixture.check().unwrap();
    let padded = repaired.tokenizer.encode_padded_fixture("aba").unwrap();
    assert_eq!(padded.get_ids(), [80, 81, 80, 0]);
    assert_eq!(padded.get_attention_mask(), [1, 1, 1, 0]);
    assert_eq!(repaired.causal_tokens("aba").unwrap(), [80, 81, 80]);
}

fn synthetic_32k_tokenizer_bytes() -> Vec<u8> {
    let mut layout: Value = serde_json::from_str(FIXTURE).unwrap();
    let vocab = layout["model"]["vocab"].as_object_mut().unwrap();
    for next in vocab.len()..32_000 {
        vocab.insert(format!("fixture_target_only_{next}"), json!(next));
    }
    serde_json::to_vec(&layout).unwrap()
}

#[test]
fn literal_replay_and_comparison_agree_and_added_ids_cannot_supply_text_rows() {
    let mut fixture = Fixture::new();
    let reference = synthetic_32k_tokenizer_bytes();
    let target_digest = hex::encode(digest(&reference));
    let literal = "<|im_end|>";
    let source = fixture.check().unwrap();
    let proof =
        conversion::compare(&source, &reference, literal.as_bytes(), &target_digest).unwrap();
    assert_eq!(
        proof.native_ids.iter().map(|&id| id as usize).collect::<Vec<_>>(),
        source.causal_tokens(literal).unwrap()
    );
    assert!(!proof.native_ids.contains(&3));
    assert_eq!(source.control_token("<|im_end|>").unwrap(), 3);
    assert!(source.control_token("a").is_err());
    assert!(source.control_token("<|pad|>").is_err());

    let mut changed = native_tokenizer();
    changed["added_tokens"].as_array_mut().unwrap().push(json!({
        "id": 80, "content": "a", "single_word": false, "lstrip": false, "rstrip": false,
        "normalized": false, "special": false
    }));
    fixture.set_tokenizer(&changed);
    let source = fixture.check().unwrap();
    assert!(
        matches!(source.causal_tokens("a"), Err(SourceError::Tokenizer(message)) if message.contains("literal bytes"))
    );
    assert!(
        matches!(conversion::compare(&source, &reference, b"a", &target_digest), Err(SourceError::Tokenizer(message)) if message.contains("literal bytes"))
    );
    let unaffected = conversion::compare(&source, &reference, b"bc", &target_digest).unwrap();
    assert_eq!(unaffected.native_row_by_target[80], None);

    fixture.set_tokenizer(&native_tokenizer());
    let repaired = fixture.check().unwrap();
    let proof = conversion::compare(&repaired, &reference, b"a", &target_digest).unwrap();
    assert_eq!(repaired.causal_tokens("a").unwrap(), [80]);
    assert_eq!(proof.native_row_by_target[80], Some(80));
}

#[test]
fn synthetic_32k_comparison_uses_identical_bytes_and_checks_rows_work_and_exposure() {
    let fixture = Fixture::new();
    let source = fixture.check().unwrap();
    let bytes = synthetic_32k_tokenizer_bytes();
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

#[test]
fn literal_replacement_character_requires_all_native_bytes() {
    let mut fixture = Fixture::new();
    let reference = synthetic_32k_tokenizer_bytes();
    let target = hex::encode(digest(&reference));
    let text = "\u{fffd}";

    let mut changed = native_tokenizer();
    let vocab = changed["model"]["vocab"].as_object_mut().unwrap();
    let lost_byte = vocab.remove("\u{bd}").unwrap();
    assert_eq!(lost_byte, json!(137));
    vocab.insert("fixture_missing_byte".into(), lost_byte);
    fixture.set_tokenizer(&changed);
    let incomplete = fixture.check().unwrap();
    assert!(matches!(
        incomplete.causal_tokens(text),
        Err(SourceError::Tokenizer(message)) if message.contains("literal bytes")
    ));
    assert!(matches!(
        conversion::compare(&incomplete, &reference, text.as_bytes(), &target),
        Err(SourceError::Tokenizer(message)) if message.contains("literal bytes")
    ));

    fixture.set_tokenizer(&native_tokenizer());
    let repaired = fixture.check().unwrap();
    assert_eq!(repaired.causal_tokens(text).unwrap(), [187, 139, 137]);
    let proof = conversion::compare(&repaired, &reference, text.as_bytes(), &target).unwrap();
    assert_eq!(proof.native_ids, [187, 139, 137]);
    assert_eq!(proof.target_ids, [187, 139, 137]);
}

#[test]
fn unsupported_native_decoder_is_refused_before_either_literal_api() {
    let mut fixture = Fixture::new();
    let mut changed = native_tokenizer();
    changed["decoder"] = json!({"type": "ByteFallback"});
    fixture.set_tokenizer(&changed);
    assert!(matches!(
        fixture.check(),
        Err(SourceError::Tokenizer(message)) if message.contains("ByteLevel decoder")
    ));
    fixture.set_tokenizer(&native_tokenizer());
    assert!(fixture.check().is_ok());
}

#[test]
fn large_pad_spelling_at_the_position_ceiling_is_checked_without_padding() {
    let mut fixture = Fixture::new();
    let mut changed = native_tokenizer();
    let spelling = "p".repeat(4096);
    let vocab = changed["model"]["vocab"].as_object_mut().unwrap();
    let pad = vocab.remove("<|pad|>").unwrap();
    vocab.insert(spelling.clone(), pad);
    changed["added_tokens"][1]["content"] = json!(&spelling);
    changed["padding"]["pad_token"] = json!(&spelling);
    fixture.manifest.tokenizer.special_ids.remove("<|pad|>");
    fixture.manifest.tokenizer.special_ids.insert(spelling.clone(), 0);

    // A regular input proves that the active-only contract also works with an unusual pad
    // spelling. Exercise the maximum declaration separately without making a padded encoding.
    fixture.set_tokenizer(&changed);
    let source = fixture.check().unwrap();
    assert_eq!(source.causal_tokens("a").unwrap(), [80]);

    changed["padding"]["strategy"] = json!({"Fixed": 1_048_576});
    fixture.set_tokenizer(&changed);
    let source = fixture.check().unwrap();
    assert!(source.control_token(&spelling).is_err());
}
