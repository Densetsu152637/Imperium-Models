use std::collections::BTreeMap;

use burn::tensor::Device;
use cursus_model::{imported::NativeStatus, looped::LoopLm};
use serde_json::{Value, json};

use crate::{
    manifest::{ArmId, sha256},
    native::{
        NativeLaunch, NativeOutcome, NativeRequest, NativeSource, ReferenceTokenizer, compare,
    },
    state::{NativeOrigin, NativeReceipt},
};

use super::{
    fixtures::fixture,
    life::{FixtureFit, with_plan},
};

const TOKENIZER: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../experiments/princeps-text/fixture/tokenizer.json"
));

type NativeFixture = (LoopLm, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

fn synthesize() -> NativeFixture {
    let mut native: Value = serde_json::from_str(TOKENIZER).unwrap();
    let old = native["model"]["vocab"].as_object_mut().unwrap().remove("ab").unwrap();
    native["model"]["vocab"]["native_fixture_only"] = old;
    native["model"]["merges"].as_array_mut().unwrap().retain(|row| *row != json!(["a", "b"]));
    let bytes = serde_json::to_vec(&native).unwrap();
    let vocab = native["model"]["vocab"].as_object().unwrap().len();

    let mut reference: Value = serde_json::from_str(TOKENIZER).unwrap();
    let rows = reference["model"]["vocab"].as_object_mut().unwrap();
    for id in rows.len()..32_000 {
        rows.insert(format!("fixture-unused-{id}"), json!(id));
    }
    let reference = serde_json::to_vec(&reference).unwrap();
    let config = cursus_model::looped::LoopConfig { vocab, ..super::tiny(true) };
    let model = crate::parameters::seeded_model(&config, &Device::flex(), 1).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let checkpoint_path = dir.path().join("native.safetensors");
    model.save_checkpoint(&checkpoint_path).unwrap();
    let checkpoint = std::fs::read(checkpoint_path).unwrap();
    let length = u64::from_le_bytes(*checkpoint.first_chunk::<8>().unwrap()) as usize;
    let metadata: Value = serde_json::from_slice(&checkpoint[8..8 + length]).unwrap();
    let inventory: BTreeMap<_, _> = metadata
        .as_object()
        .unwrap()
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .map(|(name, shape)| (name.clone(), json!({"dtype":shape["dtype"],"shape":shape["shape"]})))
        .collect();
    let special: BTreeMap<_, _> = native["added_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| (entry["content"].as_str().unwrap(), entry["id"].as_u64().unwrap()))
        .collect();
    let manifest = serde_json::to_vec(&json!({
        "version":1,"source":"synthetic/native-layout","revision":sha256(&checkpoint),
        "kind":"initialized_fixture","stage":"correctness","license":"Apache-2.0",
        "local_use_permitted":true,"redistribution":"permitted","provenance":"Independently assembled fixture",
        "teacher_exposure":"initialized","claims_teacher_free":false,"benchmark_exposure":"initialized",
        "known_limits":"Test-only synthetic control","checkpoint_sha256":sha256(&checkpoint),
        "tokenizer_sha256":sha256(&bytes),"config":config,"position_encoding":"cursus_rope_absolute_v1",
        "cache_layout":"cursus_kv_per_logical_depth_v1","tied_input_output":true,
        "tokenizer":{"special_ids":special,"pad_id":special["<|pad|>"]},"tensors":inventory,
    })).unwrap();
    (model, manifest, checkpoint, bytes, reference)
}

#[test]
fn checked_native_and_reference_process_the_same_bytes() {
    let (baseline, manifest, checkpoint, tokenizer, reference) = synthesize();
    let source_bytes = "aba";
    let dir = tempfile::tempdir().unwrap();
    let reference_path = dir.path().join("reference.json");
    std::fs::write(&reference_path, &reference).unwrap();
    let digest = sha256(&reference);
    let mut fixture = fixture();
    let control = sha256(&manifest);
    fixture.run["control_sha256"] = json!(control);
    fixture.input["control_sha256"] = json!(control);
    fixture.run["tokenizer"]["vocab"] = json!(baseline.config().vocab);
    fixture.input["tokenizer"]["vocab"] = json!(baseline.config().vocab);
    for arm in fixture.run["arms"].as_array_mut().unwrap() {
        arm["model"]["vocab"] = json!(baseline.config().vocab);
    }
    fixture.input["sources"][9]["sha256"] = json!(sha256(source_bytes.as_bytes()));
    fixture.grant["sources"] = fixture.input["sources"].clone();
    // This native-only fixture changes the control and vocabulary under its synthetic authority.
    fixture.checked_input_sha256 = crate::admission::test_evidence_digest(
        &json!({"evidence_sha256":fixture.receipt["receipt"],"input":fixture.input}),
    )
    .unwrap();
    with_plan(&fixture, |plan, authority, _| {
        let ask = |sample| NativeRequest {
            source_id: "source-orchard",
            sample,
            steps: 2,
            reference: ReferenceTokenizer::Fixture {
                path: &reference_path,
                expected_sha256: &digest,
            },
        };
        let arm = ArmId::FixedSharedMiddle;
        let path = dir.path().join("native-run");
        fn launch<'a>(
            arm: ArmId,
            path: &'a std::path::Path,
            observe: &'a mut crate::trainer::Observe<'a>,
        ) -> crate::native::NativeLaunch<'a> {
            crate::native::NativeLaunch {
                arm,
                fit: &FixtureFit,
                io: crate::trainer::RunIo { checkpoint: path, observe },
            }
        }
        let admitted = || {
            NativeSource::check(&plan, &authority, &manifest, || {
                Ok((checkpoint.clone(), tokenizer.clone()))
            })
            .unwrap()
        };
        assert!(matches!(
            compare(
                &plan,
                &authority,
                None,
                ask(source_bytes),
                launch(arm, &path, &mut super::life::no_cost),
                |_| Ok(())
            )
            .unwrap(),
            NativeOutcome::Unavailable
        ));
        let NativeOutcome::Replayed(result) = compare(
            &plan,
            &authority,
            Some(admitted()),
            ask(source_bytes),
            launch(arm, &path, &mut super::life::no_cost),
            |_| Ok(()),
        )
        .unwrap() else {
            panic!("authorized synthetic native control was unavailable");
        };
        assert_eq!(result.status, NativeStatus::Initialized);
        assert_eq!(result.tokenizer_sha256, sha256(&tokenizer));
        assert_eq!(result.paired.sample_sha256, sha256(source_bytes.as_bytes()));
        assert_eq!(result.paired.native_ids, [80, 81, 80]);
        assert_eq!(result.paired.target_ids.len(), 2);
        let expected = crate::evaluation::decode(&baseline, &[80, 81, 80], 2, None).unwrap();
        assert_eq!(result.unchanged, expected);
        let log = crate::ledger::evidence::AttemptLog::read_native(&plan, &authority, arm, &path)
            .unwrap();
        assert_eq!(log.records().len(), 2);
        assert_eq!(log.records()[0].cost.work_macs, 0);
        assert!(log.records()[1].cost.work_macs > 0);
        assert_eq!(
            log.receipts().cloned().collect::<Vec<_>>(),
            [
                NativeReceipt::Absent,
                NativeReceipt::Replayed {
                    origin: NativeOrigin::Initialized,
                    input_bytes: 3,
                    input_tokens: 3,
                    prefill_tokens: 3,
                    answer_tokens: 2,
                }
            ],
        );
        assert!(
            crate::ledger::evidence::AttemptLog::read(&plan, &authority, arm, [1, 8], &path)
                .is_err()
        );
        assert!(
            compare(
                &plan,
                &authority,
                Some(admitted()),
                ask("abb"),
                launch(arm, &path, &mut super::life::no_cost),
                |_| Ok(())
            )
            .is_err()
        );
        assert!(
            NativeSource::check(&plan, &authority, &manifest, || {
                Ok((checkpoint[..checkpoint.len() / 2].to_vec(), tokenizer.clone()))
            })
            .is_err()
        );
    });
    fixture.run["arms"][2]["model"]["ff"] = json!(baseline.config().ff + 4);
    with_plan(&fixture, |plan, authority, _| {
        let arm = ArmId::FixedSharedMiddle;
        let path = dir.path().join("incompatible");
        let source = NativeSource::check(&plan, &authority, &manifest, || {
            Ok((checkpoint.clone(), tokenizer.clone()))
        })
        .unwrap();
        let result = compare(
            &plan,
            &authority,
            Some(source),
            NativeRequest {
                source_id: "source-orchard",
                sample: source_bytes,
                steps: 2,
                reference: ReferenceTokenizer::Fixture {
                    path: &reference_path,
                    expected_sha256: &digest,
                },
            },
            NativeLaunch {
                arm,
                fit: &FixtureFit,
                io: crate::trainer::RunIo { checkpoint: &path, observe: &mut super::life::no_cost },
            },
            |_| Ok(()),
        )
        .unwrap();
        assert!(matches!(result, NativeOutcome::Unavailable));
        let log = crate::ledger::evidence::AttemptLog::read_native(&plan, &authority, arm, &path)
            .unwrap();
        assert_eq!(
            log.receipts().next(),
            Some(&NativeReceipt::Incompatible {
                origin: NativeOrigin::Initialized,
                input_bytes: 3,
                input_tokens: 3,
            })
        );
        assert_eq!(log.records()[0].prefill_tokens, None);
        assert_eq!(log.records()[0].cost.work_macs, 0);
    });
}
