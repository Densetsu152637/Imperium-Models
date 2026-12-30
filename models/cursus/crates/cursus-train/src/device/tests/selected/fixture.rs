use std::{
    fs::File,
    io::{Cursor, Read},
    path::Path,
    sync::Arc,
};

use serde::Deserialize;
use serde_json::{Value, json};

use super::super::{
    signed::AuthorityFixture,
    support::{D4, driver, monitor, no_cost, policy},
};
use crate::{
    Result,
    admission::{Authority, ManifestPins, OpenTextPins, Plan, Purpose, StagedShards, TrustedGrant},
    arms::{
        ArmManifest, ArmOptions, ArmSpec, Mechanism, SelectedInputs, selected::SelectionBinding,
    },
    device::{
        Backend, FitRoute, VerifiedFit,
        policy::SelectedApproval,
        receiver::{Configuration, SelectedConfiguration, connect_selected_pinned},
        reference::{Reference, ReferenceSet, canonical},
        resources::Workload,
        schedule::ScheduleLimits,
    },
    manifest::{ArmId, sha256},
    optional::draft::{DraftSelection, TrainConfig},
    tests::fixtures::Fixture,
    trainer::{RunIo, Trainer},
};

const FROZEN_LEN: usize = 18_083;
const FROZEN_SHA: &str = "5ffadc07409b842fd51baca0ea1a9c7e9bd57678db725129df95a0a57b5df89e";
const RUN_SHA: &str = "85b0df0ddaaa336d9bd1c2cb7d4cc02090745263edb3dc11821bae895a75ccc6";
const INPUT_SHA: &str = "a696e931de099f1415e4270cdf4473dedcc8188b261ee6232ab8b13cacb1a0d7";
const POSITIONS_SHA: &str = "4eb933b97d4079c65f96b7183c659ec575382b6076c92179ce659a4dca9e3670";
const PREREG_SHA: &str = "9de2b4987f0f7af8fc7dff50908ba3c8ca5fedcb74e882e54444721ca6512c59";
const RECEIPT_SHA: &str = "48130d2d78f5c476d6ab42343e42f5c017c242ec9f1dd182379e6934eb02f7b2";
const GRANT_SHA: &str = "e11db2eaea8694483181401c4c78f293eb8c225e5a5fe928474516882a49b5cd";
const CHECKED_SHA: &str = "e2af8cffbbc485f7dd2023b61733f7f421b7f97cd9cf123f5300dba552035bcc";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    schema: String,
    now_unix: u64,
    run_json: String,
    input_json: String,
    receipt_json: String,
    preregistration_json: String,
    positions_json: String,
    grant_json: String,
    pins: Value,
    staged_objects: Vec<Object>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Object {
    sha256: String,
    pub(super) bytes: Vec<u8>,
}

pub(super) struct Case {
    pub(super) plan: Plan,
    pub(super) pins: ManifestPins,
    pub(super) grant: Vec<u8>,
    pub(super) grant_pin: String,
    pub(super) positions: Vec<u8>,
    pub(super) preregistration: Vec<u8>,
    pub(super) arm_manifest: Vec<u8>,
    pub(super) arm_spec: Vec<u8>,
    pub(super) objects: Vec<Object>,
    pub(super) arm: ArmId,
    pub(super) shape: [usize; 2],
    enable_extra_operations: bool,
}

impl Bundle {
    fn verified() -> Self {
        let directory = std::env::var("CURSUS_PILOT_SYNTHETIC_SCRATCH").unwrap();
        let nonce = directory.strip_prefix("princeps-pilot-").unwrap();
        assert!((1..=64).contains(&nonce.len()));
        assert!(nonce.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'-'));
        let path = std::env::temp_dir().join(directory).join("bundle.json");
        let mut bytes = Vec::new();
        File::open(path).unwrap().take(FROZEN_LEN as u64 + 1).read_to_end(&mut bytes).unwrap();
        assert_eq!((bytes.len(), sha256(&bytes).as_str()), (FROZEN_LEN, FROZEN_SHA));
        let bundle: Self = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(bundle.schema, "princeps-pilot-fixture/1");
        assert_eq!(bundle.now_unix, 10);
        for (field, document, pin) in [
            ("run_sha256", &bundle.run_json, RUN_SHA),
            ("input_sha256", &bundle.input_json, INPUT_SHA),
            ("receipt_sha256", &bundle.receipt_json, RECEIPT_SHA),
            ("preregistration_sha256", &bundle.preregistration_json, PREREG_SHA),
            ("positions_sha256", &bundle.positions_json, POSITIONS_SHA),
            ("grant_sha256", &bundle.grant_json, GRANT_SHA),
        ] {
            assert_eq!(sha256(document.as_bytes()), pin);
            assert_eq!(bundle.pins[field], pin);
        }
        assert_eq!(bundle.pins["checked_input_sha256"], CHECKED_SHA);
        bundle
    }
}

impl Case {
    pub(super) fn exported() -> Self {
        let bundle = Bundle::verified();
        let plan = Plan::parse(
            bundle.run_json.as_bytes(),
            bundle.input_json.as_bytes(),
            bundle.receipt_json.as_bytes(),
        )
        .unwrap();
        let field = |key: &str| bundle.pins[key].as_str().unwrap().to_owned();
        let pins = ManifestPins {
            run_sha256: RUN_SHA.into(),
            protocol_sha256: field("protocol_sha256"),
            exclusion_sha256: field("exclusion_sha256"),
            preregistration_sha256: PREREG_SHA.into(),
            receipt_sha256: RECEIPT_SHA.into(),
            evidence_sha256: field("evidence_sha256"),
            checker_revision: field("checker_revision"),
            code_revision: field("code_revision"),
            control_sha256: field("control_sha256"),
            input_sha256: INPUT_SHA.into(),
            checked_input_sha256: CHECKED_SHA.into(),
            open_text: Some(OpenTextPins {
                grant_sha256: bundle.pins["open_text"]["grant_sha256"].as_str().unwrap().into(),
                tokenizer_binding_sha256: bundle.pins["open_text"]["tokenizer_binding_sha256"]
                    .as_str()
                    .unwrap()
                    .into(),
            }),
        };
        let (arm_manifest, arm_spec, arm) =
            treatment(bundle.run_json.as_bytes(), Mechanism::DelayedFeedback, None, true);
        assert_eq!(bundle.staged_objects.len(), plan.input().token_shards.len());
        for (object, shard) in bundle.staged_objects.iter().zip(&plan.input().token_shards) {
            assert_eq!(&object.sha256, &shard.sha256);
            assert_eq!(object.bytes.len(), shard.bytes);
            assert_eq!(sha256(&object.bytes), shard.sha256);
        }
        Self {
            plan,
            pins,
            grant: bundle.grant_json.into_bytes(),
            grant_pin: GRANT_SHA.into(),
            positions: bundle.positions_json.into_bytes(),
            preregistration: bundle.preregistration_json.into_bytes(),
            arm_manifest,
            arm_spec,
            objects: bundle.staged_objects,
            arm,
            shape: [2, 94],
            enable_extra_operations: false,
        }
    }

    pub(super) fn small(mechanism: Mechanism, control: Option<crate::arms::Control>) -> Self {
        Self::small_with_recipe(mechanism, control, 17, true)
    }

    pub(super) fn small_with_recipe(
        mechanism: Mechanism,
        control: Option<crate::arms::Control>,
        data_seed: u64,
        stop: bool,
    ) -> Self {
        Self::small_for(mechanism, control, data_seed, stop, None)
    }

    pub(super) fn small_draft(training: TrainConfig) -> Self {
        Self::small_draft_batches(training, 1)
    }

    pub(super) fn small_draft_batches(training: TrainConfig, accumulation: usize) -> Self {
        Self::small_for(
            Mechanism::DelayedFeedback,
            None,
            17,
            true,
            Some(("literal-copy", accumulation)),
        )
        .with_draft(Some(training))
    }

    pub(super) fn small_padded_draft(training: Option<TrainConfig>) -> Self {
        // The first source's PAD is a supervised document token without the framing split.
        Self::small_for(Mechanism::DelayedFeedback, None, 17, true, None).with_draft(training)
    }

    pub(super) fn small_draft_task(training: Option<TrainConfig>, task: &str) -> Self {
        Self::small_for(Mechanism::DelayedFeedback, None, 17, true, Some((task, 1)))
            .with_draft(training)
    }

    fn small_for(
        mechanism: Mechanism,
        control: Option<crate::arms::Control>,
        data_seed: u64,
        stop: bool,
        draft_run: Option<(&str, usize)>,
    ) -> Self {
        Self::small_from(
            crate::tests::fixtures::fixture(),
            mechanism,
            control,
            data_seed,
            stop,
            draft_run,
        )
    }

    pub(super) fn small_from(
        source: Fixture,
        mechanism: Mechanism,
        control: Option<crate::arms::Control>,
        data_seed: u64,
        stop: bool,
        draft_run: Option<(&str, usize)>,
    ) -> Self {
        Self::small_with_positions(
            source,
            (mechanism, control),
            data_seed,
            stop,
            draft_run,
            |_, _| {},
        )
    }

    pub(super) fn small_with_positions(
        mut source: Fixture,
        (mechanism, control): (Mechanism, Option<crate::arms::Control>),
        data_seed: u64,
        stop: bool,
        draft_run: Option<(&str, usize)>,
        edit_position: impl Fn(usize, &mut Value),
    ) -> Self {
        source.run["seeds"]["data"] = json!(data_seed);
        if let Some((task, accumulation)) = draft_run {
            source.run["trial"]["task"] = json!(task);
            source.run["accumulation"] = json!(accumulation);
        }
        let original = source.plan().unwrap();
        let positions = serde_json::to_vec(&json!({
            "version":"princeps-pilot-positions/1",
            "input_sha256": original.run().input_sha256,
            "checked_input_sha256": source.checked_input_sha256,
            "evidence_sha256": original.run().evidence_sha256,
            "train": original.training_shards().map(|index| {
                let shard = &original.input().token_shards[index];
                let tokens = (shard.range.end - shard.range.start) / 4;
                let framing = draft_run.is_some() && index == 0;
                let mut observed = vec![true; tokens - 1];
                if framing {
                    observed[0] = false;
                }
                let segment_starts = if framing { vec![1] } else { Vec::new() };
                let mut position = json!({
                    "shard_index":index, "object_sha256":shard.sha256, "range":shard.range,
                    "tokens":tokens, "observed":observed, "segment_starts":segment_starts,
                });
                edit_position(index, &mut position);
                position
            }).collect::<Vec<_>>(),
        }))
        .unwrap();
        let preregistration = serde_json::to_vec(&json!({
            "version": "princeps-pilot-input-preregistration/1",
            "checked_input_sha256": source.checked_input_sha256,
            "positions_sha256": sha256(&positions),
            "grant_ids": original.run().grant_ids,
        }))
        .unwrap();
        source.run["preregistration_sha256"] = json!(sha256(&preregistration));
        let plan = source.plan().unwrap();
        let mut pins = source.pins();
        pins.preregistration_sha256 = sha256(&preregistration);
        let grant = source.grant_bytes();
        let grant_pin = sha256(&grant);
        let (arm_manifest, arm_spec, arm) =
            treatment(&source.run_bytes(), mechanism, control, stop);
        let shape = [plan.training_shards().count().min(2), plan.run().max_eval_positions];
        let objects = source
            .objects
            .into_iter()
            .map(|bytes| Object { sha256: sha256(&bytes), bytes })
            .collect();
        Self {
            plan,
            pins,
            grant,
            grant_pin,
            positions,
            preregistration,
            arm_manifest,
            arm_spec,
            objects,
            arm,
            shape,
            enable_extra_operations: true,
        }
    }

    pub(super) fn with_draft(mut self, training: Option<TrainConfig>) -> Self {
        self.arm = ArmId::FixedSharedMiddle;
        self.arm_manifest = serde_json::to_vec(&json!({
            "version": 1,
            "baseline_sha256": self.pins.run_sha256,
            "switches": {},
            "controls": {}
        }))
        .unwrap();
        self.arm_spec =
            serde_json::to_vec(&DraftSelection { draft_version: 1, training, head_seed: 19 })
                .unwrap();
        self
    }

    pub(super) fn inputs(&self) -> SelectedInputs<'_> {
        SelectedInputs {
            selector: D4,
            arm_manifest: &self.arm_manifest,
            arm_spec: &self.arm_spec,
            preregistration: &self.preregistration,
            positions: &self.positions,
        }
    }

    pub(super) fn selected_plan(&self) -> Plan {
        self.plan.with_selection(self.inputs()).unwrap()
    }

    pub(super) fn grant(&self) -> TrustedGrant<'_> {
        TrustedGrant { bytes: &self.grant, expected_sha256: &self.grant_pin }
    }

    pub(super) fn authority<'a>(&'a self, grants: &'a [TrustedGrant<'a>]) -> Authority<'a> {
        Authority { grants, pins: &self.pins, now_unix: 10 }
    }

    pub(super) fn issuer(&self) -> Arc<AuthorityFixture> {
        self.issuer_with_host_ceiling(u64::MAX)
    }

    pub(super) fn issuer_with_host_ceiling(&self, host_bytes: u64) -> Arc<AuthorityFixture> {
        let extra = u64::from(self.enable_extra_operations);
        self.issuer_for(
            host_bytes,
            ScheduleLimits {
                resumes: 1,
                stages: 2,
                captures: extra,
                evaluations: extra,
                exports: extra,
                failed_steps: 2,
            },
            true,
        )
    }

    pub(super) fn issuer_for(
        &self,
        host_bytes: u64,
        schedule: ScheduleLimits,
        include_resume: bool,
    ) -> Arc<AuthorityFixture> {
        // The expected configuration is assembled from the issuer's reviewed fixture
        // and exact pins, before it receives any candidate structure or invocation.
        let selection = SelectionBinding {
            version: 1,
            selector: D4.into(),
            run_sha256: self.pins.run_sha256.clone(),
            input_sha256: self.pins.input_sha256.clone(),
            evidence_sha256: self.pins.evidence_sha256.clone(),
            receipt_sha256: self.pins.receipt_sha256.clone(),
            checked_input_sha256: self.pins.checked_input_sha256.clone(),
            preregistration_sha256: self.pins.preregistration_sha256.clone(),
            positions_sha256: sha256(&self.positions),
            arm_manifest_sha256: sha256(&self.arm_manifest),
            arm_spec_sha256: sha256(&self.arm_spec),
            dense_arm: self.arm,
            work_revision: "cursus-selected-arm-macs-v1".into(),
        };
        let digest = canonical(&selection).unwrap();
        let run = self.plan.run();
        let [batch, tokens] = self.shape;
        let reference = Reference {
            version: 1,
            protocol_revision: run.protocol_revision.clone(),
            protocol_sha256: run.protocol_sha256.clone(),
            code_revision: run.code_revision.clone(),
            driver: driver(),
            control_sha256: run.control_sha256.clone(),
            arm_sha256: canonical(&(run.arm(self.arm), digest)).unwrap(),
            schedule_sha256: canonical(&(
                run.schedule,
                run.accumulation,
                run.optimizer,
                run.precision,
                run.max_eval_positions,
                run.max_decode_tokens,
            ))
            .unwrap(),
            work_revision: "cursus-selected-arm-macs-v1".into(),
            seeds_sha256: canonical(&run.seeds).unwrap(),
            case_sha256: canonical(&run.trial).unwrap(),
            input_sha256: self.pins.input_sha256.clone(),
            evidence_sha256: self.pins.evidence_sha256.clone(),
            receipt_sha256: self.pins.receipt_sha256.clone(),
            route: FitRoute::Train,
            backend: Backend::Cpu,
            batch,
            tokens,
            resume: false,
            workload_sha256: canonical(&Workload::Dense).unwrap(),
            trial_step: None,
        };
        let mut cases = vec![reference.clone()];
        if include_resume {
            cases.push(Reference { resume: true, ..reference });
        }
        let references = serde_json::to_vec(&ReferenceSet { version: 1, cases }).unwrap();
        let approval = SelectedApproval {
            selection,
            grants_sha256: canonical(&[self.grant_pin.as_str()]).unwrap(),
            references_sha256: sha256(&references),
        };
        let sim = monitor();
        let mut expected = policy(&sim, references, Workload::Dense);
        expected.ceiling.host = expected.ceiling.host.min(host_bytes);
        let mut telemetry = sim.edit(|events| events.live.clone());
        telemetry.observed_unix = 10;
        let fit = Configuration {
            references: expected.references,
            driver: expected.driver,
            workload: Workload::Dense,
            reserve: expected.reserve,
            ceiling: expected.ceiling,
            window: expected.window,
            schedule,
            savings: vec![],
            enabled: vec![],
        };
        AuthorityFixture::selected(json!(SelectedConfiguration { fit, approval }), telemetry)
    }

    pub(super) fn launch(
        &self,
        auth: &Authority<'_>,
        fit: &VerifiedFit,
        path: &Path,
        resume: bool,
    ) -> Result<Trainer> {
        let io = RunIo { checkpoint: path, observe: &mut no_cost };
        if resume {
            Trainer::resume_selected_cpu(&self.plan, self.inputs(), auth, fit, io, |_| Ok(()))
        } else {
            Trainer::start_selected_cpu(&self.plan, self.inputs(), auth, fit, io, |_| Ok(()))
        }
    }

    pub(super) fn stage(
        &self,
        trainer: &mut Trainer,
        auth: &Authority<'_>,
        purpose: Purpose,
    ) -> Result<StagedShards> {
        trainer.stage(
            auth,
            purpose,
            |digest, size| {
                let object = self.objects.iter().find(|object| object.sha256 == digest).unwrap();
                assert_eq!(object.bytes.len(), size);
                Ok(Cursor::new(&object.bytes))
            },
            &mut no_cost,
        )
    }
}

pub(super) fn connect(authority: &Arc<AuthorityFixture>) -> Result<VerifiedFit> {
    connect_selected_pinned(D4, authority.clone(), authority.anchor())
}

fn treatment(
    run: &[u8],
    mechanism: Mechanism,
    control: Option<crate::arms::Control>,
    stop: bool,
) -> (Vec<u8>, Vec<u8>, ArmId) {
    let sidecar = serde_json::to_vec(&json!({
        "version": 1, "baseline_sha256": sha256(run),
        "switches": {"adaptive_halting":true,"delayed_feedback":true,"one_correction":true,"depth_mixing":true},
        "controls": {
            "adaptive_halting":["fixed_shared_middle","work_matched_fixed_depth"],
            "delayed_feedback":["zero_injection","norm_matched_shallow","compute_and_discard"],
            "one_correction":["zero_injection","norm_matched_shallow","compute_and_discard"],
            "depth_mixing":["identity","earlier_input_weights","compute_and_discard"]
        }
    })).unwrap();
    let manifest = ArmManifest::parse(run, Some(&sidecar)).unwrap();
    let arm = manifest.baseline_arm(mechanism, control).unwrap();
    let options = match mechanism {
        Mechanism::AdaptiveHalting => ArmOptions::AdaptiveHalting {
            policy: Box::new(crate::arms::tests::policy(&manifest, stop)),
            matched_depth: (control == Some(crate::arms::Control::WorkMatchedFixedDepth))
                .then_some(1),
        },
        Mechanism::DelayedFeedback => ArmOptions::DelayedFeedback { bottleneck: 2 },
        Mechanism::OneCorrection => ArmOptions::OneCorrection { bottleneck: 2 },
        Mechanism::DepthMixing => ArmOptions::DepthMixing,
    };
    let sidecar = if let ArmOptions::AdaptiveHalting { policy, .. } = &options {
        manifest.pin_halting_policy(policy).unwrap()
    } else {
        sidecar
    };
    let spec = serde_json::to_vec(&ArmSpec { options, control }).unwrap();
    (sidecar, spec, arm)
}
