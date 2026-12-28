use std::collections::BTreeMap;
use std::io::{Error, ErrorKind};

use burn::module::{Module, ModuleMapper, Param};
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::{Device, Tensor, TensorData};

use crate::looped::{LOOP_WEIGHTS_VERSION, LoopConfig, LoopLm, MiddleWeights};

use super::*;

const VOCAB: usize = 259;
pub(super) const MACHINE_HOST_BYTES: usize = 32 * 1024 * 1024;

struct FixedWeights<'a> {
    device: &'a Device,
    offset: usize,
}

impl ModuleMapper for FixedWeights<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.shape().dims::<D>();
        let start = self.offset;
        self.offset += shape.into_iter().product::<usize>();
        let data: Vec<_> = (start..self.offset)
            .map(|index| {
                let value = (index as f32 * 0.139).sin();
                if D == 1 { 1.0 + value * 0.15 } else { value * 0.12 }
            })
            .collect();
        let tensor = Tensor::from_data(TensorData::new(data, shape), self.device);
        Param::initialized(param.id, tensor)
    }
}

pub(super) struct Fixture {
    manifest: RouteManifest,
    blobs: BTreeMap<Component, Vec<u8>>,
}

impl Fixture {
    pub(super) fn new(route: RouteKind) -> Self {
        Self::in_stage(route, Stage::Correctness)
    }

    pub(super) fn in_stage(route: RouteKind, stage: Stage) -> Self {
        let (tokenizer, tokenizer_bytes, vocab) = if stage == Stage::PretrainedControl {
            native_tokenizer()
        } else {
            let spec = TokenizerSpec {
                format: TokenizerFormat::FixtureBytesV1,
                pad_id: 258,
                special_ids: BTreeMap::from([
                    ("bos".into(), 256),
                    ("eos".into(), 257),
                    ("pad".into(), 258),
                ]),
            };
            let json = serde_json::json!({ "version": 1, "spec": &spec });
            (spec, serde_json::to_vec(&json).unwrap(), VOCAB)
        };
        let config = LoopConfig {
            vocab,
            width: 8,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            ff: 12,
            middle_passes: 1,
            middle_weights: MiddleWeights::Shared,
            window: None,
            rope_base: 10_000.0,
            rope_scale: 1.0,
            norm_eps: 1e-5,
        };
        let device = Device::flex();
        let model = LoopLm::new(config.clone(), &device)
            .unwrap()
            .map(&mut FixedWeights { device: &device, offset: 0 });
        let mut store = SafetensorsStore::from_bytes(None)
            .metadata("cursus_format", format!("cursus-loop-v{LOOP_WEIGHTS_VERSION}"))
            .metadata("cursus_config", serde_json::to_string(&config).unwrap());
        model.save_into(&mut store).unwrap();
        let encoder_width = if route == RouteKind::Native { 8 } else { 3 };
        let mut blobs = BTreeMap::from([
            (Component::Reasoner, store.get_bytes().unwrap()),
            (Component::Tokenizer, tokenizer_bytes),
            (Component::Encoder, projection_bytes(encoder_width, 3)),
        ]);
        if route == RouteKind::Adapter {
            blobs.insert(Component::Adapter, projection_bytes(8, encoder_width));
        }
        let components = blobs
            .iter()
            .map(|(&role, bytes)| {
                (
                    role,
                    ComponentSource {
                        source: "original RGB CPU fixture".into(),
                        revision: "a".repeat(40),
                        license: "CC0-1.0".to_owned(),
                        local_use: true,
                        redistribution: Redistribution::Permitted,
                        provenance: "Synthetic fixture".to_owned(),
                        known_limits:
                            "Synthetic bytes for the named test stage; no training result"
                                .to_owned(),
                        kind: if stage == Stage::Correctness {
                            SourceKind::Initialized
                        } else {
                            SourceKind::Pretrained
                        },
                        teacher: if stage == Stage::Correctness {
                            TeacherExposure::Initialized
                        } else {
                            TeacherExposure::Unknown
                        },
                        benchmark: if stage == Stage::Correctness {
                            BenchmarkExposure::Initialized
                        } else {
                            BenchmarkExposure::Unknown
                        },
                        claims_teacher_free: false,
                        stage,
                        byte_count: bytes.len(),
                        sha256: digest(bytes),
                    },
                )
            })
            .collect();
        let manifest = RouteManifest {
            version: 1,
            route,
            stage,
            reasoner: config,
            encoder_width,
            tokenizer,
            components,
            preprocess: Preprocess { width: 2, height: 1, patch: 1 },
            layout: Layout { image_start: 1, max_positions: 8, max_batch: 2 },
            external_reasoning: false,
        };
        Self { manifest, blobs }
    }

    pub(super) fn signed(&self) -> (Vec<u8>, Approval) {
        let bytes = serde_json::to_vec(&self.manifest).unwrap();
        let components = self
            .manifest
            .components
            .iter()
            .map(|(&role, spec)| (role, digest(&serde_json::to_vec(spec).unwrap())))
            .collect();
        let approval = Approval {
            manifest: digest(&bytes),
            components,
            stage: self.manifest.stage,
            max_host_bytes: MACHINE_HOST_BYTES,
        };
        (bytes, approval)
    }

    pub(super) fn for_panel(kind: RouteKind) -> Self {
        Self::for_panel_in_stage(kind, Stage::Correctness)
    }

    pub(super) fn for_panel_in_stage(kind: RouteKind, stage: Stage) -> Self {
        let mut fixture = Self::in_stage(kind, stage);
        fixture.manifest.layout.max_positions = 128;
        fixture
    }

    pub(super) fn registration_with_ceiling(
        &self,
        max_host_bytes: usize,
    ) -> Result<RegisteredRoute, VisionError> {
        let (bytes, mut approval) = self.signed();
        approval.max_host_bytes = max_host_bytes;
        RegisteredRoute::open(&bytes, &approval)
    }

    pub(super) fn registration(&self) -> RegisteredRoute {
        let (bytes, approval) = self.signed();
        RegisteredRoute::open(&bytes, &approval).unwrap()
    }

    fn replace(&mut self, role: Component, bytes: Vec<u8>) {
        let source = self.manifest.components.get_mut(&role).unwrap();
        source.byte_count = bytes.len();
        source.sha256 = digest(&bytes);
        self.blobs.insert(role, bytes);
    }

    pub(super) fn load(&self) -> AdmittedRoute {
        let (manifest, approval) = self.signed();
        admit(&manifest, &approval, &Device::flex(), |role, _| Ok(self.blobs[&role].clone()))
            .unwrap()
    }
}

fn native_tokenizer() -> (TokenizerSpec, Vec<u8>, usize) {
    let mut vocab: BTreeMap<String, usize> = super::admission::byte_symbols()
        .into_iter()
        .map(|(symbol, byte)| (symbol.to_string(), usize::from(byte)))
        .collect();
    vocab.insert("AB".into(), 256);
    let special_ids: BTreeMap<String, usize> =
        BTreeMap::from([("<|bos|>".into(), 257), ("<|eos|>".into(), 258), ("<|pad|>".into(), 259)]);
    vocab.extend(special_ids.iter().map(|(token, &id)| (token.clone(), id)));
    let count = vocab.len();
    let added: Vec<_> = special_ids
        .iter()
        .map(|(token, id)| {
            serde_json::json!({
                "id": id, "content": token, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": true,
            })
        })
        .collect();
    let byte_level = serde_json::json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true,
    });
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": {
            "strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null,
            "pad_id": 259, "pad_type_id": 0, "pad_token": "<|pad|>"
        },
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": &byte_level,
        "post_processor": null,
        "decoder": &byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocab, "merges": [["A", "B"]]
        }
    });
    (
        TokenizerSpec { format: TokenizerFormat::NativeByteBpeV1, pad_id: 259, special_ids },
        serde_json::to_vec(&json).unwrap(),
        count,
    )
}

fn projection_bytes(outputs: usize, inputs: usize) -> Vec<u8> {
    (0..outputs)
        .flat_map(|output| {
            (0..inputs).flat_map(move |input| {
                let value = if output % inputs == input { (output + 1) as f32 } else { 0.0 };
                value.to_le_bytes()
            })
        })
        .collect()
}

const RED_GREEN: &[u8] = &[255, 0, 0, 0, 255, 0];
const GREEN_RED: &[u8] = &[0, 255, 0, 255, 0, 0];
const BLANK: &[u8] = &[0; 6];
const SLOTS: &[Slot] = &[Slot::Text(65), Slot::Region(0), Slot::Region(1), Slot::Text(66)];
const TEXT: &[Slot] = &[Slot::Text(65), Slot::Text(66)];

fn image(id: u64, rgb: &[u8]) -> Request<'_> {
    Request { id, slots: SLOTS, input: Input::Image { rgb, cache: None } }
}

pub(super) fn logits(result: &Observation) -> Vec<f32> {
    result.output.logits.clone().into_data().convert::<f32>().try_into_vec().unwrap()
}

#[test]
fn each_route_changes_only_the_visible_causal_suffix_and_preserves_its_text_control() {
    for kind in [RouteKind::Native, RouteKind::Adapter] {
        let route = Fixture::new(kind).load();
        let batch = route.batch();
        let pair = batch.execute(&[image(0, RED_GREEN), image(1, GREEN_RED)]).unwrap();
        let original = logits(&pair[0]);
        let swapped = logits(&pair[1]);
        assert_eq!(&original[..VOCAB], &swapped[..VOCAB]);
        assert_ne!(&original[3 * VOCAB..], &swapped[3 * VOCAB..]);
        assert_eq!(pair[0].image_tokens, 2);
        let blank = batch.execute(&[image(0, BLANK)]).unwrap();
        assert_ne!(logits(&blank[0]), original);

        let request = Request { id: 2, slots: TEXT, input: Input::Text };
        let text = batch.execute(&[request]).unwrap();
        let direct = route.reasoner.forward(&[65, 66]).unwrap();
        let expected: Vec<f32> = direct.logits.into_data().convert::<f32>().try_into_vec().unwrap();
        assert_eq!(logits(&text[0]), expected);
        assert_eq!(text[0].image_tokens, 0);
        assert!(text[0].cache.is_none());
        assert_eq!(route.encode("AB").unwrap(), [65, 66]);
        assert_eq!(logits(&batch.execute(&[image(1, GREEN_RED)]).unwrap()[0]), swapped);
    }
}

#[test]
fn source_and_external_service_denials_happen_before_a_reader_can_open() {
    let mut fixture = Fixture::new(RouteKind::Adapter);
    let (manifest, mut approval) = fixture.signed();
    approval.components.remove(&Component::Adapter);
    assert!(matches!(
        admit(&manifest, &approval, &Device::flex(), |_, _| panic!("unapproved reader call")),
        Err(VisionError::Denied(_))
    ));
    fixture.manifest.external_reasoning = true;
    let (manifest, approval) = fixture.signed();
    assert!(matches!(
        admit(&manifest, &approval, &Device::flex(), |_, _| panic!("external path called")),
        Err(VisionError::Denied(_))
    ));
    fixture.manifest.external_reasoning = false;
    fixture.manifest.components.get_mut(&Component::Adapter).unwrap().teacher =
        TeacherExposure::KnownDistilled;
    let (manifest, approval) = fixture.signed();
    assert!(matches!(
        admit(&manifest, &approval, &Device::flex(), |_, _| panic!("distilled source opened")),
        Err(VisionError::Denied(_))
    ));
}

#[test]
fn missing_bytes_and_shape_or_identity_failures_are_distinct() {
    let mut fixture = Fixture::new(RouteKind::Native);
    let (manifest, approval) = fixture.signed();
    let unavailable =
        admit(&manifest, &approval, &Device::flex(), |_, _| Err(Error::from(ErrorKind::NotFound)));
    assert!(matches!(unavailable, Err(VisionError::Unavailable(_))));
    let swapped = admit(&manifest, &approval, &Device::flex(), |role, _| {
        let mut bytes = fixture.blobs[&role].clone();
        bytes[0] ^= 1;
        Ok(bytes)
    });
    assert!(matches!(swapped, Err(VisionError::Denied(_))));
    fixture.manifest.encoder_width = 7;
    let (manifest, approval) = fixture.signed();
    assert!(matches!(
        admit(&manifest, &approval, &Device::flex(), |_, _| panic!("incompatible route opened")),
        Err(VisionError::Incompatible(_))
    ));
}

#[test]
fn positions_and_cache_lineage_are_checked_for_every_member_before_execution() {
    let fixture = Fixture::new(RouteKind::Native);
    let route = fixture.load();
    let batch = route.batch();
    let baseline = batch.execute(&[image(0, RED_GREEN)]).unwrap();
    let cache = baseline[0].cache.as_ref().unwrap();
    let cached =
        |id, rgb| Request { id, slots: SLOTS, input: Input::Image { rgb, cache: Some(cache) } };
    assert_eq!(logits(&batch.execute(&[cached(0, RED_GREEN)]).unwrap()[0]), logits(&baseline[0]));
    assert!(matches!(batch.execute(&[cached(0, GREEN_RED)]), Err(VisionError::Cache)));
    assert!(matches!(batch.execute(&[cached(1, RED_GREEN)]), Err(VisionError::Cache)));
    assert!(matches!(route.batch().execute(&[cached(0, RED_GREEN)]), Err(VisionError::Cache)));
    assert!(matches!(
        fixture.load().batch().execute(&[cached(0, RED_GREEN)]),
        Err(VisionError::Cache)
    ));
    let wrong_slots = &[Slot::Text(65), Slot::Region(1), Slot::Region(0), Slot::Text(66)];
    let wrong = Request { slots: wrong_slots, ..image(1, RED_GREEN) };
    assert!(matches!(batch.execute(&[cached(0, RED_GREEN), wrong]), Err(VisionError::Bounds)));
    let overflow = [Slot::Text(65); 9];
    let too_long = Request { id: 1, slots: &overflow, input: Input::Text };
    assert!(matches!(batch.execute(&[too_long]), Err(VisionError::Bounds)));
    assert_eq!(logits(&batch.execute(&[cached(0, RED_GREEN)]).unwrap()[0]), logits(&baseline[0]));
}

#[test]
fn stage_machine_ceiling_and_declared_component_substitutions_are_checked_before_reads() {
    let mut fixture = Fixture::new(RouteKind::Adapter);
    let (manifest, mut approval) = fixture.signed();
    approval.max_host_bytes = 1;
    assert!(matches!(
        admit(&manifest, &approval, &Device::flex(), |_, _| panic!("over-budget read")),
        Err(VisionError::Bounds)
    ));

    let (_, approval) = fixture.signed();
    fixture.manifest.components.get_mut(&Component::Adapter).unwrap().revision = "b".repeat(40);
    let (substituted, mut substitution_approval) = fixture.signed();
    substitution_approval.components = approval.components;
    assert!(matches!(
        admit(&substituted, &substitution_approval, &Device::flex(), |_, _| panic!(
            "substituted source read"
        )),
        Err(VisionError::Denied(_))
    ));

    fixture.manifest.stage = Stage::PretrainedControl;
    for component in fixture.manifest.components.values_mut() {
        component.stage = Stage::PretrainedControl;
    }
    let (manifest, approval) = fixture.signed();
    assert!(matches!(
        admit(&manifest, &approval, &Device::flex(), |_, _| panic!("initialized control read")),
        Err(VisionError::Denied(_))
    ));
}

#[test]
fn changing_adapter_bytes_with_the_same_shape_changes_served_identity_and_refuses_old_rows() {
    let mut fixture = Fixture::new(RouteKind::Adapter);
    let initial = fixture.load();
    let initial_batch = initial.batch();
    let observed = initial_batch.execute(&[image(0, RED_GREEN)]).unwrap();
    let cache = observed[0].cache.as_ref().unwrap();
    let replacement = fixture.blobs.get_mut(&Component::Adapter).unwrap();
    replacement[..4].copy_from_slice(&2.0_f32.to_le_bytes());
    fixture.manifest.components.get_mut(&Component::Adapter).unwrap().sha256 = digest(replacement);
    let revised = fixture.load();
    let revised_batch = revised.batch();
    assert_ne!(initial.identity(), revised.identity());
    let request =
        Request { id: 0, slots: SLOTS, input: Input::Image { rgb: RED_GREEN, cache: Some(cache) } };
    assert!(matches!(revised_batch.execute(&[request]), Err(VisionError::Cache)));
    let replacement_output = revised_batch.execute(&[image(0, RED_GREEN)]).unwrap();
    assert_ne!(logits(&observed[0]), logits(&replacement_output[0]));
}

fn try_load(fixture: &Fixture) -> Result<AdmittedRoute, VisionError> {
    let (manifest, approval) = fixture.signed();
    admit(&manifest, &approval, &Device::flex(), |role, _| Ok(fixture.blobs[&role].clone()))
}

#[test]
fn each_route_checks_stored_depth_rope_inventory_and_tokenizer_descriptor() {
    for kind in [RouteKind::Native, RouteKind::Adapter] {
        let mut fixture = Fixture::new(kind);
        assert!(try_load(&fixture).is_ok());
        fixture.manifest.reasoner.middle_passes += 1;
        assert!(matches!(
            try_load(&fixture),
            Err(VisionError::Incompatible("stored decoder configuration"))
        ));
        fixture.manifest.reasoner.middle_passes -= 1;
        fixture.manifest.reasoner.rope_scale = 2.0;
        assert!(matches!(
            try_load(&fixture),
            Err(VisionError::Incompatible("stored decoder configuration"))
        ));
        fixture.manifest.reasoner.rope_scale = 1.0;

        let original = fixture.blobs[&Component::Reasoner].clone();
        let length = u64::from_le_bytes(*original.first_chunk::<8>().unwrap()) as usize;
        let mut header: serde_json::Value =
            serde_json::from_slice(&original[8..8 + length]).unwrap();
        let object = header.as_object_mut().unwrap();
        let entry = object.remove("lead.n1.gamma").unwrap();
        object.insert("lead.x1.gamma".into(), entry);
        let header = serde_json::to_vec(&header).unwrap();
        let mut altered = (header.len() as u64).to_le_bytes().to_vec();
        altered.extend_from_slice(&header);
        altered.extend_from_slice(&original[8 + length..]);
        fixture.replace(Component::Reasoner, altered);
        assert!(matches!(try_load(&fixture), Err(VisionError::Incompatible("native tensor name"))));
        fixture.replace(Component::Reasoner, original);

        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&fixture.blobs[&Component::Tokenizer]).unwrap();
        tokenizer["spec"]["pad_id"] = 257.into();
        fixture.replace(Component::Tokenizer, serde_json::to_vec(&tokenizer).unwrap());
        assert!(matches!(
            try_load(&fixture),
            Err(VisionError::Incompatible("fixture tokenizer descriptor"))
        ));
    }
    let route = Fixture::new(RouteKind::Native).load();
    let padding = [Slot::Text(258)];
    let request = Request { id: 0, slots: &padding, input: Input::Text };
    assert!(matches!(route.batch().execute(&[request]), Err(VisionError::Bounds)));
}

#[test]
fn reader_observes_only_exact_local_roles_and_stops_on_missing_or_substituted_bytes() {
    for kind in [RouteKind::Native, RouteKind::Adapter] {
        let mut fixture = Fixture::new(kind);
        let roles: Vec<_> = fixture.blobs.keys().copied().collect();
        let (manifest, approval) = fixture.signed();
        let mut reads = Vec::new();
        let route = admit(&manifest, &approval, &Device::flex(), |role, byte_count| {
            reads.push(role);
            assert_eq!(fixture.blobs[&role].len(), byte_count);
            Ok(fixture.blobs[&role].clone())
        });
        assert!(route.is_ok());
        assert_eq!(reads, roles);

        for (index, &case) in roles.iter().enumerate() {
            reads.clear();
            let result = admit(&manifest, &approval, &Device::flex(), |role, _| {
                reads.push(role);
                if role == case {
                    return Err(Error::from(ErrorKind::NotFound));
                }
                Ok(fixture.blobs[&role].clone())
            });
            assert!(matches!(result, Err(VisionError::Unavailable(role)) if role == case));
            assert_eq!(reads, roles[..=index]);
            reads.clear();
            let result = admit(&manifest, &approval, &Device::flex(), |role, _| {
                reads.push(role);
                let mut bytes = fixture.blobs[&role].clone();
                if role == case {
                    let last = bytes.len() - 1;
                    bytes[last] ^= 1;
                }
                Ok(bytes)
            });
            assert!(matches!(result, Err(VisionError::Denied("component byte identity"))));
            assert_eq!(reads, roles[..=index]);
        }

        fixture.manifest.stage = Stage::PretrainedControl;
        fixture.manifest.encoder_width = usize::MAX;
        for source in fixture.manifest.components.values_mut() {
            source.stage = Stage::PretrainedControl;
            source.kind = SourceKind::Pretrained;
            source.teacher = TeacherExposure::Unknown;
            source.benchmark = BenchmarkExposure::Unknown;
        }
        let (manifest, approval) = fixture.signed();
        assert!(matches!(
            admit(&manifest, &approval, &Device::flex(), |_, _| panic!(
                "unsupported pretrained format opened"
            )),
            Err(VisionError::Unavailable(Component::Tokenizer))
        ));
    }
}

#[test]
fn approved_native_bpe_and_f32_checkpoint_execute_each_nonfixture_route_contract() {
    for kind in [RouteKind::Native, RouteKind::Adapter] {
        // Synthetic bytes exercise a test-authorized inherited-source declaration.
        // The grant and the data stay local to this unit test.
        let mut fixture = Fixture::in_stage(kind, Stage::PretrainedControl);
        let route = fixture.load();
        assert_eq!(route.manifest().stage, Stage::PretrainedControl);
        assert_eq!(route.encode("ABCé").unwrap(), [256, 67, 195, 169]);
        let literal_special = route.encode("<|pad|>").unwrap();
        assert_eq!(literal_special, [60, 124, 112, 97, 100, 124, 62]);
        let text_slots: Vec<_> = route.encode("AB").unwrap().into_iter().map(Slot::Text).collect();
        let text = Request { id: 6, slots: &text_slots, input: Input::Text };
        let observed = route.batch().execute(&[image(0, RED_GREEN), text]).unwrap();
        assert_eq!(observed[0].image_tokens, 2);
        assert_eq!(observed[1].image_tokens, 0);
        let direct = route.reasoner.forward(&[256]).unwrap();
        assert_eq!(
            logits(&observed[1]),
            direct.logits.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
        );

        fixture.manifest.reasoner.middle_passes += 1;
        assert!(matches!(
            try_load(&fixture),
            Err(VisionError::Incompatible("stored decoder configuration"))
        ));
        fixture.manifest.reasoner.middle_passes -= 1;

        let original = fixture.blobs[&Component::Tokenizer].clone();
        let mut bad: serde_json::Value = serde_json::from_slice(&original).unwrap();
        bad["padding"]["pad_id"] = 258.into();
        fixture.replace(Component::Tokenizer, serde_json::to_vec(&bad).unwrap());
        assert!(matches!(
            try_load(&fixture),
            Err(VisionError::Incompatible("native padding descriptor"))
        ));
        fixture.replace(Component::Tokenizer, original);
        fixture.manifest.tokenizer.special_ids.insert("<|bos|>".into(), 258);
        fixture.manifest.tokenizer.special_ids.insert("<|eos|>".into(), 257);
        assert!(matches!(
            try_load(&fixture),
            Err(VisionError::Incompatible("native special or pad inventory"))
        ));
    }
}

#[test]
fn unknown_tokenizer_format_and_unapproved_native_route_never_open_a_component() {
    let fixture = Fixture::in_stage(RouteKind::Native, Stage::PretrainedControl);
    let (bytes, mut approval) = fixture.signed();
    let mut unavailable: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    unavailable["tokenizer"]["format"] = "unknown_v2".into();
    let unavailable = serde_json::to_vec(&unavailable).unwrap();
    approval.manifest = digest(&unavailable);
    assert!(matches!(
        admit(&unavailable, &approval, &Device::flex(), |_, _| panic!(
            "unknown tokenizer made a read"
        )),
        Err(VisionError::Unavailable(Component::Tokenizer))
    ));
    approval.components.remove(&Component::Reasoner);
    assert!(matches!(
        admit(&unavailable, &approval, &Device::flex(), |_, _| panic!(
            "unapproved route made a read"
        )),
        Err(VisionError::Denied(_))
    ));
}

#[test]
fn native_bpe_replacement_has_no_cache_and_charges_its_transient_load() {
    use tokenizers::models::ModelWrapper;

    for kind in [RouteKind::Native, RouteKind::Adapter] {
        let fixture = Fixture::in_stage(kind, Stage::PretrainedControl);
        let (manifest, mut approval) = fixture.signed();
        let old_near_limit = 256 * 1024;
        approval.max_host_bytes = old_near_limit;
        assert!(matches!(RegisteredRoute::open(&manifest, &approval), Err(VisionError::Bounds)));
        assert!(matches!(
            admit(&manifest, &approval, &Device::flex(), |_, _| panic!(
                "over-budget tokenizer opened"
            )),
            Err(VisionError::Bounds)
        ));

        let route = fixture.load();
        let exact = route.estimated_host_bytes();
        assert!(exact > old_near_limit);
        approval.max_host_bytes = exact - 1;
        assert!(matches!(
            admit(&manifest, &approval, &Device::flex(), |_, _| panic!(
                "near-limit tokenizer opened"
            )),
            Err(VisionError::Bounds)
        ));
        approval.max_host_bytes = exact;
        assert!(RegisteredRoute::open(&manifest, &approval).is_ok());
        let fitted =
            admit(
                &manifest,
                &approval,
                &Device::flex(),
                |role, _| Ok(fixture.blobs[&role].clone()),
            )
            .unwrap();

        let stock =
            tokenizers::Tokenizer::from_bytes(&fixture.blobs[&Component::Tokenizer]).unwrap();
        let ModelWrapper::BPE(stock_model) = stock.get_model() else {
            panic!("expected native BPE")
        };
        let model = fitted.tokenizer.native_bpe();
        // Serialization omits the cache. The locked BPE equality includes the option
        // discriminant, so equal serialized models differ only if one has no cache.
        assert_eq!(
            serde_json::to_value(model).unwrap(),
            serde_json::to_value(stock_model).unwrap()
        );
        assert_ne!(model, stock_model);
        for _ in 0..2 {
            assert_eq!(fitted.encode("ABCé").unwrap(), [256, 67, 195, 169]);
            assert_eq!(fitted.encode("AB").unwrap(), [256]);
            assert_ne!(model, stock_model);
        }
    }
}

#[test]
fn legacy_bpe_merges_preserve_literal_ids_and_reject_malformed_entries() {
    let mut fixture = Fixture::in_stage(RouteKind::Native, Stage::PretrainedControl);
    let pairs = fixture.load();
    let mut document: serde_json::Value =
        serde_json::from_slice(&fixture.blobs[&Component::Tokenizer]).unwrap();
    assert_eq!(document["model"]["merges"], serde_json::json!([["A", "B"]]));

    document["model"]["merges"] = serde_json::json!(["#version: 0.2", "A B"]);
    fixture.replace(Component::Tokenizer, serde_json::to_vec(&document).unwrap());
    let legacy = fixture.load();
    let literal = "ABé";
    let expected = [256, 195, 169];
    assert_eq!(pairs.encode(literal).unwrap(), expected);
    assert_eq!(legacy.encode(literal).unwrap(), expected);
    assert_eq!(legacy.tokenizer.native_bpe(), pairs.tokenizer.native_bpe());

    document["model"]["merges"] = serde_json::json!(["#version: 0.2", "A B C"]);
    fixture.replace(Component::Tokenizer, serde_json::to_vec(&document).unwrap());
    assert!(matches!(try_load(&fixture), Err(VisionError::Incompatible("native tokenizer JSON"))));
}
