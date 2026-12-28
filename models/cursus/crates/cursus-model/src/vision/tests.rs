use std::collections::BTreeMap;
use std::io::{Error, ErrorKind};

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};

use crate::looped::{LoopConfig, LoopLm, MiddleWeights};

use super::admission::{BenchmarkExposure, ComponentSource, Redistribution, TeacherExposure};
use super::*;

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
        let config = LoopConfig {
            vocab: 256,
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
        let checkpoint = LoopLm::new(config.clone(), &device)
            .unwrap()
            .map(&mut FixedWeights { device: &device, offset: 0 })
            .save_weights()
            .unwrap();
        let encoder_width = if route == RouteKind::Native { 8 } else { 3 };
        let encoder = projection_bytes(encoder_width, 3);
        let mut blobs = BTreeMap::from([
            (Component::Reasoner, checkpoint.tensors),
            (Component::Tokenizer, br#"{"version":1,"byte_offset":0}"#.to_vec()),
            (Component::Encoder, encoder),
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
                        known_limits: "Initialized exercise only".to_owned(),
                        kind: SourceKind::Initialized,
                        teacher: TeacherExposure::Initialized,
                        benchmark: BenchmarkExposure::Initialized,
                        claims_teacher_free: false,
                        stage: Stage::Correctness,
                        byte_count: bytes.len(),
                        sha256: digest(bytes),
                    },
                )
            })
            .collect();
        let manifest = RouteManifest {
            version: 1,
            route,
            stage: Stage::Correctness,
            reasoner: config,
            encoder_width,
            components,
            preprocess: Preprocess { width: 2, height: 1, patch: 1 },
            layout: Layout { image_start: 1, max_positions: 8, max_batch: 2 },
            external_reasoning: false,
        };
        Self { manifest, blobs }
    }

    fn signed(&self) -> (Vec<u8>, Approval) {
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
            max_host_bytes: 4 * 1024 * 1024,
        };
        (bytes, approval)
    }

    pub(super) fn load(&self) -> AdmittedRoute {
        let (manifest, approval) = self.signed();
        admit(&manifest, &approval, &Device::flex(), |role, _| Ok(self.blobs[&role].clone()))
            .unwrap()
    }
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

fn logits(result: &Observation) -> Vec<f32> {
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
        assert_eq!(&original[..256], &swapped[..256]);
        assert_ne!(&original[3 * 256..], &swapped[3 * 256..]);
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
