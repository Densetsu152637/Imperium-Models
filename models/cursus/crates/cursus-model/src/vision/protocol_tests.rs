use serde::Deserialize;
use serde_json::{Value, json};

use super::tests::{Fixture, MACHINE_HOST_BYTES, logits};
use super::*;

const MANIFEST: &str =
    include_str!("../../../../../../experiments/princeps-vision/panel-synthetic-v1.json");
const PROBES: &str =
    include_str!("../../../../../../experiments/princeps-vision/probes-synthetic-v1.json");
const PIN: [u8; 32] = [
    0xcc, 0x12, 0xd4, 0xc8, 0xd7, 0x91, 0x3a, 0xdf, 0xa0, 0x12, 0x2c, 0xb3, 0xcd, 0xd7, 0x8e, 0x06,
    0x7a, 0xa1, 0xe2, 0xd7, 0x1b, 0x77, 0x8a, 0x87, 0x65, 0x3d, 0x61, 0xd6, 0xcb, 0x4e, 0x72, 0x78,
];

#[derive(Deserialize)]
struct Probe {
    id: String,
    prompt: [String; 2],
    equivalent_text: String,
    rgb: Option<Vec<u8>>,
    judgement: String,
}

impl Probe {
    fn request(&self) -> MatchedRequest<'_> {
        MatchedRequest {
            case_id: &self.id,
            prompt_before: &self.prompt[0],
            prompt_after: &self.prompt[1],
            equivalent_text: &self.equivalent_text,
            image: self.rgb.as_deref(),
        }
    }

    fn answer(&self, arm: Arm) -> Answer {
        let mut answer = serde_json::from_str::<Judgement>(&self.judgement).unwrap().expected;
        if !arm.has_image() {
            for claim in &mut answer.claims {
                claim.region = None;
            }
        }
        answer
    }
}

struct Routes {
    native: Fixture,
    adapter: Fixture,
    native_route: AdmittedRoute,
    adapter_route: AdmittedRoute,
}

impl Routes {
    fn new() -> Self {
        let native = Fixture::for_panel(RouteKind::Native);
        let adapter = Fixture::for_panel(RouteKind::Adapter);
        let native_route = native.load();
        let adapter_route = adapter.load();
        Self { native, adapter, native_route, adapter_route }
    }

    fn limits() -> PcLimits {
        PcLimits { machine: [92; 32], host_bytes: MACHINE_HOST_BYTES as u64, device_bytes: 0 }
    }

    fn comparison(&self, panel: &Panel) -> Comparison {
        Comparison::new(
            panel,
            Partition::Final,
            self.native.registration(),
            self.adapter.registration(),
            Self::limits(),
        )
        .unwrap()
    }

    fn route(&self, arm: Arm) -> &AdmittedRoute {
        match arm.route() {
            RouteKind::Native => &self.native_route,
            RouteKind::Adapter => &self.adapter_route,
        }
    }

    fn capture(
        &self,
        panel: &Panel,
        comparison: &Comparison,
        probes: &[Probe],
    ) -> Vec<[MatchedReceipt; 4]> {
        probes
            .iter()
            .map(|probe| {
                run_matched(
                    panel,
                    comparison,
                    probe.request(),
                    Ok(&self.native_route),
                    Ok(&self.adapter_route),
                    Arm::ALL,
                    |cell| assert!(cell.outcome().is_ok()),
                )
                .unwrap()
            })
            .collect()
    }
}

fn panel() -> Panel {
    Panel::open(MANIFEST.as_bytes(), PIN).unwrap()
}

fn known_readout(route: &AdmittedRoute, arm: Arm, probe: &Probe) -> Vec<f32> {
    let head = probe.prompt[0].bytes().map(usize::from).collect::<Vec<_>>();
    let tail = probe.prompt[1].bytes().map(usize::from).collect::<Vec<_>>();
    let output = match probe.rgb.as_ref().filter(|_| arm.has_image()) {
        Some(rgb) => {
            let mut expected = Vec::new();
            let (pixels, _) = rgb.as_chunks::<3>();
            for pixel in pixels {
                for channel in 0..8 {
                    let source = channel % 3;
                    let scaled = f32::from(pixel[source]) / 255.0;
                    let encoded = if arm == Arm::AdapterImage {
                        scaled * (source + 1) as f32
                    } else {
                        scaled
                    };
                    expected.push(encoded * (channel + 1) as f32);
                }
            }
            route.reasoner.forward_visual(&head, &tail, &expected, 2).unwrap()
        }
        None => {
            let tokens: Vec<usize> = head
                .into_iter()
                .chain(probe.equivalent_text.bytes().map(usize::from))
                .chain(tail)
                .collect();
            route.reasoner.forward(&tokens).unwrap()
        }
    };
    output.logits.into_data().convert::<f32>().try_into_vec().unwrap()
}

#[test]
fn each_sealed_variant_executes_all_arms_through_both_drivers_and_preserves_order() {
    let panel = panel();
    let probes: Vec<Probe> = serde_json::from_str(PROBES).unwrap();
    let routes = Routes::new();
    let comparison = routes.comparison(&panel);
    let reverse = [Arm::AdapterText, Arm::AdapterImage, Arm::NativeText, Arm::NativeImage];
    assert_eq!(probes.len(), panel.cases(Partition::Final).count());
    for probe in &probes {
        let rows = run_matched(
            &panel,
            &comparison,
            probe.request(),
            Ok(&routes.native_route),
            Ok(&routes.adapter_route),
            reverse,
            |cell| {
                let receipt = cell.receipt();
                let arm = receipt.arm();
                let route = routes.route(arm);
                let observation = cell.outcome().unwrap();
                let count = if arm.has_image() && probe.rgb.is_some() { 2 } else { 0 };
                assert_eq!(receipt.served(), Some(route.identity()));
                assert_eq!(observation.served, route.identity());
                assert_eq!(receipt.image_tokens(), count);
                assert_eq!(logits(observation), known_readout(route, arm, probe));
            },
        )
        .unwrap();
        assert_eq!(rows.each_ref().map(MatchedReceipt::arm), reverse);
        let expected_text = probe.rgb.as_ref().map_or_else(
            || "L=?,R=?".to_owned(),
            |rgb| format!("L={}/{}/{};R={}/{}/{}", rgb[0], rgb[1], rgb[2], rgb[3], rgb[4], rgb[5]),
        );
        assert_eq!(probe.equivalent_text, expected_text);
        assert_eq!(
            digest(probe.judgement.as_bytes()),
            panel.case(&probe.id).unwrap().judgement_sha256
        );
        for row in rows {
            let arm = row.arm();
            let route = routes.route(arm);
            let one =
                run_matched_arm(&panel, &comparison, probe.request(), arm, Ok(route)).unwrap();
            assert_eq!(logits(one.outcome().unwrap()), known_readout(route, arm, probe));
            let compact = one.into_receipt();
            assert_eq!(compact.served(), row.served());
            assert_eq!(compact.image_tokens(), row.image_tokens());
            assert_eq!(compact.status(), row.status());
        }
        let changed = MatchedRequest { equivalent_text: "tampered", ..probe.request() };
        assert!(matches!(
            run_matched_arm(
                &panel,
                &comparison,
                changed,
                Arm::NativeText,
                Ok(&routes.native_route)
            ),
            Err(VisionError::Denied(_))
        ));
        let changed = MatchedRequest { prompt_after: "tampered", ..probe.request() };
        assert!(matches!(
            run_matched(
                &panel,
                &comparison,
                changed,
                Ok(&routes.native_route),
                Ok(&routes.adapter_route),
                reverse,
                |_| panic!("unsealed task produced a readout"),
            ),
            Err(VisionError::Denied(_))
        ));
        let wrong_rgb = [1, 2, 3, 4, 5, 6];
        let changed = MatchedRequest { image: Some(&wrong_rgb), ..probe.request() };
        assert!(matches!(
            run_matched_arm(
                &panel,
                &comparison,
                changed,
                Arm::AdapterImage,
                Ok(&routes.adapter_route)
            ),
            Err(VisionError::Denied(_))
        ));
    }
    for family in ["inspection", "transfer"] {
        let positive =
            probes.iter().find(|probe| probe.id == format!("{family}-positive")).unwrap();
        let contrary =
            probes.iter().find(|probe| probe.id == format!("{family}-contradiction")).unwrap();
        assert_eq!(positive.prompt, contrary.prompt);
        let hint = if family == "inspection" { "red" } else { "green" };
        assert!(contrary.prompt[1].contains(&format!("Prior left cue: {hint}.")));
        assert_eq!(positive.answer(Arm::NativeImage).decision.as_deref(), Some(hint));
        assert_ne!(contrary.answer(Arm::NativeImage).decision.as_deref(), Some(hint));
    }
}

#[test]
fn route_substitution_is_denied_and_unavailable_arms_remain_explicit() {
    let panel = panel();
    let probes: Vec<Probe> = serde_json::from_str(PROBES).unwrap();
    let routes = Routes::new();
    let comparison = routes.comparison(&panel);
    assert!(matches!(
        Comparison::new(
            &panel,
            Partition::Final,
            routes.native.registration(),
            routes.native.registration(),
            Routes::limits()
        ),
        Err(VisionError::Denied(_))
    ));
    let wrong_limits = PcLimits { host_bytes: 1_000, ..Routes::limits() };
    assert!(matches!(
        Comparison::new(
            &panel,
            Partition::Final,
            routes.native.registration(),
            routes.adapter.registration(),
            wrong_limits
        ),
        Err(VisionError::Denied(_))
    ));
    assert!(matches!(
        run_matched(
            &panel,
            &comparison,
            probes[0].request(),
            Ok(&routes.adapter_route),
            Ok(&routes.native_route),
            Arm::ALL,
            |_| panic!("substituted route produced a readout"),
        ),
        Err(VisionError::Denied(_))
    ));
    let other_bytes = Fixture::new(RouteKind::Native).load();
    assert!(matches!(
        run_matched_arm(
            &panel,
            &comparison,
            probes[0].request(),
            Arm::NativeImage,
            Ok(&other_bytes)
        ),
        Err(VisionError::Denied(_))
    ));
    let unavailable = run_matched(
        &panel,
        &comparison,
        probes[0].request(),
        Ok(&routes.native_route),
        Err(RouteFailure::Unavailable),
        Arm::ALL,
        |_| {},
    )
    .unwrap();
    assert!(unavailable[0].status().is_ok());
    assert!(unavailable[1].status().is_ok());
    assert!(matches!(unavailable[2].status(), Err(RouteFailure::Unavailable)));
    assert!(matches!(unavailable[3].status(), Err(RouteFailure::Unavailable)));
    assert_eq!(unavailable[2].served(), None);
    assert_eq!(unavailable[3].served(), None);
}

fn open_modified(value: &Value) -> Result<Panel, VisionError> {
    let bytes = serde_json::to_vec(value).unwrap();
    Panel::open(&bytes, digest(&bytes))
}

fn disjoint_case(reference: &Value) -> Value {
    let mut candidate = reference.clone();
    candidate["id"] = "development-independent".into();
    candidate["pair"] = "development-pair".into();
    candidate["partition"] = "development".into();
    candidate["lineage"] = json!(vec![11u8; 32]);
    candidate["ancestors"] = json!(vec![vec![13u8; 32]]);
    candidate["prompt_sha256"] = json!(vec![15u8; 32]);
    candidate["image_sha256"] = json!(vec![17u8; 32]);
    candidate["text_sha256"] = json!(vec![19u8; 32]);
    candidate["judgement_sha256"] = json!(vec![21u8; 32]);
    candidate
}

#[test]
fn panel_and_screening_reject_all_cross_split_bytes_and_transformed_ratio_lineage() {
    let panel = panel();
    let fixture = panel.case("inspection-positive").unwrap();
    let mut source =
        TrainingSource { artifact: [23; 32], lineage: [24; 32], ancestors: vec![], ratio: None };
    let signed = |source: &TrainingSource| Some(digest(&serde_json::to_vec(source).unwrap()));
    let fingerprints = [
        fixture.lineage,
        fixture.ancestors[0],
        fixture.prompt_sha256,
        fixture.image_sha256.unwrap(),
        fixture.text_sha256,
        fixture.judgement_sha256,
        fixture.task_digest(),
    ];
    for fingerprint in fingerprints {
        source.artifact = fingerprint;
        assert!(matches!(
            panel.screen_training_metadata(&source, signed(&source)),
            Err(VisionError::Denied(_))
        ));
        source.artifact = [23; 32];
        source.ancestors = vec![[24; 32], fingerprint];
        assert!(matches!(
            panel.screen_training_metadata(&source, signed(&source)),
            Err(VisionError::Denied(_))
        ));
        source.ancestors.clear();
    }
    assert!(panel.screen_training_metadata(&source, signed(&source)).is_ok());
    assert!(matches!(panel.screen_training_metadata(&source, None), Err(VisionError::Denied(_))));
    for workflow in [
        RatioWorkflow::Emperor,
        RatioWorkflow::Consul,
        RatioWorkflow::Aedile,
        RatioWorkflow::Apparitor,
        RatioWorkflow::Quaestor,
    ] {
        source.ratio = Some(workflow);
        assert!(matches!(
            panel.screen_training_metadata(&source, signed(&source)),
            Err(VisionError::Denied(_))
        ));
    }
    let manifest: Value = serde_json::from_str(MANIFEST).unwrap();
    let reference = &manifest["cases"][0];
    for field in
        ["lineage", "ancestors", "prompt_sha256", "image_sha256", "text_sha256", "judgement_sha256"]
    {
        let mut renamed = disjoint_case(reference);
        renamed[field] = reference[field].clone();
        let mut mixed = manifest.clone();
        mixed["cases"].as_array_mut().unwrap().push(renamed);
        assert!(
            matches!(open_modified(&mixed), Err(VisionError::Denied("visual split ancestry"))),
            "{field}"
        );
    }
    let mut clean = manifest.clone();
    clean["cases"].as_array_mut().unwrap().push(disjoint_case(reference));
    assert!(open_modified(&clean).is_ok());
    assert!(matches!(Panel::open(MANIFEST.as_bytes(), [0; 32]), Err(VisionError::Denied(_))));
}

#[test]
fn final_support_requires_each_family_and_a_unique_grounded_baseline() {
    let original: Value = serde_json::from_str(MANIFEST).unwrap();
    let index = original["cases"]
        .as_array()
        .unwrap()
        .iter()
        .position(|case| case["id"] == "inspection-blank")
        .unwrap();
    let mut split_only = original.clone();
    split_only["cases"][index] = disjoint_case(&original["cases"][index]);
    assert!(matches!(
        open_modified(&split_only),
        Err(VisionError::Incompatible("missing matched visual coverage"))
    ));
    let mut duplicate = original.clone();
    let mut positive = original["cases"][0].clone();
    positive["id"] = "duplicate-positive".into();
    duplicate["cases"].as_array_mut().unwrap().push(positive);
    assert!(matches!(
        open_modified(&duplicate),
        Err(VisionError::Incompatible("duplicate positive baseline"))
    ));
    let panel = panel();
    let case = panel.case("inspection-positive").unwrap();
    let judgement = Judgement {
        scorable: false,
        frame: [2, 1],
        expected: Answer { decision: None, claims: vec![] },
    };
    assert!(matches!(
        super::score::check_judgement(case, &judgement, [2, 1]),
        Err(VisionError::Incompatible(_))
    ));
}

fn fixture_meter(receipt: &MatchedReceipt, comparison: &Comparison) -> Metering {
    Metering {
        basis: MeterBasis::SyntheticFixture,
        limits: comparison.limits(),
        elapsed_ns: u64::try_from(receipt.elapsed().as_nanos()).unwrap().max(1),
        extraction_ns: u64::try_from(receipt.extraction().as_nanos()).unwrap(),
        peak_host_bytes: 1_000,
        peak_device_bytes: 0,
        cost_micro_units: 2,
        image_tokens: receipt.image_tokens(),
    }
}

fn fixture_replay<'a>(
    probes: &'a [Probe],
    captured: &'a [[MatchedReceipt; 4]],
    comparison: &Comparison,
) -> Vec<ScoredCell<'a>> {
    probes
        .iter()
        .zip(captured)
        .flat_map(|(probe, rows)| {
            rows.iter().map(move |receipt| ScoredCell {
                receipt,
                judgement: probe.judgement.as_bytes(),
                outcome: Outcome::Answered(probe.answer(receipt.arm())),
                metering: Some(fixture_meter(receipt, comparison)),
            })
        })
        .collect()
}

#[test]
fn scorer_preserves_failed_denominators_and_rejects_forged_observations() {
    let panel = panel();
    let probes: Vec<Probe> = serde_json::from_str(PROBES).unwrap();
    let routes = Routes::new();
    let comparison = routes.comparison(&panel);
    let foreign = routes.comparison(&panel);
    let foreign_cell = run_matched_arm(
        &panel,
        &foreign,
        probes[0].request(),
        Arm::NativeImage,
        Ok(&routes.native_route),
    )
    .unwrap()
    .into_receipt();
    let captured = routes.capture(&panel, &comparison, &probes);
    let mut cells = fixture_replay(&probes, &captured, &comparison);
    let perfect = score(&panel, &comparison, &cells).unwrap();
    assert!(perfect.complete);
    assert!(!perfect.fully_observed);
    let native = &perfect.overall[&Arm::NativeImage];
    assert_eq!(native.completed, probes.len());
    assert_eq!(native.localized_regions, native.annotated_regions);
    assert_eq!(native.completed_annotated_regions, native.annotated_regions);
    assert_eq!(native.unsupported_claims, 0);
    assert_eq!(native.warranted_corrections, 4);
    assert_eq!(native.harmful_flips, 0);
    assert_eq!(native.absent_evidence_abstentions, 4);
    assert_eq!(native.synthetic_metering, probes.len());

    let original = cells[0].receipt;
    cells[0].receipt = &foreign_cell;
    assert!(matches!(score(&panel, &comparison, &cells), Err(VisionError::Denied(_))));
    cells[0].receipt = original;
    let base = cells[0].metering.unwrap();
    let bad_limits = PcLimits { device_bytes: 1, ..base.limits };
    for invalid in [
        Metering { image_tokens: base.image_tokens + 1, ..base },
        Metering { elapsed_ns: 0, extraction_ns: 1, ..base },
        Metering { limits: bad_limits, ..base },
        Metering { extraction_ns: base.extraction_ns + 1, ..base },
    ] {
        cells[0].metering = Some(invalid);
        assert!(matches!(score(&panel, &comparison, &cells), Err(VisionError::Denied(_))));
    }
    let text = cells[1].metering.unwrap();
    cells[1].metering = Some(Metering { image_tokens: 1, extraction_ns: 1, ..text });
    assert!(matches!(score(&panel, &comparison, &cells), Err(VisionError::Denied(_))));
    cells[1].metering = Some(text);
    cells[0].metering = Some(Metering { peak_host_bytes: base.limits.host_bytes + 1, ..base });
    let over = score(&panel, &comparison, &cells).unwrap();
    assert_eq!(over.overall[&Arm::NativeImage].fit_failures, 1);
    assert!(over.complete);

    let row = cells
        .iter_mut()
        .find(|cell| {
            cell.receipt.case_id() == "inspection-swap_preserves_answer"
                && cell.receipt.arm() == Arm::NativeImage
        })
        .unwrap();
    let Outcome::Answered(answer) = &mut row.outcome else { unreachable!() };
    answer.decision = Some("green".into());
    answer.claims.push(Claim { label: "hallucinated".into(), region: None });
    let row = cells
        .iter_mut()
        .find(|cell| {
            cell.receipt.case_id() == "inspection-no_image"
                && cell.receipt.arm() == Arm::NativeImage
        })
        .unwrap();
    row.outcome = Outcome::Answered(Answer { decision: Some("green".into()), claims: vec![] });
    let wrong = score(&panel, &comparison, &cells).unwrap();
    assert_eq!(wrong.overall[&Arm::NativeImage].unsupported_claims, 1);
    assert_eq!(wrong.overall[&Arm::NativeImage].harmful_flips, 1);
    assert_eq!(wrong.overall[&Arm::NativeImage].text_regressions, 1);
    assert_eq!(wrong.overall[&Arm::NativeImage].correct + 2, native.correct);

    let occluded = cells
        .iter_mut()
        .find(|cell| {
            cell.receipt.case_id() == "inspection-occluded"
                && cell.receipt.arm() == Arm::NativeImage
        })
        .unwrap();
    occluded.outcome = Outcome::TimedOut;
    let failed = score(&panel, &comparison, &cells).unwrap();
    let failed_native = &failed.overall[&Arm::NativeImage];
    assert_eq!(failed_native.annotated_regions, native.annotated_regions);
    assert_eq!(failed_native.completed_annotated_regions + 1, native.annotated_regions);
    assert_eq!(failed_native.completed + 1, native.completed);
    assert_eq!(failed_native.cost_micro_units, native.cost_micro_units);
    assert!(score(&panel, &comparison, &cells[1..]).is_err());

    cells[0].metering = None;
    assert!(!score(&panel, &comparison, &cells).unwrap().complete);
    cells[0].judgement = b"{}";
    assert!(matches!(score(&panel, &comparison, &cells), Err(VisionError::Denied(_))));
}

#[test]
fn all_dispatch_paths_enforce_registered_footprint_even_when_the_peer_is_missing() {
    let panel = panel();
    let probes: Vec<Probe> = serde_json::from_str(PROBES).unwrap();
    let routes = Routes::new();
    let native_bytes = routes.native_route.estimated_host_bytes();
    let adapter_bytes = routes.adapter_route.estimated_host_bytes();
    let small = native_bytes.min(adapter_bytes) - 1;
    assert!(matches!(routes.native.registration_with_ceiling(small), Err(VisionError::Bounds)));
    assert!(matches!(routes.adapter.registration_with_ceiling(small), Err(VisionError::Bounds)));
    let planted = Comparison::new(
        &panel,
        Partition::Final,
        routes.native.registration().with_host_ceiling(small),
        routes.adapter.registration().with_host_ceiling(small),
        PcLimits { host_bytes: small as u64, ..Routes::limits() },
    )
    .unwrap();
    for arm in Arm::ALL {
        assert!(matches!(
            run_matched_arm(&panel, &planted, probes[0].request(), arm, Ok(routes.route(arm))),
            Err(VisionError::Bounds)
        ));
    }
    let dispatches = [
        (Ok(&routes.native_route), Err(RouteFailure::Unavailable)),
        (Err(RouteFailure::Unavailable), Ok(&routes.adapter_route)),
        (Ok(&routes.native_route), Ok(&routes.adapter_route)),
    ];
    for (native, adapter) in dispatches {
        assert!(matches!(
            run_matched(
                &panel,
                &planted,
                probes[0].request(),
                native,
                adapter,
                Arm::ALL,
                |_| panic!("over-budget readout")
            ),
            Err(VisionError::Bounds)
        ));
    }

    let exact = native_bytes.max(adapter_bytes);
    let fitted = Comparison::new(
        &panel,
        Partition::Final,
        routes.native.registration_with_ceiling(exact).unwrap(),
        routes.adapter.registration_with_ceiling(exact).unwrap(),
        PcLimits { host_bytes: exact as u64, ..Routes::limits() },
    )
    .unwrap();
    for arm in Arm::ALL {
        let receipt =
            run_matched_arm(&panel, &fitted, probes[0].request(), arm, Ok(routes.route(arm)))
                .unwrap()
                .into_receipt();
        assert!(receipt.status().is_ok());
    }
    for (native, adapter) in dispatches.into_iter().take(2) {
        let receipts =
            run_matched(&panel, &fitted, probes[0].request(), native, adapter, Arm::ALL, |_| {})
                .unwrap();
        assert_eq!(receipts.iter().filter(|receipt| receipt.status().is_ok()).count(), 2);
    }
    assert!(matches!(
        run_matched(
            &panel,
            &fitted,
            probes[0].request(),
            Ok(&routes.native_route),
            Ok(&routes.adapter_route),
            Arm::ALL,
            |_| panic!("combined budget exceeded")
        ),
        Err(VisionError::Bounds)
    ));
}

#[test]
fn native_tokenizer_controls_keep_readouts_when_task_and_arm_order_reverse() {
    let panel = panel();
    let probes: Vec<Probe> = serde_json::from_str(PROBES).unwrap();
    let native = Fixture::for_panel_in_stage(RouteKind::Native, Stage::PretrainedControl);
    let adapter = Fixture::for_panel_in_stage(RouteKind::Adapter, Stage::PretrainedControl);
    let comparison = Comparison::new(
        &panel,
        Partition::Final,
        native.registration(),
        adapter.registration(),
        Routes::limits(),
    )
    .unwrap();
    let native = native.load();
    let adapter = adapter.load();
    let capture = |probe: &Probe, order| {
        let mut results = std::collections::BTreeMap::new();
        let receipts = run_matched(
            &panel,
            &comparison,
            probe.request(),
            Ok(&native),
            Ok(&adapter),
            order,
            |cell| {
                results.insert(cell.receipt().arm(), logits(cell.outcome().unwrap()));
            },
        )
        .unwrap();
        assert_eq!(receipts.each_ref().map(MatchedReceipt::arm), order);
        results
    };
    let earlier = [capture(&probes[0], Arm::ALL), capture(&probes[1], Arm::ALL)];
    let mut reverse = Arm::ALL;
    reverse.reverse();
    assert_eq!(capture(&probes[1], reverse), earlier[1]);
    assert_eq!(capture(&probes[0], reverse), earlier[0]);
}
