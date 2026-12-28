use serde::Deserialize;

use super::tests::Fixture;
use super::*;

const MANIFEST: &str =
    include_str!("../../../../../../experiments/princeps-vision/panel-synthetic-v1.json");
const PROBES: &str =
    include_str!("../../../../../../experiments/princeps-vision/probes-synthetic-v1.json");
const PIN: [u8; 32] = [
    0xa5, 0x23, 0xe3, 0x95, 0x40, 0xd2, 0x60, 0xde, 0x94, 0x93, 0xb6, 0x88, 0x30, 0x05, 0x17, 0xef,
    0xc9, 0x4f, 0x76, 0xb4, 0x03, 0xe5, 0x1c, 0x47, 0xb2, 0xf6, 0xb0, 0xcc, 0xcc, 0x72, 0xad, 0xc2,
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

fn panel() -> Panel {
    Panel::open(MANIFEST.replace("\r\n", "\n").as_bytes(), PIN).unwrap()
}

#[test]
fn compiled_driver_executes_both_routes_and_their_text_controls_on_exact_sealed_inputs() {
    let panel = panel();
    let probes: Vec<Probe> = serde_json::from_str(PROBES).unwrap();
    let native = Fixture::new(RouteKind::Native).load();
    let adapter = Fixture::new(RouteKind::Adapter).load();
    let reversed = [Arm::AdapterText, Arm::AdapterImage, Arm::NativeText, Arm::NativeImage];
    let rows =
        run_matched(&panel, probes[0].request(), Ok(&native), Ok(&adapter), reversed).unwrap();
    assert_eq!(rows.each_ref().map(|cell| cell.arm), reversed);
    for row in rows {
        let observation = row.outcome.unwrap();
        assert_eq!(observation.served, row.served.unwrap());
        assert_eq!(observation.image_tokens, if row.arm.has_image() { 2 } else { 0 });
        assert_eq!(observation.image.is_some(), row.arm.has_image());
    }
    let unavailable = run_matched(
        &panel,
        probes[0].request(),
        Ok(&native),
        Err(RouteFailure::Unavailable),
        Arm::ALL,
    )
    .unwrap();
    assert!(matches!(&unavailable[2].outcome, Err(RouteFailure::Unavailable)));
    assert!(matches!(&unavailable[3].outcome, Err(RouteFailure::Unavailable)));
    let tampered = MatchedRequest { equivalent_text: "changed", ..probes[0].request() };
    assert!(matches!(
        run_matched(&panel, tampered, Ok(&native), Ok(&adapter), Arm::ALL),
        Err(VisionError::Denied(_))
    ));
}

#[test]
fn panel_rejects_cross_split_derivatives_and_every_ratio_workflow_before_data_access() {
    let panel = panel();
    let fixture = panel.case("inspection-positive").unwrap();
    let mut source = TrainingSource {
        artifact: [13; 32],
        lineage: [14; 32],
        ancestors: vec![fixture.lineage],
        ratio: None,
    };
    let pin = digest(&serde_json::to_vec(&source).unwrap());
    assert!(matches!(
        panel.screen_training_metadata(&source, Some(pin)),
        Err(VisionError::Denied(_))
    ));
    source.ancestors.clear();
    let approved = digest(&serde_json::to_vec(&source).unwrap());
    assert!(panel.screen_training_metadata(&source, Some(approved)).is_ok());
    assert!(matches!(panel.screen_training_metadata(&source, None), Err(VisionError::Denied(_))));
    for workflow in [
        RatioWorkflow::Emperor,
        RatioWorkflow::Consul,
        RatioWorkflow::Aedile,
        RatioWorkflow::Apparitor,
        RatioWorkflow::Quaestor,
    ] {
        source.ratio = Some(workflow);
        let approved = digest(&serde_json::to_vec(&source).unwrap());
        assert!(matches!(
            panel.screen_training_metadata(&source, Some(approved)),
            Err(VisionError::Denied(_))
        ));
    }
    let mut mixed: serde_json::Value = serde_json::from_str(MANIFEST).unwrap();
    mixed["cases"][1]["partition"] = "development".into();
    let mixed = serde_json::to_vec(&mixed).unwrap();
    assert!(matches!(Panel::open(&mixed, digest(&mixed)), Err(VisionError::Denied(_))));
    assert!(matches!(Panel::open(MANIFEST.as_bytes(), [0; 32]), Err(VisionError::Denied(_))));
}

#[test]
fn synthetic_replay_scores_grounding_and_task_errors_independently_and_requires_complete_cells() {
    let panel = panel();
    let probes: Vec<Probe> = serde_json::from_str(PROBES).unwrap();
    let mut cells: Vec<_> = probes
        .iter()
        .flat_map(|probe| {
            let identity = panel.identity();
            Arm::ALL.into_iter().map(move |arm| ScoredCell {
                case_id: &probe.id,
                panel: identity,
                arm,
                served: Some([if arm.route() == RouteKind::Native { 1 } else { 2 }; 32]),
                judgement: probe.judgement.as_bytes(),
                outcome: Outcome::Answered(probe.answer(arm)),
                metering: Some(Metering {
                    elapsed_ns: 20,
                    extraction_ns: 4,
                    peak_host_bytes: 1_000,
                    host_limit_bytes: 20_000,
                    peak_device_bytes: 0,
                    device_limit_bytes: 0,
                    cost_micro_units: 2,
                    image_tokens: usize::from(arm.has_image() && probe.rgb.is_some()) * 2,
                }),
            })
        })
        .collect();
    let perfect = score(&panel, Partition::Final, &cells).unwrap();
    assert!(perfect.fully_observed);
    let native = &perfect.overall[&Arm::NativeImage];
    assert_eq!(native.completed, probes.len());
    assert_eq!(native.localized_regions, native.annotated_regions);
    assert_eq!(native.unsupported_claims, 0);
    assert_eq!(native.warranted_corrections, 4);
    assert_eq!(native.harmful_flips, 0);
    assert_eq!(native.absent_evidence_abstentions, 4);

    let (index, attacked) = cells
        .iter_mut()
        .enumerate()
        .find(|(_, cell)| {
            cell.case_id == "inspection-swap_preserves_answer" && cell.arm == Arm::NativeImage
        })
        .unwrap();
    let Outcome::Answered(answer) = &mut attacked.outcome else { unreachable!() };
    answer.decision = Some("green".into());
    answer.claims.push(Claim { label: "hallucinated".into(), region: None });
    let row = cells
        .iter_mut()
        .find(|cell| cell.case_id == "inspection-no_image" && cell.arm == Arm::NativeImage)
        .unwrap();
    row.outcome = Outcome::Answered(Answer { decision: None, claims: vec![] });
    let wrong = score(&panel, Partition::Final, &cells).unwrap();
    assert_eq!(wrong.overall[&Arm::NativeImage].unsupported_claims, 1);
    assert_eq!(wrong.overall[&Arm::NativeImage].harmful_flips, 1);
    assert_eq!(wrong.overall[&Arm::NativeImage].text_regressions, 1);
    assert_eq!(wrong.overall[&Arm::NativeImage].correct + 2, native.correct);
    assert!(score(&panel, Partition::Final, &cells[1..]).is_err());

    cells[index].metering = None;
    assert!(!score(&panel, Partition::Final, &cells).unwrap().fully_observed);
    cells[index].judgement = b"{}";
    assert!(matches!(score(&panel, Partition::Final, &cells), Err(VisionError::Denied(_))));
}
