#[path = "shapes.rs"]
mod shapes;
#[path = "workloads.rs"]
mod workloads;

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use burn::tensor::Device;
use serde::Serialize;
use serde_json::{Value, json};

use crate::draft::{DecodePath, DecodeWork, DraftHead, Drafting, Inference, Published, decode};
use crate::looped::{LoopConfig, MiddleWeights};
use crate::verification::{Control, RandomStream, Sampling, Slot, StepWork, VerifyWork};

use super::fixture::{
    A, FULL, PROMPT, VOCAB, ZERO, all, model, options, request, same_prefixes, same_slots, serial,
};
use shapes::{Parameters, Shape};
use workloads::{CASES, TOKENIZER, Workload, decode_bytes};

#[derive(Clone, Copy)]
struct Binding<'a> {
    target: &'a str,
    model: &'a LoopConfig,
    tokenizer: &'a [&'a str],
    sampling: Sampling,
    layers: &'a Value,
    parameters: &'a Parameters,
    workload: Workload,
}

impl<'a> Binding<'a> {
    fn new(shape: &'a Shape<'_>, workload: Workload, sampling: Sampling) -> Self {
        Self {
            target: shape.name,
            model: shape.model.config(),
            tokenizer: &TOKENIZER,
            sampling,
            layers: &shape.layers,
            parameters: &shape.parameters,
            workload,
        }
    }

    fn compare(self, other: Self) -> Result<(), &'static str> {
        for (same, field) in [
            (self.target == other.target, "target"),
            (self.model == other.model, "model"),
            (self.tokenizer == other.tokenizer, "tokenizer"),
            (self.sampling == other.sampling, "sampler"),
            (self.layers == other.layers, "layers"),
            (self.parameters == other.parameters, "parameters"),
            (self.workload == other.workload, "workload"),
        ] {
            if !same {
                return Err(field);
            }
        }
        Ok(())
    }

    fn report(self) -> Value {
        json!({
            "target": self.target,
            "model": self.model,
            "tokenizer": self.tokenizer,
            "sampler": format!("{:?}", self.sampling),
            "layers": self.layers,
            "parameter_checksum": checksum(self.parameters),
            "parameter_scalars": self.parameters.scalar_count(),
            "workload": self.workload,
            "device": "cpu-flex-f32",
        })
    }
}

fn checksum(value: &impl Serialize) -> String {
    let sum = serde_json::to_vec(value)
        .unwrap()
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
    format!("{sum:016x}")
}

#[derive(Clone, Copy)]
enum Arm<'a> {
    Absent,
    Off(&'a DraftHead),
    Enabled(&'a DraftHead),
}

impl<'a> Arm<'a> {
    fn inference(self) -> Inference<'a> {
        match self {
            Self::Enabled(head) => {
                Inference::Greedy(Drafting::new(head, 3, NonZeroUsize::MIN).unwrap())
            }
            Self::Absent | Self::Off(_) => Inference::Serial,
        }
    }

    fn report(self) -> Value {
        let (label, head) = match self {
            Self::Absent => ("serial-no-head", None),
            Self::Off(head) => ("serial-head-off", Some(head)),
            Self::Enabled(head) => ("draft-enabled", Some(head)),
        };
        json!({
            "mode": label,
            "head": head.map(|head| json!({
                "config": head.config(),
                "parameter_checksum": checksum(&Parameters::module(head)),
            })),
        })
    }
}

struct Run<'a> {
    binding: Binding<'a>,
    slot: Slot<'a>,
    ids: Vec<usize>,
    bytes: Vec<u8>,
    batches: Vec<Published>,
    prefill: StepWork,
    work: DecodeWork,
    prefill_elapsed: Duration,
    elapsed: Duration,
}

fn run<'a>(shape: &'a Shape<'_>, workload: Workload, sampling: Sampling, arm: Arm<'_>) -> Run<'a> {
    let binding = Binding::new(shape, workload, sampling);
    let mut prefill = StepWork::default();
    let mut work = DecodeWork::default();
    let start = Instant::now();
    let prime = Slot::new_metered(
        shape.target(),
        request(binding.sampling),
        Some(workload.control()),
        workload.prompt,
        &mut prefill,
    );
    let prefill_elapsed = start.elapsed();
    let mut slot = prime.unwrap_or_else(|error| {
        panic!("{} prefill failed after {prefill:?}: {error}", workload.name);
    });
    let mut mode = arm.inference();
    let mut batches = Vec::new();
    let mut ids = Vec::new();
    while ids.len() < workload.budget && slot.prefix().terminal.is_none() {
        let budget = workload.budget - ids.len();
        let published = decode(&mut slot, &mut mode, options(budget, true), &mut work)
            .unwrap_or_else(|error| {
                panic!("{} decode failed after {work:?}: {error}", workload.name)
            });
        assert!(!published.batch.tokens.is_empty(), "active attempt did not emit");
        ids.extend(&published.batch.tokens);
        batches.push(published);
    }
    let bytes = decode_bytes(&ids);
    let elapsed = start.elapsed();
    Run { binding, slot, ids, bytes, batches, prefill, work, prefill_elapsed, elapsed }
}

fn require_serial(work: &DecodeWork) -> Result<(), &'static str> {
    let draft_counts = [
        work.head_starts,
        work.head_scores,
        work.head_transitions,
        work.proposed,
        work.verification.examined,
        work.accepted,
        work.corrections,
        work.bonuses,
    ];
    if draft_counts.into_iter().all(|count| count == 0)
        && work.verification.target.attempted == work.committed
    {
        Ok(())
    } else {
        Err("serial control performed draft work or miscounted target work")
    }
}

fn compare(reference: &mut Run<'_>, candidate: &mut Run<'_>) {
    reference.binding.compare(candidate.binding).unwrap();
    require_serial(&reference.work).unwrap();
    assert_eq!(reference.ids, candidate.ids);
    assert_eq!(reference.bytes, candidate.bytes);
    same_slots(&reference.slot, &candidate.slot);
    for run in [&*reference, &*candidate] {
        assert_eq!(run.prefill.attempted, run.binding.workload.prompt.len());
        assert_eq!(run.prefill.completed, run.prefill.attempted);
        assert_eq!(run.work.committed, run.ids.len());
        assert_eq!(run.work.attempts, run.batches.len());
        assert_eq!(run.work.verification.target.completed, run.ids.len());
        assert_eq!(run.work.verification.target.attempted, run.ids.len());
        assert_eq!(run.work.failed, 0);
    }
    assert_eq!(reference.prefill.block_tokens, candidate.prefill.block_tokens);
    assert_eq!(
        reference.work.verification.target.block_tokens,
        candidate.work.verification.target.block_tokens
    );
    probe_continuation(&mut reference.slot, &mut candidate.slot);
}

fn probe_continuation(reference: &mut Slot<'_>, candidate: &mut Slot<'_>) {
    let serial = reference.begin(&reference.revision()).unwrap();
    let draft = candidate.begin(&candidate.revision()).unwrap();
    assert_eq!(reference.serial(&serial, 1).unwrap(), candidate.serial(&draft, 1).unwrap());
    same_prefixes(reference.pending(&serial).unwrap(), candidate.pending(&draft).unwrap());
    reference.cancel(&serial).unwrap();
    candidate.cancel(&draft).unwrap();
    same_slots(reference, candidate);
}

fn step_report(work: StepWork) -> Value {
    json!({
        "attempted": work.attempted, "completed": work.completed, "block_tokens": work.block_tokens,
        "failed_calls": work.attempted - work.completed,
        "readouts": work.readouts, "halting_gates": work.halting_gates,
        "feedback_projections": work.feedback_projections, "extra_qkv_rows": work.extra_qkv_rows,
        "target_call_ns": work.elapsed.as_nanos(),
    })
}

fn print_run(run: &Run<'_>, arm: Arm<'_>) {
    let work = run.work;
    let batches = run
        .batches
        .iter()
        .map(|published| {
            json!({
                "ids": published.batch.tokens,
                "accepted": published.batch.accepted,
                "corrected": published.batch.corrected,
                "bonus": published.batch.bonus,
                "end": format!("{:?}", published.batch.end),
                "path": format!("{:?}", published.path),
            })
        })
        .collect::<Vec<_>>();
    println!(
        "{}",
        json!({
            "schema": "cursus-draft-replay/1",
            "status": "complete",
            "attempted_requests": 1,
            "completed_requests": 1,
            "binding": run.binding.report(), "arm": arm.report(),
            "prefill": step_report(run.prefill), "decode_target": step_report(work.verification.target),
            "ids": run.ids, "decoded_bytes": run.bytes, "batches": batches,
            "decode_attempts": work.attempts, "failed_decode_attempts": work.failed,
            "head_starts": work.head_starts, "head_scores": work.head_scores,
            "head_transitions": work.head_transitions, "proposed": work.proposed,
            "examined": work.verification.examined, "invalid_head": work.invalid_head,
            "committed": work.committed, "accepted": work.accepted, "corrections": work.corrections,
            "bonuses": work.bonuses, "prefill_ns": run.prefill_elapsed.as_nanos(),
            "head_ns": work.head_elapsed.as_nanos(), "verification_ns": work.verification_elapsed.as_nanos(),
            "decode_ns": work.elapsed.as_nanos(), "end_to_end_ns": run.elapsed.as_nanos(),
        })
    );
}

fn compare_arms(
    shape: &Shape<'_>,
    workload: Workload,
    sampling: Sampling,
    device: &Device,
    report: bool,
) {
    let mut baseline = run(shape, workload, sampling, Arm::Absent);
    if report {
        print_run(&baseline, Arm::Absent);
    }
    let ranking = if workload.name == "rejection-heavy" { ZERO } else { FULL };
    let head = super::fixture::head(device, ranking);
    for arm in [Arm::Off(&head), Arm::Enabled(&head)] {
        let mut candidate = run(shape, workload, sampling, arm);
        compare(&mut baseline, &mut candidate);
        match (arm, sampling) {
            (Arm::Enabled(_), Sampling::Greedy) => {
                assert!(candidate.work.head_scores > 0);
                if workload.name == "rejection-heavy" {
                    assert!(
                        candidate
                            .batches
                            .iter()
                            .any(|published| published.path == DecodePath::RejectionSerial)
                    );
                }
            }
            _ => require_serial(&candidate.work).unwrap(),
        }
        if report {
            print_run(&candidate, arm);
        }
    }
}

fn failure_receipts(shape: &Shape<'_>, report: bool) {
    let request = request(Sampling::Greedy);
    let control = || Control::new(all(), None, None);
    let mut failed_prefill = StepWork::default();
    let start = Instant::now();
    let result = Slot::new_metered(
        shape.target(),
        request,
        Some(control()),
        &[A, usize::MAX],
        &mut failed_prefill,
    );
    let elapsed = start.elapsed();
    assert!(result.is_err());
    assert_eq!((failed_prefill.attempted, failed_prefill.completed), (2, 1));
    if report {
        println!(
            "{}",
            json!({
                "schema": "cursus-draft-replay/1",
                "status": "expected-prefill-failure",
                "target": shape.name, "attempted_requests": 1, "completed_requests": 0,
                "committed": 0, "prefill": step_report(failed_prefill),
                "end_to_end_ns": elapsed.as_nanos(),
            })
        );
    }

    let mut reference = Slot::new(shape.target(), request, Some(control()), &PROMPT).unwrap();
    let id = serial(&mut reference, 1).tokens[0];
    for (status, proposals) in [
        ("expected-verification-failure", &[id, usize::MAX][..]),
        ("expected-cancellation", &[id][..]),
    ] {
        let mut prefill = StepWork::default();
        let start = Instant::now();
        let mut slot =
            Slot::new_metered(shape.target(), request, Some(control()), &PROMPT, &mut prefill)
                .unwrap();
        let branch = slot.begin(&slot.revision()).unwrap();
        let mut work = VerifyWork::default();
        let staged = slot.verify_metered(&branch, proposals, options(2, false), &mut work);
        if proposals.len() == 1 {
            assert_eq!(staged.unwrap().tokens, [id]);
            slot.cancel(&branch).unwrap();
        } else {
            assert!(matches!(staged, Err(crate::verification::Error::Token(usize::MAX))));
        }
        let elapsed = start.elapsed();
        assert_eq!(slot.state().position(), PROMPT.len());
        assert_eq!(
            (work.examined, work.target.attempted, work.target.completed),
            (proposals.len(), 1, 1)
        );
        if report {
            println!(
                "{}",
                json!({
                    "schema": "cursus-draft-replay/1",
                    "status": status,
                    "target": shape.name, "attempted_requests": 1, "completed_requests": 0,
                    "committed": 0, "prefill": step_report(prefill), "decode_target": step_report(work.target),
                    "examined": work.examined, "end_to_end_ns": elapsed.as_nanos(),
                })
            );
        }
        assert_eq!(serial(&mut slot, 1).tokens, [id]);
        same_slots(&slot, &reference);
    }
}

fn matrix(report: bool) {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    for shape in &shapes {
        for workload in CASES {
            compare_arms(shape, workload, Sampling::Greedy, &device, report);
        }
        compare_arms(
            shape,
            CASES[4],
            Sampling::Serial(RandomStream { seed: 92, counter: 0 }),
            &device,
            report,
        );
    }
    failure_receipts(&shapes[0], report);
}

#[test]
fn matched_cpu_stages_and_workloads() {
    matrix(false);
}

#[test]
#[ignore = "opt-in CPU measurement and JSONL receipt"]
fn report_cpu_matrix() {
    println!();
    matrix(true);
}

#[test]
fn pairing_rejects_each_mismatched_identity_and_drafting_controls() {
    let device = Device::flex();
    let shared = model(&device, MiddleWeights::Shared);
    let untied = model(&device, MiddleWeights::Untied);
    let shapes = shapes::shapes(&shared, &untied, &device);
    let seed = Binding::new(&shapes[0], CASES[0], Sampling::Greedy);

    let wrong_tokenizer = ["wrong"; VOCAB];
    let wrong_weights = Parameters::default();
    assert_eq!(seed.compare(Binding { target: shapes[1].name, ..seed }), Err("target"));
    assert_eq!(seed.compare(Binding { model: untied.config(), ..seed }), Err("model"));
    assert_eq!(seed.compare(Binding { tokenizer: &wrong_tokenizer, ..seed }), Err("tokenizer"));
    assert_eq!(
        seed.compare(Binding {
            sampling: Sampling::Serial(RandomStream { seed: 92, counter: 0 }),
            ..seed
        }),
        Err("sampler")
    );
    assert_eq!(seed.compare(Binding { layers: &shapes[4].layers, ..seed }), Err("layers"));
    assert_eq!(seed.compare(Binding { parameters: &wrong_weights, ..seed }), Err("parameters"));
    assert_eq!(seed.compare(Binding { workload: CASES[1], ..seed }), Err("workload"));
    assert!(require_serial(&DecodeWork { head_scores: 1, ..DecodeWork::default() }).is_err());
}
