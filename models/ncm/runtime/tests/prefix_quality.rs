//! Offline comparison of explicit left padding and concept-aligned prefix packing.
//! Only the synthetic packing and scoring regressions run in the normal test suite.

#[path = "prefix_quality/artifacts.rs"]
mod artifacts;
#[path = "prefix_quality/cases.rs"]
mod cases;
#[path = "prefix_quality/scoring.rs"]
mod scoring;

use std::env;
use std::process::{Command, Stdio};

use ncm_server::engine::{Backend, Engine, GenRequest, planned_capacity};
use ncm_server::sampling::SamplingParams;
use serde::{Deserialize, Serialize};

use artifacts::{Artifacts, CONTEXT, Manifest};
use cases::{Arm, Case, Prompt, fixtures, pack};
use scoring::{Comparison, MAX_TOKENS, Outcome, Score, Summary, score};

const ARM_ENV: &str = "NCM_PREFIX_WORKER_ARM";
const WORKER_TEST: &str = "trained_prefix_quality_worker";
const RESULT_MARKER: &str = "NCM_PREFIX_QUALITY_RESULT ";

#[derive(Debug, Deserialize, Serialize)]
struct Row {
    id: String,
    prompt_tokens: usize,
    boundary: usize,
    emitted: usize,
    score: Score,
}

#[derive(Debug, Deserialize, Serialize)]
struct ArmResult {
    manifest: Manifest,
    rows: Vec<Row>,
}

fn generate(engine: &Engine, case: &Case, prompt: Prompt) -> Row {
    let prompt_tokens = prompt.tokens.len();
    let request = GenRequest {
        prompt: prompt.tokens,
        stable_prefix: prompt.boundary,
        background: false,
        max_tokens: MAX_TOKENS,
        sampling: SamplingParams { seed: Some(0), ..SamplingParams::GREEDY },
        constraint: None,
        cancel: Default::default(),
    };
    let mut tokens = Vec::with_capacity(MAX_TOKENS);
    let result = engine.generate(request, &mut |token| {
        tokens.push(token);
        true
    });
    let score = match result {
        Ok(stats)
            if stats.prompt_tokens == prompt_tokens
                && stats.completion_tokens == tokens.len()
                && stats.cached_tokens == 0 =>
        {
            score(engine.vocab(), &tokens, stats.finish, case.expected)
        }
        _ => Score::incomplete(Outcome::EngineError),
    };
    Row {
        id: case.id.into(),
        prompt_tokens,
        boundary: prompt.boundary,
        emitted: tokens.len(),
        score,
    }
}

fn run_arm(arm: Arm) -> Result<ArmResult, String> {
    let artifacts = Artifacts::from_env()?;
    let (config, vocab) = artifacts.load_inputs()?;
    let unit = config.unit();
    let capacity = planned_capacity(&config, CONTEXT);
    // EOC can consume a concept without emitting a token. The engine stops after 16 consecutive
    // empty concepts. Reserve that many concepts before every budgeted token and before stop.
    let reserve = (MAX_TOKENS + 1).saturating_mul(16).saturating_mul(unit);
    if reserve >= capacity {
        return Err("the model's concept size leaves too little room in the fixed context".into());
    }
    let prompts: Vec<_> = fixtures()
        .into_iter()
        .map(|case| {
            let [left, aligned] =
                pack(&vocab, &case, unit).map_err(|error| format!("{}: {error}", case.id))?;
            if [&left, &aligned]
                .iter()
                .any(|prompt| prompt.tokens.len().next_multiple_of(unit) > capacity - reserve)
            {
                return Err(format!("{} exceeds the paired context reservation", case.id));
            }
            let prompt = match arm {
                Arm::LeftPadded => left,
                Arm::Aligned => aligned,
            };
            Ok((case, prompt))
        })
        .collect::<Result<_, String>>()?;
    let engine = artifacts.engine(config, vocab)?;
    let rows = prompts.into_iter().map(|(case, prompt)| generate(&engine, &case, prompt)).collect();
    drop(engine);
    artifacts.verify()?;
    Ok(ArmResult { manifest: artifacts.manifest, rows })
}

fn run_isolated(arm: Arm) -> Result<ArmResult, String> {
    // Engine Drop closes the queue, and the serving worker exits asynchronously. Completing the
    // child process ensures its engine and CPU allocations are gone before loading the next arm.
    let exe = env::current_exe().map_err(|_| "cannot locate the comparison test binary")?;
    let output = Command::new(exe)
        .args(["--ignored", "--exact", WORKER_TEST, "--nocapture"])
        .env(ARM_ENV, arm.name())
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_err(|_| format!("cannot start the {} worker", arm.name()))?;
    if !output.status.success() {
        return Err(format!("{} worker exited with {}", arm.name(), output.status));
    }
    let stdout = String::from_utf8(output.stdout).map_err(|_| "invalid worker output")?;
    let payload = stdout
        .lines()
        .find_map(|line| line.strip_prefix(RESULT_MARKER))
        .ok_or("worker did not return a comparison result")?;
    serde_json::from_str::<Result<ArmResult, String>>(payload)
        .map_err(|_| "invalid worker result".to_string())?
}

fn report(manifest: &Manifest, left: &[Row], aligned: &[Row]) -> Result<Comparison, String> {
    let cases = fixtures();
    let total = cases.len();
    let matched = |rows: &[Row]| {
        rows.len() == total && rows.iter().zip(&cases).all(|(row, case)| row.id == case.id)
    };
    if !matched(left) || !matched(aligned) {
        return Err("incomplete or mismatched case results".into());
    }
    println!("Git revision {}", manifest.revision);
    println!("Training step {}", manifest.training_step);
    println!("Weights SHA-256 {}", manifest.weights_sha256);
    println!("Tokenizer SHA-256 {}", manifest.tokenizer_sha256);
    println!("Config SHA-256 {}", manifest.config_sha256);
    println!(
        "CPU/F32 | one slot | cold cache | greedy seed 0 | context {CONTEXT} | budget {MAX_TOKENS}"
    );
    println!(
        "| Case | Left prompt/boundary/emitted | Left result | \
         Aligned prompt/boundary/emitted | Aligned result |"
    );
    println!("| --- | ---: | --- | ---: | --- |");
    let mut summary = Summary::default();
    for (l, a) in left.iter().zip(aligned) {
        println!(
            "| {} | {}/{}/{} | {:?} | {}/{}/{} | {:?} |",
            l.id,
            l.prompt_tokens,
            l.boundary,
            l.emitted,
            l.score.outcome,
            a.prompt_tokens,
            a.boundary,
            a.emitted,
            a.score.outcome,
        );
        summary.add(&l.score, &a.score);
    }
    println!("| Packing | Correct | Cases | Incomplete |");
    println!("| --- | ---: | ---: | ---: |");
    println!("| Left-padded | {} | {total} | {} |", summary.left_correct, summary.left_incomplete);
    let aligned_correct = summary.aligned_correct;
    let aligned_incomplete = summary.aligned_incomplete;
    println!("| Aligned | {aligned_correct} | {total} | {aligned_incomplete} |");
    println!(
        "Paired gains {} | losses {} | both correct {} | both wrong {} | \
         identical visible answers {}",
        summary.gains,
        summary.losses,
        summary.both_correct,
        summary.both_wrong,
        summary.answer_agreements,
    );
    let comparison = summary.comparison();
    println!("Comparison {comparison:?}");
    Ok(comparison)
}

#[test]
#[ignore = "requires an approved local trained checkpoint, tokenizer, config and manifest"]
fn trained_prefix_quality() {
    let expected = Artifacts::from_env().expect("approved local trained artifact inputs").manifest;
    let left = run_isolated(Arm::LeftPadded).expect("left-padded arm");
    let aligned = run_isolated(Arm::Aligned).expect("aligned arm");
    assert!(
        left.manifest == expected && aligned.manifest == expected,
        "the artifact manifest changed during comparison"
    );
    let comparison = report(&expected, &left.rows, &aligned.rows).expect("complete paired rows");
    assert!(
        matches!(comparison, Comparison::Tied | Comparison::Higher),
        "trained packing comparison did not meet its quality criterion: {comparison:?}"
    );
}

#[test]
#[ignore = "internal worker launched by the offline comparison"]
fn trained_prefix_quality_worker() {
    let result = match env::var(ARM_ENV).as_deref() {
        Ok("left-padded") => run_arm(Arm::LeftPadded),
        Ok("aligned") => run_arm(Arm::Aligned),
        _ => Err("launch the trained_prefix_quality comparison".into()),
    };
    let payload = serde_json::to_string(&result).expect("serializable worker result");
    println!("\n{RESULT_MARKER}{payload}");
}
