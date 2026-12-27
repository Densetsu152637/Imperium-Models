//! Offline comparison of the server's default packing and concept-aligned prefix packing.
//! Only synthetic regressions run in the normal test suite.

#[path = "prefix_quality/artifacts.rs"]
mod artifacts;
#[path = "prefix_quality/cases.rs"]
mod cases;
#[path = "prefix_quality/process.rs"]
mod process;
#[path = "prefix_quality/scoring.rs"]
mod scoring;

use std::env;
use std::fs::File;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

use cursus_server::engine::{Backend, Engine, GenRequest, planned_capacity};
use cursus_server::sampling::SamplingParams;
use serde::{Deserialize, Serialize};

use artifacts::{ARTIFACT_ENV, Artifacts, CONTEXT, Manifest};
use cases::{Arm, Case, Prompt, fixtures, pack};
use process::{MAX_RESULT_BYTES, read_bounded, run, verify_source};
use scoring::{Comparison, MAX_TOKENS, Outcome, Score, Summary, score};

const ARM_ENV: &str = "CURSUS_PREFIX_WORKER_ARM";
const WORKER_TEST: &str = "trained_prefix_quality_worker";
const RESULT_ENV: &str = "CURSUS_PREFIX_WORKER_RESULT";

#[derive(Debug, Deserialize, Serialize)]
enum WorkerError {
    Inputs(String),
    Evaluation(String),
    Invocation,
}

type WorkerResult = Result<ArmResult, WorkerError>;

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

fn run_arm(arm: Arm, artifacts: Artifacts) -> Result<ArmResult, String> {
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
            let [default, aligned] =
                pack(&vocab, &case, unit).map_err(|error| format!("{}: {error}", case.id))?;
            if [&default, &aligned]
                .iter()
                .any(|prompt| prompt.tokens.len().next_multiple_of(unit) > capacity - reserve)
            {
                return Err(format!("{} exceeds the paired context reservation", case.id));
            }
            let prompt = match arm {
                Arm::ServerDefault => default,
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

fn run_isolated(arm: Arm, timeout: Duration, with_artifacts: bool) -> Result<WorkerResult, String> {
    // Waiting for the process releases the engine and its asynchronous serving thread before the
    // next arm. A private bounded result file leaves stdin, stdout and stderr disconnected.
    let exe = env::current_exe().map_err(|_| "cannot locate the comparison test binary")?;
    let dir = tempfile::tempdir().map_err(|_| "cannot create a private result directory")?;
    let path = dir.path().join("result.json");
    let mut command = Command::new(exe);
    command
        .args(["--ignored", "--exact", WORKER_TEST])
        .env(ARM_ENV, arm.name())
        .env(RESULT_ENV, &path)
        .stdout(Stdio::null());
    if !with_artifacts {
        for name in ARTIFACT_ENV {
            command.env_remove(name);
            command.env_remove(name.replacen("CURSUS_", "NCM_", 1));
        }
    }
    run(&mut command, timeout).map_err(|error| format!("{} worker: {error}", arm.name()))?;
    let file = File::open(path).map_err(|_| "worker did not return a result")?;
    let payload = read_bounded(file)?;
    serde_json::from_slice(&payload).map_err(|_| "invalid worker result".into())
}

fn checked_arm(arm: Arm, expected: &Manifest) -> Result<ArmResult, String> {
    verify_source(&expected.revision)?;
    let result = run_isolated(arm, Duration::from_secs(900), true);
    verify_source(&expected.revision)?;
    let result = result?.map_err(|error| format!("{} worker: {error:?}", arm.name()))?;
    if &result.manifest != expected {
        return Err("the artifact manifest changed during comparison".into());
    }
    Ok(result)
}

fn report(manifest: &Manifest, default: &[Row], aligned: &[Row]) -> Result<Comparison, String> {
    let cases = fixtures();
    let total = cases.len();
    let matched = |rows: &[Row]| {
        rows.len() == total && rows.iter().zip(&cases).all(|(row, case)| row.id == case.id)
    };
    if !matched(default) || !matched(aligned) {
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
        "| Case | Default prompt/boundary/emitted | Default result | \
         Aligned prompt/boundary/emitted | Aligned result |"
    );
    println!("| --- | ---: | --- | ---: | --- |");
    let mut summary = Summary::default();
    for (d, a) in default.iter().zip(aligned) {
        println!(
            "| {} | {}/{}/{} | {:?} | {}/{}/{} | {:?} |",
            d.id,
            d.prompt_tokens,
            d.boundary,
            d.emitted,
            d.score.outcome,
            a.prompt_tokens,
            a.boundary,
            a.emitted,
            a.score.outcome,
        );
        summary.add(&d.score, &a.score);
    }
    println!("| Packing | Correct | Cases | Incomplete |");
    println!("| --- | ---: | ---: | ---: |");
    let default_correct = summary.default_correct;
    let default_incomplete = summary.default_incomplete;
    println!("| Server default | {default_correct} | {total} | {default_incomplete} |");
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
    let default = checked_arm(Arm::ServerDefault, &expected).expect("server-default arm");
    let aligned = checked_arm(Arm::Aligned, &expected).expect("aligned arm");
    let comparison = report(&expected, &default.rows, &aligned.rows).expect("complete paired rows");
    assert!(
        matches!(comparison, Comparison::Tied | Comparison::Higher),
        "trained packing comparison did not meet its quality criterion: {comparison:?}"
    );
}

#[test]
#[ignore = "internal worker launched by the offline comparison"]
fn trained_prefix_quality_worker() {
    let path = env::var_os(RESULT_ENV).expect("private comparison result path");
    let result = match env::var(ARM_ENV).as_deref() {
        Ok("server-default") => evaluate_worker(Arm::ServerDefault),
        Ok("aligned") => evaluate_worker(Arm::Aligned),
        _ => Err(WorkerError::Invocation),
    };
    let payload = serde_json::to_vec(&result).expect("serializable worker result");
    assert!(payload.len() as u64 <= MAX_RESULT_BYTES, "worker result exceeded the output limit");
    let mut file = File::options()
        .write(true)
        .create_new(true)
        .open(path)
        .expect("new private comparison result file");
    file.write_all(&payload).expect("write worker result");
}

fn evaluate_worker(arm: Arm) -> WorkerResult {
    let artifacts = Artifacts::from_env().map_err(WorkerError::Inputs)?;
    run_arm(arm, artifacts).map_err(WorkerError::Evaluation)
}

#[test]
fn worker_refuses_missing_artifacts_before_model_loading() {
    let result = run_isolated(Arm::ServerDefault, Duration::from_secs(10), false)
        .expect("worker launched and returned a structured result");
    assert!(matches!(
        result,
        Err(WorkerError::Inputs(reason)) if reason == "missing CURSUS_PREFIX_MANIFEST"
    ));
}
