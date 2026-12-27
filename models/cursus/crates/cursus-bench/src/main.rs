use std::process::ExitCode;

use clap::Parser;
use cursus_bench::train_step::{self, TrainStepCli};
use cursus_bench::{Cli, DeviceChoice, run};
use cursus_guard::loss::{DEVICE_LOST_EXIT, DeviceLost, catch_device_loss};
use cursus_guard::start::{GpuArgs, Load, check_start, system_reader};
use cursus_guard::training::{GuardConfig, GuardError};

/// Checks the card before it is touched ([`check_start`]) and prints what is worth knowing;
/// returns the pool's cap, at most `limit`. Both measurements load the card fully.
fn start_gpu(args: &GpuArgs, limit: Option<u64>) -> Result<Option<u64>, String> {
    let start = check_start(system_reader().as_ref(), args, Load::Full, limit)?;
    for warning in &start.warnings {
        eprintln!("cursus-bench: {warning}");
    }
    Ok(start.cap)
}

/// `train-step` under the training guard, its memory capped by what is free on the card.
fn train_step(cli: &TrainStepCli) -> Result<serde_json::Value, GuardError> {
    let mut config = GuardConfig::from_env();
    if cfg!(feature = "cuda") {
        config.vram_cap = start_gpu(&cli.gpu, config.vram_cap).map_err(GuardError::Stopped)?;
    }
    catch_device_loss(|| train_step::run(cli, config))?
}

/// Ends the process after a lost device without waiting for its threads or freeing what is still
/// held. A run that returned or unwound with the loss has already dropped its model.
fn exit_lost(lost: DeviceLost) -> ! {
    eprintln!("cursus-bench: {lost}");
    std::process::exit(DEVICE_LOST_EXIT.into())
}

fn main() -> ExitCode {
    // `cursus-bench train-memory [flags]`: the training-memory estimate (no GPU).
    let args: Vec<String> = std::env::args().collect();
    // `cursus-bench train-step [flags]`: the hybrid's measured training step time.
    if args.get(1).map(String::as_str) == Some("train-step") {
        let rest = std::iter::once(args[0].clone()).chain(args[2..].iter().cloned());
        let cli = TrainStepCli::parse_from(rest);
        let payload = match train_step(&cli) {
            Ok(payload) => payload,
            Err(GuardError::Lost(lost)) => exit_lost(lost),
            Err(stopped) => {
                eprintln!("cursus-bench: {stopped}");
                return ExitCode::FAILURE;
            }
        };
        if let Some(path) = &cli.json {
            let text = serde_json::to_string_pretty(&payload).expect("serialisable");
            if let Err(e) = std::fs::write(path, text) {
                eprintln!("cursus-bench: cannot write {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }
    if args.get(1).map(String::as_str) == Some("train-memory") {
        let rest = std::iter::once(args[0].clone()).chain(args[2..].iter().cloned());
        let cli = cursus_bench::train_memory::TrainMemoryCli::parse_from(rest);
        let payload = cursus_bench::train_memory::run(&cli);
        if let Some(path) = &cli.json {
            let text = serde_json::to_string_pretty(&payload).expect("serialisable");
            if let Err(e) = std::fs::write(path, text) {
                eprintln!("cursus-bench: cannot write {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }
    // `cursus-bench predict [flags]`: the latency model's decode-speed predictions (no GPU).
    if args.get(1).map(String::as_str) == Some("predict") {
        let rest = std::iter::once(args[0].clone()).chain(args[2..].iter().cloned());
        let cli = cursus_bench::predict::PredictCli::parse_from(rest);
        let payload = cursus_bench::predict::run(&cli);
        if let Some(path) = &cli.json {
            let text = serde_json::to_string_pretty(&payload).expect("serialisable");
            if let Err(e) = std::fs::write(path, text) {
                eprintln!("cursus-bench: cannot write {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }
    let cli = Cli::parse();
    if cfg!(feature = "cuda")
        && cli.device == DeviceChoice::Cuda
        && let Err(message) = start_gpu(&cli.gpu, None)
    {
        eprintln!("cursus-bench: {message}");
        return ExitCode::FAILURE;
    }
    match catch_device_loss(|| run(&cli)).unwrap_or_else(|lost| exit_lost(lost)) {
        Ok(payload) => {
            if let Some(path) = &cli.json {
                let text = serde_json::to_string_pretty(&payload).expect("serialisable");
                if let Err(e) = std::fs::write(path, text) {
                    eprintln!("cursus-bench: cannot write {}: {e}", path.display());
                    return ExitCode::FAILURE;
                }
            }
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("cursus-bench: {message}");
            ExitCode::FAILURE
        }
    }
}
