//! Production admission for mixed placement, exercised through library and binary entry points.

use std::process::{Child, Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use burn::tensor::Device;
use clap::Parser;
use cursus_guard::loss::DeviceLost;
use cursus_guard::probe::{BurnProbe, DeviceProbe};
use cursus_guard::start::{Card, GpuReader, PciAddress};
use cursus_model::looped::LoopLm;
use cursus_server::app::{
    LoadError, Machine, check_serving_route, load_engine, load_engine_with_placement, plan,
    plan_with_placement, run_with_placement, start_on, start_on_with_placement,
    start_with_placement,
};
use cursus_server::cli::{Cli, ServingArgs};
use cursus_server::engine::{Backend, DeviceGuard, EngineError};
use cursus_server::model_config::ModelConfig;
use cursus_server::testing::byte_tokenizer_json;

const TIMEOUT: Duration = Duration::from_secs(30);
const REFUSAL: &str = "unsupported route: split vocabulary serving is unavailable";

#[derive(Default)]
struct Effects {
    reads: AtomicUsize,
    sync: AtomicUsize,
    reserve: AtomicUsize,
    release: AtomicUsize,
}

impl Effects {
    fn counts(&self) -> [usize; 4] {
        [&self.reads, &self.sync, &self.reserve, &self.release].map(|n| n.load(Ordering::Acquire))
    }
}

struct Reader(Arc<Effects>);

impl GpuReader for Reader {
    fn used(&self) -> Result<PciAddress, String> {
        self.0.reads.fetch_add(1, Ordering::AcqRel);
        Ok(PciAddress(0, 1, 0))
    }

    fn cards(&self) -> Result<Vec<Card>, String> {
        self.0.reads.fetch_add(1, Ordering::AcqRel);
        Ok(vec![Card { address: PciAddress(0, 1, 0), clocks: Default::default(), free: Some(0) }])
    }
}

impl DeviceProbe for Effects {
    fn sync(&self, device: &Device) -> Result<(), DeviceLost> {
        self.sync.fetch_add(1, Ordering::AcqRel);
        BurnProbe.sync(device)
    }

    fn reserved(&self, _: &Device) -> Option<u64> {
        self.reserve.fetch_add(1, Ordering::AcqRel);
        Some(0)
    }

    fn release_unused(&self, _: &Device) {
        self.release.fetch_add(1, Ordering::AcqRel);
    }
}

struct Launch {
    directory: tempfile::TempDir,
}

impl Launch {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let ModelConfig::Looped { config, .. } = ModelConfig::loop_tiny() else {
            unreachable!("loop-tiny is looped");
        };
        LoopLm::new(config, &Device::flex())
            .unwrap()
            .save_checkpoint(&directory.path().join("loop.safetensors"))
            .unwrap();
        std::fs::write(directory.path().join("tokenizer.json"), byte_tokenizer_json().to_string())
            .unwrap();
        Self { directory }
    }

    fn arguments(&self, inherited: bool, device: &str) -> Vec<String> {
        let path = self.directory.path().join("loop.safetensors");
        let mut args = vec![
            "--model".into(),
            path.display().to_string(),
            "--device".into(),
            device.into(),
            "--dtype".into(),
            "f32".into(),
            "--ctx-size".into(),
            "64".into(),
            "--port".into(),
            "0".into(),
        ];
        if inherited {
            args.extend(["--add-model".into(), format!("second={}", path.display())]);
        }
        args
    }
}

fn parse(args: &[String], extra: &[&str]) -> ServingArgs {
    ServingArgs::try_parse_from(
        ["cursus-server"]
            .into_iter()
            .chain(args.iter().map(String::as_str))
            .chain(extra.iter().copied()),
    )
    .unwrap()
}

fn assert_unsupported<T>(result: Result<T, LoadError>) {
    let Err(LoadError::Engine(EngineError::Unsupported(message))) = result else {
        panic!("split request must report the unsupported route category");
    };
    assert_eq!(message, REFUSAL);
}

#[tokio::test]
async fn public_planning_start_and_direct_load_refuse_before_protected_effects() {
    let fixture = Launch::new();
    let effects = Arc::new(Effects::default());
    let machine = Machine { reader: Box::new(Reader(effects.clone())), probe: effects.clone() };
    let guard = DeviceGuard { probe: effects.clone(), cap: Some(1 << 20) };
    for inherited in [false, true] {
        let args = fixture.arguments(inherited, "cpu");
        let ordinary = parse(&args, &[]).cli;
        let mut ready_plan = plan(&ordinary).unwrap();
        let split = parse(&args, &["--cpu-vocab-suffix", "32"]);
        let placement = split.placement();
        assert_unsupported(check_serving_route(placement));
        assert_eq!(plan_with_placement(&split.cli, placement).unwrap_err(), REFUSAL);
        assert_eq!(
            start_with_placement(split.cli.clone(), placement).await.err().unwrap(),
            REFUSAL
        );
        assert_eq!(
            start_on_with_placement(split.cli.clone(), &machine, placement).await.err().unwrap(),
            REFUSAL
        );
        let exit = tokio::time::timeout(
            TIMEOUT,
            run_with_placement(split.cli.clone(), &machine, placement),
        )
        .await
        .unwrap();
        assert_eq!(exit, std::process::ExitCode::FAILURE);
        assert_unsupported(load_engine_with_placement(
            &ready_plan,
            &split.cli,
            guard.clone(),
            placement,
        ));

        // The direct loader can receive a plan unrelated to its new CLI. If it touches
        // the supplied tokenizer, this known-missing file changes the error category.
        ready_plan.tokenizer = Some(fixture.directory.path().join("missing-tokenizer.json"));
        assert_unsupported(load_engine_with_placement(
            &ready_plan,
            &split.cli,
            guard.clone(),
            placement,
        ));

        assert!(matches!(
            load_engine(&ready_plan, &ordinary, guard.clone()),
            Err(LoadError::Engine(_))
        ));

        let gpu = fixture.arguments(inherited, "cuda");
        let gpu_split = parse(&gpu, &["--cpu-vocab-suffix", "32"]);
        let placement = gpu_split.placement();
        assert_eq!(
            start_on_with_placement(gpu_split.cli, &machine, placement).await.err().unwrap(),
            REFUSAL
        );
        assert_eq!(effects.counts(), [0, 0, 0, 0]);

        let bad_config = fixture.directory.path().join("missing-config.toml");
        let bad_config = bad_config.to_str().unwrap();
        let poisoned = parse(&args, &["--config", bad_config, "--cpu-vocab-suffix", "32"]);
        assert_eq!(plan_with_placement(&poisoned.cli, poisoned.placement()).unwrap_err(), REFUSAL);
        let ordinary_bad = parse(&args, &["--config", bad_config]);
        assert!(plan(&ordinary_bad.cli).unwrap_err().contains("cannot read"));
    }

    let gpu = parse(&fixture.arguments(false, "cuda"), &[]);
    let error = start_on(gpu.cli, &machine)
        .await
        .err()
        .expect("the reader sentinel must stop GPU preflight");
    assert!(error.contains("not starting on the GPU"), "{error}");
    assert_eq!(effects.counts(), [2, 0, 0, 0]);

    let ordinary = parse(&fixture.arguments(false, "cpu"), &[]).cli;
    let engine = load_engine(&plan(&ordinary).unwrap(), &ordinary, guard).unwrap();
    assert_eq!(engine.info().arch, "looped");
    assert_eq!(effects.counts(), [2, 1, 1, 0]);
    let running = start_on(ordinary, &machine).await.unwrap();
    let client = reqwest::Client::builder().no_proxy().timeout(TIMEOUT).build().unwrap();
    let url = format!("http://{}/health", running.addr);
    tokio::time::timeout(TIMEOUT, async {
        loop {
            if client.get(&url).send().await.unwrap().status().is_success() {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("ordinary CPU model must reach readiness");
    tokio::time::timeout(TIMEOUT, running.stop()).await.unwrap().unwrap();
}

#[test]
fn binary_refuses_valid_split_before_listener_and_distinguishes_malformed_rows() {
    let fixture = Launch::new();
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port().to_string();
    for inherited in [false, true] {
        let mut args = fixture.arguments(inherited, "cpu");
        let flag = args.iter().position(|arg| arg == "--port").unwrap();
        if inherited
            && std::env::var("CURSUS_PUBLIC_CONTROL").as_deref() == Ok("inherited-port-input")
        {
            *args.last_mut().unwrap() = port.clone();
        } else {
            args[flag + 1] = port.clone();
        }

        let output = cli_output(&args, &["--cpu-vocab-suffix", "32"]);
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(
            output.status.code(),
            Some(1),
            "valid split exit (inherited={inherited}): {stderr}"
        );
        assert!(
            stderr.contains(REFUSAL),
            "valid split refusal text (inherited={inherited}): {stderr}"
        );
        assert!(!stderr.contains("listening on") && !stderr.contains("cannot listen"), "{stderr}");

        let output = cli_output(&args, &["--cpu-vocab-suffix", "0"]);
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(2), "{stderr}");
        assert!(stderr.contains("--cpu-vocab-suffix") && !stderr.contains(REFUSAL), "{stderr}");

        let output = cli_output(&args, &[]);
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains("cannot listen"), "{stderr}");
    }
}

struct Process(Option<Child>);

impl Drop for Process {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn cli_output(args: &[String], extra: &[&str]) -> Output {
    let mut child = Process(Some(
        Command::new(env!("CARGO_BIN_EXE_cursus-server"))
            .args(args)
            .args(extra)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    ));
    let deadline = Instant::now() + TIMEOUT;
    while child.0.as_mut().unwrap().try_wait().unwrap().is_none() {
        assert!(Instant::now() < deadline, "CLI refused to retire");
        std::thread::sleep(Duration::from_millis(10));
    }
    child.0.take().unwrap().wait_with_output().unwrap()
}

#[test]
fn preexisting_exhaustive_cli_literals_still_compile() {
    let old = Cli::try_parse_from(["cursus-server", "--random-weights"]).unwrap();
    let Cli {
        model,
        tokenizer,
        config,
        arch,
        depth,
        readout,
        random_weights,
        weights_seed,
        host,
        port,
        ctx_size,
        parallel,
        add_models,
        vram_budget_mib,
        gpu,
        device,
        dtype,
        alias,
        temp,
        top_k,
        top_p,
        prefill_chunk,
        speculate,
        no_prefix_reuse,
        no_warmup,
        kernel_cache_dir,
        no_kernel_cache,
        quant,
        quant_group,
        dense_head,
        vision_components,
        vision_expert_url,
        vision_expert_model,
        n_gpu_layers,
        cache_type_k,
        cache_type_v,
        jinja,
        mmproj,
        threads,
        threads_batch,
        batch_size,
        ubatch_size,
        flash_attn,
        no_mmap,
        mlock,
        no_webui,
        cont_batching,
        no_context_shift,
        metrics,
    } = old;
    let rebuilt = Cli {
        model,
        tokenizer,
        config,
        arch,
        depth,
        readout,
        random_weights,
        weights_seed,
        host,
        port,
        ctx_size,
        parallel,
        add_models,
        vram_budget_mib,
        gpu,
        device,
        dtype,
        alias,
        temp,
        top_k,
        top_p,
        prefill_chunk,
        speculate,
        no_prefix_reuse,
        no_warmup,
        kernel_cache_dir,
        no_kernel_cache,
        quant,
        quant_group,
        dense_head,
        vision_components,
        vision_expert_url,
        vision_expert_model,
        n_gpu_layers,
        cache_type_k,
        cache_type_v,
        jinja,
        mmproj,
        threads,
        threads_batch,
        batch_size,
        ubatch_size,
        flash_attn,
        no_mmap,
        mlock,
        no_webui,
        cont_batching,
        no_context_shift,
        metrics,
    };
    assert!(plan(&rebuilt).is_ok());
}
