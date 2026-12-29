use std::cell::Cell;

use burn::tensor::Device;
use clap::Parser;

use super::*;
use crate::cli::ServingArgs;
use crate::testing::byte_tokenizer_json;
use cursus_guard::start::{Card, PciAddress};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    Config,
    Checkpoint,
    Tokenizer,
    Device,
    Reserve,
    Probe,
    Listener,
    Worker,
}

const EFFECT_COUNT: usize = Effect::Worker as usize + 1;

thread_local! {
    // Record each attempt on the calling thread before handing work to another owner.
    static EFFECTS: Cell<[usize; EFFECT_COUNT]> = const { Cell::new([0; EFFECT_COUNT]) };
    static FAULT: Cell<Option<Effect>> = const { Cell::new(None) };
}

pub(super) fn allows_effect(effect: Effect) -> bool {
    FAULT.with(|fault| fault.get() == Some(effect))
}

fn with_effect<T>(effect: Effect, apply: impl FnOnce() -> T) -> T {
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            FAULT.with(|fault| fault.set(None));
        }
    }
    let selected = match effect {
        Effect::Config => crate::public_control::active("added-config-before-refusal"),
        Effect::Tokenizer => crate::public_control::active("tokenizer-before-refusal"),
        _ => false,
    };
    if selected {
        FAULT.with(|fault| assert!(fault.replace(Some(effect)).is_none()));
    }
    let _disarm = Disarm;
    apply()
}

pub(super) fn entered(effect: Effect) {
    EFFECTS.with(|effects| {
        let mut counts = effects.get();
        counts[effect as usize] += 1;
        effects.set(counts);
    });
}

fn take() -> [usize; EFFECT_COUNT] {
    EFFECTS.with(|effects| effects.replace([0; EFFECT_COUNT]))
}

struct NoFreeVram;

impl GpuReader for NoFreeVram {
    fn used(&self) -> Result<PciAddress, String> {
        Ok(PciAddress(0, 1, 0))
    }

    fn cards(&self) -> Result<Vec<Card>, String> {
        Ok(vec![Card { address: PciAddress(0, 1, 0), clocks: Default::default(), free: Some(0) }])
    }
}

#[tokio::test]
async fn otherwise_valid_refusals_make_no_protected_attempt_at_real_effect_sites() {
    let dir = tempfile::tempdir().unwrap();
    let checkpoint = dir.path().join("weights.safetensors");
    let ModelConfig::Looped { config, .. } = ModelConfig::loop_tiny() else {
        unreachable!("loop-tiny is looped");
    };
    LoopLm::new(config, &Device::flex()).unwrap().save_checkpoint(&checkpoint).unwrap();
    let config = dir.path().join("config.toml");
    std::fs::write(&config, include_str!("../../../configs/loop-tiny.toml")).unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::write(&tokenizer, byte_tokenizer_json().to_string()).unwrap();

    let argv = [
        "cursus-server",
        "--model",
        checkpoint.to_str().unwrap(),
        "--device",
        "cpu",
        "--config",
        config.to_str().unwrap(),
        "--tokenizer",
        tokenizer.to_str().unwrap(),
        "--ctx-size",
        "32",
        "--port",
        "0",
    ];
    let added = format!("other={},config={}", checkpoint.display(), config.display());
    let machine = Machine::real();
    for extra in [&[][..], &["--add-model", added.as_str()][..]] {
        let request = ServingArgs::try_parse_from(
            argv.into_iter().chain(extra.iter().copied()).chain(["--cpu-vocab-suffix", "16"]),
        )
        .unwrap();
        let cli = &request.cli;
        let split = request.placement();
        let ordinary = plan(cli).unwrap();
        let positive_plan = take();
        assert!(positive_plan[Effect::Config as usize] > 0);
        assert!(positive_plan[Effect::Checkpoint as usize] > 0);

        if let Some(spec) = cli.add_models.first() {
            plan_added(cli, spec, ServingPlacement::Ordinary).unwrap();
            assert!(take()[Effect::Config as usize] > 0);
            let denied = with_effect(Effect::Config, || plan_added(cli, spec, split));
            assert!(denied.unwrap_err().starts_with("unsupported route"));
            assert_eq!(take(), [0; EFFECT_COUNT], "added split attempted a protected effect");
        }
        assert!(plan_with_placement(cli, split).unwrap_err().starts_with("unsupported route"));
        assert!(
            with_effect(Effect::Tokenizer, || {
                load_engine_with_placement(&ordinary, cli, DeviceGuard::default(), split)
            })
            .is_err()
        );
        assert!(start_on_with_placement(cli.clone(), &machine, split).await.is_err());
        assert_eq!(take(), [0; EFFECT_COUNT], "split load or start attempted a protected effect");

        let _engine = load_engine(&ordinary, cli, DeviceGuard::default()).unwrap();
        let load = take();
        for effect in [Effect::Tokenizer, Effect::Device, Effect::Worker] {
            assert!(load[effect as usize] > 0);
        }
    }
    let ordinary = Cli::try_parse_from(argv).unwrap();
    let header = Cli { config: None, tokenizer: None, ..ordinary.clone() };
    plan(&header).expect("read the actual checkpoint header and find the tokenizer");
    let attempts = take();
    assert!(attempts[Effect::Checkpoint as usize] >= 2);
    assert_eq!(attempts[Effect::Tokenizer as usize], 1);

    let gpu = Cli { device: Some(DeviceArg::Cuda), ..ordinary.clone() };
    let denied_gpu = Machine { reader: Box::new(NoFreeVram), probe: Arc::new(BurnProbe) };
    assert!(start_on(gpu, &denied_gpu).await.err().unwrap().contains("not starting on the GPU"));
    let attempts = take();
    assert_eq!(attempts[Effect::Probe as usize], 1);
    assert_eq!(attempts[Effect::Device as usize], 0);
    let running = start_on(ordinary, &machine).await.unwrap();
    let start = take();
    for effect in [Effect::Reserve, Effect::Listener, Effect::Worker] {
        assert!(start[effect as usize] > 0);
    }
    tokio::time::timeout(Duration::from_secs(30), running.stop()).await.unwrap().unwrap();
}
