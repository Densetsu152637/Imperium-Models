//! Ordinary Flex companions for the public integration probe-lifetime assertions.

#[path = "../../tests/common/owned_probe.rs"]
mod owned_probe;

use std::sync::mpsc;
use std::time::Duration;

use cursus_model::{TokConfig, tiny_tok};

use super::worker::{WorkError, WorkerOwner};
use super::*;
use crate::public_control::active as public_fault;
use crate::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer};
use owned_probe::ProbeLifetime;

const TIMEOUT: Duration = Duration::from_secs(30);

fn vocab() -> Arc<Vocab> {
    Arc::new(Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap())
}

fn options() -> EngineOptions {
    EngineOptions {
        config: Config::Tok(TokConfig { vocab_size: BYTE_TOKENIZER_SIZE, ..tiny_tok(8) }),
        ctx: 256,
        device: Device::flex(),
        device_name: "cpu".into(),
        dtype: FloatDType::F32,
        weights: None,
        seed: 3,
        prefill_chunk: 16,
        quant: None,
        speculate: false,
        prefix_reuse: true,
        warmup: false,
        slots: 1,
    }
}

fn request(vocab: &Vocab) -> GenRequest {
    GenRequest {
        prompt: vocab.encode("hello there").unwrap(),
        stable_prefix: 0,
        background: false,
        max_tokens: 4,
        sampling: SamplingParams::GREEDY,
        constraint: None,
        cancel: Default::default(),
    }
}

fn assert_scripted_loss(error: EngineError) {
    assert!(matches!(error, EngineError::DeviceLost(lost) if lost.reason == "scripted owner loss"));
}

#[test]
#[ignore = "isolated hosted companion for ordinary startup guard ownership"]
fn startup_guard_companion() {
    let (guard, witness) = ProbeLifetime::guard(false);
    let lost = witness.lost.clone();
    let result = Engine::spawn(1, vocab(), move |vocab| {
        let core = Core::build(options(), vocab, guard)?;
        lost.store(true, Ordering::Release);
        if public_fault("drop-startup-owner") {
            let error = core.check_pool(|| core.forget_kept()).expect_err("scripted startup loss");
            drop(core);
            return Err(error);
        }
        core.finish_startup(false)
    });
    assert_scripted_loss(result.err().expect("startup must return typed guard loss"));
    witness.assert_retained();
}

struct SequentialCompanion(Core);

impl WorkerOwner for SequentialCompanion {
    fn info(&self) -> &ModelInfo {
        &self.0.info
    }

    fn generate(
        &mut self,
        request: GenRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenStats, WorkError> {
        self.0.generate(request, cancel, on_token).map_err(WorkError::from)
    }

    fn quarantine(self) {
        if public_fault("drop-sequential-owner") {
            drop(self.0);
        } else {
            self.0.quarantine();
        }
    }
}

#[test]
#[ignore = "isolated hosted companion for ordinary sequential guard ownership"]
fn sequential_guard_companion() {
    let (guard, witness) = ProbeLifetime::guard(false);
    let engine = Engine::spawn_worker(1, vocab(), None, |vocab| {
        Core::build(options(), vocab, guard).map(SequentialCompanion)
    })
    .unwrap();
    engine.generate(request(engine.vocab()), &mut |_| true).unwrap();
    witness.lost.store(true, Ordering::Release);
    let error = engine.generate(request(engine.vocab()), &mut |_| true).unwrap_err();
    assert_scripted_loss(error);
    drop(engine);
    witness.assert_retained();
}

#[test]
#[ignore = "isolated hosted companion for healthy ordinary owner teardown"]
fn healthy_teardown_companion() {
    let (guard, witness) = ProbeLifetime::guard(false);
    std::thread::scope(|scope| {
        let (retired, completed) = mpsc::sync_channel(1);
        let (release, released) = mpsc::sync_channel(1);
        let worker = scope.spawn(move || {
            let vocab = vocab();
            let core = Core::build(options(), vocab.clone(), guard).unwrap();
            let input = request(&vocab);
            let cancel = input.cancel.clone();
            core.generate(input, &cancel, &mut |_| true).unwrap();
            // Keep the actual synthetic CPU core only for the planted lifetime error.
            let retained = public_fault("retain-healthy-owner").then_some(core);
            retired.try_send(()).unwrap();
            let _ = released.recv_timeout(TIMEOUT);
            drop(retained);
        });
        completed.recv_timeout(TIMEOUT).expect("companion must attempt healthy retirement");
        assert_eq!(witness.probe.strong_count(), 0, "healthy retirement retained the actual core");
        assert_eq!(witness.released.try_recv(), Ok(()));
        release.try_send(()).unwrap();
        worker.join().unwrap();
    });
}
