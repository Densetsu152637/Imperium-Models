use burn::tensor::Device;
use cursus_data::princeps_source::{
    CheckedSource, SourceKind, Stage as SourceStage, check_local_source,
};
use cursus_model::imported::{NativeControl, NativeStatus};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    checkpoint::{ExpectedFrame, LockedJournal},
    device::{
        AdmittedFit, Backend, DeviceAdmission, FitBoundary, FitCheck, FitRequest, FitRoute,
        authorize_device,
    },
    evaluation::Decoded,
    ledger::MemoryLedger,
    manifest::{ArmId, Partition, Stage, sha256},
    operation::{Pending, guarded},
    state::{NativeOrigin, NativeReceipt, Observe, Operation, StopReason},
    trainer::{RunIo, storage_path},
};

/// Native-shaped artifact that passed the exact N-SOURCE stage and immutable local approval.
pub struct NativeSource {
    checked: CheckedSource,
    approval: String,
    resident_bytes: u64,
}

impl NativeSource {
    /// Checks the approved checkpoint/tokenizer pair before any device access. Test fixtures may
    /// use the explicit N-SOURCE correctness stage, while production requires pretrained control.
    pub fn check(
        plan: &Plan,
        authority: &dyn AuthorityProvider,
        manifest: &[u8],
        read: impl FnOnce() -> std::io::Result<(Vec<u8>, Vec<u8>)>,
    ) -> Result<Self> {
        plan.authorize(authority, Purpose::Evaluate)?;
        let approval = plan.run().control_sha256.clone();
        let mut expected = [0; 32];
        hex::decode_to_slice(&approval, &mut expected)
            .map_err(|_| Error::Admission("invalid native source pin"))?;
        let stage = if plan.run().stage == Stage::Synthetic && cfg!(test) {
            SourceStage::Correctness
        } else {
            SourceStage::PretrainedControl
        };
        let mut resident_bytes = 0;
        let checked = check_local_source(manifest, Some(expected), stage, || {
            plan.authorize(authority, Purpose::Evaluate).map_err(std::io::Error::other)?;
            let (checkpoint, tokenizer) = read()?;
            resident_bytes = (checkpoint.len() as u64).saturating_add(tokenizer.len() as u64);
            Ok((checkpoint, tokenizer))
        })?;
        Ok(Self { checked, approval, resident_bytes })
    }
}

/// Input was tokenized by both models from the same SHA-256-pinned literal bytes.
pub struct PairedTokens {
    pub sample_sha256: String,
    pub native_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    pub reference_sha256: String,
}

/// A candidate is explicitly unavailable unless its unchanged native control was admitted.
pub enum NativeOutcome {
    Unavailable,
    Replayed(Box<NativeReplay>),
}

/// Scored unchanged native checkpoint and independently identified same-byte tokenizer control.
pub struct NativeReplay {
    pub status: NativeStatus,
    pub source_revision: String,
    pub tokenizer_sha256: String,
    pub unchanged: Decoded,
    pub paired: PairedTokens,
}

/// The production reference uses the exact N-SOURCE 32k pin. The synthetic reference route is
/// compiled only for hosted unit tests and likewise requires an independently supplied pin.
#[derive(Clone, Copy)]
pub enum ReferenceTokenizer<'a> {
    Pinned(&'a [u8]),
    #[cfg(test)]
    Fixture {
        path: &'a std::path::Path,
        expected_sha256: &'a str,
    },
}

/// The source ID and literal bytes must match the cleared development partition.
pub struct NativeRequest<'a> {
    pub source_id: &'a str,
    pub sample: &'a str,
    pub steps: usize,
    pub reference: ReferenceTokenizer<'a>,
}

/// Independent fit and durable resource accounting for a native CPU invocation.
pub struct NativeLaunch<'a> {
    pub arm: ArmId,
    pub fit: &'a dyn FitCheck,
    pub io: RunIo<'a>,
}

/// Compares the unchanged native decoder on explicit CPU under an independently metered fit.
pub fn compare(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    source: Option<NativeSource>,
    request: NativeRequest<'_>,
    launch: NativeLaunch<'_>,
    write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
) -> Result<NativeOutcome> {
    plan.authorize(authority, Purpose::Evaluate)?;
    let NativeLaunch { arm, fit, io } = launch;
    let Some(source) = source else {
        let path = storage_path(io.checkpoint)?;
        let mut pending = begin_replay(plan, authority, arm, &path)?;
        let result = guarded(|| {
            pending.poll(io.observe)?;
            pending.record.native = Some(NativeReceipt::Absent);
            pending.measure_terminal(io.observe)?;
            pending.publish(
                || plan.authorize(authority, Purpose::Evaluate),
                || Ok(NativeOutcome::Unavailable),
            )
        });
        return pending.complete(&path, io.observe, result, None);
    };
    let sample_digest = sha256(request.sample.as_bytes());
    check_sample(plan, arm, &source, &request, &sample_digest)?;
    let status = match source.checked.kind() {
        SourceKind::InitializedFixture if cfg!(test) && plan.run().stage == Stage::Synthetic => {
            NativeStatus::Initialized
        }
        SourceKind::InitializedFixture => {
            return Err(Error::Admission("initialized native source is test-only"));
        }
        SourceKind::Pretrained => NativeStatus::Pretrained,
    };
    let capacity = [1, plan.run().max_eval_positions];
    let fit_request = FitRequest {
        invocation: "native-cpu-replay",
        device_index: 0,
        batch: capacity[0],
        tokens: capacity[1],
        resume: false,
        purpose: Purpose::Evaluate,
        extra_host_bytes: source.resident_bytes,
    };
    let fit = authorize_device(
        DeviceAdmission {
            plan,
            authority,
            arm,
            backend: Backend::Cpu,
            request: &fit_request,
            fit: Some(fit),
            route: FitRoute::NativeEvaluate,
            trial_step: None,
            checkpoint: Some(io.checkpoint),
        },
        write_ledger,
    )?;
    let context = ReplayContext { plan, authority, arm, fit: &fit, status };
    replay_admitted(context, source, request, sample_digest, io)
        .inspect_err(|error| fit.failed(error))
}

fn replay_admitted(
    context: ReplayContext<'_>,
    source: NativeSource,
    request: NativeRequest<'_>,
    sample_digest: String,
    io: RunIo<'_>,
) -> Result<NativeOutcome> {
    let fit = context.fit;
    let path = fit.storage.as_ref().ok_or(Error::Admission("approved replay path is absent"))?;
    context.authorize()?;
    let mut pending = begin_replay(context.plan, context.authority, context.arm, path)?;
    pending.record.cost.input_read_bytes = source.resident_bytes;
    let result = guarded(|| {
        let outcome = replay(&context, source, request, sample_digest, &mut pending, io.observe)?;
        pending.measure_terminal(io.observe)?;
        pending.publish(|| context.authorize_at(FitBoundary::Publication), || Ok(outcome))
    });
    if let Err(error) = &result {
        fit.failed(error);
    }
    pending.complete(path, io.observe, result, None)
}

fn begin_replay(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    arm: ArmId,
    path: &std::path::Path,
) -> Result<Pending> {
    let capacity = [1, plan.run().max_eval_positions];
    let locked = LockedJournal::open(path, plan, arm, capacity, ExpectedFrame::Exact(None))?;
    plan.authorize(authority, Purpose::Evaluate)?;
    Pending::begin(locked, path, plan.run().budget(arm), plan.run().stage, Operation::Native, 0, 0)
}

struct ReplayContext<'a> {
    plan: &'a Plan,
    authority: &'a dyn AuthorityProvider,
    arm: ArmId,
    fit: &'a AdmittedFit,
    status: NativeStatus,
}

impl ReplayContext<'_> {
    fn authorize(&self) -> Result<()> {
        self.authorize_at(FitBoundary::Use)
    }

    fn authorize_at(&self, boundary: FitBoundary) -> Result<()> {
        self.fit.check_at(self.plan, self.authority, Purpose::Evaluate, boundary)
    }
}

fn replay(
    context: &ReplayContext<'_>,
    source: NativeSource,
    request: NativeRequest<'_>,
    sample_digest: String,
    pending: &mut Pending,
    observe: &mut Observe<'_>,
) -> Result<NativeOutcome> {
    pending.poll(observe)?;
    context.authorize()?;
    let tokens = source.checked.causal_tokens(request.sample)?;
    let positions =
        tokens.len().checked_add(request.steps).ok_or(Error::Stop(StopReason::Resource))?;
    if positions > context.plan.run().max_eval_positions {
        return Err(Error::Stop(StopReason::Resource));
    }
    let origin = if context.status == NativeStatus::Pretrained {
        NativeOrigin::Pretrained
    } else {
        NativeOrigin::Initialized
    };
    let input_bytes = request.sample.len();
    let paired = pair(&source.checked, &request, sample_digest)?;
    context.authorize()?;
    let source_revision = source.checked.revision().into();
    let tokenizer_sha256 = sha256(source.checked.native_tokenizer_bytes());
    let weights = source.checked.into_weights();
    if weights.config != context.plan.run().arm(context.arm).model {
        pending.record.native =
            Some(NativeReceipt::Incompatible { origin, input_bytes, input_tokens: tokens.len() });
        return Ok(NativeOutcome::Unavailable);
    }
    let config = weights.config.clone();
    let schedules = vec![config.full_schedule(); positions - 1];
    let layout = cursus_model::looped::SequenceLayout::Streaming;
    let forecast = config.work(&schedules, layout, 4)?.forward_macs();
    pending.forecast(forecast)?;
    let mut attempted = 0;
    let unchanged = guarded(|| {
        let imported = {
            let _lock = crate::parameters::MODEL_INITIALIZE
                .lock()
                .map_err(|_| Error::Invalid("model initialization is poisoned"))?;
            context.authorize_at(FitBoundary::Allocation)?;
            NativeControl::restore(config.clone(), weights, &Device::flex())?
        };
        pending.record.prefill_tokens = Some(tokens.len());
        crate::evaluation::decode_checked(
            imported.model(),
            &tokens,
            request.steps,
            None,
            |position| {
                pending.poll(observe)?;
                context.authorize()?;
                attempted = position + 1;
                Ok(())
            },
        )
    });
    if attempted != 0 {
        let executed = config.work(&schedules[..attempted], layout, 4)?.forward_macs();
        pending.record.work.forward_macs = executed;
        pending.record.cost.work_macs = pending.record.cost.work_macs.max(executed);
    }
    let unchanged = unchanged?;
    pending.record.native = Some(NativeReceipt::Replayed {
        origin,
        input_bytes,
        input_tokens: tokens.len(),
        prefill_tokens: tokens.len(),
        answer_tokens: unchanged.generated.len(),
    });
    Ok(NativeOutcome::Replayed(Box::new(NativeReplay {
        status: context.status,
        source_revision,
        tokenizer_sha256,
        unchanged,
        paired,
    })))
}

fn check_sample(
    plan: &Plan,
    arm: ArmId,
    source: &NativeSource,
    request: &NativeRequest<'_>,
    digest: &str,
) -> Result<()> {
    if source.approval != plan.run().control_sha256
        || !plan
            .input()
            .sources
            .iter()
            .any(|src| src.id == request.source_id && src.sha256 == digest)
        || !plan.input().record_shards.iter().any(|shard| {
            shard.partition == Partition::Development
                && shard.source_ids.iter().any(|id| id == request.source_id)
        })
    {
        return Err(Error::Admission(
            "native sample is outside the exact cleared development source",
        ));
    }
    if request.steps == 0
        || request.steps > plan.run().max_decode_tokens
        || request.sample.is_empty()
        || request.sample.len() as u64 > plan.run().budget(arm).host_bytes
    {
        return Err(Error::Stop(StopReason::Resource));
    }
    Ok(())
}

fn pair(
    source: &CheckedSource,
    request: &NativeRequest<'_>,
    sample_sha256: String,
) -> Result<PairedTokens> {
    let (native_ids, target_ids, reference_sha256) = match request.reference {
        ReferenceTokenizer::Pinned(bytes) => {
            let pair = source.compare_reference_32k(bytes, request.sample.as_bytes())?;
            (pair.native_ids, pair.target_ids, hex::encode(pair.target_tokenizer_sha256))
        }
        #[cfg(test)]
        ReferenceTokenizer::Fixture { path, expected_sha256 } => {
            let bytes = std::fs::read(path)?;
            if sha256(&bytes) != expected_sha256 {
                return Err(Error::Admission("fixture reference pin differs"));
            }
            let tokenizer = cursus_data::tokenizer::load(path)
                .map_err(|_| Error::Invalid("fixture tokenizer"))?;
            if tokenizer.get_vocab_size(true) != 32_000 {
                return Err(Error::Invalid("fixture reference vocabulary"));
            }
            let tokenizer = cursus_data::tokenizer::RawText::new(&tokenizer)
                .map_err(|_| Error::Invalid("fixture reference BPE"))?;
            let target = tokenizer
                .encode(request.sample)
                .map_err(|_| Error::Invalid("fixture reference encode"))?;
            let native =
                source.causal_tokens(request.sample)?.into_iter().map(|id| id as u32).collect();
            (native, target, expected_sha256.into())
        }
    };
    Ok(PairedTokens { sample_sha256, native_ids, target_ids, reference_sha256 })
}
