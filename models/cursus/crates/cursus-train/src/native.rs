use burn::tensor::Device;
use cursus_data::princeps_source::{
    CheckedSource, SourceKind, Stage as SourceStage, check_local_source,
};
use cursus_model::imported::{NativeControl, NativeStatus};

use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    device::{Backend, FitCheck, FitRequest, authorize_device, recheck},
    evaluation::Decoded,
    ledger::MemoryLedger,
    manifest::{ArmId, Partition, Stage, sha256},
    state::StopReason,
};

/// Native-shaped artifact that passed the exact N-SOURCE stage and immutable local approval.
pub struct NativeSource {
    checked: CheckedSource,
    approval: String,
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
        let checked = check_local_source(manifest, Some(expected), stage, || {
            plan.authorize(authority, Purpose::Evaluate).map_err(std::io::Error::other)?;
            read()
        })?;
        Ok(Self { checked, approval })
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

/// Compares the unchanged native decoder on explicit CPU, behind the same one-use fit gate.
/// A missing or incompatible checkpoint cannot substitute an initialized model.
pub fn compare(
    plan: &Plan,
    authority: &dyn AuthorityProvider,
    arm: ArmId,
    source: Option<NativeSource>,
    request: NativeRequest<'_>,
    fit: &dyn FitCheck,
    write_ledger: impl FnOnce(&MemoryLedger) -> Result<()>,
) -> Result<NativeOutcome> {
    plan.authorize(authority, Purpose::Evaluate)?;
    let Some(source) = source else {
        return Ok(NativeOutcome::Unavailable);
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
    let tokens = source.checked.causal_tokens(request.sample)?;
    let positions =
        tokens.len().checked_add(request.steps).ok_or(Error::Stop(StopReason::Resource))?;
    if positions > plan.run().max_eval_positions {
        return Err(Error::Stop(StopReason::Resource));
    }
    let paired = pair(&source.checked, &request, sample_digest)?;
    let revision = source.checked.revision().into();
    let tokenizer_sha256 = sha256(source.checked.native_tokenizer_bytes());
    let weights = source.checked.into_weights();
    if weights.config != plan.run().arm(arm).model {
        return Ok(NativeOutcome::Unavailable);
    }
    let config = weights.config.clone();
    let schedule = config.full_schedule();
    let forecast = config.work(
        &vec![schedule; positions - 1],
        cursus_model::looped::SequenceLayout::Streaming,
        4,
    )?;
    if forecast.forward_macs() > plan.run().budget(arm).work_macs {
        return Err(Error::Stop(StopReason::Work));
    }
    let fit_request = FitRequest {
        invocation: "native-cpu-replay",
        device_index: 0,
        batch: 1,
        tokens: positions,
        resume: false,
        purpose: Purpose::Evaluate,
        extra_host_bytes: weights.tensors.len() as u64,
    };
    let fit = authorize_device(
        plan,
        authority,
        arm,
        Backend::Cpu,
        &fit_request,
        Some(fit),
        write_ledger,
    )?;
    recheck(plan, authority, Purpose::Evaluate, fit.expires)?;
    let unchanged = cursus_guard::loss::catch_device_loss(|| -> Result<Decoded> {
        let imported = NativeControl::restore(config, weights, &Device::flex())?;
        let start = std::time::Instant::now();
        crate::evaluation::decode_checked(imported.model(), &tokens, request.steps, None, |_| {
            recheck(plan, authority, Purpose::Evaluate, fit.expires)?;
            if start.elapsed().as_millis() > u128::from(plan.run().budget(arm).wall_ms) {
                return Err(Error::Stop(StopReason::Wall));
            }
            Ok(())
        })
    })
    .map_err(|_| Error::Stop(StopReason::DeviceLost))??;
    Ok(NativeOutcome::Replayed(Box::new(NativeReplay {
        status,
        source_revision: revision,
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
