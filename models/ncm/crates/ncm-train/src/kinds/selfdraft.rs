//! The self-draft adapter kind (arm 8f): trains the token decoder's mask embedding and low-rank
//! adapter on the autoregressive path's own greedy rollouts, everything else frozen.
//!
//! **Model.** The run file's arch is a hybrid with `draft_rank > 0`. The base is built without
//! the adapter, and `[kind_params] base = "runs/hybrid/last"` (a checkpoint directory of the
//! `hybrid` kind, loaded strictly) supplies its weights; without `base` the base keeps its random
//! weights (smoke runs). A fresh adapter of the arch's rank is then added and
//! [`HybridLm::train_draft_only`] freezes every other parameter, so the optimiser steps the
//! adapter alone and every other weight stays bit for bit what it was. The model type is the
//! hybrid kind's, so a checkpoint of this kind loads into either.
//!
//! **Data.** The `rollouts` mode reads the rollout file ([`crate::rollout`]) and hands each
//! micro-batch's rollouts and known prefix lengths to the forward pass, which runs the draft pass
//! on every block over memories built from the true text
//! ([`HybridLm::forward_train_draft`]); the loss is the negative log-likelihood of the rollout
//! tokens at the mask positions. Evaluation has no rollouts: it scores the true text with the
//! first half of each block known, so its figure is the draft pass's likelihood of true tokens,
//! not of rollouts.

use burn::tensor::{Device, FloatDType, Tensor};
use ncm_model::hybrid::{DraftTrain, HybridLm};

use super::hybrid::{HybridTrain, build_hybrid, ncm_config};
use crate::checkpoint::HostCheckpoint;
use crate::config::RunConfig;
use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::mode::{Batch, BlockMask, ModeRegistry, register_common};

pub struct SelfDraftKind;

/// What the forward pass returns: the draft likelihoods and the model the loss reads.
pub struct DraftOut {
    out: DraftTrain,
    lm: HybridLm,
}

impl TrainKind for SelfDraftKind {
    type Model = HybridTrain;
    type Out = DraftOut;

    const NAME: &'static str = "selfdraft";

    fn build(cfg: &RunConfig, device: &Device) -> Result<HybridTrain> {
        let ncm = ncm_config(cfg)?;
        let rank = ncm.hybrid.as_ref().map_or(0, |h| h.draft_rank);
        if rank == 0 {
            return Err(Error::Config(
                "kind `selfdraft` needs `[hybrid] draft_rank` above 0 in its arch".into(),
            ));
        }
        let mut base = ncm;
        base.hybrid.as_mut().expect("a hybrid arch").draft_rank = 0;
        let mut model = build_hybrid(&base, cfg, device)?;
        if let Some(dir) = cfg.kind_params.get("base").and_then(|v| v.as_str()) {
            model = HostCheckpoint::load_weights_into(std::path::Path::new(dir), model)?;
        }
        let HybridTrain { lm, ema } = model;
        Ok(HybridTrain { lm: lm.with_draft(rank, device).train_draft_only(), ema })
    }

    fn vocab_size(cfg: &RunConfig) -> Result<usize> {
        Ok(ncm_config(cfg)?.vocab_size)
    }

    fn forward(model: &HybridTrain, batch: &Batch, _mask: Option<&BlockMask>) -> DraftOut {
        let lm = &model.lm;
        let l = lm.config().block;
        let [b, n] = batch.input.dims();
        let (rollout, known) = match &batch.rollout {
            Some(r) => (r.tokens.clone(), r.known.clone()),
            None => (batch.input.clone(), vec![l / 2; b * (n / l)]),
        };
        let out = lm.forward_train_draft(batch.input.clone(), rollout, &known);
        DraftOut { out, lm: lm.clone() }
    }

    fn loss(out: &DraftOut, _batch: &Batch) -> Tensor<1> {
        out.lm.draft_loss(&out.out).cast(FloatDType::F32)
    }

    fn register_modes(reg: &mut ModeRegistry<Self>) {
        register_common(reg);
        crate::modes::register_selfdraft(reg);
    }
}
