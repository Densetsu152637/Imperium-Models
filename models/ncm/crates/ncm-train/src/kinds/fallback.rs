//! The fallback decoder design: [`NcmLm`] with k = 4 tokens per concept (no `[hybrid]` table),
//! trained on next-token cross-entropy over the tokens after the first concept.

use burn::tensor::{Device, Tensor};
use ncm_model::{Config, NcmLm, next_token_loss};

use crate::config::RunConfig;
use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::mode::{Batch, BlockMask, ModeRegistry, register_common};

pub struct FallbackKind;

/// What the forward pass returns: the logits for input tokens `k..seq`.
pub struct FallbackOut {
    /// `[b, seq - k, vocab]`.
    pub logits: Tensor<3>,
    /// Tokens per concept.
    pub k: usize,
}

fn ncm_config(cfg: &RunConfig) -> Result<ncm_model::NcmConfig> {
    match cfg.arch()? {
        Config::Ncm(c) if c.hybrid.is_none() => Ok(c),
        _ => Err(Error::Config(
            "kind `fallback` needs a `model = \"ncm\"` arch without a [hybrid] table".into(),
        )),
    }
}

impl TrainKind for FallbackKind {
    type Model = NcmLm;
    type Out = FallbackOut;

    const NAME: &'static str = "fallback";

    fn build(cfg: &RunConfig, device: &Device) -> Result<NcmLm> {
        Ok(NcmLm::new(&ncm_config(cfg)?, device))
    }

    fn vocab_size(cfg: &RunConfig) -> Result<usize> {
        Ok(ncm_config(cfg)?.vocab_size)
    }

    fn forward(model: &NcmLm, batch: &Batch, _mask: Option<&BlockMask>) -> FallbackOut {
        let n = batch.input.dims()[1];
        let logits = model.forward(batch.input.clone());
        let k = n - logits.dims()[1];
        FallbackOut { logits, k }
    }

    fn loss(out: &FallbackOut, batch: &Batch) -> Tensor<1> {
        // `logits[:, t - k]` predicts input token t, so the targets are input tokens k..seq.
        let n = batch.input.dims()[1];
        let target = batch.input.clone().narrow(1, out.k, n - out.k);
        next_token_loss(out.logits.clone(), target)
    }

    fn register_modes(reg: &mut ModeRegistry<Self>) {
        register_common(reg);
        crate::modes::register_fallback(reg);
    }
}
