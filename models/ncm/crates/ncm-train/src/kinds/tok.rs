//! The token baseline: [`TokenLm`] trained on next-token cross-entropy.

use burn::tensor::{Device, Tensor};
use ncm_model::{Config, TokenLm, next_token_loss};

use crate::config::RunConfig;
use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::mode::{Batch, BlockMask, ModeRegistry, register_common};

pub struct TokKind;

fn tok_config(cfg: &RunConfig) -> Result<ncm_model::TokConfig> {
    match cfg.arch()? {
        Config::Tok(c) => Ok(c),
        Config::Ncm(_) => Err(Error::Config("kind `tok` needs a `model = \"tok\"` arch".into())),
    }
}

impl TrainKind for TokKind {
    type Model = TokenLm;
    /// Logits `[b, seq, vocab]`.
    type Out = Tensor<3>;

    const NAME: &'static str = "tok";

    fn build(cfg: &RunConfig, device: &Device) -> Result<TokenLm> {
        Ok(TokenLm::new(&tok_config(cfg)?, device))
    }

    fn vocab_size(cfg: &RunConfig) -> Result<usize> {
        Ok(tok_config(cfg)?.vocab_size)
    }

    fn forward(model: &TokenLm, batch: &Batch, _mask: Option<&BlockMask>) -> Tensor<3> {
        match batch.patch {
            1 => model.forward(batch.input.clone(), None),
            k => model.forward_patched(batch.input.clone(), k),
        }
    }

    fn loss(out: &Tensor<3>, batch: &Batch) -> Tensor<1> {
        next_token_loss(out.clone(), batch.target.clone())
    }

    fn register_modes(reg: &mut ModeRegistry<Self>) {
        register_common(reg);
        crate::modes::register_tok(reg);
    }
}
