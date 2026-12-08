//! Model kinds: what a run trains. A kind builds a model, runs its forward pass on a batch and
//! turns the output into the base loss; the loop does the rest (optimiser, schedule, budget,
//! checkpoints, modes). A new kind is one type implementing [`TrainKind`] and one line in
//! [`crate::registry::KINDS`].

use burn::module::Module;
use burn::tensor::{Device, Tensor};

use crate::config::RunConfig;
use crate::error::Result;
use crate::mode::{Batch, BlockMask, ModeRegistry};

pub trait TrainKind: Sized + 'static {
    /// The trained module (what checkpoints save and the optimiser updates).
    type Model: Module;
    /// What the forward pass returns and the loss and modes read.
    type Out;

    /// The name `kind = "..."` selects.
    const NAME: &'static str;

    /// The model on `device` (the autodiff training device; its default float dtype is the
    /// run's).
    fn build(cfg: &RunConfig, device: &Device) -> Result<Self::Model>;

    /// The tokens the model embeds: a run's data must stay below it.
    fn vocab_size(cfg: &RunConfig) -> Result<usize>;

    fn forward(model: &Self::Model, batch: &Batch, mask: Option<&BlockMask>) -> Self::Out;

    /// The kind's own loss, the mean over the micro-batch's tokens.
    fn loss(out: &Self::Out, batch: &Batch) -> Tensor<1>;

    /// The modes the kind accepts besides the common ones.
    fn register_modes(reg: &mut ModeRegistry<Self>);
}
