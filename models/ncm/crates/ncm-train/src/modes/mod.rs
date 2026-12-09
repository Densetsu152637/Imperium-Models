//! The train modes of the test arms. A mode is a module here implementing
//! [`crate::mode::TrainMode`]; adding one is the module, a `pub mod` line and one `register`
//! line in the function of each kind that accepts it (`register_tok` for the token baseline;
//! later kinds add their own).

pub mod patch;
pub mod rollouts;
pub mod select;

use crate::kinds::fallback::FallbackKind;
use crate::kinds::hybrid::HybridKind;
use crate::kinds::selfdraft::SelfDraftKind;
use crate::kinds::tok::TokKind;
use crate::mode::ModeRegistry;

/// Modes the token baseline accepts, besides the common ones.
pub fn register_tok(reg: &mut ModeRegistry<TokKind>) {
    reg.register("patch", patch::ctor::<TokKind>);
}

/// Modes the fallback decoder kind accepts, besides the common ones.
pub fn register_fallback(_reg: &mut ModeRegistry<FallbackKind>) {}

/// Modes the self-draft kind accepts, besides the common ones.
pub fn register_selfdraft(reg: &mut ModeRegistry<SelfDraftKind>) {
    reg.register("rollouts", rollouts::ctor);
}

/// Modes the hybrid kind accepts, besides the common ones.
pub fn register_hybrid(reg: &mut ModeRegistry<HybridKind>) {
    reg.register("patch", patch::ctor::<HybridKind>);
    reg.register("distill", crate::distill::mode::ctor);
    reg.register("select", select::ctor);
}
