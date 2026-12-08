//! The train modes of the test arms. A mode is a module here implementing
//! [`crate::mode::TrainMode`]; adding one is the module, a `pub mod` line and one `register`
//! line in the function of each kind that accepts it (`register_tok` for the token baseline;
//! later kinds add their own).

use crate::kinds::tok::TokKind;
use crate::mode::ModeRegistry;

/// Modes the token baseline accepts, besides the common ones.
pub fn register_tok(_reg: &mut ModeRegistry<TokKind>) {}
