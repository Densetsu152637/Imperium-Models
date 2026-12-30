//! Opt-in mechanism selection for the dense Cursus pilot.

mod checkpoint;
mod comparison;
mod config;
pub(crate) mod decode;
mod export;
mod fit;
mod manifest;
mod model;
mod receipt;
pub(crate) mod runtime;
pub(crate) mod selected;
mod session;
mod spec;
mod tensors;
mod weights;
mod work;

#[cfg(test)]
pub(crate) mod tests;

pub use comparison::ArmComparison;
pub use config::{Mechanism, Switches};
pub use export::LoadedArm;
pub(crate) use export::check_export_header;
pub use fit::{FitPartition, FitSettings, FrozenPolicy, fit_synthetic_policy};
pub use manifest::{ArmManifest, Control};
pub use model::{ArmForward, ModelArm};
pub use receipt::{DraftTrainingWork, ExitRoute, SelectedExit, SelectedWork};
pub use selected::SelectedInputs;
pub use session::SyntheticArm;
pub use spec::{ArmOptions, ArmSpec};
#[cfg(test)]
pub(crate) use work::MAX_STRATUM_BYTES;
pub use work::{ArmPeaks, ArmWork, Exit};
