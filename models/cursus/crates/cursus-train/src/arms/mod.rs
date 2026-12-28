//! Opt-in mechanism selection for the dense Cursus pilot.

mod checkpoint;
mod comparison;
mod config;
mod export;
mod fit;
mod manifest;
mod model;
mod session;
mod spec;
mod tensors;
mod weights;
mod work;

#[cfg(test)]
mod tests;

pub use comparison::ArmComparison;
pub use config::{Mechanism, Switches};
pub use export::LoadedArm;
pub use fit::{FitPartition, FitSettings, FrozenPolicy, fit_synthetic_policy};
pub use manifest::{ArmManifest, Control};
pub use model::{ArmForward, ModelArm};
pub use session::SyntheticArm;
pub use spec::{ArmOptions, ArmSpec};
pub use work::{ArmPeaks, ArmWork, Exit};
