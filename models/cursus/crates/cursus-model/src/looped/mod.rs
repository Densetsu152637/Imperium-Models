//! Opt-in dense causal decoder with independently stored or shared middle blocks.
//!
//! The sequence path applies every configured pass. The streaming path exposes fixed,
//! caller-selected depths and complete, request-scoped cache snapshots.

mod block;
mod checkpoint;
mod config;
#[path = "../depth_mix/mod.rs"]
pub mod depth_mix;
mod model;
pub mod offload;
mod state;
mod stream;
mod training;
mod work;

pub use checkpoint::{LOOP_WEIGHTS_VERSION, LoopWeights};
pub use config::{LoopConfig, LoopError, MiddleWeights, Schedule, WeightCounts};
pub use model::{LoopLm, SequenceOutput};
pub use state::{CachedToken, Depth, KvRow, LoopState, ReadOrigin, RowPass, RowTag, StateSnapshot};
pub use stream::{BlockTrace, DepthFork, TokenTrace};
#[cfg(test)]
pub(crate) use training::assert_named_gradients;
pub use training::{
    ArmBatchOutput, ArmSegment, ArmTrainingBatch, TrainingBatch, TrainingLane, TrainingOutput,
};
pub use work::{SequenceLayout, WorkLedger};

#[path = "../feedback/mod.rs"]
pub mod feedback;
