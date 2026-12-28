//! Fine-tuning data preparation.
//!
//! [pilot] builds verified teacher-free Princeps input manifests through an independently
//! approved source path. The legacy CLI and [pipeline] convert archived token-era Emperor
//! and Consul teacher data to NCM chat format. Neither path calls teachers or trains a model.

pub mod convert;
pub mod format;
pub mod message;
pub mod pilot;
pub mod pipeline;
pub mod qwen;
pub use cursus_model::refusal;
pub mod split;
pub mod tools;
