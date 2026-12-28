//! Fine-tuning data. Converts the archived token-era Emperor and
//! Consul teacher data (DeepSeek V4 Pro traces judged by Kimi K3.1 Pro) to the NCM chat format.
//! No teacher calls and no training happen here.

pub mod convert;
pub mod format;
pub mod message;
pub mod pilot;
pub mod pipeline;
pub mod qwen;
pub use cursus_model::refusal;
pub mod split;
pub mod tools;
