//! Safeguards for programs that work on a GPU the user's desktop and other programs share.
//!
//! Before the first device call, [`start::check_start`] judges the card's clocks and works out how
//! much memory the program may hold ([`clocks`], [`memory`]). While it runs, [`training::Guard`]
//! watches a training loop, and [`probe::DeviceProbe`] reports a lost device ([`loss`]), after
//! which the program stops with [`loss::DEVICE_LOST_EXIT`] and starts nothing on the card again.
//!
//! What the card reports is read through the traits [`start::GpuReader`] and
//! [`probe::DeviceProbe`], so every rule here is tested without a GPU.

pub mod clocks;
pub mod env;
pub mod loss;
pub mod memory;
#[cfg(feature = "cuda")]
mod nvml;
pub mod probe;
pub mod start;
pub mod training;
