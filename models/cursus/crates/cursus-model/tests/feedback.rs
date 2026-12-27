//! Opt-in feedback references and paired synthetic controls on CPU.

use cursus_model::looped::feedback::FeedbackWeights;
use cursus_model::looped::{LoopConfig, LoopLm, MiddleWeights};

#[path = "feedback/driver.rs"]
mod driver;
#[path = "../src/feedback/fixture.rs"]
mod fixture;
#[path = "feedback/replay.rs"]
mod replay;
