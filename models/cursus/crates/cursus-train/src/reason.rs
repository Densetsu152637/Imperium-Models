use cursus_guard::loss::DEVICE_LOST_EXIT;
use serde::{Deserialize, Serialize};

/// Reason an admitted operation stopped. Device loss retains the shared guard exit code.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Cancelled,
    Wall,
    Work,
    Resource,
    Checkpoint,
    NonFiniteLoss,
    NonFiniteGradient,
    DeviceLost,
    Admission,
    Input,
    ScheduleComplete,
    Abandoned,
}

impl StopReason {
    /// Process exit code corresponding to this terminal stop.
    pub fn exit_code(self) -> u8 {
        if self == Self::DeviceLost { DEVICE_LOST_EXIT } else { 1 }
    }
}
