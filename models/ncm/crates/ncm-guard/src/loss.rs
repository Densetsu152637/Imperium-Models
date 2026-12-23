//! A lost graphics device: recognising it, and ending the program because of it.
//!
//! CUDA makes some faults sticky: after a driver reset, a launch timeout or an illegal address,
//! every later call on the context fails until the process exits. CubeCL marks these statuses as
//! a poisoned device (`cubecl-cuda`, `compute/events.rs`) and does not recreate the context. New
//! work soon after a reset can take the whole computer down, so nothing here tries again.

use std::any::Any;
use std::fmt::Display;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

/// Exit code of a program that lost its device. Emperor's pipeline uses the same one.
pub const DEVICE_LOST_EXIT: u8 = 88;

/// The machine-readable name of the condition, as in an HTTP error's `reason`.
pub const DEVICE_LOST: &str = "device_lost";

/// CUDA statuses that end the device although CubeCL does not call them poisoned: the device is
/// unavailable (46), the context is invalid (201), an unknown internal error (999), which is what
/// some driver resets return. Out of memory (2) is not one: the device works on after it.
const LOST_STATUSES: [u32; 3] = [46, 201, 999];

/// The device can no longer be used by this process.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "the graphics device was lost ({reason}); stopping, and starting nothing on it again. \
     Restart the computer and check the card's clocks before the next run"
)]
pub struct DeviceLost {
    pub reason: String,
}

impl DeviceLost {
    /// From a failed device sync. Burn's sync reports only the device's own fault (a failed
    /// launch surfaces when its output is read), so any error of it means a lost device.
    pub fn from_sync(error: impl Display) -> Self {
        Self { reason: headline(&error.to_string()) }
    }

    /// From the message of a panic or of a failed read, if it says that the device is gone.
    pub fn from_message(message: &str) -> Option<Self> {
        let poisoned = ["device is poisoned", "device was poisoned", "DevicePoisoned"]
            .iter()
            .any(|text| message.contains(text));
        (poisoned || statuses(message).any(|s| LOST_STATUSES.contains(&s)))
            .then(|| Self { reason: headline(message) })
    }
}

/// The CUDA statuses named in `message` ("cuStreamSynchronize failed with status 999").
fn statuses(message: &str) -> impl Iterator<Item = u32> {
    message.split("failed with status ").skip(1).filter_map(|rest| {
        let digits = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
        rest[..digits].parse().ok()
    })
}

/// The message on one line without its backtrace.
fn headline(message: &str) -> String {
    let text = message.split("Backtrace").next().unwrap_or_default();
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The message of a panic payload.
pub fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".into())
}

/// Runs `work`, turning a panic caused by a lost device into an error (Burn panics when it reads
/// a tensor from such a device). Any other panic goes on.
pub fn catch_device_loss<T>(work: impl FnOnce() -> T) -> Result<T, DeviceLost> {
    catch_unwind(AssertUnwindSafe(work)).or_else(|panic| {
        match DeviceLost::from_message(&panic_message(panic.as_ref())) {
            Some(lost) => Err(lost),
            None => resume_unwind(panic),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_of_a_lost_device_are_recognised() {
        for text in [
            "Error while reading data: The device is poisoned\nCaused by:\n  x",
            "The device was poisoned during launch",
            "cuEventSynchronize failed with status 999",
            "An error happened\nCaused by:\n  cuMemAlloc failed with status 46\nBacktrace:\n 0: a",
        ] {
            assert!(DeviceLost::from_message(text).is_some(), "{text}");
        }
        for text in [
            "cuMemAllocAsync failed with status 2",
            "x failed with status 9990",
            "index out of bounds",
            "",
        ] {
            assert_eq!(DeviceLost::from_message(text), None, "{text}");
        }
    }

    #[test]
    fn the_reason_is_one_line_without_a_backtrace() {
        let lost =
            DeviceLost::from_sync("The device is poisoned\nCaused by:\n  a\nBacktrace:\n 0: b");
        assert_eq!(lost.reason, "The device is poisoned Caused by: a");
        assert!(lost.to_string().contains("starting nothing on it again"));
    }

    #[test]
    fn only_a_device_loss_is_caught() {
        assert_eq!(catch_device_loss(|| 3), Ok(3));
        let lost = catch_device_loss(|| panic!("The device is poisoned"));
        assert!(lost.is_err());
        let other = catch_unwind(|| catch_device_loss(|| panic!("a bug")));
        assert!(other.is_err());
    }
}
