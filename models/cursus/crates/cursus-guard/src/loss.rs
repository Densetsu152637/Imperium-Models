//! A lost graphics device: recognising it, and ending the program because of it.
//!
//! CUDA makes some faults sticky: after a driver reset, a launch timeout or an illegal address,
//! every later call on the context fails until the process exits. CubeCL marks these statuses as
//! a poisoned device (`cubecl-cuda`, `compute/events.rs`) and does not recreate the context. New
//! work soon after a reset can take the whole computer down, so nothing here tries again.

use std::any::Any;
use std::fmt::Display;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use cursus_model::loss::reports_device_loss;

/// Exit code of a program that lost its device. Emperor's pipeline uses the same one.
pub const DEVICE_LOST_EXIT: u8 = 88;

/// The machine-readable name of the condition, as in an HTTP error's `reason`.
pub const DEVICE_LOST: &str = "device_lost";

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
        reports_device_loss(message).then(|| Self { reason: headline(message) })
    }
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

    // Expected statuses for the public guard API.
    const LOST_STATUSES: [(u32, &str); 14] = [
        (46, "DEVICE_UNAVAILABLE"),
        (201, "INVALID_CONTEXT"),
        (214, "ECC_UNCORRECTABLE"),
        (700, "ILLEGAL_ADDRESS"),
        (702, "LAUNCH_TIMEOUT"),
        (709, "CONTEXT_IS_DESTROYED"),
        (710, "ASSERT"),
        (714, "HARDWARE_STACK_ERROR"),
        (715, "ILLEGAL_INSTRUCTION"),
        (716, "MISALIGNED_ADDRESS"),
        (717, "INVALID_ADDRESS_SPACE"),
        (718, "INVALID_PC"),
        (719, "LAUNCH_FAILED"),
        (999, "UNKNOWN"),
    ];

    /// The texts CubeCL 0.11.4 and cudarc 0.19 make of a driver status, one row per form.
    #[test]
    fn a_lost_device_is_recognised_in_every_form_of_the_text() {
        type Form = fn(u32, &str) -> String;
        let forms: [(&str, Form); 7] = [
            ("a graph launch", |_, name| {
                format!(
                    "step graph replay: An error happened during execution\nCaused by:\n  \
                     cuGraphLaunch failed: DriverError(CUDA_ERROR_{name}, \"text\")\nBacktrace:"
                )
            }),
            ("an unwrapped driver call", |_, name| {
                format!(
                    "called `Result::unwrap()` on an `Err` value: \
                     DriverError(CUDA_ERROR_{name}, \"<Failure when calling cuGetErrorString()>\")"
                )
            }),
            ("a copy", |_, name| {
                format!("CUDA cuMemcpy2DAsync_v2 failed: DriverError(CUDA_ERROR_{name}, \"text\")")
            }),
            ("a host allocation", |_, name| {
                format!("cuMemAllocHost_v2 failed with error code: CUDA_ERROR_{name}")
            }),
            ("loading a kernel", |_, name| {
                format!("Unable to load the PTX: DriverError(CUDA_ERROR_{name}, \"text\")")
            }),
            ("a checked status", |number, _| format!("cuMemAlloc_v2 failed with status {number}")),
            ("an event", |number, _| {
                format!("cuEventSynchronize failed with status {number}\nBacktrace:\n 0: a")
            }),
        ];
        // The device works on after these, or never had the fault.
        let usable = [
            (1, "INVALID_VALUE"),
            (2, "OUT_OF_MEMORY"),
            (100, "NO_DEVICE"),
            (101, "INVALID_DEVICE"),
            (218, "INVALID_PTX"),
            (400, "INVALID_HANDLE"),
            (600, "NOT_READY"),
            (701, "LAUNCH_OUT_OF_RESOURCES"),
            (801, "NOT_SUPPORTED"),
        ];
        for (form, text) in forms {
            for (number, name) in LOST_STATUSES {
                let text = text(number, name);
                assert!(DeviceLost::from_message(&text).is_some(), "{form}: {text}");
            }
            for (number, name) in usable {
                let text = text(number, name);
                assert_eq!(DeviceLost::from_message(&text), None, "{form}: {text}");
            }
        }
        for text in
            ["The device is poisoned\nCaused by:\n  x", "The device was poisoned during launch"]
        {
            assert!(DeviceLost::from_message(text).is_some(), "{text}");
        }
        // Longer numbers and names, and texts without a status.
        for text in [
            "x failed with status 7020",
            "CUDA_ERROR_UNKNOWN_THING",
            "index out of bounds",
            "generation took 702 ms",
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
