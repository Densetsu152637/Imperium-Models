//! Device-loss reports shared by model inference and the process guard.

/// Whether a runtime diagnostic reports a poisoned or lost CUDA device.
pub fn reports_device_loss(message: &str) -> bool {
    ["device is poisoned", "device was poisoned", "DevicePoisoned"]
        .iter()
        .any(|text| message.contains(text))
        || names_lost_status(message)
}

/// The CUDA statuses after which the device is gone, as number and as name: those that CubeCL
/// calls poisoned (`cubecl-cuda`, `compute/events.rs`) and three more, the unavailable device,
/// the invalid context and the unknown internal error, which some driver resets return.
///
/// The poison mark alone is not enough. CubeCL sets it only where it decodes a status itself; a
/// graph launch (`compute/capture.rs`) and the unwrapped driver calls print the status name, and
/// the plain status check (`cubecl-server`, `driver.rs`) prints its number, without the mark.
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

/// Whether `message` holds a status of [`LOST_STATUSES`], as "failed with status 702" or as
/// "CUDA_ERROR_LAUNCH_TIMEOUT".
fn names_lost_status(message: &str) -> bool {
    let word = |rest: &str| {
        let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        rest[..end.unwrap_or(rest.len())].to_owned()
    };
    let numbers = message.split("failed with status ").skip(1).map(word);
    let names = message.split("CUDA_ERROR_").skip(1).map(word);
    numbers.chain(names).any(|found| {
        LOST_STATUSES.iter().any(|(number, name)| found == *name || found == number.to_string())
    })
}
