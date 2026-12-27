//! What a running program asks its device: whether it is still there and how much its pool holds.

use burn::tensor::Device;

use crate::loss::DeviceLost;

/// A device's health and memory, or a script of them in tests.
pub trait DeviceProbe: Send + Sync {
    /// Waits for the queued work; an error means that the device was lost.
    fn sync(&self, device: &Device) -> Result<(), DeviceLost>;

    /// Bytes the program's pool holds on the device, or `None` where that is not known. Call it
    /// after a [`Self::sync`].
    fn reserved(&self, device: &Device) -> Option<u64>;

    /// Gives unused pool memory back.
    fn release_unused(&self, device: &Device);
}

/// The real device.
#[derive(Debug, Clone, Copy, Default)]
pub struct BurnProbe;

impl DeviceProbe for BurnProbe {
    fn sync(&self, device: &Device) -> Result<(), DeviceLost> {
        device.sync().map_err(DeviceLost::from_sync)
    }

    fn reserved(&self, device: &Device) -> Option<u64> {
        #[cfg(feature = "cuda")]
        {
            let plain = device.clone().without_autodiff();
            cursus_model::fused::active(&plain)
                .then(|| cursus_model::kernels::memory_usage(&plain).1)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device;
            None
        }
    }

    fn release_unused(&self, device: &Device) {
        device.memory_cleanup();
    }
}
