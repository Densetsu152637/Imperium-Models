//! Shared Weak and destructor receipts for the ordinary CPU owner cases.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak, mpsc};

use burn::tensor::Device;
use cursus_guard::loss::DeviceLost;
use cursus_guard::probe::DeviceProbe;

use super::DeviceGuard;

pub(super) struct OwnedProbe {
    lost: Arc<AtomicBool>,
    released: mpsc::SyncSender<()>,
}

impl Drop for OwnedProbe {
    fn drop(&mut self) {
        self.released.try_send(()).ok();
    }
}

impl DeviceProbe for OwnedProbe {
    fn sync(&self, _: &Device) -> Result<(), DeviceLost> {
        if self.lost.load(Ordering::Acquire) {
            return Err(DeviceLost::from_sync("scripted owner loss"));
        }
        Ok(())
    }

    fn reserved(&self, _: &Device) -> Option<u64> {
        Some(0)
    }

    fn release_unused(&self, _: &Device) {}
}

pub(super) struct ProbeLifetime {
    pub(super) lost: Arc<AtomicBool>,
    pub(super) probe: Weak<OwnedProbe>,
    pub(super) released: mpsc::Receiver<()>,
}

impl ProbeLifetime {
    pub(super) fn guard(lost: bool) -> (DeviceGuard, Self) {
        let (release, released) = mpsc::sync_channel(1);
        let lost = Arc::new(AtomicBool::new(lost));
        let probe = Arc::new(OwnedProbe { lost: lost.clone(), released: release });
        let witness = Self { lost, probe: Arc::downgrade(&probe), released };
        (DeviceGuard { probe, cap: Some(100) }, witness)
    }

    pub(super) fn assert_retained(&self) {
        assert_eq!(self.probe.strong_count(), 1, "Core must still own the lost probe");
        assert_eq!(self.released.try_recv(), Err(mpsc::TryRecvError::Empty));
    }
}
