use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use burn::backend::ExecutionError;
use burn::tensor::{DataError, Device, Tensor, TensorData};

use crate::loss::reports_device_loss;

use super::OffloadError;

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum Status {
    #[default]
    Ready,
    Panicked,
    Lost,
}

// Rc confines every primary buffer, state and driver call to the loading thread.
#[derive(Clone, Default)]
pub(super) struct PrimaryHealth(Rc<Cell<Status>>);

impl PrimaryHealth {
    pub fn check(&self) -> Result<(), OffloadError> {
        match self.0.get() {
            Status::Ready => Ok(()),
            Status::Panicked => {
                Err(OffloadError::PrimaryPanicked("primary worker is unavailable".into()))
            }
            Status::Lost => Err(OffloadError::DeviceLost("primary device is unavailable".into())),
        }
    }

    fn lose(&self, reason: impl Into<String>) -> OffloadError {
        self.0.set(Status::Lost);
        OffloadError::DeviceLost(reason.into())
    }

    pub fn run<T>(
        &self,
        operation: impl FnOnce() -> Result<T, OffloadError>,
    ) -> Result<T, OffloadError> {
        self.check()?;
        match catch_unwind(AssertUnwindSafe(operation)) {
            Ok(result) => result,
            Err(payload) => {
                let message = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("primary device operation panicked");
                let headline = message.lines().next().unwrap_or(message);
                if reports_device_loss(message) {
                    Err(self.lose(headline))
                } else {
                    self.0.set(Status::Panicked);
                    Err(OffloadError::PrimaryPanicked(headline.into()))
                }
            }
        }
    }

    pub fn sync(&self, device: &Device) -> Result<(), OffloadError> {
        self.sync_result(|| device.sync())
    }

    pub fn sync_result(
        &self,
        operation: impl FnOnce() -> Result<(), ExecutionError>,
    ) -> Result<(), OffloadError> {
        self.run(|| operation().map_err(|error| self.lose(error.reason())))
    }

    pub fn transfer<T>(
        &self,
        operation: impl FnOnce() -> Result<T, ExecutionError>,
    ) -> Result<T, OffloadError> {
        self.run(|| {
            operation().map_err(|error| {
                let poisoned = error.is_device_poisoned();
                let reported = !poisoned && reports_device_loss(error.reason());
                #[cfg(test)]
                let reported =
                    reported && !super::scoring::negative_control("split_loss_classification");
                if poisoned || reported {
                    self.lose(error.reason())
                } else {
                    OffloadError::Transfer(error.reason().into())
                }
            })
        })
    }

    pub fn read<const D: usize>(&self, tensor: &Tensor<D>) -> Result<TensorData, OffloadError> {
        // The caller retains its tensor handle through actual host materialization.
        self.transfer(|| tensor.clone().try_into_data())
    }

    pub fn materialize(&self, data: TensorData) -> Result<Vec<f32>, OffloadError> {
        // Deferred CubeCL bytes can fail here with the execution error type erased.
        // Retire the device when that result leaves its safety unknown.
        self.run(|| {
            data.try_into_vec_as::<f32>().map_err(|error| match error {
                DataError::StorageAccess(error) => self.lose(error.to_string()),
                _ => OffloadError::Transfer(error.to_string()),
            })
        })
    }
}

pub(super) struct PrimaryOwned<T> {
    health: PrimaryHealth,
    value: Option<T>,
}

impl<T> PrimaryOwned<T> {
    pub fn new(value: T, health: &PrimaryHealth) -> Self {
        Self { health: health.clone(), value: Some(value) }
    }

    pub fn into_inner(mut self) -> T {
        self.value.take().expect("primary resource is present until taken")
    }
}

impl<T> Deref for PrimaryOwned<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.value.as_ref().expect("primary resource is present until taken")
    }
}

impl<T> DerefMut for PrimaryOwned<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value.as_mut().expect("primary resource is present until taken")
    }
}

#[cfg(test)]
thread_local! {
    static RETAINED_ON_LOSS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(super) fn retained_on_loss() -> usize {
    RETAINED_ON_LOSS.get()
}

impl<T> Drop for PrimaryOwned<T> {
    fn drop(&mut self) {
        // A lost device cannot safely tear down its handles. An ordinary
        // primary panic stops new work but does not imply device loss.
        if self.health.0.get() == Status::Lost
            && let Some(value) = self.value.take()
        {
            std::mem::forget(value);
            #[cfg(test)]
            RETAINED_ON_LOSS.set(RETAINED_ON_LOSS.get() + 1);
        }
    }
}
