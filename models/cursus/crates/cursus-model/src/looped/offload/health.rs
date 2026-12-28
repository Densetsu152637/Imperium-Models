use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use burn::tensor::{DataError, Device, Tensor, TensorData};

use super::OffloadError;

// Rc confines every primary buffer, state and driver call to the loading thread.
#[derive(Clone, Default)]
pub(super) struct PrimaryHealth(Rc<Cell<bool>>);

impl PrimaryHealth {
    pub fn check(&self) -> Result<(), OffloadError> {
        if self.0.get() {
            return Err(OffloadError::DeviceLost("primary device is unavailable".into()));
        }
        Ok(())
    }

    pub fn lose(&self, reason: impl Into<String>) -> OffloadError {
        self.0.set(true);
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
                Err(self.lose(message.lines().next().unwrap_or(message)))
            }
        }
    }

    pub fn sync(&self, device: &Device) -> Result<(), OffloadError> {
        self.run(|| device.sync().map_err(|error| self.lose(error.reason())))
    }

    pub fn read<const D: usize>(&self, tensor: &Tensor<D>) -> Result<TensorData, OffloadError> {
        self.run(|| {
            // The caller retains its tensor handle through actual host materialization.
            tensor.clone().try_into_data().map_err(|error| {
                if error.is_device_poisoned() {
                    self.lose(error.reason())
                } else {
                    OffloadError::Transfer(error.reason().into())
                }
            })
        })
    }

    pub fn materialize(&self, data: TensorData) -> Result<Vec<f32>, OffloadError> {
        // CubeCL's native try_into_data can return deferred bytes. Conversion into a
        // Vec is the fallible completion boundary. Its storage error erases the
        // execution error type, so retire primary when device safety is unknown.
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

impl<T> Drop for PrimaryOwned<T> {
    fn drop(&mut self) {
        // Device loss is terminal for the consumer. Keep externally held snapshots
        // and device handles out of backend teardown until the process exits.
        if self.health.0.get()
            && let Some(value) = self.value.take()
        {
            std::mem::forget(value);
        }
    }
}
