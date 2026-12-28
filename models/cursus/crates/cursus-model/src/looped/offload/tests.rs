mod checkpoint;
mod fixture;
mod parity;
mod recovery;

use std::sync::{Arc, Mutex};

use burn::tensor::DType;

use super::OffloadError;
use super::health::PrimaryHealth;
use super::worker::Reply;

type Boundary = Arc<dyn Fn() -> Result<(), OffloadError> + Send + Sync>;
type ReadBoundary = Arc<dyn Fn(&PrimaryHealth) -> Result<(), OffloadError> + Send + Sync>;
type ReplyBoundary = Arc<dyn Fn(&mut Reply) + Send + Sync>;

#[derive(Clone, Debug)]
struct UploadRecord {
    shape: Vec<usize>,
    dtype: DType,
    bytes: usize,
    tied: bool,
}

#[derive(Clone, Default)]
pub(super) struct Hooks {
    cpu_compute: Option<Boundary>,
    cpu_reply: Option<ReplyBoundary>,
    primary_compute: Option<Boundary>,
    primary_read: Option<ReadBoundary>,
    primary_complete: Option<Boundary>,
    uploads: Option<Arc<Mutex<Vec<UploadRecord>>>>,
}

impl Hooks {
    pub fn before_cpu_compute(&self) -> Result<(), OffloadError> {
        self.cpu_compute.as_ref().map_or(Ok(()), |hook| hook())
    }

    pub fn after_cpu_compute(&self, reply: &mut Reply) {
        if let Some(hook) = &self.cpu_reply {
            hook(reply);
        }
    }

    pub fn before_primary_compute(&self) -> Result<(), OffloadError> {
        self.primary_compute.as_ref().map_or(Ok(()), |hook| hook())
    }

    pub fn after_primary_transfer(&self, health: &PrimaryHealth) -> Result<(), OffloadError> {
        self.primary_read.as_ref().map_or(Ok(()), |hook| hook(health))
    }

    pub fn after_primary_read(&self) -> Result<(), OffloadError> {
        self.primary_complete.as_ref().map_or(Ok(()), |hook| hook())
    }

    pub fn record_upload(&self, shape: &[usize], dtype: DType, bytes: usize, tied: bool) {
        if let Some(records) = &self.uploads {
            records.lock().unwrap().push(UploadRecord {
                shape: shape.to_vec(),
                dtype,
                bytes,
                tied,
            });
        }
    }
}
