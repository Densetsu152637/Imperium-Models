use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use crate::looped::Schedule;

use super::layout::Layout;
use super::{OffloadError, OffloadStats};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Ticket {
    pub serial: u64,
    pub request: u64,
    pub position: usize,
    pub schedule: Schedule,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RowKind {
    Embedding(usize),
    Logits,
}

pub(super) enum Job {
    Lookup(usize),
    Project(Vec<f32>),
}

impl Job {
    fn kind(&self) -> RowKind {
        match self {
            Self::Lookup(token) => RowKind::Embedding(*token),
            Self::Project(_) => RowKind::Logits,
        }
    }
}

type Work = (Ticket, Job);

pub(super) struct Reply {
    pub ticket: Ticket,
    pub kind: RowKind,
    pub projected: bool,
    pub result: Result<CpuRow, OffloadError>,
}

pub(super) struct CpuRow {
    pub first_id: usize,
    pub values: Vec<f32>,
}

pub(super) struct CpuWorker {
    queue: Option<SyncSender<Work>>,
    replies: Receiver<Reply>,
    thread: Option<JoinHandle<()>>,
    pending: Option<(Ticket, RowKind)>,
    layout: Layout,
}

impl CpuWorker {
    pub fn start(
        suffix: Box<[f32]>,
        layout: Layout,
        #[cfg(test)] hooks: super::tests::Hooks,
    ) -> Result<Self, OffloadError> {
        #[cfg(test)]
        hooks.record_worker_start();
        let (queue, work) = sync_channel::<Work>(1);
        let (ready, replies) = sync_channel(1);
        let thread = thread::Builder::new()
            .name("cursus-vocabulary".into())
            .spawn(move || {
                while let Ok((ticket, job)) = work.recv() {
                    let kind = job.kind();
                    let result = match job {
                        Job::Lookup(token) => lookup(&suffix, layout, token),
                        Job::Project(hidden) => project(
                            &suffix,
                            layout,
                            &hidden,
                            #[cfg(test)]
                            &hooks,
                        ),
                    };
                    let projected = kind == RowKind::Logits && result.is_ok();
                    #[allow(unused_mut)]
                    let mut reply = Reply { ticket, kind, projected, result };
                    #[cfg(test)]
                    hooks.after_cpu_compute(&mut reply);
                    if ready.send(reply).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| OffloadError::WorkerStart(error.to_string()))?;
        Ok(Self { queue: Some(queue), replies, thread: Some(thread), pending: None, layout })
    }

    pub fn begin(&mut self, ticket: Ticket, job: Job) -> Result<(), OffloadError> {
        if self.pending.is_some() {
            return Err(OffloadError::Reply("a CPU transfer is already pending"));
        }
        let kind = job.kind();
        self.queue
            .as_ref()
            .ok_or(OffloadError::WorkerStopped)?
            .send((ticket, job))
            .map_err(|_| OffloadError::WorkerStopped)?;
        self.pending = Some((ticket, kind));
        Ok(())
    }

    pub fn finish(&mut self, stats: &mut OffloadStats) -> Result<Vec<f32>, OffloadError> {
        let (ticket, kind) =
            self.pending.take().ok_or(OffloadError::Reply("no CPU transfer is pending"))?;
        let reply = self.replies.recv().map_err(|_| OffloadError::WorkerStopped)?;
        if reply.projected {
            stats.cpu_projections = stats.cpu_projections.saturating_add(1);
        }
        if reply.ticket != ticket || reply.kind != kind {
            return Err(OffloadError::Reply(
                "CPU reply has a different request, position, schedule or operation",
            ));
        }
        let row = reply.result?;
        let (first_id, count) = match kind {
            RowKind::Embedding(token) => (token, self.layout.width),
            RowKind::Logits => (self.layout.first_cpu_id, self.layout.cpu_rows()),
        };
        if row.first_id != first_id
            || row.values.len() != count
            || row.values.iter().any(|value| !value.is_finite())
        {
            return Err(OffloadError::Reply("CPU reply has an invalid range, size or value"));
        }
        Ok(row.values)
    }
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        // Only one request can be in flight and the reply queue can hold it.
        // Closing the request queue therefore lets the worker exit even with a pending reply.
        drop(self.queue.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn lookup(weights: &[f32], layout: Layout, token: usize) -> Result<CpuRow, OffloadError> {
    let local = token
        .checked_sub(layout.first_cpu_id)
        .filter(|&row| row < layout.cpu_rows())
        .ok_or(OffloadError::Reply("lookup is outside the CPU shard"))?;
    let start = local * layout.width;
    Ok(CpuRow { first_id: token, values: weights[start..start + layout.width].to_vec() })
}

fn project(
    weights: &[f32],
    layout: Layout,
    hidden: &[f32],
    #[cfg(test)] hooks: &super::tests::Hooks,
) -> Result<CpuRow, OffloadError> {
    if hidden.len() != layout.width || hidden.iter().any(|value| !value.is_finite()) {
        return Err(OffloadError::Reply("operand is not one finite hidden row"));
    }
    #[cfg(test)]
    hooks.before_cpu_compute()?;
    let values = weights
        .chunks_exact(layout.width)
        .map(|row| row.iter().zip(hidden).map(|(&weight, &input)| weight * input).sum::<f32>())
        .collect();
    Ok(CpuRow { first_id: layout.first_cpu_id, values })
}
