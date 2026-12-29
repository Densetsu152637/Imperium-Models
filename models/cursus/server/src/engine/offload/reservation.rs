//! Explicit payload admission for the private fixed-loop checkpoint owner.

use std::mem::size_of;

use burn::tensor::{FloatDType, Tensor};
use cursus_model::looped::offload::{OffloadFootprint, OffloadOptions, VocabularyPlacement};
use cursus_model::looped::{CachedToken, KvRow, LoopConfig, Schedule};

use super::{EngineError, LoopError, ModelConfig, Plan};
use crate::engine::worker::{
    BOUNDED_CHANNEL_LIMIT, ChannelPermit, EVENTS_IN_FLIGHT, Event, EventReceiver, Job,
};
use crate::public_control::active as public_fault;

/// Two queued callers plus the owner’s active request.
pub(super) const QUEUE_LIMIT: usize = 2;

/// Byte limits for placement and traffic on the two memory owners.
#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub host_load: usize,
    pub host_live: usize,
    pub primary: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reservation {
    pub host_load: usize,
    pub host_live: usize,
    pub primary: usize,
    pub cache_descriptors: usize,
    pub gather_descriptors: usize,
    pub checkpoint_file: usize,
    pub primary_weights: usize,
    pub scratch: usize,
    pub primary_tied: usize,
    pub cpu_tied: usize,
    pub kv: usize,
}

impl Reservation {
    pub fn admit(
        plan: &Plan,
        placement: VocabularyPlacement,
        limits: Limits,
        reuse: bool,
    ) -> Result<(Self, OffloadOptions), EngineError> {
        let ModelConfig::Looped { config, schedule } = &plan.config else {
            return Err(invalid("a looped checkpoint is required"));
        };
        if plan.weights.is_none() || plan.slots != 1 || plan.dtype != FloatDType::F32 {
            return Err(invalid("requires a checkpoint, one slot and F32 Flex precision"));
        }
        if !(2..=i32::MAX as usize).contains(&plan.ctx) {
            return Err(invalid("context must hold at least two positions and fit i32"));
        }
        config.check_schedule(*schedule)?;
        let weights = config.weights()?;
        let cpu_rows = match placement {
            VocabularyPlacement::Primary => 0,
            VocabularyPlacement::Split { cpu_suffix, .. }
                if (1..config.vocab).contains(&cpu_suffix) =>
            {
                cpu_suffix
            }
            _ => return Err(invalid("both vocabulary shards must be nonempty")),
        };
        let width = config.width as u128;
        let vocab = config.vocab as u128;
        let primary_rows = vocab - cpu_rows as u128;
        let cpu_tied = cpu_rows as u128 * width * 4;
        let primary_weights = weights.unique as u128 * 4 - cpu_tied;

        // The two lineages that can coexist during a request each charge a full context.
        // Use the full context for sliding windows, since a snapshot can retain older rows.
        let ctx = plan.ctx as u128;
        let kv_per_position =
            (schedule.executed as u128 + 2) * config.kv_heads as u128 * config.head_dim as u128 * 8;
        let max_kv = ctx * kv_per_position;
        let kv = plan.ctx.min(config.window.unwrap_or(plan.ctx)) as u128 * kv_per_position;
        let keys = config.window.map_or(plan.ctx, |n| plan.ctx.min(n.saturating_add(1))) as u128;
        let heads = config.heads as u128;
        let kv_width = config.kv_heads as u128 * config.head_dim as u128;
        // One streaming block runs at a time. Charge the pending row at every depth,
        // concatenated keys/values, masks and separate score/softmax buffers. F32 Flex
        // can materialize the scaled and masked scores and repeat the boolean mask.
        let attention = keys * (24 * heads + 8 * kv_width + 8) + kv_per_position;
        // Keep the wide gate/up output, both chunks, SiLU and product together.
        // Charge QKV, rotary rows, normalized/selected residuals and MLP outputs too.
        let ff_rows = if public_fault("omit-wide-ff") { 0 } else { 6 * config.ff as u128 };
        let block_rows = (ff_rows + 24 * width + 16 * kv_width) * 4;
        let primary_row = (width * 3 + primary_rows) * 4;
        let scratch = attention + block_rows + primary_row;
        let primary = primary_weights + max_kv * if reuse { 2 } else { 1 } + scratch;
        let host = host_memory(config, *schedule, ctx, keys, cpu_tied, reuse);
        let host_load =
            weights.unique as u128 * 4 + weights.embedding.max(weights.block) as u128 * 24;

        let reservation = Self {
            host_load: to_bytes(host_load)?,
            host_live: to_bytes(host.total)?,
            cache_descriptors: to_bytes(host.cache_descriptors)?,
            gather_descriptors: to_bytes(host.gather_descriptors)?,
            primary: to_bytes(primary)?,
            checkpoint_file: 0,
            primary_weights: to_bytes(primary_weights)?,
            scratch: to_bytes(scratch)?,
            primary_tied: to_bytes(primary_rows * width * 4)?,
            cpu_tied: to_bytes(cpu_tied)?,
            kv: to_bytes(kv)?,
        };
        reservation.check_limits(limits)?;
        let options = OffloadOptions {
            placement,
            schedule: *schedule,
            dtype: plan.dtype,
            max_load_host_bytes: limits.host_load,
        };
        Ok((reservation, options))
    }

    fn check_limits(self, limits: Limits) -> Result<(), EngineError> {
        if self.host_load > limits.host_load {
            return Err(invalid("checkpoint staging exceeds the host load limit"));
        }
        let one_byte_short = self.host_live.checked_sub(limits.host_live) == Some(1);
        if self.host_live > limits.host_live
            && !(one_byte_short && public_fault("one-byte-host-live"))
        {
            return Err(invalid("the suffix and request payload exceed the host runtime limit"));
        }
        if self.primary > limits.primary {
            return Err(invalid(
                "the primary weights and request payload exceed the primary limit",
            ));
        }
        Ok(())
    }

    /// The caller supplies the size of the stable, test-owned checkpoint.
    pub fn charge_checkpoint(
        &mut self,
        options: &mut OffloadOptions,
        file_bytes: u64,
        limits: Limits,
    ) -> Result<(), EngineError> {
        let file_bytes = to_bytes(u128::from(file_bytes))?;
        let combined = self.host_load.checked_add(file_bytes).ok_or(LoopError::Bounds)?;
        if combined > limits.host_load {
            return Err(invalid("checkpoint mapping and staging exceed the host load limit"));
        }
        self.checkpoint_file = file_bytes;
        self.host_load = combined;
        options.max_load_host_bytes = limits.host_load - file_bytes;
        Ok(())
    }

    pub fn check_footprint(self, footprint: OffloadFootprint) -> Result<(), EngineError> {
        if u64::try_from(self.checkpoint_file).ok() != Some(footprint.checkpoint_file_bytes)
            || footprint.load_host_peak_bytes > self.host_load - self.checkpoint_file
            || footprint.row_host_buffer_bytes > self.host_live
            || footprint.row_primary_buffer_bytes > self.primary
            || footprint.primary_weights_bytes != self.primary_weights
            || footprint.primary_tied_bytes != self.primary_tied
            || footprint.cpu_tied_bytes != self.cpu_tied
        {
            return Err(invalid("loaded payload differs from the admitted placement"));
        }
        Ok(())
    }
}

struct HostMemory {
    total: u128,
    cache_descriptors: u128,
    gather_descriptors: u128,
}

fn host_memory(
    config: &LoopConfig,
    schedule: Schedule,
    ctx: u128,
    keys: u128,
    cpu_tied: u128,
    reuse: bool,
) -> HostMemory {
    let width = config.width as u128;
    let vocab = config.vocab as u128;
    let retained = config.window.map_or(ctx, |window| (window as u128).min(ctx));
    let row_host = (width * 4 + vocab * 3) * 4;
    let row_buffers = vocab * if reuse { 5 } else { 1 } * 4;
    let sampler_scratch = vocab * 32;
    let token_buffers = (QUEUE_LIMIT as u128 + if reuse { 6 } else { 2 }) * ctx * 4;

    // Plain states evict before pushing and have no segment receipts. Each lineage
    // can hold its state and two snapshots. Charge a second lineage when reusing
    // and one additional backing during a resize or a restore. Unoccupied deque slots
    // still include inline lead/tail descriptors, but have no middle-row allocation.
    let retained_deques = if reuse { 6 } else { 1 };
    let descriptor_backings = retained_deques + u128::from(!public_fault("omit-deque-overlap"));
    let outer =
        deque_backing_bound(retained) * descriptor_backings * size_of::<CachedToken>() as u128;
    let middle = (retained * descriptor_backings + 1)
        * schedule.executed as u128
        * size_of::<KvRow>() as u128;
    let cache_descriptors = outer + middle + size_of::<CachedToken>() as u128;

    // The streaming step builds gather arrays and mask staging with the previous
    // state, saved snapshots and pending row still live.
    let gather_descriptors = if public_fault("omit-gather") {
        0
    } else {
        keys * (2 * size_of::<Tensor<4>>() + size_of::<i32>() + 2 * size_of::<u32>()) as u128
    };
    let queue_slots = deque_backing_bound(QUEUE_LIMIT as u128) + QUEUE_LIMIT as u128;
    let ring_word_bytes = (2 * size_of::<usize>()) as u128;
    let job_storage = (queue_slots + 1) * (size_of::<Job>() as u128 + ring_word_bytes);
    let channel_storage = BOUNDED_CHANNEL_LIMIT as u128
        * (EVENTS_IN_FLIGHT as u128 * (size_of::<Event>() as u128 + ring_word_bytes)
            + (size_of::<ChannelPermit>() + size_of::<EventReceiver>()) as u128
            + ring_word_bytes);

    HostMemory {
        total: cpu_tied
            + row_host
            + row_buffers
            + sampler_scratch
            + token_buffers
            + cache_descriptors
            + gather_descriptors
            + job_storage
            + channel_storage,
        cache_descriptors,
        gather_descriptors,
    }
}

fn deque_backing_bound(entries: u128) -> u128 {
    // RawVec doubles on growth, starting with at most eight entries. A cloned
    // snapshot can start at a non-power-of-two capacity. The next growth can
    // then exceed the usual next-power-of-two rule for a newly empty deque.
    (2 * entries).max(8)
}

fn to_bytes(value: u128) -> Result<usize, EngineError> {
    usize::try_from(value).map_err(|_| LoopError::Bounds.into())
}

fn invalid(message: &str) -> EngineError {
    EngineError::Unsupported(format!("invalid split serving configuration: {message}"))
}
