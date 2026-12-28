#[cfg(test)]
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::LoopLm;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    accounting::{Cost, HEADER_LIMIT, Work},
    admission::Plan,
    arms::{runtime::ArmRuntime, selected::SelectedRun},
    manifest::{ArmId, WeightMask, sha256},
    optional::draft::{DraftRuntime, frame_limit},
    parameters::{Values, replace, shapes, weights},
    state::{Rng, State},
    step::{Moments, Optimizer},
};

mod atomic;
mod draft_history;
mod journal;
mod reader;

pub use atomic::Durability;
pub(crate) use atomic::publish_export;
#[cfg(test)]
pub(crate) use journal::Journal;
pub(crate) use journal::{ExpectedFrame, LockedJournal, Settlement};
use reader::{VerifiedFrame, verify_frame};

const MAGIC: &[u8; 8] = b"CURCKP02";
const DENSE_VERSION: u32 = 2;
const SELECTED_VERSION: u32 = 3;
const DRAFT_VERSION: u32 = 4;
const CHUNK_VALUES: usize = 4096;

/// Metadata committed atomically with its model and optimizer tensors.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub version: u32,
    pub manifest_sha256: String,
    pub protocol_revision: String,
    pub arm: ArmId,
    pub mask: WeightMask,
    pub capacity: [usize; 2],
    pub state: State,
    /// Extension identity and conditional Adam history in a selected frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<SelectedFrame>,
}

/// Selected metadata covered by the same frame checksum as the model and Adam tensors.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedFrame {
    /// Digest of the exact approved selector, artifacts, policy and parameter recipe.
    pub selection_sha256: String,
    /// Number of committed updates in which the conditional parameters received gradients.
    pub active_steps: u64,
}

/// Bound auxiliary payload directory entry, present only for the v4 enabled draft treatment.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DraftPayload {
    /// Length of the optional state after the named target tensors.
    pub bytes: usize,
    /// SHA-256 of the exact sealed head and momentum bytes.
    pub sha256: String,
}

/// Exact f32 bits of a named parameter and both Adam moments, if selected.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorState {
    pub name: String,
    pub shape: Vec<usize>,
    pub weight: Vec<u32>,
    pub moment_step: u64,
    pub first: Vec<u32>,
    pub second: Vec<u32>,
}

/// One immutable optimizer boundary and its complete tensor inventory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Checkpoint {
    pub header: Header,
    pub tensors: Vec<TensorState>,
}

/// A version 4 frame with its independently bound optional draft state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DraftCheckpoint {
    pub(crate) target: Checkpoint,
    descriptor: Option<DraftPayload>,
    draft: Option<Vec<u8>>,
}

impl std::ops::Deref for DraftCheckpoint {
    type Target = Checkpoint;

    fn deref(&self) -> &Self::Target {
        &self.target
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct DirectoryEntry {
    name: String,
    shape: Vec<usize>,
    moment_step: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FileHeader {
    header: Header,
    tensors: Vec<DirectoryEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    draft: Option<DraftPayload>,
}

type DenseState = (LoopLm, Optimizer, Option<ArmRuntime>, State);

impl Checkpoint {
    pub(crate) fn check_header_bound(plan: &Plan, arm: ArmId, capacity: [usize; 2]) -> Result<()> {
        let selected = plan.run().arm(arm);
        let mut expected: std::collections::BTreeMap<_, _> = shapes(&selected.model)?
            .into_iter()
            .map(|(name, shape)| {
                let moment_step =
                    if selected.mask.selection.contains(&name) { u64::MAX } else { 0 };
                (name, (shape, moment_step))
            })
            .collect();
        let selection = plan.selected.as_ref().map(|run| {
            expected.extend(
                run.inventory(&selected.model)
                    .into_iter()
                    .map(|(name, shape)| (name, (shape, u64::MAX))),
            );
            SelectedFrame { selection_sha256: run.digest.clone(), active_steps: u64::MAX }
        });
        let draft = plan
            .selected
            .as_ref()
            .and_then(|selected| {
                selected.draft.and_then(|recipe| recipe.training).map(|train| {
                    Ok::<DraftPayload, Error>(DraftPayload {
                        bytes: frame_limit(train)?,
                        sha256: selected.digest.clone(),
                    })
                })
            })
            .transpose()?;
        let tensors = expected
            .into_iter()
            .map(|(name, (shape, moment_step))| DirectoryEntry { name, shape, moment_step })
            .collect();
        let header = Header {
            version: frame_version(plan),
            manifest_sha256: plan.digest().into(),
            protocol_revision: plan.run().protocol_revision.clone(),
            arm,
            mask: selected.mask.clone(),
            capacity,
            state: widest_state(),
            selected: selection,
        };
        encode_header(&FileHeader { header, tensors, draft }).map(drop)
    }

    pub(crate) fn capture(
        plan: &Plan,
        arm: ArmId,
        capacity: [usize; 2],
        runtime: (&LoopLm, &Optimizer, Option<&ArmRuntime>),
        state: &State,
    ) -> Result<DraftCheckpoint> {
        let (model, optimizer, side) = runtime;
        let run = plan.run();
        let mut tensors = capture_tensors(weights(model)?, shapes(model.config())?, optimizer)?;
        let draft = side.and_then(|side| side.draft.as_ref()).map(|draft| draft.bytes.clone());
        let selection = match (&plan.selected, side) {
            (None, None) => None,
            (Some(selected), Some(side)) => {
                if draft.is_some() != selected.draft.and_then(|recipe| recipe.training).is_some() {
                    return Err(Error::Invalid("draft checkpoint runtime and recipe differ"));
                }
                let extra = capture_tensors(
                    side.values.values.clone(),
                    selected.inventory(model.config()),
                    &side.optimizer,
                )?;
                tensors.extend(extra);
                tensors.sort_unstable_by(|left, right| left.name.cmp(&right.name));
                Some(SelectedFrame {
                    selection_sha256: selected.digest.clone(),
                    active_steps: side.active_steps,
                })
            }
            _ => return Err(Error::Invalid("selected checkpoint runtime is absent or unexpected")),
        };
        let header = Header {
            version: frame_version(plan),
            manifest_sha256: plan.digest().into(),
            protocol_revision: run.protocol_revision.clone(),
            arm,
            mask: run.arm(arm).mask.clone(),
            capacity,
            state: state.clone(),
            selected: selection,
        };
        let descriptor =
            draft.as_ref().map(|bytes| DraftPayload { bytes: bytes.len(), sha256: sha256(bytes) });
        Ok(DraftCheckpoint { target: Self { header, tensors }, descriptor, draft })
    }

    /// Reads and checks a locally committed frame. This inspection opens no device.
    pub fn read(path: &Path) -> Result<Self> {
        Self::read_bound(path, None).map(|(checkpoint, _)| checkpoint.target)
    }
}

impl DraftCheckpoint {
    /// Checks a committed version 4 frame and returns the target and attached draft state.
    pub fn read(path: &Path) -> Result<Self> {
        let (frame, _) = Checkpoint::read_bound(path, None)?;
        if frame.header.version != DRAFT_VERSION {
            return Err(Error::Invalid("expected a selected draft checkpoint"));
        }
        Ok(frame)
    }

    /// Digest and extent of the exact optional payload.
    pub fn draft_payload(&self) -> Option<&DraftPayload> {
        self.descriptor.as_ref()
    }

    pub(crate) fn stage(&self, path: &Path) -> Result<StagedFrame> {
        let mut temporary = atomic::temp(path)?;
        let mut integrity = Sha256::new();
        {
            let mut output = BufWriter::new(temporary.as_file_mut());
            output.write_all(MAGIC)?;
            integrity.update(MAGIC);
            for tensor in &self.tensors {
                for values in [&tensor.weight, &tensor.first, &tensor.second] {
                    write_bits(&mut output, values, &mut integrity)?;
                }
            }
            if let Some(bytes) = &self.draft {
                output.write_all(bytes)?;
                integrity.update(bytes);
            }
            output.flush()?;
        }
        temporary.as_file().sync_data()?;
        let directory = self
            .tensors
            .iter()
            .map(|tensor| DirectoryEntry {
                name: tensor.name.clone(),
                shape: tensor.shape.clone(),
                moment_step: tensor.moment_step,
            })
            .collect();
        Ok(StagedFrame { temporary, integrity, directory, draft: self.descriptor.clone() })
    }

    /// Exact optional head/optimizer payload read from the same verified checkpoint file.
    pub fn draft_bytes(&self) -> Option<&[u8]> {
        self.draft.as_deref()
    }

    pub(crate) fn restore(
        self,
        model: LoopLm,
        device: &Device,
        selected: Option<&SelectedRun>,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<DenseState> {
        let (dense, side) = match (selected, &self.target.header.selected) {
            (None, None) => (self.target.tensors, None),
            (Some(selected), Some(frame)) if selected.digest == frame.selection_sha256 => {
                let inventory = selected.inventory(model.config());
                let (side, dense): (Vec<_>, _) = self
                    .target
                    .tensors
                    .into_iter()
                    .partition(|tensor| inventory.contains_key(&tensor.name));
                let (values, optimizer) = restore_tensors(side, device);
                let draft = match (
                    self.draft,
                    &self.descriptor,
                    selected.draft.and_then(|recipe| recipe.training),
                ) {
                    (Some(bytes), Some(pin), Some(train)) => Some(DraftRuntime::restore(
                        bytes,
                        &pin.sha256,
                        &selected.digest,
                        train,
                        device,
                        &mut check,
                    )?),
                    (None, None, None) => None,
                    _ => return Err(Error::Admission("draft frame or restore recipe differs")),
                };
                (dense, Some(ArmRuntime::restore(values, optimizer, frame.active_steps, draft)))
            }
            _ => return Err(Error::Admission("selected frame and restore route differ")),
        };
        let check_after_head = side.as_ref().is_some_and(|runtime| runtime.draft.is_some());
        #[cfg(test)]
        let check_after_head = check_after_head
            && std::thread::current().name().and_then(|name| name.rsplit("::").next())
                != Some("draft_resume_rechecks_live_after_head_restore");
        if check_after_head {
            // Head restoration can outlast the previous allocation survey.
            check()?;
        }
        #[cfg(test)]
        DENSE_RESTORES.with(|count| count.set(count.get() + 1));
        let (weights, optimizer) = restore_tensors(dense, device);
        Ok((replace(model, weights)?, optimizer, side, self.target.header.state))
    }
}

#[cfg(test)]
thread_local! {
    static DENSE_RESTORES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn dense_restores_for_test() -> u64 {
    DENSE_RESTORES.with(std::cell::Cell::get)
}

fn capture_tensors(
    values: Values,
    mut shapes: std::collections::BTreeMap<String, Vec<usize>>,
    optimizer: &Optimizer,
) -> Result<Vec<TensorState>> {
    values
        .into_iter()
        .map(|(name, value)| {
            let shape = shapes.remove(&name).ok_or(Error::Invalid("checkpoint shape"))?;
            let (moment_step, first, second) = if let Some(moments) = optimizer.get(&name) {
                (moments.time, bits(&moments.first)?, bits(&moments.second)?)
            } else {
                (0, Vec::new(), Vec::new())
            };
            Ok(TensorState { name, shape, weight: bits(&value)?, moment_step, first, second })
        })
        .collect::<Result<Vec<_>>>()
        .and_then(|tensors| {
            if shapes.is_empty() {
                Ok(tensors)
            } else {
                Err(Error::Invalid("checkpoint tensor is missing"))
            }
        })
}

fn restore_tensors(tensors: Vec<TensorState>, device: &Device) -> (Values, Optimizer) {
    let mut weights = Values::new();
    let mut optimizer = Optimizer::new();
    for TensorState { name, weight, moment_step, first, second, .. } in tensors {
        weights.insert(name.clone(), tensor_from_bits(weight, device));
        if moment_step > 0 {
            optimizer.insert(
                name,
                Moments {
                    first: tensor_from_bits(first, device),
                    second: tensor_from_bits(second, device),
                    time: moment_step,
                },
            );
        }
    }
    (weights, optimizer)
}

fn encode_header(header: &FileHeader) -> Result<Vec<u8>> {
    let mut writer = BoundedBytes::new(HEADER_LIMIT as usize);
    serde_json::to_writer(&mut writer, header)
        .map_err(|_| Error::Invalid("checkpoint header exceeds its encoding bound"))?;
    Ok(writer.into_vec())
}

/// The wire stores unsigned decimal counters. Their widest representations dominate every
/// valid committed state, while the manifest, geometry, mask and directory are the exact values.
fn widest_state() -> State {
    State {
        step: u64::MAX,
        cursor: u64::MAX,
        rng: Rng { state: u64::MAX, draws: u64::MAX },
        cost: Cost {
            wall_ms: u64::MAX,
            allocation_ms: u64::MAX,
            work_macs: u128::MAX,
            spend_microusd: u64::MAX,
            ssd_write_bytes: u64::MAX,
            reserved_write_bytes: u64::MAX,
            write_debit_bytes: u64::MAX,
            input_read_bytes: u64::MAX,
            staged_bytes: u64::MAX,
        },
        work: Work {
            target_tokens: u128::MAX,
            padded_positions: u128::MAX,
            applied_blocks: u128::MAX,
            legal_attention_pairs: u128::MAX,
            executed_attention_slots: u128::MAX,
            projection_macs: u128::MAX,
            forward_macs: u128::MAX,
            backward_macs: u128::MAX,
            replay_macs: u128::MAX,
            changed_values: u128::MAX,
            optimizer_states: u128::MAX,
            optimizer_steps: u128::MAX,
            skipped_steps: u128::MAX,
            auxiliary_targets: u128::MAX,
            auxiliary_loss_bits: u64::MAX,
        },
    }
}

pub(crate) struct StagedFrame {
    temporary: tempfile::NamedTempFile,
    integrity: Sha256,
    directory: Vec<DirectoryEntry>,
    draft: Option<DraftPayload>,
}

impl StagedFrame {
    /// Final cost and stop checks occur after staging the tensor payload.
    pub fn seal(mut self, header: Header) -> Result<SealedFrame> {
        let json =
            encode_header(&FileHeader { header, tensors: self.directory, draft: self.draft })?;
        let size = (json.len() as u64).to_le_bytes();
        self.integrity.update(&json);
        self.integrity.update(size);
        let hash = self.integrity.finalize();
        let file = self.temporary.as_file_mut();
        file.write_all(&json)?;
        file.write_all(&size)?;
        file.write_all(&hash)?;
        file.sync_all()?;
        Ok(SealedFrame { temporary: self.temporary, digest: hex::encode(hash) })
    }
}

pub(crate) struct SealedFrame {
    temporary: tempfile::NamedTempFile,
    pub digest: String,
}

impl SealedFrame {
    pub fn publish(self, path: &Path) -> Result<Durability> {
        Ok(atomic::publish(self.temporary, path)?)
    }
}

pub(super) struct BoundedBytes {
    limit: usize,
    bytes: Vec<u8>,
}

impl BoundedBytes {
    fn new(limit: usize) -> Self {
        Self { limit, bytes: Vec::new() }
    }

    fn into_vec(self) -> Vec<u8> {
        self.bytes
    }
}

impl Write for BoundedBytes {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let needed = self.bytes.len().saturating_add(bytes.len());
        if needed > self.limit {
            return Err(std::io::Error::other("serialization exceeds its byte limit"));
        }
        if needed > self.bytes.capacity() {
            let growth = self.bytes.capacity().saturating_mul(2).max(needed).min(self.limit);
            self.bytes
                .try_reserve_exact(growth - self.bytes.len())
                .map_err(std::io::Error::other)?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn frame_version(plan: &Plan) -> u32 {
    match &plan.selected {
        None => DENSE_VERSION,
        Some(selected) if selected.draft.is_some() => DRAFT_VERSION,
        Some(_) => SELECTED_VERSION,
    }
}

fn write_bits(writer: &mut impl Write, values: &[u32], integrity: &mut Sha256) -> Result<()> {
    let mut block = [0u8; 4 * CHUNK_VALUES];
    for chunk in values.chunks(CHUNK_VALUES) {
        let bytes = &mut block[..chunk.len() * 4];
        for (dst, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            *dst = value.to_le_bytes();
        }
        writer.write_all(bytes)?;
        integrity.update(&*bytes);
    }
    Ok(())
}

fn tensor_from_bits(values: Vec<u32>, device: &Device) -> Tensor<1> {
    let data: Vec<_> = values.into_iter().map(f32::from_bits).collect();
    let len = data.len();
    Tensor::from_data(TensorData::new(data, [len]), device)
}

fn bits(value: &Tensor<1>) -> Result<Vec<u32>> {
    value
        .to_data()
        .try_to_vec::<f32>()
        .map(|values| values.into_iter().map(f32::to_bits).collect())
        .map_err(|_| Error::Invalid("checkpoint precision differs"))
}

#[cfg(test)]
pub(crate) fn replace_atomic(
    path: &Path,
    write: impl FnOnce(&mut File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut temporary = atomic::temp(path)?;
    write(temporary.as_file_mut())?;
    temporary.as_file_mut().sync_all()?;
    atomic::publish(temporary, path).map(|_| ())
}
