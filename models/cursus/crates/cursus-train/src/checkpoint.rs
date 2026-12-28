use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::LoopLm;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    accounting::{Cost, HEADER_LIMIT, Work},
    admission::Plan,
    manifest::{ArmId, WeightMask},
    parameters::{Values, replace, shapes, weights},
    state::{Rng, State},
    step::{Moments, Optimizer},
};

mod atomic;
mod journal;

pub use atomic::Durability;
pub(crate) use atomic::publish_export;
pub(crate) use journal::{ExpectedFrame, LockedJournal, Settlement};

const MAGIC: &[u8; 8] = b"CURCKP02";
const TRAILER: u64 = 40;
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
}

impl Checkpoint {
    pub(crate) fn check_header_bound(plan: &Plan, arm: ArmId, capacity: [usize; 2]) -> Result<()> {
        let selected = plan.run().arm(arm);
        let tensors = shapes(&selected.model)?
            .into_iter()
            .map(|(name, shape)| {
                let moment_step =
                    if selected.mask.selection.contains(&name) { u64::MAX } else { 0 };
                DirectoryEntry { name, shape, moment_step }
            })
            .collect();
        let header = Header {
            version: 2,
            manifest_sha256: plan.digest().into(),
            protocol_revision: plan.run().protocol_revision.clone(),
            arm,
            mask: selected.mask.clone(),
            capacity,
            state: widest_state(),
        };
        encode_header(&FileHeader { header, tensors }).map(drop)
    }

    pub(crate) fn capture(
        plan: &Plan,
        arm: ArmId,
        capacity: [usize; 2],
        model: &LoopLm,
        optimizer: &Optimizer,
        state: &State,
    ) -> Result<Self> {
        let run = plan.run();
        let shapes = shapes(model.config())?;
        let mut tensors = Vec::with_capacity(shapes.len());
        for (name, value) in weights(model)? {
            let shape = shapes.get(&name).ok_or(Error::Invalid("checkpoint shape"))?.clone();
            let (moment_step, first, second) = if let Some(moments) = optimizer.get(&name) {
                (moments.time, bits(&moments.first)?, bits(&moments.second)?)
            } else {
                (0, Vec::new(), Vec::new())
            };
            tensors.push(TensorState {
                name,
                shape,
                weight: bits(&value)?,
                moment_step,
                first,
                second,
            });
        }
        let header = Header {
            version: 2,
            manifest_sha256: plan.digest().into(),
            protocol_revision: run.protocol_revision.clone(),
            arm,
            mask: run.arm(arm).mask.clone(),
            capacity,
            state: state.clone(),
        };
        Ok(Self { header, tensors })
    }

    /// Reads and checks a locally committed frame. This inspection opens no device.
    pub fn read(path: &Path) -> Result<Self> {
        Self::read_bound(path, None).map(|(checkpoint, _)| checkpoint)
    }

    pub(crate) fn read_bound(
        path: &Path,
        expected: Option<(&Plan, ArmId, [usize; 2])>,
    ) -> Result<(Self, String)> {
        let mut file = BufReader::new(File::open(path)?);
        let trailer = read_trailer(&mut file)?;
        let mut bytes = vec![0; trailer.size as usize];
        file.seek(SeekFrom::Start(trailer.payload_end))?;
        file.read_exact(&mut bytes)?;
        let FileHeader { header, tensors } = serde_json::from_slice(&bytes)?;
        check_directory(&header, &tensors, expected, trailer.payload_end - MAGIC.len() as u64)?;
        let mut integrity = Sha256::new();
        integrity.update(MAGIC);
        file.seek(SeekFrom::Start(MAGIC.len() as u64))?;
        let tensors = tensors
            .into_iter()
            .map(|entry| read_tensor(&mut file, entry, &mut integrity))
            .collect::<Result<_>>()?;
        integrity.update(bytes);
        integrity.update(trailer.size.to_le_bytes());
        let computed: [u8; 32] = integrity.finalize().into();
        if computed != trailer.fingerprint {
            return Err(Error::Invalid("checkpoint checksum differs"));
        }
        Ok((Self { header, tensors }, hex::encode(computed)))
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
        Ok(StagedFrame { temporary, integrity, directory })
    }

    pub(crate) fn restore(
        self,
        model: LoopLm,
        device: &Device,
    ) -> Result<(LoopLm, Optimizer, State)> {
        let mut weights = Values::new();
        let mut optimizer = Optimizer::new();
        for TensorState { name, weight, moment_step, first, second, .. } in self.tensors {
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
        Ok((replace(model, weights)?, optimizer, self.header.state))
    }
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
}

impl StagedFrame {
    /// Final cost and stop checks occur after staging the tensor payload.
    pub fn seal(mut self, header: Header) -> Result<SealedFrame> {
        let json = encode_header(&FileHeader { header, tensors: self.directory })?;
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

pub(crate) struct VerifiedFrame {
    pub digest: String,
    pub state: State,
}

pub(crate) fn verify_frame(
    path: &Path,
    plan: &Plan,
    arm: ArmId,
    shape: [usize; 2],
) -> Result<Option<VerifiedFrame>> {
    let mut file = match File::open(path) {
        Ok(file) => BufReader::new(file),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let trailer = read_trailer(&mut file)?;
    let mut bytes = vec![0; trailer.size as usize];
    file.seek(SeekFrom::Start(trailer.payload_end))?;
    file.read_exact(&mut bytes)?;
    let FileHeader { header, tensors } = serde_json::from_slice(&bytes)?;
    check_directory(
        &header,
        &tensors,
        Some((plan, arm, shape)),
        trailer.payload_end - MAGIC.len() as u64,
    )?;
    let mut integrity = Sha256::new();
    file.seek(SeekFrom::Start(0))?;
    let mut remaining = trailer.payload_end;
    let mut buffer = [0; 16 * 1024];
    while remaining != 0 {
        let length = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..length])?;
        integrity.update(&buffer[..length]);
        remaining -= length as u64;
    }
    integrity.update(bytes);
    integrity.update(trailer.size.to_le_bytes());
    let computed = integrity.finalize();
    if computed[..] != trailer.fingerprint {
        return Err(Error::Invalid("checkpoint checksum differs"));
    }
    Ok(Some(VerifiedFrame { digest: hex::encode(computed), state: header.state }))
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

struct FrameTrailer {
    size: u64,
    payload_end: u64,
    fingerprint: [u8; 32],
}

fn read_trailer(file: &mut (impl Read + Seek)) -> Result<FrameTrailer> {
    let len = file.seek(SeekFrom::End(0))?;
    if len < MAGIC.len() as u64 + TRAILER {
        return Err(Error::Invalid("short checkpoint frame"));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut signature = [0u8; 8];
    file.read_exact(&mut signature)?;
    if &signature != MAGIC {
        return Err(Error::Invalid("training checkpoint signature"));
    }
    file.seek(SeekFrom::End(-(TRAILER as i64)))?;
    let mut size = [0u8; 8];
    file.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    if size > HEADER_LIMIT || len < MAGIC.len() as u64 + TRAILER + size {
        return Err(Error::Invalid("training checkpoint header extent"));
    }
    let mut fingerprint = [0; 32];
    file.read_exact(&mut fingerprint)?;
    Ok(FrameTrailer { size, payload_end: len - TRAILER - size, fingerprint })
}

fn check_directory(
    header: &Header,
    tensors: &[DirectoryEntry],
    expected: Option<(&Plan, ArmId, [usize; 2])>,
    payload: u64,
) -> Result<()> {
    if header.version != 2 || tensors.is_empty() {
        return Err(Error::Invalid("training checkpoint version or inventory"));
    }
    let mut expected_names = None;
    if let Some((plan, arm, capacity)) = expected {
        let run = plan.run();
        let config = run.arm(arm);
        if header.manifest_sha256 != plan.digest()
            || header.protocol_revision != run.protocol_revision
            || header.arm != arm
            || header.mask != config.mask
            || header.capacity != capacity
        {
            return Err(Error::Admission("training checkpoint manifest or sampling shape differs"));
        }
        header.state.validate(plan, arm, capacity)?;
        expected_names = Some(shapes(&config.model)?);
    }
    let mut bytes = 0u64;
    let mut previous = "";
    for entry in tensors {
        if entry.name.as_str() <= previous {
            return Err(Error::Invalid("checkpoint parameter names are unordered or duplicated"));
        }
        previous = &entry.name;
        if let Some(names) = &mut expected_names {
            let step =
                if header.mask.selection.contains(&entry.name) { header.state.step } else { 0 };
            if names.remove(&entry.name).as_ref() != Some(&entry.shape) || entry.moment_step != step
            {
                return Err(Error::Invalid("checkpoint shape or optimizer step differs"));
            }
        }
        let size = u64::try_from(extent(&entry.shape)?)
            .map_err(|_| Error::Invalid("checkpoint extent"))?;
        let stride = if entry.moment_step == 0 { 4 } else { 12 };
        bytes = size
            .checked_mul(stride)
            .and_then(|this| bytes.checked_add(this))
            .ok_or(Error::Invalid("checkpoint payload overflow"))?;
    }
    if bytes != payload || expected_names.is_some_and(|names| !names.is_empty()) {
        return Err(Error::Invalid("checkpoint payload or inventory is incomplete"));
    }
    Ok(())
}

fn extent(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(Error::Invalid("empty checkpoint tensor"));
    }
    shape
        .iter()
        .try_fold(1usize, |size, dim| size.checked_mul(*dim))
        .ok_or(Error::Invalid("checkpoint tensor extent"))
}

fn read_tensor(
    reader: &mut impl Read,
    entry: DirectoryEntry,
    integrity: &mut Sha256,
) -> Result<TensorState> {
    let count = extent(&entry.shape)?;
    let weight = read_bits(reader, count, integrity, false)?;
    let (first, second) = if entry.moment_step == 0 {
        (Vec::new(), Vec::new())
    } else {
        (read_bits(reader, count, integrity, false)?, read_bits(reader, count, integrity, true)?)
    };
    Ok(TensorState {
        name: entry.name,
        shape: entry.shape,
        weight,
        moment_step: entry.moment_step,
        first,
        second,
    })
}

fn read_bits(
    reader: &mut impl Read,
    count: usize,
    integrity: &mut Sha256,
    nonnegative: bool,
) -> Result<Vec<u32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::Invalid("checkpoint tensor allocation"))?;
    let mut block = [0u8; 4 * CHUNK_VALUES];
    while values.len() < count {
        let size = (count - values.len()).min(CHUNK_VALUES) * 4;
        let bytes = &mut block[..size];
        reader.read_exact(bytes)?;
        integrity.update(&*bytes);
        for value in bytes.as_chunks::<4>().0 {
            let value = u32::from_le_bytes(*value);
            let float = f32::from_bits(value);
            if !float.is_finite() || (nonnegative && float < 0.0) {
                return Err(Error::Invalid(
                    "checkpoint tensor contains an invalid moment or weight",
                ));
            }
            values.push(value);
        }
    }
    Ok(values)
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
