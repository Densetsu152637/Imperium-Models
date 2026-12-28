use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::looped::LoopLm;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    admission::Plan,
    manifest::{ArmId, WeightMask},
    parameters::{Values, replace, shapes, weights},
    step::{Moments, Optimizer},
    trainer::{State, Trainer},
};

const MAGIC: &[u8; 8] = b"CURTRAIN";
const MAX_HEADER: usize = 64 << 20;
const DIGEST_BYTES: u64 = 32;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub version: u32,
    pub manifest_sha256: String,
    pub protocol_revision: String,
    pub arm: ArmId,
    pub mask: WeightMask,
    pub state: State,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorState {
    pub name: String,
    pub shape: Vec<usize>,
    pub weight: Vec<u32>,
    pub moment_step: u64,
    pub first: Vec<u32>,
    pub second: Vec<u32>,
}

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
    pub(crate) fn capture(
        trainer: &Trainer,
        model: &LoopLm,
        optimizer: &Optimizer,
        state: &State,
    ) -> Result<Self> {
        let run = trainer.plan.run();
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
            version: 1,
            manifest_sha256: trainer.plan.digest().into(),
            protocol_revision: run.protocol_revision.clone(),
            arm: trainer.arm,
            mask: run.arm(trainer.arm).mask.clone(),
            state: state.clone(),
        };
        Ok(Self { header, tensors })
    }

    /// Loads the sole committed frame and rejects malformed extents or trailing data.
    /// The path is a trusted operator checkpoint path.
    pub fn read(path: &Path) -> Result<Self> {
        Self::read_bound(path, None)
    }

    pub(crate) fn read_bound(path: &Path, expected: Option<(&Plan, ArmId)>) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut file = BufReader::new(file);
        let mut tag = [0; 8];
        file.read_exact(&mut tag)?;
        if &tag != MAGIC {
            return Err(Error::Invalid("training checkpoint signature"));
        }
        file.read_exact(&mut tag)?;
        let header_size = u64::from_le_bytes(tag);
        if header_size > MAX_HEADER as u64 || header_size.saturating_add(16 + DIGEST_BYTES) > len {
            return Err(Error::Invalid("training checkpoint header extent"));
        }
        let mut bytes = vec![0; header_size as usize];
        file.read_exact(&mut bytes)?;
        let FileHeader { header, tensors } = serde_json::from_slice(&bytes)?;
        check_directory(&header, &tensors, expected, len - 16 - header_size - DIGEST_BYTES)?;
        let mut integrity = Sha256::new();
        integrity.update(&bytes);
        let tensors = tensors
            .into_iter()
            .map(|entry| read_tensor(&mut file, entry, &mut integrity))
            .collect::<Result<_>>()?;
        let mut recorded = [0; DIGEST_BYTES as usize];
        file.read_exact(&mut recorded)?;
        let computed: [u8; DIGEST_BYTES as usize] = integrity.finalize().into();
        if computed != recorded {
            return Err(Error::Invalid("checkpoint checksum differs"));
        }
        Ok(Self { header, tensors })
    }

    pub(crate) fn save(&self, path: &Path, precommit: impl FnOnce() -> Result<()>) -> Result<()> {
        let entries = self
            .tensors
            .iter()
            .map(|tensor| DirectoryEntry {
                name: tensor.name.clone(),
                shape: tensor.shape.clone(),
                moment_step: tensor.moment_step,
            })
            .collect();
        let json =
            serde_json::to_vec(&FileHeader { header: self.header.clone(), tensors: entries })?;
        if json.len() > MAX_HEADER {
            return Err(Error::Invalid("checkpoint header too large"));
        }
        replace_atomic_checked(
            path,
            |file| {
                let mut output = BufWriter::new(file);
                output.write_all(MAGIC)?;
                output.write_all(&(json.len() as u64).to_le_bytes())?;
                output.write_all(&json)?;
                let mut integrity = Sha256::new();
                integrity.update(&json);
                for tensor in &self.tensors {
                    for values in [&tensor.weight, &tensor.first, &tensor.second] {
                        for &value in values {
                            let bytes = value.to_le_bytes();
                            integrity.update(bytes);
                            output.write_all(&bytes)?;
                        }
                    }
                }
                output.write_all(&integrity.finalize())?;
                output.flush()
            },
            precommit,
        )?;
        Ok(())
    }

    pub(crate) fn restore(
        self,
        model: LoopLm,
        device: &Device,
    ) -> Result<(LoopLm, Optimizer, State)> {
        let mut weights = Values::new();
        let mut optimizer = Optimizer::new();
        for TensorState { name, weight, moment_step, first, second, .. } in self.tensors {
            weights.insert(name.clone(), tensor_from_bits(weight, device)?);
            if moment_step > 0 {
                optimizer.insert(
                    name,
                    Moments {
                        first: tensor_from_bits(first, device)?,
                        second: tensor_from_bits(second, device)?,
                        time: moment_step,
                    },
                );
            }
        }
        Ok((replace(model, weights)?, optimizer, self.header.state))
    }
}

fn check_directory(
    header: &Header,
    tensors: &[DirectoryEntry],
    expected: Option<(&Plan, ArmId)>,
    payload: u64,
) -> Result<()> {
    if header.version != 1 || tensors.is_empty() {
        return Err(Error::Invalid("training checkpoint version or inventory"));
    }
    let mut count = None;
    if let Some((plan, arm)) = expected {
        let run = plan.run();
        let config = run.arm(arm);
        if header.manifest_sha256 != plan.digest()
            || header.protocol_revision != run.protocol_revision
            || header.arm != arm
            || header.mask != config.mask
        {
            return Err(Error::Admission("training checkpoint manifest differs"));
        }
        header.state.validate(run, arm)?;
        count = Some(shapes(&config.model)?);
    }
    let mut bytes = 0u64;
    let mut previous = "";
    for entry in tensors {
        if entry.name.as_str() <= previous {
            return Err(Error::Invalid("checkpoint parameter names are unordered or duplicated"));
        }
        previous = &entry.name;
        if let Some(shapes) = &mut count {
            let moment_step =
                if header.mask.selection.contains(&entry.name) { header.state.step } else { 0 };
            if shapes.remove(&entry.name).as_ref() != Some(&entry.shape)
                || entry.moment_step != moment_step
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
    if bytes != payload || count.is_some_and(|shapes| !shapes.is_empty()) {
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
    let weight = read_bits(reader, count, integrity)?;
    let (first, second) = if entry.moment_step == 0 {
        (Vec::new(), Vec::new())
    } else {
        (read_bits(reader, count, integrity)?, read_bits(reader, count, integrity)?)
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

fn read_bits(reader: &mut impl Read, count: usize, integrity: &mut Sha256) -> Result<Vec<u32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::Invalid("checkpoint tensor allocation"))?;
    let mut bytes = [0; 4];
    for _ in 0..count {
        reader.read_exact(&mut bytes)?;
        integrity.update(bytes);
        let value = u32::from_le_bytes(bytes);
        if !f32::from_bits(value).is_finite() {
            return Err(Error::Invalid("nonfinite checkpoint tensor"));
        }
        values.push(value);
    }
    Ok(values)
}

fn tensor_from_bits(values: Vec<u32>, device: &Device) -> Result<Tensor<1>> {
    let data: Vec<_> = values.into_iter().map(f32::from_bits).collect();
    let len = data.len();
    Ok(Tensor::from_data(TensorData::new(data, [len]), device))
}

fn bits(value: &Tensor<1>) -> Result<Vec<u32>> {
    value
        .to_data()
        .try_to_vec::<f32>()
        .map(|values| values.into_iter().map(f32::to_bits).collect())
        .map_err(|_| Error::Invalid("checkpoint precision differs"))
}

/// Replaces a checkpoint only after all bytes are written and flushed to disk.
#[cfg(test)]
pub(crate) fn replace_atomic(
    path: &Path,
    write: impl FnOnce(&mut File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    replace_atomic_checked(path, write, || Ok(()))
        .map_err(|error| std::io::Error::other(error.to_string()))
}

fn replace_atomic_checked(
    path: &Path,
    write: impl FnOnce(&mut File) -> std::io::Result<()>,
    precommit: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let parent =
        path.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    write(temporary.as_file_mut())?;
    temporary.as_file_mut().sync_all()?;
    precommit()?;
    temporary.persist(path).map_err(|error| error.error)?;
    // Replacement is already committed. Retrying the step on a directory-sync
    // failure could publish it twice. The file itself was synced before replacement.
    #[cfg(unix)]
    let _ = File::open(parent).and_then(|dir| dir.sync_all());
    Ok(())
}

pub(crate) fn append_attempt(path: &Path, attempt: &crate::trainer::AttemptRecord) -> Result<()> {
    let journal = attempt_path(path);
    let mut file = OpenOptions::new().create(true).append(true).open(journal)?;
    let mut record = serde_json::to_vec(attempt)?;
    record.push(b'\n');
    file.write_all(&record)?;
    file.sync_data()?;
    Ok(())
}

fn attempt_path(path: &Path) -> std::path::PathBuf {
    sidecar_path(path, ".attempts.jsonl")
}

fn sidecar_path(path: &Path, suffix: &str) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

pub(crate) fn unfinished_cost(
    path: &Path,
    plan: &Plan,
    arm: ArmId,
    next_step: u64,
) -> Result<crate::ledger::Cost> {
    let file = match File::open(attempt_path(path)) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(crate::ledger::Cost::default());
        }
        Err(error) => return Err(error.into()),
    };
    let mut cost = crate::ledger::Cost::default();
    for line in BufReader::new(file).lines() {
        let attempt: crate::trainer::AttemptRecord = serde_json::from_str(&line?)?;
        if attempt.run_sha256 == plan.digest()
            && attempt.arm == arm
            && attempt.next_step == next_step
            && attempt.reason.is_some()
        {
            cost = cost.total(attempt.cost);
        }
    }
    Ok(cost)
}

pub(crate) fn lock_step(path: &Path, plan: &Plan, arm: ArmId, committed_step: u64) -> Result<File> {
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(sidecar_path(path, ".lock"))?;
    lock.try_lock().map_err(|_| Error::Admission("checkpoint path is already being updated"))?;
    let existing = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && committed_step == 0 => {
            return Ok(lock);
        }
        Err(error) => return Err(error.into()),
    };
    let existing = read_header(existing)?;
    if existing.manifest_sha256 != plan.digest()
        || existing.arm != arm
        || existing.state.step != committed_step
    {
        return Err(Error::Admission("checkpoint was replaced since trainer start or resume"));
    }
    Ok(lock)
}

fn read_header(file: File) -> Result<Header> {
    let len = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut tag = [0; 8];
    reader.read_exact(&mut tag)?;
    if &tag != MAGIC {
        return Err(Error::Invalid("training checkpoint signature"));
    }
    reader.read_exact(&mut tag)?;
    let size = u64::from_le_bytes(tag);
    if size > MAX_HEADER as u64 || size.saturating_add(16 + DIGEST_BYTES) > len {
        return Err(Error::Invalid("training checkpoint header extent"));
    }
    let mut bytes = vec![0; size as usize];
    reader.read_exact(&mut bytes)?;
    let file_header: FileHeader = serde_json::from_slice(&bytes)?;
    Ok(file_header.header)
}
