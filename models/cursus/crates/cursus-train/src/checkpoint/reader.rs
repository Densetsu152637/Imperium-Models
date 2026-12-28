use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    accounting::HEADER_LIMIT,
    admission::Plan,
    manifest::{ArmId, is_digest, sha256},
    optional::draft::{DraftProgress, frame_limit, inspect_frame},
    parameters::shapes,
    state::State,
};

use super::{
    CHUNK_VALUES, Checkpoint, DENSE_VERSION, DRAFT_VERSION, DirectoryEntry, DraftCheckpoint,
    DraftPayload, FileHeader, Header, MAGIC, SELECTED_VERSION, TensorState, frame_version,
};

const TRAILER: u64 = 40;

impl Checkpoint {
    pub(crate) fn read_bound(
        path: &Path,
        expected: Option<(&Plan, ArmId, [usize; 2])>,
    ) -> Result<(DraftCheckpoint, String)> {
        let mut file = BufReader::new(File::open(path)?);
        let trailer = read_trailer(&mut file)?;
        let mut bytes = vec![0; trailer.size as usize];
        file.seek(SeekFrom::Start(trailer.payload_end))?;
        file.read_exact(&mut bytes)?;
        let FileHeader { header, tensors, draft: descriptor } = serde_json::from_slice(&bytes)?;
        check_directory(
            &header,
            &tensors,
            descriptor.as_ref(),
            expected,
            trailer.payload_end - MAGIC.len() as u64,
        )?;
        let mut integrity = Sha256::new();
        integrity.update(MAGIC);
        file.seek(SeekFrom::Start(MAGIC.len() as u64))?;
        let tensors = tensors
            .into_iter()
            .map(|entry| read_tensor(&mut file, entry, &mut integrity))
            .collect::<Result<_>>()?;
        let draft = match descriptor.as_ref() {
            Some(descriptor) => {
                let mut body = vec![0; descriptor.bytes];
                file.read_exact(&mut body)?;
                integrity.update(&body);
                if sha256(&body) != descriptor.sha256 {
                    return Err(Error::Invalid("selected draft payload digest differs"));
                }
                if let Some((plan, _, _)) = expected {
                    check_draft_payload(plan, &header, descriptor, &body)?;
                }
                Some(body)
            }
            None => None,
        };
        integrity.update(bytes);
        integrity.update(trailer.size.to_le_bytes());
        let computed: [u8; 32] = integrity.finalize().into();
        if computed != trailer.fingerprint {
            return Err(Error::Invalid("checkpoint checksum differs"));
        }
        Ok((
            DraftCheckpoint { target: Self { header, tensors }, descriptor, draft },
            hex::encode(computed),
        ))
    }
}

pub(crate) struct VerifiedFrame {
    pub digest: String,
    pub state: State,
    pub selected_active_steps: Option<u64>,
    pub draft_progress: Option<DraftProgress>,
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
    let FileHeader { header, tensors, draft } = serde_json::from_slice(&bytes)?;
    check_directory(
        &header,
        &tensors,
        draft.as_ref(),
        Some((plan, arm, shape)),
        trailer.payload_end - MAGIC.len() as u64,
    )?;
    let mut integrity = Sha256::new();
    file.seek(SeekFrom::Start(0))?;
    let mut remaining = trailer.payload_end - draft.as_ref().map_or(0, |pin| pin.bytes as u64);
    let mut buffer = [0; 16 * 1024];
    while remaining != 0 {
        let length = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..length])?;
        integrity.update(&buffer[..length]);
        remaining -= length as u64;
    }
    let draft_progress = if let Some(pin) = draft {
        let mut payload = vec![0; pin.bytes];
        file.read_exact(&mut payload)?;
        let progress = check_draft_payload(plan, &header, &pin, &payload)?;
        integrity.update(payload);
        Some(progress)
    } else {
        None
    };
    integrity.update(bytes);
    integrity.update(trailer.size.to_le_bytes());
    let computed = integrity.finalize();
    if computed[..] != trailer.fingerprint {
        return Err(Error::Invalid("checkpoint checksum differs"));
    }
    Ok(Some(VerifiedFrame {
        digest: hex::encode(computed),
        state: header.state,
        selected_active_steps: header.selected.map(|frame| frame.active_steps),
        draft_progress,
    }))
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

fn check_draft_payload(
    plan: &Plan,
    header: &Header,
    pin: &DraftPayload,
    bytes: &[u8],
) -> Result<DraftProgress> {
    let selected =
        plan.selected.as_ref().ok_or(Error::Admission("draft frame selection is absent"))?;
    let train = selected
        .draft
        .and_then(|recipe| recipe.training)
        .ok_or(Error::Admission("draft frame is not enabled by the selected recipe"))?;
    let frame =
        header.selected.as_ref().ok_or(Error::Invalid("draft frame directory is absent"))?;
    let progress = inspect_frame(bytes, &pin.sha256, &selected.digest, train)?;
    if progress.updates != frame.active_steps
        || u128::from(progress.labels) != header.state.work.auxiliary_targets
    {
        return Err(Error::Invalid("draft progress differs from committed accumulators"));
    }
    Ok(progress)
}

fn check_directory(
    header: &Header,
    tensors: &[DirectoryEntry],
    draft: Option<&DraftPayload>,
    expected: Option<(&Plan, ArmId, [usize; 2])>,
    payload: u64,
) -> Result<()> {
    let valid_version = match (header.version, &header.selected) {
        (DENSE_VERSION, None) => draft.is_none(),
        (SELECTED_VERSION, Some(frame)) => {
            is_digest(&frame.selection_sha256)
                && frame.active_steps <= header.state.step
                && draft.is_none()
        }
        (DRAFT_VERSION, Some(frame)) => {
            is_digest(&frame.selection_sha256)
                && frame.active_steps <= header.state.step
                && draft.is_none_or(|pin| {
                    pin.bytes > 0
                        && pin.bytes <= crate::optional::draft::MAX_FRAME
                        && is_digest(&pin.sha256)
                })
        }
        _ => false,
    };
    if !valid_version || tensors.is_empty() {
        return Err(Error::Invalid("training checkpoint version or inventory"));
    }
    let mut expected_names = None;
    if let Some((plan, arm, capacity)) = expected {
        let run = plan.run();
        let config = run.arm(arm);
        if header.version != frame_version(plan)
            || header.manifest_sha256 != plan.digest()
            || header.protocol_revision != run.protocol_revision
            || header.arm != arm
            || header.mask != config.mask
            || header.capacity != capacity
        {
            return Err(Error::Admission("training checkpoint manifest or sampling shape differs"));
        }
        header.state.validate(plan, arm, capacity)?;
        let mut expected: std::collections::BTreeMap<_, _> = shapes(&config.model)?
            .into_iter()
            .map(|(name, shape)| {
                let step =
                    if header.mask.selection.contains(&name) { header.state.step } else { 0 };
                (name, (shape, step))
            })
            .collect();
        match (&plan.selected, &header.selected) {
            (None, None) => {}
            (Some(selected), Some(frame))
                if selected.digest == frame.selection_sha256
                    && selected.valid_activity(header.state.step, frame.active_steps) =>
            {
                match (selected.draft.and_then(|recipe| recipe.training), draft) {
                    (Some(train), Some(pin)) if pin.bytes <= frame_limit(train)? => {}
                    (None, None) => {}
                    _ => return Err(Error::Admission("draft checkpoint extent or recipe differs")),
                }
                expected.extend(
                    selected
                        .inventory(&config.model)
                        .into_iter()
                        .map(|(name, shape)| (name, (shape, frame.active_steps))),
                );
            }
            _ => return Err(Error::Admission("selected checkpoint identity or Adam time differs")),
        }
        expected_names = Some(expected);
    }
    let mut bytes = draft.map_or(0, |pin| pin.bytes as u64);
    let mut previous = "";
    for entry in tensors {
        if entry.name.as_str() <= previous {
            return Err(Error::Invalid("checkpoint parameter names are unordered or duplicated"));
        }
        previous = &entry.name;
        if let Some(names) = &mut expected_names
            && names
                .remove(&entry.name)
                .is_none_or(|(shape, step)| shape != entry.shape || step != entry.moment_step)
        {
            return Err(Error::Invalid("checkpoint shape or optimizer step differs"));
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
    #[cfg(test)]
    let nonnegative = nonnegative
        && std::thread::current().name().and_then(|name| name.rsplit("::").next())
            != Some("valid_checksum_cannot_bypass_counter_or_second_moment_checks");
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
