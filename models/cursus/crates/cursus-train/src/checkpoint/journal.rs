use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    accounting::{Cost, JOURNAL_LIMIT, Work},
    admission::Plan,
    manifest::{ArmId, is_digest},
    state::{AttemptRecord, Operation, StopReason},
};

use super::{VerifiedFrame, atomic, verify_frame};

const CHECKSUM_BYTES: usize = 32;
const ROW_ALLOWANCE: usize = 2_048;
const SAMPLE_ALLOWANCE: usize = 128;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Intent {
    sequence: u64,
    operation: Operation,
    reserved_write_bytes: u64,
    unresolved: Option<Unresolved>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Unresolved {
    reason: StopReason,
    observed_cost_floor: Cost,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Prepared {
    attempt: AttemptRecord,
    frame: String,
}

/// Bounded, checksummed operation history under the checkpoint's exclusive lock.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Journal {
    version: u32,
    run: String,
    arm: ArmId,
    shape: [usize; 2],
    frame: Option<String>,
    history: Vec<AttemptRecord>,
    intent: Option<Intent>,
    prepared: Option<Prepared>,
}

/// Frames supplied by a live model must still have the expected exact identity.
pub(crate) enum ExpectedFrame<'a> {
    Any,
    Exact(Option<&'a str>),
}

pub(crate) struct LockedJournal {
    lock: File,
    pub journal: Journal,
    pub frame: Option<VerifiedFrame>,
    pub opened: Instant,
}

impl LockedJournal {
    pub fn open(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        expected: ExpectedFrame<'_>,
    ) -> Result<Self> {
        let opened = Instant::now();
        let lock = atomic::lock(path)?;
        let frame = verify_frame(path, plan, arm, shape)?;
        let actual = frame.as_ref().map(|frame| frame.digest.as_str());
        if let ExpectedFrame::Exact(expected) = expected
            && actual != expected
        {
            return Err(Error::Admission("checkpoint identity changed before publication"));
        }
        let journal =
            Journal::recover(path, plan, arm, shape, frame.as_ref(), lock.metadata()?.len() != 0)?;
        Ok(Self { lock, journal, frame, opened })
    }

    pub fn begin(
        &mut self,
        path: &Path,
        operation: Operation,
        reserved_write_bytes: u64,
        max_samples: usize,
    ) -> Result<AttemptRecord> {
        self.journal.reserve_row(max_samples)?;
        let next_step = self.frame.as_ref().map_or(1, |frame| frame.state.step + 1);
        let sequence = self.journal.history.len() as u64 + 1;
        self.journal.intent =
            Some(Intent { sequence, operation, reserved_write_bytes, unresolved: None });
        if self.lock.metadata()?.len() == 0 {
            self.lock.seek(SeekFrom::Start(0))?;
            self.lock.write_all(b"cursus operation history\n")?;
            self.lock.sync_all()?;
        }
        self.journal.save(path)?;
        let mut attempt = AttemptRecord::new(sequence, next_step, operation);
        attempt.cost.reserved_write_bytes = reserved_write_bytes;
        Ok(attempt)
    }
}

impl Journal {
    fn recover(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        actual: Option<&VerifiedFrame>,
        initialized: bool,
    ) -> Result<Self> {
        let mut journal = Self::load(path, plan, arm, shape, initialized)?;
        let actual_digest = actual.map(|frame| frame.digest.as_str());
        if let Some(prepared) = journal.prepared.take() {
            let mut attempt = prepared.attempt;
            if actual_digest == Some(prepared.frame.as_str()) {
                journal.frame = Some(prepared.frame);
            } else if actual_digest == journal.frame.as_deref() {
                attempt.roll_back(StopReason::Checkpoint);
            } else {
                return Err(Error::Journal(
                    "torn publication does not match either recorded frame",
                ));
            }
            journal.intent = None;
            journal.history.push(attempt);
        }
        if journal.intent.is_some() {
            return Err(Error::Journal(
                "an interrupted operation requires an external terminal cost receipt",
            ));
        }
        if journal.frame.as_deref() != actual_digest {
            return Err(Error::Journal("checkpoint is substituted or its journal is missing"));
        }
        journal.check_history(actual)?;
        Ok(journal)
    }

    fn check_history(&self, actual: Option<&VerifiedFrame>) -> Result<()> {
        let mut step = 0;
        let mut work = Work::default();
        let mut cost = Cost::default();
        let mut committed_cost = Cost::default();
        for (index, attempt) in self.history.iter().enumerate() {
            if attempt.sequence != index as u64 + 1
                || attempt.next_step != step + 1
                || attempt.cost.work_macs < attempt.work.macs()
                || attempt.work.optimizer_steps != u128::from(attempt.commits_step())
                || (!attempt.commits_step()
                    && (attempt.work.changed_values != 0 || attempt.work.optimizer_states != 0))
            {
                return Err(Error::Journal("attempt sequence, counters or outcome differ"));
            }
            cost = cost.total(attempt.cost);
            if attempt.commits_step() {
                step += 1;
                work.add(attempt.work);
                committed_cost = cost;
            }
        }
        if let Some(frame) = actual {
            if frame.state.step != step
                || frame.state.cost != committed_cost
                || frame.state.work != work
            {
                return Err(Error::Journal(
                    "history does not reconcile with the committed optimizer boundary",
                ));
            }
        } else if step != 0 {
            return Err(Error::Journal("attempt history lacks the committed optimizer boundary"));
        }
        Ok(())
    }

    fn load(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        initialized: bool,
    ) -> Result<Self> {
        let file = match File::open(atomic::sidecar(path, ".attempts.json")) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && !initialized => {
                return Ok(Self {
                    version: 2,
                    run: plan.digest().into(),
                    arm,
                    shape,
                    frame: None,
                    history: Vec::new(),
                    intent: None,
                    prepared: None,
                });
            }
            Err(_) => return Err(Error::Journal("required attempt history could not be opened")),
        };
        let mut bytes = Vec::new();
        file.take(JOURNAL_LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::Journal("attempt history could not be read"))?;
        if !initialized || bytes.len() as u64 > JOURNAL_LIMIT || bytes.len() <= CHECKSUM_BYTES {
            return Err(Error::Journal("attempt history storage marker or extent differs"));
        }
        let (body, checksum) = bytes.split_at(bytes.len() - CHECKSUM_BYTES);
        if &Sha256::digest(body)[..] != checksum {
            return Err(Error::Journal("attempt history checksum differs"));
        }
        let journal: Self =
            serde_json::from_slice(body).map_err(|_| Error::Journal("damaged attempt history"))?;
        if journal.version != 2
            || journal.run != plan.digest()
            || journal.arm != arm
            || journal.shape != shape
            || journal.frame.as_ref().is_some_and(|sha| !is_digest(sha))
            || journal.prepared.as_ref().is_some_and(|prepared| {
                !is_digest(&prepared.frame)
                    || !prepared.attempt.commits_step()
                    || journal.intent.as_ref().is_none_or(|intent| {
                        intent.unresolved.is_some()
                            || intent.sequence != prepared.attempt.sequence
                            || intent.operation != Operation::Step
                            || intent.reserved_write_bytes
                                != prepared.attempt.cost.reserved_write_bytes
                    })
            })
        {
            return Err(Error::Journal("attempt history identity or preparation differs"));
        }
        Ok(journal)
    }

    pub fn history(&self) -> &[AttemptRecord] {
        &self.history
    }

    pub fn cost(&self) -> Cost {
        self.history.iter().fold(Cost::default(), |sum, attempt| sum.total(attempt.cost))
    }

    pub fn finish(&mut self, path: &Path, attempt: AttemptRecord) -> Result<()> {
        self.prepared = None;
        self.intent = None;
        self.history.push(attempt);
        self.save(path)
    }

    pub fn mark_unresolved(&mut self, path: &Path, attempt: &AttemptRecord) -> Result<()> {
        let intent = self.intent.as_mut().ok_or(Error::Journal("no open operation"))?;
        intent.unresolved = Some(Unresolved {
            reason: attempt.reason.unwrap_or(StopReason::Resource),
            observed_cost_floor: attempt.cost,
        });
        self.save(path)
    }

    pub fn prepare(&mut self, path: &Path, attempt: AttemptRecord, frame: &str) -> Result<()> {
        self.prepared = Some(Prepared { attempt, frame: frame.into() });
        self.save(path)
    }

    fn reserve_row(&self, max_samples: usize) -> Result<()> {
        let extension = max_samples
            .checked_mul(SAMPLE_ALLOWANCE)
            .and_then(|bytes| bytes.checked_add(ROW_ALLOWANCE))
            .ok_or(Error::Journal("unbounded attempt sample inventory"))?;
        let body = encode(self)?;
        if body.len().saturating_add(extension).saturating_add(CHECKSUM_BYTES)
            > JOURNAL_LIMIT as usize
        {
            return Err(Error::Journal("attempt inventory cannot fit in the bounded journal"));
        }
        Ok(())
    }

    fn save(&self, path: &Path) -> Result<()> {
        let bytes = encode(self)?;
        let write = || -> std::io::Result<atomic::Durability> {
            let target = atomic::sidecar(path, ".attempts.json");
            let mut temp = atomic::temp(&target)?;
            temp.write_all(&bytes)?;
            temp.write_all(&Sha256::digest(&bytes))?;
            temp.as_file().sync_all()?;
            atomic::publish(temp, &target)
        };
        match write() {
            Ok(atomic::Durability::Synced) => Ok(()),
            _ => Err(Error::Journal("attempt history could not be durably published")),
        }
    }
}

fn encode(journal: &Journal) -> Result<Vec<u8>> {
    let mut writer = super::BoundedBytes::new(JOURNAL_LIMIT as usize - CHECKSUM_BYTES);
    serde_json::to_writer(&mut writer, journal)
        .map_err(|_| Error::Journal("attempt history exceeds its encoding bound"))?;
    Ok(writer.into_vec())
}

#[cfg(test)]
mod tests {
    use super::{JOURNAL_LIMIT, SAMPLE_ALLOWANCE};
    use crate::checkpoint::{ExpectedFrame, LockedJournal};
    use crate::manifest::ArmId;
    use crate::state::{Operation, SampleUse, StopReason};
    use crate::tests::fixtures::fixture;

    #[test]
    fn journal_bounds_the_next_sample_inventory_before_creating_an_intent() {
        let plan = fixture().plan().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let journal_path = dir.path().join("state.attempts.json");
        let mut locked = LockedJournal::open(
            &path,
            &plan,
            ArmId::FixedSharedMiddle,
            [2, 8],
            ExpectedFrame::Exact(None),
        )
        .unwrap();
        let limit = JOURNAL_LIMIT as usize / SAMPLE_ALLOWANCE;
        assert!(locked.begin(&path, Operation::Step, 100, limit).is_err());
        assert!(!journal_path.exists());
        // Keep a verified near-limit journal containing a resolved failed record, then
        // test that the next bounded inventory is refused without replacing that record.
        let mut row = locked.begin(&path, Operation::Step, 100, 0).unwrap();
        row.roll_back(StopReason::Cancelled);
        row.samples =
            vec![SampleUse { index: usize::MAX, draw: u64::MAX, tokens: usize::MAX }; 9_000];
        locked.journal.finish(&path, row).unwrap();
        let previous = std::fs::read(&journal_path).unwrap();
        assert!(locked.begin(&path, Operation::Step, 100, 3_000).is_err());
        assert_eq!(std::fs::read(&journal_path).unwrap(), previous);
    }
}
