use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    admission::Plan,
    ledger::Cost,
    manifest::{ArmId, is_digest},
    state::{AttemptRecord, StopReason},
};

use super::{atomic, current_digest};

pub(crate) const JOURNAL_LIMIT: u64 = 1 << 20;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Intent {
    attempt: AttemptRecord,
    candidate: String,
}

/// One bounded journal under the same external path lock as its checkpoint.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Journal {
    version: u32,
    run: String,
    arm: ArmId,
    shape: [usize; 2],
    frame: Option<String>,
    history: Vec<AttemptRecord>,
    inflight: Option<u64>,
    prepared: Option<Intent>,
}

pub(crate) struct LockedJournal {
    _lock: File,
    pub journal: Journal,
}

impl LockedJournal {
    pub fn open(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        expected: Option<&str>,
    ) -> Result<Self> {
        let lock = atomic::lock(path)?;
        let actual = current_digest(path)?;
        if actual.as_deref() != expected {
            return Err(Error::Admission("checkpoint identity changed before publication"));
        }
        let journal = Journal::recover(path, plan, arm, shape, actual.as_deref())?;
        Ok(Self { _lock: lock, journal })
    }
}

impl Journal {
    pub fn recover(
        path: &Path,
        plan: &Plan,
        arm: ArmId,
        shape: [usize; 2],
        actual: Option<&str>,
    ) -> Result<Self> {
        let mut journal = Self::load(path, plan, arm, shape)?;
        if let Some(intent) = journal.prepared.take() {
            let mut attempt = intent.attempt;
            if actual == Some(intent.candidate.as_str()) {
                journal.frame = Some(intent.candidate);
            } else if actual == journal.frame.as_deref() {
                attempt.roll_back(StopReason::Checkpoint);
            } else {
                return Err(Error::Journal(
                    "torn publication does not match either recorded frame",
                ));
            }
            journal.inflight = None;
            journal.history.push(attempt);
        }
        if journal.inflight.is_some() {
            return Err(Error::Journal(
                "an interrupted attempt requires an external charge receipt",
            ));
        }
        if journal.frame.as_deref() != actual {
            return Err(Error::Journal("checkpoint is substituted or its journal is missing"));
        }
        journal.check_history()?;
        Ok(journal)
    }

    fn check_history(&self) -> Result<()> {
        let mut step = 1;
        for (index, attempt) in self.history.iter().enumerate() {
            if attempt.sequence != index as u64 + 1
                || attempt.next_step != step
                || (attempt.reason.is_none() && attempt.work.optimizer_steps != 1)
                || (attempt.reason.is_some()
                    && (attempt.work.optimizer_steps != 0 || attempt.work.changed_values != 0))
            {
                return Err(Error::Journal("attempt sequence or outcome differs"));
            }
            if attempt.reason.is_none() {
                step += 1;
            }
        }
        if (step == 1) != self.frame.is_none() {
            return Err(Error::Journal("attempt history lacks the committed optimizer boundary"));
        }
        Ok(())
    }

    fn load(path: &Path, plan: &Plan, arm: ArmId, shape: [usize; 2]) -> Result<Self> {
        let file = match File::open(atomic::sidecar(path, ".attempts.json")) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self {
                    version: 1,
                    run: plan.digest().into(),
                    arm,
                    shape,
                    frame: None,
                    history: Vec::new(),
                    inflight: None,
                    prepared: None,
                });
            }
            Err(_) => return Err(Error::Journal("attempt history could not be opened")),
        };
        let mut bytes = Vec::new();
        file.take(JOURNAL_LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::Journal("attempt history could not be read"))?;
        if bytes.len() as u64 > JOURNAL_LIMIT {
            return Err(Error::Journal("attempt history exceeds its bound"));
        }
        let journal: Self = serde_json::from_slice(&bytes)
            .map_err(|_| Error::Journal("damaged attempt history"))?;
        if journal.version != 1
            || journal.run != plan.digest()
            || journal.arm != arm
            || journal.shape != shape
            || journal.frame.as_ref().is_some_and(|sha| !is_digest(sha))
            || journal.prepared.as_ref().is_some_and(|intent| {
                !is_digest(&intent.candidate)
                    || Some(intent.attempt.sequence) != journal.inflight
                    || intent.attempt.reason.is_some()
            })
        {
            return Err(Error::Journal("attempt history identity or preparation differs"));
        }
        Ok(journal)
    }

    pub fn history(&self) -> &[AttemptRecord] {
        &self.history
    }

    pub fn failed_cost(&self) -> Cost {
        self.history
            .iter()
            .rev()
            .take_while(|attempt| attempt.reason.is_some())
            .fold(Cost::default(), |total, attempt| {
                total.total(attempt.cost).total(attempt.evaluation_cost)
            })
    }

    pub fn begin(&mut self, path: &Path, step: u64) -> Result<AttemptRecord> {
        let sequence = self.history.len() as u64 + 1;
        self.inflight = Some(sequence);
        self.save(path)?;
        Ok(AttemptRecord::new(sequence, step))
    }

    pub fn record_failure(&mut self, path: &Path, attempt: AttemptRecord) -> Result<()> {
        self.prepared = None;
        self.inflight = None;
        self.history.push(attempt);
        self.save(path)
    }

    pub fn prepare(&mut self, path: &Path, attempt: AttemptRecord, candidate: &str) -> Result<()> {
        self.prepared = Some(Intent { attempt, candidate: candidate.into() });
        self.save(path)
    }

    fn save(&self, path: &Path) -> Result<()> {
        let bytes = serde_json::to_vec(self)
            .map_err(|_| Error::Journal("attempt history could not be encoded"))?;
        if bytes.len() as u64 > JOURNAL_LIMIT {
            return Err(Error::Journal("attempt history is full"));
        }
        let write = || -> std::io::Result<atomic::Durability> {
            let target = atomic::sidecar(path, ".attempts.json");
            let mut temp = atomic::temp(&target)?;
            temp.write_all(&bytes)?;
            temp.as_file().sync_all()?;
            atomic::publish(temp, &target)
        };
        match write() {
            Ok(atomic::Durability::Synced) => Ok(()),
            _ => Err(Error::Journal("attempt history could not be durably published")),
        }
    }
}
