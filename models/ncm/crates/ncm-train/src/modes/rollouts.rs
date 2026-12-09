//! The `rollouts` train mode (arm 8f): feeds the self-draft kind its greedy rollouts.
//!
//! `[mode] name = "rollouts"`, `[mode.params] file = "runs/rollouts/rollouts.bin"`.
//!
//! [`TrainMode::transform_inputs`] reads each row's record by run sequence number, checks its
//! fingerprint against the window (a rollout file built for another data seed fails loudly), and
//! sets [`Batch::rollout`]. A sequence the file does not cover, or a mismatch, stops the run with
//! a message (the hooks cannot return errors): build the file for at least the run's sequences.

use burn::tensor::{Int, Tensor, TensorData};
use serde_json::{Value, json};

use crate::distill::cache::fingerprint;
use crate::error::{Error, Result};
use crate::kinds::selfdraft::SelfDraftKind;
use crate::mode::{Batch, DraftRollout, ModeCx, TrainMode};
use crate::rollout::RolloutReader;

pub struct RolloutsMode {
    reader: RolloutReader,
}

pub fn ctor(params: &toml::Table) -> Result<Box<dyn TrainMode<SelfDraftKind>>> {
    let file = params.get("file").and_then(|v| v.as_str()).ok_or_else(|| {
        Error::Config("rollouts mode: `file` (the rollout file) is required".into())
    })?;
    Ok(Box::new(RolloutsMode { reader: RolloutReader::open(std::path::Path::new(file))? }))
}

impl TrainMode<SelfDraftKind> for RolloutsMode {
    fn name(&self) -> &str {
        "rollouts"
    }

    fn transform_inputs(&mut self, cx: &mut ModeCx<'_>, mut batch: Batch) -> Batch {
        let [b, n] = batch.input.dims();
        let header = self.reader.header().clone();
        assert!(
            header.seq == n,
            "rollouts: the file holds sequences of {} tokens, the run's are {n}",
            header.seq
        );
        let input: Vec<i32> =
            batch.input.clone().into_data().convert::<i32>().try_into_vec().expect("int tokens");
        let (mut tokens, mut known) = (Vec::with_capacity(b * n), Vec::new());
        for row in 0..b {
            let sequence = batch.first_sequence + row as u64;
            let record = self.reader.read(sequence).unwrap_or_else(|e| {
                panic!("rollouts: {e}; build the file for this run's sequences")
            });
            if record.fingerprint != fingerprint(&input[row * n..(row + 1) * n]) {
                panic!(
                    "rollouts: sequence {sequence} is not the window the file was built from \
                     (another data seed or data directory?)"
                );
            }
            tokens.extend(record.tokens.iter().map(|&t| i32::from(t)));
            known.extend(record.known.iter().map(|&k| k as usize));
        }
        batch.rollout = Some(DraftRollout {
            tokens: Tensor::<2, Int>::from_data(TensorData::new(tokens, [b, n]), cx.device),
            known,
        });
        batch
    }

    fn step_fields(&self) -> Option<Value> {
        Some(json!({ "rollout_sequences": self.reader.header().sequences }))
    }
}
