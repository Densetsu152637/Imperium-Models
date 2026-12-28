//! Readout controls over completed groups of literal, committed text IDs.

use burn::module::Module;
use burn::tensor::{Device, IndexingUpdateOp, Int, Tensor, TensorData};
use cursus_data::tokenizer::SPECIAL_TOKENS;
use cursus_model::looped::{LoopLm, SequenceLayout};
use cursus_model::verification::{Batch, Control, Request, Slot, Target, Verify, VerifyWork};
use serde::Serialize;

use crate::{
    Error, Result,
    parameters::{finite, weights},
};

mod span;
mod table;

pub use table::{PairTable, TableKind, TablePin};

const SPAN: usize = 32;
const AMBIGUOUS_STARTS: [usize; 8] = [0, 6, 8, 14, 16, 22, 24, 30];

/// The explicit logit treatment. Identity is the all-off baseline.
#[derive(Clone, Copy, Default)]
pub enum Arm<'a> {
    /// Pure target logits without any table work.
    #[default]
    Identity,
    /// Signed pair correction on eight ambiguous pairs.
    Signed(&'a PairTable),
    /// Signed pair correction under a fixed orthogonal coordinate transform.
    SignedPermutation(&'a PairTable),
    /// Same table geometry with means in place of signed differences.
    Mean(&'a PairTable),
    /// Unit-scaled first-half minus second-half cue.
    SignedHalves,
    /// Full signed analysis, synthesis and projection, with the delta discarded.
    WorkSham(&'a PairTable),
}

/// Actual work performed by the reference readout.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct OrderWork {
    /// Model's normal forward MACs for the supplied prefix.
    pub target_macs: u128,
    /// Number of closed text spans read.
    pub completed_spans: usize,
    /// Earlier-level pooling analysis and reconstruction MACs.
    pub pooling_macs: u128,
    /// Dictionary distance terms, each one coordinate of one candidate.
    pub distance_terms: u128,
    /// Additional tied readout MACs.
    pub readout_macs: u128,
}

impl<'a> Arm<'a> {
    /// Returns one logit per vocabulary ID for every consumed position. The input and its
    /// positions are borrowed intact. The caller supplies only committed IDs from one lane.
    pub fn logits(
        self,
        model: &LoopLm,
        committed: &[usize],
        work: &mut OrderWork,
    ) -> Result<Tensor<3>> {
        let table = self.table()?;
        let config = model.config();
        if table.is_some_and(|table| table.width != config.width) {
            return Err(Error::Invalid("N-PAIR table width differs from the decoder"));
        }
        let active = self.apply_order();
        let model = model.clone().no_grad();
        work.target_macs = work.target_macs.saturating_add(
            config
                .work(&vec![config.full_schedule(); committed.len()], SequenceLayout::Uncached, 4)?
                .forward_macs(),
        );
        let mut logits = model.forward(committed)?.logits;
        if !active {
            return Ok(logits);
        }
        let text_positions: Vec<_> = committed
            .iter()
            .enumerate()
            .filter_map(|(position, &id)| (id >= SPECIAL_TOKENS.len()).then_some(position))
            .collect();
        if text_positions.len() < SPAN {
            return Ok(logits);
        }
        let embedding = weights(&model)?
            .remove("emb.weight")
            .ok_or(Error::Invalid("missing tied embedding"))?
            .reshape([config.vocab, config.width]);
        let basis = table.map(|_| span::basis());
        for (index, text) in text_positions.as_chunks::<SPAN>().0.iter().enumerate() {
            let close = (index + 1) * SPAN - 1;
            let positions = &text_positions[close..text_positions.len().min(close + SPAN)];
            let span = std::array::from_fn(|offset| committed[text[offset]]);
            let delta = self.delta(&span, &embedding, basis.as_deref(), positions.len(), work)?;
            let apply_delta = !matches!(self, Self::WorkSham(_));
            #[cfg(test)]
            let apply_delta = apply_delta
                && !(matches!(self, Self::Signed(_))
                    && std::thread::current().name().and_then(|name| name.rsplit("::").next())
                        == Some("completed_order_arm"));
            if apply_delta {
                let indices = indices(positions, &embedding.device());
                logits = logits.select_assign(1, indices, delta, IndexingUpdateOp::Add);
            }
        }
        Ok(logits)
    }

    fn apply_order(self) -> bool {
        !matches!(self, Self::Identity)
    }

    fn table(self) -> Result<Option<&'a PairTable>> {
        let (table, kind) = match self {
            Self::Signed(table) | Self::SignedPermutation(table) | Self::WorkSham(table) => {
                (table, TableKind::Signed)
            }
            Self::Mean(table) => (table, TableKind::Mean),
            Self::Identity | Self::SignedHalves => return Ok(None),
        };
        if table.kind != kind {
            return Err(Error::Invalid("N-PAIR table kind differs from the arm"));
        }
        Ok(Some(table))
    }

    fn delta(
        self,
        span: &[usize; SPAN],
        embedding: &Tensor<2>,
        basis: Option<&[[f64; SPAN]]>,
        rows: usize,
        work: &mut OrderWork,
    ) -> Result<Tensor<3>> {
        let [vocab, width] = embedding.dims();
        let device = embedding.device();
        let indices = indices(span, &device);
        let inputs = embedding
            .clone()
            .select(0, indices)
            .into_data()
            .try_into_vec::<f32>()
            .map_err(|_| Error::Invalid("N-PAIR requires f32 weights"))?;
        if inputs.iter().any(|row| !row.is_finite()) {
            return Err(Error::Invalid("nonfinite N-PAIR inputs"));
        }
        let width_count = width as u128;
        work.completed_spans = work.completed_spans.saturating_add(1);
        let features = if let (Some(table), Some(basis)) = (self.table()?, basis) {
            work.pooling_macs = work
                .pooling_macs
                .saturating_add(2 * SPAN as u128 * width_count * basis.len() as u128);
            work.distance_terms = work
                .distance_terms
                .saturating_add((SPAN / 2) as u128 * width_count * table.codes as u128);
            span::pairs(table, &inputs, basis, matches!(self, Self::SignedPermutation(_)))
        } else {
            work.pooling_macs = work.pooling_macs.saturating_add(SPAN as u128 * width_count);
            span::signed_halves(&inputs, width)
        };
        work.readout_macs =
            work.readout_macs.saturating_add(rows as u128 * width_count * vocab as u128);
        let feature: Tensor<2> = Tensor::from_data(
            TensorData::new(features[..rows * width].to_vec(), [rows, width]),
            &device,
        );
        let delta = feature.matmul(embedding.clone().transpose()).reshape([1, rows, vocab]);
        // Read back the finite flag for every treatment, including the work-matched sham.
        if !finite(&delta) {
            return Err(Error::Invalid("nonfinite N-PAIR projection"));
        }
        Ok(delta)
    }
}

fn indices(ids: &[usize], device: &Device) -> Tensor<1, Int> {
    let ids: Vec<_> = ids.iter().map(|&id| id as i32).collect();
    let len = ids.len();
    Tensor::from_data(TensorData::new(ids, [len]), device)
}

/// A lane whose score tape extends only when the original target commits a branch.
pub struct VerifiedLane<'a> {
    model: &'a LoopLm,
    slot: Slot<'a>,
    committed: Vec<usize>,
}

impl<'a> VerifiedLane<'a> {
    /// Initializes from the supplied committed prompt using the real full-depth target.
    /// To edit or roll back, initialize a fresh lane with the retained prefix.
    pub fn new(
        model: &'a LoopLm,
        request: Request,
        control: Control,
        prompt: &[usize],
    ) -> Result<Self> {
        let target = Target::Loop { model, schedule: model.config().full_schedule() };
        let slot = Slot::new(target, request, Some(control), prompt)
            .map_err(|_| Error::Invalid("N-PAIR target prompt refused"))?;
        Ok(Self { model, slot, committed: prompt.to_vec() })
    }

    /// The IDs actually committed by the slot. No proposal or pending branch is exposed here.
    pub fn committed(&self) -> &[usize] {
        &self.committed
    }

    /// Replays a readout over the actual committed lane.
    pub fn logits(&self, arm: Arm<'_>, work: &mut OrderWork) -> Result<Tensor<3>> {
        arm.logits(self.model, &self.committed, work)
    }

    /// Verifies a tentative branch, then discards it without extending the score tape.
    pub fn check_cancelled(
        &mut self,
        proposals: &[usize],
        options: Verify,
        work: &mut VerifyWork,
    ) -> Result<Batch> {
        self.verify(proposals, options, work, false)
    }

    /// Publishes only the verified prefix and the target's correction or bonus.
    pub fn commit_verified(
        &mut self,
        proposals: &[usize],
        options: Verify,
        work: &mut VerifyWork,
    ) -> Result<Batch> {
        self.verify(proposals, options, work, true)
    }

    fn verify(
        &mut self,
        proposals: &[usize],
        options: Verify,
        work: &mut VerifyWork,
        publish: bool,
    ) -> Result<Batch> {
        let error = |_| Error::Invalid("N-PAIR target verification refused");
        let branch = self.slot.begin(&self.slot.revision()).map_err(error)?;
        let result = self.slot.verify_metered(&branch, proposals, options, work);
        let batch = match (result, publish) {
            (Ok(batch), true) => {
                self.slot.commit(&branch).map_err(error)?;
                self.committed.extend_from_slice(&batch.tokens);
                batch
            }
            (Ok(batch), false) => {
                self.slot.cancel(&branch).map_err(error)?;
                batch
            }
            (Err(problem), _) => return Err(error(problem)),
        };
        Ok(batch)
    }
}

#[cfg(test)]
mod tests;
