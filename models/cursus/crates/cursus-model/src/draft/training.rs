use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::verification::MAX_DRAFT;

use super::{DraftHead, Error};

/// Independent switch for the auxiliary objective.
#[derive(Default)]
pub enum Auxiliary<'a> {
    /// Return the given base loss directly, even when the head is absent.
    #[default]
    Disabled,
    /// Add a weighted mean over eligible draft future IDs.
    Enabled {
        /// Trainable head sharing the target vocabulary and hidden width.
        head: &'a DraftHead,
        /// Number of teacher-forced future positions, at most the verifier limit.
        horizon: usize,
        /// Positive weight multiplying the auxiliary mean loss.
        weight: f32,
    },
}

/// One aligned, causal sequence of decoder output rows and their input metadata.
///
/// Row `i` was computed after consuming `ids[i]`. When several documents are packed,
/// compute each document's hidden rows with the target's document isolation in force.
pub struct TrainingBatch<'a> {
    /// The decoder's normalized hidden rows, shaped `[1, positions, target_width]`.
    pub hidden: &'a Tensor<3>,
    /// Input IDs in absolute position order.
    pub ids: &'a [usize],
    /// Positions whose hidden rows may seed a rollout, including valid prompt context.
    pub context_allowed: &'a [bool],
    /// Positions whose IDs can be auxiliary labels and later teacher-forced inputs.
    pub eligible: &'a [bool],
    /// True at the first position of each document, including position zero.
    pub document_starts: &'a [bool],
}

/// The base loss, optionally extended by the auxiliary objective.
pub struct TrainingLoss {
    /// Scalar to differentiate with the existing optimizer.
    pub total: Tensor<1>,
    /// Mean draft loss before weighting, absent when disabled or no label is eligible.
    pub auxiliary: Option<Tensor<1>>,
    /// Number of eligible origin and horizon pairs included in the mean.
    pub labels: usize,
}

/// Integrates a causal, differentiable auxiliary loss without changing the base target loss.
///
/// A rollout stops before the first masked label or new document. Each eligible label is
/// given to the recurrent head only after that label's score has been computed.
pub fn training_loss(
    base: Tensor<1>,
    auxiliary: Auxiliary<'_>,
    batch: TrainingBatch<'_>,
) -> Result<TrainingLoss, Error> {
    let Auxiliary::Enabled { head, horizon, weight } = auxiliary else {
        return Ok(TrainingLoss { total: base, auxiliary: None, labels: 0 });
    };
    if !(1..=MAX_DRAFT).contains(&horizon) {
        return Err(Error::Config);
    }
    if !weight.is_finite() || weight <= 0.0 {
        return Err(Error::LossWeight);
    }
    batch.validate(head)?;
    if base.dims() != [1]
        || base.device() != batch.hidden.device()
        || base.dtype() != batch.hidden.dtype()
    {
        return Err(Error::Shape);
    }
    let (sum, labels) = rollout(head, &batch, horizon)?;
    let auxiliary = sum.map(|loss| loss / labels as f32);
    let total = match &auxiliary {
        Some(loss) => base + loss.clone() * weight,
        None => base,
    };
    Ok(TrainingLoss { total, auxiliary, labels })
}

impl TrainingBatch<'_> {
    fn validate(&self, head: &DraftHead) -> Result<(), Error> {
        head.check_hidden(self.hidden)?;
        let len = self.hidden.dims()[1];
        if len > i32::MAX as usize
            || self.ids.len() != len
            || self.context_allowed.len() != len
            || self.eligible.len() != len
            || self.document_starts.len() != len
            || !self.document_starts[0]
        {
            return Err(Error::TrainingBatch);
        }
        if self
            .eligible
            .iter()
            .zip(self.context_allowed)
            .any(|(&label, &context)| label && !context)
        {
            return Err(Error::TrainingBatch);
        }
        Ok(())
    }
}

fn rollout(
    head: &DraftHead,
    batch: &TrainingBatch<'_>,
    horizon: usize,
) -> Result<(Option<Tensor<1>>, usize), Error> {
    let device = batch.hidden.device();
    let mut origins: Vec<_> = (0..batch.ids.len()).collect();
    let mut state: Option<Tensor<3>> = None;
    let mut sum: Option<Tensor<1>> = None;
    let mut labels = 0_usize;
    for offset in 1..=horizon {
        let (indices, surviving) = survivors(batch, &origins, offset);
        if surviving.is_empty() {
            break;
        }
        let count = surviving.len();
        let source: Tensor<1, Int> = Tensor::from_data(TensorData::new(indices, [count]), &device);
        let current = match state.take() {
            Some(previous) => previous.select(1, source),
            None => head.start(batch.hidden.clone().select(1, source)),
        };
        let teacher = labels_at(head, batch, &surviving, offset, &device)?;
        let scores = head.logits(current.clone());
        let label_column = teacher.clone().unsqueeze_dim::<3>(2);
        let nll = log_softmax(scores, 2).gather(2, label_column).neg().sum();
        sum = Some(match sum {
            Some(prior) => prior + nll,
            None => nll,
        });
        labels += count;
        origins = surviving;
        if offset < horizon {
            state = Some(head.advance(current, teacher));
        }
    }
    Ok((sum, labels))
}

fn survivors(
    batch: &TrainingBatch<'_>,
    origins: &[usize],
    offset: usize,
) -> (Vec<i32>, Vec<usize>) {
    origins
        .iter()
        .enumerate()
        .filter_map(|(index, &origin)| {
            let position = origin + offset;
            (batch.context_allowed[origin]
                && position < batch.ids.len()
                && batch.eligible[position]
                && !batch.document_starts[position])
                .then_some((index as i32, origin))
        })
        .unzip()
}

fn labels_at(
    head: &DraftHead,
    batch: &TrainingBatch<'_>,
    origins: &[usize],
    offset: usize,
    device: &Device,
) -> Result<Tensor<2, Int>, Error> {
    let vocab = head.config().vocab;
    let ids = origins
        .iter()
        .map(|&origin| {
            let id = batch.ids[origin + offset];
            if id < vocab { Ok(id as i32) } else { Err(Error::TrainingToken(id)) }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Tensor::from_data(TensorData::new(ids, [1, origins.len()]), device))
}
