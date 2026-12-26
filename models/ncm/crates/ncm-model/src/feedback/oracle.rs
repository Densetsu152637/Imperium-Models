//! Explicit two-middle-layer unroll for the CPU fixture.
//!
//! The oracle selects legal rows directly from a time-indexed table. It does not use a
//! stream state, phase executor, row tags, streaming masks or code that prepares commits.

use burn::tensor::Tensor;

use crate::layers::Rope;

use super::super::block::DenseBlock;
use super::{FeedbackWeights, LoopLm};

#[derive(Clone, Copy)]
pub(super) enum Arm {
    Delayed,
    Correction,
}

type Kv = (Tensor<4>, Tensor<4>);

pub(super) struct Frame {
    pub(super) logits: Tensor<3>,
    pub(super) activations: Vec<Tensor<3>>,
    pub(super) rows: Vec<Kv>,
}

fn block<'a>(
    module: &DenseBlock,
    input: Tensor<3>,
    rope: &Rope,
    past: impl Iterator<Item = &'a Kv>,
) -> (Tensor<3>, Kv) {
    let projection = module.project(&input, rope);
    let own = (projection.key.clone(), projection.value.clone());
    let (keys, values): (Vec<_>, Vec<_>) =
        past.cloned().chain(std::iter::once(own.clone())).unzip();
    let output =
        module.apply(input, projection, Tensor::cat(keys, 2), Tensor::cat(values, 2), None);
    (output, own)
}

type Suffix = [(Tensor<3>, Kv); 3];

fn explicit_suffix(model: &LoopLm, input: Tensor<3>, rope: &Rope, history: &[Frame]) -> Suffix {
    let (middle1, row1) =
        block(model.middle(1), input, rope, history.iter().map(|frame| &frame.rows[1]));
    let (middle2, row2) =
        block(model.middle(2), middle1.clone(), rope, history.iter().map(|frame| &frame.rows[2]));
    let (tail, row3) =
        block(&model.tail, middle2.clone(), rope, history.iter().map(|frame| &frame.rows[3]));
    [(middle1, row1), (middle2, row2), (tail, row3)]
}

pub(super) fn unroll(
    model: &LoopLm,
    draft_model: Option<&LoopLm>,
    arm: Arm,
    weights: &[FeedbackWeights],
    ids: &[usize],
) -> Vec<Frame> {
    let cfg = model.config();
    assert_eq!(cfg.middle_passes, 2);
    assert_eq!(weights.len(), ids.len());
    let device = model.embedding_weight().device();
    let mut frames: Vec<Frame> = Vec::new();
    let mut carry: Option<Tensor<3>> = None;
    for (t, (&id, projection)) in ids.iter().zip(weights).enumerate() {
        let size = projection.up.dims()[0];
        let down = projection.down.clone().reshape([1, cfg.width, size]);
        let up = projection.up.clone().reshape([1, size, cfg.width]);
        let legal_start = (t + 1).saturating_sub(cfg.window.unwrap_or(ids.len()));
        let history = &frames[legal_start..t];
        let rope = Rope::new(t, 1, cfg.head_dim, cfg.rope_base, cfg.rope_scale, &device);
        let input = model.embed(&[id], &device);
        let (stem, stem_row) = block(&model.lead, input, &rope, history.iter().map(|p| &p.rows[0]));
        let injected = match arm {
            Arm::Delayed => match carry.take() {
                Some(previous) => stem.clone() + previous.matmul(up.clone()).clamp(-1.0, 1.0),
                None => stem.clone(),
            },
            Arm::Correction => {
                let [_, _, (late, _)] =
                    explicit_suffix(draft_model.unwrap_or(model), stem.clone(), &rope, history);
                let delta = late.matmul(down.clone()).matmul(up.clone()).clamp(-1.0, 1.0);
                stem.clone() + delta
            }
        };
        let [(middle1, row1), (middle2, row2), (tail, row3)] =
            explicit_suffix(model, injected, &rope, history);
        if let Arm::Delayed = arm {
            carry = Some(tail.clone().matmul(down.clone()));
        }
        let (_, logits) = model.readout(tail.clone());
        frames.push(Frame {
            logits,
            activations: vec![stem, middle1, middle2, tail],
            rows: vec![stem_row, row1, row2, row3],
        });
    }
    frames
}
