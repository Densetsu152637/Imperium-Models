use std::collections::VecDeque;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};

use crate::draft::{DraftConfig, DraftHead};
use crate::looped::{CachedToken, LoopConfig, LoopLm, MiddleWeights};
use crate::verification::{
    Batch, Control, DecoderState, Prefix, Request, Sampling, Slot, Target, Verify,
};

pub(super) const A: usize = 0;
pub(super) const B: usize = 1;
pub(super) const C: usize = 2;
pub(super) const EOS: usize = 3;
pub(super) const NEGATIVE: usize = 4;
pub(super) const VOCAB: usize = 12;
pub(super) const WIDTH: usize = 2;
pub(super) const PROMPT: [usize; 1] = [A];
pub(super) const FULL: [f32; VOCAB] = [2., 3., 2., 1., -2., 0., 0., 0., 0., 0., 0., 0.];
pub(super) const PARTIAL: [f32; VOCAB] = [2., 1., 2., 1., -2., 0., 0., 0., 0., 0., 0., 0.];
pub(super) const ZERO: [f32; VOCAB] = [2., 1., 4., 1., -2., 0., 0., 0., 0., 0., 0., 0.];

pub(super) fn config(weights: MiddleWeights) -> LoopConfig {
    LoopConfig {
        vocab: VOCAB,
        width: WIDTH,
        heads: 1,
        kv_heads: 1,
        head_dim: WIDTH,
        ff: 4,
        middle_passes: 2,
        middle_weights: weights,
        window: Some(3),
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-5,
    }
}

pub(super) fn model(device: &Device, weights: MiddleWeights) -> LoopLm {
    LoopLm::new(config(weights), device).unwrap().map(&mut Fixed {
        device,
        path: Vec::new(),
        rank: None,
    })
}

pub(super) fn head(device: &Device, rank: [f32; VOCAB]) -> DraftHead {
    let config = DraftConfig { target_width: WIDTH, state_width: WIDTH, vocab: VOCAB };
    DraftHead::new(config, device).unwrap().map(&mut Fixed {
        device,
        path: Vec::new(),
        rank: Some(rank),
    })
}

struct Fixed<'a> {
    device: &'a Device,
    path: Vec<String>,
    rank: Option<[f32; VOCAB]>,
}

impl ModuleMapper for Fixed<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, source: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = source.shape().dims::<D>();
        let path = self.path.join(".");
        let data = match (self.rank, path.as_str()) {
            (Some(_), "input.weight") => vec![1., 0., 0., 0.8],
            (Some(_), "recurrent.weight") => vec![0.7, 0.1, -0.2, 0.6],
            (Some(_), "token.weight") => {
                (0..VOCAB).flat_map(|id| [0.07 * id as f32 + 0.1, 0.04 * id as f32 - 0.1]).collect()
            }
            (Some(rank), "output.weight") => rank.into_iter().chain([0.; VOCAB]).collect(),
            (None, "emb.weight") => [2., 2.25, 2., -1., -2., 0.5, 0.7, 0.9, 1.1, 1.3, -0.3, 0.25]
                .into_iter()
                .flat_map(|value| [value, 0.])
                .collect(),
            (None, _) if path.ends_with(".attn.qkv.weight") => {
                vec![0.25, 0.0, 0.35, 0.0, 1.0, 0.0, 0.0, 0.25, 0.0, 0.35, 0.0, 1.0]
            }
            (None, _) if path.ends_with(".gamma") => vec![1.; shape.into_iter().product()],
            (None, _) => vec![0.; shape.into_iter().product()],
            (Some(_), _) => panic!("unexpected draft fixture parameter {path}"),
        };
        assert_eq!(data.len(), shape.into_iter().product::<usize>(), "{path}");
        Param::initialized(source.id, Tensor::from_data(TensorData::new(data, shape), self.device))
    }
}

pub(super) fn target(model: &LoopLm) -> Target<'_> {
    Target::Loop { model, schedule: model.config().full_schedule() }
}

pub(super) fn request(sampling: Sampling) -> Request {
    Request { id: 71, max_positions: 12, draft_limit: 4, sampling }
}

pub(super) fn mask(ids: &[usize]) -> Box<[bool]> {
    (0..VOCAB).map(|id| ids.contains(&id)).collect()
}

pub(super) fn all() -> Box<[bool]> {
    vec![true; VOCAB].into_boxed_slice()
}

pub(super) fn changing_masks() -> Control {
    let mut control = Control::new(all(), Some(EOS), Some(6));
    control.set_mask(1, mask(&[A, C])).unwrap();
    control.set_mask(2, mask(&[B, C])).unwrap();
    control.set_mask(3, mask(&[EOS])).unwrap();
    control
}

pub(super) fn options(budget: usize, bonus: bool) -> Verify {
    Verify { budget, bonus }
}

pub(super) fn serial(slot: &mut Slot<'_>, budget: usize) -> Batch {
    let branch = slot.begin(&slot.revision()).unwrap();
    let batch = slot.serial(&branch, budget).unwrap();
    assert_eq!(slot.commit(&branch).unwrap().as_slice(), std::slice::from_ref(&batch));
    batch
}

pub(super) fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.clone().into_data().convert::<f32>().try_into_vec().unwrap()
}

pub(super) fn cache(state: &DecoderState) -> &VecDeque<CachedToken> {
    match state {
        DecoderState::Loop(state) => state.tokens(),
        DecoderState::Halting(state) => state.tokens(),
        DecoderState::Feedback(state) => state.tokens(),
        DecoderState::DepthMix(state) => state.tokens(),
    }
}

pub(super) fn same_slots(got: &Slot<'_>, expected: &Slot<'_>) {
    assert_eq!(got.sampling(), expected.sampling());
    same_prefixes(got.prefix(), expected.prefix());
}

pub(super) fn same_prefixes(got_prefix: Prefix<'_>, expected_prefix: Prefix<'_>) {
    assert_eq!(got_prefix.state.position(), expected_prefix.state.position());
    assert_eq!(got_prefix.logits, expected_prefix.logits);
    assert_eq!(values(got_prefix.hidden), values(expected_prefix.hidden));
    assert_eq!(got_prefix.schedule, expected_prefix.schedule);
    assert_eq!(got_prefix.halting, expected_prefix.halting);
    assert_eq!(got_prefix.legal, expected_prefix.legal);
    assert_eq!(got_prefix.terminal, expected_prefix.terminal);
    if let (DecoderState::Feedback(got), DecoderState::Feedback(expected)) =
        (got_prefix.state, expected_prefix.state)
    {
        let payload = |state: &crate::looped::feedback::FeedbackState| {
            state.summary_payload().map(|(tag, row)| (tag, values(row)))
        };
        assert_eq!(payload(got), payload(expected));
    }
    let got_cache = cache(got_prefix.state);
    let expected_cache = cache(expected_prefix.state);
    assert_eq!(got_cache.len(), expected_cache.len());
    for (got, expected) in got_cache.iter().zip(expected_cache) {
        assert_eq!(got.schedule, expected.schedule);
        assert_eq!(got.middle.len(), expected.middle.len());
        assert_row(&got.lead, &expected.lead);
        got.middle.iter().zip(&expected.middle).for_each(|(got, expected)| {
            assert_row(got, expected);
        });
        assert_row(&got.tail, &expected.tail);
    }
}

fn assert_row(got: &crate::looped::KvRow, expected: &crate::looped::KvRow) {
    assert_eq!(got.tag, expected.tag);
    assert_eq!(values(&got.key), values(&expected.key));
    assert_eq!(values(&got.value), values(&expected.value));
}
