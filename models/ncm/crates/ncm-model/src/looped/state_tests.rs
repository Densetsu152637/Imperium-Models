use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Tensor, TensorData};

use crate::looped::{MiddleWeights, Schedule};

use super::{CachedToken, Device, KvRow, LoopConfig, LoopError, LoopLm};

struct FixedWeights<'a> {
    device: &'a Device,
    offset: usize,
}

impl ModuleMapper for FixedWeights<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.shape().dims::<D>();
        let start = self.offset;
        self.offset += shape.into_iter().product::<usize>();
        let data: Vec<_> = (start..self.offset)
            .map(|index| {
                let sample = (index * 17 % 41) as f32 / 100.0;
                if D == 1 { 0.8 + sample } else { sample - 0.2 }
            })
            .collect();
        Param::initialized(param.id, Tensor::from_data(TensorData::new(data, shape), self.device))
    }
}

fn corrupt_position(token: &mut CachedToken) {
    token.middle[0].tag.position += 5;
}

fn remove_row(token: &mut CachedToken) {
    token.middle.pop();
}

fn corrupt_shape(token: &mut CachedToken) {
    let key = &mut token.middle[0].key;
    *key = Tensor::zeros([1, 1, 2, 2], &key.device());
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_into_vec::<f32>().unwrap()
}

fn assert_row(left: &KvRow, right: &KvRow) {
    assert_eq!(left.tag, right.tag);
    assert_eq!(values(left.key.clone()), values(right.key.clone()));
    assert_eq!(values(left.value.clone()), values(right.value.clone()));
}

#[test]
fn malformed_internal_snapshot_rows_leave_both_layouts_unchanged() {
    let device = Device::flex();
    for window in [None, Some(3)] {
        let cfg = LoopConfig {
            vocab: 7,
            width: 4,
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            ff: 6,
            middle_passes: 2,
            middle_weights: MiddleWeights::Shared,
            window,
            rope_base: 10_000.0,
            rope_scale: 1.0,
            norm_eps: 1e-6,
        };
        let model = LoopLm::new(cfg, &device)
            .unwrap()
            .map(&mut FixedWeights { device: &device, offset: 0 });
        let schedule = Schedule { readout: 1, executed: 2 };
        let mut original = model.new_state(4, 8).unwrap();
        model.prefill(&mut original, &[1, 2, 3, 4, 5], schedule).unwrap();
        let expected = model.step(&mut original.fork(), 6, schedule).unwrap();
        let cases: [fn(&mut CachedToken); 3] = [corrupt_position, remove_row, corrupt_shape];
        for corrupt in cases {
            let mut snapshot = original.snapshot();
            let token = snapshot.tokens.as_mut().unwrap().front_mut().unwrap();
            let position = token.lead.tag.position;
            corrupt(token);

            let mut target = original.fork();
            let result = target.restore(&snapshot);
            assert!(matches!(result, Err(LoopError::CacheRows(at)) if at == position));
            assert_eq!(target.position(), original.position());
            assert_eq!(target.tokens().len(), original.tokens().len());
            for (actual, reference) in target.tokens().iter().zip(original.tokens()) {
                assert_eq!(actual.schedule, reference.schedule);
                assert_row(&actual.lead, &reference.lead);
                assert_row(&actual.tail, &reference.tail);
                assert_eq!(actual.middle.len(), reference.middle.len());
                for (left, right) in actual.middle.iter().zip(&reference.middle) {
                    assert_row(left, right);
                }
            }
            let next = model.step(&mut target, 6, schedule).unwrap();
            assert_eq!(values(next.logits), values(expected.logits.clone()));
        }
    }
}
