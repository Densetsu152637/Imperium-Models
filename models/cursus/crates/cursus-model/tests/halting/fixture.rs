use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::halting::{
    AdaptivePolicy, AffineScore, DecisionRule, DepthBounds, FrozenScorer, GainEstimator,
};
use cursus_model::looped::{KvRow, LoopConfig, LoopLm, MiddleWeights, Schedule, TokenTrace};

pub(super) const D: usize = 1;
pub(super) const H: usize = 3;
pub(super) const BOUNDS: DepthBounds = DepthBounds { probe: D, fallback: 2, continuation: H };
pub(super) const SHALLOW: Schedule = Schedule { readout: D, executed: D };
pub(super) const DEEP: Schedule = Schedule { readout: H, executed: H };
pub(super) const RETAINED: Schedule = Schedule { readout: D, executed: H };
pub(super) const RULE: DecisionRule =
    DecisionRule { estimator: GainEstimator::Signed, state_weight: 0.0, price_per_pass: 0.125 };

pub(super) fn config(window: Option<usize>) -> LoopConfig {
    LoopConfig {
        vocab: 4,
        width: 2,
        heads: 1,
        kv_heads: 1,
        head_dim: 2,
        ff: 4,
        middle_passes: H,
        middle_weights: MiddleWeights::Shared,
        window,
        rope_base: 10_000.0,
        rope_scale: 1.0,
        norm_eps: 1e-6,
    }
}

pub(super) fn model(window: Option<usize>, device: &Device) -> LoopLm {
    initialized(LoopLm::new(config(window), device).unwrap(), device)
}

pub(super) fn initialized<M: Module>(module: M, device: &Device) -> M {
    module.map(&mut FixedWeights { path: Vec::new(), device })
}

// Four compass embeddings. Each middle block adds a rotated, scaled attention value.
// On a single token, the shallow and deep predictions are 90 and 180 degrees from the input.
struct FixedWeights<'a> {
    path: Vec<String>,
    device: &'a Device,
}

impl ModuleMapper for FixedWeights<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const RANK: usize>(&mut self, param: Param<Tensor<RANK>>) -> Param<Tensor<RANK>> {
        let name = self.path.join(".");
        let shape = param.shape().dims::<RANK>();
        let len = shape.into_iter().product();
        let values: Vec<f32> = match name.as_str() {
            "emb.weight" => vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
            "middle.0.attn.o.weight" => vec![0.0, 2.0, -2.0, 0.0],
            "tail.attn.o.weight" => vec![0.125, 0.0, 0.0, 0.125],
            _ if name.ends_with(".attn.qkv.weight") => {
                vec![0.25, 0.0, 0.35, 0.0, 1.0, 0.0, 0.0, 0.25, 0.0, 0.35, 0.0, 1.0]
            }
            _ if name.ends_with(".gamma") => vec![1.0; len],
            _ => vec![0.0; len],
        };
        Param::from_tensor(Tensor::from_data(TensorData::new(values, shape), self.device))
    }
}

pub(super) fn head(weights: [f64; 2], bias: f64) -> AffineScore {
    AffineScore { weights: weights.to_vec(), bias }
}

pub(super) fn policy(signed: AffineScore) -> AdaptivePolicy {
    AdaptivePolicy {
        bounds: BOUNDS,
        rule: RULE,
        scorer: FrozenScorer {
            signed,
            repair: head([0.75, 0.0], 0.0),
            damage: head([-0.75, 0.0], 0.0),
            later: head([0.0, 0.75], 0.0),
        },
    }
}

pub(super) fn values<const RANK: usize>(tensor: &Tensor<RANK>) -> Vec<f32> {
    let values: Vec<f32> = tensor.clone().into_data().try_into_vec().unwrap();
    assert!(values.iter().all(|value| value.is_finite()));
    values
}

pub(super) fn within(actual: f64, expected: f64, tolerance: f64) -> bool {
    actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance
}

pub(super) fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&got, &want) in actual.iter().zip(expected) {
        assert!(
            within(f64::from(got), f64::from(want), 2e-4 + 1e-3 * f64::from(want).abs()),
            "got {got}, expected {want}"
        );
    }
}

#[test]
fn comparisons_reject_nonfinite_values_in_either_operand() {
    close(&[1.0], &[1.0001]);
    for nonfinite in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(std::panic::catch_unwind(|| close(&[1.0], &[nonfinite])).is_err());
        assert!(std::panic::catch_unwind(|| close(&[nonfinite], &[1.0])).is_err());
    }
}

pub(super) fn same_tensor<const RANK: usize>(left: &Tensor<RANK>, right: &Tensor<RANK>) {
    assert_eq!(left.dims(), right.dims());
    close(&values(left), &values(right));
}

pub(super) fn same_row(left: &KvRow, right: &KvRow) {
    assert_eq!(left.tag, right.tag);
    same_tensor(&left.key, &right.key);
    same_tensor(&left.value, &right.value);
}

pub(super) fn same_trace(left: &TokenTrace, right: &TokenTrace) {
    assert_eq!(left.schedule, right.schedule);
    assert_eq!(left.blocks.len(), right.blocks.len());
    same_tensor(&left.logits, &right.logits);
    same_tensor(&left.hidden, &right.hidden);
    for (l, r) in left.blocks.iter().zip(&right.blocks) {
        assert_eq!(l.visible, r.visible);
        assert_eq!(l.score_shape, r.score_shape);
        same_tensor(&l.activation, &r.activation);
        same_row(&l.row, &r.row);
        assert_eq!(l.sources.len(), r.sources.len());
        for (l, r) in l.sources.iter().zip(&r.sources) {
            same_row(l, r);
        }
    }
}

pub(super) fn prediction(trace: &TokenTrace) -> usize {
    values(&trace.logits)
        .into_iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(id, _)| id)
        .unwrap()
}
