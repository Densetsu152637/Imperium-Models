use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, Gradients, Tensor, TensorData};

use crate::draft::{Auxiliary, DraftHead, Error, TrainingBatch, training_loss};
use crate::looped::MiddleWeights;

use super::fixture::{A, B, C, EOS, FULL, NEGATIVE, head, model, values};

const IDS: [usize; 6] = [A, B, C, NEGATIVE, A, EOS];
const ELIGIBLE: [bool; 6] = [false, true, false, true, true, true];
const STARTS: [bool; 6] = [true, false, false, true, false, false];

fn batch<'a>(hidden: &'a Tensor<3>, ids: &'a [usize]) -> TrainingBatch<'a> {
    TrainingBatch {
        hidden,
        ids,
        context_allowed: &[true; 6],
        eligible: &ELIGIBLE,
        document_starts: &STARTS,
    }
}

fn direct_nll(head: &DraftHead, state: &Tensor<3>, id: usize) -> f64 {
    let logits = values(&head.logits(state.clone()));
    logits.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln() - f64::from(logits[id])
}

fn close(got: f32, expected: f64) {
    assert!((f64::from(got) - expected).abs() < 1e-5, "{got} differs from {expected}");
}

#[derive(Default)]
struct GradientCount {
    gradients: Option<Gradients>,
    nonzero: usize,
}

impl ModuleVisitor for GradientCount {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let grad = param.val().grad(self.gradients.as_ref().unwrap()).unwrap();
        let values = values(&grad);
        assert!(values.iter().all(|value| value.is_finite()));
        self.nonzero += usize::from(values.iter().any(|&value| value != 0.0));
    }
}

#[test]
fn teacher_forcing_stops_at_gaps_and_document_starts_and_trains_all_head_parameters() {
    let device = Device::flex().autodiff();
    let target = model(&device, MiddleWeights::Shared).set_require_grad(true);
    let head = head(&device, FULL).set_require_grad(true);
    let doc1 = target.forward(&IDS[..3]).unwrap();
    let doc2 = target.forward(&IDS[3..]).unwrap();
    let hidden = Tensor::cat(vec![doc1.hidden, doc2.hidden], 1);
    let base = doc2.logits.mean();
    let base_value = values(&base)[0];
    let loss = training_loss(
        base.clone(),
        Auxiliary::Enabled { head: &head, horizon: 4, weight: 0.25 },
        batch(&hidden, &IDS),
    )
    .unwrap();

    // The only cross-horizon label consumed by a second score is A at position four.
    let row0 = head.start(hidden.clone().slice([0..1, 0..1, 0..2]));
    let row3 = head.start(hidden.clone().slice([0..1, 3..4, 0..2]));
    let row4 = head.start(hidden.clone().slice([0..1, 4..5, 0..2]));
    let a = Tensor::from_data(TensorData::new(vec![A as i32], [1, 1]), &device);
    let after_a = head.advance(row3.clone(), a);
    let reference = (direct_nll(&head, &row0, B)
        + direct_nll(&head, &row3, A)
        + direct_nll(&head, &after_a, EOS)
        + direct_nll(&head, &row4, EOS))
        / 4.;
    assert_eq!(loss.labels, 4);
    close(values(loss.auxiliary.as_ref().unwrap())[0], reference);
    close(values(&loss.total)[0], f64::from(base_value) + 0.25 * reference);
    let mut count = GradientCount { gradients: Some(loss.total.backward()), nonzero: 0 };
    head.visit(&mut count);
    assert_eq!(count.nonzero, 4);
}

#[test]
fn disabled_empty_and_masked_labels_preserve_the_base_contract() {
    let device = Device::flex();
    let target = model(&device, MiddleWeights::Shared);
    let head = head(&device, FULL);
    let hidden = target.forward(&IDS).unwrap().hidden;
    let base = Tensor::from_data(TensorData::new(vec![3.25_f32], [1]), &device);
    let disabled = training_loss(base.clone(), Auxiliary::Disabled, batch(&hidden, &[])).unwrap();
    assert_eq!(values(&disabled.total), [3.25]);
    assert_eq!(disabled.labels, 0);
    assert!(disabled.auxiliary.is_none());
    let enabled = || Auxiliary::Enabled { head: &head, horizon: 3, weight: 1. };
    let empty_batch = TrainingBatch { eligible: &[false; 6], ..batch(&hidden, &IDS) };
    let empty = training_loss(base.clone(), enabled(), empty_batch).unwrap();
    assert_eq!(values(&empty.total), [3.25]);
    assert!(empty.auxiliary.is_none());

    let context = TrainingBatch {
        context_allowed: &[false, true, false, true, true, true],
        ..batch(&hidden, &IDS)
    };
    assert_eq!(training_loss(base.clone(), enabled(), context).unwrap().labels, 3);

    let original = training_loss(base.clone(), enabled(), batch(&hidden, &IDS)).unwrap();
    let mut changed = IDS;
    changed[2] = usize::MAX;
    let masked = training_loss(base.clone(), enabled(), batch(&hidden, &changed)).unwrap();
    assert_eq!(masked.labels, original.labels);
    assert_eq!(values(&masked.total), values(&original.total));
    changed[4] = usize::MAX;
    assert!(matches!(
        training_loss(base, enabled(), batch(&hidden, &changed)),
        Err(Error::TrainingToken(usize::MAX))
    ));
}

#[test]
fn head_checkpoint_round_trips_without_a_target_checkpoint() {
    let device = Device::flex();
    let head = head(&device, FULL);
    let hidden = Tensor::from_data(TensorData::new(vec![0.2_f32, -0.3], [1, 1, 2]), &device);
    let weights = head.save_weights().unwrap();
    let config = head.config();
    let recovered = DraftHead::restore_weights(config, weights.clone(), &device).unwrap();
    assert_eq!(
        values(&recovered.logits(recovered.start(hidden.clone()))),
        values(&head.logits(head.start(hidden)))
    );
    assert_eq!(config.parameter_count().unwrap(), 56);

    let mut wrong_version = weights.clone();
    wrong_version.version += 1;
    assert!(matches!(
        DraftHead::restore_weights(config, wrong_version, &device),
        Err(Error::WeightDescriptor)
    ));
    let mut corrupt = weights;
    corrupt.tensors.clear();
    assert!(matches!(DraftHead::restore_weights(config, corrupt, &device), Err(Error::Weights(_))));
}
