use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, Tensor, TensorData};
use serde::Serialize;
use serde_json::{Value, json};

use crate::halting::{
    AdaptivePolicy, AffineScore, DecisionRule, DepthBounds, FrozenScorer, GainEstimator,
    HaltingArm, HaltingMode,
};
use crate::looped::depth_mix::{DepthMix, MixMode};
use crate::looped::feedback::{Feedback, FeedbackMode, FeedbackWeights};
use crate::looped::{LoopLm, Schedule};
use crate::verification::Target;

use super::super::fixture::{WIDTH, values};
use super::super::work::feedback_weights;

enum Engine<'a> {
    Loop(Schedule),
    Halting(HaltingArm<'a>),
    Feedback(Box<Feedback<'a>>),
    Mix(DepthMix<'a>),
}

pub(super) struct Shape<'a> {
    pub(super) name: &'static str,
    pub(super) model: &'a LoopLm,
    pub(super) layers: Value,
    pub(super) parameters: Parameters,
    engine: Engine<'a>,
}

impl<'a> Shape<'a> {
    fn new(
        name: &'static str,
        model: &'a LoopLm,
        layers: Value,
        mut extra: Parameters,
        engine: Engine<'a>,
    ) -> Self {
        let mut parameters = Parameters::module(model);
        parameters.tensors.append(&mut extra.tensors);
        Self { name, model, layers, parameters, engine }
    }

    fn fixed(name: &'static str, model: &'a LoopLm, schedule: Schedule) -> Self {
        Self::new(
            name,
            model,
            json!({"readout": schedule.readout, "executed": schedule.executed}),
            Parameters::default(),
            Engine::Loop(schedule),
        )
    }

    fn halting(name: &'static str, model: &'a LoopLm, mode: HaltingMode) -> Self {
        let (layers, extra) = match &mode {
            HaltingMode::Disabled => (json!({"halting": "disabled"}), Parameters::default()),
            HaltingMode::Fixed(depth) => {
                (json!({"halting": "fixed", "depth": depth}), Parameters::default())
            }
            HaltingMode::Adaptive(policy) => (
                json!({
                    "halting": "adaptive",
                    "probe": policy.bounds.probe,
                    "fallback": policy.bounds.fallback,
                    "continuation": policy.bounds.continuation,
                    "estimator": format!("{:?}", policy.rule.estimator),
                    "state_weight": policy.rule.state_weight,
                    "price_per_pass": policy.rule.price_per_pass,
                }),
                Parameters::halting(&policy.scorer),
            ),
        };
        let arm = HaltingArm::new(model, mode).unwrap();
        Self::new(name, model, layers, extra, Engine::Halting(arm))
    }

    fn feedback(name: &'static str, model: &'a LoopLm, mode: FeedbackMode) -> Self {
        let extra = match &mode {
            FeedbackMode::Disabled => Parameters::default(),
            FeedbackMode::Delayed(weights) | FeedbackMode::SingleCorrection(weights) => {
                Parameters::feedback(weights)
            }
        };
        let arm = Box::new(Feedback::new(model, mode).unwrap());
        Self::new(name, model, json!({"feedback": name}), extra, Engine::Feedback(arm))
    }

    fn mix(name: &'static str, model: &'a LoopLm, mode: MixMode) -> Self {
        let layers = json!({"mix": format!("{mode:?}")});
        let arm = DepthMix::new(model, mode);
        Self::new(name, model, layers, Parameters::default(), Engine::Mix(arm))
    }

    pub(super) fn target(&self) -> Target<'_> {
        match &self.engine {
            Engine::Loop(schedule) => Target::Loop { model: self.model, schedule: *schedule },
            Engine::Halting(arm) => Target::Halting(arm),
            Engine::Feedback(arm) => Target::Feedback(arm),
            Engine::Mix(arm) => Target::DepthMix(arm),
        }
    }
}

fn adaptive() -> HaltingMode {
    let projection = |bias| AffineScore { weights: vec![0.; WIDTH], bias };
    HaltingMode::Adaptive(AdaptivePolicy {
        bounds: DepthBounds { probe: 1, fallback: 2, continuation: 2 },
        rule: DecisionRule {
            estimator: GainEstimator::Signed,
            state_weight: 0.,
            price_per_pass: 0.01,
        },
        scorer: FrozenScorer {
            signed: AffineScore { weights: vec![0.15, 0.], bias: 0. },
            repair: projection(0.),
            damage: projection(0.),
            later: projection(0.),
        },
    })
}

pub(super) fn shapes<'a>(
    shared: &'a LoopLm,
    untied: &'a LoopLm,
    device: &Device,
) -> Vec<Shape<'a>> {
    vec![
        Shape::fixed("fixed-shared", shared, shared.config().full_schedule()),
        Shape::fixed("fixed-untied", untied, untied.config().full_schedule()),
        Shape::halting("halting-disabled", shared, HaltingMode::Disabled),
        Shape::halting("halting-fixed", shared, HaltingMode::Fixed(1)),
        Shape::halting("halting-adaptive", shared, adaptive()),
        Shape::feedback("feedback-disabled", untied, FeedbackMode::Disabled),
        Shape::feedback(
            "feedback-delayed",
            untied,
            FeedbackMode::Delayed(feedback_weights(device)),
        ),
        Shape::feedback(
            "feedback-correction",
            untied,
            FeedbackMode::SingleCorrection(feedback_weights(device)),
        ),
        Shape::mix("mix-disabled", untied, MixMode::Disabled),
        Shape::mix("mix-identity", untied, MixMode::Identity),
        Shape::mix("mix-previous-and-current", untied, MixMode::PreviousAndCurrent),
        Shape::mix("mix-gated", untied, MixMode::Gated),
    ]
}

pub(super) fn failing_feedback<'a>(model: &'a LoopLm, device: &Device) -> Shape<'a> {
    // A=2.0 produces a finite summary. B=2.25 overflows during the subsequent compression.
    let weights = FeedbackWeights {
        down: Tensor::from_data(TensorData::new(vec![1.6e38_f32, 0.], [2, 1]), device),
        up: Tensor::from_data(TensorData::new(vec![0.0_f32, 0.], [1, 2]), device),
    };
    Shape::feedback("feedback-internal-failure", model, FeedbackMode::Delayed(weights))
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub(super) struct Parameters {
    tensors: Vec<TensorIdentity>,
}

impl Parameters {
    pub(super) fn module(module: &impl Module) -> Self {
        let mut visitor = Inventory::default();
        module.visit(&mut visitor);
        visitor.result.tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        visitor.result
    }

    fn halting(scorer: &FrozenScorer) -> Self {
        let tensors = [
            ("signed", &scorer.signed),
            ("repair", &scorer.repair),
            ("damage", &scorer.damage),
            ("later", &scorer.later),
        ]
        .into_iter()
        .map(|(name, score)| TensorIdentity {
            name: format!("halting.{name}"),
            shape: vec![score.weights.len() + 1],
            dtype: "f64",
            values: score.weights.iter().copied().chain([score.bias]).map(f64::to_bits).collect(),
        })
        .collect();
        Self { tensors }
    }

    fn feedback(weights: &FeedbackWeights) -> Self {
        let tensors = [
            TensorIdentity::new("feedback.down".into(), &weights.down),
            TensorIdentity::new("feedback.up".into(), &weights.up),
        ];
        Self { tensors: tensors.into() }
    }

    pub(super) fn scalar_count(&self) -> usize {
        self.tensors.iter().map(|entry| entry.values.len()).sum()
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
struct TensorIdentity {
    name: String,
    shape: Vec<usize>,
    dtype: &'static str,
    values: Vec<u64>,
}

impl TensorIdentity {
    fn new<const D: usize>(name: String, tensor: &Tensor<D>) -> Self {
        Self {
            name,
            shape: tensor.dims().to_vec(),
            dtype: "f32",
            values: values(tensor).into_iter().map(|value| u64::from(value.to_bits())).collect(),
        }
    }
}

#[derive(Default)]
struct Inventory {
    path: Vec<String>,
    result: Parameters,
}

impl ModuleVisitor for Inventory {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.into());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.result.tensors.push(TensorIdentity::new(self.path.join("."), &param.val()));
    }
}
