//! Mixed precision with fp32 master weights.
//!
//! The arms compare small loss differences, so with `dtype = "bf16"` the trainer keeps the
//! parameters and the optimiser state in f32 and computes in bf16 (`precision.master_weights`,
//! on by default): each step the forward and backward passes run on a bf16 copy of the master
//! weights, the bf16 gradients are cast to f32 (and accumulated in f32), AdamW updates the f32
//! master weights, and the bf16 copy is refreshed from them. The two copies share parameter
//! ids, so gradients of one are the other's, and checkpoints (master weights and f32 moments)
//! restore the pair exactly. Frozen parameters stay frozen in both.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::optim::{AdamW, AdamWState, GradientsParams, LearningRate, Optimizer};
use burn::tensor::{Device, FloatDType, Tensor};

/// Casts every float parameter to a dtype, as a fresh leaf with the parameter's gradient
/// setting (a frozen parameter stays frozen).
pub struct CastFloats(pub FloatDType);

impl ModuleMapper for CastFloats {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let dtype = self.0;
        param.map(|t| {
            let tracked = t.is_require_grad();
            t.detach().cast(dtype).detach().set_require_grad(tracked)
        })
    }
}

/// `module` with its float parameters cast to `dtype`.
pub fn cast_module<M: Module>(module: M, dtype: FloatDType) -> M {
    module.map(&mut CastFloats(dtype))
}

struct GradCast<'a> {
    from: &'a mut GradientsParams,
    to: GradientsParams,
}

impl ModuleVisitor for GradCast<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(g) = self.from.remove::<D>(param.id) {
            self.to.register::<D>(param.id, g.cast(FloatDType::F32));
        }
    }
}

/// The gradients of `module`'s parameters in `grads`, cast to f32.
pub fn grads_to_f32<M: Module>(mut grads: GradientsParams, module: &M) -> GradientsParams {
    let mut cast = GradCast { from: &mut grads, to: GradientsParams::new() };
    module.visit(&mut cast);
    cast.to
}

/// AdamW that accepts moments of another float dtype than the gradient.
///
/// Burn rebuilds a loaded optimiser state on the device's default float dtype (bf16 in a bf16
/// run), so a resumed run's moments arrive in bf16 beside f32 gradients. This casts the moments
/// to the gradient's dtype before each update; they pass through bf16 once, at the resume.
#[derive(Clone)]
pub struct MasterAdamW(pub AdamW);

impl Optimizer for MasterAdamW {
    type State<const D: usize> = AdamWState<D>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<AdamWState<D>>,
    ) -> (Tensor<D>, Option<AdamWState<D>>) {
        let dtype = FloatDType::from(grad.dtype());
        let state = state.map(|mut s| {
            let m = &mut s.momentum;
            m.moment_1 = m.moment_1.clone().cast(dtype);
            m.moment_2 = m.moment_2.clone().cast(dtype);
            m.max_moment_2 = m.max_moment_2.take().map(|t| t.cast(dtype));
            s
        });
        self.0.step(lr, tensor, grad, state)
    }

    fn to_device<const D: usize>(state: AdamWState<D>, device: &Device) -> AdamWState<D> {
        <AdamW as Optimizer>::to_device(state, device)
    }
}

struct Flatten(Vec<f32>);

impl ModuleVisitor for Flatten {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let data = param.val().into_data().convert::<f32>();
        self.0.extend(data.try_to_vec::<f32>().expect("f32 values"));
    }
}

/// Every float parameter of `module`, flattened to f32 (for exact-equality checks).
pub fn flatten_floats<M: Module>(module: &M) -> Vec<f32> {
    let mut flat = Flatten(Vec::new());
    module.visit(&mut flat);
    flat.0
}
