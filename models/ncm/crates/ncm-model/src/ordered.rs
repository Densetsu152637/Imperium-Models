//! Whole-tensor reductions with a fixed summation order.
//!
//! CubeCL runs `Tensor::sum` / `Tensor::mean` over a whole tensor as a few cubes that each add
//! their partial sum into one output with an atomic float add (`cubek-reduce`'s `shared_sum`), so
//! the order of those adds, and the rounding of the f32 total, can differ from one run to the
//! next. Anything computed from such a total (a loss, a gradient norm, a normalising constant)
//! then differs in the last bits between two identical runs on a GPU, and training diverges
//! chaotically from there. A reduction along one axis is a fixed-order kernel, so these helpers
//! flatten and reduce along that axis instead: same value up to the summation order, but the
//! same bits on every run.

use burn::tensor::Tensor;

/// The sum of every element of `t`, as a one-element tensor, reproducible run to run.
pub fn ordered_sum<const D: usize>(t: Tensor<D>) -> Tensor<1> {
    let n: usize = t.dims().iter().product();
    t.reshape([n]).sum_dim(0)
}

/// The mean of every element of `t`, as a one-element tensor, reproducible run to run.
pub fn ordered_mean<const D: usize>(t: Tensor<D>) -> Tensor<1> {
    let n: usize = t.dims().iter().product();
    t.reshape([n]).mean_dim(0)
}

/// Reproducible-reduction extension methods on [`Tensor`].
pub trait OrderedReduce<const D: usize> {
    /// [`ordered_sum`].
    fn ordered_sum(self) -> Tensor<1>;
    /// [`ordered_mean`].
    fn ordered_mean(self) -> Tensor<1>;
}

impl<const D: usize> OrderedReduce<D> for Tensor<D> {
    fn ordered_sum(self) -> Tensor<1> {
        ordered_sum(self)
    }

    fn ordered_mean(self) -> Tensor<1> {
        ordered_mean(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    #[test]
    fn sum_and_mean_match_the_whole_tensor_reductions() {
        let device = Device::flex();
        let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.25).collect();
        let t = Tensor::<3>::from_data(TensorData::new(data, [2, 3, 4]), &device);
        let (s, m) = (t.clone().ordered_sum(), t.clone().ordered_mean());
        assert_eq!(s.dims(), [1]);
        assert!((s.into_scalar::<f32>() - 69.0).abs() < 1e-4);
        assert!((m.into_scalar::<f32>() - 2.875).abs() < 1e-5);
    }
}
