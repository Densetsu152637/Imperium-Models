//! `fused::linear_flat` (the 2-D path of `fused::linear` for batched inputs) against Burn's
//! batched `linear`: the same values and, with autodiff, the same weight gradient, without the
//! `[batch, K, N]` weight-gradient transient. Also the greedy pick on a row of NaN.

use burn::tensor::{Device, Distribution, Tensor, TensorData};
use ncm_model::fused;

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("float tensor")
}

fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{x} vs {y}");
    }
}

#[test]
fn flat_linear_matches_batched_linear() {
    let device = Device::flex();
    device.seed(11);
    let normal = Distribution::Normal(0.0, 1.0);
    let w = Tensor::<2>::random([6, 9], normal, &device);
    for dims in [[3usize, 4, 6], [1, 5, 6], [2, 1, 6]] {
        let x = Tensor::<3>::random(dims, normal, &device);
        let want = burn::tensor::module::linear(x.clone(), w.clone(), None);
        let got = fused::linear_flat(x, w.clone());
        assert_eq!(got.dims(), want.dims());
        assert_close(&values(got), &values(want), 1e-5);
    }
    // A 2-D input passes straight through, and a 4-D one keeps its leading dims.
    let x2 = Tensor::<2>::random([5, 6], normal, &device);
    assert_eq!(fused::linear_flat(x2, w.clone()).dims(), [5, 9]);
    let x4 = Tensor::<4>::random([2, 3, 4, 6], normal, &device);
    let want = burn::tensor::module::linear(x4.clone(), w.clone(), None);
    let got = fused::linear_flat(x4, w);
    assert_eq!(got.dims(), [2, 3, 4, 9]);
    assert_close(&values(got), &values(want), 1e-5);
}

#[cfg(feature = "train")]
#[test]
fn flat_linear_gradients_match() {
    let device = Device::flex().autodiff();
    device.seed(12);
    let normal = Distribution::Normal(0.0, 1.0);
    let w = Tensor::<2>::random([6, 9], normal, &device).require_grad();
    let x = Tensor::<3>::random([4, 5, 6], normal, &device).require_grad();
    let g_flat = fused::linear_flat(x.clone(), w.clone()).square().sum().backward();
    let g_batched =
        burn::tensor::module::linear(x.clone(), w.clone(), None).square().sum().backward();
    let (dw, dw_ref) = (w.grad(&g_flat).unwrap(), w.grad(&g_batched).unwrap());
    assert_close(&values(dw), &values(dw_ref), 1e-4);
    let (dx, dx_ref) = (x.grad(&g_flat).unwrap(), x.grad(&g_batched).unwrap());
    assert_close(&values(dx), &values(dx_ref), 1e-4);
}

/// A row of NaN (or -inf) must still name a column inside the row: the CUDA kernel used to
/// return -1 for it, which later kernels used as an index. On the CPU path the check is the
/// range of the pick; the kernel's own case is in `kernel_parity::argmax_matches`.
#[test]
fn argmax_of_a_nan_row_is_in_range() {
    let device = Device::flex();
    let n = 37usize;
    let mut data = vec![0.0f32; 3 * n];
    data[..n].fill(f32::NAN);
    data[n..2 * n].fill(f32::NEG_INFINITY);
    data[2 * n + 5] = 1.0;
    let x = Tensor::<2>::from_data(TensorData::new(data, [3, n]), &device);
    let picks: Vec<i64> =
        fused::argmax_last(x).into_data().convert::<i64>().try_to_vec::<i64>().expect("ints");
    assert!(picks.iter().all(|&i| (0..n as i64).contains(&i)), "{picks:?}");
    assert_eq!(picks[2], 5);
}
