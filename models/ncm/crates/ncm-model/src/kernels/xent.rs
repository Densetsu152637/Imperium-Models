//! Cross-entropy of rows of logits against target ids, read at the logits' own dtype (bf16 in
//! training): no f32 copy of the logits and no `[N, V]` intermediate. The forward keeps each
//! row's log-sum-exp; the backward writes `softmax - onehot` scaled by the row's incoming
//! gradient straight into the logits' gradient.

use burn_cubecl::cubecl;
use cubecl::prelude::*;

/// Units per cube (one cube per row).
pub(crate) const CUBE: usize = 256;

const LOW: f32 = -3.0e38;

/// Combines two online-softmax partials `(m, s)` (maximum, sum of `exp(x - m)`).
#[cube]
fn merge(m1: f32, s1: f32, m2: f32, s2: f32) -> (f32, f32) {
    let m = f32::max(m1, m2);
    let a = select(m1 > LOW, s1 * f32::exp(m1 - m), 0.0f32);
    let b = select(m2 > LOW, s2 * f32::exp(m2 - m), 0.0f32);
    (m, a + b)
}

/// Per row `r` of `logits` `[N, V]`: `lse[r] = log sum_j exp(x_rj)` and `loss[r] = lse[r] -
/// x_r,t` with `t = targets[r]` (f32 both). One pass over the row.
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
pub(crate) fn xent_fwd_kernel<F: Float>(
    logits: &Tensor<F>,
    targets: &Tensor<i32>,
    loss: &mut Tensor<f32>,
    lse: &mut Tensor<f32>,
    vocab: usize,
    #[define(F)] _dtype: ElemType,
) {
    let r = CUBE_POS_X as usize;
    let tid = UNIT_POS as usize;
    let base = r * logits.stride(0);
    let step = logits.stride(1);
    let mut ms = Shared::<[f32]>::new_slice(CUBE);
    let mut ss = Shared::<[f32]>::new_slice(CUBE);
    let mut m = f32::new(LOW);
    let mut s = f32::new(0.0f32);
    let mut j = tid;
    while j < vocab {
        let x = f32::cast_from(logits[base + j * step]);
        let (m2, s2) = merge(m, s, x, f32::new(1.0f32));
        m = m2;
        s = s2;
        j += CUBE;
    }
    ms[tid] = m;
    ss[tid] = s;
    sync_cube();
    let mut half = CUBE_DIM / 2;
    while half > 0 {
        if UNIT_POS < half {
            let o = tid + half as usize;
            let (m2, s2) = merge(ms[tid], ss[tid], ms[o], ss[o]);
            ms[tid] = m2;
            ss[tid] = s2;
        }
        sync_cube();
        half /= 2;
    }
    if tid == 0 {
        let total = ms[0] + f32::ln(ss[0]);
        // A target outside [0, vocab) (an ignore index, padding, a vocabulary mismatch) must not
        // address memory: read column 0 instead and make the row's loss NaN so callers see it.
        let ti = targets[r * targets.stride(0)];
        let ok = ti >= 0 && usize::cast_from(ti) < vocab;
        let t = select(ok, usize::cast_from(ti), 0usize);
        lse[r] = total;
        let picked = total - f32::cast_from(logits[base + t * step]);
        let nan = f32::new(0.0f32) / f32::new(0.0f32);
        loss[r] = select(ok, picked, nan);
    }
}

/// The logits' gradient `[N, V]` (contiguous): `(exp(x_rj - lse[r]) - [j == t_r]) dloss[r]`.
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
pub(crate) fn xent_bwd_kernel<F: Float>(
    logits: &Tensor<F>,
    targets: &Tensor<i32>,
    lse: &Tensor<f32>,
    dloss: &Tensor<f32>,
    dlogits: &mut Tensor<F>,
    vocab: usize,
    #[define(F)] _dtype: ElemType,
) {
    let r = CUBE_POS_X as usize;
    let tid = UNIT_POS as usize;
    let base = r * logits.stride(0);
    let step = logits.stride(1);
    // An out-of-range target (see the forward) matches no column.
    let t = usize::cast_from(targets[r * targets.stride(0)]);
    let l = lse[r];
    let d = dloss[r * dloss.stride(0)];
    let mut j = tid;
    while j < vocab {
        let p = f32::exp(f32::cast_from(logits[base + j * step]) - l);
        let hot = select(j == t, 1.0f32, 0.0f32);
        dlogits[r * vocab + j] = F::cast_from((p - hot) * d);
        j += CUBE;
    }
}
