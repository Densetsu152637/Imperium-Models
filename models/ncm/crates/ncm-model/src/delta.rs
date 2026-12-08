//! Gated DeltaNet (Yang et al., 2024, as used by Qwen3-Next and Qwen3.5): linear attention with a
//! fixed-size memory per head, decayed by a learned gate and corrected by the delta rule.
//!
//! Per head, with an L2-normalised key `k_t`, value `v_t`, decay `a_t = exp(g_t)` and write
//! strength `beta_t`, the state `S` (`[dk, dv]`) and the output follow
//!
//! ```text
//! S_t = a_t S_{t-1} + k_t u_t^T,   u_t = beta_t (v_t - a_t S_{t-1}^T k_t)
//! o_t = S_t^T q_t
//! ```
//!
//! Decoding runs this recurrence one token at a time ([`delta_rule_step`]). Training and prefill
//! use the chunked form ([`delta_rule_chunked`]): inside a chunk of `C` tokens the `u` vectors
//! solve a unit lower-triangular system, inverted exactly with log2(C) matrix products, and the
//! state is carried from chunk to chunk. Both are plain Burn tensor code (reference versions).

use burn::module::{Module, Param};
use burn::nn::{Initializer, RmsNorm};
use burn::tensor::activation::{sigmoid, silu, softplus};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};

use crate::layers::{linear, rms_norm};
use crate::quant::QLinear as Linear;

/// Norm floor of the L2 normalisation of queries and keys.
const L2_EPS: f64 = 1e-6;

/// `x / |x|` over the last axis.
fn l2_normalize(x: Tensor<4>) -> Tensor<4> {
    let norm = x.clone().square().sum_dim(3).add_scalar(L2_EPS).sqrt();
    x / norm
}

/// One recurrent step for a single token: `q`, `k` `[B, H, 1, dk]`, `v` `[B, H, 1, dv]`, log
/// decay `g` and write strength `beta` `[B, H, 1]`, state `[B, H, dk, dv]`. Returns the output
/// `[B, H, 1, dv]` and the new state.
pub fn delta_rule_step(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    state: Tensor<4>,
) -> (Tensor<4>, Tensor<4>) {
    let [b, h, _, _] = q.dims();
    let state = state * g.exp().reshape([b, h, 1, 1]);
    let u = (v - k.clone().matmul(state.clone())) * beta.reshape([b, h, 1, 1]);
    let state = state + k.swap_dims(2, 3).matmul(u);
    (q.matmul(state.clone()), state)
}

/// The recurrence token by token over `[B, H, T, *]` inputs (`g`, `beta` are `[B, H, T]`).
/// The exact reference the chunked form is tested against.
pub fn delta_rule_recurrent(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    state: Tensor<4>,
) -> (Tensor<4>, Tensor<4>) {
    let t = q.dims()[2];
    let mut state = state;
    let mut outs = Vec::with_capacity(t);
    for i in 0..t {
        let (o, s) = delta_rule_step(
            q.clone().narrow(2, i, 1),
            k.clone().narrow(2, i, 1),
            v.clone().narrow(2, i, 1),
            g.clone().narrow(2, i, 1),
            beta.clone().narrow(2, i, 1),
            state,
        );
        outs.push(o);
        state = s;
    }
    (Tensor::cat(outs, 2), state)
}

/// Pads axis 2 of `x` with `pad` zeros.
fn pad_time<const D: usize>(x: Tensor<D>, pad: usize) -> Tensor<D> {
    if pad == 0 {
        return x;
    }
    let mut shape = x.dims();
    shape[2] = pad;
    let zeros = Tensor::<D>::zeros(shape, &x.device()).cast(FloatDType::from(x.dtype()));
    Tensor::cat(vec![x, zeros], 2)
}

/// `[C, C]` codes from which every mask of the chunk algebra derives, built once per call (one
/// small upload instead of one per mask): `-2` above the diagonal (`j > i`), `-1` on it, and below
/// it the round of block doubling that reads the entry. Entry `(i, j)`, `j < i`, lies in the
/// lower-left `s x s` block of a `2s x 2s` diagonal block exactly when `s` is the highest bit
/// where `i` and `j` differ, so the code there is that bit's index.
fn chunk_codes(c: usize, device: &Device) -> Tensor<2, Int> {
    let data: Vec<i32> = (0..c * c)
        .map(|n| {
            let (i, j) = (n / c, n % c);
            match i.cmp(&j) {
                std::cmp::Ordering::Less => -2,
                std::cmp::Ordering::Equal => -1,
                std::cmp::Ordering::Greater => (usize::BITS - 1 - (i ^ j).leading_zeros()) as i32,
            }
        })
        .collect();
    Tensor::from_data(TensorData::new(data, [c, c]), device)
}

/// The chunked (parallel) form over `[B, H, T, *]` inputs, chunks of `chunk` tokens, starting
/// from `state`. Equal to [`delta_rule_recurrent`] up to rounding.
pub fn delta_rule_chunked(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    state: Tensor<4>,
    chunk: usize,
) -> (Tensor<4>, Tensor<4>) {
    if q.dtype() != burn::tensor::DType::F32 {
        // The triangular inverse by block doubling loses most of its accuracy in bf16, so the
        // chunk algebra always runs in f32 (training included: the casts are differentiable)
        // and only the results are rounded.
        let dtype = q.dtype();
        let f32 = |x: Tensor<4>| x.cast(FloatDType::F32);
        let f32_3 = |x: Tensor<3>| x.cast(FloatDType::F32);
        let (out, state) =
            delta_rule_chunked(f32(q), f32(k), f32(v), f32_3(g), f32_3(beta), f32(state), chunk);
        return (out.cast(dtype), state.cast(dtype));
    }
    let [b, h, t, dk] = q.dims();
    let dv = v.dims()[3];
    let device = q.device();
    let c = chunk.min(t).max(1);
    let n = t.div_ceil(c);
    let pad = n * c - t;
    // Padding is inert: zero keys and write strengths change nothing, zero log decay keeps the
    // state, and the padded outputs are dropped.
    let q = pad_time(q, pad).reshape([b, h, n, c, dk]);
    let k = pad_time(k, pad).reshape([b, h, n, c, dk]);
    let v = pad_time(v, pad).reshape([b, h, n, c, dv]);
    let beta = pad_time(beta, pad).reshape([b, h, n, c]).unsqueeze_dim::<5>(4);
    // Cumulative log decay inside each chunk: gamma_i = sum_{j <= i} g_j.
    let gamma = pad_time(g, pad).reshape([b, h, n, c]).cumsum(3);
    // decay[i, j] = exp(gamma_i - gamma_j) for j <= i, else 0.
    let codes = chunk_codes(c, &device);
    let mask =
        |m: Tensor<2, burn::tensor::Bool>| m.reshape([1, 1, 1, c, c]).expand([b, h, n, c, c]);
    let future = mask(codes.clone().equal_elem(-2));
    let diff = gamma.clone().unsqueeze_dim::<5>(4) - gamma.clone().unsqueeze_dim::<5>(3);
    let decay = diff.mask_fill(future, f32::NEG_INFINITY).exp();
    // u = (I + A)^-1 (beta v - beta Gamma K S0) with A[i, j] = beta_i decay[i, j] k_i.k_j, j < i.
    let kb = k.clone() * beta.clone();
    let not_below = mask(codes.clone().lower_elem(0));
    let neg_a = (kb.clone().matmul(k.clone().swap_dims(3, 4)) * decay.clone())
        .mask_fill(not_below, 0.0)
        .neg();
    // (I + A)^-1 by block doubling: X_1 = I (the inverse of every 1 x 1 diagonal block), and
    // X_2s = X_s - X_s (A . M_s) X_s, where M_s keeps the lower-left s x s block inside each
    // 2s x 2s diagonal block. Every X_s is the exact inverse of its diagonal blocks, so the
    // values stay as small as the inverse's own. (The power series (I - A)(I + A^2)(I + A^4)..
    // is exact in theory but cancels catastrophically: with near-identical keys, as in a long
    // run of one repeated token, A's powers reach binomial sizes and the chunk turns to NaN.)
    let eye =
        Tensor::<2>::eye(c, &device).cast(FloatDType::from(q.dtype())).reshape([1, 1, 1, c, c]);
    let mut inverse = eye.expand([b, h, n, c, c]);
    let mut round = 0;
    while (1 << round) < c {
        // A . M_s with s = 2^round, A = -neg_a.
        let off = mask(codes.clone().not_equal_elem(round));
        let a_off = neg_a.clone().neg().mask_fill(off, 0.0);
        inverse = inverse.clone() - inverse.clone().matmul(a_off).matmul(inverse);
        round += 1;
    }
    let gamma_exp = gamma.clone().exp().unsqueeze_dim::<5>(4);
    let values = inverse.clone().matmul(v * beta);
    let w = inverse.matmul(kb * gamma_exp.clone());
    let qk = q.clone().matmul(k.clone().swap_dims(3, 4)) * decay;
    let qg = q * gamma_exp;
    let last = gamma.clone().narrow(3, c - 1, 1);
    let k_out = k * (last.clone() - gamma).exp().unsqueeze_dim::<5>(4);
    let carry = last.exp();

    #[cfg(feature = "cuda")]
    if crate::fused::active(&device) {
        // The chunk-to-chunk recurrence in one kernel instead of a few launches per chunk.
        let rows = |x: Tensor<5>| {
            let [_, _, _, c, w] = x.dims();
            x.reshape([b * h, n * c, w])
        };
        let (out, state) = crate::kernels::delta_scan(
            rows(values),
            rows(w),
            rows(qk),
            rows(qg),
            rows(k_out),
            carry.reshape([b * h, n]),
            state.reshape([b * h, dk, dv]),
        );
        let out = out.reshape([b, h, n * c, dv]);
        let out = if pad > 0 { out.narrow(2, 0, t) } else { out };
        return (out, state.reshape([b, h, dk, dv]));
    }

    let (out, state) = delta_chunk_scan(values, w, qk, qg, k_out, carry, state);
    let out = if pad > 0 { out.narrow(2, 0, t) } else { out };
    (out, state)
}

/// The chunk-to-chunk part of [`delta_rule_chunked`] over `[B, H, N, C, *]` chunk tensors
/// (`values` `[.., dv]`; `w`, `qg`, `k_out` `[.., dk]`; `qk` `[.., C]`), the per-chunk state decay
/// `carry` `[B, H, N, 1]` and the initial `state` `[B, H, dk, dv]`: per chunk `i`
///
/// ```text
/// fresh = values_i - w_i S
/// out_i = qg_i S + qk_i fresh
/// S     = carry_i S + k_out_i^T fresh
/// ```
///
/// Returns the outputs `[B, H, N C, dv]` and the final state. On CUDA with the fused kernels on
/// (training included) the states come from one trainable scan kernel
/// ([`crate::kernels::delta_states`], with `S_{i+1} = (carry_i I - k_out_i^T w_i) S_i +
/// k_out_i^T values_i`) and the rest is chunk-parallel products; elsewhere it is
/// [`delta_chunk_scan_eager`].
pub fn delta_chunk_scan(
    values: Tensor<5>,
    w: Tensor<5>,
    qk: Tensor<5>,
    qg: Tensor<5>,
    k_out: Tensor<5>,
    carry: Tensor<4>,
    state: Tensor<4>,
) -> (Tensor<4>, Tensor<4>) {
    #[cfg(feature = "cuda")]
    if crate::fused::trainable_active(&state.device()) {
        let [b, h, n, c, dk] = w.dims();
        let dv = values.dims()[4];
        let device = state.device();
        let kt = k_out.swap_dims(3, 4);
        let eye = Tensor::<2>::eye(dk, &device)
            .cast(FloatDType::from(w.dtype()))
            .reshape([1, 1, 1, dk, dk]);
        let a = eye * carry.unsqueeze_dim::<5>(4) - kt.clone().matmul(w.clone());
        let input = kt.matmul(values.clone());
        let states = crate::kernels::delta_states(
            a.reshape([b * h, n, dk, dk]),
            input.reshape([b * h, n, dk, dv]),
            state.reshape([b * h, dk, dv]),
        )
        .reshape([b, h, n + 1, dk, dv]);
        let prev = states.clone().narrow(2, 0, n);
        let last = states.narrow(2, n, 1).reshape([b, h, dk, dv]);
        let fresh = values - w.matmul(prev.clone());
        let out = qg.matmul(prev) + qk.matmul(fresh);
        return (out.reshape([b, h, n * c, dv]), last);
    }
    delta_chunk_scan_eager(values, w, qk, qg, k_out, carry, state)
}

/// [`delta_chunk_scan`] as a loop over the chunks, a few small ops each: the reference.
pub fn delta_chunk_scan_eager(
    values: Tensor<5>,
    w: Tensor<5>,
    qk: Tensor<5>,
    qg: Tensor<5>,
    k_out: Tensor<5>,
    carry: Tensor<4>,
    state: Tensor<4>,
) -> (Tensor<4>, Tensor<4>) {
    let [b, h, n, _, _] = values.dims();
    let take = |x: &Tensor<5>, i: usize| {
        let [_, _, _, rows, cols] = x.dims();
        x.clone().narrow(2, i, 1).reshape([b, h, rows, cols])
    };
    let mut state = state;
    let mut outs = Vec::with_capacity(n);
    for i in 0..n {
        let fresh = take(&values, i) - take(&w, i).matmul(state.clone());
        outs.push(take(&qg, i).matmul(state.clone()) + take(&qk, i).matmul(fresh.clone()));
        let keep = carry.clone().narrow(2, i, 1).reshape([b, h, 1, 1]);
        state = state * keep + take(&k_out, i).swap_dims(2, 3).matmul(fresh);
    }
    (Tensor::cat(outs, 2), state)
}

/// Decode state of one DeltaNet layer: the memory and the convolution's last inputs.
pub struct DeltaCache {
    state: Tensor<4>,
    conv: Tensor<3>,
    length: usize,
    itemsize: usize,
}

impl DeltaCache {
    fn new(state: [usize; 4], conv: [usize; 3], device: &Device) -> Self {
        let state = Tensor::zeros(state, device);
        let itemsize = state.dtype().size();
        Self { state, conv: Tensor::zeros(conv, device), length: 0, itemsize }
    }

    /// Next absolute position.
    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Advances the position by `t` (a replayed graph updated the state).
    #[cfg(feature = "cuda")]
    pub(crate) fn advance(&mut self, t: usize) {
        self.length += t;
    }

    /// Copies of the state and convolution history, to put back with [`Self::restore`].
    pub fn snapshot(&self) -> (Tensor<4>, Tensor<3>, usize) {
        (crate::cache::copy_of(&self.state), crate::cache::copy_of(&self.conv), self.length)
    }

    /// Puts a [`Self::snapshot`] back (into the state's own buffers on CUDA, where a captured
    /// graph keeps reading them).
    pub fn restore(&mut self, snapshot: (Tensor<4>, Tensor<3>, usize)) {
        self.set(snapshot.0, snapshot.1);
        self.length = snapshot.2;
    }

    /// Replaces the state and convolution history: written into the existing buffers on CUDA
    /// with the fused kernels on, so that graphs captured against them stay valid.
    fn set(&mut self, state: Tensor<4>, conv: Tensor<3>) {
        crate::cache::store(&mut self.state, state);
        crate::cache::store(&mut self.conv, conv);
    }

    /// Makes this state a copy of `src` (same shape), in the existing buffers on CUDA.
    pub fn copy_from(&mut self, src: &DeltaCache) {
        self.set(src.state.clone(), src.conv.clone());
        self.length = src.length;
    }

    /// Back to the empty state, in the existing buffers on CUDA (see [`Self::set`]).
    pub fn reset(&mut self) {
        let device = self.state.device();
        let (state, conv) = (self.state.dims(), self.conv.dims());
        self.set(Tensor::zeros(state, &device), Tensor::zeros(conv, &device));
        self.length = 0;
    }

    pub fn nbytes(&self) -> usize {
        let count = |dims: &[usize]| dims.iter().product::<usize>();
        (count(&self.state.dims()) + count(&self.conv.dims())) * self.itemsize
    }
}

/// Shape of a gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct DeltaSpec {
    pub d: usize,
    pub head_dim: usize,
    pub conv: usize,
    pub chunk: usize,
    pub eps: f64,
}

impl DeltaSpec {
    pub fn heads(&self) -> usize {
        assert!(
            self.d.is_multiple_of(self.head_dim),
            "DeltaNet width {} is not a multiple of dn_head_dim {}",
            self.d,
            self.head_dim
        );
        self.d / self.head_dim
    }

    /// Channels of the short convolution: q, k and v.
    pub fn conv_channels(&self) -> usize {
        3 * self.heads() * self.head_dim
    }

    /// Bytes of one layer's decode state.
    pub fn cache_bytes(&self, itemsize: usize, batch: usize) -> usize {
        let h = self.heads();
        batch
            * (h * self.head_dim * self.head_dim + (self.conv - 1) * self.conv_channels())
            * itemsize
    }
}

/// Gated DeltaNet layer: input projection, short causal convolution with SiLU, L2-normalised
/// queries and keys (the DeltaNet form of QK-norm), the gated delta rule, then a per-head
/// RMSNorm, a sigmoid output gate and the output projection.
#[derive(Module, Debug)]
pub struct GatedDeltaNet {
    /// `[q | k | v | gate | a | b]`: q, k, v and gate are `heads * head_dim` wide, a and b
    /// (decay and write-strength logits) one per head.
    proj: Linear,
    /// Depthwise causal convolution weights `[conv, channels]`; the last row multiplies the
    /// current token.
    conv: Param<Tensor<2>>,
    /// Decay rate per head (Mamba-2 style): `g = -exp(a_log) * softplus(a + dt_bias)`.
    a_log: Param<Tensor<1>>,
    dt_bias: Param<Tensor<1>>,
    norm: RmsNorm,
    o: Linear,
    heads: usize,
    head_dim: usize,
    conv_size: usize,
    chunk: usize,
}

impl GatedDeltaNet {
    pub fn new(spec: &DeltaSpec, device: &Device) -> Self {
        assert!(spec.conv >= 2, "the short convolution needs a width of at least 2");
        let (h, hd) = (spec.heads(), spec.head_dim);
        let channels = spec.conv_channels();
        // Decay rates spread over [1, 16] and time steps over [0.001, 0.1] across heads, as the
        // Mamba-2 / Gated DeltaNet initialisations draw them, but deterministic.
        let spread = |i: usize| if h > 1 { i as f64 / (h - 1) as f64 } else { 0.0 };
        let a_log: Vec<f32> = (0..h).map(|i| (1.0 + 15.0 * spread(i)).ln() as f32).collect();
        let dt_bias: Vec<f32> = (0..h)
            .map(|i| {
                let dt = (0.001f64.ln() + spread(i) * (0.1f64.ln() - 0.001f64.ln())).exp();
                (dt + (-(-dt).exp_m1()).ln()) as f32 // inverse softplus
            })
            .collect();
        let bound = 1.0 / (spec.conv as f64).sqrt();
        Self {
            proj: linear(spec.d, 4 * h * hd + 2 * h, device),
            conv: Initializer::Uniform { min: -bound, max: bound }
                .init([spec.conv, channels], device),
            a_log: Param::from_tensor(Tensor::from_data(TensorData::new(a_log, [h]), device)),
            dt_bias: Param::from_tensor(Tensor::from_data(TensorData::new(dt_bias, [h]), device)),
            norm: rms_norm(hd, spec.eps, device),
            o: linear(h * hd, spec.d, device),
            heads: h,
            head_dim: hd,
            conv_size: spec.conv,
            chunk: spec.chunk,
        }
    }

    pub fn make_cache(&self, batch: usize, device: &Device) -> DeltaCache {
        let (h, hd) = (self.heads, self.head_dim);
        DeltaCache::new([batch, h, hd, hd], [batch, self.conv_size - 1, 3 * h * hd], device)
    }

    /// Causal depthwise convolution of `x` `[B, T, C]` continuing from the previous inputs
    /// `prev` `[B, conv - 1, C]`; returns the output and the new previous inputs.
    fn short_conv(&self, x: Tensor<3>, prev: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let t = x.dims()[1];
        let width = self.conv_size;
        let padded = Tensor::cat(vec![prev, x], 1);
        let w = self.conv.val().unsqueeze_dim::<3>(0); // [1, conv, C]
        let out = if t == 1 {
            (padded.clone() * w).sum_dim(1)
        } else {
            (0..width)
                .map(|j| padded.clone().narrow(1, j, t) * w.clone().narrow(1, j, 1))
                .reduce(|a, b| a + b)
                .expect("conv width >= 2")
        };
        (out, padded.narrow(1, t, width - 1))
    }

    /// `x` `[B, T, d]`. With a cache the layer continues from its state (one-token steps use
    /// the recurrent form) and updates it. On CUDA with the fused kernels on, cached runs of up
    /// to a chunk take [`crate::kernels::delta_step`] instead.
    pub fn forward(&self, x: Tensor<3>, cache: Option<&mut DeltaCache>) -> Tensor<3> {
        self.forward_projected(self.proj.forward(x), cache)
    }

    /// The input projection, which [`Self::forward_projected`] expects applied (a caller may
    /// fuse the pre-norm into it, [`crate::mlp_fused::norm_linear`]).
    pub(crate) fn input_projection(&self) -> &Linear {
        &self.proj
    }

    /// [`Self::forward`] from the input projection `p` `[B, T, W]`.
    pub(crate) fn forward_projected(
        &self,
        p: Tensor<3>,
        cache: Option<&mut DeltaCache>,
    ) -> Tensor<3> {
        self.project_out(self.core_projected(p, cache))
    }

    /// The output projection of [`Self::core_projected`]'s result.
    pub(crate) fn project_out(&self, out: crate::layers::MixOut) -> Tensor<3> {
        out.project(&self.o)
    }

    /// [`Self::forward_projected`] up to the output projection.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    pub(crate) fn core_projected(
        &self,
        p: Tensor<3>,
        mut cache: Option<&mut DeltaCache>,
    ) -> crate::layers::MixOut {
        #[cfg(feature = "cuda")]
        if let Some(c) = cache.as_deref_mut()
            && p.dims()[1] <= self.chunk
            && crate::fused::active(&p.device())
        {
            return self.core_fused(p, c);
        }
        let [b, t, _] = p.dims();
        let (h, hd) = (self.heads, self.head_dim);
        let device = p.device();
        let mixed = p.clone().narrow(2, 0, 3 * h * hd);
        let gate = p.clone().narrow(2, 3 * h * hd, h * hd);
        let a = p.clone().narrow(2, 4 * h * hd, h);
        let write = p.narrow(2, 4 * h * hd + h, h);
        let (prev, state) = match &cache {
            Some(c) => (c.conv.clone(), c.state.clone()),
            None => (
                Tensor::zeros([b, self.conv_size - 1, 3 * h * hd], &device),
                Tensor::zeros([b, h, hd, hd], &device),
            ),
        };
        let (mixed, conv_state) = self.short_conv(mixed, prev);
        let mixed = silu(mixed);
        let heads = |x: Tensor<3>| x.reshape([b, t, h, hd]).swap_dims(1, 2);
        let q = l2_normalize(heads(mixed.clone().narrow(2, 0, h * hd)))
            .mul_scalar(1.0 / (hd as f64).sqrt());
        let k = l2_normalize(heads(mixed.clone().narrow(2, h * hd, h * hd)));
        let v = heads(mixed.narrow(2, 2 * h * hd, h * hd));
        let beta = sigmoid(write).swap_dims(1, 2);
        let rate = self.a_log.val().exp().reshape([1, 1, h]);
        let g =
            (softplus(a + self.dt_bias.val().reshape([1, 1, h]), 1.0) * rate).neg().swap_dims(1, 2);
        #[cfg(feature = "cuda")]
        if cache.is_none() && t > 1 && crate::fused::delta_recompute_active(&device) {
            // Training from a zero state: the chunk algebra is recomputed in the backward pass
            // instead of kept (several hundred MB a layer at 4k tokens).
            let out = crate::kernels::delta_rule_recompute(q, k, v, g, beta, self.chunk);
            let out = self.norm.forward(out).swap_dims(1, 2).reshape([b, t, h * hd]);
            return crate::layers::MixOut { x: out, gate: Some(sigmoid(gate)) };
        }
        let (out, state) = if t == 1 {
            delta_rule_step(q, k, v, g, beta, state)
        } else {
            delta_rule_chunked(q, k, v, g, beta, state, self.chunk)
        };
        if let Some(cache) = cache {
            cache.set(state, conv_state);
            cache.length += t;
        }
        let out = self.norm.forward(out).swap_dims(1, 2).reshape([b, t, h * hd]);
        crate::layers::MixOut { x: out, gate: Some(sigmoid(gate)) }
    }

    /// The cached path of [`Self::forward`] as one fused kernel between the two projections:
    /// decode steps and short runs (up to a chunk), token by token.
    #[cfg(feature = "cuda")]
    fn core_fused(&self, p: Tensor<3>, cache: &mut DeltaCache) -> crate::layers::MixOut {
        let t = p.dims()[1];
        // The kernel updates the cache in place, so it must own packed buffers (a reference
        // prefill leaves views and pitched rows); after the first step this is a no-op.
        cache.state = crate::kernels::packed(cache.state.clone());
        cache.conv = crate::kernels::packed(cache.conv.clone());
        let out = crate::kernels::delta_step(
            p,
            self.conv.val(),
            &cache.conv,
            &cache.state,
            self.a_log.val(),
            self.dt_bias.val(),
            self.norm.gamma.val(),
            self.heads,
            self.norm.epsilon,
        );
        cache.length += t;
        // The kernel has applied the gate.
        crate::layers::MixOut { x: out, gate: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Distribution};

    fn max_abs<const D: usize>(t: Tensor<D>) -> f32 {
        t.abs().max().into_scalar()
    }

    /// bf16 inputs run the chunk algebra in f32: the result is the f32 result on the same
    /// (rounded) inputs, rounded once. Near-identical keys and strong writes make `I + A` badly
    /// conditioned, where a bf16 block-doubling inverse goes far off.
    #[test]
    fn bf16_inputs_match_the_f32_chunk_algebra() {
        let device = Device::flex();
        device.seed(11);
        let (b, h, t, dk, dv, chunk) = (1, 2, 70, 16, 8, 64);
        let normal = Distribution::Normal(0.0, 1.0);
        let base = Tensor::<4>::random([b, h, 1, dk], normal, &device).expand([b, h, t, dk]);
        let k =
            l2_normalize(base + Tensor::random([b, h, t, dk], normal, &device).mul_scalar(0.02));
        let q = l2_normalize(Tensor::random([b, h, t, dk], normal, &device));
        let v = Tensor::<4>::random([b, h, t, dv], normal, &device);
        let g = Tensor::<3>::random([b, h, t], Distribution::Uniform(-0.05, 0.0), &device);
        let beta = sigmoid(Tensor::<3>::random([b, h, t], normal, &device).add_scalar(3.0));
        let s0 = Tensor::<4>::random([b, h, dk, dv], normal, &device);
        let bf = |x: Tensor<4>| x.cast(FloatDType::BF16);
        let bf3 = |x: Tensor<3>| x.cast(FloatDType::BF16);
        let (q, k, v, g, beta, s0) = (bf(q), bf(k), bf(v), bf3(g), bf3(beta), bf(s0));
        assert_eq!(q.dtype(), DType::BF16);
        let (out, state) = delta_rule_chunked(
            q.clone(),
            k.clone(),
            v.clone(),
            g.clone(),
            beta.clone(),
            s0.clone(),
            chunk,
        );
        assert_eq!(out.dtype(), DType::BF16);
        let f = |x: Tensor<4>| x.cast(FloatDType::F32);
        let f3 = |x: Tensor<3>| x.cast(FloatDType::F32);
        let (want_out, want_state) =
            delta_rule_chunked(f(q), f(k), f(v), f3(g), f3(beta), f(s0), chunk);
        let out_err = max_abs(f(out) - want_out.clone()) / max_abs(want_out).max(1.0);
        let state_err = max_abs(f(state) - want_state.clone()) / max_abs(want_state).max(1.0);
        // One bf16 rounding of the results (a bf16 inverse lands near 1e-2).
        assert!(out_err < 5e-3, "output: relative error {out_err}");
        assert!(state_err < 5e-3, "state: relative error {state_err}");
    }
}
