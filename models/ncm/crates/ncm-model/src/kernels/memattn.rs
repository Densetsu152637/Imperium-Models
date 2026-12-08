//! Memory-efficient attention of the hybrid's training pass over its memory (flash-attention
//! style): the scores are never kept. The forward writes each row's output and the log-sum-exp
//! of its scores; the backward recomputes the scores tile by tile.
//!
//! Layout. `q` `[B, KVH, R, d]` holds a KV head's query rows, its `G` query heads folded in:
//! row `r = g * nq + i`, `i = blk * qp + t` (block `blk` of `nb`, its `qp` rows). The queries
//! are pre-scaled (the softmax scale folded into `q`). Two key sources share one softmax:
//!
//! * the sequence: `sk`, `sv` `[B, KVH, N, d]`; block `blk`'s rows see keys `win[2 blk] ..
//!   win[2 blk + 1]` (a contiguous window, possibly empty);
//! * the block entries: `ek`, `ev` `[B, KVH, nb E, d]`; block `blk`'s rows see entries
//!   `blk E .. (blk + 1) E`, plus the additive `bias` `[Bb, nb E]` (`Bb` 1 or B; `-inf` hides).
//!
//! Every input is read through its strides; the outputs are contiguous.

use burn_cubecl::cubecl;
use cubecl::prelude::*;

/// Units per cube.
pub(crate) const CUBE: usize = 256;
/// Query rows per tile.
pub(crate) const TQ: usize = 16;
/// Keys per tile.
pub(crate) const TK: usize = 32;

/// A score that stands for a hidden key.
const HIDDEN: f32 = -3.0e38;

/// The key range of `blk`'s rows in source `src` (0: the sequence window, 1: its entries),
/// clamped to the `limit` keys the source tensor holds: a window from device memory that points
/// past it reads nothing instead of addressing outside the tensor.
#[cube]
fn key_range(win: &Tensor<i32>, blk: usize, e: usize, src: u32, limit: usize) -> (usize, usize) {
    let seq = src == 0u32;
    let lo = select(seq, usize::cast_from(win[2 * blk]), blk * e);
    let hi = select(seq, usize::cast_from(win[2 * blk + 1]), blk * e + e);
    let hi = select(hi < limit, hi, limit);
    let lo = select(lo < hi, lo, hi);
    (lo, hi)
}

/// The forward: one cube per (batch row, KV head, query head of the group, block, tile of `TQ`
/// rows). Writes `out` `[B, KVH, R, d]` and `lse` `[B KVH R]` (f32; `3e38` for a row that
/// sees nothing, so the backward's weights are 0 there).
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mem_attn_fwd_kernel<F: Float>(
    q: &Tensor<F>,
    sk: &Tensor<F>,
    sv: &Tensor<F>,
    ek: &Tensor<F>,
    ev: &Tensor<F>,
    bias: &Tensor<F>,
    win: &Tensor<i32>,
    out: &mut Tensor<F>,
    lse: &mut Tensor<f32>,
    kv_heads: usize,
    groups: usize,
    nb: usize,
    qp: usize,
    e: usize,
    #[comptime] d: usize,
    #[define(F)] _dtype: ElemType,
) {
    let tiles = qp.div_ceil(TQ);
    let cube = CUBE_POS_X as usize;
    let tt = cube % tiles;
    let rest = cube / tiles;
    let blk = rest % nb;
    let rest = rest / nb;
    let g = rest % groups;
    let bk = rest / groups;
    let b = bk / kv_heads;
    let kh = bk % kv_heads;
    let nq = nb * qp;
    let rows = groups * nq;
    let row0 = g * nq + blk * qp + tt * TQ;
    let first = tt * TQ;
    let nrows = select(qp - first < TQ, qp - first, TQ);
    let tid = UNIT_POS as usize;

    let mut qs = Shared::<[f32]>::new_slice(TQ * d);
    let mut ks = Shared::<[f32]>::new_slice(TK * d);
    let mut vs = Shared::<[f32]>::new_slice(TK * d);
    let mut sc = Shared::<[f32]>::new_slice(TQ * TK);
    let mut m = Shared::<[f32]>::new_slice(TQ);
    let mut l = Shared::<[f32]>::new_slice(TQ);
    let mut al = Shared::<[f32]>::new_slice(TQ);

    let mut i = tid;
    while i < TQ * d {
        let u = i / d;
        let c = i % d;
        let mut v = f32::new(0.0f32);
        if u < nrows {
            let at =
                b * q.stride(0) + kh * q.stride(1) + (row0 + u) * q.stride(2) + c * q.stride(3);
            v = f32::cast_from(q[at]);
        }
        qs[i] = v;
        i += CUBE;
    }
    if tid < TQ {
        m[tid] = HIDDEN;
        l[tid] = 0.0;
    }
    let own = comptime!(TQ * d / CUBE);
    let mut acc = Array::<f32>::new(own);
    #[unroll]
    for k in 0..own {
        acc[k] = 0.0;
    }
    let bb = select(bias.shape(0) > 1, b, 0) * bias.stride(0);
    sync_cube();

    for src in 0..2u32 {
        let limit = select(src == 0u32, sk.shape(2), ek.shape(2));
        let (lo, hi) = key_range(win, blk, e, src, limit);
        let mut s0 = lo;
        while s0 < hi {
            let kn = select(hi - s0 < TK, hi - s0, TK);
            let mut i = tid;
            while i < TK * d {
                let j = i / d;
                let c = i % d;
                let mut kx = f32::new(0.0f32);
                let mut vx = f32::new(0.0f32);
                if j < kn {
                    if src == 0u32 {
                        let at = b * sk.stride(0) + kh * sk.stride(1) + (s0 + j) * sk.stride(2);
                        kx = f32::cast_from(sk[at + c * sk.stride(3)]);
                        let at = b * sv.stride(0) + kh * sv.stride(1) + (s0 + j) * sv.stride(2);
                        vx = f32::cast_from(sv[at + c * sv.stride(3)]);
                    } else {
                        let at = b * ek.stride(0) + kh * ek.stride(1) + (s0 + j) * ek.stride(2);
                        kx = f32::cast_from(ek[at + c * ek.stride(3)]);
                        let at = b * ev.stride(0) + kh * ev.stride(1) + (s0 + j) * ev.stride(2);
                        vx = f32::cast_from(ev[at + c * ev.stride(3)]);
                    }
                }
                ks[i] = kx;
                vs[i] = vx;
                i += CUBE;
            }
            sync_cube();
            let mut i = tid;
            while i < TQ * TK {
                let u = i / TK;
                let j = i % TK;
                let mut s = f32::new(HIDDEN);
                if u < nrows && j < kn {
                    let mut dot = f32::new(0.0f32);
                    #[unroll]
                    for c in 0..d {
                        dot += qs[u * d + c] * ks[j * d + c];
                    }
                    if src == 1u32 {
                        dot += f32::cast_from(bias[bb + (s0 + j) * bias.stride(1)]);
                    }
                    s = select(dot > -1.0e38f32, dot, HIDDEN);
                }
                sc[i] = s;
                i += CUBE;
            }
            sync_cube();
            if tid < TQ {
                let u = tid;
                let mut mx = m[u];
                for j in 0..TK {
                    mx = f32::max(mx, sc[u * TK + j]);
                }
                let mut sum = f32::new(0.0f32);
                for j in 0..TK {
                    let s = sc[u * TK + j];
                    let p = select(s > -1.0e38f32, f32::exp(s - mx), 0.0f32);
                    sc[u * TK + j] = p;
                    sum += p;
                }
                let a = select(m[u] > -1.0e38f32, f32::exp(m[u] - mx), 0.0f32);
                l[u] = l[u] * a + sum;
                m[u] = mx;
                al[u] = a;
            }
            sync_cube();
            #[unroll]
            for k in 0..own {
                let i = tid + k * CUBE;
                let u = i / d;
                let c = i % d;
                let mut sum = f32::new(0.0f32);
                for j in 0..TK {
                    sum += sc[u * TK + j] * vs[j * d + c];
                }
                acc[k] = acc[k] * al[u] + sum;
            }
            sync_cube();
            s0 += TK;
        }
    }
    #[unroll]
    for k in 0..own {
        let i = tid + k * CUBE;
        let u = i / d;
        let c = i % d;
        if u < nrows {
            let total = l[u];
            let v = select(total > 0.0f32, acc[k] / total, 0.0f32);
            out[(bk * rows + row0 + u) * d + c] = F::cast_from(v);
        }
    }
    if tid < nrows {
        let total = l[tid];
        lse[bk * rows + row0 + tid] =
            select(total > 0.0f32, m[tid] + f32::ln(total), f32::new(3.0e38f32));
    }
}

/// `dd[r] = sum_c dout[r, c] out[r, c]` (f32), one unit per row of `count`.
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
pub(crate) fn mem_attn_rowdot_kernel<F: Float>(
    dout: &Tensor<F>,
    out: &Tensor<F>,
    dd: &mut Tensor<f32>,
    count: usize,
    #[comptime] d: usize,
    #[define(F)] _dtype: ElemType,
) {
    let r = ABSOLUTE_POS;
    if r >= count {
        terminate!();
    }
    let mut sum = f32::new(0.0f32);
    #[unroll]
    for c in 0..d {
        sum += f32::cast_from(dout[r * d + c]) * f32::cast_from(out[r * d + c]);
    }
    dd[r] = sum;
}

/// The query gradient, tiled as the forward: `dq` `[B, KVH, R, d]`. `dout` and `out` are
/// contiguous `[B, KVH, R, d]`; `lse`, `dd` `[B KVH R]`.
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mem_attn_dq_kernel<F: Float>(
    q: &Tensor<F>,
    sk: &Tensor<F>,
    sv: &Tensor<F>,
    ek: &Tensor<F>,
    ev: &Tensor<F>,
    bias: &Tensor<F>,
    win: &Tensor<i32>,
    dout: &Tensor<F>,
    lse: &Tensor<f32>,
    dd: &Tensor<f32>,
    dq: &mut Tensor<F>,
    kv_heads: usize,
    groups: usize,
    nb: usize,
    qp: usize,
    e: usize,
    #[comptime] d: usize,
    #[define(F)] _dtype: ElemType,
) {
    let tiles = qp.div_ceil(TQ);
    let cube = CUBE_POS_X as usize;
    let tt = cube % tiles;
    let rest = cube / tiles;
    let blk = rest % nb;
    let rest = rest / nb;
    let g = rest % groups;
    let bk = rest / groups;
    let b = bk / kv_heads;
    let kh = bk % kv_heads;
    let nq = nb * qp;
    let rows = groups * nq;
    let row0 = g * nq + blk * qp + tt * TQ;
    let first = tt * TQ;
    let nrows = select(qp - first < TQ, qp - first, TQ);
    let tid = UNIT_POS as usize;

    let mut qs = Shared::<[f32]>::new_slice(TQ * d);
    let mut dos = Shared::<[f32]>::new_slice(TQ * d);
    let mut ks = Shared::<[f32]>::new_slice(TK * d);
    let mut vs = Shared::<[f32]>::new_slice(TK * d);
    let mut sc = Shared::<[f32]>::new_slice(TQ * TK);
    let mut ls = Shared::<[f32]>::new_slice(TQ);
    let mut ds = Shared::<[f32]>::new_slice(TQ);

    let mut i = tid;
    while i < TQ * d {
        let u = i / d;
        let c = i % d;
        let mut qv = f32::new(0.0f32);
        let mut dv = f32::new(0.0f32);
        if u < nrows {
            let at =
                b * q.stride(0) + kh * q.stride(1) + (row0 + u) * q.stride(2) + c * q.stride(3);
            qv = f32::cast_from(q[at]);
            dv = f32::cast_from(dout[(bk * rows + row0 + u) * d + c]);
        }
        qs[i] = qv;
        dos[i] = dv;
        i += CUBE;
    }
    if tid < TQ {
        let mut lv = f32::new(3.0e38f32);
        let mut dv = f32::new(0.0f32);
        if tid < nrows {
            lv = lse[bk * rows + row0 + tid];
            dv = dd[bk * rows + row0 + tid];
        }
        ls[tid] = lv;
        ds[tid] = dv;
    }
    let own = comptime!(TQ * d / CUBE);
    let mut acc = Array::<f32>::new(own);
    #[unroll]
    for k in 0..own {
        acc[k] = 0.0;
    }
    let bb = select(bias.shape(0) > 1, b, 0) * bias.stride(0);
    sync_cube();

    for src in 0..2u32 {
        let limit = select(src == 0u32, sk.shape(2), ek.shape(2));
        let (lo, hi) = key_range(win, blk, e, src, limit);
        let mut s0 = lo;
        while s0 < hi {
            let kn = select(hi - s0 < TK, hi - s0, TK);
            let mut i = tid;
            while i < TK * d {
                let j = i / d;
                let c = i % d;
                let mut kx = f32::new(0.0f32);
                let mut vx = f32::new(0.0f32);
                if j < kn {
                    if src == 0u32 {
                        let at = b * sk.stride(0) + kh * sk.stride(1) + (s0 + j) * sk.stride(2);
                        kx = f32::cast_from(sk[at + c * sk.stride(3)]);
                        let at = b * sv.stride(0) + kh * sv.stride(1) + (s0 + j) * sv.stride(2);
                        vx = f32::cast_from(sv[at + c * sv.stride(3)]);
                    } else {
                        let at = b * ek.stride(0) + kh * ek.stride(1) + (s0 + j) * ek.stride(2);
                        kx = f32::cast_from(ek[at + c * ek.stride(3)]);
                        let at = b * ev.stride(0) + kh * ev.stride(1) + (s0 + j) * ev.stride(2);
                        vx = f32::cast_from(ev[at + c * ev.stride(3)]);
                    }
                }
                ks[i] = kx;
                vs[i] = vx;
                i += CUBE;
            }
            sync_cube();
            let mut i = tid;
            while i < TQ * TK {
                let u = i / TK;
                let j = i % TK;
                let mut grad = f32::new(0.0f32);
                if u < nrows && j < kn {
                    let mut dot = f32::new(0.0f32);
                    let mut dp = f32::new(0.0f32);
                    #[unroll]
                    for c in 0..d {
                        dot += qs[u * d + c] * ks[j * d + c];
                        dp += dos[u * d + c] * vs[j * d + c];
                    }
                    if src == 1u32 {
                        dot += f32::cast_from(bias[bb + (s0 + j) * bias.stride(1)]);
                    }
                    let p = select(dot > -1.0e38f32, f32::exp(dot - ls[u]), 0.0f32);
                    grad = p * (dp - ds[u]);
                }
                sc[i] = grad;
                i += CUBE;
            }
            sync_cube();
            #[unroll]
            for k in 0..own {
                let i = tid + k * CUBE;
                let u = i / d;
                let c = i % d;
                let mut sum = f32::new(0.0f32);
                for j in 0..TK {
                    sum += sc[u * TK + j] * ks[j * d + c];
                }
                acc[k] += sum;
            }
            sync_cube();
            s0 += TK;
        }
    }
    #[unroll]
    for k in 0..own {
        let i = tid + k * CUBE;
        let u = i / d;
        let c = i % d;
        if u < nrows {
            dq[(bk * rows + row0 + u) * d + c] = F::cast_from(acc[k]);
        }
    }
}

/// The key and value gradients of one source (`src` 0: the sequence, 1: the entries): one cube
/// per (batch row, KV head, tile of `TK` keys), looping over the row tiles that see the tile.
/// Writes `dk`, `dv` `[B, KVH, S, d]` (contiguous, S the source's keys).
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mem_attn_dkv_kernel<F: Float>(
    q: &Tensor<F>,
    k: &Tensor<F>,
    v: &Tensor<F>,
    bias: &Tensor<F>,
    win: &Tensor<i32>,
    dout: &Tensor<F>,
    lse: &Tensor<f32>,
    dd: &Tensor<f32>,
    dk: &mut Tensor<F>,
    dv: &mut Tensor<F>,
    kv_heads: usize,
    groups: usize,
    nb: usize,
    qp: usize,
    e: usize,
    keys: usize,
    src: u32,
    #[comptime] d: usize,
    #[define(F)] _dtype: ElemType,
) {
    let ktiles = keys.div_ceil(TK);
    let cube = CUBE_POS_X as usize;
    let kt = cube % ktiles;
    let bk = cube / ktiles;
    let b = bk / kv_heads;
    let kh = bk % kv_heads;
    let nq = nb * qp;
    let rows = groups * nq;
    let j0 = kt * TK;
    let kn = select(keys - j0 < TK, keys - j0, TK);
    let tid = UNIT_POS as usize;

    let mut ks = Shared::<[f32]>::new_slice(TK * d);
    let mut vs = Shared::<[f32]>::new_slice(TK * d);
    let mut qs = Shared::<[f32]>::new_slice(TQ * d);
    let mut dos = Shared::<[f32]>::new_slice(TQ * d);
    let mut sp = Shared::<[f32]>::new_slice(TQ * TK);
    let mut sd = Shared::<[f32]>::new_slice(TQ * TK);
    let mut ls = Shared::<[f32]>::new_slice(TQ);
    let mut ds = Shared::<[f32]>::new_slice(TQ);
    let mut bs = Shared::<[f32]>::new_slice(TK);

    let bb = select(bias.shape(0) > 1, b, 0) * bias.stride(0);
    let mut i = tid;
    while i < TK * d {
        let j = i / d;
        let c = i % d;
        let mut kx = f32::new(0.0f32);
        let mut vx = f32::new(0.0f32);
        if j < kn {
            let at = b * k.stride(0) + kh * k.stride(1) + (j0 + j) * k.stride(2);
            kx = f32::cast_from(k[at + c * k.stride(3)]);
            let at = b * v.stride(0) + kh * v.stride(1) + (j0 + j) * v.stride(2);
            vx = f32::cast_from(v[at + c * v.stride(3)]);
        }
        ks[i] = kx;
        vs[i] = vx;
        i += CUBE;
    }
    if tid < TK {
        let mut bv = f32::new(0.0f32);
        if src == 1u32 && tid < kn {
            bv = f32::cast_from(bias[bb + (j0 + tid) * bias.stride(1)]);
        }
        bs[tid] = bv;
    }
    let own = comptime!(TK * d / CUBE);
    let mut acc_k = Array::<f32>::new(own);
    let mut acc_v = Array::<f32>::new(own);
    #[unroll]
    for x in 0..own {
        acc_k[x] = 0.0;
        acc_v[x] = 0.0;
    }
    sync_cube();

    // The blocks whose rows can see this tile.
    let entries = src == 1u32;
    let blk_lo = select(entries, j0 / e, 0usize);
    let blk_hi = select(entries, (j0 + kn - 1) / e + 1, nb);
    let tiles = qp.div_ceil(TQ);
    for blk in blk_lo..blk_hi {
        let (lo, hi) = key_range(win, blk, e, src, k.shape(2));
        if lo < j0 + kn && hi > j0 {
            for g in 0..groups {
                for tt in 0..tiles {
                    let row0 = g * nq + blk * qp + tt * TQ;
                    let first = tt * TQ;
                    let nrows = select(qp - first < TQ, qp - first, TQ);
                    let mut i = tid;
                    while i < TQ * d {
                        let u = i / d;
                        let c = i % d;
                        let mut qv = f32::new(0.0f32);
                        let mut dv = f32::new(0.0f32);
                        if u < nrows {
                            let at = b * q.stride(0)
                                + kh * q.stride(1)
                                + (row0 + u) * q.stride(2)
                                + c * q.stride(3);
                            qv = f32::cast_from(q[at]);
                            dv = f32::cast_from(dout[(bk * rows + row0 + u) * d + c]);
                        }
                        qs[i] = qv;
                        dos[i] = dv;
                        i += CUBE;
                    }
                    if tid < TQ {
                        let mut lv = f32::new(3.0e38f32);
                        let mut dv = f32::new(0.0f32);
                        if tid < nrows {
                            lv = lse[bk * rows + row0 + tid];
                            dv = dd[bk * rows + row0 + tid];
                        }
                        ls[tid] = lv;
                        ds[tid] = dv;
                    }
                    sync_cube();
                    let mut i = tid;
                    while i < TQ * TK {
                        let u = i / TK;
                        let jj = i % TK;
                        let j = j0 + jj;
                        let mut p = f32::new(0.0f32);
                        let mut grad = f32::new(0.0f32);
                        if u < nrows && jj < kn && j >= lo && j < hi {
                            let mut dot = bs[jj];
                            let mut dp = f32::new(0.0f32);
                            #[unroll]
                            for c in 0..d {
                                dot += qs[u * d + c] * ks[jj * d + c];
                                dp += dos[u * d + c] * vs[jj * d + c];
                            }
                            p = select(dot > -1.0e38f32, f32::exp(dot - ls[u]), 0.0f32);
                            grad = p * (dp - ds[u]);
                        }
                        sp[i] = p;
                        sd[i] = grad;
                        i += CUBE;
                    }
                    sync_cube();
                    #[unroll]
                    for x in 0..own {
                        let i = tid + x * CUBE;
                        let jj = i / d;
                        let c = i % d;
                        let mut sv_ = f32::new(0.0f32);
                        let mut sk_ = f32::new(0.0f32);
                        for u in 0..TQ {
                            sv_ += sp[u * TK + jj] * dos[u * d + c];
                            sk_ += sd[u * TK + jj] * qs[u * d + c];
                        }
                        acc_v[x] += sv_;
                        acc_k[x] += sk_;
                    }
                    sync_cube();
                }
            }
        }
    }
    #[unroll]
    for x in 0..own {
        let i = tid + x * CUBE;
        let jj = i / d;
        let c = i % d;
        if jj < kn {
            dk[(bk * keys + j0 + jj) * d + c] = F::cast_from(acc_k[x]);
            dv[(bk * keys + j0 + jj) * d + c] = F::cast_from(acc_v[x]);
        }
    }
}
