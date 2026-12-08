//! Memory-efficient masked attention for training (flash-attention style): neither the scores
//! nor the mask are ever materialised. The forward writes each row's output and the
//! log-sum-exp of its scores; the backward recomputes the scores tile by tile (as
//! [`super::memattn`] does for the hybrid's memory).
//!
//! Layout. `q` `[B, KVH, R, dq]` holds a KV head's query rows, its `G` query heads folded in:
//! row `r = g * T + i` is query `i` (position `start + i`) of head `g` of the group. `k`
//! `[B, KVH, S, dq]` and `v` `[B, KVH, S, dv]`, key `j` at position `j`. The softmax scale is
//! applied in the kernels (`scale`).
//!
//! The mask, computed per (query, key) from a few integers and never stored: key `j` is
//! visible to query `i` (position `p = start + i`, age `p - j`) when
//!
//! * it is not in the future (`j <= p`);
//! * with a window `w > 0`, it is in the window (`age < w`);
//! * with a selection (`has_sel`), it is recent (`age < local`) or its block `j / block` is
//!   selected for the query: `sel[b, i, j / block] != 0` (`sel` `[B, T, nb]`, i32).
//!
//! Every input is read through its strides; the outputs are contiguous. Shared tiles are f32
//! with padded rows (`d + 1`), so a warp's lanes reading different keys hit different banks.

use burn_cubecl::cubecl;
use cubecl::prelude::*;

/// Units per cube.
pub(crate) const CUBE: usize = 256;
/// Query rows per tile.
pub(crate) const TQ: usize = 16;
/// Keys per tile. `TQ * TK == CUBE`: one (row, key) pair per unit.
pub(crate) const TK: usize = 16;
/// Row stride of a score tile.
const SK: usize = TK + 1;

/// A score that stands for a hidden key.
const HIDDEN: f32 = -3.0e38;

/// Whether key `j` is visible to query `i` of batch row `b` (see the module docs).
#[cube]
#[allow(clippy::too_many_arguments)]
fn visible(
    sel: &Tensor<i32>,
    b: usize,
    i: usize,
    j: usize,
    start: usize,
    window: usize,
    local: usize,
    block: usize,
    has_sel: u32,
) -> bool {
    let p = start + i;
    let mut ok = j <= p;
    if ok {
        let age = p - j;
        if window > 0 && age >= window {
            ok = false;
        }
        if ok && has_sel == 1u32 && age >= local {
            let at = b * sel.stride(0) + i * sel.stride(1) + (j / block) * sel.stride(2);
            ok = sel[at] != 0;
        }
    }
    ok
}

/// The keys a tile of query rows `i0 .. i0 + n` may see: `lo .. hi`.
#[cube]
fn key_span(i0: usize, n: usize, keys: usize, start: usize, window: usize) -> (usize, usize) {
    let p0 = start + i0;
    let p1 = p0 + n - 1;
    let hi = select(p1 + 1 < keys, p1 + 1, keys);
    let lo = select(window > 0 && p0 + 1 > window, p0 + 1 - window, 0usize);
    (lo, hi)
}

/// Fills `vis` (`TQ * TK`, 1.0 visible / 0.0 hidden) for rows `i0 ..` (`nrows` of them) and
/// keys `s0 ..` (`kn`), one pair per unit, and returns whether any pair is visible. Every unit
/// returns the same answer (it reads the per-row flags after a sync), so callers may branch on
/// it around `sync_cube`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn tile_visibility(
    sel: &Tensor<i32>,
    vis: &mut Shared<[f32]>,
    rowany: &mut Shared<[f32]>,
    b: usize,
    i0: usize,
    nrows: usize,
    s0: usize,
    kn: usize,
    start: usize,
    window: usize,
    local: usize,
    block: usize,
    has_sel: u32,
) -> bool {
    let tid = UNIT_POS as usize;
    let u = tid / TK;
    let j = tid % TK;
    let mut on = f32::new(0.0f32);
    if u < nrows && j < kn && visible(sel, b, i0 + u, s0 + j, start, window, local, block, has_sel)
    {
        on = 1.0f32;
    }
    vis[tid] = on;
    sync_cube();
    if tid < TQ {
        let mut any = f32::new(0.0f32);
        for jj in 0..TK {
            any = f32::max(any, vis[tid * TK + jj]);
        }
        rowany[tid] = any;
    }
    sync_cube();
    let mut any = f32::new(0.0f32);
    for uu in 0..TQ {
        any = f32::max(any, rowany[uu]);
    }
    any > 0.5f32
}

/// The forward: one cube per (batch row, KV head, query head of the group, tile of `TQ` rows).
/// Writes `out` `[B, KVH, R, dv]` and `lse` `[B KVH R]` (f32, of the scaled scores; `3e38` for
/// a row that sees nothing, so the backward's weights are 0 there).
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_fwd_kernel<F: Float>(
    q: &Tensor<F>,
    k: &Tensor<F>,
    v: &Tensor<F>,
    sel: &Tensor<i32>,
    out: &mut Tensor<F>,
    lse: &mut Tensor<f32>,
    kv_heads: usize,
    groups: usize,
    t: usize,
    keys: usize,
    start: usize,
    window: usize,
    local: usize,
    block: usize,
    has_sel: u32,
    scale: f32,
    #[comptime] dq: usize,
    #[comptime] dv: usize,
    #[define(F)] _dtype: ElemType,
) {
    let pq = comptime!(dq + 1);
    let pv = comptime!(dv + 1);
    let tiles = t.div_ceil(TQ);
    let cube = CUBE_POS_X as usize;
    let tt = cube % tiles;
    let rest = cube / tiles;
    let g = rest % groups;
    let bk = rest / groups;
    let b = bk / kv_heads;
    let kh = bk % kv_heads;
    let rows = groups * t;
    let i0 = tt * TQ;
    let row0 = g * t + i0;
    let nrows = select(t - i0 < TQ, t - i0, TQ);
    let tid = UNIT_POS as usize;

    let mut qs = Shared::<[f32]>::new_slice(TQ * pq);
    let mut ks = Shared::<[f32]>::new_slice(TK * pq);
    let mut vs = Shared::<[f32]>::new_slice(TK * pv);
    let mut sc = Shared::<[f32]>::new_slice(TQ * SK);
    let mut vis = Shared::<[f32]>::new_slice(TQ * TK);
    let mut rowany = Shared::<[f32]>::new_slice(TQ);
    let mut m = Shared::<[f32]>::new_slice(TQ);
    let mut l = Shared::<[f32]>::new_slice(TQ);
    let mut al = Shared::<[f32]>::new_slice(TQ);

    let mut i = tid;
    while i < TQ * dq {
        let u = i / dq;
        let c = i % dq;
        let mut x = f32::new(0.0f32);
        if u < nrows {
            let at =
                b * q.stride(0) + kh * q.stride(1) + (row0 + u) * q.stride(2) + c * q.stride(3);
            x = f32::cast_from(q[at]) * scale;
        }
        qs[u * pq + c] = x;
        i += CUBE;
    }
    if tid < TQ {
        m[tid] = HIDDEN;
        l[tid] = 0.0;
    }
    let own = comptime!(TQ * dv / CUBE);
    let mut acc = Array::<f32>::new(own);
    #[unroll]
    for x in 0..own {
        acc[x] = 0.0;
    }
    sync_cube();

    let (lo, hi) = key_span(i0, nrows, keys, start, window);
    let mut s0 = lo;
    while s0 < hi {
        let kn = select(hi - s0 < TK, hi - s0, TK);
        let live = tile_visibility(
            sel,
            &mut vis,
            &mut rowany,
            b,
            i0,
            nrows,
            s0,
            kn,
            start,
            window,
            local,
            block,
            has_sel,
        );
        if live {
            let mut i = tid;
            while i < TK * dq {
                let j = i / dq;
                let c = i % dq;
                let mut x = f32::new(0.0f32);
                if j < kn {
                    let at = b * k.stride(0)
                        + kh * k.stride(1)
                        + (s0 + j) * k.stride(2)
                        + c * k.stride(3);
                    x = f32::cast_from(k[at]);
                }
                ks[j * pq + c] = x;
                i += CUBE;
            }
            let mut i = tid;
            while i < TK * dv {
                let j = i / dv;
                let c = i % dv;
                let mut x = f32::new(0.0f32);
                if j < kn {
                    let at = b * v.stride(0)
                        + kh * v.stride(1)
                        + (s0 + j) * v.stride(2)
                        + c * v.stride(3);
                    x = f32::cast_from(v[at]);
                }
                vs[j * pv + c] = x;
                i += CUBE;
            }
            sync_cube();
            {
                let u = tid / TK;
                let j = tid % TK;
                let mut s = f32::new(HIDDEN);
                if vis[tid] > 0.5f32 {
                    let mut dot = f32::new(0.0f32);
                    #[unroll]
                    for c in 0..dq {
                        dot += qs[u * pq + c] * ks[j * pq + c];
                    }
                    s = dot;
                }
                sc[u * SK + j] = s;
            }
            sync_cube();
            if tid < TQ {
                let u = tid;
                let mut mx = m[u];
                for j in 0..TK {
                    mx = f32::max(mx, sc[u * SK + j]);
                }
                let mut sum = f32::new(0.0f32);
                for j in 0..TK {
                    let s = sc[u * SK + j];
                    let p = select(s > -1.0e38f32, f32::exp(s - mx), 0.0f32);
                    sc[u * SK + j] = p;
                    sum += p;
                }
                let a = select(m[u] > -1.0e38f32, f32::exp(m[u] - mx), 0.0f32);
                l[u] = l[u] * a + sum;
                m[u] = mx;
                al[u] = a;
            }
            sync_cube();
            #[unroll]
            for x in 0..own {
                let i = tid + x * CUBE;
                let u = i / dv;
                let c = i % dv;
                let mut sum = f32::new(0.0f32);
                #[unroll]
                for j in 0..TK {
                    sum += sc[u * SK + j] * vs[j * pv + c];
                }
                acc[x] = acc[x] * al[u] + sum;
            }
            sync_cube();
        }
        s0 += TK;
    }
    #[unroll]
    for x in 0..own {
        let i = tid + x * CUBE;
        let u = i / dv;
        let c = i % dv;
        if u < nrows {
            let total = l[u];
            let y = select(total > 0.0f32, acc[x] / total, 0.0f32);
            out[(bk * rows + row0 + u) * dv + c] = F::cast_from(y);
        }
    }
    if tid < nrows {
        let total = l[tid];
        lse[bk * rows + row0 + tid] =
            select(total > 0.0f32, m[tid] + f32::ln(total), f32::new(3.0e38f32));
    }
}

/// The query gradient, tiled as the forward: `dq` `[B, KVH, R, dq]`. `dout` is contiguous
/// `[B, KVH, R, dv]`; `lse`, `dd` (`sum_c dout out` per row) `[B KVH R]`.
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_dq_kernel<F: Float>(
    q: &Tensor<F>,
    k: &Tensor<F>,
    v: &Tensor<F>,
    sel: &Tensor<i32>,
    dout: &Tensor<F>,
    lse: &Tensor<f32>,
    dd: &Tensor<f32>,
    dqo: &mut Tensor<F>,
    kv_heads: usize,
    groups: usize,
    t: usize,
    keys: usize,
    start: usize,
    window: usize,
    local: usize,
    block: usize,
    has_sel: u32,
    scale: f32,
    #[comptime] dq: usize,
    #[comptime] dv: usize,
    #[define(F)] _dtype: ElemType,
) {
    let pq = comptime!(dq + 1);
    let pv = comptime!(dv + 1);
    let tiles = t.div_ceil(TQ);
    let cube = CUBE_POS_X as usize;
    let tt = cube % tiles;
    let rest = cube / tiles;
    let g = rest % groups;
    let bk = rest / groups;
    let b = bk / kv_heads;
    let kh = bk % kv_heads;
    let rows = groups * t;
    let i0 = tt * TQ;
    let row0 = g * t + i0;
    let nrows = select(t - i0 < TQ, t - i0, TQ);
    let tid = UNIT_POS as usize;

    let mut qs = Shared::<[f32]>::new_slice(TQ * pq);
    let mut dos = Shared::<[f32]>::new_slice(TQ * pv);
    let mut ks = Shared::<[f32]>::new_slice(TK * pq);
    let mut vs = Shared::<[f32]>::new_slice(TK * pv);
    let mut sc = Shared::<[f32]>::new_slice(TQ * SK);
    let mut vis = Shared::<[f32]>::new_slice(TQ * TK);
    let mut rowany = Shared::<[f32]>::new_slice(TQ);
    let mut ls = Shared::<[f32]>::new_slice(TQ);
    let mut ds = Shared::<[f32]>::new_slice(TQ);

    let mut i = tid;
    while i < TQ * dq {
        let u = i / dq;
        let c = i % dq;
        let mut x = f32::new(0.0f32);
        if u < nrows {
            let at =
                b * q.stride(0) + kh * q.stride(1) + (row0 + u) * q.stride(2) + c * q.stride(3);
            x = f32::cast_from(q[at]) * scale;
        }
        qs[u * pq + c] = x;
        i += CUBE;
    }
    let mut i = tid;
    while i < TQ * dv {
        let u = i / dv;
        let c = i % dv;
        let mut x = f32::new(0.0f32);
        if u < nrows {
            x = f32::cast_from(dout[(bk * rows + row0 + u) * dv + c]);
        }
        dos[u * pv + c] = x;
        i += CUBE;
    }
    if tid < TQ {
        let mut lv = f32::new(3.0e38f32);
        let mut dv_ = f32::new(0.0f32);
        if tid < nrows {
            lv = lse[bk * rows + row0 + tid];
            dv_ = dd[bk * rows + row0 + tid];
        }
        ls[tid] = lv;
        ds[tid] = dv_;
    }
    let own = comptime!(TQ * dq / CUBE);
    let mut acc = Array::<f32>::new(own);
    #[unroll]
    for x in 0..own {
        acc[x] = 0.0;
    }
    sync_cube();

    let (lo, hi) = key_span(i0, nrows, keys, start, window);
    let mut s0 = lo;
    while s0 < hi {
        let kn = select(hi - s0 < TK, hi - s0, TK);
        let live = tile_visibility(
            sel,
            &mut vis,
            &mut rowany,
            b,
            i0,
            nrows,
            s0,
            kn,
            start,
            window,
            local,
            block,
            has_sel,
        );
        if live {
            let mut i = tid;
            while i < TK * dq {
                let j = i / dq;
                let c = i % dq;
                let mut x = f32::new(0.0f32);
                if j < kn {
                    let at = b * k.stride(0)
                        + kh * k.stride(1)
                        + (s0 + j) * k.stride(2)
                        + c * k.stride(3);
                    x = f32::cast_from(k[at]);
                }
                ks[j * pq + c] = x;
                i += CUBE;
            }
            let mut i = tid;
            while i < TK * dv {
                let j = i / dv;
                let c = i % dv;
                let mut x = f32::new(0.0f32);
                if j < kn {
                    let at = b * v.stride(0)
                        + kh * v.stride(1)
                        + (s0 + j) * v.stride(2)
                        + c * v.stride(3);
                    x = f32::cast_from(v[at]);
                }
                vs[j * pv + c] = x;
                i += CUBE;
            }
            sync_cube();
            {
                let u = tid / TK;
                let j = tid % TK;
                let mut grad = f32::new(0.0f32);
                if vis[tid] > 0.5f32 {
                    let mut dot = f32::new(0.0f32);
                    #[unroll]
                    for c in 0..dq {
                        dot += qs[u * pq + c] * ks[j * pq + c];
                    }
                    let mut dp = f32::new(0.0f32);
                    #[unroll]
                    for c in 0..dv {
                        dp += dos[u * pv + c] * vs[j * pv + c];
                    }
                    let p = f32::exp(dot - ls[u]);
                    grad = p * (dp - ds[u]);
                }
                sc[u * SK + j] = grad;
            }
            sync_cube();
            #[unroll]
            for x in 0..own {
                let i = tid + x * CUBE;
                let u = i / dq;
                let c = i % dq;
                let mut sum = f32::new(0.0f32);
                #[unroll]
                for j in 0..TK {
                    sum += sc[u * SK + j] * ks[j * pq + c];
                }
                acc[x] += sum;
            }
            sync_cube();
        }
        s0 += TK;
    }
    #[unroll]
    for x in 0..own {
        let i = tid + x * CUBE;
        let u = i / dq;
        let c = i % dq;
        if u < nrows {
            dqo[(bk * rows + row0 + u) * dq + c] = F::cast_from(acc[x] * scale);
        }
    }
}

/// The key and value gradients: one cube per (batch row, KV head, tile of `TK` keys), looping
/// over the query heads of the group and the row tiles that may see the tile. Writes `dko`
/// `[B, KVH, S, dq]` and `dvo` `[B, KVH, S, dv]` (contiguous).
#[cfg_attr(any(test, feature = "checked-launch"), cube(launch))]
#[cfg_attr(not(any(test, feature = "checked-launch")), cube(launch_unchecked))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_dkv_kernel<F: Float>(
    q: &Tensor<F>,
    k: &Tensor<F>,
    v: &Tensor<F>,
    sel: &Tensor<i32>,
    dout: &Tensor<F>,
    lse: &Tensor<f32>,
    dd: &Tensor<f32>,
    dko: &mut Tensor<F>,
    dvo: &mut Tensor<F>,
    kv_heads: usize,
    groups: usize,
    t: usize,
    keys: usize,
    start: usize,
    window: usize,
    local: usize,
    block: usize,
    has_sel: u32,
    scale: f32,
    #[comptime] dq: usize,
    #[comptime] dv: usize,
    #[define(F)] _dtype: ElemType,
) {
    let pq = comptime!(dq + 1);
    let pv = comptime!(dv + 1);
    let ktiles = keys.div_ceil(TK);
    let cube = CUBE_POS_X as usize;
    let kt = cube % ktiles;
    let bk = cube / ktiles;
    let b = bk / kv_heads;
    let kh = bk % kv_heads;
    let rows = groups * t;
    let j0 = kt * TK;
    let kn = select(keys - j0 < TK, keys - j0, TK);
    let tid = UNIT_POS as usize;

    let mut ks = Shared::<[f32]>::new_slice(TK * pq);
    let mut vs = Shared::<[f32]>::new_slice(TK * pv);
    let mut qs = Shared::<[f32]>::new_slice(TQ * pq);
    let mut dos = Shared::<[f32]>::new_slice(TQ * pv);
    let mut sp = Shared::<[f32]>::new_slice(TQ * SK);
    let mut sd = Shared::<[f32]>::new_slice(TQ * SK);
    let mut vis = Shared::<[f32]>::new_slice(TQ * TK);
    let mut rowany = Shared::<[f32]>::new_slice(TQ);
    let mut ls = Shared::<[f32]>::new_slice(TQ);
    let mut ds = Shared::<[f32]>::new_slice(TQ);

    let mut i = tid;
    while i < TK * dq {
        let j = i / dq;
        let c = i % dq;
        let mut x = f32::new(0.0f32);
        if j < kn {
            let at = b * k.stride(0) + kh * k.stride(1) + (j0 + j) * k.stride(2) + c * k.stride(3);
            x = f32::cast_from(k[at]);
        }
        ks[j * pq + c] = x;
        i += CUBE;
    }
    let mut i = tid;
    while i < TK * dv {
        let j = i / dv;
        let c = i % dv;
        let mut x = f32::new(0.0f32);
        if j < kn {
            let at = b * v.stride(0) + kh * v.stride(1) + (j0 + j) * v.stride(2) + c * v.stride(3);
            x = f32::cast_from(v[at]);
        }
        vs[j * pv + c] = x;
        i += CUBE;
    }
    let own_k = comptime!(TK * dq / CUBE);
    let own_v = comptime!(TK * dv / CUBE);
    let mut acc_k = Array::<f32>::new(own_k);
    let mut acc_v = Array::<f32>::new(own_v);
    #[unroll]
    for x in 0..own_k {
        acc_k[x] = 0.0;
    }
    #[unroll]
    for x in 0..own_v {
        acc_v[x] = 0.0;
    }
    sync_cube();

    // The queries that may see this tile: positions from `j0` on, and with a window, before
    // `j0 + kn - 1 + window`.
    let i_lo = select(j0 > start, j0 - start, 0usize);
    let last = j0 + kn - 1 + window;
    let i_hi_w = select(last > start, last - start, 0usize);
    let i_hi = select(window > 0 && i_hi_w < t, i_hi_w, t);
    let tiles = t.div_ceil(TQ);
    let tt_lo = i_lo / TQ;
    let tt_hi = select(i_hi > 0, (i_hi - 1) / TQ + 1, 0usize);
    let tt_hi = select(tt_hi < tiles, tt_hi, tiles);
    for g in 0..groups {
        let mut tt = tt_lo;
        while tt < tt_hi {
            let i0 = tt * TQ;
            let row0 = g * t + i0;
            let nrows = select(t - i0 < TQ, t - i0, TQ);
            let live = tile_visibility(
                sel,
                &mut vis,
                &mut rowany,
                b,
                i0,
                nrows,
                j0,
                kn,
                start,
                window,
                local,
                block,
                has_sel,
            );
            if live {
                let mut i = tid;
                while i < TQ * dq {
                    let u = i / dq;
                    let c = i % dq;
                    let mut x = f32::new(0.0f32);
                    if u < nrows {
                        let at = b * q.stride(0)
                            + kh * q.stride(1)
                            + (row0 + u) * q.stride(2)
                            + c * q.stride(3);
                        x = f32::cast_from(q[at]) * scale;
                    }
                    qs[u * pq + c] = x;
                    i += CUBE;
                }
                let mut i = tid;
                while i < TQ * dv {
                    let u = i / dv;
                    let c = i % dv;
                    let mut x = f32::new(0.0f32);
                    if u < nrows {
                        x = f32::cast_from(dout[(bk * rows + row0 + u) * dv + c]);
                    }
                    dos[u * pv + c] = x;
                    i += CUBE;
                }
                if tid < TQ {
                    let mut lv = f32::new(3.0e38f32);
                    let mut dv_ = f32::new(0.0f32);
                    if tid < nrows {
                        lv = lse[bk * rows + row0 + tid];
                        dv_ = dd[bk * rows + row0 + tid];
                    }
                    ls[tid] = lv;
                    ds[tid] = dv_;
                }
                sync_cube();
                {
                    let u = tid / TK;
                    let jj = tid % TK;
                    let mut p = f32::new(0.0f32);
                    let mut grad = f32::new(0.0f32);
                    if vis[tid] > 0.5f32 {
                        let mut dot = f32::new(0.0f32);
                        #[unroll]
                        for c in 0..dq {
                            dot += qs[u * pq + c] * ks[jj * pq + c];
                        }
                        let mut dp = f32::new(0.0f32);
                        #[unroll]
                        for c in 0..dv {
                            dp += dos[u * pv + c] * vs[jj * pv + c];
                        }
                        p = f32::exp(dot - ls[u]);
                        grad = p * (dp - ds[u]);
                    }
                    sp[u * SK + jj] = p;
                    sd[u * SK + jj] = grad;
                }
                sync_cube();
                #[unroll]
                for x in 0..own_v {
                    let i = tid + x * CUBE;
                    let jj = i / dv;
                    let c = i % dv;
                    let mut sum = f32::new(0.0f32);
                    #[unroll]
                    for u in 0..TQ {
                        sum += sp[u * SK + jj] * dos[u * pv + c];
                    }
                    acc_v[x] += sum;
                }
                #[unroll]
                for x in 0..own_k {
                    let i = tid + x * CUBE;
                    let jj = i / dq;
                    let c = i % dq;
                    let mut sum = f32::new(0.0f32);
                    #[unroll]
                    for u in 0..TQ {
                        sum += sd[u * SK + jj] * qs[u * pq + c];
                    }
                    acc_k[x] += sum;
                }
                sync_cube();
            }
            tt += 1;
        }
    }
    #[unroll]
    for x in 0..own_k {
        let i = tid + x * CUBE;
        let jj = i / dq;
        let c = i % dq;
        if jj < kn {
            dko[(bk * keys + j0 + jj) * dq + c] = F::cast_from(acc_k[x]);
        }
    }
    #[unroll]
    for x in 0..own_v {
        let i = tid + x * CUBE;
        let jj = i / dv;
        let c = i % dv;
        if jj < kn {
            dvo[(bk * keys + j0 + jj) * dv + c] = F::cast_from(acc_v[x]);
        }
    }
}
