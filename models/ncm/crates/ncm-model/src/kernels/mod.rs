//! Fused CubeCL kernels for the host-bound decode paths (cargo feature `cuda`).
//!
//! Each kernel matches a reference path in `delta.rs`, `retrieval.rs` or the linear layers
//! ([`crate::quant::QLinear`]: dense and quantised matrix-vector products) and is exposed to the
//! layers through a Burn backend extension routed to the cubecl backend. The layers call them only
//! where [`crate::fused::active`] says so; everything else runs the reference tensor code.

mod argmax;
mod assign;
mod attend;
mod delta;
mod flash;
mod gemv;
pub mod hybrid;
mod memattn;
mod norm;
pub(crate) mod quant;
mod retrieval;
mod xent;

use burn::backend::tensor::{BoolTensor, FloatTensor, IntTensor};
use burn::backend::{Backend, Dispatch, backend_extension};
use burn::tensor::{Bool, DType, Int, Tensor};
use burn_cubecl::cubecl::prelude::*;
use burn_cubecl::cubecl::{CubeCount, CubeDim};
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::tensor::CubeTensor;
use burn_cubecl::{CubeBackend, cubecl};

/// [`norm::rms_norm_kernel`] over `x` `[rows, d]`, after adding `delta` when given.
fn launch_rms_norm(
    x: CubeTensor,
    delta: Option<CubeTensor>,
    gamma: CubeTensor,
    eps: f64,
) -> CubeTensor {
    let [rows, d] = x.meta.shape().dims::<2>();
    let add = delta.is_some();
    let out = empty_like(&x, if add { vec![2, rows, d] } else { vec![rows, d] });
    let units = d.div_ceil(4).next_power_of_two().clamp(32, norm::MAX_UNITS);
    let dtype = elem(x.dtype);
    let client = x.client.clone();
    let delta = delta.unwrap_or_else(|| x.clone());
    unsafe {
        norm::rms_norm_kernel::launch_unchecked(
            &client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(units as u32),
            x.into_tensor_arg(),
            delta.into_tensor_arg(),
            gamma.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            d,
            if add { rows * d } else { 0 },
            eps as f32,
            add,
            dtype,
        );
    }
    out
}

/// Cubes per SM the GEMV grids aim for.
const GEMV_WAVES: usize = 4;

/// The element type a kernel is defined for, from a tensor's dtype.
fn elem(dtype: DType) -> ElemType {
    match dtype {
        DType::F32 => ElemType::Float(cubecl::ir::FloatKind::F32),
        DType::F16 => ElemType::Float(cubecl::ir::FloatKind::F16),
        DType::BF16 => ElemType::Float(cubecl::ir::FloatKind::BF16),
        DType::I32 => ElemType::Int(cubecl::ir::IntKind::I32),
        other => panic!("fused kernels take f32, f16, bf16 or i32 tensors, got {other:?}"),
    }
}

/// A new contiguous tensor (plain `empty` may pitch rows) on `t`'s device at its dtype. The
/// kernels index their outputs as contiguous and their inputs through strides.
fn empty_like(t: &CubeTensor, shape: Vec<usize>) -> CubeTensor {
    empty_device_contiguous_dtype(t.client.clone(), t.device.clone(), shape.into(), t.dtype)
}

/// A new contiguous scratch tensor on `t`'s device.
fn scratch(t: &CubeTensor, shape: Vec<usize>, dtype: DType) -> CubeTensor {
    empty_device_contiguous_dtype(t.client.clone(), t.device.clone(), shape.into(), dtype)
}

/// Shape and selection settings of a sparse retrieval layer (`RetrievalSpec`'s fields).
#[derive(Clone, Copy, Debug)]
pub struct RetrievalDims {
    pub heads: usize,
    pub nope_dim: usize,
    pub rope_dim: usize,
    pub v_dim: usize,
    pub latent: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub block: usize,
    pub topk: usize,
    pub local: usize,
    pub dense: bool,
    /// Indexer keys as 8-bit codes and one scale per position.
    pub index_8bit: bool,
    pub eps: f64,
}

impl RetrievalDims {
    /// Offsets in the input projection `[q | latent, RoPE key | gate | indexer q | indexer k |
    /// indexer weights]`: (gate, indexer q, indexer k).
    fn offsets(&self) -> (usize, usize, usize) {
        let gate = self.heads * (self.nope_dim + self.rope_dim) + self.latent + self.rope_dim;
        let index_q = gate + self.heads * self.v_dim;
        (gate, index_q, index_q + self.index_heads * self.index_dim)
    }

    /// Grid sizes that serve every position of a cache of `capacity`: the most candidate
    /// blocks; the query heads per attention cube; and the attention chunks and tiles per chunk
    /// covering the most attended slots (dense steps see `pos + 1` slots, which is at most
    /// `local + topk * block` until a step turns sparse). Short steps spread over many cubes
    /// (fewer heads each); long ones read each cached row once for every head and take two
    /// tiles per cube, so the combine merges half the partials (measured best on an RTX 5080).
    fn grids(&self, capacity: usize) -> RetrievalGrid {
        let last = capacity.saturating_sub(1);
        let blocks = if last >= self.local { (last - self.local) / self.block + 1 } else { 0 };
        let slots =
            if self.dense { capacity } else { capacity.min(self.topk * self.block + self.local) };
        let tiles = slots.div_ceil(retrieval::CHUNK).max(1);
        let long = tiles >= retrieval::LONG_TILES;
        let want = if long { retrieval::HEAD_GROUP_LONG } else { retrieval::HEAD_GROUP };
        // The largest head group up to `want` that splits the heads evenly.
        let heads_per =
            (1..=want.min(self.heads)).rev().find(|g| self.heads.is_multiple_of(*g)).unwrap_or(1);
        let per = if long { 2 } else { 1 };
        RetrievalGrid { blocks: blocks.max(1), chunks: tiles.div_ceil(per), tiles: per, heads_per }
    }
}

/// Launch shape of one retrieval decode step (see [`RetrievalDims::grids`]).
struct RetrievalGrid {
    /// Candidate blocks the indexer may score.
    blocks: usize,
    /// Attention cubes per head group.
    chunks: usize,
    /// Tiles of `retrieval::CHUNK` slots per attention cube.
    tiles: usize,
    /// Query heads per attention cube.
    heads_per: usize,
}

#[backend_extension(Cube)]
pub trait NcmKernels: Backend {
    /// See [`argmax_last`].
    fn ncm_argmax(x: FloatTensor<Self>) -> IntTensor<Self>;

    /// See [`gemv`].
    fn ncm_gemv(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        counters: IntTensor<Self>,
    ) -> FloatTensor<Self>;

    /// See [`gemm_small`]: `x` `[m, K]` with `m <= gemv::GEMM_ROWS`, `w` `[K, N]`.
    fn ncm_gemm_small(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;

    /// See [`qmatmul`]; `x` `[rows, d_in]` with `rows <= GEMV_ROWS`.
    fn ncm_qgemv(
        x: FloatTensor<Self>,
        packed: IntTensor<Self>,
        scales: FloatTensor<Self>,
        d_in: usize,
        bits: u32,
        group_words: usize,
    ) -> FloatTensor<Self>;

    /// See [`qmatmul`]: `x` `[m, d_in]` with `GEMV_ROWS < m <= quant::QGEMM_ROWS`.
    fn ncm_qgemm_small(
        x: FloatTensor<Self>,
        packed: IntTensor<Self>,
        scales: FloatTensor<Self>,
        d_in: usize,
        bits: u32,
        group_words: usize,
    ) -> FloatTensor<Self>;

    /// See [`packed_int`].
    fn ncm_packed_int(x: IntTensor<Self>) -> IntTensor<Self>;

    /// See [`qmatmul`]; the decoded weight `[d_in, d_out]` at `dtype`.
    fn ncm_dequant(
        packed: IntTensor<Self>,
        scales: FloatTensor<Self>,
        d_in: usize,
        bits: u32,
        group_words: usize,
        dtype: DType,
    ) -> FloatTensor<Self>;

    /// See [`packed`].
    fn ncm_packed(x: FloatTensor<Self>) -> FloatTensor<Self>;

    /// See [`assign_int_into`].
    fn ncm_assign_int(
        dst: IntTensor<Self>,
        src: IntTensor<Self>,
        axis: usize,
        at: usize,
    ) -> IntTensor<Self>;

    /// See [`assign_into`].
    fn ncm_assign(
        dst: FloatTensor<Self>,
        src: FloatTensor<Self>,
        axis: usize,
        at: usize,
    ) -> FloatTensor<Self>;

    /// See [`rms_norm`]: `x` `[rows, d]` to `[rows, d]`.
    fn ncm_rms_norm(x: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f64) -> FloatTensor<Self>;

    /// See [`add_rms_norm`]: `x`, `delta` `[rows, d]` to `[2, rows, d]` (the sum, then the
    /// normed sum).
    fn ncm_add_rms_norm(
        x: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        eps: f64,
    ) -> FloatTensor<Self>;

    /// See [`assign_into_at`].
    fn ncm_assign_at(
        dst: FloatTensor<Self>,
        src: FloatTensor<Self>,
        axis: usize,
        at: IntTensor<Self>,
    ) -> FloatTensor<Self>;

    /// See [`delta_step`].
    #[allow(clippy::too_many_arguments)]
    fn ncm_delta_step(
        proj: FloatTensor<Self>,
        conv_w: FloatTensor<Self>,
        conv: FloatTensor<Self>,
        state: FloatTensor<Self>,
        a_log: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        norm_w: FloatTensor<Self>,
        heads: usize,
        eps: f64,
    ) -> FloatTensor<Self>;

    /// See [`delta_scan`]: returns `[out, new_state]` concatenated along the rows (`[BH, N C +
    /// dk, dv]`).
    #[allow(clippy::too_many_arguments)]
    fn ncm_delta_scan(
        values: FloatTensor<Self>,
        w: FloatTensor<Self>,
        qk: FloatTensor<Self>,
        qg: FloatTensor<Self>,
        k_out: FloatTensor<Self>,
        carry: FloatTensor<Self>,
        state: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// A new contiguous, uninitialised i32 tensor of `shape` on `like`'s device.
    fn ncm_scratch_i32(like: FloatTensor<Self>, shape: Vec<usize>) -> IntTensor<Self>;

    /// See [`retrieval_select`]; writes `picked` and `count` in place and returns `picked`.
    #[allow(clippy::too_many_arguments)]
    fn ncm_retrieval_select(
        raw: FloatTensor<Self>,
        w: FloatTensor<Self>,
        scales: FloatTensor<Self>,
        picked: IntTensor<Self>,
        count: IntTensor<Self>,
        start: usize,
        t0: usize,
        dims: RetrievalDims,
    ) -> IntTensor<Self>;

    /// See [`retrieval_prefill_attend`].
    fn ncm_retrieval_prefill_attend(
        q: FloatTensor<Self>,
        kv: FloatTensor<Self>,
        picked: IntTensor<Self>,
        count: IntTensor<Self>,
        start: usize,
        dims: RetrievalDims,
    ) -> FloatTensor<Self>;

    /// See [`attend_decode`].
    fn ncm_attend_decode(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// See [`memory_usage`]: records the device's memory counters, returns `x`.
    fn ncm_memory_probe(x: FloatTensor<Self>) -> FloatTensor<Self>;

    /// See [`attend_decode`], with a mask.
    fn ncm_attend_decode_masked(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        mask: BoolTensor<Self>,
        t: usize,
    ) -> FloatTensor<Self>;

    /// See [`retrieval_decode`].
    #[allow(clippy::too_many_arguments)]
    fn ncm_retrieval_decode(
        proj: FloatTensor<Self>,
        q_gamma: FloatTensor<Self>,
        kv_gamma: FloatTensor<Self>,
        rope_gamma: FloatTensor<Self>,
        index_gamma: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        wuk: FloatTensor<Self>,
        wuv: FloatTensor<Self>,
        kv: FloatTensor<Self>,
        keys: FloatTensor<Self>,
        codes: IntTensor<Self>,
        scales: FloatTensor<Self>,
        position: IntTensor<Self>,
        per: usize,
        dims: RetrievalDims,
    ) -> FloatTensor<Self>;
}

impl NcmKernels for CubeBackend {
    fn ncm_gemm_small(x: CubeTensor, w: CubeTensor) -> CubeTensor {
        use gemv::{CUBE, GEMM_COLS, GEMM_GROUPS, GEMM_K};
        let [m, k] = x.meta.shape().dims::<2>();
        let [_, n] = w.meta.shape().dims::<2>();
        let y = empty_like(&x, vec![m, n]);
        let dtype = elem(x.dtype);
        let client = x.client.clone();
        let strides = w.meta.strides().to_vec();
        let kmajor = strides[1] != 1 && strides[0] == 1;
        // Registers per unit: its column of every GEMM_GROUPS-th row, in steps of four so few
        // variants compile.
        let rows_per = m.div_ceil(GEMM_GROUPS).next_multiple_of(4).max(4);
        // Split K until about two cubes per SM are reading (splits of at least 256).
        let tiles = n.div_ceil(GEMM_COLS);
        let splits = 168usize.div_ceil(tiles).clamp(1, k.div_ceil(256).max(1));
        let k_split = k.div_ceil(splits).next_multiple_of(GEMM_K);
        let splits = k.div_ceil(k_split);
        let part = scratch(&x, vec![if splits > 1 { splits * m * n } else { 1 }], DType::F32);
        unsafe {
            gemv::gemm_small_kernel::launch_unchecked(
                &client,
                CubeCount::Static(tiles as u32, splits as u32, 1),
                CubeDim::new_1d(CUBE as u32),
                x.into_tensor_arg(),
                w.into_tensor_arg(),
                y.clone().into_tensor_arg(),
                part.clone().into_tensor_arg(),
                m,
                k,
                n,
                k_split,
                rows_per,
                kmajor,
                splits > 1,
                dtype,
            );
            if splits > 1 {
                let count = m * n;
                gemv::gemv_sum_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(count.div_ceil(CUBE) as u32, 1, 1),
                    CubeDim::new_1d(CUBE as u32),
                    part.into_tensor_arg(),
                    y.clone().into_tensor_arg(),
                    count,
                    splits,
                    dtype,
                );
            }
        }
        y
    }

    fn ncm_gemv(x: CubeTensor, w: CubeTensor, counters: CubeTensor) -> CubeTensor {
        use gemv::{COLS, CUBE};
        let [rows, k] = x.meta.shape().dims::<2>();
        let [_, n] = w.meta.shape().dims::<2>();
        let y = empty_like(&x, vec![rows, n]);
        let dtype = elem(x.dtype);
        let client = x.client.clone();
        let strides = w.meta.strides().to_vec();
        if strides[1] != 1 && strides[0] == 1 {
            // Transposed weight: one plane per output column.
            let planes = CUBE / client.properties().hardware.plane_size_max as usize;
            unsafe {
                gemv::gemv_rows_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(n.div_ceil(planes) as u32, 1, 1),
                    CubeDim::new_1d(CUBE as u32),
                    x.into_tensor_arg(),
                    w.into_tensor_arg(),
                    y.clone().into_tensor_arg(),
                    k,
                    n,
                    rows,
                    dtype,
                );
            }
            return y;
        }
        // Row-major weight: vector loads of consecutive columns, 16 bytes when the width allows
        // (else 8 or 4).
        let widest = 16 / x.dtype.size();
        let fits = |v: usize| n.is_multiple_of(v) && strides[0].is_multiple_of(v);
        let v =
            [widest, widest / 2, widest / 4, widest / 8].into_iter().find(|&v| v >= 1 && fits(v));
        if let (1, Some(v)) = (strides[1], v) {
            use gemv::{VEC_COLS, VEC_K, VEC_LANES};
            let sms = client.properties().hardware.num_streaming_multiprocessors.unwrap_or(84);
            let tiles = n.div_ceil(VEC_COLS * v);
            // About GEMV_WAVES cubes per SM, each lane at least a few K rows, at most VEC_K per cube.
            let want = (GEMV_WAVES * sms as usize).div_ceil(tiles);
            let most = k.div_ceil(VEC_LANES * 4).max(1);
            let splits = want.clamp(1, most).max(k.div_ceil(VEC_K));
            let k_split = k.div_ceil(splits);
            let splits = k.div_ceil(k_split);
            let part =
                scratch(&x, vec![if splits > 1 { splits * rows * n } else { 1 }], DType::F32);
            unsafe {
                gemv::gemv_vec_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(tiles as u32, splits as u32, 1),
                    CubeDim::new_1d(CUBE as u32),
                    v,
                    x.into_tensor_arg(),
                    w.into_tensor_arg(),
                    y.clone().into_tensor_arg(),
                    part.clone().into_tensor_arg(),
                    counters.into_tensor_arg(),
                    k,
                    n,
                    k_split,
                    rows,
                    splits > 1,
                    dtype,
                );
            }
            // With splits, the last cube of each tile combined them (no second launch).
            return y;
        }
        // A strided weight neither layout serves: the scalar column kernel (up to eight rows).
        assert!(rows <= gemv::COLS_ROWS, "a strided GEMV weight takes at most eight rows");
        // Enough cubes to keep every SM reading: split K when N alone gives too few tiles.
        let tiles = n.div_ceil(COLS);
        let mut splits = 168usize.div_ceil(tiles).clamp(1, k.div_ceil(COLS).max(1));
        splits = splits.max(k.div_ceil(512));
        let k_split = k.div_ceil(splits);
        let splits = k.div_ceil(k_split);
        let part = scratch(&x, vec![if splits > 1 { splits * rows * n } else { 1 }], DType::F32);
        unsafe {
            gemv::gemv_cols_kernel::launch_unchecked(
                &client,
                CubeCount::Static(tiles as u32, splits as u32, 1),
                CubeDim::new_1d(CUBE as u32),
                x.into_tensor_arg(),
                w.into_tensor_arg(),
                y.clone().into_tensor_arg(),
                part.clone().into_tensor_arg(),
                k,
                n,
                k_split,
                rows,
                splits > 1,
                dtype,
            );
            if splits > 1 {
                let count = rows * n;
                gemv::gemv_sum_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(count.div_ceil(CUBE) as u32, 1, 1),
                    CubeDim::new_1d(CUBE as u32),
                    part.into_tensor_arg(),
                    y.clone().into_tensor_arg(),
                    count,
                    splits,
                    dtype,
                );
            }
        }
        y
    }

    fn ncm_qgemv(
        x: CubeTensor,
        packed: CubeTensor,
        scales: CubeTensor,
        d_in: usize,
        bits: u32,
        group_words: usize,
    ) -> CubeTensor {
        use quant::PLANE;
        let rows = x.meta.shape().dims::<2>()[0];
        // Codes not contiguous along the words (loaders repack them once, see `packed_int`)
        // are packed here, so every shape takes the vector kernel.
        let packed =
            if packed.meta.strides()[1] == 1 { packed } else { Self::ncm_packed_int(packed) };
        let [n_len, words] = packed.meta.shape().dims::<2>();
        let out = empty_like(&x, vec![rows, n_len]);
        let dtype = elem(x.dtype);
        let client = x.client.clone();
        // Any width (x staged a tile at a time), any word count (narrower vectors down to one
        // word) and any group length (per-word scales when vectors cross groups).
        let vec = quant::vector_words(bits, words, packed.meta.strides()[0]);
        unsafe {
            quant::qgemv_vec_kernel::launch_unchecked(
                &client,
                CubeCount::Static(n_len.div_ceil(quant::QPLANES) as u32, 1, 1),
                CubeDim::new_2d(PLANE as u32, quant::QPLANES as u32),
                vec,
                x.into_tensor_arg(),
                packed.into_tensor_arg(),
                scales.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                d_in,
                n_len,
                words,
                quant::staged_tile(rows, d_in, quant::QX),
                bits,
                rows,
                group_words,
                quant::straddles(vec, group_words),
                dtype,
            );
        }
        out
    }

    fn ncm_qgemm_small(
        x: CubeTensor,
        packed: CubeTensor,
        scales: CubeTensor,
        d_in: usize,
        bits: u32,
        group_words: usize,
    ) -> CubeTensor {
        use quant::{QGEMM_COLS, QGEMM_CUBE, QGEMM_GROUPS, QGEMM_K};
        let m = x.meta.shape().dims::<2>()[0];
        let [n, words] = packed.meta.shape().dims::<2>();
        let k = d_in;
        let y = empty_like(&x, vec![m, n]);
        let dtype = elem(x.dtype);
        let client = x.client.clone();
        let rows_per = m.div_ceil(QGEMM_GROUPS).next_multiple_of(4).max(4);
        // Split K until about two cubes per SM are decoding (splits of at least 256).
        let tiles = n.div_ceil(QGEMM_COLS);
        let splits = 168usize.div_ceil(tiles).clamp(1, k.div_ceil(256).max(1));
        let k_split = k.div_ceil(splits).next_multiple_of(QGEMM_K);
        let splits = k.div_ceil(k_split);
        let part = scratch(&x, vec![if splits > 1 { splits * m * n } else { 1 }], DType::F32);
        unsafe {
            quant::qgemm_small_kernel::launch_unchecked(
                &client,
                CubeCount::Static(tiles as u32, splits as u32, 1),
                CubeDim::new_1d(QGEMM_CUBE as u32),
                x.into_tensor_arg(),
                packed.into_tensor_arg(),
                scales.into_tensor_arg(),
                y.clone().into_tensor_arg(),
                part.clone().into_tensor_arg(),
                m,
                k,
                n,
                words,
                k_split,
                bits,
                group_words,
                rows_per,
                splits > 1,
                dtype,
            );
            if splits > 1 {
                let count = m * n;
                gemv::gemv_sum_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(count.div_ceil(gemv::CUBE) as u32, 1, 1),
                    CubeDim::new_1d(gemv::CUBE as u32),
                    part.into_tensor_arg(),
                    y.clone().into_tensor_arg(),
                    count,
                    splits,
                    dtype,
                );
            }
        }
        y
    }

    fn ncm_packed_int(x: CubeTensor) -> CubeTensor {
        if x.is_contiguous() {
            return x;
        }
        let out = empty_like(&x, x.meta.shape().to_vec());
        Self::ncm_assign(out, x, 0, 0)
    }

    fn ncm_dequant(
        packed: CubeTensor,
        scales: CubeTensor,
        d_in: usize,
        bits: u32,
        group_words: usize,
        dtype: DType,
    ) -> CubeTensor {
        use quant::DEQUANT_CUBE;
        let [n_len, words] = packed.meta.shape().dims::<2>();
        let out = scratch(&packed, vec![d_in, n_len], dtype);
        let client = packed.client.clone();
        unsafe {
            quant::dequant_kernel::launch_unchecked(
                &client,
                CubeCount::Static((n_len * words).div_ceil(DEQUANT_CUBE) as u32, 1, 1),
                CubeDim::new_1d(DEQUANT_CUBE as u32),
                packed.into_tensor_arg(),
                scales.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                d_in,
                n_len,
                words,
                bits,
                group_words,
                elem(dtype),
            );
        }
        out
    }

    fn ncm_assign_int(dst: CubeTensor, src: CubeTensor, axis: usize, at: usize) -> CubeTensor {
        Self::ncm_assign(dst, src, axis, at)
    }

    fn ncm_packed(x: CubeTensor) -> CubeTensor {
        if x.is_contiguous() {
            return x;
        }
        let out = empty_like(&x, x.meta.shape().to_vec());
        Self::ncm_assign(out, x, 0, 0)
    }

    fn ncm_assign(dst: CubeTensor, src: CubeTensor, axis: usize, at: usize) -> CubeTensor {
        let count = src.meta.shape().num_elements();
        if count == 0 {
            return dst;
        }
        let dtype = elem(dst.dtype);
        let client = dst.client.clone();
        unsafe {
            assign::assign_kernel::launch_unchecked(
                &client,
                CubeCount::Static(count.div_ceil(assign::CUBE) as u32, 1, 1),
                CubeDim::new_1d(assign::CUBE as u32),
                dst.clone().into_tensor_arg(),
                src.into_tensor_arg(),
                count,
                axis,
                at,
                dtype,
            );
        }
        dst
    }

    fn ncm_assign_at(dst: CubeTensor, src: CubeTensor, axis: usize, at: CubeTensor) -> CubeTensor {
        let count = src.meta.shape().num_elements();
        if count == 0 {
            return dst;
        }
        let dtype = elem(dst.dtype);
        let client = dst.client.clone();
        unsafe {
            assign::assign_at_kernel::launch_unchecked(
                &client,
                CubeCount::Static(count.div_ceil(assign::CUBE) as u32, 1, 1),
                CubeDim::new_1d(assign::CUBE as u32),
                dst.clone().into_tensor_arg(),
                src.into_tensor_arg(),
                at.into_tensor_arg(),
                count,
                axis,
                dtype,
            );
        }
        dst
    }

    fn ncm_rms_norm(x: CubeTensor, gamma: CubeTensor, eps: f64) -> CubeTensor {
        launch_rms_norm(x, None, gamma, eps)
    }

    fn ncm_add_rms_norm(
        x: CubeTensor,
        delta: CubeTensor,
        gamma: CubeTensor,
        eps: f64,
    ) -> CubeTensor {
        launch_rms_norm(x, Some(delta), gamma, eps)
    }

    fn ncm_argmax(x: CubeTensor) -> CubeTensor {
        let [rows, n] = x.meta.shape().dims::<2>();
        let out = scratch(&x, vec![rows, 1], DType::I32);
        let dtype = elem(x.dtype);
        let client = x.client.clone();
        unsafe {
            argmax::argmax_kernel::launch_unchecked(
                &client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(argmax::CUBE as u32),
                x.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                n,
                dtype,
            );
        }
        out
    }

    fn ncm_delta_step(
        proj: CubeTensor,
        conv_w: CubeTensor,
        conv: CubeTensor,
        state: CubeTensor,
        a_log: CubeTensor,
        dt_bias: CubeTensor,
        norm_w: CubeTensor,
        heads: usize,
        eps: f64,
    ) -> CubeTensor {
        let [b, t, _] = proj.meta.shape().dims::<3>();
        let [_, _, hd, _] = state.meta.shape().dims::<4>();
        let width = conv_w.meta.shape().dims::<2>()[0];
        let out = empty_like(&proj, vec![b, t, heads * hd]);
        let dtype = elem(proj.dtype);
        let client = proj.client.clone();
        unsafe {
            delta::delta_step_kernel::launch_unchecked(
                &client,
                CubeCount::Static((b * heads) as u32, 1, 1),
                CubeDim::new_1d((hd * delta::STEP_SPLIT) as u32),
                proj.into_tensor_arg(),
                conv_w.into_tensor_arg(),
                a_log.into_tensor_arg(),
                dt_bias.into_tensor_arg(),
                norm_w.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                conv.into_tensor_arg(),
                state.into_tensor_arg(),
                t,
                1.0 / (hd as f32).sqrt(),
                1.0 / hd as f32,
                eps as f32,
                heads,
                hd,
                width,
                dtype,
            );
        }
        out
    }

    fn ncm_delta_scan(
        values: CubeTensor,
        w: CubeTensor,
        qk: CubeTensor,
        qg: CubeTensor,
        k_out: CubeTensor,
        carry: CubeTensor,
        state: CubeTensor,
    ) -> CubeTensor {
        use delta::{SCAN_COLUMNS, SCAN_CUBE};
        let [bh, rows, dv] = values.meta.shape().dims::<3>();
        let dk = w.meta.shape().dims::<3>()[2];
        let c = qk.meta.shape().dims::<3>()[2];
        let chunks = rows / c;
        let g = dv.min(SCAN_COLUMNS);
        assert!(dv.is_multiple_of(g) && SCAN_CUBE.is_multiple_of(g), "value width {dv}");
        let out = empty_like(&values, vec![bh, rows + dk, dv]);
        let dtype = elem(values.dtype);
        let client = values.client.clone();
        unsafe {
            delta::delta_scan_kernel::launch_unchecked(
                &client,
                CubeCount::Static((bh * dv / g) as u32, 1, 1),
                CubeDim::new_1d(SCAN_CUBE as u32),
                values.into_tensor_arg(),
                w.into_tensor_arg(),
                qk.into_tensor_arg(),
                qg.into_tensor_arg(),
                k_out.into_tensor_arg(),
                carry.into_tensor_arg(),
                state.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                chunks,
                dv / g,
                dk,
                dv,
                c,
                g,
                dtype,
            );
        }
        out
    }

    fn ncm_scratch_i32(like: CubeTensor, shape: Vec<usize>) -> CubeTensor {
        scratch(&like, shape, DType::I32)
    }

    fn ncm_retrieval_select(
        raw: CubeTensor,
        w: CubeTensor,
        scales: CubeTensor,
        picked: CubeTensor,
        count: CubeTensor,
        start: usize,
        t0: usize,
        dims: RetrievalDims,
    ) -> CubeTensor {
        use retrieval::CUBE;
        let [b, _, q, prefix] = raw.meta.shape().dims::<4>();
        let t_total = count.meta.shape().dims::<2>()[1];
        let nb = prefix.div_ceil(dims.block).max(1);
        let blocks = scratch(&raw, vec![b, q, nb], DType::F32);
        let dtype = elem(raw.dtype);
        let client = raw.client.clone();
        unsafe {
            retrieval::ret_select_kernel::launch_unchecked(
                &client,
                CubeCount::Static((b * q) as u32, 1, 1),
                CubeDim::new_1d(CUBE as u32),
                raw.into_tensor_arg(),
                w.into_tensor_arg(),
                scales.into_tensor_arg(),
                blocks.into_tensor_arg(),
                picked.clone().into_tensor_arg(),
                count.into_tensor_arg(),
                start,
                t0,
                q,
                t_total,
                nb,
                dims.topk,
                1.0 / ((dims.index_heads * dims.index_dim) as f32).sqrt(),
                dims.index_heads,
                dims.block,
                dims.local,
                dims.index_8bit,
                dtype,
            );
        }
        picked
    }

    fn ncm_retrieval_prefill_attend(
        q: CubeTensor,
        kv: CubeTensor,
        picked: CubeTensor,
        count: CubeTensor,
        start: usize,
        dims: RetrievalDims,
    ) -> CubeTensor {
        use retrieval::CUBE;
        let [b, h, t, _] = q.meta.shape().dims::<4>();
        let out = empty_like(&q, vec![b, t, h, dims.latent]);
        let dtype = elem(q.dtype);
        let client = q.client.clone();
        let plane = client.properties().hardware.plane_size_max as usize;
        assert_eq!(plane, retrieval::PREFILL_LANES, "the prefill kernel takes 32-lane planes");
        // The largest head group up to PREFILL_HEAD_GROUP that splits the heads evenly (16
        // heads at 1B: two groups of 8, each keeping 250M's register footprint).
        let hg = (1..=retrieval::PREFILL_HEAD_GROUP.min(h))
            .rev()
            .find(|g| h.is_multiple_of(*g))
            .unwrap_or(1);
        unsafe {
            retrieval::ret_prefill_attend_kernel::launch_unchecked(
                &client,
                CubeCount::Static((b * t * (h / hg)) as u32, 1, 1),
                CubeDim::new_1d(CUBE as u32),
                q.into_tensor_arg(),
                kv.into_tensor_arg(),
                picked.into_tensor_arg(),
                count.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                start,
                t,
                dims.topk,
                h,
                hg,
                dims.latent,
                dims.rope_dim,
                dims.block,
                dims.local,
                retrieval::PREFILL_TILE,
                dtype,
            );
        }
        out
    }

    fn ncm_memory_probe(x: CubeTensor) -> CubeTensor {
        let u =
            x.client.memory_report(cubecl_runtime::memory_management::MemoryScope::Device).usage();
        PROBE[0].store(u.bytes_in_use, std::sync::atomic::Ordering::Relaxed);
        PROBE[1].store(u.bytes_reserved, std::sync::atomic::Ordering::Relaxed);
        PROBE[2].store(u.number_allocs, std::sync::atomic::Ordering::Relaxed);
        x
    }

    fn ncm_attend_decode(q: CubeTensor, k: CubeTensor, v: CubeTensor) -> CubeTensor {
        launch_attend_decode(q, k, v, None, 1)
    }

    fn ncm_attend_decode_masked(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        mask: CubeTensor,
        t: usize,
    ) -> CubeTensor {
        launch_attend_decode(q, k, v, Some(mask), t)
    }

    fn ncm_retrieval_decode(
        proj: CubeTensor,
        q_gamma: CubeTensor,
        kv_gamma: CubeTensor,
        rope_gamma: CubeTensor,
        index_gamma: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
        wuk: CubeTensor,
        wuv: CubeTensor,
        kv: CubeTensor,
        keys: CubeTensor,
        codes: CubeTensor,
        scales: CubeTensor,
        position: CubeTensor,
        per: usize,
        dims: RetrievalDims,
    ) -> CubeTensor {
        use retrieval::{CUBE, INDEX_CUBE};
        let b = proj.meta.shape().dims::<3>()[0];
        let capacity = kv.meta.shape().dims::<3>()[1];
        let d = dims;
        let (h, dr, l) = (d.heads, d.rope_dim, d.latent);
        let (gate, index_q, index_k) = d.offsets();
        let RetrievalGrid { blocks, chunks, tiles, heads_per: hg } = d.grids(capacity);
        let plane = proj.client.properties().hardware.plane_size_max as usize;
        assert_eq!(plane, retrieval::LANES, "the decode kernels take 32-lane planes");
        let dtype = elem(proj.dtype);
        let client = proj.client.clone();
        let q_lat = scratch(&proj, vec![b, h, l], DType::F32);
        let q_rope = scratch(&proj, vec![b, h, dr], DType::F32);
        let scale = 1.0 / ((d.nope_dim + dr) as f32).sqrt();
        unsafe {
            retrieval::ret_prep_kernel::launch_unchecked(
                &client,
                CubeCount::Static((b * h * retrieval::PREP_SLICES + 3 * b) as u32, 1, 1),
                CubeDim::new_1d(CUBE as u32),
                proj.clone().into_tensor_arg(),
                q_gamma.into_tensor_arg(),
                kv_gamma.into_tensor_arg(),
                rope_gamma.into_tensor_arg(),
                index_gamma.into_tensor_arg(),
                cos.into_tensor_arg(),
                sin.into_tensor_arg(),
                wuk.into_tensor_arg(),
                q_lat.clone().into_tensor_arg(),
                q_rope.clone().into_tensor_arg(),
                kv.clone().into_tensor_arg(),
                keys.clone().into_tensor_arg(),
                codes.clone().into_tensor_arg(),
                scales.clone().into_tensor_arg(),
                position.clone().into_tensor_arg(),
                per,
                b,
                scale,
                d.eps as f32,
                1.0 / (d.nope_dim + dr) as f32,
                1.0 / l as f32,
                1.0 / dr as f32,
                1.0 / d.index_dim as f32,
                h,
                d.nope_dim,
                dr,
                l,
                d.index_dim,
                index_k,
                d.index_8bit,
                dtype,
            );
        }
        let picked = scratch(&proj, vec![b, d.topk], DType::U32);
        if !d.dense {
            let scores = scratch(&proj, vec![b, blocks], DType::F32);
            unsafe {
                retrieval::ret_index_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static((b * blocks) as u32, 1, 1),
                    CubeDim::new_1d(INDEX_CUBE as u32),
                    proj.clone().into_tensor_arg(),
                    keys.into_tensor_arg(),
                    codes.into_tensor_arg(),
                    scales.into_tensor_arg(),
                    scores.clone().into_tensor_arg(),
                    position.clone().into_tensor_arg(),
                    per,
                    blocks,
                    1.0 / ((d.index_heads * d.index_dim) as f32).sqrt(),
                    d.index_heads,
                    d.index_dim,
                    index_q,
                    d.block,
                    d.local,
                    d.index_8bit,
                    dtype,
                );
                retrieval::ret_topk_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(b as u32, 1, 1),
                    CubeDim::new_1d(CUBE as u32),
                    scores.into_tensor_arg(),
                    picked.clone().into_tensor_arg(),
                    position.clone().into_tensor_arg(),
                    per,
                    blocks,
                    d.topk,
                    d.block,
                    d.local,
                );
            }
        }
        let part_max = scratch(&proj, vec![b, chunks, h], DType::F32);
        let part_sum = scratch(&proj, vec![b, chunks, h], DType::F32);
        let part_acc = scratch(&proj, vec![b, chunks, h, l], DType::F32);
        let out = empty_like(&proj, vec![b, 1, h * d.v_dim]);
        unsafe {
            retrieval::ret_attend_kernel::launch_unchecked(
                &client,
                CubeCount::Static((b * chunks * (h / hg)) as u32, 1, 1),
                CubeDim::new_1d(CUBE as u32),
                q_lat.into_tensor_arg(),
                q_rope.into_tensor_arg(),
                kv.into_tensor_arg(),
                picked.into_tensor_arg(),
                part_max.clone().into_tensor_arg(),
                part_sum.clone().into_tensor_arg(),
                part_acc.clone().into_tensor_arg(),
                position.clone().into_tensor_arg(),
                per,
                chunks,
                tiles,
                d.topk,
                h,
                dr,
                l,
                d.block,
                d.local,
                d.dense,
                hg,
                dtype,
            );
            retrieval::ret_combine_kernel::launch_unchecked(
                &client,
                CubeCount::Static((b * h * d.v_dim.div_ceil(retrieval::COMBINE_COLS)) as u32, 1, 1),
                CubeDim::new_1d(retrieval::COMBINE_CUBE as u32),
                proj.into_tensor_arg(),
                wuv.into_tensor_arg(),
                part_max.into_tensor_arg(),
                part_sum.into_tensor_arg(),
                part_acc.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                position.into_tensor_arg(),
                per,
                chunks,
                h,
                d.v_dim,
                l,
                gate,
                dtype,
            );
        }
        out
    }
}

/// Gated DeltaNet over `T` tokens from a cache, token by token in one kernel: `proj` `[B, T, W]`
/// is the layer's input projection, `conv` `[B, width - 1, 3 H hd]` and `state` `[B, H, hd, hd]`
/// the cache, both contiguous and updated in place (whoever else holds them, as a captured graph
/// does). Returns the gated, normed read-out `[B, T, H hd]` (before the output projection).
#[allow(clippy::too_many_arguments)]
pub fn delta_step(
    proj: Tensor<3>,
    conv_w: Tensor<2>,
    conv: &Tensor<3>,
    state: &Tensor<4>,
    a_log: Tensor<1>,
    dt_bias: Tensor<1>,
    norm_w: Tensor<1>,
    heads: usize,
    eps: f64,
) -> Tensor<3> {
    let out = <Dispatch as NcmKernels>::ncm_delta_step(
        proj.into_dispatch(),
        conv_w.into_dispatch(),
        conv.clone().into_dispatch(),
        state.clone().into_dispatch(),
        a_log.into_dispatch(),
        dt_bias.into_dispatch(),
        norm_w.into_dispatch(),
        heads,
        eps,
    );
    Tensor::from_dispatch(out)
}

/// The sequential part of the chunked gated delta rule in one kernel (see
/// `crate::delta::delta_rule_chunked`): `values` `[BH, N C, dv]`, `w`, `qg`, `k_out`
/// `[BH, N C, dk]`, `qk` `[BH, N C, C]`, `carry` `[BH, N]` and the initial `state`
/// `[BH, dk, dv]`. Returns the outputs `[BH, N C, dv]` and the final state `[BH, dk, dv]`.
pub fn delta_scan(
    values: Tensor<3>,
    w: Tensor<3>,
    qk: Tensor<3>,
    qg: Tensor<3>,
    k_out: Tensor<3>,
    carry: Tensor<2>,
    state: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    let rows = values.dims()[1];
    let dk = w.dims()[2];
    let both = <Dispatch as NcmKernels>::ncm_delta_scan(
        values.into_dispatch(),
        w.into_dispatch(),
        qk.into_dispatch(),
        qg.into_dispatch(),
        k_out.into_dispatch(),
        carry.into_dispatch(),
        state.into_dispatch(),
    );
    let both = Tensor::<3>::from_dispatch(both);
    (both.clone().narrow(1, 0, rows), both.narrow(1, rows, dk))
}

/// A new contiguous i32 tensor `[d0, d1, ..]` on `like`'s device, uninitialised (Burn's own
/// constructors may pitch rows, and the prefill kernels index these buffers as packed).
pub fn scratch_i32<const D: usize>(like: &Tensor<3>, shape: [usize; D]) -> Tensor<D, Int> {
    let t = <Dispatch as NcmKernels>::ncm_scratch_i32(like.clone().into_dispatch(), shape.to_vec());
    Tensor::from_dispatch(t)
}

/// Launches [`attend::attend_decode_kernel`] (see [`attend_decode`]).
fn launch_attend_decode(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    mask: Option<CubeTensor>,
    t: usize,
) -> CubeTensor {
    let [b, kvh, rows, d] = q.meta.shape().dims::<4>();
    let masked = mask.is_some();
    // Without a mask the kernel reads none: any u8 tensor stands in.
    let mask = mask.unwrap_or_else(|| scratch(&q, vec![1, 1], DType::U8));
    let keys = k.meta.shape().dims::<4>()[2];
    let out = empty_like(&q, vec![b, kvh, rows, d]);
    let dtype = elem(q.dtype);
    let client = q.client.clone();
    let cubes = b * kvh * rows;
    // Split-KV: every split holds at most MAX_KEYS scores, and long caches split further
    // (splits of at least 256 keys) until about two cubes per SM are reading.
    let needed = keys.div_ceil(attend::MAX_KEYS);
    let wanted = 168usize.div_ceil(cubes).min(keys.div_ceil(256));
    let splits = needed.max(wanted).max(1);
    let split_len = keys.div_ceil(splits);
    let splits = keys.div_ceil(split_len);
    let part = scratch(&q, vec![if splits > 1 { splits * cubes * (d + 2) } else { 1 }], DType::F32);
    unsafe {
        attend::attend_decode_kernel::launch_unchecked(
            &client,
            CubeCount::Static(cubes as u32, splits as u32, 1),
            CubeDim::new_1d(attend::CUBE as u32),
            q.into_tensor_arg(),
            k.into_tensor_arg(),
            v.into_tensor_arg(),
            mask.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            part.clone().into_tensor_arg(),
            kvh,
            rows,
            keys,
            t,
            split_len,
            1.0 / (d as f32).sqrt(),
            d,
            masked,
            splits > 1,
            dtype,
        );
        if splits > 1 {
            let count = cubes * d;
            attend::attend_combine_kernel::launch_unchecked(
                &client,
                CubeCount::Static(count.div_ceil(attend::CUBE) as u32, 1, 1),
                CubeDim::new_1d(attend::CUBE as u32),
                part.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                count,
                splits,
                d,
                dtype,
            );
        }
    }
    out
}

static PROBE: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The CUDA device's memory counters (diagnostics): bytes in use by live tensors, bytes the
/// memory pool has reserved from the driver, and live allocations. `device` must be a plain
/// (not autodiff) device; it shares the pool with its autodiff wrapper.
pub fn memory_usage(device: &burn::tensor::Device) -> (u64, u64, u64) {
    let x = Tensor::<1>::zeros([1], device);
    drop(<Dispatch as NcmKernels>::ncm_memory_probe(x.into_dispatch()));
    let get = |i: usize| PROBE[i].load(std::sync::atomic::Ordering::Relaxed);
    (get(0), get(1), get(2))
}

/// Diagnostics: with the environment variable `NCM_MEM_PROBE` set, syncs `device` (autodiff or
/// not) and prints the memory in use with `label` and the time since the previous probe;
/// otherwise nothing. For locating activation memory in a training forward.
pub fn probe_memory(label: &str, device: &burn::tensor::Device) {
    use std::sync::{Mutex, OnceLock};
    static ON: OnceLock<bool> = OnceLock::new();
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if !*ON.get_or_init(|| std::env::var_os("NCM_MEM_PROBE").is_some()) {
        return;
    }
    let base = device.clone().without_autodiff();
    base.sync().ok();
    let (used, reserved, _) = memory_usage(&base);
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let ms = last.map_or(0.0, |t| (now - t).as_secs_f64() * 1e3);
    *last = Some(now);
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    println!(
        "      probe {label}: {:.0} MiB in use, {:.0} MiB reserved, +{ms:.1} ms",
        mib(used),
        mib(reserved)
    );
}

/// Whether [`attend_decode`] takes `rows` query rows per key/value head of width `d` against
/// `keys` cached positions.
pub fn attend_decode_fits(rows: usize, d: usize, keys: usize) -> bool {
    // Any number of keys: past MAX_KEYS the kernel splits them (split-KV).
    rows <= 16 && d <= attend::CUBE && keys >= 1
}

/// Attention of a decode step in one kernel: `q` `[B, KVH, R, d]` (a group's query heads
/// folded into the rows, `R = G t`), `k`, `v` `[B, KVH, S, d]`, and optionally the `[t, S]`
/// mask (`true` hides a key) shared by the group's heads; returns
/// `softmax(q k^T / sqrt(d)) v` `[B, KVH, R, d]`. Only for shapes [`attend_decode_fits`]
/// accepts.
pub fn attend_decode(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    mask: Option<Tensor<2, Bool>>,
    t: usize,
) -> Tensor<4> {
    let (q, k, v) = (q.into_dispatch(), k.into_dispatch(), v.into_dispatch());
    let out = match mask {
        None => <Dispatch as NcmKernels>::ncm_attend_decode(q, k, v),
        Some(m) => {
            <Dispatch as NcmKernels>::ncm_attend_decode_masked(q, k, v, m.into_dispatch(), t)
        }
    };
    Tensor::from_dispatch(out)
}

/// Block selection of prefill queries `t0 .. t0 + q` of a chunk whose first query sits at
/// absolute position `start`, on the device: `raw` `[B, hi, q, S']` are the indexer dot products
/// over the candidate prefix (against the codes for 8-bit keys, whose per-position `scales`
/// `[B, S, 1]` apply after the ReLU; any float tensor otherwise), `w` `[B, T, hi]` the indexer
/// head weights of the whole chunk. Writes each query's picked blocks into `picked` `[B, T, topk]`
/// and their number into `count` `[B, T]` (both i32) in place.
#[allow(clippy::too_many_arguments)]
pub fn retrieval_select(
    raw: Tensor<4>,
    w: Tensor<3>,
    scales: Tensor<3>,
    picked: &Tensor<3, Int>,
    count: &Tensor<2, Int>,
    start: usize,
    t0: usize,
    dims: RetrievalDims,
) {
    drop(<Dispatch as NcmKernels>::ncm_retrieval_select(
        raw.into_dispatch(),
        w.into_dispatch(),
        scales.into_dispatch(),
        picked.clone().into_dispatch(),
        count.clone().into_dispatch(),
        start,
        t0,
        dims,
    ));
}

/// Sparse prefill attention of the queries `q` `[B, H, T, l + dr]` (absorbed, scale folded in)
/// at absolute positions `start ..` over the cache `kv` `[B, S, l + dr]`: each attends to its
/// `count` `picked` blocks (from [`retrieval_select`]) and its local window. Returns the
/// normalised latent sums `[B, T, H, l]` before the value up-projection.
pub fn retrieval_prefill_attend(
    q: Tensor<4>,
    kv: &Tensor<3>,
    picked: Tensor<3, Int>,
    count: Tensor<2, Int>,
    start: usize,
    dims: RetrievalDims,
) -> Tensor<4> {
    let out = <Dispatch as NcmKernels>::ncm_retrieval_prefill_attend(
        q.into_dispatch(),
        kv.clone().into_dispatch(),
        picked.into_dispatch(),
        count.into_dispatch(),
        start,
        dims,
    );
    Tensor::from_dispatch(out)
}

/// Sparse retrieval decode of `t` new positions per stream from the device tensor `position`
/// (`[1]` or one per batch row, i32: each stream's first new position; negative marks an idle
/// pool row) and the layer's input projection `proj` `[B, t, W]` (`t` small: a decode step, a
/// verify pass, a few speculative tokens; causal within each stream's rows), with the RoPE
/// tables one per query row `[B t, 1, 1, dr]` (or one for all when `B t` is 1): writes the position's entry
/// into the cache in place (`kv` `[B, S, l + dr]` and the indexer `keys`, whoever else holds them),
/// selects blocks with the indexer on the device and attends over them and the local window (or
/// the whole context when it has no more candidates than `topk`, or in dense mode). Returns the
/// gated attention output `[B, 1, h dv]` before the output projection. `norms` are the q,
/// latent, RoPE-key and indexer-key RMSNorm weights; `rope` the cos and sin tables of the
/// position; `wuk`, `wuv` the latent up-projections. Every launch is the same for every
/// position, so the call can be captured into a CUDA graph.
#[allow(clippy::too_many_arguments)]
pub fn retrieval_decode(
    proj: Tensor<3>,
    norms: [Tensor<1>; 4],
    rope: (Tensor<4>, Tensor<4>),
    wuk: Tensor<2>,
    wuv: Tensor<2>,
    kv: &Tensor<3>,
    keys: &crate::retrieval::IndexKeys,
    position: &Tensor<1, Int>,
    dims: RetrievalDims,
) -> Tensor<3> {
    use crate::retrieval::IndexKeys;
    let [q, latent, rope_key, index] = norms;
    // The kernels read only the tensors of the cache's key format; the other arguments are
    // stand-ins of the right kind.
    let (keys, codes, scales) = match keys {
        IndexKeys::Float(k) => (k.clone(), position.clone().reshape([1, 1, 1]), k.clone()),
        IndexKeys::Int8 { codes, scales } => (scales.clone(), codes.clone(), scales.clone()),
    };
    // `per` new positions per stream: one query row each, cache row `b / per`.
    let [rows, per, width] = proj.dims();
    let proj = proj.reshape([rows * per, 1, width]);
    let out = <Dispatch as NcmKernels>::ncm_retrieval_decode(
        proj.into_dispatch(),
        q.into_dispatch(),
        latent.into_dispatch(),
        rope_key.into_dispatch(),
        index.into_dispatch(),
        rope.0.into_dispatch(),
        rope.1.into_dispatch(),
        wuk.into_dispatch(),
        wuv.into_dispatch(),
        kv.clone().into_dispatch(),
        keys.into_dispatch(),
        codes.into_dispatch(),
        scales.into_dispatch(),
        position.clone().into_dispatch(),
        per,
        dims,
    );
    let out: Tensor<3> = Tensor::from_dispatch(out);
    let hv = out.dims()[2];
    out.reshape([rows, per, hv])
}

/// `x.argmax(D - 1)` for `x` `[..., n]` in one kernel launch (one cube per row); the result has
/// int dtype i32, Burn's on CUDA.
pub fn argmax_last<const D: usize>(x: Tensor<D>) -> Tensor<D, Int> {
    let mut shape = x.dims();
    let n = shape[D - 1];
    let rows = shape.iter().product::<usize>() / n;
    let out = <Dispatch as NcmKernels>::ncm_argmax(x.reshape([rows, n]).into_dispatch());
    shape[D - 1] = 1;
    Tensor::<2, Int>::from_dispatch(out).reshape(shape)
}

/// Writes `src` into `dst` in place at offset `at` along `axis` (`dst[.., at + i, ..] =
/// src[.., i, ..]`), whoever else holds `dst`'s buffer: a captured graph keeps reading the same
/// buffer, where `slice_assign` would copy it away. The caller answers for any other holder that
/// expects the old values.
pub fn assign_into<const D: usize>(dst: &Tensor<D>, src: Tensor<D>, axis: usize, at: usize) {
    let dst = dst.clone().into_dispatch();
    drop(<Dispatch as NcmKernels>::ncm_assign(dst, src.into_dispatch(), axis, at));
}

/// [`assign_into`] at the offset held by the device tensor `at` (`[1]`, i32) rather than a launch
/// argument: a captured graph writes wherever the host last put the position.
pub fn assign_into_at<const D: usize>(
    dst: &Tensor<D>,
    src: Tensor<D>,
    axis: usize,
    at: &Tensor<1, Int>,
) {
    let (dst, at) = (dst.clone().into_dispatch(), at.clone().into_dispatch());
    drop(<Dispatch as NcmKernels>::ncm_assign_at(dst, src.into_dispatch(), axis, at));
}

/// RMSNorm of `x` `[..., d]` over its last axis with weight `gamma` `[d]` in one kernel, as
/// `burn::nn::RmsNorm` computes it at the run dtype (only the order of the f32 sum differs).
pub fn rms_norm<const D: usize>(x: Tensor<D>, gamma: Tensor<1>, eps: f64) -> Tensor<D> {
    let dims = x.dims();
    let d = dims[D - 1];
    let x = x.reshape([dims.iter().product::<usize>() / d, d]);
    let y = <Dispatch as NcmKernels>::ncm_rms_norm(x.into_dispatch(), gamma.into_dispatch(), eps);
    Tensor::<2>::from_dispatch(y).reshape(dims)
}

/// The residual add `s = x + delta` and the RMSNorm of `s` (as [`rms_norm`]) in one kernel;
/// returns `(s, norm(s))`.
pub fn add_rms_norm<const D: usize>(
    x: Tensor<D>,
    delta: Tensor<D>,
    gamma: Tensor<1>,
    eps: f64,
) -> (Tensor<D>, Tensor<D>) {
    let dims = x.dims();
    let d = dims[D - 1];
    let rows = dims.iter().product::<usize>() / d;
    let (x, delta) = (x.reshape([rows, d]), delta.reshape([rows, d]));
    let out = <Dispatch as NcmKernels>::ncm_add_rms_norm(
        x.into_dispatch(),
        delta.into_dispatch(),
        gamma.into_dispatch(),
        eps,
    );
    let out = Tensor::<3>::from_dispatch(out);
    (out.clone().narrow(0, 0, 1).reshape(dims), out.narrow(0, 1, 1).reshape(dims))
}

/// `x` itself when its layout is packed row-major, otherwise a packed copy (cubecl pitches the
/// rows of new buffers, and the in-place kernels index their caches as packed).
pub fn packed<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as NcmKernels>::ncm_packed(x.into_dispatch()))
}

/// [`packed`] for int tensors: `x` itself when packed row-major, otherwise a packed copy. The
/// quantised layers' codes go through it once at load, so the kernels read them contiguously.
pub fn packed_int<const D: usize>(x: Tensor<D, Int>) -> Tensor<D, Int> {
    Tensor::from_dispatch(<Dispatch as NcmKernels>::ncm_packed_int(x.into_dispatch()))
}

/// [`assign_into`] for int tensors of the same dtype (i32).
pub fn assign_int_into<const D: usize>(
    dst: &Tensor<D, Int>,
    src: Tensor<D, Int>,
    axis: usize,
    at: usize,
) {
    let dst = dst.clone().into_dispatch();
    drop(<Dispatch as NcmKernels>::ncm_assign_int(dst, src.into_dispatch(), axis, at));
}

/// `x W` for `x` `[.., K]` with at most eight rows in all and `w` `[K, N]` (row-major, or the
/// transpose of a row-major `[N, K]`), as bandwidth-bound matrix-vector kernels.
pub fn gemv<const D: usize>(x: Tensor<D>, w: Tensor<2>) -> Tensor<D> {
    let mut shape = x.dims();
    let k = shape[D - 1];
    let rows = shape.iter().product::<usize>() / k;
    debug_assert!(rows <= gemv::MAX_ROWS, "gemv takes at most {} rows", gemv::MAX_ROWS);
    shape[D - 1] = w.dims()[1];
    let counters = crate::mlp_fused::counters(&x.device()).into_dispatch();
    let y = <Dispatch as NcmKernels>::ncm_gemv(
        x.reshape([rows, k]).into_dispatch(),
        w.into_dispatch(),
        counters,
    );
    Tensor::<2>::from_dispatch(y).reshape(shape)
}

/// Whether [`gemv`] takes an input of `rows` rows.
pub fn gemv_rows_ok(rows: usize) -> bool {
    rows <= gemv::MAX_ROWS
}

/// `x W` for `x` `[.., K]` with at most [`gemm_small_rows_ok`] rows in all and `w` `[K, N]`
/// (row-major, or the transpose of a row-major `[N, K]`): the small-M tiled GEMM for steps too
/// big for the GEMV kernels and too small for a full GEMM to read the weight efficiently
/// (batched slot steps, verify passes, short prefill pieces).
pub fn gemm_small<const D: usize>(x: Tensor<D>, w: Tensor<2>) -> Tensor<D> {
    let mut shape = x.dims();
    let k = shape[D - 1];
    let rows = shape.iter().product::<usize>() / k;
    debug_assert!(gemm_small_rows_ok(rows), "gemm_small takes 1 ..= {} rows", gemv::GEMM_ROWS);
    shape[D - 1] = w.dims()[1];
    let y = <Dispatch as NcmKernels>::ncm_gemm_small(
        x.reshape([rows, k]).into_dispatch(),
        w.into_dispatch(),
    );
    Tensor::<2>::from_dispatch(y).reshape(shape)
}

/// Whether [`gemm_small`] takes an input of `rows` rows.
pub fn gemm_small_rows_ok(rows: usize) -> bool {
    (1..=gemv::GEMM_ROWS).contains(&rows)
}

/// `x` `[M, d_in]` times a quantised weight (`qweight` `[d_out, words]` i32, `scales`
/// `[d_out, groups]` f32, in `format`): one dequantise-and-multiply GEMV kernel for up to
/// [`GEMV_ROWS`](crate::quant::GEMV_ROWS) rows (decode), the small-M quantised GEMM (weight
/// tiles decoded in shared memory) up to 64 rows, else the weight decoded at `x`'s dtype and
/// Burn's matmul (long prefill). Codes and scales are only read, so the call can be captured into
/// a CUDA graph.
pub fn qmatmul(
    x: Tensor<2>,
    qweight: Tensor<2, Int>,
    scales: Tensor<2>,
    d_in: usize,
    format: crate::quant::Format,
) -> Tensor<2> {
    let group_words = format.group_len(d_in) / format.per_word();
    if x.dims()[0] <= crate::quant::GEMV_ROWS {
        let y = <Dispatch as NcmKernels>::ncm_qgemv(
            x.into_dispatch(),
            qweight.into_dispatch(),
            scales.into_dispatch(),
            d_in,
            format.bits,
            group_words,
        );
        return Tensor::from_dispatch(y);
    }
    if x.dims()[0] <= quant::QGEMM_ROWS {
        let y = <Dispatch as NcmKernels>::ncm_qgemm_small(
            x.into_dispatch(),
            qweight.into_dispatch(),
            scales.into_dispatch(),
            d_in,
            format.bits,
            group_words,
        );
        return Tensor::from_dispatch(y);
    }
    let w = <Dispatch as NcmKernels>::ncm_dequant(
        qweight.into_dispatch(),
        scales.into_dispatch(),
        d_in,
        format.bits,
        group_words,
        x.dtype(),
    );
    x.matmul(Tensor::from_dispatch(w))
}

/// Version directory of the on-disk kernel cache: the crate version, the CubeCL release and a
/// hash of this crate's sources (cached kernels are keyed by name and launch settings, not by
/// their code, so another build's cache must never be read).
pub fn kernel_cache_version() -> String {
    format!("ncm-{}-cubecl-0.11.4-{}", env!("CARGO_PKG_VERSION"), env!("NCM_SOURCE_HASH"))
}

/// The default root of the on-disk kernel cache: the user's cache directory (`LOCALAPPDATA` on
/// Windows, `XDG_CACHE_HOME` or `~/.cache` elsewhere), under `ncm/kernels`.
pub fn default_kernel_cache_root() -> Option<std::path::PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))?;
    Some(base.join("ncm").join("kernels"))
}

/// Keeps compiled CUDA kernels on disk across processes, under `root` (default
/// [`default_kernel_cache_root`]) in a directory for this build ([`kernel_cache_version`]), so
/// a second process skips CubeCL's code generation for every kernel the first one compiled.
/// Call it before the first CUDA device is used: CubeCL's configuration is set once per process,
/// so after that (or after an earlier call) it does nothing. Returns the cache directory when it
/// took effect.
pub fn enable_kernel_cache(root: Option<std::path::PathBuf>) -> Option<std::path::PathBuf> {
    use burn_cubecl::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
    let dir = root.or_else(default_kernel_cache_root)?.join(kernel_cache_version());
    std::fs::create_dir_all(&dir).ok()?;
    // Whatever cubecl.toml and the CUBECL_* variables say, with the cache turned on there.
    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    config.environment.path = CacheConfig::Directory(dir.clone());
    CubeClRuntimeConfig::try_set(config).then_some(dir)
}

/// The id of the device buffer behind a dispatch tensor (cubecl tensors; None elsewhere).
fn dispatch_buffer_id(t: burn::backend::DispatchTensor) -> Option<usize> {
    use burn::backend::{BackendTensor, DispatchTensorKind};
    let handle = match t.kind {
        DispatchTensorKind::Cube(BackendTensor::Float(c)) => c.handle,
        DispatchTensorKind::Cube(BackendTensor::Int(c)) => c.handle,
        _ => return None,
    };
    Some(handle.memory.descriptor().id.value)
}

/// The id of the device buffer behind `t` (cubecl tensors; None elsewhere): views of one
/// buffer share it, so it tells whether a view still aliases the buffer it was cut from.
pub fn buffer_id<const D: usize>(t: &Tensor<D>) -> Option<usize> {
    dispatch_buffer_id(t.clone().into_dispatch())
}

/// [`buffer_id`] of an int tensor.
pub fn int_buffer_id<const D: usize>(t: &Tensor<D, Int>) -> Option<usize> {
    dispatch_buffer_id(t.clone().into_dispatch())
}

#[cfg(test)]
mod cache_tests {
    #[test]
    fn kernel_cache_version_names_this_build() {
        let version = super::kernel_cache_version();
        assert!(version.starts_with(&format!("ncm-{}-cubecl-0.11.4-", env!("CARGO_PKG_VERSION"))));
        let hash = version.rsplit('-').next().expect("a hash");
        assert_eq!(hash.len(), 16);
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn default_kernel_cache_root_is_under_ncm_kernels() {
        if let Some(root) = super::default_kernel_cache_root() {
            assert!(root.ends_with(std::path::Path::new("ncm").join("kernels")));
        }
    }
}

// ------------------------------------------------------------------------- training kernels

/// Kernels with their own backward, for training. The hybrid's memory attention,
/// memory-efficient ([`memattn`]): see [`memory_attention`]; with `Autodiff` its backward
/// recomputes the scores and nothing of size rows x keys is kept. The gated delta rule's state
/// scan: see [`delta_states`].
#[backend_extension(Cube, Autodiff: cfg(feature = "train"))]
pub trait NcmTrainKernels: Backend {
    /// See [`memory_attention`].
    #[allow(clippy::too_many_arguments)]
    fn ncm_memory_attention(
        q: FloatTensor<Self>,
        sk: FloatTensor<Self>,
        sv: FloatTensor<Self>,
        ek: FloatTensor<Self>,
        ev: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        win: IntTensor<Self>,
        groups: usize,
        nb: usize,
    ) -> FloatTensor<Self>;

    /// See [`delta_states`].
    fn ncm_delta_states(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        state: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    /// See [`cross_entropy_rows`].
    fn ncm_cross_entropy(logits: FloatTensor<Self>, targets: IntTensor<Self>) -> FloatTensor<Self>;

    /// See [`delta_rule_recompute`].
    fn ncm_delta_rule_recompute(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        g: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        chunk: usize,
    ) -> FloatTensor<Self>;

    /// See [`flash_attention`]. `sel` is ignored (any i32 tensor) unless `has_sel`.
    #[allow(clippy::too_many_arguments)]
    fn ncm_flash_attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        sel: IntTensor<Self>,
        groups: usize,
        start: usize,
        window: usize,
        local: usize,
        block: usize,
        has_sel: bool,
        scale: f32,
    ) -> FloatTensor<Self>;
}

/// Column group of the trainable state scan for value width `dv`: up to
/// [`delta::SCAN_COLUMNS`] columns per cube, a power of two dividing `dv`.
fn states_group(dv: usize) -> usize {
    let mut g = delta::SCAN_COLUMNS;
    while !dv.is_multiple_of(g) {
        g /= 2;
    }
    g
}

/// [`delta::delta_states_kernel`]: `S_0 ..= S_N` `[BH, N + 1, dk, dv]` from `a` `[BH, N, dk,
/// dk]`, `b` `[BH, N, dk, dv]` and the initial `state` `[BH, dk, dv]`.
fn delta_states_forward(a: &CubeTensor, b: &CubeTensor, state: &CubeTensor) -> CubeTensor {
    let [bh, n, dk, dv] = b.meta.shape().dims::<4>();
    // The kernels launch unchecked and the output takes `state`'s dtype: a mismatch would be
    // misread, not rejected.
    assert!(
        a.dtype == b.dtype && b.dtype == state.dtype,
        "delta_states: one dtype for a, b, state"
    );
    assert!(bh > 0 && n > 0 && dk > 0 && dv > 0, "delta_states: empty dimension");
    assert_eq!(a.meta.shape().dims::<4>(), [bh, n, dk, dk], "delta_states: a is [BH, N, dk, dk]");
    assert_eq!(state.meta.shape().dims::<3>(), [bh, dk, dv], "delta_states: state is [BH, dk, dv]");
    let g = states_group(dv);
    let out = empty_like(state, vec![bh, n + 1, dk, dv]);
    unsafe {
        delta::delta_states_kernel::launch_unchecked(
            &state.client,
            CubeCount::Static((bh * dv / g) as u32, 1, 1),
            CubeDim::new_1d(delta::SCAN_CUBE as u32),
            a.clone().into_tensor_arg(),
            b.clone().into_tensor_arg(),
            state.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            n,
            dv / g,
            dk,
            dv,
            g,
            elem(state.dtype),
        );
    }
    out
}

/// The backward of [`delta_states_forward`]: gradients of `a`, `b` and `state` from the
/// states `states` (its output) and their gradient `gs`.
#[cfg(feature = "train")]
fn delta_states_backward(a: &CubeTensor, states: &CubeTensor, gs: CubeTensor) -> [CubeTensor; 3] {
    use burn::backend::Slice;
    use burn::backend::ops::FloatTensorOps;
    let [bh, n1, dk, dv] = states.meta.shape().dims::<4>();
    let n = n1 - 1;
    let g = states_group(dv);
    let lam = empty_like(states, vec![bh, n1, dk, dv]);
    unsafe {
        delta::delta_states_bwd_kernel::launch_unchecked(
            &states.client,
            CubeCount::Static((bh * dv / g) as u32, 1, 1),
            CubeDim::new_1d(delta::SCAN_CUBE as u32),
            a.clone().into_tensor_arg(),
            gs.into_tensor_arg(),
            lam.clone().into_tensor_arg(),
            n,
            dv / g,
            dk,
            dv,
            g,
            elem(states.dtype),
        );
    }
    let all = Slice::new(0, None, 1);
    let range = |lo: usize, hi: usize| Slice::new(lo as isize, Some(hi as isize), 1);
    let rows = |x: &CubeTensor, lo: usize, hi: usize| {
        CubeBackend::float_slice(x.clone(), &[all, range(lo, hi), all, all])
    };
    // dB_i = lam_{i+1}, dA_i = lam_{i+1} S_i^T, d state = lam_0.
    let db = rows(&lam, 1, n1);
    let prev = CubeBackend::float_swap_dims(rows(states, 0, n), 2, 3);
    let da = CubeBackend::float_matmul(db.clone(), prev);
    let ds = CubeBackend::float_reshape(rows(&lam, 0, 1), [bh, dk, dv].into());
    [da, db, ds]
}

/// Dimensions of one memory-attention call.
#[derive(Clone, Copy, Debug)]
struct MemDims {
    b: usize,
    kvh: usize,
    rows: usize,
    d: usize,
    groups: usize,
    nb: usize,
    qp: usize,
    e: usize,
}

impl MemDims {
    fn of(q: &CubeTensor, ek: &CubeTensor, groups: usize, nb: usize) -> Self {
        let [b, kvh, rows, d] = q.meta.shape().dims::<4>();
        let nq = rows / groups;
        let e = ek.meta.shape().dims::<4>()[2] / nb;
        Self { b, kvh, rows, d, groups, nb, qp: nq / nb, e }
    }

    fn row_cubes(&self) -> usize {
        self.b * self.kvh * self.groups * self.nb * self.qp.div_ceil(memattn::TQ)
    }
}

/// The forward: the output `[B, KVH, R, d]` and the rows' log-sum-exp `[B KVH R]` (f32).
#[allow(clippy::too_many_arguments)]
fn mem_attn_forward(
    q: &CubeTensor,
    sk: &CubeTensor,
    sv: &CubeTensor,
    ek: &CubeTensor,
    ev: &CubeTensor,
    bias: &CubeTensor,
    win: &CubeTensor,
    m: MemDims,
) -> (CubeTensor, CubeTensor) {
    let out = empty_like(q, vec![m.b, m.kvh, m.rows, m.d]);
    let lse = scratch(q, vec![m.b * m.kvh * m.rows], DType::F32);
    let dtype = elem(q.dtype);
    unsafe {
        memattn::mem_attn_fwd_kernel::launch_unchecked(
            &q.client,
            CubeCount::Static(m.row_cubes() as u32, 1, 1),
            CubeDim::new_1d(memattn::CUBE as u32),
            q.clone().into_tensor_arg(),
            sk.clone().into_tensor_arg(),
            sv.clone().into_tensor_arg(),
            ek.clone().into_tensor_arg(),
            ev.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            win.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            lse.clone().into_tensor_arg(),
            m.kvh,
            m.groups,
            m.nb,
            m.qp,
            m.e,
            m.d,
            dtype,
        );
    }
    (out, lse)
}

/// The backward: gradients of `q`, `sk`, `sv`, `ek`, `ev` from the output's gradient `dout`.
#[allow(clippy::too_many_arguments)]
fn mem_attn_backward(
    q: &CubeTensor,
    sk: &CubeTensor,
    sv: &CubeTensor,
    ek: &CubeTensor,
    ev: &CubeTensor,
    bias: &CubeTensor,
    win: &CubeTensor,
    out: &CubeTensor,
    lse: &CubeTensor,
    dout: CubeTensor,
    m: MemDims,
) -> [CubeTensor; 5] {
    let dout = burn_cubecl::kernel::into_contiguous(dout);
    let dtype = elem(q.dtype);
    let count = m.b * m.kvh * m.rows;
    let dd = scratch(q, vec![count], DType::F32);
    let dq = empty_like(q, vec![m.b, m.kvh, m.rows, m.d]);
    let n = sk.meta.shape().dims::<4>()[2];
    let ne = ek.meta.shape().dims::<4>()[2];
    let dsk = empty_like(q, vec![m.b, m.kvh, n, m.d]);
    let dsv = empty_like(q, vec![m.b, m.kvh, n, m.d]);
    let dek = empty_like(q, vec![m.b, m.kvh, ne, m.d]);
    let dev = empty_like(q, vec![m.b, m.kvh, ne, m.d]);
    let client = q.client.clone();
    unsafe {
        memattn::mem_attn_rowdot_kernel::launch_unchecked(
            &client,
            CubeCount::Static(count.div_ceil(memattn::CUBE) as u32, 1, 1),
            CubeDim::new_1d(memattn::CUBE as u32),
            dout.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            dd.clone().into_tensor_arg(),
            count,
            m.d,
            dtype,
        );
        memattn::mem_attn_dq_kernel::launch_unchecked(
            &client,
            CubeCount::Static(m.row_cubes() as u32, 1, 1),
            CubeDim::new_1d(memattn::CUBE as u32),
            q.clone().into_tensor_arg(),
            sk.clone().into_tensor_arg(),
            sv.clone().into_tensor_arg(),
            ek.clone().into_tensor_arg(),
            ev.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            win.clone().into_tensor_arg(),
            dout.clone().into_tensor_arg(),
            lse.clone().into_tensor_arg(),
            dd.clone().into_tensor_arg(),
            dq.clone().into_tensor_arg(),
            m.kvh,
            m.groups,
            m.nb,
            m.qp,
            m.e,
            m.d,
            dtype,
        );
        let sources = [(0u32, sk, sv, &dsk, &dsv, n), (1u32, ek, ev, &dek, &dev, ne)];
        for (src, k, v, dk, dv, keys) in sources {
            if keys == 0 {
                continue;
            }
            let cubes = m.b * m.kvh * keys.div_ceil(memattn::TK);
            memattn::mem_attn_dkv_kernel::launch_unchecked(
                &client,
                CubeCount::Static(cubes as u32, 1, 1),
                CubeDim::new_1d(memattn::CUBE as u32),
                q.clone().into_tensor_arg(),
                k.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                bias.clone().into_tensor_arg(),
                win.clone().into_tensor_arg(),
                dout.clone().into_tensor_arg(),
                lse.clone().into_tensor_arg(),
                dd.clone().into_tensor_arg(),
                dk.clone().into_tensor_arg(),
                dv.clone().into_tensor_arg(),
                m.kvh,
                m.groups,
                m.nb,
                m.qp,
                m.e,
                keys,
                src,
                m.d,
                dtype,
            );
        }
    }
    [dq, dsk, dsv, dek, dev]
}

/// Dimensions and masking of one flash-attention call ([`flash`]).
#[derive(Clone, Copy, Debug)]
struct FlashDims {
    b: usize,
    kvh: usize,
    groups: usize,
    t: usize,
    keys: usize,
    dq: usize,
    dv: usize,
    start: usize,
    window: usize,
    local: usize,
    block: usize,
    has_sel: bool,
    scale: f32,
}

impl FlashDims {
    #[allow(clippy::too_many_arguments)]
    fn of(
        q: &CubeTensor,
        k: &CubeTensor,
        v: &CubeTensor,
        sel: &CubeTensor,
        groups: usize,
        start: usize,
        window: usize,
        local: usize,
        block: usize,
        has_sel: bool,
        scale: f32,
    ) -> Self {
        let [b, kvh, rows, dq] = q.meta.shape().dims::<4>();
        let [kb, kk, keys, kd] = k.meta.shape().dims::<4>();
        let [vb, vk, vkeys, dv] = v.meta.shape().dims::<4>();
        // The kernels launch unchecked: shapes and dtypes are checked here.
        assert!(q.dtype == k.dtype && k.dtype == v.dtype, "flash_attention: one dtype for q, k, v");
        assert_eq!(sel.dtype, DType::I32, "flash_attention: sel is i32");
        assert!(groups > 0 && rows.is_multiple_of(groups), "flash_attention: rows / groups");
        assert_eq!([kb, kk, kd], [b, kvh, dq], "flash_attention: k is [B, KVH, S, dq]");
        assert_eq!([vb, vk, vkeys], [b, kvh, keys], "flash_attention: v is [B, KVH, S, dv]");
        assert!(flash_attention_fits(dq, dv), "flash_attention: head widths {dq}, {dv}");
        let t = rows / groups;
        assert!(t > 0 && keys > 0, "flash_attention: empty dimension");
        if has_sel {
            let [sb, st, nb] = sel.meta.shape().dims::<3>();
            assert!(block > 0, "flash_attention: block");
            assert_eq!([sb, st], [b, t], "flash_attention: sel is [B, T, nb]");
            assert!(nb >= keys.div_ceil(block), "flash_attention: sel covers every block");
        }
        Self { b, kvh, groups, t, keys, dq, dv, start, window, local, block, has_sel, scale }
    }

    fn row_cubes(&self) -> usize {
        self.b * self.kvh * self.groups * self.t.div_ceil(flash::TQ)
    }

    fn rows(&self) -> usize {
        self.groups * self.t
    }
}

/// The forward: the output `[B, KVH, R, dv]` and the rows' log-sum-exp `[B KVH R]` (f32).
fn flash_forward(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    sel: &CubeTensor,
    f: FlashDims,
) -> (CubeTensor, CubeTensor) {
    let out = empty_like(q, vec![f.b, f.kvh, f.rows(), f.dv]);
    let lse = scratch(q, vec![f.b * f.kvh * f.rows()], DType::F32);
    unsafe {
        flash::flash_fwd_kernel::launch_unchecked(
            &q.client,
            CubeCount::Static(f.row_cubes() as u32, 1, 1),
            CubeDim::new_1d(flash::CUBE as u32),
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            sel.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            lse.clone().into_tensor_arg(),
            f.kvh,
            f.groups,
            f.t,
            f.keys,
            f.start,
            f.window,
            f.local,
            f.block.max(1),
            f.has_sel as u32,
            f.scale,
            f.dq,
            f.dv,
            elem(q.dtype),
        );
    }
    (out, lse)
}

/// The backward: gradients of `q`, `k`, `v` from the output's gradient `dout`.
#[cfg(feature = "train")]
#[allow(clippy::too_many_arguments)]
fn flash_backward(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    sel: &CubeTensor,
    out: &CubeTensor,
    lse: &CubeTensor,
    dout: CubeTensor,
    f: FlashDims,
) -> [CubeTensor; 3] {
    let dout = burn_cubecl::kernel::into_contiguous(dout);
    let dtype = elem(q.dtype);
    let count = f.b * f.kvh * f.rows();
    let dd = scratch(q, vec![count], DType::F32);
    let dq = empty_like(q, vec![f.b, f.kvh, f.rows(), f.dq]);
    let dk = empty_like(q, vec![f.b, f.kvh, f.keys, f.dq]);
    let dv = empty_like(q, vec![f.b, f.kvh, f.keys, f.dv]);
    let client = q.client.clone();
    let block = f.block.max(1);
    let has_sel = f.has_sel as u32;
    unsafe {
        memattn::mem_attn_rowdot_kernel::launch_unchecked(
            &client,
            CubeCount::Static(count.div_ceil(memattn::CUBE) as u32, 1, 1),
            CubeDim::new_1d(memattn::CUBE as u32),
            dout.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            dd.clone().into_tensor_arg(),
            count,
            f.dv,
            dtype,
        );
        flash::flash_dq_kernel::launch_unchecked(
            &client,
            CubeCount::Static(f.row_cubes() as u32, 1, 1),
            CubeDim::new_1d(flash::CUBE as u32),
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            sel.clone().into_tensor_arg(),
            dout.clone().into_tensor_arg(),
            lse.clone().into_tensor_arg(),
            dd.clone().into_tensor_arg(),
            dq.clone().into_tensor_arg(),
            f.kvh,
            f.groups,
            f.t,
            f.keys,
            f.start,
            f.window,
            f.local,
            block,
            has_sel,
            f.scale,
            f.dq,
            f.dv,
            dtype,
        );
        let cubes = f.b * f.kvh * f.keys.div_ceil(flash::TK);
        flash::flash_dkv_kernel::launch_unchecked(
            &client,
            CubeCount::Static(cubes as u32, 1, 1),
            CubeDim::new_1d(flash::CUBE as u32),
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            sel.clone().into_tensor_arg(),
            dout.into_tensor_arg(),
            lse.clone().into_tensor_arg(),
            dd.into_tensor_arg(),
            dk.clone().into_tensor_arg(),
            dv.clone().into_tensor_arg(),
            f.kvh,
            f.groups,
            f.t,
            f.keys,
            f.start,
            f.window,
            f.local,
            block,
            has_sel,
            f.scale,
            f.dq,
            f.dv,
            dtype,
        );
    }
    [dq, dk, dv]
}

/// [`crate::delta::delta_rule_chunked`] from a zero state: the outputs `[B, H, T, dv]`.
fn delta_rule_zero_state(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    chunk: usize,
) -> Tensor<4> {
    let [b, h, _, dk] = q.dims();
    let dv = v.dims()[3];
    let dtype = burn::tensor::FloatDType::from(q.dtype());
    let state = Tensor::<4>::zeros([b, h, dk, dv], &q.device()).cast(dtype);
    crate::delta::delta_rule_chunked(q, k, v, g, beta, state, chunk).0
}

/// The forward of [`delta_rule_recompute`] on plain CUDA tensors: no graph, so none of the
/// chunk algebra's intermediates outlives the call.
fn delta_recompute_forward(
    q: &CubeTensor,
    k: &CubeTensor,
    v: &CubeTensor,
    g: &CubeTensor,
    beta: &CubeTensor,
    chunk: usize,
) -> CubeTensor {
    let t4 = |x: &CubeTensor| Tensor::<4>::from_primitive::<CubeBackend>(x.clone());
    let t3 = |x: &CubeTensor| Tensor::<3>::from_primitive::<CubeBackend>(x.clone());
    let out = delta_rule_zero_state(t4(q), t4(k), t4(v), t3(g), t3(beta), chunk);
    out.try_into_primitive::<CubeBackend>().expect("a CUDA tensor")
}

/// Per-row cross-entropy and log-sum-exp `[N]` (f32 both) of `logits` `[N, V]` against
/// `targets` `[N]` (i32).
fn xent_forward(logits: &CubeTensor, targets: &CubeTensor) -> (CubeTensor, CubeTensor) {
    let [n, vocab] = logits.meta.shape().dims::<2>();
    assert_eq!(targets.meta.shape().dims::<1>(), [n], "cross_entropy: one target per row");
    assert_eq!(targets.dtype, DType::I32, "cross_entropy: i32 targets");
    let loss = scratch(logits, vec![n], DType::F32);
    let lse = scratch(logits, vec![n], DType::F32);
    unsafe {
        xent::xent_fwd_kernel::launch_unchecked(
            &logits.client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(xent::CUBE as u32),
            logits.clone().into_tensor_arg(),
            targets.clone().into_tensor_arg(),
            loss.clone().into_tensor_arg(),
            lse.clone().into_tensor_arg(),
            vocab,
            elem(logits.dtype),
        );
    }
    (loss, lse)
}

/// The logits' gradient of [`xent_forward`] from the rows' incoming gradient `dloss` `[N]` (f32).
#[cfg(feature = "train")]
fn xent_backward(
    logits: &CubeTensor,
    targets: &CubeTensor,
    lse: &CubeTensor,
    dloss: CubeTensor,
) -> CubeTensor {
    let [n, vocab] = logits.meta.shape().dims::<2>();
    assert_eq!(dloss.dtype, DType::F32, "cross_entropy: f32 loss gradient");
    let dlogits = empty_like(logits, vec![n, vocab]);
    unsafe {
        xent::xent_bwd_kernel::launch_unchecked(
            &logits.client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(xent::CUBE as u32),
            logits.clone().into_tensor_arg(),
            targets.clone().into_tensor_arg(),
            lse.clone().into_tensor_arg(),
            dloss.into_tensor_arg(),
            dlogits.clone().into_tensor_arg(),
            vocab,
            elem(logits.dtype),
        );
    }
    dlogits
}

impl NcmTrainKernels for CubeBackend {
    fn ncm_memory_attention(
        q: CubeTensor,
        sk: CubeTensor,
        sv: CubeTensor,
        ek: CubeTensor,
        ev: CubeTensor,
        bias: CubeTensor,
        win: CubeTensor,
        groups: usize,
        nb: usize,
    ) -> CubeTensor {
        let m = MemDims::of(&q, &ek, groups, nb);
        mem_attn_forward(&q, &sk, &sv, &ek, &ev, &bias, &win, m).0
    }

    fn ncm_delta_states(a: CubeTensor, b: CubeTensor, state: CubeTensor) -> CubeTensor {
        delta_states_forward(&a, &b, &state)
    }

    fn ncm_cross_entropy(logits: CubeTensor, targets: CubeTensor) -> CubeTensor {
        xent_forward(&logits, &targets).0
    }

    fn ncm_delta_rule_recompute(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        g: CubeTensor,
        beta: CubeTensor,
        chunk: usize,
    ) -> CubeTensor {
        delta_recompute_forward(&q, &k, &v, &g, &beta, chunk)
    }

    fn ncm_flash_attention(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        sel: CubeTensor,
        groups: usize,
        start: usize,
        window: usize,
        local: usize,
        block: usize,
        has_sel: bool,
        scale: f32,
    ) -> CubeTensor {
        let f =
            FlashDims::of(&q, &k, &v, &sel, groups, start, window, local, block, has_sel, scale);
        flash_forward(&q, &k, &v, &sel, f).0
    }
}

#[cfg(feature = "train")]
mod train_autodiff {
    use super::*;
    use burn::backend::Autodiff;
    use burn::backend::autodiff::checkpoint::base::Checkpointer;
    use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
    use burn::backend::autodiff::grads::Gradients;
    use burn::backend::autodiff::ops::{Backward, Ops, OpsKind};

    /// What the backward needs: the inputs, the output and the log-sum-exp (never the scores).
    #[derive(Clone, Debug)]
    struct MemAttnState {
        q: CubeTensor,
        sk: CubeTensor,
        sv: CubeTensor,
        ek: CubeTensor,
        ev: CubeTensor,
        bias: CubeTensor,
        win: CubeTensor,
        out: CubeTensor,
        lse: CubeTensor,
        dims: MemDims,
    }

    #[derive(Debug)]
    struct MemAttn;

    impl Backward<CubeBackend, 5> for MemAttn {
        type State = MemAttnState;

        fn backward(
            self,
            ops: Ops<Self::State, 5>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let s = ops.state;
            let dout = grads.consume::<CubeBackend>(&ops.node);
            let gradients = mem_attn_backward(
                &s.q, &s.sk, &s.sv, &s.ek, &s.ev, &s.bias, &s.win, &s.out, &s.lse, dout, s.dims,
            );
            for (parent, grad) in ops.parents.into_iter().zip(gradients) {
                if let Some(node) = parent {
                    grads.register::<CubeBackend>(node.id, grad);
                }
            }
        }
    }

    impl<C: CheckpointStrategy> NcmTrainKernels for Autodiff<CubeBackend, C> {
        fn ncm_memory_attention(
            q: FloatTensor<Self>,
            sk: FloatTensor<Self>,
            sv: FloatTensor<Self>,
            ek: FloatTensor<Self>,
            ev: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            win: IntTensor<Self>,
            groups: usize,
            nb: usize,
        ) -> FloatTensor<Self> {
            let prep = MemAttn
                .prepare::<C>([q.node(), sk.node(), sv.node(), ek.node(), ev.node()])
                .compute_bound()
                .stateful();
            let (qp, skp, svp, ekp, evp) = (
                q.primitive().clone(),
                sk.primitive().clone(),
                sv.primitive().clone(),
                ek.primitive().clone(),
                ev.primitive().clone(),
            );
            let biasp = bias.primitive().clone();
            let m = MemDims::of(&qp, &ekp, groups, nb);
            let (out, lse) = mem_attn_forward(&qp, &skp, &svp, &ekp, &evp, &biasp, &win, m);
            match prep {
                OpsKind::Tracked(prep) => {
                    let state = MemAttnState {
                        q: qp,
                        sk: skp,
                        sv: svp,
                        ek: ekp,
                        ev: evp,
                        bias: biasp,
                        win,
                        out: out.clone(),
                        lse,
                        dims: m,
                    };
                    prep.finish(state, out)
                }
                OpsKind::UnTracked(prep) => prep.finish(out),
            }
        }

        fn ncm_delta_states(
            a: FloatTensor<Self>,
            b: FloatTensor<Self>,
            state: FloatTensor<Self>,
        ) -> FloatTensor<Self> {
            let prep = DeltaStates
                .prepare::<C>([a.node(), b.node(), state.node()])
                .compute_bound()
                .stateful();
            let ap = a.primitive().clone();
            let out = delta_states_forward(&ap, b.primitive(), state.primitive());
            match prep {
                OpsKind::Tracked(prep) => {
                    prep.finish(DeltaStatesState { a: ap, states: out.clone() }, out)
                }
                OpsKind::UnTracked(prep) => prep.finish(out),
            }
        }

        fn ncm_cross_entropy(
            logits: FloatTensor<Self>,
            targets: IntTensor<Self>,
        ) -> FloatTensor<Self> {
            let prep = Xent.prepare::<C>([logits.node()]).compute_bound().stateful();
            let lp = logits.primitive().clone();
            let (loss, lse) = xent_forward(&lp, &targets);
            match prep {
                OpsKind::Tracked(prep) => prep.finish(XentState { logits: lp, targets, lse }, loss),
                OpsKind::UnTracked(prep) => prep.finish(loss),
            }
        }

        fn ncm_delta_rule_recompute(
            q: FloatTensor<Self>,
            k: FloatTensor<Self>,
            v: FloatTensor<Self>,
            g: FloatTensor<Self>,
            beta: FloatTensor<Self>,
            chunk: usize,
        ) -> FloatTensor<Self> {
            let prep = DeltaRecompute
                .prepare::<C>([q.node(), k.node(), v.node(), g.node(), beta.node()])
                .compute_bound()
                .stateful();
            let inputs = [q, k, v, g, beta].map(|x| x.primitive().clone());
            let [qp, kp, vp, gp, bp] = &inputs;
            let out = delta_recompute_forward(qp, kp, vp, gp, bp, chunk);
            match prep {
                OpsKind::Tracked(prep) => prep.finish(DeltaRecomputeState { inputs, chunk }, out),
                OpsKind::UnTracked(prep) => prep.finish(out),
            }
        }

        fn ncm_flash_attention(
            q: FloatTensor<Self>,
            k: FloatTensor<Self>,
            v: FloatTensor<Self>,
            sel: IntTensor<Self>,
            groups: usize,
            start: usize,
            window: usize,
            local: usize,
            block: usize,
            has_sel: bool,
            scale: f32,
        ) -> FloatTensor<Self> {
            let prep =
                FlashAttn.prepare::<C>([q.node(), k.node(), v.node()]).compute_bound().stateful();
            let (qp, kp, vp) =
                (q.primitive().clone(), k.primitive().clone(), v.primitive().clone());
            let f = FlashDims::of(
                &qp, &kp, &vp, &sel, groups, start, window, local, block, has_sel, scale,
            );
            let (out, lse) = flash_forward(&qp, &kp, &vp, &sel, f);
            match prep {
                OpsKind::Tracked(prep) => prep.finish(
                    FlashState { q: qp, k: kp, v: vp, sel, out: out.clone(), lse, dims: f },
                    out,
                ),
                OpsKind::UnTracked(prep) => prep.finish(out),
            }
        }
    }

    /// What the cross-entropy's backward needs: the logits, targets and log-sum-exp.
    #[derive(Clone, Debug)]
    struct XentState {
        logits: CubeTensor,
        targets: CubeTensor,
        lse: CubeTensor,
    }

    #[derive(Debug)]
    struct Xent;

    impl Backward<CubeBackend, 1> for Xent {
        type State = XentState;

        fn backward(
            self,
            ops: Ops<Self::State, 1>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let s = ops.state;
            let dloss = grads.consume::<CubeBackend>(&ops.node);
            let dlogits = xent_backward(&s.logits, &s.targets, &s.lse, dloss);
            if let [Some(node)] = ops.parents {
                grads.register::<CubeBackend>(node.id, dlogits);
            }
        }
    }

    /// What the recomputed delta rule's backward needs: its inputs only.
    #[derive(Clone, Debug)]
    struct DeltaRecomputeState {
        inputs: [CubeTensor; 5],
        chunk: usize,
    }

    #[derive(Debug)]
    struct DeltaRecompute;

    impl Backward<CubeBackend, 5> for DeltaRecompute {
        type State = DeltaRecomputeState;

        /// Runs the forward again on fresh leaves with a graph of its own, and that graph's
        /// backward from the incoming gradient (Burn runs an inner backward inside a step).
        fn backward(
            self,
            ops: Ops<Self::State, 5>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let s = ops.state;
            let dout = grads.consume::<CubeBackend>(&ops.node);
            let [q, k, v, g, beta] = s.inputs;
            let leaf4 = |x: CubeTensor| {
                Tensor::<4>::from_primitive::<CubeBackend>(x).autodiff().require_grad()
            };
            let leaf3 = |x: CubeTensor| {
                Tensor::<3>::from_primitive::<CubeBackend>(x).autodiff().require_grad()
            };
            let (q, k, v, g, beta) = (leaf4(q), leaf4(k), leaf4(v), leaf3(g), leaf3(beta));
            let out = delta_rule_zero_state(
                q.clone(),
                k.clone(),
                v.clone(),
                g.clone(),
                beta.clone(),
                s.chunk,
            );
            let dout = Tensor::<4>::from_primitive::<CubeBackend>(dout);
            let inner = (out * dout).sum().backward();
            let prim = |x: Option<Tensor<4>>| {
                x.expect("a delta-rule input gradient")
                    .inner()
                    .try_into_primitive::<CubeBackend>()
                    .expect("a CUDA tensor")
            };
            let prim3 = |x: Option<Tensor<3>>| {
                x.expect("a delta-rule input gradient")
                    .inner()
                    .try_into_primitive::<CubeBackend>()
                    .expect("a CUDA tensor")
            };
            let gradients = [
                prim(q.grad(&inner)),
                prim(k.grad(&inner)),
                prim(v.grad(&inner)),
                prim3(g.grad(&inner)),
                prim3(beta.grad(&inner)),
            ];
            for (parent, grad) in ops.parents.into_iter().zip(gradients) {
                if let Some(node) = parent {
                    grads.register::<CubeBackend>(node.id, grad);
                }
            }
        }
    }

    /// What the flash attention's backward needs: the inputs, the output and the log-sum-exp.
    #[derive(Clone, Debug)]
    struct FlashState {
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        sel: CubeTensor,
        out: CubeTensor,
        lse: CubeTensor,
        dims: FlashDims,
    }

    #[derive(Debug)]
    struct FlashAttn;

    impl Backward<CubeBackend, 3> for FlashAttn {
        type State = FlashState;

        fn backward(
            self,
            ops: Ops<Self::State, 3>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let s = ops.state;
            let dout = grads.consume::<CubeBackend>(&ops.node);
            let gradients = flash_backward(&s.q, &s.k, &s.v, &s.sel, &s.out, &s.lse, dout, s.dims);
            for (parent, grad) in ops.parents.into_iter().zip(gradients) {
                if let Some(node) = parent {
                    grads.register::<CubeBackend>(node.id, grad);
                }
            }
        }
    }

    /// What the state scan's backward needs: the transitions and the states.
    #[derive(Clone, Debug)]
    struct DeltaStatesState {
        a: CubeTensor,
        states: CubeTensor,
    }

    #[derive(Debug)]
    struct DeltaStates;

    impl Backward<CubeBackend, 3> for DeltaStates {
        type State = DeltaStatesState;

        fn backward(
            self,
            ops: Ops<Self::State, 3>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let s = ops.state;
            let gs = grads.consume::<CubeBackend>(&ops.node);
            let gradients = delta_states_backward(&s.a, &s.states, gs);
            for (parent, grad) in ops.parents.into_iter().zip(gradients) {
                if let Some(node) = parent {
                    grads.register::<CubeBackend>(node.id, grad);
                }
            }
        }
    }
}

/// The hybrid's memory attention in one memory-efficient operation (CUDA): `q` `[B, KVH, R, d]`
/// (pre-scaled; `groups` query heads per KV head folded into the rows, `R = groups nb qp`),
/// the sequence `sk`, `sv` `[B, KVH, N, d]` with block `i`'s window `win[2i] .. win[2i + 1]`,
/// and the block entries `ek`, `ev` `[B, KVH, nb E, d]` with the additive `bias` `[Bb, nb E]`;
/// returns `softmax(q k^T + bias) v` over both sources together, `[B, KVH, R, d]`. Its backward
/// recomputes the scores ([`NcmTrainKernels`]). `d` must be a multiple of 16, at most 64.
#[allow(clippy::too_many_arguments)]
pub fn memory_attention(
    q: Tensor<4>,
    sk: Tensor<4>,
    sv: Tensor<4>,
    ek: Tensor<4>,
    ev: Tensor<4>,
    bias: Tensor<2>,
    win: Tensor<1, Int>,
    groups: usize,
    nb: usize,
) -> Tensor<4> {
    let bias = bias.cast(q.dtype());
    let out = <Dispatch as NcmTrainKernels>::ncm_memory_attention(
        q.into_dispatch(),
        sk.into_dispatch(),
        sv.into_dispatch(),
        ek.into_dispatch(),
        ev.into_dispatch(),
        bias.into_dispatch(),
        win.into_dispatch(),
        groups,
        nb,
    );
    Tensor::from_dispatch(out)
}

/// Whether [`memory_attention`] takes heads of width `d`.
pub fn memory_attention_fits(d: usize) -> bool {
    d.is_multiple_of(16) && d <= 64
}

/// Cross-entropy of each row of `logits` `[N, V]` (any float dtype; bf16 is read as is, never
/// copied to f32) against `targets` `[N]`: `logsumexp(x_r) - x_r,t` `[N]` (f32), on CUDA in one
/// pass per row. With `Autodiff` the backward writes `softmax - onehot` straight into the
/// logits' gradient; only the logits and each row's log-sum-exp are kept.
pub fn cross_entropy_rows(logits: Tensor<2>, targets: Tensor<1, Int>) -> Tensor<1> {
    let targets = targets.cast(burn::tensor::IntDType::I32);
    let out = <Dispatch as NcmTrainKernels>::ncm_cross_entropy(
        logits.into_dispatch(),
        targets.into_dispatch(),
    );
    Tensor::from_dispatch(out)
}

/// The chunked gated delta rule from a zero state ([`crate::delta::delta_rule_chunked`]) as one
/// operation that keeps nothing of its chunk algebra for the backward pass (CUDA): the forward
/// runs without a graph, and with `Autodiff` the backward runs it again with one and
/// backpropagates through that (segment recomputation). `q`, `k` `[B, H, T, dk]`, `v`
/// `[B, H, T, dv]`, `g`, `beta` `[B, H, T]`; returns the outputs `[B, H, T, dv]`.
pub fn delta_rule_recompute(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    chunk: usize,
) -> Tensor<4> {
    let out = <Dispatch as NcmTrainKernels>::ncm_delta_rule_recompute(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        g.into_dispatch(),
        beta.into_dispatch(),
        chunk,
    );
    Tensor::from_dispatch(out)
}

/// Masking of a [`flash_attention`] call: query `i` sits at position `start + i`, key `j` at
/// `j`. `window` 0 means none; with a selection, keys at least `local` positions old are
/// visible only in selected blocks of `block` positions.
#[derive(Clone, Copy, Debug)]
pub struct FlashMask {
    pub start: usize,
    pub window: usize,
    pub local: usize,
    pub block: usize,
}

impl FlashMask {
    /// Causal attention from position `start`, optionally over a sliding `window`.
    pub fn causal(start: usize, window: Option<usize>) -> Self {
        Self { start, window: window.unwrap_or(0), local: 0, block: 1 }
    }
}

/// Causal masked attention in one memory-efficient operation (CUDA), flash-attention style:
/// `q` `[B, H, T, dq]`, `k` `[B, KVH, S, dq]`, `v` `[B, KVH, S, dv]` (`H` a multiple of `KVH`:
/// grouped query heads), `softmax(scale q k^T + mask) v` `[B, H, T, dv]` with the mask of
/// `mask` computed in the kernels; `sel` `[B, T, nb]` (nonzero: selected) is the per-query
/// block selection of sparse retrieval, or None. Neither scores nor mask are stored: with
/// `Autodiff` the backward recomputes them tile by tile ([`NcmTrainKernels`]). Accumulation is
/// in f32. `dq` and `dv` must pass [`flash_attention_fits`].
pub fn flash_attention(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    sel: Option<Tensor<3, Int>>,
    mask: FlashMask,
    scale: f64,
) -> Tensor<4> {
    let [b, h, t, dq] = q.dims();
    let kvh = k.dims()[1];
    let dv = v.dims()[3];
    assert!(h.is_multiple_of(kvh), "flash_attention: query heads per KV head");
    let groups = h / kvh;
    let q = q.reshape([b, kvh, groups * t, dq]);
    let has_sel = sel.is_some();
    let sel = match sel {
        Some(s) => s.cast(burn::tensor::IntDType::I32),
        None => Tensor::<3, Int>::zeros([1, 1, 1], &q.device()).cast(burn::tensor::IntDType::I32),
    };
    let out = <Dispatch as NcmTrainKernels>::ncm_flash_attention(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        sel.into_dispatch(),
        groups,
        mask.start,
        mask.window,
        mask.local,
        mask.block,
        has_sel,
        scale as f32,
    );
    Tensor::<4>::from_dispatch(out).reshape([b, h, t, dv])
}

/// Whether [`flash_attention`] takes heads of widths `dq` (queries and keys) and `dv`
/// (values): multiples of 16 whose tiles fit the 48 KiB of shared memory of a cube.
pub fn flash_attention_fits(dq: usize, dv: usize) -> bool {
    use flash::{TK, TQ};
    let tiles = (TQ + TK) * (dq + 1 + dv + 1) + 2 * TQ * (TK + 1) + TQ * TK + 4 * TQ;
    dq > 0 && dv > 0 && dq.is_multiple_of(16) && dv.is_multiple_of(16) && tiles * 4 <= 48 * 1024
}

/// The state recurrence of the chunked gated delta rule for training, one kernel each way
/// (CUDA): from the chunk transitions `a` `[BH, N, dk, dk]`, the chunk inputs `b` `[BH, N, dk,
/// dv]` and the initial `state` `[BH, dk, dv]`, the states `S_0 ..= S_N` `[BH, N + 1, dk, dv]`
/// with `S_{i+1} = a_i S_i + b_i`. With `Autodiff` its backward runs the adjoint recurrence in
/// reverse ([`NcmTrainKernels`]); accumulation is in f32. See `crate::delta::delta_chunk_scan`.
pub fn delta_states(a: Tensor<4>, b: Tensor<4>, state: Tensor<3>) -> Tensor<4> {
    let out = <Dispatch as NcmTrainKernels>::ncm_delta_states(
        a.into_dispatch(),
        b.into_dispatch(),
        state.into_dispatch(),
    );
    Tensor::from_dispatch(out)
}
