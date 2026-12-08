//! Growing a trained hybrid's backbone to a wider one (local test plan step 8g): a function-
//! preserving widening by cloning, with explicit noise, on the module's named tensors.
//!
//! [`grow_backbone`] builds the wider model from its config and maps the narrower model's
//! tensors into it. Only the backbone grows (`bb_dim`, and `bb_ff_dim` if it differs); the
//! encoder, the generator, the token decoder and the tokenizer are copied unchanged, and every
//! other config field must match.
//!
//! **Cloning.** A width `n` growing to `n'` keeps `m = n' / n` (rounded down) copies of every
//! unit; the `n' - m n` remaining units are new. Where a cloned unit feeds a later layer the
//! reading weights are divided by its copy count, so the sum over the copies is the original
//! input: the residual stream and the MLP's hidden units clone this way, and so do whole DeltaNet
//! heads (their count follows the width: `d / dn_head_dim`). The RMSNorm gains of the stream are
//! scaled by `sqrt(m n / n')` so the norm of a stream with zero new units gives the original
//! normed values (exact when `n' = m n`, up to the norm's epsilon otherwise).
//!
//! **New units** (the remainder) have, on the side that writes into them, small noise, and on the
//! side that reads from them zero. A new unit of the residual stream is written with zeros and
//! read with noise, so its value stays exactly zero (the norm and the function are unchanged)
//! while the gradient to both sides is non-zero; a new hidden unit (MLP unit, DeltaNet head) is
//! written with noise and read with zeros, so it adds nothing to the output yet learns. With
//! noise 0 every new unit is exactly zero and stays dead (a saddle of the loss): use noise above
//! zero to train a grown model with a remainder; with a whole multiple no unit is new.
//!
//! **Noise.** Cloned units start with identical weights, so they would train identically
//! forever; [`GrowOptions::noise`] adds Gaussian noise to the weights of every layer whose cloned
//! units have copies, with a standard deviation of `noise` times the layer's old weight RMS. It
//! is deterministic in `seed` and the tensor's name. With noise 0 the grown model computes the
//! original function (to float rounding: the sums over the copies run in a different order).
//! The configs have no dropout, so nothing else perturbs the function.
//!
//! Selection of retrieved blocks ([`super::HybridLm::select_retrieved`]) scores a dot product of
//! cloned vectors, `m` times the original: the ranking is unchanged.

use std::collections::HashMap;

use burn::module::{Module, ModuleMapper, Param};
use burn::store::ModuleSnapshot;
use burn::store::bridge::{from_data, into_data};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};

use super::HybridLm;
use crate::config::{Design, NcmConfig};
use crate::layers::LayerKind;
use crate::ncm::ncm_specs;

/// Settings of a growth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrowOptions {
    /// Standard deviation of the noise, relative to the old weight RMS of the layer it is added
    /// to (see the module docs); 0 for none.
    pub noise: f32,
    /// Seed of the noise.
    pub seed: u64,
}

impl Default for GrowOptions {
    fn default() -> Self {
        Self { noise: 1e-3, seed: 0 }
    }
}

/// Why a model cannot be grown.
#[derive(Debug, thiserror::Error)]
pub enum GrowError {
    #[error("only the v2 attention design grows (config {0:?})")]
    Design(Design),
    #[error("both configs need a [hybrid] table")]
    NotHybrid,
    #[error("the configs differ in {0}: only the backbone's width and MLP width may grow")]
    Config(&'static str),
    #[error("`{what}` may only grow, not shrink: {old} to {new}")]
    Shrinks { what: &'static str, old: usize, new: usize },
    #[error("the DeltaNet head size {0} must divide both backbone widths")]
    Heads(usize),
    #[error("tensor `{name}` has shape {found:?}, the old config says {expected:?}")]
    OldShape { name: String, found: Vec<usize>, expected: Vec<usize> },
    #[error("tensor `{name}` of the grown model has shape {found:?}, the mapping makes {made:?}")]
    NewShape { name: String, found: Vec<usize>, made: Vec<usize> },
    #[error("the old model has no tensor `{0}`")]
    Missing(String),
    #[error("loading into the grown model failed: {0}")]
    Apply(String),
    #[error("reading tensor `{name}`: {message}")]
    Read { name: String, message: String },
}

/// The backbone-widening of `old` (built from `old_cfg`) into a model of `new_cfg`, which may
/// differ from `old_cfg` only in `bb_dim`, `bb_ff_dim` (both at least as large) and the unused
/// `bb_heads` and `bb_kv_heads`. The grown model has the old model's float dtype and lives on
/// `device`. See the module docs for what is cloned, what is new and what the noise does.
pub fn grow_backbone(
    old: &HybridLm,
    old_cfg: &NcmConfig,
    new_cfg: &NcmConfig,
    options: &GrowOptions,
    device: &Device,
) -> Result<HybridLm, GrowError> {
    let plan = Plan::new(old_cfg, new_cfg)?;
    let mut grown = HybridLm::new(new_cfg, device);

    let old_tensors: HashMap<String, PackTensor> =
        old.collect(None, None, false).into_iter().map(|t| (t.name.clone(), t)).collect();
    let dtype = old_tensors
        .values()
        .map(|t| t.dtype)
        .find(|d| matches!(d, DType::F32 | DType::F16 | DType::BF16))
        .unwrap_or(DType::F32);

    let mut mapped = Vec::new();
    for want in grown.collect(None, None, false) {
        let name = want.name.clone();
        let source = old_tensors.get(&name).ok_or_else(|| GrowError::Missing(name.clone()))?;
        let tensor = match plan.rule(&name) {
            None => {
                if source.shape != want.shape {
                    return Err(GrowError::NewShape {
                        name,
                        found: want.shape.to_vec(),
                        made: source.shape.to_vec(),
                    });
                }
                source.clone()
            }
            Some(rule) => {
                let data = into_data(source.clone())
                    .map_err(|e| GrowError::Read { name: name.clone(), message: e.to_string() })?
                    .convert_dtype(DType::F32);
                let old_shape = data.shape().to_vec();
                let values = data.try_into_vec::<f32>().expect("f32 data");
                let mut noise = Noise::new(options, &name);
                let made = rule.apply(&name, old_shape, values, &mut noise)?;
                if made.shape != want.shape.to_vec() {
                    return Err(GrowError::NewShape {
                        name,
                        found: want.shape.to_vec(),
                        made: made.shape,
                    });
                }
                from_data(TensorData::new(made.values, made.shape), name, None)
            }
        };
        mapped.push(tensor);
    }

    let result = grown.apply(mapped, None, None, false);
    if !result.is_success() || !result.missing.is_empty() || !result.unused.is_empty() {
        return Err(GrowError::Apply(result.to_string()));
    }
    let float = match dtype {
        DType::BF16 => Some(FloatDType::BF16),
        DType::F16 => Some(FloatDType::F16),
        _ => None,
    };
    Ok(match float {
        Some(dtype) => grown.map(&mut Cast(dtype)),
        None => grown,
    })
}

struct Cast(FloatDType);

impl ModuleMapper for Cast {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|tensor| tensor.cast(self.0))
    }
}

// ------------------------------------------------------------------------------------------ axes

/// How the units of one axis of a tensor map from the old tensor to the grown one.
#[derive(Debug, Clone)]
struct Axis {
    /// Size of the old axis.
    old: usize,
    /// New unit `i`: a copy of old unit `src[i]`, or None for a new unit.
    src: Vec<Option<usize>>,
    /// Copies of the source unit (what a reading weight divides by); 1 for identity axes.
    copies: Vec<f32>,
    /// The old unit a new unit's vector entries (gains, decay rates) are taken from.
    alt: Vec<usize>,
    /// Some unit has more than one copy.
    dup: bool,
}

impl Axis {
    fn identity(n: usize) -> Self {
        Self {
            old: n,
            src: (0..n).map(Some).collect(),
            copies: vec![1.0; n],
            alt: (0..n).collect(),
            dup: false,
        }
    }

    /// `old` units grown to `new`: `new / old` copies of each, then new units.
    fn grow(old: usize, new: usize) -> Self {
        let m = new / old;
        Self {
            old,
            src: (0..new).map(|i| (i < m * old).then_some(i % old)).collect(),
            copies: vec![m as f32; new],
            alt: (0..new).map(|i| i % old).collect(),
            dup: m > 1,
        }
    }

    /// Each unit as `block` consecutive ones (a head's elements).
    fn expand(&self, block: usize) -> Self {
        let pairs = || (0..self.src.len()).flat_map(|i| (0..block).map(move |j| (i, j)));
        Self {
            old: self.old * block,
            src: pairs().map(|(i, j)| self.src[i].map(|s| s * block + j)).collect(),
            copies: pairs().map(|(i, _)| self.copies[i]).collect(),
            alt: pairs().map(|(i, j)| self.alt[i] * block + j).collect(),
            dup: self.dup,
        }
    }

    /// The axes one after another.
    fn concat(parts: &[Axis]) -> Self {
        let mut out = Self { old: 0, src: vec![], copies: vec![], alt: vec![], dup: false };
        for p in parts {
            out.src.extend(p.src.iter().map(|s| s.map(|s| s + out.old)));
            out.copies.extend(&p.copies);
            out.alt.extend(p.alt.iter().map(|a| a + out.old));
            out.dup |= p.dup;
            out.old += p.old;
        }
        out
    }

    fn len(&self) -> usize {
        self.src.len()
    }

    fn cloned(&self) -> usize {
        self.src.iter().flatten().count()
    }
}

/// What an axis of a weight matrix is, for placing the noise of the new units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// The residual stream and its dependants: new units hold zero.
    Stream,
    /// A hidden layer: a new unit's incoming weights get noise, its outgoing ones zero.
    Hidden,
}

// ----------------------------------------------------------------------------------------- noise

/// A deterministic Gaussian source per tensor.
struct Noise {
    state: u64,
    scale: f32,
}

impl Noise {
    fn new(options: &GrowOptions, name: &str) -> Self {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ options.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for b in name.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        Self { state: h, scale: options.noise }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A standard normal draw (Box-Muller), scaled by `sigma`.
    fn gauss(&mut self, sigma: f32) -> f32 {
        if sigma == 0.0 {
            return 0.0;
        }
        let unit = |v: u64| ((v >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let (u, v) = (unit(self.next()), unit(self.next()));
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32 * sigma
    }
}

// ----------------------------------------------------------------------------------------- rules

/// A grown tensor: its new shape and values.
struct Made {
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// How one tensor is built from its old values.
enum Rule {
    /// A bias-free linear weight `[in, out]`; an axis that does not grow is None.
    Weight { inn: Option<Axis>, out: Option<Axis>, kin: Kind, kout: Kind },
    /// A vector over `axis`: copied from the source unit times `scale`, a new unit taking
    /// `fill`, or the old unit `alt` points at when None.
    Vector { axis: Axis, scale: f32, fill: Option<f32> },
    /// The depthwise convolution `[conv, channels]` over a channel axis.
    Conv { channels: Axis },
}

impl Rule {
    fn apply(
        &self,
        name: &str,
        shape: Vec<usize>,
        old: Vec<f32>,
        noise: &mut Noise,
    ) -> Result<Made, GrowError> {
        if matches!(self, Rule::Weight { .. }) && shape.len() != 2 {
            return Err(GrowError::OldShape {
                name: name.to_string(),
                found: shape,
                expected: vec![0, 0],
            });
        }
        let expect = |want: Vec<usize>| {
            if shape == want {
                Ok(())
            } else {
                Err(GrowError::OldShape {
                    name: name.to_string(),
                    found: shape.clone(),
                    expected: want,
                })
            }
        };
        match self {
            Rule::Weight { inn, out, kin, kout } => {
                let inn = inn.clone().unwrap_or_else(|| Axis::identity(shape[0]));
                let out = out.clone().unwrap_or_else(|| Axis::identity(shape[1]));
                expect(vec![inn.old, out.old])?;
                let rms = (old.iter().map(|v| v * v).sum::<f32>() / old.len().max(1) as f32).sqrt();
                let sigma = noise.scale * rms;
                let add_to_clones = inn.dup || out.dup;
                let mut values = Vec::with_capacity(inn.len() * out.len());
                for i in 0..inn.len() {
                    for o in 0..out.len() {
                        values.push(match (inn.src[i], out.src[o]) {
                            (Some(a), Some(b)) => {
                                let w = old[a * out.old + b] / inn.copies[i];
                                if add_to_clones { w + noise.gauss(sigma) } else { w }
                            }
                            // Written into a new unit: noise into a hidden unit, zero into the
                            // stream.
                            (Some(_), None) if *kout == Kind::Hidden => noise.gauss(sigma),
                            // Read from a new unit: noise from the stream, zero from a hidden
                            // unit.
                            (None, Some(_)) if *kin == Kind::Stream => noise.gauss(sigma),
                            _ => 0.0,
                        });
                    }
                }
                Ok(Made { shape: vec![inn.len(), out.len()], values })
            }
            Rule::Vector { axis, scale, fill } => {
                expect(vec![axis.old])?;
                let values = (0..axis.len())
                    .map(|i| match axis.src[i] {
                        Some(s) => old[s] * scale,
                        None => fill.unwrap_or(old[axis.alt[i]]),
                    })
                    .collect();
                Ok(Made { shape: vec![axis.len()], values })
            }
            Rule::Conv { channels } => {
                let rows = shape.first().copied().unwrap_or(0);
                expect(vec![rows, channels.old])?;
                let mut values = Vec::with_capacity(rows * channels.len());
                for r in 0..rows {
                    for c in 0..channels.len() {
                        let s = channels.src[c].unwrap_or(channels.alt[c]);
                        values.push(old[r * channels.old + s]);
                    }
                }
                Ok(Made { shape: vec![rows, channels.len()], values })
            }
        }
    }
}

/// The growth of a config pair: which tensors change and how.
struct Plan {
    kinds: Vec<LayerKind>,
    stream: Axis,
    ff: Axis,
    /// DeltaNet heads, as a head axis.
    heads: Axis,
    head_dim: usize,
    /// `sqrt(copies * old / new)`: the gain of the stream's norms.
    norm_scale: f32,
}

impl Plan {
    fn new(old: &NcmConfig, new: &NcmConfig) -> Result<Self, GrowError> {
        for cfg in [old, new] {
            if cfg.attention != Design::V2 {
                return Err(GrowError::Design(cfg.attention));
            }
            if cfg.hybrid.is_none() {
                return Err(GrowError::NotHybrid);
            }
        }
        // Everything but the grown fields must match.
        let mut same = new.clone();
        same.bb_dim = old.bb_dim;
        same.bb_ff_dim = old.bb_ff_dim;
        same.bb_heads = old.bb_heads;
        same.bb_kv_heads = old.bb_kv_heads;
        if &same != old {
            return Err(GrowError::Config("a field other than the backbone's widths"));
        }
        let (d, d2) = (old.bb_dim, new.bb_dim);
        let (ff, ff2) = (old.bb_ff_dim, new.bb_ff_dim);
        for (what, a, b) in [("bb_dim", d, d2), ("bb_ff_dim", ff, ff2)] {
            if b < a || a == 0 {
                return Err(GrowError::Shrinks { what, old: a, new: b });
            }
        }
        let hd = old.v2.dn_head_dim;
        if !d.is_multiple_of(hd) || !d2.is_multiple_of(hd) {
            return Err(GrowError::Heads(hd));
        }
        let stream = Axis::grow(d, d2);
        let norm_scale = (stream.cloned() as f32 / d2 as f32).sqrt();
        Ok(Self {
            kinds: ncm_specs(old).1.kinds,
            heads: Axis::grow(d / hd, d2 / hd),
            ff: Axis::grow(ff, ff2),
            stream,
            head_dim: hd,
            norm_scale,
        })
    }

    /// The rule for tensor `name`, None for a tensor copied unchanged.
    fn rule(&self, name: &str) -> Option<Rule> {
        let stream = || Some(self.stream.clone());
        let weight = |inn, out, kin, kout| Some(Rule::Weight { inn, out, kin, kout });
        match name {
            "start_cond" => {
                return Some(Rule::Vector {
                    axis: self.stream.clone(),
                    scale: 1.0,
                    fill: Some(0.0),
                });
            }
            // Block pooling writes the backbone's input stream; the memory slots read its
            // output.
            "pool.out.weight" => return weight(None, stream(), Kind::Stream, Kind::Stream),
            "slots.weight" => return weight(stream(), None, Kind::Stream, Kind::Stream),
            "backbone.norm.gamma" => return Some(self.stream_norm()),
            _ => {}
        }
        let rest = name.strip_prefix("backbone.blocks.")?;
        let (index, rest) = rest.split_once('.')?;
        let kind = *self.kinds.get(index.parse::<usize>().ok()?)?;
        let ff2 = || Some(Axis::concat(&[self.ff.clone(), self.ff.clone()]));
        match rest {
            "n1.gamma" | "n2.gamma" => return Some(self.stream_norm()),
            // [gate | up], each `ff` wide.
            "mlp.gate_up.weight" => return weight(stream(), ff2(), Kind::Stream, Kind::Hidden),
            "mlp.down.weight" => {
                return weight(Some(self.ff.clone()), stream(), Kind::Hidden, Kind::Stream);
            }
            _ => {}
        }
        // The mixer: `attn.<field>` or `attn.<Variant>.<field>`.
        let field = rest.strip_prefix("attn.")?;
        let field = match field.split_once('.') {
            Some((variant, f)) if variant.starts_with(char::is_uppercase) => f,
            _ => field,
        };
        let he = self.heads.expand(self.head_dim);
        match (kind, field) {
            // [q | k | v | gate] per head element, then the decay and write logits per head.
            (LayerKind::DeltaNet, "proj.weight") => weight(
                stream(),
                Some(Axis::concat(&[
                    he.clone(),
                    he.clone(),
                    he.clone(),
                    he,
                    self.heads.clone(),
                    self.heads.clone(),
                ])),
                Kind::Stream,
                Kind::Hidden,
            ),
            (LayerKind::DeltaNet, "conv") => {
                Some(Rule::Conv { channels: Axis::concat(&[he.clone(), he.clone(), he]) })
            }
            (LayerKind::DeltaNet, "a_log" | "dt_bias") => {
                Some(Rule::Vector { axis: self.heads.clone(), scale: 1.0, fill: None })
            }
            (LayerKind::DeltaNet, "o.weight") => {
                weight(Some(he), stream(), Kind::Hidden, Kind::Stream)
            }
            (LayerKind::Retrieval, "proj.weight") => {
                weight(stream(), None, Kind::Stream, Kind::Hidden)
            }
            (LayerKind::Retrieval, "o.weight") => {
                weight(None, stream(), Kind::Hidden, Kind::Stream)
            }
            _ => None,
        }
    }

    fn stream_norm(&self) -> Rule {
        Rule::Vector { axis: self.stream.clone(), scale: self.norm_scale, fill: Some(1.0) }
    }
}
