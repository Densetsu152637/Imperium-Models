//! The NCM hybrid, trained jointly (generator, token decoder, backbone, encoder and embeddings
//! on the code loss plus the token loss) over a frozen block tokenizer.
//!
//! **Tokenizer.** `[kind_params] tokenizer_weights = "path"` loads the pilot tokenizer (a
//! `BlockTokenizer` saved with `weights::save_weights`, which is what the tokenizer-pilot node
//! exports) and freezes it; without it the model keeps its random tokenizer, frozen too (smoke
//! runs and tests). Frozen means no gradients reach the tokenizer's parameters and the
//! optimiser never updates them; the codes are integers from the tokenizer's encoder.
//!
//! **Codebook EMA state.** The model is wrapped with the EMA counts and sums of each level's
//! codebook ([`hybrid::Ema`](ncm_model::hybrid::Ema)'s state, as frozen parameters), so
//! checkpoints carry it and a later run that unfreezes the tokenizer continues the EMA where
//! it stopped. A frozen tokenizer never changes it.
//!
//! **Randomness.** The training draws ([`TrainPlan::sample`]: known prefixes, ẑ = 0 blocks,
//! code corruption) come from a generator seeded by the micro-batch's first sequence number, so
//! they are a pure function of the data cursor and a resumed run draws what an uninterrupted
//! one would.

use burn::module::{Module, Param};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use ncm_model::hybrid::{HybridLm, TrainHooks, TrainPlan, TrainTargets, patch_average};
use ncm_model::weights::load_weights;
use ncm_model::{Config, NcmConfig};

use crate::config::RunConfig;
use crate::error::{Error, Result};
use crate::kind::TrainKind;
use crate::mode::{Batch, BlockMask, ModeRegistry, register_common};
use crate::rng::{Rng, hash2};

pub struct HybridKind;

/// Per level, the smoothed entry counts and the vector sums of the codebook's EMA.
#[derive(Module, Debug)]
pub struct EmaState {
    counts: Vec<Param<Tensor<1>>>,
    sums: Vec<Param<Tensor<2>>>,
}

impl EmaState {
    /// The state a fresh EMA starts from: sums = the entries, counts = 1.
    fn from_codebooks(lm: &HybridLm) -> Self {
        let tok = lm.tokenizer();
        let sums: Vec<Tensor<2>> =
            (0..tok.levels().len()).map(|k| tok.codebook(k).detach()).collect();
        let counts: Vec<Tensor<1>> =
            sums.iter().map(|s| Tensor::<1>::ones([s.dims()[0]], &s.device()).detach()).collect();
        Self {
            counts: counts.into_iter().map(Param::from_tensor).collect(),
            sums: sums.into_iter().map(Param::from_tensor).collect(),
        }
        .no_grad()
    }

    /// Every value of the state, flattened, for comparisons.
    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for t in &self.counts {
            out.extend(t.val().into_data().convert::<f32>().try_to_vec::<f32>().expect("f32"));
        }
        for t in &self.sums {
            out.extend(t.val().into_data().convert::<f32>().try_to_vec::<f32>().expect("f32"));
        }
        out
    }

    /// Scales level `k`'s sums (tests set a state a frozen run never changes).
    pub fn scale_sums(&mut self, k: usize, factor: f64) {
        let sums = self.sums[k].val().detach() * factor;
        self.sums[k] = Param::from_tensor(sums).set_require_grad(false);
    }
}

/// The hybrid and its codebook EMA state.
#[derive(Module, Debug)]
pub struct HybridTrain {
    pub lm: HybridLm,
    pub ema: EmaState,
}

/// What the forward pass returns, with what the loss needs (the model clone is shallow).
pub struct HybridOut {
    targets: TrainTargets,
    tokens: Tensor<2, Int>,
    codes: Tensor<2, Int>,
    plan: TrainPlan,
    lm: HybridLm,
    /// The decoder's log-probabilities at `Batch::sparse_ids` (8i), when it had any.
    sparse: Option<Tensor<3>>,
}

impl HybridOut {
    /// The decoder's log-probabilities `[B, N, k]` at the batch's sparse ids.
    pub fn sparse_logp(&self) -> Option<&Tensor<3>> {
        self.sparse.as_ref()
    }

    /// The vocabulary the model embeds.
    pub fn vocab(&self) -> usize {
        self.lm.embedding().dims()[0]
    }

    /// With a block-subset mask (8j): `[B, N, 1]`, 1 at the positions of selected blocks.
    pub fn selected_positions(&self) -> Option<Tensor<3>> {
        let select = self.plan.select.as_ref()?;
        let [b, n] = self.tokens.dims();
        let l = self.lm.config().block;
        let flags: Vec<f32> = (0..b * n)
            .map(|i| {
                let (row, t) = (i / n, i % n);
                f32::from(u8::from(select[row * (n / l) + t / l]))
            })
            .collect();
        Some(Tensor::from_data(TensorData::new(flags, [b, n, 1]), &self.tokens.device()))
    }
}

pub(crate) fn ncm_config(cfg: &RunConfig) -> Result<NcmConfig> {
    match cfg.arch()? {
        Config::Ncm(c) if c.hybrid.is_some() => Ok(c),
        _ => Err(Error::Config(
            "kind `hybrid` needs a `model = \"ncm\"` arch with a [hybrid] table".into(),
        )),
    }
}

/// The hybrid and its codebook EMA state from `ncm` (its own `[hybrid]` table, not necessarily the
/// run file's arch): the pilot tokenizer loaded when `kind_params.tokenizer_weights` names one,
/// the tokenizer frozen.
pub(crate) fn build_hybrid(
    ncm: &NcmConfig,
    cfg: &RunConfig,
    device: &Device,
) -> Result<HybridTrain> {
    let mut lm = HybridLm::new(ncm, device);
    if let Some(path) = cfg.kind_params.get("tokenizer_weights").and_then(|v| v.as_str()) {
        let dtype = cfg.float_dtype()?;
        let tok = load_weights(lm.tokenizer().clone(), std::path::Path::new(path), dtype)
            .map_err(|e| Error::Config(format!("pilot tokenizer: {e}")))?;
        lm = lm.with_tokenizer(tok);
    }
    let tok = lm.tokenizer().clone().no_grad();
    let lm = lm.with_tokenizer(tok);
    let ema = EmaState::from_codebooks(&lm);
    Ok(HybridTrain { lm, ema })
}

impl TrainKind for HybridKind {
    type Model = HybridTrain;
    type Out = HybridOut;

    const NAME: &'static str = "hybrid";

    fn build(cfg: &RunConfig, device: &Device) -> Result<HybridTrain> {
        build_hybrid(&ncm_config(cfg)?, cfg, device)
    }

    fn vocab_size(cfg: &RunConfig) -> Result<usize> {
        Ok(ncm_config(cfg)?.vocab_size)
    }

    fn forward(model: &HybridTrain, batch: &Batch, mask: Option<&BlockMask>) -> HybridOut {
        let lm = &model.lm;
        let h = lm.config().clone();
        let [b, n] = batch.input.dims();
        let tokens = batch.input.clone();
        let codes = lm.tokenizer().encode(tokens.clone().reshape([b * n / h.block, h.block]));
        let mut rng = Rng::from_state(hash2(0x9E37_79B9, batch.first_sequence));
        let mut plan = TrainPlan::sample(&h, codes.clone(), &mut || rng.uniform());
        // The block-subset mask (8j) `[B, nb]`: the token decoder and its head run on the selected
        // blocks only, through the hooked forward.
        if let Some(mask) = mask {
            let select =
                mask.clone().into_data().convert::<bool>().try_to_vec::<bool>().expect("bools");
            assert_eq!(select.len(), codes.dims()[0], "a mask entry per block");
            plan = plan.with_select(select);
        }
        let vocab = lm.embedding().dims()[0];
        let mut sparse = None;
        let targets = match (batch.patch, &batch.sparse_ids) {
            (1, None) if plan.select.is_none() => {
                lm.forward_train_targets(tokens.clone(), codes.clone(), &plan)
            }
            // The patch phase (8e), the sparse gather (8i) and the block subset (8j) take the
            // hooked forward.
            (k, ids) => {
                // A group must not straddle a block, or a block's states would carry the next
                // block's first tokens.
                assert!(
                    h.block.is_multiple_of(k),
                    "patch k = {k} must divide the block length {}",
                    h.block
                );
                // Nor the known prefix: a group crossing it would show the generator an
                // average that includes tokens of the block it predicts.
                for p in plan.known.iter_mut() {
                    *p -= *p % k;
                }
                let average = move |x: Tensor<3>| patch_average(x, k);
                let hooks = TrainHooks {
                    input_transform: (k > 1).then_some(&average as &dyn Fn(Tensor<3>) -> Tensor<3>),
                    // Burn's gather does not check its indices: ids stay inside the vocabulary.
                    sparse_ids: ids.as_ref().map(|t| t.clone().clamp(0, vocab as i32 - 1)),
                    ..TrainHooks::default()
                };
                let out = lm.forward_train_hooked(tokens.clone(), codes.clone(), &plan, &hooks);
                sparse = out.sparse_logp;
                TrainTargets {
                    code_logits: out.code_logits,
                    token_target_logp: out.token_target_logp,
                }
            }
        };
        HybridOut { targets, tokens, codes, plan, lm: lm.clone(), sparse }
    }

    fn loss(out: &HybridOut, _batch: &Batch) -> Tensor<1> {
        let l = out.lm.loss_targets(&out.targets, out.tokens.clone(), out.codes.clone(), &out.plan);
        l.code.cast(FloatDType::F32) + l.token.cast(FloatDType::F32)
    }

    fn register_modes(reg: &mut ModeRegistry<Self>) {
        register_common(reg);
        crate::modes::register_hybrid(reg);
    }
}

/// The parameter counts a config is held to: what the optimiser trains (everything but the
/// frozen tokenizer), and the inference total (the design's budget table). Returns
/// `(trained, inference)`.
pub fn param_counts(cfg: &NcmConfig, device: &Device) -> (usize, usize) {
    let lm = HybridLm::new(cfg, device);
    let parts = lm.parts();
    let frozen = parts.codebooks + parts.phi + parts.tokenizer_decoder + parts.tokenizer_encoder;
    (parts.trained() - frozen, parts.inference())
}
