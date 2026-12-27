//! Independent replay supplies only explicitly visible history to ordinary attention.

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, RmsNorm};
use burn::tensor::{Device, Tensor};
use cursus_model::cache::KvCache;
use cursus_model::halting::HaltTrace;
use cursus_model::layers::{Attention, Mlp, Rope, rms_norm};
use cursus_model::looped::{Depth, LoopConfig, RowTag};

use super::fixture::{initialized, same_tensor};

type Kv = (Tensor<4>, Tensor<4>);

#[derive(Module, Debug)]
struct Block {
    n1: RmsNorm,
    attn: Attention,
    n2: RmsNorm,
    mlp: Mlp,
}

impl Block {
    fn new(config: &LoopConfig, device: &Device) -> Self {
        Self {
            n1: rms_norm(config.width, config.norm_eps, device),
            attn: Attention::new(
                config.width,
                config.heads,
                config.kv_heads,
                config.head_dim,
                None,
                device,
            ),
            n2: rms_norm(config.width, config.norm_eps, device),
            mlp: Mlp::new(config.width, config.ff, device),
        }
    }

    fn token(&self, x: Tensor<3>, rope: &Rope, past: &[&Kv]) -> (Tensor<3>, Kv) {
        let len = past.len();
        let mut cache = KvCache::new(1, 1, 2, len + 1, None, &x.device());
        if !past.is_empty() {
            cache.write(
                Tensor::cat(past.iter().map(|row| row.0.clone()).collect(), 2),
                Tensor::cat(past.iter().map(|row| row.1.clone()).collect(), 2),
            );
        }
        let residual = x.clone() + self.attn.forward(self.n1.forward(x), rope, Some(&mut cache));
        let result = residual.clone() + self.mlp.forward(self.n2.forward(residual));
        let (keys, values) = cache.view();
        (result, (keys.narrow(2, len, 1), values.narrow(2, len, 1)))
    }
}

#[derive(Module, Debug)]
struct Oracle {
    emb: Embedding,
    lead: Block,
    middle: Vec<Block>,
    tail: Block,
    norm: RmsNorm,
}

impl Oracle {
    fn new(config: &LoopConfig, device: &Device) -> Self {
        initialized(
            Self {
                emb: EmbeddingConfig::new(config.vocab, config.width).init(device),
                lead: Block::new(config, device),
                middle: vec![Block::new(config, device)],
                tail: Block::new(config, device),
                norm: rms_norm(config.width, config.norm_eps, device),
            },
            device,
        )
    }
}

type Entry = (Depth, Kv);
type History = Vec<Vec<Entry>>;

fn earlier_row(entries: &[Entry], depth: Depth) -> &Entry {
    match depth {
        Depth::Lead => &entries[0],
        Depth::Middle(pass) => entries[..entries.len() - 1]
            .iter()
            .rev()
            .find(|(tag, _)| matches!(tag, Depth::Middle(available) if *available <= pass))
            .unwrap(),
        Depth::Tail { .. } => entries.last().unwrap(),
    }
}

// The explicit mask fixes active keys by absolute position before choosing their depth rows.
// The ordinary oracle omits forbidden keys altogether. The loop trace must show the same mask.
pub(super) fn compare(
    config: &LoopConfig,
    ids: &[usize],
    traces: &[HaltTrace],
    request: u64,
    device: &Device,
) {
    assert_eq!(ids.len(), traces.len());
    let oracle = Oracle::new(config, device);
    let window = config.window.unwrap_or(ids.len());
    let mut history = History::new();
    for (position, (&id, observed)) in ids.iter().zip(traces).enumerate() {
        let mut entries = Vec::new();
        let rope =
            Rope::new(position, 1, config.head_dim, config.rope_base, config.rope_scale, device);
        let mut residual = oracle.emb.forward(Tensor::from_data([[id as i32]], device));
        let mut activations = Vec::<Tensor<3>>::new();
        let schedule = observed.token.schedule;
        let depths = std::iter::once(Depth::Lead)
            .chain((1..=schedule.executed).map(Depth::Middle))
            .chain([Depth::Tail { readout: schedule.readout }]);
        assert_eq!(observed.token.blocks.len(), schedule.executed + 2);
        for (block, depth) in observed.token.blocks.iter().zip(depths) {
            let (op, input) = match depth {
                Depth::Lead => (&oracle.lead, residual.clone()),
                Depth::Middle(_) => (&oracle.middle[0], residual.clone()),
                Depth::Tail { .. } => (&oracle.tail, activations[schedule.readout - 1].clone()),
            };
            let start = (position + 1).saturating_sub(window);
            let past = history[start..]
                .iter()
                .map(|entries| &earlier_row(entries, depth).1)
                .collect::<Vec<_>>();
            let (output, row) = op.token(input, &rope, &past);
            same_tensor(&output, &block.activation);
            same_tensor(&row.0, &block.row.key);
            same_tensor(&row.1, &block.row.value);
            assert_eq!(block.row.tag, RowTag { request, position, depth });
            residual = output;
            if let Depth::Middle(_) = depth {
                activations.push(residual.clone());
            }
            entries.push((depth, row));
            check_trace_sources(block, &entries, &history, window, request);
        }
        let logits = oracle
            .norm
            .forward(residual)
            .matmul(oracle.emb.weight.val().transpose().unsqueeze_dim(0));
        same_tensor(&observed.token.logits, &logits);
        history.push(entries);
    }
}

fn check_trace_sources(
    block: &cursus_model::looped::BlockTrace,
    current: &[Entry],
    history: &History,
    window: usize,
    request: u64,
) {
    let query = history.len();
    let start = query.saturating_sub(window);
    assert_eq!(block.score_shape, [1, 1, 1, query + 1 - start]);
    assert_eq!(block.sources.len(), query + 1 - start);
    assert_eq!(block.visible.len(), block.sources.len());
    for (key, (source, &visible)) in (start..=query).zip(block.sources.iter().zip(&block.visible)) {
        let (depth, row) = if key == query {
            current.last().unwrap()
        } else {
            earlier_row(&history[key], block.row.tag.depth)
        };
        assert_eq!(visible, query - key < window);
        assert_eq!(source.tag, RowTag { request, position: key, depth: *depth });
        same_tensor(&source.key, &row.0);
        same_tensor(&source.value, &row.1);
    }
}
