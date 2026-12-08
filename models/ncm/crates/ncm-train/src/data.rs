//! The stage 2 shards as a training stream and a held-out set.
//!
//! **Windows.** A window is `seq + 1` consecutive tokens of one shard: the first `seq` are the
//! input and the last `seq` the next-token targets. Windows tile a shard without overlap
//! (stride `seq + 1`), so no token is in two windows. A shard's last partial window is unused.
//! Reads seek to the window (an 8 KB read at 4k tokens), not through `ncm_data::read_shard`,
//! which loads a 256 MB shard whole; a test checks the two agree.
//!
//! **Training order.** Sequence `i` of a run is a pure function of the run's data seed and `i`
//! ([`Corpus::train_window`]): a source drawn by weight, then a window drawn uniformly over that
//! source's train windows. The data cursor is therefore just the count of sequences consumed,
//! and a resumed run replays the same stream. The draw is with replacement: on the stage 2
//! shards (about 19 B tokens) a 20M-model run of a few hundred million tokens repeats a window
//! with probability below 1e-3 per window; an epoch-exact order is not needed at this scale.
//!
//! **Held-out set.** The stage 2 build already cut each source into `train/` and `val/` shards
//! (0.5% of the documents, by document). Training reads only `train/` shards and the held-out
//! set only `val/` shards, so the two share no document. [`HeldOut`] picks a fixed number of
//! windows per named slice from the `val/` shards of the slice's sources, by a seeded draw
//! without replacement, slice by slice in order, so the slices are also pairwise disjoint. The
//! draw depends on the held-out seed (not the run's seed), the window length and the slice list,
//! so every run and every seed of an arm sees the same windows.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use ncm_data::shards::TokenIndex;
use serde::{Deserialize, Serialize};

use crate::error::{Error, IoContext, Result};
use crate::rng::{hash2, unit};

/// One window: shard index (into [`Corpus::shards`]) and the window's number within it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WindowRef {
    pub shard: u32,
    pub window: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Val,
}

/// A shard file of the corpus.
#[derive(Debug, Clone)]
pub struct Shard {
    pub path: PathBuf,
    pub source: String,
    pub split: Split,
    /// Whole windows in the shard.
    pub windows: u64,
}

/// What the training stream draws from.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DataConfig {
    /// The `tokens/` directory of the stage 2 build (holds `index.json`, `train/`, `val/`).
    pub dir: PathBuf,
    /// Tokens per training sequence (the model's input length).
    pub seq: usize,
    /// Only sources of this phase are trained on (`main`; `anneal` sources are skipped).
    pub phase: String,
    /// Source weights; a source not listed gets its share of train tokens. Sources of other
    /// phases are never drawn.
    pub weights: BTreeMap<String, f64>,
    pub heldout: HeldOutConfig,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            dir: PathBuf::from("data/tokens"),
            seq: 4096,
            phase: "main".into(),
            weights: BTreeMap::new(),
            heldout: HeldOutConfig::default(),
        }
    }
}

struct TrainSource {
    name: String,
    /// Cumulative weight up to and including this source.
    cumulative: f64,
    /// `(shard, first window of this source it holds)`.
    shards: Vec<(u32, u64)>,
    windows: u64,
}

/// The shards of a stage 2 build, indexed for windowed random access.
pub struct Corpus {
    pub seq: usize,
    pub vocab_size: usize,
    pub tokenizer_sha256: String,
    pub shards: Vec<Shard>,
    train: Vec<TrainSource>,
    total_weight: f64,
}

impl Corpus {
    pub fn open(cfg: &DataConfig) -> Result<Self> {
        if cfg.seq == 0 {
            return Err(Error::Config("data.seq must be positive".into()));
        }
        let index = TokenIndex::load(&cfg.dir)?;
        let len = cfg.seq as u64 + 1;
        let mut shards = Vec::new();
        for info in &index.shards {
            let split = match info.split.as_str() {
                "train" => Split::Train,
                "val" => Split::Val,
                other => return Err(Error::Data(format!("{}: unknown split {other}", info.file))),
            };
            let path = cfg.dir.join(&info.split).join(&info.file);
            let size = std::fs::metadata(&path).ctx(format!("stat {}", path.display()))?.len();
            if size < info.tokens * 2 {
                return Err(Error::Data(format!(
                    "{} holds {size} bytes, the index says {} tokens",
                    path.display(),
                    info.tokens
                )));
            }
            shards.push(Shard {
                path,
                source: info.source.clone(),
                split,
                windows: info.tokens / len,
            });
        }
        let mut train = Vec::new();
        let mut total_weight = 0.0;
        for source in index.sources.iter().filter(|s| s.phase == cfg.phase) {
            let mut held = Vec::new();
            let mut windows = 0;
            for (i, sh) in shards.iter().enumerate() {
                if sh.source == source.name && sh.split == Split::Train && sh.windows > 0 {
                    held.push((i as u32, windows));
                    windows += sh.windows;
                }
            }
            if windows == 0 {
                continue;
            }
            let weight =
                cfg.weights.get(&source.name).copied().unwrap_or(source.train.tokens as f64);
            if !(weight >= 0.0 && weight.is_finite()) {
                return Err(Error::Config(format!("weight of {} is not usable", source.name)));
            }
            if weight == 0.0 {
                continue;
            }
            total_weight += weight;
            train.push(TrainSource {
                name: source.name.clone(),
                cumulative: total_weight,
                shards: held,
                windows,
            });
        }
        if train.is_empty() {
            return Err(Error::Data(format!("no train shards of phase {}", cfg.phase)));
        }
        Ok(Self {
            seq: cfg.seq,
            vocab_size: index.vocab_size,
            tokenizer_sha256: index.tokenizer_sha256,
            shards,
            train,
            total_weight,
        })
    }

    /// Names of the sources the training stream draws from, with their share.
    pub fn train_mix(&self) -> Vec<(String, f64)> {
        let mut prev = 0.0;
        self.train
            .iter()
            .map(|s| {
                let share = (s.cumulative - prev) / self.total_weight;
                prev = s.cumulative;
                (s.name.clone(), share)
            })
            .collect()
    }

    /// The window of training sequence `index` under data seed `seed`.
    pub fn train_window(&self, seed: u64, index: u64) -> WindowRef {
        let u = unit(hash2(seed, index.wrapping_mul(2))) * self.total_weight;
        let source = &self.train
            [self.train.partition_point(|s| s.cumulative <= u).min(self.train.len() - 1)];
        let w = hash2(seed, index.wrapping_mul(2).wrapping_add(1)) % source.windows;
        let at = source.shards.partition_point(|&(_, start)| start <= w) - 1;
        let (shard, start) = source.shards[at];
        WindowRef { shard, window: w - start }
    }

    /// Reads one window: `seq + 1` tokens.
    pub fn read_window(&self, w: &WindowRef) -> Result<Vec<u16>> {
        let shard = &self.shards[w.shard as usize];
        if w.window >= shard.windows {
            return Err(Error::Data(format!(
                "window {} is past the end of {}",
                w.window,
                shard.path.display()
            )));
        }
        let len = self.seq + 1;
        let mut file = File::open(&shard.path).ctx(format!("opening {}", shard.path.display()))?;
        file.seek(SeekFrom::Start(w.window * len as u64 * 2))
            .ctx(format!("seeking in {}", shard.path.display()))?;
        let mut bytes = vec![0u8; len * 2];
        file.read_exact(&mut bytes).ctx(format!("reading {}", shard.path.display()))?;
        let (pairs, _) = bytes.as_chunks::<2>();
        Ok(pairs.iter().map(|c| u16::from_le_bytes(*c)).collect())
    }

    /// Reads several windows.
    pub fn read_windows(&self, windows: &[WindowRef]) -> Result<Vec<Vec<u16>>> {
        windows.iter().map(|w| self.read_window(w)).collect()
    }

    /// The training windows of sequences `first..first + n`.
    pub fn read_train(&self, seed: u64, first: u64, n: usize) -> Result<Vec<Vec<u16>>> {
        (0..n as u64).map(|i| self.read_window(&self.train_window(seed, first + i))).collect()
    }

    fn val_shards(&self, sources: &[String]) -> Vec<(u32, u64)> {
        let mut out = Vec::new();
        let mut windows = 0;
        for (i, sh) in self.shards.iter().enumerate() {
            let wanted = sources.is_empty() || sources.contains(&sh.source);
            if sh.split == Split::Val && wanted && sh.windows > 0 {
                out.push((i as u32, windows));
                windows += sh.windows;
            }
        }
        out
    }
}

/// One named held-out slice: which sources it covers and how many windows it holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceSpec {
    pub name: String,
    /// Sources whose `val/` shards the slice draws from; empty means every source.
    #[serde(default)]
    pub sources: Vec<String>,
    pub windows: usize,
}

/// The held-out set's definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HeldOutConfig {
    /// Seeds the window draw; independent of the run's seed so every arm and seed is scored on
    /// the same windows.
    pub seed: u64,
    /// Drawn in this order, each from the windows the earlier slices left.
    pub slices: Vec<SliceSpec>,
}

fn slice(name: &str, sources: &[&str], windows: usize) -> SliceSpec {
    SliceSpec {
        name: name.into(),
        sources: sources.iter().map(|s| s.to_string()).collect(),
        windows,
    }
}

impl Default for HeldOutConfig {
    /// The slices the test plan names: overall (step 7, step 8), code and JSON (steps 7 and 8),
    /// and Emperor tool calls, prose and code (8f). `json` is a proxy for now: the tool-call
    /// source is JSON-shaped, but no content test selects JSON documents (see the crate docs).
    /// A name whose sources the build lacks is an empty slice.
    fn default() -> Self {
        Self {
            seed: 20_261_209,
            slices: vec![
                slice("overall", &[], 64),
                slice("code", &["stack-edu"], 32),
                slice("json", &["nemotron-tools"], 32),
                slice("tool_call", &["nemotron-tools", "nemotron-agentic"], 32),
                slice("prose", &["fineweb-edu", "pes2o"], 32),
            ],
        }
    }
}

/// A named set of fixed held-out windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slice {
    pub name: String,
    pub windows: Vec<WindowRef>,
}

impl Slice {
    pub fn len(&self) -> usize {
        self.windows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// Input tokens the slice scores (`windows * seq`).
    pub fn tokens(&self, seq: usize) -> u64 {
        (self.windows.len() * seq) as u64
    }
}

/// The held-out windows, by slice name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeldOut {
    pub seed: u64,
    pub seq: usize,
    pub slices: Vec<Slice>,
}

fn name_key(name: &str) -> u64 {
    name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3))
}

impl HeldOut {
    /// Draws the held-out windows. Fixed by `cfg` and the corpus; drawing twice gives the same.
    pub fn build(corpus: &Corpus, cfg: &HeldOutConfig) -> Self {
        let mut used: HashSet<WindowRef> = HashSet::new();
        let mut slices = Vec::new();
        for spec in &cfg.slices {
            let shards = corpus.val_shards(&spec.sources);
            let total: u64 =
                shards.last().map_or(0, |&(i, start)| start + corpus.shards[i as usize].windows);
            let seed = cfg.seed ^ name_key(&spec.name);
            // Sparse Fisher-Yates over the slice's windows: a draw without replacement that
            // never builds the list.
            let mut moved: HashMap<u64, u64> = HashMap::new();
            let mut chosen = Vec::new();
            let mut k = 0;
            while k < total && chosen.len() < spec.windows {
                let j = k + hash2(seed, k) % (total - k);
                let at_j = *moved.get(&j).unwrap_or(&j);
                let at_k = *moved.get(&k).unwrap_or(&k);
                moved.insert(j, at_k);
                let at = shards.partition_point(|&(_, start)| start <= at_j) - 1;
                let (shard, start) = shards[at];
                let w = WindowRef { shard, window: at_j - start };
                if used.insert(w) {
                    chosen.push(w);
                }
                k += 1;
            }
            slices.push(Slice { name: spec.name.clone(), windows: chosen });
        }
        Self { seed: cfg.seed, seq: corpus.seq, slices }
    }

    pub fn slice(&self, name: &str) -> Option<&Slice> {
        self.slices.iter().find(|s| s.name == name)
    }
}

/// Synthetic stage 2 builds for tests, here and in the integration tests.
pub mod testing {
    use super::*;
    use ncm_data::shards::{ShardWriter, SourceStats};

    /// One synthetic source.
    pub struct Source {
        pub name: &'static str,
        pub phase: &'static str,
        pub train_tokens: u64,
        pub val_tokens: u64,
    }

    /// The token at position `pos` of `source`'s stream: a function of the pair, so windows
    /// from different places differ. With `learnable`, a repeating pattern a small model can
    /// fit (each token is a fixed function of the one before, restarting every 16).
    fn token(source: &str, pos: u64, vocab: u64, learnable: bool) -> u16 {
        let key = source.bytes().fold(7u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64));
        if learnable {
            let start = pos / 16;
            let at = pos % 16;
            let first = hash2(key, start) % vocab;
            ((first + at * 37) % vocab) as u16
        } else {
            (hash2(key, pos) % vocab) as u16
        }
    }

    /// Writes a build under `dir` (the `tokens/` directory) and returns its index.
    pub fn write(
        dir: &Path,
        sources: &[Source],
        vocab: u64,
        shard_tokens: u64,
        learnable: bool,
    ) -> TokenIndex {
        let mut index = TokenIndex {
            dtype: "u16le".into(),
            vocab_size: vocab as usize,
            eot_id: 0,
            shard_tokens,
            val_fraction: 0.1,
            tokenizer_sha256: "synthetic".into(),
            sources: Vec::new(),
            shards: Vec::new(),
        };
        for s in sources {
            for (split, count, offset) in
                [("train", s.train_tokens, 0), ("val", s.val_tokens, 1 << 40)]
            {
                let mut w = ShardWriter::new(&dir.join(split), s.name, split, shard_tokens)
                    .expect("shard writer");
                let toks: Vec<u16> =
                    (0..count).map(|p| token(s.name, p + offset, vocab, learnable)).collect();
                w.push(&toks).expect("push");
                index.shards.extend(w.finish().expect("finish"));
            }
            index.sources.push(SourceStats {
                name: s.name.into(),
                category: "synthetic".into(),
                phase: s.phase.into(),
                target_tokens: s.train_tokens,
                train: ncm_data::shards::Counts { documents: 1, bytes: 0, tokens: s.train_tokens },
                val: ncm_data::shards::Counts { documents: 1, bytes: 0, tokens: s.val_tokens },
                skipped_oversize: 0,
                exhausted: false,
                files: 1,
            });
        }
        index.save(dir).expect("index");
        index
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{Source, write};
    use super::*;

    const SEQ: usize = 16;

    fn fixture(dir: &Path) -> Corpus {
        write(
            dir,
            &[
                Source { name: "web", phase: "main", train_tokens: 17 * 400, val_tokens: 17 * 80 },
                Source { name: "code", phase: "main", train_tokens: 17 * 200, val_tokens: 17 * 60 },
                Source {
                    name: "math",
                    phase: "anneal",
                    train_tokens: 17 * 100,
                    val_tokens: 17 * 10,
                },
            ],
            60_000,
            17 * 150,
            false,
        );
        Corpus::open(&DataConfig { dir: dir.into(), seq: SEQ, ..DataConfig::default() }).unwrap()
    }

    fn cfg() -> HeldOutConfig {
        HeldOutConfig {
            seed: 5,
            slices: vec![
                slice("overall", &[], 20),
                slice("code", &["code"], 10),
                slice("web", &["web"], 10),
                slice("absent", &["nothing"], 10),
            ],
        }
    }

    #[test]
    fn windows_read_back_what_read_shard_reads() {
        let dir = tempfile::tempdir().unwrap();
        let corpus = fixture(dir.path());
        let sh = corpus.shards.iter().position(|s| s.split == Split::Train).unwrap();
        let whole = ncm_data::shards::read_shard(&corpus.shards[sh].path).unwrap();
        let w = corpus.read_window(&WindowRef { shard: sh as u32, window: 3 }).unwrap();
        assert_eq!(w, whole[3 * 17..4 * 17]);
        assert!(corpus.read_window(&WindowRef { shard: sh as u32, window: 10_000 }).is_err());
    }

    #[test]
    fn the_stream_is_a_function_of_seed_and_cursor_and_skips_other_phases() {
        let dir = tempfile::tempdir().unwrap();
        let corpus = fixture(dir.path());
        let a: Vec<_> = (0..200).map(|i| corpus.train_window(9, i)).collect();
        let b: Vec<_> = (0..200).map(|i| corpus.train_window(9, i)).collect();
        let c: Vec<_> = (0..200).map(|i| corpus.train_window(10, i)).collect();
        assert_eq!(a, b);
        assert_ne!(a, c);
        for w in &a {
            let sh = &corpus.shards[w.shard as usize];
            assert_eq!(sh.split, Split::Train);
            assert_ne!(sh.source, "math", "an anneal source is not drawn in the main phase");
        }
        // Both main sources are drawn, near their token share (2 : 1).
        let web = a.iter().filter(|w| corpus.shards[w.shard as usize].source == "web").count();
        assert!((100..170).contains(&web), "web windows: {web}");
        assert_eq!(corpus.train_mix().len(), 2);
    }

    #[test]
    fn held_out_slices_are_stable_per_seed_and_differ_across_seeds() {
        let dir = tempfile::tempdir().unwrap();
        let corpus = fixture(dir.path());
        let a = HeldOut::build(&corpus, &cfg());
        let b = HeldOut::build(&corpus, &cfg());
        assert_eq!(a, b);
        let other = HeldOut::build(&corpus, &HeldOutConfig { seed: 6, ..cfg() });
        assert_ne!(a.slice("overall"), other.slice("overall"));
        assert_eq!(a.slice("overall").unwrap().len(), 20);
        assert_eq!(a.slice("code").unwrap().len(), 10);
        assert!(a.slice("absent").unwrap().is_empty());
        assert!(a.slice("missing").is_none());
    }

    #[test]
    fn held_out_slices_are_disjoint_from_each_other_and_from_training() {
        let dir = tempfile::tempdir().unwrap();
        let corpus = fixture(dir.path());
        let held = HeldOut::build(&corpus, &cfg());
        let mut seen = HashSet::new();
        for s in &held.slices {
            for w in &s.windows {
                assert!(seen.insert(*w), "{w:?} is in two slices");
                assert_eq!(corpus.shards[w.shard as usize].split, Split::Val);
            }
        }
        // The code slice only holds code windows.
        for w in &held.slice("code").unwrap().windows {
            assert_eq!(corpus.shards[w.shard as usize].source, "code");
        }
        // No held-out token sequence appears in any training window (the synthetic tokens are
        // position-dependent, so equal windows would mean the same place).
        let held_tokens: HashSet<Vec<u16>> =
            held.slices.iter().flat_map(|s| corpus.read_windows(&s.windows).unwrap()).collect();
        for i in 0..2000 {
            let t = corpus.read_window(&corpus.train_window(1, i)).unwrap();
            assert!(!held_tokens.contains(&t));
        }
    }

    #[test]
    fn a_slice_larger_than_its_pool_takes_the_whole_pool() {
        let dir = tempfile::tempdir().unwrap();
        let corpus = fixture(dir.path());
        let held = HeldOut::build(
            &corpus,
            &HeldOutConfig { seed: 1, slices: vec![slice("code", &["code"], 1000)] },
        );
        assert_eq!(held.slice("code").unwrap().len(), 60);
    }
}
