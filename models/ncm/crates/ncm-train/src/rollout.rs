//! Greedy rollouts of the frozen autoregressive path (arm 8f's training data) and their file.
//!
//! For each training sequence (a window of `seq` input tokens, whole blocks) and each block, the
//! autoregressive path is run greedily from the true text before the block, starting after a
//! known prefix of the block's own true tokens: the block's rollout is that prefix and what the
//! path writes after it (`ar_only`, temperature 0). The known prefix length of a block is a pure
//! function of the draw seed, the sequence number and the block ([`known_for`]), uniform over
//! `0..block` (the draft pass at decode time starts a round at any position). Block 0 has no text
//! before it and is left out of the draft loss: its rollout is the true tokens and its known
//! prefix is `block - 1`.
//!
//! ```text
//! "NCMROL01"  u64 header_len  header (JSON)  then per sequence, little-endian:
//!   u64 fingerprint of the window's input tokens
//!   u16 tokens[seq]   the rollouts, block after block
//!   u16 known[seq / block]
//! ```
//!
//! Records are in sequence order from `header.first`; a run reads sequence `s` at a fixed offset.
//! The eager reference session does the rolling out (one decoder pass per generated token), so
//! building a large file is slow: it is the part a fast-path (CUDA graph) session should replace.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::tensor::Device;
use ncm_model::hybrid::{DecodeOptions, Hooks, HybridLm, HybridSession};
use serde::{Deserialize, Serialize};

use crate::data::Corpus;
use crate::distill::cache::fingerprint;
use crate::error::{Error, IoContext, Result};
use crate::rng::hash2;

const MAGIC: &[u8; 8] = b"NCMROL01";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutHeader {
    /// Tokens per block.
    pub block: usize,
    /// Tokens per sequence (a whole number of blocks).
    pub seq: usize,
    /// The run sequence number of the first record, and the records in the file.
    pub first: u64,
    pub sequences: u64,
    /// The data seed the windows were read with and the seed of the known prefix lengths.
    pub data_seed: u64,
    pub draw_seed: u64,
}

impl RolloutHeader {
    fn blocks(&self) -> usize {
        self.seq / self.block
    }

    fn record_bytes(&self) -> u64 {
        8 + 2 * (self.seq + self.blocks()) as u64
    }
}

/// One sequence's rollouts.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutRecord {
    pub fingerprint: u64,
    pub tokens: Vec<u16>,
    pub known: Vec<u16>,
}

/// The known prefix length of block `block` of run sequence `sequence`: uniform over
/// `0..block_len` by the draw seed. Block 0 is `block_len - 1` (nothing precedes it).
pub fn known_for(draw_seed: u64, sequence: u64, block: usize, block_len: usize) -> usize {
    if block == 0 {
        return block_len - 1;
    }
    (hash2(hash2(draw_seed, sequence), block as u64) % block_len as u64) as usize
}

pub struct RolloutWriter {
    out: BufWriter<File>,
    header: RolloutHeader,
    written: u64,
    path: PathBuf,
}

impl RolloutWriter {
    pub fn create(path: &Path, header: RolloutHeader) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).ctx(format!("creating {}", dir.display()))?;
        }
        let file = File::create(path).ctx(format!("creating {}", path.display()))?;
        let mut out = BufWriter::new(file);
        let json = serde_json::to_vec(&header)?;
        let io = |e| Error::Io { context: format!("writing {}", path.display()), source: e };
        out.write_all(MAGIC).map_err(io)?;
        out.write_all(&(json.len() as u64).to_le_bytes()).map_err(io)?;
        out.write_all(&json).map_err(io)?;
        Ok(Self { out, header, written: 0, path: path.to_path_buf() })
    }

    pub fn push(&mut self, record: &RolloutRecord) -> Result<()> {
        if record.tokens.len() != self.header.seq || record.known.len() != self.header.blocks() {
            return Err(Error::Data(format!(
                "a rollout record has {} tokens and {} known lengths, the header says {} and {}",
                record.tokens.len(),
                record.known.len(),
                self.header.seq,
                self.header.blocks()
            )));
        }
        if self.written == self.header.sequences {
            return Err(Error::Data("more records than the header's sequence count".into()));
        }
        let mut bytes = Vec::with_capacity(self.header.record_bytes() as usize);
        bytes.extend_from_slice(&record.fingerprint.to_le_bytes());
        for t in record.tokens.iter().chain(&record.known) {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        self.out.write_all(&bytes).map_err(|e| Error::Io {
            context: format!("writing {}", self.path.display()),
            source: e,
        })?;
        self.written += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if self.written != self.header.sequences {
            return Err(Error::Data(format!(
                "{} holds {} of {} records",
                self.path.display(),
                self.written,
                self.header.sequences
            )));
        }
        self.out.flush().ctx(format!("writing {}", self.path.display()))
    }
}

pub struct RolloutReader {
    file: File,
    header: RolloutHeader,
    start: u64,
    path: PathBuf,
}

impl RolloutReader {
    pub fn open(path: &Path) -> Result<Self> {
        let ctx = || format!("reading {}", path.display());
        let mut file = File::open(path).ctx(ctx())?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic).ctx(ctx())?;
        if &magic != MAGIC {
            return Err(Error::Data(format!("{} is not a rollout file", path.display())));
        }
        let mut len = [0u8; 8];
        file.read_exact(&mut len).ctx(ctx())?;
        let len = u64::from_le_bytes(len);
        if len > 1 << 20 {
            return Err(Error::Data(format!("{}: an implausible header", path.display())));
        }
        let mut json = vec![0u8; len as usize];
        file.read_exact(&mut json).ctx(ctx())?;
        let header: RolloutHeader = serde_json::from_slice(&json)?;
        let start = 16 + len;
        let size = file.metadata().ctx(ctx())?.len();
        let want = start + header.sequences * header.record_bytes();
        if size != want {
            return Err(Error::Data(format!(
                "{} is {size} bytes, its header says {want} (truncated or extended)",
                path.display()
            )));
        }
        Ok(Self { file, header, start, path: path.to_path_buf() })
    }

    pub fn header(&self) -> &RolloutHeader {
        &self.header
    }

    pub fn contains(&self, sequence: u64) -> bool {
        sequence >= self.header.first && sequence - self.header.first < self.header.sequences
    }

    pub fn read(&mut self, sequence: u64) -> Result<RolloutRecord> {
        if !self.contains(sequence) {
            return Err(Error::Data(format!(
                "{} has sequences {}..{}, not {sequence}",
                self.path.display(),
                self.header.first,
                self.header.first + self.header.sequences
            )));
        }
        let h = &self.header;
        let at = self.start + (sequence - h.first) * h.record_bytes();
        let ctx = format!("reading {}", self.path.display());
        self.file.seek(SeekFrom::Start(at)).ctx(&ctx)?;
        let mut bytes = vec![0u8; h.record_bytes() as usize];
        self.file.read_exact(&mut bytes).ctx(&ctx)?;
        let fingerprint = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        let words: Vec<u16> =
            bytes[8..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        let (tokens, known) = words.split_at(h.seq);
        Ok(RolloutRecord { fingerprint, tokens: tokens.to_vec(), known: known.to_vec() })
    }
}

/// What a rollout build reads.
pub struct RolloutJob<'a> {
    /// The frozen autoregressive path's model (any hybrid; its generator is never run).
    pub model: &'a HybridLm,
    pub corpus: &'a Corpus,
    pub data_seed: u64,
    pub first: u64,
    pub sequences: u64,
    pub seq: usize,
    pub draw_seed: u64,
}

/// One sequence's rollouts: `truth` is the window's `seq` input tokens.
pub fn rollout_sequence(
    model: &HybridLm,
    device: &Device,
    truth: &[i32],
    sequence: u64,
    draw_seed: u64,
) -> RolloutRecord {
    let l = model.config().block;
    let nb = truth.len() / l;
    let mut session = HybridSession::new(model, truth.len() + l, device);
    let opts = DecodeOptions { ar_only: true, ..DecodeOptions::default() };
    let (mut tokens, mut known) = (Vec::with_capacity(truth.len()), Vec::with_capacity(nb));
    for b in 0..nb {
        let block = &truth[b * l..(b + 1) * l];
        let p = known_for(draw_seed, sequence, b, l);
        known.push(p as u16);
        if b == 0 {
            // Nothing before the first block to build a memory from.
            tokens.extend(block.iter().map(|&t| t as u16));
        } else {
            let snapshot = session.snapshot();
            if p > 0 {
                session.prefill(model, &block[..p]);
            }
            let (written, _) = session.generate_reply(model, l - p, &opts, &mut Hooks::default());
            tokens.extend(block[..p].iter().map(|&t| t as u16));
            tokens.extend(written.iter().map(|&t| t as u16));
            session.restore(&snapshot);
        }
        // On to the next block along the true text.
        session.prefill(model, block);
    }
    RolloutRecord { fingerprint: fingerprint(truth), tokens, known }
}

/// Writes the rollouts of sequences `first..first + sequences` to `out`.
pub fn build_rollouts(job: &RolloutJob, device: &Device, out: &Path) -> Result<RolloutHeader> {
    let model = job.model.valid();
    let device = device.clone().without_autodiff();
    let l = model.config().block;
    if !job.seq.is_multiple_of(l) || job.seq < 2 * l {
        return Err(Error::Config(format!(
            "rollouts need sequences of whole blocks (at least 2) of {l} tokens, not {}",
            job.seq
        )));
    }
    let header = RolloutHeader {
        block: l,
        seq: job.seq,
        first: job.first,
        sequences: job.sequences,
        data_seed: job.data_seed,
        draw_seed: job.draw_seed,
    };
    let mut writer = RolloutWriter::create(out, header.clone())?;
    for s in job.first..job.first + job.sequences {
        let window = job.corpus.read_train(job.data_seed, s, 1)?.remove(0);
        let truth: Vec<i32> = window[..job.seq].iter().map(|&t| i32::from(t)).collect();
        writer.push(&rollout_sequence(&model, &device, &truth, s, job.draw_seed))?;
    }
    writer.finish()?;
    Ok(header)
}
