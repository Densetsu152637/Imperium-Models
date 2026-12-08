//! The teacher cache file: a header and fixed-size records, one per training sequence.
//!
//! ```text
//! "NCMTCH01"  u64 header_len  header (JSON)  then per sequence, little-endian:
//!   u64 fingerprint of the window's input tokens
//!   u16 ids[seq * k]      the cached token ids of each position
//!   f32 weights[seq * k]  their probabilities q (sum 1 per position; 0 for padding)
//! ```
//!
//! Records are in sequence order from `header.first`, so record `s` is at a fixed offset and a
//! run reads any sequence without an index. Weights are stored as the f32 bits written, so a
//! cache round-trips exactly.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, IoContext, Result};

const MAGIC: &[u8; 8] = b"NCMTCH01";

/// How a position's `k` entries were chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Selection {
    /// The `k` most probable tokens, probabilities renormalised over them.
    TopK,
    /// `k` draws from the teacher's distribution, weights = draw frequencies (padded with
    /// zero-weight entries when draws repeat).
    Sampled,
}

impl Selection {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "topk" => Ok(Self::TopK),
            "sampled" => Ok(Self::Sampled),
            other => Err(Error::Config(format!("selection `{other}` is not topk or sampled"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheHeader {
    /// Entries of the teacher's vocabulary (ids are below it).
    pub vocab: usize,
    /// Positions per sequence.
    pub seq: usize,
    /// Entries per position.
    pub k: usize,
    pub selection: Selection,
    /// The run sequence number of the first record.
    pub first: u64,
    /// Records in the file.
    pub sequences: u64,
    /// The data seed the windows were read with, and the draw seed of `sampled`; informative.
    pub data_seed: u64,
    pub draw_seed: u64,
}

impl CacheHeader {
    fn record_bytes(&self) -> u64 {
        8 + (self.seq * self.k) as u64 * 6
    }
}

/// One sequence's entries, row-major `[seq, k]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub fingerprint: u64,
    pub ids: Vec<u16>,
    pub weights: Vec<f32>,
}

/// A fingerprint of a window's input tokens (what a record was scored on).
pub fn fingerprint(tokens: &[i32]) -> u64 {
    tokens.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
        crate::rng::mix(h ^ u64::from(t as u32)).wrapping_add(0x9E37_79B9_7F4A_7C15)
    })
}

pub struct CacheWriter {
    out: BufWriter<File>,
    header: CacheHeader,
    written: u64,
    path: PathBuf,
}

impl CacheWriter {
    /// Creates the file (replacing one) and writes the header.
    pub fn create(path: &Path, header: CacheHeader) -> Result<Self> {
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

    /// Appends the next sequence's record.
    pub fn push(&mut self, record: &Record) -> Result<()> {
        let n = self.header.seq * self.header.k;
        if record.ids.len() != n || record.weights.len() != n {
            return Err(Error::Data(format!(
                "a record has {} ids and {} weights, the header says {n}",
                record.ids.len(),
                record.weights.len()
            )));
        }
        if self.written == self.header.sequences {
            return Err(Error::Data("more records than the header's sequence count".into()));
        }
        let io = |e| Error::Io { context: format!("writing {}", self.path.display()), source: e };
        let mut bytes = Vec::with_capacity(self.header.record_bytes() as usize);
        bytes.extend_from_slice(&record.fingerprint.to_le_bytes());
        for id in &record.ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        for w in &record.weights {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.out.write_all(&bytes).map_err(io)?;
        self.written += 1;
        Ok(())
    }

    /// Flushes; the file must hold exactly the header's sequence count.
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

pub struct CacheReader {
    file: File,
    header: CacheHeader,
    start: u64,
    path: PathBuf,
}

impl CacheReader {
    pub fn open(path: &Path) -> Result<Self> {
        let ctx = || format!("reading {}", path.display());
        let mut file = File::open(path).ctx(ctx())?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic).ctx(ctx())?;
        if &magic != MAGIC {
            return Err(Error::Data(format!("{} is not a teacher cache", path.display())));
        }
        let mut len = [0u8; 8];
        file.read_exact(&mut len).ctx(ctx())?;
        let len = u64::from_le_bytes(len);
        if len > 1 << 20 {
            return Err(Error::Data(format!("{}: an implausible header", path.display())));
        }
        let mut json = vec![0u8; len as usize];
        file.read_exact(&mut json).ctx(ctx())?;
        let header: CacheHeader = serde_json::from_slice(&json)?;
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

    pub fn header(&self) -> &CacheHeader {
        &self.header
    }

    /// Whether the cache holds run sequence `sequence`.
    pub fn contains(&self, sequence: u64) -> bool {
        sequence >= self.header.first && sequence - self.header.first < self.header.sequences
    }

    /// The record of run sequence `sequence`.
    pub fn read(&mut self, sequence: u64) -> Result<Record> {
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
        let n = h.seq * h.k;
        let ctx = format!("reading {}", self.path.display());
        self.file.seek(SeekFrom::Start(at)).ctx(&ctx)?;
        let mut bytes = vec![0u8; h.record_bytes() as usize];
        self.file.read_exact(&mut bytes).ctx(&ctx)?;
        let fingerprint = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        let ids =
            bytes[8..8 + 2 * n].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let weights = bytes[8 + 2 * n..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Record { fingerprint, ids, weights })
    }
}
