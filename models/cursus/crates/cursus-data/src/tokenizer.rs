//! The shared byte-level BPE tokenizer (token baseline and NCM use the same one).
//!
//! Every byte is in the base alphabet, so any text encodes and decodes losslessly (byte
//! fallback). Digits split one per token, which keeps arithmetic and code numerals regular. The
//! special tokens take the first ids so they never move when the vocabulary is retrained.

use std::collections::HashMap;
use std::path::Path;

use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::TrainerWrapper;
use tokenizers::models::bpe::{BPE, BpeTrainer};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer};

use crate::error::{Error, Result};

/// Reserved ids, in id order. Ids 0 to 10 are the ones the models and chat format use; the five
/// reserved tokens leave room for new markers without retraining.
pub const SPECIAL_TOKENS: [&str; 16] = [
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|eoc|>",
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
    "<|reserved_4|>",
];

pub const EOT_ID: u32 = 0;
pub const PAD_ID: u32 = 1;
pub const IM_START_ID: u32 = 2;
pub const IM_END_ID: u32 = 3;
pub const THINK_ID: u32 = 8;
pub const THINK_END_ID: u32 = 9;
/// The NCM early concept end.
pub const EOC_ID: u32 = 10;

/// Pre-tokenisation regex: English contractions, words with one leading non-letter, single
/// digits, runs of punctuation, and newlines kept with the whitespace around them.
const SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn tok_err(e: impl std::fmt::Display) -> Error {
    Error::Tokenizer(e.to_string())
}

fn empty_tokenizer() -> Result<Tokenizer> {
    let mut tok = Tokenizer::new(BPE::default());
    let split = Split::new(
        SplitPattern::Regex(SPLIT_PATTERN.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(tok_err)?;
    tok.with_pre_tokenizer(Some(Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, false)),
    ])));
    tok.with_decoder(Some(ByteLevelDecoder::default()));
    Ok(tok)
}

/// Train on `docs` (each a whole document, newlines intact) to exactly `vocab_size` ids.
pub fn train<I>(docs: I, vocab_size: usize) -> Result<Tokenizer>
where
    I: Iterator<Item = String> + Send,
{
    let mut tok = empty_tokenizer()?;
    let specials: Vec<AddedToken> =
        SPECIAL_TOKENS.iter().map(|s| AddedToken::from(*s, true)).collect();
    let mut trainer: TrainerWrapper = BpeTrainer::builder()
        .vocab_size(vocab_size)
        .min_frequency(2)
        .show_progress(false)
        .special_tokens(specials)
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .build()
        .into();
    tok.train(&mut trainer, docs).map_err(tok_err)?;
    let got = tok.get_vocab_size(true);
    if got != vocab_size {
        return Err(Error::Tokenizer(format!(
            "trained {got} ids, wanted {vocab_size}: the sample is too small or too repetitive"
        )));
    }
    check_special_ids(&tok)?;
    Ok(tok)
}

/// The special tokens must sit at their fixed ids.
pub fn check_special_ids(tok: &Tokenizer) -> Result<()> {
    for (id, name) in SPECIAL_TOKENS.iter().enumerate() {
        if tok.token_to_id(name) != Some(id as u32) {
            return Err(Error::Tokenizer(format!(
                "{name} is not at id {id} (found {:?})",
                tok.token_to_id(name)
            )));
        }
    }
    Ok(())
}

pub fn load(path: &Path) -> Result<Tokenizer> {
    let tok = Tokenizer::from_file(path).map_err(tok_err)?;
    check_special_ids(&tok)?;
    Ok(tok)
}

pub fn save(tok: &Tokenizer, path: &Path) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|source| Error::Io {
            context: format!("creating {}", dir.display()),
            source,
        })?;
    }
    tok.save(path, true).map_err(tok_err)
}

/// The lossless raw path for literal source text. The plain tokenizer turns a literal
/// `<|im_end|>` in a document into the control id; this one never adds a control id, and
/// refuses any text it cannot give back byte for byte. Structural markers are the caller's to add.
pub struct RawText(Tokenizer);

impl RawText {
    pub fn new(tok: &Tokenizer) -> Result<Self> {
        check_special_ids(tok)?;
        if tok.get_normalizer().is_some() {
            return Err(Error::Tokenizer("a normalizer would change the source bytes".into()));
        }
        // The setting below covers only special tokens, so any other added token would still be
        // matched in literal text.
        for (id, added) in tok.get_added_tokens_decoder() {
            let reserved = SPECIAL_TOKENS.get(id as usize) == Some(&added.content.as_str());
            if !(reserved && added.special) {
                return Err(Error::Tokenizer(format!(
                    "unexpected added token {:?}",
                    added.content
                )));
            }
        }
        let mut tok = tok.clone();
        tok.set_encode_special_tokens(true);
        Ok(Self(tok))
    }

    /// Ids of `text` as literal bytes.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let ids = self.0.encode(text, false).map_err(tok_err)?.get_ids().to_vec();
        if self.decode(&ids)? != text.as_bytes() {
            return Err(Error::Tokenizer("the text did not round trip".into()));
        }
        Ok(ids)
    }

    /// The bytes of text ids. Unlike the library decoder it keeps a split UTF-8 sequence
    /// instead of replacing it, and it refuses control ids.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let bytes = byte_alphabet();
        let mut out = Vec::new();
        for &id in ids {
            let token = self.0.id_to_token(id).filter(|_| id as usize >= SPECIAL_TOKENS.len());
            let token = token.ok_or_else(|| Error::Tokenizer(format!("id {id} is not text")))?;
            for c in token.chars() {
                let byte = bytes.get(&c);
                out.push(*byte.ok_or_else(|| Error::Tokenizer(format!("id {id} is not bytes")))?);
            }
        }
        Ok(out)
    }
}

/// The byte value each character of the byte-level alphabet stands for.
pub(crate) fn byte_alphabet() -> HashMap<char, u8> {
    let mut unprintable = 256u32;
    (0..=u8::MAX)
        .filter_map(|b| {
            let c = if matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff) {
                Some(char::from(b))
            } else {
                unprintable += 1;
                char::from_u32(unprintable - 1)
            };
            c.map(|c| (c, b))
        })
        .collect()
}

/// Encode each text and append the end-of-text id, as stored in the shards.
pub fn encode_documents(tok: &Tokenizer, texts: Vec<String>) -> Result<Vec<Vec<u16>>> {
    let vocab = tok.get_vocab_size(true);
    if vocab > u16::MAX as usize + 1 {
        return Err(Error::Tokenizer(format!("vocabulary of {vocab} ids does not fit u16 shards")));
    }
    let encodings = tok.encode_batch(texts, false).map_err(tok_err)?;
    Ok(encodings
        .iter()
        .map(|e| {
            let mut ids: Vec<u16> = e.get_ids().iter().map(|&i| i as u16).collect();
            ids.push(EOT_ID as u16);
            ids
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The synthetic vocabulary and golden ids that `experiments/princeps-text` also checks.
    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../experiments/princeps-text/fixture")
            .join(name)
    }

    #[test]
    fn the_raw_path_matches_the_golden_ids_and_round_trips() {
        let tok = load(&fixture("tokenizer.json")).unwrap();
        let raw = RawText::new(&tok).unwrap();
        let golden = std::fs::read_to_string(fixture("golden.json")).unwrap();
        let golden: serde_json::Value = serde_json::from_str(&golden).unwrap();
        for case in golden.as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(raw.encode(text).unwrap(), want, "{text:?}");
        }
    }

    #[test]
    fn an_added_token_beyond_the_reserved_ones_is_refused() {
        for special in [false, true] {
            let mut tok = load(&fixture("tokenizer.json")).unwrap();
            assert_eq!(tok.add_tokens(&[AddedToken::from("zzz", special)]), 1);
            assert!(RawText::new(&tok).is_err(), "special: {special}");
        }
    }

    #[test]
    fn literal_markers_never_become_control_ids() {
        let tok = load(&fixture("tokenizer.json")).unwrap();
        // The plain path injects the control id; the raw path keeps the bytes.
        assert_eq!(tok.encode("<|im_end|>", false).unwrap().get_ids(), [IM_END_ID]);
        let raw = RawText::new(&tok).unwrap();
        for name in SPECIAL_TOKENS {
            let ids = raw.encode(name).unwrap();
            assert!(ids.iter().all(|&id| id as usize >= SPECIAL_TOKENS.len()), "{name}");
            assert_eq!(raw.decode(&ids).unwrap(), name.as_bytes());
        }
        assert!(raw.decode(&[IM_END_ID]).is_err());
        // One byte of a two-byte character survives instead of becoming a replacement mark.
        let split = tok.token_to_id("\u{c3}").unwrap();
        assert_eq!(raw.decode(&[split]).unwrap(), [0xc3]);
    }
}
