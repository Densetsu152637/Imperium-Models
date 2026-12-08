//! Bytes per token: what turns nats per token into bits per byte.
//!
//! A token's bytes are the UTF-8 bytes it stands for. Special tokens (end of text, chat and tool
//! markers, reserved ids) count as zero bytes but their negative log-likelihood is still
//! counted, so the figure is the full code length of the stored stream per byte of text.

use std::path::Path;

use crate::error::Result;

/// Byte length of every token id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBytes {
    lens: Vec<u32>,
    /// The bytes themselves, for decoding generated tokens back to text.
    bytes: Vec<Vec<u8>>,
}

/// GPT-2's byte-to-unicode table, inverted: the byte a vocabulary character stands for.
fn byte_of_char(c: char) -> Option<u8> {
    let cp = c as u32;
    let direct =
        |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    if direct(cp) {
        return Some(cp as u8);
    }
    if cp >= 256 {
        // The unmapped bytes (0..=32, 127..=160, 173) took 256.. in byte order.
        let n = cp - 256;
        let mut rank = 0;
        for b in 0u32..256 {
            if !direct(b) {
                if rank == n {
                    return Some(b as u8);
                }
                rank += 1;
            }
        }
    }
    None
}

impl TokenBytes {
    /// From explicit byte strings (tests, other tokenizers).
    pub fn from_bytes(bytes: Vec<Vec<u8>>) -> Self {
        let lens = bytes.iter().map(|b| b.len() as u32).collect();
        Self { lens, bytes }
    }

    /// From a byte-level BPE tokenizer file (`ncm_data::tokenizer`): each vocabulary string is
    /// mapped back through the byte-level alphabet; added special tokens are empty.
    pub fn from_tokenizer_file(path: &Path) -> Result<Self> {
        let tok = ncm_data::tokenizer::load(path)?;
        let vocab = tok.get_vocab(true);
        let specials = tok.get_added_tokens_decoder();
        let size = vocab.values().copied().max().map_or(0, |m| m as usize + 1);
        let mut bytes = vec![Vec::new(); size];
        for (text, id) in vocab {
            if specials.get(&id).is_some_and(|t| t.special) {
                continue;
            }
            let decoded: Option<Vec<u8>> = text.chars().map(byte_of_char).collect();
            // A string outside the alphabet is not text (treated as zero bytes).
            bytes[id as usize] = decoded.unwrap_or_default();
        }
        Ok(Self::from_bytes(bytes))
    }

    pub fn len(&self) -> usize {
        self.lens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lens.is_empty()
    }

    /// Bytes of token `id` (0 for an id outside the table).
    pub fn bytes_of(&self, id: u16) -> u32 {
        self.lens.get(id as usize).copied().unwrap_or(0)
    }

    /// The bytes of token `id`.
    pub fn token(&self, id: u16) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    /// Total bytes of `tokens`.
    pub fn total(&self, tokens: &[u16]) -> u64 {
        tokens.iter().map(|&t| u64::from(self.bytes_of(t))).sum()
    }

    /// The text `tokens` spell (invalid UTF-8 replaced).
    pub fn text(&self, tokens: &[u16]) -> String {
        let mut out = Vec::new();
        for &t in tokens {
            out.extend_from_slice(self.token(t));
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_alphabet_inverts() {
        assert_eq!(byte_of_char('a'), Some(b'a'));
        // Space is the first unmapped byte: U+0100 stands for byte 0, so U+0120 for byte 32.
        assert_eq!(byte_of_char('\u{100}'), Some(0));
        assert_eq!(byte_of_char('\u{120}'), Some(32));
        assert_eq!(byte_of_char('\u{10A}'), Some(10));
        assert_eq!(byte_of_char('\u{20AC}'), None);
    }

    #[test]
    fn totals_and_text() {
        let t = TokenBytes::from_bytes(vec![vec![], b"ab".to_vec(), b"c".to_vec()]);
        assert_eq!(t.total(&[1, 2, 0, 1]), 5);
        assert_eq!(t.text(&[1, 2]), "abc");
        assert_eq!(t.bytes_of(99), 0);
    }
}
