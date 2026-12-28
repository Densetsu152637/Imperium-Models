use serde::Serialize;

use crate::verification::Control;

use super::super::fixture::{A, B, C, EOS, VOCAB, all, mask};

/// Fixture tokenizer mapping each known ID directly to its UTF-8 bytes.
pub(super) const TOKENIZER: [&str; VOCAB] =
    ["fn", "(", "let", "", "世界", "Bonjour", " à ", ")", "{", "}", "\"", ":"];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub(super) struct Workload {
    pub(super) name: &'static str,
    pub(super) prompt: &'static [usize],
    pub(super) budget: usize,
    eos: Option<usize>,
    default_legal: &'static [usize],
    masks: &'static [&'static [usize]],
}

impl Workload {
    pub(super) fn control(self) -> Control {
        let legal = if self.default_legal.is_empty() { all() } else { mask(self.default_legal) };
        let mut control = Control::new(legal, self.eos, None);
        for (index, legal) in self.masks.iter().enumerate() {
            control.set_mask(self.prompt.len() + index, mask(legal)).unwrap();
        }
        control
    }
}

pub(super) const CASES: [Workload; 6] = [
    Workload {
        name: "free-code",
        prompt: &[A, B],
        budget: 4,
        eos: None,
        default_legal: &[],
        masks: &[],
    },
    Workload {
        name: "constrained-code",
        prompt: &[A, B],
        budget: 4,
        eos: Some(EOS),
        default_legal: &[],
        masks: &[&[7, 10], &[8], &[9], &[EOS]],
    },
    Workload {
        name: "prose",
        prompt: &[5, 6, 5],
        budget: 4,
        eos: None,
        default_legal: &[],
        masks: &[],
    },
    Workload {
        name: "structured",
        prompt: &[8, 10, 4, 10, 11],
        budget: 5,
        eos: Some(EOS),
        default_legal: &[],
        masks: &[&[10], &[4, 5], &[10], &[9], &[EOS]],
    },
    Workload {
        name: "multilingual",
        prompt: &[5, 6, 4],
        budget: 4,
        eos: None,
        default_legal: &[],
        masks: &[&[4, 5, 6], &[4, 5]],
    },
    Workload {
        name: "rejection-heavy",
        prompt: &[A],
        budget: 4,
        eos: None,
        default_legal: &[A, C],
        masks: &[],
    },
];

pub(super) fn decode_bytes(ids: &[usize]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for &id in ids {
        out.extend_from_slice(TOKENIZER.get(id)?.as_bytes());
    }
    Some(out)
}
