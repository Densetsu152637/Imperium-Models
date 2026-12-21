use ncm_server::chat::{Message, Role, ToolCall, ToolDef, encode_aligned_prefix, render};
use ncm_server::vocab::Vocab;
use serde_json::json;

#[derive(Clone, Copy, Debug)]
pub(super) enum Arm {
    LeftPadded,
    Aligned,
}

impl Arm {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::LeftPadded => "left-padded",
            Self::Aligned => "aligned",
        }
    }
}

pub(super) struct Case {
    pub id: &'static str,
    pub turns: Vec<Message>,
    pub tools: Vec<ToolDef>,
    pub expected: &'static str,
}

pub(super) fn fixtures() -> Vec<Case> {
    let system = Message::new(
        Role::System,
        "Give only the requested final answer. Use no commentary or Markdown.",
    );
    let simple = |id, prompt, expected| Case {
        id,
        turns: vec![system.clone(), Message::new(Role::User, prompt)],
        tools: Vec::new(),
        expected,
    };
    let mut call = Message::new(Role::Assistant, "");
    call.tool_calls.push(ToolCall {
        id: "stock-check".into(),
        name: "inventory".into(),
        arguments: r#"{"sku":"fern"}"#.into(),
    });
    vec![
        simple("arithmetic", "What is 17 + 26? Give the numeral only.", "43"),
        simple("extraction", "From RED=91; BLUE=24; GOLD=37, copy only the value of BLUE.", "24"),
        simple(
            "ordering",
            "Arrival order was Rosa, Mika, Ivo, then Lea. Who arrived immediately before Ivo? \
             Give the name only.",
            "Mika",
        ),
        simple(
            "rule",
            "A parcel qualifies only if it weighs less than 8 kg and is sealed. \
             This parcel weighs exactly 8 kg and is sealed. Answer YES or NO.",
            "NO",
        ),
        Case {
            id: "revision",
            turns: vec![
                system.clone(),
                Message::new(Role::User, "Remember that the pickup code is 571."),
                Message::new(Role::Assistant, "571"),
                Message::new(
                    Role::User,
                    "Replace that pickup code with 862. What is the current code? \
                     Give only the code.",
                ),
            ],
            tools: Vec::new(),
            expected: "862",
        },
        Case {
            id: "tool-result",
            turns: vec![
                system,
                Message::new(Role::User, "Get the in-stock quantity for fern."),
                call,
                Message::new(Role::Tool, r#"{"sku":"fern","in_stock":12}"#),
                Message::new(
                    Role::User,
                    "Use the existing tool result. Give only the in-stock quantity as a numeral.",
                ),
            ],
            tools: vec![ToolDef {
                name: "inventory".into(),
                description: "Report in-stock quantity for a SKU".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {"sku": {"type": "string"}},
                    "required": ["sku"]
                }),
            }],
            expected: "12",
        },
    ]
}

#[derive(Debug)]
pub(super) struct Prompt {
    pub tokens: Vec<u32>,
    pub boundary: usize,
}

pub(super) fn pack(vocab: &Vocab, case: &Case, unit: usize) -> Result<[Prompt; 2], String> {
    let text = render(&case.turns, &case.tools, true);
    let prefix = render(&case.turns[..1], &case.tools, false);
    let encode = |text| vocab.encode(text).map_err(|_| "fixture encoding failed".to_string());
    let plain = encode(&text)?;
    let leading = encode(&prefix)?;
    let (tokens, boundary) = encode_aligned_prefix(vocab, &case.turns, &case.tools, unit)
        .map_err(|_| "aligned fixture encoding failed".to_string())?;
    let Some(suffix) = plain.strip_prefix(leading.as_slice()) else {
        return Err("system turn does not tokenize as a prefix".into());
    };
    let expected_boundary = (leading.len() + 1).next_multiple_of(unit);
    if boundary != expected_boundary
        || tokens.get(..leading.len()) != Some(leading.as_slice())
        || tokens.get(leading.len()) != Some(&vocab.ids.eoc)
        || !tokens[leading.len() + 1..boundary].iter().all(|&token| token == vocab.ids.pad)
        || tokens.get(boundary..) != Some(suffix)
    {
        return Err("aligned packing changed fixture tokens beyond the layout tokens".into());
    }

    // The explicit left padding and last complete stable concept match the cache-hit experiment.
    let pad = plain.len().next_multiple_of(unit) - plain.len();
    let mut baseline = vec![vocab.ids.pad; pad];
    baseline.extend(plain);
    let baseline_boundary = (pad + leading.len()) / unit * unit;
    Ok([Prompt { tokens: baseline, boundary: baseline_boundary }, Prompt { tokens, boundary }])
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use ncm_server::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer};

    use super::*;

    #[test]
    fn paired_packing_preserves_turns_and_varies_suffix_lengths() {
        let vocab = Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap();
        let mut suffix_lengths = HashSet::new();
        let mut baseline_pads = HashSet::new();
        let mut shared_prefix = None;
        for case in fixtures() {
            let [left, aligned] = pack(&vocab, &case, 4).unwrap();
            let text = render(&case.turns, &case.tools, true);
            let expected = vocab.encode(&text).unwrap();
            let pad = left.tokens.len() - expected.len();
            assert_eq!(&left.tokens[..pad], vec![vocab.ids.pad; pad]);
            assert_eq!(&left.tokens[pad..], expected.as_slice());
            assert_eq!(left.tokens.len() % 4, 0);
            assert_eq!(left.boundary % 4, 0);
            assert_eq!(aligned.boundary % 4, 0);
            let restored: Vec<_> = aligned
                .tokens
                .iter()
                .copied()
                .filter(|&token| token != vocab.ids.pad && token != vocab.ids.eoc)
                .collect();
            assert_eq!(restored, expected, "{}", case.id);
            let prefix = &aligned.tokens[..aligned.boundary];
            if case.tools.is_empty() {
                let first = shared_prefix.get_or_insert_with(|| prefix.to_vec());
                assert_eq!(first.as_slice(), prefix);
            } else {
                assert!(text.contains("<tool_call>"));
                assert!(text.contains("<tool_response>"));
                let tool_prefix = render(&case.turns[..1], &case.tools, false);
                let tool_offset = vocab.encode(&tool_prefix).unwrap().len();
                assert_eq!(aligned.tokens[tool_offset], vocab.ids.eoc);
            }
            suffix_lengths.insert(aligned.tokens.len() - aligned.boundary);
            baseline_pads.insert(pad);
        }
        assert!(suffix_lengths.len() >= 4);
        assert!(baseline_pads.len() > 1);
    }
}
