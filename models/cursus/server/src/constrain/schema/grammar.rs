//! Incremental JSON grammar. Each stack is one viable interpretation of the prefix.
//! Keep the transitions together so a token spanning several states uses the same
//! checks as the corresponding sequence of single-byte tokens.

use std::sync::Arc;

use super::{Field, Rule};
use crate::constrain::{JsonState, MAX_OUTSIDE_SPACE, Mode, is_space};

const MAX_BRANCHES: usize = 1024;

#[derive(Clone)]
pub(super) struct Grammar {
    branches: Vec<Branch>,
    utf8: Utf8Prefix,
}

// A tokenizer can split a scalar across tokens. Reject malformed bytes before the
// output parser can replace them with a different, valid character.
#[derive(Clone, Default)]
struct Utf8Prefix {
    bytes: [u8; 4],
    len: usize,
}

impl Utf8Prefix {
    fn step(&mut self, byte: u8) -> bool {
        if self.len == self.bytes.len() {
            return false;
        }
        if byte.is_ascii() {
            return self.len == 0;
        }
        self.bytes[self.len] = byte;
        self.len += 1;
        match std::str::from_utf8(&self.bytes[..self.len]) {
            Ok(_) => {
                self.len = 0;
                true
            }
            Err(error) => error.error_len().is_none() && self.len < self.bytes.len(),
        }
    }
}

#[derive(Clone, PartialEq)]
struct Branch {
    stack: Vec<Frame>,
    spaces: usize,
}

#[derive(Clone, PartialEq)]
enum Frame {
    Value(Arc<Rule>),
    Literal(Arc<[u8]>, usize),
    Punctuation(u8),
    Key(Arc<[Field]>, u64),
    ObjectTail(Arc<[Field]>, u64),
    ArrayFirst(Arc<Rule>),
    ArrayTail(Arc<Rule>),
    String(JsonState),
    Number(JsonState, Option<IntegerPrefix>),
}

// Only integer branches need a magnitude. A number alternative can still use
// serde_json's floating-point representation when a value exceeds these bounds.
#[derive(Clone, PartialEq)]
struct IntegerPrefix {
    negative: bool,
    magnitude: u64,
}

impl IntegerPrefix {
    fn start(first: u8) -> Self {
        match first {
            b'-' => Self { negative: true, magnitude: 0 },
            digit => Self { negative: false, magnitude: u64::from(digit - b'0') },
        }
    }

    fn append(&mut self, byte: u8) -> bool {
        if !byte.is_ascii_digit() {
            return false;
        }
        let digit = u64::from(byte - b'0');
        let next = self.magnitude.checked_mul(10).and_then(|n| n.checked_add(digit));
        let Some(magnitude) = next else { return false };
        // serde_json parses -0 as a float and permits negative integers down to i64::MIN.
        if self.negative && (magnitude == 0 || magnitude > i64::MIN.unsigned_abs()) {
            return false;
        }
        self.magnitude = magnitude;
        true
    }
}

// Overlapping anyOf alternatives can converge at a delimiter. Count each distinct
// continuation once so an array of ambiguous elements cannot multiply the states.
#[derive(Default)]
struct Continuations(Vec<Branch>);

impl Continuations {
    fn push(&mut self, branch: Branch) {
        if !self.0.contains(&branch) {
            self.0.push(branch);
        }
    }

    fn overflowed(&self) -> bool {
        self.0.len() > MAX_BRANCHES
    }
}

impl Grammar {
    /// Begin with one empty prefix for the compiled root rule.
    pub(super) fn new(rule: Arc<Rule>) -> Self {
        let branch = Branch { stack: vec![Frame::Value(rule)], spaces: 0 };
        Self { branches: vec![branch], utf8: Utf8Prefix::default() }
    }

    /// At least one surviving interpretation permits termination here.
    pub(super) fn complete(&self) -> bool {
        if self.utf8.len != 0 {
            return false;
        }
        self.branches.iter().any(|branch| match branch.stack.as_slice() {
            [] => true,
            [Frame::Number(state, _)] => number_done(state),
            _ => false,
        })
    }

    /// Consume one text token. Discard the trial state on failure.
    pub(super) fn feed(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut next = Continuations::default();
        for &byte in bytes {
            if !self.utf8.step(byte) {
                return false;
            }
            for branch in self.branches.drain(..) {
                branch.step(byte, &mut next);
                if next.overflowed() {
                    return false;
                }
            }
            if next.0.is_empty() {
                return false;
            }
            std::mem::swap(&mut self.branches, &mut next.0);
        }
        true
    }
}

fn number_done(state: &JsonState) -> bool {
    matches!(state.mode, Mode::NumZero | Mode::NumInt | Mode::NumFrac | Mode::NumExp)
}

fn can_close(fields: &[Field], seen: u64) -> bool {
    fields.iter().enumerate().all(|(i, field)| !field.required || seen & (1 << i) != 0)
}

impl Branch {
    fn step(mut self, byte: u8, next: &mut Continuations) {
        // Numbers have no explicit end marker. Reprocess their delimiter in the parent.
        if let Some(Frame::Number(state, _)) = self.stack.last()
            && number_done(state)
            && (is_space(byte) || matches!(byte, b',' | b']' | b'}'))
        {
            self.stack.pop();
        }
        // Bound runs between symbols. Whitespace inside a string belongs to its value.
        if is_space(byte)
            && !matches!(
                self.stack.last(),
                Some(Frame::Literal(..) | Frame::String(_) | Frame::Number(..))
            )
        {
            if self.spaces < MAX_OUTSIDE_SPACE {
                self.spaces += 1;
                next.push(self);
            }
            return;
        }
        self.spaces = 0;
        let Some(frame) = self.stack.pop() else { return };
        match frame {
            Frame::Value(rule) => return self.start(&rule, byte, next),
            Frame::Key(fields, seen) => return self.key(&fields, seen, byte, next),
            Frame::Literal(text, offset) => {
                if text[offset] != byte {
                    return;
                }
                if offset + 1 < text.len() {
                    self.stack.push(Frame::Literal(text, offset + 1));
                }
            }
            Frame::Punctuation(expected) if expected == byte => {}
            Frame::ObjectTail(fields, seen) => match byte {
                b'}' if can_close(&fields, seen) => {}
                b',' if (seen.count_ones() as usize) < fields.len() => {
                    self.stack.push(Frame::Key(fields, seen));
                }
                _ => return,
            },
            Frame::ArrayFirst(item) if byte != b']' => {
                self.stack.push(Frame::ArrayTail(item.clone()));
                return self.start(&item, byte, next);
            }
            Frame::ArrayFirst(_) => {}
            Frame::ArrayTail(item) => match byte {
                b']' => {}
                b',' => {
                    self.stack.push(Frame::ArrayTail(item.clone()));
                    self.stack.push(Frame::Value(item));
                }
                _ => return,
            },
            Frame::String(mut state) => {
                if !state.step(byte) {
                    return;
                }
                if state.mode != Mode::After {
                    self.stack.push(Frame::String(state));
                }
            }
            Frame::Number(mut state, mut integer) => {
                if let Some(prefix) = &mut integer
                    && !prefix.append(byte)
                {
                    return;
                }
                if !state.step(byte) {
                    return;
                }
                self.stack.push(Frame::Number(state, integer));
            }
            Frame::Punctuation(_) => return,
        }
        next.push(self);
    }

    fn key(self, fields: &Arc<[Field]>, seen: u64, byte: u8, next: &mut Continuations) {
        if byte == b'}' && seen == 0 && can_close(fields, seen) {
            next.push(self);
            return;
        }
        if byte != b'"' {
            return;
        }
        for (index, field) in fields.iter().enumerate() {
            let bit = 1 << index;
            if seen & bit == 0 {
                let mut branch = self.clone();
                branch.stack.push(Frame::ObjectTail(fields.clone(), seen | bit));
                branch.stack.push(Frame::Value(field.value.clone()));
                branch.stack.push(Frame::Punctuation(b':'));
                branch.stack.push(Frame::Literal(field.quoted.clone(), 1));
                next.push(branch);
            }
        }
    }

    fn start(mut self, rule: &Rule, byte: u8, next: &mut Continuations) {
        match rule {
            Rule::Choice(options) => {
                for option in options {
                    if next.overflowed() {
                        break;
                    }
                    self.clone().start(option, byte, next);
                }
                return;
            }
            Rule::Literal(_, text) if text[0] == byte => {
                if text.len() > 1 {
                    self.stack.push(Frame::Literal(text.clone(), 1));
                }
            }
            Rule::Object(fields) if byte == b'{' => self.stack.push(Frame::Key(fields.clone(), 0)),
            Rule::Array(item) if byte == b'[' => self.stack.push(Frame::ArrayFirst(item.clone())),
            Rule::String if byte == b'"' => {
                let mut state = JsonState::new();
                state.value(byte);
                self.stack.push(Frame::String(state));
            }
            Rule::Number | Rule::Integer if byte == b'-' || byte.is_ascii_digit() => {
                let mut state = JsonState::new();
                state.value(byte);
                let integer = matches!(rule, Rule::Integer).then(|| IntegerPrefix::start(byte));
                self.stack.push(Frame::Number(state, integer));
            }
            _ => return,
        }
        next.push(self);
    }
}
