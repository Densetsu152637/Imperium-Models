//! Valid tool-call JSON under schema-constrained decoding.
//!
//! A [`Schema`] describes one tool call (compact JSON, every field present, in order). A
//! [`Constraint`] is the byte-level automaton of that grammar: it says which bytes can extend a
//! prefix into a valid document, so a token is allowed when its bytes keep the automaton alive.
//! [`constrained_generate`] decodes a call with the model's logits masked to the allowed tokens
//! (greedy or sampled), allowing the end token only once the document is complete. [`validate`]
//! is the independent check (a real JSON parse plus a structural comparison with the schema).
//!
//! With the mask applied a completed output is valid by construction, so the figures that tell
//! models apart are how often decoding completes inside its token budget, how often it dead-ends,
//! and the **intervention rate**: the share of steps where the unconstrained argmax was not
//! allowed (a model that already writes the format needs the mask less). [`run_tasks`] reports
//! all of them.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::bytes::TokenBytes;
use super::genppl::{Sampling, pick_token};
use super::predict::NextToken;
use crate::error::{Error, Result};
use crate::rng::Rng;

/// What a tool call's JSON must look like.
#[derive(Debug, Clone, PartialEq)]
pub enum Schema {
    Null,
    Bool,
    /// `-?[1-9][0-9]{0,8}|0` (no `-0`).
    Integer,
    /// An integer with an optional fraction of up to 6 digits.
    Number,
    /// A string of printable ASCII (with `\"`, `\\`, `\n`, `\t`, `\/` escapes) of at most
    /// `max_len` characters.
    Str {
        max_len: usize,
    },
    /// One of the strings.
    Enum(Vec<String>),
    Array {
        items: Box<Schema>,
        max_items: usize,
    },
    /// Compact object with exactly these fields, in this order.
    Object(Vec<(String, Schema)>),
}

// ------------------------------------------------------------------------------- the automaton

#[derive(Debug, PartialEq)]
enum Node {
    Choice(Vec<Vec<u8>>),
    Str { max: usize },
    Int,
    Num,
    Arr { item: usize, max: usize },
    Obj(Vec<(Vec<u8>, usize)>),
}

fn compile(schema: &Schema, nodes: &mut Vec<Node>) -> Result<usize> {
    let node = match schema {
        Schema::Null => Node::Choice(vec![b"null".to_vec()]),
        Schema::Bool => Node::Choice(vec![b"true".to_vec(), b"false".to_vec()]),
        Schema::Integer => Node::Int,
        Schema::Number => Node::Num,
        Schema::Str { max_len } => Node::Str { max: *max_len },
        Schema::Enum(options) => {
            if options.is_empty() {
                return Err(Error::Config("an enum needs an option".into()));
            }
            let lits = options
                .iter()
                .map(|o| serde_json::to_string(o).map(String::into_bytes))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Node::Choice(lits)
        }
        Schema::Array { items, max_items } => {
            let item = compile(items, nodes)?;
            Node::Arr { item, max: *max_items }
        }
        Schema::Object(fields) => {
            if fields.is_empty() {
                return Err(Error::Config("an object schema needs a field".into()));
            }
            let mut out = Vec::new();
            for (name, s) in fields {
                let mut key = serde_json::to_string(name)?.into_bytes();
                key.push(b':');
                out.push((key, compile(s, nodes)?));
            }
            Node::Obj(out)
        }
    };
    nodes.push(node);
    Ok(nodes.len() - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    Minus,
    Zero,
    Digits(u8),
    Dot,
    Frac(u8),
}

impl NumState {
    fn complete(self) -> bool {
        matches!(self, NumState::Zero | NumState::Digits(_) | NumState::Frac(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrStage {
    FirstOrClose,
    CommaOrClose,
}

#[derive(Debug, Clone, PartialEq)]
enum Frame {
    /// A value of this node starts with the next byte.
    Value(usize),
    /// Inside a literal alternative: the options still alive (bit mask) and the bytes matched.
    Choice {
        node: usize,
        alive: u64,
        pos: usize,
    },
    StrBody {
        max: usize,
        len: usize,
        esc: bool,
    },
    Number {
        int: bool,
        state: NumState,
    },
    Arr {
        node: usize,
        count: usize,
        stage: ArrStage,
    },
    /// Matching field `idx`'s `"key":` literal.
    ObjKey {
        node: usize,
        idx: usize,
        pos: usize,
    },
    /// After field `idx`'s value: `,` or `}`.
    ObjAfter {
        node: usize,
        idx: usize,
    },
}

/// The automaton of one [`Schema`]: cheap to clone, so a token's bytes can be tried on a copy.
#[derive(Debug, Clone)]
pub struct Constraint {
    nodes: Arc<Vec<Node>>,
    stack: Vec<Frame>,
}

impl Constraint {
    pub fn new(schema: &Schema) -> Result<Self> {
        let mut nodes = Vec::new();
        let root = compile(schema, &mut nodes)?;
        if nodes.iter().any(|n| matches!(n, Node::Choice(o) if o.len() > 64)) {
            return Err(Error::Config("an enum has at most 64 options".into()));
        }
        Ok(Self { nodes: Arc::new(nodes), stack: vec![Frame::Value(root)] })
    }

    /// Whether the bytes so far are a complete document.
    pub fn is_complete(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Number { state, .. }] => state.complete(),
            _ => false,
        }
    }

    /// Whether any byte can still extend the document.
    pub fn can_extend(&self) -> bool {
        match self.stack.as_slice() {
            [] => false,
            [Frame::Number { int, state }] => match *state {
                NumState::Minus | NumState::Dot => true,
                NumState::Zero => !int,
                NumState::Digits(n) => n < 9 || !int,
                NumState::Frac(n) => n < 6,
            },
            _ => true,
        }
    }

    /// Feeds one byte; false (and an unspecified state) when no valid document continues with it.
    pub fn advance(&mut self, byte: u8) -> bool {
        loop {
            let Some(top) = self.stack.pop() else { return false };
            match top {
                Frame::Value(node) => return self.start(node, byte),
                Frame::Choice { node, alive, pos } => {
                    let Node::Choice(options) = &self.nodes[node] else { return false };
                    let mut next = 0u64;
                    for (i, o) in options.iter().enumerate() {
                        if alive >> i & 1 == 1 && o.get(pos) == Some(&byte) {
                            next |= 1 << i;
                        }
                    }
                    if next == 0 {
                        return false;
                    }
                    let done = options
                        .iter()
                        .enumerate()
                        .any(|(i, o)| next >> i & 1 == 1 && o.len() == pos + 1);
                    if !done {
                        self.stack.push(Frame::Choice { node, alive: next, pos: pos + 1 });
                    }
                    return true;
                }
                Frame::StrBody { max, len, esc } => {
                    if esc {
                        if !matches!(byte, b'"' | b'\\' | b'n' | b't' | b'/') || len >= max {
                            return false;
                        }
                        self.stack.push(Frame::StrBody { max, len: len + 1, esc: false });
                    } else if byte == b'"' {
                        // The string is closed.
                    } else if byte == b'\\' {
                        if len >= max {
                            return false;
                        }
                        self.stack.push(Frame::StrBody { max, len, esc: true });
                    } else if (0x20..=0x7E).contains(&byte) && len < max {
                        self.stack.push(Frame::StrBody { max, len: len + 1, esc: false });
                    } else {
                        return false;
                    }
                    return true;
                }
                Frame::Number { int, state } => {
                    use NumState::*;
                    let next = match (state, byte) {
                        (Minus, b'1'..=b'9') => Some(Digits(1)),
                        (Digits(n), b'0'..=b'9') if n < 9 => Some(Digits(n + 1)),
                        (Zero | Digits(_), b'.') if !int => Some(Dot),
                        (Dot, b'0'..=b'9') => Some(Frac(1)),
                        (Frac(n), b'0'..=b'9') if n < 6 => Some(Frac(n + 1)),
                        _ => None,
                    };
                    match next {
                        Some(state) => {
                            self.stack.push(Frame::Number { int, state });
                            return true;
                        }
                        // The number ended: the byte belongs to the enclosing value.
                        None if state.complete() => continue,
                        None => return false,
                    }
                }
                Frame::Arr { node, count, stage } => {
                    let Node::Arr { item, max } = self.nodes[node] else { return false };
                    match (stage, byte) {
                        (_, b']') => return true,
                        (ArrStage::FirstOrClose, _) if max > 0 => {
                            self.stack.push(Frame::Arr {
                                node,
                                count: 1,
                                stage: ArrStage::CommaOrClose,
                            });
                            self.stack.push(Frame::Value(item));
                            continue;
                        }
                        (ArrStage::CommaOrClose, b',') if count < max => {
                            self.stack.push(Frame::Arr {
                                node,
                                count: count + 1,
                                stage: ArrStage::CommaOrClose,
                            });
                            self.stack.push(Frame::Value(item));
                            return true;
                        }
                        _ => return false,
                    }
                }
                Frame::ObjKey { node, idx, pos } => {
                    let Node::Obj(fields) = &self.nodes[node] else { return false };
                    let (key, child) = (&fields[idx].0, fields[idx].1);
                    if key[pos] != byte {
                        return false;
                    }
                    if pos + 1 == key.len() {
                        self.stack.push(Frame::ObjAfter { node, idx });
                        self.stack.push(Frame::Value(child));
                    } else {
                        self.stack.push(Frame::ObjKey { node, idx, pos: pos + 1 });
                    }
                    return true;
                }
                Frame::ObjAfter { node, idx } => {
                    let Node::Obj(fields) = &self.nodes[node] else { return false };
                    return match byte {
                        b',' if idx + 1 < fields.len() => {
                            self.stack.push(Frame::ObjKey { node, idx: idx + 1, pos: 0 });
                            true
                        }
                        b'}' => idx + 1 == fields.len(),
                        _ => false,
                    };
                }
            }
        }
    }

    fn start(&mut self, node: usize, byte: u8) -> bool {
        match &self.nodes[node] {
            Node::Choice(options) => {
                let mut alive = 0u64;
                for (i, o) in options.iter().enumerate() {
                    if o.first() == Some(&byte) {
                        alive |= 1 << i;
                    }
                }
                if alive == 0 {
                    return false;
                }
                let done =
                    options.iter().enumerate().any(|(i, o)| alive >> i & 1 == 1 && o.len() == 1);
                if !done {
                    self.stack.push(Frame::Choice { node, alive, pos: 1 });
                }
                true
            }
            Node::Str { max } => {
                if byte == b'"' {
                    self.stack.push(Frame::StrBody { max: *max, len: 0, esc: false });
                    true
                } else {
                    false
                }
            }
            Node::Int | Node::Num => {
                let int = matches!(self.nodes[node], Node::Int);
                let state = match byte {
                    b'-' => NumState::Minus,
                    b'0' => NumState::Zero,
                    b'1'..=b'9' => NumState::Digits(1),
                    _ => return false,
                };
                self.stack.push(Frame::Number { int, state });
                true
            }
            Node::Arr { .. } => {
                if byte == b'[' {
                    self.stack.push(Frame::Arr { node, count: 0, stage: ArrStage::FirstOrClose });
                    true
                } else {
                    false
                }
            }
            Node::Obj(_) => {
                if byte == b'{' {
                    self.stack.push(Frame::ObjKey { node, idx: 0, pos: 0 });
                    true
                } else {
                    false
                }
            }
        }
    }

    /// A copy advanced by `bytes`, or `None` when they cannot extend a valid document.
    pub fn accepts(&self, bytes: &[u8]) -> Option<Constraint> {
        let mut next = self.clone();
        bytes.iter().all(|&b| next.advance(b)).then_some(next)
    }

    /// Whether a byte can come next.
    pub fn allows_byte(&self, byte: u8) -> bool {
        self.accepts(&[byte]).is_some()
    }
}

// ----------------------------------------------------------------------------------- validation

/// Checks `text` against the schema with a real JSON parse (any key order, no extra keys).
pub fn validate(text: &str, schema: &Schema) -> std::result::Result<(), String> {
    let value: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
    check(&value, schema)
}

fn check(value: &Value, schema: &Schema) -> std::result::Result<(), String> {
    let bad = |what: &str| Err(format!("{what}, got {value}"));
    match (schema, value) {
        (Schema::Null, Value::Null) | (Schema::Bool, Value::Bool(_)) => Ok(()),
        (Schema::Integer, Value::Number(n)) if n.is_i64() => Ok(()),
        (Schema::Number, Value::Number(_)) => Ok(()),
        (Schema::Str { max_len }, Value::String(s)) if s.chars().count() <= *max_len => Ok(()),
        (Schema::Enum(options), Value::String(s)) if options.contains(s) => Ok(()),
        (Schema::Array { items, max_items }, Value::Array(a)) if a.len() <= *max_items => {
            a.iter().try_for_each(|v| check(v, items))
        }
        (Schema::Object(fields), Value::Object(map)) => {
            if map.len() != fields.len() {
                return bad("expected the schema's fields exactly");
            }
            for (name, s) in fields {
                let v = map.get(name).ok_or_else(|| format!("missing field {name}"))?;
                check(v, s).map_err(|e| format!("{name}: {e}"))?;
            }
            Ok(())
        }
        (Schema::Null, _) => bad("expected null"),
        (Schema::Bool, _) => bad("expected a boolean"),
        (Schema::Integer, _) => bad("expected an integer"),
        (Schema::Number, _) => bad("expected a number"),
        (Schema::Str { .. }, _) => bad("expected a string within its length"),
        (Schema::Enum(_), _) => bad("expected one of the enum's strings"),
        (Schema::Array { .. }, _) => bad("expected an array within its length"),
        (Schema::Object(_), _) => bad("expected an object"),
    }
}

// ------------------------------------------------------------------------------------- decoding

#[derive(Debug, Clone)]
pub struct JsonOptions {
    /// Tokens before decoding gives up.
    pub max_tokens: usize,
    pub sampling: Sampling,
    /// Allowed only when the document is complete.
    pub end_token: u16,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonSample {
    /// Generated tokens, the end token included when it was produced.
    pub tokens: Vec<u16>,
    pub text: String,
    /// The end token was produced with a complete document.
    pub complete: bool,
    /// No token could keep the document valid.
    pub dead_end: bool,
    /// Steps where the unconstrained argmax was not allowed.
    pub interventions: usize,
    pub steps: usize,
    /// `validate` accepted the text (false unless complete).
    pub valid: bool,
}

/// Decodes one call after `prompt` under the schema.
pub fn constrained_generate(
    model: &dyn NextToken,
    bytes: &TokenBytes,
    schema: &Schema,
    prompt: &[u16],
    opts: &JsonOptions,
) -> Result<JsonSample> {
    let mut constraint = Constraint::new(schema)?;
    let vocab = model.vocab();
    let mut rng = Rng::new(opts.seed);
    let mut prefix = prompt.to_vec();
    let mut out = Vec::new();
    let mut text = Vec::new();
    let (mut interventions, mut steps) = (0, 0);
    let (mut complete, mut dead_end) = (false, false);
    // Tokens grouped by first byte, so a step tries only plausible ones.
    let mut by_first: Vec<Vec<u16>> = vec![Vec::new(); 256];
    for id in 0..vocab.min(bytes.len()) {
        if let Some(&b) = bytes.token(id as u16).first() {
            by_first[b as usize].push(id as u16);
        }
    }
    while out.len() < opts.max_tokens {
        let logits = model.next_logits(&prefix)?;
        let mut allowed = vec![false; vocab];
        let mut next: Vec<(u16, Constraint)> = Vec::new();
        for b in 0..=255u8 {
            if !constraint.allows_byte(b) {
                continue;
            }
            for &id in &by_first[b as usize] {
                if let Some(c) = constraint.accepts(bytes.token(id)) {
                    allowed[id as usize] = true;
                    next.push((id, c));
                }
            }
        }
        let can_end = constraint.is_complete();
        if can_end && (opts.end_token as usize) < vocab {
            allowed[opts.end_token as usize] = true;
        }
        steps += 1;
        if !allowed.iter().any(|&a| a) {
            dead_end = true;
            break;
        }
        let argmax =
            logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
        if !allowed[argmax] {
            interventions += 1;
        }
        let id = pick_token(&logits, Some(allowed.as_slice()), opts.sampling, &mut rng);
        out.push(id);
        prefix.push(id);
        if can_end && id == opts.end_token {
            complete = true;
            break;
        }
        match next.into_iter().find(|(t, _)| *t == id) {
            Some((_, c)) => constraint = c,
            None => {
                dead_end = true;
                break;
            }
        }
        text.extend_from_slice(bytes.token(id));
    }
    let text = String::from_utf8_lossy(&text).into_owned();
    let valid = complete && validate(&text, schema).is_ok();
    Ok(JsonSample { tokens: out, text, complete, dead_end, interventions, steps, valid })
}

/// One tool-call task: a schema and the prompt tokens before the call.
#[derive(Debug, Clone)]
pub struct JsonTask {
    pub name: String,
    pub schema: Schema,
    pub prompt: Vec<u16>,
}

/// Tool schemas of the shape Imperium's agents emit (a name, then arguments).
pub fn default_schemas() -> Vec<(String, Schema)> {
    fn call(name: &str, args: Vec<(&str, Schema)>) -> Schema {
        Schema::Object(vec![
            ("name".into(), Schema::Enum(vec![name.into()])),
            (
                "arguments".into(),
                Schema::Object(args.into_iter().map(|(k, s)| (k.to_string(), s)).collect()),
            ),
        ])
    }
    vec![
        (
            "read_file".into(),
            call(
                "read_file",
                vec![
                    ("path", Schema::Str { max_len: 48 }),
                    ("offset", Schema::Integer),
                    ("limit", Schema::Integer),
                ],
            ),
        ),
        (
            "search".into(),
            call(
                "search",
                vec![
                    ("query", Schema::Str { max_len: 40 }),
                    ("regex", Schema::Bool),
                    ("max_results", Schema::Integer),
                ],
            ),
        ),
        (
            "run".into(),
            call(
                "run",
                vec![
                    ("command", Schema::Str { max_len: 64 }),
                    ("mode", Schema::Enum(vec!["foreground".into(), "background".into()])),
                    ("timeout", Schema::Number),
                ],
            ),
        ),
    ]
}

/// The default tasks, each prompted by `prompt` (the tool-call start token by default, id 4).
pub fn default_tasks(prompt: &[u16]) -> Vec<JsonTask> {
    default_schemas()
        .into_iter()
        .map(|(name, schema)| JsonTask { name, schema, prompt: prompt.to_vec() })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonReport {
    pub samples: usize,
    /// Completed and `validate` accepted.
    pub valid_rate: f64,
    /// Produced the end token with a complete document.
    pub complete_rate: f64,
    pub dead_end_rate: f64,
    /// Share of steps where the mask overruled the model's argmax.
    pub intervention_rate: f64,
    pub mean_tokens: f64,
}

/// Decodes `per_task` calls per task (seeds `seed + i`) and reports.
pub fn run_tasks(
    model: &dyn NextToken,
    bytes: &TokenBytes,
    tasks: &[JsonTask],
    per_task: usize,
    base: &JsonOptions,
) -> Result<JsonReport> {
    let mut samples = Vec::new();
    for (t, task) in tasks.iter().enumerate() {
        for i in 0..per_task {
            let opts =
                JsonOptions { seed: base.seed ^ ((t as u64) << 32) ^ i as u64, ..base.clone() };
            samples.push(constrained_generate(model, bytes, &task.schema, &task.prompt, &opts)?);
        }
    }
    let n = samples.len().max(1) as f64;
    let steps: usize = samples.iter().map(|s| s.steps).sum();
    Ok(JsonReport {
        samples: samples.len(),
        valid_rate: samples.iter().filter(|s| s.valid).count() as f64 / n,
        complete_rate: samples.iter().filter(|s| s.complete).count() as f64 / n,
        dead_end_rate: samples.iter().filter(|s| s.dead_end).count() as f64 / n,
        intervention_rate: samples.iter().map(|s| s.interventions).sum::<usize>() as f64
            / steps.max(1) as f64,
        mean_tokens: samples.iter().map(|s| s.tokens.len()).sum::<usize>() as f64 / n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> Schema {
        Schema::Object(vec![
            ("name".into(), Schema::Enum(vec!["read_file".into()])),
            ("n".into(), Schema::Integer),
            ("x".into(), Schema::Number),
            ("ok".into(), Schema::Bool),
            ("p".into(), Schema::Str { max_len: 5 }),
            ("l".into(), Schema::Array { items: Box::new(Schema::Integer), max_items: 2 }),
            ("z".into(), Schema::Null),
        ])
    }

    const GOOD: &str =
        r#"{"name":"read_file","n":-12,"x":3.25,"ok":false,"p":"a\"b","l":[1,20],"z":null}"#;

    fn run(c: &mut Constraint, s: &str) -> bool {
        s.bytes().all(|b| c.advance(b))
    }

    #[test]
    fn the_automaton_accepts_a_valid_document_byte_by_byte() {
        let mut c = Constraint::new(&schema()).unwrap();
        assert!(run(&mut c, GOOD));
        assert!(c.is_complete());
        assert!(!c.can_extend());
        validate(GOOD, &schema()).unwrap();
    }

    #[test]
    fn the_automaton_rejects_what_the_grammar_forbids() {
        for bad in [
            r#"{"name":"nope""#,                    // enum
            r#"{"name":"read_file","n":01"#,        // leading zero
            r#"{"name":"read_file","n":1.5"#,       // fraction in an integer
            r#"{"name":"read_file","n":1,"x":1.,"#, // dangling dot
            r#"{"name":"read_file","n":1,"x":1,"ok":tru3"#,
            r#"{"name":"read_file","n":1,"x":1,"ok":true,"p":"abcdef"#, // too long
            r#"{"name":"read_file","n":1,"x":1,"ok":true,"p":"a","l":[1,2,3"#, // too many
            r#"{"n":1"#,                                                // wrong order
        ] {
            let mut c = Constraint::new(&schema()).unwrap();
            assert!(!run(&mut c, bad), "{bad}");
        }
        // A prefix is not complete.
        let mut c = Constraint::new(&schema()).unwrap();
        assert!(run(&mut c, r#"{"name":"read_file","n":1"#));
        assert!(!c.is_complete());
        // Nothing follows a complete document.
        let mut done = Constraint::new(&schema()).unwrap();
        assert!(run(&mut done, GOOD));
        assert!(!done.advance(b' '));
    }

    #[test]
    fn the_validator_accepts_and_rejects_fixed_cases() {
        let s = schema();
        validate(GOOD, &s).unwrap();
        // Key order is free for the validator.
        validate(r#"{"n":1,"name":"read_file","x":2,"ok":true,"p":"","l":[],"z":null}"#, &s)
            .unwrap();
        for bad in [
            "",
            "{",
            r#"{"name":"read_file"}"#,
            r#"{"name":"other","n":1,"x":2,"ok":true,"p":"","l":[],"z":null}"#,
            r#"{"name":"read_file","n":1.5,"x":2,"ok":true,"p":"","l":[],"z":null}"#,
            r#"{"name":"read_file","n":1,"x":2,"ok":true,"p":"toolong","l":[],"z":null}"#,
            r#"{"name":"read_file","n":1,"x":2,"ok":true,"p":"","l":[1,2,3],"z":null}"#,
            r#"{"name":"read_file","n":1,"x":2,"ok":true,"p":"","l":[],"z":null,"extra":1}"#,
            r#"{"name":"read_file","n":1,"x":2,"ok":"yes","p":"","l":[],"z":null}"#,
        ] {
            assert!(validate(bad, &s).is_err(), "{bad}");
        }
    }

    #[test]
    fn what_the_automaton_completes_the_validator_accepts() {
        // Walk the automaton choosing the lowest allowed byte each step: a complete document
        // must validate. Strings stay short, so the walk ends.
        for (_, schema) in default_schemas() {
            let mut c = Constraint::new(&schema).unwrap();
            let mut text = Vec::new();
            for _ in 0..400 {
                if c.is_complete() && !c.can_extend() {
                    break;
                }
                // Prefer the closing characters so strings and arrays end.
                let order: Vec<u8> =
                    b"}]\",:{[tfn0123456789-.abcdefghijklmnopqrstuvwxyz/_ ".to_vec();
                let b = order.into_iter().find(|&b| c.allows_byte(b)).expect("an allowed byte");
                assert!(c.advance(b));
                text.push(b);
            }
            let text = String::from_utf8(text).unwrap();
            assert!(c.is_complete(), "{text}");
            validate(&text, &schema).unwrap_or_else(|e| panic!("{text}: {e}"));
        }
    }

    #[test]
    fn a_bare_number_ends_on_the_next_byte() {
        let mut c = Constraint::new(&Schema::Integer).unwrap();
        assert!(run(&mut c, "-40"));
        assert!(c.is_complete());
        assert!(c.can_extend());
        assert!(!c.advance(b'.'));
    }
}
