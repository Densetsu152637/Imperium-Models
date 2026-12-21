use super::*;
use crate::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer};

fn vocab() -> Arc<Vocab> {
    Arc::new(Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap())
}

fn accepts(mut guard: SchemaGuard, text: &str) -> bool {
    for token in guard.vocab.encode(text).unwrap() {
        if !guard.allows(token) {
            return false;
        }
        guard.advance(token);
    }
    guard.allows(guard.vocab.ids.im_end)
}

#[test]
fn any_of_keeps_both_branches_until_the_prefix_decides() {
    let schema = json!({"anyOf": [
        {"const": "skip"},
        {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "scores": {"type": "array", "items": {"type": "integer"}}
            },
            "required": ["answer"],
            "additionalProperties": false
        }
    ]});
    let guard = SchemaGuard::json(vocab(), &schema).unwrap();
    for text in [
        r#""skip""#,
        r#"{"answer":"yes"}"#,
        r#"{"scores":[-1,0,30], "answer":"no"}"#,
        r#"{"answer":"猫","scores":[]}"#,
    ] {
        assert!(accepts(guard.clone(), text), "{text}");
        assert!(guard.grammar.clone().feed(text.as_bytes()));
        let reply = Reply { content: text.into(), ..Reply::default() };
        guard.validate(&reply).unwrap();
    }
    for text in [
        "{}",
        r#""skips""#,
        r#"{"answer":true}"#,
        r#"{"answer":"ok","scores":[1.2]}"#,
        r#"{"answer":"ok","extra":1}"#,
        r#"{"answer":"ok""#,
        r#"{"scores":[0]}"#,
    ] {
        assert!(!accepts(guard.clone(), text), "{text}");
        let reply = Reply { content: text.into(), ..Reply::default() };
        assert!(guard.validate(&reply).is_err(), "{text}");
    }
    assert!(!guard.grammar.clone().feed(b"{}"));
    assert!(!guard.grammar.clone().feed(br#"{"answer":"ok","answer"#));
}

#[test]
fn string_mask_rejects_malformed_utf8_across_tokens() {
    let mut grammar = SchemaGuard::json(vocab(), &json!({"type": "string"})).unwrap().grammar;
    assert!(grammar.feed(&[b'"', 0xc3]));
    assert!(!grammar.clone().feed(b"\""));
    assert!(!grammar.clone().feed(&[0xff]));
    assert!(grammar.feed(&[0xa9, b'"']));
    assert!(grammar.complete());
}

#[test]
fn required_call_binds_the_name_and_arguments() {
    let tools: Vec<_> = ["red", "blue"]
        .into_iter()
        .map(|name| ToolDef {
            name: name.into(),
            description: String::new(),
            parameters: json!({
                "type": "object",
                "properties": {"color": {"const": name}},
                "required": ["color"]
            }),
        })
        .collect();
    let guard = SchemaGuard::required(vocab(), &tools).unwrap();
    for name in ["red", "blue"] {
        let args = json!({"color": name}).to_string();
        let body = format!(r#"{{"name":"{name}","arguments":{args}}}"#);
        let call = format!("<tool_call>{body}</tool_call>");
        assert!(accepts(guard.clone(), &call));
        assert!(!accepts(guard.clone(), &body));
        assert!(!accepts(guard.clone(), &call.replace("</tool_call>", "")));
        assert!(!accepts(guard.clone(), &call.replacen(name, "unknown", 1)));
        let reply = Reply { tool_calls: vec![(name.into(), args)], ..Reply::default() };
        guard.validate(&reply).unwrap();
    }
    let wrong = r#"<tool_call>{"name":"red","arguments":{"color":"blue"}}</tool_call>"#;
    assert!(!accepts(guard.clone(), wrong));
    let reply = Reply {
        tool_calls: vec![("red".into(), r#"{"color":"blue"}"#.into())],
        ..Reply::default()
    };
    assert!(guard.validate(&reply).is_err());
}

#[test]
fn overlapping_numeric_items_merge_between_array_elements() {
    let schema = json!({
        "type": "array",
        "items": {"anyOf": [{"type": "integer"}, {"type": "number"}]}
    });
    let guard = SchemaGuard::json(vocab(), &schema).unwrap();
    let text = "[0,0,0,0,0,0,0,0,0,0,0,0]";
    assert!(accepts(guard.clone(), text));
    let mut grammar = guard.grammar.clone();
    assert!(grammar.feed(text.as_bytes()));
    assert!(grammar.complete());
    guard.validate(&Reply { content: text.into(), ..Reply::default() }).unwrap();
}

#[test]
fn surrogate_escapes_must_form_a_pair() {
    let guard = SchemaGuard::json(vocab(), &json!({"type": "string"})).unwrap();
    let valid = r#""\uD83d\uDE00""#;
    assert!(accepts(guard.clone(), valid));
    guard.validate(&Reply { content: valid.into(), ..Reply::default() }).unwrap();
    for text in [r#""\ud800""#, r#""\uDC00""#, r#""\uD800\u0041""#, r#""\uD800\ud800""#] {
        assert!(!accepts(guard.clone(), text), "{text}");
        assert!(!guard.grammar.clone().feed(text.as_bytes()));
        let reply = Reply { content: text.into(), ..Reply::default() };
        assert!(guard.validate(&reply).is_err(), "{text}");
    }
}

#[test]
fn negative_zero_is_a_number_but_not_an_integer_in_serde_json() {
    let reply = Reply { content: "-0".into(), ..Reply::default() };
    for (kind, allowed) in [("integer", false), ("number", true)] {
        let guard = SchemaGuard::json(vocab(), &json!({"type": kind})).unwrap();
        assert_eq!(accepts(guard.clone(), "-0"), allowed);
        assert_eq!(guard.validate(&reply).is_ok(), allowed);
        assert!(accepts(guard.clone(), "-10"));
        assert!(accepts(guard, "0"));
    }
}

#[test]
fn integer_mask_matches_signed_and_unsigned_json_bounds() {
    let vocab = vocab();
    let integer = SchemaGuard::json(vocab.clone(), &json!({"type": "integer"})).unwrap();
    let either = json!({"anyOf": [{"type": "integer"}, {"type": "number"}]});
    let numeric = SchemaGuard::json(vocab, &either).unwrap();
    for (text, in_range) in [
        ("-9223372036854775809", false),
        ("-9223372036854775808", true),
        ("9223372036854775807", true),
        ("9223372036854775808", true),
        ("18446744073709551615", true),
        ("18446744073709551616", false),
        ("20000000000000000000", false),
    ] {
        let reply = Reply { content: text.into(), ..Reply::default() };
        assert_eq!(accepts(integer.clone(), text), in_range, "{text}");
        assert_eq!(integer.grammar.clone().feed(text.as_bytes()), in_range, "{text}");
        assert_eq!(integer.validate(&reply).is_ok(), in_range, "{text}");
        assert!(accepts(numeric.clone(), text), "{text}");
        numeric.validate(&reply).unwrap();
    }
}

#[test]
fn arguments_before_name_still_bind_to_the_right_tool() {
    let tools: Vec<_> = ["read", "write"]
        .into_iter()
        .map(|name| ToolDef {
            name: name.into(),
            description: String::new(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
                "required": if name == "read" { vec!["path"] } else { vec!["path", "text"] }
            }),
        })
        .collect();
    let guard = SchemaGuard::required(vocab(), &tools).unwrap();
    let read = r#"<tool_call>{"arguments":{"path":"f"},"name":"read"}</tool_call>"#;
    assert!(accepts(guard.clone(), read));
    assert!(!accepts(guard.clone(), &read.replace("read", "write")));
    let reply = Reply {
        tool_calls: vec![("write".into(), r#"{"path":"f"}"#.into())],
        ..Reply::default()
    };
    assert!(guard.validate(&reply).is_err());
}

#[test]
fn reject_unsupported_or_incoherent_schemas_at_construction() {
    let vocab = vocab();
    for schema in [
        json!({"type": "string", "pattern": "^x"}),
        json!({"type": "array"}),
        json!({"anyOf": []}),
        json!({"type": "object", "required": ["missing"]}),
        json!({"type": "object", "properties": {"a": {"$ref": "#"}}}),
    ] {
        assert!(SchemaGuard::json(vocab.clone(), &schema).is_err());
    }
    assert!(SchemaGuard::required(vocab, &[]).is_err());
}
