//! Compile the request once. The sampler and reply validator share the same rules.

use std::sync::Arc;

use serde_json::{Value, json};

use self::grammar::Grammar;
use super::Constraint;
use crate::chat::{Reply, ToolDef};
use crate::vocab::Vocab;

mod grammar;
#[cfg(test)]
mod tests;

#[derive(PartialEq)]
enum Rule {
    Literal(Value, Arc<[u8]>),
    Choice(Vec<Arc<Rule>>),
    Object(Arc<[Field]>),
    Array(Arc<Rule>),
    String,
    Integer,
    Number,
}

#[derive(PartialEq)]
struct Field {
    name: String,
    quoted: Arc<[u8]>,
    value: Arc<Rule>,
    required: bool,
}

fn literal(value: &Value) -> Arc<Rule> {
    Arc::new(Rule::Literal(value.clone(), value.to_string().into_bytes().into()))
}

fn compile(schema: &Value) -> Result<Arc<Rule>, String> {
    let object = schema.as_object().ok_or("expected a JSON schema object")?;
    let keys: Vec<_> = object
        .keys()
        .map(String::as_str)
        .filter(|key| !matches!(*key, "description" | "title"))
        .collect();
    if keys == ["const"] {
        return Ok(literal(&schema["const"]));
    }
    if keys == ["anyOf"] || keys == ["enum"] {
        let choices = schema[keys[0]].as_array().filter(|v| !v.is_empty());
        let choices = choices.ok_or("anyOf and enum require a nonempty array")?;
        let rules = if keys[0] == "enum" {
            choices.iter().map(literal).collect()
        } else {
            choices.iter().map(compile).collect::<Result<_, _>>()?
        };
        return Ok(Arc::new(Rule::Choice(rules)));
    }
    let kind = schema["type"].as_str().ok_or("unsupported or missing schema type")?;
    for key in keys {
        let supported = match kind {
            "object" => matches!(key, "properties" | "required" | "additionalProperties"),
            "array" => key == "items",
            _ => false,
        };
        if key != "type" && !supported {
            return Err(format!("unsupported JSON schema keyword {key}"));
        }
    }
    Ok(Arc::new(match kind {
        "object" => compile_object(schema)?,
        "array" => Rule::Array(compile(&schema["items"])?),
        "string" => Rule::String,
        "integer" => Rule::Integer,
        "number" => Rule::Number,
        "boolean" => Rule::Choice(vec![literal(&Value::Bool(true)), literal(&Value::Bool(false))]),
        "null" => return Ok(literal(&Value::Null)),
        _ => return Err(format!("unsupported JSON schema type {kind}")),
    }))
}

fn compile_object(schema: &Value) -> Result<Rule, String> {
    if schema.get("additionalProperties").is_some_and(|value| !value.is_boolean()) {
        return Err("only boolean additionalProperties is supported".into());
    }
    let empty = serde_json::Map::new();
    let properties = match schema.get("properties") {
        None => &empty,
        Some(value) => value.as_object().ok_or("properties must be an object")?,
    };
    if properties.len() > u64::BITS as usize {
        return Err("at most 64 properties per object are supported".into());
    }
    let mut required = std::collections::HashSet::new();
    if let Some(keys) = schema.get("required") {
        for key in keys.as_array().ok_or("required must be an array")? {
            let name = key.as_str().ok_or("required keys must be strings")?;
            if !properties.contains_key(name) || !required.insert(name) {
                return Err("required keys must be unique and declared in properties".into());
            }
        }
    }
    let mut fields = Vec::with_capacity(properties.len());
    for (name, value) in properties {
        fields.push(Field {
            name: name.clone(),
            quoted: json!(name).to_string().into_bytes().into(),
            value: compile(value)?,
            required: required.contains(name.as_str()),
        });
    }
    Ok(Rule::Object(fields.into()))
}

impl Rule {
    // Emit and accept only declared fields, even when the schema permits extra ones.
    fn matches(&self, value: &Value) -> bool {
        match self {
            Self::Literal(expected, _) => value == expected,
            Self::Choice(options) => options.iter().any(|option| option.matches(value)),
            Self::Object(fields) => value.as_object().is_some_and(|object| {
                object.keys().all(|key| fields.iter().any(|field| field.name == *key))
                    && fields.iter().all(|field| match object.get(&field.name) {
                        Some(item) => field.value.matches(item),
                        None => !field.required,
                    })
            }),
            Self::Array(item) => {
                value.as_array().is_some_and(|items| items.iter().all(|v| item.matches(v)))
            }
            Self::String => value.is_string(),
            Self::Integer => value.is_i64() || value.is_u64(),
            Self::Number => value.is_number(),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Json,
    OpenCall,
    Arguments,
    ClosedCall,
}

/// A request-local mask for a JSON response or exactly one required tool call.
/// Clone before sampling to validate the collected reply independently.
#[derive(Clone)]
pub struct SchemaGuard {
    vocab: Arc<Vocab>,
    rule: Arc<Rule>,
    grammar: Grammar,
    phase: Phase,
}

impl SchemaGuard {
    /// Reject unsupported schemas before sampling begins.
    pub fn json(vocab: Arc<Vocab>, schema: &Value) -> Result<Self, String> {
        let rule = compile(schema)?;
        Ok(Self { vocab, grammar: Grammar::new(rule.clone()), rule, phase: Phase::Json })
    }

    /// Bind each offered name to its own argument schema and require both fields.
    pub fn required(vocab: Arc<Vocab>, tools: &[ToolDef]) -> Result<Self, String> {
        let mut calls = Vec::new();
        for tool in tools {
            if tool.name.is_empty() || tool.parameters["type"] != "object" {
                return Err("required tools need a name and object parameters".into());
            }
            calls.push(json!({
                "type": "object",
                "properties": {"name": {"const": tool.name}, "arguments": tool.parameters},
                "required": ["name", "arguments"]
            }));
        }
        let mut guard = Self::json(vocab, &json!({"anyOf": calls}))?;
        guard.phase = Phase::OpenCall;
        Ok(guard)
    }

    /// Check the actual reply, even if the backend skipped the mask. The caller also checks
    /// the finish reason because a length cutoff can leave a parseable prefix.
    pub fn validate(&self, reply: &Reply) -> Result<(), String> {
        let value = match (self.phase, reply.tool_calls.as_slice()) {
            (Phase::Json, []) => serde_json::from_str(&reply.content)
                .map_err(|_| "incomplete or invalid JSON response")?,
            (Phase::Json, _) => return Err("unexpected tool call in JSON response".into()),
            (_, [(name, args)]) if reply.content.is_empty() => {
                let arguments: Value =
                    serde_json::from_str(args).map_err(|_| "invalid tool arguments")?;
                json!({"name": name, "arguments": arguments})
            }
            _ => return Err("unexpected response shape for constrained generation".into()),
        };
        if !reply.reasoning.is_empty() || !self.rule.matches(&value) {
            return Err("response does not match the requested schema".into());
        }
        Ok(())
    }
}

impl Constraint for SchemaGuard {
    fn allows(&self, token: u32) -> bool {
        let ids = self.vocab.ids;
        match self.phase {
            Phase::OpenCall => token == ids.tool_call,
            Phase::ClosedCall => ids.is_stop(token),
            Phase::Json if ids.is_stop(token) => self.grammar.complete(),
            Phase::Arguments if token == ids.tool_call_end => self.grammar.complete(),
            _ => self.grammar.clone().feed(self.vocab.bytes(token)),
        }
    }

    fn advance(&mut self, token: u32) {
        match self.phase {
            Phase::OpenCall => self.phase = Phase::Arguments,
            Phase::Arguments if token == self.vocab.ids.tool_call_end => {
                self.phase = Phase::ClosedCall;
            }
            Phase::Json | Phase::Arguments => {
                self.grammar.feed(self.vocab.bytes(token));
            }
            Phase::ClosedCall => {}
        }
    }
}
