//! The HTTP layer against a scripted model: request and response JSON shapes, streaming
//! chunks, errors, and the readiness behaviour Imperium relies on.

mod common;

use std::sync::Arc;

use common::{Scripted, TestServer, sse_payloads};
use cursus_server::sampling::SamplingParams;
use cursus_server::server::AppState;
use serde_json::{Value, json};

const TOOL_REPLY: &str = "<think>\nneed the time\n</think>\nChecking.\n\
    <tool_call>\n{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}\n</tool_call>\n<|im_end|>";

fn chat_body(extra: Value) -> Value {
    let mut body = json!({
        "model": "anything",
        "messages": [{"role": "user", "content": "What time is it?"}],
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

fn tools() -> Value {
    json!([{"type": "function", "function": {
        "name": "get_time", "description": "Current time.",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}},
    }}])
}

/// Requests have a deadline: a reply that never ends fails the test instead of hanging it.
async fn post(server: &TestServer, path: &str, body: &Value) -> reqwest::Response {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .unwrap()
        .post(server.url(path))
        .json(body)
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn health_is_503_while_loading_and_200_when_ready() {
    let loading = Arc::new(AppState::loading("m", "", 1, SamplingParams::GREEDY));
    let server = TestServer::start(loading.clone()).await;
    let response = reqwest::get(server.url("/health")).await.unwrap();
    assert_eq!(response.status(), 503);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["code"], 503);
    assert_eq!(reqwest::get(server.url("/v1/models")).await.unwrap().status(), 503);
    let chat = post(&server, "/v1/chat/completions", &chat_body(json!({}))).await;
    assert_eq!(chat.status(), 503);

    loading.set_backend(Arc::new(Scripted::new("Hi.<|im_end|>", 4096)));
    let response = reqwest::get(server.url("/health")).await.unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.json::<Value>().await.unwrap(), json!({"status": "ok"}));
}

#[tokio::test]
async fn a_failed_load_is_reported() {
    let state = Arc::new(AppState::loading("m", "", 1, SamplingParams::GREEDY));
    state.set_failure("no such file".into());
    let server = TestServer::start(state).await;
    let response = reqwest::get(server.url("/health")).await.unwrap();
    assert_eq!(response.status(), 503);
    let body: Value = response.json().await.unwrap();
    assert!(body["error"]["message"].as_str().unwrap().contains("no such file"));
}

#[tokio::test]
async fn models_and_props_describe_the_model() {
    let (server, _) = TestServer::scripted("Hi.<|im_end|>", 2048).await;
    let models: Value = reqwest::get(server.url("/v1/models")).await.unwrap().json().await.unwrap();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "scripted");
    assert_eq!(models["data"][0]["object"], "model");

    let props: Value = reqwest::get(server.url("/props")).await.unwrap().json().await.unwrap();
    // Imperium reads the per-request context from `default_generation_settings.n_ctx`.
    assert_eq!(props["default_generation_settings"]["n_ctx"], 2048);
    assert_eq!(props["total_slots"], 1);
    assert_eq!(props["ncm"]["cache_bytes"], 4096);
    let capabilities = &props["capabilities"];
    assert_eq!(capabilities["logprobs"], true);
    assert_eq!(capabilities["n_probs"], true);
    assert_eq!(capabilities["forced_continuation"], true);
    assert_eq!(capabilities["json_schema"], true);
    assert_eq!(capabilities["tool_choice_required"], true);
}

/// Two scripted steps with a 3:1 distribution over A and B. The sampler can be forced
/// to emit the less likely token, but its reported probability must still be 1/4.
struct Weighted(Scripted);

impl cursus_server::engine::Backend for Weighted {
    fn info(&self) -> &cursus_server::engine::ModelInfo {
        self.0.info()
    }

    fn vocab(&self) -> &Arc<cursus_server::vocab::Vocab> {
        self.0.vocab()
    }

    fn check_prompt(&self, tokens: usize) -> Result<(), cursus_server::engine::EngineError> {
        self.0.check_prompt(tokens)
    }

    fn generate(
        &self,
        mut request: cursus_server::engine::GenRequest,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<cursus_server::engine::GenStats, cursus_server::engine::EngineError> {
        let ids = self.vocab().encode("AB{}").unwrap();
        let mut row = vec![-100.0; self.info().vocab_size];
        row[ids[0] as usize] = 3.0_f32.ln();
        row[ids[1] as usize] = 0.0;
        // A distant fallback if a JSON constraint masks both letters.
        row[ids[2] as usize] = -50.0;
        row[ids[3] as usize] = -50.0;
        let mut sampler = cursus_server::sampling::Sampler::new(request.sampling);
        let mut constraint = request.constraint.take();
        self.0.generate(request, &mut |_| {
            let token = sampler.pick(&row, constraint.as_deref()).unwrap();
            if let Some(mask) = &mut constraint {
                mask.observe(token, &row);
                mask.advance(token);
            }
            on_token(token)
        })
    }
}

fn assert_logprob(value: &Value, probability: f64) {
    assert!((value.as_f64().unwrap() - probability.ln()).abs() < 1e-6, "{value}");
}

async fn weighted_server() -> TestServer {
    let backend = Arc::new(Weighted(Scripted::new("AA", 4096)));
    let state = Arc::new(AppState::ready(backend, "m", SamplingParams::GREEDY));
    TestServer::start(state).await
}

#[tokio::test]
async fn generated_and_forced_tokens_report_original_probabilities() {
    let server = weighted_server().await;
    let ids = common::vocab().encode("AB").unwrap();
    for (options, text, probability) in [
        (json!({"n_probs": 2, "max_tokens": 2}), "AA", 0.75),
        (json!({"forced_continuation": "BA", "top_logprobs": 2, "logprobs": true}), "BA", 0.25),
    ] {
        let response = post(&server, "/v1/chat/completions", &chat_body(options)).await;
        assert_eq!(response.status(), 200);
        let body: Value = response.json().await.unwrap();
        let choice = &body["choices"][0];
        assert_eq!(choice["message"]["content"], text);
        let scores = &choice["logprobs"];
        let rows = scores["content"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_logprob(&scores["sequence_logprob"], probability * 0.75);
        assert_logprob(&rows[0]["logprob"], probability);
        assert_logprob(&rows[1]["logprob"], 0.75);
        for (row, id) in rows.iter().zip(common::vocab().encode(text).unwrap()) {
            assert_eq!(row["token_id"], id);
            let top = row["top_logprobs"].as_array().unwrap();
            assert_eq!(top.len(), 2);
            assert_eq!(top[0]["token_id"], ids[0]);
            assert_eq!(top[1]["token_id"], ids[1]);
            assert_logprob(&top[0]["logprob"], 0.75);
            assert_logprob(&top[1]["logprob"], 0.25);
        }
    }
}

fn strict_json(schema: Value) -> Value {
    json!({"response_format": {
        "type": "json_schema", "json_schema": {"name": "answer", "schema": schema}
    }})
}

#[tokio::test]
async fn json_schema_masks_higher_scoring_invalid_tokens_during_generation() {
    let server = weighted_server().await;
    let body = chat_body(strict_json(json!({"const": {}})));
    let response = post(&server, "/v1/chat/completions", &body).await;
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "{}");
}

#[tokio::test]
async fn invalid_generation_options_fail_before_inference() {
    let (server, backend) = TestServer::scripted("unused", 4096).await;
    let mut custom = tools();
    custom[0]["type"] = json!("custom");
    for options in [
        json!({"logprobs": true, "max_completion_tokens": 0}),
        json!({"logprobs": true, "max_tokens": 0}),
        json!({"logprobs": true, "n_predict": 0}),
        json!({"n_probs": 2, "max_completion_tokens": 4, "n_predict": 0}),
        json!({"n_probs": 21}),
        json!({"n_probs": 0}),
        json!({"forced_continuation": ""}),
        json!({"forced_continuation": "A", "logprobs": false}),
        json!({"top_logprobs": -1, "logprobs": true}),
        json!({"n_probs": 2, "stream": true}),
        json!({"tool_choice": "required"}),
        json!({"tool_choice": "required", "tools": custom}),
        strict_json(json!({"type": "string", "pattern": "^x$"})),
    ] {
        let body = chat_body(options);
        let response = post(&server, "/v1/chat/completions", &body).await;
        assert_eq!(response.status(), 400, "{body}");
        assert_eq!(response.json::<Value>().await.unwrap()["error"]["code"], 400);
    }
    assert!(backend.prompts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn missing_scores_and_incomplete_forced_continuations_return_no_choices() {
    // Scripted emits text without scores. Weighted scores only two of three forced tokens.
    let (scripted, _) = TestServer::scripted("AB", 4096).await;
    let weighted = weighted_server().await;
    for (server, options) in
        [(&scripted, json!({"logprobs": true})), (&weighted, json!({"forced_continuation": "ABA"}))]
    {
        let response = post(server, "/v1/chat/completions", &chat_body(options)).await;
        assert_eq!(response.status(), 422);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["code"], 422);
        assert_eq!(body["error"]["type"], "invalid_output_error");
        assert!(body.get("choices").is_none());
    }
}

// Scripted intentionally ignores token masks. The HTTP layer must still validate the reply.
async fn strict_reply(reply: &str, options: &Value, status: u16) -> Value {
    let (server, _) = TestServer::scripted(reply, 4096).await;
    let response = post(&server, "/v1/chat/completions", &chat_body(options.clone())).await;
    assert_eq!(response.status(), status, "{reply}");
    let body: Value = response.json().await.unwrap();
    if status == 422 {
        assert_eq!(body["error"]["code"], 422);
        assert!(body.get("choices").is_none());
    }
    body
}

#[tokio::test]
async fn required_tools_reject_text_invalid_arguments_and_truncated_calls() {
    let mut options = json!({"tools": tools(), "tool_choice": "required"});
    options["tools"][0]["function"]["parameters"]["required"] = json!(["tz"]);
    let valid = r#"<tool_call>{"name":"get_time","arguments":{"tz":"UTC"}}</tool_call>"#;
    let body = strict_reply(valid, &options, 200).await;
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let function = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(function["name"], "get_time");
    assert_eq!(function["arguments"], r#"{"tz":"UTC"}"#);
    strict_reply("Just text.", &options, 422).await;
    strict_reply(&valid.replace("get_time", "unknown"), &options, 422).await;
    strict_reply(&valid.replace(r#""tz":"UTC""#, ""), &options, 422).await;
    options["max_tokens"] = json!(4);
    strict_reply(valid, &options, 422).await;
}

#[tokio::test]
async fn json_schema_enforces_required_arrays_and_any_of_constants() {
    let mut options = strict_json(json!({
        "type": "object",
        "properties": {"items": {
            "type": "array", "items": {"anyOf": [{"const": "yes"}, {"const": "no"}]}
        }},
        "required": ["items"],
        "additionalProperties": false
    }));
    let valid = r#"{"items":["no","yes"]}"#;
    let body = strict_reply(valid, &options, 200).await;
    assert_eq!(body["choices"][0]["message"]["content"], valid);
    for invalid in ["{}", r#"{"items":"no"}"#, r#"{"items":["maybe"]}"#] {
        strict_reply(invalid, &options, 422).await;
    }
    options["max_tokens"] = json!(3);
    strict_reply(valid, &options, 422).await;
    // Each byte is one token. A length cutoff can leave a complete JSON value.
    options["max_tokens"] = json!(valid.len());
    strict_reply(valid, &options, 422).await;
}

#[tokio::test]
async fn tokenize_detokenize_and_apply_template() {
    let (server, _) = TestServer::scripted("Hi.<|im_end|>", 2048).await;
    // Special tokens in the text count as one token with `parse_special`.
    let tokens: Value = post(
        &server,
        "/tokenize",
        &json!({"content": "<|im_start|>user\nhi<|im_end|>", "add_special": false, "parse_special": true}),
    )
    .await
    .json()
    .await
    .unwrap();
    let tokens = tokens["tokens"].as_array().unwrap();
    assert_eq!(tokens.len(), 1 + 5 + 2 + 1, "im_start, `user\\n`, `hi`, im_end");
    let plain: Value =
        post(&server, "/tokenize", &json!({"content": "<|im_end|>", "parse_special": false}))
            .await
            .json()
            .await
            .unwrap();
    assert!(plain["tokens"].as_array().unwrap().len() > 1, "written out as text");

    let text: Value =
        post(&server, "/detokenize", &json!({"tokens": tokens})).await.json().await.unwrap();
    assert_eq!(text["content"], "<|im_start|>user\nhi<|im_end|>");

    let rendered: Value = post(
        &server,
        "/apply-template",
        &json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools()}),
    )
    .await
    .json()
    .await
    .unwrap();
    let prompt = rendered["prompt"].as_str().unwrap();
    assert!(prompt.starts_with("<|im_start|>system\n<tools>\n{\"name\":\"get_time\""));
    assert!(prompt.ends_with("<|im_start|>user\nhi\n<|im_end|>\n<|im_start|>assistant\n"));
}

/// Also the regression test for non-streaming replies ending at `Done`: the request's cancel
/// watcher holds a sender of the reply channel open for as long as the reply is read, so a
/// reader that waited for the channel to close would never answer (and time out here).
#[tokio::test]
async fn a_chat_completion_has_the_openai_shape() {
    let (server, backend) = TestServer::scripted("Hello there.\n<|im_end|>", 4096).await;
    let response = post(&server, "/v1/chat/completions", &chat_body(json!({}))).await;
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(body["model"], "scripted");
    let choice = &body["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], "Hello there.");
    assert!(choice["message"].get("tool_calls").is_none());
    assert!(choice["message"].get("reasoning_content").is_none());
    let usage = &body["usage"];
    assert_eq!(usage["completion_tokens"], 14);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + 14
    );
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
    // Prompt processing and decoding are timed separately, in llama-server's field names.
    let timings = &body["timings"];
    assert_eq!(timings["prompt_n"], usage["prompt_tokens"]);
    assert!(timings["prompt_ms"].as_f64().unwrap() > 0.0);
    assert!(timings["predicted_per_second"].as_f64().unwrap() > 0.0);
    assert_eq!(timings["predicted_n"], 14);
    assert_eq!(timings["cache_bytes"], 4096);

    // The model saw the rendered chat prompt.
    let vocab = common::vocab();
    let prompt = backend.prompts.lock().unwrap()[0].clone();
    assert_eq!(
        vocab.decode(&prompt),
        "<|im_start|>user\nWhat time is it?\n<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[tokio::test]
async fn reasoning_and_tool_calls_come_back_in_their_own_fields() {
    let (server, backend) = TestServer::scripted(TOOL_REPLY, 4096).await;
    let body: Value = post(&server, "/v1/chat/completions", &chat_body(json!({"tools": tools()})))
        .await
        .json()
        .await
        .unwrap();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["reasoning_content"], "need the time");
    assert_eq!(message["content"], "Checking.");
    let call = &message["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_time");
    assert_eq!(call["function"]["arguments"], "{\"tz\":\"UTC\"}");
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    // The tools were rendered into the system turn.
    let prompt = common::vocab().decode(&backend.prompts.lock().unwrap()[0]);
    assert!(prompt.contains("<tools>\n{\"name\":\"get_time\",\"description\":\"Current time.\""));
}

#[tokio::test]
async fn tool_choice_none_hides_the_tools() {
    let (server, backend) = TestServer::scripted("Just text.<|im_end|>", 4096).await;
    post(
        &server,
        "/v1/chat/completions",
        &chat_body(json!({"tools": tools(), "tool_choice": "none"})),
    )
    .await;
    let prompt = common::vocab().decode(&backend.prompts.lock().unwrap()[0]);
    assert!(!prompt.contains("<tools>"));
}

#[tokio::test]
async fn tool_results_and_earlier_calls_round_trip_into_the_prompt() {
    let (server, backend) = TestServer::scripted("It is noon.<|im_end|>", 4096).await;
    let body = json!({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Time?"},
            {"role": "assistant", "content": null, "reasoning_content": "check", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "12:00"},
        ],
    });
    let response = post(&server, "/v1/chat/completions", &body).await;
    assert_eq!(response.status(), 200);
    let prompt = common::vocab().decode(&backend.prompts.lock().unwrap()[0]);
    assert_eq!(
        prompt,
        "<|im_start|>system\nBe brief.\n<|im_end|>\n\
         <|im_start|>user\nTime?\n<|im_end|>\n\
         <|im_start|>assistant\n<think>\ncheck\n</think>\n\
         <tool_call>\n{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}\n</tool_call>\n<|im_end|>\n\
         <|im_start|>tool\n<tool_response>\n12:00\n</tool_response>\n<|im_end|>\n\
         <|im_start|>assistant\n"
    );
}

#[tokio::test]
async fn max_tokens_ends_with_length() {
    let (server, _) = TestServer::scripted("A long answer that goes on.\n<|im_end|>", 4096).await;
    let body: Value = post(&server, "/v1/chat/completions", &chat_body(json!({"max_tokens": 5})))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["choices"][0]["message"]["content"], "A lon");
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

#[tokio::test]
async fn streaming_sends_deltas_then_finish_then_usage_then_done() {
    let (server, _) = TestServer::scripted(TOOL_REPLY, 4096).await;
    let response = post(
        &server,
        "/v1/chat/completions",
        &chat_body(
            json!({"tools": tools(), "stream": true, "stream_options": {"include_usage": true}}),
        ),
    )
    .await;
    assert_eq!(response.status(), 200);
    assert!(response.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let text = response.text().await.unwrap();
    let payloads = sse_payloads(&text);
    assert_eq!(payloads.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> =
        payloads[..payloads.len() - 1].iter().map(|p| serde_json::from_str(p).unwrap()).collect();

    // First chunk opens the assistant message.
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk"));
    let ids: std::collections::HashSet<&str> =
        chunks.iter().map(|c| c["id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), 1, "one id per stream");

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut finish = None;
    for chunk in &chunks {
        let Some(choice) = chunk["choices"].get(0) else { continue };
        let delta = &choice["delta"];
        content.push_str(delta["content"].as_str().unwrap_or_default());
        reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        if let Some(calls_in) = delta["tool_calls"].as_array() {
            calls.extend(calls_in.iter().cloned());
        }
        if !choice["finish_reason"].is_null() {
            finish = Some(choice["finish_reason"].clone());
            assert!(chunk["timings"]["predicted_per_second"].as_f64().unwrap() > 0.0);
        }
    }
    assert_eq!(content, "Checking.");
    assert_eq!(reasoning, "need the time");
    assert_eq!(finish, Some(json!("tool_calls")));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["index"], 0);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_time");
    assert_eq!(calls[0]["function"]["arguments"], "{\"tz\":\"UTC\"}");
    assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));

    // The usage chunk has no choices (include_usage) and comes last.
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert!(last["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
}

#[tokio::test]
async fn streaming_without_usage_ends_after_the_finish_chunk() {
    let (server, _) = TestServer::scripted("Hi.\n<|im_end|>", 4096).await;
    let text = post(&server, "/v1/chat/completions", &chat_body(json!({"stream": true})))
        .await
        .text()
        .await
        .unwrap();
    let payloads = sse_payloads(&text);
    let chunks: Vec<Value> =
        payloads[..payloads.len() - 1].iter().map(|p| serde_json::from_str(p).unwrap()).collect();
    assert!(chunks.iter().all(|c| !c["choices"].as_array().unwrap().is_empty()));
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");
    assert_eq!(payloads.last().unwrap(), "[DONE]");
}

#[tokio::test]
async fn bad_requests_get_openai_style_errors() {
    let (server, _) = TestServer::scripted("Hi.<|im_end|>", 4096).await;
    for body in [
        json!({"model": "m"}),
        json!({"messages": []}),
        json!({"messages": [{"role": "wizard", "content": "x"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
        json!({"messages": [{"role": "user", "content": "x"}], "n": 2}),
        json!({"messages": [{"role": "user", "content": "x"}], "max_tokens": "ten"}),
    ] {
        let response = post(&server, "/v1/chat/completions", &body).await;
        assert_eq!(response.status(), 400, "{body}");
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(error["error"]["code"], 400);
        assert!(!error["error"]["message"].as_str().unwrap().is_empty());
    }
    let response = reqwest::Client::new()
        .post(server.url("/v1/chat/completions"))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(response.json::<Value>().await.unwrap()["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn a_prompt_longer_than_the_context_is_refused_like_llama_server() {
    let (server, _) = TestServer::scripted("Hi.<|im_end|>", 16).await;
    let response = post(&server, "/v1/chat/completions", &chat_body(json!({}))).await;
    assert_eq!(response.status(), 400);
    let error: Value = response.json().await.unwrap();
    assert_eq!(error["error"]["type"], "exceed_context_size_error");
    assert_eq!(error["error"]["n_ctx"], 16);
    assert!(error["error"]["n_prompt_tokens"].as_u64().unwrap() > 16);
}

#[tokio::test]
async fn request_sampling_fields_reach_the_model() {
    use cursus_server::api::parse_chat_request;
    let defaults = SamplingParams::default();
    let body = chat_body(
        json!({"temperature": 0.0, "top_p": 0.5, "top_k": 7, "seed": 9, "max_completion_tokens": 33}),
    );
    let request = parse_chat_request(&body, &defaults).unwrap();
    assert_eq!(
        request.sampling,
        SamplingParams { temperature: 0.0, top_k: 7, top_p: 0.5, seed: Some(9) }
    );
    assert_eq!(request.max_tokens, Some(33));
    let plain = parse_chat_request(&chat_body(json!({})), &defaults).unwrap();
    assert_eq!(plain.sampling, defaults);
    assert_eq!(plain.max_tokens, None);
    assert_eq!(
        parse_chat_request(&chat_body(json!({"max_tokens": -1})), &defaults).unwrap().max_tokens,
        None
    );
}

#[tokio::test]
async fn concurrent_requests_all_complete() {
    let (server, _) = TestServer::scripted("Same answer.\n<|im_end|>", 4096).await;
    let client = reqwest::Client::new();
    let url = server.url("/v1/chat/completions");
    let mut joins = Vec::new();
    for _ in 0..6 {
        let (client, url) = (client.clone(), url.clone());
        joins.push(tokio::spawn(async move {
            let body: Value = client
                .post(url)
                .json(&chat_body(json!({})))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            body["choices"][0]["message"]["content"].as_str().unwrap().to_owned()
        }));
    }
    for join in joins {
        assert_eq!(join.await.unwrap(), "Same answer.");
    }
}

/// A backend whose generation panics.
struct Panicking(Scripted);

impl cursus_server::engine::Backend for Panicking {
    fn info(&self) -> &cursus_server::engine::ModelInfo {
        self.0.info()
    }

    fn vocab(&self) -> &Arc<cursus_server::vocab::Vocab> {
        self.0.vocab()
    }

    fn generate(
        &self,
        _request: cursus_server::engine::GenRequest,
        _on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<cursus_server::engine::GenStats, cursus_server::engine::EngineError> {
        panic!("a scripted failure")
    }

    fn check_prompt(&self, tokens: usize) -> Result<(), cursus_server::engine::EngineError> {
        self.0.check_prompt(tokens)
    }
}

#[tokio::test]
async fn a_panic_in_generation_fails_the_request_and_health() {
    let backend = Arc::new(Panicking(Scripted::new("Hi.<|im_end|>", 4096)));
    let state = Arc::new(AppState::ready(backend, "m", SamplingParams::GREEDY));
    let server = TestServer::start(state).await;
    assert_eq!(reqwest::get(server.url("/health")).await.unwrap().status(), 200);
    let response = post(&server, "/v1/chat/completions", &chat_body(json!({}))).await;
    assert!(!response.status().is_success(), "the panicking request fails");
    let text = response.text().await.unwrap();
    assert!(text.contains("a scripted failure"), "{text}");
    // The server is broken from now on: a supervisor restarts it.
    let health = reqwest::get(server.url("/health")).await.unwrap();
    assert_eq!(health.status(), 503);
    let again = post(&server, "/v1/chat/completions", &chat_body(json!({}))).await;
    assert_eq!(again.status(), 503);
}

/// A panic inside the real engine's worker thread (the debug-build test hook): the request
/// fails with the panic's message, a request queued behind it fails too instead of waiting
/// forever, and the server answers 503 from then on. Debug builds only, as the hook.
#[cfg(debug_assertions)]
#[tokio::test]
async fn a_panic_in_the_engine_worker_breaks_the_server() {
    let engine = Arc::new(common::engine(common::tiny_tok_config(), 256));
    let backend: Arc<dyn cursus_server::engine::Backend> = engine.clone();
    let state = Arc::new(AppState::ready(backend, "m", SamplingParams::GREEDY));
    let server = TestServer::start(state).await;
    engine.panic_next_request_after(std::time::Duration::from_millis(300));
    let body = chat_body(json!({"max_tokens": 4}));
    let first = post(&server, "/v1/chat/completions", &body);
    let queued = async {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        post(&server, "/v1/chat/completions", &body).await
    };
    let both = async { tokio::join!(first, queued) };
    let (first, queued) = tokio::time::timeout(std::time::Duration::from_secs(30), both)
        .await
        .expect("no request hangs");
    assert!(!first.status().is_success());
    assert!(first.text().await.unwrap().contains("the test hook's panic"));
    assert!(!queued.status().is_success(), "the queued request fails");
    assert!(queued.text().await.unwrap().contains("the test hook's panic"));
    assert_eq!(reqwest::get(server.url("/health")).await.unwrap().status(), 503);
}

#[tokio::test]
async fn a_single_model_server_serves_any_model_name_and_counts_the_mismatch() {
    let (server, _) = TestServer::scripted("Hi.<|im_end|>", 2048).await;
    for (name, mismatches) in [("scripted", 0), ("gpt-4o", 1), ("other", 2)] {
        let body = chat_body(json!({"model": name}));
        let reply: Value = post(&server, "/v1/chat/completions", &body).await.json().await.unwrap();
        assert_eq!(reply["model"], "scripted", "the served model answers under its own name");
        assert_eq!(server.state.model_mismatches(), mismatches, "{name}");
    }
}

/// A prefill that never yields a token: it ends when the request is cancelled.
struct Prefilling {
    model: Scripted,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl cursus_server::engine::Backend for Prefilling {
    fn info(&self) -> &cursus_server::engine::ModelInfo {
        self.model.info()
    }

    fn vocab(&self) -> &Arc<cursus_server::vocab::Vocab> {
        self.model.vocab()
    }

    fn check_prompt(&self, tokens: usize) -> Result<(), cursus_server::engine::EngineError> {
        self.model.check_prompt(tokens)
    }

    fn generate(
        &self,
        request: cursus_server::engine::GenRequest,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<cursus_server::engine::GenStats, cursus_server::engine::EngineError> {
        use std::sync::atomic::Ordering;
        // Bounded, so that a server that never cancels fails the test instead of hanging it.
        for _ in 0..3000 {
            if request.cancel.load(Ordering::Relaxed) {
                self.cancelled.store(true, Ordering::Relaxed);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        self.model.generate(request, on_token)
    }
}

#[tokio::test]
async fn a_streaming_client_that_leaves_during_the_prefill_cancels_the_request() {
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let backend =
        Prefilling { model: Scripted::new("Hi.<|im_end|>", 4096), cancelled: cancelled.clone() };
    let state = Arc::new(AppState::ready(Arc::new(backend), "m", SamplingParams::GREEDY));
    let server = TestServer::start(state).await;
    let mut response =
        post(&server, "/v1/chat/completions", &chat_body(json!({"stream": true}))).await;
    // The role chunk: the reply is under way and waits for its first token.
    assert!(response.chunk().await.unwrap().is_some());
    drop(response);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !cancelled.load(std::sync::atomic::Ordering::Relaxed) {
        assert!(std::time::Instant::now() < deadline, "the abandoned request was not cancelled");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}
