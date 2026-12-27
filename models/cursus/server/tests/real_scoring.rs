//! Forced scoring through the real CPU engines, including a partial prompt concept.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{TestServer, engine_with_slots, tiny_ncm_config, tiny_tok_config};
use cursus_server::sampling::SamplingParams;
use cursus_server::server::AppState;
use serde_json::{Value, json};

const REPLY: &str = "ABCD";

async fn score(client: &reqwest::Client, server: &TestServer, count: usize) -> Value {
    let response = client
        .post(server.url("/v1/chat/completions"))
        .json(&json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": "x"}],
            "forced_continuation": REPLY,
            "n_probs": count,
            "temperature": 0
        }))
        .send()
        .await
        .unwrap();
    let status = response.status();
    let body: Value = response.json().await.unwrap();
    assert_eq!(status, 200, "{body}");
    body
}

fn check_trace(body: &Value, count: usize) -> Vec<f64> {
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["content"], REPLY);
    assert_eq!(body["usage"]["completion_tokens"], REPLY.len());
    let scores = &choice["logprobs"];
    let rows = scores["content"].as_array().unwrap();
    let ids = common::vocab().encode(REPLY).unwrap();
    assert_eq!(rows.len(), ids.len());
    let mut selected = Vec::new();
    let mut best = Vec::new();
    for (row, id) in rows.iter().zip(ids) {
        assert_eq!(row["token_id"], id);
        let logprob = row["logprob"].as_f64().unwrap();
        assert!(logprob.is_finite() && logprob < 0.0);
        selected.push(logprob);

        let top = row["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), count);
        best.push(top[0]["logprob"].as_f64().unwrap());
        let mut mass = 0.0;
        let mut previous = 0.0;
        for entry in top {
            let score = entry["logprob"].as_f64().unwrap();
            assert!(score.is_finite() && score <= previous);
            previous = score;
            mass += score.exp();
        }
        // Greedy sampling and a truncated list must both leave mass for other tokens.
        assert!(mass > 0.0 && mass < 1.0 - 1e-6, "{row}");
    }
    let total = scores["sequence_logprob"].as_f64().unwrap();
    assert!((total - selected.iter().sum::<f64>()).abs() < 1e-5);
    selected.push(total);
    selected.extend(best);
    selected
}

#[tokio::test]
async fn forced_scores_survive_prefix_reuse_and_batched_decode() {
    let client = reqwest::Client::builder().timeout(Duration::from_secs(60)).build().unwrap();
    for config in [tiny_tok_config(), tiny_ncm_config()] {
        let mut baseline = None;
        for (slots, path) in [(1, "eager"), (2, "batched")] {
            let engine = Arc::new(engine_with_slots(config.clone(), 128, slots));
            let state = AppState::ready(engine, "tiny", SamplingParams::GREEDY);
            let server = TestServer::start(Arc::new(state)).await;
            for count in [3, 1] {
                let body = score(&client, &server, count).await;
                assert_eq!(body["timings"]["decode_path"], path);
                // The rendered byte prompt leaves one pending token at k=4.
                // The fourth forced token therefore starts another concept.
                assert_eq!(body["usage"]["prompt_tokens"], 21);
                let cached = body["timings"]["cache_n"].as_u64().unwrap();
                assert_eq!(cached > 0, count == 1);
                let scores = check_trace(&body, count);
                let expected = baseline.get_or_insert_with(|| scores.clone());
                for (actual, reference) in scores.iter().zip(expected.iter()) {
                    assert!((actual - reference).abs() < 1e-4, "{path}: {actual} vs {reference}");
                }
            }
        }
    }
}
