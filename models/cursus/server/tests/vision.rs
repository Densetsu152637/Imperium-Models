//! Image requests through the HTTP router, using synthetic pixels and a scripted text backend.

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use axum::{Json, Router, routing::post as route_post};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use common::{Scripted, TestServer};
use image::{ExtendedColorType, ImageEncoder, Rgb, RgbImage, codecs::png::PngEncoder};
use cursus_server::engine::Backend;
use cursus_server::sampling::SamplingParams;
use cursus_server::server::AppState;
use cursus_server::vision::VisionConfig;
use reqwest::{Body, Client, Response, StatusCode};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinSet;

const LABELS: &str = "/v1/images/labels";
const CHAT: &str = "/v1/chat/completions";
const TEMPLATE: &str = "/apply-template";
const WIDTH: u32 = 48;
const HEIGHT: u32 = 32;
const SCRIPTED_REPLY: &str = "I received the observations.";
const VISION_BODY_LIMIT_MIB: usize = 24;

// The runtime shares its observation capacity across servers in the test process.
static OBSERVATIONS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn scene() -> RgbImage {
    RgbImage::from_pixel(WIDTH, HEIGHT, Rgb([255, 255, 255]))
}

fn scene_with_shapes() -> RgbImage {
    let mut scene = scene();
    for (x, y, pixel) in scene.enumerate_pixels_mut() {
        if (5..19).contains(&x) && (7..15).contains(&y) {
            *pixel = Rgb([255, 0, 0]);
        }
        if (30..39).contains(&x) && (19..28).contains(&y) {
            *pixel = Rgb([0, 0, 255]);
        }
    }
    scene
}

fn png_data_url(pixels: &RgbImage) -> (String, String) {
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(pixels.as_raw(), pixels.width(), pixels.height(), ExtendedColorType::Rgb8)
        .unwrap();
    let image_id = format!("sha256:{:x}", Sha256::digest(&png));
    (format!("data:image/png;base64,{}", STANDARD.encode(png)), image_id)
}

fn components() -> VisionConfig {
    VisionConfig::new(true, None, None).unwrap()
}

fn client() -> Client {
    Client::builder().no_proxy().timeout(Duration::from_secs(15)).build().unwrap()
}

async fn scripted_reply(config: VisionConfig) -> (TestServer, Arc<Scripted>) {
    let backend = Arc::new(Scripted::new(&format!("{SCRIPTED_REPLY}<|im_end|>"), 4096));
    let state =
        AppState::ready(backend.clone(), "scripted", SamplingParams::GREEDY).with_vision(config);
    (TestServer::start(Arc::new(state)).await, backend)
}

async fn post(client: &Client, server: &TestServer, path: &str, body: &Value) -> Response {
    client.post(server.url(path)).json(body).send().await.unwrap()
}

async fn assert_invalid(response: Response) -> String {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["code"], 400);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    body["error"]["message"].as_str().unwrap().to_owned()
}

fn user_message(content: Value) -> Value {
    json!({"messages": [{"role": "user", "content": content}]})
}

fn image_part(url: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

#[tokio::test]
async fn labels_return_pixel_boxes_without_a_loaded_model() {
    let _observation_slot = OBSERVATIONS.lock().await;
    let state =
        AppState::loading("scripted", "", 1, SamplingParams::GREEDY).with_vision(components());
    let server = TestServer::start(Arc::new(state)).await;
    let client = client();

    let (url, image_id) = png_data_url(&scene_with_shapes());
    let response = post(&client, &server, LABELS, &json!({"image_url": url})).await;
    assert_eq!(response.status(), StatusCode::OK);
    let observation: Value = response.json().await.unwrap();
    assert_eq!(observation["image_id"], image_id);
    assert_eq!(observation["source"], "components-v1");
    assert_eq!(observation["width"], WIDTH);
    assert_eq!(observation["height"], HEIGHT);
    let features = observation["features"].as_array().unwrap();
    assert_eq!(features.len(), 2, "{observation}");
    assert!(features.contains(&json!({
        "label": "red rectangle",
        "region": {"x": 5, "y": 7, "width": 14, "height": 8}
    })));
    assert!(features.contains(&json!({
        "label": "blue square",
        "region": {"x": 30, "y": 19, "width": 9, "height": 9}
    })));

    let (url, blank_id) = png_data_url(&scene());
    let response = post(&client, &server, LABELS, &json!({"image_url": url})).await;
    assert_eq!(response.status(), StatusCode::OK);
    let blank: Value = response.json().await.unwrap();
    assert_ne!(blank_id, image_id);
    assert_eq!(blank["image_id"], blank_id);
    assert_eq!(blank["features"], json!([]));
}

#[tokio::test]
async fn props_advertise_images_only_for_an_enabled_server() {
    let client = client();
    for (config, enabled) in [(VisionConfig::default(), false), (components(), true)] {
        let (server, _) = scripted_reply(config).await;
        let response = client.get(server.url("/props")).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["capabilities"]["images"], enabled);
        assert_eq!(body["capabilities"]["logprobs"], true);
    }
}

#[tokio::test]
async fn disabled_image_requests_fail_before_generation() {
    let (server, backend) = TestServer::scripted("Ready.<|im_end|>", 4096).await;
    let client = client();
    let (url, _) = png_data_url(&scene());
    let response = post(&client, &server, LABELS, &json!({"image_url": url})).await;
    assert!(assert_invalid(response).await.contains("disabled"));
    let body = user_message(json!([image_part(&url)]));
    for path in [CHAT, "/chat/completions", TEMPLATE] {
        let message = assert_invalid(post(&client, &server, path, &body).await).await;
        assert!(message.contains("disabled"));
    }
    assert!(backend.prompts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn image_observations_reach_chat_and_templates_in_content_order() {
    let _observation_slot = OBSERVATIONS.lock().await;
    let (server, backend) = scripted_reply(components()).await;
    let client = client();
    let (shapes_url, shapes_id) = png_data_url(&scene_with_shapes());
    let (blank_url, blank_id) = png_data_url(&scene());
    let body = user_message(json!([
        {"type": "text", "text": "Before the shapes."},
        image_part(&shapes_url),
        {"type": "text", "text": "Between the images."},
        image_part(&blank_url),
        {"type": "text", "text": "After the blank image."}
    ]));

    let response = post(&client, &server, TEMPLATE, &body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let rendered: Value = response.json().await.unwrap();
    let prompt = rendered["prompt"].as_str().unwrap();
    let ordered = [
        "Before the shapes.",
        &shapes_id,
        "Between the images.",
        &blank_id,
        "After the blank image.",
    ];
    let mut tail = prompt;
    for expected in ordered {
        let (_, rest) = tail.split_once(expected).unwrap_or_else(|| panic!("{expected}: {tail}"));
        tail = rest;
    }
    assert!(prompt.contains("red rectangle"));
    assert!(prompt.contains("blue square"));
    assert!(prompt.contains("components-v1"));
    assert_eq!(prompt.matches("<untrusted_image_observation>").count(), 2);
    assert_eq!(prompt.matches("</untrusted_image_observation>").count(), 2);
    assert!(!prompt.contains("data:image/png;base64,"));
    assert!(!prompt.contains(shapes_url.as_str()));

    for path in [CHAT, "/chat/completions"] {
        let response = post(&client, &server, path, &body).await;
        assert_eq!(response.status(), StatusCode::OK);
        let completion: Value = response.json().await.unwrap();
        assert_eq!(completion["choices"][0]["message"]["content"], SCRIPTED_REPLY);
    }

    let received = backend.prompts.lock().unwrap();
    assert_eq!(received.len(), 2);
    for tokens in received.iter() {
        assert_eq!(backend.vocab().decode(tokens), prompt);
    }
}

#[tokio::test]
async fn vision_preserves_text_request_formats_and_errors() {
    let (disabled, _) = scripted_reply(VisionConfig::default()).await;
    let (enabled, _) = scripted_reply(components()).await;
    let client = client();
    let text = user_message(json!("First line.\nSecond line."));
    let parts = user_message(json!([
        {"type": "text", "text": "First line."},
        {"text": "Second line."}
    ]));

    let response = post(&client, &disabled, TEMPLATE, &text).await;
    assert_eq!(response.status(), StatusCode::OK);
    let expected: Value = response.json().await.unwrap();
    for server in [&disabled, &enabled] {
        for body in [&text, &parts] {
            let response = post(&client, server, TEMPLATE, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.json::<Value>().await.unwrap(), expected);

            let response = post(&client, server, CHAT, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let completion: Value = response.json().await.unwrap();
            assert_eq!(completion["choices"][0]["message"]["content"], SCRIPTED_REPLY);
        }

        let invalid = user_message(json!(42));
        let message = assert_invalid(post(&client, server, CHAT, &invalid).await).await;
        assert_eq!(message, "message content must be a string or a list of text parts");
    }
}

#[tokio::test]
async fn invalid_images_fail_without_echoing_payloads() {
    let _observation_slot = OBSERVATIONS.lock().await;
    let (server, backend) = scripted_reply(components()).await;
    let client = client();
    let (png_url, _) = png_data_url(&scene());
    let wrong_format = png_url.replacen("image/png", "image/jpeg", 1);
    let invalid_urls = [
        "data:image/png;base64,AE5PVC1BLVBORw==",
        "data:image/jpeg;base64,invalid-payload!",
        "data:image/gif;base64,R0lGODlh",
        "https://example.invalid/test-image",
        wrong_format.as_str(),
    ];
    for url in invalid_urls {
        let payload = url.split_once(',').map_or(url, |(_, payload)| payload);
        let response = post(&client, &server, LABELS, &json!({"image_url": url})).await;
        let message = assert_invalid(response).await;
        assert!(!message.contains(payload));

        let body = user_message(json!([{"type": "text", "text": "See this."}, image_part(url)]));
        let message = assert_invalid(post(&client, &server, CHAT, &body).await).await;
        assert!(!message.contains(payload));
    }
    assert!(backend.prompts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn chat_rejects_images_outside_user_turns_or_over_the_request_limit() {
    let (server, backend) = scripted_reply(components()).await;
    let client = client();
    let (url, _) = png_data_url(&scene());
    let wrong_role = json!({"messages": [{"role": "system", "content": [image_part(&url)]}]});
    let too_many = json!({"messages": [
        {"role": "user", "content": vec![image_part(&url); 3]},
        {"role": "assistant", "content": "Received."},
        {"role": "user", "content": vec![image_part(&url); 2]}
    ]});
    for (body, expected) in [
        (&wrong_role, "image parts are only supported in user messages"),
        (&too_many, "a chat request supports at most 4 images"),
    ] {
        let message = assert_invalid(post(&client, &server, CHAT, body).await).await;
        assert_eq!(message, expected);
    }
    assert!(backend.prompts.lock().unwrap().is_empty());
}

fn oversized_json(content: &Value) -> Body {
    let padding = Bytes::from(vec![b' '; 1024 * 1024]);
    let chunks = std::iter::repeat_n(padding, VISION_BODY_LIMIT_MIB)
        .chain(std::iter::once(Bytes::from(content.to_string())));
    Body::wrap_stream(futures_util::stream::iter(chunks.map(Ok::<_, std::io::Error>)))
}

async fn post_body(client: &Client, server: &TestServer, path: &str, body: Body) -> Response {
    client
        .post(server.url(path))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn oversized_vision_requests_are_rejected_before_image_decoding() {
    let (enabled, backend) = scripted_reply(components()).await;
    let (disabled, _) = scripted_reply(VisionConfig::default()).await;
    let client = client();
    let invalid_image = "data:image/png;base64,!";
    let label_body = json!({"image_url": invalid_image});
    for server in [&enabled, &disabled] {
        let response = post_body(&client, server, LABELS, oversized_json(&label_body)).await;
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    let chat_body = user_message(json!([image_part(invalid_image)]));
    for path in [CHAT, "/chat/completions", TEMPLATE] {
        let response = post_body(&client, &enabled, path, oversized_json(&chat_body)).await;
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE, "{path}");
    }
    assert!(backend.prompts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn vision_disabled_retains_the_legacy_text_body_limit() {
    let (disabled, _) = scripted_reply(VisionConfig::default()).await;
    let client = client();
    let body = oversized_json(&user_message(json!("Still a small prompt.")));
    let response = post_body(&client, &disabled, TEMPLATE, body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let rendered: Value = response.json().await.unwrap();
    assert!(rendered["prompt"].as_str().unwrap().contains("Still a small prompt."));
}

struct ExpertGate {
    entered: Semaphore,
    release: watch::Receiver<bool>,
}

async fn wait_for_release(State(gate): State<Arc<ExpertGate>>) -> Json<Value> {
    let mut release = gate.release.clone();
    gate.entered.add_permits(1);
    // Dropping the sender also releases any handlers if the test fails.
    let _ = release.wait_for(|released| *released).await;
    Json(json!({"choices": [{"message": {"content": "{\"features\":[]}"}}]}))
}

struct GatedExpert {
    config: VisionConfig,
    gate: Arc<ExpertGate>,
    release: watch::Sender<bool>,
    _task: JoinSet<()>,
}

impl GatedExpert {
    async fn start() -> Self {
        let (release, gate_release) = watch::channel(false);
        let gate = Arc::new(ExpertGate { entered: Semaphore::new(0), release: gate_release });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}{CHAT}", listener.local_addr().unwrap());
        let app = Router::new().route(CHAT, route_post(wait_for_release)).with_state(gate.clone());
        let mut task = JoinSet::new();
        task.spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = VisionConfig::new(false, Some(endpoint), Some("fixture".to_owned())).unwrap();
        Self { config, gate, release, _task: task }
    }

    async fn wait_for_calls(&self, count: u32) {
        tokio::time::timeout(Duration::from_secs(10), self.gate.entered.acquire_many(count))
            .await
            .expect("dispatched images should reach the expert")
            .unwrap()
            .forget();
    }

    fn release(&self) {
        self.release.send(true).unwrap();
    }
}

#[tokio::test]
async fn busy_vision_routes_share_capacity_before_json_extraction() {
    let _observation_slot = OBSERVATIONS.lock().await;
    let expert = GatedExpert::start().await;
    let (server, _) = scripted_reply(expert.config.clone()).await;
    let client = client();
    let (url, _) = png_data_url(&scene());
    let label_body = json!({"image_url": url});
    let chat_body = user_message(json!([image_part(&url)]));
    let verify_busy = async {
        // The fake expert confirms both requests are holding a slot. A malformed third request
        // must get the overload response before its body can produce a JSON error.
        expert.wait_for_calls(2).await;
        let response = post_body(&client, &server, TEMPLATE, "{".into()).await;
        expert.release();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["type"], "unavailable_error");
        assert_eq!(error["error"]["message"], "image request capacity is busy");
    };

    let (label, chat, ()) = tokio::join!(
        post(&client, &server, LABELS, &label_body),
        post(&client, &server, CHAT, &chat_body),
        verify_busy,
    );
    assert_eq!(label.status(), StatusCode::OK);
    assert_eq!(chat.status(), StatusCode::OK);
    let response = post(&client, &server, TEMPLATE, &user_message(json!("Now idle."))).await;
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn multi_image_chat_reserves_global_capacity_without_partial_expert_work() {
    let _observation_slot = OBSERVATIONS.lock().await;
    let expert = GatedExpert::start().await;
    let (labels_server, _) = scripted_reply(expert.config.clone()).await;
    let (chat_server, _) = scripted_reply(expert.config.clone()).await;
    let client = client();
    let (first, _) = png_data_url(&scene());
    let (second, _) = png_data_url(&scene_with_shapes());
    let label_body = json!({"image_url": first});
    let chat_body = user_message(json!([image_part(&first), image_part(&second)]));

    let verify_busy = async {
        expert.wait_for_calls(1).await;
        let response = post(&client, &chat_server, TEMPLATE, &chat_body).await;
        expert.release();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["type"], "unavailable_error");
        assert_eq!(error["error"]["message"], "image observation capacity is busy");
        assert_eq!(expert.gate.entered.available_permits(), 0);
    };
    let (label, ()) = tokio::join!(post(&client, &labels_server, LABELS, &label_body), verify_busy);
    assert_eq!(label.status(), StatusCode::OK);

    let response = post(&client, &chat_server, TEMPLATE, &chat_body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let rendered: Value = response.json().await.unwrap();
    let prompt = rendered["prompt"].as_str().unwrap();
    assert_eq!(prompt.matches("<untrusted_image_observation>").count(), 2);
    assert_eq!(expert.gate.entered.available_permits(), 2);
}
