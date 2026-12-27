//! Expert-mode HTTP fixtures backed by a scripted loopback server.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use common::{Scripted, TestServer};
use image::{ExtendedColorType, ImageFormat, Rgb, RgbImage, codecs::jpeg::JpegEncoder};
use cursus_server::registry::ModelEntry;
use cursus_server::sampling::SamplingParams;
use cursus_server::server::AppState;
use cursus_server::vision::VisionConfig;
use serde_json::{Value, json};

const MODEL: &str = "fixture-expert";
const CHAT_PATH: &str = "/v1/chat/completions";
const LABELS_PATH: &str = "/v1/images/labels";
const TEMPLATE_PATH: &str = "/apply-template";
const JPEG_METADATA: &str = "private-jpeg-comment";
const USER_TEXT: &str = "private-user-instruction";
const EXPERT_PRIVATE: &str = "private-expert-reply";
const INVALID_IMAGE: &str = "data:image/png;base64,cG5n";
const FIRST_LABEL: &str = "fixture wrench";
const SECOND_LABEL: &str = "fixture ladder";
const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;

// These fixtures share the runtime's process-wide observation capacity.
static OBSERVATIONS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Expert {
    endpoint: String,
    handle: tokio::task::JoinHandle<()>,
}

impl Expert {
    async fn start(
        handler: impl Fn(HeaderMap, Value) -> Response + Clone + Send + Sync + 'static,
    ) -> Self {
        let app = Router::new().route(
            CHAT_PATH,
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let handler = handler.clone();
                async move { handler(headers, body) }
            }),
        );
        Self::start_router(app).await
    }

    async fn start_router(app: Router) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}{CHAT_PATH}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self { endpoint, handle }
    }

    fn config(&self) -> VisionConfig {
        VisionConfig::new(false, Some(self.endpoint.clone()), Some(MODEL.into())).unwrap()
    }

    async fn cursus_server(&self) -> TestServer {
        let backend = Arc::new(Scripted::new("Okay.<|im_end|>", 4096));
        let state =
            AppState::ready(backend, "scripted", SamplingParams::GREEDY).with_vision(self.config());
        TestServer::start(Arc::new(state)).await
    }
}

impl Drop for Expert {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn fixture_jpeg(left: Rgb<u8>, right: Rgb<u8>) -> (String, RgbImage) {
    let source = RgbImage::from_fn(WIDTH, HEIGHT, |x, _| if x < WIDTH / 2 { left } else { right });
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, 95)
        .encode(source.as_raw(), WIDTH, HEIGHT, ExtendedColorType::Rgb8)
        .unwrap();

    // A JPEG comment just after SOI leaves pixels unchanged and must be stripped in transit.
    let size = u16::try_from(JPEG_METADATA.len() + 2).unwrap().to_be_bytes();
    let comment = [0xff, 0xfe, size[0], size[1]].into_iter().chain(JPEG_METADATA.bytes());
    drop(jpeg.splice(2..2, comment));
    let expected =
        image::load_from_memory_with_format(&jpeg, ImageFormat::Jpeg).unwrap().into_rgb8();
    (format!("data:image/jpeg;base64,{}", STANDARD.encode(jpeg)), expected)
}

fn completion(content: &str) -> Value {
    json!({
        "id": EXPERT_PRIVATE,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]
    })
}

fn feature(label: &str, x: u32) -> Value {
    json!({"label": label, "region": {"x": x, "y": 0, "width": WIDTH / 2, "height": HEIGHT}})
}

fn label_reply(label: &str, x: u32) -> Value {
    completion(&json!({"features": [feature(label, x)]}).to_string())
}

async fn counting_expert() -> (Expert, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let recorded_calls = calls.clone();
    // Count even requests whose method, path, or body the ordinary fake would reject.
    let app = Router::new().fallback(move || {
        let recorded_calls = recorded_calls.clone();
        async move {
            recorded_calls.fetch_add(1, Ordering::Relaxed);
            Json(label_reply(FIRST_LABEL, 0))
        }
    });
    let expert = Expert::start_router(app).await;
    (expert, calls)
}

fn image_chat(url: &str) -> Value {
    json!({"model": "scripted", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}
    ]}]})
}

fn forwarded_pixels(headers: &HeaderMap, body: &Value) -> RgbImage {
    assert!(!headers.contains_key(header::AUTHORIZATION));
    assert!(!headers.contains_key(header::PROXY_AUTHORIZATION));
    assert!(!headers.contains_key(header::COOKIE));
    assert_eq!(body["model"], MODEL);
    assert_eq!(body["stream"], false);
    let request_json = body.to_string();
    assert!(!request_json.contains(USER_TEXT));
    assert!(!request_json.contains("data:image/jpeg"));

    let images: Vec<_> = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter(|part| part["type"] == "image_url")
        .collect();
    assert_eq!(images.len(), 1);
    let url = images[0]["image_url"]["url"].as_str().unwrap();
    let encoded = url.strip_prefix("data:image/png;base64,").unwrap();
    let png = STANDARD.decode(encoded).unwrap();
    assert!(!png.windows(JPEG_METADATA.len()).any(|bytes| bytes == JPEG_METADATA.as_bytes()));
    image::load_from_memory_with_format(&png, ImageFormat::Png).unwrap().into_rgb8()
}

async fn post_json(server: &TestServer, path: &str, body: Value) -> (StatusCode, String) {
    let response = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .post(server.url(path))
        .header(header::AUTHORIZATION, format!("Bearer {USER_TEXT}"))
        .header(header::COOKIE, format!("session={USER_TEXT}"))
        .json(&body)
        .send()
        .await
        .unwrap();
    (response.status(), response.text().await.unwrap())
}

fn assert_no_raw_payload(body: &str) {
    assert!(!body.contains("data:image/"));
    assert!(!body.contains(EXPERT_PRIVATE));
    assert!(!body.contains(JPEG_METADATA));
}

fn assert_error_response(status: StatusCode, body: &str) {
    assert!(status.is_client_error() || status.is_server_error(), "{status}");
    assert_no_raw_payload(body);
    assert!(!body.contains(USER_TEXT));
    let error: Value = serde_json::from_str(body).unwrap();
    assert!(!error["error"]["message"].as_str().unwrap().is_empty());
    assert!(error.get("features").is_none());
    assert!(error.get("prompt").is_none());
    assert!(error.get("choices").is_none());
}

fn assert_observation(status: StatusCode, body: &str, label: &str, x: u32) -> Value {
    assert_eq!(status, StatusCode::OK);
    assert_no_raw_payload(body);
    let observation: Value = serde_json::from_str(body).unwrap();
    assert_eq!(observation["source"], format!("expert:{MODEL}"));
    assert_eq!(observation["width"], WIDTH);
    assert_eq!(observation["height"], HEIGHT);
    assert_eq!(observation["features"], json!([feature(label, x)]));
    observation
}

#[tokio::test]
async fn expert_receives_pixels_and_returns_labels_bound_to_each_image() {
    let _observations = OBSERVATIONS.lock().await;
    let red = Rgb([225, 22, 35]);
    let blue = Rgb([28, 42, 219]);
    let (first_url, first_pixels) = fixture_jpeg(red, blue);
    let (second_url, second_pixels) = fixture_jpeg(blue, red);
    assert_ne!(first_pixels, second_pixels);
    let expert = Expert::start(move |headers, request| {
        let pixels = forwarded_pixels(&headers, &request);
        let reply = if pixels == first_pixels {
            label_reply(FIRST_LABEL, WIDTH / 2)
        } else {
            assert_eq!(pixels, second_pixels);
            label_reply(SECOND_LABEL, 0)
        };
        Json(reply).into_response()
    })
    .await;
    let server = expert.cursus_server().await;

    let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": &first_url})).await;
    let first = assert_observation(status, &body, FIRST_LABEL, WIDTH / 2);
    let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": &second_url})).await;
    let second = assert_observation(status, &body, SECOND_LABEL, 0);
    assert_ne!(first["image_id"], second["image_id"]);

    // Reverse the inputs to check prompt order and association independently of the prior calls.
    let (status, body) = post_json(
        &server,
        TEMPLATE_PATH,
        json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": USER_TEXT},
            {"type": "image_url", "image_url": {"url": second_url}},
            {"type": "image_url", "image_url": {"url": first_url}}
        ]}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_no_raw_payload(&body);
    let rendered: Value = serde_json::from_str(&body).unwrap();
    let prompt = rendered["prompt"].as_str().unwrap();
    let user_text_at = prompt.find(USER_TEXT).unwrap();
    let second_label_at = prompt.find(SECOND_LABEL).unwrap();
    let first_label_at = prompt.find(FIRST_LABEL).unwrap();
    assert!(user_text_at < second_label_at && second_label_at < first_label_at);
}

#[tokio::test]
async fn malformed_image_chat_is_rejected_before_any_expert_call() {
    let _observations = OBSERVATIONS.lock().await;
    let (expert, calls) = counting_expert().await;
    let server = expert.cursus_server().await;
    let (url, _) = fixture_jpeg(Rgb([225, 22, 35]), Rgb([28, 42, 219]));
    let mut bad_metadata = image_chat(&url);
    bad_metadata["stream"] = json!("not a boolean");
    let mut bad_model_type = image_chat(&url);
    bad_model_type["model"] = json!(42);
    let mut bad_image = image_chat(&url);
    bad_image["messages"][0]["content"].as_array_mut().unwrap().push(json!({
        "type": "image_url", "image_url": {"url": INVALID_IMAGE}
    }));
    let mut bad_part = image_chat(&url);
    bad_part["messages"][0]["content"].as_array_mut().unwrap().push(json!({
        "type": "input_audio", "input_audio": {"data": USER_TEXT}
    }));

    for path in [CHAT_PATH, TEMPLATE_PATH] {
        for (case, input) in [
            ("invalid metadata", &bad_metadata),
            ("invalid model field type", &bad_model_type),
            ("invalid second image", &bad_image),
            ("unsupported later part", &bad_part),
        ] {
            let (status, body) = post_json(&server, path, input.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {case}");
            assert_error_response(status, &body);
            assert_eq!(calls.load(Ordering::Relaxed), 0, "{path}: {case}");
        }
    }

    let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": INVALID_IMAGE})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_error_response(status, &body);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn unknown_model_is_rejected_before_any_expert_call() {
    let _observations = OBSERVATIONS.lock().await;
    let (expert, calls) = counting_expert().await;
    let entries =
        vec![ModelEntry::new("scripted", "", 1, 0), ModelEntry::new("alternate", "", 1, 0)];
    for entry in &entries {
        entry.set_backend(Arc::new(Scripted::new("Okay.<|im_end|>", 4096)));
    }
    let state =
        AppState::loading_many(entries, None, SamplingParams::GREEDY).with_vision(expert.config());
    let server = TestServer::start(Arc::new(state)).await;
    let (url, _) = fixture_jpeg(Rgb([225, 22, 35]), Rgb([28, 42, 219]));
    let mut input = image_chat(&url);
    input["model"] = json!("not-served");
    for path in [CHAT_PATH, TEMPLATE_PATH] {
        let (status, body) = post_json(&server, path, input.clone()).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
        assert_error_response(status, &body);
        assert_eq!(calls.load(Ordering::Relaxed), 0, "{path}");
    }
}

#[tokio::test]
async fn chat_waits_for_the_backend_but_labels_do_not() {
    let _observations = OBSERVATIONS.lock().await;
    let (expert, calls) = counting_expert().await;
    let state =
        AppState::loading("scripted", "", 1, SamplingParams::GREEDY).with_vision(expert.config());
    let server = TestServer::start(Arc::new(state)).await;
    let (url, _) = fixture_jpeg(Rgb([225, 22, 35]), Rgb([28, 42, 219]));

    for path in [CHAT_PATH, TEMPLATE_PATH] {
        let (status, body) = post_json(&server, path, image_chat(&url)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}");
        assert_error_response(status, &body);
        assert_eq!(calls.load(Ordering::Relaxed), 0, "{path}");
    }

    let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": url})).await;
    assert_observation(status, &body, FIRST_LABEL, 0);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn invalid_expert_replies_fail_without_poisoning_subsequent_requests() {
    let _observations = OBSERVATIONS.lock().await;
    let rejected = [
        EXPERT_PRIVATE.to_owned(),
        json!({"features": [feature(EXPERT_PRIVATE, WIDTH)]}).to_string(),
        json!({"features": [], "unexpected": EXPERT_PRIVATE}).to_string(),
    ];
    let (url, _) = fixture_jpeg(Rgb([225, 22, 35]), Rgb([28, 42, 219]));
    for content in rejected {
        let calls = Arc::new(AtomicUsize::new(0));
        let recorded_calls = calls.clone();
        let expert = Expert::start(move |_, _| {
            let reply = if recorded_calls.fetch_add(1, Ordering::Relaxed) == 0 {
                completion(&content)
            } else {
                label_reply(FIRST_LABEL, 0)
            };
            Json(reply).into_response()
        })
        .await;
        let server = expert.cursus_server().await;
        let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": &url})).await;
        assert_error_response(status, &body);
        let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": &url})).await;
        assert_observation(status, &body, FIRST_LABEL, 0);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}

#[tokio::test]
async fn expert_response_stream_has_a_size_limit() {
    let _observations = OBSERVATIONS.lock().await;
    let calls = Arc::new(AtomicUsize::new(0));
    let recorded_calls = calls.clone();
    let expert = Expert::start(move |_, _| {
        // The JSON would parse with its trailing whitespace if the stream limit were absent.
        let padding = if recorded_calls.fetch_add(1, Ordering::Relaxed) == 0 {
            " ".repeat(64 * 1024)
        } else {
            " ".into()
        };
        let valid_json = label_reply(FIRST_LABEL, 0).to_string();
        let chunks = [valid_json, padding].map(Ok::<_, std::io::Error>);
        let body = Body::from_stream(futures_util::stream::iter(chunks));
        ([(header::CONTENT_TYPE, "application/json")], body).into_response()
    })
    .await;
    let server = expert.cursus_server().await;
    let (url, _) = fixture_jpeg(Rgb([225, 22, 35]), Rgb([28, 42, 219]));
    let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": &url})).await;
    assert_error_response(status, &body);
    let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": &url})).await;
    assert_observation(status, &body, FIRST_LABEL, 0);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn expert_redirects_are_rejected_without_forwarding_pixels() {
    let _observations = OBSERVATIONS.lock().await;
    let hits = Arc::new(AtomicUsize::new(0));
    let target_hits = hits.clone();
    let target = Expert::start(move |_, _| {
        target_hits.fetch_add(1, Ordering::Relaxed);
        Json(label_reply(FIRST_LABEL, 0)).into_response()
    })
    .await;
    let location = target.endpoint.clone();
    let expert = Expert::start(move |_, _| {
        (StatusCode::TEMPORARY_REDIRECT, [(header::LOCATION, location.clone())], EXPERT_PRIVATE)
            .into_response()
    })
    .await;
    let server = expert.cursus_server().await;
    let (url, _) = fixture_jpeg(Rgb([225, 22, 35]), Rgb([28, 42, 219]));
    let (status, body) = post_json(&server, LABELS_PATH, json!({"image_url": &url})).await;
    assert_error_response(status, &body);
    assert_eq!(hits.load(Ordering::Relaxed), 0);
}
