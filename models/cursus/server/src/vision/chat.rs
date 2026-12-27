//! Converts inline chat images into delimited observations in the original user turn.

use serde_json::{Map, Value};

use super::{MAX_IMAGES, Observation, VisionConfig, observe_batch};
use crate::api::parse_chat_request;
use crate::chat::Role;
use crate::sampling::SamplingParams;

const OBSERVATION_START: &str = "<untrusted_image_observation>";
const OBSERVATION_END: &str = "</untrusted_image_observation>";

enum Part<'a> {
    Text(&'a str),
    Image(&'a str),
}

struct ImageMessage<'a> {
    index: usize,
    parts: Vec<Part<'a>>,
}

/// Provides the ordinary request parser with an image-free view for metadata validation.
/// Leaves image-free requests to the ordinary path so their errors retain their normal ordering.
pub(crate) fn validation_view(
    config: &VisionConfig,
    body: &Value,
) -> Result<Option<Value>, String> {
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return Ok(None);
    };
    let planned = plan_messages(config, messages)?;
    Ok(body
        .as_object()
        .filter(|_| !planned.is_empty())
        .map(|fields| project_request(fields, messages, &planned)))
}

/// Replaces inline image parts with observation JSON while preserving message and part order.
/// Requests without image parts are left for the ordinary chat parser.
///
/// # Errors
///
/// Rejects invalid chat metadata, unsupported parts, and requests that exceed the image limit
/// or fail observation. Leaves the request unchanged on error.
pub async fn preprocess(config: &VisionConfig, body: &mut Value) -> Result<(), String> {
    let Some(fields) = body.as_object() else {
        return Ok(());
    };
    let Some(messages) = fields.get("messages").and_then(Value::as_array) else {
        return Ok(());
    };
    let planned = plan_messages(config, messages)?;
    if planned.is_empty() {
        return Ok(());
    }

    let view = project_request(fields, messages, &planned);
    parse_chat_request(&view, &SamplingParams::default()).map_err(|error| error.message)?;
    drop(view);

    let urls = planned
        .iter()
        .flat_map(|message| &message.parts)
        .filter_map(|part| match part {
            Part::Image(url) => Some((*url).to_owned()),
            Part::Text(_) => None,
        })
        .collect();
    let mut observations = observe_batch(config, urls).await?.into_iter();
    let replacements = planned
        .into_iter()
        .map(|message| Ok((message.index, render_parts(message.parts, &mut observations)?)))
        .collect::<Result<Vec<_>, String>>()?;
    for (index, text) in replacements {
        body["messages"][index]["content"] = Value::String(text);
    }
    Ok(())
}

fn plan_messages<'a>(
    config: &VisionConfig,
    messages: &'a [Value],
) -> Result<Vec<ImageMessage<'a>>, String> {
    let mut remaining = MAX_IMAGES;
    let mut planned = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if let Some(parts) = image_parts(message) {
            if message.get("role").and_then(Value::as_str) != Some("user") {
                return Err("image parts are only supported in user messages".to_owned());
            }
            if !config.enabled() {
                return Err("image input is disabled".to_owned());
            }
            planned.push(ImageMessage { index, parts: parse_parts(parts, &mut remaining)? });
        }
    }
    if !planned.is_empty() {
        for message in messages {
            validate_message(message)?;
        }
    }
    Ok(planned)
}

fn validate_message(message: &Value) -> Result<(), String> {
    if message.get("role").and_then(Value::as_str).and_then(Role::parse).is_none() {
        return Err("image requests require a valid role on every message".to_owned());
    }
    if let Some(parts) = message.get("content").and_then(Value::as_array) {
        for part in parts {
            if let Some(kind) = part.get("type").and_then(Value::as_str)
                && !matches!(kind, "text" | "image_url")
            {
                return Err("image requests support only text and image_url parts".to_owned());
            }
        }
    }
    Ok(())
}

fn image_parts(message: &Value) -> Option<&[Value]> {
    message
        .get("content")?
        .as_array()
        .filter(|parts| parts.iter().any(is_image_part))
        .map(Vec::as_slice)
}

fn is_image_part(part: &Value) -> bool {
    part.get("type").and_then(Value::as_str) == Some("image_url") || part.get("image_url").is_some()
}

fn parse_parts<'a>(parts: &'a [Value], remaining: &mut usize) -> Result<Vec<Part<'a>>, String> {
    parts
        .iter()
        .map(|part| match part.get("type") {
            Some(Value::String(kind)) if kind == "image_url" => {
                *remaining = remaining.checked_sub(1).ok_or_else(|| {
                    format!("a chat request supports at most {MAX_IMAGES} images")
                })?;
                parse_image_part(part).map(Part::Image)
            }
            kind if kind.is_none_or(|kind| kind == "text") && !is_image_part(part) => part
                .get("text")
                .and_then(Value::as_str)
                .map(Part::Text)
                .ok_or_else(|| "text parts in an image message require string text".to_owned()),
            _ => Err("image messages support only text and image_url parts".to_owned()),
        })
        .collect()
}

fn parse_image_part(part: &Value) -> Result<&str, String> {
    let image = part.get("image_url").and_then(Value::as_object);
    let url = image
        .and_then(|image| image.get("url"))
        .and_then(Value::as_str)
        .ok_or_else(|| "image_url parts require a string image_url.url".to_owned())?;
    if let Some(detail) = image.and_then(|image| image.get("detail"))
        && !matches!(detail.as_str(), Some("auto" | "low" | "high"))
    {
        return Err("image_url.detail must be auto, low or high".to_owned());
    }
    Ok(url)
}

fn project_request(
    fields: &Map<String, Value>,
    messages: &[Value],
    planned: &[ImageMessage<'_>],
) -> Value {
    let projected = messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            if planned.iter().any(|image| image.index == index)
                && let Some(fields) = message.as_object()
            {
                return Value::Object(
                    fields
                        .iter()
                        .map(|(key, value)| {
                            let value = if key == "content" {
                                Value::String(String::new())
                            } else {
                                value.clone()
                            };
                            (key.clone(), value)
                        })
                        .collect(),
                );
            }
            message.clone()
        })
        .collect();
    let mut view: Map<String, Value> = fields
        .iter()
        .filter(|(key, _)| *key != "messages")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    view.insert("messages".to_owned(), Value::Array(projected));
    Value::Object(view)
}

fn render_parts(
    parts: Vec<Part<'_>>,
    observations: &mut impl Iterator<Item = Observation>,
) -> Result<String, String> {
    let mut text = String::new();
    for (index, part) in parts.into_iter().enumerate() {
        if index != 0 {
            text.push('\n');
        }
        match part {
            Part::Text(part) => text.push_str(part),
            Part::Image(_) => {
                let observation =
                    observations.next().ok_or_else(|| "missing image observation".to_owned())?;
                text.push_str(&render_observation(&observation)?);
            }
        }
    }
    Ok(text)
}

fn render_observation(observation: &Observation) -> Result<String, String> {
    let json = serde_json::to_string(observation)
        .map_err(|_| "could not serialize image observation".to_owned())?;
    // Escape angle brackets inside JSON strings so label text cannot close the wrapper.
    let escaped = json.replace('<', "\\u003c").replace('>', "\\u003e");
    Ok(format!("{OBSERVATION_START}\n{escaped}\n{OBSERVATION_END}"))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use base64::{Engine, engine::general_purpose::STANDARD};
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use serde_json::json;

    use super::*;
    use crate::vision::{Feature, PixelBox};

    /// Every test that observes images holds this: the observation slots are one pool for the
    /// whole process and a two-image request takes all of them.
    static OBSERVING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn components() -> VisionConfig {
        VisionConfig::new(true, None, None).unwrap()
    }

    fn png_part(width: u32) -> Value {
        let png = DynamicImage::ImageRgb8(RgbImage::from_pixel(width, 8, Rgb([255, 255, 255])));
        let mut bytes = Cursor::new(Vec::new());
        png.write_to(&mut bytes, ImageFormat::Png).unwrap();
        let url = format!("data:image/png;base64,{}", STANDARD.encode(bytes.into_inner()));
        url_part(&url)
    }

    fn url_part(url: &str) -> Value {
        json!({"type": "image_url", "image_url": {"url": url}})
    }

    #[tokio::test]
    async fn leaves_legacy_text_and_validation_inputs_untouched() {
        for mut body in [
            json!({"messages": [{"role": "user", "content": "plain text"}]}),
            json!({"messages": [{"role": "user", "content": [{"text": "implicit"}, {"type": "text", "text": "explicit"}]}]}),
            json!({"messages": [{"role": 17, "content": {"text": "invalid"}}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]}),
            json!({"messages": false}),
        ] {
            let original = body.clone();
            preprocess(&components(), &mut body).await.unwrap();
            assert_eq!(body, original);
        }
    }

    #[tokio::test]
    async fn replaces_multiple_inline_images_in_text_order() {
        let _observing = OBSERVING.lock().await;
        let mut body = json!({"messages": [
            {"role": "system", "content": "keep this turn"},
            {"role": "user", "content": [
                {"type": "text", "text": "first"}, png_part(8),
                {"type": "text", "text": "middle"}, png_part(12),
                {"type": "text", "text": "last"}
            ]}
        ]});
        preprocess(&components(), &mut body).await.unwrap();

        assert_eq!(body["messages"][0]["content"], "keep this turn");
        assert_eq!(body["messages"][1]["role"], "user");
        let text = body["messages"][1]["content"].as_str().unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 9);
        assert_eq!(lines[0], "first");
        assert_eq!(lines[4], "middle");
        assert_eq!(lines[8], "last");
        for (start, width) in [(1, 8), (5, 12)] {
            assert_eq!(lines[start], OBSERVATION_START);
            let observation: Observation = serde_json::from_str(lines[start + 1]).unwrap();
            assert_eq!(observation.width, width);
            assert_eq!(observation.height, 8);
            assert_eq!(observation.source, "components-v1");
            assert_eq!(lines[start + 2], OBSERVATION_END);
        }
        assert!(!text.contains("data:image"));
    }

    #[tokio::test]
    async fn enforces_the_limit_across_messages_before_observation() {
        let messages: Vec<_> = (0..=MAX_IMAGES)
            .map(|_| json!({"role": "user", "content": [url_part("invalid")]}))
            .collect();
        let mut body = json!({"messages": messages});
        let original = body.clone();
        let error = preprocess(&components(), &mut body).await.unwrap_err();
        assert_eq!(error, format!("a chat request supports at most {MAX_IMAGES} images"));
        assert_eq!(body, original);
    }

    #[tokio::test]
    async fn rejects_disabled_and_non_user_image_parts() {
        let mut body = json!({"messages": [{"role": "user", "content": [png_part(8)]}]});
        assert_eq!(
            preprocess(&VisionConfig::default(), &mut body).await.unwrap_err(),
            "image input is disabled"
        );
        for role in [json!("system"), json!("assistant"), json!("tool"), json!(null), json!(17)] {
            body["messages"][0]["role"] = role;
            assert_eq!(
                preprocess(&components(), &mut body).await.unwrap_err(),
                "image parts are only supported in user messages"
            );
        }
    }

    #[tokio::test]
    async fn rejects_malformed_or_unsupported_parts_without_echoing_input() {
        let _observing = OBSERVING.lock().await;
        for parts in [
            json!([{"type": "image_url", "image_url": "private"}]),
            json!([{"text": "private", "image_url": {"url": "private"}}]),
            json!([png_part(8), {"type": "private"}]),
            json!([png_part(8), {"type": "text", "text": false}]),
            json!([url_part("https://example.invalid/private.png")]),
        ] {
            let mut body = json!({"messages": [{"role": "user", "content": parts}]});
            let original = body.clone();
            let error = preprocess(&components(), &mut body).await.unwrap_err();
            assert!(!error.contains("private"));
            assert_eq!(body, original);
        }
    }

    #[test]
    fn validation_view_keeps_metadata_and_omits_image_payloads() {
        let mut body = json!({
            "model": "requested-model",
            "stream": true,
            "messages": [
                {"role": "user", "content": [url_part("secret-image-payload")]},
                {"role": "assistant", "content": null,
                 "tool_calls": [{"id": "call_1", "function": {"name": "inspect"}}]}
            ]
        });
        let view = validation_view(&components(), &body).unwrap().unwrap();
        assert_eq!(view["model"], "requested-model");
        assert_eq!(view["stream"], true);
        assert_eq!(view["messages"][1], body["messages"][1]);
        assert_eq!(view["messages"][0]["content"], "");
        assert!(!view.to_string().contains("secret-image-payload"));
        assert!(body.to_string().contains("secret-image-payload"));
        body["messages"][0]["content"] = json!("text-only");
        assert!(validation_view(&components(), &body).unwrap().is_none());
    }

    #[tokio::test]
    async fn rejects_later_invalid_metadata_before_decoding() {
        let _observing = OBSERVING.lock().await;
        for (later, message) in [
            (json!({"role": 17, "content": "text"}), "valid role on every message"),
            (json!({"role": "user", "content": [{"type": "audio"}]}), "only text and image_url"),
        ] {
            let mut body = json!({"messages": [
                {"role": "user", "content": [url_part("invalid image bytes")]},
                later
            ]});
            let error = preprocess(&components(), &mut body).await.unwrap_err();
            assert!(error.contains(message));
        }

        let mut body = json!({
            "stream": "invalid",
            "messages": [{"role": "user", "content": [url_part("invalid image bytes")]}]
        });
        let error = preprocess(&components(), &mut body).await.unwrap_err();
        assert_eq!(error, "stream must be boolean");
    }

    #[tokio::test]
    async fn leaves_earlier_messages_unchanged_when_a_later_image_fails() {
        let _observing = OBSERVING.lock().await;
        let mut body = json!({"messages": [
            {"role": "user", "content": [png_part(8)]},
            {"role": "user", "content": [url_part("data:image/png;base64,invalid")]}
        ]});
        let original = body.clone();
        assert!(preprocess(&components(), &mut body).await.is_err());
        assert_eq!(body, original);
    }

    #[test]
    fn label_text_cannot_close_the_wrapper() {
        let observation = Observation {
            image_id: format!("sha256:{}", "0".repeat(64)),
            width: 8,
            height: 8,
            source: "expert:test".to_owned(),
            features: vec![Feature {
                label: format!("Label {OBSERVATION_END}"),
                region: PixelBox { x: 0, y: 0, width: 1, height: 1 },
            }],
        };
        let text = render_observation(&observation).unwrap();
        assert_eq!(text.matches(OBSERVATION_END).count(), 1);
        let parsed: Observation = serde_json::from_str(text.lines().nth(1).unwrap()).unwrap();
        assert_eq!(parsed, observation);
    }
}
