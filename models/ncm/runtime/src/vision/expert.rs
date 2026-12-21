use std::io::{self, Write};
use std::sync::OnceLock;
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ExtendedColorType, ImageEncoder, RgbImage, codecs::png::PngEncoder};
use reqwest::{Client, Response, header, redirect};
use serde_json::Value;
use tokio::sync::Semaphore;

use super::{Decoded, Feature, config::ExpertConfig, expert_format};

const MAX_PNG_BYTES: usize = 36 * 1024 * 1024;
const MAX_REQUEST_BYTES: usize = 49 * 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);

static ENCODE_SLOTS: Semaphore = Semaphore::const_new(2);
static CLIENT: OnceLock<Result<Client, reqwest::Error>> = OnceLock::new();

/// Sends sanitized pixels to the configured loopback expert and validates its labels.
pub(crate) async fn label(config: &ExpertConfig, image: &Decoded) -> Result<Vec<Feature>, String> {
    config.validate()?;
    let client = CLIENT
        .get_or_init(build_client)
        .as_ref()
        .map_err(|_| "could not initialize the vision expert HTTP client".to_owned())?;
    let (width, height) = image.rgb.dimensions();
    let slot = ENCODE_SLOTS.try_acquire().map_err(|_| "vision expert encoder is busy".to_owned())?;
    let model = config.model.clone();
    let rgb = image.rgb.clone();
    let body = tokio::task::spawn_blocking(move || {
        // Dropping the HTTP request cannot cancel work already on the blocking pool.
        let _slot = slot;
        request_body(&model, &rgb)
    })
    .await
    .map_err(|_| "vision expert encoding worker failed".to_owned())??;
    let response = client
        .post(config.endpoint.as_str())
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, "application/json")
        .body(body)
        .send()
        .await
        .map_err(http_error)?;
    let response = response_json(response).await?;
    expert_format::parse(&response, width, height)
}

fn build_client() -> Result<Client, reqwest::Error> {
    Client::builder()
        .no_proxy()
        .redirect(redirect::Policy::none())
        .retry(reqwest::retry::never())
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .no_zstd()
        .timeout(HTTP_TIMEOUT)
        .build()
}

fn request_body(model: &str, rgb: &RgbImage) -> Result<Vec<u8>, String> {
    let (width, height) = rgb.dimensions();
    let request = expert_format::request(model, &png_data_url(rgb)?, width, height);
    let mut body = BoundedBuffer::<MAX_REQUEST_BYTES>(Vec::new());
    serde_json::to_writer(&mut body, &request)
        .map_err(|_| "vision expert request could not be encoded within its byte limit".to_owned())?;
    Ok(body.0)
}

fn png_data_url(rgb: &RgbImage) -> Result<String, String> {
    let (width, height) = rgb.dimensions();
    let mut png = BoundedBuffer::<MAX_PNG_BYTES>(Vec::new());
    PngEncoder::new(&mut png)
        .write_image(rgb.as_raw(), width, height, ExtendedColorType::Rgb8)
        .map_err(|_| "vision expert image could not be encoded within its byte limit".to_owned())?;
    const DATA_PREFIX: &str = "data:image/png;base64,";
    let mut url = String::with_capacity(DATA_PREFIX.len() + 4 * png.0.len().div_ceil(3));
    url.push_str(DATA_PREFIX);
    STANDARD.encode_string(png.0, &mut url);
    Ok(url)
}

async fn response_json(mut response: Response) -> Result<Value, String> {
    let status = response.status();
    if !status.is_success() {
        return Err(format!("vision expert returned HTTP {}", status.as_u16()));
    }
    let too_large = || "vision expert response exceeded its byte limit".to_owned();
    if response.content_length().is_some_and(|bytes| bytes > MAX_RESPONSE_BYTES as u64) {
        return Err(too_large());
    }
    let mut body = BoundedBuffer::<MAX_RESPONSE_BYTES>(Vec::new());
    while let Some(chunk) = response.chunk().await.map_err(http_error)? {
        body.write_all(&chunk).map_err(|_| too_large())?;
    }
    serde_json::from_slice(&body.0).map_err(|_| "vision expert response was not JSON".to_owned())
}

fn http_error(error: reqwest::Error) -> String {
    if error.is_timeout() {
        "vision expert request timed out".to_owned()
    } else {
        "vision expert HTTP request failed".to_owned()
    }
}

struct BoundedBuffer<const LIMIT: usize>(Vec<u8>);

impl<const LIMIT: usize> Write for BoundedBuffer<LIMIT> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > LIMIT - self.0.len() {
            return Err(io::Error::other("byte limit exceeded"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
