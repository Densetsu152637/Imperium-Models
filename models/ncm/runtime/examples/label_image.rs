//! Request labels for a local PNG or JPEG and write an offline HTML overlay.

use std::error::Error;
use std::fs::File;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use clap::Parser;
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat, RgbImage};
use ncm_server::vision::{Observation, decode_source};
use serde::Serialize;

const MAX_INPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Parser)]
#[command(about = "Save an offline image label overlay from a loopback ncm-server")]
struct Args {
    /// Loopback HTTP origin with an explicit port, such as http://127.0.0.1:8080
    server: String,
    /// PNG or JPEG file to send to the local server
    input: PathBuf,
    /// New HTML file to create
    output: PathBuf,
}

#[derive(Serialize)]
struct LabelsRequest<'a> {
    image_url: &'a str,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let Args { server, input, output } = Args::parse();
    let endpoint = labels_endpoint(&server)?;
    let image_url = image_data_url(&read_input(&input)?)?;
    let (image, image_id) = decode_source(&image_url)?;
    let observation = request_labels(&endpoint, &image_url).await?;
    validate_observation(&observation, &image_id, image.dimensions())?;
    save_report(&output, &image, &observation)?;
    println!("Saved {}", output.display());
    Ok(())
}

fn labels_endpoint(origin: &str) -> Result<String, &'static str> {
    let authority = origin
        .strip_prefix("http://")
        .ok_or("Use an HTTP origin with a loopback IP and explicit port")?;
    let address: SocketAddr = authority
        .strip_suffix('/')
        .unwrap_or(authority)
        .parse()
        .map_err(|_| "Use a loopback IP and explicit port without a path, query or credentials")?;

    if !address.ip().is_loopback() || address.port() == 0 {
        return Err("Use a loopback IP and explicit nonzero port");
    }
    if authority.contains('%') {
        return Err("Use an unscoped IPv6 loopback address");
    }
    Ok(format!("http://{address}/v1/images/labels"))
}

fn read_input(path: &Path) -> Result<Vec<u8>, Box<dyn Error>> {
    // Opening a named pipe can block before the handle's metadata is available.
    if !std::fs::metadata(path)?.is_file() {
        return Err("Image input must be a regular file".into());
    }
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err("Image input must be a regular file".into());
    }
    if metadata.len() > MAX_INPUT_BYTES as u64 {
        return Err("Image input exceeds 4 MiB".into());
    }

    let mut bytes = Vec::new();
    file.take(MAX_INPUT_BYTES as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_INPUT_BYTES {
        return Err("Image input exceeds 4 MiB".into());
    }
    Ok(bytes)
}

fn image_data_url(bytes: &[u8]) -> Result<String, &'static str> {
    let mime = match image::guess_format(bytes) {
        Ok(ImageFormat::Png) => "image/png",
        Ok(ImageFormat::Jpeg) => "image/jpeg",
        _ => return Err("Image input must be PNG or JPEG"),
    };
    Ok(format!("data:{mime};base64,{}", STANDARD.encode(bytes)))
}

async fn request_labels(endpoint: &str, image_url: &str) -> Result<Observation, Box<dyn Error>> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(REQUEST_TIMEOUT)
        .build()?;
    let mut response = client.post(endpoint).json(&LabelsRequest { image_url }).send().await?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("Label server returned HTTP {status}").into());
    }
    if response.content_length().is_some_and(|size| size > MAX_RESPONSE_BYTES as u64) {
        return Err("Label response exceeds 64 KiB".into());
    }

    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > MAX_RESPONSE_BYTES - bytes.len() {
            return Err("Label response exceeds 64 KiB".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes)
        .map_err(|_| "Label server returned invalid observation JSON".into())
}

fn validate_observation(
    observation: &Observation,
    image_id: &str,
    dimensions: (u32, u32),
) -> Result<(), &'static str> {
    if observation.image_id != image_id {
        return Err("Label response digest does not match the original file bytes");
    }
    if (observation.width, observation.height) != dimensions {
        return Err("Label response dimensions do not match the oriented image");
    }
    if observation.source != "components-v1"
        && !observation.source.strip_prefix("expert:").is_some_and(|model| !model.trim().is_empty())
    {
        return Err("Label response has an unknown label source");
    }
    observation.validate().map_err(|_| "Label response contains an invalid observation")
}

fn save_report(
    path: &Path,
    image: &RgbImage,
    observation: &Observation,
) -> Result<(), Box<dyn Error>> {
    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(
        image.as_raw(),
        image.width(),
        image.height(),
        ExtendedColorType::Rgb8,
    )?;

    let directory = path.parent().filter(|parent| !parent.as_os_str().is_empty());
    let mut temporary = tempfile::NamedTempFile::new_in(directory.unwrap_or(Path::new(".")))?;
    write_report(&mut temporary, observation, &STANDARD.encode(png))?;
    temporary.as_file().sync_all()?;
    temporary.persist_noclobber(path).map_err(|error| error.error)?;
    Ok(())
}

const HTML_START: &str = r#"<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Image labels</title>
<style>
  :root { color-scheme: light dark; }
  body { margin: 0; font: 1rem/1.5 system-ui, sans-serif; }
  main { max-width: 60rem; margin: auto; padding: 1rem; }
  figure { margin: 1.5rem 0; }
  svg { display: block; width: 100%; height: auto; }
  figcaption, code { overflow-wrap: anywhere; }
  .outline, .edge { fill: none; }
  .outline { stroke: #111; stroke-width: 4; }
  .edge { stroke: #fff; stroke-width: 2; }
  .marker { fill: #fff; stroke: #111; stroke-width: .22em; stroke-linejoin: round;
            paint-order: stroke; font-weight: 700; }
</style>
<main>
<h1>Image labels</h1>
"#;

fn write_report(
    output: &mut impl Write,
    observation: &Observation,
    png_base64: &str,
) -> std::io::Result<()> {
    let Observation { width, height, image_id, source, features } = observation;
    let (title, description) = if features.is_empty() {
        ("Source image", "The label server returned no features for this image.")
    } else {
        (
            "Image with numbered feature boxes",
            "Box numbers match the features listed below the image.",
        )
    };
    write!(output, "{HTML_START}")?;
    writeln!(
        output,
        r#"<figure>
<svg role="img" aria-labelledby="overlay-title overlay-desc" viewBox="0 0 {width} {height}">
<title id="overlay-title">{title}</title>
<desc id="overlay-desc">{description}</desc>
<image width="{width}" height="{height}" href="data:image/png;base64,{png_base64}"/>"#,
    )?;
    write_markers(output, observation)?;
    writeln!(
        output,
        "</svg>\n<figcaption>{width} × {height} pixels · <bdi>{}</bdi><br><code>{}</code></figcaption>\n</figure>",
        escape_html(source),
        escape_html(image_id),
    )?;
    writeln!(output, "<h2>Features</h2>")?;
    if features.is_empty() {
        writeln!(output, "<p>No features were labelled.</p>")?;
    } else {
        writeln!(output, "<ol>")?;
        for feature in features {
            let region = feature.region;
            writeln!(
                output,
                "<li><bdi>{}</bdi> · x {}, y {}, {} × {} pixels</li>",
                escape_html(&feature.label),
                region.x,
                region.y,
                region.width,
                region.height,
            )?;
        }
        writeln!(output, "</ol>")?;
    }
    writeln!(output, "</main>\n</html>")
}

fn write_markers(output: &mut impl Write, observation: &Observation) -> std::io::Result<()> {
    let width = f64::from(observation.width);
    let height = f64::from(observation.height);
    let font_size = (width / 32.0).min(height / 2.0);
    for (index, feature) in observation.features.iter().enumerate() {
        let region = feature.region;
        let marker_x = f64::from(region.x) + f64::from(region.width) / 2.0;
        let marker_y = f64::from(region.y) + f64::from(region.height) / 2.0;
        let marker_x = marker_x.clamp(font_size, width - font_size);
        let marker_y = marker_y.clamp(font_size, height - font_size);
        writeln!(output, "<g><title>{}</title>", escape_html(&feature.label))?;
        for class in ["outline", "edge"] {
            writeln!(
                output,
                r#"<rect class="{class}" x="{}" y="{}" width="{}" height="{}" vector-effect="non-scaling-stroke"/>"#,
                region.x, region.y, region.width, region.height,
            )?;
        }
        writeln!(
            output,
            r#"<text class="marker" x="{marker_x:.3}" y="{marker_y:.3}" font-size="{font_size:.3}" text-anchor="middle" dominant-baseline="central">{}</text></g>"#,
            index + 1,
        )?;
    }
    Ok(())
}

fn escape_html(value: &str) -> String {
    let mut escaped = String::new();
    for character in value.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            _ => escaped.push(character),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::jpeg::JpegEncoder;
    use ncm_server::vision::{Feature, PixelBox};
    use sha2::{Digest, Sha256};

    #[test]
    fn labels_endpoint_only_accepts_loopback_ip_origins() {
        assert_eq!(
            labels_endpoint("http://127.0.0.1:8080/"),
            Ok("http://127.0.0.1:8080/v1/images/labels".to_owned()),
        );
        assert_eq!(
            labels_endpoint("http://[::1]:8080"),
            Ok("http://[::1]:8080/v1/images/labels".to_owned()),
        );
        for rejected in [
            "https://127.0.0.1:8080",
            "http://localhost:8080",
            "http://127.0.0.1",
            "http://127.0.0.1:0",
            "http://192.0.2.1:8080",
            "http://[::ffff:127.0.0.1]:8080",
            "http://[::1%3]:8080",
            "http://user@127.0.0.1:8080",
            "http://127.0.0.1:8080/v1/images/labels",
            "http://127.0.0.1:8080?preview=true",
        ] {
            assert!(labels_endpoint(rejected).is_err(), "{rejected}");
        }
    }

    fn observation() -> Observation {
        Observation {
            image_id: format!("sha256:{}", "0".repeat(64)),
            width: 3,
            height: 2,
            source: "expert:local & vision".into(),
            features: vec![Feature {
                label: "<edge> & \"corner\"".into(),
                region: PixelBox { x: 2, y: 0, width: 1, height: 2 },
            }],
        }
    }

    #[test]
    fn oriented_source_retains_the_original_jpeg_digest() {
        let mut jpeg = Vec::new();
        JpegEncoder::new(&mut jpeg)
            .encode(&[255; 18], 2, 3, ExtendedColorType::Rgb8)
            .unwrap();
        // EXIF APP1 with a little-endian TIFF orientation short of six (90° clockwise).
        let orientation = [
            0xff, 0xe1, 0, 34, b'E', b'x', b'i', b'f', 0, 0, b'I', b'I', 42, 0, 8, 0, 0, 0,
            1, 0, 0x12, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ];
        drop(jpeg.splice(2..2, orientation));
        let (image, image_id) = decode_source(&image_data_url(&jpeg).unwrap()).unwrap();

        assert_eq!(image.dimensions(), (3, 2));
        assert_eq!(image_id, format!("sha256:{:x}", Sha256::digest(&jpeg)));
        let mut response = observation();
        assert!(validate_observation(&response, &image_id, (3, 2)).is_err());
        response.image_id = image_id.clone();
        assert!(validate_observation(&response, &image_id, (2, 3)).is_err());
        assert!(validate_observation(&response, &image_id, image.dimensions()).is_ok());
        response.features[0].region.width = 2;
        assert!(validate_observation(&response, &image_id, image.dimensions()).is_err());
    }

    #[test]
    fn report_escapes_labels_and_source_and_pairs_markers_with_list_items() {
        let mut rendered = Vec::new();
        write_report(&mut rendered, &observation(), "AAAA").unwrap();
        let html = String::from_utf8(rendered).unwrap();

        assert!(html.contains(r#"viewBox="0 0 3 2""#));
        assert!(html.contains(r#"href="data:image/png;base64,AAAA""#));
        assert!(html.contains(r#"x="2" y="0" width="1" height="2""#));
        assert!(html.contains(r#"dominant-baseline="central">1</text>"#));
        assert!(html.contains("<li><bdi>&lt;edge&gt; &amp; &quot;corner&quot;</bdi>"));
        assert!(html.contains("<bdi>expert:local &amp; vision</bdi>"));
        assert!(!html.contains("<edge>"));
    }

    #[test]
    fn save_report_does_not_replace_an_existing_file() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("report.html");
        let image = RgbImage::new(3, 2);
        let mut response = observation();
        response.features.clear();
        save_report(&output, &image, &response).unwrap();
        let original = std::fs::read_to_string(&output).unwrap();
        assert!(original.contains("No features were labelled."));
        assert!(original.contains("data:image/png;base64,iVBORw0KGgo"));
        assert!(save_report(&output, &image, &observation()).is_err());
        assert_eq!(std::fs::read_to_string(&output).unwrap(), original);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }
}
