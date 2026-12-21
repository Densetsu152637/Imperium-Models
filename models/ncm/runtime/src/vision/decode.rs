use std::io::Cursor;

use base64::{Engine, engine::general_purpose::STANDARD};
use image::codecs::{jpeg::JpegDecoder, png::PngDecoder};
use image::{DynamicImage, ImageDecoder, ImageError, ImageFormat, Limits, Rgb, RgbImage};
use sha2::{Digest, Sha256};

use super::{Decoded, MAX_BYTES, MAX_PIXELS, MAX_SIDE};

const PNG_PREFIX: &str = "data:image/png;base64,";
const JPEG_PREFIX: &str = "data:image/jpeg;base64,";
const MAX_ENCODED_BYTES: usize = MAX_BYTES.div_ceil(3) * 4;
const DECODER_WORKING_BYTES: u64 = 32 * 1024 * 1024;
const DIMENSIONS_ERROR: &str = "image dimensions exceed the supported limits";
const DATA_ERROR: &str = "image must contain valid base64 data";
const SIZE_ERROR: &str = "image file exceeds the byte limit";
const FORMAT_ERROR: &str = "image data does not match the declared format";

/// Decode a bounded inline PNG or JPEG into display-oriented RGB and hash the original file.
pub(crate) fn decode(data_url: &str) -> Result<Decoded, String> {
    let (format, encoded) = if let Some(encoded) = data_url.strip_prefix(PNG_PREFIX) {
        (ImageFormat::Png, encoded)
    } else if let Some(encoded) = data_url.strip_prefix(JPEG_PREFIX) {
        (ImageFormat::Jpeg, encoded)
    } else {
        return Err("image must be an inline base64 PNG or JPEG data URL".into());
    };

    let bytes = decode_bytes(encoded)?;
    if !image::guess_format(&bytes).is_ok_and(|actual| actual == format) {
        return Err(FORMAT_ERROR.into());
    }

    let rgb = match format {
        ImageFormat::Png => decode_png(&bytes),
        ImageFormat::Jpeg => decode_jpeg(&bytes),
        _ => return Err(FORMAT_ERROR.into()),
    }?;
    let image_id = format!("sha256:{:x}", Sha256::digest(&bytes));
    Ok(Decoded { rgb, image_id })
}

fn decode_bytes(encoded: &str) -> Result<Vec<u8>, String> {
    if encoded.len() > MAX_ENCODED_BYTES {
        return Err(SIZE_ERROR.into());
    }
    if encoded.is_empty() || !encoded.len().is_multiple_of(4) {
        return Err(DATA_ERROR.into());
    }
    let padding = if encoded.ends_with("==") {
        2
    } else {
        usize::from(encoded.ends_with('='))
    };
    let decoded_len = encoded.len() / 4 * 3 - padding;
    if decoded_len > MAX_BYTES {
        return Err(SIZE_ERROR.into());
    }

    let mut bytes = vec![0; decoded_len];
    let written = STANDARD
        .decode_slice(encoded, &mut bytes)
        .map_err(|_| DATA_ERROR.to_owned())?;
    bytes.truncate(written);
    Ok(bytes)
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage, String> {
    // PNG declares the canvas in its first chunk. Apply the pixel limit before read_info
    // initializes the decoder's buffers, and let the decoder validate the full header.
    let Some([width, height]) = bytes.get(16..24).map(|header| header.as_chunks::<4>().0)
    else {
        return Err("image could not be decoded".into());
    };
    validate_dimensions(u32::from_be_bytes(*width), u32::from_be_bytes(*height))?;

    let decoder =
        PngDecoder::with_limits(Cursor::new(bytes), decoder_limits()).map_err(decode_error)?;
    if decoder.is_apng().map_err(decode_error)? {
        return Err("animated PNG images are unsupported".into());
    }
    decode_pixels(decoder)
}

fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, String> {
    let mut decoder = JpegDecoder::new(Cursor::new(bytes)).map_err(decode_error)?;
    decoder.set_limits(decoder_limits()).map_err(decode_error)?;
    decode_pixels(decoder)
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), String> {
    if width == 0
        || height == 0
        || width > MAX_SIDE
        || height > MAX_SIDE
        || u64::from(width) * u64::from(height) > MAX_PIXELS
    {
        return Err(DIMENSIONS_ERROR.into());
    }
    Ok(())
}

fn decoder_limits() -> Limits {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(DECODER_WORKING_BYTES);
    limits
}

fn decode_pixels(mut decoder: impl ImageDecoder) -> Result<RgbImage, String> {
    let (width, height) = decoder.dimensions();
    validate_dimensions(width, height)?;
    let orientation = decoder.orientation().map_err(decode_error)?;
    let image = DynamicImage::from_decoder(decoder).map_err(decode_error)?;
    let mut oriented = DynamicImage::ImageRgb8(visible_rgb(image));
    oriented.apply_orientation(orientation);
    Ok(oriented.into_rgb8())
}

fn visible_rgb(image: DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.into_rgb8();
    }

    // Flatten transparency so stored colors behind transparent pixels cannot become labels.
    let rgba = image.into_rgba8();
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [red, green, blue, alpha] = rgba.get_pixel(x, y).0;
        let alpha = u16::from(alpha);
        Rgb([red, green, blue].map(|channel| {
            ((u16::from(channel) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
        }))
    })
}

fn decode_error(error: ImageError) -> String {
    match error {
        ImageError::Limits(limit) => match limit.kind() {
            image::error::LimitErrorKind::DimensionError => DIMENSIONS_ERROR.into(),
            _ => "image exceeds decoder resource limits".into(),
        },
        _ => "image could not be decoded".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::{jpeg::JpegEncoder, png::PngEncoder};
    use image::{ExtendedColorType, ImageEncoder};

    // Little-endian TIFF with a single IFD0 Orientation tag, value 6 (90° clockwise).
    const ROTATE_90: [u8; 26] = [
        0x49, 0x49, 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
    ];

    fn data_url(prefix: &str, bytes: &[u8]) -> String {
        format!("{prefix}{}", STANDARD.encode(bytes))
    }

    fn rejection(data_url: &str) -> String {
        decode(data_url).err().expect("image must be rejected")
    }

    fn png(width: u32, height: u32, pixels: &[u8], color: ExtendedColorType) -> Vec<u8> {
        let mut bytes = Vec::new();
        PngEncoder::new(&mut bytes)
            .write_image(pixels, width, height, color)
            .unwrap();
        bytes
    }

    fn png_chunk(chunk_type: &[u8; 4], contents: &[u8]) -> Vec<u8> {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(contents.len() as u32).to_be_bytes());
        chunk.extend_from_slice(chunk_type);
        chunk.extend_from_slice(contents);
        let mut crc = u32::MAX;
        for byte in &chunk[4..] {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                let low_bit = crc & 1;
                crc = (crc >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(low_bit));
            }
        }
        chunk.extend_from_slice(&(!crc).to_be_bytes());
        chunk
    }

    #[test]
    fn bounds_encoded_and_decoded_file_lengths() {
        let too_long = format!("{PNG_PREFIX}{}", "A".repeat(MAX_ENCODED_BYTES + 4));
        assert_eq!(rejection(&too_long), SIZE_ERROR);

        // MAX_BYTES + 1 has the same padded base64 length as MAX_BYTES.
        let too_many_bytes = data_url(PNG_PREFIX, &vec![0; MAX_BYTES + 1]);
        assert_eq!(rejection(&too_many_bytes), SIZE_ERROR);
        let at_limit = data_url(PNG_PREFIX, &vec![0; MAX_BYTES]);
        assert_eq!(rejection(&at_limit), FORMAT_ERROR);
    }

    #[test]
    fn bounds_png_side_and_canvas_before_reading_pixels() {
        for (width, height) in [(MAX_SIDE + 1, 1), (MAX_SIDE, MAX_SIDE / 2 + 1)] {
            let mut ihdr = Vec::new();
            ihdr.extend_from_slice(&width.to_be_bytes());
            ihdr.extend_from_slice(&height.to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
            let mut header = b"\x89PNG\r\n\x1a\n".to_vec();
            header.extend(png_chunk(b"IHDR", &ihdr));
            assert_eq!(rejection(&data_url(PNG_PREFIX, &header)), DIMENSIONS_ERROR);
        }
    }

    #[test]
    fn bounds_jpeg_dimensions_before_reading_pixels() {
        let width = MAX_SIDE + 1;
        let mut bytes = Vec::new();
        JpegEncoder::new(&mut bytes)
            .write_image(&vec![0; width as usize], width, 1, ExtendedColorType::L8)
            .unwrap();
        assert_eq!(rejection(&data_url(JPEG_PREFIX, &bytes)), DIMENSIONS_ERROR);
    }

    #[test]
    fn applies_jpeg_exif_orientation_and_identifies_original_bytes() {
        let pixels = [20, 40, 80, 120, 160, 240];
        let mut plain = Vec::new();
        JpegEncoder::new(&mut plain)
            .write_image(&pixels, 3, 2, ExtendedColorType::L8)
            .unwrap();

        let mut tagged = Vec::new();
        let mut encoder = JpegEncoder::new(&mut tagged);
        encoder.set_exif_metadata(ROTATE_90.to_vec()).unwrap();
        encoder
            .write_image(&pixels, 3, 2, ExtendedColorType::L8)
            .unwrap();

        let source = decode(&data_url(JPEG_PREFIX, &plain)).unwrap();
        let actual = decode(&data_url(JPEG_PREFIX, &tagged)).unwrap();
        assert_eq!(actual.rgb, image::imageops::rotate90(&source.rgb));
        assert_eq!(actual.rgb.dimensions(), (2, 3));
        assert_eq!(
            actual.image_id,
            format!("sha256:{:x}", Sha256::digest(&tagged))
        );
        assert_ne!(actual.image_id, source.image_id);
    }

    #[test]
    fn applies_png_exif_and_flattens_transparent_pixels() {
        let mut bytes = Vec::new();
        let mut encoder = PngEncoder::new(&mut bytes);
        encoder.set_exif_metadata(ROTATE_90.to_vec()).unwrap();
        encoder
            .write_image(&[20, 0, 0, 255, 0, 5, 0, 0], 2, 1, ExtendedColorType::Rgba8)
            .unwrap();
        let image = decode(&data_url(PNG_PREFIX, &bytes)).unwrap();
        assert_eq!(image.rgb.dimensions(), (1, 2));
        assert_eq!(image.rgb.get_pixel(0, 0).0, [20, 0, 0]);
        assert_eq!(image.rgb.get_pixel(0, 1).0, [255; 3]);
    }

    #[test]
    fn rejects_apng_and_misreported_content_type() {
        let mut bytes = png(1, 1, &[10, 20, 30], ExtendedColorType::Rgb8);
        assert_eq!(rejection(&data_url(JPEG_PREFIX, &bytes)), FORMAT_ERROR);

        let mut controls = png_chunk(b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]);
        let mut frame = [0; 26];
        frame[7] = 1; // Width.
        frame[11] = 1; // Height.
        controls.extend(png_chunk(b"fcTL", &frame));
        bytes.splice(33..33, controls); // After the signature and IHDR chunk.
        assert_eq!(
            rejection(&data_url(PNG_PREFIX, &bytes)),
            "animated PNG images are unsupported"
        );
    }

    #[test]
    fn rejects_noninline_and_malformed_data() {
        assert_eq!(
            rejection("https://example.test/image.png"),
            "image must be an inline base64 PNG or JPEG data URL"
        );
        assert_eq!(rejection("data:image/png;base64,abcd!@#$"), DATA_ERROR);
    }
}
