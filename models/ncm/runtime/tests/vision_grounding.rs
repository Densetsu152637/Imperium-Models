//! Synthetic pixel fixtures for the public CPU observation path.

use base64::{Engine, engine::general_purpose::STANDARD};
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder, Rgb, RgbImage, imageops};
use ncm_server::vision::{Observation, PixelBox, VisionConfig, observe};
use tokio::sync::Mutex;

const WIDTH: u32 = 96;
const HEIGHT: u32 = 72;
const BACKGROUND: Rgb<u8> = Rgb([246, 246, 246]);
const RED: Rgb<u8> = Rgb([255, 0, 0]);
const GREEN: Rgb<u8> = Rgb([0, 255, 0]);
const BLUE: Rgb<u8> = Rgb([0, 0, 255]);
const EXACT_OVERLAP: f64 = 1.0;

// The observation path has a process-wide capacity limit. Keep parallel cases
// from competing for that capacity within this test binary.
static OBSERVATION_LOCK: Mutex<()> = Mutex::const_new(());

// Little-endian TIFF IFD0 containing only EXIF orientation 6 (90° clockwise).
const ROTATE_90: [u8; 26] = [
    0x49, 0x49, 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
];

#[tokio::test]
async fn swapping_input_images_swaps_labels_and_boxes() {
    let red = pixel_box(11, 9, 22, 22);
    let blue = pixel_box(47, 40, 30, 16);
    let red_image = scene(&[(red, RED)]);
    let blue_image = scene(&[(blue, BLUE)]);

    let first = observe_png(&red_image, None).await;
    let second = observe_png(&blue_image, None).await;
    let repeated = observe_png(&red_image, None).await;

    assert_features(&first, &[("red square", red)]);
    assert_features(&second, &[("blue rectangle", blue)]);
    assert_ne!(first.image_id, second.image_id);
    assert_eq!(repeated, first);
}

#[tokio::test]
async fn moving_a_region_changes_its_box_and_preserves_its_label() {
    let start = pixel_box(10, 9, 30, 16);
    let end = pixel_box(50, 43, 30, 16);
    let start_observation = observe_png(&scene(&[(start, GREEN)]), None).await;
    let end_observation = observe_png(&scene(&[(end, GREEN)]), None).await;

    assert_features(&start_observation, &[("green rectangle", start)]);
    assert_features(&end_observation, &[("green rectangle", end)]);
}

#[tokio::test]
async fn swapping_colors_reassigns_labels_to_the_same_boxes() {
    let left = pixel_box(11, 19, 22, 22);
    let right = pixel_box(55, 19, 22, 22);
    let original = observe_png(&scene(&[(left, RED), (right, BLUE)]), None).await;
    let swapped = observe_png(&scene(&[(left, BLUE), (right, RED)]), None).await;

    assert_features(&original, &[("red square", left), ("blue square", right)]);
    assert_features(&swapped, &[("blue square", left), ("red square", right)]);
}

#[tokio::test]
async fn uniform_images_abstain_at_different_colors() {
    for fill in [BACKGROUND, BLUE, Rgb([0, 0, 0])] {
        let blank = RgbImage::from_pixel(WIDTH, HEIGHT, fill);
        let observation = observe_png(&blank, None).await;

        assert_features(&observation, &[]);
    }
}

#[tokio::test]
async fn cropped_features_use_visible_bounds_and_generic_shape() {
    let red = pixel_box(8, 8, 32, 20);
    let blue = pixel_box(56, 44, 32, 20);
    let original = scene(&[(red, RED), (blue, BLUE)]);
    let cropped = imageops::crop_imm(&original, 16, 12, 64, 44).to_image();
    let observation = observe_png(&cropped, None).await;

    let visible_red = pixel_box(0, 0, 24, 16);
    let visible_blue = pixel_box(40, 32, 24, 12);
    assert_features(&observation, &[("red region", visible_red), ("blue region", visible_blue)]);
}

#[tokio::test]
async fn exif_orientation_rotates_the_canvas_and_feature_coordinates() {
    let raw = pixel_box(12, 17, 30, 16);
    let pixels = scene(&[(raw, BLUE)]);
    let plain = observe_png(&pixels, None).await;
    let rotated = observe_png(&pixels, Some(&ROTATE_90)).await;

    assert_eq!((plain.width, plain.height), (96, 72));
    assert_eq!((rotated.width, rotated.height), (72, 96));
    assert_ne!(plain.image_id, rotated.image_id);
    assert_features(&plain, &[("blue rectangle", raw)]);
    assert_features(&rotated, &[("blue rectangle", pixel_box(39, 12, 16, 30))]);
}

#[tokio::test]
async fn faint_texture_and_isolated_bright_pixels_add_no_false_positives() {
    let mut noisy = RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
        let shade = if (x + y).is_multiple_of(2) { 240 } else { 246 };
        Rgb([shade; 3])
    });
    noisy.put_pixel(4, 5, RED);
    noisy.put_pixel(45, 9, BLUE);
    noisy.put_pixel(93, 68, GREEN);

    let noise_only = observe_png(&noisy, None).await;
    assert_features(&noise_only, &[]);

    let square = pixel_box(30, 26, 22, 22);
    paint(&mut noisy, square, GREEN);
    let foreground = observe_png(&noisy, None).await;
    assert_features(&foreground, &[("green square", square)]);
}

async fn observe_png(image: &RgbImage, exif: Option<&[u8]>) -> Observation {
    let mut bytes = Vec::new();
    let mut encoder = PngEncoder::new(&mut bytes);
    if let Some(exif) = exif {
        encoder.set_exif_metadata(exif.to_vec()).expect("attach fixture EXIF");
    }
    encoder
        .write_image(image.as_raw(), image.width(), image.height(), ExtendedColorType::Rgb8)
        .expect("encode PNG fixture");

    let config = VisionConfig::new(true, None, None).expect("configure CPU vision");
    let data_url = format!("data:image/png;base64,{}", STANDARD.encode(bytes));
    let _guard = OBSERVATION_LOCK.lock().await;
    let observation = observe(&config, data_url).await.expect("observe PNG fixture");
    observation.validate().expect("validate observation");
    assert_eq!(observation.source, "components-v1");
    observation
}

fn scene(regions: &[(PixelBox, Rgb<u8>)]) -> RgbImage {
    let mut image = RgbImage::from_pixel(WIDTH, HEIGHT, BACKGROUND);
    for &(region, color) in regions {
        paint(&mut image, region, color);
    }
    image
}

fn paint(image: &mut RgbImage, region: PixelBox, color: Rgb<u8>) {
    for y in region.y..region.y + region.height {
        for x in region.x..region.x + region.width {
            image.put_pixel(x, y, color);
        }
    }
}

fn pixel_box(x: u32, y: u32, width: u32, height: u32) -> PixelBox {
    PixelBox { x, y, width, height }
}

fn assert_features(observation: &Observation, expected: &[(&str, PixelBox)]) {
    assert_eq!(observation.features.len(), expected.len(), "{observation:?}");

    let mut unmatched = observation.features.iter().collect::<Vec<_>>();
    for &(label, region) in expected {
        let matching_index = unmatched.iter().position(|feature| {
            feature.label == label
                && intersection_over_union(feature.region, region) >= EXACT_OVERLAP
        });
        let index = matching_index.unwrap_or_else(|| {
            panic!("expected {label:?} at {region:?}, observed {:?}", observation.features)
        });
        unmatched.swap_remove(index);
    }
}

fn intersection_over_union(actual: PixelBox, expected: PixelBox) -> f64 {
    let left = actual.x.max(expected.x);
    let top = actual.y.max(expected.y);
    let right = (actual.x + actual.width).min(expected.x + expected.width);
    let bottom = (actual.y + actual.height).min(expected.y + expected.height);
    let intersection = right.saturating_sub(left) * bottom.saturating_sub(top);
    let union = actual.width * actual.height + expected.width * expected.height - intersection;

    f64::from(intersection) / f64::from(union)
}
