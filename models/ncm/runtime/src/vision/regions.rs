//! Pixel geometry for contrasting, four-connected foreground components.

use std::cmp::Reverse;
use std::collections::VecDeque;

use image::RgbImage;

use super::{MAX_FEATURES, MAX_PIXELS, MAX_SIDE, PixelBox};

const CONTRAST_THRESHOLD: u8 = 40;
const MIN_REGION_PIXELS: u32 = 9;

/// A connected component measured on the original pixel grid.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) bounds: PixelBox,
    /// Mean RGB of the component pixels.
    pub(crate) color: [u8; 3],
    pub(crate) area: u32,
    /// Number of exposed unit edges, including hole and image frame edges.
    pub(crate) perimeter: u32,
    pub(crate) touches_border: bool,
    /// Number of bounding-box corners occupied by the component.
    pub(crate) corners_filled: u8,
    /// The unclipped pixels match a centered disk on the source grid.
    pub(crate) disk_outline: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum PixelState {
    Background,
    Foreground,
    Queued,
}

/// Return the largest foreground components where the frame supports a common background color.
pub(crate) fn regions(rgb: &RgbImage) -> Vec<Region> {
    let (width, height) = rgb.dimensions();
    if width < 2
        || height < 2
        || width > MAX_SIDE
        || height > MAX_SIDE
        || u64::from(width) * u64::from(height) > MAX_PIXELS
    {
        return Vec::new();
    }

    let Some(background) = background_color(rgb) else {
        return Vec::new();
    };
    let states = rgb
        .pixels()
        .map(|pixel| {
            if contrasts(pixel.0, background) {
                PixelState::Foreground
            } else {
                PixelState::Background
            }
        })
        .collect();

    let mut traversal = Traversal {
        states,
        queue: VecDeque::new(),
        row_spans: vec![RowSpan::EMPTY; height as usize],
    };
    let mut candidates = Vec::with_capacity(MAX_FEATURES);
    for index in 0..width * height {
        if traversal.states[index as usize] == PixelState::Foreground {
            let region = traversal.measure_component(rgb, index);
            if region.area >= MIN_REGION_PIXELS {
                retain_candidate(&mut candidates, region);
            }
        }
    }
    candidates
}

fn frame_pixels(rgb: &RgbImage) -> impl Iterator<Item = [u8; 3]> + '_ {
    let last_x = rgb.width() - 1;
    let last_y = rgb.height() - 1;
    (0..=last_x)
        .flat_map(move |x| [(x, 0), (x, last_y)])
        .chain((1..last_y).flat_map(move |y| [(0, y), (last_x, y)]))
        .map(|(x, y)| rgb.get_pixel(x, y).0)
}

fn background_color(rgb: &RgbImage) -> Option<[u8; 3]> {
    let mut histograms = [[0_u32; 256]; 3];
    let mut sample_count = 0;
    for pixel in frame_pixels(rgb) {
        sample_count += 1;
        for (histogram, channel) in histograms.iter_mut().zip(pixel) {
            histogram[usize::from(channel)] += 1;
        }
    }

    let color = histograms.map(|histogram| {
        let mut cumulative = 0;
        histogram
            .iter()
            .position(|frequency| {
                cumulative += frequency;
                cumulative > sample_count / 2
            })
            .expect("nonempty frame histogram has a median") as u8
    });

    // Independent channel medians may invent a color on a varied frame. Require a majority
    // of actual frame pixels to be similar to the estimate before segmenting the image.
    let agreeing = frame_pixels(rgb).filter(|&pixel| !contrasts(pixel, color)).count();
    (agreeing > sample_count as usize / 2).then_some(color)
}

fn contrasts(pixel: [u8; 3], background: [u8; 3]) -> bool {
    pixel.into_iter().zip(background).any(|(channel, reference)| {
        channel.abs_diff(reference) >= CONTRAST_THRESHOLD
    })
}

struct Traversal {
    states: Vec<PixelState>,
    queue: VecDeque<u32>,
    row_spans: Vec<RowSpan>,
}

impl Traversal {
    fn measure_component(&mut self, rgb: &RgbImage, start: u32) -> Region {
        let (width, height) = rgb.dimensions();
        let mut measurement = Measurement::new(start % width, start / width);
        self.enqueue(start);
        while let Some(index) = self.queue.pop_front() {
            let x = index % width;
            let y = index / width;
            self.row_spans[y as usize].include(x);
            measurement.include(x, y, rgb.get_pixel(x, y).0);

            let left = x == 0;
            let right = x + 1 == width;
            let top = y == 0;
            let bottom = y + 1 == height;
            measurement.touches_border |= left || right || top || bottom;
            measurement.perimeter += u32::from(left || self.enqueue(index - 1))
                + u32::from(right || self.enqueue(index + 1))
                + u32::from(top || self.enqueue(index - width))
                + u32::from(bottom || self.enqueue(index + width));
        }
        measurement.finish(&mut self.row_spans)
    }

    /// Mark a neighbor before queuing to cap queue storage at one entry per pixel.
    /// Return whether the neighbor exposes a perimeter edge.
    fn enqueue(&mut self, index: u32) -> bool {
        let state = &mut self.states[index as usize];
        match *state {
            PixelState::Background => true,
            PixelState::Foreground => {
                *state = PixelState::Queued;
                self.queue.push_back(index);
                false
            }
            PixelState::Queued => false,
        }
    }
}

#[derive(Clone, Copy)]
struct RowSpan {
    left: u32,
    right: u32,
}

impl RowSpan {
    const EMPTY: Self = Self { left: u32::MAX, right: 0 };

    fn include(&mut self, x: u32) {
        self.left = self.left.min(x);
        self.right = self.right.max(x);
    }

    fn width(self) -> u32 {
        self.right - self.left + 1
    }
}

struct Measurement {
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
    channel_sums: [u32; 3],
    area: u32,
    perimeter: u32,
    touches_border: bool,
}

impl Measurement {
    fn new(x: u32, y: u32) -> Self {
        Self {
            left: x,
            right: x,
            top: y,
            bottom: y,
            channel_sums: [0; 3],
            area: 0,
            perimeter: 0,
            touches_border: false,
        }
    }

    fn include(&mut self, x: u32, y: u32, color: [u8; 3]) {
        self.left = self.left.min(x);
        self.right = self.right.max(x);
        self.top = self.top.min(y);
        self.bottom = self.bottom.max(y);

        // The image pixel cap keeps every channel sum and edge count within u32.
        for (sum, channel) in self.channel_sums.iter_mut().zip(color) {
            *sum += u32::from(channel);
        }
        self.area += 1;
    }

    fn finish(self, row_spans: &mut [RowSpan]) -> Region {
        let bounds = PixelBox {
            x: self.left,
            y: self.top,
            width: self.right - self.left + 1,
            height: self.bottom - self.top + 1,
        };
        // Connectivity guarantees every row between the component's extremes is occupied.
        let spans = &mut row_spans[self.top as usize..=self.bottom as usize];
        let top = spans[0];
        let bottom = spans[spans.len() - 1];
        let corners_filled = u8::from(top.left == self.left)
            + u8::from(top.right == self.right)
            + u8::from(bottom.left == self.left)
            + u8::from(bottom.right == self.right);
        let disk_outline = !self.touches_border && matches_disk(bounds, spans, self.area);
        spans.fill(RowSpan::EMPTY);
        Region {
            bounds,
            color: self.channel_sums.map(|sum| (sum / self.area) as u8),
            area: self.area,
            perimeter: self.perimeter,
            touches_border: self.touches_border,
            corners_filled,
            disk_outline,
        }
    }
}

fn matches_disk(bounds: PixelBox, spans: &[RowSpan], area: u32) -> bool {
    // A disk cannot have gaps within a row. Inspect only its row extrema, so even
    // nested or elongated components cost at most one extra scan of each occupied row.
    if area < MIN_REGION_PIXELS || spans.iter().map(|span| span.width()).sum::<u32>() != area {
        return false;
    }

    // Double coordinates to represent half-pixel centers exactly. A centered disk
    // has some radius separating all occupied centers from all unoccupied centers.
    let center_x = bounds.width as i32 - 1;
    let center_y = bounds.height as i32 - 1;
    let mut nearest_outside = (center_y + 2).pow(2) + (center_x % 2).pow(2);
    let mut farthest_inside = 0;
    for (row, span) in spans.iter().enumerate() {
        let y_squared = (2 * row as i32 - center_y).pow(2);
        let left = 2 * (span.left - bounds.x) as i32 - center_x;
        let right = 2 * (span.right - bounds.x) as i32 - center_x;
        farthest_inside = farthest_inside.max(y_squared + left.pow(2).max(right.pow(2)));
        nearest_outside =
            nearest_outside.min(y_squared + (left - 2).pow(2).min((right + 2).pow(2)));
    }
    farthest_inside < nearest_outside
}

fn rank(region: &Region) -> (Reverse<u32>, u32, u32) {
    (Reverse(region.area), region.bounds.y, region.bounds.x)
}

fn retain_candidate(candidates: &mut Vec<Region>, region: Region) {
    let rank_to_insert = rank(&region);
    let position = candidates.partition_point(|existing| rank(existing) <= rank_to_insert);
    if position == MAX_FEATURES {
        return;
    }
    if candidates.len() == MAX_FEATURES {
        candidates.pop();
    }
    candidates.insert(position, region);
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    const BACKGROUND: Rgb<u8> = Rgb([240, 240, 240]);
    const RED: Rgb<u8> = Rgb([208, 16, 32]);
    const BLUE: Rgb<u8> = Rgb([24, 48, 208]);

    fn fill(rgb: &mut RgbImage, bounds: PixelBox, color: Rgb<u8>) {
        for y in bounds.y..bounds.y + bounds.height {
            for x in bounds.x..bounds.x + bounds.width {
                rgb.put_pixel(x, y, color);
            }
        }
    }

    #[test]
    fn leaves_blank_and_speckled_backgrounds_empty() {
        let mut image = RgbImage::from_pixel(32, 24, BACKGROUND);
        assert!(regions(&image).is_empty());

        for y in 1..23 {
            for x in 1..31 {
                if (x + y) % 2 == 0 {
                    image.put_pixel(x, y, RED);
                }
            }
        }
        assert!(regions(&image).is_empty());
    }

    #[test]
    fn rejects_an_ambiguous_frame_background() {
        let image = RgbImage::from_fn(32, 24, |x, _| {
            if x < 16 { BACKGROUND } else { Rgb([32, 32, 32]) }
        });
        assert!(regions(&image).is_empty());
    }

    #[test]
    fn finds_clipped_and_interior_regions_in_source_pixels() {
        let mut image = RgbImage::from_pixel(32, 24, BACKGROUND);
        let clipped = PixelBox { x: 29, y: 0, width: 3, height: 4 };
        let interior = PixelBox { x: 12, y: 5, width: 6, height: 4 };
        fill(&mut image, clipped, BLUE);
        fill(&mut image, interior, RED);

        assert_eq!(
            regions(&image),
            [
                Region {
                    bounds: interior,
                    color: RED.0,
                    area: 24,
                    perimeter: 20,
                    touches_border: false,
                    corners_filled: 4,
                    disk_outline: false,
                },
                Region {
                    bounds: clipped,
                    color: BLUE.0,
                    area: 12,
                    perimeter: 14,
                    touches_border: true,
                    corners_filled: 4,
                    disk_outline: false,
                },
            ]
        );
    }

    #[test]
    fn counts_hole_edges_and_keeps_diagonal_contacts_separate() {
        let mut image = RgbImage::from_pixel(24, 24, BACKGROUND);
        let ring = PixelBox { x: 2, y: 2, width: 5, height: 5 };
        fill(&mut image, ring, RED);
        fill(&mut image, PixelBox { x: 3, y: 3, width: 3, height: 3 }, BACKGROUND);
        for index in 7..12 {
            image.put_pixel(index, 7, BLUE);
            image.put_pixel(9, index, BLUE);
        }

        let detected = regions(&image);
        assert_eq!(detected.len(), 2);
        assert_eq!(detected[0].bounds, ring);
        assert_eq!(detected[0].area, 16);
        assert_eq!(detected[0].perimeter, 32);
        assert!(!detected[0].disk_outline);
        assert_eq!(detected[1].bounds, PixelBox { x: 7, y: 7, width: 5, height: 5 });
        assert_eq!(detected[1].area, 9);
        assert_eq!(detected[1].perimeter, 20);
        assert_eq!(detected[1].corners_filled, 2);
    }

    #[test]
    fn separates_centered_disk_from_octagon_with_the_same_bounds() {
        let mut image = RgbImage::from_pixel(64, 28, BACKGROUND);
        for y in 0_i32..21 {
            for x in 0_i32..21 {
                if (x - 10).pow(2) + (y - 10).pow(2) <= 100 {
                    image.put_pixel((x + 3) as u32, (y + 3) as u32, RED);
                }
                if x.min(20 - x) + y.min(20 - y) >= 7 {
                    image.put_pixel((x + 34) as u32, (y + 3) as u32, BLUE);
                }
            }
        }

        let detected = regions(&image);
        assert_eq!(detected.len(), 2);
        assert_eq!(detected[0].bounds, PixelBox { x: 34, y: 3, width: 21, height: 21 });
        assert_eq!(detected[1].bounds, PixelBox { x: 3, y: 3, width: 21, height: 21 });
        assert!(!detected[0].disk_outline);
        assert!(detected[1].disk_outline);
    }

    #[test]
    fn keeps_larger_candidates_with_stable_ties_on_a_crowded_image() {
        let mut image = RgbImage::from_pixel(64, 64, BACKGROUND);
        for index in 0..MAX_FEATURES as u32 + 3 {
            let x = 2 + (index % 8) * 5;
            let y = 2 + (index / 8) * 5;
            fill(&mut image, PixelBox { x, y, width: 3, height: 3 }, RED);
        }

        let largest = PixelBox { x: 55, y: 55, width: 4, height: 4 };
        fill(&mut image, largest, BLUE);

        let detected = regions(&image);
        assert_eq!(detected.len(), MAX_FEATURES);
        assert_eq!(detected[0].bounds, largest);
        assert_eq!(detected[1].bounds, PixelBox { x: 2, y: 2, width: 3, height: 3 });
        assert_eq!(detected[31].bounds, PixelBox { x: 32, y: 17, width: 3, height: 3 });
    }
}
