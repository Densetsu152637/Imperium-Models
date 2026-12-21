//! Shape heuristics for the measured silhouette of a connected pixel region.

use std::f64::consts::FRAC_PI_4;

use super::regions::Region;

const MIN_BOX_SIDE: u32 = 3;
const MIN_DISK_SIDE: u32 = 12;

/// Name a well-supported geometric silhouette, or use "region" when it is ambiguous.
pub(crate) fn shape(region: &Region) -> &'static str {
    let width = region.bounds.width;
    let height = region.bounds.height;
    let shorter = width.min(height);
    let longer = width.max(height);

    if region.touches_border || shorter < MIN_BOX_SIDE {
        return "region";
    }

    // For a connected component, extra grid edges above this minimum reveal
    // features such as holes or nonmonotone scanlines.
    let box_perimeter = 2 * (u64::from(width) + u64::from(height));
    if u64::from(region.perimeter) != box_perimeter {
        return "region";
    }

    let box_area = u64::from(width) * u64::from(height);
    if u64::from(region.area) == box_area && region.corners_filled == 4 {
        return if width == height { "square" } else { "rectangle" };
    }

    // The summary can fit a disk even when the actual contour is polygonal.
    let has_disk_contour = region.disk_outline && region.corners_filled == 0;
    if has_disk_contour && disk_like(shorter, longer, region.area) {
        return "circle";
    }

    "region"
}

fn disk_like(shorter: u32, longer: u32, area: u32) -> bool {
    // Permit up to 5% aspect mismatch for axis extents at different pixel phases.
    if shorter < MIN_DISK_SIDE || longer - shorter > shorter / 20 {
        return false;
    }

    // Extreme pixel centers span one pixel less than the box. Allow that
    // diameter shift and a small tolerance for the rasterized boundary.
    let diameter = (f64::from(shorter) + f64::from(longer)) / 2.0;
    let min_area = 0.98 * FRAC_PI_4 * (diameter - 1.0).powi(2);
    let max_area = 1.03 * FRAC_PI_4 * diameter.powi(2);
    (min_area..=max_area).contains(&f64::from(area))
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::super::PixelBox;
    use super::super::regions::regions;
    use super::*;

    fn component(size: (u32, u32), area: u32, perimeter: u32, corners_filled: u8) -> Region {
        Region {
            bounds: PixelBox { x: 3, y: 4, width: size.0, height: size.1 },
            color: [255, 0, 0],
            area,
            perimeter,
            touches_border: false,
            corners_filled,
            disk_outline: false,
        }
    }

    fn centered_silhouette(filled: impl Fn(u32, u32) -> bool) -> Region {
        let rgb = RgbImage::from_fn(41, 41, |x, y| {
            if filled(x.abs_diff(20), y.abs_diff(20)) { Rgb([255, 0, 0]) } else { Rgb([255; 3]) }
        });
        let mut components = regions(&rgb).into_iter();
        let component = components.next().expect("fixture must contain a foreground region");
        assert!(components.next().is_none(), "fixture must contain exactly one component");
        component
    }

    #[test]
    fn names_filled_boxes() {
        assert_eq!(shape(&component((12, 12), 144, 48, 4)), "square");
        assert_eq!(shape(&component((13, 12), 156, 50, 4)), "rectangle");
    }

    #[test]
    fn recognizes_a_rasterized_disk() {
        let disk = centered_silhouette(|x, y| x * x + y * y <= 100);
        assert_eq!(disk.area, 317);
        assert_eq!(shape(&disk), "circle");
    }

    #[test]
    fn an_octagon_with_disk_like_area_keeps_the_generic_label() {
        let octagon = centered_silhouette(|x, y| x <= 10 && y <= 10 && x + y <= 13);
        assert_eq!(octagon.area, 329);
        assert_eq!(octagon.perimeter, 84);
        assert_eq!(octagon.corners_filled, 0);
        assert_eq!(shape(&octagon), "region");
    }

    #[test]
    fn leaves_ambiguous_silhouettes_as_regions() {
        // A diamond, a right triangle, and a square with a square hole.
        assert_eq!(shape(&component((21, 21), 221, 84, 0)), "region");
        assert_eq!(shape(&component((20, 20), 210, 80, 3)), "region");
        assert_eq!(shape(&component((20, 20), 384, 96, 4)), "region");
        assert_eq!(shape(&component((20, 1), 20, 42, 4)), "region");
    }

    #[test]
    fn a_frame_edge_removes_shape_confidence() {
        let mut clipped = component((12, 12), 144, 48, 4);
        clipped.bounds.x = 0;
        clipped.touches_border = true;
        assert_eq!(shape(&clipped), "region");
    }
}
