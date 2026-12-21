/// Returns a conservative basic color name for an RGB sample.
pub(crate) fn color_name(rgb: [u8; 3]) -> &'static str {
    let [red, green, blue] = rgb.map(|channel| f32::from(channel) / 255.0);
    let maximum = red.max(green).max(blue);
    let minimum = red.min(green).min(blue);
    let chroma = maximum - minimum;
    let saturation = if maximum == 0.0 { 0.0 } else { chroma / maximum };

    if maximum <= 0.14 {
        return "black";
    }
    if saturation < 0.20 {
        return if maximum >= 0.88 { "white" } else { "gray" };
    }

    let hue = if chroma == 0.0 {
        0.0
    } else if maximum == red {
        60.0 * ((green - blue) / chroma).rem_euclid(6.0)
    } else if maximum == green {
        60.0 * ((blue - red) / chroma + 2.0)
    } else {
        60.0 * ((red - green) / chroma + 4.0)
    };

    if (15.0..45.0).contains(&hue) && maximum < 0.65 {
        "brown"
    } else if hue < 15.0 || hue >= 345.0 {
        "red"
    } else if hue < 40.0 {
        "orange"
    } else if hue < 70.0 {
        "yellow"
    } else if hue < 160.0 {
        "green"
    } else if hue < 200.0 {
        "cyan"
    } else if hue < 255.0 {
        "blue"
    } else if hue < 285.0 {
        "purple"
    } else {
        "magenta"
    }
}

#[cfg(test)]
mod tests {
    use super::color_name;

    #[test]
    fn names_common_saturated_colors() {
        let cases = [
            ([255, 0, 0], "red"),
            ([255, 96, 0], "orange"),
            ([255, 255, 0], "yellow"),
            ([0, 255, 0], "green"),
            ([0, 255, 255], "cyan"),
            ([0, 0, 255], "blue"),
            ([128, 0, 255], "purple"),
            ([255, 0, 255], "magenta"),
            ([128, 72, 32], "brown"),
        ];

        for (rgb, expected) in cases {
            assert_eq!(color_name(rgb), expected, "RGB sample {rgb:?}");
        }
    }

    #[test]
    fn names_neutrals_by_brightness() {
        let cases = [
            ([0, 0, 0], "black"),
            ([96, 96, 96], "gray"),
            ([255, 255, 255], "white"),
        ];

        for (rgb, expected) in cases {
            assert_eq!(color_name(rgb), expected, "RGB sample {rgb:?}");
        }
    }
}
