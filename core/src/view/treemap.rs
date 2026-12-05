//! The squarified layout of a treemap, by Bruls, Huizing and van Wijk:
//! rectangles that tile an area, each as large as its size. Each row of
//! rectangles goes along the shorter side of the room left. A rectangle joins
//! the row while it makes the row's worst aspect ratio no worse.

/// A rectangle of the squarified layout, in the units of the area that it
/// tiles, from the area's top left corner.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rectangle {
    /// Its left edge.
    pub x: f64,
    /// Its top edge.
    pub y: f64,
    /// Its width.
    pub width: f64,
    /// Its height.
    pub height: f64,
}

/// Lays out one rectangle for each of `sizes`, in their order, that together
/// tile an area of `width` by `height`. Each rectangle's area follows its
/// size. A size of 0 gets an empty rectangle at the corner, and so does every
/// size when the area is empty.
pub fn lay_out_squarified(sizes: &[u64], width: f64, height: f64) -> Vec<Rectangle> {
    let mut out = vec![Rectangle::default(); sizes.len()];
    let total: f64 = sizes.iter().map(|&size| size as f64).sum();
    if total <= 0.0 || width <= 0.0 || height <= 0.0 {
        return out;
    }
    let mut order: Vec<usize> = (0..sizes.len()).filter(|&i| sizes[i] > 0).collect();
    order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]));
    // The room left.
    let (mut x, mut y) = (0.0f64, 0.0f64);
    let (mut width, mut height) = (width, height);
    let scale = width * height / total;
    // A row's worst ratio of length to thickness, along a side of the room.
    let worst = |row: &[usize], sum: f64, side: f64| {
        let thickness = sum / side;
        row.iter()
            .map(|&i| {
                let length = sizes[i] as f64 * scale / thickness;
                (thickness / length).max(length / thickness)
            })
            .fold(0.0, f64::max)
    };
    let mut i = 0;
    while i < order.len() {
        let side = width.min(height);
        let (mut j, mut sum, mut best) = (i, 0.0, f64::INFINITY);
        while j < order.len() {
            let more = sum + sizes[order[j]] as f64 * scale;
            let ratio = worst(&order[i..=j], more, side);
            if ratio > best {
                break;
            }
            (best, sum, j) = (ratio, more, j + 1);
        }
        let thickness = sum / side;
        let mut along = 0.0;
        for &k in &order[i..j] {
            let length = sizes[k] as f64 * scale / thickness;
            out[k] = if width >= height {
                Rectangle {
                    x,
                    y: y + along,
                    width: thickness,
                    height: length,
                }
            } else {
                Rectangle {
                    x: x + along,
                    y,
                    width: length,
                    height: thickness,
                }
            };
            along += length;
        }
        if width >= height {
            x += thickness;
            width -= thickness;
        } else {
            y += thickness;
            height -= thickness;
        }
        i = j;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rectangles_tile_the_area_by_their_sizes() {
        // A linear congruential generator: Knuth's MMIX constants.
        let mut seed = 0x5eed_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 33
        };
        // The error that the sums of floating-point areas may build up.
        let tolerance = 1e-6;
        for _ in 0..500 {
            let (width, height) = (1.0 + (next() % 1000) as f64, 1.0 + (next() % 600) as f64);
            let sizes: Vec<u64> = (0..1 + next() % 14)
                .map(|_| if next() % 5 == 0 { 0 } else { next() % 100_000 })
                .collect();
            let total: u64 = sizes.iter().sum();
            let rects = lay_out_squarified(&sizes, width, height);
            assert_eq!(rects.len(), sizes.len());
            for (size, rect) in sizes.iter().zip(&rects) {
                let area = rect.width * rect.height;
                let wanted = match total {
                    0 => 0.0,
                    _ => *size as f64 / total as f64 * width * height,
                };
                assert!((area - wanted).abs() <= tolerance * width * height);
                assert!(rect.x >= -tolerance && rect.y >= -tolerance);
                assert!(rect.x + rect.width <= width * (1.0 + tolerance));
                assert!(rect.y + rect.height <= height * (1.0 + tolerance));
            }
            // no two rectangles overlap
            for (i, a) in rects.iter().enumerate() {
                for b in &rects[i + 1..] {
                    let across = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
                    let down = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
                    assert!(across <= tolerance * width || down <= tolerance * height);
                }
            }
        }
        assert_eq!(
            lay_out_squarified(&[5, 5], 0.0, 10.0),
            [Rectangle::default(); 2]
        );
    }
}
