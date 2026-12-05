//! Alpha matte operations for image outputs.
//!
//! Blends edited RGB or straight-alpha RGBA pixels back toward an opaque RGB
//! original using an 8-bit mask, and removes flat chroma-key backgrounds by
//! estimating the key color and border noise distribution.

use core::ffi::c_int;

/// Channels in an 8-bit RGB pixel.
const RGB_CHANNELS: usize = 3;
/// Channels in an 8-bit RGBA pixel.
const RGBA_CHANNELS: usize = 4;
/// Alpha value of a fully opaque 8-bit pixel.
const OPAQUE: u32 = 255;
/// Alpha value of a fully opaque 8-bit pixel as a floating-point scalar.
const OPAQUE_F: f64 = 255.0;
/// Distinct levels in an 8-bit unsigned channel.
const LEVELS: usize = 256;
/// Offset mapping signed channel leads in `-255..=255` to zero-based indices.
const LEAD_OFFSET: i32 = (LEVELS - 1) as i32;
/// Total number of distinct signed channel leads (`-255..=255`).
const LEADS: usize = 2 * LEVELS - 1;
/// Ratio of a normal distribution's standard deviation to its median absolute deviation.
const MAD_TO_SIGMA: f64 = 1.4826;
/// Minimum lead threshold in channel levels when background noise spans the full lead.
const SMALLEST_LEAD: f64 = 1.0;

/// Blends each RGB pixel of `edited` toward `original` by the matching alpha in `mask`.
///
/// A mask byte of `255` keeps `original`, `0` keeps `edited`, and intermediate values round to
/// the nearest 8-bit level.
pub fn keep_masked(edited: &mut [u8], original: &[u8], mask: &[u8]) {
    for ((px, orig), &m) in edited
        .as_chunks_mut::<RGB_CHANNELS>()
        .0
        .iter_mut()
        .zip(original.as_chunks::<RGB_CHANNELS>().0.iter())
        .zip(mask.iter())
    {
        let keep = u32::from(m);
        let change = OPAQUE - keep;
        for (dst, &src) in px.iter_mut().zip(orig.iter()) {
            let mixed = u32::from(*dst) * change + u32::from(src) * keep + OPAQUE / 2;
            *dst = (mixed / OPAQUE) as u8;
        }
    }
}

/// Blends each straight-alpha RGBA pixel of `edited` toward opaque RGB `original` by `mask`.
///
/// A mask byte of `255` keeps `original` opaque, `0` keeps `edited` unchanged, and intermediate
/// values blend premultiplied color weighted by alpha before unpremultiplying.
pub fn keep_masked_rgba(edited: &mut [u8], original: &[u8], mask: &[u8]) {
    for ((px, orig), &m) in edited
        .as_chunks_mut::<RGBA_CHANNELS>()
        .0
        .iter_mut()
        .zip(original.as_chunks::<RGB_CHANNELS>().0.iter())
        .zip(mask.iter())
    {
        let keep = u32::from(m);
        let change = OPAQUE - keep;
        let edit_alpha = u32::from(px[RGB_CHANNELS]);
        let alpha = edit_alpha * change + OPAQUE * keep;
        if alpha == 0 {
            continue;
        }
        for (dst, &src) in px[..RGB_CHANNELS].iter_mut().zip(orig.iter()) {
            let num =
                u32::from(*dst) * edit_alpha * change + u32::from(src) * OPAQUE * keep + alpha / 2;
            *dst = (num / alpha) as u8;
        }
        px[RGB_CHANNELS] = ((alpha + OPAQUE / 2) / OPAQUE) as u8;
    }
}

/// Returns how far `pixel[strong]` exceeds the larger of the other two RGB channels.
fn lead_of(pixel: &[u8], strong: usize) -> i32 {
    let mut other: u8 = 0;
    for (c, &val) in pixel.iter().take(RGB_CHANNELS).enumerate() {
        if c != strong && val > other {
            other = val;
        }
    }
    i32::from(pixel[strong]) - i32::from(other)
}

/// Returns the smallest histogram bin index where cumulative count reaches half of `total`.
fn median_of(histogram: &[usize], total: usize) -> usize {
    let mut seen = 0usize;
    for (v, &count) in histogram.iter().enumerate() {
        seen += count;
        if seen.saturating_mul(2) >= total {
            return v;
        }
    }
    histogram.len() - 1
}

/// Returns the linearly interpolated median of a rounded non-negative integer histogram.
///
/// Bin `0` covers `[0.0, 0.5]` and each positive bin `v` covers `[v - 0.5, v + 0.5]`.
fn interpolated_median_of(histogram: &[usize], total: usize) -> f64 {
    let half = total as f64 / 2.0;
    let mut seen = 0.0;
    for (v, &raw_count) in histogram.iter().enumerate() {
        let count = raw_count as f64;
        if count > 0.0 && seen + count >= half {
            let low = if v == 0 { 0.0 } else { v as f64 - 0.5 };
            let width = if v == 0 { 0.5 } else { 1.0 };
            return low + width * (half - seen) / count;
        }
        seen += count;
    }
    (histogram.len() - 1) as f64
}

/// Returns whether `(x, y)` lies on the outer one-pixel border of a `width` by `height` image.
const fn on_border(x: usize, y: usize, width: usize, height: usize) -> bool {
    x == 0 || y == 0 || x == width - 1 || y == height - 1
}

/// Converts an RGB image on a flat key-colored background into straight-alpha RGBA in `rgba`.
///
/// Measures the median border color as the key and requires it to lead in the strongest channel
/// of `requested`. Estimates background noise across border pixels with positive lead, widens
/// it by `sqrt(2 * ln(pixels))`, assigns alpha linearly between zero lead and the noise-adjusted
/// key lead, and unmixes key color from partially transparent pixels. Returns `false` when the
/// dimensions are empty or the border carries no matching key color.
pub fn remove_key(
    rgb: &[u8],
    width: usize,
    height: usize,
    requested: [u8; RGB_CHANNELS],
    rgba: &mut [u8],
) -> bool {
    if width < 1 || height < 1 {
        return false;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return false;
    };
    let (Some(rgb_len), Some(rgba_len)) = (
        pixels.checked_mul(RGB_CHANNELS),
        pixels.checked_mul(RGBA_CHANNELS),
    ) else {
        return false;
    };
    if rgb.len() < rgb_len || rgba.len() < rgba_len {
        return false;
    }

    let mut channel_counts = [[0usize; LEVELS]; RGB_CHANNELS];
    let mut border = 0usize;
    for y in 0..height {
        for x in 0..width {
            if !on_border(x, y, width, height) {
                continue;
            }
            let base = (y * width + x) * RGB_CHANNELS;
            for (c, counts) in channel_counts.iter_mut().enumerate() {
                counts[usize::from(rgb[base + c])] += 1;
            }
            border += 1;
        }
    }

    let mut key = [0u8; RGB_CHANNELS];
    let mut strong = 0usize;
    for (c, (&req, counts)) in requested.iter().zip(channel_counts.iter()).enumerate() {
        key[c] = median_of(counts, border) as u8;
        if req > requested[strong] {
            strong = c;
        }
    }
    if lead_of(&key, strong) <= 0 {
        return false;
    }

    let mut lead_counts = vec![0usize; LEADS];
    let mut keyed = 0usize;
    for y in 0..height {
        for x in 0..width {
            if !on_border(x, y, width, height) {
                continue;
            }
            let base = (y * width + x) * RGB_CHANNELS;
            let lead = lead_of(&rgb[base..base + RGB_CHANNELS], strong);
            if lead <= 0 {
                continue;
            }
            lead_counts[(lead + LEAD_OFFSET) as usize] += 1;
            keyed += 1;
        }
    }
    if keyed == 0 {
        return false;
    }

    let key_lead = median_of(&lead_counts, keyed) as i32 - LEAD_OFFSET;
    let mut spread_counts = [0usize; LEADS];
    for (v, &count) in lead_counts.iter().enumerate() {
        let distance = (v as i32 - LEAD_OFFSET - key_lead).unsigned_abs() as usize;
        spread_counts[distance] += count;
    }

    let sigma = MAD_TO_SIGMA * interpolated_median_of(&spread_counts, keyed);
    let reach = sigma * (2.0 * (pixels as f64).ln()).sqrt();
    let clear_lead = (f64::from(key_lead) - reach).max(SMALLEST_LEAD);

    for (px, out) in rgb[..rgb_len].as_chunks::<RGB_CHANNELS>().0.iter().zip(
        rgba[..rgba_len]
            .as_chunks_mut::<RGBA_CHANNELS>()
            .0
            .iter_mut(),
    ) {
        let lead = lead_of(px, strong);
        let lead_f = f64::from(lead);
        let alpha = if lead <= 0 {
            1.0
        } else if lead_f >= clear_lead {
            0.0
        } else {
            1.0 - lead_f / clear_lead
        };
        let level = (alpha * OPAQUE_F).round() as u8;
        out[RGB_CHANNELS] = level;
        for (c, out_ch) in out[..RGB_CHANNELS].iter_mut().enumerate() {
            if level == 0 {
                *out_ch = 0;
                continue;
            }
            let own = (f64::from(px[c]) - (1.0 - alpha) * f64::from(key[c])) / alpha;
            *out_ch = own.clamp(0.0, OPAQUE_F).round() as u8;
        }
    }
    true
}

/// Blends `pixels` RGB pixels in `edited` toward `original` using alpha values in `mask`.
///
/// # Safety
/// When `pixels > 0`, `edited` must be writable for `pixels * 3` bytes, `original` readable for
/// `pixels * 3` bytes without aliasing `edited`, and `mask` readable for `pixels` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn matte_keep_masked(
    edited: *mut u8,
    original: *const u8,
    mask: *const u8,
    pixels: usize,
) {
    if pixels == 0 {
        return;
    }
    // SAFETY: Caller supplies non-overlapping buffers sized for `pixels` RGB pixels and mask.
    unsafe {
        let ed = core::slice::from_raw_parts_mut(edited, pixels * RGB_CHANNELS);
        let orig = core::slice::from_raw_parts(original, pixels * RGB_CHANNELS);
        let m = core::slice::from_raw_parts(mask, pixels);
        keep_masked(ed, orig, m);
    }
}

/// Blends `pixels` straight-alpha RGBA pixels in `edited` toward opaque RGB `original` by `mask`.
///
/// # Safety
/// When `pixels > 0`, `edited` must be writable for `pixels * 4` bytes, `original` readable for
/// `pixels * 3` bytes without aliasing `edited`, and `mask` readable for `pixels` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn matte_keep_masked_rgba(
    edited: *mut u8,
    original: *const u8,
    mask: *const u8,
    pixels: usize,
) {
    if pixels == 0 {
        return;
    }
    // SAFETY: Caller supplies non-overlapping buffers sized for `pixels` RGBA/RGB pixels and mask.
    unsafe {
        let ed = core::slice::from_raw_parts_mut(edited, pixels * RGBA_CHANNELS);
        let orig = core::slice::from_raw_parts(original, pixels * RGB_CHANNELS);
        let m = core::slice::from_raw_parts(mask, pixels);
        keep_masked_rgba(ed, orig, m);
    }
}

/// Removes a flat key-colored background from `rgb` into straight-alpha `rgba`, returning `1` on
/// success or `0` when the border shows no matching key.
///
/// # Safety
/// When `width >= 1` and `height >= 1`, `rgb` must be readable for `width * height * 3` bytes,
/// `requested` readable for 3 bytes, and `rgba` writable for `width * height * 4` bytes without
/// aliasing `rgb`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn matte_remove_key(
    rgb: *const u8,
    width: c_int,
    height: c_int,
    requested: *const u8,
    rgba: *mut u8,
) -> c_int {
    if width < 1 || height < 1 {
        return 0;
    }
    let w = width as usize;
    let h = height as usize;
    let Some(pixels) = w.checked_mul(h) else {
        return 0;
    };
    let (Some(rgb_len), Some(rgba_len)) = (
        pixels.checked_mul(RGB_CHANNELS),
        pixels.checked_mul(RGBA_CHANNELS),
    ) else {
        return 0;
    };
    // SAFETY: Caller supplies valid, non-overlapping RGB, requested key, and RGBA buffers.
    unsafe {
        let src = core::slice::from_raw_parts(rgb, rgb_len);
        let req = [*requested, *requested.add(1), *requested.add(2)];
        let dst = core::slice::from_raw_parts_mut(rgba, rgba_len);
        c_int::from(remove_key(src, w, h, req, dst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_masked_rgb_and_rgba_blend_correctly() {
        let mut edited = [10u8, 20, 30, 40, 50, 60, 200, 100, 0];
        let original = [110u8, 120, 130, 140, 150, 160, 0, 100, 255];
        let mask = [255u8, 0, 128];
        // SAFETY: Buffers hold 3 valid non-overlapping RGB pixels and 3 mask bytes.
        unsafe {
            matte_keep_masked(edited.as_mut_ptr(), original.as_ptr(), mask.as_ptr(), 3);
        }
        assert_eq!(edited, [110, 120, 130, 40, 50, 60, 100, 100, 128]);

        let mut edited_rgba = [
            10u8, 20, 30, 0, 40, 50, 60, 0, 200, 100, 0, 0, 200, 100, 0, 255,
        ];
        let original_rgb = [110u8, 120, 130, 140, 150, 160, 0, 100, 255, 0, 100, 255];
        let mask_rgba = [255u8, 0, 128, 128];
        // SAFETY: Buffers hold 4 valid non-overlapping RGBA/RGB pixels and 4 mask bytes.
        unsafe {
            matte_keep_masked_rgba(
                edited_rgba.as_mut_ptr(),
                original_rgb.as_ptr(),
                mask_rgba.as_ptr(),
                4,
            );
        }
        assert_eq!(
            edited_rgba,
            [
                110, 120, 130, 255, 40, 50, 60, 0, 0, 100, 255, 128, 100, 100, 128, 255
            ]
        );
    }

    #[test]
    fn remove_key_clears_noisy_background_and_unmixes_edge() {
        const SIDE: usize = 16;
        const SQUARE_FROM: usize = 5;
        const SQUARE_TO: usize = 11;

        let mut keyed = [0u8; SIDE * SIDE * RGB_CHANNELS];
        let mut rgba = [0u8; SIDE * SIDE * RGBA_CHANNELS];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let base = (y * SIDE + x) * RGB_CHANNELS;
                let noise = ((x * 7 + y * 3) % 5) as u8;
                let inside =
                    (SQUARE_FROM..SQUARE_TO).contains(&x) && (SQUARE_FROM..SQUARE_TO).contains(&y);
                keyed[base] = if inside { 200 } else { 10 + noise };
                keyed[base + 1] = if inside { 30 } else { 236 + noise };
                keyed[base + 2] = if inside { 40 } else { 12 + noise };
            }
        }
        let edge_base = (SQUARE_FROM * SIDE + SQUARE_FROM - 1) * RGB_CHANNELS;
        keyed[edge_base] = 105;
        keyed[edge_base + 1] = 135;
        keyed[edge_base + 2] = 26;

        let green = [0u8, 255, 0];
        // SAFETY: `keyed` and `rgba` are disjoint arrays sized for 16x16 images.
        let keyed_out = unsafe {
            matte_remove_key(
                keyed.as_ptr(),
                SIDE as c_int,
                SIDE as c_int,
                green.as_ptr(),
                rgba.as_mut_ptr(),
            )
        };
        assert_eq!(keyed_out, 1);

        for i in 0..(SIDE * SIDE) {
            let x = i % SIDE;
            let y = i / SIDE;
            let inside =
                (SQUARE_FROM..SQUARE_TO).contains(&x) && (SQUARE_FROM..SQUARE_TO).contains(&y);
            if !inside && !(x == SQUARE_FROM - 1 && y == SQUARE_FROM) {
                assert_eq!(rgba[i * RGBA_CHANNELS + 3], 0);
            }
        }

        let center_base = ((SIDE / 2) * SIDE + SIDE / 2) * RGBA_CHANNELS;
        assert_eq!(&rgba[center_base..center_base + 4], &[200, 30, 40, 255]);

        let edge_out_base = (SQUARE_FROM * SIDE + SQUARE_FROM - 1) * RGBA_CHANNELS;
        let edge_out = &rgba[edge_out_base..edge_out_base + 4];
        assert!((1..255).contains(&edge_out[3]));
        assert!(edge_out[1] <= edge_out[0].max(edge_out[2]));
    }

    #[test]
    fn remove_key_clears_wide_spread_and_rejects_missing_key() {
        const WIDE: usize = 64;
        const WIDE_FROM: usize = 24;
        const WIDE_TO: usize = 40;

        let mut spread = vec![0u8; WIDE * WIDE * RGB_CHANNELS];
        let mut spread_rgba = vec![0u8; WIDE * WIDE * RGBA_CHANNELS];
        for y in 0..WIDE {
            for x in 0..WIDE {
                let base = (y * WIDE + x) * RGB_CHANNELS;
                let inside = (WIDE_FROM..WIDE_TO).contains(&x) && (WIDE_FROM..WIDE_TO).contains(&y);
                let blue_rise = ((x * 7 + y * 3) % 7) as u8;
                let green_fall = ((x * 5 + y * 11) % 7) as u8;
                spread[base] = if inside { 200 } else { 0 };
                spread[base + 1] = if inside { 30 } else { 255 - green_fall };
                spread[base + 2] = if inside { 30 } else { 6 + blue_rise };
            }
        }
        let green = [0u8, 255, 0];
        assert!(remove_key(&spread, WIDE, WIDE, green, &mut spread_rgba));
        for i in 0..(WIDE * WIDE) {
            let x = i % WIDE;
            let y = i / WIDE;
            let inside = (WIDE_FROM..WIDE_TO).contains(&x) && (WIDE_FROM..WIDE_TO).contains(&y);
            let expected_alpha = if inside { 255 } else { 0 };
            assert_eq!(spread_rgba[i * RGBA_CHANNELS + 3], expected_alpha);
        }

        let mut red = [0u8; 4 * 4 * RGB_CHANNELS];
        let mut red_rgba = [0u8; 4 * 4 * RGBA_CHANNELS];
        for px in red.as_chunks_mut::<RGB_CHANNELS>().0 {
            px.copy_from_slice(&[200, 30, 40]);
        }
        assert!(!remove_key(&red, 4, 4, green, &mut red_rgba));
        assert!(!remove_key(&red, 0, 4, green, &mut red_rgba));
    }
}
