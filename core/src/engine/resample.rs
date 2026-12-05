//! Separable fixed-point resampling of 8-bit RGB images.
//!
//! Implements Pillow's bicubic, Lanczos-3, and bilinear filters with 22-bit
//! fixed-point weights, and torchvision's antialiased uint8 bicubic filter
//! with adaptive 16-bit weight precision.

use core::f64::consts::PI;
use core::ffi::{c_int, c_void};
use core::ptr;

/// Channels in an 8-bit RGB pixel.
const RGB_CHANNELS: usize = 3;
/// Fixed-point fraction bit count matching Pillow's `PRECISION_BITS`.
const PILLOW_FRAC_BITS: u32 = 22;
/// Exclusive upper bound on doubled adaptive integer weights for torchvision mode.
const TORCH_WEIGHT_LIMIT: i32 = 1 << 15;
/// Maximum fraction bit count chosen by adaptive torchvision weight quantization.
const TORCH_MOST_FRAC_BITS: u32 = 22;
/// Catmull-Rom cubic filter shape parameter (`a = -0.5`).
const BICUBIC_A: f64 = -0.5;
/// Half-width support radius of the bicubic filter.
const BICUBIC_SUPPORT: f64 = 2.0;
/// Half-width support radius of the Lanczos-3 filter.
const LANCZOS_SUPPORT: f64 = 3.0;
/// Half-width support radius of the bilinear triangle filter.
const BILINEAR_SUPPORT: f64 = 1.0;
/// Height-to-width ratio above which shrinking images resample vertically first.
const TALL_ASPECT_RATIO: usize = 100;

unsafe extern "C" {
    /// Allocates zeroed heap memory using the C allocator or terminates the process on failure.
    fn xmalloc(n: usize) -> *mut c_void;
}

/// Resampling filter kernel selectable for RGB resizing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResampleFilter {
    /// Catmull-Rom bicubic kernel (`a = -0.5`, support radius `2.0`).
    Bicubic,
    /// Three-lobe windowed sinc kernel (support radius `3.0`).
    Lanczos,
    /// Linear triangle kernel (support radius `1.0`).
    Bilinear,
}

impl ResampleFilter {
    /// Returns the filter support half-width in output-normalized units.
    const fn support(self) -> f64 {
        match self {
            Self::Bicubic => BICUBIC_SUPPORT,
            Self::Lanczos => LANCZOS_SUPPORT,
            Self::Bilinear => BILINEAR_SUPPORT,
        }
    }

    /// Evaluates the filter kernel at signed distance `x` from the sample center.
    fn eval(self, x: f64) -> f64 {
        match self {
            Self::Bicubic => eval_cubic(x),
            Self::Lanczos => eval_lanczos(x),
            Self::Bilinear => eval_bilinear(x),
        }
    }
}

/// Fixed-point weight quantization strategy along each resampled axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightMode {
    /// Fixed 22-bit fractional precision matching Pillow.
    Pillow,
    /// Largest precision up to 22 bits keeping twice the peak weight below `2^15`.
    Torch,
}

/// Precomputed integer tap windows and quantized coefficients along one image axis.
struct AxisTaps {
    /// Number of stored coefficient slots per output coordinate.
    ksize: usize,
    /// Number of fixed-point fractional bits in `coeffs`.
    frac: u32,
    /// `(first_input, tap_count)` window for each output coordinate.
    bounds: Vec<(usize, usize)>,
    /// Row-major quantized tap weights of length `out_len * ksize`.
    coeffs: Vec<i32>,
}

/// Evaluates the Catmull-Rom bicubic kernel at distance `x`.
fn eval_cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((BICUBIC_A + 2.0) * x - (BICUBIC_A + 3.0)) * x * x + 1.0
    } else if x < BICUBIC_SUPPORT {
        (((x - 5.0) * x + 8.0) * x - 4.0) * BICUBIC_A
    } else {
        0.0
    }
}

/// Evaluates the normalized cardinal sine `sin(pi * x) / (pi * x)`.
fn eval_sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let px = x * PI;
    px.sin() / px
}

/// Evaluates the three-lobe Lanczos kernel at distance `x`.
fn eval_lanczos(x: f64) -> f64 {
    let x = x.abs();
    if x < LANCZOS_SUPPORT {
        eval_sinc(x) * eval_sinc(x / LANCZOS_SUPPORT)
    } else {
        0.0
    }
}

/// Evaluates the bilinear triangle kernel at distance `x`.
fn eval_bilinear(x: f64) -> f64 {
    let x = x.abs();
    if x < BILINEAR_SUPPORT { 1.0 - x } else { 0.0 }
}

/// Computes normalized fixed-point filter taps mapping `in_len` samples to `out_len` samples.
fn compute_taps(
    in_len: usize,
    out_len: usize,
    filter: ResampleFilter,
    mode: WeightMode,
) -> AxisTaps {
    let scale = in_len as f64 / out_len as f64;
    let fs = scale.max(1.0);
    let support = filter.support() * fs;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut weights = vec![0.0_f64; out_len * ksize];
    let mut bounds = vec![(0usize, 0usize); out_len];
    let mut largest = 0.0_f64;
    let inv_fs = 1.0 / fs;

    for (xx, bound) in bounds.iter_mut().enumerate() {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i32).max(0) as usize;
        let xmax_clamped = ((center + support + 0.5) as i32).min(in_len as i32);
        let xmax = (xmax_clamped - xmin as i32).max(0) as usize;
        let kx = &mut weights[xx * ksize..(xx + 1) * ksize];
        let mut sum = 0.0_f64;
        for (x, slot) in kx[..xmax].iter_mut().enumerate() {
            let val = filter.eval(((x + xmin) as f64 - center + 0.5) * inv_fs);
            *slot = val;
            sum += val;
        }
        for (x, slot) in kx.iter_mut().enumerate() {
            *slot = if x >= xmax {
                0.0
            } else if sum != 0.0 {
                *slot / sum
            } else {
                *slot
            };
            largest = largest.max(*slot);
        }
        *bound = (xmin, xmax);
    }

    let mut frac = PILLOW_FRAC_BITS;
    if mode == WeightMode::Torch {
        frac = 0;
        while frac < TORCH_MOST_FRAC_BITS {
            let doubled_scale = (1_i32 << (frac + 1)) as f64;
            if (0.5 + largest * doubled_scale) as i32 >= TORCH_WEIGHT_LIMIT {
                break;
            }
            frac += 1;
        }
    }

    let bit_scale = (1_i32 << frac) as f64;
    let coeffs = weights
        .into_iter()
        .map(|w| {
            if w < 0.0 {
                (-0.5 + w * bit_scale) as i32
            } else {
                (0.5 + w * bit_scale) as i32
            }
        })
        .collect();

    AxisTaps {
        ksize,
        frac,
        bounds,
        coeffs,
    }
}

/// Shifts a fixed-point accumulator right by `frac` bits and clamps to `0..=255`.
fn clip8(value: i32, frac: u32) -> u8 {
    (value >> frac).clamp(0, 255) as u8
}

/// Resamples rows `y0..y1` horizontally from width `src_w` to width `out_w`.
fn resample_horizontal(
    pixels: &[u8],
    src_w: usize,
    y0: usize,
    y1: usize,
    out_w: usize,
    taps: &AxisTaps,
) -> Vec<u8> {
    let rows = y1 - y0;
    let mut out = vec![0u8; rows * out_w * RGB_CHANNELS];
    let bias = if taps.frac > 0 {
        1_i32 << (taps.frac - 1)
    } else {
        0
    };
    for y in y0..y1 {
        let src_row_base = y * src_w * RGB_CHANNELS;
        let dst_row_base = (y - y0) * out_w * RGB_CHANNELS;
        for (x, &(xmin, count)) in taps.bounds.iter().enumerate() {
            let in_slice = &pixels[src_row_base + xmin * RGB_CHANNELS..];
            let k = &taps.coeffs[x * taps.ksize..x * taps.ksize + count];
            let mut a0 = bias;
            let mut a1 = bias;
            let mut a2 = bias;
            for (i, &weight) in k.iter().enumerate() {
                let off = i * RGB_CHANNELS;
                a0 += i32::from(in_slice[off]) * weight;
                a1 += i32::from(in_slice[off + 1]) * weight;
                a2 += i32::from(in_slice[off + 2]) * weight;
            }
            let dst_off = dst_row_base + x * RGB_CHANNELS;
            out[dst_off] = clip8(a0, taps.frac);
            out[dst_off + 1] = clip8(a1, taps.frac);
            out[dst_off + 2] = clip8(a2, taps.frac);
        }
    }
    out
}

/// Resamples columns of a `width`-wide image vertically to height `out_h`.
fn resample_vertical(src: &[u8], width: usize, out_h: usize, taps: &AxisTaps) -> Vec<u8> {
    let mut out = vec![0u8; out_h * width * RGB_CHANNELS];
    let bias = if taps.frac > 0 {
        1_i32 << (taps.frac - 1)
    } else {
        0
    };
    let row_stride = width * RGB_CHANNELS;
    for (y, &(ymin, count)) in taps.bounds.iter().enumerate() {
        let k = &taps.coeffs[y * taps.ksize..y * taps.ksize + count];
        let dst_row_base = y * row_stride;
        for x in 0..width {
            let col_off = x * RGB_CHANNELS;
            let mut a0 = bias;
            let mut a1 = bias;
            let mut a2 = bias;
            for (i, &weight) in k.iter().enumerate() {
                let off = (ymin + i) * row_stride + col_off;
                a0 += i32::from(src[off]) * weight;
                a1 += i32::from(src[off + 1]) * weight;
                a2 += i32::from(src[off + 2]) * weight;
            }
            let dst_off = dst_row_base + col_off;
            out[dst_off] = clip8(a0, taps.frac);
            out[dst_off + 1] = clip8(a1, taps.frac);
            out[dst_off + 2] = clip8(a2, taps.frac);
        }
    }
    out
}

/// Runs horizontal-then-vertical separable resampling with rounding between passes.
pub fn resample_rgb(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    filter: ResampleFilter,
    mode: WeightMode,
) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return Vec::new();
    }
    let src_len = src_w * src_h * RGB_CHANNELS;
    let src = &pixels[..src_len];
    if out_w == src_w && out_h == src_h {
        return src.to_vec();
    }
    if out_h == src_h {
        let tx = compute_taps(src_w, out_w, filter, mode);
        return resample_horizontal(src, src_w, 0, src_h, out_w, &tx);
    }
    let mut ty = compute_taps(src_h, out_h, filter, mode);
    if out_w == src_w {
        return resample_vertical(src, src_w, out_h, &ty);
    }
    let y0 = ty.bounds[0].0;
    let (last_min, last_count) = ty.bounds[out_h - 1];
    let y1 = last_min + last_count;
    for bound in &mut ty.bounds {
        bound.0 -= y0;
    }
    let tx = compute_taps(src_w, out_w, filter, mode);
    let temp = resample_horizontal(src, src_w, y0, y1, out_w, &tx);
    resample_vertical(&temp, out_w, out_h, &ty)
}

/// Resizes an 8-bit RGB image with Pillow weight precision, shrinking height first for images
/// more than 100 times taller than wide.
pub fn resize_rgb_pillow(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    filter: ResampleFilter,
) -> Vec<u8> {
    if src_h > src_w.saturating_mul(TALL_ASPECT_RATIO) && out_h < src_h {
        let mid = resample_rgb(
            pixels,
            src_w,
            src_h,
            src_w,
            out_h,
            filter,
            WeightMode::Pillow,
        );
        return resample_rgb(&mid, src_w, out_h, out_w, out_h, filter, WeightMode::Pillow);
    }
    resample_rgb(
        pixels,
        src_w,
        src_h,
        out_w,
        out_h,
        filter,
        WeightMode::Pillow,
    )
}

/// Copies `data` into a C-heap buffer allocated with `xmalloc` so C callers can call `free`.
fn into_c_buffer(data: &[u8]) -> *mut u8 {
    // SAFETY: `xmalloc` returns a valid zeroed C-heap allocation of at least 1 byte or aborts.
    let raw = unsafe { xmalloc(data.len()).cast::<u8>() };
    if !data.is_empty() {
        // SAFETY: `raw` is freshly allocated for `data.len()` bytes and disjoint from `data`.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), raw, data.len()) };
    }
    raw
}

/// Shared C-ABI bridge handling dimension checks, slice construction, and C-heap copying.
///
/// # Safety
/// When all dimensions are positive, `pixels` must be readable for `width * height * 3` bytes.
unsafe fn c_resize_bridge(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    out_width: c_int,
    out_height: c_int,
    filter: ResampleFilter,
    mode: WeightMode,
) -> *mut u8 {
    if width <= 0 || height <= 0 || out_width <= 0 || out_height <= 0 {
        return into_c_buffer(&[]);
    }
    let sw = width as usize;
    let sh = height as usize;
    let ow = out_width as usize;
    let oh = out_height as usize;
    // SAFETY: Caller supplies a valid RGB buffer of `sw * sh * 3` bytes.
    let src = unsafe { core::slice::from_raw_parts(pixels, sw * sh * RGB_CHANNELS) };
    let resized = match mode {
        WeightMode::Pillow => resize_rgb_pillow(src, sw, sh, ow, oh, filter),
        WeightMode::Torch => resample_rgb(src, sw, sh, ow, oh, filter, WeightMode::Torch),
    };
    into_c_buffer(&resized)
}

/// Returns `width x height` RGB pixels resized to `out_width x out_height` with Pillow's bicubic
/// filter in a newly allocated C-heap buffer.
///
/// # Safety
/// `pixels` must be readable for `width * height * 3` bytes when dimensions are positive. The
/// caller owns the returned buffer and must release it with `free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_resize_rgb(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    out_width: c_int,
    out_height: c_int,
) -> *mut u8 {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        c_resize_bridge(
            pixels,
            width,
            height,
            out_width,
            out_height,
            ResampleFilter::Bicubic,
            WeightMode::Pillow,
        )
    }
}

/// Returns `width x height` RGB pixels resized to `out_width x out_height` with Pillow's
/// Lanczos-3 filter in a newly allocated C-heap buffer.
///
/// # Safety
/// `pixels` must be readable for `width * height * 3` bytes when dimensions are positive. The
/// caller owns the returned buffer and must release it with `free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_resize_rgb_lanczos(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    out_width: c_int,
    out_height: c_int,
) -> *mut u8 {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        c_resize_bridge(
            pixels,
            width,
            height,
            out_width,
            out_height,
            ResampleFilter::Lanczos,
            WeightMode::Pillow,
        )
    }
}

/// Returns `width x height` RGB pixels resized to `out_width x out_height` with Pillow's
/// bilinear filter in a newly allocated C-heap buffer.
///
/// # Safety
/// `pixels` must be readable for `width * height * 3` bytes when dimensions are positive. The
/// caller owns the returned buffer and must release it with `free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_resize_rgb_bilinear(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    out_width: c_int,
    out_height: c_int,
) -> *mut u8 {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        c_resize_bridge(
            pixels,
            width,
            height,
            out_width,
            out_height,
            ResampleFilter::Bilinear,
            WeightMode::Pillow,
        )
    }
}

/// Returns `width x height` RGB pixels resized to `out_width x out_height` with torchvision's
/// antialiased uint8 bicubic filter in a newly allocated C-heap buffer.
///
/// # Safety
/// `pixels` must be readable for `width * height * 3` bytes when dimensions are positive. The
/// caller owns the returned buffer and must release it with `free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_resize_rgb_torchvision(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    out_width: c_int,
    out_height: c_int,
) -> *mut u8 {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        c_resize_bridge(
            pixels,
            width,
            height,
            out_width,
            out_height,
            ResampleFilter::Bicubic,
            WeightMode::Torch,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Width of the mixed-color reference input image.
    const MIXED_W: usize = 7;
    /// Height of the mixed-color reference input image.
    const MIXED_H: usize = 5;
    /// Width of the shrunk reference output image.
    const SMALL_W: usize = 5;
    /// Height of the shrunk reference output image.
    const SMALL_H: usize = 3;

    /// Reference output produced by Pillow 13 bicubic resampling of the 7x5 mixed input to 5x3.
    const PILLOW_SMALL: [u8; SMALL_H * SMALL_W * RGB_CHANNELS] = [
        40, 91, 128, 198, 79, 121, 142, 130, 116, 135, 182, 63, 128, 165, 222, 58, 106, 143, 176,
        95, 136, 145, 133, 131, 151, 160, 86, 143, 183, 87, 84, 121, 158, 67, 114, 151, 119, 107,
        146, 170, 51, 103, 158, 209, 58,
    ];

    /// Reference output produced by torchvision 0.29 antialiased uint8 bicubic resampling to 5x3.
    const TORCHVISION_SMALL: [u8; SMALL_H * SMALL_W * RGB_CHANNELS] = [
        40, 91, 128, 198, 79, 121, 143, 130, 116, 135, 182, 63, 128, 165, 222, 58, 106, 143, 176,
        95, 136, 146, 133, 131, 151, 160, 85, 143, 183, 87, 84, 121, 158, 67, 114, 151, 119, 107,
        146, 170, 51, 102, 158, 209, 58,
    ];

    /// Returns whether every RGB triplet in `pixels` equals `color`.
    fn all_color(pixels: &[u8], color: [u8; RGB_CHANNELS]) -> bool {
        pixels
            .as_chunks::<RGB_CHANNELS>()
            .0
            .iter()
            .all(|px| px == &color)
    }

    #[test]
    fn pillow_and_torchvision_match_exact_reference_pixels() {
        let mut mixed = [0u8; MIXED_H * MIXED_W * RGB_CHANNELS];
        for (i, byte) in mixed.iter_mut().enumerate() {
            *byte = i.wrapping_mul(37).wrapping_add(11) as u8;
        }
        // SAFETY: All pointers reference valid stack or freshly returned C-heap buffers.
        unsafe {
            let same = image_resize_rgb(
                mixed.as_ptr(),
                MIXED_W as c_int,
                MIXED_H as c_int,
                MIXED_W as c_int,
                MIXED_H as c_int,
            );
            let same_tv = image_resize_rgb_torchvision(
                mixed.as_ptr(),
                MIXED_W as c_int,
                MIXED_H as c_int,
                MIXED_W as c_int,
                MIXED_H as c_int,
            );
            assert!(!ptr::eq(same, mixed.as_ptr()));
            assert!(!ptr::eq(same_tv, mixed.as_ptr()));
            assert_eq!(core::slice::from_raw_parts(same, mixed.len()), &mixed);
            assert_eq!(core::slice::from_raw_parts(same_tv, mixed.len()), &mixed);
            libc::free(same.cast::<c_void>());
            libc::free(same_tv.cast::<c_void>());

            let small = image_resize_rgb(
                mixed.as_ptr(),
                MIXED_W as c_int,
                MIXED_H as c_int,
                SMALL_W as c_int,
                SMALL_H as c_int,
            );
            let small_tv = image_resize_rgb_torchvision(
                mixed.as_ptr(),
                MIXED_W as c_int,
                MIXED_H as c_int,
                SMALL_W as c_int,
                SMALL_H as c_int,
            );
            assert_eq!(
                core::slice::from_raw_parts(small, PILLOW_SMALL.len()),
                &PILLOW_SMALL
            );
            assert_eq!(
                core::slice::from_raw_parts(small_tv, TORCHVISION_SMALL.len()),
                &TORCHVISION_SMALL
            );
            libc::free(small.cast::<c_void>());
            libc::free(small_tv.cast::<c_void>());

            let l_same = image_resize_rgb_lanczos(
                mixed.as_ptr(),
                MIXED_W as c_int,
                MIXED_H as c_int,
                MIXED_W as c_int,
                MIXED_H as c_int,
            );
            let b_same = image_resize_rgb_bilinear(
                mixed.as_ptr(),
                MIXED_W as c_int,
                MIXED_H as c_int,
                MIXED_W as c_int,
                MIXED_H as c_int,
            );
            assert!(!ptr::eq(l_same, mixed.as_ptr()));
            assert!(!ptr::eq(b_same, mixed.as_ptr()));
            assert_eq!(core::slice::from_raw_parts(l_same, mixed.len()), &mixed);
            assert_eq!(core::slice::from_raw_parts(b_same, mixed.len()), &mixed);
            libc::free(l_same.cast::<c_void>());
            libc::free(b_same.cast::<c_void>());
        }
    }

    #[test]
    fn flat_colors_axis_invariance_tall_aspect_and_edge_clipping() {
        const PLAIN_W: usize = 9;
        const PLAIN_H: usize = 7;
        let color = [200u8, 30, 90];
        let mut plain = [0u8; PLAIN_H * PLAIN_W * RGB_CHANNELS];
        for px in plain.as_chunks_mut::<RGB_CHANNELS>().0 {
            px.copy_from_slice(&color);
        }
        let sizes = [(4, 3), (13, 11), (1, 1), (9, 2), (2, 7)];
        for (w, h) in sizes {
            for filter in [
                ResampleFilter::Bicubic,
                ResampleFilter::Lanczos,
                ResampleFilter::Bilinear,
            ] {
                let out = resize_rgb_pillow(&plain, PLAIN_W, PLAIN_H, w, h, filter);
                assert!(all_color(&out, color));
            }
        }

        const LINES: usize = 6;
        const LENGTH: usize = 8;
        let mut columns = [0u8; LENGTH * LINES * RGB_CHANNELS];
        let mut rows = [0u8; LINES * LENGTH * RGB_CHANNELS];
        for i in 0..LENGTH {
            for j in 0..LINES {
                let line = [(40 * j) as u8, (255 - 40 * j) as u8, (20 * j + 5) as u8];
                let c_off = (i * LINES + j) * RGB_CHANNELS;
                let r_off = (j * LENGTH + i) * RGB_CHANNELS;
                columns[c_off..c_off + 3].copy_from_slice(&line);
                rows[r_off..r_off + 3].copy_from_slice(&line);
            }
        }
        for length in [3usize, 13] {
            let tall = resize_rgb_pillow(
                &columns,
                LINES,
                LENGTH,
                LINES,
                length,
                ResampleFilter::Bicubic,
            );
            for i in 0..length {
                let row_bytes = LINES * RGB_CHANNELS;
                assert_eq!(
                    &tall[i * row_bytes..(i + 1) * row_bytes],
                    &columns[..row_bytes]
                );
            }
            let wide =
                resize_rgb_pillow(&rows, LENGTH, LINES, length, LINES, ResampleFilter::Bicubic);
            for j in 0..LINES {
                let expected: [u8; 3] = rows[j * LENGTH * 3..j * LENGTH * 3 + 3]
                    .try_into()
                    .expect("rgb slice");
                assert!(all_color(
                    &wide[j * length * 3..(j + 1) * length * 3],
                    expected
                ));
            }
        }

        const NARROW_W: usize = 2;
        const NARROW_H: usize = 300;
        let mut narrow = vec![0u8; NARROW_H * NARROW_W * RGB_CHANNELS];
        for px in narrow.as_chunks_mut::<RGB_CHANNELS>().0 {
            px.copy_from_slice(&color);
        }
        let line = resize_rgb_pillow(&narrow, NARROW_W, NARROW_H, 1, 10, ResampleFilter::Bicubic);
        assert!(all_color(&line, color));

        const EDGE_W: usize = 8;
        const SCALE: usize = 4;
        let mut edge = [0u8; EDGE_W * RGB_CHANNELS];
        for (x, px) in edge
            .as_chunks_mut::<RGB_CHANNELS>()
            .0
            .iter_mut()
            .enumerate()
        {
            px.fill(if x < EDGE_W / 2 { 0 } else { 255 });
        }
        let wide_cubic =
            resize_rgb_pillow(&edge, EDGE_W, 1, EDGE_W * SCALE, 1, ResampleFilter::Bicubic);
        let wide_lanczos =
            resize_rgb_pillow(&edge, EDGE_W, 1, EDGE_W * SCALE, 1, ResampleFilter::Lanczos);
        let wide_bilinear = resize_rgb_pillow(
            &edge,
            EDGE_W,
            1,
            EDGE_W * SCALE,
            1,
            ResampleFilter::Bilinear,
        );
        for x in 0..(EDGE_W * SCALE) {
            let at = (x as f64 + 0.5) / SCALE as f64;
            if at < (EDGE_W / 2 - 1) as f64 {
                assert!(wide_cubic[3 * x] < 64);
                assert!(wide_lanczos[3 * x] < 64);
            }
            if at > (EDGE_W / 2 + 1) as f64 {
                assert!(wide_cubic[3 * x] > 191);
                assert!(wide_lanczos[3 * x] > 191);
            }
        }
        for x in 1..(EDGE_W * SCALE) {
            assert!(wide_bilinear[3 * x] >= wide_bilinear[3 * (x - 1)]);
        }
    }
}
