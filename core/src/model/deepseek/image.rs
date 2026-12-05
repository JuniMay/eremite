//! Image grid planning, gray padding, BF16 patch packing, and 2D RoPE angles
//! for the DeepSeek vision encoder.

use core::ffi::{c_char, c_int, c_void};
use core::ptr;

use crate::engine::media::Media;
use crate::engine::resample::image_resize_rgb;
use crate::platform::image::image_decode_rgb;

use super::types::VIT_K;

/// Square patch side in pixels (`vision_patch_size`).
const PATCH: c_int = 14;
/// Spatial patch-to-token merge factor (`vision_downsample_ratio`).
const RATIO: c_int = 3;
/// Maximum tokens occupied by one image span (`vision_max_n_token`).
const MAX_TOKENS: c_int = 1024;
/// Minimum pixel area before scaling up small images (`vision_min_pixels`).
const MIN_PIXELS: c_int = 295_936;
/// Number of 8-bit color channels per RGB pixel.
const RGB_CHANNELS: usize = 3;
/// Neutral gray fill byte used by centered letterbox padding (`(127, 127, 127)`).
const PAD_GRAY: u8 = 127;
/// Initial 64-bit FNV-1a offset basis.
const FNV_OFFSET_BASIS: u64 = 1_469_598_103_934_665_603;
/// 64-bit FNV-1a prime multiplier.
const FNV_PRIME: u64 = 1_099_511_628_211;
/// Rounding tie constant for round-to-nearest-even FP32 to BF16 conversion.
const BF16_ROUND_BIAS: u32 = 0x7fff;
/// Maximum 8-bit unsigned pixel channel value as float32.
const PIXEL_MAX_F32: f32 = 255.0;
/// Number of 2D RoPE frequency pairs per axis.
const ROPE_AXIS_PAIRS: usize = 16;
/// Total RoPE cosine entries (and sine entries) per vision patch.
const ROPE_HALF_DIM: usize = 32;
/// Total RoPE float32 entries (`cos` followed by `sin`) per vision patch.
const ROPE_ROW_FLOATS: usize = 64;
/// Base frequency `theta` for vision 2D RoPE.
const ROPE_THETA: f32 = 10_000.0;
/// Boundary delimiter tokens (`image_start` and `image_end`) around one image grid.
const SPAN_DELIMITER_TOKENS: c_int = 2;
/// Extra non-column tokens in a single-row wide grid (`start`, `end`, and one newline).
const WIDE_ROW_OVERHEAD: c_int = 3;
/// Tokens per row of a single-column tall grid (one patch token plus one newline).
const TALL_COL_STRIDE: c_int = 2;

unsafe extern "C" {
    /// Allocates zeroed C-heap memory or terminates the process on failure.
    fn xmalloc(n: usize) -> *mut c_void;
}

/// Owned C-heap RGB image buffer with `w` by `h` packed 3-byte pixels.
struct Rgb {
    /// Width in pixels.
    w: c_int,
    /// Height in pixels.
    h: c_int,
    /// Heap-allocated row-major RGB byte buffer (`free`-able).
    p: *mut u8,
}

/// Returns total prompt tokens occupied by a `th` by `tw` image token grid.
const fn tokens_of(th: c_int, tw: c_int) -> c_int {
    th * (tw + 1) + SPAN_DELIMITER_TOKENS
}

/// Computes the merged token grid `(th, tw)` for padded pixel size `(bh, bw)`.
fn grid(bh: c_int, bw: c_int) -> (c_int, c_int) {
    let th = (f64::from(bh / PATCH) / f64::from(RATIO)).ceil() as c_int;
    let tw = (f64::from(bw / PATCH) / f64::from(RATIO)).ceil() as c_int;
    (th, tw)
}

/// Returns the largest aspect-preserving padded size `(bh, bw)` fitting `MAX_TOKENS`.
fn fit(height: c_int, width: c_int) -> (c_int, c_int) {
    let r = f64::from(height) / f64::from(width);
    let mw = (f64::from(MAX_TOKENS - SPAN_DELIMITER_TOKENS) / r + 0.25).sqrt() - 0.5;
    let mh = mw * r;
    let cell = PATCH * RATIO;
    if mw < 1.0 {
        return (
            (MAX_TOKENS - SPAN_DELIMITER_TOKENS) / TALL_COL_STRIDE * cell,
            cell,
        );
    }
    if mh < 1.0 {
        return (cell, (MAX_TOKENS - WIDE_ROW_OVERHEAD) * cell);
    }
    let beta = (mw.floor() * f64::from(cell) / f64::from(width))
        .min(mh.floor() * f64::from(cell) / f64::from(height));
    let bh = (f64::from(height) * beta / f64::from(PATCH)).floor() as c_int * PATCH;
    let bw = (f64::from(width) * beta / f64::from(PATCH)).floor() as c_int * PATCH;
    (bh, bw)
}

/// Plans padded pixel dimensions and token grid `(bw, bh, th, tw)` for an image.
fn plan(mut width: c_int, mut height: c_int) -> (c_int, c_int, c_int, c_int) {
    let area = f64::from(width) * f64::from(height);
    if area < f64::from(MIN_PIXELS) {
        let ratio = (f64::from(MIN_PIXELS) / area).powf(0.5);
        width = (f64::from(width) * ratio) as c_int;
        height = (f64::from(height) * ratio) as c_int;
    }
    let mut bw = (f64::from(width) / f64::from(PATCH)).ceil() as c_int * PATCH;
    let mut bh = (f64::from(height) / f64::from(PATCH)).ceil() as c_int * PATCH;
    let (mut th, mut tw) = grid(bh, bw);
    if tokens_of(th, tw) > MAX_TOKENS {
        (bh, bw) = fit(height, width);
        (th, tw) = grid(bh, bw);
    }
    (bw, bh, th, tw)
}

/// Resizes `s` to fit inside `(bw, bh)` and centers it on a neutral gray canvas.
///
/// # Safety
/// `s.p` must point to `s.w * s.h * 3` readable RGB bytes.
unsafe fn pad(s: &Rgb, bw: c_int, bh: c_int) -> Rgb {
    let ir = f64::from(s.w) / f64::from(s.h);
    let dr = f64::from(bw) / f64::from(bh);
    let mut w = bw;
    let mut h = bh;
    let fit_h = (f64::from(s.h) / f64::from(s.w) * f64::from(bw)).round_ties_even() as c_int;
    if ir > dr && fit_h != bh {
        h = fit_h;
    }
    let fit_w = (f64::from(s.w) / f64::from(s.h) * f64::from(bh)).round_ties_even() as c_int;
    if ir < dr && fit_w != bw {
        w = fit_w;
    }
    // SAFETY: Caller supplies a valid RGB buffer matching `s.w` and `s.h`.
    let resized = unsafe { image_resize_rgb(s.p, s.w, s.h, w, h) };
    let r = Rgb { w, h, p: resized };
    if r.w == bw && r.h == bh {
        return r;
    }
    let out_bytes = (bw as usize) * (bh as usize) * RGB_CHANNELS;
    // SAFETY: Allocates `out_bytes` on the C heap, fills gray, copies centered rows, and frees `r.p`.
    unsafe {
        let out_ptr = xmalloc(out_bytes).cast::<u8>();
        ptr::write_bytes(out_ptr, PAD_GRAY, out_bytes);
        let x = if r.w != bw {
            (f64::from(bw - r.w) * 0.5).round_ties_even() as c_int
        } else {
            0
        };
        let y = if r.w != bw {
            0
        } else {
            (f64::from(bh - r.h) * 0.5).round_ties_even() as c_int
        };
        let row_bytes = (r.w as usize) * RGB_CHANNELS;
        for i in 0..r.h as usize {
            let dst = out_ptr.add(((y as usize + i) * (bw as usize) + (x as usize)) * RGB_CHANNELS);
            let src = r.p.add(i * row_bytes);
            ptr::copy_nonoverlapping(src, dst, row_bytes);
        }
        libc::free(r.p.cast::<c_void>());
        Rgb {
            w: bw,
            h: bh,
            p: out_ptr,
        }
    }
}

/// Rounds a float32 value to BF16 using round-to-nearest-even.
#[inline]
fn bf16(f: f32) -> u16 {
    let u = f.to_bits();
    (u.wrapping_add(BF16_ROUND_BIAS).wrapping_add((u >> 16) & 1) >> 16) as u16
}

/// Decodes and pads image bytes into `im`'s grid metadata, BF16 patches, and FNV-1a hash.
///
/// Returns `1` on success, or `0` with `*error` set when decoding or allocation fails.
///
/// # Safety
/// `im` and `error` must be valid writable pointers; `data` must cover `len` readable bytes
/// when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_open(
    im: *mut Media,
    data: *const c_void,
    len: usize,
    error: *mut *const c_char,
) -> c_int {
    let mut src_w: c_int = 0;
    let mut src_h: c_int = 0;
    // SAFETY: Caller supplies readable input bytes and writable output pointers.
    let src_ptr = unsafe { image_decode_rgb(data, len, &raw mut src_w, &raw mut src_h, error) };
    if src_ptr.is_null() {
        return 0;
    }
    let src = Rgb {
        w: src_w,
        h: src_h,
        p: src_ptr,
    };
    let (bw, bh, th, tw) = plan(src.w, src.h);
    // SAFETY: `src.p` holds `src.w * src.h * 3` bytes decoded by `image_decode_rgb`.
    let padded = unsafe {
        let out = pad(&src, bw, bh);
        libc::free(src.p.cast::<c_void>());
        out
    };
    let rgb = padded.p;

    let vh = bh / PATCH;
    let vw = bw / PATCH;
    let mut hash = FNV_OFFSET_BASIS;
    if len > 0 && !data.is_null() {
        // SAFETY: Caller guarantees `data` covers `len` readable bytes.
        let bytes = unsafe { core::slice::from_raw_parts(data.cast::<u8>(), len) };
        for &byte in bytes {
            hash = (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
        }
    }

    let num_patches = (vh as usize) * (vw as usize);
    let vit_k = VIT_K as usize;
    // SAFETY: `media_free` releases `im.patch` with `libc::free`.
    let patch =
        unsafe { libc::calloc(num_patches * vit_k, core::mem::size_of::<u16>()).cast::<u16>() };
    if patch.is_null() {
        // SAFETY: `rgb` is owned by this function and `error` is writable.
        unsafe {
            libc::free(rgb.cast::<c_void>());
            *error = c"the image patches do not fit in memory".as_ptr();
        }
        return 0;
    }

    let patch_side = PATCH as usize;
    let patch_area = patch_side * patch_side;
    let bw_u = bw as usize;
    let bh_u = bh as usize;
    let vw_u = vw as usize;
    // SAFETY: `rgb` has `bh * bw * 3` bytes and `patch` has `num_patches * vit_k` elements.
    unsafe {
        (*im).th = th;
        (*im).tw = tw;
        (*im).vh = vh;
        (*im).vw = vw;
        (*im).rows = ptr::null_mut();
        (*im).start = 0;
        (*im).ntokens = tokens_of(th, tw);
        (*im).hash = hash;
        (*im).patch = patch;
        for y in 0..bh_u {
            let py = y / patch_side;
            let ry = y % patch_side;
            for x in 0..bw_u {
                let p = py * vw_u + x / patch_side;
                let rx = x % patch_side;
                let rgb_base = (y * bw_u + x) * RGB_CHANNELS;
                for c in 0..RGB_CHANNELS {
                    let v = (f32::from(*rgb.add(rgb_base + c)) / PIXEL_MAX_F32 - 0.5) / 0.5;
                    let idx = p * vit_k + c * patch_area + ry * patch_side + rx;
                    *patch.add(idx) = bf16(v);
                }
            }
        }
        libc::free(rgb.cast::<c_void>());
    }
    1
}

/// Writes 2D vision RoPE angles for each patch of `im` into `cs` (32 cosines then 32 sines).
///
/// # Safety
/// `im` must point to a live initialized [`Media`], and `cs` must hold `im.vh * im.vw * 64`
/// writable `f32` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_rope(im: *const Media, cs: *mut f32) {
    let mut inv = [0.0f32; ROPE_AXIS_PAIRS];
    for (i, slot) in inv.iter_mut().enumerate() {
        *slot = 1.0f32 / ROPE_THETA.powf((2 * i) as f32 / ROPE_HALF_DIM as f32);
    }
    // SAFETY: Caller provides initialized `im` and writable `cs` sized for `vh * vw * 64` floats.
    unsafe {
        let vh = (*im).vh as usize;
        let vw = (*im).vw as usize;
        for ph in 0..vh {
            for pw in 0..vw {
                let row = cs.add((ph * vw + pw) * ROPE_ROW_FLOATS);
                for i in 0..ROPE_HALF_DIM {
                    let coord = if i < ROPE_AXIS_PAIRS { ph } else { pw } as f32;
                    let a = f64::from(coord * inv[i % ROPE_AXIS_PAIRS]);
                    *row.add(i) = a.cos() as f32;
                    *row.add(ROPE_HALF_DIM + i) = a.sin() as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::media::media_free;
    use crate::platform::image::image_encode_png;

    /// Non-padded value count inside one `3 x 14 x 14` image patch.
    const PATCH_VALUES: usize = RGB_CHANNELS * (PATCH as usize) * (PATCH as usize);

    /// Encodes a uniform gray PNG of `width` by `height` and opens it with [`image_open`].
    fn open_gray_png(im: &mut Media, width: c_int, height: c_int, level: u8) -> bool {
        let pixels = vec![level; (width as usize) * (height as usize) * RGB_CHANNELS];
        let mut png_len = 0usize;
        let mut encode_err: *const c_char = ptr::null();
        // SAFETY: `pixels` covers `width * height * 3` readable bytes; out params are writable.
        unsafe {
            let png = image_encode_png(
                pixels.as_ptr(),
                width,
                height,
                &raw mut png_len,
                &raw mut encode_err,
            );
            assert!(!png.is_null(), "cannot encode a PNG file");
            let mut open_err: *const c_char = ptr::null();
            let opened = image_open(
                ptr::from_mut(im),
                png.cast::<c_void>(),
                png_len,
                &raw mut open_err,
            );
            libc::free(png.cast::<c_void>());
            opened != 0 && open_err.is_null()
        }
    }

    /// Returns the expected BF16 bit pattern for an 8-bit pixel channel value.
    fn level_bits(level: u8) -> u16 {
        bf16((f32::from(level) / PIXEL_MAX_F32 - 0.5) / 0.5)
    }

    /// Reads the BF16 patch entry for channel `c` at pixel coordinate `(x, y)`.
    fn pixel(im: &Media, x: c_int, y: c_int, c: usize) -> u16 {
        let ps = PATCH as usize;
        let xu = x as usize;
        let yu = y as usize;
        let patch_idx = (yu / ps) * (im.vw as usize) + (xu / ps);
        let elem = patch_idx * (VIT_K as usize) + c * ps * ps + (yu % ps) * ps + (xu % ps);
        // SAFETY: Test passes in-bounds coordinates for an opened `Media`.
        unsafe { *im.patch.add(elem) }
    }

    /// Returns whether `im`'s token grid agrees with its patch grid.
    fn grids_agree(im: &Media) -> bool {
        im.th == (im.vh + 2) / 3
            && im.tw == (im.vw + 2) / 3
            && im.ntokens == im.th * (im.tw + 1) + SPAN_DELIMITER_TOKENS
    }

    /// Ports `tests/unit/deepseek_image.c`.
    #[test]
    fn deepseek_image_grid_padding_rope_and_errors() {
        let mut square = Media::default();
        assert!(open_gray_png(&mut square, 28, 28, 255), "small PNG opens");
        assert!(
            square.vh == square.vw
                && grids_agree(&square)
                && square.vh * square.vw * PATCH * PATCH >= MIN_PIXELS,
            "small square scales up to at least MIN_PIXELS"
        );
        let total = (square.vh as usize) * (square.vw as usize) * (VIT_K as usize);
        let white_bits = level_bits(255);
        // SAFETY: `square.patch` holds `total` initialized `u16` elements.
        let patch_slice = unsafe { core::slice::from_raw_parts(square.patch, total) };
        for (i, &val) in patch_slice.iter().enumerate() {
            if i % (VIT_K as usize) < PATCH_VALUES {
                assert_eq!(val, white_bits, "white image patches hold 1");
            } else {
                assert_eq!(val, 0, "patch tail is zero-padded to VIT_K");
            }
        }

        let mut wide = Media::default();
        assert!(open_gray_png(&mut wide, 56, 28, 255), "wide PNG opens");
        let width = wide.vw * PATCH;
        let height = wide.vh * PATCH;
        assert!(
            grids_agree(&wide) && (f64::from(width) / f64::from(height) - 2.0).abs() < 0.1,
            "wide image keeps its shape"
        );
        assert_eq!(pixel(&wide, 0, 0, 0), level_bits(PAD_GRAY));
        assert_eq!(pixel(&wide, width - 1, height - 1, 2), level_bits(PAD_GRAY));
        assert_eq!(pixel(&wide, width / 2, height / 2, 1), white_bits);

        let mut large = Media::default();
        assert!(open_gray_png(&mut large, 2000, 1000, 40), "large PNG opens");
        assert!(
            grids_agree(&large)
                && large.ntokens <= MAX_TOKENS
                && (f64::from(large.vw) / f64::from(large.vh) - 2.0).abs() < 0.1,
            "large image shrinks inside MAX_TOKENS at its aspect ratio"
        );

        let mut angles = vec![0.0f32; (large.vh as usize) * (large.vw as usize) * ROPE_ROW_FLOATS];
        // SAFETY: `angles` is sized to `large.vh * large.vw * 64` floats.
        unsafe { image_rope(&raw const large, angles.as_mut_ptr()) };
        for i in 0..ROPE_HALF_DIM {
            assert_eq!(angles[i].to_bits(), 1.0f32.to_bits());
            assert_eq!(angles[ROPE_HALF_DIM + i].to_bits(), 0.0f32.to_bits());
        }
        let turned_off = (large.vw as usize + 2) * ROPE_ROW_FLOATS;
        assert_eq!(
            angles[turned_off].to_bits(),
            (1.0f64.cos() as f32).to_bits()
        );
        assert_eq!(
            angles[turned_off + ROPE_HALF_DIM].to_bits(),
            (1.0f64.sin() as f32).to_bits()
        );
        assert_eq!(
            angles[turned_off + ROPE_AXIS_PAIRS].to_bits(),
            (2.0f64.cos() as f32).to_bits()
        );
        assert_eq!(
            angles[turned_off + ROPE_HALF_DIM + ROPE_AXIS_PAIRS].to_bits(),
            (2.0f64.sin() as f32).to_bits()
        );

        assert_ne!(square.hash, large.hash);
        let mut again = Media::default();
        assert!(open_gray_png(&mut again, 28, 28, 255));
        assert_eq!(again.hash, square.hash);

        let invalid = b"not an image";
        let mut none = Media::default();
        let mut err: *const c_char = ptr::null();
        // SAFETY: `invalid` holds valid readable bytes; `none` and `err` are writable.
        let ok = unsafe {
            image_open(
                &raw mut none,
                invalid.as_ptr().cast::<c_void>(),
                invalid.len(),
                &raw mut err,
            )
        };
        assert_eq!(ok, 0);
        assert!(!err.is_null());

        // SAFETY: Releases all opened `Media` buffers.
        unsafe {
            media_free(&raw mut square);
            media_free(&raw mut wide);
            media_free(&raw mut large);
            media_free(&raw mut again);
        }
    }
}
