//! Image decoding, resizing, hashing, and BF16 patch packing for LFM3-VL's vision tower.
//!
//! Matches `d1`'s `media.cap_pixels` (Pillow bicubic resize into the pixel budget) and
//! `Lfm3VlImageProcessor` (`smart_resize` onto multiples of a merged patch square with
//! torchvision bicubic resize, normalized to `[-1, 1]` and stored per spatial square).

use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;

use crate::engine::media::Media;
use crate::engine::resample::{ResampleFilter, WeightMode, resample_rgb, resize_rgb_pillow};
use crate::platform::image::image_decode_rgb;

use super::{
    LFM3_FRAMES, LFM3_IMAGE_MAX_PIXELS, LFM3_MERGE, LFM3_PATCH, LFM3_PATCH_VALUES,
    LFM3_RGB_CHANNELS,
};

/// Minimum pixel area after the processor's resize (`size.shortest_edge`).
const RESIZE_MIN_PIXELS: usize = 65_536;
/// Maximum pixel area after the processor's resize (`size.longest_edge`).
const RESIZE_MAX_PIXELS: usize = 16_777_216;
/// Maximum aspect ratio accepted between the longer and shorter image sides.
const MOST_SIDE_RATIO: f64 = 200.0;
/// Pixel side length of one token's merged square of patches.
const SQUARE: usize = LFM3_PATCH * LFM3_MERGE;
/// Pixel center and half-range mapping `[0, 255]` linearly onto `[-1, 1]`.
const CENTER: f32 = 127.5;
/// Rounding tie constant for round-to-nearest-even conversion from FP32 to BF16.
const BF16_ROUND_BIAS: u32 = 0x7fff;
/// Bit shift separating the BF16 upper half from the lower half of an FP32 word.
const BF16_SHIFT: u32 = 16;
/// FNV-1a 64-bit offset basis used to hash raw input file bytes.
const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;
/// FNV-1a 64-bit prime multiplier used to hash raw input file bytes.
const FNV_PRIME: u64 = 1_099_511_628_211;
/// Static error string returned when an image's aspect ratio exceeds `MOST_SIDE_RATIO`.
const SIDE_RATIO_ERROR: &CStr = c"the image's sides differ more than 200 times";
/// Static error string returned when patch storage cannot be allocated.
const OOM_ERROR: &CStr = c"the image patches do not fit in memory";

/// Owned C-heap byte buffer released with `libc::free` on drop.
struct CBytes {
    /// Non-null C-heap pointer, or null when empty.
    ptr: *mut u8,
    /// Valid byte length accessible at `ptr`.
    len: usize,
}

impl CBytes {
    /// Returns the mapped byte slice for this buffer.
    fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` owns `self.len` readable bytes from `image_decode_rgb`.
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for CBytes {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated on the C heap by `image_decode_rgb`.
            unsafe { libc::free(self.ptr.cast::<c_void>()) };
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Storage holding row-major 8-bit RGB pixels without copying untouched decoded buffers.
enum RgbStorage {
    /// Original C-heap buffer returned by `image_decode_rgb`.
    Decoded(CBytes),
    /// Resized RGB buffer allocated in Rust.
    Resized(Vec<u8>),
}

impl RgbStorage {
    /// Returns the packed RGB byte slice.
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Decoded(buf) => buf.as_slice(),
            Self::Resized(vec) => vec.as_slice(),
        }
    }
}

/// Row-major 8-bit RGB image with its pixel dimensions.
struct Rgb {
    /// Image width in pixels.
    width: usize,
    /// Image height in pixels.
    height: usize,
    /// Packed `width * height * LFM3_RGB_CHANNELS` pixel buffer.
    pixels: RgbStorage,
}

/// Shrinks `image` to fit within `LFM3_IMAGE_MAX_PIXELS` using Pillow's bicubic filter,
/// releasing the original pixels immediately when resizing runs.
fn cap_pixels(image: Rgb) -> Rgb {
    let area = (image.width as f64) * (image.height as f64);
    if area <= LFM3_IMAGE_MAX_PIXELS as f64 {
        return image;
    }
    let scale = (LFM3_IMAGE_MAX_PIXELS as f64 / area).sqrt();
    let width = ((image.width as f64 * scale) as usize).max(1);
    let height = ((image.height as f64 * scale) as usize).max(1);
    let resized = resize_rgb_pillow(
        image.pixels.as_slice(),
        image.width,
        image.height,
        width,
        height,
        ResampleFilter::Bicubic,
    );
    drop(image);
    Rgb {
        width,
        height,
        pixels: RgbStorage::Resized(resized),
    }
}

/// Computes `smart_resize` target dimensions as multiples of `SQUARE` using round-ties-to-even,
/// scaled to stay within `[RESIZE_MIN_PIXELS, RESIZE_MAX_PIXELS]`.
///
/// Returns `None` if either side is zero or the aspect ratio exceeds `MOST_SIDE_RATIO`.
fn fit_sides(width: usize, height: usize) -> Option<(usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let longer = width.max(height);
    let shorter = width.min(height);
    if (longer as f64) / (shorter as f64) > MOST_SIDE_RATIO {
        return None;
    }
    let square_f = SQUARE as f64;
    let width_f = width as f64;
    let height_f = height as f64;
    let mut w = (width_f / square_f).round_ties_even() as usize * SQUARE;
    let mut h = (height_f / square_f).round_ties_even() as usize * SQUARE;
    let area = (w as f64) * (h as f64);
    if area > RESIZE_MAX_PIXELS as f64 {
        let beta = (height_f * width_f / RESIZE_MAX_PIXELS as f64).sqrt();
        w = ((width_f / beta / square_f).floor() as usize * SQUARE).max(SQUARE);
        h = ((height_f / beta / square_f).floor() as usize * SQUARE).max(SQUARE);
    } else if area < RESIZE_MIN_PIXELS as f64 {
        let beta = (RESIZE_MIN_PIXELS as f64 / (height_f * width_f)).sqrt();
        w = (width_f * beta / square_f).ceil() as usize * SQUARE;
        h = (height_f * beta / square_f).ceil() as usize * SQUARE;
    }
    Some((w, h))
}

/// Rounds `value` to a BF16 bit pattern using round-to-nearest with ties to even.
pub(super) fn round_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits
        .wrapping_add(BF16_ROUND_BIAS)
        .wrapping_add((bits >> BF16_SHIFT) & 1)
        >> BF16_SHIFT;
    rounded as u16
}

/// Computes the 64-bit FNV-1a hash of `bytes`.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Decodes and prepares `len` encoded image bytes at `data` into `im` (grids, BF16 patches,
/// and FNV-1a file hash). Returns `1` on success, or `0` with `*error` set on failure.
///
/// # Safety
/// `im` and `error` must point to live writable locations. When `len > 0`, `data` must point
/// to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lfm3_image_open(
    im: *mut Media,
    data: *const c_void,
    len: usize,
    error: *mut *const c_char,
) -> c_int {
    let mut raw_w: c_int = 0;
    let mut raw_h: c_int = 0;
    // SAFETY: Caller passes valid `data[..len]` and writable `error`; `raw_w`/`raw_h` are local.
    let decoded_ptr = unsafe { image_decode_rgb(data, len, &raw mut raw_w, &raw mut raw_h, error) };
    if decoded_ptr.is_null() {
        return 0;
    }
    let decoded_w = raw_w.max(0) as usize;
    let decoded_h = raw_h.max(0) as usize;
    let decoded_len = decoded_w
        .saturating_mul(decoded_h)
        .saturating_mul(LFM3_RGB_CHANNELS);
    let capped = cap_pixels(Rgb {
        width: decoded_w,
        height: decoded_h,
        pixels: RgbStorage::Decoded(CBytes {
            ptr: decoded_ptr,
            len: decoded_len,
        }),
    });
    let Some((fit_w, fit_h)) = fit_sides(capped.width, capped.height) else {
        // SAFETY: Caller provides a writable `error` pointer; `SIDE_RATIO_ERROR` is `'static`.
        unsafe { *error = SIDE_RATIO_ERROR.as_ptr() };
        return 0;
    };
    let rgb = if fit_w == capped.width && fit_h == capped.height {
        capped.pixels
    } else {
        let resized = resample_rgb(
            capped.pixels.as_slice(),
            capped.width,
            capped.height,
            fit_w,
            fit_h,
            ResampleFilter::Bicubic,
            WeightMode::Torch,
        );
        drop(capped);
        RgbStorage::Resized(resized)
    };

    let vh = fit_h / LFM3_PATCH;
    let vw = fit_w / LFM3_PATCH;
    let th = vh / LFM3_MERGE;
    let tw = vw / LFM3_MERGE;
    let ntokens = th * tw;
    let input_bytes = if data.is_null() || len == 0 {
        &[][..]
    } else {
        // SAFETY: Caller supplies `len` readable bytes at `data`.
        unsafe { core::slice::from_raw_parts(data.cast::<u8>(), len) }
    };
    let hash = fnv1a(input_bytes);

    let patch_ptr = vh
        .checked_mul(vw)
        .and_then(|n| n.checked_mul(LFM3_PATCH_VALUES))
        .map_or(ptr::null_mut(), |total| {
            // SAFETY: Allocates zeroed C-heap array matching `media_free`'s `libc::free`.
            unsafe { libc::calloc(total, size_of::<u16>()).cast::<u16>() }
        });
    if patch_ptr.is_null() {
        // SAFETY: Caller provides writable `im` and `error`; mirrors C partial field write on OOM.
        unsafe {
            (*im).vh = vh as c_int;
            (*im).vw = vw as c_int;
            (*im).th = th as c_int;
            (*im).tw = tw as c_int;
            (*im).ntokens = ntokens as c_int;
            (*im).rows = ptr::null_mut();
            (*im).start = 0;
            (*im).hash = hash;
            (*im).patch = ptr::null_mut();
            *error = OOM_ERROR.as_ptr();
        }
        return 0;
    }

    let total_values = vh * vw * LFM3_PATCH_VALUES;
    // SAFETY: `patch_ptr` was just allocated via `calloc(total_values, size_of::<u16>())`.
    let patch_slice = unsafe { core::slice::from_raw_parts_mut(patch_ptr, total_values) };
    let rgb_pixels = rgb.as_slice().as_chunks::<LFM3_RGB_CHANNELS>().0;
    let squares_w = vw / LFM3_MERGE;
    let square_patches = LFM3_MERGE * LFM3_MERGE;
    let frame_pixels = LFM3_PATCH * LFM3_PATCH;

    // Group each `LFM3_MERGE x LFM3_MERGE` square of patches consecutively; each patch stores
    // channels in turn, each repeated across `LFM3_FRAMES` frames of `LFM3_PATCH x LFM3_PATCH`.
    for y in 0..fit_h {
        let gy = y / LFM3_PATCH;
        let sq_row = (gy / LFM3_MERGE) * squares_w;
        let in_sq_row = (gy % LFM3_MERGE) * LFM3_MERGE;
        let py = (y % LFM3_PATCH) * LFM3_PATCH;
        let row_offset = y * fit_w;
        for x in 0..fit_w {
            let gx = x / LFM3_PATCH;
            let patch_index =
                (sq_row + gx / LFM3_MERGE) * square_patches + in_sq_row + gx % LFM3_MERGE;
            let at = py + x % LFM3_PATCH;
            let pixel = rgb_pixels[row_offset + x];
            let dst_base = patch_index * LFM3_PATCH_VALUES;
            let dst = &mut patch_slice[dst_base..dst_base + LFM3_PATCH_VALUES];
            for (c, &level) in pixel.iter().enumerate() {
                let value = round_to_bf16((f32::from(level) - CENTER) / CENTER);
                for f in 0..LFM3_FRAMES {
                    dst[(c * LFM3_FRAMES + f) * frame_pixels + at] = value;
                }
            }
        }
    }

    // SAFETY: Caller supplies a live writable `Media` pointer.
    unsafe {
        (*im).vh = vh as c_int;
        (*im).vw = vw as c_int;
        (*im).th = th as c_int;
        (*im).tw = tw as c_int;
        (*im).ntokens = ntokens as c_int;
        (*im).rows = ptr::null_mut();
        (*im).start = 0;
        (*im).hash = hash;
        (*im).patch = patch_ptr;
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::media::media_free;

    /// BMP file header byte size.
    const BMP_FILE_HEADER_BYTES: usize = 14;
    /// BMP BITMAPINFOHEADER byte size.
    const BMP_INFO_HEADER_BYTES: usize = 40;
    /// Byte alignment required for each BMP scanline.
    const BMP_ROW_ALIGN: usize = 4;
    /// Color planes stored in the 24-bit BMP header.
    const BMP_PLANES: u16 = 1;
    /// Bits per pixel stored in the 24-bit BMP header.
    const BMP_BITS_PER_PIXEL: u16 = 24;
    /// Pixels per meter matching 72 DPI in the reference BMP generator.
    const BMP_PPM_72_DPI: u32 = 2835;
    /// Maximum 8-bit color channel intensity.
    const MAX_CHANNEL: usize = 255;

    /// Expected patch grid and resized-pixel FNV-1a hash for one reference image size.
    struct ImageCase {
        /// Input BMP width in pixels.
        width: usize,
        /// Input BMP height in pixels.
        height: usize,
        /// Expected patch grid width (`vw`).
        grid_w: c_int,
        /// Expected patch grid height (`vh`).
        grid_h: c_int,
        /// Reference FNV-1a hash of the resized RGB bytes produced by LiquidAI's processor.
        pixels_hash: u64,
    }

    /// Reference test images covering pixel-cap shrink, min-pixel grow, exact grid, and even tie.
    const IMAGE_CASES: [ImageCase; 4] = [
        // Over budget: capped to 1810 x 905, then resized to 1824 x 896.
        ImageCase {
            width: 2000,
            height: 1000,
            grid_w: 114,
            grid_h: 56,
            pixels_hash: 14_463_176_760_598_286_730,
        },
        // Under processor minimum: resized up to 320 x 224.
        ImageCase {
            width: 200,
            height: 150,
            grid_w: 20,
            grid_h: 14,
            pixels_hash: 12_191_839_527_666_251_017,
        },
        // Already aligned to the grid: kept unchanged.
        ImageCase {
            width: 512,
            height: 384,
            grid_w: 32,
            grid_h: 24,
            pixels_hash: 10_642_681_553_009_516_710,
        },
        // 12.5 and 6.5 squares of 32 pixels: rounded to even 12 and 6.
        ImageCase {
            width: 400,
            height: 208,
            grid_w: 24,
            grid_h: 12,
            pixels_hash: 5_321_428_952_103_445_155,
        },
    ];

    /// Builds a 24-bit deterministic pattern BMP matching `tests/bmp.h`.
    fn make_test_bmp(width: usize, height: usize) -> Vec<u8> {
        let row = (width * LFM3_RGB_CHANNELS).next_multiple_of(BMP_ROW_ALIGN);
        let data_bytes = row * height;
        let start = BMP_FILE_HEADER_BYTES + BMP_INFO_HEADER_BYTES;
        let total = start + data_bytes;
        let mut file = vec![0u8; total];
        file[0] = b'B';
        file[1] = b'M';
        file[2..6].copy_from_slice(&(total as u32).to_le_bytes());
        file[10..14].copy_from_slice(&(start as u32).to_le_bytes());
        let head = &mut file[BMP_FILE_HEADER_BYTES..start];
        head[0..4].copy_from_slice(&(BMP_INFO_HEADER_BYTES as u32).to_le_bytes());
        head[4..8].copy_from_slice(&(width as u32).to_le_bytes());
        head[8..12].copy_from_slice(&(height as u32).to_le_bytes());
        head[12..14].copy_from_slice(&BMP_PLANES.to_le_bytes());
        head[14..16].copy_from_slice(&BMP_BITS_PER_PIXEL.to_le_bytes());
        head[20..24].copy_from_slice(&(data_bytes as u32).to_le_bytes());
        head[24..28].copy_from_slice(&BMP_PPM_72_DPI.to_le_bytes());
        head[28..32].copy_from_slice(&BMP_PPM_72_DPI.to_le_bytes());
        for y in 0..height {
            let line_start = start + (height - 1 - y) * row;
            let line = &mut file[line_start..line_start + width * LFM3_RGB_CHANNELS];
            let green = (y * MAX_CHANNEL / (height - 1)) as u8;
            for (x, pixel) in line
                .as_chunks_mut::<LFM3_RGB_CHANNELS>()
                .0
                .iter_mut()
                .enumerate()
            {
                pixel[0] = ((x / 7) * 37 + (y / 5) * 91 + ((x * y) % 13) * 11) as u8;
                pixel[1] = green;
                pixel[2] = (x * MAX_CHANNEL / (width - 1)) as u8;
            }
        }
        file
    }

    /// Recovers the 8-bit pixel level encoded in a normalized BF16 patch value.
    fn level_of(value: u16) -> u8 {
        let f = f32::from_bits(u32::from(value) << BF16_SHIFT);
        (f * CENTER + CENTER).round_ties_even() as u8
    }

    /// Reads back packed patches in row-major RGB order and returns their FNV-1a hash plus
    /// whether every temporal frame in every patch matches frame 0.
    fn hash_pixels(im: &Media) -> (u64, bool) {
        let vw = im.vw as usize;
        let vh = im.vh as usize;
        let w = vw * LFM3_PATCH;
        let h = vh * LFM3_PATCH;
        let frame_pixels = LFM3_PATCH * LFM3_PATCH;
        let squares_w = vw / LFM3_MERGE;
        let square_patches = LFM3_MERGE * LFM3_MERGE;
        // SAFETY: `im` holds `vh * vw * LFM3_PATCH_VALUES` initialized BF16 values.
        let patches = unsafe { core::slice::from_raw_parts(im.patch, vh * vw * LFM3_PATCH_VALUES) };
        let mut hash = FNV_OFFSET;
        let mut frames_agree = true;
        for y in 0..h {
            let gy = y / LFM3_PATCH;
            for x in 0..w {
                let gx = x / LFM3_PATCH;
                let patch_index = ((gy / LFM3_MERGE) * squares_w + gx / LFM3_MERGE)
                    * square_patches
                    + (gy % LFM3_MERGE) * LFM3_MERGE
                    + gx % LFM3_MERGE;
                let patch = &patches
                    [patch_index * LFM3_PATCH_VALUES..(patch_index + 1) * LFM3_PATCH_VALUES];
                let at = (y % LFM3_PATCH) * LFM3_PATCH + x % LFM3_PATCH;
                for c in 0..LFM3_RGB_CHANNELS {
                    let first = patch[c * LFM3_FRAMES * frame_pixels + at];
                    for f in 1..LFM3_FRAMES {
                        frames_agree &= patch[(c * LFM3_FRAMES + f) * frame_pixels + at] == first;
                    }
                    hash = (hash ^ u64::from(level_of(first))).wrapping_mul(FNV_PRIME);
                }
            }
        }
        (hash, frames_agree)
    }

    /// Opens a generated `width x height` pattern BMP via `lfm3_image_open`.
    fn open_bmp(im: &mut Media, width: usize, height: usize) -> (bool, *const c_char) {
        let bmp = make_test_bmp(width, height);
        let mut error: *const c_char = ptr::null();
        // SAFETY: `im` and `error` are live stack slots; `bmp` owns `bmp.len()` readable bytes.
        let opened = unsafe {
            lfm3_image_open(im, bmp.as_ptr().cast::<c_void>(), bmp.len(), &raw mut error)
        };
        (opened != 0, error)
    }

    #[test]
    fn image_open_matches_processor_and_rejects_invalid() {
        let mut file_hashes = [0u64; IMAGE_CASES.len()];
        for (idx, case) in IMAGE_CASES.iter().enumerate() {
            let mut im = Media::default();
            let (opened, error) = open_bmp(&mut im, case.width, case.height);
            assert!(
                opened && error.is_null(),
                "{}x{} failed",
                case.width,
                case.height
            );
            assert_eq!(im.vw, case.grid_w);
            assert_eq!(im.vh, case.grid_h);
            assert_eq!(im.tw, im.vw / LFM3_MERGE as c_int);
            assert_eq!(im.th, im.vh / LFM3_MERGE as c_int);
            assert_eq!(im.ntokens, im.tw * im.th);
            let (hash, frames_agree) = hash_pixels(&im);
            assert_eq!(hash, case.pixels_hash);
            assert!(frames_agree);
            file_hashes[idx] = im.hash;
            // SAFETY: `im` was initialized by `lfm3_image_open`.
            unsafe { media_free(&raw mut im) };
        }
        assert_ne!(file_hashes[0], file_hashes[1]);
        assert_ne!(file_hashes[1], file_hashes[2]);
        assert_ne!(file_hashes[2], file_hashes[3]);

        let mut extreme = Media::default();
        let (opened, error) = open_bmp(&mut extreme, 2010, 10);
        assert!(!opened);
        assert!(!error.is_null());
        // SAFETY: `error` points to `SIDE_RATIO_ERROR` on aspect-ratio refusal.
        let msg = unsafe { CStr::from_ptr(error) };
        assert_eq!(msg, SIDE_RATIO_ERROR);

        let mut invalid = Media::default();
        let mut junk_error: *const c_char = ptr::null();
        let junk = b"not an image\0";
        // SAFETY: Valid pointers and byte slice length.
        let ok = unsafe {
            lfm3_image_open(
                &raw mut invalid,
                junk.as_ptr().cast::<c_void>(),
                junk.len(),
                &raw mut junk_error,
            )
        };
        assert_eq!(ok, 0);
        assert!(!junk_error.is_null());
    }

    #[test]
    fn fit_sides_clamps_bounds_and_aspect_ratio() {
        assert_eq!(fit_sides(0, 64), None);
        assert_eq!(fit_sides(64, 0), None);
        assert_eq!(fit_sides(2001, 10), None);
        assert!(fit_sides(2000, 10).is_some());
        assert_eq!(fit_sides(400, 208), Some((384, 192)));
        assert_eq!(fit_sides(8192, 8192), Some((4096, 4096)));
    }
}
