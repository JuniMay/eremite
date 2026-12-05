//! Image decoding and encoding via macOS ImageIO/CoreGraphics, `libjpeg-turbo`
//! (through the `setjmp`-safe `core/objc/jpeg.c` shim), and `libwebp`.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr;

use crate::base::die_msg;

/// Smallest accepted JPEG and WebP encoding quality value.
pub const IMAGE_QUALITY_MIN: i32 = 0;
/// Largest accepted JPEG and WebP encoding quality value.
pub const IMAGE_QUALITY_MAX: i32 = 100;
/// Maximum accepted pixel count (twice Pillow's `MAX_IMAGE_PIXELS`).
const MAX_IMAGE_PIXELS: f64 = 178_956_970.0;
/// Maximum dimension supported by `libwebp` (`WEBP_MAX_DIMENSION`).
const WEBP_MAX_DIMENSION: i32 = 16_383;
/// Channels per 8-bit RGB pixel.
const RGB_CHANNELS: usize = 3;
/// Channels per 8-bit RGBA pixel.
const RGBA_CHANNELS: usize = 4;
/// Bits per sRGB channel when encoding PNG images.
const CHANNEL_BITS: usize = 8;

/// Standard 8-byte PNG signature.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
/// Byte width of PNG length, chunk type, and CRC-32 fields.
const PNG_FIELD_BYTES: usize = 4;
/// Total per-chunk PNG framing overhead (`length + type + crc`).
const PNG_CHUNK_OVERHEAD: usize = 3 * PNG_FIELD_BYTES;
/// Reversed IEEE CRC-32 polynomial used in PNG chunks.
const PNG_CRC_POLYNOMIAL: u32 = 0xEDB8_8320;
/// Leading 3-byte JPEG SOI + marker prefix.
const JPEG_MAGIC: [u8; 3] = [0xFF, 0xD8, 0xFF];

/// CoreGraphics color space model constants verified against macOS SDK headers.
const CG_COLOR_MODEL_UNKNOWN: i32 = -1;
const CG_COLOR_MODEL_MONOCHROME: i32 = 0;
const CG_COLOR_MODEL_RGB: i32 = 1;
const CG_COLOR_MODEL_INDEXED: i32 = 5;

/// CoreGraphics bitmap info masks and flags verified against macOS SDK headers.
const CG_BITMAP_ALPHA_MASK: u32 = 0x1f;
const CG_BITMAP_FLOAT_COMPONENTS: u32 = 0x100;
const CG_BITMAP_BYTE_ORDER_MASK: u32 = 0x7000;
const CG_BITMAP_BYTE_ORDER_16_LITTLE: u32 = 0x1000;
const CG_BITMAP_BYTE_ORDER_32_LITTLE: u32 = 0x2000;
const CG_BITMAP_BYTE_ORDER_32_BIG: u32 = 0x4000;

/// CoreGraphics alpha info values verified against macOS SDK headers.
const CG_ALPHA_NONE: u32 = 0;
const CG_ALPHA_PREMUL_LAST: u32 = 1;
const CG_ALPHA_PREMUL_FIRST: u32 = 2;
const CG_ALPHA_LAST: u32 = 3;
const CG_ALPHA_FIRST: u32 = 4;
const CG_ALPHA_NONE_SKIP_LAST: u32 = 5;
const CG_ALPHA_NONE_SKIP_FIRST: u32 = 6;
const CG_ALPHA_ONLY: u32 = 7;

/// `kCGRenderingIntentDefault`.
const CG_RENDERING_INTENT_DEFAULT: i32 = 0;
/// `kCFNumberIntType` verified against macOS SDK headers.
const CF_NUMBER_INT_TYPE: isize = 9;
/// `kCFStringEncodingUTF8`.
const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

/// `CGRect` layout matching CoreGraphics on 64-bit macOS.
#[repr(C)]
#[derive(Clone, Copy)]
struct CgRect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

unsafe extern "C" {
    static kCGColorSpaceSRGB: *const c_void;
    static kCGImagePropertyPixelWidth: *const c_void;
    static kCGImagePropertyPixelHeight: *const c_void;

    fn xmalloc(n: usize) -> *mut c_void;

    fn eremite_jpeg_decode_rgb(
        bytes: *const c_void,
        len: usize,
        width: *mut c_int,
        height: *mut c_int,
        err: *mut *const c_char,
    ) -> *mut u8;
    fn eremite_jpeg_encode_rgb(
        pixels: *const u8,
        width: c_int,
        height: c_int,
        quality: c_int,
        length: *mut usize,
        err: *mut *const c_char,
    ) -> *mut u8;

    fn WebPEncodeRGB(
        rgb: *const u8,
        width: c_int,
        height: c_int,
        stride: c_int,
        quality_factor: f32,
        output: *mut *mut u8,
    ) -> usize;
    fn WebPEncodeRGBA(
        rgba: *const u8,
        width: c_int,
        height: c_int,
        stride: c_int,
        quality_factor: f32,
        output: *mut *mut u8,
    ) -> usize;
    fn WebPFree(ptr: *mut c_void);

    fn CFDataCreate(alloc: *const c_void, bytes: *const u8, length: isize) -> *const c_void;
    fn CFDataCreateMutable(alloc: *const c_void, capacity: isize) -> *mut c_void;
    fn CFDataGetLength(data: *const c_void) -> isize;
    fn CFDataGetBytePtr(data: *const c_void) -> *const u8;
    fn CFStringCreateWithCString(
        alloc: *const c_void,
        c_str: *const c_char,
        encoding: u32,
    ) -> *const c_void;
    fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
    fn CFNumberGetValue(number: *const c_void, kind: isize, out: *mut c_void) -> u8;
    fn CFRelease(cf: *const c_void);

    fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *const c_void;
    fn CGImageSourceGetCount(src: *const c_void) -> usize;
    fn CGImageSourceCreateImageAtIndex(
        src: *const c_void,
        index: usize,
        options: *const c_void,
    ) -> *const c_void;
    fn CGImageSourceCopyPropertiesAtIndex(
        src: *const c_void,
        index: usize,
        options: *const c_void,
    ) -> *const c_void;

    fn CGImageDestinationCreateWithData(
        data: *mut c_void,
        uti: *const c_void,
        count: usize,
        options: *const c_void,
    ) -> *mut c_void;
    fn CGImageDestinationAddImage(
        dest: *mut c_void,
        image: *const c_void,
        properties: *const c_void,
    );
    fn CGImageDestinationFinalize(dest: *mut c_void) -> bool;

    fn CGColorSpaceCreateWithName(name: *const c_void) -> *const c_void;
    fn CGColorSpaceRelease(cs: *const c_void);
    fn CGColorSpaceGetModel(cs: *const c_void) -> i32;
    fn CGColorSpaceGetBaseColorSpace(cs: *const c_void) -> *const c_void;
    fn CGColorSpaceGetColorTableCount(cs: *const c_void) -> usize;
    fn CGColorSpaceGetColorTable(cs: *const c_void, table: *mut u8);

    fn CGDataProviderCopyData(provider: *const c_void) -> *const c_void;
    fn CGDataProviderCreateWithData(
        info: *mut c_void,
        data: *const c_void,
        size: usize,
        release: *const c_void,
    ) -> *const c_void;
    fn CGDataProviderRelease(provider: *const c_void);

    fn CGImageCreate(
        width: usize,
        height: usize,
        bits_per_component: usize,
        bits_per_pixel: usize,
        bytes_per_row: usize,
        space: *const c_void,
        bitmap_info: u32,
        provider: *const c_void,
        decode: *const f64,
        should_interpolate: bool,
        intent: i32,
    ) -> *const c_void;
    fn CGImageRelease(img: *const c_void);
    fn CGImageGetWidth(img: *const c_void) -> usize;
    fn CGImageGetHeight(img: *const c_void) -> usize;
    fn CGImageGetColorSpace(img: *const c_void) -> *const c_void;
    fn CGImageGetBitmapInfo(img: *const c_void) -> u32;
    fn CGImageGetAlphaInfo(img: *const c_void) -> u32;
    fn CGImageGetBitsPerComponent(img: *const c_void) -> usize;
    fn CGImageGetBitsPerPixel(img: *const c_void) -> usize;
    fn CGImageGetBytesPerRow(img: *const c_void) -> usize;
    fn CGImageGetDataProvider(img: *const c_void) -> *const c_void;

    fn CGBitmapContextCreate(
        data: *mut c_void,
        width: usize,
        height: usize,
        bits_per_component: usize,
        bytes_per_row: usize,
        space: *const c_void,
        bitmap_info: u32,
    ) -> *mut c_void;
    fn CGContextDrawImage(ctx: *mut c_void, rect: CgRect, img: *const c_void);
    fn CGContextRelease(ctx: *mut c_void);
}

/// Computes the PNG chunk CRC-32 checksum over `bytes`.
fn png_crc(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ PNG_CRC_POLYNOMIAL
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Validates PNG chunk framing, CRC-32 checksums, and terminating `IEND` chunk.
/// Returns `Ok(())` for valid PNG files and for non-PNG data.
pub fn validate_png(bytes: &[u8]) -> Result<(), &'static CStr> {
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..PNG_SIGNATURE.len()] != PNG_SIGNATURE {
        return Ok(());
    }
    let mut at = PNG_SIGNATURE.len();
    while bytes.len() - at >= PNG_CHUNK_OVERHEAD {
        let chunk_len =
            u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        if chunk_len > bytes.len() - at - PNG_CHUNK_OVERHEAD {
            break;
        }
        let body_start = at + PNG_FIELD_BYTES;
        let body_end = body_start + PNG_FIELD_BYTES + chunk_len;
        let expected_crc = u32::from_be_bytes([
            bytes[body_end],
            bytes[body_end + 1],
            bytes[body_end + 2],
            bytes[body_end + 3],
        ]);
        if png_crc(&bytes[body_start..body_end]) != expected_crc {
            break;
        }
        if &bytes[body_start..body_start + PNG_FIELD_BYTES] == b"IEND" {
            return Ok(());
        }
        at += PNG_CHUNK_OVERHEAD + chunk_len;
    }
    Err(c"the PNG file is cut short or damaged")
}

/// Copies direct pixel representations (RGB/mono/indexed, 8/16-bit) matching
/// Pillow's `convert("RGB")` without compositing alpha. Returns `false` for
/// other layouts so the caller draws through sRGB `CGContext`.
unsafe fn extract_raw_rgb(img: *const c_void, out: &mut [u8], w: usize, h: usize) -> bool {
    // SAFETY: Caller supplies a live `CGImageRef` and `out.len() >= w * h * 3`.
    unsafe {
        let cs = CGImageGetColorSpace(img);
        let model = if cs.is_null() {
            CG_COLOR_MODEL_UNKNOWN
        } else {
            CGColorSpaceGetModel(cs)
        };
        let info = CGImageGetBitmapInfo(img);
        let alpha = info & CG_BITMAP_ALPHA_MASK;
        let bpc = CGImageGetBitsPerComponent(img);
        let bpp = CGImageGetBitsPerPixel(img);
        let stride = CGImageGetBytesPerRow(img);
        let indexed = model == CG_COLOR_MODEL_INDEXED;
        let color = if model == CG_COLOR_MODEL_RGB {
            3usize
        } else if model == CG_COLOR_MODEL_MONOCHROME || indexed {
            1usize
        } else {
            0usize
        };
        let extra = usize::from(alpha != CG_ALPHA_NONE);
        if color == 0
            || (info & CG_BITMAP_FLOAT_COMPONENTS) != 0
            || alpha == CG_ALPHA_ONLY
            || bpp != (color + extra) * bpc
        {
            return false;
        }
        let valid_bpc = if indexed {
            extra == 0 && matches!(bpc, 1 | 2 | 4 | 8)
        } else {
            matches!(bpc, 8 | 16)
        };
        if !valid_bpc {
            return false;
        }
        let mut table = [0u8; 256 * 3];
        if indexed {
            let base = CGColorSpaceGetBaseColorSpace(cs);
            if base.is_null()
                || CGColorSpaceGetModel(base) != CG_COLOR_MODEL_RGB
                || CGColorSpaceGetColorTableCount(cs) > 256
            {
                return false;
            }
            CGColorSpaceGetColorTable(cs, table.as_mut_ptr());
        }
        let data = CGDataProviderCopyData(CGImageGetDataProvider(img));
        if data.is_null() {
            return false;
        }
        let data_len = usize::try_from(CFDataGetLength(data)).unwrap_or(0);
        let min_len = stride
            .saturating_mul(h.saturating_sub(1))
            .saturating_add((w * bpp).div_ceil(8));
        if data_len < min_len {
            CFRelease(data);
            return false;
        }
        let src = core::slice::from_raw_parts(CFDataGetBytePtr(data), data_len);
        let order = info & CG_BITMAP_BYTE_ORDER_MASK;
        let first = matches!(
            alpha,
            CG_ALPHA_FIRST | CG_ALPHA_PREMUL_FIRST | CG_ALPHA_NONE_SKIP_FIRST
        );
        let premul = matches!(alpha, CG_ALPHA_PREMUL_FIRST | CG_ALPHA_PREMUL_LAST);
        let comps = color + extra;
        let elem_bytes = bpc / 8;
        let reversed = bpc == 8
            && ((bpp == 32 && order == CG_BITMAP_BYTE_ORDER_32_LITTLE)
                || (bpp == 16 && order == CG_BITMAP_BYTE_ORDER_16_LITTLE));
        let little = bpc == 16 && order == CG_BITMAP_BYTE_ORDER_16_LITTLE;

        for y in 0..h {
            let row = &src[y * stride..];
            for x in 0..w {
                let dst = &mut out[(y * w + x) * 3..(y * w + x) * 3 + 3];
                if indexed {
                    let bit = x * bpc;
                    let idx =
                        ((row[bit / 8] >> (8 - bpc - bit % 8)) as usize) & ((1usize << bpc) - 1);
                    dst.copy_from_slice(&table[idx * 3..idx * 3 + 3]);
                    continue;
                }
                let mut v = [0i32; 4];
                for (c, slot) in v.iter_mut().enumerate().take(comps) {
                    let comp_idx = if reversed { comps - 1 - c } else { c };
                    let off = (x * comps + comp_idx) * elem_bytes;
                    let u = if elem_bytes == 1 {
                        i32::from(row[off])
                    } else if little {
                        i32::from(row[off]) | (i32::from(row[off + 1]) << 8)
                    } else {
                        (i32::from(row[off]) << 8) | i32::from(row[off + 1])
                    };
                    *slot = if elem_bytes == 1 {
                        u
                    } else if color == 1 && extra == 0 {
                        u.min(255)
                    } else {
                        u >> 8
                    };
                }
                let a = if extra != 0 {
                    v[if first { 0 } else { color }]
                } else {
                    255
                };
                let base_c = usize::from(extra != 0 && first);
                for (c, slot) in dst.iter_mut().enumerate() {
                    let mut u = v[base_c + if color == 3 { c } else { 0 }];
                    if premul {
                        u = if a != 0 { (u * 255 + a / 2) / a } else { 0 };
                    }
                    *slot = u.clamp(0, 255) as u8;
                }
            }
        }
        CFRelease(data);
        true
    }
}

/// Fallback decoder that rasterizes CMYK, floating-point, or packed images into sRGB.
unsafe fn draw_srgb(img: *const c_void, out: &mut [u8], w: usize, h: usize) {
    // SAFETY: Caller supplies a live `CGImageRef` and `out.len() >= w * h * 3`.
    unsafe {
        let cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        let mut rgba = vec![0u8; w * h * RGBA_CHANNELS];
        let ctx = CGBitmapContextCreate(
            rgba.as_mut_ptr().cast::<c_void>(),
            w,
            h,
            CHANNEL_BITS,
            w * RGBA_CHANNELS,
            cs,
            CG_ALPHA_NONE_SKIP_LAST | CG_BITMAP_BYTE_ORDER_32_BIG,
        );
        if ctx.is_null() {
            CGColorSpaceRelease(cs);
            die_msg(&format!("cannot draw an image of {w} x {h} pixels"));
        }
        CGContextDrawImage(
            ctx,
            CgRect {
                x: 0.0,
                y: 0.0,
                width: w as f64,
                height: h as f64,
            },
            img,
        );
        for i in 0..w * h {
            out[i * 3..i * 3 + 3].copy_from_slice(&rgba[i * 4..i * 4 + 3]);
        }
        CGContextRelease(ctx);
        CGColorSpaceRelease(cs);
    }
}

/// Validates input pixel pointer and dimensions before encoding.
fn check_encode_input(pixels: *const u8, width: i32, height: i32) -> Result<(), &'static CStr> {
    if pixels.is_null() || width <= 0 || height <= 0 {
        return Err(c"the image is empty");
    }
    if (f64::from(width)) * (f64::from(height)) > MAX_IMAGE_PIXELS {
        return Err(c"the image has more than 178,956,970 pixels");
    }
    Ok(())
}

/// Encodes 8-bit RGB (`alpha == false`) or RGBA (`alpha == true`) pixels into a PNG buffer.
unsafe fn encode_png_raw(
    pixels: *const u8,
    width: i32,
    height: i32,
    alpha: bool,
    length: *mut usize,
    err: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Writes validated outputs and releases every CoreFoundation/CoreGraphics handle.
    unsafe {
        *length = 0;
        *err = ptr::null();
        if let Err(msg) = check_encode_input(pixels, width, height) {
            *err = msg.as_ptr();
            return ptr::null_mut();
        }
        let w = width as usize;
        let h = height as usize;
        let channels = if alpha { RGBA_CHANNELS } else { RGB_CHANNELS };
        let row = w * channels;
        let space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        let provider = CGDataProviderCreateWithData(
            ptr::null_mut(),
            pixels.cast::<c_void>(),
            row * h,
            ptr::null(),
        );
        let image = if !space.is_null() && !provider.is_null() {
            CGImageCreate(
                w,
                h,
                CHANNEL_BITS,
                CHANNEL_BITS * channels,
                row,
                space,
                if alpha { CG_ALPHA_LAST } else { CG_ALPHA_NONE },
                provider,
                ptr::null(),
                false,
                CG_RENDERING_INTENT_DEFAULT,
            )
        } else {
            ptr::null()
        };
        let file = if !image.is_null() {
            CFDataCreateMutable(ptr::null(), 0)
        } else {
            ptr::null_mut()
        };
        let uti =
            CFStringCreateWithCString(ptr::null(), c"public.png".as_ptr(), CF_STRING_ENCODING_UTF8);
        let dest = if !file.is_null() && !uti.is_null() {
            CGImageDestinationCreateWithData(file, uti, 1, ptr::null())
        } else {
            ptr::null_mut()
        };
        let mut out = ptr::null_mut();
        if !dest.is_null() {
            CGImageDestinationAddImage(dest, image, ptr::null());
            if CGImageDestinationFinalize(dest) {
                let n = CFDataGetLength(file.cast::<c_void>()) as usize;
                out = xmalloc(n).cast::<u8>();
                ptr::copy_nonoverlapping(CFDataGetBytePtr(file.cast::<c_void>()), out, n);
                *length = n;
            }
        }
        if out.is_null() {
            *err = c"the PNG image could not be encoded".as_ptr();
        }
        if !dest.is_null() {
            CFRelease(dest.cast::<c_void>());
        }
        if !uti.is_null() {
            CFRelease(uti);
        }
        if !file.is_null() {
            CFRelease(file.cast::<c_void>());
        }
        if !image.is_null() {
            CGImageRelease(image);
        }
        if !provider.is_null() {
            CGDataProviderRelease(provider);
        }
        if !space.is_null() {
            CGColorSpaceRelease(space);
        }
        out
    }
}

/// Encodes 8-bit RGB (`alpha == false`) or RGBA (`alpha == true`) pixels as lossy WebP.
unsafe fn encode_webp_raw(
    pixels: *const u8,
    width: i32,
    height: i32,
    alpha: bool,
    quality: i32,
    length: *mut usize,
    err: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Caller supplies valid pixel rows and writable output pointers.
    unsafe {
        *length = 0;
        *err = ptr::null();
        if let Err(msg) = check_encode_input(pixels, width, height) {
            *err = msg.as_ptr();
            return ptr::null_mut();
        }
        if !(IMAGE_QUALITY_MIN..=IMAGE_QUALITY_MAX).contains(&quality) {
            *err = c"the WebP quality is out of range".as_ptr();
            return ptr::null_mut();
        }
        if width > WEBP_MAX_DIMENSION || height > WEBP_MAX_DIMENSION {
            *err = c"the image is larger than WebP allows".as_ptr();
            return ptr::null_mut();
        }
        let mut encoded = ptr::null_mut();
        let n = if alpha {
            WebPEncodeRGBA(
                pixels,
                width,
                height,
                width * RGBA_CHANNELS as i32,
                quality as f32,
                &raw mut encoded,
            )
        } else {
            WebPEncodeRGB(
                pixels,
                width,
                height,
                width * RGB_CHANNELS as i32,
                quality as f32,
                &raw mut encoded,
            )
        };
        let out = if n > 0 {
            let dst = xmalloc(n).cast::<u8>();
            ptr::copy_nonoverlapping(encoded, dst, n);
            *length = n;
            dst
        } else {
            *err = c"the WebP image could not be encoded".as_ptr();
            ptr::null_mut()
        };
        WebPFree(encoded.cast::<c_void>());
        out
    }
}

/// Decoded image buffer owned by Rust callers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedImage {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major 8-bit pixels (`width * height * channels`).
    pub pixels: Vec<u8>,
}

/// Decodes encoded image bytes into packed 8-bit RGB pixels.
pub fn decode_rgb(data: &[u8]) -> Result<DecodedImage, String> {
    let mut w: c_int = 0;
    let mut h: c_int = 0;
    let mut err: *const c_char = ptr::null();
    // SAFETY: `data` is a valid byte slice and outputs are writable stack slots.
    unsafe {
        let ptr_px = image_decode_rgb(
            data.as_ptr().cast::<c_void>(),
            data.len(),
            &raw mut w,
            &raw mut h,
            &raw mut err,
        );
        if ptr_px.is_null() {
            let msg = if err.is_null() {
                "the image could not be decoded".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            };
            return Err(msg);
        }
        let len = (w as usize) * (h as usize) * RGB_CHANNELS;
        let pixels = core::slice::from_raw_parts(ptr_px, len).to_vec();
        libc::free(ptr_px.cast::<c_void>());
        Ok(DecodedImage {
            width: w as usize,
            height: h as usize,
            pixels,
        })
    }
}

/// Reads an image's `(width, height)` without decoding its pixel buffer.
pub fn read_size(data: &[u8]) -> Result<(usize, usize), String> {
    let mut w: c_int = 0;
    let mut h: c_int = 0;
    let mut err: *const c_char = ptr::null();
    // SAFETY: Valid slice and stack outputs.
    unsafe {
        if image_read_size(
            data.as_ptr().cast::<c_void>(),
            data.len(),
            &raw mut w,
            &raw mut h,
            &raw mut err,
        ) == 0
        {
            let msg = if err.is_null() {
                "the image could not be read".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            };
            return Err(msg);
        }
    }
    Ok((w as usize, h as usize))
}

// ---- Public C-ABI exports (match src/platform/image.h) ----

/// Decodes an encoded image into newly allocated 8-bit RGB rows (`free`-able).
///
/// # Safety
/// `data` must cover `len` readable bytes; `width`, `height`, and `error` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_decode_rgb(
    data: *const c_void,
    len: usize,
    width: *mut c_int,
    height: *mut c_int,
    error: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Validates pointer slices and frees all CF/CG handles before returning.
    unsafe {
        *width = 0;
        *height = 0;
        *error = ptr::null();
        let bytes = if data.is_null() || len == 0 {
            &[][..]
        } else {
            core::slice::from_raw_parts(data.cast::<u8>(), len)
        };
        if bytes.len() > JPEG_MAGIC.len() && bytes[..JPEG_MAGIC.len()] == JPEG_MAGIC {
            let mut jw: c_int = 0;
            let mut jh: c_int = 0;
            let mut jerr: *const c_char = ptr::null();
            let jp = eremite_jpeg_decode_rgb(data, len, &raw mut jw, &raw mut jh, &raw mut jerr);
            if !jp.is_null() || !jerr.is_null() {
                *width = jw;
                *height = jh;
                *error = jerr;
                return jp;
            }
        }
        if let Err(msg) = validate_png(bytes) {
            *error = msg.as_ptr();
            return ptr::null_mut();
        }
        let cf_data = CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        let src = if !cf_data.is_null() {
            CGImageSourceCreateWithData(cf_data, ptr::null())
        } else {
            ptr::null()
        };
        let img = if !src.is_null() && CGImageSourceGetCount(src) > 0 {
            CGImageSourceCreateImageAtIndex(src, 0, ptr::null())
        } else {
            ptr::null()
        };
        let mut out = ptr::null_mut();
        let w = if img.is_null() {
            0
        } else {
            CGImageGetWidth(img)
        };
        let h = if img.is_null() {
            0
        } else {
            CGImageGetHeight(img)
        };
        if img.is_null() {
            *error = c"the image could not be decoded".as_ptr();
        } else if w == 0 || h == 0 {
            *error = c"the image is empty".as_ptr();
        } else if (w as f64) * (h as f64) > MAX_IMAGE_PIXELS {
            *error = c"the image has more than 178,956,970 pixels".as_ptr();
        } else {
            let byte_len = w * h * RGB_CHANNELS;
            out = xmalloc(byte_len).cast::<u8>();
            let slice = core::slice::from_raw_parts_mut(out, byte_len);
            if !extract_raw_rgb(img, slice, w, h) {
                draw_srgb(img, slice, w, h);
            }
            *width = w as c_int;
            *height = h as c_int;
        }
        if !img.is_null() {
            CGImageRelease(img);
        }
        if !src.is_null() {
            CFRelease(src);
        }
        if !cf_data.is_null() {
            CFRelease(cf_data);
        }
        out
    }
}

/// Decodes the alpha channel of an image into 8-bit rows (`free`-able).
///
/// # Safety
/// `data` must cover `len` readable bytes; `width`, `height`, and `error` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_decode_alpha(
    data: *const c_void,
    len: usize,
    width: *mut c_int,
    height: *mut c_int,
    error: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Validates slice and frees all CF/CG handles before returning.
    unsafe {
        *width = 0;
        *height = 0;
        *error = ptr::null();
        let bytes = if data.is_null() || len == 0 {
            &[][..]
        } else {
            core::slice::from_raw_parts(data.cast::<u8>(), len)
        };
        if let Err(msg) = validate_png(bytes) {
            *error = msg.as_ptr();
            return ptr::null_mut();
        }
        let cf_data = CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        let src = if !cf_data.is_null() {
            CGImageSourceCreateWithData(cf_data, ptr::null())
        } else {
            ptr::null()
        };
        let img = if !src.is_null() && CGImageSourceGetCount(src) > 0 {
            CGImageSourceCreateImageAtIndex(src, 0, ptr::null())
        } else {
            ptr::null()
        };
        let w = if img.is_null() {
            0
        } else {
            CGImageGetWidth(img)
        };
        let h = if img.is_null() {
            0
        } else {
            CGImageGetHeight(img)
        };
        let alpha = if img.is_null() {
            CG_ALPHA_NONE
        } else {
            CGImageGetAlphaInfo(img)
        };
        let mut out = ptr::null_mut();
        if img.is_null() {
            *error = c"the image could not be decoded".as_ptr();
        } else if w == 0 || h == 0 {
            *error = c"the image is empty".as_ptr();
        } else if (w as f64) * (h as f64) > MAX_IMAGE_PIXELS {
            *error = c"the image has more than 178,956,970 pixels".as_ptr();
        } else if matches!(
            alpha,
            CG_ALPHA_NONE | CG_ALPHA_NONE_SKIP_FIRST | CG_ALPHA_NONE_SKIP_LAST
        ) {
            *error = c"the image has no alpha channel".as_ptr();
        } else {
            out = xmalloc(w * h).cast::<u8>();
            ptr::write_bytes(out, 0, w * h);
            let ctx = CGBitmapContextCreate(
                out.cast::<c_void>(),
                w,
                h,
                CHANNEL_BITS,
                w,
                ptr::null(),
                CG_ALPHA_ONLY,
            );
            if ctx.is_null() {
                die_msg(&format!("cannot draw an image of {w} x {h} pixels"));
            }
            CGContextDrawImage(
                ctx,
                CgRect {
                    x: 0.0,
                    y: 0.0,
                    width: w as f64,
                    height: h as f64,
                },
                img,
            );
            CGContextRelease(ctx);
            *width = w as c_int;
            *height = h as c_int;
        }
        if !img.is_null() {
            CGImageRelease(img);
        }
        if !src.is_null() {
            CFRelease(src);
        }
        if !cf_data.is_null() {
            CFRelease(cf_data);
        }
        out
    }
}

/// Reads an image's width and height without decoding pixels (`1` on success, `0` on failure).
///
/// # Safety
/// `data` must cover `len` readable bytes; `width`, `height`, and `error` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_read_size(
    data: *const c_void,
    len: usize,
    width: *mut c_int,
    height: *mut c_int,
    error: *mut *const c_char,
) -> c_int {
    // SAFETY: Validates slice and releases all CF handles before returning.
    unsafe {
        *width = 0;
        *height = 0;
        *error = ptr::null();
        let bytes = if data.is_null() || len == 0 {
            &[][..]
        } else {
            core::slice::from_raw_parts(data.cast::<u8>(), len)
        };
        if let Err(msg) = validate_png(bytes) {
            *error = msg.as_ptr();
            return 0;
        }
        let cf_data = CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        let src = if !cf_data.is_null() {
            CGImageSourceCreateWithData(cf_data, ptr::null())
        } else {
            ptr::null()
        };
        let props = if !src.is_null() && CGImageSourceGetCount(src) > 0 {
            CGImageSourceCopyPropertiesAtIndex(src, 0, ptr::null())
        } else {
            ptr::null()
        };
        let w_num = if props.is_null() {
            ptr::null()
        } else {
            CFDictionaryGetValue(props, kCGImagePropertyPixelWidth)
        };
        let h_num = if props.is_null() {
            ptr::null()
        } else {
            CFDictionaryGetValue(props, kCGImagePropertyPixelHeight)
        };
        let mut rw: c_int = 0;
        let mut rh: c_int = 0;
        if w_num.is_null()
            || h_num.is_null()
            || CFNumberGetValue(w_num, CF_NUMBER_INT_TYPE, (&raw mut rw).cast::<c_void>()) == 0
            || CFNumberGetValue(h_num, CF_NUMBER_INT_TYPE, (&raw mut rh).cast::<c_void>()) == 0
        {
            *error = c"the image could not be read".as_ptr();
        } else if rw <= 0 || rh <= 0 {
            *error = c"the image is empty".as_ptr();
        } else if f64::from(rw) * f64::from(rh) > MAX_IMAGE_PIXELS {
            *error = c"the image has more than 178,956,970 pixels".as_ptr();
        } else {
            *width = rw;
            *height = rh;
        }
        if !props.is_null() {
            CFRelease(props);
        }
        if !src.is_null() {
            CFRelease(src);
        }
        if !cf_data.is_null() {
            CFRelease(cf_data);
        }
        c_int::from((*error).is_null())
    }
}

/// Encodes 8-bit RGB rows as PNG.
///
/// # Safety
/// `pixels` must hold `width * height * 3` readable bytes when positive; outputs must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_encode_png(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    length: *mut usize,
    error: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Delegates to `encode_png_raw`.
    unsafe { encode_png_raw(pixels, width, height, false, length, error) }
}

/// Encodes 8-bit RGBA rows with straight alpha as PNG.
///
/// # Safety
/// `pixels` must hold `width * height * 4` readable bytes when positive; outputs must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_encode_png_rgba(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    length: *mut usize,
    error: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Delegates to `encode_png_raw`.
    unsafe { encode_png_raw(pixels, width, height, true, length, error) }
}

/// Encodes 8-bit RGB rows as JPEG at `quality` (`0..=100`).
///
/// # Safety
/// `pixels` must hold `width * height * 3` readable bytes when positive; outputs must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_encode_jpeg(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    quality: c_int,
    length: *mut usize,
    error: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Validates parameters then calls `setjmp`-safe `eremite_jpeg_encode_rgb`.
    unsafe {
        *length = 0;
        *error = ptr::null();
        if let Err(msg) = check_encode_input(pixels, width, height) {
            *error = msg.as_ptr();
            return ptr::null_mut();
        }
        if !(IMAGE_QUALITY_MIN..=IMAGE_QUALITY_MAX).contains(&quality) {
            *error = c"the JPEG quality is out of range".as_ptr();
            return ptr::null_mut();
        }
        eremite_jpeg_encode_rgb(pixels, width, height, quality, length, error)
    }
}

/// Encodes 8-bit RGB rows as lossy WebP at `quality` (`0..=100`).
///
/// # Safety
/// `pixels` must hold `width * height * 3` readable bytes when positive; outputs must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_encode_webp(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    quality: c_int,
    length: *mut usize,
    error: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Delegates to `encode_webp_raw`.
    unsafe { encode_webp_raw(pixels, width, height, false, quality, length, error) }
}

/// Encodes 8-bit RGBA rows with straight alpha as lossy WebP at `quality` (`0..=100`).
///
/// # Safety
/// `pixels` must hold `width * height * 4` readable bytes when positive; outputs must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn image_encode_webp_rgba(
    pixels: *const u8,
    width: c_int,
    height: c_int,
    quality: c_int,
    length: *mut usize,
    error: *mut *const c_char,
) -> *mut u8 {
    // SAFETY: Delegates to `encode_webp_raw`.
    unsafe { encode_webp_raw(pixels, width, height, true, quality, length, error) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_W: usize = 5;
    const TEST_H: usize = 3;
    const JPEG_SIDE: usize = 16;
    const JPEG_TOLERANCE: i32 = 3;
    const JPEG_DEFAULT_QUALITY: c_int = 75;
    const DAMAGED_SIDE: usize = 64;

    unsafe extern "C" {
        fn CGColorSpaceCreateDeviceGray() -> *const c_void;
    }

    unsafe fn make_png(
        pixels: &[u8],
        components: usize,
        space: *const c_void,
        alpha: u32,
    ) -> Vec<u8> {
        let row = TEST_W * components;
        // SAFETY: Valid CoreGraphics / ImageIO calls releasing every CF/CG handle before return.
        unsafe {
            let provider = CGDataProviderCreateWithData(
                ptr::null_mut(),
                pixels.as_ptr().cast::<c_void>(),
                pixels.len(),
                ptr::null(),
            );
            let image = CGImageCreate(
                TEST_W,
                TEST_H,
                CHANNEL_BITS,
                CHANNEL_BITS * components,
                row,
                space,
                alpha,
                provider,
                ptr::null(),
                false,
                CG_RENDERING_INTENT_DEFAULT,
            );
            let file = CFDataCreateMutable(ptr::null(), 0);
            let uti = CFStringCreateWithCString(
                ptr::null(),
                c"public.png".as_ptr(),
                CF_STRING_ENCODING_UTF8,
            );
            let dest = CGImageDestinationCreateWithData(file, uti, 1, ptr::null());
            assert!(!image.is_null() && !dest.is_null());
            CGImageDestinationAddImage(dest, image, ptr::null());
            assert!(CGImageDestinationFinalize(dest));
            let len = CFDataGetLength(file.cast_const()) as usize;
            let bytes =
                core::slice::from_raw_parts(CFDataGetBytePtr(file.cast_const()), len).to_vec();
            CFRelease(dest.cast_const());
            CFRelease(uti);
            CFRelease(file.cast_const());
            CGImageRelease(image);
            CGDataProviderRelease(provider);
            bytes
        }
    }

    #[test]
    fn png_jpeg_webp_roundtrip_and_damage_rejection() {
        let mut rgb = [0u8; TEST_W * TEST_H * 3];
        let mut rgba = [0u8; TEST_W * TEST_H * 4];
        let mut gray = [0u8; TEST_W * TEST_H];
        for y in 0..TEST_H {
            for x in 0..TEST_W {
                let p = y * TEST_W + x;
                let r = (40 * x + y) as u8;
                let g = (200 - 30 * y) as u8;
                let b = (7 * x * y + 3) as u8;
                rgb[p * 3..p * 3 + 3].copy_from_slice(&[r, g, b]);
                rgba[p * 4..p * 4 + 4].copy_from_slice(&[r, g, b, (60 + 40 * x) as u8]);
                gray[p] = (50 * x + 10 * y) as u8;
            }
        }

        // SAFETY: Valid CoreGraphics handles and C-ABI image codec buffers.
        unsafe {
            let srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            let gray_space = CGColorSpaceCreateDeviceGray();

            let png = make_png(&rgb, 3, srgb, CG_ALPHA_NONE);
            let dec = decode_rgb(&png).expect("decode rgb png");
            assert_eq!((dec.width, dec.height), (TEST_W, TEST_H));
            assert_eq!(dec.pixels, rgb);

            let png_a = make_png(&rgba, 4, srgb, CG_ALPHA_LAST);
            let dec_a = decode_rgb(&png_a).expect("decode rgba png");
            assert_eq!(dec_a.pixels, rgb);
            let mut aw = 0;
            let mut ah = 0;
            let mut aerr: *const c_char = ptr::null();
            let alpha = image_decode_alpha(
                png_a.as_ptr().cast::<c_void>(),
                png_a.len(),
                &raw mut aw,
                &raw mut ah,
                &raw mut aerr,
            );
            assert!(
                !alpha.is_null()
                    && aerr.is_null()
                    && aw == TEST_W as c_int
                    && ah == TEST_H as c_int
            );
            for i in 0..TEST_W * TEST_H {
                assert_eq!(*alpha.add(i), rgba[i * 4 + 3]);
            }
            libc::free(alpha.cast::<c_void>());

            let no_alpha = image_decode_alpha(
                png.as_ptr().cast::<c_void>(),
                png.len(),
                &raw mut aw,
                &raw mut ah,
                &raw mut aerr,
            );
            assert!(no_alpha.is_null() && !aerr.is_null() && aw == 0 && ah == 0);

            let mut out_len = 0usize;
            let mut err: *const c_char = ptr::null();
            let enc_rgba = image_encode_png_rgba(
                rgba.as_ptr(),
                TEST_W as c_int,
                TEST_H as c_int,
                &raw mut out_len,
                &raw mut err,
            );
            assert!(!enc_rgba.is_null() && err.is_null());
            let enc_rgba_slice = core::slice::from_raw_parts(enc_rgba, out_len);
            assert_eq!(decode_rgb(enc_rgba_slice).unwrap().pixels, rgb);
            libc::free(enc_rgba.cast::<c_void>());

            let png_g = make_png(&gray, 1, gray_space, CG_ALPHA_NONE);
            let dec_g = decode_rgb(&png_g).expect("decode gray png");
            for (i, &gv) in gray.iter().enumerate() {
                assert_eq!(&dec_g.pixels[i * 3..i * 3 + 3], &[gv, gv, gv]);
            }

            let mut smooth = [0u8; JPEG_SIDE * JPEG_SIDE * 3];
            for y in 0..JPEG_SIDE {
                for x in 0..JPEG_SIDE {
                    let p = (y * JPEG_SIDE + x) * 3;
                    smooth[p] = (2 * x + 100) as u8;
                    smooth[p + 1] = (2 * y + 100) as u8;
                    smooth[p + 2] = (128 + (x as i32 - y as i32)) as u8;
                }
            }
            let enc_jpg = image_encode_jpeg(
                smooth.as_ptr(),
                JPEG_SIDE as c_int,
                JPEG_SIDE as c_int,
                IMAGE_QUALITY_MAX,
                &raw mut out_len,
                &raw mut err,
            );
            assert!(!enc_jpg.is_null() && err.is_null());
            let jpg_slice = core::slice::from_raw_parts(enc_jpg, out_len);
            let dec_jpg = decode_rgb(jpg_slice).expect("decode smooth jpeg");
            assert_eq!(read_size(jpg_slice).unwrap(), (JPEG_SIDE, JPEG_SIDE));
            for (&got, &want) in dec_jpg.pixels.iter().zip(smooth.iter()) {
                assert!(
                    (i32::from(got) - i32::from(want)).abs() <= JPEG_TOLERANCE,
                    "jpeg diff too large: got={got} want={want}"
                );
            }
            libc::free(enc_jpg.cast::<c_void>());

            assert!(decode_rgb(b"this is not an image").is_err());
            assert!(decode_rgb(&[0xff, 0xd8, 0xff, 0xe0, 0, 0, 0, 0]).is_err());
            assert!(read_size(b"this is not an image").is_err());

            let enc_png = image_encode_png(
                rgb.as_ptr(),
                TEST_W as c_int,
                TEST_H as c_int,
                &raw mut out_len,
                &raw mut err,
            );
            assert!(!enc_png.is_null() && err.is_null() && out_len > 8);
            let png_slice = core::slice::from_raw_parts(enc_png, out_len);
            assert_eq!(&png_slice[..8], b"\x89PNG\r\n\x1a\n");
            assert_eq!(read_size(png_slice).unwrap(), (TEST_W, TEST_H));
            assert_eq!(decode_rgb(png_slice).unwrap().pixels, rgb);
            libc::free(enc_png.cast::<c_void>());

            assert!(
                image_encode_png(
                    rgb.as_ptr(),
                    0,
                    TEST_H as c_int,
                    &raw mut out_len,
                    &raw mut err
                )
                .is_null()
            );
            assert!(
                image_encode_jpeg(
                    smooth.as_ptr(),
                    JPEG_SIDE as c_int,
                    JPEG_SIDE as c_int,
                    IMAGE_QUALITY_MAX + 1,
                    &raw mut out_len,
                    &raw mut err
                )
                .is_null()
            );
            let min_jpg = image_encode_jpeg(
                smooth.as_ptr(),
                JPEG_SIDE as c_int,
                JPEG_SIDE as c_int,
                IMAGE_QUALITY_MIN,
                &raw mut out_len,
                &raw mut err,
            );
            assert!(!min_jpg.is_null() && out_len > 0 && err.is_null());
            libc::free(min_jpg.cast::<c_void>());

            let enc_webp = image_encode_webp(
                smooth.as_ptr(),
                JPEG_SIDE as c_int,
                JPEG_SIDE as c_int,
                JPEG_DEFAULT_QUALITY,
                &raw mut out_len,
                &raw mut err,
            );
            assert!(!enc_webp.is_null() && err.is_null() && out_len > 12);
            let webp_slice = core::slice::from_raw_parts(enc_webp, out_len);
            assert_eq!(&webp_slice[..4], b"RIFF");
            assert_eq!(&webp_slice[8..12], b"WEBP");
            assert_eq!(decode_rgb(webp_slice).unwrap().width, JPEG_SIDE);
            libc::free(enc_webp.cast::<c_void>());
            assert!(
                image_encode_webp(
                    smooth.as_ptr(),
                    JPEG_SIDE as c_int,
                    JPEG_SIDE as c_int,
                    IMAGE_QUALITY_MAX + 1,
                    &raw mut out_len,
                    &raw mut err
                )
                .is_null()
            );

            let enc_webp_a = image_encode_webp_rgba(
                rgba.as_ptr(),
                TEST_W as c_int,
                TEST_H as c_int,
                IMAGE_QUALITY_MAX,
                &raw mut out_len,
                &raw mut err,
            );
            assert!(!enc_webp_a.is_null() && err.is_null());
            let wa = image_decode_alpha(
                enc_webp_a.cast::<c_void>(),
                out_len,
                &raw mut aw,
                &raw mut ah,
                &raw mut aerr,
            );
            assert!(!wa.is_null() && aw == TEST_W as c_int && ah == TEST_H as c_int);
            libc::free(wa.cast::<c_void>());
            libc::free(enc_webp_a.cast::<c_void>());

            let mut pattern = vec![0u8; DAMAGED_SIDE * DAMAGED_SIDE * 4];
            for (i, b) in pattern.iter_mut().enumerate() {
                *b = ((i * 7) % 251) as u8;
            }
            let whole = image_encode_png(
                pattern.as_ptr(),
                DAMAGED_SIDE as c_int,
                DAMAGED_SIDE as c_int,
                &raw mut out_len,
                &raw mut err,
            );
            let whole_bytes = core::slice::from_raw_parts(whole, out_len).to_vec();
            libc::free(whole.cast::<c_void>());
            let kept = whole_bytes.len() - whole_bytes.len() / 4;
            let mut zeroed = whole_bytes.clone();
            zeroed[kept..].fill(0);
            assert!(decode_rgb(&zeroed).is_err());
            assert!(decode_rgb(&whole_bytes[..kept]).is_err());
            assert!(read_size(&whole_bytes[..kept]).is_err());

            let whole_j = image_encode_jpeg(
                pattern.as_ptr(),
                DAMAGED_SIDE as c_int,
                DAMAGED_SIDE as c_int,
                IMAGE_QUALITY_MAX,
                &raw mut out_len,
                &raw mut err,
            );
            let j_bytes = core::slice::from_raw_parts(whole_j, out_len).to_vec();
            libc::free(whole_j.cast::<c_void>());
            let j_kept = j_bytes.len() - j_bytes.len() / 4;
            let mut j_zeroed = j_bytes.clone();
            j_zeroed[j_kept..].fill(0);
            assert!(decode_rgb(&j_zeroed).is_err());
            assert!(decode_rgb(&j_bytes[..j_kept]).is_err());
            let ok_j = decode_rgb(&j_bytes).expect("whole jpeg decodes");
            assert_eq!((ok_j.width, ok_j.height), (DAMAGED_SIDE, DAMAGED_SIDE));

            CGColorSpaceRelease(gray_space);
            CGColorSpaceRelease(srgb);
        }
    }
}
