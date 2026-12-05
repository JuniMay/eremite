//! Safe Rust wrappers around the AVFoundation video and audio Objective-C shim
//! (`core/objc/video.m`).

use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use core::ptr;
use core::sync::atomic::AtomicI32;

/// Channels per RGB video frame pixel.
pub const VIDEO_RGB_CHANNELS: i32 = 3;
/// Audio channels (stereo) encoded and decoded by the video shim.
pub const VIDEO_AUDIO_CHANNELS: i32 = 2;
/// Smallest accepted frame rate.
pub const VIDEO_MIN_FPS: i32 = 1;
/// Largest accepted frame rate.
pub const VIDEO_MAX_FPS: i32 = 120;
/// Smallest accepted audio sample rate in Hz.
pub const VIDEO_MIN_SAMPLE_RATE: i32 = 8_000;
/// Largest accepted audio sample rate in Hz.
pub const VIDEO_MAX_SAMPLE_RATE: i32 = 96_000;
/// Maximum frame count decoded from one video clip.
pub const VIDEO_MAX_DECODE_FRAMES: i32 = 3_600;
/// Maximum audio duration decoded from one video clip in seconds.
pub const VIDEO_MAX_DECODE_AUDIO_SECONDS: i32 = 60;
/// Maximum mono audio duration decoded for speech transcription in seconds.
pub const AUDIO_MAX_DECODE_SECONDS: i32 = 3_600;
/// Default deadline in seconds for MP4 encoding waits.
pub const VIDEO_ENCODE_DEFAULT_TIMEOUT_S: f64 = 120.0;
/// Default deadline in seconds for AVFoundation media track discovery waits.
pub const VIDEO_TRACK_LOAD_DEFAULT_TIMEOUT_S: f64 = 30.0;

/// Decoded RGB24 video frames and optional stereo PCM matching `VideoDecoded`.
#[repr(C)]
pub struct VideoDecoded {
    /// Heap-allocated RGB24 frames `[frame_count, height, width, 3]`.
    pub rgb: *mut u8,
    /// Decoded frame count.
    pub frame_count: c_int,
    /// Allocated frame capacity of `rgb`.
    pub frame_cap: c_int,
    /// Frame width in pixels.
    pub width: c_int,
    /// Frame height in pixels.
    pub height: c_int,
    /// Heap-allocated planar stereo FP32 PCM `[2, audio_samples]`, or null.
    pub audio_pcm: *mut f32,
    /// Samples per audio channel.
    pub audio_samples: c_int,
    /// Audio sample rate in Hz.
    pub audio_sample_rate: c_int,
}

impl Default for VideoDecoded {
    fn default() -> Self {
        Self {
            rgb: ptr::null_mut(),
            frame_count: 0,
            frame_cap: 0,
            width: 0,
            height: 0,
            audio_pcm: ptr::null_mut(),
            audio_samples: 0,
            audio_sample_rate: 0,
        }
    }
}

/// Resize callback type matching `VideoResizeRgbFn`.
pub type VideoResizeRgbFn =
    Option<unsafe extern "C" fn(*const u8, c_int, c_int, c_int, c_int) -> *mut u8>;

/// Pre-allocation configuration hook matching `VideoDecodeConfigureFn`.
pub type VideoDecodeConfigureFn = Option<
    unsafe extern "C" fn(
        c_int,
        c_int,
        c_int,
        *mut c_int,
        *mut c_int,
        *mut c_void,
        *mut *const c_char,
    ) -> c_int,
>;

/// Options matching `VideoDecodeOptions`.
#[repr(C)]
pub struct VideoDecodeOptions {
    /// Maximum frames to decode (`0` uses [`VIDEO_MAX_DECODE_FRAMES`]).
    pub max_frames: c_int,
    /// Optional hook inspecting source dimensions before allocating frames.
    pub configure: VideoDecodeConfigureFn,
    /// Opaque context pointer passed to `configure`.
    pub configure_ctx: *mut c_void,
    /// Optional frame resizer called when `configure` alters dimensions.
    pub resize_rgb: VideoResizeRgbFn,
    /// Optional track discovery deadline in seconds (`0` uses default).
    pub track_timeout_seconds: c_double,
    /// Optional cancellation flag polled while awaiting track discovery.
    pub cancelled: *const AtomicI32,
}

unsafe extern "C" {
    /// Sets default track discovery timeout in seconds.
    pub fn video_set_track_load_timeout(timeout_seconds: c_double);
    /// Releases decoded frame and audio buffers and zeroes `*decoded`.
    pub fn video_decoded_free(decoded: *mut VideoDecoded);
    /// Encodes RGB24 frames (and optional stereo FP32 PCM) as H.264/AAC MP4.
    pub fn video_encode_mp4_with_timeout(
        rgb: *const u8,
        frame_count: c_int,
        width: c_int,
        height: c_int,
        fps: c_int,
        audio_pcm: *const f32,
        audio_samples: c_int,
        sample_rate: c_int,
        timeout_seconds: c_double,
        cancelled: *const AtomicI32,
        length: *mut usize,
        error: *mut *const c_char,
    ) -> *mut u8;
    /// Decodes a video clip with optional bounds, configure hook, and resizer.
    pub fn video_decode_mp4_bounded(
        data: *const c_void,
        len: usize,
        target_fps: c_int,
        target_sample_rate: c_int,
        options: *const VideoDecodeOptions,
        out: *mut VideoDecoded,
        error: *mut *const c_char,
    ) -> c_int;
    /// Decodes an audio clip into planar stereo FP32 PCM `[2, *out_samples]`.
    pub fn audio_decode_pcm_with_timeout(
        data: *const c_void,
        len: usize,
        target_sample_rate: c_int,
        timeout_seconds: c_double,
        cancelled: *const AtomicI32,
        out_samples: *mut c_int,
        error: *mut *const c_char,
    ) -> *mut f32;
    /// Decodes an audio or video clip into mono FP32 PCM `[*out_samples]`.
    pub fn audio_decode_pcm_mono(
        data: *const c_void,
        len: usize,
        target_sample_rate: c_int,
        max_seconds: c_int,
        out_samples: *mut c_int,
        error: *mut *const c_char,
    ) -> *mut f32;
}

/// Owned decoded video handle that frees its C buffers automatically on [`Drop`].
pub struct DecodedVideo {
    /// Underlying AVFoundation output struct.
    raw: VideoDecoded,
}

impl DecodedVideo {
    /// Borrows the raw decoded descriptor.
    pub const fn raw(&self) -> &VideoDecoded {
        &self.raw
    }

    /// Returns decoded frame RGB24 bytes (`frame_count * height * width * 3`).
    pub fn rgb_bytes(&self) -> &[u8] {
        if self.raw.rgb.is_null() || self.raw.frame_count <= 0 {
            return &[];
        }
        let len = (self.raw.frame_count as usize)
            * (self.raw.height as usize)
            * (self.raw.width as usize)
            * (VIDEO_RGB_CHANNELS as usize);
        // SAFETY: `self.raw.rgb` holds `len` bytes until `video_decoded_free` in `Drop`.
        unsafe { core::slice::from_raw_parts(self.raw.rgb, len) }
    }

    /// Returns optional planar stereo audio samples (`2 * audio_samples`).
    pub fn audio_pcm(&self) -> Option<&[f32]> {
        if self.raw.audio_pcm.is_null() || self.raw.audio_samples <= 0 {
            return None;
        }
        let len = (self.raw.audio_samples as usize) * (VIDEO_AUDIO_CHANNELS as usize);
        // SAFETY: `self.raw.audio_pcm` holds `len` floats until `Drop`.
        Some(unsafe { core::slice::from_raw_parts(self.raw.audio_pcm, len) })
    }
}

impl Drop for DecodedVideo {
    fn drop(&mut self) {
        // SAFETY: Releases owned heap buffers once and zeroes `self.raw`.
        unsafe { video_decoded_free(&raw mut self.raw) };
    }
}

/// Converts a nullable C error string into an owned Rust `String`.
unsafe fn error_string(err: *const c_char, fallback: &str) -> String {
    if err.is_null() {
        fallback.to_string()
    } else {
        // SAFETY: Shim writes static NUL-terminated ASCII messages.
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Decodes a video clip using `target_fps` and optional `target_sample_rate`.
pub fn decode_mp4(
    data: &[u8],
    target_fps: i32,
    target_sample_rate: i32,
    max_frames: i32,
    track_timeout_seconds: f64,
    cancelled: Option<&AtomicI32>,
) -> Result<DecodedVideo, String> {
    let mut raw = VideoDecoded::default();
    let mut err: *const c_char = ptr::null();
    let opts = VideoDecodeOptions {
        max_frames,
        configure: None,
        configure_ctx: ptr::null_mut(),
        resize_rgb: None,
        track_timeout_seconds,
        cancelled: cancelled.map_or(ptr::null(), core::ptr::from_ref),
    };
    // SAFETY: `data` and stack pointers remain valid across the synchronous shim call.
    let ok = unsafe {
        video_decode_mp4_bounded(
            data.as_ptr().cast::<c_void>(),
            data.len(),
            target_fps,
            target_sample_rate,
            &raw const opts,
            &raw mut raw,
            &raw mut err,
        )
    };
    if ok != 0 {
        Ok(DecodedVideo { raw })
    } else {
        // SAFETY: Reads static error message returned by `video_decode_mp4_bounded`.
        Err(unsafe { error_string(err, "video decode failed") })
    }
}

/// Decodes an encoded audio or video clip into mono FP32 PCM samples.
pub fn decode_audio_mono(
    data: &[u8],
    target_sample_rate: i32,
    max_seconds: i32,
) -> Result<Vec<f32>, String> {
    let mut samples: c_int = 0;
    let mut err: *const c_char = ptr::null();
    // SAFETY: `data` and stack outputs stay valid across the shim call.
    unsafe {
        let ptr_pcm = audio_decode_pcm_mono(
            data.as_ptr().cast::<c_void>(),
            data.len(),
            target_sample_rate,
            max_seconds,
            &raw mut samples,
            &raw mut err,
        );
        if ptr_pcm.is_null() {
            return Err(error_string(err, "audio decode failed"));
        }
        let out = core::slice::from_raw_parts(ptr_pcm, samples as usize).to_vec();
        libc::free(ptr_pcm.cast::<c_void>());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_encode_and_decode_arguments_before_avfoundation() {
        let mut err: *const c_char = ptr::null();
        let mut len: usize = 0;
        let pixel = [0u8; 12];
        let sample = [0.0f32; 2];
        let cancelled = AtomicI32::new(1);
        let mut dec = VideoDecoded::default();
        let mut samples: c_int = 0;

        // SAFETY: All pointers are valid stack storage; shim rejects invalid inputs without AVFoundation.
        unsafe {
            assert!(
                video_encode_mp4_with_timeout(
                    ptr::null(),
                    1,
                    16,
                    16,
                    24,
                    ptr::null(),
                    0,
                    0,
                    VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
                    ptr::null(),
                    &raw mut len,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                video_encode_mp4_with_timeout(
                    pixel.as_ptr(),
                    0,
                    16,
                    16,
                    24,
                    ptr::null(),
                    0,
                    0,
                    VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
                    ptr::null(),
                    &raw mut len,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                video_encode_mp4_with_timeout(
                    pixel.as_ptr(),
                    1,
                    3,
                    4,
                    24,
                    ptr::null(),
                    0,
                    0,
                    VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
                    ptr::null(),
                    &raw mut len,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                video_encode_mp4_with_timeout(
                    pixel.as_ptr(),
                    1,
                    16,
                    16,
                    0,
                    ptr::null(),
                    0,
                    0,
                    VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
                    ptr::null(),
                    &raw mut len,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                video_encode_mp4_with_timeout(
                    pixel.as_ptr(),
                    1,
                    16,
                    16,
                    24,
                    sample.as_ptr(),
                    1,
                    100,
                    VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
                    ptr::null(),
                    &raw mut len,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                video_encode_mp4_with_timeout(
                    pixel.as_ptr(),
                    1,
                    16,
                    16,
                    24,
                    ptr::null(),
                    0,
                    0,
                    0.0,
                    ptr::null(),
                    &raw mut len,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                video_encode_mp4_with_timeout(
                    pixel.as_ptr(),
                    1,
                    16,
                    16,
                    24,
                    ptr::null(),
                    0,
                    0,
                    5.0,
                    &raw const cancelled,
                    &raw mut len,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );

            err = ptr::null();
            assert_eq!(
                video_decode_mp4_bounded(
                    ptr::null(),
                    0,
                    24,
                    32_000,
                    ptr::null(),
                    &raw mut dec,
                    &raw mut err
                ),
                0
            );
            assert!(!err.is_null());
            err = ptr::null();
            assert_eq!(
                video_decode_mp4_bounded(
                    pixel.as_ptr().cast::<c_void>(),
                    pixel.len(),
                    0,
                    32_000,
                    ptr::null(),
                    &raw mut dec,
                    &raw mut err
                ),
                0
            );
            assert!(!err.is_null());

            let e = decode_mp4(&pixel, 24, 32_000, -1, 0.0, None)
                .err()
                .expect("negative max_frames");
            assert!(e.contains("frame count"), "unexpected: {e}");
            let e = decode_mp4(&pixel, 24, 32_000, VIDEO_MAX_DECODE_FRAMES + 1, 0.0, None)
                .err()
                .expect("excessive max_frames");
            assert!(e.contains("frame count"), "unexpected: {e}");
            let e = decode_mp4(&pixel, 24, 32_000, 0, -1.0, None)
                .err()
                .expect("negative timeout");
            assert!(e.contains("timeout"), "unexpected: {e}");
            let e = decode_mp4(&pixel, 24, 32_000, 0, f64::NAN, None)
                .err()
                .expect("nan timeout");
            assert!(e.contains("timeout"), "unexpected: {e}");
            let e = decode_mp4(&pixel, 24, 32_000, 0, 0.0, Some(&cancelled))
                .err()
                .expect("cancelled decode");
            assert!(e.contains("cancelled"), "unexpected: {e}");

            err = ptr::null();
            assert!(
                audio_decode_pcm_with_timeout(
                    ptr::null(),
                    0,
                    32_000,
                    0.0,
                    ptr::null(),
                    &raw mut samples,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                audio_decode_pcm_with_timeout(
                    pixel.as_ptr().cast::<c_void>(),
                    pixel.len(),
                    100,
                    0.0,
                    ptr::null(),
                    &raw mut samples,
                    &raw mut err
                )
                .is_null()
                    && !err.is_null()
            );
            err = ptr::null();
            assert!(
                audio_decode_pcm_with_timeout(
                    pixel.as_ptr().cast::<c_void>(),
                    pixel.len(),
                    32_000,
                    -1.0,
                    ptr::null(),
                    &raw mut samples,
                    &raw mut err
                )
                .is_null()
                    && error_string(err, "").contains("timeout")
            );
            err = ptr::null();
            assert!(
                audio_decode_pcm_with_timeout(
                    pixel.as_ptr().cast::<c_void>(),
                    pixel.len(),
                    32_000,
                    5.0,
                    &raw const cancelled,
                    &raw mut samples,
                    &raw mut err
                )
                .is_null()
                    && error_string(err, "").contains("cancelled")
            );
            assert!(decode_audio_mono(&[], 16_000, 60).is_err());
            assert!(decode_audio_mono(&pixel, 16_000, 0).is_err());
            assert!(decode_audio_mono(&pixel, 16_000, AUDIO_MAX_DECODE_SECONDS + 1).is_err());
            video_decoded_free(&raw mut dec);
        }
    }
}
