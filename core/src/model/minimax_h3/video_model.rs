//! MiniMax-H3 Video model integration behind [`ModelOps`].
//!
//! Wraps the Qwen3-VL-32B NVFP4 text and vision encoders, pruned INT8-ConvRot
//! 50-layer FL2VA/REF2VA DiT (with optional BF16 LoRA), INT8-ConvRot 3D Video
//! VAE, FP32 stereo Audio VAE, and native H.264/AAC MP4 muxer. Keeps strict
//! stage separation: Qwen3-VL encoding reports as prompt prefill, while DiT
//! sampling, VAE decode, and MP4 muxing report as video generation.

use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::mem::{self, offset_of, size_of};
use core::ptr;
use core::sync::atomic::{AtomicI32, Ordering};
use std::ffi::CString;

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds, say_msg};
use crate::engine::pass::{Pass, PassWait, pass_new};
use crate::engine::resample::image_resize_rgb_lanczos;
use crate::engine::weights::{WeightGroup, weight_group_slot};
use crate::gpu::{Buf, Gpu, gpu_free};
use crate::memory::{
    MemoryAccount, MemoryAdmission, MemorySlot, memory_ceiling, memory_pin, memory_ready,
    memory_release, memory_set_minimum, memory_shrink, memory_wait_for_claim,
    memory_wait_for_minimum,
};
use crate::platform::image::{image_decode_rgb, image_read_size};
use crate::video::{
    VIDEO_AUDIO_CHANNELS, VIDEO_ENCODE_DEFAULT_TIMEOUT_S, VIDEO_MAX_DECODE_AUDIO_SECONDS,
    VideoDecodeOptions, VideoDecoded, audio_decode_pcm_with_timeout, video_decode_mp4_bounded,
    video_decoded_free, video_encode_mp4_with_timeout,
};

use super::super::abi::{
    ModelCounters, ModelOps, Options, VIDEO_ERROR_BYTES, VideoLimits, VideoMediaInput,
    VideoRequest, VideoResult, VideoStage, VideoVariant,
};
use super::audio_vae::{
    MINIMAX_H3_AUDIO_HOP_LENGTH, MINIMAX_H3_AUDIO_LATENT_CHANNELS, MINIMAX_H3_AUDIO_SAMPLE_RATE,
    MINIMAX_H3_AUDIO_STEREO_CHANNELS, MinimaxH3AudioVae, minimax_h3_audio_vae_decode,
    minimax_h3_audio_vae_decode_workspace_bytes, minimax_h3_audio_vae_encode,
    minimax_h3_audio_vae_encode_workspace_bytes, minimax_h3_audio_vae_encoded_frames,
    minimax_h3_audio_vae_encoder_required_bytes, minimax_h3_audio_vae_encoder_resident_bytes,
    minimax_h3_audio_vae_encoder_weights, minimax_h3_audio_vae_load, minimax_h3_audio_vae_open,
    minimax_h3_audio_vae_required_bytes, minimax_h3_audio_vae_resident_bytes,
    minimax_h3_audio_vae_weights,
};
use super::dit::{
    MINIMAX_H3_AUDIO_SIGMA_SHIFT, MINIMAX_H3_VIDEO_DEFAULT_STEPS, MINIMAX_H3_VIDEO_FPS,
    MINIMAX_H3_VIDEO_REF_AUDIO, MINIMAX_H3_VIDEO_REF_IMAGE, MINIMAX_H3_VIDEO_REF_VIDEO,
    MINIMAX_H3_VIDEO_REF_VIDEO_AUDIO, MINIMAX_H3_VIDEO_SIGMA_SHIFT, MinimaxH3Dit,
    MinimaxH3PackedLayout, MinimaxH3VideoKeyframe, MinimaxH3VideoRef, MinimaxH3VideoSampleParams,
    minimax_h3_dit_has_audio, minimax_h3_dit_load, minimax_h3_dit_open,
    minimax_h3_dit_required_bytes, minimax_h3_dit_resident_bytes, minimax_h3_dit_sample_video,
    minimax_h3_dit_video_workspace_bytes, minimax_h3_dit_weights, minimax_h3_packed_layout_build,
    minimax_h3_packed_layout_free, minimax_h3_video_align_frames, minimax_h3_video_audio_t,
    minimax_h3_video_latent_t,
};
use super::image_model::{
    BYTES_PER_GIB, MINIMAX_H3_IMAGE_VOCAB, MinimaxH3Admission, MinimaxH3RequestMemory,
    ModelTypeList, PASS_STACK_BYTES, c_str_or_fallback, join_path_bytes, restore_base_minimum,
    run_background_job, try_admit_bytes, write_c_error,
};
use super::image_vae::{MINIMAX_H3_VAE_LATENT_CHANNELS, MINIMAX_H3_VAE_SPATIAL_RATIO};
use super::lora::{
    MinimaxH3Lora, minimax_h3_lora_load, minimax_h3_lora_open, minimax_h3_lora_required_bytes,
    minimax_h3_lora_resident_bytes, minimax_h3_lora_weights,
};
use super::quant::{MINIMAX_H3_RGB_CHANNELS, MinimaxH3RunHooks, c_alloc_zeroed};
use super::text_encoder::{
    MINIMAX_H3_TEXT_DIM, MINIMAX_H3_TEXT_LAYERS, MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
    MinimaxH3TextEncoder, minimax_h3_text_encoder_load, minimax_h3_text_encoder_open,
    minimax_h3_text_encoder_required_bytes, minimax_h3_text_encoder_resident_bytes,
    minimax_h3_text_encoder_tokenizer, minimax_h3_text_encoder_weights,
    minimax_h3_text_encoder_workspace_bytes,
};
use super::video_vae::{
    MinimaxH3VideoVae, minimax_h3_video_vae_decode, minimax_h3_video_vae_decode_plan,
    minimax_h3_video_vae_decode_workspace_bytes, minimax_h3_video_vae_encode,
    minimax_h3_video_vae_encode_latent_t, minimax_h3_video_vae_encode_workspace_bytes,
    minimax_h3_video_vae_encoder_required_bytes, minimax_h3_video_vae_encoder_resident_bytes,
    minimax_h3_video_vae_encoder_weights, minimax_h3_video_vae_load, minimax_h3_video_vae_open,
    minimax_h3_video_vae_required_bytes, minimax_h3_video_vae_resident_bytes,
    minimax_h3_video_vae_weights,
};
use super::vision_encoder::{
    MINIMAX_H3_VIDEO_COND_AUDIO, MINIMAX_H3_VIDEO_COND_IMAGE, MINIMAX_H3_VIDEO_COND_VIDEO,
    MinimaxH3VideoCondItem, MinimaxH3VideoPromptLayout, MinimaxH3VisionEncoder,
    minimax_h3_encode_video_prompt, minimax_h3_video_prompt_build_layout,
    minimax_h3_video_prompt_layout_free, minimax_h3_vision_encoder_open,
    minimax_h3_vision_encoder_required_bytes, minimax_h3_vision_encoder_resident_bytes,
    minimax_h3_vision_encoder_weights,
};

/// Spatial multiple in pixels required by the Video VAE (16x) and DiT (2x2 patch).
pub const MINIMAX_H3_VIDEO_PATCH_PX: c_int = 32;

/// Base short edge in pixels for auto-adapted 768p video canvases.
pub const MINIMAX_H3_VIDEO_BASE_SHORT_EDGE: c_int = 768;

/// Default 16:9 768p video canvas width in pixels.
pub const MINIMAX_H3_VIDEO_DEFAULT_WIDTH: c_int = 1344;

/// Default 16:9 768p video canvas height in pixels.
pub const MINIMAX_H3_VIDEO_DEFAULT_HEIGHT: c_int = 768;

/// Default auto-adapted canvas pixel area (`768 * 1344`).
pub const MINIMAX_H3_VIDEO_ADAPT_MAX_PIXELS: i64 = 768 * 1344;

/// Maximum single-axis output dimension in pixels.
pub const MINIMAX_H3_VIDEO_MAX_DIM: c_int = 2048;

/// Maximum explicit canvas pixel area (`2048 * 1152`).
pub const MINIMAX_H3_VIDEO_MAX_CANVAS_AREA: i64 = 2048 * 1152;

/// Minimum output frame count on the `17k + 5` grid at 24 fps.
pub const MINIMAX_H3_VIDEO_MIN_FRAMES: c_int = 5;

/// Default output frame count (~5 s at 24 fps).
pub const MINIMAX_H3_VIDEO_DEFAULT_FRAMES: c_int = 124;

/// Maximum output frame count (~15 s at 24 fps).
pub const MINIMAX_H3_VIDEO_MAX_FRAMES: c_int = 362;

/// Minimum whole-second video duration.
pub const MINIMAX_H3_VIDEO_MIN_SECONDS: c_int = 1;

/// Default whole-second video duration.
pub const MINIMAX_H3_VIDEO_DEFAULT_SECONDS: c_int = 5;

/// Maximum whole-second video duration.
pub const MINIMAX_H3_VIDEO_MAX_SECONDS: c_int = 15;

/// Minimum accepted Euler denoising step count.
pub const MINIMAX_H3_VIDEO_MIN_STEPS: c_int = 1;

/// Maximum accepted Euler denoising step count.
pub const MINIMAX_H3_VIDEO_MAX_STEPS: c_int = 100;

/// Maximum REF2VA reference image count.
pub const MINIMAX_H3_VIDEO_MAX_REF_IMAGES: c_int = 9;

/// Maximum REF2VA reference video count.
pub const MINIMAX_H3_VIDEO_MAX_REF_VIDEOS: c_int = 3;

/// Maximum REF2VA standalone reference audio count.
pub const MINIMAX_H3_VIDEO_MAX_REF_AUDIOS: c_int = 3;

/// Maximum total REF2VA reference input count.
pub const MINIMAX_H3_VIDEO_MAX_TOTAL_REFS: c_int = 12;

/// Maximum short edge in pixels for REF2VA reference images in `"max"` sizing mode.
pub const MINIMAX_H3_VIDEO_REF_IMAGE_MAX_SHORT_EDGE: c_int = 2048;

/// Required guidance scale for CFG-distilled MiniMax-H3 video checkpoints.
pub const MINIMAX_H3_VIDEO_GUIDANCE_SCALE: c_double = 1.0;

/// Qwen3-VL sampling rate in frames per second for reference videos.
const REF_VIDEO_QWEN_FPS: c_int = 2;

/// Stride in 24 fps source frames between Qwen3-VL reference video frames (`24 / 2 = 12`).
const REF_VIDEO_QWEN_STRIDE: c_int = MINIMAX_H3_VIDEO_FPS / REF_VIDEO_QWEN_FPS;

/// Temporal clip step used to crop reference videos down to `17k + 5`.
const REF_VIDEO_CLIP_STEP: c_int = 17;

/// Minimum frame count required for a reference video clip (`5`).
const REF_VIDEO_CLIP_MIN: c_int = 5;

/// Maximum Qwen3-VL conditioning items emitted per reference video (video + optional audio label).
const REF_VIDEO_MAX_QWEN_ITEMS: usize = 2;

/// Maximum conditioning items passed to Qwen3-VL in one REF2VA request.
const MAX_QWEN_COND_ITEMS: usize = (MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize)
    + (MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize) * REF_VIDEO_MAX_QWEN_ITEMS
    + (MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize);

/// Maximum FL2VA keyframe anchors (first frame and last frame).
const MAX_FL2VA_KEYFRAMES: usize = 2;

/// Scratch destination frames held during on-arrival resize (`curr` and Lanczos output).
const REF_VIDEO_RESIZE_SCRATCH_FRAMES: u64 = 2;

/// Resident GPU byte requirements of the eight MiniMax-H3 Video weight groups.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3VideoWeightBytes {
    /// Qwen3-VL text encoder weight bytes.
    pub text: u64,
    /// Qwen3-VL vision tower weight bytes.
    pub vision: u64,
    /// Pruned INT8-ConvRot DiT weight bytes.
    pub dit: u64,
    /// Optional BF16 LoRA weight bytes (`0` when unused).
    pub lora: u64,
    /// INT8-ConvRot 3D Video VAE decoder weight bytes.
    pub video_vae: u64,
    /// FP16 3D Video VAE encoder weight bytes.
    pub video_vae_enc: u64,
    /// FP32 Audio VAE BigVGAN decoder weight bytes.
    pub audio_vae: u64,
    /// FP32 Audio VAE DAC encoder weight bytes.
    pub audio_vae_enc: u64,
}

/// GPU working bytes of each stage of one video request, weights aside.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3VideoStageBytes {
    /// Peak bytes while encoding prompt, vision blocks, and condition latents.
    pub encode: u64,
    /// Peak bytes while running DiT sampling beside prompt hidden rows.
    pub sample: u64,
    /// Peak bytes while decoding video frames with the Video VAE.
    pub decode_video: u64,
    /// Peak bytes while decoding stereo audio with the Audio VAE.
    pub decode_audio: u64,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<MinimaxH3VideoWeightBytes>() == 64);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, text) == 0);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, vision) == 8);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, dit) == 16);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, lora) == 24);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, video_vae) == 32);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, video_vae_enc) == 40);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, audio_vae) == 48);
    assert!(offset_of!(MinimaxH3VideoWeightBytes, audio_vae_enc) == 56);

    assert!(size_of::<MinimaxH3VideoStageBytes>() == 32);
    assert!(offset_of!(MinimaxH3VideoStageBytes, encode) == 0);
    assert!(offset_of!(MinimaxH3VideoStageBytes, sample) == 8);
    assert!(offset_of!(MinimaxH3VideoStageBytes, decode_video) == 16);
    assert!(offset_of!(MinimaxH3VideoStageBytes, decode_audio) == 24);
};

/// Singleton runtime state of the active MiniMax-H3 Video model instance.
struct VideoModelState {
    /// Shared GPU device for the active video model.
    video_gpu: *mut Gpu,
    /// Workspace memory slot owned by the model's `MemoryAccount`.
    video_work_slot: *mut MemorySlot,
    /// Qwen3-VL text encoder handle.
    v_text_enc: *mut MinimaxH3TextEncoder,
    /// Qwen3-VL vision encoder handle.
    v_vision_enc: *mut MinimaxH3VisionEncoder,
    /// Pruned INT8-ConvRot DiT handle.
    v_dit: *mut MinimaxH3Dit,
    /// Optional BF16 LoRA adapter handle.
    v_lora: *mut MinimaxH3Lora,
    /// 3D Video VAE handle.
    v_video_vae: *mut MinimaxH3VideoVae,
    /// Stereo Audio VAE handle.
    v_audio_vae: *mut MinimaxH3AudioVae,
    /// Active DiT checkpoint task variant (`FL2VA` or `REF2VA`).
    active_variant: VideoVariant,
    /// Default Euler denoising step count when requests leave `steps == 0`.
    configured_default_steps: c_int,
    /// Default video flow-matching shift factor.
    configured_shift_video: c_double,
    /// Default audio flow-matching shift factor.
    configured_shift_audio: c_double,
    /// Baseline full-residence minimum computed at open.
    required_full_bytes: u64,
    /// Baseline staged minimum computed at open.
    required_staged_bytes: u64,
    /// Non-zero when all core weight groups fit resident together.
    full_resident: c_int,
    /// Total prompt tokens encoded since open.
    total_prefill_rows: u64,
    /// Total videos generated since open.
    generated_videos: u64,
    /// Total video denoising steps completed since open.
    total_video_steps: u64,
    /// Total seconds spent generating and muxing videos since open.
    total_video_seconds: c_double,
    /// Live prompt-encoder layer (1-based) while prefilling.
    active_prefill_layer: c_int,
    /// Live prompt-encoder token count while prefilling.
    active_prefill_rows: c_int,
    /// Live video generation stage discriminant.
    active_video_stage: c_int,
    /// Live 1-based video denoising step.
    active_video_step: c_int,
    /// Total denoising steps in the active video call.
    active_video_steps_total: c_int,
    /// Count of other active GPU passes contending with the video pass.
    other_passes: c_int,
    /// Remaining measured turn budget in seconds while contending.
    turn_budget: c_double,
}

impl VideoModelState {
    /// Returns the default idle state matching the C static initializers.
    const fn new() -> Self {
        Self {
            video_gpu: ptr::null_mut(),
            video_work_slot: ptr::null_mut(),
            v_text_enc: ptr::null_mut(),
            v_vision_enc: ptr::null_mut(),
            v_dit: ptr::null_mut(),
            v_lora: ptr::null_mut(),
            v_video_vae: ptr::null_mut(),
            v_audio_vae: ptr::null_mut(),
            active_variant: VideoVariant::Fl2va,
            configured_default_steps: MINIMAX_H3_VIDEO_DEFAULT_STEPS,
            configured_shift_video: MINIMAX_H3_VIDEO_SIGMA_SHIFT,
            configured_shift_audio: MINIMAX_H3_AUDIO_SIGMA_SHIFT,
            required_full_bytes: 0,
            required_staged_bytes: 0,
            full_resident: 0,
            total_prefill_rows: 0,
            generated_videos: 0,
            total_video_steps: 0,
            total_video_seconds: 0.0,
            active_prefill_layer: 0,
            active_prefill_rows: 0,
            active_video_stage: VideoStage::None as c_int,
            active_video_step: 0,
            active_video_steps_total: 0,
            other_passes: 0,
            turn_budget: 0.0,
        }
    }
}

/// Global singleton state for the single active MiniMax-H3 Video instance.
static mut STATE: VideoModelState = VideoModelState::new();

/// Arguments and outputs for off-GPU background H.264/AAC MP4 encoding.
struct Mp4EncodeJob {
    /// Decoded RGB24 video frames `[frames, height, width, 3]`.
    rgb: *const u8,
    /// Planar stereo FP32 PCM audio `[2, samples]`.
    pcm: *const c_float,
    /// Output video frame count.
    frames: c_int,
    /// Output frame width in pixels.
    width: c_int,
    /// Output frame height in pixels.
    height: c_int,
    /// Output frame rate in frames per second.
    fps: c_int,
    /// Per-channel audio sample count.
    samples: c_int,
    /// Audio sample rate in Hz.
    sample_rate: c_int,
    /// Encode wait deadline in seconds (`<= 0` uses default).
    timeout_seconds: c_double,
    /// Optional atomic cancellation flag.
    cancelled: *const AtomicI32,
    /// Encoded MP4 output buffer (`free`-able), or null on failure.
    mp4: *mut u8,
    /// Length of `mp4` in bytes.
    mp4_len: usize,
    /// Static error string pointer when `mp4` is null.
    err: *const c_char,
}

/// Encodes RGB frames and planar stereo PCM into MP4 on a background worker thread.
extern "C" fn run_mp4_encode_job(context: *mut c_void) {
    let job = context.cast::<Mp4EncodeJob>();
    // SAFETY: Caller keeps `job` and its referenced pixel/PCM buffers valid until completion.
    unsafe {
        let timeout_s = if (*job).timeout_seconds > 0.0 {
            (*job).timeout_seconds
        } else {
            VIDEO_ENCODE_DEFAULT_TIMEOUT_S
        };
        (*job).mp4 = video_encode_mp4_with_timeout(
            (*job).rgb,
            (*job).frames,
            (*job).width,
            (*job).height,
            (*job).fps,
            (*job).pcm,
            (*job).samples,
            (*job).sample_rate,
            timeout_s,
            (*job).cancelled,
            &raw mut (*job).mp4_len,
            &raw mut (*job).err,
        );
    }
}

/// Clears live per-call progress indicators back to idle.
///
/// # Safety
/// Must run on the active pass thread without concurrent writes to `STATE`.
unsafe fn clear_active_progress() {
    let st = &raw mut STATE;
    // SAFETY: Caller serializes access to singleton progress fields.
    unsafe {
        (*st).active_video_stage = VideoStage::None as c_int;
        (*st).active_prefill_layer = 0;
        (*st).active_prefill_rows = 0;
        (*st).active_video_step = 0;
        (*st).active_video_steps_total = 0;
    }
}

/// Rounds `value` to the nearest positive multiple of [`MINIMAX_H3_VIDEO_PATCH_PX`].
fn round_patch_px(value: f64) -> c_int {
    let patch_f = f64::from(MINIMAX_H3_VIDEO_PATCH_PX);
    let r = (value / patch_f).round() as i64 as c_int * MINIMAX_H3_VIDEO_PATCH_PX;
    r.max(MINIMAX_H3_VIDEO_PATCH_PX)
}

/// Adapts `(width, height)` to a 768-short-edge canvas capped at `768 * 1344` pixels with both
/// axes rounded to 32 pixels.
///
/// # Safety
/// `out_w` and `out_h` must be valid writable pointers; `height` must be non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_adapt_canvas(
    width: c_int,
    height: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
) {
    let base = f64::from(MINIMAX_H3_VIDEO_BASE_SHORT_EDGE);
    let ratio = f64::from(width) / f64::from(height);
    let mut nom_w = if ratio >= 1.0 { base * ratio } else { base };
    let mut nom_h = if ratio >= 1.0 { base } else { base / ratio };
    let max_px = MINIMAX_H3_VIDEO_ADAPT_MAX_PIXELS as f64;
    if nom_w * nom_h > max_px {
        let s = (max_px / (nom_w * nom_h)).sqrt();
        nom_w *= s;
        nom_h *= s;
    }
    // SAFETY: Caller supplies valid writable `out_w` and `out_h`.
    unsafe {
        *out_w = round_patch_px(nom_w);
        *out_h = round_patch_px(nom_h);
    }
}

/// Computes resized target dimensions (multiples of 32 pixels) for a REF2VA reference video of
/// source size `(src_w, src_h)` without upscaling smaller clips.
///
/// # Safety
/// Nullable `out_w` and `out_h` must be writable when non-null; `src_h` must be non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_plan_ref_size(
    src_w: c_int,
    src_h: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
) {
    let mut cw: c_int = 0;
    let mut ch: c_int = 0;
    // SAFETY: `cw` and `ch` are valid stack locals; output pointers are null-checked.
    unsafe {
        minimax_h3_video_adapt_canvas(src_w, src_h, &raw mut cw, &raw mut ch);
        if i64::from(src_w) * i64::from(src_h) < i64::from(cw) * i64::from(ch) {
            cw = round_patch_px(f64::from(src_w));
            ch = round_patch_px(f64::from(src_h));
        }
        if !out_w.is_null() {
            *out_w = cw;
        }
        if !out_h.is_null() {
            *out_h = ch;
        }
    }
}

/// Computes retained host memory bytes for one decoded REF2VA reference video from its allocated
/// RGB frame capacity, Qwen3-VL frame count, resized dimensions, and paired stereo audio samples.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_retained_ref_bytes(
    rgb_frame_cap: c_int,
    qwen_frames: c_int,
    width: c_int,
    height: c_int,
    pcm_samples: c_int,
) -> u64 {
    if width < 1 || height < 1 || rgb_frame_cap < 0 || qwen_frames < 0 || pcm_samples < 0 {
        return 0;
    }
    let frame_bytes = (width as u64) * (height as u64) * (MINIMAX_H3_RGB_CHANNELS as u64);
    (rgb_frame_cap as u64) * frame_bytes
        + (qwen_frames as u64) * frame_bytes
        + (pcm_samples as u64) * (VIDEO_AUDIO_CHANNELS as u64) * (size_of::<f32>() as u64)
}

/// Computes the peak host decode memory in bytes for a reference video clip, or `None` on overflow.
fn ref_decode_peak_bytes(
    src_w: c_int,
    src_h: c_int,
    cw: c_int,
    ch: c_int,
    max_frames: c_int,
    include_audio: bool,
) -> Option<u64> {
    let rgb_ch = MINIMAX_H3_RGB_CHANNELS as u64;
    let qwen_frames = (max_frames as u64).div_ceil(REF_VIDEO_QWEN_STRIDE as u64);
    let dst_frame = (cw as u64).checked_mul(ch as u64)?.checked_mul(rgb_ch)?;
    let src_frame = (src_w as u64)
        .checked_mul(src_h as u64)?
        .checked_mul(rgb_ch)?;
    let frames_bytes = (max_frames as u64).checked_mul(dst_frame)?;
    let qwen_bytes = qwen_frames.checked_mul(dst_frame)?;
    let mut need = frames_bytes
        .checked_add(dst_frame)?
        .checked_add(qwen_bytes)?;
    if cw != src_w || ch != src_h {
        let resize_dst = REF_VIDEO_RESIZE_SCRATCH_FRAMES.checked_mul(dst_frame)?;
        need = need.checked_add(src_frame)?.checked_add(resize_dst)?;
    }
    if include_audio {
        let audio_bytes = (VIDEO_MAX_DECODE_AUDIO_SECONDS as u64)
            * (MINIMAX_H3_AUDIO_SAMPLE_RATE as u64)
            * (VIDEO_AUDIO_CHANNELS as u64)
            * (size_of::<f32>() as u64);
        need = need.checked_add(audio_bytes)?;
    }
    Some(need)
}

/// Computes resized dimensions and reserves peak host decode and retention memory in `slot`
/// before decoding a REF2VA reference video of `(src_w, src_h)` capped at `max_frames`.
///
/// When `slot` is null, writes resized dimensions and sets `*claimed_bytes = 0` without reserving.
/// Returns `1` on success or `0` with `*error` set (and `*never_fits` updated) on refusal.
///
/// # Safety
/// Nullable `slot` must point to a live `MemorySlot` with valid account and `Memory` when
/// non-null. Nullable output pointers must be writable when non-null.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_reserve_ref_decode(
    slot: *mut MemorySlot,
    src_w: c_int,
    src_h: c_int,
    max_frames: c_int,
    include_audio: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
    claimed_bytes: *mut u64,
    never_fits: *mut c_int,
    error: *mut *const c_char,
) -> c_int {
    // SAFETY: Every optional pointer is null-checked before read or write.
    unsafe {
        if !claimed_bytes.is_null() {
            *claimed_bytes = 0;
        }
        if !never_fits.is_null() {
            *never_fits = 0;
        }
        if src_w < 1 || src_h < 1 || max_frames < 1 {
            if !error.is_null() {
                *error = c"reference video geometry is invalid".as_ptr();
            }
            if !never_fits.is_null() {
                *never_fits = 1;
            }
            return 0;
        }

        let mut cw: c_int = 0;
        let mut ch: c_int = 0;
        minimax_h3_video_plan_ref_size(src_w, src_h, &raw mut cw, &raw mut ch);
        if !out_w.is_null() {
            *out_w = cw;
        }
        if !out_h.is_null() {
            *out_h = ch;
        }

        let Some(need_bytes) =
            ref_decode_peak_bytes(src_w, src_h, cw, ch, max_frames, include_audio != 0)
        else {
            if !error.is_null() {
                *error = c"reference video memory requirement overflows".as_ptr();
            }
            if !never_fits.is_null() {
                *never_fits = 1;
            }
            return 0;
        };

        if slot.is_null() {
            return 1;
        }

        let account = (*slot).account;
        let ceiling = memory_ceiling((*account).memory).min((*account).limit);
        if need_bytes > ceiling || (*slot).payload > ceiling - need_bytes {
            if !error.is_null() {
                *error = c"reference video exceeds available memory limit".as_ptr();
            }
            if !never_fits.is_null() {
                *never_fits = 1;
            }
            return 0;
        }
        if memory_wait_for_claim(slot, need_bytes) == 0 {
            if !error.is_null() {
                *error = if is_shutdown_requested() {
                    c"the server is stopping".as_ptr()
                } else {
                    c"reference video does not fit in memory now".as_ptr()
                };
            }
            if !never_fits.is_null() {
                *never_fits = 0;
            }
            return 0;
        }
        if !claimed_bytes.is_null() {
            *claimed_bytes = need_bytes;
        }
        1
    }
}

/// Validates and rounds a requested video canvas size (`0x0` uses `1344x768`) to multiples of
/// 32 pixels within canvas limits. Returns `1` on success or `0` with a message in `error`.
///
/// # Safety
/// Nullable `out_w` and `out_h` must be writable when non-null. When `error` is non-null and
/// `error_cap > 0`, `error` must be writable for `error_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_plan_canvas(
    width: c_int,
    height: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: All output pointers and `error` buffer are null-checked before writing.
    unsafe {
        if width == 0 && height == 0 {
            if !out_w.is_null() {
                *out_w = MINIMAX_H3_VIDEO_DEFAULT_WIDTH;
            }
            if !out_h.is_null() {
                *out_h = MINIMAX_H3_VIDEO_DEFAULT_HEIGHT;
            }
            return 1;
        }
        if !(1..=MINIMAX_H3_VIDEO_MAX_DIM).contains(&width)
            || !(1..=MINIMAX_H3_VIDEO_MAX_DIM).contains(&height)
        {
            write_c_error(
                error,
                error_cap,
                &format!("video dimensions must be between 1 and {MINIMAX_H3_VIDEO_MAX_DIM}"),
            );
            return 0;
        }
        let cw = round_patch_px(f64::from(width));
        let ch = round_patch_px(f64::from(height));
        if cw > MINIMAX_H3_VIDEO_MAX_DIM || ch > MINIMAX_H3_VIDEO_MAX_DIM {
            write_c_error(
                error,
                error_cap,
                &format!("video canvas {cw}x{ch} exceeds {MINIMAX_H3_VIDEO_MAX_DIM} px limit"),
            );
            return 0;
        }
        if i64::from(cw) * i64::from(ch) > MINIMAX_H3_VIDEO_MAX_CANVAS_AREA {
            write_c_error(
                error,
                error_cap,
                &format!(
                    "video canvas {cw}x{ch} exceeds {MINIMAX_H3_VIDEO_MAX_CANVAS_AREA} pixel limit"
                ),
            );
            return 0;
        }
        if !out_w.is_null() {
            *out_w = cw;
        }
        if !out_h.is_null() {
            *out_h = ch;
        }
        1
    }
}

/// Plans aligned video frame count (`17k + 5`), video latent `T` (`5k + 2`), and 40 Hz audio
/// latent `T` from `seconds` or explicit `frames` (`0`/`0` uses `124` frames).
///
/// Returns `1` on success or `0` with a message in `error`.
///
/// # Safety
/// Nullable output pointers must be writable when non-null. When `error` is non-null and
/// `error_cap > 0`, `error` must be writable for `error_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_plan_frames(
    seconds: c_int,
    frames: c_int,
    out_frames: *mut c_int,
    out_t_lat: *mut c_int,
    out_audio_t: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: All output pointers and `error` buffer are null-checked before writing.
    unsafe {
        if frames < 0 || seconds < 0 {
            write_c_error(error, error_cap, "video duration must be positive");
            return 0;
        }
        let raw = if frames > 0 {
            if frames > MINIMAX_H3_VIDEO_MAX_FRAMES {
                write_c_error(
                    error,
                    error_cap,
                    &format!(
                        "video frame count {frames} exceeds {MINIMAX_H3_VIDEO_MAX_FRAMES} limit"
                    ),
                );
                return 0;
            }
            frames
        } else if seconds > 0 {
            if !(MINIMAX_H3_VIDEO_MIN_SECONDS..=MINIMAX_H3_VIDEO_MAX_SECONDS).contains(&seconds) {
                write_c_error(
                    error,
                    error_cap,
                    &format!(
                        "video seconds must be between {MINIMAX_H3_VIDEO_MIN_SECONDS} and {MINIMAX_H3_VIDEO_MAX_SECONDS}"
                    ),
                );
                return 0;
            }
            seconds * MINIMAX_H3_VIDEO_FPS
        } else {
            MINIMAX_H3_VIDEO_DEFAULT_FRAMES
        };
        let aligned = minimax_h3_video_align_frames(raw).min(MINIMAX_H3_VIDEO_MAX_FRAMES);
        if !out_frames.is_null() {
            *out_frames = aligned;
        }
        if !out_t_lat.is_null() {
            *out_t_lat = minimax_h3_video_latent_t(aligned);
        }
        if !out_audio_t.is_null() {
            *out_audio_t = minimax_h3_video_audio_t(aligned);
        }
        1
    }
}

/// Computes full-residence and staged peak GPU memory bytes for a video request given weight
/// sizes, stage workspaces, and on-demand encoder flags.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_plan_request_memory(
    weights: MinimaxH3VideoWeightBytes,
    stages: MinimaxH3VideoStageBytes,
    needs_vision: c_int,
    needs_video_enc: c_int,
    needs_audio_enc: c_int,
) -> MinimaxH3RequestMemory {
    let core = weights.text + weights.dit + weights.lora + weights.video_vae + weights.audio_vae;
    let enc_extra = (if needs_vision != 0 { weights.vision } else { 0 })
        + (if needs_video_enc != 0 {
            weights.video_vae_enc
        } else {
            0
        })
        + (if needs_audio_enc != 0 {
            weights.audio_vae_enc
        } else {
            0
        });
    let decode_ws = stages.decode_video.max(stages.decode_audio);
    let full = (core + enc_extra + stages.encode)
        .max(core + stages.sample)
        .max(core + decode_ws);

    let stage1 = weights.text + enc_extra + stages.encode;
    let stage2 = weights.dit + weights.lora + stages.sample;
    let stage3 =
        (weights.video_vae + stages.decode_video).max(weights.audio_vae + stages.decode_audio);
    let staged = stage1.max(stage2).max(stage3);
    MinimaxH3RequestMemory {
        full_bytes: full,
        staged_bytes: staged,
    }
}

/// Reserves GPU memory in `account` for a planned video before running the text encoder.
///
/// Sets `*out_use_full` on [`MinimaxH3Admission::Admitted`], or writes `error` and leaves
/// `account.minimum` unchanged on refusal.
///
/// # Safety
/// `account` and `(*account).memory` must be valid live pointers. Nullable `out_use_full` must be
/// writable when non-null. When `error` is non-null and `error_cap > 0`, `error` must be writable
/// for `error_cap` bytes.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_admit_request(
    account: *mut MemoryAccount,
    prefer_full: c_int,
    staged_base: u64,
    width: c_int,
    height: c_int,
    frames: c_int,
    req_mem: MinimaxH3RequestMemory,
    out_use_full: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> MinimaxH3Admission {
    // SAFETY: Caller passes a live `MemoryAccount` and valid optional output pointers.
    unsafe {
        let ceiling = memory_ceiling((*account).memory).min((*account).limit);
        let staged_target = req_mem.staged_bytes.max(staged_base);
        if staged_target > ceiling {
            write_c_error(
                error,
                error_cap,
                &format!(
                    "video {width}x{height} ({frames} frames) needs {:.1} GiB of memory, more \
                     than the {:.1} GiB that this model may use",
                    (staged_target as f64) / BYTES_PER_GIB,
                    (ceiling as f64) / BYTES_PER_GIB,
                ),
            );
            return MinimaxH3Admission::NeverFits;
        }
        if prefer_full != 0 {
            let full_target = req_mem.full_bytes.max((*account).minimum);
            if full_target <= ceiling && try_admit_bytes(account, full_target) != 0 {
                if !out_use_full.is_null() {
                    *out_use_full = 1;
                }
                return MinimaxH3Admission::Admitted;
            }
            if is_shutdown_requested() {
                return MinimaxH3Admission::NotNow;
            }
        }
        if try_admit_bytes(account, staged_target) != 0 {
            if !out_use_full.is_null() {
                *out_use_full = 0;
            }
            return MinimaxH3Admission::Admitted;
        }
        if !is_shutdown_requested() {
            write_c_error(
                error,
                error_cap,
                &format!(
                    "video {width}x{height} ({frames} frames) needs {:.1} GiB of memory, which \
                     does not fit now",
                    (staged_target as f64) / BYTES_PER_GIB,
                ),
            );
        }
        MinimaxH3Admission::NotNow
    }
}

/// Reads resident weight requirements of all eight MiniMax-H3 Video weight groups.
///
/// # Safety
/// Must be called after `open_submodels` initializes the singleton sub-model handles.
unsafe fn read_weight_bytes() -> MinimaxH3VideoWeightBytes {
    let st = &raw const STATE;
    // SAFETY: Caller ensures singleton sub-model handles are initialized (`v_lora` may be null).
    unsafe {
        MinimaxH3VideoWeightBytes {
            text: minimax_h3_text_encoder_required_bytes((*st).v_text_enc),
            vision: minimax_h3_vision_encoder_required_bytes((*st).v_vision_enc),
            dit: minimax_h3_dit_required_bytes((*st).v_dit),
            lora: minimax_h3_lora_required_bytes((*st).v_lora),
            video_vae: minimax_h3_video_vae_required_bytes((*st).v_video_vae),
            video_vae_enc: minimax_h3_video_vae_encoder_required_bytes((*st).v_video_vae),
            audio_vae: minimax_h3_audio_vae_required_bytes((*st).v_audio_vae),
            audio_vae_enc: minimax_h3_audio_vae_encoder_required_bytes((*st).v_audio_vae),
        }
    }
}

/// Resolves the directory containing `tokenizer.json` under `dir`.
///
/// Checks `dir/tokenizer.json`, then `dir/tokenizer/tokenizer.json`, falling back to
/// `dir/processor`.
///
/// # Safety
/// `dir` must be a valid NUL-terminated C string.
unsafe fn resolve_tokenizer_dir(dir: *const c_char) -> CString {
    // SAFETY: Caller supplies a valid NUL-terminated path string.
    let dir_bytes = unsafe { CStr::from_ptr(dir).to_bytes() };
    let root_probe = join_path_bytes(dir_bytes, b"/tokenizer.json");
    // SAFETY: `root_probe` is a NUL-terminated path passed to POSIX `access`.
    if unsafe { libc::access(root_probe.as_ptr(), libc::R_OK) } == 0 {
        return join_path_bytes(dir_bytes, b"");
    }
    let tok_probe = join_path_bytes(dir_bytes, b"/tokenizer/tokenizer.json");
    // SAFETY: `tok_probe` is a NUL-terminated path passed to POSIX `access`.
    if unsafe { libc::access(tok_probe.as_ptr(), libc::R_OK) } == 0 {
        return join_path_bytes(dir_bytes, b"/tokenizer");
    }
    join_path_bytes(dir_bytes, b"/processor")
}

/// Pins or unpins the core video generation weight groups together.
///
/// # Safety
/// Must run while `STATE` handles are not concurrently initialized or destroyed.
unsafe fn pin_core_groups(pinned: c_int) {
    let st = &raw const STATE;
    // SAFETY: Reads stable singleton pointers and passes valid slots to `memory_pin`.
    unsafe {
        if !(*st).v_text_enc.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_text_encoder_weights((*st).v_text_enc)),
                pinned,
            );
        }
        if !(*st).v_dit.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_dit_weights((*st).v_dit)),
                pinned,
            );
        }
        if !(*st).v_lora.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_lora_weights((*st).v_lora)),
                pinned,
            );
        }
        if !(*st).v_video_vae.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_video_vae_weights((*st).v_video_vae)),
                pinned,
            );
        }
        if !(*st).v_audio_vae.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_audio_vae_weights((*st).v_audio_vae)),
                pinned,
            );
        }
    }
}

/// Pins or unpins the on-demand conditioning encoder weight groups.
///
/// # Safety
/// Must run while `STATE` handles are not concurrently initialized or destroyed.
unsafe fn pin_cond_groups(pinned: c_int) {
    let st = &raw const STATE;
    // SAFETY: Reads stable singleton pointers and passes valid slots to `memory_pin`.
    unsafe {
        if !(*st).v_vision_enc.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_vision_encoder_weights((*st).v_vision_enc)),
                pinned,
            );
        }
        if !(*st).v_video_vae.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_video_vae_encoder_weights((*st).v_video_vae)),
                pinned,
            );
        }
        if !(*st).v_audio_vae.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_audio_vae_encoder_weights((*st).v_audio_vae)),
                pinned,
            );
        }
    }
}

/// Resizes an RGB image with Lanczos keeping aspect ratio to cover `(tw, th)`, then center-crops
/// to exact `(tw, th)`, returning a C-heap buffer (`free`-able).
///
/// # Safety
/// `rgb` must be readable for `sw * sh * 3` bytes with positive dimensions.
unsafe fn resize_cover_crop_rgb(
    rgb: *const u8,
    sw: c_int,
    sh: c_int,
    tw: c_int,
    th: c_int,
) -> *mut u8 {
    let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
    // SAFETY: Caller supplies a valid RGB input buffer covering `sw * sh * 3` bytes.
    unsafe {
        if sw == tw && sh == th {
            let bytes = (tw as usize) * (th as usize) * rgb_ch;
            let copy = c_alloc_zeroed(bytes).cast::<u8>();
            ptr::copy_nonoverlapping(rgb, copy, bytes);
            return copy;
        }
        let scale = (f64::from(tw) / f64::from(sw)).max(f64::from(th) / f64::from(sh));
        let rw = ((f64::from(sw) * scale).round() as i64 as c_int).max(tw);
        let rh = ((f64::from(sh) * scale).round() as i64 as c_int).max(th);
        let scaled = image_resize_rgb_lanczos(rgb, sw, sh, rw, rh);
        if rw == tw && rh == th {
            return scaled;
        }
        let cropped = c_alloc_zeroed((tw as usize) * (th as usize) * rgb_ch).cast::<u8>();
        let x0 = ((rw - tw) / 2) as usize;
        let y0 = ((rh - th) / 2) as usize;
        let dst_stride = (tw as usize) * rgb_ch;
        let src_stride = (rw as usize) * rgb_ch;
        for y in 0..(th as usize) {
            ptr::copy_nonoverlapping(
                scaled.add((y0 + y) * src_stride + x0 * rgb_ch),
                cropped.add(y * dst_stride),
                dst_stride,
            );
        }
        libc::free(scaled.cast::<c_void>());
        cropped
    }
}

/// Opens the MiniMax-H3 Video sub-models once (idempotent) and returns `(full_bytes, staged_bytes)`.
///
/// # Safety
/// `gpu`, `work`, `(*work).account`, `dir`, and `o` (with non-null `family.minimax_h3_video`
/// required checkpoint paths on first open) must be valid live pointers.
pub(super) unsafe fn open_submodels(
    gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) -> (u64, u64) {
    let st = &raw mut STATE;
    // SAFETY: Initializes singleton sub-model handles once on the engine loader thread.
    unsafe {
        if (*st).v_text_enc.is_null() {
            let missing = o.is_null()
                || (*o).family.minimax_h3_video.text_encoder.is_null()
                || (*o).family.minimax_h3_video.dit.is_null()
                || (*o).family.minimax_h3_video.vae.is_null()
                || (*o).family.minimax_h3_video.audio_vae.is_null();
            if missing {
                let dir_text = c_str_or_fallback(dir, "");
                die_msg(&format!(
                    "{dir_text}: MiniMax-H3 Video requires text_encoder, dit, vae and audio_vae \
                     paths"
                ));
            }
            let vo = (*o).family.minimax_h3_video;
            (*st).video_gpu = gpu;
            (*st).video_work_slot = work;
            (*st).active_variant = vo.variant;
            (*st).configured_default_steps = if vo.default_steps > 0 {
                vo.default_steps
            } else {
                MINIMAX_H3_VIDEO_DEFAULT_STEPS
            };
            (*st).configured_shift_video = if vo.shift_video > 0.0 {
                vo.shift_video
            } else {
                MINIMAX_H3_VIDEO_SIGMA_SHIFT
            };
            (*st).configured_shift_audio = if vo.shift_audio > 0.0 {
                vo.shift_audio
            } else {
                MINIMAX_H3_AUDIO_SIGMA_SHIFT
            };

            let tok_dir = resolve_tokenizer_dir(dir);
            let account = (*work).account;
            let text_enc =
                minimax_h3_text_encoder_open(gpu, account, vo.text_encoder, tok_dir.as_ptr());
            let vision_enc = minimax_h3_vision_encoder_open(text_enc, account);
            let dit = minimax_h3_dit_open(gpu, account, vo.dit);
            if minimax_h3_dit_has_audio(dit) == 0 {
                let dit_text = c_str_or_fallback(vo.dit, "");
                die_msg(&format!(
                    "{dit_text}: DiT checkpoint has no audio stream (expected FL2VA or REF2VA \
                     video checkpoint)"
                ));
            }
            let lora = if !vo.lora.is_null() && *vo.lora != 0 {
                let strength = if vo.lora_strength > 0.0 {
                    vo.lora_strength
                } else {
                    1.0
                };
                minimax_h3_lora_open(gpu, account, vo.lora, strength)
            } else {
                ptr::null_mut()
            };
            let video_vae = minimax_h3_video_vae_open(gpu, account, vo.vae);
            let audio_vae = minimax_h3_audio_vae_open(gpu, account, vo.audio_vae);
            (*st).v_text_enc = text_enc;
            (*st).v_vision_enc = vision_enc;
            (*st).v_dit = dit;
            (*st).v_lora = lora;
            (*st).v_video_vae = video_vae;
            (*st).v_audio_vae = audio_vae;

            let def_t = minimax_h3_video_latent_t(MINIMAX_H3_VIDEO_DEFAULT_FRAMES);
            let def_at = minimax_h3_video_audio_t(MINIMAX_H3_VIDEO_DEFAULT_FRAMES);
            let def_frame_rows = (MINIMAX_H3_VIDEO_DEFAULT_WIDTH / MINIMAX_H3_VIDEO_PATCH_PX)
                * (MINIMAX_H3_VIDEO_DEFAULT_HEIGHT / MINIMAX_H3_VIDEO_PATCH_PX);
            let def_vis = def_t * def_frame_rows;
            let def_aud = def_at * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
            let text_hidden_bytes = (MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as u64)
                * (MINIMAX_H3_TEXT_DIM as u64)
                * (size_of::<f32>() as u64);
            let def_stages = MinimaxH3VideoStageBytes {
                encode: minimax_h3_text_encoder_workspace_bytes(
                    MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
                    0,
                ) + text_hidden_bytes,
                sample: minimax_h3_dit_video_workspace_bytes(
                    0, def_vis, def_vis, def_aud, def_aud, lora,
                ) + text_hidden_bytes,
                decode_video: minimax_h3_video_vae_decode_workspace_bytes(),
                decode_audio: minimax_h3_audio_vae_decode_workspace_bytes(def_at),
            };
            let wb = read_weight_bytes();
            let full_mem = minimax_h3_video_plan_request_memory(wb, def_stages, 0, 0, 0);
            (*st).required_full_bytes = full_mem.full_bytes;

            let min_t = minimax_h3_video_latent_t(MINIMAX_H3_VIDEO_MIN_FRAMES);
            let min_at = minimax_h3_video_audio_t(MINIMAX_H3_VIDEO_MIN_FRAMES);
            let min_aud = min_at * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
            let min_stages = MinimaxH3VideoStageBytes {
                encode: minimax_h3_text_encoder_workspace_bytes(1, 0),
                sample: minimax_h3_dit_video_workspace_bytes(
                    0, min_t, min_t, min_aud, min_aud, lora,
                ),
                decode_video: minimax_h3_video_vae_decode_workspace_bytes(),
                decode_audio: minimax_h3_audio_vae_decode_workspace_bytes(min_at),
            };
            let min_mem = minimax_h3_video_plan_request_memory(wb, min_stages, 0, 0, 0);
            (*st).required_staged_bytes = min_mem.staged_bytes;
        }
        ((*st).required_full_bytes, (*st).required_staged_bytes)
    }
}

/// Returns the core video `WeightGroup` pointers (text encoder, DiT, optional LoRA, video VAE
/// decoder, and audio VAE decoder).
///
/// # Safety
/// Must be called after `open_submodels` succeeds.
pub(super) unsafe fn core_weight_groups() -> Vec<*mut WeightGroup> {
    let st = &raw const STATE;
    let mut groups = Vec::with_capacity(5);
    // SAFETY: Reads singleton sub-model handles initialized by `open_submodels`.
    unsafe {
        if !(*st).v_text_enc.is_null() {
            groups.push(minimax_h3_text_encoder_weights((*st).v_text_enc));
        }
        if !(*st).v_dit.is_null() {
            groups.push(minimax_h3_dit_weights((*st).v_dit));
        }
        if !(*st).v_lora.is_null() {
            groups.push(minimax_h3_lora_weights((*st).v_lora));
        }
        if !(*st).v_video_vae.is_null() {
            groups.push(minimax_h3_video_vae_weights((*st).v_video_vae));
        }
        if !(*st).v_audio_vae.is_null() {
            groups.push(minimax_h3_audio_vae_weights((*st).v_audio_vae));
        }
    }
    groups
}

/// Updates the recorded full-residency mode flag.
///
/// # Safety
/// Caller must serialize state updates with loading and request execution.
pub(super) unsafe fn set_full_resident(full: bool) {
    let st = &raw mut STATE;
    // SAFETY: Caller serializes singleton access.
    unsafe {
        (*st).full_resident = c_int::from(full);
    }
}

/// Returns the singleton workspace slot pointer, or null before open.
pub(super) fn work_slot_ptr() -> *mut MemorySlot {
    // SAFETY: Reads a single pointer field from the singleton state.
    unsafe { ptr::read(&raw const STATE.video_work_slot) }
}

/// Returns the singleton GPU device pointer, or null before open.
pub(super) fn gpu_ptr() -> *mut Gpu {
    // SAFETY: Reads a single pointer field from the singleton state.
    unsafe { ptr::read(&raw const STATE.video_gpu) }
}

/// Copies video model counters into `out`.
///
/// # Safety
/// `out` must be a valid writable pointer.
pub(super) unsafe fn read_counters_into(out: *mut ModelCounters) {
    // SAFETY: Delegates to `minimax_h3_video_read_counters`.
    unsafe { minimax_h3_video_read_counters(out) };
}

/// Copies video model limits into `out`.
///
/// # Safety
/// `out` must be a valid writable pointer.
pub(super) unsafe fn read_limits_into(out: *mut VideoLimits) {
    // SAFETY: Delegates to `minimax_h3_video_read_limits`.
    unsafe { minimax_h3_video_read_limits(out) };
}

/// Runs one raw video generation pass via `minimax_h3_video_generate`.
///
/// # Safety
/// Same requirements as `ModelOps::generate_video`.
pub(super) unsafe fn generate_raw(
    req: *const VideoRequest,
    wait: *const PassWait,
    cancelled: *const AtomicI32,
    out: *mut VideoResult,
) -> c_int {
    // SAFETY: Delegates directly to `minimax_h3_video_generate`.
    unsafe { minimax_h3_video_generate(req, wait, cancelled, out) }
}

/// Opens MiniMax-H3 Video sub-models on first call and loads core weights in full-residence mode,
/// falling back to staged loading when memory is tight.
unsafe extern "C" fn minimax_h3_video_load(
    gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) -> c_int {
    let st = &raw mut STATE;
    // SAFETY: Called by the engine loader with valid `gpu`, `work`, `dir`, and `o`.
    unsafe {
        let (full_bytes, staged_bytes) = open_submodels(gpu, work, dir, o);
        let account = (*(*st).video_work_slot).account;

        pin_core_groups(1);
        if memory_wait_for_minimum(account, full_bytes) != 0
            && minimax_h3_text_encoder_load((*st).v_text_enc) != 0
            && minimax_h3_dit_load((*st).v_dit) != 0
            && minimax_h3_lora_load((*st).v_lora) != 0
            && minimax_h3_video_vae_load((*st).v_video_vae) != 0
            && minimax_h3_audio_vae_load((*st).v_audio_vae) != 0
        {
            (*st).full_resident = 1;
            return 1;
        }
        pin_core_groups(0);
        let _ = memory_set_minimum(account, 0, MemoryAdmission::Required);
        if is_shutdown_requested() {
            return 0;
        }

        let text_slot = weight_group_slot(minimax_h3_text_encoder_weights((*st).v_text_enc));
        memory_pin(text_slot, 1);
        if memory_wait_for_minimum(account, staged_bytes) == 0
            || minimax_h3_text_encoder_load((*st).v_text_enc) == 0
        {
            memory_pin(text_slot, 0);
            let _ = memory_set_minimum(account, 0, MemoryAdmission::Required);
            return 0;
        }
        memory_pin(text_slot, 0);
        (*st).full_resident = 0;
        let dir_text = c_str_or_fallback(dir, "");
        say_msg(&format!(
            "{dir_text}: full residence ({:.1} GiB) did not fit; running staged ({:.1} GiB)",
            (full_bytes as f64) / BYTES_PER_GIB,
            (staged_bytes as f64) / BYTES_PER_GIB,
        ));
        1
    }
}

/// Returns null because MiniMax-H3 Video manages multiple weight groups.
unsafe extern "C" fn minimax_h3_video_weight_slot() -> *mut MemorySlot {
    ptr::null_mut()
}

/// Returns non-zero when the active residency mode's weight groups are resident.
unsafe extern "C" fn minimax_h3_video_is_loaded() -> c_int {
    let st = &raw const STATE;
    // SAFETY: Checks non-null sub-model pointers before inspecting slot readiness.
    unsafe {
        if (*st).v_text_enc.is_null()
            || (*st).v_dit.is_null()
            || (*st).v_video_vae.is_null()
            || (*st).v_audio_vae.is_null()
        {
            return 0;
        }
        let t_ok = memory_ready(weight_group_slot(minimax_h3_text_encoder_weights(
            (*st).v_text_enc,
        ))) != 0;
        let d_ok = memory_ready(weight_group_slot(minimax_h3_dit_weights((*st).v_dit))) != 0;
        let l_ok = (*st).v_lora.is_null()
            || memory_ready(weight_group_slot(minimax_h3_lora_weights((*st).v_lora))) != 0;
        let vv_ok = memory_ready(weight_group_slot(minimax_h3_video_vae_weights(
            (*st).v_video_vae,
        ))) != 0;
        let av_ok = memory_ready(weight_group_slot(minimax_h3_audio_vae_weights(
            (*st).v_audio_vae,
        ))) != 0;
        if (*st).full_resident != 0 {
            c_int::from(t_ok && d_ok && l_ok && vv_ok && av_ok)
        } else {
            c_int::from(t_ok || d_ok || vv_ok || av_ok)
        }
    }
}

/// Pins core weight groups while a request runs and unpins all groups when idle.
unsafe extern "C" fn minimax_h3_video_set_request_running(running: c_int) {
    let st = &raw const STATE;
    // SAFETY: Serialized by the engine pass scheduler.
    unsafe {
        if running != 0 {
            if (*st).full_resident != 0 {
                pin_core_groups(1);
            }
            return;
        }
        pin_core_groups(0);
        pin_cond_groups(0);
    }
}

/// Copies MiniMax-H3 Video counters, live stage progress, and resident bytes into `c`.
unsafe extern "C" fn minimax_h3_video_read_counters(c: *mut ModelCounters) {
    let st = &raw const STATE;
    // SAFETY: Caller supplies a writable `c`; sub-model pointers are null-checked.
    unsafe {
        let mut resident = 0u64;
        if !(*st).v_text_enc.is_null() {
            resident += minimax_h3_text_encoder_resident_bytes((*st).v_text_enc);
        }
        if !(*st).v_vision_enc.is_null() {
            resident += minimax_h3_vision_encoder_resident_bytes((*st).v_vision_enc);
        }
        if !(*st).v_dit.is_null() {
            resident += minimax_h3_dit_resident_bytes((*st).v_dit);
        }
        if !(*st).v_lora.is_null() {
            resident += minimax_h3_lora_resident_bytes((*st).v_lora);
        }
        if !(*st).v_video_vae.is_null() {
            resident += minimax_h3_video_vae_resident_bytes((*st).v_video_vae);
            resident += minimax_h3_video_vae_encoder_resident_bytes((*st).v_video_vae);
        }
        if !(*st).v_audio_vae.is_null() {
            resident += minimax_h3_audio_vae_resident_bytes((*st).v_audio_vae);
            resident += minimax_h3_audio_vae_encoder_resident_bytes((*st).v_audio_vae);
        }
        *c = ModelCounters {
            prefill_rows: (*st).total_prefill_rows,
            prefill_layer: (*st).active_prefill_layer,
            prefill_rows_now: (*st).active_prefill_rows,
            generated_videos: (*st).generated_videos,
            video_steps: (*st).total_video_steps,
            video_seconds: (*st).total_video_seconds,
            video_stage: (*st).active_video_stage,
            video_step: (*st).active_video_step,
            video_steps_total: (*st).active_video_steps_total,
            layers: MINIMAX_H3_TEXT_LAYERS,
            dense_bytes: resident,
            required_bytes: (*st).required_staged_bytes,
            ..ModelCounters::default()
        };
    }
}

/// Returns the Qwen3-VL tokenizer vocabulary size.
unsafe extern "C" fn minimax_h3_video_vocab_size() -> c_int {
    MINIMAX_H3_IMAGE_VOCAB
}

/// Returns `0` because MiniMax-H3 Video has no routed expert cache.
unsafe extern "C" fn minimax_h3_video_run_idle_work() -> c_int {
    0
}

/// Writes MiniMax-H3 Video input and output limits into `out`.
unsafe extern "C" fn minimax_h3_video_read_limits(out: *mut VideoLimits) {
    let st = &raw const STATE;
    // SAFETY: Caller supplies a writable `VideoLimits` pointer.
    unsafe {
        *out = VideoLimits {
            max_prompt_tokens: MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
            patch_px: MINIMAX_H3_VIDEO_PATCH_PX,
            max_dim: MINIMAX_H3_VIDEO_MAX_DIM,
            default_width: MINIMAX_H3_VIDEO_DEFAULT_WIDTH,
            default_height: MINIMAX_H3_VIDEO_DEFAULT_HEIGHT,
            max_canvas_area: MINIMAX_H3_VIDEO_MAX_CANVAS_AREA,
            fps: MINIMAX_H3_VIDEO_FPS,
            min_frames: MINIMAX_H3_VIDEO_MIN_FRAMES,
            max_frames: MINIMAX_H3_VIDEO_MAX_FRAMES,
            default_frames: MINIMAX_H3_VIDEO_DEFAULT_FRAMES,
            min_seconds: MINIMAX_H3_VIDEO_MIN_SECONDS,
            max_seconds: MINIMAX_H3_VIDEO_MAX_SECONDS,
            default_seconds: MINIMAX_H3_VIDEO_DEFAULT_SECONDS,
            min_steps: MINIMAX_H3_VIDEO_MIN_STEPS,
            max_steps: MINIMAX_H3_VIDEO_MAX_STEPS,
            default_steps: (*st).configured_default_steps,
            max_ref_images: MINIMAX_H3_VIDEO_MAX_REF_IMAGES,
            max_ref_videos: MINIMAX_H3_VIDEO_MAX_REF_VIDEOS,
            max_ref_audios: MINIMAX_H3_VIDEO_MAX_REF_AUDIOS,
            max_total_refs: MINIMAX_H3_VIDEO_MAX_TOTAL_REFS,
            variant: (*st).active_variant,
            guidance_scale: MINIMAX_H3_VIDEO_GUIDANCE_SCALE,
            default_shift_video: (*st).configured_shift_video,
            default_shift_audio: (*st).configured_shift_audio,
        };
    }
}

/// Writes a runtime failure message matching cancellation, shutdown, or memory exhaustion.
///
/// # Safety
/// `out` must be writable; `hooks` must be valid when non-null.
unsafe fn set_runtime_error(out: *mut VideoResult, hooks: *const MinimaxH3RunHooks) {
    // SAFETY: Caller supplies writable `out` and nullable live `hooks`.
    unsafe {
        let cancelled = !hooks.is_null()
            && !(*hooks).cancelled.is_null()
            && (*(*hooks).cancelled).load(Ordering::Acquire) != 0;
        let msg = if cancelled {
            "request cancelled"
        } else if is_shutdown_requested() {
            "the server is stopping"
        } else {
            "video generation failed: memory is short"
        };
        write_c_error((*out).error.as_mut_ptr(), VIDEO_ERROR_BYTES, msg);
    }
}

/// Decoded and resized conditioning inputs owned for one video request.
struct VideoCondState {
    /// FL2VA resized first/last frame RGB buffers `[canvas_h, canvas_w, 3]`.
    kf_rgb: [*mut u8; MAX_FL2VA_KEYFRAMES],
    /// Encoded Video VAE latents `[24, 1, h_lat, w_lat]` for each FL2VA keyframe.
    kf_latents: [*mut f32; MAX_FL2VA_KEYFRAMES],
    /// Active FL2VA keyframe count (`0..=2`).
    kf_count: c_int,

    /// REF2VA resized reference image RGB buffers.
    ref_img_rgb: [*mut u8; MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
    /// REF2VA resized reference image widths in pixels.
    ref_img_w: [c_int; MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
    /// REF2VA resized reference image heights in pixels.
    ref_img_h: [c_int; MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
    /// Encoded Video VAE latents for each REF2VA reference image.
    ref_img_lat: [*mut f32; MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
    /// Active REF2VA reference image count.
    ref_img_count: c_int,

    /// REF2VA resized 24 fps reference video RGB buffers.
    ref_vid_rgb: [*mut u8; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// REF2VA 2 fps subsampled reference video RGB buffers for Qwen3-VL.
    ref_vid_qwen_rgb: [*mut u8; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// REF2VA resized reference video widths in pixels.
    ref_vid_w: [c_int; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// REF2VA resized reference video heights in pixels.
    ref_vid_h: [c_int; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// REF2VA reference video frame counts at 24 fps.
    ref_vid_frames: [c_int; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// REF2VA reference video 32 kHz planar stereo PCM soundtracks.
    ref_vid_pcm: [*mut f32; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// Per-channel PCM sample counts of `ref_vid_pcm`.
    ref_vid_pcm_samples: [c_int; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// Encoded Video VAE latents for each REF2VA reference video.
    ref_vid_lat: [*mut f32; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// Encoded Audio VAE latents for each REF2VA reference video soundtrack.
    ref_vid_aud_lat: [*mut f32; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// Temporal latent frame counts for each REF2VA reference video.
    ref_vid_t_lat: [c_int; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// 40 Hz audio latent frame counts for each REF2VA reference video soundtrack.
    ref_vid_audio_t: [c_int; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
    /// Active REF2VA reference video count.
    ref_vid_count: c_int,

    /// REF2VA standalone reference audio 32 kHz planar stereo PCM buffers.
    ref_aud_pcm: [*mut f32; MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
    /// Per-channel PCM sample counts of `ref_aud_pcm`.
    ref_aud_samples: [c_int; MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
    /// Encoded Audio VAE latents for each standalone reference audio clip.
    ref_aud_lat: [*mut f32; MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
    /// 40 Hz audio latent frame counts for each standalone reference audio clip.
    ref_aud_t: [c_int; MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
    /// Active REF2VA standalone reference audio count.
    ref_aud_count: c_int,

    /// Qwen3-VL conditioning item array referencing buffers above.
    qwen_items: [MinimaxH3VideoCondItem; MAX_QWEN_COND_ITEMS],
    /// Active entry count in `qwen_items`.
    qwen_item_count: c_int,

    /// DiT FL2VA keyframe descriptors referencing encoded latents above.
    dit_kfs: [MinimaxH3VideoKeyframe; MAX_FL2VA_KEYFRAMES],
    /// DiT REF2VA reference descriptors referencing encoded latents above.
    dit_refs: [MinimaxH3VideoRef; MINIMAX_H3_VIDEO_MAX_TOTAL_REFS as usize],
    /// Active entry count in `dit_refs`.
    dit_ref_count: c_int,
    /// Host conditioning bytes currently claimed in `video_work_slot`.
    reserved_work_bytes: u64,
}

impl Default for VideoCondState {
    fn default() -> Self {
        Self {
            kf_rgb: [ptr::null_mut(); MAX_FL2VA_KEYFRAMES],
            kf_latents: [ptr::null_mut(); MAX_FL2VA_KEYFRAMES],
            kf_count: 0,
            ref_img_rgb: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
            ref_img_w: [0; MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
            ref_img_h: [0; MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
            ref_img_lat: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_IMAGES as usize],
            ref_img_count: 0,
            ref_vid_rgb: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_qwen_rgb: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_w: [0; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_h: [0; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_frames: [0; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_pcm: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_pcm_samples: [0; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_lat: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_aud_lat: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_t_lat: [0; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_audio_t: [0; MINIMAX_H3_VIDEO_MAX_REF_VIDEOS as usize],
            ref_vid_count: 0,
            ref_aud_pcm: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
            ref_aud_samples: [0; MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
            ref_aud_lat: [ptr::null_mut(); MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
            ref_aud_t: [0; MINIMAX_H3_VIDEO_MAX_REF_AUDIOS as usize],
            ref_aud_count: 0,
            qwen_items: [MinimaxH3VideoCondItem::default(); MAX_QWEN_COND_ITEMS],
            qwen_item_count: 0,
            dit_kfs: [MinimaxH3VideoKeyframe::default(); MAX_FL2VA_KEYFRAMES],
            dit_refs: [MinimaxH3VideoRef::default(); MINIMAX_H3_VIDEO_MAX_TOTAL_REFS as usize],
            dit_ref_count: 0,
            reserved_work_bytes: 0,
        }
    }
}

/// Frees and nulls every non-null C-heap pointer in `slots`.
///
/// # Safety
/// Every non-null element in `slots` must be owned and allocated on the C heap.
unsafe fn free_ptr_slice<T>(slots: &mut [*mut T]) {
    for p in slots.iter_mut() {
        if !p.is_null() {
            // SAFETY: Caller guarantees each non-null pointer is a live C-heap allocation.
            unsafe { libc::free((*p).cast::<c_void>()) };
            *p = ptr::null_mut();
        }
    }
}

/// Frees raw decoded RGB and PCM conditioning buffers and releases their reservation in
/// `video_work_slot` while keeping encoded latents intact.
///
/// # Safety
/// `st` must be valid; any non-null media pointers in `st` must be owned C-heap allocations.
unsafe fn video_cond_free_media(st: *mut VideoCondState) {
    let work_slot = work_slot_ptr();
    // SAFETY: Caller grants exclusive access to `st`.
    unsafe {
        free_ptr_slice(&mut (*st).kf_rgb);
        free_ptr_slice(&mut (*st).ref_img_rgb);
        free_ptr_slice(&mut (*st).ref_vid_rgb);
        free_ptr_slice(&mut (*st).ref_vid_qwen_rgb);
        free_ptr_slice(&mut (*st).ref_vid_pcm);
        free_ptr_slice(&mut (*st).ref_aud_pcm);
        if (*st).reserved_work_bytes > 0 && !work_slot.is_null() {
            memory_release(work_slot, (*st).reserved_work_bytes);
            memory_shrink(work_slot);
        }
        (*st).reserved_work_bytes = 0;
    }
}

/// Frees all heap buffers owned by `VideoCondState` and releases reserved bytes.
///
/// # Safety
/// `st` must be valid; all non-null pointers in `st` must be owned C-heap allocations.
unsafe fn video_cond_free(st: *mut VideoCondState) {
    // SAFETY: Caller grants exclusive access to `st`.
    unsafe {
        video_cond_free_media(st);
        free_ptr_slice(&mut (*st).kf_latents);
        free_ptr_slice(&mut (*st).ref_img_lat);
        free_ptr_slice(&mut (*st).ref_vid_lat);
        free_ptr_slice(&mut (*st).ref_vid_aud_lat);
        free_ptr_slice(&mut (*st).ref_aud_lat);
        *st = VideoCondState::default();
    }
}

/// Context passed to `configure_ref_video_decode` during REF2VA reference video decoding.
struct RefVideoDecodeCtx {
    /// Workspace slot against which decode memory is claimed, or null.
    slot: *mut MemorySlot,
    /// Non-zero to reserve room for stereo soundtrack PCM alongside RGB frames.
    include_audio: c_int,
    /// Bytes claimed in `slot` by the pre-decode reservation hook.
    claimed_bytes: u64,
    /// Non-zero when decoding was refused due to memory limits rather than invalid media.
    memory_refused: c_int,
    /// Non-zero when the memory refusal permanently exceeds the model ceiling.
    never_fits: c_int,
}

/// Plans resized target geometry and claims peak decode memory before frame buffers are allocated
/// for a REF2VA reference video.
unsafe extern "C" fn configure_ref_video_decode(
    src_w: c_int,
    src_h: c_int,
    max_frames: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
    context: *mut c_void,
    error: *mut *const c_char,
) -> c_int {
    let ctx = context.cast::<RefVideoDecodeCtx>();
    // SAFETY: Caller guarantees `ctx`, `out_w`, `out_h`, and `error` are valid.
    unsafe {
        if minimax_h3_video_reserve_ref_decode(
            (*ctx).slot,
            src_w,
            src_h,
            max_frames,
            (*ctx).include_audio,
            out_w,
            out_h,
            &raw mut (*ctx).claimed_bytes,
            &raw mut (*ctx).never_fits,
            error,
        ) == 0
        {
            (*ctx).memory_refused = 1;
            return 0;
        }
        1
    }
}

/// Returns `true` when a media decode failed due to cancellation, shutdown, or timeout rather
/// than invalid client input.
///
/// # Safety
/// `cancelled` and `why` must be null or valid pointers.
unsafe fn is_runtime_decode_abort(cancelled: *const AtomicI32, why: *const c_char) -> bool {
    // SAFETY: Both pointers are null-checked before reading.
    unsafe {
        if (!cancelled.is_null() && (*cancelled).load(Ordering::Acquire) != 0)
            || is_shutdown_requested()
        {
            return true;
        }
        !why.is_null() && CStr::from_ptr(why).to_string_lossy().contains("timed out")
    }
}

/// Returns whether a [`VideoMediaInput`] holds a non-empty buffer.
fn has_media(input: VideoMediaInput) -> bool {
    !input.data.is_null() && input.len > 0
}

/// Decodes and prepares all FL2VA or REF2VA conditioning inputs on CPU.
///
/// Returns `true` on success or `false` with `out.invalid_input` and `out.error` populated.
///
/// # Safety
/// `req`, `st`, and `out` must be valid pointers; `cancelled` must be null or valid.
unsafe fn prepare_conditioning(
    req: *const VideoRequest,
    canvas_w: c_int,
    canvas_h: c_int,
    frame_count: c_int,
    cancelled: *const AtomicI32,
    st: *mut VideoCondState,
    out: *mut VideoResult,
) -> bool {
    let model_state = &raw const STATE;
    // SAFETY: Caller supplies valid request, conditioning state, and result pointers.
    unsafe {
        let variant = (*model_state).active_variant;
        let work_slot = (*model_state).video_work_slot;
        let has_first = has_media((*req).first_frame);
        let has_last = has_media((*req).last_frame);
        let has_refs =
            (*req).ref_image_count > 0 || (*req).ref_video_count > 0 || (*req).ref_audio_count > 0;

        if variant == VideoVariant::Fl2va && has_refs {
            (*out).invalid_input = 1;
            write_c_error(
                (*out).error.as_mut_ptr(),
                VIDEO_ERROR_BYTES,
                "reference images, videos and audio require a REF2VA model",
            );
            return false;
        }
        if variant == VideoVariant::Ref2va && (has_first || has_last) {
            (*out).invalid_input = 1;
            write_c_error(
                (*out).error.as_mut_ptr(),
                VIDEO_ERROR_BYTES,
                "first_frame and last_frame require an FL2VA model",
            );
            return false;
        }
        if !(0..=MINIMAX_H3_VIDEO_MAX_REF_IMAGES).contains(&(*req).ref_image_count)
            || !(0..=MINIMAX_H3_VIDEO_MAX_REF_VIDEOS).contains(&(*req).ref_video_count)
            || !(0..=MINIMAX_H3_VIDEO_MAX_REF_AUDIOS).contains(&(*req).ref_audio_count)
            || (*req).ref_image_count + (*req).ref_video_count + (*req).ref_audio_count
                > MINIMAX_H3_VIDEO_MAX_TOTAL_REFS
        {
            (*out).invalid_input = 1;
            write_c_error(
                (*out).error.as_mut_ptr(),
                VIDEO_ERROR_BYTES,
                &format!(
                    "reference counts exceed limits (images <= {MINIMAX_H3_VIDEO_MAX_REF_IMAGES}, \
                     videos <= {MINIMAX_H3_VIDEO_MAX_REF_VIDEOS}, \
                     audios <= {MINIMAX_H3_VIDEO_MAX_REF_AUDIOS}, \
                     total <= {MINIMAX_H3_VIDEO_MAX_TOTAL_REFS})"
                ),
            );
            return false;
        }

        // FL2VA first and last keyframes.
        if has_first {
            let mut iw: c_int = 0;
            let mut ih: c_int = 0;
            let mut why: *const c_char = ptr::null();
            let raw = image_decode_rgb(
                (*req).first_frame.data.cast::<c_void>(),
                (*req).first_frame.len,
                &raw mut iw,
                &raw mut ih,
                &raw mut why,
            );
            if raw.is_null() {
                (*out).invalid_input = 1;
                let reason = c_str_or_fallback(why, "decode failed");
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("first_frame: {reason}"),
                );
                return false;
            }
            let resized = if iw == canvas_w && ih == canvas_h {
                raw
            } else {
                let r = image_resize_rgb_lanczos(raw, iw, ih, canvas_w, canvas_h);
                libc::free(raw.cast::<c_void>());
                r
            };
            let k = (*st).kf_count as usize;
            (*st).kf_count += 1;
            (*st).kf_rgb[k] = resized;
            (*st).dit_kfs[k] = MinimaxH3VideoKeyframe {
                frame_index: 0,
                t_lat: 1,
                ..MinimaxH3VideoKeyframe::default()
            };
            let qi = (*st).qwen_item_count as usize;
            (*st).qwen_item_count += 1;
            (*st).qwen_items[qi] = MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_IMAGE,
                rgb: resized,
                width: canvas_w,
                height: canvas_h,
                frame_count: 1,
                timestamps: ptr::null(),
            };
        }
        if has_last {
            let mut iw: c_int = 0;
            let mut ih: c_int = 0;
            let mut why: *const c_char = ptr::null();
            let raw = image_decode_rgb(
                (*req).last_frame.data.cast::<c_void>(),
                (*req).last_frame.len,
                &raw mut iw,
                &raw mut ih,
                &raw mut why,
            );
            if raw.is_null() {
                (*out).invalid_input = 1;
                let reason = c_str_or_fallback(why, "decode failed");
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("last_frame: {reason}"),
                );
                return false;
            }
            let cropped = resize_cover_crop_rgb(raw, iw, ih, canvas_w, canvas_h);
            libc::free(raw.cast::<c_void>());
            let k = (*st).kf_count as usize;
            (*st).kf_count += 1;
            (*st).kf_rgb[k] = cropped;
            (*st).dit_kfs[k] = MinimaxH3VideoKeyframe {
                frame_index: frame_count - 1,
                t_lat: 1,
                ..MinimaxH3VideoKeyframe::default()
            };
            let qi = (*st).qwen_item_count as usize;
            (*st).qwen_item_count += 1;
            (*st).qwen_items[qi] = MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_IMAGE,
                rgb: cropped,
                width: canvas_w,
                height: canvas_h,
                frame_count: 1,
                timestamps: ptr::null(),
            };
        }

        // REF2VA reference images.
        for i in 0..((*req).ref_image_count as usize) {
            if (*req).ref_images.is_null() || !has_media(*(*req).ref_images.add(i)) {
                (*out).invalid_input = 1;
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("ref_image {} is empty", i + 1),
                );
                return false;
            }
            let item = *(*req).ref_images.add(i);
            let mut iw: c_int = 0;
            let mut ih: c_int = 0;
            let mut why: *const c_char = ptr::null();
            let raw = image_decode_rgb(
                item.data.cast::<c_void>(),
                item.len,
                &raw mut iw,
                &raw mut ih,
                &raw mut why,
            );
            if raw.is_null() {
                (*out).invalid_input = 1;
                let reason = c_str_or_fallback(why, "decode failed");
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("ref_image {}: {reason}", i + 1),
                );
                return false;
            }
            let scale = if (*req).ref_image_max != 0 {
                let short_edge = iw.min(ih);
                1.0_f64.min(
                    f64::from(MINIMAX_H3_VIDEO_REF_IMAGE_MAX_SHORT_EDGE) / f64::from(short_edge),
                )
            } else {
                1.0_f64.min(
                    ((f64::from(canvas_w) * f64::from(canvas_h)) / (f64::from(iw) * f64::from(ih)))
                        .sqrt(),
                )
            };
            let tw = round_patch_px(f64::from(iw) * scale);
            let th = round_patch_px(f64::from(ih) * scale);
            let resized = if iw == tw && ih == th {
                raw
            } else {
                let r = image_resize_rgb_lanczos(raw, iw, ih, tw, th);
                libc::free(raw.cast::<c_void>());
                r
            };
            let idx = (*st).ref_img_count as usize;
            (*st).ref_img_count += 1;
            (*st).ref_img_rgb[idx] = resized;
            (*st).ref_img_w[idx] = tw;
            (*st).ref_img_h[idx] = th;
            let qi = (*st).qwen_item_count as usize;
            (*st).qwen_item_count += 1;
            (*st).qwen_items[qi] = MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_IMAGE,
                rgb: resized,
                width: tw,
                height: th,
                frame_count: 1,
                timestamps: ptr::null(),
            };
            let ri = (*st).dit_ref_count as usize;
            (*st).dit_ref_count += 1;
            (*st).dit_refs[ri] = MinimaxH3VideoRef {
                kind: MINIMAX_H3_VIDEO_REF_IMAGE,
                t_lat: 1,
                h_lat: th / MINIMAX_H3_VAE_SPATIAL_RATIO,
                w_lat: tw / MINIMAX_H3_VAE_SPATIAL_RATIO,
                ..MinimaxH3VideoRef::default()
            };
        }

        // REF2VA reference videos and paired soundtracks.
        for i in 0..((*req).ref_video_count as usize) {
            if (*req).ref_videos.is_null() || !has_media(*(*req).ref_videos.add(i)) {
                (*out).invalid_input = 1;
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("ref_video {} is empty", i + 1),
                );
                return false;
            }
            let vid_in = *(*req).ref_videos.add(i);
            let has_override_audio =
                !(*req).ref_video_audios.is_null() && has_media(*(*req).ref_video_audios.add(i));
            let mut dctx = RefVideoDecodeCtx {
                slot: work_slot,
                include_audio: 1,
                claimed_bytes: 0,
                memory_refused: 0,
                never_fits: 0,
            };
            let dopts = VideoDecodeOptions {
                max_frames: frame_count,
                configure: Some(configure_ref_video_decode),
                configure_ctx: (&raw mut dctx).cast::<c_void>(),
                resize_rgb: Some(image_resize_rgb_lanczos),
                track_timeout_seconds: 0.0,
                cancelled,
            };
            let mut dec = VideoDecoded::default();
            let mut why: *const c_char = ptr::null();
            let dec_sr = if has_override_audio {
                0
            } else {
                MINIMAX_H3_AUDIO_SAMPLE_RATE
            };
            if video_decode_mp4_bounded(
                vid_in.data.cast::<c_void>(),
                vid_in.len,
                MINIMAX_H3_VIDEO_FPS,
                dec_sr,
                &raw const dopts,
                &raw mut dec,
                &raw mut why,
            ) == 0
            {
                if dctx.claimed_bytes > 0 && !work_slot.is_null() {
                    memory_release(work_slot, dctx.claimed_bytes);
                    memory_shrink(work_slot);
                }
                (*out).invalid_input = if is_runtime_decode_abort(cancelled, why) {
                    0
                } else if dctx.memory_refused != 0 {
                    dctx.never_fits
                } else {
                    1
                };
                let reason = c_str_or_fallback(why, "decode failed");
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("ref_video {}: {reason}", i + 1),
                );
                return false;
            }
            (*st).reserved_work_bytes += dctx.claimed_bytes;

            let mut n = dec.frame_count.min(frame_count);
            if n < REF_VIDEO_CLIP_MIN {
                video_decoded_free(&raw mut dec);
                (*out).invalid_input = 1;
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!(
                        "ref_video {} needs at least {REF_VIDEO_CLIP_MIN} frames at \
                         {MINIMAX_H3_VIDEO_FPS} fps",
                        i + 1
                    ),
                );
                return false;
            }
            while n % REF_VIDEO_CLIP_STEP != REF_VIDEO_CLIP_MIN {
                n -= 1;
            }

            let cw = dec.width;
            let ch = dec.height;
            let mut retained_cap = dec.frame_cap.max(dec.frame_count);
            let dst_frame_bytes =
                (cw as usize) * (ch as usize) * (MINIMAX_H3_RGB_CHANNELS as usize);
            let mut resized = dec.rgb;
            dec.rgb = ptr::null_mut();
            if n < retained_cap {
                let shrunk =
                    libc::realloc(resized.cast::<c_void>(), (n as usize) * dst_frame_bytes)
                        .cast::<u8>();
                if !shrunk.is_null() {
                    resized = shrunk;
                    retained_cap = n;
                }
            }

            let mut pcm: *mut f32 = ptr::null_mut();
            let mut pcm_samples: c_int = 0;
            if has_override_audio {
                let ov = *(*req).ref_video_audios.add(i);
                pcm = audio_decode_pcm_with_timeout(
                    ov.data.cast::<c_void>(),
                    ov.len,
                    MINIMAX_H3_AUDIO_SAMPLE_RATE,
                    0.0,
                    cancelled,
                    &raw mut pcm_samples,
                    &raw mut why,
                );
                if pcm.is_null() {
                    libc::free(resized.cast::<c_void>());
                    video_decoded_free(&raw mut dec);
                    (*out).invalid_input = c_int::from(!is_runtime_decode_abort(cancelled, why));
                    let reason = c_str_or_fallback(why, "decode failed");
                    write_c_error(
                        (*out).error.as_mut_ptr(),
                        VIDEO_ERROR_BYTES,
                        &format!("ref_video_audio {}: {reason}", i + 1),
                    );
                    return false;
                }
            } else if !dec.audio_pcm.is_null() && dec.audio_samples > 0 {
                pcm = dec.audio_pcm;
                pcm_samples = dec.audio_samples;
                dec.audio_pcm = ptr::null_mut();
                dec.audio_samples = 0;
            }
            video_decoded_free(&raw mut dec);

            let qwen_n = (n as usize).div_ceil(REF_VIDEO_QWEN_STRIDE as usize) as c_int;
            let qwen_rgb = c_alloc_zeroed((qwen_n as usize) * dst_frame_bytes).cast::<u8>();
            for q in 0..(qwen_n as usize) {
                ptr::copy_nonoverlapping(
                    resized.add(q * (REF_VIDEO_QWEN_STRIDE as usize) * dst_frame_bytes),
                    qwen_rgb.add(q * dst_frame_bytes),
                    dst_frame_bytes,
                );
            }

            // Shrink the pre-decode claim down to the retained allocated capacity.
            if !work_slot.is_null() && dctx.claimed_bytes > 0 {
                let retained =
                    minimax_h3_video_retained_ref_bytes(retained_cap, qwen_n, cw, ch, pcm_samples);
                if dctx.claimed_bytes > retained {
                    let excess = dctx.claimed_bytes - retained;
                    memory_release(work_slot, excess);
                    memory_shrink(work_slot);
                    (*st).reserved_work_bytes -= excess;
                }
            }

            let idx = (*st).ref_vid_count as usize;
            (*st).ref_vid_count += 1;
            (*st).ref_vid_rgb[idx] = resized;
            (*st).ref_vid_qwen_rgb[idx] = qwen_rgb;
            (*st).ref_vid_w[idx] = cw;
            (*st).ref_vid_h[idx] = ch;
            (*st).ref_vid_frames[idx] = n;
            (*st).ref_vid_pcm[idx] = pcm;
            (*st).ref_vid_pcm_samples[idx] = pcm_samples;
            (*st).ref_vid_t_lat[idx] = minimax_h3_video_vae_encode_latent_t(n);
            (*st).ref_vid_audio_t[idx] = if !pcm.is_null() {
                minimax_h3_audio_vae_encoded_frames(pcm_samples)
            } else {
                0
            };

            // Paired soundtrack receives `<Audio j>:` immediately before `<Video k>:`.
            if !pcm.is_null() {
                let qi = (*st).qwen_item_count as usize;
                (*st).qwen_item_count += 1;
                (*st).qwen_items[qi] = MinimaxH3VideoCondItem {
                    kind: MINIMAX_H3_VIDEO_COND_AUDIO,
                    ..MinimaxH3VideoCondItem::default()
                };
            }
            let qi = (*st).qwen_item_count as usize;
            (*st).qwen_item_count += 1;
            (*st).qwen_items[qi] = MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_VIDEO,
                rgb: qwen_rgb,
                width: cw,
                height: ch,
                frame_count: qwen_n,
                timestamps: ptr::null(),
            };
            let ri = (*st).dit_ref_count as usize;
            (*st).dit_ref_count += 1;
            (*st).dit_refs[ri] = MinimaxH3VideoRef {
                kind: if (*st).ref_vid_audio_t[idx] > 0 {
                    MINIMAX_H3_VIDEO_REF_VIDEO_AUDIO
                } else {
                    MINIMAX_H3_VIDEO_REF_VIDEO
                },
                t_lat: (*st).ref_vid_t_lat[idx],
                h_lat: ch / MINIMAX_H3_VAE_SPATIAL_RATIO,
                w_lat: cw / MINIMAX_H3_VAE_SPATIAL_RATIO,
                audio_t: (*st).ref_vid_audio_t[idx],
                ..MinimaxH3VideoRef::default()
            };
        }

        // REF2VA standalone reference audio clips.
        for i in 0..((*req).ref_audio_count as usize) {
            if (*req).ref_audios.is_null() || !has_media(*(*req).ref_audios.add(i)) {
                (*out).invalid_input = 1;
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("ref_audio {} is empty", i + 1),
                );
                return false;
            }
            let aud_in = *(*req).ref_audios.add(i);
            let mut samples: c_int = 0;
            let mut why: *const c_char = ptr::null();
            let pcm = audio_decode_pcm_with_timeout(
                aud_in.data.cast::<c_void>(),
                aud_in.len,
                MINIMAX_H3_AUDIO_SAMPLE_RATE,
                0.0,
                cancelled,
                &raw mut samples,
                &raw mut why,
            );
            if pcm.is_null() {
                (*out).invalid_input = c_int::from(!is_runtime_decode_abort(cancelled, why));
                let reason = c_str_or_fallback(why, "decode failed");
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    VIDEO_ERROR_BYTES,
                    &format!("ref_audio {}: {reason}", i + 1),
                );
                return false;
            }
            let idx = (*st).ref_aud_count as usize;
            (*st).ref_aud_count += 1;
            (*st).ref_aud_pcm[idx] = pcm;
            (*st).ref_aud_samples[idx] = samples;
            (*st).ref_aud_t[idx] = minimax_h3_audio_vae_encoded_frames(samples);
            let qi = (*st).qwen_item_count as usize;
            (*st).qwen_item_count += 1;
            (*st).qwen_items[qi] = MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_AUDIO,
                ..MinimaxH3VideoCondItem::default()
            };
            let ri = (*st).dit_ref_count as usize;
            (*st).dit_ref_count += 1;
            (*st).dit_refs[ri] = MinimaxH3VideoRef {
                kind: MINIMAX_H3_VIDEO_REF_AUDIO,
                audio_t: (*st).ref_aud_t[idx],
                ..MinimaxH3VideoRef::default()
            };
        }
        true
    }
}

/// Computes exact stage workspace bytes for a planned video request.
///
/// # Safety
/// `qwen_layout`, `dit_layout`, and `st` must point to valid populated structs.
unsafe fn plan_stage_bytes(
    qwen_layout: *const MinimaxH3VideoPromptLayout,
    dit_layout: *const MinimaxH3PackedLayout,
    st: *const VideoCondState,
    canvas_w: c_int,
    canvas_h: c_int,
    audio_t: c_int,
) -> MinimaxH3VideoStageBytes {
    let lora = unsafe { ptr::read(&raw const STATE.v_lora) };
    // SAFETY: Caller supplies valid layouts and conditioning state.
    unsafe {
        let hidden = ((*qwen_layout).seq_len as u64)
            * (MINIMAX_H3_TEXT_DIM as u64)
            * (size_of::<f32>() as u64);
        let mut encode_ws = (*qwen_layout).peak_bytes;

        for _ in 0..(*st).kf_count {
            encode_ws = encode_ws
                .max(minimax_h3_video_vae_encode_workspace_bytes(1, canvas_w, canvas_h) + hidden);
        }
        let ref_img_n = (*st).ref_img_count as usize;
        let ref_img_w = core::slice::from_raw_parts((*st).ref_img_w.as_ptr(), ref_img_n);
        let ref_img_h = core::slice::from_raw_parts((*st).ref_img_h.as_ptr(), ref_img_n);
        for (&w, &h) in ref_img_w.iter().zip(ref_img_h.iter()) {
            encode_ws =
                encode_ws.max(minimax_h3_video_vae_encode_workspace_bytes(1, w, h) + hidden);
        }
        for i in 0..((*st).ref_vid_count as usize) {
            encode_ws = encode_ws.max(
                minimax_h3_video_vae_encode_workspace_bytes(
                    (*st).ref_vid_frames[i],
                    (*st).ref_vid_w[i],
                    (*st).ref_vid_h[i],
                ) + hidden,
            );
            if !(*st).ref_vid_pcm[i].is_null() {
                encode_ws = encode_ws.max(
                    minimax_h3_audio_vae_encode_workspace_bytes((*st).ref_vid_pcm_samples[i])
                        + hidden,
                );
            }
        }
        let ref_aud_samples = core::slice::from_raw_parts(
            (*st).ref_aud_samples.as_ptr(),
            (*st).ref_aud_count as usize,
        );
        for &samples in ref_aud_samples {
            encode_ws =
                encode_ws.max(minimax_h3_audio_vae_encode_workspace_bytes(samples) + hidden);
        }

        MinimaxH3VideoStageBytes {
            encode: encode_ws + (*st).reserved_work_bytes,
            sample: minimax_h3_dit_video_workspace_bytes(
                (*qwen_layout).seq_len,
                (*dit_layout).total_vis,
                (*dit_layout).target_video_rows,
                (*dit_layout).total_audio,
                (*dit_layout).target_audio_rows,
                lora,
            ) + hidden,
            decode_video: minimax_h3_video_vae_decode_workspace_bytes(),
            decode_audio: minimax_h3_audio_vae_decode_workspace_bytes(audio_t),
        }
    }
}

/// Returns `true` when `st` requires the audio VAE encoder for any reference clip.
///
/// # Safety
/// `st` must point to a valid [`VideoCondState`].
unsafe fn cond_needs_audio_encoder(st: *const VideoCondState) -> bool {
    // SAFETY: Caller supplies a valid conditioning state with bounded `ref_vid_count`.
    unsafe {
        let ref_vid_pcm =
            core::slice::from_raw_parts((*st).ref_vid_pcm.as_ptr(), (*st).ref_vid_count as usize);
        (*st).ref_aud_count > 0 || ref_vid_pcm.iter().any(|p| !p.is_null())
    }
}

/// Encodes all visual and audio condition clips via the Video VAE and Audio VAE encoders and
/// stores the resulting latent pointers into `st.dit_kfs` and `st.dit_refs`.
///
/// # Safety
/// Singleton VAE handles must be opened; `st` and `hooks` must be valid live pointers.
unsafe fn encode_condition_latents(
    st: *mut VideoCondState,
    canvas_w: c_int,
    canvas_h: c_int,
    hooks: *const MinimaxH3RunHooks,
) -> bool {
    let model_state = &raw const STATE;
    // SAFETY: Uses raw pointers across all cooperative GPU VAE calls.
    unsafe {
        let v_video_vae = (*model_state).v_video_vae;
        let v_audio_vae = (*model_state).v_audio_vae;
        let needs_v_enc = (*st).kf_count > 0 || (*st).ref_img_count > 0 || (*st).ref_vid_count > 0;
        let needs_a_enc = cond_needs_audio_encoder(st);

        if needs_v_enc {
            let ve_slot = weight_group_slot(minimax_h3_video_vae_encoder_weights(v_video_vae));
            memory_pin(ve_slot, 1);
            let h_lat = canvas_h / MINIMAX_H3_VAE_SPATIAL_RATIO;
            let w_lat = canvas_w / MINIMAX_H3_VAE_SPATIAL_RATIO;
            for i in 0..((*st).kf_count as usize) {
                let n =
                    (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * (h_lat as usize) * (w_lat as usize);
                let lat = c_alloc_zeroed(n * size_of::<f32>()).cast::<f32>();
                (*st).kf_latents[i] = lat;
                if minimax_h3_video_vae_encode(
                    v_video_vae,
                    (*st).kf_rgb[i],
                    1,
                    canvas_w,
                    canvas_h,
                    lat,
                    hooks,
                ) == 0
                {
                    memory_pin(ve_slot, 0);
                    return false;
                }
                (*st).dit_kfs[i].video_latents = lat;
            }
            let mut ref_idx = 0usize;
            for i in 0..((*st).ref_img_count as usize) {
                let rh = (*st).ref_img_h[i] / MINIMAX_H3_VAE_SPATIAL_RATIO;
                let rw = (*st).ref_img_w[i] / MINIMAX_H3_VAE_SPATIAL_RATIO;
                let n = (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * (rh as usize) * (rw as usize);
                let lat = c_alloc_zeroed(n * size_of::<f32>()).cast::<f32>();
                (*st).ref_img_lat[i] = lat;
                if minimax_h3_video_vae_encode(
                    v_video_vae,
                    (*st).ref_img_rgb[i],
                    1,
                    (*st).ref_img_w[i],
                    (*st).ref_img_h[i],
                    lat,
                    hooks,
                ) == 0
                {
                    memory_pin(ve_slot, 0);
                    return false;
                }
                (*st).dit_refs[ref_idx].video_latents = lat;
                ref_idx += 1;
            }
            for i in 0..((*st).ref_vid_count as usize) {
                let rh = (*st).ref_vid_h[i] / MINIMAX_H3_VAE_SPATIAL_RATIO;
                let rw = (*st).ref_vid_w[i] / MINIMAX_H3_VAE_SPATIAL_RATIO;
                let n = (MINIMAX_H3_VAE_LATENT_CHANNELS as usize)
                    * ((*st).ref_vid_t_lat[i] as usize)
                    * (rh as usize)
                    * (rw as usize);
                let lat = c_alloc_zeroed(n * size_of::<f32>()).cast::<f32>();
                (*st).ref_vid_lat[i] = lat;
                if minimax_h3_video_vae_encode(
                    v_video_vae,
                    (*st).ref_vid_rgb[i],
                    (*st).ref_vid_frames[i],
                    (*st).ref_vid_w[i],
                    (*st).ref_vid_h[i],
                    lat,
                    hooks,
                ) == 0
                {
                    memory_pin(ve_slot, 0);
                    return false;
                }
                (*st).dit_refs[ref_idx].video_latents = lat;
                ref_idx += 1;
            }
            memory_pin(ve_slot, 0);
        }

        if needs_a_enc {
            let ae_slot = weight_group_slot(minimax_h3_audio_vae_encoder_weights(v_audio_vae));
            memory_pin(ae_slot, 1);
            let mut ref_idx = (*st).ref_img_count as usize;
            for i in 0..((*st).ref_vid_count as usize) {
                if !(*st).ref_vid_pcm[i].is_null() {
                    let n = (MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize)
                        * (MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize)
                        * ((*st).ref_vid_audio_t[i] as usize);
                    let lat = c_alloc_zeroed(n * size_of::<f32>()).cast::<f32>();
                    (*st).ref_vid_aud_lat[i] = lat;
                    if minimax_h3_audio_vae_encode(
                        v_audio_vae,
                        (*st).ref_vid_pcm[i],
                        (*st).ref_vid_pcm_samples[i],
                        lat,
                        hooks,
                    ) == 0
                    {
                        memory_pin(ae_slot, 0);
                        return false;
                    }
                    (*st).dit_refs[ref_idx].audio_latents = lat;
                }
                ref_idx += 1;
            }
            for i in 0..((*st).ref_aud_count as usize) {
                let n = (MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize)
                    * (MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize)
                    * ((*st).ref_aud_t[i] as usize);
                let lat = c_alloc_zeroed(n * size_of::<f32>()).cast::<f32>();
                (*st).ref_aud_lat[i] = lat;
                if minimax_h3_audio_vae_encode(
                    v_audio_vae,
                    (*st).ref_aud_pcm[i],
                    (*st).ref_aud_samples[i],
                    lat,
                    hooks,
                ) == 0
                {
                    memory_pin(ae_slot, 0);
                    return false;
                }
                (*st).dit_refs[ref_idx].audio_latents = lat;
                ref_idx += 1;
            }
            memory_pin(ae_slot, 0);
        }
        true
    }
}

/// Runs one MiniMax-H3 audio-video generation call (`T2VA`, `FL2VA`, or `REF2VA`).
unsafe extern "C" fn minimax_h3_video_generate(
    req: *const VideoRequest,
    wait: *const PassWait,
    cancelled: *const AtomicI32,
    out: *mut VideoResult,
) -> c_int {
    let st = &raw mut STATE;
    // SAFETY: Validates input parameters and uses raw pointers across all cooperative hops.
    unsafe {
        ptr::write_bytes(out, 0, 1);
        if req.is_null() || (*req).prompt.is_null() {
            (*out).invalid_input = 1;
            write_c_error(
                (*out).error.as_mut_ptr(),
                VIDEO_ERROR_BYTES,
                "prompt is required",
            );
            return 0;
        }

        let steps = if (*req).steps > 0 {
            (*req).steps
        } else {
            (*st).configured_default_steps
        };
        if !(MINIMAX_H3_VIDEO_MIN_STEPS..=MINIMAX_H3_VIDEO_MAX_STEPS).contains(&steps) {
            (*out).invalid_input = 1;
            write_c_error(
                (*out).error.as_mut_ptr(),
                VIDEO_ERROR_BYTES,
                &format!(
                    "steps must be between {MINIMAX_H3_VIDEO_MIN_STEPS} and {MINIMAX_H3_VIDEO_MAX_STEPS}"
                ),
            );
            return 0;
        }
        let shift_v = if (*req).shift_video > 0.0 {
            (*req).shift_video
        } else {
            (*st).configured_shift_video
        };
        let shift_a = if (*req).shift_audio > 0.0 {
            (*req).shift_audio
        } else {
            (*st).configured_shift_audio
        };

        let mut req_w = (*req).width;
        let mut req_h = (*req).height;
        if req_w == 0 && req_h == 0 {
            let anchor = if has_media((*req).first_frame) {
                Some((*req).first_frame)
            } else if (*req).ref_image_count > 0
                && !(*req).ref_images.is_null()
                && has_media(*(*req).ref_images)
            {
                Some(*(*req).ref_images)
            } else {
                None
            };
            if let Some(a) = anchor {
                let mut iw: c_int = 0;
                let mut ih: c_int = 0;
                let mut why: *const c_char = ptr::null();
                if image_read_size(
                    a.data.cast::<c_void>(),
                    a.len,
                    &raw mut iw,
                    &raw mut ih,
                    &raw mut why,
                ) != 0
                {
                    minimax_h3_video_adapt_canvas(iw, ih, &raw mut req_w, &raw mut req_h);
                }
            }
        }
        let mut canvas_w: c_int = 0;
        let mut canvas_h: c_int = 0;
        if minimax_h3_video_plan_canvas(
            req_w,
            req_h,
            &raw mut canvas_w,
            &raw mut canvas_h,
            (*out).error.as_mut_ptr(),
            VIDEO_ERROR_BYTES,
        ) == 0
        {
            (*out).invalid_input = 1;
            return 0;
        }

        let mut frame_count: c_int = 0;
        let mut t_lat: c_int = 0;
        let mut audio_t: c_int = 0;
        if minimax_h3_video_plan_frames(
            (*req).seconds,
            (*req).frames,
            &raw mut frame_count,
            &raw mut t_lat,
            &raw mut audio_t,
            (*out).error.as_mut_ptr(),
            VIDEO_ERROR_BYTES,
        ) == 0
        {
            (*out).invalid_input = 1;
            return 0;
        }

        let mut cond = VideoCondState::default();
        if !prepare_conditioning(
            req,
            canvas_w,
            canvas_h,
            frame_count,
            cancelled,
            &raw mut cond,
            out,
        ) {
            video_cond_free(&raw mut cond);
            return 0;
        }

        let v_text_enc = (*st).v_text_enc;
        let v_vision_enc = (*st).v_vision_enc;
        let v_dit = (*st).v_dit;
        let v_lora = (*st).v_lora;
        let v_video_vae = (*st).v_video_vae;
        let v_audio_vae = (*st).v_audio_vae;
        if v_text_enc.is_null() || v_dit.is_null() || v_video_vae.is_null() || v_audio_vae.is_null()
        {
            video_cond_free(&raw mut cond);
            write_c_error(
                (*out).error.as_mut_ptr(),
                VIDEO_ERROR_BYTES,
                "video model weights are not loaded",
            );
            return 0;
        }

        // Build exact CPU token and DiT layouts before reserving memory.
        let mut qwen_layout = MinimaxH3VideoPromptLayout::default();
        minimax_h3_video_prompt_build_layout(
            minimax_h3_text_encoder_tokenizer(v_text_enc),
            (*req).prompt,
            cond.qwen_items.as_ptr(),
            cond.qwen_item_count,
            &raw mut qwen_layout,
        );

        let h_lat = canvas_h / MINIMAX_H3_VAE_SPATIAL_RATIO;
        let w_lat = canvas_w / MINIMAX_H3_VAE_SPATIAL_RATIO;
        let mut dit_layout = MinimaxH3PackedLayout::default();
        minimax_h3_packed_layout_build(
            qwen_layout.seq_len,
            qwen_layout.tags,
            t_lat,
            h_lat,
            w_lat,
            audio_t,
            cond.dit_kfs.as_ptr(),
            cond.kf_count,
            cond.dit_refs.as_ptr(),
            cond.dit_ref_count,
            &raw mut dit_layout,
        );

        let needs_vision = qwen_layout.vision_blocks > 0;
        let needs_v_enc = cond.kf_count > 0 || cond.ref_img_count > 0 || cond.ref_vid_count > 0;
        let needs_a_enc = cond_needs_audio_encoder(&raw const cond);

        let stages = plan_stage_bytes(
            &raw const qwen_layout,
            &raw const dit_layout,
            &raw const cond,
            canvas_w,
            canvas_h,
            audio_t,
        );
        let req_mem = minimax_h3_video_plan_request_memory(
            read_weight_bytes(),
            stages,
            c_int::from(needs_vision),
            c_int::from(needs_v_enc),
            c_int::from(needs_a_enc),
        );
        minimax_h3_packed_layout_free(&raw mut dit_layout);
        minimax_h3_video_prompt_layout_free(&raw mut qwen_layout);

        let work_slot = (*st).video_work_slot;
        let account = (*work_slot).account;
        let base_min = (*account).minimum;
        let staged_base = (*st).required_staged_bytes;
        let mut use_full: c_int = 0;
        let adm = minimax_h3_video_admit_request(
            account,
            (*st).full_resident,
            staged_base,
            canvas_w,
            canvas_h,
            frame_count,
            req_mem,
            &raw mut use_full,
            (*out).error.as_mut_ptr(),
            VIDEO_ERROR_BYTES,
        );
        if adm != MinimaxH3Admission::Admitted {
            (*out).invalid_input = c_int::from(adm == MinimaxH3Admission::NeverFits);
            video_cond_free(&raw mut cond);
            return 0;
        }

        if use_full != 0 {
            pin_core_groups(1);
        } else {
            pin_core_groups(0);
            pin_cond_groups(0);
        }

        let hooks = MinimaxH3RunHooks {
            yield_wait: wait,
            other_passes: &raw const (*st).other_passes,
            turn_budget: &raw const (*st).turn_budget,
            cancelled,
            prefill_layer: &raw mut (*st).active_prefill_layer,
            prefill_rows_now: &raw mut (*st).active_prefill_rows,
            prefill_rows_total: &raw mut (*st).total_prefill_rows,
            image_step: &raw mut (*st).active_video_step,
            image_steps_total: &raw mut (*st).active_video_steps_total,
            image_steps_completed: &raw mut (*st).total_video_steps,
            on_estimate: None,
            estimate_context: ptr::null_mut(),
        };

        let text_slot = weight_group_slot(minimax_h3_text_encoder_weights(v_text_enc));
        let vis_slot = weight_group_slot(minimax_h3_vision_encoder_weights(v_vision_enc));
        let dit_slot = weight_group_slot(minimax_h3_dit_weights(v_dit));
        let lora_slot = if !v_lora.is_null() {
            weight_group_slot(minimax_h3_lora_weights(v_lora))
        } else {
            ptr::null_mut()
        };
        let vvae_slot = weight_group_slot(minimax_h3_video_vae_weights(v_video_vae));
        let avae_slot = weight_group_slot(minimax_h3_audio_vae_weights(v_audio_vae));

        // Stage 1: Qwen3-VL text/vision prompt encoding (the only prefill stage).
        clear_active_progress();
        (*st).active_video_stage = VideoStage::Prefill as c_int;
        let t_prefill_start = monotonic_seconds();

        memory_pin(text_slot, 1);
        if needs_vision {
            memory_pin(vis_slot, 1);
        }
        let mut text_hidden: Buf = mem::zeroed();
        let mut seq_len: c_int = 0;
        let mut text_tags: *mut c_int = ptr::null_mut();
        let ok_prompt = minimax_h3_encode_video_prompt(
            v_text_enc,
            v_vision_enc,
            (*req).prompt,
            cond.qwen_items.as_ptr(),
            cond.qwen_item_count,
            work_slot,
            &raw mut text_hidden,
            &raw mut seq_len,
            &raw mut text_tags,
            &raw const hooks,
        ) != 0;
        let prefill_s = monotonic_seconds() - t_prefill_start;
        (*st).active_prefill_layer = 0;
        (*st).active_prefill_rows = 0;

        memory_pin(vis_slot, 0);
        if use_full == 0 {
            memory_pin(text_slot, 0);
        }
        if !ok_prompt {
            clear_active_progress();
            gpu_free(&raw mut text_hidden);
            libc::free(text_tags.cast::<c_void>());
            video_cond_free(&raw mut cond);
            restore_base_minimum(account, base_min, staged_base);
            set_runtime_error(out, &raw const hooks);
            return 0;
        }

        // Stages 2 & 3: conditioning VAE encoding, DiT sampling, VAE decoding, and MP4 muxing.
        (*st).active_video_stage = VideoStage::Generating as c_int;
        let t_gen_start = monotonic_seconds();

        if !encode_condition_latents(&raw mut cond, canvas_w, canvas_h, &raw const hooks) {
            clear_active_progress();
            gpu_free(&raw mut text_hidden);
            libc::free(text_tags.cast::<c_void>());
            video_cond_free(&raw mut cond);
            restore_base_minimum(account, base_min, staged_base);
            set_runtime_error(out, &raw const hooks);
            return 0;
        }
        video_cond_free_media(&raw mut cond);

        let video_lat_floats = (MINIMAX_H3_VAE_LATENT_CHANNELS as usize)
            * (t_lat as usize)
            * (h_lat as usize)
            * (w_lat as usize);
        let audio_lat_floats = (MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize)
            * (MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize)
            * (audio_t as usize);
        let mut video_latents = vec![0.0f32; video_lat_floats];
        let mut audio_latents = vec![0.0f32; audio_lat_floats];

        memory_pin(dit_slot, 1);
        if !lora_slot.is_null() {
            memory_pin(lora_slot, 1);
        }
        let sp = MinimaxH3VideoSampleParams {
            text_hidden: &raw const text_hidden,
            text_len: seq_len,
            text_tags,
            keyframes: cond.dit_kfs.as_ptr(),
            keyframe_count: cond.kf_count,
            refs: cond.dit_refs.as_ptr(),
            ref_count: cond.dit_ref_count,
            t_lat,
            h_lat,
            w_lat,
            audio_t,
            steps,
            shift_video: shift_v,
            shift_audio: shift_a,
            seed: (*req).seed,
            lora: v_lora,
            out_video_latents: video_latents.as_mut_ptr(),
            out_audio_latents: audio_latents.as_mut_ptr(),
            hooks: &raw const hooks,
        };
        let ok_sample = minimax_h3_dit_sample_video(v_dit, &raw const sp) != 0;

        gpu_free(&raw mut text_hidden);
        libc::free(text_tags.cast::<c_void>());
        video_cond_free(&raw mut cond);
        if use_full == 0 {
            memory_pin(dit_slot, 0);
            if !lora_slot.is_null() {
                memory_pin(lora_slot, 0);
            }
        }
        if !ok_sample {
            clear_active_progress();
            restore_base_minimum(account, base_min, staged_base);
            set_runtime_error(out, &raw const hooks);
            return 0;
        }

        // Decode video latents into RGB24 frames.
        let tplan = minimax_h3_video_vae_decode_plan(t_lat);
        let decoded_frames = tplan.out_frames;
        let rgb_bytes = (decoded_frames as usize)
            * (canvas_h as usize)
            * (canvas_w as usize)
            * (MINIMAX_H3_RGB_CHANNELS as usize);
        let mut rgb = vec![0u8; rgb_bytes];
        memory_pin(vvae_slot, 1);
        let ok_vvae = minimax_h3_video_vae_decode(
            v_video_vae,
            video_latents.as_ptr(),
            t_lat,
            h_lat,
            w_lat,
            rgb.as_mut_ptr(),
            &raw const hooks,
        ) != 0;
        drop(video_latents);
        if use_full == 0 {
            memory_pin(vvae_slot, 0);
        }
        if !ok_vvae {
            clear_active_progress();
            restore_base_minimum(account, base_min, staged_base);
            set_runtime_error(out, &raw const hooks);
            return 0;
        }

        // Decode audio latents into 32 kHz planar stereo FP32 PCM.
        let total_pcm_samples = audio_t * MINIMAX_H3_AUDIO_HOP_LENGTH;
        let mut pcm = vec![
            0.0f32;
            (MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize)
                * (total_pcm_samples as usize)
        ];
        memory_pin(avae_slot, 1);
        let ok_avae = minimax_h3_audio_vae_decode(
            v_audio_vae,
            audio_latents.as_ptr(),
            audio_t,
            pcm.as_mut_ptr(),
            &raw const hooks,
        ) != 0;
        drop(audio_latents);
        if use_full == 0 {
            memory_pin(avae_slot, 0);
        }
        if !ok_avae {
            clear_active_progress();
            restore_base_minimum(account, base_min, staged_base);
            set_runtime_error(out, &raw const hooks);
            return 0;
        }

        // Trim planar stereo PCM to match the exact decoded video duration.
        let target_samples = ((f64::from(decoded_frames) / f64::from(MINIMAX_H3_VIDEO_FPS))
            * f64::from(MINIMAX_H3_AUDIO_SAMPLE_RATE))
        .round() as i64 as c_int;
        let keep_samples = target_samples.min(total_pcm_samples);
        if keep_samples < total_pcm_samples {
            ptr::copy(
                pcm.as_ptr().add(total_pcm_samples as usize),
                pcm.as_mut_ptr().add(keep_samples as usize),
                keep_samples as usize,
            );
        }

        // Mux H.264 video and 32 kHz stereo AAC into MP4 on a background worker thread.
        let mut enc_job = Mp4EncodeJob {
            rgb: rgb.as_ptr(),
            pcm: pcm.as_ptr(),
            frames: decoded_frames,
            width: canvas_w,
            height: canvas_h,
            fps: MINIMAX_H3_VIDEO_FPS,
            samples: keep_samples,
            sample_rate: MINIMAX_H3_AUDIO_SAMPLE_RATE,
            timeout_seconds: (*req).encode_timeout_s,
            cancelled,
            mp4: ptr::null_mut(),
            mp4_len: 0,
            err: ptr::null(),
        };
        run_background_job((&raw mut enc_job).cast::<c_void>(), run_mp4_encode_job);
        let mp4 = enc_job.mp4;
        let mp4_len = enc_job.mp4_len;
        let enc_err = enc_job.err;
        drop(pcm);
        drop(rgb);

        let video_s = monotonic_seconds() - t_gen_start;
        clear_active_progress();
        restore_base_minimum(account, base_min, staged_base);

        if mp4.is_null() {
            let reason = c_str_or_fallback(enc_err, "unknown error");
            write_c_error(
                (*out).error.as_mut_ptr(),
                VIDEO_ERROR_BYTES,
                &format!("MP4 encoding failed: {reason}"),
            );
            return 0;
        }

        (*st).generated_videos += 1;
        (*st).total_video_seconds += video_s;
        (*out).data = mp4;
        (*out).len = mp4_len;
        (*out).width = canvas_w;
        (*out).height = canvas_h;
        (*out).frames = decoded_frames;
        (*out).fps = MINIMAX_H3_VIDEO_FPS;
        (*out).prompt_tokens = seq_len;
        (*out).prefill_seconds = prefill_s;
        (*out).video_seconds = video_s;
        1
    }
}

/// Allocates a cooperative pass running `body(argument)` on a 1 MiB stack.
unsafe extern "C" fn minimax_h3_video_pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    // SAFETY: Forwarded directly to `pass_new`.
    unsafe { pass_new(body, argument, PASS_STACK_BYTES) }
}

/// No-op per-pass begin hook: video passes manage GPU buffers explicitly.
unsafe extern "C" fn minimax_h3_video_pass_begin() {}

/// No-op per-pass end hook: video passes manage GPU buffers explicitly.
unsafe extern "C" fn minimax_h3_video_pass_end() {}

/// Records how many other active GPU passes contend with the video pass.
unsafe extern "C" fn minimax_h3_video_set_other_passes(passes: c_int) {
    // SAFETY: Updated by the single-threaded cooperative pass scheduler.
    unsafe { ptr::write(&raw mut STATE.other_passes, passes) };
}

/// Records the remaining measured turn budget in seconds while contending.
unsafe extern "C" fn minimax_h3_video_set_turn_budget(seconds: c_double) {
    // SAFETY: Updated by the single-threaded cooperative pass scheduler.
    unsafe { ptr::write(&raw mut STATE.turn_budget, seconds) };
}

/// Checkpoint pipeline class names handled by MiniMax-H3 Video.
static MINIMAX_H3_VIDEO_TYPES: ModelTypeList = ModelTypeList([
    c"MiniMaxH3ModularPipeline".as_ptr(),
    c"MiniMaxH3Pipeline".as_ptr(),
    ptr::null(),
]);

/// `ModelOps` table registering MiniMax-H3 Video with the engine.
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static minimax_h3_video_ops: ModelOps = ModelOps {
    family: c"MiniMax-H3-Video".as_ptr(),
    model_types: (&raw const MINIMAX_H3_VIDEO_TYPES).cast::<*const c_char>(),
    media_token: ptr::null(),
    max_drafts: 0,
    load: Some(minimax_h3_video_load),
    dense_weight_slot: Some(minimax_h3_video_weight_slot),
    is_loaded: Some(minimax_h3_video_is_loaded),
    set_request_running: Some(minimax_h3_video_set_request_running),
    read_counters: Some(minimax_h3_video_read_counters),
    expert_store_bytes: None,
    read_last_plan: None,
    vocab_size: Some(minimax_h3_video_vocab_size),
    max_rows: None,
    max_verify: None,
    drafts_per_pass: None,
    rewind_margin: None,
    is_stop_token: None,
    state_new: None,
    state_free: None,
    state_bytes: None,
    state_copy_bytes: None,
    state_copy: None,
    snapshot_take: None,
    snapshot_restore: None,
    snapshot_free: None,
    snapshot_bytes: None,
    snapshot_logits: None,
    state_version: 0,
    write_state_regions: None,
    write_snapshot_parts: None,
    snapshot_new_empty: None,
    prefill: None,
    replay_rows: None,
    replay_start: None,
    decode_rows: None,
    decide: None,
    generate_image: None,
    read_image_limits: None,
    fit_image_size: None,
    generate_video: Some(minimax_h3_video_generate),
    read_video_limits: Some(minimax_h3_video_read_limits),
    propose_drafts: None,
    verify: None,
    accept: None,
    set_history: None,
    run_idle_work: Some(minimax_h3_video_run_idle_work),
    print_report: None,
    prepare_media: None,
    encode_media: None,
    set_prefill_media: None,
    can_align_audio: None,
    align_audio: None,
    read_routes: None,
    render_chat_turn: None,
    run_bench: None,
    pass_new: Some(minimax_h3_video_pass_new),
    pass_begin: Some(minimax_h3_video_pass_begin),
    pass_end: Some(minimax_h3_video_pass_end),
    set_other_passes: Some(minimax_h3_video_set_other_passes),
    set_turn_budget: Some(minimax_h3_video_set_turn_budget),
    pass_release: None,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use crate::memory::{
        MemoryKind, memory_account_init, memory_free, memory_new, memory_set_limit,
        memory_slot_init,
    };
    use crate::model::minimax_h3::image_model::{
        MINIMAX_H3_ADMITTED, MINIMAX_H3_NEVER_FITS, MINIMAX_H3_NOT_NOW,
    };

    /// Serializes tests that exercise the singleton `minimax_h3_video_ops` callbacks.
    static VIDEO_STATE_LOCK: Mutex<()> = Mutex::new(());

    /// Extracts a UTF-8 view from a NUL-terminated error buffer.
    fn err_text(buf: &[c_char]) -> String {
        // SAFETY: Production code and zero-initialization always keep `buf` NUL-terminated.
        unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
    }

    /// Returns a zeroed [`VideoRequest`] with `prompt` set.
    fn empty_request(prompt: *const c_char) -> VideoRequest {
        VideoRequest {
            prompt,
            width: 0,
            height: 0,
            seconds: 0,
            frames: 0,
            steps: 0,
            shift_video: 0.0,
            shift_audio: 0.0,
            seed: 0,
            first_frame: VideoMediaInput {
                data: ptr::null(),
                len: 0,
            },
            last_frame: VideoMediaInput {
                data: ptr::null(),
                len: 0,
            },
            ref_images: ptr::null(),
            ref_image_count: 0,
            ref_videos: ptr::null(),
            ref_video_audios: ptr::null(),
            ref_video_count: 0,
            ref_audios: ptr::null(),
            ref_audio_count: 0,
            ref_image_max: 0,
            encode_timeout_s: 0.0,
        }
    }

    /// Verifies canvas adaptation, canvas validation, and frame/duration alignment.
    #[test]
    fn canvas_and_frame_planning() {
        let mut err = [0 as c_char; VIDEO_ERROR_BYTES];
        let mut w: c_int = 0;
        let mut h: c_int = 0;

        // SAFETY: Stack output pointers and `err` buffer are valid and writable.
        unsafe {
            minimax_h3_video_adapt_canvas(1920, 1080, &raw mut w, &raw mut h);
            assert_eq!((w, h), (1344, 768));
            minimax_h3_video_adapt_canvas(1080, 1920, &raw mut w, &raw mut h);
            assert_eq!((w, h), (768, 1344));
            minimax_h3_video_adapt_canvas(1024, 1024, &raw mut w, &raw mut h);
            assert_eq!((w, h), (768, 768));
            minimax_h3_video_adapt_canvas(2560, 1080, &raw mut w, &raw mut h);
            assert_eq!(w % 32, 0);
            assert_eq!(h % 32, 0);
            assert!(
                i64::from(w) * i64::from(h)
                    <= MINIMAX_H3_VIDEO_ADAPT_MAX_PIXELS + i64::from(w) * 32
            );

            for &(rw, rh, ew, eh) in &[
                (0, 0, 1344, 768),
                (832, 480, 832, 480),
                (500, 300, 512, 288),
            ] {
                assert_eq!(
                    minimax_h3_video_plan_canvas(
                        rw,
                        rh,
                        &raw mut w,
                        &raw mut h,
                        err.as_mut_ptr(),
                        err.len()
                    ),
                    1
                );
                assert_eq!((w, h), (ew, eh));
            }
            for &(rw, rh) in &[(4096, 4096), (2048, 2048), (-1, 768)] {
                err[0] = 0;
                assert_eq!(
                    minimax_h3_video_plan_canvas(
                        rw,
                        rh,
                        &raw mut w,
                        &raw mut h,
                        err.as_mut_ptr(),
                        err.len()
                    ),
                    0
                );
                assert_ne!(err[0], 0);
            }

            let mut frames: c_int = 0;
            let mut t_lat: c_int = 0;
            let mut audio_t: c_int = 0;
            for &(sec, fr, ef, et, ea) in &[
                (0, 0, 124, 37, 207),
                (1, 0, 39, 12, 65),
                (0, 22, 22, 7, 37),
                (15, 0, 362, 107, 603),
            ] {
                assert_eq!(
                    minimax_h3_video_plan_frames(
                        sec,
                        fr,
                        &raw mut frames,
                        &raw mut t_lat,
                        &raw mut audio_t,
                        err.as_mut_ptr(),
                        err.len(),
                    ),
                    1
                );
                assert_eq!((frames, t_lat, audio_t), (ef, et, ea));
            }
            for &(sec, fr) in &[(20, 0), (0, 500)] {
                err[0] = 0;
                assert_eq!(
                    minimax_h3_video_plan_frames(
                        sec,
                        fr,
                        &raw mut frames,
                        &raw mut t_lat,
                        &raw mut audio_t,
                        err.as_mut_ptr(),
                        err.len(),
                    ),
                    0
                );
                assert_ne!(err[0], 0);
            }
        }
    }

    /// Verifies video memory planning, admission control, and reference video decode reservation.
    #[test]
    fn memory_admission_and_ref_decode_reservation() {
        let wb = MinimaxH3VideoWeightBytes {
            text: 16u64 << 30,
            vision: 1u64 << 30,
            dit: 21u64 << 30,
            lora: 2u64 << 30,
            video_vae: 2u64 << 30,
            video_vae_enc: 1u64 << 30,
            audio_vae: 1u64 << 30,
            audio_vae_enc: 1u64 << 30,
        };
        let sb = MinimaxH3VideoStageBytes {
            encode: 2u64 << 30,
            sample: 10u64 << 30,
            decode_video: 1u64 << 30,
            decode_audio: 1u64 << 30,
        };
        let rm = minimax_h3_video_plan_request_memory(wb, sb, 1, 1, 1);
        assert_eq!(rm.full_bytes, 52u64 << 30);
        assert_eq!(rm.staged_bytes, 33u64 << 30);

        let mut err = [0 as c_char; VIDEO_ERROR_BYTES];
        // SAFETY: Stack accounts and slots outlive every call before `memory_free`.
        unsafe {
            let mem = memory_new();
            let mut acct: MemoryAccount = mem::zeroed();
            memory_account_init(mem, &raw mut acct, c"video-test".as_ptr(), 0);
            let mut use_full: c_int = -1;

            memory_set_limit(mem, 64u64 << 30);
            assert_eq!(
                minimax_h3_video_admit_request(
                    &raw mut acct,
                    1,
                    30u64 << 30,
                    1344,
                    768,
                    124,
                    rm,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_ADMITTED
            );
            assert_eq!(use_full, 1);

            let _ = memory_set_minimum(&raw mut acct, 30u64 << 30, MemoryAdmission::Required);
            memory_set_limit(mem, 40u64 << 30);
            assert_eq!(
                minimax_h3_video_admit_request(
                    &raw mut acct,
                    1,
                    30u64 << 30,
                    1344,
                    768,
                    124,
                    rm,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_ADMITTED
            );
            assert_eq!(use_full, 0);

            let _ = memory_set_minimum(&raw mut acct, 20u64 << 30, MemoryAdmission::Required);
            memory_set_limit(mem, 25u64 << 30);
            err[0] = 0;
            assert_eq!(
                minimax_h3_video_admit_request(
                    &raw mut acct,
                    0,
                    20u64 << 30,
                    1344,
                    768,
                    124,
                    rm,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_NEVER_FITS
            );
            assert_eq!(acct.minimum, 20u64 << 30);
            assert!(err_text(&err).contains("1344x768"));

            let mut other: MemoryAccount = mem::zeroed();
            memory_account_init(mem, &raw mut other, c"other-model".as_ptr(), 0);
            memory_set_limit(mem, 40u64 << 30);
            assert_ne!(
                memory_set_minimum(&raw mut other, 15u64 << 30, MemoryAdmission::Required),
                0
            );
            assert_eq!(
                minimax_h3_video_admit_request(
                    &raw mut acct,
                    0,
                    20u64 << 30,
                    1344,
                    768,
                    124,
                    rm,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_NOT_NOW
            );
            memory_free(mem);

            let mut ref_w: c_int = 0;
            let mut ref_h: c_int = 0;
            minimax_h3_video_plan_ref_size(1920, 1080, &raw mut ref_w, &raw mut ref_h);
            assert_eq!((ref_w, ref_h), (1344, 768));
            minimax_h3_video_plan_ref_size(320, 240, &raw mut ref_w, &raw mut ref_h);
            assert_eq!((ref_w, ref_h), (320, 256));

            let ref_mem = memory_new();
            let mut ref_acct: MemoryAccount = mem::zeroed();
            let mut ref_slot: MemorySlot = mem::zeroed();
            memory_account_init(ref_mem, &raw mut ref_acct, c"ref-video-test".as_ptr(), 0);
            memory_slot_init(
                &raw mut ref_slot,
                &raw mut ref_acct,
                MemoryKind::Model,
                ptr::null_mut(),
                c"video-work".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let mut ref_err: *const c_char = ptr::null();
            let mut claimed: u64 = 0;
            let mut never_fits: c_int = 0;

            memory_set_limit(ref_mem, 128u64 << 20);
            assert_eq!(
                minimax_h3_video_reserve_ref_decode(
                    &raw mut ref_slot,
                    1920,
                    1080,
                    124,
                    1,
                    &raw mut ref_w,
                    &raw mut ref_h,
                    &raw mut claimed,
                    &raw mut never_fits,
                    &raw mut ref_err,
                ),
                0
            );
            assert_eq!(never_fits, 1);
            assert_eq!(claimed, 0);
            assert_eq!(ref_slot.payload, 0);
            assert!(!ref_err.is_null());

            memory_set_limit(ref_mem, 1u64 << 30);
            ref_err = ptr::null();
            assert_eq!(
                minimax_h3_video_reserve_ref_decode(
                    &raw mut ref_slot,
                    1920,
                    1080,
                    124,
                    1,
                    &raw mut ref_w,
                    &raw mut ref_h,
                    &raw mut claimed,
                    &raw mut never_fits,
                    &raw mut ref_err,
                ),
                1
            );
            assert_eq!((ref_w, ref_h), (1344, 768));
            assert!(claimed > 0 && claimed < (600u64 << 20));
            assert_eq!(ref_slot.payload, claimed);
            memory_release(&raw mut ref_slot, claimed);
            memory_shrink(&raw mut ref_slot);

            let mut busy_acct: MemoryAccount = mem::zeroed();
            memory_account_init(ref_mem, &raw mut busy_acct, c"busy".as_ptr(), 0);
            assert_eq!(
                memory_set_minimum(&raw mut busy_acct, 700u64 << 20, MemoryAdmission::Required),
                1
            );
            ref_err = ptr::null();
            claimed = 0;
            never_fits = -1;
            assert_eq!(
                minimax_h3_video_reserve_ref_decode(
                    &raw mut ref_slot,
                    1920,
                    1080,
                    124,
                    1,
                    &raw mut ref_w,
                    &raw mut ref_h,
                    &raw mut claimed,
                    &raw mut never_fits,
                    &raw mut ref_err,
                ),
                0
            );
            assert_eq!(never_fits, 0);
            assert_eq!(claimed, 0);
            assert_eq!(ref_slot.payload, 0);
            assert!(!ref_err.is_null());
            memory_free(ref_mem);
        }

        let fbytes_768p = 1344u64 * 768 * 3;
        let exact_retained = minimax_h3_video_retained_ref_bytes(56, 5, 1344, 768, 32_000);
        let cap_retained = minimax_h3_video_retained_ref_bytes(96, 5, 1344, 768, 32_000);
        assert_eq!(
            exact_retained,
            61 * fbytes_768p + 32_000 * 2 * (size_of::<f32>() as u64)
        );
        assert_eq!(cap_retained - exact_retained, 40 * fbytes_768p);
    }

    /// Verifies exported video limits and client request checks without loaded weights.
    #[test]
    fn limits_and_request_validation_without_weights() {
        let _guard = VIDEO_STATE_LOCK.lock().unwrap();
        let gen_fn = minimax_h3_video_ops.generate_video.unwrap();

        // SAFETY: Output structs are valid stack allocations; tests run under `VIDEO_STATE_LOCK`.
        unsafe {
            let mut lim = VideoLimits::default();
            minimax_h3_video_ops.read_video_limits.unwrap()(&raw mut lim);
            assert_eq!(lim.fps, 24);
            assert_eq!(lim.default_width, 1344);
            assert_eq!(lim.default_height, 768);
            assert_eq!(lim.max_frames, 362);
            assert_eq!(lim.max_total_refs, 12);
            assert_eq!(
                lim.guidance_scale.to_bits(),
                MINIMAX_H3_VIDEO_GUIDANCE_SCALE.to_bits()
            );

            let mut bad_steps = empty_request(c"test".as_ptr());
            bad_steps.steps = 500;
            let mut res: VideoResult = mem::zeroed();
            assert_eq!(
                gen_fn(&raw const bad_steps, ptr::null(), ptr::null(), &raw mut res),
                0
            );
            assert_ne!(res.invalid_input, 0);

            let mut fl_with_refs = empty_request(c"test".as_ptr());
            fl_with_refs.ref_image_count = 1;
            res = mem::zeroed();
            assert_eq!(
                gen_fn(
                    &raw const fl_with_refs,
                    ptr::null(),
                    ptr::null(),
                    &raw mut res
                ),
                0
            );
            assert_ne!(res.invalid_input, 0);
            assert!(err_text(&res.error).contains("REF2VA"));

            let mut unloaded = empty_request(c"test".as_ptr());
            unloaded.width = 512;
            unloaded.height = 288;
            res = mem::zeroed();
            assert_eq!(
                gen_fn(&raw const unloaded, ptr::null(), ptr::null(), &raw mut res),
                0
            );
            assert_eq!(res.invalid_input, 0);
        }
    }
}
