//! MiniMax-H3-Image model integration behind [`ModelOps`].
//!
//! Wraps the Qwen3-VL-32B NVFP4 text and vision encoders, pruned INT8-ConvRot
//! 50-layer DiT, and FP16 24-channel VAE for text-to-image generation and
//! multi-reference editing. Core text-to-image weight groups (text encoder,
//! DiT, and VAE decoder) stay resident together when memory allows, or swap
//! between stages when memory is short. The vision tower and VAE encoder load
//! on demand for editing requests.

use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::mem::{self, offset_of, size_of};
use core::ptr;
use core::sync::atomic::{AtomicI32, Ordering};
use std::borrow::Cow;
use std::ffi::CString;

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds, say_msg};
use crate::engine::matte::{matte_keep_masked, matte_keep_masked_rgba, matte_remove_key};
use crate::engine::pass::{
    Pass, PassWait, ThreadsGroup, pass_current, pass_new, pass_wait_background,
};
use crate::engine::resample::image_resize_rgb_lanczos;
use crate::engine::weights::{WeightGroup, weight_group_slot};
use crate::gpu::{Buf, Gpu, gpu_free};
use crate::memory::{
    MemoryAccount, MemoryAdmission, MemorySlot, memory_ceiling, memory_counted,
    memory_current_limit, memory_pin, memory_ready, memory_set_minimum, memory_wait_for_minimum,
};
use crate::platform::image::{
    IMAGE_QUALITY_MAX, IMAGE_QUALITY_MIN, image_decode_alpha, image_decode_rgb, image_encode_jpeg,
    image_encode_png, image_encode_png_rgba, image_encode_webp, image_encode_webp_rgba,
};
#[cfg(threads_pthread)]
use crate::platform::threads::ThreadsPriority;

use super::super::abi::{
    IMAGE_ERROR_BYTES, ImageBackground, ImageFormat, ImageLimits, ImageRequest, ImageResult,
    ImageStage, ModelCounters, ModelOps, Options,
};
use super::dit::{
    MinimaxH3Dit, MinimaxH3RefLatent, minimax_h3_dit_load, minimax_h3_dit_open,
    minimax_h3_dit_pdd_steps, minimax_h3_dit_required_bytes, minimax_h3_dit_resident_bytes,
    minimax_h3_dit_sample, minimax_h3_dit_weights, minimax_h3_dit_workspace_bytes,
};
use super::image_vae::{
    MINIMAX_H3_VAE_LATENT_CHANNELS, MINIMAX_H3_VAE_SPATIAL_RATIO, MinimaxH3ImageVae,
    minimax_h3_image_vae_decode, minimax_h3_image_vae_encode,
    minimax_h3_image_vae_encoder_required_bytes, minimax_h3_image_vae_encoder_resident_bytes,
    minimax_h3_image_vae_encoder_weights, minimax_h3_image_vae_encoder_workspace_bytes,
    minimax_h3_image_vae_load, minimax_h3_image_vae_load_encoder, minimax_h3_image_vae_open,
    minimax_h3_image_vae_required_bytes, minimax_h3_image_vae_resident_bytes,
    minimax_h3_image_vae_weights, minimax_h3_image_vae_workspace_bytes,
};
use super::quant::{
    MINIMAX_H3_RGB_CHANNELS, MinimaxH3RunHooks, c_alloc_zeroed, minimax_h3_should_stop,
};
use super::text_encoder::{
    MINIMAX_H3_TEXT_DIM, MINIMAX_H3_TEXT_LAYERS, MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
    MinimaxH3TextEncoder, minimax_h3_text_encoder_load, minimax_h3_text_encoder_open,
    minimax_h3_text_encoder_required_bytes, minimax_h3_text_encoder_resident_bytes,
    minimax_h3_text_encoder_weights, minimax_h3_text_encoder_workspace_bytes,
};
use super::vision_encoder::{
    MinimaxH3RefImage, MinimaxH3RefTokens, MinimaxH3VisionEncoder,
    minimax_h3_encode_multimodal_prompt, minimax_h3_multimodal_prompt_peak_bytes,
    minimax_h3_multimodal_prompt_tokens, minimax_h3_vae_ref_size, minimax_h3_vision_encoder_load,
    minimax_h3_vision_encoder_open, minimax_h3_vision_encoder_required_bytes,
    minimax_h3_vision_encoder_resident_bytes, minimax_h3_vision_encoder_weights,
    minimax_h3_vision_ref_tokens,
};

/// Spatial multiple in pixels required by the VAE (16x) and DiT (2x2 patch).
pub const MINIMAX_H3_IMAGE_PATCH_PX: c_int = 32;

/// Minimum value accepted for `min_generation_area` in pixels (one 32x32 patch).
pub const MINIMAX_H3_IMAGE_MIN_AREA: c_int = 1024;

/// Maximum value accepted for `min_generation_area` in pixels (4096x4096).
pub const MINIMAX_H3_IMAGE_MAX_AREA: c_int = 16_777_216;

/// Default minimum generation canvas area in pixels (2048 by 2048).
pub const MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA: c_int = 4_194_304;

/// Side in pixels of a text-to-image output whose size is automatic.
pub const MINIMAX_H3_IMAGE_DEFAULT_SIDE: c_int = 2048;

const _: () = assert!(
    MINIMAX_H3_IMAGE_DEFAULT_SIDE * MINIMAX_H3_IMAGE_DEFAULT_SIDE
        == MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA,
    "the default side spans the default generation area"
);

/// Maximum single-axis output or canvas dimension in pixels.
pub const MINIMAX_H3_IMAGE_MAX_DIM: c_int = 8192;

/// Maximum generation canvas area in pixels (24 megapixels).
pub const MINIMAX_H3_IMAGE_MAX_CANVAS_AREA: i64 = 24 * 1024 * 1024;

/// Maximum total output pixels across all images of one request (32 Mi pixels).
pub const MINIMAX_H3_IMAGE_MAX_REQUEST_PIXELS: i64 = 32 * 1024 * 1024;

/// Maximum number of images returned by one request.
pub const MINIMAX_H3_IMAGE_MAX_IMAGES: c_int = 16;

/// Maximum number of reference images accepted by one edit request.
pub const MINIMAX_H3_IMAGE_MAX_REFS: c_int = 16;

/// Quality of a JPEG or WebP output when the request leaves it unset.
pub const MINIMAX_H3_IMAGE_DEFAULT_QUALITY: c_int = 100;

/// Required inference step count of the distilled PDD checkpoint.
pub const MINIMAX_H3_IMAGE_STEPS: c_int = 6;

/// Required guidance scale of the CFG-free distilled checkpoint.
pub const MINIMAX_H3_IMAGE_GUIDANCE_SCALE: c_double = 1.0;

/// Vocabulary size of the Qwen3-VL tokenizer used by MiniMax-H3.
pub const MINIMAX_H3_IMAGE_VOCAB: c_int = 151_936;

/// Stack size in bytes for one cooperative MiniMax-H3 engine pass (1 MiB).
pub(super) const PASS_STACK_BYTES: usize = 1usize << 20;

/// Guard factor above `MINIMAX_H3_IMAGE_MAX_DIM` before rounding scaled canvas axes.
const CANVAS_ASPECT_OVERSIZE_FACTOR: f64 = 2.0;

/// Bytes in one gibibyte for human-readable messages.
pub(super) const BYTES_PER_GIB: f64 = (1u64 << 30) as f64;

/// DiT spatial patch side in latent cells (32 px canvas patch / 16 px VAE cell).
const DIT_PATCH_SIDE: c_int = MINIMAX_H3_IMAGE_PATCH_PX / MINIMAX_H3_VAE_SPATIAL_RATIO;

/// Channels of an RGBA pixel (red, green, blue, and alpha).
const RGBA_CHANNELS: usize = (MINIMAX_H3_RGB_CHANNELS as usize) + 1;

/// GCD quality-of-service class matching `QOS_CLASS_USER_INITIATED` (`0x19`).
#[cfg(not(threads_pthread))]
const QOS_CLASS_USER_INITIATED: isize = 25;

/// Key color for transparent requests: pure green (`#00FF00`).
const KEY_COLOR: [u8; MINIMAX_H3_RGB_CHANNELS as usize] = [0, 255, 0];

/// Prefix placed before a transparent request's prompt so the model paints a flat key color.
const KEY_BACKGROUND: &str = "The background is one flat, uniform pure green (#00FF00) color that \
     fills the frame from edge to edge, with no texture, gradient, shadows or \
     reflections. ";

/// Sync wrapper for static null-terminated `model_types` C string pointer tables.
#[repr(transparent)]
pub(super) struct ModelTypeList(pub(super) [*const c_char; 3]);

// SAFETY: Holds only pointers to immutable static NUL-terminated C string literals and null.
unsafe impl Sync for ModelTypeList {}

/// Resident GPU byte requirements of the five MiniMax-H3-Image weight groups.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3WeightBytes {
    /// Qwen3-VL text encoder weight bytes.
    pub text: u64,
    /// Qwen3-VL vision tower weight bytes.
    pub vision: u64,
    /// Pruned INT8-ConvRot DiT weight bytes.
    pub dit: u64,
    /// FP16 2D ViT VAE decoder weight bytes.
    pub vae: u64,
    /// FP16 VAE encoder weight bytes.
    pub vae_encoder: u64,
}

/// Peak GPU bytes needed by one MiniMax-H3-Image request in full-residence and staged modes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3RequestMemory {
    /// Peak GPU bytes keeping all core weight groups pinned together.
    pub full_bytes: u64,
    /// Peak GPU bytes when weight groups swap between stages.
    pub staged_bytes: u64,
}

/// Vision and VAE input sizes of one reference image in an edit request.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3RefSizes {
    /// Vision tower patches and prompt tokens.
    pub vision: MinimaxH3RefTokens,
    /// VAE encoder input width in pixels.
    pub vae_width: c_int,
    /// VAE encoder input height in pixels.
    pub vae_height: c_int,
}

/// GPU working bytes of each stage of one image request, weights aside.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3StageBytes {
    /// Peak working bytes held while encoding the prompt and references.
    pub encode: u64,
    /// Working bytes for DiT sampling, including the prompt's hidden rows.
    pub sample: u64,
    /// Working bytes for decoding latents with the VAE.
    pub decode: u64,
}

/// Outcome of reserving GPU memory for a request.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MinimaxH3Admission {
    /// The request's memory is reserved and the request runs.
    Admitted = 0,
    /// The request's memory does not fit now; the client may try again later.
    NotNow = 1,
    /// The request needs more memory than the model may ever use.
    NeverFits = 2,
}

/// C-header alias for [`MinimaxH3Admission::Admitted`].
pub const MINIMAX_H3_ADMITTED: MinimaxH3Admission = MinimaxH3Admission::Admitted;
/// C-header alias for [`MinimaxH3Admission::NotNow`].
pub const MINIMAX_H3_NOT_NOW: MinimaxH3Admission = MinimaxH3Admission::NotNow;
/// C-header alias for [`MinimaxH3Admission::NeverFits`].
pub const MINIMAX_H3_NEVER_FITS: MinimaxH3Admission = MinimaxH3Admission::NeverFits;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<MinimaxH3WeightBytes>() == 40);
    assert!(offset_of!(MinimaxH3WeightBytes, text) == 0);
    assert!(offset_of!(MinimaxH3WeightBytes, vision) == 8);
    assert!(offset_of!(MinimaxH3WeightBytes, dit) == 16);
    assert!(offset_of!(MinimaxH3WeightBytes, vae) == 24);
    assert!(offset_of!(MinimaxH3WeightBytes, vae_encoder) == 32);

    assert!(size_of::<MinimaxH3RequestMemory>() == 16);
    assert!(offset_of!(MinimaxH3RequestMemory, full_bytes) == 0);
    assert!(offset_of!(MinimaxH3RequestMemory, staged_bytes) == 8);

    assert!(size_of::<MinimaxH3RefSizes>() == 16);
    assert!(offset_of!(MinimaxH3RefSizes, vision) == 0);
    assert!(offset_of!(MinimaxH3RefSizes, vae_width) == 8);
    assert!(offset_of!(MinimaxH3RefSizes, vae_height) == 12);

    assert!(size_of::<MinimaxH3StageBytes>() == 24);
    assert!(offset_of!(MinimaxH3StageBytes, encode) == 0);
    assert!(offset_of!(MinimaxH3StageBytes, sample) == 8);
    assert!(offset_of!(MinimaxH3StageBytes, decode) == 16);

    assert!(size_of::<MinimaxH3Admission>() == size_of::<c_int>());
};

/// Singleton runtime state of the active MiniMax-H3-Image model instance.
struct ImageModelState {
    /// Shared GPU device for the active image model.
    model_gpu: *mut Gpu,
    /// Workspace memory slot owned by the model's `MemoryAccount`.
    work_slot: *mut MemorySlot,
    /// Qwen3-VL text encoder handle.
    text_enc: *mut MinimaxH3TextEncoder,
    /// Qwen3-VL vision encoder handle.
    vision_enc: *mut MinimaxH3VisionEncoder,
    /// Pruned INT8-ConvRot DiT handle.
    dit: *mut MinimaxH3Dit,
    /// FP16 24-channel image VAE handle.
    vae: *mut MinimaxH3ImageVae,
    /// Minimum bytes needed to keep all three core groups plus workspace resident.
    required_full_bytes: u64,
    /// Minimum bytes needed to run staged fallback (largest single stage plus workspace).
    required_staged_bytes: u64,
    /// Non-zero when all three core T2I weight groups fit resident together.
    full_resident: c_int,
    /// Total prompt tokens encoded since open.
    total_prefill_rows: u64,
    /// Total images produced since open.
    generated_images: u64,
    /// Total denoising steps completed since open.
    total_image_steps: u64,
    /// Total seconds spent denoising, decoding, and encoding images since open.
    total_image_seconds: c_double,
    /// Live prompt-encoder layer (1-based) while prefilling.
    active_prefill_layer: c_int,
    /// Live prompt-encoder token count while prefilling.
    active_prefill_rows: c_int,
    /// Live image generation stage discriminant.
    active_image_stage: c_int,
    /// Live 1-based denoising step while sampling.
    active_image_step: c_int,
    /// Total denoising steps in the active call.
    active_image_steps_total: c_int,
    /// Count of other active GPU passes contending with the image pass.
    other_passes: c_int,
    /// Remaining measured GPU turn budget in seconds while contending.
    turn_budget: c_double,
}

impl ImageModelState {
    /// Returns a zeroed idle instance state suitable for static initialization.
    const fn new() -> Self {
        Self {
            model_gpu: ptr::null_mut(),
            work_slot: ptr::null_mut(),
            text_enc: ptr::null_mut(),
            vision_enc: ptr::null_mut(),
            dit: ptr::null_mut(),
            vae: ptr::null_mut(),
            required_full_bytes: 0,
            required_staged_bytes: 0,
            full_resident: 0,
            total_prefill_rows: 0,
            generated_images: 0,
            total_image_steps: 0,
            total_image_seconds: 0.0,
            active_prefill_layer: 0,
            active_prefill_rows: 0,
            active_image_stage: ImageStage::None as c_int,
            active_image_step: 0,
            active_image_steps_total: 0,
            other_passes: 0,
            turn_budget: 0.0,
        }
    }
}

/// Global singleton state for the single active MiniMax-H3-Image instance.
static mut STATE: ImageModelState = ImageModelState::new();

/// Clears live per-call progress indicators back to idle.
///
/// # Safety
/// Must be called on the active model pass thread without concurrent writes to `STATE`.
unsafe fn clear_active_progress() {
    let st = &raw mut STATE;
    // SAFETY: Caller serializes access to singleton progress fields.
    unsafe {
        (*st).active_image_stage = ImageStage::None as c_int;
        (*st).active_prefill_layer = 0;
        (*st).active_prefill_rows = 0;
        (*st).active_image_step = 0;
        (*st).active_image_steps_total = 0;
    }
}

/// Copies `message` into the NUL-terminated buffer `dst[..cap]` when `dst` is non-null and `cap > 0`.
///
/// # Safety
/// When `dst` is non-null and `cap > 0`, `dst` must be writable for `cap` bytes.
pub(super) unsafe fn write_c_error(dst: *mut c_char, cap: usize, message: &str) {
    if dst.is_null() || cap == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let n = end.min(cap - 1);
    // SAFETY: Caller guarantees `dst` has `cap` writable bytes; `n + 1 <= cap`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst.cast::<u8>(), n);
        *dst.add(n) = 0;
    }
}

/// Converts a nullable NUL-terminated C string into UTF-8 text or returns `fallback`.
///
/// # Safety
/// When `ptr` is non-null, it must point to a valid NUL-terminated C string.
pub(super) unsafe fn c_str_or_fallback<'a>(ptr: *const c_char, fallback: &'a str) -> Cow<'a, str> {
    if ptr.is_null() {
        Cow::Borrowed(fallback)
    } else {
        // SAFETY: Caller ensures `ptr` is a valid NUL-terminated C string.
        unsafe { CStr::from_ptr(ptr).to_string_lossy() }
    }
}

/// Runs `func(context)` on a background worker thread and yields the current cooperative pass
/// until completion, or runs inline when outside a cooperative pass.
///
/// # Safety
/// `func` must be safe to execute with `context` on a background thread; data referenced by
/// `context` must stay live until this function returns.
pub(super) unsafe fn run_background_job(context: *mut c_void, func: extern "C" fn(*mut c_void)) {
    if pass_current().is_null() {
        func(context);
        return;
    }
    #[cfg(not(threads_pthread))]
    {
        unsafe extern "C" {
            /// Creates a Grand Central Dispatch group.
            fn dispatch_group_create() -> *mut c_void;
            /// Returns a global concurrent dispatch queue for `identifier`.
            fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
            /// Submits `work(context)` onto `queue` tracked by `group`.
            fn dispatch_group_async_f(
                group: *mut c_void,
                queue: *mut c_void,
                context: *mut c_void,
                work: extern "C" fn(*mut c_void),
            );
            /// Releases a Grand Central Dispatch object.
            fn dispatch_release(object: *mut c_void);
        }
        // SAFETY: Waits cooperatively until `group` completes before releasing it or returning.
        unsafe {
            let group = dispatch_group_create();
            let queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_group_async_f(group, queue, context, func);
            pass_wait_background(group.cast::<ThreadsGroup>());
            dispatch_release(group);
        }
    }
    #[cfg(threads_pthread)]
    {
        #[allow(improper_ctypes)]
        unsafe extern "C" {
            /// Creates an empty POSIX thread-pool group.
            fn threads_group_new() -> *mut ThreadsGroup;
            /// Submits `func(context)` tracked by `group`.
            fn threads_async(
                group: *mut ThreadsGroup,
                priority: ThreadsPriority,
                context: *mut c_void,
                func: extern "C" fn(*mut c_void),
            );
            /// Frees `group`.
            fn threads_group_free(group: *mut ThreadsGroup);
        }
        // SAFETY: Waits cooperatively until `group` finishes before freeing it or returning.
        unsafe {
            let group = threads_group_new();
            threads_async(group, ThreadsPriority::Initiated, context, func);
            pass_wait_background(group);
            threads_group_free(group);
        }
    }
}

/// Computes the generation canvas dimensions (positive multiples of 32 pixels) for a requested
/// output size and minimum generation area (`0` uses the default).
///
/// Returns `1` on success or `0` with a message in `error` when arguments are invalid.
///
/// # Safety
/// Nullable `out_canvas_w` and `out_canvas_h` must be writable when non-null. When `error` is
/// non-null and `error_cap > 0`, `error` must be writable for `error_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_plan_canvas(
    width: c_int,
    height: c_int,
    min_area: c_int,
    out_canvas_w: *mut c_int,
    out_canvas_h: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Output pointers and `error` buffer are checked for null before writing.
    unsafe {
        if !(1..=MINIMAX_H3_IMAGE_MAX_DIM).contains(&width)
            || !(1..=MINIMAX_H3_IMAGE_MAX_DIM).contains(&height)
        {
            write_c_error(
                error,
                error_cap,
                &format!("size dimensions must be between 1 and {MINIMAX_H3_IMAGE_MAX_DIM}"),
            );
            return 0;
        }
        let area = if min_area == 0 {
            MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA
        } else {
            min_area
        };
        if !(MINIMAX_H3_IMAGE_MIN_AREA..=MINIMAX_H3_IMAGE_MAX_AREA).contains(&area) {
            write_c_error(
                error,
                error_cap,
                &format!(
                    "min_generation_area must be between {MINIMAX_H3_IMAGE_MIN_AREA} and {MINIMAX_H3_IMAGE_MAX_AREA}"
                ),
            );
            return 0;
        }

        let req_area = f64::from(width) * f64::from(height);
        let scale = if req_area < f64::from(area) {
            (f64::from(area) / req_area).sqrt()
        } else {
            1.0
        };
        let sw = f64::from(width) * scale;
        let sh = f64::from(height) * scale;
        let max_scaled = f64::from(MINIMAX_H3_IMAGE_MAX_DIM) * CANVAS_ASPECT_OVERSIZE_FACTOR;
        if sw > max_scaled || sh > max_scaled {
            write_c_error(
                error,
                error_cap,
                "aspect ratio exceeds the maximum canvas dimension",
            );
            return 0;
        }

        let patch_f = f64::from(MINIMAX_H3_IMAGE_PATCH_PX);
        let mut cw = ((sw / patch_f).round() as i64 as c_int * MINIMAX_H3_IMAGE_PATCH_PX)
            .max(MINIMAX_H3_IMAGE_PATCH_PX);
        let mut ch = ((sh / patch_f).round() as i64 as c_int * MINIMAX_H3_IMAGE_PATCH_PX)
            .max(MINIMAX_H3_IMAGE_PATCH_PX);

        let target_ar = f64::from(width) / f64::from(height);
        while i64::from(cw) * i64::from(ch) < i64::from(area) {
            let nw = cw + MINIMAX_H3_IMAGE_PATCH_PX;
            let nh = ch + MINIMAX_H3_IMAGE_PATCH_PX;
            let err_w = (f64::from(nw) / f64::from(ch) - target_ar).abs();
            let err_h = (f64::from(cw) / f64::from(nh) - target_ar).abs();
            if err_w <= err_h {
                cw = nw;
            } else {
                ch = nh;
            }
            if cw > MINIMAX_H3_IMAGE_MAX_DIM || ch > MINIMAX_H3_IMAGE_MAX_DIM {
                break;
            }
        }

        if cw > MINIMAX_H3_IMAGE_MAX_DIM || ch > MINIMAX_H3_IMAGE_MAX_DIM {
            write_c_error(
                error,
                error_cap,
                &format!("generation canvas {cw}x{ch} exceeds {MINIMAX_H3_IMAGE_MAX_DIM} px limit"),
            );
            return 0;
        }
        if i64::from(cw) * i64::from(ch) > MINIMAX_H3_IMAGE_MAX_CANVAS_AREA {
            write_c_error(
                error,
                error_cap,
                &format!(
                    "generation canvas {cw}x{ch} exceeds {MINIMAX_H3_IMAGE_MAX_CANVAS_AREA} pixel limit"
                ),
            );
            return 0;
        }
        if !out_canvas_w.is_null() {
            *out_canvas_w = cw;
        }
        if !out_canvas_h.is_null() {
            *out_canvas_h = ch;
        }
        1
    }
}

/// Writes into `*out_w` and `*out_h` the largest size matching the aspect ratio of `width` by
/// `height` that the model can generate.
///
/// Returns `1` on success, or `0` with a message in `error` when no canvas fits that shape.
///
/// # Safety
/// `out_w` and `out_h` must be valid writable pointers. When `error` is non-null and
/// `error_cap > 0`, `error` must be writable for `error_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_fit_size(
    width: c_int,
    height: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Caller provides writable `out_w`, `out_h`, and optional `error` buffer.
    unsafe {
        *out_w = 0;
        *out_h = 0;
        if width < 1 || height < 1 {
            write_c_error(error, error_cap, "the image is empty");
            return 0;
        }
        let max_dim_f = f64::from(MINIMAX_H3_IMAGE_MAX_DIM);
        let mut scale =
            1.0_f64.min((max_dim_f / f64::from(width)).min(max_dim_f / f64::from(height)));
        let area = f64::from(width) * f64::from(height) * scale * scale;
        let max_area_f = MINIMAX_H3_IMAGE_MAX_CANVAS_AREA as f64;
        if area > max_area_f {
            scale *= (max_area_f / area).sqrt();
        }
        let longer = width.max(height);
        let max_steps = MINIMAX_H3_IMAGE_MAX_DIM / MINIMAX_H3_IMAGE_PATCH_PX;
        for step in 0..=max_steps {
            let s =
                scale - f64::from(step) * f64::from(MINIMAX_H3_IMAGE_PATCH_PX) / f64::from(longer);
            if s <= 0.0 {
                break;
            }
            let w = ((f64::from(width) * s).floor() as c_int).max(1);
            let h = ((f64::from(height) * s).floor() as c_int).max(1);
            if minimax_h3_image_plan_canvas(
                w,
                h,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            ) != 0
            {
                *out_w = w;
                *out_h = h;
                return 1;
            }
        }
        write_c_error(
            error,
            error_cap,
            &format!("no MiniMax-H3-Image canvas fits the shape of a {width}x{height} image"),
        );
        0
    }
}

/// Returns the number of DiT patches in the latent of a `width` by `height` image.
fn latent_patches(width: c_int, height: c_int) -> c_int {
    let h_lat = height / MINIMAX_H3_VAE_SPATIAL_RATIO;
    let w_lat = width / MINIMAX_H3_VAE_SPATIAL_RATIO;
    ((h_lat + DIT_PATCH_SIDE - 1) / DIT_PATCH_SIDE)
        * ((w_lat + DIT_PATCH_SIDE - 1) / DIT_PATCH_SIDE)
}

/// Returns the vision and VAE input sizes of a `width` by `height` reference image.
///
/// # Safety
/// `width` and `height` must be positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_ref_sizes(
    width: c_int,
    height: c_int,
) -> MinimaxH3RefSizes {
    // SAFETY: Caller passes positive dimensions; `vae_width` and `vae_height` are stack locals.
    unsafe {
        let vision = minimax_h3_vision_ref_tokens(width, height);
        let mut vae_width: c_int = 0;
        let mut vae_height: c_int = 0;
        minimax_h3_vae_ref_size(width, height, &raw mut vae_width, &raw mut vae_height);
        MinimaxH3RefSizes {
            vision,
            vae_width,
            vae_height,
        }
    }
}

/// Returns the GPU working bytes of each stage for a prompt of `seq_len` tokens, `ref_count`
/// reference images of sizes `refs`, and a `canvas_w` by `canvas_h` canvas.
///
/// # Safety
/// When `ref_count > 0`, `refs` must point to `ref_count` readable [`MinimaxH3RefSizes`] entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_stage_bytes(
    seq_len: c_int,
    refs: *const MinimaxH3RefSizes,
    ref_count: c_int,
    canvas_w: c_int,
    canvas_h: c_int,
) -> MinimaxH3StageBytes {
    if !(0..=MINIMAX_H3_IMAGE_MAX_REFS).contains(&ref_count) {
        die_msg(&format!(
            "{ref_count} reference images is outside 0 to {MINIMAX_H3_IMAGE_MAX_REFS}"
        ));
    }
    let hidden = (seq_len as u64) * (MINIMAX_H3_TEXT_DIM as u64) * (size_of::<f32>() as u64);
    let mut tokens = [MinimaxH3RefTokens {
        patches: 0,
        tokens: 0,
    }; MINIMAX_H3_IMAGE_MAX_REFS as usize];
    let mut vae_encode = 0u64;
    let mut ref_patches: c_int = 0;
    // SAFETY: Caller supplies `ref_count` readable entries in `refs` when `ref_count > 0`.
    unsafe {
        for (i, tok) in tokens.iter_mut().take(ref_count as usize).enumerate() {
            let r = *refs.add(i);
            *tok = r.vision;
            vae_encode = vae_encode.max(minimax_h3_image_vae_encoder_workspace_bytes(
                r.vae_width,
                r.vae_height,
            ));
            ref_patches += latent_patches(r.vae_width, r.vae_height);
        }
        let mut encode =
            minimax_h3_multimodal_prompt_peak_bytes(seq_len, tokens.as_ptr(), ref_count);
        if ref_count > 0 {
            encode = encode.max(vae_encode + hidden);
        }
        MinimaxH3StageBytes {
            encode,
            sample: minimax_h3_dit_workspace_bytes(
                seq_len,
                ref_patches,
                latent_patches(canvas_w, canvas_h),
            ) + hidden,
            decode: minimax_h3_image_vae_workspace_bytes(),
        }
    }
}

/// Computes full-residence and staged GPU memory peaks for a request with `ref_count` reference
/// images and per-stage workspaces `stages`.
///
/// With `partials` non-zero, sampling also holds the VAE decoder weights and workspace.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_image_plan_request_memory(
    weights: MinimaxH3WeightBytes,
    stages: MinimaxH3StageBytes,
    ref_count: c_int,
    partials: c_int,
) -> MinimaxH3RequestMemory {
    let core = weights.text + weights.dit + weights.vae;
    let edit = if ref_count > 0 {
        weights.vision + weights.vae_encoder
    } else {
        0
    };
    let partial_decode = if partials != 0 { stages.decode } else { 0 };
    let partial_vae = if partials != 0 { weights.vae } else { 0 };
    let full = (core + edit + stages.encode)
        .max(core + stages.sample + partial_decode)
        .max(core + stages.decode);
    let staged = (weights.text + edit + stages.encode)
        .max(weights.dit + stages.sample + partial_vae + partial_decode)
        .max(weights.vae + stages.decode);
    MinimaxH3RequestMemory {
        full_bytes: full,
        staged_bytes: staged,
    }
}

/// Returns the finished denoising step count, out of `steps`, after which partial image `index`
/// of `count` is emitted (`count < steps`).
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_image_partial_step(index: c_int, count: c_int, steps: c_int) -> c_int {
    (index + 1) * steps / (count + 1)
}

/// Sets `account`'s minimum to `bytes` when it fits within the current memory limit, waiting
/// while released system memory returns. Returns non-zero when reserved.
///
/// # Safety
/// `account` and `(*account).memory` must be valid live pointers.
pub(super) unsafe fn try_admit_bytes(account: *mut MemoryAccount, bytes: u64) -> c_int {
    // SAFETY: Caller passes a live `MemoryAccount` bound to a live `Memory`.
    unsafe {
        if bytes <= memory_counted(account) && bytes > memory_current_limit((*account).memory) {
            return 0;
        }
        memory_wait_for_minimum(account, bytes)
    }
}

/// Sets `account`'s minimum back to `base` after a request, or to `staged_base` when `base` does
/// not fit.
///
/// # Safety
/// `account` must be a valid live pointer.
pub(super) unsafe fn restore_base_minimum(
    account: *mut MemoryAccount,
    base: u64,
    staged_base: u64,
) {
    // SAFETY: Caller passes a live `MemoryAccount`.
    unsafe {
        if memory_set_minimum(account, base, MemoryAdmission::Required) == 0 {
            let _ = memory_set_minimum(account, staged_base, MemoryAdmission::Required);
        }
    }
}

/// Reserves GPU memory in `account` for a planned canvas before running the text encoder.
///
/// With `prefer_full` non-zero, tries full residence first (`max(req_mem.full_bytes, minimum)`).
/// Staged execution reserves `max(req_mem.staged_bytes, staged_base)`. Leaves `account.minimum`
/// unchanged and writes an error naming the canvas and GiB required when refused. Sets
/// `*out_use_full` on [`MinimaxH3Admission::Admitted`].
///
/// # Safety
/// `account` and `(*account).memory` must be valid live pointers. Nullable `out_use_full` must be
/// writable when non-null. When `error` is non-null and `error_cap > 0`, `error` must be writable
/// for `error_cap` bytes.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_admit_request(
    account: *mut MemoryAccount,
    prefer_full: c_int,
    staged_base: u64,
    canvas_w: c_int,
    canvas_h: c_int,
    req_mem: MinimaxH3RequestMemory,
    out_use_full: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> MinimaxH3Admission {
    // SAFETY: Caller provides a live `account` and valid optional output pointers.
    unsafe {
        let ceiling = memory_ceiling((*account).memory).min((*account).limit);
        let staged_target = req_mem.staged_bytes.max(staged_base);
        if staged_target > ceiling {
            write_c_error(
                error,
                error_cap,
                &format!(
                    "generation canvas {canvas_w}x{canvas_h} needs {:.1} GiB of memory, more than \
                     the {:.1} GiB that this model may use",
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
                    "generation canvas {canvas_w}x{canvas_h} needs {:.1} GiB of memory, which \
                     does not fit now",
                    (staged_target as f64) / BYTES_PER_GIB,
                ),
            );
        }
        MinimaxH3Admission::NotNow
    }
}

/// Returns the required GPU byte counts of the five MiniMax-H3-Image weight groups.
///
/// # Safety
/// All four sub-model pointers must be valid and live.
unsafe fn read_weight_bytes(
    text: *const MinimaxH3TextEncoder,
    vision: *const MinimaxH3VisionEncoder,
    dit: *const MinimaxH3Dit,
    vae: *const MinimaxH3ImageVae,
) -> MinimaxH3WeightBytes {
    // SAFETY: Caller supplies live sub-model handles.
    unsafe {
        MinimaxH3WeightBytes {
            text: minimax_h3_text_encoder_required_bytes(text),
            vision: minimax_h3_vision_encoder_required_bytes(vision),
            dit: minimax_h3_dit_required_bytes(dit),
            vae: minimax_h3_image_vae_required_bytes(vae),
            vae_encoder: minimax_h3_image_vae_encoder_required_bytes(vae),
        }
    }
}

/// Returns a `CString` joining `dir_bytes` and `suffix`.
pub(super) fn join_path_bytes(dir_bytes: &[u8], suffix: &[u8]) -> CString {
    let mut buf = Vec::with_capacity(dir_bytes.len() + suffix.len() + 1);
    buf.extend_from_slice(dir_bytes);
    buf.extend_from_slice(suffix);
    CString::new(buf).unwrap_or_else(|_| die_msg("checkpoint path contains an interior NUL byte"))
}

/// Resolves the directory containing `tokenizer.json` under `dir`.
///
/// # Safety
/// `dir` must be a valid NUL-terminated C string.
unsafe fn resolve_tokenizer_dir(dir: *const c_char) -> CString {
    // SAFETY: Caller ensures `dir` is a valid NUL-terminated path string.
    let dir_bytes = unsafe { CStr::from_ptr(dir).to_bytes() };
    let probe = join_path_bytes(dir_bytes, b"/tokenizer.json");
    // SAFETY: `probe` is a NUL-terminated path passed to POSIX `access`.
    if unsafe { libc::access(probe.as_ptr(), libc::R_OK) } == 0 {
        join_path_bytes(dir_bytes, b"")
    } else {
        join_path_bytes(dir_bytes, b"/tokenizer")
    }
}

/// Pins or unpins the three core T2I weight groups together.
///
/// # Safety
/// Must run while `STATE` handles are not being concurrently initialized or closed.
unsafe fn pin_core_groups(pinned: c_int) {
    let st = &raw mut STATE;
    // SAFETY: Reads stable singleton pointers and passes valid slots to `memory_pin`.
    unsafe {
        if !(*st).text_enc.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_text_encoder_weights((*st).text_enc)),
                pinned,
            );
        }
        if !(*st).dit.is_null() {
            memory_pin(weight_group_slot(minimax_h3_dit_weights((*st).dit)), pinned);
        }
        if !(*st).vae.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_image_vae_weights((*st).vae)),
                pinned,
            );
        }
    }
}

/// Pins or unpins the two on-demand editing weight groups together.
///
/// # Safety
/// Must run while `STATE` handles are not being concurrently initialized or closed.
unsafe fn pin_edit_groups(pinned: c_int) {
    let st = &raw mut STATE;
    // SAFETY: Reads stable singleton pointers and passes valid slots to `memory_pin`.
    unsafe {
        if !(*st).vision_enc.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_vision_encoder_weights((*st).vision_enc)),
                pinned,
            );
        }
        if !(*st).vae.is_null() {
            memory_pin(
                weight_group_slot(minimax_h3_image_vae_encoder_weights((*st).vae)),
                pinned,
            );
        }
    }
}

/// Opens the MiniMax-H3-Image sub-models once (idempotent) and returns `(full_bytes, staged_bytes)`.
///
/// # Safety
/// `gpu`, `work`, `(*work).account`, `dir`, and `o` (with non-null `family.minimax_h3_image`
/// checkpoint paths on first open) must be valid live pointers.
pub(super) unsafe fn open_submodels(
    gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) -> (u64, u64) {
    let st = &raw mut STATE;
    // SAFETY: Initializes singleton sub-model handles once on the engine loader thread.
    unsafe {
        if (*st).text_enc.is_null() {
            let missing = o.is_null()
                || (*o).family.minimax_h3_image.text_encoder.is_null()
                || (*o).family.minimax_h3_image.dit.is_null()
                || (*o).family.minimax_h3_image.vae.is_null();
            if missing {
                let dir_text = c_str_or_fallback(dir, "");
                die_msg(&format!(
                    "{dir_text}: MiniMax-H3-Image requires text_encoder, dit and vae paths"
                ));
            }
            let img_opts = (*o).family.minimax_h3_image;
            (*st).model_gpu = gpu;
            (*st).work_slot = work;
            let tok_dir = resolve_tokenizer_dir(dir);
            let account = (*work).account;
            let text_enc =
                minimax_h3_text_encoder_open(gpu, account, img_opts.text_encoder, tok_dir.as_ptr());
            let vision_enc = minimax_h3_vision_encoder_open(text_enc, account);
            let dit = minimax_h3_dit_open(gpu, account, img_opts.dit);
            let vae = minimax_h3_image_vae_open(gpu, account, img_opts.vae);
            (*st).text_enc = text_enc;
            (*st).vision_enc = vision_enc;
            (*st).dit = dit;
            (*st).vae = vae;

            let text_req = minimax_h3_text_encoder_required_bytes(text_enc);
            let vis_req = minimax_h3_vision_encoder_required_bytes(vision_enc);
            let dit_req = minimax_h3_dit_required_bytes(dit);
            let vae_req = minimax_h3_image_vae_required_bytes(vae);
            let vae_enc_req = minimax_h3_image_vae_encoder_required_bytes(vae);
            let default_canvas_patches = MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA
                / (MINIMAX_H3_IMAGE_PATCH_PX * MINIMAX_H3_IMAGE_PATCH_PX);
            let encode_ws =
                minimax_h3_text_encoder_workspace_bytes(MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS, 0)
                    + (MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as u64)
                        * (MINIMAX_H3_TEXT_DIM as u64)
                        * (size_of::<f32>() as u64);
            let dit_ws = minimax_h3_dit_workspace_bytes(0, 0, default_canvas_patches);
            let vae_ws = minimax_h3_image_vae_workspace_bytes();
            let sample_ws = dit_ws.max(vae_ws);
            let peak_ws = sample_ws.max(encode_ws);
            let encode_stage = text_req + vis_req + vae_enc_req + encode_ws;
            let sample_stage = dit_req + vae_req + sample_ws;
            (*st).required_full_bytes = text_req + dit_req + vae_req + peak_ws;
            (*st).required_staged_bytes = sample_stage.max(encode_stage);
        }
        ((*st).required_full_bytes, (*st).required_staged_bytes)
    }
}

/// Returns the core T2I `WeightGroup` pointers (text encoder, DiT, and VAE decoder).
///
/// # Safety
/// Must be called after `open_submodels` succeeds.
pub(super) unsafe fn core_weight_groups() -> Vec<*mut WeightGroup> {
    let st = &raw const STATE;
    let mut groups = Vec::with_capacity(3);
    // SAFETY: Reads singleton sub-model handles initialized by `open_submodels`.
    unsafe {
        if !(*st).text_enc.is_null() {
            groups.push(minimax_h3_text_encoder_weights((*st).text_enc));
        }
        if !(*st).dit.is_null() {
            groups.push(minimax_h3_dit_weights((*st).dit));
        }
        if !(*st).vae.is_null() {
            groups.push(minimax_h3_image_vae_weights((*st).vae));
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
    unsafe { ptr::read(&raw const STATE.work_slot) }
}

/// Returns the singleton GPU device pointer, or null before open.
pub(super) fn gpu_ptr() -> *mut Gpu {
    // SAFETY: Reads a single pointer field from the singleton state.
    unsafe { ptr::read(&raw const STATE.model_gpu) }
}

/// Copies image counters into `out`.
///
/// # Safety
/// `out` must be a valid writable pointer.
pub(super) unsafe fn read_counters_into(out: *mut ModelCounters) {
    // SAFETY: Delegates to `minimax_h3_image_read_counters`.
    unsafe { minimax_h3_image_read_counters(out) };
}

/// Copies image model limits into `out`.
///
/// # Safety
/// `out` must be a valid writable pointer.
pub(super) unsafe fn read_limits_into(out: *mut ImageLimits) {
    // SAFETY: Delegates to `minimax_h3_image_read_limits`.
    unsafe { minimax_h3_image_read_limits(out) };
}

/// Runs one raw image generation pass via `minimax_h3_image_generate`.
///
/// # Safety
/// Same requirements as `ModelOps::generate_image`.
pub(super) unsafe fn generate_raw(
    req: *const ImageRequest,
    wait: *const PassWait,
    cancelled: *const AtomicI32,
    out: *mut ImageResult,
) -> c_int {
    // SAFETY: Delegates directly to `minimax_h3_image_generate`.
    unsafe { minimax_h3_image_generate(req, wait, cancelled, out) }
}

/// Opens MiniMax-H3-Image sub-models on first call and loads core T2I weights in full-residence
/// mode, falling back to staged loading when memory is short.
unsafe extern "C" fn minimax_h3_image_load(
    gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) -> c_int {
    let st = &raw mut STATE;
    // SAFETY: Called by the engine loader with valid `gpu`, `work`, `dir`, and `o`.
    unsafe {
        let (full_bytes, staged_bytes) = open_submodels(gpu, work, dir, o);
        let account = (*(*st).work_slot).account;

        pin_core_groups(1);
        if memory_wait_for_minimum(account, full_bytes) != 0
            && minimax_h3_text_encoder_load((*st).text_enc) != 0
            && minimax_h3_dit_load((*st).dit) != 0
            && minimax_h3_image_vae_load((*st).vae) != 0
        {
            (*st).full_resident = 1;
            return 1;
        }
        pin_core_groups(0);
        let _ = memory_set_minimum(account, 0, MemoryAdmission::Required);
        if is_shutdown_requested() {
            return 0;
        }

        let text_slot = weight_group_slot(minimax_h3_text_encoder_weights((*st).text_enc));
        memory_pin(text_slot, 1);
        if memory_wait_for_minimum(account, staged_bytes) == 0
            || minimax_h3_text_encoder_load((*st).text_enc) == 0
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

/// Returns null because MiniMax-H3-Image manages multiple weight groups.
unsafe extern "C" fn minimax_h3_image_weight_slot() -> *mut MemorySlot {
    ptr::null_mut()
}

/// Returns non-zero when the required weight groups for the active residency mode are resident.
unsafe extern "C" fn minimax_h3_image_is_loaded() -> c_int {
    let st = &raw const STATE;
    // SAFETY: Checks non-null sub-model pointers before inspecting slot readiness.
    unsafe {
        if (*st).text_enc.is_null() || (*st).dit.is_null() || (*st).vae.is_null() {
            return 0;
        }
        let text_ready = memory_ready(weight_group_slot(minimax_h3_text_encoder_weights(
            (*st).text_enc,
        ))) != 0;
        let dit_ready = memory_ready(weight_group_slot(minimax_h3_dit_weights((*st).dit))) != 0;
        let vae_ready =
            memory_ready(weight_group_slot(minimax_h3_image_vae_weights((*st).vae))) != 0;
        if (*st).full_resident != 0 {
            c_int::from(text_ready && dit_ready && vae_ready)
        } else {
            c_int::from(text_ready || dit_ready || vae_ready)
        }
    }
}

/// Pins core weight groups while a request runs and unpins all groups when idle.
unsafe extern "C" fn minimax_h3_image_set_request_running(running: c_int) {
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
        pin_edit_groups(0);
    }
}

/// Copies MiniMax-H3-Image counters, live stage progress, and resident weight bytes into `c`.
unsafe extern "C" fn minimax_h3_image_read_counters(c: *mut ModelCounters) {
    let st = &raw const STATE;
    // SAFETY: Caller supplies a writable `c`; sub-model pointers are null-checked.
    unsafe {
        let mut resident = 0u64;
        if !(*st).text_enc.is_null() {
            resident += minimax_h3_text_encoder_resident_bytes((*st).text_enc);
        }
        if !(*st).vision_enc.is_null() {
            resident += minimax_h3_vision_encoder_resident_bytes((*st).vision_enc);
        }
        if !(*st).dit.is_null() {
            resident += minimax_h3_dit_resident_bytes((*st).dit);
        }
        if !(*st).vae.is_null() {
            resident += minimax_h3_image_vae_resident_bytes((*st).vae);
            resident += minimax_h3_image_vae_encoder_resident_bytes((*st).vae);
        }
        *c = ModelCounters {
            prefill_rows: (*st).total_prefill_rows,
            prefill_layer: (*st).active_prefill_layer,
            prefill_rows_now: (*st).active_prefill_rows,
            generated_images: (*st).generated_images,
            image_steps: (*st).total_image_steps,
            image_seconds: (*st).total_image_seconds,
            image_stage: (*st).active_image_stage,
            image_step: (*st).active_image_step,
            image_steps_total: (*st).active_image_steps_total,
            layers: MINIMAX_H3_TEXT_LAYERS,
            dense_bytes: resident,
            required_bytes: (*st).required_staged_bytes,
            ..ModelCounters::default()
        };
    }
}

/// Returns the Qwen3-VL tokenizer vocabulary size.
unsafe extern "C" fn minimax_h3_image_vocab_size() -> c_int {
    MINIMAX_H3_IMAGE_VOCAB
}

/// Returns `0` because MiniMax-H3-Image has no routed expert cache.
unsafe extern "C" fn minimax_h3_image_run_idle_work() -> c_int {
    0
}

/// Writes a runtime failure message matching cancellation, shutdown, or memory exhaustion.
///
/// # Safety
/// `out` must be writable; `hooks` must be valid when non-null.
unsafe fn set_runtime_error(out: *mut ImageResult, hooks: *const MinimaxH3RunHooks) {
    // SAFETY: Caller passes writable `out` and nullable live `hooks`.
    unsafe {
        let cancelled = !hooks.is_null()
            && !(*hooks).cancelled.is_null()
            && (*(*hooks).cancelled).load(Ordering::Acquire) != 0;
        let msg = if cancelled {
            "request cancelled"
        } else if is_shutdown_requested() {
            "the server is stopping"
        } else {
            "image generation failed: memory is short"
        };
        write_c_error((*out).error.as_mut_ptr(), IMAGE_ERROR_BYTES, msg);
    }
}

/// Returns a new NUL-terminated string containing `KEY_BACKGROUND` followed by `prompt`.
///
/// # Safety
/// `prompt` must be a valid NUL-terminated C string.
unsafe fn add_key_background(prompt: *const c_char) -> CString {
    // SAFETY: Caller supplies a valid NUL-terminated prompt string.
    let prompt_bytes = unsafe { CStr::from_ptr(prompt).to_bytes() };
    let mut joined = Vec::with_capacity(KEY_BACKGROUND.len() + prompt_bytes.len() + 1);
    joined.extend_from_slice(KEY_BACKGROUND.as_bytes());
    joined.extend_from_slice(prompt_bytes);
    CString::new(joined).unwrap_or_else(|_| die_msg("prompt contains an interior NUL byte"))
}

/// Returns whether a `width` by `height` output preserves the aspect ratio of `source_w` by
/// `source_h` within one rounded pixel along the longer side.
fn keeps_shape(width: c_int, height: c_int, source_w: c_int, source_h: c_int) -> bool {
    let skew = i64::from(width) * i64::from(source_h) - i64::from(height) * i64::from(source_w);
    let longer = i64::from(source_w.max(source_h));
    skew <= longer && -skew <= longer
}

/// Keeps the first image's pixels where its mask is opaque in `output` (RGBA when `has_alpha` is
/// true, else RGB), resizing `original` and `mask` from `source_w x source_h` when needed.
///
/// # Safety
/// `output`, `original`, and `mask` must cover their respective image dimensions in readable or
/// writable bytes without aliasing.
#[allow(clippy::too_many_arguments)]
unsafe fn keep_masked_original(
    output: *mut u8,
    has_alpha: bool,
    width: c_int,
    height: c_int,
    original: *const u8,
    mask: *const u8,
    source_w: c_int,
    source_h: c_int,
) {
    let pixels = (width as usize) * (height as usize);
    // SAFETY: Caller ensures buffer extents match the declared pixel sizes.
    unsafe {
        if source_w == width && source_h == height {
            if has_alpha {
                matte_keep_masked_rgba(output, original, mask, pixels);
            } else {
                matte_keep_masked(output, original, mask, pixels);
            }
            return;
        }
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let resized = image_resize_rgb_lanczos(original, source_w, source_h, width, height);
        let source_pixels = (source_w as usize) * (source_h as usize);
        let mask_slice = core::slice::from_raw_parts(mask, source_pixels);
        let mut gray = vec![0u8; source_pixels * rgb_ch];
        for (dst, &m) in gray
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(mask_slice.iter())
        {
            *dst = [m, m, m];
        }
        let gray_resized =
            image_resize_rgb_lanczos(gray.as_ptr(), source_w, source_h, width, height);
        let gray_slice = core::slice::from_raw_parts(gray_resized, pixels * rgb_ch);
        let mut mask_resized = vec![0u8; pixels];
        for (dst, src) in mask_resized
            .iter_mut()
            .zip(gray_slice.as_chunks::<3>().0.iter())
        {
            *dst = src[0];
        }
        if has_alpha {
            matte_keep_masked_rgba(output, resized, mask_resized.as_ptr(), pixels);
        } else {
            matte_keep_masked(output, resized, mask_resized.as_ptr(), pixels);
        }
        libc::free(gray_resized.cast::<c_void>());
        libc::free(resized.cast::<c_void>());
    }
}

/// Plan describing how a decoded RGB canvas is resized, matted, masked, and encoded.
struct OutputPlan {
    /// Output width in pixels.
    width: c_int,
    /// Output height in pixels.
    height: c_int,
    /// Encoded output format.
    format: ImageFormat,
    /// JPEG or WebP quality; ignored for PNG.
    quality: c_int,
    /// Non-zero when the key-colored background becomes transparent.
    transparent: bool,
    /// Edit's first image in RGB whose pixels the mask preserves, or null without a mask.
    original: *const u8,
    /// Mask alpha channel at the first image's size, or null without a mask.
    mask: *const u8,
    /// Width of the first image and its mask in pixels.
    source_w: c_int,
    /// Height of the first image and its mask in pixels.
    source_h: c_int,
}

/// Encodes `canvas` (`canvas_w x canvas_h` RGB) into a newly allocated C-heap image file using
/// `plan`, setting `*len` or writing `error` on failure.
///
/// # Safety
/// `canvas`, `plan`, and `len` must be valid; `error` must cover `error_cap` bytes when non-null.
unsafe fn encode_output(
    canvas: *const u8,
    canvas_w: c_int,
    canvas_h: c_int,
    plan: *const OutputPlan,
    len: *mut usize,
    error: *mut c_char,
    error_cap: usize,
) -> *mut u8 {
    // SAFETY: Caller ensures all input pointers match the image dimensions.
    unsafe {
        let width = (*plan).width;
        let height = (*plan).height;
        let pixels = (width as usize) * (height as usize);
        let rgb_bytes = pixels * (MINIMAX_H3_RGB_CHANNELS as usize);
        let mut rgb = if canvas_w == width && canvas_h == height {
            let buf = c_alloc_zeroed(rgb_bytes).cast::<u8>();
            ptr::copy_nonoverlapping(canvas, buf, rgb_bytes);
            buf
        } else {
            image_resize_rgb_lanczos(canvas, canvas_w, canvas_h, width, height)
        };

        let mut rgba: *mut u8 = ptr::null_mut();
        if (*plan).transparent {
            rgba = c_alloc_zeroed(pixels * RGBA_CHANNELS).cast::<u8>();
            let keyed = matte_remove_key(rgb, width, height, KEY_COLOR.as_ptr(), rgba);
            libc::free(rgb.cast::<c_void>());
            rgb = ptr::null_mut();
            if keyed == 0 {
                libc::free(rgba.cast::<c_void>());
                write_c_error(
                    error,
                    error_cap,
                    "the image came back without a flat key-colored background, so no part of it \
                     could be made transparent",
                );
                return ptr::null_mut();
            }
        }
        if !(*plan).mask.is_null() {
            let target = if !rgba.is_null() { rgba } else { rgb };
            keep_masked_original(
                target,
                !rgba.is_null(),
                width,
                height,
                (*plan).original,
                (*plan).mask,
                (*plan).source_w,
                (*plan).source_h,
            );
        }

        let mut why: *const c_char = ptr::null();
        let file = if !rgba.is_null() && (*plan).format == ImageFormat::Png {
            image_encode_png_rgba(rgba, width, height, len, &raw mut why)
        } else if !rgba.is_null() {
            image_encode_webp_rgba(rgba, width, height, (*plan).quality, len, &raw mut why)
        } else if (*plan).format == ImageFormat::Png {
            image_encode_png(rgb, width, height, len, &raw mut why)
        } else if (*plan).format == ImageFormat::Jpeg {
            image_encode_jpeg(rgb, width, height, (*plan).quality, len, &raw mut why)
        } else {
            image_encode_webp(rgb, width, height, (*plan).quality, len, &raw mut why)
        };
        libc::free(rgba.cast::<c_void>());
        libc::free(rgb.cast::<c_void>());
        if file.is_null() {
            let reason = c_str_or_fallback(why, "unknown error");
            write_c_error(
                error,
                error_cap,
                &format!("failed to encode output image: {reason}"),
            );
        }
        file
    }
}

/// Arguments and outputs for off-GPU background image encoding.
struct ImageEncodeJob {
    /// Decoded RGB canvas buffer.
    canvas: *const u8,
    /// Canvas width in pixels.
    canvas_w: c_int,
    /// Canvas height in pixels.
    canvas_h: c_int,
    /// Output sizing, format, matting, and mask plan.
    plan: *const OutputPlan,
    /// Error buffer pointer.
    error: *mut c_char,
    /// Capacity of `error` in bytes.
    error_cap: usize,
    /// Encoded output file bytes (`free`-able), or null on error.
    data: *mut u8,
    /// Length of `data` in bytes.
    len: usize,
}

/// Resizes, mattes, and encodes one output image on a background worker thread.
extern "C" fn run_image_encode_job(context: *mut c_void) {
    let job = context.cast::<ImageEncodeJob>();
    // SAFETY: Caller guarantees `job` and its referenced buffers stay valid until the job returns.
    unsafe {
        (*job).data = encode_output(
            (*job).canvas,
            (*job).canvas_w,
            (*job).canvas_h,
            (*job).plan,
            &raw mut (*job).len,
            (*job).error,
            (*job).error_cap,
        );
    }
}

/// Encodes `canvas` according to `plan`, running on a background thread when inside a cooperative
/// engine pass so other models keep GPU access.
///
/// # Safety
/// Same requirements as `encode_output`.
unsafe fn encode_output_async(
    canvas: *const u8,
    canvas_w: c_int,
    canvas_h: c_int,
    plan: *const OutputPlan,
    len: *mut usize,
    error: *mut c_char,
    error_cap: usize,
) -> *mut u8 {
    let mut job = ImageEncodeJob {
        canvas,
        canvas_w,
        canvas_h,
        plan,
        error,
        error_cap,
        data: ptr::null_mut(),
        len: 0,
    };
    // SAFETY: `job` lives on the stack across the synchronous background wait.
    unsafe {
        run_background_job((&raw mut job).cast::<c_void>(), run_image_encode_job);
        *len = job.len;
    }
    job.data
}

/// State tracked while emitting partial images during DiT denoising.
struct PartialRun {
    /// Request providing the partial image receiver callback.
    req: *const ImageRequest,
    /// Output formatting plan applied to each partial canvas.
    plan: *const OutputPlan,
    /// Image VAE decoding each intermediate latent estimate.
    vae: *mut MinimaxH3ImageVae,
    /// Cooperative run hooks for the VAE decode.
    hooks: *const MinimaxH3RunHooks,
    /// Canvas width in pixels.
    canvas_w: c_int,
    /// Canvas height in pixels.
    canvas_h: c_int,
    /// Latent height in cells.
    h_lat: c_int,
    /// Latent width in cells.
    w_lat: c_int,
    /// Total denoising steps in the run.
    steps: c_int,
    /// Number of partial images scheduled to emit.
    partials: c_int,
    /// Partial image checkpoints passed so far.
    passed: c_int,
    /// Partial images successfully encoded and sent so far.
    sent: c_int,
    /// Scratch buffer receiving each decoded RGB canvas.
    canvas: *mut u8,
}

/// Emits a partial image when the sampler reaches the scheduled step; returns `0` if VAE decode
/// stops early, which halts sampling.
unsafe extern "C" fn send_partial_image(
    context: *mut c_void,
    latents: *const c_float,
    steps_done: c_int,
) -> c_int {
    let run = context.cast::<PartialRun>();
    // SAFETY: Caller keeps `run` and `latents` live for the duration of this callback.
    unsafe {
        if (*run).passed >= (*run).partials
            || steps_done
                != minimax_h3_image_partial_step((*run).passed, (*run).partials, (*run).steps)
        {
            return 1;
        }
        (*run).passed += 1;
        if minimax_h3_image_vae_decode(
            (*run).vae,
            latents,
            (*run).h_lat,
            (*run).w_lat,
            (*run).canvas,
            (*run).hooks,
        ) == 0
        {
            return 0;
        }
        let mut len: usize = 0;
        let mut error = [0 as c_char; IMAGE_ERROR_BYTES];
        let file = encode_output_async(
            (*run).canvas,
            (*run).canvas_w,
            (*run).canvas_h,
            (*run).plan,
            &raw mut len,
            error.as_mut_ptr(),
            IMAGE_ERROR_BYTES,
        );
        if !file.is_null() {
            if let Some(cb) = (*(*run).req).on_partial_image {
                cb((*(*run).req).partial_image_context, file, len, (*run).sent);
                (*run).sent += 1;
            }
            libc::free(file.cast::<c_void>());
        }
        1
    }
}

/// Frees every non-null decoded reference RGB buffer in `decoded_rgb` and clears the slot.
///
/// # Safety
/// Every non-null entry in `decoded_rgb` must have been allocated on the C heap.
unsafe fn free_decoded_refs(decoded_rgb: &mut [*mut u8]) {
    for ptr_slot in decoded_rgb.iter_mut() {
        if !ptr_slot.is_null() {
            // SAFETY: Caller guarantees each non-null pointer is a live C-heap allocation.
            unsafe { libc::free((*ptr_slot).cast::<c_void>()) };
            *ptr_slot = ptr::null_mut();
        }
    }
}

/// Runs one text-to-image or reference editing pass, emitting scheduled partial images and
/// writing the encoded output file and timings into `out`.
unsafe extern "C" fn minimax_h3_image_generate(
    req: *const ImageRequest,
    wait: *const PassWait,
    cancelled: *const AtomicI32,
    out: *mut ImageResult,
) -> c_int {
    let st = &raw mut STATE;
    // SAFETY: Validates input request fields and uses raw pointers across all cooperative hops.
    unsafe {
        ptr::write_bytes(out, 0, 1);
        if req.is_null() || (*req).prompt.is_null() {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                "prompt is required",
            );
            (*out).invalid_input = 1;
            return 0;
        }
        let ref_count = (*req).ref_count;
        if !(0..=MINIMAX_H3_IMAGE_MAX_REFS).contains(&ref_count) {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                &format!("at most {MINIMAX_H3_IMAGE_MAX_REFS} reference images are supported"),
            );
            (*out).invalid_input = 1;
            return 0;
        }
        if ref_count > 0 && (*req).refs.is_null() {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                "missing reference image list",
            );
            (*out).invalid_input = 1;
            return 0;
        }
        // Read enum fields as raw `c_int` so invalid C discriminants never cause UB.
        let format_raw = (&raw const (*req).format).cast::<c_int>().read();
        let format = if format_raw == ImageFormat::Png as c_int {
            ImageFormat::Png
        } else if format_raw == ImageFormat::Jpeg as c_int {
            ImageFormat::Jpeg
        } else if format_raw == ImageFormat::Webp as c_int {
            ImageFormat::Webp
        } else {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                "output_format must be png, jpeg or webp",
            );
            (*out).invalid_input = 1;
            return 0;
        };
        if format != ImageFormat::Png
            && !(IMAGE_QUALITY_MIN..=IMAGE_QUALITY_MAX).contains(&(*req).quality)
        {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                &format!(
                    "output_compression must be between {IMAGE_QUALITY_MIN} and {IMAGE_QUALITY_MAX}"
                ),
            );
            (*out).invalid_input = 1;
            return 0;
        }
        let background_raw = (&raw const (*req).background).cast::<c_int>().read();
        if background_raw != ImageBackground::Auto as c_int
            && background_raw != ImageBackground::Opaque as c_int
            && background_raw != ImageBackground::Transparent as c_int
        {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                "background must be auto, opaque or transparent",
            );
            (*out).invalid_input = 1;
            return 0;
        }
        let transparent = background_raw == ImageBackground::Transparent as c_int;
        if transparent && format == ImageFormat::Jpeg {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                "a transparent background needs output_format png or webp",
            );
            (*out).invalid_input = 1;
            return 0;
        }
        if (*req).partial_images < 0 {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                "partial_images must not be negative",
            );
            (*out).invalid_input = 1;
            return 0;
        }
        if (*req).partial_images > 0 && (*req).on_partial_image.is_none() {
            write_c_error(
                (*out).error.as_mut_ptr(),
                IMAGE_ERROR_BYTES,
                "partial images need a receiver",
            );
            (*out).invalid_input = 1;
            return 0;
        }

        let mut canvas_w: c_int = 0;
        let mut canvas_h: c_int = 0;
        if minimax_h3_image_plan_canvas(
            (*req).width,
            (*req).height,
            (*req).min_generation_area,
            &raw mut canvas_w,
            &raw mut canvas_h,
            (*out).error.as_mut_ptr(),
            IMAGE_ERROR_BYTES,
        ) == 0
        {
            (*out).invalid_input = 1;
            return 0;
        }

        // Decode all reference images before touching GPU weights.
        let mut decoded_rgb = [ptr::null_mut::<u8>(); MINIMAX_H3_IMAGE_MAX_REFS as usize];
        let mut ref_images = [MinimaxH3RefImage {
            rgb: ptr::null(),
            width: 0,
            height: 0,
        }; MINIMAX_H3_IMAGE_MAX_REFS as usize];
        let ref_count_u = ref_count as usize;
        for i in 0..ref_count_u {
            let input = *(*req).refs.add(i);
            if input.data.is_null() || input.len == 0 {
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    IMAGE_ERROR_BYTES,
                    &format!("reference image {} is empty", i + 1),
                );
                (*out).invalid_input = 1;
                free_decoded_refs(&mut decoded_rgb[..i]);
                return 0;
            }
            let mut why: *const c_char = ptr::null();
            let mut rw: c_int = 0;
            let mut rh: c_int = 0;
            let rgb = image_decode_rgb(
                input.data.cast::<c_void>(),
                input.len,
                &raw mut rw,
                &raw mut rh,
                &raw mut why,
            );
            if rgb.is_null() {
                let reason = c_str_or_fallback(why, "cannot decode image");
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    IMAGE_ERROR_BYTES,
                    &format!("reference image {}: {reason}", i + 1),
                );
                (*out).invalid_input = 1;
                free_decoded_refs(&mut decoded_rgb[..i]);
                return 0;
            }
            decoded_rgb[i] = rgb;
            ref_images[i] = MinimaxH3RefImage {
                rgb,
                width: rw,
                height: rh,
            };
        }

        let mut mask_alpha: *mut u8 = ptr::null_mut();
        if !(*req).mask.data.is_null() {
            let mut why: *const c_char = ptr::null();
            let mut mask_w: c_int = 0;
            let mut mask_h: c_int = 0;
            if ref_count == 0 {
                write_c_error(
                    (*out).error.as_mut_ptr(),
                    IMAGE_ERROR_BYTES,
                    "a mask needs an image to edit",
                );
            } else {
                mask_alpha = image_decode_alpha(
                    (*req).mask.data.cast::<c_void>(),
                    (*req).mask.len,
                    &raw mut mask_w,
                    &raw mut mask_h,
                    &raw mut why,
                );
                if mask_alpha.is_null() {
                    let reason = c_str_or_fallback(why, "cannot decode image");
                    write_c_error(
                        (*out).error.as_mut_ptr(),
                        IMAGE_ERROR_BYTES,
                        &format!("mask: {reason}"),
                    );
                } else if mask_w != ref_images[0].width || mask_h != ref_images[0].height {
                    write_c_error(
                        (*out).error.as_mut_ptr(),
                        IMAGE_ERROR_BYTES,
                        &format!(
                            "the mask is {mask_w}x{mask_h}, but the first image is {}x{}",
                            ref_images[0].width, ref_images[0].height
                        ),
                    );
                } else if !keeps_shape(
                    (*req).width,
                    (*req).height,
                    ref_images[0].width,
                    ref_images[0].height,
                ) {
                    write_c_error(
                        (*out).error.as_mut_ptr(),
                        IMAGE_ERROR_BYTES,
                        &format!(
                            "with a mask, the output must keep the first image's {}x{} shape",
                            ref_images[0].width, ref_images[0].height
                        ),
                    );
                }
            }
            if (*out).error[0] != 0 {
                libc::free(mask_alpha.cast::<c_void>());
                free_decoded_refs(&mut decoded_rgb[..ref_count_u]);
                (*out).invalid_input = 1;
                return 0;
            }
        }

        let mut hooks = MinimaxH3RunHooks {
            yield_wait: wait,
            other_passes: &raw const (*st).other_passes,
            turn_budget: &raw const (*st).turn_budget,
            cancelled,
            prefill_layer: &raw mut (*st).active_prefill_layer,
            prefill_rows_now: &raw mut (*st).active_prefill_rows,
            prefill_rows_total: &raw mut (*st).total_prefill_rows,
            image_step: &raw mut (*st).active_image_step,
            image_steps_total: &raw mut (*st).active_image_steps_total,
            image_steps_completed: &raw mut (*st).total_image_steps,
            on_estimate: None,
            estimate_context: ptr::null_mut(),
        };
        let text_enc = (*st).text_enc;
        let vision_enc = (*st).vision_enc;
        let dit = (*st).dit;
        let vae = (*st).vae;
        if minimax_h3_should_stop(&raw const hooks) != 0
            || text_enc.is_null()
            || dit.is_null()
            || vae.is_null()
        {
            free_decoded_refs(&mut decoded_rgb[..ref_count_u]);
            libc::free(mask_alpha.cast::<c_void>());
            set_runtime_error(out, &raw const hooks);
            return 0;
        }

        let steps = minimax_h3_dit_pdd_steps(dit);
        let partials = (*req).partial_images.min(steps - 1);

        let mut ref_sizes = [MinimaxH3RefSizes::default(); MINIMAX_H3_IMAGE_MAX_REFS as usize];
        let mut ref_tokens = [MinimaxH3RefTokens {
            patches: 0,
            tokens: 0,
        }; MINIMAX_H3_IMAGE_MAX_REFS as usize];
        for i in 0..ref_count_u {
            let sizes = minimax_h3_image_ref_sizes(ref_images[i].width, ref_images[i].height);
            ref_sizes[i] = sizes;
            ref_tokens[i] = sizes.vision;
        }
        let keyed_prompt = if transparent {
            Some(add_key_background((*req).prompt))
        } else {
            None
        };
        let prompt = match keyed_prompt {
            Some(ref s) => s.as_ptr(),
            None => (*req).prompt,
        };
        let planned_seq_len =
            minimax_h3_multimodal_prompt_tokens(text_enc, prompt, ref_tokens.as_ptr(), ref_count);
        let stage_bytes = minimax_h3_image_stage_bytes(
            planned_seq_len,
            ref_sizes.as_ptr(),
            ref_count,
            canvas_w,
            canvas_h,
        );
        let req_mem = minimax_h3_image_plan_request_memory(
            read_weight_bytes(text_enc, vision_enc, dit, vae),
            stage_bytes,
            ref_count,
            c_int::from(partials > 0),
        );
        let work_slot = (*st).work_slot;
        let account = (*work_slot).account;
        let full_resident = (*st).full_resident;
        let staged_base = (*st).required_staged_bytes;
        let mut request_full = full_resident;
        let admission = minimax_h3_image_admit_request(
            account,
            full_resident,
            staged_base,
            canvas_w,
            canvas_h,
            req_mem,
            &raw mut request_full,
            (*out).error.as_mut_ptr(),
            IMAGE_ERROR_BYTES,
        );
        if admission != MinimaxH3Admission::Admitted {
            free_decoded_refs(&mut decoded_rgb[..ref_count_u]);
            libc::free(mask_alpha.cast::<c_void>());
            if minimax_h3_should_stop(&raw const hooks) != 0 {
                set_runtime_error(out, &raw const hooks);
            }
            (*out).invalid_input = c_int::from(admission == MinimaxH3Admission::NeverFits);
            return 0;
        }
        if full_resident != 0 && request_full == 0 {
            pin_core_groups(0);
        }

        let mut text_hidden: Buf = mem::zeroed();
        let mut text_len: c_int = 0;
        let mut text_tags: *mut c_int = ptr::null_mut();
        let mut ref_lat_bufs: Vec<Vec<f32>> = Vec::with_capacity(ref_count_u);
        let mut dit_refs = [MinimaxH3RefLatent {
            latents: ptr::null(),
            h_lat: 0,
            w_lat: 0,
        }; MINIMAX_H3_IMAGE_MAX_REFS as usize];
        let text_slot = weight_group_slot(minimax_h3_text_encoder_weights(text_enc));
        let dit_slot = weight_group_slot(minimax_h3_dit_weights(dit));
        let vae_slot = weight_group_slot(minimax_h3_image_vae_weights(vae));
        let mut ok = true;

        // Stage 1 (prefill): prompt text and reference vision encoding.
        (*st).active_image_stage = ImageStage::Prefill as c_int;
        let prefill_start = monotonic_seconds();
        memory_pin(text_slot, 1);
        if minimax_h3_text_encoder_load(text_enc) == 0 {
            ok = false;
        }
        if ok && ref_count > 0 {
            pin_edit_groups(1);
            if minimax_h3_vision_encoder_load(vision_enc) == 0
                || minimax_h3_image_vae_load_encoder(vae) == 0
            {
                ok = false;
            }
        }
        if ok {
            let refs_ptr = if ref_count > 0 {
                ref_images.as_ptr()
            } else {
                ptr::null()
            };
            ok = minimax_h3_encode_multimodal_prompt(
                text_enc,
                vision_enc,
                prompt,
                refs_ptr,
                ref_count,
                work_slot,
                &raw mut text_hidden,
                &raw mut text_len,
                &raw mut text_tags,
                &raw const hooks,
            ) != 0;
            if ok && text_len != planned_seq_len {
                die_msg(&format!(
                    "MiniMax-H3-Image: the prompt has {text_len} tokens, but its memory plan \
                     counted {planned_seq_len}"
                ));
            }
        }
        let prefill_s = monotonic_seconds() - prefill_start;

        let mut gen_start = 0.0;
        if ok {
            (*st).active_image_stage = ImageStage::Generating as c_int;
            gen_start = monotonic_seconds();
        }

        for i in 0..ref_count_u {
            if !ok {
                break;
            }
            let mut vw: c_int = 0;
            let mut vh: c_int = 0;
            minimax_h3_vae_ref_size(
                ref_images[i].width,
                ref_images[i].height,
                &raw mut vw,
                &raw mut vh,
            );
            let mut resized: *mut u8 = ptr::null_mut();
            let vae_src = if vw != ref_images[i].width || vh != ref_images[i].height {
                resized = image_resize_rgb_lanczos(
                    ref_images[i].rgb,
                    ref_images[i].width,
                    ref_images[i].height,
                    vw,
                    vh,
                );
                resized.cast_const()
            } else {
                ref_images[i].rgb
            };
            let rh_lat = vh / MINIMAX_H3_VAE_SPATIAL_RATIO;
            let rw_lat = vw / MINIMAX_H3_VAE_SPATIAL_RATIO;
            let floats =
                (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * (rh_lat as usize) * (rw_lat as usize);
            let mut buf = vec![0.0f32; floats];
            ok = minimax_h3_image_vae_encode(
                vae,
                vae_src,
                vw,
                vh,
                buf.as_mut_ptr(),
                &raw const hooks,
            ) != 0;
            libc::free(resized.cast::<c_void>());
            dit_refs[i] = MinimaxH3RefLatent {
                latents: buf.as_ptr(),
                h_lat: rh_lat,
                w_lat: rw_lat,
            };
            ref_lat_bufs.push(buf);
        }

        // Preserve the first image's RGB pixels when a mask blends them back after decoding.
        let mut original: *mut u8 = ptr::null_mut();
        if !mask_alpha.is_null() {
            original = decoded_rgb[0];
            decoded_rgb[0] = ptr::null_mut();
        }
        free_decoded_refs(&mut decoded_rgb[..ref_count_u]);
        pin_edit_groups(0);
        if request_full == 0 {
            memory_pin(text_slot, 0);
        }

        let plan = OutputPlan {
            width: (*req).width,
            height: (*req).height,
            format,
            quality: (*req).quality,
            transparent,
            original: original.cast_const(),
            mask: mask_alpha.cast_const(),
            source_w: ref_images[0].width,
            source_h: ref_images[0].height,
        };

        // Stage 2: 6-step PDD DiT sampling.
        let h_lat = canvas_h / MINIMAX_H3_VAE_SPATIAL_RATIO;
        let w_lat = canvas_w / MINIMAX_H3_VAE_SPATIAL_RATIO;
        if ok {
            memory_pin(dit_slot, 1);
            ok = minimax_h3_dit_load(dit) != 0;
        }
        let mut partial_canvas: Vec<u8> = Vec::new();
        let mut partial_run = PartialRun {
            req,
            plan: &raw const plan,
            vae,
            hooks: &raw const hooks,
            canvas_w,
            canvas_h,
            h_lat,
            w_lat,
            steps,
            partials,
            passed: 0,
            sent: 0,
            canvas: ptr::null_mut(),
        };
        if ok && partials > 0 {
            memory_pin(vae_slot, 1);
            ok = minimax_h3_image_vae_load(vae) != 0;
            if ok {
                let bytes =
                    (canvas_w as usize) * (canvas_h as usize) * (MINIMAX_H3_RGB_CHANNELS as usize);
                partial_canvas = vec![0u8; bytes];
                partial_run.canvas = partial_canvas.as_mut_ptr();
                hooks.on_estimate = Some(send_partial_image);
                hooks.estimate_context = (&raw mut partial_run).cast::<c_void>();
            }
        }
        let mut out_lat: Vec<f32> = Vec::new();
        if ok {
            let lat_floats =
                (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * (h_lat as usize) * (w_lat as usize);
            out_lat = vec![0.0f32; lat_floats];
            let dit_refs_ptr = if ref_count > 0 {
                dit_refs.as_ptr()
            } else {
                ptr::null()
            };
            ok = minimax_h3_dit_sample(
                dit,
                &raw const text_hidden,
                text_len,
                text_tags,
                dit_refs_ptr,
                ref_count,
                h_lat,
                w_lat,
                (*req).seed,
                out_lat.as_mut_ptr(),
                &raw const hooks,
            ) != 0;
        }
        hooks.on_estimate = None;
        hooks.estimate_context = ptr::null_mut();
        drop(partial_canvas);
        if request_full == 0 {
            memory_pin(dit_slot, 0);
        }

        gpu_free(&raw mut text_hidden);
        libc::free(text_tags.cast::<c_void>());
        drop(ref_lat_bufs);

        // Stage 3: FP16 2D ViT VAE decode.
        if ok {
            memory_pin(vae_slot, 1);
            ok = minimax_h3_image_vae_load(vae) != 0;
        }
        let mut canvas_rgb: Vec<u8> = Vec::new();
        if ok {
            let bytes =
                (canvas_w as usize) * (canvas_h as usize) * (MINIMAX_H3_RGB_CHANNELS as usize);
            canvas_rgb = vec![0u8; bytes];
            ok = minimax_h3_image_vae_decode(
                vae,
                out_lat.as_ptr(),
                h_lat,
                w_lat,
                canvas_rgb.as_mut_ptr(),
                &raw const hooks,
            ) != 0;
        }
        if request_full == 0 {
            memory_pin(vae_slot, 0);
        }
        drop(out_lat);

        let base_min = if (*st).full_resident != 0 && minimax_h3_image_is_loaded() != 0 {
            (*st).required_full_bytes
        } else {
            (*st).required_staged_bytes
        };
        restore_base_minimum(account, base_min, (*st).required_staged_bytes);

        if !ok {
            if gen_start > 0.0 {
                (*st).total_image_seconds += monotonic_seconds() - gen_start;
            }
            clear_active_progress();
            libc::free(original.cast::<c_void>());
            libc::free(mask_alpha.cast::<c_void>());
            set_runtime_error(out, &raw const hooks);
            return 0;
        }

        (*out).data = encode_output_async(
            canvas_rgb.as_ptr(),
            canvas_w,
            canvas_h,
            &raw const plan,
            &raw mut (*out).len,
            (*out).error.as_mut_ptr(),
            IMAGE_ERROR_BYTES,
        );
        drop(canvas_rgb);
        libc::free(original.cast::<c_void>());
        libc::free(mask_alpha.cast::<c_void>());
        drop(keyed_prompt);

        let gen_s = monotonic_seconds() - gen_start;
        (*st).total_image_seconds += gen_s;
        clear_active_progress();
        if (*out).data.is_null() {
            return 0;
        }
        (*out).prompt_tokens = text_len;
        (*out).prefill_seconds = prefill_s;
        (*out).image_seconds = gen_s;
        (*st).generated_images += 1;
        1
    }
}

/// Writes MiniMax-H3-Image's input and output limits into `out`.
unsafe extern "C" fn minimax_h3_image_read_limits(out: *mut ImageLimits) {
    // SAFETY: Caller supplies a writable `ImageLimits` pointer.
    unsafe {
        *out = ImageLimits {
            max_prompt_tokens: MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
            max_dim: MINIMAX_H3_IMAGE_MAX_DIM,
            default_width: MINIMAX_H3_IMAGE_DEFAULT_SIDE,
            default_height: MINIMAX_H3_IMAGE_DEFAULT_SIDE,
            min_generation_area: MINIMAX_H3_IMAGE_MIN_AREA,
            max_generation_area: MINIMAX_H3_IMAGE_MAX_AREA,
            default_generation_area: MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA,
            max_canvas_area: MINIMAX_H3_IMAGE_MAX_CANVAS_AREA,
            max_request_pixels: MINIMAX_H3_IMAGE_MAX_REQUEST_PIXELS,
            max_images_per_request: MINIMAX_H3_IMAGE_MAX_IMAGES,
            max_references: MINIMAX_H3_IMAGE_MAX_REFS,
            min_quality: IMAGE_QUALITY_MIN,
            max_quality: IMAGE_QUALITY_MAX,
            default_quality: MINIMAX_H3_IMAGE_DEFAULT_QUALITY,
            inference_steps: MINIMAX_H3_IMAGE_STEPS,
            guidance_scale: MINIMAX_H3_IMAGE_GUIDANCE_SCALE,
        };
    }
}

/// Allocates a cooperative engine pass with stack space for image generation.
unsafe extern "C" fn minimax_h3_image_pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    // SAFETY: Forwarded directly to `pass_new`.
    unsafe { pass_new(body, argument, PASS_STACK_BYTES) }
}

/// Starts a cooperative image pass (no per-pass bindings required).
unsafe extern "C" fn minimax_h3_image_pass_begin() {}

/// Ends a cooperative image pass (no per-pass bindings to release).
unsafe extern "C" fn minimax_h3_image_pass_end() {}

/// Records how many other active GPU passes contend with the image pass.
unsafe extern "C" fn minimax_h3_image_set_other_passes(passes: c_int) {
    // SAFETY: Updated by the single-threaded cooperative pass scheduler.
    unsafe { ptr::write(&raw mut STATE.other_passes, passes) };
}

/// Records the remaining measured turn budget in seconds while contending.
unsafe extern "C" fn minimax_h3_image_set_turn_budget(seconds: c_double) {
    // SAFETY: Updated by the single-threaded cooperative pass scheduler.
    unsafe { ptr::write(&raw mut STATE.turn_budget, seconds) };
}

/// Checkpoint `_class_name` and `model_type` identifiers handled by MiniMax-H3-Image.
static MINIMAX_H3_IMAGE_TYPES: ModelTypeList = ModelTypeList([
    c"MiniMaxH3ImagePipeline".as_ptr(),
    c"minimax_h3_image".as_ptr(),
    ptr::null(),
]);

/// `ModelOps` table registering MiniMax-H3-Image with the engine.
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static minimax_h3_image_ops: ModelOps = ModelOps {
    family: c"MiniMax-H3-Image".as_ptr(),
    model_types: (&raw const MINIMAX_H3_IMAGE_TYPES).cast::<*const c_char>(),
    media_token: ptr::null(),
    max_drafts: 0,
    load: Some(minimax_h3_image_load),
    dense_weight_slot: Some(minimax_h3_image_weight_slot),
    is_loaded: Some(minimax_h3_image_is_loaded),
    set_request_running: Some(minimax_h3_image_set_request_running),
    read_counters: Some(minimax_h3_image_read_counters),
    expert_store_bytes: None,
    read_last_plan: None,
    vocab_size: Some(minimax_h3_image_vocab_size),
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
    generate_image: Some(minimax_h3_image_generate),
    read_image_limits: Some(minimax_h3_image_read_limits),
    fit_image_size: Some(minimax_h3_image_fit_size),
    generate_video: None,
    read_video_limits: None,
    propose_drafts: None,
    verify: None,
    accept: None,
    set_history: None,
    run_idle_work: Some(minimax_h3_image_run_idle_work),
    print_report: None,
    prepare_media: None,
    encode_media: None,
    set_prefill_media: None,
    can_align_audio: None,
    align_audio: None,
    read_routes: None,
    render_chat_turn: None,
    run_bench: None,
    pass_new: Some(minimax_h3_image_pass_new),
    pass_begin: Some(minimax_h3_image_pass_begin),
    pass_end: Some(minimax_h3_image_pass_end),
    set_other_passes: Some(minimax_h3_image_set_other_passes),
    set_turn_budget: Some(minimax_h3_image_set_turn_budget),
    pass_release: None,
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::MaybeUninit;
    use std::sync::Mutex;

    use crate::engine::runtime::{EremiteImageLimits, eremite_image_model_limits};
    use crate::memory::{memory_account_init, memory_free, memory_new, memory_set_limit};
    use crate::model::abi::ImageInput;
    use crate::model::minimax_h3::quant::minimax_h3_fill_gaussian;
    use crate::model::minimax_h3::text_encoder::MINIMAX_H3_TEXT_DEEPSTACK_LAYERS;
    use crate::model::minimax_h3::vision_encoder::minimax_h3_vision_encoder_workspace_bytes;

    /// Serializes tests that exercise the singleton `minimax_h3_image_ops` callbacks.
    static IMAGE_STATE_LOCK: Mutex<()> = Mutex::new(());

    /// Sample count used to verify the Gaussian RNG mean and standard deviation.
    const RNG_SAMPLES: usize = 4096;

    /// Reference width in pixels for mask and option validation tests.
    const REF_W: c_int = 64;

    /// Reference height in pixels for mask and option validation tests.
    const REF_H: c_int = 48;

    /// Extracts a UTF-8 view from a NUL-terminated error buffer.
    fn err_text(buf: &[c_char]) -> String {
        // SAFETY: Production code and zero-initialization always keep `buf` NUL-terminated.
        unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
    }

    /// Verifies canvas planning, scaling, aspect-ratio checks, and size fitting.
    #[test]
    fn canvas_planning_and_fit_size() {
        let mut cw: c_int = 0;
        let mut ch: c_int = 0;
        let mut err = [0 as c_char; IMAGE_ERROR_BYTES];

        // SAFETY: All output pointers and `err` are valid stack allocations.
        unsafe {
            assert_eq!(
                minimax_h3_image_plan_canvas(
                    512,
                    512,
                    0,
                    &raw mut cw,
                    &raw mut ch,
                    err.as_mut_ptr(),
                    err.len()
                ),
                1
            );
            assert_eq!((cw, ch), (2048, 2048));

            assert_eq!(
                minimax_h3_image_plan_canvas(
                    1000,
                    500,
                    0,
                    &raw mut cw,
                    &raw mut ch,
                    err.as_mut_ptr(),
                    err.len()
                ),
                1
            );
            assert_eq!(cw % 32, 0);
            assert_eq!(ch % 32, 0);
            assert!(i64::from(cw) * i64::from(ch) >= i64::from(MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA));
            assert!((f64::from(cw) / f64::from(ch) - 2.0).abs() < 0.05);

            for &(w, h) in &[(4096, 4096), (4736, 3552), (6272, 2688)] {
                assert_eq!(
                    minimax_h3_image_plan_canvas(
                        w,
                        h,
                        0,
                        &raw mut cw,
                        &raw mut ch,
                        err.as_mut_ptr(),
                        err.len()
                    ),
                    1
                );
                assert_eq!((cw, ch), (w, h));
            }

            for &(w, h, ew, eh) in &[
                (512, 512, 512, 512),
                (500, 500, 512, 512),
                (32, 32, 32, 32),
                (16, 16, 32, 32),
            ] {
                assert_eq!(
                    minimax_h3_image_plan_canvas(
                        w,
                        h,
                        1024,
                        &raw mut cw,
                        &raw mut ch,
                        err.as_mut_ptr(),
                        err.len()
                    ),
                    1
                );
                assert_eq!((cw, ch), (ew, eh));
            }

            for &(w, h, area) in &[
                (0, 512, 1024),
                (512, -1, 1024),
                (9000, 512, 1024),
                (512, 512, 512),
                (512, 512, 20_000_000),
                (1, 8192, 0),
                (6000, 6000, 1024),
            ] {
                err[0] = 0;
                assert_eq!(
                    minimax_h3_image_plan_canvas(
                        w,
                        h,
                        area,
                        &raw mut cw,
                        &raw mut ch,
                        err.as_mut_ptr(),
                        err.len()
                    ),
                    0
                );
                assert_ne!(err[0], 0);
            }

            let mut fit_w: c_int = 0;
            let mut fit_h: c_int = 0;
            assert_eq!(
                minimax_h3_image_fit_size(
                    1024,
                    1024,
                    &raw mut fit_w,
                    &raw mut fit_h,
                    err.as_mut_ptr(),
                    err.len()
                ),
                1
            );
            assert_eq!((fit_w, fit_h), (1024, 1024));

            assert_eq!(
                minimax_h3_image_fit_size(
                    8000,
                    6000,
                    &raw mut fit_w,
                    &raw mut fit_h,
                    err.as_mut_ptr(),
                    err.len()
                ),
                1
            );
            assert!(i64::from(fit_w) * i64::from(fit_h) <= MINIMAX_H3_IMAGE_MAX_CANVAS_AREA);
            assert!((f64::from(fit_w) / f64::from(fit_h) - 8000.0 / 6000.0).abs() < 0.01);
            assert_eq!(
                minimax_h3_image_plan_canvas(
                    fit_w,
                    fit_h,
                    0,
                    &raw mut cw,
                    &raw mut ch,
                    err.as_mut_ptr(),
                    err.len()
                ),
                1
            );

            assert_eq!(
                minimax_h3_image_fit_size(
                    12_000,
                    4000,
                    &raw mut fit_w,
                    &raw mut fit_h,
                    err.as_mut_ptr(),
                    err.len()
                ),
                1
            );
            assert!(fit_w <= MINIMAX_H3_IMAGE_MAX_DIM);
            assert!((f64::from(fit_w) / f64::from(fit_h) - 3.0).abs() < 0.01);

            err[0] = 0;
            assert_eq!(
                minimax_h3_image_fit_size(
                    100,
                    8000,
                    &raw mut fit_w,
                    &raw mut fit_h,
                    err.as_mut_ptr(),
                    err.len()
                ),
                0
            );
            assert_eq!((fit_w, fit_h), (0, 0));
            assert!(err_text(&err).contains("100x8000"));
        }
    }

    /// Verifies cancellation hooks, exported model limits, workspace monotonicity, and Gaussian RNG.
    #[test]
    fn hooks_limits_workspaces_and_rng() {
        let cancelled = AtomicI32::new(0);
        let hooks = MinimaxH3RunHooks {
            cancelled: &raw const cancelled,
            ..MinimaxH3RunHooks::default()
        };
        // SAFETY: `hooks` points to a live stack `AtomicI32`; output structs are zero-initialized.
        unsafe {
            assert_eq!(minimax_h3_should_stop(ptr::null()), 0);
            assert_eq!(minimax_h3_should_stop(&raw const hooks), 0);
            cancelled.store(1, Ordering::Release);
            assert_ne!(minimax_h3_should_stop(&raw const hooks), 0);

            let mut api_lim: EremiteImageLimits = mem::zeroed();
            assert_eq!(eremite_image_model_limits(ptr::null(), &raw mut api_lim), 0);

            let mut lim = ImageLimits::default();
            minimax_h3_image_ops.read_image_limits.unwrap()(&raw mut lim);
            assert_eq!(lim.max_prompt_tokens, MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS);
            assert_eq!(lim.max_dim, MINIMAX_H3_IMAGE_MAX_DIM);
            assert_eq!(lim.default_width, MINIMAX_H3_IMAGE_DEFAULT_SIDE);
            assert_eq!(lim.default_height, MINIMAX_H3_IMAGE_DEFAULT_SIDE);
            assert_eq!(lim.min_generation_area, MINIMAX_H3_IMAGE_MIN_AREA);
            assert_eq!(lim.max_generation_area, MINIMAX_H3_IMAGE_MAX_AREA);
            assert_eq!(
                lim.default_generation_area,
                MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA
            );
            assert_eq!(lim.max_canvas_area, MINIMAX_H3_IMAGE_MAX_CANVAS_AREA);
            assert_eq!(lim.max_request_pixels, MINIMAX_H3_IMAGE_MAX_REQUEST_PIXELS);
            assert_eq!(lim.max_images_per_request, MINIMAX_H3_IMAGE_MAX_IMAGES);
            assert_eq!(lim.max_references, MINIMAX_H3_IMAGE_MAX_REFS);
            assert_eq!(lim.min_quality, IMAGE_QUALITY_MIN);
            assert_eq!(lim.max_quality, IMAGE_QUALITY_MAX);
            assert_eq!(lim.default_quality, MINIMAX_H3_IMAGE_DEFAULT_QUALITY);
            assert_eq!(lim.inference_steps, MINIMAX_H3_IMAGE_STEPS);
            assert_eq!(
                lim.guidance_scale.to_bits(),
                MINIMAX_H3_IMAGE_GUIDANCE_SCALE.to_bits()
            );

            let dit_small = minimax_h3_dit_workspace_bytes(64, 0, 256);
            let dit_default = minimax_h3_dit_workspace_bytes(
                64,
                0,
                MINIMAX_H3_IMAGE_DEFAULT_MIN_AREA
                    / (MINIMAX_H3_IMAGE_PATCH_PX * MINIMAX_H3_IMAGE_PATCH_PX),
            );
            let text_small = minimax_h3_text_encoder_workspace_bytes(64, 0);
            let text_max =
                minimax_h3_text_encoder_workspace_bytes(MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS, 0);
            let vae_tile = minimax_h3_image_vae_workspace_bytes();
            assert!(dit_small > 0 && dit_default > dit_small);
            assert!(text_small > 0 && text_max > text_small);
            assert!(vae_tile > 0);

            let mut g1 = vec![0.0f32; RNG_SAMPLES];
            let mut g2 = vec![0.0f32; RNG_SAMPLES];
            let mut g3 = vec![0.0f32; RNG_SAMPLES];
            minimax_h3_fill_gaussian(g1.as_mut_ptr(), RNG_SAMPLES, 42);
            minimax_h3_fill_gaussian(g2.as_mut_ptr(), RNG_SAMPLES, 42);
            minimax_h3_fill_gaussian(g3.as_mut_ptr(), RNG_SAMPLES, 43);
            assert_eq!(g1, g2);
            assert_ne!(g1, g3);
            let sum: f64 = g1.iter().map(|&v| f64::from(v)).sum();
            let sq: f64 = g1.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let mean = sum / (RNG_SAMPLES as f64);
            let std = (sq / (RNG_SAMPLES as f64) - mean * mean).sqrt();
            assert!(mean.abs() < 0.1);
            assert!((std - 1.0).abs() < 0.1);
        }
    }

    /// Verifies memory planning, partial image steps, edit stage accounting, and admission states.
    #[test]
    fn memory_planning_partial_steps_and_admission() {
        let w = MinimaxH3WeightBytes {
            text: 18u64 << 30,
            vision: 1u64 << 30,
            dit: 15u64 << 30,
            vae: 2u64 << 30,
            vae_encoder: 1u64 << 30,
        };
        // SAFETY: All pointers passed to stage sizing and memory admission helpers are valid.
        unsafe {
            let default_stages = minimax_h3_image_stage_bytes(64, ptr::null(), 0, 2048, 2048);
            let mem_default = minimax_h3_image_plan_request_memory(w, default_stages, 0, 0);
            let huge_stages = minimax_h3_image_stage_bytes(64, ptr::null(), 0, 4896, 4896);
            let mem_huge = minimax_h3_image_plan_request_memory(w, huge_stages, 0, 0);
            let dit_delta = minimax_h3_dit_workspace_bytes(64, 0, 153 * 153)
                - minimax_h3_dit_workspace_bytes(64, 0, 64 * 64);
            assert_eq!(mem_huge.full_bytes, mem_default.full_bytes + dit_delta);
            assert!(mem_huge.staged_bytes > mem_default.staged_bytes);
            assert!(mem_huge.full_bytes > mem_huge.staged_bytes);

            let mem_partial = minimax_h3_image_plan_request_memory(w, default_stages, 0, 1);
            let core = w.text + w.dit + w.vae;
            let full_partial = core + default_stages.sample + default_stages.decode;
            let staged_partial = w.dit + w.vae + default_stages.sample + default_stages.decode;
            assert_eq!(
                mem_partial.full_bytes,
                full_partial.max(mem_default.full_bytes)
            );
            assert_eq!(
                mem_partial.staged_bytes,
                staged_partial.max(mem_default.staged_bytes)
            );
            assert!(mem_partial.staged_bytes > mem_default.staged_bytes);

            let steps = 6;
            assert_eq!(minimax_h3_image_partial_step(0, 1, steps), 3);
            assert_eq!(minimax_h3_image_partial_step(0, 2, steps), 2);
            assert_eq!(minimax_h3_image_partial_step(1, 2, steps), 4);
            assert_eq!(minimax_h3_image_partial_step(0, 3, steps), 1);
            assert_eq!(minimax_h3_image_partial_step(1, 3, steps), 3);
            assert_eq!(minimax_h3_image_partial_step(2, 3, steps), 4);
            assert_eq!(minimax_h3_image_partial_step(4, 5, steps), 5);

            let ref_sz = minimax_h3_image_ref_sizes(1024, 1024);
            let edit_seq_len = 64 + ref_sz.vision.tokens;
            let edit = minimax_h3_image_stage_bytes(edit_seq_len, &raw const ref_sz, 1, 2048, 2048);
            let row = (MINIMAX_H3_TEXT_DIM as u64) * (size_of::<f32>() as u64);
            let image_outputs =
                (1 + MINIMAX_H3_TEXT_DEEPSTACK_LAYERS) as u64 * (ref_sz.vision.tokens as u64) * row;
            let prompt_buffers = 2 * (edit_seq_len as u64) * row
                + (MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as u64) * (ref_sz.vision.tokens as u64) * row;
            assert_eq!(ref_sz.vision.patches, 4096);
            assert_eq!(ref_sz.vision.tokens, 1024);
            assert_eq!(ref_sz.vae_width, 1024);
            assert_eq!(ref_sz.vae_height, 1024);
            assert!(
                edit.encode
                    >= minimax_h3_vision_encoder_workspace_bytes(ref_sz.vision.patches)
                        + image_outputs
            );
            assert!(
                edit.encode
                    >= minimax_h3_text_encoder_workspace_bytes(edit_seq_len, ref_sz.vision.tokens)
                        + prompt_buffers
            );
            assert!(
                edit.encode
                    >= minimax_h3_image_vae_encoder_workspace_bytes(
                        ref_sz.vae_width,
                        ref_sz.vae_height
                    ) + (edit_seq_len as u64) * row
            );

            let mem = memory_new();
            let mut acct: MemoryAccount = mem::zeroed();
            memory_account_init(mem, &raw mut acct, c"minimax-h3-test".as_ptr(), 0);
            let mut use_full: c_int = -1;
            let mut err = [0 as c_char; IMAGE_ERROR_BYTES];

            memory_set_limit(mem, 50u64 << 30);
            assert_eq!(
                minimax_h3_image_admit_request(
                    &raw mut acct,
                    1,
                    mem_default.staged_bytes,
                    4896,
                    4896,
                    mem_huge,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_ADMITTED
            );
            assert_eq!(use_full, 1);
            assert_eq!(acct.minimum, mem_huge.full_bytes);

            let _ = memory_set_minimum(
                &raw mut acct,
                mem_default.full_bytes,
                MemoryAdmission::Required,
            );
            memory_set_limit(mem, 40u64 << 30);
            assert_eq!(
                minimax_h3_image_admit_request(
                    &raw mut acct,
                    1,
                    mem_default.staged_bytes,
                    4896,
                    4896,
                    mem_huge,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_ADMITTED
            );
            assert_eq!(use_full, 0);
            assert_eq!(acct.minimum, mem_huge.staged_bytes);

            let _ = memory_set_minimum(
                &raw mut acct,
                mem_default.staged_bytes,
                MemoryAdmission::Required,
            );
            memory_set_limit(mem, mem_huge.staged_bytes - (1u64 << 30));
            let min_before = acct.minimum;
            err[0] = 0;
            assert_eq!(
                minimax_h3_image_admit_request(
                    &raw mut acct,
                    0,
                    mem_default.staged_bytes,
                    4896,
                    4896,
                    mem_huge,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_NEVER_FITS
            );
            assert_eq!(acct.minimum, min_before);
            let never_msg = err_text(&err);
            assert!(never_msg.contains("4896x4896") && never_msg.contains("more than"));

            let mut other: MemoryAccount = mem::zeroed();
            memory_account_init(mem, &raw mut other, c"other-model".as_ptr(), 0);
            let shared_limit = 40u64 << 30;
            let other_hold = shared_limit - (mem_huge.staged_bytes - (1u64 << 30));
            memory_set_limit(mem, shared_limit);
            assert_ne!(
                memory_set_minimum(&raw mut other, other_hold, MemoryAdmission::Required),
                0
            );
            err[0] = 0;
            assert_eq!(
                minimax_h3_image_admit_request(
                    &raw mut acct,
                    0,
                    mem_default.staged_bytes,
                    4896,
                    4896,
                    mem_huge,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_NOT_NOW
            );
            assert_eq!(acct.minimum, min_before);
            assert!(err_text(&err).contains("now"));
            let _ = memory_set_minimum(&raw mut other, 0, MemoryAdmission::Required);

            memory_set_limit(mem, 50u64 << 30);
            let staged_base = mem_default.staged_bytes + (1u64 << 30);
            let _ = memory_set_minimum(&raw mut acct, staged_base, MemoryAdmission::Required);
            err[0] = 0;
            assert_eq!(
                minimax_h3_image_admit_request(
                    &raw mut acct,
                    0,
                    staged_base,
                    2048,
                    2048,
                    mem_default,
                    &raw mut use_full,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                MINIMAX_H3_ADMITTED
            );
            assert_eq!(use_full, 0);
            assert_eq!(acct.minimum, staged_base);

            memory_free(mem);
        }
    }

    /// Verifies mask, background, and partial-image request checks before GPU weights load.
    #[test]
    fn request_validation_without_weights() {
        let _guard = IMAGE_STATE_LOCK.lock().unwrap();
        let rw = REF_W as usize;
        let rh = REF_H as usize;
        let mut ref_rgb = vec![0u8; rw * rh * 3];
        let mut mask_rgba = vec![0u8; rw * rh * 4];
        for y in 0..rh {
            for x in 0..rw {
                let idx = y * rw + x;
                ref_rgb[idx * 3] = (3 * x) as u8;
                mask_rgba[idx * 4 + 3] = if y < rh / 2 { 0 } else { 255 };
            }
        }
        let gen_fn = minimax_h3_image_ops.generate_image.unwrap();

        // SAFETY: Encodes temporary PNGs on the C heap, tests raw request validation, and frees all.
        unsafe {
            let mut ref_len: usize = 0;
            let mut mask_len: usize = 0;
            let mut flat_len: usize = 0;
            let mut small_len: usize = 0;
            let mut enc_err: *const c_char = ptr::null();
            let ref_png = image_encode_png(
                ref_rgb.as_ptr(),
                REF_W,
                REF_H,
                &raw mut ref_len,
                &raw mut enc_err,
            );
            let mask_png = image_encode_png_rgba(
                mask_rgba.as_ptr(),
                REF_W,
                REF_H,
                &raw mut mask_len,
                &raw mut enc_err,
            );
            let flat_png = image_encode_png(
                ref_rgb.as_ptr(),
                REF_W,
                REF_H,
                &raw mut flat_len,
                &raw mut enc_err,
            );
            let small_png = image_encode_png_rgba(
                mask_rgba.as_ptr(),
                REF_W / 2,
                REF_H / 2,
                &raw mut small_len,
                &raw mut enc_err,
            );
            assert!(!ref_png.is_null() && !mask_png.is_null());
            assert!(!flat_png.is_null() && !small_png.is_null());

            let ref_input = ImageInput {
                data: ref_png,
                len: ref_len,
            };
            let mask_cases = [
                (
                    ImageInput {
                        data: mask_png,
                        len: mask_len,
                    },
                    0,
                    REF_W,
                    REF_H,
                    "a mask needs an image",
                ),
                (
                    ImageInput {
                        data: flat_png,
                        len: flat_len,
                    },
                    1,
                    REF_W,
                    REF_H,
                    "no alpha channel",
                ),
                (
                    ImageInput {
                        data: small_png,
                        len: small_len,
                    },
                    1,
                    REF_W,
                    REF_H,
                    "the mask is 32x24",
                ),
                (
                    ImageInput {
                        data: mask_png,
                        len: mask_len,
                    },
                    1,
                    REF_W,
                    REF_W,
                    "keep the first image's 64x48",
                ),
            ];
            for (mask, ref_count, width, height, expected) in mask_cases {
                let req = ImageRequest {
                    prompt: c"edit".as_ptr(),
                    width,
                    height,
                    min_generation_area: 0,
                    format: ImageFormat::Png,
                    quality: 0,
                    background: ImageBackground::Auto,
                    seed: 0,
                    refs: &raw const ref_input,
                    ref_count,
                    mask,
                    partial_images: 0,
                    on_partial_image: None,
                    partial_image_context: ptr::null_mut(),
                };
                let mut res: ImageResult = mem::zeroed();
                assert_eq!(
                    gen_fn(&raw const req, ptr::null(), ptr::null(), &raw mut res),
                    0
                );
                assert_ne!(res.invalid_input, 0);
                assert!(err_text(&res.error).contains(expected));
            }

            let fitting = ImageRequest {
                prompt: c"edit".as_ptr(),
                width: REF_W,
                height: REF_H,
                min_generation_area: 0,
                format: ImageFormat::Png,
                quality: 0,
                background: ImageBackground::Auto,
                seed: 0,
                refs: &raw const ref_input,
                ref_count: 1,
                mask: ImageInput {
                    data: mask_png,
                    len: mask_len,
                },
                partial_images: 0,
                on_partial_image: None,
                partial_image_context: ptr::null_mut(),
            };
            let mut unloaded: ImageResult = mem::zeroed();
            assert_eq!(
                gen_fn(
                    &raw const fitting,
                    ptr::null(),
                    ptr::null(),
                    &raw mut unloaded
                ),
                0
            );
            assert_eq!(unloaded.invalid_input, 0);

            libc::free(ref_png.cast::<c_void>());
            libc::free(mask_png.cast::<c_void>());
            libc::free(flat_png.cast::<c_void>());
            libc::free(small_png.cast::<c_void>());

            let keyed_jpeg = ImageRequest {
                prompt: c"a cat".as_ptr(),
                width: REF_W,
                height: REF_H,
                min_generation_area: 0,
                format: ImageFormat::Jpeg,
                quality: IMAGE_QUALITY_MAX,
                background: ImageBackground::Transparent,
                seed: 0,
                refs: ptr::null(),
                ref_count: 0,
                mask: ImageInput {
                    data: ptr::null(),
                    len: 0,
                },
                partial_images: 0,
                on_partial_image: None,
                partial_image_context: ptr::null_mut(),
            };
            let mut keyed_res: ImageResult = mem::zeroed();
            assert_eq!(
                gen_fn(
                    &raw const keyed_jpeg,
                    ptr::null(),
                    ptr::null(),
                    &raw mut keyed_res
                ),
                0
            );
            assert_ne!(keyed_res.invalid_input, 0);
            assert!(err_text(&keyed_res.error).contains("png or webp"));

            // Write an out-of-range background discriminant inside `MaybeUninit` without
            // materializing an invalid Rust enum value.
            let mut odd_raw = MaybeUninit::<ImageRequest>::zeroed();
            let odd_ptr = odd_raw.as_mut_ptr();
            (*odd_ptr).prompt = c"a cat".as_ptr();
            (*odd_ptr).width = REF_W;
            (*odd_ptr).height = REF_H;
            (*odd_ptr).format = ImageFormat::Png;
            (*odd_ptr).quality = IMAGE_QUALITY_MAX;
            (&raw mut (*odd_ptr).background)
                .cast::<c_int>()
                .write((ImageBackground::Transparent as c_int) + 1);
            let mut odd_res: ImageResult = mem::zeroed();
            assert_eq!(
                gen_fn(
                    odd_ptr.cast_const(),
                    ptr::null(),
                    ptr::null(),
                    &raw mut odd_res
                ),
                0
            );
            assert_ne!(odd_res.invalid_input, 0);

            let negative_partials = ImageRequest {
                format: ImageFormat::Png,
                background: ImageBackground::Auto,
                partial_images: -1,
                ..keyed_jpeg
            };
            let mut neg_res: ImageResult = mem::zeroed();
            assert_eq!(
                gen_fn(
                    &raw const negative_partials,
                    ptr::null(),
                    ptr::null(),
                    &raw mut neg_res
                ),
                0
            );
            assert_ne!(neg_res.invalid_input, 0);

            let unreceived_partials = ImageRequest {
                partial_images: 2,
                ..negative_partials
            };
            let mut unrec_res: ImageResult = mem::zeroed();
            assert_eq!(
                gen_fn(
                    &raw const unreceived_partials,
                    ptr::null(),
                    ptr::null(),
                    &raw mut unrec_res
                ),
                0
            );
            assert_ne!(unrec_res.invalid_input, 0);
            assert!(err_text(&unrec_res.error).contains("receiver"));
        }
    }
}
