//! Public inference runtime interface for loading, running, and inspecting models.
//!
//! Manages process initialization, shutdown flags, logging, model registration
//! and on-demand loading, attention states, snapshots, saved state files,
//! cooperative multi-stream pass scheduling with balanced multi-model turn
//! sharing, sampling, context-copy lookup, media encoding, audio word
//! alignment, runtime statistics, and tokenizers.

use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicI32, AtomicPtr, Ordering};
use std::ffi::CString;

use crate::base::{
    die_hook, die_msg, log_hook, monotonic_seconds, say_msg, shutdown_request, shutdown_requested,
    shutdown_requests, shutdown_watch, xmalloc,
};
use crate::bytes::MAX_DRAFT_CEILING;
use crate::engine::draft_choice::DraftChoice;
use crate::engine::expert_store::{
    EXPERT_STORE_RESERVE_GIB_MAX, EXPERT_STORE_RESERVE_GIB_MIN, ExpertStoreCounts, MemorySettings,
    expert_store_read_times, expert_store_set_memory, expert_store_wait_for_all_reads,
};
use crate::engine::lookup::{
    ContextLookup, context_lookup_append, context_lookup_free, context_lookup_new,
    context_lookup_propose,
};
use crate::engine::media::{Media, media_expand_prompt, media_free, media_span_length};
use crate::engine::pass::{
    PASS_WAIT_GPU, PASS_WAIT_OTHER, PASS_WAIT_READ, Pass, PassWait, pass_free, pass_has_notify,
    pass_ready, pass_resume, pass_run, pass_set_wait_kind, pass_wait, pass_wait_for_any,
    pass_waiting_for,
};
use crate::engine::sampling::{
    NEUTRAL_REPETITION_PENALTY, Sampler, bitset_mark, sample_token, sample_verify_sampled_drafts,
};
use crate::engine::state_file::{
    StateIdentity, snapshot_file_read, snapshot_file_write, state_file_read, state_file_read_from,
    state_file_write, state_identity_write,
};
use crate::engine::tokenizer::{
    TokenizeMode, Tokenizer, tokenizer_encode_bytes, tokenizer_open, tokenizer_require_added,
    tokenizer_token_bytes,
};
use crate::gpu::{
    GPU_THREAD_STATES, Gpu, GpuTimes, gpu_commit_residency, gpu_has_finished, gpu_last_committed,
    gpu_new, gpu_recommended_working_set, gpu_return_freed_memory, gpu_set_signal_timeout,
    gpu_set_thread_state, gpu_sync, gpu_times, gpu_wait_until_finished,
};
use crate::kernels::kernel_library_source;
use crate::memory::{
    Memory, MemoryAccount, MemoryTimes, memory_account_breakdown, memory_counted,
    memory_current_limit, memory_kept_file_cache, memory_maintain, memory_new, memory_occupied,
    memory_read_system, memory_ready, memory_reclaim, memory_set_eviction_callback,
    memory_set_limit, memory_set_policy, memory_times, memory_unload, memory_usage,
    memory_yield_if_pressured,
};
use crate::model::abi::{
    AudioWord, DeepSeekOptions, IMAGE_ERROR_BYTES, ImageBackground, ImageFormat, ImageInput,
    ImageLimits, ImageRequest, ImageResult, Inkling2Options, MinimaxH3ImageOptions,
    MinimaxH3VideoOptions, Model, ModelCounters, ModelOps, ModelPlan, ModelSnapshot, ModelState,
    Options, Qwen4Options, VIDEO_ERROR_BYTES, VideoLimits, VideoMediaInput, VideoRequest,
    VideoResult, VideoVariant,
};
use crate::model::deepseek::deepseek_ops;
use crate::model::inkling2::inkling2_ops;
use crate::model::qwen4::qwen4_ops;
use crate::model::{model_create, model_find_family, model_load, model_set_request_running};
use crate::platform::image::image_read_size;
use crate::platform::memory_policy::{
    PlatformMemory, PlatformMemoryMacosConfig, platform_memory_new_macos,
};
use crate::platform::system_memory::{
    SystemMemoryInfo, system_memory_footprint, system_memory_gpu_driver, system_memory_read_info,
};
use crate::platform::threads::{
    ThreadsEvent, ThreadsPriority, threads_event_new, threads_event_signal, threads_set_priority,
};
use crate::video::video_set_track_load_timeout;

/// Public C-ABI version expected in [`EremiteProcess::abi`] and [`EremiteConfig::abi`].
pub const EREMITE_ABI: c_int = 19;

/// Image generation stage when no image call is running.
pub const EREMITE_IMAGE_STAGE_NONE: c_int = 0;
/// Image generation stage while the prompt encoder runs over text and reference media tokens.
pub const EREMITE_IMAGE_STAGE_PREFILL: c_int = 1;
/// Image generation stage while the denoiser and image decoder generate pixels.
pub const EREMITE_IMAGE_STAGE_GENERATING: c_int = 2;

/// Lossless PNG image output format.
pub const EREMITE_IMAGE_PNG: c_int = 0;
/// Lossy JPEG image output format.
pub const EREMITE_IMAGE_JPEG: c_int = 1;
/// Lossy WebP image output format.
pub const EREMITE_IMAGE_WEBP: c_int = 2;

/// Default model image background (opaque).
pub const EREMITE_IMAGE_BACKGROUND_AUTO: c_int = 0;
/// Explicit opaque image background.
pub const EREMITE_IMAGE_BACKGROUND_OPAQUE: c_int = 1;
/// Transparent image background keyed out for PNG or WebP output.
pub const EREMITE_IMAGE_BACKGROUND_TRANSPARENT: c_int = 2;

/// Capacity in bytes of [`EremiteImageResult::error`], including its NUL terminator.
pub const EREMITE_IMAGE_ERROR_BYTES: usize = 256;

/// Video generation stage when no video call is running.
pub const EREMITE_VIDEO_STAGE_NONE: c_int = 0;
/// Video generation stage while the prompt encoder runs over text and reference media tokens.
pub const EREMITE_VIDEO_STAGE_PREFILL: c_int = 1;
/// Video generation stage while conditioning VAEs, denoiser, decoders, and MP4 muxer run.
pub const EREMITE_VIDEO_STAGE_GENERATING: c_int = 2;

/// First/last keyframe-to-video-and-audio task variant.
pub const EREMITE_VIDEO_VARIANT_FL2VA: c_int = 0;
/// Reference image, video, and audio conditioning task variant.
pub const EREMITE_VIDEO_VARIANT_REF2VA: c_int = 1;

/// Capacity in bytes of [`EremiteVideoResult::error`], including its NUL terminator.
pub const EREMITE_VIDEO_ERROR_BYTES: usize = 256;

/// Number of bytes in one gibibyte (`1024^3`).
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Maximum number of registered model instances in one process (one per family).
const MAX_MODELS: usize = 8;
/// Maximum context window length in tokens accepted by [`eremite_open`].
const MAX_CONTEXT_TOKENS: c_int = 1 << 20;
/// Maximum speculative verification draft proposals allowed for lookup.
const VERIFY_DRAFTS: c_int = MAX_DRAFT_CEILING as c_int;
/// Minimum DeepSeek CED replay window in tokens (matches DeepSeek sliding window size).
const DEEPSEEK_WINDOW: c_int = 128;
/// Maximum family settings folded into a saved state's SHA-256 identity digest.
const IDENTITY_SETTINGS_MOST: usize = 6;
/// Length in bytes of a saved state's SHA-256 identity digest.
const STATE_IDENTITY_BYTES: usize = 32;
/// Maximum sequence rows accepted by one stream decode call.
const STREAM_ROWS: usize = 16;
/// Inline stack capacity for waiting passes in [`eremite_run_streams`] before spilling to heap.
const STACK_WAITING_CAP: usize = 64;
/// Extra output slots added to byte length when sizing the temporary tokenization buffer.
const TOKENIZE_BUFFER_SLACK: usize = 2;

/// Engine-thread state when outside [`eremite_run_streams`].
const THREAD_OUTSIDE: c_int = 0;
/// Engine-thread state while running a cooperative pass.
const THREAD_PASS: c_int = 1;
/// Engine-thread state when no pass can run and at least one waits for the GPU.
const THREAD_WAIT_GPU: c_int = 2;
/// Engine-thread state when no pass waits for the GPU and at least one waits for reads.
const THREAD_WAIT_READ: c_int = 3;
/// Engine-thread state when no pass can run and none waits for the GPU or reads.
const THREAD_WAIT_OTHER: c_int = 4;
/// Total number of tracked engine-thread states.
const THREAD_STATES: usize = 5;

unsafe extern "C" {
    /// Fills `buf[..nbytes]` with cryptographically secure random bytes on macOS.
    fn arc4random_buf(buf: *mut c_void, nbytes: usize);
}

/// Callback receiving one partial encoded image during generation.
pub type EremitePartialImageFn = unsafe extern "C" fn(*mut c_void, *const u8, usize, c_int);

/// Opaque attention state handle for one sequence.
pub type EremiteState = ModelState;
/// Opaque rolling state snapshot handle.
pub type EremiteSnapshot = ModelSnapshot;
/// Opaque context-copy draft lookup handle.
pub type EremiteLookup = ContextLookup;
/// Opaque adaptive speculative draft-count selector handle.
pub type EremiteDraftChoice = DraftChoice;
/// Opaque BPE tokenizer handle.
pub type EremiteTokenizer = Tokenizer;

/// Process-wide settings and hooks passed to [`eremite_init`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteProcess {
    /// Required ABI version (`EREMITE_ABI`).
    pub abi: c_int,
    /// Upper limit of model memory in GiB, state memory included (`0` for automatic).
    pub memory_gb: c_double,
    /// Memory in GiB kept available to other programs (`0` uses default 10 GiB).
    pub reserve_gb: c_double,
    /// Maximum seconds to wait for a GPU signal before ending (`0` uses default 60 s).
    pub gpu_timeout_seconds: c_double,
    /// Maximum seconds MP4 video encoding may wait (`0` uses default 120 s).
    pub video_encode_timeout_seconds: c_double,
    /// Maximum seconds audio or video track discovery may wait (`0` uses default 30 s).
    pub media_track_timeout_seconds: c_double,
    /// Seconds freed memory takes to appear in system memory counts (`0` uses default 1.5 s).
    pub freed_memory_delay_seconds: c_double,
    /// Seconds between readings of available system memory (`0` uses default 1 s).
    pub available_memory_reading_interval_seconds: c_double,
    /// Maximum age in seconds before refreshing available memory (`0` uses default 5 s).
    pub available_memory_reading_max_age_seconds: c_double,
    /// Seconds recently used weights remain protected from cache growth (`0` uses default 30 s).
    pub keep_recently_used_weights_seconds: c_double,
    /// Seconds after swap-out during which an expert cache grows only into free pages (`0` uses default 300 s).
    pub free_pages_only_after_swapout_seconds: c_double,
    /// Free GiB required above reserve before an expert cache grows (`0` uses default 4 GiB).
    pub expert_cache_growth_margin_gb: c_double,
    /// GPU mapping headroom in GiB. Zero uses one eighth of the recommended working set.
    pub gpu_memory_limit_margin_gb: c_double,
    /// Non-zero enables the platform backend's releasable guard pool.
    pub occupy_free_memory: c_int,
    /// Optional log callback receiving timestamped lines under the log lock.
    pub on_log: Option<unsafe extern "C" fn(*const c_char)>,
    /// Optional callback run before fatal error output and process exit.
    pub on_die: Option<unsafe extern "C" fn()>,
    /// Optional callback run on a dedicated thread after each stop request.
    pub on_stop: Option<extern "C" fn()>,
}

impl EremiteProcess {
    /// Returns a zero-initialized process settings record.
    pub const fn zeroed() -> Self {
        Self {
            abi: 0,
            memory_gb: 0.0,
            reserve_gb: 0.0,
            gpu_timeout_seconds: 0.0,
            video_encode_timeout_seconds: 0.0,
            media_track_timeout_seconds: 0.0,
            freed_memory_delay_seconds: 0.0,
            available_memory_reading_interval_seconds: 0.0,
            available_memory_reading_max_age_seconds: 0.0,
            keep_recently_used_weights_seconds: 0.0,
            free_pages_only_after_swapout_seconds: 0.0,
            expert_cache_growth_margin_gb: 0.0,
            gpu_memory_limit_margin_gb: 0.0,
            occupy_free_memory: 0,
            on_log: None,
            on_die: None,
            on_stop: None,
        }
    }
}

impl Default for EremiteProcess {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// DeepSeek family-specific checkpoint options passed inside [`EremiteConfig`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteDeepSeekConfig {
    /// Optional GGUF file or shard path overriding checkpoint experts, or null.
    pub experts: *const c_char,
    /// Approximate substitution score gap tolerance (`0` disables).
    pub substitute: c_float,
    /// Draft proposals per pass requested from the model's draft head.
    pub draft: c_int,
    /// Approximate CED replay window in tokens (`0` disables).
    pub ced: c_int,
    /// Non-zero disables lossless dependency pruning during prefill.
    pub no_prefill_prune: c_int,
    /// Non-zero keeps state compressed rows and index keys unpacked in BF16.
    pub unpacked_state_rows: c_int,
}

impl Default for EremiteDeepSeekConfig {
    fn default() -> Self {
        Self {
            experts: ptr::null(),
            substitute: 0.0,
            draft: 0,
            ced: 0,
            no_prefill_prune: 0,
            unpacked_state_rows: 0,
        }
    }
}

/// FP8 KV cache option (Inkling-2-Mini and Qwen4-35B-A3B) passed inside [`EremiteConfig`].
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EremiteInkling2Config {
    /// Non-zero stores KV caches in approximate FP8 E4M3 with per-head scales.
    pub fp8_kv: c_int,
}

/// MiniMax-H3-Image checkpoint file paths passed inside [`EremiteConfig`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteMinimaxH3Config {
    /// Safetensors file path of the Qwen3-VL text and vision encoder.
    pub text_encoder: *const c_char,
    /// Safetensors file path of the pruned INT8-ConvRot DiT.
    pub dit: *const c_char,
    /// Safetensors file path of the FP16 image VAE.
    pub vae: *const c_char,
}

impl Default for EremiteMinimaxH3Config {
    fn default() -> Self {
        Self {
            text_encoder: ptr::null(),
            dit: ptr::null(),
            vae: ptr::null(),
        }
    }
}

/// MiniMax-H3 Video checkpoint file paths and sampling defaults passed inside [`EremiteConfig`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteMinimaxH3VideoConfig {
    /// Safetensors file path of the Qwen3-VL text and vision encoder.
    pub text_encoder: *const c_char,
    /// Safetensors file path of the pruned INT8-ConvRot FL2VA or REF2VA DiT.
    pub dit: *const c_char,
    /// Safetensors file path of the INT8-ConvRot 3D video VAE.
    pub vae: *const c_char,
    /// Safetensors file path of the FP32 stereo audio VAE.
    pub audio_vae: *const c_char,
    /// Optional safetensors file path of a BF16 LoRA adapter, or null.
    pub lora: *const c_char,
    /// LoRA scaling multiplier (`<= 0` uses `1.0`).
    pub lora_strength: c_float,
    /// Default Euler denoising steps (`<= 0` uses model default).
    pub default_steps: c_int,
    /// Default video flow-matching shift factor (`<= 0` uses model default).
    pub shift_video: c_double,
    /// Default audio flow-matching shift factor (`<= 0` uses model default).
    pub shift_audio: c_double,
    /// Checkpoint task variant (`EREMITE_VIDEO_VARIANT_FL2VA` or `EREMITE_VIDEO_VARIANT_REF2VA`).
    pub variant: c_int,
}

impl Default for EremiteMinimaxH3VideoConfig {
    fn default() -> Self {
        Self {
            text_encoder: ptr::null(),
            dit: ptr::null(),
            vae: ptr::null(),
            audio_vae: ptr::null(),
            lora: ptr::null(),
            lora_strength: 0.0,
            default_steps: 0,
            shift_video: 0.0,
            shift_audio: 0.0,
            variant: 0,
        }
    }
}

/// Common settings and family-specific options passed to [`eremite_open`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteConfig {
    /// Required ABI version (`EREMITE_ABI`).
    pub abi: c_int,
    /// NUL-terminated path to the checkpoint directory.
    pub model: *const c_char,
    /// Maximum context capacity in tokens (`0` uses default for media models).
    pub ctx: c_int,
    /// Maximum context-copy lookup draft proposals per pass (`0` disables).
    pub lookup: c_int,
    /// Per-model memory limit in GiB (`0` for no separate limit).
    pub memory_gb: c_double,
    /// Optional saved-state identity tag replacing weight files, or null.
    pub state_tag: *const c_char,
    /// DeepSeek family options (and shared `draft` proposal count).
    pub deepseek: EremiteDeepSeekConfig,
    /// Inkling-2-Mini family options.
    pub inkling2: EremiteInkling2Config,
    /// MiniMax-H3-Image checkpoint paths.
    pub minimax_h3: EremiteMinimaxH3Config,
    /// MiniMax-H3 Video checkpoint paths and defaults.
    pub minimax_h3_video: EremiteMinimaxH3VideoConfig,
}

impl Default for EremiteConfig {
    fn default() -> Self {
        Self {
            abi: 0,
            model: ptr::null(),
            ctx: 0,
            lookup: 0,
            memory_gb: 0.0,
            state_tag: ptr::null(),
            deepseek: EremiteDeepSeekConfig::default(),
            inkling2: EremiteInkling2Config::default(),
            minimax_h3: EremiteMinimaxH3Config::default(),
            minimax_h3_video: EremiteMinimaxH3VideoConfig::default(),
        }
    }
}

/// Summary of global model memory limits and usage returned by [`eremite_read_memory`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EremiteMemoryInfo {
    /// Configured global memory limit in bytes.
    pub limit: u64,
    /// Allocated bytes across all models, state memory included.
    pub model_bytes: u64,
    /// Allocated state bytes summed across all registered models.
    pub state_bytes: u64,
}

/// One encoded input image buffer passed for image editing.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EremiteImageInput {
    /// Pointer to encoded image bytes, or null when absent.
    pub data: *const u8,
    /// Byte length of `data`.
    pub len: usize,
}

impl Default for EremiteImageInput {
    fn default() -> Self {
        Self {
            data: ptr::null(),
            len: 0,
        }
    }
}

/// Parameters of one image generation or editing call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteImageRequest {
    /// NUL-terminated UTF-8 prompt text.
    pub prompt: *const c_char,
    /// Exact requested output width in pixels.
    pub width: c_int,
    /// Exact requested output height in pixels.
    pub height: c_int,
    /// Minimum generation canvas area in pixels (`0` uses default).
    pub min_generation_area: c_int,
    /// Output image format (`EREMITE_IMAGE_PNG`, `EREMITE_IMAGE_JPEG`, or `EREMITE_IMAGE_WEBP`).
    pub format: c_int,
    /// JPEG or WebP quality in `0..=100`.
    pub quality: c_int,
    /// Output background mode (`EREMITE_IMAGE_BACKGROUND_*`).
    pub background: c_int,
    /// Deterministic RNG seed for initial latent noise.
    pub seed: u64,
    /// Optional reference images array, or null when `ref_count == 0`.
    pub refs: *const EremiteImageInput,
    /// Number of reference images in `refs`.
    pub ref_count: c_int,
    /// Optional edit mask whose alpha channel marks editable pixels.
    pub mask: EremiteImageInput,
    /// Number of partial intermediate images to emit (`0` disables).
    pub partial_images: c_int,
    /// Optional callback invoked for each partial image.
    pub on_partial_image: Option<EremitePartialImageFn>,
    /// Opaque context pointer passed to `on_partial_image`.
    pub partial_image_context: *mut c_void,
}

impl Default for EremiteImageRequest {
    fn default() -> Self {
        Self {
            prompt: ptr::null(),
            width: 0,
            height: 0,
            min_generation_area: 0,
            format: 0,
            quality: 0,
            background: 0,
            seed: 0,
            refs: ptr::null(),
            ref_count: 0,
            mask: EremiteImageInput::default(),
            partial_images: 0,
            on_partial_image: None,
            partial_image_context: ptr::null_mut(),
        }
    }
}

/// Output of one image generation or editing call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteImageResult {
    /// Heap-allocated encoded image bytes (`free`-able), or null on failure.
    pub data: *mut u8,
    /// Byte length of `data`.
    pub len: usize,
    /// NUL-terminated error message when `data` is null.
    pub error: [c_char; EREMITE_IMAGE_ERROR_BYTES],
    /// Non-zero when request inputs were invalid.
    pub invalid_input: c_int,
    /// Encoded prompt tokens processed by the text encoder.
    pub prompt_tokens: c_int,
    /// Seconds spent in the prompt encoder stage.
    pub prefill_seconds: c_double,
    /// Seconds spent denoising, decoding, and encoding the output image.
    pub image_seconds: c_double,
}

impl Default for EremiteImageResult {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            error: [0; EREMITE_IMAGE_ERROR_BYTES],
            invalid_input: 0,
            prompt_tokens: 0,
            prefill_seconds: 0.0,
            image_seconds: 0.0,
        }
    }
}

/// Input and output limits reported by an image generation model.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EremiteImageLimits {
    /// Maximum prompt tokens retained before encoding.
    pub max_prompt_tokens: c_int,
    /// Maximum single-axis output or canvas dimension in pixels.
    pub max_dim: c_int,
    /// Default output width in pixels for automatic sizing.
    pub default_width: c_int,
    /// Default output height in pixels for automatic sizing.
    pub default_height: c_int,
    /// Minimum accepted `min_generation_area` in pixels.
    pub min_generation_area: c_int,
    /// Maximum accepted `min_generation_area` in pixels.
    pub max_generation_area: c_int,
    /// Default `min_generation_area` in pixels when omitted.
    pub default_generation_area: c_int,
    /// Maximum generation canvas area in pixels.
    pub max_canvas_area: i64,
    /// Maximum total output pixels across one request.
    pub max_request_pixels: i64,
    /// Maximum images returned by one request.
    pub max_images_per_request: c_int,
    /// Maximum reference images accepted by one edit request.
    pub max_references: c_int,
    /// Minimum JPEG and WebP quality value.
    pub min_quality: c_int,
    /// Maximum JPEG and WebP quality value.
    pub max_quality: c_int,
    /// Default JPEG and WebP quality value.
    pub default_quality: c_int,
    /// Required inference step count for distilled checkpoints.
    pub inference_steps: c_int,
    /// Required guidance scale for CFG-free checkpoints.
    pub guidance_scale: c_double,
}

/// One encoded conditioning image, video, or audio buffer passed to a video call.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EremiteVideoMediaInput {
    /// Pointer to encoded media bytes, or null when omitted.
    pub data: *const u8,
    /// Byte length of `data`.
    pub len: usize,
}

impl Default for EremiteVideoMediaInput {
    fn default() -> Self {
        Self {
            data: ptr::null(),
            len: 0,
        }
    }
}

/// Parameters of one audio-video generation call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteVideoRequest {
    /// NUL-terminated UTF-8 prompt text.
    pub prompt: *const c_char,
    /// Requested output width in pixels (`0` adapts or uses default).
    pub width: c_int,
    /// Requested output height in pixels (`0` adapts or uses default).
    pub height: c_int,
    /// Requested duration in whole seconds (`0` uses frames or default).
    pub seconds: c_int,
    /// Explicit requested frame count (`0` uses seconds or default).
    pub frames: c_int,
    /// Requested Euler denoising steps (`0` uses model default).
    pub steps: c_int,
    /// Video flow-matching shift override (`<= 0` uses model default).
    pub shift_video: c_double,
    /// Audio flow-matching shift override (`<= 0` uses model default).
    pub shift_audio: c_double,
    /// Deterministic RNG seed for initial noise.
    pub seed: u64,
    /// Optional FL2VA first keyframe image.
    pub first_frame: EremiteVideoMediaInput,
    /// Optional FL2VA last keyframe image.
    pub last_frame: EremiteVideoMediaInput,
    /// Optional REF2VA reference image array.
    pub ref_images: *const EremiteVideoMediaInput,
    /// Number of entries in `ref_images`.
    pub ref_image_count: c_int,
    /// Optional REF2VA reference video array.
    pub ref_videos: *const EremiteVideoMediaInput,
    /// Optional explicit soundtracks index-paired with `ref_videos`.
    pub ref_video_audios: *const EremiteVideoMediaInput,
    /// Number of entries in `ref_videos`.
    pub ref_video_count: c_int,
    /// Optional REF2VA standalone reference audio array.
    pub ref_audios: *const EremiteVideoMediaInput,
    /// Number of entries in `ref_audios`.
    pub ref_audio_count: c_int,
    /// Non-zero in REF2VA to scale reference images to a 2048 short edge.
    pub ref_image_max: c_int,
}

impl Default for EremiteVideoRequest {
    fn default() -> Self {
        Self {
            prompt: ptr::null(),
            width: 0,
            height: 0,
            seconds: 0,
            frames: 0,
            steps: 0,
            shift_video: 0.0,
            shift_audio: 0.0,
            seed: 0,
            first_frame: EremiteVideoMediaInput::default(),
            last_frame: EremiteVideoMediaInput::default(),
            ref_images: ptr::null(),
            ref_image_count: 0,
            ref_videos: ptr::null(),
            ref_video_audios: ptr::null(),
            ref_video_count: 0,
            ref_audios: ptr::null(),
            ref_audio_count: 0,
            ref_image_max: 0,
        }
    }
}

/// Output of one audio-video generation call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EremiteVideoResult {
    /// Heap-allocated MP4 bytes (`free`-able), or null on failure.
    pub data: *mut u8,
    /// Byte length of `data`.
    pub len: usize,
    /// Actual generated video width in pixels.
    pub width: c_int,
    /// Actual generated video height in pixels.
    pub height: c_int,
    /// Actual generated video frame count.
    pub frames: c_int,
    /// Actual generated video frame rate in frames per second.
    pub fps: c_int,
    /// NUL-terminated error message when `data` is null.
    pub error: [c_char; EREMITE_VIDEO_ERROR_BYTES],
    /// Non-zero when request inputs were invalid.
    pub invalid_input: c_int,
    /// Encoded prompt tokens processed by the text encoder.
    pub prompt_tokens: c_int,
    /// Seconds spent in the prompt encoder stage.
    pub prefill_seconds: c_double,
    /// Seconds spent denoising, VAE decoding, and MP4 muxing.
    pub video_seconds: c_double,
}

impl Default for EremiteVideoResult {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            width: 0,
            height: 0,
            frames: 0,
            fps: 0,
            error: [0; EREMITE_VIDEO_ERROR_BYTES],
            invalid_input: 0,
            prompt_tokens: 0,
            prefill_seconds: 0.0,
            video_seconds: 0.0,
        }
    }
}

/// Input and output limits reported by a video generation model.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EremiteVideoLimits {
    /// Maximum prompt tokens retained before encoding.
    pub max_prompt_tokens: c_int,
    /// Required spatial multiple in pixels for width and height.
    pub patch_px: c_int,
    /// Maximum single-axis output dimension in pixels.
    pub max_dim: c_int,
    /// Default output width in pixels.
    pub default_width: c_int,
    /// Default output height in pixels.
    pub default_height: c_int,
    /// Maximum generation canvas area in pixels.
    pub max_canvas_area: i64,
    /// Output frame rate in frames per second.
    pub fps: c_int,
    /// Minimum video frame count.
    pub min_frames: c_int,
    /// Maximum video frame count.
    pub max_frames: c_int,
    /// Default video frame count.
    pub default_frames: c_int,
    /// Minimum duration in whole seconds.
    pub min_seconds: c_int,
    /// Maximum duration in whole seconds.
    pub max_seconds: c_int,
    /// Default duration in whole seconds.
    pub default_seconds: c_int,
    /// Minimum denoising step count.
    pub min_steps: c_int,
    /// Maximum denoising step count.
    pub max_steps: c_int,
    /// Default denoising step count configured on the model.
    pub default_steps: c_int,
    /// Maximum reference images accepted by one REF2VA request.
    pub max_ref_images: c_int,
    /// Maximum reference videos accepted by one REF2VA request.
    pub max_ref_videos: c_int,
    /// Maximum standalone reference audios accepted by one REF2VA request.
    pub max_ref_audios: c_int,
    /// Maximum total reference files accepted by one REF2VA request.
    pub max_total_refs: c_int,
    /// Active checkpoint task variant (`EREMITE_VIDEO_VARIANT_*`).
    pub variant: c_int,
    /// Required guidance scale for CFG-free checkpoints.
    pub guidance_scale: c_double,
    /// Default video flow-matching shift factor configured on the model.
    pub default_shift_video: c_double,
    /// Default audio flow-matching shift factor configured on the model.
    pub default_shift_audio: c_double,
}

/// Summary of the chunking and pruning plan executed by a prefill call.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EremitePrefillInfo {
    /// Number of chunks executed.
    pub chunks: c_int,
    /// Prompt tokens executed from the first layer, including replayed rows.
    pub tokens: c_int,
    /// Decoder rows executed after approximate replay or dependency pruning.
    pub decoder_tokens: c_int,
    /// Non-zero when CED approximate prefill applied.
    pub ced_applied: c_int,
    /// Non-zero when dependency pruning applied.
    pub prune_applied: c_int,
    /// Captured snapshot prefix position, or `0` when none was captured.
    pub prefix_tokens: c_int,
}

/// One transcript word aligned to audio timestamps by a CTC head.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EremiteAudioWord {
    /// Inclusive UTF-8 byte start offset in the transcript.
    pub byte_start: c_int,
    /// Exclusive UTF-8 byte end offset in the transcript.
    pub byte_end: c_int,
    /// Aligned word start time in seconds.
    pub start: c_double,
    /// Aligned word end time in seconds.
    pub end: c_double,
}

/// Public subset of expert-cache counters matching `eremite_cache_counts`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EremiteCacheCounts {
    /// Experts found in memory from prior demand.
    pub hits: u64,
    /// Experts read from disk on demand.
    pub misses: u64,
    /// Experts satisfied by a read-ahead slot.
    pub prefetch_hits: u64,
    /// Read-aheads started into slots.
    pub prefetches: u64,
    /// Total bytes read from disk.
    pub bytes: u64,
    /// Experts evicted from cache slots.
    pub evictions: u64,
    /// Read-aheads still in flight when requested.
    pub late: u64,
    /// Read-aheads cancelled before reading started.
    pub cancelled: u64,
    /// Experts replaced by a resident substitute.
    pub substituted: u64,
    /// Slots remapped into GPU residency sets.
    pub remaps: u64,
    /// Slots released back to the system.
    pub given_back: u64,
    /// Decoded row selections found resident from demand.
    pub row_own: u64,
    /// Decoded row selections brought in time by read-ahead.
    pub row_ahead: u64,
    /// Decoded row selections whose read-ahead arrived late.
    pub row_late: u64,
    /// Decoded row selections satisfied by substitution.
    pub row_sub: u64,
    /// Decoded row selections read from the SSD.
    pub row_ssd: u64,
    /// Cumulative seconds spent waiting for reads.
    pub read_s: c_double,
}

impl EremiteCacheCounts {
    /// Returns a zero-initialized cache counter record.
    const fn zeroed() -> Self {
        Self {
            hits: 0,
            misses: 0,
            prefetch_hits: 0,
            prefetches: 0,
            bytes: 0,
            evictions: 0,
            late: 0,
            cancelled: 0,
            substituted: 0,
            remaps: 0,
            given_back: 0,
            row_own: 0,
            row_ahead: 0,
            row_late: 0,
            row_sub: 0,
            row_ssd: 0,
            read_s: 0.0,
        }
    }
}

/// Combined model counters and process memory statistics matching `eremite_stats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EremiteStats {
    /// Aggregate expert-cache counts.
    pub cache: EremiteCacheCounts,
    /// Expert-cache counts for decoded rows.
    pub decode: EremiteCacheCounts,
    /// Expert-cache counts for prompt rows.
    pub prefill: EremiteCacheCounts,
    /// Total decoded rows.
    pub decode_rows: u64,
    /// Total prefilled prompt rows.
    pub prefill_rows: u64,
    /// Seconds spent in decoding calls.
    pub decode_seconds: c_double,
    /// GPU seconds spent in decoding calls.
    pub decode_gpu_seconds: c_double,
    /// Active prefill layer (`0` when idle).
    pub prefill_layer: c_int,
    /// Active prefill row count.
    pub prefill_rows_now: c_int,
    /// Images generated since model open.
    pub generated_images: u64,
    /// Image denoising steps completed since model open.
    pub image_steps: u64,
    /// Seconds spent denoising, decoding, and encoding images.
    pub image_seconds: c_double,
    /// Active image generation stage (`EREMITE_IMAGE_STAGE_*`).
    pub image_stage: c_int,
    /// Active 1-based image denoising step (`0` outside denoising).
    pub image_step: c_int,
    /// Total denoising steps in the active image call (`0` outside denoising).
    pub image_steps_total: c_int,
    /// Videos generated since model open.
    pub generated_videos: u64,
    /// Video denoising steps completed since model open.
    pub video_steps: u64,
    /// Seconds spent denoising, VAE decoding, and muxing videos.
    pub video_seconds: c_double,
    /// Active video generation stage (`EREMITE_VIDEO_STAGE_*`).
    pub video_stage: c_int,
    /// Active 1-based video denoising step (`0` outside denoising).
    pub video_step: c_int,
    /// Total denoising steps in the active video call (`0` outside denoising).
    pub video_steps_total: c_int,
    /// Allocated expert-cache slots.
    pub slots: c_int,
    /// Expert-cache slots mapped to experts.
    pub mapped: c_int,
    /// Current dynamic slot ceiling.
    pub cap: c_int,
    /// Maximum slot ceiling.
    pub max_slots: c_int,
    /// Total routed experts.
    pub experts: c_int,
    /// Routed experts residing on SSD only.
    pub uncached: c_int,
    /// Nominal byte size of one cache slot.
    pub slot_bytes: u64,
    /// Total bytes of SSD-only experts.
    pub uncached_bytes: u64,
    /// Counted bytes of the model's expert-cache slots.
    pub cache_bytes: u64,
    /// Counted bytes of the model's weight slots.
    pub dense_bytes: u64,
    /// Current process physical memory footprint in bytes.
    pub footprint: u64,
    /// GPU driver resident memory across all processes in bytes.
    pub gpu_in_use: u64,
    /// Available memory in bytes (free plus reclaimable file cache and guard pool).
    pub available: u64,
    /// Metal recommended working-set size, or `i64::MAX` before GPU initialization.
    pub gpu_limit: i64,
    /// Total installed physical RAM in bytes.
    pub total: u64,
    /// Immediately free system RAM in bytes.
    pub free: u64,
    /// File-backed system cache in bytes.
    pub file: u64,
    /// Kept file-cache floor respected by the memory controller in bytes.
    pub file_kept: u64,
    /// Bytes currently held in the platform policy's releasable guard pool.
    pub memory_occupied: u64,
    /// Wired kernel memory in bytes.
    pub wired: u64,
    /// Physical bytes occupied by the VM compressor.
    pub compressor: u64,
    /// Uncompressed bytes represented inside the VM compressor.
    pub compressed: u64,
    /// Active swap usage in bytes.
    pub swap_used: u64,
    /// Cumulative pages swapped out since boot.
    pub swapouts: u64,
    /// Memory pressure level (`1` normal, `2` warning, `4` critical).
    pub pressure: c_int,
    /// Total layers in the model.
    pub layers: c_int,
    /// Routed experts chosen per row across all routed layers (`0` for dense models).
    pub experts_per_row: c_int,
    /// Number of layers with routed experts.
    pub routed_layers: c_int,
    /// Number of routed experts per routed layer.
    pub experts_per_layer: c_int,
    /// Current dynamic upper limit of model memory in bytes.
    pub model_memory_limit: u64,
    /// Allocated bytes across all models, states included.
    pub model_memory_used: u64,
    /// Committed bytes across all models.
    pub model_memory_committed: u64,
    /// Peak committed bytes observed since initialization.
    pub model_memory_peak: u64,
    /// Allocated state bytes across all registered models.
    pub state_allocated: u64,
    /// Counted workspace bytes of this model.
    pub model_workspace: u64,
    /// Per-model memory limit (`0` when unbounded).
    pub own_memory_limit: u64,
    /// Total counted bytes of this model, states included.
    pub own_memory_counted: u64,
    /// Counted state bytes of this model.
    pub own_state_bytes: u64,
    /// Minimum bytes required for this model to run a full prompt pass (`0` before load).
    pub required_bytes: u64,
    /// Seconds spent by the engine thread in each of the five thread states.
    pub thread_s: [c_double; THREAD_STATES],
    /// Seconds the GPU main queue was busy.
    pub gpu_busy_s: c_double,
    /// GPU idle seconds partitioned by the five engine-thread states.
    pub gpu_idle_s: [c_double; THREAD_STATES],
    /// Seconds with at least one expert read in flight.
    pub ssd_busy_s: c_double,
    /// Summed seconds spent in demand expert reads.
    pub demand_read_s: c_double,
    /// Summed seconds spent in background read-ahead reads.
    pub background_read_s: c_double,
}

impl EremiteStats {
    /// Returns a zero-initialized statistics snapshot.
    const fn zeroed() -> Self {
        Self {
            cache: EremiteCacheCounts::zeroed(),
            decode: EremiteCacheCounts::zeroed(),
            prefill: EremiteCacheCounts::zeroed(),
            decode_rows: 0,
            prefill_rows: 0,
            decode_seconds: 0.0,
            decode_gpu_seconds: 0.0,
            prefill_layer: 0,
            prefill_rows_now: 0,
            generated_images: 0,
            image_steps: 0,
            image_seconds: 0.0,
            image_stage: 0,
            image_step: 0,
            image_steps_total: 0,
            generated_videos: 0,
            video_steps: 0,
            video_seconds: 0.0,
            video_stage: 0,
            video_step: 0,
            video_steps_total: 0,
            slots: 0,
            mapped: 0,
            cap: 0,
            max_slots: 0,
            experts: 0,
            uncached: 0,
            slot_bytes: 0,
            uncached_bytes: 0,
            cache_bytes: 0,
            dense_bytes: 0,
            footprint: 0,
            gpu_in_use: 0,
            available: 0,
            gpu_limit: 0,
            total: 0,
            free: 0,
            file: 0,
            file_kept: 0,
            memory_occupied: 0,
            wired: 0,
            compressor: 0,
            compressed: 0,
            swap_used: 0,
            swapouts: 0,
            pressure: 0,
            layers: 0,
            experts_per_row: 0,
            routed_layers: 0,
            experts_per_layer: 0,
            model_memory_limit: 0,
            model_memory_used: 0,
            model_memory_committed: 0,
            model_memory_peak: 0,
            state_allocated: 0,
            model_workspace: 0,
            own_memory_limit: 0,
            own_memory_counted: 0,
            own_state_bytes: 0,
            required_bytes: 0,
            thread_s: [0.0; THREAD_STATES],
            gpu_busy_s: 0.0,
            gpu_idle_s: [0.0; THREAD_STATES],
            ssd_busy_s: 0.0,
            demand_read_s: 0.0,
            background_read_s: 0.0,
        }
    }
}

impl Default for EremiteStats {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Owned sampler state exposed behind the C ABI.
pub struct EremiteSampler {
    /// Underlying token sampler settings and RNG state.
    sp: Sampler,
    /// Bitset of generated token identifiers tracked when penalties are enabled.
    seen_generated: Vec<u64>,
    /// Bitset of prompt token identifiers tracked when repetition penalty is enabled.
    seen_prompt: Vec<u64>,
}

impl EremiteSampler {
    /// Synchronizes the raw bitset pointers inside `self.sp` after vector growth.
    fn sync_bitset_ptrs(&mut self) {
        self.sp.seen_generated = if self.seen_generated.is_empty() {
            ptr::null()
        } else {
            self.seen_generated.as_ptr()
        };
        self.sp.seen_prompt = if self.seen_prompt.is_empty() {
            ptr::null()
        } else {
            self.seen_prompt.as_ptr()
        };
    }

    /// Ensures both active bitsets cover `self.sp.seen_vocab` words so bounds match.
    fn equalize_bitset_lengths(&mut self) {
        let words = (self.sp.seen_vocab.max(0) as usize).div_ceil(64);
        if !self.seen_generated.is_empty() && self.seen_generated.len() < words {
            self.seen_generated.resize(words, 0);
        }
        if !self.seen_prompt.is_empty() && self.seen_prompt.len() < words {
            self.seen_prompt.resize(words, 0);
        }
        self.sync_bitset_ptrs();
    }
}

/// Registered checkpoint instance exposed behind the C ABI.
#[repr(C)]
pub struct EremiteModel {
    /// Opened model record carrying the memory account and workspace slot.
    m: *mut Model,
    /// Model family operations table.
    ops: *const ModelOps,
    /// Checkpoint tokenizer opened at registration.
    tk: *mut Tokenizer,
    /// Resolved runtime options for this model.
    opt: Options,
    /// Heap-copied checkpoint directory path.
    dir: *mut c_char,
    /// Optional heap-copied saved-state tag replacing weights, or null.
    state_tag: *mut c_char,
    /// Non-zero once [`eremite_load`] has succeeded at least once.
    loaded: AtomicI32,
    /// Cached SHA-256 saved-state identity digest.
    identity: [u8; STATE_IDENTITY_BYTES],
    /// Non-zero once `identity` has been computed.
    identified: c_int,
    /// Accumulated active seconds during multi-model GPU contention, rebased to zero minimum.
    fair_time: c_double,
    /// Non-zero when this model was contending for the GPU in the previous turn check.
    fair_active: c_int,
}

/// Prompt media items decoded for one model.
#[repr(C)]
pub struct EremiteMedia {
    /// Owning registered model.
    m: *mut EremiteModel,
    /// Heap-allocated array of preprocessed media items.
    items: *mut Media,
    /// Number of valid entries in `items`.
    n: c_int,
}

/// Kind of call currently posted to an [`EremiteStream`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StreamCall {
    /// No call posted.
    None = 0,
    /// Prompt prefill call.
    Prefill = 1,
    /// Batched single-token decode call.
    Decode = 2,
    /// Speculative draft propose, verify, sample, and accept call.
    Verify = 3,
    /// Decision model scoring call.
    Decide = 4,
    /// Image generation or editing call.
    Image = 5,
    /// Audio-video generation call.
    Video = 6,
    /// Internal sentinel terminating the stream's coroutine body.
    Quit = 7,
}

/// Active stream slice passed to [`eremite_run_streams`].
#[repr(C)]
struct StreamRun {
    /// Array of stream pointers being advanced.
    streams: *const *mut EremiteStream,
    /// Number of streams in `streams`.
    count: c_int,
}

/// Cooperative execution stream bound to one registered model.
#[repr(C)]
pub struct EremiteStream {
    /// Owning registered model.
    m: *mut EremiteModel,
    /// Coroutine pass running this stream's calls on its own stack.
    pass: *mut Pass,
    /// Call currently posted and unfinished.
    call: StreamCall,
    /// Monotonic sequence number assigned when `call` was posted.
    call_number: u64,
    /// Non-zero once the coroutine has started running `call`.
    started: c_int,
    /// Non-zero after `call` completes until [`eremite_run_streams`] reports it.
    finished: c_int,
    /// Sequence state arguments for prefill, decode, or verify calls.
    states: [*mut EremiteState; STREAM_ROWS],
    /// Token IDs for a batched decode call.
    row_tokens: [i32; STREAM_ROWS],
    /// Token positions for a batched decode call.
    row_pos: [i32; STREAM_ROWS],
    /// Prompt or decision token sequence pointer.
    tokens: *const i32,
    /// Mutable token/draft row buffer for a verify call.
    verify_rows: *mut i32,
    /// Sequence length for prefill or decide calls.
    n: c_int,
    /// Starting position for prefill calls.
    from: c_int,
    /// Non-zero when prefill replays rolling rows.
    replay: c_int,
    /// Snapshot capture position, or `-1` for none.
    capture: c_int,
    /// Row or logit count for decode or decide calls.
    count: c_int,
    /// Draft count for verify calls.
    drafts: c_int,
    /// Request timing history copied before this pass can yield to another request.
    draft_choice: DraftChoice,
    /// Non-zero when verify callers already filled draft tokens.
    proposed: c_int,
    /// Starting sequence position for verify calls.
    pos: c_int,
    /// Leading state token count for decision calls.
    state_tokens: c_int,
    /// Number of candidate questions for decision calls.
    questions: c_int,
    /// Exclusive end offsets for each candidate question.
    question_ends: *const i32,
    /// Row indices for requested decision logits.
    logit_rows: *const i32,
    /// Token IDs for requested decision logits.
    logit_ids: *const i32,
    /// Optional encoded prompt media items.
    images: *const EremiteMedia,
    /// Sampler used by verify calls.
    sampler: *mut EremiteSampler,
    /// Copied parameters for a posted image generation call.
    image_request: EremiteImageRequest,
    /// Output buffer holding a completed image generation result.
    image_result: EremiteImageResult,
    /// Copied parameters for a posted video generation call.
    video_request: EremiteVideoRequest,
    /// Output buffer holding a completed video generation result.
    video_result: EremiteVideoResult,
    /// Atomic cooperative cancellation flag polled by image and video loops.
    cancelled: AtomicI32,
    /// Returned logits pointer from the most recent completed call.
    logits: *const f32,
    /// Snapshot captured during a completed prefill call, or null.
    captured: *mut EremiteSnapshot,
    /// Prefill plan summary from the most recent completed prefill call.
    info: EremitePrefillInfo,
    /// Next sampled token from the most recent completed verify call.
    next: i32,
    /// Number of accepted draft tokens from the most recent completed verify call.
    accepted: c_int,
    /// Unified cooperative turn wait checked between layers or slices.
    wait_for_turn: PassWait,
    /// Latest posted call number seen when a same-model prefill began waiting.
    calls_at_first_look: u64,
    /// Latest committed GPU command buffer number seen at a turn checkpoint.
    work_at_first_look: u64,
    /// Non-zero while awaiting `work_at_first_look` before accounting a turn checkpoint.
    in_turn_wait: c_int,
    /// Non-zero while yielded waiting for `TURN_OWNER` to return to `m`.
    waiting_for_turn: c_int,
    /// Active [`StreamRun`] advancing this stream, or null outside [`eremite_run_streams`].
    run: *const StreamRun,
    /// Monotonic time when the active prefill call started.
    prefill_started_at: f64,
    /// Highest prompt position completed across all layers and synced on the GPU.
    prefill_completed_pos: c_int,
    /// Elapsed wall seconds at the instant `prefill_completed_pos` finished.
    prefill_completed_seconds: f64,
    /// Prompt position at which the active prefill yields for an SSD checkpoint, or `0` when off.
    checkpoint_after_pos: c_int,
    /// Non-zero while yielded at a completed chunk waiting for the caller to save a checkpoint.
    checkpoint_pending: c_int,
}

/// C-ABI alias for [`EremiteProcess`].
#[allow(non_camel_case_types)]
pub type eremite_process = EremiteProcess;
/// C-ABI alias for [`EremiteDeepSeekConfig`].
#[allow(non_camel_case_types)]
pub type eremite_deepseek_config = EremiteDeepSeekConfig;
/// C-ABI alias for [`EremiteInkling2Config`].
#[allow(non_camel_case_types)]
pub type eremite_inkling2_config = EremiteInkling2Config;
/// C-ABI alias for [`EremiteMinimaxH3Config`].
#[allow(non_camel_case_types)]
pub type eremite_minimax_h3_config = EremiteMinimaxH3Config;
/// C-ABI alias for [`EremiteMinimaxH3VideoConfig`].
#[allow(non_camel_case_types)]
pub type eremite_minimax_h3_video_config = EremiteMinimaxH3VideoConfig;
/// C-ABI alias for [`EremiteConfig`].
#[allow(non_camel_case_types)]
pub type eremite_config = EremiteConfig;
/// C-ABI alias for [`EremiteModel`].
#[allow(non_camel_case_types)]
pub type eremite_model = EremiteModel;
/// C-ABI alias for [`EremiteMedia`].
#[allow(non_camel_case_types)]
pub type eremite_media = EremiteMedia;
/// C-ABI alias for [`EremiteSampler`].
#[allow(non_camel_case_types)]
pub type eremite_sampler = EremiteSampler;
/// C-ABI alias for [`EremiteMemoryInfo`].
#[allow(non_camel_case_types)]
pub type eremite_memory_info = EremiteMemoryInfo;
/// C-ABI alias for [`EremiteImageInput`].
#[allow(non_camel_case_types)]
pub type eremite_image_input = EremiteImageInput;
/// C-ABI alias for [`EremitePartialImageFn`].
#[allow(non_camel_case_types)]
pub type eremite_partial_image_fn = EremitePartialImageFn;
/// C-ABI alias for [`EremiteImageRequest`].
#[allow(non_camel_case_types)]
pub type eremite_image_request = EremiteImageRequest;
/// C-ABI alias for [`EremiteImageResult`].
#[allow(non_camel_case_types)]
pub type eremite_image_result = EremiteImageResult;
/// C-ABI alias for [`EremiteImageLimits`].
#[allow(non_camel_case_types)]
pub type eremite_image_limits = EremiteImageLimits;
/// C-ABI alias for [`EremiteVideoMediaInput`].
#[allow(non_camel_case_types)]
pub type eremite_video_media_input = EremiteVideoMediaInput;
/// C-ABI alias for [`EremiteVideoRequest`].
#[allow(non_camel_case_types)]
pub type eremite_video_request = EremiteVideoRequest;
/// C-ABI alias for [`EremiteVideoResult`].
#[allow(non_camel_case_types)]
pub type eremite_video_result = EremiteVideoResult;
/// C-ABI alias for [`EremiteVideoLimits`].
#[allow(non_camel_case_types)]
pub type eremite_video_limits = EremiteVideoLimits;
/// C-ABI alias for [`EremiteState`].
#[allow(non_camel_case_types)]
pub type eremite_state = EremiteState;
/// C-ABI alias for [`EremiteSnapshot`].
#[allow(non_camel_case_types)]
pub type eremite_snapshot = EremiteSnapshot;
/// C-ABI alias for [`EremitePrefillInfo`].
#[allow(non_camel_case_types)]
pub type eremite_prefill_info = EremitePrefillInfo;
/// C-ABI alias for [`EremiteStream`].
#[allow(non_camel_case_types)]
pub type eremite_stream = EremiteStream;
/// C-ABI alias for [`EremiteLookup`].
#[allow(non_camel_case_types)]
pub type eremite_lookup = EremiteLookup;
/// C-ABI alias for [`EremiteDraftChoice`].
#[allow(non_camel_case_types)]
pub type eremite_draft_choice = EremiteDraftChoice;
/// C-ABI alias for [`EremiteAudioWord`].
#[allow(non_camel_case_types)]
pub type eremite_audio_word = EremiteAudioWord;
/// C-ABI alias for [`EremiteCacheCounts`].
#[allow(non_camel_case_types)]
pub type eremite_cache_counts = EremiteCacheCounts;
/// C-ABI alias for [`EremiteStats`].
#[allow(non_camel_case_types)]
pub type eremite_stats = EremiteStats;
/// C-ABI alias for [`EremiteTokenizer`].
#[allow(non_camel_case_types)]
pub type eremite_tokenizer = EremiteTokenizer;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(THREAD_STATES <= GPU_THREAD_STATES);
    assert!(size_of::<EremiteProcess>() == 136);
    assert!(offset_of!(EremiteProcess, memory_gb) == 8);
    assert!(offset_of!(EremiteProcess, occupy_free_memory) == 104);
    assert!(offset_of!(EremiteProcess, on_log) == 112);
    assert!(offset_of!(EremiteProcess, on_stop) == 128);
    assert!(size_of::<EremiteDeepSeekConfig>() == 32);
    assert!(size_of::<EremiteInkling2Config>() == 4);
    assert!(size_of::<EremiteMinimaxH3Config>() == 24);
    assert!(size_of::<EremiteMinimaxH3VideoConfig>() == 72);
    assert!(size_of::<EremiteConfig>() == 176);
    assert!(offset_of!(EremiteConfig, deepseek) == 40);
    assert!(offset_of!(EremiteConfig, inkling2) == 72);
    assert!(offset_of!(EremiteConfig, minimax_h3) == 80);
    assert!(offset_of!(EremiteConfig, minimax_h3_video) == 104);
    assert!(size_of::<EremiteMemoryInfo>() == 24);
    assert!(size_of::<EremiteImageInput>() == size_of::<ImageInput>());
    assert!(size_of::<EremiteImageRequest>() == size_of::<ImageRequest>());
    assert!(size_of::<EremiteImageResult>() == size_of::<ImageResult>());
    assert!(EREMITE_IMAGE_ERROR_BYTES == IMAGE_ERROR_BYTES);
    assert!(size_of::<EremiteImageLimits>() == size_of::<ImageLimits>());
    assert!(size_of::<EremiteVideoMediaInput>() == size_of::<VideoMediaInput>());
    assert!(size_of::<EremiteVideoRequest>() == 144);
    assert!(size_of::<EremiteVideoResult>() == size_of::<VideoResult>());
    assert!(EREMITE_VIDEO_ERROR_BYTES == VIDEO_ERROR_BYTES);
    assert!(size_of::<EremiteVideoLimits>() == size_of::<VideoLimits>());
    assert!(size_of::<EremitePrefillInfo>() == size_of::<ModelPlan>());
    assert!(size_of::<EremiteAudioWord>() == size_of::<AudioWord>());
    assert!(size_of::<EremiteCacheCounts>() == 136);
    assert!(size_of::<EremiteStats>() == 912);
    assert!(offset_of!(EremiteStats, decode_rows) == 408);
    assert!(offset_of!(EremiteStats, generated_videos) == 488);
    assert!(offset_of!(EremiteStats, slot_bytes) == 552);
    assert!(offset_of!(EremiteStats, pressure) == 696);
    assert!(offset_of!(EremiteStats, model_memory_limit) == 720);
    assert!(offset_of!(EremiteStats, thread_s) == 800);
};

// ---- global single-engine-thread state ----

/// Process settings saved by [`eremite_init`].
static mut PROC: EremiteProcess = EremiteProcess::zeroed();
/// Non-zero once [`eremite_init`] has completed successfully.
static mut INITIALIZED: c_int = 0;
/// Registered models, at most one per model family.
static mut MODELS: [*mut EremiteModel; MAX_MODELS] = [ptr::null_mut(); MAX_MODELS];
/// Count of valid entries in [`MODELS`].
static mut NMODELS: c_int = 0;
/// Central memory controller created by [`eremite_init`].
static mut MEMORY: *mut Memory = ptr::null_mut();
/// Platform unified-memory policy backend attached to [`MEMORY`].
static mut MEMORY_POLICY: *mut PlatformMemory = ptr::null_mut();
/// Shared Metal GPU handle created lazily when the first model loads.
static mut GPU: *mut Gpu = ptr::null_mut();
/// Total calls posted to streams since process start.
static mut CALLS_POSTED: u64 = 0;
/// Model currently owning the GPU turn during multi-model contention, or null.
static mut TURN_OWNER: *mut EremiteModel = ptr::null_mut();
/// Monotonic timestamp when [`TURN_OWNER`]'s current accounted span started.
static mut TURN_STARTED_AT: c_double = 0.0;
/// Rotating start index used by [`eremite_run_streams`] across stream polls.
static mut RUN_STREAMS_FIRST: u32 = 0;
/// Cached process-level memory statistics refreshed by [`eremite_refresh_stats`].
static mut PROCESS_STATS: EremiteStats = EremiteStats::zeroed();
/// Event woken by [`eremite_wake`] or background wait notifications.
static WAKE: AtomicPtr<ThreadsEvent> = AtomicPtr::new(ptr::null_mut());
/// Pending wake flag returned from [`eremite_run_streams`].
static WOKEN: AtomicI32 = AtomicI32::new(0);

#[cfg(test)]
/// Virtual clock and GPU hooks used by deterministic unit tests.
#[derive(Clone, Copy)]
struct TestHooks {
    /// Virtual monotonic clock returning seconds.
    now: fn() -> c_double,
    /// Returns the last committed virtual GPU command buffer number.
    gpu_last_committed: unsafe fn(*mut Gpu) -> u64,
    /// Polls whether a virtual GPU command buffer finished.
    gpu_has_finished: unsafe fn(*mut Gpu, u64) -> c_int,
    /// Blocks until a virtual GPU command buffer finishes.
    gpu_wait_until_finished: unsafe fn(*mut Gpu, u64),
    /// Records an engine-thread state transition.
    gpu_set_thread_state: unsafe fn(*mut Gpu, c_int),
}

#[cfg(test)]
/// Active test hook override while a virtual-clock stream test runs.
static mut TEST_HOOKS: Option<TestHooks> = None;

/// Returns monotonic seconds from the system clock (or active test hook).
#[inline]
fn clock_now() -> c_double {
    #[cfg(test)]
    {
        // SAFETY: Serialized by the test suite mutex.
        if let Some(hooks) = unsafe { ptr::read(&raw const TEST_HOOKS) } {
            return (hooks.now)();
        }
    }
    monotonic_seconds()
}

/// Returns the last committed GPU command buffer number (or active test hook).
#[inline]
unsafe fn gpu_last_committed_rt(g: *mut Gpu) -> u64 {
    // SAFETY: Caller provides a valid live GPU handle (or test sentinel under test hooks).
    unsafe {
        #[cfg(test)]
        if let Some(hooks) = ptr::read(&raw const TEST_HOOKS) {
            return (hooks.gpu_last_committed)(g);
        }
        gpu_last_committed(g)
    }
}

/// Polls whether GPU command buffer `number` finished (or active test hook).
#[inline]
unsafe fn gpu_has_finished_rt(g: *mut Gpu, number: u64) -> c_int {
    // SAFETY: Caller provides a valid live GPU handle (or test sentinel under test hooks).
    unsafe {
        #[cfg(test)]
        if let Some(hooks) = ptr::read(&raw const TEST_HOOKS) {
            return (hooks.gpu_has_finished)(g, number);
        }
        gpu_has_finished(g, number)
    }
}

/// Blocks until GPU command buffer `number` finishes (or active test hook).
#[inline]
unsafe fn gpu_wait_until_finished_rt(g: *mut Gpu, number: u64) {
    // SAFETY: Caller provides a valid live GPU handle (or test sentinel under test hooks).
    unsafe {
        #[cfg(test)]
        if let Some(hooks) = ptr::read(&raw const TEST_HOOKS) {
            (hooks.gpu_wait_until_finished)(g, number);
            return;
        }
        gpu_wait_until_finished(g, number);
    }
}

/// Updates the active engine-thread state on `g` (or active test hook).
#[inline]
unsafe fn gpu_set_thread_state_rt(g: *mut Gpu, state: c_int) {
    // SAFETY: Caller provides a valid live GPU handle (or test sentinel under test hooks).
    unsafe {
        #[cfg(test)]
        if let Some(hooks) = ptr::read(&raw const TEST_HOOKS) {
            (hooks.gpu_set_thread_state)(g, state);
            return;
        }
        gpu_set_thread_state(g, state);
    }
}

/// Reads registered model pointer `index` without forming a reference to [`MODELS`].
#[inline]
unsafe fn model_at(index: c_int) -> *mut EremiteModel {
    // SAFETY: Caller ensures `0 <= index < MAX_MODELS` on the engine thread.
    unsafe {
        (&raw const MODELS)
            .cast::<*mut EremiteModel>()
            .add(index as usize)
            .read()
    }
}

/// Writes registered model pointer `index` without forming a reference to [`MODELS`].
#[inline]
unsafe fn set_model_at(index: c_int, model: *mut EremiteModel) {
    // SAFETY: Caller ensures `0 <= index < MAX_MODELS` on the engine thread.
    unsafe {
        (&raw mut MODELS)
            .cast::<*mut EremiteModel>()
            .add(index as usize)
            .write(model);
    }
}

/// Returns a lossy string display for a possibly-null NUL-terminated C string.
unsafe fn cstr_text(s: *const c_char) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: Caller passes a valid NUL-terminated string when non-null.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

/// Returns whether `s` is non-null and starts with a non-NUL byte.
#[inline]
unsafe fn is_nonempty_cstr(s: *const c_char) -> bool {
    // SAFETY: Caller guarantees `s` is null or points to a NUL-terminated string.
    !s.is_null() && unsafe { *s != 0 }
}

/// Copies `msg` into `buf[..cap]` with a trailing NUL byte, truncating if needed.
unsafe fn write_c_str(buf: *mut c_char, cap: usize, msg: &[u8]) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let n = msg.len().min(cap - 1);
    // SAFETY: Caller supplies a writable buffer of at least `cap` bytes.
    unsafe {
        if n > 0 {
            ptr::copy_nonoverlapping(msg.as_ptr(), buf.cast::<u8>(), n);
        }
        *buf.add(n) = 0;
    }
}

/// Duplicates a nullable C string via `strdup`.
unsafe fn copy_cstr(s: *const c_char) -> *mut c_char {
    if s.is_null() {
        ptr::null_mut()
    } else {
        // SAFETY: Caller supplies a valid NUL-terminated string.
        unsafe { libc::strdup(s) }
    }
}

/// Eviction callback returning deferred freed GPU buffers to the system.
unsafe extern "C" fn after_evictions(ctx: *mut c_void) {
    // SAFETY: `ctx` is the live global `Gpu` pointer registered in `models_gpu`.
    unsafe { gpu_return_freed_memory(ctx.cast::<Gpu>()) };
}

/// Returns the shared Metal GPU handle, compiling the embedded shader library once.
unsafe fn models_gpu() -> *mut Gpu {
    // SAFETY: Single engine thread initializes and accesses `GPU`, `PROC`, and `MEMORY`.
    unsafe {
        let current = ptr::read(&raw const GPU);
        if !current.is_null() {
            return current;
        }
        let mut length: usize = 0;
        let source = kernel_library_source(&raw mut length);
        let created = gpu_new(source, length);
        let proc_cfg = ptr::read(&raw const PROC);
        if proc_cfg.gpu_timeout_seconds > 0.0 {
            gpu_set_signal_timeout(created, proc_cfg.gpu_timeout_seconds);
        }
        let mem = ptr::read(&raw const MEMORY);
        memory_set_eviction_callback(mem, Some(after_evictions), created.cast::<c_void>());
        ptr::write(&raw mut GPU, created);
        created
    }
}

/// Records the engine thread's current state once the GPU has been initialized.
unsafe fn set_thread_state(state: c_int) {
    // SAFETY: Single engine thread accesses `GPU`.
    unsafe {
        let g = ptr::read(&raw const GPU);
        if !g.is_null() {
            gpu_set_thread_state_rt(g, state);
        }
    }
}

/// Sums allocated state memory bytes across every registered model.
unsafe fn state_bytes() -> u64 {
    // SAFETY: Single engine thread walks `MODELS[..NMODELS]`.
    unsafe {
        let count = ptr::read(&raw const NMODELS);
        let mut bytes = 0u64;
        for i in 0..count {
            let em = model_at(i);
            bytes += (*(*em).m).memory.state_bytes;
        }
        bytes
    }
}

/// Writes one timestamped line to the log callback or `stderr`.
pub fn log_line(line: &str) {
    say_msg(line);
}

// ---- the process ----

/// Initializes logging, shutdown signal handlers, memory policy, and interactive QoS.
///
/// Returns `0` on success, or `-1` if called twice, with another ABI version, or
/// with invalid settings.
///
/// # Safety
/// `p` must be null or point to a valid initialized [`EremiteProcess`].
pub unsafe extern "C" fn eremite_init(p: *const EremiteProcess) -> c_int {
    // SAFETY: Runs once on the engine thread before any other model calls.
    unsafe {
        if p.is_null() || (*p).abi != EREMITE_ABI || ptr::read(&raw const INITIALIZED) != 0 {
            return -1;
        }
        let cfg = *p;
        let min_reserve = f64::from(EXPERT_STORE_RESERVE_GIB_MIN);
        let max_reserve = f64::from(EXPERT_STORE_RESERVE_GIB_MAX);
        if cfg.reserve_gb != 0.0 && !(min_reserve..=max_reserve).contains(&cfg.reserve_gb) {
            return -1;
        }
        let settings = [
            cfg.gpu_timeout_seconds,
            cfg.video_encode_timeout_seconds,
            cfg.media_track_timeout_seconds,
            cfg.freed_memory_delay_seconds,
            cfg.available_memory_reading_interval_seconds,
            cfg.available_memory_reading_max_age_seconds,
            cfg.keep_recently_used_weights_seconds,
            cfg.free_pages_only_after_swapout_seconds,
            cfg.expert_cache_growth_margin_gb,
            cfg.gpu_memory_limit_margin_gb,
        ];
        for val in settings {
            if !val.is_finite() || val < 0.0 {
                return -1;
            }
        }
        let mem = memory_new();
        let policy_cfg = PlatformMemoryMacosConfig {
            enable_occupy: c_int::from(cfg.occupy_free_memory != 0),
            ..PlatformMemoryMacosConfig::default()
        };
        let policy = platform_memory_new_macos(&raw const policy_cfg);
        expert_store_set_memory(
            mem,
            MemorySettings {
                model_gib: cfg.memory_gb,
                reserve_gib: cfg.reserve_gb,
                times: MemoryTimes {
                    freed_memory_delay: cfg.freed_memory_delay_seconds,
                    available_memory_reading_interval: cfg
                        .available_memory_reading_interval_seconds,
                    available_memory_reading_max_age: cfg.available_memory_reading_max_age_seconds,
                    keep_recently_used_weights: cfg.keep_recently_used_weights_seconds,
                },
                free_pages_only_after_swapout: cfg.free_pages_only_after_swapout_seconds,
                expert_cache_growth_margin_gib: cfg.expert_cache_growth_margin_gb,
                gpu_memory_limit_margin_gib: cfg.gpu_memory_limit_margin_gb,
            },
        );
        memory_set_policy(mem, policy);
        ptr::write(&raw mut MEMORY, mem);
        ptr::write(&raw mut MEMORY_POLICY, policy);
        ptr::write(&raw mut PROC, cfg);
        if cfg.media_track_timeout_seconds > 0.0 {
            video_set_track_load_timeout(cfg.media_track_timeout_seconds);
        }
        ptr::write(&raw mut die_hook, cfg.on_die);
        ptr::write(&raw mut log_hook, cfg.on_log);
        threads_set_priority(ThreadsPriority::Interactive);
        shutdown_watch(cfg.on_stop);
        WAKE.store(threads_event_new(), Ordering::Release);
        ptr::write(&raw mut INITIALIZED, 1);
        0
    }
}

/// Returns non-zero if a stop was requested via `SIGINT`, `SIGTERM`, or [`eremite_request_stop`].
pub extern "C" fn eremite_is_stopping() -> c_int {
    shutdown_requested()
}

/// Returns how many stop requests have been recorded.
pub extern "C" fn eremite_count_stop_requests() -> c_int {
    shutdown_requests()
}

/// Requests a stop and wakes the shutdown hook thread if installed.
pub extern "C" fn eremite_request_stop() {
    shutdown_request();
}

// ---- models ----

/// Builds a NUL-terminated path by appending `suffix` bytes to `dir_bytes`.
fn join_c_path(dir_bytes: &[u8], suffix: &[u8]) -> CString {
    let mut raw = Vec::with_capacity(dir_bytes.len() + suffix.len());
    raw.extend_from_slice(dir_bytes);
    raw.extend_from_slice(suffix);
    CString::new(raw).unwrap_or_else(|_| die_msg("invalid checkpoint path"))
}

/// Resolves `dir`, `dir/tokenizer`, or `dir/processor` for a model's `tokenizer.json` or `tiktoken.model`.
unsafe fn open_model_tokenizer(dir: *const c_char, media: *const c_char) -> *mut Tokenizer {
    // SAFETY: Caller supplies a valid NUL-terminated `dir` and nullable `media`.
    unsafe {
        let dir_bytes = CStr::from_ptr(dir).to_bytes();
        for suffix in [b"/tokenizer.json".as_slice(), b"/tiktoken.model".as_slice()] {
            let direct = join_c_path(dir_bytes, suffix);
            if libc::access(direct.as_ptr(), libc::R_OK) == 0 {
                return tokenizer_open(dir, media);
            }
        }
        for suffix in [
            b"/tokenizer/tokenizer.json".as_slice(),
            b"/tokenizer/tiktoken.model".as_slice(),
        ] {
            let nested_file = join_c_path(dir_bytes, suffix);
            if libc::access(nested_file.as_ptr(), libc::R_OK) == 0 {
                let nested_dir = join_c_path(dir_bytes, b"/tokenizer");
                return tokenizer_open(nested_dir.as_ptr(), media);
            }
        }
        let processor_dir = join_c_path(dir_bytes, b"/processor");
        tokenizer_open(processor_dir.as_ptr(), media)
    }
}

/// Registers a checkpoint and opens its tokenizer without loading model weights.
///
/// Returns null for invalid settings or for a second model of the same family.
///
/// # Safety
/// `c` must be null or point to a valid initialized [`EremiteConfig`] whose non-null
/// string fields are valid NUL-terminated C strings.
pub unsafe extern "C" fn eremite_open(c: *const EremiteConfig) -> *mut EremiteModel {
    // SAFETY: Single engine thread validates config and registers into `MODELS`.
    unsafe {
        if ptr::read(&raw const INITIALIZED) == 0
            || c.is_null()
            || (*c).abi != EREMITE_ABI
            || (*c).model.is_null()
        {
            return ptr::null_mut();
        }
        let cfg = *c;
        let ops = model_find_family(cfg.model);
        let ops_ref = &*ops;
        let d = cfg.deepseek;
        let ik = cfg.inkling2;
        let h3 = cfg.minimax_h3;
        let hv = cfg.minimax_h3_video;
        let inkling2_ptr: *const ModelOps = &raw const inkling2_ops;
        let qwen4_ptr: *const ModelOps = &raw const qwen4_ops;
        let deepseek_ptr: *const ModelOps = &raw const deepseek_ops;

        let has_deepseek = !d.experts.is_null()
            || d.ced != 0
            || d.substitute != 0.0
            || d.no_prefill_prune != 0
            || d.unpacked_state_rows != 0;
        let has_fp8_kv = ik.fp8_kv != 0;
        let has_minimax_h3 = !h3.text_encoder.is_null() || !h3.dit.is_null() || !h3.vae.is_null();
        let has_minimax_h3_video = !hv.text_encoder.is_null()
            || !hv.dit.is_null()
            || !hv.vae.is_null()
            || !hv.audio_vae.is_null()
            || !hv.lora.is_null()
            || hv.lora_strength != 0.0
            || hv.default_steps != 0
            || hv.shift_video != 0.0
            || hv.shift_audio != 0.0
            || hv.variant != 0;

        let mut options = Options {
            ctx: cfg.ctx,
            dump_fd: -1,
            routes_fd: -1,
            draft: d.draft,
            lookup: cfg.lookup,
            quiet: 1,
            family: core::mem::zeroed(),
        };
        let mut img_limits = ImageLimits::default();
        let has_image_limits = if let Some(read_limits) = ops_ref.read_image_limits {
            read_limits(&raw mut img_limits);
            if options.ctx == 0 {
                options.ctx = img_limits.max_prompt_tokens;
            }
            true
        } else {
            false
        };
        let mut vid_limits = VideoLimits::default();
        let has_video_limits = if let Some(read_limits) = ops_ref.read_video_limits {
            read_limits(&raw mut vid_limits);
            if options.ctx == 0 {
                options.ctx = vid_limits.max_prompt_tokens;
            }
            true
        } else {
            false
        };

        let is_decide = ops_ref.decide.is_some();
        let is_image = ops_ref.generate_image.is_some();
        let is_video = ops_ref.generate_video.is_some();
        let video_variant = match hv.variant {
            EREMITE_VIDEO_VARIANT_REF2VA => VideoVariant::Ref2va,
            _ => VideoVariant::Fl2va,
        };

        if is_image {
            options.family.minimax_h3_image = MinimaxH3ImageOptions {
                text_encoder: h3.text_encoder,
                dit: h3.dit,
                vae: h3.vae,
            };
        } else if is_video {
            options.family.minimax_h3_video = MinimaxH3VideoOptions {
                text_encoder: hv.text_encoder,
                dit: hv.dit,
                vae: hv.vae,
                audio_vae: hv.audio_vae,
                lora: hv.lora,
                lora_strength: hv.lora_strength,
                default_steps: hv.default_steps,
                shift_video: hv.shift_video,
                shift_audio: hv.shift_audio,
                variant: video_variant,
            };
        } else if ops == inkling2_ptr {
            options.family.inkling2 = Inkling2Options {
                fp8_kv: c_int::from(ik.fp8_kv != 0),
            };
        } else if ops == qwen4_ptr {
            options.family.qwen4 = Qwen4Options {
                fp8_kv: c_int::from(ik.fp8_kv != 0),
            };
        } else {
            options.family.deepseek = DeepSeekOptions {
                substitute: d.substitute,
                experts: d.experts,
                ced: d.ced,
                prefill_prune: c_int::from(d.ced == 0 && d.no_prefill_prune == 0),
                packed_state_rows: c_int::from(d.unpacked_state_rows == 0),
            };
        }

        let bad: Option<&str> = if !(1..=MAX_CONTEXT_TOKENS).contains(&options.ctx) {
            Some("ctx takes 1 to 1048576 tokens")
        } else if (has_image_limits && options.ctx > img_limits.max_prompt_tokens)
            || (has_video_limits && options.ctx > vid_limits.max_prompt_tokens)
        {
            Some("ctx exceeds this model's prompt token limit")
        } else if is_decide
            && (options.draft != 0
                || options.lookup != 0
                || has_deepseek
                || has_fp8_kv
                || has_minimax_h3
                || has_minimax_h3_video)
        {
            Some(
                "a decision model takes no drafts, lookup, experts, \
                 ced, substitute, packed state rows, fp8_kv or media checkpoint paths",
            )
        } else if is_image
            && (options.draft != 0
                || options.lookup != 0
                || has_deepseek
                || has_fp8_kv
                || has_minimax_h3_video)
        {
            Some(
                "an image model takes no drafts, lookup, experts, \
                 ced, substitute, packed state rows, fp8_kv or video checkpoint paths",
            )
        } else if is_image
            && (!is_nonempty_cstr(h3.text_encoder)
                || !is_nonempty_cstr(h3.dit)
                || !is_nonempty_cstr(h3.vae))
        {
            Some("an image model requires text_encoder, dit and vae paths")
        } else if !is_image && has_minimax_h3 {
            Some("image text_encoder, dit and vae apply to image models only")
        } else if is_video
            && (options.draft != 0
                || options.lookup != 0
                || has_deepseek
                || has_fp8_kv
                || has_minimax_h3)
        {
            Some(
                "a video model takes no drafts, lookup, experts, \
                 ced, substitute, packed state rows, fp8_kv or image checkpoint paths",
            )
        } else if is_video
            && (!is_nonempty_cstr(hv.text_encoder)
                || !is_nonempty_cstr(hv.dit)
                || !is_nonempty_cstr(hv.vae)
                || !is_nonempty_cstr(hv.audio_vae))
        {
            Some("a video model requires text_encoder, dit, vae and audio_vae paths")
        } else if is_video
            && hv.variant != EREMITE_VIDEO_VARIANT_FL2VA
            && hv.variant != EREMITE_VIDEO_VARIANT_REF2VA
        {
            Some("video variant must be FL2VA or REF2VA")
        } else if is_video
            && (!hv.lora_strength.is_finite()
                || hv.lora_strength < 0.0
                || !hv.shift_video.is_finite()
                || hv.shift_video < 0.0
                || !hv.shift_audio.is_finite()
                || hv.shift_audio < 0.0)
        {
            Some("video lora_strength, shift_video and shift_audio must be non-negative")
        } else if is_video
            && hv.default_steps != 0
            && !(vid_limits.min_steps..=vid_limits.max_steps).contains(&hv.default_steps)
        {
            Some("video default_steps is out of range")
        } else if !is_video && has_minimax_h3_video {
            Some("video checkpoint paths apply to video models only")
        } else if ops != inkling2_ptr && ops != qwen4_ptr && has_fp8_kv {
            Some("fp8_kv applies to Inkling-2-Mini and Qwen4-35B-A3B models only")
        } else if ops != deepseek_ptr && !is_decide && !is_image && !is_video && has_deepseek {
            Some("experts, ced, substitute and packed state rows apply to DeepSeek models only")
        } else if options.draft < 0 || options.draft > ops_ref.max_drafts {
            Some("draft exceeds this model's proposal limit")
        } else if !(0..=VERIFY_DRAFTS).contains(&options.lookup) {
            Some("lookup takes off or 1 to 15 proposals")
        } else if !is_image
            && !is_video
            && d.ced != 0
            && !(DEEPSEEK_WINDOW..=MAX_CONTEXT_TOKENS).contains(&d.ced)
        {
            Some("ced takes off or 128 to 1048576 replay tokens")
        } else if !cfg.memory_gb.is_finite() || cfg.memory_gb < 0.0 {
            Some("memory takes 0 (none) or a GiB limit")
        } else if (is_decide || is_image || is_video) && is_nonempty_cstr(cfg.state_tag) {
            Some("a decision, image or video model saves no states to tag")
        } else {
            None
        };

        let model_label = cstr_text(cfg.model);
        let family_label = cstr_text(ops_ref.family);
        if let Some(reason) = bad {
            say_msg(&format!("{model_label}: {reason}"));
            return ptr::null_mut();
        }
        let count = ptr::read(&raw const NMODELS);
        for i in 0..count {
            if (*model_at(i)).ops == ops {
                say_msg(&format!(
                    "{model_label}: a {family_label} model is registered already"
                ));
                return ptr::null_mut();
            }
        }
        if (count as usize) >= MAX_MODELS {
            say_msg(&format!("{model_label}: too many models registered"));
            return ptr::null_mut();
        }

        let x = xmalloc(size_of::<EremiteModel>()).cast::<EremiteModel>();
        (*x).loaded = AtomicI32::new(0);
        (*x).ops = ops;
        (*x).opt = options;
        if is_image {
            (*x).opt.family.minimax_h3_image.text_encoder =
                copy_cstr(options.family.minimax_h3_image.text_encoder);
            (*x).opt.family.minimax_h3_image.dit = copy_cstr(options.family.minimax_h3_image.dit);
            (*x).opt.family.minimax_h3_image.vae = copy_cstr(options.family.minimax_h3_image.vae);
        } else if is_video {
            (*x).opt.family.minimax_h3_video.text_encoder =
                copy_cstr(options.family.minimax_h3_video.text_encoder);
            (*x).opt.family.minimax_h3_video.dit = copy_cstr(options.family.minimax_h3_video.dit);
            (*x).opt.family.minimax_h3_video.vae = copy_cstr(options.family.minimax_h3_video.vae);
            (*x).opt.family.minimax_h3_video.audio_vae =
                copy_cstr(options.family.minimax_h3_video.audio_vae);
            (*x).opt.family.minimax_h3_video.lora = copy_cstr(options.family.minimax_h3_video.lora);
        } else if ops == deepseek_ptr {
            (*x).opt.family.deepseek.experts = copy_cstr(options.family.deepseek.experts);
        }
        (*x).tk = open_model_tokenizer(cfg.model, ops_ref.media_token);
        (*x).dir = copy_cstr(cfg.model);
        (*x).state_tag = if is_nonempty_cstr(cfg.state_tag) {
            copy_cstr(cfg.state_tag)
        } else {
            ptr::null_mut()
        };
        let mem = ptr::read(&raw const MEMORY);
        (*x).m = model_create(mem, ptr::null_mut(), (*x).dir, (cfg.memory_gb * GIB) as u64);
        set_model_at(count, x);
        ptr::write(&raw mut NMODELS, count + 1);
        say_msg(&format!(
            "{model_label}: registered {family_label}; weights load on first inference request"
        ));
        x
    }
}

/// Returns non-zero when `m` has been loaded and its required weights stay resident.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_is_loaded(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe {
        if (*m).loaded.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let ops = &*(*m).ops;
        if let Some(is_loaded_entry) = ops.is_loaded {
            return is_loaded_entry.call();
        }
        let slot = ops
            .dense_weight_slot
            .map_or(ptr::null_mut(), |slot_fn| slot_fn());
        c_int::from(slot.is_null() || memory_ready(slot) != 0)
    }
}

/// Sets whether `m` is currently running admitted requests so its weights stay pinned.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_set_request_running(m: *mut EremiteModel, active: c_int) {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe { model_set_request_running((*m).m, active) };
}

/// Loads `m`'s weights onto the shared GPU (or reloads after eviction), returning `1` on success.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_load(m: *mut EremiteModel) -> c_int {
    // SAFETY: Runs on the engine thread with a valid registered `EremiteModel`.
    unsafe {
        let was_loaded = eremite_is_loaded(m) != 0;
        (*(*m).m).gpu = models_gpu();
        let mem = ptr::read(&raw const MEMORY);
        let dir_label = cstr_text((*m).dir);
        if model_load((*m).m, &raw const (*m).opt) == 0 {
            model_set_request_running((*m).m, 0);
            let u = memory_usage(mem);
            let limit = memory_current_limit(mem);
            if shutdown_requested() != 0 {
                say_msg(&format!("{dir_label}: loading stopped"));
            } else {
                let more = limit.saturating_sub(u.committed) as f64 / GIB;
                let held = u.committed as f64 / GIB;
                let states = state_bytes() as f64 / GIB;
                say_msg(&format!(
                    "{dir_label}: not loaded: it does not fit; {more:.1} GiB more model memory \
                     fits now ({held:.1} GiB held, {states:.1} GiB of state memory)"
                ));
            }
            return 0;
        }
        model_set_request_running((*m).m, 1);
        (*m).loaded.store(1, Ordering::Release);
        if !was_loaded {
            let ops_ptr = (*m).ops;
            let ops = &*ops_ptr;
            let family_label = cstr_text(ops.family);
            let inkling2_ptr: *const ModelOps = &raw const inkling2_ops;
            let qwen4_ptr: *const ModelOps = &raw const qwen4_ops;
            let deepseek_ptr: *const ModelOps = &raw const deepseek_ops;
            if ops.decide.is_some() {
                say_msg(&format!(
                    "{dir_label}: {family_label} decision model, context {}",
                    (*m).opt.ctx
                ));
            } else if ops.generate_image.is_some() {
                say_msg(&format!(
                    "{dir_label}: {family_label} image model, prompt limit {} tokens",
                    (*m).opt.ctx
                ));
            } else if ops.generate_video.is_some() {
                say_msg(&format!(
                    "{dir_label}: {family_label} video model, prompt limit {} tokens",
                    (*m).opt.ctx
                ));
            } else {
                let drafts = ops
                    .drafts_per_pass
                    .unwrap_or_else(|| die_msg("model family missing drafts_per_pass callback"))(
                );
                let rewind = ops
                    .rewind_margin
                    .unwrap_or_else(|| die_msg("model family missing rewind_margin callback"))(
                );
                if ops_ptr == inkling2_ptr || ops_ptr == qwen4_ptr {
                    let fp8_on = if ops_ptr == inkling2_ptr {
                        (*m).opt.family.inkling2.fp8_kv != 0
                    } else {
                        (*m).opt.family.qwen4.fp8_kv != 0
                    };
                    let fp8 = if fp8_on { "on (approximate)" } else { "off" };
                    say_msg(&format!(
                        "{dir_label}: {family_label}, context {}, drafts {drafts}, \
                         rewind margin {rewind}, context lookup {}; fp8 kv {fp8}",
                        (*m).opt.ctx,
                        (*m).opt.lookup
                    ));
                } else if ops_ptr == deepseek_ptr {
                    let ds = (*m).opt.family.deepseek;
                    let ced_mode = if ds.ced != 0 { "approximate" } else { "off" };
                    let prune = if ds.prefill_prune != 0 { "on" } else { "off" };
                    let packed = if ds.packed_state_rows != 0 {
                        "on"
                    } else {
                        "off"
                    };
                    say_msg(&format!(
                        "{dir_label}: {family_label}, context {}, drafts {drafts}, \
                         rewind margin {rewind}, context lookup {}; prefill: ced_depth={} \
                         ({ced_mode}), dependency pruning={prune}; packed state rows {packed}",
                        (*m).opt.ctx,
                        (*m).opt.lookup,
                        ds.ced
                    ));
                } else {
                    say_msg(&format!(
                        "{dir_label}: {family_label}, context {}, drafts {drafts}, \
                         rewind margin {rewind}, context lookup {}",
                        (*m).opt.ctx,
                        (*m).opt.lookup
                    ));
                }
            }
        }
        1
    }
}

/// Returns the available-memory reading interval in seconds after process setup, or `0.0`.
pub extern "C" fn eremite_idle_work_interval_seconds() -> c_double {
    // SAFETY: Reads global `MEMORY` initialized by `eremite_init` on the engine thread.
    unsafe {
        let mem = ptr::read(&raw const MEMORY);
        if mem.is_null() {
            0.0
        } else {
            memory_times(mem).available_memory_reading_interval
        }
    }
}

/// Returns the maximum distinct sequence states decoded in one pass by `m`.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_max_rows(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe { (*(*m).ops).max_rows.map_or(0, |f| f()) }
}

/// Returns the draft proposals per pass made by `m`'s draft head.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_drafts_per_pass(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe {
        let Some(f) = (*(*m).ops).drafts_per_pass else {
            return 0;
        };
        if eremite_is_loaded(m) != 0 {
            f()
        } else {
            (*m).opt.draft
        }
    }
}

/// Returns the maximum rows evaluated in one speculative verify pass by `m`.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_max_verify(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe { (*(*m).ops).max_verify.map_or(0, |f| f()) }
}

/// Returns the rewind margin in token positions supported by `m`'s states.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_rewind_margin(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe { (*(*m).ops).rewind_margin.map_or(0, |f| f()) }
}

/// Returns the vocabulary size of `m`.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_vocab_size(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe {
        let f = (*(*m).ops)
            .vocab_size
            .unwrap_or_else(|| die_msg("model family missing vocab_size callback"));
        f()
    }
}

/// Returns non-zero if `token` ends a generated reply for `m`.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_is_stop_token(m: *const EremiteModel, token: i32) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe { c_int::from((*(*m).ops).is_stop_token.is_some_and(|f| f(token) != 0)) }
}

// ---- decision models ----

/// Returns non-zero when `m` is a decision model.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_is_decision_model(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe { c_int::from((*(*m).ops).decide.is_some()) }
}

/// Executes a decision model's scoring pass with optional cooperative wait `wait`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_decide(
    m: *mut EremiteModel,
    tokens: *const i32,
    n: c_int,
    state_tokens: c_int,
    question_ends: *const i32,
    questions: c_int,
    rows: *const i32,
    ids: *const i32,
    count: c_int,
    images: *const EremiteMedia,
    wait: *const PassWait,
) -> *const f32 {
    // SAFETY: Caller guarantees valid model, slices, and optional encoded media.
    unsafe {
        let Some(decide_fn) = (*(*m).ops).decide else {
            let dir = cstr_text((*m).dir);
            die_msg(&format!("{dir}: not a decision model"));
        };
        if !images.is_null() {
            for i in 0..(*images).n {
                if (*(*images).items.add(i as usize)).rows.is_null() {
                    let dir = cstr_text((*m).dir);
                    die_msg(&format!("{dir}: a decision's images must be encoded first"));
                }
            }
        }
        let media_items = if images.is_null() {
            ptr::null()
        } else {
            (*images).items.cast_const()
        };
        let media_count = if images.is_null() { 0 } else { (*images).n };
        decide_fn(
            tokens,
            n,
            state_tokens,
            question_ends,
            questions,
            rows,
            ids,
            count,
            media_items,
            media_count,
            wait,
        )
    }
}

/// Runs a decision model's scoring pass synchronously and returns `count` logits.
///
/// # Safety
/// `m` must be a live decision model; `tokens`, `question_ends`, `rows`, and `ids` must
/// cover their respective lengths; `images` must be null or encoded media for `m`.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn eremite_decide(
    m: *mut EremiteModel,
    tokens: *const i32,
    n: c_int,
    state_tokens: c_int,
    question_ends: *const i32,
    questions: c_int,
    rows: *const i32,
    ids: *const i32,
    count: c_int,
    images: *const EremiteMedia,
) -> *const f32 {
    // SAFETY: Forwards validated pointers to `run_decide` with no cooperative wait.
    unsafe {
        run_decide(
            m,
            tokens,
            n,
            state_tokens,
            question_ends,
            questions,
            rows,
            ids,
            count,
            images,
            ptr::null(),
        )
    }
}

// ---- image models ----

/// Returns non-zero when `m` is an image generation model.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_is_image_model(m: *const EremiteModel) -> c_int {
    // SAFETY: Caller supplies a valid registered `EremiteModel`.
    unsafe { c_int::from((*(*m).ops).generate_image.is_some()) }
}

/// Writes `m`'s image generation limits into `out` and returns `1`, or `0` if unsupported.
///
/// # Safety
/// `m` and `out` may be null; when non-null, they must point to live objects.
pub unsafe extern "C" fn eremite_image_model_limits(
    m: *const EremiteModel,
    out: *mut EremiteImageLimits,
) -> c_int {
    // SAFETY: Null checks guard dereferences of `m` and `out`.
    unsafe {
        if m.is_null() || out.is_null() {
            return 0;
        }
        let Some(read_limits) = (*(*m).ops).read_image_limits else {
            return 0;
        };
        let mut lim = ImageLimits::default();
        read_limits(&raw mut lim);
        *out = EremiteImageLimits {
            max_prompt_tokens: lim.max_prompt_tokens,
            max_dim: lim.max_dim,
            default_width: lim.default_width,
            default_height: lim.default_height,
            min_generation_area: lim.min_generation_area,
            max_generation_area: lim.max_generation_area,
            default_generation_area: lim.default_generation_area,
            max_canvas_area: lim.max_canvas_area,
            max_request_pixels: lim.max_request_pixels,
            max_images_per_request: lim.max_images_per_request,
            max_references: lim.max_references,
            min_quality: lim.min_quality,
            max_quality: lim.max_quality,
            default_quality: lim.default_quality,
            inference_steps: lim.inference_steps,
            guidance_scale: lim.guidance_scale,
        };
        1
    }
}

/// Reads the width and height of encoded image bytes without decoding pixels.
///
/// Returns `1` on success, or `0` with a NUL-terminated reason written into `error`.
///
/// # Safety
/// `data` must cover `len` readable bytes when `len > 0`; `width` and `height` must be
/// writable; `error` must be writable for `error_cap` bytes when `error_cap > 0`.
pub unsafe extern "C" fn eremite_image_read_size(
    data: *const u8,
    len: usize,
    width: *mut c_int,
    height: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Caller supplies valid input buffer and writable output pointers.
    unsafe {
        let mut why: *const c_char = ptr::null();
        if image_read_size(data.cast::<c_void>(), len, width, height, &raw mut why) != 0 {
            return 1;
        }
        let msg = if why.is_null() {
            b"".as_slice()
        } else {
            CStr::from_ptr(why).to_bytes()
        };
        write_c_str(error, error_cap, msg);
        0
    }
}

/// Computes the largest supported canvas size with `(width, height)` aspect ratio for `m`.
///
/// # Safety
/// `m` must point to a live image model; `out_width` and `out_height` must be writable;
/// `error` must be writable for `error_cap` bytes when `error_cap > 0`.
pub unsafe extern "C" fn eremite_image_fit_size(
    m: *const EremiteModel,
    width: c_int,
    height: c_int,
    out_width: *mut c_int,
    out_height: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Caller supplies a valid model and writable outputs.
    unsafe {
        let Some(fit_fn) = (*(*m).ops).fit_image_size else {
            let dir = cstr_text((*m).dir);
            die_msg(&format!("{dir}: not an image model"));
        };
        fit_fn(width, height, out_width, out_height, error, error_cap)
    }
}

/// Converts an [`EremiteImageRequest`] and invokes the image model's generation callback.
unsafe fn run_image_generation(
    m: *mut EremiteModel,
    request: *const EremiteImageRequest,
    wait: *const PassWait,
    cancelled: *const AtomicI32,
    out: *mut EremiteImageResult,
) -> c_int {
    // SAFETY: Caller supplies valid `m`, `request`, and writable `out`.
    unsafe {
        let Some(gen_fn) = (*(*m).ops).generate_image else {
            let dir = cstr_text((*m).dir);
            die_msg(&format!("{dir}: not an image model"));
        };
        let r = *request;
        let format = match r.format {
            EREMITE_IMAGE_PNG => ImageFormat::Png,
            EREMITE_IMAGE_JPEG => ImageFormat::Jpeg,
            EREMITE_IMAGE_WEBP => ImageFormat::Webp,
            _ => {
                *out = EremiteImageResult::default();
                write_c_str(
                    (&raw mut (*out).error).cast::<c_char>(),
                    EREMITE_IMAGE_ERROR_BYTES,
                    b"output_format must be png, jpeg or webp",
                );
                (*out).invalid_input = 1;
                return 0;
            }
        };
        let background = match r.background {
            EREMITE_IMAGE_BACKGROUND_AUTO => ImageBackground::Auto,
            EREMITE_IMAGE_BACKGROUND_OPAQUE => ImageBackground::Opaque,
            EREMITE_IMAGE_BACKGROUND_TRANSPARENT => ImageBackground::Transparent,
            _ => {
                *out = EremiteImageResult::default();
                write_c_str(
                    (&raw mut (*out).error).cast::<c_char>(),
                    EREMITE_IMAGE_ERROR_BYTES,
                    b"background must be auto, opaque or transparent",
                );
                (*out).invalid_input = 1;
                return 0;
            }
        };
        let req = ImageRequest {
            prompt: r.prompt,
            width: r.width,
            height: r.height,
            min_generation_area: r.min_generation_area,
            format,
            quality: r.quality,
            background,
            seed: r.seed,
            refs: r.refs.cast::<ImageInput>(),
            ref_count: r.ref_count,
            mask: ImageInput {
                data: r.mask.data,
                len: r.mask.len,
            },
            partial_images: r.partial_images,
            on_partial_image: r.on_partial_image,
            partial_image_context: r.partial_image_context,
        };
        let mut res: ImageResult = core::mem::zeroed();
        let ok = gen_fn(&raw const req, wait, cancelled, &raw mut res);
        (*out).data = res.data;
        (*out).len = res.len;
        (*out).error = res.error;
        (*out).invalid_input = res.invalid_input;
        (*out).prompt_tokens = res.prompt_tokens;
        (*out).prefill_seconds = res.prefill_seconds;
        (*out).image_seconds = res.image_seconds;
        ok
    }
}

/// Runs one image generation or editing call synchronously and writes into `out`.
///
/// # Safety
/// `m`, `request`, and `out` must point to live objects matching the image request contract.
pub unsafe extern "C" fn eremite_generate_image(
    m: *mut EremiteModel,
    request: *const EremiteImageRequest,
    out: *mut EremiteImageResult,
) -> c_int {
    // SAFETY: Delegates to `run_image_generation` without wait or cancellation pointers.
    unsafe { run_image_generation(m, request, ptr::null(), ptr::null(), out) }
}

/// Releases the encoded image buffer owned by `result` and clears all fields.
///
/// # Safety
/// `result` must be null or point to a live [`EremiteImageResult`] whose `data` pointer
/// is null or came from the C heap allocator.
pub unsafe extern "C" fn eremite_image_result_free(result: *mut EremiteImageResult) {
    if result.is_null() {
        return;
    }
    // SAFETY: Frees C-heap image buffer once and resets all fields to zero.
    unsafe {
        libc::free((*result).data.cast::<c_void>());
        *result = EremiteImageResult::default();
    }
}

// ---- video models ----

/// Converts an [`EremiteVideoRequest`] and invokes the video model's generation callback.
unsafe fn run_video_generation(
    m: *mut EremiteModel,
    request: *const EremiteVideoRequest,
    wait: *const PassWait,
    cancelled: *const AtomicI32,
    out: *mut EremiteVideoResult,
) -> c_int {
    // SAFETY: Caller supplies valid `m`, `request`, and writable `out`.
    unsafe {
        let Some(gen_fn) = (*(*m).ops).generate_video else {
            let dir = cstr_text((*m).dir);
            die_msg(&format!("{dir}: not a video model"));
        };
        let r = *request;
        let encode_timeout_s = ptr::read(&raw const PROC).video_encode_timeout_seconds;
        let req = VideoRequest {
            prompt: r.prompt,
            width: r.width,
            height: r.height,
            seconds: r.seconds,
            frames: r.frames,
            steps: r.steps,
            shift_video: r.shift_video,
            shift_audio: r.shift_audio,
            seed: r.seed,
            first_frame: VideoMediaInput {
                data: r.first_frame.data,
                len: r.first_frame.len,
            },
            last_frame: VideoMediaInput {
                data: r.last_frame.data,
                len: r.last_frame.len,
            },
            ref_images: r.ref_images.cast::<VideoMediaInput>(),
            ref_image_count: r.ref_image_count,
            ref_videos: r.ref_videos.cast::<VideoMediaInput>(),
            ref_video_audios: r.ref_video_audios.cast::<VideoMediaInput>(),
            ref_video_count: r.ref_video_count,
            ref_audios: r.ref_audios.cast::<VideoMediaInput>(),
            ref_audio_count: r.ref_audio_count,
            ref_image_max: r.ref_image_max,
            encode_timeout_s,
        };
        let mut res: VideoResult = core::mem::zeroed();
        let ok = gen_fn(&raw const req, wait, cancelled, &raw mut res);
        (*out).data = res.data;
        (*out).len = res.len;
        (*out).width = res.width;
        (*out).height = res.height;
        (*out).frames = res.frames;
        (*out).fps = res.fps;
        (*out).error = res.error;
        (*out).invalid_input = res.invalid_input;
        (*out).prompt_tokens = res.prompt_tokens;
        (*out).prefill_seconds = res.prefill_seconds;
        (*out).video_seconds = res.video_seconds;
        ok
    }
}

/// Releases the encoded MP4 buffer owned by `result` and clears all fields.
///
/// # Safety
/// `result` must be null or point to a live [`EremiteVideoResult`] whose `data` pointer
/// is null or came from the C heap allocator.
pub unsafe extern "C" fn eremite_video_result_free(result: *mut EremiteVideoResult) {
    if result.is_null() {
        return;
    }
    // SAFETY: Frees C-heap video buffer once and resets all fields to zero.
    unsafe {
        libc::free((*result).data.cast::<c_void>());
        *result = EremiteVideoResult::default();
    }
}

/// Aborts when `m` is a decision, image, or video model that keeps no attention states.
unsafe fn require_states(m: *const EremiteModel) {
    // SAFETY: Caller provides a valid registered `EremiteModel`.
    unsafe {
        let ops = &*(*m).ops;
        if ops.decide.is_some() {
            let dir = cstr_text((*m).dir);
            die_msg(&format!(
                "{dir}: a decision model keeps no states and runs no prefills or decoding"
            ));
        }
        if ops.generate_image.is_some() {
            let dir = cstr_text((*m).dir);
            die_msg(&format!(
                "{dir}: an image model keeps no states and runs no prefills or decoding"
            ));
        }
        if ops.generate_video.is_some() {
            let dir = cstr_text((*m).dir);
            die_msg(&format!(
                "{dir}: a video model keeps no states and runs no prefills or decoding"
            ));
        }
    }
}

// ---- attention states and snapshots ----

/// Allocates a new empty sequence state for `m`, or returns null if memory does not fit.
///
/// # Safety
/// `m` must point to a live stateful [`EremiteModel`].
pub unsafe extern "C" fn eremite_state_new(m: *mut EremiteModel) -> *mut EremiteState {
    // SAFETY: Single engine thread delegates to family's `state_new`.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .state_new
            .unwrap_or_else(|| die_msg("model family missing state_new callback"));
        f()
    }
}

/// Frees sequence state `s` of `m` and asks the GPU to return freed memory.
///
/// # Safety
/// `m` must be a live stateful model and `s` must be null or owned by `m`.
pub unsafe extern "C" fn eremite_state_free(m: *mut EremiteModel, s: *mut EremiteState) {
    // SAFETY: Single engine thread delegates to family's `state_free`.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .state_free
            .unwrap_or_else(|| die_msg("model family missing state_free callback"));
        f(s);
        let g = ptr::read(&raw const GPU);
        if !g.is_null() {
            gpu_return_freed_memory(g);
        }
    }
}

/// Returns the byte cost of state `s` (or a new state when null) holding `positions` tokens.
///
/// # Safety
/// `m` must be a live stateful model; `s` must be null or owned by `m`.
pub unsafe extern "C" fn eremite_state_bytes(
    m: *const EremiteModel,
    s: *const EremiteState,
    positions: c_int,
) -> usize {
    // SAFETY: Caller supplies valid model and optional state.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .state_bytes
            .unwrap_or_else(|| die_msg("model family missing state_bytes callback"));
        f(s, positions)
    }
}

/// Copies immutable rows before `positions` from `src` into `dst`.
///
/// # Safety
/// `m` must be a live stateful model; `dst` and `src` must be valid states of `m`.
pub unsafe extern "C" fn eremite_state_copy(
    m: *mut EremiteModel,
    dst: *mut EremiteState,
    src: *const EremiteState,
    positions: c_int,
) {
    // SAFETY: Caller supplies valid model and states.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .state_copy
            .unwrap_or_else(|| die_msg("model family missing state_copy callback"));
        f(dst, src, positions);
    }
}

/// Captures a snapshot of `s`'s rolling rows at `pos`, optionally saving `logits`.
///
/// # Safety
/// `m` must be a live stateful model, `s` a valid state of `m`, and `logits` null or readable
/// for one vocabulary row.
pub unsafe extern "C" fn eremite_snapshot_take(
    m: *mut EremiteModel,
    s: *mut EremiteState,
    pos: c_int,
    logits: *const f32,
) -> *mut EremiteSnapshot {
    // SAFETY: Caller supplies valid model, state, and optional logits.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .snapshot_take
            .unwrap_or_else(|| die_msg("model family missing snapshot_take callback"));
        f(s, pos, logits)
    }
}

/// Restores rolling snapshot `x` into state `s`.
///
/// # Safety
/// `m` must be a live stateful model; `s` and `x` must belong to `m`.
pub unsafe extern "C" fn eremite_snapshot_restore(
    m: *mut EremiteModel,
    s: *mut EremiteState,
    x: *const EremiteSnapshot,
) {
    // SAFETY: Caller supplies valid model, state, and snapshot.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .snapshot_restore
            .unwrap_or_else(|| die_msg("model family missing snapshot_restore callback"));
        f(s, x);
    }
}

/// Frees rolling snapshot `x` of `m`.
///
/// # Safety
/// `m` must be a live stateful model; `x` must be null or owned by `m`.
pub unsafe extern "C" fn eremite_snapshot_free(m: *mut EremiteModel, x: *mut EremiteSnapshot) {
    // SAFETY: Caller supplies valid model and snapshot.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .snapshot_free
            .unwrap_or_else(|| die_msg("model family missing snapshot_free callback"));
        f(x);
    }
}

/// Returns byte size of a snapshot of `m` with (`with_logits != 0`) or without logits.
///
/// # Safety
/// `m` must be a live stateful model.
pub unsafe extern "C" fn eremite_snapshot_bytes(
    m: *const EremiteModel,
    with_logits: c_int,
) -> usize {
    // SAFETY: Caller supplies a valid registered stateful model.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .snapshot_bytes
            .unwrap_or_else(|| die_msg("model family missing snapshot_bytes callback"));
        f(with_logits)
    }
}

// ---- saved states ----

/// Writes the 32-byte SHA-256 saved-state identity digest of `m` into `out`.
///
/// # Safety
/// `m` must be a live registered model and `out` must be writable for 32 bytes.
pub unsafe extern "C" fn eremite_state_identity(m: *mut EremiteModel, out: *mut u8) {
    // SAFETY: Single engine thread computes and caches `m.identity`.
    unsafe {
        if (*m).identified == 0 {
            let mut settings = [0i64; IDENTITY_SETTINGS_MOST];
            let mut count = 0usize;
            settings[count] = i64::from((*m).opt.draft);
            count += 1;
            settings[count] = i64::from((*m).opt.lookup);
            count += 1;
            let ops = (*m).ops;
            let mut input = StateIdentity {
                family: (*ops).family,
                state_version: (*ops).state_version,
                dir: (*m).dir,
                state_tag: (*m).state_tag,
                takes_experts: 0,
                experts: ptr::null(),
                settings: ptr::null(),
                settings_count: 0,
            };
            let inkling2_ptr: *const ModelOps = &raw const inkling2_ops;
            let qwen4_ptr: *const ModelOps = &raw const qwen4_ops;
            let deepseek_ptr: *const ModelOps = &raw const deepseek_ops;
            if ops == inkling2_ptr {
                settings[count] = i64::from((*m).opt.family.inkling2.fp8_kv != 0);
                count += 1;
            } else if ops == qwen4_ptr {
                settings[count] = i64::from((*m).opt.family.qwen4.fp8_kv != 0);
                count += 1;
            } else if ops == deepseek_ptr {
                let d = (*m).opt.family.deepseek;
                let substitute = d.substitute.to_bits();
                settings[count] = i64::from(d.ced);
                count += 1;
                settings[count] = i64::from(d.prefill_prune);
                count += 1;
                settings[count] = i64::from(d.packed_state_rows != 0);
                count += 1;
                settings[count] = i64::from(substitute);
                count += 1;
                input.takes_experts = 1;
                input.experts = d.experts;
            }
            input.settings = settings.as_ptr();
            input.settings_count = count as c_int;
            state_identity_write(&raw const input, (&raw mut (*m).identity).cast::<u8>());
            (*m).identified = 1;
        }
        ptr::copy_nonoverlapping(
            (&raw const (*m).identity).cast::<u8>(),
            out,
            STATE_IDENTITY_BYTES,
        );
    }
}

// ---- running a model ----

/// Executes a prompt prefill over `tokens[from..n]` with optional cooperative `wait`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_prefill(
    m: *mut EremiteModel,
    s: *mut EremiteState,
    tokens: *const i32,
    n: c_int,
    from: c_int,
    replay: c_int,
    capture: c_int,
    captured: *mut *mut EremiteSnapshot,
    info: *mut EremitePrefillInfo,
    images: *const EremiteMedia,
    wait: *const PassWait,
) -> *const f32 {
    // SAFETY: Caller supplies valid model, state, token slice, and optional output pointers.
    unsafe {
        if !captured.is_null() {
            *captured = ptr::null_mut();
        }
        let ops = &*(*m).ops;
        let start = if replay != 0 && from > 0 {
            let replay_start_fn = ops
                .replay_start
                .unwrap_or_else(|| die_msg("model family missing replay_start callback"));
            replay_start_fn(from)
        } else {
            from
        };
        if let Some(set_media) = ops.set_prefill_media {
            let items = if images.is_null() {
                ptr::null()
            } else {
                (*images).items.cast_const()
            };
            let count = if images.is_null() { 0 } else { (*images).n };
            set_media(items, count);
        }
        let prefill_fn = ops
            .prefill
            .unwrap_or_else(|| die_msg("model family missing prefill callback"));
        let lg = prefill_fn(
            s,
            tokens,
            n,
            from,
            replay,
            capture,
            captured,
            ptr::null_mut(),
            wait,
        );
        if !info.is_null() {
            let mut p = ModelPlan {
                chunks: 1,
                tokens: n - start,
                decoder_tokens: n - start,
                ced_applied: 0,
                prune_applied: 0,
                prefix_tokens: 0,
            };
            if let Some(read_plan) = ops.read_last_plan {
                read_plan(&raw mut p);
            }
            *info = EremitePrefillInfo {
                chunks: p.chunks,
                tokens: p.tokens,
                decoder_tokens: p.decoder_tokens,
                ced_applied: p.ced_applied,
                prune_applied: p.prune_applied,
                prefix_tokens: p.prefix_tokens,
            };
        }
        lg
    }
}

/// Prefills `tokens[from..n]` into state `s` synchronously and returns the final row's logits.
///
/// # Safety
/// `m` must be a live stateful model, `s` a valid state of `m`, `tokens` readable for `n`,
/// and any non-null `captured`, `info`, or `images` pointers valid.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn eremite_prefill(
    m: *mut EremiteModel,
    s: *mut EremiteState,
    tokens: *const i32,
    n: c_int,
    from: c_int,
    replay: c_int,
    capture: c_int,
    captured: *mut *mut EremiteSnapshot,
    info: *mut EremitePrefillInfo,
    images: *const EremiteMedia,
) -> *const f32 {
    // SAFETY: Delegates to `run_prefill` without a cooperative wait.
    unsafe {
        require_states(m);
        run_prefill(
            m,
            s,
            tokens,
            n,
            from,
            replay,
            capture,
            captured,
            info,
            images,
            ptr::null(),
        )
    }
}

// ---- streams ----

/// Wait predicate returning non-zero once a call has been posted to stream `context`.
unsafe extern "C" fn stream_has_call(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to a live `EremiteStream`.
    unsafe { c_int::from((*context.cast::<EremiteStream>()).call != StreamCall::None) }
}

/// Returns whether `x`'s posted call is a decoding call (decode or verify).
#[inline]
unsafe fn has_decoding_call(x: *const EremiteStream) -> bool {
    // SAFETY: Caller supplies a live `EremiteStream`.
    unsafe { matches!((*x).call, StreamCall::Decode | StreamCall::Verify) }
}

/// Returns whether `x`'s started call waits for off-GPU background work.
unsafe fn is_background_waiting(x: *const EremiteStream) -> bool {
    // SAFETY: Caller supplies a live `EremiteStream`.
    unsafe {
        (*x).call != StreamCall::None
            && (*x).started != 0
            && pass_waiting_for((*x).pass) == PASS_WAIT_OTHER
            && pass_has_notify((*x).pass) != 0
            && pass_ready((*x).pass) == 0
    }
}

/// Returns whether `x` currently contends for the GPU or expert-read I/O.
#[inline]
unsafe fn is_contending(x: *const EremiteStream) -> bool {
    // SAFETY: Caller supplies a live `EremiteStream`.
    unsafe { (*x).call != StreamCall::None && !is_background_waiting(x) }
}

/// Returns whether `x` has work in flight on the GPU or reading experts rather than paused at a yield.
#[inline]
unsafe fn is_in_flight(x: *const EremiteStream) -> bool {
    // SAFETY: Caller supplies a live `EremiteStream`.
    unsafe {
        is_contending(x)
            && (*x).started != 0
            && (*x).waiting_for_turn == 0
            && (*x).calls_at_first_look == 0
            && (*x).checkpoint_pending == 0
    }
}

/// Returns whether same-model decoding calls posted by the wait's first look remain unfinished.
unsafe fn own_decoding_calls_remain(x: *mut EremiteStream) -> bool {
    // SAFETY: Runs on the engine thread inside `eremite_run_streams`.
    unsafe {
        let run = (*x).run;
        if run.is_null() {
            die_msg("a stream's pass waited outside eremite_run_streams");
        }
        if (*x).calls_at_first_look == 0 {
            (*x).calls_at_first_look = ptr::read(&raw const CALLS_POSTED);
        }
        let limit = (*x).calls_at_first_look;
        let count = (*run).count;
        for k in 0..count {
            let other = *(*run).streams.add(k as usize);
            if (*other).m == (*x).m && has_decoding_call(other) && (*other).call_number <= limit {
                return true;
            }
        }
        false
    }
}

/// Returns whether model `m` has at least one contending stream in `streams[..n]`.
unsafe fn model_is_contending(
    m: *const EremiteModel,
    streams: *const *mut EremiteStream,
    n: c_int,
) -> bool {
    // SAFETY: Caller supplies valid `streams[..n]`.
    unsafe {
        for k in 0..n {
            let s = *streams.add(k as usize);
            if (*s).m.cast_const() == m && is_contending(s) {
                return true;
            }
        }
        false
    }
}

/// Returns the earliest posted call number among contending streams of model `m`.
unsafe fn model_earliest_call(
    m: *const EremiteModel,
    streams: *const *mut EremiteStream,
    n: c_int,
) -> u64 {
    // SAFETY: Caller supplies valid `streams[..n]`.
    unsafe {
        let mut best = u64::MAX;
        for k in 0..n {
            let s = *streams.add(k as usize);
            if (*s).m.cast_const() == m && is_contending(s) && (*s).call_number < best {
                best = (*s).call_number;
            }
        }
        best
    }
}

/// Charges elapsed monotonic seconds up to `at` against the current turn owner.
unsafe fn charge_turn_owner(at: c_double) {
    // SAFETY: Single engine thread updates `TURN_OWNER` and `TURN_STARTED_AT`.
    unsafe {
        let owner = ptr::read(&raw const TURN_OWNER);
        let started = ptr::read(&raw const TURN_STARTED_AT);
        if !owner.is_null() && started > 0.0 {
            let dt = at - started;
            if dt > 0.0 {
                (*owner).fair_time += dt;
            }
            ptr::write(&raw mut TURN_STARTED_AT, at);
        }
    }
}

/// Rebases `fair_time` across all contending models so the lagging model sits at `0.0`.
unsafe fn rebase_fair_times(streams: *const *mut EremiteStream, n: c_int) {
    // SAFETY: Single engine thread walks `MODELS[..NMODELS]`.
    unsafe {
        let count = ptr::read(&raw const NMODELS);
        let mut found = false;
        let mut min_t = 0.0;
        for i in 0..count {
            let m = model_at(i);
            if !model_is_contending(m, streams, n) {
                continue;
            }
            if !found || (*m).fair_time < min_t {
                min_t = (*m).fair_time;
                found = true;
            }
        }
        if !found || min_t <= 0.0 {
            return;
        }
        for i in 0..count {
            let m = model_at(i);
            if !model_is_contending(m, streams, n) {
                continue;
            }
            (*m).fair_time -= min_t;
            if (*m).fair_time < 0.0 {
                (*m).fair_time = 0.0;
            }
        }
    }
}

/// Picks the contending model with the smallest `fair_time` (tie-broken by earliest call).
///
/// When `prefer_other` is non-null, yields to any other contending model whose `fair_time`
/// is at most `prefer_other`'s.
unsafe fn pick_lowest_fair_model(
    streams: *const *mut EremiteStream,
    n: c_int,
    prefer_other: *mut EremiteModel,
) -> *mut EremiteModel {
    // SAFETY: Single engine thread walks `MODELS[..NMODELS]`.
    unsafe {
        let count = ptr::read(&raw const NMODELS);
        let mut best: *mut EremiteModel = ptr::null_mut();
        let mut best_call = u64::MAX;
        for i in 0..count {
            let m = model_at(i);
            if m == prefer_other || !model_is_contending(m, streams, n) {
                continue;
            }
            let call = model_earliest_call(m, streams, n);
            if best.is_null()
                || (*m).fair_time < (*best).fair_time
                || ((*m).fair_time == (*best).fair_time && call < best_call)
            {
                best = m;
                best_call = call;
            }
        }
        if !prefer_other.is_null() {
            if !best.is_null() && (*best).fair_time <= (*prefer_other).fair_time {
                return best;
            }
            return prefer_other;
        }
        best
    }
}

/// Publishes each model's remaining measured GPU turn budget in seconds.
unsafe fn update_turn_budgets(streams: *const *mut EremiteStream, n: c_int) {
    // SAFETY: Single engine thread updates each model's `set_turn_budget` callback.
    unsafe {
        let count = ptr::read(&raw const NMODELS);
        let owner = ptr::read(&raw const TURN_OWNER);
        let mut peer_min = 0.0;
        let mut has_peer = false;
        if !owner.is_null() {
            for i in 0..count {
                let m = model_at(i);
                if m == owner || !model_is_contending(m, streams, n) {
                    continue;
                }
                if !has_peer || (*m).fair_time < peer_min {
                    peer_min = (*m).fair_time;
                    has_peer = true;
                }
            }
        }
        let owner_budget = if !owner.is_null() && has_peer && peer_min > (*owner).fair_time {
            peer_min - (*owner).fair_time
        } else {
            0.0
        };
        for i in 0..count {
            let m = model_at(i);
            if let Some(set_budget) = (*(*m).ops).set_turn_budget {
                set_budget(if m == owner { owner_budget } else { 0.0 });
            }
        }
    }
}

/// Synchronizes multi-model fairness state, peer pass counts, and turn budgets.
unsafe fn sync_fair_state(streams: *const *mut EremiteStream, n: c_int) {
    // SAFETY: Single engine thread maintains fairness fields across `MODELS[..NMODELS]`.
    unsafe {
        let mut contending_streams: c_int = 0;
        for k in 0..n {
            if is_contending(*streams.add(k as usize)) {
                contending_streams += 1;
            }
        }
        let other = if contending_streams > 1 {
            contending_streams - 1
        } else {
            0
        };
        let count = ptr::read(&raw const NMODELS);
        for i in 0..count {
            let m = model_at(i);
            if let Some(set_other) = (*(*m).ops).set_other_passes {
                set_other(other);
            }
        }

        let mut now_active = [false; MAX_MODELS];
        let mut active_models: c_int = 0;
        for i in 0..count {
            let active = model_is_contending(model_at(i), streams, n);
            now_active[i as usize] = active;
            if active {
                active_models += 1;
            }
        }

        if active_models <= 1 {
            ptr::write(&raw mut TURN_OWNER, ptr::null_mut());
            ptr::write(&raw mut TURN_STARTED_AT, 0.0);
            for i in 0..count {
                let m = model_at(i);
                (*m).fair_time = 0.0;
                (*m).fair_active = c_int::from(now_active[i as usize]);
            }
            update_turn_budgets(streams, n);
            return;
        }

        let mut kept = false;
        let mut kept_min = 0.0;
        for i in 0..count {
            let m = model_at(i);
            if (*m).fair_active != 0
                && now_active[i as usize]
                && (!kept || (*m).fair_time < kept_min)
            {
                kept_min = (*m).fair_time;
                kept = true;
            }
        }
        for i in 0..count {
            let m = model_at(i);
            let active = now_active[i as usize];
            if (*m).fair_active != 0 && active {
                if kept && kept_min > 0.0 {
                    (*m).fair_time -= kept_min;
                    if (*m).fair_time < 0.0 {
                        (*m).fair_time = 0.0;
                    }
                }
            } else if (*m).fair_active != 0 && !active {
                (*m).fair_time = 0.0;
                if ptr::read(&raw const TURN_OWNER) == m {
                    ptr::write(&raw mut TURN_OWNER, ptr::null_mut());
                }
            } else if (*m).fair_active == 0 && active {
                (*m).fair_time = 0.0;
            }
            (*m).fair_active = c_int::from(active);
        }
        rebase_fair_times(streams, n);

        let cur_owner = ptr::read(&raw const TURN_OWNER);
        let mut inflight_model: *mut EremiteModel = ptr::null_mut();
        let mut owner_inflight = false;
        for k in 0..n {
            let s = *streams.add(k as usize);
            if !is_in_flight(s) {
                continue;
            }
            if (*s).m == cur_owner {
                owner_inflight = true;
            }
            if inflight_model.is_null() {
                inflight_model = (*s).m;
            }
        }
        if !owner_inflight {
            let next_owner = if !inflight_model.is_null() {
                inflight_model
            } else {
                pick_lowest_fair_model(streams, n, ptr::null_mut())
            };
            ptr::write(&raw mut TURN_OWNER, next_owner);
        }
        if ptr::read(&raw const TURN_STARTED_AT) == 0.0 {
            ptr::write(&raw mut TURN_STARTED_AT, clock_now());
        }
        update_turn_budgets(streams, n);
    }
}

/// Marks `x`'s turn wait as `PASS_WAIT_OTHER` so the engine thread sleeps on peer reads.
unsafe fn set_wait_other(x: *mut EremiteStream) {
    // SAFETY: Caller supplies a live `EremiteStream`.
    unsafe {
        (*x).wait_for_turn.kind = PASS_WAIT_OTHER;
        pass_set_wait_kind((*x).pass, PASS_WAIT_OTHER);
    }
}

/// Clears `x`'s turn wait bookkeeping upon resuming execution.
unsafe fn end_turn_wait(x: *mut EremiteStream) {
    // SAFETY: Caller supplies a live `EremiteStream`.
    unsafe {
        (*x).calls_at_first_look = 0;
        (*x).work_at_first_look = 0;
        (*x).in_turn_wait = 0;
        (*x).waiting_for_turn = 0;
        (*x).wait_for_turn.kind = PASS_WAIT_GPU;
    }
}

/// Wait predicate enforcing intra-model decode priority and symmetric multi-model GPU turns.
unsafe extern "C" fn stream_may_go_on(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to a live `EremiteStream` polled inside `eremite_run_streams`.
    unsafe {
        let x = context.cast::<EremiteStream>();
        let m = (*x).m;
        let run = (*x).run;
        if run.is_null() {
            die_msg("a stream's pass waited outside eremite_run_streams");
        }

        if (*x).call == StreamCall::Prefill && own_decoding_calls_remain(x) {
            set_wait_other(x);
            return 0;
        }
        (*x).calls_at_first_look = 0;

        let owner = ptr::read(&raw const TURN_OWNER);
        if owner.is_null() {
            end_turn_wait(x);
            return 1;
        }
        if owner != m {
            (*x).waiting_for_turn = 1;
            (*x).in_turn_wait = 0;
            (*x).work_at_first_look = 0;
            set_wait_other(x);
            return 0;
        }
        if (*x).waiting_for_turn != 0 {
            update_turn_budgets((*run).streams, (*run).count);
            end_turn_wait(x);
            return 1;
        }

        let g = ptr::read(&raw const GPU);
        if (*x).in_turn_wait == 0 {
            (*x).in_turn_wait = 1;
            (*x).work_at_first_look = if g.is_null() {
                0
            } else {
                gpu_last_committed_rt(g)
            };
        }
        if (*x).work_at_first_look != 0 && gpu_has_finished_rt(g, (*x).work_at_first_look) == 0 {
            return 0;
        }

        let at = clock_now();
        charge_turn_owner(at);
        rebase_fair_times((*run).streams, (*run).count);
        let next = pick_lowest_fair_model((*run).streams, (*run).count, m);
        if next != m {
            ptr::write(&raw mut TURN_OWNER, next);
            ptr::write(&raw mut TURN_STARTED_AT, at);
            (*x).waiting_for_turn = 1;
            (*x).in_turn_wait = 0;
            (*x).work_at_first_look = 0;
            update_turn_budgets((*run).streams, (*run).count);
            set_wait_other(x);
            return 0;
        }
        update_turn_budgets((*run).streams, (*run).count);
        end_turn_wait(x);
        1
    }
}

/// Blocks until GPU command buffers committed before `x`'s turn checkpoint finish.
unsafe extern "C" fn wait_for_turn_work(context: *mut c_void) {
    // SAFETY: `context` points to a live `EremiteStream`.
    unsafe {
        let x = context.cast::<EremiteStream>();
        let work = (*x).work_at_first_look;
        let g = ptr::read(&raw const GPU);
        if work != 0 && !g.is_null() {
            gpu_wait_until_finished_rt(g, work);
        }
    }
}

/// Returns whether `x` is paused because another model currently owns the GPU turn.
#[inline]
unsafe fn waits_for_turn(x: *const EremiteStream) -> bool {
    // SAFETY: Single engine thread reads `TURN_OWNER` and `x`.
    unsafe {
        let owner = ptr::read(&raw const TURN_OWNER);
        !owner.is_null() && (*x).m != owner && !is_background_waiting(x)
    }
}

/// Wait predicate keeping a prefill paused until the caller acknowledges its SSD checkpoint.
unsafe extern "C" fn stream_checkpoint_done(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to a live `EremiteStream` for the duration of the wait.
    unsafe { c_int::from((*context.cast::<EremiteStream>()).checkpoint_pending == 0) }
}

/// Returns the stream owning `wait` when `wait` is a stream turn wait, or null.
#[inline]
unsafe fn stream_from_wait(wait: *const PassWait) -> *mut EremiteStream {
    if wait.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: Caller passes a valid `PassWait`; matching `ready` proves `context` is `*mut EremiteStream`.
    unsafe {
        let ready = (*wait).ready.map(|f| f as usize);
        if ready == Some(stream_may_go_on as *const () as usize) {
            (*wait).context.cast::<EremiteStream>()
        } else {
            ptr::null_mut()
        }
    }
}

/// Returns whether a completed prefill chunk at `committed_pos` will yield for an SSD checkpoint.
///
/// # Safety
/// `wait` must be null or a valid `PassWait` supplied to a model prefill entry point.
pub(crate) unsafe fn stream_prefill_needs_checkpoint(
    wait: *const PassWait,
    committed_pos: c_int,
) -> bool {
    // SAFETY: Resolves the owning stream only when `wait` belongs to a running stream.
    unsafe {
        let x = stream_from_wait(wait);
        !x.is_null()
            && (*x).checkpoint_after_pos > 0
            && committed_pos > (*x).from
            && committed_pos >= (*x).checkpoint_after_pos
            && committed_pos < (*x).n
    }
}

/// Records a GPU-synced completed prefill chunk at `committed_pos` and yields when a checkpoint is due.
///
/// # Safety
/// `wait` must be null or a valid `PassWait` supplied to a model prefill entry point on a stream pass.
pub(crate) unsafe fn stream_prefill_chunk_done(wait: *const PassWait, committed_pos: c_int) {
    // SAFETY: Runs on the stream coroutine stack while the owning stream remains alive.
    unsafe {
        let x = stream_from_wait(wait);
        if x.is_null() {
            return;
        }
        if committed_pos > (*x).prefill_completed_pos {
            (*x).prefill_completed_pos = committed_pos;
            let started = (*x).prefill_started_at;
            if started > 0.0 {
                (*x).prefill_completed_seconds = (clock_now() - started).max(0.0);
            }
        }
        if (*x).checkpoint_after_pos > 0
            && committed_pos > (*x).from
            && committed_pos >= (*x).checkpoint_after_pos
            && committed_pos < (*x).n
        {
            (*x).checkpoint_pending = 1;
            let checkpoint_wait = PassWait {
                ready: Some(stream_checkpoint_done),
                block: None,
                context: x.cast::<c_void>(),
                kind: PASS_WAIT_OTHER,
                notify: None,
            };
            pass_wait(&raw const checkpoint_wait);
        }
    }
}

/// Dispatches the currently posted call on stream `x`.
unsafe fn stream_run(x: *mut EremiteStream) {
    // SAFETY: Runs on `x`'s coroutine stack using raw pointers with no live `&mut` across yields.
    unsafe {
        let m = (*x).m;
        (*x).logits = ptr::null();
        match (*x).call {
            StreamCall::Prefill => {
                (*x).prefill_started_at = clock_now();
                (*x).logits = run_prefill(
                    m,
                    (*x).states[0],
                    (*x).tokens,
                    (*x).n,
                    (*x).from,
                    (*x).replay,
                    (*x).capture,
                    &raw mut (*x).captured,
                    &raw mut (*x).info,
                    (*x).images,
                    &raw const (*x).wait_for_turn,
                );
            }
            StreamCall::Decode => {
                (*x).logits = eremite_decode_rows(
                    m,
                    (&raw mut (*x).states).cast::<*mut EremiteState>(),
                    (&raw const (*x).row_tokens).cast::<i32>(),
                    (&raw const (*x).row_pos).cast::<i32>(),
                    (*x).count,
                );
            }
            StreamCall::Decide => {
                (*x).logits = run_decide(
                    m,
                    (*x).tokens,
                    (*x).n,
                    (*x).state_tokens,
                    (*x).question_ends,
                    (*x).questions,
                    (*x).logit_rows,
                    (*x).logit_ids,
                    (*x).count,
                    (*x).images,
                    &raw const (*x).wait_for_turn,
                );
            }
            StreamCall::Image => {
                let _ = run_image_generation(
                    m,
                    &raw const (*x).image_request,
                    &raw const (*x).wait_for_turn,
                    &raw const (*x).cancelled,
                    &raw mut (*x).image_result,
                );
            }
            StreamCall::Video => {
                let _ = run_video_generation(
                    m,
                    &raw const (*x).video_request,
                    &raw const (*x).wait_for_turn,
                    &raw const (*x).cancelled,
                    &raw mut (*x).video_result,
                );
            }
            StreamCall::Verify => {
                let rows = (*x).verify_rows;
                let mut drafts = (*x).drafts;
                let pos = (*x).pos;
                let state = (*x).states[0];
                let sampler = (*x).sampler;
                let q = if (*x).proposed != 0 {
                    ptr::null()
                } else {
                    let policy = (*(*m).ops).draft_policy(&(*m).opt, &(*sampler).sp);
                    let proposal =
                        eremite_propose_drafts(m, state, *rows, pos, rows.add(1), drafts, sampler);
                    drafts = policy.verification_prefix(drafts, &(*x).draft_choice);
                    (*x).drafts = drafts;
                    proposal
                };
                let lg = eremite_verify(m, state, rows.cast_const(), drafts + 1, pos);
                (*x).logits = lg;
                if !lg.is_null() {
                    (*x).next = eremite_sample_verify_drafts(
                        m,
                        lg,
                        rows.add(1).cast_const(),
                        drafts,
                        q,
                        sampler,
                        &raw mut (*x).accepted,
                    );
                    eremite_accept(m, state, rows.cast_const(), (*x).accepted + 1, pos);
                }
            }
            StreamCall::None | StreamCall::Quit => {}
        }
    }
}

/// Entry routine executing posted calls sequentially on one stream's coroutine stack.
unsafe extern "C" fn stream_body(argument: *mut c_void) {
    // SAFETY: `argument` points to the owning `EremiteStream` for the entire pass lifetime.
    unsafe {
        let x = argument.cast::<EremiteStream>();
        let pass_begin = (*(*(*x).m).ops)
            .pass_begin
            .unwrap_or_else(|| die_msg("model family missing pass_begin callback"));
        pass_begin();
        loop {
            let idle_wait = PassWait {
                ready: Some(stream_has_call),
                block: None,
                context: argument,
                kind: PASS_WAIT_OTHER,
                notify: None,
            };
            pass_wait(&raw const idle_wait);
            if (*x).call == StreamCall::Quit {
                break;
            }
            (*x).started = 1;
            stream_run(x);
            if let Some(release_fn) = (*(*(*x).m).ops).pass_release {
                release_fn();
            }
            (*x).call = StreamCall::None;
            (*x).started = 0;
            (*x).checkpoint_after_pos = 0;
            (*x).checkpoint_pending = 0;
            (*x).finished = 1;
        }
        let pass_end = (*(*(*x).m).ops)
            .pass_end
            .unwrap_or_else(|| die_msg("model family missing pass_end callback"));
        pass_end();
    }
}

/// Allocates a cooperative execution stream bound to model `m`.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_stream_new(m: *mut EremiteModel) -> *mut EremiteStream {
    // SAFETY: Allocates zeroed `EremiteStream` and attaches a family coroutine pass.
    unsafe {
        let x = xmalloc(size_of::<EremiteStream>()).cast::<EremiteStream>();
        (*x).m = m;
        (*x).wait_for_turn = PassWait {
            ready: Some(stream_may_go_on),
            block: Some(wait_for_turn_work),
            context: x.cast::<c_void>(),
            kind: PASS_WAIT_GPU,
            notify: None,
        };
        let pass_new_fn = (*(*m).ops)
            .pass_new
            .unwrap_or_else(|| die_msg("model family missing pass_new callback"));
        (*x).pass = pass_new_fn(stream_body, x.cast::<c_void>());
        x
    }
}

/// Stops and frees a stream that has no posted call.
///
/// # Safety
/// `x` must be null or a live idle [`EremiteStream`] returned by [`eremite_stream_new`].
pub unsafe extern "C" fn eremite_stream_free(x: *mut EremiteStream) {
    if x.is_null() {
        return;
    }
    // SAFETY: Terminates coroutine cleanly, frees pass stack, media results, and stream struct.
    unsafe {
        (*x).call = StreamCall::Quit;
        pass_run((*x).pass);
        pass_free((*x).pass);
        eremite_image_result_free(&raw mut (*x).image_result);
        eremite_video_result_free(&raw mut (*x).video_result);
        libc::free(x.cast::<c_void>());
    }
}

/// Marks `call` posted on stream `x` with the next monotonic call sequence number.
#[inline]
unsafe fn post_call(x: *mut EremiteStream, call: StreamCall) {
    // SAFETY: Single engine thread updates `CALLS_POSTED` and `x`.
    unsafe {
        let next_number = ptr::read(&raw const CALLS_POSTED) + 1;
        ptr::write(&raw mut CALLS_POSTED, next_number);
        (*x).call = call;
        (*x).call_number = next_number;
    }
}

/// Posts a prompt prefill call onto stream `x`.
///
/// # Safety
/// `x` must be idle and bound to a stateful model; pointer arguments must stay valid until
/// the call completes.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn eremite_stream_prefill(
    x: *mut EremiteStream,
    s: *mut EremiteState,
    tokens: *const i32,
    n: c_int,
    from: c_int,
    replay: c_int,
    capture: c_int,
    images: *const EremiteMedia,
) {
    // SAFETY: Caller supplies an idle stream and valid call parameters.
    unsafe {
        require_states((*x).m);
        (*x).states[0] = s;
        (*x).tokens = tokens;
        (*x).n = n;
        (*x).from = from;
        (*x).replay = replay;
        (*x).capture = capture;
        (*x).images = images;
        (*x).captured = ptr::null_mut();
        (*x).prefill_started_at = 0.0;
        (*x).prefill_completed_pos = from;
        (*x).prefill_completed_seconds = 0.0;
        (*x).checkpoint_after_pos = 0;
        (*x).checkpoint_pending = 0;
        post_call(x, StreamCall::Prefill);
    }
}

/// Arms a mid-prefill checkpoint yield once a completed chunk reaches `pos`, or disables it when `pos <= 0`.
///
/// # Safety
/// `x` must point to a live `EremiteStream`.
pub unsafe extern "C" fn eremite_stream_set_checkpoint_after(x: *mut EremiteStream, pos: c_int) {
    // SAFETY: Single engine thread updates the stream's checkpoint threshold.
    unsafe {
        (*x).checkpoint_after_pos = pos.max(0);
    }
}

/// Returns the highest prompt position completed across all layers on stream `x`.
///
/// # Safety
/// `x` must point to a live `EremiteStream`.
pub unsafe extern "C" fn eremite_stream_prefill_completed(x: *const EremiteStream) -> c_int {
    // SAFETY: Single engine thread reads the stream's completed chunk position.
    unsafe { (*x).prefill_completed_pos }
}

/// Returns the elapsed prefill wall seconds when the latest all-layer chunk completed on stream `x`.
///
/// # Safety
/// `x` must point to a live `EremiteStream`.
pub unsafe extern "C" fn eremite_stream_prefill_completed_seconds(
    x: *const EremiteStream,
) -> c_double {
    // SAFETY: Single engine thread reads the stream's completed chunk duration.
    unsafe { (*x).prefill_completed_seconds }
}

/// Returns non-zero while stream `x` is paused at a completed chunk awaiting an SSD checkpoint.
///
/// # Safety
/// `x` must point to a live `EremiteStream`.
pub unsafe extern "C" fn eremite_stream_checkpoint_pending(x: *const EremiteStream) -> c_int {
    // SAFETY: Single engine thread reads the stream's checkpoint wait flag.
    unsafe { (*x).checkpoint_pending }
}

/// Resumes a checkpoint-paused stream `x` and sets the next checkpoint threshold to `next_pos` (`<= 0` disables).
///
/// # Safety
/// `x` must point to a live `EremiteStream`.
pub unsafe extern "C" fn eremite_stream_ack_checkpoint(x: *mut EremiteStream, next_pos: c_int) {
    // SAFETY: Single engine thread clears the wait flag and updates the next threshold.
    unsafe {
        (*x).checkpoint_after_pos = next_pos.max(0);
        (*x).checkpoint_pending = 0;
    }
}

/// Posts a batched single-token decode call onto stream `x`.
///
/// # Safety
/// `x` must be idle and bound to a stateful model; `states`, `tokens`, and `pos` must be
/// readable for `count` (`1..=16`) entries.
pub unsafe extern "C" fn eremite_stream_decode_rows(
    x: *mut EremiteStream,
    states: *mut *mut EremiteState,
    tokens: *const i32,
    pos: *const i32,
    count: c_int,
) {
    // SAFETY: Validates `count` against `STREAM_ROWS` before copying into `x`.
    unsafe {
        require_states((*x).m);
        if count < 1 || (count as usize) > STREAM_ROWS {
            die_msg(&format!(
                "a stream's decoding call takes 1 to {STREAM_ROWS} rows"
            ));
        }
        let n = count as usize;
        ptr::copy_nonoverlapping(
            states,
            (&raw mut (*x).states).cast::<*mut EremiteState>(),
            n,
        );
        ptr::copy_nonoverlapping(tokens, (&raw mut (*x).row_tokens).cast::<i32>(), n);
        ptr::copy_nonoverlapping(pos, (&raw mut (*x).row_pos).cast::<i32>(), n);
        (*x).count = count;
        post_call(x, StreamCall::Decode);
    }
}

/// Posts a decision model scoring call onto stream `x`.
///
/// # Safety
/// `x` must be idle and bound to a decision model; pointer arguments must stay valid until
/// the call completes.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn eremite_stream_decide(
    x: *mut EremiteStream,
    tokens: *const i32,
    n: c_int,
    state_tokens: c_int,
    question_ends: *const i32,
    questions: c_int,
    rows: *const i32,
    ids: *const i32,
    count: c_int,
    images: *const EremiteMedia,
) {
    // SAFETY: Caller supplies an idle decision stream and live arguments.
    unsafe {
        if (*(*(*x).m).ops).decide.is_none() {
            let dir = cstr_text((*(*x).m).dir);
            die_msg(&format!("{dir}: not a decision model"));
        }
        (*x).tokens = tokens;
        (*x).n = n;
        (*x).state_tokens = state_tokens;
        (*x).question_ends = question_ends;
        (*x).questions = questions;
        (*x).logit_rows = rows;
        (*x).logit_ids = ids;
        (*x).count = count;
        (*x).images = images;
        post_call(x, StreamCall::Decide);
    }
}

/// Posts an image generation or editing call onto stream `x`.
///
/// # Safety
/// `x` must be idle and bound to an image model; `request` and referenced data must stay
/// valid until the call completes.
pub unsafe extern "C" fn eremite_stream_generate_image(
    x: *mut EremiteStream,
    request: *const EremiteImageRequest,
) {
    // SAFETY: Caller supplies an idle image stream and valid request.
    unsafe {
        if (*(*(*x).m).ops).generate_image.is_none() {
            let dir = cstr_text((*(*x).m).dir);
            die_msg(&format!("{dir}: not an image model"));
        }
        eremite_image_result_free(&raw mut (*x).image_result);
        (*x).image_request = *request;
        (*x).cancelled.store(0, Ordering::Release);
        post_call(x, StreamCall::Image);
    }
}

/// Posts an audio-video generation call onto stream `x`.
///
/// # Safety
/// `x` must be idle and bound to a video model; `request` and referenced data must stay
/// valid until the call completes.
pub unsafe extern "C" fn eremite_stream_generate_video(
    x: *mut EremiteStream,
    request: *const EremiteVideoRequest,
) {
    // SAFETY: Caller supplies an idle video stream and valid request.
    unsafe {
        if (*(*(*x).m).ops).generate_video.is_none() {
            let dir = cstr_text((*(*x).m).dir);
            die_msg(&format!("{dir}: not a video model"));
        }
        eremite_video_result_free(&raw mut (*x).video_result);
        (*x).video_request = *request;
        (*x).cancelled.store(0, Ordering::Release);
        post_call(x, StreamCall::Video);
    }
}

/// Requests cooperative cancellation of `x`'s running call at its next layer boundary.
///
/// # Safety
/// `x` must be null or point to a live [`EremiteStream`].
pub unsafe extern "C" fn eremite_stream_cancel(x: *mut EremiteStream) {
    if !x.is_null() {
        // SAFETY: Atomic store is safe on a live stream.
        unsafe { (*x).cancelled.store(1, Ordering::Release) };
    }
}

/// Classifies what active streams wait for when no stream can immediately resume.
unsafe fn streams_wait_for(streams: *const *mut EremiteStream, n: c_int) -> c_int {
    // SAFETY: Caller supplies valid `streams[..n]`.
    unsafe {
        let mut reads = false;
        for k in 0..n {
            let s = *streams.add(k as usize);
            if (*s).call == StreamCall::None || waits_for_turn(s) {
                continue;
            }
            let kind = pass_waiting_for((*s).pass);
            if kind == PASS_WAIT_GPU {
                return THREAD_WAIT_GPU;
            }
            reads |= kind == PASS_WAIT_READ;
        }
        if reads {
            THREAD_WAIT_READ
        } else {
            THREAD_WAIT_OTHER
        }
    }
}

/// Associates or clears the active [`StreamRun`] across `streams[..n]`.
unsafe fn set_stream_run(streams: *const *mut EremiteStream, n: c_int, run: *const StreamRun) {
    // SAFETY: Caller supplies valid `streams[..n]`.
    unsafe {
        for k in 0..n {
            (*(*streams.add(k as usize))).run = run;
        }
    }
}

/// Advances `streams[..n]` cooperatively until one call finishes, none are posted, or woken.
///
/// Returns the finished stream's index in `0..n`, or `-1` when idle or woken by [`eremite_wake`].
///
/// # Safety
/// When `n > 0`, `streams` must point to `n` live [`EremiteStream`] pointers on the engine thread.
pub unsafe extern "C" fn eremite_run_streams(
    streams: *const *mut EremiteStream,
    n: c_int,
) -> c_int {
    // SAFETY: Single engine thread schedules cooperative passes strictly via raw pointers.
    unsafe {
        let stream_count = if n > 0 { n as usize } else { 0 };
        let run = StreamRun { streams, count: n };
        set_stream_run(streams, n, &raw const run);
        sync_fair_state(streams, n);

        let mut stack_waiting = [ptr::null_mut::<Pass>(); STACK_WAITING_CAP];
        let mut heap_waiting = if stream_count > STACK_WAITING_CAP {
            vec![ptr::null_mut::<Pass>(); stream_count]
        } else {
            Vec::new()
        };
        let waiting_ptr = if stream_count > STACK_WAITING_CAP {
            heap_waiting.as_mut_ptr()
        } else {
            stack_waiting.as_mut_ptr()
        };

        let mut finished: c_int = -1;
        loop {
            let mut ran = false;
            let owner_before = ptr::read(&raw const TURN_OWNER);
            let mut k: c_int = 0;
            while k < n && finished < 0 {
                let first = ptr::read(&raw const RUN_STREAMS_FIRST);
                let i = (first.wrapping_add(k as u32) % (n as u32)) as c_int;
                let x = *streams.add(i as usize);
                if !waits_for_turn(x) {
                    if pass_ready((*x).pass) != 0 {
                        set_thread_state(THREAD_PASS);
                        pass_resume((*x).pass);
                        ran = true;
                        if (*x).finished == 0 && is_background_waiting(x) {
                            charge_turn_owner(clock_now());
                            sync_fair_state(streams, n);
                        }
                    }
                    if (*x).finished != 0 {
                        (*x).finished = 0;
                        ptr::write(&raw mut RUN_STREAMS_FIRST, (i as u32).wrapping_add(1));
                        finished = i;
                    }
                }
                k += 1;
            }
            let checkpoint_needed =
                (0..n).any(|idx| (*(*streams.add(idx as usize))).checkpoint_pending != 0);
            if finished >= 0 || checkpoint_needed || WOKEN.swap(0, Ordering::SeqCst) != 0 {
                break;
            }
            if ran || ptr::read(&raw const TURN_OWNER) != owner_before {
                continue;
            }
            let mut count: c_int = 0;
            for idx in 0..n {
                let s = *streams.add(idx as usize);
                if (*s).call != StreamCall::None && !waits_for_turn(s) {
                    *waiting_ptr.add(count as usize) = (*s).pass;
                    count += 1;
                }
            }
            if count == 0 {
                break;
            }
            set_thread_state(streams_wait_for(streams, n));
            let wake_event = WAKE.load(Ordering::Acquire);
            if pass_wait_for_any(waiting_ptr.cast_const(), count, wake_event) == 0 {
                die_msg("the streams' calls wait for each other: none can go on");
            }
        }

        charge_turn_owner(clock_now());
        ptr::write(&raw mut TURN_STARTED_AT, 0.0);
        set_thread_state(THREAD_OUTSIDE);
        set_stream_run(streams, n, ptr::null());
        finished
    }
}

/// Signals [`eremite_run_streams`] to return `-1` promptly. Safe to call from any thread.
pub extern "C" fn eremite_wake() {
    WOKEN.store(1, Ordering::SeqCst);
    let event = WAKE.load(Ordering::Acquire);
    if !event.is_null() {
        // SAFETY: `WAKE` holds a live `ThreadsEvent` once initialized.
        unsafe { threads_event_signal(event) };
    }
}

/// Returns the logits pointer produced by `x`'s most recently finished call.
///
/// # Safety
/// `x` must point to a live [`EremiteStream`].
pub unsafe extern "C" fn eremite_stream_logits(x: *const EremiteStream) -> *const f32 {
    // SAFETY: Caller supplies a live stream.
    unsafe { (*x).logits }
}

/// Moves `x`'s finished image generation result into `out`, returning `1` if `out.data` is set.
///
/// # Safety
/// `x` must point to a live stream and `out` must be writable.
pub unsafe extern "C" fn eremite_stream_image_result(
    x: *mut EremiteStream,
    out: *mut EremiteImageResult,
) -> c_int {
    // SAFETY: Transfers ownership of `image_result.data` to `out` and zeroes `x.image_result`.
    unsafe {
        *out = (*x).image_result;
        (*x).image_result = EremiteImageResult::default();
        c_int::from(!(*out).data.is_null())
    }
}

/// Moves `x`'s finished video generation result into `out`, returning `1` if `out.data` is set.
///
/// # Safety
/// `x` must point to a live stream and `out` must be writable.
pub unsafe extern "C" fn eremite_stream_video_result(
    x: *mut EremiteStream,
    out: *mut EremiteVideoResult,
) -> c_int {
    // SAFETY: Transfers ownership of `video_result.data` to `out` and zeroes `x.video_result`.
    unsafe {
        *out = (*x).video_result;
        (*x).video_result = EremiteVideoResult::default();
        c_int::from(!(*out).data.is_null())
    }
}

/// Returns extra average per-layer rows recomputed when replaying at position `k`, or `-1`.
///
/// # Safety
/// `m` must be a live stateful model.
pub unsafe extern "C" fn eremite_replay_rows(m: *const EremiteModel, k: c_int) -> c_int {
    // SAFETY: Caller supplies a valid stateful model.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .replay_rows
            .unwrap_or_else(|| die_msg("model family missing replay_rows callback"));
        f(k)
    }
}

/// Decodes one token for each of `count` states simultaneously and returns `count` logit rows.
///
/// # Safety
/// `m` must be a live stateful model; `states`, `tokens`, and `pos` must be readable for `count`.
pub unsafe extern "C" fn eremite_decode_rows(
    m: *mut EremiteModel,
    states: *mut *mut EremiteState,
    tokens: *const i32,
    pos: *const i32,
    count: c_int,
) -> *const f32 {
    // SAFETY: Caller supplies valid model and decode batch arrays.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .decode_rows
            .unwrap_or_else(|| die_msg("model family missing decode_rows callback"));
        f(states.cast_const(), tokens, pos, count)
    }
}

/// Proposes `n` draft tokens after `token` at `pos` of `s`, returning proposal probabilities or null.
///
/// # Safety
/// `m` must be a live stateful model, `s` a valid state, `drafts` writable for `n`, and `sampler` live.
pub unsafe extern "C" fn eremite_propose_drafts(
    m: *mut EremiteModel,
    s: *mut EremiteState,
    token: i32,
    pos: c_int,
    drafts: *mut i32,
    n: c_int,
    sampler: *mut EremiteSampler,
) -> *const c_double {
    // SAFETY: Caller supplies valid model, state, draft output buffer, and sampler.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .propose_drafts
            .unwrap_or_else(|| die_msg("model family missing propose_drafts callback"));
        f(s, token, pos, drafts, n, &raw mut (*sampler).sp)
    }
}

/// Verifies `count` consecutive rows starting at `pos` of `s` and returns `count` logit rows.
///
/// # Safety
/// `m` must be a live stateful model, `s` a valid state, and `rows` readable for `count`.
pub unsafe extern "C" fn eremite_verify(
    m: *mut EremiteModel,
    s: *mut EremiteState,
    rows: *const i32,
    count: c_int,
    pos: c_int,
) -> *const f32 {
    // SAFETY: Caller supplies valid model, state, and verification tokens.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .verify
            .unwrap_or_else(|| die_msg("model family missing verify callback"));
        f(s, rows, count, pos)
    }
}

/// Commits the first `n` verified rows starting at `pos` into state `s`.
///
/// # Safety
/// `m` must be a live stateful model, `s` a valid state, and `rows` readable for `n`.
pub unsafe extern "C" fn eremite_accept(
    m: *mut EremiteModel,
    s: *mut EremiteState,
    rows: *const i32,
    n: c_int,
    pos: c_int,
) {
    // SAFETY: Caller supplies valid model, state, and accepted token prefix.
    unsafe {
        require_states(m);
        let f = (*(*m).ops)
            .accept
            .unwrap_or_else(|| die_msg("model family missing accept callback"));
        f(s, rows, n, pos);
    }
}

// ---- sampling ----

/// Allocates a new sampler for the given parameters, or returns null when invalid.
pub extern "C" fn eremite_sampler_new(
    temperature: c_double,
    top_p: c_double,
    top_k: c_int,
    seed: u64,
    seed_set: c_int,
) -> *mut EremiteSampler {
    let mut sp = Sampler {
        temperature,
        top_p,
        seed: [0; 3],
        top_k,
        ..Sampler::default()
    };
    if !sp.is_valid() {
        return ptr::null_mut();
    }
    if seed_set != 0 {
        sp.set_seed(seed);
    } else {
        // SAFETY: Populates the 6-byte RNG seed with OS randomness.
        unsafe {
            arc4random_buf(
                (&raw mut sp.seed).cast::<c_void>(),
                size_of::<[core::ffi::c_ushort; 3]>(),
            );
        }
    }
    Box::into_raw(Box::new(EremiteSampler {
        sp,
        seen_generated: Vec::new(),
        seen_prompt: Vec::new(),
    }))
}

/// Configures `min_p`, `presence_penalty`, and `repetition_penalty` on `s`, returning `1` when valid.
///
/// # Safety
/// `s` must point to a live, exclusively accessible `EremiteSampler`.
pub unsafe extern "C" fn eremite_sampler_set_penalties(
    s: *mut EremiteSampler,
    min_p: c_double,
    presence_penalty: c_double,
    repetition_penalty: c_double,
) -> c_int {
    if s.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies an exclusively accessible live sampler pointer.
    let sampler = unsafe { &mut *s };
    let candidate = Sampler {
        min_p,
        presence_penalty,
        repetition_penalty,
        ..sampler.sp
    };
    if !candidate.is_valid() {
        return 0;
    }
    sampler.sp = candidate;
    1
}

/// Records prompt tokens in `s` when `repetition_penalty` is active.
///
/// # Safety
/// `s` must be live and `tokens` must cover `count` elements when `count > 0`.
pub unsafe extern "C" fn eremite_sampler_note_prompt(
    s: *mut EremiteSampler,
    tokens: *const i32,
    count: usize,
) {
    if s.is_null() || tokens.is_null() || count == 0 {
        return;
    }
    // SAFETY: Caller guarantees live sampler and readable `tokens[..count]`.
    let (sampler, slice) = unsafe { (&mut *s, core::slice::from_raw_parts(tokens, count)) };
    if sampler.sp.repetition_penalty == NEUTRAL_REPETITION_PENALTY {
        return;
    }
    for &tok in slice {
        bitset_mark(&mut sampler.seen_prompt, &mut sampler.sp.seen_vocab, tok);
    }
    sampler.equalize_bitset_lengths();
}

/// Records one generated token in `s` when presence or repetition penalty is active.
///
/// # Safety
/// `s` must be live and exclusively accessible.
pub unsafe extern "C" fn eremite_sampler_note_token(s: *mut EremiteSampler, token: i32) {
    if s.is_null() {
        return;
    }
    // SAFETY: Caller guarantees an exclusively accessible live sampler pointer.
    let sampler = unsafe { &mut *s };
    if !sampler.sp.has_penalties() {
        return;
    }
    bitset_mark(
        &mut sampler.seen_generated,
        &mut sampler.sp.seen_vocab,
        token,
    );
    sampler.equalize_bitset_lengths();
}

/// Frees a sampler created by [`eremite_sampler_new`].
///
/// # Safety
/// `s` must be null or returned by [`eremite_sampler_new`] and not yet freed.
pub unsafe extern "C" fn eremite_sampler_free(s: *mut EremiteSampler) {
    if !s.is_null() {
        // SAFETY: Reclaims the owned box allocated by `eremite_sampler_new`.
        unsafe { drop(Box::from_raw(s)) };
    }
}

/// Samples one token from a vocabulary row of `logits` using `s`.
///
/// # Safety
/// `m` and `s` must be live; `logits` must cover `eremite_vocab_size(m)` floats.
pub unsafe extern "C" fn eremite_sample(
    m: *const EremiteModel,
    logits: *const f32,
    s: *mut EremiteSampler,
) -> i32 {
    // SAFETY: Caller supplies live model, logits row, and sampler.
    unsafe {
        let vocab = eremite_vocab_size(m);
        sample_token(logits, vocab, &raw mut (*s).sp)
    }
}

/// Verifies `n` drafts against `n + 1` rows of target logits and returns the next token.
///
/// # Safety
/// `m`, `s`, and `accepted` must be live; `logits` must hold `(n + 1) * vocab` floats;
/// `drafts` must hold `n` tokens; `q` must be null or hold `n * vocab` doubles.
pub unsafe extern "C" fn eremite_sample_verify_drafts(
    m: *const EremiteModel,
    logits: *const f32,
    drafts: *const i32,
    n: c_int,
    q: *const c_double,
    s: *mut EremiteSampler,
    accepted: *mut c_int,
) -> i32 {
    // SAFETY: Caller guarantees valid logit rows, drafts, optional proposal probabilities, and sampler.
    unsafe {
        let vocab = eremite_vocab_size(m);
        sample_verify_sampled_drafts(
            logits,
            vocab,
            drafts,
            n,
            q,
            (*(*m).ops).is_stop_token,
            &raw mut (*s).sp,
            accepted,
        )
    }
}

// ---- context-copy drafts ----

/// Allocates a context lookup table for up to `capacity` tokens, or returns null.
pub extern "C" fn eremite_lookup_new(capacity: c_int) -> *mut EremiteLookup {
    context_lookup_new(capacity)
}

/// Frees a context lookup table created by [`eremite_lookup_new`].
///
/// # Safety
/// `x` must be null or returned by [`eremite_lookup_new`] and not yet freed.
pub unsafe extern "C" fn eremite_lookup_free(x: *mut EremiteLookup) {
    // SAFETY: Delegates directly to `context_lookup_free`.
    unsafe { context_lookup_free(x) };
}

/// Appends `n` committed tokens to lookup `x`, returning `0` if full or invalid.
///
/// # Safety
/// `x` may be null; when `n > 0`, `tokens` must be readable for `n` entries.
pub unsafe extern "C" fn eremite_lookup_append(
    x: *mut EremiteLookup,
    tokens: *const i32,
    n: c_int,
) -> c_int {
    // SAFETY: Delegates directly to `context_lookup_append`.
    unsafe { context_lookup_append(x, tokens, n) }
}

/// Writes up to `max` context-copy draft tokens into `drafts` and returns the count written.
///
/// # Safety
/// `x` may be null; `drafts` must be writable for up to `max` entries when proposals exist.
pub unsafe extern "C" fn eremite_lookup_propose(
    x: *const EremiteLookup,
    max: c_int,
    drafts: *mut i32,
) -> c_int {
    // SAFETY: Only copies when `d.count > 0`, avoiding null-pointer memcpy on empty drafts.
    unsafe {
        let d = context_lookup_propose(x, max);
        if d.count > 0 {
            ptr::copy_nonoverlapping(d.tokens.as_ptr(), drafts, d.count as usize);
        }
        d.count
    }
}

/// Allocates and initializes an adaptive draft-count selector.
pub extern "C" fn eremite_draft_choice_new() -> *mut EremiteDraftChoice {
    let x = xmalloc(size_of::<DraftChoice>()).cast::<DraftChoice>();
    // SAFETY: `x` is freshly allocated and sized for one `DraftChoice`.
    unsafe { ptr::write(x, DraftChoice::new()) };
    x
}

/// Frees an adaptive draft-count selector.
///
/// # Safety
/// `x` must be null or returned by `eremite_draft_choice_new` and not yet freed.
pub unsafe extern "C" fn eremite_draft_choice_free(x: *mut EremiteDraftChoice) {
    // SAFETY: Matches allocation by `xmalloc`.
    unsafe { libc::free(x.cast::<c_void>()) };
}

/// Returns the next speculative draft count in `0..=most`.
///
/// # Safety
/// `x` must point to a live initialized `EremiteDraftChoice`.
pub unsafe extern "C" fn eremite_draft_choice_next_count(
    x: *mut EremiteDraftChoice,
    most: c_int,
) -> c_int {
    // SAFETY: Caller supplies a live, exclusively accessed `DraftChoice`.
    unsafe { (*x).next_count(most) }
}

/// Records one verification pass with `count` drafts, `kept` accepted, lasting `seconds`.
///
/// # Safety
/// `x` must point to a live initialized `EremiteDraftChoice`.
pub unsafe extern "C" fn eremite_draft_choice_record_pass(
    x: *mut EremiteDraftChoice,
    count: c_int,
    kept: c_int,
    seconds: c_double,
) {
    // SAFETY: Caller supplies a live, exclusively accessed `DraftChoice`.
    unsafe { (*x).record_pass(count, kept, seconds) };
}

// ---- images and audio alignment ----

/// Decodes and preprocesses `n` encoded prompt media inputs for `m`.
///
/// Returns null and writes a NUL-terminated error message into `message[..cap]` on failure.
///
/// # Safety
/// `m` must be live; when `n > 0`, `data` and `len` must cover `n` readable entries;
/// `message` must be writable for `cap` bytes when `cap > 0`.
pub unsafe extern "C" fn eremite_media_open(
    m: *mut EremiteModel,
    data: *const *const u8,
    len: *const usize,
    n: c_int,
    message: *mut c_char,
    cap: usize,
) -> *mut EremiteMedia {
    // SAFETY: Allocates and preprocesses each media item, releasing partial results on failure.
    unsafe {
        let ops = &*(*m).ops;
        let (Some(_encode_fn), Some(prepare_fn)) = (ops.encode_media, ops.prepare_media) else {
            write_c_str(message, cap, b"this model has no media encoder");
            return ptr::null_mut();
        };
        let x = xmalloc(size_of::<EremiteMedia>()).cast::<EremiteMedia>();
        (*x).m = m;
        let alloc_count = if n > 0 { n as usize } else { 0 };
        (*x).items = xmalloc(alloc_count * size_of::<Media>()).cast::<Media>();
        (*x).n = 0;
        for i in 0..n {
            let mut why: *const c_char = ptr::null();
            let idx = i as usize;
            let ok = prepare_fn(
                (*m).dir,
                (*x).items.add(idx),
                (*data.add(idx)).cast::<c_void>(),
                *len.add(idx),
                &raw mut why,
            );
            if ok == 0 {
                let reason = cstr_text(why);
                let text = format!("media {}: {reason}", i + 1);
                write_c_str(message, cap, text.as_bytes());
                eremite_media_close(x);
                return ptr::null_mut();
            }
            (*x).n = i + 1;
        }
        x
    }
}

/// Replaces media placeholder tokens in `input[..n]` with negative feature-span keys in `out[..max]`.
///
/// # Safety
/// `x` must be live; `input` must cover `n` entries when `n > 0`; `out` must cover `max` entries
/// when `max > 0` and non-null.
pub unsafe extern "C" fn eremite_media_expand(
    x: *mut EremiteMedia,
    input: *const i32,
    n: c_int,
    out: *mut i32,
    max: c_int,
) -> c_int {
    // SAFETY: Caller supplies live media container and valid prompt slices.
    unsafe {
        let m = (*x).m;
        let token = tokenizer_require_added((*m).tk, (*(*m).ops).media_token);
        media_expand_prompt(input, n, (*x).items, (*x).n, out, max, token)
    }
}

/// Encodes all media items overlapping positions from `from` onward, returning count encoded or `-1`.
///
/// # Safety
/// `x` must be a live [`EremiteMedia`] returned by [`eremite_media_open`].
pub unsafe extern "C" fn eremite_media_encode(x: *mut EremiteMedia, from: c_int) -> c_int {
    // SAFETY: `eremite_media_open` already verified `encode_media` is present.
    unsafe {
        let encode_fn = (*(*(*x).m).ops)
            .encode_media
            .unwrap_or_else(|| die_msg("model family missing encode_media callback"));
        let mut encoded: c_int = 0;
        for i in 0..(*x).n {
            let item = (*x).items.add(i as usize);
            if (*item).start + media_span_length(item) > from {
                if encode_fn(item) == 0 {
                    return -1;
                }
                encoded += 1;
            }
        }
        encoded
    }
}

/// Unbinds and frees all preprocessed and encoded media items held by `x`.
///
/// # Safety
/// `x` must be null or returned by [`eremite_media_open`] and not yet freed.
pub unsafe extern "C" fn eremite_media_close(x: *mut EremiteMedia) {
    if x.is_null() {
        return;
    }
    // SAFETY: Clears model prefill media binding before freeing items and container.
    unsafe {
        if let Some(set_media) = (*(*(*x).m).ops).set_prefill_media {
            set_media(ptr::null(), 0);
        }
        for i in 0..(*x).n {
            media_free((*x).items.add(i as usize));
        }
        libc::free((*x).items.cast::<c_void>());
        libc::free(x.cast::<c_void>());
    }
}

/// Returns non-zero when model `m` supports word-level audio timestamp alignment.
///
/// # Safety
/// `m` must be null or point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_can_align_audio(m: *const EremiteModel) -> c_int {
    if m.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies a live registered model.
    unsafe {
        let ops = &*(*m).ops;
        let (Some(can_fn), Some(_align_fn)) = (ops.can_align_audio, ops.align_audio) else {
            return 0;
        };
        can_fn((*m).dir)
    }
}

/// Aligns UTF-8 `transcript[..transcript_len]` against `audio_data[..audio_len]`.
///
/// Returns `1` on success with heap-allocated words in `*out_words` (freed with
/// [`eremite_audio_words_free`]), or `0` with an error string written into `error`.
///
/// # Safety
/// Non-null input pointers must cover their stated byte lengths; non-null output pointers
/// must be writable.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn eremite_align_audio(
    m: *mut EremiteModel,
    audio_data: *const u8,
    audio_len: usize,
    transcript: *const c_char,
    transcript_len: usize,
    out_words: *mut *mut EremiteAudioWord,
    out_count: *mut c_int,
    out_duration: *mut c_double,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Validates capability before forwarding and copies word records to C heap.
    unsafe {
        if !out_words.is_null() {
            *out_words = ptr::null_mut();
        }
        if !out_count.is_null() {
            *out_count = 0;
        }
        if !out_duration.is_null() {
            *out_duration = 0.0;
        }
        let unsupported = if m.is_null() {
            true
        } else {
            let ops = &*(*m).ops;
            ops.align_audio.is_none()
                || ops
                    .can_align_audio
                    .is_some_and(|can_fn| can_fn((*m).dir) == 0)
        };
        if unsupported {
            write_c_str(
                error,
                error_cap,
                b"this model does not support word-level audio timestamps",
            );
            return 0;
        }
        let align_fn = (*(*m).ops)
            .align_audio
            .unwrap_or_else(|| die_msg("model family missing align_audio callback"));
        let mut raw: *mut AudioWord = ptr::null_mut();
        let mut count: c_int = 0;
        let mut duration: c_double = 0.0;
        if align_fn(
            audio_data.cast::<c_void>(),
            audio_len,
            transcript,
            transcript_len,
            ptr::null(),
            &raw mut raw,
            &raw mut count,
            &raw mut duration,
            error,
            error_cap,
        ) == 0
        {
            libc::free(raw.cast::<c_void>());
            return 0;
        }
        let mut words: *mut EremiteAudioWord = ptr::null_mut();
        if count > 0 {
            let n = count as usize;
            words = xmalloc(n * size_of::<EremiteAudioWord>()).cast::<EremiteAudioWord>();
            for i in 0..n {
                let src = *raw.add(i);
                *words.add(i) = EremiteAudioWord {
                    byte_start: src.byte_start,
                    byte_end: src.byte_end,
                    start: src.start,
                    end: src.end,
                };
            }
        }
        libc::free(raw.cast::<c_void>());
        if !out_words.is_null() {
            *out_words = words;
        } else {
            libc::free(words.cast::<c_void>());
        }
        if !out_count.is_null() {
            *out_count = count;
        }
        if !out_duration.is_null() {
            *out_duration = duration;
        }
        1
    }
}

/// Frees a word timestamp array returned by [`eremite_align_audio`].
///
/// # Safety
/// `words` must be null or returned by [`eremite_align_audio`] and not yet freed.
pub unsafe extern "C" fn eremite_audio_words_free(words: *mut EremiteAudioWord) {
    // SAFETY: Matches allocation by `xmalloc`.
    unsafe { libc::free(words.cast::<c_void>()) };
}

// ---- statistics and memory control ----

/// Copies the public C-ABI subset of [`ExpertStoreCounts`].
const fn copy_cache_counts(c: &ExpertStoreCounts) -> EremiteCacheCounts {
    EremiteCacheCounts {
        hits: c.hits,
        misses: c.misses,
        prefetch_hits: c.prefetch_hits,
        prefetches: c.prefetches,
        bytes: c.bytes,
        evictions: c.evictions,
        late: c.late,
        cancelled: c.cancelled,
        substituted: c.substituted,
        remaps: c.remaps,
        given_back: c.given_back,
        row_own: c.row_own,
        row_ahead: c.row_ahead,
        row_late: c.row_late,
        row_sub: c.row_sub,
        row_ssd: c.row_ssd,
        read_s: c.read_s,
    }
}

/// Refreshes cached process-wide OS and GPU memory counters for subsequent stats reads.
pub extern "C" fn eremite_refresh_stats() {
    // SAFETY: Runs on the engine thread between passes.
    unsafe {
        let mut mi = SystemMemoryInfo::default();
        system_memory_read_info(&raw mut mi);
        let mem = ptr::read(&raw const MEMORY);
        let mut available: u64 = 0;
        if !mem.is_null() {
            let _ = memory_read_system(mem, &raw mut available);
        }
        let g = ptr::read(&raw const GPU);
        let target = if g.is_null() {
            0
        } else {
            gpu_recommended_working_set(g)
        };
        let stats = EremiteStats {
            footprint: system_memory_footprint(),
            gpu_in_use: system_memory_gpu_driver(),
            available,
            gpu_limit: if target != 0 { target as i64 } else { i64::MAX },
            total: mi.total,
            free: mi.free,
            file: mi.file,
            file_kept: if mem.is_null() {
                0
            } else {
                memory_kept_file_cache(mem)
            },
            memory_occupied: if mem.is_null() {
                0
            } else {
                memory_occupied(mem)
            },
            wired: mi.wired,
            compressor: mi.compressor,
            compressed: mi.compressed,
            swap_used: mi.swap_used,
            swapouts: mi.swapouts,
            pressure: mi.pressure as c_int,
            ..EremiteStats::zeroed()
        };
        ptr::write(&raw mut PROCESS_STATS, stats);
    }
}

/// Evicts idle memory until `bytes` are freed or none remains, returning bytes freed.
pub extern "C" fn eremite_reclaim(bytes: u64) -> u64 {
    // SAFETY: `MEMORY` is initialized by `eremite_init` on the engine thread.
    unsafe { memory_reclaim(ptr::read(&raw const MEMORY), bytes) }
}

/// Maintains the platform policy's releasable guard pool, returning occupied bytes afterward.
pub extern "C" fn eremite_maintain_memory(max_grow_bytes: u64) -> u64 {
    // SAFETY: Guards null `MEMORY` before calling `memory_maintain`.
    unsafe {
        let mem = ptr::read(&raw const MEMORY);
        if mem.is_null() {
            0
        } else {
            memory_maintain(mem, max_grow_bytes)
        }
    }
}

/// Yields guard-pool bytes when memory is pressured or below reserve without growing the pool.
pub extern "C" fn eremite_yield_memory_if_pressured() -> u64 {
    // SAFETY: Guards null `MEMORY` before calling `memory_yield_if_pressured`.
    unsafe {
        let mem = ptr::read(&raw const MEMORY);
        if mem.is_null() {
            0
        } else {
            memory_yield_if_pressured(mem)
        }
    }
}

/// Unloads idle expert-cache and weight slots belonging to `m`, returning bytes freed.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_unload(m: *mut EremiteModel) -> u64 {
    // SAFETY: Caller supplies a valid registered model.
    unsafe { memory_unload(&raw mut (*(*m).m).memory) }
}

/// Returns the global memory limit, allocated model bytes, and total state bytes.
pub extern "C" fn eremite_read_memory() -> EremiteMemoryInfo {
    // SAFETY: Runs on the engine thread after `eremite_init`.
    unsafe {
        let usage = memory_usage(ptr::read(&raw const MEMORY).cast_const());
        EremiteMemoryInfo {
            limit: usage.limit,
            model_bytes: usage.allocated,
            state_bytes: state_bytes(),
        }
    }
}

/// Sets the global model memory limit in bytes.
pub extern "C" fn eremite_set_memory_limit(bytes: u64) {
    // SAFETY: Runs on the engine thread after `eremite_init`.
    unsafe { memory_set_limit(ptr::read(&raw const MEMORY), bytes) };
}

/// Waits for all pending GPU work and expert-cache reads to finish.
pub extern "C" fn eremite_drain() {
    // SAFETY: Runs on the engine thread at a pass boundary.
    unsafe {
        let g = ptr::read(&raw const GPU);
        if !g.is_null() {
            gpu_sync(g);
            gpu_commit_residency(g);
        }
        expert_store_wait_for_all_reads();
    }
}

/// Populates `s` with the cached process counters plus `m`'s live runtime and memory counters.
///
/// # Safety
/// `m` must point to a live registered model and `s` must be writable.
pub unsafe extern "C" fn eremite_read_stats(m: *const EremiteModel, s: *mut EremiteStats) {
    // SAFETY: Runs on the engine thread with valid `m` and writable `s`.
    unsafe {
        let mut c = ModelCounters::default();
        if (*m).loaded.load(Ordering::Acquire) != 0
            && let Some(read_fn) = (*(*m).ops).read_counters
        {
            read_fn(&raw mut c);
        }
        let mut out = ptr::read(&raw const PROCESS_STATS);
        out.decode = copy_cache_counts(&c.decode);
        out.prefill = copy_cache_counts(&c.prefill);
        out.decode_rows = c.decode_rows;
        out.prefill_rows = c.prefill_rows;
        out.decode_seconds = c.decode_seconds;
        out.decode_gpu_seconds = c.decode_gpu_seconds;
        out.prefill_layer = c.prefill_layer;
        out.prefill_rows_now = c.prefill_rows_now;
        out.generated_images = c.generated_images;
        out.image_steps = c.image_steps;
        out.image_seconds = c.image_seconds;
        out.image_stage = c.image_stage;
        out.image_step = c.image_step;
        out.image_steps_total = c.image_steps_total;
        out.generated_videos = c.generated_videos;
        out.video_steps = c.video_steps;
        out.video_seconds = c.video_seconds;
        out.video_stage = c.video_stage;
        out.video_step = c.video_step;
        out.video_steps_total = c.video_steps_total;

        let own: *const MemoryAccount = &raw const (*(*m).m).memory;
        let breakdown = memory_account_breakdown(own);
        out.dense_bytes = breakdown.weights;
        out.layers = c.layers;
        out.experts_per_row = c.experts_per_row;
        out.routed_layers = c.routed_layers;
        out.experts_per_layer = c.experts_per_layer;

        let mem = ptr::read(&raw const MEMORY);
        let usage = memory_usage(mem);
        out.model_memory_limit = memory_current_limit(mem);
        out.model_memory_used = usage.allocated;
        out.model_memory_committed = usage.committed;
        out.model_memory_peak = usage.peak;
        out.state_allocated = state_bytes();
        out.model_workspace = breakdown.workspace;
        out.own_memory_limit = if (*own).limit == u64::MAX {
            0
        } else {
            (*own).limit
        };
        out.own_memory_counted = memory_counted(own);
        out.own_state_bytes = breakdown.states;
        out.required_bytes = c.required_bytes;
        out.cache = copy_cache_counts(&c.cache);
        out.slots = c.cache_slots;
        out.mapped = c.mapped;
        out.cap = c.cap;
        out.max_slots = c.max_slots;
        out.experts = c.experts;
        out.slot_bytes = c.slot_bytes;
        out.cache_bytes = breakdown.experts;
        out.uncached_bytes = c.uncached_bytes;
        out.uncached = c.uncached;

        let g = ptr::read(&raw const GPU);
        let times = if g.is_null() {
            GpuTimes::default()
        } else {
            gpu_times(g)
        };
        out.thread_s
            .copy_from_slice(&times.thread_seconds[..THREAD_STATES]);
        out.gpu_idle_s
            .copy_from_slice(&times.idle_by_state[..THREAD_STATES]);
        out.gpu_busy_s = times.busy_seconds;
        expert_store_read_times(
            &raw mut out.ssd_busy_s,
            &raw mut out.demand_read_s,
            &raw mut out.background_read_s,
        );
        *s = out;
    }
}

// ---- tokenizers, callable from any thread ----

/// Returns the tokenizer owned by registered model `m`.
///
/// # Safety
/// `m` must point to a live registered [`EremiteModel`].
pub unsafe extern "C" fn eremite_model_tokenizer(m: *const EremiteModel) -> *mut EremiteTokenizer {
    // SAFETY: `m.tk` is immutable after `eremite_open`.
    unsafe { (*m).tk }
}

/// Encodes `len` bytes of `text` under `mode` (`0..=2`) into at most `max` token IDs in `out`.
///
/// Returns the encoded token count, or `-1` for an invalid mode or when more than `max` tokens fit.
///
/// # Safety
/// `t` must be live; when `len > 0`, `text` must cover `len` readable bytes; when `max > 0`,
/// `out` must be writable for `max` token IDs.
pub unsafe extern "C" fn eremite_tokenize(
    t: *mut EremiteTokenizer,
    text: *const c_char,
    len: usize,
    mode: c_int,
    out: *mut i32,
    max: c_int,
) -> c_int {
    if mode < TokenizeMode::Text as c_int || mode > TokenizeMode::Prompt as c_int {
        return -1;
    }
    let cap = len
        .checked_add(TOKENIZE_BUFFER_SLACK)
        .unwrap_or_else(|| die_msg("out of memory"));
    let mut scratch = vec![0 as c_int; cap];
    let scratch_max = c_int::try_from(cap).unwrap_or(c_int::MAX);
    // SAFETY: `scratch` holds `cap` writable elements; only copies when `n > 0 && n <= max`.
    unsafe {
        let n = tokenizer_encode_bytes(t, text, len, mode, scratch.as_mut_ptr(), scratch_max);
        if n < 0 || n > max {
            return -1;
        }
        if n > 0 {
            ptr::copy_nonoverlapping(scratch.as_ptr(), out, n as usize);
        }
        n
    }
}

/// Returns a token's raw byte spelling and stores its byte length in `*len`.
///
/// # Safety
/// `t` must be live and `len` must be writable.
pub unsafe extern "C" fn eremite_token_bytes(
    t: *const EremiteTokenizer,
    id: i32,
    len: *mut usize,
) -> *const c_char {
    // SAFETY: Caller supplies live `t` and writable `len`.
    unsafe {
        let mut n: c_int = 0;
        let bytes = tokenizer_token_bytes(t, id, &raw mut n);
        *len = n as usize;
        bytes
    }
}

/// Returns `2` for special added tokens, `1` for other added tokens, and `0` otherwise.
///
/// # Safety
/// `t` must point to a live `EremiteTokenizer`.
pub unsafe extern "C" fn eremite_token_kind(t: *const EremiteTokenizer, id: i32) -> c_int {
    // SAFETY: Caller supplies a live tokenizer.
    unsafe { (&*t).token_kind(id) as c_int }
}

/// Returns the token ID of the added token matching `text[..len]`, or `-1`.
///
/// # Safety
/// `t` must be live; when `len > 0`, `text` must cover `len` readable bytes.
pub unsafe extern "C" fn eremite_find_added_token(
    t: *const EremiteTokenizer,
    text: *const c_char,
    len: usize,
) -> i32 {
    let slice = if len == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `text` holds `len` readable bytes.
        unsafe { core::slice::from_raw_parts(text.cast::<u8>(), len) }
    };
    // SAFETY: Caller supplies a live tokenizer.
    unsafe { (&*t).find_added(slice).unwrap_or(-1) }
}

// ---- Rust runtime handles ----

/// Converts a `usize` count or position to `c_int`, aborting on overflow.
fn to_c_int(value: usize, what: &str) -> c_int {
    c_int::try_from(value).unwrap_or_else(|_| die_msg(&format!("{what} exceeds c_int::MAX")))
}

/// Decodes a NUL-terminated `c_char` message buffer without reading past its slice length.
fn c_error_string(buf: &[c_char]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let bytes: Vec<u8> = buf[..end].iter().map(|&b| b as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Initializes process logging, stop handlers, memory policy, and QoS using safe callbacks.
pub fn init_process(
    mut process: EremiteProcess,
    on_log: Option<extern "C" fn(*const c_char)>,
    on_die: Option<extern "C" fn()>,
    on_stop: Option<extern "C" fn()>,
) -> bool {
    process.on_log = on_log.map(|f| f as unsafe extern "C" fn(*const c_char));
    process.on_die = on_die.map(|f| f as unsafe extern "C" fn());
    process.on_stop = on_stop;
    // SAFETY: `process` is initialized and all installed callbacks are safe functions.
    unsafe { eremite_init(&raw const process) == 0 }
}

/// Reads the width and height of encoded `image` bytes without decoding pixels.
pub fn read_image_size(image: &[u8]) -> Result<(i32, i32), String> {
    let (mut width, mut height) = (0, 0);
    let mut error = [0 as c_char; EREMITE_IMAGE_ERROR_BYTES];
    // SAFETY: `image` and `error` provide valid slice lengths; outputs are initialized stack ints.
    let ok = unsafe {
        eremite_image_read_size(
            image.as_ptr(),
            image.len(),
            &raw mut width,
            &raw mut height,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if ok != 0 {
        Ok((width, height))
    } else {
        Err(c_error_string(&error))
    }
}

/// Owned output bytes and timings returned by a completed image generation call.
#[derive(Clone, Debug)]
pub struct OwnedImageResult {
    /// Encoded PNG, JPEG, or WebP image bytes.
    pub bytes: Vec<u8>,
    /// Prompt tokens processed by the text encoder.
    pub prompt_tokens: usize,
    /// Seconds spent in prompt encoding.
    pub prefill_seconds: f64,
    /// Seconds spent denoising, decoding, and encoding output pixels.
    pub image_seconds: f64,
}

/// Owned MP4 bytes, dimensions, and timings returned by a completed video generation call.
#[derive(Clone, Debug)]
pub struct OwnedVideoResult {
    /// Encoded H.264/AAC MP4 bytes.
    pub bytes: Vec<u8>,
    /// Generated video width in pixels.
    pub width: i32,
    /// Generated video height in pixels.
    pub height: i32,
    /// Generated video frame count.
    pub frames: i32,
    /// Generated video frame rate in frames per second.
    pub fps: i32,
    /// Prompt tokens processed by the text encoder.
    pub prompt_tokens: usize,
    /// Seconds spent in prompt encoding.
    pub prefill_seconds: f64,
    /// Seconds spent denoising, VAE decoding, and MP4 muxing.
    pub video_seconds: f64,
}

/// Failure details returned by a completed image or video generation call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaCallError {
    /// Human-readable error message from the engine.
    pub message: String,
    /// Whether the error resulted from invalid caller input.
    pub invalid_input: bool,
}

/// Owned sampler handle keeping a stable heap address for stream verify calls.
pub struct SamplerHandle(
    /// Live heap-allocated sampler pointer freed on drop.
    NonNull<EremiteSampler>,
);

impl SamplerHandle {
    /// Allocates a sampler for the given parameters, returning `None` when rejected.
    pub fn new(temperature: f64, top_p: f64, top_k: u32, seed: Option<u64>) -> Option<Self> {
        let top_k = c_int::try_from(top_k).ok()?;
        let raw = eremite_sampler_new(
            temperature,
            top_p,
            top_k,
            seed.unwrap_or(0),
            c_int::from(seed.is_some()),
        );
        NonNull::new(raw).map(Self)
    }

    /// Applies `min_p`, `presence_penalty`, and `repetition_penalty`, returning `false` if invalid.
    pub fn set_penalties(
        &mut self,
        min_p: f64,
        presence_penalty: f64,
        repetition_penalty: f64,
    ) -> bool {
        // SAFETY: `self.0` is exclusively borrowed and live for `&mut self`.
        unsafe {
            eremite_sampler_set_penalties(
                self.0.as_ptr(),
                min_p,
                presence_penalty,
                repetition_penalty,
            ) != 0
        }
    }

    /// Records prompt token identifiers for repetition-penalty tracking.
    pub fn note_prompt(&mut self, tokens: &[i32]) {
        // SAFETY: `self.0` is exclusively borrowed and `tokens` is readable for `tokens.len()`.
        unsafe { eremite_sampler_note_prompt(self.0.as_ptr(), tokens.as_ptr(), tokens.len()) };
    }

    /// Records one generated token identifier for presence and repetition penalties.
    pub fn note_token(&mut self, token: i32) {
        // SAFETY: `self.0` is exclusively borrowed and live for `&mut self`.
        unsafe { eremite_sampler_note_token(self.0.as_ptr(), token) };
    }
}

impl Drop for SamplerHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` was allocated by `eremite_sampler_new` and is freed once here.
        unsafe { eremite_sampler_free(self.0.as_ptr()) };
    }
}

/// Owned decoded prompt media container bound to one registered model.
pub struct MediaHandle(
    /// Live heap-allocated media container freed on drop.
    NonNull<EremiteMedia>,
);

impl MediaHandle {
    /// Expands placeholder tokens in `prompt` into `out`, returning the full expanded length or `None`.
    pub fn expand(&mut self, prompt: &[i32], out: &mut [i32]) -> Option<usize> {
        let prompt_len = to_c_int(prompt.len(), "prompt length");
        let out_len = to_c_int(out.len(), "expanded prompt capacity");
        // SAFETY: `self.0` is live; `prompt` and `out` match the checked counts.
        let n = unsafe {
            eremite_media_expand(
                self.0.as_ptr(),
                prompt.as_ptr(),
                prompt_len,
                out.as_mut_ptr(),
                out_len,
            )
        };
        usize::try_from(n).ok()
    }

    /// Encodes all media items overlapping positions from `from` onward, returning count or `None`.
    pub fn encode(&mut self, from: usize) -> Option<usize> {
        let from = to_c_int(from, "media encode position");
        // SAFETY: `self.0` is live on the engine thread.
        let count = unsafe { eremite_media_encode(self.0.as_ptr(), from) };
        usize::try_from(count).ok()
    }
}

impl Drop for MediaHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by `eremite_media_open` and is closed once here.
        unsafe { eremite_media_close(self.0.as_ptr()) };
    }
}

/// Non-owning handle to a registered process-lifetime model on the engine thread.
pub struct ModelHandle(
    /// Live pointer to a registered model that stays allocated for the process lifetime.
    NonNull<EremiteModel>,
);

impl ModelHandle {
    /// Registers a checkpoint described by `config`, returning `None` if refused.
    ///
    /// # Safety
    /// Every non-null path pointer inside `config` must be a valid NUL-terminated string.
    pub unsafe fn open(config: &EremiteConfig) -> Option<Self> {
        // SAFETY: Caller validates every path pointer inside `config`.
        NonNull::new(unsafe { eremite_open(config) }).map(Self)
    }

    /// Loads this model's weights into memory, returning whether loading succeeded.
    pub fn load(&self) -> bool {
        // SAFETY: `self.0` points to a live registered model on the engine thread.
        unsafe { eremite_load(self.0.as_ptr()) != 0 }
    }

    /// Returns whether this model's weights are currently loaded.
    pub fn is_loaded(&self) -> bool {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_is_loaded(self.0.as_ptr()) != 0 }
    }

    /// Sets whether this model is actively running an admitted request.
    pub fn set_request_running(&self, active: bool) {
        // SAFETY: `self.0` points to a live registered model on the engine thread.
        unsafe { eremite_set_request_running(self.0.as_ptr(), c_int::from(active)) };
    }

    /// Releases this model's weights and expert cache, returning the bytes freed.
    pub fn unload(&self) -> u64 {
        // SAFETY: `self.0` points to a live registered model on the engine thread.
        unsafe { eremite_unload(self.0.as_ptr()) }
    }

    /// Returns the maximum batched decode rows accepted in one call.
    pub fn max_rows(&self) -> usize {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_max_rows(self.0.as_ptr()).max(0) as usize }
    }

    /// Runs periodic idle cache maintenance and returns remaining expert cache slots.
    pub fn run_idle_work(&self) -> i32 {
        let m = self.0.as_ptr();
        // SAFETY: Single engine thread invokes `read_counters` and `run_idle_work`.
        unsafe {
            if (*m).loaded.load(Ordering::Acquire) == 0 {
                return 0;
            }
            let ops = &*(*m).ops;
            let mut c = ModelCounters::default();
            if let Some(read_fn) = ops.read_counters {
                read_fn(&raw mut c);
            }
            let before = c.cache_slots;
            let after = ops.run_idle_work.map_or(0, |idle| idle.call());
            if after < before {
                say_msg(&format!(
                    "idle: memory short, expert cache {before} -> {after} slots"
                ));
            }
            after
        }
    }

    /// Returns this model's counters and the latest process memory snapshot.
    pub fn read_stats(&self) -> EremiteStats {
        let mut stats = EremiteStats::default();
        // SAFETY: `self.0` is live and `stats` is a valid writable stack struct.
        unsafe { eremite_read_stats(self.0.as_ptr(), &raw mut stats) };
        stats
    }

    /// Reads the routed experts and residency sources chosen for decode `row`.
    pub fn read_routes(&self, row: usize, count: usize) -> Option<(Vec<u16>, Vec<u8>)> {
        let m = self.0.as_ptr();
        // SAFETY: `m` is live on the engine thread.
        let (geometry, read_fn) = unsafe {
            if (*m).loaded.load(Ordering::Acquire) == 0 {
                return None;
            }
            let ops = &*(*m).ops;
            (ops.routed_geometry?, ops.read_routes?)
        };
        let needed = geometry.slots_per_row().get();
        if count < needed {
            return None;
        }
        let mut experts = vec![0u16; count];
        let mut sources = vec![0u8; count];
        let route_row = crate::bytes::RouteRowMut::new(
            geometry,
            &mut experts[..needed],
            &mut sources[..needed],
        )?;
        read_fn(row, route_row).then_some((experts, sources))
    }

    /// Returns how many speculative drafts this model proposes per pass.
    pub fn drafts_per_pass(&self) -> usize {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_drafts_per_pass(self.0.as_ptr()).max(0) as usize }
    }

    /// Starts a request's context-copy verification policy, when the model needs one.
    pub fn lookup_window(&self) -> Option<crate::engine::draft_choice::LookupWindow> {
        // SAFETY: The model's registration owns its operations table for the process lifetime.
        unsafe { (*(*self.0.as_ptr()).ops).lookup_window() }
    }

    /// Selects a proposal width for this model using one request's timing history.
    pub fn next_draft_count(&self, choice: &mut DraftChoice, room: usize) -> usize {
        let room = c_int::try_from(room).unwrap_or(c_int::MAX);
        // SAFETY: The registered model owns a static operations table.
        let ops = unsafe { &*(*self.0.as_ptr()).ops };
        usize::from(ops.next_draft_count(choice, room).get())
    }

    /// Selects a proposal width for one request without advancing its sampler.
    pub fn next_draft_count_for_sampler(
        &self,
        choice: &mut DraftChoice,
        room: usize,
        sampler: &SamplerHandle,
    ) -> usize {
        let room = c_int::try_from(room).unwrap_or(c_int::MAX);
        // SAFETY: The model owns its family's options. The sampler is idle during planning.
        unsafe {
            let model = self.0.as_ptr();
            let policy = (*(*model).ops).draft_policy(&(*model).opt, &(*sampler.0.as_ptr()).sp);
            usize::from(policy.next_draft_count(choice, room).get())
        }
    }

    /// Returns the maximum rows processed in one verify call.
    pub fn max_verify(&self) -> usize {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_max_verify(self.0.as_ptr()).max(0) as usize }
    }

    /// Returns the vocabulary size (floats per logit row).
    pub fn vocab_size(&self) -> usize {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_vocab_size(self.0.as_ptr()).max(0) as usize }
    }

    /// Returns whether `token` ends generation for this model.
    pub fn is_stop_token(&self, token: i32) -> bool {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_is_stop_token(self.0.as_ptr(), token) != 0 }
    }

    /// Returns whether this model is a decision model.
    pub fn is_decision_model(&self) -> bool {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_is_decision_model(self.0.as_ptr()) != 0 }
    }

    /// Returns whether this model generates images.
    pub fn is_image_model(&self) -> bool {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_is_image_model(self.0.as_ptr()) != 0 }
    }

    /// Returns whether this model generates audio-video clips.
    pub fn is_video_model(&self) -> bool {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { (*(*self.0.as_ptr()).ops).generate_video.is_some() }
    }

    /// Returns this model's video generation limits with configured overrides, if supported.
    pub fn video_limits(&self) -> Option<EremiteVideoLimits> {
        let m = self.0.as_ptr();
        // SAFETY: `m` points to a live registered model on the engine thread.
        unsafe {
            let read_limits = (*(*m).ops).read_video_limits?;
            let mut lim = VideoLimits::default();
            read_limits(&raw mut lim);
            let vo = (*m).opt.family.minimax_h3_video;
            lim.variant = vo.variant;
            if vo.default_steps > 0 {
                lim.default_steps = vo.default_steps;
            }
            if vo.shift_video > 0.0 {
                lim.default_shift_video = vo.shift_video;
            }
            if vo.shift_audio > 0.0 {
                lim.default_shift_audio = vo.shift_audio;
            }
            Some(EremiteVideoLimits {
                max_prompt_tokens: lim.max_prompt_tokens,
                patch_px: lim.patch_px,
                max_dim: lim.max_dim,
                default_width: lim.default_width,
                default_height: lim.default_height,
                max_canvas_area: lim.max_canvas_area,
                fps: lim.fps,
                min_frames: lim.min_frames,
                max_frames: lim.max_frames,
                default_frames: lim.default_frames,
                min_seconds: lim.min_seconds,
                max_seconds: lim.max_seconds,
                default_seconds: lim.default_seconds,
                min_steps: lim.min_steps,
                max_steps: lim.max_steps,
                default_steps: lim.default_steps,
                max_ref_images: lim.max_ref_images,
                max_ref_videos: lim.max_ref_videos,
                max_ref_audios: lim.max_ref_audios,
                max_total_refs: lim.max_total_refs,
                variant: lim.variant as c_int,
                guidance_scale: lim.guidance_scale,
                default_shift_video: lim.default_shift_video,
                default_shift_audio: lim.default_shift_audio,
            })
        }
    }

    /// Returns this model's image generation limits, if supported.
    pub fn image_limits(&self) -> Option<EremiteImageLimits> {
        let mut out = EremiteImageLimits::default();
        // SAFETY: `self.0` is live and `out` is writable.
        let ok = unsafe { eremite_image_model_limits(self.0.as_ptr(), &raw mut out) };
        (ok != 0).then_some(out)
    }

    /// Computes the largest supported canvas size with `(width, height)` aspect ratio.
    pub fn fit_image_size(&self, width: i32, height: i32) -> Result<(i32, i32), String> {
        let (mut out_width, mut out_height) = (0, 0);
        let mut error = [0 as c_char; EREMITE_IMAGE_ERROR_BYTES];
        // SAFETY: `self.0` is live; output integers and `error` buffer are writable.
        let ok = unsafe {
            eremite_image_fit_size(
                self.0.as_ptr(),
                width,
                height,
                &raw mut out_width,
                &raw mut out_height,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if ok != 0 {
            Ok((out_width, out_height))
        } else {
            Err(c_error_string(&error))
        }
    }

    /// Allocates a new sequence state for this model, returning `None` if memory does not fit.
    pub fn state_new(&self) -> Option<NonNull<EremiteState>> {
        // SAFETY: `self.0` points to a live registered model on the engine thread.
        NonNull::new(unsafe { eremite_state_new(self.0.as_ptr()) })
    }

    /// Frees a sequence state previously created by this model.
    ///
    /// # Safety
    /// `state` must belong to this model, not be freed already, and not be used by any active call.
    pub unsafe fn state_free(&self, state: NonNull<EremiteState>) {
        // SAFETY: Caller guarantees ownership and exclusivity of `state`.
        unsafe { eremite_state_free(self.0.as_ptr(), state.as_ptr()) };
    }

    /// Returns bytes needed by `state` (or a new state when `None`) at `positions` tokens.
    ///
    /// # Safety
    /// When `Some`, `state` must be a live state created by this model.
    pub unsafe fn state_bytes(
        &self,
        state: Option<NonNull<EremiteState>>,
        positions: usize,
    ) -> u64 {
        let ptr = state.map_or(ptr::null_mut(), NonNull::as_ptr);
        let pos = to_c_int(positions, "state positions");
        // SAFETY: Caller guarantees `state` validity when present.
        unsafe { eremite_state_bytes(self.0.as_ptr(), ptr, pos) as u64 }
    }

    /// Returns extra bytes allocated to fork `positions` tokens from `src` up to `target_positions`.
    ///
    /// # Safety
    /// `src` must be a live state created by this model.
    pub unsafe fn state_copy_bytes(
        &self,
        src: NonNull<EremiteState>,
        positions: usize,
        target_positions: usize,
    ) -> u64 {
        let m = self.0.as_ptr();
        let pos = to_c_int(positions, "state copy positions");
        let target = to_c_int(target_positions, "state target positions");
        // SAFETY: `m` is live and caller guarantees `src` belongs to `m`.
        unsafe {
            require_states(m);
            let ops = &*(*m).ops;
            if let Some(copy_bytes_fn) = ops.state_copy_bytes {
                return copy_bytes_fn(src.as_ptr(), pos, target) as u64;
            }
            let bytes_fn = ops
                .state_bytes
                .unwrap_or_else(|| die_msg("model family missing state_bytes callback"));
            bytes_fn(ptr::null(), target) as u64
        }
    }

    /// Copies immutable rows before `positions` from `src` into `dst`.
    ///
    /// # Safety
    /// `dst` and `src` must be live states created by this model.
    pub unsafe fn state_copy(
        &self,
        dst: NonNull<EremiteState>,
        src: NonNull<EremiteState>,
        positions: usize,
    ) {
        let pos = to_c_int(positions, "state copy positions");
        // SAFETY: Caller guarantees `dst` and `src` belong to this model.
        unsafe { eremite_state_copy(self.0.as_ptr(), dst.as_ptr(), src.as_ptr(), pos) };
    }

    /// Returns how many positions before a snapshot a state may rewind.
    pub fn rewind_margin(&self) -> usize {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_rewind_margin(self.0.as_ptr()).max(0) as usize }
    }

    /// Captures a snapshot of `state`'s rolling rows at `pos`, optionally storing `logits`.
    ///
    /// # Safety
    /// `state` must belong to this model; when `Some`, `logits` must cover one vocabulary row.
    pub unsafe fn snapshot_take(
        &self,
        state: NonNull<EremiteState>,
        pos: usize,
        logits: Option<NonNull<f32>>,
    ) -> Option<NonNull<EremiteSnapshot>> {
        let pos = to_c_int(pos, "snapshot position");
        let lg = logits.map_or(ptr::null(), |p| p.as_ptr().cast_const());
        // SAFETY: Caller guarantees `state` and optional `logits` validity.
        NonNull::new(unsafe { eremite_snapshot_take(self.0.as_ptr(), state.as_ptr(), pos, lg) })
    }

    /// Restores rolling snapshot `snapshot` into `state`.
    ///
    /// # Safety
    /// `state` and `snapshot` must be live and belong to this model.
    pub unsafe fn snapshot_restore(
        &self,
        state: NonNull<EremiteState>,
        snapshot: NonNull<EremiteSnapshot>,
    ) {
        // SAFETY: Caller guarantees `state` and `snapshot` belong to this model.
        unsafe { eremite_snapshot_restore(self.0.as_ptr(), state.as_ptr(), snapshot.as_ptr()) };
    }

    /// Frees rolling snapshot `snapshot`.
    ///
    /// # Safety
    /// `snapshot` must belong to this model and not be freed already.
    pub unsafe fn snapshot_free(&self, snapshot: NonNull<EremiteSnapshot>) {
        // SAFETY: Caller guarantees single free of a valid snapshot.
        unsafe { eremite_snapshot_free(self.0.as_ptr(), snapshot.as_ptr()) };
    }

    /// Returns byte size of a snapshot with or without stored logits.
    pub fn snapshot_bytes(&self, with_logits: bool) -> u64 {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_snapshot_bytes(self.0.as_ptr(), c_int::from(with_logits)) as u64 }
    }

    /// Returns the logits stored inside `snapshot`, if present.
    ///
    /// # Safety
    /// `snapshot` must be live and belong to this model.
    pub unsafe fn snapshot_logits(
        &self,
        snapshot: NonNull<EremiteSnapshot>,
    ) -> Option<NonNull<f32>> {
        let m = self.0.as_ptr();
        // SAFETY: `m` is live and caller guarantees `snapshot` belongs to `m`.
        let lg = unsafe {
            require_states(m);
            let f = (*(*m).ops)
                .snapshot_logits
                .unwrap_or_else(|| die_msg("model family missing snapshot_logits callback"));
            f(snapshot.as_ptr())
        };
        NonNull::new(lg.cast_mut())
    }

    /// Returns average extra rows recomputed per layer when replaying at `k`, or `None`.
    pub fn replay_rows(&self, k: usize) -> Option<usize> {
        let k = to_c_int(k, "replay position");
        // SAFETY: `self.0` points to a live registered model.
        let n = unsafe { eremite_replay_rows(self.0.as_ptr(), k) };
        usize::try_from(n).ok()
    }

    /// Returns the earliest token position recomputed when replaying at `k`.
    pub fn replay_start(&self, k: usize) -> usize {
        let m = self.0.as_ptr();
        let k_int = to_c_int(k, "replay position");
        // SAFETY: `m` points to a live registered model.
        let start = unsafe {
            require_states(m);
            (*(*m).ops).replay_start.map_or(k_int, |f| f(k_int))
        };
        start.max(0) as usize
    }

    /// Updates `state`'s prior token history at `pos` when the model family tracks it.
    ///
    /// # Safety
    /// `state` must be a live state created by this model.
    pub unsafe fn set_history(&self, state: NonNull<EremiteState>, tokens: &[i32], pos: usize) {
        assert!(tokens.len() >= pos, "token history shorter than position");
        let m = self.0.as_ptr();
        let pos = to_c_int(pos, "history position");
        // SAFETY: `m` is live, `tokens` covers `pos` entries, and caller guarantees `state`.
        unsafe {
            require_states(m);
            if let Some(set_history_fn) = (*(*m).ops).set_history {
                set_history_fn(state.as_ptr(), tokens.as_ptr(), pos);
            }
        }
    }

    /// Writes state part `[from, to)` of `state` into `fd` (or measures when `fd == -1`).
    ///
    /// # Safety
    /// `state` must be a live state of this model holding at least `to` positions.
    pub unsafe fn state_write(
        &self,
        state: NonNull<EremiteState>,
        from: usize,
        to: usize,
        fd: c_int,
    ) -> Option<u64> {
        let m = self.0.as_ptr();
        let from = to_c_int(from, "state write start");
        let to = to_c_int(to, "state write end");
        // SAFETY: `m` is live and caller guarantees `state` holds `to` positions.
        let n = unsafe {
            require_states(m);
            state_file_write((*m).ops, state.as_ptr(), from, to, fd)
        };
        u64::try_from(n).ok()
    }

    /// Reads saved state rows `[0, positions)` from `fds` into new `state`.
    ///
    /// # Safety
    /// `state` must be a live state created by this model.
    pub unsafe fn state_read(
        &self,
        state: NonNull<EremiteState>,
        positions: usize,
        fds: &[c_int],
    ) -> bool {
        let m = self.0.as_ptr();
        let pos = to_c_int(positions, "state read positions");
        let count = to_c_int(fds.len(), "state part count");
        // SAFETY: `m` is live, `fds` holds `count` elements, and caller guarantees `state`.
        unsafe {
            require_states(m);
            state_file_read((*m).ops, state.as_ptr(), pos, fds.as_ptr(), count) == 0
        }
    }

    /// Reads saved state rows `[keep, positions)` from `fds`, preserving `[0, keep)`.
    ///
    /// # Safety
    /// `state` must be a live state of this model already populated up to `keep`.
    pub unsafe fn state_read_from(
        &self,
        state: NonNull<EremiteState>,
        keep: usize,
        positions: usize,
        fds: &[c_int],
    ) -> bool {
        let m = self.0.as_ptr();
        let keep = to_c_int(keep, "state read keep");
        let pos = to_c_int(positions, "state read positions");
        let count = to_c_int(fds.len(), "state part count");
        // SAFETY: `m` is live, `fds` holds `count` elements, and caller guarantees `state`.
        unsafe {
            require_states(m);
            state_file_read_from((*m).ops, state.as_ptr(), keep, pos, fds.as_ptr(), count) == 0
        }
    }

    /// Writes `snapshot` (or `state`'s rolling rows at `pos` when `None`) into `fd`.
    ///
    /// # Safety
    /// `state` and any supplied `snapshot` must be live and belong to this model.
    pub unsafe fn snapshot_write(
        &self,
        snapshot: Option<NonNull<EremiteSnapshot>>,
        state: NonNull<EremiteState>,
        pos: usize,
        fd: c_int,
    ) -> Option<u64> {
        let m = self.0.as_ptr();
        let pos = to_c_int(pos, "snapshot write position");
        let snap = snapshot.map_or(ptr::null_mut(), NonNull::as_ptr);
        // SAFETY: `m` is live and caller guarantees `state` and optional `snapshot`.
        let n = unsafe {
            require_states(m);
            snapshot_file_write((*m).ops, snap, state.as_ptr(), pos, fd)
        };
        u64::try_from(n).ok()
    }

    /// Reads a rolling snapshot from `fd`, returning `None` on error or corruption.
    pub fn snapshot_read(&self, fd: c_int) -> Option<NonNull<EremiteSnapshot>> {
        let m = self.0.as_ptr();
        // SAFETY: `m` is a live registered model; `snapshot_file_read` rejects invalid fds.
        NonNull::new(unsafe {
            require_states(m);
            snapshot_file_read((*m).ops, fd)
        })
    }

    /// Returns the 32-byte SHA-256 saved-state identity digest for this model.
    pub fn state_identity(&self) -> [u8; STATE_IDENTITY_BYTES] {
        let mut out = [0u8; STATE_IDENTITY_BYTES];
        // SAFETY: `self.0` is live and `out` has `STATE_IDENTITY_BYTES` writable bytes.
        unsafe { eremite_state_identity(self.0.as_ptr(), out.as_mut_ptr()) };
        out
    }

    /// Samples one token from a vocabulary row starting at `logits`.
    ///
    /// # Safety
    /// `logits` must be readable for `self.vocab_size()` contiguous `f32` values.
    pub unsafe fn sample(&self, logits: NonNull<f32>, sampler: &mut SamplerHandle) -> i32 {
        // SAFETY: Caller guarantees `logits` covers one vocabulary row; `sampler.0` is live.
        unsafe { eremite_sample(self.0.as_ptr(), logits.as_ptr(), sampler.0.as_ptr()) }
    }

    /// Decodes encoded prompt `media` items in order for this model's encoder.
    pub fn open_media(&self, media: &[Vec<u8>]) -> Result<MediaHandle, String> {
        let data: Vec<*const u8> = media.iter().map(Vec::as_ptr).collect();
        let len: Vec<usize> = media.iter().map(Vec::len).collect();
        let count = to_c_int(media.len(), "media count");
        let mut message = [0 as c_char; EREMITE_IMAGE_ERROR_BYTES];
        // SAFETY: `self.0` is live; `data` and `len` each have `count` valid entries.
        let raw = unsafe {
            eremite_media_open(
                self.0.as_ptr(),
                data.as_ptr(),
                len.as_ptr(),
                count,
                message.as_mut_ptr(),
                message.len(),
            )
        };
        NonNull::new(raw)
            .map(MediaHandle)
            .ok_or_else(|| c_error_string(&message))
    }

    /// Returns whether this model supports CTC word-level audio timestamp alignment.
    pub fn can_align_audio(&self) -> bool {
        // SAFETY: `self.0` points to a live registered model.
        unsafe { eremite_can_align_audio(self.0.as_ptr()) != 0 }
    }

    /// Aligns UTF-8 `transcript` against encoded `audio` bytes, returning words and duration.
    pub fn align_audio(
        &self,
        audio: &[u8],
        transcript: &str,
    ) -> Result<(Vec<EremiteAudioWord>, f64), String> {
        let mut raw_words: *mut EremiteAudioWord = ptr::null_mut();
        let mut count: c_int = 0;
        let mut duration: f64 = 0.0;
        let mut error = [0 as c_char; EREMITE_IMAGE_ERROR_BYTES];
        // SAFETY: `self.0` is live; input slices and output stack variables are valid.
        let ok = unsafe {
            eremite_align_audio(
                self.0.as_ptr(),
                audio.as_ptr(),
                audio.len(),
                transcript.as_ptr().cast::<c_char>(),
                transcript.len(),
                &raw mut raw_words,
                &raw mut count,
                &raw mut duration,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let result = if ok == 0 {
            let message = c_error_string(&error);
            Err(if message.is_empty() {
                "audio timestamp alignment failed".into()
            } else {
                message
            })
        } else if count > 0 && !raw_words.is_null() {
            // SAFETY: On success `eremite_align_audio` wrote `count` word descriptors to `raw_words`.
            let slice = unsafe { core::slice::from_raw_parts(raw_words, count as usize) };
            Ok((slice.to_vec(), duration))
        } else {
            Ok((Vec::new(), duration))
        };
        if !raw_words.is_null() {
            // SAFETY: Releases the array allocated by `eremite_align_audio` once.
            unsafe { eremite_audio_words_free(raw_words) };
        }
        result
    }

    /// Returns a process-lifetime shared reference to this model's tokenizer.
    pub fn tokenizer(&self) -> &'static Tokenizer {
        // SAFETY: `m.tk` is initialized once at registration, never freed, and internally locked.
        unsafe { &*(*self.0.as_ptr()).tk }
    }

    /// Allocates a cooperative execution stream bound to this model.
    pub fn new_stream(&self) -> StreamHandle {
        // SAFETY: `self.0` points to a live registered model on the engine thread.
        let raw = unsafe { eremite_stream_new(self.0.as_ptr()) };
        StreamHandle(NonNull::new(raw).unwrap_or_else(|| die_msg("out of memory")))
    }
}

/// Owned cooperative execution stream bound to one registered model.
pub struct StreamHandle(
    /// Live heap-allocated stream freed on drop.
    NonNull<EremiteStream>,
);

impl StreamHandle {
    /// Posts a prompt prefill call onto this stream.
    ///
    /// # Safety
    /// `state`, `tokens`, and any supplied `media` must stay alive and valid until the call ends.
    pub unsafe fn prefill(
        &self,
        state: NonNull<EremiteState>,
        tokens: &[i32],
        from: usize,
        replay: bool,
        capture: Option<usize>,
        media: Option<&MediaHandle>,
    ) {
        let len = to_c_int(tokens.len(), "prefill token count");
        let from = to_c_int(from, "prefill start position");
        let capture = capture.map_or(-1, |p| to_c_int(p, "prefill capture position"));
        let media_ptr = media.map_or(ptr::null(), |m| m.0.as_ptr());
        // SAFETY: Caller guarantees lifetime of `state`, `tokens`, and `media` until completion.
        unsafe {
            eremite_stream_prefill(
                self.0.as_ptr(),
                state.as_ptr(),
                tokens.as_ptr(),
                len,
                from,
                c_int::from(replay),
                capture,
                media_ptr,
            );
        }
    }

    /// Posts a batched single-token decode call onto this stream.
    ///
    /// # Safety
    /// Every handle in `states` must belong to this model and stay alive until the call ends.
    pub unsafe fn decode_rows(
        &self,
        states: &[NonNull<EremiteState>],
        tokens: &[i32],
        pos: &[i32],
    ) {
        assert!(
            tokens.len() == states.len() && pos.len() == states.len(),
            "a decoding call has a token and a position for each state"
        );
        let count = to_c_int(states.len(), "decode batch rows");
        let handles = states.as_ptr().cast::<*mut EremiteState>().cast_mut();
        // SAFETY: `NonNull<T>` has identical layout to `*mut T`; caller guarantees state lifetimes.
        unsafe {
            eremite_stream_decode_rows(
                self.0.as_ptr(),
                handles,
                tokens.as_ptr(),
                pos.as_ptr(),
                count,
            );
        }
    }

    /// Posts a speculative draft verification call onto this stream.
    ///
    /// # Safety
    /// `state`, `rows`, and `sampler` must stay valid and unaliased until the call ends.
    pub unsafe fn verify(
        &self,
        state: NonNull<EremiteState>,
        rows: &mut [i32],
        proposed: bool,
        pos: usize,
        sampler: &mut SamplerHandle,
    ) {
        // SAFETY: The caller keeps all arguments valid until verification finishes.
        unsafe { self.verify_with_choice(state, rows, proposed, pos, sampler, &DraftChoice::new()) }
    }

    /// Posts verification with the request's measured draft costs.
    ///
    /// # Safety
    /// The stream must be idle. The state, rows and sampler must remain live and exclusive until completion.
    pub unsafe fn verify_with_choice(
        &self,
        state: NonNull<EremiteState>,
        rows: &mut [i32],
        proposed: bool,
        pos: usize,
        sampler: &mut SamplerHandle,
        choice: &DraftChoice,
    ) {
        assert!(
            !rows.is_empty(),
            "a verify call needs at least one token row"
        );
        let drafts = to_c_int(rows.len() - 1, "verify draft count");
        let pos = to_c_int(pos, "verify position");
        let x = self.0.as_ptr();
        // SAFETY: Caller guarantees an idle stream and live arguments until completion.
        unsafe {
            require_states((*x).m);
            (*x).states[0] = state.as_ptr();
            (*x).tokens = rows.as_ptr();
            (*x).verify_rows = rows.as_mut_ptr();
            (*x).drafts = drafts;
            (*x).draft_choice = *choice;
            (*x).proposed = c_int::from(proposed);
            (*x).pos = pos;
            (*x).sampler = sampler.0.as_ptr();
            (*x).accepted = 0;
            post_call(x, StreamCall::Verify);
        }
    }

    /// Posts a decision model scoring call onto this stream.
    ///
    /// # Safety
    /// All supplied slices and any `media` must stay alive until the call ends.
    pub unsafe fn decide(
        &self,
        tokens: &[i32],
        state_tokens: usize,
        question_ends: &[i32],
        rows: &[i32],
        ids: &[i32],
        media: Option<&MediaHandle>,
    ) {
        assert_eq!(rows.len(), ids.len(), "a pass reads one token at each row");
        let tok_len = to_c_int(tokens.len(), "decision token count");
        let state_len = to_c_int(state_tokens, "decision state token count");
        let q_len = to_c_int(question_ends.len(), "decision question count");
        let id_len = to_c_int(ids.len(), "decision query count");
        let media_ptr = media.map_or(ptr::null(), |m| m.0.as_ptr());
        // SAFETY: Caller keeps slices and `media` alive until the call completes.
        unsafe {
            eremite_stream_decide(
                self.0.as_ptr(),
                tokens.as_ptr(),
                tok_len,
                state_len,
                question_ends.as_ptr(),
                q_len,
                rows.as_ptr(),
                ids.as_ptr(),
                id_len,
                media_ptr,
            );
        }
    }

    /// Posts an image generation or editing call onto this stream.
    ///
    /// # Safety
    /// All pointers referenced inside `request` must stay valid until the call ends.
    pub unsafe fn generate_image(&self, request: &EremiteImageRequest) {
        // SAFETY: Caller keeps buffers referenced by `request` alive until completion.
        unsafe { eremite_stream_generate_image(self.0.as_ptr(), request) };
    }

    /// Posts an audio-video generation call onto this stream.
    ///
    /// # Safety
    /// All pointers referenced inside `request` must stay valid until the call ends.
    pub unsafe fn generate_video(&self, request: &EremiteVideoRequest) {
        // SAFETY: Caller keeps buffers referenced by `request` alive until completion.
        unsafe { eremite_stream_generate_video(self.0.as_ptr(), request) };
    }

    /// Requests cooperative cancellation of the call running on this stream.
    pub fn cancel(&self) {
        // SAFETY: `self.0` points to a live stream.
        unsafe { eremite_stream_cancel(self.0.as_ptr()) };
    }

    /// Moves out the finished image call's encoded bytes and timings, or its failure.
    pub fn take_image_result(&self) -> Result<OwnedImageResult, MediaCallError> {
        let mut raw = EremiteImageResult::default();
        // SAFETY: `self.0` is live and `raw` receives ownership of `raw.data`.
        let ok = unsafe { eremite_stream_image_result(self.0.as_ptr(), &raw mut raw) != 0 };
        let result = if ok && !raw.data.is_null() {
            // SAFETY: On success `raw.data` holds `raw.len` encoded image bytes.
            let bytes = unsafe { core::slice::from_raw_parts(raw.data, raw.len) }.to_vec();
            Ok(OwnedImageResult {
                bytes,
                prompt_tokens: raw.prompt_tokens.max(0) as usize,
                prefill_seconds: raw.prefill_seconds.max(0.0),
                image_seconds: raw.image_seconds.max(0.0),
            })
        } else {
            let message = c_error_string(&raw.error);
            Err(MediaCallError {
                message: if message.is_empty() {
                    "image generation failed".into()
                } else {
                    message
                },
                invalid_input: raw.invalid_input != 0,
            })
        };
        // SAFETY: Releases `raw.data` once and clears `raw`.
        unsafe { eremite_image_result_free(&raw mut raw) };
        result
    }

    /// Moves out the finished video call's encoded MP4 bytes and timings, or its failure.
    pub fn take_video_result(&self) -> Result<OwnedVideoResult, MediaCallError> {
        let mut raw = EremiteVideoResult::default();
        // SAFETY: `self.0` is live and `raw` receives ownership of `raw.data`.
        let ok = unsafe { eremite_stream_video_result(self.0.as_ptr(), &raw mut raw) != 0 };
        let result = if ok && !raw.data.is_null() {
            // SAFETY: On success `raw.data` holds `raw.len` encoded MP4 bytes.
            let bytes = unsafe { core::slice::from_raw_parts(raw.data, raw.len) }.to_vec();
            Ok(OwnedVideoResult {
                bytes,
                width: raw.width,
                height: raw.height,
                frames: raw.frames,
                fps: raw.fps,
                prompt_tokens: raw.prompt_tokens.max(0) as usize,
                prefill_seconds: raw.prefill_seconds.max(0.0),
                video_seconds: raw.video_seconds.max(0.0),
            })
        } else {
            let message = c_error_string(&raw.error);
            Err(MediaCallError {
                message: if message.is_empty() {
                    "video generation failed".into()
                } else {
                    message
                },
                invalid_input: raw.invalid_input != 0,
            })
        };
        // SAFETY: Releases `raw.data` once and clears `raw`.
        unsafe { eremite_video_result_free(&raw mut raw) };
        result
    }

    /// Returns the number of drafts actually evaluated by the finished verify call.
    pub fn verified_drafts(&self) -> usize {
        // SAFETY: The stream owns its result until the next call.
        unsafe { (*self.0.as_ptr()).drafts.max(0) as usize }
    }

    /// Returns the next token sampled by the finished verify call and how many drafts were kept.
    pub fn next_token(&self) -> (i32, usize) {
        // SAFETY: `self.0` points to a live stream on the engine thread.
        unsafe {
            (
                (*self.0.as_ptr()).next,
                (*self.0.as_ptr()).accepted.max(0) as usize,
            )
        }
    }

    /// Returns the finished call's logits pointer, or `None` when the call did not fit.
    pub fn logits(&self) -> Option<NonNull<f32>> {
        // SAFETY: `self.0` points to a live stream.
        NonNull::new(unsafe { eremite_stream_logits(self.0.as_ptr()) }.cast_mut())
    }

    /// Returns the snapshot captured by the finished prefill call, if one was requested.
    pub fn captured_snapshot(&self) -> Option<NonNull<EremiteSnapshot>> {
        // SAFETY: `self.0` points to a live stream.
        NonNull::new(unsafe { (*self.0.as_ptr()).captured })
    }

    /// Returns the prefill summary for the finished prefill call.
    pub fn prefill_info(&self) -> EremitePrefillInfo {
        // SAFETY: `self.0` points to a live stream.
        unsafe { (*self.0.as_ptr()).info }
    }

    /// Sets the prompt position at which a running prefill yields for an SSD checkpoint, or disables it.
    pub fn set_checkpoint_after(&self, pos: Option<usize>) {
        let raw = pos.map_or(0, |p| to_c_int(p, "prefill checkpoint position"));
        // SAFETY: `self.0` points to a live stream on the engine thread.
        unsafe { eremite_stream_set_checkpoint_after(self.0.as_ptr(), raw) };
    }

    /// Returns the highest prompt position completed across all layers on this stream.
    pub fn prefill_completed(&self) -> usize {
        // SAFETY: `self.0` points to a live stream on the engine thread.
        unsafe { eremite_stream_prefill_completed(self.0.as_ptr()) }.max(0) as usize
    }

    /// Returns elapsed wall seconds at the completion of the latest all-layer prefill chunk.
    pub fn prefill_completed_seconds(&self) -> f64 {
        // SAFETY: `self.0` points to a live stream on the engine thread.
        unsafe { eremite_stream_prefill_completed_seconds(self.0.as_ptr()) }.max(0.0)
    }

    /// Returns whether this stream is yielded at a completed chunk awaiting an SSD checkpoint.
    pub fn checkpoint_pending(&self) -> bool {
        // SAFETY: `self.0` points to a live stream on the engine thread.
        unsafe { eremite_stream_checkpoint_pending(self.0.as_ptr()) != 0 }
    }

    /// Acknowledges a pending mid-prefill checkpoint and sets the next checkpoint threshold.
    pub fn ack_checkpoint(&self, next_pos: Option<usize>) {
        let raw = next_pos.map_or(0, |p| to_c_int(p, "next prefill checkpoint position"));
        // SAFETY: `self.0` points to a live stream on the engine thread.
        unsafe { eremite_stream_ack_checkpoint(self.0.as_ptr(), raw) };
    }
}

impl Drop for StreamHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` was allocated by `eremite_stream_new` and is freed once here.
        unsafe { eremite_stream_free(self.0.as_ptr()) };
    }
}

/// Advances `streams` cooperatively until one call completes, returning its index or `None`.
pub fn run_streams(streams: &[&StreamHandle]) -> Option<usize> {
    let raw: Vec<*mut EremiteStream> = streams.iter().map(|s| s.0.as_ptr()).collect();
    let count = to_c_int(raw.len(), "stream count");
    // SAFETY: Raw pointers are extracted before calling into the coroutine scheduler.
    let index = unsafe { eremite_run_streams(raw.as_ptr(), count) };
    usize::try_from(index).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use crate::engine::pass::pass_new;
    use crate::memory::{
        MemoryAdmission, MemoryKind, MemoryRole, MemorySlot, memory_account_init, memory_claim,
        memory_free, memory_slot_init, memory_slot_set_role,
    };
    use crate::platform::threads::threads_event_free;

    /// Serializes all tests that inspect or mutate global runtime scheduler state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Stack size in bytes for each mock coroutine pass.
    const MOCK_STACK_BYTES: usize = 1 << 20;
    /// Maximum committed virtual GPU jobs tracked in the circular array.
    const MAX_GPU_JOBS: usize = 16_384;
    /// Maximum mock models active in one virtual-clock scenario.
    const MOCK_MAX: usize = 4;
    /// Lower tolerance bound for 50/50 two-model GPU time sharing.
    const SHARE_TWO_LOW: f64 = 0.40;
    /// Upper tolerance bound for 50/50 two-model GPU time sharing.
    const SHARE_TWO_HIGH: f64 = 0.60;
    /// Lower tolerance bound for 33/33/33 three-model GPU time sharing.
    const SHARE_THREE_LOW: f64 = 0.25;
    /// Upper tolerance bound for 33/33/33 three-model GPU time sharing.
    const SHARE_THREE_HIGH: f64 = 0.42;

    /// Returns a zeroed `ModelOps` table suitable for selective mock callback initialization.
    const fn empty_model_ops(family: *const c_char) -> ModelOps {
        ModelOps {
            family,
            ..ModelOps::empty()
        }
    }

    // ---- virtual-clock GPU harness (ported from tests/unit/stream_turns.c) ----

    /// Sentinel address assigned to `GPU` and opaque state pointers in virtual-clock tests.
    static mut FAKE_GPU_SENTINEL: c_int = 0;
    /// Current virtual clock time in seconds.
    static mut FAKE_CLOCK: c_double = 0.0;
    /// Last committed virtual GPU command buffer number.
    static mut FAKE_COMMITTED: u64 = 0;
    /// Completion timestamp of each virtual GPU command buffer slot.
    static mut FAKE_DONE_AT: [c_double; MAX_GPU_JOBS] = [0.0; MAX_GPU_JOBS];
    /// Poll counter for each virtual GPU command buffer slot.
    static mut FAKE_POLLS: [c_int; MAX_GPU_JOBS] = [0; MAX_GPU_JOBS];
    /// Set to `1` when the scheduler enters `THREAD_WAIT_READ`.
    static mut SAW_WAIT_READ_STATE: c_int = 0;

    /// Returns the virtual clock time in seconds.
    fn fake_now() -> c_double {
        // SAFETY: Serialized by `TEST_LOCK`.
        unsafe { ptr::read(&raw const FAKE_CLOCK) }
    }

    /// Returns the latest committed virtual command buffer number.
    unsafe fn fake_gpu_last_committed(_g: *mut Gpu) -> u64 {
        // SAFETY: Serialized by `TEST_LOCK`.
        unsafe { ptr::read(&raw const FAKE_COMMITTED) }
    }

    /// Polls whether virtual command buffer `number` completed, advancing time on poll 2.
    unsafe fn fake_gpu_has_finished(_g: *mut Gpu, number: u64) -> c_int {
        if number == 0 {
            return 1;
        }
        let slot = (number as usize) % MAX_GPU_JOBS;
        // SAFETY: Serialized by `TEST_LOCK`; `slot < MAX_GPU_JOBS`.
        unsafe {
            let done_ptr = (&raw const FAKE_DONE_AT).cast::<c_double>().add(slot);
            let done_at = done_ptr.read();
            if ptr::read(&raw const FAKE_CLOCK) >= done_at {
                return 1;
            }
            let poll_ptr = (&raw mut FAKE_POLLS).cast::<c_int>().add(slot);
            let next_poll = poll_ptr.read() + 1;
            poll_ptr.write(next_poll);
            if next_poll >= 2 {
                ptr::write(&raw mut FAKE_CLOCK, done_at);
                return 1;
            }
            0
        }
    }

    /// Advances the virtual clock to the completion timestamp of command buffer `number`.
    unsafe fn fake_gpu_wait_until_finished(_g: *mut Gpu, number: u64) {
        if number == 0 {
            return;
        }
        let slot = (number as usize) % MAX_GPU_JOBS;
        // SAFETY: Serialized by `TEST_LOCK`; `slot < MAX_GPU_JOBS`.
        unsafe {
            let target = (&raw const FAKE_DONE_AT)
                .cast::<c_double>()
                .add(slot)
                .read();
            if ptr::read(&raw const FAKE_CLOCK) < target {
                ptr::write(&raw mut FAKE_CLOCK, target);
            }
        }
    }

    /// Records when the engine enters `THREAD_WAIT_READ`.
    unsafe fn fake_gpu_set_thread_state(_g: *mut Gpu, state: c_int) {
        if state == THREAD_WAIT_READ {
            // SAFETY: Serialized by `TEST_LOCK`.
            unsafe { ptr::write(&raw mut SAW_WAIT_READ_STATE, 1) };
        }
    }

    /// Commits a virtual GPU job lasting `duration` seconds on the FIFO virtual queue.
    unsafe fn fake_gpu_submit(duration: c_double) -> u64 {
        // SAFETY: Serialized by `TEST_LOCK`.
        unsafe {
            let mut start = ptr::read(&raw const FAKE_CLOCK);
            let prev = ptr::read(&raw const FAKE_COMMITTED);
            if prev != 0 {
                let tail = (&raw const FAKE_DONE_AT)
                    .cast::<c_double>()
                    .add((prev as usize) % MAX_GPU_JOBS)
                    .read();
                if tail > start {
                    start = tail;
                }
            }
            let number = prev + 1;
            ptr::write(&raw mut FAKE_COMMITTED, number);
            let slot = (number as usize) % MAX_GPU_JOBS;
            (&raw mut FAKE_DONE_AT)
                .cast::<c_double>()
                .add(slot)
                .write(start + duration);
            (&raw mut FAKE_POLLS).cast::<c_int>().add(slot).write(0);
            number
        }
    }

    /// Wait context for awaiting one virtual GPU command buffer inside a mock pass.
    #[repr(C)]
    struct FakeGpuWait {
        /// Command buffer sequence number.
        number: u64,
    }

    /// Readiness callback for [`FakeGpuWait`].
    unsafe extern "C" fn fake_gpu_wait_ready(context: *mut c_void) -> c_int {
        // SAFETY: `context` points to a stack `FakeGpuWait`.
        unsafe {
            let w = context.cast::<FakeGpuWait>();
            fake_gpu_has_finished(ptr::null_mut(), (*w).number)
        }
    }

    /// Blocking callback for [`FakeGpuWait`].
    unsafe extern "C" fn fake_gpu_wait_block(context: *mut c_void) {
        // SAFETY: `context` points to a stack `FakeGpuWait`.
        unsafe {
            let w = context.cast::<FakeGpuWait>();
            fake_gpu_wait_until_finished(ptr::null_mut(), (*w).number);
        }
    }

    /// Submits a virtual GPU job lasting `duration` seconds and yields until it completes.
    unsafe fn mock_run_gpu(duration: c_double) {
        // SAFETY: Called inside a mock coroutine pass under `TEST_LOCK`.
        unsafe {
            let mut gw = FakeGpuWait {
                number: fake_gpu_submit(duration),
            };
            let wait = PassWait {
                ready: Some(fake_gpu_wait_ready),
                block: Some(fake_gpu_wait_block),
                context: (&raw mut gw).cast::<c_void>(),
                kind: PASS_WAIT_GPU,
                notify: None,
            };
            pass_wait(&raw const wait);
        }
    }

    /// Role of a mock model in a virtual-clock scenario.
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum MockRole {
        /// Language model supporting prefill and decode.
        Llm,
        /// Video model supporting `generate_video`.
        Video,
        /// Decision model supporting `decide`.
        Decide,
    }

    /// Per-model configuration and accounting for virtual-clock stream tests.
    #[derive(Clone, Copy)]
    struct MockModel {
        /// Number of layers or slices per call.
        steps: c_int,
        /// Virtual GPU seconds consumed per step or decode call.
        step_s: c_double,
        /// Non-zero to commit GPU work without waiting before checking `wait`.
        deferred_gpu: c_int,
        /// Non-zero to include a simulated read wait inside a decode call.
        with_read_wait: c_int,
        /// Non-zero to wait on a background off-GPU task after GPU steps finish.
        with_background_wait: c_int,
        /// Completion flag toggled by the test driver for the background wait.
        background_done: c_int,
        /// Wake event captured by the background wait's notify callback.
        background_event: *mut ThreadsEvent,
        /// Cumulative virtual GPU seconds executed by this model.
        total_gpu_s: c_double,
        /// Number of steps or decode calls completed by this model.
        completed_steps: c_int,
        /// Latest peer pass count delivered by the engine.
        other_passes: c_int,
        /// Latest measured turn budget in seconds delivered by the engine.
        turn_budget: c_double,
        /// Largest positive turn budget observed during contended steps.
        max_turn_budget: c_double,
        /// Non-zero if this model ran at least one step uncontended.
        saw_solo: c_int,
        /// Non-zero if this model ran at least one step contended.
        saw_contended: c_int,
        /// Non-zero if this model returned to solo after being contended.
        saw_solo_after_contended: c_int,
        /// Dummy logits buffer returned by mock prefill, decode, and decide calls.
        logits: [f32; 4],
    }

    impl MockModel {
        /// Returns a zeroed mock model slot.
        const fn zeroed() -> Self {
            Self {
                steps: 0,
                step_s: 0.0,
                deferred_gpu: 0,
                with_read_wait: 0,
                with_background_wait: 0,
                background_done: 0,
                background_event: ptr::null_mut(),
                total_gpu_s: 0.0,
                completed_steps: 0,
                other_passes: 0,
                turn_budget: 0.0,
                max_turn_budget: 0.0,
                saw_solo: 0,
                saw_contended: 0,
                saw_solo_after_contended: 0,
                logits: [0.0; 4],
            }
        }
    }

    /// Backing storage for per-slot mock model configuration and counters.
    static mut MOCKS: [MockModel; MOCK_MAX] = [MockModel::zeroed(); MOCK_MAX];
    /// Backing storage for registered mock [`EremiteModel`] handles.
    static mut MOCK_MODELS: [core::mem::MaybeUninit<EremiteModel>; MOCK_MAX] =
        [const { core::mem::MaybeUninit::zeroed() }; MOCK_MAX];

    /// Returns a raw mutable pointer to mock model slot `idx`.
    #[inline]
    unsafe fn mock_ptr(idx: usize) -> *mut MockModel {
        // SAFETY: Caller guarantees `idx < MOCK_MAX` under `TEST_LOCK`.
        unsafe { (&raw mut MOCKS).cast::<MockModel>().add(idx) }
    }

    /// Returns a raw mutable pointer to registered mock [`EremiteModel`] slot `idx`.
    #[inline]
    unsafe fn mock_model_ptr(idx: usize) -> *mut EremiteModel {
        // SAFETY: Caller guarantees `idx < MOCK_MAX` under `TEST_LOCK`.
        unsafe { (&raw mut MOCK_MODELS).cast::<EremiteModel>().add(idx) }
    }

    /// Readiness callback for simulated off-GPU background work.
    unsafe extern "C" fn mock_bg_ready(context: *mut c_void) -> c_int {
        // SAFETY: `context` points to a slot in `MOCKS`.
        unsafe { (*context.cast::<MockModel>()).background_done }
    }

    /// Notify callback storing the scheduler's wake event for the test driver.
    unsafe extern "C" fn mock_bg_notify(context: *mut c_void, event: *mut ThreadsEvent) {
        // SAFETY: `context` points to a slot in `MOCKS`.
        unsafe { (*context.cast::<MockModel>()).background_event = event };
    }

    /// Context for a simulated expert-read wait completing when notified.
    #[repr(C)]
    struct MockReadWait {
        /// Number of notify completions recorded.
        checks: c_int,
        /// Virtual time added when the simulated read completes.
        duration: c_double,
    }

    /// Readiness callback for [`MockReadWait`].
    unsafe extern "C" fn mock_read_ready(context: *mut c_void) -> c_int {
        // SAFETY: `context` points to a stack `MockReadWait`.
        unsafe { c_int::from((*context.cast::<MockReadWait>()).checks > 0) }
    }

    /// Notify callback advancing the virtual clock and signaling `event`.
    unsafe extern "C" fn mock_read_notify(context: *mut c_void, event: *mut ThreadsEvent) {
        // SAFETY: `context` points to a stack `MockReadWait`; `event` is live.
        unsafe {
            let rw = context.cast::<MockReadWait>();
            (*rw).checks += 1;
            let now_t = ptr::read(&raw const FAKE_CLOCK);
            ptr::write(&raw mut FAKE_CLOCK, now_t + (*rw).duration);
            threads_event_signal(event);
        }
    }

    /// Runs a mock pass's multi-step GPU loop for slot `idx`.
    unsafe fn mock_run_steps(idx: usize, wait: *const PassWait) {
        // SAFETY: Runs inside a mock coroutine pass under `TEST_LOCK`.
        unsafe {
            let mm = mock_ptr(idx);
            for _ in 0..(*mm).steps {
                if (*mm).other_passes == 0 && (*mm).turn_budget <= 0.0 {
                    (*mm).saw_solo = 1;
                    if (*mm).saw_contended != 0 {
                        (*mm).saw_solo_after_contended = 1;
                    }
                } else {
                    (*mm).saw_contended = 1;
                }
                if (*mm).deferred_gpu != 0 {
                    if !wait.is_null() {
                        pass_wait(wait);
                    }
                    let _ = fake_gpu_submit((*mm).step_s);
                    (*mm).total_gpu_s += (*mm).step_s;
                    (*mm).completed_steps += 1;
                } else {
                    mock_run_gpu((*mm).step_s);
                    (*mm).total_gpu_s += (*mm).step_s;
                    (*mm).completed_steps += 1;
                    if !wait.is_null() {
                        pass_wait(wait);
                    }
                }
            }
            let committed = ptr::read(&raw const FAKE_COMMITTED);
            if (*mm).deferred_gpu != 0 && committed != 0 {
                let mut gw = FakeGpuWait { number: committed };
                let end_wait = PassWait {
                    ready: Some(fake_gpu_wait_ready),
                    block: Some(fake_gpu_wait_block),
                    context: (&raw mut gw).cast::<c_void>(),
                    kind: PASS_WAIT_GPU,
                    notify: None,
                };
                pass_wait(&raw const end_wait);
            }
            if (*mm).with_background_wait != 0 {
                let bg_wait = PassWait {
                    ready: Some(mock_bg_ready),
                    block: None,
                    context: mm.cast::<c_void>(),
                    kind: PASS_WAIT_OTHER,
                    notify: Some(mock_bg_notify),
                };
                pass_wait(&raw const bg_wait);
            }
        }
    }

    /// Runs one mock decoding call for slot `idx`.
    unsafe fn mock_decode_slot(idx: usize) -> *const f32 {
        // SAFETY: Runs inside a mock coroutine pass under `TEST_LOCK`.
        unsafe {
            let mm = mock_ptr(idx);
            if (*mm).other_passes == 0 && (*mm).turn_budget <= 0.0 {
                (*mm).saw_solo = 1;
                if (*mm).saw_contended != 0 {
                    (*mm).saw_solo_after_contended = 1;
                }
            } else {
                (*mm).saw_contended = 1;
            }
            if (*mm).with_read_wait != 0 {
                let mut rw = MockReadWait {
                    checks: 0,
                    duration: (*mm).step_s * 0.5,
                };
                let read_wait = PassWait {
                    ready: Some(mock_read_ready),
                    block: None,
                    context: (&raw mut rw).cast::<c_void>(),
                    kind: PASS_WAIT_READ,
                    notify: Some(mock_read_notify),
                };
                pass_wait(&raw const read_wait);
                mock_run_gpu((*mm).step_s * 0.5);
            } else {
                mock_run_gpu((*mm).step_s);
            }
            (*mm).total_gpu_s += (*mm).step_s;
            (*mm).completed_steps += 1;
            (&raw const (*mm).logits).cast::<f32>()
        }
    }

    /// Allocates a coroutine pass for a mock model.
    unsafe extern "C" fn mock_pass_new(
        body: unsafe extern "C" fn(*mut c_void),
        argument: *mut c_void,
    ) -> *mut Pass {
        // SAFETY: Delegates directly to `pass_new`.
        unsafe { pass_new(body, argument, MOCK_STACK_BYTES) }
    }

    /// No-op pass begin callback for mock models.
    unsafe extern "C" fn mock_pass_begin() {}
    /// No-op pass end callback for mock models.
    unsafe extern "C" fn mock_pass_end() {}
    /// Returns a fixed vocabulary size (`4`) for mock models.
    unsafe extern "C" fn mock_vocab_size() -> c_int {
        4
    }
    /// Returns `from` unchanged as the replay start offset.
    unsafe extern "C" fn mock_replay_start(from: c_int) -> c_int {
        from
    }

    macro_rules! define_mock_ops {
        (
            $idx:literal,
            $set_other:ident,
            $set_budget:ident,
            $prefill:ident,
            $decode:ident,
            $decide:ident,
            $video:ident,
            $llm_ops:ident,
            $video_ops:ident,
            $decide_ops:ident
        ) => {
            /// Records peer pass count for mock slot `$idx`.
            unsafe extern "C" fn $set_other(passes: c_int) {
                // SAFETY: Serialized by `TEST_LOCK`.
                unsafe { (*mock_ptr($idx)).other_passes = passes };
            }
            /// Records measured turn budget for mock slot `$idx`.
            unsafe extern "C" fn $set_budget(seconds: c_double) {
                // SAFETY: Serialized by `TEST_LOCK`.
                unsafe {
                    let mm = mock_ptr($idx);
                    (*mm).turn_budget = seconds;
                    if seconds > (*mm).max_turn_budget {
                        (*mm).max_turn_budget = seconds;
                    }
                }
            }
            /// Runs mock prefill steps for slot `$idx`.
            #[allow(clippy::too_many_arguments)]
            unsafe extern "C" fn $prefill(
                _s: *mut ModelState,
                _tokens: *const c_int,
                _n: c_int,
                _from: c_int,
                _replay: c_int,
                _capture: c_int,
                _captured: *mut *mut ModelSnapshot,
                _every: *mut c_float,
                wait: *const PassWait,
            ) -> *const c_float {
                // SAFETY: Runs inside mock coroutine pass under `TEST_LOCK`.
                unsafe {
                    mock_run_steps($idx, wait);
                    (&raw const (*mock_ptr($idx)).logits).cast::<c_float>()
                }
            }
            /// Runs one mock decode step for slot `$idx`.
            unsafe extern "C" fn $decode(
                _states: *const *mut ModelState,
                _tokens: *const c_int,
                _pos: *const c_int,
                _m: c_int,
            ) -> *const c_float {
                // SAFETY: Runs inside mock coroutine pass under `TEST_LOCK`.
                unsafe { mock_decode_slot($idx) }
            }
            /// Runs mock decision steps for slot `$idx`.
            #[allow(clippy::too_many_arguments)]
            unsafe extern "C" fn $decide(
                _tokens: *const c_int,
                _n: c_int,
                _state_tokens: c_int,
                _question_ends: *const c_int,
                _questions: c_int,
                _rows: *const c_int,
                _ids: *const c_int,
                _count: c_int,
                _media: *const Media,
                _nmedia: c_int,
                wait: *const PassWait,
            ) -> *const c_float {
                // SAFETY: Runs inside mock coroutine pass under `TEST_LOCK`.
                unsafe {
                    mock_run_steps($idx, wait);
                    (&raw const (*mock_ptr($idx)).logits).cast::<c_float>()
                }
            }
            /// Runs mock video generation steps for slot `$idx`.
            unsafe extern "C" fn $video(
                _req: *const VideoRequest,
                wait: *const PassWait,
                _cancelled: *const AtomicI32,
                out: *mut VideoResult,
            ) -> c_int {
                // SAFETY: Runs inside mock coroutine pass under `TEST_LOCK`.
                unsafe {
                    *out = core::mem::zeroed();
                    mock_run_steps($idx, wait);
                    (*out).data = xmalloc(1).cast::<u8>();
                    (*out).len = 1;
                    1
                }
            }
            /// Mock LLM `ModelOps` table for slot `$idx`.
            static $llm_ops: ModelOps = ModelOps {
                vocab_size: Some(mock_vocab_size),
                replay_start: Some(mock_replay_start),
                prefill: Some($prefill),
                decode_rows: Some($decode),
                pass_new: Some(mock_pass_new),
                pass_begin: Some(mock_pass_begin),
                pass_end: Some(mock_pass_end),
                set_other_passes: Some($set_other),
                set_turn_budget: Some($set_budget),
                ..empty_model_ops(c"MockLLM".as_ptr())
            };
            /// Mock video `ModelOps` table for slot `$idx`.
            static $video_ops: ModelOps = ModelOps {
                vocab_size: Some(mock_vocab_size),
                generate_video: Some($video),
                pass_new: Some(mock_pass_new),
                pass_begin: Some(mock_pass_begin),
                pass_end: Some(mock_pass_end),
                set_other_passes: Some($set_other),
                set_turn_budget: Some($set_budget),
                ..empty_model_ops(c"MockVideo".as_ptr())
            };
            /// Mock decision `ModelOps` table for slot `$idx`.
            static $decide_ops: ModelOps = ModelOps {
                vocab_size: Some(mock_vocab_size),
                decide: Some($decide),
                pass_new: Some(mock_pass_new),
                pass_begin: Some(mock_pass_begin),
                pass_end: Some(mock_pass_end),
                set_other_passes: Some($set_other),
                set_turn_budget: Some($set_budget),
                ..empty_model_ops(c"MockDecide".as_ptr())
            };
        };
    }

    define_mock_ops!(
        0,
        mock_set_other_0,
        mock_set_budget_0,
        mock_prefill_0,
        mock_decode_0,
        mock_decide_0,
        mock_video_0,
        MOCK_LLM_OPS_0,
        MOCK_VIDEO_OPS_0,
        MOCK_DECIDE_OPS_0
    );
    define_mock_ops!(
        1,
        mock_set_other_1,
        mock_set_budget_1,
        mock_prefill_1,
        mock_decode_1,
        mock_decide_1,
        mock_video_1,
        MOCK_LLM_OPS_1,
        MOCK_VIDEO_OPS_1,
        MOCK_DECIDE_OPS_1
    );
    define_mock_ops!(
        2,
        mock_set_other_2,
        mock_set_budget_2,
        mock_prefill_2,
        mock_decode_2,
        mock_decide_2,
        mock_video_2,
        MOCK_LLM_OPS_2,
        MOCK_VIDEO_OPS_2,
        MOCK_DECIDE_OPS_2
    );
    define_mock_ops!(
        3,
        mock_set_other_3,
        mock_set_budget_3,
        mock_prefill_3,
        mock_decode_3,
        mock_decide_3,
        mock_video_3,
        MOCK_LLM_OPS_3,
        MOCK_VIDEO_OPS_3,
        MOCK_DECIDE_OPS_3
    );

    /// Returns the mock [`ModelOps`] table for slot `idx` and `role`.
    fn mock_ops_for(idx: usize, role: MockRole) -> *const ModelOps {
        let llm = [
            &raw const MOCK_LLM_OPS_0,
            &raw const MOCK_LLM_OPS_1,
            &raw const MOCK_LLM_OPS_2,
            &raw const MOCK_LLM_OPS_3,
        ];
        let video = [
            &raw const MOCK_VIDEO_OPS_0,
            &raw const MOCK_VIDEO_OPS_1,
            &raw const MOCK_VIDEO_OPS_2,
            &raw const MOCK_VIDEO_OPS_3,
        ];
        let decide = [
            &raw const MOCK_DECIDE_OPS_0,
            &raw const MOCK_DECIDE_OPS_1,
            &raw const MOCK_DECIDE_OPS_2,
            &raw const MOCK_DECIDE_OPS_3,
        ];
        match role {
            MockRole::Video => video[idx],
            MockRole::Decide => decide[idx],
            MockRole::Llm => llm[idx],
        }
    }

    /// RAII guard restoring global runtime hooks and scheduler state after each test.
    struct WorldGuard;

    impl Drop for WorldGuard {
        fn drop(&mut self) {
            // SAFETY: Runs while caller still holds `TEST_LOCK`.
            unsafe {
                ptr::write(&raw mut TEST_HOOKS, None);
                ptr::write(&raw mut TURN_OWNER, ptr::null_mut());
                ptr::write(&raw mut TURN_STARTED_AT, 0.0);
                ptr::write(&raw mut GPU, ptr::null_mut());
                ptr::write(&raw mut NMODELS, 0);
                let ev = WAKE.swap(ptr::null_mut(), Ordering::AcqRel);
                if !ev.is_null() {
                    threads_event_free(ev);
                }
            }
        }
    }

    /// Resets the virtual clock, virtual GPU, test hooks, and mock model registry.
    unsafe fn reset_world(roles: &[MockRole]) -> WorldGuard {
        // SAFETY: Caller holds `TEST_LOCK`.
        unsafe {
            ptr::write(
                &raw mut TEST_HOOKS,
                Some(TestHooks {
                    now: fake_now,
                    gpu_last_committed: fake_gpu_last_committed,
                    gpu_has_finished: fake_gpu_has_finished,
                    gpu_wait_until_finished: fake_gpu_wait_until_finished,
                    gpu_set_thread_state: fake_gpu_set_thread_state,
                }),
            );
            ptr::write(&raw mut FAKE_CLOCK, 1.0);
            ptr::write(&raw mut FAKE_COMMITTED, 0);
            ptr::write_bytes(
                (&raw mut FAKE_DONE_AT).cast::<u8>(),
                0,
                size_of::<[c_double; MAX_GPU_JOBS]>(),
            );
            ptr::write_bytes(
                (&raw mut FAKE_POLLS).cast::<u8>(),
                0,
                size_of::<[c_int; MAX_GPU_JOBS]>(),
            );
            ptr::write(&raw mut SAW_WAIT_READ_STATE, 0);
            ptr::write(&raw mut CALLS_POSTED, 0);
            ptr::write(&raw mut TURN_OWNER, ptr::null_mut());
            ptr::write(&raw mut TURN_STARTED_AT, 0.0);
            ptr::write(&raw mut RUN_STREAMS_FIRST, 0);
            ptr::write(&raw mut PROC, EremiteProcess::zeroed());
            WOKEN.store(0, Ordering::SeqCst);
            if WAKE.load(Ordering::Acquire).is_null() {
                WAKE.store(threads_event_new(), Ordering::Release);
            }
            ptr::write(&raw mut GPU, (&raw mut FAKE_GPU_SENTINEL).cast::<Gpu>());
            ptr::write(&raw mut NMODELS, roles.len() as c_int);
            ptr::write_bytes(
                (&raw mut MOCKS).cast::<u8>(),
                0,
                size_of::<[MockModel; MOCK_MAX]>(),
            );
            ptr::write_bytes(
                (&raw mut MOCK_MODELS).cast::<u8>(),
                0,
                size_of::<[EremiteModel; MOCK_MAX]>(),
            );
            for (i, &role) in roles.iter().enumerate() {
                let em = mock_model_ptr(i);
                (*em).ops = mock_ops_for(i, role);
                (*em).dir = c"mock".as_ptr().cast_mut();
                (*em).loaded.store(1, Ordering::Release);
                set_model_at(i as c_int, em);
            }
        }
        WorldGuard
    }

    #[test]
    fn stream_turns_video_heavy_vs_llm_decode() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and GPU hooks active.
        unsafe {
            let _guard = reset_world(&[MockRole::Video, MockRole::Llm]);
            (*mock_ptr(0)).steps = 20;
            (*mock_ptr(0)).step_s = 0.100;
            (*mock_ptr(1)).step_s = 0.020;

            let sv = eremite_stream_new(mock_model_ptr(0));
            let sl = eremite_stream_new(mock_model_ptr(1));
            let streams = [sv, sl];

            let vreq = EremiteVideoRequest {
                prompt: c"test".as_ptr(),
                ..EremiteVideoRequest::default()
            };
            let mut st = (&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>();
            let tok: i32 = 1;
            let pos: i32 = 0;
            eremite_stream_generate_video(sv, &raw const vreq);
            eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);

            loop {
                let done = eremite_run_streams(streams.as_ptr(), 2);
                if done == 0 {
                    break;
                }
                if done == 1 {
                    eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);
                }
            }

            assert_eq!((*mock_ptr(0)).completed_steps, 20);
            let v_s = (*mock_ptr(0)).total_gpu_s;
            let l_s = (*mock_ptr(1)).total_gpu_s;
            let total = v_s + l_s;
            let video_share = v_s / total;
            let llm_share = l_s / total;
            assert!(
                (SHARE_TWO_LOW..=SHARE_TWO_HIGH).contains(&video_share)
                    && (SHARE_TWO_LOW..=SHARE_TWO_HIGH).contains(&llm_share),
                "heavy video ({video_share:.3}) and short LLM decode ({llm_share:.3}) must share GPU evenly"
            );

            let _ = eremite_run_streams(&raw const sl, 1);
            eremite_stream_free(sv);
            eremite_stream_free(sl);
        }
    }

    #[test]
    fn stream_turns_video_light_vs_llm_heavy() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and GPU hooks active.
        unsafe {
            let _guard = reset_world(&[MockRole::Video, MockRole::Llm]);
            (*mock_ptr(0)).steps = 200;
            (*mock_ptr(0)).step_s = 0.005;
            (*mock_ptr(1)).step_s = 0.050;

            let sv = eremite_stream_new(mock_model_ptr(0));
            let sl = eremite_stream_new(mock_model_ptr(1));
            let streams = [sv, sl];

            let vreq = EremiteVideoRequest {
                prompt: c"test".as_ptr(),
                ..EremiteVideoRequest::default()
            };
            let mut st = (&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>();
            let tok: i32 = 1;
            let pos: i32 = 0;
            eremite_stream_generate_video(sv, &raw const vreq);
            eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);

            loop {
                let done = eremite_run_streams(streams.as_ptr(), 2);
                if done == 0 {
                    break;
                }
                if done == 1 {
                    eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);
                }
            }

            assert_eq!((*mock_ptr(0)).completed_steps, 200);
            let v_s = (*mock_ptr(0)).total_gpu_s;
            let l_s = (*mock_ptr(1)).total_gpu_s;
            let total = v_s + l_s;
            let video_share = v_s / total;
            let llm_share = l_s / total;
            assert!(
                (SHARE_TWO_LOW..=SHARE_TWO_HIGH).contains(&video_share)
                    && (SHARE_TWO_LOW..=SHARE_TWO_HIGH).contains(&llm_share),
                "short video ({video_share:.3}) and heavy LLM decode ({llm_share:.3}) must share GPU evenly"
            );

            let _ = eremite_run_streams(&raw const sl, 1);
            eremite_stream_free(sv);
            eremite_stream_free(sl);
        }
    }

    #[test]
    fn stream_turns_video_vs_llm_prefill() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and GPU hooks active.
        unsafe {
            let _guard = reset_world(&[MockRole::Video, MockRole::Llm]);
            (*mock_ptr(0)).steps = 20;
            (*mock_ptr(0)).step_s = 0.120;
            (*mock_ptr(1)).steps = 120;
            (*mock_ptr(1)).step_s = 0.020;

            let sv = eremite_stream_new(mock_model_ptr(0));
            let sp = eremite_stream_new(mock_model_ptr(1));
            let streams = [sv, sp];

            let vreq = EremiteVideoRequest {
                prompt: c"test".as_ptr(),
                ..EremiteVideoRequest::default()
            };
            let st = (&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>();
            let prompt = [1i32, 2, 3, 4];
            eremite_stream_generate_video(sv, &raw const vreq);
            eremite_stream_prefill(sp, st, prompt.as_ptr(), 4, 0, 0, -1, ptr::null());

            let _ = eremite_run_streams(streams.as_ptr(), 2);
            let v_at_first = (*mock_ptr(0)).total_gpu_s;
            let p_at_first = (*mock_ptr(1)).total_gpu_s;
            let total = v_at_first + p_at_first;
            let video_share = v_at_first / total;
            let prefill_share = p_at_first / total;
            assert!(
                (SHARE_TWO_LOW..=SHARE_TWO_HIGH).contains(&video_share)
                    && (SHARE_TWO_LOW..=SHARE_TWO_HIGH).contains(&prefill_share),
                "video ({video_share:.3}) and LLM prefill ({prefill_share:.3}) must interleave evenly"
            );

            let _ = eremite_run_streams(streams.as_ptr(), 2);
            eremite_stream_free(sv);
            eremite_stream_free(sp);
        }
    }

    #[test]
    fn stream_turns_dynamic_solo_contended_solo() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and GPU hooks active.
        unsafe {
            let vreq = EremiteVideoRequest {
                prompt: c"test".as_ptr(),
                ..EremiteVideoRequest::default()
            };
            let mut st = (&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>();
            let tok: i32 = 1;
            let pos: i32 = 0;

            {
                let _guard = reset_world(&[MockRole::Video, MockRole::Llm]);
                (*mock_ptr(0)).steps = 30;
                (*mock_ptr(0)).step_s = 0.050;
                (*mock_ptr(1)).step_s = 0.025;

                let sv = eremite_stream_new(mock_model_ptr(0));
                let sl = eremite_stream_new(mock_model_ptr(1));
                let streams = [sv, sl];

                eremite_stream_generate_video(sv, &raw const vreq);
                eremite_wake();
                let _ = eremite_run_streams(&raw const sv, 1);

                eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);
                let mut llm_done = 0;
                while llm_done < 10 {
                    let done = eremite_run_streams(streams.as_ptr(), 2);
                    if done == 1 {
                        llm_done += 1;
                        if llm_done < 10 {
                            eremite_stream_decode_rows(
                                sl,
                                &raw mut st,
                                &raw const tok,
                                &raw const pos,
                                1,
                            );
                        }
                    } else if done == 0 {
                        break;
                    }
                }
                if (*sv).call != StreamCall::None {
                    let _ = eremite_run_streams(&raw const sv, 1);
                }

                let m0 = *mock_ptr(0);
                assert!(
                    m0.saw_solo != 0
                        && m0.saw_contended != 0
                        && m0.saw_solo_after_contended != 0
                        && m0.max_turn_budget > 0.0
                        && m0.turn_budget == 0.0,
                    "video must transition solo -> contended -> solo with measured turn budgets"
                );
                eremite_stream_free(sv);
                eremite_stream_free(sl);
            }

            {
                let _guard = reset_world(&[MockRole::Video, MockRole::Llm]);
                (*mock_ptr(0)).steps = 6;
                (*mock_ptr(0)).step_s = 0.040;
                (*mock_ptr(1)).step_s = 0.020;

                let sv = eremite_stream_new(mock_model_ptr(0));
                let sl = eremite_stream_new(mock_model_ptr(1));
                let streams = [sv, sl];

                eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);
                let _ = eremite_run_streams(&raw const sl, 1);
                eremite_stream_generate_video(sv, &raw const vreq);
                eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);
                loop {
                    let done = eremite_run_streams(streams.as_ptr(), 2);
                    if done == 0 {
                        break;
                    }
                    if done == 1 {
                        eremite_stream_decode_rows(
                            sl,
                            &raw mut st,
                            &raw const tok,
                            &raw const pos,
                            1,
                        );
                    }
                }
                let _ = eremite_run_streams(&raw const sl, 1);
                eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);
                let _ = eremite_run_streams(&raw const sl, 1);

                let m1 = *mock_ptr(1);
                assert!(
                    m1.saw_solo != 0 && m1.saw_contended != 0 && m1.saw_solo_after_contended != 0,
                    "LLM must transition solo -> contended -> solo"
                );
                eremite_stream_free(sv);
                eremite_stream_free(sl);
            }
        }
    }

    #[test]
    fn stream_turns_three_models_balanced() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and GPU hooks active.
        unsafe {
            let _guard = reset_world(&[MockRole::Video, MockRole::Llm, MockRole::Llm]);
            (*mock_ptr(0)).steps = 20;
            (*mock_ptr(0)).step_s = 0.100;
            (*mock_ptr(1)).steps = 70;
            (*mock_ptr(1)).step_s = 0.030;
            (*mock_ptr(2)).step_s = 0.015;

            let s0 = eremite_stream_new(mock_model_ptr(0));
            let s1 = eremite_stream_new(mock_model_ptr(1));
            let s2 = eremite_stream_new(mock_model_ptr(2));
            let streams = [s0, s1, s2];

            let vreq = EremiteVideoRequest {
                prompt: c"test".as_ptr(),
                ..EremiteVideoRequest::default()
            };
            let mut st = (&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>();
            let prompt = [1i32, 2, 3, 4];
            let tok: i32 = 1;
            let pos: i32 = 0;
            eremite_stream_generate_video(s0, &raw const vreq);
            eremite_stream_prefill(s1, st, prompt.as_ptr(), 4, 0, 0, -1, ptr::null());
            eremite_stream_decode_rows(s2, &raw mut st, &raw const tok, &raw const pos, 1);

            loop {
                let done = eremite_run_streams(streams.as_ptr(), 3);
                if done == 2 {
                    eremite_stream_decode_rows(s2, &raw mut st, &raw const tok, &raw const pos, 1);
                    continue;
                }
                break;
            }

            let t0 = (*mock_ptr(0)).total_gpu_s;
            let t1 = (*mock_ptr(1)).total_gpu_s;
            let t2 = (*mock_ptr(2)).total_gpu_s;
            let total = t0 + t1 + t2;
            let r0 = t0 / total;
            let r1 = t1 / total;
            let r2 = t2 / total;
            assert!(
                (SHARE_THREE_LOW..=SHARE_THREE_HIGH).contains(&r0)
                    && (SHARE_THREE_LOW..=SHARE_THREE_HIGH).contains(&r1)
                    && (SHARE_THREE_LOW..=SHARE_THREE_HIGH).contains(&r2),
                "three models must share GPU evenly ({r0:.3}, {r1:.3}, {r2:.3})"
            );

            while ptr::read(&raw const (*s0).call) != StreamCall::None
                || ptr::read(&raw const (*s1).call) != StreamCall::None
                || ptr::read(&raw const (*s2).call) != StreamCall::None
            {
                let _ = eremite_run_streams(streams.as_ptr(), 3);
            }
            eremite_stream_free(s0);
            eremite_stream_free(s1);
            eremite_stream_free(s2);
        }
    }

    #[test]
    fn stream_turns_decision_and_intra_model_rules() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and GPU hooks active.
        unsafe {
            let mut st = (&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>();
            let tok: i32 = 1;
            let pos: i32 = 0;
            let qend: i32 = 4;
            let rows = [3i32];
            let ids = [1i32];
            let seq = [1i32, 2, 3, 4];

            {
                let _guard = reset_world(&[MockRole::Llm, MockRole::Decide]);
                (*mock_ptr(0)).step_s = 0.040;
                (*mock_ptr(0)).with_read_wait = 1;
                (*mock_ptr(1)).steps = 4;
                (*mock_ptr(1)).step_s = 0.005;
                (*mock_ptr(1)).deferred_gpu = 1;

                let sd = eremite_stream_new(mock_model_ptr(0));
                let sc = eremite_stream_new(mock_model_ptr(1));
                let streams = [sd, sc];

                eremite_stream_decode_rows(sd, &raw mut st, &raw const tok, &raw const pos, 1);
                eremite_stream_decide(
                    sc,
                    seq.as_ptr(),
                    4,
                    2,
                    &raw const qend,
                    1,
                    rows.as_ptr(),
                    ids.as_ptr(),
                    1,
                    ptr::null(),
                );
                let mut during_short = 0;
                loop {
                    let done = eremite_run_streams(streams.as_ptr(), 2);
                    if done == 0 {
                        during_short += 1;
                        eremite_stream_decode_rows(
                            sd,
                            &raw mut st,
                            &raw const tok,
                            &raw const pos,
                            1,
                        );
                        continue;
                    }
                    break;
                }
                assert!(
                    during_short <= 2,
                    "short decision let {during_short} decodes finish"
                );

                (*mock_ptr(1)).steps = 40;
                ptr::write(&raw mut SAW_WAIT_READ_STATE, 0);
                eremite_stream_decide(
                    sc,
                    seq.as_ptr(),
                    4,
                    2,
                    &raw const qend,
                    1,
                    rows.as_ptr(),
                    ids.as_ptr(),
                    1,
                    ptr::null(),
                );
                let mut during_long = 0;
                loop {
                    let done = eremite_run_streams(streams.as_ptr(), 2);
                    if done == 0 {
                        during_long += 1;
                        eremite_stream_decode_rows(
                            sd,
                            &raw mut st,
                            &raw const tok,
                            &raw const pos,
                            1,
                        );
                        continue;
                    }
                    break;
                }
                assert!(
                    during_long >= 2 && ptr::read(&raw const SAW_WAIT_READ_STATE) != 0,
                    "long decision must interleave ({during_long}) and sleep on read waits"
                );

                let _ = eremite_run_streams(&raw const sd, 1);
                eremite_stream_free(sd);
                eremite_stream_free(sc);
            }

            {
                let _guard = reset_world(&[MockRole::Llm]);
                (*mock_ptr(0)).steps = 6;
                (*mock_ptr(0)).step_s = 0.020;

                let sdec = eremite_stream_new(mock_model_ptr(0));
                let spre = eremite_stream_new(mock_model_ptr(0));
                let same = [sdec, spre];
                eremite_stream_prefill(spre, st, seq.as_ptr(), 4, 0, 0, -1, ptr::null());
                eremite_stream_decode_rows(sdec, &raw mut st, &raw const tok, &raw const pos, 1);
                let mut same_decodes = 0;
                loop {
                    let done = eremite_run_streams(same.as_ptr(), 2);
                    if done == 0 {
                        same_decodes += 1;
                        eremite_stream_decode_rows(
                            sdec,
                            &raw mut st,
                            &raw const tok,
                            &raw const pos,
                            1,
                        );
                        continue;
                    }
                    break;
                }
                assert!(
                    same_decodes >= 5,
                    "same-model prefill must yield to own decoding calls ({same_decodes})"
                );
                let _ = eremite_run_streams(&raw const sdec, 1);
                eremite_stream_free(sdec);
                eremite_stream_free(spre);
            }
        }
    }

    #[test]
    fn stream_turns_background_wait_frees_gpu() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and GPU hooks active.
        unsafe {
            let _guard = reset_world(&[MockRole::Video, MockRole::Llm]);
            (*mock_ptr(0)).steps = 1;
            (*mock_ptr(0)).step_s = 0.010;
            (*mock_ptr(0)).with_background_wait = 1;
            (*mock_ptr(0)).background_done = 0;
            (*mock_ptr(1)).step_s = 0.020;

            let sv = eremite_stream_new(mock_model_ptr(0));
            let sl = eremite_stream_new(mock_model_ptr(1));
            let streams = [sv, sl];
            let vreq = EremiteVideoRequest {
                prompt: c"test".as_ptr(),
                ..EremiteVideoRequest::default()
            };
            let mut st = (&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>();
            let tok: i32 = 1;
            let pos: i32 = 0;

            eremite_stream_generate_video(sv, &raw const vreq);
            eremite_stream_decode_rows(sl, &raw mut st, &raw const tok, &raw const pos, 1);

            let mut decodes = 0;
            for i in 0..8 {
                let done = eremite_run_streams(streams.as_ptr(), 2);
                if done == 1 {
                    decodes += 1;
                    if i < 7 {
                        eremite_stream_decode_rows(
                            sl,
                            &raw mut st,
                            &raw const tok,
                            &raw const pos,
                            1,
                        );
                    }
                }
            }
            assert!(
                decodes == 8 && (*mock_ptr(1)).saw_solo != 0,
                "LLM must run at solo power while video waits off-GPU"
            );

            (*mock_ptr(0)).background_done = 1;
            let bg_ev = (*mock_ptr(0)).background_event;
            if !bg_ev.is_null() {
                threads_event_signal(bg_ev);
            }
            let finished = eremite_run_streams(&raw const sv, 1);
            assert_eq!(finished, 0);

            eremite_stream_free(sv);
            eremite_stream_free(sl);
        }
    }

    #[test]
    fn stream_turns_optional_history_and_replay_ops() {
        /// Mock ops table with both `set_history` and `replay_start` omitted.
        static NULL_OPTIONAL_OPS: ModelOps = empty_model_ops(c"MockNullOpt".as_ptr());

        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`.
        unsafe {
            let _guard = reset_world(&[MockRole::Llm]);
            let st = NonNull::new((&raw mut FAKE_GPU_SENTINEL).cast::<EremiteState>())
                .expect("non-null sentinel");
            let model = ModelHandle(NonNull::new(mock_model_ptr(0)).expect("mock model"));
            let tokens = [10i32, 20, 30];
            model.set_history(st, &tokens, 3);
            assert_eq!(model.replay_start(135), 135);

            (*mock_model_ptr(0)).ops = &raw const NULL_OPTIONAL_OPS;
            model.set_history(st, &tokens, 3);
            assert_eq!(model.replay_start(135), 135);
        }
    }

    // ---- per-model memory breakdown test (ported from tests/unit/model_memory_breakdown.c) ----

    /// Mock dense weight bytes reported by `read_counters` (deliberately offset from slot bytes).
    static mut MOCK_DENSE_BYTES: u64 = 0;
    /// Mock cache bytes reported by `read_counters` (deliberately offset from slot bytes).
    static mut MOCK_CACHE_BYTES: u64 = 0;

    /// Populates deliberately skewed counter byte fields to verify canonical role attribution.
    unsafe extern "C" fn breakdown_read_counters(c: *mut ModelCounters) {
        // SAFETY: Serialized by `TEST_LOCK`; `c` is writable.
        unsafe {
            *c = ModelCounters {
                dense_bytes: ptr::read(&raw const MOCK_DENSE_BYTES),
                cache_bytes: ptr::read(&raw const MOCK_CACHE_BYTES),
                ..ModelCounters::default()
            };
        }
    }

    /// Mock operations table exposing `breakdown_read_counters`.
    static BREAKDOWN_OPS: ModelOps = ModelOps {
        read_counters: Some(breakdown_read_counters),
        ..empty_model_ops(c"mock".as_ptr())
    };

    #[test]
    fn model_memory_breakdown_reports_canonical_roles() {
        const WEIGHTS_BYTES: u64 = 10 << 20;
        const EXPERTS_BYTES: u64 = 20 << 20;
        const WORKSPACE_BYTES: u64 = 3 << 20;
        const INITIAL_STATE_BYTES: u64 = 16 << 20;
        const GROWN_STATE_BYTES: u64 = 48 << 20;

        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Serialized by `TEST_LOCK`; all stack accounts and slots outlive `memory_free`.
        unsafe {
            let saved_mem = ptr::read(&raw const MEMORY);
            let saved_gpu = ptr::read(&raw const GPU);
            let saved_n = ptr::read(&raw const NMODELS);
            let saved_m0 = model_at(0);

            let mem = memory_new();
            ptr::write(&raw mut MEMORY, mem);
            ptr::write(&raw mut GPU, ptr::null_mut());

            let mut model = Model {
                ops: &raw const BREAKDOWN_OPS,
                dir: c"mock".as_ptr(),
                gpu: ptr::null_mut(),
                memory: MemoryAccount::default(),
                work: MemorySlot::default(),
            };
            memory_account_init(mem, &raw mut model.memory, c"mock".as_ptr(), 0);
            memory_slot_init(
                &raw mut model.work,
                &raw mut model.memory,
                MemoryKind::Model,
                ptr::null_mut(),
                c"model workspace".as_ptr(),
                None,
                ptr::null_mut(),
            );
            model.work.automatic = 1;

            let mut weights = MemorySlot::default();
            let mut experts = MemorySlot::default();
            let mut states = MemorySlot::default();
            memory_slot_init(
                &raw mut weights,
                &raw mut model.memory,
                MemoryKind::Model,
                ptr::null_mut(),
                c"weights".as_ptr(),
                None,
                ptr::null_mut(),
            );
            memory_slot_set_role(&raw mut weights, MemoryRole::Weights as c_int);
            memory_slot_init(
                &raw mut experts,
                &raw mut model.memory,
                MemoryKind::Model,
                &raw mut weights,
                c"routed expert".as_ptr(),
                None,
                ptr::null_mut(),
            );
            memory_slot_set_role(&raw mut experts, MemoryRole::Experts as c_int);
            memory_slot_init(
                &raw mut states,
                &raw mut model.memory,
                MemoryKind::State,
                ptr::null_mut(),
                c"states".as_ptr(),
                None,
                ptr::null_mut(),
            );
            states.automatic = 1;

            assert_ne!(
                memory_claim(&raw mut weights, WEIGHTS_BYTES, MemoryAdmission::Required),
                0
            );
            assert_ne!(
                memory_claim(&raw mut experts, EXPERTS_BYTES, MemoryAdmission::Required),
                0
            );
            assert_ne!(
                memory_claim(
                    &raw mut model.work,
                    WORKSPACE_BYTES,
                    MemoryAdmission::Required
                ),
                0
            );
            assert_ne!(
                memory_claim(
                    &raw mut states,
                    INITIAL_STATE_BYTES,
                    MemoryAdmission::Required
                ),
                0
            );

            ptr::write(&raw mut MOCK_DENSE_BYTES, WEIGHTS_BYTES - 4096);
            ptr::write(&raw mut MOCK_CACHE_BYTES, EXPERTS_BYTES - 8192);

            let mut em = EremiteModel {
                m: &raw mut model,
                ops: &raw const BREAKDOWN_OPS,
                tk: ptr::null_mut(),
                opt: core::mem::zeroed(),
                dir: c"mock".as_ptr().cast_mut(),
                state_tag: ptr::null_mut(),
                loaded: AtomicI32::new(1),
                identity: [0; STATE_IDENTITY_BYTES],
                identified: 0,
                fair_time: 0.0,
                fair_active: 0,
            };
            set_model_at(0, &raw mut em);
            ptr::write(&raw mut NMODELS, 1);

            let mut s = EremiteStats::default();
            eremite_read_stats(&raw const em, &raw mut s);
            let b = memory_account_breakdown(&raw const model.memory);
            assert_eq!(b.weights, WEIGHTS_BYTES);
            assert_eq!(b.experts, EXPERTS_BYTES);
            assert_eq!(b.workspace, WORKSPACE_BYTES);
            assert_eq!(b.states, INITIAL_STATE_BYTES);
            assert_eq!(b.total, model.memory.bytes);
            assert_eq!(s.dense_bytes, b.weights);
            assert_eq!(s.cache_bytes, b.experts);
            assert_eq!(s.own_state_bytes, b.states);
            assert_eq!(s.model_workspace, WORKSPACE_BYTES);
            assert_eq!(
                s.dense_bytes + s.cache_bytes + s.model_workspace + s.own_state_bytes,
                model.memory.bytes
            );

            assert_ne!(
                memory_claim(
                    &raw mut states,
                    GROWN_STATE_BYTES - INITIAL_STATE_BYTES,
                    MemoryAdmission::Required
                ),
                0
            );
            eremite_read_stats(&raw const em, &raw mut s);
            assert_eq!(s.own_state_bytes, GROWN_STATE_BYTES);
            assert_eq!(s.model_workspace, WORKSPACE_BYTES);
            assert_eq!(
                s.dense_bytes + s.cache_bytes + s.model_workspace + s.own_state_bytes,
                model.memory.bytes
            );

            set_model_at(0, saved_m0);
            ptr::write(&raw mut NMODELS, saved_n);
            ptr::write(&raw mut GPU, saved_gpu);
            ptr::write(&raw mut MEMORY, saved_mem);
            memory_free(mem);
        }
    }

    #[test]
    fn open_model_tokenizer_resolves_root_and_nested_tiktoken() {
        use crate::engine::tokenizer::{tokenizer_close, tokenizer_vocab_size};
        let base =
            std::env::temp_dir().join(format!("eremite-runtime-tiktoken-{}", std::process::id()));
        let root = base.join("root");
        let nested = base.join("nested").join("tokenizer");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&root).expect("create root dir");
        std::fs::create_dir_all(&nested).expect("create nested tokenizer dir");
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut model = String::new();
        for b in 0u8..=255 {
            let c0 = B64[(b >> 2) as usize] as char;
            let c1 = B64[((b & 0x03) << 4) as usize] as char;
            model.push_str(&format!("{c0}{c1}== {b}\n"));
        }
        let cfg = r#"{"pretokenize_regex": ".", "added_tokens_decoder": {}}"#;
        for dir in [&root, &nested] {
            std::fs::write(dir.join("tiktoken.model"), &model).expect("write tiktoken.model");
            std::fs::write(dir.join("tokenizer_config.json"), cfg)
                .expect("write tokenizer_config.json");
        }
        let c_root = CString::new(root.to_str().expect("utf-8 root")).expect("cstring root");
        let c_nested = CString::new(base.join("nested").to_str().expect("utf-8 nested"))
            .expect("cstring nested");
        // SAFETY: Both temp directories hold valid NUL-terminated UTF-8 paths and synthetic tiktoken files.
        unsafe {
            let t_root = open_model_tokenizer(c_root.as_ptr(), ptr::null());
            assert!(!t_root.is_null());
            assert_eq!(tokenizer_vocab_size(t_root), 256);
            tokenizer_close(t_root);

            let t_nested = open_model_tokenizer(c_nested.as_ptr(), ptr::null());
            assert!(!t_nested.is_null());
            assert_eq!(tokenizer_vocab_size(t_nested), 256);
            tokenizer_close(t_nested);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The preview shares the request's draft limit and leaves other policies intact.
    #[test]
    fn draft_preview_obeys_request_and_model_settings() {
        static OTHER: ModelOps = ModelOps {
            max_drafts: deepseek_ops.max_drafts,
            ..ModelOps::empty()
        };
        // SAFETY: These calls only inspect options and the registered operations table.
        let mut model: Box<EremiteModel> = unsafe { Box::new(core::mem::zeroed()) };
        model.ops = &raw const deepseek_ops;
        model.opt.draft = deepseek_ops.max_drafts;
        model.opt.routes_fd = -1;
        let handle = ModelHandle(NonNull::from(&mut *model));
        let plain = SamplerHandle::new(1.0, 1.0, 0, Some(42)).unwrap();
        let greedy = SamplerHandle::new(0.0, 1.0, 0, Some(42)).unwrap();
        let mut choice = DraftChoice::new();
        let width = |s: &SamplerHandle, room, mut history| {
            handle.next_draft_count_for_sampler(&mut history, room, s)
        };
        assert_eq!(width(&plain, 5, choice), 0);
        choice.record_pass(0, 0, 0.08);
        assert_eq!(width(&plain, 0, choice), 0);
        assert_eq!(width(&plain, 2, choice), 2);
        assert_eq!(width(&plain, usize::MAX, choice), 5);
        assert_eq!(width(&greedy, 5, choice), 1);
        model.opt.draft = 2;
        assert_eq!(width(&plain, 5, choice), 2);
        model.opt.draft = 0;
        assert_eq!(width(&plain, 5, choice), 0);
        model.opt.draft = deepseek_ops.max_drafts;
        model.opt.routes_fd = 1;
        assert_eq!(width(&plain, 5, choice), 1);
        model.opt.routes_fd = -1;
        model.opt.family.deepseek.substitute = 0.1;
        assert_eq!(width(&plain, 5, choice), 1);
        model.opt.family.deepseek.substitute = 0.0;
        model.opt.family.deepseek.experts = c"experts.gguf".as_ptr();
        assert_eq!(width(&plain, 5, choice), 1);
        model.opt.family.deepseek.experts = ptr::null();
        model.ops = &raw const OTHER;
        choice.record_pass(5, 5, 0.1);
        assert_eq!(width(&plain, 5, choice), 4);
    }

    /// CLI and stream callers use the same model ceiling and timing policy.
    #[test]
    fn model_handle_uses_the_registered_draft_policy() {
        // A different family with the same maximum starts at full width.
        static OTHER: ModelOps = ModelOps {
            max_drafts: deepseek_ops.max_drafts,
            ..ModelOps::empty()
        };
        // SAFETY: Only the initialized operations field is read by the handle.
        let mut raw: Box<EremiteModel> = unsafe { Box::new(core::mem::zeroed()) };
        raw.ops = &raw const OTHER;
        let handle = ModelHandle(NonNull::from(&mut *raw));
        let mut choice = DraftChoice::new();
        assert!(handle.lookup_window().is_none());
        assert_eq!(handle.next_draft_count(&mut choice, usize::MAX), 5);
        assert_eq!(handle.next_draft_count(&mut choice, 2), 2);
        raw.ops = &raw const deepseek_ops;
        let handle = ModelHandle(NonNull::from(&mut *raw));
        assert!(handle.lookup_window().is_some());
        assert_eq!(handle.next_draft_count(&mut choice, 0), 0);
        assert_eq!(handle.next_draft_count(&mut choice, 5), 0);
        choice.record_pass(0, 0, 0.08);
        assert_eq!(handle.next_draft_count(&mut choice, 5), 1);
        assert_eq!(deepseek_ops.next_draft_count(&mut choice, 5).get(), 1);
    }

    #[test]
    fn model_handle_read_routes_enforces_routed_geometry_bounds() {
        use crate::bytes::{
            ActiveExpertsPerLayer, ExpertsPerLayer, RouteRowMut, RoutedGeometry, RoutedLayers,
        };
        const GEOM: RoutedGeometry = RoutedGeometry::new(
            RoutedLayers::exact::<3>(),
            ActiveExpertsPerLayer::exact::<2>(),
            ExpertsPerLayer::exact::<16>(),
        );
        fn mock_routes(row: usize, mut out: RouteRowMut<'_>) -> bool {
            if row != 0 {
                return false;
            }
            out.copy_layers(&[[1, 2], [3, 4], [5, 6]], &[[0, 1], [2, 3], [0, 1]])
        }
        static ROUTE_OPS: ModelOps = ModelOps {
            family: c"MockRoutes".as_ptr(),
            read_routes: Some(mock_routes),
            routed_geometry: Some(GEOM),
            ..ModelOps::empty()
        };
        // SAFETY: Zeroed `EremiteModel` with populated `ops` and `loaded` is valid for `read_routes`.
        let mut raw: Box<EremiteModel> = unsafe { Box::new(core::mem::zeroed()) };
        raw.ops = &raw const ROUTE_OPS;
        raw.loaded.store(1, Ordering::Release);
        let handle = ModelHandle(NonNull::from(&mut *raw));
        // Undersized request (`topk = 2` instead of `3 * 2 = 6`) must return `None`.
        assert!(handle.read_routes(0, 2).is_none());
        // Exact slot count succeeds and returns bounded copies.
        let (experts, sources) = handle.read_routes(0, 6).expect("exact route count");
        assert_eq!(experts, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(sources, vec![0, 1, 2, 3, 0, 1]);
        // Missing row returns `None`.
        assert!(handle.read_routes(1, 6).is_none());
    }

    #[test]
    fn stream_prefill_yields_for_internal_chunk_checkpoints_in_one_call() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        static CALL_COUNT: AtomicI32 = AtomicI32::new(0);
        static LAST_LOGITS: [f32; 4] = [0.0; 4];

        /// Runs 100-token chunks inside one prefill call, reporting each chunk on completion.
        unsafe extern "C" fn chunked_prefill(
            _s: *mut ModelState,
            _tokens: *const c_int,
            n: c_int,
            from: c_int,
            _replay: c_int,
            _capture: c_int,
            _captured: *mut *mut ModelSnapshot,
            _every: *mut c_float,
            wait: *const PassWait,
        ) -> *const c_float {
            CALL_COUNT.fetch_add(1, Ordering::SeqCst);
            // SAFETY: Runs on the stream coroutine stack under `TEST_LOCK`.
            unsafe {
                let mut pos = from;
                while pos < n {
                    let step = (n - pos).min(100);
                    FAKE_CLOCK += 0.5;
                    pos += step;
                    stream_prefill_chunk_done(wait, pos);
                }
            }
            LAST_LOGITS.as_ptr()
        }

        static CHUNKED_OPS: ModelOps = ModelOps {
            family: c"ChunkedMock".as_ptr(),
            pass_new: Some(mock_pass_new),
            pass_begin: Some(mock_pass_begin),
            pass_end: Some(mock_pass_end),
            vocab_size: Some(mock_vocab_size),
            replay_start: Some(mock_replay_start),
            prefill: Some(chunked_prefill),
            ..ModelOps::empty()
        };

        CALL_COUNT.store(0, Ordering::SeqCst);
        // SAFETY: Serialized by `TEST_LOCK`; virtual clock and hooks active.
        unsafe {
            let _guard = reset_world(&[MockRole::Llm, MockRole::Llm]);
            (*mock_model_ptr(0)).ops = &raw const CHUNKED_OPS;
            (*mock_ptr(1)).step_s = 0.020;

            let sp = eremite_stream_new(mock_model_ptr(0));
            let sd = eremite_stream_new(mock_model_ptr(1));
            let mut dummy_state: c_int = 0;
            let st = (&raw mut dummy_state).cast::<EremiteState>();
            let prompt = [1i32; 400];

            // Single 400-token prefill call armed to checkpoint at 200 tokens.
            eremite_stream_prefill(sp, st, prompt.as_ptr(), 400, 0, 0, -1, ptr::null());
            eremite_stream_set_checkpoint_after(sp, 200);
            assert_eq!(eremite_stream_prefill_completed(sp), 0);
            assert_eq!(eremite_stream_checkpoint_pending(sp), 0);

            let pair = [sp, sd];
            // Run prefill alone first: yields right after chunk 2 at pos 200 (1.0 s elapsed).
            assert_eq!(eremite_run_streams(&raw const sp, 1), -1);
            assert_eq!(eremite_stream_checkpoint_pending(sp), 1);
            assert_eq!(eremite_stream_prefill_completed(sp), 200);
            assert!((eremite_stream_prefill_completed_seconds(sp) - 1.0).abs() < 1e-9);
            assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);

            // Re-entering before acknowledging returns -1 without deadlocking.
            assert_eq!(eremite_run_streams(&raw const sp, 1), -1);
            assert_eq!(eremite_stream_checkpoint_pending(sp), 1);

            // Acknowledge and set next target at 300 while a peer decode call also runs.
            eremite_stream_ack_checkpoint(sp, 300);
            assert_eq!(eremite_stream_checkpoint_pending(sp), 0);
            let mut dec_st = st;
            let tok = 1i32;
            let pos = 0i32;
            eremite_stream_decode_rows(sd, &raw mut dec_st, &raw const tok, &raw const pos, 1);

            // Advance until both decode finishes and prefill yields at pos 300.
            let mut saw_decode_finish = false;
            for _ in 0..8 {
                let done = eremite_run_streams(pair.as_ptr(), 2);
                if done == 1 {
                    saw_decode_finish = true;
                }
                if saw_decode_finish && eremite_stream_checkpoint_pending(sp) != 0 {
                    break;
                }
            }
            assert!(saw_decode_finish);
            assert_eq!(eremite_stream_checkpoint_pending(sp), 1);
            assert_eq!(eremite_stream_prefill_completed(sp), 300);
            assert!((eremite_stream_prefill_completed_seconds(sp) - 1.5).abs() < 1e-9);

            // Acknowledge with next threshold 400 (== n): chunk 4 completes the single call cleanly.
            eremite_stream_ack_checkpoint(sp, 400);
            assert_eq!(eremite_run_streams(&raw const sp, 1), 0);
            assert_eq!(eremite_stream_checkpoint_pending(sp), 0);
            assert_eq!(eremite_stream_prefill_completed(sp), 400);
            // Total wall seconds include the 0.02 s interleaved decode call on the peer stream.
            assert!((eremite_stream_prefill_completed_seconds(sp) - 2.02).abs() < 1e-9);
            assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);
            assert!(!eremite_stream_logits(sp).is_null());

            eremite_stream_free(sp);
            eremite_stream_free(sd);
        }
    }
}
