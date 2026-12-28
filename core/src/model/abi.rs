//! Canonical ABI-compatible model option, request, result, counter, and
//! operation-table definitions shared across all model families and the engine.

use core::ffi::{c_char, c_double, c_float, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::sync::atomic::AtomicI32;

use crate::bytes::{DraftCount, MaxDrafts, RouteRowMut, RoutedGeometry};
use crate::engine::draft_choice::DraftChoice;
use crate::engine::expert_store::{self, ExpertStore, ExpertStoreCounts};
use crate::engine::media::Media;
use crate::engine::pass::{Pass, PassWait};
use crate::engine::sampling::{DraftPreview, Sampler};
pub use crate::engine::state_file::{
    KeptPrefix, ModelSnapshot, ModelState, SNAPSHOT_META_MAX, SNAPSHOT_PARTS_MAX,
    STATE_REGIONS_MAX, SnapshotPart, StateRegion, TotalPositions, region_rows, region_stable,
};
use crate::gpu::Gpu;
use crate::memory::{MemoryAccount, MemorySlot};

use super::{EngineIdleEntry, EngineIsLoadedEntry, EngineLoadEntry};

/// Capacity in bytes of [`ImageResult::error`], including its NUL terminator.
pub const IMAGE_ERROR_BYTES: usize = 256;
/// Capacity in bytes of [`VideoResult::error`], including its NUL terminator.
pub const VIDEO_ERROR_BYTES: usize = 256;

/// DeepSeek family-specific runtime options.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeepSeekOptions {
    /// Max router-score gap when substituting a missing expert with a resident one (`<= 0` disables).
    pub substitute: c_float,
    /// Optional GGUF file path overriding routed checkpoint experts, or null.
    pub experts: *const c_char,
    /// Approximate decoder replay token window (`0` disables CED).
    pub ced: c_int,
    /// Non-zero skips decoder prefill batches unneeded by the last row or saved prefix.
    pub prefill_prune: c_int,
    /// Non-zero keeps compressed rows and index keys packed in state buffers.
    pub packed_state_rows: c_int,
}

/// MiniMax-H3-Image checkpoint file paths.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3ImageOptions {
    /// Safetensors file path of the Qwen3-VL text and vision encoder.
    pub text_encoder: *const c_char,
    /// Safetensors file path of the pruned INT8-ConvRot DiT.
    pub dit: *const c_char,
    /// Safetensors file path of the FP16 image VAE.
    pub vae: *const c_char,
}

/// MiniMax-H3 Video task variant selected by the DiT checkpoint.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VideoVariant {
    /// T2VA and first/last-frame-to-audio-video checkpoint (`FL2VA`).
    #[default]
    Fl2va = 0,
    /// Reference-to-audio-video checkpoint (`REF2VA`).
    Ref2va = 1,
}

/// MiniMax-H3 Video checkpoint file paths and sampling defaults.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3VideoOptions {
    /// Safetensors file path of the Qwen3-VL text and vision encoder.
    pub text_encoder: *const c_char,
    /// Safetensors file path of the pruned INT8-ConvRot DiT.
    pub dit: *const c_char,
    /// Safetensors file path of the INT8-ConvRot 3D video VAE.
    pub vae: *const c_char,
    /// Safetensors file path of the FP32 stereo audio VAE.
    pub audio_vae: *const c_char,
    /// Optional safetensors file path of a BF16 LoRA adapter, or null.
    pub lora: *const c_char,
    /// Runtime LoRA multiplier (`<= 0` uses `1.0`).
    pub lora_strength: c_float,
    /// Default denoising steps when a request omits them (`0` uses model default).
    pub default_steps: c_int,
    /// Default video flow-matching shift factor (`<= 0` uses `12.0`).
    pub shift_video: c_double,
    /// Default audio flow-matching shift factor (`<= 0` uses `3.0`).
    pub shift_audio: c_double,
    /// Active DiT task variant (`FL2VA` or `REF2VA`).
    pub variant: VideoVariant,
}

/// Union of family-specific option blocks embedded inside [`Options`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union FamilyOptions {
    /// DeepSeek options.
    pub deepseek: DeepSeekOptions,
    /// MiniMax-H3-Image options.
    pub minimax_h3_image: MinimaxH3ImageOptions,
    /// MiniMax-H3-Video options.
    pub minimax_h3_video: MinimaxH3VideoOptions,
}

/// Common execution settings plus active family-specific option union.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Options {
    /// Maximum sequence capacity in tokens.
    pub ctx: c_int,
    /// Pipe file descriptor receiving per-layer activation dumps, or `-1`.
    pub dump_fd: c_int,
    /// Pipe file descriptor receiving per-token route/router dumps, or `-1`.
    pub routes_fd: c_int,
    /// Draft proposals per pass produced by the model's draft head (`0` disables).
    pub draft: c_int,
    /// Context-copy lookup proposals per pass (`0` disables).
    pub lookup: c_int,
    /// Non-zero suppresses progress lines on `stderr`.
    pub quiet: c_int,
    /// Non-zero requests approximate FP8 key/value cache storage.
    pub fp8_kv: c_int,
    /// Family-specific options matching the loaded model family.
    pub family: FamilyOptions,
}

/// Running stage of an image generation call.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ImageStage {
    /// No image call is running.
    #[default]
    None = 0,
    /// Prompt encoder running over text and reference media tokens.
    Prefill = 1,
    /// Denoiser and image decoder generating output pixels.
    Generating = 2,
}

/// Running stage of a video generation call.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VideoStage {
    /// No video call is running.
    #[default]
    None = 0,
    /// Prompt encoder running over text and reference media tokens.
    Prefill = 1,
    /// Denoiser, video/audio VAEs, and MP4 muxer generating output.
    Generating = 2,
}

/// Per-model counters exposed to the status view and CLI report.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelCounters {
    /// Total decoded token rows since load.
    pub decode_rows: u64,
    /// Total prefilled token rows since load.
    pub prefill_rows: u64,
    /// Elapsed wall seconds spent decoding.
    pub decode_seconds: c_double,
    /// Elapsed GPU seconds spent decoding.
    pub decode_gpu_seconds: c_double,
    /// Active prompt pass layer (`0` when idle).
    pub prefill_layer: c_int,
    /// Active prompt pass row count.
    pub prefill_rows_now: c_int,
    /// Completed generated images since open.
    pub generated_images: u64,
    /// Completed image denoising steps since open.
    pub image_steps: u64,
    /// Elapsed seconds spent generating images.
    pub image_seconds: c_double,
    /// Active [`ImageStage`] discriminant.
    pub image_stage: c_int,
    /// Active 1-based image denoising step (`0` outside denoising).
    pub image_step: c_int,
    /// Total denoising steps in the active image call.
    pub image_steps_total: c_int,
    /// Completed generated videos since open.
    pub generated_videos: u64,
    /// Completed video denoising steps since open.
    pub video_steps: u64,
    /// Elapsed seconds spent generating videos.
    pub video_seconds: c_double,
    /// Active [`VideoStage`] discriminant.
    pub video_stage: c_int,
    /// Active 1-based video denoising step (`0` outside denoising).
    pub video_step: c_int,
    /// Total denoising steps in the active video call.
    pub video_steps_total: c_int,
    /// Total transformer/SSM layer count.
    pub layers: c_int,
    /// Routed experts selected per row (`0` for dense models).
    pub experts_per_row: c_int,
    /// Number of layers containing routed experts.
    pub routed_layers: c_int,
    /// Number of routed experts per routed layer.
    pub experts_per_layer: c_int,
    /// Always-resident dense weight bytes.
    pub dense_bytes: u64,
    /// Minimum bytes required to run a full prompt pass (`0` before load).
    pub required_bytes: u64,
    /// Expert cache counts attributed to decoding rows.
    pub decode: ExpertStoreCounts,
    /// Expert cache counts attributed to prompt rows.
    pub prefill: ExpertStoreCounts,
    /// Aggregate expert cache counts.
    pub cache: ExpertStoreCounts,
    /// Resident routed expert cache bytes.
    pub cache_bytes: u64,
    /// Nominal expert cache slot byte size.
    pub slot_bytes: u64,
    /// Uncached expert bytes.
    pub uncached_bytes: u64,
    /// Active allocated expert cache slots.
    pub cache_slots: c_int,
    /// Expert cache slots currently mapped for the GPU.
    pub mapped: c_int,
    /// Current dynamic slot cap.
    pub cap: c_int,
    /// Static slot ceiling.
    pub max_slots: c_int,
    /// Total routed expert tensors across all layers.
    pub experts: c_int,
    /// Count of uncached routed experts.
    pub uncached: c_int,
    /// Bytes of reusable expert buffers mapped for the GPU.
    pub mapped_bytes: u64,
}

impl ModelCounters {
    /// Reads the expert slots and all phases from the same live store.
    ///
    /// # Safety
    /// The engine thread owns the store and no operation here can suspend the pass.
    pub(crate) unsafe fn read_expert_store(&mut self, store: *mut ExpertStore) {
        // SAFETY: The caller keeps the store live and exclusively owns this output record.
        unsafe {
            (self.cache, self.prefill, self.decode) = expert_store::expert_store_breakdown(store);
            self.cache_bytes = expert_store::expert_store_bytes(store);
            self.slot_bytes = expert_store::expert_store_slot_bytes(store);
            self.cache_slots = expert_store::expert_store_slot_count(store);
            self.mapped = expert_store::expert_store_mapped_count(store);
            self.mapped_bytes = expert_store::expert_store_mapped_bytes(store);
            self.cap = expert_store::expert_store_slot_limit(store);
            self.max_slots = expert_store::expert_store_slot_maximum(store);
            self.uncached_bytes =
                expert_store::expert_store_bytes_without_slot(store, &raw mut self.uncached);
        }
    }

    /// Populates `routed_layers`, `experts_per_layer`, and `experts_per_row`
    /// from one validated [`RoutedGeometry`].
    pub fn set_routed_geometry(&mut self, geometry: RoutedGeometry) {
        self.routed_layers = geometry.routed_layers().get() as c_int;
        self.experts_per_layer = geometry.experts_per_layer().get() as c_int;
        self.experts_per_row = geometry.slots_per_row().get() as c_int;
    }
}

/// Summary of the most recent prefill chunking and pruning plan.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModelPlan {
    /// Number of prefill chunks executed.
    pub chunks: c_int,
    /// Total input rows processed from the first layer.
    pub tokens: c_int,
    /// Decoder rows executed after approximate replay or pruning.
    pub decoder_tokens: c_int,
    /// Non-zero when CED approximate replay applied.
    pub ced_applied: c_int,
    /// Non-zero when prefill dependency pruning applied.
    pub prune_applied: c_int,
    /// Prefix tokens retained.
    pub prefix_tokens: c_int,
}

/// Output image encoding format.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ImageFormat {
    /// Lossless PNG image.
    #[default]
    Png = 0,
    /// Lossy JPEG image.
    Jpeg = 1,
    /// Lossy WebP image.
    Webp = 2,
}

/// Output image background mode.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ImageBackground {
    /// Model default opaque background.
    #[default]
    Auto = 0,
    /// Explicit opaque background.
    Opaque = 1,
    /// Transparent background keyed out of PNG or WebP output.
    Transparent = 2,
}

/// One encoded input image buffer passed for image editing.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ImageInput {
    /// Pointer to encoded image bytes, or null when absent.
    pub data: *const u8,
    /// Length of `data` in bytes.
    pub len: usize,
}

/// Parameters of one image generation or editing pass.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageRequest {
    /// UTF-8 NUL-terminated prompt string.
    pub prompt: *const c_char,
    /// Requested output width in pixels.
    pub width: c_int,
    /// Requested output height in pixels.
    pub height: c_int,
    /// Minimum generation canvas area (`0` uses model default).
    pub min_generation_area: c_int,
    /// Output image format.
    pub format: ImageFormat,
    /// Lossy encoder quality (`0..=100`).
    pub quality: c_int,
    /// Requested output background mode.
    pub background: ImageBackground,
    /// Deterministic RNG seed for initial noise.
    pub seed: u64,
    /// Optional reference image array (`null` when `ref_count == 0`).
    pub refs: *const ImageInput,
    /// Number of reference images in `refs`.
    pub ref_count: c_int,
    /// Optional edit mask matching the first reference image size.
    pub mask: ImageInput,
    /// Number of intermediate partial images to emit (`0` disables).
    pub partial_images: c_int,
    /// Optional callback invoked for each encoded partial image.
    pub on_partial_image: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, c_int)>,
    /// Opaque context pointer passed to `on_partial_image`.
    pub partial_image_context: *mut c_void,
}

/// Output of one image generation or editing pass.
#[repr(C)]
pub struct ImageResult {
    /// Heap-allocated encoded image bytes (`free`-able), or null on failure.
    pub data: *mut u8,
    /// Byte length of `data`.
    pub len: usize,
    /// NUL-terminated error text when `data` is null.
    pub error: [c_char; IMAGE_ERROR_BYTES],
    /// Non-zero when the failure stems from invalid client input.
    pub invalid_input: c_int,
    /// Prompt tokens encoded, including reference image tokens.
    pub prompt_tokens: c_int,
    /// Wall seconds spent in prompt encoding.
    pub prefill_seconds: c_double,
    /// Wall seconds spent denoising, decoding, and encoding the image.
    pub image_seconds: c_double,
}

/// One transcript word aligned to audio timestamps by a CTC head.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioWord {
    /// Inclusive UTF-8 byte start offset in the transcript.
    pub byte_start: c_int,
    /// Exclusive UTF-8 byte end offset in the transcript.
    pub byte_end: c_int,
    /// Start timestamp in seconds.
    pub start: c_double,
    /// End timestamp in seconds.
    pub end: c_double,
}

/// Input and output limits reported by an image generation model.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImageLimits {
    /// Maximum retained prompt tokens.
    pub max_prompt_tokens: c_int,
    /// Maximum single-axis output or canvas dimension in pixels.
    pub max_dim: c_int,
    /// Default output width when size is automatic.
    pub default_width: c_int,
    /// Default output height when size is automatic.
    pub default_height: c_int,
    /// Minimum accepted `min_generation_area`.
    pub min_generation_area: c_int,
    /// Maximum accepted `min_generation_area`.
    pub max_generation_area: c_int,
    /// Default `min_generation_area`.
    pub default_generation_area: c_int,
    /// Maximum generation canvas pixel area.
    pub max_canvas_area: i64,
    /// Maximum total output pixels per request.
    pub max_request_pixels: i64,
    /// Maximum images returned per request.
    pub max_images_per_request: c_int,
    /// Maximum reference images per edit request.
    pub max_references: c_int,
    /// Minimum JPEG/WebP quality.
    pub min_quality: c_int,
    /// Maximum JPEG/WebP quality.
    pub max_quality: c_int,
    /// Default JPEG/WebP quality.
    pub default_quality: c_int,
    /// Fixed inference denoising step count.
    pub inference_steps: c_int,
    /// Fixed guidance scale for distilled checkpoints.
    pub guidance_scale: c_double,
}

/// One encoded image, video, or audio reference passed to video generation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VideoMediaInput {
    /// Pointer to encoded file bytes, or null when omitted.
    pub data: *const u8,
    /// Byte length of `data`.
    pub len: usize,
}

/// Parameters of one video generation pass (`T2VA`, `FL2VA`, or `REF2VA`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VideoRequest {
    /// UTF-8 NUL-terminated prompt string.
    pub prompt: *const c_char,
    /// Requested output width (`0` uses default or first reference).
    pub width: c_int,
    /// Requested output height (`0` uses default or first reference).
    pub height: c_int,
    /// Requested duration in whole seconds (`0` uses `frames` or default).
    pub seconds: c_int,
    /// Explicit frame count at 24 fps (`0` uses `seconds` or default).
    pub frames: c_int,
    /// Requested denoising steps (`0` uses default).
    pub steps: c_int,
    /// Optional video flow-matching shift override (`<= 0` uses default).
    pub shift_video: c_double,
    /// Optional audio flow-matching shift override (`<= 0` uses default).
    pub shift_audio: c_double,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Optional FL2VA opening keyframe image.
    pub first_frame: VideoMediaInput,
    /// Optional FL2VA closing keyframe image.
    pub last_frame: VideoMediaInput,
    /// Optional REF2VA reference image array.
    pub ref_images: *const VideoMediaInput,
    /// Number of entries in `ref_images`.
    pub ref_image_count: c_int,
    /// Optional REF2VA reference video array.
    pub ref_videos: *const VideoMediaInput,
    /// Optional explicit audio tracks index-paired with `ref_videos`.
    pub ref_video_audios: *const VideoMediaInput,
    /// Number of entries in `ref_videos`.
    pub ref_video_count: c_int,
    /// Optional REF2VA standalone reference audio array.
    pub ref_audios: *const VideoMediaInput,
    /// Number of entries in `ref_audios`.
    pub ref_audio_count: c_int,
    /// Non-zero scales REF2VA reference images to 2048 short edge.
    pub ref_image_max: c_int,
    /// MP4 encode wait timeout in seconds (`<= 0` uses default).
    pub encode_timeout_s: c_double,
}

/// Output of one video generation pass.
#[repr(C)]
pub struct VideoResult {
    /// Heap-allocated MP4 file bytes (`free`-able), or null on failure.
    pub data: *mut u8,
    /// Byte length of `data`.
    pub len: usize,
    /// Actual output frame width in pixels.
    pub width: c_int,
    /// Actual output frame height in pixels.
    pub height: c_int,
    /// Actual output frame count.
    pub frames: c_int,
    /// Actual output frame rate in frames per second.
    pub fps: c_int,
    /// NUL-terminated error message when `data` is null.
    pub error: [c_char; VIDEO_ERROR_BYTES],
    /// Non-zero when failure stems from invalid client input.
    pub invalid_input: c_int,
    /// Prompt tokens encoded, including reference media tokens.
    pub prompt_tokens: c_int,
    /// Wall seconds spent in prompt encoding.
    pub prefill_seconds: c_double,
    /// Wall seconds spent denoising, VAE decoding, and MP4 muxing.
    pub video_seconds: c_double,
}

/// Input and output limits reported by a video generation model.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VideoLimits {
    /// Maximum retained prompt tokens.
    pub max_prompt_tokens: c_int,
    /// Required spatial multiple in pixels for width and height.
    pub patch_px: c_int,
    /// Maximum single-axis output dimension in pixels.
    pub max_dim: c_int,
    /// Default output width in pixels.
    pub default_width: c_int,
    /// Default output height in pixels.
    pub default_height: c_int,
    /// Maximum generation canvas pixel area.
    pub max_canvas_area: i64,
    /// Output frame rate in frames per second.
    pub fps: c_int,
    /// Minimum output frame count.
    pub min_frames: c_int,
    /// Maximum output frame count.
    pub max_frames: c_int,
    /// Default output frame count.
    pub default_frames: c_int,
    /// Minimum output duration in whole seconds.
    pub min_seconds: c_int,
    /// Maximum output duration in whole seconds.
    pub max_seconds: c_int,
    /// Default output duration in whole seconds.
    pub default_seconds: c_int,
    /// Minimum denoising step count.
    pub min_steps: c_int,
    /// Maximum denoising step count.
    pub max_steps: c_int,
    /// Default denoising step count.
    pub default_steps: c_int,
    /// Maximum reference images per request.
    pub max_ref_images: c_int,
    /// Maximum reference videos per request.
    pub max_ref_videos: c_int,
    /// Maximum standalone reference audios per request.
    pub max_ref_audios: c_int,
    /// Maximum total reference inputs per request.
    pub max_total_refs: c_int,
    /// Active checkpoint task variant (`FL2VA` or `REF2VA`).
    pub variant: VideoVariant,
    /// Fixed guidance scale for CFG-free checkpoints.
    pub guidance_scale: c_double,
    /// Default video flow-matching shift factor.
    pub default_shift_video: c_double,
    /// Default audio flow-matching shift factor.
    pub default_shift_audio: c_double,
}

/// Callback signature for prompt prefill over `tokens[from..n]`.
pub type PrefillFn = unsafe extern "C" fn(
    *mut ModelState,
    *const c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut *mut ModelSnapshot,
    *mut c_float,
    *const PassWait,
) -> *const c_float;

/// Callback signature for decision scoring over candidate questions.
pub type DecideFn = unsafe extern "C" fn(
    *const c_int,
    c_int,
    c_int,
    *const c_int,
    c_int,
    *const c_int,
    *const c_int,
    c_int,
    *const Media,
    c_int,
    *const PassWait,
) -> *const c_float;

/// Callback signature for aligning transcript text to audio bytes.
pub type AlignAudioFn = unsafe extern "C" fn(
    *const c_void,
    usize,
    *const c_char,
    usize,
    *const PassWait,
    *mut *mut AudioWord,
    *mut c_int,
    *mut c_double,
    *mut c_char,
    usize,
) -> c_int;

/// Writes a requested draft block and returns its optional proposal probabilities.
pub type ProposeDrafts = unsafe extern "C" fn(
    *mut ModelState,
    c_int,
    c_int,
    *mut c_int,
    c_int,
    *mut Sampler,
) -> *const c_double;

/// How a registered draft head chooses the work worth verifying.
#[derive(Clone, Copy)]
pub(crate) enum DraftSchedule {
    /// Select the requested width from previous pass timings.
    Timed,
    /// Score a parallel block before spending additional expert reads.
    Streamed {
        /// Checks the family's active options before previewing unfiltered draws.
        allows_preview: unsafe fn(&Options) -> bool,
        /// Chooses a prefix of the completed block using this pass's synchronized data.
        select: unsafe fn(c_int, &DraftChoice, Option<DraftPreview>) -> c_int,
    },
}

/// The proposal entry and the verification policy that can interpret its output.
#[derive(Clone, Copy)]
pub struct DraftHead {
    /// Produces all requested tokens for callers that need the full block.
    pub propose: ProposeDrafts,
    /// Selects work for a normal generation pass.
    pub(crate) schedule: DraftSchedule,
}

impl DraftHead {
    /// Registers a head whose measured throughput determines the proposal width.
    pub(crate) const fn timed(propose: ProposeDrafts) -> Self {
        Self {
            propose,
            schedule: DraftSchedule::Timed,
        }
    }
}

/// Full strongly typed model family operations table.
pub struct ModelOps {
    /// Human-readable family name for logs.
    pub family: *const c_char,
    /// Null-terminated array of supported `config.json` `model_type` strings.
    pub model_types: *const *const c_char,
    /// Encoded-media placeholder token text, or null.
    pub media_token: *const c_char,
    /// Maximum draft proposals per pass (`0` without a draft head).
    pub max_drafts: c_int,
    /// Whether the family implements the optional FP8 key/value cache.
    pub supports_fp8_kv: bool,
    /// Loads the model from `dir` onto `gpu` using workspace slot `work` via [`EngineModel`].
    pub load: Option<EngineLoadEntry>,
    /// Returns the dense weights slot.
    pub dense_weight_slot: Option<unsafe extern "C" fn() -> *mut MemorySlot>,
    /// Returns non-zero when every required weight group and pinned stage slot is resident.
    pub is_loaded: Option<EngineIsLoadedEntry>,
    /// Marks whether a request is currently running.
    pub set_request_running: Option<unsafe extern "C" fn(c_int)>,
    /// Populates model runtime counters.
    pub read_counters: Option<unsafe extern "C" fn(*mut ModelCounters)>,
    /// Returns bytes currently held inside the model's expert store.
    pub expert_store_bytes: Option<unsafe extern "C" fn() -> u64>,
    /// Writes the most recent prefill chunking/pruning plan.
    pub read_last_plan: Option<unsafe extern "C" fn(*mut ModelPlan)>,
    /// Returns the loaded vocabulary size.
    pub vocab_size: Option<unsafe extern "C" fn() -> c_int>,
    /// Returns maximum states decoded together in one pass.
    pub max_rows: Option<unsafe extern "C" fn() -> c_int>,
    /// Returns maximum rows evaluated in one speculative verify pass.
    pub max_verify: Option<unsafe extern "C" fn() -> c_int>,
    /// Returns active draft proposals per pass produced by the draft head.
    pub drafts_per_pass: Option<unsafe extern "C" fn() -> c_int>,
    /// Returns how many positions a state can rewind before its end.
    pub rewind_margin: Option<unsafe extern "C" fn() -> c_int>,
    /// Returns non-zero if `token` ends a reply.
    pub is_stop_token: Option<unsafe extern "C" fn(c_int) -> c_int>,
    /// Allocates a new empty sequence state, or null on refusal.
    pub state_new: Option<unsafe extern "C" fn() -> *mut ModelState>,
    /// Frees a sequence state.
    pub state_free: Option<unsafe extern "C" fn(*mut ModelState)>,
    /// Returns byte cost of `s` (or a new state if null) at `positions`.
    pub state_bytes: Option<unsafe extern "C" fn(*const ModelState, c_int) -> usize>,
    /// Returns incremental bytes required to fork `positions` up to `target_positions`.
    pub state_copy_bytes: Option<unsafe extern "C" fn(*const ModelState, c_int, c_int) -> usize>,
    /// Copies immutable rows before `positions` from `src` into `dst`.
    pub state_copy: Option<unsafe extern "C" fn(*mut ModelState, *const ModelState, c_int)>,
    /// Captures rolling snapshot state at `pos` with optional logits.
    pub snapshot_take:
        Option<unsafe extern "C" fn(*mut ModelState, c_int, *const c_float) -> *mut ModelSnapshot>,
    /// Restores rolling snapshot state into `s`.
    pub snapshot_restore: Option<unsafe extern "C" fn(*mut ModelState, *const ModelSnapshot)>,
    /// Frees a snapshot.
    pub snapshot_free: Option<unsafe extern "C" fn(*mut ModelSnapshot)>,
    /// Returns byte size of a snapshot with or without logits.
    pub snapshot_bytes: Option<unsafe extern "C" fn(c_int) -> usize>,
    /// Returns a snapshot's stored logits pointer, or null.
    pub snapshot_logits: Option<unsafe extern "C" fn(*const ModelSnapshot) -> *const c_float>,
    /// Serialized state region / snapshot layout version number.
    pub state_version: c_int,
    /// Describes every row through the exclusive end. On restore, prepare writable
    /// pages for the suffix without replacing stable rows in the retained prefix.
    pub write_state_regions: Option<
        unsafe extern "C" fn(
            *mut ModelState,
            KeptPrefix,
            TotalPositions,
            c_int,
            *mut StateRegion,
        ) -> c_int,
    >,
    /// Describes rolling snapshot parts and integer metadata.
    pub write_snapshot_parts: Option<
        unsafe extern "C" fn(
            *mut ModelSnapshot,
            *mut ModelState,
            c_int,
            *mut SnapshotPart,
            *mut i32,
            *mut c_int,
        ) -> c_int,
    >,
    /// Allocates an empty snapshot matching `meta[..nmeta]`.
    pub snapshot_new_empty:
        Option<unsafe extern "C" fn(*const i32, c_int, c_int) -> *mut ModelSnapshot>,
    /// Runs prompt prefill over `tokens[from..n]`.
    pub prefill: Option<PrefillFn>,
    /// Returns replay row count needed to rebuild rolling rows at `k`, or `-1`.
    pub replay_rows: Option<unsafe extern "C" fn(c_int) -> c_int>,
    /// Returns replay starting position for position `k`.
    pub replay_start: Option<unsafe extern "C" fn(c_int) -> c_int>,
    /// Runs one decoding token across `m` states and returns logits.
    pub decode_rows: Option<
        unsafe extern "C" fn(
            *const *mut ModelState,
            *const c_int,
            *const c_int,
            c_int,
        ) -> *const c_float,
    >,
    /// Runs a decision-scoring pass over a state and candidate questions.
    pub decide: Option<DecideFn>,
    /// Generates or edits one image.
    pub generate_image: Option<
        unsafe extern "C" fn(
            *const ImageRequest,
            *const PassWait,
            *const AtomicI32,
            *mut ImageResult,
        ) -> c_int,
    >,
    /// Populates image model input/output limits.
    pub read_image_limits: Option<unsafe extern "C" fn(*mut ImageLimits)>,
    /// Scales `(width, height)` to the largest supported image canvas size.
    pub fit_image_size: Option<
        unsafe extern "C" fn(c_int, c_int, *mut c_int, *mut c_int, *mut c_char, usize) -> c_int,
    >,
    /// Generates one audio-video MP4 clip.
    pub generate_video: Option<
        unsafe extern "C" fn(
            *const VideoRequest,
            *const PassWait,
            *const AtomicI32,
            *mut VideoResult,
        ) -> c_int,
    >,
    /// Populates video model input/output limits.
    pub read_video_limits: Option<unsafe extern "C" fn(*mut VideoLimits)>,
    /// Draft head and its scheduling capabilities, if the model has one.
    pub propose_drafts: Option<DraftHead>,
    /// Evaluates `m` verification rows starting at `pos`.
    pub verify:
        Option<unsafe extern "C" fn(*mut ModelState, *const c_int, c_int, c_int) -> *const c_float>,
    /// Commits the first `n` verified tokens into `s` starting at `pos`.
    pub accept: Option<unsafe extern "C" fn(*mut ModelState, *const c_int, c_int, c_int)>,
    /// Updates token history at `pos` for models that track it.
    pub set_history: Option<unsafe extern "C" fn(*mut ModelState, *const c_int, c_int)>,
    /// Runs periodic idle maintenance via [`EngineModel`] and returns active expert slots (`0` if dense).
    pub run_idle_work: Option<EngineIdleEntry>,
    /// Prints family-specific CLI benchmark/report lines.
    pub print_report: Option<unsafe extern "C" fn(*mut libc::FILE, c_int, c_int)>,
    /// Decodes and preprocesses raw uploaded media into `im`.
    pub prepare_media: Option<
        unsafe extern "C" fn(
            *const c_char,
            *mut Media,
            *const c_void,
            usize,
            *mut *const c_char,
        ) -> c_int,
    >,
    /// Encodes preprocessed media features onto the GPU (`0` on memory refusal).
    pub encode_media: Option<unsafe extern "C" fn(*mut Media) -> c_int>,
    /// Binds encoded media spans for the next prefill call.
    pub set_prefill_media: Option<unsafe extern "C" fn(*const Media, c_int)>,
    /// Returns non-zero if `dir` includes an audio CTC alignment head.
    pub can_align_audio: Option<unsafe extern "C" fn(*const c_char) -> c_int>,
    /// Aligns transcript text to audio clip bytes with word-level timestamps.
    pub align_audio: Option<AlignAudioFn>,
    /// Reads routed expert IDs and locations for decode `row` into bounded slices.
    pub read_routes: Option<fn(usize, RouteRowMut<'_>) -> bool>,
    /// Static MoE routing geometry (`Some` for MoE families, `None` for dense models).
    pub routed_geometry: Option<RoutedGeometry>,
    /// Renders one CLI chat user turn with placeholders and thinking option.
    pub render_chat_turn:
        Option<unsafe extern "C" fn(*mut c_char, usize, *const c_char, c_int, c_int)>,
    /// Runs CLI `--bench` microbenchmarks for this model.
    pub run_bench: Option<unsafe extern "C" fn()>,
    /// Creates a cooperative pass bound to this model's swapped variables.
    pub pass_new:
        Option<unsafe extern "C" fn(unsafe extern "C" fn(*mut c_void), *mut c_void) -> *mut Pass>,
    /// Initializes per-pass state inside a newly started pass.
    pub pass_begin: Option<unsafe extern "C" fn()>,
    /// Releases per-pass state before a pass exits.
    pub pass_end: Option<unsafe extern "C" fn()>,
    /// Sets count of peer passes sharing the GPU.
    pub set_other_passes: Option<unsafe extern "C" fn(c_int)>,
    /// Sets remaining measured GPU turn budget in seconds (`0` when solo).
    pub set_turn_budget: Option<unsafe extern "C" fn(c_double)>,
    /// Unbinds states tied to the current pass between scheduler steps.
    pub pass_release: Option<unsafe extern "C" fn()>,
}

/// One pass's proposal policy and optional private draw sequence.
pub struct DraftPolicy<'a> {
    /// Operations for this model family.
    ops: &'a ModelOps,
    /// Maximum proposals allowed by the settings and the model.
    limit: MaxDrafts,
    /// Optional draw sequence copied before proposal.
    preview: Option<DraftPreview>,
}

impl DraftPolicy<'_> {
    /// After timing one plain pass, inspect the available block before choosing a prefix.
    pub fn next_draft_count(&self, choice: &mut DraftChoice, room: c_int) -> DraftCount {
        let count = room.clamp(0, c_int::from(self.limit.get()));
        if self.preview.is_some() && choice.seconds_n[0] > 0 {
            return self.limit.clamp_count(count as u8);
        }
        self.ops.next_draft_count(choice, count)
    }

    /// Selects the prefix while this pass still owns its proposal logits.
    ///
    /// # Safety
    /// The active pass just proposed `count` drafts for this family and sampler.
    pub unsafe fn verification_prefix(self, count: c_int, choice: &DraftChoice) -> c_int {
        match self.ops.draft_schedule() {
            DraftSchedule::Timed => count,
            DraftSchedule::Streamed { select, .. } => {
                // SAFETY: The active proposal and selector belong to the same registration.
                unsafe { select(count, choice, self.preview) }
            }
        }
    }
}

impl ModelOps {
    /// Returns this head's policy, including the plain path when no head is active.
    fn draft_schedule(&self) -> DraftSchedule {
        self.propose_drafts
            .map_or(DraftSchedule::Timed, |head| head.schedule)
    }

    /// Returns the full-width entry for a model with an active draft head.
    pub fn draft_proposer(&self) -> ProposeDrafts {
        self.propose_drafts
            .expect("model family missing draft head")
            .propose
    }

    /// Previews only unfiltered draws on a head that supports the active settings.
    ///
    /// # Safety
    /// The active member of `options.family` must match this registration.
    pub unsafe fn draft_policy(&self, options: &Options, sampler: &Sampler) -> DraftPolicy<'_> {
        let count = options.draft.clamp(0, self.max_drafts);
        let mut policy = DraftPolicy {
            ops: self,
            limit: MaxDrafts::new(count as u8).expect("registered family draft limit"),
            preview: None,
        };
        if options.draft > 0 && options.routes_fd < 0
            && let DraftSchedule::Streamed { allows_preview, .. } = self.draft_schedule()
            // SAFETY: The options belong to the model that registered this callback.
            && unsafe { allows_preview(options) }
        {
            policy.preview = DraftPreview::new(sampler);
        }
        policy
    }

    /// Starts separate lookup evidence for a request on a streamed family.
    pub fn lookup_window(&self) -> Option<crate::engine::draft_choice::LookupWindow> {
        matches!(self.draft_schedule(), DraftSchedule::Streamed { .. }).then(Default::default)
    }

    /// Selects a proposal width bounded by the request and the model's draft head.
    pub fn next_draft_count(&self, choice: &mut DraftChoice, room: c_int) -> DraftCount {
        let count = room.clamp(0, self.max_drafts);
        let limit = MaxDrafts::new(count as u8).expect("registered family draft limit");
        if matches!(self.draft_schedule(), DraftSchedule::Streamed { .. }) {
            limit.clamp_count(choice.next_streamed_count(count) as u8)
        } else {
            choice.next_draft_count(limit)
        }
    }

    /// Returns a zero-initialized [`ModelOps`] table with all callbacks unset.
    pub const fn empty() -> Self {
        Self {
            family: core::ptr::null(),
            model_types: core::ptr::null(),
            media_token: core::ptr::null(),
            max_drafts: 0,
            supports_fp8_kv: false,
            load: None,
            dense_weight_slot: None,
            is_loaded: None,
            set_request_running: None,
            read_counters: None,
            expert_store_bytes: None,
            read_last_plan: None,
            vocab_size: None,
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
            generate_video: None,
            read_video_limits: None,
            propose_drafts: None,
            verify: None,
            accept: None,
            set_history: None,
            run_idle_work: None,
            print_report: None,
            prepare_media: None,
            encode_media: None,
            set_prefill_media: None,
            can_align_audio: None,
            align_audio: None,
            read_routes: None,
            routed_geometry: None,
            render_chat_turn: None,
            run_bench: None,
            pass_new: None,
            pass_begin: None,
            pass_end: None,
            set_other_passes: None,
            set_turn_budget: None,
            pass_release: None,
        }
    }
}

impl Default for ModelOps {
    fn default() -> Self {
        Self::empty()
    }
}

// SAFETY: `ModelOps` holds only immutable static C strings and function pointers.
unsafe impl Sync for ModelOps {}

/// Opened model instance binding one [`ModelOps`] table to its memory account and GPU.
#[repr(C)]
pub struct Model {
    /// Operations table for this model's family.
    pub ops: *const ModelOps,
    /// Borrowed checkpoint directory string.
    pub dir: *const c_char,
    /// GPU handle executing this model.
    pub gpu: *mut Gpu,
    /// Memory account tracking weights, experts, workspace, and states.
    pub memory: MemoryAccount,
    /// Automatic workspace memory slot belonging to `memory`.
    pub work: MemorySlot,
}

/// Returns the byte pointer to `row` inside `region` and optionally writes the
/// maximum contiguous bytes readable from that row into `contig`.
///
/// # Safety
/// `region.data` must point to valid flat storage or a valid page pointer array
/// containing `row`.
pub unsafe fn region_row_ptr(
    region: &StateRegion,
    row: i64,
    contig: Option<&mut usize>,
) -> *mut u8 {
    // SAFETY: Caller ensures `row` lies within `region`.
    unsafe {
        if region.page_rows == 0 {
            if let Some(c) = contig {
                *c = usize::MAX;
            }
            return region
                .data
                .cast::<u8>()
                .add((row as usize) * (region.unit as usize));
        }
        let pages = region.data.cast::<*const c_void>();
        let page_rows = i64::from(region.page_rows);
        let p = (row / page_rows) as usize;
        let in_page = (row % page_rows) as usize;
        if let Some(c) = contig {
            *c = ((region.page_rows as usize) - in_page) * (region.unit as usize);
        }
        (*pages.add(p))
            .cast::<u8>()
            .cast_mut()
            .add(region.page_offset + in_page * (region.unit as usize))
    }
}

/// Copies immutable rows before `positions` across paired `dst` and `src` region slices.
///
/// # Safety
/// Every region in `dst` and `src` must hold at least `region_rows(_, positions)` rows
/// and must not overlap.
pub unsafe fn regions_copy(dst: &[StateRegion], src: &[StateRegion], positions: c_int) {
    // SAFETY: Caller guarantees both slices are sized for `positions` and non-overlapping.
    unsafe {
        for (d, s) in dst.iter().zip(src.iter()) {
            let rows = region_rows(s, positions);
            let unit = s.unit as usize;
            if d.page_rows == 0 && s.page_rows == 0 {
                let bytes = (rows as usize) * unit;
                if bytes > 0 {
                    core::ptr::copy_nonoverlapping(s.data.cast::<u8>(), d.data.cast::<u8>(), bytes);
                }
                continue;
            }
            let mut row = 0i64;
            while row < rows {
                let mut dc = 0usize;
                let mut sc = 0usize;
                let dp = region_row_ptr(d, row, Some(&mut dc));
                let sp = region_row_ptr(s, row, Some(&mut sc));
                let rem = ((rows - row) as usize) * unit;
                let take = dc.min(sc).min(rem);
                core::ptr::copy_nonoverlapping(sp, dp, take);
                row += (take / unit) as i64;
            }
        }
    }
}

const _: () = {
    assert!(size_of::<DeepSeekOptions>() == 32);
    assert!(size_of::<MinimaxH3ImageOptions>() == 24);
    assert!(size_of::<MinimaxH3VideoOptions>() == 72);
    assert!(size_of::<Options>() == 104);
    assert!(offset_of!(Options, fp8_kv) == 24);
    assert!(offset_of!(Options, family) == 32);
    assert!(size_of::<ModelCounters>() == 664);
    assert!(offset_of!(ModelCounters, decode) == 152);
    assert!(offset_of!(ModelCounters, cache_bytes) == 608);
    assert!(offset_of!(ModelCounters, mapped_bytes) == 656);
    assert!(size_of::<ModelPlan>() == 24);
    assert!(size_of::<ImageRequest>() == 96);
    assert!(size_of::<ImageResult>() == 296);
    assert!(size_of::<ImageLimits>() == 80);
    assert!(size_of::<AudioWord>() == 24);
    assert!(size_of::<VideoRequest>() == 152);
    assert!(size_of::<VideoResult>() == 312);
    assert!(size_of::<VideoLimits>() == 120);
    assert!(size_of::<Model>() == 240);
    assert!(offset_of!(Model, memory) == 24);
    assert!(offset_of!(Model, work) == 120);
};
