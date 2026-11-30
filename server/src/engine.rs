//! The engine's C interface (src/eremite.h) and thin safe wrappers over it:
//! the process's settings, its log and its stop; a model's settings; a model
//! with its tokenizer; the model's states, snapshots, saved states, calls,
//! drafts, media and sampling; and the statistics and memory. A
//! [`Model`] is one registered checkpoint, whose weights load on demand. Its
//! functions and its streams run on the engine's thread only; the tokenizer's
//! run on any thread.

use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr::{self, NonNull};

use deepseek_recipe::stream::StreamTokenizer;

/// The version of src/eremite.h's interface that these declarations follow
/// (EREMITE_ABI).
const ABI: c_int = 19;

/// The process's settings and hooks (eremite_process).
#[repr(C)]
struct RawProcess {
    abi: c_int,
    memory_gb: f64,
    reserve_gb: f64,
    gpu_timeout_seconds: f64,
    video_encode_timeout_seconds: f64,
    media_track_timeout_seconds: f64,
    freed_memory_delay_seconds: f64,
    available_memory_reading_interval_seconds: f64,
    available_memory_reading_max_age_seconds: f64,
    keep_recently_used_weights_seconds: f64,
    free_pages_only_after_swapout_seconds: f64,
    expert_cache_growth_margin_gb: f64,
    gpu_memory_limit_margin_gb: f64,
    occupy_free_memory: c_int,
    on_log: Option<extern "C" fn(*const c_char)>,
    on_die: Option<extern "C" fn()>,
    on_stop: Option<extern "C" fn()>,
}

/// DeepSeek's settings (eremite_deepseek_config).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawDeepSeekConfig {
    experts: *const c_char,
    substitute: f32,
    draft: c_int,
    ced: c_int,
    no_prefill_prune: c_int,
    unpacked_state_rows: c_int,
}

/// Inkling-2-Mini's settings (eremite_inkling2_config).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawInkling2Config {
    /// Nonzero stores global, sliding-window and draft-head KV caches as
    /// approximate FP8 E4M3 with per-head scales instead of BF16.
    fp8_kv: c_int,
}

/// MiniMax-H3-Image's checkpoint paths (eremite_minimax_h3_config).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawMinimaxH3Config {
    text_encoder: *const c_char,
    dit: *const c_char,
    vae: *const c_char,
}

/// MiniMax-H3 Video's checkpoint paths and sampling defaults
/// (eremite_minimax_h3_video_config).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawMinimaxH3VideoConfig {
    text_encoder: *const c_char,
    dit: *const c_char,
    vae: *const c_char,
    audio_vae: *const c_char,
    lora: *const c_char,
    lora_strength: f32,
    default_steps: c_int,
    shift_video: f64,
    shift_audio: f64,
    variant: c_int,
}

/// A model's settings (eremite_config).
#[repr(C)]
struct RawConfig {
    abi: c_int,
    model: *const c_char,
    ctx: c_int,
    lookup: c_int,
    memory_gb: f64,
    state_tag: *const c_char,
    deepseek: RawDeepSeekConfig,
    inkling2: RawInkling2Config,
    minimax_h3: RawMinimaxH3Config,
    minimax_h3_video: RawMinimaxH3VideoConfig,
}

/// A registered model (eremite_model).
#[repr(C)]
struct RawModel {
    _opaque: [u8; 0],
}

/// A checkpoint's tokenizer (eremite_tokenizer).
#[repr(C)]
struct RawTokenizer {
    _opaque: [u8; 0],
}

/// A state of one model (eremite_state).
#[repr(C)]
struct RawState {
    _opaque: [u8; 0],
}

/// A snapshot of a state's rolling rows (eremite_snapshot).
#[repr(C)]
struct RawSnapshot {
    _opaque: [u8; 0],
}

/// A stream of one model's calls (eremite_stream).
#[repr(C)]
struct RawStream {
    _opaque: [u8; 0],
}

/// A sampler (eremite_sampler).
#[repr(C)]
struct RawSampler {
    _opaque: [u8; 0],
}

/// Context-copy proposals (eremite_lookup).
#[repr(C)]
struct RawLookup {
    _opaque: [u8; 0],
}

/// The choice of how many drafts a pass runs (eremite_draft_choice).
#[repr(C)]
struct RawDraftChoice {
    _opaque: [u8; 0],
}

/// A prompt's decoded media (eremite_media).
#[repr(C)]
struct RawMedia {
    _opaque: [u8; 0],
}

/// Size of the fixed error message buffer in eremite_image_result.
const IMAGE_ERROR_BYTES: usize = 256;

/// One encoded input image passed to an image model (eremite_image_input).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawImageInput {
    /// Pointer to the encoded image bytes.
    data: *const u8,
    /// Byte length of the encoded image.
    len: usize,
}

/// Parameters of one image generation or editing call (eremite_image_request).
#[repr(C)]
struct RawImageRequest {
    /// NUL-terminated UTF-8 prompt string.
    prompt: *const c_char,
    /// Requested output width in pixels.
    width: c_int,
    /// Requested output height in pixels.
    height: c_int,
    /// Minimum generation canvas area in pixels.
    min_generation_area: c_int,
    /// Encoded output format code.
    format: c_int,
    /// JPEG or WebP quality in 0..=100.
    quality: c_int,
    /// Output background code (EREMITE_IMAGE_BACKGROUND_*).
    background: c_int,
    /// Deterministic RNG seed.
    seed: u64,
    /// Array of encoded reference image descriptors, or null for text-to-image.
    refs: *const RawImageInput,
    /// Number of entries in `refs`.
    ref_count: c_int,
    /// An edit's optional mask, whose alpha marks what changes; null data
    /// for none.
    mask: RawImageInput,
    /// Partial images to send while the image generates; 0 sends none.
    partial_images: c_int,
    /// Receives each partial image; None for none.
    on_partial_image: Option<PartialImageFn>,
    /// The context passed to `on_partial_image`.
    partial_image_context: *mut c_void,
}

/// Receives one partial image from C: the context, the encoded bytes and
/// their length, and the 0-based index (eremite_partial_image_fn).
type PartialImageFn = unsafe extern "C" fn(*mut c_void, *const u8, usize, c_int);

/// Receives each partial image of an image call: its encoded bytes and its
/// 0-based index. It runs inside the call, on the thread that runs the
/// streams.
pub type PartialImageReceiver = Box<dyn Fn(&[u8], usize) + Send>;

/// Passes one partial image from the engine to the call's receiver, which
/// `context` points to.
unsafe extern "C" fn receive_partial_image(
    context: *mut c_void,
    data: *const u8,
    len: usize,
    index: c_int,
) {
    let receiver = unsafe { &*(context as *const PartialImageReceiver) };
    let image = unsafe { std::slice::from_raw_parts(data, len) };
    receiver(image, index as usize);
}

/// Output of one image generation or editing call (eremite_image_result).
#[repr(C)]
struct RawImageResult {
    /// Heap-allocated encoded output image bytes, or null on failure.
    data: *mut u8,
    /// Byte length of `data`.
    len: usize,
    /// NUL-terminated error message on failure.
    error: [c_char; IMAGE_ERROR_BYTES],
    /// Nonzero when the failure came from invalid caller input.
    invalid_input: c_int,
    /// Encoded prompt tokens processed by the text encoder, including
    /// reference image tokens.
    prompt_tokens: c_int,
    /// Seconds spent in the prompt encoder stage.
    prefill_seconds: f64,
    /// Seconds spent denoising, decoding and encoding the output image.
    image_seconds: f64,
}

/// Size of the fixed error message buffer in eremite_video_result.
const VIDEO_ERROR_BYTES: usize = 256;

/// One encoded conditioning media buffer passed to a video model
/// (eremite_video_media_input).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawVideoMediaInput {
    /// Pointer to the encoded media bytes.
    data: *const u8,
    /// Byte length of the encoded media.
    len: usize,
}

/// Parameters of one audio-video generation call (eremite_video_request).
#[repr(C)]
struct RawVideoRequest {
    /// NUL-terminated UTF-8 prompt string.
    prompt: *const c_char,
    /// Requested output width in pixels; 0 adapts or uses the default.
    width: c_int,
    /// Requested output height in pixels; 0 adapts or uses the default.
    height: c_int,
    /// Requested duration in whole seconds; 0 uses frames or the default.
    seconds: c_int,
    /// Requested frame count; 0 uses seconds or the default.
    frames: c_int,
    /// Requested denoising step count; 0 uses the model's default.
    steps: c_int,
    /// Video flow-matching shift override; <= 0 uses the model's default.
    shift_video: f64,
    /// Audio flow-matching shift override; <= 0 uses the model's default.
    shift_audio: f64,
    /// Deterministic RNG seed.
    seed: u64,
    /// Optional FL2VA first keyframe image; null data when omitted.
    first_frame: RawVideoMediaInput,
    /// Optional FL2VA last keyframe image; null data when omitted.
    last_frame: RawVideoMediaInput,
    /// Array of REF2VA reference image descriptors, or null when empty.
    ref_images: *const RawVideoMediaInput,
    /// Number of entries in `ref_images`.
    ref_image_count: c_int,
    /// Array of REF2VA reference video descriptors, or null when empty.
    ref_videos: *const RawVideoMediaInput,
    /// Optional soundtracks index-paired with `ref_videos`, or null.
    ref_video_audios: *const RawVideoMediaInput,
    /// Number of entries in `ref_videos`.
    ref_video_count: c_int,
    /// Array of REF2VA standalone reference audio descriptors, or null.
    ref_audios: *const RawVideoMediaInput,
    /// Number of entries in `ref_audios`.
    ref_audio_count: c_int,
    /// Nonzero in REF2VA to size reference images to a 2048 short edge.
    ref_image_max: c_int,
}

/// Output of one audio-video generation call (eremite_video_result).
#[repr(C)]
struct RawVideoResult {
    /// Heap-allocated MP4 bytes, or null on failure.
    data: *mut u8,
    /// Byte length of `data`.
    len: usize,
    /// Actual generated video width in pixels.
    width: c_int,
    /// Actual generated video height in pixels.
    height: c_int,
    /// Actual generated video frame count.
    frames: c_int,
    /// Actual generated video frame rate in frames per second.
    fps: c_int,
    /// NUL-terminated error message on failure.
    error: [c_char; VIDEO_ERROR_BYTES],
    /// Nonzero when the failure came from invalid caller input.
    invalid_input: c_int,
    /// Encoded prompt tokens processed by the text encoder, including
    /// reference media tokens.
    prompt_tokens: c_int,
    /// Seconds spent in the prompt encoder stage.
    prefill_seconds: f64,
    /// Seconds spent denoising, VAE decoding and MP4 muxing.
    video_seconds: f64,
}

/// What a prefill ran (eremite_prefill_info).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillInfo {
    /// The chunks that the prefill ran its rows in.
    pub chunks: c_int,
    /// The rows that the prefill ran from its first row, the replayed ones
    /// included.
    pub tokens: c_int,
    /// The rows that the later layers ran: fewer than tokens when the
    /// approximate prefill or the pruning skipped some.
    pub decoder_tokens: c_int,
    /// Whether the approximate prefill applied.
    pub ced_applied: c_int,
    /// Whether the pruning applied.
    pub prune_applied: c_int,
    /// The position at which the prefill captured a snapshot; 0 when it
    /// captured none.
    pub prefix_tokens: c_int,
}

/// An expert cache's counts (eremite_cache_counts).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheCounts {
    /// Experts that a row found in memory.
    pub hits: u64,
    /// Experts that a row had to read.
    pub misses: u64,
    /// Experts that a read ahead brought in time.
    pub prefetch_hits: u64,
    /// Experts read ahead.
    pub prefetches: u64,
    /// Bytes read.
    pub bytes: u64,
    /// Experts evicted from the cache.
    pub evictions: u64,
    /// Reads ahead that came too late.
    pub late: u64,
    /// Reads ahead that were cancelled.
    pub cancelled: u64,
    /// Experts replaced by a substitute.
    pub substituted: u64,
    /// Slots mapped to another expert.
    pub remaps: u64,
    /// Slots given back to the system.
    pub given_back: u64,
    /// Decoded rows' experts that were in memory.
    pub row_own: u64,
    /// Decoded rows' experts that a read ahead brought.
    pub row_ahead: u64,
    /// Decoded rows' experts that came late.
    pub row_late: u64,
    /// Decoded rows' experts that were substituted.
    pub row_sub: u64,
    /// Decoded rows' experts read from the SSD.
    pub row_ssd: u64,
    /// Seconds spent waiting for reads.
    pub read_s: f64,
}

/// A model's counters and the process's memory (eremite_stats).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// All of the expert cache's counts.
    pub cache: CacheCounts,
    /// The counts of decoded rows.
    pub decode: CacheCounts,
    /// The counts of prompt rows.
    pub prefill: CacheCounts,
    /// Rows decoded.
    pub decode_rows: u64,
    /// Prompt rows computed.
    pub prefill_rows: u64,
    /// Seconds of decoding calls.
    pub decode_seconds: f64,
    /// GPU seconds of decoding calls.
    pub decode_gpu_seconds: f64,
    /// The running prefill's layer; 0: none.
    pub prefill_layer: c_int,
    /// The running prefill's rows.
    pub prefill_rows_now: c_int,
    /// Images generated since the model opened.
    pub generated_images: u64,
    /// Denoising steps finished since the model opened.
    pub image_steps: u64,
    /// Seconds spent denoising, decoding and encoding images.
    pub image_seconds: f64,
    /// Active image generation stage (EREMITE_IMAGE_STAGE_*).
    pub image_stage: c_int,
    /// Active 1-based denoising step, or 0 outside denoising.
    pub image_step: c_int,
    /// Total denoising steps in the active image call, or 0 outside denoising.
    pub image_steps_total: c_int,
    /// Videos generated since the model opened.
    pub generated_videos: u64,
    /// Video denoising steps finished since the model opened.
    pub video_steps: u64,
    /// Seconds spent denoising, VAE decoding and muxing videos.
    pub video_seconds: f64,
    /// Active video generation stage (EREMITE_VIDEO_STAGE_*).
    pub video_stage: c_int,
    /// Active 1-based video denoising step, or 0 outside denoising.
    pub video_step: c_int,
    /// Total denoising steps in the active video call, or 0 outside denoising.
    pub video_steps_total: c_int,
    /// The expert cache's slots.
    pub slots: c_int,
    /// The slots that hold an expert.
    pub mapped: c_int,
    /// The slots that the cache may have now.
    pub cap: c_int,
    /// The slots that the cache may have at most.
    pub max_slots: c_int,
    /// The experts in all.
    pub experts: c_int,
    /// The experts on the SSD only.
    pub uncached: c_int,
    /// Bytes of one slot.
    pub slot_bytes: u64,
    /// Bytes of the experts on the SSD only.
    pub uncached_bytes: u64,
    /// Bytes of the expert cache.
    pub cache_bytes: u64,
    /// Bytes of the dense weights.
    pub dense_bytes: u64,
    /// The process's memory footprint.
    pub footprint: u64,
    /// Bytes that the GPU has in use.
    pub gpu_in_use: u64,
    /// Bytes available to the process: the free memory, and the file cache
    /// above the part that the system keeps.
    pub available: u64,
    /// Metal's working-set recommendation; i64::MAX before the GPU starts.
    pub gpu_limit: i64,
    /// The system's memory in all.
    pub total: u64,
    /// Free memory.
    pub free: u64,
    /// File-backed memory.
    pub file: u64,
    /// The part of the file cache that the system keeps rather than give up
    /// for other memory: the smallest file cache read.
    pub file_kept: u64,
    /// Bytes currently held in the platform policy's releasable guard pool.
    pub memory_occupied: u64,
    /// Wired memory.
    pub wired: u64,
    /// The compressor's memory.
    pub compressor: u64,
    /// The memory that the compressor holds compressed.
    pub compressed: u64,
    /// Swap in use.
    pub swap_used: u64,
    /// Pages swapped out since the system started.
    pub swapouts: u64,
    /// The system's memory pressure: 1 normal, 2 warn, 4 critical.
    pub pressure: c_int,
    /// The model's layers.
    pub layers: c_int,
    /// The experts that a row chooses; 0 without routed experts.
    pub experts_per_row: c_int,
    /// The layers with routed experts.
    pub routed_layers: c_int,
    /// Each such layer's experts.
    pub experts_per_layer: c_int,
    /// The most model memory now.
    pub model_memory_limit: u64,
    /// What the models hold, state memory included.
    pub model_memory_used: u64,
    /// What is counted for the models.
    pub model_memory_committed: u64,
    /// The most ever counted.
    pub model_memory_peak: u64,
    /// Bytes allocated for states.
    pub state_allocated: u64,
    /// Bytes of the model's working buffers.
    pub model_workspace: u64,
    /// The model's own memory limit; 0: none.
    pub own_memory_limit: u64,
    /// What is counted for the model, its states included.
    pub own_memory_counted: u64,
    /// Bytes of the model's states.
    pub own_state_bytes: u64,
    /// The least memory that the model needs to run a full prompt pass: its
    /// weights, the pass's workspace and its smallest expert cache; 0 before
    /// it loads.
    pub required_bytes: u64,
    /// Seconds since the start: the engine thread outside run_streams,
    /// running a pass, and with no pass ready while one waits for the GPU,
    /// for reads, or for something else.
    pub thread_s: [f64; 5],
    /// Seconds that the GPU's main queue was busy.
    pub gpu_busy_s: f64,
    /// Seconds that the GPU's main queue was idle between command buffers, in
    /// each of thread_s's five states of the engine thread.
    pub gpu_idle_s: [f64; 5],
    /// Seconds with an expert read in flight.
    pub ssd_busy_s: f64,
    /// The summed seconds of demand reads.
    pub demand_read_s: f64,
    /// The summed seconds of background reads.
    pub background_read_s: f64,
}

/// The process's memory (eremite_memory_info).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryInfo {
    /// The memory limit in bytes.
    pub limit: u64,
    /// The bytes counted for the models, their state memory included.
    pub model_bytes: u64,
    /// The bytes of the models' state memory.
    pub state_bytes: u64,
}

/// eremite_tokenize's mode for ordinary text without added-token recognition.
const TOKENIZE_TEXT: c_int = 0;
/// eremite_tokenize's mode that also takes the added tokens' spellings as
/// those tokens.
const TOKENIZE_ADDED_TOKENS: c_int = 1;
/// eremite_tokenize's mode for a rendered prompt: as TOKENIZE_ADDED_TOKENS,
/// with the byte 0xFF for an image's place.
const TOKENIZE_PROMPT: c_int = 2;
/// eremite_token_kind's answer for an added token that tokenizer.json marks
/// special.
const TOKEN_SPECIAL: c_int = 2;

unsafe extern "C" {
    fn eremite_init(p: *const RawProcess) -> c_int;
    fn eremite_idle_work_interval_seconds() -> f64;
    fn eremite_is_stopping() -> c_int;
    fn eremite_request_stop();
    fn eremite_count_stop_requests() -> c_int;
    fn eremite_log(line: *const c_char);
    fn eremite_open(c: *const RawConfig) -> *mut RawModel;
    fn eremite_load(m: *mut RawModel) -> c_int;
    fn eremite_is_loaded(m: *const RawModel) -> c_int;
    fn eremite_unload(m: *mut RawModel) -> u64;
    fn eremite_drain();
    fn eremite_set_request_running(m: *mut RawModel, active: c_int);
    fn eremite_run_idle_work(m: *mut RawModel) -> c_int;
    fn eremite_reclaim(bytes: u64) -> u64;
    fn eremite_maintain_memory(max_grow_bytes: u64) -> u64;
    fn eremite_read_memory() -> MemoryInfo;
    fn eremite_set_memory_limit(bytes: u64);
    fn eremite_refresh_stats();
    fn eremite_read_stats(m: *const RawModel, s: *mut Stats);
    fn eremite_read_routes(
        m: *const RawModel,
        row: c_int,
        experts: *mut u16,
        sources: *mut u8,
    ) -> c_int;
    fn eremite_wake();
    fn eremite_max_rows(m: *const RawModel) -> c_int;
    fn eremite_drafts_per_pass(m: *const RawModel) -> c_int;
    fn eremite_max_verify(m: *const RawModel) -> c_int;
    fn eremite_vocab_size(m: *const RawModel) -> c_int;
    fn eremite_is_stop_token(m: *const RawModel, token: i32) -> c_int;
    fn eremite_is_decision_model(m: *const RawModel) -> c_int;
    fn eremite_is_image_model(m: *const RawModel) -> c_int;
    fn eremite_image_model_limits(m: *const RawModel, out: *mut ImageLimits) -> c_int;
    fn eremite_image_read_size(
        data: *const u8,
        len: usize,
        width: *mut c_int,
        height: *mut c_int,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
    fn eremite_image_fit_size(
        m: *const RawModel,
        width: c_int,
        height: c_int,
        out_width: *mut c_int,
        out_height: *mut c_int,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
    fn eremite_image_result_free(result: *mut RawImageResult);
    fn eremite_is_video_model(m: *const RawModel) -> c_int;
    fn eremite_video_model_limits(m: *const RawModel, out: *mut VideoLimits) -> c_int;
    fn eremite_video_result_free(result: *mut RawVideoResult);
    fn eremite_state_new(m: *mut RawModel) -> *mut RawState;
    fn eremite_state_free(m: *mut RawModel, s: *mut RawState);
    fn eremite_state_bytes(m: *const RawModel, s: *const RawState, positions: c_int) -> usize;
    fn eremite_state_copy_bytes(
        m: *const RawModel,
        src: *const RawState,
        positions: c_int,
        target_positions: c_int,
    ) -> usize;
    fn eremite_state_copy(
        m: *mut RawModel,
        dst: *mut RawState,
        src: *const RawState,
        positions: c_int,
    );
    fn eremite_rewind_margin(m: *const RawModel) -> c_int;
    fn eremite_snapshot_take(
        m: *mut RawModel,
        s: *mut RawState,
        pos: c_int,
        logits: *const f32,
    ) -> *mut RawSnapshot;
    fn eremite_snapshot_restore(m: *mut RawModel, s: *mut RawState, x: *const RawSnapshot);
    fn eremite_snapshot_free(m: *mut RawModel, x: *mut RawSnapshot);
    fn eremite_snapshot_bytes(m: *const RawModel, with_logits: c_int) -> usize;
    fn eremite_snapshot_logits(m: *const RawModel, x: *const RawSnapshot) -> *const f32;
    fn eremite_replay_rows(m: *const RawModel, k: c_int) -> c_int;
    fn eremite_replay_start(m: *const RawModel, k: c_int) -> c_int;
    fn eremite_set_history(m: *mut RawModel, s: *mut RawState, tokens: *const i32, pos: c_int);
    fn eremite_state_write(
        m: *mut RawModel,
        s: *mut RawState,
        from: c_int,
        to: c_int,
        fd: c_int,
    ) -> i64;
    fn eremite_state_read(
        m: *mut RawModel,
        s: *mut RawState,
        positions: c_int,
        fds: *const c_int,
        count: c_int,
    ) -> c_int;
    fn eremite_state_read_from(
        m: *mut RawModel,
        s: *mut RawState,
        keep: c_int,
        positions: c_int,
        fds: *const c_int,
        count: c_int,
    ) -> c_int;
    fn eremite_snapshot_write(
        m: *mut RawModel,
        x: *const RawSnapshot,
        s: *mut RawState,
        pos: c_int,
        fd: c_int,
    ) -> i64;
    fn eremite_snapshot_read(m: *mut RawModel, fd: c_int) -> *mut RawSnapshot;
    fn eremite_state_identity(m: *mut RawModel, out: *mut u8);
    fn eremite_stream_new(m: *mut RawModel) -> *mut RawStream;
    fn eremite_stream_free(x: *mut RawStream);
    fn eremite_stream_prefill(
        x: *mut RawStream,
        s: *mut RawState,
        tokens: *const i32,
        n: c_int,
        from: c_int,
        replay: c_int,
        capture: c_int,
        images: *const RawMedia,
    );
    fn eremite_stream_decode_rows(
        x: *mut RawStream,
        states: *mut *mut RawState,
        tokens: *const i32,
        pos: *const i32,
        count: c_int,
    );
    fn eremite_stream_verify(
        x: *mut RawStream,
        s: *mut RawState,
        rows: *mut i32,
        drafts: c_int,
        proposed: c_int,
        pos: c_int,
        sampler: *mut RawSampler,
    );
    fn eremite_stream_decide(
        x: *mut RawStream,
        tokens: *const i32,
        n: c_int,
        state_tokens: c_int,
        question_ends: *const i32,
        questions: c_int,
        rows: *const i32,
        ids: *const i32,
        count: c_int,
        images: *const RawMedia,
    );
    fn eremite_stream_generate_image(x: *mut RawStream, request: *const RawImageRequest);
    fn eremite_stream_generate_video(x: *mut RawStream, request: *const RawVideoRequest);
    fn eremite_stream_cancel(x: *mut RawStream);
    fn eremite_stream_image_result(x: *mut RawStream, out: *mut RawImageResult) -> c_int;
    fn eremite_stream_video_result(x: *mut RawStream, out: *mut RawVideoResult) -> c_int;
    fn eremite_stream_next_token(x: *const RawStream, accepted: *mut c_int) -> i32;
    fn eremite_run_streams(streams: *const *mut RawStream, n: c_int) -> c_int;
    fn eremite_stream_logits(x: *const RawStream) -> *const f32;
    fn eremite_stream_captured_snapshot(x: *const RawStream) -> *mut RawSnapshot;
    fn eremite_stream_prefill_info(x: *const RawStream, info: *mut PrefillInfo);
    fn eremite_sampler_new(
        temperature: f64,
        top_p: f64,
        top_k: c_int,
        seed: u64,
        seed_set: c_int,
    ) -> *mut RawSampler;
    fn eremite_sampler_free(s: *mut RawSampler);
    fn eremite_sample(m: *const RawModel, logits: *const f32, s: *mut RawSampler) -> i32;
    fn eremite_lookup_new(capacity: c_int) -> *mut RawLookup;
    fn eremite_lookup_free(x: *mut RawLookup);
    fn eremite_lookup_append(x: *mut RawLookup, tokens: *const i32, n: c_int) -> c_int;
    fn eremite_lookup_propose(x: *const RawLookup, max: c_int, drafts: *mut i32) -> c_int;
    fn eremite_lookup_record_verification(x: *mut RawLookup, offered: c_int, accepted: c_int);
    fn eremite_draft_choice_new() -> *mut RawDraftChoice;
    fn eremite_draft_choice_free(x: *mut RawDraftChoice);
    fn eremite_draft_choice_next_count(x: *mut RawDraftChoice, most: c_int) -> c_int;
    fn eremite_draft_choice_record_pass(
        x: *mut RawDraftChoice,
        count: c_int,
        kept: c_int,
        seconds: f64,
    );
    fn eremite_media_open(
        m: *mut RawModel,
        data: *const *const u8,
        len: *const usize,
        n: c_int,
        message: *mut c_char,
        cap: usize,
    ) -> *mut RawMedia;
    fn eremite_media_expand(
        x: *mut RawMedia,
        input: *const i32,
        n: c_int,
        out: *mut i32,
        max: c_int,
    ) -> c_int;
    fn eremite_media_encode(x: *mut RawMedia, from: c_int) -> c_int;
    fn eremite_media_close(x: *mut RawMedia);
    fn eremite_can_align_audio(m: *const RawModel) -> c_int;
    fn eremite_align_audio(
        m: *mut RawModel,
        audio_data: *const u8,
        audio_len: usize,
        transcript: *const c_char,
        transcript_len: usize,
        out_words: *mut *mut RawAudioWord,
        out_count: *mut c_int,
        out_duration: *mut f64,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
    fn eremite_audio_words_free(words: *mut RawAudioWord);
    fn eremite_model_tokenizer(m: *const RawModel) -> *mut RawTokenizer;
    #[cfg(test)]
    fn eremite_tokenizer_open(dir: *const c_char, image: *const c_char) -> *mut RawTokenizer;
    fn eremite_tokenize(
        t: *mut RawTokenizer,
        text: *const c_char,
        len: usize,
        mode: c_int,
        out: *mut i32,
        max: c_int,
    ) -> c_int;
    fn eremite_token_bytes(t: *const RawTokenizer, id: i32, len: *mut usize) -> *const c_char;
    fn eremite_token_kind(t: *const RawTokenizer, id: i32) -> c_int;
    fn eremite_find_added_token(t: *const RawTokenizer, text: *const c_char, len: usize) -> i32;
}

/// Returns the text of the NUL-terminated message in `error`.
fn error_text(error: &[c_char]) -> String {
    unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Returns the width and height of the first image of the encoded `image`,
/// read without decoding its pixels. Err holds why it cannot be read.
pub fn read_image_size(image: &[u8]) -> Result<(i32, i32), String> {
    let (mut width, mut height) = (0, 0);
    let mut error = [0 as c_char; IMAGE_ERROR_BYTES];
    let ok = unsafe {
        eremite_image_read_size(
            image.as_ptr(),
            image.len(),
            &mut width,
            &mut height,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if ok != 0 {
        return Ok((width, height));
    }
    Err(error_text(&error))
}

/// Returns `s` as a C string. A NUL byte would end the string early, so the
/// NUL bytes are left out.
fn c_string(s: &str) -> CString {
    CString::new(s.replace('\0', "")).expect("no NUL bytes left")
}

/// The process's settings for the engine (eremite_process). A setting of 0
/// takes the engine's default. The engine's memory policy always keeps its
/// defaults here.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessSettings {
    /// GiB of model memory at most, state memory included; 0: no limit.
    pub memory_gb: f64,
    /// GiB kept available to other programs.
    pub reserve_gb: f64,
    /// Seconds that a wait for the GPU may last before the process ends.
    pub gpu_timeout_seconds: f64,
    /// Seconds that MP4 video encoding may wait before timing out; 0 uses the
    /// engine default (120 s).
    pub video_encode_timeout_seconds: f64,
    /// Seconds that audio or video track discovery may wait before timing out;
    /// 0 uses the engine default (30 s).
    pub media_track_timeout_seconds: f64,
}

/// Installs the log (on_log receives its lines, with their time, under the
/// log's lock, and must not call [`log`]), the stop's signal handlers and the
/// failure hook, on this thread, which from then on is the engine's (it
/// needs a 16 MiB stack), with `settings`. on_stop runs after each stop
/// request, on a thread of its own. False when called twice, and for settings
/// the engine refuses.
pub fn init(
    settings: &ProcessSettings,
    on_log: Option<extern "C" fn(*const c_char)>,
    on_die: Option<extern "C" fn()>,
    on_stop: Option<extern "C" fn()>,
) -> bool {
    let p = RawProcess {
        abi: ABI,
        memory_gb: settings.memory_gb,
        reserve_gb: settings.reserve_gb,
        gpu_timeout_seconds: settings.gpu_timeout_seconds,
        video_encode_timeout_seconds: settings.video_encode_timeout_seconds,
        media_track_timeout_seconds: settings.media_track_timeout_seconds,
        freed_memory_delay_seconds: 0.0,
        available_memory_reading_interval_seconds: 0.0,
        available_memory_reading_max_age_seconds: 0.0,
        keep_recently_used_weights_seconds: 0.0,
        free_pages_only_after_swapout_seconds: 0.0,
        expert_cache_growth_margin_gb: 0.0,
        gpu_memory_limit_margin_gb: 0.0,
        occupy_free_memory: 1,
        on_log,
        on_die,
        on_stop,
    };
    unsafe { eremite_init(&p) == 0 }
}

/// Returns the seconds between two runs of a model's idle work: the engine's
/// available-memory reading interval after [`init`], or 0 before it.
pub fn idle_work_interval_seconds() -> f64 {
    unsafe { eremite_idle_work_interval_seconds() }
}

/// Whether a stop was requested: SIGINT, SIGTERM or [`request_stop`].
pub fn is_stopping() -> bool {
    unsafe { eremite_is_stopping() != 0 }
}

/// Requests the stop as SIGINT does: init's on_stop runs after it.
pub fn request_stop() {
    unsafe { eremite_request_stop() }
}

/// Returns how many stops were requested.
pub fn count_stop_requests() -> u32 {
    unsafe { eremite_count_stop_requests().max(0) as u32 }
}

/// Waits for the GPU's work and the expert reads to finish.
pub fn drain() {
    unsafe { eremite_drain() };
}

/// Reads the process's memory once, for every model's statistics.
pub fn refresh_stats() {
    unsafe { eremite_refresh_stats() };
}

/// Maintains the platform policy's releasable guard pool: yields under
/// pressure or below reserve, or occupies idle headroom above reserve +
/// hysteresis within the limit, growing by at most `max_grow_bytes` (0:
/// unbounded). Returns occupied bytes afterward.
pub fn maintain_memory(max_grow_bytes: u64) -> u64 {
    unsafe { eremite_maintain_memory(max_grow_bytes) }
}

/// Evicts idle memory until `bytes` are freed or none is left. Returns the
/// bytes freed.
pub fn reclaim(bytes: u64) -> u64 {
    unsafe { eremite_reclaim(bytes) }
}

/// Returns the memory limit, the bytes counted for the models and their state
/// memory's bytes.
pub fn read_memory() -> MemoryInfo {
    unsafe { eremite_read_memory() }
}

/// Sets the memory limit in bytes.
pub fn set_memory_limit(bytes: u64) {
    unsafe { eremite_set_memory_limit(bytes) };
}

/// Makes run_streams return None soon. Any thread may call it.
pub fn wake() {
    unsafe { eremite_wake() }
}

/// Writes a line to the log, with the time: on stderr, or to init's on_log.
pub fn log(line: &str) {
    let line = c_string(line);
    unsafe { eremite_log(line.as_ptr()) }
}

/// Which format a checkpoint's requests take: its family, from config.json's
/// model_type or model_index.json's _class_name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    /// DeepSeek V4.1, model_type deepseek_v41.
    DeepSeek,
    /// Thinking Machines Inkling-2-Mini, model_type inkling2_loop or
    /// inkling2_loop_text.
    Inkling2,
    /// LiquidAI's d1 decision models: model_type lfm3_vl, with d1's question
    /// layout (d1_attention "set").
    D1,
    /// MiniMax-H3-Image text-to-image and image editing model
    /// (_class_name MiniMaxH3ImagePipeline or model_type minimax_h3_image).
    MinimaxH3Image,
    /// MiniMax-H3 Video audio-video generation model
    /// (_class_name MiniMaxH3ModularPipeline, MiniMaxH3Pipeline or model_type
    /// minimax_h3_video).
    MinimaxH3Video,
    /// NVIDIA Nemotron-3.5-Transcribe audio transcription and translation model
    /// (model_type nemo_speechlm).
    NemotronTranscribe,
}

impl Architecture {
    /// Returns the family of the checkpoint in `dir`, or why there is none.
    pub fn of(dir: &str) -> Result<Architecture, String> {
        let root = std::path::Path::new(dir);
        let config_path = root.join("config.json");
        let (path, key) = match std::fs::read(&config_path) {
            Ok(text) => (config_path, Some((text, "model_type"))),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let index_path = root.join("model_index.json");
                match std::fs::read(&index_path) {
                    Ok(text) => (index_path, Some((text, "_class_name"))),
                    Err(_) => {
                        return Err(format!("cannot read {}: {err}", config_path.display()));
                    }
                }
            }
            Err(err) => return Err(format!("cannot read {}: {err}", config_path.display())),
        };
        let (text, key) = key.expect("read succeeded");
        let config: serde_json::Value =
            serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        match config.get(key).and_then(serde_json::Value::as_str) {
            Some("deepseek_v41") => Ok(Architecture::DeepSeek),
            Some("inkling2_loop" | "inkling2_loop_text") => Ok(Architecture::Inkling2),
            Some("lfm3_vl") if config["d1_attention"] == "set" => Ok(Architecture::D1),
            Some("MiniMaxH3ImagePipeline" | "minimax_h3_image") => Ok(Architecture::MinimaxH3Image),
            Some("MiniMaxH3ModularPipeline" | "MiniMaxH3Pipeline" | "minimax_h3_video") => {
                Ok(Architecture::MinimaxH3Video)
            }
            Some("nemo_speechlm") => Ok(Architecture::NemotronTranscribe),
            Some(t) => Err(format!(
                "{}: {key} {t} is not one this server runs",
                path.display()
            )),
            None => Err(format!("{}: no {key}", path.display())),
        }
    }
}

/// The settings of a model: the ones every family shares, and its family's
/// own.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Options {
    /// The checkpoint's directory.
    pub model: String,
    /// The context's capacity in tokens.
    pub ctx: i32,
    /// The model's own memory limit in GiB, its states included; 0: none.
    pub memory_gb: f64,
    /// The name that the model's saved states carry in place of its weights:
    /// models of one family that name the same tag read each other's saved
    /// states, which are then approximate. None: the weights name them.
    pub state_tag: Option<String>,
    /// The most proposals of the model's draft head that a pass verifies; 0:
    /// none.
    pub draft: i32,
    /// The most context-copy proposals that a pass verifies; 0: none.
    pub lookup: i32,
    /// The family's own settings.
    pub backend: BackendOptions,
}

/// A family's own settings.
#[derive(Default, Clone, Debug, PartialEq)]
pub enum BackendOptions {
    /// None set yet: the checkpoint's family decides which settings apply.
    #[default]
    Unspecified,
    /// DeepSeek's settings.
    DeepSeek(DeepSeekOptions),
    /// Inkling-2-Mini's settings.
    Inkling2(Inkling2Options),
    /// MiniMax-H3 image or video checkpoint paths and sampling defaults.
    MinimaxH3(MinimaxH3Options),
}

/// Task variant of a MiniMax-H3 Video checkpoint (EREMITE_VIDEO_VARIANT_*).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoVariant {
    /// First/last keyframe-to-video-and-audio (and text-to-video-and-audio).
    #[default]
    Fl2va = 0,
    /// Reference image, video and audio conditioning (and
    /// text-to-video-and-audio).
    Ref2va = 1,
}

impl VideoVariant {
    /// Converts a raw C variant code from `VideoLimits::variant`.
    pub fn from_raw(raw: c_int) -> VideoVariant {
        match raw {
            1 => VideoVariant::Ref2va,
            _ => VideoVariant::Fl2va,
        }
    }

    /// Returns the configuration and API name of this variant.
    pub fn name(self) -> &'static str {
        match self {
            VideoVariant::Fl2va => "fl2va",
            VideoVariant::Ref2va => "ref2va",
        }
    }
}

/// MiniMax-H3 image and video settings.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct MinimaxH3Options {
    /// Safetensors file of the Qwen3-VL text and vision encoder.
    pub text_encoder: Option<String>,
    /// Safetensors file of the pruned INT8-ConvRot DiT.
    pub dit: Option<String>,
    /// Safetensors file of the image or video VAE.
    pub vae: Option<String>,
    /// Safetensors file of the FP32 stereo Audio VAE (video models only).
    pub audio_vae: Option<String>,
    /// Optional safetensors file of a BF16 LoRA adapter (video models only).
    pub lora: Option<String>,
    /// Optional LoRA scaling multiplier (video models only).
    pub lora_strength: Option<f32>,
    /// Optional default Euler denoising steps (video models only).
    pub steps: Option<i32>,
    /// Optional default video flow-matching shift factor (video models only).
    pub shift_video: Option<f64>,
    /// Optional default audio flow-matching shift factor (video models only).
    pub shift_audio: Option<f64>,
    /// Optional checkpoint task variant (video models only).
    pub variant: Option<VideoVariant>,
}

impl MinimaxH3Options {
    /// Returns whether any video-only setting is populated.
    pub fn has_video_settings(&self) -> bool {
        self.audio_vae.is_some()
            || self.lora.is_some()
            || self.lora_strength.is_some()
            || self.steps.is_some()
            || self.shift_video.is_some()
            || self.shift_audio.is_some()
            || self.variant.is_some()
    }
}

/// DeepSeek's own settings.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct DeepSeekOptions {
    /// A GGUF file or shard whose routed experts replace the checkpoint's.
    pub experts: Option<String>,
    /// The decoder replay tokens of an approximate prefill, or 0 for none.
    pub ced: i32,
}

impl DeepSeekOptions {
    /// Returns whether a prefill skips the decoder batches that no later row
    /// needs: always enabled when ced is 0.
    pub fn prunes_prefill(&self) -> bool {
        self.ced == 0
    }
}

/// Inkling-2-Mini's own settings.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Inkling2Options {
    /// Whether a state stores global, sliding-window and draft-head KV caches
    /// as approximate FP8 E4M3 with per-head scales instead of BF16.
    pub fp8_kv: bool,
}

impl Options {
    /// Sets the family's own settings to the checkpoint's family. Returns an
    /// error if they were set for another family, or if required media paths
    /// are missing, or for a decision/image/video model with drafts or lookup.
    pub fn configure(&mut self, architecture: Architecture) -> Result<(), String> {
        self.backend = match (&self.backend, architecture) {
            (BackendOptions::Unspecified, Architecture::DeepSeek) => {
                BackendOptions::DeepSeek(DeepSeekOptions::default())
            }
            (BackendOptions::DeepSeek(d), Architecture::DeepSeek) => {
                BackendOptions::DeepSeek(d.clone())
            }
            (BackendOptions::Inkling2(_), Architecture::DeepSeek) => {
                return Err(format!(
                    "{}: Inkling-2-Mini's settings do not apply to DeepSeek",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(_), Architecture::DeepSeek) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths do not apply to DeepSeek",
                    self.model
                ));
            }
            (BackendOptions::Unspecified, Architecture::Inkling2) => {
                BackendOptions::Inkling2(Inkling2Options::default())
            }
            (BackendOptions::Inkling2(ik), Architecture::Inkling2) => {
                BackendOptions::Inkling2(ik.clone())
            }
            (BackendOptions::DeepSeek(_), Architecture::Inkling2) => {
                return Err(format!(
                    "{}: DeepSeek's settings do not apply to Inkling-2-Mini",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(_), Architecture::Inkling2) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths do not apply to Inkling-2-Mini",
                    self.model
                ));
            }
            (BackendOptions::Unspecified, Architecture::D1) => {
                if self.draft != 0 || self.lookup != 0 {
                    return Err(format!(
                        "{}: a decision model takes no drafts and no lookup",
                        self.model
                    ));
                }
                BackendOptions::Unspecified
            }
            (BackendOptions::DeepSeek(_), Architecture::D1) => {
                return Err(format!(
                    "{}: DeepSeek's settings for a decision model",
                    self.model
                ));
            }
            (BackendOptions::Inkling2(_), Architecture::D1) => {
                return Err(format!(
                    "{}: Inkling-2-Mini's settings for a decision model",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(_), Architecture::D1) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths for a decision model",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(h3), Architecture::MinimaxH3Image) => {
                if self.draft != 0 || self.lookup != 0 {
                    return Err(format!(
                        "{}: an image model takes no drafts and no lookup",
                        self.model
                    ));
                }
                if h3.has_video_settings() {
                    return Err(format!(
                        "{}: video settings do not apply to MiniMax-H3-Image",
                        self.model
                    ));
                }
                if h3.text_encoder.is_none() || h3.dit.is_none() || h3.vae.is_none() {
                    return Err(format!(
                        "{}: MiniMax-H3-Image requires text_encoder, dit and vae paths",
                        self.model
                    ));
                }
                BackendOptions::MinimaxH3(h3.clone())
            }
            (BackendOptions::Unspecified, Architecture::MinimaxH3Image) => {
                return Err(format!(
                    "{}: MiniMax-H3-Image requires text_encoder, dit and vae paths",
                    self.model
                ));
            }
            (BackendOptions::DeepSeek(_), Architecture::MinimaxH3Image) => {
                return Err(format!(
                    "{}: DeepSeek's settings for an image model",
                    self.model
                ));
            }
            (BackendOptions::Inkling2(_), Architecture::MinimaxH3Image) => {
                return Err(format!(
                    "{}: Inkling-2-Mini's settings for an image model",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(h3), Architecture::MinimaxH3Video) => {
                if self.draft != 0 || self.lookup != 0 {
                    return Err(format!(
                        "{}: a video model takes no drafts and no lookup",
                        self.model
                    ));
                }
                if h3.text_encoder.is_none()
                    || h3.dit.is_none()
                    || h3.vae.is_none()
                    || h3.audio_vae.is_none()
                {
                    return Err(format!(
                        "{}: MiniMax-H3 Video requires text_encoder, dit, vae and audio_vae paths",
                        self.model
                    ));
                }
                BackendOptions::MinimaxH3(h3.clone())
            }
            (BackendOptions::Unspecified, Architecture::MinimaxH3Video) => {
                return Err(format!(
                    "{}: MiniMax-H3 Video requires text_encoder, dit, vae and audio_vae paths",
                    self.model
                ));
            }
            (BackendOptions::DeepSeek(_), Architecture::MinimaxH3Video) => {
                return Err(format!(
                    "{}: DeepSeek's settings for a video model",
                    self.model
                ));
            }
            (BackendOptions::Inkling2(_), Architecture::MinimaxH3Video) => {
                return Err(format!(
                    "{}: Inkling-2-Mini's settings for a video model",
                    self.model
                ));
            }
            (BackendOptions::Unspecified, Architecture::NemotronTranscribe) => {
                BackendOptions::Unspecified
            }
            (BackendOptions::DeepSeek(_), Architecture::NemotronTranscribe) => {
                return Err(format!(
                    "{}: DeepSeek's settings do not apply to Nemotron-3.5-Transcribe",
                    self.model
                ));
            }
            (BackendOptions::Inkling2(_), Architecture::NemotronTranscribe) => {
                return Err(format!(
                    "{}: Inkling-2-Mini's settings do not apply to Nemotron-3.5-Transcribe",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(_), Architecture::NemotronTranscribe) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths do not apply to Nemotron-3.5-Transcribe",
                    self.model
                ));
            }
        };
        Ok(())
    }

    /// Returns DeepSeek's settings, or None for another family.
    pub fn deepseek(&self) -> Option<&DeepSeekOptions> {
        match &self.backend {
            BackendOptions::DeepSeek(d) => Some(d),
            BackendOptions::Unspecified
            | BackendOptions::Inkling2(_)
            | BackendOptions::MinimaxH3(_) => None,
        }
    }

    /// Returns DeepSeek's settings to change. Settings not set yet become
    /// DeepSeek's.
    pub fn deepseek_mut(&mut self) -> Result<&mut DeepSeekOptions, String> {
        if matches!(self.backend, BackendOptions::Unspecified) {
            self.backend = BackendOptions::DeepSeek(DeepSeekOptions::default());
        }
        match &mut self.backend {
            BackendOptions::DeepSeek(d) => Ok(d),
            BackendOptions::Inkling2(_) => {
                Err("DeepSeek's settings cannot be combined with Inkling-2-Mini's settings".into())
            }
            BackendOptions::MinimaxH3(_) => {
                Err("DeepSeek's settings cannot be combined with MiniMax-H3 paths".into())
            }
            BackendOptions::Unspecified => unreachable!("set above"),
        }
    }

    /// Returns Inkling-2-Mini's settings, or None for another family.
    pub fn inkling2(&self) -> Option<&Inkling2Options> {
        match &self.backend {
            BackendOptions::Inkling2(ik) => Some(ik),
            BackendOptions::Unspecified
            | BackendOptions::DeepSeek(_)
            | BackendOptions::MinimaxH3(_) => None,
        }
    }

    /// Returns Inkling-2-Mini's settings to change. Settings not set yet become
    /// Inkling-2-Mini's.
    pub fn inkling2_mut(&mut self) -> Result<&mut Inkling2Options, String> {
        if matches!(self.backend, BackendOptions::Unspecified) {
            self.backend = BackendOptions::Inkling2(Inkling2Options::default());
        }
        match &mut self.backend {
            BackendOptions::Inkling2(ik) => Ok(ik),
            BackendOptions::DeepSeek(_) => {
                Err("Inkling-2-Mini's settings cannot be combined with DeepSeek's settings".into())
            }
            BackendOptions::MinimaxH3(_) => {
                Err("Inkling-2-Mini's settings cannot be combined with MiniMax-H3 paths".into())
            }
            BackendOptions::Unspecified => unreachable!("set above"),
        }
    }

    /// Returns MiniMax-H3's settings, or None for another family.
    pub fn minimax_h3(&self) -> Option<&MinimaxH3Options> {
        match &self.backend {
            BackendOptions::MinimaxH3(h3) => Some(h3),
            BackendOptions::Unspecified
            | BackendOptions::DeepSeek(_)
            | BackendOptions::Inkling2(_) => None,
        }
    }

    /// Returns MiniMax-H3's settings to change. Settings not set yet become
    /// MiniMax-H3's.
    pub fn minimax_h3_mut(&mut self) -> Result<&mut MinimaxH3Options, String> {
        if matches!(self.backend, BackendOptions::Unspecified) {
            self.backend = BackendOptions::MinimaxH3(MinimaxH3Options::default());
        }
        match &mut self.backend {
            BackendOptions::MinimaxH3(h3) => Ok(h3),
            BackendOptions::DeepSeek(_) => {
                Err("MiniMax-H3 paths cannot be combined with DeepSeek's settings".into())
            }
            BackendOptions::Inkling2(_) => {
                Err("MiniMax-H3 paths cannot be combined with Inkling-2-Mini's settings".into())
            }
            BackendOptions::Unspecified => unreachable!("set above"),
        }
    }
}

/// The handle of a state that Model::state_new made. It stays valid until
/// Model::state_free frees the state.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateHandle(NonNull<RawState>);

/// The handle of a snapshot that the engine took or read. It stays valid
/// until Model::snapshot_free frees the snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotHandle(NonNull<RawSnapshot>);

/// Logits of one row or more, from a finished call or a snapshot. A call's
/// logits stay valid until the stream's next call, and a snapshot's until the
/// snapshot is freed.
#[derive(Clone, Copy, Debug)]
pub struct Logits(NonNull<f32>);

impl Logits {
    /// Returns the logits of row `row`, where each row holds `vocab` floats.
    ///
    /// # Safety
    ///
    /// The logits hold more than `row` rows of `vocab` floats.
    pub unsafe fn row(self, row: usize, vocab: usize) -> Logits {
        Logits(unsafe { self.0.add(row * vocab) })
    }

    /// Returns a copy of the first row's `vocab` floats.
    ///
    /// # Safety
    ///
    /// The logits hold a row of `vocab` floats.
    pub unsafe fn copy_row(self, vocab: usize) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(self.0.as_ptr(), vocab) }.to_vec()
    }
}

/// A registered model whose weights may still be unloaded. It stays on the
/// engine's thread.
pub struct Model {
    raw: *mut RawModel,
    /// The checkpoint's directory.
    directory: String,
    /// Explicit safetensors files for multi-file models (MiniMax-H3-Image);
    /// empty for directory-indexed checkpoints.
    weight_files: Vec<String>,
    /// Optional auxiliary safetensors file to validate alongside a
    /// directory-indexed checkpoint (such as Inkling-2-Mini's mtp.safetensors).
    extra_weight_file: Option<String>,
    /// Whether the weight files passed validation.
    validated: std::cell::Cell<bool>,
}

/// The room for the message that says why a media input cannot be decoded.
const MEDIA_MESSAGE_BYTES: usize = 256;

/// The largest safetensors header that validate_weight_files reads. A larger
/// one is taken as damaged. The reason for this value is unknown.
const MAX_WEIGHT_HEADER_BYTES: u64 = 64 << 20;

/// Checks that every tensor in the safetensors file at `path` (or those listed
/// in `required_tensors` when non-empty) lies inside the file.
fn validate_safetensors_file(
    path: &std::path::Path,
    label: &str,
    required_tensors: &[&str],
) -> Result<(), String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("model weight shard {label} is unavailable: {e}"))?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    // A safetensors file starts with its header's length, 8 bytes.
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)
        .map_err(|e| format!("cannot read weight shard {label}: {e}"))?;
    let header = u64::from_le_bytes(prefix);
    if header > MAX_WEIGHT_HEADER_BYTES || header > size.saturating_sub(8) {
        return Err(format!("invalid weight header in {label}"));
    }
    let mut data = vec![0; header as usize];
    file.read_exact(&mut data)
        .map_err(|e| format!("cannot read weight header {label}: {e}"))?;
    let values: serde_json::Value =
        serde_json::from_slice(&data).map_err(|e| format!("invalid weight header {label}: {e}"))?;
    let owned: Vec<&str>;
    let tensors: &[&str] = if required_tensors.is_empty() {
        owned = values
            .as_object()
            .ok_or("weight header is not an object")?
            .keys()
            .filter(|key| key.as_str() != "__metadata__")
            .map(String::as_str)
            .collect();
        &owned
    } else {
        required_tensors
    };
    for &tensor in tensors {
        let offsets = values
            .get(tensor)
            .and_then(|v| v.get("data_offsets"))
            .and_then(serde_json::Value::as_array)
            .filter(|v| v.len() == 2)
            .ok_or_else(|| format!("missing weight {tensor} in {label}"))?;
        let start = offsets[0].as_u64().ok_or("invalid weight offset")?;
        let end = offsets[1].as_u64().ok_or("invalid weight offset")?;
        if start > end || end > size - header - 8 {
            return Err(format!("weight {tensor} extends past {label}"));
        }
    }
    Ok(())
}

/// Checks that every weight of the checkpoint in `directory` lies inside its
/// safetensors file: the files of model.safetensors.index.json's weight_map,
/// or model.safetensors alone. Returns what is missing or damaged.
fn validate_weight_files(directory: &str) -> Result<(), String> {
    let root = std::path::Path::new(directory);
    let index = root.join("model.safetensors.index.json");
    let bytes = if index.exists() {
        std::fs::read(&index).map_err(|e| format!("model weight index is unavailable: {e}"))?
    } else {
        b"null".to_vec()
    };
    let json: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid model weight index: {e}"))?;
    let mut files = std::collections::BTreeMap::<&str, Vec<&str>>::new();
    if json.is_null() {
        files.insert("model.safetensors", Vec::new());
    } else {
        let weights = json
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .filter(|m| !m.is_empty())
            .ok_or("model weight index has no weight_map")?;
        for (name, file) in weights {
            files
                .entry(file.as_str().ok_or("weight shard name is not text")?)
                .or_default()
                .push(name);
        }
    }
    for (name, tensors) in files {
        validate_safetensors_file(&root.join(name), name, &tensors)?;
    }
    Ok(())
}

impl Model {
    /// Registers the checkpoint's model with settings `o`: its metadata and
    /// its tokenizer, without its weights. None, with the reason in the log,
    /// for a checkpoint or settings the engine refuses.
    pub fn open(o: &Options) -> Option<Model> {
        let architecture = match Architecture::of(&o.model) {
            Ok(architecture) => architecture,
            Err(error) => {
                log(&error);
                return None;
            }
        };
        let mut o = o.clone();
        if let Err(error) = o.configure(architecture) {
            log(&error);
            return None;
        }
        let deepseek = o.deepseek().cloned().unwrap_or_default();
        let inkling2 = o.inkling2().cloned().unwrap_or_default();
        let minimax_h3 = o.minimax_h3().cloned().unwrap_or_default();
        let model = c_string(&o.model);
        let state_tag = o.state_tag.as_deref().map(c_string);
        let experts = deepseek.experts.as_deref().map(c_string);
        let text_encoder = minimax_h3.text_encoder.as_deref().map(c_string);
        let dit = minimax_h3.dit.as_deref().map(c_string);
        let vae = minimax_h3.vae.as_deref().map(c_string);
        let audio_vae = minimax_h3.audio_vae.as_deref().map(c_string);
        let lora = minimax_h3.lora.as_deref().map(c_string);
        let is_video = architecture == Architecture::MinimaxH3Video;
        let is_image = architecture == Architecture::MinimaxH3Image;
        let raw = RawConfig {
            abi: ABI,
            model: model.as_ptr(),
            ctx: o.ctx,
            lookup: o.lookup,
            memory_gb: o.memory_gb,
            state_tag: state_tag.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            deepseek: RawDeepSeekConfig {
                experts: experts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                // The engine's approximate substitution stays off: it is for
                // the engine's tests only.
                substitute: 0.0,
                draft: o.draft,
                ced: deepseek.ced,
                // Lossless optimizations are always enabled in the server.
                no_prefill_prune: 0,
                unpacked_state_rows: 0,
            },
            inkling2: RawInkling2Config {
                fp8_kv: inkling2.fp8_kv.into(),
            },
            minimax_h3: if is_image {
                RawMinimaxH3Config {
                    text_encoder: text_encoder.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    dit: dit.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    vae: vae.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                }
            } else {
                RawMinimaxH3Config {
                    text_encoder: ptr::null(),
                    dit: ptr::null(),
                    vae: ptr::null(),
                }
            },
            minimax_h3_video: if is_video {
                RawMinimaxH3VideoConfig {
                    text_encoder: text_encoder.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    dit: dit.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    vae: vae.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    audio_vae: audio_vae.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    lora: lora.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    lora_strength: minimax_h3.lora_strength.unwrap_or(0.0),
                    default_steps: minimax_h3.steps.unwrap_or(0) as c_int,
                    shift_video: minimax_h3.shift_video.unwrap_or(0.0),
                    shift_audio: minimax_h3.shift_audio.unwrap_or(0.0),
                    variant: minimax_h3.variant.unwrap_or_default() as c_int,
                }
            } else {
                RawMinimaxH3VideoConfig {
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
            },
        };
        let mut weight_files = Vec::new();
        if let Some(h3) = o.minimax_h3() {
            for path in [&h3.text_encoder, &h3.dit, &h3.vae, &h3.audio_vae, &h3.lora]
                .into_iter()
                .flatten()
            {
                weight_files.push(path.clone());
            }
        }
        let extra_weight_file = if o.draft > 0 {
            let file = match architecture {
                Architecture::Inkling2 => Some("mtp.safetensors"),
                Architecture::NemotronTranscribe => Some("model-mtp-fp8.safetensors"),
                _ => None,
            };
            file.and_then(|name| {
                let path = std::path::Path::new(&o.model).join(name);
                path.exists().then(|| path.to_string_lossy().into_owned())
            })
        } else {
            None
        };
        let m = unsafe { eremite_open(&raw) };
        (!m.is_null()).then_some(Model {
            raw: m,
            directory: o.model.clone(),
            weight_files,
            extra_weight_file,
            validated: std::cell::Cell::new(false),
        })
    }

    /// Loads the model's weights, or loads them again after they were given
    /// back. The first load checks the weight files first. After a load, the
    /// model runs admitted requests. Returns why the model did not load.
    pub fn load(&self) -> Result<(), String> {
        if !self.validated.get() {
            if self.weight_files.is_empty() {
                validate_weight_files(&self.directory)?;
            } else {
                for path in &self.weight_files {
                    validate_safetensors_file(std::path::Path::new(path), path, &[])?;
                }
            }
            if let Some(ref extra) = self.extra_weight_file {
                validate_safetensors_file(std::path::Path::new(extra), extra, &[])?;
            }
            self.validated.set(true);
        }
        if unsafe { eremite_load(self.raw) != 0 } {
            Ok(())
        } else {
            Err("the model could not be loaded".into())
        }
    }

    /// Returns whether the model is loaded and its weights are in memory.
    pub fn is_loaded(&self) -> bool {
        unsafe { eremite_is_loaded(self.raw) != 0 }
    }

    /// Sets whether the model runs admitted requests. While it does, its
    /// weights stay in memory.
    pub fn set_request_running(&self, active: bool) {
        unsafe { eremite_set_request_running(self.raw, active.into()) };
    }

    /// Gives the model's expert cache and weights back to the system while
    /// the model runs no request. Its states stay, and the next load reads
    /// the weights again. Returns the bytes given back.
    pub fn unload(&self) -> u64 {
        unsafe { eremite_unload(self.raw) }
    }

    /// Returns how many rows of different states one decoding call takes at
    /// most.
    pub fn max_rows(&self) -> usize {
        unsafe { eremite_max_rows(self.raw) as usize }
    }

    /// Gives memory back to other programs if they need it, while the model
    /// runs no request. Returns the model's expert cache slots after that, or
    /// 0 without a cache.
    pub fn run_idle_work(&self) -> i32 {
        unsafe { eremite_run_idle_work(self.raw) }
    }

    /// Returns the model's counters and the process's memory, as
    /// refresh_stats last read it.
    pub fn read_stats(&self) -> Stats {
        let mut stats = Stats::default();
        unsafe { eremite_read_stats(self.raw, &mut stats) };
        stats
    }

    /// Returns the experts that row `row` of the model's latest decoding pass
    /// chose in each layer with routed experts, layer by layer, `count` of
    /// them. With them, it returns where each one was: 0 in memory, 1 read
    /// ahead, 2 late, 3 substituted, 4 from the SSD. Returns None for a model
    /// without routed experts, and for a row that did not run every layer.
    ///
    /// # Safety
    ///
    /// `count` is the model's experts per row, as its stats give them: the
    /// engine writes that many values to each buffer.
    pub unsafe fn read_routes(&self, row: usize, count: usize) -> Option<(Vec<u16>, Vec<u8>)> {
        let mut experts = vec![0u16; count];
        let mut sources = vec![0u8; count];
        // Safety: the engine writes the model's experts per row to each
        // buffer, and the caller's count is that many.
        let read = unsafe {
            eremite_read_routes(
                self.raw,
                row as c_int,
                experts.as_mut_ptr(),
                sources.as_mut_ptr(),
            )
        };
        (read != 0 && count > 0).then_some((experts, sources))
    }

    /// Returns how many drafts the model makes itself for one pass: the
    /// draft setting, at most its draft head's.
    pub fn drafts_per_pass(&self) -> usize {
        unsafe { eremite_drafts_per_pass(self.raw) as usize }
    }

    /// Returns how many rows one verify call takes at most: the token and its
    /// drafts.
    pub fn max_verify(&self) -> usize {
        unsafe { eremite_max_verify(self.raw) as usize }
    }

    /// Returns the most rows that one prefill call takes, or None when one
    /// call takes the whole prompt, as it does for every family the engine
    /// runs.
    pub fn prefill_rows(&self) -> Option<usize> {
        None
    }

    /// Returns the number of floats in a row of logits: the vocabulary's size.
    pub fn vocab_size(&self) -> usize {
        unsafe { eremite_vocab_size(self.raw) as usize }
    }

    /// Returns whether a token ends a reply. The loaded model knows its end
    /// token.
    pub fn is_stop_token(&self, token: i32) -> bool {
        unsafe { eremite_is_stop_token(self.raw, token) != 0 }
    }

    /// Returns whether the model is a decision model: it answers questions in
    /// one pass each, and keeps no states.
    pub fn is_decision_model(&self) -> bool {
        unsafe { eremite_is_decision_model(self.raw) != 0 }
    }

    /// Returns whether the model is an image generation model.
    pub fn is_image_model(&self) -> bool {
        unsafe { eremite_is_image_model(self.raw) != 0 }
    }

    /// Returns whether the model is a video generation model.
    pub fn is_video_model(&self) -> bool {
        unsafe { eremite_is_video_model(self.raw) != 0 }
    }

    /// Returns this model's video generation limits, or None when the model
    /// generates no videos.
    pub fn video_limits(&self) -> Option<VideoLimits> {
        let mut out = VideoLimits::default();
        let ok = unsafe { eremite_video_model_limits(self.raw, &mut out) };
        (ok != 0).then_some(out)
    }

    /// Returns this model's image generation limits, or None when the model
    /// generates no images.
    pub fn image_limits(&self) -> Option<ImageLimits> {
        let mut out = ImageLimits::default();
        let ok = unsafe { eremite_image_model_limits(self.raw, &mut out) };
        (ok != 0).then_some(out)
    }

    /// Returns the largest size of a `width` by `height` image's shape that
    /// the model generates: the size itself when it fits. Err holds why no
    /// size of that shape fits.
    pub fn fit_image_size(&self, width: i32, height: i32) -> Result<(i32, i32), String> {
        let (mut out_width, mut out_height) = (0, 0);
        let mut error = [0 as c_char; IMAGE_ERROR_BYTES];
        let ok = unsafe {
            eremite_image_fit_size(
                self.raw,
                width,
                height,
                &mut out_width,
                &mut out_height,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if ok != 0 {
            return Ok((out_width, out_height));
        }
        Err(error_text(&error))
    }

    /// Makes a new state, or returns None when its memory does not fit.
    pub fn state_new(&self) -> Option<StateHandle> {
        let s = unsafe { eremite_state_new(self.raw) };
        NonNull::new(s).map(StateHandle)
    }

    /// Frees a state that no call uses.
    pub fn state_free(&self, s: StateHandle) {
        unsafe { eremite_state_free(self.raw, s.0.as_ptr()) }
    }

    /// Returns the bytes that `s`, or a new state for None, takes when it
    /// holds `positions` positions.
    pub fn state_bytes(&self, s: Option<StateHandle>, positions: usize) -> u64 {
        let s = s.map_or(ptr::null_mut(), |s| s.0.as_ptr());
        unsafe { eremite_state_bytes(self.raw, s, positions as c_int) as u64 }
    }

    /// Returns the extra bytes allocated when copying `positions` tokens from
    /// `src` into a new state that grows to `target_positions`.
    pub fn state_copy_bytes(
        &self,
        src: StateHandle,
        positions: usize,
        target_positions: usize,
    ) -> u64 {
        unsafe {
            eremite_state_copy_bytes(
                self.raw,
                src.0.as_ptr(),
                positions as c_int,
                target_positions as c_int,
            ) as u64
        }
    }

    /// Copies the rows of `src` before `positions` that later positions do
    /// not change into `dst`. `src` may be a running request's state.
    pub fn state_copy(&self, dst: StateHandle, src: StateHandle, positions: usize) {
        unsafe { eremite_state_copy(self.raw, dst.0.as_ptr(), src.0.as_ptr(), positions as c_int) }
    }

    /// Returns how many positions before a snapshot's position a state may
    /// continue at.
    pub fn rewind_margin(&self) -> usize {
        unsafe { eremite_rewind_margin(self.raw) as usize }
    }

    /// Returns a snapshot of the rolling rows of `s` as they are at `pos`,
    /// with the logits that `pos`'s token is sampled from, if given.
    pub fn snapshot_take(
        &self,
        s: StateHandle,
        pos: usize,
        logits: Option<Logits>,
    ) -> SnapshotHandle {
        let logits = logits.map_or(ptr::null_mut(), |lg| lg.0.as_ptr());
        let x = unsafe { eremite_snapshot_take(self.raw, s.0.as_ptr(), pos as c_int, logits) };
        SnapshotHandle(NonNull::new(x).expect("the engine takes every snapshot asked for"))
    }

    /// Restores the rolling rows of snapshot `x` into `s`, which then
    /// continues at the snapshot's position.
    pub fn snapshot_restore(&self, s: StateHandle, x: SnapshotHandle) {
        unsafe { eremite_snapshot_restore(self.raw, s.0.as_ptr(), x.0.as_ptr()) }
    }

    /// Frees a snapshot.
    pub fn snapshot_free(&self, x: SnapshotHandle) {
        unsafe { eremite_snapshot_free(self.raw, x.0.as_ptr()) }
    }

    /// Returns the bytes that a snapshot takes, with its logits or without.
    pub fn snapshot_bytes(&self, with_logits: bool) -> u64 {
        unsafe { eremite_snapshot_bytes(self.raw, with_logits.into()) as u64 }
    }

    /// Returns the logits that a snapshot keeps, if it keeps any.
    pub fn snapshot_logits(&self, x: SnapshotHandle) -> Option<Logits> {
        let lg = unsafe { eremite_snapshot_logits(self.raw, x.0.as_ptr()) };
        NonNull::new(lg.cast_mut()).map(Logits)
    }

    /// Returns how many rows before position `k` a replay at `k` computes
    /// again, per layer on average. Returns None for a model that resumes
    /// only from snapshots.
    pub fn replay_rows(&self, k: usize) -> Option<usize> {
        let n = unsafe { eremite_replay_rows(self.raw, k as c_int) };
        (n >= 0).then_some(n as usize)
    }

    /// Returns the first position that a replay at `k` computes again.
    pub fn replay_start(&self, k: usize) -> usize {
        unsafe { eremite_replay_start(self.raw, k as c_int).max(0) as usize }
    }

    /// Sets the token history of `s` at `pos` from `tokens`, the tokens
    /// before `pos`, for a state that continues without a prefill.
    pub fn set_history(&self, s: StateHandle, tokens: &[i32], pos: usize) {
        unsafe { eremite_set_history(self.raw, s.0.as_ptr(), tokens.as_ptr(), pos as c_int) }
    }

    /// Writes one part of a saved state into `fd`: the rows of `s` that
    /// positions from `from` on wrote, up to `to`. Returns the bytes written,
    /// or None when a write failed or a second stop request ended it. With
    /// `fd` -1, it writes nothing and returns the bytes it would write.
    pub fn state_write(&self, s: StateHandle, from: usize, to: usize, fd: c_int) -> Option<u64> {
        let n =
            unsafe { eremite_state_write(self.raw, s.0.as_ptr(), from as c_int, to as c_int, fd) };
        (n >= 0).then_some(n as u64)
    }

    /// Fills `s`, a new state, with the rows before `positions` from a saved
    /// state's parts in `fds`, the first written first. Returns false when a
    /// part is short, damaged or of another shape; `s` is then of no use.
    pub fn state_read(&self, s: StateHandle, positions: usize, fds: &[c_int]) -> bool {
        unsafe {
            eremite_state_read(
                self.raw,
                s.0.as_ptr(),
                positions as c_int,
                fds.as_ptr(),
                fds.len() as c_int,
            ) == 0
        }
    }

    /// Like `state_read`, except rows before `keep` are already populated in `s`
    /// (for example via `state_copy` from an in-RAM prefix) and remain untouched
    /// while only `keep..positions` is read from `fds`.
    pub fn state_read_from(
        &self,
        s: StateHandle,
        keep: usize,
        positions: usize,
        fds: &[c_int],
    ) -> bool {
        unsafe {
            eremite_state_read_from(
                self.raw,
                s.0.as_ptr(),
                keep as c_int,
                positions as c_int,
                fds.as_ptr(),
                fds.len() as c_int,
            ) == 0
        }
    }

    /// Writes snapshot `x` without its logits into `fd`, or for None, the
    /// rolling rows of `s` as they are at its end, `pos`. Returns the bytes
    /// written, or None when a write failed.
    pub fn snapshot_write(
        &self,
        x: Option<SnapshotHandle>,
        s: StateHandle,
        pos: usize,
        fd: c_int,
    ) -> Option<u64> {
        let x = x.map_or(ptr::null_mut(), |x| x.0.as_ptr());
        let n = unsafe { eremite_snapshot_write(self.raw, x, s.0.as_ptr(), pos as c_int, fd) };
        (n >= 0).then_some(n as u64)
    }

    /// Returns the snapshot that snapshot_write wrote into `fd`, or None when
    /// the file is short, damaged or of another shape.
    pub fn snapshot_read(&self, fd: c_int) -> Option<SnapshotHandle> {
        NonNull::new(unsafe { eremite_snapshot_read(self.raw, fd) }).map(SnapshotHandle)
    }

    /// Returns the identity of this model's saved states: a hash of what
    /// they depend on, the weights and the settings that change a state's
    /// rows. A state saved with another identity is not read.
    pub fn state_identity(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { eremite_state_identity(self.raw, out.as_mut_ptr()) };
        out
    }

    /// Returns a token sampled from one row of logits.
    pub fn sample(&self, logits: Logits, sampler: &mut Sampler) -> i32 {
        unsafe { eremite_sample(self.raw, logits.0.as_ptr(), sampler.0) }
    }

    /// Decodes a prompt's media files, in the prompt's order, for this
    /// model's encoder. Returns why a file cannot be decoded.
    pub fn open_media(&self, media: &[Vec<u8>]) -> Result<Media, String> {
        let data: Vec<*const u8> = media.iter().map(|i| i.as_ptr()).collect();
        let len: Vec<usize> = media.iter().map(|i| i.len()).collect();
        let mut message = [0 as c_char; MEDIA_MESSAGE_BYTES];
        let x = unsafe {
            eremite_media_open(
                self.raw,
                data.as_ptr(),
                len.as_ptr(),
                media.len() as c_int,
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if x.is_null() {
            return Err(unsafe { std::ffi::CStr::from_ptr(message.as_ptr()) }
                .to_string_lossy()
                .into_owned());
        }
        Ok(Media(x))
    }

    /// Returns whether this model supports CTC word-level audio timestamp
    /// alignment.
    pub fn can_align_audio(&self) -> bool {
        unsafe { eremite_can_align_audio(self.raw) != 0 }
    }

    /// Aligns UTF-8 `transcript` against encoded `audio` bytes using the
    /// model's CTC timestamp head.
    pub fn align_audio(&self, audio: &[u8], transcript: &str) -> Result<AudioAlignment, String> {
        let mut raw_words: *mut RawAudioWord = ptr::null_mut();
        let mut count: c_int = 0;
        let mut duration: f64 = 0.0;
        let mut error = [0 as c_char; MEDIA_MESSAGE_BYTES];
        let ok = unsafe {
            eremite_align_audio(
                self.raw,
                audio.as_ptr(),
                audio.len(),
                transcript.as_ptr().cast::<c_char>(),
                transcript.len(),
                &mut raw_words,
                &mut count,
                &mut duration,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if ok == 0 {
            if !raw_words.is_null() {
                unsafe { eremite_audio_words_free(raw_words) };
            }
            let message = error_text(&error);
            return Err(if message.is_empty() {
                "audio timestamp alignment failed".into()
            } else {
                message
            });
        }
        let mut words = Vec::new();
        if count > 0 && !raw_words.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(raw_words, count as usize) };
            words.reserve(slice.len());
            for item in slice {
                let byte_start = item.byte_start.max(0) as usize;
                let byte_end = item
                    .byte_end
                    .max(item.byte_start)
                    .min(transcript.len() as c_int) as usize;
                if byte_start < byte_end
                    && transcript.is_char_boundary(byte_start)
                    && transcript.is_char_boundary(byte_end)
                {
                    words.push(AudioWord {
                        byte_start,
                        byte_end,
                        start: item.start,
                        end: item.end,
                    });
                }
            }
        }
        if !raw_words.is_null() {
            unsafe { eremite_audio_words_free(raw_words) };
        }
        Ok(AudioAlignment { words, duration })
    }

    /// Returns the model's tokenizer.
    pub fn tokenizer(&self) -> Tokenizer {
        Tokenizer(unsafe { eremite_model_tokenizer(self.raw) })
    }
}

/// A checkpoint's tokenizer. It lives as long as the process, and any thread
/// may use it.
#[derive(Clone, Copy)]
pub struct Tokenizer(*mut RawTokenizer);

// Safety: each engine tokenizer has its own lock, and it is never freed.
unsafe impl Send for Tokenizer {}
unsafe impl Sync for Tokenizer {}

impl Tokenizer {
    /// Opens the tokenizer of the checkpoint in `dir` without its model, for
    /// the tests. `image` is the spelling of its model's image token, if it
    /// has one. A tokenizer that the engine cannot run ends the process with
    /// a message.
    #[cfg(test)]
    pub fn open(dir: &str, image: Option<&str>) -> Tokenizer {
        let dir = c_string(dir);
        let image = image.map(c_string);
        Tokenizer(unsafe {
            eremite_tokenizer_open(
                dir.as_ptr(),
                image.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            )
        })
    }

    /// Opens a synthetic byte-level BPE tokenizer containing all 256 single
    /// bytes (ids 0..=255) plus `added` tokens (`(spelling, id, special)`),
    /// for self-contained tests that do not need a checkpoint on disk.
    #[cfg(test)]
    pub fn open_synthetic(
        name: &str,
        added: &[(&str, i32, bool)],
        image: Option<&str>,
    ) -> Tokenizer {
        let dir = TestDir::new(name);
        let mut vocab = serde_json::Map::new();
        let mut extra = 0u32;
        for byte in 0u32..=255 {
            let keep = (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174;
            let codepoint = if keep {
                byte
            } else {
                let cp = 256 + extra;
                extra += 1;
                cp
            };
            let ch = char::from_u32(codepoint).expect("valid GPT-2 byte-level char");
            vocab.insert(ch.to_string(), serde_json::json!(byte));
        }
        let added_tokens: Vec<serde_json::Value> = added
            .iter()
            .map(|&(content, id, special)| {
                serde_json::json!({
                    "id": id,
                    "content": content,
                    "special": special,
                })
            })
            .collect();
        let document = serde_json::json!({
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": "\\s+|\\S+"},
                        "behavior": "Isolated",
                        "invert": false,
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false,
                    },
                ],
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": [],
            },
        });
        std::fs::write(
            dir.0.join("tokenizer.json"),
            serde_json::to_vec(&document).expect("synthetic tokenizer serializes"),
        )
        .expect("write synthetic tokenizer");
        Tokenizer::open(dir.0.to_str().expect("UTF-8 test dir"), image)
    }

    /// Returns the token ids of `text` in eremite_tokenize's `mode`.
    fn tokenize_in_mode(&self, text: &[u8], mode: c_int) -> Vec<i32> {
        // A token holds one byte at least, and the tokenizer may add one
        // token before the text and one after it.
        let mut out = vec![0i32; text.len() + 2];
        let n = unsafe {
            eremite_tokenize(
                self.0,
                text.as_ptr().cast(),
                text.len(),
                mode,
                out.as_mut_ptr(),
                out.len() as c_int,
            )
        };
        out.truncate(n.max(0) as usize);
        out
    }

    /// Returns the token ids of `text` as ordinary text, without recognizing
    /// added-token spellings.
    pub fn tokenize_text(&self, text: &[u8]) -> Vec<i32> {
        self.tokenize_in_mode(text, TOKENIZE_TEXT)
    }

    /// Returns the token ids of `text`, in which the added tokens' spellings
    /// are those tokens.
    pub fn tokenize(&self, text: &str) -> Vec<i32> {
        self.tokenize_in_mode(text.as_bytes(), TOKENIZE_ADDED_TOKENS)
    }

    /// Returns the token ids of a rendered prompt: the added tokens'
    /// spellings are those tokens, and the byte 0xFF is an image's place.
    pub fn tokenize_prompt(&self, prompt: &[u8]) -> Vec<i32> {
        self.tokenize_in_mode(prompt, TOKENIZE_PROMPT)
    }

    /// Returns the token ids of `prompt`, encoding each byte range in
    /// `special_ranges` with added-token lookup and every other byte range as
    /// ordinary text. `special_ranges` must be sorted and non-overlapping.
    pub fn tokenize_spans(
        &self,
        prompt: &[u8],
        special_ranges: &[std::ops::Range<usize>],
    ) -> Vec<i32> {
        let mut tokens = Vec::with_capacity(prompt.len() / 2 + special_ranges.len());
        let mut at = 0usize;
        for range in special_ranges {
            let start = range.start.max(at).min(prompt.len());
            let end = range.end.max(start).min(prompt.len());
            if start > at {
                tokens.extend(self.tokenize_text(&prompt[at..start]));
            }
            let special = &prompt[start..end];
            if !special.is_empty() {
                let id = unsafe {
                    eremite_find_added_token(self.0, special.as_ptr().cast(), special.len())
                };
                if id >= 0 {
                    tokens.push(id);
                } else {
                    tokens.extend(self.tokenize_in_mode(special, TOKENIZE_ADDED_TOKENS));
                }
            }
            at = end;
        }
        if at < prompt.len() {
            tokens.extend(self.tokenize_text(&prompt[at..]));
        }
        tokens
    }

    /// Returns the id of the added token spelled `text`, if there is one.
    pub fn find_added_token(&self, text: &str) -> Option<i32> {
        let id = unsafe { eremite_find_added_token(self.0, text.as_ptr().cast(), text.len()) };
        (id >= 0).then_some(id)
    }

    /// Returns whether a token is one of the tokenizer's added tokens.
    pub fn is_added(&self, id: i32) -> bool {
        unsafe { eremite_token_kind(self.0, id) != 0 }
    }

    /// Returns whether a token is one of the tokenizer's added tokens that
    /// tokenizer.json marks special.
    pub fn is_special(&self, id: i32) -> bool {
        unsafe { eremite_token_kind(self.0, id) == TOKEN_SPECIAL }
    }

    /// Returns a token's bytes, or none for an unknown id.
    pub fn token_bytes(&self, id: i32) -> &'static [u8] {
        let mut n = 0usize;
        // Safety: the tokenizer and its bytes stay loaded while the process
        // runs.
        let p = unsafe { eremite_token_bytes(self.0, id, &mut n) };
        if p.is_null() || n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) }
        }
    }
}

/// How a model picks a token from a row of logits.
pub struct Sampler(*mut RawSampler);

impl Sampler {
    /// Returns a sampler, or None for settings the engine refuses. A
    /// temperature of 0 is greedy, top_k 0 takes every token, and no seed
    /// gives a random one.
    pub fn new(temperature: f64, top_p: f64, top_k: u32, seed: Option<u64>) -> Option<Sampler> {
        let s = unsafe {
            eremite_sampler_new(
                temperature,
                top_p,
                top_k as c_int,
                seed.unwrap_or(0),
                seed.is_some().into(),
            )
        };
        (!s.is_null()).then_some(Sampler(s))
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { eremite_sampler_free(self.0) }
    }
}

/// The tokenizer as deepseek-recipe's stream processor reads it: a token's text
/// is its bytes, and the special tokens are the tokenizer's added tokens.
impl StreamTokenizer for Tokenizer {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.is_special_token(id) {
                continue;
            }
            bytes.extend_from_slice(self.token_bytes(id as i32));
        }
        // An unfinished character at the end becomes U+FFFD, so the processor
        // waits for the token that finishes it.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(self.tokenize(text).len())
    }

    fn is_special_token(&self, id: u32) -> bool {
        self.is_added(id as i32)
    }
}

/// Context-copy proposals: drafts copied from where the context's last tokens
/// appeared before.
pub struct Lookup(*mut RawLookup);

impl Lookup {
    /// Returns a lookup for `capacity` tokens, or None if it cannot hold that
    /// many.
    pub fn new(capacity: usize) -> Option<Lookup> {
        let x = unsafe { eremite_lookup_new(capacity as c_int) };
        (!x.is_null()).then_some(Lookup(x))
    }

    /// Appends `tokens` to the context. Returns false when the lookup is full.
    pub fn append(&mut self, tokens: &[i32]) -> bool {
        unsafe { eremite_lookup_append(self.0, tokens.as_ptr(), tokens.len() as c_int) != 0 }
    }

    /// Writes up to `max` proposals into `drafts`, and returns how many.
    pub fn propose(&self, max: usize, drafts: &mut [i32]) -> usize {
        unsafe {
            eremite_lookup_propose(self.0, max.min(drafts.len()) as c_int, drafts.as_mut_ptr())
                .max(0) as usize
        }
    }

    /// Records how many of the `offered` proposals a verify call kept.
    pub fn record_verification(&mut self, offered: usize, accepted: usize) {
        unsafe { eremite_lookup_record_verification(self.0, offered as c_int, accepted as c_int) }
    }
}

impl Drop for Lookup {
    fn drop(&mut self) {
        unsafe { eremite_lookup_free(self.0) }
    }
}

/// How many of the draft head's drafts each pass of one request runs: the
/// count with the most expected tokens per second, from the drafts kept and
/// the times of earlier passes. The tokens do not depend on it.
pub struct DraftChoice(*mut RawDraftChoice);

impl DraftChoice {
    /// Returns a choice with no passes recorded.
    pub fn new() -> DraftChoice {
        DraftChoice(unsafe { eremite_draft_choice_new() })
    }

    /// Returns how many drafts the next pass runs, 0 to `most`.
    pub fn next_count(&mut self, most: usize) -> usize {
        unsafe {
            eremite_draft_choice_next_count(self.0, most.min(c_int::MAX as usize) as c_int).max(0)
                as usize
        }
    }

    /// Records a pass with `count` drafts that kept the first `kept` of them
    /// and took `seconds`, with no other call beside it.
    pub fn record_pass(&mut self, count: usize, kept: usize, seconds: f64) {
        unsafe { eremite_draft_choice_record_pass(self.0, count as c_int, kept as c_int, seconds) }
    }
}

impl Default for DraftChoice {
    fn default() -> DraftChoice {
        DraftChoice::new()
    }
}

impl Drop for DraftChoice {
    fn drop(&mut self) {
        unsafe { eremite_draft_choice_free(self.0) }
    }
}

/// A prompt's decoded media. Dropping it closes them and gives their memory
/// back.
pub struct Media(*mut RawMedia);

/// Why the media's spans could not be put in a prompt.
#[derive(Debug, PartialEq, Eq)]
pub enum ExpandError {
    /// The prompt has another number of image places than there are media.
    PlacesAndMediaDiffer,
    /// With the spans, the prompt has this many tokens, more than allowed.
    TooLong(usize),
}

impl Media {
    /// Returns the prompt with each image place replaced by its image's span,
    /// at most `max` tokens.
    pub fn expand(&mut self, prompt: &[i32], max: usize) -> Result<Vec<i32>, ExpandError> {
        let mut out = vec![0i32; max];
        let n = unsafe {
            eremite_media_expand(
                self.0,
                prompt.as_ptr(),
                prompt.len() as c_int,
                out.as_mut_ptr(),
                max as c_int,
            )
        };
        let Ok(n) = usize::try_from(n) else {
            return Err(ExpandError::PlacesAndMediaDiffer);
        };
        if n > max {
            return Err(ExpandError::TooLong(n));
        }
        out.truncate(n);
        Ok(out)
    }

    /// Encodes the media at positions from `from` on, for the next prefill.
    /// Returns how many it encoded, or why the encoder does not fit.
    pub fn encode(&mut self, from: usize) -> Result<usize, String> {
        let count = unsafe { eremite_media_encode(self.0, from as c_int) };
        if count < 0 {
            Err(
                "the global model-memory budget cannot fit the media encoder and its workspace"
                    .into(),
            )
        } else {
            Ok(count as usize)
        }
    }
}

impl Drop for Media {
    fn drop(&mut self) {
        unsafe { eremite_media_close(self.0) }
    }
}

/// C ABI layout of one CTC-aligned audio word (eremite_audio_word).
#[repr(C)]
struct RawAudioWord {
    /// Start byte offset (inclusive) in the input UTF-8 transcript.
    byte_start: c_int,
    /// End byte offset (exclusive) in the input UTF-8 transcript.
    byte_end: c_int,
    /// Aligned word start time in seconds.
    start: f64,
    /// Aligned word end time in seconds.
    end: f64,
}

/// One transcript word aligned to an audio clip by the CTC timestamp head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioWord {
    /// Start byte offset (inclusive) of this word in the input transcript.
    pub byte_start: usize,
    /// End byte offset (exclusive) of this word in the input transcript.
    pub byte_end: usize,
    /// Aligned word start time in seconds within `[0, duration]`.
    pub start: f64,
    /// Aligned word end time in seconds within `[start, duration]`.
    pub end: f64,
}

/// Result of aligning a transcript against an audio recording.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioAlignment {
    /// Aligned words in temporal order referencing byte spans in the transcript.
    pub words: Vec<AudioWord>,
    /// Decoded audio duration in seconds.
    pub duration: f64,
}

/// Input and output limits of an image generation model (eremite_image_limits).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImageLimits {
    /// Maximum prompt tokens retained before encoding.
    pub max_prompt_tokens: c_int,
    /// Maximum single-axis output or canvas dimension in pixels.
    pub max_dim: c_int,
    /// Output width in pixels of a text-to-image call whose size is auto.
    pub default_width: c_int,
    /// Output height in pixels of a text-to-image call whose size is auto.
    pub default_height: c_int,
    /// Minimum accepted min_generation_area in pixels.
    pub min_generation_area: c_int,
    /// Maximum accepted min_generation_area in pixels.
    pub max_generation_area: c_int,
    /// Default min_generation_area in pixels when omitted.
    pub default_generation_area: c_int,
    /// Maximum generation canvas area in pixels.
    pub max_canvas_area: i64,
    /// Maximum total output pixels across all images of one request.
    pub max_request_pixels: i64,
    /// Maximum images returned by one request.
    pub max_images_per_request: c_int,
    /// Maximum reference images accepted by one edit request.
    pub max_references: c_int,
    /// Smallest JPEG and WebP quality value accepted.
    pub min_quality: c_int,
    /// Largest JPEG and WebP quality value accepted.
    pub max_quality: c_int,
    /// Default JPEG and WebP quality when omitted.
    pub default_quality: c_int,
    /// Required inference step count for distilled checkpoints.
    pub inference_steps: c_int,
    /// Required guidance scale for CFG-free checkpoints.
    pub guidance_scale: f64,
}

/// Running stage of an image generation call (EREMITE_IMAGE_STAGE_*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageStage {
    /// No image call is running.
    None = 0,
    /// The prompt encoder runs over text and reference media tokens.
    Prefill = 1,
    /// The denoiser and image decoder generate pixels.
    Generating = 2,
}

impl ImageStage {
    /// Converts a raw C stage code from `Stats::image_stage`.
    pub fn from_raw(raw: c_int) -> ImageStage {
        match raw {
            1 => ImageStage::Prefill,
            2 => ImageStage::Generating,
            _ => ImageStage::None,
        }
    }
}

/// Output bytes and per-stage measurements from one image generation call.
#[derive(Clone, Debug)]
pub struct ImageCallOutput {
    /// Encoded PNG, JPEG or WebP image bytes.
    pub bytes: Vec<u8>,
    /// Encoded prompt tokens processed by the text encoder, including
    /// reference image tokens.
    pub prompt_tokens: usize,
    /// Seconds spent in the prompt encoder stage.
    pub prefill_seconds: f64,
    /// Seconds spent denoising, decoding and encoding the output image.
    pub image_seconds: f64,
}

/// Encoded image output format for image generation models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    /// Lossless PNG encoding (EREMITE_IMAGE_PNG).
    Png = 0,
    /// Lossy JPEG encoding (EREMITE_IMAGE_JPEG).
    Jpeg = 1,
    /// Lossy WebP encoding (EREMITE_IMAGE_WEBP).
    Webp = 2,
}

impl ImageFormat {
    /// Returns the format's name in OpenAI's output_format: png, jpeg or webp.
    pub fn name(self) -> &'static str {
        match self {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpeg",
            ImageFormat::Webp => "webp",
        }
    }
}

/// The background of an image generation model's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageBackground {
    /// The model's own background, which is opaque
    /// (EREMITE_IMAGE_BACKGROUND_AUTO).
    Auto = 0,
    /// An opaque background (EREMITE_IMAGE_BACKGROUND_OPAQUE).
    Opaque = 1,
    /// A transparent background, made from a flat key-colored one
    /// (EREMITE_IMAGE_BACKGROUND_TRANSPARENT).
    Transparent = 2,
}

impl ImageBackground {
    /// Returns the background's name in OpenAI's response: transparent, or
    /// opaque for auto and opaque.
    pub fn response_name(self) -> &'static str {
        match self {
            ImageBackground::Transparent => "transparent",
            ImageBackground::Auto | ImageBackground::Opaque => "opaque",
        }
    }
}

/// Scalar parameters of one image generation or editing call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageCallParams {
    /// Exact requested output width in pixels.
    pub width: i32,
    /// Exact requested output height in pixels.
    pub height: i32,
    /// Minimum generation canvas area in pixels; 0 uses the model default.
    pub min_generation_area: i32,
    /// Encoded output image format.
    pub format: ImageFormat,
    /// JPEG or WebP quality in 0..=100; PNG ignores it.
    pub quality: i32,
    /// Output background.
    pub background: ImageBackground,
    /// Deterministic RNG seed for initial latent noise.
    pub seed: u64,
    /// Partial images to send while the image generates; 0 sends none.
    pub partial_images: usize,
}

/// Error returned when an image generation call fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageError {
    /// Human-readable error message from the engine.
    pub message: String,
    /// True when the client supplied invalid inputs (HTTP 400); false for
    /// runtime, memory or cancellation errors.
    pub invalid_input: bool,
}

/// Owned prompt C string and reference image bytes kept alive across an
/// asynchronous image stream call.
pub struct ImageInputs {
    /// NUL-terminated UTF-8 prompt passed to C.
    prompt: CString,
    /// Reference image byte buffers pointed into by `raw_refs`.
    _references: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors whose address stays stable across moves.
    raw_refs: Box<[RawImageInput]>,
    /// An edit's mask bytes, pointed into by `raw_mask`.
    _mask: Option<Vec<u8>>,
    /// The mask's C descriptor, with null data for no mask.
    raw_mask: RawImageInput,
    /// Receives the calls' partial images, boxed again so that C holds a
    /// thin pointer to it; None when the calls ask for none.
    partial_receiver: Option<Box<PartialImageReceiver>>,
}

impl ImageInputs {
    /// Packages `prompt`, `references`, an edit's `mask` and the receiver of
    /// partial images into stable memory for C FFI.
    pub fn new(
        prompt: &str,
        references: Vec<Vec<u8>>,
        mask: Option<Vec<u8>>,
        partial_receiver: Option<PartialImageReceiver>,
    ) -> ImageInputs {
        let raw_refs: Vec<RawImageInput> = references
            .iter()
            .map(|bytes| RawImageInput {
                data: bytes.as_ptr(),
                len: bytes.len(),
            })
            .collect();
        let raw_mask = RawImageInput {
            data: mask.as_ref().map_or(ptr::null(), |bytes| bytes.as_ptr()),
            len: mask.as_ref().map_or(0, Vec::len),
        };
        ImageInputs {
            prompt: c_string(prompt),
            _references: references,
            raw_refs: raw_refs.into_boxed_slice(),
            _mask: mask,
            raw_mask,
            partial_receiver: partial_receiver.map(Box::new),
        }
    }
}

/// Input and output limits of a video generation model (eremite_video_limits).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VideoLimits {
    /// Maximum prompt tokens retained before encoding.
    pub max_prompt_tokens: c_int,
    /// Spatial multiple in pixels required for width and height.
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
    /// Active checkpoint task variant (EREMITE_VIDEO_VARIANT_*).
    pub variant: c_int,
    /// Required guidance scale for CFG-free checkpoints.
    pub guidance_scale: f64,
    /// Default video flow-matching shift factor configured on the model.
    pub default_shift_video: f64,
    /// Default audio flow-matching shift factor configured on the model.
    pub default_shift_audio: f64,
}

impl VideoLimits {
    /// Returns the active checkpoint task variant.
    pub fn task_variant(&self) -> VideoVariant {
        VideoVariant::from_raw(self.variant)
    }
}

/// Running stage of a video generation call (EREMITE_VIDEO_STAGE_*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoStage {
    /// No video call is running.
    None = 0,
    /// The prompt encoder runs over text and reference media tokens.
    Prefill = 1,
    /// Conditioning VAEs, DiT denoiser, Video/Audio VAEs and MP4 muxer run.
    Generating = 2,
}

impl VideoStage {
    /// Converts a raw C stage code from `Stats::video_stage`.
    pub fn from_raw(raw: c_int) -> VideoStage {
        match raw {
            1 => VideoStage::Prefill,
            2 => VideoStage::Generating,
            _ => VideoStage::None,
        }
    }
}

/// Output MP4 bytes, actual geometry and per-stage timings from one video call.
#[derive(Clone, Debug)]
pub struct VideoCallOutput {
    /// Encoded H.264/AAC MP4 bytes.
    pub bytes: Vec<u8>,
    /// Actual generated video width in pixels.
    pub width: i32,
    /// Actual generated video height in pixels.
    pub height: i32,
    /// Actual generated video frame count.
    pub frames: i32,
    /// Actual generated video frame rate in frames per second.
    pub fps: i32,
    /// Encoded prompt tokens processed by the text encoder, including
    /// reference media tokens.
    pub prompt_tokens: usize,
    /// Seconds spent in the prompt encoder stage.
    pub prefill_seconds: f64,
    /// Seconds spent denoising, VAE decoding and MP4 muxing.
    pub video_seconds: f64,
}

/// Scalar parameters of one audio-video generation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoCallParams {
    /// Requested output width in pixels; 0 adapts or uses the default.
    pub width: i32,
    /// Requested output height in pixels; 0 adapts or uses the default.
    pub height: i32,
    /// Requested duration in whole seconds; 0 uses frames or the default.
    pub seconds: i32,
    /// Requested frame count; 0 uses seconds or the default.
    pub frames: i32,
    /// Requested denoising step count; 0 uses the model's default.
    pub steps: i32,
    /// Video flow-matching shift override; 0.0 uses the model's default.
    pub shift_video: f64,
    /// Audio flow-matching shift override; 0.0 uses the model's default.
    pub shift_audio: f64,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// True in REF2VA to size reference images to a 2048 short edge.
    pub ref_image_max: bool,
}

/// Error returned when a video generation call fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoError {
    /// Human-readable error message from the engine.
    pub message: String,
    /// True when the client supplied invalid inputs (HTTP 400); false for
    /// runtime, memory or cancellation errors.
    pub invalid_input: bool,
}

/// Owned prompt C string and encoded conditioning media kept alive across an
/// asynchronous video stream call.
pub struct VideoInputs {
    /// NUL-terminated UTF-8 prompt passed to C.
    prompt: CString,
    /// Optional FL2VA first keyframe bytes pointed into by `raw_first_frame`.
    _first_frame: Option<Vec<u8>>,
    /// C descriptor for `first_frame`.
    raw_first_frame: RawVideoMediaInput,
    /// Optional FL2VA last keyframe bytes pointed into by `raw_last_frame`.
    _last_frame: Option<Vec<u8>>,
    /// C descriptor for `last_frame`.
    raw_last_frame: RawVideoMediaInput,
    /// REF2VA reference image buffers pointed into by `raw_ref_images`.
    _ref_images: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors for `ref_images`.
    raw_ref_images: Box<[RawVideoMediaInput]>,
    /// REF2VA reference video buffers pointed into by `raw_ref_videos`.
    _ref_videos: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors for `ref_videos`.
    raw_ref_videos: Box<[RawVideoMediaInput]>,
    /// Optional explicit soundtracks paired with `ref_videos`.
    _ref_video_audios: Vec<Option<Vec<u8>>>,
    /// Heap-allocated C descriptors for `ref_video_audios`.
    raw_ref_video_audios: Box<[RawVideoMediaInput]>,
    /// REF2VA standalone reference audio buffers pointed into by
    /// `raw_ref_audios`.
    _ref_audios: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors for `ref_audios`.
    raw_ref_audios: Box<[RawVideoMediaInput]>,
}

/// Builds a C media descriptor for an optional owned byte vector.
fn media_input_from_opt(bytes: &Option<Vec<u8>>) -> RawVideoMediaInput {
    RawVideoMediaInput {
        data: bytes.as_ref().map_or(ptr::null(), |b| b.as_ptr()),
        len: bytes.as_ref().map_or(0, Vec::len),
    }
}

/// Builds a boxed slice of C media descriptors from owned byte vectors.
fn media_inputs_from_vec(items: &[Vec<u8>]) -> Box<[RawVideoMediaInput]> {
    items
        .iter()
        .map(|b| RawVideoMediaInput {
            data: b.as_ptr(),
            len: b.len(),
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

impl VideoInputs {
    /// Packages prompt and conditioning media into stable heap memory for C FFI.
    pub fn new(
        prompt: &str,
        first_frame: Option<Vec<u8>>,
        last_frame: Option<Vec<u8>>,
        ref_images: Vec<Vec<u8>>,
        ref_videos: Vec<Vec<u8>>,
        mut ref_video_audios: Vec<Option<Vec<u8>>>,
        ref_audios: Vec<Vec<u8>>,
    ) -> VideoInputs {
        ref_video_audios.resize(ref_videos.len(), None);
        let raw_first_frame = media_input_from_opt(&first_frame);
        let raw_last_frame = media_input_from_opt(&last_frame);
        let raw_ref_images = media_inputs_from_vec(&ref_images);
        let raw_ref_videos = media_inputs_from_vec(&ref_videos);
        let raw_ref_video_audios = ref_video_audios
            .iter()
            .map(media_input_from_opt)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let raw_ref_audios = media_inputs_from_vec(&ref_audios);
        VideoInputs {
            prompt: c_string(prompt),
            _first_frame: first_frame,
            raw_first_frame,
            _last_frame: last_frame,
            raw_last_frame,
            _ref_images: ref_images,
            raw_ref_images,
            _ref_videos: ref_videos,
            raw_ref_videos,
            _ref_video_audios: ref_video_audios,
            raw_ref_video_audios,
            _ref_audios: ref_audios,
            raw_ref_audios,
        }
    }
}

/// One model's calls, one after another, on their own stack and working
/// buffers (eremite_stream). The calls of several streams run at the same
/// time. A posted call runs when run_streams advances its stream. What the
/// call was given must stay valid until it finishes.
pub struct Stream(*mut RawStream);

impl Stream {
    /// Makes a stream for `model`'s calls.
    pub fn new(model: &Model) -> Stream {
        Stream(unsafe { eremite_stream_new(model.raw) })
    }

    /// Posts the prefill of a prompt's `tokens` from position `from` on, in
    /// `s`. Without `replay`, `s` holds every position before `from`. With
    /// it, `s` holds only the rows that Model::state_copy copies, and the
    /// prefill computes the rest again. With `capture`, the prefill also takes
    /// a snapshot at that position, from `from` on and before the prompt's
    /// end. `media` gives the encoded media of the prompt's images.
    pub fn prefill(
        &self,
        s: StateHandle,
        tokens: &[i32],
        from: usize,
        replay: bool,
        capture: Option<usize>,
        media: Option<&Media>,
    ) {
        unsafe {
            eremite_stream_prefill(
                self.0,
                s.0.as_ptr(),
                tokens.as_ptr(),
                tokens.len() as c_int,
                from as c_int,
                replay.into(),
                capture.map_or(-1, |p| p as c_int),
                media.map_or(ptr::null(), |media| media.0),
            )
        }
    }

    /// Posts one decoding call: for each state, its token at its position.
    pub fn decode_rows(&self, states: &[StateHandle], tokens: &[i32], pos: &[i32]) {
        assert!(
            tokens.len() == states.len() && pos.len() == states.len(),
            "a decoding call has a token and a position for each state"
        );
        // The engine copies the handles and writes none of them.
        let handles = states.as_ptr().cast::<*mut RawState>().cast_mut();
        unsafe {
            eremite_stream_decode_rows(
                self.0,
                handles,
                tokens.as_ptr(),
                pos.as_ptr(),
                states.len() as c_int,
            )
        }
    }

    /// Posts one verify call in `s`: the token `rows[0]` at `pos` and its
    /// drafts in the other rows, decoded together and sampled with
    /// `sampler`. Without `proposed`, the model's draft head fills the other
    /// rows; with it, they hold the caller's proposals.
    pub fn verify(
        &self,
        s: StateHandle,
        rows: &mut [i32],
        proposed: bool,
        pos: usize,
        sampler: &mut Sampler,
    ) {
        unsafe {
            eremite_stream_verify(
                self.0,
                s.0.as_ptr(),
                rows.as_mut_ptr(),
                rows.len() as c_int - 1,
                proposed.into(),
                pos as c_int,
                sampler.0,
            )
        }
    }

    /// Posts one pass of a decision model: `tokens`, a state's first
    /// `state_tokens` tokens and questions after it that end at
    /// `question_ends`. The pass reads the logit of token `ids[i]` at row
    /// `rows[i]` for each i. `media` gives its encoded images, whose spans
    /// the tokens hold.
    pub fn decide(
        &self,
        tokens: &[i32],
        state_tokens: usize,
        question_ends: &[i32],
        rows: &[i32],
        ids: &[i32],
        media: Option<&Media>,
    ) {
        assert_eq!(rows.len(), ids.len(), "a pass reads one token at each row");
        unsafe {
            eremite_stream_decide(
                self.0,
                tokens.as_ptr(),
                tokens.len() as c_int,
                state_tokens as c_int,
                question_ends.as_ptr(),
                question_ends.len() as c_int,
                rows.as_ptr(),
                ids.as_ptr(),
                ids.len() as c_int,
                media.map_or(ptr::null(), |media| media.0),
            )
        }
    }

    /// Returns a copy of the finished decision pass's `count` logits, or None
    /// when the pass did not fit in memory.
    pub fn copy_decision_logits(&self, count: usize) -> Option<Vec<f32>> {
        let logits = self.logits()?;
        Some(unsafe { std::slice::from_raw_parts(logits.0.as_ptr(), count) }.to_vec())
    }

    /// Posts one image generation or editing call on this stream. `inputs`
    /// must remain alive until the call finishes.
    pub fn generate_image(&self, inputs: &ImageInputs, params: ImageCallParams) {
        let req = RawImageRequest {
            prompt: inputs.prompt.as_ptr(),
            width: params.width as c_int,
            height: params.height as c_int,
            min_generation_area: params.min_generation_area as c_int,
            format: params.format as c_int,
            quality: params.quality as c_int,
            background: params.background as c_int,
            seed: params.seed,
            refs: if inputs.raw_refs.is_empty() {
                ptr::null()
            } else {
                inputs.raw_refs.as_ptr()
            },
            ref_count: inputs.raw_refs.len() as c_int,
            mask: inputs.raw_mask,
            partial_images: params.partial_images as c_int,
            on_partial_image: inputs
                .partial_receiver
                .is_some()
                .then_some(receive_partial_image as PartialImageFn),
            partial_image_context: inputs
                .partial_receiver
                .as_deref()
                .map_or(ptr::null_mut(), |receiver| {
                    receiver as *const PartialImageReceiver as *mut c_void
                }),
        };
        unsafe { eremite_stream_generate_image(self.0, &req) }
    }

    /// Requests cooperative cancellation of the call running on this stream at
    /// its next layer boundary.
    pub fn cancel(&self) {
        unsafe { eremite_stream_cancel(self.0) }
    }

    /// Takes the finished image call's encoded bytes and timings, or its error.
    pub fn take_image_result(&self) -> Result<ImageCallOutput, ImageError> {
        let mut raw = RawImageResult {
            data: ptr::null_mut(),
            len: 0,
            error: [0; IMAGE_ERROR_BYTES],
            invalid_input: 0,
            prompt_tokens: 0,
            prefill_seconds: 0.0,
            image_seconds: 0.0,
        };
        let ok = unsafe { eremite_stream_image_result(self.0, &mut raw) != 0 };
        let result = if ok && !raw.data.is_null() {
            let bytes = unsafe { std::slice::from_raw_parts(raw.data, raw.len) }.to_vec();
            Ok(ImageCallOutput {
                bytes,
                prompt_tokens: raw.prompt_tokens.max(0) as usize,
                prefill_seconds: raw.prefill_seconds.max(0.0),
                image_seconds: raw.image_seconds.max(0.0),
            })
        } else {
            let message = unsafe { std::ffi::CStr::from_ptr(raw.error.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            Err(ImageError {
                message: if message.is_empty() {
                    "image generation failed".into()
                } else {
                    message
                },
                invalid_input: raw.invalid_input != 0,
            })
        };
        unsafe { eremite_image_result_free(&mut raw) };
        result
    }

    /// Posts one audio-video generation call on this stream. `inputs` must
    /// remain alive until the call finishes.
    pub fn generate_video(&self, inputs: &VideoInputs, params: VideoCallParams) {
        let req = RawVideoRequest {
            prompt: inputs.prompt.as_ptr(),
            width: params.width as c_int,
            height: params.height as c_int,
            seconds: params.seconds as c_int,
            frames: params.frames as c_int,
            steps: params.steps as c_int,
            shift_video: params.shift_video,
            shift_audio: params.shift_audio,
            seed: params.seed,
            first_frame: inputs.raw_first_frame,
            last_frame: inputs.raw_last_frame,
            ref_images: if inputs.raw_ref_images.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_images.as_ptr()
            },
            ref_image_count: inputs.raw_ref_images.len() as c_int,
            ref_videos: if inputs.raw_ref_videos.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_videos.as_ptr()
            },
            ref_video_audios: if inputs.raw_ref_video_audios.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_video_audios.as_ptr()
            },
            ref_video_count: inputs.raw_ref_videos.len() as c_int,
            ref_audios: if inputs.raw_ref_audios.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_audios.as_ptr()
            },
            ref_audio_count: inputs.raw_ref_audios.len() as c_int,
            ref_image_max: params.ref_image_max.into(),
        };
        unsafe { eremite_stream_generate_video(self.0, &req) }
    }

    /// Takes the finished video call's encoded MP4 bytes and timings, or its
    /// error.
    pub fn take_video_result(&self) -> Result<VideoCallOutput, VideoError> {
        let mut raw = RawVideoResult {
            data: ptr::null_mut(),
            len: 0,
            width: 0,
            height: 0,
            frames: 0,
            fps: 0,
            error: [0; VIDEO_ERROR_BYTES],
            invalid_input: 0,
            prompt_tokens: 0,
            prefill_seconds: 0.0,
            video_seconds: 0.0,
        };
        let ok = unsafe { eremite_stream_video_result(self.0, &mut raw) != 0 };
        let result = if ok && !raw.data.is_null() {
            let bytes = unsafe { std::slice::from_raw_parts(raw.data, raw.len) }.to_vec();
            Ok(VideoCallOutput {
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
            let message = unsafe { std::ffi::CStr::from_ptr(raw.error.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            Err(VideoError {
                message: if message.is_empty() {
                    "video generation failed".into()
                } else {
                    message
                },
                invalid_input: raw.invalid_input != 0,
            })
        };
        unsafe { eremite_video_result_free(&mut raw) };
        result
    }

    /// Returns the finished verify call's next token, and how many of its
    /// drafts it kept.
    pub fn next_token(&self) -> (i32, usize) {
        let mut accepted = 0;
        let token = unsafe { eremite_stream_next_token(self.0, &mut accepted) };
        (token, accepted.max(0) as usize)
    }

    /// Returns the finished call's logits, or None when the call did not fit
    /// in memory.
    pub fn logits(&self) -> Option<Logits> {
        let lg = unsafe { eremite_stream_logits(self.0) };
        NonNull::new(lg.cast_mut()).map(Logits)
    }

    /// Returns the snapshot that the finished prefill captured, if it took
    /// one.
    pub fn captured_snapshot(&self) -> Option<SnapshotHandle> {
        NonNull::new(unsafe { eremite_stream_captured_snapshot(self.0) }).map(SnapshotHandle)
    }

    /// Returns what the finished prefill ran.
    pub fn prefill_info(&self) -> PrefillInfo {
        let mut info = PrefillInfo::default();
        unsafe { eremite_stream_prefill_info(self.0, &mut info) };
        info
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { eremite_stream_free(self.0) }
    }
}

/// Advances the streams until a call finishes, and returns that stream's
/// index. Returns None when no stream has a call posted, and when wake asks
/// it to return.
pub fn run_streams(streams: &[&Stream]) -> Option<usize> {
    let raw: Vec<*mut RawStream> = streams.iter().map(|x| x.0).collect();
    let i = unsafe { eremite_run_streams(raw.as_ptr(), raw.len() as c_int) };
    (i >= 0).then_some(i as usize)
}

#[cfg(test)]
pub(crate) use tests::TestDir;

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder for one test. It is removed when the test ends.
    pub(crate) struct TestDir(
        /// The path owned by this test.
        pub(crate) std::path::PathBuf,
    );

    impl TestDir {
        /// Makes an empty folder named after `name` and the process.
        pub(crate) fn new(name: &str) -> TestDir {
            let dir =
                std::env::temp_dir().join(format!("eremite-engine-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            TestDir(dir)
        }

        /// Returns the folder's path as text.
        fn path(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_checkpoint_s_family_comes_from_its_model_type() {
        let dir = TestDir::new("family");
        let config = dir.0.join("config.json");
        let error = Architecture::of(dir.path()).unwrap_err();
        assert!(error.starts_with("cannot read"), "{error}");
        std::fs::write(&config, r#"{"model_type": "deepseek_v41"}"#).unwrap();
        assert_eq!(Architecture::of(dir.path()), Ok(Architecture::DeepSeek));
        for kind in ["inkling2_loop", "inkling2_loop_text"] {
            std::fs::write(&config, format!(r#"{{"model_type": "{kind}"}}"#)).unwrap();
            assert_eq!(Architecture::of(dir.path()), Ok(Architecture::Inkling2));
        }
        std::fs::write(&config, r#"{"model_type": "nemo_speechlm"}"#).unwrap();
        assert_eq!(
            Architecture::of(dir.path()),
            Ok(Architecture::NemotronTranscribe)
        );
        std::fs::write(
            &config,
            r#"{"model_type": "lfm3_vl", "d1_attention": "set"}"#,
        )
        .unwrap();
        assert_eq!(Architecture::of(dir.path()), Ok(Architecture::D1));
        std::fs::write(&config, r#"{"model_type": "lfm3_vl"}"#).unwrap();
        assert!(
            Architecture::of(dir.path()).is_err(),
            "an LFM3-VL checkpoint without d1's layout"
        );
        std::fs::write(&config, r#"{"model_type": "llama"}"#).unwrap();
        let error = Architecture::of(dir.path()).unwrap_err();
        assert!(
            error.ends_with("model_type llama is not one this server runs"),
            "{error}"
        );
        std::fs::write(&config, "{}").unwrap();
        let error = Architecture::of(dir.path()).unwrap_err();
        assert!(error.ends_with("no model_type"), "{error}");
        std::fs::write(&config, "{").unwrap();
        assert!(Architecture::of(dir.path()).is_err(), "not JSON");
        std::fs::remove_file(&config).unwrap();
        let index = dir.0.join("model_index.json");
        std::fs::write(&index, r#"{"_class_name": "MiniMaxH3ImagePipeline"}"#).unwrap();
        assert_eq!(
            Architecture::of(dir.path()),
            Ok(Architecture::MinimaxH3Image)
        );
        for class in ["MiniMaxH3ModularPipeline", "MiniMaxH3Pipeline"] {
            std::fs::write(&index, format!(r#"{{"_class_name": "{class}"}}"#)).unwrap();
            assert_eq!(
                Architecture::of(dir.path()),
                Ok(Architecture::MinimaxH3Video)
            );
        }
    }

    #[test]
    fn a_video_model_requires_paths_and_rejects_drafts_lookup_and_wrong_family() {
        let mut options = Options::default();
        assert!(options.configure(Architecture::MinimaxH3Video).is_err());
        let h3 = options.minimax_h3_mut().unwrap();
        h3.text_encoder = Some("/m/te.safetensors".into());
        h3.dit = Some("/m/dit.safetensors".into());
        h3.vae = Some("/m/vvae.safetensors".into());
        assert!(
            options.configure(Architecture::MinimaxH3Video).is_err(),
            "audio_vae is required"
        );
        options.minimax_h3_mut().unwrap().audio_vae = Some("/m/avae.safetensors".into());
        options.minimax_h3_mut().unwrap().lora = Some("/m/lora.safetensors".into());
        options.minimax_h3_mut().unwrap().steps = Some(4);
        options.minimax_h3_mut().unwrap().variant = Some(VideoVariant::Ref2va);
        options.configure(Architecture::MinimaxH3Video).unwrap();

        assert!(
            options
                .clone()
                .configure(Architecture::MinimaxH3Image)
                .is_err(),
            "video-only fields must not apply to image models"
        );
        assert!(options.clone().configure(Architecture::DeepSeek).is_err());
        assert!(options.clone().configure(Architecture::D1).is_err());
        for change in [
            |o: &mut Options| o.draft = 1,
            |o: &mut Options| o.lookup = 3,
        ] {
            let mut bad = options.clone();
            change(&mut bad);
            assert!(bad.configure(Architecture::MinimaxH3Video).is_err());
        }
    }

    #[test]
    fn an_image_model_requires_paths_and_rejects_drafts_lookup_and_deepseek_settings() {
        let mut options = Options::default();
        assert!(options.configure(Architecture::MinimaxH3Image).is_err());
        let h3 = options.minimax_h3_mut().unwrap();
        h3.text_encoder = Some("/m/te.safetensors".into());
        h3.dit = Some("/m/dit.safetensors".into());
        h3.vae = Some("/m/vae.safetensors".into());
        options.configure(Architecture::MinimaxH3Image).unwrap();
        assert!(options.minimax_h3().is_some());
        assert!(options.deepseek().is_none());

        for change in [
            |o: &mut Options| o.draft = 1,
            |o: &mut Options| o.lookup = 3,
        ] {
            let mut bad = options.clone();
            change(&mut bad);
            assert!(bad.configure(Architecture::MinimaxH3Image).is_err());
        }
        let mut wrong_family = options.clone();
        assert!(wrong_family.configure(Architecture::DeepSeek).is_err());
        assert!(wrong_family.configure(Architecture::D1).is_err());
    }

    #[test]
    fn a_decision_model_takes_no_drafts_lookup_or_deepseek_settings() {
        let mut options = Options::default();
        options.configure(Architecture::D1).unwrap();
        assert_eq!(options.backend, BackendOptions::Unspecified);
        for change in [
            |o: &mut Options| o.draft = 1,
            |o: &mut Options| o.lookup = 3,
            |o: &mut Options| o.deepseek_mut().unwrap().ced = 512,
        ] {
            let mut options = Options::default();
            change(&mut options);
            assert!(options.configure(Architecture::D1).is_err(), "{options:?}");
        }
    }

    #[test]
    fn inkling2_allows_drafts_and_lookup_and_rejects_other_family_settings() {
        let mut options = Options {
            draft: 7,
            lookup: 15,
            ..Default::default()
        };
        options.configure(Architecture::Inkling2).unwrap();
        assert_eq!(
            options.backend,
            BackendOptions::Inkling2(Inkling2Options::default())
        );

        let mut fp8 = Options::default();
        fp8.inkling2_mut().unwrap().fp8_kv = true;
        fp8.configure(Architecture::Inkling2).unwrap();
        assert_eq!(fp8.inkling2().map(|ik| ik.fp8_kv), Some(true));
        for arch in [
            Architecture::DeepSeek,
            Architecture::D1,
            Architecture::MinimaxH3Image,
            Architecture::MinimaxH3Video,
            Architecture::NemotronTranscribe,
        ] {
            assert!(fp8.clone().configure(arch).is_err(), "{arch:?}");
        }
        assert!(fp8.deepseek_mut().is_err());
        assert!(fp8.minimax_h3_mut().is_err());

        let mut ds = Options::default();
        ds.deepseek_mut().unwrap().ced = 512;
        assert!(ds.inkling2_mut().is_err());
        assert!(ds.configure(Architecture::Inkling2).is_err());

        let mut h3 = Options::default();
        h3.minimax_h3_mut().unwrap().dit = Some("/m/dit.safetensors".into());
        assert!(h3.inkling2_mut().is_err());
        assert!(h3.configure(Architecture::Inkling2).is_err());
    }

    #[test]
    fn nemotron_transcribe_rejects_other_family_settings() {
        let mut options = Options {
            ctx: 65_536,
            memory_gb: 5.0,
            ..Default::default()
        };
        options.configure(Architecture::NemotronTranscribe).unwrap();
        assert_eq!(options.backend, BackendOptions::Unspecified);

        let mut ds = Options::default();
        ds.deepseek_mut().unwrap().ced = 512;
        assert!(ds.configure(Architecture::NemotronTranscribe).is_err());

        let mut h3 = Options::default();
        h3.minimax_h3_mut().unwrap().dit = Some("/m/dit.safetensors".into());
        assert!(h3.configure(Architecture::NemotronTranscribe).is_err());
    }

    #[test]
    fn deepseek_settings_are_kept_when_the_family_is_deepseek() {
        let mut options = Options::default();
        assert_eq!(options.deepseek(), None, "no family's settings yet");
        options.deepseek_mut().unwrap().ced = 512;
        options.configure(Architecture::DeepSeek).unwrap();
        assert_eq!(options.deepseek().map(|d| d.ced), Some(512));
        let mut unset = Options::default();
        unset.configure(Architecture::DeepSeek).unwrap();
        assert_eq!(unset.deepseek(), Some(&DeepSeekOptions::default()));
    }

    /// Writes a safetensors file `name` in `dir`: its header's length, the
    /// header `header`, then `data_bytes` bytes of data.
    fn write_safetensors(dir: &TestDir, name: &str, header: &str, data_bytes: usize) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + data_bytes, 0);
        std::fs::write(dir.0.join(name), bytes).unwrap();
    }

    #[test]
    fn every_weight_must_lie_inside_its_file() {
        let dir = TestDir::new("weights");
        let error = validate_weight_files(dir.path()).unwrap_err();
        assert!(
            error.contains("model.safetensors is unavailable"),
            "{error}"
        );
        let header = r#"{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}"#;
        write_safetensors(&dir, "model.safetensors", header, 8);
        assert_eq!(validate_weight_files(dir.path()), Ok(()));
        write_safetensors(&dir, "model.safetensors", header, 4);
        let error = validate_weight_files(dir.path()).unwrap_err();
        assert_eq!(error, "weight w extends past model.safetensors");
        std::fs::write(dir.0.join("model.safetensors"), 1u64.to_le_bytes()).unwrap();
        let error = validate_weight_files(dir.path()).unwrap_err();
        assert_eq!(error, "invalid weight header in model.safetensors");
        // With an index, each shard holds the weights the index names.
        write_safetensors(&dir, "part.safetensors", header, 8);
        let index = r#"{"weight_map": {"w": "part.safetensors", "v": "part.safetensors"}}"#;
        std::fs::write(dir.0.join("model.safetensors.index.json"), index).unwrap();
        let error = validate_weight_files(dir.path()).unwrap_err();
        assert_eq!(error, "missing weight v in part.safetensors");
        let index = r#"{"weight_map": {"w": "part.safetensors"}}"#;
        std::fs::write(dir.0.join("model.safetensors.index.json"), index).unwrap();
        assert_eq!(validate_weight_files(dir.path()), Ok(()));
    }

    /// The test reads the tokenizer of the checkpoint that EREMITE_CHECKPOINT
    /// names. Without it, the test returns at once without checking.
    #[test]
    fn the_stream_processor_reads_tokens_as_their_bytes() {
        let Ok(dir) = std::env::var("EREMITE_CHECKPOINT") else {
            return;
        };
        let tokenizer = Tokenizer::open(&dir, Some("<｜deepseek_image｜>"));
        let image = tokenizer.find_added_token("<｜deepseek_image｜>").unwrap();
        let mut ids: Vec<u32> = tokenizer
            .tokenize("Hello")
            .iter()
            .map(|&t| t as u32)
            .collect();
        ids.push(image as u32);
        assert!(tokenizer.is_special_token(image as u32));
        assert_eq!(tokenizer.decode_ids(&ids, true), Ok("Hello".into()));
        assert_eq!(
            tokenizer.decode_ids(&ids, false),
            Ok("Hello<｜deepseek_image｜>".into())
        );
        assert_eq!(
            tokenizer.count_tokens("Hello, world"),
            Some(tokenizer.tokenize("Hello, world").len())
        );
    }

    #[test]
    fn a_lookup_proposes_what_followed_the_last_tokens_before() {
        // A match needs the last 12 tokens.
        let repeated: Vec<i32> = (1..=12).collect();
        let mut lookup = Lookup::new(32).expect("a lookup for 32 tokens");
        assert!(lookup.append(&repeated));
        assert!(lookup.append(&[100, 101, 102]));
        let mut drafts = [0; 4];
        assert_eq!(lookup.propose(3, &mut drafts), 0, "no earlier match yet");
        assert!(lookup.append(&repeated));
        let count = lookup.propose(3, &mut drafts);
        assert_eq!(&drafts[..count], &[100, 101, 102], "what followed 1 to 12");
        lookup.record_verification(count, 2);
        assert!(!lookup.append(&[1; 6]), "33 tokens do not fit");
    }

    #[test]
    fn the_draft_choice_stays_within_its_most() {
        let mut choice = DraftChoice::new();
        for most in 0..4 {
            assert!(choice.next_count(most) <= most);
        }
        for _ in 0..8 {
            choice.record_pass(2, 2, 0.05);
        }
        assert!(choice.next_count(2) <= 2);
    }

    #[test]
    fn a_model_stays_on_its_thread() {
        // Resolves to the first impl unless T is Send; then both impls apply
        // and the call is ambiguous, which fails to compile.
        trait NotSend<Marker> {
            fn check() {}
        }
        impl<T: ?Sized> NotSend<()> for T {}
        struct SendMarker;
        impl<T: ?Sized + Send> NotSend<SendMarker> for T {}
        let _ = <Model as NotSend<_>>::check;

        // The same for Sync.
        trait NotSync<Marker> {
            fn check() {}
        }
        impl<T: ?Sized> NotSync<()> for T {}
        struct SyncMarker;
        impl<T: ?Sized + Sync> NotSync<SyncMarker> for T {}
        let _ = <Model as NotSync<_>>::check;
    }
}
