//! MiniMax-H3 DiT: a 50-layer INT8-ConvRot single-stream transformer with a 2-layer
//! BF16 token refiner, pruned curve-form AdaLN, and partial 3D split-half RoPE.
//!
//! Supports both MiniMax-H3-Image (6-step PDD head bank) and MiniMax-H3 Video
//! `FL2VA`/`REF2VA` (joint video and stereo audio streams with optional runtime
//! BF16 LoRA adapters).

use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;

use crate::base::{die_msg, monotonic_seconds};
use crate::engine::safetensors::{
    Tensor, TensorIndex, tensor_index_close, tensor_index_metadata, tensor_index_open_file,
};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_add_vector,
    weight_group_free, weight_group_load, weight_group_new, weight_group_required_bytes,
    weight_group_resident_bytes, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_run_kernel, gpu_select_kernel, gpu_try_alloc_required,
};
use crate::memory::{
    MemoryAccount, MemoryKind, MemorySlot, memory_pin, memory_slot_init, memory_slot_remove,
    memory_touch,
};

use super::lora::{
    MinimaxH3Lora, MinimaxH3LoraBlock, MinimaxH3LoraTarget, minimax_h3_lora_apply,
    minimax_h3_lora_apply_at, minimax_h3_lora_dit_block, minimax_h3_lora_load,
    minimax_h3_lora_refiner_block, minimax_h3_lora_weights, minimax_h3_lora_workspace_bytes,
};
use super::quant::{
    MINIMAX_H3_POS_AXES, MINIMAX_H3_QKV_PARTS, MINIMAX_H3_VEC4_WIDTH, MinimaxH3RunHooks,
    c_alloc_zeroed, get_tensor, has_tensor, minimax_h3_fill_gaussian, minimax_h3_gpu_wait,
    minimax_h3_gpu_wait_hooks, minimax_h3_hooks_contended, minimax_h3_hooks_turn_budget,
    minimax_h3_read_tensor_bytes, minimax_h3_should_stop, minimax_h3_yield_hooks, to_weight_tensor,
    vec_zeroed,
};
use super::text_encoder::MINIMAX_H3_TEXT_DIM;

use super::audio_vae::{
    MINIMAX_H3_AUDIO_LATENT_CHANNELS, MINIMAX_H3_AUDIO_LATENT_RATE,
    MINIMAX_H3_AUDIO_STEREO_CHANNELS,
};
use super::image_vae::MINIMAX_H3_VAE_LATENT_CHANNELS;

/// Maximum number of PDD sampling steps supported by the head bank.
pub const MINIMAX_H3_DIT_MAX_PDD_STEPS: c_int = 16;

/// Native video frame rate in frames per second (`FPS = 24`).
pub const MINIMAX_H3_VIDEO_FPS: c_int = 24;

/// Default video flow-matching sigma shift factor (`12.0`).
pub const MINIMAX_H3_VIDEO_SIGMA_SHIFT: c_double = 12.0;

/// Default audio flow-matching sigma shift factor (`3.0`).
pub const MINIMAX_H3_AUDIO_SIGMA_SHIFT: c_double = 3.0;

/// Default base-model denoising step count when no request or model override is set.
pub const MINIMAX_H3_VIDEO_DEFAULT_STEPS: c_int = 20;

/// Residual stream hidden width (`hidden_size = 5376`).
const DIT_DIM: c_int = 5376;

/// Number of INT8-ConvRot DiT transformer blocks (`num_layers = 50`).
const DIT_LAYERS: c_int = 50;

/// Number of BF16 token refiner transformer blocks (`token_refiner_num_layers = 2`).
const DIT_REFINER_LAYERS: c_int = 2;

/// Number of attention heads per DiT and refiner block (`num_attention_heads = 56`).
const DIT_HEADS: c_int = 56;

/// Width of each attention head (`attention_head_dim = 128`).
const DIT_HEAD_DIM: c_int = 128;

/// Inner attention projection width (`56 * 128 = 7168`).
const DIT_INNER: c_int = DIT_HEADS * DIT_HEAD_DIM;

/// Fused QKV projection output width (`3 * 7168 = 21504`).
const DIT_QKV_WIDTH: c_int = MINIMAX_H3_QKV_PARTS * DIT_INNER;

/// SwiGLU feed-forward hidden width (`ffn_hidden_size = 14336`).
const DIT_FFN_DIM: c_int = 14_336;

/// Fused SwiGLU gate-and-value projection width (`2 * 14336 = 28672`).
const DIT_FC1_WIDTH: c_int = 2 * DIT_FFN_DIM;

/// Spatial side length of one DiT latent patch (`patch_size = [1, 2, 2]`).
const DIT_PATCH_SIDE: c_int = 2;

/// Latent cells inside one square spatial patch (`2 * 2 = 4`).
const DIT_PATCH_AREA: c_int = DIT_PATCH_SIDE * DIT_PATCH_SIDE;

/// Flattened FP32 width of one video latent patch (`24 * 4 = 96`).
const DIT_PATCH_DIM: c_int = MINIMAX_H3_VAE_LATENT_CHANNELS * DIT_PATCH_AREA;

/// Per-axis 3D MM-RoPE inverse frequency count (`rope_inv_freq_len = 16`).
const DIT_ROPE_FREQS: c_int = 16;

/// Number of entries in the curve-form AdaLN timestep lookup table (`1025`).
const DIT_ADALN_GRID: c_int = 1025;

/// Low-rank basis width of the pruned curve-form AdaLN projection (`8`).
const DIT_ADALN_RANK: c_int = 8;

/// Number of modality slices per AdaLN timestep row (visual, text, audio).
const DIT_ADALN_MODALITIES: c_int = 3;

/// Number of modulation vectors per modality slice (`shift/scale/gate` for MSA and MLP).
const DIT_ADALN_CHUNKS: c_int = 6;

/// Scalar width of one modality's AdaLN modulation slice (`6 * 5376 = 32256`).
const DIT_ADALN_STRIDE: c_int = DIT_ADALN_CHUNKS * DIT_DIM;

/// Total output width of one block's AdaLN linear per timestep (`3 * 32256 = 96768`).
const DIT_ADALN_OUT: c_int = DIT_ADALN_MODALITIES * DIT_ADALN_STRIDE;

/// Output width of the final layer's AdaLN linear per timestep (`2 * 5376 = 10752`).
const DIT_FINAL_ADALN_OUT: c_int = 2 * DIT_DIM;

/// Default PDD step count when checkpoint metadata omits one.
const DEFAULT_PDD_STEPS: c_int = 6;

/// Default 6-step PDD decreasing sigma schedule when metadata omits one.
const DEFAULT_PDD_SIGMAS: [f64; (DEFAULT_PDD_STEPS + 1) as usize] = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
];

/// RMSNorm epsilon shared across block, QK, and final normalizations (`1e-5`).
const DIT_NORM_EPS: f32 = 1e-5;

/// Spatial RoPE coordinate scale over area-normalized patch grids (`32.0`).
const DIT_ROPE_SPATIAL_SCALE: f64 = 32.0;

/// Half-unit offset centering normalized spatial coordinates within a unit span (`0.5`).
const CELL_CENTER: f64 = 0.5;

/// Noise-augmentation timestep pinned on visual conditioning rows (`0.999`).
const DIT_VISUAL_COND_TIMESTEP: f64 = 0.999;

/// Noise-augmentation timestep pinned on audio conditioning rows (`1.0`).
const DIT_AUDIO_COND_TIMESTEP: f64 = 1.0;

/// Pixel frame stride per 5-latent video VAE chunk (`17`).
const VIDEO_FRAME_GRID_STEP: c_int = 17;

/// Minimum pixel frame count on the `17k + 5` video grid (`5`).
const VIDEO_FRAME_GRID_BASE: c_int = 5;

/// Latent temporal step per 17-frame video VAE chunk (`5`).
const VIDEO_LATENT_GRID_STEP: c_int = 5;

/// Minimum video latent temporal length on the `5k + 2` grid (`2`).
const VIDEO_LATENT_GRID_BASE: c_int = 2;

/// Period of per-latent pixel frame spans (`1 + 4 + 4 + 4 + 4 = 17`).
const VIDEO_TOKEN_CYCLE: usize = 5;

/// Pixel frames represented by each latent token inside one 5-token VAE cycle.
const FRAME_PER_TOKEN: [c_int; VIDEO_TOKEN_CYCLE] = [1, 4, 4, 4, 4];

/// Audio latent frames (40 Hz) per video pixel frame (24 fps): `40 / 24 = 5 / 3`.
const FRAME_RESCALE: f64 = 5.0 / 3.0;

/// Seed offset separating initial stereo audio noise from video noise (`1`).
const AUDIO_NOISE_SEED_OFFSET: u64 = 1;

/// AdaLN modality tag for visual tokens (`0`).
const TAG_VISUAL: u32 = 0;

/// AdaLN modality tag for text tokens (`1`).
const TAG_TEXT: u32 = 1;

/// AdaLN modality tag for audio tokens (`2`).
const TAG_AUDIO: u32 = 2;

/// Conditioning reference timestep row index in the 2-row image AdaLN table.
const DIT_REF_T_ROW: u32 = 1;

/// AdaLN timestep row slot for target video and text tokens (`t_v`).
const DIT_VID_T_ROW_VIDEO: u32 = 0;

/// AdaLN timestep row slot for target audio tokens (`t_a`).
const DIT_VID_T_ROW_AUDIO: u32 = 1;

/// AdaLN timestep row slot for visual conditioning tokens (`t_cv`).
const DIT_VID_T_ROW_COND_VIS: u32 = 2;

/// AdaLN timestep row slot for audio conditioning tokens (`t_ca`).
const DIT_VID_T_ROW_COND_AUD: u32 = 3;

/// Maximum AdaLN timestep rows evaluated per block for image sampling (`2`).
const DIT_IMAGE_MAX_T_ROWS: u32 = 2;

/// Maximum AdaLN timestep rows evaluated per block for joint audio-video sampling (`4`).
const DIT_VIDEO_MAX_T_ROWS: u32 = 4;

/// Offset of the MSA shift vector inside one modality's AdaLN slice.
const OFF_SHIFT_MSA: u32 = 0;

/// Offset of the MSA scale vector inside one modality's AdaLN slice.
const OFF_SCALE_MSA: u32 = DIT_DIM as u32;

/// Offset of the MSA gate vector inside one modality's AdaLN slice.
const OFF_GATE_MSA: u32 = 2 * DIT_DIM as u32;

/// Offset of the MLP shift vector inside one modality's AdaLN slice.
const OFF_SHIFT_MLP: u32 = 3 * DIT_DIM as u32;

/// Offset of the MLP scale vector inside one modality's AdaLN slice.
const OFF_SCALE_MLP: u32 = 4 * DIT_DIM as u32;

/// Offset of the MLP gate vector inside one modality's AdaLN slice.
const OFF_GATE_MLP: u32 = 5 * DIT_DIM as u32;

/// Row tile height for BF16 matmul, attention, and contended slicing (`64`).
const TILE_M: u32 = 64;

/// Row tile height for INT8-ConvRot quantization and matmul (`128`).
const TILE_M_I8: u32 = 128;

/// Output column tile width for BF16 and INT8 matmul (`64`).
const TILE_N: u32 = 64;

/// Threads per threadgroup for cooperative BF16/INT8 matmul and FlashAttention (`128`).
const MM_THREADS: u32 = 128;

/// Row tile height for tiled FP32 matmul (`64`).
const F32MM_TILE_M: u32 = 64;

/// Output column tile width for tiled FP32 matmul (`32`).
const F32MM_TILE_N: u32 = 32;

/// Threads per threadgroup for tiled FP32 matmul (`128`).
const F32MM_THREADS: u32 = 128;

/// Threads per threadgroup for ConvRot Hadamard quantization kernels (`256`).
const CONVROT_THREADS: u32 = 256;

/// Threads per threadgroup for RMSNorm and norm-modulation kernels (`256`).
const NORM_THREADS: u32 = 256;

/// Threads per threadgroup for `minimax_h3_dit_heads` (`64`).
const HEADS_THREADS: u32 = 64;

/// Threads per threadgroup for elementwise 1D kernels (`256`).
const ELEM_THREADS: u32 = 256;

/// Threads per threadgroup along X for 2D grid kernels (`32`).
const GRID2D_THREADS: u32 = 32;

/// Number of FP32 activation stream buffers sized `[seq_len, DIT_DIM]` (`h` and `norm`).
const STREAM_BUFFERS: u64 = 2;

/// Final-layer AdaLN timestep count for dual-stream audio-video sampling (`t_v` and `t_a`).
const VIDEO_FINAL_ADALN_T: u32 = 2;

/// One optional encoded reference image latent passed during image editing.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3RefLatent {
    /// Normalized channel-first FP32 latent `[24, h_lat, w_lat]`.
    pub latents: *const c_float,
    /// Reference latent height in VAE cells (`1/16` pixel height).
    pub h_lat: c_int,
    /// Reference latent width in VAE cells (`1/16` pixel width).
    pub w_lat: c_int,
}

impl Default for MinimaxH3RefLatent {
    fn default() -> Self {
        Self {
            latents: ptr::null(),
            h_lat: 0,
            w_lat: 0,
        }
    }
}

/// One `FL2VA` or guide conditioning anchor placed at a target video frame index.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3VideoKeyframe {
    /// Resolved 0-based pixel frame index along the target video timeline.
    pub frame_index: c_int,
    /// Optional normalized video latent `[24, t_lat, h_lat, w_lat]` matching target canvas.
    pub video_latents: *const c_float,
    /// Latent temporal length of `video_latents` (`1` for a still frame, or `5k + 2`).
    pub t_lat: c_int,
    /// Optional normalized audio latent `[32, 2, audio_t]`; null for video only.
    pub audio_latents: *const c_float,
    /// Audio latent temporal length in 40 Hz frames.
    pub audio_t: c_int,
}

impl Default for MinimaxH3VideoKeyframe {
    fn default() -> Self {
        Self {
            frame_index: 0,
            video_latents: ptr::null(),
            t_lat: 0,
            audio_latents: ptr::null(),
            audio_t: 0,
        }
    }
}

/// Modality kind of one `REF2VA` conditioning block packed ahead of the target.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MinimaxH3VideoRefKind {
    /// Single reference image latent `[24, 1, h_lat, w_lat]`.
    #[default]
    Image = 0,
    /// Standalone stereo reference audio latent `[32, 2, audio_t]`.
    Audio = 1,
    /// Silent reference video latent `[24, t_lat, h_lat, w_lat]`.
    Video = 2,
    /// Reference video latent paired with its synchronized stereo audio latent.
    VideoAudio = 3,
}

/// C-header enumerator alias for [`MinimaxH3VideoRefKind::Image`].
pub const MINIMAX_H3_VIDEO_REF_IMAGE: MinimaxH3VideoRefKind = MinimaxH3VideoRefKind::Image;

/// C-header enumerator alias for [`MinimaxH3VideoRefKind::Audio`].
pub const MINIMAX_H3_VIDEO_REF_AUDIO: MinimaxH3VideoRefKind = MinimaxH3VideoRefKind::Audio;

/// C-header enumerator alias for [`MinimaxH3VideoRefKind::Video`].
pub const MINIMAX_H3_VIDEO_REF_VIDEO: MinimaxH3VideoRefKind = MinimaxH3VideoRefKind::Video;

/// C-header enumerator alias for [`MinimaxH3VideoRefKind::VideoAudio`].
pub const MINIMAX_H3_VIDEO_REF_VIDEO_AUDIO: MinimaxH3VideoRefKind =
    MinimaxH3VideoRefKind::VideoAudio;

/// One `REF2VA` conditioning block passed to video sampling.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3VideoRef {
    /// Reference block modality kind.
    pub kind: MinimaxH3VideoRefKind,
    /// Normalized video/image latent `[24, t_lat, h_lat, w_lat]`; null for audio.
    pub video_latents: *const c_float,
    /// Latent temporal length (`1` for image, `>= 1` for video, `0` for audio).
    pub t_lat: c_int,
    /// Latent height in VAE cells (`1/16` pixel height).
    pub h_lat: c_int,
    /// Latent width in VAE cells (`1/16` pixel width).
    pub w_lat: c_int,
    /// Normalized audio latent `[32, 2, audio_t]`; null when no audio is attached.
    pub audio_latents: *const c_float,
    /// Audio latent temporal length in 40 Hz frames (`0` when no audio is attached).
    pub audio_t: c_int,
}

impl Default for MinimaxH3VideoRef {
    fn default() -> Self {
        Self {
            kind: MinimaxH3VideoRefKind::Image,
            video_latents: ptr::null(),
            t_lat: 0,
            h_lat: 0,
            w_lat: 0,
            audio_latents: ptr::null(),
            audio_t: 0,
        }
    }
}

/// Kind of one contiguous segment inside a MiniMax-H3 packed DiT sequence.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MinimaxH3PackedSegKind {
    /// Refined Qwen3-VL text/vision prompt tokens.
    #[default]
    Text = 0,
    /// `FL2VA`/guide visual keyframe patch tokens.
    Cond = 1,
    /// `FL2VA`/guide audio anchor tokens.
    CondAudio = 2,
    /// `REF2VA` reference image or video patch tokens.
    RefImg = 3,
    /// `REF2VA` reference audio tokens.
    RefAudio = 4,
    /// Target stereo audio tokens to denoise.
    Audio = 5,
    /// Target video patch tokens to denoise.
    Video = 6,
}

/// C-header enumerator alias for [`MinimaxH3PackedSegKind::Text`].
pub const MINIMAX_H3_SEG_TEXT: MinimaxH3PackedSegKind = MinimaxH3PackedSegKind::Text;

/// C-header enumerator alias for [`MinimaxH3PackedSegKind::Cond`].
pub const MINIMAX_H3_SEG_COND: MinimaxH3PackedSegKind = MinimaxH3PackedSegKind::Cond;

/// C-header enumerator alias for [`MinimaxH3PackedSegKind::CondAudio`].
pub const MINIMAX_H3_SEG_COND_AUDIO: MinimaxH3PackedSegKind = MinimaxH3PackedSegKind::CondAudio;

/// C-header enumerator alias for [`MinimaxH3PackedSegKind::RefImg`].
pub const MINIMAX_H3_SEG_REF_IMG: MinimaxH3PackedSegKind = MinimaxH3PackedSegKind::RefImg;

/// C-header enumerator alias for [`MinimaxH3PackedSegKind::RefAudio`].
pub const MINIMAX_H3_SEG_REF_AUDIO: MinimaxH3PackedSegKind = MinimaxH3PackedSegKind::RefAudio;

/// C-header enumerator alias for [`MinimaxH3PackedSegKind::Audio`].
pub const MINIMAX_H3_SEG_AUDIO: MinimaxH3PackedSegKind = MinimaxH3PackedSegKind::Audio;

/// C-header enumerator alias for [`MinimaxH3PackedSegKind::Video`].
pub const MINIMAX_H3_SEG_VIDEO: MinimaxH3PackedSegKind = MinimaxH3PackedSegKind::Video;

/// One contiguous span inside a packed DiT sequence.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3PackedSeg {
    /// Start token index in the packed sequence.
    pub start: c_int,
    /// Number of tokens in this segment.
    pub count: c_int,
    /// Segment modality and role.
    pub kind: MinimaxH3PackedSegKind,
}

/// Static packed-sequence structure for one audio-video DiT sampling shape.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3PackedLayout {
    /// Contiguous segment table in packed order `[seg_count]`.
    pub segments: *mut MinimaxH3PackedSeg,
    /// Number of segments in `segments`.
    pub seg_count: c_int,
    /// 3D MM-RoPE `(t, h, w)` coordinates `[seq_len * 3]`.
    pub pos: *mut c_float,
    /// Per-token AdaLN modulation row indices `[seq_len]`.
    pub mod_rows: *mut u32,
    /// Total packed token count.
    pub seq_len: c_int,
    /// Total visual patch rows across conditioning and target segments.
    pub total_vis: c_int,
    /// Total audio rows across conditioning and target segments.
    pub total_audio: c_int,
    /// Start token offset of the target video stream.
    pub target_video_start: c_int,
    /// Row count of the target video stream.
    pub target_video_rows: c_int,
    /// Start token offset of the target audio stream.
    pub target_audio_start: c_int,
    /// Row count of the target audio stream.
    pub target_audio_rows: c_int,
    /// Distinct AdaLN timestep rows evaluated per block (`2..=4`).
    pub num_t: c_int,
}

impl Default for MinimaxH3PackedLayout {
    fn default() -> Self {
        Self {
            segments: ptr::null_mut(),
            seg_count: 0,
            pos: ptr::null_mut(),
            mod_rows: ptr::null_mut(),
            seq_len: 0,
            total_vis: 0,
            total_audio: 0,
            target_video_start: 0,
            target_video_rows: 0,
            target_audio_start: 0,
            target_audio_rows: 0,
            num_t: 0,
        }
    }
}

/// Parameters for one joint audio-video DiT sampling call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3VideoSampleParams {
    /// FP32 GPU buffer of `text_len` by `5120` Qwen3-VL layer-49 hidden states.
    pub text_hidden: *const Buf,
    /// Token count of `text_hidden`.
    pub text_len: c_int,
    /// Optional `text_len` array of AdaLN modality tags (`0 = visual`, `1 = text`).
    pub text_tags: *const c_int,
    /// Optional `FL2VA` / guide keyframes anchored on the target timeline.
    pub keyframes: *const MinimaxH3VideoKeyframe,
    /// Number of entries in `keyframes`.
    pub keyframe_count: c_int,
    /// Optional `REF2VA` reference image/audio/video blocks packed before targets.
    pub refs: *const MinimaxH3VideoRef,
    /// Number of entries in `refs`.
    pub ref_count: c_int,
    /// Target video latent temporal length.
    pub t_lat: c_int,
    /// Target video latent height in VAE cells.
    pub h_lat: c_int,
    /// Target video latent width in VAE cells.
    pub w_lat: c_int,
    /// Target audio latent temporal length `[32, 2, audio_t]` (40 Hz frames).
    pub audio_t: c_int,
    /// Number of Euler denoising steps (`> 0`).
    pub steps: c_int,
    /// Video flow-matching shift factor (`<= 0` uses `12.0`).
    pub shift_video: c_double,
    /// Audio flow-matching shift factor (`<= 0` uses `3.0`).
    pub shift_audio: c_double,
    /// Deterministic RNG seed for initial video/audio noise and cond noise augmentation.
    pub seed: u64,
    /// Optional runtime BF16 LoRA adapter.
    pub lora: *const MinimaxH3Lora,
    /// Caller-allocated output buffer for video latents `[24, t_lat, h_lat, w_lat]`.
    pub out_video_latents: *mut c_float,
    /// Caller-allocated output buffer for audio latents `[32, 2, audio_t]`.
    pub out_audio_latents: *mut c_float,
    /// Optional cooperative yield, cancellation, and progress hooks.
    pub hooks: *const MinimaxH3RunHooks,
}

/// Parameters passed to `minimax_h3_x_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16XParam {
    /// Active row count.
    m: u32,
    /// Inner width in floats.
    k: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Non-zero when a per-channel scale vector is active.
    has_scale: u32,
}

/// Parameters passed to `minimax_h3_mm_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16MMParam {
    /// Active row count.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner width in columns.
    k: u32,
    /// Output row stride in floats.
    ldy: u32,
    /// Non-zero when an FP32 bias vector is added.
    has_bias: u32,
}

/// Parameters passed to `minimax_h3_mm_f32`.
#[repr(C)]
#[derive(Clone, Copy)]
struct F32MMParam {
    /// Active row count.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner width in columns.
    k: u32,
    /// Output row stride in floats.
    ldy: u32,
}

/// Parameters passed to `minimax_h3_convrot_quant_i8`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ConvRotParam {
    /// Active row count.
    m: u32,
    /// Inner width in floats.
    k: u32,
    /// Input row stride in floats.
    lda: u32,
}

/// Parameters passed to `minimax_h3_mm_int8`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Int8MMParam {
    /// Active row count.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner width in columns.
    k: u32,
    /// Output row stride in floats.
    ldy: u32,
    /// Non-zero when a bias vector is added.
    has_bias: u32,
}

/// Parameters passed to `minimax_h3_rmsnorm`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParam {
    /// Row width in floats.
    n: u32,
    /// Normalization epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_swiglu_chunked`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluChunkedParam {
    /// Active row count.
    rows: u32,
    /// Output half-width in floats.
    inner: u32,
}

/// Parameters passed to `minimax_h3_swiglu_convrot`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluConvRotParam {
    /// Active row count.
    m: u32,
    /// Half-width inner dimension in floats.
    k: u32,
}

/// Parameters passed to `minimax_h3_dit_adaln`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DitAdalnParam {
    /// Number of distinct timesteps.
    num_t: u32,
    /// Output width per timestep.
    out_dim: u32,
    /// Non-zero when bias is stored as IEEE FP16 instead of BF16.
    bias_f16: u32,
}

/// Parameters passed to `minimax_h3_dit_norm_mod`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DitNormModParam {
    /// Row width in floats.
    dim: u32,
    /// Stride between modulation rows in floats.
    mod_stride: u32,
    /// Offset of the shift vector within a modulation row.
    shift_off: u32,
    /// Offset of the scale vector within a modulation row.
    scale_off: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_dit_norm_mod_convrot`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DitNormModConvRotParam {
    /// Active row count.
    m: u32,
    /// Row width in floats.
    dim: u32,
    /// Stride between modulation rows in floats.
    mod_stride: u32,
    /// Offset of the shift vector within a modulation row.
    shift_off: u32,
    /// Offset of the scale vector within a modulation row.
    scale_off: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_dit_gate_add`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DitGateAddParam {
    /// Active row count.
    rows: u32,
    /// Row width in floats.
    dim: u32,
    /// Stride between modulation rows in floats.
    mod_stride: u32,
    /// Offset of the gate vector within a modulation row.
    gate_off: u32,
}

/// Parameters passed to `minimax_h3_dit_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DitHeadsParam {
    /// Active sequence length.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
    /// Non-zero to apply 3D MM-RoPE rotations.
    use_rope: u32,
    /// Per-head affine QK RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_dit_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DitAttendParam {
    /// Active sequence length.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
    /// Query tile offset within each head.
    tile_offset: u32,
    /// Query tile count per head in this dispatch.
    slice_tiles: u32,
}

/// Measured GPU seconds per 64-row tile for each heavy DiT stage during contended execution.
#[derive(Clone, Copy, Default)]
struct DitSlicePace {
    /// Measured seconds per 64-row tile for `qkv_proj`.
    qkv: f64,
    /// Measured seconds per 64-row tile for FlashAttention.
    attend: f64,
    /// Measured seconds per 64-row tile for `out_proj`.
    out_proj: f64,
    /// Measured seconds per 64-row tile for `fc1`.
    fc1: f64,
    /// Measured seconds per 64-row tile for `fc2`.
    fc2: f64,
    /// Measured seconds per 64-row tile for input patch projection.
    patch_in: f64,
    /// Measured seconds per 64-row tile for final output projection.
    patch_out: f64,
    /// Last measured whole-block seconds when one block fit inside a turn budget.
    block: f64,
    /// Non-zero once every stage has at least one measured tile duration.
    measured: bool,
}

/// One BF16 linear projection with optional FP32 bias.
#[derive(Clone, Copy, Default)]
struct Bf16Lin {
    /// BF16 weight matrix `[n, k]`, loaded page-aligned.
    w: Buf,
    /// Optional FP32 bias vector `[n]`.
    bias: Buf,
    /// Output width in columns.
    n: c_int,
    /// Inner width in columns.
    k: c_int,
    /// Non-zero when `bias` is present.
    has_bias: c_int,
}

/// One INT8-ConvRot linear projection (bias-free in MiniMax-H3 DiT).
#[derive(Clone, Copy, Default)]
struct Int8Lin {
    /// INT8 rotated weight matrix `[n, k]`, loaded page-aligned.
    w: Buf,
    /// Per-output-row FP32 weight scale `[n]`.
    scale: Buf,
    /// Output width in columns.
    n: c_int,
    /// Inner width in columns.
    k: c_int,
}

/// Weights for one BF16 `TokenRefiner` block.
#[derive(Clone, Copy, Default)]
struct RefinerBlock {
    /// Pre-attention RMSNorm weights (FP32, 5376).
    norm1: Buf,
    /// Pre-MLP RMSNorm weights (FP32, 5376).
    norm2: Buf,
    /// Per-head Q RMSNorm weights (FP32, 128).
    q_norm: Buf,
    /// Per-head K RMSNorm weights (FP32, 128).
    k_norm: Buf,
    /// Attention fused QKV BF16 projection (`21504 x 5376`).
    qkv_proj: Bf16Lin,
    /// Attention output BF16 projection (`5376 x 7168`).
    out_proj: Bf16Lin,
    /// SwiGLU MLP `fc1` BF16 projection (`28672 x 5376`).
    fc1: Bf16Lin,
    /// SwiGLU MLP `fc2` BF16 projection (`5376 x 14336`).
    fc2: Bf16Lin,
}

/// Weights for one INT8-ConvRot DiT transformer block.
#[derive(Clone, Copy, Default)]
struct DitBlock {
    /// Pre-attention RMSNorm weights (FP32, 5376).
    norm1: Buf,
    /// Pre-MLP RMSNorm weights (FP32, 5376).
    norm2: Buf,
    /// Per-head Q RMSNorm weights (FP32, 128).
    q_norm: Buf,
    /// Per-head K RMSNorm weights (FP32, 128).
    k_norm: Buf,
    /// Pruned curve-form AdaLN F16 weight matrix `[96768, 8]`.
    adaln_w: Buf,
    /// Pruned curve-form AdaLN bias vector `[96768]` (BF16 or F16).
    adaln_b: Buf,
    /// Non-zero when `adaln_b` is stored as IEEE FP16 instead of BF16.
    adaln_bias_f16: u32,
    /// Attention fused QKV INT8-ConvRot projection (`21504 x 5376`).
    qkv_proj: Int8Lin,
    /// Attention output INT8-ConvRot projection (`5376 x 7168`).
    out_proj: Int8Lin,
    /// SwiGLU MLP `fc1` INT8-ConvRot projection (`28672 x 5376`).
    fc1: Int8Lin,
    /// SwiGLU MLP `fc2` INT8-ConvRot projection (`5376 x 14336`).
    fc2: Int8Lin,
}

/// Parameters stored by a `WeightGroup` entry that unfolds the PDD delta heads.
#[repr(C)]
#[derive(Clone, Copy)]
struct PddHeadParam {
    /// Checkpoint tensor holding `[pdd_steps * rows_per_step, cols]` F32 values.
    tensor: Tensor,
    /// Number of PDD steps stacked along axis 0.
    steps: c_int,
    /// Number of FP32 values in one PDD step slice.
    slice_floats: usize,
}

/// Transient workspace buffers allocated for one sampling call.
#[derive(Default)]
struct DitWorkspace {
    /// Refined text tokens `[text_len, 5376]`.
    text_refined: Buf,
    /// Packed hidden stream `[seq, 5376]`.
    h: Buf,
    /// Modulated and normalized row staging `[seq, 5376]`.
    norm: Buf,
    /// Padded BF16 staging buffer for refiner or runtime LoRA.
    xb: Buf,
    /// Padded INT8 rotated activation staging buffer for DiT ConvRot.
    xq: Buf,
    /// Per-row FP32 quantization scales for `xq` `[seq]`.
    xscale: Buf,
    /// Optional BF16 low-rank intermediate buffer when a runtime LoRA is active.
    lora_mid: Buf,
    /// Non-owning alias into `fc1_out` (attention and MLP branches are disjoint).
    qkv: Buf,
    /// Non-owning alias into `fc1_mid` (attention and MLP branches are disjoint).
    attn_out: Buf,
    /// Head-major BF16 Q `[56, padded_seq, 128]`.
    qh: Buf,
    /// Head-major BF16 K `[56, padded_seq, 128]`.
    kh: Buf,
    /// Head-major BF16 V `[56, padded_seq, 128]`.
    vh: Buf,
    /// MLP `fc1` output `[seq, 28672]`.
    fc1_out: Buf,
    /// SwiGLU inner output `[seq, 14336]`.
    fc1_mid: Buf,
    /// AdaLN timestep basis inputs `[max_t, 8]`.
    t_emb: Buf,
    /// Block modulation outputs `[max_t, 96768]`.
    mod_buf: Buf,
    /// Per-token modulation row indices `[seq]`.
    mod_rows: Buf,
    /// Target video final-layer modulation row indices `[target_video_rows]`.
    final_mod_rows: Buf,
    /// Target audio final-layer modulation row indices `[target_audio_rows]`.
    final_audio_mod_rows: Buf,
    /// 3D MM-RoPE positions `[seq, 3]`.
    pos: Buf,
    /// Patchified visual inputs `[total_vis, 96]`.
    patch_in: Buf,
    /// Target video velocity output `[target_video_rows, 96]`.
    patch_out: Buf,
    /// Packed stereo audio inputs `[total_audio, 32]`.
    audio_in: Buf,
    /// Target stereo audio velocity output `[target_audio_rows, 32]`.
    audio_out: Buf,
}

/// Loaded MiniMax-H3 DiT handle (image-only or joint audio-video).
pub struct MinimaxH3Dit {
    /// GPU device running the DiT kernels.
    gpu: *mut Gpu,
    /// Non-evictable automatic slot tracking transient sampling buffers.
    workspace_slot: MemorySlot,
    /// Open safetensors file for the DiT checkpoint.
    tensors: *mut TensorIndex,
    /// Full-residence weight group for all DiT weights.
    weights: *mut WeightGroup,
    /// Non-zero when the checkpoint includes stereo audio input and output heads.
    has_audio: c_int,
    /// Number of PDD sampling steps (`1` for base video models, `6` for image).
    pdd_steps: c_int,
    /// Decreasing PDD sigma grid `[pdd_steps + 1]`.
    pdd_sigmas: [f64; (MINIMAX_H3_DIT_MAX_PDD_STEPS + 1) as usize],
    /// Curve-form AdaLN time-embedding lookup table `[1025][8]` on CPU.
    adaln_t_table: [[f32; DIT_ADALN_RANK as usize]; DIT_ADALN_GRID as usize],
    /// 3D MM-RoPE inverse frequencies (FP32, 16).
    rope_inv_freq: Buf,
    /// Text condition projection (BF16 `5376 x 5120` + bias).
    condition_proj: Bf16Lin,
    /// Two BF16 token refiner transformer blocks.
    refiner: [RefinerBlock; DIT_REFINER_LAYERS as usize],
    /// Token refiner final RMSNorm weights (FP32, 5376).
    refiner_final_norm: Buf,
    /// FP32 video patch input projection weights (`5376 x 96`).
    patch_proj_w: Buf,
    /// FP32 video patch input projection bias (`5376`).
    patch_proj_b: Buf,
    /// Optional FP32 audio patch input projection weights (`5376 x 32`).
    audio_patch_proj_w: Buf,
    /// Optional FP32 audio patch input projection bias (`5376`).
    audio_patch_proj_b: Buf,
    /// Fifty INT8-ConvRot DiT transformer blocks.
    blocks: [DitBlock; DIT_LAYERS as usize],
    /// Final layer RMSNorm weights (`5376`).
    final_norm: Buf,
    /// Final layer curve-form AdaLN F16 weights (`10752 x 8`).
    final_adaln_w: Buf,
    /// Final layer curve-form AdaLN bias (`10752`, BF16 or F16).
    final_adaln_b: Buf,
    /// Non-zero when `final_adaln_b` is stored as IEEE FP16 instead of BF16.
    final_adaln_bias_f16: u32,
    /// Unfolded FP32 PDD `video_out` head weights.
    pdd_w: Buf,
    /// Unfolded FP32 PDD `video_out` head biases.
    pdd_b: Buf,
    /// Optional unfolded FP32 `audio_out` head weights.
    audio_out_w: Buf,
    /// Optional unfolded FP32 `audio_out` head biases.
    audio_out_b: Buf,
    /// Compiled `minimax_h3_x_bf16` kernel index.
    k_x_bf16: c_int,
    /// Compiled `minimax_h3_mm_bf16` kernel index.
    k_mm_bf16: c_int,
    /// Compiled `minimax_h3_mm_f32` kernel index.
    k_mm_f32: c_int,
    /// Compiled `minimax_h3_convrot_quant_i8` kernel index.
    k_convrot: c_int,
    /// Compiled `minimax_h3_mm_int8` kernel index.
    k_mm_int8: c_int,
    /// Compiled `minimax_h3_rmsnorm` kernel index.
    k_rmsnorm: c_int,
    /// Compiled `minimax_h3_add` kernel index.
    k_add: c_int,
    /// Compiled `minimax_h3_swiglu_chunked` kernel index.
    k_swiglu_chunked: c_int,
    /// Compiled `minimax_h3_swiglu_convrot` kernel index.
    k_swiglu_convrot: c_int,
    /// Compiled `minimax_h3_dit_adaln` kernel index.
    k_adaln: c_int,
    /// Compiled `minimax_h3_dit_norm_mod` kernel index.
    k_norm_mod: c_int,
    /// Compiled `minimax_h3_dit_norm_mod_convrot` kernel index.
    k_norm_mod_convrot: c_int,
    /// Compiled `minimax_h3_dit_gate_add` kernel index.
    k_gate_add: c_int,
    /// Compiled `minimax_h3_dit_heads` kernel index.
    k_heads: c_int,
    /// Compiled `minimax_h3_dit_attend` kernel index.
    k_attend: c_int,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<MinimaxH3RefLatent>() == 16);
    assert!(offset_of!(MinimaxH3RefLatent, latents) == 0);
    assert!(offset_of!(MinimaxH3RefLatent, h_lat) == 8);
    assert!(offset_of!(MinimaxH3RefLatent, w_lat) == 12);
    assert!(size_of::<MinimaxH3VideoKeyframe>() == 40);
    assert!(offset_of!(MinimaxH3VideoKeyframe, frame_index) == 0);
    assert!(offset_of!(MinimaxH3VideoKeyframe, video_latents) == 8);
    assert!(offset_of!(MinimaxH3VideoKeyframe, t_lat) == 16);
    assert!(offset_of!(MinimaxH3VideoKeyframe, audio_latents) == 24);
    assert!(offset_of!(MinimaxH3VideoKeyframe, audio_t) == 32);
    assert!(size_of::<MinimaxH3VideoRefKind>() == size_of::<c_int>());
    assert!(size_of::<MinimaxH3VideoRef>() == 48);
    assert!(offset_of!(MinimaxH3VideoRef, kind) == 0);
    assert!(offset_of!(MinimaxH3VideoRef, video_latents) == 8);
    assert!(offset_of!(MinimaxH3VideoRef, t_lat) == 16);
    assert!(offset_of!(MinimaxH3VideoRef, h_lat) == 20);
    assert!(offset_of!(MinimaxH3VideoRef, w_lat) == 24);
    assert!(offset_of!(MinimaxH3VideoRef, audio_latents) == 32);
    assert!(offset_of!(MinimaxH3VideoRef, audio_t) == 40);
    assert!(size_of::<MinimaxH3PackedSegKind>() == size_of::<c_int>());
    assert!(size_of::<MinimaxH3PackedSeg>() == 12);
    assert!(size_of::<MinimaxH3PackedLayout>() == 64);
    assert!(offset_of!(MinimaxH3PackedLayout, segments) == 0);
    assert!(offset_of!(MinimaxH3PackedLayout, seg_count) == 8);
    assert!(offset_of!(MinimaxH3PackedLayout, pos) == 16);
    assert!(offset_of!(MinimaxH3PackedLayout, mod_rows) == 24);
    assert!(offset_of!(MinimaxH3PackedLayout, seq_len) == 32);
    assert!(offset_of!(MinimaxH3PackedLayout, total_vis) == 36);
    assert!(offset_of!(MinimaxH3PackedLayout, total_audio) == 40);
    assert!(offset_of!(MinimaxH3PackedLayout, target_video_start) == 44);
    assert!(offset_of!(MinimaxH3PackedLayout, target_video_rows) == 48);
    assert!(offset_of!(MinimaxH3PackedLayout, target_audio_start) == 52);
    assert!(offset_of!(MinimaxH3PackedLayout, target_audio_rows) == 56);
    assert!(offset_of!(MinimaxH3PackedLayout, num_t) == 60);
    assert!(size_of::<MinimaxH3VideoSampleParams>() == 128);
    assert!(offset_of!(MinimaxH3VideoSampleParams, text_hidden) == 0);
    assert!(offset_of!(MinimaxH3VideoSampleParams, text_len) == 8);
    assert!(offset_of!(MinimaxH3VideoSampleParams, text_tags) == 16);
    assert!(offset_of!(MinimaxH3VideoSampleParams, keyframes) == 24);
    assert!(offset_of!(MinimaxH3VideoSampleParams, keyframe_count) == 32);
    assert!(offset_of!(MinimaxH3VideoSampleParams, refs) == 40);
    assert!(offset_of!(MinimaxH3VideoSampleParams, ref_count) == 48);
    assert!(offset_of!(MinimaxH3VideoSampleParams, t_lat) == 52);
    assert!(offset_of!(MinimaxH3VideoSampleParams, h_lat) == 56);
    assert!(offset_of!(MinimaxH3VideoSampleParams, w_lat) == 60);
    assert!(offset_of!(MinimaxH3VideoSampleParams, audio_t) == 64);
    assert!(offset_of!(MinimaxH3VideoSampleParams, steps) == 68);
    assert!(offset_of!(MinimaxH3VideoSampleParams, shift_video) == 72);
    assert!(offset_of!(MinimaxH3VideoSampleParams, shift_audio) == 80);
    assert!(offset_of!(MinimaxH3VideoSampleParams, seed) == 88);
    assert!(offset_of!(MinimaxH3VideoSampleParams, lora) == 96);
    assert!(offset_of!(MinimaxH3VideoSampleParams, out_video_latents) == 104);
    assert!(offset_of!(MinimaxH3VideoSampleParams, out_audio_latents) == 112);
    assert!(offset_of!(MinimaxH3VideoSampleParams, hooks) == 120);
    assert!(size_of::<Bf16XParam>() == 16);
    assert!(size_of::<Bf16MMParam>() == 20);
    assert!(size_of::<F32MMParam>() == 16);
    assert!(size_of::<ConvRotParam>() == 12);
    assert!(size_of::<Int8MMParam>() == 20);
    assert!(size_of::<RmsNormParam>() == 8);
    assert!(size_of::<SwigluChunkedParam>() == 8);
    assert!(size_of::<SwigluConvRotParam>() == 8);
    assert!(size_of::<DitAdalnParam>() == 12);
    assert!(size_of::<DitNormModParam>() == 20);
    assert!(size_of::<DitNormModConvRotParam>() == 24);
    assert!(size_of::<DitGateAddParam>() == 16);
    assert!(size_of::<DitHeadsParam>() == 16);
    assert!(size_of::<DitAttendParam>() == 16);
};

/// Rounds a positive latent dimension up to a multiple of [`DIT_PATCH_SIDE`] (`2`).
#[inline]
const fn round_even_lat(dim: c_int) -> c_int {
    ((dim + 1) / DIT_PATCH_SIDE) * DIT_PATCH_SIDE
}

/// Reads PDD step count and sigma schedule from checkpoint metadata and
/// `final_layer.video_out.weight` shape (`1` step for video checkpoints, `6` for image).
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`] with an open `tensors` index.
unsafe fn parse_pdd_config(dit: *mut MinimaxH3Dit) {
    // SAFETY: Caller supplies a live `MinimaxH3Dit` with an open `TensorIndex`.
    unsafe {
        let vow = get_tensor((*dit).tensors, "final_layer.video_out.weight");
        if vow.dtype != c_int::from(b'f')
            || vow.ndim != 2
            || vow.shape[1] != i64::from(DIT_DIM)
            || vow.shape[0] <= 0
            || vow.shape[0] % i64::from(DIT_PATCH_DIM) != 0
        {
            die_msg("unexpected final_layer.video_out.weight shape");
        }
        let weight_steps = (vow.shape[0] / i64::from(DIT_PATCH_DIM)) as c_int;
        if weight_steps > MINIMAX_H3_DIT_MAX_PDD_STEPS {
            die_msg(&format!("unsupported DiT PDD step count {weight_steps}"));
        }

        (*dit).pdd_steps = weight_steps;
        let sigmas_ptr = (&raw mut (*dit).pdd_sigmas).cast::<f64>();
        if weight_steps == DEFAULT_PDD_STEPS {
            ptr::copy_nonoverlapping(
                DEFAULT_PDD_SIGMAS.as_ptr(),
                sigmas_ptr,
                DEFAULT_PDD_SIGMAS.len(),
            );
        } else {
            for i in 0..=weight_steps {
                *sigmas_ptr.add(i as usize) = f64::from(weight_steps - i) / f64::from(weight_steps);
            }
        }

        let meta = tensor_index_metadata((*dit).tensors, c"config".as_ptr());
        if meta.is_null() {
            return;
        }
        let meta_bytes = CStr::from_ptr(meta).to_bytes();
        let root: serde_json::Value = serde_json::from_slice(meta_bytes)
            .unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
        if let Some(tr) = root
            .get("transformer")
            .and_then(serde_json::Value::as_object)
            && let (Some(steps), Some(sigmas)) = (
                tr.get("pdd_steps").and_then(serde_json::Value::as_f64),
                tr.get("pdd_sigmas").and_then(serde_json::Value::as_array),
            )
        {
            let n = steps as c_int;
            if n == weight_steps && sigmas.len() == (n + 1) as usize {
                for (i, val) in sigmas.iter().enumerate() {
                    *sigmas_ptr.add(i) = val.as_f64().unwrap_or(0.0);
                }
            }
        }
    }
}

/// Loads a PDD delta head bank tensor and unfolds blocks `1..steps` by adding base block `0`
/// into each delta slice.
unsafe extern "C" fn fill_pdd_head(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` holds a 16-byte-aligned `PddHeadParam`; `(*buffer).ptr` holds `size` bytes.
    unsafe {
        let p = *context.cast::<PddHeadParam>();
        minimax_h3_read_tensor_bytes(p.tensor, (*buffer).ptr.cast::<c_void>(), (*buffer).size);
        let data = (*buffer).ptr.cast::<f32>();
        for s in 1..(p.steps as usize) {
            let dst = data.add(s * p.slice_floats);
            for i in 0..p.slice_floats {
                *dst.add(i) += *data.add(i);
            }
        }
    }
}

/// Registers a BF16 linear projection (page-aligned, `aligned = 0`) into `group`.
///
/// # Safety
/// `group`, `tensors`, and `lin` must point to live objects, with `lin` at a stable address.
unsafe fn add_bf16_lin(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    lin: *mut Bf16Lin,
    n: c_int,
    k: c_int,
    with_bias: bool,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable `lin`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        if w.dtype != c_int::from(b'b')
            || w.ndim != 2
            || w.shape[0] != i64::from(n)
            || w.shape[1] != i64::from(k)
        {
            die_msg(&format!("unexpected BF16 weight shape for {prefix}"));
        }
        (*lin).n = n;
        (*lin).k = k;
        (*lin).has_bias = c_int::from(with_bias);
        weight_group_add_tensor(group, &raw mut (*lin).w, to_weight_tensor(w), 0);
        if with_bias {
            let b = get_tensor(tensors, &format!("{prefix}.bias"));
            if b.ndim != 1 || b.shape[0] != i64::from(n) {
                die_msg(&format!("unexpected bias shape for {prefix}"));
            }
            weight_group_add_vector(group, &raw mut (*lin).bias, to_weight_tensor(b), 0.0, 0);
        }
    }
}

/// Registers an INT8-ConvRot linear projection (page-aligned, `aligned = 0`) into `group`.
///
/// # Safety
/// `group`, `tensors`, and `lin` must point to live objects, with `lin` at a stable address.
unsafe fn add_int8_lin(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    lin: *mut Int8Lin,
    n: c_int,
    k: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable `lin`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let s = get_tensor(tensors, &format!("{prefix}.weight_scale"));
        if w.dtype != c_int::from(b'i')
            || w.ndim != 2
            || w.shape[0] != i64::from(n)
            || w.shape[1] != i64::from(k)
        {
            die_msg(&format!("unexpected INT8 weight shape for {prefix}"));
        }
        if s.dtype != c_int::from(b'f') || s.shape[0] != i64::from(n) {
            die_msg(&format!("unexpected INT8 scale shape for {prefix}"));
        }
        (*lin).n = n;
        (*lin).k = k;
        weight_group_add_tensor(group, &raw mut (*lin).w, to_weight_tensor(w), 0);
        weight_group_add_tensor(group, &raw mut (*lin).scale, to_weight_tensor(s), 0);
    }
}

/// Opens the pruned INT8-ConvRot DiT safetensors file at `weights_path` and registers all weights
/// in `account`. Does not load GPU buffers until requested.
///
/// # Safety
/// `gpu` and `account` must point to live objects outliving the returned handle, and
/// `weights_path` must be a valid NUL-terminated filesystem path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    weights_path: *const c_char,
) -> *mut MinimaxH3Dit {
    let dit = c_alloc_zeroed(size_of::<MinimaxH3Dit>()).cast::<MinimaxH3Dit>();
    // SAFETY: `dit` sits at a stable zeroed heap address for intrusive slot and weight-group
    // pointers; caller guarantees valid `gpu`, `account`, and `weights_path`.
    unsafe {
        (*dit).gpu = gpu;
        memory_slot_init(
            &raw mut (*dit).workspace_slot,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"minimax-h3-dit-workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        // The workspace counts only its buffers in use, so freed buffers stop counting at once.
        (*dit).workspace_slot.automatic = 1;
        let tensors = tensor_index_open_file(weights_path);
        (*dit).tensors = tensors;
        let has_audio = has_tensor(tensors, "audio_patch_proj.weight")
            && has_tensor(tensors, "final_layer.audio_out.weight");
        (*dit).has_audio = c_int::from(has_audio);
        parse_pdd_config(dit);
        let group_name = if has_audio {
            c"minimax-h3-video-dit".as_ptr()
        } else {
            c"minimax-h3-image-dit".as_ptr()
        };
        let weights = weight_group_new(gpu, account, group_name);
        (*dit).weights = weights;

        (*dit).k_x_bf16 = gpu_find_kernel(gpu, c"minimax_h3_x_bf16".as_ptr());
        (*dit).k_mm_bf16 = gpu_find_kernel(gpu, c"minimax_h3_mm_bf16".as_ptr());
        (*dit).k_mm_f32 = gpu_find_kernel(gpu, c"minimax_h3_mm_f32".as_ptr());
        (*dit).k_convrot = gpu_find_kernel(gpu, c"minimax_h3_convrot_quant_i8".as_ptr());
        (*dit).k_mm_int8 = gpu_find_kernel(gpu, c"minimax_h3_mm_int8".as_ptr());
        (*dit).k_rmsnorm = gpu_find_kernel(gpu, c"minimax_h3_rmsnorm".as_ptr());
        (*dit).k_add = gpu_find_kernel(gpu, c"minimax_h3_add".as_ptr());
        (*dit).k_swiglu_chunked = gpu_find_kernel(gpu, c"minimax_h3_swiglu_chunked".as_ptr());
        (*dit).k_swiglu_convrot = gpu_find_kernel(gpu, c"minimax_h3_swiglu_convrot".as_ptr());
        (*dit).k_adaln = gpu_find_kernel(gpu, c"minimax_h3_dit_adaln".as_ptr());
        (*dit).k_norm_mod = gpu_find_kernel(gpu, c"minimax_h3_dit_norm_mod".as_ptr());
        (*dit).k_norm_mod_convrot =
            gpu_find_kernel(gpu, c"minimax_h3_dit_norm_mod_convrot".as_ptr());
        (*dit).k_gate_add = gpu_find_kernel(gpu, c"minimax_h3_dit_gate_add".as_ptr());
        (*dit).k_heads = gpu_find_kernel(gpu, c"minimax_h3_dit_heads".as_ptr());
        (*dit).k_attend = gpu_find_kernel(gpu, c"minimax_h3_dit_attend".as_ptr());

        // Curve-form AdaLN table lives on CPU (32 KiB) for timestep interpolation.
        let t_table = get_tensor(tensors, "adaln_t_table");
        if t_table.dtype != c_int::from(b'f')
            || t_table.ndim != 2
            || t_table.shape[0] != i64::from(DIT_ADALN_GRID)
            || t_table.shape[1] != i64::from(DIT_ADALN_RANK)
        {
            die_msg("unexpected adaln_t_table shape");
        }
        minimax_h3_read_tensor_bytes(
            t_table,
            (&raw mut (*dit).adaln_t_table).cast::<c_void>(),
            size_of::<[[f32; DIT_ADALN_RANK as usize]; DIT_ADALN_GRID as usize]>(),
        );

        let inv = get_tensor(tensors, "rope.inv_freq");
        if inv.dtype != c_int::from(b'f') || inv.shape[0] != i64::from(DIT_ROPE_FREQS) {
            die_msg("unexpected rope.inv_freq shape");
        }
        weight_group_add_tensor(
            weights,
            &raw mut (*dit).rope_inv_freq,
            to_weight_tensor(inv),
            0,
        );

        // Text condition projection and 2-layer BF16 token refiner.
        add_bf16_lin(
            weights,
            tensors,
            &raw mut (*dit).condition_proj,
            DIT_DIM,
            MINIMAX_H3_TEXT_DIM,
            true,
            "condition_proj",
        );
        let refiner_ptr = (&raw mut (*dit).refiner).cast::<RefinerBlock>();
        for i in 0..DIT_REFINER_LAYERS {
            let r = refiner_ptr.add(i as usize);
            let n1 = get_tensor(tensors, &format!("token_refiner.blocks.{i}.norm1.weight"));
            let n2 = get_tensor(tensors, &format!("token_refiner.blocks.{i}.norm2.weight"));
            let qn = get_tensor(
                tensors,
                &format!("token_refiner.blocks.{i}.attn.q_norm.weight"),
            );
            let kn = get_tensor(
                tensors,
                &format!("token_refiner.blocks.{i}.attn.k_norm.weight"),
            );
            weight_group_add_vector(weights, &raw mut (*r).norm1, to_weight_tensor(n1), 0.0, 0);
            weight_group_add_vector(weights, &raw mut (*r).norm2, to_weight_tensor(n2), 0.0, 0);
            weight_group_add_vector(weights, &raw mut (*r).q_norm, to_weight_tensor(qn), 0.0, 0);
            weight_group_add_vector(weights, &raw mut (*r).k_norm, to_weight_tensor(kn), 0.0, 0);
            add_bf16_lin(
                weights,
                tensors,
                &raw mut (*r).qkv_proj,
                DIT_QKV_WIDTH,
                DIT_DIM,
                false,
                &format!("token_refiner.blocks.{i}.attn.qkv_proj"),
            );
            add_bf16_lin(
                weights,
                tensors,
                &raw mut (*r).out_proj,
                DIT_DIM,
                DIT_INNER,
                false,
                &format!("token_refiner.blocks.{i}.attn.out_proj"),
            );
            add_bf16_lin(
                weights,
                tensors,
                &raw mut (*r).fc1,
                DIT_FC1_WIDTH,
                DIT_DIM,
                false,
                &format!("token_refiner.blocks.{i}.mlp.fc1"),
            );
            add_bf16_lin(
                weights,
                tensors,
                &raw mut (*r).fc2,
                DIT_DIM,
                DIT_FFN_DIM,
                false,
                &format!("token_refiner.blocks.{i}.mlp.fc2"),
            );
        }
        let rfn = get_tensor(tensors, "token_refiner.final_norm.weight");
        weight_group_add_vector(
            weights,
            &raw mut (*dit).refiner_final_norm,
            to_weight_tensor(rfn),
            0.0,
            0,
        );

        // FP32 video patch embedder.
        let pw = get_tensor(tensors, "video_patch_proj.weight");
        let pb = get_tensor(tensors, "video_patch_proj.bias");
        if pw.dtype != c_int::from(b'f')
            || pw.shape[0] != i64::from(DIT_DIM)
            || pw.shape[1] != i64::from(DIT_PATCH_DIM)
        {
            die_msg("unexpected video_patch_proj.weight shape");
        }
        if pb.dtype != c_int::from(b'f') || pb.shape[0] != i64::from(DIT_DIM) {
            die_msg("unexpected video_patch_proj.bias shape");
        }
        weight_group_add_tensor(
            weights,
            &raw mut (*dit).patch_proj_w,
            to_weight_tensor(pw),
            0,
        );
        weight_group_add_tensor(
            weights,
            &raw mut (*dit).patch_proj_b,
            to_weight_tensor(pb),
            0,
        );

        // Optional FP32 audio patch embedder (present on FL2VA / REF2VA video DiT).
        if has_audio {
            let apw = get_tensor(tensors, "audio_patch_proj.weight");
            let apb = get_tensor(tensors, "audio_patch_proj.bias");
            if apw.dtype != c_int::from(b'f')
                || apw.shape[0] != i64::from(DIT_DIM)
                || apw.shape[1] != i64::from(MINIMAX_H3_AUDIO_LATENT_CHANNELS)
            {
                die_msg("unexpected audio_patch_proj.weight shape");
            }
            if apb.dtype != c_int::from(b'f') || apb.shape[0] != i64::from(DIT_DIM) {
                die_msg("unexpected audio_patch_proj.bias shape");
            }
            weight_group_add_tensor(
                weights,
                &raw mut (*dit).audio_patch_proj_w,
                to_weight_tensor(apw),
                0,
            );
            weight_group_add_tensor(
                weights,
                &raw mut (*dit).audio_patch_proj_b,
                to_weight_tensor(apb),
                0,
            );
        }

        // 50 INT8-ConvRot DiT blocks.
        let blocks_ptr = (&raw mut (*dit).blocks).cast::<DitBlock>();
        for i in 0..DIT_LAYERS {
            let b = blocks_ptr.add(i as usize);
            let n1 = get_tensor(tensors, &format!("blocks.{i}.norm1.weight"));
            let n2 = get_tensor(tensors, &format!("blocks.{i}.norm2.weight"));
            let qn = get_tensor(tensors, &format!("blocks.{i}.attn.q_norm.weight"));
            let kn = get_tensor(tensors, &format!("blocks.{i}.attn.k_norm.weight"));
            weight_group_add_vector(weights, &raw mut (*b).norm1, to_weight_tensor(n1), 0.0, 0);
            weight_group_add_vector(weights, &raw mut (*b).norm2, to_weight_tensor(n2), 0.0, 0);
            weight_group_add_vector(weights, &raw mut (*b).q_norm, to_weight_tensor(qn), 0.0, 0);
            weight_group_add_vector(weights, &raw mut (*b).k_norm, to_weight_tensor(kn), 0.0, 0);

            let aw = get_tensor(tensors, &format!("blocks.{i}.adaln_proj.linear.weight"));
            let ab = get_tensor(tensors, &format!("blocks.{i}.adaln_proj.linear.bias"));
            if aw.dtype != c_int::from(b'h')
                || aw.shape[0] != i64::from(DIT_ADALN_OUT)
                || aw.shape[1] != i64::from(DIT_ADALN_RANK)
            {
                die_msg(&format!(
                    "unexpected blocks.{i}.adaln_proj.linear.weight shape"
                ));
            }
            if (ab.dtype != c_int::from(b'b') && ab.dtype != c_int::from(b'h'))
                || ab.shape[0] != i64::from(DIT_ADALN_OUT)
            {
                die_msg(&format!(
                    "unexpected blocks.{i}.adaln_proj.linear.bias shape"
                ));
            }
            (*b).adaln_bias_f16 = u32::from(ab.dtype == c_int::from(b'h'));
            weight_group_add_tensor(weights, &raw mut (*b).adaln_w, to_weight_tensor(aw), 0);
            weight_group_add_tensor(weights, &raw mut (*b).adaln_b, to_weight_tensor(ab), 0);

            add_int8_lin(
                weights,
                tensors,
                &raw mut (*b).qkv_proj,
                DIT_QKV_WIDTH,
                DIT_DIM,
                &format!("blocks.{i}.attn.qkv_proj"),
            );
            add_int8_lin(
                weights,
                tensors,
                &raw mut (*b).out_proj,
                DIT_DIM,
                DIT_INNER,
                &format!("blocks.{i}.attn.out_proj"),
            );
            add_int8_lin(
                weights,
                tensors,
                &raw mut (*b).fc1,
                DIT_FC1_WIDTH,
                DIT_DIM,
                &format!("blocks.{i}.mlp.fc1"),
            );
            add_int8_lin(
                weights,
                tensors,
                &raw mut (*b).fc2,
                DIT_DIM,
                DIT_FFN_DIM,
                &format!("blocks.{i}.mlp.fc2"),
            );
        }

        // Final layer: norm, curve-form AdaLN, and unfolded PDD video_out head bank.
        let fnw = get_tensor(tensors, "final_layer.norm.weight");
        weight_group_add_vector(
            weights,
            &raw mut (*dit).final_norm,
            to_weight_tensor(fnw),
            0.0,
            0,
        );
        let faw = get_tensor(tensors, "final_layer.adaln_proj.linear.weight");
        let fab = get_tensor(tensors, "final_layer.adaln_proj.linear.bias");
        if faw.dtype != c_int::from(b'h')
            || faw.shape[0] != i64::from(DIT_FINAL_ADALN_OUT)
            || faw.shape[1] != i64::from(DIT_ADALN_RANK)
        {
            die_msg("unexpected final_layer.adaln_proj.linear.weight shape");
        }
        if (fab.dtype != c_int::from(b'b') && fab.dtype != c_int::from(b'h'))
            || fab.shape[0] != i64::from(DIT_FINAL_ADALN_OUT)
        {
            die_msg("unexpected final_layer.adaln_proj.linear.bias shape");
        }
        (*dit).final_adaln_bias_f16 = u32::from(fab.dtype == c_int::from(b'h'));
        weight_group_add_tensor(
            weights,
            &raw mut (*dit).final_adaln_w,
            to_weight_tensor(faw),
            0,
        );
        weight_group_add_tensor(
            weights,
            &raw mut (*dit).final_adaln_b,
            to_weight_tensor(fab),
            0,
        );

        let pdd_steps = (*dit).pdd_steps;
        let vow = get_tensor(tensors, "final_layer.video_out.weight");
        let vob = get_tensor(tensors, "final_layer.video_out.bias");
        let expected_out = i64::from(pdd_steps * DIT_PATCH_DIM);
        if vow.dtype != c_int::from(b'f')
            || vow.shape[0] != expected_out
            || vow.shape[1] != i64::from(DIT_DIM)
        {
            die_msg("unexpected final_layer.video_out.weight shape");
        }
        if vob.dtype != c_int::from(b'f') || vob.shape[0] != expected_out {
            die_msg("unexpected final_layer.video_out.bias shape");
        }
        let pw_param = PddHeadParam {
            tensor: vow,
            steps: pdd_steps,
            slice_floats: (DIT_PATCH_DIM as usize) * (DIT_DIM as usize),
        };
        let pb_param = PddHeadParam {
            tensor: vob,
            steps: pdd_steps,
            slice_floats: DIT_PATCH_DIM as usize,
        };
        weight_group_add_generated(
            weights,
            &raw mut (*dit).pdd_w,
            vow.size as usize,
            fill_pdd_head,
            (&raw const pw_param).cast::<c_void>(),
            size_of::<PddHeadParam>(),
        );
        weight_group_add_generated(
            weights,
            &raw mut (*dit).pdd_b,
            vob.size as usize,
            fill_pdd_head,
            (&raw const pb_param).cast::<c_void>(),
            size_of::<PddHeadParam>(),
        );

        // Optional unfolded FP32 audio_out head (present on FL2VA / REF2VA video DiT).
        if has_audio {
            let aow = get_tensor(tensors, "final_layer.audio_out.weight");
            let aob = get_tensor(tensors, "final_layer.audio_out.bias");
            let expected_aout = i64::from(pdd_steps * MINIMAX_H3_AUDIO_LATENT_CHANNELS);
            if aow.dtype != c_int::from(b'f')
                || aow.shape[0] != expected_aout
                || aow.shape[1] != i64::from(DIT_DIM)
            {
                die_msg("unexpected final_layer.audio_out.weight shape");
            }
            if aob.dtype != c_int::from(b'f') || aob.shape[0] != expected_aout {
                die_msg("unexpected final_layer.audio_out.bias shape");
            }
            let aw_param = PddHeadParam {
                tensor: aow,
                steps: pdd_steps,
                slice_floats: (MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize) * (DIT_DIM as usize),
            };
            let ab_param = PddHeadParam {
                tensor: aob,
                steps: pdd_steps,
                slice_floats: MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize,
            };
            weight_group_add_generated(
                weights,
                &raw mut (*dit).audio_out_w,
                aow.size as usize,
                fill_pdd_head,
                (&raw const aw_param).cast::<c_void>(),
                size_of::<PddHeadParam>(),
            );
            weight_group_add_generated(
                weights,
                &raw mut (*dit).audio_out_b,
                aob.size as usize,
                fill_pdd_head,
                (&raw const ab_param).cast::<c_void>(),
                size_of::<PddHeadParam>(),
            );
        }
    }
    dit
}

/// Frees the DiT handle, its weight group, workspace slot, and open safetensors file.
///
/// # Safety
/// `dit` must be null or a pointer returned by [`minimax_h3_dit_open`] with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_close(dit: *mut MinimaxH3Dit) {
    if dit.is_null() {
        return;
    }
    // SAFETY: Reclaims owned weight group, workspace slot, tensor index, and heap block once.
    unsafe {
        weight_group_free((*dit).weights);
        memory_slot_remove(&raw mut (*dit).workspace_slot);
        tensor_index_close((*dit).tensors);
        libc::free(dit.cast::<c_void>());
    }
}

/// Returns the DiT's weight group.
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_weights(dit: *mut MinimaxH3Dit) -> *mut WeightGroup {
    // SAFETY: Caller supplies a live `MinimaxH3Dit`.
    unsafe { (*dit).weights }
}

/// Returns the GPU bytes required to keep the DiT weights resident.
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_required_bytes(dit: *const MinimaxH3Dit) -> u64 {
    // SAFETY: Caller supplies a live `MinimaxH3Dit`.
    unsafe { weight_group_required_bytes((*dit).weights) }
}

/// Returns the GPU bytes currently resident for the DiT weights.
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_resident_bytes(dit: *const MinimaxH3Dit) -> u64 {
    // SAFETY: Caller supplies a live `MinimaxH3Dit`.
    unsafe { weight_group_resident_bytes((*dit).weights) }
}

/// Returns the number of PDD sampling steps configured by the checkpoint.
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_pdd_steps(dit: *const MinimaxH3Dit) -> c_int {
    // SAFETY: Caller supplies a live `MinimaxH3Dit`.
    unsafe { (*dit).pdd_steps }
}

/// Returns non-zero when the loaded DiT checkpoint includes the stereo audio patch embedder and
/// final audio velocity head (`FL2VA` / `REF2VA` video model).
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_has_audio(dit: *const MinimaxH3Dit) -> c_int {
    // SAFETY: Caller supplies a live `MinimaxH3Dit`.
    unsafe { (*dit).has_audio }
}

/// Rounds `frame_count` up to the MiniMax-H3 `17k + 5` video frame grid (minimum `5`).
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_align_frames(frame_count: c_int) -> c_int {
    let mut n = frame_count.max(VIDEO_FRAME_GRID_BASE);
    while n % VIDEO_FRAME_GRID_STEP != VIDEO_FRAME_GRID_BASE {
        n += 1;
    }
    n
}

/// Returns the video VAE latent temporal length (`5k + 2`) for `frame_count` video frames.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_latent_t(frame_count: c_int) -> c_int {
    if frame_count <= VIDEO_FRAME_GRID_BASE {
        return VIDEO_LATENT_GRID_BASE;
    }
    ((frame_count - VIDEO_FRAME_GRID_BASE) / VIDEO_FRAME_GRID_STEP) * VIDEO_LATENT_GRID_STEP
        + VIDEO_LATENT_GRID_BASE
}

/// Returns the 40 Hz audio latent frame count matching `frame_count` frames at 24 fps.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_audio_t(frame_count: c_int) -> c_int {
    let aligned = minimax_h3_video_align_frames(frame_count);
    let duration = f64::from(aligned) / f64::from(MINIMAX_H3_VIDEO_FPS);
    (duration * f64::from(MINIMAX_H3_AUDIO_LATENT_RATE)).round() as i64 as c_int
}

/// Maps `sigma` from flow shift `from_shift` onto flow shift `to_shift` via the shared base grid.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_time_shift_sigma(
    sigma: c_double,
    from_shift: c_double,
    to_shift: c_double,
) -> c_double {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    to_shift * base / (1.0 + (to_shift - 1.0) * base)
}

/// Loads the DiT weights into GPU memory if not already resident. Returns `1` on success or `0`
/// if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_load(dit: *mut MinimaxH3Dit) -> c_int {
    // SAFETY: Caller supplies a live `MinimaxH3Dit`.
    unsafe { weight_group_load((*dit).weights) }
}

/// Interpolates the rank-8 curve-form AdaLN time embedding for `t` in `[0, 1]`.
///
/// # Safety
/// `dit` must point to a live [`MinimaxH3Dit`], and `out` must point to `DIT_ADALN_RANK`
/// writable floats.
unsafe fn interp_t_emb(dit: *const MinimaxH3Dit, t: f64, out: *mut f32) {
    let clamped = t.clamp(0.0, 1.0);
    let pos = clamped * f64::from(DIT_ADALN_GRID - 1);
    let i0 = (pos.floor() as c_int).min(DIT_ADALN_GRID - 2) as usize;
    let frac = (pos - i0 as f64) as f32;
    // SAFETY: `i0 + 1 < DIT_ADALN_GRID` and `out` holds `DIT_ADALN_RANK` writable floats.
    unsafe {
        let row0 = (&raw const (*dit).adaln_t_table)
            .cast::<[f32; DIT_ADALN_RANK as usize]>()
            .add(i0)
            .cast::<f32>();
        let row1 = row0.add(DIT_ADALN_RANK as usize);
        for k in 0..(DIT_ADALN_RANK as usize) {
            let a = *row0.add(k);
            let b = *row1.add(k);
            *out.add(k) = a + frac * (b - a);
        }
    }
}

/// Fills area-normalized `(t, h, w)` coordinates for one latent frame's 2x2 patches.
///
/// # Safety
/// `dst_pos` must hold `(lat_h / 2) * (lat_w / 2) * 3` writable floats, with positive even
/// `lat_h` and `lat_w`.
unsafe fn fill_frame_positions(dst_pos: *mut f32, lat_h: c_int, lat_w: c_int, t_coord: f64) {
    let nh = (lat_h / DIT_PATCH_SIDE) as usize;
    let nw = (lat_w / DIT_PATCH_SIDE) as usize;
    let sqrt_area = (f64::from(lat_h) * f64::from(lat_w)).sqrt();
    let ratio_h = f64::from(lat_h) / sqrt_area;
    let ratio_w = f64::from(lat_w) / sqrt_area;
    let axes = MINIMAX_H3_POS_AXES as usize;
    let t_f32 = t_coord as f32;
    // SAFETY: Caller supplies `nh * nw * 3` writable floats at `dst_pos`.
    unsafe {
        for py in 0..nh {
            let ch = ((py as f64) * (ratio_h / nh as f64) + (1.0 - ratio_h) * CELL_CENTER)
                * DIT_ROPE_SPATIAL_SCALE;
            let ch_f32 = ch as f32;
            for px in 0..nw {
                let cw = ((px as f64) * (ratio_w / nw as f64) + (1.0 - ratio_w) * CELL_CENTER)
                    * DIT_ROPE_SPATIAL_SCALE;
                let p = dst_pos.add((py * nw + px) * axes);
                *p = t_f32;
                *p.add(1) = ch_f32;
                *p.add(2) = cw as f32;
            }
        }
    }
}

/// Patchifies channel-first latent `[24, orig_h, orig_w]` (zero-padded to even `lat_h x lat_w`)
/// into `[(lat_h / 2) * (lat_w / 2), 96]` patch rows.
///
/// # Safety
/// `z` must hold `24 * orig_h * orig_w` readable floats and `out_rows` must hold
/// `(lat_h / 2) * (lat_w / 2) * 96` writable floats.
unsafe fn patchify_latent(
    z: *const f32,
    orig_h: c_int,
    orig_w: c_int,
    lat_h: c_int,
    lat_w: c_int,
    out_rows: *mut f32,
) {
    let nh = (lat_h / DIT_PATCH_SIDE) as usize;
    let nw = (lat_w / DIT_PATCH_SIDE) as usize;
    let oh = orig_h as usize;
    let ow = orig_w as usize;
    let plane = oh * ow;
    let side = DIT_PATCH_SIDE as usize;
    let area = DIT_PATCH_AREA as usize;
    let pdim = DIT_PATCH_DIM as usize;
    let channels = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
    // SAFETY: Caller supplies sized non-overlapping `z` and `out_rows` buffers.
    unsafe {
        for py in 0..nh {
            for px in 0..nw {
                let row = out_rows.add((py * nw + px) * pdim);
                for c in 0..channels {
                    let zc = z.add(c * plane);
                    for dy in 0..side {
                        let y = py * side + dy;
                        for dx in 0..side {
                            let x = px * side + dx;
                            let v = if y < oh && x < ow {
                                *zc.add(y * ow + x)
                            } else {
                                0.0
                            };
                            *row.add(c * area + dy * side + dx) = v;
                        }
                    }
                }
            }
        }
    }
}

/// Unpatchifies `[(lat_h / 2) * (lat_w / 2), 96]` velocity rows and applies the Euler update
/// `z += dt * out` onto channel-first `[24, orig_h, orig_w]`.
///
/// # Safety
/// `rows` must hold `(lat_h / 2) * (lat_w / 2) * 96` readable floats and `z` must hold
/// `24 * orig_h * orig_w` writable floats.
unsafe fn unpatchify_euler_step(
    rows: *const f32,
    orig_h: c_int,
    orig_w: c_int,
    lat_h: c_int,
    lat_w: c_int,
    dt: f32,
    z: *mut f32,
) {
    let nh = (lat_h / DIT_PATCH_SIDE) as usize;
    let nw = (lat_w / DIT_PATCH_SIDE) as usize;
    let oh = orig_h as usize;
    let ow = orig_w as usize;
    let plane = oh * ow;
    let side = DIT_PATCH_SIDE as usize;
    let area = DIT_PATCH_AREA as usize;
    let pdim = DIT_PATCH_DIM as usize;
    let channels = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
    // SAFETY: Caller supplies sized non-overlapping `rows` and `z` buffers.
    unsafe {
        for py in 0..nh {
            for px in 0..nw {
                let row = rows.add((py * nw + px) * pdim);
                for c in 0..channels {
                    let zc = z.add(c * plane);
                    for dy in 0..side {
                        let y = py * side + dy;
                        if y >= oh {
                            continue;
                        }
                        for dx in 0..side {
                            let x = px * side + dx;
                            if x >= ow {
                                continue;
                            }
                            *zc.add(y * ow + x) += dt * *row.add(c * area + dy * side + dx);
                        }
                    }
                }
            }
        }
    }
}

/// Frees all transient sampling workspace buffers (`qkv` and `attn_out` alias `fc1_out` and
/// `fc1_mid` and are not freed separately).
///
/// # Safety
/// `ws` must point to an initialized [`DitWorkspace`].
unsafe fn free_dit_workspace(ws: *mut DitWorkspace) {
    // SAFETY: Each `gpu_free` targets a distinct owned `Buf` inside `ws`.
    unsafe {
        gpu_free(&raw mut (*ws).audio_out);
        gpu_free(&raw mut (*ws).audio_in);
        gpu_free(&raw mut (*ws).patch_out);
        gpu_free(&raw mut (*ws).patch_in);
        gpu_free(&raw mut (*ws).pos);
        gpu_free(&raw mut (*ws).final_audio_mod_rows);
        gpu_free(&raw mut (*ws).final_mod_rows);
        gpu_free(&raw mut (*ws).mod_rows);
        gpu_free(&raw mut (*ws).mod_buf);
        gpu_free(&raw mut (*ws).t_emb);
        gpu_free(&raw mut (*ws).fc1_mid);
        gpu_free(&raw mut (*ws).fc1_out);
        gpu_free(&raw mut (*ws).vh);
        gpu_free(&raw mut (*ws).kh);
        gpu_free(&raw mut (*ws).qh);
        gpu_free(&raw mut (*ws).lora_mid);
        gpu_free(&raw mut (*ws).xscale);
        gpu_free(&raw mut (*ws).xq);
        gpu_free(&raw mut (*ws).xb);
        gpu_free(&raw mut (*ws).norm);
        gpu_free(&raw mut (*ws).h);
        gpu_free(&raw mut (*ws).text_refined);
        (*ws).qkv = Buf::default();
        (*ws).attn_out = Buf::default();
    }
}

/// Computes exact transient workspace bytes for either image or video sampling.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
unsafe fn dit_workspace_bytes_impl(
    text_len: c_int,
    total_vis: c_int,
    target_video_rows: c_int,
    total_audio: c_int,
    target_audio_rows: c_int,
    max_t_rows: c_int,
    lora: *const MinimaxH3Lora,
) -> u64 {
    let seq_len = text_len + total_vis + total_audio;
    let seq_u = seq_len as u64;
    let text_u = text_len as u64;
    let padded_seq = seq_u.next_multiple_of(u64::from(TILE_M));
    let padded_seq_i8 = seq_u.next_multiple_of(u64::from(TILE_M_I8));
    let padded_text = text_u.next_multiple_of(u64::from(TILE_M));
    let xb_rows = if lora.is_null() {
        padded_text
    } else {
        padded_seq
    };
    let f32_b = size_of::<f32>() as u64;
    let u16_b = size_of::<u16>() as u64;
    let u32_b = size_of::<u32>() as u64;
    let mut bytes = 0u64;
    bytes += text_u * (DIT_DIM as u64) * f32_b;
    bytes += STREAM_BUFFERS * seq_u * (DIT_DIM as u64) * f32_b;
    bytes += xb_rows * (DIT_FFN_DIM as u64) * u16_b;
    bytes += padded_seq_i8 * (DIT_FFN_DIM as u64);
    bytes += seq_u * f32_b;
    // SAFETY: Caller guarantees `lora` is null or points to a live `MinimaxH3Lora`.
    bytes += unsafe { minimax_h3_lora_workspace_bytes(lora, seq_len) };
    bytes += (MINIMAX_H3_QKV_PARTS as u64)
        * (DIT_HEADS as u64)
        * padded_seq
        * (DIT_HEAD_DIM as u64)
        * u16_b;
    bytes += seq_u * (DIT_FC1_WIDTH as u64) * f32_b;
    bytes += seq_u * (DIT_FFN_DIM as u64) * f32_b;
    bytes += (max_t_rows as u64) * (DIT_ADALN_RANK as u64) * f32_b;
    bytes += (max_t_rows as u64) * (DIT_ADALN_OUT as u64) * f32_b;
    bytes += seq_u * u32_b;
    bytes += (target_video_rows as u64) * u32_b;
    bytes += (target_audio_rows as u64) * u32_b;
    bytes += seq_u * (MINIMAX_H3_POS_AXES as u64) * f32_b;
    bytes += (total_vis as u64) * (DIT_PATCH_DIM as u64) * f32_b;
    bytes += (target_video_rows as u64) * (DIT_PATCH_DIM as u64) * f32_b;
    bytes += (total_audio as u64) * (MINIMAX_H3_AUDIO_LATENT_CHANNELS as u64) * f32_b;
    bytes += (target_audio_rows as u64) * (MINIMAX_H3_AUDIO_LATENT_CHANNELS as u64) * f32_b;
    bytes
}

/// Returns the GPU workspace bytes needed by one image sampling call for `text_len` prompt
/// tokens, `ref_patches` reference patches, and `target_patches` canvas patches.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_dit_workspace_bytes(
    text_len: c_int,
    ref_patches: c_int,
    target_patches: c_int,
) -> u64 {
    // SAFETY: Null `lora` requires no dereference.
    unsafe {
        dit_workspace_bytes_impl(
            text_len,
            ref_patches + target_patches,
            target_patches,
            0,
            0,
            DIT_IMAGE_MAX_T_ROWS as c_int,
            ptr::null(),
        )
    }
}

/// Returns the GPU workspace bytes needed by one audio-video DiT sampling run for the given
/// packed token counts and optional BF16 LoRA adapter.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_video_workspace_bytes(
    text_len: c_int,
    total_vis: c_int,
    target_video_rows: c_int,
    total_audio: c_int,
    target_audio_rows: c_int,
    lora: *const MinimaxH3Lora,
) -> u64 {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        dit_workspace_bytes_impl(
            text_len,
            total_vis,
            target_video_rows,
            total_audio,
            target_audio_rows,
            DIT_VIDEO_MAX_T_ROWS as c_int,
            lora,
        )
    }
}

/// Allocates transient sampling workspace buffers for the packed sequence, returning `false` on
/// refusal. Attention `qkv` and `attn_out` alias `fc1_out` and `fc1_mid`.
///
/// # Safety
/// `dit` must be live, `lora` null or live, and `ws` writable.
#[allow(clippy::too_many_arguments)]
unsafe fn alloc_dit_workspace(
    dit: *mut MinimaxH3Dit,
    text_len: c_int,
    total_vis: c_int,
    target_video_rows: c_int,
    total_audio: c_int,
    target_audio_rows: c_int,
    max_t_rows: c_int,
    lora: *const MinimaxH3Lora,
    ws: *mut DitWorkspace,
) -> bool {
    // SAFETY: Initializes every `Buf` under `dit.workspace_slot`.
    unsafe {
        *ws = DitWorkspace::default();
        let seq_len = text_len + total_vis + total_audio;
        let seq_u = seq_len as usize;
        let text_u = text_len as usize;
        let padded_seq = (seq_len as u32).next_multiple_of(TILE_M) as usize;
        let padded_seq_i8 = (seq_len as u32).next_multiple_of(TILE_M_I8) as usize;
        let padded_text = (text_len as u32).next_multiple_of(TILE_M) as usize;
        let xb_rows = if lora.is_null() {
            padded_text
        } else {
            padded_seq
        };
        let lora_mid_bytes = minimax_h3_lora_workspace_bytes(lora, seq_len) as usize;
        let gpu = (*dit).gpu;
        let slot = &raw mut (*dit).workspace_slot;

        (*ws).text_refined =
            gpu_try_alloc_required(gpu, slot, text_u * (DIT_DIM as usize) * size_of::<f32>());
        (*ws).h = gpu_try_alloc_required(gpu, slot, seq_u * (DIT_DIM as usize) * size_of::<f32>());
        (*ws).norm =
            gpu_try_alloc_required(gpu, slot, seq_u * (DIT_DIM as usize) * size_of::<f32>());
        (*ws).xb = gpu_try_alloc_required(
            gpu,
            slot,
            xb_rows * (DIT_FFN_DIM as usize) * size_of::<u16>(),
        );
        (*ws).xq = gpu_try_alloc_required(gpu, slot, padded_seq_i8 * (DIT_FFN_DIM as usize));
        (*ws).xscale = gpu_try_alloc_required(gpu, slot, seq_u * size_of::<f32>());
        if lora_mid_bytes > 0 {
            (*ws).lora_mid = gpu_try_alloc_required(gpu, slot, lora_mid_bytes);
        }
        let head_bytes =
            (DIT_HEADS as usize) * padded_seq * (DIT_HEAD_DIM as usize) * size_of::<u16>();
        (*ws).qh = gpu_try_alloc_required(gpu, slot, head_bytes);
        (*ws).kh = gpu_try_alloc_required(gpu, slot, head_bytes);
        (*ws).vh = gpu_try_alloc_required(gpu, slot, head_bytes);
        (*ws).fc1_out = gpu_try_alloc_required(
            gpu,
            slot,
            seq_u * (DIT_FC1_WIDTH as usize) * size_of::<f32>(),
        );
        (*ws).fc1_mid =
            gpu_try_alloc_required(gpu, slot, seq_u * (DIT_FFN_DIM as usize) * size_of::<f32>());
        (*ws).qkv = (*ws).fc1_out;
        (*ws).attn_out = (*ws).fc1_mid;
        (*ws).t_emb = gpu_try_alloc_required(
            gpu,
            slot,
            (max_t_rows as usize) * (DIT_ADALN_RANK as usize) * size_of::<f32>(),
        );
        (*ws).mod_buf = gpu_try_alloc_required(
            gpu,
            slot,
            (max_t_rows as usize) * (DIT_ADALN_OUT as usize) * size_of::<f32>(),
        );
        (*ws).mod_rows = gpu_try_alloc_required(gpu, slot, seq_u * size_of::<u32>());
        (*ws).final_mod_rows =
            gpu_try_alloc_required(gpu, slot, (target_video_rows as usize) * size_of::<u32>());
        if target_audio_rows > 0 {
            (*ws).final_audio_mod_rows =
                gpu_try_alloc_required(gpu, slot, (target_audio_rows as usize) * size_of::<u32>());
        }
        (*ws).pos = gpu_try_alloc_required(
            gpu,
            slot,
            seq_u * (MINIMAX_H3_POS_AXES as usize) * size_of::<f32>(),
        );
        (*ws).patch_in = gpu_try_alloc_required(
            gpu,
            slot,
            (total_vis as usize) * (DIT_PATCH_DIM as usize) * size_of::<f32>(),
        );
        (*ws).patch_out = gpu_try_alloc_required(
            gpu,
            slot,
            (target_video_rows as usize) * (DIT_PATCH_DIM as usize) * size_of::<f32>(),
        );
        if total_audio > 0 {
            (*ws).audio_in = gpu_try_alloc_required(
                gpu,
                slot,
                (total_audio as usize)
                    * (MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize)
                    * size_of::<f32>(),
            );
        }
        if target_audio_rows > 0 {
            (*ws).audio_out = gpu_try_alloc_required(
                gpu,
                slot,
                (target_audio_rows as usize)
                    * (MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize)
                    * size_of::<f32>(),
            );
        }

        let ok = (*ws).text_refined.is_valid()
            && (*ws).h.is_valid()
            && (*ws).norm.is_valid()
            && (*ws).xb.is_valid()
            && (*ws).xq.is_valid()
            && (*ws).xscale.is_valid()
            && (lora_mid_bytes == 0 || (*ws).lora_mid.is_valid())
            && (*ws).qh.is_valid()
            && (*ws).kh.is_valid()
            && (*ws).vh.is_valid()
            && (*ws).fc1_out.is_valid()
            && (*ws).fc1_mid.is_valid()
            && (*ws).t_emb.is_valid()
            && (*ws).mod_buf.is_valid()
            && (*ws).mod_rows.is_valid()
            && (*ws).final_mod_rows.is_valid()
            && (target_audio_rows <= 0 || (*ws).final_audio_mod_rows.is_valid())
            && (*ws).pos.is_valid()
            && (*ws).patch_in.is_valid()
            && (*ws).patch_out.is_valid()
            && (total_audio <= 0 || (*ws).audio_in.is_valid())
            && (target_audio_rows <= 0 || (*ws).audio_out.is_valid());
        if !ok {
            free_dit_workspace(ws);
        }
        ok
    }
}

/// Encodes FP32 `x` into padded BF16 `xb` and dispatches native BF16 matmul with optional bias.
///
/// # Safety
/// All pointers must reference live objects sized for `rows`.
unsafe fn run_bf16_linear(
    dit: *const MinimaxH3Dit,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    xb: *const Buf,
    lin: *const Bf16Lin,
    y: *const Buf,
    rows: c_int,
) {
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        let rows_u = rows as u32;
        let k_u = (*lin).k as u32;
        let n_u = (*lin).n as u32;
        let padded = rows_u.next_multiple_of(TILE_M);
        let xp = Bf16XParam {
            m: rows_u,
            k: k_u,
            lda: k_u,
            has_scale: 0,
        };
        gpu_select_kernel(cmd, (*dit).k_x_bf16);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*dit).rope_inv_freq, 0);
        gpu_bind_buffer(cmd, 2, xb, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const xp).cast::<c_void>(),
            size_of::<Bf16XParam>(),
        );
        gpu_run_kernel(
            cmd,
            (k_u / MINIMAX_H3_VEC4_WIDTH).div_ceil(GRID2D_THREADS),
            padded,
            1,
            GRID2D_THREADS,
            1,
            1,
        );

        let mp = Bf16MMParam {
            m: rows_u,
            n: n_u,
            k: k_u,
            ldy: n_u,
            has_bias: (*lin).has_bias as u32,
        };
        let bias_buf = if (*lin).has_bias != 0 {
            &raw const (*lin).bias
        } else {
            &raw const (*dit).rope_inv_freq
        };
        gpu_select_kernel(cmd, (*dit).k_mm_bf16);
        gpu_bind_buffer(cmd, 0, &raw const (*lin).w, 0);
        gpu_bind_buffer(cmd, 1, xb, 0);
        gpu_bind_buffer(cmd, 2, bias_buf, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const mp).cast::<c_void>(),
            size_of::<Bf16MMParam>(),
        );
        gpu_run_kernel(
            cmd,
            n_u.div_ceil(TILE_N),
            padded / TILE_M,
            1,
            MM_THREADS,
            1,
            1,
        );
    }
}

/// Encodes native INT8 matmul on already-rotated `xq` and `xscale` into `y` at byte offset `y_off`.
///
/// # Safety
/// All pointers must reference live objects sized for `rows` at `y_off`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_mm_int8_at(
    dit: *const MinimaxH3Dit,
    cmd: *mut GpuCommandBuffer,
    xq: *const Buf,
    xscale: *const Buf,
    lin: *const Int8Lin,
    y: *const Buf,
    y_off: usize,
    rows: c_int,
) {
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        let rows_u = rows as u32;
        let n_u = (*lin).n as u32;
        let k_u = (*lin).k as u32;
        let tiles_m = rows_u.div_ceil(TILE_M_I8);
        let tiles_n = n_u.div_ceil(TILE_N);
        let mp = Int8MMParam {
            m: rows_u,
            n: n_u,
            k: k_u,
            ldy: n_u,
            has_bias: 0,
        };
        gpu_select_kernel(cmd, (*dit).k_mm_int8);
        gpu_bind_buffer(cmd, 0, &raw const (*lin).w, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*lin).scale, 0);
        gpu_bind_buffer(cmd, 2, xq, 0);
        gpu_bind_buffer(cmd, 3, xscale, 0);
        gpu_bind_buffer(cmd, 4, &raw const (*dit).rope_inv_freq, 0);
        gpu_bind_buffer(cmd, 5, y, y_off);
        gpu_copy_bytes(
            cmd,
            6,
            (&raw const mp).cast::<c_void>(),
            size_of::<Int8MMParam>(),
        );
        gpu_run_kernel(cmd, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
    }
}

/// Encodes ConvRot Hadamard, per-row INT8 quantization, and native INT8 matmul for `rows`
/// starting at byte offsets `x_off` in `x` and `y_off` in `y`.
///
/// # Safety
/// All pointers must reference live objects sized for `rows` at the given offsets.
#[allow(clippy::too_many_arguments)]
unsafe fn run_convrot_linear_at(
    dit: *const MinimaxH3Dit,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    x_off: usize,
    xq: *const Buf,
    xscale: *const Buf,
    lin: *const Int8Lin,
    y: *const Buf,
    y_off: usize,
    rows: c_int,
) {
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        let rows_u = rows as u32;
        let k_u = (*lin).k as u32;
        let padded = rows_u.next_multiple_of(TILE_M_I8);
        let rp = ConvRotParam {
            m: rows_u,
            k: k_u,
            lda: k_u,
        };
        gpu_select_kernel(cmd, (*dit).k_convrot);
        gpu_bind_buffer(cmd, 0, x, x_off);
        gpu_bind_buffer(cmd, 1, xq, 0);
        gpu_bind_buffer(cmd, 2, xscale, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const rp).cast::<c_void>(),
            size_of::<ConvRotParam>(),
        );
        gpu_run_kernel(cmd, padded, 1, 1, CONVROT_THREADS, 1, 1);
        run_mm_int8_at(dit, cmd, xq, xscale, lin, y, y_off, rows);
    }
}

/// Encodes ConvRot Hadamard, per-row INT8 quantization, and native INT8 matmul at zero offsets.
///
/// # Safety
/// All pointers must reference live objects sized for `rows`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_convrot_linear(
    dit: *const MinimaxH3Dit,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    xq: *const Buf,
    xscale: *const Buf,
    lin: *const Int8Lin,
    y: *const Buf,
    rows: c_int,
) {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        run_convrot_linear_at(dit, cmd, x, 0, xq, xscale, lin, y, 0, rows);
    }
}

/// Encodes one tiled FP32 matmul with bias into `cmd`.
///
/// # Safety
/// All buffer pointers must reference live objects sized for the specified dimensions and offsets.
#[allow(clippy::too_many_arguments)]
unsafe fn run_f32_mm(
    dit: *const MinimaxH3Dit,
    cmd: *mut GpuCommandBuffer,
    w: *const Buf,
    w_off: usize,
    x: *const Buf,
    x_off: usize,
    b: *const Buf,
    b_off: usize,
    y: *const Buf,
    y_off: usize,
    rows: c_int,
    out_dim: c_int,
    in_dim: c_int,
) {
    let rows_u = rows as u32;
    let out_u = out_dim as u32;
    let in_u = in_dim as u32;
    let ep = F32MMParam {
        m: rows_u,
        n: out_u,
        k: in_u,
        ldy: out_u,
    };
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        gpu_select_kernel(cmd, (*dit).k_mm_f32);
        gpu_bind_buffer(cmd, 0, w, w_off);
        gpu_bind_buffer(cmd, 1, x, x_off);
        gpu_bind_buffer(cmd, 2, b, b_off);
        gpu_bind_buffer(cmd, 3, y, y_off);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const ep).cast::<c_void>(),
            size_of::<F32MMParam>(),
        );
        gpu_run_kernel(
            cmd,
            out_u.div_ceil(F32MM_TILE_N),
            rows_u.div_ceil(F32MM_TILE_M),
            1,
            F32MM_THREADS,
            1,
            1,
        );
    }
}

/// Picks how many 64-row tiles to dispatch in one contended command buffer from `remaining` tiles,
/// remaining turn `budget` in seconds, and measured GPU `sec_per_tile`.
fn pick_slice_tiles(remaining: c_int, budget: f64, sec_per_tile: f64) -> c_int {
    if remaining <= 1 {
        return remaining;
    }
    if sec_per_tile <= 0.0 || budget <= 0.0 {
        return 1;
    }
    let fit = (budget / sec_per_tile).floor();
    if fit < 1.0 {
        return 1;
    }
    if fit >= f64::from(remaining) {
        return remaining;
    }
    fit as c_int
}

/// Runs one INT8-ConvRot linear projection (plus optional BF16 LoRA) in adaptive 64-row tile
/// slices while contending, yielding between slices and updating `*sec_per_tile`. Returns `false`
/// if stopped.
///
/// # Safety
/// All non-optional pointers must be live and sized for `seq_len`; `lora`, `ltarget`, and `hooks`
/// may be null.
#[allow(clippy::too_many_arguments)]
unsafe fn run_convrot_linear_sliced(
    dit: *const MinimaxH3Dit,
    ws: *const DitWorkspace,
    x: *const Buf,
    lin: *const Int8Lin,
    lora: *const MinimaxH3Lora,
    ltarget: *const MinimaxH3LoraTarget,
    y: *const Buf,
    seq_len: c_int,
    hooks: *const MinimaxH3RunHooks,
    sec_per_tile: *mut f64,
) -> bool {
    let tile_i = TILE_M as c_int;
    let total_tiles = (seq_len + tile_i - 1) / tile_i;
    let mut tile_off = 0;
    // SAFETY: Uses raw pointers across cooperative `minimax_h3_gpu_wait` and yield hooks.
    unsafe {
        while tile_off < total_tiles {
            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            let rem_tiles = total_tiles - tile_off;
            let slice_tiles = if minimax_h3_hooks_contended(hooks) != 0 {
                pick_slice_tiles(
                    rem_tiles,
                    minimax_h3_hooks_turn_budget(hooks),
                    *sec_per_tile,
                )
            } else {
                rem_tiles
            };
            let row0 = tile_off * tile_i;
            let slice_rows = (slice_tiles * tile_i).min(seq_len - row0);
            let x_off = (row0 as usize) * ((*lin).k as usize) * size_of::<f32>();
            let y_off = (row0 as usize) * ((*lin).n as usize) * size_of::<f32>();

            let mut cmd = gpu_begin((*dit).gpu);
            run_convrot_linear_at(
                dit,
                &raw mut cmd,
                x,
                x_off,
                &raw const (*ws).xq,
                &raw const (*ws).xscale,
                lin,
                y,
                y_off,
                slice_rows,
            );
            if !ltarget.is_null() {
                minimax_h3_lora_apply_at(
                    lora,
                    &raw mut cmd,
                    ltarget,
                    x,
                    x_off,
                    &raw const (*ws).xb,
                    &raw const (*ws).lora_mid,
                    y,
                    y_off,
                    slice_rows,
                    0,
                );
            }
            let t0 = monotonic_seconds();
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait((*dit).gpu, cmd.number);
            let dt = monotonic_seconds() - t0;
            if dt > 0.0 {
                *sec_per_tile = dt / f64::from(slice_tiles);
            }
            minimax_h3_yield_hooks(hooks);
            tile_off += slice_tiles;
        }
    }
    true
}

/// Runs one FP32 linear projection in adaptive 64-row tile slices while contending, yielding
/// between slices and updating `*sec_per_tile`. Returns `false` if stopped.
///
/// # Safety
/// All non-hook pointers must be live and sized for `rows` at the given base offsets.
#[allow(clippy::too_many_arguments)]
unsafe fn run_f32_linear_sliced(
    dit: *const MinimaxH3Dit,
    w: *const Buf,
    w_off: usize,
    x: *const Buf,
    x_base_off: usize,
    b: *const Buf,
    b_off: usize,
    y: *const Buf,
    y_base_off: usize,
    rows: c_int,
    out_dim: c_int,
    in_dim: c_int,
    hooks: *const MinimaxH3RunHooks,
    sec_per_tile: *mut f64,
) -> bool {
    let tile_i = TILE_M as c_int;
    let total_tiles = (rows + tile_i - 1) / tile_i;
    let mut tile_off = 0;
    // SAFETY: Uses raw pointers across cooperative `minimax_h3_gpu_wait` and yield hooks.
    unsafe {
        while tile_off < total_tiles {
            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            let rem_tiles = total_tiles - tile_off;
            let slice_tiles = if minimax_h3_hooks_contended(hooks) != 0 {
                pick_slice_tiles(
                    rem_tiles,
                    minimax_h3_hooks_turn_budget(hooks),
                    *sec_per_tile,
                )
            } else {
                rem_tiles
            };
            let row0 = tile_off * tile_i;
            let slice_rows = (slice_tiles * tile_i).min(rows - row0);
            let x_off = x_base_off + (row0 as usize) * (in_dim as usize) * size_of::<f32>();
            let y_off = y_base_off + (row0 as usize) * (out_dim as usize) * size_of::<f32>();
            let mut cmd = gpu_begin((*dit).gpu);
            run_f32_mm(
                dit,
                &raw mut cmd,
                w,
                w_off,
                x,
                x_off,
                b,
                b_off,
                y,
                y_off,
                slice_rows,
                out_dim,
                in_dim,
            );
            let t0 = monotonic_seconds();
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait((*dit).gpu, cmd.number);
            let dt = monotonic_seconds() - t0;
            if dt > 0.0 {
                *sec_per_tile = dt / f64::from(slice_tiles);
            }
            minimax_h3_yield_hooks(hooks);
            tile_off += slice_tiles;
        }
    }
    true
}

/// Runs bidirectional 56-head DiT FlashAttention in adaptive 64-query-row tile slices while
/// contending, yielding between slices and updating `*sec_per_tile`. Returns `false` if stopped.
///
/// # Safety
/// `dit`, `ws`, and `sec_per_tile` must point to live objects; `hooks` may be null.
unsafe fn run_dit_attend_sliced(
    dit: *const MinimaxH3Dit,
    ws: *const DitWorkspace,
    seq_len: c_int,
    padded_seq: u32,
    hooks: *const MinimaxH3RunHooks,
    sec_per_tile: *mut f64,
) -> bool {
    let total_tiles = (padded_seq / TILE_M) as c_int;
    let mut tile_off = 0;
    // SAFETY: Uses raw pointers across cooperative `minimax_h3_gpu_wait` and yield hooks.
    unsafe {
        while tile_off < total_tiles {
            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            let rem_tiles = total_tiles - tile_off;
            let slice_tiles = if minimax_h3_hooks_contended(hooks) != 0 {
                pick_slice_tiles(
                    rem_tiles,
                    minimax_h3_hooks_turn_budget(hooks),
                    *sec_per_tile,
                )
            } else {
                rem_tiles
            };
            let ap = DitAttendParam {
                rows: seq_len as u32,
                padded: padded_seq,
                tile_offset: tile_off as u32,
                slice_tiles: slice_tiles as u32,
            };
            let mut cmd = gpu_begin((*dit).gpu);
            gpu_select_kernel(&raw mut cmd, (*dit).k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).qh, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).kh, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).vh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).attn_out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<DitAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (slice_tiles as u32) * (DIT_HEADS as u32),
                1,
                1,
                MM_THREADS,
                1,
                1,
            );
            let t0 = monotonic_seconds();
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait((*dit).gpu, cmd.number);
            let dt = monotonic_seconds() - t0;
            if dt > 0.0 {
                *sec_per_tile = dt / f64::from(slice_tiles);
            }
            minimax_h3_yield_hooks(hooks);
            tile_off += slice_tiles;
        }
    }
    true
}

/// Encodes `condition_proj` and the 2-layer BF16 token refiner once per sample, applying optional
/// BF16 LoRA deltas on the four projections per block.
///
/// # Safety
/// `dit`, `text_hidden`, and `ws` must point to live objects sized for `text_len`; `lora` may be
/// null.
unsafe fn run_token_refiner(
    dit: *mut MinimaxH3Dit,
    text_hidden: *const Buf,
    text_len: c_int,
    ws: *const DitWorkspace,
    lora: *const MinimaxH3Lora,
) {
    let text_u = text_len as u32;
    let padded = text_u.next_multiple_of(TILE_M);
    let count = text_u * (DIT_DIM as u32);
    let np = RmsNormParam {
        n: DIT_DIM as u32,
        eps: DIT_NORM_EPS,
    };
    let swp = SwigluChunkedParam {
        rows: text_u,
        inner: DIT_FFN_DIM as u32,
    };
    let hp = DitHeadsParam {
        rows: text_u,
        padded,
        use_rope: 0,
        eps: DIT_NORM_EPS,
    };
    let q_tiles = padded / TILE_M;
    let ap = DitAttendParam {
        rows: text_u,
        padded,
        tile_offset: 0,
        slice_tiles: q_tiles,
    };

    // SAFETY: All GPU buffers are live and sized for `text_len`.
    unsafe {
        let mut cmd = gpu_begin((*dit).gpu);
        run_bf16_linear(
            dit,
            &raw mut cmd,
            text_hidden,
            &raw const (*ws).xb,
            &raw const (*dit).condition_proj,
            &raw const (*ws).text_refined,
            text_len,
        );

        let refiner_ptr = (&raw const (*dit).refiner).cast::<RefinerBlock>();
        for i in 0..DIT_REFINER_LAYERS {
            let r = refiner_ptr.add(i as usize);
            let lb = minimax_h3_lora_refiner_block(lora, i);

            gpu_select_kernel(&raw mut cmd, (*dit).k_rmsnorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).text_refined, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*r).norm1, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const np).cast::<c_void>(),
                size_of::<RmsNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, text_u, 1, 1, NORM_THREADS, 1, 1);

            run_bf16_linear(
                dit,
                &raw mut cmd,
                &raw const (*ws).norm,
                &raw const (*ws).xb,
                &raw const (*r).qkv_proj,
                &raw const (*ws).qkv,
                text_len,
            );
            if !lb.is_null() {
                minimax_h3_lora_apply(
                    lora,
                    &raw mut cmd,
                    &raw const (*lb).qkv_proj,
                    &raw const (*ws).norm,
                    &raw const (*ws).xb,
                    &raw const (*ws).lora_mid,
                    &raw const (*ws).qkv,
                    text_len,
                    1,
                );
            }

            gpu_select_kernel(&raw mut cmd, (*dit).k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).qkv, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*r).q_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*r).k_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).pos, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*dit).rope_inv_freq, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const (*ws).qh, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const (*ws).kh, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const (*ws).vh, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                8,
                (&raw const hp).cast::<c_void>(),
                size_of::<DitHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (MINIMAX_H3_QKV_PARTS * DIT_HEADS) as u32,
                padded,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*dit).k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).qh, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).kh, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).vh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).attn_out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<DitAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                q_tiles * (DIT_HEADS as u32),
                1,
                1,
                MM_THREADS,
                1,
                1,
            );

            run_bf16_linear(
                dit,
                &raw mut cmd,
                &raw const (*ws).attn_out,
                &raw const (*ws).xb,
                &raw const (*r).out_proj,
                &raw const (*ws).norm,
                text_len,
            );
            if !lb.is_null() {
                minimax_h3_lora_apply(
                    lora,
                    &raw mut cmd,
                    &raw const (*lb).out_proj,
                    &raw const (*ws).attn_out,
                    &raw const (*ws).xb,
                    &raw const (*ws).lora_mid,
                    &raw const (*ws).norm,
                    text_len,
                    1,
                );
            }

            gpu_select_kernel(&raw mut cmd, (*dit).k_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).text_refined, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const count).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                count.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*dit).k_rmsnorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).text_refined, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*r).norm2, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const np).cast::<c_void>(),
                size_of::<RmsNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, text_u, 1, 1, NORM_THREADS, 1, 1);

            run_bf16_linear(
                dit,
                &raw mut cmd,
                &raw const (*ws).norm,
                &raw const (*ws).xb,
                &raw const (*r).fc1,
                &raw const (*ws).fc1_out,
                text_len,
            );
            if !lb.is_null() {
                minimax_h3_lora_apply(
                    lora,
                    &raw mut cmd,
                    &raw const (*lb).fc1,
                    &raw const (*ws).norm,
                    &raw const (*ws).xb,
                    &raw const (*ws).lora_mid,
                    &raw const (*ws).fc1_out,
                    text_len,
                    1,
                );
            }

            gpu_select_kernel(&raw mut cmd, (*dit).k_swiglu_chunked);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).fc1_out, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).fc1_mid, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const swp).cast::<c_void>(),
                size_of::<SwigluChunkedParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (DIT_FFN_DIM as u32) / GRID2D_THREADS,
                text_u,
                1,
                GRID2D_THREADS,
                1,
                1,
            );

            run_bf16_linear(
                dit,
                &raw mut cmd,
                &raw const (*ws).fc1_mid,
                &raw const (*ws).xb,
                &raw const (*r).fc2,
                &raw const (*ws).norm,
                text_len,
            );
            if !lb.is_null() {
                minimax_h3_lora_apply(
                    lora,
                    &raw mut cmd,
                    &raw const (*lb).fc2,
                    &raw const (*ws).fc1_mid,
                    &raw const (*ws).xb,
                    &raw const (*ws).lora_mid,
                    &raw const (*ws).norm,
                    text_len,
                    1,
                );
            }

            gpu_select_kernel(&raw mut cmd, (*dit).k_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).text_refined, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const count).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                count.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );
        }

        // `token_refiner.final_norm` writes into `norm`, then copies back into `text_refined`.
        gpu_select_kernel(&raw mut cmd, (*dit).k_rmsnorm);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).text_refined, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).refiner_final_norm, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).norm, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const np).cast::<c_void>(),
            size_of::<RmsNormParam>(),
        );
        gpu_run_kernel(&raw mut cmd, text_u, 1, 1, NORM_THREADS, 1, 1);

        gpu_commit(&raw mut cmd);
        minimax_h3_gpu_wait((*dit).gpu, cmd.number);
        ptr::copy_nonoverlapping(
            (*ws).norm.ptr,
            (*ws).text_refined.ptr,
            (count as usize) * size_of::<f32>(),
        );
    }
}

/// Encodes one complete INT8-ConvRot DiT block (with optional BF16 LoRA) into `cmd` as a single
/// command buffer, using fused norm+modulation+ConvRot and SwiGLU+ConvRot when `lb` is null.
///
/// # Safety
/// `dit`, `cmd`, `ws`, and `b` must be live; `lora` and `lb` may be null.
#[allow(clippy::too_many_arguments)]
unsafe fn encode_dit_block_full(
    dit: *const MinimaxH3Dit,
    cmd: *mut GpuCommandBuffer,
    ws: *const DitWorkspace,
    b: *const DitBlock,
    lora: *const MinimaxH3Lora,
    lb: *const MinimaxH3LoraBlock,
    seq_len: c_int,
    padded_seq: u32,
    num_t: u32,
) {
    let seq_u = seq_len as u32;
    let padded_i8 = seq_u.next_multiple_of(TILE_M_I8);
    let msa_norm_p = DitNormModParam {
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        shift_off: OFF_SHIFT_MSA,
        scale_off: OFF_SCALE_MSA,
        eps: DIT_NORM_EPS,
    };
    let mlp_norm_p = DitNormModParam {
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        shift_off: OFF_SHIFT_MLP,
        scale_off: OFF_SCALE_MLP,
        eps: DIT_NORM_EPS,
    };
    let msa_rot_p = DitNormModConvRotParam {
        m: seq_u,
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        shift_off: OFF_SHIFT_MSA,
        scale_off: OFF_SCALE_MSA,
        eps: DIT_NORM_EPS,
    };
    let mlp_rot_p = DitNormModConvRotParam {
        m: seq_u,
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        shift_off: OFF_SHIFT_MLP,
        scale_off: OFF_SCALE_MLP,
        eps: DIT_NORM_EPS,
    };
    let msa_gate_p = DitGateAddParam {
        rows: seq_u,
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        gate_off: OFF_GATE_MSA,
    };
    let mlp_gate_p = DitGateAddParam {
        rows: seq_u,
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        gate_off: OFF_GATE_MLP,
    };
    let heads_p = DitHeadsParam {
        rows: seq_u,
        padded: padded_seq,
        use_rope: 1,
        eps: DIT_NORM_EPS,
    };
    let q_tiles = padded_seq / TILE_M;
    let attend_p = DitAttendParam {
        rows: seq_u,
        padded: padded_seq,
        tile_offset: 0,
        slice_tiles: q_tiles,
    };
    let swiglu_p = SwigluChunkedParam {
        rows: seq_u,
        inner: DIT_FFN_DIM as u32,
    };
    let swiglu_rot_p = SwigluConvRotParam {
        m: seq_u,
        k: DIT_FFN_DIM as u32,
    };

    // SAFETY: Caller supplies live buffers, weights, and an active command buffer.
    unsafe {
        let block_adaln_p = DitAdalnParam {
            num_t,
            out_dim: DIT_ADALN_OUT as u32,
            bias_f16: (*b).adaln_bias_f16,
        };
        gpu_select_kernel(cmd, (*dit).k_adaln);
        gpu_bind_buffer(cmd, 0, &raw const (*b).adaln_w, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*b).adaln_b, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*ws).t_emb, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*ws).mod_buf, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const block_adaln_p).cast::<c_void>(),
            size_of::<DitAdalnParam>(),
        );
        gpu_run_kernel(
            cmd,
            (DIT_ADALN_OUT as u32).div_ceil(ELEM_THREADS),
            num_t,
            1,
            ELEM_THREADS,
            1,
            1,
        );

        if lb.is_null() {
            gpu_select_kernel(cmd, (*dit).k_norm_mod_convrot);
            gpu_bind_buffer(cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*b).norm1, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*ws).xq, 0);
            gpu_bind_buffer(cmd, 5, &raw const (*ws).xscale, 0);
            gpu_copy_bytes(
                cmd,
                6,
                (&raw const msa_rot_p).cast::<c_void>(),
                size_of::<DitNormModConvRotParam>(),
            );
            gpu_run_kernel(cmd, padded_i8, 1, 1, CONVROT_THREADS, 1, 1);
            run_mm_int8_at(
                dit,
                cmd,
                &raw const (*ws).xq,
                &raw const (*ws).xscale,
                &raw const (*b).qkv_proj,
                &raw const (*ws).qkv,
                0,
                seq_len,
            );
        } else {
            gpu_select_kernel(cmd, (*dit).k_norm_mod);
            gpu_bind_buffer(cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*b).norm1, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                cmd,
                5,
                (&raw const msa_norm_p).cast::<c_void>(),
                size_of::<DitNormModParam>(),
            );
            gpu_run_kernel(cmd, seq_u, 1, 1, NORM_THREADS, 1, 1);

            run_convrot_linear(
                dit,
                cmd,
                &raw const (*ws).norm,
                &raw const (*ws).xq,
                &raw const (*ws).xscale,
                &raw const (*b).qkv_proj,
                &raw const (*ws).qkv,
                seq_len,
            );
            minimax_h3_lora_apply(
                lora,
                cmd,
                &raw const (*lb).qkv_proj,
                &raw const (*ws).norm,
                &raw const (*ws).xb,
                &raw const (*ws).lora_mid,
                &raw const (*ws).qkv,
                seq_len,
                0,
            );
        }

        gpu_select_kernel(cmd, (*dit).k_heads);
        gpu_bind_buffer(cmd, 0, &raw const (*ws).qkv, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*b).q_norm, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*b).k_norm, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*ws).pos, 0);
        gpu_bind_buffer(cmd, 4, &raw const (*dit).rope_inv_freq, 0);
        gpu_bind_buffer(cmd, 5, &raw const (*ws).qh, 0);
        gpu_bind_buffer(cmd, 6, &raw const (*ws).kh, 0);
        gpu_bind_buffer(cmd, 7, &raw const (*ws).vh, 0);
        gpu_copy_bytes(
            cmd,
            8,
            (&raw const heads_p).cast::<c_void>(),
            size_of::<DitHeadsParam>(),
        );
        gpu_run_kernel(
            cmd,
            (MINIMAX_H3_QKV_PARTS * DIT_HEADS) as u32,
            padded_seq,
            1,
            HEADS_THREADS,
            1,
            1,
        );

        gpu_select_kernel(cmd, (*dit).k_attend);
        gpu_bind_buffer(cmd, 0, &raw const (*ws).qh, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*ws).kh, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*ws).vh, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*ws).attn_out, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const attend_p).cast::<c_void>(),
            size_of::<DitAttendParam>(),
        );
        gpu_run_kernel(cmd, q_tiles * (DIT_HEADS as u32), 1, 1, MM_THREADS, 1, 1);

        run_convrot_linear(
            dit,
            cmd,
            &raw const (*ws).attn_out,
            &raw const (*ws).xq,
            &raw const (*ws).xscale,
            &raw const (*b).out_proj,
            &raw const (*ws).norm,
            seq_len,
        );
        if !lb.is_null() {
            minimax_h3_lora_apply(
                lora,
                cmd,
                &raw const (*lb).out_proj,
                &raw const (*ws).attn_out,
                &raw const (*ws).xb,
                &raw const (*ws).lora_mid,
                &raw const (*ws).norm,
                seq_len,
                0,
            );
        }

        gpu_select_kernel(cmd, (*dit).k_gate_add);
        gpu_bind_buffer(cmd, 0, &raw const (*ws).h, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*ws).norm, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*ws).mod_buf, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*ws).mod_rows, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const msa_gate_p).cast::<c_void>(),
            size_of::<DitGateAddParam>(),
        );
        gpu_run_kernel(
            cmd,
            (DIT_DIM as u32).div_ceil(GRID2D_THREADS),
            seq_u,
            1,
            GRID2D_THREADS,
            1,
            1,
        );

        if lb.is_null() {
            gpu_select_kernel(cmd, (*dit).k_norm_mod_convrot);
            gpu_bind_buffer(cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*b).norm2, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*ws).xq, 0);
            gpu_bind_buffer(cmd, 5, &raw const (*ws).xscale, 0);
            gpu_copy_bytes(
                cmd,
                6,
                (&raw const mlp_rot_p).cast::<c_void>(),
                size_of::<DitNormModConvRotParam>(),
            );
            gpu_run_kernel(cmd, padded_i8, 1, 1, CONVROT_THREADS, 1, 1);
            run_mm_int8_at(
                dit,
                cmd,
                &raw const (*ws).xq,
                &raw const (*ws).xscale,
                &raw const (*b).fc1,
                &raw const (*ws).fc1_out,
                0,
                seq_len,
            );

            gpu_select_kernel(cmd, (*dit).k_swiglu_convrot);
            gpu_bind_buffer(cmd, 0, &raw const (*ws).fc1_out, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*ws).xq, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*ws).xscale, 0);
            gpu_copy_bytes(
                cmd,
                3,
                (&raw const swiglu_rot_p).cast::<c_void>(),
                size_of::<SwigluConvRotParam>(),
            );
            gpu_run_kernel(cmd, padded_i8, 1, 1, CONVROT_THREADS, 1, 1);
            run_mm_int8_at(
                dit,
                cmd,
                &raw const (*ws).xq,
                &raw const (*ws).xscale,
                &raw const (*b).fc2,
                &raw const (*ws).norm,
                0,
                seq_len,
            );
        } else {
            gpu_select_kernel(cmd, (*dit).k_norm_mod);
            gpu_bind_buffer(cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*b).norm2, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                cmd,
                5,
                (&raw const mlp_norm_p).cast::<c_void>(),
                size_of::<DitNormModParam>(),
            );
            gpu_run_kernel(cmd, seq_u, 1, 1, NORM_THREADS, 1, 1);

            run_convrot_linear(
                dit,
                cmd,
                &raw const (*ws).norm,
                &raw const (*ws).xq,
                &raw const (*ws).xscale,
                &raw const (*b).fc1,
                &raw const (*ws).fc1_out,
                seq_len,
            );
            minimax_h3_lora_apply(
                lora,
                cmd,
                &raw const (*lb).fc1,
                &raw const (*ws).norm,
                &raw const (*ws).xb,
                &raw const (*ws).lora_mid,
                &raw const (*ws).fc1_out,
                seq_len,
                0,
            );

            gpu_select_kernel(cmd, (*dit).k_swiglu_chunked);
            gpu_bind_buffer(cmd, 0, &raw const (*ws).fc1_out, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*ws).fc1_mid, 0);
            gpu_copy_bytes(
                cmd,
                2,
                (&raw const swiglu_p).cast::<c_void>(),
                size_of::<SwigluChunkedParam>(),
            );
            gpu_run_kernel(
                cmd,
                (DIT_FFN_DIM as u32) / GRID2D_THREADS,
                seq_u,
                1,
                GRID2D_THREADS,
                1,
                1,
            );

            run_convrot_linear(
                dit,
                cmd,
                &raw const (*ws).fc1_mid,
                &raw const (*ws).xq,
                &raw const (*ws).xscale,
                &raw const (*b).fc2,
                &raw const (*ws).norm,
                seq_len,
            );
            minimax_h3_lora_apply(
                lora,
                cmd,
                &raw const (*lb).fc2,
                &raw const (*ws).fc1_mid,
                &raw const (*ws).xb,
                &raw const (*ws).lora_mid,
                &raw const (*ws).norm,
                seq_len,
                0,
            );
        }

        gpu_select_kernel(cmd, (*dit).k_gate_add);
        gpu_bind_buffer(cmd, 0, &raw const (*ws).h, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*ws).norm, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*ws).mod_buf, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*ws).mod_rows, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const mlp_gate_p).cast::<c_void>(),
            size_of::<DitGateAddParam>(),
        );
        gpu_run_kernel(
            cmd,
            (DIT_DIM as u32).div_ceil(GRID2D_THREADS),
            seq_u,
            1,
            GRID2D_THREADS,
            1,
            1,
        );
    }
}

/// Runs the 50 INT8-ConvRot DiT blocks (with optional runtime BF16 LoRA deltas).
///
/// Submits pipelined single-command-buffer blocks when solo, and drains and slices heavy stages
/// to the measured turn budget when sharing the GPU. Updates `*prev_cmd` to the last committed
/// unawaited command buffer number (`0` when drained). Returns `false` if stopped.
///
/// # Safety
/// `dit`, `ws`, `pace`, and `prev_cmd` must point to live objects; `lora` and `hooks` may be null.
#[allow(clippy::too_many_arguments)]
unsafe fn run_dit_blocks(
    dit: *const MinimaxH3Dit,
    ws: *const DitWorkspace,
    seq_len: c_int,
    num_t: u32,
    lora: *const MinimaxH3Lora,
    hooks: *const MinimaxH3RunHooks,
    pace: *mut DitSlicePace,
    prev_cmd: *mut u64,
) -> bool {
    let seq_u = seq_len as u32;
    let padded_seq = seq_u.next_multiple_of(TILE_M);
    let total_tiles = (padded_seq / TILE_M) as c_int;
    let msa_norm_p = DitNormModParam {
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        shift_off: OFF_SHIFT_MSA,
        scale_off: OFF_SCALE_MSA,
        eps: DIT_NORM_EPS,
    };
    let mlp_norm_p = DitNormModParam {
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        shift_off: OFF_SHIFT_MLP,
        scale_off: OFF_SCALE_MLP,
        eps: DIT_NORM_EPS,
    };
    let msa_gate_p = DitGateAddParam {
        rows: seq_u,
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        gate_off: OFF_GATE_MSA,
    };
    let mlp_gate_p = DitGateAddParam {
        rows: seq_u,
        dim: DIT_DIM as u32,
        mod_stride: DIT_ADALN_STRIDE as u32,
        gate_off: OFF_GATE_MLP,
    };
    let heads_p = DitHeadsParam {
        rows: seq_u,
        padded: padded_seq,
        use_rope: 1,
        eps: DIT_NORM_EPS,
    };
    let swiglu_p = SwigluChunkedParam {
        rows: seq_u,
        inner: DIT_FFN_DIM as u32,
    };

    // SAFETY: Uses raw pointers throughout so cooperative waits and yields never alias `&mut`.
    unsafe {
        let gpu = (*dit).gpu;
        let blocks_ptr = (&raw const (*dit).blocks).cast::<DitBlock>();
        for i in 0..DIT_LAYERS {
            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            let b = blocks_ptr.add(i as usize);
            let lb = minimax_h3_lora_dit_block(lora, i);
            if minimax_h3_hooks_contended(hooks) == 0 {
                let mut cmd = gpu_begin(gpu);
                encode_dit_block_full(
                    dit,
                    &raw mut cmd,
                    ws,
                    b,
                    lora,
                    lb,
                    seq_len,
                    padded_seq,
                    num_t,
                );
                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait_hooks(gpu, *prev_cmd, hooks);
                *prev_cmd = cmd.number;
                continue;
            }

            if *prev_cmd != 0 {
                minimax_h3_gpu_wait_hooks(gpu, *prev_cmd, hooks);
                *prev_cmd = 0;
                if minimax_h3_should_stop(hooks) != 0 {
                    return false;
                }
                if minimax_h3_hooks_contended(hooks) == 0 {
                    let mut cmd = gpu_begin(gpu);
                    encode_dit_block_full(
                        dit,
                        &raw mut cmd,
                        ws,
                        b,
                        lora,
                        lb,
                        seq_len,
                        padded_seq,
                        num_t,
                    );
                    gpu_commit(&raw mut cmd);
                    *prev_cmd = cmd.number;
                    continue;
                }
            }

            // Submit a whole drained block when its measured duration fits within the turn budget.
            let budget = minimax_h3_hooks_turn_budget(hooks);
            let est_block = if (*pace).block > 0.0 {
                (*pace).block
            } else {
                f64::from(total_tiles)
                    * ((*pace).qkv + (*pace).attend + (*pace).out_proj + (*pace).fc1 + (*pace).fc2)
            };
            if (*pace).measured && est_block > 0.0 && budget > 0.0 && est_block <= budget {
                let mut cmd = gpu_begin(gpu);
                encode_dit_block_full(
                    dit,
                    &raw mut cmd,
                    ws,
                    b,
                    lora,
                    lb,
                    seq_len,
                    padded_seq,
                    num_t,
                );
                let t0 = monotonic_seconds();
                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait(gpu, cmd.number);
                let dt = monotonic_seconds() - t0;
                if dt > 0.0 {
                    (*pace).block = dt;
                }
                minimax_h3_yield_hooks(hooks);
                continue;
            }

            // Contended heavy block: slice each heavy matmul and FlashAttention pass to budget.
            let block_adaln_p = DitAdalnParam {
                num_t,
                out_dim: DIT_ADALN_OUT as u32,
                bias_f16: (*b).adaln_bias_f16,
            };
            let mut cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, (*dit).k_adaln);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*b).adaln_w, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).adaln_b, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).t_emb, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).mod_buf, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const block_adaln_p).cast::<c_void>(),
                size_of::<DitAdalnParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (DIT_ADALN_OUT as u32).div_ceil(ELEM_THREADS),
                num_t,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm1, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const msa_norm_p).cast::<c_void>(),
                size_of::<DitNormModParam>(),
            );
            gpu_run_kernel(&raw mut cmd, seq_u, 1, 1, NORM_THREADS, 1, 1);
            gpu_commit(&raw mut cmd);
            let pending_qkv = cmd.number;

            let qkv_lora = if lb.is_null() {
                ptr::null()
            } else {
                &raw const (*lb).qkv_proj
            };
            if !run_convrot_linear_sliced(
                dit,
                ws,
                &raw const (*ws).norm,
                &raw const (*b).qkv_proj,
                lora,
                qkv_lora,
                &raw const (*ws).qkv,
                seq_len,
                hooks,
                &raw mut (*pace).qkv,
            ) {
                minimax_h3_gpu_wait(gpu, pending_qkv);
                return false;
            }

            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, (*dit).k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).qkv, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).q_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).k_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).pos, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*dit).rope_inv_freq, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const (*ws).qh, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const (*ws).kh, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const (*ws).vh, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                8,
                (&raw const heads_p).cast::<c_void>(),
                size_of::<DitHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (MINIMAX_H3_QKV_PARTS * DIT_HEADS) as u32,
                padded_seq,
                1,
                HEADS_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            let pending_attn = cmd.number;

            if !run_dit_attend_sliced(dit, ws, seq_len, padded_seq, hooks, &raw mut (*pace).attend)
            {
                minimax_h3_gpu_wait(gpu, pending_attn);
                return false;
            }

            let out_lora = if lb.is_null() {
                ptr::null()
            } else {
                &raw const (*lb).out_proj
            };
            if !run_convrot_linear_sliced(
                dit,
                ws,
                &raw const (*ws).attn_out,
                &raw const (*b).out_proj,
                lora,
                out_lora,
                &raw const (*ws).norm,
                seq_len,
                hooks,
                &raw mut (*pace).out_proj,
            ) {
                return false;
            }

            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, (*dit).k_gate_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const msa_gate_p).cast::<c_void>(),
                size_of::<DitGateAddParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (DIT_DIM as u32).div_ceil(GRID2D_THREADS),
                seq_u,
                1,
                GRID2D_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm2, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const mlp_norm_p).cast::<c_void>(),
                size_of::<DitNormModParam>(),
            );
            gpu_run_kernel(&raw mut cmd, seq_u, 1, 1, NORM_THREADS, 1, 1);
            gpu_commit(&raw mut cmd);
            let pending_fc1 = cmd.number;

            let fc1_lora = if lb.is_null() {
                ptr::null()
            } else {
                &raw const (*lb).fc1
            };
            if !run_convrot_linear_sliced(
                dit,
                ws,
                &raw const (*ws).norm,
                &raw const (*b).fc1,
                lora,
                fc1_lora,
                &raw const (*ws).fc1_out,
                seq_len,
                hooks,
                &raw mut (*pace).fc1,
            ) {
                minimax_h3_gpu_wait(gpu, pending_fc1);
                return false;
            }

            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, (*dit).k_swiglu_chunked);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).fc1_out, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).fc1_mid, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const swiglu_p).cast::<c_void>(),
                size_of::<SwigluChunkedParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (DIT_FFN_DIM as u32) / GRID2D_THREADS,
                seq_u,
                1,
                GRID2D_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            let pending_fc2 = cmd.number;

            let fc2_lora = if lb.is_null() {
                ptr::null()
            } else {
                &raw const (*lb).fc2
            };
            if !run_convrot_linear_sliced(
                dit,
                ws,
                &raw const (*ws).fc1_mid,
                &raw const (*b).fc2,
                lora,
                fc2_lora,
                &raw const (*ws).norm,
                seq_len,
                hooks,
                &raw mut (*pace).fc2,
            ) {
                minimax_h3_gpu_wait(gpu, pending_fc2);
                return false;
            }

            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, (*dit).k_gate_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).mod_buf, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).mod_rows, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const mlp_gate_p).cast::<c_void>(),
                size_of::<DitGateAddParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (DIT_DIM as u32).div_ceil(GRID2D_THREADS),
                seq_u,
                1,
                GRID2D_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait_hooks(gpu, cmd.number, hooks);
            (*pace).measured = true;
        }
    }
    true
}

/// Applies `DIT_VISUAL_COND_TIMESTEP` noise augmentation in place on `count` floats, restarting
/// the deterministic RNG at `seed` for each condition block.
///
/// # Safety
/// `dst` must point to `count` writable floats.
unsafe fn apply_visual_cond_noise(dst: *mut f32, count: usize, seed: u64) {
    let mut noise = vec_zeroed(count, 0.0_f32);
    let aug = DIT_VISUAL_COND_TIMESTEP as f32;
    let inv = 1.0 - aug;
    // SAFETY: `noise` holds `count` floats and caller guarantees `dst` holds `count` floats.
    unsafe {
        minimax_h3_fill_gaussian(noise.as_mut_ptr(), count, seed);
        for (k, &n) in noise.iter().enumerate() {
            let slot = dst.add(k);
            *slot = aug * *slot + inv * n;
        }
    }
}

/// Runs full PDD flow-matching sampling to produce a normalized channel-first latent
/// `[24, h_lat, w_lat]` in `out_latents`. Returns `1` on success or `0` if loading, workspace
/// allocation, or cancellation fails.
///
/// # Safety
/// `dit`, `text_hidden` (`>= text_len * 5120` floats), and `out_latents` (`24 * h_lat * w_lat`
/// floats) must be live. Optional `text_tags` (`text_len` entries), `refs` (`ref_count` entries
/// with readable latents), and `hooks` must be valid when non-null.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_sample(
    dit: *mut MinimaxH3Dit,
    text_hidden: *const Buf,
    text_len: c_int,
    text_tags: *const c_int,
    refs: *const MinimaxH3RefLatent,
    ref_count: c_int,
    h_lat: c_int,
    w_lat: c_int,
    seed: u64,
    out_latents: *mut c_float,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if text_len <= 0 || h_lat <= 0 || w_lat <= 0 || text_hidden.is_null() || out_latents.is_null() {
        die_msg("invalid DiT sampling arguments");
    }
    if ref_count < 0 || (ref_count > 0 && refs.is_null()) {
        die_msg("invalid reference image list");
    }
    // SAFETY: Uses raw pointers across weight loads, GPU waits, yields, and `on_estimate`.
    unsafe {
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }
        if minimax_h3_dit_load(dit) == 0 {
            return 0;
        }

        let lat_h = round_even_lat(h_lat);
        let lat_w = round_even_lat(w_lat);
        let target_patches = (lat_h / DIT_PATCH_SIDE) * (lat_w / DIT_PATCH_SIDE);

        let mut ref_patches: c_int = 0;
        for i in 0..(ref_count as usize) {
            let r = *refs.add(i);
            let rh = round_even_lat(r.h_lat);
            let rw = round_even_lat(r.w_lat);
            ref_patches += (rh / DIT_PATCH_SIDE) * (rw / DIT_PATCH_SIDE);
        }
        let total_vis = ref_patches + target_patches;
        let seq_len = text_len + total_vis;

        let wslot = weight_group_slot((*dit).weights);
        let was_pinned = (*wslot).pins;
        memory_pin(wslot, 1);
        let mut ws = DitWorkspace::default();
        if !alloc_dit_workspace(
            dit,
            text_len,
            total_vis,
            target_patches,
            0,
            0,
            DIT_IMAGE_MAX_T_ROWS as c_int,
            ptr::null(),
            &raw mut ws,
        ) {
            memory_pin(wslot, was_pinned as c_int);
            return 0;
        }

        // Build 3D MM-RoPE coordinates `[seq_len, 3]` and per-token AdaLN row indices.
        let pos = ws.pos.ptr.cast::<f32>();
        let mod_rows = ws.mod_rows.ptr.cast::<u32>();
        let axes = MINIMAX_H3_POS_AXES as usize;
        for i in 0..(text_len as usize) {
            *pos.add(axes * i) = i as f32;
            *pos.add(axes * i + 1) = 0.0;
            *pos.add(axes * i + 2) = 0.0;
            let tag = if text_tags.is_null() {
                TAG_TEXT
            } else {
                *text_tags.add(i) as u32
            };
            *mod_rows.add(i) = tag;
        }

        let mut cursor = f64::from(text_len);
        let mut row_off = text_len as usize;
        let mut vis_off = 0usize;
        let patch_in = ws.patch_in.ptr.cast::<f32>();
        let ref_mod_row = DIT_REF_T_ROW * (DIT_ADALN_MODALITIES as u32) + TAG_VISUAL;

        // Patchify reference images once with `DIT_VISUAL_COND_TIMESTEP` noise augmentation.
        for i in 0..(ref_count as usize) {
            let r = *refs.add(i);
            let rh = round_even_lat(r.h_lat);
            let rw = round_even_lat(r.w_lat);
            let n = ((rh / DIT_PATCH_SIDE) * (rw / DIT_PATCH_SIDE)) as usize;
            fill_frame_positions(pos.add(row_off * axes), rh, rw, cursor);
            for j in 0..n {
                *mod_rows.add(row_off + j) = ref_mod_row;
            }

            let dst = patch_in.add(vis_off * (DIT_PATCH_DIM as usize));
            patchify_latent(r.latents, r.h_lat, r.w_lat, rh, rw, dst);
            apply_visual_cond_noise(dst, n * (DIT_PATCH_DIM as usize), seed);

            cursor += 1.0;
            row_off += n;
            vis_off += n;
        }

        fill_frame_positions(pos.add(row_off * axes), lat_h, lat_w, cursor);
        for j in 0..(target_patches as usize) {
            *mod_rows.add(row_off + j) = TAG_VISUAL;
        }
        ptr::write_bytes(
            ws.final_mod_rows.ptr,
            0,
            (target_patches as usize) * size_of::<u32>(),
        );

        // Refine text embeddings once for all PDD denoising steps.
        run_token_refiner(dit, text_hidden, text_len, &raw const ws, ptr::null());

        // Initialize target latent with standard normal noise from `seed`.
        let latent_floats =
            (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * (h_lat as usize) * (w_lat as usize);
        minimax_h3_fill_gaussian(out_latents, latent_floats, seed);

        let num_t = if ref_count > 0 { 2u32 } else { 1u32 };
        let final_adaln_p = DitAdalnParam {
            num_t: 1,
            out_dim: DIT_FINAL_ADALN_OUT as u32,
            bias_f16: (*dit).final_adaln_bias_f16,
        };
        let final_norm_p = DitNormModParam {
            dim: DIT_DIM as u32,
            mod_stride: DIT_FINAL_ADALN_OUT as u32,
            shift_off: 0,
            scale_off: DIT_DIM as u32,
            eps: DIT_NORM_EPS,
        };

        let text_bytes = (text_len as usize) * (DIT_DIM as usize) * size_of::<f32>();
        let target_h_off =
            ((text_len + ref_patches) as usize) * (DIT_DIM as usize) * size_of::<f32>();
        let gpu = (*dit).gpu;
        let pdd_steps = (*dit).pdd_steps;
        let on_estimate = if hooks.is_null() {
            None
        } else {
            (*hooks).on_estimate
        };
        let mut estimate = if on_estimate.is_some() {
            Some(vec_zeroed(latent_floats, 0.0_f32))
        } else {
            None
        };

        // PDD Euler flow-matching loop.
        if !hooks.is_null() && !(*hooks).image_steps_total.is_null() {
            *(*hooks).image_steps_total = pdd_steps;
        }
        let mut pace = DitSlicePace::default();
        let mut stopped = false;
        let sigmas_ptr = (&raw const (*dit).pdd_sigmas).cast::<f64>();
        for step in 0..pdd_steps {
            if minimax_h3_should_stop(hooks) != 0 {
                stopped = true;
                break;
            }
            if !hooks.is_null() && !(*hooks).image_step.is_null() {
                *(*hooks).image_step = step + 1;
            }
            let sigma = *sigmas_ptr.add(step as usize);
            let sigma_next = *sigmas_ptr.add((step + 1) as usize);
            let t_main = 1.0 - sigma;
            let t_ref = t_main.max(DIT_VISUAL_COND_TIMESTEP);

            let te = ws.t_emb.ptr.cast::<f32>();
            interp_t_emb(dit, t_main, te);
            if ref_count > 0 {
                interp_t_emb(dit, t_ref, te.add(DIT_ADALN_RANK as usize));
            }

            // Patchify current noisy target latent and embed all visual rows on GPU.
            patchify_latent(
                out_latents,
                h_lat,
                w_lat,
                lat_h,
                lat_w,
                patch_in.add((ref_patches as usize) * (DIT_PATCH_DIM as usize)),
            );
            ptr::copy_nonoverlapping(ws.text_refined.ptr, ws.h.ptr, text_bytes);

            let mut prev_cmd = 0u64;
            if minimax_h3_hooks_contended(hooks) == 0 {
                let mut cmd = gpu_begin(gpu);
                run_f32_mm(
                    dit,
                    &raw mut cmd,
                    &raw const (*dit).patch_proj_w,
                    0,
                    &raw const ws.patch_in,
                    0,
                    &raw const (*dit).patch_proj_b,
                    0,
                    &raw const ws.h,
                    text_bytes,
                    total_vis,
                    DIT_DIM,
                    DIT_PATCH_DIM,
                );
                gpu_commit(&raw mut cmd);
                prev_cmd = cmd.number;
            } else if !run_f32_linear_sliced(
                dit,
                &raw const (*dit).patch_proj_w,
                0,
                &raw const ws.patch_in,
                0,
                &raw const (*dit).patch_proj_b,
                0,
                &raw const ws.h,
                text_bytes,
                total_vis,
                DIT_DIM,
                DIT_PATCH_DIM,
                hooks,
                &raw mut pace.patch_in,
            ) {
                stopped = true;
                break;
            }

            // 50 INT8-ConvRot DiT blocks, yielding cooperatively between blocks.
            if !run_dit_blocks(
                dit,
                &raw const ws,
                seq_len,
                num_t,
                ptr::null(),
                hooks,
                &raw mut pace,
                &raw mut prev_cmd,
            ) {
                stopped = true;
                minimax_h3_gpu_wait(gpu, prev_cmd);
                break;
            }

            // FinalLayer on target image slice using PDD head for `step`.
            let pdd_w_off =
                (step as usize) * (DIT_PATCH_DIM as usize) * (DIT_DIM as usize) * size_of::<f32>();
            let pdd_b_off = (step as usize) * (DIT_PATCH_DIM as usize) * size_of::<f32>();
            if minimax_h3_hooks_contended(hooks) == 0 {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, (*dit).k_adaln);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*dit).final_adaln_w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_adaln_b, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.t_emb, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.mod_buf, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const final_adaln_p).cast::<c_void>(),
                    size_of::<DitAdalnParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    (DIT_FINAL_ADALN_OUT as u32).div_ceil(ELEM_THREADS),
                    1,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, target_h_off);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.mod_buf, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.final_mod_rows, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const ws.norm, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const final_norm_p).cast::<c_void>(),
                    size_of::<DitNormModParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    target_patches as u32,
                    1,
                    1,
                    NORM_THREADS,
                    1,
                    1,
                );

                run_f32_mm(
                    dit,
                    &raw mut cmd,
                    &raw const (*dit).pdd_w,
                    pdd_w_off,
                    &raw const ws.norm,
                    0,
                    &raw const (*dit).pdd_b,
                    pdd_b_off,
                    &raw const ws.patch_out,
                    0,
                    target_patches,
                    DIT_PATCH_DIM,
                    DIT_DIM,
                );

                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait(gpu, prev_cmd);
                minimax_h3_gpu_wait_hooks(gpu, cmd.number, hooks);
            } else {
                minimax_h3_gpu_wait(gpu, prev_cmd);
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, (*dit).k_adaln);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*dit).final_adaln_w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_adaln_b, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.t_emb, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.mod_buf, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const final_adaln_p).cast::<c_void>(),
                    size_of::<DitAdalnParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    (DIT_FINAL_ADALN_OUT as u32).div_ceil(ELEM_THREADS),
                    1,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, target_h_off);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.mod_buf, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.final_mod_rows, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const ws.norm, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const final_norm_p).cast::<c_void>(),
                    size_of::<DitNormModParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    target_patches as u32,
                    1,
                    1,
                    NORM_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                let norm_cmd = cmd.number;

                if !run_f32_linear_sliced(
                    dit,
                    &raw const (*dit).pdd_w,
                    pdd_w_off,
                    &raw const ws.norm,
                    0,
                    &raw const (*dit).pdd_b,
                    pdd_b_off,
                    &raw const ws.patch_out,
                    0,
                    target_patches,
                    DIT_PATCH_DIM,
                    DIT_DIM,
                    hooks,
                    &raw mut pace.patch_out,
                ) {
                    minimax_h3_gpu_wait(gpu, norm_cmd);
                    stopped = true;
                    break;
                }
            }

            // Flow-matching Euler step: `x_next = x + (sigma - sigma_next) * v`.
            let dt = (sigma - sigma_next) as f32;
            let patch_out = ws.patch_out.ptr.cast::<f32>();
            unpatchify_euler_step(patch_out, h_lat, w_lat, lat_h, lat_w, dt, out_latents);
            if !hooks.is_null() && !(*hooks).image_steps_completed.is_null() {
                *(*hooks).image_steps_completed += 1;
            }
            if let (Some(cb), Some(est)) = (on_estimate, estimate.as_mut())
                && step + 1 < pdd_steps
            {
                // The predicted final latent is `x_next + sigma_next * v`.
                ptr::copy_nonoverlapping(out_latents, est.as_mut_ptr(), latent_floats);
                unpatchify_euler_step(
                    patch_out,
                    h_lat,
                    w_lat,
                    lat_h,
                    lat_w,
                    sigma_next as f32,
                    est.as_mut_ptr(),
                );
                let est_ptr = est.as_ptr();
                if cb((*hooks).estimate_context, est_ptr, step + 1) == 0 {
                    stopped = true;
                    break;
                }
            }
        }
        drop(estimate);

        if !hooks.is_null() && !(*hooks).image_step.is_null() {
            *(*hooks).image_step = 0;
        }
        if !hooks.is_null() && !(*hooks).image_steps_total.is_null() {
            *(*hooks).image_steps_total = 0;
        }
        free_dit_workspace(&raw mut ws);
        memory_pin(wslot, was_pinned as c_int);
        memory_touch(wslot);
        c_int::from(!stopped)
    }
}

/// Returns the sum of temporal spans across `n` video latent tokens.
fn video_t_span_sum(n: c_int) -> f64 {
    let mut total = 0.0;
    for k in 0..(n.max(0) as usize) {
        total += FRAME_RESCALE * f64::from(FRAME_PER_TOKEN[k % VIDEO_TOKEN_CYCLE]);
    }
    total
}

/// Returns the time-axis span a `REF2VA` block occupies ahead of the target streams.
///
/// # Safety
/// `ref_item` must point to a readable [`MinimaxH3VideoRef`].
unsafe fn ref_block_t_span(ref_item: *const MinimaxH3VideoRef) -> f64 {
    // SAFETY: Reads raw `kind` discriminant and scalar dimensions from a live descriptor.
    unsafe {
        let kind = (&raw const (*ref_item).kind).cast::<c_int>().read();
        if kind == MinimaxH3VideoRefKind::Image as c_int {
            return 1.0;
        }
        if kind == MinimaxH3VideoRefKind::Audio as c_int {
            return f64::from((*ref_item).audio_t);
        }
        let vspan = video_t_span_sum((*ref_item).t_lat);
        let aspan = f64::from((*ref_item).audio_t);
        aspan.max(vspan)
    }
}

/// Returns `(w_low, w_high)`, the first and last width RoPE coordinates of a latent frame's 2x2
/// patch grid used to pin left and right stereo audio channels.
fn frame_w_bounds(lat_h: c_int, lat_w: c_int) -> (f64, f64) {
    let nw = lat_w / DIT_PATCH_SIDE;
    let sqrt_area = (f64::from(lat_h) * f64::from(lat_w)).sqrt();
    let ratio_w = f64::from(lat_w) / sqrt_area;
    let low = ((1.0 - ratio_w) * CELL_CENTER) * DIT_ROPE_SPATIAL_SCALE;
    let high = (f64::from(nw - 1) * (ratio_w / f64::from(nw)) + (1.0 - ratio_w) * CELL_CENTER)
        * DIT_ROPE_SPATIAL_SCALE;
    (low, high)
}

/// Fills 3D MM-RoPE coordinates for a multi-frame video segment `[t_lat, nh * nw]` starting at
/// time `origin`.
///
/// # Safety
/// `dst_pos` must hold `t_lat * (lat_h / 2) * (lat_w / 2) * 3` writable floats.
unsafe fn fill_video_positions(
    dst_pos: *mut f32,
    t_lat: c_int,
    lat_h: c_int,
    lat_w: c_int,
    origin: f64,
) {
    let frame_rows = ((lat_h / DIT_PATCH_SIDE) * (lat_w / DIT_PATCH_SIDE)) as usize;
    let axes = MINIMAX_H3_POS_AXES as usize;
    let mut cur = origin;
    // SAFETY: Caller supplies sized `dst_pos`.
    unsafe {
        for f in 0..(t_lat as usize) {
            fill_frame_positions(dst_pos.add(f * frame_rows * axes), lat_h, lat_w, cur);
            cur += FRAME_RESCALE * f64::from(FRAME_PER_TOKEN[f % VIDEO_TOKEN_CYCLE]);
        }
    }
}

/// Fills 3D MM-RoPE coordinates for channel-major stereo audio rows `[2 * audio_t]` starting at
/// `cursor` with left channel at `w_low` and right channel at `w_high`.
///
/// # Safety
/// `dst_pos` must hold `2 * audio_t * 3` writable floats.
unsafe fn fill_audio_positions(
    dst_pos: *mut f32,
    audio_t: c_int,
    cursor: f64,
    w_low: f64,
    w_high: f64,
) {
    let at = audio_t as usize;
    let axes = MINIMAX_H3_POS_AXES as usize;
    // SAFETY: Caller supplies `2 * audio_t * 3` writable floats at `dst_pos`.
    unsafe {
        for ch in 0..(MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize) {
            let w_coord = (if ch == 0 { w_low } else { w_high }) as f32;
            for t in 0..at {
                let p = dst_pos.add((ch * at + t) * axes);
                *p = (cursor + t as f64) as f32;
                *p.add(1) = 0.0;
                *p.add(2) = w_coord;
            }
        }
    }
}

/// Appends one segment entry to `out.segments`.
///
/// # Safety
/// `out` must have preallocated capacity beyond `(*out).seg_count`.
unsafe fn push_segment(
    out: *mut MinimaxH3PackedLayout,
    start: c_int,
    count: c_int,
    kind: MinimaxH3PackedSegKind,
) {
    // SAFETY: Caller preallocated `segments` to hold the full segment count.
    unsafe {
        let idx = (*out).seg_count as usize;
        *(*out).segments.add(idx) = MinimaxH3PackedSeg { start, count, kind };
        (*out).seg_count += 1;
    }
}

/// Frees heap arrays owned by `layout` and zeroes its fields.
///
/// # Safety
/// `layout` must be null or point to a [`MinimaxH3PackedLayout`] populated by
/// [`minimax_h3_packed_layout_build`] (or zero-initialized).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_packed_layout_free(layout: *mut MinimaxH3PackedLayout) {
    if layout.is_null() {
        return;
    }
    // SAFETY: Pointer fields are null or allocated with `c_alloc_zeroed`.
    unsafe {
        libc::free((*layout).segments.cast::<c_void>());
        libc::free((*layout).pos.cast::<c_void>());
        libc::free((*layout).mod_rows.cast::<c_void>());
        *layout = MinimaxH3PackedLayout::default();
    }
}

/// Builds the MiniMax-H3 packed sequence segments, 3D MM-RoPE coordinates, and per-token AdaLN
/// modulation rows for a video and audio target with optional keyframes and references.
///
/// # Safety
/// `out` must be writable; optional `text_tags` (`text_len`), `keyframes` (`keyframe_count`), and
/// `refs` (`ref_count`) must be valid when non-null.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_packed_layout_build(
    text_len: c_int,
    text_tags: *const c_int,
    t_lat: c_int,
    h_lat: c_int,
    w_lat: c_int,
    audio_t: c_int,
    keyframes: *const MinimaxH3VideoKeyframe,
    keyframe_count: c_int,
    refs: *const MinimaxH3VideoRef,
    ref_count: c_int,
    out: *mut MinimaxH3PackedLayout,
) {
    if text_len <= 0
        || t_lat <= 0
        || h_lat <= 0
        || w_lat <= 0
        || audio_t < 0
        || keyframe_count < 0
        || (keyframe_count > 0 && keyframes.is_null())
        || ref_count < 0
        || (ref_count > 0 && refs.is_null())
        || out.is_null()
    {
        die_msg("invalid packed layout arguments");
    }
    // SAFETY: All non-null input arrays satisfy caller counts; outputs live on the C heap.
    unsafe {
        *out = MinimaxH3PackedLayout::default();

        let lat_h = round_even_lat(h_lat);
        let lat_w = round_even_lat(w_lat);
        let target_frame_rows = (lat_h / DIT_PATCH_SIDE) * (lat_w / DIT_PATCH_SIDE);

        // Pass 1: count segments, visual rows, audio rows, and conditioning kinds.
        let max_segs = (1 + keyframe_count * 2 + ref_count * 2 + 2) as usize;
        let mut total_vis: c_int = 0;
        let mut total_audio: c_int = 0;
        let mut has_cond_vis = false;
        let mut has_cond_aud = false;
        for i in 0..(keyframe_count as usize) {
            let kf = *keyframes.add(i);
            if kf.t_lat > 0 {
                total_vis += kf.t_lat * target_frame_rows;
                has_cond_vis = true;
            }
            if kf.audio_t > 0 {
                total_audio += kf.audio_t * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
                has_cond_aud = true;
            }
        }
        for i in 0..(ref_count as usize) {
            let r = refs.add(i);
            let kind = (&raw const (*r).kind).cast::<c_int>().read();
            if kind == MinimaxH3VideoRefKind::Image as c_int {
                let rh = round_even_lat((*r).h_lat);
                let rw = round_even_lat((*r).w_lat);
                total_vis += (rh / DIT_PATCH_SIDE) * (rw / DIT_PATCH_SIDE);
                has_cond_vis = true;
            } else if kind == MinimaxH3VideoRefKind::Audio as c_int {
                if (*r).audio_t > 0 {
                    total_audio += (*r).audio_t * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
                    has_cond_aud = true;
                }
            } else {
                if (*r).audio_t > 0 {
                    total_audio += (*r).audio_t * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
                    has_cond_aud = true;
                }
                let rh = round_even_lat((*r).h_lat);
                let rw = round_even_lat((*r).w_lat);
                total_vis += (*r).t_lat * (rh / DIT_PATCH_SIDE) * (rw / DIT_PATCH_SIDE);
                has_cond_vis = true;
            }
        }
        let target_audio_rows = audio_t * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
        let target_video_rows = t_lat * target_frame_rows;
        total_audio += target_audio_rows;
        total_vis += target_video_rows;

        let seq_len = text_len + total_vis + total_audio;
        let axes = MINIMAX_H3_POS_AXES as usize;
        (*out).segments =
            c_alloc_zeroed(max_segs * size_of::<MinimaxH3PackedSeg>()).cast::<MinimaxH3PackedSeg>();
        (*out).pos = c_alloc_zeroed((seq_len as usize) * axes * size_of::<f32>()).cast::<f32>();
        (*out).mod_rows = c_alloc_zeroed((seq_len as usize) * size_of::<u32>()).cast::<u32>();
        (*out).seq_len = seq_len;
        (*out).total_vis = total_vis;
        (*out).total_audio = total_audio;
        (*out).target_audio_rows = target_audio_rows;
        (*out).target_video_rows = target_video_rows;
        (*out).num_t = if has_cond_aud {
            DIT_VIDEO_MAX_T_ROWS as c_int
        } else if has_cond_vis {
            DIT_VID_T_ROW_COND_AUD as c_int
        } else {
            DIT_VID_T_ROW_COND_VIS as c_int
        };

        // Pass 2: assemble segments, 3D MM-RoPE positions, and AdaLN modulation rows.
        let pos = (*out).pos;
        let mod_rows = (*out).mod_rows;
        let mut row: c_int = 0;
        push_segment(out, 0, text_len, MinimaxH3PackedSegKind::Text);
        for i in 0..(text_len as usize) {
            *pos.add(axes * i) = i as f32;
            *pos.add(axes * i + 1) = 0.0;
            *pos.add(axes * i + 2) = 0.0;
            let tag = if text_tags.is_null() {
                TAG_TEXT
            } else {
                *text_tags.add(i) as u32
            };
            *mod_rows.add(i) = DIT_VID_T_ROW_VIDEO * (DIT_ADALN_MODALITIES as u32) + tag;
        }
        row += text_len;

        let (target_w_low, target_w_high) = frame_w_bounds(lat_h, lat_w);
        let mut target_cursor = f64::from(text_len);
        for i in 0..(ref_count as usize) {
            target_cursor += ref_block_t_span(refs.add(i));
        }

        let cond_vis_mod = DIT_VID_T_ROW_COND_VIS * (DIT_ADALN_MODALITIES as u32) + TAG_VISUAL;
        let cond_aud_mod = DIT_VID_T_ROW_COND_AUD * (DIT_ADALN_MODALITIES as u32) + TAG_AUDIO;
        let target_aud_mod = DIT_VID_T_ROW_AUDIO * (DIT_ADALN_MODALITIES as u32) + TAG_AUDIO;
        let target_vis_mod = DIT_VID_T_ROW_VIDEO * (DIT_ADALN_MODALITIES as u32) + TAG_VISUAL;

        // Keyframe anchors sit right after text at `target_cursor + FRAME_RESCALE * frame_index`.
        for i in 0..(keyframe_count as usize) {
            let kf = *keyframes.add(i);
            let cond_t = target_cursor + FRAME_RESCALE * f64::from(kf.frame_index);
            if kf.t_lat > 0 {
                let n = kf.t_lat * target_frame_rows;
                push_segment(out, row, n, MinimaxH3PackedSegKind::Cond);
                fill_video_positions(
                    pos.add((row as usize) * axes),
                    kf.t_lat,
                    lat_h,
                    lat_w,
                    cond_t,
                );
                for j in 0..(n as usize) {
                    *mod_rows.add((row as usize) + j) = cond_vis_mod;
                }
                row += n;
            }
            if kf.audio_t > 0 {
                let n = kf.audio_t * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
                push_segment(out, row, n, MinimaxH3PackedSegKind::CondAudio);
                fill_audio_positions(
                    pos.add((row as usize) * axes),
                    kf.audio_t,
                    cond_t,
                    target_w_low,
                    target_w_high,
                );
                for j in 0..(n as usize) {
                    *mod_rows.add((row as usize) + j) = cond_aud_mod;
                }
                row += n;
            }
        }

        // REF2VA blocks pack ahead of the target streams starting at `cursor = text_len`.
        let mut ref_cursor = f64::from(text_len);
        for i in 0..(ref_count as usize) {
            let r = refs.add(i);
            let kind = (&raw const (*r).kind).cast::<c_int>().read();
            if kind == MinimaxH3VideoRefKind::Image as c_int {
                let rh = round_even_lat((*r).h_lat);
                let rw = round_even_lat((*r).w_lat);
                let n = (rh / DIT_PATCH_SIDE) * (rw / DIT_PATCH_SIDE);
                push_segment(out, row, n, MinimaxH3PackedSegKind::RefImg);
                fill_frame_positions(pos.add((row as usize) * axes), rh, rw, ref_cursor);
                for j in 0..(n as usize) {
                    *mod_rows.add((row as usize) + j) = cond_vis_mod;
                }
                row += n;
                ref_cursor += 1.0;
            } else if kind == MinimaxH3VideoRefKind::Audio as c_int {
                if (*r).audio_t > 0 {
                    let n = (*r).audio_t * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
                    push_segment(out, row, n, MinimaxH3PackedSegKind::RefAudio);
                    fill_audio_positions(
                        pos.add((row as usize) * axes),
                        (*r).audio_t,
                        ref_cursor,
                        target_w_low,
                        target_w_high,
                    );
                    for j in 0..(n as usize) {
                        *mod_rows.add((row as usize) + j) = cond_aud_mod;
                    }
                    row += n;
                }
                ref_cursor += f64::from((*r).audio_t);
            } else {
                let rh = round_even_lat((*r).h_lat);
                let rw = round_even_lat((*r).w_lat);
                let (rw_low, rw_high) = frame_w_bounds(rh, rw);
                if (*r).audio_t > 0 {
                    let n = (*r).audio_t * MINIMAX_H3_AUDIO_STEREO_CHANNELS;
                    push_segment(out, row, n, MinimaxH3PackedSegKind::RefAudio);
                    fill_audio_positions(
                        pos.add((row as usize) * axes),
                        (*r).audio_t,
                        ref_cursor,
                        rw_low,
                        rw_high,
                    );
                    for j in 0..(n as usize) {
                        *mod_rows.add((row as usize) + j) = cond_aud_mod;
                    }
                    row += n;
                }
                let n = (*r).t_lat * (rh / DIT_PATCH_SIDE) * (rw / DIT_PATCH_SIDE);
                push_segment(out, row, n, MinimaxH3PackedSegKind::RefImg);
                fill_video_positions(
                    pos.add((row as usize) * axes),
                    (*r).t_lat,
                    rh,
                    rw,
                    ref_cursor,
                );
                for j in 0..(n as usize) {
                    *mod_rows.add((row as usize) + j) = cond_vis_mod;
                }
                row += n;
                ref_cursor += ref_block_t_span(r);
            }
        }

        // Target audio (second-to-last) and target video (always last).
        (*out).target_audio_start = row;
        if target_audio_rows > 0 {
            push_segment(out, row, target_audio_rows, MinimaxH3PackedSegKind::Audio);
            fill_audio_positions(
                pos.add((row as usize) * axes),
                audio_t,
                target_cursor,
                target_w_low,
                target_w_high,
            );
            for j in 0..(target_audio_rows as usize) {
                *mod_rows.add((row as usize) + j) = target_aud_mod;
            }
            row += target_audio_rows;
        }

        (*out).target_video_start = row;
        push_segment(out, row, target_video_rows, MinimaxH3PackedSegKind::Video);
        fill_video_positions(
            pos.add((row as usize) * axes),
            t_lat,
            lat_h,
            lat_w,
            target_cursor,
        );
        for j in 0..(target_video_rows as usize) {
            *mod_rows.add((row as usize) + j) = target_vis_mod;
        }
        row += target_video_rows;

        if row != seq_len {
            die_msg("packed layout row count mismatch");
        }
    }
}

/// Patchifies channel-first video latent `[24, t_lat, orig_h, orig_w]` (padded to even
/// `lat_h x lat_w`) into `[t_lat * (lat_h / 2) * (lat_w / 2), 96]` rows.
///
/// # Safety
/// `z` must hold `24 * t_lat * orig_h * orig_w` readable floats and `out_rows` must hold
/// `t_lat * (lat_h / 2) * (lat_w / 2) * 96` writable floats.
unsafe fn patchify_video_latent(
    z: *const f32,
    t_lat: c_int,
    orig_h: c_int,
    orig_w: c_int,
    lat_h: c_int,
    lat_w: c_int,
    out_rows: *mut f32,
) {
    let tl = t_lat as usize;
    let nh = (lat_h / DIT_PATCH_SIDE) as usize;
    let nw = (lat_w / DIT_PATCH_SIDE) as usize;
    let oh = orig_h as usize;
    let ow = orig_w as usize;
    let plane = oh * ow;
    let frame_stride = nh * nw;
    let side = DIT_PATCH_SIDE as usize;
    let area = DIT_PATCH_AREA as usize;
    let pdim = DIT_PATCH_DIM as usize;
    let channels = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
    // SAFETY: Caller supplies sized non-overlapping `z` and `out_rows` buffers.
    unsafe {
        for f in 0..tl {
            for py in 0..nh {
                for px in 0..nw {
                    let row = out_rows.add((f * frame_stride + py * nw + px) * pdim);
                    for c in 0..channels {
                        let zc = z.add((c * tl + f) * plane);
                        for dy in 0..side {
                            let y = py * side + dy;
                            for dx in 0..side {
                                let x = px * side + dx;
                                let v = if y < oh && x < ow {
                                    *zc.add(y * ow + x)
                                } else {
                                    0.0
                                };
                                *row.add(c * area + dy * side + dx) = v;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Unpatchifies `[t_lat * (lat_h / 2) * (lat_w / 2), 96]` velocity rows and applies the Euler
/// update `z += dt * out` onto `[24, t_lat, orig_h, orig_w]`.
///
/// # Safety
/// `rows` must hold `t_lat * (lat_h / 2) * (lat_w / 2) * 96` readable floats and `z` must hold
/// `24 * t_lat * orig_h * orig_w` writable floats.
#[allow(clippy::too_many_arguments)]
unsafe fn unpatchify_video_euler_step(
    rows: *const f32,
    t_lat: c_int,
    orig_h: c_int,
    orig_w: c_int,
    lat_h: c_int,
    lat_w: c_int,
    dt: f32,
    z: *mut f32,
) {
    let tl = t_lat as usize;
    let nh = (lat_h / DIT_PATCH_SIDE) as usize;
    let nw = (lat_w / DIT_PATCH_SIDE) as usize;
    let oh = orig_h as usize;
    let ow = orig_w as usize;
    let plane = oh * ow;
    let frame_stride = nh * nw;
    let side = DIT_PATCH_SIDE as usize;
    let area = DIT_PATCH_AREA as usize;
    let pdim = DIT_PATCH_DIM as usize;
    let channels = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
    // SAFETY: Caller supplies sized non-overlapping `rows` and `z` buffers.
    unsafe {
        for f in 0..tl {
            for py in 0..nh {
                for px in 0..nw {
                    let row = rows.add((f * frame_stride + py * nw + px) * pdim);
                    for c in 0..channels {
                        let zc = z.add((c * tl + f) * plane);
                        for dy in 0..side {
                            let y = py * side + dy;
                            if y >= oh {
                                continue;
                            }
                            for dx in 0..side {
                                let x = px * side + dx;
                                if x >= ow {
                                    continue;
                                }
                                *zc.add(y * ow + x) += dt * *row.add(c * area + dy * side + dx);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Packs channel-first stereo audio latent `[32, 2, audio_t]` into channel-major rows
/// `[2 * audio_t, 32]`.
///
/// # Safety
/// `z` and `out_rows` must each hold `32 * 2 * audio_t` non-overlapping floats.
unsafe fn pack_audio_latent(z: *const f32, audio_t: c_int, out_rows: *mut f32) {
    let at = audio_t as usize;
    let stereo = MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize;
    let ch_dim = MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize;
    // SAFETY: Caller supplies sized non-overlapping buffers.
    unsafe {
        for ch in 0..stereo {
            for t in 0..at {
                let row = out_rows.add((ch * at + t) * ch_dim);
                for c in 0..ch_dim {
                    *row.add(c) = *z.add((c * stereo + ch) * at + t);
                }
            }
        }
    }
}

/// Unpacks `[2 * audio_t, 32]` audio velocity rows and applies the Euler update `z += dt * out`
/// onto `[32, 2, audio_t]`.
///
/// # Safety
/// `rows` and `z` must each hold `32 * 2 * audio_t` non-overlapping floats.
unsafe fn unpack_audio_euler_step(rows: *const f32, audio_t: c_int, dt: f32, z: *mut f32) {
    let at = audio_t as usize;
    let stereo = MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize;
    let ch_dim = MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize;
    // SAFETY: Caller supplies sized non-overlapping buffers.
    unsafe {
        for ch in 0..stereo {
            for t in 0..at {
                let row = rows.add((ch * at + t) * ch_dim);
                for c in 0..ch_dim {
                    *z.add((c * stereo + ch) * at + t) += dt * *row.add(c);
                }
            }
        }
    }
}

/// Runs joint audio-video flow-matching sampling on an audio-enabled DiT checkpoint, writing
/// normalized channel-first video latents and stereo audio latents. Returns `1` on success or `0`
/// on load, workspace, or stop failure.
///
/// # Safety
/// `dit` and `params` must point to live objects, with all required pointers inside `params` sized
/// for the declared dimensions and optional pointers null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_dit_sample_video(
    dit: *mut MinimaxH3Dit,
    params: *const MinimaxH3VideoSampleParams,
) -> c_int {
    // SAFETY: Validates non-null pointers first, then uses raw pointers across all GPU/yield hops.
    unsafe {
        if dit.is_null()
            || (*dit).has_audio == 0
            || params.is_null()
            || (*params).text_hidden.is_null()
            || (*params).text_len <= 0
            || (*params).t_lat <= 0
            || (*params).h_lat <= 0
            || (*params).w_lat <= 0
            || (*params).audio_t <= 0
            || (*params).steps <= 0
            || (*params).out_video_latents.is_null()
            || (*params).out_audio_latents.is_null()
        {
            die_msg("invalid video DiT sampling arguments");
        }
        let p = *params;
        if minimax_h3_should_stop(p.hooks) != 0 {
            return 0;
        }
        if minimax_h3_dit_load(dit) == 0 {
            return 0;
        }

        let lora_mut = p.lora.cast_mut();
        if !lora_mut.is_null() && minimax_h3_lora_load(lora_mut) == 0 {
            return 0;
        }

        let mut layout = MinimaxH3PackedLayout::default();
        minimax_h3_packed_layout_build(
            p.text_len,
            p.text_tags,
            p.t_lat,
            p.h_lat,
            p.w_lat,
            p.audio_t,
            p.keyframes,
            p.keyframe_count,
            p.refs,
            p.ref_count,
            &raw mut layout,
        );

        let wslot = weight_group_slot((*dit).weights);
        let was_pinned = (*wslot).pins;
        memory_pin(wslot, 1);
        let lslot = if lora_mut.is_null() {
            ptr::null_mut()
        } else {
            weight_group_slot(minimax_h3_lora_weights(lora_mut))
        };
        let l_was_pinned = if lslot.is_null() { 0 } else { (*lslot).pins };
        if !lslot.is_null() {
            memory_pin(lslot, 1);
        }

        let mut ws = DitWorkspace::default();
        if !alloc_dit_workspace(
            dit,
            p.text_len,
            layout.total_vis,
            layout.target_video_rows,
            layout.total_audio,
            layout.target_audio_rows,
            layout.num_t,
            p.lora,
            &raw mut ws,
        ) {
            if !lslot.is_null() {
                memory_pin(lslot, l_was_pinned as c_int);
            }
            memory_pin(wslot, was_pinned as c_int);
            minimax_h3_packed_layout_free(&raw mut layout);
            return 0;
        }

        // Copy static RoPE positions and per-token AdaLN modulation rows to GPU.
        ptr::copy_nonoverlapping(
            layout.pos,
            ws.pos.ptr.cast::<f32>(),
            (layout.seq_len as usize) * (MINIMAX_H3_POS_AXES as usize),
        );
        ptr::copy_nonoverlapping(
            layout.mod_rows,
            ws.mod_rows.ptr.cast::<u32>(),
            layout.seq_len as usize,
        );
        ptr::write_bytes(
            ws.final_mod_rows.ptr,
            0,
            (layout.target_video_rows as usize) * size_of::<u32>(),
        );
        let fa_rows = ws.final_audio_mod_rows.ptr.cast::<u32>();
        for i in 0..(layout.target_audio_rows as usize) {
            *fa_rows.add(i) = DIT_VID_T_ROW_AUDIO;
        }

        // Pack static condition video and audio latents once in exact PackedLayout order.
        let lat_h = round_even_lat(p.h_lat);
        let lat_w = round_even_lat(p.w_lat);
        let target_frame_rows = (lat_h / DIT_PATCH_SIDE) * (lat_w / DIT_PATCH_SIDE);
        let patch_in = ws.patch_in.ptr.cast::<f32>();
        let audio_in = ws.audio_in.ptr.cast::<f32>();
        let mut cond_vis_off = 0usize;
        let mut cond_aud_off = 0usize;
        let audio_ch = MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize;
        let stereo = MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize;

        for i in 0..(p.keyframe_count as usize) {
            let kf = *p.keyframes.add(i);
            if kf.t_lat > 0 {
                if kf.video_latents.is_null() {
                    die_msg(&format!("missing video_latents in keyframe {i}"));
                }
                let n = (kf.t_lat * target_frame_rows) as usize;
                let dst = patch_in.add(cond_vis_off * (DIT_PATCH_DIM as usize));
                patchify_video_latent(
                    kf.video_latents,
                    kf.t_lat,
                    p.h_lat,
                    p.w_lat,
                    lat_h,
                    lat_w,
                    dst,
                );
                apply_visual_cond_noise(dst, n * (DIT_PATCH_DIM as usize), p.seed);
                cond_vis_off += n;
            }
            if kf.audio_t > 0 {
                if kf.audio_latents.is_null() {
                    die_msg(&format!("missing audio_latents in keyframe {i}"));
                }
                pack_audio_latent(
                    kf.audio_latents,
                    kf.audio_t,
                    audio_in.add(cond_aud_off * audio_ch),
                );
                cond_aud_off += (kf.audio_t as usize) * stereo;
            }
        }

        for i in 0..(p.ref_count as usize) {
            let r = p.refs.add(i);
            let kind = (&raw const (*r).kind).cast::<c_int>().read();
            if kind != MinimaxH3VideoRefKind::Image as c_int && (*r).audio_t > 0 {
                if (*r).audio_latents.is_null() {
                    die_msg(&format!("missing audio_latents in ref {i}"));
                }
                pack_audio_latent(
                    (*r).audio_latents,
                    (*r).audio_t,
                    audio_in.add(cond_aud_off * audio_ch),
                );
                cond_aud_off += ((*r).audio_t as usize) * stereo;
            }
            if kind != MinimaxH3VideoRefKind::Audio as c_int {
                if (*r).video_latents.is_null() {
                    die_msg(&format!("missing video_latents in ref {i}"));
                }
                let rh = round_even_lat((*r).h_lat);
                let rw = round_even_lat((*r).w_lat);
                let t_ref = if kind == MinimaxH3VideoRefKind::Image as c_int {
                    1
                } else {
                    (*r).t_lat
                };
                let n = (t_ref * (rh / DIT_PATCH_SIDE) * (rw / DIT_PATCH_SIDE)) as usize;
                let dst = patch_in.add(cond_vis_off * (DIT_PATCH_DIM as usize));
                patchify_video_latent(
                    (*r).video_latents,
                    t_ref,
                    (*r).h_lat,
                    (*r).w_lat,
                    rh,
                    rw,
                    dst,
                );
                apply_visual_cond_noise(dst, n * (DIT_PATCH_DIM as usize), p.seed);
                cond_vis_off += n;
            }
        }

        // Refine text embeddings once for all denoising steps.
        run_token_refiner(dit, p.text_hidden, p.text_len, &raw const ws, p.lora);

        // Initialize target video and audio latents with independent Gaussian noise.
        let video_floats = (MINIMAX_H3_VAE_LATENT_CHANNELS as usize)
            * (p.t_lat as usize)
            * (p.h_lat as usize)
            * (p.w_lat as usize);
        let audio_floats = audio_ch * stereo * (p.audio_t as usize);
        minimax_h3_fill_gaussian(p.out_video_latents, video_floats, p.seed);
        minimax_h3_fill_gaussian(
            p.out_audio_latents,
            audio_floats,
            p.seed.wrapping_add(AUDIO_NOISE_SEED_OFFSET),
        );

        let shift_v = if p.shift_video > 0.0 {
            p.shift_video
        } else {
            MINIMAX_H3_VIDEO_SIGMA_SHIFT
        };
        let shift_a = if p.shift_audio > 0.0 {
            p.shift_audio
        } else {
            MINIMAX_H3_AUDIO_SIGMA_SHIFT
        };
        let text_bytes = (p.text_len as usize) * (DIT_DIM as usize) * size_of::<f32>();
        let target_video_h_off =
            (layout.target_video_start as usize) * (DIT_DIM as usize) * size_of::<f32>();
        let target_audio_h_off =
            (layout.target_audio_start as usize) * (DIT_DIM as usize) * size_of::<f32>();
        let audio_norm_off =
            (layout.target_video_rows as usize) * (DIT_DIM as usize) * size_of::<f32>();

        let final_adaln_p = DitAdalnParam {
            num_t: VIDEO_FINAL_ADALN_T,
            out_dim: DIT_FINAL_ADALN_OUT as u32,
            bias_f16: (*dit).final_adaln_bias_f16,
        };
        let final_norm_p = DitNormModParam {
            dim: DIT_DIM as u32,
            mod_stride: DIT_FINAL_ADALN_OUT as u32,
            shift_off: 0,
            scale_off: DIT_DIM as u32,
            eps: DIT_NORM_EPS,
        };

        let gpu = (*dit).gpu;
        let hooks = p.hooks;
        if !hooks.is_null() && !(*hooks).image_steps_total.is_null() {
            *(*hooks).image_steps_total = p.steps;
        }

        let mut pace = DitSlicePace::default();
        let mut stopped = false;
        let rank_u = DIT_ADALN_RANK as usize;
        for step in 0..p.steps {
            if minimax_h3_should_stop(hooks) != 0 {
                stopped = true;
                break;
            }
            if !hooks.is_null() && !(*hooks).image_step.is_null() {
                *(*hooks).image_step = step + 1;
            }

            let b0 = f64::from(p.steps - step) / f64::from(p.steps);
            let b1 = f64::from(p.steps - step - 1) / f64::from(p.steps);
            let sigma_v = minimax_h3_time_shift_sigma(b0, 1.0, shift_v);
            let sigma_v_next = minimax_h3_time_shift_sigma(b1, 1.0, shift_v);
            let sigma_a = minimax_h3_time_shift_sigma(b0, 1.0, shift_a);
            let sigma_a_next = minimax_h3_time_shift_sigma(b1, 1.0, shift_a);

            let t_v = 1.0 - sigma_v;
            let t_a = 1.0 - sigma_a;
            let t_cv = t_v.max(DIT_VISUAL_COND_TIMESTEP);
            let t_ca = t_a.max(DIT_AUDIO_COND_TIMESTEP);

            let te = ws.t_emb.ptr.cast::<f32>();
            interp_t_emb(dit, t_v, te.add((DIT_VID_T_ROW_VIDEO as usize) * rank_u));
            interp_t_emb(dit, t_a, te.add((DIT_VID_T_ROW_AUDIO as usize) * rank_u));
            if layout.num_t > DIT_VID_T_ROW_COND_VIS as c_int {
                interp_t_emb(
                    dit,
                    t_cv,
                    te.add((DIT_VID_T_ROW_COND_VIS as usize) * rank_u),
                );
            }
            if layout.num_t > DIT_VID_T_ROW_COND_AUD as c_int {
                interp_t_emb(
                    dit,
                    t_ca,
                    te.add((DIT_VID_T_ROW_COND_AUD as usize) * rank_u),
                );
            }

            // Pack current noisy target video and audio latents and project all segments into `h`.
            patchify_video_latent(
                p.out_video_latents,
                p.t_lat,
                p.h_lat,
                p.w_lat,
                lat_h,
                lat_w,
                patch_in.add(cond_vis_off * (DIT_PATCH_DIM as usize)),
            );
            pack_audio_latent(
                p.out_audio_latents,
                p.audio_t,
                audio_in.add(cond_aud_off * audio_ch),
            );
            ptr::copy_nonoverlapping(ws.text_refined.ptr, ws.h.ptr, text_bytes);

            let mut prev_cmd = 0u64;
            if minimax_h3_hooks_contended(hooks) == 0 {
                let mut cmd = gpu_begin(gpu);
                let mut v_cursor = 0usize;
                let mut a_cursor = 0usize;
                for s in 0..(layout.seg_count as usize) {
                    let seg = *layout.segments.add(s);
                    let h_off = (seg.start as usize) * (DIT_DIM as usize) * size_of::<f32>();
                    match seg.kind {
                        MinimaxH3PackedSegKind::Text => {}
                        MinimaxH3PackedSegKind::Cond
                        | MinimaxH3PackedSegKind::RefImg
                        | MinimaxH3PackedSegKind::Video => {
                            let p_off = v_cursor * (DIT_PATCH_DIM as usize) * size_of::<f32>();
                            run_f32_mm(
                                dit,
                                &raw mut cmd,
                                &raw const (*dit).patch_proj_w,
                                0,
                                &raw const ws.patch_in,
                                p_off,
                                &raw const (*dit).patch_proj_b,
                                0,
                                &raw const ws.h,
                                h_off,
                                seg.count,
                                DIT_DIM,
                                DIT_PATCH_DIM,
                            );
                            v_cursor += seg.count as usize;
                        }
                        MinimaxH3PackedSegKind::CondAudio
                        | MinimaxH3PackedSegKind::RefAudio
                        | MinimaxH3PackedSegKind::Audio => {
                            let a_off = a_cursor * audio_ch * size_of::<f32>();
                            run_f32_mm(
                                dit,
                                &raw mut cmd,
                                &raw const (*dit).audio_patch_proj_w,
                                0,
                                &raw const ws.audio_in,
                                a_off,
                                &raw const (*dit).audio_patch_proj_b,
                                0,
                                &raw const ws.h,
                                h_off,
                                seg.count,
                                DIT_DIM,
                                MINIMAX_H3_AUDIO_LATENT_CHANNELS,
                            );
                            a_cursor += seg.count as usize;
                        }
                    }
                }
                gpu_commit(&raw mut cmd);
                prev_cmd = cmd.number;
            } else {
                let mut v_cursor = 0usize;
                let mut a_cursor = 0usize;
                for s in 0..(layout.seg_count as usize) {
                    if stopped {
                        break;
                    }
                    let seg = *layout.segments.add(s);
                    let h_off = (seg.start as usize) * (DIT_DIM as usize) * size_of::<f32>();
                    match seg.kind {
                        MinimaxH3PackedSegKind::Text => {}
                        MinimaxH3PackedSegKind::Cond
                        | MinimaxH3PackedSegKind::RefImg
                        | MinimaxH3PackedSegKind::Video => {
                            let p_off = v_cursor * (DIT_PATCH_DIM as usize) * size_of::<f32>();
                            if !run_f32_linear_sliced(
                                dit,
                                &raw const (*dit).patch_proj_w,
                                0,
                                &raw const ws.patch_in,
                                p_off,
                                &raw const (*dit).patch_proj_b,
                                0,
                                &raw const ws.h,
                                h_off,
                                seg.count,
                                DIT_DIM,
                                DIT_PATCH_DIM,
                                hooks,
                                &raw mut pace.patch_in,
                            ) {
                                stopped = true;
                            }
                            v_cursor += seg.count as usize;
                        }
                        MinimaxH3PackedSegKind::CondAudio
                        | MinimaxH3PackedSegKind::RefAudio
                        | MinimaxH3PackedSegKind::Audio => {
                            let a_off = a_cursor * audio_ch * size_of::<f32>();
                            if !run_f32_linear_sliced(
                                dit,
                                &raw const (*dit).audio_patch_proj_w,
                                0,
                                &raw const ws.audio_in,
                                a_off,
                                &raw const (*dit).audio_patch_proj_b,
                                0,
                                &raw const ws.h,
                                h_off,
                                seg.count,
                                DIT_DIM,
                                MINIMAX_H3_AUDIO_LATENT_CHANNELS,
                                hooks,
                                &raw mut pace.patch_in,
                            ) {
                                stopped = true;
                            }
                            a_cursor += seg.count as usize;
                        }
                    }
                }
                if stopped {
                    break;
                }
            }

            if !run_dit_blocks(
                dit,
                &raw const ws,
                layout.seq_len,
                layout.num_t as u32,
                p.lora,
                hooks,
                &raw mut pace,
                &raw mut prev_cmd,
            ) {
                stopped = true;
                minimax_h3_gpu_wait(gpu, prev_cmd);
                break;
            }

            // FinalLayer on both target video (`t_emb[0]`) and target audio (`t_emb[1]`).
            if minimax_h3_hooks_contended(hooks) == 0 {
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, (*dit).k_adaln);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*dit).final_adaln_w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_adaln_b, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.t_emb, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.mod_buf, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const final_adaln_p).cast::<c_void>(),
                    size_of::<DitAdalnParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    (DIT_FINAL_ADALN_OUT as u32).div_ceil(ELEM_THREADS),
                    VIDEO_FINAL_ADALN_T,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                // Modulate and project target video velocity.
                gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, target_video_h_off);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.mod_buf, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.final_mod_rows, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const ws.norm, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const final_norm_p).cast::<c_void>(),
                    size_of::<DitNormModParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    layout.target_video_rows as u32,
                    1,
                    1,
                    NORM_THREADS,
                    1,
                    1,
                );

                run_f32_mm(
                    dit,
                    &raw mut cmd,
                    &raw const (*dit).pdd_w,
                    0,
                    &raw const ws.norm,
                    0,
                    &raw const (*dit).pdd_b,
                    0,
                    &raw const ws.patch_out,
                    0,
                    layout.target_video_rows,
                    DIT_PATCH_DIM,
                    DIT_DIM,
                );

                // Modulate and project target audio velocity.
                gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, target_audio_h_off);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.mod_buf, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.final_audio_mod_rows, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const ws.norm, audio_norm_off);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const final_norm_p).cast::<c_void>(),
                    size_of::<DitNormModParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    layout.target_audio_rows as u32,
                    1,
                    1,
                    NORM_THREADS,
                    1,
                    1,
                );

                run_f32_mm(
                    dit,
                    &raw mut cmd,
                    &raw const (*dit).audio_out_w,
                    0,
                    &raw const ws.norm,
                    audio_norm_off,
                    &raw const (*dit).audio_out_b,
                    0,
                    &raw const ws.audio_out,
                    0,
                    layout.target_audio_rows,
                    MINIMAX_H3_AUDIO_LATENT_CHANNELS,
                    DIT_DIM,
                );

                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait(gpu, prev_cmd);
                minimax_h3_gpu_wait_hooks(gpu, cmd.number, hooks);
            } else {
                minimax_h3_gpu_wait(gpu, prev_cmd);
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, (*dit).k_adaln);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*dit).final_adaln_w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_adaln_b, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.t_emb, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.mod_buf, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const final_adaln_p).cast::<c_void>(),
                    size_of::<DitAdalnParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    (DIT_FINAL_ADALN_OUT as u32).div_ceil(ELEM_THREADS),
                    VIDEO_FINAL_ADALN_T,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, target_video_h_off);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.mod_buf, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.final_mod_rows, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const ws.norm, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const final_norm_p).cast::<c_void>(),
                    size_of::<DitNormModParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    layout.target_video_rows as u32,
                    1,
                    1,
                    NORM_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, (*dit).k_norm_mod);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, target_audio_h_off);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*dit).final_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.mod_buf, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.final_audio_mod_rows, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const ws.norm, audio_norm_off);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const final_norm_p).cast::<c_void>(),
                    size_of::<DitNormModParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    layout.target_audio_rows as u32,
                    1,
                    1,
                    NORM_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                let norm_cmd = cmd.number;

                if !run_f32_linear_sliced(
                    dit,
                    &raw const (*dit).pdd_w,
                    0,
                    &raw const ws.norm,
                    0,
                    &raw const (*dit).pdd_b,
                    0,
                    &raw const ws.patch_out,
                    0,
                    layout.target_video_rows,
                    DIT_PATCH_DIM,
                    DIT_DIM,
                    hooks,
                    &raw mut pace.patch_out,
                ) || !run_f32_linear_sliced(
                    dit,
                    &raw const (*dit).audio_out_w,
                    0,
                    &raw const ws.norm,
                    audio_norm_off,
                    &raw const (*dit).audio_out_b,
                    0,
                    &raw const ws.audio_out,
                    0,
                    layout.target_audio_rows,
                    MINIMAX_H3_AUDIO_LATENT_CHANNELS,
                    DIT_DIM,
                    hooks,
                    &raw mut pace.patch_out,
                ) {
                    minimax_h3_gpu_wait(gpu, norm_cmd);
                    stopped = true;
                    break;
                }
            }

            // Dual-stream flow-matching Euler step on native video and audio latents.
            let dt_v = (sigma_v - sigma_v_next) as f32;
            let dt_a = (sigma_a - sigma_a_next) as f32;
            unpatchify_video_euler_step(
                ws.patch_out.ptr.cast::<f32>(),
                p.t_lat,
                p.h_lat,
                p.w_lat,
                lat_h,
                lat_w,
                dt_v,
                p.out_video_latents,
            );
            unpack_audio_euler_step(
                ws.audio_out.ptr.cast::<f32>(),
                p.audio_t,
                dt_a,
                p.out_audio_latents,
            );
            if !hooks.is_null() && !(*hooks).image_steps_completed.is_null() {
                *(*hooks).image_steps_completed += 1;
            }
        }

        if !hooks.is_null() && !(*hooks).image_step.is_null() {
            *(*hooks).image_step = 0;
        }
        if !hooks.is_null() && !(*hooks).image_steps_total.is_null() {
            *(*hooks).image_steps_total = 0;
        }
        free_dit_workspace(&raw mut ws);
        if !lslot.is_null() {
            memory_pin(lslot, l_was_pinned as c_int);
            memory_touch(lslot);
        }
        memory_pin(wslot, was_pinned as c_int);
        memory_touch(wslot);
        minimax_h3_packed_layout_free(&raw mut layout);
        c_int::from(!stopped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Floating-point tolerance for RoPE coordinate comparisons.
    const TOL: f64 = 1e-4;
    /// Tight floating-point tolerance for flow-shift algebra checks.
    const SHIFT_TOL: f64 = 1e-12;

    /// Returns whether `a` and `b` lie within `tol`.
    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn video_frame_alignment_and_latent_rates() {
        assert_eq!(minimax_h3_video_align_frames(1), 5);
        assert_eq!(minimax_h3_video_align_frames(5), 5);
        assert_eq!(minimax_h3_video_align_frames(6), 22);
        assert_eq!(minimax_h3_video_align_frames(22), 22);
        assert_eq!(minimax_h3_video_align_frames(120), 124);
        assert_eq!(minimax_h3_video_align_frames(124), 124);
        assert_eq!(minimax_h3_video_align_frames(362), 362);

        assert_eq!(minimax_h3_video_latent_t(5), 2);
        assert_eq!(minimax_h3_video_latent_t(22), 7);
        assert_eq!(minimax_h3_video_latent_t(39), 12);
        assert_eq!(minimax_h3_video_latent_t(124), 37);
        assert_eq!(minimax_h3_video_latent_t(362), 107);

        assert_eq!(minimax_h3_video_audio_t(5), 8);
        assert_eq!(minimax_h3_video_audio_t(22), 37);
        assert_eq!(minimax_h3_video_audio_t(124), 207);
        assert_eq!(minimax_h3_video_audio_t(362), 603);
    }

    #[test]
    fn time_shift_sigma_matches_formula_and_roundtrips() {
        assert!(near(
            minimax_h3_time_shift_sigma(0.0, 1.0, 12.0),
            0.0,
            SHIFT_TOL
        ));
        assert!(near(
            minimax_h3_time_shift_sigma(1.0, 1.0, 12.0),
            1.0,
            SHIFT_TOL
        ));
        assert!(near(
            minimax_h3_time_shift_sigma(0.5, 1.0, 12.0),
            12.0 / 13.0,
            SHIFT_TOL
        ));
        assert!(near(
            minimax_h3_time_shift_sigma(0.5, 1.0, 3.0),
            3.0 / 4.0,
            SHIFT_TOL
        ));
        let sv = minimax_h3_time_shift_sigma(0.25, 1.0, 12.0);
        let sa = minimax_h3_time_shift_sigma(sv, 12.0, 3.0);
        let sa_direct = minimax_h3_time_shift_sigma(0.25, 1.0, 3.0);
        let sv_back = minimax_h3_time_shift_sigma(sa, 3.0, 12.0);
        assert!(near(sa, sa_direct, SHIFT_TOL));
        assert!(near(sv_back, sv, SHIFT_TOL));
    }

    #[test]
    fn packed_layout_t2va_fl2va_and_ref2va() {
        // SAFETY: All layout pointers are allocated and freed strictly within this test.
        unsafe {
            // T2VA: [text | audio | video], target 4x8 latents (2x4 = 8 patches/frame),
            // t_lat = 7 (22 frames), audio_t = 10.
            let mut lay = MinimaxH3PackedLayout::default();
            minimax_h3_packed_layout_build(
                5,
                ptr::null(),
                7,
                4,
                8,
                10,
                ptr::null(),
                0,
                ptr::null(),
                0,
                &raw mut lay,
            );
            assert_eq!(lay.seg_count, 3);
            assert_eq!((*lay.segments).kind, MINIMAX_H3_SEG_TEXT);
            assert_eq!((*lay.segments.add(1)).kind, MINIMAX_H3_SEG_AUDIO);
            assert_eq!((*lay.segments.add(2)).kind, MINIMAX_H3_SEG_VIDEO);
            assert_eq!(lay.num_t, 2);
            assert_eq!(lay.target_audio_start, 5);
            assert_eq!(lay.target_audio_rows, 20);
            assert_eq!(lay.target_video_start, 25);
            assert_eq!(lay.target_video_rows, 56);
            assert_eq!(lay.seq_len, 81);
            assert_eq!(*lay.mod_rows, 1);
            assert_eq!(*lay.mod_rows.add(4), 1);
            assert_eq!(*lay.mod_rows.add(5), 5);
            assert_eq!(*lay.mod_rows.add(24), 5);
            assert_eq!(*lay.mod_rows.add(25), 0);
            assert_eq!(*lay.mod_rows.add(80), 0);

            let w_low = f64::from(*lay.pos.add(3 * 25 + 2));
            let w_high = f64::from(*lay.pos.add(3 * (25 + 3) + 2));
            assert!(near(f64::from(*lay.pos.add(3 * 5)), 5.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * 5 + 1)), 0.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * 5 + 2)), w_low, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * 14)), 14.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * 15)), 5.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * 15 + 2)), w_high, TOL));

            assert!(near(f64::from(*lay.pos.add(3 * 25)), 5.0, TOL));
            assert!(near(
                f64::from(*lay.pos.add(3 * (25 + 8))),
                5.0 + 5.0 / 3.0,
                TOL
            ));
            assert!(near(
                f64::from(*lay.pos.add(3 * (25 + 2 * 8))),
                5.0 + 25.0 / 3.0,
                TOL
            ));
            assert!(near(
                f64::from(*lay.pos.add(3 * (25 + 5 * 8))),
                5.0 + 85.0 / 3.0,
                TOL
            ));
            assert!(near(f64::from(*lay.pos.add(3 * (25 + 6 * 8))), 35.0, TOL));
            minimax_h3_packed_layout_free(&raw mut lay);

            // FL2VA: first frame (idx 0) and last frame (idx 21) on a 22-frame target with mixed
            // vision/text prompt tags.
            let fl_tags: [c_int; 6] = [1, 0, 0, 0, 1, 1];
            let kfs = [
                MinimaxH3VideoKeyframe {
                    frame_index: 0,
                    t_lat: 1,
                    ..MinimaxH3VideoKeyframe::default()
                },
                MinimaxH3VideoKeyframe {
                    frame_index: 21,
                    t_lat: 1,
                    ..MinimaxH3VideoKeyframe::default()
                },
            ];
            minimax_h3_packed_layout_build(
                6,
                fl_tags.as_ptr(),
                7,
                4,
                4,
                10,
                kfs.as_ptr(),
                2,
                ptr::null(),
                0,
                &raw mut lay,
            );
            assert_eq!(lay.seg_count, 5);
            assert_eq!((*lay.segments).kind, MINIMAX_H3_SEG_TEXT);
            assert_eq!((*lay.segments.add(1)).kind, MINIMAX_H3_SEG_COND);
            assert_eq!((*lay.segments.add(2)).kind, MINIMAX_H3_SEG_COND);
            assert_eq!((*lay.segments.add(3)).kind, MINIMAX_H3_SEG_AUDIO);
            assert_eq!((*lay.segments.add(4)).kind, MINIMAX_H3_SEG_VIDEO);
            assert_eq!(lay.num_t, 3);
            assert_eq!(*lay.mod_rows, 1);
            assert_eq!(*lay.mod_rows.add(1), 0);
            assert_eq!(*lay.mod_rows.add(6), 6);
            assert_eq!(*lay.mod_rows.add(13), 6);
            assert!(near(f64::from(*lay.pos.add(3 * 6)), 6.0, TOL));
            assert!(near(
                f64::from(*lay.pos.add(3 * 10)),
                6.0 + 21.0 * (5.0 / 3.0),
                TOL
            ));
            minimax_h3_packed_layout_free(&raw mut lay);

            // REF2VA: image ref + standalone audio ref + paired video+audio ref (audio rows
            // packed before video rows).
            let refs = [
                MinimaxH3VideoRef {
                    kind: MINIMAX_H3_VIDEO_REF_IMAGE,
                    t_lat: 1,
                    h_lat: 4,
                    w_lat: 4,
                    ..MinimaxH3VideoRef::default()
                },
                MinimaxH3VideoRef {
                    kind: MINIMAX_H3_VIDEO_REF_AUDIO,
                    audio_t: 6,
                    ..MinimaxH3VideoRef::default()
                },
                MinimaxH3VideoRef {
                    kind: MINIMAX_H3_VIDEO_REF_VIDEO_AUDIO,
                    t_lat: 2,
                    h_lat: 4,
                    w_lat: 16,
                    audio_t: 10,
                    ..MinimaxH3VideoRef::default()
                },
            ];
            minimax_h3_packed_layout_build(
                4,
                ptr::null(),
                2,
                4,
                4,
                8,
                ptr::null(),
                0,
                refs.as_ptr(),
                3,
                &raw mut lay,
            );
            assert_eq!(lay.seg_count, 7);
            assert_eq!((*lay.segments).kind, MINIMAX_H3_SEG_TEXT);
            assert_eq!((*lay.segments.add(1)).kind, MINIMAX_H3_SEG_REF_IMG);
            assert_eq!((*lay.segments.add(2)).kind, MINIMAX_H3_SEG_REF_AUDIO);
            assert_eq!((*lay.segments.add(3)).kind, MINIMAX_H3_SEG_REF_AUDIO);
            assert_eq!((*lay.segments.add(4)).kind, MINIMAX_H3_SEG_REF_IMG);
            assert_eq!((*lay.segments.add(5)).kind, MINIMAX_H3_SEG_AUDIO);
            assert_eq!((*lay.segments.add(6)).kind, MINIMAX_H3_SEG_VIDEO);
            assert_eq!(lay.num_t, 4);

            let r_aud1 = (*lay.segments.add(2)).start as usize;
            let r_aud2 = (*lay.segments.add(3)).start as usize;
            let r_vid2 = (*lay.segments.add(4)).start as usize;
            assert_eq!(*lay.mod_rows.add(r_aud1), 11);
            assert_eq!(*lay.mod_rows.add(r_aud2), 11);
            assert_eq!(*lay.mod_rows.add(r_vid2), 6);

            let r_img0 = (*lay.segments.add(1)).start as usize;
            let tgt_aud = lay.target_audio_start as usize;
            let tgt_vid = lay.target_video_start as usize;
            assert!(near(f64::from(*lay.pos.add(3 * r_img0)), 4.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * r_aud1)), 5.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * r_aud2)), 11.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * r_vid2)), 11.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * tgt_aud)), 21.0, TOL));
            assert!(near(f64::from(*lay.pos.add(3 * tgt_vid)), 21.0, TOL));

            let target_w_low = f64::from(*lay.pos.add(3 * tgt_aud + 2));
            let standalone_w_low = f64::from(*lay.pos.add(3 * r_aud1 + 2));
            let paired_w_low = f64::from(*lay.pos.add(3 * r_aud2 + 2));
            let paired_vid_w_low = f64::from(*lay.pos.add(3 * r_vid2 + 2));
            assert!(near(standalone_w_low, target_w_low, TOL));
            assert!(near(paired_w_low, paired_vid_w_low, TOL));
            assert!(!near(paired_w_low, target_w_low, 0.1));

            let ws_bytes = minimax_h3_dit_video_workspace_bytes(
                4,
                lay.total_vis,
                lay.target_video_rows,
                lay.total_audio,
                lay.target_audio_rows,
                ptr::null(),
            );
            assert!(ws_bytes > 0);
            minimax_h3_packed_layout_free(&raw mut lay);
        }
    }
}
