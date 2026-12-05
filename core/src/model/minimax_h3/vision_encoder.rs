//! MiniMax-H3 Qwen3-VL BF16 vision tower and multimodal prompt conditioning assembly.
//!
//! Runs 27 ViT layers (width 1152, 16 heads of 72 dims padded to 128), bilinear 48x48
//! position embedding interpolation, 2D split-half RoPE, a main pre-norm patch merger,
//! and three DeepStack post-norm mergers attached to blocks 8, 16, and 24. Also provides
//! reference image sizing helpers and multimodal prompt conditioning for image edits and
//! video generation (`T2VA`, `FL2VA`, `REF2VA`).

use core::ffi::{c_char, c_double, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;
use std::ffi::CString;

use crate::base::die_msg;
use crate::engine::resample::{ResampleFilter, resize_rgb_pillow};
use crate::engine::safetensors::{Tensor, TensorIndex};
use crate::engine::tokenizer::Tokenizer;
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

use super::quant::{
    MINIMAX_H3_PIXEL_MAX, MINIMAX_H3_POS_AXES, MINIMAX_H3_QKV_PARTS, MINIMAX_H3_RGB_CHANNELS,
    MINIMAX_H3_VEC4_WIDTH, MinimaxH3RunHooks, PaddedBf16Param, bf16_to_f32, c_alloc_zeroed,
    fill_padded_bf16, get_tensor, minimax_h3_gpu_wait, minimax_h3_gpu_wait_hooks,
    minimax_h3_hooks_contended, minimax_h3_read_tensor_bytes, minimax_h3_should_stop,
    to_weight_tensor, vec_zeroed,
};
use super::text_encoder::{
    MINIMAX_H3_TEXT_DEEPSTACK_LAYERS, MINIMAX_H3_TEXT_DIM, MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
    MINIMAX_H3_TEXT_VISION_END_TOKEN, MINIMAX_H3_TEXT_VISION_START_TOKEN, MinimaxH3TextEncoder,
    minimax_h3_text_encoder_encode_prompt, minimax_h3_text_encoder_encode_tokens,
    minimax_h3_text_encoder_gpu, minimax_h3_text_encoder_tensors, minimax_h3_text_encoder_tokenize,
    minimax_h3_text_encoder_tokenizer, minimax_h3_text_encoder_workspace_bytes,
    minimax_h3_tokenize_video_text,
};

/// Number of vision transformer blocks (`depth = 27`).
const VIS_LAYERS: c_int = 27;

/// Vision hidden width (`hidden_size = 1152`).
const VIS_DIM: c_int = 1152;

/// Number of attention heads in each vision block (`num_heads = 16`).
const VIS_HEADS: c_int = 16;

/// Padded attention head width in head-major BF16 buffers (72 padded to 128).
const VIS_PAD_HEAD: c_int = 128;

/// Contiguous fused QKV projection output width (`3 * 1152 = 3456`).
const VIS_QKV_WIDTH: c_int = MINIMAX_H3_QKV_PARTS * VIS_DIM;

/// Unpadded vision MLP intermediate width (`intermediate_size = 4304`).
const VIS_MLP_RAW: c_int = 4304;

/// Vision MLP intermediate width zero-padded to a multiple of 64 (`4352`).
const VIS_MLP_PAD: c_int = 4352;

/// Side length in pixels of one square spatial patch (`patch_size = 16`).
const VIS_PATCH_SIDE: c_int = 16;

/// Pixels per spatial patch (`16 * 16 = 256`).
const VIS_PATCH_AREA: c_int = VIS_PATCH_SIDE * VIS_PATCH_SIDE;

/// Frames grouped into one temporal patch (`temporal_patch_size = 2`).
const VIS_TEMPORAL_PATCH: c_int = 2;

/// Patches merged along each spatial axis (`spatial_merge_size = 2`).
const VIS_MERGE_SIDE: c_int = 2;

/// Patches combined into one merged visual token (`2 * 2 = 4`).
const VIS_MERGE_UNIT: c_int = VIS_MERGE_SIDE * VIS_MERGE_SIDE;

/// Scalar FP32 values per patch input row (`3 * 2 * 256 = 1536`).
const VIS_PATCH_DIM: c_int = MINIMAX_H3_RGB_CHANNELS * VIS_TEMPORAL_PATCH * VIS_PATCH_AREA;

/// Concatenated hidden width after a 2x2 spatial merge (`1152 * 4 = 4608`).
const VIS_MERGE_DIM: c_int = VIS_DIM * VIS_MERGE_UNIT;

/// Entries in the learned 48x48 position embedding table (`num_position_embeddings = 2304`).
const VIS_POS_ENTRIES: c_int = 2304;

/// Per-axis 2D RoPE inverse frequency count (`72 / 4 = 18`).
const VIS_ROPE_FREQS: c_int = 18;

/// Pixel rounding multiple for vision and VAE reference dimensions (`CANVAS_MULTIPLE = 32`).
const REF_GRID_MULTIPLE: c_int = 32;

/// Target short edge in pixels for Qwen3-VL image-edit reference images.
const REF_VISION_SHORT_EDGE: c_int = 1024;

/// Minimum short edge in pixels for VAE reference image sizing.
const REF_VAE_MIN_SHORT_EDGE: c_int = 1024;

/// Maximum short edge in pixels for VAE reference image sizing.
const REF_VAE_MAX_SHORT_EDGE: c_int = 2048;

/// Minimum pixel area enforced by `smart_resize` (`3136`).
const REF_SMART_MIN_PIXELS: c_int = 3136;

/// Maximum pixel area enforced by `smart_resize` (`12845056`).
const REF_SMART_MAX_PIXELS: c_int = 12_845_056;

/// Tokens flanking each vision block (`<|vision_start|>` and `<|vision_end|>`).
const REF_VISION_DELIMITERS: c_int = 2;

/// Token capacity reserved for one image-edit label (`"Picture N: "`).
const REF_LABEL_MAX_TOKENS: c_int = 16;

/// Combined template token budget per image-edit reference image.
const REF_TEMPLATE_TOKENS: c_int = REF_LABEL_MAX_TOKENS + REF_VISION_DELIMITERS;

/// Guard slots added to sequence capacity allocations.
const REF_SEQ_GUARD_TOKENS: c_int = 4;

/// Per-label token bound for video presentation markers (`"<Picture N>: "`, timestamps).
const VIDEO_LABEL_MAX_TOKENS: c_int = 48;

/// Default reference-video sampling rate in frames per second for Qwen3-VL conditioning.
const VIDEO_COND_SAMPLE_FPS: f64 = 2.0;

/// Pair-midpoint interpolation weight (`0.5`) for 2-frame video block timestamps.
const VIDEO_TIMESTAMP_MIDPOINT: f64 = 0.5;

/// Activation-sized working buffers held simultaneously (`h`, `norm`, and `attn_out`).
const VIS_ACTIVATION_BUFFERS: usize = 3;

/// Vision block indices from which DeepStack features are extracted.
const DEEPSTACK_LAYERS: [c_int; MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as usize] = [8, 16, 24];

/// Vision LayerNorm epsilon (`1e-6`).
const VIS_NORM_EPS: f32 = 1e-6;

/// Base frequency for 2D vision split-half RoPE (`10000.0`).
const VIS_ROPE_THETA: f64 = 10_000.0;

/// Scale converting `[0, 255]` pixel channels to `[-1, 1]` with `mean = 0.5, std = 0.5`.
const PIXEL_NORM_SCALE: f32 = 2.0 / MINIMAX_H3_PIXEL_MAX;

/// Row tile height matching `minimax_h3_vision.metal`.
const TILE_M: u32 = 64;

/// Output column tile width matching `minimax_h3_dit.metal`.
const TILE_N: u32 = 64;

/// Threads per threadgroup for cooperative BF16 matrix multiplication and attention.
const MM_THREADS: u32 = 128;

/// Threads per threadgroup for `minimax_h3_layernorm`.
const NORM_THREADS: u32 = 256;

/// Threads per threadgroup for `minimax_h3_vis_heads`.
const HEADS_THREADS: u32 = 64;

/// Threads per threadgroup for elementwise kernels (`add`, `gelu_tanh`, `gelu_exact`).
const ELEM_THREADS: u32 = 256;

/// Threads per threadgroup along X for `minimax_h3_x_bf16` and `minimax_h3_vis_pos_add`.
const GRID2D_THREADS: u32 = 32;

/// AdaLN modality tag marking visual tokens and their flanking delimiters.
const TAG_VISUAL: c_int = 0;

/// AdaLN modality tag marking text and label tokens.
const TAG_TEXT: c_int = 1;

/// Sentinel token ID marking merged visual embedding positions overridden before layer 0.
const VISUAL_SLOT_TOKEN_ID: c_int = -1;

/// One 8-bit sRGB reference image passed for multimodal prompt encoding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3RefImage {
    /// Interleaved 8-bit sRGB pixels `[height, width, 3]`.
    pub rgb: *const u8,
    /// Image width in pixels.
    pub width: c_int,
    /// Image height in pixels.
    pub height: c_int,
}

/// Vision tower patches and prompt tokens of one reference image.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3RefTokens {
    /// 16 by 16 pixel patches that the vision tower reads.
    pub patches: c_int,
    /// Merged tokens that the image takes in the prompt, one per 2 by 2 patches.
    pub tokens: c_int,
}

/// Kind of one conditioning item in a MiniMax-H3 video prompt presentation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MinimaxH3VideoCondKind {
    /// Single RGB image labeled `"<Picture i>: "` followed by one vision block.
    #[default]
    Image = 0,
    /// Audio reference labeled `"<Audio j>: "` with no vision tokens.
    Audio = 1,
    /// Video clip sampled at 2 fps labeled `"<Video k>: "` plus per-pair timestamps and
    /// 2-frame vision blocks.
    Video = 2,
}

/// C-header enumerator alias for [`MinimaxH3VideoCondKind::Image`].
pub const MINIMAX_H3_VIDEO_COND_IMAGE: MinimaxH3VideoCondKind = MinimaxH3VideoCondKind::Image;

/// C-header enumerator alias for [`MinimaxH3VideoCondKind::Audio`].
pub const MINIMAX_H3_VIDEO_COND_AUDIO: MinimaxH3VideoCondKind = MinimaxH3VideoCondKind::Audio;

/// C-header enumerator alias for [`MinimaxH3VideoCondKind::Video`].
pub const MINIMAX_H3_VIDEO_COND_VIDEO: MinimaxH3VideoCondKind = MinimaxH3VideoCondKind::Video;

/// One conditioning item passed to MiniMax-H3 video prompt planning or encoding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3VideoCondItem {
    /// Conditioning modality kind.
    pub kind: MinimaxH3VideoCondKind,
    /// Packed 8-bit sRGB frames `[frame_count, height, width, 3]` for image or video items;
    /// may be null during planning or for audio items.
    pub rgb: *const u8,
    /// Frame width in pixels for image or video items (`0` for audio).
    pub width: c_int,
    /// Frame height in pixels for image or video items (`0` for audio).
    pub height: c_int,
    /// Frame count (`1` for image, `>= 1` for 2 fps video, `0` for audio).
    pub frame_count: c_int,
    /// Optional per-frame timestamps in seconds for video items; when null, frame `i` uses
    /// `i / 2.0` seconds.
    pub timestamps: *const c_double,
}

impl Default for MinimaxH3VideoCondItem {
    fn default() -> Self {
        Self {
            kind: MinimaxH3VideoCondKind::Image,
            rgb: ptr::null(),
            width: 0,
            height: 0,
            frame_count: 0,
            timestamps: ptr::null(),
        }
    }
}

/// Token, tag, MRoPE position, and peak GPU memory plan for a MiniMax-H3 video prompt.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3VideoPromptLayout {
    /// Token IDs `[seq_len]`; `-1` marks merged visual embedding slots.
    pub ids: *mut c_int,
    /// AdaLN modality tags `[seq_len]`: `0` on vision blocks (including delimiters), `1` on
    /// text and labels.
    pub tags: *mut c_int,
    /// Qwen3-VL MRoPE coordinates `[seq_len * 3]` as `(t, h, w)` triples.
    pub pos_ids: *mut c_int,
    /// Sequence indices `[visual_tokens]` of all merged visual embedding slots.
    pub vis_indices: *mut c_int,
    /// Start index in `ids` of each vision block `[vision_blocks]`.
    pub block_starts: *mut c_int,
    /// Merged visual token count of each vision block `[vision_blocks]`.
    pub block_merged: *mut c_int,
    /// Patch grid height of each vision block `[vision_blocks]`.
    pub block_grid_h: *mut c_int,
    /// Patch grid width of each vision block `[vision_blocks]`.
    pub block_grid_w: *mut c_int,
    /// Total token count passed to Qwen3-VL.
    pub seq_len: c_int,
    /// Total vision blocks (one per image and one per 2-frame video pair).
    pub vision_blocks: c_int,
    /// Sum of merged visual tokens across all vision blocks.
    pub visual_tokens: c_int,
    /// Peak GPU bytes held while encoding all vision blocks and text layers.
    pub peak_bytes: u64,
}

impl Default for MinimaxH3VideoPromptLayout {
    fn default() -> Self {
        Self {
            ids: ptr::null_mut(),
            tags: ptr::null_mut(),
            pos_ids: ptr::null_mut(),
            vis_indices: ptr::null_mut(),
            block_starts: ptr::null_mut(),
            block_merged: ptr::null_mut(),
            block_grid_h: ptr::null_mut(),
            block_grid_w: ptr::null_mut(),
            seq_len: 0,
            vision_blocks: 0,
            visual_tokens: 0,
            peak_bytes: 0,
        }
    }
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
    /// Non-zero when a per-channel scale vector is applied.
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

/// Parameters passed to `minimax_h3_layernorm`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParam {
    /// Row width in floats.
    n: u32,
    /// Normalization epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_vis_pos_add`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisPosAddParam {
    /// Patch grid height (`h_bar / 16`).
    grid_h: u32,
    /// Patch grid width (`w_bar / 16`).
    grid_w: u32,
}

/// Parameters passed to `minimax_h3_vis_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisHeadsParam {
    /// Patch token count.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
    /// Patch grid height.
    grid_h: u32,
    /// Patch grid width.
    grid_w: u32,
}

/// Parameters passed to `minimax_h3_vis_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisAttendParam {
    /// Patch token count.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
}

/// Parameters for zero-padding a BF16 bias vector to FP32 of length `len_out`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PaddedBiasParam {
    /// Source BF16 bias tensor `[len_in]`.
    tensor: Tensor,
    /// Unpadded element count.
    len_in: c_int,
    /// Padded element count.
    len_out: c_int,
}

/// Raw and 64-aligned matrix dimensions passed when registering a vision linear layer.
#[derive(Clone, Copy)]
struct VisLinShape {
    /// Unpadded output width in rows.
    n_raw: c_int,
    /// Unpadded input width in columns.
    k_raw: c_int,
    /// Padded output width in rows (multiple of 64).
    n_pad: c_int,
    /// Padded input width in columns (multiple of 64).
    k_pad: c_int,
}

/// One BF16 linear projection with FP32 bias.
#[derive(Clone, Copy, Default)]
struct VisLin {
    /// Page-aligned BF16 weight matrix `[n, k]`.
    w: Buf,
    /// FP32 bias vector `[n]`.
    bias: Buf,
    /// Output width (multiple of 64).
    n: c_int,
    /// Inner width (multiple of 64).
    k: c_int,
}

/// Weights for one BF16 Qwen3-VL vision transformer block.
#[derive(Clone, Copy, Default)]
struct VisBlock {
    /// Pre-attention LayerNorm weights (FP32, 1152).
    norm1_w: Buf,
    /// Pre-attention LayerNorm bias (FP32, 1152).
    norm1_b: Buf,
    /// Pre-MLP LayerNorm weights (FP32, 1152).
    norm2_w: Buf,
    /// Pre-MLP LayerNorm bias (FP32, 1152).
    norm2_b: Buf,
    /// Contiguous QKV projection (`3456 x 1152`).
    qkv: VisLin,
    /// Attention output projection (`1152 x 1152`).
    proj: VisLin,
    /// Tanh-GELU MLP `fc1` (`4352 x 1152` padded).
    fc1: VisLin,
    /// Tanh-GELU MLP `fc2` (`1152 x 4352` padded).
    fc2: VisLin,
}

/// Weights for one patch merger (main pre-norm or DeepStack post-norm).
#[derive(Clone, Copy, Default)]
struct VisMerger {
    /// LayerNorm weight (`1152` for main merger, `4608` for DeepStack).
    norm_w: Buf,
    /// LayerNorm bias (`1152` for main merger, `4608` for DeepStack).
    norm_b: Buf,
    /// First BF16 projection (`4608 x 4608`).
    fc1: VisLin,
    /// Second BF16 projection (`5120 x 4608`).
    fc2: VisLin,
    /// Non-zero when LayerNorm runs after 2x2 merge (DeepStack).
    post_norm: c_int,
}

/// Transient workspace buffers allocated for one vision encode call.
#[derive(Default)]
struct VisWorkspace {
    /// Patchified pixel rows `[num_patches, 1536]`.
    patch_in: Buf,
    /// Vision hidden stream `[num_patches, 1152]`.
    h: Buf,
    /// Normalized activation staging `[num_patches, 1152]`.
    norm: Buf,
    /// Padded BF16 activation staging `[padded_patches, 4608]`.
    xb: Buf,
    /// Contiguous QKV rows `[num_patches, 3456]`.
    qkv: Buf,
    /// Attention output rows `[num_patches, 1152]`.
    attn_out: Buf,
    /// Head-major padded BF16 Q `[16, padded_patches, 128]`.
    qh: Buf,
    /// Head-major padded BF16 K `[16, padded_patches, 128]`.
    kh: Buf,
    /// Head-major padded BF16 V `[16, padded_patches, 128]`.
    vh: Buf,
    /// MLP intermediate `[num_patches, 4352]`.
    mlp_mid: Buf,
    /// Merger hidden rows `[n_merged, 4608]`.
    merge_mid: Buf,
}

/// Byte sizes of the vision tower's working buffers for one image or video block.
struct VisWorkspaceSizes {
    /// Patch pixels (`patches * VIS_PATCH_DIM` FP32).
    patch_in: usize,
    /// One activation (`patches * VIS_DIM` FP32): `h`, `norm`, and `attn_out` each.
    activation: usize,
    /// BF16 matmul input (`padded * VIS_MERGE_DIM` BF16).
    xb: usize,
    /// Fused QKV rows (`patches * VIS_QKV_WIDTH` FP32).
    qkv: usize,
    /// One head-major BF16 buffer: `qh`, `kh`, and `vh` each.
    heads: usize,
    /// MLP hidden rows (`patches * VIS_MLP_PAD` FP32).
    mlp_mid: usize,
    /// Merger hidden rows (`merged * VIS_MERGE_DIM` FP32).
    merge_mid: usize,
}

/// Pair of pre-sized RGB frames passed into `encode_vision_pair`.
struct VisFramePair {
    /// Frame at temporal slot 0 (`[height, width, 3]`).
    rgb0: *const u8,
    /// Frame at temporal slot 1 (`[height, width, 3]`; equals `rgb0` for a single image).
    rgb1: *const u8,
    /// Pre-sized width (positive multiple of 32).
    width: c_int,
    /// Pre-sized height (positive multiple of 32).
    height: c_int,
}

/// Encoded vision embeddings and grid dimensions for one reference image or video block.
#[derive(Clone, Copy, Default)]
struct EncodedRefVis {
    /// Merged visual embeddings `[n_merged, 5120]` on GPU.
    merged: Buf,
    /// Three DeepStack feature tensors `[n_merged, 5120]` on GPU.
    deepstack: [Buf; MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as usize],
    /// Patch grid height (`height / 16`).
    grid_h: c_int,
    /// Patch grid width (`width / 16`).
    grid_w: c_int,
    /// Merged token count (`(grid_h / 2) * (grid_w / 2)`).
    n_merged: c_int,
    /// Start token index of this block's visual embeddings in the full sequence.
    start_idx: c_int,
}

/// Loaded MiniMax-H3 Qwen3-VL vision tower handle.
pub struct MinimaxH3VisionEncoder {
    /// Borrowed GPU device from `MinimaxH3TextEncoder`.
    gpu: *mut Gpu,
    /// Non-evictable automatic slot tracking transient vision encode buffers.
    workspace_slot: MemorySlot,
    /// On-demand full-residence weight group for all vision weights.
    weights: *mut WeightGroup,
    /// Patch embedding linear (`1152 x 1536`).
    patch_embed: VisLin,
    /// Learned 48x48 BF16 position embedding table `[2304, 1152]`.
    pos_embed: Buf,
    /// 2D vision RoPE inverse frequencies (FP32, 18).
    inv_freq: Buf,
    /// 27 BF16 vision transformer blocks.
    blocks: [VisBlock; VIS_LAYERS as usize],
    /// Main pre-norm patch merger.
    merger: VisMerger,
    /// DeepStack post-norm mergers attached to vision blocks 8, 16, and 24.
    deepstack: [VisMerger; MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as usize],
    /// Compiled `minimax_h3_x_bf16` kernel index.
    k_x_bf16: c_int,
    /// Compiled `minimax_h3_mm_bf16` kernel index.
    k_mm_bf16: c_int,
    /// Compiled `minimax_h3_layernorm` kernel index.
    k_layernorm: c_int,
    /// Compiled `minimax_h3_add` kernel index.
    k_add: c_int,
    /// Compiled `minimax_h3_vis_pos_add` kernel index.
    k_vis_pos_add: c_int,
    /// Compiled `minimax_h3_gelu_tanh` kernel index.
    k_gelu_tanh: c_int,
    /// Compiled `minimax_h3_gelu_exact` kernel index.
    k_gelu_exact: c_int,
    /// Compiled `minimax_h3_vis_heads` kernel index.
    k_vis_heads: c_int,
    /// Compiled `minimax_h3_vis_attend` kernel index.
    k_vis_attend: c_int,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<MinimaxH3RefImage>() == 16);
    assert!(offset_of!(MinimaxH3RefImage, rgb) == 0);
    assert!(offset_of!(MinimaxH3RefImage, width) == 8);
    assert!(offset_of!(MinimaxH3RefImage, height) == 12);
    assert!(size_of::<MinimaxH3RefTokens>() == 8);
    assert!(size_of::<MinimaxH3VideoCondKind>() == size_of::<c_int>());
    assert!(size_of::<MinimaxH3VideoCondItem>() == 40);
    assert!(offset_of!(MinimaxH3VideoCondItem, kind) == 0);
    assert!(offset_of!(MinimaxH3VideoCondItem, rgb) == 8);
    assert!(offset_of!(MinimaxH3VideoCondItem, width) == 16);
    assert!(offset_of!(MinimaxH3VideoCondItem, height) == 20);
    assert!(offset_of!(MinimaxH3VideoCondItem, frame_count) == 24);
    assert!(offset_of!(MinimaxH3VideoCondItem, timestamps) == 32);
    assert!(size_of::<MinimaxH3VideoPromptLayout>() == 88);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, ids) == 0);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, tags) == 8);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, pos_ids) == 16);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, vis_indices) == 24);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, block_starts) == 32);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, block_merged) == 40);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, block_grid_h) == 48);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, block_grid_w) == 56);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, seq_len) == 64);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, vision_blocks) == 68);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, visual_tokens) == 72);
    assert!(offset_of!(MinimaxH3VideoPromptLayout, peak_bytes) == 80);
    assert!(size_of::<Bf16XParam>() == 16);
    assert!(size_of::<Bf16MMParam>() == 20);
    assert!(size_of::<LayerNormParam>() == 8);
    assert!(size_of::<VisPosAddParam>() == 8);
    assert!(size_of::<VisHeadsParam>() == 16);
    assert!(size_of::<VisAttendParam>() == 8);
};

/// Generates the 18 FP32 per-axis inverse frequencies `10000^(-i / 18)`.
unsafe extern "C" fn fill_vis_inv_freq(buffer: *mut Buf, _context: *const c_void) {
    // SAFETY: `(*buffer).ptr` is page-aligned and sized for `VIS_ROPE_FREQS` floats.
    let out = unsafe {
        core::slice::from_raw_parts_mut((*buffer).ptr.cast::<f32>(), VIS_ROPE_FREQS as usize)
    };
    let total = f64::from(VIS_ROPE_FREQS);
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (1.0 / VIS_ROPE_THETA.powf(i as f64 / total)) as f32;
    }
}

/// Loads a BF16 bias tensor `[len_in]` into a zero-padded FP32 buffer `[len_out]`.
unsafe extern "C" fn fill_padded_bias(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` holds a 16-byte-aligned `PaddedBiasParam`; `(*buffer).ptr` is aligned.
    unsafe {
        let p = *context.cast::<PaddedBiasParam>();
        let len_in = p.len_in as usize;
        let len_out = p.len_out as usize;
        let raw_bytes = len_in * size_of::<u16>();
        let mut raw = vec_zeroed(len_in, 0u16);
        minimax_h3_read_tensor_bytes(p.tensor, raw.as_mut_ptr().cast::<c_void>(), raw_bytes);
        let dst = core::slice::from_raw_parts_mut((*buffer).ptr.cast::<f32>(), len_out);
        dst.fill(0.0);
        for (slot, &bits) in dst[..len_in].iter_mut().zip(&raw) {
            *slot = bf16_to_f32(bits);
        }
    }
}

/// Registers a BF16 linear layer (with optional row or column zero-padding) into `group`.
///
/// # Safety
/// `group`, `tensors`, and `lin` must point to live objects, with `lin` at a stable address.
unsafe fn add_vis_lin(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    lin: *mut VisLin,
    shape: VisLinShape,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable `lin`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let b = get_tensor(tensors, &format!("{prefix}.bias"));
        let expected_w = (shape.n_raw as u64) * (shape.k_raw as u64) * size_of::<u16>() as u64;
        if w.dtype != c_int::from(b'b') || w.size != expected_w {
            die_msg(&format!("unexpected vision BF16 weight size for {prefix}"));
        }
        if b.dtype != c_int::from(b'b') || b.ndim != 1 || b.shape[0] != i64::from(shape.n_raw) {
            die_msg(&format!("unexpected vision BF16 bias shape for {prefix}"));
        }
        (*lin).n = shape.n_pad;
        (*lin).k = shape.k_pad;
        if shape.n_raw == shape.n_pad && shape.k_raw == shape.k_pad {
            weight_group_add_tensor(group, &raw mut (*lin).w, to_weight_tensor(w), 0);
            weight_group_add_vector(group, &raw mut (*lin).bias, to_weight_tensor(b), 0.0, 0);
        } else {
            let wp = PaddedBf16Param {
                tensor: w,
                rows_in: shape.n_raw,
                cols_in: shape.k_raw,
                rows_out: shape.n_pad,
                cols_out: shape.k_pad,
            };
            weight_group_add_generated(
                group,
                &raw mut (*lin).w,
                (shape.n_pad as usize) * (shape.k_pad as usize) * size_of::<u16>(),
                fill_padded_bf16,
                (&raw const wp).cast::<c_void>(),
                size_of::<PaddedBf16Param>(),
            );
            if shape.n_raw == shape.n_pad {
                weight_group_add_vector(group, &raw mut (*lin).bias, to_weight_tensor(b), 0.0, 0);
            } else {
                let bp = PaddedBiasParam {
                    tensor: b,
                    len_in: shape.n_raw,
                    len_out: shape.n_pad,
                };
                weight_group_add_generated(
                    group,
                    &raw mut (*lin).bias,
                    (shape.n_pad as usize) * size_of::<f32>(),
                    fill_padded_bias,
                    (&raw const bp).cast::<c_void>(),
                    size_of::<PaddedBiasParam>(),
                );
            }
        }
    }
}

/// Registers one patch merger (main pre-norm or DeepStack post-norm) into `group`.
///
/// # Safety
/// `group`, `tensors`, and `merger` must point to live objects, with `merger` at a stable address.
unsafe fn add_vis_merger(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    merger: *mut VisMerger,
    post_norm: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable `merger`.
    unsafe {
        (*merger).post_norm = post_norm;
        let norm_dim = if post_norm != 0 {
            VIS_MERGE_DIM
        } else {
            VIS_DIM
        };
        let nw = get_tensor(tensors, &format!("{prefix}.norm.weight"));
        let nb = get_tensor(tensors, &format!("{prefix}.norm.bias"));
        if nw.shape[0] != i64::from(norm_dim) || nb.shape[0] != i64::from(norm_dim) {
            die_msg(&format!("unexpected vision merger norm shape for {prefix}"));
        }
        weight_group_add_vector(
            group,
            &raw mut (*merger).norm_w,
            to_weight_tensor(nw),
            0.0,
            0,
        );
        weight_group_add_vector(
            group,
            &raw mut (*merger).norm_b,
            to_weight_tensor(nb),
            0.0,
            0,
        );
        add_vis_lin(
            group,
            tensors,
            &raw mut (*merger).fc1,
            VisLinShape {
                n_raw: VIS_MERGE_DIM,
                k_raw: VIS_MERGE_DIM,
                n_pad: VIS_MERGE_DIM,
                k_pad: VIS_MERGE_DIM,
            },
            &format!("{prefix}.linear_fc1"),
        );
        add_vis_lin(
            group,
            tensors,
            &raw mut (*merger).fc2,
            VisLinShape {
                n_raw: MINIMAX_H3_TEXT_DIM,
                k_raw: VIS_MERGE_DIM,
                n_pad: MINIMAX_H3_TEXT_DIM,
                k_pad: VIS_MERGE_DIM,
            },
            &format!("{prefix}.linear_fc2"),
        );
    }
}

/// Scales `(width, height)` keeping aspect ratio so its short edge lies in `[low, high]`,
/// rounding each axis to `REF_GRID_MULTIPLE` (32 px).
fn size_short_edge(width: c_int, height: c_int, low: c_int, high: c_int) -> (c_int, c_int) {
    let short_side = width.min(height);
    let target = short_side.clamp(low, high);
    let scale = f64::from(target) / f64::from(short_side);
    let factor = f64::from(REF_GRID_MULTIPLE);
    let rw = ((f64::from(width) * scale / factor).round() as i64 as c_int * REF_GRID_MULTIPLE)
        .max(REF_GRID_MULTIPLE);
    let rh = ((f64::from(height) * scale / factor).round() as i64 as c_int * REF_GRID_MULTIPLE)
        .max(REF_GRID_MULTIPLE);
    (rw, rh)
}

/// Computes Qwen-VL `smart_resize` dimensions rounded to 32 px with area clamped into
/// `[REF_SMART_MIN_PIXELS, REF_SMART_MAX_PIXELS]`.
fn smart_resize_32(width: c_int, height: c_int) -> (c_int, c_int) {
    let factor = REF_GRID_MULTIPLE;
    let factor_f = f64::from(factor);
    let mut h_bar = ((f64::from(height) / factor_f).round() as i64 as c_int * factor).max(factor);
    let mut w_bar = ((f64::from(width) / factor_f).round() as i64 as c_int * factor).max(factor);
    let area = i64::from(h_bar) * i64::from(w_bar);
    if area > i64::from(REF_SMART_MAX_PIXELS) {
        let beta = (f64::from(height) * f64::from(width) / f64::from(REF_SMART_MAX_PIXELS)).sqrt();
        h_bar = ((f64::from(height) / beta / factor_f).floor() as c_int * factor).max(factor);
        w_bar = ((f64::from(width) / beta / factor_f).floor() as c_int * factor).max(factor);
    } else if area < i64::from(REF_SMART_MIN_PIXELS) {
        let beta =
            (f64::from(REF_SMART_MIN_PIXELS) / (f64::from(height) * f64::from(width))).sqrt();
        h_bar = (f64::from(height) * beta / factor_f).ceil() as c_int * factor;
        w_bar = (f64::from(width) * beta / factor_f).ceil() as c_int * factor;
    }
    (w_bar, h_bar)
}

/// Computes the Qwen3-VL vision input size for a reference image: scales the short edge to
/// 1024 rounded to 32 px, then enforces `smart_resize` bounds.
///
/// # Safety
/// `out_w` and `out_h` must be valid writable pointers, and `width` and `height` positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_ref_size(
    width: c_int,
    height: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
) {
    let (rw, rh) = size_short_edge(width, height, REF_VISION_SHORT_EDGE, REF_VISION_SHORT_EDGE);
    let (vw, vh) = smart_resize_32(rw, rh);
    // SAFETY: Caller supplies valid writable output pointers.
    unsafe {
        *out_w = vw;
        *out_h = vh;
    }
}

/// Computes Qwen3-VL `smart_resize` dimensions for an image or video frame: rounds both sides
/// to 32 px and clamps area into `[3136, 12845056]` pixels.
///
/// # Safety
/// `out_w` and `out_h` must be valid writable pointers, and `width` and `height` positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_smart_size(
    width: c_int,
    height: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
) {
    let (vw, vh) = smart_resize_32(width, height);
    // SAFETY: Caller supplies valid writable output pointers.
    unsafe {
        *out_w = vw;
        *out_h = vh;
    }
}

/// Computes the VAE encoder input size for a reference image: clamps the short edge into
/// `[1024, 2048]` while keeping aspect ratio, rounded to 32 px.
///
/// # Safety
/// `out_w` and `out_h` must be valid writable pointers, and `width` and `height` positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vae_ref_size(
    width: c_int,
    height: c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
) {
    let (vw, vh) = size_short_edge(
        width,
        height,
        REF_VAE_MIN_SHORT_EDGE,
        REF_VAE_MAX_SHORT_EDGE,
    );
    // SAFETY: Caller supplies valid writable output pointers.
    unsafe {
        *out_w = vw;
        *out_h = vh;
    }
}

/// Returns the patches and merged tokens of a `width` by `height` reference image after its
/// Qwen3-VL resize.
///
/// # Safety
/// `width` and `height` must be positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_ref_tokens(
    width: c_int,
    height: c_int,
) -> MinimaxH3RefTokens {
    let (rw, rh) = size_short_edge(width, height, REF_VISION_SHORT_EDGE, REF_VISION_SHORT_EDGE);
    let (vis_w, vis_h) = smart_resize_32(rw, rh);
    let grid_w = vis_w / VIS_PATCH_SIDE;
    let grid_h = vis_h / VIS_PATCH_SIDE;
    MinimaxH3RefTokens {
        patches: grid_w * grid_h,
        tokens: (grid_w / VIS_MERGE_SIDE) * (grid_h / VIS_MERGE_SIDE),
    }
}

/// Opens the Qwen3-VL vision tower sharing `text_enc`'s open safetensors file and GPU device,
/// registering its BF16 weights in `account` under a separate on-demand `WeightGroup`.
///
/// Must be closed before `text_enc` is closed.
///
/// # Safety
/// `text_enc` and `account` must point to live objects outliving the returned handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_open(
    text_enc: *mut MinimaxH3TextEncoder,
    account: *mut MemoryAccount,
) -> *mut MinimaxH3VisionEncoder {
    let vis = c_alloc_zeroed(size_of::<MinimaxH3VisionEncoder>()).cast::<MinimaxH3VisionEncoder>();
    // SAFETY: `vis` sits at a stable heap address for intrusive slot and weight-group pointers.
    unsafe {
        let gpu = minimax_h3_text_encoder_gpu(text_enc);
        let tensors = minimax_h3_text_encoder_tensors(text_enc);
        (*vis).gpu = gpu;
        memory_slot_init(
            &raw mut (*vis).workspace_slot,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"minimax-h3-vision-workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        // The workspace counts only its buffers in use, so freed buffers stop counting at once.
        (*vis).workspace_slot.automatic = 1;
        let weights = weight_group_new(gpu, account, c"minimax-h3-qwen-vision".as_ptr());
        (*vis).weights = weights;

        (*vis).k_x_bf16 = gpu_find_kernel(gpu, c"minimax_h3_x_bf16".as_ptr());
        (*vis).k_mm_bf16 = gpu_find_kernel(gpu, c"minimax_h3_mm_bf16".as_ptr());
        (*vis).k_layernorm = gpu_find_kernel(gpu, c"minimax_h3_layernorm".as_ptr());
        (*vis).k_add = gpu_find_kernel(gpu, c"minimax_h3_add".as_ptr());
        (*vis).k_vis_pos_add = gpu_find_kernel(gpu, c"minimax_h3_vis_pos_add".as_ptr());
        (*vis).k_gelu_tanh = gpu_find_kernel(gpu, c"minimax_h3_gelu_tanh".as_ptr());
        (*vis).k_gelu_exact = gpu_find_kernel(gpu, c"minimax_h3_gelu_exact".as_ptr());
        (*vis).k_vis_heads = gpu_find_kernel(gpu, c"minimax_h3_vis_heads".as_ptr());
        (*vis).k_vis_attend = gpu_find_kernel(gpu, c"minimax_h3_vis_attend".as_ptr());

        add_vis_lin(
            weights,
            tensors,
            &raw mut (*vis).patch_embed,
            VisLinShape {
                n_raw: VIS_DIM,
                k_raw: VIS_PATCH_DIM,
                n_pad: VIS_DIM,
                k_pad: VIS_PATCH_DIM,
            },
            "visual.patch_embed.proj",
        );
        let pe = get_tensor(tensors, "visual.pos_embed.weight");
        if pe.dtype != c_int::from(b'b')
            || pe.ndim != 2
            || pe.shape[0] != i64::from(VIS_POS_ENTRIES)
            || pe.shape[1] != i64::from(VIS_DIM)
        {
            die_msg("unexpected visual.pos_embed.weight shape");
        }
        weight_group_add_tensor(weights, &raw mut (*vis).pos_embed, to_weight_tensor(pe), 0);
        weight_group_add_generated(
            weights,
            &raw mut (*vis).inv_freq,
            (VIS_ROPE_FREQS as usize) * size_of::<f32>(),
            fill_vis_inv_freq,
            ptr::null(),
            0,
        );

        let blocks_ptr = (&raw mut (*vis).blocks).cast::<VisBlock>();
        for i in 0..VIS_LAYERS {
            let b = blocks_ptr.add(i as usize);
            let n1w = get_tensor(tensors, &format!("visual.blocks.{i}.norm1.weight"));
            let n1b = get_tensor(tensors, &format!("visual.blocks.{i}.norm1.bias"));
            let n2w = get_tensor(tensors, &format!("visual.blocks.{i}.norm2.weight"));
            let n2b = get_tensor(tensors, &format!("visual.blocks.{i}.norm2.bias"));
            weight_group_add_vector(
                weights,
                &raw mut (*b).norm1_w,
                to_weight_tensor(n1w),
                0.0,
                0,
            );
            weight_group_add_vector(
                weights,
                &raw mut (*b).norm1_b,
                to_weight_tensor(n1b),
                0.0,
                0,
            );
            weight_group_add_vector(
                weights,
                &raw mut (*b).norm2_w,
                to_weight_tensor(n2w),
                0.0,
                0,
            );
            weight_group_add_vector(
                weights,
                &raw mut (*b).norm2_b,
                to_weight_tensor(n2b),
                0.0,
                0,
            );
            add_vis_lin(
                weights,
                tensors,
                &raw mut (*b).qkv,
                VisLinShape {
                    n_raw: VIS_QKV_WIDTH,
                    k_raw: VIS_DIM,
                    n_pad: VIS_QKV_WIDTH,
                    k_pad: VIS_DIM,
                },
                &format!("visual.blocks.{i}.attn.qkv"),
            );
            add_vis_lin(
                weights,
                tensors,
                &raw mut (*b).proj,
                VisLinShape {
                    n_raw: VIS_DIM,
                    k_raw: VIS_DIM,
                    n_pad: VIS_DIM,
                    k_pad: VIS_DIM,
                },
                &format!("visual.blocks.{i}.attn.proj"),
            );
            add_vis_lin(
                weights,
                tensors,
                &raw mut (*b).fc1,
                VisLinShape {
                    n_raw: VIS_MLP_RAW,
                    k_raw: VIS_DIM,
                    n_pad: VIS_MLP_PAD,
                    k_pad: VIS_DIM,
                },
                &format!("visual.blocks.{i}.mlp.linear_fc1"),
            );
            add_vis_lin(
                weights,
                tensors,
                &raw mut (*b).fc2,
                VisLinShape {
                    n_raw: VIS_DIM,
                    k_raw: VIS_MLP_RAW,
                    n_pad: VIS_DIM,
                    k_pad: VIS_MLP_PAD,
                },
                &format!("visual.blocks.{i}.mlp.linear_fc2"),
            );
        }

        add_vis_merger(weights, tensors, &raw mut (*vis).merger, 0, "visual.merger");
        let ds_ptr = (&raw mut (*vis).deepstack).cast::<VisMerger>();
        for i in 0..MINIMAX_H3_TEXT_DEEPSTACK_LAYERS {
            add_vis_merger(
                weights,
                tensors,
                ds_ptr.add(i as usize),
                1,
                &format!("visual.deepstack_merger_list.{i}"),
            );
        }
    }
    vis
}

/// Frees the vision tower handle and its weight group.
///
/// # Safety
/// `vis` must be null or returned by `minimax_h3_vision_encoder_open` with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_close(vis: *mut MinimaxH3VisionEncoder) {
    if vis.is_null() {
        return;
    }
    // SAFETY: Reclaims owned weight group, workspace slot, and heap block once.
    unsafe {
        weight_group_free((*vis).weights);
        memory_slot_remove(&raw mut (*vis).workspace_slot);
        libc::free(vis.cast::<c_void>());
    }
}

/// Returns the vision tower's weight group.
///
/// # Safety
/// `vis` must point to a live [`MinimaxH3VisionEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_weights(
    vis: *mut MinimaxH3VisionEncoder,
) -> *mut WeightGroup {
    // SAFETY: Caller supplies a live `MinimaxH3VisionEncoder`.
    unsafe { (*vis).weights }
}

/// Returns the GPU bytes required to keep the vision tower weights resident.
///
/// # Safety
/// `vis` must point to a live [`MinimaxH3VisionEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_required_bytes(
    vis: *const MinimaxH3VisionEncoder,
) -> u64 {
    // SAFETY: Caller supplies a live `MinimaxH3VisionEncoder`.
    unsafe { weight_group_required_bytes((*vis).weights) }
}

/// Returns the GPU bytes currently resident for the vision tower weights.
///
/// # Safety
/// `vis` must point to a live [`MinimaxH3VisionEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_resident_bytes(
    vis: *const MinimaxH3VisionEncoder,
) -> u64 {
    // SAFETY: Caller supplies a live `MinimaxH3VisionEncoder`.
    unsafe { weight_group_resident_bytes((*vis).weights) }
}

/// Loads the vision tower weights into GPU memory if not already resident. Returns `1` on
/// success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `vis` must point to a live [`MinimaxH3VisionEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_load(vis: *mut MinimaxH3VisionEncoder) -> c_int {
    // SAFETY: Caller supplies a live `MinimaxH3VisionEncoder`.
    unsafe { weight_group_load((*vis).weights) }
}

/// Frees all transient vision encode buffers.
///
/// # Safety
/// `ws` must point to an initialized [`VisWorkspace`].
unsafe fn free_vis_workspace(ws: *mut VisWorkspace) {
    // SAFETY: Each pointer targets a distinct `Buf` inside `ws`.
    unsafe {
        gpu_free(&raw mut (*ws).merge_mid);
        gpu_free(&raw mut (*ws).mlp_mid);
        gpu_free(&raw mut (*ws).vh);
        gpu_free(&raw mut (*ws).kh);
        gpu_free(&raw mut (*ws).qh);
        gpu_free(&raw mut (*ws).attn_out);
        gpu_free(&raw mut (*ws).qkv);
        gpu_free(&raw mut (*ws).xb);
        gpu_free(&raw mut (*ws).norm);
        gpu_free(&raw mut (*ws).h);
        gpu_free(&raw mut (*ws).patch_in);
    }
}

/// Returns the byte sizes of the vision tower's working buffers for `num_patches` patches.
fn vis_workspace_sizes(num_patches: c_int) -> VisWorkspaceSizes {
    let patches = num_patches as usize;
    let padded = patches.next_multiple_of(TILE_M as usize);
    let merged = patches / (VIS_MERGE_UNIT as usize);
    VisWorkspaceSizes {
        patch_in: patches * (VIS_PATCH_DIM as usize) * size_of::<f32>(),
        activation: patches * (VIS_DIM as usize) * size_of::<f32>(),
        xb: padded * (VIS_MERGE_DIM as usize) * size_of::<u16>(),
        qkv: patches * (VIS_QKV_WIDTH as usize) * size_of::<f32>(),
        heads: (VIS_HEADS as usize) * padded * (VIS_PAD_HEAD as usize) * size_of::<u16>(),
        mlp_mid: patches * (VIS_MLP_PAD as usize) * size_of::<f32>(),
        merge_mid: merged * (VIS_MERGE_DIM as usize) * size_of::<f32>(),
    }
}

/// Returns the GPU bytes of the vision tower's working buffers for one image of `patches`
/// patches.
///
/// # Safety
/// `patches` must be non-negative so byte counts do not overflow.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_workspace_bytes(patches: c_int) -> u64 {
    let sizes = vis_workspace_sizes(patches);
    (sizes.patch_in
        + VIS_ACTIVATION_BUFFERS * sizes.activation
        + sizes.xb
        + sizes.qkv
        + (MINIMAX_H3_QKV_PARTS as usize) * sizes.heads
        + sizes.mlp_mid
        + sizes.merge_mid) as u64
}

/// Allocates transient GPU buffers for `num_patches` (multiple of 4) tokens.
///
/// # Safety
/// `vis` must point to a live [`MinimaxH3VisionEncoder`] and `ws` must be writable.
unsafe fn alloc_vis_workspace(
    vis: *mut MinimaxH3VisionEncoder,
    num_patches: c_int,
    ws: *mut VisWorkspace,
) -> bool {
    let sizes = vis_workspace_sizes(num_patches);
    // SAFETY: Initializes every `Buf` inside `ws` under `vis.workspace_slot`.
    unsafe {
        *ws = VisWorkspace::default();
        let gpu = (*vis).gpu;
        let slot = &raw mut (*vis).workspace_slot;
        (*ws).patch_in = gpu_try_alloc_required(gpu, slot, sizes.patch_in);
        (*ws).h = gpu_try_alloc_required(gpu, slot, sizes.activation);
        (*ws).norm = gpu_try_alloc_required(gpu, slot, sizes.activation);
        (*ws).xb = gpu_try_alloc_required(gpu, slot, sizes.xb);
        (*ws).qkv = gpu_try_alloc_required(gpu, slot, sizes.qkv);
        (*ws).attn_out = gpu_try_alloc_required(gpu, slot, sizes.activation);
        (*ws).qh = gpu_try_alloc_required(gpu, slot, sizes.heads);
        (*ws).kh = gpu_try_alloc_required(gpu, slot, sizes.heads);
        (*ws).vh = gpu_try_alloc_required(gpu, slot, sizes.heads);
        (*ws).mlp_mid = gpu_try_alloc_required(gpu, slot, sizes.mlp_mid);
        (*ws).merge_mid = gpu_try_alloc_required(gpu, slot, sizes.merge_mid);
        let ok = (*ws).patch_in.is_valid()
            && (*ws).h.is_valid()
            && (*ws).norm.is_valid()
            && (*ws).xb.is_valid()
            && (*ws).qkv.is_valid()
            && (*ws).attn_out.is_valid()
            && (*ws).qh.is_valid()
            && (*ws).kh.is_valid()
            && (*ws).vh.is_valid()
            && (*ws).mlp_mid.is_valid()
            && (*ws).merge_mid.is_valid();
        if !ok {
            free_vis_workspace(ws);
        }
        ok
    }
}

/// Encodes FP32 `x` into padded BF16 `xb` and dispatches native BF16 matmul with FP32 bias
/// into `y`.
///
/// # Safety
/// `vis`, `cmd`, `x`, `xb`, `lin`, and `y` must point to live objects sized for `rows`.
unsafe fn run_vis_linear(
    vis: *const MinimaxH3VisionEncoder,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    xb: *const Buf,
    lin: *const VisLin,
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
        gpu_select_kernel(cmd, (*vis).k_x_bf16);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*vis).inv_freq, 0);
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
            has_bias: 1,
        };
        gpu_select_kernel(cmd, (*vis).k_mm_bf16);
        gpu_bind_buffer(cmd, 0, &raw const (*lin).w, 0);
        gpu_bind_buffer(cmd, 1, xb, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*lin).bias, 0);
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

/// Encodes one patch merger (main pre-norm or DeepStack post-norm) from `ws.h` into `out_buf`.
///
/// # Safety
/// `vis`, `cmd`, `ws`, `merger`, and `out_buf` must point to live objects sized for
/// `num_patches`.
unsafe fn run_vis_merger(
    vis: *const MinimaxH3VisionEncoder,
    cmd: *mut GpuCommandBuffer,
    ws: *const VisWorkspace,
    merger: *const VisMerger,
    num_patches: c_int,
    out_buf: *const Buf,
) {
    let n_merged = num_patches / VIS_MERGE_UNIT;
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        let (ln_dim, ln_rows) = if (*merger).post_norm != 0 {
            (VIS_MERGE_DIM as u32, n_merged as u32)
        } else {
            (VIS_DIM as u32, num_patches as u32)
        };
        let lnp = LayerNormParam {
            n: ln_dim,
            eps: VIS_NORM_EPS,
        };
        gpu_select_kernel(cmd, (*vis).k_layernorm);
        gpu_bind_buffer(cmd, 0, &raw const (*ws).h, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*merger).norm_w, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*merger).norm_b, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*ws).norm, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const lnp).cast::<c_void>(),
            size_of::<LayerNormParam>(),
        );
        gpu_run_kernel(cmd, ln_rows, 1, 1, NORM_THREADS, 1, 1);

        run_vis_linear(
            vis,
            cmd,
            &raw const (*ws).norm,
            &raw const (*ws).xb,
            &raw const (*merger).fc1,
            &raw const (*ws).merge_mid,
            n_merged,
        );
        let gelu_n = (n_merged as u32) * (VIS_MERGE_DIM as u32);
        gpu_select_kernel(cmd, (*vis).k_gelu_exact);
        gpu_bind_buffer(cmd, 0, &raw const (*ws).merge_mid, 0);
        gpu_copy_bytes(
            cmd,
            1,
            (&raw const gelu_n).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(cmd, gelu_n.div_ceil(ELEM_THREADS), 1, 1, ELEM_THREADS, 1, 1);
        run_vis_linear(
            vis,
            cmd,
            &raw const (*ws).merge_mid,
            &raw const (*ws).xb,
            &raw const (*merger).fc2,
            out_buf,
            n_merged,
        );
    }
}

/// Encodes a pair of pre-sized RGB frames through the 27-layer vision tower, main merger, and
/// three DeepStack mergers.
///
/// # Safety
/// All non-hook pointers must be live and writable/readable as documented on
/// `minimax_h3_vision_encoder_encode_video_block`.
#[allow(clippy::too_many_arguments)]
unsafe fn encode_vision_pair(
    vis: *mut MinimaxH3VisionEncoder,
    pair: VisFramePair,
    out_slot: *mut MemorySlot,
    out_merged: *mut Buf,
    out_deepstack: *mut Buf,
    out_grid_h: *mut c_int,
    out_grid_w: *mut c_int,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if vis.is_null()
        || pair.rgb0.is_null()
        || pair.rgb1.is_null()
        || pair.width <= 0
        || pair.height <= 0
        || pair.width % REF_GRID_MULTIPLE != 0
        || pair.height % REF_GRID_MULTIPLE != 0
        || out_merged.is_null()
        || out_deepstack.is_null()
        || out_grid_h.is_null()
        || out_grid_w.is_null()
    {
        die_msg("invalid vision encoder arguments");
    }
    // SAFETY: Uses raw pointers throughout so weight loads and yields never alias `&mut`.
    unsafe {
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }
        if minimax_h3_vision_encoder_load(vis) == 0 {
            return 0;
        }

        let grid_h = pair.height / VIS_PATCH_SIDE;
        let grid_w = pair.width / VIS_PATCH_SIDE;
        let mh = grid_h / VIS_MERGE_SIDE;
        let mw = grid_w / VIS_MERGE_SIDE;
        let num_patches = grid_h * grid_w;
        let n_merged = mh * mw;
        let patches_u = num_patches as u32;
        let padded = patches_u.next_multiple_of(TILE_M);

        let wslot = weight_group_slot((*vis).weights);
        let was_pinned = (*wslot).pins;
        memory_pin(wslot, 1);
        let mut ws = VisWorkspace::default();
        if !alloc_vis_workspace(vis, num_patches, &raw mut ws) {
            memory_pin(wslot, was_pinned as c_int);
            return 0;
        }

        let gpu = (*vis).gpu;
        let ds_count = MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as usize;
        let out_bytes = (n_merged as usize) * (MINIMAX_H3_TEXT_DIM as usize) * size_of::<f32>();
        *out_merged = gpu_try_alloc_required(gpu, out_slot, out_bytes);
        for d in 0..ds_count {
            *out_deepstack.add(d) = gpu_try_alloc_required(gpu, out_slot, out_bytes);
        }
        if !(*out_merged).is_valid()
            || !(*out_deepstack).is_valid()
            || !(*out_deepstack.add(1)).is_valid()
            || !(*out_deepstack.add(2)).is_valid()
        {
            gpu_free(out_merged);
            for d in 0..ds_count {
                gpu_free(out_deepstack.add(d));
            }
            free_vis_workspace(&raw mut ws);
            memory_pin(wslot, was_pinned as c_int);
            return 0;
        }

        // Patchify frame pair into 2x2 merge-ordered rows `[num_patches, 1536]` normalized
        // with `mean = 0.5, std = 0.5`.
        let frames = [pair.rgb0, pair.rgb1];
        let pin = ws.patch_in.ptr.cast::<f32>();
        let mh_u = mh as usize;
        let mw_u = mw as usize;
        let merge_side = VIS_MERGE_SIDE as usize;
        let patch_side = VIS_PATCH_SIDE as usize;
        let patch_area = VIS_PATCH_AREA as usize;
        let patch_dim = VIS_PATCH_DIM as usize;
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let temp_patch = VIS_TEMPORAL_PATCH as usize;
        let width_u = pair.width as usize;
        for by in 0..mh_u {
            for bx in 0..mw_u {
                for my in 0..merge_side {
                    for mx in 0..merge_side {
                        let tok = ((by * mw_u + bx) * merge_side + my) * merge_side + mx;
                        let row = pin.add(tok * patch_dim);
                        let y0 = (by * merge_side + my) * patch_side;
                        let x0 = (bx * merge_side + mx) * patch_side;
                        for (t, &frame) in frames.iter().enumerate() {
                            for py in 0..patch_side {
                                let srow = frame.add(((y0 + py) * width_u + x0) * rgb_ch);
                                for px in 0..patch_side {
                                    let sp = py * patch_side + px;
                                    for c in 0..rgb_ch {
                                        let px_val = *srow.add(px * rgb_ch + c);
                                        let v = f32::from(px_val) * PIXEL_NORM_SCALE - 1.0;
                                        *row.add((c * temp_patch + t) * patch_area + sp) = v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Patch embed plus bilinear 48x48 position embedding.
        let mut cmd = gpu_begin(gpu);
        run_vis_linear(
            vis,
            &raw mut cmd,
            &raw const ws.patch_in,
            &raw const ws.xb,
            &raw const (*vis).patch_embed,
            &raw const ws.h,
            num_patches,
        );
        let pos_p = VisPosAddParam {
            grid_h: grid_h as u32,
            grid_w: grid_w as u32,
        };
        gpu_select_kernel(&raw mut cmd, (*vis).k_vis_pos_add);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vis).pos_embed, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const pos_p).cast::<c_void>(),
            size_of::<VisPosAddParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (VIS_DIM as u32).div_ceil(GRID2D_THREADS),
            patches_u,
            1,
            GRID2D_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        let mut prev_cmd = cmd.number;

        let lnp = LayerNormParam {
            n: VIS_DIM as u32,
            eps: VIS_NORM_EPS,
        };
        let hp = VisHeadsParam {
            rows: patches_u,
            padded,
            grid_h: grid_h as u32,
            grid_w: grid_w as u32,
        };
        let ap = VisAttendParam {
            rows: patches_u,
            padded,
        };
        let h_count = patches_u * (VIS_DIM as u32);
        let mlp_count = patches_u * (VIS_MLP_PAD as u32);
        let blocks_ptr = (&raw const (*vis).blocks).cast::<VisBlock>();
        let ds_mergers = (&raw const (*vis).deepstack).cast::<VisMerger>();

        let mut stopped = false;
        for i in 0..VIS_LAYERS {
            if minimax_h3_should_stop(hooks) != 0 {
                stopped = true;
                break;
            }
            let b = blocks_ptr.add(i as usize);
            cmd = gpu_begin(gpu);

            // Attention branch: norm1 -> qkv -> 2D RoPE + pad -> FlashAttention -> proj -> add.
            gpu_select_kernel(&raw mut cmd, (*vis).k_layernorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm1_w, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).norm1_b, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const lnp).cast::<c_void>(),
                size_of::<LayerNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, patches_u, 1, 1, NORM_THREADS, 1, 1);

            run_vis_linear(
                vis,
                &raw mut cmd,
                &raw const ws.norm,
                &raw const ws.xb,
                &raw const (*b).qkv,
                &raw const ws.qkv,
                num_patches,
            );

            gpu_select_kernel(&raw mut cmd, (*vis).k_vis_heads);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.qkv, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vis).inv_freq, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.qh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.kh, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const ws.vh, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const hp).cast::<c_void>(),
                size_of::<VisHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (MINIMAX_H3_QKV_PARTS * VIS_HEADS) as u32,
                padded,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*vis).k_vis_attend);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.qh, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws.kh, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.vh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.attn_out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<VisAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (padded / TILE_M) * (VIS_HEADS as u32),
                1,
                1,
                MM_THREADS,
                1,
                1,
            );

            run_vis_linear(
                vis,
                &raw mut cmd,
                &raw const ws.attn_out,
                &raw const ws.xb,
                &raw const (*b).proj,
                &raw const ws.norm,
                num_patches,
            );

            gpu_select_kernel(&raw mut cmd, (*vis).k_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws.norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const h_count).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                h_count.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            // MLP branch: norm2 -> fc1 -> gelu_tanh -> fc2 -> residual add.
            gpu_select_kernel(&raw mut cmd, (*vis).k_layernorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm2_w, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).norm2_b, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const lnp).cast::<c_void>(),
                size_of::<LayerNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, patches_u, 1, 1, NORM_THREADS, 1, 1);

            run_vis_linear(
                vis,
                &raw mut cmd,
                &raw const ws.norm,
                &raw const ws.xb,
                &raw const (*b).fc1,
                &raw const ws.mlp_mid,
                num_patches,
            );

            gpu_select_kernel(&raw mut cmd, (*vis).k_gelu_tanh);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.mlp_mid, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                1,
                (&raw const mlp_count).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                mlp_count.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            run_vis_linear(
                vis,
                &raw mut cmd,
                &raw const ws.mlp_mid,
                &raw const ws.xb,
                &raw const (*b).fc2,
                &raw const ws.norm,
                num_patches,
            );

            gpu_select_kernel(&raw mut cmd, (*vis).k_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws.norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const h_count).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                h_count.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            // Extract DeepStack features after vision blocks 8, 16, and 24.
            for (d, &ds_layer) in DEEPSTACK_LAYERS.iter().enumerate() {
                if i == ds_layer {
                    run_vis_merger(
                        vis,
                        &raw mut cmd,
                        &raw const ws,
                        ds_mergers.add(d),
                        num_patches,
                        out_deepstack.add(d),
                    );
                }
            }

            gpu_commit(&raw mut cmd);
            if minimax_h3_hooks_contended(hooks) != 0 {
                minimax_h3_gpu_wait_hooks(gpu, cmd.number, hooks);
                prev_cmd = 0;
            } else {
                minimax_h3_gpu_wait_hooks(gpu, prev_cmd, hooks);
                prev_cmd = cmd.number;
            }
        }

        if stopped {
            minimax_h3_gpu_wait(gpu, prev_cmd);
            gpu_free(out_merged);
            for d in 0..ds_count {
                gpu_free(out_deepstack.add(d));
            }
            free_vis_workspace(&raw mut ws);
            memory_pin(wslot, was_pinned as c_int);
            return 0;
        }

        // Final pre-norm patch merger.
        cmd = gpu_begin(gpu);
        run_vis_merger(
            vis,
            &raw mut cmd,
            &raw const ws,
            &raw const (*vis).merger,
            num_patches,
            out_merged,
        );
        gpu_commit(&raw mut cmd);
        minimax_h3_gpu_wait(gpu, prev_cmd);
        minimax_h3_gpu_wait_hooks(gpu, cmd.number, hooks);

        free_vis_workspace(&raw mut ws);
        memory_pin(wslot, was_pinned as c_int);
        memory_touch(wslot);
        *out_grid_h = grid_h;
        *out_grid_w = grid_w;
        1
    }
}

/// Encodes one pre-sized RGB image (`width` and `height` positive multiples of 32) through the
/// 27-layer vision tower, main merger, and three DeepStack mergers.
///
/// Allocates `out_merged` and `out_deepstack[0..3]` (each `n_merged` by `5120` FP32) in
/// `out_slot` and writes `height / 16` and `width / 16` to `out_grid_h` and `out_grid_w`.
/// Returns `1` on success or `0` on failure or stop.
///
/// # Safety
/// `vis`, `out_slot`, `out_merged`, `out_deepstack` (3 elements), `out_grid_h`, and
/// `out_grid_w` must be valid live pointers; `rgb` must hold `width * height * 3` readable
/// bytes; `hooks` must be null or valid.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_encode_image(
    vis: *mut MinimaxH3VisionEncoder,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    out_slot: *mut MemorySlot,
    out_merged: *mut Buf,
    out_deepstack: *mut Buf,
    out_grid_h: *mut c_int,
    out_grid_w: *mut c_int,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    let pair = VisFramePair {
        rgb0: rgb,
        rgb1: rgb,
        width,
        height,
    };
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        encode_vision_pair(
            vis,
            pair,
            out_slot,
            out_merged,
            out_deepstack,
            out_grid_h,
            out_grid_w,
            hooks,
        )
    }
}

/// Encodes a pair of pre-sized RGB video frames (`width` and `height` positive multiples of 32)
/// as one 2-frame temporal patch through the vision tower, main merger, and three DeepStack
/// mergers.
///
/// Allocates `out_merged` and `out_deepstack[0..3]` in `out_slot` and sets `*out_grid_h` and
/// `*out_grid_w`. Returns `1` on success or `0` on failure or stop.
///
/// # Safety
/// `vis`, `out_slot`, `out_merged`, `out_deepstack` (3 elements), `out_grid_h`, and
/// `out_grid_w` must be valid live pointers; `rgb0` and `rgb1` must each hold
/// `width * height * 3` readable bytes; `hooks` must be null or valid.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_vision_encoder_encode_video_block(
    vis: *mut MinimaxH3VisionEncoder,
    rgb0: *const u8,
    rgb1: *const u8,
    width: c_int,
    height: c_int,
    out_slot: *mut MemorySlot,
    out_merged: *mut Buf,
    out_deepstack: *mut Buf,
    out_grid_h: *mut c_int,
    out_grid_w: *mut c_int,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    let pair = VisFramePair {
        rgb0,
        rgb1,
        width,
        height,
    };
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        encode_vision_pair(
            vis,
            pair,
            out_slot,
            out_merged,
            out_deepstack,
            out_grid_h,
            out_grid_w,
            hooks,
        )
    }
}

/// Tokenizes the label `"Picture N: "` for zero-based reference image `index` into `ids`.
///
/// # Safety
/// `text_enc` must point to a live `MinimaxH3TextEncoder`.
unsafe fn tokenize_ref_label(
    text_enc: *const MinimaxH3TextEncoder,
    index: c_int,
    ids: &mut [c_int; REF_LABEL_MAX_TOKENS as usize],
) -> c_int {
    let label =
        CString::new(format!("Picture {}: ", index + 1)).unwrap_or_else(|_| die_msg("bad label"));
    // SAFETY: Caller supplies live `text_enc`; `label` is NUL-terminated and `ids` is writable.
    unsafe {
        minimax_h3_text_encoder_tokenize(
            text_enc,
            label.as_ptr(),
            ids.as_mut_ptr(),
            REF_LABEL_MAX_TOKENS,
        )
    }
}

/// Tokenizes an image-edit prompt into `ids`, returning `0` for an empty or null prompt.
///
/// # Safety
/// `text_enc` must point to a live `MinimaxH3TextEncoder`, and `prompt` must be null or
/// NUL-terminated.
unsafe fn tokenize_edit_prompt(
    text_enc: *const MinimaxH3TextEncoder,
    prompt: *const c_char,
    ids: &mut [c_int],
) -> c_int {
    // SAFETY: Caller supplies live `text_enc` and nullable NUL-terminated `prompt`.
    unsafe {
        if prompt.is_null() || *prompt == 0 {
            return 0;
        }
        minimax_h3_text_encoder_tokenize(
            text_enc,
            prompt,
            ids.as_mut_ptr(),
            MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
        )
    }
}

/// Returns the token count of the multimodal prompt for `prompt` and `ref_count` reference
/// images of `refs[i].tokens` tokens each: each image's label, vision tokens, and two
/// delimiters, then the prompt's text.
///
/// # Safety
/// `text_enc` must be live; `prompt` must be null or NUL-terminated; when `ref_count > 0`,
/// `refs` must point to `ref_count` readable [`MinimaxH3RefTokens`] entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_multimodal_prompt_tokens(
    text_enc: *const MinimaxH3TextEncoder,
    prompt: *const c_char,
    refs: *const MinimaxH3RefTokens,
    ref_count: c_int,
) -> c_int {
    let mut ids = vec_zeroed(MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as usize, 0 as c_int);
    // SAFETY: Caller supplies live `text_enc`, nullable NUL-terminated `prompt`, and valid `refs`.
    unsafe {
        if ref_count == 0 {
            let p = if prompt.is_null() {
                c"".as_ptr()
            } else {
                prompt
            };
            return minimax_h3_text_encoder_tokenize(
                text_enc,
                p,
                ids.as_mut_ptr(),
                MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
            );
        }
        let mut tokens = tokenize_edit_prompt(text_enc, prompt, &mut ids);
        for i in 0..ref_count {
            let mut label_ids = [0 as c_int; REF_LABEL_MAX_TOKENS as usize];
            tokens += tokenize_ref_label(text_enc, i, &mut label_ids)
                + (*refs.add(i as usize)).tokens
                + REF_VISION_DELIMITERS;
        }
        tokens
    }
}

/// Returns the peak GPU bytes held at once while a multimodal prompt of `seq_len` tokens with
/// `ref_count` reference images is encoded, including its output hidden rows.
///
/// # Safety
/// When `ref_count > 0`, `refs` must point to `ref_count` readable [`MinimaxH3RefTokens`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_multimodal_prompt_peak_bytes(
    seq_len: c_int,
    refs: *const MinimaxH3RefTokens,
    ref_count: c_int,
) -> u64 {
    let row = (MINIMAX_H3_TEXT_DIM as u64) * size_of::<f32>() as u64;
    let hidden = (seq_len as u64) * row;
    // SAFETY: Caller guarantees `refs` holds `ref_count` entries when `ref_count > 0`.
    unsafe {
        if ref_count == 0 {
            return minimax_h3_text_encoder_workspace_bytes(seq_len, 0) + hidden;
        }
        let mut outputs = 0u64;
        let mut peak = 0u64;
        let mut visual: c_int = 0;
        let out_tensors_per_ref = (1 + MINIMAX_H3_TEXT_DEEPSTACK_LAYERS) as u64;
        for i in 0..ref_count {
            let r = *refs.add(i as usize);
            outputs += out_tensors_per_ref * (r.tokens as u64) * row;
            let run = minimax_h3_vision_encoder_workspace_bytes(r.patches) + outputs;
            peak = peak.max(run);
            visual += r.tokens;
        }
        let embeds = hidden;
        let deepstack = (MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as u64) * (visual as u64) * row;
        let prompt_buffers = embeds + deepstack + hidden;
        peak = peak.max(outputs + prompt_buffers);
        let layers = minimax_h3_text_encoder_workspace_bytes(seq_len, visual) + prompt_buffers;
        layers.max(peak)
    }
}

/// Initializes `pos_ids` (`seq_len * 3`) to monotonic `(i, i, i)` triples.
///
/// # Safety
/// `pos_ids` must point to `seq_len * 3` writable `c_int` values.
unsafe fn init_monotonic_mrope(pos_ids: *mut c_int, seq_len: c_int) {
    let axes = MINIMAX_H3_POS_AXES as usize;
    // SAFETY: Caller guarantees `pos_ids` holds `seq_len * axes` writable ints.
    unsafe {
        for i in 0..seq_len {
            let base = (i as usize) * axes;
            *pos_ids.add(base) = i;
            *pos_ids.add(base + 1) = i;
            *pos_ids.add(base + 2) = i;
        }
    }
}

/// Applies Qwen3-VL 2D spatial MRoPE coordinates for one vision block and shifts all trailing
/// positions accordingly.
///
/// # Safety
/// `pos_ids` must point to `seq_len * 3` writable `c_int` values, with `start + size <= seq_len`.
unsafe fn apply_mrope_block(
    pos_ids: *mut c_int,
    seq_len: c_int,
    start: c_int,
    size: c_int,
    grid_h: c_int,
    grid_w: c_int,
    offset: &mut c_int,
) {
    let axes = MINIMAX_H3_POS_AXES as usize;
    let end = start + size;
    let mh = grid_h / VIS_MERGE_SIDE;
    let mw = grid_w / VIS_MERGE_SIDE;
    let len_max = mh.max(mw);
    let base = start + *offset;
    // SAFETY: Caller guarantees `pos_ids` holds `seq_len * axes` writable ints.
    unsafe {
        for k in 0..size {
            let row = k / mw;
            let col = k % mw;
            let idx = (start + k) as usize * axes;
            *pos_ids.add(idx) = base;
            *pos_ids.add(idx + 1) = base + row;
            *pos_ids.add(idx + 2) = base + col;
        }
        let start_next = len_max + start + *offset;
        for idx in end..seq_len {
            let p = start_next + (idx - end);
            let off = (idx as usize) * axes;
            *pos_ids.add(off) = p;
            *pos_ids.add(off + 1) = p;
            *pos_ids.add(off + 2) = p;
        }
    }
    *offset += len_max - size;
}

/// Frees all GPU buffers held by encoded vision blocks in `blocks`.
///
/// # Safety
/// Each `Buf` in `blocks` must be zeroed or a live buffer owned by this call.
unsafe fn free_encoded_blocks(blocks: &mut [EncodedRefVis]) {
    // SAFETY: Releases each owned buffer once and clears its descriptor.
    unsafe {
        for blk in blocks {
            gpu_free(&raw mut blk.merged);
            for ds in &mut blk.deepstack {
                gpu_free(&raw mut *ds);
            }
        }
    }
}

/// Encodes a MiniMax-H3-Image prompt with zero or more reference images through Qwen3-VL
/// layers 0..49.
///
/// Resizes each reference image to Qwen3-VL vision size, runs the vision tower, builds the
/// `"Picture 1: <|vision_start|>...<|vision_end|>...<prompt>"` token sequence with MRoPE
/// position IDs, DeepStack injections, and AdaLN modality tags (`0` on vision blocks including
/// flanking start/end tokens, `1` on text), and runs the text encoder. Allocates `out_hidden`
/// in `out_slot` and a C-heap array in `*out_tags` (caller frees `*out_tags` with `free` and
/// `out_hidden` with `gpu_free`). Returns `1` on success or `0` on failure or stop.
///
/// # Safety
/// `text_enc`, `out_slot`, `out_hidden`, `out_seq_len`, and `out_tags` must be valid live
/// pointers; `vis` and `refs` (`ref_count` entries with readable RGB pixels) must be valid
/// when `ref_count > 0`; `prompt` and `hooks` must be null or valid.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_encode_multimodal_prompt(
    text_enc: *mut MinimaxH3TextEncoder,
    vis: *mut MinimaxH3VisionEncoder,
    prompt: *const c_char,
    refs: *const MinimaxH3RefImage,
    ref_count: c_int,
    out_slot: *mut MemorySlot,
    out_hidden: *mut Buf,
    out_seq_len: *mut c_int,
    out_tags: *mut *mut c_int,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if text_enc.is_null()
        || ref_count < 0
        || (ref_count > 0 && (vis.is_null() || refs.is_null()))
        || out_hidden.is_null()
        || out_seq_len.is_null()
        || out_tags.is_null()
    {
        die_msg("invalid multimodal prompt encoding arguments");
    }
    // SAFETY: Validates and coordinates GPU buffers via raw pointers; C-heap `tags` returned
    // to caller for `free()`.
    unsafe {
        *out_tags = ptr::null_mut();

        // Fast path for text-only generation: no vision tower load needed.
        if ref_count == 0 {
            let p = if prompt.is_null() {
                c"".as_ptr()
            } else {
                prompt
            };
            if minimax_h3_text_encoder_encode_prompt(
                text_enc,
                p,
                out_slot,
                out_hidden,
                out_seq_len,
                hooks,
            ) == 0
            {
                return 0;
            }
            let seq = *out_seq_len as usize;
            let tags = c_alloc_zeroed(seq * size_of::<c_int>()).cast::<c_int>();
            for i in 0..seq {
                *tags.add(i) = TAG_TEXT;
            }
            *out_tags = tags;
            return 1;
        }

        let gpu = minimax_h3_text_encoder_gpu(text_enc);
        let ref_count_u = ref_count as usize;
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let mut enc_refs = vec_zeroed(ref_count_u, EncodedRefVis::default());
        let mut total_vis: c_int = 0;

        // Encode each reference image through the vision tower at its Qwen3-VL size.
        for i in 0..ref_count_u {
            let r = *refs.add(i);
            let (short_w, short_h) = size_short_edge(
                r.width,
                r.height,
                REF_VISION_SHORT_EDGE,
                REF_VISION_SHORT_EDGE,
            );
            let (vis_w, vis_h) = smart_resize_32(short_w, short_h);

            let mut src_rgb = r.rgb;
            let mut tmp1: Option<Vec<u8>> = None;
            let mut tmp2: Option<Vec<u8>> = None;
            if short_w != r.width || short_h != r.height {
                let slice = core::slice::from_raw_parts(
                    r.rgb,
                    (r.width as usize) * (r.height as usize) * rgb_ch,
                );
                let resized = resize_rgb_pillow(
                    slice,
                    r.width as usize,
                    r.height as usize,
                    short_w as usize,
                    short_h as usize,
                    ResampleFilter::Lanczos,
                );
                src_rgb = tmp1.insert(resized).as_ptr();
            }
            if vis_w != short_w || vis_h != short_h {
                let slice = core::slice::from_raw_parts(
                    src_rgb,
                    (short_w as usize) * (short_h as usize) * rgb_ch,
                );
                let resized = resize_rgb_pillow(
                    slice,
                    short_w as usize,
                    short_h as usize,
                    vis_w as usize,
                    vis_h as usize,
                    ResampleFilter::Bilinear,
                );
                src_rgb = tmp2.insert(resized).as_ptr();
            }

            let er = enc_refs.as_mut_ptr().add(i);
            let ok = minimax_h3_vision_encoder_encode_image(
                vis,
                src_rgb,
                vis_w,
                vis_h,
                out_slot,
                &raw mut (*er).merged,
                (&raw mut (*er).deepstack).cast::<Buf>(),
                &raw mut (*er).grid_h,
                &raw mut (*er).grid_w,
                hooks,
            );
            drop(tmp2);
            drop(tmp1);
            if ok == 0 {
                free_encoded_blocks(&mut enc_refs[..=i]);
                return 0;
            }
            (*er).n_merged = ((*er).grid_h / VIS_MERGE_SIDE) * ((*er).grid_w / VIS_MERGE_SIDE);
            total_vis += (*er).n_merged;
        }

        // Tokenize the reference labels and the raw prompt text.
        let mut prompt_ids = vec_zeroed(MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as usize, 0 as c_int);
        let prompt_len = tokenize_edit_prompt(text_enc, prompt, &mut prompt_ids);

        let max_seq =
            (total_vis + prompt_len + ref_count * REF_TEMPLATE_TOKENS + REF_SEQ_GUARD_TOKENS)
                as usize;
        let mut ids = vec_zeroed(max_seq, 0 as c_int);
        let tags = c_alloc_zeroed(max_seq * size_of::<c_int>()).cast::<c_int>();
        let mut vis_indices = vec_zeroed(total_vis as usize, 0 as c_int);
        let mut seq_len: c_int = 0;
        let mut vis_cursor = 0usize;

        for (i, er) in enc_refs.iter_mut().enumerate() {
            let mut label_ids = [0 as c_int; REF_LABEL_MAX_TOKENS as usize];
            let l_len = tokenize_ref_label(text_enc, i as c_int, &mut label_ids) as usize;
            for &lid in &label_ids[..l_len] {
                ids[seq_len as usize] = lid;
                *tags.add(seq_len as usize) = TAG_TEXT;
                seq_len += 1;
            }
            ids[seq_len as usize] = MINIMAX_H3_TEXT_VISION_START_TOKEN;
            *tags.add(seq_len as usize) = TAG_VISUAL;
            seq_len += 1;

            er.start_idx = seq_len;
            for _ in 0..er.n_merged {
                ids[seq_len as usize] = VISUAL_SLOT_TOKEN_ID;
                *tags.add(seq_len as usize) = TAG_VISUAL;
                vis_indices[vis_cursor] = seq_len;
                vis_cursor += 1;
                seq_len += 1;
            }

            ids[seq_len as usize] = MINIMAX_H3_TEXT_VISION_END_TOKEN;
            *tags.add(seq_len as usize) = TAG_VISUAL;
            seq_len += 1;
        }
        for &pid in &prompt_ids[..(prompt_len as usize)] {
            ids[seq_len as usize] = pid;
            *tags.add(seq_len as usize) = TAG_TEXT;
            seq_len += 1;
        }
        drop(prompt_ids);

        // Build `qwen2vl_mrope_position_ids` `[seq_len, 3]` `(t, h, w)`.
        let mut pos_ids = vec_zeroed(
            (seq_len as usize) * (MINIMAX_H3_POS_AXES as usize),
            0 as c_int,
        );
        init_monotonic_mrope(pos_ids.as_mut_ptr(), seq_len);
        let mut offset: c_int = 0;
        for er in &enc_refs {
            apply_mrope_block(
                pos_ids.as_mut_ptr(),
                seq_len,
                er.start_idx,
                er.n_merged,
                er.grid_h,
                er.grid_w,
                &mut offset,
            );
        }

        // Assemble `embeds_override` `[seq_len, 5120]` and concatenated `deepstack[0..3]`.
        let row_bytes = (MINIMAX_H3_TEXT_DIM as usize) * size_of::<f32>();
        let mut embeds_override =
            gpu_try_alloc_required(gpu, out_slot, (seq_len as usize) * row_bytes);
        let mut cat_ds = [Buf::default(); MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as usize];
        for ds in &mut cat_ds {
            *ds = gpu_try_alloc_required(gpu, out_slot, (total_vis as usize) * row_bytes);
        }
        *out_hidden = gpu_try_alloc_required(gpu, out_slot, (seq_len as usize) * row_bytes);

        let mut ok = embeds_override.is_valid()
            && cat_ds[0].is_valid()
            && cat_ds[1].is_valid()
            && cat_ds[2].is_valid()
            && (*out_hidden).is_valid();
        if ok {
            ptr::write_bytes(embeds_override.ptr, 0, (seq_len as usize) * row_bytes);
            let mut ds_off = 0usize;
            for er in &enc_refs {
                let n_bytes = (er.n_merged as usize) * row_bytes;
                ptr::copy_nonoverlapping(
                    er.merged.ptr,
                    embeds_override.ptr.add((er.start_idx as usize) * row_bytes),
                    n_bytes,
                );
                for (src_ds, dst_ds) in er.deepstack.iter().zip(&cat_ds) {
                    ptr::copy_nonoverlapping(src_ds.ptr, dst_ds.ptr.add(ds_off), n_bytes);
                }
                ds_off += n_bytes;
            }
        }

        // Free per-image vision outputs before running the 32B text encoder.
        free_encoded_blocks(&mut enc_refs);
        drop(enc_refs);

        if ok {
            let ds_ptrs = [
                &raw const cat_ds[0],
                &raw const cat_ds[1],
                &raw const cat_ds[2],
            ];
            ok = minimax_h3_text_encoder_encode_tokens(
                text_enc,
                ids.as_ptr(),
                pos_ids.as_ptr(),
                &raw const embeds_override,
                ds_ptrs.as_ptr(),
                vis_indices.as_ptr(),
                total_vis,
                seq_len,
                out_hidden,
                hooks,
            ) != 0;
        }

        for ds in &mut cat_ds {
            gpu_free(&raw mut *ds);
        }
        gpu_free(&raw mut embeds_override);

        if !ok {
            gpu_free(out_hidden);
            libc::free(tags.cast::<c_void>());
            return 0;
        }
        *out_seq_len = seq_len;
        *out_tags = tags;
        1
    }
}

/// Appends one formatted text label to `ids` and `tags` using `TAG_TEXT`.
///
/// # Safety
/// `tokenizer` must be live, and `ids`/`tags` must have room for up to `VIDEO_LABEL_MAX_TOKENS`
/// additional entries starting at `*seq_len`.
unsafe fn append_video_label(
    tokenizer: *mut Tokenizer,
    label: &str,
    ids: *mut c_int,
    tags: *mut c_int,
    seq_len: *mut c_int,
) {
    let c_label = CString::new(label).unwrap_or_else(|_| die_msg("invalid video label"));
    let mut l_ids = [0 as c_int; VIDEO_LABEL_MAX_TOKENS as usize];
    // SAFETY: Caller supplies live `tokenizer` and writable `ids`, `tags`, and `seq_len`.
    unsafe {
        let l_len = minimax_h3_tokenize_video_text(
            tokenizer,
            c_label.as_ptr(),
            1,
            l_ids.as_mut_ptr(),
            VIDEO_LABEL_MAX_TOKENS,
        ) as usize;
        for &lid in &l_ids[..l_len] {
            let at = *seq_len as usize;
            *ids.add(at) = lid;
            *tags.add(at) = TAG_TEXT;
            *seq_len += 1;
        }
    }
}

/// Appends one vision block (`VISION_START`, merged slots, `VISION_END`) to a video prompt
/// layout.
///
/// # Safety
/// `out` must hold preallocated arrays with room for the block and its merged tokens.
unsafe fn append_video_vision_block(
    out: *mut MinimaxH3VideoPromptLayout,
    vis_w: c_int,
    vis_h: c_int,
    vis_cursor: &mut usize,
    blk_cursor: &mut usize,
) {
    let grid_h = vis_h / VIS_PATCH_SIDE;
    let grid_w = vis_w / VIS_PATCH_SIDE;
    let n_merged = (grid_h / VIS_MERGE_SIDE) * (grid_w / VIS_MERGE_SIDE);
    let b = *blk_cursor;
    *blk_cursor += 1;

    // SAFETY: Caller preallocated all arrays inside `out` to fit every vision block.
    unsafe {
        let start_tok = (*out).seq_len as usize;
        *(*out).ids.add(start_tok) = MINIMAX_H3_TEXT_VISION_START_TOKEN;
        *(*out).tags.add(start_tok) = TAG_VISUAL;
        (*out).seq_len += 1;

        *(*out).block_starts.add(b) = (*out).seq_len;
        *(*out).block_merged.add(b) = n_merged;
        *(*out).block_grid_h.add(b) = grid_h;
        *(*out).block_grid_w.add(b) = grid_w;
        for _ in 0..n_merged {
            let cur = (*out).seq_len;
            *(*out).ids.add(cur as usize) = VISUAL_SLOT_TOKEN_ID;
            *(*out).tags.add(cur as usize) = TAG_VISUAL;
            *(*out).vis_indices.add(*vis_cursor) = cur;
            *vis_cursor += 1;
            (*out).seq_len += 1;
        }

        let end_tok = (*out).seq_len as usize;
        *(*out).ids.add(end_tok) = MINIMAX_H3_TEXT_VISION_END_TOKEN;
        *(*out).tags.add(end_tok) = TAG_VISUAL;
        (*out).seq_len += 1;
    }
}

/// Allocates and fills Qwen3-VL MRoPE `(t, h, w)` coordinates across all vision blocks in `out`.
///
/// # Safety
/// `out` must have valid `seq_len`, `vision_blocks`, and populated block metadata arrays.
unsafe fn fill_video_mrope_positions(out: *mut MinimaxH3VideoPromptLayout) {
    // SAFETY: Allocates C-heap `pos_ids` sized for `seq_len * 3` ints and fills all blocks.
    unsafe {
        let seq_len = (*out).seq_len;
        let pos_ids = c_alloc_zeroed(
            (seq_len as usize) * (MINIMAX_H3_POS_AXES as usize) * size_of::<c_int>(),
        )
        .cast::<c_int>();
        (*out).pos_ids = pos_ids;
        init_monotonic_mrope(pos_ids, seq_len);
        let mut offset: c_int = 0;
        for b in 0..((*out).vision_blocks as usize) {
            apply_mrope_block(
                pos_ids,
                seq_len,
                *(*out).block_starts.add(b),
                *(*out).block_merged.add(b),
                *(*out).block_grid_h.add(b),
                *(*out).block_grid_w.add(b),
                &mut offset,
            );
        }
    }
}

/// Frees all heap arrays owned by `layout` and resets its fields to zero.
///
/// # Safety
/// `layout` must be null or point to a [`MinimaxH3VideoPromptLayout`] populated by
/// `minimax_h3_video_prompt_build_layout` (or zero-initialized).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_prompt_layout_free(
    layout: *mut MinimaxH3VideoPromptLayout,
) {
    if layout.is_null() {
        return;
    }
    // SAFETY: Every pointer field in `layout` is null or allocated via `c_alloc_zeroed`.
    unsafe {
        libc::free((*layout).ids.cast::<c_void>());
        libc::free((*layout).tags.cast::<c_void>());
        libc::free((*layout).pos_ids.cast::<c_void>());
        libc::free((*layout).vis_indices.cast::<c_void>());
        libc::free((*layout).block_starts.cast::<c_void>());
        libc::free((*layout).block_merged.cast::<c_void>());
        libc::free((*layout).block_grid_h.cast::<c_void>());
        libc::free((*layout).block_grid_w.cast::<c_void>());
        *layout = MinimaxH3VideoPromptLayout::default();
    }
}

/// Builds the token, tag, MRoPE position, and peak-memory layout for a MiniMax-H3 video prompt
/// (`T2VA`, `FL2VA`, or `REF2VA`) without touching the GPU.
///
/// # Safety
/// `tokenizer` and `out` must be live; `prompt` must be null or NUL-terminated; when
/// `item_count > 0`, `items` must point to `item_count` readable [`MinimaxH3VideoCondItem`]
/// entries (each video item's `timestamps`, when non-null, must hold `frame_count` doubles).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_prompt_build_layout(
    tokenizer: *mut Tokenizer,
    prompt: *const c_char,
    items: *const MinimaxH3VideoCondItem,
    item_count: c_int,
    out: *mut MinimaxH3VideoPromptLayout,
) {
    if tokenizer.is_null() || item_count < 0 || (item_count > 0 && items.is_null()) || out.is_null()
    {
        die_msg("invalid video prompt layout arguments");
    }
    // SAFETY: Caller supplies live `tokenizer`, writable `out`, nullable NUL-terminated `prompt`,
    // and valid `items[..item_count]`. Reads `kind` via raw `c_int` to diagnose invalid values.
    unsafe {
        *out = MinimaxH3VideoPromptLayout::default();

        let mut vision_blocks: c_int = 0;
        let mut visual_tokens: c_int = 0;
        let mut label_slots: c_int = 0;
        for i in 0..(item_count as usize) {
            let it = items.add(i);
            let kind_raw = (&raw const (*it).kind).cast::<c_int>().read();
            if kind_raw == MinimaxH3VideoCondKind::Image as c_int {
                if (*it).width <= 0 || (*it).height <= 0 {
                    die_msg("invalid image dimensions in video conditioning item");
                }
                let (vis_w, vis_h) = smart_resize_32((*it).width, (*it).height);
                let n_merged = (vis_h / REF_GRID_MULTIPLE) * (vis_w / REF_GRID_MULTIPLE);
                vision_blocks += 1;
                visual_tokens += n_merged;
                label_slots += VIDEO_LABEL_MAX_TOKENS + REF_VISION_DELIMITERS;
            } else if kind_raw == MinimaxH3VideoCondKind::Audio as c_int {
                label_slots += VIDEO_LABEL_MAX_TOKENS;
            } else if kind_raw == MinimaxH3VideoCondKind::Video as c_int {
                if (*it).width <= 0 || (*it).height <= 0 || (*it).frame_count <= 0 {
                    die_msg("invalid video dimensions or frame count in conditioning item");
                }
                let (vis_w, vis_h) = smart_resize_32((*it).width, (*it).height);
                let n_merged = (vis_h / REF_GRID_MULTIPLE) * (vis_w / REF_GRID_MULTIPLE);
                let pairs = ((*it).frame_count as u32).div_ceil(VIS_TEMPORAL_PATCH as u32) as c_int;
                vision_blocks += pairs;
                visual_tokens += pairs * n_merged;
                label_slots += VIDEO_LABEL_MAX_TOKENS
                    + pairs * (VIDEO_LABEL_MAX_TOKENS + REF_VISION_DELIMITERS);
            } else {
                die_msg(&format!("unknown video conditioning item kind {kind_raw}"));
            }
        }

        let mut prompt_ids = vec_zeroed(MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as usize, 0 as c_int);
        let prompt_len = minimax_h3_tokenize_video_text(
            tokenizer,
            prompt,
            c_int::from(item_count > 0),
            prompt_ids.as_mut_ptr(),
            MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
        );

        let max_seq = (visual_tokens + label_slots + prompt_len + REF_SEQ_GUARD_TOKENS) as usize;
        (*out).ids = c_alloc_zeroed(max_seq * size_of::<c_int>()).cast::<c_int>();
        (*out).tags = c_alloc_zeroed(max_seq * size_of::<c_int>()).cast::<c_int>();
        (*out).vision_blocks = vision_blocks;
        (*out).visual_tokens = visual_tokens;
        if visual_tokens > 0 {
            (*out).vis_indices =
                c_alloc_zeroed((visual_tokens as usize) * size_of::<c_int>()).cast::<c_int>();
        }
        if vision_blocks > 0 {
            let blk_bytes = (vision_blocks as usize) * size_of::<c_int>();
            (*out).block_starts = c_alloc_zeroed(blk_bytes).cast::<c_int>();
            (*out).block_merged = c_alloc_zeroed(blk_bytes).cast::<c_int>();
            (*out).block_grid_h = c_alloc_zeroed(blk_bytes).cast::<c_int>();
            (*out).block_grid_w = c_alloc_zeroed(blk_bytes).cast::<c_int>();
        }

        let mut img_ord: c_int = 0;
        let mut aud_ord: c_int = 0;
        let mut vid_ord: c_int = 0;
        let mut vis_cursor = 0usize;
        let mut blk_cursor = 0usize;
        for i in 0..(item_count as usize) {
            let it = items.add(i);
            let kind_raw = (&raw const (*it).kind).cast::<c_int>().read();
            if kind_raw == MinimaxH3VideoCondKind::Image as c_int {
                img_ord += 1;
                let label = format!("<Picture {img_ord}>: ");
                append_video_label(
                    tokenizer,
                    &label,
                    (*out).ids,
                    (*out).tags,
                    &raw mut (*out).seq_len,
                );
                let (vis_w, vis_h) = smart_resize_32((*it).width, (*it).height);
                append_video_vision_block(out, vis_w, vis_h, &mut vis_cursor, &mut blk_cursor);
            } else if kind_raw == MinimaxH3VideoCondKind::Audio as c_int {
                aud_ord += 1;
                let label = format!("<Audio {aud_ord}>: ");
                append_video_label(
                    tokenizer,
                    &label,
                    (*out).ids,
                    (*out).tags,
                    &raw mut (*out).seq_len,
                );
            } else {
                vid_ord += 1;
                let label = format!("<Video {vid_ord}>: ");
                append_video_label(
                    tokenizer,
                    &label,
                    (*out).ids,
                    (*out).tags,
                    &raw mut (*out).seq_len,
                );
                let (vis_w, vis_h) = smart_resize_32((*it).width, (*it).height);
                let frame_count = (*it).frame_count;
                let pairs = (frame_count as u32).div_ceil(VIS_TEMPORAL_PATCH as u32) as c_int;
                let timestamps = (*it).timestamps;
                for p in 0..pairs {
                    let i0 = p * VIS_TEMPORAL_PATCH;
                    let i1 = (i0 + 1).min(frame_count - 1);
                    let ts0 = if !timestamps.is_null() {
                        *timestamps.add(i0 as usize)
                    } else {
                        f64::from(i0) / VIDEO_COND_SAMPLE_FPS
                    };
                    let ts1 = if !timestamps.is_null() {
                        *timestamps.add(i1 as usize)
                    } else {
                        f64::from(i1) / VIDEO_COND_SAMPLE_FPS
                    };
                    let block_ts = (ts0 + ts1) * VIDEO_TIMESTAMP_MIDPOINT;
                    let ts_label = format!("<{block_ts:.1} seconds>");
                    append_video_label(
                        tokenizer,
                        &ts_label,
                        (*out).ids,
                        (*out).tags,
                        &raw mut (*out).seq_len,
                    );
                    append_video_vision_block(out, vis_w, vis_h, &mut vis_cursor, &mut blk_cursor);
                }
            }
        }
        for &pid in &prompt_ids[..(prompt_len as usize)] {
            let at = (*out).seq_len as usize;
            *(*out).ids.add(at) = pid;
            *(*out).tags.add(at) = TAG_TEXT;
            (*out).seq_len += 1;
        }
        drop(prompt_ids);

        fill_video_mrope_positions(out);

        // Peak GPU bytes held at once across all vision block runs and text layers.
        let row = (MINIMAX_H3_TEXT_DIM as u64) * size_of::<f32>() as u64;
        let hidden = ((*out).seq_len as u64) * row;
        if vision_blocks == 0 {
            (*out).peak_bytes = minimax_h3_text_encoder_workspace_bytes((*out).seq_len, 0) + hidden;
        } else {
            let mut outputs = 0u64;
            let mut peak = 0u64;
            let out_tensors_per_blk = (1 + MINIMAX_H3_TEXT_DEEPSTACK_LAYERS) as u64;
            for b in 0..(vision_blocks as usize) {
                let patches = *(*out).block_grid_h.add(b) * *(*out).block_grid_w.add(b);
                outputs += out_tensors_per_blk * (*(*out).block_merged.add(b) as u64) * row;
                let run = minimax_h3_vision_encoder_workspace_bytes(patches) + outputs;
                peak = peak.max(run);
            }
            let deepstack =
                (MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as u64) * (visual_tokens as u64) * row;
            let prompt_buffers = hidden + deepstack + hidden;
            peak = peak.max(outputs + prompt_buffers);
            let layers = minimax_h3_text_encoder_workspace_bytes((*out).seq_len, visual_tokens)
                + prompt_buffers;
            (*out).peak_bytes = layers.max(peak);
        }
    }
}

/// Encodes a MiniMax-H3 video prompt (`T2VA`, `FL2VA`, or `REF2VA`) with zero or more image,
/// audio, and 2 fps video conditioning items through Qwen3-VL layers 0..49.
///
/// Allocates `out_hidden` in `out_slot` and `*out_tags` on the C heap (caller frees `*out_tags`
/// with `free` and `out_hidden` with `gpu_free`). Returns `1` on success or `0` on failure or
/// stop.
///
/// # Safety
/// `text_enc`, `out_slot`, `out_hidden`, `out_seq_len`, and `out_tags` must be valid live
/// pointers; `items` must hold `item_count` valid entries (with readable RGB pixel buffers for
/// image/video items) when `item_count > 0`; `vis` must be live when any image or video item is
/// present; `prompt` and `hooks` must be null or valid.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_encode_video_prompt(
    text_enc: *mut MinimaxH3TextEncoder,
    vis: *mut MinimaxH3VisionEncoder,
    prompt: *const c_char,
    items: *const MinimaxH3VideoCondItem,
    item_count: c_int,
    out_slot: *mut MemorySlot,
    out_hidden: *mut Buf,
    out_seq_len: *mut c_int,
    out_tags: *mut *mut c_int,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if text_enc.is_null()
        || item_count < 0
        || (item_count > 0 && items.is_null())
        || out_hidden.is_null()
        || out_seq_len.is_null()
        || out_tags.is_null()
    {
        die_msg("invalid video prompt encoding arguments");
    }
    // SAFETY: Caller supplies valid pointers; transfers C-heap `layout.tags` on success.
    unsafe {
        *out_tags = ptr::null_mut();

        let mut layout = MinimaxH3VideoPromptLayout::default();
        minimax_h3_video_prompt_build_layout(
            minimax_h3_text_encoder_tokenizer(text_enc),
            prompt,
            items,
            item_count,
            &raw mut layout,
        );

        let gpu = minimax_h3_text_encoder_gpu(text_enc);
        let row_bytes = (MINIMAX_H3_TEXT_DIM as usize) * size_of::<f32>();

        // Fast path when no visual conditioning blocks exist (`T2VA` or audio-only).
        if layout.vision_blocks == 0 {
            *out_hidden =
                gpu_try_alloc_required(gpu, out_slot, (layout.seq_len as usize) * row_bytes);
            let ok = (*out_hidden).is_valid()
                && minimax_h3_text_encoder_encode_tokens(
                    text_enc,
                    layout.ids,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    layout.seq_len,
                    out_hidden,
                    hooks,
                ) != 0;
            if !ok {
                gpu_free(out_hidden);
                minimax_h3_video_prompt_layout_free(&raw mut layout);
                return 0;
            }
            *out_seq_len = layout.seq_len;
            *out_tags = layout.tags;
            layout.tags = ptr::null_mut();
            minimax_h3_video_prompt_layout_free(&raw mut layout);
            return 1;
        }

        if vis.is_null() {
            die_msg("vision encoder required for visual video conditioning");
        }

        let num_blocks = layout.vision_blocks as usize;
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let mut enc_blocks = vec_zeroed(num_blocks, EncodedRefVis::default());

        let mut blk = 0usize;
        for i in 0..(item_count as usize) {
            let it = items.add(i);
            let kind_raw = (&raw const (*it).kind).cast::<c_int>().read();
            if kind_raw == MinimaxH3VideoCondKind::Audio as c_int {
                continue;
            }
            if (*it).rgb.is_null() {
                die_msg("null RGB pixels in visual video conditioning item");
            }
            let width = (*it).width;
            let height = (*it).height;
            let (vis_w, vis_h) = smart_resize_32(width, height);
            let frame_bytes = (width as usize) * (height as usize) * rgb_ch;

            if kind_raw == MinimaxH3VideoCondKind::Image as c_int {
                let mut src = (*it).rgb;
                let mut tmp: Option<Vec<u8>> = None;
                if vis_w != width || vis_h != height {
                    let slice = core::slice::from_raw_parts((*it).rgb, frame_bytes);
                    let resized = resize_rgb_pillow(
                        slice,
                        width as usize,
                        height as usize,
                        vis_w as usize,
                        vis_h as usize,
                        ResampleFilter::Bilinear,
                    );
                    src = tmp.insert(resized).as_ptr();
                }
                let eb = enc_blocks.as_mut_ptr().add(blk);
                let ok = minimax_h3_vision_encoder_encode_image(
                    vis,
                    src,
                    vis_w,
                    vis_h,
                    out_slot,
                    &raw mut (*eb).merged,
                    (&raw mut (*eb).deepstack).cast::<Buf>(),
                    &raw mut (*eb).grid_h,
                    &raw mut (*eb).grid_w,
                    hooks,
                );
                drop(tmp);
                if ok == 0 {
                    free_encoded_blocks(&mut enc_blocks[..=blk]);
                    minimax_h3_video_prompt_layout_free(&raw mut layout);
                    return 0;
                }
                blk += 1;
            } else {
                let frame_count = (*it).frame_count as usize;
                let temp_patch = VIS_TEMPORAL_PATCH as usize;
                let pairs = frame_count.div_ceil(temp_patch);
                for p in 0..pairs {
                    let i0 = p * temp_patch;
                    let i1 = (i0 + 1).min(frame_count - 1);
                    let mut src0 = (*it).rgb.add(i0 * frame_bytes);
                    let mut src1 = (*it).rgb.add(i1 * frame_bytes);
                    let mut tmp0: Option<Vec<u8>> = None;
                    let mut tmp1: Option<Vec<u8>> = None;
                    if vis_w != width || vis_h != height {
                        let s0 = core::slice::from_raw_parts(src0, frame_bytes);
                        let r0 = resize_rgb_pillow(
                            s0,
                            width as usize,
                            height as usize,
                            vis_w as usize,
                            vis_h as usize,
                            ResampleFilter::Bilinear,
                        );
                        src0 = tmp0.insert(r0).as_ptr();
                        if i1 == i0 {
                            src1 = src0;
                        } else {
                            let s1 = core::slice::from_raw_parts(src1, frame_bytes);
                            let r1 = resize_rgb_pillow(
                                s1,
                                width as usize,
                                height as usize,
                                vis_w as usize,
                                vis_h as usize,
                                ResampleFilter::Bilinear,
                            );
                            src1 = tmp1.insert(r1).as_ptr();
                        }
                    }
                    let eb = enc_blocks.as_mut_ptr().add(blk);
                    let ok = minimax_h3_vision_encoder_encode_video_block(
                        vis,
                        src0,
                        src1,
                        vis_w,
                        vis_h,
                        out_slot,
                        &raw mut (*eb).merged,
                        (&raw mut (*eb).deepstack).cast::<Buf>(),
                        &raw mut (*eb).grid_h,
                        &raw mut (*eb).grid_w,
                        hooks,
                    );
                    drop(tmp1);
                    drop(tmp0);
                    if ok == 0 {
                        free_encoded_blocks(&mut enc_blocks[..=blk]);
                        minimax_h3_video_prompt_layout_free(&raw mut layout);
                        return 0;
                    }
                    blk += 1;
                }
            }
        }

        let mut embeds_override =
            gpu_try_alloc_required(gpu, out_slot, (layout.seq_len as usize) * row_bytes);
        let mut cat_ds = [Buf::default(); MINIMAX_H3_TEXT_DEEPSTACK_LAYERS as usize];
        for ds in &mut cat_ds {
            *ds =
                gpu_try_alloc_required(gpu, out_slot, (layout.visual_tokens as usize) * row_bytes);
        }
        *out_hidden = gpu_try_alloc_required(gpu, out_slot, (layout.seq_len as usize) * row_bytes);

        let mut ok = embeds_override.is_valid()
            && cat_ds[0].is_valid()
            && cat_ds[1].is_valid()
            && cat_ds[2].is_valid()
            && (*out_hidden).is_valid();
        if ok {
            ptr::write_bytes(
                embeds_override.ptr,
                0,
                (layout.seq_len as usize) * row_bytes,
            );
            let mut ds_off = 0usize;
            for (b, eb) in enc_blocks.iter().enumerate() {
                let n_bytes = (*layout.block_merged.add(b) as usize) * row_bytes;
                let start_off = (*layout.block_starts.add(b) as usize) * row_bytes;
                ptr::copy_nonoverlapping(
                    eb.merged.ptr,
                    embeds_override.ptr.add(start_off),
                    n_bytes,
                );
                for (src_ds, dst_ds) in eb.deepstack.iter().zip(&cat_ds) {
                    ptr::copy_nonoverlapping(src_ds.ptr, dst_ds.ptr.add(ds_off), n_bytes);
                }
                ds_off += n_bytes;
            }
        }

        free_encoded_blocks(&mut enc_blocks);
        drop(enc_blocks);

        if ok {
            let ds_ptrs = [
                &raw const cat_ds[0],
                &raw const cat_ds[1],
                &raw const cat_ds[2],
            ];
            ok = minimax_h3_text_encoder_encode_tokens(
                text_enc,
                layout.ids,
                layout.pos_ids,
                &raw const embeds_override,
                ds_ptrs.as_ptr(),
                layout.vis_indices,
                layout.visual_tokens,
                layout.seq_len,
                out_hidden,
                hooks,
            ) != 0;
        }

        for ds in &mut cat_ds {
            gpu_free(&raw mut *ds);
        }
        gpu_free(&raw mut embeds_override);

        if !ok {
            gpu_free(out_hidden);
            minimax_h3_video_prompt_layout_free(&raw mut layout);
            return 0;
        }
        *out_seq_len = layout.seq_len;
        *out_tags = layout.tags;
        layout.tags = ptr::null_mut();
        minimax_h3_video_prompt_layout_free(&raw mut layout);
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tokenizer::{tokenizer_close, tokenizer_open};
    use crate::model::minimax_h3::text_encoder::{
        MINIMAX_H3_TEXT_CAPTION_END_TOKEN, MINIMAX_H3_TEXT_CAPTION_START_TOKEN,
        MINIMAX_H3_TEXT_CUTOFF_TOKEN, MINIMAX_H3_TEXT_DIALOGUE_END_TOKEN,
        MINIMAX_H3_TEXT_DIALOGUE_START_TOKEN, MINIMAX_H3_TEXT_LYRICS_END_TOKEN,
        MINIMAX_H3_TEXT_LYRICS_START_TOKEN, MINIMAX_H3_TEXT_PAD_TOKEN,
    };
    use std::fmt::Write as _;
    use std::fs;
    use std::path::{Path, PathBuf};

    /// Number of single-byte entries in the synthetic GPT-2 byte-level vocabulary.
    const BYTE_VOCAB_SIZE: usize = 256;

    /// Removes a temporary directory tree when dropped.
    struct TempDir {
        /// Directory path removed recursively on drop.
        path: PathBuf,
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Creates a unique temporary directory under the system temporary directory.
    fn make_temp_dir(tag: &str) -> TempDir {
        let path =
            std::env::temp_dir().join(format!("eremite-video-cond-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp tokenizer dir");
        TempDir { path }
    }

    /// Writes a minimal byte-level BPE `tokenizer.json` into `dir` where byte `b` maps to ID `b`.
    fn write_byte_tokenizer(dir: &Path) {
        let mut json = String::from(
            "{\"added_tokens\":[],\"normalizer\":null,\
             \"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[\
             {\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\s+|\\\\S+\"},\
             \"behavior\":\"Isolated\",\"invert\":false},\
             {\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\
             \"use_regex\":false}]},\"model\":{\"type\":\"BPE\",\
             \"dropout\":null,\"unk_token\":null,\
             \"continuing_subword_prefix\":null,\
             \"end_of_word_suffix\":null,\"fuse_unk\":false,\
             \"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{",
        );
        let mut extra = 0usize;
        for b in 0..BYTE_VOCAB_SIZE {
            let keep = matches!(b, 33..=126 | 161..=172 | 174..=255);
            let cp = if keep {
                b as u32
            } else {
                let code = (BYTE_VOCAB_SIZE + extra) as u32;
                extra += 1;
                code
            };
            let ch = char::from_u32(cp).expect("valid byte-alphabet code point");
            json.push('"');
            if ch == '"' || ch == '\\' {
                json.push('\\');
            }
            json.push(ch);
            let _ = write!(json, "\":{b}");
            if b + 1 < BYTE_VOCAB_SIZE {
                json.push(',');
            }
        }
        json.push_str("},\"merges\":[]}}");
        fs::write(dir.join("tokenizer.json"), json).expect("write synthetic tokenizer.json");
    }

    /// Opens a synthetic byte-level tokenizer inside a fresh temporary directory.
    fn open_byte_tokenizer(tag: &str) -> (TempDir, *mut Tokenizer) {
        let dir = make_temp_dir(tag);
        write_byte_tokenizer(&dir.path);
        let c_dir = CString::new(dir.path.to_str().expect("utf8 temp dir")).expect("cstr dir");
        // SAFETY: `c_dir` points to a valid directory holding `tokenizer.json`.
        let tok = unsafe { tokenizer_open(c_dir.as_ptr(), ptr::null()) };
        (dir, tok)
    }

    /// Checks whether `ids[offset..offset + expected.len()]` matches the ASCII bytes of `expected`.
    fn matches_ascii(ids: &[c_int], offset: usize, expected: &str) -> bool {
        let bytes = expected.as_bytes();
        let Some(slice) = ids.get(offset..offset + bytes.len()) else {
            return false;
        };
        slice
            .iter()
            .zip(bytes)
            .all(|(&id, &byte)| id == c_int::from(byte))
    }

    #[test]
    fn video_control_tokens_and_empty_fallback() {
        let (_dir, tok) = open_byte_tokenizer("tokens");
        let mut ids = [0 as c_int; 256];
        let prompt_special = c"A<d>hi</d><|cutoff|><|lyrics_start|>la<|lyrics_end|>\
<|caption_start|>cap<|caption_end|>";
        // SAFETY: `tok` is live and `ids` has 256 writable slots.
        unsafe {
            let n = minimax_h3_tokenize_video_text(
                tok,
                prompt_special.as_ptr(),
                0,
                ids.as_mut_ptr(),
                ids.len() as c_int,
            );
            assert_eq!(n, 15);
            assert_eq!(
                &ids[..15],
                &[
                    c_int::from(b'A'),
                    MINIMAX_H3_TEXT_DIALOGUE_START_TOKEN,
                    c_int::from(b'h'),
                    c_int::from(b'i'),
                    MINIMAX_H3_TEXT_DIALOGUE_END_TOKEN,
                    MINIMAX_H3_TEXT_CUTOFF_TOKEN,
                    MINIMAX_H3_TEXT_LYRICS_START_TOKEN,
                    c_int::from(b'l'),
                    c_int::from(b'a'),
                    MINIMAX_H3_TEXT_LYRICS_END_TOKEN,
                    MINIMAX_H3_TEXT_CAPTION_START_TOKEN,
                    c_int::from(b'c'),
                    c_int::from(b'a'),
                    c_int::from(b'p'),
                    MINIMAX_H3_TEXT_CAPTION_END_TOKEN,
                ]
            );

            let empty_pad = minimax_h3_tokenize_video_text(
                tok,
                c"".as_ptr(),
                0,
                ids.as_mut_ptr(),
                ids.len() as c_int,
            );
            assert_eq!(empty_pad, 1);
            assert_eq!(ids[0], MINIMAX_H3_TEXT_PAD_TOKEN);

            let empty_none = minimax_h3_tokenize_video_text(
                tok,
                c"".as_ptr(),
                1,
                ids.as_mut_ptr(),
                ids.len() as c_int,
            );
            assert_eq!(empty_none, 0);

            tokenizer_close(tok);
        }
    }

    #[test]
    fn smart_and_reference_sizing_rules() {
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        // SAFETY: `w` and `h` are valid writable stack variables.
        unsafe {
            minimax_h3_vision_smart_size(1344, 768, &raw mut w, &raw mut h);
            assert_eq!((w, h), (1344, 768));
            minimax_h3_vision_smart_size(64, 64, &raw mut w, &raw mut h);
            assert_eq!((w, h), (64, 64));
            minimax_h3_vision_smart_size(32, 32, &raw mut w, &raw mut h);
            assert_eq!((w, h), (64, 64));

            minimax_h3_vision_ref_size(1024, 1024, &raw mut w, &raw mut h);
            assert_eq!((w, h), (1024, 1024));
            minimax_h3_vision_ref_size(4096, 2048, &raw mut w, &raw mut h);
            assert_eq!((w, h), (2048, 1024));
            minimax_h3_vae_ref_size(4096, 2048, &raw mut w, &raw mut h);
            assert_eq!((w, h), (4096, 2048));
            minimax_h3_vae_ref_size(6000, 3000, &raw mut w, &raw mut h);
            assert_eq!((w, h), (4096, 2048));
            minimax_h3_vae_ref_size(512, 768, &raw mut w, &raw mut h);
            assert_eq!((w, h), (1024, 1536));
            minimax_h3_vision_ref_size(20_000, 1000, &raw mut w, &raw mut h);
            assert_eq!(w % REF_GRID_MULTIPLE, 0);
            assert_eq!(h % REF_GRID_MULTIPLE, 0);
            assert!(i64::from(w) * i64::from(h) <= i64::from(REF_SMART_MAX_PIXELS));

            let rt = minimax_h3_vision_ref_tokens(1024, 1024);
            assert_eq!(rt.patches, 64 * 64);
            assert_eq!(rt.tokens, 32 * 32);
            let peak = minimax_h3_multimodal_prompt_peak_bytes(1050, &raw const rt, 1);
            assert!(peak > minimax_h3_vision_encoder_workspace_bytes(rt.patches));
        }
    }

    #[test]
    fn video_prompt_t2va_layout() {
        let (_dir, tok) = open_byte_tokenizer("t2va");
        let mut layout = MinimaxH3VideoPromptLayout::default();
        // SAFETY: `tok` is live and `layout` is valid writable storage.
        unsafe {
            minimax_h3_video_prompt_build_layout(
                tok,
                c"rain <d>go</d>".as_ptr(),
                ptr::null(),
                0,
                &raw mut layout,
            );
            assert_eq!(layout.vision_blocks, 0);
            assert_eq!(layout.visual_tokens, 0);
            assert_eq!(layout.seq_len, 9);
            let seq = layout.seq_len as usize;
            let ids = core::slice::from_raw_parts(layout.ids, seq);
            let tags = core::slice::from_raw_parts(layout.tags, seq);
            let pos = core::slice::from_raw_parts(layout.pos_ids, seq * 3);
            assert_eq!(ids[5], MINIMAX_H3_TEXT_DIALOGUE_START_TOKEN);
            assert_eq!(ids[8], MINIMAX_H3_TEXT_DIALOGUE_END_TOKEN);
            assert!(tags.iter().all(|&tag| tag == TAG_TEXT));
            for (i, triple) in pos.as_chunks::<3>().0.iter().enumerate() {
                let p = i as c_int;
                assert_eq!(*triple, [p, p, p]);
            }
            let expected_peak = minimax_h3_text_encoder_workspace_bytes(layout.seq_len, 0)
                + (layout.seq_len as u64) * (MINIMAX_H3_TEXT_DIM as u64) * size_of::<f32>() as u64;
            assert_eq!(layout.peak_bytes, expected_peak);
            minimax_h3_video_prompt_layout_free(&raw mut layout);
            tokenizer_close(tok);
        }
    }

    #[test]
    fn video_prompt_fl2va_layout_and_mrope_continuity() {
        let (_dir, tok) = open_byte_tokenizer("fl2va");
        let fl2va = [
            MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_IMAGE,
                width: 96,
                height: 64,
                frame_count: 1,
                ..MinimaxH3VideoCondItem::default()
            },
            MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_IMAGE,
                width: 96,
                height: 64,
                frame_count: 1,
                ..MinimaxH3VideoCondItem::default()
            },
        ];
        let mut layout = MinimaxH3VideoPromptLayout::default();
        // SAFETY: `tok` is live, `fl2va` has 2 valid entries, and `layout` is writable.
        unsafe {
            minimax_h3_video_prompt_build_layout(
                tok,
                c"go".as_ptr(),
                fl2va.as_ptr(),
                fl2va.len() as c_int,
                &raw mut layout,
            );
            let p1 = "<Picture 1>: ";
            let p2 = "<Picture 2>: ";
            let expected_len = (p1.len() + 8 + p2.len() + 8 + 2) as c_int;
            assert_eq!(layout.vision_blocks, 2);
            assert_eq!(layout.visual_tokens, 12);
            assert_eq!(layout.seq_len, expected_len);

            let seq = layout.seq_len as usize;
            let ids = core::slice::from_raw_parts(layout.ids, seq);
            let tags = core::slice::from_raw_parts(layout.tags, seq);
            let pos = core::slice::from_raw_parts(layout.pos_ids, seq * 3);
            let triples = pos.as_chunks::<3>().0;

            assert!(matches_ascii(ids, 0, p1));
            let p1_len = p1.len();
            assert_eq!(ids[p1_len], MINIMAX_H3_TEXT_VISION_START_TOKEN);
            assert_eq!(ids[p1_len + 1], -1);
            assert_eq!(ids[p1_len + 6], -1);
            assert_eq!(ids[p1_len + 7], MINIMAX_H3_TEXT_VISION_END_TOKEN);
            assert_eq!(tags[p1_len - 1], TAG_TEXT);
            assert_eq!(tags[p1_len], TAG_VISUAL);
            assert_eq!(tags[p1_len + 7], TAG_VISUAL);
            assert_eq!(tags[p1_len + 8], TAG_TEXT);
            assert!(matches_ascii(ids, p1_len + 8, p2));

            let b0_start = *layout.block_starts as usize;
            let b0_base = b0_start as c_int;
            assert_eq!(triples[b0_start], [b0_base, b0_base, b0_base]);
            assert_eq!(triples[b0_start + 5], [b0_base, b0_base + 1, b0_base + 2]);
            let b0_end = b0_start + 6;
            assert_eq!(triples[b0_end], [b0_base + 3, b0_base + 3, b0_base + 3]);

            let b1_start = *layout.block_starts.add(1) as usize;
            let b1_base = triples[b1_start - 1][0] + 1;
            assert_eq!(triples[b1_start][0], b1_base);
            assert_eq!(triples[b1_start + 5][1], b1_base + 1);
            assert_eq!(triples[b1_start + 5][2], b1_base + 2);

            minimax_h3_video_prompt_layout_free(&raw mut layout);
            tokenizer_close(tok);
        }
    }

    #[test]
    fn video_prompt_ref2va_and_audio_only_layouts() {
        let (_dir, tok) = open_byte_tokenizer("ref2va");
        let ref2va = [
            MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_IMAGE,
                width: 64,
                height: 64,
                frame_count: 1,
                ..MinimaxH3VideoCondItem::default()
            },
            MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_AUDIO,
                ..MinimaxH3VideoCondItem::default()
            },
            MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_VIDEO,
                width: 64,
                height: 64,
                frame_count: 3,
                ..MinimaxH3VideoCondItem::default()
            },
            MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_AUDIO,
                ..MinimaxH3VideoCondItem::default()
            },
        ];
        let mut layout = MinimaxH3VideoPromptLayout::default();
        // SAFETY: `tok` is live, item arrays are valid, and `layout` is writable.
        unsafe {
            minimax_h3_video_prompt_build_layout(
                tok,
                c"".as_ptr(),
                ref2va.as_ptr(),
                ref2va.len() as c_int,
                &raw mut layout,
            );
            assert_eq!(layout.vision_blocks, 3);
            assert_eq!(layout.visual_tokens, 12);
            let ids = core::slice::from_raw_parts(layout.ids, layout.seq_len as usize);
            let mut cur = 0usize;
            assert!(matches_ascii(ids, cur, "<Picture 1>: "));
            cur += "<Picture 1>: ".len() + 6;
            assert!(matches_ascii(ids, cur, "<Audio 1>: "));
            cur += "<Audio 1>: ".len();
            assert!(matches_ascii(ids, cur, "<Video 1>: "));
            cur += "<Video 1>: ".len();
            assert!(matches_ascii(ids, cur, "<0.2 seconds>"));
            cur += "<0.2 seconds>".len() + 6;
            assert!(matches_ascii(ids, cur, "<1.0 seconds>"));
            cur += "<1.0 seconds>".len() + 6;
            assert!(matches_ascii(ids, cur, "<Audio 2>: "));
            cur += "<Audio 2>: ".len();
            assert_eq!(cur, layout.seq_len as usize);
            assert!(layout.peak_bytes > 0);
            minimax_h3_video_prompt_layout_free(&raw mut layout);

            let audio_only = [MinimaxH3VideoCondItem {
                kind: MINIMAX_H3_VIDEO_COND_AUDIO,
                ..MinimaxH3VideoCondItem::default()
            }];
            minimax_h3_video_prompt_build_layout(
                tok,
                c"music".as_ptr(),
                audio_only.as_ptr(),
                audio_only.len() as c_int,
                &raw mut layout,
            );
            assert_eq!(layout.vision_blocks, 0);
            assert_eq!(layout.visual_tokens, 0);
            let audio_ids = core::slice::from_raw_parts(layout.ids, layout.seq_len as usize);
            assert!(matches_ascii(audio_ids, 0, "<Audio 1>: music"));
            minimax_h3_video_prompt_layout_free(&raw mut layout);
            tokenizer_close(tok);
        }
    }
}
