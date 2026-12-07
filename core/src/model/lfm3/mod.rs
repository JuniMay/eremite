//! LFM3-VL (`d1`) decision model family: language model, set-attention decision pass,
//! vision tower, and multimodal projector.
//!
//! A `d1` checkpoint declares `model_type` `"lfm3_vl"` and `d1_attention` `"set"`. Each
//! decision sequence holds a state followed by one or more questions. Global attention layers
//! let state rows attend everywhere and each question attend to the state and itself in both
//! directions. Sliding attention layers and gated short convolutions are causal. Vision tower
//! and projector weights load lazily on the first encoded image.

use core::ffi::{CStr, c_char, c_float, c_int, c_void};
use core::mem::{ManuallyDrop, size_of};
use core::ptr;
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use serde_json::Value;

use crate::base::die_msg;
use crate::bytes::{MaxDrafts, ModelBytes, PassRows, VocabSize};
use crate::engine::media::Media;
use crate::engine::pass::{
    PASS_WAIT_GPU, Pass, PassVariable, PassWait, pass_current, pass_new, pass_set_variables,
    pass_wait,
};
use crate::engine::safetensors::{
    Tensor as SafetensorsTensor, TensorIndex, tensor_index_close, tensor_index_get,
    tensor_index_open,
};
use crate::engine::weights::{
    OwnedWeightGroup, Tensor as WeightTensor, WeightGroup, weight_group_add_generated,
    weight_group_add_tensor, weight_group_add_vector, weight_group_load,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_check_finished, gpu_commit,
    gpu_commit_residency, gpu_copy_bytes, gpu_find_kernel, gpu_has_finished, gpu_mark_to_free,
    gpu_round_up_to_pages, gpu_run_kernel, gpu_select_kernel, gpu_set_resident, gpu_sync,
    gpu_try_alloc_required, gpu_wait_until_finished,
};
use crate::memory::{MemorySlot, memory_host_alloc_required, memory_pin, memory_wait_for_minimum};
use crate::model::abi::{ModelCounters, ModelOps, Options};
use crate::traits::{
    AdmittedPass, DecisionModel, LoadError, LoadedWeights, ModelFamily, ModelMemorySummary,
    PassError, ResizableWorkspace, WeightGroupHandle,
};

/// Image decoding, resizing, and BF16 patch packing for LFM3-VL.
pub mod image;

pub use image::lfm3_image_open;

/// Hidden width of the LFM3 language model (`text_config.hidden_size`).
pub const LFM3_DIM: usize = 2048;
/// Number of transformer/convolution layers in the language model.
pub const LFM3_LAYERS: usize = 24;
/// Vocabulary size of the tied embedding table and output head.
pub const LFM3_VOCAB: usize = 128_000;
/// Intermediate width of each language feed-forward block.
pub const LFM3_HIDDEN: usize = 7680;
/// Number of attention query heads per language attention layer.
pub const LFM3_HEADS: usize = 16;
/// Number of shared key/value heads per language attention layer.
pub const LFM3_KV_HEADS: usize = 4;
/// Width of each language attention head.
pub const LFM3_HEAD_DIM: usize = 128;
/// Filter length of each language gated short convolution (`conv_L_cache`).
pub const LFM3_CONV_WIDTH: usize = 7;
/// Causal window length of each sliding attention layer.
pub const LFM3_WINDOW: usize = 256;
/// Maximum sequence length in rows (`max_position_embeddings`).
pub const LFM3_POSITIONS: usize = 128_000;
/// Epsilon used by every language RMSNorm (`norm_eps`).
pub const LFM3_NORM_EPS: f32 = 1e-5;
/// Input image channel count (RGB).
pub const LFM3_RGB_CHANNELS: usize = 3;
/// Side length of one vision patch in pixels (`patch_size`).
pub const LFM3_PATCH: usize = 16;
/// Side length of the square of patches merged into one token (`spatial_merge_size`).
pub const LFM3_MERGE: usize = 2;
/// Temporal frames stored inside each vision patch (`temporal_patch_size`).
pub const LFM3_FRAMES: usize = 2;
/// Scalar values stored inside one vision patch.
pub const LFM3_PATCH_VALUES: usize = LFM3_RGB_CHANNELS * LFM3_FRAMES * LFM3_PATCH * LFM3_PATCH;
/// Maximum input image area before Pillow downscaling (`d1_vision_max_pixels`).
pub const LFM3_IMAGE_MAX_PIXELS: usize = 1_638_400;
/// Hidden width of the vision tower (`vision_config.hidden_size`).
pub const LFM3_VISION_WIDTH: usize = 1024;
/// Number of layers in the vision tower.
pub const LFM3_VISION_LAYERS: usize = 14;
/// Intermediate width of each vision feed-forward block.
pub const LFM3_VISION_HIDDEN: usize = 2560;
/// Number of attention query heads per vision attention layer.
pub const LFM3_VISION_HEADS: usize = 16;
/// Number of shared key/value heads per vision attention layer.
pub const LFM3_VISION_KV_HEADS: usize = 8;
/// Width of each vision attention head.
pub const LFM3_VISION_HEAD_DIM: usize = 64;
/// Intermediate width of the multimodal projector (`projector_hidden_size`).
pub const LFM3_PROJECTOR_HIDDEN: usize = 4096;

/// RoPE base frequency on global attention layers.
const GLOBAL_THETA: f64 = 1e6;
/// RoPE base frequency on sliding attention layers.
const SLIDING_THETA: f64 = 1e4;
/// Value pairs rotated by RoPE on global attention layers (`partial_rotary_factor = 0.5`).
const GLOBAL_ROTATED: usize = LFM3_HEAD_DIM / 4;
/// Value pairs rotated by RoPE on sliding attention layers (full head).
const SLIDING_ROTATED: usize = LFM3_HEAD_DIM / 2;
/// Row block size capping per-pass temporary buffers around 480 MiB.
const BLOCK_ROWS: usize = 4096;
/// Tile height of the attention kernels and trailing zero-row padding unit.
const ATTEND_ROWS: usize = 64;
/// Threadgroup size for row-wise normalization and elementwise kernels.
const ROW_THREADS: usize = 256;
/// Threadgroup size for `lfm3_heads` (one rotated pair per thread).
const HEAD_THREADS: u32 = (LFM3_HEAD_DIM / 2) as u32;
/// Threadgroups launched per row by `lfm3_heads` (queries, keys, then values).
const HEAD_GROUPS: u32 = (LFM3_HEADS + 2 * LFM3_KV_HEADS) as u32;
/// Threadgroup size for `lfm3_attend` and `lfm3_vision_attend` (4 simdgroups).
const ATTEND_THREADS: u32 = 128;
/// Output row tile height for `mm_bf16`.
const MM_TILE_M: u32 = 64;
/// Output column tile width for `mm_bf16`.
const MM_TILE_N: u32 = 64;
/// Threadgroup size for `mm_bf16`.
const MM_THREADS: u32 = 128;
/// Number of preceding rows read by a causal language convolution block.
const CONV_BEFORE: usize = LFM3_CONV_WIDTH - 1;
/// Number of stacked projections (`B`, `C`, and `x`) produced by convolution `in_proj`.
const CONV_PROJECTION_PARTS: usize = 3;
/// Cooperative pass stack size in bytes (1 MiB).
const PASS_STACK_BYTES: usize = 1 << 20;
/// RoPE base frequency in the vision tower.
const VISION_THETA: f64 = 1e6;
/// Epsilon used by vision tower RMSNorm layers.
const VISION_NORM_EPS: f32 = 1e-5;
/// Epsilon used by the multimodal projector LayerNorm.
const PROJECTOR_EPS: f32 = 1e-6;
/// Vision head pairs rotated by patch row (an equal count rotate by patch column).
const VISION_ROW_PAIRS: usize = LFM3_VISION_HEAD_DIM / 4;
/// Spatial filter side length of the vision depthwise convolution (`conv_kernel_size`).
const VISION_FILTER: usize = 3;
/// Threadgroup size for `lfm3_vision_heads`.
const VISION_HEAD_THREADS: u32 = (LFM3_VISION_HEAD_DIM / 2) as u32;
/// Threadgroups launched per patch by `lfm3_vision_heads`.
const VISION_HEAD_GROUPS: u32 = (LFM3_VISION_HEADS + 2 * LFM3_VISION_KV_HEADS) as u32;
/// Width of one merged square of vision patches entering the projector.
const JOINED_WIDTH: usize = LFM3_VISION_WIDTH * LFM3_MERGE * LFM3_MERGE;
/// Byte width of one FP32 element or 32-bit index.
const FP32_BYTES: usize = 4;
/// Byte width of one BF16 element.
const BF16_BYTES: usize = 2;
/// Byte width of one `(start, end)` `uint2` question span entry.
const SPAN_PAIR_BYTES: usize = 8;
/// Bit shift promoting a BF16 word into the upper 16 bits of an FP32 word.
const BF16_SHIFT: u32 = 16;
/// Minimum number of questions in a decision pass for workspace admission estimates.
const MIN_DECISION_QUESTIONS: usize = 1;
/// Number of GPU buffers owned by one language decision pass.
const PASS_BUFFERS: usize = 17;
/// Number of GPU buffers owned by one vision encoding pass.
const VISION_BUFFERS: usize = 16;

/// Empty zeroed [`Buf`] constant for static/array initialization.
const EMPTY_BUF: Buf = Buf {
    gpu: ptr::null_mut(),
    obj: ptr::null_mut(),
    ptr: ptr::null_mut(),
    size: 0,
    off: 0,
    address: 0,
    memory: ptr::null_mut(),
    allocated: 0,
};

/// Empty zeroed [`Lin`] matrix descriptor.
const EMPTY_LIN: Lin = Lin {
    w: EMPTY_BUF,
    n: 0,
    k: 0,
};

/// Active C-ABI singleton model state, allocated on first `lfm3_load`.
static mut GLOBAL_STATE: *mut Lfm3State = ptr::null_mut();
/// Last command buffer number committed by the active cooperative pass (`0` for none).
static mut LAST_COMMITTED: u64 = 0;
/// Active pass's C-heap logit buffer from its most recent `lfm3_decide` call.
static mut RESULTS: *mut f32 = ptr::null_mut();
/// Allocated element capacity of [`RESULTS`] for the active pass.
static mut RESULTS_ROOM: c_int = 0;

/// BF16 weight matrix descriptor of `n` rows and `k` columns.
#[derive(Clone, Copy)]
struct Lin {
    /// Resident Metal buffer holding row-major BF16 weights.
    w: Buf,
    /// Output row count (`shape[0]`).
    n: c_int,
    /// Input column count (`shape[1]`).
    k: c_int,
}

/// Operator kind of one LFM3 language layer (`text_config.layer_types`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum LayerKind {
    /// Gated short convolution over preceding rows.
    #[default]
    Conv,
    /// Causal attention over a fixed trailing window.
    Sliding,
    /// Set attention: state sees all rows; each question sees the state and itself.
    Global,
}

/// Weight buffers of one LFM3 language model layer.
#[derive(Clone, Copy)]
struct Layer {
    /// Operator kind executed before the feed-forward block.
    kind: LayerKind,
    /// Pre-operator RMSNorm FP32 weights.
    operator_norm: Buf,
    /// Post-operator sandwich RMSNorm FP32 weights.
    post_operator_norm: Buf,
    /// Pre-feed-forward RMSNorm FP32 weights.
    ffn_norm: Buf,
    /// Post-feed-forward sandwich RMSNorm FP32 weights.
    post_ffn_norm: Buf,
    /// Convolution input projection yielding `B`, `C`, and `x`.
    in_proj: Lin,
    /// Convolution output projection.
    out_proj: Lin,
    /// Depthwise short convolution filter (`LFM3_DIM x LFM3_CONV_WIDTH`, FP32).
    conv: Buf,
    /// Attention query projection.
    q: Lin,
    /// Attention key projection.
    k: Lin,
    /// Attention value projection.
    v: Lin,
    /// Attention per-head output gate projection.
    gate: Lin,
    /// Attention output projection.
    o: Lin,
    /// Per-head query RMSNorm FP32 weights.
    q_norm: Buf,
    /// Per-head key RMSNorm FP32 weights.
    k_norm: Buf,
    /// Feed-forward SwiGLU gate projection (`w1`).
    w1: Lin,
    /// Feed-forward SwiGLU up projection (`w3`).
    w3: Lin,
    /// Feed-forward down projection (`w2`).
    w2: Lin,
}

impl Layer {
    /// Zeroed layer descriptor template.
    const EMPTY: Self = Self {
        kind: LayerKind::Conv,
        operator_norm: EMPTY_BUF,
        post_operator_norm: EMPTY_BUF,
        ffn_norm: EMPTY_BUF,
        post_ffn_norm: EMPTY_BUF,
        in_proj: EMPTY_LIN,
        out_proj: EMPTY_LIN,
        conv: EMPTY_BUF,
        q: EMPTY_LIN,
        k: EMPTY_LIN,
        v: EMPTY_LIN,
        gate: EMPTY_LIN,
        o: EMPTY_LIN,
        q_norm: EMPTY_BUF,
        k_norm: EMPTY_BUF,
        w1: EMPTY_LIN,
        w3: EMPTY_LIN,
        w2: EMPTY_LIN,
    };
}

/// Weight buffers of one LFM3-VL vision tower layer.
#[derive(Clone, Copy)]
struct VisionLayer {
    /// `true` for `full_attention`, `false` for `conv`.
    attends: bool,
    /// Pre-operator RMSNorm FP32 weights.
    operator_norm: Buf,
    /// Pre-feed-forward RMSNorm FP32 weights.
    ffn_norm: Buf,
    /// Operator output projection (`self_attn.out_proj` or `conv.out_proj`).
    out_proj: Lin,
    /// Convolution input projection yielding `B`, `C`, and `x`.
    in_proj: Lin,
    /// Spatial depthwise 3x3 convolution filter (FP32).
    filter: Buf,
    /// Attention query projection.
    q: Lin,
    /// Attention key projection.
    k: Lin,
    /// Attention value projection.
    v: Lin,
    /// Per-head query RMSNorm FP32 weights.
    q_norm: Buf,
    /// Per-head key RMSNorm FP32 weights.
    k_norm: Buf,
    /// Feed-forward SwiGLU gate projection (`w1`).
    w1: Lin,
    /// Feed-forward SwiGLU up projection (`w3`).
    w3: Lin,
    /// Feed-forward down projection (`w2`).
    w2: Lin,
}

impl VisionLayer {
    /// Zeroed vision layer descriptor template.
    const EMPTY: Self = Self {
        attends: false,
        operator_norm: EMPTY_BUF,
        ffn_norm: EMPTY_BUF,
        out_proj: EMPTY_LIN,
        in_proj: EMPTY_LIN,
        filter: EMPTY_BUF,
        q: EMPTY_LIN,
        k: EMPTY_LIN,
        v: EMPTY_LIN,
        q_norm: EMPTY_BUF,
        k_norm: EMPTY_BUF,
        w1: EMPTY_LIN,
        w3: EMPTY_LIN,
        w2: EMPTY_LIN,
    };
}

/// Compiled Metal compute pipeline indices used by LFM3 language, vision, and projector passes.
#[derive(Clone, Copy)]
struct Kernels {
    /// `lfm3_embed` kernel index.
    embed: c_int,
    /// `lfm3_norm` kernel index.
    norm: c_int,
    /// `lfm3_norm_add` kernel index.
    norm_add: c_int,
    /// `lfm3_copy` kernel index.
    copy: c_int,
    /// `lfm3_conv` kernel index.
    conv: c_int,
    /// `lfm3_swiglu` kernel index.
    swiglu: c_int,
    /// `lfm3_heads` kernel index.
    heads: c_int,
    /// `lfm3_attend` kernel index.
    attend: c_int,
    /// `mm_bf16` kernel index.
    mm_bf16: c_int,
    /// `lfm3_vision_conv` kernel index.
    vision_conv: c_int,
    /// `lfm3_vision_heads` kernel index.
    vision_heads: c_int,
    /// `lfm3_vision_attend` kernel index.
    vision_attend: c_int,
    /// `lfm3_vision_add` kernel index.
    vision_add: c_int,
    /// `lfm3_layer_norm` kernel index.
    layer_norm: c_int,
    /// `lfm3_bias_gelu` kernel index.
    bias_gelu: c_int,
    /// `lfm3_add_bias` kernel index.
    add_bias: c_int,
}

impl Kernels {
    /// Resolves all 16 Metal compute pipelines on `gpu`.
    ///
    /// # Safety
    /// `gpu` must point to a live [`Gpu`] compiled with the LFM3 shaders.
    unsafe fn load(gpu: *mut Gpu) -> Self {
        // SAFETY: Caller supplies a live `Gpu` and every kernel name is a static C string.
        unsafe {
            Self {
                embed: gpu_find_kernel(gpu, c"lfm3_embed".as_ptr()),
                norm: gpu_find_kernel(gpu, c"lfm3_norm".as_ptr()),
                norm_add: gpu_find_kernel(gpu, c"lfm3_norm_add".as_ptr()),
                copy: gpu_find_kernel(gpu, c"lfm3_copy".as_ptr()),
                conv: gpu_find_kernel(gpu, c"lfm3_conv".as_ptr()),
                swiglu: gpu_find_kernel(gpu, c"lfm3_swiglu".as_ptr()),
                heads: gpu_find_kernel(gpu, c"lfm3_heads".as_ptr()),
                attend: gpu_find_kernel(gpu, c"lfm3_attend".as_ptr()),
                mm_bf16: gpu_find_kernel(gpu, c"mm_bf16".as_ptr()),
                vision_conv: gpu_find_kernel(gpu, c"lfm3_vision_conv".as_ptr()),
                vision_heads: gpu_find_kernel(gpu, c"lfm3_vision_heads".as_ptr()),
                vision_attend: gpu_find_kernel(gpu, c"lfm3_vision_attend".as_ptr()),
                vision_add: gpu_find_kernel(gpu, c"lfm3_vision_add".as_ptr()),
                layer_norm: gpu_find_kernel(gpu, c"lfm3_layer_norm".as_ptr()),
                bias_gelu: gpu_find_kernel(gpu, c"lfm3_bias_gelu".as_ptr()),
                add_bias: gpu_find_kernel(gpu, c"lfm3_add_bias".as_ptr()),
            }
        }
    }
}

/// Stable heap block storing every `Buf` descriptor registered with LFM3's `WeightGroup`s.
///
/// Accessed exclusively through raw pointers after registration so eviction callbacks never
/// alias a live Rust `&mut` reference.
struct Lfm3WeightBuffers {
    /// Language model layer descriptors.
    layers: [Layer; LFM3_LAYERS],
    /// Tied BF16 embedding table (`LFM3_VOCAB x LFM3_DIM`).
    embed: Buf,
    /// Final language RMSNorm FP32 weights.
    final_norm: Buf,
    /// Inverse RoPE frequencies for global attention layers.
    global_inv_freq: Buf,
    /// Inverse RoPE frequencies for sliding attention layers.
    sliding_inv_freq: Buf,
    /// Vision tower layer descriptors.
    vision_layers: [VisionLayer; LFM3_VISION_LAYERS],
    /// Patch embedding matrix (`LFM3_VISION_WIDTH x LFM3_PATCH_VALUES`).
    patchifier: Lin,
    /// Post-patchifier RMSNorm FP32 weights.
    patch_norm: Buf,
    /// Axial inverse RoPE frequencies for the vision tower.
    vision_inv_freq: Buf,
    /// Projector LayerNorm FP32 weights.
    projector_norm: Buf,
    /// Projector LayerNorm FP32 bias.
    projector_norm_bias: Buf,
    /// First projector linear layer (`LFM3_PROJECTOR_HIDDEN x JOINED_WIDTH`).
    projector_in: Lin,
    /// First projector linear bias (FP32).
    projector_in_bias: Buf,
    /// Second projector linear layer (`LFM3_DIM x LFM3_PROJECTOR_HIDDEN`).
    projector_out: Lin,
    /// Second projector linear bias (FP32).
    projector_out_bias: Buf,
}

impl Lfm3WeightBuffers {
    /// Creates a zeroed weight buffer table populated with validated layer kinds.
    fn from_config(parsed: &ParsedConfig) -> Self {
        let mut layers = [Layer::EMPTY; LFM3_LAYERS];
        for (layer, &kind) in layers.iter_mut().zip(&parsed.text_layers) {
            layer.kind = kind;
        }
        let mut vision_layers = [VisionLayer::EMPTY; LFM3_VISION_LAYERS];
        for (layer, &attends) in vision_layers.iter_mut().zip(&parsed.vision_attends) {
            layer.attends = attends;
        }
        Self {
            layers,
            embed: EMPTY_BUF,
            final_norm: EMPTY_BUF,
            global_inv_freq: EMPTY_BUF,
            sliding_inv_freq: EMPTY_BUF,
            vision_layers,
            patchifier: EMPTY_LIN,
            patch_norm: EMPTY_BUF,
            vision_inv_freq: EMPTY_BUF,
            projector_norm: EMPTY_BUF,
            projector_norm_bias: EMPTY_BUF,
            projector_in: EMPTY_LIN,
            projector_in_bias: EMPTY_BUF,
            projector_out: EMPTY_LIN,
            projector_out_bias: EMPTY_BUF,
        }
    }
}

/// Validated layer schedules extracted from `config.json`.
struct ParsedConfig {
    /// Operator kind for each of the 24 language layers.
    text_layers: [LayerKind; LFM3_LAYERS],
    /// Attention flag (`true` for `full_attention`, `false` for `conv`) per vision layer.
    vision_attends: [bool; LFM3_VISION_LAYERS],
}

/// Inline Metal parameter block for `lfm3_norm`, `lfm3_norm_add`, and `lfm3_layer_norm`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    /// Row width in FP32 elements.
    n: u32,
    /// Variance stabilization epsilon.
    eps: f32,
}

/// Inline Metal parameter block for `lfm3_conv`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ConvParams {
    /// Channel count (`LFM3_DIM`).
    dim: u32,
    /// Filter width (`LFM3_CONV_WIDTH`).
    width: u32,
    /// Preceding rows copied before row 0 of the active block.
    before: u32,
}

/// Inline Metal parameter block for `lfm3_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeadsParams {
    /// Number of rows in the active block.
    rows: u32,
    /// Sequence index of the block's first row.
    first: u32,
    /// Padded per-head row stride in the BF16 attention arrays.
    padded: u32,
    /// Number of value pairs rotated by RoPE in each head.
    rotated: u32,
    /// Per-head Q/K RMSNorm epsilon.
    eps: f32,
}

/// Inline Metal parameter block for `lfm3_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AttendParams {
    /// Total rows in the sequence.
    rows: u32,
    /// Sequence index of the block's first row.
    first: u32,
    /// Number of rows in the active block.
    block_rows: u32,
    /// Padded per-head row stride in the BF16 attention arrays.
    padded: u32,
    /// Number of leading state rows.
    state: u32,
    /// Causal sliding window width, or `0` on global set-attention layers.
    window: u32,
}

/// Inline Metal parameter block for `mm_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ProductParams {
    /// Number of input and output rows (`m`).
    m: u32,
    /// Number of output columns / weight rows (`n`).
    n: u32,
    /// Shared reduction dimension (`k`).
    k: u32,
    /// Non-zero enables BF16 output rounding (`0` keeps FP32 outputs).
    round: u32,
    /// Input row stride in FP32 elements.
    lda: u32,
    /// Output row stride in FP32 elements.
    ldy: u32,
}

/// Inline Metal parameter block for `lfm3_vision_conv`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisionConvParams {
    /// Channel count (`LFM3_VISION_WIDTH`).
    dim: u32,
    /// Patch grid width in patches.
    grid_w: u32,
    /// Patch grid height in patches.
    grid_h: u32,
}

/// Inline Metal parameter block for `lfm3_vision_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisionHeadsParams {
    /// Total patches in the image.
    rows: u32,
    /// Padded per-head row stride in the BF16 attention arrays.
    padded: u32,
    /// Patch grid width in patches.
    grid_w: u32,
    /// Per-head Q/K RMSNorm epsilon.
    eps: f32,
}

/// Inline Metal parameter block for `lfm3_vision_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisionAttendParams {
    /// Total patches in the image.
    rows: u32,
    /// Padded per-head row stride in the BF16 attention arrays.
    padded: u32,
}

/// Copied parameter payload passed to [`fill_inv_freq`] when generating RoPE tables.
#[repr(C)]
#[derive(Clone, Copy)]
struct Frequencies {
    /// RoPE base frequency (`theta`).
    theta: f64,
    /// Number of inverse frequencies to emit.
    count: c_int,
    /// Rotary width denominator (`dim`).
    dim: c_int,
}

const _: () = {
    assert!(size_of::<NormParams>() == 8);
    assert!(size_of::<ConvParams>() == 12);
    assert!(size_of::<HeadsParams>() == 20);
    assert!(size_of::<AttendParams>() == 24);
    assert!(size_of::<ProductParams>() == 24);
    assert!(size_of::<VisionConvParams>() == 12);
    assert!(size_of::<VisionHeadsParams>() == 16);
    assert!(size_of::<VisionAttendParams>() == 8);
    assert!(size_of::<Frequencies>() == 16);
};

/// Stack-allocated context passed to cooperative GPU wait predicates during `pass_wait`.
struct GpuWaitContext {
    /// Metal GPU handle running the command buffer.
    gpu: *mut Gpu,
    /// Monotonic command buffer number awaited.
    number: u64,
}

/// RAII pin guard over a raw [`MemorySlot`] that holds no Rust reference across callbacks.
struct SlotPinGuard {
    /// Pinned slot released on drop.
    slot: *mut MemorySlot,
}

impl SlotPinGuard {
    /// Pins `slot` immediately and returns a guard that unpins it when dropped.
    ///
    /// # Safety
    /// `slot` must point to a live [`MemorySlot`] outliving the guard.
    unsafe fn acquire(slot: *mut MemorySlot) -> Self {
        // SAFETY: Caller supplies a live `MemorySlot`.
        unsafe { memory_pin(slot, 1) };
        Self { slot }
    }
}

impl Drop for SlotPinGuard {
    fn drop(&mut self) {
        // SAFETY: `self.slot` remains live until this guard drops.
        unsafe { memory_pin(self.slot, 0) };
    }
}

/// Row-major FP32 matrix slice described by buffer pointer, byte offset, and float stride.
#[derive(Clone, Copy)]
struct RowView {
    /// GPU buffer storing the matrix rows.
    buf: *const Buf,
    /// Byte offset of row 0 inside `buf`.
    off: usize,
    /// Stride between consecutive rows in FP32 elements.
    stride: usize,
}

/// Byte-offset binding into a GPU buffer.
#[derive(Clone, Copy)]
struct BufOffset {
    /// GPU buffer descriptor.
    buf: *const Buf,
    /// Byte offset from the start of `buf`.
    off: usize,
}

/// Shared immutable dispatch state for language, vision, and projector layer encoders.
#[derive(Clone, Copy)]
struct LayerRunner {
    /// Resolved Metal kernel indices.
    kernels: Kernels,
    /// Stable pointer to the model's weight buffer descriptors.
    bufs: *const Lfm3WeightBuffers,
}

/// Transient GPU buffers allocated for one language decision pass and deferred-freed on drop.
struct PassBuffers {
    /// Residual stream (`n x LFM3_DIM`, FP32).
    x: Buf,
    /// Sequence token IDs (`n`, `i32`; `-1` for media rows).
    ids: Buf,
    /// Question index per row (`0` for state, `1..=questions` for questions).
    groups: Buf,
    /// Exclusive `(start, end)` `uint2` spans for state and each question.
    spans: Buf,
    /// Padded per-head BF16 query tensor.
    qh: Buf,
    /// Padded per-head BF16 key tensor.
    kh: Buf,
    /// Padded per-head BF16 value tensor.
    vh: Buf,
    /// Attention per-head output gates (`n x LFM3_HEADS`, FP32).
    gates: Buf,
    /// Normed block input rows preceded by `CONV_BEFORE` carried rows.
    normed: Buf,
    /// Convolution `in_proj` outputs (`(block + CONV_BEFORE) x 3 * LFM3_DIM`, FP32).
    bcx: Buf,
    /// Operator output rows (`block x LFM3_DIM`, FP32).
    out: Buf,
    /// Projected operator or feed-forward output rows (`block x LFM3_DIM`, FP32).
    projected: Buf,
    /// Block query projection buffer.
    q: Buf,
    /// Block key projection buffer.
    k: Buf,
    /// Block value projection buffer.
    v: Buf,
    /// Feed-forward `w3` up projection buffer.
    up: Buf,
    /// Feed-forward `w1` gate and SwiGLU product buffer.
    gated: Buf,
}

impl Drop for PassBuffers {
    fn drop(&mut self) {
        let all = [
            &raw mut self.x,
            &raw mut self.ids,
            &raw mut self.groups,
            &raw mut self.spans,
            &raw mut self.qh,
            &raw mut self.kh,
            &raw mut self.vh,
            &raw mut self.gates,
            &raw mut self.normed,
            &raw mut self.bcx,
            &raw mut self.out,
            &raw mut self.projected,
            &raw mut self.q,
            &raw mut self.k,
            &raw mut self.v,
            &raw mut self.up,
            &raw mut self.gated,
        ];
        for buf in all {
            // SAFETY: Each pointer targets a distinct field; live Metal buffers defer-free.
            unsafe {
                if (*buf).size != 0 && (*buf).is_valid() {
                    gpu_mark_to_free(buf);
                }
            }
        }
    }
}

/// Transient GPU buffers allocated for one vision tower and projector encoding pass.
struct VisionBuffers {
    /// Expanded FP32 input patch pixels (`n x LFM3_PATCH_VALUES`).
    pixels: Buf,
    /// Vision residual stream (`n x LFM3_VISION_WIDTH`, FP32).
    x: Buf,
    /// Normed patch rows (`n x LFM3_VISION_WIDTH`, FP32).
    normed: Buf,
    /// Vision convolution `in_proj` outputs (`n x 3 * LFM3_VISION_WIDTH`, FP32).
    bcx: Buf,
    /// Vision operator output rows (`n x LFM3_VISION_WIDTH`, FP32).
    out: Buf,
    /// Projected vision operator or feed-forward output rows.
    projected: Buf,
    /// Vision query projection buffer.
    q: Buf,
    /// Vision key projection buffer.
    k: Buf,
    /// Vision value projection buffer.
    v: Buf,
    /// Padded per-head BF16 vision query tensor.
    qh: Buf,
    /// Padded per-head BF16 vision key tensor.
    kh: Buf,
    /// Padded per-head BF16 vision value tensor.
    vh: Buf,
    /// Vision feed-forward `w3` up projection buffer.
    up: Buf,
    /// Vision feed-forward `w1` gate and SwiGLU product buffer.
    gated: Buf,
    /// Projector hidden rows (`tokens x LFM3_PROJECTOR_HIDDEN`, FP32).
    hidden: Buf,
    /// Projector output rows (`tokens x LFM3_DIM`, FP32).
    rows: Buf,
}

impl Drop for VisionBuffers {
    fn drop(&mut self) {
        let all = [
            &raw mut self.pixels,
            &raw mut self.x,
            &raw mut self.normed,
            &raw mut self.bcx,
            &raw mut self.out,
            &raw mut self.projected,
            &raw mut self.q,
            &raw mut self.k,
            &raw mut self.v,
            &raw mut self.qh,
            &raw mut self.kh,
            &raw mut self.vh,
            &raw mut self.up,
            &raw mut self.gated,
            &raw mut self.hidden,
            &raw mut self.rows,
        ];
        for buf in all {
            // SAFETY: Each pointer targets a distinct field; live Metal buffers defer-free.
            unsafe {
                if (*buf).size != 0 && (*buf).is_valid() {
                    gpu_mark_to_free(buf);
                }
            }
        }
    }
}

/// Core live runtime state shared between the `lfm3_ops` C-ABI table and [`Lfm3Model`].
struct Lfm3State {
    /// Metal GPU handle executing LFM3 kernels.
    gpu: *mut Gpu,
    /// Model workspace slot tracking pass buffers and encoded media rows.
    work_slot: *mut MemorySlot,
    /// Open safetensors checkpoint index.
    checkpoint: *mut TensorIndex,
    /// Lazily created dependent weight group for the vision tower and projector.
    vision_weights: Option<WeightGroupHandle<OwnedWeightGroup>>,
    /// Backbone language model weight group dropped after `vision_weights`.
    text_weights: ManuallyDrop<WeightGroupHandle<OwnedWeightGroup>>,
    /// Heap block holding every `Buf` descriptor registered with the weight groups.
    buffers: *mut Lfm3WeightBuffers,
    /// Compiled Metal kernel indices.
    kernels: Kernels,
    /// Total sequence rows scored across completed decisions since opening.
    decision_rows: u64,
    /// Minimum memory needed for text weights plus one full `BLOCK_ROWS` pass.
    required_bytes: ModelBytes,
}

impl Lfm3State {
    /// Opens checkpoint metadata, resolves kernels, and registers language model weights.
    ///
    /// # Safety
    /// `gpu`, `work_slot`, and `(*work_slot).account` must be valid live pointers outliving
    /// the returned state.
    unsafe fn open(dir: &Path, gpu: *mut Gpu, work_slot: *mut MemorySlot) -> Result<Self, String> {
        if gpu.is_null() || work_slot.is_null() {
            return Err("LFM3 model requires live GPU and workspace slot handles".to_string());
        }
        // SAFETY: Checked `work_slot` is non-null and guaranteed live by caller.
        let account = unsafe { (*work_slot).account };
        if account.is_null() {
            return Err("LFM3 workspace slot has no memory account".to_string());
        }
        let parsed = parse_config(dir)?;
        let c_dir = CString::new(dir.as_os_str().as_bytes())
            .map_err(|_| format!("{}: path contains a NUL byte", dir.display()))?;
        // SAFETY: `gpu` is live, `c_dir` is NUL-terminated, and `account` outlives the group.
        unsafe {
            let kernels = Kernels::load(gpu);
            let checkpoint = tensor_index_open(c_dir.as_ptr());
            let buffers = Box::into_raw(Box::new(Lfm3WeightBuffers::from_config(&parsed)));
            let text_weights =
                OwnedWeightGroup::new(gpu, account, c"LFM3 language model weights").into_handle();
            add_text_weights(checkpoint, text_weights.inner().as_ptr(), buffers);
            let required_bytes = text_weights
                .required_bytes()
                .saturating_add(count_pass_bytes(BLOCK_ROWS, MIN_DECISION_QUESTIONS));
            Ok(Self {
                gpu,
                work_slot,
                checkpoint,
                vision_weights: None,
                text_weights: ManuallyDrop::new(text_weights),
                buffers,
                kernels,
                decision_rows: 0,
                required_bytes,
            })
        }
    }
}

impl Drop for Lfm3State {
    fn drop(&mut self) {
        drop(self.vision_weights.take());
        // SAFETY: Dropped exactly once here after its dependent `vision_weights` group.
        unsafe { ManuallyDrop::drop(&mut self.text_weights) };
        if !self.checkpoint.is_null() {
            // SAFETY: `self.checkpoint` is uniquely owned by this state.
            unsafe { tensor_index_close(self.checkpoint) };
            self.checkpoint = ptr::null_mut();
        }
        if !self.buffers.is_null() {
            // SAFETY: Both weight groups have already unloaded and dropped all target pointers.
            unsafe { drop(Box::from_raw(self.buffers)) };
            self.buffers = ptr::null_mut();
        }
    }
}

// ---- config and weights ----

/// Converts a safetensors index [`SafetensorsTensor`] into a weight-group [`WeightTensor`].
const fn to_weight_tensor(tensor: SafetensorsTensor) -> WeightTensor {
    WeightTensor {
        fd: tensor.fd,
        off: tensor.off,
        size: tensor.size,
        dtype: tensor.dtype,
        shape: tensor.shape,
        ndim: tensor.ndim,
    }
}

/// Reads a required numeric JSON field from `object`, or returns the `config.json` error text.
fn read_number(object: &Value, key: &str, path: &str) -> Result<f64, String> {
    object
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("{path}: no number {key}"))
}

/// Returns whether an optional JSON field holds boolean `true`.
fn is_true(value: Option<&Value>) -> bool {
    value.and_then(Value::as_bool) == Some(true)
}

/// Validates `dir/config.json` against the exact `d1` LFM3-VL architecture supported by the
/// kernels, returning its language and vision layer schedules or a diagnostic string.
fn parse_config(dir: &Path) -> Result<ParsedConfig, String> {
    let path_buf = dir.join("config.json");
    let path = path_buf.display().to_string();
    let bytes = fs::read(path_buf).map_err(|_| format!("cannot open {path}"))?;
    let root: Value =
        serde_json::from_slice(&bytes).map_err(|err| format!("invalid JSON: {err}"))?;
    if root.get("d1_attention").and_then(Value::as_str) != Some("set") {
        return Err(format!(
            "{path}: not a d1 decision model with d1_attention \"set\""
        ));
    }
    let Some(config) = root.get("text_config") else {
        return Err(format!("{path}: no text_config"));
    };
    let Some(vision) = root.get("vision_config") else {
        return Err(format!("{path}: no vision_config with rope_parameters"));
    };
    let Some(vision_rope) = vision.get("rope_parameters") else {
        return Err(format!("{path}: no vision_config with rope_parameters"));
    };
    let rope = config.get("rope_parameters");
    let (Some(global), Some(sliding)) = (
        rope.and_then(|r| r.get("full_attention")),
        rope.and_then(|r| r.get("sliding_attention")),
    ) else {
        return Err(format!("{path}: no rope_parameters for both layer kinds"));
    };

    let shape: [(&Value, &str, f32); 30] = [
        (config, "hidden_size", LFM3_DIM as f32),
        (config, "num_hidden_layers", LFM3_LAYERS as f32),
        (config, "vocab_size", LFM3_VOCAB as f32),
        (config, "intermediate_size", LFM3_HIDDEN as f32),
        (config, "num_attention_heads", LFM3_HEADS as f32),
        (config, "num_key_value_heads", LFM3_KV_HEADS as f32),
        (config, "head_dim", LFM3_HEAD_DIM as f32),
        (config, "conv_L_cache", LFM3_CONV_WIDTH as f32),
        (config, "sliding_window", LFM3_WINDOW as f32),
        (config, "max_position_embeddings", LFM3_POSITIONS as f32),
        (config, "norm_eps", LFM3_NORM_EPS),
        (global, "rope_theta", GLOBAL_THETA as f32),
        (
            global,
            "partial_rotary_factor",
            (GLOBAL_ROTATED as f64 / SLIDING_ROTATED as f64) as f32,
        ),
        (sliding, "rope_theta", SLIDING_THETA as f32),
        (vision, "hidden_size", LFM3_VISION_WIDTH as f32),
        (vision, "num_hidden_layers", LFM3_VISION_LAYERS as f32),
        (vision, "intermediate_size", LFM3_VISION_HIDDEN as f32),
        (vision, "num_attention_heads", LFM3_VISION_HEADS as f32),
        (vision, "num_key_value_heads", LFM3_VISION_KV_HEADS as f32),
        (vision, "in_channels", LFM3_RGB_CHANNELS as f32),
        (vision, "patch_size", LFM3_PATCH as f32),
        (vision, "spatial_merge_size", LFM3_MERGE as f32),
        (vision, "temporal_patch_size", LFM3_FRAMES as f32),
        (vision, "conv_kernel_size", VISION_FILTER as f32),
        (vision, "norm_eps", VISION_NORM_EPS),
        (vision_rope, "rope_theta", VISION_THETA as f32),
        (&root, "downsample_factor", LFM3_MERGE as f32),
        (&root, "projector_hidden_size", LFM3_PROJECTOR_HIDDEN as f32),
        (&root, "projector_layer_norm_eps", PROJECTOR_EPS),
        (&root, "d1_vision_max_pixels", LFM3_IMAGE_MAX_PIXELS as f32),
    ];
    for (object, key, expected) in shape {
        let got = read_number(object, key, &path)? as f32;
        // Every expected shape constant is strictly positive and finite, so bit equality matches
        // IEEE-754 float equality without triggering signed-zero ambiguity.
        if got.to_bits() != expected.to_bits() {
            return Err(format!("{path}: {key} is not {expected}"));
        }
    }

    if !is_true(config.get("use_sandwich_norm"))
        || !is_true(config.get("tie_word_embeddings"))
        || is_true(config.get("conv_bias"))
    {
        return Err(format!(
            "{path}: not sandwich norms, a tied output head and convolutions without bias"
        ));
    }
    let rope_type = vision_rope.get("rope_type").and_then(Value::as_str);
    let activation = root.get("projector_hidden_act").and_then(Value::as_str);
    if rope_type != Some("axial")
        || activation != Some("gelu")
        || !is_true(root.get("projector_bias"))
    {
        return Err(format!(
            "{path}: not the vision tower's axial RoPE and a projector with biases and GELU"
        ));
    }

    let Some(vision_kinds) = vision
        .get("layer_types")
        .and_then(Value::as_array)
        .filter(|arr| arr.len() == LFM3_VISION_LAYERS)
    else {
        return Err(format!(
            "{path}: vision_config's layer_types does not list {LFM3_VISION_LAYERS} layers"
        ));
    };
    let mut vision_attends = [false; LFM3_VISION_LAYERS];
    for (slot, entry) in vision_attends.iter_mut().zip(vision_kinds) {
        match entry.as_str() {
            Some("conv") => *slot = false,
            Some("full_attention") => *slot = true,
            Some(other) => return Err(format!("{path}: vision layer type {other}")),
            None => return Err(format!("{path}: vision layer type that is no string")),
        }
    }

    let Some(text_kinds) = config
        .get("layer_types")
        .and_then(Value::as_array)
        .filter(|arr| arr.len() == LFM3_LAYERS)
    else {
        return Err(format!(
            "{path}: layer_types does not list {LFM3_LAYERS} layers"
        ));
    };
    let mut text_layers = [LayerKind::Conv; LFM3_LAYERS];
    for (slot, entry) in text_layers.iter_mut().zip(text_kinds) {
        let Some(kind) = entry.as_str() else {
            return Err(format!("{path}: layer_types holds a non-string"));
        };
        *slot = match kind {
            "conv" => LayerKind::Conv,
            "sliding_attention" => LayerKind::Sliding,
            "full_attention" => LayerKind::Global,
            other => return Err(format!("{path}: layer type {other}")),
        };
    }

    Ok(ParsedConfig {
        text_layers,
        vision_attends,
    })
}

/// Fetches a tensor by exact full name from `checkpoint`.
///
/// # Safety
/// `checkpoint` must point to a live [`TensorIndex`].
unsafe fn get_tensor(checkpoint: *const TensorIndex, full_name: &str) -> SafetensorsTensor {
    let c_name = CString::new(full_name).unwrap_or_else(|_| die_msg("invalid tensor name"));
    // SAFETY: `checkpoint` is live and `%s` matches the single NUL-terminated argument.
    unsafe { tensor_index_get(checkpoint, c"%s".as_ptr(), c_name.as_ptr()) }
}

/// Registers the BF16 matrix named `model.{name}.weight` into `group` for aligned direct I/O.
///
/// # Safety
/// `checkpoint` and `group` must be live, and `line` must remain at a stable address.
unsafe fn add_matrix(
    checkpoint: *const TensorIndex,
    group: *mut WeightGroup,
    line: *mut Lin,
    name: &str,
) {
    // SAFETY: Caller guarantees `checkpoint`, `group`, and stable `line`.
    unsafe {
        let tensor = get_tensor(checkpoint, &format!("model.{name}.weight"));
        if tensor.dtype != c_int::from(b'b') || tensor.ndim != 2 {
            die_msg(&format!("{name}: not a BF16 matrix"));
        }
        *line = Lin {
            w: EMPTY_BUF,
            n: tensor.shape[0] as c_int,
            k: tensor.shape[1] as c_int,
        };
        weight_group_add_tensor(group, &raw mut (*line).w, to_weight_tensor(tensor), 1);
    }
}

/// Registers the FP32-converted vector `model.{name}.weight` into `group`.
///
/// # Safety
/// `checkpoint` and `group` must be live, and `target` must remain at a stable address.
unsafe fn add_vector(
    checkpoint: *const TensorIndex,
    group: *mut WeightGroup,
    target: *mut Buf,
    name: &str,
) {
    // SAFETY: Caller guarantees `checkpoint`, `group`, and stable `target`.
    unsafe {
        let tensor = get_tensor(checkpoint, &format!("model.{name}.weight"));
        weight_group_add_vector(group, target, to_weight_tensor(tensor), 0.0, 0);
    }
}

/// Registers the FP32-converted bias vector `model.{name}.bias` into `group`.
///
/// # Safety
/// `checkpoint` and `group` must be live, and `target` must remain at a stable address.
unsafe fn add_bias(
    checkpoint: *const TensorIndex,
    group: *mut WeightGroup,
    target: *mut Buf,
    name: &str,
) {
    // SAFETY: Caller guarantees `checkpoint`, `group`, and stable `target`.
    unsafe {
        let tensor = get_tensor(checkpoint, &format!("model.{name}.bias"));
        weight_group_add_vector(group, target, to_weight_tensor(tensor), 0.0, 0);
    }
}

/// Generates RoPE inverse frequencies `theta^(-2i / dim)` in FP32 inside `buffer`.
///
/// # Safety
/// `parameters` must point to a readable [`Frequencies`] struct and `(*buffer).ptr` must hold
/// `count` writable aligned `f32` values.
unsafe extern "C" fn fill_inv_freq(buffer: *mut Buf, parameters: *const c_void) {
    // SAFETY: `parameters` was copied with 16-byte alignment; GPU buffers are page-aligned.
    unsafe {
        let freq = *parameters.cast::<Frequencies>();
        let count = freq.count as usize;
        let out = core::slice::from_raw_parts_mut((*buffer).ptr.cast::<f32>(), count);
        let base = freq.theta as f32;
        let dim = freq.dim as f32;
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = 1.0_f32 / base.powf((2 * i) as f32 / dim);
        }
    }
}

/// Registers every tensor and generated RoPE table of the language model into `group`.
///
/// # Safety
/// `checkpoint`, `group`, and `bufs` must be live, with `bufs` pinned at a stable address.
unsafe fn add_text_weights(
    checkpoint: *const TensorIndex,
    group: *mut WeightGroup,
    bufs: *mut Lfm3WeightBuffers,
) {
    // SAFETY: Uses raw field projections into `bufs` without forming `&mut Lfm3WeightBuffers`.
    unsafe {
        let layers_ptr = (&raw mut (*bufs).layers).cast::<Layer>();
        for l in 0..LFM3_LAYERS {
            let y = layers_ptr.add(l);
            let prefix = format!("language_model.layers.{l}");
            add_vector(
                checkpoint,
                group,
                &raw mut (*y).operator_norm,
                &format!("{prefix}.operator_norm"),
            );
            add_vector(
                checkpoint,
                group,
                &raw mut (*y).post_operator_norm,
                &format!("{prefix}.post_operator_norm"),
            );
            add_vector(
                checkpoint,
                group,
                &raw mut (*y).ffn_norm,
                &format!("{prefix}.ffn_norm"),
            );
            add_vector(
                checkpoint,
                group,
                &raw mut (*y).post_ffn_norm,
                &format!("{prefix}.post_ffn_norm"),
            );
            if (*y).kind == LayerKind::Conv {
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).in_proj,
                    &format!("{prefix}.conv.in_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).out_proj,
                    &format!("{prefix}.conv.out_proj"),
                );
                add_vector(
                    checkpoint,
                    group,
                    &raw mut (*y).conv,
                    &format!("{prefix}.conv.conv"),
                );
            } else {
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).q,
                    &format!("{prefix}.self_attn.q_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).k,
                    &format!("{prefix}.self_attn.k_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).v,
                    &format!("{prefix}.self_attn.v_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).gate,
                    &format!("{prefix}.self_attn.gate_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).o,
                    &format!("{prefix}.self_attn.o_proj"),
                );
                add_vector(
                    checkpoint,
                    group,
                    &raw mut (*y).q_norm,
                    &format!("{prefix}.self_attn.q_norm"),
                );
                add_vector(
                    checkpoint,
                    group,
                    &raw mut (*y).k_norm,
                    &format!("{prefix}.self_attn.k_norm"),
                );
            }
            add_matrix(
                checkpoint,
                group,
                &raw mut (*y).w1,
                &format!("{prefix}.feed_forward.w1"),
            );
            add_matrix(
                checkpoint,
                group,
                &raw mut (*y).w3,
                &format!("{prefix}.feed_forward.w3"),
            );
            add_matrix(
                checkpoint,
                group,
                &raw mut (*y).w2,
                &format!("{prefix}.feed_forward.w2"),
            );
        }

        let table = tensor_index_get(
            checkpoint,
            c"model.language_model.embed_tokens.weight".as_ptr(),
        );
        if table.dtype != c_int::from(b'b')
            || table.shape[0] != LFM3_VOCAB as i64
            || table.shape[1] != LFM3_DIM as i64
        {
            die_msg(&format!(
                "the embedding table is not {LFM3_VOCAB} BF16 rows of {LFM3_DIM}"
            ));
        }
        weight_group_add_tensor(group, &raw mut (*bufs).embed, to_weight_tensor(table), 1);
        add_vector(
            checkpoint,
            group,
            &raw mut (*bufs).final_norm,
            "language_model.embedding_norm",
        );

        let pairs = LFM3_HEAD_DIM / 2;
        let global_freq = Frequencies {
            theta: GLOBAL_THETA,
            count: pairs as c_int,
            dim: LFM3_HEAD_DIM as c_int,
        };
        weight_group_add_generated(
            group,
            &raw mut (*bufs).global_inv_freq,
            pairs * size_of::<f32>(),
            fill_inv_freq,
            (&raw const global_freq).cast::<c_void>(),
            size_of::<Frequencies>(),
        );
        let sliding_freq = Frequencies {
            theta: SLIDING_THETA,
            count: pairs as c_int,
            dim: LFM3_HEAD_DIM as c_int,
        };
        weight_group_add_generated(
            group,
            &raw mut (*bufs).sliding_inv_freq,
            pairs * size_of::<f32>(),
            fill_inv_freq,
            (&raw const sliding_freq).cast::<c_void>(),
            size_of::<Frequencies>(),
        );
    }
}

/// Registers every tensor and axial RoPE table of the vision tower and projector into `group`.
///
/// # Safety
/// `checkpoint`, `group`, and `bufs` must be live, with `bufs` pinned at a stable address.
unsafe fn add_vision_weights(
    checkpoint: *const TensorIndex,
    group: *mut WeightGroup,
    bufs: *mut Lfm3WeightBuffers,
) {
    // SAFETY: Uses raw field projections into `bufs` without forming `&mut Lfm3WeightBuffers`.
    unsafe {
        let layers_ptr = (&raw mut (*bufs).vision_layers).cast::<VisionLayer>();
        for l in 0..LFM3_VISION_LAYERS {
            let y = layers_ptr.add(l);
            let prefix = format!("vision_tower.layers.{l}");
            add_vector(
                checkpoint,
                group,
                &raw mut (*y).operator_norm,
                &format!("{prefix}.operator_norm"),
            );
            add_vector(
                checkpoint,
                group,
                &raw mut (*y).ffn_norm,
                &format!("{prefix}.ffn_norm"),
            );
            if (*y).attends {
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).q,
                    &format!("{prefix}.self_attn.q_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).k,
                    &format!("{prefix}.self_attn.k_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).v,
                    &format!("{prefix}.self_attn.v_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).out_proj,
                    &format!("{prefix}.self_attn.out_proj"),
                );
                add_vector(
                    checkpoint,
                    group,
                    &raw mut (*y).q_norm,
                    &format!("{prefix}.self_attn.q_layernorm"),
                );
                add_vector(
                    checkpoint,
                    group,
                    &raw mut (*y).k_norm,
                    &format!("{prefix}.self_attn.k_layernorm"),
                );
            } else {
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).in_proj,
                    &format!("{prefix}.conv.in_proj"),
                );
                add_matrix(
                    checkpoint,
                    group,
                    &raw mut (*y).out_proj,
                    &format!("{prefix}.conv.out_proj"),
                );
                add_vector(
                    checkpoint,
                    group,
                    &raw mut (*y).filter,
                    &format!("{prefix}.conv.spatial_conv"),
                );
            }
            add_matrix(
                checkpoint,
                group,
                &raw mut (*y).w1,
                &format!("{prefix}.feed_forward.w1"),
            );
            add_matrix(
                checkpoint,
                group,
                &raw mut (*y).w3,
                &format!("{prefix}.feed_forward.w3"),
            );
            add_matrix(
                checkpoint,
                group,
                &raw mut (*y).w2,
                &format!("{prefix}.feed_forward.w2"),
            );
        }

        add_matrix(
            checkpoint,
            group,
            &raw mut (*bufs).patchifier,
            "vision_tower.patchifier",
        );
        add_vector(
            checkpoint,
            group,
            &raw mut (*bufs).patch_norm,
            "vision_tower.embedding_norm",
        );
        add_vector(
            checkpoint,
            group,
            &raw mut (*bufs).projector_norm,
            "multi_modal_projector.layer_norm",
        );
        add_bias(
            checkpoint,
            group,
            &raw mut (*bufs).projector_norm_bias,
            "multi_modal_projector.layer_norm",
        );
        add_matrix(
            checkpoint,
            group,
            &raw mut (*bufs).projector_in,
            "multi_modal_projector.linear_1",
        );
        add_bias(
            checkpoint,
            group,
            &raw mut (*bufs).projector_in_bias,
            "multi_modal_projector.linear_1",
        );
        add_matrix(
            checkpoint,
            group,
            &raw mut (*bufs).projector_out,
            "multi_modal_projector.linear_2",
        );
        add_bias(
            checkpoint,
            group,
            &raw mut (*bufs).projector_out_bias,
            "multi_modal_projector.linear_2",
        );

        let half = LFM3_VISION_HEAD_DIM / 2;
        let vision_freq = Frequencies {
            theta: VISION_THETA,
            count: VISION_ROW_PAIRS as c_int,
            dim: half as c_int,
        };
        weight_group_add_generated(
            group,
            &raw mut (*bufs).vision_inv_freq,
            VISION_ROW_PAIRS * size_of::<f32>(),
            fill_inv_freq,
            (&raw const vision_freq).cast::<c_void>(),
            size_of::<Frequencies>(),
        );
    }
}

// ---- pass buffers ----

/// Returns the padded row count per head in the BF16 attention tensors for `n` rows.
const fn attention_rows(n: usize) -> usize {
    n.next_multiple_of(ATTEND_ROWS) + ATTEND_ROWS
}

/// Returns the logical byte sizes of all 17 [`PassBuffers`] entries for `rows` and `questions`.
const fn count_buffer_bytes(rows: usize, questions: usize) -> [usize; PASS_BUFFERS] {
    let block = if rows < BLOCK_ROWS { rows } else { BLOCK_ROWS };
    let padded = attention_rows(rows);
    let wide = block + CONV_BEFORE;
    [
        rows * LFM3_DIM * FP32_BYTES,
        rows * FP32_BYTES,
        rows * FP32_BYTES,
        (questions + 1) * SPAN_PAIR_BYTES,
        LFM3_HEADS * padded * LFM3_HEAD_DIM * BF16_BYTES,
        LFM3_KV_HEADS * padded * LFM3_HEAD_DIM * BF16_BYTES,
        LFM3_KV_HEADS * padded * LFM3_HEAD_DIM * BF16_BYTES,
        rows * LFM3_HEADS * FP32_BYTES,
        wide * LFM3_DIM * FP32_BYTES,
        wide * CONV_PROJECTION_PARTS * LFM3_DIM * FP32_BYTES,
        block * LFM3_DIM * FP32_BYTES,
        block * LFM3_DIM * FP32_BYTES,
        block * LFM3_HEADS * LFM3_HEAD_DIM * FP32_BYTES,
        block * LFM3_KV_HEADS * LFM3_HEAD_DIM * FP32_BYTES,
        block * LFM3_KV_HEADS * LFM3_HEAD_DIM * FP32_BYTES,
        block * LFM3_HIDDEN * FP32_BYTES,
        block * LFM3_HIDDEN * FP32_BYTES,
    ]
}

/// Returns total page-rounded bytes required for a decision pass over `rows` and `questions`.
fn count_pass_bytes(rows: usize, questions: usize) -> ModelBytes {
    let bytes = count_buffer_bytes(rows, questions);
    let mut total = 0u64;
    for size in bytes {
        // SAFETY: `gpu_round_up_to_pages` is a pure OS page-size rounding helper.
        total += unsafe { gpu_round_up_to_pages(size) } as u64;
    }
    ModelBytes::new(total)
}

/// Allocates `N` required resident GPU buffers into an array, defer-freeing any partial set
/// and returning `None` if an allocation is refused.
///
/// # Safety
/// `gpu` and `work_slot` must point to live objects.
unsafe fn alloc_buffer_set<const N: usize>(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    sizes: [usize; N],
) -> Option<[Buf; N]> {
    let mut raw = [EMPTY_BUF; N];
    // SAFETY: Caller supplies live `gpu` and `work_slot`; cleans up all allocated entries on OOM.
    unsafe {
        for (slot, size) in raw.iter_mut().zip(sizes) {
            *slot = gpu_try_alloc_required(gpu, work_slot, size);
            if slot.size == 0 {
                for allocated in &mut raw {
                    if allocated.size != 0 {
                        gpu_mark_to_free(allocated);
                    }
                }
                return None;
            }
            gpu_set_resident(slot, 1);
        }
        gpu_commit_residency(gpu);
    }
    Some(raw)
}

/// Zeroes rows `n..padded` of every head slice in `qh`, `kh`, and `vh`.
///
/// # Safety
/// `qh`, `kh`, and `vh` must have writable unified-memory pointers covering their head arrays.
unsafe fn zero_attention_tail(
    qh: &Buf,
    kh: &Buf,
    vh: &Buf,
    n: usize,
    heads: (usize, usize, usize),
) {
    let (q_heads, kv_heads, head_dim) = heads;
    let padded = attention_rows(n);
    let row = head_dim * BF16_BYTES;
    let after = (padded - n) * row;
    // SAFETY: Each slice stays strictly inside its `heads * padded * head_dim * 2` buffer.
    unsafe {
        for h in 0..q_heads {
            let offset = (h * padded + n) * row;
            ptr::write_bytes(qh.ptr.add(offset), 0, after);
            if h < kv_heads {
                ptr::write_bytes(kh.ptr.add(offset), 0, after);
                ptr::write_bytes(vh.ptr.add(offset), 0, after);
            }
        }
    }
}

/// Allocates all language decision pass buffers and zeroes attention tail padding rows.
///
/// # Safety
/// `gpu` and `work_slot` must point to live objects.
unsafe fn allocate_pass_buffers(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    n: usize,
    questions: usize,
) -> Option<PassBuffers> {
    let sizes = count_buffer_bytes(n, questions);
    // SAFETY: Caller guarantees `gpu` and `work_slot` are live.
    let [
        x,
        ids,
        groups,
        spans,
        qh,
        kh,
        vh,
        gates,
        normed,
        bcx,
        out,
        projected,
        q,
        k,
        v,
        up,
        gated,
    ] = unsafe { alloc_buffer_set(gpu, work_slot, sizes)? };
    // SAFETY: `qh`, `kh`, and `vh` were just allocated for `attention_rows(n)` rows per head.
    unsafe {
        zero_attention_tail(&qh, &kh, &vh, n, (LFM3_HEADS, LFM3_KV_HEADS, LFM3_HEAD_DIM));
    }
    Some(PassBuffers {
        x,
        ids,
        groups,
        spans,
        qh,
        kh,
        vh,
        gates,
        normed,
        bcx,
        out,
        projected,
        q,
        k,
        v,
        up,
        gated,
    })
}

// ---- GPU synchronization and kernel dispatch ----

/// Records `c.number` in [`LAST_COMMITTED`] and commits `c`.
///
/// # Safety
/// `c` must point to an uncommitted [`GpuCommandBuffer`].
unsafe fn commit_work(c: *mut GpuCommandBuffer) {
    // SAFETY: Single-threaded pass access; writes static via raw pointer without taking `&mut`.
    unsafe {
        ptr::write(&raw mut LAST_COMMITTED, (*c).number);
        gpu_commit(c);
    }
}

/// Non-blocking `PassWait::ready` predicate testing completion of a committed command buffer.
unsafe extern "C" fn committed_finished(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to the live `GpuWaitContext` on the suspended pass's stack.
    unsafe {
        let ctx = &*context.cast::<GpuWaitContext>();
        gpu_has_finished(ctx.gpu, ctx.number)
    }
}

/// Blocking `PassWait::block` callback waiting until a committed command buffer finishes.
unsafe extern "C" fn committed_wait(context: *mut c_void) {
    // SAFETY: `context` points to the live `GpuWaitContext` on the suspended pass's stack.
    unsafe {
        let ctx = &*context.cast::<GpuWaitContext>();
        gpu_wait_until_finished(ctx.gpu, ctx.number);
    }
}

/// Waits for GPU work committed by the current pass (yielding inside a cooperative pass, or
/// calling `gpu_sync` outside passes).
///
/// # Safety
/// `gpu` must be null or point to a live [`Gpu`].
unsafe fn wait_for_work(gpu: *mut Gpu) {
    if gpu.is_null() {
        return;
    }
    if pass_current().is_null() {
        // SAFETY: `gpu` is live.
        unsafe { gpu_sync(gpu) };
        return;
    }
    // SAFETY: Reads swapped per-pass static without forming a Rust reference; `ctx` stays alive
    // on this pass's stack for the entire `pass_wait` suspension.
    unsafe {
        let last = ptr::read(&raw const LAST_COMMITTED);
        if last != 0 {
            let mut ctx = GpuWaitContext { gpu, number: last };
            let wait = PassWait {
                ready: Some(committed_finished),
                block: Some(committed_wait),
                context: (&raw mut ctx).cast::<c_void>(),
                kind: PASS_WAIT_GPU,
                notify: None,
            };
            pass_wait(&raw const wait);
        }
        gpu_check_finished(gpu);
    }
}

/// Returns the byte offset of row `r` in a contiguous array of `LFM3_DIM` FP32 rows.
const fn row_bytes(r: usize) -> usize {
    r * LFM3_DIM * FP32_BYTES
}

/// Returns the number of rows in the block starting at `first` within `n` total rows.
const fn block_rows(first: usize, n: usize) -> usize {
    let left = n - first;
    if left < BLOCK_ROWS { left } else { BLOCK_ROWS }
}

impl LayerRunner {
    /// Encodes `y = x W^T` via `mm_bf16` for `m` rows.
    ///
    /// # Safety
    /// `c`, `w`, `x.buf`, and `y.buf` must point to valid live GPU objects sized for `m`.
    unsafe fn multiply(
        self,
        c: *mut GpuCommandBuffer,
        w: *const Lin,
        m: usize,
        x: RowView,
        y: RowView,
    ) {
        // SAFETY: Caller supplies valid open command buffer and resident matrix descriptors.
        unsafe {
            let n = (*w).n as u32;
            let k = (*w).k as u32;
            let params = ProductParams {
                m: m as u32,
                n,
                k,
                round: 0,
                lda: x.stride as u32,
                ldy: y.stride as u32,
            };
            gpu_select_kernel(c, self.kernels.mm_bf16);
            gpu_bind_buffer(c, 0, &raw const (*w).w, 0);
            gpu_bind_buffer(c, 2, x.buf, x.off);
            gpu_bind_buffer(c, 3, y.buf, y.off);
            gpu_copy_bytes(
                c,
                4,
                (&raw const params).cast::<c_void>(),
                size_of::<ProductParams>(),
            );
            let tiles_n = n.div_ceil(MM_TILE_N);
            let tiles_m = (m as u32).div_ceil(MM_TILE_M);
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        }
    }

    /// Encodes `y = RMSNorm(x) * w` over `m` language rows of `LFM3_DIM` FP32 values.
    ///
    /// # Safety
    /// `c`, `x.buf`, `w`, and `y.buf` must point to live GPU objects sized for `m` rows.
    unsafe fn normalize(
        self,
        c: *mut GpuCommandBuffer,
        x: BufOffset,
        w: *const Buf,
        y: BufOffset,
        m: usize,
    ) {
        let params = NormParams {
            n: LFM3_DIM as u32,
            eps: LFM3_NORM_EPS,
        };
        // SAFETY: Caller guarantees valid command buffer and buffers.
        unsafe {
            gpu_select_kernel(c, self.kernels.norm);
            gpu_bind_buffer(c, 0, x.buf, x.off);
            gpu_bind_buffer(c, 1, w, 0);
            gpu_bind_buffer(c, 2, y.buf, y.off);
            gpu_copy_bytes(
                c,
                3,
                (&raw const params).cast::<c_void>(),
                size_of::<NormParams>(),
            );
            gpu_run_kernel(c, m as u32, 1, 1, ROW_THREADS as u32, 1, 1);
        }
    }

    /// Encodes sandwich residual `x += RMSNorm(y) * w` over `m` language rows.
    ///
    /// # Safety
    /// `c`, `x.buf`, `y`, and `w` must point to live GPU objects sized for `m` rows.
    unsafe fn add_normalized(
        self,
        c: *mut GpuCommandBuffer,
        x: BufOffset,
        y: *const Buf,
        w: *const Buf,
        m: usize,
    ) {
        let params = NormParams {
            n: LFM3_DIM as u32,
            eps: LFM3_NORM_EPS,
        };
        // SAFETY: Caller guarantees valid command buffer and buffers.
        unsafe {
            gpu_select_kernel(c, self.kernels.norm_add);
            gpu_bind_buffer(c, 0, x.buf, x.off);
            gpu_bind_buffer(c, 1, y, 0);
            gpu_bind_buffer(c, 2, w, 0);
            gpu_copy_bytes(
                c,
                3,
                (&raw const params).cast::<c_void>(),
                size_of::<NormParams>(),
            );
            gpu_run_kernel(c, m as u32, 1, 1, ROW_THREADS as u32, 1, 1);
        }
    }

    /// Encodes layer `y`'s gated short convolution over `n` rows in blocks of `BLOCK_ROWS`.
    ///
    /// # Safety
    /// `c`, `y`, and `b` must reference live resident GPU resources sized for `n` rows.
    unsafe fn run_conv(self, c: *mut GpuCommandBuffer, y: *const Layer, b: &PassBuffers, n: usize) {
        let mut before = 0usize;
        let mut first = 0usize;
        // SAFETY: Caller supplies valid layer weights and pass workspace sized for `n`.
        unsafe {
            while first < n {
                let m = block_rows(first, n);
                let kept = first.min(CONV_BEFORE);
                if kept > 0 {
                    let count = (kept * LFM3_DIM) as u32;
                    gpu_select_kernel(c, self.kernels.copy);
                    gpu_bind_buffer(
                        c,
                        0,
                        &raw const b.normed,
                        row_bytes(before + BLOCK_ROWS - kept),
                    );
                    gpu_bind_buffer(c, 1, &raw const b.normed, 0);
                    gpu_copy_bytes(c, 2, (&raw const count).cast::<c_void>(), size_of::<u32>());
                    gpu_run_kernel(
                        c,
                        count.div_ceil(ROW_THREADS as u32),
                        1,
                        1,
                        ROW_THREADS as u32,
                        1,
                        1,
                    );
                }
                before = kept;
                self.normalize(
                    c,
                    BufOffset {
                        buf: &raw const b.x,
                        off: row_bytes(first),
                    },
                    &raw const (*y).operator_norm,
                    BufOffset {
                        buf: &raw const b.normed,
                        off: row_bytes(before),
                    },
                    m,
                );
                self.multiply(
                    c,
                    &raw const (*y).in_proj,
                    before + m,
                    RowView {
                        buf: &raw const b.normed,
                        off: 0,
                        stride: LFM3_DIM,
                    },
                    RowView {
                        buf: &raw const b.bcx,
                        off: 0,
                        stride: CONV_PROJECTION_PARTS * LFM3_DIM,
                    },
                );
                let params = ConvParams {
                    dim: LFM3_DIM as u32,
                    width: LFM3_CONV_WIDTH as u32,
                    before: before as u32,
                };
                gpu_select_kernel(c, self.kernels.conv);
                gpu_bind_buffer(c, 0, &raw const b.bcx, 0);
                gpu_bind_buffer(c, 1, &raw const (*y).conv, 0);
                gpu_bind_buffer(c, 2, &raw const b.out, 0);
                gpu_copy_bytes(
                    c,
                    3,
                    (&raw const params).cast::<c_void>(),
                    size_of::<ConvParams>(),
                );
                gpu_run_kernel(
                    c,
                    (LFM3_DIM / ROW_THREADS) as u32,
                    m as u32,
                    1,
                    ROW_THREADS as u32,
                    1,
                    1,
                );
                self.multiply(
                    c,
                    &raw const (*y).out_proj,
                    m,
                    RowView {
                        buf: &raw const b.out,
                        off: 0,
                        stride: LFM3_DIM,
                    },
                    RowView {
                        buf: &raw const b.projected,
                        off: 0,
                        stride: LFM3_DIM,
                    },
                );
                self.add_normalized(
                    c,
                    BufOffset {
                        buf: &raw const b.x,
                        off: row_bytes(first),
                    },
                    &raw const b.projected,
                    &raw const (*y).post_operator_norm,
                    m,
                );
                first += BLOCK_ROWS;
            }
        }
    }

    /// Encodes layer `y`'s sliding or global set attention over `n` rows (`state` leading rows).
    ///
    /// # Safety
    /// `c`, `y`, and `b` must reference live resident GPU resources sized for `n` rows.
    unsafe fn run_attention(
        self,
        c: *mut GpuCommandBuffer,
        y: *const Layer,
        b: &PassBuffers,
        n: usize,
        state: usize,
    ) {
        // SAFETY: Caller supplies valid layer weights and pass workspace sized for `n`.
        unsafe {
            let sliding = (*y).kind == LayerKind::Sliding;
            let padded = attention_rows(n) as u32;
            let inv_freq = if sliding {
                &raw const (*self.bufs).sliding_inv_freq
            } else {
                &raw const (*self.bufs).global_inv_freq
            };
            let rotated = if sliding {
                SLIDING_ROTATED
            } else {
                GLOBAL_ROTATED
            } as u32;

            let mut first = 0usize;
            while first < n {
                let m = block_rows(first, n);
                self.normalize(
                    c,
                    BufOffset {
                        buf: &raw const b.x,
                        off: row_bytes(first),
                    },
                    &raw const (*y).operator_norm,
                    BufOffset {
                        buf: &raw const b.normed,
                        off: 0,
                    },
                    m,
                );
                let normed = RowView {
                    buf: &raw const b.normed,
                    off: 0,
                    stride: LFM3_DIM,
                };
                self.multiply(
                    c,
                    &raw const (*y).q,
                    m,
                    normed,
                    RowView {
                        buf: &raw const b.q,
                        off: 0,
                        stride: LFM3_HEADS * LFM3_HEAD_DIM,
                    },
                );
                self.multiply(
                    c,
                    &raw const (*y).k,
                    m,
                    normed,
                    RowView {
                        buf: &raw const b.k,
                        off: 0,
                        stride: LFM3_KV_HEADS * LFM3_HEAD_DIM,
                    },
                );
                self.multiply(
                    c,
                    &raw const (*y).v,
                    m,
                    normed,
                    RowView {
                        buf: &raw const b.v,
                        off: 0,
                        stride: LFM3_KV_HEADS * LFM3_HEAD_DIM,
                    },
                );
                self.multiply(
                    c,
                    &raw const (*y).gate,
                    m,
                    normed,
                    RowView {
                        buf: &raw const b.gates,
                        off: first * LFM3_HEADS * FP32_BYTES,
                        stride: LFM3_HEADS,
                    },
                );
                let heads = HeadsParams {
                    rows: m as u32,
                    first: first as u32,
                    padded,
                    rotated,
                    eps: LFM3_NORM_EPS,
                };
                gpu_select_kernel(c, self.kernels.heads);
                gpu_bind_buffer(c, 0, &raw const b.q, 0);
                gpu_bind_buffer(c, 1, &raw const b.k, 0);
                gpu_bind_buffer(c, 2, &raw const b.v, 0);
                gpu_bind_buffer(c, 3, &raw const (*y).q_norm, 0);
                gpu_bind_buffer(c, 4, &raw const (*y).k_norm, 0);
                gpu_bind_buffer(c, 5, inv_freq, 0);
                gpu_bind_buffer(c, 6, &raw const b.qh, 0);
                gpu_bind_buffer(c, 7, &raw const b.kh, 0);
                gpu_bind_buffer(c, 8, &raw const b.vh, 0);
                gpu_copy_bytes(
                    c,
                    9,
                    (&raw const heads).cast::<c_void>(),
                    size_of::<HeadsParams>(),
                );
                gpu_run_kernel(c, HEAD_GROUPS, m as u32, 1, HEAD_THREADS, 1, 1);
                first += BLOCK_ROWS;
            }

            let window = if sliding { LFM3_WINDOW as u32 } else { 0 };
            let mut first = 0usize;
            while first < n {
                let m = block_rows(first, n);
                let attend = AttendParams {
                    rows: n as u32,
                    first: first as u32,
                    block_rows: m as u32,
                    padded,
                    state: state as u32,
                    window,
                };
                gpu_select_kernel(c, self.kernels.attend);
                gpu_bind_buffer(c, 0, &raw const b.qh, 0);
                gpu_bind_buffer(c, 1, &raw const b.kh, 0);
                gpu_bind_buffer(c, 2, &raw const b.vh, 0);
                gpu_bind_buffer(c, 3, &raw const b.gates, first * LFM3_HEADS * FP32_BYTES);
                gpu_bind_buffer(c, 4, &raw const b.groups, 0);
                gpu_bind_buffer(c, 5, &raw const b.spans, 0);
                gpu_bind_buffer(c, 6, &raw const b.out, 0);
                gpu_copy_bytes(
                    c,
                    7,
                    (&raw const attend).cast::<c_void>(),
                    size_of::<AttendParams>(),
                );
                gpu_run_kernel(
                    c,
                    (m as u32).div_ceil(ATTEND_ROWS as u32) * LFM3_HEADS as u32,
                    1,
                    1,
                    ATTEND_THREADS,
                    1,
                    1,
                );
                self.multiply(
                    c,
                    &raw const (*y).o,
                    m,
                    RowView {
                        buf: &raw const b.out,
                        off: 0,
                        stride: LFM3_DIM,
                    },
                    RowView {
                        buf: &raw const b.projected,
                        off: 0,
                        stride: LFM3_DIM,
                    },
                );
                self.add_normalized(
                    c,
                    BufOffset {
                        buf: &raw const b.x,
                        off: row_bytes(first),
                    },
                    &raw const b.projected,
                    &raw const (*y).post_operator_norm,
                    m,
                );
                first += BLOCK_ROWS;
            }
        }
    }

    /// Encodes layer `y`'s SwiGLU feed-forward block over `n` rows in blocks of `BLOCK_ROWS`.
    ///
    /// # Safety
    /// `c`, `y`, and `b` must reference live resident GPU resources sized for `n` rows.
    unsafe fn run_feed_forward(
        self,
        c: *mut GpuCommandBuffer,
        y: *const Layer,
        b: &PassBuffers,
        n: usize,
    ) {
        let mut first = 0usize;
        // SAFETY: Caller supplies valid layer weights and pass workspace sized for `n`.
        unsafe {
            while first < n {
                let m = block_rows(first, n);
                self.normalize(
                    c,
                    BufOffset {
                        buf: &raw const b.x,
                        off: row_bytes(first),
                    },
                    &raw const (*y).ffn_norm,
                    BufOffset {
                        buf: &raw const b.normed,
                        off: 0,
                    },
                    m,
                );
                let normed = RowView {
                    buf: &raw const b.normed,
                    off: 0,
                    stride: LFM3_DIM,
                };
                self.multiply(
                    c,
                    &raw const (*y).w1,
                    m,
                    normed,
                    RowView {
                        buf: &raw const b.gated,
                        off: 0,
                        stride: LFM3_HIDDEN,
                    },
                );
                self.multiply(
                    c,
                    &raw const (*y).w3,
                    m,
                    normed,
                    RowView {
                        buf: &raw const b.up,
                        off: 0,
                        stride: LFM3_HIDDEN,
                    },
                );
                gpu_select_kernel(c, self.kernels.swiglu);
                gpu_bind_buffer(c, 0, &raw const b.gated, 0);
                gpu_bind_buffer(c, 1, &raw const b.up, 0);
                gpu_bind_buffer(c, 2, &raw const b.gated, 0);
                gpu_run_kernel(
                    c,
                    (m * LFM3_HIDDEN / ROW_THREADS) as u32,
                    1,
                    1,
                    ROW_THREADS as u32,
                    1,
                    1,
                );
                self.multiply(
                    c,
                    &raw const (*y).w2,
                    m,
                    RowView {
                        buf: &raw const b.gated,
                        off: 0,
                        stride: LFM3_HIDDEN,
                    },
                    RowView {
                        buf: &raw const b.projected,
                        off: 0,
                        stride: LFM3_DIM,
                    },
                );
                self.add_normalized(
                    c,
                    BufOffset {
                        buf: &raw const b.x,
                        off: row_bytes(first),
                    },
                    &raw const b.projected,
                    &raw const (*y).post_ffn_norm,
                    m,
                );
                first += BLOCK_ROWS;
            }
        }
    }

    /// Encodes `y = RMSNorm(x) * w` over `n` vision patch rows of `LFM3_VISION_WIDTH` floats.
    ///
    /// # Safety
    /// `c`, `x`, `w`, and `y` must reference live GPU objects sized for `n` patches.
    unsafe fn normalize_patches(
        self,
        c: *mut GpuCommandBuffer,
        x: *const Buf,
        w: *const Buf,
        y: *const Buf,
        n: usize,
    ) {
        let params = NormParams {
            n: LFM3_VISION_WIDTH as u32,
            eps: VISION_NORM_EPS,
        };
        // SAFETY: Caller supplies live buffers and open command buffer.
        unsafe {
            gpu_select_kernel(c, self.kernels.norm);
            gpu_bind_buffer(c, 0, x, 0);
            gpu_bind_buffer(c, 1, w, 0);
            gpu_bind_buffer(c, 2, y, 0);
            gpu_copy_bytes(
                c,
                3,
                (&raw const params).cast::<c_void>(),
                size_of::<NormParams>(),
            );
            gpu_run_kernel(c, n as u32, 1, 1, ROW_THREADS as u32, 1, 1);
        }
    }

    /// Encodes residual `x += y` over `n` vision patch rows of `LFM3_VISION_WIDTH` floats.
    ///
    /// # Safety
    /// `c`, `x`, and `y` must reference live GPU objects sized for `n` patches.
    unsafe fn add_patches(self, c: *mut GpuCommandBuffer, x: *const Buf, y: *const Buf, n: usize) {
        // SAFETY: Caller supplies live buffers and open command buffer.
        unsafe {
            gpu_select_kernel(c, self.kernels.vision_add);
            gpu_bind_buffer(c, 0, x, 0);
            gpu_bind_buffer(c, 1, y, 0);
            gpu_run_kernel(
                c,
                (n * LFM3_VISION_WIDTH / ROW_THREADS) as u32,
                1,
                1,
                ROW_THREADS as u32,
                1,
                1,
            );
        }
    }

    /// Encodes one vision tower layer (spatial convolution or axial attention plus SwiGLU FFN)
    /// over `n` patches arranged in `grid = (grid_w, grid_h)`.
    ///
    /// # Safety
    /// `c`, `y`, and `b` must reference live resident GPU resources sized for `n` patches.
    unsafe fn run_vision_layer(
        self,
        c: *mut GpuCommandBuffer,
        y: *const VisionLayer,
        b: &VisionBuffers,
        n: usize,
        grid: (usize, usize),
    ) {
        let (grid_w, grid_h) = grid;
        let width = LFM3_VISION_WIDTH;
        let normed = RowView {
            buf: &raw const b.normed,
            off: 0,
            stride: width,
        };
        // SAFETY: Caller supplies valid vision layer weights and buffers sized for `n`.
        unsafe {
            self.normalize_patches(
                c,
                &raw const b.x,
                &raw const (*y).operator_norm,
                &raw const b.normed,
                n,
            );
            if (*y).attends {
                let padded = attention_rows(n) as u32;
                self.multiply(
                    c,
                    &raw const (*y).q,
                    n,
                    normed,
                    RowView {
                        buf: &raw const b.q,
                        off: 0,
                        stride: LFM3_VISION_HEADS * LFM3_VISION_HEAD_DIM,
                    },
                );
                self.multiply(
                    c,
                    &raw const (*y).k,
                    n,
                    normed,
                    RowView {
                        buf: &raw const b.k,
                        off: 0,
                        stride: LFM3_VISION_KV_HEADS * LFM3_VISION_HEAD_DIM,
                    },
                );
                self.multiply(
                    c,
                    &raw const (*y).v,
                    n,
                    normed,
                    RowView {
                        buf: &raw const b.v,
                        off: 0,
                        stride: LFM3_VISION_KV_HEADS * LFM3_VISION_HEAD_DIM,
                    },
                );
                let heads = VisionHeadsParams {
                    rows: n as u32,
                    padded,
                    grid_w: grid_w as u32,
                    eps: VISION_NORM_EPS,
                };
                gpu_select_kernel(c, self.kernels.vision_heads);
                gpu_bind_buffer(c, 0, &raw const b.q, 0);
                gpu_bind_buffer(c, 1, &raw const b.k, 0);
                gpu_bind_buffer(c, 2, &raw const b.v, 0);
                gpu_bind_buffer(c, 3, &raw const (*y).q_norm, 0);
                gpu_bind_buffer(c, 4, &raw const (*y).k_norm, 0);
                gpu_bind_buffer(c, 5, &raw const (*self.bufs).vision_inv_freq, 0);
                gpu_bind_buffer(c, 6, &raw const b.qh, 0);
                gpu_bind_buffer(c, 7, &raw const b.kh, 0);
                gpu_bind_buffer(c, 8, &raw const b.vh, 0);
                gpu_copy_bytes(
                    c,
                    9,
                    (&raw const heads).cast::<c_void>(),
                    size_of::<VisionHeadsParams>(),
                );
                gpu_run_kernel(
                    c,
                    VISION_HEAD_GROUPS,
                    n as u32,
                    1,
                    VISION_HEAD_THREADS,
                    1,
                    1,
                );

                let attend = VisionAttendParams {
                    rows: n as u32,
                    padded,
                };
                gpu_select_kernel(c, self.kernels.vision_attend);
                gpu_bind_buffer(c, 0, &raw const b.qh, 0);
                gpu_bind_buffer(c, 1, &raw const b.kh, 0);
                gpu_bind_buffer(c, 2, &raw const b.vh, 0);
                gpu_bind_buffer(c, 3, &raw const b.out, 0);
                gpu_copy_bytes(
                    c,
                    4,
                    (&raw const attend).cast::<c_void>(),
                    size_of::<VisionAttendParams>(),
                );
                gpu_run_kernel(
                    c,
                    (n as u32).div_ceil(ATTEND_ROWS as u32) * LFM3_VISION_HEADS as u32,
                    1,
                    1,
                    ATTEND_THREADS,
                    1,
                    1,
                );
            } else {
                self.multiply(
                    c,
                    &raw const (*y).in_proj,
                    n,
                    normed,
                    RowView {
                        buf: &raw const b.bcx,
                        off: 0,
                        stride: CONV_PROJECTION_PARTS * width,
                    },
                );
                let conv = VisionConvParams {
                    dim: width as u32,
                    grid_w: grid_w as u32,
                    grid_h: grid_h as u32,
                };
                gpu_select_kernel(c, self.kernels.vision_conv);
                gpu_bind_buffer(c, 0, &raw const b.bcx, 0);
                gpu_bind_buffer(c, 1, &raw const (*y).filter, 0);
                gpu_bind_buffer(c, 2, &raw const b.out, 0);
                gpu_copy_bytes(
                    c,
                    3,
                    (&raw const conv).cast::<c_void>(),
                    size_of::<VisionConvParams>(),
                );
                gpu_run_kernel(
                    c,
                    (width / ROW_THREADS) as u32,
                    n as u32,
                    1,
                    ROW_THREADS as u32,
                    1,
                    1,
                );
            }

            self.multiply(
                c,
                &raw const (*y).out_proj,
                n,
                RowView {
                    buf: &raw const b.out,
                    off: 0,
                    stride: width,
                },
                RowView {
                    buf: &raw const b.projected,
                    off: 0,
                    stride: width,
                },
            );
            self.add_patches(c, &raw const b.x, &raw const b.projected, n);

            self.normalize_patches(
                c,
                &raw const b.x,
                &raw const (*y).ffn_norm,
                &raw const b.normed,
                n,
            );
            self.multiply(
                c,
                &raw const (*y).w1,
                n,
                normed,
                RowView {
                    buf: &raw const b.gated,
                    off: 0,
                    stride: LFM3_VISION_HIDDEN,
                },
            );
            self.multiply(
                c,
                &raw const (*y).w3,
                n,
                normed,
                RowView {
                    buf: &raw const b.up,
                    off: 0,
                    stride: LFM3_VISION_HIDDEN,
                },
            );
            gpu_select_kernel(c, self.kernels.swiglu);
            gpu_bind_buffer(c, 0, &raw const b.gated, 0);
            gpu_bind_buffer(c, 1, &raw const b.up, 0);
            gpu_bind_buffer(c, 2, &raw const b.gated, 0);
            gpu_run_kernel(
                c,
                (n * LFM3_VISION_HIDDEN / ROW_THREADS) as u32,
                1,
                1,
                ROW_THREADS as u32,
                1,
                1,
            );
            self.multiply(
                c,
                &raw const (*y).w2,
                n,
                RowView {
                    buf: &raw const b.gated,
                    off: 0,
                    stride: LFM3_VISION_HIDDEN,
                },
                RowView {
                    buf: &raw const b.projected,
                    off: 0,
                    stride: width,
                },
            );
            self.add_patches(c, &raw const b.x, &raw const b.projected, n);
        }
    }

    /// Encodes the multimodal projector (patch LayerNorm, 2x2 merge, linear + GELU, linear).
    ///
    /// # Safety
    /// `c` and `b` must reference live resident GPU resources sized for `n` patches.
    unsafe fn run_projector(self, c: *mut GpuCommandBuffer, b: &VisionBuffers, n: usize) {
        let tokens = n / (LFM3_MERGE * LFM3_MERGE);
        let tokens_u32 = tokens as u32;
        let hidden = LFM3_PROJECTOR_HIDDEN as u32;
        let dim = LFM3_DIM as u32;
        let norm = NormParams {
            n: LFM3_VISION_WIDTH as u32,
            eps: PROJECTOR_EPS,
        };
        // SAFETY: Caller supplies live projector weights and buffers sized for `n` patches.
        unsafe {
            gpu_select_kernel(c, self.kernels.layer_norm);
            gpu_bind_buffer(c, 0, &raw const b.x, 0);
            gpu_bind_buffer(c, 1, &raw const (*self.bufs).projector_norm, 0);
            gpu_bind_buffer(c, 2, &raw const (*self.bufs).projector_norm_bias, 0);
            gpu_bind_buffer(c, 3, &raw const b.normed, 0);
            gpu_copy_bytes(
                c,
                4,
                (&raw const norm).cast::<c_void>(),
                size_of::<NormParams>(),
            );
            gpu_run_kernel(c, n as u32, 1, 1, ROW_THREADS as u32, 1, 1);

            // Consecutive rows already hold each 2x2 square of patches, so stride `JOINED_WIDTH`
            // reads the merged squares directly without copying.
            self.multiply(
                c,
                &raw const (*self.bufs).projector_in,
                tokens,
                RowView {
                    buf: &raw const b.normed,
                    off: 0,
                    stride: JOINED_WIDTH,
                },
                RowView {
                    buf: &raw const b.hidden,
                    off: 0,
                    stride: LFM3_PROJECTOR_HIDDEN,
                },
            );
            gpu_select_kernel(c, self.kernels.bias_gelu);
            gpu_bind_buffer(c, 0, &raw const b.hidden, 0);
            gpu_bind_buffer(c, 1, &raw const (*self.bufs).projector_in_bias, 0);
            gpu_copy_bytes(c, 2, (&raw const hidden).cast::<c_void>(), size_of::<u32>());
            gpu_run_kernel(
                c,
                tokens_u32 * hidden / ROW_THREADS as u32,
                1,
                1,
                ROW_THREADS as u32,
                1,
                1,
            );

            self.multiply(
                c,
                &raw const (*self.bufs).projector_out,
                tokens,
                RowView {
                    buf: &raw const b.hidden,
                    off: 0,
                    stride: LFM3_PROJECTOR_HIDDEN,
                },
                RowView {
                    buf: &raw const b.rows,
                    off: 0,
                    stride: LFM3_DIM,
                },
            );
            gpu_select_kernel(c, self.kernels.add_bias);
            gpu_bind_buffer(c, 0, &raw const b.rows, 0);
            gpu_bind_buffer(c, 1, &raw const (*self.bufs).projector_out_bias, 0);
            gpu_copy_bytes(c, 2, (&raw const dim).cast::<c_void>(), size_of::<u32>());
            gpu_run_kernel(
                c,
                tokens_u32 * dim / ROW_THREADS as u32,
                1,
                1,
                ROW_THREADS as u32,
                1,
                1,
            );
        }
    }
}

// ---- layout and logit readout ----

/// Writes token IDs, question groups, spans, and expanded BF16 media rows into `b`.
///
/// Returns `false` if the question boundaries are invalid, any token exceeds `LFM3_VOCAB - 1`,
/// or the supplied encoded media rows do not match every negative-token position exactly once.
///
/// # Safety
/// `b` must contain writable unified-memory buffers sized for `tokens.len()` and
/// `question_ends.len()`, and any referenced `Media::rows` must hold `th * tw * LFM3_DIM` values.
unsafe fn write_layout(
    b: &PassBuffers,
    tokens: &[c_int],
    state: c_int,
    question_ends: &[c_int],
    media: &[Media],
) -> bool {
    let n = tokens.len();
    let Ok(n_i32) = c_int::try_from(n) else {
        return false;
    };
    if state < 0 || question_ends.last() != Some(&n_i32) {
        return false;
    }
    let state_usize = state as usize;
    // SAFETY: Caller sized `ids`, `groups`, `spans`, and `x` for `n` and `question_ends.len()`.
    unsafe {
        let ids = core::slice::from_raw_parts_mut(b.ids.ptr.cast::<i32>(), n);
        let groups = core::slice::from_raw_parts_mut(b.groups.ptr.cast::<u32>(), n);
        let spans = core::slice::from_raw_parts_mut(
            b.spans.ptr.cast::<u32>(),
            (question_ends.len() + 1) * 2,
        );
        spans[0] = 0;
        spans[1] = state as u32;
        let state_fill = state_usize.min(n);
        groups[..state_fill].fill(0);
        let mut start = state;
        for (q, &end) in question_ends.iter().enumerate() {
            if end <= start || end > n_i32 {
                return false;
            }
            spans[2 * (q + 1)] = start as u32;
            spans[2 * (q + 1) + 1] = end as u32;
            groups[start as usize..end as usize].fill((q + 1) as u32);
            start = end;
        }

        let x = core::slice::from_raw_parts_mut(b.x.ptr.cast::<f32>(), n * LFM3_DIM);
        let mut medium = 0usize;
        let mut row = 0usize;
        for (r, &token) in tokens.iter().enumerate() {
            if token >= LFM3_VOCAB as c_int {
                return false;
            }
            if token >= 0 {
                ids[r] = token;
                continue;
            }
            ids[r] = -1;
            let Some(item) = media.get(medium) else {
                return false;
            };
            if item.rows.is_null() || item.th <= 0 || item.tw <= 0 {
                return false;
            }
            let item_rows = (item.th as usize) * (item.tw as usize);
            let src = core::slice::from_raw_parts(item.rows.add(row * LFM3_DIM), LFM3_DIM);
            let dst = &mut x[r * LFM3_DIM..(r + 1) * LFM3_DIM];
            for (dst_val, &bits) in dst.iter_mut().zip(src) {
                *dst_val = f32::from_bits(u32::from(bits) << BF16_SHIFT);
            }
            row += 1;
            if row == item_rows {
                medium += 1;
                row = 0;
            }
        }
        medium == media.len()
    }
}

/// Computes `RMSNorm(x[rows[i]]) * final_norm` dotted with BF16 embedding row `ids[i]` in FP64
/// for each query entry, writing results into `out`.
///
/// # Safety
/// Every `rows[i]` must index a valid row inside `b.x`, every `ids[i]` must lie in `0..LFM3_VOCAB`,
/// `rows.len() == ids.len() == out.len()`, and `bufs` must hold resident `final_norm` and `embed`.
unsafe fn read_logits(
    bufs: *const Lfm3WeightBuffers,
    b: &PassBuffers,
    rows: &[c_int],
    ids: &[c_int],
    out: &mut [f32],
) {
    if out.is_empty() {
        return;
    }
    // SAFETY: Caller validated every row and token index against `b.x`, `final_norm`, and `embed`.
    unsafe {
        let x_ptr = b.x.ptr.cast::<f32>();
        let w = core::slice::from_raw_parts((*bufs).final_norm.ptr.cast::<f32>(), LFM3_DIM);
        let table_base = (*bufs).embed.ptr.add((*bufs).embed.off as usize);
        let mut normed = [0.0_f32; LFM3_DIM];
        let mut normed_row: Option<c_int> = None;
        for ((&row_idx, &token_id), slot) in rows.iter().zip(ids).zip(out.iter_mut()) {
            if normed_row != Some(row_idx) {
                let row =
                    core::slice::from_raw_parts(x_ptr.add((row_idx as usize) * LFM3_DIM), LFM3_DIM);
                let mut squares = 0.0_f64;
                for &v in row {
                    let vf = f64::from(v);
                    squares += vf * vf;
                }
                let inv_rms = 1.0_f32 / ((squares / LFM3_DIM as f64) as f32 + LFM3_NORM_EPS).sqrt();
                for ((dst, &weight), &v) in normed.iter_mut().zip(w).zip(row) {
                    *dst = weight * (v * inv_rms);
                }
                normed_row = Some(row_idx);
            }
            let e_bytes = core::slice::from_raw_parts(
                table_base.add((token_id as usize) * LFM3_DIM * BF16_BYTES),
                LFM3_DIM * BF16_BYTES,
            );
            let mut sum = 0.0_f64;
            for (&nv, pair) in normed.iter().zip(e_bytes.as_chunks::<BF16_BYTES>().0) {
                let bits = u16::from_ne_bytes(*pair);
                let value = f32::from_bits(u32::from(bits) << BF16_SHIFT);
                sum += f64::from(nv) * f64::from(value);
            }
            *slot = sum as f32;
        }
    }
}

/// Failure kind returned by [`execute_decision`].
enum DecisionFailure {
    /// Transient pass buffers could not be allocated inside the workspace slot.
    OutOfMemory,
    /// Question boundaries, token range, or media row counts failed validation.
    InvalidLayout,
}

/// Runs the full 24-layer LFM3 decision pass on `state` and writes logits via `write_out`.
///
/// Uses only raw pointers to `state` so no Rust `&mut` reference survives across `pass_wait`.
///
/// # Safety
/// `state` must point to a live loaded [`Lfm3State`]; `query_rows` and `query_ids` must be valid
/// indices of equal length inside `0..tokens.len()` and `0..LFM3_VOCAB`.
unsafe fn execute_decision(
    state: *mut Lfm3State,
    request: &Lfm3DecisionRequest<'_>,
    state_i32: c_int,
    write_out: impl FnOnce(&PassBuffers, *const Lfm3WeightBuffers),
) -> Result<(), DecisionFailure> {
    let n = request.tokens.len();
    // SAFETY: Copies plain handles out of `state` before allocating or calling `pass_wait`.
    unsafe {
        let gpu = (*state).gpu;
        let work_slot = (*state).work_slot;
        let runner = LayerRunner {
            kernels: (*state).kernels,
            bufs: (*state).buffers,
        };
        let buffers = allocate_pass_buffers(gpu, work_slot, n, request.question_ends.len())
            .ok_or(DecisionFailure::OutOfMemory)?;
        if !write_layout(
            &buffers,
            request.tokens,
            state_i32,
            request.question_ends,
            request.media,
        ) {
            return Err(DecisionFailure::InvalidLayout);
        }

        let mut cmd = gpu_begin(gpu);
        let dim = LFM3_DIM as u32;
        gpu_select_kernel(&raw mut cmd, runner.kernels.embed);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*runner.bufs).embed, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const buffers.ids, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const buffers.x, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const dim).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (LFM3_DIM / ROW_THREADS) as u32,
            n as u32,
            1,
            ROW_THREADS as u32,
            1,
            1,
        );
        commit_work(&raw mut cmd);

        let layers_ptr = (&raw const (*runner.bufs).layers).cast::<Layer>();
        let state_usize = state_i32 as usize;
        for l in 0..LFM3_LAYERS {
            if let Some(wait) = request.wait {
                pass_wait(ptr::from_ref(wait));
            }
            let y = layers_ptr.add(l);
            cmd = gpu_begin(gpu);
            if (*y).kind == LayerKind::Conv {
                runner.run_conv(&raw mut cmd, y, &buffers, n);
            } else {
                runner.run_attention(&raw mut cmd, y, &buffers, n, state_usize);
            }
            runner.run_feed_forward(&raw mut cmd, y, &buffers, n);
            commit_work(&raw mut cmd);
        }

        wait_for_work(gpu);
        write_out(&buffers, runner.bufs);
        drop(buffers);
        (*state).decision_rows += n as u64;
    }
    Ok(())
}

// ---- vision encoding ----

/// Returns the logical byte sizes of all 16 [`VisionBuffers`] entries for `rows` patches.
const fn count_vision_bytes(rows: usize) -> [usize; VISION_BUFFERS] {
    let tokens = rows / (LFM3_MERGE * LFM3_MERGE);
    let padded = attention_rows(rows);
    let width = LFM3_VISION_WIDTH;
    let heads = LFM3_VISION_HEADS * LFM3_VISION_HEAD_DIM;
    let kv = LFM3_VISION_KV_HEADS * LFM3_VISION_HEAD_DIM;
    [
        rows * LFM3_PATCH_VALUES * FP32_BYTES,
        rows * width * FP32_BYTES,
        rows * width * FP32_BYTES,
        rows * CONV_PROJECTION_PARTS * width * FP32_BYTES,
        rows * width * FP32_BYTES,
        rows * width * FP32_BYTES,
        rows * heads * FP32_BYTES,
        rows * kv * FP32_BYTES,
        rows * kv * FP32_BYTES,
        padded * heads * BF16_BYTES,
        padded * kv * BF16_BYTES,
        padded * kv * BF16_BYTES,
        rows * LFM3_VISION_HIDDEN * FP32_BYTES,
        rows * LFM3_VISION_HIDDEN * FP32_BYTES,
        tokens * LFM3_PROJECTOR_HIDDEN * FP32_BYTES,
        tokens * LFM3_DIM * FP32_BYTES,
    ]
}

/// Allocates all vision pass buffers and zeroes attention tail padding rows.
///
/// # Safety
/// `gpu` and `work_slot` must point to live objects.
unsafe fn allocate_vision_buffers(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    n: usize,
) -> Option<VisionBuffers> {
    let sizes = count_vision_bytes(n);
    // SAFETY: Caller supplies live `gpu` and `work_slot`.
    let [
        pixels,
        x,
        normed,
        bcx,
        out,
        projected,
        q,
        k,
        v,
        qh,
        kh,
        vh,
        up,
        gated,
        hidden,
        rows,
    ] = unsafe { alloc_buffer_set(gpu, work_slot, sizes)? };
    // SAFETY: `qh`, `kh`, and `vh` were just allocated for `attention_rows(n)` rows per head.
    unsafe {
        zero_attention_tail(
            &qh,
            &kh,
            &vh,
            n,
            (
                LFM3_VISION_HEADS,
                LFM3_VISION_KV_HEADS,
                LFM3_VISION_HEAD_DIM,
            ),
        );
    }
    Some(VisionBuffers {
        pixels,
        x,
        normed,
        bcx,
        out,
        projected,
        q,
        k,
        v,
        qh,
        kh,
        vh,
        up,
        gated,
        hidden,
        rows,
    })
}

/// Runs the vision tower and projector over `im.patch` and writes BF16 token rows to `im.rows`.
///
/// Returns `false` if workspace buffers cannot be allocated.
///
/// # Safety
/// `state` must hold loaded, pinned vision weights and `im` must hold prepared patch data.
unsafe fn encode_patches(state: *mut Lfm3State, im: *mut Media) -> bool {
    // SAFETY: Reads fields via raw pointers; buffers release cleanly on `drop(b)`.
    unsafe {
        let gpu = (*state).gpu;
        let work_slot = (*state).work_slot;
        let runner = LayerRunner {
            kernels: (*state).kernels,
            bufs: (*state).buffers,
        };
        let vh = (*im).vh as usize;
        let vw = (*im).vw as usize;
        let n = vh * vw;
        let tokens = ((*im).th as usize) * ((*im).tw as usize);
        let Some(b) = allocate_vision_buffers(gpu, work_slot, n) else {
            return false;
        };

        let patch_values = n * LFM3_PATCH_VALUES;
        let src_patch = core::slice::from_raw_parts((*im).patch, patch_values);
        let dst_pixels = core::slice::from_raw_parts_mut(b.pixels.ptr.cast::<u32>(), patch_values);
        for (dst, &bits) in dst_pixels.iter_mut().zip(src_patch) {
            *dst = u32::from(bits) << BF16_SHIFT;
        }

        let mut cmd = gpu_begin(gpu);
        runner.multiply(
            &raw mut cmd,
            &raw const (*runner.bufs).patchifier,
            n,
            RowView {
                buf: &raw const b.pixels,
                off: 0,
                stride: LFM3_PATCH_VALUES,
            },
            RowView {
                buf: &raw const b.normed,
                off: 0,
                stride: LFM3_VISION_WIDTH,
            },
        );
        runner.normalize_patches(
            &raw mut cmd,
            &raw const b.normed,
            &raw const (*runner.bufs).patch_norm,
            &raw const b.x,
            n,
        );
        gpu_commit(&raw mut cmd);

        let vision_ptr = (&raw const (*runner.bufs).vision_layers).cast::<VisionLayer>();
        for l in 0..LFM3_VISION_LAYERS {
            cmd = gpu_begin(gpu);
            runner.run_vision_layer(&raw mut cmd, vision_ptr.add(l), &b, n, (vw, vh));
            gpu_commit(&raw mut cmd);
        }

        cmd = gpu_begin(gpu);
        runner.run_projector(&raw mut cmd, &b, n);
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        let total_out = tokens * LFM3_DIM;
        let rows_ptr = memory_host_alloc_required(work_slot, total_out * BF16_BYTES).cast::<u16>();
        (*im).rows = rows_ptr;
        (*im).memory = work_slot;
        let src_rows = core::slice::from_raw_parts(b.rows.ptr.cast::<f32>(), total_out);
        let dst_rows = core::slice::from_raw_parts_mut(rows_ptr, total_out);
        for (dst, &value) in dst_rows.iter_mut().zip(src_rows) {
            *dst = image::round_to_bf16(value);
        }
        drop(b);
        true
    }
}

/// Lazily initializes, pins, and loads `state`'s vision weights, then encodes `im` if needed.
///
/// # Safety
/// `state` must point to a live [`Lfm3State`] and `im` must point to a prepared [`Media`].
unsafe fn encode_image_with_state(state: *mut Lfm3State, im: *mut Media) -> bool {
    // SAFETY: Caller guarantees live `state` and `im`; pin releases via `SlotPinGuard`.
    unsafe {
        if !(*im).rows.is_null() {
            return true;
        }
        let (vg_ptr, slot) = match (*state).vision_weights.as_ref() {
            Some(handle) => (handle.inner().as_ptr(), handle.inner().slot_ptr()),
            None => {
                let handle = OwnedWeightGroup::new_dependent(
                    (*state).text_weights.inner(),
                    c"LFM3-VL vision weights",
                )
                .into_handle();
                let raw = handle.inner().as_ptr();
                let slot = handle.inner().slot_ptr();
                add_vision_weights((*state).checkpoint, raw, (*state).buffers);
                (*state).vision_weights = Some(handle);
                (raw, slot)
            }
        };
        let _pin = SlotPinGuard::acquire(slot);
        weight_group_load(vg_ptr) != 0 && encode_patches(state, im)
    }
}

// ---- typed trait wrapper ----

/// Runtime handles required to open an [`Lfm3Model`] instance.
#[derive(Clone, Copy, Debug)]
pub struct Lfm3Options {
    /// Live Metal GPU handle executing kernels for this model.
    gpu: *mut Gpu,
    /// Automatic workspace memory slot belonging to the model's account.
    work_slot: *mut MemorySlot,
}

impl Lfm3Options {
    /// Creates options binding `gpu` and `work_slot` for [`Lfm3Model::open`].
    ///
    /// # Safety
    /// `gpu`, `work_slot`, and `(*work_slot).account` must remain valid and live for the entire
    /// lifetime of any [`Lfm3Model`] opened from these options.
    pub unsafe fn new(gpu: *mut Gpu, work_slot: *mut MemorySlot) -> Self {
        Self { gpu, work_slot }
    }
}

/// Workspace tracker for [`Lfm3Model`]. Decision passes allocate transient buffers per call
/// and retain zero permanent workspace rows between passes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lfm3Workspace {
    /// Current retained row capacity (`0` between passes).
    capacity: usize,
}

impl ResizableWorkspace for Lfm3Workspace {
    fn capacity_rows(&self) -> usize {
        self.capacity
    }

    fn fixed_bytes(&self) -> ModelBytes {
        ModelBytes::ZERO
    }

    fn shrink_to(&mut self, rows: PassRows) {
        if self.capacity > rows.get() {
            self.capacity = rows.get();
        }
    }
}

/// Input sequence, question spans, logit queries, and encoded media for one decision call.
pub struct Lfm3DecisionRequest<'a> {
    /// Sequence token IDs (`0..LFM3_VOCAB`, or negative placeholders for encoded media rows).
    pub tokens: &'a [c_int],
    /// Number of leading state rows in `tokens`.
    pub state_rows: usize,
    /// Strictly increasing exclusive end row indices for each question, ending at `tokens.len()`.
    pub question_ends: &'a [c_int],
    /// Sequence row indices for each requested output logit.
    pub query_rows: &'a [c_int],
    /// Token IDs paired with `query_rows` for each requested output logit.
    pub query_ids: &'a [c_int],
    /// Encoded media items filling negative-token rows in order.
    pub media: &'a [Media],
    /// Optional cooperative yield wait checked before each language layer.
    pub wait: Option<&'a PassWait>,
}

/// Typed LFM3-VL (`d1`) model wrapper implementing [`ModelFamily`] and [`DecisionModel`].
pub struct Lfm3Model {
    /// Owned checkpoint, kernel table, weight groups, and stable descriptor block.
    state: Lfm3State,
    /// Per-pass transient workspace tracker.
    workspace: Lfm3Workspace,
}

impl Lfm3Model {
    /// Returns the tied language model vocabulary size (`128,000`).
    pub const fn vocab_size(&self) -> VocabSize {
        match VocabSize::new(LFM3_VOCAB) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    /// Returns cumulative sequence rows scored across completed decisions.
    pub const fn decision_rows(&self) -> u64 {
        self.state.decision_rows
    }

    /// Encodes `im`'s prepared patches into BF16 token rows, lazily loading vision weights.
    pub fn encode_image(&mut self, im: &mut Media) -> bool {
        // SAFETY: Both `self.state` and `im` are live and exclusively borrowed.
        unsafe { encode_image_with_state(&raw mut self.state, im) }
    }
}

impl ModelFamily for Lfm3Model {
    type Options = Lfm3Options;
    type Weights = OwnedWeightGroup;
    type Workspace = Lfm3Workspace;

    const FAMILY: &'static str = "LFM3 d1";
    const MODEL_TYPES: &'static [&'static str] = &["lfm3_vl"];
    const MAX_DRAFTS: MaxDrafts = MaxDrafts::NONE;

    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError> {
        // SAFETY: `Lfm3Options::new` requires live `gpu`, `work_slot`, and `account` handles.
        let state = unsafe { Lfm3State::open(dir, options.gpu, options.work_slot) }
            .map_err(LoadError::Checkpoint)?;
        Ok(Self {
            state,
            workspace: Lfm3Workspace::default(),
        })
    }

    fn backbone(&self) -> &WeightGroupHandle<Self::Weights> {
        &self.state.text_weights
    }

    fn backbone_mut(&mut self) -> &mut WeightGroupHandle<Self::Weights> {
        &mut self.state.text_weights
    }

    fn workspace(&self) -> &Self::Workspace {
        &self.workspace
    }

    fn workspace_mut(&mut self) -> &mut Self::Workspace {
        &mut self.workspace
    }

    fn estimate_workspace(&self, rows: PassRows) -> ModelBytes {
        count_pass_bytes(rows.get(), MIN_DECISION_QUESTIONS)
    }

    fn minimum_pass_rows(&self) -> PassRows {
        PassRows::ONE
    }

    fn prefill_chunk_rows(&self) -> PassRows {
        PassRows::exact::<BLOCK_ROWS>()
    }

    fn memory_summary(&self) -> ModelMemorySummary {
        ModelMemorySummary {
            dense_bytes: self.state.text_weights.resident_bytes(),
            expert_cache_bytes: ModelBytes::ZERO,
            required_bytes: self.state.required_bytes,
        }
    }
}

impl DecisionModel for Lfm3Model {
    type Request<'a> = Lfm3DecisionRequest<'a>;

    fn decide(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        _weights: &LoadedWeights<'_>,
        request: Self::Request<'_>,
    ) -> Result<Vec<f32>, PassError> {
        let n = request.tokens.len();
        if !(1..=LFM3_POSITIONS).contains(&n) {
            return Err(PassError::InvalidInput("decision row count out of range"));
        }
        if request.query_rows.len() != request.query_ids.len() {
            return Err(PassError::InvalidInput(
                "decision query rows and ids length mismatch",
            ));
        }
        let Ok(state_i32) = c_int::try_from(request.state_rows) else {
            return Err(PassError::InvalidInput("decision state row count overflow"));
        };
        let n_i32 = n as c_int;
        let vocab_i32 = LFM3_VOCAB as c_int;
        for (&row, &id) in request.query_rows.iter().zip(request.query_ids) {
            if !(0..n_i32).contains(&row) || !(0..vocab_i32).contains(&id) {
                return Err(PassError::InvalidInput(
                    "decision logit query row or token out of range",
                ));
            }
        }
        if request.question_ends.is_empty() {
            return Err(PassError::InvalidInput(
                "decision requires at least one question",
            ));
        }
        let needed = count_pass_bytes(n, request.question_ends.len());
        pass.account_workspace_claim(needed)?;

        let mut out = vec![0.0_f32; request.query_rows.len()];
        // SAFETY: Weights are proved loaded by `_weights`; query bounds were validated above.
        let run = unsafe {
            execute_decision(&raw mut self.state, &request, state_i32, |buffers, bufs| {
                read_logits(
                    bufs,
                    buffers,
                    request.query_rows,
                    request.query_ids,
                    &mut out,
                );
            })
        };
        match run {
            Ok(()) => Ok(out),
            Err(DecisionFailure::OutOfMemory) => Err(PassError::OutOfMemory { needed }),
            Err(DecisionFailure::InvalidLayout) => Err(PassError::InvalidInput(
                "invalid decision question layout or media rows",
            )),
        }
    }
}

// ---- C-ABI ModelOps callbacks ----

/// Diagnostic message emitted when a C-ABI `decide` call passes an invalid layout or media span.
const LAYOUT_ERROR: &str = "a decision's questions must follow its state in order up to its end, \
    with tokens of the vocabulary, and its media's rows must fill its \
    rows of negative tokens";

/// C-ABI `decide` callback executing a decision pass into the active pass's `RESULTS` buffer.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn lfm3_decide(
    tokens: *const c_int,
    n: c_int,
    state: c_int,
    question_ends: *const c_int,
    questions: c_int,
    rows: *const c_int,
    ids: *const c_int,
    count: c_int,
    media: *const Media,
    nmedia: c_int,
    wait: *const PassWait,
) -> *const c_float {
    if !(1..=LFM3_POSITIONS as c_int).contains(&n) {
        die_msg(&format!("a decision takes 1 to {LFM3_POSITIONS} rows"));
    }
    let count_usize = count.max(0) as usize;
    // SAFETY: Caller provides readable query arrays when `count > 0`.
    let (rows_slice, ids_slice) = if count_usize > 0 {
        unsafe {
            (
                core::slice::from_raw_parts(rows, count_usize),
                core::slice::from_raw_parts(ids, count_usize),
            )
        }
    } else {
        (&[][..], &[][..])
    };
    for (&row, &id) in rows_slice.iter().zip(ids_slice) {
        if !(0..n).contains(&row) || !(0..LFM3_VOCAB as c_int).contains(&id) {
            die_msg(&format!("a decision's logit at row {row} of token {id}"));
        }
    }
    // SAFETY: Reads singleton pointer without creating a Rust reference.
    let st = unsafe { ptr::read(&raw const GLOBAL_STATE) };
    if st.is_null() {
        return ptr::null();
    }
    if questions < 0 || nmedia < 0 {
        die_msg(LAYOUT_ERROR);
    }
    // SAFETY: Caller supplies readable slices for validated non-negative counts.
    let (tokens_slice, ends_slice, media_slice, wait_ref) = unsafe {
        let tok = core::slice::from_raw_parts(tokens, n as usize);
        let ends = if questions > 0 {
            core::slice::from_raw_parts(question_ends, questions as usize)
        } else {
            &[][..]
        };
        let med = if nmedia > 0 {
            core::slice::from_raw_parts(media, nmedia as usize)
        } else {
            &[][..]
        };
        (tok, ends, med, wait.as_ref())
    };
    let request = Lfm3DecisionRequest {
        tokens: tokens_slice,
        state_rows: state.max(0) as usize,
        question_ends: ends_slice,
        query_rows: rows_slice,
        query_ids: ids_slice,
        media: media_slice,
        wait: wait_ref,
    };
    // SAFETY: Uses raw pointers for singleton state and per-pass swapped `RESULTS`.
    let run = unsafe {
        execute_decision(st, &request, state, |buffers, bufs| {
            let room = ptr::read(&raw const RESULTS_ROOM);
            if count > room {
                let prev = ptr::read(&raw const RESULTS);
                libc::free(prev.cast::<c_void>());
                let bytes = count_usize
                    .checked_mul(size_of::<f32>())
                    .unwrap_or_else(|| die_msg("out of memory"));
                let fresh = libc::calloc(1, bytes.max(1)).cast::<f32>();
                if fresh.is_null() {
                    die_msg(&format!("out of memory ({bytes} bytes)"));
                }
                ptr::write(&raw mut RESULTS, fresh);
                ptr::write(&raw mut RESULTS_ROOM, count);
            }
            if count_usize > 0 {
                let out_ptr = ptr::read(&raw const RESULTS);
                let out = core::slice::from_raw_parts_mut(out_ptr, count_usize);
                read_logits(bufs, buffers, rows_slice, ids_slice, out);
            }
        })
    };
    match run {
        // SAFETY: Reads per-pass swapped `RESULTS` pointer.
        Ok(()) => unsafe { ptr::read(&raw const RESULTS).cast_const() },
        Err(DecisionFailure::OutOfMemory) => ptr::null(),
        Err(DecisionFailure::InvalidLayout) => die_msg(LAYOUT_ERROR),
    }
}

/// C-ABI `encode_media` callback lazily loading vision weights and encoding `im`.
unsafe extern "C" fn lfm3_encode_image(im: *mut Media) -> c_int {
    // SAFETY: Caller supplies a live `Media` pointer; reads singleton pointer via raw load.
    unsafe {
        if !(*im).rows.is_null() {
            return 1;
        }
        let st = ptr::read(&raw const GLOBAL_STATE);
        if st.is_null() {
            return 0;
        }
        c_int::from(encode_image_with_state(st, im))
    }
}

/// C-ABI `prepare_media` callback forwarding directly to [`lfm3_image_open`].
unsafe extern "C" fn lfm3_prepare_image(
    _dir: *const c_char,
    im: *mut Media,
    data: *const c_void,
    len: usize,
    error: *mut *const c_char,
) -> c_int {
    // SAFETY: Caller preconditions match `lfm3_image_open`.
    unsafe { lfm3_image_open(im, data, len, error) }
}

/// C-ABI `load` callback opening the singleton checkpoint once, pinning, and loading weights.
unsafe extern "C" fn lfm3_load(
    model_gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    _options: *const Options,
) -> c_int {
    // SAFETY: Single-threaded model load; keeps backbone pinned on success and unpins on refusal.
    unsafe {
        let mut st = ptr::read(&raw const GLOBAL_STATE);
        if st.is_null() {
            let dir_str = CStr::from_ptr(dir).to_string_lossy();
            let opened = Lfm3State::open(Path::new(dir_str.as_ref()), model_gpu, work)
                .unwrap_or_else(|msg| die_msg(&msg));
            st = Box::into_raw(Box::new(opened));
            ptr::write(&raw mut GLOBAL_STATE, st);
        }
        let text_group = (*st).text_weights.inner().as_ptr();
        let slot = (*st).text_weights.inner().slot_ptr();
        memory_pin(slot, 1);
        let minimum = (*st)
            .text_weights
            .required_bytes()
            .saturating_add(count_pass_bytes(1, MIN_DECISION_QUESTIONS))
            .get();
        if memory_wait_for_minimum((*slot).account, minimum) == 0
            || weight_group_load(text_group) == 0
        {
            memory_pin(slot, 0);
            return 0;
        }
        1
    }
}

/// C-ABI `dense_weight_slot` callback returning the language model weight slot or null.
unsafe extern "C" fn lfm3_weight_slot() -> *mut MemorySlot {
    // SAFETY: Reads singleton pointer via raw load.
    unsafe {
        let st = ptr::read(&raw const GLOBAL_STATE);
        if st.is_null() {
            ptr::null_mut()
        } else {
            (*st).text_weights.inner().slot_ptr()
        }
    }
}

/// C-ABI `read_counters` callback reporting decision rows, layer count, and weight bytes.
unsafe extern "C" fn lfm3_read_counters(counters: *mut ModelCounters) {
    // SAFETY: Caller provides a writable `ModelCounters` pointer.
    unsafe {
        let st = ptr::read(&raw const GLOBAL_STATE);
        let (prefill_rows, dense_bytes, required_bytes) = if st.is_null() {
            (0, 0, 0)
        } else {
            (
                (*st).decision_rows,
                (*st).text_weights.resident_bytes().get(),
                (*st).required_bytes.get(),
            )
        };
        *counters = ModelCounters {
            prefill_rows,
            layers: LFM3_LAYERS as c_int,
            dense_bytes,
            required_bytes,
            ..ModelCounters::default()
        };
    }
}

/// C-ABI `vocab_size` callback returning `LFM3_VOCAB`.
unsafe extern "C" fn lfm3_vocab_size() -> c_int {
    LFM3_VOCAB as c_int
}

/// C-ABI `run_idle_work` callback returning `0` (dense model with no expert cache).
unsafe extern "C" fn lfm3_run_idle_work() -> c_int {
    0
}

/// C-ABI `pass_new` callback registering the per-pass swapped command number and logit buffer.
unsafe extern "C" fn lfm3_pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    // SAFETY: Registers fixed `'static` raw addresses swapped by the cooperative pass scheduler.
    unsafe {
        let variables = [
            PassVariable {
                address: (&raw mut LAST_COMMITTED).cast::<c_void>(),
                bytes: size_of::<u64>(),
            },
            PassVariable {
                address: (&raw mut RESULTS).cast::<c_void>(),
                bytes: size_of::<*mut f32>(),
            },
            PassVariable {
                address: (&raw mut RESULTS_ROOM).cast::<c_void>(),
                bytes: size_of::<c_int>(),
            },
        ];
        let pass = pass_new(body, argument, PASS_STACK_BYTES);
        pass_set_variables(pass, variables.as_ptr(), variables.len() as c_int);
        pass
    }
}

/// C-ABI `pass_begin` callback clearing the active pass's command number and logit buffer.
unsafe extern "C" fn lfm3_pass_begin() {
    // SAFETY: Single-threaded cooperative pass initialization using raw static writes.
    unsafe {
        ptr::write(&raw mut LAST_COMMITTED, 0);
        ptr::write(&raw mut RESULTS, ptr::null_mut());
        ptr::write(&raw mut RESULTS_ROOM, 0);
    }
}

/// C-ABI `pass_end` callback waiting for pending GPU work and freeing the pass's logit buffer.
unsafe extern "C" fn lfm3_pass_end() {
    // SAFETY: Drains this pass's GPU work, then frees its C-heap logit buffer once.
    unsafe {
        let st = ptr::read(&raw const GLOBAL_STATE);
        let gpu = if st.is_null() {
            ptr::null_mut()
        } else {
            (*st).gpu
        };
        wait_for_work(gpu);
        let results = ptr::read(&raw const RESULTS);
        libc::free(results.cast::<c_void>());
        ptr::write(&raw mut RESULTS, ptr::null_mut());
        ptr::write(&raw mut RESULTS_ROOM, 0);
    }
}

/// Null-terminated `model_type` array wrapped for `Sync` static export.
#[repr(transparent)]
struct ModelTypeList([*const c_char; 2]);

// SAFETY: Holds only an immutable `'static` NUL-terminated C string pointer and a null sentinel.
unsafe impl Sync for ModelTypeList {}

/// Checkpoint `model_type` strings accepted by the LFM3 family.
static LFM3_TYPES: ModelTypeList = ModelTypeList([c"lfm3_vl".as_ptr(), ptr::null()]);

/// Exported C-ABI operations table for the LFM3-VL (`d1`) model family.
#[allow(non_upper_case_globals)]
pub static lfm3_ops: ModelOps = ModelOps {
    family: c"LFM3 d1".as_ptr(),
    model_types: (&raw const LFM3_TYPES).cast::<*const c_char>(),
    media_token: c"<|image|>".as_ptr(),
    max_drafts: 0,
    load: Some(lfm3_load),
    dense_weight_slot: Some(lfm3_weight_slot),
    is_loaded: None,
    set_request_running: None,
    read_counters: Some(lfm3_read_counters),
    expert_store_bytes: None,
    read_last_plan: None,
    vocab_size: Some(lfm3_vocab_size),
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
    decide: Some(lfm3_decide),
    generate_image: None,
    read_image_limits: None,
    fit_image_size: None,
    generate_video: None,
    read_video_limits: None,
    propose_drafts: None,
    verify: None,
    accept: None,
    set_history: None,
    run_idle_work: Some(lfm3_run_idle_work),
    print_report: None,
    prepare_media: Some(lfm3_prepare_image),
    encode_media: Some(lfm3_encode_image),
    set_prefill_media: None,
    can_align_audio: None,
    align_audio: None,
    read_routes: None,
    routed_geometry: None,
    render_chat_turn: None,
    run_bench: None,
    pass_new: Some(lfm3_pass_new),
    pass_begin: Some(lfm3_pass_begin),
    pass_end: Some(lfm3_pass_end),
    set_other_passes: None,
    set_turn_budget: None,
    pass_release: None,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Builds a valid `d1` LFM3-VL `config.json` payload matching all expected dimensions.
    fn sample_config_json() -> Value {
        let mut text_types = Vec::with_capacity(LFM3_LAYERS);
        for l in 0..LFM3_LAYERS {
            let kind = match l % 3 {
                0 => "conv",
                1 => "sliding_attention",
                _ => "full_attention",
            };
            text_types.push(Value::String(kind.to_string()));
        }
        let mut vision_types = Vec::with_capacity(LFM3_VISION_LAYERS);
        for l in 0..LFM3_VISION_LAYERS {
            let kind = if l.is_multiple_of(2) {
                "conv"
            } else {
                "full_attention"
            };
            vision_types.push(Value::String(kind.to_string()));
        }
        serde_json::json!({
            "model_type": "lfm3_vl",
            "d1_attention": "set",
            "downsample_factor": LFM3_MERGE,
            "projector_hidden_size": LFM3_PROJECTOR_HIDDEN,
            "projector_layer_norm_eps": 1e-6_f64,
            "projector_hidden_act": "gelu",
            "projector_bias": true,
            "d1_vision_max_pixels": LFM3_IMAGE_MAX_PIXELS,
            "text_config": {
                "hidden_size": LFM3_DIM,
                "num_hidden_layers": LFM3_LAYERS,
                "vocab_size": LFM3_VOCAB,
                "intermediate_size": LFM3_HIDDEN,
                "num_attention_heads": LFM3_HEADS,
                "num_key_value_heads": LFM3_KV_HEADS,
                "head_dim": LFM3_HEAD_DIM,
                "conv_L_cache": LFM3_CONV_WIDTH,
                "sliding_window": LFM3_WINDOW,
                "max_position_embeddings": LFM3_POSITIONS,
                "norm_eps": 1e-5_f64,
                "use_sandwich_norm": true,
                "tie_word_embeddings": true,
                "conv_bias": false,
                "rope_parameters": {
                    "full_attention": {
                        "rope_theta": GLOBAL_THETA,
                        "partial_rotary_factor": 0.5_f64,
                    },
                    "sliding_attention": {
                        "rope_theta": SLIDING_THETA,
                    },
                },
                "layer_types": text_types,
            },
            "vision_config": {
                "hidden_size": LFM3_VISION_WIDTH,
                "num_hidden_layers": LFM3_VISION_LAYERS,
                "intermediate_size": LFM3_VISION_HIDDEN,
                "num_attention_heads": LFM3_VISION_HEADS,
                "num_key_value_heads": LFM3_VISION_KV_HEADS,
                "in_channels": LFM3_RGB_CHANNELS,
                "patch_size": LFM3_PATCH,
                "spatial_merge_size": LFM3_MERGE,
                "temporal_patch_size": LFM3_FRAMES,
                "conv_kernel_size": VISION_FILTER,
                "norm_eps": 1e-5_f64,
                "rope_parameters": {
                    "rope_theta": VISION_THETA,
                    "rope_type": "axial",
                },
                "layer_types": vision_types,
            },
        })
    }

    /// Creates a unique temporary directory removed manually by the caller.
    fn temp_config_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("eremite-lfm3-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    /// Wraps a host byte pointer into an unowned [`Buf`] (`obj == null`) for CPU unit tests.
    fn host_buf(ptr: *mut u8, size: usize, off: u32) -> Buf {
        Buf {
            ptr,
            size,
            off,
            ..EMPTY_BUF
        }
    }

    #[test]
    fn ops_table_exports_expected_metadata_and_callbacks() {
        // SAFETY: `lfm3_ops` stores static C strings and a null-terminated `model_types` list.
        unsafe {
            assert_eq!(CStr::from_ptr(lfm3_ops.family), c"LFM3 d1");
            assert_eq!(CStr::from_ptr(lfm3_ops.media_token), c"<|image|>");
            assert_eq!(CStr::from_ptr(*lfm3_ops.model_types), c"lfm3_vl");
            assert!((*lfm3_ops.model_types.add(1)).is_null());
            assert_eq!((lfm3_ops.vocab_size.unwrap())(), LFM3_VOCAB as c_int);
            assert_eq!((lfm3_ops.run_idle_work.unwrap())(), 0);
            let mut counters = ModelCounters::default();
            (lfm3_ops.read_counters.unwrap())(&raw mut counters);
            assert_eq!(counters.layers, LFM3_LAYERS as c_int);
        }
        assert!(lfm3_ops.load.is_some());
        assert!(lfm3_ops.dense_weight_slot.is_some());
        assert!(lfm3_ops.decide.is_some());
        assert!(lfm3_ops.prepare_media.is_some());
        assert!(lfm3_ops.encode_media.is_some());
        assert!(lfm3_ops.pass_new.is_some());
        assert!(lfm3_ops.pass_begin.is_some());
        assert!(lfm3_ops.pass_end.is_some());
        assert_eq!(Lfm3Model::FAMILY, "LFM3 d1");
        assert_eq!(Lfm3Model::MODEL_TYPES, &["lfm3_vl"]);
        assert_eq!(Lfm3Model::MAX_DRAFTS, MaxDrafts::NONE);
    }

    #[test]
    fn parse_config_validates_schema_and_rejects_mismatches() {
        let dir = temp_config_dir("cfg");
        let cfg_path = dir.join("config.json");

        let valid = sample_config_json();
        fs::write(&cfg_path, serde_json::to_vec(&valid).unwrap()).unwrap();
        let parsed = parse_config(&dir).expect("valid config parses");
        assert_eq!(parsed.text_layers[0], LayerKind::Conv);
        assert_eq!(parsed.text_layers[1], LayerKind::Sliding);
        assert_eq!(parsed.text_layers[2], LayerKind::Global);
        assert!(!parsed.vision_attends[0]);
        assert!(parsed.vision_attends[1]);

        let mut no_layout = valid.clone();
        no_layout.as_object_mut().unwrap().remove("d1_attention");
        fs::write(&cfg_path, serde_json::to_vec(&no_layout).unwrap()).unwrap();
        let err = parse_config(&dir)
            .err()
            .expect("missing d1_attention fails");
        assert!(err.contains("d1_attention \"set\""), "got: {err}");

        let mut bad_dim = valid.clone();
        bad_dim["text_config"]["hidden_size"] = Value::from(1024);
        fs::write(&cfg_path, serde_json::to_vec(&bad_dim).unwrap()).unwrap();
        let err = parse_config(&dir).err().expect("wrong hidden_size fails");
        assert!(err.contains("hidden_size"), "got: {err}");

        let mut bad_layer = valid;
        bad_layer["text_config"]["layer_types"][0] = Value::String("unknown".to_string());
        fs::write(cfg_path, serde_json::to_vec(&bad_layer).unwrap()).unwrap();
        let err = parse_config(&dir).err().expect("unknown layer type fails");
        assert!(err.contains("layer type unknown"), "got: {err}");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn buffer_sizes_and_attention_rows_match_formulas() {
        assert_eq!(attention_rows(1), 128);
        assert_eq!(attention_rows(64), 128);
        assert_eq!(attention_rows(65), 192);
        assert_eq!(attention_rows(BLOCK_ROWS), BLOCK_ROWS + ATTEND_ROWS);

        let pass = count_buffer_bytes(5000, 3);
        assert_eq!(pass[0], 5000 * LFM3_DIM * FP32_BYTES);
        assert_eq!(pass[3], 4 * SPAN_PAIR_BYTES);
        assert_eq!(pass[8], (BLOCK_ROWS + CONV_BEFORE) * LFM3_DIM * FP32_BYTES);
        assert_eq!(
            pass[9],
            (BLOCK_ROWS + CONV_BEFORE) * CONV_PROJECTION_PARTS * LFM3_DIM * FP32_BYTES
        );
        assert_eq!(pass[16], BLOCK_ROWS * LFM3_HIDDEN * FP32_BYTES);

        let vision = count_vision_bytes(16);
        assert_eq!(vision[0], 16 * LFM3_PATCH_VALUES * FP32_BYTES);
        assert_eq!(vision[14], 4 * LFM3_PROJECTOR_HIDDEN * FP32_BYTES);
        assert_eq!(vision[15], 4 * LFM3_DIM * FP32_BYTES);
    }

    #[test]
    fn write_layout_populates_buffers_and_rejects_bad_inputs() {
        const N: usize = 5;
        let mut x = vec![0.0_f32; N * LFM3_DIM];
        let mut ids = [0_i32; N];
        let mut groups = [99_u32; N];
        let mut spans = [0_u32; 6];
        let pass_bufs = ManuallyDrop::new(PassBuffers {
            x: host_buf(x.as_mut_ptr().cast::<u8>(), x.len() * FP32_BYTES, 0),
            ids: host_buf(ids.as_mut_ptr().cast::<u8>(), ids.len() * FP32_BYTES, 0),
            groups: host_buf(
                groups.as_mut_ptr().cast::<u8>(),
                groups.len() * FP32_BYTES,
                0,
            ),
            spans: host_buf(spans.as_mut_ptr().cast::<u8>(), spans.len() * FP32_BYTES, 0),
            qh: EMPTY_BUF,
            kh: EMPTY_BUF,
            vh: EMPTY_BUF,
            gates: EMPTY_BUF,
            normed: EMPTY_BUF,
            bcx: EMPTY_BUF,
            out: EMPTY_BUF,
            projected: EMPTY_BUF,
            q: EMPTY_BUF,
            k: EMPTY_BUF,
            v: EMPTY_BUF,
            up: EMPTY_BUF,
            gated: EMPTY_BUF,
        });

        let mut media_rows = vec![0u16; 2 * LFM3_DIM];
        media_rows[0] = image::round_to_bf16(1.5);
        media_rows[LFM3_DIM + 3] = image::round_to_bf16(-2.25);
        let media = [Media {
            ntokens: 2,
            th: 1,
            tw: 2,
            rows: media_rows.as_mut_ptr(),
            ..Media::default()
        }];
        let tokens = [10, -5, -6, 20, 30];
        let ends = [4, 5];

        // SAFETY: Host arrays match the `N = 5`, `questions = 2`, and `media_rows` extents.
        unsafe {
            assert!(!write_layout(&pass_bufs, &tokens, -1, &ends, &media));
            assert!(!write_layout(&pass_bufs, &tokens, 2, &[4, 4], &media));
            assert!(!write_layout(&pass_bufs, &tokens, 2, &[6, 5], &media));
            assert!(!write_layout(&pass_bufs, &tokens, 2, &ends, &[]));
            assert!(!write_layout(
                &pass_bufs,
                &[10, -5, 11, 20, 30],
                2,
                &ends,
                &media
            ));
            assert!(!write_layout(
                &pass_bufs,
                &[LFM3_VOCAB as c_int, -5, -6, 20, 30],
                2,
                &ends,
                &media
            ));

            assert!(write_layout(&pass_bufs, &tokens, 2, &ends, &media));
        }
        assert_eq!(ids, [10, -1, -1, 20, 30]);
        assert_eq!(groups, [0, 0, 1, 1, 2]);
        assert_eq!(spans, [0, 2, 2, 4, 4, 5]);
        assert_eq!(x[LFM3_DIM].to_bits(), 1.5_f32.to_bits());
        assert_eq!(x[2 * LFM3_DIM + 3].to_bits(), (-2.25_f32).to_bits());
    }

    #[test]
    fn read_logits_matches_rmsnorm_dot_with_nonzero_offset() {
        let mut x = vec![0.0_f32; 2 * LFM3_DIM];
        x[LFM3_DIM] = 2.0;
        x[LFM3_DIM + 1] = -4.0;
        let mut norm_w = vec![1.0_f32; LFM3_DIM];
        norm_w[0] = 0.5;
        norm_w[1] = 1.25;

        let byte_offset = 6usize;
        let mut table_bytes = vec![0u8; byte_offset + 2 * LFM3_DIM * BF16_BYTES];
        let e0_0 = image::round_to_bf16(3.0).to_ne_bytes();
        let e1_1 = image::round_to_bf16(-2.0).to_ne_bytes();
        table_bytes[byte_offset..byte_offset + 2].copy_from_slice(&e0_0);
        let row1_col1 = byte_offset + (LFM3_DIM + 1) * BF16_BYTES;
        table_bytes[row1_col1..row1_col1 + 2].copy_from_slice(&e1_1);

        let parsed = ParsedConfig {
            text_layers: [LayerKind::Conv; LFM3_LAYERS],
            vision_attends: [false; LFM3_VISION_LAYERS],
        };
        let mut weight_bufs = Lfm3WeightBuffers::from_config(&parsed);
        weight_bufs.final_norm = host_buf(
            norm_w.as_mut_ptr().cast::<u8>(),
            norm_w.len() * FP32_BYTES,
            0,
        );
        weight_bufs.embed = host_buf(
            table_bytes.as_mut_ptr(),
            table_bytes.len(),
            byte_offset as u32,
        );
        let pass_bufs = ManuallyDrop::new(PassBuffers {
            x: host_buf(x.as_mut_ptr().cast::<u8>(), x.len() * FP32_BYTES, 0),
            ids: EMPTY_BUF,
            groups: EMPTY_BUF,
            spans: EMPTY_BUF,
            qh: EMPTY_BUF,
            kh: EMPTY_BUF,
            vh: EMPTY_BUF,
            gates: EMPTY_BUF,
            normed: EMPTY_BUF,
            bcx: EMPTY_BUF,
            out: EMPTY_BUF,
            projected: EMPTY_BUF,
            q: EMPTY_BUF,
            k: EMPTY_BUF,
            v: EMPTY_BUF,
            up: EMPTY_BUF,
            gated: EMPTY_BUF,
        });

        let mut got = [0.0_f32; 2];
        // SAFETY: Host slices cover row `1` and embedding rows `0` and `1` past `byte_offset`.
        unsafe {
            read_logits(
                &raw const weight_bufs,
                &pass_bufs,
                &[1, 1],
                &[0, 1],
                &mut got,
            );
        }
        let inv_rms = 1.0_f32 / ((20.0_f64 / LFM3_DIM as f64) as f32 + LFM3_NORM_EPS).sqrt();
        let expected_0 = (f64::from(0.5_f32 * (2.0_f32 * inv_rms)) * 3.0_f64) as f32;
        let expected_1 = (f64::from(1.25_f32 * (-4.0_f32 * inv_rms)) * -2.0_f64) as f32;
        assert_eq!(got[0].to_bits(), expected_0.to_bits());
        assert_eq!(got[1].to_bits(), expected_1.to_bits());
    }

    #[test]
    fn fill_inv_freq_matches_rope_formula() {
        const COUNT: usize = 4;
        let mut storage = [0.0_f32; COUNT];
        let mut buf = host_buf(storage.as_mut_ptr().cast::<u8>(), COUNT * FP32_BYTES, 0);
        let params = Frequencies {
            theta: SLIDING_THETA,
            count: COUNT as c_int,
            dim: 8,
        };
        // SAFETY: `buf` points to 4 aligned writable `f32` values and `params` is valid.
        unsafe {
            fill_inv_freq(&raw mut buf, (&raw const params).cast::<c_void>());
        }
        for (i, &got) in storage.iter().enumerate() {
            let expected = 1.0_f32 / (SLIDING_THETA as f32).powf((2 * i) as f32 / 8.0_f32);
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }
}
