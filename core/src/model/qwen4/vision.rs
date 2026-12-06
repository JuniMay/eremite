//! Qwen4-35B-A3B BF16 vision tower, image/video preprocessing, and 3D M-RoPE layout.
//!
//! Runs the 27-block ViT (width 1152, 16 heads of 72 padded to 128, MLP 4304 padded
//! to 4352 with tanh-approx GELU), 48x48 bilinear position embeddings, axial 2D RoPE,
//! and pre-shuffle LayerNorm patch merger with exact GELU projecting to 2048 dims.

use core::ffi::{c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::AtomicI32;

use crate::base::{die_msg, is_shutdown_requested};
use crate::engine::media::Media;
use crate::engine::resample::{ResampleFilter, resize_rgb_pillow};
use crate::engine::safetensors::{Tensor, TensorIndex, tensor_index_has};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_add_vector,
    weight_group_load, weight_group_new_dependent, weight_group_resident_bytes,
    weight_group_set_resident, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_commit_residency,
    gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_run_kernel, gpu_select_kernel,
    gpu_try_alloc_required, gpu_wait_until_finished,
};
use crate::memory::{MemorySlot, memory_host_alloc_required, memory_pin};
use crate::platform::image::image_decode_rgb;
use crate::video::{VIDEO_ENCODE_DEFAULT_TIMEOUT_S, decode_mp4};

use super::params::{
    Q4_HIDDEN, Q4_IMAGE_PAD_ID, Q4_VIDEO_PAD_ID, Q4_VIS_DEPTH, Q4_VIS_DIM, Q4_VIS_HEADS,
    Q4_VIS_INTER, Q4_VIS_MERGE, Q4_VIS_PATCH, Q4_VIS_TEMPORAL,
};

/// RGB channel count per pixel.
const VIS_RGB_CHANNELS: usize = 3;
/// Number of concatenated Q, K, and V projection parts in `attn.qkv`.
const VIS_QKV_PARTS: usize = 3;
/// Unpadded vision attention head width (`1152 / 16`).
const VIS_HEAD_DIM: usize = Q4_VIS_DIM / Q4_VIS_HEADS;
/// Padded attention head width required by cooperative FlashAttention (`72 -> 128`).
const VIS_PAD_HEAD: usize = 128;
/// Total QKV projection width (`3 * 1152`).
const VIS_QKV_WIDTH: usize = VIS_QKV_PARTS * Q4_VIS_DIM;
/// MLP intermediate width zero-padded up to a multiple of 64 (`4304 -> 4352`).
const VIS_MLP_PAD: usize = 4352;
/// Pixel count inside one square spatial patch (`16 * 16`).
const VIS_PATCH_AREA: usize = Q4_VIS_PATCH * Q4_VIS_PATCH;
/// Patch count merged into one language-model visual token (`2 * 2`).
const VIS_MERGE_UNIT: usize = Q4_VIS_MERGE * Q4_VIS_MERGE;
/// Pixel alignment multiple required on resized width and height (`16 * 2`).
pub const Q4_VIS_CELL: usize = Q4_VIS_PATCH * Q4_VIS_MERGE;
/// Input elements per spatiotemporal patch (`3 * 2 * 16 * 16`).
const VIS_PATCH_DIM: usize = VIS_RGB_CHANNELS * Q4_VIS_TEMPORAL * VIS_PATCH_AREA;
/// Concatenated hidden width entering the patch merger (`1152 * 4`).
const VIS_MERGE_DIM: usize = Q4_VIS_DIM * VIS_MERGE_UNIT;
/// Learned 48x48 vision position embedding table entries (`2304`).
const VIS_POS_ENTRIES: usize = 2304;
/// Axial 2D RoPE inverse frequency count per axis (`72 / 4`).
const VIS_ROPE_FREQS: usize = VIS_HEAD_DIM / 4;
/// Vision LayerNorm epsilon (`1e-6`).
const VIS_NORM_EPS: f32 = 1e-6;
/// Axial 2D RoPE base frequency (`10000.0`).
const VIS_ROPE_THETA: f64 = 10_000.0;
/// Maximum value of an 8-bit color channel.
const PIXEL_MAX: f32 = 255.0;
/// Scale mapping `[0, 255]` channels into `[-1, 1]` for `mean = 0.5, std = 0.5`.
const PIXEL_NORM_SCALE: f32 = 2.0 / PIXEL_MAX;
/// Minimum resized image area in pixels (`preprocessor_config.json` `shortest_edge`).
pub const Q4_IMAGE_MIN_PIXELS: usize = 65_536;
/// Maximum resized image area in pixels (`preprocessor_config.json` `longest_edge`).
pub const Q4_IMAGE_MAX_PIXELS: usize = 16_777_216;
/// Minimum total resized video area in pixels (`video_preprocessor_config.json` `shortest_edge`).
pub const Q4_VIDEO_MIN_PIXELS: usize = 4_096;
/// Maximum total resized video area in pixels (`video_preprocessor_config.json` `longest_edge`).
pub const Q4_VIDEO_MAX_PIXELS: usize = 25_165_824;
/// Maximum accepted aspect ratio between resized image sides.
const MAX_ASPECT_RATIO: f64 = 200.0;
/// Default frame sampling rate (frames per second) when decoding video clips.
pub const Q4_VIDEO_DEFAULT_FPS: i32 = 2;
/// Default frame cap when decoding video clips into temporal pairs.
pub const Q4_VIDEO_DEFAULT_MAX_FRAMES: i32 = 64;
/// Upper-most bit of `Media::hash` marking a video temporal-pair span (`248057` PLE token).
pub const Q4_VIDEO_HASH_BIT: u64 = 1u64 << 63;
/// Eight-byte magic prefix tagging pre-decoded RGB24 two-frame video block packets.
pub const Q4_VIDEO_PAIR_MAGIC: &[u8; 8] = b"\x89Q4VPAIR";
/// Byte length of a `Q4_VIDEO_PAIR_MAGIC` packet header (`magic[8] + w[4] + h[4] + hash[8]`).
const VIDEO_PAIR_HEADER_BYTES: usize = 24;
/// FNV-1a 64-bit hash offset basis.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit hash prime multiplier.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// Cooperative BF16 matmul row tile height.
const TILE_M: u32 = 64;
/// Cooperative BF16 matmul column tile width.
const TILE_N: u32 = 64;
/// Four-element vector stride used by `minimax_h3_x_bf16`.
const VEC4_WIDTH: u32 = 4;
/// Threadgroup width for cooperative matmul and FlashAttention kernels.
const MM_THREADS: u32 = 128;
/// Threadgroup width for LayerNorm kernels.
const NORM_THREADS: u32 = 256;
/// Threadgroup width for `minimax_h3_vis_heads`.
const HEADS_THREADS: u32 = 64;
/// Threadgroup width for 1D elementwise kernels.
const ELEM_THREADS: u32 = 256;
/// Threadgroup width along X for 2D grid kernels.
const GRID2D_THREADS: u32 = 32;
/// Safetensors dtype code for BF16 tensors (`'b'`).
const DTYPE_BF16: c_int = b'b' as c_int;
/// Rounding constant added to the low 16 bits for IEEE round-to-nearest-even BF16 conversion.
const BF16_ROUND_BASE: u32 = 0x7fff;
/// Quiet-NaN bit forced when converting NaN FP32 inputs to BF16.
const BF16_QNAN_BIT: u16 = 0x0040;
/// Number of low bits dropped when converting FP32 to BF16.
const BF16_SHIFT: u32 = 16;
/// Exponent bit mask isolating FP32 infinity and NaN values.
const F32_EXP_MASK: u32 = 0x7f80_0000;
/// Mantissa bit mask isolating FP32 NaN payload bits.
const F32_MAN_MASK: u32 = 0x007f_ffff;
/// Midpoint interpolation weight for two-frame video block timestamps.
const MIDPOINT_WEIGHT: f64 = 0.5;
/// Stride of `(t, h, w, pad)` integer M-RoPE entries passed to Metal kernels.
const MROPE_PAD: i32 = 0;

/// One decoded two-frame video block ready for prompt splicing and GPU encoding.
pub struct PreparedVideoBlock {
    /// Prepared `Media` holding `[vh * vw, 1536]` BF16 patch rows and video-tagged hash.
    pub media: Media,
    /// Midpoint timestamp in seconds rendered as `<{timestamp:.1} seconds>` before `<|vision_start|>`.
    pub timestamp_seconds: f64,
}

/// Inline parameters for `minimax_h3_x_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16XParam {
    /// Active input row count.
    m: u32,
    /// Inner row width in floats.
    k: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Non-zero when applying a per-channel scale vector.
    has_scale: u32,
}

/// Inline parameters for `minimax_h3_mm_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16MMParam {
    /// Active output row count.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner reduction width in columns.
    k: u32,
    /// Output row stride in floats.
    ldy: u32,
    /// Non-zero when adding an FP32 bias vector.
    has_bias: u32,
}

/// Inline parameters for `minimax_h3_layernorm`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParam {
    /// Row width in floats.
    n: u32,
    /// Normalization variance floor.
    eps: f32,
}

/// Inline parameters for `minimax_h3_vis_pos_add`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisPosAddParam {
    /// Patch grid height (`height / 16`).
    grid_h: u32,
    /// Patch grid width (`width / 16`).
    grid_w: u32,
}

/// Inline parameters for `minimax_h3_vis_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisHeadsParam {
    /// Active patch token count.
    rows: u32,
    /// Row count padded up to a multiple of 64.
    padded: u32,
    /// Patch grid height.
    grid_h: u32,
    /// Patch grid width.
    grid_w: u32,
}

/// Inline parameters for `minimax_h3_vis_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VisAttendParam {
    /// Active patch token count.
    rows: u32,
    /// Row count padded up to a multiple of 64.
    padded: u32,
}

/// Callback descriptor zero-padding a BF16 weight matrix to 64-aligned dimensions.
#[repr(C)]
#[derive(Clone, Copy)]
struct PaddedBf16Param {
    /// Source safetensors tensor descriptor.
    tensor: Tensor,
    /// Source row count.
    rows_in: usize,
    /// Source column count.
    cols_in: usize,
    /// Destination zero-padded row count.
    rows_out: usize,
    /// Destination zero-padded column count.
    cols_out: usize,
}

/// Callback descriptor expanding a BF16 bias vector into a zero-padded FP32 buffer.
#[repr(C)]
#[derive(Clone, Copy)]
struct PaddedBiasParam {
    /// Source safetensors bias descriptor.
    tensor: Tensor,
    /// Source element count.
    len_in: usize,
    /// Destination zero-padded FP32 element count.
    len_out: usize,
}

/// Raw and 64-aligned matrix dimensions for registering one vision linear layer.
#[derive(Clone, Copy)]
struct VisLinShape {
    /// Source output row count.
    n_raw: usize,
    /// Source input column count.
    k_raw: usize,
    /// Padded output row count.
    n_pad: usize,
    /// Padded input column count.
    k_pad: usize,
}

/// GPU buffer descriptors for one BF16 vision linear layer with FP32 bias.
#[derive(Clone, Copy)]
struct VisLin {
    /// BF16 weight buffer `[n, k]`.
    w: Buf,
    /// FP32 bias buffer `[n]`.
    bias: Buf,
    /// Padded output width.
    n: usize,
    /// Padded input width.
    k: usize,
}

impl VisLin {
    /// Returns an uninitialized zero descriptor.
    const fn empty() -> Self {
        Self {
            w: empty_buf(),
            bias: empty_buf(),
            n: 0,
            k: 0,
        }
    }
}

/// GPU weight buffers for one vision transformer block.
#[derive(Clone, Copy)]
struct VisBlock {
    /// Pre-attention LayerNorm weights `[1152]` FP32.
    norm1_w: Buf,
    /// Pre-attention LayerNorm bias `[1152]` FP32.
    norm1_b: Buf,
    /// Pre-MLP LayerNorm weights `[1152]` FP32.
    norm2_w: Buf,
    /// Pre-MLP LayerNorm bias `[1152]` FP32.
    norm2_b: Buf,
    /// Fused QKV projection `[3456, 1152]`.
    qkv: VisLin,
    /// Attention output projection `[1152, 1152]`.
    proj: VisLin,
    /// MLP first projection padded to `[4352, 1152]`.
    fc1: VisLin,
    /// MLP second projection padded to `[1152, 4352]`.
    fc2: VisLin,
}

impl VisBlock {
    /// Returns an uninitialized zero block descriptor.
    const fn empty() -> Self {
        Self {
            norm1_w: empty_buf(),
            norm1_b: empty_buf(),
            norm2_w: empty_buf(),
            norm2_b: empty_buf(),
            qkv: VisLin::empty(),
            proj: VisLin::empty(),
            fc1: VisLin::empty(),
            fc2: VisLin::empty(),
        }
    }
}

/// GPU weight buffers for the pre-shuffle patch merger projecting to `Q4_HIDDEN`.
#[derive(Clone, Copy)]
struct VisMerger {
    /// Pre-merge LayerNorm weight `[1152]` FP32.
    norm_w: Buf,
    /// Pre-merge LayerNorm bias `[1152]` FP32.
    norm_b: Buf,
    /// First projection `[4608, 4608]`.
    fc1: VisLin,
    /// Output projection `[2048, 4608]`.
    fc2: VisLin,
}

impl VisMerger {
    /// Returns an uninitialized zero merger descriptor.
    const fn empty() -> Self {
        Self {
            norm_w: empty_buf(),
            norm_b: empty_buf(),
            fc1: VisLin::empty(),
            fc2: VisLin::empty(),
        }
    }
}

/// Process-lifetime lazy vision encoder state attached to the Qwen4 backbone.
struct Q4VisionState {
    /// Borrowed Metal GPU handle.
    gpu: *mut Gpu,
    /// Borrowed workspace memory slot used for transient GPU buffers and `Media::rows`.
    work_slot: *mut MemorySlot,
    /// Borrowed open safetensors checkpoint index.
    checkpoint: *mut TensorIndex,
    /// Dependent evictable weight group holding the 333 vision tensors.
    weights: *mut WeightGroup,
    /// True once all 333 vision tensors have been registered in `weights`.
    registered: bool,
    /// Compiled `minimax_h3_x_bf16` kernel handle.
    k_x_bf16: c_int,
    /// Compiled `minimax_h3_mm_bf16` kernel handle.
    k_mm_bf16: c_int,
    /// Compiled `minimax_h3_layernorm` kernel handle.
    k_layernorm: c_int,
    /// Compiled `minimax_h3_add` kernel handle.
    k_add: c_int,
    /// Compiled `minimax_h3_vis_pos_add` kernel handle.
    k_pos_add: c_int,
    /// Compiled `minimax_h3_gelu_tanh` kernel handle.
    k_gelu_tanh: c_int,
    /// Compiled `minimax_h3_gelu_exact` kernel handle.
    k_gelu_exact: c_int,
    /// Compiled `minimax_h3_vis_heads` kernel handle.
    k_heads: c_int,
    /// Compiled `minimax_h3_vis_attend` kernel handle.
    k_attend: c_int,
    /// Patch projection `[1152, 1536]` reshaped from Conv3d weights.
    patch_embed: VisLin,
    /// Learned 48x48 BF16 position embedding table `[2304, 1152]`.
    pos_embed: Buf,
    /// Precomputed FP32 axial 2D RoPE inverse frequencies `[18]`.
    inv_freq: Buf,
    /// 27 transformer blocks.
    blocks: [VisBlock; Q4_VIS_DEPTH],
    /// Pre-shuffle patch merger projecting to `2048` language dims.
    merger: VisMerger,
}

impl Q4VisionState {
    /// Returns a zero-initialized static vision state.
    const fn empty() -> Self {
        Self {
            gpu: ptr::null_mut(),
            work_slot: ptr::null_mut(),
            checkpoint: ptr::null_mut(),
            weights: ptr::null_mut(),
            registered: false,
            k_x_bf16: -1,
            k_mm_bf16: -1,
            k_layernorm: -1,
            k_add: -1,
            k_pos_add: -1,
            k_gelu_tanh: -1,
            k_gelu_exact: -1,
            k_heads: -1,
            k_attend: -1,
            patch_embed: VisLin::empty(),
            pos_embed: empty_buf(),
            inv_freq: empty_buf(),
            blocks: [VisBlock::empty(); Q4_VIS_DEPTH],
            merger: VisMerger::empty(),
        }
    }
}

/// Static lazy vision encoder instance pinned at a fixed address for `WeightGroup` targets.
static mut VISION: Q4VisionState = Q4VisionState::empty();

/// Returns a null-initialized GPU buffer descriptor.
const fn empty_buf() -> Buf {
    Buf {
        gpu: ptr::null_mut(),
        obj: ptr::null_mut(),
        ptr: ptr::null_mut(),
        size: 0,
        off: 0,
        address: 0,
        memory: ptr::null_mut(),
        allocated: 0,
    }
}

/// Converts an IEEE FP32 scalar to BF16 bits using round-to-nearest-even.
#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & F32_EXP_MASK) == F32_EXP_MASK && (bits & F32_MAN_MASK) != 0 {
        return ((bits >> BF16_SHIFT) as u16) | BF16_QNAN_BIT;
    }
    let lsb = (bits >> BF16_SHIFT) & 1;
    let rounded = bits.wrapping_add(BF16_ROUND_BASE + lsb);
    (rounded >> BF16_SHIFT) as u16
}

/// Converts BF16 bits back to an IEEE FP32 scalar.
#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << BF16_SHIFT)
}

/// Returns true when `item` represents a video temporal-pair block rather than a still image.
#[inline]
pub const fn is_video_media(item: &Media) -> bool {
    (item.hash & Q4_VIDEO_HASH_BIT) != 0
}

/// Returns the positive placeholder token ID hashed by PLE for `item`.
#[inline]
pub const fn ple_placeholder_id(item: &Media) -> i32 {
    if is_video_media(item) {
        Q4_VIDEO_PAD_ID
    } else {
        Q4_IMAGE_PAD_ID
    }
}

/// Computes FNV-1a 64-bit hash over `bytes` starting from `seed`.
fn fnv1a_update(mut state: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        state = (state ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    state
}

/// Rounds `(width, height)` to multiples of 32 pixels inside `[min_pixels, max_pixels]`.
///
/// Returns `None` when dimensions are zero or exceed the maximum aspect ratio of 200.
pub fn smart_resize_bounds(
    width: usize,
    height: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Option<(usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let long = width.max(height) as f64;
    let short = width.min(height) as f64;
    if long / short > MAX_ASPECT_RATIO {
        return None;
    }
    let factor = Q4_VIS_CELL;
    let factor_f = factor as f64;
    let mut h_bar = ((height as f64 / factor_f).round() as usize * factor).max(factor);
    let mut w_bar = ((width as f64 / factor_f).round() as usize * factor).max(factor);
    let area = h_bar.saturating_mul(w_bar);
    if area > max_pixels {
        let beta = ((height as f64) * (width as f64) / (max_pixels as f64)).sqrt();
        h_bar = ((height as f64 / beta / factor_f).floor() as usize * factor).max(factor);
        w_bar = ((width as f64 / beta / factor_f).floor() as usize * factor).max(factor);
    } else if area < min_pixels {
        let beta = ((min_pixels as f64) / ((height as f64) * (width as f64))).sqrt();
        h_bar = ((height as f64 * beta / factor_f).ceil() as usize * factor).max(factor);
        w_bar = ((width as f64 * beta / factor_f).ceil() as usize * factor).max(factor);
    }
    Some((w_bar, h_bar))
}

/// Computes resized `(width, height)` for one still image using Qwen4's pixel bounds.
pub fn smart_resize_image(width: usize, height: usize) -> Option<(usize, usize)> {
    smart_resize_bounds(width, height, Q4_IMAGE_MIN_PIXELS, Q4_IMAGE_MAX_PIXELS)
}

/// Computes per-frame resized `(width, height)` for a video clip with `frame_pairs` pairs.
pub fn smart_resize_video(
    frame_pairs: usize,
    width: usize,
    height: usize,
) -> Option<(usize, usize)> {
    if frame_pairs == 0 {
        return None;
    }
    let t_bar = frame_pairs.saturating_mul(Q4_VIS_TEMPORAL);
    let cell_area = Q4_VIS_CELL * Q4_VIS_CELL;
    let max_per_frame = (Q4_VIDEO_MAX_PIXELS / t_bar).max(cell_area);
    let min_per_frame = (Q4_VIDEO_MIN_PIXELS / t_bar).max(cell_area);
    smart_resize_bounds(width, height, min_per_frame, max_per_frame)
}

/// Computes midpoint timestamps (in seconds) for adjacent two-frame video blocks.
///
/// Duplicates the final frame index when `frame_count` is odd.
pub fn video_pair_timestamps(frame_count: usize, fps: f64) -> Vec<f64> {
    if frame_count == 0 || fps <= 0.0 {
        return Vec::new();
    }
    let pairs = frame_count.div_ceil(Q4_VIS_TEMPORAL);
    let last = frame_count - 1;
    let mut out = Vec::with_capacity(pairs);
    for p in 0..pairs {
        let i0 = p * Q4_VIS_TEMPORAL;
        let i1 = (i0 + 1).min(last);
        let t0 = (i0 as f64) / fps;
        let t1 = (i1 as f64) / fps;
        out.push((t0 + t1) * MIDPOINT_WEIGHT);
    }
    out
}

/// Computes 3D M-RoPE `[t, h, w, 0]` coordinates for positions `from..from + len`
/// and returns the updated `mrope_delta` at position `from + len`.
///
/// Expects `media` items to cover disjoint non-empty `[start, start + ntokens)` ranges
/// sorted by ascending `start`. When `from` falls after earlier turns whose media were
/// already prefetched, pass the state's saved `base_delta` at `from`.
pub fn compute_mrope_range(
    from: usize,
    len: usize,
    base_delta: i32,
    media: &[Media],
) -> (Vec<[i32; 4]>, i32) {
    let end = from + len;
    let mut coords = vec![[0i32; 4]; len];
    if len == 0 {
        return (coords, base_delta);
    }

    let split_inside = media.iter().any(|item| {
        item.start >= 0
            && item.ntokens > 0
            && (item.start as usize) < from
            && from < (item.start as usize) + (item.ntokens as usize)
    });
    let mut pos: usize = if from == 0 || split_inside { 0 } else { from };
    let mut cur_rope: i32 = if pos == 0 {
        0
    } else {
        (from as i32) + base_delta
    };

    for item in media {
        if item.start < 0 || item.ntokens <= 0 || item.th <= 0 || item.tw <= 0 {
            continue;
        }
        let s = item.start as usize;
        let n = item.ntokens as usize;
        let e = s + n;
        if e <= pos {
            continue;
        }
        if s >= end {
            break;
        }
        if s > pos {
            let text_end = s.min(end);
            for p in pos..text_end {
                if p >= from {
                    coords[p - from] = [cur_rope, cur_rope, cur_rope, MROPE_PAD];
                }
                cur_rope += 1;
            }
            pos = text_end;
        }
        let th = item.th;
        let tw = item.tw;
        let tw_u = tw as usize;
        let vis_end = e.min(end);
        for p in pos..vis_end {
            if p >= from {
                let rel = p - s;
                let r = (rel / tw_u) as i32;
                let c = (rel % tw_u) as i32;
                coords[p - from] = [cur_rope, cur_rope + r, cur_rope + c, MROPE_PAD];
            }
        }
        if vis_end == e {
            cur_rope += th.max(tw);
        }
        pos = vis_end;
    }

    if pos < end {
        for p in pos..end {
            if p >= from {
                coords[p - from] = [cur_rope, cur_rope, cur_rope, MROPE_PAD];
            }
            cur_rope += 1;
        }
    }

    let max_rope = coords
        .iter()
        .map(|v| v[0].max(v[1]).max(v[2]))
        .max()
        .unwrap_or(cur_rope - 1);
    let delta = max_rope + 1 - (end as i32);
    (coords, delta)
}

/// Packs two aligned RGB24 frames into 2x2 merge-ordered BF16 patches on the C heap.
///
/// Layout per patch row matches `Conv3d` weights `[1152, 3, 2, 16, 16]`:
/// `(channel * 2 + t) * 256 + py * 16 + px`, normalized to `[-1, 1]`.
unsafe fn pack_frame_pair_bf16(rgb0: &[u8], rgb1: &[u8], width: usize, height: usize) -> *mut u16 {
    let vh = height / Q4_VIS_PATCH;
    let vw = width / Q4_VIS_PATCH;
    let th = vh / Q4_VIS_MERGE;
    let tw = vw / Q4_VIS_MERGE;
    let npatches = vh * vw;
    // SAFETY: Allocates zeroed patch memory owned by `Media::patch` and freed via `libc::free`.
    let dst_ptr = unsafe { libc::calloc(npatches * VIS_PATCH_DIM, size_of::<u16>()).cast::<u16>() };
    if dst_ptr.is_null() {
        return ptr::null_mut();
    }
    let frames = [rgb0, rgb1];
    // SAFETY: `dst_ptr` covers `npatches * VIS_PATCH_DIM` writable `u16` values.
    let dst = unsafe { core::slice::from_raw_parts_mut(dst_ptr, npatches * VIS_PATCH_DIM) };
    for by in 0..th {
        for bx in 0..tw {
            for my in 0..Q4_VIS_MERGE {
                for mx in 0..Q4_VIS_MERGE {
                    let tok = ((by * tw + bx) * Q4_VIS_MERGE + my) * Q4_VIS_MERGE + mx;
                    let row = &mut dst[tok * VIS_PATCH_DIM..(tok + 1) * VIS_PATCH_DIM];
                    let y0 = (by * Q4_VIS_MERGE + my) * Q4_VIS_PATCH;
                    let x0 = (bx * Q4_VIS_MERGE + mx) * Q4_VIS_PATCH;
                    for (t, frame) in frames.iter().enumerate() {
                        for py in 0..Q4_VIS_PATCH {
                            let sbase = ((y0 + py) * width + x0) * VIS_RGB_CHANNELS;
                            for px in 0..Q4_VIS_PATCH {
                                let sp = py * Q4_VIS_PATCH + px;
                                let pbase = sbase + px * VIS_RGB_CHANNELS;
                                for c in 0..VIS_RGB_CHANNELS {
                                    let norm = f32::from(frame[pbase + c]) * PIXEL_NORM_SCALE - 1.0;
                                    row[(c * Q4_VIS_TEMPORAL + t) * VIS_PATCH_AREA + sp] =
                                        f32_to_bf16(norm);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    dst_ptr
}

/// Serializes two aligned RGB24 frames into a self-checking packet accepted by `qwen4_prepare_media`.
pub fn encode_video_pair_packet(
    width: usize,
    height: usize,
    hash: u64,
    rgb0: &[u8],
    rgb1: &[u8],
) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(VIDEO_PAIR_HEADER_BYTES + rgb0.len() + rgb1.len());
    pkt.extend_from_slice(Q4_VIDEO_PAIR_MAGIC);
    pkt.extend_from_slice(&(width as u32).to_le_bytes());
    pkt.extend_from_slice(&(height as u32).to_le_bytes());
    pkt.extend_from_slice(&(hash | Q4_VIDEO_HASH_BIT).to_le_bytes());
    pkt.extend_from_slice(rgb0);
    pkt.extend_from_slice(rgb1);
    pkt
}

/// Decodes an encoded MP4/MOV video clip into `(packet_bytes, midpoint_timestamp_seconds)` blocks.
pub fn decode_video_to_pair_packets(
    data: &[u8],
    fps: i32,
    max_frames: i32,
    cancelled: Option<&AtomicI32>,
) -> Result<Vec<(Vec<u8>, f64)>, String> {
    let target_fps = if fps > 0 { fps } else { Q4_VIDEO_DEFAULT_FPS };
    let cap_frames = if max_frames > 0 {
        max_frames
    } else {
        Q4_VIDEO_DEFAULT_MAX_FRAMES
    };
    let decoded = decode_mp4(
        data,
        target_fps,
        0,
        cap_frames,
        VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
        cancelled,
    )?;
    let raw = decoded.raw();
    let count = raw.frame_count.max(0) as usize;
    let width = raw.width.max(0) as usize;
    let height = raw.height.max(0) as usize;
    if count == 0 || width == 0 || height == 0 {
        return Err("video decoded zero frames".to_string());
    }
    let pairs = count.div_ceil(Q4_VIS_TEMPORAL);
    let (out_w, out_h) = smart_resize_video(pairs, width, height)
        .ok_or_else(|| "video dimensions or aspect ratio exceed Qwen4 limits".to_string())?;
    let frame_bytes = width * height * VIS_RGB_CHANNELS;
    let rgb = decoded.rgb_bytes();
    let mut frames = Vec::with_capacity(count);
    for fi in 0..count {
        let src = &rgb[fi * frame_bytes..(fi + 1) * frame_bytes];
        if out_w == width && out_h == height {
            frames.push(src.to_vec());
        } else {
            frames.push(resize_rgb_pillow(
                src,
                width,
                height,
                out_w,
                out_h,
                ResampleFilter::Bicubic,
            ));
        }
    }
    let timestamps = video_pair_timestamps(count, f64::from(target_fps));
    let source_hash = fnv1a_update(FNV_OFFSET, data);
    let last = count - 1;
    let mut out = Vec::with_capacity(pairs);
    for (p, &ts) in timestamps.iter().enumerate() {
        let f0 = &frames[p * Q4_VIS_TEMPORAL];
        let f1 = &frames[(p * Q4_VIS_TEMPORAL + 1).min(last)];
        let hash = fnv1a_update(source_hash, &(p as u64).to_le_bytes()) | Q4_VIDEO_HASH_BIT;
        out.push((encode_video_pair_packet(out_w, out_h, hash, f0, f1), ts));
    }
    Ok(out)
}

/// Attempts to unpack a `Q4_VIDEO_PAIR_MAGIC` packet into `im`, returning `Some(status)`.
unsafe fn try_prepare_video_pair_packet(
    im: *mut Media,
    bytes: &[u8],
    error: *mut *const c_char,
) -> Option<c_int> {
    if bytes.len() < VIDEO_PAIR_HEADER_BYTES || &bytes[..8] != Q4_VIDEO_PAIR_MAGIC {
        return None;
    }
    let out_w = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let out_h = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let hash = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]) | Q4_VIDEO_HASH_BIT;
    let frame_bytes = out_w
        .checked_mul(out_h)
        .and_then(|px| px.checked_mul(VIS_RGB_CHANNELS))?;
    let expected = VIDEO_PAIR_HEADER_BYTES.checked_add(frame_bytes.checked_mul(2)?)?;
    if out_w == 0
        || out_h == 0
        || !out_w.is_multiple_of(Q4_VIS_CELL)
        || !out_h.is_multiple_of(Q4_VIS_CELL)
        || bytes.len() != expected
    {
        return None;
    }
    let rgb0 = &bytes[VIDEO_PAIR_HEADER_BYTES..VIDEO_PAIR_HEADER_BYTES + frame_bytes];
    let rgb1 = &bytes[VIDEO_PAIR_HEADER_BYTES + frame_bytes..expected];
    // SAFETY: `rgb0` and `rgb1` cover `out_w * out_h * 3` aligned bytes each.
    let patch = unsafe { pack_frame_pair_bf16(rgb0, rgb1, out_w, out_h) };
    if patch.is_null() {
        if !error.is_null() {
            // SAFETY: Caller passed a valid writable `error` slot.
            unsafe { *error = c"video patches do not fit in memory".as_ptr() };
        }
        return Some(0);
    }
    let vh = (out_h / Q4_VIS_PATCH) as c_int;
    let vw = (out_w / Q4_VIS_PATCH) as c_int;
    let th = vh / (Q4_VIS_MERGE as c_int);
    let tw = vw / (Q4_VIS_MERGE as c_int);
    // SAFETY: Caller supplies a live writable `im`.
    unsafe {
        *im = Media {
            ntokens: th * tw,
            vh,
            vw,
            th,
            tw,
            patch,
            hash,
            ..Media::default()
        };
    }
    Some(1)
}

/// Decodes and preprocesses one still image into `im` with bicubic resizing and `[-1, 1]` normalization.
///
/// Returns `1` on success or `0` with `*error` populated on decode or allocation failure.
///
/// # Safety
/// `im` must be writable; `data` must cover `len` readable bytes when `len > 0`; `error` may be null.
pub unsafe extern "C" fn qwen4_prepare_media(
    _dir: *const c_char,
    im: *mut Media,
    data: *const c_void,
    len: usize,
    error: *mut *const c_char,
) -> c_int {
    if im.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies readable encoded bytes and writable `im`/`error`.
    unsafe {
        if len >= VIDEO_PAIR_HEADER_BYTES && !data.is_null() {
            let raw_bytes = core::slice::from_raw_parts(data.cast::<u8>(), len);
            if let Some(status) = try_prepare_video_pair_packet(im, raw_bytes, error) {
                return status;
            }
        }
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        let rgb_ptr = image_decode_rgb(data, len, &raw mut w, &raw mut h, error);
        if rgb_ptr.is_null() {
            return 0;
        }
        let src_w = w.max(0) as usize;
        let src_h = h.max(0) as usize;
        let Some((out_w, out_h)) = smart_resize_image(src_w, src_h) else {
            libc::free(rgb_ptr.cast::<c_void>());
            if !error.is_null() {
                *error = c"image dimensions or aspect ratio exceed Qwen4 limits".as_ptr();
            }
            return 0;
        };
        let src_slice = core::slice::from_raw_parts(rgb_ptr, src_w * src_h * VIS_RGB_CHANNELS);
        let resized = if out_w == src_w && out_h == src_h {
            None
        } else {
            Some(resize_rgb_pillow(
                src_slice,
                src_w,
                src_h,
                out_w,
                out_h,
                ResampleFilter::Bicubic,
            ))
        };
        let frame = resized.as_deref().unwrap_or(src_slice);
        let patch = pack_frame_pair_bf16(frame, frame, out_w, out_h);
        libc::free(rgb_ptr.cast::<c_void>());
        if patch.is_null() {
            if !error.is_null() {
                *error = c"image patches do not fit in memory".as_ptr();
            }
            return 0;
        }

        let bytes = if len > 0 && !data.is_null() {
            core::slice::from_raw_parts(data.cast::<u8>(), len)
        } else {
            &[]
        };
        let hash = fnv1a_update(FNV_OFFSET, bytes) & !Q4_VIDEO_HASH_BIT;
        let vh = (out_h / Q4_VIS_PATCH) as c_int;
        let vw = (out_w / Q4_VIS_PATCH) as c_int;
        let th = vh / (Q4_VIS_MERGE as c_int);
        let tw = vw / (Q4_VIS_MERGE as c_int);
        *im = Media {
            ntokens: th * tw,
            vh,
            vw,
            th,
            tw,
            patch,
            hash,
            ..Media::default()
        };
        1
    }
}

/// Converts packed RGB24 video frames `[frame_count, height, width, 3]` into two-frame `Media` blocks.
///
/// Duplicates the last frame when `frame_count` is odd and sets `Q4_VIDEO_HASH_BIT` on each block.
pub fn prepare_video_from_rgb(
    rgb: &[u8],
    frame_count: usize,
    width: usize,
    height: usize,
    fps: f64,
    source_hash: u64,
) -> Result<Vec<PreparedVideoBlock>, String> {
    if frame_count == 0 || width == 0 || height == 0 || fps <= 0.0 {
        return Err(
            "video must contain at least one non-empty frame with positive fps".to_string(),
        );
    }
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(VIS_RGB_CHANNELS))
        .ok_or_else(|| "video frame dimensions overflow".to_string())?;
    if rgb.len() < frame_count.saturating_mul(frame_bytes) {
        return Err("video RGB buffer shorter than declared frames".to_string());
    }
    let pairs = frame_count.div_ceil(Q4_VIS_TEMPORAL);
    let (out_w, out_h) = smart_resize_video(pairs, width, height)
        .ok_or_else(|| "video dimensions or aspect ratio exceed Qwen4 limits".to_string())?;
    let timestamps = video_pair_timestamps(frame_count, fps);
    let vh = (out_h / Q4_VIS_PATCH) as c_int;
    let vw = (out_w / Q4_VIS_PATCH) as c_int;
    let th = vh / (Q4_VIS_MERGE as c_int);
    let tw = vw / (Q4_VIS_MERGE as c_int);

    let mut resized_frames: Vec<Vec<u8>> = Vec::with_capacity(frame_count);
    for fi in 0..frame_count {
        let src = &rgb[fi * frame_bytes..(fi + 1) * frame_bytes];
        if out_w == width && out_h == height {
            resized_frames.push(src.to_vec());
        } else {
            resized_frames.push(resize_rgb_pillow(
                src,
                width,
                height,
                out_w,
                out_h,
                ResampleFilter::Bicubic,
            ));
        }
    }

    let last = frame_count - 1;
    let mut blocks: Vec<PreparedVideoBlock> = Vec::with_capacity(pairs);
    for (p, &ts) in timestamps.iter().enumerate() {
        let f0 = &resized_frames[p * Q4_VIS_TEMPORAL];
        let f1 = &resized_frames[(p * Q4_VIS_TEMPORAL + 1).min(last)];
        // SAFETY: `f0` and `f1` cover `out_w * out_h * 3` bytes each.
        let patch = unsafe { pack_frame_pair_bf16(f0, f1, out_w, out_h) };
        if patch.is_null() {
            for blk in &mut blocks {
                // SAFETY: Releases patches owned by earlier blocks before returning error.
                unsafe { crate::engine::media::media_free(&raw mut blk.media) };
            }
            return Err("video patches do not fit in memory".to_string());
        }
        let pair_tag = (p as u64).to_le_bytes();
        let hash = fnv1a_update(source_hash, &pair_tag) | Q4_VIDEO_HASH_BIT;
        blocks.push(PreparedVideoBlock {
            media: Media {
                ntokens: th * tw,
                vh,
                vw,
                th,
                tw,
                patch,
                hash,
                ..Media::default()
            },
            timestamp_seconds: ts,
        });
    }
    Ok(blocks)
}

/// Decodes an MP4/MOV video payload via AVFoundation and packs two-frame `Media` blocks.
pub fn prepare_video_media(
    data: &[u8],
    fps: i32,
    max_frames: i32,
    cancelled: Option<&AtomicI32>,
) -> Result<Vec<PreparedVideoBlock>, String> {
    let target_fps = if fps > 0 { fps } else { Q4_VIDEO_DEFAULT_FPS };
    let cap_frames = if max_frames > 0 {
        max_frames
    } else {
        Q4_VIDEO_DEFAULT_MAX_FRAMES
    };
    let decoded = decode_mp4(
        data,
        target_fps,
        0,
        cap_frames,
        VIDEO_ENCODE_DEFAULT_TIMEOUT_S,
        cancelled,
    )?;
    let raw = decoded.raw();
    let count = raw.frame_count.max(0) as usize;
    let width = raw.width.max(0) as usize;
    let height = raw.height.max(0) as usize;
    let source_hash = fnv1a_update(FNV_OFFSET, data);
    prepare_video_from_rgb(
        decoded.rgb_bytes(),
        count,
        width,
        height,
        f64::from(target_fps),
        source_hash,
    )
}

/// Generates the 18 FP32 per-axis axial RoPE inverse frequencies `10000^(-i / 18)`.
unsafe extern "C" fn fill_vis_inv_freq(buffer: *mut Buf, _context: *const c_void) {
    // SAFETY: `(*buffer).ptr` holds `VIS_ROPE_FREQS` aligned floats.
    let out =
        unsafe { core::slice::from_raw_parts_mut((*buffer).ptr.cast::<f32>(), VIS_ROPE_FREQS) };
    let total = VIS_ROPE_FREQS as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (1.0 / VIS_ROPE_THETA.powf((i as f64) / total)) as f32;
    }
}

/// Loads a BF16 weight matrix into a zero-padded `[rows_out, cols_out]` destination buffer.
unsafe extern "C" fn fill_padded_bf16(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` points to a valid `PaddedBf16Param`; `(*buffer).ptr` is sized for output.
    unsafe {
        let p = *context.cast::<PaddedBf16Param>();
        let raw_bytes = p.rows_in * p.cols_in * size_of::<u16>();
        let mut raw = vec![0u8; raw_bytes];
        p.tensor.read_exact(&mut raw);
        let dst_bytes = p.rows_out * p.cols_out * size_of::<u16>();
        let dst = core::slice::from_raw_parts_mut((*buffer).ptr, dst_bytes);
        dst.fill(0);
        let in_stride = p.cols_in * size_of::<u16>();
        let out_stride = p.cols_out * size_of::<u16>();
        for r in 0..p.rows_in {
            dst[r * out_stride..r * out_stride + in_stride]
                .copy_from_slice(&raw[r * in_stride..(r + 1) * in_stride]);
        }
    }
}

/// Loads a BF16 bias tensor into a zero-padded FP32 destination buffer.
unsafe extern "C" fn fill_padded_bias(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` points to a valid `PaddedBiasParam`; `(*buffer).ptr` is sized for output.
    unsafe {
        let p = *context.cast::<PaddedBiasParam>();
        let mut raw = vec![0u8; p.len_in * size_of::<u16>()];
        p.tensor.read_exact(&mut raw);
        let dst = core::slice::from_raw_parts_mut((*buffer).ptr.cast::<f32>(), p.len_out);
        dst.fill(0.0);
        for (dst_slot, &pair) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
            *dst_slot = bf16_to_f32(u16::from_le_bytes(pair));
        }
    }
}

/// Registers one BF16 vision linear projection and its FP32 bias, padding when needed.
unsafe fn add_vis_lin(
    group: *mut WeightGroup,
    index: &TensorIndex,
    lin: *mut VisLin,
    shape: VisLinShape,
    prefix: &str,
) {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let w = index.get(w_name.as_bytes());
    let b = index.get(b_name.as_bytes());
    let expected_w = (shape.n_raw as u64) * (shape.k_raw as u64) * (size_of::<u16>() as u64);
    if w.dtype != DTYPE_BF16 || w.size != expected_w {
        die_msg(&format!(
            "qwen4 vision: unexpected weight shape/dtype for {w_name}"
        ));
    }
    if b.dtype != DTYPE_BF16 || b.ndim != 1 || b.shape[0] != shape.n_raw as i64 {
        die_msg(&format!(
            "qwen4 vision: unexpected bias shape/dtype for {b_name}"
        ));
    }
    // SAFETY: `group` and `lin` live at stable process-lifetime addresses.
    unsafe {
        (*lin).n = shape.n_pad;
        (*lin).k = shape.k_pad;
        if shape.n_raw == shape.n_pad && shape.k_raw == shape.k_pad {
            weight_group_add_tensor(group, &raw mut (*lin).w, w, 0);
            weight_group_add_vector(group, &raw mut (*lin).bias, b, 0.0, 0);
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
                shape.n_pad * shape.k_pad * size_of::<u16>(),
                fill_padded_bf16,
                (&raw const wp).cast::<c_void>(),
                size_of::<PaddedBf16Param>(),
            );
            if shape.n_raw == shape.n_pad {
                weight_group_add_vector(group, &raw mut (*lin).bias, b, 0.0, 0);
            } else {
                let bp = PaddedBiasParam {
                    tensor: b,
                    len_in: shape.n_raw,
                    len_out: shape.n_pad,
                };
                weight_group_add_generated(
                    group,
                    &raw mut (*lin).bias,
                    shape.n_pad * size_of::<f32>(),
                    fill_padded_bias,
                    (&raw const bp).cast::<c_void>(),
                    size_of::<PaddedBiasParam>(),
                );
            }
        }
    }
}

/// Lazily registers all 333 `model.visual.*` checkpoint tensors into `VISION.weights`.
unsafe fn register_vision_weights() {
    // SAFETY: Runs on the engine thread after `qwen4_vision_init`.
    unsafe {
        let vs = &raw mut VISION;
        if (*vs).registered {
            return;
        }
        let group = (*vs).weights;
        let index = &*(*vs).checkpoint;

        add_vis_lin(
            group,
            index,
            &raw mut (*vs).patch_embed,
            VisLinShape {
                n_raw: Q4_VIS_DIM,
                k_raw: VIS_PATCH_DIM,
                n_pad: Q4_VIS_DIM,
                k_pad: VIS_PATCH_DIM,
            },
            "model.visual.patch_embed.proj",
        );

        let pe = index.get(b"model.visual.pos_embed.weight");
        if pe.dtype != DTYPE_BF16
            || pe.ndim != 2
            || pe.shape[0] != VIS_POS_ENTRIES as i64
            || pe.shape[1] != Q4_VIS_DIM as i64
        {
            die_msg("qwen4 vision: unexpected model.visual.pos_embed.weight shape");
        }
        weight_group_add_tensor(group, &raw mut (*vs).pos_embed, pe, 0);
        weight_group_add_generated(
            group,
            &raw mut (*vs).inv_freq,
            VIS_ROPE_FREQS * size_of::<f32>(),
            fill_vis_inv_freq,
            ptr::null(),
            0,
        );

        let blocks_ptr = (&raw mut (*vs).blocks).cast::<VisBlock>();
        for i in 0..Q4_VIS_DEPTH {
            let b = blocks_ptr.add(i);
            let pfx = format!("model.visual.blocks.{i}");
            let n1w = index.get(format!("{pfx}.norm1.weight").as_bytes());
            let n1b = index.get(format!("{pfx}.norm1.bias").as_bytes());
            let n2w = index.get(format!("{pfx}.norm2.weight").as_bytes());
            let n2b = index.get(format!("{pfx}.norm2.bias").as_bytes());
            weight_group_add_vector(group, &raw mut (*b).norm1_w, n1w, 0.0, 0);
            weight_group_add_vector(group, &raw mut (*b).norm1_b, n1b, 0.0, 0);
            weight_group_add_vector(group, &raw mut (*b).norm2_w, n2w, 0.0, 0);
            weight_group_add_vector(group, &raw mut (*b).norm2_b, n2b, 0.0, 0);
            add_vis_lin(
                group,
                index,
                &raw mut (*b).qkv,
                VisLinShape {
                    n_raw: VIS_QKV_WIDTH,
                    k_raw: Q4_VIS_DIM,
                    n_pad: VIS_QKV_WIDTH,
                    k_pad: Q4_VIS_DIM,
                },
                &format!("{pfx}.attn.qkv"),
            );
            add_vis_lin(
                group,
                index,
                &raw mut (*b).proj,
                VisLinShape {
                    n_raw: Q4_VIS_DIM,
                    k_raw: Q4_VIS_DIM,
                    n_pad: Q4_VIS_DIM,
                    k_pad: Q4_VIS_DIM,
                },
                &format!("{pfx}.attn.proj"),
            );
            add_vis_lin(
                group,
                index,
                &raw mut (*b).fc1,
                VisLinShape {
                    n_raw: Q4_VIS_INTER,
                    k_raw: Q4_VIS_DIM,
                    n_pad: VIS_MLP_PAD,
                    k_pad: Q4_VIS_DIM,
                },
                &format!("{pfx}.mlp.linear_fc1"),
            );
            add_vis_lin(
                group,
                index,
                &raw mut (*b).fc2,
                VisLinShape {
                    n_raw: Q4_VIS_DIM,
                    k_raw: Q4_VIS_INTER,
                    n_pad: Q4_VIS_DIM,
                    k_pad: VIS_MLP_PAD,
                },
                &format!("{pfx}.mlp.linear_fc2"),
            );
        }

        let nw = index.get(b"model.visual.merger.norm.weight");
        let nb = index.get(b"model.visual.merger.norm.bias");
        if nw.shape[0] != Q4_VIS_DIM as i64 || nb.shape[0] != Q4_VIS_DIM as i64 {
            die_msg("qwen4 vision: unexpected model.visual.merger.norm shape");
        }
        weight_group_add_vector(group, &raw mut (*vs).merger.norm_w, nw, 0.0, 0);
        weight_group_add_vector(group, &raw mut (*vs).merger.norm_b, nb, 0.0, 0);
        add_vis_lin(
            group,
            index,
            &raw mut (*vs).merger.fc1,
            VisLinShape {
                n_raw: VIS_MERGE_DIM,
                k_raw: VIS_MERGE_DIM,
                n_pad: VIS_MERGE_DIM,
                k_pad: VIS_MERGE_DIM,
            },
            "model.visual.merger.linear_fc1",
        );
        add_vis_lin(
            group,
            index,
            &raw mut (*vs).merger.fc2,
            VisLinShape {
                n_raw: Q4_HIDDEN,
                k_raw: VIS_MERGE_DIM,
                n_pad: Q4_HIDDEN,
                k_pad: VIS_MERGE_DIM,
            },
            "model.visual.merger.linear_fc2",
        );
        (*vs).registered = true;
    }
}

/// Initializes the lazy dependent vision `WeightGroup` and resolves vision compute pipelines.
///
/// # Safety
/// `gpu`, `work_slot`, `checkpoint`, and `text_weights` must remain live for the process lifetime.
pub unsafe fn qwen4_vision_init(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    checkpoint: *mut TensorIndex,
    text_weights: *mut WeightGroup,
) {
    // SAFETY: Single-threaded initialization on the engine thread.
    unsafe {
        let vs = &raw mut VISION;
        (*vs).gpu = gpu;
        (*vs).work_slot = work_slot;
        (*vs).checkpoint = checkpoint;
        if (*vs).weights.is_null() {
            (*vs).weights = weight_group_new_dependent(text_weights, c"Qwen4 vision".as_ptr());
        }
        (*vs).k_x_bf16 = gpu_find_kernel(gpu, c"minimax_h3_x_bf16".as_ptr());
        (*vs).k_mm_bf16 = gpu_find_kernel(gpu, c"minimax_h3_mm_bf16".as_ptr());
        (*vs).k_layernorm = gpu_find_kernel(gpu, c"minimax_h3_layernorm".as_ptr());
        (*vs).k_add = gpu_find_kernel(gpu, c"minimax_h3_add".as_ptr());
        (*vs).k_pos_add = gpu_find_kernel(gpu, c"minimax_h3_vis_pos_add".as_ptr());
        (*vs).k_gelu_tanh = gpu_find_kernel(gpu, c"minimax_h3_gelu_tanh".as_ptr());
        (*vs).k_gelu_exact = gpu_find_kernel(gpu, c"minimax_h3_gelu_exact".as_ptr());
        (*vs).k_heads = gpu_find_kernel(gpu, c"minimax_h3_vis_heads".as_ptr());
        (*vs).k_attend = gpu_find_kernel(gpu, c"minimax_h3_vis_attend".as_ptr());
    }
}

/// Dispatches `minimax_h3_x_bf16` followed by `minimax_h3_mm_bf16` with FP32 bias addition.
unsafe fn run_vis_linear(
    vs: *const Q4VisionState,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    xb: *const Buf,
    lin: *const VisLin,
    y: *const Buf,
    rows: u32,
) {
    // SAFETY: Caller supplies an active serial command buffer and live sized buffers.
    unsafe {
        let k_u = (*lin).k as u32;
        let n_u = (*lin).n as u32;
        let padded = rows.next_multiple_of(TILE_M);
        let xp = Bf16XParam {
            m: rows,
            k: k_u,
            lda: k_u,
            has_scale: 0,
        };
        gpu_select_kernel(cmd, (*vs).k_x_bf16);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*vs).inv_freq, 0);
        gpu_bind_buffer(cmd, 2, xb, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const xp).cast::<c_void>(),
            size_of::<Bf16XParam>(),
        );
        gpu_run_kernel(
            cmd,
            (k_u / VEC4_WIDTH).div_ceil(GRID2D_THREADS),
            padded,
            1,
            GRID2D_THREADS,
            1,
            1,
        );

        let mp = Bf16MMParam {
            m: rows,
            n: n_u,
            k: k_u,
            ldy: n_u,
            has_bias: 1,
        };
        gpu_select_kernel(cmd, (*vs).k_mm_bf16);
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

/// Encodes one prepared image or video frame-pair `Media` into BF16 `[ntokens, 2048]` rows.
///
/// Returns `1` on success or `0` when memory does not fit or shutdown is requested.
///
/// # Safety
/// `im` must point to a live `Media` initialized by `qwen4_prepare_media` or `prepare_video_media`.
pub unsafe extern "C" fn qwen4_encode_media(im: *mut Media) -> c_int {
    if im.is_null() {
        return 0;
    }
    // SAFETY: Runs on the engine thread after `qwen4_vision_init`.
    unsafe {
        if !(*im).rows.is_null() {
            return 1;
        }
        let vs = &raw mut VISION;
        if (*vs).checkpoint.is_null()
            || tensor_index_has(
                (*vs).checkpoint,
                c"model.visual.patch_embed.proj.weight".as_ptr(),
            ) == 0
        {
            die_msg("qwen4: checkpoint does not include vision weights");
        }
        if (*im).patch.is_null() || (*im).vh <= 0 || (*im).vw <= 0 || (*im).ntokens <= 0 {
            return 0;
        }

        register_vision_weights();
        let weights = (*vs).weights;
        let gpu = (*vs).gpu;
        let work_slot = (*vs).work_slot;
        let vslot = weight_group_slot(weights);
        memory_pin(vslot, 1);
        if weight_group_load(weights) == 0 {
            memory_pin(vslot, 0);
            return 0;
        }
        weight_group_set_resident(weights, 1);
        gpu_commit_residency(gpu);

        let grid_h = (*im).vh as usize;
        let grid_w = (*im).vw as usize;
        let num_patches = grid_h * grid_w;
        let n_merged = (*im).ntokens as usize;
        let patches_u = num_patches as u32;
        let merged_u = n_merged as u32;
        let padded_u = patches_u.next_multiple_of(TILE_M);
        let padded = padded_u as usize;

        let mut patch_in = gpu_try_alloc_required(
            gpu,
            work_slot,
            num_patches * VIS_PATCH_DIM * size_of::<f32>(),
        );
        let mut h =
            gpu_try_alloc_required(gpu, work_slot, num_patches * Q4_VIS_DIM * size_of::<f32>());
        let mut norm =
            gpu_try_alloc_required(gpu, work_slot, num_patches * Q4_VIS_DIM * size_of::<f32>());
        let mut xb =
            gpu_try_alloc_required(gpu, work_slot, padded * VIS_MERGE_DIM * size_of::<u16>());
        let mut qkv = gpu_try_alloc_required(
            gpu,
            work_slot,
            num_patches * VIS_QKV_WIDTH * size_of::<f32>(),
        );
        let mut attn_out =
            gpu_try_alloc_required(gpu, work_slot, num_patches * Q4_VIS_DIM * size_of::<f32>());
        let head_bytes = Q4_VIS_HEADS * padded * VIS_PAD_HEAD * size_of::<u16>();
        let mut qh = gpu_try_alloc_required(gpu, work_slot, head_bytes);
        let mut kh = gpu_try_alloc_required(gpu, work_slot, head_bytes);
        let mut vh = gpu_try_alloc_required(gpu, work_slot, head_bytes);
        let mut mlp_mid =
            gpu_try_alloc_required(gpu, work_slot, num_patches * VIS_MLP_PAD * size_of::<f32>());
        let mut merge_mid =
            gpu_try_alloc_required(gpu, work_slot, n_merged * VIS_MERGE_DIM * size_of::<f32>());
        let mut out_f32 =
            gpu_try_alloc_required(gpu, work_slot, n_merged * Q4_HIDDEN * size_of::<f32>());

        let mut bufs = [
            &raw mut patch_in,
            &raw mut h,
            &raw mut norm,
            &raw mut xb,
            &raw mut qkv,
            &raw mut attn_out,
            &raw mut qh,
            &raw mut kh,
            &raw mut vh,
            &raw mut mlp_mid,
            &raw mut merge_mid,
            &raw mut out_f32,
        ];
        if bufs.iter().any(|b| (**b).obj.is_null()) {
            for b in &mut bufs {
                if !(**b).obj.is_null() {
                    gpu_free(*b);
                }
            }
            memory_pin(vslot, 0);
            return 0;
        }

        let patch_src = core::slice::from_raw_parts((*im).patch, num_patches * VIS_PATCH_DIM);
        let patch_dst = core::slice::from_raw_parts_mut(
            patch_in.ptr.cast::<f32>(),
            num_patches * VIS_PATCH_DIM,
        );
        for (dst, &src) in patch_dst.iter_mut().zip(patch_src) {
            *dst = bf16_to_f32(src);
        }

        let mut cmd = gpu_begin(gpu);
        run_vis_linear(
            vs,
            &raw mut cmd,
            &raw const patch_in,
            &raw const xb,
            &raw const (*vs).patch_embed,
            &raw const h,
            patches_u,
        );
        let pos_p = VisPosAddParam {
            grid_h: grid_h as u32,
            grid_w: grid_w as u32,
        };
        gpu_select_kernel(&raw mut cmd, (*vs).k_pos_add);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vs).pos_embed, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const pos_p).cast::<c_void>(),
            size_of::<VisPosAddParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (Q4_VIS_DIM as u32).div_ceil(GRID2D_THREADS),
            patches_u,
            1,
            GRID2D_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        let mut last_seq = cmd.number;

        let lnp = LayerNormParam {
            n: Q4_VIS_DIM as u32,
            eps: VIS_NORM_EPS,
        };
        let hp = VisHeadsParam {
            rows: patches_u,
            padded: padded_u,
            grid_h: grid_h as u32,
            grid_w: grid_w as u32,
        };
        let ap = VisAttendParam {
            rows: patches_u,
            padded: padded_u,
        };
        let h_count = patches_u * (Q4_VIS_DIM as u32);
        let mlp_count = patches_u * (VIS_MLP_PAD as u32);
        let blocks_ptr = (&raw const (*vs).blocks).cast::<VisBlock>();
        let mut stopped = false;

        for i in 0..Q4_VIS_DEPTH {
            if is_shutdown_requested() {
                stopped = true;
                break;
            }
            let b = blocks_ptr.add(i);
            cmd = gpu_begin(gpu);

            gpu_select_kernel(&raw mut cmd, (*vs).k_layernorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm1_w, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).norm1_b, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const lnp).cast::<c_void>(),
                size_of::<LayerNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, patches_u, 1, 1, NORM_THREADS, 1, 1);

            run_vis_linear(
                vs,
                &raw mut cmd,
                &raw const norm,
                &raw const xb,
                &raw const (*b).qkv,
                &raw const qkv,
                patches_u,
            );

            gpu_select_kernel(&raw mut cmd, (*vs).k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vs).inv_freq, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const qh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const kh, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const vh, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const hp).cast::<c_void>(),
                size_of::<VisHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (VIS_QKV_PARTS * Q4_VIS_HEADS) as u32,
                padded_u,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*vs).k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const qh, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const kh, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const vh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const attn_out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<VisAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (padded_u / TILE_M) * (Q4_VIS_HEADS as u32),
                1,
                1,
                MM_THREADS,
                1,
                1,
            );

            run_vis_linear(
                vs,
                &raw mut cmd,
                &raw const attn_out,
                &raw const xb,
                &raw const (*b).proj,
                &raw const norm,
                patches_u,
            );

            gpu_select_kernel(&raw mut cmd, (*vs).k_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const norm, 0);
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

            gpu_select_kernel(&raw mut cmd, (*vs).k_layernorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm2_w, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).norm2_b, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const lnp).cast::<c_void>(),
                size_of::<LayerNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, patches_u, 1, 1, NORM_THREADS, 1, 1);

            run_vis_linear(
                vs,
                &raw mut cmd,
                &raw const norm,
                &raw const xb,
                &raw const (*b).fc1,
                &raw const mlp_mid,
                patches_u,
            );

            gpu_select_kernel(&raw mut cmd, (*vs).k_gelu_tanh);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const mlp_mid, 0);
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
                vs,
                &raw mut cmd,
                &raw const mlp_mid,
                &raw const xb,
                &raw const (*b).fc2,
                &raw const norm,
                patches_u,
            );

            gpu_select_kernel(&raw mut cmd, (*vs).k_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const norm, 0);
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

            gpu_commit(&raw mut cmd);
            last_seq = cmd.number;
        }

        if !stopped {
            // Pre-shuffle LayerNorm (`1152`) -> 2x2 merged `[n_merged, 4608]` -> exact GELU -> `[n_merged, 2048]`.
            cmd = gpu_begin(gpu);
            gpu_select_kernel(&raw mut cmd, (*vs).k_layernorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vs).merger.norm_w, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vs).merger.norm_b, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const lnp).cast::<c_void>(),
                size_of::<LayerNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, patches_u, 1, 1, NORM_THREADS, 1, 1);

            run_vis_linear(
                vs,
                &raw mut cmd,
                &raw const norm,
                &raw const xb,
                &raw const (*vs).merger.fc1,
                &raw const merge_mid,
                merged_u,
            );
            let gelu_n = merged_u * (VIS_MERGE_DIM as u32);
            gpu_select_kernel(&raw mut cmd, (*vs).k_gelu_exact);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const merge_mid, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                1,
                (&raw const gelu_n).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                gelu_n.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            run_vis_linear(
                vs,
                &raw mut cmd,
                &raw const merge_mid,
                &raw const xb,
                &raw const (*vs).merger.fc2,
                &raw const out_f32,
                merged_u,
            );
            gpu_commit(&raw mut cmd);
            last_seq = cmd.number;
        }

        gpu_wait_until_finished(gpu, last_seq);

        let ok = if stopped {
            0
        } else {
            let elems = n_merged * Q4_HIDDEN;
            let out_bytes = elems * size_of::<u16>();
            let rows_ptr = memory_host_alloc_required(work_slot, out_bytes).cast::<u16>();
            if rows_ptr.is_null() {
                0
            } else {
                let src = core::slice::from_raw_parts(out_f32.ptr.cast::<f32>(), elems);
                let dst = core::slice::from_raw_parts_mut(rows_ptr, elems);
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = f32_to_bf16(s);
                }
                (*im).rows = rows_ptr;
                (*im).memory = work_slot;
                1
            }
        };

        for b in &mut bufs {
            gpu_free(*b);
        }
        memory_pin(vslot, 0);
        ok
    }
}

/// Returns resident GPU bytes held by the lazy vision `WeightGroup`, or `0` while unloaded.
pub fn qwen4_vision_resident_bytes() -> u64 {
    // SAFETY: Reads static pointer owned by the engine thread.
    unsafe {
        if VISION.weights.is_null() {
            0
        } else {
            weight_group_resident_bytes(VISION.weights)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper creating a lightweight `Media` descriptor for M-RoPE layout tests.
    fn fake_media(start: i32, th: i32, tw: i32, video: bool) -> Media {
        Media {
            start,
            th,
            tw,
            vh: th * 2,
            vw: tw * 2,
            ntokens: th * tw,
            hash: if video { Q4_VIDEO_HASH_BIT | 7 } else { 7 },
            ..Media::default()
        }
    }

    #[test]
    fn smart_resize_enforces_factor_and_pixel_bounds() {
        assert_eq!(smart_resize_image(0, 100), None);
        assert_eq!(smart_resize_image(10, 3000), None);

        let (w_small, h_small) = smart_resize_image(64, 64).expect("upscale small image");
        assert_eq!(w_small % Q4_VIS_CELL, 0);
        assert_eq!(h_small % Q4_VIS_CELL, 0);
        assert!(w_small * h_small >= Q4_IMAGE_MIN_PIXELS);

        let (w_big, h_big) = smart_resize_image(8192, 8192).expect("downscale huge image");
        assert_eq!(w_big % Q4_VIS_CELL, 0);
        assert_eq!(h_big % Q4_VIS_CELL, 0);
        assert!(w_big * h_big <= Q4_IMAGE_MAX_PIXELS);

        let (vw, vh) = smart_resize_video(32, 1920, 1080).expect("resize 64-frame video");
        assert_eq!(vw % Q4_VIS_CELL, 0);
        assert_eq!(vh % Q4_VIS_CELL, 0);
        assert!(vw * vh * 64 <= Q4_VIDEO_MAX_PIXELS);
    }

    #[test]
    fn video_pair_timestamps_duplicates_odd_tail_and_uses_midpoints() {
        let ts = video_pair_timestamps(5, 2.0);
        assert_eq!(ts.len(), 3);
        assert!((ts[0] - 0.25).abs() < 1e-9);
        assert!((ts[1] - 1.25).abs() < 1e-9);
        assert!((ts[2] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn mrope_layout_matches_text_image_and_split_video_with_incremental_resume() {
        // Pure text: diagonal positions and delta 0.
        let (txt, d_txt) = compute_mrope_range(0, 4, 0, &[]);
        assert_eq!(
            txt,
            vec![[0, 0, 0, 0], [1, 1, 1, 0], [2, 2, 2, 0], [3, 3, 3, 0]]
        );
        assert_eq!(d_txt, 0);

        // 2 text tokens, then 2x3 image (6 tokens), then 2 text tokens -> seq_len = 10.
        // Image occupies rope t=2, h=2..4, w=2..5; next text starts at 2 + max(2, 3) = 5.
        let img = fake_media(2, 2, 3, false);
        assert!(!is_video_media(&img));
        assert_eq!(ple_placeholder_id(&img), Q4_IMAGE_PAD_ID);
        let (full, d_full) = compute_mrope_range(0, 10, 0, &[img]);
        assert_eq!(
            full,
            vec![
                [0, 0, 0, 0],
                [1, 1, 1, 0],
                [2, 2, 2, 0],
                [2, 2, 3, 0],
                [2, 2, 4, 0],
                [2, 3, 2, 0],
                [2, 3, 3, 0],
                [2, 3, 4, 0],
                [5, 5, 5, 0],
                [6, 6, 6, 0],
            ]
        );
        assert_eq!(d_full, -3);

        // Two split video frame-pairs separated by 3 timestamp tokens.
        let v0 = fake_media(1, 2, 2, true);
        let v1 = fake_media(8, 2, 2, true);
        assert!(is_video_media(&v0));
        assert_eq!(ple_placeholder_id(&v0), Q4_VIDEO_PAD_ID);
        let (v_full, d_v) = compute_mrope_range(0, 14, 0, &[v0, v1]);
        assert_eq!(v_full[0], [0, 0, 0, 0]);
        assert_eq!(v_full[1], [1, 1, 1, 0]);
        assert_eq!(v_full[4], [1, 2, 2, 0]);
        assert_eq!(v_full[5], [3, 3, 3, 0]);
        assert_eq!(v_full[8], [6, 6, 6, 0]);
        assert_eq!(v_full[11], [6, 7, 7, 0]);
        assert_eq!(v_full[12], [8, 8, 8, 0]);
        assert_eq!(v_full[13], [9, 9, 9, 0]);
        assert_eq!(d_v, -4);

        // Incremental second chunk starting at 6 with prior delta (-2) matches full scan.
        let (_, d_prefix) = compute_mrope_range(0, 6, 0, &[fake_media(1, 2, 2, true)]);
        assert_eq!(d_prefix, -2);
        let (v_tail, d_tail) = compute_mrope_range(6, 8, d_prefix, &[fake_media(8, 2, 2, true)]);
        assert_eq!(v_tail, v_full[6..]);
        assert_eq!(d_tail, d_v);

        // Split right inside an image span (`from = 4` inside `[2..8)`) matches full scan.
        let (mid, d_mid) = compute_mrope_range(4, 6, 0, &[fake_media(2, 2, 3, false)]);
        assert_eq!(mid, full[4..]);
        assert_eq!(d_mid, d_full);
    }

    #[test]
    fn prepare_video_from_rgb_packs_normalized_pairs_and_frees_cleanly() {
        let width = 32usize;
        let height = 32usize;
        let mut rgb = vec![0u8; 3 * width * height * VIS_RGB_CHANNELS];
        // Frame 0: black (-1.0), Frame 1: white (+1.0), Frame 2: white (+1.0, duplicated).
        for px in &mut rgb[width * height * VIS_RGB_CHANNELS..] {
            *px = 255;
        }
        let mut blocks =
            prepare_video_from_rgb(&rgb, 3, width, height, 2.0, FNV_OFFSET).expect("pack video");
        assert_eq!(blocks.len(), 2);
        assert!(is_video_media(&blocks[0].media));
        assert!(is_video_media(&blocks[1].media));
        assert_ne!(blocks[0].media.hash, blocks[1].media.hash);
        assert_eq!(blocks[0].media.ntokens, 1);
        assert!((blocks[0].timestamp_seconds - 0.25).abs() < 1e-9);
        assert!((blocks[1].timestamp_seconds - 1.0).abs() < 1e-9);
        // SAFETY: Reads initialized patch entries from block 0 (`t=0` -> -1.0, `t=1` -> +1.0).
        unsafe {
            let p0 = core::slice::from_raw_parts(blocks[0].media.patch, VIS_PATCH_DIM);
            assert!((bf16_to_f32(p0[0]) + 1.0).abs() < 1e-2);
            assert!((bf16_to_f32(p0[VIS_PATCH_AREA]) - 1.0).abs() < 1e-2);
            for blk in &mut blocks {
                crate::engine::media::media_free(&raw mut blk.media);
            }
        }
    }

    #[test]
    fn video_pair_packet_roundtrips_through_prepare_media_and_rejects_truncation() {
        let width = Q4_VIS_CELL;
        let height = Q4_VIS_CELL;
        let frame_bytes = width * height * VIS_RGB_CHANNELS;
        let rgb0 = vec![0u8; frame_bytes];
        let rgb1 = vec![255u8; frame_bytes];
        let pkt = encode_video_pair_packet(width, height, 0x1234, &rgb0, &rgb1);
        let mut media = Media::default();
        let mut err: *const c_char = ptr::null();
        // SAFETY: `pkt` stays valid for the duration of `qwen4_prepare_media`, and `media` is freed below.
        unsafe {
            assert_eq!(
                qwen4_prepare_media(
                    ptr::null(),
                    &raw mut media,
                    pkt.as_ptr().cast::<c_void>(),
                    pkt.len(),
                    &raw mut err,
                ),
                1
            );
            assert!(is_video_media(&media));
            assert_eq!(media.hash, 0x1234 | Q4_VIDEO_HASH_BIT);
            assert_eq!(media.ntokens, 1);
            let p0 = core::slice::from_raw_parts(media.patch, VIS_PATCH_DIM);
            assert!((bf16_to_f32(p0[0]) + 1.0).abs() < 1e-2);
            assert!((bf16_to_f32(p0[VIS_PATCH_AREA]) - 1.0).abs() < 1e-2);
            crate::engine::media::media_free(&raw mut media);

            let mut bad = Media::default();
            assert_eq!(
                qwen4_prepare_media(
                    ptr::null(),
                    &raw mut bad,
                    pkt.as_ptr().cast::<c_void>(),
                    pkt.len() - 1,
                    &raw mut err,
                ),
                0
            );
        }
    }
}
