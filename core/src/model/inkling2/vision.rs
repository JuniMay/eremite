//! Inkling-2-Mini vision encoder preprocessing, lazy weight loading, and GPU forward pass.
//!
//! Runs a 23-layer Vision Transformer with bilinear 32x32 position embeddings,
//! 2D axial pairwise RoPE (width before height), LayerScale residual additions,
//! and a 2x2 spatial-merge GELU projector into the 2304-wide language stream.

use core::ffi::{c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use std::ffi::CString;

use crate::base::die_msg;
use crate::engine::media::Media;
use crate::engine::safetensors::{TensorIndex, tensor_index_get, tensor_index_has};
use crate::engine::weights::{
    WeightGroup, weight_group_add_padded, weight_group_add_tensor, weight_group_add_vector,
    weight_group_load, weight_group_new_dependent, weight_group_resident_bytes,
    weight_group_set_resident, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_commit_residency,
    gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_run_kernel, gpu_select_kernel, gpu_sync,
    gpu_try_alloc_required,
};
use crate::memory::{MemorySlot, memory_host_alloc_required, memory_pin};
use crate::platform::image::{image_decode_alpha, image_decode_rgb};

use super::{INK2_DIM, empty_buf, to_weight_tensor};

/// Number of Vision Transformer encoder layers.
pub const INK2_VIS_LAYERS: c_int = 23;
/// Vision hidden width in channels.
pub const INK2_VIS_DIM: c_int = 1024;
/// Number of attention heads per vision encoder layer.
pub const INK2_VIS_HEADS: c_int = 16;
/// Channel width of each vision attention head (`1024 / 16 = 64`).
pub const INK2_VIS_HEAD_DIM: c_int = INK2_VIS_DIM / INK2_VIS_HEADS;
/// Intermediate width of each vision MLP block.
pub const INK2_VIS_MLP_DIM: c_int = 4096;
/// Input width of the 2x2 spatial-merge projector (`4 * 1024 = 4096`).
pub const INK2_VIS_PROJ_DIM: c_int = 4096;
/// Pixel edge length of one square vision patch.
pub const INK2_VIS_PATCH: c_int = 20;
/// Spatial-merge factor along each image axis.
pub const INK2_VIS_MERGE: c_int = 2;
/// Pixel edge length of one merged visual token cell (`20 * 2 = 40`).
pub const INK2_VIS_CELL: c_int = INK2_VIS_PATCH * INK2_VIS_MERGE;
/// RGB channel count per pixel.
pub const INK2_VIS_CHANNELS: c_int = 3;
/// Unpadded input element count per patch (`20 * 20 * 3 = 1200`).
pub const INK2_VIS_PATCH_K: c_int = INK2_VIS_PATCH * INK2_VIS_PATCH * INK2_VIS_CHANNELS;
/// Row-padded patch width aligned for Metal BF16 matrix multiplication.
pub const INK2_VIS_PATCH_K_PAD: c_int = 1216;
/// Side length of the learned 2D position embedding grid.
pub const INK2_VIS_POS_GRID: c_int = 32;
/// Total entries in the learned 32x32 position embedding table.
pub const INK2_VIS_POS_ENTRIES: c_int = INK2_VIS_POS_GRID * INK2_VIS_POS_GRID;
/// Number of bilinear interpolation taps per patch position.
pub const INK2_VIS_TAPS: c_int = 4;
/// Number of 2D RoPE `(cos, sin)` rotation pairs per attention head.
pub const INK2_VIS_ROPE_PAIRS: c_int = INK2_VIS_HEAD_DIM / 2;

/// Side length in pixels of one alpha-compositing checkerboard square.
const CHECKER_CELL: c_int = 8;
/// Light gray level for even checkerboard squares.
const CHECKER_LIGHT: c_int = 204;
/// Dark gray level for odd checkerboard squares.
const CHECKER_DARK: c_int = 153;
/// Maximum 8-bit unsigned channel value.
const BYTE_MAX: c_int = 255;
/// Rounding half-step for dividing by `BYTE_MAX`.
const BYTE_HALF: c_int = 127;
/// Fill value applied to padded out-of-bounds pixels before rescaling.
const PIXEL_PAD_RAW: f32 = -1.0;
/// Divisor scaling 8-bit pixels to `[0, 1]`.
const PIXEL_SCALE: f32 = 255.0;
/// Mean subtracted after scaling pixels.
const PIXEL_MEAN: f32 = 0.5;
/// Standard deviation dividing centered pixels into `[-1, 1]`.
const PIXEL_STD: f32 = 0.5;
/// LayerNorm epsilon across the vision tower.
const LAYER_NORM_EPS: f32 = 1e-5;
/// Base frequency for 2D axial pairwise RoPE.
const ROPE_THETA: f32 = 10_000.0;
/// Channel dimension assigned to each spatial RoPE axis (`head_dim / 2`).
const ROPE_SPATIAL_DIM: c_int = INK2_VIS_HEAD_DIM / 2;
/// Rotation pairs assigned to each spatial RoPE axis (`spatial_dim / 2`).
const ROPE_AXIS_PAIRS: usize = (ROPE_SPATIAL_DIM / 2) as usize;
/// Half-cell offset for `align_corners = false` bilinear coordinate mapping.
const CELL_CENTER: f32 = 0.5;
/// Maximum permitted visual token count per image.
const MAX_IMAGE_TOKENS: i64 = 16_384;
/// 64-bit FNV-1a offset basis used to hash encoded input image bytes.
const FNV_OFFSET: u64 = 1_469_598_103_934_665_603;
/// 64-bit FNV-1a prime multiplier.
const FNV_PRIME: u64 = 1_099_511_628_211;
/// Rounding tie constant for FP32-to-BF16 round-to-nearest-even conversion.
const BF16_HALF: u32 = 0x7fff;
/// Bit shift separating the BF16 top 16 bits from an IEEE-754 binary32 word.
const BF16_SHIFT: u32 = 16;

/// Sequence-length padding multiple required by bidirectional vision attention.
const ATTN_PAD: c_int = 64;
/// Query rows handled per attention threadgroup.
const ATTN_Q_GROUP: u32 = 64;
/// Output row tile height of `mm_bf16`.
const MM_TILE_M: u32 = 64;
/// Output column tile width of `mm_bf16`.
const MM_TILE_N: u32 = 64;
/// Threads per threadgroup for `mm_bf16`.
const MM_THREADS: u32 = 128;
/// Threads per threadgroup for `ink2_vis_layernorm`.
const LN_THREADS: u32 = 256;
/// Threads per threadgroup for elementwise cast kernels.
const ELEM_THREADS: u32 = 256;
/// Threads per threadgroup along width for 2D pointwise vision kernels.
const GRID2D_THREADS: u32 = 64;
/// Threads per threadgroup for `ink2_vis_heads_rope`.
const HEADS_THREADS: u32 = INK2_VIS_ROPE_PAIRS as u32;
/// Threads per threadgroup for `ink2_vis_attend`.
const ATTN_THREADS: u32 = 128;
/// Minimum tensor byte size eligible for sector-aligned direct disk reads.
const ALIGN_READ_MIN_BYTES: u64 = 1 << 20;
/// Bitmask verifying 16-byte file offset alignment.
const ALIGN_MASK: u64 = 15;

/// Kernel parameters matching `mm_bf16` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisMmParam {
    /// Active input rows.
    m: u32,
    /// Output columns.
    n: u32,
    /// Inner contraction width.
    k: u32,
    /// Non-zero rounds accumulated outputs to BF16 precision.
    round: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Output row stride in floats.
    ldy: u32,
}

/// Kernel parameters for BF16/FP32 elementwise conversion.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisCastParam {
    /// Total element count to convert.
    count: u32,
}

/// Kernel parameters for assembling `[CLS, patches + bilinear pos_emb]`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisEmbedParam {
    /// Patch count excluding the leading CLS token.
    npatches: u32,
    /// Vision hidden width.
    dim: u32,
}

/// Kernel parameters for `ink2_vis_layernorm`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisLnParam {
    /// Row width in floats.
    dim: u32,
    /// Variance epsilon.
    eps: f32,
}

/// Kernel parameters for `ink2_vis_bias_act`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisBiasActParam {
    /// Active rows.
    rows: u32,
    /// Row width in floats.
    dim: u32,
    /// Non-zero adds the bias vector.
    has_bias: u32,
    /// Non-zero applies exact GELU activation.
    apply_gelu: u32,
}

/// Kernel parameters for `ink2_vis_heads_rope`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisHeadsParam {
    /// Sequence length (`1 + npatches`).
    seq: u32,
    /// Head row stride padded to `ATTN_PAD`.
    padded: u32,
}

/// Kernel parameters for `ink2_vis_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisAttendParam {
    /// Sequence length (`1 + npatches`).
    seq: u32,
    /// Head row stride padded to `ATTN_PAD`.
    padded: u32,
}

/// Kernel parameters for `ink2_vis_layerscale_add`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct VisScaleAddParam {
    /// Active rows.
    rows: u32,
    /// Row width in floats.
    dim: u32,
}

/// Arguments passed to [`vis_mm`] for one BF16 vision linear dispatch.
#[derive(Clone, Copy)]
struct VisMmArgs {
    /// Active input rows.
    m: c_int,
    /// Output columns.
    n: c_int,
    /// Inner contraction width.
    k: c_int,
    /// Non-zero rounds outputs to BF16.
    round: c_int,
    /// Byte offset into input buffer `x`.
    x_off: usize,
}

/// GPU weight buffers for one of the 23 Inkling-2-Mini vision encoder layers.
#[derive(Clone, Copy)]
struct VisLayer {
    /// Pre-attention LayerNorm scale (`FP32 [1024]`).
    ln1_w: Buf,
    /// Pre-attention LayerNorm bias (`FP32 [1024]`).
    ln1_b: Buf,
    /// Pre-MLP LayerNorm scale (`FP32 [1024]`).
    ln2_w: Buf,
    /// Pre-MLP LayerNorm bias (`FP32 [1024]`).
    ln2_b: Buf,
    /// Post-attention LayerScale gamma (`FP32 [1024]`).
    ls1_gamma: Buf,
    /// Post-MLP LayerScale gamma (`FP32 [1024]`).
    ls2_gamma: Buf,
    /// Query projection weights (`BF16 [1024, 1024]`).
    q_w: Buf,
    /// Key projection weights (`BF16 [1024, 1024]`).
    k_w: Buf,
    /// Value projection weights (`BF16 [1024, 1024]`).
    v_w: Buf,
    /// Output projection weights (`BF16 [1024, 1024]`).
    o_w: Buf,
    /// Query projection bias (`FP32 [1024]`).
    q_b: Buf,
    /// Key projection bias (`FP32 [1024]`).
    k_b: Buf,
    /// Value projection bias (`FP32 [1024]`).
    v_b: Buf,
    /// Output projection bias (`FP32 [1024]`).
    o_b: Buf,
    /// MLP expansion projection weights (`BF16 [4096, 1024]`).
    fc1_w: Buf,
    /// MLP contraction projection weights (`BF16 [1024, 4096]`).
    fc2_w: Buf,
    /// MLP expansion bias (`FP32 [4096]`).
    fc1_b: Buf,
    /// MLP contraction bias (`FP32 [1024]`).
    fc2_b: Buf,
}

impl VisLayer {
    /// Returns a zero-initialized vision layer weight block.
    const fn zeroed() -> Self {
        let z = empty_buf();
        Self {
            ln1_w: z,
            ln1_b: z,
            ln2_w: z,
            ln2_b: z,
            ls1_gamma: z,
            ls2_gamma: z,
            q_w: z,
            k_w: z,
            v_w: z,
            o_w: z,
            q_b: z,
            k_b: z,
            v_b: z,
            o_b: z,
            fc1_w: z,
            fc2_w: z,
            fc1_b: z,
            fc2_b: z,
        }
    }
}

/// Module-level state for the lazy Inkling-2-Mini vision encoder.
struct VisionState {
    /// Metal GPU handle shared with the language backbone.
    gpu: *mut Gpu,
    /// Workspace slot counting transient GPU and output host allocations.
    work_slot: *mut MemorySlot,
    /// Open checkpoint tensor index borrowed from the backbone.
    checkpoint: *mut TensorIndex,
    /// Lazy dependent weight group holding all vision tensors.
    weights: *mut WeightGroup,
    /// Non-zero once vision tensor descriptors have been registered.
    registered: c_int,
    /// Class token embedding (`FP32 [1024]`).
    cls_emb: Buf,
    /// Class token position embedding (`FP32 [1024]`).
    cls_pos: Buf,
    /// Learned 32x32 position embedding table (`FP32 [1024, 1024]`).
    pos_table: Buf,
    /// Row-padded patch projection weights (`BF16 [1024, 1216]`).
    patch_w: Buf,
    /// Pre-encoder LayerNorm scale (`FP32 [1024]`).
    ln_pre_w: Buf,
    /// Pre-encoder LayerNorm bias (`FP32 [1024]`).
    ln_pre_b: Buf,
    /// Weights for all 23 encoder layers.
    layers: [VisLayer; INK2_VIS_LAYERS as usize],
    /// Merge projector input weights (`BF16 [4096, 4096]`).
    proj_in_w: Buf,
    /// Merge projector output weights (`BF16 [2304, 4096]`).
    proj_out_w: Buf,
    /// Kernel handle for `mm_bf16`.
    k_mm_bf16: c_int,
    /// Kernel handle for `ink2_vis_bf16_to_f32`.
    k_bf16_to_f32: c_int,
    /// Kernel handle for `ink2_vis_f32_to_bf16`.
    k_f32_to_bf16: c_int,
    /// Kernel handle for `ink2_vis_embed_assemble`.
    k_embed_assemble: c_int,
    /// Kernel handle for `ink2_vis_layernorm`.
    k_layernorm: c_int,
    /// Kernel handle for `ink2_vis_bias_act`.
    k_bias_act: c_int,
    /// Kernel handle for `ink2_vis_heads_rope`.
    k_heads_rope: c_int,
    /// Kernel handle for `ink2_vis_attend`.
    k_attend: c_int,
    /// Kernel handle for `ink2_vis_layerscale_add`.
    k_layerscale_add: c_int,
}

impl VisionState {
    /// Returns a zero-initialized unloaded vision state.
    const fn zeroed() -> Self {
        let z = empty_buf();
        Self {
            gpu: ptr::null_mut(),
            work_slot: ptr::null_mut(),
            checkpoint: ptr::null_mut(),
            weights: ptr::null_mut(),
            registered: 0,
            cls_emb: z,
            cls_pos: z,
            pos_table: z,
            patch_w: z,
            ln_pre_w: z,
            ln_pre_b: z,
            layers: [VisLayer::zeroed(); INK2_VIS_LAYERS as usize],
            proj_in_w: z,
            proj_out_w: z,
            k_mm_bf16: 0,
            k_bf16_to_f32: 0,
            k_f32_to_bf16: 0,
            k_embed_assemble: 0,
            k_layernorm: 0,
            k_bias_act: 0,
            k_heads_rope: 0,
            k_attend: 0,
            k_layerscale_add: 0,
        }
    }
}

/// Process-wide singleton vision encoder state accessed only via raw pointers on the engine thread.
static mut VIS: VisionState = VisionState::zeroed();

/// Returns a raw mutable pointer to the singleton vision state.
#[inline]
const fn vis_state() -> *mut VisionState {
    &raw mut VIS
}

/// Rounds one FP32 value to BF16 using round-to-nearest-even.
#[inline]
fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> BF16_SHIFT) & 1;
    (bits.wrapping_add(BF16_HALF).wrapping_add(lsb) >> BF16_SHIFT) as u16
}

/// Rounds `n` up to a multiple of power-of-two `align`.
#[inline]
const fn align_up(n: c_int, align: c_int) -> c_int {
    (n + align - 1) & !(align - 1)
}

/// Looks up a named tensor inside `index` via printf `"%s"` formatting.
///
/// # Safety
/// `index` must point to a live [`TensorIndex`].
unsafe fn get_tensor(index: *const TensorIndex, name: &str) -> crate::engine::safetensors::Tensor {
    let c_name = CString::new(name).unwrap_or_else(|_| die_msg("invalid vision tensor name"));
    // SAFETY: Caller supplies a live `TensorIndex`; `c_name` is NUL-terminated.
    unsafe { tensor_index_get(index, c"%s".as_ptr(), c_name.as_ptr()) }
}

/// Adds a raw vision weight tensor with aligned direct read when large and 16-byte aligned.
///
/// # Safety
/// `weights` and `dst` must point to live stable objects.
unsafe fn add_vis_raw(
    weights: *mut WeightGroup,
    dst: *mut Buf,
    tensor: crate::engine::safetensors::Tensor,
) {
    let aligned =
        c_int::from(tensor.size >= ALIGN_READ_MIN_BYTES && (tensor.off & ALIGN_MASK) == 0);
    // SAFETY: `to_weight_tensor` preserves the exact `#[repr(C)]` tensor descriptor.
    unsafe { weight_group_add_tensor(weights, dst, to_weight_tensor(tensor), aligned) };
}

/// Registers an FP32 vector weight converted from a checkpoint tensor.
///
/// # Safety
/// `weights`, `index`, and `dst` must point to live stable objects.
unsafe fn add_vis_vec(
    weights: *mut WeightGroup,
    index: *const TensorIndex,
    dst: *mut Buf,
    name: &str,
) {
    // SAFETY: Looks up `name` in live `index` and registers into live `weights`.
    unsafe {
        let t = get_tensor(index, name);
        weight_group_add_vector(weights, dst, to_weight_tensor(t), 0.0, 0);
    }
}

/// Registers every vision tower and projector weight in the lazy dependent weight group once.
///
/// # Safety
/// `VIS` must have been initialized by [`inkling2_vision_init`].
unsafe fn register_vision_weights() {
    let vs = vis_state();
    // SAFETY: Operates through raw pointers to stable module-level `Buf` slots.
    unsafe {
        if (*vs).registered != 0 {
            return;
        }
        let weights = (*vs).weights;
        let ckpt = (*vs).checkpoint;
        add_vis_vec(
            weights,
            ckpt,
            &raw mut (*vs).cls_emb,
            "model.visual.backbone.embeddings.class_embedding",
        );
        add_vis_vec(
            weights,
            ckpt,
            &raw mut (*vs).cls_pos,
            "model.visual.backbone.embeddings.cls_position_embedding",
        );
        add_vis_vec(
            weights,
            ckpt,
            &raw mut (*vs).pos_table,
            "model.visual.backbone.embeddings.position_embedding",
        );
        let patch_t = get_tensor(
            ckpt,
            "model.visual.backbone.embeddings.patch_embedding.weight",
        );
        weight_group_add_padded(
            weights,
            &raw mut (*vs).patch_w,
            to_weight_tensor(patch_t),
            INK2_VIS_PATCH_K_PAD,
        );
        add_vis_vec(
            weights,
            ckpt,
            &raw mut (*vs).ln_pre_w,
            "model.visual.backbone.ln_pre.weight",
        );
        add_vis_vec(
            weights,
            ckpt,
            &raw mut (*vs).ln_pre_b,
            "model.visual.backbone.ln_pre.bias",
        );

        for l in 0..INK2_VIS_LAYERS as usize {
            let vl = (*vs).layers.as_mut_ptr().add(l);
            let prefix = format!("model.visual.backbone.layers.{l}");
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).ln1_w,
                &format!("{prefix}.ln_1.weight"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).ln1_b,
                &format!("{prefix}.ln_1.bias"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).ln2_w,
                &format!("{prefix}.ln_2.weight"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).ln2_b,
                &format!("{prefix}.ln_2.bias"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).ls1_gamma,
                &format!("{prefix}.ls_1.gamma"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).ls2_gamma,
                &format!("{prefix}.ls_2.gamma"),
            );

            add_vis_raw(
                weights,
                &raw mut (*vl).q_w,
                get_tensor(ckpt, &format!("{prefix}.self_attn.q_proj.weight")),
            );
            add_vis_raw(
                weights,
                &raw mut (*vl).k_w,
                get_tensor(ckpt, &format!("{prefix}.self_attn.k_proj.weight")),
            );
            add_vis_raw(
                weights,
                &raw mut (*vl).v_w,
                get_tensor(ckpt, &format!("{prefix}.self_attn.v_proj.weight")),
            );
            add_vis_raw(
                weights,
                &raw mut (*vl).o_w,
                get_tensor(ckpt, &format!("{prefix}.self_attn.out_proj.weight")),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).q_b,
                &format!("{prefix}.self_attn.q_proj.bias"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).k_b,
                &format!("{prefix}.self_attn.k_proj.bias"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).v_b,
                &format!("{prefix}.self_attn.v_proj.bias"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).o_b,
                &format!("{prefix}.self_attn.out_proj.bias"),
            );

            add_vis_raw(
                weights,
                &raw mut (*vl).fc1_w,
                get_tensor(ckpt, &format!("{prefix}.mlp.c_fc.weight")),
            );
            add_vis_raw(
                weights,
                &raw mut (*vl).fc2_w,
                get_tensor(ckpt, &format!("{prefix}.mlp.c_proj.weight")),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).fc1_b,
                &format!("{prefix}.mlp.c_fc.bias"),
            );
            add_vis_vec(
                weights,
                ckpt,
                &raw mut (*vl).fc2_b,
                &format!("{prefix}.mlp.c_proj.bias"),
            );
        }

        add_vis_raw(
            weights,
            &raw mut (*vs).proj_in_w,
            get_tensor(ckpt, "model.visual.proj_in.weight"),
        );
        add_vis_raw(
            weights,
            &raw mut (*vs).proj_out_w,
            get_tensor(ckpt, "model.visual.proj_out.weight"),
        );
        (*vs).registered = 1;
    }
}

/// Dispatches `mm_bf16` on vision matrices (`y = x @ w^T` with optional BF16 rounding).
///
/// # Safety
/// `cmd`, `w`, `x`, and `y` must point to valid live GPU objects.
unsafe fn vis_mm(
    cmd: *mut GpuCommandBuffer,
    w: *const Buf,
    x: *const Buf,
    y: *const Buf,
    args: VisMmArgs,
) {
    let p = VisMmParam {
        m: args.m as u32,
        n: args.n as u32,
        k: args.k as u32,
        round: args.round as u32,
        lda: args.k as u32,
        ldy: args.n as u32,
    };
    let vs = vis_state();
    // SAFETY: Caller provides valid command buffer and resident buffers.
    unsafe {
        gpu_select_kernel(cmd, (*vs).k_mm_bf16);
        gpu_bind_buffer(cmd, 0, w, 0);
        gpu_bind_buffer(cmd, 2, x, args.x_off);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<VisMmParam>(),
        );
        let tiles_n = (args.n as u32).div_ceil(MM_TILE_N);
        let tiles_m = (args.m as u32).div_ceil(MM_TILE_M);
        gpu_run_kernel(cmd, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
    }
}

/// Dispatches vision LayerNorm on `rows` rows of `INK2_VIS_DIM` floats.
///
/// # Safety
/// `cmd`, `x`, `w`, `b`, and `y` must point to valid live GPU objects.
unsafe fn vis_ln(
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    w: *const Buf,
    b: *const Buf,
    y: *const Buf,
    rows: c_int,
) {
    let p = VisLnParam {
        dim: INK2_VIS_DIM as u32,
        eps: LAYER_NORM_EPS,
    };
    let vs = vis_state();
    // SAFETY: Caller provides valid command buffer and resident buffers.
    unsafe {
        gpu_select_kernel(cmd, (*vs).k_layernorm);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, w, 0);
        gpu_bind_buffer(cmd, 2, b, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<VisLnParam>(),
        );
        gpu_run_kernel(cmd, rows as u32, 1, 1, LN_THREADS, 1, 1);
    }
}

/// Composites an 8-bit straight-RGB image and its 8-bit alpha channel onto the
/// 8x8 checkerboard background (204 light / 153 dark).
///
/// # Safety
/// When `width > 0` and `height > 0`, `rgb` must hold `width * height * 3` writable
/// bytes and `alpha` must hold `width * height` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_vision_composite_checkerboard(
    rgb: *mut u8,
    alpha: *const u8,
    width: c_int,
    height: c_int,
) {
    // SAFETY: Caller supplies valid `rgb` and `alpha` buffers covering `width * height`.
    unsafe {
        for y in 0..height {
            let cy = y / CHECKER_CELL;
            for x in 0..width {
                let bg = if ((cy + x / CHECKER_CELL) & 1) == 0 {
                    CHECKER_LIGHT
                } else {
                    CHECKER_DARK
                };
                let idx = (y as usize) * (width as usize) + (x as usize);
                let a = i32::from(*alpha.add(idx));
                let inv_a = BYTE_MAX - a;
                let px = rgb.add(idx * INK2_VIS_CHANNELS as usize);
                for c in 0..INK2_VIS_CHANNELS as usize {
                    let blended = (i32::from(*px.add(c)) * a + bg * inv_a + BYTE_HALF) / BYTE_MAX;
                    *px.add(c) = blended as u8;
                }
            }
        }
    }
}

/// Computes the 4-tap bilinear (`align_corners = false`, border clamp) indices and
/// weights into the 32x32 position embedding table for a `vh x vw` patch grid ordered
/// in 2x2 spatial-merge blocks `(tr, tc, mr, mc)`.
///
/// # Safety
/// `indices` and `weights` must each be writable for `vh * vw * INK2_VIS_TAPS` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_vision_bilinear_taps(
    vh: c_int,
    vw: c_int,
    indices: *mut u32,
    weights: *mut f32,
) {
    let th = vh / INK2_VIS_MERGE;
    let tw = vw / INK2_VIS_MERGE;
    let side = INK2_VIS_POS_GRID;
    let taps = INK2_VIS_TAPS as usize;
    let mut p = 0usize;
    // SAFETY: Caller supplies writable `indices` and `weights` arrays sized for `vh * vw * 4`.
    unsafe {
        for tr in 0..th {
            for tc in 0..tw {
                for mr in 0..INK2_VIS_MERGE {
                    for mc in 0..INK2_VIS_MERGE {
                        let row = tr * INK2_VIS_MERGE + mr;
                        let col = tc * INK2_VIS_MERGE + mc;
                        let sh =
                            (row as f32 + CELL_CENTER) * (side as f32) / (vh as f32) - CELL_CENTER;
                        let sw =
                            (col as f32 + CELL_CENTER) * (side as f32) / (vw as f32) - CELL_CENTER;
                        let fh = sh.floor();
                        let fw = sw.floor();
                        let dh = sh - fh;
                        let dw = sw - fw;
                        let h0 = (fh as c_int).clamp(0, side - 1);
                        let h1 = (fh as c_int + 1).clamp(0, side - 1);
                        let w0 = (fw as c_int).clamp(0, side - 1);
                        let w1 = (fw as c_int + 1).clamp(0, side - 1);
                        let wh0 = 1.0 - dh;
                        let wh1 = dh;
                        let ww0 = 1.0 - dw;
                        let ww1 = dw;
                        let ip = indices.add(p * taps);
                        let wp = weights.add(p * taps);
                        *ip = (h0 * side + w0) as u32;
                        *ip.add(1) = (h0 * side + w1) as u32;
                        *ip.add(2) = (h1 * side + w0) as u32;
                        *ip.add(3) = (h1 * side + w1) as u32;
                        *wp = wh0 * ww0;
                        *wp.add(1) = wh0 * ww1;
                        *wp.add(2) = wh1 * ww0;
                        *wp.add(3) = wh1 * ww1;
                        p += 1;
                    }
                }
            }
        }
    }
}

/// Computes 2D axial pairwise RoPE `(cos, sin)` pairs `[1 + vh * vw, 32, 2]` with
/// CLS at `(0, 0)` and 1-indexed patches `(row + 1, col + 1)`, width frequencies in
/// pairs `0..16` and height frequencies in pairs `16..32`.
///
/// # Safety
/// `cos_sin` must be writable for `(1 + vh * vw) * INK2_VIS_ROPE_PAIRS * 2` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_vision_rope_table(vh: c_int, vw: c_int, cos_sin: *mut f32) {
    let mut inv_freq = [0.0f32; ROPE_AXIS_PAIRS];
    for (k, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0 / ROPE_THETA.powf((2 * k) as f32 / ROPE_SPATIAL_DIM as f32);
    }

    let pairs = INK2_VIS_ROPE_PAIRS as usize;
    // SAFETY: Caller guarantees `cos_sin` covers `(1 + vh * vw) * pairs * 2` floats.
    unsafe {
        for pair in 0..pairs {
            *cos_sin.add(pair * 2) = 1.0;
            *cos_sin.add(pair * 2 + 1) = 0.0;
        }

        let th = vh / INK2_VIS_MERGE;
        let tw = vw / INK2_VIS_MERGE;
        let mut seq_idx = 1usize;
        for tr in 0..th {
            for tc in 0..tw {
                for mr in 0..INK2_VIS_MERGE {
                    for mc in 0..INK2_VIS_MERGE {
                        let ph = (tr * INK2_VIS_MERGE + mr + 1) as f32;
                        let pw = (tc * INK2_VIS_MERGE + mc + 1) as f32;
                        let row = cos_sin.add(seq_idx * pairs * 2);
                        for (k, &freq) in inv_freq.iter().enumerate() {
                            let aw = pw * freq;
                            *row.add(k * 2) = aw.cos();
                            *row.add(k * 2 + 1) = aw.sin();
                            let ah = ph * freq;
                            *row.add((ROPE_AXIS_PAIRS + k) * 2) = ah.cos();
                            *row.add((ROPE_AXIS_PAIRS + k) * 2 + 1) = ah.sin();
                        }
                        seq_idx += 1;
                    }
                }
            }
        }
    }
}

/// Initializes the vision tower's lazy dependent weight group and kernel handles
/// from the loaded language backbone.
///
/// # Safety
/// `gpu`, `work_slot`, `checkpoint`, and `text_weights` must remain valid for the
/// lifetime of the loaded model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_vision_init(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    checkpoint: *mut TensorIndex,
    text_weights: *mut WeightGroup,
) {
    let vs = vis_state();
    // SAFETY: Single-threaded initialization storing borrowed process-lifetime handles.
    unsafe {
        (*vs).gpu = gpu;
        (*vs).work_slot = work_slot;
        (*vs).checkpoint = checkpoint;
        if (*vs).weights.is_null() {
            (*vs).weights =
                weight_group_new_dependent(text_weights, c"Inkling-2-Mini vision".as_ptr());
        }
        (*vs).k_mm_bf16 = gpu_find_kernel(gpu, c"mm_bf16".as_ptr());
        (*vs).k_bf16_to_f32 = gpu_find_kernel(gpu, c"ink2_vis_bf16_to_f32".as_ptr());
        (*vs).k_f32_to_bf16 = gpu_find_kernel(gpu, c"ink2_vis_f32_to_bf16".as_ptr());
        (*vs).k_embed_assemble = gpu_find_kernel(gpu, c"ink2_vis_embed_assemble".as_ptr());
        (*vs).k_layernorm = gpu_find_kernel(gpu, c"ink2_vis_layernorm".as_ptr());
        (*vs).k_bias_act = gpu_find_kernel(gpu, c"ink2_vis_bias_act".as_ptr());
        (*vs).k_heads_rope = gpu_find_kernel(gpu, c"ink2_vis_heads_rope".as_ptr());
        (*vs).k_attend = gpu_find_kernel(gpu, c"ink2_vis_attend".as_ptr());
        (*vs).k_layerscale_add = gpu_find_kernel(gpu, c"ink2_vis_layerscale_add".as_ptr());
    }
}

/// Decodes an image file, composites alpha if present, pads with `-1.0` to whole
/// 40x40 cells, rescales/normalizes to `[-1, 1]`, and packs padded BF16 patches
/// into `im`. Returns `1` on success or `0` with `*error` set.
///
/// # Safety
/// `im` and `error` must be writable; `data` must cover `len` readable bytes when `len > 0`.
/// `dir` is unused and may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_prepare_media(
    _dir: *const c_char,
    im: *mut Media,
    data: *const c_void,
    len: usize,
    error: *mut *const c_char,
) -> c_int {
    // SAFETY: Caller supplies writable `im`/`error` and readable `data[..len]`.
    unsafe {
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        let rgb = image_decode_rgb(data, len, &raw mut w, &raw mut h, error);
        if rgb.is_null() {
            return 0;
        }

        let mut aw: c_int = 0;
        let mut ah: c_int = 0;
        let mut aerr: *const c_char = ptr::null();
        let alpha = image_decode_alpha(data, len, &raw mut aw, &raw mut ah, &raw mut aerr);
        if !alpha.is_null() {
            if aw == w && ah == h {
                inkling2_vision_composite_checkerboard(rgb, alpha, w, h);
            }
            libc::free(alpha.cast::<c_void>());
        }

        let th = (h as u32).div_ceil(INK2_VIS_CELL as u32) as c_int;
        let tw = (w as u32).div_ceil(INK2_VIS_CELL as u32) as c_int;
        let ntokens = i64::from(th) * i64::from(tw);
        if !(1..=MAX_IMAGE_TOKENS).contains(&ntokens) {
            libc::free(rgb.cast::<c_void>());
            if !error.is_null() {
                *error = c"image exceeds maximum Inkling-2-Mini token grid".as_ptr();
            }
            return 0;
        }

        let vh = th * INK2_VIS_MERGE;
        let vw = tw * INK2_VIS_MERGE;
        let npatches = (vh as usize) * (vw as usize);
        let patch_stride = INK2_VIS_PATCH_K_PAD as usize;
        let patches = libc::calloc(npatches * patch_stride, size_of::<u16>()).cast::<u16>();
        if patches.is_null() {
            libc::free(rgb.cast::<c_void>());
            if !error.is_null() {
                *error = c"image patches do not fit in memory".as_ptr();
            }
            return 0;
        }

        let pad_norm = (PIXEL_PAD_RAW / PIXEL_SCALE - PIXEL_MEAN) / PIXEL_STD;
        let pad_bf16 = f32_to_bf16(pad_norm);
        let channels = INK2_VIS_CHANNELS as usize;

        let mut p = 0usize;
        for tr in 0..th {
            for tc in 0..tw {
                for mr in 0..INK2_VIS_MERGE {
                    for mc in 0..INK2_VIS_MERGE {
                        let dst = patches.add(p * patch_stride);
                        let y0 = (tr * INK2_VIS_MERGE + mr) * INK2_VIS_PATCH;
                        let x0 = (tc * INK2_VIS_MERGE + mc) * INK2_VIS_PATCH;
                        for py in 0..INK2_VIS_PATCH {
                            let y = y0 + py;
                            for px in 0..INK2_VIS_PATCH {
                                let x = x0 + px;
                                let cell =
                                    dst.add(((py * INK2_VIS_PATCH + px) as usize) * channels);
                                if y < h && x < w {
                                    let src = rgb.add(
                                        ((y as usize) * (w as usize) + (x as usize)) * channels,
                                    );
                                    for c in 0..channels {
                                        let v = (f32::from(*src.add(c)) / PIXEL_SCALE - PIXEL_MEAN)
                                            / PIXEL_STD;
                                        *cell.add(c) = f32_to_bf16(v);
                                    }
                                } else {
                                    for c in 0..channels {
                                        *cell.add(c) = pad_bf16;
                                    }
                                }
                            }
                        }
                        p += 1;
                    }
                }
            }
        }
        libc::free(rgb.cast::<c_void>());

        let mut hash = FNV_OFFSET;
        let bytes = if len > 0 {
            core::slice::from_raw_parts(data.cast::<u8>(), len)
        } else {
            &[]
        };
        for &byte in bytes {
            hash = (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
        }

        *im = Media {
            ntokens: ntokens as c_int,
            vh,
            vw,
            th,
            tw,
            patch: patches,
            hash,
            ..Media::default()
        };
        1
    }
}

/// Runs the 23-layer vision encoder and 2x2 merge projector on `im.patch` and stores
/// `im.ntokens` BF16 feature rows of width `INK2_DIM` in `im.rows`. Returns `1` on
/// success or `0` when memory does not fit.
///
/// # Safety
/// `im` must point to a live [`Media`] prepared by [`inkling2_prepare_media`], after
/// [`inkling2_vision_init`] has initialized the vision module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_encode_media(im: *mut Media) -> c_int {
    let vs = vis_state();
    // SAFETY: Operates strictly through raw pointers across weight loading and GPU calls.
    unsafe {
        if !(*im).rows.is_null() {
            return 1;
        }
        if tensor_index_has((*vs).checkpoint, c"model.visual.proj_out.weight".as_ptr()) == 0 {
            die_msg("checkpoint does not include Inkling-2-Mini vision weights");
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

        let vh = (*im).vh;
        let vw = (*im).vw;
        let npatches = vh * vw;
        let seq = 1 + npatches;
        let padded = align_up(seq, ATTN_PAD);
        let ntokens = (*im).ntokens;

        let np_u = npatches as usize;
        let seq_u = seq as usize;
        let nt_u = ntokens as usize;
        let dim_u = INK2_VIS_DIM as usize;
        let patch_k_pad_u = INK2_VIS_PATCH_K_PAD as usize;
        let head_bytes = (INK2_VIS_HEADS as usize)
            * (padded as usize)
            * (INK2_VIS_HEAD_DIM as usize)
            * size_of::<u16>();

        let mut patch_bf16 =
            gpu_try_alloc_required(gpu, work_slot, np_u * patch_k_pad_u * size_of::<u16>());
        let mut patch_f32 =
            gpu_try_alloc_required(gpu, work_slot, np_u * patch_k_pad_u * size_of::<f32>());
        let mut patch_emb = gpu_try_alloc_required(gpu, work_slot, np_u * dim_u * size_of::<f32>());
        let mut pos_idx = gpu_try_alloc_required(
            gpu,
            work_slot,
            np_u * (INK2_VIS_TAPS as usize) * size_of::<u32>(),
        );
        let mut pos_w = gpu_try_alloc_required(
            gpu,
            work_slot,
            np_u * (INK2_VIS_TAPS as usize) * size_of::<f32>(),
        );
        let mut rope_cs = gpu_try_alloc_required(
            gpu,
            work_slot,
            seq_u * (INK2_VIS_ROPE_PAIRS as usize) * 2 * size_of::<f32>(),
        );
        let mut x = gpu_try_alloc_required(gpu, work_slot, seq_u * dim_u * size_of::<f32>());
        let mut xn = gpu_try_alloc_required(gpu, work_slot, seq_u * dim_u * size_of::<f32>());
        let mut q = gpu_try_alloc_required(gpu, work_slot, seq_u * dim_u * size_of::<f32>());
        let mut k = gpu_try_alloc_required(gpu, work_slot, seq_u * dim_u * size_of::<f32>());
        let mut v = gpu_try_alloc_required(gpu, work_slot, seq_u * dim_u * size_of::<f32>());
        let mut qh = gpu_try_alloc_required(gpu, work_slot, head_bytes);
        let mut kh = gpu_try_alloc_required(gpu, work_slot, head_bytes);
        let mut vh_buf = gpu_try_alloc_required(gpu, work_slot, head_bytes);
        let mut attn_out = gpu_try_alloc_required(gpu, work_slot, seq_u * dim_u * size_of::<f32>());
        let mut proj_tmp = gpu_try_alloc_required(gpu, work_slot, seq_u * dim_u * size_of::<f32>());
        let mut mlp_h = gpu_try_alloc_required(
            gpu,
            work_slot,
            seq_u * (INK2_VIS_MLP_DIM as usize) * size_of::<f32>(),
        );
        let mut out_f32 = gpu_try_alloc_required(
            gpu,
            work_slot,
            nt_u * (INK2_DIM as usize) * size_of::<f32>(),
        );
        let mut out_bf16 = gpu_try_alloc_required(
            gpu,
            work_slot,
            nt_u * (INK2_DIM as usize) * size_of::<u16>(),
        );

        let all = [
            &raw mut patch_bf16,
            &raw mut patch_f32,
            &raw mut patch_emb,
            &raw mut pos_idx,
            &raw mut pos_w,
            &raw mut rope_cs,
            &raw mut x,
            &raw mut xn,
            &raw mut q,
            &raw mut k,
            &raw mut v,
            &raw mut qh,
            &raw mut kh,
            &raw mut vh_buf,
            &raw mut attn_out,
            &raw mut proj_tmp,
            &raw mut mlp_h,
            &raw mut out_f32,
            &raw mut out_bf16,
        ];
        if all.iter().any(|&buf| !(*buf).is_valid()) {
            for buf in all {
                if (*buf).is_valid() {
                    gpu_free(buf);
                }
            }
            memory_pin(vslot, 0);
            return 0;
        }

        ptr::copy_nonoverlapping((*im).patch.cast::<u8>(), patch_bf16.ptr, patch_bf16.size);
        inkling2_vision_bilinear_taps(vh, vw, pos_idx.ptr.cast::<u32>(), pos_w.ptr.cast::<f32>());
        inkling2_vision_rope_table(vh, vw, rope_cs.ptr.cast::<f32>());

        let mut cmd = gpu_begin(gpu);

        // Convert BF16 patches to FP32 and run patch_embedding.
        let cp_in = VisCastParam {
            count: (npatches * INK2_VIS_PATCH_K_PAD) as u32,
        };
        gpu_select_kernel(&raw mut cmd, (*vs).k_bf16_to_f32);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const patch_bf16, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const patch_f32, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const cp_in).cast::<c_void>(),
            size_of::<VisCastParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            cp_in.count.div_ceil(ELEM_THREADS),
            1,
            1,
            ELEM_THREADS,
            1,
            1,
        );

        vis_mm(
            &raw mut cmd,
            &raw const (*vs).patch_w,
            &raw const patch_f32,
            &raw const patch_emb,
            VisMmArgs {
                m: npatches,
                n: INK2_VIS_DIM,
                k: INK2_VIS_PATCH_K_PAD,
                round: 1,
                x_off: 0,
            },
        );

        // Assemble [CLS, patches + bilinear pos_emb] and run ln_pre.
        let ep = VisEmbedParam {
            npatches: npatches as u32,
            dim: INK2_VIS_DIM as u32,
        };
        let gx_dim = (INK2_VIS_DIM as u32).div_ceil(GRID2D_THREADS);
        let gx_mlp = (INK2_VIS_MLP_DIM as u32).div_ceil(GRID2D_THREADS);
        gpu_select_kernel(&raw mut cmd, (*vs).k_embed_assemble);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const patch_emb, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vs).pos_table, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vs).cls_emb, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*vs).cls_pos, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const pos_idx, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const pos_w, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const xn, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            7,
            (&raw const ep).cast::<c_void>(),
            size_of::<VisEmbedParam>(),
        );
        gpu_run_kernel(&raw mut cmd, gx_dim, seq as u32, 1, GRID2D_THREADS, 1, 1);

        vis_ln(
            &raw mut cmd,
            &raw const xn,
            &raw const (*vs).ln_pre_w,
            &raw const (*vs).ln_pre_b,
            &raw const x,
            seq,
        );

        // 23 Vision Transformer encoder layers.
        let hp = VisHeadsParam {
            seq: seq as u32,
            padded: padded as u32,
        };
        let ap = VisAttendParam {
            seq: seq as u32,
            padded: padded as u32,
        };
        let sp = VisScaleAddParam {
            rows: seq as u32,
            dim: INK2_VIS_DIM as u32,
        };
        let mlp_act = VisBiasActParam {
            rows: seq as u32,
            dim: INK2_VIS_MLP_DIM as u32,
            has_bias: 1,
            apply_gelu: 1,
        };
        let q_tiles = (seq as u32).div_ceil(ATTN_Q_GROUP);

        for l in 0..INK2_VIS_LAYERS as usize {
            let vl = (*vs).layers.as_ptr().add(l);
            vis_ln(
                &raw mut cmd,
                &raw const x,
                &raw const (*vl).ln1_w,
                &raw const (*vl).ln1_b,
                &raw const xn,
                seq,
            );
            let sq_args = VisMmArgs {
                m: seq,
                n: INK2_VIS_DIM,
                k: INK2_VIS_DIM,
                round: 1,
                x_off: 0,
            };
            vis_mm(
                &raw mut cmd,
                &raw const (*vl).q_w,
                &raw const xn,
                &raw const q,
                sq_args,
            );
            vis_mm(
                &raw mut cmd,
                &raw const (*vl).k_w,
                &raw const xn,
                &raw const k,
                sq_args,
            );
            vis_mm(
                &raw mut cmd,
                &raw const (*vl).v_w,
                &raw const xn,
                &raw const v,
                sq_args,
            );

            gpu_select_kernel(&raw mut cmd, (*vs).k_heads_rope);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const q, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const k, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const v, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*vl).q_b, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*vl).k_b, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const (*vl).v_b, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const rope_cs, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const qh, 0);
            gpu_bind_buffer(&raw mut cmd, 8, &raw const kh, 0);
            gpu_bind_buffer(&raw mut cmd, 9, &raw const vh_buf, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                10,
                (&raw const hp).cast::<c_void>(),
                size_of::<VisHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                INK2_VIS_HEADS as u32,
                padded as u32,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*vs).k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const qh, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const kh, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const vh_buf, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const attn_out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<VisAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                q_tiles * (INK2_VIS_HEADS as u32),
                1,
                1,
                ATTN_THREADS,
                1,
                1,
            );

            vis_mm(
                &raw mut cmd,
                &raw const (*vl).o_w,
                &raw const attn_out,
                &raw const proj_tmp,
                sq_args,
            );
            gpu_select_kernel(&raw mut cmd, (*vs).k_layerscale_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const x, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const proj_tmp, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vl).o_b, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*vl).ls1_gamma, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const sp).cast::<c_void>(),
                size_of::<VisScaleAddParam>(),
            );
            gpu_run_kernel(&raw mut cmd, gx_dim, seq as u32, 1, GRID2D_THREADS, 1, 1);

            vis_ln(
                &raw mut cmd,
                &raw const x,
                &raw const (*vl).ln2_w,
                &raw const (*vl).ln2_b,
                &raw const xn,
                seq,
            );
            vis_mm(
                &raw mut cmd,
                &raw const (*vl).fc1_w,
                &raw const xn,
                &raw const mlp_h,
                VisMmArgs {
                    m: seq,
                    n: INK2_VIS_MLP_DIM,
                    k: INK2_VIS_DIM,
                    round: 1,
                    x_off: 0,
                },
            );
            gpu_select_kernel(&raw mut cmd, (*vs).k_bias_act);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const mlp_h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vl).fc1_b, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const mlp_act).cast::<c_void>(),
                size_of::<VisBiasActParam>(),
            );
            gpu_run_kernel(&raw mut cmd, gx_mlp, seq as u32, 1, GRID2D_THREADS, 1, 1);

            vis_mm(
                &raw mut cmd,
                &raw const (*vl).fc2_w,
                &raw const mlp_h,
                &raw const proj_tmp,
                VisMmArgs {
                    m: seq,
                    n: INK2_VIS_DIM,
                    k: INK2_VIS_MLP_DIM,
                    round: 1,
                    x_off: 0,
                },
            );
            gpu_select_kernel(&raw mut cmd, (*vs).k_layerscale_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const x, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const proj_tmp, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vl).fc2_b, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*vl).ls2_gamma, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const sp).cast::<c_void>(),
                size_of::<VisScaleAddParam>(),
            );
            gpu_run_kernel(&raw mut cmd, gx_dim, seq as u32, 1, GRID2D_THREADS, 1, 1);
        }

        // Drop CLS row 0; remaining 4 * ntokens rows of 1024 are contiguous as [ntokens, 4096].
        let patch_byte_off = dim_u * size_of::<f32>();
        vis_mm(
            &raw mut cmd,
            &raw const (*vs).proj_in_w,
            &raw const x,
            &raw const mlp_h,
            VisMmArgs {
                m: ntokens,
                n: INK2_VIS_PROJ_DIM,
                k: INK2_VIS_PROJ_DIM,
                round: 1,
                x_off: patch_byte_off,
            },
        );
        let proj_act = VisBiasActParam {
            rows: ntokens as u32,
            dim: INK2_VIS_PROJ_DIM as u32,
            has_bias: 0,
            apply_gelu: 1,
        };
        gpu_select_kernel(&raw mut cmd, (*vs).k_bias_act);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const mlp_h, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vs).ln_pre_b, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const proj_act).cast::<c_void>(),
            size_of::<VisBiasActParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            gx_mlp,
            ntokens as u32,
            1,
            GRID2D_THREADS,
            1,
            1,
        );

        vis_mm(
            &raw mut cmd,
            &raw const (*vs).proj_out_w,
            &raw const mlp_h,
            &raw const out_f32,
            VisMmArgs {
                m: ntokens,
                n: INK2_DIM,
                k: INK2_VIS_PROJ_DIM,
                round: 1,
                x_off: 0,
            },
        );
        let cp_out = VisCastParam {
            count: (ntokens * INK2_DIM) as u32,
        };
        gpu_select_kernel(&raw mut cmd, (*vs).k_f32_to_bf16);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const out_f32, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const out_bf16, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const cp_out).cast::<c_void>(),
            size_of::<VisCastParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            cp_out.count.div_ceil(ELEM_THREADS),
            1,
            1,
            ELEM_THREADS,
            1,
            1,
        );

        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);

        let out_bytes = nt_u * (INK2_DIM as usize) * size_of::<u16>();
        let rows_ptr = memory_host_alloc_required(work_slot, out_bytes).cast::<u16>();
        ptr::copy_nonoverlapping(out_bf16.ptr, rows_ptr.cast::<u8>(), out_bytes);
        (*im).rows = rows_ptr;
        (*im).memory = work_slot;

        for buf in all {
            gpu_free(buf);
        }
        memory_pin(vslot, 0);
        1
    }
}

/// Returns the resident bytes of the lazy vision weight group, or `0` while unloaded.
#[unsafe(no_mangle)]
pub extern "C" fn inkling2_vision_resident_bytes() -> u64 {
    let vs = vis_state();
    // SAFETY: Reads the module-level weight-group pointer and forwards null safely.
    unsafe {
        if (*vs).weights.is_null() {
            0
        } else {
            weight_group_resident_bytes((*vs).weights)
        }
    }
}
