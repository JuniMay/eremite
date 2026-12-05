//! Optional BF16 LoRA adapter for MiniMax-H3 DiT and TokenRefiner projections.
//!
//! Deltas run at inference time as low-rank BF16 residuals
//! `y += (strength * alpha / rank) * (B @ (A @ x))` on unrotated activations so
//! INT8-ConvRot base weights are never re-quantized.

use core::ffi::{CStr, c_char, c_float, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;

use crate::base::die_msg;
use crate::engine::safetensors::{Tensor, TensorIndex, tensor_index_close, tensor_index_open_file};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_free,
    weight_group_load, weight_group_new, weight_group_required_bytes, weight_group_resident_bytes,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_bind_buffer, gpu_copy_bytes, gpu_find_kernel, gpu_run_kernel,
    gpu_select_kernel,
};
use crate::memory::MemoryAccount;

use super::quant::{
    MINIMAX_H3_QKV_PARTS, MINIMAX_H3_VEC4_WIDTH, PaddedBf16Param, bf16_to_f32, c_alloc_zeroed,
    fill_padded_bf16, get_tensor, has_tensor, minimax_h3_read_tensor_bytes, to_weight_tensor,
};

/// Number of TokenRefiner blocks that a MiniMax-H3 LoRA may patch.
pub const MINIMAX_H3_LORA_REFINER_LAYERS: c_int = 2;

/// Number of DiT blocks that a MiniMax-H3 LoRA may patch.
pub const MINIMAX_H3_LORA_DIT_LAYERS: c_int = 50;

/// Residual stream hidden width shared by DiT and TokenRefiner blocks.
const LORA_DIM: c_int = 5376;

/// Inner attention projection width (56 heads of 128 dims).
const LORA_INNER: c_int = 7168;

/// Fused QKV projection output width (`3 * LORA_INNER`).
const LORA_QKV_WIDTH: c_int = MINIMAX_H3_QKV_PARTS * LORA_INNER;

/// SwiGLU MLP hidden width.
const LORA_FFN_DIM: c_int = 14336;

/// SwiGLU fused gate-and-value projection width (`2 * LORA_FFN_DIM`).
const LORA_FC1_WIDTH: c_int = 2 * LORA_FFN_DIM;

/// Row tile height matching `minimax_h3_dit.metal` and `minimax_h3_quant.metal`.
const TILE_M: u32 = 64;

/// Output column tile width matching `minimax_h3_dit.metal`.
const TILE_N: u32 = 64;

/// Threads per threadgroup for cooperative BF16 matrix multiplication.
const MM_THREADS: u32 = 128;

/// Threads per threadgroup along X for `minimax_h3_x_bf16`.
const GRID2D_THREADS: u32 = 32;

/// Alignment of the LoRA rank dimension required by 64 by 64 BF16 matmul tiles.
const RANK_ALIGN: usize = 64;

/// Parameters passed to `minimax_h3_x_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoraBf16XParam {
    /// Active row count.
    m: u32,
    /// Inner width in floats.
    k: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Non-zero when a per-channel scale vector is active.
    has_scale: u32,
}

/// Parameters passed to `minimax_h3_mm_bf16_out_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoraBf16MMParam {
    /// Active row count.
    m: u32,
    /// Output column count.
    n: u32,
    /// Inner reduction width.
    k: u32,
    /// Output row stride in BF16 elements.
    ldy: u32,
    /// Non-zero when a bias vector is added.
    has_bias: u32,
}

/// Parameters passed to `minimax_h3_mm_bf16_add`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LoraBf16MMAddParam {
    /// Active row count.
    m: u32,
    /// Output column count.
    n: u32,
    /// Inner reduction width.
    k: u32,
    /// Output row stride in floats.
    ldy: u32,
    /// Runtime multiplier applied to the low-rank product before adding into `y`.
    scale: f32,
}

/// Low-rank BF16 adapter weights for one linear projection.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MinimaxH3LoraTarget {
    /// Down-projection BF16 matrix `[rank, k]`, zero-padded along `rank` to a multiple of 64.
    pub a: Buf,
    /// Up-projection BF16 matrix `[n, rank]`, zero-padded along `rank` to a multiple of 64.
    pub b: Buf,
    /// Padded adapter rank.
    pub rank: c_int,
    /// Output projection width.
    pub n: c_int,
    /// Input projection width.
    pub k: c_int,
    /// Non-zero when this projection is present in the LoRA file.
    pub present: c_int,
    /// Checkpoint alpha divided by unpadded training rank.
    pub scale: c_float,
}

/// Adapter targets for one TokenRefiner or DiT transformer block.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MinimaxH3LoraBlock {
    /// Fused QKV projection adapter.
    pub qkv_proj: MinimaxH3LoraTarget,
    /// Attention output projection adapter.
    pub out_proj: MinimaxH3LoraTarget,
    /// SwiGLU MLP gate/value projection adapter.
    pub fc1: MinimaxH3LoraTarget,
    /// SwiGLU MLP down-projection adapter.
    pub fc2: MinimaxH3LoraTarget,
}

/// Loaded MiniMax-H3 BF16 LoRA adapter handle.
pub struct MinimaxH3Lora {
    /// Open safetensors file backing the LoRA weights.
    tensors: *mut TensorIndex,
    /// Full-residence weight group holding all loaded LoRA matrices.
    weights: *mut WeightGroup,
    /// Adapter blocks for the two TokenRefiner layers.
    refiner: [MinimaxH3LoraBlock; MINIMAX_H3_LORA_REFINER_LAYERS as usize],
    /// Adapter blocks for the 50 DiT layers.
    blocks: [MinimaxH3LoraBlock; MINIMAX_H3_LORA_DIT_LAYERS as usize],
    /// Maximum padded rank across all loaded projections.
    max_rank: c_int,
    /// Global runtime adapter strength multiplier.
    strength: c_float,
    /// Compiled `minimax_h3_x_bf16` kernel index.
    k_x_bf16: c_int,
    /// Compiled `minimax_h3_mm_bf16_out_bf16` kernel index.
    k_mm_bf16_out_bf16: c_int,
    /// Compiled `minimax_h3_mm_bf16_add` kernel index.
    k_mm_bf16_add: c_int,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<LoraBf16XParam>() == 16);
    assert!(size_of::<LoraBf16MMParam>() == 20);
    assert!(size_of::<LoraBf16MMAddParam>() == 20);
    assert!(size_of::<MinimaxH3LoraTarget>() == 152);
    assert!(offset_of!(MinimaxH3LoraTarget, a) == 0);
    assert!(offset_of!(MinimaxH3LoraTarget, b) == 64);
    assert!(offset_of!(MinimaxH3LoraTarget, rank) == 128);
    assert!(offset_of!(MinimaxH3LoraTarget, n) == 132);
    assert!(offset_of!(MinimaxH3LoraTarget, k) == 136);
    assert!(offset_of!(MinimaxH3LoraTarget, present) == 140);
    assert!(offset_of!(MinimaxH3LoraTarget, scale) == 144);
    assert!(size_of::<MinimaxH3LoraBlock>() == 608);
};

/// Reads a scalar alpha tensor (FP32 or BF16) from the LoRA safetensors file.
///
/// # Safety
/// `tensor.fd` must be an open file descriptor containing the scalar bytes at `tensor.off`.
unsafe fn read_alpha_scalar(tensor: Tensor) -> f32 {
    if tensor.dtype == c_int::from(b'f') && tensor.size == size_of::<f32>() as u64 {
        let mut value = 0.0_f32;
        // SAFETY: `value` holds 4 writable bytes; caller provides a valid `tensor`.
        unsafe {
            minimax_h3_read_tensor_bytes(
                tensor,
                (&raw mut value).cast::<c_void>(),
                size_of::<f32>(),
            );
        }
        return value;
    }
    if tensor.dtype == c_int::from(b'b') && tensor.size == size_of::<u16>() as u64 {
        let mut half_bits = 0u16;
        // SAFETY: `half_bits` holds 2 writable bytes; caller provides a valid `tensor`.
        unsafe {
            minimax_h3_read_tensor_bytes(
                tensor,
                (&raw mut half_bits).cast::<c_void>(),
                size_of::<u16>(),
            );
        }
        return bf16_to_f32(half_bits);
    }
    die_msg(&format!(
        "unsupported LoRA alpha tensor dtype {} size {}",
        tensor.dtype, tensor.size
    ));
}

/// Registers one optional LoRA target (`lora_A`, `lora_B`, and `alpha`) under `prefix`,
/// checking both `diffusion_model.<prefix>` and bare `<prefix>` keys.
///
/// # Safety
/// `lora` and `target` must point to live stable heap storage from `minimax_h3_lora_open`.
unsafe fn add_lora_target(
    lora: *mut MinimaxH3Lora,
    target: *mut MinimaxH3LoraTarget,
    n: c_int,
    k: c_int,
    prefix: &str,
) -> c_int {
    // SAFETY: Caller supplies live `lora` with open `tensors`/`weights` and stable `target`.
    unsafe {
        *target = MinimaxH3LoraTarget::default();
        let tensors = (*lora).tensors;
        let full = if has_tensor(tensors, &format!("diffusion_model.{prefix}.lora_A.weight")) {
            format!("diffusion_model.{prefix}")
        } else if has_tensor(tensors, &format!("{prefix}.lora_A.weight")) {
            prefix.to_string()
        } else {
            return 0;
        };

        let ta = get_tensor(tensors, &format!("{full}.lora_A.weight"));
        let tb = get_tensor(tensors, &format!("{full}.lora_B.weight"));
        if ta.dtype != c_int::from(b'b')
            || ta.ndim != 2
            || ta.shape[1] != i64::from(k)
            || ta.shape[0] <= 0
        {
            die_msg(&format!("unexpected LoRA A shape for {full}"));
        }
        let rank_raw = ta.shape[0] as c_int;
        if tb.dtype != c_int::from(b'b')
            || tb.ndim != 2
            || tb.shape[0] != i64::from(n)
            || tb.shape[1] != i64::from(rank_raw)
        {
            die_msg(&format!("unexpected LoRA B shape for {full}"));
        }

        let alpha_key = format!("{full}.alpha");
        let alpha = if has_tensor(tensors, &alpha_key) {
            read_alpha_scalar(get_tensor(tensors, &alpha_key))
        } else {
            rank_raw as f32
        };

        let rank_pad = (rank_raw as usize).next_multiple_of(RANK_ALIGN) as c_int;
        (*target).rank = rank_pad;
        (*target).n = n;
        (*target).k = k;
        (*target).present = 1;
        (*target).scale = alpha / rank_raw as f32;

        let weights = (*lora).weights;
        if rank_raw == rank_pad {
            weight_group_add_tensor(weights, &raw mut (*target).a, to_weight_tensor(ta), 0);
            weight_group_add_tensor(weights, &raw mut (*target).b, to_weight_tensor(tb), 0);
        } else {
            let pa = PaddedBf16Param {
                tensor: ta,
                rows_in: rank_raw,
                cols_in: k,
                rows_out: rank_pad,
                cols_out: k,
            };
            let pb = PaddedBf16Param {
                tensor: tb,
                rows_in: n,
                cols_in: rank_raw,
                rows_out: n,
                cols_out: rank_pad,
            };
            weight_group_add_generated(
                weights,
                &raw mut (*target).a,
                (rank_pad as usize) * (k as usize) * size_of::<u16>(),
                fill_padded_bf16,
                (&raw const pa).cast::<c_void>(),
                size_of::<PaddedBf16Param>(),
            );
            weight_group_add_generated(
                weights,
                &raw mut (*target).b,
                (n as usize) * (rank_pad as usize) * size_of::<u16>(),
                fill_padded_bf16,
                (&raw const pb).cast::<c_void>(),
                size_of::<PaddedBf16Param>(),
            );
        }
        if rank_pad > (*lora).max_rank {
            (*lora).max_rank = rank_pad;
        }
        1
    }
}

/// Registers the four linear targets of one TokenRefiner or DiT block.
///
/// # Safety
/// `lora` and `blk` must point to live stable heap storage initialized in `minimax_h3_lora_open`.
unsafe fn add_lora_block(
    lora: *mut MinimaxH3Lora,
    blk: *mut MinimaxH3LoraBlock,
    block_prefix: &str,
) -> c_int {
    // SAFETY: Caller supplies live `lora` and stable `blk` pointer.
    unsafe {
        let mut found = 0;
        found += add_lora_target(
            lora,
            &raw mut (*blk).qkv_proj,
            LORA_QKV_WIDTH,
            LORA_DIM,
            &format!("{block_prefix}.attn.qkv_proj"),
        );
        found += add_lora_target(
            lora,
            &raw mut (*blk).out_proj,
            LORA_DIM,
            LORA_INNER,
            &format!("{block_prefix}.attn.out_proj"),
        );
        found += add_lora_target(
            lora,
            &raw mut (*blk).fc1,
            LORA_FC1_WIDTH,
            LORA_DIM,
            &format!("{block_prefix}.mlp.fc1"),
        );
        found += add_lora_target(
            lora,
            &raw mut (*blk).fc2,
            LORA_DIM,
            LORA_FFN_DIM,
            &format!("{block_prefix}.mlp.fc2"),
        );
        found
    }
}

/// Opens a ComfyUI-format MiniMax-H3 BF16 LoRA safetensors file at `path` with runtime
/// multiplier `strength` (typically `1.0`). Does not load GPU weight buffers until
/// `minimax_h3_lora_load` is called.
///
/// # Safety
/// `gpu` and `account` must point to live objects outliving the returned handle, and `path`
/// must be a valid NUL-terminated filesystem path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    path: *const c_char,
    strength: c_float,
) -> *mut MinimaxH3Lora {
    if gpu.is_null() || account.is_null() || path.is_null() {
        die_msg("invalid MiniMax-H3 LoRA open arguments");
    }
    let lora = c_alloc_zeroed(size_of::<MinimaxH3Lora>()).cast::<MinimaxH3Lora>();
    // SAFETY: `lora` is a fresh zero-initialized heap allocation at a stable address; `gpu`,
    // `account`, and `path` were validated non-null and follow caller contract.
    unsafe {
        (*lora).strength = strength;
        (*lora).tensors = tensor_index_open_file(path);
        (*lora).weights = weight_group_new(gpu, account, c"minimax-h3-dit-lora".as_ptr());

        (*lora).k_x_bf16 = gpu_find_kernel(gpu, c"minimax_h3_x_bf16".as_ptr());
        (*lora).k_mm_bf16_out_bf16 = gpu_find_kernel(gpu, c"minimax_h3_mm_bf16_out_bf16".as_ptr());
        (*lora).k_mm_bf16_add = gpu_find_kernel(gpu, c"minimax_h3_mm_bf16_add".as_ptr());

        let mut total_found = 0;
        let refiner_ptr = (&raw mut (*lora).refiner).cast::<MinimaxH3LoraBlock>();
        for i in 0..MINIMAX_H3_LORA_REFINER_LAYERS {
            total_found += add_lora_block(
                lora,
                refiner_ptr.add(i as usize),
                &format!("token_refiner.blocks.{i}"),
            );
        }
        let blocks_ptr = (&raw mut (*lora).blocks).cast::<MinimaxH3LoraBlock>();
        for i in 0..MINIMAX_H3_LORA_DIT_LAYERS {
            total_found += add_lora_block(lora, blocks_ptr.add(i as usize), &format!("blocks.{i}"));
        }
        if total_found == 0 {
            let path_str = CStr::from_ptr(path).to_string_lossy();
            die_msg(&format!("{path_str}: no MiniMax-H3 LoRA targets found"));
        }
    }
    lora
}

/// Frees the LoRA handle, its weight group, and its open safetensors file.
///
/// # Safety
/// `lora` must be null or a pointer returned by `minimax_h3_lora_open` with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_close(lora: *mut MinimaxH3Lora) {
    if lora.is_null() {
        return;
    }
    // SAFETY: Reclaims owned weight group, tensor index, and heap allocation once.
    unsafe {
        weight_group_free((*lora).weights);
        tensor_index_close((*lora).tensors);
        libc::free(lora.cast::<c_void>());
    }
}

/// Returns the LoRA's weight group.
///
/// # Safety
/// `lora` must point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_weights(lora: *mut MinimaxH3Lora) -> *mut WeightGroup {
    // SAFETY: Caller supplies a live `MinimaxH3Lora`.
    unsafe { (*lora).weights }
}

/// Returns the GPU bytes required to keep the LoRA weights resident.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_required_bytes(lora: *const MinimaxH3Lora) -> u64 {
    if lora.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null; caller supplies a live `MinimaxH3Lora`.
    unsafe { weight_group_required_bytes((*lora).weights) }
}

/// Returns the GPU bytes currently resident for the LoRA weights.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_resident_bytes(lora: *const MinimaxH3Lora) -> u64 {
    if lora.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null; caller supplies a live `MinimaxH3Lora`.
    unsafe { weight_group_resident_bytes((*lora).weights) }
}

/// Returns the maximum padded rank across all present targets, or `0` when null or empty.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_max_rank(lora: *const MinimaxH3Lora) -> c_int {
    if lora.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null; caller supplies a live `MinimaxH3Lora`.
    unsafe { (*lora).max_rank }
}

/// Returns the GPU bytes needed for the BF16 low-rank intermediate buffer when applying `lora`
/// to `seq_len` rows (`0` when `lora` is null or empty, or `seq_len <= 0`).
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_workspace_bytes(
    lora: *const MinimaxH3Lora,
    seq_len: c_int,
) -> u64 {
    if lora.is_null() || seq_len <= 0 {
        return 0;
    }
    // SAFETY: Checked non-null; caller supplies a live `MinimaxH3Lora`.
    let max_rank = unsafe { (*lora).max_rank };
    if max_rank <= 0 {
        return 0;
    }
    let padded = (seq_len as u64).next_multiple_of(u64::from(TILE_M));
    padded * (max_rank as u64) * size_of::<u16>() as u64
}

/// Loads the LoRA weights into GPU memory if not already resident. Returns `1` on success
/// (or when `lora` is null) or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_load(lora: *mut MinimaxH3Lora) -> c_int {
    if lora.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null; caller supplies a live `MinimaxH3Lora`.
    unsafe { weight_group_load((*lora).weights) }
}

/// Returns the adapter targets for TokenRefiner block `index` (`0..=1`), or null if null or
/// out of range.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_refiner_block(
    lora: *const MinimaxH3Lora,
    index: c_int,
) -> *const MinimaxH3LoraBlock {
    if lora.is_null() || !(0..MINIMAX_H3_LORA_REFINER_LAYERS).contains(&index) {
        return ptr::null();
    }
    // SAFETY: Bounds checked above; returns raw element pointer without aliasing references.
    unsafe {
        (&raw const (*lora).refiner)
            .cast::<MinimaxH3LoraBlock>()
            .add(index as usize)
    }
}

/// Returns the adapter targets for DiT block `index` (`0..=49`), or null if null or out of range.
///
/// # Safety
/// `lora` must be null or point to a live [`MinimaxH3Lora`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_dit_block(
    lora: *const MinimaxH3Lora,
    index: c_int,
) -> *const MinimaxH3LoraBlock {
    if lora.is_null() || !(0..MINIMAX_H3_LORA_DIT_LAYERS).contains(&index) {
        return ptr::null();
    }
    // SAFETY: Bounds checked above; returns raw element pointer without aliasing references.
    unsafe {
        (&raw const (*lora).blocks)
            .cast::<MinimaxH3LoraBlock>()
            .add(index as usize)
    }
}

/// Encodes the low-rank BF16 residual `y += (strength * scale) * (B @ (A @ x))` into `cmd` for
/// `rows` starting at byte offsets `x_off` in `x_f32` and `y_off` in `y`.
///
/// When `xb_ready` is non-zero, `xb` already holds padded BF16 rows of `x`; otherwise `x_f32`
/// is converted into `xb` first. `lora_mid` must hold `padded_rows * target.rank` BF16 values.
/// No-op when `lora` or `target` is null or absent, `rows <= 0`, or `strength == 0.0`.
///
/// # Safety
/// When active, `lora`, `cmd`, `target`, `xb`, `lora_mid`, `y` (and `x_f32` when
/// `xb_ready == 0`) must point to valid live objects sized for `rows` and the given offsets, and
/// `lora`'s weights must be resident.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_apply_at(
    lora: *const MinimaxH3Lora,
    cmd: *mut GpuCommandBuffer,
    target: *const MinimaxH3LoraTarget,
    x_f32: *const Buf,
    x_off: usize,
    xb: *const Buf,
    lora_mid: *const Buf,
    y: *const Buf,
    y_off: usize,
    rows: c_int,
    xb_ready: c_int,
) {
    if lora.is_null() || target.is_null() || rows <= 0 {
        return;
    }
    // SAFETY: Checked non-null; caller supplies live buffers and an active command buffer.
    unsafe {
        if (*target).present == 0 || (*lora).strength == 0.0 {
            return;
        }
        let rows_u = rows as u32;
        let k_u = (*target).k as u32;
        let n_u = (*target).n as u32;
        let rank_u = (*target).rank as u32;
        let padded = rows_u.next_multiple_of(TILE_M);

        if xb_ready == 0 {
            let xp = LoraBf16XParam {
                m: rows_u,
                k: k_u,
                lda: k_u,
                has_scale: 0,
            };
            gpu_select_kernel(cmd, (*lora).k_x_bf16);
            gpu_bind_buffer(cmd, 0, x_f32, x_off);
            gpu_bind_buffer(cmd, 1, &raw const (*target).a, 0);
            gpu_bind_buffer(cmd, 2, xb, 0);
            gpu_copy_bytes(
                cmd,
                3,
                (&raw const xp).cast::<c_void>(),
                size_of::<LoraBf16XParam>(),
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
        }

        let ap = LoraBf16MMParam {
            m: rows_u,
            n: rank_u,
            k: k_u,
            ldy: rank_u,
            has_bias: 0,
        };
        gpu_select_kernel(cmd, (*lora).k_mm_bf16_out_bf16);
        gpu_bind_buffer(cmd, 0, &raw const (*target).a, 0);
        gpu_bind_buffer(cmd, 1, xb, 0);
        gpu_bind_buffer(cmd, 2, lora_mid, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const ap).cast::<c_void>(),
            size_of::<LoraBf16MMParam>(),
        );
        gpu_run_kernel(
            cmd,
            rank_u.div_ceil(TILE_N),
            padded / TILE_M,
            1,
            MM_THREADS,
            1,
            1,
        );

        let bp = LoraBf16MMAddParam {
            m: rows_u,
            n: n_u,
            k: rank_u,
            ldy: n_u,
            scale: (*target).scale * (*lora).strength,
        };
        gpu_select_kernel(cmd, (*lora).k_mm_bf16_add);
        gpu_bind_buffer(cmd, 0, &raw const (*target).b, 0);
        gpu_bind_buffer(cmd, 1, lora_mid, 0);
        gpu_bind_buffer(cmd, 2, y, y_off);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const bp).cast::<c_void>(),
            size_of::<LoraBf16MMAddParam>(),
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

/// Encodes the low-rank BF16 residual `y += (strength * scale) * (B @ (A @ x))` into `cmd` at
/// zero buffer offsets.
///
/// # Safety
/// Same buffer, residency, and lifetime requirements as `minimax_h3_lora_apply_at`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_lora_apply(
    lora: *const MinimaxH3Lora,
    cmd: *mut GpuCommandBuffer,
    target: *const MinimaxH3LoraTarget,
    x_f32: *const Buf,
    xb: *const Buf,
    lora_mid: *const Buf,
    y: *const Buf,
    rows: c_int,
    xb_ready: c_int,
) {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        minimax_h3_lora_apply_at(
            lora, cmd, target, x_f32, 0, xb, lora_mid, y, 0, rows, xb_ready,
        );
    }
}
