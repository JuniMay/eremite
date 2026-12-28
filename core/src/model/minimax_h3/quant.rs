//! Shared GPU dispatch, quantization, uncached tensor reads, Gaussian seeding and cooperative
//! GPU scheduling hooks for MiniMax-H3 checkpoints.

use core::f64::consts::TAU;
use core::ffi::{c_double, c_float, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;
use core::sync::atomic::{AtomicI32, Ordering};
use std::ffi::CString;

use crate::base::{die_msg, is_shutdown_requested};
use crate::engine::io::IO_SECTOR;
use crate::engine::pass::{PASS_WAIT_GPU, PassWait, pass_current, pass_wait};
use crate::engine::safetensors::{Tensor, TensorIndex, tensor_index_get, tensor_index_has};
use crate::engine::weights::{Tensor as WeightTensor, WeightGroup, weight_group_add_generated};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_bind_buffer, gpu_check_finished, gpu_copy_bytes,
    gpu_has_finished, gpu_run_kernel, gpu_select_kernel, gpu_wait_until_finished,
};

/// Block height of cuBLASLt's swizzled NVFP4 scale tile.
pub const MINIMAX_H3_SCALE_TILE_ROWS: c_int = 128;

/// Block width of cuBLASLt's swizzled NVFP4 scale tile.
pub const MINIMAX_H3_SCALE_TILE_COLS: c_int = 4;

/// Number of weights that share one NVFP4 block scale.
pub const MINIMAX_H3_NVFP4_GROUP: c_int = 16;

/// Number of input channels rotated together by ConvRot's regular Hadamard.
pub const MINIMAX_H3_CONVROT_GROUP: c_int = 256;

/// Queries per attention group. Keys and padded head strides still use 64 rows.
pub(super) const ATTN_QUERY_ROWS: u32 = 32;
/// Two lanes cooperate on each row's softmax reduction.
pub(super) const ATTN_THREADS: u32 = 2 * ATTN_QUERY_ROWS;

/// Color channels in one 8-bit sRGB pixel (red, green, blue).
pub const MINIMAX_H3_RGB_CHANNELS: c_int = 3;

/// Spatial-temporal position axes for 3D RoPE and M-RoPE (time, height, width).
pub const MINIMAX_H3_POS_AXES: c_int = 3;

/// Projections packed in one fused QKV linear output (query, key, value).
pub const MINIMAX_H3_QKV_PARTS: c_int = 3;

/// Maximum value of one unsigned 8-bit pixel channel.
pub const MINIMAX_H3_PIXEL_MAX: f32 = 255.0;

/// Stack buffer length in bytes for formatting checkpoint tensor names.
pub const MINIMAX_H3_NAME_CAP: usize = 128;

/// Elements processed per vectorized `float4`/`bfloat4`/`half4` load or store.
pub const MINIMAX_H3_VEC4_WIDTH: u32 = 4;

/// Number of sub-blocks of 32 rows inside each 128-row cuBLASLt scale tile.
const SCALE_SUB_BLOCKS: usize = 4;

/// Number of rows inside each cuBLASLt scale sub-block.
const SCALE_SUB_ROWS: usize = 32;

/// Bytes in one 128 by 4 cuBLASLt scale tile.
const SCALE_TILE_BYTES: usize =
    (MINIMAX_H3_SCALE_TILE_ROWS as usize) * (MINIMAX_H3_SCALE_TILE_COLS as usize);

/// Maximum bytes read per uncached sector-aligned `pread` call (16 MiB).
const READ_CHUNK_BYTES: usize = 16usize << 20;

/// SplitMix64 Weyl sequence increment.
const SPLITMIX64_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// First Stafford Mix13 mixing multiplier for SplitMix64.
const SPLITMIX64_MUL1: u64 = 0xbf58_476d_1ce4_e5b9;

/// Second Stafford Mix13 mixing multiplier for SplitMix64.
const SPLITMIX64_MUL2: u64 = 0x94d0_49bb_1331_11eb;

/// First right-shift amount for the SplitMix64 avalanche step.
const SPLITMIX64_SHIFT1: u32 = 30;

/// Second right-shift amount for the SplitMix64 avalanche step.
const SPLITMIX64_SHIFT2: u32 = 27;

/// Third right-shift amount for the SplitMix64 avalanche step.
const SPLITMIX64_SHIFT3: u32 = 31;

/// Right shift extracting the top 53 mantissa bits for IEEE-754 double draws.
const DOUBLE_MANTISSA_SHIFT: u32 = 11;

/// Scale turning a 53-bit integer into a double in `[0, 1)`.
const INV_2_53: f64 = 1.0 / 9_007_199_254_740_992.0;

/// Half-ULP offset keeping Box-Muller's first uniform draw strictly above 0.
const UNIFORM_HALF_STEP: f64 = 0.5;

/// Log multiplier (`-2.0`) inside the Box-Muller radius `sqrt(-2 * ln(u1))`.
const BOX_MULLER_LOG_SCALE: f64 = -2.0;

/// Bit shift placing a BF16 half-word into the upper 16 bits of an FP32 word.
const BF16_TO_F32_SHIFT: u32 = 16;

/// Rows per FP16 or BF16 matrix tile, also the attention head alignment.
pub(super) const TILE_M: u32 = 64;
/// Rows per full NVFP4 or INT8 matrix tile.
pub(super) const QUANT_TILE_M: u32 = 128;
/// Output columns per full matrix tile.
pub(super) const TILE_N: u32 = 64;
/// Four SIMD groups cooperate on each matrix tile.
pub(super) const MM_THREADS: u32 = 128;
/// One thread per channel in a ConvRot group.
pub(super) const CONVROT_THREADS: u32 = MINIMAX_H3_CONVROT_GROUP as u32;

/// Parameters passed to `minimax_h3_x_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Bf16XParam {
    /// Active row count.
    pub m: u32,
    /// Inner width in floats.
    pub k: u32,
    /// Input row stride in floats.
    pub lda: u32,
    /// Non-zero when a per-channel scale vector is active.
    pub has_scale: u32,
}

/// Parameters for BF16 products with FP32 or BF16 output.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Bf16MMParam {
    /// Active row count.
    pub m: u32,
    /// Output width in columns.
    pub n: u32,
    /// Inner width in columns.
    pub k: u32,
    /// Output row stride in elements.
    pub ldy: u32,
    /// Non-zero when an FP32 bias vector is added.
    pub has_bias: u32,
}

/// Parameters passed to `minimax_h3_convrot_quant_i8`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct ConvRotParam {
    /// Active row count.
    pub m: u32,
    /// Inner width in floats.
    pub k: u32,
    /// Input row stride in floats.
    pub lda: u32,
}

/// Parameters passed to `minimax_h3_mm_int8`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Int8MMParam {
    /// Active row count.
    pub m: u32,
    /// Output width in columns.
    pub n: u32,
    /// Inner width in columns.
    pub k: u32,
    /// Output row stride in floats.
    pub ldy: u32,
    /// Non-zero when a bias vector is added.
    pub has_bias: u32,
}

impl Int8MMParam {
    /// Encodes the common INT8 product after the caller binds its output and optional gate.
    ///
    /// # Safety
    /// An INT8 product kernel must be selected. The weights and activations must
    /// cover the padded tiles and each must have a matching scale buffer.
    pub(super) unsafe fn encode(
        self,
        cmd: *mut GpuCommandBuffer,
        weights: *const Buf,
        weight_scales: *const Buf,
        input: *const Buf,
        input_scales: *const Buf,
    ) {
        let groups = self.n.div_ceil(TILE_N) * self.m.div_ceil(QUANT_TILE_M);
        // SAFETY: All output variants use these same four input slots and tile geometry.
        unsafe {
            gpu_bind_buffer(cmd, 0, weights, 0);
            gpu_bind_buffer(cmd, 1, weight_scales, 0);
            gpu_bind_buffer(cmd, 2, input, 0);
            gpu_bind_buffer(cmd, 3, input_scales, 0);
            gpu_copy_bytes(cmd, 6, (&raw const self).cast(), size_of::<Self>());
            gpu_run_kernel(cmd, groups, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Parameters passed to `minimax_h3_swiglu_convrot`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SwigluConvRotParam {
    /// Active row count.
    pub m: u32,
    /// Half-width inner dimension in floats.
    pub k: u32,
}

/// Active rows and padded head stride for a full attention pass.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttentionRows {
    /// Number of positions that contribute to attention.
    pub rows: u32,
    /// Allocated rows per head, including padding.
    pub padded: u32,
}

const _: () = {
    assert!(size_of::<Bf16XParam>() == 16);
    assert!(size_of::<Bf16MMParam>() == 20);
    assert!(size_of::<ConvRotParam>() == 12);
    assert!(size_of::<Int8MMParam>() == 20);
    assert!(size_of::<SwigluConvRotParam>() == 8);
    assert!(size_of::<AttentionRows>() == 8);
};

impl AttentionRows {
    /// Encodes all query tiles for an encoder or decoder layer.
    ///
    /// # Safety
    /// The command must be open. The three inputs must cover their padded heads
    /// and the destination must fit the active rows for this kernel.
    pub(super) unsafe fn encode(
        self,
        cmd: *mut GpuCommandBuffer,
        kernel: c_int,
        qkv: [*const Buf; 3],
        out: *const Buf,
        heads: u32,
    ) {
        let groups = self.rows.div_ceil(ATTN_QUERY_ROWS) * heads;
        // SAFETY: Each attention kernel reads padded Q, K and V in the same order.
        unsafe {
            gpu_select_kernel(cmd, kernel);
            gpu_bind_buffer(cmd, 0, qkv[0], 0);
            gpu_bind_buffer(cmd, 1, qkv[1], 0);
            gpu_bind_buffer(cmd, 2, qkv[2], 0);
            gpu_bind_buffer(cmd, 3, out, 0);
            gpu_copy_bytes(cmd, 4, (&raw const self).cast(), size_of::<Self>());
            gpu_run_kernel(cmd, groups, 1, 1, ATTN_THREADS, 1, 1);
        }
    }
}

/// Parameters stored by a `WeightGroup` entry that unswizzles NVFP4 scales.
#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4ScalesParam {
    /// Checkpoint tensor holding the swizzled `F8_E4M3` scale bytes.
    tensor: Tensor,
    /// Output scale matrix height in rows.
    rows: c_int,
    /// Output scale matrix width in columns.
    cols: c_int,
}

/// Parameters for zero-padding a BF16 weight matrix along rows or columns.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PaddedBf16Param {
    /// Source BF16 tensor `[rows_in, cols_in]`.
    pub tensor: Tensor,
    /// Unpadded row count.
    pub rows_in: c_int,
    /// Unpadded column count.
    pub cols_in: c_int,
    /// Padded row count.
    pub rows_out: c_int,
    /// Padded column count.
    pub cols_out: c_int,
}

/// Context passed to `PassWait` callbacks while yielding for GPU completion.
struct GpuWaitContext {
    /// GPU whose command buffer is running.
    gpu: *mut Gpu,
    /// Committed command buffer number to wait for.
    number: u64,
}

/// Cooperative scheduling, cancellation, and progress hooks for MiniMax-H3 GPU loops.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MinimaxH3RunHooks {
    /// Optional wait checked between GPU layers or slices for balanced multi-model turn sharing.
    pub yield_wait: *const PassWait,
    /// Optional pointer to the count of other active GPU passes (`> 0` while sharing the GPU,
    /// `0` when running alone).
    pub other_passes: *const c_int,
    /// Optional pointer to the remaining measured turn budget in seconds while sharing the GPU,
    /// or `0` when alone or before a peer turn is measured.
    pub turn_budget: *const c_double,
    /// Optional pointer to an atomic flag set to cancel the request.
    pub cancelled: *const AtomicI32,
    /// Optional pointer updated with the running 1-based text-encoder layer.
    pub prefill_layer: *mut c_int,
    /// Optional pointer updated with the running text-encoder token count.
    pub prefill_rows_now: *mut c_int,
    /// Optional counter increased by the encoded tokens after the text encoder finishes.
    pub prefill_rows_total: *mut u64,
    /// Optional pointer updated with the running 1-based denoising step.
    pub image_step: *mut c_int,
    /// Optional pointer updated with the active denoising step count.
    pub image_steps_total: *mut c_int,
    /// Optional counter increased after each finished denoising step.
    pub image_steps_completed: *mut u64,
    /// Optional callback run after each denoising step except the last, receiving the predicted
    /// final latent and the finished step count; returning `0` stops the run.
    pub on_estimate: Option<unsafe extern "C" fn(*mut c_void, *const c_float, c_int) -> c_int>,
    /// Opaque context pointer passed to `on_estimate`.
    pub estimate_context: *mut c_void,
}

impl Default for MinimaxH3RunHooks {
    fn default() -> Self {
        Self {
            yield_wait: ptr::null(),
            other_passes: ptr::null(),
            turn_budget: ptr::null(),
            cancelled: ptr::null(),
            prefill_layer: ptr::null_mut(),
            prefill_rows_now: ptr::null_mut(),
            prefill_rows_total: ptr::null_mut(),
            image_step: ptr::null_mut(),
            image_steps_total: ptr::null_mut(),
            image_steps_completed: ptr::null_mut(),
            on_estimate: None,
            estimate_context: ptr::null_mut(),
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<MinimaxH3RunHooks>() == 96);
    assert!(offset_of!(MinimaxH3RunHooks, yield_wait) == 0);
    assert!(offset_of!(MinimaxH3RunHooks, other_passes) == 8);
    assert!(offset_of!(MinimaxH3RunHooks, turn_budget) == 16);
    assert!(offset_of!(MinimaxH3RunHooks, cancelled) == 24);
    assert!(offset_of!(MinimaxH3RunHooks, prefill_layer) == 32);
    assert!(offset_of!(MinimaxH3RunHooks, prefill_rows_now) == 40);
    assert!(offset_of!(MinimaxH3RunHooks, prefill_rows_total) == 48);
    assert!(offset_of!(MinimaxH3RunHooks, image_step) == 56);
    assert!(offset_of!(MinimaxH3RunHooks, image_steps_total) == 64);
    assert!(offset_of!(MinimaxH3RunHooks, image_steps_completed) == 72);
    assert!(offset_of!(MinimaxH3RunHooks, on_estimate) == 80);
    assert!(offset_of!(MinimaxH3RunHooks, estimate_context) == 88);
};

/// Converts a `safetensors::Tensor` descriptor into the ABI-identical `weights::Tensor`.
pub const fn to_weight_tensor(tensor: Tensor) -> WeightTensor {
    WeightTensor {
        fd: tensor.fd,
        off: tensor.off,
        size: tensor.size,
        dtype: tensor.dtype,
        shape: tensor.shape,
        ndim: tensor.ndim,
    }
}

/// Converts a raw IEEE BF16 bit pattern to FP32.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << BF16_TO_F32_SHIFT)
}

/// Allocates `bytes` zeroed bytes on the C heap so C callers can release them with `free`.
pub fn c_alloc_zeroed(bytes: usize) -> *mut c_void {
    let alloc_bytes = bytes.max(1);
    // SAFETY: `calloc` is safe to invoke for any non-zero byte count.
    let ptr_out = unsafe { libc::calloc(1, alloc_bytes) };
    if ptr_out.is_null() {
        die_msg(&format!("out of memory ({bytes} bytes)"));
    }
    ptr_out
}

/// Allocates a zero-filled `Vec<T>` of length `len`, aborting via `die_msg` on exhaustion.
pub(super) fn vec_zeroed<T: Copy>(len: usize, zero: T) -> Vec<T> {
    let mut buf = Vec::new();
    if buf.try_reserve_exact(len).is_err() {
        let bytes = len.saturating_mul(size_of::<T>());
        die_msg(&format!("out of memory ({bytes} bytes)"));
    }
    buf.resize(len, zero);
    buf
}

/// Fetches a tensor by exact full name from `index`, exiting if absent.
///
/// # Safety
/// `index` must point to a live `TensorIndex`.
pub unsafe fn get_tensor(index: *const TensorIndex, full_name: &str) -> Tensor {
    let c_name = CString::new(full_name).unwrap_or_else(|_| die_msg("invalid tensor name"));
    // SAFETY: `index` is live and `%s` matches the single NUL-terminated argument.
    unsafe { tensor_index_get(index, c"%s".as_ptr(), c_name.as_ptr()) }
}

/// Returns whether a tensor with exact full name `full_name` exists in `index`.
///
/// # Safety
/// `index` must point to a live `TensorIndex`.
pub unsafe fn has_tensor(index: *const TensorIndex, full_name: &str) -> bool {
    let c_name = CString::new(full_name).unwrap_or_else(|_| die_msg("invalid tensor name"));
    // SAFETY: `index` is live and `%s` matches the single NUL-terminated argument.
    unsafe { tensor_index_has(index, c"%s".as_ptr(), c_name.as_ptr()) != 0 }
}

/// `WeightFill` callback reading a BF16 tensor `[rows_in, cols_in]` into a zero-padded BF16
/// buffer `[rows_out, cols_out]`.
///
/// # Safety
/// `context` must point to a valid [`PaddedBf16Param`], and `(*buffer).ptr` must point to at
/// least `rows_out * cols_out` writable `u16` values.
pub(super) unsafe extern "C" fn fill_padded_bf16(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` was copied with 16-byte alignment; `(*buffer).ptr` is page-aligned.
    unsafe {
        let p = *context.cast::<PaddedBf16Param>();
        let rows_in = p.rows_in as usize;
        let cols_in = p.cols_in as usize;
        let rows_out = p.rows_out as usize;
        let cols_out = p.cols_out as usize;
        let raw_bytes = rows_in * cols_in * size_of::<u16>();
        let mut raw = vec_zeroed(rows_in * cols_in, 0u16);
        minimax_h3_read_tensor_bytes(p.tensor, raw.as_mut_ptr().cast::<c_void>(), raw_bytes);
        ptr::write_bytes((*buffer).ptr, 0, rows_out * cols_out * size_of::<u16>());
        let dst = (*buffer).ptr.cast::<u16>();
        for r in 0..rows_in {
            ptr::copy_nonoverlapping(
                raw.as_ptr().add(r * cols_in),
                dst.add(r * cols_out),
                cols_in,
            );
        }
    }
}

/// Advances the SplitMix64 state and returns the next 64-bit pseudorandom integer.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(SPLITMIX64_GAMMA);
    let mut z = *state;
    z = (z ^ (z >> SPLITMIX64_SHIFT1)).wrapping_mul(SPLITMIX64_MUL1);
    z = (z ^ (z >> SPLITMIX64_SHIFT2)).wrapping_mul(SPLITMIX64_MUL2);
    z ^ (z >> SPLITMIX64_SHIFT3)
}

/// Fills `count` floats with deterministic standard normal `N(0, 1)` draws seeded by `seed`,
/// using SplitMix64 uniform draws and the Box-Muller transform.
///
/// # Safety
/// When `count > 0`, `out` must point to at least `count` writable `f32` values.
pub unsafe extern "C" fn minimax_h3_fill_gaussian(out: *mut f32, count: usize, seed: u64) {
    let mut state = seed;
    let mut i = 0usize;
    while i < count {
        let u1 = ((splitmix64_next(&mut state) >> DOUBLE_MANTISSA_SHIFT) as f64
            + UNIFORM_HALF_STEP)
            * INV_2_53;
        let u2 = (splitmix64_next(&mut state) >> DOUBLE_MANTISSA_SHIFT) as f64 * INV_2_53;
        let r = (BOX_MULLER_LOG_SCALE * u1.ln()).sqrt();
        let theta = TAU * u2;
        // SAFETY: `i < count` and caller supplies `count` writable floats at `out`.
        unsafe {
            *out.add(i) = (r * theta.cos()) as f32;
            if i + 1 < count {
                *out.add(i + 1) = (r * theta.sin()) as f32;
            }
        }
        i += 2;
    }
}

/// Unswizzles a cuBLASLt blocked E4M3 scale matrix into row-major `rows` by `cols` bytes.
///
/// `blocked` must hold `ceil(rows / 128) * 128` by `ceil(cols / 4) * 4` bytes.
///
/// # Safety
/// `out` must hold `rows * cols` writable bytes and `blocked` must hold the full swizzled tile
/// matrix when `rows > 0` and `cols > 0`.
pub unsafe extern "C" fn minimax_h3_unswizzle_nvfp4_scales(
    out: *mut u8,
    blocked: *const u8,
    rows: c_int,
    cols: c_int,
) {
    if rows <= 0 || cols <= 0 {
        die_msg("invalid NVFP4 scale matrix shape");
    }
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let tile_rows = MINIMAX_H3_SCALE_TILE_ROWS as usize;
    let tile_cols = MINIMAX_H3_SCALE_TILE_COLS as usize;
    let col_blocks = cols_u.div_ceil(tile_cols);
    // SAFETY: Caller supplies non-overlapping buffers sized for the validated dimensions.
    unsafe {
        for r in 0..rows_u {
            let rb = r / tile_rows;
            let r_in_tile = r % tile_rows;
            let sub = r_in_tile / SCALE_SUB_ROWS;
            let lane = r_in_tile % SCALE_SUB_ROWS;
            let lane_off = lane * (SCALE_SUB_BLOCKS * tile_cols) + sub * tile_cols;
            let dst_row = out.add(r * cols_u);
            for c in 0..cols_u {
                let cb = c / tile_cols;
                let c_in_tile = c % tile_cols;
                let tile_base = (rb * col_blocks + cb) * SCALE_TILE_BYTES;
                *dst_row.add(c) = *blocked.add(tile_base + lane_off + c_in_tile);
            }
        }
    }
}

/// Reads all bytes of `tensor` into `out` using sector-aligned uncached reads, verifying
/// `tensor.size` does not exceed `capacity`.
///
/// # Safety
/// `tensor.fd` must be a valid open file descriptor when `tensor.size > 0`, and `out` must
/// point to at least `capacity` writable bytes.
pub unsafe extern "C" fn minimax_h3_read_tensor_bytes(
    tensor: Tensor,
    out: *mut c_void,
    capacity: usize,
) {
    if tensor.size > capacity as u64 {
        die_msg(&format!(
            "tensor byte count {} exceeds destination capacity {capacity}",
            tensor.size
        ));
    }
    if tensor.size == 0 {
        return;
    }
    let from = tensor.off;
    let end = from + tensor.size;
    let mut at = from & !(IO_SECTOR - 1);
    let span = (end - at).next_multiple_of(IO_SECTOR);
    let room = span.min(READ_CHUNK_BYTES as u64) as usize;
    let mut scratch_raw: *mut c_void = ptr::null_mut();
    // SAFETY: `IO_SECTOR` is a power-of-two multiple of pointer size; `out` has `capacity` bytes.
    unsafe {
        if libc::posix_memalign(&raw mut scratch_raw, IO_SECTOR as usize, room) != 0
            || scratch_raw.is_null()
        {
            die_msg(&format!("out of memory for a {room}-byte read buffer"));
        }
        let scratch = scratch_raw.cast::<u8>();
        let dst = out.cast::<u8>();
        while at < end {
            let left = (end - at).next_multiple_of(IO_SECTOR);
            let part = left.min(room as u64) as usize;
            let first = at.max(from);
            let last = (at + part as u64).min(end);
            let n = libc::pread(tensor.fd, scratch_raw, part, at as libc::off_t);
            if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            if n < (last - at) as isize {
                die_msg(&format!("cannot read tensor bytes at offset {at}"));
            }
            ptr::copy_nonoverlapping(
                scratch.add((first - at) as usize),
                dst.add((first - from) as usize),
                (last - first) as usize,
            );
            at += part as u64;
        }
        libc::free(scratch_raw);
    }
}

/// Reads a single FP32 scalar tensor from disk and returns its value.
///
/// # Safety
/// `tensor.fd` must be a valid open file descriptor containing the scalar bytes at `tensor.off`.
pub unsafe extern "C" fn minimax_h3_read_scalar_f32(tensor: Tensor) -> f32 {
    if tensor.dtype != c_int::from(b'f') || tensor.size != size_of::<f32>() as u64 {
        die_msg("expected an F32 scalar tensor");
    }
    let mut value = 0.0_f32;
    // SAFETY: `value` holds `size_of::<f32>()` writable bytes; caller provides a valid `tensor`.
    unsafe {
        minimax_h3_read_tensor_bytes(tensor, (&raw mut value).cast::<c_void>(), size_of::<f32>());
    }
    value
}

/// Reads and unswizzles a blocked NVFP4 scale tensor into a GPU buffer.
unsafe extern "C" fn fill_nvfp4_scales(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` was copied with 16-byte alignment; `(*buffer).ptr` holds `rows * cols`.
    unsafe {
        let param = *context.cast::<Nvfp4ScalesParam>();
        let len = param.tensor.size as usize;
        let mut blocked = vec_zeroed(len, 0u8);
        minimax_h3_read_tensor_bytes(param.tensor, blocked.as_mut_ptr().cast::<c_void>(), len);
        minimax_h3_unswizzle_nvfp4_scales((*buffer).ptr, blocked.as_ptr(), param.rows, param.cols);
    }
}

/// Adds a swizzled E4M3 NVFP4 scale tensor to `group`, unswizzled into row-major `rows` by
/// `cols` bytes in `target` when loaded.
///
/// # Safety
/// `group` and `target` must point to live objects, and `target` must remain at a stable
/// address until `group` is freed.
pub unsafe extern "C" fn minimax_h3_nvfp4_scales_add(
    group: *mut WeightGroup,
    target: *mut Buf,
    tensor: Tensor,
    rows: c_int,
    cols: c_int,
) {
    if tensor.dtype != c_int::from(b'8') || rows <= 0 || cols <= 0 {
        die_msg("NVFP4 scales require an F8_E4M3 tensor with positive dimensions");
    }
    let row_blocks = (rows as u64).div_ceil(MINIMAX_H3_SCALE_TILE_ROWS as u64);
    let col_blocks = (cols as u64).div_ceil(MINIMAX_H3_SCALE_TILE_COLS as u64);
    let expected = row_blocks * col_blocks * SCALE_TILE_BYTES as u64;
    if tensor.size != expected {
        die_msg(&format!(
            "NVFP4 scale tensor has {} bytes, expected {expected}",
            tensor.size
        ));
    }
    let param = Nvfp4ScalesParam { tensor, rows, cols };
    // SAFETY: `param` is copied by `weight_group_add_generated`; `group`/`target` are live.
    unsafe {
        weight_group_add_generated(
            group,
            target,
            (rows as usize) * (cols as usize),
            fill_nvfp4_scales,
            (&raw const param).cast::<c_void>(),
            size_of::<Nvfp4ScalesParam>(),
        );
    }
}

/// Returns whether the GPU command buffer stored in `context` has finished.
unsafe extern "C" fn gpu_wait_ready(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to the live stack-allocated `GpuWaitContext` during `pass_wait`.
    unsafe {
        let wait = context.cast::<GpuWaitContext>();
        gpu_has_finished((*wait).gpu, (*wait).number)
    }
}

/// Blocks until the GPU command buffer stored in `context` finishes.
unsafe extern "C" fn gpu_wait_block(context: *mut c_void) {
    // SAFETY: `context` points to the live stack-allocated `GpuWaitContext` during `pass_wait`.
    unsafe {
        let wait = context.cast::<GpuWaitContext>();
        gpu_wait_until_finished((*wait).gpu, (*wait).number);
    }
}

/// Returns non-zero when process shutdown was requested or `hooks` requests cancellation.
///
/// # Safety
/// `hooks` must be null or point to a valid [`MinimaxH3RunHooks`] whose `cancelled` pointer is
/// null or points to a live atomic 32-bit integer.
pub unsafe extern "C" fn minimax_h3_should_stop(hooks: *const MinimaxH3RunHooks) -> c_int {
    if is_shutdown_requested() {
        return 1;
    }
    if hooks.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies a valid `hooks` pointer and valid nullable `cancelled` pointer.
    unsafe {
        let cancelled = (*hooks).cancelled;
        c_int::from(!cancelled.is_null() && (*cancelled).load(Ordering::Acquire) != 0)
    }
}

/// Returns non-zero when `hooks` indicates other active passes share the GPU.
///
/// # Safety
/// `hooks` must be null or point to a valid [`MinimaxH3RunHooks`] whose `other_passes` pointer
/// is null or readable.
pub unsafe extern "C" fn minimax_h3_hooks_contended(hooks: *const MinimaxH3RunHooks) -> c_int {
    if hooks.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies a valid `hooks` pointer and valid nullable `other_passes` pointer.
    unsafe {
        let other = (*hooks).other_passes;
        c_int::from(!other.is_null() && *other > 0)
    }
}

/// Returns the remaining measured turn budget in seconds from `hooks`, or `0.0`.
///
/// # Safety
/// `hooks` must be null or point to a valid [`MinimaxH3RunHooks`] whose `turn_budget` pointer
/// is null or readable.
pub unsafe extern "C" fn minimax_h3_hooks_turn_budget(hooks: *const MinimaxH3RunHooks) -> c_double {
    if hooks.is_null() {
        return 0.0;
    }
    // SAFETY: Caller supplies a valid `hooks` pointer and valid nullable `turn_budget` pointer.
    unsafe {
        let budget = (*hooks).turn_budget;
        if budget.is_null() { 0.0 } else { *budget }
    }
}

/// Yields to `hooks.yield_wait` when running inside an engine pass without a stop request.
///
/// # Safety
/// `hooks` must be null or point to a valid [`MinimaxH3RunHooks`] whose `yield_wait` and
/// `cancelled` pointers are null or live.
pub unsafe extern "C" fn minimax_h3_yield_hooks(hooks: *const MinimaxH3RunHooks) {
    if pass_current().is_null() || hooks.is_null() {
        return;
    }
    // SAFETY: Caller supplies valid `hooks`; active pass checked above.
    unsafe {
        let yield_wait = (*hooks).yield_wait;
        if !yield_wait.is_null() && minimax_h3_should_stop(hooks) == 0 {
            pass_wait(yield_wait);
        }
    }
}

/// Waits for GPU command buffer `number` to finish, yielding when inside a cooperative pass.
///
/// # Safety
/// `gpu` must point to a live `Gpu` handle when `number != 0`.
pub unsafe extern "C" fn minimax_h3_gpu_wait(gpu: *mut Gpu, number: u64) {
    if number == 0 {
        return;
    }
    // SAFETY: Caller supplies a live `Gpu`; stack `context` stays alive until `pass_wait` returns.
    unsafe {
        if pass_current().is_null() {
            gpu_wait_until_finished(gpu, number);
        } else {
            let mut context = GpuWaitContext { gpu, number };
            let wait = PassWait {
                ready: Some(gpu_wait_ready),
                block: Some(gpu_wait_block),
                context: (&raw mut context).cast::<c_void>(),
                kind: PASS_WAIT_GPU,
                notify: None,
            };
            pass_wait(&raw const wait);
            gpu_check_finished(gpu);
        }
    }
}

/// Waits for command buffer `number` to finish and then yields to `hooks.yield_wait`.
///
/// # Safety
/// `gpu` must be live when `number != 0`, and `hooks` must be null or valid.
pub unsafe extern "C" fn minimax_h3_gpu_wait_hooks(
    gpu: *mut Gpu,
    number: u64,
    hooks: *const MinimaxH3RunHooks,
) {
    // SAFETY: Preconditions forwarded directly from caller.
    unsafe {
        minimax_h3_gpu_wait(gpu, number);
        minimax_h3_yield_hooks(hooks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::safetensors::{tensor_index_close, tensor_index_open_file};
    use std::fs;
    use std::path::PathBuf;

    /// Removes a temporary directory tree when dropped.
    struct TempDir {
        /// Directory path deleted recursively on drop.
        path: PathBuf,
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Swizzles a row-major `rows x cols` matrix into cuBLASLt's 128 by 4 blocked layout.
    fn swizzle_reference(plain: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        let tile_rows = MINIMAX_H3_SCALE_TILE_ROWS as usize;
        let tile_cols = MINIMAX_H3_SCALE_TILE_COLS as usize;
        let rb_count = rows.div_ceil(tile_rows);
        let cb_count = cols.div_ceil(tile_cols);
        let mut blocked = vec![0u8; rb_count * cb_count * SCALE_TILE_BYTES];
        for r in 0..rows {
            let rb = r / tile_rows;
            let r_in = r % tile_rows;
            let sub = r_in / SCALE_SUB_ROWS;
            let lane = r_in % SCALE_SUB_ROWS;
            for c in 0..cols {
                let cb = c / tile_cols;
                let c_in = c % tile_cols;
                let idx = (rb * cb_count + cb) * SCALE_TILE_BYTES
                    + lane * (SCALE_SUB_BLOCKS * tile_cols)
                    + sub * tile_cols
                    + c_in;
                blocked[idx] = plain[r * cols + c];
            }
        }
        blocked
    }

    #[test]
    fn fill_gaussian_is_deterministic_and_handles_odd_counts() {
        let mut a = vec![0.0_f32; 4097];
        let mut b = vec![0.0_f32; 4097];
        let mut c = vec![0.0_f32; 4097];
        // SAFETY: Buffers have 4097 writable floats each.
        unsafe {
            minimax_h3_fill_gaussian(a.as_mut_ptr(), a.len(), 42);
            minimax_h3_fill_gaussian(b.as_mut_ptr(), b.len(), 42);
            minimax_h3_fill_gaussian(c.as_mut_ptr(), c.len(), 43);
            minimax_h3_fill_gaussian(ptr::null_mut(), 0, 42);
        }
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn unswizzle_nvfp4_scales_roundtrips_byte_for_byte() {
        for (rows, cols) in [(131usize, 6usize), (512, 320)] {
            let plain: Vec<u8> = (0..rows * cols)
                .map(|i| ((i * 37 + 11) & 0x7e) as u8)
                .collect();
            let blocked = swizzle_reference(&plain, rows, cols);
            let mut roundtrip = vec![0u8; rows * cols];
            // SAFETY: Buffers match validated dimensions.
            unsafe {
                minimax_h3_unswizzle_nvfp4_scales(
                    roundtrip.as_mut_ptr(),
                    blocked.as_ptr(),
                    rows as c_int,
                    cols as c_int,
                );
            }
            assert_eq!(roundtrip, plain);
        }
    }

    #[test]
    fn read_tensor_bytes_and_scalar_f32_read_unaligned_safetensors() {
        let dir_path =
            std::env::temp_dir().join(format!("eremite-minimax-h3-quant-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir_path);
        fs::create_dir_all(&dir_path).expect("create temp dir");
        let _guard = TempDir {
            path: dir_path.clone(),
        };
        let file_path = dir_path.join("sample.safetensors");
        let payload: Vec<u8> = (0..1024usize)
            .map(|i| ((i * 19 + 5) & 0x7e) as u8)
            .collect();
        let scalar: f32 = 0.03125;
        let header = format!(
            "{{\"scales\":{{\"dtype\":\"F8_E4M3\",\"shape\":[128,8],\"data_offsets\":[0,{}]}},\
             \"scale2\":{{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[{},{}]}}}}",
            payload.len(),
            payload.len(),
            payload.len() + size_of::<f32>()
        );
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&payload);
        raw.extend_from_slice(&scalar.to_le_bytes());
        fs::write(&file_path, &raw).expect("write temp safetensors");

        let c_path = CString::new(file_path.to_str().expect("utf8 path")).expect("cstr path");
        // SAFETY: Valid NUL-terminated path and live index opened for this test.
        unsafe {
            let idx = tensor_index_open_file(c_path.as_ptr());
            let got_scalar = minimax_h3_read_scalar_f32(get_tensor(idx, "scale2"));
            assert_eq!(got_scalar.to_bits(), scalar.to_bits());
            let mut got_bytes = vec![0u8; payload.len()];
            minimax_h3_read_tensor_bytes(
                get_tensor(idx, "scales"),
                got_bytes.as_mut_ptr().cast::<c_void>(),
                got_bytes.len(),
            );
            assert_eq!(got_bytes, payload);
            tensor_index_close(idx);
        }
    }

    #[test]
    fn hooks_helpers_report_stop_contention_and_budget() {
        let cancel = AtomicI32::new(0);
        let other_idle: c_int = 0;
        let other_busy: c_int = 2;
        let budget: c_double = 0.25;
        let mut hooks = MinimaxH3RunHooks {
            other_passes: &raw const other_idle,
            turn_budget: &raw const budget,
            cancelled: &raw const cancel,
            ..MinimaxH3RunHooks::default()
        };
        // SAFETY: All pointers inside `hooks` refer to live stack variables above.
        unsafe {
            assert_eq!(minimax_h3_should_stop(ptr::null()), 0);
            assert_eq!(minimax_h3_should_stop(&raw const hooks), 0);
            assert_eq!(minimax_h3_hooks_contended(&raw const hooks), 0);
            assert_eq!(minimax_h3_hooks_turn_budget(ptr::null()), 0.0);
            assert_eq!(minimax_h3_hooks_turn_budget(&raw const hooks), 0.25);
            cancel.store(1, Ordering::Release);
            hooks.other_passes = &raw const other_busy;
            assert_eq!(minimax_h3_should_stop(&raw const hooks), 1);
            assert_eq!(minimax_h3_hooks_contended(&raw const hooks), 1);
        }
    }
}
