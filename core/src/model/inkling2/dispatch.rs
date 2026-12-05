//! GPU kernel parameter structs and dispatch helpers for Inkling-2-Mini.

use core::ffi::{c_int, c_void};
use core::mem::size_of;

use crate::gpu::{
    Buf, GpuCommandBuffer, gpu_bind_buffer, gpu_copy_bytes, gpu_run_kernel,
    gpu_run_kernel_indirect, gpu_select_kernel,
};

use super::{
    BF16_MV_ROWS_PER_SG, BF16_MV_SGS, BF16_MV_SPLIT_MID, BF16_MV_SPLIT_MID_N, BF16_MV_SPLIT_MIN_K,
    BF16_MV_SPLIT_SMALL, BF16_MV_SPLIT_SMALL_N, BF16_MV_SPLIT_TINY, BF16_MV_SPLIT_TINY_N,
    BF16_NARROW_MVM_N, Bf16Lin, COMBINE_THREADS, CONV_MLP_OFF, ELEM_THREADS, GATE_SOFTCAP,
    INK2_DIM, INK2_GATE_RANK, INK2_INTER, INK2_KV_DIM, INK2_MAX_BATCH_ROWS, INK2_MAX_VERIFY,
    INK2_SCONV_RING, INK2_TOPK, INK2_VOCAB, INK2_W13_ROWS, Ink2State, KV_DYN_ROWS, LOGIT_SOFTCAP,
    LOGITS_STRIDE, MM_NARROW_MAX_N, MM_NARROW_TILE_M, MM_THREADS, MM_TILE_M, MM_TILE_N,
    MOE_IND_OFF_DN_MM, MOE_IND_OFF_DN_MV, MOE_IND_OFF_GATHER, MOE_IND_OFF_UP_MM, MOE_IND_OFF_UP_MV,
    MOE_MM_TILE, MOE_MV_DOWN_M1_ROWS, MOE_MV_MAX_M, MOE_MV_ROWS_PER_TG, MSG_GATE_MM_MIN_ROWS,
    MV_THREADS, MsgController, PhysLayer, QGRS_ROWS, RMS_EPS, ROW_THREADS, SCONV_INPLACE_MAX_ROWS,
    SCONV_RINGS_PER_LAYER, SCONV_THREADS, UNEMBED_M1_ROWS_PER_TG, UP_SOFTCAP, VEC4_WIDTH,
    conv_ring_off, global, pass_local,
};

/// Number of parallel projections inside a 2-way fused BF16 linear dispatch.
const DUAL_STREAM_GRID_Y: u32 = 2;

/// Number of parallel streams inside the 3-way Q/K/V message gate and RMSNorm.
const MSG_STREAM_COUNT: usize = 3;

/// Grid Y/Z extent matching the 3 parallel Q/K/V message streams.
const MSG_STREAM_GRID: u32 = 3;

/// Number of concatenated hidden vectors entering a message controller (`[h, m]`).
const MSG_CAT_FACTORS: usize = 2;

/// Single-vector matrix-vector parameters matching `core/kernels/kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MvParam {
    /// Output row count.
    pub n: u32,
    /// Input column count.
    pub k: u32,
    /// Group row count.
    pub group_rows: u32,
    /// Group column offset.
    pub group_k: u32,
    /// Nonzero to round outputs to BF16.
    pub round: u32,
    /// Split-K reduction factor.
    pub split: u32,
}

/// Small-batch matrix-vector parameters matching `core/kernels/kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MvmParam {
    /// Base matrix-vector parameters.
    pub mv: MvParam,
    /// Active batch row count.
    pub m: u32,
    /// Input row stride in floats.
    pub lda: u32,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// Tiled matrix-matrix parameters matching `core/kernels/kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MmParam {
    /// Active row count.
    pub m: u32,
    /// Output column count.
    pub n: u32,
    /// Inner reduction width.
    pub k: u32,
    /// Nonzero to round outputs to BF16.
    pub round: u32,
    /// Input row stride in floats.
    pub lda: u32,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// Weighted RMSNorm parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct NormParam {
    /// Row width in floats.
    pub dim: u32,
    /// Nonzero to round outputs to BF16.
    pub round: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Block Attention Residuals parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct AttnResParam {
    /// Active row count.
    pub rows: u32,
    /// Row stride between stacked blocks.
    pub block_stride: u32,
    /// Hidden width in floats.
    pub dim: u32,
    /// Number of completed blocks in `blocks`.
    pub nblocks: u32,
    /// Number of queries to evaluate.
    pub nqueries: u32,
    /// Output row stride between query results.
    pub out_row_stride: u32,
    /// Unweighted RMSNorm epsilon.
    pub eps: f32,
}

/// Three-way Q/K/V message gate parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct Msg3Param {
    /// Active row count.
    pub rows: u32,
    /// Hidden width in floats.
    pub dim: u32,
    /// Low-rank gate bottleneck width.
    pub rank: u32,
    /// Row stride between `h` streams when `distinct_h` is nonzero.
    pub h_stride_rows: u32,
    /// Row stride between message streams.
    pub m_stride_rows: u32,
    /// Nonzero when Q, K, and V use distinct `h` streams.
    pub distinct_h: u32,
    /// Unweighted RMSNorm epsilon.
    pub eps: f32,
}

/// Single-stream message gate parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MsgGateParam {
    /// Active row count.
    pub rows: u32,
    /// Hidden width in floats.
    pub dim: u32,
    /// Low-rank gate bottleneck width.
    pub rank: u32,
    /// Unweighted RMSNorm epsilon.
    pub eps: f32,
}

/// Short convolution parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct SconvParam {
    /// Active row count.
    pub rows: u32,
    /// Channel width in floats.
    pub dim: u32,
    /// Ring buffer row capacity.
    pub ring_rows: u32,
    /// Token position of row 0.
    pub pos0: u32,
    /// BF16 rounding flag or boundary copy flag.
    pub round: u32,
}

/// Per-row short-convolution target descriptor for batched decoding.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct SconvTarget {
    /// Device GPU address of the state's FP32 ring buffer.
    pub ring: u64,
    /// Token position of this row.
    pub pos: u32,
    /// Alignment padding.
    pub pad: u32,
}

/// Per-row KV target descriptor for batched decoding.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct KvTarget {
    /// Device GPU address of the state's K buffer or page table.
    pub k: u64,
    /// Device GPU address of the state's V buffer or page table.
    pub v: u64,
    /// Token position of this row.
    pub pos: u32,
    /// Ring capacity in rows (`0` for global paged KV).
    pub ring_rows: u32,
}

/// Q/K/V/R preparation parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct QkvrParam {
    /// Active row count.
    pub rows: u32,
    /// Head-major Q row stride.
    pub q_stride: u32,
    /// Token position of row 0.
    pub pos0: u32,
    /// Ring capacity in rows (`0` for global paged KV).
    pub ring_rows: u32,
    /// Nonzero on global attention visits.
    pub is_global: u32,
    /// Nonzero for multi-state batched decoding.
    pub batched: u32,
    /// Log2 tokens per global KV page.
    pub page_shift: u32,
    /// K slice byte offset inside each global KV page.
    pub k_slice_off: u32,
    /// V slice byte offset inside each global KV page.
    pub v_slice_off: u32,
    /// Nonzero to suppress global KV writes during replay.
    pub skip_kv: u32,
}

/// FlashDecoding attention parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct AttendDecodeParam {
    /// Active row count.
    pub rows: u32,
    /// Head-major Q row stride.
    pub q_stride: u32,
    /// Token position of row 0.
    pub pos0: u32,
    /// Ring capacity in rows (`0` for global paged KV).
    pub ring_rows: u32,
    /// Sliding window length (`0` for global attention).
    pub window: u32,
    /// Active partition count across the key dimension.
    pub nparts: u32,
    /// Partition stride allocated in `work.part`.
    pub part_stride: u32,
    /// Nonzero for multi-state batched decoding.
    pub batched: u32,
    /// Log2 tokens per global KV page.
    pub page_shift: u32,
    /// K slice byte offset inside each global KV page.
    pub k_slice_off: u32,
    /// V slice byte offset inside each global KV page.
    pub v_slice_off: u32,
}

/// Sliding prefill history staging parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct SlideStageParam {
    /// First historical token position copied into the slab.
    pub hist_lo: u32,
    /// Number of historical rows copied into the slab.
    pub hist_n: u32,
    /// Sliding KV ring row capacity.
    pub ring_rows: u32,
}

/// Sliding prefill Q/K/V/R preparation parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct SlidePrepParam {
    /// Active chunk row count.
    pub rows: u32,
    /// Head-major Q row stride.
    pub q_stride: u32,
    /// Token position of chunk row 0.
    pub pos0: u32,
    /// Number of historical rows staged ahead of chunk row 0.
    pub hist_n: u32,
    /// Sliding KV ring row capacity.
    pub ring_rows: u32,
}

/// FlashAttention prefill parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct AttendPrefillParam {
    /// Active row count.
    pub rows: u32,
    /// Head-major Q row stride.
    pub q_stride: u32,
    /// Token position of row 0.
    pub pos0: u32,
    /// Ring capacity in rows (`0` for linear slabs or global paged KV).
    pub ring_rows: u32,
    /// Sliding window length (`0` for global attention).
    pub window: u32,
    /// Log2 tokens per global KV page.
    pub page_shift: u32,
    /// K slice byte offset inside each global KV page.
    pub k_slice_off: u32,
    /// V slice byte offset inside each global KV page.
    pub v_slice_off: u32,
}

/// FP8 E4M3 KV dequantization parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct Fp8DequantParam {
    /// First source FP8 KV row index.
    pub start_row: u32,
    /// Number of FP8 KV rows to dequantize.
    pub n_rows: u32,
    /// Log2 tokens per global KV page (`0` for contiguous ring buffers).
    pub page_shift: u32,
    /// K slice byte offset inside each global KV page.
    pub k_slice_off: u32,
    /// V slice byte offset inside each global KV page.
    pub v_slice_off: u32,
}

/// Multi-slab FP8 global prefill attention parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct AttendSlabParam {
    /// Active row count.
    pub rows: u32,
    /// Head-major Q row stride.
    pub q_stride: u32,
    /// Token position of row 0.
    pub pos0: u32,
    /// First key position inside the current dequantized slab.
    pub k_start: u32,
    /// Number of key rows inside the current slab.
    pub k_count: u32,
    /// Nonzero on the first slab of the attention pass.
    pub is_first: u32,
    /// Nonzero on the last slab of the attention pass.
    pub is_last: u32,
}

/// Router top-k selection parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct RouteParam {
    /// Active row count.
    pub rows: u32,
    /// Total routed experts.
    pub experts: u32,
    /// Selected experts per row.
    pub topk: u32,
    /// Routing weight multiplier.
    pub scale: f32,
}

/// Single-token fused MoE down/combine/short-conv parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MoeDownM1Param {
    /// Output width in floats.
    pub n: u32,
    /// Inner width in floats.
    pub k: u32,
    /// Current token position.
    pub pos: u32,
    /// Short-convolution ring row capacity.
    pub ring_rows: u32,
}

/// Grouped MoE expert matrix parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MoeParam {
    /// Output row count per expert matrix.
    pub n: u32,
    /// Inner column count per expert matrix.
    pub k: u32,
    /// Total active `(token, expert)` pairs.
    pub npairs: u32,
    /// Total tile descriptors (`0` for indirect dispatches).
    pub ntiles: u32,
    /// SwiGLU gate softcap bound.
    pub gate_cap: f32,
    /// SwiGLU up softcap bound.
    pub up_cap: f32,
}

/// Indirect GPU MoE tile-grouping parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MoeGroupIndParam {
    /// Active row count.
    pub rows: u32,
    /// Selected experts per row.
    pub topk: u32,
    /// X threadgroup count for `w13` matrix-vector dispatch.
    pub gx13_mv: u32,
    /// X threadgroup count for `w2` matrix-vector dispatch.
    pub gx2_mv: u32,
    /// X threadgroup count for `w13` matrix-matrix dispatch.
    pub gx13_mm: u32,
    /// X threadgroup count for `w2` matrix-matrix dispatch.
    pub gx2_mm: u32,
    /// X threadgroup count for activation gather dispatch.
    pub gx_gather: u32,
}

/// Routed MoE pair-combine parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MoeCombineParam {
    /// Active row count.
    pub rows: u32,
    /// Hidden width in floats.
    pub dim: u32,
    /// Selected experts per row.
    pub topk: u32,
}

/// Fused unembedding and logit softcap parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct UnembedParam {
    /// Active row count (`1..=8`).
    pub m: u32,
    /// Unpadded vocabulary size.
    pub vocab: u32,
    /// Hidden width in floats.
    pub k: u32,
    /// Output row stride in floats.
    pub ldy: u32,
    /// Logit softcap bound.
    pub cap: f32,
    /// Reciprocal of `cap`.
    pub inv_cap: f32,
}

/// Standalone logit softcap parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct SoftcapParam {
    /// Active row count.
    pub rows: u32,
    /// Unpadded vocabulary size.
    pub vocab: u32,
    /// Output row stride in floats.
    pub stride: u32,
    /// Logit softcap bound.
    pub cap: f32,
}

/// Matrix dimensions and rounding flags for a BF16 linear projection.
#[derive(Clone, Copy)]
pub(super) struct LinShape {
    /// Active input rows.
    pub m: c_int,
    /// Output features.
    pub n: c_int,
    /// Input features.
    pub k: c_int,
    /// Output row stride in floats.
    pub ldy: c_int,
    /// Nonzero to round outputs to BF16.
    pub round: c_int,
    /// Nonzero when running prefill.
    pub is_prefill: c_int,
}

/// Full buffer and offset arguments for `run_bf16_linear_offs`.
#[derive(Clone, Copy)]
pub(super) struct Bf16LinearArgs {
    /// BF16 weight matrix `[n, k]`.
    pub w: *const Buf,
    /// Input FP32 activation buffer.
    pub x: *const Buf,
    /// Byte offset inside `x`.
    pub x_off: usize,
    /// Output FP32 buffer.
    pub y: *const Buf,
    /// Byte offset inside `y`.
    pub y_off: usize,
    /// Matrix dimensions and dispatch flags.
    pub shape: LinShape,
}

/// Arguments for a 2-way fused BF16 linear projection sharing input `x`.
#[derive(Clone, Copy)]
pub(super) struct Bf16Linear2Args {
    /// First weight matrix.
    pub a: *const Bf16Lin,
    /// First output buffer.
    pub ya: *const Buf,
    /// Second weight matrix.
    pub b: *const Bf16Lin,
    /// Second output buffer.
    pub yb: *const Buf,
    /// Shared input activation buffer.
    pub x: *const Buf,
    /// Active row count.
    pub m: c_int,
    /// Nonzero to round outputs to BF16.
    pub round: c_int,
    /// Nonzero when running prefill.
    pub is_prefill: c_int,
}

/// Arguments for standalone Block Attention Residuals dispatch.
#[derive(Clone, Copy)]
pub(super) struct AttnResArgs {
    /// Stacked completed blocks buffer.
    pub blocks: *const Buf,
    /// Current partial block sum buffer.
    pub partial: *const Buf,
    /// Query weight buffer.
    pub queries: *const Buf,
    /// Byte offset inside `queries`.
    pub q_off: usize,
    /// Output buffer.
    pub out: *const Buf,
    /// Active row count.
    pub rows: c_int,
    /// Row stride between completed blocks.
    pub block_stride: c_int,
    /// Number of completed blocks.
    pub nblocks: c_int,
    /// Number of queries to evaluate.
    pub nqueries: c_int,
    /// Output row stride between query outputs.
    pub out_stride: c_int,
}

/// Arguments for fused Block Attention Residuals and weighted RMSNorm.
#[derive(Clone, Copy)]
pub(super) struct AttnResNormArgs {
    /// Stacked completed blocks buffer.
    pub blocks: *const Buf,
    /// Byte offset inside `blocks`.
    pub blk_off: usize,
    /// Current partial block sum buffer.
    pub partial: *const Buf,
    /// Byte offset inside `partial`.
    pub part_off: usize,
    /// Query weight buffer.
    pub queries: *const Buf,
    /// Byte offset inside `queries`.
    pub q_off: usize,
    /// RMSNorm weight buffers for up to 3 queries (`null` aliases slot 0).
    pub w: [*const Buf; MSG_STREAM_COUNT],
    /// Output buffers for up to 3 queries (`null` aliases slot 0).
    pub out: [*const Buf; MSG_STREAM_COUNT],
    /// Active row count.
    pub rows: c_int,
    /// Row stride between completed blocks.
    pub block_stride: c_int,
    /// Number of completed blocks.
    pub nblocks: c_int,
    /// Number of queries to evaluate (`1` or `3`).
    pub nqueries: c_int,
}

/// Arguments for the fused 3-way Q/K/V loop message gate and RMSNorm.
#[derive(Clone, Copy)]
pub(super) struct MsgGate3Args {
    /// Residual input buffer (`1` or `3` streams).
    pub h: *const Buf,
    /// Cross-pass retrieved message buffer (`3` streams).
    pub m: *const Buf,
    /// Message controllers for Q, K, and V.
    pub ctrl: [*const MsgController; MSG_STREAM_COUNT],
    /// Output RMSNorm weight buffers for Q, K, and V.
    pub norm_w: [*const Buf; MSG_STREAM_COUNT],
    /// Active row count.
    pub rows: c_int,
    /// Nonzero when Q, K, and V have separate `h` slices.
    pub distinct_h: c_int,
    /// Nonzero when running prefill.
    pub is_prefill: c_int,
}

/// Arguments for one single-stream loop message gate.
#[derive(Clone, Copy)]
pub(super) struct MsgGateArgs {
    /// Residual input buffer.
    pub h: *const Buf,
    /// Byte offset inside `h`.
    pub h_off: usize,
    /// Cross-pass message buffer.
    pub m: *const Buf,
    /// Byte offset inside `m`.
    pub m_off: usize,
    /// Message controller weights.
    pub ctrl: *const MsgController,
    /// Output FP32 buffer.
    pub out: *const Buf,
    /// Active row count.
    pub rows: c_int,
    /// Nonzero when running prefill.
    pub is_prefill: c_int,
}

/// Target ring description shared by short-convolution dispatch helpers.
#[derive(Clone, Copy)]
pub(super) struct SconvRingRef {
    /// Owning sequence state (`null` ignored when `batched != 0`).
    pub state: *const Ink2State,
    /// Logical visit index in `0..48`.
    pub visit: c_int,
    /// Byte offset of the sub-ring inside one visit's conv slice.
    pub sub_off: usize,
    /// Sub-ring kind index in `0..4` for batched target indexing.
    pub kind: c_int,
    /// Active row count.
    pub rows: c_int,
    /// Token position of row 0.
    pub pos0: c_int,
    /// Nonzero for multi-state batched decoding.
    pub batched: c_int,
}

/// Arguments for fused post-attention static short convolution and residual update.
#[derive(Clone, Copy)]
pub(super) struct SconvPostArgs {
    /// Attention output projection buffer.
    pub x: *const Buf,
    /// Static short-convolution filter weights `[2304, 4]`.
    pub w: *const Buf,
    /// Current residual block sum buffer.
    pub cur: *const Buf,
    /// Output updated residual buffer.
    pub out: *const Buf,
    /// Completed block destination buffer (used when `is_boundary != 0`).
    pub blk: *const Buf,
    /// Byte offset inside `blk`.
    pub blk_off: usize,
    /// Short-convolution ring metadata.
    pub ring: SconvRingRef,
    /// Nonzero when this visit finishes the previous AttnRes block.
    pub is_boundary: c_int,
}

/// Arguments for fused post-MLP static short convolution and residual add.
#[derive(Clone, Copy)]
pub(super) struct SconvAddArgs {
    /// Combined MoE output buffer.
    pub x: *const Buf,
    /// Static short-convolution filter weights `[2304, 4]`.
    pub w: *const Buf,
    /// Residual stream input buffer.
    pub residual: *const Buf,
    /// Output residual buffer.
    pub out: *const Buf,
    /// Sequence state holding `conv_ring`.
    pub state: *const Ink2State,
    /// Logical visit index in `0..48`.
    pub visit: c_int,
    /// Active row count.
    pub rows: c_int,
    /// Token position of row 0.
    pub pos0: c_int,
}

/// Arguments for host-grouped routed MoE expert dispatch.
#[derive(Clone, Copy)]
pub(super) struct MoeExpertArgs {
    /// Physical layer weights.
    pub pl: *const PhysLayer,
    /// Buffer of per-expert GPU device address quads.
    pub expert_table: *const Buf,
    /// Active row count.
    pub rows: c_int,
    /// Number of tile descriptors in `work.tiles`.
    pub ntiles: c_int,
    /// Nonzero to dispatch small-tile matrix-vector kernels.
    pub run_mv: c_int,
    /// Nonzero to dispatch large-tile matrix-matrix kernels.
    pub run_mm: c_int,
    /// Nonzero to dispatch the pair-combine kernel into `work.cur2`.
    pub run_combine: c_int,
}

/// Copies an inline `#[repr(C)]` parameter value into Metal buffer slot `idx`.
#[inline]
pub(super) unsafe fn copy_param<T>(c: *mut GpuCommandBuffer, idx: c_int, value: &T) {
    // SAFETY: Caller supplies a live command buffer and initialized value.
    unsafe {
        gpu_copy_bytes(c, idx, (value as *const T).cast::<c_void>(), size_of::<T>());
    }
}

/// Chooses split-K for `mv_bf16` and `mvm_bf16` to saturate the GPU on narrow
/// output projections while keeping `m = 1` and `m = 2..=8` identical in
/// reduction order.
pub(super) fn pick_mv_split(n: c_int, k: c_int) -> u32 {
    if k < BF16_MV_SPLIT_MIN_K as c_int {
        return 1;
    }
    if n <= BF16_MV_SPLIT_TINY_N as c_int {
        return BF16_MV_SPLIT_TINY;
    }
    if n <= BF16_MV_SPLIT_SMALL_N as c_int {
        return BF16_MV_SPLIT_SMALL;
    }
    if n <= BF16_MV_SPLIT_MID_N as c_int {
        return BF16_MV_SPLIT_MID;
    }
    1
}

/// Dispatches a single BF16 linear projection `y = x @ w^T` at byte offsets
/// `x_off` and `y_off`, choosing `mv_bf16`, `mvm_bf16`, narrow `mm_bf16`, or
/// tiled `mm_bf16`.
pub(super) unsafe fn run_bf16_linear_offs(c: *mut GpuCommandBuffer, args: &Bf16LinearArgs) {
    // SAFETY: Caller owns active command buffer `c` and valid GPU buffer pointers.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let s = args.shape;
        if s.is_prefill == 0 && s.m == 1 {
            let split = pick_mv_split(s.n, s.k);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let p = MvParam {
                n: s.n as u32,
                k: s.k as u32,
                group_rows: s.n as u32,
                group_k: 0,
                round: s.round as u32,
                split,
            };
            gpu_select_kernel(c, (*k_tbl).mv_bf16);
            gpu_bind_buffer(c, 0, args.w, 0);
            gpu_bind_buffer(c, 2, args.x, args.x_off);
            gpu_bind_buffer(c, 3, args.y, args.y_off);
            copy_param(c, 4, &p);
            gpu_run_kernel(
                c,
                (s.n as u32).div_ceil(rows_per_tg),
                1,
                1,
                MV_THREADS,
                1,
                1,
            );
        } else if s.is_prefill == 0
            && (s.m <= INK2_MAX_BATCH_ROWS || (s.m <= INK2_MAX_VERIFY && s.n <= BF16_NARROW_MVM_N))
        {
            let split = pick_mv_split(s.n, s.k);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let gx = (s.n as u32).div_ceil(rows_per_tg);
            let mut r0 = 0;
            while r0 < s.m {
                let chunk = (s.m - r0).min(INK2_MAX_BATCH_ROWS);
                let p = MvmParam {
                    mv: MvParam {
                        n: s.n as u32,
                        k: s.k as u32,
                        group_rows: s.n as u32,
                        group_k: 0,
                        round: s.round as u32,
                        split,
                    },
                    m: chunk as u32,
                    lda: s.k as u32,
                    ldy: s.ldy as u32,
                };
                gpu_select_kernel(c, (*k_tbl).mvm_bf16);
                gpu_bind_buffer(c, 0, args.w, 0);
                gpu_bind_buffer(
                    c,
                    2,
                    args.x,
                    args.x_off + (r0 as usize) * (s.k as usize) * size_of::<f32>(),
                );
                gpu_bind_buffer(
                    c,
                    3,
                    args.y,
                    args.y_off + (r0 as usize) * (s.ldy as usize) * size_of::<f32>(),
                );
                copy_param(c, 4, &p);
                gpu_run_kernel(c, gx, 1, 1, MV_THREADS, 1, 1);
                r0 += INK2_MAX_BATCH_ROWS;
            }
        } else if s.is_prefill != 0 && s.n <= MM_NARROW_MAX_N && s.m >= MM_NARROW_TILE_M {
            let p = MmParam {
                m: s.m as u32,
                n: s.n as u32,
                k: s.k as u32,
                round: s.round as u32,
                lda: s.k as u32,
                ldy: s.ldy as u32,
            };
            gpu_select_kernel(c, (*k_tbl).mm_bf16_narrow);
            gpu_bind_buffer(c, 0, args.w, 0);
            gpu_bind_buffer(c, 1, args.x, args.x_off);
            gpu_bind_buffer(c, 2, args.y, args.y_off);
            copy_param(c, 3, &p);
            let tiles_n = (s.n as u32).div_ceil(MM_TILE_N as u32);
            let tiles_m = (s.m as u32).div_ceil(MM_NARROW_TILE_M as u32);
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        } else {
            let p = MmParam {
                m: s.m as u32,
                n: s.n as u32,
                k: s.k as u32,
                round: s.round as u32,
                lda: s.k as u32,
                ldy: s.ldy as u32,
            };
            gpu_select_kernel(c, (*k_tbl).mm_bf16);
            gpu_bind_buffer(c, 0, args.w, 0);
            gpu_bind_buffer(c, 2, args.x, args.x_off);
            gpu_bind_buffer(c, 3, args.y, args.y_off);
            copy_param(c, 4, &p);
            let tiles_n = (s.n as u32).div_ceil(MM_TILE_N as u32);
            let tiles_m = (s.m as u32).div_ceil(MM_TILE_M as u32);
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Dispatches a single BF16 linear projection `y = x @ w^T` at input byte offset `x_off`.
pub(super) unsafe fn run_bf16_linear_off(
    c: *mut GpuCommandBuffer,
    w: *const Buf,
    x: *const Buf,
    x_off: usize,
    y: *const Buf,
    shape: LinShape,
) {
    let args = Bf16LinearArgs {
        w,
        x,
        x_off,
        y,
        y_off: 0,
        shape,
    };
    // SAFETY: Forwards caller-validated handles and offsets.
    unsafe { run_bf16_linear_offs(c, &args) };
}

/// Dispatches a single BF16 linear projection `y = x @ w^T` at byte offset 0.
pub(super) unsafe fn run_bf16_linear(
    c: *mut GpuCommandBuffer,
    w: *const Buf,
    x: *const Buf,
    y: *const Buf,
    shape: LinShape,
) {
    let args = Bf16LinearArgs {
        w,
        x,
        x_off: 0,
        y,
        y_off: 0,
        shape,
    };
    // SAFETY: Forwards caller-validated handles.
    unsafe { run_bf16_linear_offs(c, &args) };
}

/// Dispatches the packed 4-way `[wq; gate_attn; wr; sink_proj]` projection
/// (`6552 x 2304`) in one kernel across decode, verify, and prefill.
pub(super) unsafe fn run_qgrs(
    c: *mut GpuCommandBuffer,
    pl: *const PhysLayer,
    x: *const Buf,
    m: c_int,
    is_prefill: c_int,
) {
    // SAFETY: Caller supplies a live command buffer, layer, and input buffer.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let w = &raw const (*pass_local()).work;
        if is_prefill == 0 && m == 1 {
            let rows_per_tg = BF16_MV_SGS * BF16_MV_ROWS_PER_SG;
            let k = INK2_DIM as u32;
            gpu_select_kernel(c, (*k_tbl).qgrs_mv);
            gpu_bind_buffer(c, 0, &raw const (*pl).qgrs_w, 0);
            gpu_bind_buffer(c, 1, x, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).gate, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).r_raw, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).sink, 0);
            copy_param(c, 6, &k);
            gpu_run_kernel(
                c,
                (QGRS_ROWS as u32).div_ceil(rows_per_tg),
                1,
                1,
                MV_THREADS,
                1,
                1,
            );
        } else if is_prefill == 0 && m <= INK2_MAX_BATCH_ROWS {
            let rows_per_tg = BF16_MV_SGS * BF16_MV_ROWS_PER_SG;
            let mk = [m as u32, INK2_DIM as u32];
            gpu_select_kernel(c, (*k_tbl).qgrs_mvm);
            gpu_bind_buffer(c, 0, &raw const (*pl).qgrs_w, 0);
            gpu_bind_buffer(c, 1, x, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).gate, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).r_raw, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).sink, 0);
            copy_param(c, 6, &mk);
            gpu_run_kernel(
                c,
                (QGRS_ROWS as u32).div_ceil(rows_per_tg),
                1,
                1,
                MV_THREADS,
                1,
                1,
            );
        } else {
            let mk = [m as u32, INK2_DIM as u32];
            let tiles_n = (QGRS_ROWS as u32).div_ceil(MM_TILE_N as u32);
            let tiles_m = (m as u32).div_ceil(MM_TILE_M as u32);
            gpu_select_kernel(c, (*k_tbl).qgrs_mm);
            gpu_bind_buffer(c, 0, &raw const (*pl).qgrs_w, 0);
            gpu_bind_buffer(c, 1, x, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).gate, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).r_raw, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).sink, 0);
            copy_param(c, 6, &mk);
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Dispatches 2-stream `wk(xk)` and `wv(xv)` on message-passing sliding visits.
pub(super) unsafe fn run_kv_dual(
    c: *mut GpuCommandBuffer,
    pl: *const PhysLayer,
    xk: *const Buf,
    xv: *const Buf,
    m: c_int,
    is_prefill: c_int,
) {
    // SAFETY: Caller supplies a live command buffer, layer, and input buffers.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let w = &raw const (*pass_local()).work;
        if is_prefill == 0 && m <= INK2_MAX_BATCH_ROWS {
            let split = pick_mv_split(INK2_KV_DIM, INK2_DIM);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let p = MvmParam {
                mv: MvParam {
                    n: INK2_KV_DIM as u32,
                    k: INK2_DIM as u32,
                    group_rows: INK2_KV_DIM as u32,
                    group_k: 0,
                    round: 1,
                    split,
                },
                m: m as u32,
                lda: INK2_DIM as u32,
                ldy: INK2_KV_DIM as u32,
            };
            gpu_select_kernel(c, (*k_tbl).kv_dual_mvm);
            gpu_bind_buffer(c, 0, &raw const (*pl).wk.w, 0);
            gpu_bind_buffer(c, 1, &raw const (*pl).wv.w, 0);
            gpu_bind_buffer(c, 2, xk, 0);
            gpu_bind_buffer(c, 3, xv, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).k_raw, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).v_raw, 0);
            copy_param(c, 6, &p);
            gpu_run_kernel(
                c,
                (INK2_KV_DIM as u32).div_ceil(rows_per_tg),
                DUAL_STREAM_GRID_Y,
                1,
                MV_THREADS,
                1,
                1,
            );
            return;
        }
        run_bf16_linear(
            c,
            &raw const (*pl).wk.w,
            xk,
            &raw const (*w).k_raw,
            LinShape {
                m,
                n: (*pl).wk.n,
                k: (*pl).wk.k,
                ldy: (*pl).wk.n,
                round: 1,
                is_prefill,
            },
        );
        run_bf16_linear(
            c,
            &raw const (*pl).wv.w,
            xv,
            &raw const (*w).v_raw,
            LinShape {
                m,
                n: (*pl).wv.n,
                k: (*pl).wv.k,
                ldy: (*pl).wv.n,
                round: 1,
                is_prefill,
            },
        );
    }
}

/// Dispatches packed global `[wk; k_sconv_proj]` or `[wv; v_sconv_proj]`
/// (`1056 x 2304`) in one kernel across decode, verify, and prefill.
pub(super) unsafe fn run_kv_dyn(
    c: *mut GpuCommandBuffer,
    w: *const Buf,
    x: *const Buf,
    y_kv: *const Buf,
    y_dyn: *const Buf,
    m: c_int,
    is_prefill: c_int,
) {
    // SAFETY: Caller supplies a live command buffer and GPU buffers.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        if is_prefill == 0 && m <= INK2_MAX_BATCH_ROWS {
            let split = pick_mv_split(INK2_KV_DIM, INK2_DIM);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let p = MvmParam {
                mv: MvParam {
                    n: KV_DYN_ROWS as u32,
                    k: INK2_DIM as u32,
                    group_rows: KV_DYN_ROWS as u32,
                    group_k: 0,
                    round: 1,
                    split,
                },
                m: m as u32,
                lda: INK2_DIM as u32,
                ldy: INK2_KV_DIM as u32,
            };
            gpu_select_kernel(c, (*k_tbl).kv_dyn_mvm);
            gpu_bind_buffer(c, 0, w, 0);
            gpu_bind_buffer(c, 1, x, 0);
            gpu_bind_buffer(c, 2, y_kv, 0);
            gpu_bind_buffer(c, 3, y_dyn, 0);
            copy_param(c, 4, &p);
            gpu_run_kernel(
                c,
                (KV_DYN_ROWS as u32).div_ceil(rows_per_tg),
                1,
                1,
                MV_THREADS,
                1,
                1,
            );
        } else {
            let mk = [m as u32, INK2_DIM as u32];
            let tiles_n = (KV_DYN_ROWS as u32).div_ceil(MM_TILE_N as u32);
            let tiles_m = (m as u32).div_ceil(MM_TILE_M as u32);
            gpu_select_kernel(c, (*k_tbl).kv_dyn_mm);
            gpu_bind_buffer(c, 0, w, 0);
            gpu_bind_buffer(c, 1, x, 0);
            gpu_bind_buffer(c, 2, y_kv, 0);
            gpu_bind_buffer(c, 3, y_dyn, 0);
            copy_param(c, 4, &mk);
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Dispatches fused unembedding and softcap for `1..=8` rows, or `mm_bf16` plus
/// `logit_softcap` for larger batches.
pub(super) unsafe fn run_unembed_softcap(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    x_off: usize,
    y: *const Buf,
    m: c_int,
    is_prefill: c_int,
) {
    // SAFETY: Caller supplies a live command buffer and valid input/output buffers.
    unsafe {
        let g = global();
        let k_tbl = &raw const (*g).kernels;
        let unembed = &raw const (*g).unembed_w;
        if is_prefill == 0 && m <= INK2_MAX_BATCH_ROWS {
            let rows_per_tg = if m == 1 {
                UNEMBED_M1_ROWS_PER_TG
            } else {
                BF16_MV_SGS * BF16_MV_ROWS_PER_SG
            };
            let up = UnembedParam {
                m: m as u32,
                vocab: INK2_VOCAB as u32,
                k: INK2_DIM as u32,
                ldy: LOGITS_STRIDE as u32,
                cap: LOGIT_SOFTCAP,
                inv_cap: 1.0 / LOGIT_SOFTCAP,
            };
            gpu_select_kernel(
                c,
                if m == 1 {
                    (*k_tbl).unembed_softcap_m1
                } else {
                    (*k_tbl).unembed_softcap
                },
            );
            gpu_bind_buffer(c, 0, unembed, 0);
            gpu_bind_buffer(c, 1, x, x_off);
            gpu_bind_buffer(c, 2, y, 0);
            copy_param(c, 3, &up);
            gpu_run_kernel(
                c,
                (INK2_VOCAB as u32).div_ceil(rows_per_tg),
                1,
                1,
                MV_THREADS,
                1,
                1,
            );
            return;
        }
        run_bf16_linear_off(
            c,
            unembed,
            x,
            x_off,
            y,
            LinShape {
                m,
                n: INK2_VOCAB,
                k: INK2_DIM,
                ldy: LOGITS_STRIDE,
                round: 0,
                is_prefill,
            },
        );
        let sp = SoftcapParam {
            rows: m as u32,
            vocab: INK2_VOCAB as u32,
            stride: LOGITS_STRIDE as u32,
            cap: LOGIT_SOFTCAP,
        };
        gpu_select_kernel(c, (*k_tbl).logit_softcap);
        gpu_bind_buffer(c, 0, y, 0);
        copy_param(c, 1, &sp);
        gpu_run_kernel(
            c,
            (INK2_VOCAB as u32).div_ceil(ELEM_THREADS),
            m as u32,
            1,
            ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Dispatches 2 BF16 linear projections sharing the same input `x` and width `k`
/// in one fused dispatch during decode or verify, or 2 separate calls during prefill.
pub(super) unsafe fn run_bf16_linear2(c: *mut GpuCommandBuffer, args: &Bf16Linear2Args) {
    // SAFETY: Caller supplies live buffers and initialized `Bf16Lin` descriptors.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let a = args.a;
        let b = args.b;
        if args.is_prefill == 0 && args.m <= INK2_MAX_BATCH_ROWS {
            let max_n = (*a).n.max((*b).n);
            let split = pick_mv_split(max_n, (*a).k);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let dims: [[u32; 2]; 2] = [
                [(*a).n as u32, (*a).n as u32],
                [(*b).n as u32, (*b).n as u32],
            ];
            let gx = (max_n as u32).div_ceil(rows_per_tg);
            if args.m == 1 {
                let p = MvParam {
                    n: max_n as u32,
                    k: (*a).k as u32,
                    group_rows: max_n as u32,
                    group_k: 0,
                    round: args.round as u32,
                    split,
                };
                gpu_select_kernel(c, (*k_tbl).mv_bf16_2);
                gpu_bind_buffer(c, 0, &raw const (*a).w, 0);
                gpu_bind_buffer(c, 2, args.x, 0);
                gpu_bind_buffer(c, 3, args.ya, 0);
                copy_param(c, 4, &p);
                gpu_bind_buffer(c, 5, &raw const (*b).w, 0);
                gpu_bind_buffer(c, 7, args.yb, 0);
                copy_param(c, 11, &dims);
                gpu_run_kernel(c, gx, DUAL_STREAM_GRID_Y, 1, MV_THREADS, 1, 1);
            } else {
                let p = MvmParam {
                    mv: MvParam {
                        n: max_n as u32,
                        k: (*a).k as u32,
                        group_rows: max_n as u32,
                        group_k: 0,
                        round: args.round as u32,
                        split,
                    },
                    m: args.m as u32,
                    lda: (*a).k as u32,
                    ldy: max_n as u32,
                };
                gpu_select_kernel(c, (*k_tbl).mvm_bf16_2);
                gpu_bind_buffer(c, 0, &raw const (*a).w, 0);
                gpu_bind_buffer(c, 2, args.x, 0);
                gpu_bind_buffer(c, 3, args.ya, 0);
                copy_param(c, 4, &p);
                gpu_bind_buffer(c, 5, &raw const (*b).w, 0);
                gpu_bind_buffer(c, 7, args.yb, 0);
                copy_param(c, 11, &dims);
                gpu_run_kernel(c, gx, DUAL_STREAM_GRID_Y, 1, MV_THREADS, 1, 1);
            }
            return;
        }
        run_bf16_linear(
            c,
            &raw const (*a).w,
            args.x,
            args.ya,
            LinShape {
                m: args.m,
                n: (*a).n,
                k: (*a).k,
                ldy: (*a).n,
                round: args.round,
                is_prefill: args.is_prefill,
            },
        );
        run_bf16_linear(
            c,
            &raw const (*b).w,
            args.x,
            args.yb,
            LinShape {
                m: args.m,
                n: (*b).n,
                k: (*b).k,
                ldy: (*b).n,
                round: args.round,
                is_prefill: args.is_prefill,
            },
        );
    }
}

/// Dispatches weighted RMSNorm on `rows` rows of `INK2_DIM` floats.
pub(super) unsafe fn run_rmsnorm(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    x_off: usize,
    w: *const Buf,
    y: *const Buf,
    rows: c_int,
    round: c_int,
) {
    // SAFETY: Caller supplies live GPU buffers and command buffer.
    unsafe {
        let p = NormParam {
            dim: INK2_DIM as u32,
            round: round as u32,
            eps: RMS_EPS,
        };
        gpu_select_kernel(c, (*global()).kernels.rmsnorm);
        gpu_bind_buffer(c, 0, x, x_off);
        gpu_bind_buffer(c, 1, w, 0);
        gpu_bind_buffer(c, 2, y, 0);
        copy_param(c, 3, &p);
        gpu_run_kernel(c, rows as u32, 1, 1, ROW_THREADS, 1, 1);
    }
}

/// Dispatches Block Attention Residuals over `nblocks` stacked blocks and
/// `partial` using `nqueries` FP32 queries.
pub(super) unsafe fn run_attn_res(c: *mut GpuCommandBuffer, args: &AttnResArgs) {
    // SAFETY: Caller supplies live GPU buffers and command buffer.
    unsafe {
        let p = AttnResParam {
            rows: args.rows as u32,
            block_stride: args.block_stride as u32,
            dim: INK2_DIM as u32,
            nblocks: args.nblocks as u32,
            nqueries: args.nqueries as u32,
            out_row_stride: args.out_stride as u32,
            eps: RMS_EPS,
        };
        gpu_select_kernel(c, (*global()).kernels.attn_res);
        gpu_bind_buffer(c, 0, args.blocks, 0);
        gpu_bind_buffer(c, 1, args.partial, 0);
        gpu_bind_buffer(c, 2, args.queries, args.q_off);
        gpu_bind_buffer(c, 3, args.out, 0);
        copy_param(c, 4, &p);
        gpu_run_kernel(c, args.rows as u32, 1, 1, ROW_THREADS, 1, 1);
    }
}

/// Dispatches fused Block Attention Residuals and weighted BF16-rounded RMSNorm
/// for 1 or 3 queries.
pub(super) unsafe fn run_attn_res_rmsnorm(c: *mut GpuCommandBuffer, args: &AttnResNormArgs) {
    // SAFETY: Caller supplies live GPU buffers; null secondary entries alias slot 0.
    unsafe {
        let p = AttnResParam {
            rows: args.rows as u32,
            block_stride: args.block_stride as u32,
            dim: INK2_DIM as u32,
            nblocks: args.nblocks as u32,
            nqueries: args.nqueries as u32,
            out_row_stride: args.rows as u32,
            eps: RMS_EPS,
        };
        let w0 = args.w[0];
        let w1 = if args.w[1].is_null() { w0 } else { args.w[1] };
        let w2 = if args.w[2].is_null() { w0 } else { args.w[2] };
        let o0 = args.out[0];
        let o1 = if args.out[1].is_null() {
            o0
        } else {
            args.out[1]
        };
        let o2 = if args.out[2].is_null() {
            o0
        } else {
            args.out[2]
        };
        gpu_select_kernel(c, (*global()).kernels.attn_res_rmsnorm);
        gpu_bind_buffer(c, 0, args.blocks, args.blk_off);
        gpu_bind_buffer(c, 1, args.partial, args.part_off);
        gpu_bind_buffer(c, 2, args.queries, args.q_off);
        gpu_bind_buffer(c, 3, w0, 0);
        gpu_bind_buffer(c, 4, w1, 0);
        gpu_bind_buffer(c, 5, w2, 0);
        gpu_bind_buffer(c, 6, o0, 0);
        gpu_bind_buffer(c, 7, o1, 0);
        gpu_bind_buffer(c, 8, o2, 0);
        copy_param(c, 9, &p);
        gpu_run_kernel(c, args.rows as u32, 1, 1, ROW_THREADS, 1, 1);
    }
}

/// Dispatches 3-way Q/K/V loop message gates followed by 3-way weighted
/// BF16-rounded RMSNorm.
pub(super) unsafe fn run_msg_gate_3_rmsnorm(c: *mut GpuCommandBuffer, args: &MsgGate3Args) {
    // SAFETY: Caller supplies live buffers and 3 valid `MsgController` pointers.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let w = &raw const (*pass_local()).work;
        let cq = args.ctrl[0];
        let ck = args.ctrl[1];
        let cv = args.ctrl[2];
        let p = Msg3Param {
            rows: args.rows as u32,
            dim: INK2_DIM as u32,
            rank: INK2_GATE_RANK as u32,
            h_stride_rows: (*w).cap_rows as u32,
            m_stride_rows: (*w).cap_rows as u32,
            distinct_h: args.distinct_h as u32,
            eps: RMS_EPS,
        };
        gpu_select_kernel(c, (*k_tbl).msg_cat_norm_3);
        gpu_bind_buffer(c, 0, args.h, 0);
        gpu_bind_buffer(c, 1, args.m, 0);
        gpu_bind_buffer(c, 2, &raw const (*w).msg_cat, 0);
        copy_param(c, 3, &p);
        gpu_run_kernel(c, args.rows as u32, MSG_STREAM_GRID, 1, ROW_THREADS, 1, 1);

        if args.is_prefill == 0 && args.rows <= INK2_MAX_BATCH_ROWS {
            let split = pick_mv_split((*cq).down.n, (*cq).down.k);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let mp = MvmParam {
                mv: MvParam {
                    n: (*cq).down.n as u32,
                    k: (*cq).down.k as u32,
                    group_rows: (*cq).down.n as u32,
                    group_k: 0,
                    round: 1,
                    split,
                },
                m: args.rows as u32,
                lda: (*cq).down.k as u32,
                ldy: (*cq).down.n as u32,
            };
            gpu_select_kernel(c, (*k_tbl).msg_down_3);
            gpu_bind_buffer(c, 0, &raw const (*cq).down.w, 0);
            gpu_bind_buffer(c, 1, &raw const (*ck).down.w, 0);
            gpu_bind_buffer(c, 2, &raw const (*cv).down.w, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).msg_cat, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).msg_g, 0);
            copy_param(c, 5, &mp);
            gpu_run_kernel(
                c,
                ((*cq).down.n as u32).div_ceil(rows_per_tg),
                MSG_STREAM_GRID,
                1,
                MV_THREADS,
                1,
                1,
            );
        } else if args.is_prefill != 0 && args.rows >= MSG_GATE_MM_MIN_ROWS {
            let mk = [args.rows as u32, (*cq).down.k as u32];
            let tm = (args.rows as u32).div_ceil(MM_NARROW_TILE_M as u32);
            gpu_select_kernel(c, (*k_tbl).msg_down_3_mm);
            gpu_bind_buffer(c, 0, &raw const (*cq).down.w, 0);
            gpu_bind_buffer(c, 1, &raw const (*ck).down.w, 0);
            gpu_bind_buffer(c, 2, &raw const (*cv).down.w, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).msg_cat, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).msg_g, 0);
            copy_param(c, 5, &mk);
            gpu_run_kernel(c, tm, MSG_STREAM_GRID, 1, MM_THREADS, 1, 1);
        } else {
            let cat_bytes =
                (args.rows as usize) * MSG_CAT_FACTORS * (INK2_DIM as usize) * size_of::<f32>();
            let g_bytes = (args.rows as usize) * (INK2_GATE_RANK as usize) * size_of::<f32>();
            for (s, &ctrl) in args.ctrl.iter().enumerate() {
                run_bf16_linear_offs(
                    c,
                    &Bf16LinearArgs {
                        w: &raw const (*ctrl).down.w,
                        x: &raw const (*w).msg_cat,
                        x_off: s * cat_bytes,
                        y: &raw const (*w).msg_g,
                        y_off: s * g_bytes,
                        shape: LinShape {
                            m: args.rows,
                            n: (*ctrl).down.n,
                            k: (*ctrl).down.k,
                            ldy: (*ctrl).down.n,
                            round: 1,
                            is_prefill: args.is_prefill,
                        },
                    },
                );
            }
        }

        if args.is_prefill != 0 && args.rows >= MSG_GATE_MM_MIN_ROWS {
            gpu_select_kernel(c, (*k_tbl).msg_gate_apply_3_mm);
            gpu_bind_buffer(c, 0, args.h, 0);
            gpu_bind_buffer(c, 1, args.m, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).msg_g, 0);
            gpu_bind_buffer(c, 3, &raw const (*cq).forget_w, 0);
            gpu_bind_buffer(c, 4, &raw const (*cq).gain_w, 0);
            gpu_bind_buffer(c, 5, &raw const (*ck).forget_w, 0);
            gpu_bind_buffer(c, 6, &raw const (*ck).gain_w, 0);
            gpu_bind_buffer(c, 7, &raw const (*cv).forget_w, 0);
            gpu_bind_buffer(c, 8, &raw const (*cv).gain_w, 0);
            gpu_bind_buffer(c, 9, &raw const (*w).msg_gated, 0);
            copy_param(c, 10, &p);
            gpu_run_kernel(
                c,
                (INK2_DIM as u32).div_ceil(MM_TILE_N as u32),
                (args.rows as u32).div_ceil(MM_TILE_M as u32),
                MSG_STREAM_GRID,
                MM_THREADS,
                1,
                1,
            );
        } else {
            gpu_select_kernel(c, (*k_tbl).msg_gate_apply_3);
            gpu_bind_buffer(c, 0, args.h, 0);
            gpu_bind_buffer(c, 1, args.m, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).msg_g, 0);
            gpu_bind_buffer(c, 3, &raw const (*cq).forget_w, 0);
            gpu_bind_buffer(c, 4, &raw const (*cq).gain_w, 0);
            gpu_bind_buffer(c, 5, &raw const (*ck).forget_w, 0);
            gpu_bind_buffer(c, 6, &raw const (*ck).gain_w, 0);
            gpu_bind_buffer(c, 7, &raw const (*cv).forget_w, 0);
            gpu_bind_buffer(c, 8, &raw const (*cv).gain_w, 0);
            gpu_bind_buffer(c, 9, &raw const (*w).msg_gated, 0);
            copy_param(c, 10, &p);
            gpu_run_kernel(
                c,
                (INK2_DIM as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32),
                (args.rows as u32).div_ceil(MOE_MV_MAX_M as u32),
                MSG_STREAM_GRID,
                ROW_THREADS,
                1,
                1,
            );
        }

        let mg_bytes = (args.rows as usize) * (INK2_DIM as usize) * size_of::<f32>();
        let np = NormParam {
            dim: INK2_DIM as u32,
            round: 1,
            eps: RMS_EPS,
        };
        gpu_select_kernel(c, (*k_tbl).rmsnorm_3);
        gpu_bind_buffer(c, 0, &raw const (*w).msg_gated, 0);
        gpu_bind_buffer(c, 1, args.norm_w[0], 0);
        gpu_bind_buffer(c, 2, &raw const (*w).q_in, 0);
        gpu_bind_buffer(c, 3, &raw const (*w).msg_gated, mg_bytes);
        gpu_bind_buffer(c, 4, args.norm_w[1], 0);
        gpu_bind_buffer(c, 5, &raw const (*w).k_in, 0);
        gpu_bind_buffer(c, 6, &raw const (*w).msg_gated, 2 * mg_bytes);
        gpu_bind_buffer(c, 7, args.norm_w[2], 0);
        gpu_bind_buffer(c, 8, &raw const (*w).v_in, 0);
        copy_param(c, 9, &np);
        gpu_run_kernel(c, args.rows as u32, MSG_STREAM_GRID, 1, ROW_THREADS, 1, 1);
    }
}

/// Computes the byte offset inside `work.sconv_tgt` for `(visit, ring_kind)`.
#[inline]
fn sconv_target_offset(visit: c_int, ring_kind: c_int) -> usize {
    ((visit as usize) * (SCONV_RINGS_PER_LAYER as usize) + (ring_kind as usize))
        * (INK2_MAX_BATCH_ROWS as usize)
        * size_of::<SconvTarget>()
}

/// Dispatches `sconv_ring_save` when `rows` exceeds the in-place ring capacity.
unsafe fn save_sconv_ring_if_needed(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    state: *const Ink2State,
    roff: usize,
    p: &SconvParam,
    gx: u32,
    rows: c_int,
) {
    if rows <= SCONV_INPLACE_MAX_ROWS {
        return;
    }
    let keep = rows.min(INK2_SCONV_RING) as u32;
    // SAFETY: Caller owns active command buffer `c`, input `x`, and state ring buffer.
    unsafe {
        gpu_select_kernel(c, (*global()).kernels.sconv_ring_save);
        gpu_bind_buffer(c, 0, x, 0);
        gpu_bind_buffer(c, 1, &raw const (*state).conv_ring, roff);
        copy_param(c, 2, p);
        gpu_run_kernel(c, gx, keep, 1, SCONV_THREADS, 1, 1);
    }
}

/// Dispatches post-attention static short convolution fused with residual add
/// (`is_boundary == 0`) or block boundary copy (`is_boundary != 0`).
pub(super) unsafe fn run_sconv_static_post(c: *mut GpuCommandBuffer, args: &SconvPostArgs) {
    // SAFETY: Caller supplies live buffers and sequence state.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let ring = args.ring;
        let p = SconvParam {
            rows: ring.rows as u32,
            dim: INK2_DIM as u32,
            ring_rows: INK2_SCONV_RING as u32,
            pos0: ring.pos0 as u32,
            round: args.is_boundary as u32,
        };
        let gx = (INK2_DIM as u32).div_ceil(SCONV_THREADS);
        if ring.batched != 0 {
            let tgt_off = sconv_target_offset(ring.visit, ring.kind);
            gpu_select_kernel(c, (*k_tbl).sconv_static_post_batched);
            gpu_bind_buffer(c, 0, args.x, 0);
            gpu_bind_buffer(c, 1, &raw const (*pass_local()).work.sconv_tgt, tgt_off);
            gpu_bind_buffer(c, 2, args.w, 0);
            gpu_bind_buffer(c, 3, args.cur, 0);
            gpu_bind_buffer(c, 4, args.out, 0);
            gpu_bind_buffer(c, 5, args.blk, args.blk_off);
            copy_param(c, 6, &p);
            gpu_run_kernel(c, gx, ring.rows as u32, 1, SCONV_THREADS, 1, 1);
            return;
        }
        let roff = conv_ring_off(ring.visit, ring.sub_off);
        gpu_select_kernel(c, (*k_tbl).sconv_static_post);
        gpu_bind_buffer(c, 0, args.x, 0);
        gpu_bind_buffer(c, 1, &raw const (*ring.state).conv_ring, roff);
        gpu_bind_buffer(c, 2, args.w, 0);
        gpu_bind_buffer(c, 3, args.cur, 0);
        gpu_bind_buffer(c, 4, args.out, 0);
        gpu_bind_buffer(c, 5, args.blk, args.blk_off);
        copy_param(c, 6, &p);
        gpu_run_kernel(c, gx, ring.rows as u32, 1, SCONV_THREADS, 1, 1);
        save_sconv_ring_if_needed(c, args.x, ring.state, roff, &p, gx, ring.rows);
    }
}

/// Dispatches fused post-MLP static short convolution and BF16-rounded residual
/// add for contiguous passes, updating the ring in place when `rows <= 16`.
pub(super) unsafe fn run_sconv_static_add(c: *mut GpuCommandBuffer, args: &SconvAddArgs) {
    // SAFETY: Caller supplies live buffers and sequence state.
    unsafe {
        let p = SconvParam {
            rows: args.rows as u32,
            dim: INK2_DIM as u32,
            ring_rows: INK2_SCONV_RING as u32,
            pos0: args.pos0 as u32,
            round: 1,
        };
        let gx = (INK2_DIM as u32).div_ceil(SCONV_THREADS);
        let roff = conv_ring_off(args.visit, CONV_MLP_OFF);
        gpu_select_kernel(c, (*global()).kernels.sconv_static_add);
        gpu_bind_buffer(c, 0, args.x, 0);
        gpu_bind_buffer(c, 1, &raw const (*args.state).conv_ring, roff);
        gpu_bind_buffer(c, 2, args.w, 0);
        gpu_bind_buffer(c, 3, args.residual, 0);
        gpu_bind_buffer(c, 4, args.out, 0);
        copy_param(c, 5, &p);
        gpu_run_kernel(c, gx, args.rows as u32, 1, SCONV_THREADS, 1, 1);
        save_sconv_ring_if_needed(c, args.x, args.state, roff, &p, gx, args.rows);
    }
}

/// Dispatches one loop message gate `(h, m) -> out` (FP32) using `args.ctrl`.
pub(super) unsafe fn run_msg_gate(c: *mut GpuCommandBuffer, args: &MsgGateArgs) {
    // SAFETY: Caller supplies live buffers and a valid `MsgController`.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let w = &raw const (*pass_local()).work;
        let ctrl = args.ctrl;
        let p = MsgGateParam {
            rows: args.rows as u32,
            dim: INK2_DIM as u32,
            rank: INK2_GATE_RANK as u32,
            eps: RMS_EPS,
        };
        gpu_select_kernel(c, (*k_tbl).msg_cat_norm);
        gpu_bind_buffer(c, 0, args.h, args.h_off);
        gpu_bind_buffer(c, 1, args.m, args.m_off);
        gpu_bind_buffer(c, 2, &raw const (*w).msg_cat, 0);
        copy_param(c, 3, &p);
        gpu_run_kernel(c, args.rows as u32, 1, 1, ROW_THREADS, 1, 1);

        run_bf16_linear(
            c,
            &raw const (*ctrl).down.w,
            &raw const (*w).msg_cat,
            &raw const (*w).msg_g,
            LinShape {
                m: args.rows,
                n: (*ctrl).down.n,
                k: (*ctrl).down.k,
                ldy: (*ctrl).down.n,
                round: 1,
                is_prefill: args.is_prefill,
            },
        );

        if args.is_prefill != 0 && args.rows >= MSG_GATE_MM_MIN_ROWS {
            gpu_select_kernel(c, (*k_tbl).msg_gate_apply_mm);
            gpu_bind_buffer(c, 0, args.h, args.h_off);
            gpu_bind_buffer(c, 1, args.m, args.m_off);
            gpu_bind_buffer(c, 2, &raw const (*w).msg_g, 0);
            gpu_bind_buffer(c, 3, &raw const (*ctrl).forget_w, 0);
            gpu_bind_buffer(c, 4, &raw const (*ctrl).gain_w, 0);
            gpu_bind_buffer(c, 5, args.out, 0);
            copy_param(c, 6, &p);
            gpu_run_kernel(
                c,
                (INK2_DIM as u32).div_ceil(MM_TILE_N as u32),
                (args.rows as u32).div_ceil(MM_TILE_M as u32),
                1,
                MM_THREADS,
                1,
                1,
            );
        } else {
            gpu_select_kernel(c, (*k_tbl).msg_gate_apply);
            gpu_bind_buffer(c, 0, args.h, args.h_off);
            gpu_bind_buffer(c, 1, args.m, args.m_off);
            gpu_bind_buffer(c, 2, &raw const (*w).msg_g, 0);
            gpu_bind_buffer(c, 3, &raw const (*ctrl).forget_w, 0);
            gpu_bind_buffer(c, 4, &raw const (*ctrl).gain_w, 0);
            gpu_bind_buffer(c, 5, args.out, 0);
            copy_param(c, 6, &p);
            gpu_run_kernel(
                c,
                (INK2_DIM as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32),
                (args.rows as u32).div_ceil(MOE_MV_MAX_M as u32),
                1,
                ROW_THREADS,
                1,
                1,
            );
        }
    }
}

/// Dispatches a float buffer copy of `count` floats on the GPU.
pub(super) unsafe fn run_copy(
    c: *mut GpuCommandBuffer,
    src: *const Buf,
    src_off: usize,
    dst: *const Buf,
    dst_off: usize,
    count: u32,
) {
    // SAFETY: Caller supplies live buffers and valid byte offsets for `count` floats.
    unsafe {
        gpu_select_kernel(c, (*global()).kernels.copy);
        gpu_bind_buffer(c, 0, src, src_off);
        gpu_bind_buffer(c, 1, dst, dst_off);
        copy_param(c, 2, &count);
        gpu_run_kernel(c, count.div_ceil(ELEM_THREADS), 1, 1, ELEM_THREADS, 1, 1);
    }
}

/// Dispatches static short convolution and updates the ring buffer.
pub(super) unsafe fn run_sconv_static(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    w: *const Buf,
    y: *const Buf,
    dim: c_int,
    ring: &SconvRingRef,
) {
    // SAFETY: Caller supplies live buffers and valid ring metadata.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let p = SconvParam {
            rows: ring.rows as u32,
            dim: dim as u32,
            ring_rows: INK2_SCONV_RING as u32,
            pos0: ring.pos0 as u32,
            round: 1,
        };
        let gx = (dim as u32).div_ceil(SCONV_THREADS);
        if ring.batched != 0 {
            let tgt_off = sconv_target_offset(ring.visit, ring.kind);
            gpu_select_kernel(c, (*k_tbl).sconv_static_batched);
            gpu_bind_buffer(c, 0, x, 0);
            gpu_bind_buffer(c, 1, &raw const (*pass_local()).work.sconv_tgt, tgt_off);
            gpu_bind_buffer(c, 2, w, 0);
            gpu_bind_buffer(c, 3, y, 0);
            copy_param(c, 4, &p);
            gpu_run_kernel(c, gx, ring.rows as u32, 1, SCONV_THREADS, 1, 1);
            return;
        }
        let roff = conv_ring_off(ring.visit, ring.sub_off);
        gpu_select_kernel(c, (*k_tbl).sconv_static);
        gpu_bind_buffer(c, 0, x, 0);
        gpu_bind_buffer(c, 1, &raw const (*ring.state).conv_ring, roff);
        gpu_bind_buffer(c, 2, w, 0);
        gpu_bind_buffer(c, 3, y, 0);
        copy_param(c, 4, &p);
        gpu_run_kernel(c, gx, ring.rows as u32, 1, SCONV_THREADS, 1, 1);
        save_sconv_ring_if_needed(c, x, ring.state, roff, &p, gx, ring.rows);
    }
}

/// Dispatches dynamic short convolution (global layers' K and V) and updates
/// the ring buffer.
pub(super) unsafe fn run_sconv_dynamic(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    static_w: *const Buf,
    dyn_w: *const Buf,
    y: *const Buf,
    ring: &SconvRingRef,
) {
    // SAFETY: Caller supplies live buffers and valid ring metadata.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let p = SconvParam {
            rows: ring.rows as u32,
            dim: INK2_KV_DIM as u32,
            ring_rows: INK2_SCONV_RING as u32,
            pos0: ring.pos0 as u32,
            round: 1,
        };
        let gx = (INK2_KV_DIM as u32).div_ceil(SCONV_THREADS);
        if ring.batched != 0 {
            let tgt_off = sconv_target_offset(ring.visit, ring.kind);
            gpu_select_kernel(c, (*k_tbl).sconv_dynamic_batched);
            gpu_bind_buffer(c, 0, x, 0);
            gpu_bind_buffer(c, 1, &raw const (*pass_local()).work.sconv_tgt, tgt_off);
            gpu_bind_buffer(c, 2, static_w, 0);
            gpu_bind_buffer(c, 3, dyn_w, 0);
            gpu_bind_buffer(c, 4, y, 0);
            copy_param(c, 5, &p);
            gpu_run_kernel(c, gx, ring.rows as u32, 1, SCONV_THREADS, 1, 1);
            return;
        }
        let roff = conv_ring_off(ring.visit, ring.sub_off);
        gpu_select_kernel(c, (*k_tbl).sconv_dynamic);
        gpu_bind_buffer(c, 0, x, 0);
        gpu_bind_buffer(c, 1, &raw const (*ring.state).conv_ring, roff);
        gpu_bind_buffer(c, 2, static_w, 0);
        gpu_bind_buffer(c, 3, dyn_w, 0);
        gpu_bind_buffer(c, 4, y, 0);
        copy_param(c, 5, &p);
        gpu_run_kernel(c, gx, ring.rows as u32, 1, SCONV_THREADS, 1, 1);
        save_sconv_ring_if_needed(c, x, ring.state, roff, &p, gx, ring.rows);
    }
}

/// Dispatches `moe_combine` from `work.y_pair` into `work.cur2`.
unsafe fn encode_moe_combine(c: *mut GpuCommandBuffer, rows: c_int) {
    // SAFETY: Caller supplies live command buffer and allocated workspace.
    unsafe {
        let w = &raw const (*pass_local()).work;
        let mcp = MoeCombineParam {
            rows: rows as u32,
            dim: INK2_DIM as u32,
            topk: INK2_TOPK as u32,
        };
        gpu_select_kernel(c, (*global()).kernels.moe_combine);
        gpu_bind_buffer(c, 0, &raw const (*w).y_pair, 0);
        gpu_bind_buffer(c, 1, &raw const (*w).tp, 0);
        gpu_bind_buffer(c, 2, &raw const (*w).cur2, 0);
        copy_param(c, 3, &mcp);
        gpu_run_kernel(
            c,
            (INK2_DIM as u32).div_ceil(SCONV_THREADS),
            rows as u32,
            1,
            SCONV_THREADS,
            1,
            1,
        );
    }
}

/// Encodes routed MoE expert kernels given host-populated tile metadata and an
/// `expert_table` of per-expert device addresses.
pub(super) unsafe fn encode_moe_experts(c: *mut GpuCommandBuffer, args: &MoeExpertArgs) {
    // SAFETY: Caller guarantees tile metadata and expert addresses are ready.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let w = &raw const (*pass_local()).work;
        let pl = args.pl;
        let npairs = args.rows * INK2_TOPK;
        if args.run_mm != 0 {
            let dim4 = (INK2_DIM as u32) / VEC4_WIDTH;
            gpu_select_kernel(c, (*k_tbl).moe_gather_f16);
            gpu_bind_buffer(c, 0, &raw const (*w).q_in, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).ptok, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).x_bf16, 0);
            copy_param(c, 3, &dim4);
            gpu_run_kernel(
                c,
                dim4.div_ceil(COMBINE_THREADS),
                npairs as u32,
                1,
                COMBINE_THREADS,
                1,
                1,
            );
        }
        let mp13 = MoeParam {
            n: INK2_W13_ROWS as u32,
            k: INK2_DIM as u32,
            npairs: npairs as u32,
            ntiles: args.ntiles as u32,
            gate_cap: GATE_SOFTCAP,
            up_cap: UP_SOFTCAP,
        };
        let mp2 = MoeParam {
            n: INK2_DIM as u32,
            k: INK2_INTER as u32,
            npairs: npairs as u32,
            ntiles: args.ntiles as u32,
            gate_cap: GATE_SOFTCAP,
            up_cap: UP_SOFTCAP,
        };
        let gx13_mv = (INK2_W13_ROWS as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32);
        let gx13_mm = (INK2_W13_ROWS as u32).div_ceil(MOE_MM_TILE as u32);
        let gx2_mv = (INK2_DIM as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32);
        let gx2_mm = (INK2_DIM as u32).div_ceil(MOE_MM_TILE as u32);

        if (*pl).is_nvfp4 != 0 {
            if args.run_mv != 0 {
                gpu_select_kernel(c, (*k_tbl).nv_up_mv);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*pl).f13, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).q_in, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).ptok, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 5, &raw const (*w).h_bf16, 0);
                copy_param(c, 6, &mp13);
                gpu_run_kernel(c, gx13_mv, args.ntiles as u32, 1, MV_THREADS, 1, 1);
            }
            if args.run_mm != 0 {
                gpu_select_kernel(c, (*k_tbl).nv_up_mm_f16);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*pl).f13, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).x_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).h_bf16, 0);
                copy_param(c, 5, &mp13);
                gpu_run_kernel(c, gx13_mm, args.ntiles as u32, 1, MM_THREADS, 1, 1);
            }
            if args.run_mv != 0 {
                gpu_select_kernel(c, (*k_tbl).nv_dn_mv);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*pl).f2, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).h_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).pw, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 5, &raw const (*w).y_pair, 0);
                copy_param(c, 6, &mp2);
                gpu_run_kernel(c, gx2_mv, args.ntiles as u32, 1, MV_THREADS, 1, 1);
            }
            if args.run_mm != 0 {
                gpu_select_kernel(c, (*k_tbl).nv_dn_mm_f16);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*pl).f2, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).h_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).pw, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 5, &raw const (*w).y_pair, 0);
                copy_param(c, 6, &mp2);
                gpu_run_kernel(c, gx2_mm, args.ntiles as u32, 1, MM_THREADS, 1, 1);
            }
        } else {
            if args.run_mv != 0 {
                gpu_select_kernel(c, (*k_tbl).mx_up_mv);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*w).q_in, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).ptok, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).h_bf16, 0);
                copy_param(c, 5, &mp13);
                gpu_run_kernel(c, gx13_mv, args.ntiles as u32, 1, MV_THREADS, 1, 1);
            }
            if args.run_mm != 0 {
                gpu_select_kernel(c, (*k_tbl).mx_up_mm_f16);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*w).x_bf16, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).h_bf16, 0);
                copy_param(c, 4, &mp13);
                gpu_run_kernel(c, gx13_mm, args.ntiles as u32, 1, MM_THREADS, 1, 1);
            }
            if args.run_mv != 0 {
                gpu_select_kernel(c, (*k_tbl).mx_dn_mv);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*w).h_bf16, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).pw, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).y_pair, 0);
                copy_param(c, 5, &mp2);
                gpu_run_kernel(c, gx2_mv, args.ntiles as u32, 1, MV_THREADS, 1, 1);
            }
            if args.run_mm != 0 {
                gpu_select_kernel(c, (*k_tbl).mx_dn_mm_f16);
                gpu_bind_buffer(c, 0, args.expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*w).h_bf16, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).pw, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).tiles, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).y_pair, 0);
                copy_param(c, 5, &mp2);
                gpu_run_kernel(c, gx2_mm, args.ntiles as u32, 1, MM_THREADS, 1, 1);
            }
        }

        if args.run_combine != 0 {
            encode_moe_combine(c, args.rows);
        }
    }
}

/// Encodes GPU-grouped routed MoE experts using compacted tile arrays and
/// indirect dispatch arguments written by `ink2_moe_group_indirect`.
pub(super) unsafe fn encode_moe_experts_indirect(
    c: *mut GpuCommandBuffer,
    pl: *const PhysLayer,
    expert_table: *const Buf,
    rows: c_int,
    run_combine: c_int,
) {
    // SAFETY: Caller guarantees indirect dispatch buffer and expert table are ready.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let w = &raw const (*pass_local()).work;
        let npairs = rows * INK2_TOPK;
        let maybe_mm = rows > MOE_MV_MAX_M;
        if maybe_mm {
            let dim4 = (INK2_DIM as u32) / VEC4_WIDTH;
            gpu_select_kernel(c, (*k_tbl).moe_gather_f16);
            gpu_bind_buffer(c, 0, &raw const (*w).q_in, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).ptok, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).x_bf16, 0);
            copy_param(c, 3, &dim4);
            gpu_run_kernel_indirect(
                c,
                &raw const (*w).moe_indirect,
                MOE_IND_OFF_GATHER,
                COMBINE_THREADS,
                1,
                1,
            );
        }
        let mp13 = MoeParam {
            n: INK2_W13_ROWS as u32,
            k: INK2_DIM as u32,
            npairs: npairs as u32,
            ntiles: 0,
            gate_cap: GATE_SOFTCAP,
            up_cap: UP_SOFTCAP,
        };
        let mp2 = MoeParam {
            n: INK2_DIM as u32,
            k: INK2_INTER as u32,
            npairs: npairs as u32,
            ntiles: 0,
            gate_cap: GATE_SOFTCAP,
            up_cap: UP_SOFTCAP,
        };

        if (*pl).is_nvfp4 != 0 {
            gpu_select_kernel(c, (*k_tbl).nv_up_mv);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*pl).f13, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).q_in, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).ptok, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).tiles, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).h_bf16, 0);
            copy_param(c, 6, &mp13);
            gpu_run_kernel_indirect(
                c,
                &raw const (*w).moe_indirect,
                MOE_IND_OFF_UP_MV,
                MV_THREADS,
                1,
                1,
            );
            if maybe_mm {
                gpu_select_kernel(c, (*k_tbl).nv_up_mm_f16);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*pl).f13, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).x_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).mm_tiles, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).h_bf16, 0);
                copy_param(c, 5, &mp13);
                gpu_run_kernel_indirect(
                    c,
                    &raw const (*w).moe_indirect,
                    MOE_IND_OFF_UP_MM,
                    MM_THREADS,
                    1,
                    1,
                );
            }
            gpu_select_kernel(c, (*k_tbl).nv_dn_mv);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*pl).f2, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).h_bf16, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).pw, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).tiles, 0);
            gpu_bind_buffer(c, 5, &raw const (*w).y_pair, 0);
            copy_param(c, 6, &mp2);
            gpu_run_kernel_indirect(
                c,
                &raw const (*w).moe_indirect,
                MOE_IND_OFF_DN_MV,
                MV_THREADS,
                1,
                1,
            );
            if maybe_mm {
                gpu_select_kernel(c, (*k_tbl).nv_dn_mm_f16);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*pl).f2, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).h_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).pw, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).mm_tiles, 0);
                gpu_bind_buffer(c, 5, &raw const (*w).y_pair, 0);
                copy_param(c, 6, &mp2);
                gpu_run_kernel_indirect(
                    c,
                    &raw const (*w).moe_indirect,
                    MOE_IND_OFF_DN_MM,
                    MM_THREADS,
                    1,
                    1,
                );
            }
        } else {
            gpu_select_kernel(c, (*k_tbl).mx_up_mv);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).q_in, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).ptok, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).tiles, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).h_bf16, 0);
            copy_param(c, 5, &mp13);
            gpu_run_kernel_indirect(
                c,
                &raw const (*w).moe_indirect,
                MOE_IND_OFF_UP_MV,
                MV_THREADS,
                1,
                1,
            );
            if maybe_mm {
                gpu_select_kernel(c, (*k_tbl).mx_up_mm_f16);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*w).x_bf16, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).mm_tiles, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).h_bf16, 0);
                copy_param(c, 4, &mp13);
                gpu_run_kernel_indirect(
                    c,
                    &raw const (*w).moe_indirect,
                    MOE_IND_OFF_UP_MM,
                    MM_THREADS,
                    1,
                    1,
                );
            }
            gpu_select_kernel(c, (*k_tbl).mx_dn_mv);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).h_bf16, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).pw, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).tiles, 0);
            gpu_bind_buffer(c, 4, &raw const (*w).y_pair, 0);
            copy_param(c, 5, &mp2);
            gpu_run_kernel_indirect(
                c,
                &raw const (*w).moe_indirect,
                MOE_IND_OFF_DN_MV,
                MV_THREADS,
                1,
                1,
            );
            if maybe_mm {
                gpu_select_kernel(c, (*k_tbl).mx_dn_mm_f16);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*w).h_bf16, 0);
                gpu_bind_buffer(c, 2, &raw const (*w).pw, 0);
                gpu_bind_buffer(c, 3, &raw const (*w).mm_tiles, 0);
                gpu_bind_buffer(c, 4, &raw const (*w).y_pair, 0);
                copy_param(c, 5, &mp2);
                gpu_run_kernel_indirect(
                    c,
                    &raw const (*w).moe_indirect,
                    MOE_IND_OFF_DN_MM,
                    MM_THREADS,
                    1,
                    1,
                );
            }
        }

        if run_combine != 0 {
            encode_moe_combine(c, rows);
        }
    }
}

/// Encodes `m = 1` resident MoE experts with fused down projection, combine,
/// post-MLP static short convolution, and residual add.
pub(super) unsafe fn encode_moe_m1_fused(
    c: *mut GpuCommandBuffer,
    pl: *const PhysLayer,
    expert_table: *const Buf,
    s: *const Ink2State,
    visit: c_int,
    pos0: c_int,
    route_ids_off: usize,
) {
    // SAFETY: Caller supplies live buffers, sequence state, and route ID offset.
    unsafe {
        let k_tbl = &raw const (*global()).kernels;
        let w = &raw const (*pass_local()).work;
        let mp13 = MoeParam {
            n: INK2_W13_ROWS as u32,
            k: INK2_DIM as u32,
            npairs: INK2_TOPK as u32,
            ntiles: INK2_TOPK as u32,
            gate_cap: GATE_SOFTCAP,
            up_cap: UP_SOFTCAP,
        };
        let dp = MoeDownM1Param {
            n: INK2_DIM as u32,
            k: INK2_INTER as u32,
            pos: pos0 as u32,
            ring_rows: INK2_SCONV_RING as u32,
        };
        let gx13_mv = (INK2_W13_ROWS as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32);
        let gx_dn = (INK2_DIM as u32).div_ceil(MOE_MV_DOWN_M1_ROWS);
        let ring_off = conv_ring_off(visit, CONV_MLP_OFF);
        if (*pl).is_nvfp4 != 0 {
            gpu_select_kernel(c, (*k_tbl).nv_up_m1);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*pl).f13, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).q_in, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).route_ids, route_ids_off);
            gpu_bind_buffer(c, 4, &raw const (*w).h_bf16, 0);
            copy_param(c, 5, &mp13);
            gpu_run_kernel(c, gx13_mv, INK2_TOPK as u32, 1, MV_THREADS, 1, 1);

            gpu_select_kernel(c, (*k_tbl).nv_dn_comb_m1);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*pl).f2, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).h_bf16, 0);
            gpu_bind_buffer(c, 3, &raw const (*w).route_ids, route_ids_off);
            gpu_bind_buffer(c, 4, &raw const (*w).route_w, 0);
            gpu_bind_buffer(c, 5, &raw const (*s).conv_ring, ring_off);
            gpu_bind_buffer(c, 6, &raw const (*pl).mlp_sconv_w, 0);
            gpu_bind_buffer(c, 7, &raw const (*w).residual, 0);
            gpu_bind_buffer(c, 8, &raw const (*w).cur, 0);
            copy_param(c, 9, &dp);
            gpu_run_kernel(c, gx_dn, 1, 1, MV_THREADS, 1, 1);
        } else {
            gpu_select_kernel(c, (*k_tbl).mx_up_m1);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).q_in, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).route_ids, route_ids_off);
            gpu_bind_buffer(c, 3, &raw const (*w).h_bf16, 0);
            copy_param(c, 4, &mp13);
            gpu_run_kernel(c, gx13_mv, INK2_TOPK as u32, 1, MV_THREADS, 1, 1);

            gpu_select_kernel(c, (*k_tbl).mx_dn_comb_m1);
            gpu_bind_buffer(c, 0, expert_table, 0);
            gpu_bind_buffer(c, 1, &raw const (*w).h_bf16, 0);
            gpu_bind_buffer(c, 2, &raw const (*w).route_ids, route_ids_off);
            gpu_bind_buffer(c, 3, &raw const (*w).route_w, 0);
            gpu_bind_buffer(c, 4, &raw const (*s).conv_ring, ring_off);
            gpu_bind_buffer(c, 5, &raw const (*pl).mlp_sconv_w, 0);
            gpu_bind_buffer(c, 6, &raw const (*w).residual, 0);
            gpu_bind_buffer(c, 7, &raw const (*w).cur, 0);
            copy_param(c, 8, &dp);
            gpu_run_kernel(c, gx_dn, 1, 1, MV_THREADS, 1, 1);
        }
    }
}
