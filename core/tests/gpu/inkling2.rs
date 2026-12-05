//! GPU kernel integration tests for `core/kernels/inkling2.metal` and shared `mm_bf16`.

use core::ffi::{CStr, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::slice;

use eremite_core::base::monotonic_seconds;
use eremite_core::engine::kv_pages::{
    KvPageLayout, KvPageTable, kv_page_backend_gpu, kv_page_layout_init, kv_page_table_fork,
    kv_page_table_free, kv_page_table_init, kv_page_table_prepare_write,
};
use eremite_core::engine::state_growth::StateGrowthPolicy;
use eremite_core::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit,
    gpu_commit_residency, gpu_copy_bytes, gpu_declare_read, gpu_find_kernel, gpu_free, gpu_new,
    gpu_return_freed_memory, gpu_run_kernel, gpu_select_kernel, gpu_set_resident, gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{Memory, MemorySlot, memory_free, memory_new, memory_shared};
use eremite_core::model::inkling2::{
    INK2_D_REL, INK2_EXPERTS, INK2_FP8_KV_ROW_BYTES, INK2_FP8_KV_SCALES_OFF, INK2_GQA,
    INK2_HEAD_DIM, INK2_HEADS, INK2_KV_DIM, INK2_KV_HEADS, INK2_MXFP8_BLOCK, INK2_NVFP4_BLOCK,
    INK2_Q_DIM, INK2_REL_EXTENT, INK2_SCONV_K, INK2_TOPK, INK2_WINDOW,
};

/// Number of query attention heads.
const HEADS: u32 = INK2_HEADS as u32;
/// Number of key/value attention heads.
const KV_HEADS: u32 = INK2_KV_HEADS as u32;
/// Grouped-query attention repeat factor (`HEADS / KV_HEADS`).
const GQA: u32 = INK2_GQA as u32;
/// Channel width per attention head.
const HEAD_DIM: u32 = INK2_HEAD_DIM as u32;
/// Total query projection width (`HEADS * HEAD_DIM`).
const Q_DIM: u32 = INK2_Q_DIM as u32;
/// Total key/value projection width (`KV_HEADS * HEAD_DIM`).
const KV_DIM: u32 = INK2_KV_DIM as u32;
/// Relative position feature width per head.
const D_REL: u32 = INK2_D_REL as u32;
/// Maximum relative distance table extent.
const REL_EXTENT: u32 = INK2_REL_EXTENT as u32;
/// Sliding-window attention span in tokens.
const WINDOW: u32 = INK2_WINDOW as u32;
/// Short-convolution kernel width.
const SCONV_K: u32 = INK2_SCONV_K as u32;
/// Total routed experts per layer.
const EXPERTS: u32 = INK2_EXPERTS as u32;
/// Routed experts selected per token row.
const TOPK: u32 = INK2_TOPK as u32;
/// Quantization block size for NVFP4 expert weights.
const NVFP4_BLOCK: u32 = INK2_NVFP4_BLOCK as u32;
/// Quantization block size for MXFP8 expert weights.
const MXFP8_BLOCK: u32 = INK2_MXFP8_BLOCK as u32;

/// Query head count as `usize`.
const HEADS_US: usize = HEADS as usize;
/// Key/value head count as `usize`.
const KV_HEADS_US: usize = KV_HEADS as usize;
/// Grouped-query repeat factor as `usize`.
const GQA_US: usize = GQA as usize;
/// Channel width per head as `usize`.
const HEAD_DIM_US: usize = HEAD_DIM as usize;
/// Total query width as `usize`.
const Q_DIM_US: usize = Q_DIM as usize;
/// Total key/value width as `usize`.
const KV_DIM_US: usize = KV_DIM as usize;
/// Relative bias feature width per head as `usize`.
const D_REL_US: usize = D_REL as usize;
/// Maximum relative distance extent as `usize`.
const REL_EXTENT_US: usize = REL_EXTENT as usize;
/// Sliding-window attention span as `usize`.
const WINDOW_US: usize = WINDOW as usize;
/// Short-convolution width as `usize`.
const SCONV_K_US: usize = SCONV_K as usize;
/// Total routed experts as `usize`.
const EXPERTS_US: usize = EXPERTS as usize;
/// Selected top-k experts per row as `usize`.
const TOPK_US: usize = TOPK as usize;
/// NVFP4 block size as `usize`.
const NVFP4_BLOCK_US: usize = NVFP4_BLOCK as usize;
/// MXFP8 block size as `usize`.
const MXFP8_BLOCK_US: usize = MXFP8_BLOCK as usize;

/// Threads per threadgroup for row-wise normalization and staging kernels.
const ROW_THREADS: u32 = 256;
/// Threads per threadgroup for Q/K/V/R preparation kernels.
const QKVR_THREADS: u32 = 128;
/// Total head slices dispatched per row in `ink2_qkvr_prep`.
const QKVR_HEADS: u32 = HEADS + 2 * KV_HEADS + HEADS;
/// Threads per threadgroup for FlashDecoding partial attention kernels.
const DECODE_THREADS: u32 = 128;
/// Threads per threadgroup for FlashDecoding combine kernels.
const COMBINE_THREADS: u32 = 32;
/// Threads per threadgroup for prefill tiled attention kernels.
const PREFILL_THREADS: u32 = 128;
/// Query rows handled per prefill attention threadgroup.
const PREFILL_Q_GROUP: u32 = 64;
/// Row-stride padding multiple for head-major Q buffers.
const Q_PAD: u32 = 64;
/// Threads per threadgroup for matrix-vector MoE kernels.
const MV_THREADS: u32 = 256;
/// Output rows handled per matrix-vector threadgroup.
const MV_ROWS_PER_TG: u32 = 32;
/// Threads per threadgroup for tiled matrix-matrix kernels.
const MM_THREADS: u32 = 128;
/// Square tile extent for MoE and message-gate matrix-matrix kernels.
const MM_TILE: u32 = 64;
/// Output column tile width of `mm_bf16`.
const MM_BF16_TILE_N: u32 = 64;
/// Maximum pairs packed into one prefill MoE matrix-matrix tile.
const MM_GROUP_MAX: u32 = 64;
/// Floats per FlashDecoding partial entry (`head_dim + max + sum`).
const PART_FLOATS: usize = 130;
/// Threads per threadgroup for elementwise kernels.
const ELEM_THREADS: u32 = 256;
/// Threads per threadgroup for routing and MoE grouping kernels.
const ROUTE_THREADS: u32 = 128;
/// Four-lane vector width for MoE gather kernels.
const VEC4_WIDTH: u32 = 4;
/// Bitmask extracting the low 4-bit E2M1 nibble.
const E2M1_MASK: u8 = 0x0f;
/// Bit shift extracting the high 4-bit E2M1 nibble.
const E2M1_SHIFT: u32 = 4;
/// IEEE-754 binary32 exponent bias used by UE8M0 scales.
const F32_EXP_BIAS: i32 = 127;
/// Bit shift of the IEEE-754 binary32 exponent field.
const F32_EXP_SHIFT: u32 = 23;
/// Bitmask retaining the top 16 BF16 bits inside a binary32 word.
const BF16_ROUND_MASK: u32 = 0xffff_0000;
/// Rounding tie constant for FP32-to-BF16 round-to-nearest-even conversion.
const BF16_HALF: u32 = 0x7fff;
/// Bit shift separating BF16 bits from a binary32 word.
const BF16_SHIFT: u32 = 16;
/// Quiet BF16 NaN sentinel bit pattern.
const BF16_QNAN: u16 = 0x7fc0;
/// Quiet IEEE-754 binary16 NaN sentinel bit pattern.
const FP16_QNAN: u16 = 0x7e00;

/// RMSNorm epsilon from `config.json`.
const RMS_EPS: f32 = 1e-6;
/// L2 clip epsilon preventing division by zero.
const CLIP_EPS: f32 = 1e-6;
/// Q/K per-head L2 clip threshold (`16 * sqrt(2)`).
const QK_CLIP: f32 = 22.627_417;
/// Relative position feature per-head L2 clip threshold.
const REL_CLIP: f32 = 8.0;
/// Context floor for global attention log scaling `tau`.
const LOG_FLOOR: f32 = 8192.0;
/// Slope for global attention log scaling `tau`.
const LOG_ALPHA: f32 = 0.1;
/// SwiGLU gate softcap bound.
const GATE_CAP: f32 = 4.0;
/// SwiGLU up softcap bound.
const UP_CAP: f32 = 25.0;
/// Router top-k weight multiplier.
const ROUTE_SCALE: f32 = 8.0;
/// Router normalization epsilon.
const ROUTE_EPS: f32 = 1e-20;
/// Final vocabulary logit softcap bound.
const LOGIT_CAP: f32 = 30.0;
/// Scale factor for static short convolution (`1 / sqrt(5)`).
const STATIC_SCONV_SCALE: f32 = 0.447_213_6;
/// Scale factor for dynamic short convolution (`1 / 3`).
const DYNAMIC_SCONV_SCALE: f32 = 1.0 / 3.0;

/// Verification tolerance for FP32 kernel outputs.
const TOL_F32: f32 = 1e-4;
/// Verification tolerance for BF16-rounded kernel outputs.
const TOL_BF16: f32 = 3e-2;
/// Verification tolerance for attention kernel outputs.
const TOL_ATTN: f32 = 2e-2;
/// Verification tolerance comparing FP8 KV attention against BF16 KV attention.
const TOL_FP8_VS_BF16: f32 = 0.15;
/// Relative quantization tolerance for FP8 E4M3 KV packing.
const TOL_FP8_REL: f32 = 0.07;
/// Tolerance verifying bit-matching paged vs flat KV outputs.
const TOL_PAGED: f32 = 1e-6;
/// Tolerance comparing multi-row shared-KV attention against single-row partitions.
const TOL_MULTI_ATTN: f32 = 0.005;
/// Tolerance comparing matmul2d message gates against scalar reference kernels.
const TOL_MSG_MM: f32 = 5e-3;
/// Relative tolerance for native hardware half x MXFP8 MoE GEMMs.
const TOL_MXFP8_REL: f32 = 0.015;

/// Scale multiplier lifting FP8 per-head KV scales into normal FP16 range.
const FP8_SCALE_FACTOR: f32 = 256.0;
/// Maximum finite magnitude representable in FP8 E4M3FN.
const FP8_MAX_VAL: f32 = 448.0;
/// Smallest positive normal IEEE-754 binary16 value (`2^-14`).
const FP16_MIN_NORM: f32 = 1.0 / 16_384.0;
/// Largest finite IEEE-754 binary16 value.
const FP16_MAX_VAL: f32 = 65_504.0;
/// Byte offset of FP16 scales inside one packed FP8 KV row.
const FP8_KV_SCALES_OFF: usize = INK2_FP8_KV_SCALES_OFF;
/// Byte width of one packed FP8 KV row.
const FP8_KV_ROW_BYTES: usize = INK2_FP8_KV_ROW_BYTES;

/// NVFP4 E2M1 nibble dequantization lookup table.
const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Weighted RMSNorm parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct NormParam {
    /// Row width in floats.
    dim: u32,
    /// Nonzero to round outputs to BF16.
    round: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Block Attention Residuals parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct AttnResParam {
    /// Active rows.
    rows: u32,
    /// Block row stride.
    block_stride: u32,
    /// Hidden width in floats.
    dim: u32,
    /// Completed block count.
    nblocks: u32,
    /// Number of queries to evaluate.
    nqueries: u32,
    /// Output row stride between queries.
    out_row_stride: u32,
    /// Unweighted RMSNorm epsilon.
    eps: f32,
}

/// Message gate parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MsgGateParam {
    /// Active rows.
    rows: u32,
    /// Hidden width in floats.
    dim: u32,
    /// Bottleneck gate rank.
    rank: u32,
    /// Unweighted RMSNorm epsilon.
    eps: f32,
}

/// Short-convolution parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct SconvParam {
    /// Active rows.
    rows: u32,
    /// Channel width in floats.
    dim: u32,
    /// Ring buffer row capacity.
    ring_rows: u32,
    /// Row-0 token position.
    pos0: u32,
    /// Nonzero to round outputs to BF16.
    round: u32,
}

/// Per-row short-convolution target descriptor for batched decoding.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct SconvTarget {
    /// Device GPU address of the state's FP32 ring buffer.
    ring: u64,
    /// Token position.
    pos: u32,
    /// Alignment padding.
    pad: u32,
}

/// Per-row KV target descriptor for batched decoding.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct KvTarget {
    /// Device GPU address of the state's K buffer or page table.
    k: u64,
    /// Device GPU address of the state's V buffer or page table.
    v: u64,
    /// Token position.
    pos: u32,
    /// Ring capacity (`0` for linear global KV).
    ring_rows: u32,
}

/// Q/K/V/R preparation parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct QkvrParam {
    /// Active rows.
    rows: u32,
    /// Head-major Q row stride.
    q_stride: u32,
    /// Row-0 token position.
    pos0: u32,
    /// Ring capacity (`0` for global KV).
    ring_rows: u32,
    /// Nonzero for global attention layers applying log scaling `tau`.
    is_global: u32,
    /// Nonzero to read per-row descriptors from `KvTarget`.
    batched: u32,
    /// Log2 page token count (`0` for flat storage).
    page_shift: u32,
    /// Byte offset of the K slice inside each page.
    k_slice_off: u32,
    /// Byte offset of the V slice inside each page.
    v_slice_off: u32,
    /// Nonzero to suppress global KV cache writes during replay.
    skip_kv: u32,
}

/// FlashDecoding attention parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct AttendDecodeParam {
    /// Active query rows.
    rows: u32,
    /// Head-major Q row stride.
    q_stride: u32,
    /// Row-0 token position.
    pos0: u32,
    /// Ring capacity (`0` for global KV).
    ring_rows: u32,
    /// Sliding window span (`0` for global attention).
    window: u32,
    /// Active partition count.
    nparts: u32,
    /// Allocated partition stride in `part`.
    part_stride: u32,
    /// Nonzero for batched multi-state decoding.
    batched: u32,
    /// Log2 page token count (`0` for flat storage).
    page_shift: u32,
    /// Byte offset of the K slice inside each page.
    k_slice_off: u32,
    /// Byte offset of the V slice inside each page.
    v_slice_off: u32,
}

/// Prefill tiled attention parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct AttendPrefillParam {
    /// Active query rows.
    rows: u32,
    /// Head-major Q row stride.
    q_stride: u32,
    /// Row-0 token position.
    pos0: u32,
    /// Ring capacity (`0` for linear KV).
    ring_rows: u32,
    /// Sliding window span (`0` for global attention).
    window: u32,
    /// Log2 page token count (`0` for flat storage).
    page_shift: u32,
    /// Byte offset of the K slice inside each page.
    k_slice_off: u32,
    /// Byte offset of the V slice inside each page.
    v_slice_off: u32,
}

/// FP8-to-BF16 KV slab dequantization parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Fp8DequantParam {
    /// First source FP8 KV row index.
    start_row: u32,
    /// Number of rows to dequantize.
    n_rows: u32,
    /// Log2 page token count (`0` for flat storage).
    page_shift: u32,
    /// Byte offset of the K slice inside each page.
    k_slice_off: u32,
    /// Byte offset of the V slice inside each page.
    v_slice_off: u32,
}

/// Multi-slab global prefill attention parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct AttendSlabParam {
    /// Active query rows.
    rows: u32,
    /// Head-major Q row stride.
    q_stride: u32,
    /// Row-0 token position.
    pos0: u32,
    /// First key position in the current slab.
    k_start: u32,
    /// Number of keys in the current slab.
    k_count: u32,
    /// Nonzero on the first slab to initialize running softmax state.
    is_first: u32,
    /// Nonzero on the final slab to normalize and apply sink/gate.
    is_last: u32,
}

/// Top-k router parameters matching `core/kernels/inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct RouteParam {
    /// Active rows.
    rows: u32,
    /// Total expert count.
    experts: u32,
    /// Selected experts per row.
    topk: u32,
    /// Routing weight multiplier.
    scale: f32,
}

/// Packed MoE expert tile descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MoeTile {
    /// Expert index.
    expert: u32,
    /// First sorted pair index.
    start: u32,
    /// Number of pairs in this tile.
    count: u32,
    /// Alignment padding.
    pad: u32,
}

/// Device GPU addresses for one routed expert's weight and scale matrices.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ExpertRef {
    /// Device GPU address of `w13` weights.
    w13: u64,
    /// Device GPU address of `w13` block scales.
    s13: u64,
    /// Device GPU address of `w2` weights.
    w2: u64,
    /// Device GPU address of `w2` block scales.
    s2: u64,
}

/// MoE expert projection parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MoeParam {
    /// Output width `N`.
    n: u32,
    /// Inner contraction width `K`.
    k: u32,
    /// Total token-expert pairs.
    npairs: u32,
    /// Total tile count.
    ntiles: u32,
    /// Softcap bound for SwiGLU gate values.
    gate_cap: f32,
    /// Softcap bound for SwiGLU up values.
    up_cap: f32,
}

/// MoE combine parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MoeCombineParam {
    /// Active token rows.
    rows: u32,
    /// Hidden width in floats.
    dim: u32,
    /// Selected experts per row.
    topk: u32,
}

/// Logit softcap parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct SoftcapParam {
    /// Active rows.
    rows: u32,
    /// Unpadded vocabulary width.
    vocab: u32,
    /// Allocated row stride in floats.
    stride: u32,
    /// Logit softcap bound.
    cap: f32,
}

/// Shared `mm_bf16` and `ink2_mm_bf16_narrow` parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MmBf16Param {
    /// Active rows.
    m: u32,
    /// Output columns.
    n: u32,
    /// Inner contraction width.
    k: u32,
    /// Nonzero to round outputs to BF16.
    round: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Output row stride in floats.
    ldy: u32,
}

/// Small-batch matrix-vector parameters for `ink2_kv_dual_mvm` and `ink2_kv_dyn_mvm`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MvmLocal {
    /// Output row count.
    n: u32,
    /// Input column count.
    k: u32,
    /// Group row count.
    group_rows: u32,
    /// Group column offset.
    group_k: u32,
    /// Nonzero to round outputs to BF16.
    round: u32,
    /// Split-K factor.
    split: u32,
    /// Active batch rows.
    m: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Output row stride in floats.
    ldy: u32,
}

/// Indirect MoE tile-grouping parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MoeIndParamLocal {
    /// Active rows.
    rows: u32,
    /// Selected experts per row.
    topk: u32,
    /// X grid extent for `w13` matrix-vector dispatch.
    gx13_mv: u32,
    /// X grid extent for `w2` matrix-vector dispatch.
    gx2_mv: u32,
    /// X grid extent for `w13` matrix-matrix dispatch.
    gx13_mm: u32,
    /// X grid extent for `w2` matrix-matrix dispatch.
    gx2_mm: u32,
    /// X grid extent for pair gather dispatch.
    gx_gather: u32,
}

/// Sliding-window KV ring staging parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct SlideStageParam {
    /// First historical token position copied into the linear slab.
    hist_lo: u32,
    /// Number of historical rows copied into the slab.
    hist_n: u32,
    /// Ring buffer row capacity.
    ring_rows: u32,
}

/// Sliding-window prefill Q/K/V/R prep parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct SlidePrepParam {
    /// Active chunk rows.
    rows: u32,
    /// Head-major Q row stride.
    q_stride: u32,
    /// Chunk starting token position.
    pos0: u32,
    /// Historical rows placed before the chunk inside the linear slab.
    hist_n: u32,
    /// Ring buffer row capacity.
    ring_rows: u32,
}

/// Three-way Q/K/V message gate parameters.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Msg3Param {
    /// Active rows.
    rows: u32,
    /// Hidden width in floats.
    dim: u32,
    /// Bottleneck gate rank.
    rank: u32,
    /// Row stride between `h` slices.
    h_stride_rows: u32,
    /// Row stride between `m` slices.
    m_stride_rows: u32,
    /// Nonzero when each stream uses a distinct `h` slice.
    distinct_h: u32,
    /// Unweighted RMSNorm epsilon.
    eps: f32,
}

/// Accumulates pass and fail lines without stopping at the first failure.
struct Checks {
    /// Total failed checks in this test run.
    failures: usize,
}

impl Checks {
    /// Creates an empty check counter.
    fn new() -> Self {
        Self { failures: 0 }
    }

    /// Prints `ok` or `FAIL` for `what` and records failures.
    fn check(&mut self, ok: bool, what: &str) {
        let tag = if ok { "ok" } else { "FAIL" };
        println!("{tag}: {what}");
        if !ok {
            self.failures += 1;
        }
    }

    /// Checks a floating-point max-error threshold and prints the measured value.
    fn check_err(&mut self, label: &str, err: f32, tol: f32) {
        let msg = format!("{label} (max err {err:.6} < {tol:.6})");
        self.check(err < tol, &msg);
    }
}

/// Owned Metal GPU handle and memory controller cleaned up on drop.
struct TestGpu {
    /// Root memory controller owning `slot`.
    memory: *mut Memory,
    /// Shared slot counting GPU allocations.
    slot: *mut MemorySlot,
    /// Compiled Metal GPU handle.
    gpu: *mut Gpu,
}

impl TestGpu {
    /// Initializes memory accounting and compiles the embedded Metal library.
    fn new() -> Self {
        let memory = memory_new();
        let mut len = 0usize;
        // SAFETY: `memory` is freshly allocated and `kernel_library_source` returns static bytes.
        let (slot, gpu) = unsafe {
            let slot = memory_shared(memory);
            let src = kernel_library_source(&raw mut len);
            let gpu = gpu_new(src, len);
            (slot, gpu)
        };
        Self { memory, slot, gpu }
    }

    /// Waits for submitted GPU work and reclaims deferred buffer frees.
    fn drain(&self) {
        // SAFETY: `self.gpu` is live for `&self`.
        unsafe {
            gpu_sync(self.gpu);
            gpu_return_freed_memory(self.gpu);
        }
    }
}

impl Drop for TestGpu {
    fn drop(&mut self) {
        self.drain();
        // SAFETY: All `TestBuf` and `PagedTable` values drop before `TestGpu`.
        unsafe { memory_free(self.memory) };
    }
}

/// Owned Metal GPU buffer freed automatically on drop.
struct TestBuf(Buf);

impl TestBuf {
    /// Allocates a required GPU buffer of `bytes` in `slot`.
    fn alloc(gpu: *mut Gpu, slot: *mut MemorySlot, bytes: usize) -> Self {
        // SAFETY: Caller supplies live `gpu` and `slot` handles.
        Self(unsafe { gpu_alloc(gpu, slot, bytes) })
    }

    /// Borrows the raw [`Buf`] descriptor.
    fn as_buf(&self) -> &Buf {
        &self.0
    }

    /// Returns the 64-bit GPU virtual address including view offset.
    fn gpu_addr(&self) -> u64 {
        self.0.address + u64::from(self.0.off)
    }

    /// Marks this buffer resident in the GPU's residency sets.
    fn mark_resident(&self) {
        // SAFETY: `self.0` is a live Metal buffer.
        unsafe { gpu_set_resident(&raw const self.0, 1) };
    }

    /// Views the mapped buffer as bytes.
    fn as_u8(&self) -> &[u8] {
        // SAFETY: Unified-memory Metal buffer is valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast_const(), self.0.size) }
    }

    /// Mutably views the mapped buffer as bytes.
    fn as_u8_mut(&mut self) -> &mut [u8] {
        // SAFETY: Unified-memory Metal buffer is exclusively owned for `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.0.ptr, self.0.size) }
    }

    /// Views the mapped buffer as `u16` elements.
    fn as_u16(&self) -> &[u16] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<u16>(), self.0.size / size_of::<u16>()) }
    }

    /// Mutably views the mapped buffer as `u16` elements.
    fn as_u16_mut(&mut self) -> &mut [u16] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<u16>(), self.0.size / size_of::<u16>())
        }
    }

    /// Views the mapped buffer as `u32` elements.
    fn as_u32(&self) -> &[u32] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<u32>(), self.0.size / size_of::<u32>()) }
    }

    /// Mutably views the mapped buffer as `u32` elements.
    fn as_u32_mut(&mut self) -> &mut [u32] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<u32>(), self.0.size / size_of::<u32>())
        }
    }

    /// Views the mapped buffer as `i32` elements.
    fn as_i32(&self) -> &[i32] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<i32>(), self.0.size / size_of::<i32>()) }
    }

    /// Mutably views the mapped buffer as `i32` elements.
    fn as_i32_mut(&mut self) -> &mut [i32] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<i32>(), self.0.size / size_of::<i32>())
        }
    }

    /// Views the mapped buffer as `f32` elements.
    fn as_f32(&self) -> &[f32] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<f32>(), self.0.size / size_of::<f32>()) }
    }

    /// Mutably views the mapped buffer as `f32` elements.
    fn as_f32_mut(&mut self) -> &mut [f32] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<f32>(), self.0.size / size_of::<f32>())
        }
    }

    /// Views the mapped buffer as elements of `T`.
    fn as_slice<T: Copy>(&self) -> &[T] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<T>(), self.0.size / size_of::<T>()) }
    }

    /// Mutably views the mapped buffer as elements of `T`.
    fn as_slice_mut<T: Copy>(&mut self) -> &mut [T] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.0.ptr.cast::<T>(), self.0.size / size_of::<T>()) }
    }
}

impl Drop for TestBuf {
    fn drop(&mut self) {
        if self.0.is_valid() {
            // SAFETY: Releases the owned Metal buffer and memory slot claim once.
            unsafe { gpu_free(&raw mut self.0) };
        }
    }
}

/// Owned copy-on-write KV page table freed on drop.
struct PagedTable(KvPageTable);

impl PagedTable {
    /// Initializes an empty paged KV table backed by `gpu` and `slot`.
    fn new(gpu: *mut Gpu, slot: *mut MemorySlot, layout: &KvPageLayout) -> Self {
        let mut raw = KvPageTable::default();
        let backend = kv_page_backend_gpu(gpu, slot);
        // SAFETY: `raw` is writable and `layout` is a valid page layout.
        unsafe { kv_page_table_init(&raw mut raw, backend, layout) };
        Self(raw)
    }

    /// Ensures pages covering `[pos, pos + count)` are allocated and privately writable.
    fn prepare_write(&mut self, pos: c_int, count: c_int) -> bool {
        // SAFETY: `self.0` is an initialized `KvPageTable`.
        unsafe { kv_page_table_prepare_write(&raw mut self.0, pos, count) == 1 }
    }

    /// Forks the first `positions` entries from `src` into `self`.
    fn fork_from(&mut self, src: &Self, positions: c_int) -> bool {
        // SAFETY: `self` and `src` are distinct initialized `KvPageTable` values.
        unsafe { kv_page_table_fork(&raw mut self.0, &raw const src.0, positions) == 1 }
    }

    /// Returns whether page `page_idx` points to the same shared `KvPage` as `other`.
    fn shares_page(&self, other: &Self, page_idx: usize) -> bool {
        // SAFETY: Caller passes an allocated page index `< npages` in both tables.
        unsafe { ptr::eq(*self.0.pages.add(page_idx), *other.0.pages.add(page_idx)) }
    }

    /// Views host bytes of allocated page `page_idx`.
    fn page_bytes(&self, page_idx: usize) -> &[u8] {
        // SAFETY: Caller passes an allocated page index `< self.0.npages`.
        unsafe {
            let base = (*self.0.host_ptrs.add(page_idx)).cast::<u8>().cast_const();
            slice::from_raw_parts(base, self.0.layout.page_bytes)
        }
    }

    /// Mutably views host bytes of allocated page `page_idx`.
    fn page_bytes_mut(&mut self, page_idx: usize) -> &mut [u8] {
        // SAFETY: Caller passes an allocated page index `< self.0.npages`.
        unsafe {
            let base = (*self.0.host_ptrs.add(page_idx)).cast::<u8>();
            slice::from_raw_parts_mut(base, self.0.layout.page_bytes)
        }
    }

    /// Borrows the device page-address table buffer.
    fn gpu_addrs(&self) -> &Buf {
        &self.0.gpu_addrs
    }

    /// Returns the 64-bit GPU virtual address of the page-address table buffer.
    fn gpu_addrs_device(&self) -> u64 {
        self.0.gpu_addrs.address + u64::from(self.0.gpu_addrs.off)
    }
}

impl Drop for PagedTable {
    fn drop(&mut self) {
        // SAFETY: `self.0` was initialized by `kv_page_table_init`.
        unsafe { kv_page_table_free(&raw mut self.0) };
    }
}

/// Resolves a compiled Metal kernel index by NUL-terminated name.
fn find_kernel(gpu: *mut Gpu, name: &'static CStr) -> c_int {
    // SAFETY: `gpu` is live and `name` is a static NUL-terminated string.
    unsafe { gpu_find_kernel(gpu, name.as_ptr()) }
}

/// Encodes one kernel dispatch binding `bufs` at `0..bufs.len()` and `param` at `bufs.len()`.
fn run_op<T: Copy>(
    cmd: &mut GpuCommandBuffer,
    kernel: c_int,
    bufs: &[&Buf],
    param: &T,
    grid: [u32; 3],
    threads: [u32; 3],
) {
    // SAFETY: Caller supplies an open command buffer and live buffers sized for `grid`.
    unsafe {
        gpu_select_kernel(cmd, kernel);
        for (i, &buf) in bufs.iter().enumerate() {
            gpu_bind_buffer(cmd, i as c_int, buf, 0);
        }
        gpu_copy_bytes(
            cmd,
            bufs.len() as c_int,
            ptr::from_ref(param).cast::<c_void>(),
            size_of::<T>(),
        );
        gpu_run_kernel(
            cmd, grid[0], grid[1], grid[2], threads[0], threads[1], threads[2],
        );
    }
}

/// Commits `cmd` and waits until the GPU completes all submitted work.
fn commit_and_sync(gpu: *mut Gpu, cmd: &mut GpuCommandBuffer) {
    // SAFETY: `cmd` is an open command buffer belonging to live `gpu`.
    unsafe {
        gpu_commit(cmd);
        gpu_sync(gpu);
    }
}

/// Declares read-only GPU device-address usage for each buffer in `bufs`.
fn declare_reads(cmd: &mut GpuCommandBuffer, bufs: &[&Buf]) {
    // SAFETY: `cmd` is open and every entry in `bufs` is a live Metal buffer.
    unsafe {
        for &buf in bufs {
            gpu_declare_read(cmd, buf);
        }
    }
}

/// Advances a deterministic xorshift32 PRNG state.
fn rng_next(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Draws a uniform random float in `[-1, 1]`.
fn rng_f32(state: &mut u32) -> f32 {
    (rng_next(state) & 0x00ff_ffff) as f32 / (0x0080_0000u32 as f32) - 1.0
}

/// Returns the exact normal binary32 power of two `2^exp` for `-126 <= exp <= 127`.
fn pow2_f32(exp: i32) -> f32 {
    f32::from_bits(((F32_EXP_BIAS + exp) as u32) << F32_EXP_SHIFT)
}

/// Rounds an FP32 value to BF16 ties-to-even as a 16-bit code.
fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(BF16_HALF)
        .wrapping_add((u >> BF16_SHIFT) & 1)
        >> BF16_SHIFT) as u16
}

/// Decodes a 16-bit BF16 code to FP32.
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << BF16_SHIFT)
}

/// Rounds an FP32 value to BF16 precision in FP32.
fn bf_round(x: f32) -> f32 {
    let u = x.to_bits();
    let rounded = u
        .wrapping_add(BF16_HALF)
        .wrapping_add((u >> BF16_SHIFT) & 1)
        & BF16_ROUND_MASK;
    f32::from_bits(rounded)
}

/// Decodes an FP8 E4M3FN byte to FP32.
fn e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = i32::from((b >> 3) & 0x0f);
    let mant = f32::from(b & 0x07);
    let v = if exp == 0 {
        (mant / 8.0) * pow2_f32(-6)
    } else {
        (1.0 + mant / 8.0) * pow2_f32(exp - 7)
    };
    if sign != 0 { -v } else { v }
}

/// Decodes a UE8M0 byte to its exact power-of-two FP32 scale.
fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0 {
        f32::from_bits(1u32 << 22)
    } else {
        f32::from_bits(u32::from(b) << F32_EXP_SHIFT)
    }
}

/// Decodes an IEEE-754 binary16 bit pattern to FP32.
fn fp16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = i32::from((h >> 10) & 0x1f);
    let mant = h & 0x03ff;
    let v = if exp == 0 {
        f32::from(mant) * pow2_f32(-24)
    } else if exp == 31 {
        if mant != 0 { f32::NAN } else { f32::INFINITY }
    } else {
        (1.0 + f32::from(mant) / 1024.0) * pow2_f32(exp - 15)
    };
    if sign != 0 { -v } else { v }
}

/// Encodes an FP32 value to a finite IEEE-754 binary16 bit pattern.
fn f32_to_fp16(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let mut exp = ((u >> F32_EXP_SHIFT) & 0xff) as i32 - F32_EXP_BIAS + 15;
    let mant = u & 0x007f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    let mut m = mant + 0x1000 + ((mant >> 13) & 1);
    if (m & 0x0080_0000) != 0 {
        m = 0;
        exp += 1;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    sign | ((exp as u16) << 10) | ((m >> 13) as u16)
}

/// Encodes an FP32 value to finite FP8 E4M3 using round-to-nearest-even.
fn f32_to_e4m3(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(FP8_MAX_VAL);
    if a < 0.015_625 {
        return sign | ((a * 512.0).round_ties_even() as u8);
    }
    let exp = ((a.to_bits() >> F32_EXP_SHIFT) & 0xff) as i32 - F32_EXP_BIAS;
    let q = (a * pow2_f32(3 - exp)).round_ties_even() as u32;
    let exp_bits = ((exp + 7) as u32) << 3;
    let code = (exp_bits + (q - 8)).min(0x7e);
    sign | (code as u8)
}

/// Packs one KV head of 128 floats into a packed FP8 E4M3 KV cache row.
fn fp8_kv_pack_head(base: &mut [u8], slot_idx: usize, kvh: usize, src: &[f32; HEAD_DIM_US]) {
    let row_off = slot_idx * FP8_KV_ROW_BYTES;
    let row = &mut base[row_off..(row_off + FP8_KV_ROW_BYTES)];
    let mut amax = 0.0f32;
    for &val in src {
        amax = amax.max(val.abs());
    }
    let mut hscale = 0u16;
    let mut inv = 0.0f32;
    if amax > 0.0 {
        let s256 = (amax * (FP8_SCALE_FACTOR / FP8_MAX_VAL)).clamp(FP16_MIN_NORM, FP16_MAX_VAL);
        hscale = f32_to_fp16(s256);
        inv = FP8_SCALE_FACTOR / fp16_to_f32(hscale);
    }
    let sc_off = FP8_KV_SCALES_OFF + kvh * size_of::<u16>();
    row[sc_off..(sc_off + 2)].copy_from_slice(&hscale.to_ne_bytes());
    let head = &mut row[(kvh * HEAD_DIM_US)..((kvh + 1) * HEAD_DIM_US)];
    for (dst, &val) in head.iter_mut().zip(src.iter()) {
        *dst = if amax > 0.0 {
            f32_to_e4m3(val * inv)
        } else {
            0
        };
    }
}

/// Decodes one element from a packed FP8 E4M3 KV cache row.
fn fp8_kv_get(base: &[u8], slot_idx: usize, kvh: usize, d: usize) -> f32 {
    let row_off = slot_idx * FP8_KV_ROW_BYTES;
    let row = &base[row_off..(row_off + FP8_KV_ROW_BYTES)];
    let sc_off = FP8_KV_SCALES_OFF + kvh * size_of::<u16>();
    let hscale = u16::from_ne_bytes([row[sc_off], row[sc_off + 1]]);
    let scale = fp16_to_f32(hscale) / FP8_SCALE_FACTOR;
    e4m3_to_f32(row[kvh * HEAD_DIM_US + d]) * scale
}

/// Computes the logistic sigmoid in FP32.
fn cpu_sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Computes softcapped SwiGLU rounded to BF16 precision.
fn cpu_softcapped_swiglu(gate: f32, up: f32) -> f32 {
    let s = cpu_sigm(gate);
    let gc = GATE_CAP * (gate / GATE_CAP).tanh();
    let uc = UP_CAP * (up / UP_CAP).tanh();
    bf_round(gc * s * uc)
}

/// Tests `ink2_embed_norm`, `ink2_rmsnorm`, `ink2_add`, and `ink2_logit_softcap`.
fn test_embed_norm_and_softcap(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_embed = find_kernel(gpu, c"ink2_embed_norm");
    let k_norm = find_kernel(gpu, c"ink2_rmsnorm");
    let k_add = find_kernel(gpu, c"ink2_add");
    let k_cap = find_kernel(gpu, c"ink2_logit_softcap");

    let mut rng = 0x1357_9bdfu32;
    let vocab = 32usize;
    let dim = 256usize;
    let rows = 4usize;

    let mut table = TestBuf::alloc(gpu, slot, vocab * dim * size_of::<u16>());
    let mut ids = TestBuf::alloc(gpu, slot, rows * size_of::<i32>());
    let mut w = TestBuf::alloc(gpu, slot, dim * size_of::<f32>());
    let mut out = TestBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());
    let y = TestBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());

    for val in table.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 1.5);
    }
    for val in w.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    let host_ids = [3i32, -1, 17, 0];
    ids.as_i32_mut().copy_from_slice(&host_ids);
    // Pre-fill row 1 (placeholder) with a sentinel that must stay untouched.
    out.as_f32_mut().fill(7.25);

    let np = NormParam {
        dim: dim as u32,
        round: 1,
        eps: RMS_EPS,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_embed,
        &[table.as_buf(), ids.as_buf(), w.as_buf(), out.as_buf()],
        &np,
        [rows as u32, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_norm,
        &[out.as_buf(), w.as_buf(), y.as_buf()],
        &np,
        [rows as u32, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let tp = table.as_u16();
        let wp = w.as_f32();
        let op = out.as_f32();
        let mut max_err = 0.0f32;
        for (r, &tok_id) in host_ids.iter().enumerate() {
            if tok_id < 0 {
                for &val in &op[(r * dim)..((r + 1) * dim)] {
                    max_err = max_err.max((val - 7.25).abs());
                }
                continue;
            }
            let tid = tok_id as usize;
            let mut sq = 0.0f64;
            for &code in &tp[(tid * dim)..((tid + 1) * dim)] {
                let v = f64::from(bf16_to_f32(code));
                sq += v * v;
            }
            let inv = 1.0f32 / ((sq / dim as f64) as f32 + RMS_EPS).sqrt();
            for d in 0..dim {
                let v = bf16_to_f32(tp[tid * dim + d]);
                let expected = bf_round(wp[d] * v * inv);
                max_err = max_err.max((op[r * dim + d] - expected).abs());
            }
        }
        checks.check_err("ink2_embed_norm", max_err, TOL_F32);
    }

    let stride = 24usize;
    let unpadded = 19usize;
    let lrows = 3usize;
    let mut logits = TestBuf::alloc(gpu, slot, lrows * stride * size_of::<f32>());
    let ref_add = TestBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());
    let mut orig_logits = [0.0f32; 3 * 24];
    {
        let lp = logits.as_f32_mut();
        for (orig, dst) in orig_logits.iter_mut().zip(lp.iter_mut()) {
            let v = rng_f32(&mut rng) * 45.0;
            *orig = v;
            *dst = v;
        }
    }
    let count = (rows * dim) as u32;
    let count_round = [count, 1u32];
    let sp = SoftcapParam {
        rows: lrows as u32,
        vocab: unpadded as u32,
        stride: stride as u32,
        cap: LOGIT_CAP,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_add,
        &[out.as_buf(), y.as_buf(), ref_add.as_buf()],
        &count_round,
        [count.div_ceil(ELEM_THREADS), 1, 1],
        [ELEM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_cap,
        &[logits.as_buf()],
        &sp,
        [(unpadded as u32).div_ceil(16), lrows as u32, 1],
        [16, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let op = out.as_f32();
    let yp = y.as_f32();
    let ap = ref_add.as_f32();
    let mut add_err = 0.0f32;
    for i in 0..(rows * dim) {
        add_err = add_err.max((ap[i] - bf_round(op[i] + yp[i])).abs());
    }
    checks.check_err("ink2_add", add_err, TOL_F32);

    let lp = logits.as_f32();
    let mut cap_err = 0.0f32;
    for r in 0..lrows {
        for c in 0..stride {
            let x0 = orig_logits[r * stride + c];
            let expected = if c < unpadded {
                LOGIT_CAP * (x0 / LOGIT_CAP).tanh()
            } else {
                x0
            };
            cap_err = cap_err.max((lp[r * stride + c] - expected).abs());
        }
    }
    checks.check_err("ink2_logit_softcap", cap_err, TOL_F32);
}

/// Tests `ink2_attn_res`, `ink2_msg_cat_norm`, and `ink2_msg_gate_apply`.
fn test_attn_res_and_msg_gate(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_res = find_kernel(gpu, c"ink2_attn_res");
    let k_cat = find_kernel(gpu, c"ink2_msg_cat_norm");
    let k_apply = find_kernel(gpu, c"ink2_msg_gate_apply");

    let mut rng = 0x2468_ace1u32;
    let rows = 5usize;
    let dim = 512usize;
    let nblocks = 3usize;
    let nqueries = 4usize;
    let rank = 64usize;

    let mut blocks = TestBuf::alloc(gpu, slot, nblocks * rows * dim * size_of::<f32>());
    let mut partial = TestBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());
    let mut queries = TestBuf::alloc(gpu, slot, nqueries * dim * size_of::<f32>());
    let out = TestBuf::alloc(gpu, slot, nqueries * rows * dim * size_of::<f32>());

    for val in blocks.as_f32_mut() {
        *val = rng_f32(&mut rng) * 2.0;
    }
    for val in partial.as_f32_mut() {
        *val = rng_f32(&mut rng) * 2.0;
    }
    for val in queries.as_f32_mut() {
        *val = rng_f32(&mut rng) * 1.5;
    }

    let rp = AttnResParam {
        rows: rows as u32,
        block_stride: rows as u32,
        dim: dim as u32,
        nblocks: nblocks as u32,
        nqueries: nqueries as u32,
        out_row_stride: rows as u32,
        eps: RMS_EPS,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_res,
        &[
            blocks.as_buf(),
            partial.as_buf(),
            queries.as_buf(),
            out.as_buf(),
        ],
        &rp,
        [rows as u32, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let bp = blocks.as_f32();
    let pp = partial.as_f32();
    let qp = queries.as_f32();
    let op = out.as_f32();
    let mut max_err = 0.0f32;
    let inv_sqrt_d = 1.0f32 / (dim as f32).sqrt();
    let total = nblocks + 1;
    let mut normed = vec![0.0f32; total * dim];
    for r in 0..rows {
        for b in 0..total {
            let src = if b < nblocks {
                let off = (b * rows + r) * dim;
                &bp[off..(off + dim)]
            } else {
                &pp[(r * dim)..((r + 1) * dim)]
            };
            let mut sq = 0.0f64;
            for &val in src {
                let vf = f64::from(val);
                sq += vf * vf;
            }
            let inv = 1.0f32 / ((sq / dim as f64) as f32 + RMS_EPS).sqrt();
            let dst = &mut normed[(b * dim)..((b + 1) * dim)];
            for (slot_n, &val) in dst.iter_mut().zip(src.iter()) {
                *slot_n = val * inv;
            }
        }
        for q in 0..nqueries {
            let mut sc = [0.0f32; 5];
            let mut mx = f32::NEG_INFINITY;
            let qrow = &qp[(q * dim)..((q + 1) * dim)];
            for (b, slot_s) in sc[..total].iter_mut().enumerate() {
                let nrow = &normed[(b * dim)..((b + 1) * dim)];
                let mut dotv = 0.0f64;
                for (&qv, &nv) in qrow.iter().zip(nrow.iter()) {
                    dotv += f64::from(qv) * f64::from(nv);
                }
                let val = (dotv as f32) * inv_sqrt_d;
                *slot_s = val;
                mx = mx.max(val);
            }
            let mut sum = 0.0f32;
            for slot_s in &mut sc[..total] {
                *slot_s = (*slot_s - mx).exp();
                sum += *slot_s;
            }
            for d in 0..dim {
                let mut acc = 0.0f32;
                for (b, &sv) in sc[..total].iter().enumerate() {
                    acc += (sv / sum) * normed[b * dim + d];
                }
                max_err = max_err.max((op[(q * rows + r) * dim + d] - acc).abs());
            }
        }
    }
    checks.check_err("ink2_attn_res", max_err, TOL_F32);

    let mut h = TestBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());
    let mut m = TestBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());
    let cat = TestBuf::alloc(gpu, slot, rows * 2 * dim * size_of::<f32>());
    let mut g = TestBuf::alloc(gpu, slot, rows * rank * size_of::<f32>());
    let mut fw = TestBuf::alloc(gpu, slot, dim * rank * size_of::<u16>());
    let mut gw = TestBuf::alloc(gpu, slot, dim * rank * size_of::<u16>());
    let mixed = TestBuf::alloc(gpu, slot, rows * dim * size_of::<f32>());

    {
        let hp = h.as_f32_mut();
        let mp = m.as_f32_mut();
        for i in 0..(rows * dim) {
            hp[i] = rng_f32(&mut rng) * 2.0;
            mp[i] = rng_f32(&mut rng) * 2.0;
        }
    }
    for val in g.as_f32_mut() {
        *val = rng_f32(&mut rng) * 0.5;
    }
    {
        let fwp = fw.as_u16_mut();
        let gwp = gw.as_u16_mut();
        for i in 0..(dim * rank) {
            fwp[i] = f32_to_bf16(rng_f32(&mut rng) * 0.25);
            gwp[i] = f32_to_bf16(rng_f32(&mut rng) * 0.25);
        }
    }

    let mgp = MsgGateParam {
        rows: rows as u32,
        dim: dim as u32,
        rank: rank as u32,
        eps: RMS_EPS,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_cat,
        &[h.as_buf(), m.as_buf(), cat.as_buf()],
        &mgp,
        [rows as u32, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_apply,
        &[
            h.as_buf(),
            m.as_buf(),
            g.as_buf(),
            fw.as_buf(),
            gw.as_buf(),
            mixed.as_buf(),
        ],
        &mgp,
        [
            (dim as u32).div_ceil(MV_ROWS_PER_TG),
            (rows as u32).div_ceil(8),
            1,
        ],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let hp = h.as_f32();
    let mp = m.as_f32();
    let gp = g.as_f32();
    let fwp = fw.as_u16();
    let gwp = gw.as_u16();
    let cp = cat.as_f32();
    let xp = mixed.as_f32();
    let mut cat_err = 0.0f32;
    let mut gate_err = 0.0f32;
    for r in 0..rows {
        let mut sqh = 0.0f64;
        let mut sqm = 0.0f64;
        for d in 0..dim {
            let hv = f64::from(hp[r * dim + d]);
            let mv = f64::from(mp[r * dim + d]);
            sqh += hv * hv;
            sqm += mv * mv;
        }
        let ih = 1.0f32 / ((sqh / dim as f64) as f32 + RMS_EPS).sqrt();
        let im = 1.0f32 / ((sqm / dim as f64) as f32 + RMS_EPS).sqrt();
        for d in 0..dim {
            cat_err = cat_err.max((cp[r * 2 * dim + d] - bf_round(hp[r * dim + d] * ih)).abs());
            cat_err =
                cat_err.max((cp[r * 2 * dim + dim + d] - bf_round(mp[r * dim + d] * im)).abs());
            let mut df = 0.0f32;
            let mut dg = 0.0f32;
            for j in 0..rank {
                let gv = gp[r * rank + j];
                df += bf16_to_f32(fwp[d * rank + j]) * gv;
                dg += bf16_to_f32(gwp[d * rank + j]) * gv;
            }
            let expected = (1.0 - df.tanh()) * hp[r * dim + d] + dg.tanh() * mp[r * dim + d];
            gate_err = gate_err.max((xp[r * dim + d] - expected).abs());
        }
    }
    checks.check_err("ink2_msg_cat_norm", cat_err, TOL_F32);
    checks.check_err("ink2_msg_gate_apply", gate_err, TOL_F32);
}

/// Tests static and dynamic short convolutions across chunks, ring wrap, and batching.
fn test_short_convs(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_st = find_kernel(gpu, c"ink2_sconv_static");
    let k_stb = find_kernel(gpu, c"ink2_sconv_static_batched");
    let k_dy = find_kernel(gpu, c"ink2_sconv_dynamic");
    let k_dyb = find_kernel(gpu, c"ink2_sconv_dynamic_batched");
    let k_save = find_kernel(gpu, c"ink2_sconv_ring_save");

    let mut rng = 0x3141_5926u32;
    let total = 25usize;
    let dim = KV_DIM_US;
    let ring_rows = 7usize;
    let chunk1 = 10usize;
    let chunk2 = 14usize;
    let chunk3 = 1usize;

    let mut x_all = TestBuf::alloc(gpu, slot, total * dim * size_of::<f32>());
    let mut ring = TestBuf::alloc(gpu, slot, ring_rows * dim * size_of::<f32>());
    let mut w_st = TestBuf::alloc(gpu, slot, dim * SCONV_K_US * size_of::<f32>());
    let mut w_dy_st = TestBuf::alloc(gpu, slot, SCONV_K_US * dim * size_of::<f32>());
    let mut dyn_all = TestBuf::alloc(
        gpu,
        slot,
        total * KV_HEADS_US * SCONV_K_US * size_of::<f32>(),
    );
    let y_st = TestBuf::alloc(gpu, slot, total * dim * size_of::<f32>());
    let y_dy = TestBuf::alloc(gpu, slot, total * dim * size_of::<f32>());

    for val in x_all.as_f32_mut() {
        *val = rng_f32(&mut rng);
    }
    for val in w_st.as_f32_mut() {
        *val = rng_f32(&mut rng) * 0.5;
    }
    for val in w_dy_st.as_f32_mut() {
        *val = rng_f32(&mut rng) * 0.5;
    }
    for val in dyn_all.as_f32_mut() {
        *val = rng_f32(&mut rng) * 0.5;
    }
    ring.as_u8_mut().fill(0);

    let starts = [0usize, chunk1, chunk1 + chunk2];
    let lens = [chunk1, chunk2, chunk3];
    let gx = (dim as u32).div_ceil(64);
    // SAFETY: Dispatches chunked static sconv and ring-save kernels with valid offsets.
    let mut cmd = unsafe { gpu_begin(gpu) };
    for ci in 0..3 {
        let xoff = starts[ci] * dim * size_of::<f32>();
        let sp = SconvParam {
            rows: lens[ci] as u32,
            dim: dim as u32,
            ring_rows: ring_rows as u32,
            pos0: starts[ci] as u32,
            round: 0,
        };
        let keep = lens[ci].min(ring_rows) as u32;
        // SAFETY: Buffers cover `xoff + lens[ci] * dim` floats and `ring_rows * dim` floats.
        unsafe {
            gpu_select_kernel(&raw mut cmd, k_st);
            gpu_bind_buffer(&raw mut cmd, 0, x_all.as_buf(), xoff);
            gpu_bind_buffer(&raw mut cmd, 1, ring.as_buf(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, w_st.as_buf(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, y_st.as_buf(), xoff);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                ptr::from_ref(&sp).cast::<c_void>(),
                size_of::<SconvParam>(),
            );
            gpu_run_kernel(&raw mut cmd, gx, lens[ci] as u32, 1, 64, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_save);
            gpu_bind_buffer(&raw mut cmd, 0, x_all.as_buf(), xoff);
            gpu_bind_buffer(&raw mut cmd, 1, ring.as_buf(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                ptr::from_ref(&sp).cast::<c_void>(),
                size_of::<SconvParam>(),
            );
            gpu_run_kernel(&raw mut cmd, gx, keep, 1, 64, 1, 1);
        }
    }
    commit_and_sync(gpu, &mut cmd);

    {
        let xp = x_all.as_f32();
        let wsp = w_st.as_f32();
        let ysp = y_st.as_f32();
        let mut st_err = 0.0f32;
        for t in 0..total {
            for c in 0..dim {
                let mut sum = 0.0f32;
                for lag in 0..SCONV_K_US {
                    if t < lag {
                        continue;
                    }
                    sum += wsp[c * SCONV_K_US + (SCONV_K_US - 1 - lag)] * xp[(t - lag) * dim + c];
                }
                let expected = (sum + xp[t * dim + c]) * STATIC_SCONV_SCALE;
                st_err = st_err.max((ysp[t * dim + c] - expected).abs());
            }
        }
        checks.check_err("ink2_sconv_static", st_err, TOL_F32);
    }

    ring.as_u8_mut().fill(0);
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    for ci in 0..3 {
        let xoff = starts[ci] * dim * size_of::<f32>();
        let doff = starts[ci] * KV_HEADS_US * SCONV_K_US * size_of::<f32>();
        let sp = SconvParam {
            rows: lens[ci] as u32,
            dim: dim as u32,
            ring_rows: ring_rows as u32,
            pos0: starts[ci] as u32,
            round: 1,
        };
        let keep = lens[ci].min(ring_rows) as u32;
        // SAFETY: Buffers cover `xoff`, `doff`, and `ring_rows` bounds.
        unsafe {
            gpu_select_kernel(&raw mut cmd, k_dy);
            gpu_bind_buffer(&raw mut cmd, 0, x_all.as_buf(), xoff);
            gpu_bind_buffer(&raw mut cmd, 1, ring.as_buf(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, w_dy_st.as_buf(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, dyn_all.as_buf(), doff);
            gpu_bind_buffer(&raw mut cmd, 4, y_dy.as_buf(), xoff);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                ptr::from_ref(&sp).cast::<c_void>(),
                size_of::<SconvParam>(),
            );
            gpu_run_kernel(&raw mut cmd, gx, lens[ci] as u32, 1, 64, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_save);
            gpu_bind_buffer(&raw mut cmd, 0, x_all.as_buf(), xoff);
            gpu_bind_buffer(&raw mut cmd, 1, ring.as_buf(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                ptr::from_ref(&sp).cast::<c_void>(),
                size_of::<SconvParam>(),
            );
            gpu_run_kernel(&raw mut cmd, gx, keep, 1, 64, 1, 1);
        }
    }
    commit_and_sync(gpu, &mut cmd);

    {
        let xp = x_all.as_f32();
        let wdsp = w_dy_st.as_f32();
        let dwp = dyn_all.as_f32();
        let ydp = y_dy.as_f32();
        let mut dy_err = 0.0f32;
        for t in 0..total {
            for c in 0..dim {
                let h = c / HEAD_DIM_US;
                let mut sum = 0.0f32;
                for lag in 0..SCONV_K_US {
                    if t < lag {
                        continue;
                    }
                    let w = wdsp[lag * dim + c] + dwp[(t * KV_HEADS_US + h) * SCONV_K_US + lag];
                    sum += w * xp[(t - lag) * dim + c];
                }
                let expected = bf_round((sum + xp[t * dim + c]) * DYNAMIC_SCONV_SCALE);
                dy_err = dy_err.max((ydp[t * dim + c] - expected).abs());
            }
        }
        checks.check_err("ink2_sconv_dynamic", dy_err, TOL_F32);
    }

    let mut r0 = TestBuf::alloc(gpu, slot, ring_rows * dim * size_of::<f32>());
    let mut r1 = TestBuf::alloc(gpu, slot, ring_rows * dim * size_of::<f32>());
    r0.mark_resident();
    r1.mark_resident();
    // SAFETY: `gpu` is live.
    unsafe { gpu_commit_residency(gpu) };

    let mut tgt = TestBuf::alloc(gpu, slot, 2 * size_of::<SconvTarget>());
    let mut xb = TestBuf::alloc(gpu, slot, 2 * dim * size_of::<f32>());
    let dyn_row = KV_HEADS_US * SCONV_K_US;
    let mut db = TestBuf::alloc(gpu, slot, 2 * dyn_row * size_of::<f32>());
    let yb = TestBuf::alloc(gpu, slot, 2 * dim * size_of::<f32>());
    r0.as_u8_mut().fill(0);
    r1.as_u8_mut().fill(0);

    {
        let tp = tgt.as_slice_mut::<SconvTarget>();
        tp[0] = SconvTarget {
            ring: r0.gpu_addr(),
            pos: 0,
            pad: 0,
        };
        tp[1] = SconvTarget {
            ring: r1.gpu_addr(),
            pos: 0,
            pad: 0,
        };
    }
    let mut bat_err = 0.0f32;
    for step in 0..5usize {
        {
            let tp = tgt.as_slice_mut::<SconvTarget>();
            tp[0].pos = step as u32;
            tp[1].pos = step as u32;
        }
        {
            let xp = x_all.as_f32();
            let xbp = xb.as_f32_mut();
            xbp[..dim].copy_from_slice(&xp[(step * dim)..((step + 1) * dim)]);
            xbp[dim..(2 * dim)].copy_from_slice(&xp[((step + 5) * dim)..((step + 6) * dim)]);
        }
        let sp = SconvParam {
            rows: 2,
            dim: dim as u32,
            ring_rows: ring_rows as u32,
            pos0: 0,
            round: 0,
        };
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        run_op(
            &mut cmd,
            k_stb,
            &[xb.as_buf(), tgt.as_buf(), w_st.as_buf(), yb.as_buf()],
            &sp,
            [gx, 2, 1],
            [64, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);
        let ybp = yb.as_f32();
        let ysp = y_st.as_f32();
        for (&got, &expected) in ybp[..dim]
            .iter()
            .zip(ysp[(step * dim)..((step + 1) * dim)].iter())
        {
            bat_err = bat_err.max((got - expected).abs());
        }
    }
    checks.check_err("ink2_sconv_static_batched", bat_err, TOL_F32);

    r0.as_u8_mut().fill(0);
    r1.as_u8_mut().fill(0);
    let mut bat_dy_err = 0.0f32;
    for step in 0..5usize {
        {
            let tp = tgt.as_slice_mut::<SconvTarget>();
            tp[0].pos = step as u32;
            tp[1].pos = step as u32;
        }
        {
            let xp = x_all.as_f32();
            let xbp = xb.as_f32_mut();
            xbp[..dim].copy_from_slice(&xp[(step * dim)..((step + 1) * dim)]);
            xbp[dim..(2 * dim)].copy_from_slice(&xp[((step + 5) * dim)..((step + 6) * dim)]);
        }
        {
            let dwp = dyn_all.as_f32();
            let dbp = db.as_f32_mut();
            dbp[..dyn_row].copy_from_slice(&dwp[(step * dyn_row)..((step + 1) * dyn_row)]);
            dbp[dyn_row..(2 * dyn_row)]
                .copy_from_slice(&dwp[((step + 5) * dyn_row)..((step + 6) * dyn_row)]);
        }
        let sp = SconvParam {
            rows: 2,
            dim: dim as u32,
            ring_rows: ring_rows as u32,
            pos0: 0,
            round: 1,
        };
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        run_op(
            &mut cmd,
            k_dyb,
            &[
                xb.as_buf(),
                tgt.as_buf(),
                w_dy_st.as_buf(),
                db.as_buf(),
                yb.as_buf(),
            ],
            &sp,
            [gx, 2, 1],
            [64, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);
        let ybp = yb.as_f32();
        let ydp = y_dy.as_f32();
        for (&got, &expected) in ybp[..dim]
            .iter()
            .zip(ydp[(step * dim)..((step + 1) * dim)].iter())
        {
            bat_dy_err = bat_dy_err.max((got - expected).abs());
        }
    }
    checks.check_err("ink2_sconv_dynamic_batched", bat_dy_err, TOL_F32);
}

/// Tests BF16 Q/K/V/R prep, decode attention, prefill attention, ring wrap, and log scaling.
fn test_attention(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_prep = find_kernel(gpu, c"ink2_qkvr_prep");
    let k_part = find_kernel(gpu, c"ink2_attend_part_rel");
    let k_comb = find_kernel(gpu, c"ink2_attend_combine");
    let k_pref = find_kernel(gpu, c"ink2_attend_prefill_rel");

    let mut rng = 0x55aa_55aau32;
    let past = 70u32;
    let qrows = 73u32;
    let total = past + qrows;
    let q_stride = qrows.next_multiple_of(Q_PAD);
    let nparts = 4u32;

    let past_us = past as usize;
    let qrows_us = qrows as usize;
    let total_us = total as usize;
    let q_stride_us = q_stride as usize;
    let nparts_us = nparts as usize;

    let mut q_in = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let mut k_in = TestBuf::alloc(gpu, slot, qrows_us * KV_DIM_US * size_of::<f32>());
    let mut v_in = TestBuf::alloc(gpu, slot, qrows_us * KV_DIM_US * size_of::<f32>());
    let mut r_in = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut q_sc = TestBuf::alloc(gpu, slot, Q_DIM_US * size_of::<f32>());
    let mut r_sc = TestBuf::alloc(gpu, slot, HEADS_US * D_REL_US * size_of::<f32>());
    let mut rel_proj_t = TestBuf::alloc(gpu, slot, REL_EXTENT_US * D_REL_US * size_of::<u16>());
    let mut q_hm = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * q_stride_us * HEAD_DIM_US * size_of::<u16>(),
    );
    let mut k_cache = TestBuf::alloc(gpu, slot, total_us * KV_DIM_US * size_of::<u16>());
    let mut v_cache = TestBuf::alloc(gpu, slot, total_us * KV_DIM_US * size_of::<u16>());
    let r_out = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut sink = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * size_of::<f32>());
    let mut gate = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let part = TestBuf::alloc(
        gpu,
        slot,
        qrows_us * HEADS_US * nparts_us * PART_FLOATS * size_of::<f32>(),
    );
    let out_dec = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let out_pref = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let dummy_tgt = TestBuf::alloc(gpu, slot, size_of::<KvTarget>());

    for val in q_in.as_f32_mut() {
        *val = rng_f32(&mut rng) * 4.0;
    }
    {
        let kip = k_in.as_f32_mut();
        let vip = v_in.as_f32_mut();
        for i in 0..(qrows_us * KV_DIM_US) {
            kip[i] = rng_f32(&mut rng) * 4.0;
            vip[i] = rng_f32(&mut rng) * 2.0;
        }
    }
    for val in r_in.as_f32_mut() {
        *val = rng_f32(&mut rng) * 3.0;
    }
    for val in q_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    for val in r_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    {
        let rpp = rel_proj_t.as_u16_mut();
        for k in 0..D_REL_US {
            for d in 0..REL_EXTENT_US {
                rpp[d * D_REL_US + k] = f32_to_bf16(rng_f32(&mut rng) * 0.2);
            }
        }
    }
    {
        let kcp = k_cache.as_u16_mut();
        let vcp = v_cache.as_u16_mut();
        for i in 0..(past_us * KV_DIM_US) {
            kcp[i] = f32_to_bf16(rng_f32(&mut rng) * 1.2);
            vcp[i] = f32_to_bf16(rng_f32(&mut rng) * 1.2);
        }
    }
    for val in sink.as_f32_mut() {
        *val = rng_f32(&mut rng) * 2.0;
    }
    for val in gate.as_f32_mut() {
        *val = rng_f32(&mut rng) * 2.0;
    }
    q_hm.as_u8_mut().fill(0);

    let qp = QkvrParam {
        rows: qrows,
        q_stride,
        pos0: past,
        is_global: 1,
        ..QkvrParam::default()
    };
    let adp = AttendDecodeParam {
        rows: qrows,
        q_stride,
        pos0: past,
        nparts,
        part_stride: nparts,
        ..AttendDecodeParam::default()
    };
    let app = AttendPrefillParam {
        rows: qrows,
        q_stride,
        pos0: past,
        ..AttendPrefillParam::default()
    };

    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_cache.as_buf(),
            v_cache.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            k_cache.as_buf(),
            v_cache.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &adp,
        [KV_HEADS, nparts, qrows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_dec.as_buf(),
        ],
        &adp,
        [HEADS, qrows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref,
        &[
            q_hm.as_buf(),
            k_cache.as_buf(),
            v_cache.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_pref.as_buf(),
        ],
        &app,
        [qrows.div_ceil(PREFILL_Q_GROUP) * HEADS, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    {
        let qip = q_in.as_f32();
        let rip = r_in.as_f32();
        let qsp = q_sc.as_f32();
        let rsp = r_sc.as_f32();
        let rpp = rel_proj_t.as_u16();
        let kcp = k_cache.as_u16();
        let vcp = v_cache.as_u16();
        let skp = sink.as_f32();
        let gtp = gate.as_f32();
        let qhmp = q_hm.as_u16();
        let rop = r_out.as_f32();
        let odp = out_dec.as_f32();
        let opp = out_pref.as_f32();

        let mut prep_err = 0.0f32;
        for r in 0..qrows_us {
            let pos = past_us + r;
            let tau = 1.0 + LOG_ALPHA * ((pos + 1) as f32 / LOG_FLOOR).max(1.0).ln();
            for h in 0..HEADS_US {
                let mut sq = 0.0f64;
                let mut tmp = [0.0f32; HEAD_DIM_US];
                for (d, slot_t) in tmp.iter_mut().enumerate() {
                    let v = qip[r * Q_DIM_US + h * HEAD_DIM_US + d] * qsp[h * HEAD_DIM_US + d];
                    *slot_t = v;
                    let vf = f64::from(v);
                    sq += vf * vf;
                }
                let s = (QK_CLIP / ((sq as f32).sqrt() + CLIP_EPS)).min(1.0);
                for (d, &tv) in tmp.iter().enumerate() {
                    let expected = bf_round(bf_round(tv * s) * tau);
                    let got = bf16_to_f32(qhmp[(h * q_stride_us + r) * HEAD_DIM_US + d]);
                    prep_err = prep_err.max((got - expected).abs());
                }
                let mut rsq = 0.0f64;
                let mut rtmp = [0.0f32; D_REL_US];
                for (d, slot_r) in rtmp.iter_mut().enumerate() {
                    let v = rip[(r * HEADS_US + h) * D_REL_US + d] * rsp[h * D_REL_US + d];
                    *slot_r = v;
                    let vf = f64::from(v);
                    rsq += vf * vf;
                }
                let rs = (REL_CLIP / ((rsq as f32).sqrt() + CLIP_EPS)).min(1.0);
                for (d, &rv) in rtmp.iter().enumerate() {
                    let expected = bf_round(bf_round(rv * rs) * tau);
                    prep_err =
                        prep_err.max((rop[(r * HEADS_US + h) * D_REL_US + d] - expected).abs());
                }
            }
        }
        checks.check_err("ink2_qkvr_prep", prep_err, TOL_F32);

        let mut dec_err = 0.0f32;
        let mut pref_err = 0.0f32;
        let mut sc = [0.0f32; 160];
        for r in 0..qrows_us {
            let qpos = past_us + r;
            for h in 0..HEADS_US {
                let kvh = h / GQA_US;
                let mut mx = skp[r * HEADS_US + h];
                for (j, slot_s) in sc[..=qpos].iter_mut().enumerate() {
                    let mut dotv = 0.0f64;
                    for d in 0..HEAD_DIM_US {
                        let qv = bf16_to_f32(qhmp[(h * q_stride_us + r) * HEAD_DIM_US + d]);
                        let kv = bf16_to_f32(kcp[j * KV_DIM_US + kvh * HEAD_DIM_US + d]);
                        dotv += f64::from(qv) * f64::from(kv);
                    }
                    let mut val = (dotv as f32) * scale;
                    let dist = qpos - j;
                    if dist < REL_EXTENT_US {
                        let mut rb = 0.0f32;
                        for k in 0..D_REL_US {
                            rb += rop[(r * HEADS_US + h) * D_REL_US + k]
                                * bf16_to_f32(rpp[dist * D_REL_US + k]);
                        }
                        val += rb;
                    }
                    *slot_s = val;
                    mx = mx.max(val);
                }
                let mut denom = (skp[r * HEADS_US + h] - mx).exp();
                for slot_s in &mut sc[..=qpos] {
                    *slot_s = (*slot_s - mx).exp();
                    denom += *slot_s;
                }
                for d in 0..HEAD_DIM_US {
                    let mut acc = 0.0f32;
                    for (j, &sv) in sc[..=qpos].iter().enumerate() {
                        acc += sv * bf16_to_f32(vcp[j * KV_DIM_US + kvh * HEAD_DIM_US + d]);
                    }
                    let v = bf_round(acc / denom);
                    let g = gtp[r * Q_DIM_US + h * HEAD_DIM_US + d];
                    let expected = bf_round(v * cpu_sigm(g));
                    let idx = r * Q_DIM_US + h * HEAD_DIM_US + d;
                    dec_err = dec_err.max((odp[idx] - expected).abs());
                    pref_err = pref_err.max((opp[idx] - expected).abs());
                }
            }
        }
        checks.check_err("ink2_attend_decode global", dec_err, TOL_ATTN);
        checks.check_err("ink2_attend_prefill global", pref_err, TOL_ATTN);
    }

    // Sliding window with multi-tile ring wrap-around and NaN in unused slots.
    let ring_rows = WINDOW + 96;
    let sw_pos0 = 1130u32;
    let sw_rows = 73u32;
    let sw_qstride = sw_rows.next_multiple_of(Q_PAD);
    let ring_us = ring_rows as usize;
    let sw_rows_us = sw_rows as usize;
    let sw_qstride_us = sw_qstride as usize;

    let mut sw_k = TestBuf::alloc(gpu, slot, ring_us * KV_DIM_US * size_of::<u16>());
    let mut sw_v = TestBuf::alloc(gpu, slot, ring_us * KV_DIM_US * size_of::<u16>());
    {
        let swkp = sw_k.as_u16_mut();
        let swvp = sw_v.as_u16_mut();
        for i in 0..(ring_us * KV_DIM_US) {
            swkp[i] = f32_to_bf16(rng_f32(&mut rng) * 0.8);
            swvp[i] = f32_to_bf16(rng_f32(&mut rng) * 0.8);
        }
        let unused_lo = ((sw_pos0 + sw_rows) % ring_rows) as usize;
        let unused_hi = ((sw_pos0 + 1 - WINDOW) % ring_rows) as usize;
        for sl in unused_lo..unused_hi {
            swkp[(sl * KV_DIM_US)..((sl + 1) * KV_DIM_US)].fill(BF16_QNAN);
            swvp[(sl * KV_DIM_US)..((sl + 1) * KV_DIM_US)].fill(BF16_QNAN);
        }
    }

    let sw_qp = QkvrParam {
        rows: sw_rows,
        q_stride: sw_qstride,
        pos0: sw_pos0,
        ring_rows,
        ..QkvrParam::default()
    };
    let sw_adp = AttendDecodeParam {
        rows: sw_rows,
        q_stride: sw_qstride,
        pos0: sw_pos0,
        ring_rows,
        window: WINDOW,
        nparts,
        part_stride: nparts,
        ..AttendDecodeParam::default()
    };
    let sw_app = AttendPrefillParam {
        rows: sw_rows,
        q_stride: sw_qstride,
        pos0: sw_pos0,
        ring_rows,
        window: WINDOW,
        ..AttendPrefillParam::default()
    };

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            sw_k.as_buf(),
            sw_v.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &sw_qp,
        [QKVR_HEADS, sw_rows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            sw_k.as_buf(),
            sw_v.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &sw_adp,
        [KV_HEADS, nparts, sw_rows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_dec.as_buf(),
        ],
        &sw_adp,
        [HEADS, sw_rows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref,
        &[
            q_hm.as_buf(),
            sw_k.as_buf(),
            sw_v.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_pref.as_buf(),
        ],
        &sw_app,
        [sw_rows.div_ceil(PREFILL_Q_GROUP) * HEADS, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let odp = out_dec.as_f32();
        let opp = out_pref.as_f32();
        let mut sw_diff = 0.0f32;
        for (&a, &b) in odp.iter().zip(opp.iter()) {
            sw_diff = sw_diff.max((a - b).abs());
        }
        checks.check_err("sliding decode vs prefill (ring wrap)", sw_diff, TOL_ATTN);

        let qhmp = q_hm.as_u16();
        let swkp = sw_k.as_u16();
        let swvp = sw_v.as_u16();
        let rop = r_out.as_f32();
        let rpp = rel_proj_t.as_u16();
        let skp = sink.as_f32();
        let gtp = gate.as_f32();
        let cr = sw_rows_us - 1;
        let ch = 7usize;
        let ckvh = ch / GQA_US;
        let cqpos = sw_pos0 as usize + cr;
        let klo = cqpos + 1 - WINDOW_US;
        let mut sw_sc = [0.0f32; WINDOW_US];
        let mut sw_mx = skp[cr * HEADS_US + ch];
        for (offset, slot_s) in sw_sc.iter_mut().enumerate() {
            let j = klo + offset;
            let sl = j % ring_us;
            let mut dotv = 0.0f64;
            for d in 0..HEAD_DIM_US {
                let qv = bf16_to_f32(qhmp[(ch * sw_qstride_us + cr) * HEAD_DIM_US + d]);
                let kv = bf16_to_f32(swkp[sl * KV_DIM_US + ckvh * HEAD_DIM_US + d]);
                dotv += f64::from(qv) * f64::from(kv);
            }
            let mut val = (dotv as f32) * scale;
            let dist = cqpos - j;
            for k in 0..D_REL_US {
                val += rop[(cr * HEADS_US + ch) * D_REL_US + k]
                    * bf16_to_f32(rpp[dist * D_REL_US + k]);
            }
            *slot_s = val;
            sw_mx = sw_mx.max(val);
        }
        let mut sw_den = (skp[cr * HEADS_US + ch] - sw_mx).exp();
        for slot_s in &mut sw_sc {
            *slot_s = (*slot_s - sw_mx).exp();
            sw_den += *slot_s;
        }
        let mut sw_cpu_err = 0.0f32;
        for d in 0..HEAD_DIM_US {
            let mut acc = 0.0f32;
            for (offset, &sv) in sw_sc.iter().enumerate() {
                let sl = (klo + offset) % ring_us;
                acc += sv * bf16_to_f32(swvp[sl * KV_DIM_US + ckvh * HEAD_DIM_US + d]);
            }
            let expected = bf_round(
                bf_round(acc / sw_den) * cpu_sigm(gtp[cr * Q_DIM_US + ch * HEAD_DIM_US + d]),
            );
            let got = odp[cr * Q_DIM_US + ch * HEAD_DIM_US + d];
            sw_cpu_err = sw_cpu_err.max((got - expected).abs());
        }
        checks.check_err("sliding wrapped CPU ref", sw_cpu_err, TOL_ATTN);
    }

    // Verify global log scaling tau > 1 at pos = 16384.
    let hi_qp = QkvrParam {
        rows: 1,
        q_stride: Q_PAD,
        pos0: 16_384,
        ring_rows,
        is_global: 1,
        ..QkvrParam::default()
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            sw_k.as_buf(),
            sw_v.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &hi_qp,
        [QKVR_HEADS, 1, 1],
        [QKVR_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let tau_hi = 1.0 + LOG_ALPHA * (16_385.0f32 / LOG_FLOOR).ln();
    let qip = q_in.as_f32();
    let qsp = q_sc.as_f32();
    let qhmp = q_hm.as_u16();
    let mut hi_err = 0.0f32;
    for h in 0..HEADS_US {
        let mut sq = 0.0f64;
        let mut tmp = [0.0f32; HEAD_DIM_US];
        for (d, slot_t) in tmp.iter_mut().enumerate() {
            let v = qip[h * HEAD_DIM_US + d] * qsp[h * HEAD_DIM_US + d];
            *slot_t = v;
            let vf = f64::from(v);
            sq += vf * vf;
        }
        let s = (QK_CLIP / ((sq as f32).sqrt() + CLIP_EPS)).min(1.0);
        for (d, &tv) in tmp.iter().enumerate() {
            let expected = bf_round(bf_round(tv * s) * tau_hi);
            let got = bf16_to_f32(qhmp[h * (Q_PAD as usize) * HEAD_DIM_US + d]);
            hi_err = hi_err.max((got - expected).abs());
        }
    }
    checks.check_err("global log-scaling tau at pos 16384", hi_err, TOL_F32);
}

/// Tests FP8 KV prep, decode, multi-slab global prefill, sliding wrap, batching, and timing.
fn test_attention_fp8(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_prep = find_kernel(gpu, c"ink2_qkvr_prep_fp8");
    let k_prep_bf = find_kernel(gpu, c"ink2_qkvr_prep");
    let k_part = find_kernel(gpu, c"ink2_attend_part_fp8_rel");
    let k_part_bf = find_kernel(gpu, c"ink2_attend_part_rel");
    let k_comb = find_kernel(gpu, c"ink2_attend_combine");
    let k_deq = find_kernel(gpu, c"ink2_fp8_dequant_kv");
    let k_slab = find_kernel(gpu, c"ink2_attend_prefill_slab_rel");
    let k_pref_bf = find_kernel(gpu, c"ink2_attend_prefill_rel");

    let mut rng = 0x9182_7364u32;
    let past = 70u32;
    let qrows = 73u32;
    let total = past + qrows;
    let q_stride = qrows.next_multiple_of(Q_PAD);
    let nparts = 4u32;
    let slab_cap = 2048u32;

    let past_us = past as usize;
    let qrows_us = qrows as usize;
    let total_us = total as usize;
    let q_stride_us = q_stride as usize;
    let nparts_us = nparts as usize;

    let mut q_in = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let mut k_in = TestBuf::alloc(gpu, slot, qrows_us * KV_DIM_US * size_of::<f32>());
    let mut v_in = TestBuf::alloc(gpu, slot, qrows_us * KV_DIM_US * size_of::<f32>());
    let mut r_in = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut q_sc = TestBuf::alloc(gpu, slot, Q_DIM_US * size_of::<f32>());
    let mut r_sc = TestBuf::alloc(gpu, slot, HEADS_US * D_REL_US * size_of::<f32>());
    let mut rel_proj_t = TestBuf::alloc(gpu, slot, REL_EXTENT_US * D_REL_US * size_of::<u16>());
    let mut q_hm = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * q_stride_us * HEAD_DIM_US * size_of::<u16>(),
    );
    let mut k_fp8 = TestBuf::alloc(gpu, slot, total_us * FP8_KV_ROW_BYTES);
    let mut v_fp8 = TestBuf::alloc(gpu, slot, total_us * FP8_KV_ROW_BYTES);
    let mut k_bf = TestBuf::alloc(gpu, slot, total_us * KV_DIM_US * size_of::<u16>());
    let mut v_bf = TestBuf::alloc(gpu, slot, total_us * KV_DIM_US * size_of::<u16>());
    let deq_k = TestBuf::alloc(
        gpu,
        slot,
        (slab_cap as usize) * KV_DIM_US * size_of::<u16>(),
    );
    let deq_v = TestBuf::alloc(
        gpu,
        slot,
        (slab_cap as usize) * KV_DIM_US * size_of::<u16>(),
    );
    let slab_ml = TestBuf::alloc(gpu, slot, 512 * HEADS_US * 2 * size_of::<f32>());
    let r_out = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut sink = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * size_of::<f32>());
    let mut gate = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let part = TestBuf::alloc(
        gpu,
        slot,
        qrows_us * HEADS_US * nparts_us * PART_FLOATS * size_of::<f32>(),
    );
    let out_dec = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let out_pref = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let out_bf = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let dummy_tgt = TestBuf::alloc(gpu, slot, size_of::<KvTarget>());

    for val in q_in.as_f32_mut() {
        *val = rng_f32(&mut rng) * 4.0;
    }
    {
        let kip = k_in.as_f32_mut();
        let vip = v_in.as_f32_mut();
        for i in 0..(qrows_us * KV_DIM_US) {
            kip[i] = rng_f32(&mut rng) * 4.0;
            vip[i] = rng_f32(&mut rng) * 2.0;
        }
        // Force row 0 head 0 of K and V to exact zeros to verify zero-amax handling.
        kip[..HEAD_DIM_US].fill(0.0);
        vip[..HEAD_DIM_US].fill(0.0);
    }
    for val in r_in.as_f32_mut() {
        *val = rng_f32(&mut rng) * 3.0;
    }
    for val in q_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    for val in r_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    {
        let rpp = rel_proj_t.as_u16_mut();
        for k in 0..D_REL_US {
            for d in 0..REL_EXTENT_US {
                rpp[d * D_REL_US + k] = f32_to_bf16(rng_f32(&mut rng) * 0.2);
            }
        }
    }
    {
        let kbfp = k_bf.as_u16_mut();
        let vbfp = v_bf.as_u16_mut();
        let kfp = k_fp8.as_u8_mut();
        let vfp = v_fp8.as_u8_mut();
        for j in 0..past_us {
            for kh in 0..KV_HEADS_US {
                let mut khv = [0.0f32; HEAD_DIM_US];
                let mut vhv = [0.0f32; HEAD_DIM_US];
                for d in 0..HEAD_DIM_US {
                    khv[d] = rng_f32(&mut rng) * 1.2;
                    vhv[d] = rng_f32(&mut rng) * 1.2;
                    let idx = j * KV_DIM_US + kh * HEAD_DIM_US + d;
                    kbfp[idx] = f32_to_bf16(khv[d]);
                    vbfp[idx] = f32_to_bf16(vhv[d]);
                }
                fp8_kv_pack_head(kfp, j, kh, &khv);
                fp8_kv_pack_head(vfp, j, kh, &vhv);
            }
        }
    }
    for val in sink.as_f32_mut() {
        *val = rng_f32(&mut rng) * 2.0;
    }
    for val in gate.as_f32_mut() {
        *val = rng_f32(&mut rng) * 2.0;
    }
    q_hm.as_u8_mut().fill(0);

    let qp = QkvrParam {
        rows: qrows,
        q_stride,
        pos0: past,
        is_global: 1,
        ..QkvrParam::default()
    };
    let adp = AttendDecodeParam {
        rows: qrows,
        q_stride,
        pos0: past,
        nparts,
        part_stride: nparts,
        ..AttendDecodeParam::default()
    };
    let app = AttendPrefillParam {
        rows: qrows,
        q_stride,
        pos0: past,
        ..AttendPrefillParam::default()
    };
    // 3-slab split exercises skip+finalize for Q-tile 0 on slab 2.
    let slabs = [[0u32, 64], [64, 72], [136, total - 136]];
    let qt_grid = qrows.div_ceil(PREFILL_Q_GROUP) * HEADS;

    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep_bf,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_bf.as_buf(),
            v_bf.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref_bf,
        &[
            q_hm.as_buf(),
            k_bf.as_buf(),
            v_bf.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_bf.as_buf(),
        ],
        &app,
        [qt_grid, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_fp8.as_buf(),
            v_fp8.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            k_fp8.as_buf(),
            v_fp8.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &adp,
        [KV_HEADS, nparts, qrows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_dec.as_buf(),
        ],
        &adp,
        [HEADS, qrows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    for (si, &[k_start, k_count]) in slabs.iter().enumerate() {
        let dp = Fp8DequantParam {
            start_row: k_start,
            n_rows: k_count,
            page_shift: 0,
            k_slice_off: 0,
            v_slice_off: 0,
        };
        let sp = AttendSlabParam {
            rows: qrows,
            q_stride,
            pos0: past,
            k_start,
            k_count,
            is_first: u32::from(si == 0),
            is_last: u32::from(si == 2),
        };
        run_op(
            &mut cmd,
            k_deq,
            &[
                k_fp8.as_buf(),
                v_fp8.as_buf(),
                deq_k.as_buf(),
                deq_v.as_buf(),
            ],
            &dp,
            [k_count, 1, 1],
            [ROW_THREADS, 1, 1],
        );
        run_op(
            &mut cmd,
            k_slab,
            &[
                q_hm.as_buf(),
                deq_k.as_buf(),
                deq_v.as_buf(),
                r_out.as_buf(),
                rel_proj_t.as_buf(),
                sink.as_buf(),
                gate.as_buf(),
                out_pref.as_buf(),
                slab_ml.as_buf(),
            ],
            &sp,
            [qt_grid, 1, 1],
            [PREFILL_THREADS, 1, 1],
        );
    }
    commit_and_sync(gpu, &mut cmd);

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    {
        let kip = k_in.as_f32();
        let vip = v_in.as_f32();
        let kfp = k_fp8.as_u8();
        let vfp = v_fp8.as_u8();
        let mut no_nan = true;
        let mut zero_head_ok = true;
        let mut kv_rel_err = 0.0f32;
        for r in 0..qrows_us {
            let sl = past_us + r;
            let row_off = sl * FP8_KV_ROW_BYTES;
            let kr = &kfp[row_off..(row_off + FP8_KV_ROW_BYTES)];
            let vr = &vfp[row_off..(row_off + FP8_KV_ROW_BYTES)];
            for i in 0..KV_DIM_US {
                if (kr[i] & 0x7f) == 0x7f || (vr[i] & 0x7f) == 0x7f {
                    no_nan = false;
                }
            }
            for kh in 0..KV_HEADS_US {
                let base = r * KV_DIM_US + kh * HEAD_DIM_US;
                let mut ksq = 0.0f64;
                let mut vsq = 0.0f64;
                for d in 0..HEAD_DIM_US {
                    let kv = f64::from(kip[base + d]);
                    let vv = f64::from(vip[base + d]);
                    ksq += kv * kv;
                    vsq += vv * vv;
                }
                let ks = (QK_CLIP / ((ksq as f32).sqrt() + CLIP_EPS)).min(1.0);
                let vinv = 1.0f32 / ((vsq / HEAD_DIM as f64) as f32 + RMS_EPS).sqrt();
                let mut kamax = 0.0f32;
                let mut vamax = 0.0f32;
                for d in 0..HEAD_DIM_US {
                    kamax = kamax.max((kip[base + d] * ks).abs());
                    vamax = vamax.max((vip[base + d] * vinv).abs());
                }
                if r == 0 && kh == 0 {
                    let ks16 =
                        u16::from_ne_bytes([kr[FP8_KV_SCALES_OFF], kr[FP8_KV_SCALES_OFF + 1]]);
                    let vs16 =
                        u16::from_ne_bytes([vr[FP8_KV_SCALES_OFF], vr[FP8_KV_SCALES_OFF + 1]]);
                    if ks16 != 0
                        || vs16 != 0
                        || kr[..HEAD_DIM_US].iter().any(|&b| b != 0)
                        || vr[..HEAD_DIM_US].iter().any(|&b| b != 0)
                    {
                        zero_head_ok = false;
                    }
                    continue;
                }
                for d in 0..HEAD_DIM_US {
                    let rk = kip[base + d] * ks;
                    let rv = vip[base + d] * vinv;
                    let gk = fp8_kv_get(kfp, sl, kh, d);
                    let gv = fp8_kv_get(vfp, sl, kh, d);
                    kv_rel_err = kv_rel_err.max((gk - rk).abs() / kamax.max(1e-6));
                    kv_rel_err = kv_rel_err.max((gv - rv).abs() / vamax.max(1e-6));
                }
            }
        }
        checks.check(no_nan, "ink2_qkvr_prep_fp8 never emits FP8 NaN codes");
        checks.check(
            zero_head_ok,
            "ink2_qkvr_prep_fp8 encodes all-zero head to 0",
        );
        checks.check_err(
            "ink2_qkvr_prep_fp8 relative quantization error",
            kv_rel_err,
            TOL_FP8_REL,
        );

        let qhmp = q_hm.as_u16();
        let rop = r_out.as_f32();
        let rpp = rel_proj_t.as_u16();
        let skp = sink.as_f32();
        let gtp = gate.as_f32();
        let odp = out_dec.as_f32();
        let opp = out_pref.as_f32();
        let obp = out_bf.as_f32();
        let mut dec_err = 0.0f32;
        let mut pref_err = 0.0f32;
        let mut vs_bf_err = 0.0f32;
        let mut sc = [0.0f32; 160];
        for r in 0..qrows_us {
            let qpos = past_us + r;
            for h in 0..HEADS_US {
                let kvh = h / GQA_US;
                let mut mx = skp[r * HEADS_US + h];
                for (j, slot_s) in sc[..=qpos].iter_mut().enumerate() {
                    let mut dotv = 0.0f64;
                    for d in 0..HEAD_DIM_US {
                        let qv = bf16_to_f32(qhmp[(h * q_stride_us + r) * HEAD_DIM_US + d]);
                        dotv += f64::from(qv) * f64::from(fp8_kv_get(kfp, j, kvh, d));
                    }
                    let mut val = (dotv as f32) * scale;
                    let dist = qpos - j;
                    if dist < REL_EXTENT_US {
                        let mut rb = 0.0f32;
                        for k in 0..D_REL_US {
                            rb += rop[(r * HEADS_US + h) * D_REL_US + k]
                                * bf16_to_f32(rpp[dist * D_REL_US + k]);
                        }
                        val += rb;
                    }
                    *slot_s = val;
                    mx = mx.max(val);
                }
                let mut denom = (skp[r * HEADS_US + h] - mx).exp();
                for slot_s in &mut sc[..=qpos] {
                    *slot_s = (*slot_s - mx).exp();
                    denom += *slot_s;
                }
                for d in 0..HEAD_DIM_US {
                    let mut acc = 0.0f32;
                    for (j, &sv) in sc[..=qpos].iter().enumerate() {
                        acc += sv * fp8_kv_get(vfp, j, kvh, d);
                    }
                    let v = bf_round(acc / denom);
                    let expected = bf_round(v * cpu_sigm(gtp[r * Q_DIM_US + h * HEAD_DIM_US + d]));
                    let idx = r * Q_DIM_US + h * HEAD_DIM_US + d;
                    dec_err = dec_err.max((odp[idx] - expected).abs());
                    pref_err = pref_err.max((opp[idx] - expected).abs());
                    vs_bf_err = vs_bf_err.max((opp[idx] - obp[idx]).abs());
                }
            }
        }
        checks.check_err("ink2_attend_part_fp8_rel global", dec_err, TOL_ATTN);
        checks.check_err(
            "ink2_attend_prefill_slab_rel global (3 slabs)",
            pref_err,
            TOL_ATTN,
        );
        checks.check_err("FP8 vs BF16 global attention", vs_bf_err, TOL_FP8_VS_BF16);
    }

    // Sliding window with ring wrap-around and NaN sentinels in unused slots.
    let ring_rows = WINDOW + 96;
    let sw_pos0 = 1130u32;
    let sw_rows = 73u32;
    let sw_qstride = sw_rows.next_multiple_of(Q_PAD);
    let ring_us = ring_rows as usize;
    let mut sw_k = TestBuf::alloc(gpu, slot, ring_us * FP8_KV_ROW_BYTES);
    let mut sw_v = TestBuf::alloc(gpu, slot, ring_us * FP8_KV_ROW_BYTES);
    {
        let swkp = sw_k.as_u8_mut();
        let swvp = sw_v.as_u8_mut();
        for sl in 0..ring_us {
            for kh in 0..KV_HEADS_US {
                let mut khv = [0.0f32; HEAD_DIM_US];
                let mut vhv = [0.0f32; HEAD_DIM_US];
                for d in 0..HEAD_DIM_US {
                    khv[d] = rng_f32(&mut rng) * 0.8;
                    vhv[d] = rng_f32(&mut rng) * 0.8;
                }
                fp8_kv_pack_head(swkp, sl, kh, &khv);
                fp8_kv_pack_head(swvp, sl, kh, &vhv);
            }
        }
        let unused_lo = ((sw_pos0 + sw_rows) % ring_rows) as usize;
        let unused_hi = ((sw_pos0 + 1 - WINDOW) % ring_rows) as usize;
        let hnan = FP16_QNAN.to_ne_bytes();
        for sl in unused_lo..unused_hi {
            let off = sl * FP8_KV_ROW_BYTES;
            let kr = &mut swkp[off..(off + FP8_KV_ROW_BYTES)];
            let vr = &mut swvp[off..(off + FP8_KV_ROW_BYTES)];
            kr[..KV_DIM_US].fill(0x7f);
            vr[..KV_DIM_US].fill(0x7f);
            for kh in 0..KV_HEADS_US {
                let sc_off = FP8_KV_SCALES_OFF + kh * 2;
                kr[sc_off..(sc_off + 2)].copy_from_slice(&hnan);
                vr[sc_off..(sc_off + 2)].copy_from_slice(&hnan);
            }
        }
    }

    let sw_qp = QkvrParam {
        rows: sw_rows,
        q_stride: sw_qstride,
        pos0: sw_pos0,
        ring_rows,
        ..QkvrParam::default()
    };
    let sw_adp = AttendDecodeParam {
        rows: sw_rows,
        q_stride: sw_qstride,
        pos0: sw_pos0,
        ring_rows,
        window: WINDOW,
        nparts,
        part_stride: nparts,
        ..AttendDecodeParam::default()
    };
    let sw_app = AttendPrefillParam {
        rows: sw_rows,
        q_stride: sw_qstride,
        pos0: sw_pos0,
        ring_rows,
        window: WINDOW,
        ..AttendPrefillParam::default()
    };
    let sw_dp = Fp8DequantParam {
        start_row: 0,
        n_rows: ring_rows,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            sw_k.as_buf(),
            sw_v.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &sw_qp,
        [QKVR_HEADS, sw_rows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            sw_k.as_buf(),
            sw_v.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &sw_adp,
        [KV_HEADS, nparts, sw_rows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_dec.as_buf(),
        ],
        &sw_adp,
        [HEADS, sw_rows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_deq,
        &[sw_k.as_buf(), sw_v.as_buf(), deq_k.as_buf(), deq_v.as_buf()],
        &sw_dp,
        [ring_rows, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref_bf,
        &[
            q_hm.as_buf(),
            deq_k.as_buf(),
            deq_v.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_pref.as_buf(),
        ],
        &sw_app,
        [sw_rows.div_ceil(PREFILL_Q_GROUP) * HEADS, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let odp = out_dec.as_f32();
        let opp = out_pref.as_f32();
        let mut sw_diff = 0.0f32;
        let mut sw_finite = true;
        for (&a, &b) in odp.iter().zip(opp.iter()) {
            if !a.is_finite() || !b.is_finite() {
                sw_finite = false;
            }
            sw_diff = sw_diff.max((a - b).abs());
        }
        checks.check(
            sw_finite,
            "sliding FP8 decode and prefill outputs are finite",
        );
        checks.check_err(
            "sliding FP8 decode vs prefill (ring wrap)",
            sw_diff,
            TOL_ATTN,
        );
    }

    // Batched multi-state FP8 prep + decode across 2 resident states.
    k_fp8.mark_resident();
    v_fp8.mark_resident();
    sw_k.mark_resident();
    sw_v.mark_resident();
    // SAFETY: `gpu` is live.
    unsafe { gpu_commit_residency(gpu) };

    let mut btgt = TestBuf::alloc(gpu, slot, 2 * size_of::<KvTarget>());
    let bt_vals = [
        KvTarget {
            k: k_fp8.gpu_addr(),
            v: v_fp8.gpu_addr(),
            pos: past + 2,
            ring_rows: 0,
        },
        KvTarget {
            k: sw_k.gpu_addr(),
            v: sw_v.gpu_addr(),
            pos: sw_pos0 + 5,
            ring_rows,
        },
    ];
    btgt.as_slice_mut::<KvTarget>().copy_from_slice(&bt_vals);
    let bqp = QkvrParam {
        rows: 2,
        q_stride: Q_PAD,
        batched: 1,
        ..QkvrParam::default()
    };
    let badp = AttendDecodeParam {
        rows: 2,
        q_stride: Q_PAD,
        window: WINDOW,
        nparts,
        part_stride: nparts,
        batched: 1,
        ..AttendDecodeParam::default()
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_fp8.as_buf(),
            v_fp8.as_buf(),
            r_out.as_buf(),
            btgt.as_buf(),
        ],
        &bqp,
        [QKVR_HEADS, 2, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            k_fp8.as_buf(),
            v_fp8.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            btgt.as_buf(),
            part.as_buf(),
        ],
        &badp,
        [KV_HEADS, nparts, 2],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_dec.as_buf(),
        ],
        &badp,
        [HEADS, 2, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let kfp = k_fp8.as_u8();
        let vfp = v_fp8.as_u8();
        let swkp = sw_k.as_u8();
        let swvp = sw_v.as_u8();
        let qhmp = q_hm.as_u16();
        let rop = r_out.as_f32();
        let rpp = rel_proj_t.as_u16();
        let skp = sink.as_f32();
        let gtp = gate.as_f32();
        let odp = out_dec.as_f32();
        let mut bat_err = 0.0f32;
        let mut sc = [0.0f32; WINDOW_US];
        for (br, target) in bt_vals.iter().enumerate() {
            let bpos = target.pos as usize;
            let bring = target.ring_rows as usize;
            let (bk, bv) = if br == 0 { (kfp, vfp) } else { (swkp, swvp) };
            let klo = (bpos + 1).saturating_sub(WINDOW_US);
            let span = bpos - klo + 1;
            for h in 0..HEADS_US {
                let kvh = h / GQA_US;
                let mut mx = skp[br * HEADS_US + h];
                for (offset, slot_s) in sc[..span].iter_mut().enumerate() {
                    let j = klo + offset;
                    let sl = if bring != 0 { j % bring } else { j };
                    let mut dotv = 0.0f64;
                    for d in 0..HEAD_DIM_US {
                        let qv = bf16_to_f32(qhmp[(h * (Q_PAD as usize) + br) * HEAD_DIM_US + d]);
                        dotv += f64::from(qv) * f64::from(fp8_kv_get(bk, sl, kvh, d));
                    }
                    let mut val = (dotv as f32) * scale;
                    let dist = bpos - j;
                    if dist < REL_EXTENT_US {
                        for k in 0..D_REL_US {
                            val += rop[(br * HEADS_US + h) * D_REL_US + k]
                                * bf16_to_f32(rpp[dist * D_REL_US + k]);
                        }
                    }
                    *slot_s = val;
                    mx = mx.max(val);
                }
                let mut den = (skp[br * HEADS_US + h] - mx).exp();
                for slot_s in &mut sc[..span] {
                    *slot_s = (*slot_s - mx).exp();
                    den += *slot_s;
                }
                for d in 0..HEAD_DIM_US {
                    let mut acc = 0.0f32;
                    for (offset, &sv) in sc[..span].iter().enumerate() {
                        let j = klo + offset;
                        let sl = if bring != 0 { j % bring } else { j };
                        acc += sv * fp8_kv_get(bv, sl, kvh, d);
                    }
                    let expected = bf_round(
                        bf_round(acc / den) * cpu_sigm(gtp[br * Q_DIM_US + h * HEAD_DIM_US + d]),
                    );
                    bat_err =
                        bat_err.max((odp[br * Q_DIM_US + h * HEAD_DIM_US + d] - expected).abs());
                }
            }
        }
        checks.check_err("batched FP8 prep + attend_part_fp8_rel", bat_err, TOL_ATTN);
    }

    // Isolated kernel timing: BF16 vs FP8 prefill (512@4096) and decode (1@8192).
    let b_rows = 512u32;
    let b_pos0 = 4096u32;
    let b_kv = 8192usize + 1;
    let b_parts = 16u32;
    let b_rows_us = b_rows as usize;
    let mut bq = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * b_rows_us * HEAD_DIM_US * size_of::<u16>(),
    );
    let mut bkb = TestBuf::alloc(gpu, slot, b_kv * KV_DIM_US * size_of::<u16>());
    let mut bvb = TestBuf::alloc(gpu, slot, b_kv * KV_DIM_US * size_of::<u16>());
    let mut bkf = TestBuf::alloc(gpu, slot, b_kv * FP8_KV_ROW_BYTES);
    let mut bvf = TestBuf::alloc(gpu, slot, b_kv * FP8_KV_ROW_BYTES);
    let mut brout = TestBuf::alloc(
        gpu,
        slot,
        b_rows_us * HEADS_US * D_REL_US * size_of::<f32>(),
    );
    let mut bsink = TestBuf::alloc(gpu, slot, b_rows_us * HEADS_US * size_of::<f32>());
    let mut bgate = TestBuf::alloc(gpu, slot, b_rows_us * Q_DIM_US * size_of::<f32>());
    let bout = TestBuf::alloc(gpu, slot, b_rows_us * Q_DIM_US * size_of::<f32>());
    let bpart = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * (b_parts as usize) * PART_FLOATS * size_of::<f32>(),
    );
    bq.as_u8_mut().fill(0);
    bkb.as_u8_mut().fill(0);
    bvb.as_u8_mut().fill(0);
    bkf.as_u8_mut().fill(0);
    bvf.as_u8_mut().fill(0);
    brout.as_u8_mut().fill(0);
    bsink.as_u8_mut().fill(0);
    bgate.as_u8_mut().fill(0);

    let bp = AttendPrefillParam {
        rows: b_rows,
        q_stride: b_rows,
        pos0: b_pos0,
        ..AttendPrefillParam::default()
    };
    let bsw = AttendPrefillParam {
        rows: b_rows,
        q_stride: b_rows,
        pos0: 2048,
        ring_rows: 1040,
        window: WINDOW,
        ..AttendPrefillParam::default()
    };
    let bd = AttendDecodeParam {
        rows: 1,
        q_stride: b_rows,
        pos0: 8192,
        nparts: b_parts,
        part_stride: b_parts,
        ..AttendDecodeParam::default()
    };
    let b_tg = (b_rows / PREFILL_Q_GROUP) * HEADS;
    let mut t_pref_bf = 0.0f64;
    let mut t_pref_fp8 = 0.0f64;
    let mut t_sw_bf = 0.0f64;
    let mut t_sw_fp8 = 0.0f64;
    let mut t_dec_bf = 0.0f64;
    let mut t_dec_fp8 = 0.0f64;

    for it in 0..13 {
        let mut t0 = monotonic_seconds();
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        run_op(
            &mut cmd,
            k_pref_bf,
            &[
                bq.as_buf(),
                bkb.as_buf(),
                bvb.as_buf(),
                brout.as_buf(),
                rel_proj_t.as_buf(),
                bsink.as_buf(),
                bgate.as_buf(),
                bout.as_buf(),
            ],
            &bp,
            [b_tg, 1, 1],
            [PREFILL_THREADS, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);
        if it >= 3 {
            t_pref_bf += monotonic_seconds() - t0;
        }

        t0 = monotonic_seconds();
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        let g_total = b_pos0 + b_rows;
        let mut ks = 0u32;
        while ks < g_total {
            let kc = (g_total - ks).min(slab_cap);
            let dp = Fp8DequantParam {
                start_row: ks,
                n_rows: kc,
                page_shift: 0,
                k_slice_off: 0,
                v_slice_off: 0,
            };
            let sp = AttendSlabParam {
                rows: b_rows,
                q_stride: b_rows,
                pos0: b_pos0,
                k_start: ks,
                k_count: kc,
                is_first: u32::from(ks == 0),
                is_last: u32::from(ks + kc == g_total),
            };
            run_op(
                &mut cmd,
                k_deq,
                &[bkf.as_buf(), bvf.as_buf(), deq_k.as_buf(), deq_v.as_buf()],
                &dp,
                [kc, 1, 1],
                [ROW_THREADS, 1, 1],
            );
            run_op(
                &mut cmd,
                k_slab,
                &[
                    bq.as_buf(),
                    deq_k.as_buf(),
                    deq_v.as_buf(),
                    brout.as_buf(),
                    rel_proj_t.as_buf(),
                    bsink.as_buf(),
                    bgate.as_buf(),
                    bout.as_buf(),
                    slab_ml.as_buf(),
                ],
                &sp,
                [b_tg, 1, 1],
                [PREFILL_THREADS, 1, 1],
            );
            ks += slab_cap;
        }
        commit_and_sync(gpu, &mut cmd);
        if it >= 3 {
            t_pref_fp8 += monotonic_seconds() - t0;
        }

        t0 = monotonic_seconds();
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        run_op(
            &mut cmd,
            k_pref_bf,
            &[
                bq.as_buf(),
                bkb.as_buf(),
                bvb.as_buf(),
                brout.as_buf(),
                rel_proj_t.as_buf(),
                bsink.as_buf(),
                bgate.as_buf(),
                bout.as_buf(),
            ],
            &bsw,
            [b_tg, 1, 1],
            [PREFILL_THREADS, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);
        if it >= 3 {
            t_sw_bf += monotonic_seconds() - t0;
        }

        t0 = monotonic_seconds();
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        let bsw_dp = Fp8DequantParam {
            start_row: 0,
            n_rows: 1040,
            page_shift: 0,
            k_slice_off: 0,
            v_slice_off: 0,
        };
        run_op(
            &mut cmd,
            k_deq,
            &[bkf.as_buf(), bvf.as_buf(), deq_k.as_buf(), deq_v.as_buf()],
            &bsw_dp,
            [1040, 1, 1],
            [ROW_THREADS, 1, 1],
        );
        run_op(
            &mut cmd,
            k_pref_bf,
            &[
                bq.as_buf(),
                deq_k.as_buf(),
                deq_v.as_buf(),
                brout.as_buf(),
                rel_proj_t.as_buf(),
                bsink.as_buf(),
                bgate.as_buf(),
                bout.as_buf(),
            ],
            &bsw,
            [b_tg, 1, 1],
            [PREFILL_THREADS, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);
        if it >= 3 {
            t_sw_fp8 += monotonic_seconds() - t0;
        }

        t0 = monotonic_seconds();
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        run_op(
            &mut cmd,
            k_part_bf,
            &[
                bq.as_buf(),
                bkb.as_buf(),
                bvb.as_buf(),
                brout.as_buf(),
                rel_proj_t.as_buf(),
                dummy_tgt.as_buf(),
                bpart.as_buf(),
            ],
            &bd,
            [KV_HEADS, b_parts, 1],
            [DECODE_THREADS, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);
        if it >= 3 {
            t_dec_bf += monotonic_seconds() - t0;
        }

        t0 = monotonic_seconds();
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        run_op(
            &mut cmd,
            k_part,
            &[
                bq.as_buf(),
                bkf.as_buf(),
                bvf.as_buf(),
                brout.as_buf(),
                rel_proj_t.as_buf(),
                dummy_tgt.as_buf(),
                bpart.as_buf(),
            ],
            &bd,
            [KV_HEADS, b_parts, 1],
            [DECODE_THREADS, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);
        if it >= 3 {
            t_dec_fp8 += monotonic_seconds() - t0;
        }
    }
    println!(
        "timing (10-run mean): global 512@4096 BF16 {:.3} ms vs FP8 {:.3} ms; \
         slide 512@2048 BF16 {:.3} ms vs FP8 {:.3} ms; \
         decode 1@8192 BF16 {:.3} ms vs FP8 {:.3} ms",
        100.0 * t_pref_bf,
        100.0 * t_pref_fp8,
        100.0 * t_sw_bf,
        100.0 * t_sw_fp8,
        100.0 * t_dec_bf,
        100.0 * t_dec_fp8,
    );
}

/// Tests `ink2_route_topk`, NVFP4 and MXFP8 MoE (`mv` and `mm`), and `ink2_moe_combine`.
fn test_router_and_moe(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_route = find_kernel(gpu, c"ink2_route_topk");
    let k_gather = find_kernel(gpu, c"ink2_moe_gather_bf16");
    let k_nv_up_mv = find_kernel(gpu, c"ink2_moe_nvfp4_up_mv");
    let k_nv_dn_mv = find_kernel(gpu, c"ink2_moe_nvfp4_down_mv");
    let k_nv_up_mm = find_kernel(gpu, c"ink2_moe_nvfp4_up_mm");
    let k_nv_dn_mm = find_kernel(gpu, c"ink2_moe_nvfp4_down_mm");
    let k_mx_up_mv = find_kernel(gpu, c"ink2_moe_mxfp8_up_mv");
    let k_mx_dn_mv = find_kernel(gpu, c"ink2_moe_mxfp8_down_mv");
    let k_mx_up_mm = find_kernel(gpu, c"ink2_moe_mxfp8_up_mm");
    let k_mx_dn_mm = find_kernel(gpu, c"ink2_moe_mxfp8_down_mm");
    let k_comb = find_kernel(gpu, c"ink2_moe_combine");

    let mut rng = 0xdead_beefu32;
    let rrows = 4usize;
    let mut rlog = TestBuf::alloc(gpu, slot, rrows * EXPERTS_US * size_of::<f32>());
    let mut rbias = TestBuf::alloc(gpu, slot, EXPERTS_US * size_of::<f32>());
    let rids = TestBuf::alloc(gpu, slot, rrows * TOPK_US * size_of::<u32>());
    let rw = TestBuf::alloc(gpu, slot, rrows * TOPK_US * size_of::<f32>());

    for val in rlog.as_f32_mut() {
        *val = rng_f32(&mut rng) * 3.0;
    }
    for val in rbias.as_f32_mut() {
        *val = rng_f32(&mut rng) * 0.5;
    }
    // Force an exact tie on row 0 between experts 12 and 77.
    {
        let rlp = rlog.as_f32_mut();
        let rbp = rbias.as_f32_mut();
        rlp[12] = 5.0;
        rlp[77] = 5.0;
        rbp[12] = 0.25;
        rbp[77] = 0.25;
    }

    let rp = RouteParam {
        rows: rrows as u32,
        experts: EXPERTS,
        topk: TOPK,
        scale: ROUTE_SCALE,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_route,
        &[rlog.as_buf(), rbias.as_buf(), rids.as_buf(), rw.as_buf()],
        &rp,
        [rrows as u32, 1, 1],
        [ROUTE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let rlp = rlog.as_f32();
        let rbp = rbias.as_f32();
        let idp = rids.as_u32();
        let rwp = rw.as_f32();
        let mut ids_ok = true;
        let mut rw_err = 0.0f32;
        for r in 0..rrows {
            let mut ref_id = [0usize; TOPK_US];
            let mut sc = [0.0f32; EXPERTS_US];
            let mut key = [0.0f32; EXPERTS_US];
            for e in 0..EXPERTS_US {
                sc[e] = cpu_sigm(rlp[r * EXPERTS_US + e]);
                key[e] = sc[e] + rbp[e];
            }
            let mut used = [false; EXPERTS_US];
            let mut sum = 0.0f32;
            for slot_id in &mut ref_id {
                let mut best = 0usize;
                let mut best_k = f32::NEG_INFINITY;
                for e in 0..EXPERTS_US {
                    if !used[e] && key[e] > best_k {
                        best_k = key[e];
                        best = e;
                    }
                }
                used[best] = true;
                *slot_id = best;
                sum += sc[best];
            }
            for (k, &eid) in ref_id.iter().enumerate() {
                if idp[r * TOPK_US + k] != eid as u32 {
                    ids_ok = false;
                }
                let ref_w = sc[eid] * ROUTE_SCALE / (sum + ROUTE_EPS);
                rw_err = rw_err.max((rwp[r * TOPK_US + k] - ref_w).abs());
            }
        }
        checks.check(ids_ok, "ink2_route_topk expert ids and tie break");
        checks.check_err("ink2_route_topk weights", rw_err, TOL_F32);
    }

    // Two experts: small tile (3 pairs -> mv) and large tile (11 pairs -> mm).
    let dim = 128usize;
    let inter = 64usize;
    let n13 = 2 * inter;
    let nexp = 2usize;
    let tokens = 14usize;
    let topk_small = 1u32;
    let npairs = tokens;
    let mm_tile_us = MM_TILE as usize;

    let mut x = TestBuf::alloc(gpu, slot, tokens * dim * size_of::<f32>());
    let mut x_bf = TestBuf::alloc(gpu, slot, (npairs + mm_tile_us) * dim * size_of::<u16>());
    let mut ptok = TestBuf::alloc(gpu, slot, npairs * size_of::<i32>());
    let mut pw = TestBuf::alloc(gpu, slot, npairs * size_of::<f32>());
    let mut tp = TestBuf::alloc(gpu, slot, tokens * size_of::<i32>());
    let mut tiles = TestBuf::alloc(gpu, slot, 2 * size_of::<MoeTile>());
    let mut h_bf = TestBuf::alloc(gpu, slot, (npairs + mm_tile_us) * inter * size_of::<u16>());
    let y_pair = TestBuf::alloc(gpu, slot, npairs * dim * size_of::<f32>());
    let y_out = TestBuf::alloc(gpu, slot, tokens * dim * size_of::<f32>());

    for val in x.as_f32_mut() {
        *val = bf_round(rng_f32(&mut rng) * 0.5);
    }
    {
        let ptp = ptok.as_i32_mut();
        let tpp = tp.as_i32_mut();
        let pwp = pw.as_f32_mut();
        for i in 0..npairs {
            ptp[i] = i as i32;
            tpp[i] = i as i32;
            pwp[i] = 0.5 + rng_f32(&mut rng) * 0.3;
        }
    }
    {
        let tlp = tiles.as_slice_mut::<MoeTile>();
        tlp[0] = MoeTile {
            expert: 0,
            start: 0,
            count: 3,
            pad: 0,
        };
        tlp[1] = MoeTile {
            expert: 1,
            start: 3,
            count: 11,
            pad: 0,
        };
    }
    x_bf.as_u8_mut().fill(0);
    h_bf.as_u8_mut().fill(0);

    let mut nv_w13 = TestBuf::alloc(gpu, slot, nexp * n13 * (dim / 2));
    let mut nv_s13 = TestBuf::alloc(gpu, slot, nexp * n13 * (dim / NVFP4_BLOCK_US));
    let mut nv_f13 = TestBuf::alloc(gpu, slot, nexp * size_of::<f32>());
    let mut nv_w2 = TestBuf::alloc(gpu, slot, nexp * dim * (inter / 2));
    let mut nv_s2 = TestBuf::alloc(gpu, slot, nexp * dim * (inter / NVFP4_BLOCK_US));
    let mut nv_f2 = TestBuf::alloc(gpu, slot, nexp * size_of::<f32>());
    let mut nv_refs = TestBuf::alloc(gpu, slot, nexp * size_of::<ExpertRef>());

    for b in nv_w13.as_u8_mut() {
        *b = rng_next(&mut rng) as u8;
    }
    for b in nv_s13.as_u8_mut() {
        *b = (0x28 + (rng_next(&mut rng) % 0x18)) as u8;
    }
    for b in nv_w2.as_u8_mut() {
        *b = rng_next(&mut rng) as u8;
    }
    for b in nv_s2.as_u8_mut() {
        *b = (0x28 + (rng_next(&mut rng) % 0x18)) as u8;
    }
    nv_f13.as_f32_mut().copy_from_slice(&[0.13, 0.17]);
    nv_f2.as_f32_mut().copy_from_slice(&[0.11, 0.19]);
    {
        let nref = nv_refs.as_slice_mut::<ExpertRef>();
        for (e, slot_ref) in nref.iter_mut().enumerate() {
            *slot_ref = ExpertRef {
                w13: nv_w13.gpu_addr() + (e * n13 * (dim / 2)) as u64,
                s13: nv_s13.gpu_addr() + (e * n13 * (dim / NVFP4_BLOCK_US)) as u64,
                w2: nv_w2.gpu_addr() + (e * dim * (inter / 2)) as u64,
                s2: nv_s2.gpu_addr() + (e * dim * (inter / NVFP4_BLOCK_US)) as u64,
            };
        }
    }

    let dim4 = (dim as u32) / VEC4_WIDTH;
    let mp13 = MoeParam {
        n: n13 as u32,
        k: dim as u32,
        npairs: npairs as u32,
        ntiles: 2,
        gate_cap: GATE_CAP,
        up_cap: UP_CAP,
    };
    let mp2 = MoeParam {
        n: dim as u32,
        k: inter as u32,
        npairs: npairs as u32,
        ntiles: 2,
        gate_cap: GATE_CAP,
        up_cap: UP_CAP,
    };
    let mcp = MoeCombineParam {
        rows: tokens as u32,
        dim: dim as u32,
        topk: topk_small,
    };

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    declare_reads(
        &mut cmd,
        &[
            nv_w13.as_buf(),
            nv_s13.as_buf(),
            nv_w2.as_buf(),
            nv_s2.as_buf(),
        ],
    );
    run_op(
        &mut cmd,
        k_gather,
        &[x.as_buf(), ptok.as_buf(), x_bf.as_buf()],
        &dim4,
        [dim4.div_ceil(32), npairs as u32, 1],
        [32, 1, 1],
    );
    run_op(
        &mut cmd,
        k_nv_up_mv,
        &[
            nv_refs.as_buf(),
            nv_f13.as_buf(),
            x.as_buf(),
            ptok.as_buf(),
            tiles.as_buf(),
            h_bf.as_buf(),
        ],
        &mp13,
        [(n13 as u32).div_ceil(MV_ROWS_PER_TG), 2, 1],
        [MV_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_nv_up_mm,
        &[
            nv_refs.as_buf(),
            nv_f13.as_buf(),
            x_bf.as_buf(),
            tiles.as_buf(),
            h_bf.as_buf(),
        ],
        &mp13,
        [(n13 as u32).div_ceil(MM_TILE), 2, 1],
        [MM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_nv_dn_mv,
        &[
            nv_refs.as_buf(),
            nv_f2.as_buf(),
            h_bf.as_buf(),
            pw.as_buf(),
            tiles.as_buf(),
            y_pair.as_buf(),
        ],
        &mp2,
        [(dim as u32).div_ceil(MV_ROWS_PER_TG), 2, 1],
        [MV_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_nv_dn_mm,
        &[
            nv_refs.as_buf(),
            nv_f2.as_buf(),
            h_bf.as_buf(),
            pw.as_buf(),
            tiles.as_buf(),
            y_pair.as_buf(),
        ],
        &mp2,
        [(dim as u32).div_ceil(MM_TILE), 2, 1],
        [MM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[y_pair.as_buf(), tp.as_buf(), y_out.as_buf()],
        &mcp,
        [(dim as u32).div_ceil(64), tokens as u32, 1],
        [64, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let xp = x.as_f32();
        let pwp = pw.as_f32();
        let nw13 = nv_w13.as_u8();
        let ns13 = nv_s13.as_u8();
        let nw2 = nv_w2.as_u8();
        let ns2 = nv_s2.as_u8();
        let nf13 = nv_f13.as_f32();
        let nf2 = nv_f2.as_f32();
        let yop = y_out.as_f32();
        let mut nv_err = 0.0f32;
        for t in 0..tokens {
            let e = usize::from(t >= 3);
            let mut h_ref = [0.0f32; 64];
            for (j, slot_h) in h_ref.iter_mut().enumerate() {
                let mut acc_g = 0.0f64;
                let mut acc_u = 0.0f64;
                for c in 0..dim {
                    let bg = nw13[(e * n13 + 2 * j) * (dim / 2) + c / 2];
                    let bu = nw13[(e * n13 + 2 * j + 1) * (dim / 2) + c / 2];
                    let ng = if (c & 1) != 0 {
                        bg >> E2M1_SHIFT
                    } else {
                        bg & E2M1_MASK
                    };
                    let nu = if (c & 1) != 0 {
                        bu >> E2M1_SHIFT
                    } else {
                        bu & E2M1_MASK
                    };
                    let vg = E2M1_TABLE[ng as usize];
                    let vu = E2M1_TABLE[nu as usize];
                    let sg = e4m3_to_f32(
                        ns13[(e * n13 + 2 * j) * (dim / NVFP4_BLOCK_US) + c / NVFP4_BLOCK_US],
                    );
                    let su = e4m3_to_f32(
                        ns13[(e * n13 + 2 * j + 1) * (dim / NVFP4_BLOCK_US) + c / NVFP4_BLOCK_US],
                    );
                    let xv = f64::from(xp[t * dim + c]);
                    acc_g += f64::from(vg * sg * nf13[e]) * xv;
                    acc_u += f64::from(vu * su * nf13[e]) * xv;
                }
                *slot_h = cpu_softcapped_swiglu(bf_round(acc_g as f32), bf_round(acc_u as f32));
            }
            for d in 0..dim {
                let mut acc = 0.0f64;
                for (j, &hv) in h_ref.iter().enumerate() {
                    let b = nw2[(e * dim + d) * (inter / 2) + j / 2];
                    let nib = if (j & 1) != 0 {
                        b >> E2M1_SHIFT
                    } else {
                        b & E2M1_MASK
                    };
                    let v = E2M1_TABLE[nib as usize];
                    let s = e4m3_to_f32(
                        ns2[(e * dim + d) * (inter / NVFP4_BLOCK_US) + j / NVFP4_BLOCK_US],
                    );
                    acc += f64::from(v * s * nf2[e]) * f64::from(hv);
                }
                let expected = bf_round(bf_round(acc as f32) * pwp[t]);
                nv_err = nv_err.max((yop[t * dim + d] - expected).abs());
            }
        }
        checks.check_err("NVFP4 MoE (mv + mm)", nv_err, TOL_BF16);
    }

    // MXFP8 experts on the same 2-tile split.
    let mut mx_w13 = TestBuf::alloc(gpu, slot, nexp * n13 * dim);
    let mut mx_s13 = TestBuf::alloc(gpu, slot, nexp * n13 * (dim / MXFP8_BLOCK_US));
    let mut mx_w2 = TestBuf::alloc(gpu, slot, nexp * dim * inter);
    let mut mx_s2 = TestBuf::alloc(gpu, slot, nexp * dim * (inter / MXFP8_BLOCK_US));
    let mut mx_refs = TestBuf::alloc(gpu, slot, nexp * size_of::<ExpertRef>());

    for slot_b in mx_w13.as_u8_mut() {
        let b = (rng_next(&mut rng) & 0xff) as u8;
        *slot_b = if (b & 0x7f) == 0x7f { 0x7e } else { b };
    }
    for slot_b in mx_s13.as_u8_mut() {
        *slot_b = (123 + (rng_next(&mut rng) % 5)) as u8;
    }
    for slot_b in mx_w2.as_u8_mut() {
        let b = (rng_next(&mut rng) & 0xff) as u8;
        *slot_b = if (b & 0x7f) == 0x7f { 0x7e } else { b };
    }
    for slot_b in mx_s2.as_u8_mut() {
        *slot_b = (123 + (rng_next(&mut rng) % 5)) as u8;
    }
    h_bf.as_u8_mut().fill(0);
    {
        let mref = mx_refs.as_slice_mut::<ExpertRef>();
        for (e, slot_ref) in mref.iter_mut().enumerate() {
            *slot_ref = ExpertRef {
                w13: mx_w13.gpu_addr() + (e * n13 * dim) as u64,
                s13: mx_s13.gpu_addr() + (e * n13 * (dim / MXFP8_BLOCK_US)) as u64,
                w2: mx_w2.gpu_addr() + (e * dim * inter) as u64,
                s2: mx_s2.gpu_addr() + (e * dim * (inter / MXFP8_BLOCK_US)) as u64,
            };
        }
    }

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    declare_reads(
        &mut cmd,
        &[
            mx_w13.as_buf(),
            mx_s13.as_buf(),
            mx_w2.as_buf(),
            mx_s2.as_buf(),
        ],
    );
    run_op(
        &mut cmd,
        k_mx_up_mv,
        &[
            mx_refs.as_buf(),
            x.as_buf(),
            ptok.as_buf(),
            tiles.as_buf(),
            h_bf.as_buf(),
        ],
        &mp13,
        [(n13 as u32).div_ceil(MV_ROWS_PER_TG), 2, 1],
        [MV_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_mx_up_mm,
        &[
            mx_refs.as_buf(),
            x_bf.as_buf(),
            tiles.as_buf(),
            h_bf.as_buf(),
        ],
        &mp13,
        [(n13 as u32).div_ceil(MM_TILE), 2, 1],
        [MM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_mx_dn_mv,
        &[
            mx_refs.as_buf(),
            h_bf.as_buf(),
            pw.as_buf(),
            tiles.as_buf(),
            y_pair.as_buf(),
        ],
        &mp2,
        [(dim as u32).div_ceil(MV_ROWS_PER_TG), 2, 1],
        [MV_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_mx_dn_mm,
        &[
            mx_refs.as_buf(),
            h_bf.as_buf(),
            pw.as_buf(),
            tiles.as_buf(),
            y_pair.as_buf(),
        ],
        &mp2,
        [(dim as u32).div_ceil(MM_TILE), 2, 1],
        [MM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[y_pair.as_buf(), tp.as_buf(), y_out.as_buf()],
        &mcp,
        [(dim as u32).div_ceil(64), tokens as u32, 1],
        [64, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let xp = x.as_f32();
    let pwp = pw.as_f32();
    let mw13 = mx_w13.as_u8();
    let ms13 = mx_s13.as_u8();
    let mw2 = mx_w2.as_u8();
    let ms2 = mx_s2.as_u8();
    let yop = y_out.as_f32();
    let mut mx_err = 0.0f32;
    for t in 0..tokens {
        let e = usize::from(t >= 3);
        let mut h_ref = [0.0f32; 64];
        for (j, slot_h) in h_ref.iter_mut().enumerate() {
            let mut acc_g = 0.0f64;
            let mut acc_u = 0.0f64;
            for c in 0..dim {
                let vg = e4m3_to_f32(mw13[(e * n13 + 2 * j) * dim + c]);
                let vu = e4m3_to_f32(mw13[(e * n13 + 2 * j + 1) * dim + c]);
                let sg = e8m0_to_f32(
                    ms13[(e * n13 + 2 * j) * (dim / MXFP8_BLOCK_US) + c / MXFP8_BLOCK_US],
                );
                let su = e8m0_to_f32(
                    ms13[(e * n13 + 2 * j + 1) * (dim / MXFP8_BLOCK_US) + c / MXFP8_BLOCK_US],
                );
                let xv = f64::from(xp[t * dim + c]);
                acc_g += f64::from(vg * sg) * xv;
                acc_u += f64::from(vu * su) * xv;
            }
            *slot_h = cpu_softcapped_swiglu(bf_round(acc_g as f32), bf_round(acc_u as f32));
        }
        for d in 0..dim {
            let mut acc = 0.0f64;
            for (j, &hv) in h_ref.iter().enumerate() {
                let v = e4m3_to_f32(mw2[(e * dim + d) * inter + j]);
                let s =
                    e8m0_to_f32(ms2[(e * dim + d) * (inter / MXFP8_BLOCK_US) + j / MXFP8_BLOCK_US]);
                acc += f64::from(v * s) * f64::from(hv);
            }
            let expected = bf_round(bf_round(acc as f32) * pwp[t]);
            mx_err = mx_err.max((yop[t * dim + d] - expected).abs());
        }
    }
    checks.check_err("MXFP8 MoE (mv + mm)", mx_err, TOL_BF16);
}

/// Tests `ink2_copy` and GPU-side `ink2_moe_group` tile packing.
fn test_copy_and_moe_group(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_copy = find_kernel(gpu, c"ink2_copy");
    let k_group = find_kernel(gpu, c"ink2_moe_group");

    let mut rng = 0x51a7_b3c9u32;
    let count = 517u32;
    let mut src = TestBuf::alloc(gpu, slot, (count as usize) * size_of::<f32>());
    let dst = TestBuf::alloc(gpu, slot, (count as usize) * size_of::<f32>());
    for val in src.as_f32_mut() {
        *val = rng_f32(&mut rng);
    }

    let rows = 12usize;
    let npairs = rows * TOPK_US;
    let mut rids = TestBuf::alloc(gpu, slot, npairs * size_of::<u32>());
    let mut rw = TestBuf::alloc(gpu, slot, npairs * size_of::<f32>());
    let ptok = TestBuf::alloc(gpu, slot, npairs * size_of::<i32>());
    let pw = TestBuf::alloc(gpu, slot, npairs * size_of::<f32>());
    let tp = TestBuf::alloc(gpu, slot, npairs * size_of::<i32>());
    let tiles = TestBuf::alloc(gpu, slot, npairs * size_of::<MoeTile>());

    {
        let idp = rids.as_u32_mut();
        let rwp = rw.as_f32_mut();
        for r in 0..rows {
            for k in 0..TOPK_US {
                idp[r * TOPK_US + k] = ((r as u32) + (k as u32) * 7) % 24;
                rwp[r * TOPK_US + k] = 0.25 + 0.05 * (k as f32);
            }
        }
    }
    let m_topk = [rows as u32, TOPK];

    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_copy,
        &[src.as_buf(), dst.as_buf()],
        &count,
        [count.div_ceil(ELEM_THREADS), 1, 1],
        [ELEM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_group,
        &[
            rids.as_buf(),
            rw.as_buf(),
            ptok.as_buf(),
            pw.as_buf(),
            tp.as_buf(),
            tiles.as_buf(),
        ],
        &m_topk,
        [1, 1, 1],
        [ROUTE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut copy_err = 0.0f32;
    for (&d, &s) in dst.as_f32().iter().zip(src.as_f32().iter()) {
        copy_err = copy_err.max((d - s).abs());
    }
    checks.check_err("ink2_copy", copy_err, TOL_F32);

    let tl = tiles.as_slice::<MoeTile>();
    let ptp = ptok.as_i32();
    let tpp = tp.as_i32();
    let pwp = pw.as_f32();
    let idp = rids.as_u32();
    let rwp = rw.as_f32();
    let mut covered = 0u32;
    let mut pair_exp = [0u32; 128];
    let mut ok = true;
    for entry in &tl[..npairs] {
        if entry.count == 0 {
            continue;
        }
        if entry.start != covered {
            ok = false;
        }
        for j in 0..entry.count {
            pair_exp[(entry.start + j) as usize] = entry.expert;
        }
        covered += entry.count;
    }
    if covered != npairs as u32 {
        ok = false;
    }
    for p in 0..npairs {
        let slot_idx = tpp[p];
        if !(0..(npairs as i32)).contains(&slot_idx) {
            ok = false;
            continue;
        }
        let s = slot_idx as usize;
        if pair_exp[s] != idp[p]
            || ptp[s] != (p / TOPK_US) as i32
            || pwp[s].to_bits() != rwp[p].to_bits()
        {
            ok = false;
        }
    }
    checks.check(ok, "ink2_moe_group packs tiles and inverse token map");
}

/// Tests shared `mm_bf16` across swizzled odd M/N shapes, custom strides, and NaN tails.
fn test_mm_bf16(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_mm = find_kernel(gpu, c"mm_bf16");
    let mut rng = 0x71c3_d59bu32;
    let m = 131u32;
    let n = 1037u32;
    let k = 192u32;
    let lda = k + 16;
    let ldy = n + 11;
    let m_alloc = (m + 13) as usize;
    let n_alloc = (n + 19) as usize;
    let m_us = m as usize;
    let n_us = n as usize;
    let k_us = k as usize;
    let lda_us = lda as usize;
    let ldy_us = ldy as usize;
    let sentinel = -7.5f32;
    let sentinel_bits = sentinel.to_bits();

    let mut w = TestBuf::alloc(gpu, slot, n_alloc * k_us * size_of::<u16>());
    let mut x = TestBuf::alloc(gpu, slot, m_alloc * lda_us * size_of::<f32>());
    let mut y0 = TestBuf::alloc(gpu, slot, m_alloc * ldy_us * size_of::<f32>());
    let mut y1 = TestBuf::alloc(gpu, slot, m_alloc * ldy_us * size_of::<f32>());

    {
        let wp = w.as_u16_mut();
        wp.fill(BF16_QNAN);
        for r in 0..n_us {
            for c in 0..k_us {
                wp[r * k_us + c] = f32_to_bf16(rng_f32(&mut rng) * 0.5);
            }
        }
    }
    {
        let xp = x.as_f32_mut();
        xp.fill(f32::NAN);
        for r in 0..m_us {
            for c in 0..k_us {
                xp[r * lda_us + c] = rng_f32(&mut rng) * 0.5;
            }
        }
    }
    y0.as_f32_mut().fill(sentinel);
    y1.as_f32_mut().fill(sentinel);

    let p0 = MmBf16Param {
        m,
        n,
        k,
        round: 0,
        lda,
        ldy,
    };
    let p1 = MmBf16Param { round: 1, ..p0 };
    let tiles_n = n.div_ceil(MM_BF16_TILE_N);
    let tiles_m = m.div_ceil(MM_TILE);

    // SAFETY: Dispatches `mm_bf16` with slot 1 intentionally unused per kernel ABI.
    let mut cmd = unsafe { gpu_begin(gpu) };
    // SAFETY: Bound buffers cover all active rows, columns, and custom strides.
    unsafe {
        gpu_select_kernel(&raw mut cmd, k_mm);
        gpu_bind_buffer(&raw mut cmd, 0, w.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, y0.as_buf(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            ptr::from_ref(&p0).cast::<c_void>(),
            size_of::<MmBf16Param>(),
        );
        gpu_run_kernel(&raw mut cmd, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_mm);
        gpu_bind_buffer(&raw mut cmd, 0, w.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, y1.as_buf(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            ptr::from_ref(&p1).cast::<c_void>(),
            size_of::<MmBf16Param>(),
        );
        gpu_run_kernel(&raw mut cmd, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
    }
    commit_and_sync(gpu, &mut cmd);

    let wp = w.as_u16();
    let xp = x.as_f32();
    let y0p = y0.as_f32();
    let y1p = y1.as_f32();
    let mut err0 = 0.0f32;
    let mut err1 = 0.0f32;
    let mut pad_ok = true;
    for r in 0..m_us {
        for c in 0..n_us {
            let mut acc = 0.0f64;
            for t in 0..k_us {
                let xv = bf_round(xp[r * lda_us + t]);
                let wv = bf16_to_f32(wp[c * k_us + t]);
                acc += f64::from(xv) * f64::from(wv);
            }
            let ref0 = acc as f32;
            let ref1 = bf_round(ref0);
            let g0 = y0p[r * ldy_us + c];
            let g1 = y1p[r * ldy_us + c];
            if !g0.is_finite() || !g1.is_finite() {
                pad_ok = false;
            }
            err0 = err0.max((g0 - ref0).abs());
            err1 = err1.max((g1 - ref1).abs());
        }
        for c in n_us..ldy_us {
            if y0p[r * ldy_us + c].to_bits() != sentinel_bits
                || y1p[r * ldy_us + c].to_bits() != sentinel_bits
            {
                pad_ok = false;
            }
        }
    }
    for r in m_us..m_alloc {
        for c in 0..ldy_us {
            if y0p[r * ldy_us + c].to_bits() != sentinel_bits
                || y1p[r * ldy_us + c].to_bits() != sentinel_bits
            {
                pad_ok = false;
            }
        }
    }
    checks.check_err(
        "mm_bf16 FP32 output (swizzled odd M/N + NaN tails)",
        err0,
        TOL_F32,
    );
    checks.check_err("mm_bf16 BF16-rounded output", err1, TOL_BF16);
    checks.check(
        pad_ok,
        "mm_bf16 leaves stride padding and out-of-bounds rows intact",
    );
}

/// Tests paged global KV kernels (BF16, FP8, batched decode, CoW fork, and `skip_kv`).
fn test_paged_global_kv(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_prep = find_kernel(gpu, c"ink2_qkvr_prep");
    let k_prep_fp8 = find_kernel(gpu, c"ink2_qkvr_prep_fp8");
    let k_part = find_kernel(gpu, c"ink2_attend_part_rel");
    let k_part_fp8 = find_kernel(gpu, c"ink2_attend_part_fp8_rel");
    let k_comb = find_kernel(gpu, c"ink2_attend_combine");
    let k_pref = find_kernel(gpu, c"ink2_attend_prefill_rel");
    let k_deq = find_kernel(gpu, c"ink2_fp8_dequant_kv");
    let k_slab = find_kernel(gpu, c"ink2_attend_prefill_slab_rel");

    let page_tokens = 256u32;
    let page_shift = 8u32;
    let past = 530u32;
    let qrows = 90u32;
    let total = past + qrows;
    let q_stride = qrows.next_multiple_of(Q_PAD);
    let nparts = 4u32;
    let slice_count: c_int = 4;
    let k_slice = 2usize;
    let v_slice = 3usize;

    let page_tokens_us = page_tokens as usize;
    let past_us = past as usize;
    let qrows_us = qrows as usize;
    let total_us = total as usize;
    let q_stride_us = q_stride as usize;
    let nparts_us = nparts as usize;

    let mut rng = 0x7a6b_5c4du32;
    let mut q_in = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let mut k_in = TestBuf::alloc(gpu, slot, qrows_us * KV_DIM_US * size_of::<f32>());
    let mut v_in = TestBuf::alloc(gpu, slot, qrows_us * KV_DIM_US * size_of::<f32>());
    let mut r_in = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut q_sc = TestBuf::alloc(gpu, slot, Q_DIM_US * size_of::<f32>());
    let mut r_sc = TestBuf::alloc(gpu, slot, HEADS_US * D_REL_US * size_of::<f32>());
    let mut rel_proj_t = TestBuf::alloc(gpu, slot, REL_EXTENT_US * D_REL_US * size_of::<u16>());
    let mut q_hm = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * q_stride_us * HEAD_DIM_US * size_of::<u16>(),
    );
    let mut r_out = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut sink = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * size_of::<f32>());
    let mut gate = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let part = TestBuf::alloc(
        gpu,
        slot,
        qrows_us * HEADS_US * nparts_us * PART_FLOATS * size_of::<f32>(),
    );
    let mut k_flat = TestBuf::alloc(gpu, slot, total_us * KV_DIM_US * size_of::<u16>());
    let mut v_flat = TestBuf::alloc(gpu, slot, total_us * KV_DIM_US * size_of::<u16>());
    let out_flat_pref = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let out_flat_dec = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let out_paged_pref = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let out_paged_dec = TestBuf::alloc(gpu, slot, qrows_us * Q_DIM_US * size_of::<f32>());
    let mut dummy_tgt = TestBuf::alloc(gpu, slot, 2 * size_of::<KvTarget>());

    for val in q_in.as_f32_mut() {
        *val = rng_f32(&mut rng) * 3.0;
    }
    {
        let kip = k_in.as_f32_mut();
        let vip = v_in.as_f32_mut();
        for i in 0..(qrows_us * KV_DIM_US) {
            kip[i] = rng_f32(&mut rng) * 3.0;
            vip[i] = rng_f32(&mut rng) * 2.0;
        }
    }
    for val in r_in.as_f32_mut() {
        *val = rng_f32(&mut rng) * 2.0;
    }
    for val in q_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    for val in r_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    for val in rel_proj_t.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.2);
    }
    {
        let kfp = k_flat.as_u16_mut();
        let vfp = v_flat.as_u16_mut();
        for i in 0..(past_us * KV_DIM_US) {
            kfp[i] = f32_to_bf16(rng_f32(&mut rng) * 1.1);
            vfp[i] = f32_to_bf16(rng_f32(&mut rng) * 1.1);
        }
    }
    for val in sink.as_f32_mut() {
        *val = rng_f32(&mut rng) * 1.5;
    }
    for val in gate.as_f32_mut() {
        *val = rng_f32(&mut rng) * 1.5;
    }

    let bf_row_bytes = KV_DIM_US * size_of::<u16>();
    let bf_slice_bytes = page_tokens_us * bf_row_bytes;
    let tg = StateGrowthPolicy {
        start_cap: 4,
        factor: 2,
        max_step: 8,
        align: 4,
        max_cap: 64,
    };
    let bf_layout = kv_page_layout_init(page_tokens as c_int, bf_slice_bytes, slice_count, tg);
    let mut pt_a = PagedTable::new(gpu, slot, &bf_layout);
    let mut pt_b = PagedTable::new(gpu, slot, &bf_layout);
    checks.check(
        pt_a.prepare_write(0, total as c_int),
        "paged BF16 table allocates 3 resident Metal pages",
    );
    for pos in 0..past_us {
        let p = pos >> page_shift;
        let in_p = pos & (page_tokens_us - 1);
        let page = pt_a.page_bytes_mut(p);
        let k_dst = k_slice * bf_slice_bytes + in_p * bf_row_bytes;
        let v_dst = v_slice * bf_slice_bytes + in_p * bf_row_bytes;
        let src_off = pos * bf_row_bytes;
        page[k_dst..(k_dst + bf_row_bytes)]
            .copy_from_slice(&k_flat.as_u8()[src_off..(src_off + bf_row_bytes)]);
        page[v_dst..(v_dst + bf_row_bytes)]
            .copy_from_slice(&v_flat.as_u8()[src_off..(src_off + bf_row_bytes)]);
    }
    checks.check(
        pt_b.fork_from(&pt_a, past as c_int),
        "paged GPU table fork succeeds",
    );
    checks.check(
        pt_b.shares_page(&pt_a, 0) && pt_b.shares_page(&pt_a, 1) && !pt_b.shares_page(&pt_a, 2),
        "paged GPU table shares pages 0..1 and isolates boundary page 2",
    );
    checks.check(
        pt_b.prepare_write(past as c_int, qrows as c_int),
        "paged GPU fork prepares write for query suffix",
    );

    let k_off_bf = (k_slice * bf_slice_bytes) as u32;
    let v_off_bf = (v_slice * bf_slice_bytes) as u32;
    let qt_grid = qrows.div_ceil(PREFILL_Q_GROUP) * HEADS;

    let qp_flat = QkvrParam {
        rows: qrows,
        q_stride,
        pos0: past,
        is_global: 1,
        ..QkvrParam::default()
    };
    let mut qp_paged = QkvrParam {
        page_shift,
        k_slice_off: k_off_bf,
        v_slice_off: v_off_bf,
        ..qp_flat
    };
    let app_flat = AttendPrefillParam {
        rows: qrows,
        q_stride,
        pos0: past,
        ..AttendPrefillParam::default()
    };
    let app_paged = AttendPrefillParam {
        page_shift,
        k_slice_off: k_off_bf,
        v_slice_off: v_off_bf,
        ..app_flat
    };
    let adp_flat = AttendDecodeParam {
        rows: qrows,
        q_stride,
        pos0: past,
        nparts,
        part_stride: nparts,
        ..AttendDecodeParam::default()
    };
    let mut adp_paged = AttendDecodeParam {
        page_shift,
        k_slice_off: k_off_bf,
        v_slice_off: v_off_bf,
        ..adp_flat
    };

    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_flat.as_buf(),
            v_flat.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp_flat,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref,
        &[
            q_hm.as_buf(),
            k_flat.as_buf(),
            v_flat.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_flat_pref.as_buf(),
        ],
        &app_flat,
        [qt_grid, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            k_flat.as_buf(),
            v_flat.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &adp_flat,
        [KV_HEADS, nparts, qrows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_flat_dec.as_buf(),
        ],
        &adp_flat,
        [HEADS, qrows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            pt_b.gpu_addrs(),
            pt_b.gpu_addrs(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp_paged,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref,
        &[
            q_hm.as_buf(),
            pt_b.gpu_addrs(),
            pt_b.gpu_addrs(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_paged_pref.as_buf(),
        ],
        &app_paged,
        [qt_grid, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            pt_b.gpu_addrs(),
            pt_b.gpu_addrs(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &adp_paged,
        [KV_HEADS, nparts, qrows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_paged_dec.as_buf(),
        ],
        &adp_paged,
        [HEADS, qrows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut pref_diff = 0.0f32;
    let mut dec_diff = 0.0f32;
    for (&a, &b) in out_flat_pref
        .as_f32()
        .iter()
        .zip(out_paged_pref.as_f32().iter())
    {
        pref_diff = pref_diff.max((a - b).abs());
    }
    for (&a, &b) in out_flat_dec
        .as_f32()
        .iter()
        .zip(out_paged_dec.as_f32().iter())
    {
        dec_diff = dec_diff.max((a - b).abs());
    }
    checks.check_err(
        "paged BF16 prefill matches flat bit-exact",
        pref_diff,
        TOL_PAGED,
    );
    checks.check_err(
        "paged BF16 decode matches flat bit-exact",
        dec_diff,
        TOL_PAGED,
    );

    // Batched 2-state paged BF16 decode.
    let ga_b = pt_b.gpu_addrs_device();
    dummy_tgt.as_slice_mut::<KvTarget>().copy_from_slice(&[
        KvTarget {
            k: ga_b,
            v: ga_b,
            pos: past,
            ring_rows: 0,
        },
        KvTarget {
            k: ga_b,
            v: ga_b,
            pos: past + 1,
            ring_rows: 0,
        },
    ]);
    let badp = AttendDecodeParam {
        rows: 2,
        q_stride,
        pos0: 0,
        nparts,
        part_stride: nparts,
        batched: 1,
        page_shift,
        k_slice_off: k_off_bf,
        v_slice_off: v_off_bf,
        ..AttendDecodeParam::default()
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            pt_b.gpu_addrs(),
            pt_b.gpu_addrs(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &badp,
        [KV_HEADS, nparts, 2],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_flat_dec.as_buf(),
        ],
        &badp,
        [HEADS, 2, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let mut bdiff = 0.0f32;
    for (&a, &b) in out_flat_dec.as_f32()[..(2 * Q_DIM_US)]
        .iter()
        .zip(out_paged_dec.as_f32()[..(2 * Q_DIM_US)].iter())
    {
        bdiff = bdiff.max((a - b).abs());
    }
    checks.check_err(
        "paged BF16 batched decode matches single-state",
        bdiff,
        TOL_PAGED,
    );

    // FP8 paged KV test: prep, multi-slab dequant+prefill, and decode vs flat.
    let fp8_slice_bytes = page_tokens_us * FP8_KV_ROW_BYTES;
    let fp8_layout = kv_page_layout_init(page_tokens as c_int, fp8_slice_bytes, slice_count, tg);
    let mut pt_fp8 = PagedTable::new(gpu, slot, &fp8_layout);
    checks.check(
        pt_fp8.prepare_write(0, total as c_int),
        "paged FP8 table allocates 3 resident Metal pages",
    );
    let mut k_fp8_flat = TestBuf::alloc(gpu, slot, total_us * FP8_KV_ROW_BYTES);
    let mut v_fp8_flat = TestBuf::alloc(gpu, slot, total_us * FP8_KV_ROW_BYTES);
    let deq_k = TestBuf::alloc(gpu, slot, 512 * KV_DIM_US * size_of::<u16>());
    let deq_v = TestBuf::alloc(gpu, slot, 512 * KV_DIM_US * size_of::<u16>());
    let slab_ml = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * 2 * size_of::<f32>());
    {
        let kbf = k_flat.as_u16();
        let vbf = v_flat.as_u16();
        for j in 0..past_us {
            for kh in 0..KV_HEADS_US {
                let mut khv = [0.0f32; HEAD_DIM_US];
                let mut vhv = [0.0f32; HEAD_DIM_US];
                let base = j * KV_DIM_US + kh * HEAD_DIM_US;
                for d in 0..HEAD_DIM_US {
                    khv[d] = bf16_to_f32(kbf[base + d]);
                    vhv[d] = bf16_to_f32(vbf[base + d]);
                }
                fp8_kv_pack_head(k_fp8_flat.as_u8_mut(), j, kh, &khv);
                fp8_kv_pack_head(v_fp8_flat.as_u8_mut(), j, kh, &vhv);
            }
            let p = j >> page_shift;
            let in_p = j & (page_tokens_us - 1);
            let page = pt_fp8.page_bytes_mut(p);
            let k_dst = k_slice * fp8_slice_bytes + in_p * FP8_KV_ROW_BYTES;
            let v_dst = v_slice * fp8_slice_bytes + in_p * FP8_KV_ROW_BYTES;
            let src_off = j * FP8_KV_ROW_BYTES;
            page[k_dst..(k_dst + FP8_KV_ROW_BYTES)]
                .copy_from_slice(&k_fp8_flat.as_u8()[src_off..(src_off + FP8_KV_ROW_BYTES)]);
            page[v_dst..(v_dst + FP8_KV_ROW_BYTES)]
                .copy_from_slice(&v_fp8_flat.as_u8()[src_off..(src_off + FP8_KV_ROW_BYTES)]);
        }
    }
    let k_off_fp8 = (k_slice * fp8_slice_bytes) as u32;
    let v_off_fp8 = (v_slice * fp8_slice_bytes) as u32;
    qp_paged.k_slice_off = k_off_fp8;
    qp_paged.v_slice_off = v_off_fp8;
    adp_paged.k_slice_off = k_off_fp8;
    adp_paged.v_slice_off = v_off_fp8;

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep_fp8,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_fp8_flat.as_buf(),
            v_fp8_flat.as_buf(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp_flat,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_fp8,
        &[
            q_hm.as_buf(),
            k_fp8_flat.as_buf(),
            v_fp8_flat.as_buf(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &adp_flat,
        [KV_HEADS, nparts, qrows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_flat_dec.as_buf(),
        ],
        &adp_flat,
        [HEADS, qrows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_prep_fp8,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            pt_fp8.gpu_addrs(),
            pt_fp8.gpu_addrs(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp_paged,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_fp8,
        &[
            q_hm.as_buf(),
            pt_fp8.gpu_addrs(),
            pt_fp8.gpu_addrs(),
            r_out.as_buf(),
            rel_proj_t.as_buf(),
            dummy_tgt.as_buf(),
            part.as_buf(),
        ],
        &adp_paged,
        [KV_HEADS, nparts, qrows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_paged_dec.as_buf(),
        ],
        &adp_paged,
        [HEADS, qrows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    // Two-slab FP8 dequant from paged KV crossing pages 0..2.
    let slabs = [[0u32, 320], [320, total - 320]];
    for (si, &[k_start, k_count]) in slabs.iter().enumerate() {
        let dp = Fp8DequantParam {
            start_row: k_start,
            n_rows: k_count,
            page_shift,
            k_slice_off: k_off_fp8,
            v_slice_off: v_off_fp8,
        };
        let sp = AttendSlabParam {
            rows: qrows,
            q_stride,
            pos0: past,
            k_start,
            k_count,
            is_first: u32::from(si == 0),
            is_last: u32::from(si == 1),
        };
        run_op(
            &mut cmd,
            k_deq,
            &[
                pt_fp8.gpu_addrs(),
                pt_fp8.gpu_addrs(),
                deq_k.as_buf(),
                deq_v.as_buf(),
            ],
            &dp,
            [k_count, 1, 1],
            [ROW_THREADS, 1, 1],
        );
        run_op(
            &mut cmd,
            k_slab,
            &[
                q_hm.as_buf(),
                deq_k.as_buf(),
                deq_v.as_buf(),
                r_out.as_buf(),
                rel_proj_t.as_buf(),
                sink.as_buf(),
                gate.as_buf(),
                out_paged_pref.as_buf(),
                slab_ml.as_buf(),
            ],
            &sp,
            [qt_grid, 1, 1],
            [PREFILL_THREADS, 1, 1],
        );
    }
    commit_and_sync(gpu, &mut cmd);

    let mut fp8_dec_diff = 0.0f32;
    let mut fp8_pref_diff = 0.0f32;
    for i in 0..(qrows_us * Q_DIM_US) {
        let pd = out_paged_dec.as_f32()[i];
        fp8_dec_diff = fp8_dec_diff.max((out_flat_dec.as_f32()[i] - pd).abs());
        fp8_pref_diff = fp8_pref_diff.max((pd - out_paged_pref.as_f32()[i]).abs());
    }
    checks.check_err(
        "paged FP8 decode matches flat bit-exact",
        fp8_dec_diff,
        TOL_PAGED,
    );
    checks.check_err(
        "paged FP8 slab prefill matches paged decode",
        fp8_pref_diff,
        TOL_ATTN,
    );

    // Replay skip_kv check: emit bit-exact Q/R while leaving paged K/V untouched.
    let q_ref = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * q_stride_us * HEAD_DIM_US * size_of::<u16>(),
    );
    let r_ref = TestBuf::alloc(gpu, slot, qrows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let bf_page0 = pt_b.page_bytes(0).to_vec();
    let fp8_page0 = pt_fp8.page_bytes(0).to_vec();
    let qp_ref = QkvrParam {
        rows: qrows,
        q_stride,
        pos0: 0,
        is_global: 1,
        ..QkvrParam::default()
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_ref.as_buf(),
            k_flat.as_buf(),
            v_flat.as_buf(),
            r_ref.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp_ref,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    k_in.as_f32_mut().fill(99.0);
    v_in.as_f32_mut().fill(-99.0);
    let qp_skip_bf = QkvrParam {
        rows: qrows,
        q_stride,
        pos0: 0,
        is_global: 1,
        page_shift,
        k_slice_off: k_off_bf,
        v_slice_off: v_off_bf,
        skip_kv: 1,
        ..QkvrParam::default()
    };
    let qp_skip_fp8 = QkvrParam {
        k_slice_off: k_off_fp8,
        v_slice_off: v_off_fp8,
        ..qp_skip_bf
    };

    q_hm.as_u8_mut().fill(0);
    r_out.as_u8_mut().fill(0);
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            pt_b.gpu_addrs(),
            pt_b.gpu_addrs(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp_skip_bf,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    checks.check(
        q_hm.as_u8() == q_ref.as_u8()
            && r_out.as_u8() == r_ref.as_u8()
            && pt_b.page_bytes(0) == bf_page0.as_slice(),
        "ink2_qkvr_prep with skip_kv keeps BF16 global KV untouched",
    );

    q_hm.as_u8_mut().fill(0);
    r_out.as_u8_mut().fill(0);
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_prep_fp8,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            pt_fp8.gpu_addrs(),
            pt_fp8.gpu_addrs(),
            r_out.as_buf(),
            dummy_tgt.as_buf(),
        ],
        &qp_skip_fp8,
        [QKVR_HEADS, qrows, 1],
        [QKVR_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    checks.check(
        q_hm.as_u8() == q_ref.as_u8()
            && r_out.as_u8() == r_ref.as_u8()
            && pt_fp8.page_bytes(0) == fp8_page0.as_slice(),
        "ink2_qkvr_prep_fp8 with skip_kv keeps FP8 global KV untouched",
    );
}

/// Tests packed projections, multi-row attention, indirect MoE grouping, and loop copy.
fn test_decode_verify_kernels(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_qgrs_mv = find_kernel(gpu, c"ink2_qgrs_mv");
    let k_qgrs_mvm = find_kernel(gpu, c"ink2_qgrs_mvm");
    let k_qgrs_mm = find_kernel(gpu, c"ink2_qgrs_mm");
    let k_kv_dual = find_kernel(gpu, c"ink2_kv_dual_mvm");
    let k_kv_dyn_mvm = find_kernel(gpu, c"ink2_kv_dyn_mvm");
    let k_kv_dyn_mm = find_kernel(gpu, c"ink2_kv_dyn_mm");
    let k_ind = find_kernel(gpu, c"ink2_moe_group_indirect");
    let k_sconv_add = find_kernel(gpu, c"ink2_sconv_static_add");
    let k_loop_copy = find_kernel(gpu, c"ink2_loop_reset_copy");
    let k_part = find_kernel(gpu, c"ink2_attend_part_rel");
    let k_part_m = find_kernel(gpu, c"ink2_attend_part_rel_multi");
    let k_part_fp8 = find_kernel(gpu, c"ink2_attend_part_fp8_rel");
    let k_part_fp8_m = find_kernel(gpu, c"ink2_attend_part_fp8_rel_multi");
    let k_comb = find_kernel(gpu, c"ink2_attend_combine");

    let mut rng = 0x2468_ace1u32;
    let k_dim = 256u32;
    let r_dim = HEADS * D_REL;
    let qgrs_rows = 2 * Q_DIM + r_dim + HEADS;
    let dyn_dim = KV_HEADS * SCONV_K;
    let kv_dyn_rows = KV_DIM + dyn_dim;
    let max_m = 10u32;

    let k_dim_us = k_dim as usize;
    let r_dim_us = r_dim as usize;
    let qgrs_rows_us = qgrs_rows as usize;
    let dyn_dim_us = dyn_dim as usize;
    let kv_dyn_rows_us = kv_dyn_rows as usize;
    let max_m_us = max_m as usize;

    // 1. Packed qgrs (mv m=1, mvm m=5, mm m=10), kv_dual, and kv_dyn.
    let mut w_qgrs = TestBuf::alloc(gpu, slot, qgrs_rows_us * k_dim_us * size_of::<u16>());
    let mut w_k = TestBuf::alloc(gpu, slot, kv_dyn_rows_us * k_dim_us * size_of::<u16>());
    let mut w_v = TestBuf::alloc(gpu, slot, KV_DIM_US * k_dim_us * size_of::<u16>());
    let mut x0 = TestBuf::alloc(gpu, slot, max_m_us * k_dim_us * size_of::<f32>());
    let mut x1 = TestBuf::alloc(gpu, slot, max_m_us * k_dim_us * size_of::<f32>());
    let yq = TestBuf::alloc(gpu, slot, max_m_us * Q_DIM_US * size_of::<f32>());
    let yg = TestBuf::alloc(gpu, slot, max_m_us * Q_DIM_US * size_of::<f32>());
    let yr = TestBuf::alloc(gpu, slot, max_m_us * r_dim_us * size_of::<f32>());
    let ys = TestBuf::alloc(gpu, slot, max_m_us * HEADS_US * size_of::<f32>());
    let yk = TestBuf::alloc(gpu, slot, max_m_us * KV_DIM_US * size_of::<f32>());
    let yv = TestBuf::alloc(gpu, slot, max_m_us * KV_DIM_US * size_of::<f32>());
    let yd = TestBuf::alloc(gpu, slot, max_m_us * dyn_dim_us * size_of::<f32>());

    for val in w_qgrs.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.2);
    }
    for val in w_k.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.2);
    }
    for val in w_v.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.2);
    }
    {
        let x0p = x0.as_f32_mut();
        let x1p = x1.as_f32_mut();
        for i in 0..(max_m_us * k_dim_us) {
            x0p[i] = rng_f32(&mut rng) * 0.5;
            x1p[i] = rng_f32(&mut rng) * 0.5;
        }
    }

    let sample_cols = [
        0usize,
        Q_DIM_US - 1,
        Q_DIM_US + 3,
        2 * Q_DIM_US + r_dim_us + 17,
    ];
    for m in [1u32, 5, max_m] {
        // SAFETY: `gpu` is live.
        let mut cmd = unsafe { gpu_begin(gpu) };
        if m == 1 {
            run_op(
                &mut cmd,
                k_qgrs_mv,
                &[
                    w_qgrs.as_buf(),
                    x0.as_buf(),
                    yq.as_buf(),
                    yg.as_buf(),
                    yr.as_buf(),
                    ys.as_buf(),
                ],
                &k_dim,
                [qgrs_rows.div_ceil(32), 1, 1],
                [256, 1, 1],
            );
        } else if m <= 8 {
            let mk = [m, k_dim];
            run_op(
                &mut cmd,
                k_qgrs_mvm,
                &[
                    w_qgrs.as_buf(),
                    x0.as_buf(),
                    yq.as_buf(),
                    yg.as_buf(),
                    yr.as_buf(),
                    ys.as_buf(),
                ],
                &mk,
                [qgrs_rows.div_ceil(32), 1, 1],
                [256, 1, 1],
            );
        } else {
            let mk = [m, k_dim];
            run_op(
                &mut cmd,
                k_qgrs_mm,
                &[
                    w_qgrs.as_buf(),
                    x0.as_buf(),
                    yq.as_buf(),
                    yg.as_buf(),
                    yr.as_buf(),
                    ys.as_buf(),
                ],
                &mk,
                [qgrs_rows.div_ceil(64) * m.div_ceil(64), 1, 1],
                [128, 1, 1],
            );
        }
        commit_and_sync(gpu, &mut cmd);

        let wp = w_qgrs.as_u16();
        let xp = x0.as_f32();
        let yqp = yq.as_f32();
        let ygp = yg.as_f32();
        let yrp = yr.as_f32();
        let ysp = ys.as_f32();
        let mut err = 0.0f32;
        for r in 0..(m as usize) {
            for &col in &sample_cols {
                let mut s = 0.0f32;
                for j in 0..k_dim_us {
                    s += bf16_to_f32(wp[col * k_dim_us + j]) * xp[r * k_dim_us + j];
                }
                let expected = bf_round(s);
                let got = if col < Q_DIM_US {
                    yqp[r * Q_DIM_US + col]
                } else if col < 2 * Q_DIM_US {
                    ygp[r * Q_DIM_US + (col - Q_DIM_US)]
                } else if col < 2 * Q_DIM_US + r_dim_us {
                    yrp[r * r_dim_us + (col - 2 * Q_DIM_US)]
                } else {
                    ysp[r * HEADS_US + (col - 2 * Q_DIM_US - r_dim_us)]
                };
                err = err.max((got - expected).abs());
            }
        }
        let label = if m == 1 {
            "ink2_qgrs_mv"
        } else if m <= 8 {
            "ink2_qgrs_mvm"
        } else {
            "ink2_qgrs_mm"
        };
        checks.check_err(label, err, TOL_BF16);
    }

    let dp = MvmLocal {
        n: KV_DIM,
        k: k_dim,
        group_rows: KV_DIM,
        group_k: 0,
        round: 1,
        split: 1,
        m: 5,
        lda: k_dim,
        ldy: KV_DIM,
    };
    let dyp = MvmLocal {
        n: kv_dyn_rows,
        group_rows: kv_dyn_rows,
        ..dp
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_kv_dual,
        &[
            w_k.as_buf(),
            w_v.as_buf(),
            x0.as_buf(),
            x1.as_buf(),
            yk.as_buf(),
            yv.as_buf(),
        ],
        &dp,
        [KV_DIM.div_ceil(32), 2, 1],
        [256, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    {
        let wkp = w_k.as_u16();
        let wvp = w_v.as_u16();
        let x0p = x0.as_f32();
        let x1p = x1.as_f32();
        let ykp = yk.as_f32();
        let yvp = yv.as_f32();
        let mut dual_err = 0.0f32;
        for r in 0..5usize {
            let mut c = 0usize;
            while c < KV_DIM_US {
                let mut sk = 0.0f32;
                let mut sv = 0.0f32;
                for j in 0..k_dim_us {
                    sk += bf16_to_f32(wkp[c * k_dim_us + j]) * x0p[r * k_dim_us + j];
                    sv += bf16_to_f32(wvp[c * k_dim_us + j]) * x1p[r * k_dim_us + j];
                }
                dual_err = dual_err.max((ykp[r * KV_DIM_US + c] - bf_round(sk)).abs());
                dual_err = dual_err.max((yvp[r * KV_DIM_US + c] - bf_round(sv)).abs());
                c += 127;
            }
        }
        checks.check_err("ink2_kv_dual_mvm", dual_err, TOL_BF16);
    }

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_kv_dyn_mvm,
        &[w_k.as_buf(), x0.as_buf(), yk.as_buf(), yd.as_buf()],
        &dyp,
        [kv_dyn_rows.div_ceil(32), 1, 1],
        [256, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    {
        let wkp = w_k.as_u16();
        let x0p = x0.as_f32();
        let ydp = yd.as_f32();
        let mut dyn_err = 0.0f32;
        for r in 0..5usize {
            let mut c = 0usize;
            while c < dyn_dim_us {
                let mut s = 0.0f32;
                for j in 0..k_dim_us {
                    s += bf16_to_f32(wkp[(KV_DIM_US + c) * k_dim_us + j]) * x0p[r * k_dim_us + j];
                }
                dyn_err = dyn_err.max((ydp[r * dyn_dim_us + c] - bf_round(s)).abs());
                c += 7;
            }
        }
        checks.check_err("ink2_kv_dyn_mvm", dyn_err, TOL_BF16);
    }

    let dyn_mk = [max_m, k_dim];
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_kv_dyn_mm,
        &[w_k.as_buf(), x0.as_buf(), yk.as_buf(), yd.as_buf()],
        &dyn_mk,
        [kv_dyn_rows.div_ceil(64) * max_m.div_ceil(64), 1, 1],
        [128, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    {
        let wkp = w_k.as_u16();
        let x0p = x0.as_f32();
        let ydp = yd.as_f32();
        let mut dyn_mm_err = 0.0f32;
        for r in 0..max_m_us {
            let mut c = 0usize;
            while c < dyn_dim_us {
                let mut s = 0.0f32;
                for j in 0..k_dim_us {
                    s += bf16_to_f32(wkp[(KV_DIM_US + c) * k_dim_us + j]) * x0p[r * k_dim_us + j];
                }
                dyn_mm_err = dyn_mm_err.max((ydp[r * dyn_dim_us + c] - bf_round(s)).abs());
                c += 7;
            }
        }
        checks.check_err("ink2_kv_dyn_mm", dyn_mm_err, TOL_BF16);
    }

    // 2. ink2_moe_group_indirect with 12 rows (96 pairs, hitting both mv and mm).
    let ind_rows = 12u32;
    let npairs = ind_rows * TOPK;
    let npairs_us = npairs as usize;
    let mut rids = TestBuf::alloc(gpu, slot, npairs_us * size_of::<u32>());
    let mut rw = TestBuf::alloc(gpu, slot, npairs_us * size_of::<f32>());
    let ptok = TestBuf::alloc(gpu, slot, npairs_us * size_of::<i32>());
    let pw = TestBuf::alloc(gpu, slot, npairs_us * size_of::<f32>());
    let tp = TestBuf::alloc(gpu, slot, npairs_us * size_of::<i32>());
    let mv_t = TestBuf::alloc(gpu, slot, EXPERTS_US * size_of::<MoeTile>());
    let mm_t = TestBuf::alloc(gpu, slot, EXPERTS_US * size_of::<MoeTile>());
    let ind_b = TestBuf::alloc(gpu, slot, 15 * size_of::<u32>());
    {
        let idp = rids.as_u32_mut();
        let rwp = rw.as_f32_mut();
        for r in 0..(ind_rows as usize) {
            for k in 0..TOPK_US {
                // Expert 0 appears on all 12 rows (mm tile); others have <= 8 rows (mv).
                let e = if k == 0 {
                    0
                } else {
                    1 + ((r as u32 * 7 + k as u32) % 30)
                };
                idp[r * TOPK_US + k] = e;
                rwp[r * TOPK_US + k] = 0.1 * ((k + 1) as f32);
            }
        }
    }
    let gip = MoeIndParamLocal {
        rows: ind_rows,
        topk: TOPK,
        gx13_mv: 72,
        gx2_mv: 72,
        gx13_mm: 36,
        gx2_mm: 36,
        gx_gather: 18,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_ind,
        &[
            rids.as_buf(),
            rw.as_buf(),
            ptok.as_buf(),
            pw.as_buf(),
            tp.as_buf(),
            mv_t.as_buf(),
            mm_t.as_buf(),
            ind_b.as_buf(),
        ],
        &gip,
        [1, 1, 1],
        [128, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let indp = ind_b.as_u32();
    let mm0 = mm_t.as_slice::<MoeTile>()[0];
    checks.check(
        indp[0] == 72
            && indp[1] > 0
            && indp[2] == 1
            && indp[9] == 36
            && indp[10] == 1
            && indp[11] == 1
            && indp[6] == 18
            && indp[7] == npairs
            && mm0.expert == 0
            && mm0.count == ind_rows,
        "ink2_moe_group_indirect splits mv/mm tiles and writes dispatch args",
    );

    // 3. Multi-row shared-KV attention (BF16 and FP8) vs single-row partition.
    let m_rows = 7u32;
    let pos0 = WINDOW - 2;
    let nparts = 4u32;
    let q_stride = Q_PAD;
    let ring_rows = WINDOW + 16;
    let m_rows_us = m_rows as usize;
    let q_stride_us = q_stride as usize;
    let ring_us = ring_rows as usize;

    let mut q_hm = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * q_stride_us * HEAD_DIM_US * size_of::<u16>(),
    );
    let mut k_bf = TestBuf::alloc(gpu, slot, ring_us * KV_DIM_US * size_of::<u16>());
    let mut v_bf = TestBuf::alloc(gpu, slot, ring_us * KV_DIM_US * size_of::<u16>());
    let mut k_f8 = TestBuf::alloc(gpu, slot, ring_us * FP8_KV_ROW_BYTES);
    let mut v_f8 = TestBuf::alloc(gpu, slot, ring_us * FP8_KV_ROW_BYTES);
    let mut r_out = TestBuf::alloc(gpu, slot, m_rows_us * r_dim_us * size_of::<f32>());
    let mut rel_t = TestBuf::alloc(gpu, slot, REL_EXTENT_US * D_REL_US * size_of::<u16>());
    let mut sink = TestBuf::alloc(gpu, slot, m_rows_us * HEADS_US * size_of::<f32>());
    let mut gate = TestBuf::alloc(gpu, slot, m_rows_us * Q_DIM_US * size_of::<f32>());
    let part = TestBuf::alloc(
        gpu,
        slot,
        m_rows_us * HEADS_US * (nparts as usize) * PART_FLOATS * size_of::<f32>(),
    );
    let out_ref = TestBuf::alloc(gpu, slot, m_rows_us * Q_DIM_US * size_of::<f32>());
    let out_mul = TestBuf::alloc(gpu, slot, m_rows_us * Q_DIM_US * size_of::<f32>());
    let dummy_t = TestBuf::alloc(gpu, slot, size_of::<KvTarget>());

    for val in q_hm.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.4);
    }
    {
        let kbp = k_bf.as_u16_mut();
        let vbp = v_bf.as_u16_mut();
        let k8 = k_f8.as_u8_mut();
        let v8 = v_f8.as_u8_mut();
        for row in 0..ring_us {
            for kh in 0..KV_HEADS_US {
                let mut khv = [0.0f32; HEAD_DIM_US];
                let mut vhv = [0.0f32; HEAD_DIM_US];
                for d in 0..HEAD_DIM_US {
                    khv[d] = bf_round(rng_f32(&mut rng) * 0.4);
                    vhv[d] = bf_round(rng_f32(&mut rng) * 0.4);
                    let idx = row * KV_DIM_US + kh * HEAD_DIM_US + d;
                    kbp[idx] = f32_to_bf16(khv[d]);
                    vbp[idx] = f32_to_bf16(vhv[d]);
                }
                fp8_kv_pack_head(k8, row, kh, &khv);
                fp8_kv_pack_head(v8, row, kh, &vhv);
            }
        }
    }
    for val in r_out.as_f32_mut() {
        *val = rng_f32(&mut rng) * 0.3;
    }
    for val in rel_t.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.2);
    }
    for val in sink.as_f32_mut() {
        *val = rng_f32(&mut rng);
    }
    for val in gate.as_f32_mut() {
        *val = rng_f32(&mut rng);
    }

    let adp = AttendDecodeParam {
        rows: m_rows,
        q_stride,
        pos0,
        ring_rows,
        window: WINDOW,
        nparts,
        part_stride: nparts,
        ..AttendDecodeParam::default()
    };
    let row_chunks = m_rows.div_ceil(4);
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part,
        &[
            q_hm.as_buf(),
            k_bf.as_buf(),
            v_bf.as_buf(),
            r_out.as_buf(),
            rel_t.as_buf(),
            dummy_t.as_buf(),
            part.as_buf(),
        ],
        &adp,
        [KV_HEADS, nparts, m_rows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_ref.as_buf(),
        ],
        &adp,
        [HEADS, m_rows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_m,
        &[
            q_hm.as_buf(),
            k_bf.as_buf(),
            v_bf.as_buf(),
            r_out.as_buf(),
            rel_t.as_buf(),
            part.as_buf(),
        ],
        &adp,
        [HEADS * row_chunks, nparts, 1],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_mul.as_buf(),
        ],
        &adp,
        [HEADS, m_rows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let mut m_bf_err = 0.0f32;
    for (&a, &b) in out_ref.as_f32().iter().zip(out_mul.as_f32().iter()) {
        m_bf_err = m_bf_err.max((a - b).abs());
    }
    checks.check_err(
        "ink2_attend_part_rel_multi (window wrap)",
        m_bf_err,
        TOL_MULTI_ATTN,
    );

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part_fp8,
        &[
            q_hm.as_buf(),
            k_f8.as_buf(),
            v_f8.as_buf(),
            r_out.as_buf(),
            rel_t.as_buf(),
            dummy_t.as_buf(),
            part.as_buf(),
        ],
        &adp,
        [KV_HEADS, nparts, m_rows],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_ref.as_buf(),
        ],
        &adp,
        [HEADS, m_rows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_fp8_m,
        &[
            q_hm.as_buf(),
            k_f8.as_buf(),
            v_f8.as_buf(),
            r_out.as_buf(),
            rel_t.as_buf(),
            part.as_buf(),
        ],
        &adp,
        [HEADS * row_chunks, nparts, 1],
        [DECODE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[
            part.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_mul.as_buf(),
        ],
        &adp,
        [HEADS, m_rows, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let mut m_f8_err = 0.0f32;
    for (&a, &b) in out_ref.as_f32().iter().zip(out_mul.as_f32().iter()) {
        m_f8_err = m_f8_err.max((a - b).abs());
    }
    checks.check_err(
        "ink2_attend_part_fp8_rel_multi (window wrap)",
        m_f8_err,
        TOL_MULTI_ATTN,
    );

    // 4. ink2_sconv_static_add (in-place ring update for rows = 8) & ink2_loop_reset_copy.
    let sc_dim = 128usize;
    let sc_rows = 8usize;
    let sc_ring_rows = 19usize;
    let mut sc_x = TestBuf::alloc(gpu, slot, sc_rows * sc_dim * size_of::<f32>());
    let mut sc_res = TestBuf::alloc(gpu, slot, sc_rows * sc_dim * size_of::<f32>());
    let sc_out = TestBuf::alloc(gpu, slot, sc_rows * sc_dim * size_of::<f32>());
    let mut sc_ring = TestBuf::alloc(gpu, slot, sc_ring_rows * sc_dim * size_of::<f32>());
    let mut sc_w = TestBuf::alloc(gpu, slot, sc_dim * SCONV_K_US * size_of::<f32>());
    sc_ring.as_u8_mut().fill(0);
    {
        let sx = sc_x.as_f32_mut();
        let sr = sc_res.as_f32_mut();
        for i in 0..(sc_rows * sc_dim) {
            sx[i] = rng_f32(&mut rng);
            sr[i] = rng_f32(&mut rng);
        }
    }
    for val in sc_w.as_f32_mut() {
        *val = rng_f32(&mut rng) * 0.5;
    }
    let sp = SconvParam {
        rows: sc_rows as u32,
        dim: sc_dim as u32,
        ring_rows: sc_ring_rows as u32,
        pos0: 0,
        round: 1,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_sconv_add,
        &[
            sc_x.as_buf(),
            sc_ring.as_buf(),
            sc_w.as_buf(),
            sc_res.as_buf(),
            sc_out.as_buf(),
        ],
        &sp,
        [(sc_dim as u32).div_ceil(64), sc_rows as u32, 1],
        [64, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    {
        let sx = sc_x.as_f32();
        let sr = sc_res.as_f32();
        let so = sc_out.as_f32();
        let sring = sc_ring.as_f32();
        let sw = sc_w.as_f32();
        let mut sc_err = 0.0f32;
        for r in 0..sc_rows {
            for c in 0..sc_dim {
                let mut sum = 0.0f32;
                for lag in 0..SCONV_K_US {
                    if r < lag {
                        continue;
                    }
                    sum += sw[c * SCONV_K_US + (SCONV_K_US - 1 - lag)] * sx[(r - lag) * sc_dim + c];
                }
                let conv = bf_round((sum + sx[r * sc_dim + c]) * STATIC_SCONV_SCALE);
                let expected = bf_round(sr[r * sc_dim + c] + conv);
                sc_err = sc_err.max((so[r * sc_dim + c] - expected).abs());
                sc_err = sc_err.max((sring[r * sc_dim + c] - sx[r * sc_dim + c]).abs());
            }
        }
        checks.check_err("ink2_sconv_static_add (in-place ring)", sc_err, TOL_F32);
    }

    let ncpy = (sc_rows * sc_dim) as u32;
    let ncpy_us = ncpy as usize;
    let mut lc_a = TestBuf::alloc(gpu, slot, ncpy_us * size_of::<f32>());
    let lc_b = TestBuf::alloc(gpu, slot, ncpy_us * size_of::<f32>());
    let mut lc_c = TestBuf::alloc(gpu, slot, ncpy_us * size_of::<f32>());
    let lc_d = TestBuf::alloc(gpu, slot, ncpy_us * size_of::<f32>());
    let mut lc_e = TestBuf::alloc(gpu, slot, ncpy_us * size_of::<f32>());
    {
        let la = lc_a.as_f32_mut();
        let lc = lc_c.as_f32_mut();
        let le = lc_e.as_f32_mut();
        for i in 0..ncpy_us {
            let fi = i as f32;
            la[i] = fi + 1.0;
            lc[i] = fi + 100.0;
            le[i] = fi + 200.0;
        }
    }
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_loop_copy,
        &[
            lc_a.as_buf(),
            lc_b.as_buf(),
            lc_c.as_buf(),
            lc_d.as_buf(),
            lc_e.as_buf(),
        ],
        &ncpy,
        [ncpy.div_ceil(256), 1, 1],
        [256, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let lb = lc_b.as_f32();
    let ld = lc_d.as_f32();
    let lc = lc_c.as_f32();
    let mut lc_err = 0.0f32;
    for i in 0..ncpy_us {
        let fi = i as f32;
        lc_err = lc_err.max((lb[i] - (fi + 1.0)).abs());
        lc_err = lc_err.max((ld[i] - (fi + 100.0)).abs());
        lc_err = lc_err.max((lc[i] - (fi + 200.0)).abs());
    }
    checks.check_err("ink2_loop_reset_copy", lc_err, TOL_F32);
}

/// Tests linear sliding-window staging, prefill MoE grouping, FP16 MoE GEMMs, and matmul2d gates.
fn test_prefill_overhaul_kernels(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_stage = find_kernel(gpu, c"ink2_slide_kv_stage");
    let k_stage_fp8 = find_kernel(gpu, c"ink2_slide_kv_stage_fp8");
    let k_sprep = find_kernel(gpu, c"ink2_qkvr_prep_slide_prefill");
    let k_sprep_fp8 = find_kernel(gpu, c"ink2_qkvr_prep_fp8_slide_prefill");
    let k_pref = find_kernel(gpu, c"ink2_attend_prefill_rel");
    let k_grp_pref = find_kernel(gpu, c"ink2_moe_group_prefill");
    let k_gather_f16 = find_kernel(gpu, c"ink2_moe_gather_f16");
    let k_nv_up_f16 = find_kernel(gpu, c"ink2_moe_nvfp4_up_mm_f16");
    let k_nv_dn_f16 = find_kernel(gpu, c"ink2_moe_nvfp4_down_mm_f16");
    let k_mx_up_f16 = find_kernel(gpu, c"ink2_moe_mxfp8_up_mm_f16");
    let k_mx_dn_f16 = find_kernel(gpu, c"ink2_moe_mxfp8_down_mm_f16");
    let k_mg = find_kernel(gpu, c"ink2_msg_gate_apply");
    let k_mg_mm = find_kernel(gpu, c"ink2_msg_gate_apply_mm");
    let k_mg3 = find_kernel(gpu, c"ink2_msg_gate_apply_3");
    let k_mg3_mm = find_kernel(gpu, c"ink2_msg_gate_apply_3_mm");
    let k_md3_mm = find_kernel(gpu, c"ink2_msg_down_3_mm");
    let k_mm_bf16 = find_kernel(gpu, c"mm_bf16");
    let k_mm_narrow = find_kernel(gpu, c"ink2_mm_bf16_narrow");

    let mut rng = 0x77cc_3399u32;

    // 1. Sliding-window staging + prep across ring wrap-around for BF16 and FP8 KV.
    let ring = WINDOW + 16;
    let pos0 = WINDOW;
    let rows = 128u32;
    let hist_lo = pos0 + 1 - WINDOW;
    let hist_n = pos0 - hist_lo;
    let slab_rows = hist_n + rows;
    let q_stride = rows.next_multiple_of(Q_PAD);
    let q_tiles = rows.div_ceil(PREFILL_Q_GROUP);

    let ring_us = ring as usize;
    let pos0_us = pos0 as usize;
    let rows_us = rows as usize;
    let hist_lo_us = hist_lo as usize;
    let hist_n_us = hist_n as usize;
    let slab_rows_us = slab_rows as usize;
    let q_stride_us = q_stride as usize;

    let mut q_in = TestBuf::alloc(gpu, slot, rows_us * Q_DIM_US * size_of::<f32>());
    let mut k_in = TestBuf::alloc(gpu, slot, rows_us * KV_DIM_US * size_of::<f32>());
    let mut v_in = TestBuf::alloc(gpu, slot, rows_us * KV_DIM_US * size_of::<f32>());
    let mut r_in = TestBuf::alloc(gpu, slot, rows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut q_sc = TestBuf::alloc(gpu, slot, Q_DIM_US * size_of::<f32>());
    let mut r_sc = TestBuf::alloc(gpu, slot, HEADS_US * D_REL_US * size_of::<f32>());
    let mut rel_t = TestBuf::alloc(gpu, slot, REL_EXTENT_US * D_REL_US * size_of::<u16>());
    let mut sink = TestBuf::alloc(gpu, slot, rows_us * HEADS_US * size_of::<f32>());
    let mut gate = TestBuf::alloc(gpu, slot, rows_us * Q_DIM_US * size_of::<f32>());
    let q_hm = TestBuf::alloc(
        gpu,
        slot,
        HEADS_US * q_stride_us * HEAD_DIM_US * size_of::<u16>(),
    );
    let r_out = TestBuf::alloc(gpu, slot, rows_us * HEADS_US * D_REL_US * size_of::<f32>());
    let mut k_ring = TestBuf::alloc(gpu, slot, ring_us * KV_DIM_US * size_of::<u16>());
    let mut v_ring = TestBuf::alloc(gpu, slot, ring_us * KV_DIM_US * size_of::<u16>());
    let mut k_ring_f8 = TestBuf::alloc(gpu, slot, ring_us * FP8_KV_ROW_BYTES);
    let mut v_ring_f8 = TestBuf::alloc(gpu, slot, ring_us * FP8_KV_ROW_BYTES);
    let k_slab = TestBuf::alloc(gpu, slot, slab_rows_us * KV_DIM_US * size_of::<u16>());
    let v_slab = TestBuf::alloc(gpu, slot, slab_rows_us * KV_DIM_US * size_of::<u16>());
    let k_slab_f8 = TestBuf::alloc(gpu, slot, slab_rows_us * KV_DIM_US * size_of::<u16>());
    let v_slab_f8 = TestBuf::alloc(gpu, slot, slab_rows_us * KV_DIM_US * size_of::<u16>());
    let out_ref = TestBuf::alloc(gpu, slot, rows_us * Q_DIM_US * size_of::<f32>());

    {
        let qip = q_in.as_f32_mut();
        let gp = gate.as_f32_mut();
        for i in 0..(rows_us * Q_DIM_US) {
            qip[i] = rng_f32(&mut rng) * 2.0;
            gp[i] = rng_f32(&mut rng);
        }
    }
    {
        let kip = k_in.as_f32_mut();
        let vip = v_in.as_f32_mut();
        for i in 0..(rows_us * KV_DIM_US) {
            kip[i] = rng_f32(&mut rng) * 2.0;
            vip[i] = rng_f32(&mut rng) * 2.0;
        }
    }
    for val in r_in.as_f32_mut() {
        *val = rng_f32(&mut rng) * 1.5;
    }
    for val in q_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    for val in r_sc.as_f32_mut() {
        *val = 0.5 + rng_f32(&mut rng) * 0.5;
    }
    for val in rel_t.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.2);
    }
    for val in sink.as_f32_mut() {
        *val = rng_f32(&mut rng);
    }

    let mut hist_k_orig = vec![0u16; ring_us * KV_DIM_US];
    let mut hist_v_orig = vec![0u16; ring_us * KV_DIM_US];
    {
        let kf8 = k_ring_f8.as_u8_mut();
        let vf8 = v_ring_f8.as_u8_mut();
        for sl in 0..ring_us {
            let valid = (1..WINDOW_US).contains(&sl);
            for kh in 0..KV_HEADS_US {
                let mut kv = [0.0f32; HEAD_DIM_US];
                let mut vv = [0.0f32; HEAD_DIM_US];
                for d in 0..HEAD_DIM_US {
                    let kb = if valid {
                        f32_to_bf16(rng_f32(&mut rng) * 0.6)
                    } else {
                        BF16_QNAN
                    };
                    let vb = if valid {
                        f32_to_bf16(rng_f32(&mut rng) * 0.6)
                    } else {
                        BF16_QNAN
                    };
                    let idx = sl * KV_DIM_US + kh * HEAD_DIM_US + d;
                    hist_k_orig[idx] = kb;
                    hist_v_orig[idx] = vb;
                    kv[d] = if valid { bf16_to_f32(kb) } else { 0.0 };
                    vv[d] = if valid { bf16_to_f32(vb) } else { 0.0 };
                }
                fp8_kv_pack_head(kf8, sl, kh, &kv);
                fp8_kv_pack_head(vf8, sl, kh, &vv);
            }
        }
    }
    k_ring.as_u16_mut().copy_from_slice(&hist_k_orig);
    v_ring.as_u16_mut().copy_from_slice(&hist_v_orig);

    let ssp = SlideStageParam {
        hist_lo,
        hist_n,
        ring_rows: ring,
    };
    let spp = SlidePrepParam {
        rows,
        q_stride,
        pos0,
        hist_n,
        ring_rows: ring,
    };
    let app = AttendPrefillParam {
        rows,
        q_stride,
        pos0: hist_n,
        window: WINDOW,
        ..AttendPrefillParam::default()
    };

    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_stage,
        &[
            k_ring.as_buf(),
            v_ring.as_buf(),
            k_slab.as_buf(),
            v_slab.as_buf(),
        ],
        &ssp,
        [hist_n, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_sprep,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_ring.as_buf(),
            v_ring.as_buf(),
            k_slab.as_buf(),
            v_slab.as_buf(),
            r_out.as_buf(),
        ],
        &spp,
        [QKVR_HEADS, rows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref,
        &[
            q_hm.as_buf(),
            k_slab.as_buf(),
            v_slab.as_buf(),
            r_out.as_buf(),
            rel_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_ref.as_buf(),
        ],
        &app,
        [q_tiles * HEADS, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let ksl = k_slab.as_u16();
        let vsl = v_slab.as_u16();
        let krp = k_ring.as_u16();
        let vrp = v_ring.as_u16();
        let mut stage_ok = true;
        for r in 0..hist_n_us {
            let sl = (hist_lo_us + r) % ring_us;
            let dst = r * KV_DIM_US;
            let src = sl * KV_DIM_US;
            if ksl[dst..(dst + KV_DIM_US)] != hist_k_orig[src..(src + KV_DIM_US)]
                || vsl[dst..(dst + KV_DIM_US)] != hist_v_orig[src..(src + KV_DIM_US)]
            {
                stage_ok = false;
                break;
            }
        }
        if stage_ok {
            for r in 0..rows_us {
                let sl = (pos0_us + r) % ring_us;
                let dst = (hist_n_us + r) * KV_DIM_US;
                let src = sl * KV_DIM_US;
                if ksl[dst..(dst + KV_DIM_US)] != krp[src..(src + KV_DIM_US)]
                    || vsl[dst..(dst + KV_DIM_US)] != vrp[src..(src + KV_DIM_US)]
                {
                    stage_ok = false;
                    break;
                }
            }
        }
        if stage_ok && out_ref.as_f32().iter().any(|v| !v.is_finite()) {
            stage_ok = false;
        }
        checks.check(
            stage_ok,
            "ink2_slide_kv_stage + ink2_qkvr_prep_slide_prefill wrap",
        );
    }

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_stage_fp8,
        &[
            k_ring_f8.as_buf(),
            v_ring_f8.as_buf(),
            k_slab_f8.as_buf(),
            v_slab_f8.as_buf(),
        ],
        &ssp,
        [hist_n, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_sprep_fp8,
        &[
            q_in.as_buf(),
            k_in.as_buf(),
            v_in.as_buf(),
            r_in.as_buf(),
            q_sc.as_buf(),
            r_sc.as_buf(),
            q_hm.as_buf(),
            k_ring_f8.as_buf(),
            v_ring_f8.as_buf(),
            k_slab_f8.as_buf(),
            v_slab_f8.as_buf(),
            r_out.as_buf(),
        ],
        &spp,
        [QKVR_HEADS, rows, 1],
        [QKVR_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_pref,
        &[
            q_hm.as_buf(),
            k_slab_f8.as_buf(),
            v_slab_f8.as_buf(),
            r_out.as_buf(),
            rel_t.as_buf(),
            sink.as_buf(),
            gate.as_buf(),
            out_ref.as_buf(),
        ],
        &app,
        [q_tiles * HEADS, 1, 1],
        [PREFILL_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let f8_stage_ok = out_ref.as_f32().iter().all(|v| v.is_finite());
    checks.check(
        f8_stage_ok,
        "ink2_slide_kv_stage_fp8 + qkvr_prep_fp8_slide_prefill",
    );

    // 2. ink2_moe_group_prefill on 134 rows (1072 pairs).
    let g_rows = 134u32;
    let g_pairs = g_rows * TOPK;
    let g_pairs_us = g_pairs as usize;
    let mm_cap = EXPERTS_US + (g_pairs / MM_GROUP_MAX) as usize + 1;

    let mut rids = TestBuf::alloc(gpu, slot, g_pairs_us * size_of::<u32>());
    let mut rw = TestBuf::alloc(gpu, slot, g_pairs_us * size_of::<f32>());
    let ptok = TestBuf::alloc(gpu, slot, g_pairs_us * size_of::<i32>());
    let pw = TestBuf::alloc(gpu, slot, g_pairs_us * size_of::<f32>());
    let tp = TestBuf::alloc(gpu, slot, g_pairs_us * size_of::<i32>());
    let mv_t = TestBuf::alloc(gpu, slot, EXPERTS_US * size_of::<MoeTile>());
    let mm_t = TestBuf::alloc(gpu, slot, mm_cap * size_of::<MoeTile>());
    let ind_b = TestBuf::alloc(gpu, slot, 15 * size_of::<u32>());

    let mut exp_cnt = [0u32; EXPERTS_US];
    {
        let idp = rids.as_u32_mut();
        let rwp = rw.as_f32_mut();
        for r in 0..(g_rows as usize) {
            idp[r * TOPK_US] = 0;
            idp[r * TOPK_US + 1] = if r < 70 { 1 } else { 2 };
            for k in 2..TOPK_US {
                idp[r * TOPK_US + k] = 3 + ((r as u32 * 7 + k as u32 * 13) % (EXPERTS - 3));
            }
            for k in 0..TOPK_US {
                exp_cnt[idp[r * TOPK_US + k] as usize] += 1;
                rwp[r * TOPK_US + k] = 0.05 + 0.01 * (k as f32);
            }
        }
    }
    let gip = MoeIndParamLocal {
        rows: g_rows,
        topk: TOPK,
        gx13_mv: 128,
        gx2_mv: 72,
        gx13_mm: 64,
        gx2_mm: 36,
        gx_gather: 18,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_grp_pref,
        &[
            rids.as_buf(),
            rw.as_buf(),
            ptok.as_buf(),
            pw.as_buf(),
            tp.as_buf(),
            mv_t.as_buf(),
            mm_t.as_buf(),
            ind_b.as_buf(),
        ],
        &gip,
        [1, 1, 1],
        [ROUTE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut want_mv = 0u32;
    let mut want_mm = 0u32;
    for &cnt in &exp_cnt {
        let full = cnt / MM_GROUP_MAX;
        let rem = cnt - full * MM_GROUP_MAX;
        if (1..=8).contains(&rem) {
            want_mv += 1;
        }
        want_mm += full + u32::from(rem > 8);
    }
    let ip = ind_b.as_u32();
    let mut gp_ok = ip[1] == want_mv
        && ip[4] == want_mv
        && ip[10] == want_mm
        && ip[13] == want_mm
        && ip[7] == g_pairs;
    let ptp = ptok.as_i32();
    let pwp = pw.as_f32();
    let tpp = tp.as_i32();
    let rwp = rw.as_f32();
    if gp_ok {
        for p in 0..g_pairs_us {
            let pos = tpp[p];
            if !(0..(g_pairs as i32)).contains(&pos) {
                gp_ok = false;
                break;
            }
            let pu = pos as usize;
            if ptp[pu] != (p / TOPK_US) as i32 || (pwp[pu] - rwp[p]).abs() > TOL_F32 {
                gp_ok = false;
                break;
            }
        }
    }
    let mut sum_pairs = 0u32;
    if gp_ok {
        for tl in &mv_t.as_slice::<MoeTile>()[..(want_mv as usize)] {
            sum_pairs += tl.count;
            if !(1..=8).contains(&tl.count) {
                gp_ok = false;
                break;
            }
        }
    }
    if gp_ok {
        for tl in &mm_t.as_slice::<MoeTile>()[..(want_mm as usize)] {
            sum_pairs += tl.count;
            if !(9..=MM_GROUP_MAX).contains(&tl.count) {
                gp_ok = false;
                break;
            }
        }
    }
    if sum_pairs != g_pairs {
        gp_ok = false;
    }
    checks.check(
        gp_ok,
        "ink2_moe_group_prefill partitions 64-pair mm + <=8 tail mv",
    );

    // 3. Adaptive 32/64-row FP16 NVFP4 and native hardware MXFP8 MoE GEMMs.
    let f_dim = 256u32;
    let f_inter = 128u32;
    let f_n13 = 2 * f_inter;
    let f_nexp = 3u32;
    let f_counts = [20u32, 32, 56];
    let f_pairs = f_counts[0] + f_counts[1] + f_counts[2];

    let f_dim_us = f_dim as usize;
    let f_inter_us = f_inter as usize;
    let f_n13_us = f_n13 as usize;
    let f_nexp_us = f_nexp as usize;
    let f_pairs_us = f_pairs as usize;
    let mm_grp_us = MM_GROUP_MAX as usize;

    let mut fx = TestBuf::alloc(gpu, slot, f_pairs_us * f_dim_us * size_of::<f32>());
    let mut fx_f16 = TestBuf::alloc(
        gpu,
        slot,
        (f_pairs_us + mm_grp_us) * f_dim_us * size_of::<u16>(),
    );
    let mut fh_f16 = TestBuf::alloc(
        gpu,
        slot,
        (f_pairs_us + mm_grp_us) * f_inter_us * size_of::<u16>(),
    );
    let fy_pair = TestBuf::alloc(gpu, slot, f_pairs_us * f_dim_us * size_of::<f32>());
    let mut f_ptok = TestBuf::alloc(gpu, slot, f_pairs_us * size_of::<i32>());
    let mut f_pw = TestBuf::alloc(gpu, slot, f_pairs_us * size_of::<f32>());
    let mut f_tiles = TestBuf::alloc(gpu, slot, f_nexp_us * size_of::<MoeTile>());
    fx_f16.as_u8_mut().fill(0);
    fh_f16.as_u8_mut().fill(0);
    for val in fx.as_f32_mut() {
        *val = bf_round(rng_f32(&mut rng) * 0.5);
    }
    {
        let fpt = f_ptok.as_i32_mut();
        let fpw = f_pw.as_f32_mut();
        for i in 0..f_pairs_us {
            fpt[i] = i as i32;
            fpw[i] = 0.4 + rng_f32(&mut rng) * 0.3;
        }
    }
    {
        let ft = f_tiles.as_slice_mut::<MoeTile>();
        let mut f_off = 0u32;
        for (e, (&cnt, slot_tile)) in f_counts.iter().zip(ft.iter_mut()).enumerate() {
            *slot_tile = MoeTile {
                expert: e as u32,
                start: f_off,
                count: cnt,
                pad: 0,
            };
            f_off += cnt;
        }
    }

    // 3a. NVFP4 FP16 adaptive GEMM (includes subnormal FP8 scale bytes 0x01..0x07).
    let mut fnv_w13 = TestBuf::alloc(gpu, slot, f_nexp_us * f_n13_us * (f_dim_us / 2));
    let mut fnv_s13 = TestBuf::alloc(
        gpu,
        slot,
        f_nexp_us * f_n13_us * (f_dim_us / NVFP4_BLOCK_US),
    );
    let mut fnv_f13 = TestBuf::alloc(gpu, slot, f_nexp_us * size_of::<f32>());
    let mut fnv_w2 = TestBuf::alloc(gpu, slot, f_nexp_us * f_dim_us * (f_inter_us / 2));
    let mut fnv_s2 = TestBuf::alloc(
        gpu,
        slot,
        f_nexp_us * f_dim_us * (f_inter_us / NVFP4_BLOCK_US),
    );
    let mut fnv_f2 = TestBuf::alloc(gpu, slot, f_nexp_us * size_of::<f32>());
    let mut fnv_refs = TestBuf::alloc(gpu, slot, f_nexp_us * size_of::<ExpertRef>());

    for b in fnv_w13.as_u8_mut() {
        *b = rng_next(&mut rng) as u8;
    }
    for (i, b) in fnv_s13.as_u8_mut().iter_mut().enumerate() {
        *b = if (i & 15) == 0 {
            (1 + (rng_next(&mut rng) % 7)) as u8
        } else {
            (0x24 + (rng_next(&mut rng) % 0x14)) as u8
        };
    }
    for b in fnv_w2.as_u8_mut() {
        *b = rng_next(&mut rng) as u8;
    }
    for (i, b) in fnv_s2.as_u8_mut().iter_mut().enumerate() {
        *b = if (i & 15) == 0 {
            (1 + (rng_next(&mut rng) % 7)) as u8
        } else {
            (0x24 + (rng_next(&mut rng) % 0x14)) as u8
        };
    }
    {
        let f13 = fnv_f13.as_f32_mut();
        let f2 = fnv_f2.as_f32_mut();
        let refs = fnv_refs.as_slice_mut::<ExpertRef>();
        for e in 0..f_nexp_us {
            f13[e] = 0.13 + 0.03 * (e as f32);
            f2[e] = 0.11 + 0.04 * (e as f32);
            refs[e] = ExpertRef {
                w13: fnv_w13.gpu_addr() + (e * f_n13_us * (f_dim_us / 2)) as u64,
                s13: fnv_s13.gpu_addr() + (e * f_n13_us * (f_dim_us / NVFP4_BLOCK_US)) as u64,
                w2: fnv_w2.gpu_addr() + (e * f_dim_us * (f_inter_us / 2)) as u64,
                s2: fnv_s2.gpu_addr() + (e * f_dim_us * (f_inter_us / NVFP4_BLOCK_US)) as u64,
            };
        }
    }

    let f_dim4 = f_dim / VEC4_WIDTH;
    let fmp13 = MoeParam {
        n: f_n13,
        k: f_dim,
        npairs: f_pairs,
        ntiles: f_nexp,
        gate_cap: GATE_CAP,
        up_cap: UP_CAP,
    };
    let fmp2 = MoeParam {
        n: f_dim,
        k: f_inter,
        npairs: f_pairs,
        ntiles: f_nexp,
        gate_cap: GATE_CAP,
        up_cap: UP_CAP,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    declare_reads(
        &mut cmd,
        &[
            fnv_w13.as_buf(),
            fnv_s13.as_buf(),
            fnv_w2.as_buf(),
            fnv_s2.as_buf(),
        ],
    );
    run_op(
        &mut cmd,
        k_gather_f16,
        &[fx.as_buf(), f_ptok.as_buf(), fx_f16.as_buf()],
        &f_dim4,
        [f_dim4.div_ceil(32), f_pairs, 1],
        [32, 1, 1],
    );
    run_op(
        &mut cmd,
        k_nv_up_f16,
        &[
            fnv_refs.as_buf(),
            fnv_f13.as_buf(),
            fx_f16.as_buf(),
            f_tiles.as_buf(),
            fh_f16.as_buf(),
        ],
        &fmp13,
        [f_n13 / MM_TILE, f_nexp, 1],
        [MM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_nv_dn_f16,
        &[
            fnv_refs.as_buf(),
            fnv_f2.as_buf(),
            fh_f16.as_buf(),
            f_pw.as_buf(),
            f_tiles.as_buf(),
            fy_pair.as_buf(),
        ],
        &fmp2,
        [f_dim / MM_TILE, f_nexp, 1],
        [MM_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let fnw13 = fnv_w13.as_u8();
        let fns13 = fnv_s13.as_u8();
        let fnw2 = fnv_w2.as_u8();
        let fns2 = fnv_s2.as_u8();
        let f13 = fnv_f13.as_f32();
        let f2 = fnv_f2.as_f32();
        let fxp = fx.as_f32();
        let fpwp = f_pw.as_f32();
        let fyp = fy_pair.as_f32();
        let mut nv_f16_err = 0.0f32;
        for tl in f_tiles.as_slice::<MoeTile>() {
            let ex = tl.expert as usize;
            for r in 0..(tl.count as usize) {
                let pr = (tl.start as usize) + r;
                let mut href = [0.0f32; 128];
                for (j, slot_h) in href.iter_mut().enumerate() {
                    let mut ag = 0.0f64;
                    let mut au = 0.0f64;
                    for c in 0..f_dim_us {
                        let bg = fnw13[(ex * f_n13_us + 2 * j) * (f_dim_us / 2) + c / 2];
                        let bu = fnw13[(ex * f_n13_us + 2 * j + 1) * (f_dim_us / 2) + c / 2];
                        let ng = if (c & 1) != 0 {
                            bg >> E2M1_SHIFT
                        } else {
                            bg & E2M1_MASK
                        };
                        let nu = if (c & 1) != 0 {
                            bu >> E2M1_SHIFT
                        } else {
                            bu & E2M1_MASK
                        };
                        let vg = E2M1_TABLE[ng as usize];
                        let vu = E2M1_TABLE[nu as usize];
                        let sg = e4m3_to_f32(
                            fns13[(ex * f_n13_us + 2 * j) * (f_dim_us / NVFP4_BLOCK_US)
                                + c / NVFP4_BLOCK_US],
                        );
                        let su = e4m3_to_f32(
                            fns13[(ex * f_n13_us + 2 * j + 1) * (f_dim_us / NVFP4_BLOCK_US)
                                + c / NVFP4_BLOCK_US],
                        );
                        let xv = f64::from(fxp[pr * f_dim_us + c]);
                        ag += f64::from(vg * sg * f13[ex]) * xv;
                        au += f64::from(vu * su * f13[ex]) * xv;
                    }
                    *slot_h = cpu_softcapped_swiglu(bf_round(ag as f32), bf_round(au as f32));
                }
                for d in 0..f_dim_us {
                    let mut acc = 0.0f64;
                    for (j, &hv) in href.iter().enumerate() {
                        let b = fnw2[(ex * f_dim_us + d) * (f_inter_us / 2) + j / 2];
                        let nib = if (j & 1) != 0 {
                            b >> E2M1_SHIFT
                        } else {
                            b & E2M1_MASK
                        };
                        let v = E2M1_TABLE[nib as usize];
                        let s = e4m3_to_f32(
                            fns2[(ex * f_dim_us + d) * (f_inter_us / NVFP4_BLOCK_US)
                                + j / NVFP4_BLOCK_US],
                        );
                        acc += f64::from(v * s * f2[ex]) * f64::from(hv);
                    }
                    let expected = bf_round(acc as f32) * fpwp[pr];
                    nv_f16_err = nv_f16_err.max((fyp[pr * f_dim_us + d] - expected).abs());
                }
            }
        }
        checks.check_err(
            "ink2_moe_nvfp4_mm_f16 (32/64/128 tiles)",
            nv_f16_err,
            TOL_BF16,
        );
    }

    // 3b. Native hardware half x MXFP8 GEMM (32/64/128 tiles).
    let mut fmx_w13 = TestBuf::alloc(gpu, slot, f_nexp_us * f_n13_us * f_dim_us);
    let mut fmx_s13 = TestBuf::alloc(
        gpu,
        slot,
        f_nexp_us * f_n13_us * (f_dim_us / MXFP8_BLOCK_US),
    );
    let mut fmx_w2 = TestBuf::alloc(gpu, slot, f_nexp_us * f_dim_us * f_inter_us);
    let mut fmx_s2 = TestBuf::alloc(
        gpu,
        slot,
        f_nexp_us * f_dim_us * (f_inter_us / MXFP8_BLOCK_US),
    );
    let mut fmx_refs = TestBuf::alloc(gpu, slot, f_nexp_us * size_of::<ExpertRef>());

    for slot_b in fmx_w13.as_u8_mut() {
        let mut c = rng_next(&mut rng) as u8;
        if (c & 0x7f) == 0x7f {
            c &= 0xfe;
        }
        *slot_b = c;
    }
    for slot_b in fmx_s13.as_u8_mut() {
        *slot_b = (119 + (rng_next(&mut rng) % 4)) as u8;
    }
    for slot_b in fmx_w2.as_u8_mut() {
        let mut c = rng_next(&mut rng) as u8;
        if (c & 0x7f) == 0x7f {
            c &= 0xfe;
        }
        *slot_b = c;
    }
    for slot_b in fmx_s2.as_u8_mut() {
        *slot_b = (119 + (rng_next(&mut rng) % 4)) as u8;
    }
    {
        let refs = fmx_refs.as_slice_mut::<ExpertRef>();
        for (e, slot_ref) in refs.iter_mut().enumerate() {
            *slot_ref = ExpertRef {
                w13: fmx_w13.gpu_addr() + (e * f_n13_us * f_dim_us) as u64,
                s13: fmx_s13.gpu_addr() + (e * f_n13_us * (f_dim_us / MXFP8_BLOCK_US)) as u64,
                w2: fmx_w2.gpu_addr() + (e * f_dim_us * f_inter_us) as u64,
                s2: fmx_s2.gpu_addr() + (e * f_dim_us * (f_inter_us / MXFP8_BLOCK_US)) as u64,
            };
        }
    }

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    declare_reads(
        &mut cmd,
        &[
            fmx_w13.as_buf(),
            fmx_s13.as_buf(),
            fmx_w2.as_buf(),
            fmx_s2.as_buf(),
        ],
    );
    run_op(
        &mut cmd,
        k_mx_up_f16,
        &[
            fmx_refs.as_buf(),
            fx_f16.as_buf(),
            f_tiles.as_buf(),
            fh_f16.as_buf(),
        ],
        &fmp13,
        [f_n13 / MM_TILE, f_nexp, 1],
        [MM_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_mx_dn_f16,
        &[
            fmx_refs.as_buf(),
            fh_f16.as_buf(),
            f_pw.as_buf(),
            f_tiles.as_buf(),
            fy_pair.as_buf(),
        ],
        &fmp2,
        [f_dim / MM_TILE, f_nexp, 1],
        [MM_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let fmw13 = fmx_w13.as_u8();
        let fms13 = fmx_s13.as_u8();
        let fmw2 = fmx_w2.as_u8();
        let fms2 = fmx_s2.as_u8();
        let fxp = fx.as_f32();
        let fpwp = f_pw.as_f32();
        let fyp = fy_pair.as_f32();
        let mut mx_f16_err = 0.0f32;
        for tl in f_tiles.as_slice::<MoeTile>() {
            let ex = tl.expert as usize;
            for r in 0..(tl.count as usize) {
                let pr = (tl.start as usize) + r;
                let mut href = [0.0f32; 128];
                for (j, slot_h) in href.iter_mut().enumerate() {
                    let mut ag = 0.0f64;
                    let mut au = 0.0f64;
                    for c in 0..f_dim_us {
                        let vg = e4m3_to_f32(fmw13[(ex * f_n13_us + 2 * j) * f_dim_us + c]);
                        let vu = e4m3_to_f32(fmw13[(ex * f_n13_us + 2 * j + 1) * f_dim_us + c]);
                        let sg = e8m0_to_f32(
                            fms13[(ex * f_n13_us + 2 * j) * (f_dim_us / MXFP8_BLOCK_US)
                                + c / MXFP8_BLOCK_US],
                        );
                        let su = e8m0_to_f32(
                            fms13[(ex * f_n13_us + 2 * j + 1) * (f_dim_us / MXFP8_BLOCK_US)
                                + c / MXFP8_BLOCK_US],
                        );
                        let xv = f64::from(fxp[pr * f_dim_us + c]);
                        ag += f64::from(vg * sg) * xv;
                        au += f64::from(vu * su) * xv;
                    }
                    *slot_h = cpu_softcapped_swiglu(bf_round(ag as f32), bf_round(au as f32));
                }
                for d in 0..f_dim_us {
                    let mut acc = 0.0f64;
                    for (j, &hv) in href.iter().enumerate() {
                        let v = e4m3_to_f32(fmw2[(ex * f_dim_us + d) * f_inter_us + j]);
                        let s = e8m0_to_f32(
                            fms2[(ex * f_dim_us + d) * (f_inter_us / MXFP8_BLOCK_US)
                                + j / MXFP8_BLOCK_US],
                        );
                        acc += f64::from(v * s) * f64::from(hv);
                    }
                    let expected = bf_round(acc as f32) * fpwp[pr];
                    let diff = (fyp[pr * f_dim_us + d] - expected).abs();
                    let denom = expected.abs().max(1.0);
                    mx_f16_err = mx_f16_err.max(diff / denom);
                }
            }
        }
        checks.check_err(
            "ink2_moe_mxfp8_mm_f16 native rel (32/64 tiles)",
            mx_f16_err,
            TOL_MXFP8_REL,
        );
    }

    // 4. Hardware matmul2d message gates (1-way and 3-way).
    let m_rows = 73u32;
    let dim = 2304u32;
    let rank = 64u32;
    let cat_k = 2 * dim;
    let narrow_n = 128u32;

    let m_rows_us = m_rows as usize;
    let dim_us = dim as usize;
    let rank_us = rank as usize;
    let cat_k_us = cat_k as usize;
    let narrow_n_us = narrow_n as usize;

    let mut mh = TestBuf::alloc(gpu, slot, 3 * m_rows_us * dim_us * size_of::<f32>());
    let mut mm = TestBuf::alloc(gpu, slot, 3 * m_rows_us * dim_us * size_of::<f32>());
    let mut mg = TestBuf::alloc(gpu, slot, 3 * m_rows_us * rank_us * size_of::<f32>());
    let mut fw0 = TestBuf::alloc(gpu, slot, dim_us * rank_us * size_of::<u16>());
    let mut gw0 = TestBuf::alloc(gpu, slot, dim_us * rank_us * size_of::<u16>());
    let mut fw1 = TestBuf::alloc(gpu, slot, dim_us * rank_us * size_of::<u16>());
    let mut gw1 = TestBuf::alloc(gpu, slot, dim_us * rank_us * size_of::<u16>());
    let mut fw2 = TestBuf::alloc(gpu, slot, dim_us * rank_us * size_of::<u16>());
    let mut gw2 = TestBuf::alloc(gpu, slot, dim_us * rank_us * size_of::<u16>());
    let mg_out_ref = TestBuf::alloc(gpu, slot, 3 * m_rows_us * dim_us * size_of::<f32>());
    let mg_out_mm = TestBuf::alloc(gpu, slot, 3 * m_rows_us * dim_us * size_of::<f32>());

    {
        let mhp = mh.as_f32_mut();
        let mmp = mm.as_f32_mut();
        for i in 0..(3 * m_rows_us * dim_us) {
            mhp[i] = rng_f32(&mut rng);
            mmp[i] = rng_f32(&mut rng);
        }
    }
    for val in mg.as_f32_mut() {
        *val = bf_round(rng_f32(&mut rng) * 0.5);
    }
    for wbuf in [&mut fw0, &mut gw0, &mut fw1, &mut gw1, &mut fw2, &mut gw2] {
        for val in wbuf.as_u16_mut() {
            *val = f32_to_bf16(rng_f32(&mut rng) * 0.3);
        }
    }

    let mgp = MsgGateParam {
        rows: m_rows,
        dim,
        rank,
        eps: RMS_EPS,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_mg,
        &[
            mh.as_buf(),
            mm.as_buf(),
            mg.as_buf(),
            fw0.as_buf(),
            gw0.as_buf(),
            mg_out_ref.as_buf(),
        ],
        &mgp,
        [dim.div_ceil(MV_ROWS_PER_TG), m_rows.div_ceil(8), 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_mg_mm,
        &[
            mh.as_buf(),
            mm.as_buf(),
            mg.as_buf(),
            fw0.as_buf(),
            gw0.as_buf(),
            mg_out_mm.as_buf(),
        ],
        &mgp,
        [dim.div_ceil(MM_TILE), m_rows.div_ceil(MM_TILE), 1],
        [MM_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let mut mg_err = 0.0f32;
    for (&a, &b) in mg_out_ref.as_f32()[..(m_rows_us * dim_us)]
        .iter()
        .zip(mg_out_mm.as_f32()[..(m_rows_us * dim_us)].iter())
    {
        mg_err = mg_err.max((a - b).abs());
    }
    checks.check_err("ink2_msg_gate_apply_mm vs scalar", mg_err, TOL_MSG_MM);

    let m3p = Msg3Param {
        rows: m_rows,
        dim,
        rank,
        h_stride_rows: m_rows,
        m_stride_rows: m_rows,
        distinct_h: 1,
        eps: RMS_EPS,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_mg3,
        &[
            mh.as_buf(),
            mm.as_buf(),
            mg.as_buf(),
            fw0.as_buf(),
            gw0.as_buf(),
            fw1.as_buf(),
            gw1.as_buf(),
            fw2.as_buf(),
            gw2.as_buf(),
            mg_out_ref.as_buf(),
        ],
        &m3p,
        [dim.div_ceil(MV_ROWS_PER_TG), m_rows.div_ceil(8), 3],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_mg3_mm,
        &[
            mh.as_buf(),
            mm.as_buf(),
            mg.as_buf(),
            fw0.as_buf(),
            gw0.as_buf(),
            fw1.as_buf(),
            gw1.as_buf(),
            fw2.as_buf(),
            gw2.as_buf(),
            mg_out_mm.as_buf(),
        ],
        &m3p,
        [dim.div_ceil(MM_TILE), m_rows.div_ceil(MM_TILE), 3],
        [MM_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);
    let mut mg3_err = 0.0f32;
    for (&a, &b) in mg_out_ref.as_f32().iter().zip(mg_out_mm.as_f32().iter()) {
        mg3_err = mg3_err.max((a - b).abs());
    }
    checks.check_err("ink2_msg_gate_apply_3_mm vs scalar", mg3_err, TOL_MSG_MM);

    // 5. ink2_msg_down_3_mm and ink2_mm_bf16_narrow vs mm_bf16.
    let mut dw0 = TestBuf::alloc(gpu, slot, rank_us * cat_k_us * size_of::<u16>());
    let mut dw1 = TestBuf::alloc(gpu, slot, rank_us * cat_k_us * size_of::<u16>());
    let mut dw2 = TestBuf::alloc(gpu, slot, rank_us * cat_k_us * size_of::<u16>());
    let mut dcat = TestBuf::alloc(gpu, slot, 3 * m_rows_us * cat_k_us * size_of::<f32>());
    let dout_ref = TestBuf::alloc(gpu, slot, 3 * m_rows_us * rank_us * size_of::<f32>());
    let dout_mm = TestBuf::alloc(gpu, slot, 3 * m_rows_us * rank_us * size_of::<f32>());
    let mut nw = TestBuf::alloc(gpu, slot, narrow_n_us * dim_us * size_of::<u16>());
    let nout_ref = TestBuf::alloc(gpu, slot, m_rows_us * narrow_n_us * size_of::<f32>());
    let nout_mm = TestBuf::alloc(gpu, slot, m_rows_us * narrow_n_us * size_of::<f32>());

    {
        let p0 = dw0.as_u16_mut();
        let p1 = dw1.as_u16_mut();
        let p2 = dw2.as_u16_mut();
        for i in 0..(rank_us * cat_k_us) {
            p0[i] = f32_to_bf16(rng_f32(&mut rng) * 0.2);
            p1[i] = f32_to_bf16(rng_f32(&mut rng) * 0.2);
            p2[i] = f32_to_bf16(rng_f32(&mut rng) * 0.2);
        }
    }
    for val in dcat.as_f32_mut() {
        *val = bf_round(rng_f32(&mut rng) * 0.3);
    }
    for val in nw.as_u16_mut() {
        *val = f32_to_bf16(rng_f32(&mut rng) * 0.2);
    }

    let dmk = [m_rows, cat_k];
    let dmp = MmBf16Param {
        m: m_rows,
        n: rank,
        k: cat_k,
        round: 1,
        lda: cat_k,
        ldy: rank,
    };
    let nmp = MmBf16Param {
        m: m_rows,
        n: narrow_n,
        k: dim,
        round: 0,
        lda: dim,
        ldy: narrow_n,
    };
    let dws = [dw0.as_buf(), dw1.as_buf(), dw2.as_buf()];

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_md3_mm,
        &[
            dw0.as_buf(),
            dw1.as_buf(),
            dw2.as_buf(),
            dcat.as_buf(),
            dout_mm.as_buf(),
        ],
        &dmk,
        [m_rows.div_ceil(32), 3, 1],
        [MM_THREADS, 1, 1],
    );
    for (s, &dw_buf) in dws.iter().enumerate() {
        // SAFETY: `mm_bf16` binds slot 0 (`w`), slot 2 (`x`), slot 3 (`y`), slot 4 (`param`).
        unsafe {
            gpu_select_kernel(&raw mut cmd, k_mm_bf16);
            gpu_bind_buffer(&raw mut cmd, 0, dw_buf, 0);
            gpu_bind_buffer(
                &raw mut cmd,
                2,
                dcat.as_buf(),
                s * m_rows_us * cat_k_us * size_of::<f32>(),
            );
            gpu_bind_buffer(
                &raw mut cmd,
                3,
                dout_ref.as_buf(),
                s * m_rows_us * rank_us * size_of::<f32>(),
            );
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                ptr::from_ref(&dmp).cast::<c_void>(),
                size_of::<MmBf16Param>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                m_rows.div_ceil(64) * rank.div_ceil(64),
                1,
                1,
                MM_THREADS,
                1,
                1,
            );
        }
    }
    // SAFETY: `mm_bf16` binds slot 0 (`w`), slot 2 (`x`), slot 3 (`y`), slot 4 (`param`).
    unsafe {
        gpu_select_kernel(&raw mut cmd, k_mm_bf16);
        gpu_bind_buffer(&raw mut cmd, 0, nw.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, mh.as_buf(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, nout_ref.as_buf(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            ptr::from_ref(&nmp).cast::<c_void>(),
            size_of::<MmBf16Param>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            m_rows.div_ceil(64) * narrow_n.div_ceil(64),
            1,
            1,
            MM_THREADS,
            1,
            1,
        );
    }
    run_op(
        &mut cmd,
        k_mm_narrow,
        &[nw.as_buf(), mh.as_buf(), nout_mm.as_buf()],
        &nmp,
        [m_rows.div_ceil(32) * narrow_n.div_ceil(64), 1, 1],
        [MM_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut md3_err = 0.0f32;
    for (&a, &b) in dout_ref.as_f32().iter().zip(dout_mm.as_f32().iter()) {
        md3_err = md3_err.max((a - b).abs());
    }
    let mut nar_err = 0.0f32;
    for (&a, &b) in nout_ref.as_f32().iter().zip(nout_mm.as_f32().iter()) {
        nar_err = nar_err.max((a - b).abs());
    }
    checks.check_err("ink2_msg_down_3_mm vs mm_bf16", md3_err, TOL_BF16);
    checks.check_err("ink2_mm_bf16_narrow vs mm_bf16", nar_err, TOL_F32);
}

/// Runs all Inkling-2-Mini text backbone Metal kernel checks against CPU references.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_inkling2() {
    let ctx = TestGpu::new();
    let mut checks = Checks::new();
    test_embed_norm_and_softcap(ctx.gpu, ctx.slot, &mut checks);
    test_attn_res_and_msg_gate(ctx.gpu, ctx.slot, &mut checks);
    test_short_convs(ctx.gpu, ctx.slot, &mut checks);
    test_attention(ctx.gpu, ctx.slot, &mut checks);
    test_attention_fp8(ctx.gpu, ctx.slot, &mut checks);
    test_paged_global_kv(ctx.gpu, ctx.slot, &mut checks);
    ctx.drain();
    test_router_and_moe(ctx.gpu, ctx.slot, &mut checks);
    test_copy_and_moe_group(ctx.gpu, ctx.slot, &mut checks);
    test_mm_bf16(ctx.gpu, ctx.slot, &mut checks);
    test_decode_verify_kernels(ctx.gpu, ctx.slot, &mut checks);
    test_prefill_overhaul_kernels(ctx.gpu, ctx.slot, &mut checks);
    assert_eq!(
        checks.failures, 0,
        "{} Inkling-2 GPU check(s) failed",
        checks.failures
    );
}
