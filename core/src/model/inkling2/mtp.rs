//! Inkling-2-Mini multi-token prediction (DSpark/DFlare and Markov RNN) draft head.
//!
//! Loaded from `mtp.safetensors` when requested draft count is positive. Captures
//! four target backbone hidden taps, fuses and injects them into two rolling SWA
//! context KV rings, one shared paged global KV layer, and a rolling Markov feature
//! ring, then drafts up to 7 tokens per pass.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use std::ffi::CString;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::base::die_msg;
use crate::engine::kv_pages::KvPageTable;
use crate::engine::safetensors::{
    Tensor as StTensor, TensorIndex, tensor_index_get, tensor_index_open_file,
};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_add_vector,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit,
    gpu_commit_residency, gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_mark_to_free,
    gpu_round_up_to_pages, gpu_run_kernel, gpu_select_kernel, gpu_set_resident, gpu_sync,
    gpu_try_alloc_required,
};
use crate::memory::MemorySlot;

use super::{
    INK2_BF16_KV_ROW_BYTES, INK2_DIM, INK2_FP8_KV_ROW_BYTES, INK2_HEADS, INK2_KV_DIM,
    INK2_KV_HEADS, INK2_MAX_BATCH_ROWS, INK2_MAX_VERIFY, INK2_MTP_GLOBAL_SLICE_K,
    INK2_MTP_GLOBAL_SLICE_V, INK2_Q_DIM, INK2_REWIND_MARGIN, INK2_VOCAB, INK2_VOCAB_PADDED,
    empty_buf, to_weight_tensor,
};

/// Number of transformer layers in the MTP draft block.
pub const INK2_MTP_LAYERS: c_int = 3;
/// Number of target backbone hidden taps fused by DFlare.
pub const INK2_MTP_TAPS: c_int = 4;
/// First target tap visit index (before visit 5).
pub const INK2_MTP_TAP_0: c_int = 5;
/// Second target tap visit index (before visit 23).
pub const INK2_MTP_TAP_1: c_int = 23;
/// Third target tap visit index (before visit 41).
pub const INK2_MTP_TAP_2: c_int = 41;
/// Fourth target tap index (final normalized backbone output after visit 47).
pub const INK2_MTP_TAP_3: c_int = 48;
/// Number of positions evaluated together in one DSpark draft block.
pub const INK2_MTP_BLOCK_SIZE: c_int = 8;
/// Maximum draft tokens proposed per pass (`block_size - 1 = 7`).
pub const INK2_MTP_MAX_DRAFTS: c_int = INK2_MTP_BLOCK_SIZE - 1;
/// SwiGLU feed-forward intermediate width of each draft layer.
pub const INK2_MTP_INTER: c_int = 9216;
/// Sliding-window attention context span for local draft layers 0 and 2.
pub const INK2_MTP_WINDOW: c_int = 1024;
/// Hidden rank of the sequential Markov GRU head.
pub const INK2_MTP_MARKOV_RANK: c_int = 256;
/// Input width of `rnn_proj` (`2 * rank + 2 * dim`).
pub const INK2_MTP_RNN_IN: c_int = 2 * INK2_MTP_MARKOV_RANK + 2 * INK2_DIM;
/// Output width of `rnn_proj` (`3 * rank`).
pub const INK2_MTP_RNN_OUT: c_int = 3 * INK2_MTP_MARKOV_RANK;
/// Number of local sliding-window draft layers (layers 0 and 2).
pub const INK2_MTP_LOCAL_COUNT: c_int = 2;
/// Layer index of the full-attention global draft layer.
pub const INK2_MTP_GLOBAL_LAYER: c_int = 1;

/// Rolling ring capacity for local draft layer KV caches (`window + rewind margin`).
pub const INK2_MTP_SLIDE_RING: c_int = INK2_MTP_WINDOW + INK2_REWIND_MARGIN;
/// Rolling ring capacity for FP32 Markov context features `f_rnn`.
pub const INK2_MTP_FRNN_RING: c_int = INK2_REWIND_MARGIN + INK2_MAX_VERIFY;
/// Total byte size of one state's rolling `f_rnn` buffer.
pub const INK2_MTP_FRNN_BYTES: usize =
    (INK2_MTP_FRNN_RING as usize) * (INK2_DIM as usize) * size_of::<f32>();

/// RMSNorm epsilon from `config.json` `mtp_config`.
const MTP_RMS_EPS: f32 = 1e-6;
/// Tolerance when checking `rms_norm_eps` in `config.json`.
const MTP_RMS_EPS_TOL: f64 = 1e-9;
/// NeoX RoPE base frequency for MTP attention layers.
const MTP_ROPE_THETA: f32 = 1_000_000.0;
/// Tolerance when checking `rope_theta` in `config.json`.
const MTP_ROPE_THETA_TOL: f64 = 1.0;
/// Final logit softcap bound applied during greedy draft argmax.
const MTP_LOGIT_SOFTCAP: f32 = 30.0;
/// Maximum FlashDecoding key partitions per head in MTP attention.
const MTP_MAX_PARTS: c_int = 64;
/// Target key tokens per FlashDecoding partition.
const MTP_PART_TARGET: c_int = 128;
/// Floats stored per partial attention entry (`head_dim + max + sum`).
const MTP_PART_FLOATS: c_int = super::INK2_HEAD_DIM + 2;
/// Minimum tensor byte size eligible for aligned direct disk reads.
const MTP_ALIGN_READ_MIN_BYTES: u64 = 1 << 20;
/// Bitmask verifying 16-byte file offset alignment.
const MTP_ALIGN_MASK: u64 = 15;
/// Bit shift converting BF16 bits to IEEE-754 binary32 bits.
const MTP_BF16_SHIFT: u32 = 16;
/// Threads per threadgroup for row-wise RMSNorm and fusion kernels.
const MTP_ROW_THREADS: u32 = 256;
/// Threads per threadgroup for per-head KV/QK preparation kernels.
const MTP_HEAD_THREADS: u32 = 64;
/// Threads per threadgroup for FlashDecoding partial attention kernels.
const MTP_ATTEND_THREADS: u32 = 128;
/// Threads per threadgroup for FlashDecoding combine kernels.
const MTP_COMBINE_THREADS: u32 = 32;
/// Threads per threadgroup for elementwise MTP kernels.
const MTP_ELEM_THREADS: u32 = 256;
/// Threads per threadgroup for BF16 matrix-vector kernels.
const MTP_MV_THREADS: u32 = 256;
/// Threads per threadgroup for tiled `mm_bf16`.
const MTP_MM_THREADS: u32 = 128;
/// Output row tile height of `mm_bf16`.
const MTP_MM_TILE_M: u32 = 64;
/// Output column tile width of `mm_bf16`.
const MTP_MM_TILE_N: u32 = 64;
/// Output rows handled per threadgroup in unsplit BF16 matrix-vector kernels.
const MTP_BF16_ROWS_PER_TG: u32 = 32;
/// SIMD groups per threadgroup in BF16 matrix-vector kernels.
const MTP_BF16_MV_SGS: u32 = 8;
/// Output rows per SIMD group in BF16 matrix-vector kernels.
const MTP_BF16_MV_ROWS_PER_SG: u32 = 4;
/// Split-K threshold width for 2-way fused projections.
const MTP_LINEAR2_SPLIT_MAX_N: u32 = 1024;
/// Split-K factor for single-step `rnn_proj` when `n == 1`.
const MTP_RNN_SPLIT_K: u32 = 2;
/// Threadgroup partition count covering `INK2_VOCAB` during unembed argmax.
const MTP_UNEMBED_PARTS: u32 = (INK2_VOCAB as u32).div_ceil(MTP_BF16_ROWS_PER_TG);
/// Block attention X tiles (`24 query heads * 2 four-row halves`).
const MTP_ATTEND_BLOCK_TILES: u32 = (INK2_HEADS as u32) * 2;
/// Vocabulary rows built per threadgroup in `ink2_mtp_build_markov_unembed`.
const MTP_BUILD_M: u32 = 16;
/// Threads per threadgroup in `ink2_mtp_build_markov_unembed`.
const MTP_BUILD_THREADS: u32 = 128;
/// Output rows per threadgroup in split static/dynamic RNN projections.
const MTP_RNN_SPLIT_ROWS_PER_TG: u32 = 16;
/// Floats stored in the per-step Cauchy-Schwarz pruning bound buffer.
const MTP_STEP_BOUND_FLOATS: usize = 2;
/// Total number of `Buf` handles inside [`Ink2MtpWork`].
const MTP_WORK_BUF_COUNT: usize = 36;

/// Per-sequence MTP draft context caches matching `Ink2MtpState` in `mtp.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ink2MtpState {
    /// Parent state's paged global KV table holding MTP global K/V slices 16 and 17.
    pub global_kv: *const KvPageTable,
    /// Rolling context K and V rings (BF16 or packed FP8) for SWA draft layers 0 and 2.
    pub slide_kv: Buf,
    /// Rolling FP32 Markov context features `f_rnn` indexed by `pos % frnn_ring`.
    pub frnn: Buf,
}

impl Ink2MtpState {
    /// Returns a zero-initialized empty MTP sequence state.
    pub const fn zeroed() -> Self {
        Self {
            global_kv: ptr::null(),
            slide_kv: empty_buf(),
            frnn: empty_buf(),
        }
    }
}

impl Default for Ink2MtpState {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Per-pass reusable GPU scratch buffers for MTP context injection and drafting,
/// matching `Ink2MtpWork` in `mtp.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ink2MtpWork {
    /// Row capacity allocated for tap capture and context injection buffers.
    pub cap_rows: c_int,
    /// Target layer taps `[4, cap_rows, INK2_DIM]` FP32.
    pub taps: Buf,
    /// Fused context features `[cap_rows, INK2_DIM]` FP32.
    pub ctx: Buf,
    /// Raw context key projection `[cap_rows, INK2_KV_DIM]` FP32.
    pub k_ctx_raw: Buf,
    /// Raw context value projection `[cap_rows, INK2_KV_DIM]` FP32.
    pub v_ctx_raw: Buf,
    /// Batched per-row KV device-address targets for multi-state decode injection.
    pub kv_tgt: Buf,
    /// Batched per-row `f_rnn` device-address targets for multi-state decode injection.
    pub frnn_tgt: Buf,
    /// Active block-8 draft hidden state `[8, INK2_DIM]` FP32.
    pub cur: Buf,
    /// Normalized block-8 hidden state `[8, INK2_DIM]` FP32.
    pub xn: Buf,
    /// Raw block-8 query projection `[8, INK2_Q_DIM]` FP32.
    pub q_raw: Buf,
    /// Raw block-8 key projection `[8, INK2_KV_DIM]` FP32.
    pub k_raw: Buf,
    /// Raw block-8 value projection `[8, INK2_KV_DIM]` FP32.
    pub v_raw: Buf,
    /// Prepared block-8 queries `[8, INK2_Q_DIM]` BF16.
    pub q_blk: Buf,
    /// Prepared block-8 keys `[8, INK2_KV_DIM]` BF16.
    pub k_blk: Buf,
    /// Prepared block-8 values `[8, INK2_KV_DIM]` BF16.
    pub v_blk: Buf,
    /// FlashDecoding partial outputs and log-sum-exp terms.
    pub part: Buf,
    /// Combined block-8 attention output `[8, INK2_Q_DIM]` FP32.
    pub attn_out: Buf,
    /// Attention output projection `[8, INK2_DIM]` FP32.
    pub o_out: Buf,
    /// SwiGLU gate projection `[8, INK2_MTP_INTER]` FP32.
    pub gate: Buf,
    /// SwiGLU up projection `[8, INK2_MTP_INTER]` FP32.
    pub up: Buf,
    /// SwiGLU activated hidden buffer `[8, INK2_MTP_INTER]` FP32.
    pub h_mlp: Buf,
    /// SwiGLU down projection `[8, INK2_DIM]` FP32.
    pub mlp_out: Buf,
    /// Final normalized block-8 hidden states `[8, INK2_DIM]` FP32.
    pub h_final: Buf,
    /// Markov GRU recurrent state `[INK2_MTP_MARKOV_RANK]` FP32.
    pub rnn_state: Buf,
    /// Concatenated single-step Markov GRU input `[INK2_MTP_RNN_IN]` FP32.
    pub joint: Buf,
    /// Markov GRU linear projection `[INK2_MTP_RNN_OUT]` FP32.
    pub proj: Buf,
    /// Markov GRU output latent `[INK2_MTP_MARKOV_RANK]` FP32.
    pub latent: Buf,
    /// Single-step hidden correction `[INK2_DIM]` FP32.
    pub corr: Buf,
    /// Single-step effective hidden vector `[INK2_DIM]` FP32.
    pub h_eff: Buf,
    /// Per-threadgroup unembed argmax partial pairs.
    pub argmax_parts: Buf,
    /// Anchor token at index 0 followed by proposed draft token IDs `[8]` `i32`.
    pub tok: Buf,
    /// Biased draft hidden rows `[7, INK2_DIM]` FP32 for batched base unembed.
    pub h_base: Buf,
    /// Batched base logits `[7, INK2_VOCAB]` FP32.
    pub base_logits: Buf,
    /// Per-threadgroup base argmax partial pairs `[7, MTP_UNEMBED_PARTS]`.
    pub base_argmax_parts: Buf,
    /// Winning base token IDs per step `[7]` `i32`.
    pub best_base_id: Buf,
    /// Precomputed static RNN projections `[7, INK2_MTP_RNN_OUT]` FP32.
    pub proj_static: Buf,
    /// Per-step Cauchy-Schwarz pruning bound `[2]` FP32.
    pub step_bound: Buf,
}

impl Ink2MtpWork {
    /// Returns a zero-initialized empty MTP workspace.
    pub const fn zeroed() -> Self {
        let z = empty_buf();
        Self {
            cap_rows: 0,
            taps: z,
            ctx: z,
            k_ctx_raw: z,
            v_ctx_raw: z,
            kv_tgt: z,
            frnn_tgt: z,
            cur: z,
            xn: z,
            q_raw: z,
            k_raw: z,
            v_raw: z,
            q_blk: z,
            k_blk: z,
            v_blk: z,
            part: z,
            attn_out: z,
            o_out: z,
            gate: z,
            up: z,
            h_mlp: z,
            mlp_out: z,
            h_final: z,
            rnn_state: z,
            joint: z,
            proj: z,
            latent: z,
            corr: z,
            h_eff: z,
            argmax_parts: z,
            tok: z,
            h_base: z,
            base_logits: z,
            base_argmax_parts: z,
            best_base_id: z,
            proj_static: z,
            step_bound: z,
        }
    }
}

impl Default for Ink2MtpWork {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Kernel parameters matching `mv_bf16` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpMvParam {
    /// Output rows.
    n: u32,
    /// Input columns.
    k: u32,
    /// Quantization group row count.
    group_rows: u32,
    /// Quantization group column offset.
    group_k: u32,
    /// BF16 rounding flag.
    round: u32,
    /// Split-K factor.
    split: u32,
}

/// Kernel parameters matching `mvm_bf16` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpMvmParam {
    /// Base matrix-vector parameters.
    mv: MtpMvParam,
    /// Batch rows.
    m: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Output row stride in floats.
    ldy: u32,
}

/// Kernel parameters matching `mm_bf16` in `kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpMmParam {
    /// Active rows.
    m: u32,
    /// Output width.
    n: u32,
    /// Inner width.
    k: u32,
    /// BF16 rounding flag.
    round: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Output row stride in floats.
    ldy: u32,
}

/// Kernel parameters matching `ink2_rmsnorm` in `inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpNormParam {
    /// Row width in floats.
    dim: u32,
    /// BF16 rounding flag.
    round: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Per-row `f_rnn` ring target for batched multi-state injection.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpFrnnTarget {
    /// Device GPU address of the state's FP32 `f_rnn` ring buffer.
    ring: u64,
    /// Token position of this row.
    pos: u32,
    /// Alignment padding.
    pad: u32,
}

/// Per-row KV cache target for batched multi-state injection.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpKvTarget {
    /// Device GPU address of the state's K buffer (or global page address table).
    k: u64,
    /// Device GPU address of the state's V buffer (or global page address table).
    v: u64,
    /// Token position of this row.
    pos: u32,
    /// Ring capacity (`0` for paged global KV).
    ring_rows: u32,
}

/// Kernel parameters matching `ink2_mtp_fuse_norm` in `inkling2_mtp.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpFuseParam {
    /// Softmax fusion weight for tap 0.
    w0: f32,
    /// Softmax fusion weight for tap 1.
    w1: f32,
    /// Softmax fusion weight for tap 2.
    w2: f32,
    /// Softmax fusion weight for tap 3.
    w3: f32,
    /// Active rows.
    rows: u32,
    /// Tap buffer row stride (`cap_rows`).
    tap_stride: u32,
    /// Hidden width.
    dim: u32,
    /// Token position of row 0.
    pos0: u32,
    /// Rolling ring size (`0` for contiguous output).
    frnn_ring: u32,
    /// Non-zero for batched multi-state target writes.
    batched: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Kernel parameters matching `ink2_mtp_ctx_kv_store` and its FP8 variant.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpCtxKvParam {
    /// Active rows.
    rows: u32,
    /// Token position of row 0.
    pos0: u32,
    /// Ring capacity (`0` for paged global KV).
    ring_rows: u32,
    /// Non-zero for batched multi-state target writes.
    batched: u32,
    /// NeoX RoPE base frequency.
    rope_theta: f32,
    /// Per-head RMSNorm epsilon.
    eps: f32,
    /// Log2 of tokens per KV page (`0` for sliding rings).
    page_shift: u32,
    /// Byte offset of MTP K slice inside each global page.
    k_slice_off: u32,
    /// Byte offset of MTP V slice inside each global page.
    v_slice_off: u32,
}

/// Kernel parameters matching `ink2_mtp_block_init`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpBlockInitParam {
    /// Anchor token ID for block slot 0.
    anchor: u32,
    /// Hidden width.
    dim: u32,
    /// Embedding RMSNorm epsilon.
    eps: f32,
}

/// Kernel parameters matching `ink2_mtp_block_qk_prep`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpBlockQkParam {
    /// Starting sequence position of the 8-token draft block.
    pos0: u32,
    /// NeoX RoPE base frequency.
    rope_theta: f32,
    /// Per-head RMSNorm epsilon.
    eps: f32,
}

/// Kernel parameters matching MTP attention partial and combine kernels.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpAttendParam {
    /// Starting sequence position of the block.
    pos0: u32,
    /// Block length (`8`).
    block: u32,
    /// Ring capacity (`0` for paged global KV).
    ring_rows: u32,
    /// Sliding window span (`0` for global).
    window: u32,
    /// Active FlashDecoding partition count.
    nparts: u32,
    /// Allocated partition stride (`MTP_MAX_PARTS`).
    part_stride: u32,
    /// Log2 of tokens per KV page (`0` for sliding rings).
    page_shift: u32,
    /// Byte offset of MTP K slice inside each global page.
    k_slice_off: u32,
    /// Byte offset of MTP V slice inside each global page.
    v_slice_off: u32,
}

/// Kernel parameters matching single-step Markov concat, GRU, and add kernels.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpMarkovParam {
    /// Draft slot index (`1..=7`).
    step_idx: u32,
    /// Block start sequence position.
    pos0: u32,
    /// Rolling `f_rnn` ring capacity.
    frnn_ring: u32,
    /// Hidden width.
    dim: u32,
    /// Markov GRU rank.
    rank: u32,
}

/// Kernel parameters matching `ink2_mtp_unembed_argmax_part`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpUnembedParam {
    /// Unpadded vocabulary size.
    vocab: u32,
    /// Hidden width.
    k: u32,
    /// Final logit softcap bound.
    cap: f32,
}

/// Winning softcapped logit and token index emitted by one unembed threadgroup.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpArgmaxPair {
    /// Winning softcapped logit value.
    val: f32,
    /// Winning token ID.
    idx: i32,
}

/// Kernel parameters matching `ink2_mtp_build_markov_unembed`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpBuildMarkovParam {
    /// Unpadded vocabulary size.
    vocab: u32,
    /// Hidden width.
    dim: u32,
    /// Markov GRU rank.
    rank: u32,
}

/// Kernel parameters matching `ink2_mtp_base_unembed_part`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpBaseUnembedParam {
    /// Draft step count (`2..=7`).
    m: u32,
    /// Unpadded vocabulary size.
    vocab: u32,
    /// Hidden width.
    k: u32,
    /// Threadgroup partition count.
    nparts: u32,
}

/// Kernel parameters matching `ink2_mtp_rnn_static` and `ink2_mtp_rnn_dyn`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpRnnParam {
    /// Total draft steps.
    steps: u32,
    /// Current 1-based step index.
    step_idx: u32,
    /// Block start sequence position.
    pos0: u32,
    /// Rolling `f_rnn` ring capacity.
    frnn_ring: u32,
    /// Hidden width.
    dim: u32,
    /// Markov GRU rank.
    rank: u32,
    /// RNN projection output width (`3 * rank`).
    rnn_out: u32,
    /// RNN projection input width (`2 * rank + 2 * dim`).
    rnn_in: u32,
}

/// Kernel parameters matching `ink2_mtp_markov_gru_bound` and `ink2_mtp_markov_argmax_part`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MtpMarkovArgmaxParam {
    /// 1-based draft step index.
    step_idx: u32,
    /// Unpadded vocabulary size.
    vocab: u32,
    /// Markov GRU rank.
    rank: u32,
    /// Final logit softcap bound.
    cap: f32,
}

/// Dispatch geometry passed to [`run_linear`].
#[derive(Clone, Copy)]
struct LinearSpec {
    /// Batch rows.
    m: c_int,
    /// Output rows of the weight matrix.
    n: c_int,
    /// Input columns of the weight matrix.
    k: c_int,
    /// Output row stride in floats.
    ldy: c_int,
    /// Split-K factor for matrix-vector kernels.
    split: u32,
    /// Non-zero selects tiled prefill matrix multiplication.
    is_prefill: c_int,
}

/// One BF16 linear projection weight matrix `[n, k]`.
#[derive(Clone, Copy)]
struct MtpBf16Lin {
    /// Raw BF16 weight buffer in GPU memory.
    w: Buf,
    /// Output rows.
    n: c_int,
    /// Input columns.
    k: c_int,
}

impl MtpBf16Lin {
    /// Returns a zero-initialized BF16 linear projection descriptor.
    const fn zeroed() -> Self {
        Self {
            w: empty_buf(),
            n: 0,
            k: 0,
        }
    }
}

/// All weights for one of the 3 MTP draft transformer layers.
#[derive(Clone, Copy)]
struct MtpLayer {
    /// Non-zero for full-attention draft layer 1; zero for SWA layers 0 and 2.
    is_global: c_int,
    /// Local SWA slot index (`0` or `1`), or `-1` for the global layer.
    local_slot: c_int,
    /// DFlare context RMSNorm weight (`FP32 [2304]`).
    dflare_norm: Buf,
    /// Pre-attention RMSNorm weight (`FP32 [2304]`).
    input_norm: Buf,
    /// Post-attention RMSNorm weight (`FP32 [2304]`).
    post_attn_norm: Buf,
    /// Per-head query RMSNorm weight (`FP32 [128]`).
    q_norm: Buf,
    /// Per-head block key RMSNorm weight (`FP32 [128]`).
    k_norm: Buf,
    /// Per-head context key RMSNorm weight (`FP32 [128]`).
    k_norm_ctx: Buf,
    /// Block query projection (`BF16 [3072, 2304]`).
    wq: MtpBf16Lin,
    /// Block key projection (`BF16 [1024, 2304]`).
    wk: MtpBf16Lin,
    /// Block value projection (`BF16 [1024, 2304]`).
    wv: MtpBf16Lin,
    /// Attention output projection (`BF16 [2304, 3072]`).
    wo: MtpBf16Lin,
    /// Context key projection (`BF16 [1024, 2304]`).
    wk_ctx: MtpBf16Lin,
    /// Context value projection (`BF16 [1024, 2304]`).
    wv_ctx: MtpBf16Lin,
    /// SwiGLU gate projection (`BF16 [9216, 2304]`).
    gate_proj: MtpBf16Lin,
    /// SwiGLU up projection (`BF16 [9216, 2304]`).
    up_proj: MtpBf16Lin,
    /// SwiGLU down projection (`BF16 [2304, 9216]`).
    down_proj: MtpBf16Lin,
}

impl MtpLayer {
    /// Returns a zero-initialized draft layer descriptor.
    const fn zeroed() -> Self {
        let z = empty_buf();
        let l = MtpBf16Lin::zeroed();
        Self {
            is_global: 0,
            local_slot: -1,
            dflare_norm: z,
            input_norm: z,
            post_attn_norm: z,
            q_norm: z,
            k_norm: z,
            k_norm_ctx: z,
            wq: l,
            wk: l,
            wv: l,
            wo: l,
            wk_ctx: l,
            wv_ctx: l,
            gate_proj: l,
            up_proj: l,
            down_proj: l,
        }
    }
}

/// Process-wide loaded MTP metadata, weights, and compiled kernel handles.
struct MtpGlobal {
    /// Active maximum draft proposals per pass (`0` when disabled).
    active_drafts: c_int,
    /// Non-zero when MTP KV caches store packed FP8 E4M3 with per-head FP16 scales.
    use_fp8_kv: c_int,
    /// Open `mtp.safetensors` index kept alive for weight reloads.
    mtp_index: *mut TensorIndex,
    /// Precomputed softmax weights `[4][4]` over the four backbone taps.
    fuse_probs: [[f32; INK2_MTP_TAPS as usize]; (INK2_MTP_LAYERS + 1) as usize],
    /// Weights for the three draft transformer layers.
    layers: [MtpLayer; INK2_MTP_LAYERS as usize],
    /// Learned mask embedding vector (`FP32 [2304]`).
    mask_embed: Buf,
    /// Final draft block RMSNorm weight (`FP32 [2304]`).
    final_norm: Buf,
    /// Markov head DFlare RMSNorm weight (`FP32 [2304]`).
    markov_dflare_norm: Buf,
    /// Markov token embedding table (`BF16 [vocab, 256]`).
    markov_w1: Buf,
    /// Markov GRU projection bias (`FP32 [768]`).
    rnn_bias: Buf,
    /// Markov output hidden bias (`FP32 [2304]`).
    hidden_bias: Buf,
    /// Markov GRU input projection (`BF16 [768, 5120]`).
    rnn_proj: MtpBf16Lin,
    /// Markov latent-to-hidden projection (`BF16 [2304, 256]`).
    hidden_out: MtpBf16Lin,
    /// Derived normalized factored Markov unembed rows (`BF16 [INK2_VOCAB, 256]`).
    u_markov_unit: Buf,
    /// Derived L2 norms of factored Markov unembed rows (`FP32 [INK2_VOCAB]`).
    u_markov_norm: Buf,
    /// Kernel handle for `mv_bf16`.
    k_mv_bf16: c_int,
    /// Kernel handle for `mv_bf16_2`.
    k_mv_bf16_2: c_int,
    /// Kernel handle for `mvm_bf16`.
    k_mvm_bf16: c_int,
    /// Kernel handle for `mvm_bf16_2`.
    k_mvm_bf16_2: c_int,
    /// Kernel handle for `mvm_bf16_3`.
    k_mvm_bf16_3: c_int,
    /// Kernel handle for `mm_bf16`.
    k_mm_bf16: c_int,
    /// Kernel handle for `ink2_rmsnorm`.
    k_rmsnorm: c_int,
    /// Kernel handle for `ink2_copy`.
    k_copy: c_int,
    /// Kernel handle for `ink2_add`.
    k_add: c_int,
    /// Kernel handle for `ink2_mtp_fuse_norm`.
    k_fuse_norm: c_int,
    /// Kernel handle for `ink2_mtp_ctx_kv_store`.
    k_ctx_kv_store: c_int,
    /// Kernel handle for `ink2_mtp_ctx_kv_store_fp8`.
    k_ctx_kv_store_fp8: c_int,
    /// Kernel handle for `ink2_mtp_block_init`.
    k_block_init: c_int,
    /// Kernel handle for `ink2_mtp_block_qk_prep`.
    k_block_qk_prep: c_int,
    /// Kernel handle for `ink2_mtp_attend_part_block`.
    k_attend_part_block: c_int,
    /// Kernel handle for `ink2_mtp_attend_part_fp8_block`.
    k_attend_part_fp8_block: c_int,
    /// Kernel handle for `ink2_mtp_attend_combine`.
    k_attend_combine: c_int,
    /// Kernel handle for `ink2_mtp_swiglu`.
    k_swiglu: c_int,
    /// Kernel handle for `ink2_mtp_markov_concat`.
    k_markov_concat: c_int,
    /// Kernel handle for `ink2_mtp_markov_gru`.
    k_markov_gru: c_int,
    /// Kernel handle for `ink2_mtp_markov_add`.
    k_markov_add: c_int,
    /// Kernel handle for `ink2_mtp_unembed_argmax_part`.
    k_unembed_argmax_part: c_int,
    /// Kernel handle for `ink2_mtp_unembed_argmax_final`.
    k_unembed_argmax_final: c_int,
    /// Kernel handle for `ink2_mtp_build_markov_unembed`.
    k_build_markov_unembed: c_int,
    /// Kernel handle for `ink2_mtp_h_add_bias`.
    k_h_add_bias: c_int,
    /// Kernel handle for `ink2_mtp_base_unembed_part`.
    k_base_unembed_part: c_int,
    /// Kernel handle for `ink2_mtp_base_argmax_final`.
    k_base_argmax_final: c_int,
    /// Kernel handle for `ink2_mtp_rnn_static`.
    k_rnn_static: c_int,
    /// Kernel handle for `ink2_mtp_rnn_dyn`.
    k_rnn_dyn: c_int,
    /// Kernel handle for `ink2_mtp_markov_gru_bound`.
    k_markov_gru_bound: c_int,
    /// Kernel handle for `ink2_mtp_markov_argmax_part`.
    k_markov_argmax_part: c_int,
}

impl MtpGlobal {
    /// Returns a zero-initialized disabled MTP state.
    const fn zeroed() -> Self {
        let z = empty_buf();
        let l = MtpBf16Lin::zeroed();
        Self {
            active_drafts: 0,
            use_fp8_kv: 0,
            mtp_index: ptr::null_mut(),
            fuse_probs: [[0.0; INK2_MTP_TAPS as usize]; (INK2_MTP_LAYERS + 1) as usize],
            layers: [MtpLayer::zeroed(); INK2_MTP_LAYERS as usize],
            mask_embed: z,
            final_norm: z,
            markov_dflare_norm: z,
            markov_w1: z,
            rnn_bias: z,
            hidden_bias: z,
            rnn_proj: l,
            hidden_out: l,
            u_markov_unit: z,
            u_markov_norm: z,
            k_mv_bf16: 0,
            k_mv_bf16_2: 0,
            k_mvm_bf16: 0,
            k_mvm_bf16_2: 0,
            k_mvm_bf16_3: 0,
            k_mm_bf16: 0,
            k_rmsnorm: 0,
            k_copy: 0,
            k_add: 0,
            k_fuse_norm: 0,
            k_ctx_kv_store: 0,
            k_ctx_kv_store_fp8: 0,
            k_block_init: 0,
            k_block_qk_prep: 0,
            k_attend_part_block: 0,
            k_attend_part_fp8_block: 0,
            k_attend_combine: 0,
            k_swiglu: 0,
            k_markov_concat: 0,
            k_markov_gru: 0,
            k_markov_add: 0,
            k_unembed_argmax_part: 0,
            k_unembed_argmax_final: 0,
            k_build_markov_unembed: 0,
            k_h_add_bias: 0,
            k_base_unembed_part: 0,
            k_base_argmax_final: 0,
            k_rnn_static: 0,
            k_rnn_dyn: 0,
            k_markov_gru_bound: 0,
            k_markov_argmax_part: 0,
        }
    }
}

/// Process-wide singleton MTP draft head state accessed only via raw pointers.
static mut MTP: MtpGlobal = MtpGlobal::zeroed();

/// Returns a raw mutable pointer to the singleton MTP state.
#[inline]
const fn mtp_global() -> *mut MtpGlobal {
    &raw mut MTP
}

/// Reads all bytes of a small safetensors tensor directly via `pread`, retrying `EINTR`.
///
/// # Safety
/// `dst` must hold at least `t.size` writable bytes.
unsafe fn read_exact(t: StTensor, dst: *mut u8) {
    let total = t.size as usize;
    let mut done = 0usize;
    while done < total {
        // SAFETY: Caller supplies a writable buffer of `total` bytes and open `t.fd`.
        let n = unsafe {
            libc::pread(
                t.fd,
                dst.add(done).cast::<c_void>(),
                total - done,
                (t.off + done as u64) as libc::off_t,
            )
        };
        if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if n <= 0 {
            die_msg("cannot read Inkling-2-Mini MTP tensor bytes");
        }
        done += n as usize;
    }
}

/// Converts one BF16 bit pattern to FP32.
#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << MTP_BF16_SHIFT)
}

/// Returns the byte size of one SWA draft layer's K or V ring.
fn mtp_slide_one_bytes() -> usize {
    (INK2_MTP_SLIDE_RING as usize) * inkling2_mtp_kv_row_bytes()
}

/// Returns the byte offset of SWA draft layer `local_slot`'s K (`is_v == 0`) or V ring.
fn mtp_slide_off(local_slot: c_int, is_v: usize) -> usize {
    ((local_slot as usize) * 2 + is_v) * mtp_slide_one_bytes()
}

/// Allocates a resident GPU buffer counted in `slot`.
///
/// # Safety
/// `gpu` and `slot` must point to live objects.
unsafe fn mtp_work_alloc(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe {
        let b = gpu_alloc(gpu, slot, size);
        gpu_set_resident(&raw const b, 1);
        gpu_commit_residency(gpu);
        b
    }
}

/// Allocates a resident GPU buffer counted in `slot`, returning empty on refusal.
///
/// # Safety
/// `gpu` and `slot` must point to live objects.
unsafe fn mtp_state_try_alloc(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe {
        let b = gpu_try_alloc_required(gpu, slot, size);
        if !b.is_valid() {
            return b;
        }
        gpu_set_resident(&raw const b, 1);
        gpu_commit_residency(gpu);
        b
    }
}

/// Reads a required JSON number field from `obj`, terminating if absent or non-numeric.
fn req_num(obj: &serde_json::Map<String, Value>, key: &str, path: &str) -> f64 {
    obj.get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| die_msg(&format!("{path}: missing MTP number {key}")))
}

/// Validates `mtp_config` in `dir/config.json` against Inkling-2-Mini's fixed geometry.
fn check_mtp_config(dir: &str) {
    let path = Path::new(dir).join("config.json");
    let path_str = path.display().to_string();
    let text =
        fs::read_to_string(&path).unwrap_or_else(|_| die_msg(&format!("cannot open {path_str}")));
    let root: Value =
        serde_json::from_str(&text).unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
    let Some(mc) = root.get("mtp_config").and_then(Value::as_object) else {
        die_msg(&format!("{path_str}: missing mtp_config object"));
    };

    if (req_num(mc, "hidden_size", &path_str) as c_int) != INK2_DIM
        || (req_num(mc, "num_hidden_layers", &path_str) as c_int) != INK2_MTP_LAYERS
        || (req_num(mc, "num_attention_heads", &path_str) as c_int) != INK2_HEADS
        || (req_num(mc, "num_key_value_heads", &path_str) as c_int) != INK2_KV_HEADS
        || (req_num(mc, "head_dim", &path_str) as c_int) != super::INK2_HEAD_DIM
        || (req_num(mc, "intermediate_size", &path_str) as c_int) != INK2_MTP_INTER
        || (req_num(mc, "sliding_window_size", &path_str) as c_int) != INK2_MTP_WINDOW
        || (req_num(mc, "block_size", &path_str) as c_int) != INK2_MTP_BLOCK_SIZE
        || (req_num(mc, "markov_rank", &path_str) as c_int) != INK2_MTP_MARKOV_RANK
        || (req_num(mc, "rope_theta", &path_str) - f64::from(MTP_ROPE_THETA)).abs()
            > MTP_ROPE_THETA_TOL
        || (req_num(mc, "rms_norm_eps", &path_str) - f64::from(MTP_RMS_EPS)).abs() > MTP_RMS_EPS_TOL
    {
        die_msg(&format!(
            "{path_str}: Inkling-2-Mini mtp_config dimensions do not match"
        ));
    }

    let want_taps = [
        INK2_MTP_TAP_0,
        INK2_MTP_TAP_1,
        INK2_MTP_TAP_2,
        INK2_MTP_TAP_3,
    ];
    let Some(tids) = mc.get("target_layer_ids").and_then(Value::as_array) else {
        die_msg(&format!(
            "{path_str}: unexpected mtp_config target_layer_ids count"
        ));
    };
    if tids.len() != INK2_MTP_TAPS as usize {
        die_msg(&format!(
            "{path_str}: unexpected mtp_config target_layer_ids count"
        ));
    }
    for (i, (&want, entry)) in want_taps.iter().zip(tids.iter()).enumerate() {
        if entry.as_f64().map(|v| v as c_int) != Some(want) {
            die_msg(&format!(
                "{path_str}: unexpected mtp_config target_layer_ids[{i}]"
            ));
        }
    }

    let Some(lids) = mc.get("local_layer_ids").and_then(Value::as_array) else {
        die_msg(&format!(
            "{path_str}: unexpected mtp_config local_layer_ids"
        ));
    };
    if lids.len() != INK2_MTP_LOCAL_COUNT as usize
        || lids[0].as_f64().map(|v| v as c_int) != Some(0)
        || lids[1].as_f64().map(|v| v as c_int) != Some(2)
    {
        die_msg(&format!(
            "{path_str}: unexpected mtp_config local_layer_ids"
        ));
    }
}

/// Looks up a named tensor inside `index`.
///
/// # Safety
/// `index` must point to a live [`TensorIndex`].
unsafe fn get_tensor(index: *const TensorIndex, name: &str) -> StTensor {
    let c_name = CString::new(name).unwrap_or_else(|_| die_msg("invalid MTP tensor name"));
    // SAFETY: Caller supplies a live `TensorIndex`; `c_name` is NUL-terminated.
    unsafe { tensor_index_get(index, c"%s".as_ptr(), c_name.as_ptr()) }
}

/// Adds a raw tensor to `weights`, enabling aligned direct reads when large and aligned.
///
/// # Safety
/// `weights` and `dst` must remain at valid stable addresses.
unsafe fn add_raw(weights: *mut WeightGroup, dst: *mut Buf, t: StTensor) {
    let aligned = c_int::from(t.size >= MTP_ALIGN_READ_MIN_BYTES && (t.off & MTP_ALIGN_MASK) == 0);
    // SAFETY: Caller supplies live `weights` and stable `dst`.
    unsafe { weight_group_add_tensor(weights, dst, to_weight_tensor(t), aligned) };
}

/// Adds a BF16 `[n, k]` linear projection weight to `weights` after validating dtype and shape.
///
/// # Safety
/// `weights` and `lin` must remain at valid stable addresses.
unsafe fn add_bf16_lin(
    weights: *mut WeightGroup,
    lin: *mut MtpBf16Lin,
    t: StTensor,
    n: c_int,
    k: c_int,
) {
    if t.dtype != c_int::from(b'b')
        || t.ndim != 2
        || t.shape[0] != i64::from(n)
        || t.shape[1] != i64::from(k)
    {
        die_msg(&format!(
            "unexpected Inkling-2-Mini MTP linear shape ({}x{}, expected {n}x{k})",
            t.shape[0], t.shape[1]
        ));
    }
    // SAFETY: Caller supplies a stable writable `MtpBf16Lin`.
    unsafe {
        (*lin).n = n;
        (*lin).k = k;
        add_raw(weights, &raw mut (*lin).w, t);
    }
}

/// Registers an FP32 vector weight converted from `name` in `index`.
///
/// # Safety
/// `weights`, `index`, and `dst` must point to live stable objects.
unsafe fn add_vec(weights: *mut WeightGroup, index: *const TensorIndex, dst: *mut Buf, name: &str) {
    // SAFETY: Looks up `name` in live `index` and registers into live `weights`.
    unsafe {
        let t = get_tensor(index, name);
        weight_group_add_vector(weights, dst, to_weight_tensor(t), 0.0, 0);
    }
}

/// No-op weight-group filler for GPU-computed derived buffers built after load.
unsafe extern "C" fn fill_noop(_buf: *mut Buf, _ctx: *const c_void) {}

/// Reads `fuse_weight` `[4, 4]` BF16 and precomputes per-row FP32 softmax probabilities.
///
/// # Safety
/// `t` must refer to an open readable safetensors file descriptor.
unsafe fn load_fuse_probs(t: StTensor) {
    let rows = (INK2_MTP_LAYERS + 1) as usize;
    let taps = INK2_MTP_TAPS as usize;
    if t.dtype != c_int::from(b'b')
        || t.ndim != 2
        || t.shape[0] != rows as i64
        || t.shape[1] != taps as i64
    {
        die_msg("unexpected Inkling-2-Mini MTP fuse_weight shape");
    }
    let mut raw = [[0u16; INK2_MTP_TAPS as usize]; (INK2_MTP_LAYERS + 1) as usize];
    // SAFETY: `raw` has exact size `4 * 4 * 2 = 32` bytes matching the validated BF16 tensor.
    unsafe { read_exact(t, raw.as_mut_ptr().cast::<u8>()) };
    let mg = mtp_global();
    for (r, raw_row) in raw.iter().enumerate() {
        let mut vals = [0.0f32; INK2_MTP_TAPS as usize];
        let mut mx = f32::NEG_INFINITY;
        for (j, &bits) in raw_row.iter().enumerate() {
            let v = bf16_to_f32(bits);
            vals[j] = v;
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0.0f32;
        for v in &mut vals {
            *v = (*v - mx).exp();
            sum += *v;
        }
        for (j, &v) in vals.iter().enumerate() {
            // SAFETY: Single-threaded initialization writes precomputed weights.
            unsafe {
                (*mg).fuse_probs[r][j] = v / sum;
            }
        }
    }
}

/// Collects raw pointers to all 36 `Buf` fields of `w` in struct order.
///
/// # Safety
/// `w` must point to a valid [`Ink2MtpWork`].
unsafe fn work_buf_ptrs(w: *const Ink2MtpWork) -> [*const Buf; MTP_WORK_BUF_COUNT] {
    // SAFETY: Caller supplies a valid pointer; takes only raw field addresses.
    unsafe {
        [
            &raw const (*w).taps,
            &raw const (*w).ctx,
            &raw const (*w).k_ctx_raw,
            &raw const (*w).v_ctx_raw,
            &raw const (*w).kv_tgt,
            &raw const (*w).frnn_tgt,
            &raw const (*w).cur,
            &raw const (*w).xn,
            &raw const (*w).q_raw,
            &raw const (*w).k_raw,
            &raw const (*w).v_raw,
            &raw const (*w).q_blk,
            &raw const (*w).k_blk,
            &raw const (*w).v_blk,
            &raw const (*w).part,
            &raw const (*w).attn_out,
            &raw const (*w).o_out,
            &raw const (*w).gate,
            &raw const (*w).up,
            &raw const (*w).h_mlp,
            &raw const (*w).mlp_out,
            &raw const (*w).h_final,
            &raw const (*w).rnn_state,
            &raw const (*w).joint,
            &raw const (*w).proj,
            &raw const (*w).latent,
            &raw const (*w).corr,
            &raw const (*w).h_eff,
            &raw const (*w).argmax_parts,
            &raw const (*w).tok,
            &raw const (*w).h_base,
            &raw const (*w).base_logits,
            &raw const (*w).base_argmax_parts,
            &raw const (*w).best_base_id,
            &raw const (*w).proj_static,
            &raw const (*w).step_bound,
        ]
    }
}

/// Collects raw mutable pointers to all 36 `Buf` fields of `w` in struct order.
///
/// # Safety
/// `w` must point to a valid writable [`Ink2MtpWork`].
unsafe fn work_buf_mut_ptrs(w: *mut Ink2MtpWork) -> [*mut Buf; MTP_WORK_BUF_COUNT] {
    // SAFETY: Caller supplies a valid writable pointer; takes only raw field addresses.
    unsafe {
        [
            &raw mut (*w).taps,
            &raw mut (*w).ctx,
            &raw mut (*w).k_ctx_raw,
            &raw mut (*w).v_ctx_raw,
            &raw mut (*w).kv_tgt,
            &raw mut (*w).frnn_tgt,
            &raw mut (*w).cur,
            &raw mut (*w).xn,
            &raw mut (*w).q_raw,
            &raw mut (*w).k_raw,
            &raw mut (*w).v_raw,
            &raw mut (*w).q_blk,
            &raw mut (*w).k_blk,
            &raw mut (*w).v_blk,
            &raw mut (*w).part,
            &raw mut (*w).attn_out,
            &raw mut (*w).o_out,
            &raw mut (*w).gate,
            &raw mut (*w).up,
            &raw mut (*w).h_mlp,
            &raw mut (*w).mlp_out,
            &raw mut (*w).h_final,
            &raw mut (*w).rnn_state,
            &raw mut (*w).joint,
            &raw mut (*w).proj,
            &raw mut (*w).latent,
            &raw mut (*w).corr,
            &raw mut (*w).h_eff,
            &raw mut (*w).argmax_parts,
            &raw mut (*w).tok,
            &raw mut (*w).h_base,
            &raw mut (*w).base_logits,
            &raw mut (*w).base_argmax_parts,
            &raw mut (*w).best_base_id,
            &raw mut (*w).proj_static,
            &raw mut (*w).step_bound,
        ]
    }
}

/// Dispatches a single BF16 linear projection `y = x @ w^T` (unrounded FP32).
///
/// # Safety
/// `cmd`, `w`, `x`, and `y` must point to live GPU objects.
unsafe fn run_linear(
    cmd: *mut GpuCommandBuffer,
    w: *const Buf,
    x: *const Buf,
    y: *const Buf,
    spec: LinearSpec,
) {
    let mg = mtp_global();
    // SAFETY: Caller provides a valid open command buffer and live GPU buffers.
    unsafe {
        if spec.is_prefill == 0 && spec.m == 1 {
            let rows_per_tg = (MTP_BF16_MV_SGS / spec.split) * MTP_BF16_MV_ROWS_PER_SG;
            let p = MtpMvParam {
                n: spec.n as u32,
                k: spec.k as u32,
                group_rows: spec.n as u32,
                group_k: 0,
                round: 0,
                split: spec.split,
            };
            gpu_select_kernel(cmd, (*mg).k_mv_bf16);
            gpu_bind_buffer(cmd, 0, w, 0);
            gpu_bind_buffer(cmd, 2, x, 0);
            gpu_bind_buffer(cmd, 3, y, 0);
            gpu_copy_bytes(
                cmd,
                4,
                (&raw const p).cast::<c_void>(),
                size_of::<MtpMvParam>(),
            );
            gpu_run_kernel(
                cmd,
                (spec.n as u32).div_ceil(rows_per_tg),
                1,
                1,
                MTP_MV_THREADS,
                1,
                1,
            );
        } else if spec.is_prefill == 0 && spec.m <= INK2_MAX_BATCH_ROWS {
            let rows_per_tg = (MTP_BF16_MV_SGS / spec.split) * MTP_BF16_MV_ROWS_PER_SG;
            let p = MtpMvmParam {
                mv: MtpMvParam {
                    n: spec.n as u32,
                    k: spec.k as u32,
                    group_rows: spec.n as u32,
                    group_k: 0,
                    round: 0,
                    split: spec.split,
                },
                m: spec.m as u32,
                lda: spec.k as u32,
                ldy: spec.ldy as u32,
            };
            gpu_select_kernel(cmd, (*mg).k_mvm_bf16);
            gpu_bind_buffer(cmd, 0, w, 0);
            gpu_bind_buffer(cmd, 2, x, 0);
            gpu_bind_buffer(cmd, 3, y, 0);
            gpu_copy_bytes(
                cmd,
                4,
                (&raw const p).cast::<c_void>(),
                size_of::<MtpMvmParam>(),
            );
            gpu_run_kernel(
                cmd,
                (spec.n as u32).div_ceil(rows_per_tg),
                1,
                1,
                MTP_MV_THREADS,
                1,
                1,
            );
        } else {
            let p = MtpMmParam {
                m: spec.m as u32,
                n: spec.n as u32,
                k: spec.k as u32,
                round: 0,
                lda: spec.k as u32,
                ldy: spec.ldy as u32,
            };
            gpu_select_kernel(cmd, (*mg).k_mm_bf16);
            gpu_bind_buffer(cmd, 0, w, 0);
            gpu_bind_buffer(cmd, 2, x, 0);
            gpu_bind_buffer(cmd, 3, y, 0);
            gpu_copy_bytes(
                cmd,
                4,
                (&raw const p).cast::<c_void>(),
                size_of::<MtpMmParam>(),
            );
            let tiles_n = (spec.n as u32).div_ceil(MTP_MM_TILE_N);
            let tiles_m = (spec.m as u32).div_ceil(MTP_MM_TILE_M);
            gpu_run_kernel(cmd, tiles_n * tiles_m, 1, 1, MTP_MM_THREADS, 1, 1);
        }
    }
}

/// Dispatches 2 BF16 projections sharing input `x` and width `k` in one fused
/// dispatch for `m <= INK2_MAX_BATCH_ROWS`, or two `mm_bf16` calls during prefill.
///
/// # Safety
/// All pointers must refer to valid live GPU objects.
unsafe fn run_linear2(
    cmd: *mut GpuCommandBuffer,
    pair: [(*const MtpBf16Lin, *const Buf); 2],
    x: *const Buf,
    m: c_int,
    is_prefill: c_int,
) {
    let (a, ya) = pair[0];
    let (b, yb) = pair[1];
    let mg = mtp_global();
    // SAFETY: Caller supplies live command buffer, weight descriptors, and buffers.
    unsafe {
        if is_prefill == 0 && m <= INK2_MAX_BATCH_ROWS {
            let an = (*a).n as u32;
            let bn = (*b).n as u32;
            let ak = (*a).k as u32;
            let max_n = an.max(bn);
            let split = if max_n <= MTP_LINEAR2_SPLIT_MAX_N {
                2
            } else {
                1
            };
            let rows_per_tg = (MTP_BF16_MV_SGS / split) * MTP_BF16_MV_ROWS_PER_SG;
            let dims: [[u32; 2]; 2] = [[an, an], [bn, bn]];
            if m == 1 {
                let p = MtpMvParam {
                    n: max_n,
                    k: ak,
                    group_rows: max_n,
                    group_k: 0,
                    round: 0,
                    split,
                };
                gpu_select_kernel(cmd, (*mg).k_mv_bf16_2);
                gpu_bind_buffer(cmd, 0, &raw const (*a).w, 0);
                gpu_bind_buffer(cmd, 2, x, 0);
                gpu_bind_buffer(cmd, 3, ya, 0);
                gpu_copy_bytes(
                    cmd,
                    4,
                    (&raw const p).cast::<c_void>(),
                    size_of::<MtpMvParam>(),
                );
                gpu_bind_buffer(cmd, 5, &raw const (*b).w, 0);
                gpu_bind_buffer(cmd, 7, yb, 0);
                gpu_copy_bytes(
                    cmd,
                    11,
                    dims.as_ptr().cast::<c_void>(),
                    size_of::<[[u32; 2]; 2]>(),
                );
                gpu_run_kernel(cmd, max_n.div_ceil(rows_per_tg), 2, 1, MTP_MV_THREADS, 1, 1);
            } else {
                let p = MtpMvmParam {
                    mv: MtpMvParam {
                        n: max_n,
                        k: ak,
                        group_rows: max_n,
                        group_k: 0,
                        round: 0,
                        split,
                    },
                    m: m as u32,
                    lda: ak,
                    ldy: max_n,
                };
                gpu_select_kernel(cmd, (*mg).k_mvm_bf16_2);
                gpu_bind_buffer(cmd, 0, &raw const (*a).w, 0);
                gpu_bind_buffer(cmd, 2, x, 0);
                gpu_bind_buffer(cmd, 3, ya, 0);
                gpu_copy_bytes(
                    cmd,
                    4,
                    (&raw const p).cast::<c_void>(),
                    size_of::<MtpMvmParam>(),
                );
                gpu_bind_buffer(cmd, 5, &raw const (*b).w, 0);
                gpu_bind_buffer(cmd, 7, yb, 0);
                gpu_copy_bytes(
                    cmd,
                    11,
                    dims.as_ptr().cast::<c_void>(),
                    size_of::<[[u32; 2]; 2]>(),
                );
                gpu_run_kernel(cmd, max_n.div_ceil(rows_per_tg), 2, 1, MTP_MV_THREADS, 1, 1);
            }
            return;
        }
        run_linear(
            cmd,
            &raw const (*a).w,
            x,
            ya,
            LinearSpec {
                m,
                n: (*a).n,
                k: (*a).k,
                ldy: (*a).n,
                split: 1,
                is_prefill,
            },
        );
        run_linear(
            cmd,
            &raw const (*b).w,
            x,
            yb,
            LinearSpec {
                m,
                n: (*b).n,
                k: (*b).k,
                ldy: (*b).n,
                split: 1,
                is_prefill,
            },
        );
    }
}

/// Dispatches fused Q, K, and V BF16 projections for the 8-row draft block.
///
/// # Safety
/// All pointers must refer to valid live GPU objects.
unsafe fn run_qkv_block(
    cmd: *mut GpuCommandBuffer,
    ml: *const MtpLayer,
    x: *const Buf,
    yq: *const Buf,
    yk: *const Buf,
    yv: *const Buf,
) {
    let mg = mtp_global();
    // SAFETY: Caller provides valid command buffer, layer weights, and buffers.
    unsafe {
        let qn = (*ml).wq.n as u32;
        let kn = (*ml).wk.n as u32;
        let vn = (*ml).wv.n as u32;
        let qk = (*ml).wq.k as u32;
        let dims: [[u32; 2]; 3] = [[qn, qn], [kn, kn], [vn, vn]];
        let p = MtpMvmParam {
            mv: MtpMvParam {
                n: qn,
                k: qk,
                group_rows: qn,
                group_k: 0,
                round: 0,
                split: 1,
            },
            m: INK2_MTP_BLOCK_SIZE as u32,
            lda: qk,
            ldy: qn,
        };
        gpu_select_kernel(cmd, (*mg).k_mvm_bf16_3);
        gpu_bind_buffer(cmd, 0, &raw const (*ml).wq.w, 0);
        gpu_bind_buffer(cmd, 2, x, 0);
        gpu_bind_buffer(cmd, 3, yq, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<MtpMvmParam>(),
        );
        gpu_bind_buffer(cmd, 5, &raw const (*ml).wk.w, 0);
        gpu_bind_buffer(cmd, 7, yk, 0);
        gpu_bind_buffer(cmd, 8, &raw const (*ml).wv.w, 0);
        gpu_bind_buffer(cmd, 10, yv, 0);
        gpu_copy_bytes(
            cmd,
            11,
            dims.as_ptr().cast::<c_void>(),
            size_of::<[[u32; 2]; 3]>(),
        );
        gpu_run_kernel(
            cmd,
            qn.div_ceil(MTP_BF16_ROWS_PER_TG),
            3,
            1,
            MTP_MV_THREADS,
            1,
            1,
        );
    }
}

/// Dispatches unrounded weighted RMSNorm over `rows` rows of `INK2_DIM` floats.
///
/// # Safety
/// `cmd`, `x`, `w`, and `y` must point to live GPU objects.
unsafe fn run_rmsnorm(
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    w: *const Buf,
    y: *const Buf,
    rows: c_int,
) {
    let p = MtpNormParam {
        dim: INK2_DIM as u32,
        round: 0,
        eps: MTP_RMS_EPS,
    };
    let mg = mtp_global();
    // SAFETY: Caller supplies valid command buffer and buffers.
    unsafe {
        gpu_select_kernel(cmd, (*mg).k_rmsnorm);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, w, 0);
        gpu_bind_buffer(cmd, 2, y, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const p).cast::<c_void>(),
            size_of::<MtpNormParam>(),
        );
        gpu_run_kernel(cmd, rows as u32, 1, 1, MTP_ROW_THREADS, 1, 1);
    }
}

/// Dispatches elementwise unrounded residual add `out = a + b`.
///
/// # Safety
/// `cmd`, `a`, `b`, and `out` must point to live GPU objects.
unsafe fn run_add(
    cmd: *mut GpuCommandBuffer,
    a: *const Buf,
    b: *const Buf,
    out: *const Buf,
    count: u32,
) {
    let args = [count, 0u32];
    let mg = mtp_global();
    // SAFETY: Caller supplies valid command buffer and buffers.
    unsafe {
        gpu_select_kernel(cmd, (*mg).k_add);
        gpu_bind_buffer(cmd, 0, a, 0);
        gpu_bind_buffer(cmd, 1, b, 0);
        gpu_bind_buffer(cmd, 2, out, 0);
        gpu_copy_bytes(
            cmd,
            3,
            args.as_ptr().cast::<c_void>(),
            size_of::<[u32; 2]>(),
        );
        gpu_run_kernel(
            cmd,
            count.div_ceil(MTP_ELEM_THREADS),
            1,
            1,
            MTP_ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Initializes MTP configuration, kernels, and weight registration from
/// `dir/mtp.safetensors` when `requested_drafts > 0`. Selects packed FP8 E4M3 KV
/// caches when `fp8_kv` is non-zero. Returns the active draft limit (`0` when
/// disabled or `mtp.safetensors` is absent).
///
/// # Safety
/// `gpu` and `weights` must point to live objects that remain valid for the model's
/// lifetime; `dir` must point to a valid NUL-terminated directory path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_init(
    gpu: *mut Gpu,
    weights: *mut WeightGroup,
    dir: *const c_char,
    requested_drafts: c_int,
    fp8_kv: c_int,
) -> c_int {
    let mg = mtp_global();
    // SAFETY: Single-threaded model load initialization writing to singleton `MTP`.
    unsafe {
        (*mg).active_drafts = 0;
        (*mg).use_fp8_kv = c_int::from(fp8_kv != 0);
        if requested_drafts <= 0 {
            return 0;
        }

        let dir_str = CStr::from_ptr(dir).to_string_lossy();
        let mtp_path = format!("{dir_str}/mtp.safetensors");
        let c_path =
            CString::new(mtp_path).unwrap_or_else(|_| die_msg("invalid MTP checkpoint path"));
        if libc::access(c_path.as_ptr(), libc::R_OK) != 0 {
            return 0;
        }

        check_mtp_config(dir_str.as_ref());
        (*mg).mtp_index = tensor_index_open_file(c_path.as_ptr());
        let idx = (*mg).mtp_index;
        load_fuse_probs(get_tensor(idx, "fuse_weight"));

        add_vec(weights, idx, &raw mut (*mg).mask_embed, "mask_embed");
        add_vec(weights, idx, &raw mut (*mg).final_norm, "norm.weight");

        let mut local_slot: c_int = 0;
        for l in 0..INK2_MTP_LAYERS {
            let ml = (*mg).layers.as_mut_ptr().add(l as usize);
            let is_global = c_int::from(l == INK2_MTP_GLOBAL_LAYER);
            (*ml).is_global = is_global;
            (*ml).local_slot = if is_global != 0 {
                -1
            } else {
                let s = local_slot;
                local_slot += 1;
                s
            };
            let prefix = format!("layers.{l}");
            add_vec(
                weights,
                idx,
                &raw mut (*ml).dflare_norm,
                &format!("{prefix}.dflare_norm.weight"),
            );
            add_vec(
                weights,
                idx,
                &raw mut (*ml).input_norm,
                &format!("{prefix}.input_layernorm.weight"),
            );
            add_vec(
                weights,
                idx,
                &raw mut (*ml).post_attn_norm,
                &format!("{prefix}.post_attention_layernorm.weight"),
            );
            add_vec(
                weights,
                idx,
                &raw mut (*ml).q_norm,
                &format!("{prefix}.self_attn.q_norm.weight"),
            );
            add_vec(
                weights,
                idx,
                &raw mut (*ml).k_norm,
                &format!("{prefix}.self_attn.k_norm.weight"),
            );
            add_vec(
                weights,
                idx,
                &raw mut (*ml).k_norm_ctx,
                &format!("{prefix}.self_attn.k_norm_ctx.weight"),
            );

            add_bf16_lin(
                weights,
                &raw mut (*ml).wq,
                get_tensor(idx, &format!("{prefix}.self_attn.q_proj.weight")),
                INK2_Q_DIM,
                INK2_DIM,
            );
            add_bf16_lin(
                weights,
                &raw mut (*ml).wk,
                get_tensor(idx, &format!("{prefix}.self_attn.k_proj.weight")),
                INK2_KV_DIM,
                INK2_DIM,
            );
            add_bf16_lin(
                weights,
                &raw mut (*ml).wv,
                get_tensor(idx, &format!("{prefix}.self_attn.v_proj.weight")),
                INK2_KV_DIM,
                INK2_DIM,
            );
            add_bf16_lin(
                weights,
                &raw mut (*ml).wo,
                get_tensor(idx, &format!("{prefix}.self_attn.o_proj.weight")),
                INK2_DIM,
                INK2_Q_DIM,
            );
            add_bf16_lin(
                weights,
                &raw mut (*ml).wk_ctx,
                get_tensor(idx, &format!("{prefix}.self_attn.k_proj_ctx.weight")),
                INK2_KV_DIM,
                INK2_DIM,
            );
            add_bf16_lin(
                weights,
                &raw mut (*ml).wv_ctx,
                get_tensor(idx, &format!("{prefix}.self_attn.v_proj_ctx.weight")),
                INK2_KV_DIM,
                INK2_DIM,
            );

            add_bf16_lin(
                weights,
                &raw mut (*ml).gate_proj,
                get_tensor(idx, &format!("{prefix}.mlp.gate_proj.weight")),
                INK2_MTP_INTER,
                INK2_DIM,
            );
            add_bf16_lin(
                weights,
                &raw mut (*ml).up_proj,
                get_tensor(idx, &format!("{prefix}.mlp.up_proj.weight")),
                INK2_MTP_INTER,
                INK2_DIM,
            );
            add_bf16_lin(
                weights,
                &raw mut (*ml).down_proj,
                get_tensor(idx, &format!("{prefix}.mlp.down_proj.weight")),
                INK2_DIM,
                INK2_MTP_INTER,
            );
        }

        add_vec(
            weights,
            idx,
            &raw mut (*mg).markov_dflare_norm,
            "markov_head.dflare_norm.weight",
        );
        add_raw(
            weights,
            &raw mut (*mg).markov_w1,
            get_tensor(idx, "markov_head.markov_w1.weight"),
        );
        add_bf16_lin(
            weights,
            &raw mut (*mg).rnn_proj,
            get_tensor(idx, "markov_head.rnn_proj.weight"),
            INK2_MTP_RNN_OUT,
            INK2_MTP_RNN_IN,
        );
        add_vec(
            weights,
            idx,
            &raw mut (*mg).rnn_bias,
            "markov_head.rnn_proj.bias",
        );
        add_bf16_lin(
            weights,
            &raw mut (*mg).hidden_out,
            get_tensor(idx, "markov_head.hidden_out.weight"),
            INK2_DIM,
            INK2_MTP_MARKOV_RANK,
        );
        add_vec(
            weights,
            idx,
            &raw mut (*mg).hidden_bias,
            "markov_head.hidden_out.bias",
        );
        weight_group_add_generated(
            weights,
            &raw mut (*mg).u_markov_unit,
            (INK2_VOCAB as usize) * (INK2_MTP_MARKOV_RANK as usize) * size_of::<u16>(),
            fill_noop,
            ptr::null(),
            0,
        );
        weight_group_add_generated(
            weights,
            &raw mut (*mg).u_markov_norm,
            (INK2_VOCAB as usize) * size_of::<f32>(),
            fill_noop,
            ptr::null(),
            0,
        );

        (*mg).k_mv_bf16 = gpu_find_kernel(gpu, c"mv_bf16".as_ptr());
        (*mg).k_mv_bf16_2 = gpu_find_kernel(gpu, c"mv_bf16_2".as_ptr());
        (*mg).k_mvm_bf16 = gpu_find_kernel(gpu, c"mvm_bf16".as_ptr());
        (*mg).k_mvm_bf16_2 = gpu_find_kernel(gpu, c"mvm_bf16_2".as_ptr());
        (*mg).k_mvm_bf16_3 = gpu_find_kernel(gpu, c"mvm_bf16_3".as_ptr());
        (*mg).k_mm_bf16 = gpu_find_kernel(gpu, c"mm_bf16".as_ptr());
        (*mg).k_rmsnorm = gpu_find_kernel(gpu, c"ink2_rmsnorm".as_ptr());
        (*mg).k_copy = gpu_find_kernel(gpu, c"ink2_copy".as_ptr());
        (*mg).k_add = gpu_find_kernel(gpu, c"ink2_add".as_ptr());
        (*mg).k_fuse_norm = gpu_find_kernel(gpu, c"ink2_mtp_fuse_norm".as_ptr());
        (*mg).k_ctx_kv_store = gpu_find_kernel(gpu, c"ink2_mtp_ctx_kv_store".as_ptr());
        (*mg).k_ctx_kv_store_fp8 = gpu_find_kernel(gpu, c"ink2_mtp_ctx_kv_store_fp8".as_ptr());
        (*mg).k_block_init = gpu_find_kernel(gpu, c"ink2_mtp_block_init".as_ptr());
        (*mg).k_block_qk_prep = gpu_find_kernel(gpu, c"ink2_mtp_block_qk_prep".as_ptr());
        // Validate non-block attention kernels exist in the compiled Metal library.
        let _ = gpu_find_kernel(gpu, c"ink2_mtp_attend_part".as_ptr());
        let _ = gpu_find_kernel(gpu, c"ink2_mtp_attend_part_fp8".as_ptr());
        (*mg).k_attend_part_block = gpu_find_kernel(gpu, c"ink2_mtp_attend_part_block".as_ptr());
        (*mg).k_attend_part_fp8_block =
            gpu_find_kernel(gpu, c"ink2_mtp_attend_part_fp8_block".as_ptr());
        (*mg).k_attend_combine = gpu_find_kernel(gpu, c"ink2_mtp_attend_combine".as_ptr());
        (*mg).k_swiglu = gpu_find_kernel(gpu, c"ink2_mtp_swiglu".as_ptr());
        (*mg).k_markov_concat = gpu_find_kernel(gpu, c"ink2_mtp_markov_concat".as_ptr());
        (*mg).k_markov_gru = gpu_find_kernel(gpu, c"ink2_mtp_markov_gru".as_ptr());
        (*mg).k_markov_add = gpu_find_kernel(gpu, c"ink2_mtp_markov_add".as_ptr());
        (*mg).k_unembed_argmax_part =
            gpu_find_kernel(gpu, c"ink2_mtp_unembed_argmax_part".as_ptr());
        (*mg).k_unembed_argmax_final =
            gpu_find_kernel(gpu, c"ink2_mtp_unembed_argmax_final".as_ptr());
        (*mg).k_build_markov_unembed =
            gpu_find_kernel(gpu, c"ink2_mtp_build_markov_unembed".as_ptr());
        (*mg).k_h_add_bias = gpu_find_kernel(gpu, c"ink2_mtp_h_add_bias".as_ptr());
        (*mg).k_base_unembed_part = gpu_find_kernel(gpu, c"ink2_mtp_base_unembed_part".as_ptr());
        (*mg).k_base_argmax_final = gpu_find_kernel(gpu, c"ink2_mtp_base_argmax_final".as_ptr());
        (*mg).k_rnn_static = gpu_find_kernel(gpu, c"ink2_mtp_rnn_static".as_ptr());
        (*mg).k_rnn_dyn = gpu_find_kernel(gpu, c"ink2_mtp_rnn_dyn".as_ptr());
        (*mg).k_markov_gru_bound = gpu_find_kernel(gpu, c"ink2_mtp_markov_gru_bound".as_ptr());
        (*mg).k_markov_argmax_part = gpu_find_kernel(gpu, c"ink2_mtp_markov_argmax_part".as_ptr());

        (*mg).active_drafts = requested_drafts.min(INK2_MTP_MAX_DRAFTS);
        (*mg).active_drafts
    }
}

/// Builds derived GPU weight tables (factored Markov unembed rows and norms)
/// after the shared weight group finishes loading.
///
/// # Safety
/// `gpu` and `unembed_w` must point to live resident GPU objects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_prepare_weights(gpu: *mut Gpu, unembed_w: *const Buf) {
    let mg = mtp_global();
    // SAFETY: Dispatches one-time GPU precomputation into resident derived buffers.
    unsafe {
        if (*mg).active_drafts == 0
            || !(*mg).u_markov_unit.is_valid()
            || !(*mg).u_markov_norm.is_valid()
        {
            return;
        }
        let p = MtpBuildMarkovParam {
            vocab: INK2_VOCAB as u32,
            dim: INK2_DIM as u32,
            rank: INK2_MTP_MARKOV_RANK as u32,
        };
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, (*mg).k_build_markov_unembed);
        gpu_bind_buffer(&raw mut cmd, 0, unembed_w, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*mg).hidden_out.w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*mg).u_markov_unit, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*mg).u_markov_norm, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<MtpBuildMarkovParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (INK2_VOCAB as u32).div_ceil(MTP_BUILD_M),
            1,
            1,
            MTP_BUILD_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(gpu);
    }
}

/// Returns the active maximum drafts per pass, or `0` when MTP is disabled.
#[unsafe(no_mangle)]
pub extern "C" fn inkling2_mtp_active_drafts() -> c_int {
    // SAFETY: Single-threaded read of plain integer field.
    unsafe { (*mtp_global()).active_drafts }
}

/// Returns the byte width of one MTP KV cache row (BF16 or packed FP8).
#[unsafe(no_mangle)]
pub extern "C" fn inkling2_mtp_kv_row_bytes() -> usize {
    // SAFETY: Single-threaded read of plain integer flag.
    unsafe {
        if (*mtp_global()).use_fp8_kv != 0 {
            INK2_FP8_KV_ROW_BYTES
        } else {
            INK2_BF16_KV_ROW_BYTES
        }
    }
}

/// Returns the total byte size of one state's MTP sliding-window KV rings.
#[unsafe(no_mangle)]
pub extern "C" fn inkling2_mtp_slide_kv_bytes() -> usize {
    (INK2_MTP_LOCAL_COUNT as usize) * 2 * mtp_slide_one_bytes()
}

/// Returns the rolling snapshot byte size contributed by MTP (`0` when disabled).
#[unsafe(no_mangle)]
pub extern "C" fn inkling2_mtp_snap_rolling_bytes() -> usize {
    if inkling2_mtp_active_drafts() != 0 {
        inkling2_mtp_slide_kv_bytes() + INK2_MTP_FRNN_BYTES
    } else {
        0
    }
}

/// Estimates GPU workspace bytes needed by MTP for `rows` forward tokens.
#[unsafe(no_mangle)]
pub extern "C" fn inkling2_mtp_estimate_work_bytes(rows: c_int) -> u64 {
    if inkling2_mtp_active_drafts() == 0 {
        return 0;
    }
    let r = rows as usize;
    let blk = INK2_MTP_BLOCK_SIZE as usize;
    let dim = INK2_DIM as usize;
    let q_dim = INK2_Q_DIM as usize;
    let kv_dim = INK2_KV_DIM as usize;
    let inter = INK2_MTP_INTER as usize;
    let max_d = INK2_MTP_MAX_DRAFTS as usize;
    let vocab = INK2_VOCAB as usize;
    let parts = MTP_UNEMBED_PARTS as usize;
    // SAFETY: `gpu_round_up_to_pages` is a pure page-size rounding query.
    unsafe {
        let mut bytes = 0u64;
        bytes +=
            gpu_round_up_to_pages((INK2_MTP_TAPS as usize) * r * dim * size_of::<f32>()) as u64;
        bytes += gpu_round_up_to_pages(r * dim * size_of::<f32>()) as u64;
        bytes += 2 * gpu_round_up_to_pages(r * kv_dim * size_of::<f32>()) as u64;
        bytes += 5 * gpu_round_up_to_pages(blk * dim * size_of::<f32>()) as u64;
        bytes += 2 * gpu_round_up_to_pages(blk * q_dim * size_of::<f32>()) as u64;
        bytes += 2 * gpu_round_up_to_pages(blk * kv_dim * size_of::<f32>()) as u64;
        bytes += gpu_round_up_to_pages(blk * q_dim * size_of::<u16>()) as u64;
        bytes += 2 * gpu_round_up_to_pages(blk * kv_dim * size_of::<u16>()) as u64;
        bytes += gpu_round_up_to_pages(
            blk * (INK2_HEADS as usize)
                * (MTP_MAX_PARTS as usize)
                * (MTP_PART_FLOATS as usize)
                * size_of::<f32>(),
        ) as u64;
        bytes += 3 * gpu_round_up_to_pages(blk * inter * size_of::<f32>()) as u64;
        bytes += gpu_round_up_to_pages(parts * size_of::<MtpArgmaxPair>()) as u64;
        bytes += gpu_round_up_to_pages(max_d * dim * size_of::<f32>()) as u64;
        bytes += gpu_round_up_to_pages(max_d * vocab * size_of::<f32>()) as u64;
        bytes += gpu_round_up_to_pages(max_d * parts * size_of::<MtpArgmaxPair>()) as u64;
        bytes += gpu_round_up_to_pages(max_d * size_of::<i32>()) as u64;
        bytes +=
            gpu_round_up_to_pages(max_d * (INK2_MTP_RNN_OUT as usize) * size_of::<f32>()) as u64;
        bytes += gpu_round_up_to_pages(MTP_STEP_BOUND_FLOATS * size_of::<f32>()) as u64;
        bytes
    }
}

/// Returns the GPU bytes currently allocated inside `w`.
///
/// # Safety
/// `w` must point to a valid initialized [`Ink2MtpWork`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_work_bytes(w: *const Ink2MtpWork) -> u64 {
    // SAFETY: Caller supplies a valid initialized `Ink2MtpWork`.
    unsafe {
        let mut bytes = 0u64;
        for buf in work_buf_ptrs(w) {
            bytes += (*buf).allocated as u64;
        }
        bytes
    }
}

/// Releases all buffers in `w` after prior GPU commands finish and clears `*w`.
///
/// # Safety
/// `w` must point to a valid initialized [`Ink2MtpWork`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_free_work(w: *mut Ink2MtpWork) {
    // SAFETY: Defers freeing every live Metal buffer and zeroes `*w`.
    unsafe {
        for buf in work_buf_mut_ptrs(w) {
            if (*buf).is_valid() {
                gpu_mark_to_free(buf);
            }
        }
        *w = Ink2MtpWork::zeroed();
    }
}

/// Ensures `w` holds at least `rows` context injection rows and fixed drafting scratch buffers.
///
/// # Safety
/// `gpu`, `work_slot`, and `w` must point to live initialized objects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_ensure_work(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    w: *mut Ink2MtpWork,
    rows: c_int,
) {
    if inkling2_mtp_active_drafts() == 0 {
        return;
    }
    let blk = INK2_MTP_BLOCK_SIZE as usize;
    let dim = INK2_DIM as usize;
    let q_dim = INK2_Q_DIM as usize;
    let kv_dim = INK2_KV_DIM as usize;
    let inter = INK2_MTP_INTER as usize;
    let max_d = INK2_MTP_MAX_DRAFTS as usize;
    let vocab = INK2_VOCAB as usize;
    let parts = MTP_UNEMBED_PARTS as usize;
    let rank = INK2_MTP_MARKOV_RANK as usize;
    // SAFETY: Allocates counted GPU buffers via raw pointers into `*w`.
    unsafe {
        if !(*w).cur.is_valid() {
            (*w).kv_tgt = mtp_work_alloc(
                gpu,
                work_slot,
                (INK2_MTP_LAYERS as usize)
                    * (INK2_MAX_BATCH_ROWS as usize)
                    * size_of::<MtpKvTarget>(),
            );
            (*w).frnn_tgt = mtp_work_alloc(
                gpu,
                work_slot,
                (INK2_MAX_BATCH_ROWS as usize) * size_of::<MtpFrnnTarget>(),
            );
            (*w).cur = mtp_work_alloc(gpu, work_slot, blk * dim * size_of::<f32>());
            (*w).xn = mtp_work_alloc(gpu, work_slot, blk * dim * size_of::<f32>());
            (*w).q_raw = mtp_work_alloc(gpu, work_slot, blk * q_dim * size_of::<f32>());
            (*w).k_raw = mtp_work_alloc(gpu, work_slot, blk * kv_dim * size_of::<f32>());
            (*w).v_raw = mtp_work_alloc(gpu, work_slot, blk * kv_dim * size_of::<f32>());
            (*w).q_blk = mtp_work_alloc(gpu, work_slot, blk * q_dim * size_of::<u16>());
            (*w).k_blk = mtp_work_alloc(gpu, work_slot, blk * kv_dim * size_of::<u16>());
            (*w).v_blk = mtp_work_alloc(gpu, work_slot, blk * kv_dim * size_of::<u16>());
            (*w).part = mtp_work_alloc(
                gpu,
                work_slot,
                blk * (INK2_HEADS as usize)
                    * (MTP_MAX_PARTS as usize)
                    * (MTP_PART_FLOATS as usize)
                    * size_of::<f32>(),
            );
            (*w).attn_out = mtp_work_alloc(gpu, work_slot, blk * q_dim * size_of::<f32>());
            (*w).o_out = mtp_work_alloc(gpu, work_slot, blk * dim * size_of::<f32>());
            (*w).gate = mtp_work_alloc(gpu, work_slot, blk * inter * size_of::<f32>());
            (*w).up = mtp_work_alloc(gpu, work_slot, blk * inter * size_of::<f32>());
            (*w).h_mlp = mtp_work_alloc(gpu, work_slot, blk * inter * size_of::<f32>());
            (*w).mlp_out = mtp_work_alloc(gpu, work_slot, blk * dim * size_of::<f32>());
            (*w).h_final = mtp_work_alloc(gpu, work_slot, blk * dim * size_of::<f32>());
            (*w).rnn_state = mtp_work_alloc(gpu, work_slot, rank * size_of::<f32>());
            (*w).joint = mtp_work_alloc(
                gpu,
                work_slot,
                (INK2_MTP_RNN_IN as usize) * size_of::<f32>(),
            );
            (*w).proj = mtp_work_alloc(
                gpu,
                work_slot,
                (INK2_MTP_RNN_OUT as usize) * size_of::<f32>(),
            );
            (*w).latent = mtp_work_alloc(gpu, work_slot, rank * size_of::<f32>());
            (*w).corr = mtp_work_alloc(gpu, work_slot, dim * size_of::<f32>());
            (*w).h_eff = mtp_work_alloc(gpu, work_slot, dim * size_of::<f32>());
            (*w).argmax_parts = mtp_work_alloc(gpu, work_slot, parts * size_of::<MtpArgmaxPair>());
            (*w).tok = mtp_work_alloc(gpu, work_slot, blk * size_of::<i32>());
            (*w).h_base = mtp_work_alloc(gpu, work_slot, max_d * dim * size_of::<f32>());
            (*w).base_logits = mtp_work_alloc(gpu, work_slot, max_d * vocab * size_of::<f32>());
            (*w).base_argmax_parts =
                mtp_work_alloc(gpu, work_slot, max_d * parts * size_of::<MtpArgmaxPair>());
            (*w).best_base_id = mtp_work_alloc(gpu, work_slot, max_d * size_of::<i32>());
            (*w).proj_static = mtp_work_alloc(
                gpu,
                work_slot,
                max_d * (INK2_MTP_RNN_OUT as usize) * size_of::<f32>(),
            );
            (*w).step_bound =
                mtp_work_alloc(gpu, work_slot, MTP_STEP_BOUND_FLOATS * size_of::<f32>());
        }
        if rows > (*w).cap_rows {
            if (*w).taps.is_valid() {
                gpu_mark_to_free(&raw mut (*w).taps);
            }
            if (*w).ctx.is_valid() {
                gpu_mark_to_free(&raw mut (*w).ctx);
            }
            if (*w).k_ctx_raw.is_valid() {
                gpu_mark_to_free(&raw mut (*w).k_ctx_raw);
            }
            if (*w).v_ctx_raw.is_valid() {
                gpu_mark_to_free(&raw mut (*w).v_ctx_raw);
            }
            let cap = rows.max(INK2_MAX_VERIFY);
            (*w).cap_rows = cap;
            let cap_u = cap as usize;
            (*w).taps = mtp_work_alloc(
                gpu,
                work_slot,
                (INK2_MTP_TAPS as usize) * cap_u * dim * size_of::<f32>(),
            );
            (*w).ctx = mtp_work_alloc(gpu, work_slot, cap_u * dim * size_of::<f32>());
            (*w).k_ctx_raw = mtp_work_alloc(gpu, work_slot, cap_u * kv_dim * size_of::<f32>());
            (*w).v_ctx_raw = mtp_work_alloc(gpu, work_slot, cap_u * kv_dim * size_of::<f32>());
        }
    }
}

/// Allocates MTP rolling per-sequence state buffers (`slide_kv` and `frnn`) and binds
/// `global_kv` for draft layer 1's global context KV slices. Returns `1` on success or
/// `0` on memory refusal.
///
/// # Safety
/// `gpu`, `state_slot`, `ms`, and `global_kv` must point to live objects. `global_kv`
/// must outlive `ms`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_state_init(
    gpu: *mut Gpu,
    state_slot: *mut MemorySlot,
    ms: *mut Ink2MtpState,
    global_kv: *const KvPageTable,
) -> c_int {
    // SAFETY: Writes every field directly and rolls back on allocation failure.
    unsafe {
        ptr::write(
            ms,
            Ink2MtpState {
                global_kv,
                ..Ink2MtpState::zeroed()
            },
        );
        if inkling2_mtp_active_drafts() == 0 {
            return 1;
        }
        let slide_bytes = inkling2_mtp_slide_kv_bytes();
        (*ms).slide_kv = mtp_state_try_alloc(gpu, state_slot, slide_bytes);
        (*ms).frnn = if (*ms).slide_kv.is_valid() {
            mtp_state_try_alloc(gpu, state_slot, INK2_MTP_FRNN_BYTES)
        } else {
            empty_buf()
        };
        if !(*ms).frnn.is_valid() {
            if (*ms).slide_kv.is_valid() {
                gpu_free(&raw mut (*ms).slide_kv);
            }
            *ms = Ink2MtpState::zeroed();
            return 0;
        }
        ptr::write_bytes((*ms).slide_kv.ptr, 0, slide_bytes);
        ptr::write_bytes((*ms).frnn.ptr, 0, INK2_MTP_FRNN_BYTES);
        1
    }
}

/// Frees all GPU buffers owned by `ms` and clears `*ms`.
///
/// # Safety
/// `ms` must point to a valid initialized [`Ink2MtpState`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_state_free(ms: *mut Ink2MtpState) {
    // SAFETY: Defers freeing live buffers and clears `*ms`.
    unsafe {
        if (*ms).slide_kv.is_valid() {
            gpu_mark_to_free(&raw mut (*ms).slide_kv);
        }
        if (*ms).frnn.is_valid() {
            gpu_mark_to_free(&raw mut (*ms).frnn);
        }
        *ms = Ink2MtpState::zeroed();
    }
}

/// Returns the fixed rolling byte footprint of one [`Ink2MtpState`] (excluding global
/// KV slices stored in the parent state's page table).
#[unsafe(no_mangle)]
pub extern "C" fn inkling2_mtp_state_rolling_bytes() -> usize {
    if inkling2_mtp_active_drafts() == 0 {
        return 0;
    }
    // SAFETY: `gpu_round_up_to_pages` is a pure rounding helper.
    unsafe {
        gpu_round_up_to_pages(inkling2_mtp_slide_kv_bytes())
            + gpu_round_up_to_pages(INK2_MTP_FRNN_BYTES)
    }
}

/// Copies target hidden state `src` (`[rows, INK2_DIM]` FP32) into tap slot `tap_idx`
/// (`0..4`) of `w.taps` on the GPU.
///
/// # Safety
/// `cmd`, `src`, and `w` must point to live objects, with `0 <= tap_idx < 4` and
/// `rows <= w.cap_rows`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_capture_tap(
    cmd: *mut GpuCommandBuffer,
    src: *const Buf,
    w: *const Ink2MtpWork,
    tap_idx: c_int,
    rows: c_int,
) {
    let mg = mtp_global();
    // SAFETY: Caller provides valid command buffer, source buffer, and sized workspace.
    unsafe {
        if (*mg).active_drafts == 0 {
            return;
        }
        let dst_off =
            (tap_idx as usize) * ((*w).cap_rows as usize) * (INK2_DIM as usize) * size_of::<f32>();
        let count = ((rows as usize) * (INK2_DIM as usize)) as u32;
        gpu_select_kernel(cmd, (*mg).k_copy);
        gpu_bind_buffer(cmd, 0, src, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*w).taps, dst_off);
        gpu_copy_bytes(
            cmd,
            2,
            (&raw const count).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(
            cmd,
            count.div_ceil(MTP_ELEM_THREADS),
            1,
            1,
            MTP_ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Injects the 4 captured target taps into each draft layer's context KV cache and
/// the rolling `f_rnn` ring for one sequence (`batched == 0`) or multiple states
/// (`batched != 0`).
///
/// # Safety
/// `cmd`, `w`, `states`, and `pos` must point to live initialized objects covering
/// `rows` (when `batched != 0`) or `1` entry (when `batched == 0`).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_inject(
    cmd: *mut GpuCommandBuffer,
    w: *mut Ink2MtpWork,
    states: *const *mut Ink2MtpState,
    pos: *const c_int,
    rows: c_int,
    batched: c_int,
    is_prefill: c_int,
    rem_after: c_int,
    skip_global: c_int,
) {
    let mg = mtp_global();
    // SAFETY: Uses raw pointers throughout command encoding; all targets stay resident.
    unsafe {
        if (*mg).active_drafts == 0 {
            return;
        }
        if batched != 0 {
            let kt = (*w).kv_tgt.ptr.cast::<MtpKvTarget>();
            let ft = (*w).frnn_tgt.ptr.cast::<MtpFrnnTarget>();
            for r in 0..rows as usize {
                let sr = *states.add(r);
                let pr = *pos.add(r) as u32;
                *ft.add(r) = MtpFrnnTarget {
                    ring: (*sr).frnn.address + u64::from((*sr).frnn.off),
                    pos: pr,
                    pad: 0,
                };
                for l in 0..INK2_MTP_LAYERS as usize {
                    let ml = (*mg).layers.as_ptr().add(l);
                    let idx = l * (INK2_MAX_BATCH_ROWS as usize) + r;
                    if (*ml).is_global != 0 {
                        let ga = (*(*sr).global_kv).gpu_addrs.address
                            + u64::from((*(*sr).global_kv).gpu_addrs.off);
                        *kt.add(idx) = MtpKvTarget {
                            k: ga,
                            v: ga,
                            pos: pr,
                            ring_rows: 0,
                        };
                    } else {
                        let sb = (*sr).slide_kv.address + u64::from((*sr).slide_kv.off);
                        *kt.add(idx) = MtpKvTarget {
                            k: sb + mtp_slide_off((*ml).local_slot, 0) as u64,
                            v: sb + mtp_slide_off((*ml).local_slot, 1) as u64,
                            pos: pr,
                            ring_rows: INK2_MTP_SLIDE_RING as u32,
                        };
                    }
                }
            }
        }

        let s0 = *states;
        let pos0 = *pos;
        let use_fp8 = (*mg).use_fp8_kv != 0;
        let store_kernel = if use_fp8 {
            (*mg).k_ctx_kv_store_fp8
        } else {
            (*mg).k_ctx_kv_store
        };

        for l in 0..INK2_MTP_LAYERS as usize {
            let ml = (*mg).layers.as_ptr().add(l);
            let is_global = (*ml).is_global != 0;
            if skip_global != 0 && is_global {
                continue;
            }
            let mut row_off = 0;
            let mut run_rows = rows;
            if batched == 0 && !is_global {
                let keep = INK2_MTP_SLIDE_RING - if is_prefill != 0 { rem_after } else { 0 };
                if keep <= 0 {
                    continue;
                }
                if rows > keep {
                    row_off = rows - keep;
                    run_rows = keep;
                }
            }
            let tap_off = (row_off as usize) * (INK2_DIM as usize) * size_of::<f32>();
            let probs = (*mg).fuse_probs[l];
            let fp = MtpFuseParam {
                w0: probs[0],
                w1: probs[1],
                w2: probs[2],
                w3: probs[3],
                rows: run_rows as u32,
                tap_stride: (*w).cap_rows as u32,
                dim: INK2_DIM as u32,
                pos0: (pos0 + row_off) as u32,
                frnn_ring: 0,
                batched: 0,
                eps: MTP_RMS_EPS,
            };
            gpu_select_kernel(cmd, (*mg).k_fuse_norm);
            gpu_bind_buffer(cmd, 0, &raw const (*w).taps, tap_off);
            gpu_bind_buffer(cmd, 1, &raw const (*ml).dflare_norm, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*w).ctx, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*w).frnn_tgt, 0);
            gpu_copy_bytes(
                cmd,
                4,
                (&raw const fp).cast::<c_void>(),
                size_of::<MtpFuseParam>(),
            );
            gpu_run_kernel(cmd, run_rows as u32, 1, 1, MTP_ROW_THREADS, 1, 1);

            run_linear2(
                cmd,
                [
                    (&raw const (*ml).wk_ctx, &raw const (*w).k_ctx_raw),
                    (&raw const (*ml).wv_ctx, &raw const (*w).v_ctx_raw),
                ],
                &raw const (*w).ctx,
                run_rows,
                is_prefill,
            );

            let (k_dst, v_dst, k_off, v_off, ring_rows, page_shift, k_slice_off, v_slice_off) =
                if is_global {
                    let gkv = (*s0).global_kv;
                    let slice_bytes = (*gkv).layout.slice_bytes;
                    (
                        &raw const (*gkv).gpu_addrs,
                        &raw const (*gkv).gpu_addrs,
                        0usize,
                        0usize,
                        0u32,
                        (*gkv).layout.page_shift,
                        ((INK2_MTP_GLOBAL_SLICE_K as usize) * slice_bytes) as u32,
                        ((INK2_MTP_GLOBAL_SLICE_V as usize) * slice_bytes) as u32,
                    )
                } else {
                    (
                        &raw const (*s0).slide_kv,
                        &raw const (*s0).slide_kv,
                        mtp_slide_off((*ml).local_slot, 0),
                        mtp_slide_off((*ml).local_slot, 1),
                        INK2_MTP_SLIDE_RING as u32,
                        0u32,
                        0u32,
                        0u32,
                    )
                };
            let kv_tgt_off = l * (INK2_MAX_BATCH_ROWS as usize) * size_of::<MtpKvTarget>();
            let kp = MtpCtxKvParam {
                rows: run_rows as u32,
                pos0: (pos0 + row_off) as u32,
                ring_rows,
                batched: batched as u32,
                rope_theta: MTP_ROPE_THETA,
                eps: MTP_RMS_EPS,
                page_shift,
                k_slice_off,
                v_slice_off,
            };
            gpu_select_kernel(cmd, store_kernel);
            gpu_bind_buffer(cmd, 0, &raw const (*w).k_ctx_raw, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*w).v_ctx_raw, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*ml).k_norm_ctx, 0);
            gpu_bind_buffer(cmd, 3, k_dst, k_off);
            gpu_bind_buffer(cmd, 4, v_dst, v_off);
            gpu_bind_buffer(cmd, 5, &raw const (*w).kv_tgt, kv_tgt_off);
            gpu_copy_bytes(
                cmd,
                6,
                (&raw const kp).cast::<c_void>(),
                size_of::<MtpCtxKvParam>(),
            );
            gpu_run_kernel(
                cmd,
                INK2_KV_HEADS as u32,
                run_rows as u32,
                1,
                MTP_HEAD_THREADS,
                1,
                1,
            );
        }

        // Write f_rnn into the rolling ring, skipping rows overwritten before read or snapshot.
        let mut fr_off = 0;
        let mut fr_rows = rows;
        if batched == 0 {
            let keep = INK2_MTP_FRNN_RING - if is_prefill != 0 { rem_after } else { 0 };
            if keep <= 0 {
                return;
            }
            if rows > keep {
                fr_off = rows - keep;
                fr_rows = keep;
            }
        }
        let fr_tap_off = (fr_off as usize) * (INK2_DIM as usize) * size_of::<f32>();
        let mprobs = (*mg).fuse_probs[INK2_MTP_LAYERS as usize];
        let ffp = MtpFuseParam {
            w0: mprobs[0],
            w1: mprobs[1],
            w2: mprobs[2],
            w3: mprobs[3],
            rows: fr_rows as u32,
            tap_stride: (*w).cap_rows as u32,
            dim: INK2_DIM as u32,
            pos0: (pos0 + fr_off) as u32,
            frnn_ring: INK2_MTP_FRNN_RING as u32,
            batched: batched as u32,
            eps: MTP_RMS_EPS,
        };
        gpu_select_kernel(cmd, (*mg).k_fuse_norm);
        gpu_bind_buffer(cmd, 0, &raw const (*w).taps, fr_tap_off);
        gpu_bind_buffer(cmd, 1, &raw const (*mg).markov_dflare_norm, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*s0).frnn, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*w).frnn_tgt, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const ffp).cast::<c_void>(),
            size_of::<MtpFuseParam>(),
        );
        gpu_run_kernel(cmd, fr_rows as u32, 1, 1, MTP_ROW_THREADS, 1, 1);
    }
}

/// Runs the 3-layer DSpark draft block and sequential Markov RNN head after `token`
/// at `pos`, writing `n` draft token IDs into `drafts`.
///
/// # Safety
/// All buffer, state, workspace, and output pointers must refer to valid live objects,
/// `drafts` must be writable for `n` integers, and `sync_fn` must synchronize the GPU.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inkling2_mtp_propose(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    w: *mut Ink2MtpWork,
    ms: *const Ink2MtpState,
    embed_w: *const Buf,
    embed_norm: *const Buf,
    unembed_w: *const Buf,
    token: c_int,
    pos: c_int,
    drafts: *mut c_int,
    n: c_int,
    last_committed: *mut u64,
    sync_fn: unsafe extern "C" fn(),
) {
    let mg = mtp_global();
    // SAFETY: Operates solely through raw pointers across GPU commits and `sync_fn`.
    unsafe {
        let active = (*mg).active_drafts;
        if active == 0 {
            die_msg("Inkling-2-Mini MTP draft head is not active");
        }
        if n < 1 || n > active {
            die_msg(&format!(
                "Inkling-2-Mini MTP propose needs 1 to {active} drafts (got {n})"
            ));
        }
        if pos < 1 {
            die_msg("Inkling-2-Mini MTP propose requires pos >= 1");
        }
        if !(0..INK2_VOCAB_PADDED).contains(&token) {
            die_msg(&format!(
                "Inkling-2-Mini MTP propose got invalid token {token}"
            ));
        }

        inkling2_mtp_ensure_work(gpu, work_slot, w, 1);
        *(*w).tok.ptr.cast::<i32>() = token;

        let mut cmd = gpu_begin(gpu);

        // Build the 8-row block input: normalized anchor embedding + 7 mask rows.
        let bip = MtpBlockInitParam {
            anchor: token as u32,
            dim: INK2_DIM as u32,
            eps: MTP_RMS_EPS,
        };
        gpu_select_kernel(&raw mut cmd, (*mg).k_block_init);
        gpu_bind_buffer(&raw mut cmd, 0, embed_w, 0);
        gpu_bind_buffer(&raw mut cmd, 1, embed_norm, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*mg).mask_embed, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).cur, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const bip).cast::<c_void>(),
            size_of::<MtpBlockInitParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            INK2_MTP_BLOCK_SIZE as u32,
            1,
            1,
            MTP_ROW_THREADS,
            1,
            1,
        );

        let block_dim_floats = (INK2_MTP_BLOCK_SIZE * INK2_DIM) as u32;
        let block_mlp_floats = (INK2_MTP_BLOCK_SIZE * INK2_MTP_INTER) as u32;
        let attend_kernel = if (*mg).use_fp8_kv != 0 {
            (*mg).k_attend_part_fp8_block
        } else {
            (*mg).k_attend_part_block
        };

        for l in 0..INK2_MTP_LAYERS as usize {
            let ml = (*mg).layers.as_ptr().add(l);
            run_rmsnorm(
                &raw mut cmd,
                &raw const (*w).cur,
                &raw const (*ml).input_norm,
                &raw const (*w).xn,
                INK2_MTP_BLOCK_SIZE,
            );
            run_qkv_block(
                &raw mut cmd,
                ml,
                &raw const (*w).xn,
                &raw const (*w).q_raw,
                &raw const (*w).k_raw,
                &raw const (*w).v_raw,
            );

            let qkp = MtpBlockQkParam {
                pos0: pos as u32,
                rope_theta: MTP_ROPE_THETA,
                eps: MTP_RMS_EPS,
            };
            gpu_select_kernel(&raw mut cmd, (*mg).k_block_qk_prep);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).k_raw, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).v_raw, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ml).q_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*ml).k_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const (*w).q_blk, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const (*w).k_blk, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const (*w).v_blk, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                8,
                (&raw const qkp).cast::<c_void>(),
                size_of::<MtpBlockQkParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (INK2_HEADS + INK2_KV_HEADS) as u32,
                INK2_MTP_BLOCK_SIZE as u32,
                1,
                MTP_HEAD_THREADS,
                1,
                1,
            );

            let is_global = (*ml).is_global != 0;
            let (
                k_ctx,
                v_ctx,
                k_off,
                v_off,
                ring_rows,
                window,
                page_shift,
                k_slice_off,
                v_slice_off,
            ) = if is_global {
                let gkv = (*ms).global_kv;
                let slice_bytes = (*gkv).layout.slice_bytes;
                (
                    &raw const (*gkv).gpu_addrs,
                    &raw const (*gkv).gpu_addrs,
                    0usize,
                    0usize,
                    0u32,
                    0u32,
                    (*gkv).layout.page_shift,
                    ((INK2_MTP_GLOBAL_SLICE_K as usize) * slice_bytes) as u32,
                    ((INK2_MTP_GLOBAL_SLICE_V as usize) * slice_bytes) as u32,
                )
            } else {
                (
                    &raw const (*ms).slide_kv,
                    &raw const (*ms).slide_kv,
                    mtp_slide_off((*ml).local_slot, 0),
                    mtp_slide_off((*ml).local_slot, 1),
                    INK2_MTP_SLIDE_RING as u32,
                    INK2_MTP_WINDOW as u32,
                    0u32,
                    0u32,
                    0u32,
                )
            };
            let ctx_len = if window > 0 && pos > window as c_int {
                window as c_int
            } else {
                pos
            };
            let total_k = ctx_len + INK2_MTP_BLOCK_SIZE;
            let nparts = (total_k.max(1) as u32)
                .div_ceil(MTP_PART_TARGET as u32)
                .clamp(1, MTP_MAX_PARTS as u32) as c_int;
            let ap = MtpAttendParam {
                pos0: pos as u32,
                block: INK2_MTP_BLOCK_SIZE as u32,
                ring_rows,
                window,
                nparts: nparts as u32,
                part_stride: MTP_MAX_PARTS as u32,
                page_shift,
                k_slice_off,
                v_slice_off,
            };

            gpu_select_kernel(&raw mut cmd, attend_kernel);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).q_blk, 0);
            gpu_bind_buffer(&raw mut cmd, 1, k_ctx, k_off);
            gpu_bind_buffer(&raw mut cmd, 2, v_ctx, v_off);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).k_blk, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*w).v_blk, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const (*w).part, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                6,
                (&raw const ap).cast::<c_void>(),
                size_of::<MtpAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                MTP_ATTEND_BLOCK_TILES,
                nparts as u32,
                1,
                MTP_ATTEND_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*mg).k_attend_combine);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).part, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).attn_out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const ap).cast::<c_void>(),
                size_of::<MtpAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                INK2_HEADS as u32,
                INK2_MTP_BLOCK_SIZE as u32,
                1,
                MTP_COMBINE_THREADS,
                1,
                1,
            );

            run_linear(
                &raw mut cmd,
                &raw const (*ml).wo.w,
                &raw const (*w).attn_out,
                &raw const (*w).o_out,
                LinearSpec {
                    m: INK2_MTP_BLOCK_SIZE,
                    n: (*ml).wo.n,
                    k: (*ml).wo.k,
                    ldy: (*ml).wo.n,
                    split: 1,
                    is_prefill: 0,
                },
            );
            run_add(
                &raw mut cmd,
                &raw const (*w).cur,
                &raw const (*w).o_out,
                &raw const (*w).cur,
                block_dim_floats,
            );

            run_rmsnorm(
                &raw mut cmd,
                &raw const (*w).cur,
                &raw const (*ml).post_attn_norm,
                &raw const (*w).xn,
                INK2_MTP_BLOCK_SIZE,
            );
            run_linear2(
                &raw mut cmd,
                [
                    (&raw const (*ml).gate_proj, &raw const (*w).gate),
                    (&raw const (*ml).up_proj, &raw const (*w).up),
                ],
                &raw const (*w).xn,
                INK2_MTP_BLOCK_SIZE,
                0,
            );

            gpu_select_kernel(&raw mut cmd, (*mg).k_swiglu);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).gate, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).up, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).h_mlp, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const block_mlp_floats).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                block_mlp_floats.div_ceil(MTP_ELEM_THREADS),
                1,
                1,
                MTP_ELEM_THREADS,
                1,
                1,
            );

            run_linear(
                &raw mut cmd,
                &raw const (*ml).down_proj.w,
                &raw const (*w).h_mlp,
                &raw const (*w).mlp_out,
                LinearSpec {
                    m: INK2_MTP_BLOCK_SIZE,
                    n: (*ml).down_proj.n,
                    k: (*ml).down_proj.k,
                    ldy: (*ml).down_proj.n,
                    split: 1,
                    is_prefill: 0,
                },
            );
            run_add(
                &raw mut cmd,
                &raw const (*w).cur,
                &raw const (*w).mlp_out,
                &raw const (*w).cur,
                block_dim_floats,
            );
        }

        run_rmsnorm(
            &raw mut cmd,
            &raw const (*w).cur,
            &raw const (*mg).final_norm,
            &raw const (*w).h_final,
            INK2_MTP_BLOCK_SIZE,
        );

        let nparts = MTP_UNEMBED_PARTS;
        if n == 1 {
            let up = MtpUnembedParam {
                vocab: INK2_VOCAB as u32,
                k: INK2_DIM as u32,
                cap: MTP_LOGIT_SOFTCAP,
            };
            let mp = MtpMarkovParam {
                step_idx: 1,
                pos0: pos as u32,
                frnn_ring: INK2_MTP_FRNN_RING as u32,
                dim: INK2_DIM as u32,
                rank: INK2_MTP_MARKOV_RANK as u32,
            };

            gpu_select_kernel(&raw mut cmd, (*mg).k_markov_concat);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).rnn_state, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*mg).markov_w1, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).tok, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).h_final, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*ms).frnn, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const (*w).joint, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                6,
                (&raw const mp).cast::<c_void>(),
                size_of::<MtpMarkovParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (INK2_MTP_RNN_IN as u32).div_ceil(MTP_ELEM_THREADS),
                1,
                1,
                MTP_ELEM_THREADS,
                1,
                1,
            );

            run_linear(
                &raw mut cmd,
                &raw const (*mg).rnn_proj.w,
                &raw const (*w).joint,
                &raw const (*w).proj,
                LinearSpec {
                    m: 1,
                    n: (*mg).rnn_proj.n,
                    k: (*mg).rnn_proj.k,
                    ldy: (*mg).rnn_proj.n,
                    split: MTP_RNN_SPLIT_K,
                    is_prefill: 0,
                },
            );

            gpu_select_kernel(&raw mut cmd, (*mg).k_markov_gru);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).proj, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*mg).rnn_bias, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).rnn_state, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).latent, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const mp).cast::<c_void>(),
                size_of::<MtpMarkovParam>(),
            );
            gpu_run_kernel(&raw mut cmd, 1, 1, 1, INK2_MTP_MARKOV_RANK as u32, 1, 1);

            run_linear(
                &raw mut cmd,
                &raw const (*mg).hidden_out.w,
                &raw const (*w).latent,
                &raw const (*w).corr,
                LinearSpec {
                    m: 1,
                    n: (*mg).hidden_out.n,
                    k: (*mg).hidden_out.k,
                    ldy: (*mg).hidden_out.n,
                    split: 1,
                    is_prefill: 0,
                },
            );

            gpu_select_kernel(&raw mut cmd, (*mg).k_markov_add);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).h_final, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).corr, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*mg).hidden_bias, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).h_eff, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const mp).cast::<c_void>(),
                size_of::<MtpMarkovParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (INK2_DIM as u32).div_ceil(MTP_ELEM_THREADS),
                1,
                1,
                MTP_ELEM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*mg).k_unembed_argmax_part);
            gpu_bind_buffer(&raw mut cmd, 0, unembed_w, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).h_eff, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).argmax_parts, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const up).cast::<c_void>(),
                size_of::<MtpUnembedParam>(),
            );
            gpu_run_kernel(&raw mut cmd, nparts, 1, 1, MTP_MV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, (*mg).k_unembed_argmax_final);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).argmax_parts, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).tok, size_of::<i32>());
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const nparts).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(&raw mut cmd, 1, 1, 1, MTP_ROW_THREADS, 1, 1);
        } else {
            let n_dim = [n as u32, INK2_DIM as u32];
            let h_total = (n as u32) * (INK2_DIM as u32);
            gpu_select_kernel(&raw mut cmd, (*mg).k_h_add_bias);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).h_final, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*mg).hidden_bias, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).h_base, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                n_dim.as_ptr().cast::<c_void>(),
                size_of::<[u32; 2]>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                h_total.div_ceil(MTP_ELEM_THREADS),
                1,
                1,
                MTP_ELEM_THREADS,
                1,
                1,
            );

            let bup = MtpBaseUnembedParam {
                m: n as u32,
                vocab: INK2_VOCAB as u32,
                k: INK2_DIM as u32,
                nparts,
            };
            gpu_select_kernel(&raw mut cmd, (*mg).k_base_unembed_part);
            gpu_bind_buffer(&raw mut cmd, 0, unembed_w, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).h_base, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).base_logits, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).base_argmax_parts, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const bup).cast::<c_void>(),
                size_of::<MtpBaseUnembedParam>(),
            );
            gpu_run_kernel(&raw mut cmd, nparts, 1, 1, MTP_MV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, (*mg).k_base_argmax_final);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).base_argmax_parts, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).best_base_id, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const nparts).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(&raw mut cmd, n as u32, 1, 1, MTP_ROW_THREADS, 1, 1);

            let rnn_tgs = (INK2_MTP_RNN_OUT as u32).div_ceil(MTP_RNN_SPLIT_ROWS_PER_TG);
            let mut rp = MtpRnnParam {
                steps: n as u32,
                step_idx: 0,
                pos0: pos as u32,
                frnn_ring: INK2_MTP_FRNN_RING as u32,
                dim: INK2_DIM as u32,
                rank: INK2_MTP_MARKOV_RANK as u32,
                rnn_out: INK2_MTP_RNN_OUT as u32,
                rnn_in: INK2_MTP_RNN_IN as u32,
            };
            gpu_select_kernel(&raw mut cmd, (*mg).k_rnn_static);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*mg).rnn_proj.w, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*mg).rnn_bias, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).h_final, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ms).frnn, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*w).proj_static, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const rp).cast::<c_void>(),
                size_of::<MtpRnnParam>(),
            );
            gpu_run_kernel(&raw mut cmd, rnn_tgs, 1, 1, MTP_MV_THREADS, 1, 1);

            for step in 1..=n {
                rp.step_idx = step as u32;
                gpu_select_kernel(&raw mut cmd, (*mg).k_rnn_dyn);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*mg).rnn_proj.w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).rnn_state, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const (*mg).markov_w1, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).tok, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const (*w).proj_static, 0);
                gpu_bind_buffer(&raw mut cmd, 5, &raw const (*w).proj, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    6,
                    (&raw const rp).cast::<c_void>(),
                    size_of::<MtpRnnParam>(),
                );
                gpu_run_kernel(&raw mut cmd, rnn_tgs, 1, 1, MTP_MV_THREADS, 1, 1);

                let map = MtpMarkovArgmaxParam {
                    step_idx: step as u32,
                    vocab: INK2_VOCAB as u32,
                    rank: INK2_MTP_MARKOV_RANK as u32,
                    cap: MTP_LOGIT_SOFTCAP,
                };
                gpu_select_kernel(&raw mut cmd, (*mg).k_markov_gru_bound);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).proj, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).rnn_state, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const (*w).latent, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).base_logits, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const (*w).best_base_id, 0);
                gpu_bind_buffer(&raw mut cmd, 5, &raw const (*mg).u_markov_unit, 0);
                gpu_bind_buffer(&raw mut cmd, 6, &raw const (*mg).u_markov_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 7, &raw const (*w).step_bound, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    8,
                    (&raw const map).cast::<c_void>(),
                    size_of::<MtpMarkovArgmaxParam>(),
                );
                gpu_run_kernel(&raw mut cmd, 1, 1, 1, INK2_MTP_MARKOV_RANK as u32, 1, 1);

                gpu_select_kernel(&raw mut cmd, (*mg).k_markov_argmax_part);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).base_logits, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*mg).u_markov_unit, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const (*mg).u_markov_norm, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).latent, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const (*w).step_bound, 0);
                gpu_bind_buffer(&raw mut cmd, 5, &raw const (*w).argmax_parts, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    6,
                    (&raw const map).cast::<c_void>(),
                    size_of::<MtpMarkovArgmaxParam>(),
                );
                gpu_run_kernel(&raw mut cmd, nparts, 1, 1, MTP_MV_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, (*mg).k_unembed_argmax_final);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*w).argmax_parts, 0);
                gpu_bind_buffer(
                    &raw mut cmd,
                    1,
                    &raw const (*w).tok,
                    (step as usize) * size_of::<i32>(),
                );
                gpu_copy_bytes(
                    &raw mut cmd,
                    2,
                    (&raw const nparts).cast::<c_void>(),
                    size_of::<u32>(),
                );
                gpu_run_kernel(&raw mut cmd, 1, 1, 1, MTP_ROW_THREADS, 1, 1);
            }
        }

        *last_committed = cmd.number;
        gpu_commit(&raw mut cmd);
        sync_fn();
        ptr::copy_nonoverlapping((*w).tok.ptr.cast::<c_int>().add(1), drafts, n as usize);
    }
}
