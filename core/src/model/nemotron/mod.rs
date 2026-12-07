//! Nemotron-3.5-Transcribe and Nemotron-H 52-layer hybrid language model family.
//!
//! Covers dense backbone and optional multi-token prediction weights, the
//! SSD-backed routed expert store, Mamba-2 and NoPE grouped-query attention
//! states, rolling snapshots, audio perception integration, auxiliary CTC word
//! alignment, and cooperative Metal forward passes.

use core::cmp::Ordering;
use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::AtomicI32;
use std::ffi::CString;
use std::fs;
use std::path::Path;

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds};
use crate::bytes::{LayerCount, ModelBytes};
use crate::engine::expert_store::{
    EXPERT_STORE_PARTS, EXPERT_STORE_PASS_VARIABLES, ExpertLayout, ExpertPlace, ExpertStore,
    ExpertStoreCounts, ExpertStoreHandle, FileSpan, PassVariable as EsPassVariable,
    expert_store_age_and_resize, expert_store_bytes, expert_store_bytes_without_slot,
    expert_store_cancel_read_aheads, expert_store_count_use, expert_store_counts,
    expert_store_credit_near_misses, expert_store_get_buffer, expert_store_hold,
    expert_store_hold_layer, expert_store_layer_is_reachable, expert_store_locate,
    expert_store_mapped_count, expert_store_minimum_bytes, expert_store_new,
    expert_store_pass_minimum_bytes, expert_store_read_ahead, expert_store_release,
    expert_store_release_layer, expert_store_resize_in_prompt, expert_store_resize_when_idle,
    expert_store_set_backbone, expert_store_set_other_passes, expert_store_set_pass_rows,
    expert_store_set_prompt_layer, expert_store_set_request_running, expert_store_slot_bytes,
    expert_store_slot_count, expert_store_slot_limit, expert_store_slot_maximum,
    expert_store_unprotect_read_aheads, expert_store_wait_for_reads,
    expert_store_write_pass_variables,
};
use crate::engine::kv_pages::{
    KvPageLayout, KvPageTable, kv_page_backend_gpu, kv_page_layout_init, kv_page_table_bytes,
    kv_page_table_fork, kv_page_table_fork_delta_bytes, kv_page_table_free, kv_page_table_init,
    kv_page_table_needs_sync, kv_page_table_prepare_write, kv_page_table_reset_writable,
};
use crate::engine::media::Media;
use crate::engine::pass::{
    PASS_WAIT_GPU, Pass, PassVariable, PassWait, pass_current, pass_new, pass_set_variables,
    pass_wait,
};
use crate::engine::safetensors::{
    Tensor as StTensor, TensorIndex, tensor_index_open, tensor_index_open_file, tensor_read_exact,
};
use crate::engine::sampling::Sampler;
use crate::engine::state_growth::StateGrowthPolicy;
use crate::engine::weights::{
    OwnedWeightGroup, WEIGHT_EXP, WeightGroup, weight_group_add_generated, weight_group_add_tensor,
    weight_group_add_vector, weight_group_load, weight_group_required_bytes,
    weight_group_resident_bytes, weight_group_set_resident, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, MetalConcurrentBackend, dispatch_in_scope, gpu_alloc, gpu_begin,
    gpu_bind_buffer, gpu_check_finished, gpu_commit, gpu_commit_residency, gpu_copy_bytes,
    gpu_declare_read, gpu_find_kernel, gpu_free, gpu_has_finished, gpu_mark_to_free,
    gpu_round_up_to_pages, gpu_run_kernel, gpu_select_kernel, gpu_set_resident, gpu_sync,
    gpu_times, gpu_try_alloc_required, gpu_wait_until_finished,
};
use crate::memory::{
    MemoryAdmission, MemoryKind, MemoryRole, MemorySlot, memory_host_alloc,
    memory_host_alloc_required, memory_host_free, memory_pin, memory_set_minimum, memory_slot_init,
    memory_wait_for_minimum,
};
use crate::model::abi::{
    AudioWord, FamilyOptions, MinimaxH3VideoOptions, ModelCounters, ModelOps, ModelSnapshot,
    ModelState, Options, SnapshotPart, StateRegion, VideoVariant,
};
use crate::traits::{
    ConcurrentCommandEncoder, ExpertStoreCell, ModelMemorySummary, StoreBudget, WeightGroupHandle,
};
use crate::video::{AUDIO_MAX_DECODE_SECONDS, audio_decode_pcm_mono};

/// Parallel Expert Perception audio encoder (`perception.safetensors`).
pub mod audio;
/// Auxiliary CTC word-timestamp aligner (`model-ctc-bf16.safetensors`).
pub mod ctc;
/// Shared geometry constants, C-ABI kernel parameter structs, and helpers.
mod params;
/// Typed trait wrappers implementing the core engine model contracts.
mod wrapper;

use audio::{
    NEMO_AUDIO_ASR_DIM, NEMO_AUDIO_SAMPLE_RATE, NemoAudioEncoder, nemo_audio_encode_asr_only,
    nemo_audio_encode_with_asr, nemo_audio_is_loaded, nemo_audio_open, nemo_audio_pin,
    nemo_audio_token_count, nemo_audio_weight_bytes,
};
use ctc::{
    NemoCtcAligner, NemoCtcWord, nemo_ctc_align, nemo_ctc_available, nemo_ctc_is_loaded,
    nemo_ctc_open, nemo_ctc_pin, nemo_ctc_weight_bytes,
};
use params::{
    ArgmaxPair, AttnDecodeParam, AttnLayer, AttnPrefillParam, EMPTY_BUF, EMPTY_COUNTS,
    EMPTY_FILE_SPAN, ExpertRef, Fp8ExpertRef, Fp8Lin, Fp8LinParam, KvTarget, LayerDesc, LayerKind,
    MambaLayer, MambaParam, MambaTarget, MmParam, MoeCombineParam, MoeLayer, MoeParam, MtpEhParam,
    MtpModel, MvParam, MvmParam, NormParam, Nvfp4Lin, Nvfp4LinParam, QkvParam, RouteParam,
    UnembedParam, align_up, bf16_to_f32, c_alloc_zeroed, f32_to_bf16, fnv1a_bytes, get_tensor,
    to_weight_tensor, write_c_error,
};

pub use params::{
    NEMO_ATTN_LAYERS, NEMO_DIM, NEMO_EH_DIM, NEMO_EXPERTS, NEMO_HEAD_DIM, NEMO_HEADS, NEMO_KV_DIM,
    NEMO_KV_HEADS, NEMO_KV_PAGE_TOKENS, NEMO_KV_SLICES_PER_LAYER, NEMO_LAYERS, NEMO_MAMBA_BC,
    NEMO_MAMBA_CONV_DIM, NEMO_MAMBA_CONV_HIST, NEMO_MAMBA_CONV_K, NEMO_MAMBA_GROUPS,
    NEMO_MAMBA_HEAD_DIM, NEMO_MAMBA_HEADS, NEMO_MAMBA_IN_DIM, NEMO_MAMBA_INNER, NEMO_MAMBA_LAYERS,
    NEMO_MAMBA_STATE, NEMO_MAX_BATCH_ROWS, NEMO_MAX_VERIFY, NEMO_MOE_INTER, NEMO_MOE_LAYERS,
    NEMO_MTP_MAX_DRAFTS, NEMO_NVFP4_BLOCK, NEMO_Q_DIM, NEMO_SHARED_INTER, NEMO_TOPK, NEMO_VOCAB,
    NemoMoeTile,
};
pub use wrapper::{
    NemotronModel, NemotronOpenOptions, NemotronSnapshotHandle, NemotronStateHandle,
    NemotronWorkspace,
};

/// RMSNorm variance epsilon matching checkpoint config.
const RMS_EPS: f32 = 1e-5;
/// Multiplicative weight factor applied after top-6 sigmoid routing.
const ROUTE_SCALE: f32 = 2.5;
/// Compensating scale factor applied to raw per-tensor E4M3 FP8 weights.
const FP8_UNDO: f32 = 256.0;

/// Maximum token rows processed per prompt prefill chunk.
pub(super) const PREFILL_CHUNK: usize = 512;
/// Initial page-table capacity in pages for GPU KV page-address growth.
const KV_TABLE_START_PAGES: c_int = 16;
/// Geometric growth factor applied to the GPU KV page-address table.
const KV_TABLE_GROW_FACTOR: c_int = 2;
/// Maximum linear growth increment in pages for the KV page-address table.
const KV_TABLE_MAX_GROW_PAGES: c_int = 64;
/// Capacity rounding alignment in pages for the KV page-address table.
const KV_TABLE_ALIGN_PAGES: c_int = 16;
/// Maximum split-K partitions evaluated during FlashDecoding.
const MAX_DECODE_PARTS: usize = 64;
/// Target key-value positions scanned per FlashDecoding partition.
const DECODE_PART_TARGET: usize = 128;
/// Floats stored per head and partition in FlashDecoding partial reductions.
const DECODE_PART_FLOATS: usize = NEMO_HEAD_DIM + 2;
/// Query tile row padding for tiled causal FlashAttention prefill.
const PREFILL_Q_PAD: usize = 64;
/// Row tile height for BF16 matrix-matrix multiplication.
const MM_TILE_M: usize = 64;
/// Row tile height for 128x64 FP8 and NVFP4 matrix-matrix kernels.
const MM_TILE_M2: usize = 128;
/// Column tile width for tiled matrix-matrix kernels.
const MM_TILE_N: usize = 64;
/// Maximum routed token-expert pairs grouped into one MoE work tile.
const MOE_MM_TILE: usize = 64;
/// Row ceiling using matrix-vector kernels before switching to tiled GEMM.
const MOE_MV_MAX_M: usize = 8;
/// Output rows handled by one threadgroup in MoE matrix-vector kernels.
const MOE_MV_ROWS_PER_TG: u32 = 32;
/// Output rows handled by one threadgroup in dense FP8 matrix-vector kernels.
const FP8_MV_ROWS_PER_TG: u32 = 32;
/// Output rows handled by one threadgroup in dense NVFP4 matrix-vector kernels.
const NV_MV_ROWS_PER_TG: u32 = 16;
/// Fallback sequence length when options omit a positive context limit.
const DEFAULT_CTX: c_int = 16_384;
/// Maximum distinct EOS token IDs recorded from checkpoint configuration.
const MAX_EOS_TOKENS: usize = 8;
/// Default stop token ID for `nemo_speechlm` checkpoints.
const DEFAULT_SPEECH_EOS: c_int = 11;
/// Default stop token ID for text-only `nemotron_h` checkpoints.
const DEFAULT_TEXT_EOS: c_int = 2;
/// Minimum tensor size in bytes to request sector-aligned direct disk reads.
const ALIGN_READ_MIN_BYTES: u64 = 1 << 20;
/// Alignment bitmask enforcing 16-byte safetensors file offsets.
const ALIGN_16_MASK: u64 = 15;
/// Alignment bitmask enforcing 8-byte expert span offsets.
const ALIGN_8_MASK: u64 = 7;
/// Cooperative pass stack size in bytes (4 MiB).
const PASS_STACK_BYTES: usize = 4 << 20;
/// Fixed buffer capacity in bytes for the checkpoint directory path.
const PATH_CAP: usize = 1024;
/// Temporary error message buffer capacity for audio encoding.
const AUDIO_ERR_CAP: usize = 256;
/// Number of Nemotron-owned variables swapped on each cooperative pass switch.
const OWN_PASS_VARS: usize = 6;
/// Serialized state region and snapshot format version.
const STATE_VERSION: c_int = 1;

/// Threadgroup width for embedding, RMSNorm, gated norm, and final argmax kernels.
const ROW_THREADS: u32 = 256;
/// Threadgroup width for dense FP8 matrix-vector and unembed stage-1 kernels.
const FP8_MV_THREADS: u32 = 256;
/// Threadgroup width for dense NVFP4 matrix-vector kernels.
const NV_MV_THREADS: u32 = 128;
/// Threadgroup width for tiled matrix-matrix kernels.
const MM_THREADS: u32 = 128;
/// Threadgroup width for Mamba-2 causal depthwise convolution kernels.
const CONV_THREADS: u32 = 256;
/// Threadgroup width for Mamba-2 selective state-space scan kernels.
const SSM_THREADS: u32 = 128;
/// Head elements processed per threadgroup in Mamba-2 SSM kernels.
const SSM_P_PER_TG: u32 = 4;
/// Combined query, key, and value head slots stored by the QKV store kernel.
const QKV_SLOTS: u32 = (NEMO_HEADS + 2 * NEMO_KV_HEADS) as u32;
/// Threadgroup width for QKV and KV-only store kernels.
const QKV_THREADS: u32 = NEMO_HEAD_DIM as u32;
/// Threadgroup width for tiled causal attention prefill.
const PREFILL_THREADS: u32 = 128;
/// Threadgroup width for split-K FlashDecoding stage-1 partition kernels.
const DECODE_PART_THREADS: u32 = 512;
/// Threadgroup width for FlashDecoding combine and MoE BF16 gather kernels.
const DECODE_COMBINE_THREADS: u32 = 32;
/// Threadgroup width for top-k routing and GPU tile-grouping kernels.
const ROUTE_THREADS: u32 = 128;
/// Threadgroup width for grouped MoE matrix-vector kernels.
const MOE_MV_THREADS: u32 = 256;
/// Threadgroup width for MoE weighted reduction and residual addition.
const MOE_COMBINE_THREADS: u32 = 64;
/// Threadgroup width for BF16 activation packing kernels.
const PACK_THREADS: u32 = 64;
/// Element width of a `float4` SIMD vector load/store.
const VEC4_WIDTH: usize = 4;
/// Threadgroup width for shared BF16 matrix-vector kernels.
const BF16_MV_THREADS: u32 = 256;
/// Output rows accumulated per simdgroup in BF16 matrix-vector kernels.
const BF16_MV_ROWS_PER_SG: u32 = 4;
/// Simdgroups per threadgroup in BF16 matrix-vector kernels.
const BF16_MV_SGS: u32 = 8;
/// Narrow-output threshold triggering split-K on BF16 matrix-vector kernels.
const BF16_MV_SPLIT_SMALL_N: usize = 256;
/// Minimum inner dimension enabling split-K on narrow BF16 projections.
const BF16_MV_SPLIT_MIN_K: usize = 2048;
/// Split-K reduction factor applied to narrow wide-K BF16 projections.
const BF16_MV_SPLIT_FACTOR: u32 = 4;
/// Linear activation selector disabling nonlinearity.
const ACT_NONE: u32 = 0;
/// Linear activation selector enabling squared ReLU.
const ACT_RELU2: u32 = 1;
/// Sentinel KV target position skipping write for rows at position zero.
const KV_SKIP_POS: u32 = 0xFFFF_FFFF;
/// Vocabulary rows scanned per threadgroup in fused unembed argmax stage 1.
const UNEMBED_ROWS_PER_TG: u32 = 32;
/// Total stage-1 partial reduction outputs covering the vocabulary.
const UNEMBED_PARTS: usize = NEMO_VOCAB.div_ceil(UNEMBED_ROWS_PER_TG as usize);

/// Number of file spans stored per routed NVFP4 expert (`w_up, s_up, w_dn, s_dn`).
const EXPERT_PARTS: usize = 4;
/// Number of packed 4-bit NVFP4 weights stored inside each byte.
const NVFP4_VALUES_PER_BYTE: usize = 2;
/// Unselected top near-miss experts credited per decoded row.
const NEAR_MISSES: usize = NEMO_TOPK;
/// Minimum prompt chunk rows triggering whole-layer read-ahead of routed experts.
const PREFILL_BULK_ROWS: usize = 64;
/// Maximum decode batch rows tracked in the route-history table.
const ROUTE_DECODE_CAP: usize = NEMO_MAX_BATCH_ROWS;
/// Route source code for an expert found resident from prior demand.
const ROUTE_SOURCE_MEMORY: u8 = 0;
/// Route source code for an expert satisfied by a completed read-ahead.
const ROUTE_SOURCE_AHEAD: u8 = 1;
/// Route source code for an expert whose read-ahead was still in flight.
const ROUTE_SOURCE_LATE: u8 = 2;
/// Route source code for an expert fetched on demand from disk.
const ROUTE_SOURCE_SSD: u8 = 4;
/// In-flight read-ahead multiplier covering two layers of routed experts.
const BULK_PREFETCH_INFLIGHT: c_int = (2 * NEMO_EXPERTS) as c_int;

/// Byte length of one BF16 key or value head row.
const KV_HEAD_ROW_BYTES: usize = NEMO_HEAD_DIM * size_of::<u16>();
/// Byte length of one Mamba-2 layer's causal convolution history state.
const CONV_LAYER_BYTES: usize = NEMO_MAMBA_CONV_HIST * NEMO_MAMBA_CONV_DIM * size_of::<f32>();
/// Total byte length of Mamba-2 convolution histories across all 23 layers.
const CONV_TOTAL_BYTES: usize = NEMO_MAMBA_LAYERS * CONV_LAYER_BYTES;
/// Byte length of one Mamba-2 layer's FP32 selective SSM state.
const SSM_LAYER_BYTES: usize =
    NEMO_MAMBA_HEADS * NEMO_MAMBA_HEAD_DIM * NEMO_MAMBA_STATE * size_of::<f32>();
/// Total byte length of Mamba-2 SSM states across all 23 layers.
const SSM_TOTAL_BYTES: usize = NEMO_MAMBA_LAYERS * SSM_LAYER_BYTES;
/// Rolling snapshot payload size in bytes without MTP drafting.
const SNAP_ROLLING_BYTES: usize = CONV_TOTAL_BYTES + SSM_TOTAL_BYTES;
/// Byte length of one saved post-norm hidden state vector.
const LAST_HIDDEN_BYTES: usize = NEMO_DIM * size_of::<f32>();
/// Rolling snapshot payload size in bytes with MTP drafting active.
const SNAP_MTP_ROLLING_BYTES: usize = SNAP_ROLLING_BYTES + LAST_HIDDEN_BYTES;
/// Byte length of one full vocabulary FP32 logit row.
const LOGITS_BYTES: usize = NEMO_VOCAB * size_of::<f32>();

/// Maximum entries held in the host LRU cache of BF16 ASR encoder states.
const ASR_CACHE_SLOTS: usize = 4;
/// Maximum total bytes retained across all cached BF16 ASR encoder entries (128 MiB).
const ASR_CACHE_MAX_BYTES: usize = 128 << 20;

/// Logits output selector skipping the unembed projection.
const LOGITS_NONE: c_int = 0;
/// Logits output selector projecting only the last active token row.
const LOGITS_LAST: c_int = 1;
/// Logits output selector projecting every active token row.
const LOGITS_ALL: c_int = 2;

/// Number of `Buf` descriptors held in pass-local resizable workspace (excluding logits).
const WORK_RESIZABLE_BUF_COUNT: usize = 40;

/// Sync wrapper for the null-terminated list of supported checkpoint `model_type` strings.
#[repr(transparent)]
struct ModelTypeList([*const c_char; 3]);

// SAFETY: Holds only immutable pointers to static NUL-terminated string literals and null.
unsafe impl Sync for ModelTypeList {}

/// Supported `config.json` `model_type` values served by the Nemotron family.
static NEMO_MODEL_TYPES: ModelTypeList = ModelTypeList([
    c"nemo_speechlm".as_ptr(),
    c"nemotron_h".as_ptr(),
    ptr::null(),
]);

/// Parameter block passed to the weight-fill callback for 128 per-expert `weight_scale_2` scalars.
#[repr(C)]
#[derive(Clone, Copy)]
struct Scale2FillParam {
    /// Safetensors descriptors for all 128 scalar `weight_scale_2` tensors.
    t: [StTensor; NEMO_EXPERTS],
}

/// Routed experts of one MoE layer held by the active pass until GPU completion.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeldExperts {
    /// MoE layer index in `0..23`.
    layer: c_int,
    /// Number of valid expert IDs in `experts`.
    n: c_int,
    /// Held expert indices within `layer`.
    experts: [c_int; NEMO_EXPERTS],
}

impl HeldExperts {
    /// Empty hold record suitable for static initialization.
    const EMPTY: Self = Self {
        layer: 0,
        n: 0,
        experts: [0; NEMO_EXPERTS],
    };
}

/// Per-sequence hybrid KV and Mamba-2 recurrent state.
#[repr(C)]
struct NemoState {
    /// Sequence position matching the live Mamba convolution and SSM states.
    pos: c_int,
    /// Paged copy-on-write BF16 KV cache for 6 backbone layers plus optional MTP layer 0.
    kv: KvPageTable,
    /// Rolling FP32 Mamba-2 causal convolution history `[23, 3, 6144]`.
    conv_state: Buf,
    /// Rolling FP32 Mamba-2 selective SSM state `[23, 64, 64, 128]`.
    ssm_state: Buf,
    /// Saved post-norm backbone hidden state `[2688]` at `pos - 1` when drafting.
    last_hidden: Buf,
}

/// Snapshot of rolling Mamba-2 state at one position, plus optional logits.
#[repr(C)]
struct NemoSnapshot {
    /// Sequence position captured by this snapshot.
    pos: c_int,
    /// Accounted host buffer storing `conv_state`, `ssm_state`, and optional `last_hidden`.
    rows: *mut u8,
    /// Optional accounted host buffer storing vocabulary logits `[131072]`.
    logits: *mut f32,
}

/// Pass-local scratch GPU buffers resized for prefill chunks or decode batches.
#[repr(C)]
#[derive(Clone, Copy)]
struct NemoWork {
    /// Current allocated token row capacity.
    cap_rows: usize,
    /// Head-major padded query stride in tokens.
    q_stride: usize,
    /// Allocated row capacity of `logits`.
    logits_rows: usize,
    /// Input token IDs `[cap_rows]`.
    ids: Buf,
    /// Residual hidden stream `[cap_rows, 2688]`.
    cur: Buf,
    /// Normalized hidden stream `[cap_rows, 2688]`.
    normed: Buf,
    /// Pre-packed BF16 activations padded to `MM_TILE_M2` rows.
    x_pack: Buf,
    /// Mamba-2 fused input projection output `[cap_rows, 10304]`.
    mamba_zxbcdt: Buf,
    /// Mamba-2 causal convolution output `[cap_rows, 6144]`.
    mamba_xbc: Buf,
    /// Mamba-2 selective SSM output `[cap_rows, 4096]`.
    mamba_y: Buf,
    /// Mamba-2 gated group RMSNorm output `[cap_rows, 4096]`.
    mamba_normed: Buf,
    /// Attention raw query projection `[cap_rows, 4096]`.
    q_raw: Buf,
    /// Attention raw key projection `[cap_rows, 256]`.
    k_raw: Buf,
    /// Attention raw value projection `[cap_rows, 256]`.
    v_raw: Buf,
    /// Head-major BF16 queries `[32, q_stride, 128]`.
    q_hm: Buf,
    /// Split-K FlashDecoding partial reductions.
    attn_part: Buf,
    /// Attention combined output `[cap_rows, 4096]`.
    attn_out: Buf,
    /// Shared expert squared-ReLU intermediate `[cap_rows, 3712]`.
    shared_h: Buf,
    /// Shared expert projected output `[cap_rows, 2688]`.
    shared_out: Buf,
    /// Router logits `[cap_rows, 128]`.
    route_logits: Buf,
    /// Selected top-k expert indices.
    route_ids: Buf,
    /// Selected top-k routing weights.
    route_w: Buf,
    /// Grouped per-pair source token indices.
    ptok: Buf,
    /// Grouped per-pair routing weights.
    pw: Buf,
    /// Inverse map from `(token, slot)` index to grouped pair index.
    tp: Buf,
    /// Grouped expert work tiles.
    tiles: Buf,
    /// Streaming per-layer routed expert address table `[128]`.
    expert_table: Buf,
    /// Gathered BF16 inputs for tiled MoE GEMM.
    x_bf16: Buf,
    /// BF16 squared-ReLU MoE intermediates.
    h_bf16: Buf,
    /// FP32 per-pair MoE down-projection outputs.
    y_pair: Buf,
    /// Per-state Mamba-2 GPU pointer table for batched decode.
    mamba_tgt: Buf,
    /// Per-state KV cache GPU pointer table for batched decode.
    kv_tgt: Buf,
    /// Pre-verify backup of Mamba-2 convolution state.
    verify_conv: Buf,
    /// Pre-verify backup of Mamba-2 SSM state.
    verify_ssm: Buf,
    /// Saved FP32 Mamba-2 input projections for exact partial-accept rewind.
    verify_zxbcdt: Buf,
    /// Saved post-norm backbone hidden states for MTP commit sync.
    verify_hidden: Buf,
    /// Saved input embeddings `[cap_rows, 2688]` for MTP KV sync.
    mtp_emb: Buf,
    /// Post-norm hidden states `[cap_rows, 2688]` for MTP execution.
    mtp_h: Buf,
    /// Concatenated normalized embedding and hidden vector `[cap_rows, 5376]`.
    mtp_eh: Buf,
    /// Batched prior hidden states `[8, 2688]` for multi-state MTP KV sync.
    mtp_h_prev: Buf,
    /// Batched MTP layer-0 KV target descriptors `[8]`.
    mtp_kv_tgt: Buf,
    /// Base and drafted token IDs `[9]` for on-GPU MTP speculation.
    mtp_tok: Buf,
    /// Stage-1 partial unembed argmax pairs `[UNEMBED_PARTS]`.
    mtp_argmax: Buf,
    /// Allocated row capacity of `verify_zxbcdt` and `verify_hidden`.
    verify_cap: usize,
    /// Active token count from the pending verify call.
    verify_count: usize,
    /// Starting sequence position of the pending verify call.
    verify_pos: c_int,
    /// Sequence state awaiting commit after a verify pass.
    verify_state: *mut NemoState,
    /// Output vocabulary logits `[logits_rows, 131072]`.
    logits: Buf,
}

impl NemoWork {
    /// Zeroed workspace descriptor suitable for static initialization and reset.
    const EMPTY: Self = Self {
        cap_rows: 0,
        q_stride: 0,
        logits_rows: 0,
        ids: EMPTY_BUF,
        cur: EMPTY_BUF,
        normed: EMPTY_BUF,
        x_pack: EMPTY_BUF,
        mamba_zxbcdt: EMPTY_BUF,
        mamba_xbc: EMPTY_BUF,
        mamba_y: EMPTY_BUF,
        mamba_normed: EMPTY_BUF,
        q_raw: EMPTY_BUF,
        k_raw: EMPTY_BUF,
        v_raw: EMPTY_BUF,
        q_hm: EMPTY_BUF,
        attn_part: EMPTY_BUF,
        attn_out: EMPTY_BUF,
        shared_h: EMPTY_BUF,
        shared_out: EMPTY_BUF,
        route_logits: EMPTY_BUF,
        route_ids: EMPTY_BUF,
        route_w: EMPTY_BUF,
        ptok: EMPTY_BUF,
        pw: EMPTY_BUF,
        tp: EMPTY_BUF,
        tiles: EMPTY_BUF,
        expert_table: EMPTY_BUF,
        x_bf16: EMPTY_BUF,
        h_bf16: EMPTY_BUF,
        y_pair: EMPTY_BUF,
        mamba_tgt: EMPTY_BUF,
        kv_tgt: EMPTY_BUF,
        verify_conv: EMPTY_BUF,
        verify_ssm: EMPTY_BUF,
        verify_zxbcdt: EMPTY_BUF,
        verify_hidden: EMPTY_BUF,
        mtp_emb: EMPTY_BUF,
        mtp_h: EMPTY_BUF,
        mtp_eh: EMPTY_BUF,
        mtp_h_prev: EMPTY_BUF,
        mtp_kv_tgt: EMPTY_BUF,
        mtp_tok: EMPTY_BUF,
        mtp_argmax: EMPTY_BUF,
        verify_cap: 0,
        verify_count: 0,
        verify_pos: 0,
        verify_state: ptr::null_mut(),
        logits: EMPTY_BUF,
    };
}

/// One entry in the bounded host LRU cache of pre-fusion BF16 ASR encoder states.
#[derive(Clone, Copy)]
struct AsrCacheEntry {
    /// FNV-1a 64-bit hash of the encoded audio input bytes.
    hash: u64,
    /// Byte length of the encoded audio input, or `0` when omitted.
    source_len: usize,
    /// Decoded 16 kHz mono PCM sample count for duration calculation.
    pcm_samples: c_int,
    /// Number of 80 ms ASR encoder frames stored in `asr_bf16`.
    ntokens: c_int,
    /// C-heap buffer storing BF16 ASR states `[ntokens, 1280]`.
    asr_bf16: *mut u16,
    /// Monotonic touch stamp for LRU eviction.
    stamp: u64,
}

impl AsrCacheEntry {
    /// Empty cache entry suitable for static array initialization.
    const EMPTY: Self = Self {
        hash: 0,
        source_len: 0,
        pcm_samples: 0,
        ntokens: 0,
        asr_bf16: ptr::null_mut(),
        stamp: 0,
    };
}

/// Compiled Metal compute pipeline handles for the Nemotron backbone and MTP head.
#[derive(Clone, Copy)]
struct NemoKernels {
    /// Single-row BF16 matrix-vector kernel.
    mv_bf16: c_int,
    /// Small-batch BF16 matrix-vector kernel.
    mvm_bf16: c_int,
    /// Tiled BF16 matrix-matrix kernel.
    mm_bf16: c_int,
    /// Token embedding lookup kernel skipping negative placeholders.
    embed: c_int,
    /// RMSNorm kernel.
    rmsnorm: c_int,
    /// FP32-to-BF16 activation packing kernel padded to 128 rows.
    pack_bf16: c_int,
    /// Dense FP8 matrix-vector kernel.
    fp8_mv: c_int,
    /// Dense FP8 matrix-matrix kernel.
    fp8_mm: c_int,
    /// Dense NVFP4 matrix-vector kernel.
    nvfp4_mv: c_int,
    /// Dense NVFP4 matrix-matrix kernel.
    nvfp4_mm: c_int,
    /// Mamba-2 causal conv1d prefill kernel.
    mamba_conv_prefill: c_int,
    /// Mamba-2 causal conv1d history save kernel.
    mamba_conv_save: c_int,
    /// Mamba-2 batched multi-state conv1d decode kernel.
    mamba_conv_decode: c_int,
    /// Mamba-2 selective SSM prefill scan kernel.
    mamba_ssm_prefill: c_int,
    /// Mamba-2 batched multi-state selective SSM decode kernel.
    mamba_ssm_decode: c_int,
    /// Mamba-2 gated group RMSNorm kernel.
    mamba_norm_gated: c_int,
    /// Head-major query transpose and paged KV store kernel.
    qkv_store: c_int,
    /// Paged KV-only store kernel for MTP cache sync.
    kv_store: c_int,
    /// Tiled causal FlashAttention prefill kernel.
    attend_prefill: c_int,
    /// Split-K FlashDecoding stage-1 partition kernel.
    attend_part: c_int,
    /// Split-K FlashDecoding stage-2 combine kernel.
    attend_combine: c_int,
    /// Sigmoid-with-bias top-k router kernel.
    route_topk: c_int,
    /// On-GPU routed expert pair grouping kernel.
    moe_group: c_int,
    /// BF16 activation gather kernel for tiled MoE GEMM.
    moe_gather_bf16: c_int,
    /// Grouped NVFP4 MoE up-projection matrix-vector kernel.
    moe_up_mv: c_int,
    /// Grouped NVFP4 MoE down-projection matrix-vector kernel.
    moe_dn_mv: c_int,
    /// Grouped NVFP4 MoE up-projection matrix-matrix kernel.
    moe_up_mm: c_int,
    /// Grouped NVFP4 MoE down-projection matrix-matrix kernel.
    moe_dn_mm: c_int,
    /// Weighted MoE pair reduction plus shared and residual add kernel.
    moe_combine_add: c_int,
    /// MTP normalized embedding and hidden concatenation kernel.
    mtp_eh_cat: c_int,
    /// MTP grouped FP8 MoE up-projection matrix-vector kernel.
    moe_fp8_up_mv: c_int,
    /// MTP grouped FP8 MoE down-projection matrix-vector kernel.
    moe_fp8_dn_mv: c_int,
    /// Fused BF16 unembed and stage-1 argmax kernel.
    unembed_argmax_part: c_int,
    /// Stage-2 first-maximum vocabulary argmax kernel.
    unembed_argmax_final: c_int,
}

impl NemoKernels {
    /// Zeroed kernel handle table prior to pipeline lookup.
    const EMPTY: Self = Self {
        mv_bf16: 0,
        mvm_bf16: 0,
        mm_bf16: 0,
        embed: 0,
        rmsnorm: 0,
        pack_bf16: 0,
        fp8_mv: 0,
        fp8_mm: 0,
        nvfp4_mv: 0,
        nvfp4_mm: 0,
        mamba_conv_prefill: 0,
        mamba_conv_save: 0,
        mamba_conv_decode: 0,
        mamba_ssm_prefill: 0,
        mamba_ssm_decode: 0,
        mamba_norm_gated: 0,
        qkv_store: 0,
        kv_store: 0,
        attend_prefill: 0,
        attend_part: 0,
        attend_combine: 0,
        route_topk: 0,
        moe_group: 0,
        moe_gather_bf16: 0,
        moe_up_mv: 0,
        moe_dn_mv: 0,
        moe_up_mm: 0,
        moe_dn_mm: 0,
        moe_combine_add: 0,
        mtp_eh_cat: 0,
        moe_fp8_up_mv: 0,
        moe_fp8_dn_mv: 0,
        unembed_argmax_part: 0,
        unembed_argmax_final: 0,
    };
}

/// Zero-initialized default `Options` for static storage.
const EMPTY_OPTIONS: Options = Options {
    ctx: 0,
    dump_fd: 0,
    routes_fd: 0,
    draft: 0,
    lookup: 0,
    quiet: 0,
    family: FamilyOptions {
        minimax_h3_video: MinimaxH3VideoOptions {
            text_encoder: ptr::null(),
            dit: ptr::null(),
            vae: ptr::null(),
            audio_vae: ptr::null(),
            lora: ptr::null(),
            lora_strength: 0.0,
            default_steps: 0,
            shift_video: 0.0,
            shift_audio: 0.0,
            variant: VideoVariant::Fl2va,
        },
    },
};

/// Active Metal command buffer, serial for small batches and concurrent above `MOE_MV_MAX_M`.
enum NemoCmd {
    /// Committed or transiently moved-out command buffer slot.
    Empty,
    /// In-queue serial Metal command buffer.
    Serial(GpuCommandBuffer),
    /// In-queue concurrent Metal command buffer wrapped for balanced parallel scopes.
    Concurrent(MetalConcurrentBackend),
}

impl NemoCmd {
    /// Opens a concurrent command buffer when `rows > MOE_MV_MAX_M`, else a serial buffer.
    ///
    /// # Safety
    /// `gpu` must point to a live `Gpu`.
    unsafe fn begin(gpu: *mut Gpu, rows: usize) -> Self {
        // SAFETY: Caller guarantees `gpu` is live.
        unsafe {
            if rows > MOE_MV_MAX_M {
                Self::Concurrent(MetalConcurrentBackend::begin(gpu).into_inner())
            } else {
                Self::Serial(gpu_begin(gpu))
            }
        }
    }

    /// Opens an in-queue serial command buffer unconditionally.
    ///
    /// # Safety
    /// `gpu` must point to a live `Gpu`.
    unsafe fn begin_serial(gpu: *mut Gpu) -> Self {
        // SAFETY: Caller guarantees `gpu` is live.
        unsafe { Self::Serial(gpu_begin(gpu)) }
    }

    /// Returns the raw mutable command buffer pointer for sequential kernel encoding.
    fn raw_mut(&mut self) -> *mut GpuCommandBuffer {
        match self {
            Self::Serial(cmd) => &raw mut *cmd,
            Self::Concurrent(backend) => backend.raw_mut(),
            Self::Empty => die_msg("nemotron: dispatch on empty command buffer"),
        }
    }

    /// Runs `body` inside a balanced `ConcurrentCommandEncoder::parallel` scope when concurrent.
    fn parallel(&mut self, body: impl FnOnce(*mut GpuCommandBuffer)) {
        match core::mem::replace(self, Self::Empty) {
            Self::Serial(mut cmd) => {
                body(&raw mut cmd);
                *self = Self::Serial(cmd);
            }
            Self::Concurrent(backend) => {
                let mut enc = ConcurrentCommandEncoder::new(backend);
                enc.parallel(|scope| dispatch_in_scope(scope, body));
                *self = Self::Concurrent(enc.into_inner());
            }
            Self::Empty => die_msg("nemotron: parallel dispatch on empty command buffer"),
        }
    }

    /// Commits the active command buffer and records its completion sequence in `LAST_COMMITTED`.
    ///
    /// # Safety
    /// Must run on the engine thread owning the active cooperative pass variables.
    unsafe fn commit_now(&mut self) {
        // SAFETY: Commits an uncommitted command buffer and updates pass-local `LAST_COMMITTED`.
        unsafe {
            match core::mem::replace(self, Self::Empty) {
                Self::Serial(mut cmd) => {
                    LAST_COMMITTED = cmd.number;
                    gpu_commit(&raw mut cmd);
                }
                Self::Concurrent(mut backend) => {
                    LAST_COMMITTED = (*backend.raw_mut()).number;
                    backend.commit();
                }
                Self::Empty => {}
            }
        }
    }
}

/// Matrix dimensions `(m, n, k)` for one BF16 linear projection dispatch.
#[derive(Clone, Copy)]
struct LinearShape {
    /// Active input token rows.
    m: usize,
    /// Output width in elements.
    n: usize,
    /// Inner reduction width in elements.
    k: usize,
}

/// Dispatch options for one per-tensor FP8 linear projection.
#[derive(Clone, Copy)]
struct Fp8Call {
    /// Optional residual buffer added to the output, or null.
    res: *const Buf,
    /// Output buffer receiving projected rows.
    y: *const Buf,
    /// Byte offset inside `y`.
    y_off: usize,
    /// Active token rows.
    m: usize,
    /// Activation selector (`ACT_NONE` or `ACT_RELU2`).
    act: u32,
    /// Whether `WORK.x_pack` already holds packed BF16 input activations.
    prepacked: bool,
}

/// Dispatch options for one dense NVFP4 linear projection.
#[derive(Clone, Copy)]
struct Nvfp4Call {
    /// Optional residual buffer added to the output, or null.
    res: *const Buf,
    /// Output buffer receiving projected rows.
    y: *const Buf,
    /// Active token rows.
    m: usize,
    /// Activation selector (`ACT_NONE` or `ACT_RELU2`).
    act: u32,
    /// Whether `WORK.x_pack` already holds packed BF16 input activations.
    prepacked: bool,
}

/// Inputs for updating MTP layer-0 key and value cache slices without running Q/O or MoE.
#[derive(Clone, Copy)]
struct MtpKvSync {
    /// Buffer holding input token embeddings.
    emb: *const Buf,
    /// Byte offset inside `emb`.
    emb_off: usize,
    /// Prior hidden state buffer used for row 0 when `use_h0` is true.
    h0: *const Buf,
    /// Sequential hidden states buffer for remaining rows.
    h_seq: *const Buf,
    /// Selects `h0` for row 0 when true.
    use_h0: bool,
    /// Number of token rows to write into the MTP KV cache.
    rows: usize,
    /// Starting KV position for row 0 in single-state mode.
    kv_pos0: usize,
    /// Sequence state owning the paged KV cache.
    state: *const NemoState,
    /// Whether executing batched multi-state decode.
    batched: bool,
}

/// Inputs governing one full 52-layer Nemotron-H forward pass.
#[derive(Clone, Copy)]
struct ForwardArgs {
    /// Active sequence state pointers (`rows` entries when `batched`, else 1).
    states: *const *mut NemoState,
    /// Input token IDs (`rows` entries; negative IDs index registered audio media).
    tokens: *const c_int,
    /// Token positions (`rows` entries when `batched`, else 1 starting position).
    pos: *const c_int,
    /// Number of active token rows.
    rows: usize,
    /// Whether rows belong to distinct sequences.
    batched: bool,
    /// Whether executing a prompt prefill chunk.
    is_prefill: bool,
    /// Logit projection mode (`LOGITS_NONE`, `LOGITS_LAST`, or `LOGITS_ALL`).
    logits_mode: c_int,
    /// Captures Mamba-2 `zxbcdt` inputs and post-norm hidden states for partial accept.
    capture_verify: bool,
    /// Optional cooperative preemption wait polled between MoE layers during prefill.
    wait: *const PassWait,
}

// ---- Model-global state (one loaded Nemotron model per process) ----

/// Active Metal GPU device handle.
static mut GPU: *mut Gpu = ptr::null_mut();
/// Model workspace accounting slot supplied at open/load.
static mut WORK_SLOT: *mut MemorySlot = ptr::null_mut();
/// Automatic accounting slot tracking sequence states and snapshots.
static mut STATE_SLOT: MemorySlot = MemorySlot {
    next: ptr::null_mut(),
    account: ptr::null_mut(),
    kind: MemoryKind::Model,
    role: MemoryRole::Workspace,
    dependency: ptr::null_mut(),
    children: ptr::null_mut(),
    sibling: ptr::null_mut(),
    name: ptr::null(),
    bytes: 0,
    payload: 0,
    pins: 0,
    touched: 0.0,
    automatic: 0,
    ready: AtomicI32::new(0),
    can_evict: None,
    evict: None,
    context: ptr::null_mut(),
};
/// Whether `STATE_SLOT` has been registered with the memory controller.
static mut STATE_SLOT_READY: bool = false;
/// NUL-terminated checkpoint directory path saved at open/load.
static mut MODEL_DIR: [c_char; PATH_CAP] = [0; PATH_CAP];
/// Active runtime execution options.
static mut OPT: Options = EMPTY_OPTIONS;
/// Whether `config.json` selects the multimodal `nemo_speechlm` architecture.
static mut HAS_AUDIO: bool = false;
/// Active MTP draft proposals per pass (`0..=8`).
static mut ACTIVE_DRAFTS: c_int = 0;
/// Stop token IDs parsed from `config.json` (or architecture default).
static mut EOS_TOKENS: [c_int; MAX_EOS_TOKENS] = [0; MAX_EOS_TOKENS];
/// Number of valid entries in `EOS_TOKENS`.
static mut N_EOS_TOKENS: usize = 0;

/// Open safetensors index for the main backbone checkpoint.
static mut CHECKPOINT: *mut TensorIndex = ptr::null_mut();
/// Open safetensors index for optional `model-mtp-fp8.safetensors`.
static mut MTP_CHECKPOINT: *mut TensorIndex = ptr::null_mut();
/// Typed dense weight-group handle when not borrowed by a `NemotronModel`.
static mut TEXT_WEIGHTS_HANDLE: Option<WeightGroupHandle<OwnedWeightGroup>> = None;
/// Raw dense weight-group pointer mirrored from `TEXT_WEIGHTS_HANDLE`.
static mut TEXT_WEIGHTS_RAW: *mut WeightGroup = ptr::null_mut();
/// Typestate routed expert-store cell when not borrowed by a `NemotronModel`.
static mut EXPERT_STORE_CELL: Option<ExpertStoreCell<ExpertStoreHandle>> = None;
/// Raw routed expert-store pointer mirrored from `EXPERT_STORE_CELL`.
static mut EXPERT_STORE_RAW: *mut ExpertStore = ptr::null_mut();
/// Lazily opened audio perception encoder handle.
static mut AUDIO_ENC: *mut NemoAudioEncoder = ptr::null_mut();
/// Lazily opened auxiliary CTC word-timestamp aligner handle.
static mut CTC_ALIGNER: *mut NemoCtcAligner = ptr::null_mut();

/// Bounded host LRU cache of recent BF16 ASR encoder states.
static mut ASR_CACHE: [AsrCacheEntry; ASR_CACHE_SLOTS] = [AsrCacheEntry::EMPTY; ASR_CACHE_SLOTS];
/// Monotonic counter ordering LRU touches in `ASR_CACHE`.
static mut ASR_CACHE_CLOCK: u64 = 0;
/// Total heap bytes currently held across `ASR_CACHE`.
static mut ASR_CACHE_BYTES: usize = 0;

/// Input embedding matrix `[131072, 2688]` in BF16.
static mut EMBED_W: Buf = EMPTY_BUF;
/// Final backbone RMSNorm weights `[2688]` in FP32.
static mut FINAL_NORM_W: Buf = EMPTY_BUF;
/// Output unembed matrix `[131072, 2688]` in BF16.
static mut LM_HEAD_W: Buf = EMPTY_BUF;
/// Schedule descriptors for all 52 hybrid backbone layers.
static mut LAYER_DESC: [LayerDesc; NEMO_LAYERS] = [LayerDesc::EMPTY; NEMO_LAYERS];
/// Weights for all 23 Mamba-2 selective state-space layers.
static mut MAMBA_LAYERS: [MambaLayer; NEMO_MAMBA_LAYERS] = [MambaLayer::EMPTY; NEMO_MAMBA_LAYERS];
/// Weights for all 6 NoPE grouped-query attention layers.
static mut ATTN_LAYERS: [AttnLayer; NEMO_ATTN_LAYERS] = [AttnLayer::EMPTY; NEMO_ATTN_LAYERS];
/// Weights for all 23 MoE layers' routers, shared experts, and scale factors.
static mut MOE_LAYERS: [MoeLayer; NEMO_MOE_LAYERS] = [MoeLayer::EMPTY; NEMO_MOE_LAYERS];
/// Optional repeated multi-token prediction draft head weights.
static mut MTP: MtpModel = MtpModel::EMPTY;
/// GPU table of FP8 MTP routed expert addresses and scales `[128]`.
static mut MTP_EXP_TABLE: Buf = EMPTY_BUF;
/// Safetensors file spans for all 23 x 128 x 4 routed NVFP4 expert tensors.
static mut EXPERT_SPANS: [[[FileSpan; EXPERT_PARTS]; NEMO_EXPERTS]; NEMO_MOE_LAYERS] =
    [[[EMPTY_FILE_SPAN; EXPERT_PARTS]; NEMO_EXPERTS]; NEMO_MOE_LAYERS];
/// Span count per routed MoE layer passed to `ExpertLayout`.
static mut EXPERT_SPAN_COUNTS: [c_int; NEMO_MOE_LAYERS] = [0; NEMO_MOE_LAYERS];
/// Per-layer resident expert GPU address tables `[23]` for fast-path decode.
static mut LAYER_TABLE: [Buf; NEMO_MOE_LAYERS] = [EMPTY_BUF; NEMO_MOE_LAYERS];
/// Generation stamps matching each entry in `LAYER_TABLE`.
static mut LAYER_TABLE_GEN: [u64; NEMO_MOE_LAYERS] = [0; NEMO_MOE_LAYERS];

/// Compiled Metal compute pipeline handle table.
static mut KERNELS: NemoKernels = NemoKernels::EMPTY;

/// Total decoded token rows since load.
static mut DECODE_ROWS_COUNT: u64 = 0;
/// Total prefilled token rows since load.
static mut PREFILL_ROWS_COUNT: u64 = 0;
/// Cumulative wall-clock seconds spent in decode and verify passes.
static mut DECODE_SECONDS_TOTAL: f64 = 0.0;
/// Cumulative GPU busy seconds spent in decode and verify passes.
static mut DECODE_GPU_SECONDS_TOTAL: f64 = 0.0;
/// One-based layer currently running inside prefill (`0` when idle).
static mut PREFILL_LAYER_NOW: c_int = 0;
/// Remaining or active row count of the current prefill call.
static mut PREFILL_ROWS_NOW: c_int = 0;
/// Computed full-chunk prefill memory requirement in bytes.
static mut REQUIRED_BYTES: u64 = 0;
/// Cached row count from the most recent non-prompt, non-verify admission.
static mut PREPARE_PREV_ROWS: usize = 0;
/// Cached workspace payload bytes from the most recent admission check.
static mut PREPARE_PREV_PAYLOAD: u64 = 0;
/// Expert-store counter deltas attributed to decode and verify passes.
static mut DECODE_STATS: ExpertStoreCounts = EMPTY_COUNTS;
/// Expert-store counter deltas attributed to prompt prefill passes.
static mut PREFILL_STATS: ExpertStoreCounts = EMPTY_COUNTS;
/// Monotonic counter incremented on every decode or verify step.
static mut ROUTE_STEPS: u64 = 0;
/// Step stamp recorded for each decode row and MoE layer.
static mut ROUTE_STEP: [[u64; NEMO_MOE_LAYERS]; ROUTE_DECODE_CAP] =
    [[0; NEMO_MOE_LAYERS]; ROUTE_DECODE_CAP];
/// Selected routed expert IDs recorded for recent decode rows.
static mut ROUTE_ID: [[[u16; NEMO_TOPK]; NEMO_MOE_LAYERS]; ROUTE_DECODE_CAP] =
    [[[0; NEMO_TOPK]; NEMO_MOE_LAYERS]; ROUTE_DECODE_CAP];
/// Storage source codes recorded for recent decode rows.
static mut ROUTE_FROM: [[[u8; NEMO_TOPK]; NEMO_MOE_LAYERS]; ROUTE_DECODE_CAP] =
    [[[0; NEMO_TOPK]; NEMO_MOE_LAYERS]; ROUTE_DECODE_CAP];

// ---- Pass-local variables swapped per cooperative Pass ----

/// Pass-local GPU activation workspace swapped on cooperative context switches.
static mut WORK: NemoWork = NemoWork::EMPTY;
/// Sequence number of this pass's most recently committed GPU command buffer.
static mut LAST_COMMITTED: u64 = 0;
/// Encoded audio media items visible during the active prefill pass.
static mut PREFILL_MEDIA: *const Media = ptr::null();
/// Count of items in `PREFILL_MEDIA`.
static mut PREFILL_MEDIA_COUNT: c_int = 0;
/// Single-layer individual expert holds owned by the active pass.
static mut HELD: HeldExperts = HeldExperts::EMPTY;
/// Bitmask of MoE layers whose whole-layer holds are owned by the active pass.
static mut HELD_LAYERS: u32 = 0;

// ---- Low-level helpers ----

/// Copies a NUL-terminated path into `MODEL_DIR`, truncating with a trailing NUL.
unsafe fn store_model_dir(dir: *const c_char) {
    // SAFETY: Caller supplies a valid NUL-terminated `dir`; writes stay inside `MODEL_DIR`.
    unsafe {
        let bytes = CStr::from_ptr(dir).to_bytes();
        let take = bytes.len().min(PATH_CAP - 1);
        let dst = (&raw mut MODEL_DIR).cast::<u8>();
        if take > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, take);
        }
        *dst.add(take) = 0;
    }
}

/// Reads one scalar FP32 tensor value from disk.
unsafe fn read_scalar_f32(t: StTensor) -> f32 {
    if t.dtype != c_int::from(b'f') || t.size != size_of::<f32>() as u64 {
        die_msg("nemotron: expected scalar F32 scale tensor");
    }
    let mut v = 0.0f32;
    // SAFETY: `t` has size equal to `size_of::<f32>()` and `v` is writable.
    unsafe { tensor_read_exact(t, (&raw mut v).cast::<c_void>(), size_of::<f32>()) };
    v
}

/// Allocates a resident GPU workspace buffer counted in `WORK_SLOT`.
unsafe fn work_alloc(bytes: usize) -> Buf {
    // SAFETY: `GPU` and `WORK_SLOT` are initialized before any workspace allocation.
    unsafe {
        let g = GPU;
        let b = gpu_alloc(g, WORK_SLOT, bytes);
        gpu_set_resident(&raw const b, 1);
        gpu_commit_residency(g);
        b
    }
}

/// Tries to allocate a resident GPU state buffer counted in `STATE_SLOT`.
unsafe fn state_try_alloc(bytes: usize) -> Buf {
    // SAFETY: `GPU` and `STATE_SLOT` are initialized before allocating states.
    unsafe {
        let g = GPU;
        let b = gpu_try_alloc_required(g, &raw mut STATE_SLOT, bytes);
        if b.obj.is_null() {
            return b;
        }
        gpu_set_resident(&raw const b, 1);
        gpu_commit_residency(g);
        b
    }
}

/// Wait predicate returning non-zero once the GPU command buffer number finishes.
unsafe extern "C" fn committed_finished(number: *mut c_void) -> c_int {
    // SAFETY: `GPU` is live and `number` encodes a `u64` command sequence via `usize`.
    unsafe { gpu_has_finished(GPU, number as usize as u64) }
}

/// Blocking wait callback waiting until the GPU command buffer number finishes.
unsafe extern "C" fn committed_wait(number: *mut c_void) {
    // SAFETY: `GPU` is live and `number` encodes a `u64` command sequence via `usize`.
    unsafe { gpu_wait_until_finished(GPU, number as usize as u64) };
}

/// Waits for this pass's GPU work, yielding cleanly when inside a cooperative pass.
unsafe fn model_sync() {
    // SAFETY: Uses raw reads/writes on `LAST_COMMITTED` so no reference lives across `pass_wait`.
    unsafe {
        let g = GPU;
        if pass_current().is_null() {
            gpu_sync(g);
            LAST_COMMITTED = 0;
            return;
        }
        let seq = LAST_COMMITTED;
        if seq != 0 {
            let wait = PassWait {
                ready: Some(committed_finished),
                block: Some(committed_wait),
                context: ptr::without_provenance_mut(seq as usize),
                kind: PASS_WAIT_GPU,
                notify: None,
            };
            pass_wait(&raw const wait);
            LAST_COMMITTED = 0;
        }
        gpu_check_finished(g);
    }
}

/// Returns a raw pointer to the expert store's live counter structure.
unsafe fn expert_stats() -> *mut ExpertStoreCounts {
    // SAFETY: `EXPERT_STORE_RAW` is non-null whenever runtime counters are read.
    unsafe { expert_store_counts(EXPERT_STORE_RAW) }
}

/// Adds counter deltas since `c0` from the live expert store into `dst`.
unsafe fn stats_add(dst: *mut ExpertStoreCounts, c0: &ExpertStoreCounts) {
    // SAFETY: Both `dst` and the store's counter block are valid on the engine thread.
    unsafe {
        let now_c = *expert_stats();
        (*dst).hits += now_c.hits - c0.hits;
        (*dst).misses += now_c.misses - c0.misses;
        (*dst).prefetch_hits += now_c.prefetch_hits - c0.prefetch_hits;
        (*dst).prefetches += now_c.prefetches - c0.prefetches;
        (*dst).bytes += now_c.bytes - c0.bytes;
        (*dst).evictions += now_c.evictions - c0.evictions;
        (*dst).late += now_c.late - c0.late;
        (*dst).cancelled += now_c.cancelled - c0.cancelled;
        (*dst).substituted += now_c.substituted - c0.substituted;
        (*dst).remaps += now_c.remaps - c0.remaps;
        (*dst).given_back += now_c.given_back - c0.given_back;
        (*dst).decode_uses += now_c.decode_uses - c0.decode_uses;
        (*dst).row_own += now_c.row_own - c0.row_own;
        (*dst).row_ahead += now_c.row_ahead - c0.row_ahead;
        (*dst).row_late += now_c.row_late - c0.row_late;
        (*dst).row_sub += now_c.row_sub - c0.row_sub;
        (*dst).row_ssd += now_c.row_ssd - c0.row_ssd;
        (*dst).row_unique += now_c.row_unique - c0.row_unique;
        (*dst).read_s += now_c.read_s - c0.read_s;
    }
}

/// Returns pointers to all 40 resizable `Buf` slots in `w` (excluding `logits`).
unsafe fn work_resizable_ptrs(w: *mut NemoWork) -> [*mut Buf; WORK_RESIZABLE_BUF_COUNT] {
    // SAFETY: Computes disjoint field pointers inside `w` without forming `&mut NemoWork`.
    unsafe {
        [
            &raw mut (*w).ids,
            &raw mut (*w).cur,
            &raw mut (*w).normed,
            &raw mut (*w).x_pack,
            &raw mut (*w).mamba_zxbcdt,
            &raw mut (*w).mamba_xbc,
            &raw mut (*w).mamba_y,
            &raw mut (*w).mamba_normed,
            &raw mut (*w).q_raw,
            &raw mut (*w).k_raw,
            &raw mut (*w).v_raw,
            &raw mut (*w).q_hm,
            &raw mut (*w).attn_part,
            &raw mut (*w).attn_out,
            &raw mut (*w).shared_h,
            &raw mut (*w).shared_out,
            &raw mut (*w).route_logits,
            &raw mut (*w).route_ids,
            &raw mut (*w).route_w,
            &raw mut (*w).ptok,
            &raw mut (*w).pw,
            &raw mut (*w).tp,
            &raw mut (*w).tiles,
            &raw mut (*w).expert_table,
            &raw mut (*w).x_bf16,
            &raw mut (*w).h_bf16,
            &raw mut (*w).y_pair,
            &raw mut (*w).mamba_tgt,
            &raw mut (*w).kv_tgt,
            &raw mut (*w).verify_conv,
            &raw mut (*w).verify_ssm,
            &raw mut (*w).verify_zxbcdt,
            &raw mut (*w).verify_hidden,
            &raw mut (*w).mtp_emb,
            &raw mut (*w).mtp_h,
            &raw mut (*w).mtp_eh,
            &raw mut (*w).mtp_h_prev,
            &raw mut (*w).mtp_kv_tgt,
            &raw mut (*w).mtp_tok,
            &raw mut (*w).mtp_argmax,
        ]
    }
}

// ---- Tile grouping ----

/// Groups `rows * NEMO_TOPK` routed `(token, slot)` pairs by expert index and splits each
/// expert's pairs into tiles of at most `max_tile` pairs.
///
/// Writes grouped token index `ptok`, routing weight `pw`, inverse token-slot map `tp`,
/// and tile list `tiles`, returning the number of tiles written.
///
/// # Safety
/// When `rows > 0`, `route_ids` and `route_w` must be readable for `rows * NEMO_TOPK`
/// elements, `ptok`, `pw`, and `tp` must be writable for `rows * NEMO_TOPK` elements,
/// `tiles` must have space for the emitted tiles (at most `rows * NEMO_TOPK + NEMO_EXPERTS`),
/// and `max_tile` must be positive.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nemotron_group_expert_tiles(
    route_ids: *const u32,
    route_w: *const f32,
    rows: c_int,
    max_tile: c_int,
    ptok: *mut c_int,
    pw: *mut f32,
    tp: *mut c_int,
    tiles: *mut NemoMoeTile,
) -> c_int {
    let mut counts = [0usize; NEMO_EXPERTS];
    let mut offsets = [0usize; NEMO_EXPERTS];
    let rows_u = rows.max(0) as usize;
    let npairs = rows_u * NEMO_TOPK;
    let tile_cap = max_tile as usize;
    // SAFETY: Caller supplies valid input and output arrays sized for `npairs` and emitted tiles.
    unsafe {
        for i in 0..npairs {
            let e = *route_ids.add(i);
            if e as usize >= NEMO_EXPERTS {
                die_msg(&format!("nemotron: invalid expert ID {e}"));
            }
            counts[e as usize] += 1;
        }
        let mut off = 0usize;
        let mut ntiles = 0usize;
        for e in 0..NEMO_EXPERTS {
            offsets[e] = off;
            let mut cnt = counts[e];
            let mut pos = off;
            while cnt > 0 {
                let take = cnt.min(tile_cap);
                *tiles.add(ntiles) = NemoMoeTile {
                    expert: e as u32,
                    start: pos as u32,
                    count: take as u32,
                    pad: 0,
                };
                ntiles += 1;
                pos += take;
                cnt -= take;
            }
            off += counts[e];
        }
        let mut cursor = offsets;
        for r in 0..rows_u {
            for k in 0..NEMO_TOPK {
                let src = r * NEMO_TOPK + k;
                let e = *route_ids.add(src) as usize;
                let dst = cursor[e];
                cursor[e] += 1;
                *ptok.add(dst) = r as c_int;
                *pw.add(dst) = *route_w.add(src);
                *tp.add(src) = dst as c_int;
            }
        }
        ntiles as c_int
    }
}

// ---- Config parsing and weight registration ----

/// Reads a required numeric field from JSON object `obj`.
fn json_req_num(obj: &serde_json::Value, key: &str, path: &Path) -> f64 {
    obj.get(key)
        .and_then(serde_json::Value::as_f64)
        .unwrap_or_else(|| die_msg(&format!("{}: missing numeric field {key}", path.display())))
}

/// Records one EOS token ID if valid and not already present.
unsafe fn add_eos_token(id: c_int) {
    if id < 0 || id as usize >= NEMO_VOCAB {
        return;
    }
    // SAFETY: Single-threaded during model initialization.
    unsafe {
        let n = N_EOS_TOKENS;
        let ptr_eos = (&raw mut EOS_TOKENS).cast::<c_int>();
        for i in 0..n {
            if *ptr_eos.add(i) == id {
                return;
            }
        }
        if n < MAX_EOS_TOKENS {
            *ptr_eos.add(n) = id;
            N_EOS_TOKENS = n + 1;
        }
    }
}

/// Parses `dir/config.json`, validates backbone geometry, and populates `LAYER_DESC`.
unsafe fn read_config(dir: &Path) {
    let path = dir.join("config.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|_| die_msg(&format!("cannot open {}", path.display())));
    let root: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|err| die_msg(&format!("{}: invalid JSON: {err}", path.display())));

    let speech =
        root.get("model_type").and_then(serde_json::Value::as_str) == Some("nemo_speechlm");
    let llm = if speech {
        root.get("llm_config")
    } else {
        Some(&root)
    };
    let Some(llm) = llm.filter(|v| v.is_object()) else {
        die_msg(&format!("{}: missing llm_config", path.display()));
    };

    // SAFETY: Initializes global config arrays prior to forward pass execution.
    unsafe {
        HAS_AUDIO = speech;
        N_EOS_TOKENS = 0;
        if let Some(eos) = root.get("eos_token_id") {
            if let Some(num) = eos.as_f64() {
                add_eos_token(num as c_int);
            } else if let Some(arr) = eos.as_array() {
                for item in arr {
                    if let Some(num) = item.as_f64() {
                        add_eos_token(num as c_int);
                    }
                }
            }
        }
        if N_EOS_TOKENS == 0 {
            add_eos_token(if speech {
                DEFAULT_SPEECH_EOS
            } else {
                DEFAULT_TEXT_EOS
            });
        }
    }

    let dims_ok = (json_req_num(llm, "hidden_size", &path) as usize) == NEMO_DIM
        && (json_req_num(llm, "vocab_size", &path) as usize) == NEMO_VOCAB
        && (json_req_num(llm, "num_attention_heads", &path) as usize) == NEMO_HEADS
        && (json_req_num(llm, "num_key_value_heads", &path) as usize) == NEMO_KV_HEADS
        && (json_req_num(llm, "head_dim", &path) as usize) == NEMO_HEAD_DIM
        && (json_req_num(llm, "mamba_num_heads", &path) as usize) == NEMO_MAMBA_HEADS
        && (json_req_num(llm, "mamba_head_dim", &path) as usize) == NEMO_MAMBA_HEAD_DIM
        && (json_req_num(llm, "ssm_state_size", &path) as usize) == NEMO_MAMBA_STATE
        && (json_req_num(llm, "n_groups", &path) as usize) == NEMO_MAMBA_GROUPS
        && (json_req_num(llm, "conv_kernel", &path) as usize) == NEMO_MAMBA_CONV_K
        && (json_req_num(llm, "n_routed_experts", &path) as usize) == NEMO_EXPERTS
        && (json_req_num(llm, "num_experts_per_tok", &path) as usize) == NEMO_TOPK
        && (json_req_num(llm, "moe_intermediate_size", &path) as usize) == NEMO_MOE_INTER
        && (json_req_num(llm, "moe_shared_expert_intermediate_size", &path) as usize)
            == NEMO_SHARED_INTER;
    if !dims_ok {
        die_msg(&format!(
            "{}: Nemotron-H config dimensions do not match",
            path.display()
        ));
    }

    let Some(bt) = llm
        .get("layers_block_type")
        .and_then(serde_json::Value::as_array)
        .filter(|arr| arr.len() == NEMO_LAYERS)
    else {
        die_msg(&format!(
            "{}: layers_block_type must have {NEMO_LAYERS} entries",
            path.display()
        ));
    };

    let mut nm = 0usize;
    let mut na = 0usize;
    let mut ne = 0usize;
    // SAFETY: Writes all `NEMO_LAYERS` entries of `LAYER_DESC` during initialization.
    unsafe {
        let desc_base = (&raw mut LAYER_DESC).cast::<LayerDesc>();
        for (l, entry) in bt.iter().enumerate() {
            let Some(s) = entry.as_str() else {
                die_msg(&format!(
                    "{}: invalid layers_block_type[{l}]",
                    path.display()
                ));
            };
            let ld = desc_base.add(l);
            match s {
                "mamba" | "linear_attention" => {
                    (*ld).kind = LayerKind::Mamba;
                    (*ld).sub_idx = nm;
                    nm += 1;
                }
                "attention" | "full_attention" => {
                    (*ld).kind = LayerKind::Attn;
                    (*ld).sub_idx = na;
                    na += 1;
                }
                "moe" => {
                    (*ld).kind = LayerKind::Moe;
                    (*ld).sub_idx = ne;
                    ne += 1;
                }
                _ => die_msg(&format!(
                    "{}: unsupported block type {s} at layer {l}",
                    path.display()
                )),
            }
        }
    }
    if nm != NEMO_MAMBA_LAYERS || na != NEMO_ATTN_LAYERS || ne != NEMO_MOE_LAYERS {
        die_msg(&format!(
            "{}: unexpected block counts (mamba={nm} attn={na} moe={ne})",
            path.display()
        ));
    }
}

/// Adds a raw tensor to `TEXT_WEIGHTS_RAW`, using aligned direct reads when large and aligned.
unsafe fn add_raw(dst: *mut Buf, t: StTensor) {
    let aligned = c_int::from(t.size >= ALIGN_READ_MIN_BYTES && (t.off & ALIGN_16_MASK) == 0);
    // SAFETY: `TEXT_WEIGHTS_RAW` is initialized before weight registration; `dst` has static address.
    unsafe { weight_group_add_tensor(TEXT_WEIGHTS_RAW, dst, to_weight_tensor(t), aligned) };
}

/// Registers one per-tensor FP8 linear projection in `TEXT_WEIGHTS_RAW`.
unsafe fn add_fp8_lin(lin: *mut Fp8Lin, w: StTensor, sc: StTensor, n: usize, k: usize) {
    if w.dtype != c_int::from(b'8')
        || w.ndim != 2
        || w.shape[0] != n as i64
        || w.shape[1] != k as i64
    {
        die_msg(&format!(
            "nemotron: unexpected FP8 matrix shape ({}x{}, expected {n}x{k})",
            w.shape[0], w.shape[1]
        ));
    }
    // SAFETY: `lin` points to a static `Fp8Lin` slot initialized once before load.
    unsafe {
        (*lin).n = n;
        (*lin).k = k;
        (*lin).scale = read_scalar_f32(sc) * FP8_UNDO;
        add_raw(&raw mut (*lin).w, w);
    }
}

/// Registers one dense NVFP4 linear projection in `TEXT_WEIGHTS_RAW`.
unsafe fn add_nvfp4_lin(
    lin: *mut Nvfp4Lin,
    w: StTensor,
    sc: StTensor,
    sc2: StTensor,
    n: usize,
    k: usize,
) {
    let w_cols = k / NVFP4_VALUES_PER_BYTE;
    let sc_cols = k / NEMO_NVFP4_BLOCK;
    if w.dtype != c_int::from(b'u')
        || w.ndim != 2
        || w.shape[0] != n as i64
        || w.shape[1] != w_cols as i64
    {
        die_msg(&format!(
            "nemotron: unexpected NVFP4 weight shape ({}x{}, expected {n}x{w_cols})",
            w.shape[0], w.shape[1]
        ));
    }
    if sc.dtype != c_int::from(b'8')
        || sc.ndim != 2
        || sc.shape[0] != n as i64
        || sc.shape[1] != sc_cols as i64
    {
        die_msg(&format!(
            "nemotron: unexpected NVFP4 scale shape ({}x{}, expected {n}x{sc_cols})",
            sc.shape[0], sc.shape[1]
        ));
    }
    // SAFETY: `lin` points to a static `Nvfp4Lin` slot initialized once before load.
    unsafe {
        (*lin).n = n;
        (*lin).k = k;
        (*lin).scale2 = read_scalar_f32(sc2);
        add_raw(&raw mut (*lin).w, w);
        add_raw(&raw mut (*lin).sc, sc);
    }
}

/// Weight-fill callback reading 128 per-expert FP32 `weight_scale_2` scalars into one GPU buffer.
unsafe extern "C" fn fill_expert_scale2(buf: *mut Buf, ctx: *const c_void) {
    // SAFETY: `weight_group_add_generated` copies `Scale2FillParam` with 16-byte alignment and sizes `buf` for 128 floats.
    unsafe {
        let p = ctx.cast::<Scale2FillParam>();
        let dst = (*buf).ptr.cast::<f32>();
        for e in 0..NEMO_EXPERTS {
            *dst.add(e) = read_scalar_f32((*p).t[e]);
        }
    }
}

/// Registers all dense backbone weights and all 23 x 128 routed expert file spans.
unsafe fn register_weights() {
    // SAFETY: Called once during model initialization while `CHECKPOINT` and `TEXT_WEIGHTS_RAW` are valid.
    unsafe {
        let ckpt = CHECKPOINT;
        let wg = TEXT_WEIGHTS_RAW;
        add_raw(
            &raw mut EMBED_W,
            get_tensor(ckpt, "backbone.embeddings.weight"),
        );
        weight_group_add_vector(
            wg,
            &raw mut FINAL_NORM_W,
            to_weight_tensor(get_tensor(ckpt, "backbone.norm_f.weight")),
            0.0,
            0,
        );
        add_raw(&raw mut LM_HEAD_W, get_tensor(ckpt, "lm_head.weight"));

        let up_w_bytes = (NEMO_MOE_INTER * (NEMO_DIM / NVFP4_VALUES_PER_BYTE)) as u64;
        let up_s_bytes = (NEMO_MOE_INTER * (NEMO_DIM / NEMO_NVFP4_BLOCK)) as u64;
        let dn_w_bytes = (NEMO_DIM * (NEMO_MOE_INTER / NVFP4_VALUES_PER_BYTE)) as u64;
        let dn_s_bytes = (NEMO_DIM * (NEMO_MOE_INTER / NEMO_NVFP4_BLOCK)) as u64;

        let desc_base = (&raw mut LAYER_DESC).cast::<LayerDesc>();
        let mamba_base = (&raw mut MAMBA_LAYERS).cast::<MambaLayer>();
        let attn_base = (&raw mut ATTN_LAYERS).cast::<AttnLayer>();
        let moe_base = (&raw mut MOE_LAYERS).cast::<MoeLayer>();
        let span_counts = (&raw mut EXPERT_SPAN_COUNTS).cast::<c_int>();

        for l in 0..NEMO_LAYERS {
            let ld = desc_base.add(l);
            weight_group_add_vector(
                wg,
                &raw mut (*ld).norm_w,
                to_weight_tensor(get_tensor(
                    ckpt,
                    &format!("backbone.layers.{l}.norm.weight"),
                )),
                0.0,
                0,
            );
            match (*ld).kind {
                LayerKind::Mamba => {
                    let ml = mamba_base.add((*ld).sub_idx);
                    add_fp8_lin(
                        &raw mut (*ml).in_proj,
                        get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.in_proj.weight")),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.in_proj.weight_scale"),
                        ),
                        NEMO_MAMBA_IN_DIM,
                        NEMO_DIM,
                    );
                    add_fp8_lin(
                        &raw mut (*ml).out_proj,
                        get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.out_proj.weight")),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.out_proj.weight_scale"),
                        ),
                        NEMO_DIM,
                        NEMO_MAMBA_INNER,
                    );
                    weight_group_add_vector(
                        wg,
                        &raw mut (*ml).conv_w,
                        to_weight_tensor(get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.conv1d.weight"),
                        )),
                        0.0,
                        0,
                    );
                    weight_group_add_vector(
                        wg,
                        &raw mut (*ml).conv_b,
                        to_weight_tensor(get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.conv1d.bias"),
                        )),
                        0.0,
                        0,
                    );
                    weight_group_add_vector(
                        wg,
                        &raw mut (*ml).a_exp,
                        to_weight_tensor(get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.A_log"),
                        )),
                        0.0,
                        WEIGHT_EXP,
                    );
                    weight_group_add_vector(
                        wg,
                        &raw mut (*ml).d_skip,
                        to_weight_tensor(get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.D"))),
                        0.0,
                        0,
                    );
                    weight_group_add_vector(
                        wg,
                        &raw mut (*ml).dt_bias,
                        to_weight_tensor(get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.dt_bias"),
                        )),
                        0.0,
                        0,
                    );
                    weight_group_add_vector(
                        wg,
                        &raw mut (*ml).norm_w,
                        to_weight_tensor(get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.norm.weight"),
                        )),
                        0.0,
                        0,
                    );
                }
                LayerKind::Attn => {
                    let al = attn_base.add((*ld).sub_idx);
                    add_nvfp4_lin(
                        &raw mut (*al).q,
                        get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.q_proj.weight")),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.q_proj.weight_scale"),
                        ),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.q_proj.weight_scale_2"),
                        ),
                        NEMO_Q_DIM,
                        NEMO_DIM,
                    );
                    add_nvfp4_lin(
                        &raw mut (*al).k,
                        get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.k_proj.weight")),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.k_proj.weight_scale"),
                        ),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.k_proj.weight_scale_2"),
                        ),
                        NEMO_KV_DIM,
                        NEMO_DIM,
                    );
                    add_nvfp4_lin(
                        &raw mut (*al).v,
                        get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.v_proj.weight")),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.v_proj.weight_scale"),
                        ),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.v_proj.weight_scale_2"),
                        ),
                        NEMO_KV_DIM,
                        NEMO_DIM,
                    );
                    add_nvfp4_lin(
                        &raw mut (*al).o,
                        get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.o_proj.weight")),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.o_proj.weight_scale"),
                        ),
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.o_proj.weight_scale_2"),
                        ),
                        NEMO_DIM,
                        NEMO_Q_DIM,
                    );
                }
                LayerKind::Moe => {
                    let m = (*ld).sub_idx;
                    let el = moe_base.add(m);
                    add_raw(
                        &raw mut (*el).router_w,
                        get_tensor(ckpt, &format!("backbone.layers.{l}.mixer.gate.weight")),
                    );
                    weight_group_add_vector(
                        wg,
                        &raw mut (*el).router_bias,
                        to_weight_tensor(get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.gate.e_score_correction_bias"),
                        )),
                        0.0,
                        0,
                    );
                    add_nvfp4_lin(
                        &raw mut (*el).shared_up,
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.shared_experts.up_proj.weight"),
                        ),
                        get_tensor(
                            ckpt,
                            &format!(
                                "backbone.layers.{l}.mixer.shared_experts.up_proj.weight_scale"
                            ),
                        ),
                        get_tensor(
                            ckpt,
                            &format!(
                                "backbone.layers.{l}.mixer.shared_experts.up_proj.weight_scale_2"
                            ),
                        ),
                        NEMO_SHARED_INTER,
                        NEMO_DIM,
                    );
                    add_nvfp4_lin(
                        &raw mut (*el).shared_down,
                        get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.shared_experts.down_proj.weight"),
                        ),
                        get_tensor(
                            ckpt,
                            &format!(
                                "backbone.layers.{l}.mixer.shared_experts.down_proj.weight_scale"
                            ),
                        ),
                        get_tensor(
                            ckpt,
                            &format!(
                                "backbone.layers.{l}.mixer.shared_experts.down_proj.weight_scale_2"
                            ),
                        ),
                        NEMO_DIM,
                        NEMO_SHARED_INTER,
                    );

                    let mut up_s2 = Scale2FillParam {
                        t: [StTensor::default(); NEMO_EXPERTS],
                    };
                    let mut dn_s2 = Scale2FillParam {
                        t: [StTensor::default(); NEMO_EXPERTS],
                    };
                    let spans_flat = (&raw mut EXPERT_SPANS).cast::<FileSpan>();
                    for e in 0..NEMO_EXPERTS {
                        let uw = get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"),
                        );
                        let us = get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight_scale"),
                        );
                        let dw = get_tensor(
                            ckpt,
                            &format!("backbone.layers.{l}.mixer.experts.{e}.down_proj.weight"),
                        );
                        let ds = get_tensor(
                            ckpt,
                            &format!(
                                "backbone.layers.{l}.mixer.experts.{e}.down_proj.weight_scale"
                            ),
                        );
                        if uw.size != up_w_bytes
                            || us.size != up_s_bytes
                            || dw.size != dn_w_bytes
                            || ds.size != dn_s_bytes
                        {
                            die_msg(&format!(
                                "nemotron: layer {l} expert {e} byte size mismatch"
                            ));
                        }
                        if (uw.off & ALIGN_8_MASK) != 0
                            || (us.off & ALIGN_8_MASK) != 0
                            || (dw.off & ALIGN_8_MASK) != 0
                            || (ds.off & ALIGN_8_MASK) != 0
                        {
                            die_msg(&format!(
                                "nemotron: layer {l} expert {e} is not 8-byte aligned"
                            ));
                        }
                        let base = (m * NEMO_EXPERTS + e) * EXPERT_PARTS;
                        *spans_flat.add(base) = FileSpan {
                            fd: uw.fd,
                            off: uw.off,
                            len: uw.size,
                        };
                        *spans_flat.add(base + 1) = FileSpan {
                            fd: us.fd,
                            off: us.off,
                            len: us.size,
                        };
                        *spans_flat.add(base + 2) = FileSpan {
                            fd: dw.fd,
                            off: dw.off,
                            len: dw.size,
                        };
                        *spans_flat.add(base + 3) = FileSpan {
                            fd: ds.fd,
                            off: ds.off,
                            len: ds.size,
                        };
                        up_s2.t[e] = get_tensor(
                            ckpt,
                            &format!(
                                "backbone.layers.{l}.mixer.experts.{e}.up_proj.weight_scale_2"
                            ),
                        );
                        dn_s2.t[e] = get_tensor(
                            ckpt,
                            &format!(
                                "backbone.layers.{l}.mixer.experts.{e}.down_proj.weight_scale_2"
                            ),
                        );
                    }
                    *span_counts.add(m) = EXPERT_PARTS as c_int;
                    weight_group_add_generated(
                        wg,
                        &raw mut (*el).factor_up,
                        NEMO_EXPERTS * size_of::<f32>(),
                        fill_expert_scale2,
                        (&raw const up_s2).cast::<c_void>(),
                        size_of::<Scale2FillParam>(),
                    );
                    weight_group_add_generated(
                        wg,
                        &raw mut (*el).factor_down,
                        NEMO_EXPERTS * size_of::<f32>(),
                        fill_expert_scale2,
                        (&raw const dn_s2).cast::<c_void>(),
                        size_of::<Scale2FillParam>(),
                    );
                }
            }
        }
    }
}

/// Registers optional repeated multi-token prediction weights when `OPT.draft > 0`.
unsafe fn register_mtp_weights(dir: &Path) {
    // SAFETY: Called once during model initialization while `TEXT_WEIGHTS_RAW` is open for registration.
    unsafe {
        ACTIVE_DRAFTS = 0;
        let requested = OPT.draft;
        if requested <= 0 {
            return;
        }
        let path = dir.join("model-mtp-fp8.safetensors");
        let Ok(cpath) = CString::new(path.as_os_str().as_encoded_bytes()) else {
            return;
        };
        if libc::access(cpath.as_ptr(), libc::R_OK) != 0 {
            return;
        }
        if requested > NEMO_MTP_MAX_DRAFTS {
            die_msg(&format!(
                "nemotron: requested {requested} drafts exceeds MTP limit {NEMO_MTP_MAX_DRAFTS}"
            ));
        }

        MTP_CHECKPOINT = tensor_index_open_file(cpath.as_ptr());
        let ckpt = MTP_CHECKPOINT;
        let wg = TEXT_WEIGHTS_RAW;
        let mtp = &raw mut MTP;

        weight_group_add_vector(
            wg,
            &raw mut (*mtp).enorm_w,
            to_weight_tensor(get_tensor(ckpt, "llm.mtp.layers.0.enorm.weight")),
            0.0,
            0,
        );
        weight_group_add_vector(
            wg,
            &raw mut (*mtp).hnorm_w,
            to_weight_tensor(get_tensor(ckpt, "llm.mtp.layers.0.hnorm.weight")),
            0.0,
            0,
        );
        add_fp8_lin(
            &raw mut (*mtp).eh_proj,
            get_tensor(ckpt, "llm.mtp.layers.0.eh_proj.weight"),
            get_tensor(ckpt, "llm.mtp.layers.0.eh_proj.weight_scale"),
            NEMO_DIM,
            NEMO_EH_DIM,
        );
        weight_group_add_vector(
            wg,
            &raw mut (*mtp).attn_norm_w,
            to_weight_tensor(get_tensor(ckpt, "llm.mtp.layers.0.norm.weight")),
            0.0,
            0,
        );
        add_fp8_lin(
            &raw mut (*mtp).q,
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.q_proj.weight"),
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.q_proj.weight_scale"),
            NEMO_Q_DIM,
            NEMO_DIM,
        );
        add_fp8_lin(
            &raw mut (*mtp).k,
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.k_proj.weight"),
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.k_proj.weight_scale"),
            NEMO_KV_DIM,
            NEMO_DIM,
        );
        add_fp8_lin(
            &raw mut (*mtp).v,
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.v_proj.weight"),
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.v_proj.weight_scale"),
            NEMO_KV_DIM,
            NEMO_DIM,
        );
        add_fp8_lin(
            &raw mut (*mtp).o,
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.o_proj.weight"),
            get_tensor(ckpt, "llm.mtp.layers.0.mixer.o_proj.weight_scale"),
            NEMO_DIM,
            NEMO_Q_DIM,
        );

        weight_group_add_vector(
            wg,
            &raw mut (*mtp).moe_norm_w,
            to_weight_tensor(get_tensor(ckpt, "llm.mtp.layers.1.norm.weight")),
            0.0,
            0,
        );
        weight_group_add_vector(
            wg,
            &raw mut (*mtp).final_norm_w,
            to_weight_tensor(get_tensor(ckpt, "llm.mtp.layers.1.final_layernorm.weight")),
            0.0,
            0,
        );
        add_raw(
            &raw mut (*mtp).router_w,
            get_tensor(ckpt, "llm.mtp.layers.1.mixer.gate.weight"),
        );
        weight_group_add_vector(
            wg,
            &raw mut (*mtp).router_bias,
            to_weight_tensor(get_tensor(
                ckpt,
                "llm.mtp.layers.1.mixer.gate.e_score_correction_bias",
            )),
            0.0,
            0,
        );
        add_fp8_lin(
            &raw mut (*mtp).shared_up,
            get_tensor(ckpt, "llm.mtp.layers.1.mixer.shared_experts.up_proj.weight"),
            get_tensor(
                ckpt,
                "llm.mtp.layers.1.mixer.shared_experts.up_proj.weight_scale",
            ),
            NEMO_SHARED_INTER,
            NEMO_DIM,
        );
        add_fp8_lin(
            &raw mut (*mtp).shared_down,
            get_tensor(
                ckpt,
                "llm.mtp.layers.1.mixer.shared_experts.down_proj.weight",
            ),
            get_tensor(
                ckpt,
                "llm.mtp.layers.1.mixer.shared_experts.down_proj.weight_scale",
            ),
            NEMO_DIM,
            NEMO_SHARED_INTER,
        );

        let exp_up_base = (&raw mut (*mtp).exp_up).cast::<Buf>();
        let exp_dn_base = (&raw mut (*mtp).exp_down).cast::<Buf>();
        let exp_su_base = (&raw mut (*mtp).exp_s_up).cast::<f32>();
        let exp_sd_base = (&raw mut (*mtp).exp_s_down).cast::<f32>();
        for e in 0..NEMO_EXPERTS {
            let uw = get_tensor(
                ckpt,
                &format!("llm.mtp.layers.1.mixer.experts.{e}.up_proj.weight"),
            );
            let us = get_tensor(
                ckpt,
                &format!("llm.mtp.layers.1.mixer.experts.{e}.up_proj.weight_scale"),
            );
            let dw = get_tensor(
                ckpt,
                &format!("llm.mtp.layers.1.mixer.experts.{e}.down_proj.weight"),
            );
            let ds = get_tensor(
                ckpt,
                &format!("llm.mtp.layers.1.mixer.experts.{e}.down_proj.weight_scale"),
            );
            if uw.dtype != c_int::from(b'8')
                || uw.ndim != 2
                || uw.shape[0] != NEMO_MOE_INTER as i64
                || uw.shape[1] != NEMO_DIM as i64
            {
                die_msg(&format!(
                    "nemotron: unexpected MTP expert {e} up_proj shape"
                ));
            }
            if dw.dtype != c_int::from(b'8')
                || dw.ndim != 2
                || dw.shape[0] != NEMO_DIM as i64
                || dw.shape[1] != NEMO_MOE_INTER as i64
            {
                die_msg(&format!(
                    "nemotron: unexpected MTP expert {e} down_proj shape"
                ));
            }
            *exp_su_base.add(e) = read_scalar_f32(us) * FP8_UNDO;
            *exp_sd_base.add(e) = read_scalar_f32(ds) * FP8_UNDO;
            add_raw(exp_up_base.add(e), uw);
            add_raw(exp_dn_base.add(e), dw);
        }
        ACTIVE_DRAFTS = requested;
    }
}

/// Rebuilds `MTP_EXP_TABLE` with current resident GPU addresses for all 128 FP8 MTP experts.
unsafe fn refresh_mtp_expert_table() {
    // SAFETY: `MTP_EXP_TABLE` is allocated for `NEMO_EXPERTS` `Fp8ExpertRef` entries before calling.
    unsafe {
        let refs = MTP_EXP_TABLE.ptr.cast::<Fp8ExpertRef>();
        let mtp = &raw const MTP;
        let exp_up = (&raw const (*mtp).exp_up).cast::<Buf>();
        let exp_dn = (&raw const (*mtp).exp_down).cast::<Buf>();
        let exp_su = (&raw const (*mtp).exp_s_up).cast::<f32>();
        let exp_sd = (&raw const (*mtp).exp_s_down).cast::<f32>();
        for e in 0..NEMO_EXPERTS {
            let up = *exp_up.add(e);
            let dn = *exp_dn.add(e);
            *refs.add(e) = Fp8ExpertRef {
                w_up: up.address + u64::from(up.off),
                w_down: dn.address + u64::from(dn.off),
                s_up: *exp_su.add(e),
                s_down: *exp_sd.add(e),
            };
        }
    }
}

/// Resolves all 34 Metal compute pipelines needed by the Nemotron backbone and MTP head.
unsafe fn lookup_kernels(g: *mut Gpu) {
    // SAFETY: `g` is a live `Gpu` compiled with `kernels.metal` and `nemotron.metal`.
    unsafe {
        KERNELS = NemoKernels {
            mv_bf16: gpu_find_kernel(g, c"mv_bf16".as_ptr()),
            mvm_bf16: gpu_find_kernel(g, c"mvm_bf16".as_ptr()),
            mm_bf16: gpu_find_kernel(g, c"mm_bf16".as_ptr()),
            embed: gpu_find_kernel(g, c"nemo_embed".as_ptr()),
            rmsnorm: gpu_find_kernel(g, c"nemo_rmsnorm".as_ptr()),
            pack_bf16: gpu_find_kernel(g, c"nemo_pack_bf16".as_ptr()),
            fp8_mv: gpu_find_kernel(g, c"nemo_fp8_mv".as_ptr()),
            fp8_mm: gpu_find_kernel(g, c"nemo_fp8_mm".as_ptr()),
            nvfp4_mv: gpu_find_kernel(g, c"nemo_nvfp4_mv".as_ptr()),
            nvfp4_mm: gpu_find_kernel(g, c"nemo_nvfp4_mm".as_ptr()),
            mamba_conv_prefill: gpu_find_kernel(g, c"nemo_mamba_conv_prefill".as_ptr()),
            mamba_conv_save: gpu_find_kernel(g, c"nemo_mamba_conv_save".as_ptr()),
            mamba_conv_decode: gpu_find_kernel(g, c"nemo_mamba_conv_decode".as_ptr()),
            mamba_ssm_prefill: gpu_find_kernel(g, c"nemo_mamba_ssm_prefill".as_ptr()),
            mamba_ssm_decode: gpu_find_kernel(g, c"nemo_mamba_ssm_decode".as_ptr()),
            mamba_norm_gated: gpu_find_kernel(g, c"nemo_mamba_norm_gated".as_ptr()),
            qkv_store: gpu_find_kernel(g, c"nemo_qkv_store".as_ptr()),
            kv_store: gpu_find_kernel(g, c"nemo_kv_store".as_ptr()),
            attend_prefill: gpu_find_kernel(g, c"nemo_attend_prefill".as_ptr()),
            attend_part: gpu_find_kernel(g, c"nemo_attend_part".as_ptr()),
            attend_combine: gpu_find_kernel(g, c"nemo_attend_combine".as_ptr()),
            route_topk: gpu_find_kernel(g, c"nemo_route_topk".as_ptr()),
            moe_group: gpu_find_kernel(g, c"nemo_moe_group".as_ptr()),
            moe_gather_bf16: gpu_find_kernel(g, c"nemo_moe_gather_bf16".as_ptr()),
            moe_up_mv: gpu_find_kernel(g, c"nemo_moe_nvfp4_up_mv".as_ptr()),
            moe_dn_mv: gpu_find_kernel(g, c"nemo_moe_nvfp4_down_mv".as_ptr()),
            moe_up_mm: gpu_find_kernel(g, c"nemo_moe_nvfp4_up_mm".as_ptr()),
            moe_dn_mm: gpu_find_kernel(g, c"nemo_moe_nvfp4_down_mm".as_ptr()),
            moe_combine_add: gpu_find_kernel(g, c"nemo_moe_combine_add".as_ptr()),
            mtp_eh_cat: gpu_find_kernel(g, c"nemo_mtp_eh_cat".as_ptr()),
            moe_fp8_up_mv: gpu_find_kernel(g, c"nemo_moe_fp8_up_mv".as_ptr()),
            moe_fp8_dn_mv: gpu_find_kernel(g, c"nemo_moe_fp8_down_mv".as_ptr()),
            unembed_argmax_part: gpu_find_kernel(g, c"nemo_unembed_argmax_part".as_ptr()),
            unembed_argmax_final: gpu_find_kernel(g, c"nemo_unembed_argmax_final".as_ptr()),
        };
    }
}

/// Initializes model metadata, Metal kernels, dense weights, and unstarted expert store.
///
/// # Safety
/// `g`, `work_mem`, `dir`, and `o` must point to live initialized values.
pub(super) unsafe fn init_model_metadata(
    g: *mut Gpu,
    work_mem: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) {
    // SAFETY: Caller supplies valid handles and path; executes once on the engine thread.
    unsafe {
        GPU = g;
        WORK_SLOT = work_mem;
        OPT = *o;
        if OPT.ctx <= 0 {
            OPT.ctx = DEFAULT_CTX;
        }
        store_model_dir(dir);

        if !STATE_SLOT_READY {
            memory_slot_init(
                &raw mut STATE_SLOT,
                (*work_mem).account,
                MemoryKind::State,
                ptr::null_mut(),
                c"nemotron states".as_ptr(),
                None,
                ptr::null_mut(),
            );
            STATE_SLOT.automatic = 1;
            STATE_SLOT_READY = true;
        }

        if TEXT_WEIGHTS_RAW.is_null() {
            let dir_str = CStr::from_ptr(dir).to_string_lossy();
            let dir_path = Path::new(dir_str.as_ref());
            read_config(dir_path);
            lookup_kernels(g);

            CHECKPOINT = tensor_index_open(dir);
            let owned_wg = OwnedWeightGroup::new(g, (*work_mem).account, c"Nemotron-H weights");
            let raw_wg = owned_wg.as_ptr();
            TEXT_WEIGHTS_RAW = raw_wg;
            TEXT_WEIGHTS_HANDLE = Some(owned_wg.into_handle());
            register_weights();
            register_mtp_weights(dir_path);

            let layout = ExpertLayout {
                layers: NEMO_MOE_LAYERS as c_int,
                scored_layers: NEMO_MOE_LAYERS as c_int,
                experts: NEMO_EXPERTS as c_int,
                chosen: NEMO_TOPK as c_int,
                stage_experts: 0,
                parts: EXPERT_PARTS as c_int,
                span: (&raw const EXPERT_SPANS).cast::<FileSpan>(),
                spans: (&raw const EXPERT_SPAN_COUNTS).cast::<c_int>(),
                extra: 0,
                transform: None,
                context: ptr::null_mut(),
            };
            let raw_store = expert_store_new(g, &raw const layout);
            expert_store_set_backbone(raw_store, weight_group_slot(raw_wg));
            let unstarted = ExpertStoreHandle::from_unstarted_raw(raw_store)
                .unwrap_or_else(|| die_msg("nemotron: freshly created expert store was started"));
            EXPERT_STORE_RAW = raw_store;
            EXPERT_STORE_CELL = Some(ExpertStoreCell::new(unstarted));
        }
    }
}

/// Transfers ownership of the typed weight-group and expert-store handles to `NemotronModel`.
pub(super) fn take_handles() -> Option<(
    WeightGroupHandle<OwnedWeightGroup>,
    ExpertStoreCell<ExpertStoreHandle>,
)> {
    // SAFETY: Single engine thread owns `TEXT_WEIGHTS_HANDLE` and `EXPERT_STORE_CELL`.
    unsafe {
        let wg_slot = &raw mut TEXT_WEIGHTS_HANDLE;
        let es_slot = &raw mut EXPERT_STORE_CELL;
        if (*wg_slot).is_none() || (*es_slot).is_none() {
            return None;
        }
        let wg = (*wg_slot).take()?;
        let es = (*es_slot).take()?;
        Some((wg, es))
    }
}

/// Returns typed weight-group and expert-store handles back to module storage on drop.
pub(super) fn restore_handles(
    backbone: Option<WeightGroupHandle<OwnedWeightGroup>>,
    store: Option<ExpertStoreCell<ExpertStoreHandle>>,
) {
    // SAFETY: Single engine thread restores handles borrowed from static storage.
    unsafe {
        if let Some(wg) = backbone {
            drop(ptr::replace(&raw mut TEXT_WEIGHTS_HANDLE, Some(wg)));
        }
        if let Some(es) = store {
            let _ = ptr::replace(&raw mut EXPERT_STORE_CELL, Some(es));
        }
    }
}

/// Allocates permanent per-layer routed expert address tables and the optional MTP table.
pub(super) unsafe fn allocate_expert_tables() {
    // SAFETY: Called once before starting the routed expert store on the engine thread.
    unsafe {
        let tbl_base = (&raw mut LAYER_TABLE).cast::<Buf>();
        let gen_base = (&raw mut LAYER_TABLE_GEN).cast::<u64>();
        for m in 0..NEMO_MOE_LAYERS {
            *tbl_base.add(m) = work_alloc(NEMO_EXPERTS * size_of::<ExpertRef>());
            *gen_base.add(m) = u64::MAX;
        }
        if ACTIVE_DRAFTS > 0 {
            MTP_EXP_TABLE = work_alloc(NEMO_EXPERTS * size_of::<Fp8ExpertRef>());
        }
    }
}

/// Refreshes MTP expert addresses, required full-prefill bytes, and cached admission state.
pub(super) unsafe fn refresh_after_load() {
    // SAFETY: Invoked only after weights are loaded and expert tables are allocated.
    unsafe {
        if ACTIVE_DRAFTS > 0 {
            refresh_mtp_expert_table();
        }
        let load_fixed = (*WORK_SLOT).payload.saturating_sub(work_resizable_bytes());
        REQUIRED_BYTES = weight_group_required_bytes(TEXT_WEIGHTS_RAW)
            + load_fixed
            + estimate_work_bytes(PREFILL_CHUNK)
            + expert_store_pass_minimum_bytes(
                EXPERT_STORE_RAW,
                PREFILL_CHUNK as c_int,
                NEMO_MOE_LAYERS as c_int,
            );
        PREPARE_PREV_ROWS = 0;
        PREPARE_PREV_PAYLOAD = 0;
    }
}

// ---- Workspace management ----

/// Rounds `bytes` up to GPU hardware pages as a `u64`.
#[inline]
unsafe fn paged_bytes(bytes: usize) -> u64 {
    // SAFETY: Pure page-size rounding helper from `metal.m`.
    unsafe { gpu_round_up_to_pages(bytes) as u64 }
}

/// Computes the rounded workspace row capacity for `rows` active tokens.
#[inline]
const fn workspace_cap_for(rows: usize) -> usize {
    if rows <= NEMO_MAX_BATCH_ROWS {
        NEMO_MAX_BATCH_ROWS
    } else if rows <= NEMO_MAX_VERIFY {
        NEMO_MAX_VERIFY
    } else {
        rows
    }
}

/// Returns the GPU workspace byte footprint needed for `rows` active tokens.
unsafe fn estimate_work_bytes(rows: usize) -> u64 {
    // SAFETY: Reads `ACTIVE_DRAFTS` and rounds per-buffer sizes via `gpu_round_up_to_pages`.
    unsafe {
        let cap = workspace_cap_for(rows);
        let q_stride = align_up(cap, PREFILL_Q_PAD);
        let padded_m2 = align_up(cap, MM_TILE_M2);
        let draft_on = ACTIVE_DRAFTS > 0;
        let x_pack_cols = if draft_on {
            NEMO_EH_DIM
        } else {
            NEMO_MAMBA_INNER
        };
        let npairs = cap * NEMO_TOPK;
        let max_tiles = npairs + NEMO_EXPERTS;
        let part_rows = cap.min(NEMO_MAX_BATCH_ROWS);
        let route_id_count = npairs.max(NEMO_MOE_LAYERS * NEMO_MAX_VERIFY * NEMO_TOPK);

        let mut bytes = 0u64;
        bytes += paged_bytes(cap * size_of::<i32>());
        bytes += 2 * paged_bytes(cap * NEMO_DIM * size_of::<f32>());
        bytes += paged_bytes(padded_m2 * x_pack_cols * size_of::<u16>());
        bytes += paged_bytes(cap * NEMO_MAMBA_IN_DIM * size_of::<f32>());
        bytes += paged_bytes(cap * NEMO_MAMBA_CONV_DIM * size_of::<f32>());
        bytes += 2 * paged_bytes(cap * NEMO_MAMBA_INNER * size_of::<f32>());
        bytes += 2 * paged_bytes(cap * NEMO_Q_DIM * size_of::<f32>());
        bytes += 2 * paged_bytes(cap * NEMO_KV_DIM * size_of::<f32>());
        bytes += paged_bytes(NEMO_HEADS * q_stride * NEMO_HEAD_DIM * size_of::<u16>());
        bytes += paged_bytes(
            part_rows * NEMO_HEADS * MAX_DECODE_PARTS * DECODE_PART_FLOATS * size_of::<f32>(),
        );
        bytes += paged_bytes(cap * NEMO_SHARED_INTER * size_of::<f32>());
        bytes += paged_bytes(cap * NEMO_DIM * size_of::<f32>());
        bytes += paged_bytes(cap * NEMO_EXPERTS * size_of::<f32>());
        bytes += paged_bytes(route_id_count * size_of::<u32>());
        bytes += paged_bytes(npairs * size_of::<f32>());
        bytes += 2 * paged_bytes(npairs * size_of::<i32>());
        bytes += paged_bytes(npairs * size_of::<f32>());
        bytes += paged_bytes(max_tiles * size_of::<NemoMoeTile>());
        bytes += paged_bytes(NEMO_EXPERTS * size_of::<ExpertRef>());
        bytes += paged_bytes((npairs + MOE_MM_TILE) * NEMO_DIM * size_of::<u16>());
        bytes += paged_bytes((npairs + MOE_MM_TILE) * NEMO_MOE_INTER * size_of::<u16>());
        bytes += paged_bytes(npairs * NEMO_DIM * size_of::<f32>());
        bytes += paged_bytes(NEMO_MAMBA_LAYERS * NEMO_MAX_BATCH_ROWS * size_of::<MambaTarget>());
        bytes += paged_bytes(NEMO_ATTN_LAYERS * NEMO_MAX_BATCH_ROWS * size_of::<KvTarget>());
        if draft_on {
            bytes += 2 * paged_bytes(cap * NEMO_DIM * size_of::<f32>());
            bytes += paged_bytes(cap * NEMO_EH_DIM * size_of::<f32>());
            bytes += paged_bytes(NEMO_MAX_BATCH_ROWS * NEMO_DIM * size_of::<f32>());
            bytes += paged_bytes(NEMO_MAX_BATCH_ROWS * size_of::<KvTarget>());
            bytes += paged_bytes((NEMO_MTP_MAX_DRAFTS as usize + 1) * size_of::<i32>());
            bytes += paged_bytes(UNEMBED_PARTS * size_of::<ArgmaxPair>());
        }
        bytes += paged_bytes(LOGITS_BYTES);
        bytes
    }
}

/// Exposes workspace size estimation to the typed trait wrapper.
pub(super) fn estimate_work_bytes_pub(rows: usize) -> u64 {
    // SAFETY: Only reads `ACTIVE_DRAFTS` and pure page rounding.
    unsafe { estimate_work_bytes(rows) }
}

/// Returns extra workspace bytes required by multi-token verify rollback and logits buffers.
unsafe fn estimate_verify_bytes(rows: usize) -> u64 {
    // SAFETY: Reads `ACTIVE_DRAFTS` and rounds per-buffer sizes via `gpu_round_up_to_pages`.
    unsafe {
        let vcap = rows.max(NEMO_MAX_VERIFY);
        let mut bytes = paged_bytes(CONV_TOTAL_BYTES)
            + paged_bytes(SSM_TOTAL_BYTES)
            + paged_bytes(NEMO_MAMBA_LAYERS * vcap * NEMO_MAMBA_IN_DIM * size_of::<f32>());
        if ACTIVE_DRAFTS > 0 {
            bytes += paged_bytes(vcap * NEMO_DIM * size_of::<f32>());
        }
        if rows > 1 {
            bytes += paged_bytes((rows - 1) * LOGITS_BYTES);
        }
        bytes
    }
}

/// Returns total bytes currently allocated in pass-local resizable workspace buffers.
unsafe fn work_resizable_bytes() -> u64 {
    // SAFETY: Inspects only disjoint `Buf` descriptors inside `WORK`.
    unsafe {
        let ptrs = work_resizable_ptrs(&raw mut WORK);
        let mut bytes = 0u64;
        for p in ptrs {
            bytes += (*p).allocated as u64;
        }
        bytes
    }
}

/// Marks every live GPU buffer in `w` for deferred release and resets `*w`.
unsafe fn free_work(w: *mut NemoWork) {
    // SAFETY: Caller ensures `w` is exclusively accessed on the engine thread.
    unsafe {
        let ptrs = work_resizable_ptrs(w);
        for p in ptrs {
            if !(*p).obj.is_null() {
                gpu_mark_to_free(p);
            }
        }
        let logits_ptr = &raw mut (*w).logits;
        if !(*logits_ptr).obj.is_null() {
            gpu_mark_to_free(logits_ptr);
        }
        *w = NemoWork::EMPTY;
    }
}

/// Returns current allocated token row capacity of the active pass workspace.
pub(super) fn work_cap_rows() -> usize {
    // SAFETY: Single engine thread read of pass-local `WORK.cap_rows`.
    unsafe { WORK.cap_rows }
}

/// Returns permanent non-resizable workspace bytes inside `WORK_SLOT`.
pub(super) fn work_fixed_bytes() -> u64 {
    // SAFETY: Reads `WORK_SLOT.payload` when initialized on the engine thread.
    unsafe {
        if WORK_SLOT.is_null() {
            0
        } else {
            (*WORK_SLOT).payload.saturating_sub(work_resizable_bytes())
        }
    }
}

/// Frees resizable workspace buffers whenever allocated capacity exceeds `rows`.
pub(super) fn shrink_work_to(rows: usize) {
    // SAFETY: Syncs active GPU work before releasing oversized pass-local buffers.
    unsafe {
        if WORK.cap_rows > rows {
            model_sync();
            free_work(&raw mut WORK);
        }
    }
}

/// Returns the active MTP draft count per pass.
pub(super) fn active_draft_count() -> usize {
    // SAFETY: Single engine thread read of `ACTIVE_DRAFTS`.
    unsafe { ACTIVE_DRAFTS.max(0) as usize }
}

/// Returns the model's current memory usage summary for status reporting.
pub(super) fn memory_summary_now() -> ModelMemorySummary {
    // SAFETY: Queries resident weight, audio/CTC auxiliary, and expert-store byte counts.
    unsafe {
        let dense = (if TEXT_WEIGHTS_RAW.is_null() {
            0
        } else {
            weight_group_resident_bytes(TEXT_WEIGHTS_RAW)
        }) + (if !AUDIO_ENC.is_null() && nemo_audio_is_loaded(AUDIO_ENC) != 0 {
            nemo_audio_weight_bytes(AUDIO_ENC)
        } else {
            0
        }) + (if !CTC_ALIGNER.is_null() && nemo_ctc_is_loaded(CTC_ALIGNER) != 0 {
            nemo_ctc_weight_bytes(CTC_ALIGNER)
        } else {
            0
        });
        let experts = if EXPERT_STORE_RAW.is_null() {
            0
        } else {
            expert_store_bytes(EXPERT_STORE_RAW)
        };
        ModelMemorySummary {
            dense_bytes: ModelBytes::new(dense),
            expert_cache_bytes: ModelBytes::new(experts),
            required_bytes: ModelBytes::new(REQUIRED_BYTES),
        }
    }
}

/// Ensures pass-local scratch buffers hold `rows` active tokens and `logits_rows` logit rows.
unsafe fn ensure_work(rows: usize, logits_rows: usize) {
    // SAFETY: Operates on pass-local `WORK` via raw pointers on the engine thread.
    unsafe {
        let w = &raw mut WORK;
        let new_cap = workspace_cap_for(rows);
        let shrink = new_cap <= NEMO_MAX_VERIFY && (*w).cap_rows > NEMO_MAX_VERIFY;
        if rows > (*w).cap_rows || shrink {
            let old_lr = (*w).logits_rows;
            let old_logits = (*w).logits;
            (*w).logits = EMPTY_BUF;
            free_work(w);
            (*w).cap_rows = new_cap;
            (*w).q_stride = align_up(new_cap, PREFILL_Q_PAD);
            let padded_m2 = align_up(new_cap, MM_TILE_M2);
            let draft_on = ACTIVE_DRAFTS > 0;
            let x_pack_cols = if draft_on {
                NEMO_EH_DIM
            } else {
                NEMO_MAMBA_INNER
            };
            let npairs = new_cap * NEMO_TOPK;
            let max_tiles = npairs + NEMO_EXPERTS;
            let part_rows = new_cap.min(NEMO_MAX_BATCH_ROWS);
            let route_id_count = npairs.max(NEMO_MOE_LAYERS * NEMO_MAX_VERIFY * NEMO_TOPK);

            (*w).ids = work_alloc(new_cap * size_of::<i32>());
            (*w).cur = work_alloc(new_cap * NEMO_DIM * size_of::<f32>());
            (*w).normed = work_alloc(new_cap * NEMO_DIM * size_of::<f32>());
            (*w).x_pack = work_alloc(padded_m2 * x_pack_cols * size_of::<u16>());
            (*w).mamba_zxbcdt = work_alloc(new_cap * NEMO_MAMBA_IN_DIM * size_of::<f32>());
            (*w).mamba_xbc = work_alloc(new_cap * NEMO_MAMBA_CONV_DIM * size_of::<f32>());
            (*w).mamba_y = work_alloc(new_cap * NEMO_MAMBA_INNER * size_of::<f32>());
            (*w).mamba_normed = work_alloc(new_cap * NEMO_MAMBA_INNER * size_of::<f32>());
            (*w).q_raw = work_alloc(new_cap * NEMO_Q_DIM * size_of::<f32>());
            (*w).k_raw = work_alloc(new_cap * NEMO_KV_DIM * size_of::<f32>());
            (*w).v_raw = work_alloc(new_cap * NEMO_KV_DIM * size_of::<f32>());
            (*w).q_hm = work_alloc(NEMO_HEADS * (*w).q_stride * NEMO_HEAD_DIM * size_of::<u16>());
            (*w).attn_part = work_alloc(
                part_rows * NEMO_HEADS * MAX_DECODE_PARTS * DECODE_PART_FLOATS * size_of::<f32>(),
            );
            (*w).attn_out = work_alloc(new_cap * NEMO_Q_DIM * size_of::<f32>());
            (*w).shared_h = work_alloc(new_cap * NEMO_SHARED_INTER * size_of::<f32>());
            (*w).shared_out = work_alloc(new_cap * NEMO_DIM * size_of::<f32>());
            (*w).route_logits = work_alloc(new_cap * NEMO_EXPERTS * size_of::<f32>());
            (*w).route_ids = work_alloc(route_id_count * size_of::<u32>());
            (*w).route_w = work_alloc(npairs * size_of::<f32>());
            (*w).ptok = work_alloc(npairs * size_of::<i32>());
            (*w).pw = work_alloc(npairs * size_of::<f32>());
            (*w).tp = work_alloc(npairs * size_of::<i32>());
            (*w).tiles = work_alloc(max_tiles * size_of::<NemoMoeTile>());
            (*w).expert_table = work_alloc(NEMO_EXPERTS * size_of::<ExpertRef>());
            (*w).x_bf16 = work_alloc((npairs + MOE_MM_TILE) * NEMO_DIM * size_of::<u16>());
            (*w).h_bf16 = work_alloc((npairs + MOE_MM_TILE) * NEMO_MOE_INTER * size_of::<u16>());
            (*w).y_pair = work_alloc(npairs * NEMO_DIM * size_of::<f32>());
            (*w).mamba_tgt =
                work_alloc(NEMO_MAMBA_LAYERS * NEMO_MAX_BATCH_ROWS * size_of::<MambaTarget>());
            (*w).kv_tgt =
                work_alloc(NEMO_ATTN_LAYERS * NEMO_MAX_BATCH_ROWS * size_of::<KvTarget>());
            if draft_on {
                (*w).mtp_emb = work_alloc(new_cap * NEMO_DIM * size_of::<f32>());
                (*w).mtp_h = work_alloc(new_cap * NEMO_DIM * size_of::<f32>());
                (*w).mtp_eh = work_alloc(new_cap * NEMO_EH_DIM * size_of::<f32>());
                (*w).mtp_h_prev = work_alloc(NEMO_MAX_BATCH_ROWS * NEMO_DIM * size_of::<f32>());
                (*w).mtp_kv_tgt = work_alloc(NEMO_MAX_BATCH_ROWS * size_of::<KvTarget>());
                (*w).mtp_tok = work_alloc((NEMO_MTP_MAX_DRAFTS as usize + 1) * size_of::<i32>());
                (*w).mtp_argmax = work_alloc(UNEMBED_PARTS * size_of::<ArgmaxPair>());
            }
            (*w).logits = old_logits;
            (*w).logits_rows = old_lr;
        }
        if logits_rows > (*w).logits_rows {
            if !(*w).logits.obj.is_null() {
                gpu_mark_to_free(&raw mut (*w).logits);
            }
            (*w).logits = work_alloc(logits_rows * LOGITS_BYTES);
            (*w).logits_rows = logits_rows;
        }
    }
}

/// Allocates pre-verify Mamba-2 backups, `zxbcdt` rollback storage, and MTP hidden states.
unsafe fn ensure_verify_work(rows: usize) {
    // SAFETY: Operates on pass-local `WORK` via raw pointers on the engine thread.
    unsafe {
        let w = &raw mut WORK;
        let need = rows.max(NEMO_MAX_VERIFY);
        if (*w).verify_conv.obj.is_null() {
            (*w).verify_conv = work_alloc(CONV_TOTAL_BYTES);
        }
        if (*w).verify_ssm.obj.is_null() {
            (*w).verify_ssm = work_alloc(SSM_TOTAL_BYTES);
        }
        if need > (*w).verify_cap {
            if !(*w).verify_zxbcdt.obj.is_null() {
                gpu_mark_to_free(&raw mut (*w).verify_zxbcdt);
            }
            if !(*w).verify_hidden.obj.is_null() {
                gpu_mark_to_free(&raw mut (*w).verify_hidden);
            }
            (*w).verify_zxbcdt =
                work_alloc(NEMO_MAMBA_LAYERS * need * NEMO_MAMBA_IN_DIM * size_of::<f32>());
            if ACTIVE_DRAFTS > 0 {
                (*w).verify_hidden = work_alloc(need * NEMO_DIM * size_of::<f32>());
            }
            (*w).verify_cap = need;
        }
    }
}

/// Reserves minimum memory for up to `rows` tokens, halving down to 1 on tight prompt prefills.
unsafe fn prepare_rows(rows: usize, prompt: bool, verify: bool) -> usize {
    // SAFETY: Holds no Rust references across `memory_set_minimum` or `model_sync`.
    unsafe {
        if !prompt
            && !verify
            && !WORK_SLOT.is_null()
            && rows == PREPARE_PREV_ROWS
            && (*WORK_SLOT).payload == PREPARE_PREV_PAYLOAD
        {
            return rows;
        }
        if WORK_SLOT.is_null() || TEXT_WEIGHTS_RAW.is_null() || EXPERT_STORE_RAW.is_null() {
            return rows;
        }
        let mut candidate = if prompt && rows > PREFILL_CHUNK {
            PREFILL_CHUNK
        } else {
            rows
        };
        loop {
            let fixed = (*WORK_SLOT).payload.saturating_sub(work_resizable_bytes());
            expert_store_set_pass_rows(EXPERT_STORE_RAW, candidate as c_int);
            let required = weight_group_required_bytes(TEXT_WEIGHTS_RAW)
                + fixed
                + estimate_work_bytes(candidate)
                + if verify {
                    estimate_verify_bytes(candidate)
                } else {
                    0
                }
                + expert_store_minimum_bytes(EXPERT_STORE_RAW, NEMO_MOE_LAYERS as c_int);
            let mode = if candidate > 1 && prompt {
                MemoryAdmission::Workspace
            } else {
                MemoryAdmission::Required
            };
            if memory_set_minimum((*WORK_SLOT).account, required, mode) != 0 {
                PREPARE_PREV_ROWS = if prompt || verify { 0 } else { rows };
                PREPARE_PREV_PAYLOAD = (*WORK_SLOT).payload;
                return candidate;
            }
            if !prompt || candidate == 1 {
                return 0;
            }
            candidate = candidate.div_ceil(2);
            if WORK.cap_rows > candidate {
                model_sync();
                free_work(&raw mut WORK);
            }
        }
    }
}

// ---- Expert store holds and address tables ----

/// Releases all individual expert holds and whole-layer holds owned by the active pass.
unsafe fn held_release_all() {
    // SAFETY: Releases pass-local `HELD` and `HELD_LAYERS` after GPU completion.
    unsafe {
        let store = EXPERT_STORE_RAW;
        if store.is_null() {
            return;
        }
        let h = &raw mut HELD;
        if (*h).n != 0 {
            expert_store_release(
                store,
                (*h).layer,
                (&raw const (*h).experts).cast::<c_int>(),
                (*h).n,
            );
            (*h).n = 0;
        }
        let mask = HELD_LAYERS;
        if mask != 0 {
            for m in 0..NEMO_MOE_LAYERS {
                if (mask & (1u32 << m)) != 0 {
                    expert_store_release_layer(store, m as c_int);
                }
            }
            HELD_LAYERS = 0;
        }
    }
}

/// Holds `experts` of MoE layer `m` in memory until the GPU pass completes.
unsafe fn hold_experts(m: usize, experts: &[c_int]) {
    // SAFETY: `experts.len() <= NEMO_EXPERTS`; updates pass-local `HELD`.
    unsafe {
        let h = &raw mut HELD;
        if (*h).n != 0 {
            let prev = (*h).layer;
            die_msg(&format!(
                "nemotron: experts of MoE layer {prev} are still held"
            ));
        }
        expert_store_hold(
            EXPERT_STORE_RAW,
            m as c_int,
            experts.as_ptr(),
            experts.len() as c_int,
        );
        (*h).layer = m as c_int;
        (*h).n = experts.len() as c_int;
        ptr::copy_nonoverlapping(
            experts.as_ptr(),
            (&raw mut (*h).experts).cast::<c_int>(),
            experts.len(),
        );
    }
}

/// Holds all 128 experts of MoE layer `m` once for the open GPU command buffer.
unsafe fn hold_layer_if_needed(m: usize) {
    // SAFETY: Tracks bit `m` inside pass-local `HELD_LAYERS`.
    unsafe {
        let bit = 1u32 << m;
        if (HELD_LAYERS & bit) == 0 {
            expert_store_hold_layer(EXPERT_STORE_RAW, m as c_int);
            HELD_LAYERS |= bit;
        }
    }
}

/// Rebuilds MoE layer `m`'s resident expert address table whenever `generation` changes.
unsafe fn refresh_layer_table(m: usize, generation: u64) {
    // SAFETY: `LAYER_TABLE[m]` holds `NEMO_EXPERTS` `ExpertRef` records while layer `m` is held.
    unsafe {
        let gen_ptr = (&raw mut LAYER_TABLE_GEN).cast::<u64>().add(m);
        if *gen_ptr == generation {
            return;
        }
        let tbl = *(&raw const LAYER_TABLE).cast::<Buf>().add(m);
        let refs = tbl.ptr.cast::<ExpertRef>();
        for e in 0..NEMO_EXPERTS {
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh: c_int = 0;
            let b = expert_store_get_buffer(
                EXPERT_STORE_RAW,
                m as c_int,
                e as c_int,
                at.as_mut_ptr(),
                &raw mut fresh,
            );
            if b.is_null() {
                die_msg(&format!(
                    "nemotron: reachable MoE layer {m} expert {e} has no slot"
                ));
            }
            let base = (*b).address + u64::from((*b).off);
            *refs.add(e) = ExpertRef {
                w_up: base + u64::from(at[0]),
                s_up: base + u64::from(at[1]),
                w_down: base + u64::from(at[2]),
                s_down: base + u64::from(at[3]),
            };
        }
        *gen_ptr = generation;
    }
}

/// Fills `WORK.expert_table` for active experts `need` and declares reads on fresh slots.
unsafe fn fill_streaming_table(cmd: *mut GpuCommandBuffer, m: usize, need: &[c_int]) {
    // SAFETY: Every expert in `need` is held and ready in `EXPERT_STORE_RAW`.
    unsafe {
        let refs = WORK.expert_table.ptr.cast::<ExpertRef>();
        for &e_i in need {
            let e = e_i as usize;
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh: c_int = 0;
            let b = expert_store_get_buffer(
                EXPERT_STORE_RAW,
                m as c_int,
                e_i,
                at.as_mut_ptr(),
                &raw mut fresh,
            );
            if b.is_null() {
                die_msg(&format!(
                    "nemotron: held MoE layer {m} expert {e} has no slot"
                ));
            }
            let base = (*b).address + u64::from((*b).off);
            *refs.add(e) = ExpertRef {
                w_up: base + u64::from(at[0]),
                s_up: base + u64::from(at[1]),
                w_down: base + u64::from(at[2]),
                s_down: base + u64::from(at[3]),
            };
            if fresh != 0 {
                gpu_declare_read(cmd, b);
            }
        }
    }
}

/// Credits each decoded row's top `NEAR_MISSES` unselected experts in MoE layer `m`.
unsafe fn credit_near_misses(m: usize, rows: usize, used: &[u8; NEMO_EXPERTS]) {
    // SAFETY: Reads finished `WORK.route_logits` and resident `router_bias`.
    unsafe {
        let bias = (*(&raw const MOE_LAYERS).cast::<MoeLayer>().add(m))
            .router_bias
            .ptr
            .cast::<f32>();
        let logits_base = WORK.route_logits.ptr.cast::<f32>();
        let mut list: [c_int; NEMO_EXPERTS] = [0; NEMO_EXPERTS];
        let mut n = 0usize;
        let mut listed = [0u8; NEMO_EXPERTS];

        for r in 0..rows {
            let lg = logits_base.add(r * NEMO_EXPERTS);
            let mut key = [0.0f32; NEMO_EXPERTS];
            for (e, slot) in key.iter_mut().enumerate() {
                *slot = 1.0f32 / (1.0f32 + (-*lg.add(e)).exp()) + *bias.add(e);
            }
            let mut top = [0usize; NEAR_MISSES];
            let mut nt = 0usize;
            for e in 0..NEMO_EXPERTS {
                if used[e] != 0
                    || (nt == NEAR_MISSES
                        && key[e].partial_cmp(&key[top[nt - 1]]) != Some(Ordering::Greater))
                {
                    continue;
                }
                let mut k = if nt < NEAR_MISSES {
                    let prev = nt;
                    nt += 1;
                    prev
                } else {
                    nt - 1
                };
                while k > 0 && key[e] > key[top[k - 1]] {
                    top[k] = top[k - 1];
                    k -= 1;
                }
                top[k] = e;
            }
            for &winner in &top[..nt] {
                if listed[winner] == 0 {
                    listed[winner] = 1;
                    list[n] = winner as c_int;
                    n += 1;
                }
            }
        }
        expert_store_credit_near_misses(EXPERT_STORE_RAW, m as c_int, list.as_ptr(), n as c_int);
    }
}

/// Maps an `ExpertPlace` location to its public route-inspection source code.
const fn place_to_source(place: ExpertPlace) -> u8 {
    match place {
        ExpertPlace::InMemory => ROUTE_SOURCE_MEMORY,
        ExpertPlace::ReadAhead => ROUTE_SOURCE_AHEAD,
        ExpertPlace::BeingReadAhead => ROUTE_SOURCE_LATE,
        ExpertPlace::OnSsd => ROUTE_SOURCE_SSD,
    }
}

/// Records hit counts, expert-store uses, and route history for resident fast-path MoE layers.
unsafe fn flush_fast_layers(fast_moe: &mut [u8; NEMO_MOE_LAYERS], rows: usize) {
    // SAFETY: Called after `model_sync()` so GPU-written `WORK.route_ids` are visible on CPU.
    unsafe {
        let st = expert_stats();
        let store = EXPERT_STORE_RAW;
        let rids_all = WORK.route_ids.ptr.cast::<u32>();
        let step_now = ROUTE_STEPS;
        let step_base = (&raw mut ROUTE_STEP).cast::<[u64; NEMO_MOE_LAYERS]>();
        let id_base = (&raw mut ROUTE_ID).cast::<[[u16; NEMO_TOPK]; NEMO_MOE_LAYERS]>();
        let from_base = (&raw mut ROUTE_FROM).cast::<[[u8; NEMO_TOPK]; NEMO_MOE_LAYERS]>();

        for (m, flag) in fast_moe.iter_mut().enumerate() {
            if *flag == 0 {
                continue;
            }
            *flag = 0;
            let rids = rids_all.add(m * rows * NEMO_TOPK);
            let mut used = [0u8; NEMO_EXPERTS];
            let mut need: [c_int; NEMO_EXPERTS] = [0; NEMO_EXPERTS];
            let mut nn = 0usize;
            for r in 0..rows {
                for k in 0..NEMO_TOPK {
                    let e = *rids.add(r * NEMO_TOPK + k);
                    if e as usize >= NEMO_EXPERTS {
                        die_msg(&format!("nemotron: router selected expert {e}"));
                    }
                    used[e as usize] = 1;
                    let place = expert_store_locate(store, m as c_int, e as c_int);
                    if place == ExpertPlace::ReadAhead {
                        (*st).row_ahead += 1;
                    } else {
                        (*st).row_own += 1;
                    }
                    if r < ROUTE_DECODE_CAP {
                        (*id_base.add(r))[m][k] = e as u16;
                        (*from_base.add(r))[m][k] = if place == ExpertPlace::ReadAhead {
                            ROUTE_SOURCE_AHEAD
                        } else {
                            ROUTE_SOURCE_MEMORY
                        };
                        (*step_base.add(r))[m] = step_now;
                    }
                }
            }
            for (e, &u) in used.iter().enumerate() {
                if u != 0 {
                    need[nn] = e as c_int;
                    nn += 1;
                }
            }
            (*st).row_unique += nn as u64;
            expert_store_count_use(store, m as c_int, need.as_ptr(), nn as c_int);
        }
    }
}

/// Starts background read-ahead for all 128 experts of MoE layer `m` during bulk prefills.
unsafe fn prefetch_all_layer_experts(m: usize) {
    let mut all: [c_int; NEMO_EXPERTS] = [0; NEMO_EXPERTS];
    for (e, slot) in all.iter_mut().enumerate() {
        *slot = e as c_int;
    }
    // SAFETY: `EXPERT_STORE_RAW` is live and `m < NEMO_MOE_LAYERS`.
    unsafe {
        expert_store_read_ahead(
            EXPERT_STORE_RAW,
            m as c_int,
            all.as_ptr(),
            NEMO_EXPERTS as c_int,
            BULK_PREFETCH_INFLIGHT,
        );
    }
}

// ---- State and snapshot management ----

/// Returns the byte length of one rolling snapshot payload.
unsafe fn snap_rolling_bytes() -> usize {
    // SAFETY: Reads `ACTIVE_DRAFTS` on the engine thread.
    unsafe {
        if ACTIVE_DRAFTS > 0 {
            SNAP_MTP_ROLLING_BYTES
        } else {
            SNAP_ROLLING_BYTES
        }
    }
}

/// Returns the fixed GPU rolling-state bytes owned by one `NemoState`.
pub(super) fn state_rolling_bytes() -> usize {
    // SAFETY: Reads `ACTIVE_DRAFTS` and calls pure page-rounding helper.
    unsafe {
        let mut bytes =
            gpu_round_up_to_pages(CONV_TOTAL_BYTES) + gpu_round_up_to_pages(SSM_TOTAL_BYTES);
        if ACTIVE_DRAFTS > 0 {
            bytes += gpu_round_up_to_pages(LAST_HIDDEN_BYTES);
        }
        bytes
    }
}

/// Builds the paged KV layout for 6 backbone attention layers plus optional MTP layer 0.
unsafe fn kv_page_layout() -> KvPageLayout {
    // SAFETY: Reads `ACTIVE_DRAFTS` and `OPT.ctx` initialized at load time.
    unsafe {
        let layers = NEMO_ATTN_LAYERS + usize::from(ACTIVE_DRAFTS > 0);
        let slices = layers * NEMO_KV_SLICES_PER_LAYER;
        let slice_bytes = NEMO_KV_PAGE_TOKENS * KV_HEAD_ROW_BYTES;
        let ctx_u = OPT.ctx.max(0) as usize;
        let max_pages = ctx_u.div_ceil(NEMO_KV_PAGE_TOKENS) as c_int;
        let table_growth = StateGrowthPolicy {
            start_cap: KV_TABLE_START_PAGES,
            factor: KV_TABLE_GROW_FACTOR,
            max_step: KV_TABLE_MAX_GROW_PAGES,
            align: KV_TABLE_ALIGN_PAGES,
            max_cap: max_pages,
        };
        kv_page_layout_init(
            NEMO_KV_PAGE_TOKENS as c_int,
            slice_bytes,
            slices as c_int,
            table_growth,
        )
    }
}

/// Ensures KV pages covering `[pos, pos + count)` are allocated and privately owned.
unsafe fn state_prepare_write(s: *mut NemoState, pos: c_int, count: c_int) {
    if count <= 0 {
        return;
    }
    // SAFETY: Caller supplies a live `NemoState`; syncs GPU only when CoW/growth requires it.
    unsafe {
        let end = pos + count;
        if pos < 0 || end > OPT.ctx {
            let ctx = OPT.ctx;
            die_msg(&format!(
                "nemotron: sequence length {end} exceeds context limit {ctx}"
            ));
        }
        if kv_page_table_needs_sync(&raw const (*s).kv, pos, count) == 0 {
            return;
        }
        model_sync();
        if kv_page_table_prepare_write(&raw mut (*s).kv, pos, count) == 0 {
            die_msg(&format!(
                "nemotron: out of memory growing KV cache to {end} tokens"
            ));
        }
    }
}

/// Allocates a new empty `NemoState`, or returns null when memory does not fit.
pub(super) unsafe extern "C" fn nemo_state_new() -> *mut ModelState {
    // SAFETY: Allocates zeroed `NemoState` on the C heap and initializes its GPU buffers.
    unsafe {
        let s = c_alloc_zeroed::<NemoState>(1);
        let layout = kv_page_layout();
        kv_page_table_init(
            &raw mut (*s).kv,
            kv_page_backend_gpu(GPU, &raw mut STATE_SLOT),
            &raw const layout,
        );
        (*s).conv_state = state_try_alloc(CONV_TOTAL_BYTES);
        (*s).ssm_state = if (*s).conv_state.obj.is_null() {
            EMPTY_BUF
        } else {
            state_try_alloc(SSM_TOTAL_BYTES)
        };
        let draft_on = ACTIVE_DRAFTS > 0;
        if !(*s).ssm_state.obj.is_null() && draft_on {
            (*s).last_hidden = state_try_alloc(LAST_HIDDEN_BYTES);
        }
        let rolling_ok =
            !(*s).ssm_state.obj.is_null() && (!draft_on || !(*s).last_hidden.obj.is_null());
        if !rolling_ok {
            if !(*s).conv_state.obj.is_null() {
                gpu_free(&raw mut (*s).conv_state);
            }
            if !(*s).ssm_state.obj.is_null() {
                gpu_free(&raw mut (*s).ssm_state);
            }
            if !(*s).last_hidden.obj.is_null() {
                gpu_free(&raw mut (*s).last_hidden);
            }
            kv_page_table_free(&raw mut (*s).kv);
            libc::free(s.cast::<c_void>());
            return ptr::null_mut();
        }
        ptr::write_bytes((*s).conv_state.ptr, 0, CONV_TOTAL_BYTES);
        ptr::write_bytes((*s).ssm_state.ptr, 0, SSM_TOTAL_BYTES);
        if !(*s).last_hidden.obj.is_null() {
            ptr::write_bytes((*s).last_hidden.ptr, 0, LAST_HIDDEN_BYTES);
        }
        s.cast::<ModelState>()
    }
}

/// Frees a `NemoState` and defers release of its GPU buffers.
pub(super) unsafe extern "C" fn nemo_state_free(ms: *mut ModelState) {
    let s = ms.cast::<NemoState>();
    if s.is_null() {
        return;
    }
    // SAFETY: Caller hands over ownership of `s` previously returned by `nemo_state_new`.
    unsafe {
        kv_page_table_free(&raw mut (*s).kv);
        if !(*s).conv_state.obj.is_null() {
            gpu_mark_to_free(&raw mut (*s).conv_state);
        }
        if !(*s).ssm_state.obj.is_null() {
            gpu_mark_to_free(&raw mut (*s).ssm_state);
        }
        if !(*s).last_hidden.obj.is_null() {
            gpu_mark_to_free(&raw mut (*s).last_hidden);
        }
        libc::free(s.cast::<c_void>());
    }
}

/// Returns the proportional byte footprint of `ms` (or a fresh state when null) at `positions`.
unsafe extern "C" fn nemo_state_bytes(ms: *const ModelState, positions: c_int) -> usize {
    let s = ms.cast::<NemoState>();
    // SAFETY: Queries KV page accounting without mutating state.
    unsafe {
        let layout = kv_page_layout();
        let backend = kv_page_backend_gpu(GPU, &raw mut STATE_SLOT);
        let kv_ptr = if s.is_null() {
            ptr::null()
        } else {
            &raw const (*s).kv
        };
        kv_page_table_bytes(kv_ptr, &raw const backend, &raw const layout, positions)
            + state_rolling_bytes()
    }
}

/// Returns extra bytes allocated when copying `positions` tokens from `src_ms` to `target_positions`.
unsafe extern "C" fn nemo_state_copy_bytes(
    src_ms: *const ModelState,
    positions: c_int,
    target_positions: c_int,
) -> usize {
    let src = src_ms.cast::<NemoState>();
    // SAFETY: Caller supplies a live source state. Lag-1 MTP writes touch `positions - 1`.
    unsafe {
        let shared_pos = if ACTIVE_DRAFTS > 0 && positions > 0 {
            positions - 1
        } else {
            positions
        };
        kv_page_table_fork_delta_bytes(&raw const (*src).kv, shared_pos, target_positions)
            + state_rolling_bytes()
    }
}

/// Writes paged KV state regions (24 backbone plus 4 lag-1 MTP when drafting).
unsafe extern "C" fn nemo_write_state_regions(
    ms: *mut ModelState,
    keep: c_int,
    positions: c_int,
    fill: c_int,
    out: *mut StateRegion,
) -> c_int {
    let s = ms.cast::<NemoState>();
    // SAFETY: Caller supplies a live state and writable `out` array for up to 28 regions.
    unsafe {
        let cap_tokens = (*s).kv.npages * (NEMO_KV_PAGE_TOKENS as c_int);
        if positions < 0 || keep < 0 || keep > positions || (fill == 0 && positions > cap_tokens) {
            die_msg(&format!(
                "nemotron: invalid state regions for {keep}..{positions} positions"
            ));
        }
        model_sync();
        if fill != 0 {
            if keep == 0 {
                if kv_page_table_reset_writable(&raw mut (*s).kv, positions) == 0 {
                    die_msg(&format!(
                        "nemotron: out of memory sizing state to {positions} tokens"
                    ));
                }
            } else {
                if keep > cap_tokens {
                    die_msg(&format!(
                        "nemotron: kept prefix {keep} exceeds state pages {cap_tokens}"
                    ));
                }
                if positions > keep {
                    let write_from = if ACTIVE_DRAFTS > 0 && keep > 0 {
                        keep - 1
                    } else {
                        keep
                    };
                    if kv_page_table_prepare_write(
                        &raw mut (*s).kv,
                        write_from,
                        positions - write_from,
                    ) == 0
                    {
                        die_msg(&format!(
                            "nemotron: out of memory extending state from {keep} to {positions} tokens"
                        ));
                    }
                }
            }
        }
        let slice_bytes = (*s).kv.layout.slice_bytes;
        let host_ptrs = (*s).kv.host_ptrs.cast::<c_void>();
        let mut n = 0usize;
        for a in 0..NEMO_ATTN_LAYERS {
            let base = (a * NEMO_KV_SLICES_PER_LAYER) * slice_bytes;
            for h in 0..NEMO_KV_HEADS {
                *out.add(n) = StateRegion {
                    data: host_ptrs,
                    unit: KV_HEAD_ROW_BYTES as u32,
                    ratio: 1,
                    guard: 0,
                    lag: 0,
                    page_rows: NEMO_KV_PAGE_TOKENS as u32,
                    page_offset: base + h * slice_bytes,
                };
                n += 1;
                *out.add(n) = StateRegion {
                    data: host_ptrs,
                    unit: KV_HEAD_ROW_BYTES as u32,
                    ratio: 1,
                    guard: 0,
                    lag: 0,
                    page_rows: NEMO_KV_PAGE_TOKENS as u32,
                    page_offset: base + (NEMO_KV_HEADS + h) * slice_bytes,
                };
                n += 1;
            }
        }
        if ACTIVE_DRAFTS > 0 {
            let base = (NEMO_ATTN_LAYERS * NEMO_KV_SLICES_PER_LAYER) * slice_bytes;
            for h in 0..NEMO_KV_HEADS {
                *out.add(n) = StateRegion {
                    data: host_ptrs,
                    unit: KV_HEAD_ROW_BYTES as u32,
                    ratio: 1,
                    guard: 0,
                    lag: 1,
                    page_rows: NEMO_KV_PAGE_TOKENS as u32,
                    page_offset: base + h * slice_bytes,
                };
                n += 1;
                *out.add(n) = StateRegion {
                    data: host_ptrs,
                    unit: KV_HEAD_ROW_BYTES as u32,
                    ratio: 1,
                    guard: 0,
                    lag: 1,
                    page_rows: NEMO_KV_PAGE_TOKENS as u32,
                    page_offset: base + (NEMO_KV_HEADS + h) * slice_bytes,
                };
                n += 1;
            }
        }
        n as c_int
    }
}

/// Forks complete KV prefix pages from `src_ms` into `dst_ms` via copy-on-write.
unsafe extern "C" fn nemo_state_copy(
    dst_ms: *mut ModelState,
    src_ms: *const ModelState,
    positions: c_int,
) {
    if dst_ms.cast_const() == src_ms {
        die_msg("nemotron: cannot copy a state onto itself");
    }
    let dst = dst_ms.cast::<NemoState>();
    let src = src_ms.cast::<NemoState>();
    // SAFETY: Syncs prior GPU work before sharing page-table references between distinct states.
    unsafe {
        model_sync();
        if kv_page_table_fork(&raw mut (*dst).kv, &raw const (*src).kv, positions) == 0 {
            die_msg(&format!(
                "nemotron: out of memory forking KV cache at {positions} tokens"
            ));
        }
    }
}

/// Captures rolling Mamba-2 states (and optional MTP `last_hidden` and logits) at `pos`.
unsafe extern "C" fn nemo_snapshot_take(
    ms: *mut ModelState,
    pos: c_int,
    lg: *const c_float,
) -> *mut ModelSnapshot {
    let s = ms.cast::<NemoState>();
    // SAFETY: Syncs GPU work so unified-memory rolling buffers are coherent on CPU.
    unsafe {
        model_sync();
        let rbytes = snap_rolling_bytes();
        let x = c_alloc_zeroed::<NemoSnapshot>(1);
        let rows_ptr = memory_host_alloc_required(&raw mut STATE_SLOT, rbytes).cast::<u8>();
        *x = NemoSnapshot {
            pos,
            rows: rows_ptr,
            logits: ptr::null_mut(),
        };
        ptr::copy_nonoverlapping((*s).conv_state.ptr, rows_ptr, CONV_TOTAL_BYTES);
        ptr::copy_nonoverlapping(
            (*s).ssm_state.ptr,
            rows_ptr.add(CONV_TOTAL_BYTES),
            SSM_TOTAL_BYTES,
        );
        if ACTIVE_DRAFTS > 0 {
            ptr::copy_nonoverlapping(
                (*s).last_hidden.ptr,
                rows_ptr.add(SNAP_ROLLING_BYTES),
                LAST_HIDDEN_BYTES,
            );
        }
        if !lg.is_null() {
            let lg_dst =
                memory_host_alloc_required(&raw mut STATE_SLOT, LOGITS_BYTES).cast::<f32>();
            ptr::copy_nonoverlapping(lg, lg_dst, NEMO_VOCAB);
            (*x).logits = lg_dst;
        }
        x.cast::<ModelSnapshot>()
    }
}

/// Restores rolling Mamba-2 states (and optional MTP `last_hidden`) from `mx` into `ms`.
unsafe extern "C" fn nemo_snapshot_restore(ms: *mut ModelState, mx: *const ModelSnapshot) {
    let s = ms.cast::<NemoState>();
    let x = mx.cast::<NemoSnapshot>();
    // SAFETY: Syncs GPU work before overwriting unified-memory rolling buffers.
    unsafe {
        model_sync();
        let rows_ptr = (*x).rows;
        ptr::copy_nonoverlapping(rows_ptr, (*s).conv_state.ptr, CONV_TOTAL_BYTES);
        ptr::copy_nonoverlapping(
            rows_ptr.add(CONV_TOTAL_BYTES),
            (*s).ssm_state.ptr,
            SSM_TOTAL_BYTES,
        );
        if ACTIVE_DRAFTS > 0 {
            ptr::copy_nonoverlapping(
                rows_ptr.add(SNAP_ROLLING_BYTES),
                (*s).last_hidden.ptr,
                LAST_HIDDEN_BYTES,
            );
        }
        (*s).pos = (*x).pos;
    }
}

/// Frees a snapshot and its accounted host buffers.
pub(super) unsafe extern "C" fn nemo_snapshot_free(mx: *mut ModelSnapshot) {
    let x = mx.cast::<NemoSnapshot>();
    if x.is_null() {
        return;
    }
    // SAFETY: Caller transfers ownership of `x` created by `nemo_snapshot_take` or `nemo_snapshot_new_empty`.
    unsafe {
        memory_host_free(&raw mut STATE_SLOT, (*x).rows.cast::<c_void>());
        memory_host_free(&raw mut STATE_SLOT, (*x).logits.cast::<c_void>());
        libc::free(x.cast::<c_void>());
    }
}

/// Returns the byte footprint of one snapshot with or without saved logits.
unsafe extern "C" fn nemo_snapshot_bytes(with_logits: c_int) -> usize {
    // SAFETY: Reads `ACTIVE_DRAFTS` on the engine thread.
    unsafe { snap_rolling_bytes() + if with_logits != 0 { LOGITS_BYTES } else { 0 } }
}

/// Returns saved vocabulary logits inside `mx`, or null when absent.
pub(super) unsafe extern "C" fn nemo_snapshot_logits(mx: *const ModelSnapshot) -> *const c_float {
    // SAFETY: Caller supplies a live `ModelSnapshot`.
    unsafe { (*mx.cast::<NemoSnapshot>()).logits }
}

/// Writes serialized parts and integer metadata for snapshot `mx`, or live state `ms` at `pos`.
unsafe extern "C" fn nemo_write_snapshot_parts(
    mx: *mut ModelSnapshot,
    ms: *mut ModelState,
    pos: c_int,
    out: *mut SnapshotPart,
    meta: *mut i32,
    nmeta: *mut c_int,
) -> c_int {
    // SAFETY: Syncs GPU work so live state buffers are safe to read/write when `mx` is null.
    unsafe {
        model_sync();
        let x = mx.cast::<NemoSnapshot>();
        let s = ms.cast::<NemoState>();
        *nmeta = 1;
        let mut n = 0usize;
        if !x.is_null() {
            *meta = (*x).pos;
            *out.add(n) = SnapshotPart {
                data: (*x).rows.cast::<c_void>(),
                bytes: snap_rolling_bytes(),
            };
            n += 1;
            if !(*x).logits.is_null() {
                *out.add(n) = SnapshotPart {
                    data: (*x).logits.cast::<c_void>(),
                    bytes: LOGITS_BYTES,
                };
                n += 1;
            }
            return n as c_int;
        }
        if (*s).pos != pos {
            return -1;
        }
        *meta = pos;
        *out.add(n) = SnapshotPart {
            data: (*s).conv_state.ptr.cast::<c_void>(),
            bytes: CONV_TOTAL_BYTES,
        };
        n += 1;
        *out.add(n) = SnapshotPart {
            data: (*s).ssm_state.ptr.cast::<c_void>(),
            bytes: SSM_TOTAL_BYTES,
        };
        n += 1;
        if ACTIVE_DRAFTS > 0 {
            *out.add(n) = SnapshotPart {
                data: (*s).last_hidden.ptr.cast::<c_void>(),
                bytes: LAST_HIDDEN_BYTES,
            };
            n += 1;
        }
        n as c_int
    }
}

/// Allocates an empty snapshot matching serialized metadata `meta[..nmeta]`.
unsafe extern "C" fn nemo_snapshot_new_empty(
    meta: *const i32,
    nmeta: c_int,
    with_logits: c_int,
) -> *mut ModelSnapshot {
    // SAFETY: Reads `meta[0]` only when `nmeta == 1`.
    unsafe {
        if nmeta != 1 || *meta < 0 {
            return ptr::null_mut();
        }
        let x = c_alloc_zeroed::<NemoSnapshot>(1);
        *x = NemoSnapshot {
            pos: *meta,
            rows: memory_host_alloc_required(&raw mut STATE_SLOT, snap_rolling_bytes())
                .cast::<u8>(),
            logits: if with_logits != 0 {
                memory_host_alloc_required(&raw mut STATE_SLOT, LOGITS_BYTES).cast::<f32>()
            } else {
                ptr::null_mut()
            },
        };
        x.cast::<ModelSnapshot>()
    }
}

// ---- GPU dispatch helpers ----

/// Selects split-K reduction factor for narrow BF16 matrix-vector projections.
const fn pick_bf16_split(n: usize, k: usize) -> u32 {
    if n < BF16_MV_SPLIT_SMALL_N && k >= BF16_MV_SPLIT_MIN_K {
        BF16_MV_SPLIT_FACTOR
    } else {
        1
    }
}

/// Dispatches a BF16 linear projection skipping buffer index 1 to match `kernels.metal`.
unsafe fn run_bf16_linear(
    c: *mut GpuCommandBuffer,
    w: *const Buf,
    x: *const Buf,
    x_off: usize,
    y: *const Buf,
    shape: LinearShape,
    round: bool,
) {
    let round_u = u32::from(round);
    // SAFETY: Caller supplies an active command buffer and validly sized GPU buffers.
    unsafe {
        if shape.m == 1 {
            let split = pick_bf16_split(shape.n, shape.k);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let p = MvParam {
                n: shape.n as u32,
                k: shape.k as u32,
                group_rows: shape.n as u32,
                group_k: 0,
                round: round_u,
                split,
            };
            gpu_select_kernel(c, KERNELS.mv_bf16);
            gpu_bind_buffer(c, 0, w, 0);
            gpu_bind_buffer(c, 2, x, x_off);
            gpu_bind_buffer(c, 3, y, 0);
            gpu_copy_bytes(c, 4, (&raw const p).cast::<c_void>(), size_of::<MvParam>());
            gpu_run_kernel(
                c,
                (shape.n as u32).div_ceil(rows_per_tg),
                1,
                1,
                BF16_MV_THREADS,
                1,
                1,
            );
        } else if shape.m <= NEMO_MAX_BATCH_ROWS {
            let split = pick_bf16_split(shape.n, shape.k);
            let rows_per_tg = (BF16_MV_SGS / split) * BF16_MV_ROWS_PER_SG;
            let p = MvmParam {
                mv: MvParam {
                    n: shape.n as u32,
                    k: shape.k as u32,
                    group_rows: shape.n as u32,
                    group_k: 0,
                    round: round_u,
                    split,
                },
                m: shape.m as u32,
                lda: shape.k as u32,
                ldy: shape.n as u32,
            };
            gpu_select_kernel(c, KERNELS.mvm_bf16);
            gpu_bind_buffer(c, 0, w, 0);
            gpu_bind_buffer(c, 2, x, x_off);
            gpu_bind_buffer(c, 3, y, 0);
            gpu_copy_bytes(c, 4, (&raw const p).cast::<c_void>(), size_of::<MvmParam>());
            gpu_run_kernel(
                c,
                (shape.n as u32).div_ceil(rows_per_tg),
                1,
                1,
                BF16_MV_THREADS,
                1,
                1,
            );
        } else {
            let p = MmParam {
                m: shape.m as u32,
                n: shape.n as u32,
                k: shape.k as u32,
                round: round_u,
                lda: shape.k as u32,
                ldy: shape.n as u32,
            };
            gpu_select_kernel(c, KERNELS.mm_bf16);
            gpu_bind_buffer(c, 0, w, 0);
            gpu_bind_buffer(c, 2, x, x_off);
            gpu_bind_buffer(c, 3, y, 0);
            gpu_copy_bytes(c, 4, (&raw const p).cast::<c_void>(), size_of::<MmParam>());
            let tiles_n = shape.n.div_ceil(MM_TILE_N) as u32;
            let tiles_m = shape.m.div_ceil(MM_TILE_M) as u32;
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Dispatches RMSNorm over `rows` rows of width `NEMO_DIM` with BF16 rounding.
unsafe fn run_rmsnorm(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    x_off: usize,
    w: *const Buf,
    y: *const Buf,
    rows: usize,
) {
    let p = NormParam {
        dim: NEMO_DIM as u32,
        round: 1,
        eps: RMS_EPS,
    };
    // SAFETY: Caller supplies valid buffers and active command buffer.
    unsafe {
        gpu_select_kernel(c, KERNELS.rmsnorm);
        gpu_bind_buffer(c, 0, x, x_off);
        gpu_bind_buffer(c, 1, w, 0);
        gpu_bind_buffer(c, 2, y, 0);
        gpu_copy_bytes(
            c,
            3,
            (&raw const p).cast::<c_void>(),
            size_of::<NormParam>(),
        );
        gpu_run_kernel(c, rows as u32, 1, 1, ROW_THREADS, 1, 1);
    }
}

/// Packs FP32 activations `[rows, cols]` into BF16 `WORK.x_pack` padded to `MM_TILE_M2` rows.
unsafe fn run_pack_bf16(c: *mut GpuCommandBuffer, x: *const Buf, rows: usize, cols: usize) {
    let padded = align_up(rows, MM_TILE_M2) as u32;
    let cols4 = (cols / VEC4_WIDTH) as u32;
    let rc = [rows as u32, padded, cols4];
    // SAFETY: `WORK.x_pack` is allocated for `padded * x_pack_cols` BF16 elements.
    unsafe {
        gpu_select_kernel(c, KERNELS.pack_bf16);
        gpu_bind_buffer(c, 0, x, 0);
        gpu_bind_buffer(c, 1, &raw const WORK.x_pack, 0);
        gpu_copy_bytes(c, 2, rc.as_ptr().cast::<c_void>(), size_of::<[u32; 3]>());
        gpu_run_kernel(
            c,
            cols4.div_ceil(PACK_THREADS),
            padded,
            1,
            PACK_THREADS,
            1,
            1,
        );
    }
}

/// Dispatches one per-tensor FP8 linear projection with optional activation and residual add.
unsafe fn run_fp8_linear(
    c: *mut GpuCommandBuffer,
    lin: *const Fp8Lin,
    x: *const Buf,
    call: Fp8Call,
) {
    // SAFETY: Caller supplies valid FP8 weight descriptor, buffers, and command buffer.
    unsafe {
        let p = Fp8LinParam {
            m: call.m as u32,
            n: (*lin).n as u32,
            k: (*lin).k as u32,
            act: call.act,
            has_res: u32::from(!call.res.is_null()),
            round: 1,
            scale: (*lin).scale,
        };
        let res_buf = if call.res.is_null() { x } else { call.res };
        if call.m <= MOE_MV_MAX_M {
            gpu_select_kernel(c, KERNELS.fp8_mv);
            gpu_bind_buffer(c, 0, &raw const (*lin).w, 0);
            gpu_bind_buffer(c, 1, x, 0);
            gpu_bind_buffer(c, 2, res_buf, 0);
            gpu_bind_buffer(c, 3, call.y, call.y_off);
            gpu_copy_bytes(
                c,
                4,
                (&raw const p).cast::<c_void>(),
                size_of::<Fp8LinParam>(),
            );
            let tgs = ((*lin).n as u32).div_ceil(FP8_MV_ROWS_PER_TG);
            gpu_run_kernel(c, tgs, 1, 1, FP8_MV_THREADS, 1, 1);
        } else {
            if !call.prepacked {
                run_pack_bf16(c, x, call.m, (*lin).k);
            }
            gpu_select_kernel(c, KERNELS.fp8_mm);
            gpu_bind_buffer(c, 0, &raw const (*lin).w, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.x_pack, 0);
            gpu_bind_buffer(c, 2, res_buf, 0);
            gpu_bind_buffer(c, 3, call.y, call.y_off);
            gpu_copy_bytes(
                c,
                4,
                (&raw const p).cast::<c_void>(),
                size_of::<Fp8LinParam>(),
            );
            let tiles_m = call.m.div_ceil(MM_TILE_M2) as u32;
            let tiles_n = (*lin).n.div_ceil(MM_TILE_N) as u32;
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Dispatches one dense NVFP4 linear projection with optional activation and residual add.
unsafe fn run_nvfp4_linear(
    c: *mut GpuCommandBuffer,
    lin: *const Nvfp4Lin,
    x: *const Buf,
    call: Nvfp4Call,
) {
    // SAFETY: Caller supplies valid NVFP4 weight descriptor, buffers, and command buffer.
    unsafe {
        let p = Nvfp4LinParam {
            m: call.m as u32,
            n: (*lin).n as u32,
            k: (*lin).k as u32,
            act: call.act,
            has_res: u32::from(!call.res.is_null()),
            round: 1,
            scale2: (*lin).scale2,
        };
        let res_buf = if call.res.is_null() { x } else { call.res };
        if call.m <= MOE_MV_MAX_M {
            gpu_select_kernel(c, KERNELS.nvfp4_mv);
            gpu_bind_buffer(c, 0, &raw const (*lin).w, 0);
            gpu_bind_buffer(c, 1, &raw const (*lin).sc, 0);
            gpu_bind_buffer(c, 2, x, 0);
            gpu_bind_buffer(c, 3, res_buf, 0);
            gpu_bind_buffer(c, 4, call.y, 0);
            gpu_copy_bytes(
                c,
                5,
                (&raw const p).cast::<c_void>(),
                size_of::<Nvfp4LinParam>(),
            );
            let tgs = ((*lin).n as u32).div_ceil(NV_MV_ROWS_PER_TG);
            gpu_run_kernel(c, tgs, 1, 1, NV_MV_THREADS, 1, 1);
        } else {
            if !call.prepacked {
                run_pack_bf16(c, x, call.m, (*lin).k);
            }
            gpu_select_kernel(c, KERNELS.nvfp4_mm);
            gpu_bind_buffer(c, 0, &raw const (*lin).w, 0);
            gpu_bind_buffer(c, 1, &raw const (*lin).sc, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.x_pack, 0);
            gpu_bind_buffer(c, 3, res_buf, 0);
            gpu_bind_buffer(c, 4, call.y, 0);
            gpu_copy_bytes(
                c,
                5,
                (&raw const p).cast::<c_void>(),
                size_of::<Nvfp4LinParam>(),
            );
            let tiles_m = call.m.div_ceil(MM_TILE_M2) as u32;
            let tiles_n = (*lin).n.div_ceil(MM_TILE_N) as u32;
            gpu_run_kernel(c, tiles_n * tiles_m, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Encodes routed NVFP4 MoE up/down projections and weighted combine plus residual add.
unsafe fn encode_moe_experts(
    cmd: &mut NemoCmd,
    el: *const MoeLayer,
    expert_table: *const Buf,
    rows: usize,
    ntiles: usize,
    run_mv: bool,
    run_mm: bool,
) {
    let npairs = rows * NEMO_TOPK;
    // SAFETY: All scratch buffers in `WORK` and resident expert pointers are live for `cmd`.
    unsafe {
        if run_mm {
            let dim4 = (NEMO_DIM / VEC4_WIDTH) as u32;
            let c = cmd.raw_mut();
            gpu_select_kernel(c, KERNELS.moe_gather_bf16);
            gpu_bind_buffer(c, 0, &raw const WORK.normed, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.ptok, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.x_bf16, 0);
            gpu_copy_bytes(c, 3, (&raw const dim4).cast::<c_void>(), size_of::<u32>());
            gpu_run_kernel(
                c,
                dim4.div_ceil(DECODE_COMBINE_THREADS),
                npairs as u32,
                1,
                DECODE_COMBINE_THREADS,
                1,
                1,
            );
        }
        let mp_up = MoeParam {
            n: NEMO_MOE_INTER as u32,
            k: NEMO_DIM as u32,
            npairs: npairs as u32,
            ntiles: ntiles as u32,
        };
        let mp_dn = MoeParam {
            n: NEMO_DIM as u32,
            k: NEMO_MOE_INTER as u32,
            npairs: npairs as u32,
            ntiles: ntiles as u32,
        };
        let gx_up_mv = (NEMO_MOE_INTER as u32).div_ceil(MOE_MV_ROWS_PER_TG);
        let gx_up_mm = NEMO_MOE_INTER.div_ceil(MOE_MM_TILE) as u32;
        let gx_dn_mv = (NEMO_DIM as u32).div_ceil(MOE_MV_ROWS_PER_TG);
        let gx_dn_mm = NEMO_DIM.div_ceil(MOE_MM_TILE) as u32;

        let encode_up = |c: *mut GpuCommandBuffer| {
            if run_mv {
                gpu_select_kernel(c, KERNELS.moe_up_mv);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*el).factor_up, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.normed, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.ptok, 0);
                gpu_bind_buffer(c, 4, &raw const WORK.tiles, 0);
                gpu_bind_buffer(c, 5, &raw const WORK.h_bf16, 0);
                gpu_copy_bytes(
                    c,
                    6,
                    (&raw const mp_up).cast::<c_void>(),
                    size_of::<MoeParam>(),
                );
                gpu_run_kernel(c, gx_up_mv, ntiles as u32, 1, MOE_MV_THREADS, 1, 1);
            }
            if run_mm {
                gpu_select_kernel(c, KERNELS.moe_up_mm);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*el).factor_up, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.x_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.tiles, 0);
                gpu_bind_buffer(c, 4, &raw const WORK.h_bf16, 0);
                gpu_copy_bytes(
                    c,
                    5,
                    (&raw const mp_up).cast::<c_void>(),
                    size_of::<MoeParam>(),
                );
                gpu_run_kernel(c, gx_up_mm, ntiles as u32, 1, MM_THREADS, 1, 1);
            }
        };
        let encode_dn = |c: *mut GpuCommandBuffer| {
            if run_mv {
                gpu_select_kernel(c, KERNELS.moe_dn_mv);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*el).factor_down, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.h_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.pw, 0);
                gpu_bind_buffer(c, 4, &raw const WORK.tiles, 0);
                gpu_bind_buffer(c, 5, &raw const WORK.y_pair, 0);
                gpu_copy_bytes(
                    c,
                    6,
                    (&raw const mp_dn).cast::<c_void>(),
                    size_of::<MoeParam>(),
                );
                gpu_run_kernel(c, gx_dn_mv, ntiles as u32, 1, MOE_MV_THREADS, 1, 1);
            }
            if run_mm {
                gpu_select_kernel(c, KERNELS.moe_dn_mm);
                gpu_bind_buffer(c, 0, expert_table, 0);
                gpu_bind_buffer(c, 1, &raw const (*el).factor_down, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.h_bf16, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.pw, 0);
                gpu_bind_buffer(c, 4, &raw const WORK.tiles, 0);
                gpu_bind_buffer(c, 5, &raw const WORK.y_pair, 0);
                gpu_copy_bytes(
                    c,
                    6,
                    (&raw const mp_dn).cast::<c_void>(),
                    size_of::<MoeParam>(),
                );
                gpu_run_kernel(c, gx_dn_mm, ntiles as u32, 1, MM_THREADS, 1, 1);
            }
        };

        let overlap_tiles = run_mv && run_mm;
        if overlap_tiles {
            cmd.parallel(encode_up);
            cmd.parallel(encode_dn);
        } else {
            let c = cmd.raw_mut();
            encode_up(c);
            encode_dn(c);
        }

        let mcp = MoeCombineParam {
            rows: rows as u32,
            dim: NEMO_DIM as u32,
            topk: NEMO_TOPK as u32,
        };
        let c = cmd.raw_mut();
        gpu_select_kernel(c, KERNELS.moe_combine_add);
        gpu_bind_buffer(c, 0, &raw const WORK.y_pair, 0);
        gpu_bind_buffer(c, 1, &raw const WORK.tp, 0);
        gpu_bind_buffer(c, 2, &raw const WORK.shared_out, 0);
        gpu_bind_buffer(c, 3, &raw const WORK.cur, 0);
        gpu_copy_bytes(
            c,
            4,
            (&raw const mcp).cast::<c_void>(),
            size_of::<MoeCombineParam>(),
        );
        gpu_run_kernel(
            c,
            (NEMO_DIM as u32).div_ceil(MOE_COMBINE_THREADS),
            rows as u32,
            1,
            MOE_COMBINE_THREADS,
            1,
            1,
        );
    }
}

// ---- Forward pass ----

/// Returns the encoded BF16 audio feature row covering prompt position `pos`.
unsafe fn find_media_row(pos: c_int) -> *const u16 {
    // SAFETY: Caller registered valid `PREFILL_MEDIA[..PREFILL_MEDIA_COUNT]` spans.
    unsafe {
        let count = PREFILL_MEDIA_COUNT.max(0) as usize;
        for i in 0..count {
            let im = PREFILL_MEDIA.add(i);
            let j = pos - (*im).start;
            if j < 0 || j >= (*im).ntokens {
                continue;
            }
            if (*im).rows.is_null() {
                let start = (*im).start;
                die_msg(&format!(
                    "nemotron: audio at position {start} was not encoded"
                ));
            }
            return (*im).rows.add((j as usize) * NEMO_DIM);
        }
    }
    die_msg(&format!(
        "nemotron: negative media token at position {pos} outside registered audio"
    ));
}

/// Unpacks BF16 audio rows into `WORK.cur` (and `WORK.mtp_emb` when drafting) for negative tokens.
unsafe fn inject_media_rows(tokens: *const c_int, pos0: c_int, rows: usize) {
    // SAFETY: `WORK.cur` (and `WORK.mtp_emb` when `ACTIVE_DRAFTS > 0`) hold at least `rows` rows.
    unsafe {
        let cur = WORK.cur.ptr.cast::<f32>();
        let mtp_emb = if ACTIVE_DRAFTS > 0 {
            WORK.mtp_emb.ptr.cast::<f32>()
        } else {
            ptr::null_mut()
        };
        for r in 0..rows {
            if *tokens.add(r) >= 0 {
                continue;
            }
            let src = find_media_row(pos0 + r as c_int);
            let dst = cur.add(r * NEMO_DIM);
            for d in 0..NEMO_DIM {
                *dst.add(d) = bf16_to_f32(*src.add(d));
            }
            if !mtp_emb.is_null() {
                ptr::copy_nonoverlapping(dst, mtp_emb.add(r * NEMO_DIM), NEMO_DIM);
            }
        }
    }
}

/// Runs one Mamba-2 selective state-space layer and adds its residual output into `WORK.cur`.
unsafe fn run_mamba_layer(
    cmd: &mut NemoCmd,
    m_idx: usize,
    rows: usize,
    s: *const NemoState,
    batched: bool,
    capture_verify: bool,
) {
    // SAFETY: `m_idx < NEMO_MAMBA_LAYERS` and all state/workspace buffers are sized for `rows`.
    unsafe {
        let ml = (&raw const MAMBA_LAYERS).cast::<MambaLayer>().add(m_idx);
        let zbuf = if capture_verify {
            &raw const WORK.verify_zxbcdt
        } else {
            &raw const WORK.mamba_zxbcdt
        };
        let zoff = if capture_verify {
            m_idx * rows * NEMO_MAMBA_IN_DIM * size_of::<f32>()
        } else {
            0
        };
        run_fp8_linear(
            cmd.raw_mut(),
            &raw const (*ml).in_proj,
            &raw const WORK.normed,
            Fp8Call {
                res: ptr::null(),
                y: zbuf,
                y_off: zoff,
                m: rows,
                act: ACT_NONE,
                prepacked: false,
            },
        );

        let mp = MambaParam {
            rows: rows as u32,
            eps: RMS_EPS,
        };
        let conv_gx = (NEMO_MAMBA_CONV_DIM as u32).div_ceil(CONV_THREADS);
        let ssm_gx = (NEMO_MAMBA_HEAD_DIM as u32) / SSM_P_PER_TG;

        if batched {
            let tgt_off = m_idx * NEMO_MAX_BATCH_ROWS * size_of::<MambaTarget>();
            let c = cmd.raw_mut();
            gpu_select_kernel(c, KERNELS.mamba_conv_decode);
            gpu_bind_buffer(c, 0, zbuf, zoff);
            gpu_bind_buffer(c, 1, &raw const WORK.mamba_tgt, tgt_off);
            gpu_bind_buffer(c, 2, &raw const (*ml).conv_w, 0);
            gpu_bind_buffer(c, 3, &raw const (*ml).conv_b, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.mamba_xbc, 0);
            gpu_copy_bytes(
                c,
                5,
                (&raw const mp).cast::<c_void>(),
                size_of::<MambaParam>(),
            );
            gpu_run_kernel(c, conv_gx, rows as u32, 1, CONV_THREADS, 1, 1);

            gpu_select_kernel(c, KERNELS.mamba_ssm_decode);
            gpu_bind_buffer(c, 0, zbuf, zoff);
            gpu_bind_buffer(c, 1, &raw const WORK.mamba_xbc, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.mamba_tgt, tgt_off);
            gpu_bind_buffer(c, 3, &raw const (*ml).a_exp, 0);
            gpu_bind_buffer(c, 4, &raw const (*ml).d_skip, 0);
            gpu_bind_buffer(c, 5, &raw const (*ml).dt_bias, 0);
            gpu_bind_buffer(c, 6, &raw const WORK.mamba_y, 0);
            gpu_copy_bytes(
                c,
                7,
                (&raw const mp).cast::<c_void>(),
                size_of::<MambaParam>(),
            );
            gpu_run_kernel(
                c,
                ssm_gx,
                NEMO_MAMBA_HEADS as u32,
                rows as u32,
                SSM_THREADS,
                1,
                1,
            );
        } else {
            let conv_off = m_idx * CONV_LAYER_BYTES;
            let ssm_off = m_idx * SSM_LAYER_BYTES;
            let c = cmd.raw_mut();
            gpu_select_kernel(c, KERNELS.mamba_conv_prefill);
            gpu_bind_buffer(c, 0, zbuf, zoff);
            gpu_bind_buffer(c, 1, &raw const (*s).conv_state, conv_off);
            gpu_bind_buffer(c, 2, &raw const (*ml).conv_w, 0);
            gpu_bind_buffer(c, 3, &raw const (*ml).conv_b, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.mamba_xbc, 0);
            gpu_copy_bytes(
                c,
                5,
                (&raw const mp).cast::<c_void>(),
                size_of::<MambaParam>(),
            );
            gpu_run_kernel(c, conv_gx, rows as u32, 1, CONV_THREADS, 1, 1);

            cmd.parallel(|pc| {
                gpu_select_kernel(pc, KERNELS.mamba_conv_save);
                gpu_bind_buffer(pc, 0, zbuf, zoff);
                gpu_bind_buffer(pc, 1, &raw const (*s).conv_state, conv_off);
                gpu_copy_bytes(
                    pc,
                    2,
                    (&raw const mp).cast::<c_void>(),
                    size_of::<MambaParam>(),
                );
                gpu_run_kernel(pc, conv_gx, 1, 1, CONV_THREADS, 1, 1);

                gpu_select_kernel(pc, KERNELS.mamba_ssm_prefill);
                gpu_bind_buffer(pc, 0, zbuf, zoff);
                gpu_bind_buffer(pc, 1, &raw const WORK.mamba_xbc, 0);
                gpu_bind_buffer(pc, 2, &raw const (*s).ssm_state, ssm_off);
                gpu_bind_buffer(pc, 3, &raw const (*ml).a_exp, 0);
                gpu_bind_buffer(pc, 4, &raw const (*ml).d_skip, 0);
                gpu_bind_buffer(pc, 5, &raw const (*ml).dt_bias, 0);
                gpu_bind_buffer(pc, 6, &raw const WORK.mamba_y, 0);
                gpu_copy_bytes(
                    pc,
                    7,
                    (&raw const mp).cast::<c_void>(),
                    size_of::<MambaParam>(),
                );
                gpu_run_kernel(pc, ssm_gx, NEMO_MAMBA_HEADS as u32, 1, SSM_THREADS, 1, 1);
            });
        }

        let c = cmd.raw_mut();
        gpu_select_kernel(c, KERNELS.mamba_norm_gated);
        gpu_bind_buffer(c, 0, &raw const WORK.mamba_y, 0);
        gpu_bind_buffer(c, 1, zbuf, zoff);
        gpu_bind_buffer(c, 2, &raw const (*ml).norm_w, 0);
        gpu_bind_buffer(c, 3, &raw const WORK.mamba_normed, 0);
        gpu_copy_bytes(
            c,
            4,
            (&raw const mp).cast::<c_void>(),
            size_of::<MambaParam>(),
        );
        gpu_run_kernel(
            c,
            NEMO_MAMBA_GROUPS as u32,
            rows as u32,
            1,
            ROW_THREADS,
            1,
            1,
        );

        run_fp8_linear(
            c,
            &raw const (*ml).out_proj,
            &raw const WORK.mamba_normed,
            Fp8Call {
                res: &raw const WORK.cur,
                y: &raw const WORK.cur,
                y_off: 0,
                m: rows,
                act: ACT_NONE,
                prepacked: false,
            },
        );
    }
}

/// Runs one NoPE grouped-query attention layer and adds its output into `WORK.cur`.
unsafe fn run_attn_layer(
    cmd: &mut NemoCmd,
    a_idx: usize,
    rows: usize,
    pos0: c_int,
    max_pos: c_int,
    s: *const NemoState,
    batched: bool,
) {
    // SAFETY: `a_idx < NEMO_ATTN_LAYERS` and KV pages covering active positions are writable.
    unsafe {
        let al = (&raw const ATTN_LAYERS).cast::<AttnLayer>().add(a_idx);
        let use_tiled = !batched && rows > NEMO_MAX_BATCH_ROWS;
        let prepacked = if rows > MOE_MV_MAX_M {
            run_pack_bf16(cmd.raw_mut(), &raw const WORK.normed, rows, NEMO_DIM);
            true
        } else {
            false
        };
        cmd.parallel(|pc| {
            run_nvfp4_linear(
                pc,
                &raw const (*al).q,
                &raw const WORK.normed,
                Nvfp4Call {
                    res: ptr::null(),
                    y: &raw const WORK.q_raw,
                    m: rows,
                    act: ACT_NONE,
                    prepacked,
                },
            );
            run_nvfp4_linear(
                pc,
                &raw const (*al).k,
                &raw const WORK.normed,
                Nvfp4Call {
                    res: ptr::null(),
                    y: &raw const WORK.k_raw,
                    m: rows,
                    act: ACT_NONE,
                    prepacked,
                },
            );
            run_nvfp4_linear(
                pc,
                &raw const (*al).v,
                &raw const WORK.normed,
                Nvfp4Call {
                    res: ptr::null(),
                    y: &raw const WORK.v_raw,
                    m: rows,
                    act: ACT_NONE,
                    prepacked,
                },
            );
        });

        let kv_tgt_off = a_idx * NEMO_MAX_BATCH_ROWS * size_of::<KvTarget>();
        let q_stride = if use_tiled {
            align_up(rows, PREFILL_Q_PAD)
        } else {
            rows
        };
        let slice_bytes = (*s).kv.layout.slice_bytes as u32;
        let page_shift = (*s).kv.layout.page_shift;
        let kv_base_off = ((a_idx * NEMO_KV_SLICES_PER_LAYER) as u64) * u64::from(slice_bytes);
        let qp = QkvParam {
            rows: rows as u32,
            q_stride: q_stride as u32,
            pos0: pos0 as u32,
            batched: u32::from(batched),
            kv_base_off,
            slice_bytes,
            page_shift,
        };
        let c = cmd.raw_mut();
        let kv_addrs = &raw const (*s).kv.gpu_addrs;
        gpu_select_kernel(c, KERNELS.qkv_store);
        gpu_bind_buffer(c, 0, &raw const WORK.q_raw, 0);
        gpu_bind_buffer(c, 1, &raw const WORK.k_raw, 0);
        gpu_bind_buffer(c, 2, &raw const WORK.v_raw, 0);
        gpu_bind_buffer(c, 3, &raw const WORK.q_hm, 0);
        gpu_bind_buffer(c, 4, kv_addrs, 0);
        gpu_bind_buffer(c, 5, kv_addrs, 0);
        gpu_bind_buffer(c, 6, kv_addrs, 0);
        gpu_bind_buffer(c, 7, kv_addrs, 0);
        gpu_bind_buffer(c, 8, &raw const WORK.kv_tgt, kv_tgt_off);
        gpu_copy_bytes(
            c,
            9,
            (&raw const qp).cast::<c_void>(),
            size_of::<QkvParam>(),
        );
        gpu_run_kernel(c, QKV_SLOTS, q_stride as u32, 1, QKV_THREADS, 1, 1);

        if use_tiled {
            let app = AttnPrefillParam {
                rows: rows as u32,
                q_stride: q_stride as u32,
                pos0: pos0 as u32,
                kv_cap: ((*s).kv.npages as u32) * (NEMO_KV_PAGE_TOKENS as u32),
                kv_base_off,
                slice_bytes,
                page_shift,
            };
            gpu_select_kernel(c, KERNELS.attend_prefill);
            gpu_bind_buffer(c, 0, &raw const WORK.q_hm, 0);
            gpu_bind_buffer(c, 1, kv_addrs, 0);
            gpu_bind_buffer(c, 2, kv_addrs, 0);
            gpu_bind_buffer(c, 3, kv_addrs, 0);
            gpu_bind_buffer(c, 4, kv_addrs, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.attn_out, 0);
            gpu_copy_bytes(
                c,
                6,
                (&raw const app).cast::<c_void>(),
                size_of::<AttnPrefillParam>(),
            );
            let q_tiles = rows.div_ceil(PREFILL_Q_PAD) as u32;
            gpu_run_kernel(c, q_tiles, NEMO_HEADS as u32, 1, PREFILL_THREADS, 1, 1);
        } else {
            let total_k = (max_pos + 1).max(0) as usize;
            let nparts = total_k
                .div_ceil(DECODE_PART_TARGET)
                .clamp(1, MAX_DECODE_PARTS);
            let adp = AttnDecodeParam {
                rows: rows as u32,
                q_stride: q_stride as u32,
                pos0: pos0 as u32,
                nparts: nparts as u32,
                part_stride: MAX_DECODE_PARTS as u32,
                batched: u32::from(batched),
                kv_base_off,
                slice_bytes,
                page_shift,
            };
            gpu_select_kernel(c, KERNELS.attend_part);
            gpu_bind_buffer(c, 0, &raw const WORK.q_hm, 0);
            gpu_bind_buffer(c, 1, kv_addrs, 0);
            gpu_bind_buffer(c, 2, kv_addrs, 0);
            gpu_bind_buffer(c, 3, kv_addrs, 0);
            gpu_bind_buffer(c, 4, kv_addrs, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.kv_tgt, kv_tgt_off);
            gpu_bind_buffer(c, 6, &raw const WORK.attn_part, 0);
            gpu_copy_bytes(
                c,
                7,
                (&raw const adp).cast::<c_void>(),
                size_of::<AttnDecodeParam>(),
            );
            gpu_run_kernel(
                c,
                NEMO_KV_HEADS as u32,
                nparts as u32,
                rows as u32,
                DECODE_PART_THREADS,
                1,
                1,
            );

            gpu_select_kernel(c, KERNELS.attend_combine);
            gpu_bind_buffer(c, 0, &raw const WORK.attn_part, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.attn_out, 0);
            gpu_copy_bytes(
                c,
                2,
                (&raw const adp).cast::<c_void>(),
                size_of::<AttnDecodeParam>(),
            );
            gpu_run_kernel(
                c,
                NEMO_HEADS as u32,
                rows as u32,
                1,
                DECODE_COMBINE_THREADS,
                1,
                1,
            );
        }

        run_nvfp4_linear(
            c,
            &raw const (*al).o,
            &raw const WORK.attn_out,
            Nvfp4Call {
                res: &raw const WORK.cur,
                y: &raw const WORK.cur,
                m: rows,
                act: ACT_NONE,
                prepacked: false,
            },
        );
    }
}

/// Runs one MoE layer using either the resident fast path or on-demand expert streaming.
unsafe fn run_moe_layer(
    cmd: &mut NemoCmd,
    m_idx: usize,
    rows: usize,
    is_prefill: bool,
    wait: *const PassWait,
    fast_moe: &mut [u8; NEMO_MOE_LAYERS],
) {
    // SAFETY: Holds no Rust references across `model_sync`, `pass_wait`, or `expert_store_*`.
    unsafe {
        let el = (&raw const MOE_LAYERS).cast::<MoeLayer>().add(m_idx);
        if is_prefill {
            expert_store_set_prompt_layer(EXPERT_STORE_RAW, m_idx as c_int);
        }

        let route_ids_off = if is_prefill {
            0
        } else {
            m_idx * rows * NEMO_TOPK * size_of::<u32>()
        };
        let rp = RouteParam {
            rows: rows as u32,
            experts: NEMO_EXPERTS as u32,
            topk: NEMO_TOPK as u32,
            scale: ROUTE_SCALE,
        };
        if rows > MOE_MV_MAX_M {
            run_pack_bf16(
                cmd.raw_mut(),
                &raw const WORK.normed,
                rows,
                (*el).shared_up.k,
            );
            cmd.parallel(|pc| {
                run_nvfp4_linear(
                    pc,
                    &raw const (*el).shared_up,
                    &raw const WORK.normed,
                    Nvfp4Call {
                        res: ptr::null(),
                        y: &raw const WORK.shared_h,
                        m: rows,
                        act: ACT_RELU2,
                        prepacked: true,
                    },
                );
                run_bf16_linear(
                    pc,
                    &raw const (*el).router_w,
                    &raw const WORK.normed,
                    0,
                    &raw const WORK.route_logits,
                    LinearShape {
                        m: rows,
                        n: NEMO_EXPERTS,
                        k: NEMO_DIM,
                    },
                    false,
                );
            });

            cmd.parallel(|pc| {
                run_pack_bf16(pc, &raw const WORK.shared_h, rows, (*el).shared_down.k);
                gpu_select_kernel(pc, KERNELS.route_topk);
                gpu_bind_buffer(pc, 0, &raw const WORK.route_logits, 0);
                gpu_bind_buffer(pc, 1, &raw const (*el).router_bias, 0);
                gpu_bind_buffer(pc, 2, &raw const WORK.route_ids, route_ids_off);
                gpu_bind_buffer(pc, 3, &raw const WORK.route_w, 0);
                gpu_copy_bytes(
                    pc,
                    4,
                    (&raw const rp).cast::<c_void>(),
                    size_of::<RouteParam>(),
                );
                gpu_run_kernel(pc, rows as u32, 1, 1, ROUTE_THREADS, 1, 1);
            });

            run_nvfp4_linear(
                cmd.raw_mut(),
                &raw const (*el).shared_down,
                &raw const WORK.shared_h,
                Nvfp4Call {
                    res: ptr::null(),
                    y: &raw const WORK.shared_out,
                    m: rows,
                    act: ACT_NONE,
                    prepacked: true,
                },
            );
        } else {
            let c = cmd.raw_mut();
            run_nvfp4_linear(
                c,
                &raw const (*el).shared_up,
                &raw const WORK.normed,
                Nvfp4Call {
                    res: ptr::null(),
                    y: &raw const WORK.shared_h,
                    m: rows,
                    act: ACT_RELU2,
                    prepacked: false,
                },
            );
            run_nvfp4_linear(
                c,
                &raw const (*el).shared_down,
                &raw const WORK.shared_h,
                Nvfp4Call {
                    res: ptr::null(),
                    y: &raw const WORK.shared_out,
                    m: rows,
                    act: ACT_NONE,
                    prepacked: false,
                },
            );
            run_bf16_linear(
                c,
                &raw const (*el).router_w,
                &raw const WORK.normed,
                0,
                &raw const WORK.route_logits,
                LinearShape {
                    m: rows,
                    n: NEMO_EXPERTS,
                    k: NEMO_DIM,
                },
                false,
            );
            gpu_select_kernel(c, KERNELS.route_topk);
            gpu_bind_buffer(c, 0, &raw const WORK.route_logits, 0);
            gpu_bind_buffer(c, 1, &raw const (*el).router_bias, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.route_ids, route_ids_off);
            gpu_bind_buffer(c, 3, &raw const WORK.route_w, 0);
            gpu_copy_bytes(
                c,
                4,
                (&raw const rp).cast::<c_void>(),
                size_of::<RouteParam>(),
            );
            gpu_run_kernel(c, rows as u32, 1, 1, ROUTE_THREADS, 1, 1);
        }

        if is_prefill {
            cmd.commit_now();
            model_sync();
            held_release_all();
            expert_store_resize_in_prompt(EXPERT_STORE_RAW, m_idx as c_int);
            if !wait.is_null()
                && let Some(ready) = (*wait).ready
                && ready((*wait).context) == 0
            {
                pass_wait(wait);
            }
            let ntiles = nemotron_group_expert_tiles(
                WORK.route_ids.ptr.cast::<u32>(),
                WORK.route_w.ptr.cast::<f32>(),
                rows as c_int,
                MOE_MM_TILE as c_int,
                WORK.ptok.ptr.cast::<c_int>(),
                WORK.pw.ptr.cast::<f32>(),
                WORK.tp.ptr.cast::<c_int>(),
                WORK.tiles.ptr.cast::<NemoMoeTile>(),
            ) as usize;
            let mut has_mv = false;
            let mut has_mm = false;
            let mut used = [0u8; NEMO_EXPERTS];
            let mut need: [c_int; NEMO_EXPERTS] = [0; NEMO_EXPERTS];
            let mut nn = 0usize;
            let tl = WORK.tiles.ptr.cast::<NemoMoeTile>();
            for t in 0..ntiles {
                let tile = *tl.add(t);
                used[tile.expert as usize] = 1;
                if tile.count <= MOE_MV_MAX_M as u32 {
                    has_mv = true;
                } else {
                    has_mm = true;
                }
            }
            for (e, &u) in used.iter().enumerate() {
                if u != 0 {
                    need[nn] = e as c_int;
                    nn += 1;
                }
            }
            hold_experts(m_idx, &need[..nn]);
            expert_store_cancel_read_aheads(
                EXPERT_STORE_RAW,
                m_idx as c_int,
                need.as_ptr(),
                nn as c_int,
            );
            expert_store_unprotect_read_aheads(EXPERT_STORE_RAW, m_idx as c_int);
            if rows >= PREFILL_BULK_ROWS && m_idx + 1 < NEMO_MOE_LAYERS {
                prefetch_all_layer_experts(m_idx + 1);
            }
            expert_store_wait_for_reads(
                EXPERT_STORE_RAW,
                m_idx as c_int,
                need.as_ptr(),
                nn as c_int,
            );
            *cmd = NemoCmd::begin(GPU, rows);
            fill_streaming_table(cmd.raw_mut(), m_idx, &need[..nn]);
            encode_moe_experts(
                cmd,
                el,
                &raw const WORK.expert_table,
                rows,
                ntiles,
                has_mv,
                has_mm,
            );
            return;
        }

        let mut generation = 0u64;
        if expert_store_layer_is_reachable(EXPERT_STORE_RAW, m_idx as c_int, &raw mut generation)
            != 0
        {
            hold_layer_if_needed(m_idx);
            refresh_layer_table(m_idx, generation);
            let m_topk = [rows as u32, NEMO_TOPK as u32];
            let c = cmd.raw_mut();
            gpu_select_kernel(c, KERNELS.moe_group);
            gpu_bind_buffer(c, 0, &raw const WORK.route_ids, route_ids_off);
            gpu_bind_buffer(c, 1, &raw const WORK.route_w, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.ptok, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.pw, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.tp, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.tiles, 0);
            gpu_copy_bytes(
                c,
                6,
                m_topk.as_ptr().cast::<c_void>(),
                size_of::<[u32; 2]>(),
            );
            gpu_run_kernel(c, 1, 1, 1, ROUTE_THREADS, 1, 1);
            let ntiles = rows * NEMO_TOPK;
            let tbl_ptr = (&raw const LAYER_TABLE).cast::<Buf>().add(m_idx);
            encode_moe_experts(cmd, el, tbl_ptr, rows, ntiles, true, rows > MOE_MV_MAX_M);
            fast_moe[m_idx] = 1;
        } else {
            cmd.commit_now();
            model_sync();
            flush_fast_layers(fast_moe, rows);
            held_release_all();

            let rids = WORK
                .route_ids
                .ptr
                .cast::<u32>()
                .add(m_idx * rows * NEMO_TOPK);
            let st = expert_stats();
            let store = EXPERT_STORE_RAW;
            let step_now = ROUTE_STEPS;
            let step_base = (&raw mut ROUTE_STEP).cast::<[u64; NEMO_MOE_LAYERS]>();
            let id_base = (&raw mut ROUTE_ID).cast::<[[u16; NEMO_TOPK]; NEMO_MOE_LAYERS]>();
            let from_base = (&raw mut ROUTE_FROM).cast::<[[u8; NEMO_TOPK]; NEMO_MOE_LAYERS]>();

            let mut used = [0u8; NEMO_EXPERTS];
            let mut need: [c_int; NEMO_EXPERTS] = [0; NEMO_EXPERTS];
            let mut nn = 0usize;
            for r in 0..rows {
                for k in 0..NEMO_TOPK {
                    let e = *rids.add(r * NEMO_TOPK + k);
                    if e as usize >= NEMO_EXPERTS {
                        die_msg(&format!("nemotron: router selected expert {e}"));
                    }
                    used[e as usize] = 1;
                    let place = expert_store_locate(store, m_idx as c_int, e as c_int);
                    match place {
                        ExpertPlace::InMemory => (*st).row_own += 1,
                        ExpertPlace::ReadAhead => (*st).row_ahead += 1,
                        ExpertPlace::BeingReadAhead => (*st).row_late += 1,
                        ExpertPlace::OnSsd => (*st).row_ssd += 1,
                    }
                    if r < ROUTE_DECODE_CAP {
                        (*id_base.add(r))[m_idx][k] = e as u16;
                        (*from_base.add(r))[m_idx][k] = place_to_source(place);
                        (*step_base.add(r))[m_idx] = step_now;
                    }
                }
            }
            for (e, &u) in used.iter().enumerate() {
                if u != 0 {
                    need[nn] = e as c_int;
                    nn += 1;
                }
            }
            (*st).row_unique += nn as u64;

            hold_experts(m_idx, &need[..nn]);
            expert_store_cancel_read_aheads(store, m_idx as c_int, need.as_ptr(), nn as c_int);
            expert_store_unprotect_read_aheads(store, m_idx as c_int);
            credit_near_misses(m_idx, rows, &used);
            expert_store_wait_for_reads(store, m_idx as c_int, need.as_ptr(), nn as c_int);

            let ntiles = nemotron_group_expert_tiles(
                rids,
                WORK.route_w.ptr.cast::<f32>(),
                rows as c_int,
                MOE_MM_TILE as c_int,
                WORK.ptok.ptr.cast::<c_int>(),
                WORK.pw.ptr.cast::<f32>(),
                WORK.tp.ptr.cast::<c_int>(),
                WORK.tiles.ptr.cast::<NemoMoeTile>(),
            ) as usize;
            let mut has_mv = false;
            let mut has_mm = false;
            let tl = WORK.tiles.ptr.cast::<NemoMoeTile>();
            for t in 0..ntiles {
                if (*tl.add(t)).count <= MOE_MV_MAX_M as u32 {
                    has_mv = true;
                } else {
                    has_mm = true;
                }
            }
            *cmd = NemoCmd::begin(GPU, rows);
            fill_streaming_table(cmd.raw_mut(), m_idx, &need[..nn]);
            encode_moe_experts(
                cmd,
                el,
                &raw const WORK.expert_table,
                rows,
                ntiles,
                has_mv,
                has_mm,
            );
        }
    }
}

/// Updates MTP layer-0 key and value caches for `args.rows` `(emb, prev_h)` pairs.
unsafe fn encode_mtp_kv_sync(cmd: &mut NemoCmd, args: &MtpKvSync) {
    // SAFETY: MTP weights and `WORK` MTP scratch buffers are resident when `ACTIVE_DRAFTS > 0`.
    unsafe {
        let mtp = &raw const MTP;
        let ehp = MtpEhParam {
            rows: args.rows as u32,
            dim: NEMO_DIM as u32,
            use_h0: u32::from(args.use_h0),
            eps: RMS_EPS,
        };
        let c = cmd.raw_mut();
        gpu_select_kernel(c, KERNELS.mtp_eh_cat);
        gpu_bind_buffer(c, 0, args.emb, args.emb_off);
        gpu_bind_buffer(c, 1, args.h0, 0);
        gpu_bind_buffer(c, 2, args.h_seq, 0);
        gpu_bind_buffer(c, 3, &raw const (*mtp).enorm_w, 0);
        gpu_bind_buffer(c, 4, &raw const (*mtp).hnorm_w, 0);
        gpu_bind_buffer(c, 5, &raw const WORK.mtp_eh, 0);
        gpu_copy_bytes(
            c,
            6,
            (&raw const ehp).cast::<c_void>(),
            size_of::<MtpEhParam>(),
        );
        gpu_run_kernel(c, args.rows as u32, 1, 1, ROW_THREADS, 1, 1);

        run_fp8_linear(
            c,
            &raw const (*mtp).eh_proj,
            &raw const WORK.mtp_eh,
            Fp8Call {
                res: ptr::null(),
                y: &raw const WORK.shared_out,
                y_off: 0,
                m: args.rows,
                act: ACT_NONE,
                prepacked: false,
            },
        );
        run_rmsnorm(
            c,
            &raw const WORK.shared_out,
            0,
            &raw const (*mtp).attn_norm_w,
            &raw const WORK.normed,
            args.rows,
        );

        let prepacked = if args.rows > MOE_MV_MAX_M {
            run_pack_bf16(c, &raw const WORK.normed, args.rows, NEMO_DIM);
            true
        } else {
            false
        };
        cmd.parallel(|pc| {
            run_fp8_linear(
                pc,
                &raw const (*mtp).k,
                &raw const WORK.normed,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.k_raw,
                    y_off: 0,
                    m: args.rows,
                    act: ACT_NONE,
                    prepacked,
                },
            );
            run_fp8_linear(
                pc,
                &raw const (*mtp).v,
                &raw const WORK.normed,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.v_raw,
                    y_off: 0,
                    m: args.rows,
                    act: ACT_NONE,
                    prepacked,
                },
            );
        });

        let s = args.state;
        let slice_bytes = (*s).kv.layout.slice_bytes as u32;
        let page_shift = (*s).kv.layout.page_shift;
        let kv_base_off =
            ((NEMO_ATTN_LAYERS * NEMO_KV_SLICES_PER_LAYER) as u64) * u64::from(slice_bytes);
        let qp = QkvParam {
            rows: args.rows as u32,
            q_stride: args.rows as u32,
            pos0: args.kv_pos0 as u32,
            batched: u32::from(args.batched),
            kv_base_off,
            slice_bytes,
            page_shift,
        };
        let c = cmd.raw_mut();
        let kv_addrs = &raw const (*s).kv.gpu_addrs;
        gpu_select_kernel(c, KERNELS.kv_store);
        gpu_bind_buffer(c, 0, &raw const WORK.k_raw, 0);
        gpu_bind_buffer(c, 1, &raw const WORK.v_raw, 0);
        gpu_bind_buffer(c, 2, kv_addrs, 0);
        gpu_bind_buffer(c, 3, kv_addrs, 0);
        gpu_bind_buffer(c, 4, kv_addrs, 0);
        gpu_bind_buffer(c, 5, kv_addrs, 0);
        gpu_bind_buffer(c, 6, &raw const WORK.mtp_kv_tgt, 0);
        gpu_copy_bytes(
            c,
            7,
            (&raw const qp).cast::<c_void>(),
            size_of::<QkvParam>(),
        );
        gpu_run_kernel(
            c,
            (2 * NEMO_KV_HEADS) as u32,
            args.rows as u32,
            1,
            QKV_THREADS,
            1,
            1,
        );
    }
}

/// Runs the complete 52-layer Nemotron-H forward pass, returning false if shutdown stops prefill.
unsafe fn run_forward(args: &ForwardArgs) -> bool {
    let rows = args.rows;
    let need_logits = match args.logits_mode {
        LOGITS_ALL => rows,
        LOGITS_LAST => 1,
        _ => 0,
    };
    // SAFETY: Caller supplies valid states, tokens, and positions admitted by `prepare_rows`.
    unsafe {
        ensure_work(rows, need_logits);
        if args.capture_verify {
            ensure_verify_work(rows);
        }
        ptr::copy_nonoverlapping(args.tokens, WORK.ids.ptr.cast::<c_int>(), rows);

        let draft_on = ACTIVE_DRAFTS > 0;
        let pos0 = *args.pos;
        let mut max_pos = pos0;
        let state0 = *args.states;

        if args.batched {
            for r in 0..rows {
                let pr = *args.pos.add(r);
                let start = if draft_on && pr > 0 { pr - 1 } else { pr };
                state_prepare_write(*args.states.add(r), start, pr - start + 1);
                if pr > max_pos {
                    max_pos = pr;
                }
            }
            let mt = WORK.mamba_tgt.ptr.cast::<MambaTarget>();
            for m in 0..NEMO_MAMBA_LAYERS {
                for r in 0..rows {
                    let sr = *args.states.add(r);
                    *mt.add(m * NEMO_MAX_BATCH_ROWS + r) = MambaTarget {
                        conv: (*sr).conv_state.address
                            + u64::from((*sr).conv_state.off)
                            + (m * CONV_LAYER_BYTES) as u64,
                        ssm: (*sr).ssm_state.address
                            + u64::from((*sr).ssm_state.off)
                            + (m * SSM_LAYER_BYTES) as u64,
                    };
                }
            }
            let kt = WORK.kv_tgt.ptr.cast::<KvTarget>();
            for a in 0..NEMO_ATTN_LAYERS {
                for r in 0..rows {
                    let sr = *args.states.add(r);
                    let addrs = (*sr).kv.gpu_addrs.address + u64::from((*sr).kv.gpu_addrs.off);
                    *kt.add(a * NEMO_MAX_BATCH_ROWS + r) = KvTarget {
                        k0: addrs,
                        k1: 0,
                        v0: 0,
                        v1: 0,
                        pos: *args.pos.add(r) as u32,
                        pad: 0,
                    };
                }
            }
            if draft_on {
                let mkt = WORK.mtp_kv_tgt.ptr.cast::<KvTarget>();
                let h_prev_base = WORK.mtp_h_prev.ptr.cast::<f32>();
                for r in 0..rows {
                    let sr = *args.states.add(r);
                    let pr = *args.pos.add(r);
                    let addrs = (*sr).kv.gpu_addrs.address + u64::from((*sr).kv.gpu_addrs.off);
                    ptr::copy_nonoverlapping(
                        (*sr).last_hidden.ptr.cast::<f32>(),
                        h_prev_base.add(r * NEMO_DIM),
                        NEMO_DIM,
                    );
                    *mkt.add(r) = KvTarget {
                        k0: addrs,
                        k1: 0,
                        v0: 0,
                        v1: 0,
                        pos: if pr > 0 { (pr - 1) as u32 } else { KV_SKIP_POS },
                        pad: 0,
                    };
                }
            }
        } else {
            let start = if draft_on && pos0 > 0 { pos0 - 1 } else { pos0 };
            state_prepare_write(state0, start, (pos0 + rows as c_int) - start);
            max_pos = pos0 + (rows as c_int) - 1;
            inject_media_rows(args.tokens, pos0, rows);
        }

        if args.is_prefill && rows >= PREFILL_BULK_ROWS {
            expert_store_set_prompt_layer(EXPERT_STORE_RAW, 0);
            prefetch_all_layer_experts(0);
        }

        let mut fast_moe = [0u8; NEMO_MOE_LAYERS];
        let mut stopped = false;
        let mut cmd = NemoCmd::begin(GPU, rows);

        let dup_emb = draft_on && !args.capture_verify;
        let ep = NormParam {
            dim: NEMO_DIM as u32,
            round: 0,
            eps: RMS_EPS,
        };
        if dup_emb {
            cmd.parallel(|pc| {
                gpu_select_kernel(pc, KERNELS.embed);
                gpu_bind_buffer(pc, 0, &raw const EMBED_W, 0);
                gpu_bind_buffer(pc, 1, &raw const WORK.ids, 0);
                gpu_bind_buffer(pc, 2, &raw const WORK.cur, 0);
                gpu_copy_bytes(
                    pc,
                    3,
                    (&raw const ep).cast::<c_void>(),
                    size_of::<NormParam>(),
                );
                gpu_run_kernel(pc, rows as u32, 1, 1, ROW_THREADS, 1, 1);

                gpu_select_kernel(pc, KERNELS.embed);
                gpu_bind_buffer(pc, 0, &raw const EMBED_W, 0);
                gpu_bind_buffer(pc, 1, &raw const WORK.ids, 0);
                gpu_bind_buffer(pc, 2, &raw const WORK.mtp_emb, 0);
                gpu_copy_bytes(
                    pc,
                    3,
                    (&raw const ep).cast::<c_void>(),
                    size_of::<NormParam>(),
                );
                gpu_run_kernel(pc, rows as u32, 1, 1, ROW_THREADS, 1, 1);
            });
        } else {
            let c = cmd.raw_mut();
            gpu_select_kernel(c, KERNELS.embed);
            gpu_bind_buffer(c, 0, &raw const EMBED_W, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.ids, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.cur, 0);
            gpu_copy_bytes(
                c,
                3,
                (&raw const ep).cast::<c_void>(),
                size_of::<NormParam>(),
            );
            gpu_run_kernel(c, rows as u32, 1, 1, ROW_THREADS, 1, 1);
        }

        let desc_base = (&raw const LAYER_DESC).cast::<LayerDesc>();
        for l in 0..NEMO_LAYERS {
            if args.is_prefill {
                PREFILL_LAYER_NOW = (l + 1) as c_int;
                if is_shutdown_requested() {
                    stopped = true;
                    break;
                }
            }
            let ld = desc_base.add(l);
            run_rmsnorm(
                cmd.raw_mut(),
                &raw const WORK.cur,
                0,
                &raw const (*ld).norm_w,
                &raw const WORK.normed,
                rows,
            );
            match (*ld).kind {
                LayerKind::Mamba => {
                    run_mamba_layer(
                        &mut cmd,
                        (*ld).sub_idx,
                        rows,
                        state0,
                        args.batched,
                        args.capture_verify,
                    );
                }
                LayerKind::Attn => {
                    run_attn_layer(
                        &mut cmd,
                        (*ld).sub_idx,
                        rows,
                        pos0,
                        max_pos,
                        state0,
                        args.batched,
                    );
                }
                LayerKind::Moe => {
                    run_moe_layer(
                        &mut cmd,
                        (*ld).sub_idx,
                        rows,
                        args.is_prefill,
                        args.wait,
                        &mut fast_moe,
                    );
                }
            }
        }

        if !stopped {
            if draft_on {
                let h_dst = if args.capture_verify {
                    &raw const WORK.verify_hidden
                } else {
                    &raw const WORK.mtp_h
                };
                let c = cmd.raw_mut();
                run_rmsnorm(
                    c,
                    &raw const WORK.cur,
                    0,
                    &raw const FINAL_NORM_W,
                    h_dst,
                    rows,
                );
                if args.logits_mode == LOGITS_LAST {
                    let last_off = (rows - 1) * LAST_HIDDEN_BYTES;
                    run_bf16_linear(
                        c,
                        &raw const LM_HEAD_W,
                        h_dst,
                        last_off,
                        &raw const WORK.logits,
                        LinearShape {
                            m: 1,
                            n: NEMO_VOCAB,
                            k: NEMO_DIM,
                        },
                        false,
                    );
                } else if args.logits_mode == LOGITS_ALL {
                    run_bf16_linear(
                        c,
                        &raw const LM_HEAD_W,
                        h_dst,
                        0,
                        &raw const WORK.logits,
                        LinearShape {
                            m: rows,
                            n: NEMO_VOCAB,
                            k: NEMO_DIM,
                        },
                        false,
                    );
                }
                if !args.capture_verify {
                    if args.batched {
                        encode_mtp_kv_sync(
                            &mut cmd,
                            &MtpKvSync {
                                emb: &raw const WORK.mtp_emb,
                                emb_off: 0,
                                h0: &raw const WORK.mtp_h_prev,
                                h_seq: &raw const WORK.mtp_h_prev,
                                use_h0: false,
                                rows,
                                kv_pos0: 0,
                                state: state0,
                                batched: true,
                            },
                        );
                    } else if pos0 == 0 && rows >= 2 {
                        encode_mtp_kv_sync(
                            &mut cmd,
                            &MtpKvSync {
                                emb: &raw const WORK.mtp_emb,
                                emb_off: LAST_HIDDEN_BYTES,
                                h0: &raw const WORK.mtp_h,
                                h_seq: &raw const WORK.mtp_h,
                                use_h0: false,
                                rows: rows - 1,
                                kv_pos0: 0,
                                state: state0,
                                batched: false,
                            },
                        );
                    } else if pos0 > 0 {
                        encode_mtp_kv_sync(
                            &mut cmd,
                            &MtpKvSync {
                                emb: &raw const WORK.mtp_emb,
                                emb_off: 0,
                                h0: &raw const (*state0).last_hidden,
                                h_seq: &raw const WORK.mtp_h,
                                use_h0: true,
                                rows,
                                kv_pos0: (pos0 - 1) as usize,
                                state: state0,
                                batched: false,
                            },
                        );
                    }
                }
            } else if args.logits_mode > LOGITS_NONE {
                let c = cmd.raw_mut();
                if args.logits_mode == LOGITS_LAST {
                    let last_off = (rows - 1) * LAST_HIDDEN_BYTES;
                    run_rmsnorm(
                        c,
                        &raw const WORK.cur,
                        last_off,
                        &raw const FINAL_NORM_W,
                        &raw const WORK.normed,
                        1,
                    );
                    run_bf16_linear(
                        c,
                        &raw const LM_HEAD_W,
                        &raw const WORK.normed,
                        0,
                        &raw const WORK.logits,
                        LinearShape {
                            m: 1,
                            n: NEMO_VOCAB,
                            k: NEMO_DIM,
                        },
                        false,
                    );
                } else {
                    run_rmsnorm(
                        c,
                        &raw const WORK.cur,
                        0,
                        &raw const FINAL_NORM_W,
                        &raw const WORK.normed,
                        rows,
                    );
                    run_bf16_linear(
                        c,
                        &raw const LM_HEAD_W,
                        &raw const WORK.normed,
                        0,
                        &raw const WORK.logits,
                        LinearShape {
                            m: rows,
                            n: NEMO_VOCAB,
                            k: NEMO_DIM,
                        },
                        false,
                    );
                }
            }
        }

        cmd.commit_now();
        model_sync();
        if !args.is_prefill {
            flush_fast_layers(&mut fast_moe, rows);
        }
        held_release_all();
        if args.is_prefill {
            expert_store_set_prompt_layer(EXPERT_STORE_RAW, -1);
        }

        if !stopped {
            if args.batched {
                let mtp_h = WORK.mtp_h.ptr.cast::<f32>();
                for r in 0..rows {
                    let sr = *args.states.add(r);
                    (*sr).pos = *args.pos.add(r) + 1;
                    if draft_on && !args.capture_verify {
                        ptr::copy_nonoverlapping(
                            mtp_h.add(r * NEMO_DIM),
                            (*sr).last_hidden.ptr.cast::<f32>(),
                            NEMO_DIM,
                        );
                    }
                }
            } else {
                (*state0).pos = pos0 + rows as c_int;
                if draft_on && !args.capture_verify {
                    ptr::copy_nonoverlapping(
                        WORK.mtp_h.ptr.cast::<f32>().add((rows - 1) * NEMO_DIM),
                        (*state0).last_hidden.ptr.cast::<f32>(),
                        NEMO_DIM,
                    );
                }
            }
        }
        !stopped
    }
}

// ---- Audio media preparation, LRU ASR cache, and CTC alignment ----

/// Decodes an uploaded encoded audio clip into 16 kHz mono PCM for prompt expansion.
unsafe extern "C" fn nemo_prepare_media(
    _dir: *const c_char,
    im: *mut Media,
    data: *const c_void,
    len: usize,
    error: *mut *const c_char,
) -> c_int {
    // SAFETY: Caller supplies writable `im` and `error` and readable `data[..len]`.
    unsafe {
        *im = Media::default();
        if data.is_null() || len == 0 {
            *error = c"empty audio input".as_ptr();
            return 0;
        }
        let mut n_samples: c_int = 0;
        let pcm = audio_decode_pcm_mono(
            data,
            len,
            NEMO_AUDIO_SAMPLE_RATE as c_int,
            AUDIO_MAX_DECODE_SECONDS,
            &raw mut n_samples,
            error,
        );
        if pcm.is_null() {
            return 0;
        }
        let ntokens = nemo_audio_token_count(n_samples);
        if ntokens <= 0 {
            libc::free(pcm.cast::<c_void>());
            *error = c"audio clip is too short to produce any tokens".as_ptr();
            return 0;
        }
        let raw_bytes = core::slice::from_raw_parts(data.cast::<u8>(), len);
        (*im).ntokens = ntokens;
        (*im).pcm = pcm;
        (*im).pcm_samples = n_samples;
        (*im).hash = fnv1a_bytes(raw_bytes);
        1
    }
}

/// Releases one ASR cache slot and updates the tracked byte total.
unsafe fn asr_cache_free_slot(idx: usize) {
    // SAFETY: `idx < ASR_CACHE_SLOTS`; `asr_bf16` is allocated on the C heap.
    unsafe {
        let slot = (&raw mut ASR_CACHE).cast::<AsrCacheEntry>().add(idx);
        if (*slot).asr_bf16.is_null() {
            return;
        }
        let bytes = ((*slot).ntokens as usize) * NEMO_AUDIO_ASR_DIM * size_of::<u16>();
        libc::free((*slot).asr_bf16.cast::<c_void>());
        *slot = AsrCacheEntry::EMPTY;
        ASR_CACHE_BYTES = ASR_CACHE_BYTES.saturating_sub(bytes);
    }
}

/// Clears every cached BF16 ASR encoder entry.
unsafe fn asr_cache_clear() {
    // SAFETY: Frees all slots inside `ASR_CACHE`.
    unsafe {
        for i in 0..ASR_CACHE_SLOTS {
            asr_cache_free_slot(i);
        }
    }
}

/// Looks up cached BF16 ASR states by encoded audio hash and optional source byte length.
unsafe fn asr_cache_find(hash: u64, source_len: usize) -> *mut AsrCacheEntry {
    // SAFETY: Scans `ASR_CACHE` on the engine thread and updates LRU stamp on hit.
    unsafe {
        let base = (&raw mut ASR_CACHE).cast::<AsrCacheEntry>();
        for i in 0..ASR_CACHE_SLOTS {
            let entry = base.add(i);
            if !(*entry).asr_bf16.is_null()
                && (*entry).hash == hash
                && (source_len == 0
                    || (*entry).source_len == 0
                    || (*entry).source_len == source_len)
            {
                ASR_CACHE_CLOCK += 1;
                (*entry).stamp = ASR_CACHE_CLOCK;
                return entry;
            }
        }
        ptr::null_mut()
    }
}

/// Inserts C-heap-owned `asr_bf16` into the bounded LRU cache, freeing it if oversized.
unsafe fn asr_cache_put(
    hash: u64,
    source_len: usize,
    pcm_samples: c_int,
    ntokens: c_int,
    asr_bf16: *mut u16,
) {
    // SAFETY: Takes ownership of C-heap `asr_bf16` and maintains `ASR_CACHE_BYTES`.
    unsafe {
        if asr_bf16.is_null() || ntokens <= 0 {
            libc::free(asr_bf16.cast::<c_void>());
            return;
        }
        let bytes = (ntokens as usize) * NEMO_AUDIO_ASR_DIM * size_of::<u16>();
        if bytes > ASR_CACHE_MAX_BYTES {
            libc::free(asr_bf16.cast::<c_void>());
            return;
        }
        let base = (&raw mut ASR_CACHE).cast::<AsrCacheEntry>();
        for i in 0..ASR_CACHE_SLOTS {
            let entry = base.add(i);
            if !(*entry).asr_bf16.is_null() && (*entry).hash == hash {
                asr_cache_free_slot(i);
            }
        }
        while ASR_CACHE_BYTES + bytes > ASR_CACHE_MAX_BYTES {
            let mut victim: Option<usize> = None;
            for i in 0..ASR_CACHE_SLOTS {
                let entry = base.add(i);
                if (*entry).asr_bf16.is_null() {
                    continue;
                }
                if victim.is_none_or(|v| (*entry).stamp < (*base.add(v)).stamp) {
                    victim = Some(i);
                }
            }
            let Some(v) = victim else {
                break;
            };
            asr_cache_free_slot(v);
        }
        let mut slot = 0usize;
        let mut chosen = false;
        for i in 0..ASR_CACHE_SLOTS {
            let entry = base.add(i);
            if (*entry).asr_bf16.is_null() {
                slot = i;
                break;
            }
            if !chosen || (*entry).stamp < (*base.add(slot)).stamp {
                slot = i;
                chosen = true;
            }
        }
        if !(*base.add(slot)).asr_bf16.is_null() {
            asr_cache_free_slot(slot);
        }
        ASR_CACHE_CLOCK += 1;
        *base.add(slot) = AsrCacheEntry {
            hash,
            source_len,
            pcm_samples,
            ntokens,
            asr_bf16,
            stamp: ASR_CACHE_CLOCK,
        };
        ASR_CACHE_BYTES += bytes;
    }
}

/// Encodes `im.pcm` via the perception audio encoder and caches pre-fusion ASR states if useful.
unsafe extern "C" fn nemo_encode_media(im: *mut Media) -> c_int {
    // SAFETY: Runs lazily opened audio encoder and accounts encoded BF16 rows in `WORK_SLOT`.
    unsafe {
        if !HAS_AUDIO || im.is_null() || (*im).pcm.is_null() || (*im).pcm_samples <= 0 {
            return 0;
        }
        let dir_ptr = (&raw const MODEL_DIR).cast::<c_char>();
        if AUDIO_ENC.is_null() {
            AUDIO_ENC = nemo_audio_open(GPU, (*WORK_SLOT).account, WORK_SLOT, dir_ptr);
            if AUDIO_ENC.is_null() {
                return 0;
            }
        }
        nemo_audio_pin(AUDIO_ENC, 1);
        let mut emb: *mut f32 = ptr::null_mut();
        let mut asr_bf16: *mut u16 = ptr::null_mut();
        let mut ntokens: c_int = 0;
        let capture_asr = nemo_ctc_available(dir_ptr) != 0;
        let mut err: [c_char; AUDIO_ERR_CAP] = [0; AUDIO_ERR_CAP];
        let asr_out = if capture_asr {
            &raw mut asr_bf16
        } else {
            ptr::null_mut()
        };
        let ok = nemo_audio_encode_with_asr(
            AUDIO_ENC,
            (*im).pcm,
            (*im).pcm_samples,
            ptr::null(),
            &raw mut emb,
            asr_out,
            &raw mut ntokens,
            err.as_mut_ptr(),
            AUDIO_ERR_CAP,
        );
        nemo_audio_pin(AUDIO_ENC, 0);
        if ok == 0 || emb.is_null() || ntokens != (*im).ntokens {
            libc::free(asr_bf16.cast::<c_void>());
            libc::free(emb.cast::<c_void>());
            return 0;
        }
        let count = (ntokens as usize) * NEMO_DIM;
        let rows = memory_host_alloc(WORK_SLOT, count * size_of::<u16>()).cast::<u16>();
        if rows.is_null() {
            libc::free(asr_bf16.cast::<c_void>());
            libc::free(emb.cast::<c_void>());
            return 0;
        }
        for i in 0..count {
            *rows.add(i) = f32_to_bf16(*emb.add(i));
        }
        libc::free(emb.cast::<c_void>());
        if !asr_bf16.is_null() {
            asr_cache_put((*im).hash, 0, (*im).pcm_samples, ntokens, asr_bf16);
        }
        libc::free((*im).pcm.cast::<c_void>());
        (*im).pcm = ptr::null_mut();
        (*im).pcm_samples = 0;
        (*im).rows = rows;
        (*im).memory = WORK_SLOT;
        1
    }
}

/// Returns non-zero when checkpoint directory `dir` contains `model-ctc-bf16.safetensors`.
unsafe extern "C" fn nemo_can_align_audio(dir: *const c_char) -> c_int {
    // SAFETY: Forwards NUL-terminated path to `nemo_ctc_available`.
    unsafe { nemo_ctc_available(dir) }
}

/// Aligns UTF-8 `transcript[..transcript_len]` against encoded audio bytes with word timestamps.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn nemo_align_audio(
    audio_data: *const c_void,
    audio_len: usize,
    transcript: *const c_char,
    transcript_len: usize,
    wait: *const PassWait,
    out_words: *mut *mut AudioWord,
    out_count: *mut c_int,
    out_duration: *mut c_double,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Validates inputs, uses cached or freshly encoded ASR states, and allocates output on the C heap.
    unsafe {
        if !out_words.is_null() {
            *out_words = ptr::null_mut();
        }
        if !out_count.is_null() {
            *out_count = 0;
        }
        if !out_duration.is_null() {
            *out_duration = 0.0;
        }
        let dir_ptr = (&raw const MODEL_DIR).cast::<c_char>();
        if !HAS_AUDIO || nemo_ctc_available(dir_ptr) == 0 {
            write_c_error(
                error,
                error_cap,
                "checkpoint does not include model-ctc-bf16.safetensors",
            );
            return 0;
        }
        if audio_data.is_null() || audio_len == 0 {
            write_c_error(error, error_cap, "empty audio input");
            return 0;
        }

        let audio_slice = core::slice::from_raw_parts(audio_data.cast::<u8>(), audio_len);
        let hash = fnv1a_bytes(audio_slice);
        let mut owned_asr: *mut u16 = ptr::null_mut();
        let mut ntokens: c_int = 0;
        let mut pcm_samples: c_int = 0;

        let hit = asr_cache_find(hash, audio_len);
        let asr_ptr: *const u16 = if !hit.is_null() {
            ntokens = (*hit).ntokens;
            pcm_samples = (*hit).pcm_samples;
            (*hit).asr_bf16
        } else {
            let mut dec_err: *const c_char = ptr::null();
            let pcm = audio_decode_pcm_mono(
                audio_data,
                audio_len,
                NEMO_AUDIO_SAMPLE_RATE as c_int,
                AUDIO_MAX_DECODE_SECONDS,
                &raw mut pcm_samples,
                &raw mut dec_err,
            );
            if pcm.is_null() {
                let msg = if dec_err.is_null() {
                    "failed to decode audio".to_owned()
                } else {
                    CStr::from_ptr(dec_err).to_string_lossy().into_owned()
                };
                write_c_error(error, error_cap, &msg);
                return 0;
            }
            if AUDIO_ENC.is_null() {
                AUDIO_ENC = nemo_audio_open(GPU, (*WORK_SLOT).account, WORK_SLOT, dir_ptr);
                if AUDIO_ENC.is_null() {
                    libc::free(pcm.cast::<c_void>());
                    write_c_error(error, error_cap, "failed to open perception audio encoder");
                    return 0;
                }
            }
            nemo_audio_pin(AUDIO_ENC, 1);
            let enc_ok = nemo_audio_encode_asr_only(
                AUDIO_ENC,
                pcm,
                pcm_samples,
                wait,
                &raw mut owned_asr,
                &raw mut ntokens,
                error,
                error_cap,
            );
            nemo_audio_pin(AUDIO_ENC, 0);
            libc::free(pcm.cast::<c_void>());
            if enc_ok == 0 || owned_asr.is_null() || ntokens <= 0 {
                libc::free(owned_asr.cast::<c_void>());
                return 0;
            }
            owned_asr
        };

        if CTC_ALIGNER.is_null() {
            CTC_ALIGNER = nemo_ctc_open(GPU, (*WORK_SLOT).account, WORK_SLOT, dir_ptr);
            if CTC_ALIGNER.is_null() {
                libc::free(owned_asr.cast::<c_void>());
                write_c_error(
                    error,
                    error_cap,
                    "failed to open model-ctc-bf16.safetensors",
                );
                return 0;
            }
        }

        let duration = f64::from(pcm_samples) / (NEMO_AUDIO_SAMPLE_RATE as f64);
        let mut ctc_words: *mut NemoCtcWord = ptr::null_mut();
        let mut count: c_int = 0;
        nemo_ctc_pin(CTC_ALIGNER, 1);
        let ok = nemo_ctc_align(
            CTC_ALIGNER,
            asr_ptr,
            ntokens,
            duration,
            transcript,
            transcript_len,
            wait,
            &raw mut ctc_words,
            &raw mut count,
            error,
            error_cap,
        );
        nemo_ctc_pin(CTC_ALIGNER, 0);

        if !owned_asr.is_null() {
            asr_cache_put(hash, audio_len, pcm_samples, ntokens, owned_asr);
        }
        if ok == 0 {
            libc::free(ctc_words.cast::<c_void>());
            return 0;
        }

        let words: *mut AudioWord = if count > 0 {
            let dst = c_alloc_zeroed::<AudioWord>(count as usize);
            for i in 0..(count as usize) {
                let cw = *ctc_words.add(i);
                *dst.add(i) = AudioWord {
                    byte_start: cw.byte_start,
                    byte_end: cw.byte_end,
                    start: cw.start,
                    end: cw.end,
                };
            }
            dst
        } else {
            ptr::null_mut()
        };
        libc::free(ctc_words.cast::<c_void>());
        if !out_words.is_null() {
            *out_words = words;
        } else {
            libc::free(words.cast::<c_void>());
        }
        if !out_count.is_null() {
            *out_count = count;
        }
        if !out_duration.is_null() {
            *out_duration = duration;
        }
        1
    }
}

/// Records encoded audio media items whose placeholder spans appear in subsequent prefills.
unsafe extern "C" fn nemo_set_prefill_media(im: *const Media, n: c_int) {
    // SAFETY: Writes pass-local `PREFILL_MEDIA` and `PREFILL_MEDIA_COUNT`.
    unsafe {
        PREFILL_MEDIA = im;
        PREFILL_MEDIA_COUNT = n;
    }
}

// ---- ModelOps entry points ----

/// Loads the Nemotron checkpoint into GPU memory and starts its routed expert store.
unsafe extern "C" fn nemo_load(
    g: *mut Gpu,
    work_mem: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) -> c_int {
    // SAFETY: Leaves backbone pin and request-running active on success; clears both on failure.
    unsafe {
        init_model_metadata(g, work_mem, dir, o);

        let wg = TEXT_WEIGHTS_RAW;
        let store = EXPERT_STORE_RAW;
        let slot = weight_group_slot(wg);
        memory_pin(slot, 1);
        expert_store_set_request_running(store, 1);
        if WORK.cap_rows > NEMO_MAX_BATCH_ROWS {
            model_sync();
            free_work(&raw mut WORK);
        }
        expert_store_set_pass_rows(store, 1);
        let fixed = (*WORK_SLOT).payload.saturating_sub(work_resizable_bytes());
        let minimum = weight_group_required_bytes(wg)
            + fixed
            + estimate_work_bytes(NEMO_MAX_BATCH_ROWS)
            + expert_store_minimum_bytes(store, NEMO_MOE_LAYERS as c_int);
        if memory_wait_for_minimum((*slot).account, minimum) == 0 || weight_group_load(wg) == 0 {
            memory_pin(slot, 0);
            expert_store_set_request_running(store, 0);
            return 0;
        }
        weight_group_set_resident(wg, 1);
        gpu_commit_residency(GPU);

        let mut cell = ptr::replace(&raw mut EXPERT_STORE_CELL, None)
            .unwrap_or_else(|| die_msg("nemotron: expert store handle is currently borrowed"));
        if !cell.is_running() {
            allocate_expert_tables();
        }
        let running = cell.ensure_started(StoreBudget::Auto, LayerCount::new(NEMO_MOE_LAYERS));
        if ACTIVE_DRAFTS > 0 {
            refresh_mtp_expert_table();
        }
        let _ = running.preload_if_fits();
        let _ = ptr::replace(&raw mut EXPERT_STORE_CELL, Some(cell));

        if is_shutdown_requested() {
            memory_pin(slot, 0);
            expert_store_set_request_running(store, 0);
            return 0;
        }

        refresh_after_load();
        1
    }
}

/// Returns the dense backbone weight accounting slot, or null before initialization.
unsafe extern "C" fn nemo_dense_weight_slot() -> *mut MemorySlot {
    // SAFETY: Reads `TEXT_WEIGHTS_RAW` initialized during open/load.
    unsafe {
        if TEXT_WEIGHTS_RAW.is_null() {
            ptr::null_mut()
        } else {
            weight_group_slot(TEXT_WEIGHTS_RAW)
        }
    }
}

/// Marks whether a request is running so cached expert slots remain protected.
unsafe extern "C" fn nemo_set_request_running(running: c_int) {
    // SAFETY: Forwards flag to `EXPERT_STORE_RAW` when initialized.
    unsafe {
        if !EXPERT_STORE_RAW.is_null() {
            expert_store_set_request_running(EXPERT_STORE_RAW, running);
        }
    }
}

/// Returns total bytes currently held inside the routed expert store.
unsafe extern "C" fn nemo_cache_bytes() -> u64 {
    // SAFETY: Reads `EXPERT_STORE_RAW` when initialized.
    unsafe {
        if EXPERT_STORE_RAW.is_null() {
            0
        } else {
            expert_store_bytes(EXPERT_STORE_RAW)
        }
    }
}

/// Static MoE routing geometry for Nemotron-H (`23` MoE layers, `top-6`, `128` experts).
pub(super) const NEMO_ROUTED_GEOMETRY: crate::bytes::RoutedGeometry =
    crate::bytes::RoutedGeometry::new(
        crate::bytes::RoutedLayers::exact::<NEMO_MOE_LAYERS>(),
        crate::bytes::ActiveExpertsPerLayer::exact::<NEMO_TOPK>(),
        crate::bytes::ExpertsPerLayer::exact::<NEMO_EXPERTS>(),
    );

/// Writes routed expert IDs and source codes chosen for decode `row` across all 23 MoE layers.
pub(super) fn nemo_read_routes(row: usize, mut out: crate::bytes::RouteRowMut<'_>) -> bool {
    // SAFETY: Validates `row` bounds before copying fixed-size 23 x 6 route arrays.
    unsafe {
        let steps = ROUTE_STEPS;
        if row >= ROUTE_DECODE_CAP || steps == 0 {
            return false;
        }
        let row_steps = &*(&raw const ROUTE_STEP)
            .cast::<[u64; NEMO_MOE_LAYERS]>()
            .add(row);
        if row_steps.iter().any(|&st| st != steps) {
            return false;
        }
        let ids = &*(&raw const ROUTE_ID)
            .cast::<[[u16; NEMO_TOPK]; NEMO_MOE_LAYERS]>()
            .add(row);
        let from = &*(&raw const ROUTE_FROM)
            .cast::<[[u8; NEMO_TOPK]; NEMO_MOE_LAYERS]>()
            .add(row);
        out.copy_layers(ids, from)
    }
}

/// Populates runtime counters and expert-store statistics into `c`.
unsafe extern "C" fn nemo_read_counters(c: *mut ModelCounters) {
    // SAFETY: Caller supplies a writable `ModelCounters` pointer.
    unsafe {
        let summary = memory_summary_now();
        *c = ModelCounters {
            decode_rows: DECODE_ROWS_COUNT,
            prefill_rows: PREFILL_ROWS_COUNT,
            decode_seconds: DECODE_SECONDS_TOTAL,
            decode_gpu_seconds: DECODE_GPU_SECONDS_TOTAL,
            prefill_layer: PREFILL_LAYER_NOW,
            prefill_rows_now: PREFILL_ROWS_NOW,
            layers: NEMO_LAYERS as c_int,
            dense_bytes: summary.dense_bytes.get(),
            required_bytes: summary.required_bytes.get(),
            decode: DECODE_STATS,
            prefill: PREFILL_STATS,
            experts: (NEMO_MOE_LAYERS * NEMO_EXPERTS) as c_int,
            ..ModelCounters::default()
        };
        (*c).set_routed_geometry(NEMO_ROUTED_GEOMETRY);
        let store = EXPERT_STORE_RAW;
        if store.is_null() {
            return;
        }
        (*c).cache = *expert_stats();
        (*c).cache_bytes = expert_store_bytes(store);
        (*c).slot_bytes = expert_store_slot_bytes(store);
        (*c).cache_slots = expert_store_slot_count(store);
        (*c).mapped = expert_store_mapped_count(store);
        (*c).cap = expert_store_slot_limit(store);
        (*c).max_slots = expert_store_slot_maximum(store);
        (*c).uncached_bytes = expert_store_bytes_without_slot(store, &raw mut (*c).uncached);
    }
}

/// Returns the fixed output vocabulary size (`131072`).
unsafe extern "C" fn nemo_vocab_size() -> c_int {
    NEMO_VOCAB as c_int
}

/// Returns the maximum distinct states decoded together in one pass (`8`).
unsafe extern "C" fn nemo_max_rows() -> c_int {
    NEMO_MAX_BATCH_ROWS as c_int
}

/// Returns the maximum sequential rows evaluated in one verify pass (`16`).
unsafe extern "C" fn nemo_max_verify() -> c_int {
    NEMO_MAX_VERIFY as c_int
}

/// Returns active MTP draft proposals per pass (`0..=8`).
unsafe extern "C" fn nemo_drafts_per_pass() -> c_int {
    // SAFETY: Single engine thread read of `ACTIVE_DRAFTS`.
    unsafe { ACTIVE_DRAFTS }
}

/// Returns safe state rewind margin (`0` for Mamba-2 SSM states).
unsafe extern "C" fn nemo_rewind_margin() -> c_int {
    0
}

/// Returns non-zero when `token` terminates assistant generation.
pub(super) unsafe extern "C" fn nemo_is_stop_token(token: c_int) -> c_int {
    // SAFETY: Reads `EOS_TOKENS[..N_EOS_TOKENS]` initialized at config parse time.
    unsafe {
        let n = N_EOS_TOKENS;
        let ptr_eos = (&raw const EOS_TOKENS).cast::<c_int>();
        for i in 0..n {
            if *ptr_eos.add(i) == token {
                return 1;
            }
        }
        0
    }
}

/// Indicates that Nemotron resumes from rolling snapshots rather than token replay (`-1`).
unsafe extern "C" fn nemo_replay_rows(_k: c_int) -> c_int {
    -1
}

/// Prefills positions `from..n` of `ms` in memory-admitted chunks, capturing optional snapshot.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn nemo_prefill(
    ms: *mut ModelState,
    tokens: *const c_int,
    n: c_int,
    from: c_int,
    _replay: c_int,
    capture: c_int,
    captured: *mut *mut ModelSnapshot,
    every: *mut c_float,
    wait: *const PassWait,
) -> *const c_float {
    if from < 0 || from >= n {
        die_msg(&format!("nemotron: invalid prefill range [{from}, {n})"));
    }
    let s = ms.cast::<NemoState>();
    // SAFETY: Caller provides valid state `ms` and `tokens[..n]`; yields cleanly via `pass_wait`.
    unsafe {
        if from == 0 {
            ptr::write_bytes((*s).conv_state.ptr, 0, CONV_TOTAL_BYTES);
            ptr::write_bytes((*s).ssm_state.ptr, 0, SSM_TOTAL_BYTES);
            if ACTIVE_DRAFTS > 0 {
                ptr::write_bytes((*s).last_hidden.ptr, 0, LAST_HIDDEN_BYTES);
            }
            (*s).pos = 0;
        } else if (*s).pos != from {
            let cur_pos = (*s).pos;
            die_msg(&format!(
                "nemotron: prefill from {from} does not match Mamba state position {cur_pos}"
            ));
        }

        PREFILL_ROWS_NOW = n - from;
        let c0 = *expert_stats();
        let mut stopped = false;
        let mut pos = from;
        while pos < n {
            if is_shutdown_requested() {
                stopped = true;
                break;
            }
            let mut rem = n - pos;
            if capture > pos && pos + rem > capture {
                rem = capture - pos;
            }
            let chunk = prepare_rows(rem as usize, true, false);
            if chunk == 0 {
                stopped = true;
                break;
            }
            let chunk_i = chunk as c_int;
            let is_last = pos + chunk_i == n;
            let logits_mode = if !every.is_null() {
                LOGITS_ALL
            } else if is_last {
                LOGITS_LAST
            } else {
                LOGITS_NONE
            };
            let ok = run_forward(&ForwardArgs {
                states: &raw const s,
                tokens: tokens.add(pos as usize),
                pos: &raw const pos,
                rows: chunk,
                batched: false,
                is_prefill: true,
                logits_mode,
                capture_verify: false,
                wait,
            });
            if !ok {
                stopped = true;
                break;
            }
            if !every.is_null() {
                ptr::copy_nonoverlapping(
                    WORK.logits.ptr.cast::<f32>(),
                    every.add(((pos - from) as usize) * NEMO_VOCAB),
                    chunk * NEMO_VOCAB,
                );
            }
            pos += chunk_i;
            PREFILL_ROWS_COUNT += chunk as u64;
            if capture >= 0 && pos == capture && !captured.is_null() {
                *captured = nemo_snapshot_take(ms, capture, ptr::null());
            }
        }
        expert_store_age_and_resize(EXPERT_STORE_RAW);
        stats_add(&raw mut PREFILL_STATS, &c0);
        PREFILL_LAYER_NOW = 0;
        PREFILL_ROWS_NOW = 0;
        if stopped {
            if !captured.is_null() && !(*captured).is_null() {
                nemo_snapshot_free(*captured);
                *captured = ptr::null_mut();
            }
            return ptr::null();
        }
        if !every.is_null() {
            every.add(((n - from - 1) as usize) * NEMO_VOCAB)
        } else {
            WORK.logits.ptr.cast::<f32>()
        }
    }
}

/// Decodes one token for each of `m` distinct sequence states and returns logits.
pub(super) unsafe extern "C" fn nemo_decode_rows(
    states: *const *mut ModelState,
    tokens: *const c_int,
    pos: *const c_int,
    m: c_int,
) -> *const c_float {
    if m < 1 || (m as usize) > NEMO_MAX_BATCH_ROWS {
        die_msg(&format!("nemotron: invalid decode batch size {m}"));
    }
    let m_u = m as usize;
    // SAFETY: Caller supplies `m` live states, tokens, and matching sequence positions.
    unsafe {
        if prepare_rows(m_u, false, false) == 0 {
            return ptr::null();
        }
        let c0 = *expert_stats();
        let t0 = monotonic_seconds();
        let g0 = gpu_times(GPU);
        ROUTE_STEPS += 1;
        let mut s_arr = [ptr::null_mut::<NemoState>(); NEMO_MAX_BATCH_ROWS];
        for (i, slot) in s_arr.iter_mut().take(m_u).enumerate() {
            let sr = (*states.add(i)).cast::<NemoState>();
            let pi = *pos.add(i);
            if (*sr).pos != pi {
                let cur_pos = (*sr).pos;
                die_msg(&format!(
                    "nemotron: decode pos {pi} does not match Mamba state pos {cur_pos}"
                ));
            }
            *slot = sr;
        }
        let batched = m_u > 1;
        let logits_mode = if m_u == 1 { LOGITS_LAST } else { LOGITS_ALL };
        let _ = run_forward(&ForwardArgs {
            states: s_arr.as_ptr(),
            tokens,
            pos,
            rows: m_u,
            batched,
            is_prefill: false,
            logits_mode,
            capture_verify: false,
            wait: ptr::null(),
        });
        expert_store_age_and_resize(EXPERT_STORE_RAW);
        stats_add(&raw mut DECODE_STATS, &c0);
        let g1 = gpu_times(GPU);
        DECODE_ROWS_COUNT += m_u as u64;
        DECODE_SECONDS_TOTAL += monotonic_seconds() - t0;
        DECODE_GPU_SECONDS_TOTAL += g1.busy_seconds - g0.busy_seconds;
        WORK.logits.ptr.cast::<f32>()
    }
}

/// Proposes `n` greedy draft tokens after `token` at `pos` inside one GPU command buffer.
pub(super) unsafe extern "C" fn nemo_propose_drafts(
    ms: *mut ModelState,
    token: c_int,
    pos: c_int,
    drafts: *mut c_int,
    n: c_int,
    _sampler: *mut Sampler,
) -> *const c_double {
    // SAFETY: Caller supplies a live state at `pos >= 1` and writable `drafts[..n]`.
    unsafe {
        let active = ACTIVE_DRAFTS;
        if active == 0 {
            die_msg("nemotron: MTP draft head is not active");
        }
        if n < 1 || n > active {
            die_msg(&format!(
                "nemotron: MTP propose requires 1 to {active} drafts (got {n})"
            ));
        }
        if pos < 1 {
            die_msg(&format!(
                "nemotron: MTP propose requires pos >= 1 (got {pos})"
            ));
        }
        if token < 0 || (token as usize) >= NEMO_VOCAB {
            die_msg(&format!("nemotron: MTP propose got invalid token {token}"));
        }

        let s = ms.cast::<NemoState>();
        if (*s).pos != pos {
            let cur_pos = (*s).pos;
            die_msg(&format!(
                "nemotron: MTP propose pos {pos} does not match state pos {cur_pos}"
            ));
        }
        if prepare_rows(1, false, false) == 0 {
            die_msg("nemotron: out of memory preparing MTP draft pass");
        }
        ensure_work(1, 0);
        state_prepare_write(s, pos - 1, n);

        *WORK.mtp_tok.ptr.cast::<i32>() = token;

        let ep = NormParam {
            dim: NEMO_DIM as u32,
            round: 0,
            eps: RMS_EPS,
        };
        let ehp = MtpEhParam {
            rows: 1,
            dim: NEMO_DIM as u32,
            use_h0: 0,
            eps: RMS_EPS,
        };
        let rp = RouteParam {
            rows: 1,
            experts: NEMO_EXPERTS as u32,
            topk: NEMO_TOPK as u32,
            scale: ROUTE_SCALE,
        };
        let m_topk = [1u32, NEMO_TOPK as u32];
        let mp_up = MoeParam {
            n: NEMO_MOE_INTER as u32,
            k: NEMO_DIM as u32,
            npairs: NEMO_TOPK as u32,
            ntiles: NEMO_TOPK as u32,
        };
        let mp_dn = MoeParam {
            n: NEMO_DIM as u32,
            k: NEMO_MOE_INTER as u32,
            npairs: NEMO_TOPK as u32,
            ntiles: NEMO_TOPK as u32,
        };
        let mcp = MoeCombineParam {
            rows: 1,
            dim: NEMO_DIM as u32,
            topk: NEMO_TOPK as u32,
        };
        let up = UnembedParam {
            vocab: NEMO_VOCAB as u32,
            k: NEMO_DIM as u32,
        };
        let nparts_u = UNEMBED_PARTS as u32;
        let gx_up = (NEMO_MOE_INTER as u32).div_ceil(MOE_MV_ROWS_PER_TG);
        let gx_dn = (NEMO_DIM as u32).div_ceil(MOE_MV_ROWS_PER_TG);
        let mtp = &raw const MTP;
        let slice_bytes = (*s).kv.layout.slice_bytes as u32;
        let page_shift = (*s).kv.layout.page_shift;
        let kv_base_off =
            ((NEMO_ATTN_LAYERS * NEMO_KV_SLICES_PER_LAYER) as u64) * u64::from(slice_bytes);
        let kv_addrs = &raw const (*s).kv.gpu_addrs;

        let mut cmd = NemoCmd::begin_serial(GPU);
        let c = cmd.raw_mut();
        for d in 0..(n as usize) {
            let kv_pos = (pos - 1) as usize + d;

            gpu_select_kernel(c, KERNELS.embed);
            gpu_bind_buffer(c, 0, &raw const EMBED_W, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.mtp_tok, d * size_of::<i32>());
            gpu_bind_buffer(c, 2, &raw const WORK.mtp_emb, 0);
            gpu_copy_bytes(
                c,
                3,
                (&raw const ep).cast::<c_void>(),
                size_of::<NormParam>(),
            );
            gpu_run_kernel(c, 1, 1, 1, ROW_THREADS, 1, 1);

            let prev_h = if d == 0 {
                &raw const (*s).last_hidden
            } else {
                &raw const WORK.mtp_h
            };
            gpu_select_kernel(c, KERNELS.mtp_eh_cat);
            gpu_bind_buffer(c, 0, &raw const WORK.mtp_emb, 0);
            gpu_bind_buffer(c, 1, prev_h, 0);
            gpu_bind_buffer(c, 2, prev_h, 0);
            gpu_bind_buffer(c, 3, &raw const (*mtp).enorm_w, 0);
            gpu_bind_buffer(c, 4, &raw const (*mtp).hnorm_w, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.mtp_eh, 0);
            gpu_copy_bytes(
                c,
                6,
                (&raw const ehp).cast::<c_void>(),
                size_of::<MtpEhParam>(),
            );
            gpu_run_kernel(c, 1, 1, 1, ROW_THREADS, 1, 1);

            run_fp8_linear(
                c,
                &raw const (*mtp).eh_proj,
                &raw const WORK.mtp_eh,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.cur,
                    y_off: 0,
                    m: 1,
                    act: ACT_NONE,
                    prepacked: false,
                },
            );

            run_rmsnorm(
                c,
                &raw const WORK.cur,
                0,
                &raw const (*mtp).attn_norm_w,
                &raw const WORK.normed,
                1,
            );
            run_fp8_linear(
                c,
                &raw const (*mtp).q,
                &raw const WORK.normed,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.q_raw,
                    y_off: 0,
                    m: 1,
                    act: ACT_NONE,
                    prepacked: false,
                },
            );
            run_fp8_linear(
                c,
                &raw const (*mtp).k,
                &raw const WORK.normed,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.k_raw,
                    y_off: 0,
                    m: 1,
                    act: ACT_NONE,
                    prepacked: false,
                },
            );
            run_fp8_linear(
                c,
                &raw const (*mtp).v,
                &raw const WORK.normed,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.v_raw,
                    y_off: 0,
                    m: 1,
                    act: ACT_NONE,
                    prepacked: false,
                },
            );

            let qp = QkvParam {
                rows: 1,
                q_stride: 1,
                pos0: kv_pos as u32,
                batched: 0,
                kv_base_off,
                slice_bytes,
                page_shift,
            };
            gpu_select_kernel(c, KERNELS.qkv_store);
            gpu_bind_buffer(c, 0, &raw const WORK.q_raw, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.k_raw, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.v_raw, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.q_hm, 0);
            gpu_bind_buffer(c, 4, kv_addrs, 0);
            gpu_bind_buffer(c, 5, kv_addrs, 0);
            gpu_bind_buffer(c, 6, kv_addrs, 0);
            gpu_bind_buffer(c, 7, kv_addrs, 0);
            gpu_bind_buffer(c, 8, &raw const WORK.mtp_kv_tgt, 0);
            gpu_copy_bytes(
                c,
                9,
                (&raw const qp).cast::<c_void>(),
                size_of::<QkvParam>(),
            );
            gpu_run_kernel(c, QKV_SLOTS, 1, 1, QKV_THREADS, 1, 1);

            let total_k = kv_pos + 1;
            let nparts = total_k
                .div_ceil(DECODE_PART_TARGET)
                .clamp(1, MAX_DECODE_PARTS);
            let adp = AttnDecodeParam {
                rows: 1,
                q_stride: 1,
                pos0: kv_pos as u32,
                nparts: nparts as u32,
                part_stride: MAX_DECODE_PARTS as u32,
                batched: 0,
                kv_base_off,
                slice_bytes,
                page_shift,
            };
            gpu_select_kernel(c, KERNELS.attend_part);
            gpu_bind_buffer(c, 0, &raw const WORK.q_hm, 0);
            gpu_bind_buffer(c, 1, kv_addrs, 0);
            gpu_bind_buffer(c, 2, kv_addrs, 0);
            gpu_bind_buffer(c, 3, kv_addrs, 0);
            gpu_bind_buffer(c, 4, kv_addrs, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.mtp_kv_tgt, 0);
            gpu_bind_buffer(c, 6, &raw const WORK.attn_part, 0);
            gpu_copy_bytes(
                c,
                7,
                (&raw const adp).cast::<c_void>(),
                size_of::<AttnDecodeParam>(),
            );
            gpu_run_kernel(
                c,
                NEMO_KV_HEADS as u32,
                nparts as u32,
                1,
                DECODE_PART_THREADS,
                1,
                1,
            );

            gpu_select_kernel(c, KERNELS.attend_combine);
            gpu_bind_buffer(c, 0, &raw const WORK.attn_part, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.attn_out, 0);
            gpu_copy_bytes(
                c,
                2,
                (&raw const adp).cast::<c_void>(),
                size_of::<AttnDecodeParam>(),
            );
            gpu_run_kernel(c, NEMO_HEADS as u32, 1, 1, DECODE_COMBINE_THREADS, 1, 1);

            run_fp8_linear(
                c,
                &raw const (*mtp).o,
                &raw const WORK.attn_out,
                Fp8Call {
                    res: &raw const WORK.cur,
                    y: &raw const WORK.cur,
                    y_off: 0,
                    m: 1,
                    act: ACT_NONE,
                    prepacked: false,
                },
            );

            run_rmsnorm(
                c,
                &raw const WORK.cur,
                0,
                &raw const (*mtp).moe_norm_w,
                &raw const WORK.normed,
                1,
            );
            run_fp8_linear(
                c,
                &raw const (*mtp).shared_up,
                &raw const WORK.normed,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.shared_h,
                    y_off: 0,
                    m: 1,
                    act: ACT_RELU2,
                    prepacked: false,
                },
            );
            run_fp8_linear(
                c,
                &raw const (*mtp).shared_down,
                &raw const WORK.shared_h,
                Fp8Call {
                    res: ptr::null(),
                    y: &raw const WORK.shared_out,
                    y_off: 0,
                    m: 1,
                    act: ACT_NONE,
                    prepacked: false,
                },
            );

            run_bf16_linear(
                c,
                &raw const (*mtp).router_w,
                &raw const WORK.normed,
                0,
                &raw const WORK.route_logits,
                LinearShape {
                    m: 1,
                    n: NEMO_EXPERTS,
                    k: NEMO_DIM,
                },
                false,
            );
            gpu_select_kernel(c, KERNELS.route_topk);
            gpu_bind_buffer(c, 0, &raw const WORK.route_logits, 0);
            gpu_bind_buffer(c, 1, &raw const (*mtp).router_bias, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.route_ids, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.route_w, 0);
            gpu_copy_bytes(
                c,
                4,
                (&raw const rp).cast::<c_void>(),
                size_of::<RouteParam>(),
            );
            gpu_run_kernel(c, 1, 1, 1, ROUTE_THREADS, 1, 1);

            gpu_select_kernel(c, KERNELS.moe_group);
            gpu_bind_buffer(c, 0, &raw const WORK.route_ids, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.route_w, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.ptok, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.pw, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.tp, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.tiles, 0);
            gpu_copy_bytes(
                c,
                6,
                m_topk.as_ptr().cast::<c_void>(),
                size_of::<[u32; 2]>(),
            );
            gpu_run_kernel(c, 1, 1, 1, ROUTE_THREADS, 1, 1);

            gpu_select_kernel(c, KERNELS.moe_fp8_up_mv);
            gpu_bind_buffer(c, 0, &raw const MTP_EXP_TABLE, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.normed, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.ptok, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.tiles, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.h_bf16, 0);
            gpu_copy_bytes(
                c,
                5,
                (&raw const mp_up).cast::<c_void>(),
                size_of::<MoeParam>(),
            );
            gpu_run_kernel(c, gx_up, NEMO_TOPK as u32, 1, MOE_MV_THREADS, 1, 1);

            gpu_select_kernel(c, KERNELS.moe_fp8_dn_mv);
            gpu_bind_buffer(c, 0, &raw const MTP_EXP_TABLE, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.h_bf16, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.pw, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.tiles, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.y_pair, 0);
            gpu_copy_bytes(
                c,
                5,
                (&raw const mp_dn).cast::<c_void>(),
                size_of::<MoeParam>(),
            );
            gpu_run_kernel(c, gx_dn, NEMO_TOPK as u32, 1, MOE_MV_THREADS, 1, 1);

            gpu_select_kernel(c, KERNELS.moe_combine_add);
            gpu_bind_buffer(c, 0, &raw const WORK.y_pair, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.tp, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.shared_out, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.cur, 0);
            gpu_copy_bytes(
                c,
                4,
                (&raw const mcp).cast::<c_void>(),
                size_of::<MoeCombineParam>(),
            );
            gpu_run_kernel(
                c,
                (NEMO_DIM as u32).div_ceil(MOE_COMBINE_THREADS),
                1,
                1,
                MOE_COMBINE_THREADS,
                1,
                1,
            );

            run_rmsnorm(
                c,
                &raw const WORK.cur,
                0,
                &raw const (*mtp).final_norm_w,
                &raw const WORK.mtp_h,
                1,
            );

            gpu_select_kernel(c, KERNELS.unembed_argmax_part);
            gpu_bind_buffer(c, 0, &raw const LM_HEAD_W, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.mtp_h, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.mtp_argmax, 0);
            gpu_copy_bytes(
                c,
                3,
                (&raw const up).cast::<c_void>(),
                size_of::<UnembedParam>(),
            );
            gpu_run_kernel(c, nparts_u, 1, 1, FP8_MV_THREADS, 1, 1);

            gpu_select_kernel(c, KERNELS.unembed_argmax_final);
            gpu_bind_buffer(c, 0, &raw const WORK.mtp_argmax, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.mtp_tok, (d + 1) * size_of::<i32>());
            gpu_copy_bytes(
                c,
                2,
                (&raw const nparts_u).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(c, 1, 1, 1, ROW_THREADS, 1, 1);
        }

        cmd.commit_now();
        model_sync();
        ptr::copy_nonoverlapping(WORK.mtp_tok.ptr.cast::<i32>().add(1), drafts, n as usize);
        ptr::null()
    }
}

/// Verifies `count` sequential tokens on `ms` from `pos`, saving Mamba-2 rollback state.
pub(super) unsafe extern "C" fn nemo_verify(
    ms: *mut ModelState,
    rows: *const c_int,
    count: c_int,
    pos: c_int,
) -> *const c_float {
    if count < 1 || (count as usize) > NEMO_MAX_VERIFY {
        die_msg(&format!("nemotron: invalid verify length {count}"));
    }
    let count_u = count as usize;
    let s = ms.cast::<NemoState>();
    // SAFETY: Caller supplies a live state at `pos` and `rows[..count]`.
    unsafe {
        if (*s).pos != pos {
            let cur_pos = (*s).pos;
            die_msg(&format!(
                "nemotron: verify pos {pos} does not match Mamba state pos {cur_pos}"
            ));
        }
        if prepare_rows(count_u, false, true) == 0 {
            return ptr::null();
        }
        ensure_work(count_u, count_u);
        ensure_verify_work(count_u);
        model_sync();
        ptr::copy_nonoverlapping((*s).conv_state.ptr, WORK.verify_conv.ptr, CONV_TOTAL_BYTES);
        ptr::copy_nonoverlapping((*s).ssm_state.ptr, WORK.verify_ssm.ptr, SSM_TOTAL_BYTES);
        WORK.verify_state = s;
        WORK.verify_pos = pos;
        WORK.verify_count = count_u;

        let c0 = *expert_stats();
        let t0 = monotonic_seconds();
        let g0 = gpu_times(GPU);
        ROUTE_STEPS += 1;
        let _ = run_forward(&ForwardArgs {
            states: &raw const s,
            tokens: rows,
            pos: &raw const pos,
            rows: count_u,
            batched: false,
            is_prefill: false,
            logits_mode: LOGITS_ALL,
            capture_verify: true,
            wait: ptr::null(),
        });
        expert_store_age_and_resize(EXPERT_STORE_RAW);
        stats_add(&raw mut DECODE_STATS, &c0);
        let g1 = gpu_times(GPU);
        DECODE_ROWS_COUNT += count_u as u64;
        DECODE_SECONDS_TOTAL += monotonic_seconds() - t0;
        DECODE_GPU_SECONDS_TOTAL += g1.busy_seconds - g0.busy_seconds;
        WORK.logits.ptr.cast::<f32>()
    }
}

/// Commits the first `n` verified tokens on `ms`, rewinding Mamba-2 state on partial accept.
pub(super) unsafe extern "C" fn nemo_accept(
    ms: *mut ModelState,
    rows: *const c_int,
    n: c_int,
    pos: c_int,
) {
    let s = ms.cast::<NemoState>();
    // SAFETY: Validates against the pending `verify` record on the engine thread.
    unsafe {
        let verify_count = WORK.verify_count;
        let verify_pos = WORK.verify_pos;
        if s != WORK.verify_state || pos != verify_pos || n < 1 || (n as usize) > verify_count {
            die_msg(&format!(
                "nemotron: invalid accept (n={n}, verify_count={verify_count}, pos={pos}, verify_pos={verify_pos})"
            ));
        }
        let n_u = n as usize;
        let need_rewind = n_u < verify_count;
        let draft_on = ACTIVE_DRAFTS > 0;
        if need_rewind || draft_on {
            model_sync();
            if need_rewind {
                ptr::copy_nonoverlapping(
                    WORK.verify_conv.ptr,
                    (*s).conv_state.ptr,
                    CONV_TOTAL_BYTES,
                );
                ptr::copy_nonoverlapping(WORK.verify_ssm.ptr, (*s).ssm_state.ptr, SSM_TOTAL_BYTES);
            }
            if draft_on {
                ptr::copy_nonoverlapping(rows, WORK.ids.ptr.cast::<c_int>(), n_u);
            }

            let mut cmd = NemoCmd::begin_serial(GPU);
            if need_rewind {
                let c = cmd.raw_mut();
                let mp = MambaParam {
                    rows: n_u as u32,
                    eps: RMS_EPS,
                };
                let conv_gx = (NEMO_MAMBA_CONV_DIM as u32).div_ceil(CONV_THREADS);
                let ssm_gx = (NEMO_MAMBA_HEAD_DIM as u32) / SSM_P_PER_TG;
                let mamba_base = (&raw const MAMBA_LAYERS).cast::<MambaLayer>();

                for m in 0..NEMO_MAMBA_LAYERS {
                    let ml = mamba_base.add(m);
                    let zoff = m * verify_count * NEMO_MAMBA_IN_DIM * size_of::<f32>();
                    let conv_off = m * CONV_LAYER_BYTES;
                    let ssm_off = m * SSM_LAYER_BYTES;

                    gpu_select_kernel(c, KERNELS.mamba_conv_prefill);
                    gpu_bind_buffer(c, 0, &raw const WORK.verify_zxbcdt, zoff);
                    gpu_bind_buffer(c, 1, &raw const (*s).conv_state, conv_off);
                    gpu_bind_buffer(c, 2, &raw const (*ml).conv_w, 0);
                    gpu_bind_buffer(c, 3, &raw const (*ml).conv_b, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.mamba_xbc, 0);
                    gpu_copy_bytes(
                        c,
                        5,
                        (&raw const mp).cast::<c_void>(),
                        size_of::<MambaParam>(),
                    );
                    gpu_run_kernel(c, conv_gx, n_u as u32, 1, CONV_THREADS, 1, 1);

                    gpu_select_kernel(c, KERNELS.mamba_conv_save);
                    gpu_bind_buffer(c, 0, &raw const WORK.verify_zxbcdt, zoff);
                    gpu_bind_buffer(c, 1, &raw const (*s).conv_state, conv_off);
                    gpu_copy_bytes(
                        c,
                        2,
                        (&raw const mp).cast::<c_void>(),
                        size_of::<MambaParam>(),
                    );
                    gpu_run_kernel(c, conv_gx, 1, 1, CONV_THREADS, 1, 1);

                    gpu_select_kernel(c, KERNELS.mamba_ssm_prefill);
                    gpu_bind_buffer(c, 0, &raw const WORK.verify_zxbcdt, zoff);
                    gpu_bind_buffer(c, 1, &raw const WORK.mamba_xbc, 0);
                    gpu_bind_buffer(c, 2, &raw const (*s).ssm_state, ssm_off);
                    gpu_bind_buffer(c, 3, &raw const (*ml).a_exp, 0);
                    gpu_bind_buffer(c, 4, &raw const (*ml).d_skip, 0);
                    gpu_bind_buffer(c, 5, &raw const (*ml).dt_bias, 0);
                    gpu_bind_buffer(c, 6, &raw const WORK.mamba_y, 0);
                    gpu_copy_bytes(
                        c,
                        7,
                        (&raw const mp).cast::<c_void>(),
                        size_of::<MambaParam>(),
                    );
                    gpu_run_kernel(c, ssm_gx, NEMO_MAMBA_HEADS as u32, 1, SSM_THREADS, 1, 1);
                }
            }
            if draft_on {
                let c = cmd.raw_mut();
                let ep = NormParam {
                    dim: NEMO_DIM as u32,
                    round: 0,
                    eps: RMS_EPS,
                };
                gpu_select_kernel(c, KERNELS.embed);
                gpu_bind_buffer(c, 0, &raw const EMBED_W, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.ids, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.mtp_emb, 0);
                gpu_copy_bytes(
                    c,
                    3,
                    (&raw const ep).cast::<c_void>(),
                    size_of::<NormParam>(),
                );
                gpu_run_kernel(c, n_u as u32, 1, 1, ROW_THREADS, 1, 1);

                if pos > 0 {
                    encode_mtp_kv_sync(
                        &mut cmd,
                        &MtpKvSync {
                            emb: &raw const WORK.mtp_emb,
                            emb_off: 0,
                            h0: &raw const (*s).last_hidden,
                            h_seq: &raw const WORK.verify_hidden,
                            use_h0: true,
                            rows: n_u,
                            kv_pos0: (pos - 1) as usize,
                            state: s,
                            batched: false,
                        },
                    );
                } else if n_u >= 2 {
                    encode_mtp_kv_sync(
                        &mut cmd,
                        &MtpKvSync {
                            emb: &raw const WORK.mtp_emb,
                            emb_off: LAST_HIDDEN_BYTES,
                            h0: &raw const WORK.verify_hidden,
                            h_seq: &raw const WORK.verify_hidden,
                            use_h0: false,
                            rows: n_u - 1,
                            kv_pos0: 0,
                            state: s,
                            batched: false,
                        },
                    );
                }
            }
            cmd.commit_now();
            model_sync();
            if need_rewind {
                (*s).pos = pos + n;
            }
            if draft_on {
                ptr::copy_nonoverlapping(
                    WORK.verify_hidden
                        .ptr
                        .cast::<f32>()
                        .add((n_u - 1) * NEMO_DIM),
                    (*s).last_hidden.ptr.cast::<f32>(),
                    NEMO_DIM,
                );
            }
        }
        WORK.verify_state = ptr::null_mut();
        WORK.verify_count = 0;
    }
}

/// Clears cached ASR states if backbone weights evicted and resizes the expert store while idle.
unsafe extern "C" fn nemo_run_idle_work() -> c_int {
    // SAFETY: Runs on the engine thread during idle maintenance ticks.
    unsafe {
        if !TEXT_WEIGHTS_RAW.is_null() && weight_group_resident_bytes(TEXT_WEIGHTS_RAW) == 0 {
            asr_cache_clear();
        }
        if EXPERT_STORE_RAW.is_null() {
            return 0;
        }
        expert_store_resize_when_idle(EXPERT_STORE_RAW);
        expert_store_slot_count(EXPERT_STORE_RAW)
    }
}

/// Updates the count of peer GPU passes tracked by the expert store.
unsafe extern "C" fn nemo_set_other_passes(passes: c_int) {
    // SAFETY: Forwards count to `EXPERT_STORE_RAW` when initialized.
    unsafe {
        if !EXPERT_STORE_RAW.is_null() {
            expert_store_set_other_passes(EXPERT_STORE_RAW, passes);
        }
    }
}

/// Appends `bytes` into NUL-terminated buffer `text[..cap]`, returning false on truncation.
unsafe fn append_c_buf(text: *mut c_char, cap: usize, off: &mut usize, bytes: &[u8]) -> bool {
    if text.is_null() || cap == 0 || *off >= cap {
        return false;
    }
    let rem = cap - 1 - *off;
    let take = bytes.len().min(rem);
    // SAFETY: Caller ensures `text` is writable for `cap` bytes and `*off + take < cap`.
    unsafe {
        let dst = text.cast::<u8>().add(*off);
        if take > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, take);
        }
        *dst.add(take) = 0;
    }
    if bytes.len() > rem {
        return false;
    }
    *off += bytes.len();
    true
}

/// Formats one CLI user turn matching the `nemotron3p5` chat template with NUL truncation.
unsafe extern "C" fn nemo_render_chat_turn(
    text: *mut c_char,
    cap: usize,
    prompt: *const c_char,
    media_count: c_int,
    think: c_int,
) {
    // SAFETY: Caller provides writable `text[..cap]` and null or NUL-terminated `prompt`.
    unsafe {
        let mut off = 0usize;
        if !append_c_buf(
            text,
            cap,
            &mut off,
            b"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n",
        ) {
            return;
        }
        let prompt_bytes = if prompt.is_null() {
            &[][..]
        } else {
            CStr::from_ptr(prompt).to_bytes()
        };
        if !append_c_buf(text, cap, &mut off, prompt_bytes) {
            return;
        }
        for _ in 0..media_count.max(0) {
            if !append_c_buf(text, cap, &mut off, b" <|audio|>") {
                return;
            }
        }
        let suffix: &[u8] = if think != 0 {
            b"<|im_end|>\n<|im_start|>assistant\n<think>\n"
        } else {
            b"<|im_end|>\n<|im_start|>assistant\n<think></think>"
        };
        let _ = append_c_buf(text, cap, &mut off, suffix);
    }
}

/// Creates a cooperative pass registering Nemotron and expert-store swapped variables.
unsafe extern "C" fn nemo_pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    // SAFETY: Registers fixed-address `static mut` pass-local variables with `pass_set_variables`.
    unsafe {
        let mut variables = [PassVariable {
            address: ptr::null_mut(),
            bytes: 0,
        }; OWN_PASS_VARS + EXPERT_STORE_PASS_VARIABLES];
        variables[0] = PassVariable {
            address: (&raw mut WORK).cast::<c_void>(),
            bytes: size_of::<NemoWork>(),
        };
        variables[1] = PassVariable {
            address: (&raw mut LAST_COMMITTED).cast::<c_void>(),
            bytes: size_of::<u64>(),
        };
        variables[2] = PassVariable {
            address: (&raw mut PREFILL_MEDIA).cast::<c_void>(),
            bytes: size_of::<*const Media>(),
        };
        variables[3] = PassVariable {
            address: (&raw mut PREFILL_MEDIA_COUNT).cast::<c_void>(),
            bytes: size_of::<c_int>(),
        };
        variables[4] = PassVariable {
            address: (&raw mut HELD).cast::<c_void>(),
            bytes: size_of::<HeldExperts>(),
        };
        variables[5] = PassVariable {
            address: (&raw mut HELD_LAYERS).cast::<c_void>(),
            bytes: size_of::<u32>(),
        };
        let mut count = OWN_PASS_VARS;
        if !EXPERT_STORE_RAW.is_null() {
            let mut es_vars = [EsPassVariable {
                address: ptr::null_mut(),
                bytes: 0,
            }; EXPERT_STORE_PASS_VARIABLES];
            expert_store_write_pass_variables(EXPERT_STORE_RAW, es_vars.as_mut_ptr());
            for v in es_vars {
                variables[count] = PassVariable {
                    address: v.address,
                    bytes: v.bytes,
                };
                count += 1;
            }
        }
        let pass = pass_new(body, argument, PASS_STACK_BYTES);
        pass_set_variables(pass, variables.as_ptr(), count as c_int);
        pass
    }
}

/// Resets pass-local scratch handles when a newly spawned cooperative pass begins.
unsafe extern "C" fn nemo_pass_begin() {
    // SAFETY: Initializes swapped pass-local globals exclusively owned by the running pass.
    unsafe {
        WORK = NemoWork::EMPTY;
        LAST_COMMITTED = 0;
        PREFILL_MEDIA = ptr::null();
        PREFILL_MEDIA_COUNT = 0;
        HELD.n = 0;
        HELD_LAYERS = 0;
        if !EXPERT_STORE_RAW.is_null() {
            expert_store_set_prompt_layer(EXPERT_STORE_RAW, -1);
        }
    }
}

/// Syncs GPU work, releases held experts, and frees pass-local buffers when a pass exits.
unsafe extern "C" fn nemo_pass_end() {
    // SAFETY: Runs on the active pass before exit.
    unsafe {
        model_sync();
        held_release_all();
        free_work(&raw mut WORK);
    }
}

/// Exported 61-field C-ABI operations table for the Nemotron-H / Nemotron-3.5 family.
#[allow(non_upper_case_globals)]
pub static nemotron_ops: ModelOps = ModelOps {
    family: c"Nemotron-H".as_ptr(),
    model_types: NEMO_MODEL_TYPES.0.as_ptr(),
    media_token: c"<|audio|>".as_ptr(),
    max_drafts: NEMO_MTP_MAX_DRAFTS,
    load: Some(nemo_load),
    dense_weight_slot: Some(nemo_dense_weight_slot),
    is_loaded: None,
    set_request_running: Some(nemo_set_request_running),
    read_counters: Some(nemo_read_counters),
    expert_store_bytes: Some(nemo_cache_bytes),
    read_last_plan: None,
    vocab_size: Some(nemo_vocab_size),
    max_rows: Some(nemo_max_rows),
    max_verify: Some(nemo_max_verify),
    drafts_per_pass: Some(nemo_drafts_per_pass),
    rewind_margin: Some(nemo_rewind_margin),
    is_stop_token: Some(nemo_is_stop_token),
    state_new: Some(nemo_state_new),
    state_free: Some(nemo_state_free),
    state_bytes: Some(nemo_state_bytes),
    state_copy_bytes: Some(nemo_state_copy_bytes),
    state_copy: Some(nemo_state_copy),
    snapshot_take: Some(nemo_snapshot_take),
    snapshot_restore: Some(nemo_snapshot_restore),
    snapshot_free: Some(nemo_snapshot_free),
    snapshot_bytes: Some(nemo_snapshot_bytes),
    snapshot_logits: Some(nemo_snapshot_logits),
    state_version: STATE_VERSION,
    write_state_regions: Some(nemo_write_state_regions),
    write_snapshot_parts: Some(nemo_write_snapshot_parts),
    snapshot_new_empty: Some(nemo_snapshot_new_empty),
    prefill: Some(nemo_prefill),
    replay_rows: Some(nemo_replay_rows),
    replay_start: None,
    decode_rows: Some(nemo_decode_rows),
    decide: None,
    generate_image: None,
    read_image_limits: None,
    fit_image_size: None,
    generate_video: None,
    read_video_limits: None,
    propose_drafts: Some(nemo_propose_drafts),
    verify: Some(nemo_verify),
    accept: Some(nemo_accept),
    set_history: None,
    run_idle_work: Some(nemo_run_idle_work),
    print_report: None,
    prepare_media: Some(nemo_prepare_media),
    encode_media: Some(nemo_encode_media),
    set_prefill_media: Some(nemo_set_prefill_media),
    can_align_audio: Some(nemo_can_align_audio),
    align_audio: Some(nemo_align_audio),
    read_routes: Some(nemo_read_routes),
    routed_geometry: Some(NEMO_ROUTED_GEOMETRY),
    render_chat_turn: Some(nemo_render_chat_turn),
    run_bench: None,
    pass_new: Some(nemo_pass_new),
    pass_begin: Some(nemo_pass_begin),
    pass_end: Some(nemo_pass_end),
    set_other_passes: Some(nemo_set_other_passes),
    set_turn_budget: None,
    pass_release: None,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytes::MaxDrafts;
    use crate::traits::{AudioAlignModel, CausalLmModel, ModelFamily, MoeModel, SpeculativeModel};
    use std::process::Command;
    use std::sync::Mutex;

    /// Serializes unit tests that mutate module-global static state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Environment variable triggering the child-process invalid-expert exit test.
    const INVALID_EXPERT_ENV: &str = "EREMITE_NEMO_INVALID_EXPERT_CHILD";

    /// Builds a valid 52-entry JSON block-type schedule matching 23 Mamba, 6 Attention, 23 MoE.
    fn sample_block_types(use_aliases: bool) -> Vec<&'static str> {
        let mamba = if use_aliases {
            "linear_attention"
        } else {
            "mamba"
        };
        let attn = if use_aliases {
            "full_attention"
        } else {
            "attention"
        };
        let mut out = Vec::with_capacity(NEMO_LAYERS);
        out.extend(core::iter::repeat_n(mamba, NEMO_MAMBA_LAYERS));
        out.extend(core::iter::repeat_n(attn, NEMO_ATTN_LAYERS));
        out.extend(core::iter::repeat_n("moe", NEMO_MOE_LAYERS));
        out
    }

    #[test]
    fn group_expert_tiles_splits_and_inverts_pairs() {
        let rows = 3usize;
        let route_ids: [u32; 18] = [
            5, 2, 5, 127, 2, 0, // row 0
            5, 5, 2, 0, 127, 5, // row 1
            2, 5, 5, 2, 0, 5, // row 2
        ];
        let mut route_w = [0.0f32; 18];
        for (i, w) in route_w.iter_mut().enumerate() {
            *w = (i as f32 + 1.0) * 0.25;
        }
        let mut ptok: [c_int; 18] = [0; 18];
        let mut pw = [0.0f32; 18];
        let mut tp: [c_int; 18] = [0; 18];
        let mut tiles = [NemoMoeTile::default(); 18 + NEMO_EXPERTS];

        // SAFETY: All slices hold `rows * NEMO_TOPK` entries and `tiles` holds max tiles.
        let ntiles = unsafe {
            nemotron_group_expert_tiles(
                route_ids.as_ptr(),
                route_w.as_ptr(),
                rows as c_int,
                3,
                ptok.as_mut_ptr(),
                pw.as_mut_ptr(),
                tp.as_mut_ptr(),
                tiles.as_mut_ptr(),
            )
        } as usize;

        // Expert counts: 0 -> 3 (1 tile), 2 -> 5 (3 + 2), 5 -> 8 (3 + 3 + 2), 127 -> 2 (1 tile).
        assert_eq!(ntiles, 7);
        let expected = [
            NemoMoeTile {
                expert: 0,
                start: 0,
                count: 3,
                pad: 0,
            },
            NemoMoeTile {
                expert: 2,
                start: 3,
                count: 3,
                pad: 0,
            },
            NemoMoeTile {
                expert: 2,
                start: 6,
                count: 2,
                pad: 0,
            },
            NemoMoeTile {
                expert: 5,
                start: 8,
                count: 3,
                pad: 0,
            },
            NemoMoeTile {
                expert: 5,
                start: 11,
                count: 3,
                pad: 0,
            },
            NemoMoeTile {
                expert: 5,
                start: 14,
                count: 2,
                pad: 0,
            },
            NemoMoeTile {
                expert: 127,
                start: 16,
                count: 2,
                pad: 0,
            },
        ];
        assert_eq!(&tiles[..ntiles], &expected);

        for r in 0..rows {
            for k in 0..NEMO_TOPK {
                let src = r * NEMO_TOPK + k;
                let dst = tp[src] as usize;
                assert_eq!(ptok[dst], r as c_int);
                assert_eq!(pw[dst], route_w[src]);
            }
        }

        // SAFETY: Zero rows reads/writes no elements.
        let empty = unsafe {
            nemotron_group_expert_tiles(
                ptr::null(),
                ptr::null(),
                0,
                MOE_MM_TILE as c_int,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(empty, 0);
    }

    #[test]
    fn group_expert_tiles_rejects_out_of_range_expert() {
        if std::env::var_os(INVALID_EXPERT_ENV).is_some() {
            let ids = [0u32, 1, 2, 3, 4, NEMO_EXPERTS as u32];
            let w = [1.0f32; NEMO_TOPK];
            let mut ptok: [c_int; NEMO_TOPK] = [0; NEMO_TOPK];
            let mut pw = [0.0f32; NEMO_TOPK];
            let mut tp: [c_int; NEMO_TOPK] = [0; NEMO_TOPK];
            let mut tiles = [NemoMoeTile::default(); NEMO_TOPK];
            // SAFETY: Triggers `die_msg` because expert index 128 is out of range.
            unsafe {
                let _ = nemotron_group_expert_tiles(
                    ids.as_ptr(),
                    w.as_ptr(),
                    1,
                    8,
                    ptok.as_mut_ptr(),
                    pw.as_mut_ptr(),
                    tp.as_mut_ptr(),
                    tiles.as_mut_ptr(),
                );
            }
            return;
        }
        let exe = std::env::current_exe().expect("locate current test binary");
        let output = Command::new(exe)
            .arg("--exact")
            .arg("model::nemotron::tests::group_expert_tiles_rejects_out_of_range_expert")
            .env(INVALID_EXPERT_ENV, "1")
            .output()
            .expect("spawn child test process");
        assert!(!output.status.success());
    }

    #[test]
    fn ops_table_exports_expected_metadata() {
        // SAFETY: Static C string literals and pure metadata callbacks inside `nemotron_ops`.
        unsafe {
            assert_eq!(
                CStr::from_ptr(nemotron_ops.family).to_str(),
                Ok("Nemotron-H")
            );
            assert_eq!(
                CStr::from_ptr(nemotron_ops.media_token).to_str(),
                Ok("<|audio|>")
            );
            assert_eq!(nemotron_ops.max_drafts, 8);
            assert_eq!(nemotron_ops.state_version, 1);
            assert_eq!(
                CStr::from_ptr(*nemotron_ops.model_types).to_str(),
                Ok("nemo_speechlm")
            );
            assert_eq!(
                CStr::from_ptr(*nemotron_ops.model_types.add(1)).to_str(),
                Ok("nemotron_h")
            );
            assert!((*nemotron_ops.model_types.add(2)).is_null());
            assert_eq!((nemotron_ops.vocab_size.unwrap())(), NEMO_VOCAB as c_int);
            assert_eq!(
                (nemotron_ops.max_rows.unwrap())(),
                NEMO_MAX_BATCH_ROWS as c_int
            );
            assert_eq!(
                (nemotron_ops.max_verify.unwrap())(),
                NEMO_MAX_VERIFY as c_int
            );
            assert_eq!((nemotron_ops.rewind_margin.unwrap())(), 0);
            assert_eq!((nemotron_ops.replay_rows.unwrap())(42), -1);
            assert!(nemotron_ops.load.is_some());
            assert!(nemotron_ops.prefill.is_some());
            assert!(nemotron_ops.decode_rows.is_some());
            assert!(nemotron_ops.propose_drafts.is_some());
            assert!(nemotron_ops.verify.is_some());
            assert!(nemotron_ops.accept.is_some());
            assert!(nemotron_ops.align_audio.is_some());
            assert!(nemotron_ops.pass_new.is_some());
        }
    }

    #[test]
    fn render_chat_turn_formats_and_truncates() {
        let mut buf: [c_char; 256] = [0; 256];
        // SAFETY: Writes NUL-terminated formatted text into `buf`.
        unsafe {
            nemo_render_chat_turn(buf.as_mut_ptr(), buf.len(), c"hello".as_ptr(), 2, 0);
            assert_eq!(
                CStr::from_ptr(buf.as_ptr()).to_str(),
                Ok(
                    "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhello <|audio|> <|audio|><|im_end|>\n<|im_start|>assistant\n<think></think>"
                )
            );

            nemo_render_chat_turn(buf.as_mut_ptr(), buf.len(), ptr::null(), 0, 1);
            assert_eq!(
                CStr::from_ptr(buf.as_ptr()).to_str(),
                Ok(
                    "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
                )
            );

            let mut tiny: [c_char; 12] = [0x7F; 12];
            nemo_render_chat_turn(tiny.as_mut_ptr(), 1, c"hi".as_ptr(), 1, 0);
            assert_eq!(tiny[0], 0);
            nemo_render_chat_turn(tiny.as_mut_ptr(), 10, c"hi".as_ptr(), 1, 0);
            assert_eq!(CStr::from_ptr(tiny.as_ptr()).to_str(), Ok("<|im_star"));
            nemo_render_chat_turn(ptr::null_mut(), 0, c"hi".as_ptr(), 0, 0);
        }
    }

    #[test]
    fn read_config_parses_text_and_speech_layouts() {
        let _guard = TEST_LOCK.lock().expect("lock global test state");
        let base =
            std::env::temp_dir().join(format!("eremite_nemo_cfg_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("create temp config directory");

        // SAFETY: Guarded by `TEST_LOCK`; saves and restores global config state.
        unsafe {
            let saved_audio = HAS_AUDIO;
            let saved_neos = N_EOS_TOKENS;
            let saved_eos = EOS_TOKENS;
            let saved_desc = LAYER_DESC;

            let text_cfg = serde_json::json!({
                "model_type": "nemotron_h",
                "eos_token_id": [2, 11, 2],
                "hidden_size": NEMO_DIM,
                "vocab_size": NEMO_VOCAB,
                "num_attention_heads": NEMO_HEADS,
                "num_key_value_heads": NEMO_KV_HEADS,
                "head_dim": NEMO_HEAD_DIM,
                "mamba_num_heads": NEMO_MAMBA_HEADS,
                "mamba_head_dim": NEMO_MAMBA_HEAD_DIM,
                "ssm_state_size": NEMO_MAMBA_STATE,
                "n_groups": NEMO_MAMBA_GROUPS,
                "conv_kernel": NEMO_MAMBA_CONV_K,
                "n_routed_experts": NEMO_EXPERTS,
                "num_experts_per_tok": NEMO_TOPK,
                "moe_intermediate_size": NEMO_MOE_INTER,
                "moe_shared_expert_intermediate_size": NEMO_SHARED_INTER,
                "layers_block_type": sample_block_types(true),
            });
            fs::write(base.join("config.json"), text_cfg.to_string()).expect("write text config");
            read_config(&base);
            assert!(!HAS_AUDIO);
            assert_eq!(ptr::read(&raw const N_EOS_TOKENS), 2);
            assert_eq!(nemo_is_stop_token(2), 1);
            assert_eq!(nemo_is_stop_token(11), 1);
            assert_eq!(nemo_is_stop_token(99), 0);
            assert_eq!(LAYER_DESC[0].kind, LayerKind::Mamba);
            assert_eq!(LAYER_DESC[NEMO_MAMBA_LAYERS].kind, LayerKind::Attn);
            assert_eq!(
                LAYER_DESC[NEMO_MAMBA_LAYERS + NEMO_ATTN_LAYERS].kind,
                LayerKind::Moe
            );

            let speech_cfg = serde_json::json!({
                "model_type": "nemo_speechlm",
                "llm_config": {
                    "hidden_size": NEMO_DIM,
                    "vocab_size": NEMO_VOCAB,
                    "num_attention_heads": NEMO_HEADS,
                    "num_key_value_heads": NEMO_KV_HEADS,
                    "head_dim": NEMO_HEAD_DIM,
                    "mamba_num_heads": NEMO_MAMBA_HEADS,
                    "mamba_head_dim": NEMO_MAMBA_HEAD_DIM,
                    "ssm_state_size": NEMO_MAMBA_STATE,
                    "n_groups": NEMO_MAMBA_GROUPS,
                    "conv_kernel": NEMO_MAMBA_CONV_K,
                    "n_routed_experts": NEMO_EXPERTS,
                    "num_experts_per_tok": NEMO_TOPK,
                    "moe_intermediate_size": NEMO_MOE_INTER,
                    "moe_shared_expert_intermediate_size": NEMO_SHARED_INTER,
                    "layers_block_type": sample_block_types(false),
                }
            });
            fs::write(base.join("config.json"), speech_cfg.to_string())
                .expect("write speech config");
            read_config(&base);
            assert!(HAS_AUDIO);
            assert_eq!(ptr::read(&raw const N_EOS_TOKENS), 1);
            assert_eq!(nemo_is_stop_token(DEFAULT_SPEECH_EOS), 1);

            HAS_AUDIO = saved_audio;
            N_EOS_TOKENS = saved_neos;
            EOS_TOKENS = saved_eos;
            LAYER_DESC = saved_desc;
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn asr_cache_lru_evicts_oldest_entry() {
        let _guard = TEST_LOCK.lock().expect("lock global test state");
        // SAFETY: Guarded by `TEST_LOCK`; allocates small C-heap arrays owned by the LRU cache.
        unsafe {
            asr_cache_clear();
            for h in 1..=4u64 {
                let buf = c_alloc_zeroed::<u16>(NEMO_AUDIO_ASR_DIM);
                asr_cache_put(h, (h as usize) * 10, 1600, 1, buf);
            }
            // Touch hash 1 so hash 2 becomes the least-recently-used slot.
            assert!(!asr_cache_find(1, 10).is_null());
            let extra = c_alloc_zeroed::<u16>(NEMO_AUDIO_ASR_DIM);
            asr_cache_put(5, 50, 1600, 1, extra);
            assert!(!asr_cache_find(1, 0).is_null());
            assert!(asr_cache_find(2, 20).is_null());
            assert!(!asr_cache_find(5, 50).is_null());
            assert_eq!(
                ptr::read(&raw const ASR_CACHE_BYTES),
                ASR_CACHE_SLOTS * NEMO_AUDIO_ASR_DIM * size_of::<u16>()
            );
            asr_cache_clear();
            assert_eq!(ptr::read(&raw const ASR_CACHE_BYTES), 0);
        }
    }

    #[test]
    fn wrapper_satisfies_required_model_traits() {
        fn assert_traits<
            M: ModelFamily + MoeModel + CausalLmModel + SpeculativeModel + AudioAlignModel,
        >() {
            assert_eq!(M::FAMILY, "Nemotron-H");
            assert_eq!(M::MODEL_TYPES, &["nemo_speechlm", "nemotron_h"]);
            assert_eq!(M::MAX_DRAFTS, MaxDrafts::exact::<8>());
        }
        assert_traits::<NemotronModel>();
    }
}
