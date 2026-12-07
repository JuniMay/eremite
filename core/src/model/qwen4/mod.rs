//! Qwen4-35B-A3B (`qwen4_moe`) hybrid Gated DeltaNet, sparse QSA attention,
//! 4-stream rank-256 hyper-connections, layer-1 PLE, and FP8 `[128, 128]` MoE.

use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::mem::size_of;
use core::ptr::{self, NonNull};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds};
use crate::bytes::{ModelBytes, PassRows};
use crate::engine::expert_store::{
    EXPERT_STORE_PASS_VARIABLES, ExpertLayout, ExpertPlace, ExpertStore, ExpertStoreCounts,
    ExpertStoreHandle, FileSpan, expert_store_bytes, expert_store_bytes_without_slot,
    expert_store_cancel_read_aheads, expert_store_count_use, expert_store_counts,
    expert_store_credit_near_misses, expert_store_eviction_generation, expert_store_get_buffer,
    expert_store_hold, expert_store_locate, expert_store_mapped_count, expert_store_minimum_bytes,
    expert_store_new, expert_store_read_ahead, expert_store_release, expert_store_resize_in_prompt,
    expert_store_resize_when_idle, expert_store_set_backbone, expert_store_set_other_passes,
    expert_store_set_prompt_layer, expert_store_set_request_running, expert_store_slot_bytes,
    expert_store_slot_count, expert_store_slot_limit, expert_store_slot_maximum,
    expert_store_start_reads, expert_store_unprotect_read_aheads, expert_store_wait_for_reads,
    expert_store_write_pass_variables,
};
use crate::engine::media::Media;
use crate::engine::pass::{Pass, PassVariable, PassWait, pass_new, pass_set_variables, pass_wait};
use crate::engine::safetensors::{Tensor, TensorIndex, tensor_index_open};
use crate::engine::sampling::{Sampler, sample_greedy};
use crate::engine::tokenizer::MEDIA_MARK_BYTE;
use crate::engine::weights::{
    OwnedWeightGroup, WeightGroup, weight_group_add_generated, weight_group_add_tensor,
    weight_group_new, weight_group_required_bytes, weight_group_resident_bytes, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, MetalConcurrentBackend, gpu_alloc, gpu_bind_buffer,
    gpu_commit_residency, gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_last_committed,
    gpu_mark_to_free, gpu_round_up_to_pages, gpu_run_kernel, gpu_select_kernel, gpu_set_resident,
    gpu_times, gpu_try_alloc_required, gpu_wait_until_finished,
};
use crate::memory::{
    BackboneSlotRef, MemoryAccountAdmission, MemoryKind, MemoryRole, MemorySlot, memory_ready,
    memory_slot_init, memory_slot_set_role,
};
use crate::model::abi::{
    ModelCounters, ModelOps, ModelPlan, ModelSnapshot, ModelState, Options, SnapshotPart,
    StateRegion,
};
use crate::traits::{
    ConcurrentCommandEncoder, EngineModel, ExpertStoreCell, ModelMemorySummary, StoreBudget,
    WeightGroupHandle,
};

/// Configuration validation, constants, and Metal parameter blocks.
pub mod params;
/// Per-layer n-gram embedding hashing, SSD streaming, and accounted shard caching.
pub mod ple;
/// Per-sequence rolling recurrent, PLE, paged QSA KV, and snapshot state management.
pub mod state;
/// Lazy BF16 image and video vision tower, preprocessing, and 3D M-RoPE layout.
pub mod vision;
/// Typed engine-contract wrapper implementing `ModelFamily`, `MoeModel`, `CausalLmModel`, and `SpeculativeModel`.
pub mod wrapper;

pub use wrapper::Qwen4Model;

use params::{
    FusedRowDesc, MmParam, MvParam, MvmParam, Q4_ATTN_HD, Q4_ATTN_KV_DIM, Q4_ATTN_KVH,
    Q4_ATTN_Q_DIM, Q4_ATTN_QG_DIM, Q4_ATTN_QH, Q4_DEFAULT_CTX, Q4_EOS_ID, Q4_EXPERT_MATRICES,
    Q4_EXPERT_SCALE_BYTES, Q4_EXPERT_WEIGHT_BYTES, Q4_EXPERTS, Q4_GDN_CHUNK, Q4_GDN_CONV_DIM,
    Q4_GDN_HD, Q4_GDN_LAYERS, Q4_GDN_SEQ_MAX_ROWS, Q4_GDN_V_DIM, Q4_GDN_VH, Q4_HC, Q4_HC_HIDDEN,
    Q4_HC_RANK, Q4_HIDDEN, Q4_IDX_BUDGET_GROUPS, Q4_IDX_GROUP, Q4_IDX_HD, Q4_IDX_QH, Q4_IDX_QK_DIM,
    Q4_IMAGE_PAD_ID, Q4_KV_FP8_IK_BF_OFF, Q4_KV_IK_BF_OFF, Q4_LAYERS, Q4_MAX_ATTN_PARTS,
    Q4_MAX_BATCH_ROWS, Q4_MAX_DRAFTS, Q4_MAX_VERIFY, Q4_MOE_INTER, Q4_MOE_MM_TILE, Q4_PLE_HEADS,
    Q4_PLE_LAYER, Q4_PREFILL_CHUNK, Q4_QSA_LAYERS, Q4_ROPE_DIM, Q4_ROPE_HALF, Q4_SHARED_INTER,
    Q4_STATE_VERSION, Q4_STOP_TOKENS, Q4_TOPK, Q4_VOCAB, Q4AttendDecodeParam, Q4AttendPrefillParam,
    Q4EmbedParam, Q4ExpertAddr, Q4GdnChunkParam, Q4GdnConvParam, Q4GdnDecodeParam, Q4GdnNormParam,
    Q4GdnVerifyParam, Q4HcMixParam, Q4HcScaleParam, Q4IdxPrepParam, Q4IdxScoreParam,
    Q4IdxTopkParam, Q4MoeCombineParam, Q4MoeMmParam, Q4MoeMvParam, Q4MoeTile, Q4MtpCombineParam,
    Q4NormParam, Q4PleConvParam, Q4PleDequantParam, Q4PleGateParam, Q4QsaStoreParam, Q4RouteParam,
    Q4VisionScatterParam, Qwen4Config,
};
use ple::{PleCache, PleMetadata};
use state::{
    GDN_CONV_LAYER_BYTES, GDN_SSM_LAYER_BYTES, IDX_TAIL_K_LAYER_BYTES, IDX_TAIL_POS_LAYER_BYTES,
    LAST_HIDDEN_BYTES, LOGITS_BYTES, Qwen4Snapshot, Qwen4State, alloc_empty_snapshot, alloc_state,
    copy_state, free_snapshot, free_state, reset_rolling_state, restore_snapshot,
    rolling_gpu_bytes, snapshot_total_bytes, state_bytes, state_copy_bytes, state_needs_kv_sync,
    state_prepare_kv_write, state_prepare_mtp_kv_write, take_snapshot,
};
use vision::{
    compute_mrope_range, ple_placeholder_id, qwen4_encode_media, qwen4_prepare_media,
    qwen4_vision_init, qwen4_vision_resident_bytes,
};

/// Returns the BF16 element offset of compressed `IK` inside a KV page for the active KV mode.
const fn active_ik_bf_off(fp8_kv: bool) -> u32 {
    if fp8_kv {
        Q4_KV_FP8_IK_BF_OFF as u32
    } else {
        Q4_KV_IK_BF_OFF as u32
    }
}

/// Minimum dense tensor byte size eligible for sector-aligned direct I/O reads (1 MiB).
const ALIGN_READ_MIN_BYTES: u64 = 1 << 20;
/// Bit mask verifying 16-byte offset alignment for `mv_bf16`'s `uint4` loads.
const ALIGN_16_MASK: u64 = 15;
/// Cooperative pass coroutine stack size in bytes (512 KiB).
const PASS_STACK_BYTES: usize = 512 << 10;
/// Total routed expert slots across all 40 backbone MoE layers (`40 * 256`).
const TOTAL_BACKBONE_EXPERTS: usize = Q4_LAYERS * Q4_EXPERTS;
/// Number of threadgroup threads used by `mv_bf16` and `mvm_bf16`.
const MV_THREADS: u32 = 256;
/// Number of threadgroup threads used by cooperative `mm_bf16` and `q4_moe_fp8_*_mm`.
const MM_THREADS: u32 = 128;
/// Tile size (M, N, K) of cooperative `mm_bf16`.
const MM_TILE: u32 = 64;
/// Standard 1D elementwise threadgroup size.
const ELEM_THREADS: u32 = 256;
/// Small rank threadgroup size for `q4_hc_silu_scale`.
const HC_SCALE_THREADS: u32 = 64;
/// Threadgroup size for Gated DeltaNet recurrent and chunk kernels.
const GDN_THREADS: u32 = 128;
/// Number of V-column tiles per Gated DeltaNet value head (`128 / 32`).
const GDN_V_TILES: u32 = 4;
/// Threadgroup size for indexer query/key prep (`Q4_IDX_HD = 128`).
const IDX_THREADS: u32 = 128;
/// Number of indexer groups scored per threadgroup by `q4_idx_score`.
const IDX_SCORE_GROUPS_PER_TG: usize = 8;
/// Minimum tokens per split-K QSA decode attention partition.
const ATTN_MIN_TOKENS_PER_PART: usize = 128;
/// Row-count threshold above which MoE runs cooperative `matmul2d` instead of `mv`.
const MOE_MM_MIN_ROWS: usize = 17;
/// Maximum in-flight read-ahead experts kept queued per pass while streaming.
const STREAM_PREFETCH_INFLIGHT: c_int = (2 * Q4_TOPK) as c_int;
/// Maximum in-flight read-ahead experts during prompt streaming.
const PROMPT_PREFETCH_INFLIGHT: c_int = Q4_EXPERTS as c_int;
/// Route source code for a resident expert hit.
const ROUTE_SRC_MEMORY: u8 = 0;
/// Route source code for a completed read-ahead hit.
const ROUTE_SRC_AHEAD: u8 = 1;
/// Route source code for an in-flight read-ahead hit.
const ROUTE_SRC_LATE: u8 = 2;
/// Route source code for an on-demand SSD read.
const ROUTE_SRC_SSD: u8 = 4;
/// Logits projection mode skipping `lm_head`.
const LOGITS_NONE: c_int = 0;
/// Logits projection mode computing only the final token row.
const LOGITS_LAST: c_int = 1;
/// Logits projection mode computing all rows in the pass.
const LOGITS_ALL: c_int = 2;
/// Number of Qwen4 pass-local static variables registered with `pass_set_variables`.
const OWN_PASS_VARS: usize = 6;
/// Number of consecutive `FusedRowDesc` entries for 2-way fused GEMV.
const FUSED_TWO: usize = 2;
/// Number of consecutive `FusedRowDesc` entries for 3-way fused GEMV.
const FUSED_THREE: usize = 3;
/// Number of coordinates per 3D M-RoPE integer tuple (`int4`).
const MROPE_STRIDE: usize = 4;
/// Near-miss candidate pool size credited in the expert store when streaming.
const NEAR_MISS_TOP: usize = 16;

/// Sync wrapper for the null-terminated list of supported `config.json` `model_type` strings.
#[repr(transparent)]
struct ModelTypeList([*const c_char; 2]);

// SAFETY: Holds only immutable static C-string literal pointers and null.
unsafe impl Sync for ModelTypeList {}

/// Supported `config.json` `model_type` values served by the Qwen4 family.
static Q4_MODEL_TYPES: ModelTypeList = ModelTypeList([c"qwen4_moe".as_ptr(), ptr::null()]);

/// Compiled Metal compute pipeline IDs used across Qwen4 execution.
#[derive(Clone, Copy)]
struct Q4Kernels {
    /// Single BF16 matrix-vector product (`M = 1`).
    mv_bf16: c_int,
    /// Two fused BF16 matrix-vector products sharing input `x` (`M = 1`).
    mv_bf16_2: c_int,
    /// Three fused BF16 matrix-vector products sharing input `x` (`M = 1`).
    mv_bf16_3: c_int,
    /// Single multi-row BF16 matrix-vector product (`2 <= M <= 8`).
    mvm_bf16: c_int,
    /// Two fused multi-row BF16 matrix-vector products (`2 <= M <= 8`).
    mvm_bf16_2: c_int,
    /// Three fused multi-row BF16 matrix-vector products (`2 <= M <= 8`).
    mvm_bf16_3: c_int,
    /// Cooperative Metal 4.1 BF16 matrix-matrix product (`M > 8`).
    mm_bf16: c_int,
    /// Embedding gather repeated across 4 residual streams.
    embed_repeat: c_int,
    /// Scatters encoded BF16 vision embeddings across residual streams.
    scatter_vision: c_int,
    /// Grouped zero-centered RMSNorm (`1 + w`).
    rmsnorm_grouped: c_int,
    /// Hyper-connection bottleneck SiLU scaling and injection gate sigmoid.
    hc_silu_scale: c_int,
    /// Fused decode hyper-connection up-projection, sigmoid, and stream mean.
    hc_up_mix_mv: c_int,
    /// Prefill hyper-connection sigmoid and stream mean reduction.
    hc_mix_mean: c_int,
    /// Four-stream residual injection add (`h += y * inj`).
    hc_inject_add: c_int,
    /// Layer-1 PLE FP8 E4M3 dequantization by scalar scale.
    ple_dequant: c_int,
    /// Layer-1 PLE signed-sqrt attention gate multiplying shared value.
    ple_gate: c_int,
    /// Layer-1 PLE dilated causal conv1d (`k=4, d=3`) plus residual add into `h`.
    ple_conv_add: c_int,
    /// Gated DeltaNet causal conv1d (`k=4, d=1`) + SiLU.
    gdn_conv_silu: c_int,
    /// Batched single-step Gated DeltaNet recurrent kernel.
    gdn_recurrent_decode: c_int,
    /// Register-resident sequential Gated DeltaNet kernel (`M <= 32`).
    gdn_recurrent_seq: c_int,
    /// Chunked WY/UT Gated DeltaNet preparation kernel (`M > 32`).
    gdn_chunk_prep: c_int,
    /// Chunked WY/UT Gated DeltaNet inter-chunk scan kernel (`M > 32`).
    gdn_chunk_scan: c_int,
    /// Gated DeltaNet standard-weight RMSNorm multiplied by `sigmoid(z)`.
    gdn_norm_sigmoid: c_int,
    /// QSA interleaved Q/gate split, `1+w` Q/K norm, 3D M-RoPE, and paged KV store.
    qsa_qk_store: c_int,
    /// FP8 E4M3 variant of QSA Q/K/V prep and paged KV store.
    qsa_qk_store_fp8: c_int,
    /// QSA indexer query `1+w` norm and partial 3D M-RoPE.
    idx_q_prep: c_int,
    /// QSA block-4 indexer key compression and paged `IK` store.
    idx_k_compress: c_int,
    /// QSA indexer ReLU dot-product scoring across compressed groups.
    idx_score: c_int,
    /// Deterministic 4-pass MSB radix top-512 group selector.
    idx_topk_512: c_int,
    /// Split-K GQA decode/verify attention partial reduction.
    qsa_attend_part: c_int,
    /// FP8 E4M3 KV split-K GQA decode/verify attention partial reduction.
    qsa_attend_part_fp8: c_int,
    /// Split-K GQA decode/verify combine fused with `* sigmoid(gate)`.
    qsa_attend_combine: c_int,
    /// Prefill GQA attention (dense or sparse + tail) fused with `* sigmoid(gate)`.
    qsa_attend_prefill: c_int,
    /// FP8 E4M3 KV prefill GQA attention (dense or sparse + tail) fused with `* sigmoid(gate)`.
    qsa_attend_prefill_fp8: c_int,
    /// Softmax top-8 router with `norm_topk_prob = true`.
    route_topk: c_int,
    /// Shared expert scalar gate dot product (`[1, 2048]`).
    shared_gate_dot: c_int,
    /// Shared expert SwiGLU activation.
    swiglu_bf: c_int,
    /// Indirect decode FP8 `[128, 128]` fused gate + up + SwiGLU.
    moe_fp8_up_swiglu_mv: c_int,
    /// Indirect decode FP8 `[128, 128]` down-proj reduce + shared expert + HC inject.
    moe_fp8_down_reduce_mv: c_int,
    /// Indirect prefill cooperative `matmul2d` FP8 gate + up + SwiGLU.
    moe_fp8_up_swiglu_mm: c_int,
    /// Indirect prefill cooperative `matmul2d` FP8 down-proj scaled by route weight.
    moe_fp8_down_mm: c_int,
    /// Prefill MoE gather-reduce + shared expert + HC residual inject.
    moe_combine_inject: c_int,
    /// MTP embedding and per-stream hidden feature combination.
    mtp_combine: c_int,
}

impl Q4Kernels {
    /// Returns an uninitialized placeholder table with `-1` indices.
    const fn empty() -> Self {
        Self {
            mv_bf16: -1,
            mv_bf16_2: -1,
            mv_bf16_3: -1,
            mvm_bf16: -1,
            mvm_bf16_2: -1,
            mvm_bf16_3: -1,
            mm_bf16: -1,
            embed_repeat: -1,
            scatter_vision: -1,
            rmsnorm_grouped: -1,
            hc_silu_scale: -1,
            hc_up_mix_mv: -1,
            hc_mix_mean: -1,
            hc_inject_add: -1,
            ple_dequant: -1,
            ple_gate: -1,
            ple_conv_add: -1,
            gdn_conv_silu: -1,
            gdn_recurrent_decode: -1,
            gdn_recurrent_seq: -1,
            gdn_chunk_prep: -1,
            gdn_chunk_scan: -1,
            gdn_norm_sigmoid: -1,
            qsa_qk_store: -1,
            qsa_qk_store_fp8: -1,
            idx_q_prep: -1,
            idx_k_compress: -1,
            idx_score: -1,
            idx_topk_512: -1,
            qsa_attend_part: -1,
            qsa_attend_part_fp8: -1,
            qsa_attend_combine: -1,
            qsa_attend_prefill: -1,
            qsa_attend_prefill_fp8: -1,
            route_topk: -1,
            shared_gate_dot: -1,
            swiglu_bf: -1,
            moe_fp8_up_swiglu_mv: -1,
            moe_fp8_down_reduce_mv: -1,
            moe_fp8_up_swiglu_mm: -1,
            moe_fp8_down_mm: -1,
            moe_combine_inject: -1,
            mtp_combine: -1,
        }
    }

    /// Resolves every required compute pipeline on `gpu`.
    unsafe fn resolve(gpu: *mut Gpu) -> Self {
        // SAFETY: `gpu` is live and every literal is a static NUL-terminated kernel name.
        unsafe {
            let find = |name: &'static CStr| gpu_find_kernel(gpu, name.as_ptr());
            Self {
                mv_bf16: find(c"mv_bf16"),
                mv_bf16_2: find(c"mv_bf16_2"),
                mv_bf16_3: find(c"mv_bf16_3"),
                mvm_bf16: find(c"mvm_bf16"),
                mvm_bf16_2: find(c"mvm_bf16_2"),
                mvm_bf16_3: find(c"mvm_bf16_3"),
                mm_bf16: find(c"mm_bf16"),
                embed_repeat: find(c"q4_embed_repeat"),
                scatter_vision: find(c"q4_scatter_vision"),
                rmsnorm_grouped: find(c"q4_rmsnorm_grouped"),
                hc_silu_scale: find(c"q4_hc_silu_scale"),
                hc_up_mix_mv: find(c"q4_hc_up_mix_mv"),
                hc_mix_mean: find(c"q4_hc_mix_mean"),
                hc_inject_add: find(c"q4_hc_inject_add"),
                ple_dequant: find(c"q4_ple_dequant"),
                ple_gate: find(c"q4_ple_gate"),
                ple_conv_add: find(c"q4_ple_conv_add"),
                gdn_conv_silu: find(c"q4_gdn_conv_silu"),
                gdn_recurrent_decode: find(c"q4_gdn_recurrent_decode"),
                gdn_recurrent_seq: find(c"q4_gdn_recurrent_seq"),
                gdn_chunk_prep: find(c"q4_gdn_chunk_prep"),
                gdn_chunk_scan: find(c"q4_gdn_chunk_scan"),
                gdn_norm_sigmoid: find(c"q4_gdn_norm_sigmoid"),
                qsa_qk_store: find(c"q4_qsa_qk_store"),
                qsa_qk_store_fp8: find(c"q4_qsa_qk_store_fp8"),
                idx_q_prep: find(c"q4_idx_q_prep"),
                idx_k_compress: find(c"q4_idx_k_compress"),
                idx_score: find(c"q4_idx_score"),
                idx_topk_512: find(c"q4_idx_topk_512"),
                qsa_attend_part: find(c"q4_qsa_attend_part"),
                qsa_attend_part_fp8: find(c"q4_qsa_attend_part_fp8"),
                qsa_attend_combine: find(c"q4_qsa_attend_combine"),
                qsa_attend_prefill: find(c"q4_qsa_attend_prefill"),
                qsa_attend_prefill_fp8: find(c"q4_qsa_attend_prefill_fp8"),
                route_topk: find(c"q4_route_topk"),
                shared_gate_dot: find(c"q4_shared_gate_dot"),
                swiglu_bf: find(c"q4_swiglu_bf"),
                moe_fp8_up_swiglu_mv: find(c"q4_moe_fp8_up_swiglu_mv"),
                moe_fp8_down_reduce_mv: find(c"q4_moe_fp8_down_reduce_mv"),
                moe_fp8_up_swiglu_mm: find(c"q4_moe_fp8_up_swiglu_mm"),
                moe_fp8_down_mm: find(c"q4_moe_fp8_down_mm"),
                moe_combine_inject: find(c"q4_moe_combine_inject"),
                mtp_combine: find(c"q4_mtp_combine"),
            }
        }
    }
}

/// BF16 weights for one 4-stream rank-256 hyper-connection block.
#[derive(Clone, Copy, Default)]
struct HcWeights {
    /// Grouped zero-centered RMSNorm weight `[8192]`.
    hc_norm: Buf,
    /// Low-rank bottleneck down-projection `[256, 8192]`.
    down: Buf,
    /// Low-rank bottleneck up-projection `[8192, 256]`.
    up: Buf,
    /// Residual stream injection gate projection `[4, 8192]` (empty for final mixer).
    inject: Buf,
}

/// BF16 dense weights for layer-1 PLE projection and dilated conv1d.
#[derive(Clone, Copy, Default)]
struct PleDenseWeights {
    /// Key projection `[8192, 2048]`.
    key_proj: Buf,
    /// Shared value projection `[2048, 2048]`.
    value_proj: Buf,
    /// Grouped zero-centered key RMSNorm `[8192]`.
    norm_key: Buf,
    /// Grouped zero-centered query RMSNorm `[8192]`.
    norm_query: Buf,
    /// Grouped zero-centered conv input RMSNorm `[8192]`.
    norm_conv: Buf,
    /// Depthwise dilated causal conv1d weight `[8192, 1, 4]`.
    conv1d: Buf,
}

/// BF16 dense weights for one Gated DeltaNet (`linear_attention`) layer.
#[derive(Clone, Copy, Default)]
struct GdnWeights {
    /// Fused QKV projection `[8192, 2048]`.
    in_proj_qkv: Buf,
    /// Sigmoid output gate projection `[4096, 2048]`.
    in_proj_z: Buf,
    /// Decay pre-activation projection `[32, 2048]`.
    in_proj_a: Buf,
    /// Learning-rate gate projection `[32, 2048]`.
    in_proj_b: Buf,
    /// Log decay base `[32]`.
    a_log: Buf,
    /// Decay softplus bias `[32]`.
    dt_bias: Buf,
    /// Depthwise causal conv1d weight `[8192, 1, 4]`.
    conv1d: Buf,
    /// Per-head standard RMSNorm weight `[128]`.
    norm: Buf,
    /// Output projection `[2048, 4096]`.
    out_proj: Buf,
}

/// BF16 dense weights for one QSA sparse (`full_attention`) layer.
#[derive(Clone, Copy, Default)]
struct QsaWeights {
    /// Interleaved query-plus-gate projection `[8192, 2048]`.
    q_proj: Buf,
    /// Key projection `[512, 2048]`.
    k_proj: Buf,
    /// Value projection `[512, 2048]`.
    v_proj: Buf,
    /// Output projection `[2048, 4096]`.
    o_proj: Buf,
    /// Zero-centered query RMSNorm `[256]`.
    q_norm: Buf,
    /// Zero-centered key RMSNorm `[256]`.
    k_norm: Buf,
    /// Fused indexer query-plus-key projection `[640, 2048]`.
    index_qk_proj: Buf,
    /// Zero-centered indexer query RMSNorm `[128]`.
    index_q_norm: Buf,
    /// Zero-centered indexer key RMSNorm `[128]`.
    index_k_norm: Buf,
}

/// BF16 dense MoE router and shared-expert weights for one decoder layer.
#[derive(Clone, Copy, Default)]
struct MoeDenseWeights {
    /// Top-8 router gate projection `[256, 2048]`.
    gate: Buf,
    /// Shared expert gate projection `[512, 2048]`.
    sh_gate_proj: Buf,
    /// Shared expert up projection `[512, 2048]`.
    sh_up_proj: Buf,
    /// Shared expert down projection `[2048, 512]`.
    sh_down_proj: Buf,
    /// Shared expert scalar sigmoid gate `[1, 2048]`.
    sh_gate: Buf,
}

/// Dense weights of one decoder layer.
#[derive(Clone, Copy, Default)]
struct LayerWeights {
    /// Attention sub-block hyper-connection weights.
    attn_hc: HcWeights,
    /// MLP sub-block hyper-connection weights.
    mlp_hc: HcWeights,
    /// MoE router and shared-expert weights.
    moe: MoeDenseWeights,
}

/// Dense and resident FP8 expert weights for the native 1-layer MTP drafter.
#[derive(Clone, Copy, Default)]
struct MtpWeights {
    /// Zero-centered RMSNorm applied to next-token embedding `[2048]` BF16.
    pre_fc_norm_emb: Buf,
    /// Grouped zero-centered RMSNorm applied to 4-stream hidden state `[8192]` BF16.
    pre_fc_norm_hid: Buf,
    /// Embedding projection `[2048, 2048]` BF16.
    fc_emb: Buf,
    /// Shared per-stream hidden state projection `[2048, 2048]` BF16.
    fc_hid: Buf,
    /// Attention sub-block hyper-connection weights for `mtp.layers.0`.
    attn_hc: HcWeights,
    /// MLP sub-block hyper-connection weights for `mtp.layers.0`.
    mlp_hc: HcWeights,
    /// QSA sparse attention weights for `mtp.layers.0`.
    qsa: QsaWeights,
    /// MoE router and shared-expert dense weights for `mtp.layers.0`.
    moe: MoeDenseWeights,
    /// Final 4-stream hyper-connection mixer before shared `lm_head`.
    final_mixer: HcWeights,
    /// Consolidated contiguous FP8 weights for all `256 * 3` MTP experts (`768 MiB`).
    expert_weights: Buf,
    /// Consolidated contiguous FP32 block scales for all `256 * 3` MTP experts (`192 KiB`).
    expert_scales: Buf,
}

/// All always-resident backbone dense GPU weight buffers.
struct BackboneWeights {
    /// Token embedding table `[248320, 2048]` BF16.
    embed_tokens: Buf,
    /// Untied output projection table `[248320, 2048]` BF16.
    lm_head: Buf,
    /// Final 4-stream hyper-connection mixer (no separate final RMSNorm).
    final_mixer: HcWeights,
    /// Precomputed partial RoPE inverse frequencies `[32]` FP32.
    inv_freq: Buf,
    /// Consolidated FP32 `[128, 128]` block scales for all `40 * 256` routed experts (`7.5 MiB`).
    expert_scales: Buf,
    /// Layer-1 PLE projection and dilated conv1d weights.
    ple: PleDenseWeights,
    /// Per-layer hyper-connection and MoE dense weights (`40`).
    layers: [LayerWeights; Q4_LAYERS],
    /// Gated DeltaNet weights (`30`).
    gdn: [GdnWeights; Q4_GDN_LAYERS],
    /// QSA sparse attention weights (`10`).
    qsa: [QsaWeights; Q4_QSA_LAYERS],
    /// Native 1-layer MTP speculative draft weights (populated when `ACTIVE_DRAFTS > 0`).
    mtp: MtpWeights,
}

impl BackboneWeights {
    /// Allocates a zero-initialized `BackboneWeights` box at a stable address for `WeightGroup`.
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            embed_tokens: Buf::default(),
            lm_head: Buf::default(),
            final_mixer: HcWeights::default(),
            inv_freq: Buf::default(),
            expert_scales: Buf::default(),
            ple: PleDenseWeights::default(),
            layers: [LayerWeights::default(); Q4_LAYERS],
            gdn: [GdnWeights::default(); Q4_GDN_LAYERS],
            qsa: [QsaWeights::default(); Q4_QSA_LAYERS],
            mtp: MtpWeights::default(),
        })
    }
}

/// Locates one merged weight matrix (`gate`, `up`, or `down`) inside an `ExpertStore` slot.
#[derive(Clone, Copy, Default)]
struct ExpertPartLoc {
    /// Index into `ExpertStore`'s `at[..]` merged span array (`0..3`).
    span_idx: u8,
    /// Byte offset inside that merged span (`0`, `1_048_576`, or `2_097_152`).
    sub_off: u32,
}

/// Per-expert layout mapping `[gate, up, down]` matrices to merged file spans.
#[derive(Clone, Copy, Default)]
struct ExpertLoc {
    /// Span index and intra-span offset for `[gate, up, down]`.
    mat: [ExpertPartLoc; Q4_EXPERT_MATRICES],
}

/// Parameter pointer passed to `fill_expert_scales` during backbone load.
#[repr(C)]
#[derive(Clone, Copy)]
struct ScaleFillParam {
    /// Pointer to boxed immutable list of equal-sized tensor descriptors.
    tensors: *const Tensor,
    /// Total tensor count.
    count: usize,
    /// Byte length of each tensor descriptor.
    elem_bytes: usize,
}

/// Parameter passed to `fill_inv_freq` callback during backbone load.
#[repr(C)]
#[derive(Clone, Copy)]
struct InvFreqParam {
    /// RoPE base frequency (`10_000_000.0`).
    theta: f64,
}

/// Routed experts currently held pinned in `ExpertStore` for one in-flight streaming layer.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeldExperts {
    /// MoE layer index (`0..40`).
    layer: c_int,
    /// Number of held expert IDs stored in `experts`.
    n: c_int,
    /// Held expert indices.
    experts: [c_int; Q4_EXPERTS],
}

impl HeldExperts {
    /// Empty hold record with zero held experts.
    const EMPTY: Self = Self {
        layer: 0,
        n: 0,
        experts: [0; Q4_EXPERTS],
    };
}

/// Pass-local resizable scratch GPU buffers (swapped across cooperative passes).
#[repr(C)]
#[derive(Clone, Copy)]
struct Q4Work {
    /// Allocated token row capacity for activation buffers.
    cap_rows: usize,
    /// Allocated row capacity for `logits`.
    logits_rows: usize,
    /// Allocated indexer score buffer capacity in floats (`rows * max_groups`).
    idx_score_cap: usize,
    /// Allocated chunked Gated DeltaNet capacity in chunks (`0` until `rows > 32`).
    gdn_chunk_cap: usize,
    /// Non-zero when lazy speculative verification stash buffers are allocated.
    has_verify_stash: c_int,
    /// Pending `verify` target state pointer (null when none).
    verify_state: *mut Qwen4State,
    /// Pending `verify` starting token position.
    verify_pos: c_int,
    /// Pending `verify` evaluated token count (`1..=16`).
    verify_count: usize,
    /// Input token IDs `[cap_rows]` `i32`.
    ids: Buf,
    /// Sequence positions `[cap_rows]` `i32`.
    positions: Buf,
    /// 3D M-RoPE integer tuples `[cap_rows, 4]` `i32`.
    mrope_pos: Buf,
    /// Per-sequence device pointer table `[MAX_BATCH]` `u64` (KV page table / conv / SSM / tail).
    seq_ptrs: Buf,
    /// Secondary device pointer table `[MAX_BATCH]` `u64` (tail positions).
    seq_ptrs2: Buf,
    /// Four-stream residual hidden state `[cap_rows, 8192]` FP32.
    h: Buf,
    /// Grouped-normed 4-stream state `[cap_rows, 8192]` FP32.
    h_norm: Buf,
    /// Hyper-connection bottleneck `[cap_rows, 256]` FP32.
    hc_down: Buf,
    /// Hyper-connection up-projection `[cap_rows, 8192]` FP32 (prefill `M > 8`).
    hc_up: Buf,
    /// Hyper-connection injection gates `[cap_rows, 4]` FP32.
    hc_inj: Buf,
    /// Mixed single-stream block input `[cap_rows, 2048]` FP32.
    mixed: Buf,
    /// Single-stream sub-block output `[cap_rows, 2048]` FP32.
    block_out: Buf,
    /// Gathered PLE FP8 codes `[cap_rows, 2048]` `u8`.
    ple_codes: Buf,
    /// Dequantized PLE embedding `[cap_rows, 2048]` FP32.
    ple_emb: Buf,
    /// PLE key / gated scratch `[cap_rows, 8192]` FP32.
    ple_a: Buf,
    /// PLE query / normed gated scratch `[cap_rows, 8192]` FP32.
    ple_b: Buf,
    /// PLE shared value `[cap_rows, 2048]` FP32.
    ple_v: Buf,
    /// GDN raw QKV / QSA raw interleaved Q+gate `[cap_rows, 8192]` FP32.
    qkv_raw: Buf,
    /// GDN post-conv QKV `[cap_rows, 8192]` FP32.
    qkv_conv: Buf,
    /// GDN output gate `z` / attention combined output `[cap_rows, 4096]` FP32.
    z_or_attn: Buf,
    /// GDN output before `out_proj` `[cap_rows, 4096]` FP32.
    gdn_out: Buf,
    /// GDN decay pre-activation `a` `[cap_rows, 32]` FP32.
    gdn_a: Buf,
    /// GDN learning-rate pre-activation `b` `[cap_rows, 32]` FP32.
    gdn_b: Buf,
    /// Chunked GDN `q_dec` scratch `[chunks, 32, 64, 128]` FP32.
    gdn_q_dec: Buf,
    /// Chunked GDN `k_dec` scratch `[chunks, 32, 64, 128]` FP32.
    gdn_k_dec: Buf,
    /// Chunked GDN `w` scratch `[chunks, 32, 64, 128]` FP32.
    gdn_w: Buf,
    /// Chunked GDN `u` scratch `[chunks, 32, 64, 128]` FP32.
    gdn_u: Buf,
    /// Chunked GDN intra-chunk attention `[chunks, 32, 64, 64]` FP32.
    gdn_intra: Buf,
    /// Chunked GDN scalar chunk decay `[chunks, 32]` FP32.
    gdn_cdecay: Buf,
    /// QSA raw keys `[cap_rows, 512]` FP32.
    k_raw: Buf,
    /// QSA raw values `[cap_rows, 512]` FP32.
    v_raw: Buf,
    /// QSA indexer raw Q+K `[cap_rows, 640]` FP32.
    iqk_raw: Buf,
    /// QSA normalized rotated queries `[cap_rows, 16, 256]` BF16.
    q_bf: Buf,
    /// QSA output gate values `[cap_rows, 16, 256]` BF16.
    g_bf: Buf,
    /// QSA indexer queries `[cap_rows, 4, 128]` BF16.
    iq_bf: Buf,
    /// QSA indexer scores `[idx_score_cap]` FP32 (resized lazily for long contexts).
    idx_scores: Buf,
    /// QSA selected top-512 group indices `[cap_rows, 512]` `i32`.
    idx_sel: Buf,
    /// Split-K attention partial output `[cap_rows, 16, 16, 256]` FP32 (capped at verify rows).
    attn_part_o: Buf,
    /// Split-K attention partial max/sum `[cap_rows, 16, 16, 2]` FP32.
    attn_part_ml: Buf,
    /// Router logits `[cap_rows, 256]` FP32.
    route_logits: Buf,
    /// Top-8 selected expert IDs `[cap_rows, 8]` `u32`.
    route_ids: Buf,
    /// Top-8 normalized routing weights `[cap_rows, 8]` FP32.
    route_wts: Buf,
    /// Shared expert gate activation `[cap_rows, 512]` FP32.
    sh_g: Buf,
    /// Shared expert up activation `[cap_rows, 512]` FP32.
    sh_u: Buf,
    /// Shared expert scalar gate dot `[cap_rows]` FP32.
    sh_gate: Buf,
    /// Shared expert down-proj output `[cap_rows, 2048]` FP32.
    sh_out: Buf,
    /// Routed expert SwiGLU intermediate `[cap_rows * 8, 512]` BF16.
    moe_inter: Buf,
    /// Streaming per-layer indirect `Q4ExpertAddr[256]` staging buffer.
    stream_addrs: Buf,
    /// Prefill sorted pair source token indices `[cap_rows * 8]` `u32`.
    ptok: Buf,
    /// Prefill sorted pair routing weights `[cap_rows * 8]` FP32.
    pw: Buf,
    /// Prefill inverse token-slot -> pair index map `[cap_rows * 8]` `u32`.
    tok_pairs: Buf,
    /// Prefill expert tile descriptors `[cap_rows * 8 + 256]` `Q4MoeTile`.
    tiles: Buf,
    /// Prefill per-pair weighted `down_proj` output `[cap_rows * 8, 2048]` FP32.
    pair_out: Buf,
    /// Vocabulary output logits `[logits_rows, 248320]` FP32.
    logits: Buf,
    /// Lazy verify stash: pre-conv GDN `qkv_raw [30, 16, 8192]` FP32.
    verify_gdn_qkv: Buf,
    /// Lazy verify stash: GDN `a [30, 16, 32]` FP32.
    verify_gdn_a: Buf,
    /// Lazy verify stash: GDN `b [30, 16, 32]` FP32.
    verify_gdn_b: Buf,
    /// Lazy verify stash: PLE normed gated input `[16, 8192]` FP32.
    verify_ple_gn: Buf,
    /// Lazy verify stash: QSA indexer raw Q+K `[10, 16, 640]` FP32.
    verify_idx_iqk: Buf,
    /// Lazy verify stash: pre-final-mixer 4-stream hidden states `[16, 8192]` FP32.
    verify_hidden: Buf,
    /// Lazy verify stash: saved positions `[16]` `i32` for `accept` replay.
    verify_positions: Buf,
    /// Lazy verify stash: saved 3D M-RoPE positions `[16, 4]` `i32` for `accept` replay.
    verify_mrope: Buf,
    /// Lazy verify stash: dummy `h` target `[16, 8192]` FP32 for PLE conv state commit.
    verify_dummy_h: Buf,
    /// Lazy verify stash: per-layer indirect pointer block `[30 + 10 + 10 + 10]` `u64` for `accept`.
    verify_ptrs: Buf,
}

impl Q4Work {
    /// Returns an all-zero empty workspace.
    const fn zeroed() -> Self {
        let z = Buf {
            gpu: ptr::null_mut(),
            obj: ptr::null_mut(),
            ptr: ptr::null_mut(),
            size: 0,
            off: 0,
            address: 0,
            memory: ptr::null_mut(),
            allocated: 0,
        };
        Self {
            cap_rows: 0,
            logits_rows: 0,
            idx_score_cap: 0,
            gdn_chunk_cap: 0,
            has_verify_stash: 0,
            verify_state: ptr::null_mut(),
            verify_pos: -1,
            verify_count: 0,
            ids: z,
            positions: z,
            mrope_pos: z,
            seq_ptrs: z,
            seq_ptrs2: z,
            h: z,
            h_norm: z,
            hc_down: z,
            hc_up: z,
            hc_inj: z,
            mixed: z,
            block_out: z,
            ple_codes: z,
            ple_emb: z,
            ple_a: z,
            ple_b: z,
            ple_v: z,
            qkv_raw: z,
            qkv_conv: z,
            z_or_attn: z,
            gdn_out: z,
            gdn_a: z,
            gdn_b: z,
            gdn_q_dec: z,
            gdn_k_dec: z,
            gdn_w: z,
            gdn_u: z,
            gdn_intra: z,
            gdn_cdecay: z,
            k_raw: z,
            v_raw: z,
            iqk_raw: z,
            q_bf: z,
            g_bf: z,
            iq_bf: z,
            idx_scores: z,
            idx_sel: z,
            attn_part_o: z,
            attn_part_ml: z,
            route_logits: z,
            route_ids: z,
            route_wts: z,
            sh_g: z,
            sh_u: z,
            sh_gate: z,
            sh_out: z,
            moe_inter: z,
            stream_addrs: z,
            ptok: z,
            pw: z,
            tok_pairs: z,
            tiles: z,
            pair_out: z,
            logits: z,
            verify_gdn_qkv: z,
            verify_gdn_a: z,
            verify_gdn_b: z,
            verify_ple_gn: z,
            verify_idx_iqk: z,
            verify_hidden: z,
            verify_positions: z,
            verify_mrope: z,
            verify_dummy_h: z,
            verify_ptrs: z,
        }
    }
}

/// Per-process initialized Qwen4 global state (single loaded instance, matching other families).
static mut INITIALIZED: bool = false;
/// Live Metal GPU handle.
static mut GPU: *mut Gpu = ptr::null_mut();
/// Model automatic workspace memory slot.
static mut WORK_SLOT: *mut MemorySlot = ptr::null_mut();
/// Per-sequence state accounting memory slot.
static mut STATE_SLOT: MemorySlot = MemorySlot {
    next: ptr::null_mut(),
    account: ptr::null_mut(),
    kind: MemoryKind::State,
    role: MemoryRole::State,
    dependency: ptr::null_mut(),
    children: ptr::null_mut(),
    sibling: ptr::null_mut(),
    name: ptr::null(),
    bytes: 0,
    payload: 0,
    pins: 0,
    touched: 0.0,
    automatic: 0,
    ready: core::sync::atomic::AtomicI32::new(0),
    can_evict: None,
    evict: None,
    context: ptr::null_mut(),
};
/// Configured maximum context length in tokens.
static mut MAX_CTX: c_int = Q4_DEFAULT_CTX;
/// Non-zero when progress logging to `stderr` is suppressed.
static mut QUIET: bool = false;
/// Active MTP draft count (0 until native MTP head is wired).
static mut ACTIVE_DRAFTS: usize = 0;
/// True when QSA and MTP KV caches store approximate FP8 E4M3 rows with per-head FP16 scales.
static mut FP8_KV: bool = false;
/// True once `LAYER_ADDR_BUFS` holds every resident expert at `ALL_RESIDENT_GEN`.
static mut ALL_RESIDENT: bool = false;
/// `ExpertStore` eviction/unmap generation at which `LAYER_ADDR_BUFS` was populated.
static mut ALL_RESIDENT_GEN: u64 = 0;
/// Live [`EngineModel`] instance executing `load_moe`, `prepare_moe_pass`, and `run_idle_work`.
static mut LIVE_ENGINE_MODEL: Option<EngineModel<Qwen4Model>> = None;
/// Parsed checkpoint configuration.
static mut CONFIG: Option<Qwen4Config> = None;
/// Open safetensors index keeping shard file descriptors alive for `ExpertStore` and `PleCache`.
static mut TENSOR_INDEX: *mut TensorIndex = ptr::null_mut();
/// Heap-pinned backbone dense weight descriptors.
static mut WEIGHTS: Option<Box<BackboneWeights>> = None;
/// Raw pointer to the dense backbone `WeightGroup`.
static mut TEXT_WEIGHTS_RAW: *mut WeightGroup = ptr::null_mut();
/// Typed handle around the dense backbone `WeightGroup`.
static mut TEXT_WEIGHTS_HANDLE: Option<WeightGroupHandle<OwnedWeightGroup>> = None;
/// Raw pointer to the routed `ExpertStore`.
static mut EXPERT_STORE_RAW: *mut ExpertStore = ptr::null_mut();
/// Typestate cell around the routed `ExpertStoreHandle`.
static mut EXPERT_STORE_CELL: Option<ExpertStoreCell<ExpertStoreHandle>> = None;
/// Immutable flattened `[40 * 256 * 3]` merged `FileSpan` array owned for `ExpertStore`.
static mut EXPERT_SPANS: Option<Box<[FileSpan]>> = None;
/// Per-layer `[40]` active span count array passed inside `ExpertLayout`.
static mut EXPERT_SPAN_COUNTS: [c_int; Q4_LAYERS] = [Q4_EXPERT_MATRICES as c_int; Q4_LAYERS];
/// Per-expert mapping from `[gate, up, down]` to merged `ExpertStore` span + offset.
static mut EXPERT_LOCS: Option<Box<[ExpertLoc]>> = None;
/// Immutable scale tensor descriptors read by `fill_expert_scales`.
static mut SCALE_TENSORS: Option<Box<[Tensor]>> = None;
/// Immutable MTP FP8 expert weight tensor descriptors (`256 * 3`).
static mut MTP_WEIGHT_TENSORS: Option<Box<[Tensor]>> = None;
/// Immutable MTP FP32 expert scale tensor descriptors (`256 * 3`).
static mut MTP_SCALE_TENSORS: Option<Box<[Tensor]>> = None;
/// Resident indirect `Q4ExpertAddr[256]` table for `mtp.layers.0`.
static mut MTP_ADDR_BUF: Buf = Buf {
    gpu: ptr::null_mut(),
    obj: ptr::null_mut(),
    ptr: ptr::null_mut(),
    size: 0,
    off: 0,
    address: 0,
    memory: ptr::null_mut(),
    allocated: 0,
};
/// Scratch resident copy of MTP unfinished block-4 indexer key tail (`[4, 128]` BF16).
static mut MTP_TMP_TK: Buf = Buf {
    gpu: ptr::null_mut(),
    obj: ptr::null_mut(),
    ptr: ptr::null_mut(),
    size: 0,
    off: 0,
    address: 0,
    memory: ptr::null_mut(),
    allocated: 0,
};
/// Scratch resident copy of MTP unfinished block-4 indexer group-start position (`int4`).
static mut MTP_TMP_TP: Buf = Buf {
    gpu: ptr::null_mut(),
    obj: ptr::null_mut(),
    ptr: ptr::null_mut(),
    size: 0,
    off: 0,
    address: 0,
    memory: ptr::null_mut(),
    allocated: 0,
};
/// Heap-pinned resident GPU indirect `Q4ExpertAddr` tables (`40` layers × `256` experts).
static mut LAYER_ADDR_BUFS: [Buf; Q4_LAYERS] = [Buf {
    gpu: ptr::null_mut(),
    obj: ptr::null_mut(),
    ptr: ptr::null_mut(),
    size: 0,
    off: 0,
    address: 0,
    memory: ptr::null_mut(),
    allocated: 0,
}; Q4_LAYERS];
/// Heap-pinned layer-1 PLE hash metadata and accounted `ClaimedHostBuf` shard cache.
static mut PLE_CACHE: Option<Box<PleCache>> = None;
/// Resolved Metal compute pipelines.
static mut KERNELS: Q4Kernels = Q4Kernels::empty();
/// Pass-local scratch workspace (swapped on cooperative pass switch).
static mut WORK: Q4Work = Q4Work::zeroed();
/// Pass-local sequence number of the last committed Metal command buffer.
static mut LAST_COMMITTED: u64 = 0;
/// Pass-local currently held streaming experts awaiting command buffer completion.
static mut HELD: HeldExperts = HeldExperts::EMPTY;
/// Pass-local command buffer sequence number protecting `HELD`.
static mut HELD_CMD: u64 = 0;
/// Pass-local borrowed array of encoded prompt media items attached to the active prefill.
static mut PREFILL_MEDIA: *const Media = ptr::null();
/// Pass-local count of valid items in `PREFILL_MEDIA`.
static mut PREFILL_MEDIA_COUNT: c_int = 0;
/// Cumulative decode token rows processed since load.
static mut DECODE_ROWS: u64 = 0;
/// Cumulative prefill token rows processed since load.
static mut PREFILL_ROWS: u64 = 0;
/// Cumulative wall seconds spent in decode passes.
static mut DECODE_SECONDS: f64 = 0.0;
/// Cumulative GPU busy seconds spent in decode passes.
static mut DECODE_GPU_SECONDS: f64 = 0.0;
/// Active prompt layer reported to status views (`0` when idle).
static mut PREFILL_LAYER_NOW: c_int = 0;
/// Active prompt row count reported to status views (`0` when idle).
static mut PREFILL_ROWS_NOW: c_int = 0;
/// Zero-initialized `ExpertStoreCounts` constant for static initialization.
const ZERO_STORE_COUNTS: ExpertStoreCounts = ExpertStoreCounts {
    hits: 0,
    misses: 0,
    prefetch_hits: 0,
    prefetches: 0,
    bytes: 0,
    evictions: 0,
    late: 0,
    cancelled: 0,
    substituted: 0,
    remaps: 0,
    given_back: 0,
    decode_uses: 0,
    row_own: 0,
    row_ahead: 0,
    row_late: 0,
    row_sub: 0,
    row_ssd: 0,
    row_unique: 0,
    read_s: 0.0,
};
/// Aggregate expert-store counts captured on decode passes.
static mut DECODE_STORE_COUNTS: ExpertStoreCounts = ZERO_STORE_COUNTS;
/// Aggregate expert-store counts captured on prefill passes.
static mut PREFILL_STORE_COUNTS: ExpertStoreCounts = ZERO_STORE_COUNTS;
/// Most recently recorded prefill chunk plan.
static mut LAST_PLAN: ModelPlan = ModelPlan {
    chunks: 0,
    tokens: 0,
    decoder_tokens: 0,
    ced_applied: 0,
    prune_applied: 0,
    prefix_tokens: 0,
};
/// Static MoE routing geometry for Qwen4-35B-A3B (`40` routed layers, `top-8`, `256` experts).
pub(super) const Q4_ROUTED_GEOMETRY: crate::bytes::RoutedGeometry =
    crate::bytes::RoutedGeometry::new(
        crate::bytes::RoutedLayers::exact::<Q4_LAYERS>(),
        crate::bytes::ActiveExpertsPerLayer::exact::<Q4_TOPK>(),
        crate::bytes::ExpertsPerLayer::exact::<Q4_EXPERTS>(),
    );
/// Last recorded routed expert IDs per decode batch row `[8][40 * 8]`.
static mut LAST_ROUTE_IDS: [[u16; Q4_LAYERS * Q4_TOPK]; Q4_MAX_BATCH_ROWS] =
    [[0; Q4_LAYERS * Q4_TOPK]; Q4_MAX_BATCH_ROWS];
/// Last recorded route source codes per decode batch row `[8][40 * 8]`.
static mut LAST_ROUTE_SRCS: [[u8; Q4_LAYERS * Q4_TOPK]; Q4_MAX_BATCH_ROWS] =
    [[ROUTE_SRC_MEMORY; Q4_LAYERS * Q4_TOPK]; Q4_MAX_BATCH_ROWS];
/// Per-layer decode step numbers matching [`LAST_ROUTE_STEPS`] when that layer's route was recorded.
static mut LAST_ROUTE_STEP: [[u64; Q4_LAYERS]; Q4_MAX_BATCH_ROWS] =
    [[0; Q4_LAYERS]; Q4_MAX_BATCH_ROWS];
/// Monotonic counter incremented on every batched decode pass that records expert routes.
static mut LAST_ROUTE_STEPS: u64 = 0;
/// Number of peer cooperative passes currently sharing the GPU.
static mut OTHER_PASSES: c_int = 0;
/// Cached minimum bytes required to run a full pass.
static mut REQUIRED_BYTES: u64 = 0;

/// Extension obtaining the raw Metal command buffer pointer for sequential dispatches.
trait EncExt {
    /// Emits any pending barrier and returns the raw `GpuCommandBuffer` pointer.
    fn cmd_ptr(&mut self) -> *mut GpuCommandBuffer;
}

impl EncExt for ConcurrentCommandEncoder<MetalConcurrentBackend> {
    #[inline]
    fn cmd_ptr(&mut self) -> *mut GpuCommandBuffer {
        let mut raw = ptr::null_mut();
        self.parallel(|scope| {
            raw = scope.encoder_mut().raw_mut();
        });
        raw
    }
}

/// Dereferences a raw pointer to a process-lifetime `static mut T`.
#[inline]
unsafe fn static_ref<T>(slot: *const T) -> &'static T {
    // SAFETY: Caller guarantees `slot` points to a static initialized on the engine thread.
    unsafe { &*slot }
}

/// Mutably dereferences a raw pointer to a process-lifetime `static mut T`.
#[inline]
unsafe fn static_mut<T>(slot: *mut T) -> &'static mut T {
    // SAFETY: Caller guarantees exclusive engine-thread access to the pointed static.
    unsafe { &mut *slot }
}

/// Copies a plain parameter struct inline into Metal argument binding `idx`.
#[inline]
unsafe fn bind_val<T>(c: *mut GpuCommandBuffer, idx: c_int, value: &T) {
    // SAFETY: Caller passes an open command buffer and initialized `value`.
    unsafe { gpu_copy_bytes(c, idx, (value as *const T).cast::<c_void>(), size_of::<T>()) };
}

/// Returns the effective 64-bit GPU virtual address of `b` (including sub-slice offset).
#[inline]
const fn buf_addr(b: &Buf) -> u64 {
    b.address + (b.off as u64)
}

/// Waits for the current pass's last committed GPU command buffer and releases held experts.
unsafe fn model_sync() {
    // SAFETY: Runs on the engine thread owning `WORK`, `LAST_COMMITTED`, and `HELD`.
    unsafe {
        if LAST_COMMITTED != 0 {
            gpu_wait_until_finished(GPU, LAST_COMMITTED);
            LAST_COMMITTED = 0;
        }
        release_held_experts();
    }
}

/// Releases any streaming experts held by the active pass once `HELD_CMD` has finished.
unsafe fn release_held_experts() {
    // SAFETY: Caller ensures GPU work referencing `HELD` has completed or awaits `HELD_CMD`.
    unsafe {
        if HELD.n > 0 && !EXPERT_STORE_RAW.is_null() {
            if HELD_CMD != 0 {
                gpu_wait_until_finished(GPU, HELD_CMD);
                HELD_CMD = 0;
            }
            expert_store_release(
                EXPERT_STORE_RAW,
                HELD.layer,
                (&raw const HELD.experts).cast::<c_int>(),
                HELD.n,
            );
            HELD.n = 0;
        }
    }
}

/// Commits `enc` and records its monotonic sequence number on the active pass.
unsafe fn commit_enc(enc: ConcurrentCommandEncoder<MetalConcurrentBackend>) -> u64 {
    // SAFETY: Finalizes the concurrent Metal encoder and stores the sequence number.
    unsafe {
        enc.into_inner().commit();
        let seq = gpu_last_committed(GPU);
        LAST_COMMITTED = seq;
        seq
    }
}

/// Accumulates deltas from `after - before` into `dst` store counter totals.
fn add_store_delta(
    dst: &mut ExpertStoreCounts,
    before: ExpertStoreCounts,
    after: ExpertStoreCounts,
) {
    dst.hits += after.hits.saturating_sub(before.hits);
    dst.misses += after.misses.saturating_sub(before.misses);
    dst.prefetch_hits += after.prefetch_hits.saturating_sub(before.prefetch_hits);
    dst.prefetches += after.prefetches.saturating_sub(before.prefetches);
    dst.bytes += after.bytes.saturating_sub(before.bytes);
    dst.evictions += after.evictions.saturating_sub(before.evictions);
    dst.late += after.late.saturating_sub(before.late);
    dst.cancelled += after.cancelled.saturating_sub(before.cancelled);
    dst.substituted += after.substituted.saturating_sub(before.substituted);
    dst.remaps += after.remaps.saturating_sub(before.remaps);
    dst.given_back += after.given_back.saturating_sub(before.given_back);
    dst.decode_uses += after.decode_uses.saturating_sub(before.decode_uses);
    dst.row_own += after.row_own.saturating_sub(before.row_own);
    dst.row_ahead += after.row_ahead.saturating_sub(before.row_ahead);
    dst.row_late += after.row_late.saturating_sub(before.row_late);
    dst.row_sub += after.row_sub.saturating_sub(before.row_sub);
    dst.row_ssd += after.row_ssd.saturating_sub(before.row_ssd);
    dst.row_unique += after.row_unique.saturating_sub(before.row_unique);
    dst.read_s += (after.read_s - before.read_s).max(0.0);
}

/// Fills precomputed partial RoPE inverse frequency table (`32` FP32 entries).
unsafe extern "C" fn fill_inv_freq(buf: *mut Buf, params: *const c_void) {
    // SAFETY: `buf` holds `Q4_ROPE_HALF * 4` bytes and `params` points to `InvFreqParam`.
    unsafe {
        let p = &*params.cast::<InvFreqParam>();
        let dst = core::slice::from_raw_parts_mut((*buf).ptr.cast::<f32>(), Q4_ROPE_HALF);
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = (1.0 / p.theta.powf((2 * i) as f64 / (Q4_ROPE_DIM as f64))) as f32;
        }
    }
}

/// Reads `count` equal-sized checkpoint tensors sequentially into one resident GPU buffer.
unsafe extern "C" fn fill_expert_scales(buf: *mut Buf, params: *const c_void) {
    // SAFETY: `buf` holds `count * elem_bytes` bytes and `params` points to `ScaleFillParam`.
    unsafe {
        let p = &*params.cast::<ScaleFillParam>();
        let tensors = core::slice::from_raw_parts(p.tensors, p.count);
        let dst = core::slice::from_raw_parts_mut((*buf).ptr, p.count * p.elem_bytes);
        for (i, t) in tensors.iter().enumerate() {
            let off = i * p.elem_bytes;
            t.read_exact(&mut dst[off..off + p.elem_bytes]);
        }
    }
}

/// Registers one required dense tensor in `wg`, enabling aligned direct I/O when 16-byte aligned.
unsafe fn add_dense(wg: *mut WeightGroup, index: &TensorIndex, dst: *mut Buf, name: &str) {
    let t = index.get(name.as_bytes());
    let aligned = c_int::from(t.size >= ALIGN_READ_MIN_BYTES && (t.off & ALIGN_16_MASK) == 0);
    // SAFETY: `wg` and `dst` stay at stable addresses for the process lifetime.
    unsafe { weight_group_add_tensor(wg, dst, t, aligned) };
}

/// Registers a hyper-connection block's BF16 weights (`has_inject` adds `block_inject_weight`).
unsafe fn add_hc(
    wg: *mut WeightGroup,
    index: &TensorIndex,
    dst: *mut HcWeights,
    prefix: &str,
    has_inject: bool,
) {
    // SAFETY: `wg` and `dst` fields remain at stable heap addresses.
    unsafe {
        add_dense(
            wg,
            index,
            &raw mut (*dst).hc_norm,
            &format!("{prefix}.hc_norm.weight"),
        );
        add_dense(
            wg,
            index,
            &raw mut (*dst).down,
            &format!("{prefix}.input_mix_weight_down.weight"),
        );
        add_dense(
            wg,
            index,
            &raw mut (*dst).up,
            &format!("{prefix}.input_mix_weight_up.weight"),
        );
        if has_inject {
            add_dense(
                wg,
                index,
                &raw mut (*dst).inject,
                &format!("{prefix}.block_inject_weight.weight"),
            );
        }
    }
}

/// Coalesces adjacent `[gate, up, down]` FP8 tensors sharing one file descriptor into 1..=3 spans.
fn build_merged_expert_spans(
    tensors: [Tensor; Q4_EXPERT_MATRICES],
) -> ([FileSpan; Q4_EXPERT_MATRICES], ExpertLoc) {
    let mut order = [0usize, 1, 2];
    order.sort_by_key(|&i| (tensors[i].fd, tensors[i].off));

    let mut spans = [FileSpan::default(); Q4_EXPERT_MATRICES];
    let mut loc = ExpertLoc::default();
    let mut nspan = 0usize;

    for &mat_i in &order {
        let t = tensors[mat_i];
        if t.size != Q4_EXPERT_WEIGHT_BYTES as u64 {
            die_msg(&format!(
                "qwen4 expert weight matrix size {}, expected {Q4_EXPERT_WEIGHT_BYTES}",
                t.size
            ));
        }
        if (t.off & 7) != 0 {
            die_msg(&format!(
                "qwen4 expert weight offset {} is not 8-byte aligned",
                t.off
            ));
        }
        if nspan > 0 {
            let prev = &mut spans[nspan - 1];
            if prev.fd == t.fd && prev.off + prev.len == t.off {
                loc.mat[mat_i] = ExpertPartLoc {
                    span_idx: (nspan - 1) as u8,
                    sub_off: prev.len as u32,
                };
                prev.len += t.size;
                continue;
            }
        }
        spans[nspan] = FileSpan {
            fd: t.fd,
            off: t.off,
            len: t.size,
        };
        loc.mat[mat_i] = ExpertPartLoc {
            span_idx: nspan as u8,
            sub_off: 0,
        };
        nspan += 1;
    }

    (spans, loc)
}

/// Opens checkpoint metadata, registers dense `WeightGroup`, builds `ExpertStore`, and opens `PleCache`.
///
/// # Safety
/// `gpu`, `work_slot`, `dir`, and `options` must point to live initialized objects.
pub(super) unsafe fn init_model_metadata(
    gpu: *mut Gpu,
    work_slot: *mut MemorySlot,
    dir: *const c_char,
    options: *const Options,
) {
    // SAFETY: Called on the engine thread once per model load; idempotent when already initialized.
    unsafe {
        if INITIALIZED {
            return;
        }
        GPU = gpu;
        WORK_SLOT = work_slot;
        KERNELS = Q4Kernels::resolve(gpu);

        let dir_str = CStr::from_ptr(dir).to_string_lossy();
        let cfg = Qwen4Config::load(Path::new(dir_str.as_ref()));
        let opts = &*options;
        QUIET = opts.quiet != 0;
        MAX_CTX = if opts.ctx > 0 {
            opts.ctx.min(cfg.max_position_embeddings)
        } else {
            Q4_DEFAULT_CTX.min(cfg.max_position_embeddings)
        };
        ACTIVE_DRAFTS = if opts.draft > 0 && cfg.mtp_layers >= 1 {
            opts.draft.min(Q4_MAX_DRAFTS as c_int) as usize
        } else {
            0
        };
        FP8_KV = opts.family.qwen4.fp8_kv != 0;

        let account = (*work_slot).account;
        memory_slot_init(
            &raw mut STATE_SLOT,
            account,
            MemoryKind::State,
            ptr::null_mut(),
            c"qwen4 states".as_ptr(),
            None,
            ptr::null_mut(),
        );
        memory_slot_set_role(&raw mut STATE_SLOT, MemoryRole::State as c_int);

        let index_ptr = tensor_index_open(dir);
        TENSOR_INDEX = index_ptr;
        let index = &*index_ptr;

        let mut weights_box = BackboneWeights::new_boxed();
        let wb: *mut BackboneWeights = &raw mut *weights_box;
        let wg = weight_group_new(gpu, account, c"qwen4 backbone".as_ptr());
        TEXT_WEIGHTS_RAW = wg;

        add_dense(
            wg,
            index,
            &raw mut (*wb).embed_tokens,
            "model.language_model.embed_tokens.weight",
        );
        add_dense(wg, index, &raw mut (*wb).lm_head, "lm_head.weight");
        add_hc(
            wg,
            index,
            &raw mut (*wb).final_mixer,
            "model.language_model.hyper_connection_mixer",
            false,
        );
        let rope_param = InvFreqParam {
            theta: cfg.rope_theta,
        };
        weight_group_add_generated(
            wg,
            &raw mut (*wb).inv_freq,
            Q4_ROPE_HALF * size_of::<f32>(),
            fill_inv_freq,
            (&raw const rope_param).cast::<c_void>(),
            size_of::<InvFreqParam>(),
        );

        let ple_p = "model.language_model.layers.1.ple";
        add_dense(
            wg,
            index,
            &raw mut (*wb).ple.key_proj,
            &format!("{ple_p}.key_proj.weight"),
        );
        add_dense(
            wg,
            index,
            &raw mut (*wb).ple.value_proj,
            &format!("{ple_p}.value_proj.weight"),
        );
        add_dense(
            wg,
            index,
            &raw mut (*wb).ple.norm_key,
            &format!("{ple_p}.norm_key.weight"),
        );
        add_dense(
            wg,
            index,
            &raw mut (*wb).ple.norm_query,
            &format!("{ple_p}.norm_query.weight"),
        );
        add_dense(
            wg,
            index,
            &raw mut (*wb).ple.norm_conv,
            &format!("{ple_p}.norm_conv.weight"),
        );
        add_dense(
            wg,
            index,
            &raw mut (*wb).ple.conv1d,
            &format!("{ple_p}.conv1d.weight"),
        );

        let mut spans = vec![FileSpan::default(); TOTAL_BACKBONE_EXPERTS * Q4_EXPERT_MATRICES]
            .into_boxed_slice();
        let mut locs = vec![ExpertLoc::default(); TOTAL_BACKBONE_EXPERTS].into_boxed_slice();
        let mut scale_tensors = Vec::with_capacity(TOTAL_BACKBONE_EXPERTS * Q4_EXPERT_MATRICES);

        for l in 0..Q4_LAYERS {
            let lp = format!("model.language_model.layers.{l}");
            let lw = &raw mut (*wb).layers[l];
            add_hc(
                wg,
                index,
                &raw mut (*lw).attn_hc,
                &format!("{lp}.attn_hyper_connection"),
                true,
            );
            add_hc(
                wg,
                index,
                &raw mut (*lw).mlp_hc,
                &format!("{lp}.mlp_hyper_connection"),
                true,
            );

            if cfg.is_qsa[l] {
                let qi = usize::from(cfg.qsa_idx[l]);
                let qw = &raw mut (*wb).qsa[qi];
                let ap = format!("{lp}.self_attn");
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).q_proj,
                    &format!("{ap}.q_proj.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).k_proj,
                    &format!("{ap}.k_proj.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).v_proj,
                    &format!("{ap}.v_proj.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).o_proj,
                    &format!("{ap}.o_proj.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).q_norm,
                    &format!("{ap}.q_norm.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).k_norm,
                    &format!("{ap}.k_norm.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).index_qk_proj,
                    &format!("{ap}.indexer.index_qk_proj.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).index_q_norm,
                    &format!("{ap}.indexer.q_layernorm.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*qw).index_k_norm,
                    &format!("{ap}.indexer.k_layernorm.weight"),
                );
            } else {
                let gi = usize::from(cfg.gdn_idx[l]);
                let gw = &raw mut (*wb).gdn[gi];
                let ap = format!("{lp}.linear_attn");
                add_dense(
                    wg,
                    index,
                    &raw mut (*gw).in_proj_qkv,
                    &format!("{ap}.in_proj_qkv.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*gw).in_proj_z,
                    &format!("{ap}.in_proj_z.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*gw).in_proj_a,
                    &format!("{ap}.in_proj_a.weight"),
                );
                add_dense(
                    wg,
                    index,
                    &raw mut (*gw).in_proj_b,
                    &format!("{ap}.in_proj_b.weight"),
                );
                add_dense(wg, index, &raw mut (*gw).a_log, &format!("{ap}.A_log"));
                add_dense(wg, index, &raw mut (*gw).dt_bias, &format!("{ap}.dt_bias"));
                add_dense(
                    wg,
                    index,
                    &raw mut (*gw).conv1d,
                    &format!("{ap}.conv1d.weight"),
                );
                add_dense(wg, index, &raw mut (*gw).norm, &format!("{ap}.norm.weight"));
                add_dense(
                    wg,
                    index,
                    &raw mut (*gw).out_proj,
                    &format!("{ap}.out_proj.weight"),
                );
            }

            let mp = format!("{lp}.mlp");
            add_dense(
                wg,
                index,
                &raw mut (*lw).moe.gate,
                &format!("{mp}.gate.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*lw).moe.sh_gate_proj,
                &format!("{mp}.shared_expert.gate_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*lw).moe.sh_up_proj,
                &format!("{mp}.shared_expert.up_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*lw).moe.sh_down_proj,
                &format!("{mp}.shared_expert.down_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*lw).moe.sh_gate,
                &format!("{mp}.shared_expert_gate.weight"),
            );

            for e in 0..Q4_EXPERTS {
                let ep = format!("{mp}.experts.{e}");
                let tg = index.get(format!("{ep}.gate_proj.weight").as_bytes());
                let tu = index.get(format!("{ep}.up_proj.weight").as_bytes());
                let td = index.get(format!("{ep}.down_proj.weight").as_bytes());
                let sg = index.get(format!("{ep}.gate_proj.weight_scale_inv").as_bytes());
                let su = index.get(format!("{ep}.up_proj.weight_scale_inv").as_bytes());
                let sd = index.get(format!("{ep}.down_proj.weight_scale_inv").as_bytes());
                for (label, st) in [("gate", sg), ("up", su), ("down", sd)] {
                    if st.size != Q4_EXPERT_SCALE_BYTES as u64 {
                        die_msg(&format!(
                            "qwen4 layer {l} expert {e} {label} scale size {}, expected {Q4_EXPERT_SCALE_BYTES}",
                            st.size
                        ));
                    }
                }
                scale_tensors.extend_from_slice(&[sg, su, sd]);

                let (merged, loc) = build_merged_expert_spans([tg, tu, td]);
                let flat = l * Q4_EXPERTS + e;
                locs[flat] = loc;
                spans[flat * Q4_EXPERT_MATRICES..(flat + 1) * Q4_EXPERT_MATRICES]
                    .copy_from_slice(&merged);
            }
        }

        let scale_box = scale_tensors.into_boxed_slice();
        let scale_param = ScaleFillParam {
            tensors: scale_box.as_ptr(),
            count: scale_box.len(),
            elem_bytes: Q4_EXPERT_SCALE_BYTES,
        };
        weight_group_add_generated(
            wg,
            &raw mut (*wb).expert_scales,
            scale_box.len() * Q4_EXPERT_SCALE_BYTES,
            fill_expert_scales,
            (&raw const scale_param).cast::<c_void>(),
            size_of::<ScaleFillParam>(),
        );

        let mut mtp_w_box: Option<Box<[Tensor]>> = None;
        let mut mtp_s_box: Option<Box<[Tensor]>> = None;
        if ACTIVE_DRAFTS > 0 {
            let mw = &raw mut (*wb).mtp;
            add_dense(
                wg,
                index,
                &raw mut (*mw).pre_fc_norm_emb,
                "mtp.pre_fc_norm_embedding.weight",
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).pre_fc_norm_hid,
                "mtp.pre_fc_norm_hidden.weight",
            );
            add_dense(wg, index, &raw mut (*mw).fc_emb, "mtp.fc_embedding.weight");
            add_dense(wg, index, &raw mut (*mw).fc_hid, "mtp.fc_hidden.weight");
            add_hc(
                wg,
                index,
                &raw mut (*mw).final_mixer,
                "mtp.hyper_connection_mixer",
                false,
            );
            add_hc(
                wg,
                index,
                &raw mut (*mw).attn_hc,
                "mtp.layers.0.attn_hyper_connection",
                true,
            );
            add_hc(
                wg,
                index,
                &raw mut (*mw).mlp_hc,
                "mtp.layers.0.mlp_hyper_connection",
                true,
            );
            let ap = "mtp.layers.0.self_attn";
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.q_proj,
                &format!("{ap}.q_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.k_proj,
                &format!("{ap}.k_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.v_proj,
                &format!("{ap}.v_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.o_proj,
                &format!("{ap}.o_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.q_norm,
                &format!("{ap}.q_norm.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.k_norm,
                &format!("{ap}.k_norm.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.index_qk_proj,
                &format!("{ap}.indexer.index_qk_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.index_q_norm,
                &format!("{ap}.indexer.q_layernorm.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).qsa.index_k_norm,
                &format!("{ap}.indexer.k_layernorm.weight"),
            );
            let mp = "mtp.layers.0.mlp";
            add_dense(
                wg,
                index,
                &raw mut (*mw).moe.gate,
                &format!("{mp}.gate.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).moe.sh_gate_proj,
                &format!("{mp}.shared_expert.gate_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).moe.sh_up_proj,
                &format!("{mp}.shared_expert.up_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).moe.sh_down_proj,
                &format!("{mp}.shared_expert.down_proj.weight"),
            );
            add_dense(
                wg,
                index,
                &raw mut (*mw).moe.sh_gate,
                &format!("{mp}.shared_expert_gate.weight"),
            );
            let mut mw_list = Vec::with_capacity(Q4_EXPERTS * Q4_EXPERT_MATRICES);
            let mut ms_list = Vec::with_capacity(Q4_EXPERTS * Q4_EXPERT_MATRICES);
            for e in 0..Q4_EXPERTS {
                let ep = format!("{mp}.experts.{e}");
                let tg = index.get(format!("{ep}.gate_proj.weight").as_bytes());
                let tu = index.get(format!("{ep}.up_proj.weight").as_bytes());
                let td = index.get(format!("{ep}.down_proj.weight").as_bytes());
                let sg = index.get(format!("{ep}.gate_proj.weight_scale_inv").as_bytes());
                let su = index.get(format!("{ep}.up_proj.weight_scale_inv").as_bytes());
                let sd = index.get(format!("{ep}.down_proj.weight_scale_inv").as_bytes());
                mw_list.extend_from_slice(&[tg, tu, td]);
                ms_list.extend_from_slice(&[sg, su, sd]);
            }
            let mwb = mw_list.into_boxed_slice();
            let msb = ms_list.into_boxed_slice();
            let mwp = ScaleFillParam {
                tensors: mwb.as_ptr(),
                count: mwb.len(),
                elem_bytes: Q4_EXPERT_WEIGHT_BYTES,
            };
            let msp = ScaleFillParam {
                tensors: msb.as_ptr(),
                count: msb.len(),
                elem_bytes: Q4_EXPERT_SCALE_BYTES,
            };
            weight_group_add_generated(
                wg,
                &raw mut (*mw).expert_weights,
                mwb.len() * Q4_EXPERT_WEIGHT_BYTES,
                fill_expert_scales,
                (&raw const mwp).cast::<c_void>(),
                size_of::<ScaleFillParam>(),
            );
            weight_group_add_generated(
                wg,
                &raw mut (*mw).expert_scales,
                msb.len() * Q4_EXPERT_SCALE_BYTES,
                fill_expert_scales,
                (&raw const msp).cast::<c_void>(),
                size_of::<ScaleFillParam>(),
            );
            mtp_w_box = Some(mwb);
            mtp_s_box = Some(msb);
        }

        let layout = ExpertLayout {
            layers: Q4_LAYERS as c_int,
            scored_layers: Q4_LAYERS as c_int,
            experts: Q4_EXPERTS as c_int,
            chosen: Q4_TOPK as c_int,
            stage_experts: 0,
            parts: Q4_EXPERT_MATRICES as c_int,
            span: spans.as_ptr(),
            spans: (&raw const EXPERT_SPAN_COUNTS).cast::<c_int>(),
            extra: 0,
            transform: None,
            context: ptr::null_mut(),
        };
        let store_raw = expert_store_new(gpu, &raw const layout);
        expert_store_set_backbone(store_raw, weight_group_slot(wg));
        let unstarted = ExpertStoreHandle::from_unstarted_raw(store_raw)
            .unwrap_or_else(|| die_msg("qwen4: freshly created expert store was already started"));
        let store_cell = ExpertStoreCell::new(unstarted);

        let owned_wg = OwnedWeightGroup::from_raw(NonNull::new_unchecked(wg));
        let ple_meta = PleMetadata::load(index, cfg.eos_token_id);
        let backbone_dep = BackboneSlotRef::new(weight_group_slot(wg))
            .unwrap_or_else(|| die_msg("qwen4: backbone weight slot is null"));
        let ple_cache = PleCache::new(ple_meta, account, backbone_dep);

        WEIGHTS = Some(weights_box);
        SCALE_TENSORS = Some(scale_box);
        MTP_WEIGHT_TENSORS = mtp_w_box;
        MTP_SCALE_TENSORS = mtp_s_box;
        EXPERT_SPANS = Some(spans);
        EXPERT_LOCS = Some(locs);
        if cfg.has_vision {
            qwen4_vision_init(gpu, WORK_SLOT, index_ptr, wg);
        }
        TEXT_WEIGHTS_HANDLE = Some(owned_wg.into_handle());
        EXPERT_STORE_RAW = store_raw;
        EXPERT_STORE_CELL = Some(store_cell);
        PLE_CACHE = Some(ple_cache);
        CONFIG = Some(cfg);
        INITIALIZED = true;
    }
}

/// Transfers ownership of static `backbone` and `store` handles into `Qwen4Model`.
pub(super) fn take_handles() -> Option<(
    WeightGroupHandle<OwnedWeightGroup>,
    ExpertStoreCell<ExpertStoreHandle>,
)> {
    // SAFETY: Accessed exclusively on the engine thread.
    unsafe {
        let b = ptr::replace(&raw mut TEXT_WEIGHTS_HANDLE, None)?;
        let s = ptr::replace(&raw mut EXPERT_STORE_CELL, None)?;
        Some((b, s))
    }
}

/// Restores `backbone` and `store` handles into static storage when `Qwen4Model` drops.
pub(super) fn restore_handles(
    backbone: Option<WeightGroupHandle<OwnedWeightGroup>>,
    store: Option<ExpertStoreCell<ExpertStoreHandle>>,
) {
    // SAFETY: Accessed exclusively on the engine thread.
    unsafe {
        if let Some(b) = backbone {
            let _ = ptr::replace(&raw mut TEXT_WEIGHTS_HANDLE, Some(b));
        }
        if let Some(s) = store {
            let _ = ptr::replace(&raw mut EXPERT_STORE_CELL, Some(s));
        }
    }
}

/// Allocates the 40 fixed per-layer GPU `Q4ExpertAddr[256]` lookup tables once before store start.
pub(super) unsafe fn allocate_expert_tables() {
    // SAFETY: `GPU` and `WORK_SLOT` are live once metadata is initialized.
    unsafe {
        let bytes = Q4_EXPERTS * size_of::<Q4ExpertAddr>();
        let base = (&raw mut LAYER_ADDR_BUFS).cast::<Buf>();
        for l in 0..Q4_LAYERS {
            let buf = base.add(l);
            if (*buf).obj.is_null() {
                *buf = gpu_alloc(GPU, WORK_SLOT, bytes);
                ptr::write_bytes((*buf).ptr, 0, bytes);
            }
        }
        if ACTIVE_DRAFTS > 0 {
            if MTP_ADDR_BUF.obj.is_null() {
                MTP_ADDR_BUF = gpu_alloc(GPU, WORK_SLOT, bytes);
                ptr::write_bytes(MTP_ADDR_BUF.ptr, 0, bytes);
            }
            if MTP_TMP_TK.obj.is_null() {
                MTP_TMP_TK = gpu_alloc(GPU, WORK_SLOT, IDX_TAIL_K_LAYER_BYTES);
                ptr::write_bytes(MTP_TMP_TK.ptr, 0, IDX_TAIL_K_LAYER_BYTES);
                gpu_set_resident(&raw const MTP_TMP_TK, 1);
            }
            if MTP_TMP_TP.obj.is_null() {
                MTP_TMP_TP = gpu_alloc(GPU, WORK_SLOT, IDX_TAIL_POS_LAYER_BYTES);
                ptr::write_bytes(MTP_TMP_TP.ptr, 0, IDX_TAIL_POS_LAYER_BYTES);
                gpu_set_resident(&raw const MTP_TMP_TP, 1);
            }
            gpu_commit_residency(GPU);
        }
    }
}

/// Builds a `Q4ExpertAddr` for `(layer, expert)` from its resident `ExpertStore` buffer and offsets.
#[inline]
unsafe fn build_expert_addr(
    layer: usize,
    expert: usize,
    buf: *const Buf,
    at: &[u32; Q4_EXPERT_MATRICES],
) -> Q4ExpertAddr {
    // SAFETY: `WEIGHTS` and `EXPERT_LOCS` are immutable after `init_model_metadata`.
    unsafe {
        let wb = static_ref(&raw const WEIGHTS)
            .as_ref()
            .expect("weights loaded");
        let locs = static_ref(&raw const EXPERT_LOCS)
            .as_ref()
            .expect("expert locs loaded");
        let flat = layer * Q4_EXPERTS + expert;
        let loc = locs[flat];
        let base = buf_addr(&*buf);
        let w_at = |m: usize| -> u64 {
            let p = loc.mat[m];
            base + u64::from(at[usize::from(p.span_idx)]) + u64::from(p.sub_off)
        };
        let s_base = buf_addr(&wb.expert_scales)
            + ((flat * Q4_EXPERT_MATRICES * Q4_EXPERT_SCALE_BYTES) as u64);
        Q4ExpertAddr {
            w_gate: w_at(0),
            s_gate: s_base,
            w_up: w_at(1),
            s_up: s_base + (Q4_EXPERT_SCALE_BYTES as u64),
            w_down: w_at(2),
            s_down: s_base + ((2 * Q4_EXPERT_SCALE_BYTES) as u64),
        }
    }
}

/// Populates `LAYER_ADDR_BUFS[0..40]` when every routed expert is resident and mapped,
/// recording the store's eviction generation so any later eviction invalidates the fast path.
unsafe fn populate_all_resident_tables(store: *mut ExpertStore) -> bool {
    // SAFETY: Executed on the engine thread after backbone load and `ExpertStore` start.
    unsafe {
        if store.is_null() {
            ALL_RESIDENT = false;
            return false;
        }
        let gen_before = expert_store_eviction_generation(store);
        let need = TOTAL_BACKBONE_EXPERTS as c_int;
        let mut missing = 0 as c_int;
        let mut all_ok = expert_store_slot_count(store) == need
            && expert_store_mapped_count(store) == need
            && expert_store_bytes_without_slot(store, &raw mut missing) == 0
            && missing == 0;
        if all_ok {
            let mut any_fresh = false;
            let base = (&raw mut LAYER_ADDR_BUFS).cast::<Buf>();
            for l in 0..Q4_LAYERS {
                let dst = core::slice::from_raw_parts_mut(
                    (*base.add(l)).ptr.cast::<Q4ExpertAddr>(),
                    Q4_EXPERTS,
                );
                for (e, slot) in dst.iter_mut().enumerate() {
                    let mut at = [0u32; Q4_EXPERT_MATRICES];
                    let mut fresh = 0 as c_int;
                    let bp = expert_store_get_buffer(
                        store,
                        l as c_int,
                        e as c_int,
                        at.as_mut_ptr(),
                        &raw mut fresh,
                    );
                    if bp.is_null() {
                        all_ok = false;
                        break;
                    }
                    if fresh != 0 {
                        any_fresh = true;
                    }
                    *slot = build_expert_addr(l, e, bp, &at);
                }
                if !all_ok {
                    break;
                }
            }
            if any_fresh {
                gpu_commit_residency(GPU);
            }
        }
        let gen_after = expert_store_eviction_generation(store);
        ALL_RESIDENT = all_ok && gen_after == gen_before;
        ALL_RESIDENT_GEN = gen_after;
        ALL_RESIDENT
    }
}

/// Refreshes MTP address tables, keeps PLE streaming from SSD, and updates required-memory counters.
pub(super) unsafe fn refresh_after_load(all_resident_hint: bool) {
    // SAFETY: Executed on the engine thread after backbone load and `ExpertStore` start.
    unsafe {
        let store = EXPERT_STORE_RAW;
        let all_ok = if all_resident_hint {
            populate_all_resident_tables(store)
        } else {
            ALL_RESIDENT = false;
            ALL_RESIDENT_GEN = expert_store_eviction_generation(store);
            false
        };

        if ACTIVE_DRAFTS > 0 && !MTP_ADDR_BUF.obj.is_null() {
            let wb = static_ref(&raw const WEIGHTS)
                .as_ref()
                .expect("weights loaded");
            let w_base = buf_addr(&wb.mtp.expert_weights);
            let s_base = buf_addr(&wb.mtp.expert_scales);
            let dst = core::slice::from_raw_parts_mut(
                MTP_ADDR_BUF.ptr.cast::<Q4ExpertAddr>(),
                Q4_EXPERTS,
            );
            for (e, slot) in dst.iter_mut().enumerate() {
                let wb_e = w_base + ((e * Q4_EXPERT_MATRICES * Q4_EXPERT_WEIGHT_BYTES) as u64);
                let sb_e = s_base + ((e * Q4_EXPERT_MATRICES * Q4_EXPERT_SCALE_BYTES) as u64);
                *slot = Q4ExpertAddr {
                    w_gate: wb_e,
                    s_gate: sb_e,
                    w_up: wb_e + (Q4_EXPERT_WEIGHT_BYTES as u64),
                    s_up: sb_e + (Q4_EXPERT_SCALE_BYTES as u64),
                    w_down: wb_e + ((2 * Q4_EXPERT_WEIGHT_BYTES) as u64),
                    s_down: sb_e + ((2 * Q4_EXPERT_SCALE_BYTES) as u64),
                };
            }
        }

        // Stream 2 KiB/token PLE rows on demand from SSD (matching DeepSeek Engram)
        // instead of preloading 19.08 GiB of PLE shards into host RAM on load.
        if let Some(ple) = static_ref(&raw const PLE_CACHE).as_ref() {
            ple.evict_all();
            if !QUIET {
                let mode = if all_ok { "all-resident" } else { "streaming" };
                eprintln!(
                    "qwen4: experts {mode} ({} / {} slots), PLE streaming from SSD (0 / {} shards cached)",
                    expert_store_slot_count(store),
                    TOTAL_BACKBONE_EXPERTS,
                    ple.meta.shards.len(),
                );
            }
        }

        let fixed = (*WORK_SLOT)
            .payload
            .saturating_sub(work_resizable_bytes(&raw const WORK));
        REQUIRED_BYTES = weight_group_required_bytes(TEXT_WEIGHTS_RAW)
            + fixed
            + estimate_work_bytes_pub(Q4_MAX_BATCH_ROWS)
            + expert_store_minimum_bytes(store, Q4_LAYERS as c_int);
    }
}

/// Returns whether an `ALL_RESIDENT` snapshot remains valid at `current_gen`.
#[inline]
const fn all_resident_generation_valid(
    all_resident: bool,
    recorded_gen: u64,
    current_gen: u64,
) -> bool {
    all_resident && recorded_gen == current_gen
}

/// Returns whether all 40 × 256 routed experts remain resident and mapped for zero-sync GPU decode.
#[inline]
unsafe fn can_run_all_resident() -> bool {
    // SAFETY: Reads static flags and store metrics on the engine thread.
    unsafe {
        if EXPERT_STORE_RAW.is_null() {
            return false;
        }
        let current_gen = expert_store_eviction_generation(EXPERT_STORE_RAW);
        if ALL_RESIDENT
            && !all_resident_generation_valid(ALL_RESIDENT, ALL_RESIDENT_GEN, current_gen)
        {
            ALL_RESIDENT = false;
        }
        let need = TOTAL_BACKBONE_EXPERTS as c_int;
        let mut missing = 0 as c_int;
        let full = expert_store_slot_count(EXPERT_STORE_RAW) == need
            && expert_store_mapped_count(EXPERT_STORE_RAW) == need
            && expert_store_bytes_without_slot(EXPERT_STORE_RAW, &raw mut missing) == 0
            && missing == 0;
        if !full {
            ALL_RESIDENT = false;
            return false;
        }
        if !ALL_RESIDENT {
            return populate_all_resident_tables(EXPERT_STORE_RAW);
        }
        true
    }
}

/// Returns rounded GPU page bytes for `bytes`.
#[inline]
fn round_gpu(bytes: usize) -> u64 {
    // SAFETY: `gpu_round_up_to_pages` is a pure rounding query.
    unsafe { gpu_round_up_to_pages(bytes.max(16)) as u64 }
}

/// Estimates total resizable workspace GPU bytes needed for `rows` tokens.
pub(super) fn estimate_work_bytes_pub(rows: usize) -> u64 {
    let r = rows.max(1);
    let pairs = r * Q4_TOPK;
    let f = size_of::<f32>();
    let bf = size_of::<u16>();
    let mut sum = 0u64;
    sum += round_gpu(r * size_of::<i32>()); // ids
    sum += round_gpu(r * size_of::<i32>()); // positions
    sum += round_gpu(r * MROPE_STRIDE * size_of::<i32>()); // mrope_pos
    sum += round_gpu(Q4_MAX_VERIFY * size_of::<u64>()); // seq_ptrs
    sum += round_gpu(Q4_MAX_VERIFY * size_of::<u64>()); // seq_ptrs2
    sum += round_gpu(r * Q4_HC_HIDDEN * f) * 2; // h, h_norm
    sum += round_gpu(r * Q4_HC_RANK * f); // hc_down
    if r > Q4_MAX_VERIFY {
        sum += round_gpu(r * Q4_HC_HIDDEN * f); // hc_up
    }
    sum += round_gpu(r * Q4_HC * f); // hc_inj
    sum += round_gpu(r * Q4_HIDDEN * f) * 2; // mixed, block_out
    sum += round_gpu(r * Q4_HIDDEN); // ple_codes
    sum += round_gpu(r * Q4_HIDDEN * f); // ple_emb
    sum += round_gpu(r * Q4_HC_HIDDEN * f) * 2; // ple_a, ple_b
    sum += round_gpu(r * Q4_HIDDEN * f); // ple_v
    sum += round_gpu(r * Q4_GDN_CONV_DIM * f) * 2; // qkv_raw, qkv_conv
    sum += round_gpu(r * Q4_GDN_V_DIM * f) * 2; // z_or_attn, gdn_out
    sum += round_gpu(r * Q4_GDN_VH * f) * 2; // gdn_a, gdn_b
    if r > Q4_GDN_SEQ_MAX_ROWS {
        let chunks = r.div_ceil(Q4_GDN_CHUNK);
        sum += round_gpu(chunks * Q4_GDN_VH * Q4_GDN_CHUNK * Q4_GDN_HD * f) * 4;
        sum += round_gpu(chunks * Q4_GDN_VH * Q4_GDN_CHUNK * Q4_GDN_CHUNK * f);
        sum += round_gpu(chunks * Q4_GDN_VH * f);
    }
    sum += round_gpu(r * Q4_ATTN_KV_DIM * f) * 2; // k_raw, v_raw
    sum += round_gpu(r * Q4_IDX_QK_DIM * f); // iqk_raw
    sum += round_gpu(r * Q4_ATTN_Q_DIM * bf) * 2; // q_bf, g_bf
    sum += round_gpu(r * Q4_IDX_QH * Q4_IDX_HD * bf); // iq_bf
    sum += round_gpu(r * Q4_IDX_BUDGET_GROUPS * size_of::<i32>()); // idx_sel
    let dec_r = r.min(Q4_MAX_VERIFY);
    sum += round_gpu(dec_r * Q4_MAX_ATTN_PARTS * Q4_ATTN_QH * Q4_ATTN_HD * f); // attn_part_o
    sum += round_gpu(dec_r * Q4_MAX_ATTN_PARTS * Q4_ATTN_QH * 2 * f); // attn_part_ml
    sum += round_gpu(r * Q4_EXPERTS * f); // route_logits
    let route_id_count = pairs.max(Q4_LAYERS * Q4_MAX_VERIFY * Q4_TOPK);
    sum += round_gpu(route_id_count * size_of::<u32>()); // route_ids
    sum += round_gpu(pairs * f); // route_wts
    sum += round_gpu(r * Q4_SHARED_INTER * f) * 2; // sh_g, sh_u
    sum += round_gpu(r * f); // sh_gate
    sum += round_gpu(r * Q4_HIDDEN * f); // sh_out
    sum += round_gpu(pairs * Q4_MOE_INTER * bf); // moe_inter
    sum += round_gpu(Q4_EXPERTS * size_of::<Q4ExpertAddr>()); // stream_addrs
    if r >= MOE_MM_MIN_ROWS {
        sum += round_gpu(pairs * size_of::<u32>()) * 2; // ptok, tok_pairs
        sum += round_gpu(pairs * f); // pw
        sum += round_gpu((pairs + Q4_EXPERTS) * size_of::<Q4MoeTile>()); // tiles
        sum += round_gpu(pairs * Q4_HIDDEN * f); // pair_out
    }
    sum += round_gpu(r.min(Q4_MAX_VERIFY) * LOGITS_BYTES); // logits
    sum
}

/// Returns total allocated GPU bytes currently held in resizable buffers of `w`.
unsafe fn work_resizable_bytes(w: *const Q4Work) -> u64 {
    // SAFETY: Caller passes a valid `Q4Work` pointer.
    unsafe {
        let w = &*w;
        let all = [
            &w.ids,
            &w.positions,
            &w.mrope_pos,
            &w.seq_ptrs,
            &w.seq_ptrs2,
            &w.h,
            &w.h_norm,
            &w.hc_down,
            &w.hc_up,
            &w.hc_inj,
            &w.mixed,
            &w.block_out,
            &w.ple_codes,
            &w.ple_emb,
            &w.ple_a,
            &w.ple_b,
            &w.ple_v,
            &w.qkv_raw,
            &w.qkv_conv,
            &w.z_or_attn,
            &w.gdn_out,
            &w.gdn_a,
            &w.gdn_b,
            &w.gdn_q_dec,
            &w.gdn_k_dec,
            &w.gdn_w,
            &w.gdn_u,
            &w.gdn_intra,
            &w.gdn_cdecay,
            &w.k_raw,
            &w.v_raw,
            &w.iqk_raw,
            &w.q_bf,
            &w.g_bf,
            &w.iq_bf,
            &w.idx_scores,
            &w.idx_sel,
            &w.attn_part_o,
            &w.attn_part_ml,
            &w.route_logits,
            &w.route_ids,
            &w.route_wts,
            &w.sh_g,
            &w.sh_u,
            &w.sh_gate,
            &w.sh_out,
            &w.moe_inter,
            &w.stream_addrs,
            &w.ptok,
            &w.pw,
            &w.tok_pairs,
            &w.tiles,
            &w.pair_out,
            &w.logits,
            &w.verify_gdn_qkv,
            &w.verify_gdn_a,
            &w.verify_gdn_b,
            &w.verify_ple_gn,
            &w.verify_idx_iqk,
            &w.verify_hidden,
            &w.verify_positions,
            &w.verify_mrope,
            &w.verify_dummy_h,
            &w.verify_ptrs,
        ];
        all.iter().map(|b| b.allocated as u64).sum()
    }
}

/// Frees every GPU buffer owned by `w` and resets its capacities to zero.
unsafe fn free_work(w: *mut Q4Work) {
    // SAFETY: Caller synced any GPU commands referencing `w`.
    unsafe {
        let bufs = [
            &raw mut (*w).ids,
            &raw mut (*w).positions,
            &raw mut (*w).mrope_pos,
            &raw mut (*w).seq_ptrs,
            &raw mut (*w).seq_ptrs2,
            &raw mut (*w).h,
            &raw mut (*w).h_norm,
            &raw mut (*w).hc_down,
            &raw mut (*w).hc_up,
            &raw mut (*w).hc_inj,
            &raw mut (*w).mixed,
            &raw mut (*w).block_out,
            &raw mut (*w).ple_codes,
            &raw mut (*w).ple_emb,
            &raw mut (*w).ple_a,
            &raw mut (*w).ple_b,
            &raw mut (*w).ple_v,
            &raw mut (*w).qkv_raw,
            &raw mut (*w).qkv_conv,
            &raw mut (*w).z_or_attn,
            &raw mut (*w).gdn_out,
            &raw mut (*w).gdn_a,
            &raw mut (*w).gdn_b,
            &raw mut (*w).gdn_q_dec,
            &raw mut (*w).gdn_k_dec,
            &raw mut (*w).gdn_w,
            &raw mut (*w).gdn_u,
            &raw mut (*w).gdn_intra,
            &raw mut (*w).gdn_cdecay,
            &raw mut (*w).k_raw,
            &raw mut (*w).v_raw,
            &raw mut (*w).iqk_raw,
            &raw mut (*w).q_bf,
            &raw mut (*w).g_bf,
            &raw mut (*w).iq_bf,
            &raw mut (*w).idx_scores,
            &raw mut (*w).idx_sel,
            &raw mut (*w).attn_part_o,
            &raw mut (*w).attn_part_ml,
            &raw mut (*w).route_logits,
            &raw mut (*w).route_ids,
            &raw mut (*w).route_wts,
            &raw mut (*w).sh_g,
            &raw mut (*w).sh_u,
            &raw mut (*w).sh_gate,
            &raw mut (*w).sh_out,
            &raw mut (*w).moe_inter,
            &raw mut (*w).stream_addrs,
            &raw mut (*w).ptok,
            &raw mut (*w).pw,
            &raw mut (*w).tok_pairs,
            &raw mut (*w).tiles,
            &raw mut (*w).pair_out,
            &raw mut (*w).logits,
            &raw mut (*w).verify_gdn_qkv,
            &raw mut (*w).verify_gdn_a,
            &raw mut (*w).verify_gdn_b,
            &raw mut (*w).verify_ple_gn,
            &raw mut (*w).verify_idx_iqk,
            &raw mut (*w).verify_hidden,
            &raw mut (*w).verify_positions,
            &raw mut (*w).verify_mrope,
            &raw mut (*w).verify_dummy_h,
            &raw mut (*w).verify_ptrs,
        ];
        for b in bufs {
            if !(*b).obj.is_null() {
                gpu_mark_to_free(b);
            }
        }
        *w = Q4Work::zeroed();
    }
}

/// Attempts to allocate `bytes` inside `WORK_SLOT`, updating `ok` to false on refusal.
unsafe fn try_alloc_work(bytes: usize, ok: &mut bool) -> Buf {
    if !*ok {
        return Buf::default();
    }
    // SAFETY: `GPU` and `WORK_SLOT` are live during execution.
    let b = unsafe { gpu_try_alloc_required(GPU, WORK_SLOT, bytes.max(16)) };
    if b.obj.is_null() {
        *ok = false;
    }
    b
}

/// Ensures `WORK` holds at least `rows` activation rows and `logits_rows` logit rows.
unsafe fn ensure_work(rows: usize, logits_rows: usize) -> bool {
    // SAFETY: Syncs prior commands before freeing/reallocating pass-local buffers.
    unsafe {
        let need_rows = rows.max(1);
        let need_logits = logits_rows.max(1);
        let need_chunks = if need_rows > Q4_GDN_SEQ_MAX_ROWS {
            need_rows.div_ceil(Q4_GDN_CHUNK)
        } else {
            0
        };
        if WORK.cap_rows >= need_rows
            && WORK.logits_rows >= need_logits
            && WORK.gdn_chunk_cap >= need_chunks
            && (need_rows <= Q4_MAX_VERIFY || !WORK.hc_up.obj.is_null())
            && (need_rows < MOE_MM_MIN_ROWS || !WORK.pair_out.obj.is_null())
        {
            return true;
        }
        model_sync();
        let cap = WORK.cap_rows.max(need_rows);
        let lcap = WORK.logits_rows.max(need_logits);
        free_work(&raw mut WORK);

        let pairs = cap * Q4_TOPK;
        let f = size_of::<f32>();
        let bf = size_of::<u16>();
        let mut ok = true;

        WORK.ids = try_alloc_work(cap * size_of::<i32>(), &mut ok);
        WORK.positions = try_alloc_work(cap * size_of::<i32>(), &mut ok);
        WORK.mrope_pos = try_alloc_work(cap * MROPE_STRIDE * size_of::<i32>(), &mut ok);
        WORK.seq_ptrs = try_alloc_work(Q4_MAX_VERIFY * size_of::<u64>(), &mut ok);
        WORK.seq_ptrs2 = try_alloc_work(Q4_MAX_VERIFY * size_of::<u64>(), &mut ok);
        WORK.h = try_alloc_work(cap * Q4_HC_HIDDEN * f, &mut ok);
        WORK.h_norm = try_alloc_work(cap * Q4_HC_HIDDEN * f, &mut ok);
        WORK.hc_down = try_alloc_work(cap * Q4_HC_RANK * f, &mut ok);
        if cap > Q4_MAX_VERIFY {
            WORK.hc_up = try_alloc_work(cap * Q4_HC_HIDDEN * f, &mut ok);
        }
        WORK.hc_inj = try_alloc_work(cap * Q4_HC * f, &mut ok);
        WORK.mixed = try_alloc_work(cap * Q4_HIDDEN * f, &mut ok);
        WORK.block_out = try_alloc_work(cap * Q4_HIDDEN * f, &mut ok);
        WORK.ple_codes = try_alloc_work(cap * Q4_HIDDEN, &mut ok);
        WORK.ple_emb = try_alloc_work(cap * Q4_HIDDEN * f, &mut ok);
        WORK.ple_a = try_alloc_work(cap * Q4_HC_HIDDEN * f, &mut ok);
        WORK.ple_b = try_alloc_work(cap * Q4_HC_HIDDEN * f, &mut ok);
        WORK.ple_v = try_alloc_work(cap * Q4_HIDDEN * f, &mut ok);
        WORK.qkv_raw = try_alloc_work(cap * Q4_GDN_CONV_DIM * f, &mut ok);
        WORK.qkv_conv = try_alloc_work(cap * Q4_GDN_CONV_DIM * f, &mut ok);
        WORK.z_or_attn = try_alloc_work(cap * Q4_GDN_V_DIM * f, &mut ok);
        WORK.gdn_out = try_alloc_work(cap * Q4_GDN_V_DIM * f, &mut ok);
        WORK.gdn_a = try_alloc_work(cap * Q4_GDN_VH * f, &mut ok);
        WORK.gdn_b = try_alloc_work(cap * Q4_GDN_VH * f, &mut ok);
        let chunks = if cap > Q4_GDN_SEQ_MAX_ROWS {
            cap.div_ceil(Q4_GDN_CHUNK)
        } else {
            0
        };
        if chunks > 0 {
            let hd_b = chunks * Q4_GDN_VH * Q4_GDN_CHUNK * Q4_GDN_HD * f;
            WORK.gdn_q_dec = try_alloc_work(hd_b, &mut ok);
            WORK.gdn_k_dec = try_alloc_work(hd_b, &mut ok);
            WORK.gdn_w = try_alloc_work(hd_b, &mut ok);
            WORK.gdn_u = try_alloc_work(hd_b, &mut ok);
            WORK.gdn_intra = try_alloc_work(
                chunks * Q4_GDN_VH * Q4_GDN_CHUNK * Q4_GDN_CHUNK * f,
                &mut ok,
            );
            WORK.gdn_cdecay = try_alloc_work(chunks * Q4_GDN_VH * f, &mut ok);
        }
        WORK.k_raw = try_alloc_work(cap * Q4_ATTN_KV_DIM * f, &mut ok);
        WORK.v_raw = try_alloc_work(cap * Q4_ATTN_KV_DIM * f, &mut ok);
        WORK.iqk_raw = try_alloc_work(cap * Q4_IDX_QK_DIM * f, &mut ok);
        WORK.q_bf = try_alloc_work(cap * Q4_ATTN_Q_DIM * bf, &mut ok);
        WORK.g_bf = try_alloc_work(cap * Q4_ATTN_Q_DIM * bf, &mut ok);
        WORK.iq_bf = try_alloc_work(cap * Q4_IDX_QH * Q4_IDX_HD * bf, &mut ok);
        WORK.idx_sel = try_alloc_work(cap * Q4_IDX_BUDGET_GROUPS * size_of::<i32>(), &mut ok);
        let dec_r = cap.min(Q4_MAX_VERIFY);
        WORK.attn_part_o = try_alloc_work(
            dec_r * Q4_MAX_ATTN_PARTS * Q4_ATTN_QH * Q4_ATTN_HD * f,
            &mut ok,
        );
        WORK.attn_part_ml = try_alloc_work(dec_r * Q4_MAX_ATTN_PARTS * Q4_ATTN_QH * 2 * f, &mut ok);
        WORK.route_logits = try_alloc_work(cap * Q4_EXPERTS * f, &mut ok);
        let route_id_count = pairs.max(Q4_LAYERS * Q4_MAX_VERIFY * Q4_TOPK);
        WORK.route_ids = try_alloc_work(route_id_count * size_of::<u32>(), &mut ok);
        WORK.route_wts = try_alloc_work(pairs * f, &mut ok);
        WORK.sh_g = try_alloc_work(cap * Q4_SHARED_INTER * f, &mut ok);
        WORK.sh_u = try_alloc_work(cap * Q4_SHARED_INTER * f, &mut ok);
        WORK.sh_gate = try_alloc_work(cap * f, &mut ok);
        WORK.sh_out = try_alloc_work(cap * Q4_HIDDEN * f, &mut ok);
        WORK.moe_inter = try_alloc_work(pairs * Q4_MOE_INTER * bf, &mut ok);
        WORK.stream_addrs = try_alloc_work(Q4_EXPERTS * size_of::<Q4ExpertAddr>(), &mut ok);
        if cap >= MOE_MM_MIN_ROWS {
            WORK.ptok = try_alloc_work(pairs * size_of::<u32>(), &mut ok);
            WORK.pw = try_alloc_work(pairs * f, &mut ok);
            WORK.tok_pairs = try_alloc_work(pairs * size_of::<u32>(), &mut ok);
            WORK.tiles = try_alloc_work((pairs + Q4_EXPERTS) * size_of::<Q4MoeTile>(), &mut ok);
            WORK.pair_out = try_alloc_work(pairs * Q4_HIDDEN * f, &mut ok);
        }
        WORK.logits = try_alloc_work(lcap * LOGITS_BYTES, &mut ok);

        if !ok {
            free_work(&raw mut WORK);
            return false;
        }
        WORK.cap_rows = cap;
        WORK.logits_rows = lcap;
        WORK.gdn_chunk_cap = chunks;
        true
    }
}

/// Ensures `WORK.idx_scores` holds at least `need_floats` entries when sparse indexing runs.
unsafe fn ensure_idx_scores(need_floats: usize) -> bool {
    // SAFETY: Syncs prior commands before replacing `idx_scores`.
    unsafe {
        if WORK.idx_score_cap >= need_floats {
            return true;
        }
        model_sync();
        if !WORK.idx_scores.obj.is_null() {
            gpu_mark_to_free(&raw mut WORK.idx_scores);
            WORK.idx_score_cap = 0;
        }
        let grow = need_floats.next_power_of_two().max(need_floats);
        let b = gpu_try_alloc_required(GPU, WORK_SLOT, grow * size_of::<f32>());
        if b.obj.is_null() {
            let exact = gpu_try_alloc_required(GPU, WORK_SLOT, need_floats * size_of::<f32>());
            if exact.obj.is_null() {
                return false;
            }
            WORK.idx_scores = exact;
            WORK.idx_score_cap = need_floats;
            return true;
        }
        WORK.idx_scores = b;
        WORK.idx_score_cap = grow;
        true
    }
}

/// Lazily allocates the 16.5 MiB speculative verify input stash inside `WORK`.
unsafe fn ensure_verify_stash() -> bool {
    // SAFETY: Syncs prior commands only if allocating for the first time.
    unsafe {
        if WORK.has_verify_stash != 0 {
            return true;
        }
        let f = size_of::<f32>();
        let mut ok = true;
        WORK.verify_gdn_qkv =
            try_alloc_work(Q4_GDN_LAYERS * Q4_MAX_VERIFY * Q4_GDN_CONV_DIM * f, &mut ok);
        WORK.verify_gdn_a = try_alloc_work(Q4_GDN_LAYERS * Q4_MAX_VERIFY * Q4_GDN_VH * f, &mut ok);
        WORK.verify_gdn_b = try_alloc_work(Q4_GDN_LAYERS * Q4_MAX_VERIFY * Q4_GDN_VH * f, &mut ok);
        WORK.verify_ple_gn = try_alloc_work(Q4_MAX_VERIFY * Q4_HC_HIDDEN * f, &mut ok);
        WORK.verify_idx_iqk =
            try_alloc_work(Q4_QSA_LAYERS * Q4_MAX_VERIFY * Q4_IDX_QK_DIM * f, &mut ok);
        WORK.verify_hidden = try_alloc_work(Q4_MAX_VERIFY * Q4_HC_HIDDEN * f, &mut ok);
        WORK.verify_positions = try_alloc_work(Q4_MAX_VERIFY * size_of::<i32>(), &mut ok);
        WORK.verify_mrope =
            try_alloc_work(Q4_MAX_VERIFY * MROPE_STRIDE * size_of::<i32>(), &mut ok);
        WORK.verify_dummy_h = try_alloc_work(Q4_MAX_VERIFY * Q4_HC_HIDDEN * f, &mut ok);
        WORK.verify_ptrs = try_alloc_work(
            (Q4_GDN_LAYERS + 3 * Q4_QSA_LAYERS + 1) * size_of::<u64>(),
            &mut ok,
        );
        if !ok {
            for b in [
                &raw mut WORK.verify_gdn_qkv,
                &raw mut WORK.verify_gdn_a,
                &raw mut WORK.verify_gdn_b,
                &raw mut WORK.verify_ple_gn,
                &raw mut WORK.verify_idx_iqk,
                &raw mut WORK.verify_hidden,
                &raw mut WORK.verify_positions,
                &raw mut WORK.verify_mrope,
                &raw mut WORK.verify_dummy_h,
                &raw mut WORK.verify_ptrs,
            ] {
                if !(*b).obj.is_null() {
                    gpu_free(b);
                }
            }
            return false;
        }
        WORK.has_verify_stash = 1;
        true
    }
}

/// Returns current pass workspace row capacity.
pub(super) fn work_cap_rows() -> usize {
    // SAFETY: Reads pass-local variable on the engine thread.
    unsafe { WORK.cap_rows }
}

/// Returns fixed non-resizable workspace bytes held in `WORK_SLOT`.
pub(super) fn work_fixed_bytes() -> u64 {
    // SAFETY: Reads `WORK_SLOT` and `WORK` on the engine thread.
    unsafe {
        if WORK_SLOT.is_null() {
            0
        } else {
            (*WORK_SLOT)
                .payload
                .saturating_sub(work_resizable_bytes(&raw const WORK))
        }
    }
}

/// Shrinks `WORK` back down to `rows` when oversized.
pub(super) fn shrink_work_to(rows: usize) {
    // SAFETY: Syncs prior GPU work before freeing oversized workspace.
    unsafe {
        if WORK.cap_rows > rows {
            model_sync();
            free_work(&raw mut WORK);
        }
    }
}

/// Returns fixed rolling GPU state bytes for a new sequence.
pub(super) fn state_rolling_bytes() -> usize {
    // SAFETY: Reads `ACTIVE_DRAFTS` on the engine thread.
    unsafe { rolling_gpu_bytes(ACTIVE_DRAFTS > 0) }
}

/// Returns currently active draft token count (`0` until MTP is enabled).
pub(super) fn active_draft_count() -> usize {
    // SAFETY: Reads `ACTIVE_DRAFTS` on the engine thread.
    unsafe { ACTIVE_DRAFTS }
}

/// Returns a current memory usage summary for `Qwen4Model::memory_summary`.
pub(super) fn memory_summary_now() -> ModelMemorySummary {
    // SAFETY: Queries live memory account and weight group on the engine thread.
    unsafe {
        let dense = if TEXT_WEIGHTS_RAW.is_null() {
            0
        } else {
            weight_group_resident_bytes(TEXT_WEIGHTS_RAW) + qwen4_vision_resident_bytes()
        };
        let experts = if EXPERT_STORE_RAW.is_null() {
            0
        } else {
            expert_store_bytes(EXPERT_STORE_RAW)
        };
        ModelMemorySummary {
            dense_bytes: ModelBytes::new(dense),
            required_bytes: ModelBytes::new(REQUIRED_BYTES),
            expert_cache_bytes: ModelBytes::new(experts),
        }
    }
}

/// Chooses the `split` factor (`1`, `2`, `4`, or `8`) for `mv_bf16` / `mvm_bf16`.
#[inline]
const fn choose_mv_split(n: u32, k: u32) -> u32 {
    let chunks = k / 8;
    if n <= 8 && chunks >= 256 {
        8
    } else if (n <= 64 && chunks >= 128) || (n <= 256 && chunks >= 256) {
        4
    } else if n <= 256 && chunks >= 64 {
        2
    } else {
        1
    }
}

/// Encodes one BF16 linear projection `y[m, n] = x[m, k] @ w[n, k]^T`.
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_linear(
    c: *mut GpuCommandBuffer,
    w: *const Buf,
    x: *const Buf,
    x_off: usize,
    y: *const Buf,
    y_off: usize,
    m: usize,
    n: usize,
    k: usize,
    round: bool,
) {
    let (m_u, n_u, k_u) = (m as u32, n as u32, k as u32);
    let r_u = u32::from(round);
    // SAFETY: Caller supplies valid open encoder and properly sized GPU buffers.
    unsafe {
        if m == 1 {
            let split = choose_mv_split(n_u, k_u);
            let rows_per_tg = (8 / split) * 4;
            let gx = n_u.div_ceil(rows_per_tg);
            let p = MvParam {
                n: n_u,
                k: k_u,
                group_rows: n_u,
                group_k: 0,
                round: r_u,
                split,
            };
            gpu_select_kernel(c, KERNELS.mv_bf16);
            gpu_bind_buffer(c, 0, w, 0);
            gpu_bind_buffer(c, 2, x, x_off);
            gpu_bind_buffer(c, 3, y, y_off);
            bind_val(c, 4, &p);
            gpu_run_kernel(c, gx, 1, 1, MV_THREADS, 1, 1);
        } else if m <= Q4_MAX_VERIFY || n < MM_TILE as usize {
            let split = choose_mv_split(n_u, k_u);
            let rows_per_tg = (8 / split) * 4;
            let gx = n_u.div_ceil(rows_per_tg);
            let mut r0 = 0usize;
            while r0 < m {
                let chunk = (m - r0).min(Q4_MAX_BATCH_ROWS);
                let p = MvmParam {
                    mv: MvParam {
                        n: n_u,
                        k: k_u,
                        group_rows: n_u,
                        group_k: 0,
                        round: r_u,
                        split,
                    },
                    m: chunk as u32,
                    lda: k_u,
                    ldy: n_u,
                };
                gpu_select_kernel(c, KERNELS.mvm_bf16);
                gpu_bind_buffer(c, 0, w, 0);
                gpu_bind_buffer(c, 2, x, x_off + r0 * k * size_of::<f32>());
                gpu_bind_buffer(c, 3, y, y_off + r0 * n * size_of::<f32>());
                bind_val(c, 4, &p);
                gpu_run_kernel(c, gx, 1, 1, MV_THREADS, 1, 1);
                r0 += chunk;
            }
        } else {
            let tiles_m = m_u.div_ceil(MM_TILE);
            let tiles_n = n_u.div_ceil(MM_TILE);
            let p = MmParam {
                m: m_u,
                n: n_u,
                k: k_u,
                round: r_u,
                lda: k_u,
                ldy: n_u,
            };
            gpu_select_kernel(c, KERNELS.mm_bf16);
            gpu_bind_buffer(c, 0, w, 0);
            gpu_bind_buffer(c, 2, x, x_off);
            gpu_bind_buffer(c, 3, y, y_off);
            bind_val(c, 4, &p);
            gpu_run_kernel(c, tiles_m * tiles_n, 1, 1, MM_THREADS, 1, 1);
        }
    }
}

/// Encodes two BF16 projections sharing input `x` (fused in chunks of `<= 8` for `m <= 16`).
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_linear_2(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    w0: *const Buf,
    y0: *const Buf,
    n0: usize,
    w1: *const Buf,
    y1: *const Buf,
    n1: usize,
    m: usize,
    k: usize,
    round: bool,
) {
    // SAFETY: Caller provides an open concurrent encoder and valid buffers.
    unsafe {
        if m <= Q4_MAX_VERIFY {
            let max_n = n0.max(n1) as u32;
            let k_u = k as u32;
            let split = choose_mv_split(max_n, k_u);
            let rows_per_tg = (8 / split) * 4;
            let gx = max_n.div_ceil(rows_per_tg);
            let descs = [
                FusedRowDesc {
                    rows: n0 as u32,
                    ldy: n0 as u32,
                },
                FusedRowDesc {
                    rows: n1 as u32,
                    ldy: n1 as u32,
                },
            ];
            let mv = MvParam {
                n: max_n,
                k: k_u,
                group_rows: max_n,
                group_k: 0,
                round: u32::from(round),
                split,
            };
            let mut r0 = 0usize;
            while r0 < m {
                let chunk = (m - r0).min(Q4_MAX_BATCH_ROWS);
                if chunk == 1 {
                    gpu_select_kernel(c, KERNELS.mv_bf16_2);
                    bind_val(c, 4, &mv);
                } else {
                    let p = MvmParam {
                        mv,
                        m: chunk as u32,
                        lda: k_u,
                        ldy: max_n,
                    };
                    gpu_select_kernel(c, KERNELS.mvm_bf16_2);
                    bind_val(c, 4, &p);
                }
                gpu_bind_buffer(c, 0, w0, 0);
                gpu_bind_buffer(c, 2, x, r0 * k * size_of::<f32>());
                gpu_bind_buffer(c, 3, y0, r0 * n0 * size_of::<f32>());
                gpu_bind_buffer(c, 5, w1, 0);
                gpu_bind_buffer(c, 7, y1, r0 * n1 * size_of::<f32>());
                bind_val(c, 11, &descs);
                gpu_run_kernel(c, gx, FUSED_TWO as u32, 1, MV_THREADS, 1, 1);
                r0 += chunk;
            }
        } else {
            dispatch_linear(c, w0, x, 0, y0, 0, m, n0, k, round);
            dispatch_linear(c, w1, x, 0, y1, 0, m, n1, k, round);
        }
    }
}

/// Encodes three BF16 projections sharing input `x` (fused in chunks of `<= 8` for `m <= 16`).
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_linear_3(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    w0: *const Buf,
    y0: *const Buf,
    n0: usize,
    w1: *const Buf,
    y1: *const Buf,
    n1: usize,
    w2: *const Buf,
    y2: *const Buf,
    n2: usize,
    m: usize,
    k: usize,
    round: bool,
) {
    // SAFETY: Caller provides an open concurrent encoder and valid buffers.
    unsafe {
        if m <= Q4_MAX_VERIFY {
            let max_n = n0.max(n1).max(n2) as u32;
            let k_u = k as u32;
            let split = choose_mv_split(max_n, k_u);
            let rows_per_tg = (8 / split) * 4;
            let gx = max_n.div_ceil(rows_per_tg);
            let descs = [
                FusedRowDesc {
                    rows: n0 as u32,
                    ldy: n0 as u32,
                },
                FusedRowDesc {
                    rows: n1 as u32,
                    ldy: n1 as u32,
                },
                FusedRowDesc {
                    rows: n2 as u32,
                    ldy: n2 as u32,
                },
            ];
            let mv = MvParam {
                n: max_n,
                k: k_u,
                group_rows: max_n,
                group_k: 0,
                round: u32::from(round),
                split,
            };
            let mut r0 = 0usize;
            while r0 < m {
                let chunk = (m - r0).min(Q4_MAX_BATCH_ROWS);
                if chunk == 1 {
                    gpu_select_kernel(c, KERNELS.mv_bf16_3);
                    bind_val(c, 4, &mv);
                } else {
                    let p = MvmParam {
                        mv,
                        m: chunk as u32,
                        lda: k_u,
                        ldy: max_n,
                    };
                    gpu_select_kernel(c, KERNELS.mvm_bf16_3);
                    bind_val(c, 4, &p);
                }
                gpu_bind_buffer(c, 0, w0, 0);
                gpu_bind_buffer(c, 2, x, r0 * k * size_of::<f32>());
                gpu_bind_buffer(c, 3, y0, r0 * n0 * size_of::<f32>());
                gpu_bind_buffer(c, 5, w1, 0);
                gpu_bind_buffer(c, 7, y1, r0 * n1 * size_of::<f32>());
                gpu_bind_buffer(c, 8, w2, 0);
                gpu_bind_buffer(c, 10, y2, r0 * n2 * size_of::<f32>());
                bind_val(c, 11, &descs);
                gpu_run_kernel(c, gx, FUSED_THREE as u32, 1, MV_THREADS, 1, 1);
                r0 += chunk;
            }
        } else {
            dispatch_linear(c, w0, x, 0, y0, 0, m, n0, k, round);
            dispatch_linear(c, w1, x, 0, y1, 0, m, n1, k, round);
            dispatch_linear(c, w2, x, 0, y2, 0, m, n2, k, round);
        }
    }
}

/// Encodes grouped zero-centered RMSNorm (`1 + w`) on `enc`.
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_rmsnorm(
    c: *mut GpuCommandBuffer,
    x: *const Buf,
    w: *const Buf,
    y: *const Buf,
    rows: usize,
    groups: usize,
    group_size: usize,
    eps: f32,
) {
    let p = Q4NormParam {
        rows: rows as u32,
        group_size: group_size as u32,
        groups: groups as u32,
        eps,
    };
    // SAFETY: Caller supplies an open command buffer and valid buffers.
    unsafe {
        gpu_select_kernel(c, KERNELS.rmsnorm_grouped);
        gpu_bind_buffer(c, 0, x, 0);
        gpu_bind_buffer(c, 1, w, 0);
        gpu_bind_buffer(c, 2, y, 0);
        bind_val(c, 3, &p);
        gpu_run_kernel(c, groups as u32, rows as u32, 1, ELEM_THREADS, 1, 1);
    }
}

/// Encodes one 4-stream hyper-connection input mix (`h -> h_norm -> mixed`, plus optional `hc_inj`).
unsafe fn encode_hc_mix(
    enc: &mut ConcurrentCommandEncoder<MetalConcurrentBackend>,
    hc: &HcWeights,
    m: usize,
    eps: f32,
    has_inject: bool,
) {
    // SAFETY: `WORK` buffers are allocated for at least `m` rows.
    unsafe {
        dispatch_rmsnorm(
            enc.cmd_ptr(),
            &raw const WORK.h,
            &raw const hc.hc_norm,
            &raw const WORK.h_norm,
            m,
            Q4_HC,
            Q4_HIDDEN,
            eps,
        );
        if has_inject {
            enc.parallel(|scope| {
                dispatch_linear_2(
                    scope.encoder_mut().raw_mut(),
                    &raw const WORK.h_norm,
                    &raw const hc.down,
                    &raw const WORK.hc_down,
                    Q4_HC_RANK,
                    &raw const hc.inject,
                    &raw const WORK.hc_inj,
                    Q4_HC,
                    m,
                    Q4_HC_HIDDEN,
                    true,
                );
            });
        } else {
            dispatch_linear(
                enc.cmd_ptr(),
                &raw const hc.down,
                &raw const WORK.h_norm,
                0,
                &raw const WORK.hc_down,
                0,
                m,
                Q4_HC_RANK,
                Q4_HC_HIDDEN,
                true,
            );
        }
        let sp = Q4HcScaleParam {
            rows: m as u32,
            rank: Q4_HC_RANK as u32,
            hc: Q4_HC as u32,
            has_inject: u32::from(has_inject),
        };
        let c = enc.cmd_ptr();
        gpu_select_kernel(c, KERNELS.hc_silu_scale);
        gpu_bind_buffer(c, 0, &raw const WORK.hc_down, 0);
        gpu_bind_buffer(c, 1, &raw const WORK.hc_inj, 0);
        bind_val(c, 2, &sp);
        gpu_run_kernel(
            c,
            (Q4_HC_RANK as u32).div_ceil(HC_SCALE_THREADS),
            m as u32,
            1,
            HC_SCALE_THREADS,
            1,
            1,
        );

        let mp = Q4HcMixParam {
            rows: m as u32,
            dim: Q4_HIDDEN as u32,
            hc: Q4_HC as u32,
        };
        if m <= Q4_MAX_VERIFY {
            let c = enc.cmd_ptr();
            gpu_select_kernel(c, KERNELS.hc_up_mix_mv);
            gpu_bind_buffer(c, 0, &raw const hc.up, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.hc_down, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.h_norm, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.mixed, 0);
            bind_val(c, 4, &mp);
            gpu_run_kernel(c, (Q4_HIDDEN / 32) as u32, m as u32, 1, ELEM_THREADS, 1, 1);
        } else {
            dispatch_linear(
                enc.cmd_ptr(),
                &raw const hc.up,
                &raw const WORK.hc_down,
                0,
                &raw const WORK.hc_up,
                0,
                m,
                Q4_HC_HIDDEN,
                Q4_HC_RANK,
                true,
            );
            let c = enc.cmd_ptr();
            gpu_select_kernel(c, KERNELS.hc_mix_mean);
            gpu_bind_buffer(c, 0, &raw const WORK.hc_up, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.h_norm, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.mixed, 0);
            bind_val(c, 3, &mp);
            gpu_run_kernel(
                c,
                (Q4_HIDDEN as u32).div_ceil(ELEM_THREADS),
                m as u32,
                1,
                ELEM_THREADS,
                1,
                1,
            );
        }
    }
}

/// Encodes 4-stream hyper-connection residual injection (`h += block_out * hc_inj`).
unsafe fn encode_hc_inject(enc: &mut ConcurrentCommandEncoder<MetalConcurrentBackend>, m: usize) {
    let mp = Q4HcMixParam {
        rows: m as u32,
        dim: Q4_HIDDEN as u32,
        hc: Q4_HC as u32,
    };
    // SAFETY: `WORK.h`, `WORK.block_out`, and `WORK.hc_inj` hold `m` rows.
    unsafe {
        let c = enc.cmd_ptr();
        gpu_select_kernel(c, KERNELS.hc_inject_add);
        gpu_bind_buffer(c, 0, &raw const WORK.h, 0);
        gpu_bind_buffer(c, 1, &raw const WORK.block_out, 0);
        gpu_bind_buffer(c, 2, &raw const WORK.hc_inj, 0);
        bind_val(c, 3, &mp);
        gpu_run_kernel(
            c,
            (Q4_HIDDEN as u32).div_ceil(ELEM_THREADS),
            m as u32,
            1,
            ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Gathers `m * 2048` FP8 PLE bytes into `WORK.ple_codes` and optionally advances `ple_ctx`.
unsafe fn gather_ple_codes(
    states: &[*mut Qwen4State],
    tokens: &[c_int],
    is_batch: bool,
    commit_ctx: bool,
) -> f32 {
    // SAFETY: `PLE_CACHE` and `WORK.ple_codes` are live and sized for `tokens.len()` rows.
    unsafe {
        let ple = static_ref(&raw const PLE_CACHE)
            .as_ref()
            .expect("ple cache loaded");
        let m = tokens.len();
        let mut rows = vec![0i64; m * Q4_PLE_HEADS];
        if is_batch {
            for i in 0..m {
                let s = states[i];
                let next_ctx = ple.meta.compute_ngram_ids(
                    (*s).ple_ctx,
                    &tokens[i..i + 1],
                    &mut rows[i * Q4_PLE_HEADS..(i + 1) * Q4_PLE_HEADS],
                );
                if commit_ctx {
                    (*s).ple_ctx = next_ctx;
                }
            }
        } else {
            let s = states[0];
            let next_ctx = ple.meta.compute_ngram_ids((*s).ple_ctx, tokens, &mut rows);
            if commit_ctx {
                (*s).ple_ctx = next_ctx;
            }
        }
        let dst = core::slice::from_raw_parts_mut(WORK.ple_codes.ptr, m * Q4_HIDDEN);
        ple.gather_rows(&rows, dst);
        ple.meta.weight_scale
    }
}

/// Chooses the split-K attention partition count for effective KV length `kv_len`.
#[inline]
fn choose_attn_parts(kv_len: usize, _m: usize) -> u32 {
    kv_len
        .div_ceil(ATTN_MIN_TOKENS_PER_PART)
        .clamp(1, Q4_MAX_ATTN_PARTS) as u32
}

/// Returns the borrowed media items registered for the active cooperative pass's prefill.
unsafe fn active_prefill_media() -> &'static [Media] {
    // SAFETY: Caller registered a valid array covering the current prefill duration.
    unsafe {
        if PREFILL_MEDIA.is_null() || PREFILL_MEDIA_COUNT <= 0 {
            &[]
        } else {
            core::slice::from_raw_parts(PREFILL_MEDIA, PREFILL_MEDIA_COUNT as usize)
        }
    }
}

/// Replaces a negative media span key at `abs_pos` with its positive PLE placeholder token ID.
fn resolve_ple_token(tok: c_int, abs_pos: c_int, media: &[Media]) -> c_int {
    if tok >= 0 {
        return tok;
    }
    for item in media {
        if item.start >= 0
            && item.ntokens > 0
            && abs_pos >= item.start
            && abs_pos < item.start + item.ntokens
        {
            return ple_placeholder_id(item);
        }
    }
    Q4_IMAGE_PAD_ID
}

/// Staged transient GPU buffers carrying BF16 visual embeddings and target row indices for one chunk.
struct StagedVision {
    /// Concatenated BF16 feature rows `[count, Q4_HIDDEN]`.
    rows: Buf,
    /// Target chunk-local row indices `[count]` (`u32`).
    dst: Buf,
    /// Number of staged visual rows.
    count: u32,
}

impl StagedVision {
    /// Releases transient GPU buffers once the command buffer referencing them has finished.
    unsafe fn free(&mut self) {
        // SAFETY: Caller synchronized the GPU before freeing `rows` and `dst`.
        unsafe {
            if !self.dst.obj.is_null() {
                gpu_free(&raw mut self.dst);
            }
            if !self.rows.obj.is_null() {
                gpu_free(&raw mut self.rows);
            }
            self.count = 0;
        }
    }
}

/// Collects and uploads encoded BF16 vision rows covering negative keys in `tokens`/`positions`.
///
/// Returns `Ok(None)` when the chunk contains no visual spans, or `Err(())` on GPU memory exhaustion.
unsafe fn stage_vision_scatter(
    tokens: &[c_int],
    positions: &[c_int],
    media: &[Media],
) -> Result<Option<StagedVision>, ()> {
    if media.is_empty() || !tokens.iter().any(|&t| t < 0) {
        return Ok(None);
    }
    let mut pairs: Vec<(u32, *const u16)> = Vec::new();
    for (local, (&tok, &abs_pos)) in tokens.iter().zip(positions).enumerate() {
        if tok >= 0 {
            continue;
        }
        for item in media {
            if item.start >= 0
                && item.ntokens > 0
                && abs_pos >= item.start
                && abs_pos < item.start + item.ntokens
            {
                if item.rows.is_null() {
                    die_msg("qwen4: prefill encountered unencoded media item");
                }
                let rel = (abs_pos - item.start) as usize;
                // SAFETY: `item.rows` holds `item.ntokens * Q4_HIDDEN` BF16 elements.
                let row_ptr = unsafe { item.rows.add(rel * Q4_HIDDEN) };
                pairs.push((local as u32, row_ptr));
                break;
            }
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    let count = pairs.len();
    // SAFETY: Allocates transient staging buffers under `WORK_SLOT` on the engine thread.
    unsafe {
        let mut rows = gpu_try_alloc_required(GPU, WORK_SLOT, count * Q4_HIDDEN * size_of::<u16>());
        let mut dst = gpu_try_alloc_required(GPU, WORK_SLOT, count * size_of::<u32>());
        if rows.obj.is_null() || dst.obj.is_null() {
            if !rows.obj.is_null() {
                gpu_free(&raw mut rows);
            }
            if !dst.obj.is_null() {
                gpu_free(&raw mut dst);
            }
            return Err(());
        }
        let rows_dst = rows.ptr.cast::<u16>();
        let idx_dst = core::slice::from_raw_parts_mut(dst.ptr.cast::<u32>(), count);
        for (i, &(local, src_ptr)) in pairs.iter().enumerate() {
            ptr::copy_nonoverlapping(src_ptr, rows_dst.add(i * Q4_HIDDEN), Q4_HIDDEN);
            idx_dst[i] = local;
        }
        Ok(Some(StagedVision {
            rows,
            dst,
            count: count as u32,
        }))
    }
}

/// Dispatches `q4_scatter_vision` to write staged BF16 visual rows across `hc` residual streams.
unsafe fn dispatch_vision_scatter(
    c: *mut GpuCommandBuffer,
    staged: &StagedVision,
    out: *const Buf,
    hc: usize,
) {
    let sp = Q4VisionScatterParam {
        count: staged.count,
        dim: Q4_HIDDEN as u32,
        hc: hc as u32,
    };
    // SAFETY: `staged.rows`, `staged.dst`, and `out` stay valid until command completion.
    unsafe {
        gpu_select_kernel(c, KERNELS.scatter_vision);
        gpu_bind_buffer(c, 0, &raw const staged.rows, 0);
        gpu_bind_buffer(c, 1, &raw const staged.dst, 0);
        gpu_bind_buffer(c, 2, out, 0);
        bind_val(c, 3, &sp);
        gpu_run_kernel(
            c,
            (Q4_HIDDEN as u32).div_ceil(ELEM_THREADS),
            staged.count,
            1,
            ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Executes the Qwen4 40-layer forward pass for decode batch, sequential prefill, or verify.
///
/// When `all_resident && m < MOE_MM_MIN_ROWS`, encodes all 40 layers into a single
/// concurrent Metal command buffer with zero per-layer CPU router synchronization.
#[allow(clippy::too_many_arguments)]
unsafe fn run_forward(
    states: &[*mut Qwen4State],
    tokens: &[c_int],
    positions: &[c_int],
    is_batch: bool,
    write_kv: bool,
    write_state: bool,
    save_verify_stash: bool,
    logits_mode: c_int,
    is_decode_stat: bool,
    mrope_override: Option<&[[i32; 4]]>,
    media: &[Media],
) -> bool {
    let m = tokens.len();
    debug_assert!(m > 0);
    // SAFETY: Runs on the engine thread with initialized weights, store, and states.
    unsafe {
        let cfg = static_ref(&raw const CONFIG)
            .as_ref()
            .expect("config loaded");
        let wb = static_ref(&raw const WEIGHTS)
            .as_ref()
            .expect("weights loaded");
        let store = EXPERT_STORE_RAW;
        let eps = cfg.rms_norm_eps;
        let n_seq = if is_batch { m } else { 1 };
        let need_logits = if logits_mode == LOGITS_ALL { m } else { 1 };

        if !ensure_work(m, need_logits) {
            return false;
        }
        if save_verify_stash && !ensure_verify_stash() {
            return false;
        }

        let max_pos = positions.iter().copied().max().unwrap_or(0).max(0) as usize;
        let max_groups = (max_pos + 1) / Q4_IDX_GROUP;
        let use_sparse = max_groups > Q4_IDX_BUDGET_GROUPS;
        if use_sparse && !ensure_idx_scores(m * max_groups) {
            return false;
        }

        // Wait for any previous command buffer referencing `WORK` before overwriting inputs.
        model_sync();

        // Populate input token IDs, logical positions, and 3D M-RoPE integer positions.
        ptr::copy_nonoverlapping(tokens.as_ptr(), WORK.ids.ptr.cast::<c_int>(), m);
        ptr::copy_nonoverlapping(positions.as_ptr(), WORK.positions.ptr.cast::<c_int>(), m);
        let mpos_dst =
            core::slice::from_raw_parts_mut(WORK.mrope_pos.ptr.cast::<i32>(), m * MROPE_STRIDE);
        if let Some(coords) = mrope_override {
            debug_assert_eq!(coords.len(), m);
            for (i, c4) in coords.iter().enumerate() {
                mpos_dst[i * MROPE_STRIDE..(i + 1) * MROPE_STRIDE].copy_from_slice(c4);
            }
        } else {
            for i in 0..m {
                let s = states[if is_batch { i } else { 0 }];
                let rp = positions[i] + (*s).mrope_delta;
                mpos_dst[i * MROPE_STRIDE] = rp;
                mpos_dst[i * MROPE_STRIDE + 1] = rp;
                mpos_dst[i * MROPE_STRIDE + 2] = rp;
                mpos_dst[i * MROPE_STRIDE + 3] = 0;
            }
        }
        if save_verify_stash {
            ptr::copy_nonoverlapping(
                positions.as_ptr(),
                WORK.verify_positions.ptr.cast::<c_int>(),
                m,
            );
            ptr::copy_nonoverlapping(
                mpos_dst.as_ptr(),
                WORK.verify_mrope.ptr.cast::<i32>(),
                m * MROPE_STRIDE,
            );
        }

        let Ok(mut staged_vis) = stage_vision_scatter(tokens, positions, media) else {
            return false;
        };

        // Gather layer-1 PLE FP8 codes once up front while the GPU is clean, replacing any
        // negative media prefix-cache keys with positive `<|image_pad|>` / `<|video_pad|>` IDs.
        let ple_toks: Option<Vec<c_int>> = if tokens.iter().any(|&t| t < 0) {
            Some(
                tokens
                    .iter()
                    .zip(positions)
                    .map(|(&t, &p)| resolve_ple_token(t, p, media))
                    .collect(),
            )
        } else {
            None
        };
        let ple_scale = gather_ple_codes(
            states,
            ple_toks.as_deref().unwrap_or(tokens),
            is_batch,
            write_state,
        );

        // Build per-layer indirect address arrays for states using small inline stack buffers.
        // Restrict zero-sync single-command-buffer decode to decode/verify passes so prompt
        // passes always run `expert_store_resize_in_prompt` safely between committed layers.
        let fast_all_resident = is_decode_stat && can_run_all_resident() && m < MOE_MM_MIN_ROWS;
        let before_counts = if !store.is_null() {
            *expert_store_counts(store)
        } else {
            ExpertStoreCounts::default()
        };

        let mut enc = Some(MetalConcurrentBackend::begin(GPU));
        {
            let e = enc.as_mut().expect("encoder open");
            let c = e.cmd_ptr();
            let ep = Q4EmbedParam {
                rows: m as u32,
                dim: Q4_HIDDEN as u32,
                hc: Q4_HC as u32,
            };
            gpu_select_kernel(c, KERNELS.embed_repeat);
            gpu_bind_buffer(c, 0, &raw const wb.embed_tokens, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.ids, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.h, 0);
            bind_val(c, 3, &ep);
            gpu_run_kernel(
                c,
                (Q4_HIDDEN as u32).div_ceil(ELEM_THREADS),
                m as u32,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            if let Some(ref sv) = staged_vis {
                dispatch_vision_scatter(e.cmd_ptr(), sv, &raw const WORK.h, Q4_HC);
            }
        }

        let mut ptr_scratch = [0u64; Q4_MAX_BATCH_ROWS];
        let mut ptr_scratch2 = [0u64; Q4_MAX_BATCH_ROWS];
        let record_routes = is_decode_stat && is_batch && m <= Q4_MAX_BATCH_ROWS;
        if record_routes {
            LAST_ROUTE_STEPS = LAST_ROUTE_STEPS.wrapping_add(1);
            if LAST_ROUTE_STEPS == 0 {
                LAST_ROUTE_STEPS = 1;
            }
        }

        for l in 0..Q4_LAYERS {
            if !is_decode_stat {
                PREFILL_LAYER_NOW = (l + 1) as c_int;
                if !store.is_null() {
                    expert_store_set_prompt_layer(store, l as c_int);
                    expert_store_resize_in_prompt(store, l as c_int);
                }
            }

            let e = enc.as_mut().expect("encoder open");

            // Layer 1 PLE runs strictly before `attn_hyper_connection`.
            if l == Q4_PLE_LAYER {
                let dp = Q4PleDequantParam {
                    count: (m * Q4_HIDDEN) as u32,
                    scale: ple_scale,
                };
                let c = e.cmd_ptr();
                gpu_select_kernel(c, KERNELS.ple_dequant);
                gpu_bind_buffer(c, 0, &raw const WORK.ple_codes, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.ple_emb, 0);
                bind_val(c, 2, &dp);
                gpu_run_kernel(c, dp.count.div_ceil(ELEM_THREADS), 1, 1, ELEM_THREADS, 1, 1);

                e.parallel(|scope| {
                    let c = scope.encoder_mut().raw_mut();
                    dispatch_linear_2(
                        c,
                        &raw const WORK.ple_emb,
                        &raw const wb.ple.key_proj,
                        &raw const WORK.ple_a,
                        Q4_HC_HIDDEN,
                        &raw const wb.ple.value_proj,
                        &raw const WORK.ple_v,
                        Q4_HIDDEN,
                        m,
                        Q4_HIDDEN,
                        true,
                    );
                    dispatch_rmsnorm(
                        c,
                        &raw const WORK.h,
                        &raw const wb.ple.norm_query,
                        &raw const WORK.ple_b,
                        m,
                        Q4_HC,
                        Q4_HIDDEN,
                        eps,
                    );
                });

                dispatch_rmsnorm(
                    e.cmd_ptr(),
                    &raw const WORK.ple_a,
                    &raw const wb.ple.norm_key,
                    &raw const WORK.ple_a,
                    m,
                    Q4_HC,
                    Q4_HIDDEN,
                    eps,
                );

                let gp = Q4PleGateParam {
                    rows: m as u32,
                    dim: Q4_HIDDEN as u32,
                    hc: Q4_HC as u32,
                };
                let c = e.cmd_ptr();
                gpu_select_kernel(c, KERNELS.ple_gate);
                gpu_bind_buffer(c, 0, &raw const WORK.ple_a, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.ple_b, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.ple_v, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.ple_a, 0);
                bind_val(c, 4, &gp);
                gpu_run_kernel(c, Q4_HC as u32, m as u32, 1, ELEM_THREADS, 1, 1);

                let gn_dst = if save_verify_stash {
                    &raw const WORK.verify_ple_gn
                } else {
                    &raw const WORK.ple_b
                };
                dispatch_rmsnorm(
                    e.cmd_ptr(),
                    &raw const WORK.ple_a,
                    &raw const wb.ple.norm_conv,
                    gn_dst,
                    m,
                    Q4_HC,
                    Q4_HIDDEN,
                    eps,
                );

                for i in 0..n_seq {
                    ptr_scratch[i] = buf_addr(&(*states[i]).ple_conv);
                }
                let cp = Q4PleConvParam {
                    rows: m as u32,
                    channels: Q4_HC_HIDDEN as u32,
                    is_batch: u32::from(is_batch),
                    write_state: u32::from(write_state),
                };
                let c = e.cmd_ptr();
                gpu_select_kernel(c, KERNELS.ple_conv_add);
                gpu_bind_buffer(c, 0, &raw const WORK.h, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.ple_a, 0);
                gpu_bind_buffer(c, 2, gn_dst, 0);
                gpu_bind_buffer(c, 3, &raw const wb.ple.conv1d, 0);
                gpu_copy_bytes(
                    c,
                    4,
                    ptr_scratch.as_ptr().cast::<c_void>(),
                    n_seq * size_of::<u64>(),
                );
                bind_val(c, 5, &cp);
                gpu_run_kernel(
                    c,
                    (Q4_HC_HIDDEN as u32).div_ceil(ELEM_THREADS),
                    if is_batch { m as u32 } else { 1 },
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
            }

            // Attention / Gated DeltaNet hyper-connection input mix.
            encode_hc_mix(e, &wb.layers[l].attn_hc, m, eps, true);

            if cfg.is_qsa[l] {
                let qi = usize::from(cfg.qsa_idx[l]);
                let qw = &wb.qsa[qi];
                let iqk_dst = if save_verify_stash {
                    (
                        &raw const WORK.verify_idx_iqk,
                        qi * Q4_MAX_VERIFY * Q4_IDX_QK_DIM * size_of::<f32>(),
                    )
                } else {
                    (&raw const WORK.iqk_raw, 0usize)
                };

                e.parallel(|scope| {
                    let c = scope.encoder_mut().raw_mut();
                    dispatch_linear_3(
                        c,
                        &raw const WORK.mixed,
                        &raw const qw.q_proj,
                        &raw const WORK.qkv_raw,
                        Q4_ATTN_QG_DIM,
                        &raw const qw.k_proj,
                        &raw const WORK.k_raw,
                        Q4_ATTN_KV_DIM,
                        &raw const qw.v_proj,
                        &raw const WORK.v_raw,
                        Q4_ATTN_KV_DIM,
                        m,
                        Q4_HIDDEN,
                        true,
                    );
                    dispatch_linear(
                        c,
                        &raw const qw.index_qk_proj,
                        &raw const WORK.mixed,
                        0,
                        iqk_dst.0,
                        iqk_dst.1,
                        m,
                        Q4_IDX_QK_DIM,
                        Q4_HIDDEN,
                        true,
                    );
                });

                for i in 0..n_seq {
                    ptr_scratch[i] = buf_addr(&(*states[i]).kv[qi].gpu_addrs);
                }
                let mut tk_ptrs = [0u64; Q4_MAX_BATCH_ROWS];
                for i in 0..n_seq {
                    tk_ptrs[i] =
                        buf_addr(&(*states[i]).idx_tail_k) + ((qi * IDX_TAIL_K_LAYER_BYTES) as u64);
                    ptr_scratch2[i] = buf_addr(&(*states[i]).idx_tail_pos)
                        + ((qi * IDX_TAIL_POS_LAYER_BYTES) as u64);
                }
                let sp = Q4QsaStoreParam {
                    rows: m as u32,
                    is_batch: u32::from(is_batch),
                    eps,
                    write_kv: u32::from(write_kv),
                };
                let ik_bf_off = active_ik_bf_off(FP8_KV);
                let ip = Q4IdxPrepParam {
                    rows: m as u32,
                    is_batch: u32::from(is_batch),
                    eps,
                    write_tail: u32::from(write_state),
                    ik_bf_off,
                };
                e.parallel(|scope| {
                    let c = scope.encoder_mut().raw_mut();
                    gpu_select_kernel(
                        c,
                        if FP8_KV {
                            KERNELS.qsa_qk_store_fp8
                        } else {
                            KERNELS.qsa_qk_store
                        },
                    );
                    gpu_bind_buffer(c, 0, &raw const WORK.qkv_raw, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.k_raw, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.v_raw, 0);
                    gpu_bind_buffer(c, 3, &raw const qw.q_norm, 0);
                    gpu_bind_buffer(c, 4, &raw const qw.k_norm, 0);
                    gpu_bind_buffer(c, 5, &raw const wb.inv_freq, 0);
                    gpu_bind_buffer(c, 6, &raw const WORK.mrope_pos, 0);
                    gpu_bind_buffer(c, 7, &raw const WORK.positions, 0);
                    gpu_copy_bytes(
                        c,
                        8,
                        ptr_scratch.as_ptr().cast::<c_void>(),
                        n_seq * size_of::<u64>(),
                    );
                    gpu_bind_buffer(c, 9, &raw const WORK.q_bf, 0);
                    gpu_bind_buffer(c, 10, &raw const WORK.g_bf, 0);
                    bind_val(c, 11, &sp);
                    gpu_run_kernel(
                        c,
                        (Q4_ATTN_QH + Q4_ATTN_KVH) as u32,
                        m as u32,
                        1,
                        Q4_ATTN_HD as u32,
                        1,
                        1,
                    );

                    if use_sparse {
                        gpu_select_kernel(c, KERNELS.idx_q_prep);
                        gpu_bind_buffer(c, 0, iqk_dst.0, iqk_dst.1);
                        gpu_bind_buffer(c, 1, &raw const qw.index_q_norm, 0);
                        gpu_bind_buffer(c, 2, &raw const wb.inv_freq, 0);
                        gpu_bind_buffer(c, 3, &raw const WORK.mrope_pos, 0);
                        gpu_bind_buffer(c, 4, &raw const WORK.iq_bf, 0);
                        bind_val(c, 5, &ip);
                        gpu_run_kernel(c, Q4_IDX_QH as u32, m as u32, 1, IDX_THREADS, 1, 1);
                    }

                    if write_kv {
                        gpu_select_kernel(c, KERNELS.idx_k_compress);
                        gpu_bind_buffer(c, 0, iqk_dst.0, iqk_dst.1);
                        gpu_bind_buffer(c, 1, &raw const qw.index_k_norm, 0);
                        gpu_bind_buffer(c, 2, &raw const wb.inv_freq, 0);
                        gpu_bind_buffer(c, 3, &raw const WORK.mrope_pos, 0);
                        gpu_bind_buffer(c, 4, &raw const WORK.positions, 0);
                        gpu_copy_bytes(
                            c,
                            5,
                            ptr_scratch.as_ptr().cast::<c_void>(),
                            n_seq * size_of::<u64>(),
                        );
                        gpu_copy_bytes(
                            c,
                            6,
                            tk_ptrs.as_ptr().cast::<c_void>(),
                            n_seq * size_of::<u64>(),
                        );
                        gpu_copy_bytes(
                            c,
                            7,
                            ptr_scratch2.as_ptr().cast::<c_void>(),
                            n_seq * size_of::<u64>(),
                        );
                        bind_val(c, 8, &ip);
                        gpu_run_kernel(c, n_seq as u32, 1, 1, IDX_THREADS, 1, 1);
                    }
                });

                if use_sparse {
                    let scp = Q4IdxScoreParam {
                        rows: m as u32,
                        max_groups: max_groups as u32,
                        is_batch: u32::from(is_batch),
                        ik_bf_off,
                    };
                    let c = e.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.idx_score);
                    gpu_bind_buffer(c, 0, &raw const WORK.iq_bf, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.positions, 0);
                    gpu_copy_bytes(
                        c,
                        2,
                        ptr_scratch.as_ptr().cast::<c_void>(),
                        n_seq * size_of::<u64>(),
                    );
                    gpu_bind_buffer(c, 3, &raw const WORK.idx_scores, 0);
                    bind_val(c, 4, &scp);
                    gpu_run_kernel(
                        c,
                        max_groups.div_ceil(IDX_SCORE_GROUPS_PER_TG) as u32,
                        m as u32,
                        1,
                        ELEM_THREADS,
                        1,
                        1,
                    );

                    let tkp = Q4IdxTopkParam {
                        rows: m as u32,
                        score_stride: max_groups as u32,
                        is_batch: u32::from(is_batch),
                    };
                    let c = e.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.idx_topk_512);
                    gpu_bind_buffer(c, 0, &raw const WORK.idx_scores, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.positions, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.idx_sel, 0);
                    bind_val(c, 3, &tkp);
                    gpu_run_kernel(c, m as u32, 1, 1, ELEM_THREADS, 1, 1);
                }

                if is_batch || m <= Q4_MAX_VERIFY {
                    let eff_kv = if use_sparse {
                        Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP + 3
                    } else {
                        max_pos + 1
                    };
                    let nparts = choose_attn_parts(eff_kv, m);
                    let adp = Q4AttendDecodeParam {
                        rows: m as u32,
                        nparts,
                        is_batch: u32::from(is_batch),
                        has_sel: u32::from(use_sparse),
                    };
                    let c = e.cmd_ptr();
                    gpu_select_kernel(
                        c,
                        if FP8_KV {
                            KERNELS.qsa_attend_part_fp8
                        } else {
                            KERNELS.qsa_attend_part
                        },
                    );
                    gpu_bind_buffer(c, 0, &raw const WORK.q_bf, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.positions, 0);
                    gpu_copy_bytes(
                        c,
                        2,
                        ptr_scratch.as_ptr().cast::<c_void>(),
                        n_seq * size_of::<u64>(),
                    );
                    gpu_bind_buffer(c, 3, &raw const WORK.idx_sel, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.attn_part_o, 0);
                    gpu_bind_buffer(c, 5, &raw const WORK.attn_part_ml, 0);
                    bind_val(c, 6, &adp);
                    gpu_run_kernel(
                        c,
                        nparts * (Q4_ATTN_KVH as u32),
                        m as u32,
                        1,
                        Q4_ATTN_HD as u32,
                        1,
                        1,
                    );

                    let c = e.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.qsa_attend_combine);
                    gpu_bind_buffer(c, 0, &raw const WORK.attn_part_o, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.attn_part_ml, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.g_bf, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.z_or_attn, 0);
                    bind_val(c, 4, &adp);
                    gpu_run_kernel(c, Q4_ATTN_QH as u32, m as u32, 1, Q4_ATTN_HD as u32, 1, 1);
                } else {
                    let apf = Q4AttendPrefillParam {
                        rows: m as u32,
                        start_pos: positions[0] as u32,
                        use_sparse: u32::from(use_sparse),
                    };
                    let c = e.cmd_ptr();
                    gpu_select_kernel(
                        c,
                        if FP8_KV {
                            KERNELS.qsa_attend_prefill_fp8
                        } else {
                            KERNELS.qsa_attend_prefill
                        },
                    );
                    gpu_bind_buffer(c, 0, &raw const WORK.q_bf, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.g_bf, 0);
                    gpu_bind_buffer(c, 2, &raw const (*states[0]).kv[qi].gpu_addrs, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.idx_sel, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.z_or_attn, 0);
                    bind_val(c, 5, &apf);
                    gpu_run_kernel(c, Q4_ATTN_KVH as u32, m as u32, 1, Q4_ATTN_HD as u32, 1, 1);
                }

                dispatch_linear(
                    e.cmd_ptr(),
                    &raw const qw.o_proj,
                    &raw const WORK.z_or_attn,
                    0,
                    &raw const WORK.block_out,
                    0,
                    m,
                    Q4_HIDDEN,
                    Q4_ATTN_Q_DIM,
                    true,
                );
            } else {
                let gi = usize::from(cfg.gdn_idx[l]);
                let gw = &wb.gdn[gi];
                let qkv_dst = if save_verify_stash {
                    (
                        &raw const WORK.verify_gdn_qkv,
                        gi * Q4_MAX_VERIFY * Q4_GDN_CONV_DIM * size_of::<f32>(),
                    )
                } else {
                    (&raw const WORK.qkv_raw, 0usize)
                };
                let a_dst = if save_verify_stash {
                    (
                        &raw const WORK.verify_gdn_a,
                        gi * Q4_MAX_VERIFY * Q4_GDN_VH * size_of::<f32>(),
                    )
                } else {
                    (&raw const WORK.gdn_a, 0usize)
                };
                let b_dst = if save_verify_stash {
                    (
                        &raw const WORK.verify_gdn_b,
                        gi * Q4_MAX_VERIFY * Q4_GDN_VH * size_of::<f32>(),
                    )
                } else {
                    (&raw const WORK.gdn_b, 0usize)
                };

                // Dispatch matching single-matrix kernels across decode and verify so
                // `split` reduction order is bit-exact and no empty fused threadgroups launch.
                e.parallel(|scope| {
                    let c = scope.encoder_mut().raw_mut();
                    dispatch_linear(
                        c,
                        &raw const gw.in_proj_qkv,
                        &raw const WORK.mixed,
                        0,
                        qkv_dst.0,
                        qkv_dst.1,
                        m,
                        Q4_GDN_CONV_DIM,
                        Q4_HIDDEN,
                        true,
                    );
                    dispatch_linear(
                        c,
                        &raw const gw.in_proj_z,
                        &raw const WORK.mixed,
                        0,
                        &raw const WORK.z_or_attn,
                        0,
                        m,
                        Q4_GDN_V_DIM,
                        Q4_HIDDEN,
                        true,
                    );
                    dispatch_linear(
                        c,
                        &raw const gw.in_proj_a,
                        &raw const WORK.mixed,
                        0,
                        a_dst.0,
                        a_dst.1,
                        m,
                        Q4_GDN_VH,
                        Q4_HIDDEN,
                        true,
                    );
                    dispatch_linear(
                        c,
                        &raw const gw.in_proj_b,
                        &raw const WORK.mixed,
                        0,
                        b_dst.0,
                        b_dst.1,
                        m,
                        Q4_GDN_VH,
                        Q4_HIDDEN,
                        true,
                    );
                });

                for i in 0..n_seq {
                    ptr_scratch[i] =
                        buf_addr(&(*states[i]).gdn_conv) + ((gi * GDN_CONV_LAYER_BYTES) as u64);
                }
                let cp = Q4GdnConvParam {
                    rows: m as u32,
                    channels: Q4_GDN_CONV_DIM as u32,
                    is_batch: u32::from(is_batch),
                    write_state: u32::from(write_state),
                };
                let c = e.cmd_ptr();
                gpu_select_kernel(c, KERNELS.gdn_conv_silu);
                gpu_bind_buffer(c, 0, qkv_dst.0, qkv_dst.1);
                gpu_bind_buffer(c, 1, &raw const WORK.qkv_conv, 0);
                gpu_bind_buffer(c, 2, &raw const gw.conv1d, 0);
                gpu_copy_bytes(
                    c,
                    3,
                    ptr_scratch.as_ptr().cast::<c_void>(),
                    n_seq * size_of::<u64>(),
                );
                bind_val(c, 4, &cp);
                gpu_run_kernel(
                    c,
                    (Q4_GDN_CONV_DIM as u32).div_ceil(ELEM_THREADS),
                    if is_batch { m as u32 } else { 1 },
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                if is_batch {
                    for i in 0..m {
                        ptr_scratch[i] =
                            buf_addr(&(*states[i]).gdn_ssm) + ((gi * GDN_SSM_LAYER_BYTES) as u64);
                    }
                    let dp = Q4GdnDecodeParam {
                        rows: m as u32,
                        write_state: u32::from(write_state),
                    };
                    let c = e.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.gdn_recurrent_decode);
                    gpu_bind_buffer(c, 0, &raw const WORK.qkv_conv, 0);
                    gpu_bind_buffer(c, 1, a_dst.0, a_dst.1);
                    gpu_bind_buffer(c, 2, b_dst.0, b_dst.1);
                    gpu_bind_buffer(c, 3, &raw const gw.a_log, 0);
                    gpu_bind_buffer(c, 4, &raw const gw.dt_bias, 0);
                    gpu_copy_bytes(
                        c,
                        5,
                        ptr_scratch.as_ptr().cast::<c_void>(),
                        m * size_of::<u64>(),
                    );
                    gpu_bind_buffer(c, 6, &raw const WORK.gdn_out, 0);
                    bind_val(c, 7, &dp);
                    gpu_run_kernel(
                        c,
                        (Q4_GDN_VH as u32) * GDN_V_TILES,
                        m as u32,
                        1,
                        GDN_THREADS,
                        1,
                        1,
                    );
                } else if m <= Q4_GDN_SEQ_MAX_ROWS {
                    let vp = Q4GdnVerifyParam {
                        rows: m as u32,
                        write_state: u32::from(write_state),
                    };
                    let c = e.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.gdn_recurrent_seq);
                    gpu_bind_buffer(c, 0, &raw const WORK.qkv_conv, 0);
                    gpu_bind_buffer(c, 1, a_dst.0, a_dst.1);
                    gpu_bind_buffer(c, 2, b_dst.0, b_dst.1);
                    gpu_bind_buffer(c, 3, &raw const gw.a_log, 0);
                    gpu_bind_buffer(c, 4, &raw const gw.dt_bias, 0);
                    gpu_bind_buffer(
                        c,
                        5,
                        &raw const (*states[0]).gdn_ssm,
                        gi * GDN_SSM_LAYER_BYTES,
                    );
                    gpu_bind_buffer(c, 6, &raw const WORK.gdn_out, 0);
                    bind_val(c, 7, &vp);
                    gpu_run_kernel(c, (Q4_GDN_VH as u32) * GDN_V_TILES, 1, 1, GDN_THREADS, 1, 1);
                } else {
                    let num_chunks = m.div_ceil(Q4_GDN_CHUNK) as u32;
                    let ckp = Q4GdnChunkParam {
                        seq_len: m as u32,
                        num_chunks,
                        write_state: u32::from(write_state),
                    };
                    let c = e.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.gdn_chunk_prep);
                    gpu_bind_buffer(c, 0, &raw const WORK.qkv_conv, 0);
                    gpu_bind_buffer(c, 1, a_dst.0, a_dst.1);
                    gpu_bind_buffer(c, 2, b_dst.0, b_dst.1);
                    gpu_bind_buffer(c, 3, &raw const gw.a_log, 0);
                    gpu_bind_buffer(c, 4, &raw const gw.dt_bias, 0);
                    gpu_bind_buffer(c, 5, &raw const WORK.gdn_q_dec, 0);
                    gpu_bind_buffer(c, 6, &raw const WORK.gdn_k_dec, 0);
                    gpu_bind_buffer(c, 7, &raw const WORK.gdn_w, 0);
                    gpu_bind_buffer(c, 8, &raw const WORK.gdn_u, 0);
                    gpu_bind_buffer(c, 9, &raw const WORK.gdn_intra, 0);
                    gpu_bind_buffer(c, 10, &raw const WORK.gdn_cdecay, 0);
                    bind_val(c, 11, &ckp);
                    gpu_run_kernel(c, num_chunks, Q4_GDN_VH as u32, 1, GDN_THREADS, 1, 1);

                    let c = e.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.gdn_chunk_scan);
                    gpu_bind_buffer(c, 0, &raw const WORK.gdn_q_dec, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.gdn_k_dec, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.gdn_w, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.gdn_u, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.gdn_intra, 0);
                    gpu_bind_buffer(c, 5, &raw const WORK.gdn_cdecay, 0);
                    gpu_bind_buffer(
                        c,
                        6,
                        &raw const (*states[0]).gdn_ssm,
                        gi * GDN_SSM_LAYER_BYTES,
                    );
                    gpu_bind_buffer(c, 7, &raw const WORK.gdn_out, 0);
                    bind_val(c, 8, &ckp);
                    gpu_run_kernel(c, (Q4_GDN_VH as u32) * GDN_V_TILES, 1, 1, GDN_THREADS, 1, 1);
                }

                let np = Q4GdnNormParam {
                    rows: m as u32,
                    eps,
                };
                let c = e.cmd_ptr();
                gpu_select_kernel(c, KERNELS.gdn_norm_sigmoid);
                gpu_bind_buffer(c, 0, &raw const WORK.gdn_out, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.z_or_attn, 0);
                gpu_bind_buffer(c, 2, &raw const gw.norm, 0);
                bind_val(c, 3, &np);
                gpu_run_kernel(c, Q4_GDN_VH as u32, m as u32, 1, GDN_THREADS, 1, 1);

                dispatch_linear(
                    e.cmd_ptr(),
                    &raw const gw.out_proj,
                    &raw const WORK.gdn_out,
                    0,
                    &raw const WORK.block_out,
                    0,
                    m,
                    Q4_HIDDEN,
                    Q4_GDN_V_DIM,
                    true,
                );
            }

            encode_hc_inject(e, m);

            // MoE MLP hyper-connection input mix.
            encode_hc_mix(e, &wb.layers[l].mlp_hc, m, eps, true);

            let moe = &wb.layers[l].moe;
            let rp = Q4RouteParam { rows: m as u32 };
            e.parallel(|scope| {
                let c = scope.encoder_mut().raw_mut();
                dispatch_linear_3(
                    c,
                    &raw const WORK.mixed,
                    &raw const moe.gate,
                    &raw const WORK.route_logits,
                    Q4_EXPERTS,
                    &raw const moe.sh_gate_proj,
                    &raw const WORK.sh_g,
                    Q4_SHARED_INTER,
                    &raw const moe.sh_up_proj,
                    &raw const WORK.sh_u,
                    Q4_SHARED_INTER,
                    m,
                    Q4_HIDDEN,
                    true,
                );
                gpu_select_kernel(c, KERNELS.shared_gate_dot);
                gpu_bind_buffer(c, 0, &raw const moe.sh_gate, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.mixed, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.sh_gate, 0);
                bind_val(c, 3, &rp);
                gpu_run_kernel(c, m as u32, 1, 1, ELEM_THREADS, 1, 1);
            });

            let sw_count = (m * Q4_SHARED_INTER) as u32;
            let route_ids_off = if fast_all_resident && record_routes {
                l * m * Q4_TOPK * size_of::<u32>()
            } else {
                0
            };
            e.parallel(|scope| {
                let c = scope.encoder_mut().raw_mut();
                gpu_select_kernel(c, KERNELS.route_topk);
                gpu_bind_buffer(c, 0, &raw const WORK.route_logits, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.route_ids, route_ids_off);
                gpu_bind_buffer(c, 2, &raw const WORK.route_wts, 0);
                bind_val(c, 3, &rp);
                gpu_run_kernel(c, m as u32, 1, 1, Q4_EXPERTS as u32, 1, 1);

                gpu_select_kernel(c, KERNELS.swiglu_bf);
                gpu_bind_buffer(c, 0, &raw const WORK.sh_g, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.sh_u, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.sh_g, 0);
                bind_val(c, 3, &sw_count);
                gpu_run_kernel(c, sw_count.div_ceil(ELEM_THREADS), 1, 1, ELEM_THREADS, 1, 1);
            });

            if fast_all_resident {
                let mvp = Q4MoeMvParam {
                    rows: m as u32,
                    has_shared: 1,
                    has_inject: 1,
                };
                // Run shared expert `down_proj` in parallel with routed `gate + up + SwiGLU`!
                e.parallel(|scope| {
                    let c = scope.encoder_mut().raw_mut();
                    dispatch_linear(
                        c,
                        &raw const moe.sh_down_proj,
                        &raw const WORK.sh_g,
                        0,
                        &raw const WORK.sh_out,
                        0,
                        m,
                        Q4_HIDDEN,
                        Q4_SHARED_INTER,
                        true,
                    );
                    gpu_select_kernel(c, KERNELS.moe_fp8_up_swiglu_mv);
                    gpu_bind_buffer(c, 0, &raw const LAYER_ADDR_BUFS[l], 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.mixed, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.route_ids, route_ids_off);
                    gpu_bind_buffer(c, 3, &raw const WORK.moe_inter, 0);
                    bind_val(c, 4, &mvp);
                    gpu_run_kernel(
                        c,
                        (Q4_MOE_INTER / 32) as u32,
                        (m * Q4_TOPK) as u32,
                        1,
                        ELEM_THREADS,
                        1,
                        1,
                    );
                });
                let c = e.cmd_ptr();
                gpu_select_kernel(c, KERNELS.moe_fp8_down_reduce_mv);
                gpu_bind_buffer(c, 0, &raw const LAYER_ADDR_BUFS[l], 0);
                gpu_bind_buffer(c, 1, &raw const WORK.moe_inter, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.route_ids, route_ids_off);
                gpu_bind_buffer(c, 3, &raw const WORK.route_wts, 0);
                gpu_bind_buffer(c, 4, &raw const WORK.sh_out, 0);
                gpu_bind_buffer(c, 5, &raw const WORK.sh_gate, 0);
                gpu_bind_buffer(c, 6, &raw const WORK.hc_inj, 0);
                gpu_bind_buffer(c, 7, &raw const WORK.h, 0);
                bind_val(c, 8, &mvp);
                gpu_run_kernel(c, (Q4_HIDDEN / 16) as u32, m as u32, 1, MM_THREADS, 1, 1);
            } else {
                // Finish shared expert `down_proj` before syncing router outputs to CPU.
                dispatch_linear(
                    e.cmd_ptr(),
                    &raw const moe.sh_down_proj,
                    &raw const WORK.sh_g,
                    0,
                    &raw const WORK.sh_out,
                    0,
                    m,
                    Q4_HIDDEN,
                    Q4_SHARED_INTER,
                    true,
                );
                let route_seq = commit_enc(enc.take().expect("encoder open"));
                gpu_wait_until_finished(GPU, route_seq);
                LAST_COMMITTED = 0;
                release_held_experts();

                let rids =
                    core::slice::from_raw_parts(WORK.route_ids.ptr.cast::<u32>(), m * Q4_TOPK);
                let rwts =
                    core::slice::from_raw_parts(WORK.route_wts.ptr.cast::<f32>(), m * Q4_TOPK);

                let mut seen = [false; Q4_EXPERTS];
                let mut uniq = [0 as c_int; Q4_EXPERTS];
                let mut nuniq = 0usize;
                for &id in rids {
                    let eu = id as usize;
                    if !seen[eu] {
                        seen[eu] = true;
                        uniq[nuniq] = id as c_int;
                        nuniq += 1;
                    }
                }

                let resident_now = can_run_all_resident();
                let addr_buf: *const Buf = if resident_now {
                    if record_routes {
                        for r in 0..m {
                            for k in 0..Q4_TOPK {
                                let eid = rids[r * Q4_TOPK + k] as u16;
                                LAST_ROUTE_IDS[r][l * Q4_TOPK + k] = eid;
                                LAST_ROUTE_SRCS[r][l * Q4_TOPK + k] = ROUTE_SRC_MEMORY;
                            }
                            LAST_ROUTE_STEP[r][l] = LAST_ROUTE_STEPS;
                        }
                    }
                    &raw const LAYER_ADDR_BUFS[l]
                } else {
                    if record_routes {
                        for r in 0..m {
                            for k in 0..Q4_TOPK {
                                let eid = rids[r * Q4_TOPK + k] as c_int;
                                let place = expert_store_locate(store, l as c_int, eid);
                                LAST_ROUTE_IDS[r][l * Q4_TOPK + k] = eid as u16;
                                LAST_ROUTE_SRCS[r][l * Q4_TOPK + k] = match place {
                                    ExpertPlace::InMemory => ROUTE_SRC_MEMORY,
                                    ExpertPlace::ReadAhead => ROUTE_SRC_AHEAD,
                                    ExpertPlace::BeingReadAhead => ROUTE_SRC_LATE,
                                    ExpertPlace::OnSsd => ROUTE_SRC_SSD,
                                };
                            }
                            LAST_ROUTE_STEP[r][l] = LAST_ROUTE_STEPS;
                        }
                    }

                    expert_store_cancel_read_aheads(
                        store,
                        l as c_int,
                        uniq.as_ptr(),
                        nuniq as c_int,
                    );
                    let pending =
                        expert_store_start_reads(store, l as c_int, uniq.as_ptr(), nuniq as c_int);
                    // Opportunistically read ahead the next layer's same expert subset while waiting.
                    if l + 1 < Q4_LAYERS && pending > 0 {
                        let inflight = if is_decode_stat {
                            STREAM_PREFETCH_INFLIGHT
                        } else {
                            PROMPT_PREFETCH_INFLIGHT
                        };
                        expert_store_read_ahead(
                            store,
                            (l + 1) as c_int,
                            uniq.as_ptr(),
                            nuniq.min(inflight as usize) as c_int,
                            inflight,
                        );
                    }
                    if pending > 0 {
                        expert_store_wait_for_reads(
                            store,
                            l as c_int,
                            uniq.as_ptr(),
                            nuniq as c_int,
                        );
                    }
                    expert_store_unprotect_read_aheads(store, l as c_int);
                    expert_store_hold(store, l as c_int, uniq.as_ptr(), nuniq as c_int);
                    HELD.layer = l as c_int;
                    HELD.n = nuniq as c_int;
                    HELD.experts[..nuniq].copy_from_slice(&uniq[..nuniq]);

                    expert_store_count_use(store, l as c_int, uniq.as_ptr(), nuniq as c_int);
                    if is_decode_stat && m == 1 {
                        let rlog = core::slice::from_raw_parts(
                            WORK.route_logits.ptr.cast::<f32>(),
                            Q4_EXPERTS,
                        );
                        let mut near = [0 as c_int; NEAR_MISS_TOP];
                        let mut n_near = 0usize;
                        let mut cands: [(f32, usize); Q4_EXPERTS] =
                            core::array::from_fn(|i| (rlog[i], i));
                        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                        for &(_, idx) in &cands {
                            if !seen[idx] {
                                near[n_near] = idx as c_int;
                                n_near += 1;
                                if n_near == NEAR_MISS_TOP {
                                    break;
                                }
                            }
                        }
                        if n_near > 0 {
                            expert_store_credit_near_misses(
                                store,
                                l as c_int,
                                near.as_ptr(),
                                n_near as c_int,
                            );
                        }
                    }

                    let dst_addrs = core::slice::from_raw_parts_mut(
                        WORK.stream_addrs.ptr.cast::<Q4ExpertAddr>(),
                        Q4_EXPERTS,
                    );
                    let mut any_fresh = false;
                    for &eid in &uniq[..nuniq] {
                        let mut at = [0u32; Q4_EXPERT_MATRICES];
                        let mut fresh = 0 as c_int;
                        let bp = expert_store_get_buffer(
                            store,
                            l as c_int,
                            eid,
                            at.as_mut_ptr(),
                            &raw mut fresh,
                        );
                        if bp.is_null() {
                            die_msg(&format!("qwen4: missing held expert layer={l} id={eid}"));
                        }
                        if fresh != 0 {
                            any_fresh = true;
                        }
                        dst_addrs[eid as usize] = build_expert_addr(l, eid as usize, bp, &at);
                    }
                    if any_fresh {
                        gpu_commit_residency(GPU);
                    }
                    &raw const WORK.stream_addrs
                };

                let mut next_enc = MetalConcurrentBackend::begin(GPU);
                if m < MOE_MM_MIN_ROWS {
                    let mvp = Q4MoeMvParam {
                        rows: m as u32,
                        has_shared: 1,
                        has_inject: 1,
                    };
                    let c = next_enc.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.moe_fp8_up_swiglu_mv);
                    gpu_bind_buffer(c, 0, addr_buf, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.mixed, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.route_ids, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.moe_inter, 0);
                    bind_val(c, 4, &mvp);
                    gpu_run_kernel(
                        c,
                        (Q4_MOE_INTER / 32) as u32,
                        (m * Q4_TOPK) as u32,
                        1,
                        ELEM_THREADS,
                        1,
                        1,
                    );

                    let c = next_enc.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.moe_fp8_down_reduce_mv);
                    gpu_bind_buffer(c, 0, addr_buf, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.moe_inter, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.route_ids, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.route_wts, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.sh_out, 0);
                    gpu_bind_buffer(c, 5, &raw const WORK.sh_gate, 0);
                    gpu_bind_buffer(c, 6, &raw const WORK.hc_inj, 0);
                    gpu_bind_buffer(c, 7, &raw const WORK.h, 0);
                    bind_val(c, 8, &mvp);
                    gpu_run_kernel(c, (Q4_HIDDEN / 16) as u32, m as u32, 1, MM_THREADS, 1, 1);
                } else {
                    // Bucket `(row, slot)` pairs by expert into `<= 64`-pair cooperative tiles.
                    let mut counts = [0u32; Q4_EXPERTS];
                    for &id in rids {
                        counts[id as usize] += 1;
                    }
                    let mut offsets = [0u32; Q4_EXPERTS];
                    let mut running = 0u32;
                    for e_idx in 0..Q4_EXPERTS {
                        offsets[e_idx] = running;
                        running += counts[e_idx];
                    }
                    let mut cursor = offsets;
                    let ptok_dst =
                        core::slice::from_raw_parts_mut(WORK.ptok.ptr.cast::<u32>(), m * Q4_TOPK);
                    let pw_dst =
                        core::slice::from_raw_parts_mut(WORK.pw.ptr.cast::<f32>(), m * Q4_TOPK);
                    let tpairs_dst = core::slice::from_raw_parts_mut(
                        WORK.tok_pairs.ptr.cast::<u32>(),
                        m * Q4_TOPK,
                    );
                    for r in 0..m {
                        for k in 0..Q4_TOPK {
                            let idx = r * Q4_TOPK + k;
                            let eu = rids[idx] as usize;
                            let pidx = cursor[eu] as usize;
                            cursor[eu] += 1;
                            ptok_dst[pidx] = r as u32;
                            pw_dst[pidx] = rwts[idx];
                            tpairs_dst[idx] = pidx as u32;
                        }
                    }
                    let tiles_dst = core::slice::from_raw_parts_mut(
                        WORK.tiles.ptr.cast::<Q4MoeTile>(),
                        m * Q4_TOPK + Q4_EXPERTS,
                    );
                    let mut ntiles = 0usize;
                    for e_idx in 0..Q4_EXPERTS {
                        let total_e = counts[e_idx] as usize;
                        if total_e == 0 {
                            continue;
                        }
                        let mut off = offsets[e_idx] as usize;
                        let mut rem = total_e;
                        while rem > 0 {
                            let take = rem.min(Q4_MOE_MM_TILE);
                            tiles_dst[ntiles] = Q4MoeTile {
                                expert: e_idx as u32,
                                start: off as u32,
                                count: take as u32,
                                pad: 0,
                            };
                            ntiles += 1;
                            off += take;
                            rem -= take;
                        }
                    }
                    let ntiles_u = ntiles as u32;
                    let up_p = Q4MoeMmParam {
                        ntiles: ntiles_u,
                        n: Q4_MOE_INTER as u32,
                        k: Q4_HIDDEN as u32,
                    };
                    let dn_p = Q4MoeMmParam {
                        ntiles: ntiles_u,
                        n: Q4_HIDDEN as u32,
                        k: Q4_MOE_INTER as u32,
                    };
                    let c = next_enc.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.moe_fp8_up_swiglu_mm);
                    gpu_bind_buffer(c, 0, addr_buf, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.mixed, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.ptok, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.tiles, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.moe_inter, 0);
                    bind_val(c, 5, &up_p);
                    gpu_run_kernel(c, (Q4_MOE_INTER / 64) as u32, ntiles_u, 1, MM_THREADS, 1, 1);

                    let c = next_enc.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.moe_fp8_down_mm);
                    gpu_bind_buffer(c, 0, addr_buf, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.moe_inter, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.pw, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.tiles, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.pair_out, 0);
                    bind_val(c, 5, &dn_p);
                    gpu_run_kernel(c, (Q4_HIDDEN / 64) as u32, ntiles_u, 1, MM_THREADS, 1, 1);

                    let comb_p = Q4MoeCombineParam {
                        rows: m as u32,
                        dim: Q4_HIDDEN as u32,
                        hc: Q4_HC as u32,
                    };
                    let c = next_enc.cmd_ptr();
                    gpu_select_kernel(c, KERNELS.moe_combine_inject);
                    gpu_bind_buffer(c, 0, &raw const WORK.pair_out, 0);
                    gpu_bind_buffer(c, 1, &raw const WORK.tok_pairs, 0);
                    gpu_bind_buffer(c, 2, &raw const WORK.sh_out, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.sh_gate, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.hc_inj, 0);
                    gpu_bind_buffer(c, 5, &raw const WORK.h, 0);
                    bind_val(c, 6, &comb_p);
                    gpu_run_kernel(
                        c,
                        (Q4_HIDDEN as u32).div_ceil(ELEM_THREADS),
                        m as u32,
                        1,
                        ELEM_THREADS,
                        1,
                        1,
                    );
                }

                if !resident_now && l + 1 < Q4_LAYERS {
                    // Tag the committed layer command buffer so `HELD` releases once it completes.
                    let seq = commit_enc(next_enc);
                    HELD_CMD = seq;
                    enc = Some(MetalConcurrentBackend::begin(GPU));
                } else {
                    enc = Some(next_enc);
                }
            }
        }

        // Final 4-stream hyper-connection mixer + untied `lm_head` projection (no separate final RMSNorm).
        let mut final_enc = enc.take().expect("encoder open");
        if logits_mode != LOGITS_NONE {
            encode_hc_mix(&mut final_enc, &wb.final_mixer, m, eps, false);
            let c = final_enc.cmd_ptr();
            if logits_mode == LOGITS_LAST {
                let x_off = (m - 1) * Q4_HIDDEN * size_of::<f32>();
                dispatch_linear(
                    c,
                    &raw const wb.lm_head,
                    &raw const WORK.mixed,
                    x_off,
                    &raw const WORK.logits,
                    0,
                    1,
                    Q4_VOCAB,
                    Q4_HIDDEN,
                    false,
                );
            } else {
                dispatch_linear(
                    c,
                    &raw const wb.lm_head,
                    &raw const WORK.mixed,
                    0,
                    &raw const WORK.logits,
                    0,
                    m,
                    Q4_VOCAB,
                    Q4_HIDDEN,
                    false,
                );
            }
        }
        let end_seq = commit_enc(final_enc);
        if HELD.n > 0 && HELD_CMD == 0 {
            HELD_CMD = end_seq;
        }
        gpu_wait_until_finished(GPU, end_seq);
        LAST_COMMITTED = 0;
        if fast_all_resident && record_routes {
            let all_rids = core::slice::from_raw_parts(
                WORK.route_ids.ptr.cast::<u32>(),
                Q4_LAYERS * m * Q4_TOPK,
            );
            for l in 0..Q4_LAYERS {
                let layer_base = l * m * Q4_TOPK;
                for r in 0..m {
                    for k in 0..Q4_TOPK {
                        LAST_ROUTE_IDS[r][l * Q4_TOPK + k] =
                            all_rids[layer_base + r * Q4_TOPK + k] as u16;
                        LAST_ROUTE_SRCS[r][l * Q4_TOPK + k] = ROUTE_SRC_MEMORY;
                    }
                    LAST_ROUTE_STEP[r][l] = LAST_ROUTE_STEPS;
                }
            }
        }
        if let Some(ref mut sv) = staged_vis {
            sv.free();
        }
        release_held_experts();

        if save_verify_stash {
            ptr::copy_nonoverlapping(WORK.h.ptr, WORK.verify_hidden.ptr, m * LAST_HIDDEN_BYTES);
        } else if ACTIVE_DRAFTS > 0 && write_state && !is_batch {
            let s = states[0];
            if (*s).has_mtp != 0 {
                ptr::copy_nonoverlapping(
                    WORK.h.ptr.add((m - 1) * LAST_HIDDEN_BYTES),
                    (*s).last_hidden.ptr,
                    LAST_HIDDEN_BYTES,
                );
            }
        }

        if write_state {
            if is_batch {
                for i in 0..m {
                    (*states[i]).pos = positions[i] + 1;
                }
            } else {
                (*states[0]).pos = positions[m - 1] + 1;
            }
        }

        if !store.is_null() {
            if !is_decode_stat {
                expert_store_set_prompt_layer(store, -1);
                PREFILL_LAYER_NOW = 0;
            }
            let after_counts = *expert_store_counts(store);
            let dst_counts = if is_decode_stat {
                &raw mut DECODE_STORE_COUNTS
            } else {
                &raw mut PREFILL_STORE_COUNTS
            };
            add_store_delta(&mut *dst_counts, before_counts, after_counts);
        }
        true
    }
}

/// Loads the Qwen4-35B-A3B checkpoint through [`EngineModel::load_moe`], keeping experts and PLE streaming.
unsafe extern "C" fn q4_load(
    gpu: *mut Gpu,
    work_mem: *mut MemorySlot,
    dir: *const c_char,
    options: *const Options,
) -> c_int {
    if gpu.is_null() || work_mem.is_null() || dir.is_null() || options.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies live `gpu`, `work_mem`, `dir`, and `options` on the engine thread.
    unsafe {
        let slot = static_mut(&raw mut LIVE_ENGINE_MODEL);
        if slot.is_none() {
            let path = Path::new(OsStr::from_bytes(CStr::from_ptr(dir).to_bytes()));
            let open_opts = wrapper::Qwen4OpenOptions {
                gpu,
                work: work_mem,
                options: *options,
            };
            let Ok(em) = EngineModel::<Qwen4Model>::open(path, &open_opts) else {
                return 0;
            };
            *slot = Some(em);
        }
        let em = slot.as_mut().expect("qwen4 live engine model opened");
        let Some(mut admission) = MemoryAccountAdmission::new((*work_mem).account) else {
            return 0;
        };
        c_int::from(em.load_moe(&mut admission, StoreBudget::Auto).is_ok())
    }
}

/// Returns the dense backbone weight slot, or null before load.
unsafe extern "C" fn q4_dense_weight_slot() -> *mut MemorySlot {
    // SAFETY: Reads static pointer set during initialization.
    unsafe {
        if TEXT_WEIGHTS_RAW.is_null() {
            ptr::null_mut()
        } else {
            weight_group_slot(TEXT_WEIGHTS_RAW)
        }
    }
}

/// Returns non-zero when the dense backbone weight group is resident.
unsafe extern "C" fn q4_is_loaded() -> c_int {
    // SAFETY: Reads static pointer set during initialization.
    unsafe {
        if TEXT_WEIGHTS_RAW.is_null() {
            0
        } else {
            memory_ready(weight_group_slot(TEXT_WEIGHTS_RAW))
        }
    }
}

/// Marks whether a request is currently running inside `ExpertStore`.
unsafe extern "C" fn q4_set_request_running(active: c_int) {
    // SAFETY: Forwards flag to live `ExpertStore`.
    unsafe {
        if !EXPERT_STORE_RAW.is_null() {
            expert_store_set_request_running(EXPERT_STORE_RAW, active);
        }
    }
}

/// Populates runtime counters for status endpoints and CLI summaries.
unsafe extern "C" fn q4_read_counters(out: *mut ModelCounters) {
    // SAFETY: Caller supplies a valid writable `ModelCounters`.
    unsafe {
        let mut c = ModelCounters {
            decode_rows: DECODE_ROWS,
            prefill_rows: PREFILL_ROWS,
            decode_seconds: DECODE_SECONDS,
            decode_gpu_seconds: DECODE_GPU_SECONDS,
            prefill_layer: PREFILL_LAYER_NOW,
            prefill_rows_now: PREFILL_ROWS_NOW,
            layers: Q4_LAYERS as c_int,
            dense_bytes: if TEXT_WEIGHTS_RAW.is_null() {
                0
            } else {
                weight_group_resident_bytes(TEXT_WEIGHTS_RAW)
            },
            required_bytes: REQUIRED_BYTES,
            decode: DECODE_STORE_COUNTS,
            prefill: PREFILL_STORE_COUNTS,
            experts: TOTAL_BACKBONE_EXPERTS as c_int,
            ..ModelCounters::default()
        };
        c.set_routed_geometry(Q4_ROUTED_GEOMETRY);
        if !EXPERT_STORE_RAW.is_null() {
            c.cache = *expert_store_counts(EXPERT_STORE_RAW);
            c.cache_bytes = expert_store_bytes(EXPERT_STORE_RAW);
            c.slot_bytes = expert_store_slot_bytes(EXPERT_STORE_RAW);
            c.cache_slots = expert_store_slot_count(EXPERT_STORE_RAW);
            c.mapped = expert_store_mapped_count(EXPERT_STORE_RAW);
            c.cap = expert_store_slot_limit(EXPERT_STORE_RAW);
            c.max_slots = expert_store_slot_maximum(EXPERT_STORE_RAW);
            let mut uncached_count = 0 as c_int;
            c.uncached_bytes =
                expert_store_bytes_without_slot(EXPERT_STORE_RAW, &raw mut uncached_count);
            c.uncached = uncached_count;
        }
        *out = c;
    }
}

/// Returns total bytes currently held in the routed expert store.
unsafe extern "C" fn q4_expert_store_bytes() -> u64 {
    // SAFETY: Reads initialized store metrics.
    unsafe {
        if EXPERT_STORE_RAW.is_null() {
            0
        } else {
            expert_store_bytes(EXPERT_STORE_RAW)
        }
    }
}

/// Writes the most recently executed prefill chunking plan into `out`.
unsafe extern "C" fn q4_read_last_plan(out: *mut ModelPlan) {
    // SAFETY: Caller supplies a valid writable `ModelPlan`.
    unsafe { *out = LAST_PLAN };
}

/// Returns Qwen4 vocabulary size (`248320`).
unsafe extern "C" fn q4_vocab_size() -> c_int {
    Q4_VOCAB as c_int
}

/// Returns maximum batched decode rows (`8`).
unsafe extern "C" fn q4_max_rows() -> c_int {
    Q4_MAX_BATCH_ROWS as c_int
}

/// Returns maximum speculative verification rows (`16`).
unsafe extern "C" fn q4_max_verify() -> c_int {
    Q4_MAX_VERIFY as c_int
}

/// Returns active MTP draft proposals per pass.
unsafe extern "C" fn q4_drafts_per_pass() -> c_int {
    // SAFETY: Reads `ACTIVE_DRAFTS` on the engine thread.
    unsafe { ACTIVE_DRAFTS as c_int }
}

/// Returns zero rewind margin because Qwen4 resumes prior positions from snapshots.
unsafe extern "C" fn q4_rewind_margin() -> c_int {
    0
}

/// Returns `-1` to tell the state cache that recurrent GDN states resume from snapshots only.
unsafe extern "C" fn q4_replay_rows(_k: c_int) -> c_int {
    -1
}

/// Returns non-zero when `token` is a stop token (`<|im_end|>` or `<|endoftext|>`).
pub(super) unsafe extern "C" fn q4_is_stop_token(token: c_int) -> c_int {
    c_int::from(Q4_STOP_TOKENS.contains(&token))
}

/// Allocates a fresh empty `Qwen4State` accounted inside `STATE_SLOT`.
pub(super) unsafe extern "C" fn q4_state_new() -> *mut ModelState {
    // SAFETY: `GPU` and `STATE_SLOT` are live once initialized.
    unsafe {
        let eos = static_ref(&raw const CONFIG)
            .as_ref()
            .map_or(Q4_EOS_ID, |c| c.eos_token_id);
        alloc_state(
            GPU,
            &raw mut STATE_SLOT,
            MAX_CTX,
            eos,
            ACTIVE_DRAFTS > 0,
            FP8_KV,
        )
        .cast::<ModelState>()
    }
}

/// Frees a `Qwen4State`.
pub(super) unsafe extern "C" fn q4_state_free(ms: *mut ModelState) {
    // SAFETY: Transfers unique ownership of `ms`.
    unsafe { free_state(ms.cast::<Qwen4State>()) };
}

/// Returns total byte cost of `ms` (or a new state if null) at `positions`.
unsafe extern "C" fn q4_state_bytes(ms: *const ModelState, positions: c_int) -> usize {
    // SAFETY: Delegates to `state::state_bytes`.
    unsafe {
        state_bytes(
            GPU,
            &raw mut STATE_SLOT,
            MAX_CTX,
            ACTIVE_DRAFTS > 0,
            FP8_KV,
            ms.cast::<Qwen4State>(),
            positions,
        )
    }
}

/// Returns incremental bytes required to fork `positions` up to `target_positions`.
unsafe extern "C" fn q4_state_copy_bytes(
    src: *const ModelState,
    positions: c_int,
    target_positions: c_int,
) -> usize {
    // SAFETY: Caller supplies a live `src`.
    unsafe { state_copy_bytes(src.cast::<Qwen4State>(), positions, target_positions) }
}

/// Forks immutable prefix KV pages and rolling state before `positions` from `src` to `dst`.
unsafe extern "C" fn q4_state_copy(dst: *mut ModelState, src: *const ModelState, positions: c_int) {
    // SAFETY: Syncs in-flight GPU work before touching shared page tables and buffers.
    unsafe {
        model_sync();
        copy_state(
            dst.cast::<Qwen4State>(),
            src.cast::<Qwen4State>(),
            positions,
        );
    }
}

/// Captures a rolling state snapshot at `pos` with optional logits.
unsafe extern "C" fn q4_snapshot_take(
    ms: *mut ModelState,
    pos: c_int,
    logits: *const c_float,
) -> *mut ModelSnapshot {
    // SAFETY: Syncs in-flight GPU work before reading GPU rolling state buffers.
    unsafe {
        model_sync();
        take_snapshot(&raw mut STATE_SLOT, ms.cast::<Qwen4State>(), pos, logits)
            .cast::<ModelSnapshot>()
    }
}

/// Restores a rolling state snapshot into `ms`.
unsafe extern "C" fn q4_snapshot_restore(ms: *mut ModelState, snap: *const ModelSnapshot) {
    // SAFETY: Syncs in-flight GPU work before overwriting GPU rolling state buffers.
    unsafe {
        model_sync();
        restore_snapshot(ms.cast::<Qwen4State>(), snap.cast::<Qwen4Snapshot>());
    }
}

/// Frees a rolling state snapshot.
pub(super) unsafe extern "C" fn q4_snapshot_free(snap: *mut ModelSnapshot) {
    // SAFETY: Releases host buffers back to `STATE_SLOT`.
    unsafe { free_snapshot(&raw mut STATE_SLOT, snap.cast::<Qwen4Snapshot>()) };
}

/// Returns byte size of a rolling state snapshot with or without logits.
unsafe extern "C" fn q4_snapshot_bytes(with_logits: c_int) -> usize {
    // SAFETY: Reads `ACTIVE_DRAFTS` on the engine thread.
    unsafe { snapshot_total_bytes(ACTIVE_DRAFTS > 0, with_logits != 0) }
}

/// Returns a snapshot's saved logits pointer, or null when absent.
pub(super) unsafe extern "C" fn q4_snapshot_logits(snap: *const ModelSnapshot) -> *const c_float {
    // SAFETY: Caller supplies a live `Qwen4Snapshot`.
    unsafe { (*snap.cast::<Qwen4Snapshot>()).logits }
}

/// Exports paged KV and compressed indexer key regions for state-file I/O.
unsafe extern "C" fn q4_write_state_regions(
    ms: *mut ModelState,
    positions: c_int,
    _capacity: c_int,
    prepare: c_int,
    out: *mut StateRegion,
) -> c_int {
    // SAFETY: Syncs in-flight GPU work when mutating page tables.
    unsafe {
        if prepare != 0 {
            model_sync();
        }
        state::write_state_regions(ms, positions, prepare, ACTIVE_DRAFTS > 0, FP8_KV, out)
    }
}

/// Exports rolling snapshot byte parts and integer metadata for state-file I/O.
unsafe extern "C" fn q4_write_snapshot_parts(
    snap: *mut ModelSnapshot,
    ms: *mut ModelState,
    pos: c_int,
    parts: *mut SnapshotPart,
    meta: *mut i32,
    nmeta: *mut c_int,
) -> c_int {
    // SAFETY: Syncs GPU when reading directly from live `ms`.
    unsafe {
        if snap.is_null() && !ms.is_null() {
            model_sync();
        }
        state::write_snapshot_parts(snap, ms, pos, parts, meta, nmeta)
    }
}

/// Allocates an empty snapshot matching restored metadata header `meta[..nmeta]`.
unsafe extern "C" fn q4_snapshot_new_empty(
    meta: *const i32,
    nmeta: c_int,
    with_logits: c_int,
) -> *mut ModelSnapshot {
    // SAFETY: `STATE_SLOT` is live once initialized.
    unsafe {
        let eos = static_ref(&raw const CONFIG)
            .as_ref()
            .map_or(Q4_EOS_ID, |c| c.eos_token_id);
        alloc_empty_snapshot(
            &raw mut STATE_SLOT,
            ACTIVE_DRAFTS > 0,
            eos,
            meta,
            nmeta,
            with_logits,
        )
        .cast::<ModelSnapshot>()
    }
}

/// Updates `ple_ctx` from the last two tokens before `pos` when callers rebuild history.
unsafe extern "C" fn q4_set_history(ms: *mut ModelState, tokens: *const c_int, pos: c_int) {
    if ms.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `tokens` holds at least `pos` valid token IDs when `pos > 0`.
    unsafe {
        let s = ms.cast::<Qwen4State>();
        let eos = static_ref(&raw const CONFIG)
            .as_ref()
            .map_or(Q4_EOS_ID, |c| c.eos_token_id);
        let media = active_prefill_media();
        let p = pos.max(0) as usize;
        (*s).ple_ctx = if p == 0 || tokens.is_null() {
            [eos, eos]
        } else if p == 1 {
            [eos, resolve_ple_token(*tokens, 0, media)]
        } else {
            [
                resolve_ple_token(*tokens.add(p - 2), (p - 2) as c_int, media),
                resolve_ple_token(*tokens.add(p - 1), (p - 1) as c_int, media),
            ]
        };
    }
}

/// Runs chunked prompt prefill over `tokens[from..n]` and returns logits for token `n - 1`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn q4_prefill(
    ms: *mut ModelState,
    tokens: *const c_int,
    n: c_int,
    from: c_int,
    _replay: c_int,
    capture_at: c_int,
    snap_out: *mut *mut ModelSnapshot,
    all_logits_out: *mut c_float,
    wait: *const PassWait,
) -> *const c_float {
    if ms.is_null() || tokens.is_null() || n <= 0 || from < 0 || from >= n {
        return ptr::null();
    }
    // SAFETY: Caller guarantees `tokens[..n]` and live `ms`.
    unsafe {
        let s = ms.cast::<Qwen4State>();
        let eos = static_ref(&raw const CONFIG)
            .as_ref()
            .map_or(Q4_EOS_ID, |c| c.eos_token_id);
        let tok_slice = core::slice::from_raw_parts(tokens, n as usize);

        if from == 0 {
            model_sync();
            reset_rolling_state(s, eos);
        } else if (*s).pos != from {
            q4_set_history(ms, tokens, from);
            (*s).pos = from;
        }

        if state_needs_kv_sync(s, from, n - from) {
            model_sync();
        }
        if !state_prepare_kv_write(s, from, n - from) {
            return ptr::null();
        }

        let total_rows = (n - from) as usize;
        let media = active_prefill_media();
        let (full_mrope, final_delta) = if media.is_empty() {
            (None, (*s).mrope_delta)
        } else {
            let (coords, delta) =
                compute_mrope_range(from as usize, total_rows, (*s).mrope_delta, media);
            (Some(coords), delta)
        };
        let mut cursor = from as usize;
        let end_all = n as usize;
        let mut chunks_run = 0 as c_int;
        let mut pos_buf = Vec::new();
        PREFILL_ROWS_NOW = total_rows as c_int;

        while cursor < end_all {
            if is_shutdown_requested() {
                PREFILL_ROWS_NOW = 0;
                return ptr::null();
            }
            if !wait.is_null() {
                pass_wait(wait);
            }
            let mut limit = end_all - cursor;
            if !all_logits_out.is_null() {
                // Keep per-chunk full-vocab logits buffer bounded (<= 16 MiB).
                limit = limit.min(Q4_MAX_VERIFY);
            }
            let want_capture = capture_at > cursor as c_int && (capture_at as usize) <= end_all;
            if want_capture {
                let cap_end = capture_at as usize;
                if cap_end - cursor < limit {
                    limit = cap_end - cursor;
                }
            }
            let mut want = limit.clamp(1, Q4_PREFILL_CHUNK);
            let mut ran = false;
            loop {
                let Some(em) = static_mut(&raw mut LIVE_ENGINE_MODEL).as_mut() else {
                    PREFILL_ROWS_NOW = 0;
                    return ptr::null();
                };
                let Some(mut admission) = MemoryAccountAdmission::new((*WORK_SLOT).account) else {
                    PREFILL_ROWS_NOW = 0;
                    return ptr::null();
                };
                let want_rows = PassRows::new(want).expect("non-zero prefill chunk");
                let Ok(pass_guard) = em.prepare_moe_pass(&mut admission, want_rows, true) else {
                    PREFILL_ROWS_NOW = 0;
                    return ptr::null();
                };
                let step = pass_guard.rows().get();
                let chunk_end = cursor + step;
                let is_last = chunk_end == end_all;
                let is_cap = want_capture && chunk_end == capture_at as usize;
                let mode = if !all_logits_out.is_null() {
                    LOGITS_ALL
                } else if is_last {
                    LOGITS_LAST
                } else {
                    LOGITS_NONE
                };
                pos_buf.clear();
                for p in cursor..chunk_end {
                    pos_buf.push(p as c_int);
                }
                let chunk_mrope = full_mrope
                    .as_deref()
                    .map(|all| &all[cursor - (from as usize)..chunk_end - (from as usize)]);
                let ok = run_forward(
                    &[s],
                    &tok_slice[cursor..chunk_end],
                    &pos_buf,
                    false,
                    true,
                    true,
                    false,
                    mode,
                    false,
                    chunk_mrope,
                    media,
                );
                // Dropping `pass_guard` unconditionally runs `age_and_resize()` on `ExpertStore`.
                drop(pass_guard);
                if ok {
                    if !all_logits_out.is_null() {
                        ptr::copy_nonoverlapping(
                            WORK.logits.ptr.cast::<f32>(),
                            all_logits_out.add((cursor - (from as usize)) * Q4_VOCAB),
                            step * Q4_VOCAB,
                        );
                    }
                    if ACTIVE_DRAFTS > 0 && (*s).has_mtp != 0 {
                        let mtp_end = chunk_end.min(end_all.saturating_sub(1));
                        if mtp_end > cursor {
                            let mtp_rows = mtp_end - cursor;
                            if !state_prepare_mtp_kv_write(s, cursor as c_int, mtp_rows as c_int) {
                                PREFILL_ROWS_NOW = 0;
                                return ptr::null();
                            }
                            let mtp_mrope = full_mrope.as_deref().map(|all| {
                                &all[cursor - (from as usize)..mtp_end - (from as usize)]
                            });
                            mtp_store_kv_from_work_h(
                                s,
                                &tok_slice[cursor + 1..mtp_end + 1],
                                cursor as c_int,
                                mtp_mrope,
                                media,
                            );
                        }
                    }
                    if is_cap && !snap_out.is_null() {
                        if let Some(ref coords) = full_mrope {
                            let upto = chunk_end - (from as usize);
                            if let Some(max_r) = coords[..upto]
                                .iter()
                                .map(|v| v[0].max(v[1]).max(v[2]))
                                .max()
                            {
                                (*s).mrope_delta = max_r + 1 - (chunk_end as i32);
                            }
                        }
                        let snap_logits = if is_last {
                            let lg_off = if mode == LOGITS_ALL {
                                (step - 1) * Q4_VOCAB
                            } else {
                                0
                            };
                            WORK.logits.ptr.cast::<f32>().add(lg_off).cast_const()
                        } else {
                            ptr::null()
                        };
                        *snap_out =
                            take_snapshot(&raw mut STATE_SLOT, s, chunk_end as c_int, snap_logits)
                                .cast::<ModelSnapshot>();
                    }
                    cursor = chunk_end;
                    chunks_run += 1;
                    PREFILL_ROWS += step as u64;
                    ran = true;
                    break;
                }
                if step <= 1 {
                    break;
                }
                want = (step / 2).max(1);
            }
            if !ran {
                PREFILL_ROWS_NOW = 0;
                return ptr::null();
            }
        }

        (*s).mrope_delta = final_delta;
        PREFILL_ROWS_NOW = 0;
        LAST_PLAN = ModelPlan {
            chunks: chunks_run,
            tokens: total_rows as c_int,
            decoder_tokens: total_rows as c_int,
            ced_applied: 0,
            prune_applied: 0,
            prefix_tokens: from,
        };
        if !all_logits_out.is_null() {
            all_logits_out.add((total_rows - 1) * Q4_VOCAB).cast_const()
        } else {
            WORK.logits.ptr.cast::<c_float>().cast_const()
        }
    }
}

/// Runs one batched single-token decode pass across `m` (`1..=8`) sequences.
pub(super) unsafe extern "C" fn q4_decode_rows(
    states_raw: *const *mut ModelState,
    tokens_raw: *const c_int,
    pos_raw: *const c_int,
    m: c_int,
) -> *const c_float {
    let m_u = m as usize;
    if states_raw.is_null()
        || tokens_raw.is_null()
        || pos_raw.is_null()
        || m_u == 0
        || m_u > Q4_MAX_BATCH_ROWS
    {
        return ptr::null();
    }
    // SAFETY: Caller supplies `m` live states, token IDs, and sequence positions.
    unsafe {
        let mut states = [ptr::null_mut::<Qwen4State>(); Q4_MAX_BATCH_ROWS];
        let tokens = core::slice::from_raw_parts(tokens_raw, m_u);
        let positions = core::slice::from_raw_parts(pos_raw, m_u);
        let mut need_sync = false;
        for i in 0..m_u {
            let s = (*states_raw.add(i)).cast::<Qwen4State>();
            states[i] = s;
            if state_needs_kv_sync(s, positions[i], 1) {
                need_sync = true;
            }
        }
        if need_sync {
            model_sync();
        }
        for i in 0..m_u {
            if !state_prepare_kv_write(states[i], positions[i], 1) {
                return ptr::null();
            }
            if ACTIVE_DRAFTS > 0
                && (*states[i]).has_mtp != 0
                && positions[i] >= 1
                && !state_prepare_mtp_kv_write(states[i], positions[i] - 1, 1)
            {
                return ptr::null();
            }
        }
        let Some(em) = static_mut(&raw mut LIVE_ENGINE_MODEL).as_mut() else {
            return ptr::null();
        };
        let Some(mut admission) = MemoryAccountAdmission::new((*WORK_SLOT).account) else {
            return ptr::null();
        };
        let req_rows = PassRows::new(m_u).expect("non-zero decode batch");
        let Ok(_pass_guard) = em.prepare_moe_pass(&mut admission, req_rows, false) else {
            return ptr::null();
        };

        if ACTIVE_DRAFTS > 0 {
            if !ensure_work(m_u, m_u) {
                return ptr::null();
            }
            model_sync();
            for i in 0..m_u {
                if (*states[i]).has_mtp != 0 && positions[i] >= 1 {
                    ptr::copy_nonoverlapping(
                        (*states[i]).last_hidden.ptr,
                        WORK.h.ptr,
                        LAST_HIDDEN_BYTES,
                    );
                    mtp_store_kv_from_work_h(
                        states[i],
                        &tokens[i..i + 1],
                        positions[i] - 1,
                        None,
                        &[],
                    );
                }
            }
        }

        let t0 = monotonic_seconds();
        let g0 = gpu_times(GPU).busy_seconds;
        let ok = run_forward(
            &states[..m_u],
            tokens,
            positions,
            true,
            true,
            true,
            false,
            LOGITS_ALL,
            true,
            None,
            &[],
        );
        let dt = (monotonic_seconds() - t0).max(0.0);
        let dg = (gpu_times(GPU).busy_seconds - g0).max(0.0);
        if !ok {
            return ptr::null();
        }
        if ACTIVE_DRAFTS > 0 {
            for (i, &st) in states.iter().enumerate().take(m_u) {
                if (*st).has_mtp != 0 {
                    ptr::copy_nonoverlapping(
                        WORK.h.ptr.add(i * LAST_HIDDEN_BYTES),
                        (*st).last_hidden.ptr,
                        LAST_HIDDEN_BYTES,
                    );
                }
            }
        }
        DECODE_ROWS += m_u as u64;
        DECODE_SECONDS += dt;
        DECODE_GPU_SECONDS += dg;
        WORK.logits.ptr.cast::<c_float>().cast_const()
    }
}

/// Evaluates `m` (`1..=16`) sequential speculative verification rows from `pos` without committing rolling state.
pub(super) unsafe extern "C" fn q4_verify(
    ms: *mut ModelState,
    tokens_raw: *const c_int,
    m: c_int,
    pos: c_int,
) -> *const c_float {
    let m_u = m as usize;
    if ms.is_null() || tokens_raw.is_null() || m_u == 0 || m_u > Q4_MAX_VERIFY {
        return ptr::null();
    }
    // SAFETY: Leaves `gdn_conv`, `gdn_ssm`, `ple_conv`, `idx_tail_*`, and `ple_ctx` untouched
    // at `pos`, stashing exact layer inputs so `q4_accept` commits `accepted` rows in one pass.
    unsafe {
        let s = ms.cast::<Qwen4State>();
        if state_needs_kv_sync(s, pos, m) {
            model_sync();
        }
        if !state_prepare_kv_write(s, pos, m) {
            return ptr::null();
        }
        let Some(em) = static_mut(&raw mut LIVE_ENGINE_MODEL).as_mut() else {
            return ptr::null();
        };
        let Some(mut admission) = MemoryAccountAdmission::new((*WORK_SLOT).account) else {
            return ptr::null();
        };
        let req_rows = PassRows::new(m_u).expect("non-zero verify batch");
        let Ok(_pass_guard) = em.prepare_moe_pass(&mut admission, req_rows, false) else {
            return ptr::null();
        };
        let tokens = core::slice::from_raw_parts(tokens_raw, m_u);
        let mut positions = [0 as c_int; Q4_MAX_VERIFY];
        for (i, slot) in positions[..m_u].iter_mut().enumerate() {
            *slot = pos + (i as c_int);
        }

        let t0 = monotonic_seconds();
        let g0 = gpu_times(GPU).busy_seconds;
        let ok = run_forward(
            &[s],
            tokens,
            &positions[..m_u],
            false,
            true,
            false,
            true,
            LOGITS_ALL,
            true,
            None,
            &[],
        );
        let dt = (monotonic_seconds() - t0).max(0.0);
        let dg = (gpu_times(GPU).busy_seconds - g0).max(0.0);
        if !ok {
            return ptr::null();
        }
        WORK.verify_state = s;
        WORK.verify_pos = pos;
        WORK.verify_count = m_u;
        DECODE_SECONDS += dt;
        DECODE_GPU_SECONDS += dg;
        WORK.logits.ptr.cast::<c_float>().cast_const()
    }
}

/// Commits the first `accepted` verified rows into `ms` in a single parallel GPU dispatch group.
pub(super) unsafe extern "C" fn q4_accept(
    ms: *mut ModelState,
    tokens_raw: *const c_int,
    accepted: c_int,
    pos: c_int,
) {
    let s = ms.cast::<Qwen4State>();
    let n_u = accepted as usize;
    // SAFETY: Validates pending verify record on the engine thread and advances rolling buffers once.
    unsafe {
        let vc = WORK.verify_count;
        let vp = WORK.verify_pos;
        if s != WORK.verify_state || pos != vp || n_u == 0 || n_u > vc {
            die_msg(&format!(
                "qwen4: invalid accept (accepted={accepted}, verify_count={vc}, pos={pos}, verify_pos={vp})"
            ));
        }
        let wb = static_ref(&raw const WEIGHTS)
            .as_ref()
            .expect("weights loaded");
        let cfg = static_ref(&raw const CONFIG)
            .as_ref()
            .expect("config loaded");
        let ple = static_ref(&raw const PLE_CACHE)
            .as_ref()
            .expect("ple cache loaded");

        model_sync();
        let tokens = core::slice::from_raw_parts(tokens_raw, n_u);
        let mut dummy_rows = [0i64; Q4_MAX_VERIFY * Q4_PLE_HEADS];
        (*s).ple_ctx =
            ple.meta
                .compute_ngram_ids((*s).ple_ctx, tokens, &mut dummy_rows[..n_u * Q4_PLE_HEADS]);

        // Populate a single GPU pointer table for all 30 GDN convs, 10 QSA page tables, and 10 tails.
        let p_sl = core::slice::from_raw_parts_mut(
            WORK.verify_ptrs.ptr.cast::<u64>(),
            Q4_GDN_LAYERS + 3 * Q4_QSA_LAYERS + 1,
        );
        let ple_ptr_off = 0usize;
        p_sl[ple_ptr_off] = buf_addr(&(*s).ple_conv);
        let gdn_conv_base = 1usize;
        for gi in 0..Q4_GDN_LAYERS {
            p_sl[gdn_conv_base + gi] =
                buf_addr(&(*s).gdn_conv) + ((gi * GDN_CONV_LAYER_BYTES) as u64);
        }
        let qsa_pt_base = gdn_conv_base + Q4_GDN_LAYERS;
        let qsa_tk_base = qsa_pt_base + Q4_QSA_LAYERS;
        let qsa_tp_base = qsa_tk_base + Q4_QSA_LAYERS;
        for qi in 0..Q4_QSA_LAYERS {
            p_sl[qsa_pt_base + qi] = buf_addr(&(*s).kv[qi].gpu_addrs);
            p_sl[qsa_tk_base + qi] =
                buf_addr(&(*s).idx_tail_k) + ((qi * IDX_TAIL_K_LAYER_BYTES) as u64);
            p_sl[qsa_tp_base + qi] =
                buf_addr(&(*s).idx_tail_pos) + ((qi * IDX_TAIL_POS_LAYER_BYTES) as u64);
        }

        let t0 = monotonic_seconds();
        let g0 = gpu_times(GPU).busy_seconds;
        let mut enc = MetalConcurrentBackend::begin(GPU);

        // Step 1: update layer-1 PLE conv, all 30 GDN convs (in-place into verify_gdn_qkv), and all 10 QSA tails in parallel.
        enc.parallel(|scope| {
            let c = scope.encoder_mut().raw_mut();
            let pcp = Q4PleConvParam {
                rows: n_u as u32,
                channels: Q4_HC_HIDDEN as u32,
                is_batch: 0,
                write_state: 1,
            };
            gpu_select_kernel(c, KERNELS.ple_conv_add);
            gpu_bind_buffer(c, 0, &raw const WORK.verify_dummy_h, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.verify_dummy_h, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.verify_ple_gn, 0);
            gpu_bind_buffer(c, 3, &raw const wb.ple.conv1d, 0);
            gpu_bind_buffer(
                c,
                4,
                &raw const WORK.verify_ptrs,
                ple_ptr_off * size_of::<u64>(),
            );
            bind_val(c, 5, &pcp);
            gpu_run_kernel(
                c,
                (Q4_HC_HIDDEN as u32).div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            let gcp = Q4GdnConvParam {
                rows: n_u as u32,
                channels: Q4_GDN_CONV_DIM as u32,
                is_batch: 0,
                write_state: 1,
            };
            for gi in 0..Q4_GDN_LAYERS {
                let qoff = gi * Q4_MAX_VERIFY * Q4_GDN_CONV_DIM * size_of::<f32>();
                gpu_select_kernel(c, KERNELS.gdn_conv_silu);
                gpu_bind_buffer(c, 0, &raw const WORK.verify_gdn_qkv, qoff);
                gpu_bind_buffer(c, 1, &raw const WORK.verify_gdn_qkv, qoff);
                gpu_bind_buffer(c, 2, &raw const wb.gdn[gi].conv1d, 0);
                gpu_bind_buffer(
                    c,
                    3,
                    &raw const WORK.verify_ptrs,
                    (gdn_conv_base + gi) * size_of::<u64>(),
                );
                bind_val(c, 4, &gcp);
                gpu_run_kernel(
                    c,
                    (Q4_GDN_CONV_DIM as u32).div_ceil(ELEM_THREADS),
                    1,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
            }

            let ip = Q4IdxPrepParam {
                rows: n_u as u32,
                is_batch: 0,
                eps: cfg.rms_norm_eps,
                write_tail: 1,
                ik_bf_off: active_ik_bf_off(FP8_KV),
            };
            for qi in 0..Q4_QSA_LAYERS {
                let ioff = qi * Q4_MAX_VERIFY * Q4_IDX_QK_DIM * size_of::<f32>();
                gpu_select_kernel(c, KERNELS.idx_k_compress);
                gpu_bind_buffer(c, 0, &raw const WORK.verify_idx_iqk, ioff);
                gpu_bind_buffer(c, 1, &raw const wb.qsa[qi].index_k_norm, 0);
                gpu_bind_buffer(c, 2, &raw const wb.inv_freq, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.verify_mrope, 0);
                gpu_bind_buffer(c, 4, &raw const WORK.verify_positions, 0);
                gpu_bind_buffer(
                    c,
                    5,
                    &raw const WORK.verify_ptrs,
                    (qsa_pt_base + qi) * size_of::<u64>(),
                );
                gpu_bind_buffer(
                    c,
                    6,
                    &raw const WORK.verify_ptrs,
                    (qsa_tk_base + qi) * size_of::<u64>(),
                );
                gpu_bind_buffer(
                    c,
                    7,
                    &raw const WORK.verify_ptrs,
                    (qsa_tp_base + qi) * size_of::<u64>(),
                );
                bind_val(c, 8, &ip);
                gpu_run_kernel(c, 1, 1, 1, IDX_THREADS, 1, 1);
            }
        });

        // Step 2: advance all 30 GDN recurrent matrices `S` in parallel across the `n_u` accepted rows.
        enc.parallel(|scope| {
            let c = scope.encoder_mut().raw_mut();
            let vp = Q4GdnVerifyParam {
                rows: n_u as u32,
                write_state: 1,
            };
            for gi in 0..Q4_GDN_LAYERS {
                let qoff = gi * Q4_MAX_VERIFY * Q4_GDN_CONV_DIM * size_of::<f32>();
                let aboff = gi * Q4_MAX_VERIFY * Q4_GDN_VH * size_of::<f32>();
                gpu_select_kernel(c, KERNELS.gdn_recurrent_seq);
                gpu_bind_buffer(c, 0, &raw const WORK.verify_gdn_qkv, qoff);
                gpu_bind_buffer(c, 1, &raw const WORK.verify_gdn_a, aboff);
                gpu_bind_buffer(c, 2, &raw const WORK.verify_gdn_b, aboff);
                gpu_bind_buffer(c, 3, &raw const wb.gdn[gi].a_log, 0);
                gpu_bind_buffer(c, 4, &raw const wb.gdn[gi].dt_bias, 0);
                gpu_bind_buffer(c, 5, &raw const (*s).gdn_ssm, gi * GDN_SSM_LAYER_BYTES);
                gpu_bind_buffer(c, 6, &raw const WORK.gdn_out, 0);
                bind_val(c, 7, &vp);
                gpu_run_kernel(c, (Q4_GDN_VH as u32) * GDN_V_TILES, 1, 1, GDN_THREADS, 1, 1);
            }
        });

        let seq = commit_enc(enc);
        gpu_wait_until_finished(GPU, seq);
        LAST_COMMITTED = 0;

        if ACTIVE_DRAFTS > 0 && (*s).has_mtp != 0 && !(*s).last_hidden.obj.is_null() {
            if pos >= 1 && state_prepare_mtp_kv_write(s, pos - 1, accepted) {
                // Pair row 0 with prior `last_hidden` (`pos - 1`), rows `1..n_u` with `verify_hidden[0..n_u-1]`.
                ptr::copy_nonoverlapping((*s).last_hidden.ptr, WORK.h.ptr, LAST_HIDDEN_BYTES);
                if n_u > 1 {
                    ptr::copy_nonoverlapping(
                        WORK.verify_hidden.ptr,
                        WORK.h.ptr.add(LAST_HIDDEN_BYTES),
                        (n_u - 1) * LAST_HIDDEN_BYTES,
                    );
                }
                mtp_store_kv_from_work_h(s, tokens, pos - 1, None, &[]);
            }
            ptr::copy_nonoverlapping(
                WORK.verify_hidden.ptr.add((n_u - 1) * LAST_HIDDEN_BYTES),
                (*s).last_hidden.ptr,
                LAST_HIDDEN_BYTES,
            );
        }
        (*s).pos = pos + accepted;
        WORK.verify_state = ptr::null_mut();
        WORK.verify_pos = -1;
        WORK.verify_count = 0;

        DECODE_ROWS += n_u as u64;
        DECODE_SECONDS += (monotonic_seconds() - t0).max(0.0);
        DECODE_GPU_SECONDS += (gpu_times(GPU).busy_seconds - g0).max(0.0);
    }
}

/// Encodes MTP input fusion: `WORK.h[0..m] <- fc_emb(norm(embed(next_tok))) + fc_hid(norm(WORK.h[0..m]))`.
unsafe fn encode_mtp_input_fuse(
    enc: &mut ConcurrentCommandEncoder<MetalConcurrentBackend>,
    wb: &BackboneWeights,
    m: usize,
    eps: f32,
    staged_vis: Option<&StagedVision>,
) {
    // SAFETY: `WORK` buffers hold at least `m` rows; `WORK.ids[0..m]` holds `next_tok`.
    unsafe {
        let mw = &wb.mtp;
        enc.parallel(|scope| {
            let c = scope.encoder_mut().raw_mut();
            let ep = Q4EmbedParam {
                rows: m as u32,
                dim: Q4_HIDDEN as u32,
                hc: 1,
            };
            gpu_select_kernel(c, KERNELS.embed_repeat);
            gpu_bind_buffer(c, 0, &raw const wb.embed_tokens, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.ids, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.ple_v, 0);
            bind_val(c, 3, &ep);
            gpu_run_kernel(
                c,
                (Q4_HIDDEN as u32).div_ceil(ELEM_THREADS),
                m as u32,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            dispatch_rmsnorm(
                c,
                &raw const WORK.h,
                &raw const mw.pre_fc_norm_hid,
                &raw const WORK.h_norm,
                m,
                Q4_HC,
                Q4_HIDDEN,
                eps,
            );
        });
        if let Some(sv) = staged_vis {
            dispatch_vision_scatter(enc.cmd_ptr(), sv, &raw const WORK.ple_v, 1);
        }
        dispatch_rmsnorm(
            enc.cmd_ptr(),
            &raw const WORK.ple_v,
            &raw const mw.pre_fc_norm_emb,
            &raw const WORK.ple_v,
            m,
            1,
            Q4_HIDDEN,
            eps,
        );
        enc.parallel(|scope| {
            let c = scope.encoder_mut().raw_mut();
            dispatch_linear(
                c,
                &raw const mw.fc_emb,
                &raw const WORK.ple_v,
                0,
                &raw const WORK.ple_emb,
                0,
                m,
                Q4_HIDDEN,
                Q4_HIDDEN,
                true,
            );
            dispatch_linear(
                c,
                &raw const mw.fc_hid,
                &raw const WORK.h_norm,
                0,
                &raw const WORK.ple_a,
                0,
                m * Q4_HC,
                Q4_HIDDEN,
                Q4_HIDDEN,
                true,
            );
        });
        let cp = Q4MtpCombineParam {
            rows: m as u32,
            dim: Q4_HIDDEN as u32,
            hc: Q4_HC as u32,
        };
        let c = enc.cmd_ptr();
        gpu_select_kernel(c, KERNELS.mtp_combine);
        gpu_bind_buffer(c, 0, &raw const WORK.ple_emb, 0);
        gpu_bind_buffer(c, 1, &raw const WORK.ple_a, 0);
        gpu_bind_buffer(c, 2, &raw const WORK.h, 0);
        bind_val(c, 3, &cp);
        gpu_run_kernel(
            c,
            (Q4_HIDDEN as u32).div_ceil(ELEM_THREADS),
            m as u32,
            1,
            ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Populates `s.mtp_kv` and `s.mtp_tail_*` for `start_pos..start_pos + next_tokens.len()`
/// using pre-final-mixer 4-stream hidden states currently stored in `WORK.h`.
unsafe fn mtp_store_kv_from_work_h(
    s: *mut Qwen4State,
    next_tokens: &[c_int],
    start_pos: c_int,
    mrope_override: Option<&[[i32; 4]]>,
    media: &[Media],
) {
    let m = next_tokens.len();
    if m == 0 {
        return;
    }
    // SAFETY: Caller synced GPU and prepared `s.mtp_kv` for `[start_pos, start_pos + m)`.
    unsafe {
        let cfg = static_ref(&raw const CONFIG)
            .as_ref()
            .expect("config loaded");
        let wb = static_ref(&raw const WEIGHTS)
            .as_ref()
            .expect("weights loaded");
        let eps = cfg.rms_norm_eps;
        let mw = &wb.mtp;
        let delta = (*s).mrope_delta;

        ptr::copy_nonoverlapping(next_tokens.as_ptr(), WORK.ids.ptr.cast::<c_int>(), m);
        let pos_dst = core::slice::from_raw_parts_mut(WORK.positions.ptr.cast::<c_int>(), m);
        let mp_dst =
            core::slice::from_raw_parts_mut(WORK.mrope_pos.ptr.cast::<i32>(), m * MROPE_STRIDE);
        for (i, pos_slot) in pos_dst.iter_mut().enumerate() {
            let p = start_pos + (i as c_int);
            *pos_slot = p;
            if let Some(coords) = mrope_override {
                mp_dst[i * MROPE_STRIDE..(i + 1) * MROPE_STRIDE].copy_from_slice(&coords[i]);
            } else {
                let rp = p + delta;
                mp_dst[i * MROPE_STRIDE] = rp;
                mp_dst[i * MROPE_STRIDE + 1] = rp;
                mp_dst[i * MROPE_STRIDE + 2] = rp;
                mp_dst[i * MROPE_STRIDE + 3] = 0;
            }
        }
        let next_positions: Vec<c_int> = if !media.is_empty() && next_tokens.iter().any(|&t| t < 0)
        {
            (0..m).map(|i| start_pos + 1 + (i as c_int)).collect()
        } else {
            Vec::new()
        };
        let mut staged_vis = if next_positions.is_empty() {
            None
        } else {
            stage_vision_scatter(next_tokens, &next_positions, media)
                .ok()
                .flatten()
        };

        let mut enc = MetalConcurrentBackend::begin(GPU);
        encode_mtp_input_fuse(&mut enc, wb, m, eps, staged_vis.as_ref());
        encode_hc_mix(&mut enc, &mw.attn_hc, m, eps, false);
        enc.parallel(|scope| {
            let c = scope.encoder_mut().raw_mut();
            dispatch_linear_3(
                c,
                &raw const WORK.mixed,
                &raw const mw.qsa.k_proj,
                &raw const WORK.k_raw,
                Q4_ATTN_KV_DIM,
                &raw const mw.qsa.v_proj,
                &raw const WORK.v_raw,
                Q4_ATTN_KV_DIM,
                &raw const mw.qsa.index_qk_proj,
                &raw const WORK.iqk_raw,
                Q4_IDX_QK_DIM,
                m,
                Q4_HIDDEN,
                true,
            );
        });

        let pt_addr = buf_addr(&(*s).mtp_kv.gpu_addrs);
        let tk_addr = buf_addr(&(*s).mtp_tail_k);
        let tp_addr = buf_addr(&(*s).mtp_tail_pos);
        let sp = Q4QsaStoreParam {
            rows: m as u32,
            is_batch: 0,
            eps,
            write_kv: 1,
        };
        let ip = Q4IdxPrepParam {
            rows: m as u32,
            is_batch: 0,
            eps,
            write_tail: 1,
            ik_bf_off: active_ik_bf_off(FP8_KV),
        };
        enc.parallel(|scope| {
            let c = scope.encoder_mut().raw_mut();
            gpu_select_kernel(
                c,
                if FP8_KV {
                    KERNELS.qsa_qk_store_fp8
                } else {
                    KERNELS.qsa_qk_store
                },
            );
            gpu_bind_buffer(c, 0, &raw const WORK.qkv_raw, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.k_raw, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.v_raw, 0);
            gpu_bind_buffer(c, 3, &raw const mw.qsa.q_norm, 0);
            gpu_bind_buffer(c, 4, &raw const mw.qsa.k_norm, 0);
            gpu_bind_buffer(c, 5, &raw const wb.inv_freq, 0);
            gpu_bind_buffer(c, 6, &raw const WORK.mrope_pos, 0);
            gpu_bind_buffer(c, 7, &raw const WORK.positions, 0);
            bind_val(c, 8, &pt_addr);
            gpu_bind_buffer(c, 9, &raw const WORK.q_bf, 0);
            gpu_bind_buffer(c, 10, &raw const WORK.g_bf, 0);
            bind_val(c, 11, &sp);
            gpu_run_kernel(
                c,
                (Q4_ATTN_QH + Q4_ATTN_KVH) as u32,
                m as u32,
                1,
                Q4_ATTN_HD as u32,
                1,
                1,
            );

            gpu_select_kernel(c, KERNELS.idx_k_compress);
            gpu_bind_buffer(c, 0, &raw const WORK.iqk_raw, 0);
            gpu_bind_buffer(c, 1, &raw const mw.qsa.index_k_norm, 0);
            gpu_bind_buffer(c, 2, &raw const wb.inv_freq, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.mrope_pos, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.positions, 0);
            bind_val(c, 5, &pt_addr);
            bind_val(c, 6, &tk_addr);
            bind_val(c, 7, &tp_addr);
            bind_val(c, 8, &ip);
            gpu_run_kernel(c, 1, 1, 1, IDX_THREADS, 1, 1);
        });
        let seq = commit_enc(enc);
        gpu_wait_until_finished(GPU, seq);
        LAST_COMMITTED = 0;
        if let Some(ref mut sv) = staged_vis {
            sv.free();
        }
    }
}

/// Proposes `n` greedy draft tokens after `token` at `pos` using the native 1-layer MTP head.
pub(super) unsafe extern "C" fn q4_propose_drafts(
    ms: *mut ModelState,
    token: c_int,
    pos: c_int,
    out: *mut c_int,
    n: c_int,
    _sampler: *mut Sampler,
) -> *const c_double {
    // SAFETY: Caller passes live state at `pos >= 1` and writable `out[..n]`.
    unsafe {
        if ACTIVE_DRAFTS == 0 || ms.is_null() || out.is_null() || n < 1 || pos < 1 {
            return ptr::null();
        }
        let s = ms.cast::<Qwen4State>();
        if (*s).has_mtp == 0 {
            return ptr::null();
        }
        let n_u = (n as usize).min(ACTIVE_DRAFTS);
        if !ensure_work(1, 1) {
            return ptr::null();
        }
        model_sync();
        if !state_prepare_mtp_kv_write(s, pos - 1, n_u as c_int) {
            return ptr::null();
        }

        let cfg = static_ref(&raw const CONFIG)
            .as_ref()
            .expect("config loaded");
        let wb = static_ref(&raw const WEIGHTS)
            .as_ref()
            .expect("weights loaded");
        let mw = &wb.mtp;
        let eps = cfg.rms_norm_eps;
        let delta = (*s).mrope_delta;

        let max_kv_pos = (pos - 1 + (n_u as c_int) - 1).max(0) as usize;
        let max_g_need = (max_kv_pos + 1) / Q4_IDX_GROUP;
        if max_g_need > Q4_IDX_BUDGET_GROUPS && !ensure_idx_scores(max_g_need) {
            return ptr::null();
        }

        // Copy `last_hidden` and unfinished indexer tails into scratch so `s.mtp_tail_*` stays clean.
        ptr::copy_nonoverlapping((*s).last_hidden.ptr, WORK.h.ptr, LAST_HIDDEN_BYTES);
        ptr::copy_nonoverlapping((*s).mtp_tail_k.ptr, MTP_TMP_TK.ptr, IDX_TAIL_K_LAYER_BYTES);
        ptr::copy_nonoverlapping(
            (*s).mtp_tail_pos.ptr,
            MTP_TMP_TP.ptr,
            IDX_TAIL_POS_LAYER_BYTES,
        );

        let pt_addr = buf_addr(&(*s).mtp_kv.gpu_addrs);
        let tk_addr = buf_addr(static_ref(&raw const MTP_TMP_TK));
        let tp_addr = buf_addr(static_ref(&raw const MTP_TMP_TP));
        let mut cur_tok = token;

        for step in 0..n_u {
            let kv_pos = pos - 1 + (step as c_int);
            let rp = kv_pos + delta;
            let ngroups = ((kv_pos.max(0) as usize) + 1) / Q4_IDX_GROUP;
            let use_sparse = ngroups > Q4_IDX_BUDGET_GROUPS;

            *WORK.ids.ptr.cast::<c_int>() = cur_tok;
            *WORK.positions.ptr.cast::<c_int>() = kv_pos;
            let mp =
                core::slice::from_raw_parts_mut(WORK.mrope_pos.ptr.cast::<i32>(), MROPE_STRIDE);
            mp[0] = rp;
            mp[1] = rp;
            mp[2] = rp;
            mp[3] = 0;

            let mut enc = MetalConcurrentBackend::begin(GPU);
            encode_mtp_input_fuse(&mut enc, wb, 1, eps, None);
            encode_hc_mix(&mut enc, &mw.attn_hc, 1, eps, true);

            enc.parallel(|scope| {
                let c = scope.encoder_mut().raw_mut();
                dispatch_linear_3(
                    c,
                    &raw const WORK.mixed,
                    &raw const mw.qsa.q_proj,
                    &raw const WORK.qkv_raw,
                    Q4_ATTN_QG_DIM,
                    &raw const mw.qsa.k_proj,
                    &raw const WORK.k_raw,
                    Q4_ATTN_KV_DIM,
                    &raw const mw.qsa.v_proj,
                    &raw const WORK.v_raw,
                    Q4_ATTN_KV_DIM,
                    1,
                    Q4_HIDDEN,
                    true,
                );
                dispatch_linear(
                    c,
                    &raw const mw.qsa.index_qk_proj,
                    &raw const WORK.mixed,
                    0,
                    &raw const WORK.iqk_raw,
                    0,
                    1,
                    Q4_IDX_QK_DIM,
                    Q4_HIDDEN,
                    true,
                );
            });

            let sp = Q4QsaStoreParam {
                rows: 1,
                is_batch: 0,
                eps,
                write_kv: 1,
            };
            let ik_bf_off = active_ik_bf_off(FP8_KV);
            let ip = Q4IdxPrepParam {
                rows: 1,
                is_batch: 0,
                eps,
                write_tail: 1,
                ik_bf_off,
            };
            enc.parallel(|scope| {
                let c = scope.encoder_mut().raw_mut();
                gpu_select_kernel(
                    c,
                    if FP8_KV {
                        KERNELS.qsa_qk_store_fp8
                    } else {
                        KERNELS.qsa_qk_store
                    },
                );
                gpu_bind_buffer(c, 0, &raw const WORK.qkv_raw, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.k_raw, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.v_raw, 0);
                gpu_bind_buffer(c, 3, &raw const mw.qsa.q_norm, 0);
                gpu_bind_buffer(c, 4, &raw const mw.qsa.k_norm, 0);
                gpu_bind_buffer(c, 5, &raw const wb.inv_freq, 0);
                gpu_bind_buffer(c, 6, &raw const WORK.mrope_pos, 0);
                gpu_bind_buffer(c, 7, &raw const WORK.positions, 0);
                bind_val(c, 8, &pt_addr);
                gpu_bind_buffer(c, 9, &raw const WORK.q_bf, 0);
                gpu_bind_buffer(c, 10, &raw const WORK.g_bf, 0);
                bind_val(c, 11, &sp);
                gpu_run_kernel(
                    c,
                    (Q4_ATTN_QH + Q4_ATTN_KVH) as u32,
                    1,
                    1,
                    Q4_ATTN_HD as u32,
                    1,
                    1,
                );

                if use_sparse {
                    gpu_select_kernel(c, KERNELS.idx_q_prep);
                    gpu_bind_buffer(c, 0, &raw const WORK.iqk_raw, 0);
                    gpu_bind_buffer(c, 1, &raw const mw.qsa.index_q_norm, 0);
                    gpu_bind_buffer(c, 2, &raw const wb.inv_freq, 0);
                    gpu_bind_buffer(c, 3, &raw const WORK.mrope_pos, 0);
                    gpu_bind_buffer(c, 4, &raw const WORK.iq_bf, 0);
                    bind_val(c, 5, &ip);
                    gpu_run_kernel(c, Q4_IDX_QH as u32, 1, 1, IDX_THREADS, 1, 1);
                }

                gpu_select_kernel(c, KERNELS.idx_k_compress);
                gpu_bind_buffer(c, 0, &raw const WORK.iqk_raw, 0);
                gpu_bind_buffer(c, 1, &raw const mw.qsa.index_k_norm, 0);
                gpu_bind_buffer(c, 2, &raw const wb.inv_freq, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.mrope_pos, 0);
                gpu_bind_buffer(c, 4, &raw const WORK.positions, 0);
                bind_val(c, 5, &pt_addr);
                bind_val(c, 6, &tk_addr);
                bind_val(c, 7, &tp_addr);
                bind_val(c, 8, &ip);
                gpu_run_kernel(c, 1, 1, 1, IDX_THREADS, 1, 1);
            });

            if use_sparse {
                let scp = Q4IdxScoreParam {
                    rows: 1,
                    max_groups: ngroups as u32,
                    is_batch: 0,
                    ik_bf_off,
                };
                let c = enc.cmd_ptr();
                gpu_select_kernel(c, KERNELS.idx_score);
                gpu_bind_buffer(c, 0, &raw const WORK.iq_bf, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.positions, 0);
                bind_val(c, 2, &pt_addr);
                gpu_bind_buffer(c, 3, &raw const WORK.idx_scores, 0);
                bind_val(c, 4, &scp);
                gpu_run_kernel(
                    c,
                    ngroups.div_ceil(IDX_SCORE_GROUPS_PER_TG) as u32,
                    1,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );

                let tkp = Q4IdxTopkParam {
                    rows: 1,
                    score_stride: ngroups as u32,
                    is_batch: 0,
                };
                let c = enc.cmd_ptr();
                gpu_select_kernel(c, KERNELS.idx_topk_512);
                gpu_bind_buffer(c, 0, &raw const WORK.idx_scores, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.positions, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.idx_sel, 0);
                bind_val(c, 3, &tkp);
                gpu_run_kernel(c, 1, 1, 1, ELEM_THREADS, 1, 1);
            }

            let eff_kv = if use_sparse {
                Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP + 3
            } else {
                (kv_pos.max(0) as usize) + 1
            };
            let nparts = choose_attn_parts(eff_kv, 1);
            let adp = Q4AttendDecodeParam {
                rows: 1,
                nparts,
                is_batch: 0,
                has_sel: u32::from(use_sparse),
            };
            let c = enc.cmd_ptr();
            gpu_select_kernel(
                c,
                if FP8_KV {
                    KERNELS.qsa_attend_part_fp8
                } else {
                    KERNELS.qsa_attend_part
                },
            );
            gpu_bind_buffer(c, 0, &raw const WORK.q_bf, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.positions, 0);
            bind_val(c, 2, &pt_addr);
            gpu_bind_buffer(c, 3, &raw const WORK.idx_sel, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.attn_part_o, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.attn_part_ml, 0);
            bind_val(c, 6, &adp);
            gpu_run_kernel(
                c,
                nparts * (Q4_ATTN_KVH as u32),
                1,
                1,
                Q4_ATTN_HD as u32,
                1,
                1,
            );

            let c = enc.cmd_ptr();
            gpu_select_kernel(c, KERNELS.qsa_attend_combine);
            gpu_bind_buffer(c, 0, &raw const WORK.attn_part_o, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.attn_part_ml, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.g_bf, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.z_or_attn, 0);
            bind_val(c, 4, &adp);
            gpu_run_kernel(c, Q4_ATTN_QH as u32, 1, 1, Q4_ATTN_HD as u32, 1, 1);

            dispatch_linear(
                enc.cmd_ptr(),
                &raw const mw.qsa.o_proj,
                &raw const WORK.z_or_attn,
                0,
                &raw const WORK.block_out,
                0,
                1,
                Q4_HIDDEN,
                Q4_ATTN_Q_DIM,
                true,
            );
            encode_hc_inject(&mut enc, 1);

            encode_hc_mix(&mut enc, &mw.mlp_hc, 1, eps, true);
            let rp_p = Q4RouteParam { rows: 1 };
            enc.parallel(|scope| {
                let c = scope.encoder_mut().raw_mut();
                dispatch_linear_3(
                    c,
                    &raw const WORK.mixed,
                    &raw const mw.moe.gate,
                    &raw const WORK.route_logits,
                    Q4_EXPERTS,
                    &raw const mw.moe.sh_gate_proj,
                    &raw const WORK.sh_g,
                    Q4_SHARED_INTER,
                    &raw const mw.moe.sh_up_proj,
                    &raw const WORK.sh_u,
                    Q4_SHARED_INTER,
                    1,
                    Q4_HIDDEN,
                    true,
                );
                gpu_select_kernel(c, KERNELS.shared_gate_dot);
                gpu_bind_buffer(c, 0, &raw const mw.moe.sh_gate, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.mixed, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.sh_gate, 0);
                bind_val(c, 3, &rp_p);
                gpu_run_kernel(c, 1, 1, 1, ELEM_THREADS, 1, 1);
            });

            let sw_count = Q4_SHARED_INTER as u32;
            enc.parallel(|scope| {
                let c = scope.encoder_mut().raw_mut();
                gpu_select_kernel(c, KERNELS.route_topk);
                gpu_bind_buffer(c, 0, &raw const WORK.route_logits, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.route_ids, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.route_wts, 0);
                bind_val(c, 3, &rp_p);
                gpu_run_kernel(c, 1, 1, 1, Q4_EXPERTS as u32, 1, 1);

                gpu_select_kernel(c, KERNELS.swiglu_bf);
                gpu_bind_buffer(c, 0, &raw const WORK.sh_g, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.sh_u, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.sh_g, 0);
                bind_val(c, 3, &sw_count);
                gpu_run_kernel(c, sw_count.div_ceil(ELEM_THREADS), 1, 1, ELEM_THREADS, 1, 1);
            });

            let mvp = Q4MoeMvParam {
                rows: 1,
                has_shared: 1,
                has_inject: 1,
            };
            enc.parallel(|scope| {
                let c = scope.encoder_mut().raw_mut();
                dispatch_linear(
                    c,
                    &raw const mw.moe.sh_down_proj,
                    &raw const WORK.sh_g,
                    0,
                    &raw const WORK.sh_out,
                    0,
                    1,
                    Q4_HIDDEN,
                    Q4_SHARED_INTER,
                    true,
                );
                gpu_select_kernel(c, KERNELS.moe_fp8_up_swiglu_mv);
                gpu_bind_buffer(c, 0, &raw const MTP_ADDR_BUF, 0);
                gpu_bind_buffer(c, 1, &raw const WORK.mixed, 0);
                gpu_bind_buffer(c, 2, &raw const WORK.route_ids, 0);
                gpu_bind_buffer(c, 3, &raw const WORK.moe_inter, 0);
                bind_val(c, 4, &mvp);
                gpu_run_kernel(
                    c,
                    (Q4_MOE_INTER / 32) as u32,
                    Q4_TOPK as u32,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
            });
            let c = enc.cmd_ptr();
            gpu_select_kernel(c, KERNELS.moe_fp8_down_reduce_mv);
            gpu_bind_buffer(c, 0, &raw const MTP_ADDR_BUF, 0);
            gpu_bind_buffer(c, 1, &raw const WORK.moe_inter, 0);
            gpu_bind_buffer(c, 2, &raw const WORK.route_ids, 0);
            gpu_bind_buffer(c, 3, &raw const WORK.route_wts, 0);
            gpu_bind_buffer(c, 4, &raw const WORK.sh_out, 0);
            gpu_bind_buffer(c, 5, &raw const WORK.sh_gate, 0);
            gpu_bind_buffer(c, 6, &raw const WORK.hc_inj, 0);
            gpu_bind_buffer(c, 7, &raw const WORK.h, 0);
            bind_val(c, 8, &mvp);
            gpu_run_kernel(c, (Q4_HIDDEN / 16) as u32, 1, 1, MM_THREADS, 1, 1);

            encode_hc_mix(&mut enc, &mw.final_mixer, 1, eps, false);
            dispatch_linear(
                enc.cmd_ptr(),
                &raw const wb.lm_head,
                &raw const WORK.mixed,
                0,
                &raw const WORK.logits,
                0,
                1,
                Q4_VOCAB,
                Q4_HIDDEN,
                false,
            );

            let seq = commit_enc(enc);
            gpu_wait_until_finished(GPU, seq);
            LAST_COMMITTED = 0;

            cur_tok = sample_greedy(WORK.logits.ptr.cast::<f32>(), Q4_VOCAB as c_int);
            *out.add(step) = cur_tok;
        }
        ptr::null()
    }
}

/// Runs periodic idle cache maintenance and returns resident expert slot count.
unsafe extern "C" fn q4_run_idle_work() -> c_int {
    // SAFETY: Delegates through live `EngineModel` or falls back to raw store when unboxed.
    unsafe {
        if let Some(em) = static_mut(&raw mut LIVE_ENGINE_MODEL).as_mut() {
            em.run_idle_work() as c_int
        } else if !EXPERT_STORE_RAW.is_null() {
            expert_store_resize_when_idle(EXPERT_STORE_RAW);
            expert_store_slot_count(EXPERT_STORE_RAW)
        } else {
            0
        }
    }
}

/// Copies routed expert IDs and source codes recorded for decode `row` into `out`.
///
/// Returns `true` only when every routed layer completed for `row` on the latest decode step.
pub(super) fn q4_read_routes(row: usize, mut out: crate::bytes::RouteRowMut<'_>) -> bool {
    // SAFETY: Engine thread reads static route telemetry after checking row bounds and step completion.
    unsafe {
        let steps = LAST_ROUTE_STEPS;
        if row >= Q4_MAX_BATCH_ROWS || steps == 0 {
            return false;
        }
        let step_row = &*(&raw const LAST_ROUTE_STEP)
            .cast::<[u64; Q4_LAYERS]>()
            .add(row);
        if step_row.iter().any(|&s| s != steps) {
            return false;
        }
        let ids = &*(&raw const LAST_ROUTE_IDS)
            .cast::<[u16; Q4_LAYERS * Q4_TOPK]>()
            .add(row);
        let srcs = &*(&raw const LAST_ROUTE_SRCS)
            .cast::<[u8; Q4_LAYERS * Q4_TOPK]>()
            .add(row);
        out.copy_from(ids, srcs)
    }
}

/// Renders one CLI chat user turn following Qwen4's `<|im_start|>` / `<think>` format.
unsafe extern "C" fn q4_render_chat_turn(
    text: *mut c_char,
    cap: usize,
    prompt: *const c_char,
    media_count: c_int,
    think: c_int,
) {
    if text.is_null() || cap == 0 {
        return;
    }
    // SAFETY: Caller supplies writable `text[..cap]` and null or NUL-terminated `prompt`.
    unsafe {
        let user_bytes = if prompt.is_null() {
            &[][..]
        } else {
            CStr::from_ptr(prompt).to_bytes()
        };
        let prefix = b"<|im_start|>user\n";
        let vision_start = b"<|vision_start|>";
        let vision_end = b"<|vision_end|>";
        let suffix = b"<|im_end|>\n<|im_start|>assistant\n<think>";
        let close_think = b"</think>";
        let media_slots = media_count.max(0) as usize;
        let media_tag_bytes = vision_start.len() + 1 + vision_end.len();
        let mut rendered = Vec::with_capacity(
            prefix.len()
                + media_slots * media_tag_bytes
                + user_bytes.len()
                + suffix.len()
                + close_think.len(),
        );
        rendered.extend_from_slice(prefix);
        for _ in 0..media_slots {
            rendered.extend_from_slice(vision_start);
            rendered.push(MEDIA_MARK_BYTE);
            rendered.extend_from_slice(vision_end);
        }
        rendered.extend_from_slice(user_bytes);
        rendered.extend_from_slice(suffix);
        if think == 0 {
            rendered.extend_from_slice(close_think);
        }
        let copy_len = rendered.len().min(cap - 1);
        ptr::copy_nonoverlapping(rendered.as_ptr(), text.cast::<u8>(), copy_len);
        *text.add(copy_len) = 0;
    }
}

/// Prints a concise PLE caching summary line inside the CLI report.
unsafe extern "C" fn q4_print_report(out: *mut libc::FILE, _verbose: c_int, _quiet: c_int) {
    if out.is_null() {
        return;
    }
    // SAFETY: Reads `PLE_CACHE` summary and writes formatted ASCII to `out`.
    unsafe {
        if let Some(ple) = static_ref(&raw const PLE_CACHE).as_ref() {
            let msg = format!(
                "ple: {}/{} shards cached ({:.2} GiB)\n\0",
                ple.cached_shard_count(),
                ple.meta.shards.len(),
                (ple.cached_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
            );
            libc::fputs(msg.as_ptr().cast::<c_char>(), out);
        }
    }
}

/// Creates a cooperative pass registering Qwen4 and `ExpertStore` swapped variables.
unsafe extern "C" fn q4_pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    // SAFETY: Registers fixed-address `static mut` pass-local variables with `pass_set_variables`.
    unsafe {
        let mut vars = [PassVariable {
            address: ptr::null_mut(),
            bytes: 0,
        }; OWN_PASS_VARS + EXPERT_STORE_PASS_VARIABLES];
        vars[0] = PassVariable {
            address: (&raw mut WORK).cast::<c_void>(),
            bytes: size_of::<Q4Work>(),
        };
        vars[1] = PassVariable {
            address: (&raw mut LAST_COMMITTED).cast::<c_void>(),
            bytes: size_of::<u64>(),
        };
        vars[2] = PassVariable {
            address: (&raw mut HELD).cast::<c_void>(),
            bytes: size_of::<HeldExperts>(),
        };
        vars[3] = PassVariable {
            address: (&raw mut HELD_CMD).cast::<c_void>(),
            bytes: size_of::<u64>(),
        };
        vars[4] = PassVariable {
            address: (&raw mut PREFILL_MEDIA).cast::<c_void>(),
            bytes: size_of::<*const Media>(),
        };
        vars[5] = PassVariable {
            address: (&raw mut PREFILL_MEDIA_COUNT).cast::<c_void>(),
            bytes: size_of::<c_int>(),
        };
        let mut count = OWN_PASS_VARS;
        if !EXPERT_STORE_RAW.is_null() {
            let mut es_vars = [PassVariable {
                address: ptr::null_mut(),
                bytes: 0,
            }; EXPERT_STORE_PASS_VARIABLES];
            expert_store_write_pass_variables(EXPERT_STORE_RAW, es_vars.as_mut_ptr());
            for v in es_vars {
                vars[count] = v;
                count += 1;
            }
        }
        let pass = pass_new(body, argument, PASS_STACK_BYTES);
        pass_set_variables(pass, vars.as_ptr(), count as c_int);
        pass
    }
}

/// Resets pass-local scratch descriptors when a cooperative pass begins.
unsafe extern "C" fn q4_pass_begin() {
    // SAFETY: Initializes swapped pass-local storage owned exclusively by this pass.
    unsafe {
        WORK = Q4Work::zeroed();
        LAST_COMMITTED = 0;
        HELD = HeldExperts::EMPTY;
        HELD_CMD = 0;
        PREFILL_MEDIA = ptr::null();
        PREFILL_MEDIA_COUNT = 0;
    }
}

/// Releases pass-local workspace buffers and held experts before a cooperative pass exits.
unsafe extern "C" fn q4_pass_end() {
    // SAFETY: Waits for this pass's GPU commands before returning buffers.
    unsafe {
        model_sync();
        free_work(&raw mut WORK);
    }
}

/// Updates the count of peer cooperative passes sharing the GPU.
unsafe extern "C" fn q4_set_other_passes(passes: c_int) {
    // SAFETY: Stores count and forwards to `ExpertStore`.
    unsafe {
        OTHER_PASSES = passes;
        if !EXPERT_STORE_RAW.is_null() {
            expert_store_set_other_passes(EXPERT_STORE_RAW, passes);
        }
    }
}

/// Registers the borrowed encoded prompt media array for the active pass's next prefill.
unsafe extern "C" fn q4_set_prefill_media(media: *const Media, count: c_int) {
    // SAFETY: Stores borrowed pass-local pointer and count swapped across cooperative passes.
    unsafe {
        PREFILL_MEDIA = media;
        PREFILL_MEDIA_COUNT = count.max(0);
    }
}

/// Static runtime operations table exported to `core/src/model/mod.rs`.
#[allow(non_upper_case_globals)]
pub static qwen4_ops: ModelOps = ModelOps {
    family: c"Qwen4".as_ptr(),
    model_types: Q4_MODEL_TYPES.0.as_ptr(),
    media_token: c"<|image_pad|>".as_ptr(),
    max_drafts: Q4_MAX_DRAFTS as c_int,
    load: Some(q4_load),
    dense_weight_slot: Some(q4_dense_weight_slot),
    is_loaded: Some(q4_is_loaded),
    set_request_running: Some(q4_set_request_running),
    read_counters: Some(q4_read_counters),
    expert_store_bytes: Some(q4_expert_store_bytes),
    read_last_plan: Some(q4_read_last_plan),
    vocab_size: Some(q4_vocab_size),
    max_rows: Some(q4_max_rows),
    max_verify: Some(q4_max_verify),
    drafts_per_pass: Some(q4_drafts_per_pass),
    rewind_margin: Some(q4_rewind_margin),
    is_stop_token: Some(q4_is_stop_token),
    state_new: Some(q4_state_new),
    state_free: Some(q4_state_free),
    state_bytes: Some(q4_state_bytes),
    state_copy_bytes: Some(q4_state_copy_bytes),
    state_copy: Some(q4_state_copy),
    snapshot_take: Some(q4_snapshot_take),
    snapshot_restore: Some(q4_snapshot_restore),
    snapshot_free: Some(q4_snapshot_free),
    snapshot_bytes: Some(q4_snapshot_bytes),
    snapshot_logits: Some(q4_snapshot_logits),
    state_version: Q4_STATE_VERSION,
    write_state_regions: Some(q4_write_state_regions),
    write_snapshot_parts: Some(q4_write_snapshot_parts),
    snapshot_new_empty: Some(q4_snapshot_new_empty),
    prefill: Some(q4_prefill),
    replay_rows: Some(q4_replay_rows),
    decode_rows: Some(q4_decode_rows),
    propose_drafts: Some(q4_propose_drafts),
    verify: Some(q4_verify),
    accept: Some(q4_accept),
    set_history: Some(q4_set_history),
    run_idle_work: Some(q4_run_idle_work),
    print_report: Some(q4_print_report),
    prepare_media: Some(qwen4_prepare_media),
    encode_media: Some(qwen4_encode_media),
    set_prefill_media: Some(q4_set_prefill_media),
    read_routes: Some(q4_read_routes),
    routed_geometry: Some(Q4_ROUTED_GEOMETRY),
    render_chat_turn: Some(q4_render_chat_turn),
    pass_new: Some(q4_pass_new),
    pass_begin: Some(q4_pass_begin),
    pass_end: Some(q4_pass_end),
    set_other_passes: Some(q4_set_other_passes),
    ..ModelOps::empty()
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that `qwen4_ops` registers every callback required by `eremite_core::engine::runtime`.
    #[test]
    fn qwen4_ops_exposes_all_required_runtime_callbacks() {
        assert!(qwen4_ops.load.is_some());
        assert!(qwen4_ops.vocab_size.is_some());
        assert!(qwen4_ops.drafts_per_pass.is_some());
        assert!(qwen4_ops.rewind_margin.is_some());
        assert!(qwen4_ops.replay_rows.is_some());
        assert!(qwen4_ops.state_new.is_some());
        assert!(qwen4_ops.state_free.is_some());
        assert!(qwen4_ops.state_bytes.is_some());
        assert!(qwen4_ops.state_copy.is_some());
        assert!(qwen4_ops.snapshot_take.is_some());
        assert!(qwen4_ops.snapshot_restore.is_some());
        assert!(qwen4_ops.snapshot_free.is_some());
        assert!(qwen4_ops.snapshot_bytes.is_some());
        assert!(qwen4_ops.snapshot_logits.is_some());
        assert!(qwen4_ops.prefill.is_some());
        assert!(qwen4_ops.decode_rows.is_some());
        assert!(qwen4_ops.propose_drafts.is_some());
        assert!(qwen4_ops.verify.is_some());
        assert!(qwen4_ops.accept.is_some());
        assert!(qwen4_ops.prepare_media.is_some());
        assert!(qwen4_ops.encode_media.is_some());
        assert!(qwen4_ops.set_prefill_media.is_some());
        assert!(qwen4_ops.pass_new.is_some());
        assert!(qwen4_ops.pass_begin.is_some());
        assert!(qwen4_ops.pass_end.is_some());
        // SAFETY: Both callbacks are pure stateless queries.
        unsafe {
            assert_eq!((qwen4_ops.rewind_margin.unwrap())(), 0);
            assert_eq!((qwen4_ops.replay_rows.unwrap())(1), -1);
        }
    }

    /// Verifies Qwen4 reports total routed slots per row (`Q4_LAYERS * Q4_TOPK`),
    /// refuses `read_routes` before any decode step completes or with missing layers,
    /// and copies all 320 entries safely once a decode step completes.
    #[test]
    fn q4_counters_and_read_routes_require_full_routed_slots_and_completed_step() {
        use crate::bytes::RouteRowMut;

        let mut c = ModelCounters::default();
        // SAFETY: `q4_read_counters` is safe before model load.
        unsafe {
            (qwen4_ops.read_counters.unwrap())(&raw mut c);
        }
        assert_eq!(c.layers, Q4_LAYERS as c_int);
        assert_eq!(c.routed_layers, Q4_LAYERS as c_int);
        assert_eq!(c.experts_per_layer, Q4_EXPERTS as c_int);
        assert_eq!(c.experts_per_row, (Q4_LAYERS * Q4_TOPK) as c_int);
        assert_eq!(qwen4_ops.routed_geometry, Some(Q4_ROUTED_GEOMETRY));

        let read_routes = qwen4_ops.read_routes.unwrap();
        let slots = Q4_ROUTED_GEOMETRY.slots_per_row().get();
        let mut ids = vec![0u16; slots];
        let mut sources = vec![0u8; slots];
        let row = RouteRowMut::new(Q4_ROUTED_GEOMETRY, &mut ids, &mut sources).expect("exact");
        assert!(
            !read_routes(0, row),
            "read_routes must return false before any decode step completes"
        );

        // SAFETY: Test-exclusive mutation of static route buffers, restored before returning.
        unsafe {
            let prev_steps = LAST_ROUTE_STEPS;
            let prev_step_row = LAST_ROUTE_STEP[0];
            let prev_ids = LAST_ROUTE_IDS[0];
            let prev_srcs = LAST_ROUTE_SRCS[0];

            LAST_ROUTE_STEPS = 42;
            for l in 0..Q4_LAYERS {
                for k in 0..Q4_TOPK {
                    LAST_ROUTE_IDS[0][l * Q4_TOPK + k] = (l * Q4_TOPK + k) as u16;
                    LAST_ROUTE_SRCS[0][l * Q4_TOPK + k] = ROUTE_SRC_MEMORY;
                }
                LAST_ROUTE_STEP[0][l] = 42;
            }
            // Incomplete step (one layer behind) must return false.
            LAST_ROUTE_STEP[0][Q4_LAYERS - 1] = 41;
            let row = RouteRowMut::new(Q4_ROUTED_GEOMETRY, &mut ids, &mut sources).expect("exact");
            assert!(!read_routes(0, row));

            // Completed step must return true and populate all 320 slots.
            LAST_ROUTE_STEP[0][Q4_LAYERS - 1] = 42;
            let row = RouteRowMut::new(Q4_ROUTED_GEOMETRY, &mut ids, &mut sources).expect("exact");
            assert!(read_routes(0, row));
            assert_eq!(ids[0], 0);
            assert_eq!(ids[slots - 1], (slots - 1) as u16);
            assert!(sources.iter().all(|&s| s == ROUTE_SRC_MEMORY));

            // Out-of-range row must return false.
            let row = RouteRowMut::new(Q4_ROUTED_GEOMETRY, &mut ids, &mut sources).expect("exact");
            assert!(!read_routes(Q4_MAX_BATCH_ROWS, row));

            LAST_ROUTE_STEPS = prev_steps;
            LAST_ROUTE_STEP[0] = prev_step_row;
            LAST_ROUTE_IDS[0] = prev_ids;
            LAST_ROUTE_SRCS[0] = prev_srcs;
        }
    }

    /// Verifies that split-K attention partition counts stay identical across decode and verify row counts.
    #[test]
    fn choose_attn_parts_matches_across_decode_and_verify_rows() {
        let sparse_kv = Q4_IDX_BUDGET_GROUPS * Q4_IDX_GROUP + 3;
        let expected = choose_attn_parts(sparse_kv, 1);
        for rows in 2..=Q4_MAX_VERIFY {
            assert_eq!(
                choose_attn_parts(sparse_kv, rows),
                expected,
                "partition count changed for rows={rows}"
            );
        }
    }

    /// Verifies BF16 and FP8 KV page geometry and exported `StateRegion` descriptors.
    #[test]
    fn fp8_kv_layout_and_state_regions_match_page_offsets() {
        use crate::engine::state_file::STATE_REGIONS_MAX;
        use params::{
            Q4_IK_ROW_BYTES, Q4_KV_FP8_IK_BYTE_OFF, Q4_KV_FP8_PAGE_BYTES, Q4_KV_FP8_ROW_BYTES,
            Q4_KV_FP8_SCALES_BYTE_OFF, Q4_KV_FP8_SCALES_ROW_BYTES, Q4_KV_FP8_V_BYTE_OFF,
            Q4_KV_IK_BYTE_OFF, Q4_KV_PAGE_BYTES, Q4_KV_ROW_BYTES, Q4_KV_V_BYTE_OFF,
        };
        use state::{kv_layout, write_state_regions};

        assert_eq!(Q4_KV_PAGE_BYTES, 540_672);
        assert_eq!(Q4_KV_FP8_ROW_BYTES, 512);
        assert_eq!(Q4_KV_FP8_V_BYTE_OFF, 131_072);
        assert_eq!(Q4_KV_FP8_IK_BYTE_OFF, 262_144);
        assert_eq!(Q4_KV_FP8_SCALES_BYTE_OFF, 278_528);
        assert_eq!(Q4_KV_FP8_SCALES_ROW_BYTES, 8);
        assert_eq!(Q4_KV_FP8_PAGE_BYTES, 280_576);
        assert_eq!(Q4_KV_FP8_V_BYTE_OFF % 256, 0);
        assert_eq!(Q4_KV_FP8_IK_BYTE_OFF % 16_384, 0);
        assert_eq!(Q4_KV_FP8_SCALES_BYTE_OFF % 16_384, 0);

        let bf16 = kv_layout(4096, false);
        let fp8 = kv_layout(4096, true);
        assert_eq!(bf16.page_bytes, Q4_KV_PAGE_BYTES);
        assert_eq!(fp8.page_bytes, Q4_KV_FP8_PAGE_BYTES);

        let mut regions = [StateRegion {
            data: ptr::null_mut(),
            unit: 0,
            ratio: 0,
            guard: 0,
            lag: 0,
            page_rows: 0,
            page_offset: 0,
        }; STATE_REGIONS_MAX];

        // SAFETY: Null state queries descriptor templates only; `regions` fits `4 * 11` entries.
        unsafe {
            let n_bf =
                write_state_regions(ptr::null_mut(), 0, 0, true, false, regions.as_mut_ptr());
            assert_eq!(n_bf, (3 * (Q4_QSA_LAYERS + 1)) as c_int);
            assert_eq!(regions[0].unit, Q4_KV_ROW_BYTES as u32);
            assert_eq!(regions[0].page_offset, 0);
            assert_eq!(regions[1].unit, Q4_KV_ROW_BYTES as u32);
            assert_eq!(regions[1].page_offset, Q4_KV_V_BYTE_OFF);
            assert_eq!(regions[2].unit, Q4_IK_ROW_BYTES as u32);
            assert_eq!(regions[2].page_offset, Q4_KV_IK_BYTE_OFF);

            let n_fp8 =
                write_state_regions(ptr::null_mut(), 0, 0, true, true, regions.as_mut_ptr());
            assert_eq!(n_fp8, (4 * (Q4_QSA_LAYERS + 1)) as c_int);
            assert_eq!(regions[0].unit, Q4_KV_FP8_ROW_BYTES as u32);
            assert_eq!(regions[0].page_offset, 0);
            assert_eq!(regions[1].unit, Q4_KV_FP8_ROW_BYTES as u32);
            assert_eq!(regions[1].page_offset, Q4_KV_FP8_V_BYTE_OFF);
            assert_eq!(regions[2].unit, Q4_IK_ROW_BYTES as u32);
            assert_eq!(regions[2].page_offset, Q4_KV_FP8_IK_BYTE_OFF);
            assert_eq!(regions[3].unit, Q4_KV_FP8_SCALES_ROW_BYTES as u32);
            assert_eq!(regions[3].page_offset, Q4_KV_FP8_SCALES_BYTE_OFF);
        }
    }

    /// Verifies Qwen4 shares DeepSeek's on-demand streaming residency policy and
    /// invalidates its all-resident fast-path guard whenever eviction generation advances.
    #[test]
    fn q4_residency_policy_matches_deepseek_and_invalidates_on_eviction_generation() {
        use crate::model::deepseek::DeepSeekModel;
        use crate::traits::{MoeModel, MoeResidencyPolicy};

        assert_eq!(
            Qwen4Model::RESIDENCY_POLICY,
            MoeResidencyPolicy::OnDemandStreaming
        );
        assert_eq!(
            Qwen4Model::RESIDENCY_POLICY,
            DeepSeekModel::RESIDENCY_POLICY
        );
        assert!(all_resident_generation_valid(true, 7, 7));
        assert!(!all_resident_generation_valid(true, 7, 8));
        assert!(!all_resident_generation_valid(false, 7, 7));
    }
}
