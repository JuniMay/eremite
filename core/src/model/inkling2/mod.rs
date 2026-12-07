//! Inkling-2-Mini (`inkling2_loop` and `inkling2_loop_text`) model family:
//! looped 24-layer MoE language backbone with Block Attention Residuals,
//! cross-pass message gating, static and dynamic short convolutions,
//! hidden-conditioned relative position bias, per-token sinks, mixed
//! NVFP4/MXFP8 routed experts, optional FP8 E4M3 KV cache, MTP draft head,
//! and vision encoder.

use core::cmp::Ordering;
use core::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use core::mem::{MaybeUninit, size_of};
use core::ptr;
use core::sync::atomic::AtomicI32;
use std::ffi::CString;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds};
use crate::engine::expert_store::{
    EXPERT_STORE_PARTS, EXPERT_STORE_PASS_VARIABLES, ExpertLayout, ExpertPlace, ExpertStore,
    ExpertStoreCounts, FileSpan, PassVariable as EsPassVariable, expert_store_age_and_resize,
    expert_store_bytes, expert_store_bytes_without_slot, expert_store_cancel_read_aheads,
    expert_store_count_use, expert_store_counts, expert_store_credit_near_misses,
    expert_store_get_buffer, expert_store_hold, expert_store_hold_layer,
    expert_store_layer_is_reachable, expert_store_locate, expert_store_mapped_count,
    expert_store_minimum_bytes, expert_store_new, expert_store_pass_minimum_bytes,
    expert_store_preload_if_fits, expert_store_read_ahead, expert_store_release,
    expert_store_release_layer, expert_store_resize_in_prompt, expert_store_resize_when_idle,
    expert_store_set_backbone, expert_store_set_other_passes, expert_store_set_pass_rows,
    expert_store_set_prompt_layer, expert_store_set_request_running, expert_store_slot_bytes,
    expert_store_slot_count, expert_store_slot_limit, expert_store_slot_maximum,
    expert_store_start, expert_store_unprotect_read_aheads, expert_store_wait_for_reads,
    expert_store_write_pass_variables,
};
use crate::engine::kv_pages::{
    KvPageLayout, KvPageTable, kv_page_backend_gpu, kv_page_layout_init, kv_page_table_bytes,
    kv_page_table_fork, kv_page_table_fork_delta_bytes, kv_page_table_free, kv_page_table_init,
    kv_page_table_needs_sync, kv_page_table_prepare_write, kv_page_table_reset_writable,
};
use crate::engine::media::Media;
use crate::engine::pass::{
    PASS_WAIT_GPU, Pass, PassVariable, PassWait, pass_before_yield, pass_current, pass_new,
    pass_set_variables, pass_wait,
};
use crate::engine::safetensors::{
    Tensor as StTensor, TensorIndex, tensor_index_get, tensor_index_open, tensor_read_exact,
};
use crate::engine::sampling::Sampler;
use crate::engine::state_growth::StateGrowthPolicy;
use crate::engine::weights::{
    Tensor as WtTensor, WeightGroup, weight_group_add_generated, weight_group_add_tensor,
    weight_group_add_vector, weight_group_load, weight_group_new, weight_group_required_bytes,
    weight_group_resident_bytes, weight_group_set_resident, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_check_finished,
    gpu_commit, gpu_commit_residency, gpu_count_uncommitted_in_queue, gpu_declare_read,
    gpu_find_kernel, gpu_free, gpu_has_finished, gpu_mark_to_free, gpu_notify_finished,
    gpu_round_up_to_pages, gpu_run_kernel, gpu_select_kernel, gpu_set_resident, gpu_sync,
    gpu_times, gpu_try_alloc_required, gpu_wait_until_finished,
};
use crate::memory::{
    MemoryAdmission, MemoryKind, MemoryRole, MemorySlot, memory_host_alloc_required,
    memory_host_free, memory_pin, memory_set_minimum, memory_slot_init, memory_wait_for_minimum,
};
use crate::model::abi::{
    FamilyOptions, Inkling2Options, ModelCounters, ModelOps, ModelSnapshot, ModelState, Options,
    SnapshotPart, StateRegion,
};
use crate::platform::threads::ThreadsEvent;

mod bench;
mod dispatch;
pub mod mtp;
mod traits_impl;
pub mod vision;

pub use mtp::*;
pub use traits_impl::*;
pub use vision::*;

use dispatch::{
    AttendDecodeParam, AttendPrefillParam, AttendSlabParam, AttnResArgs, AttnResNormArgs,
    Bf16Linear2Args, Fp8DequantParam, KvTarget, LinShape, MoeExpertArgs, MoeGroupIndParam,
    MsgGate3Args, MsgGateArgs, NormParam, QkvrParam, RouteParam, SconvAddArgs, SconvParam,
    SconvPostArgs, SconvRingRef, SconvTarget, SlidePrepParam, SlideStageParam, copy_param,
    encode_moe_experts, encode_moe_experts_indirect, encode_moe_m1_fused, run_attn_res,
    run_attn_res_rmsnorm, run_bf16_linear, run_bf16_linear2, run_copy, run_kv_dual, run_kv_dyn,
    run_msg_gate, run_msg_gate_3_rmsnorm, run_qgrs, run_rmsnorm, run_sconv_dynamic,
    run_sconv_static, run_sconv_static_add, run_sconv_static_post, run_unembed_softcap,
};

// ---- public model.h constants ----

/// Hidden dimension of the Inkling-2-Mini text backbone.
pub const INK2_DIM: c_int = 2304;
/// Number of physical decoder layers stored in the checkpoint.
pub const INK2_PHYS_LAYERS: c_int = 24;
/// First physical layer inside the looped core (`6`).
pub const INK2_CORE_START: c_int = 6;
/// One past the last physical layer inside the looped core (`18`).
pub const INK2_CORE_END: c_int = 18;
/// Number of physical layers repeated inside the looped core (`12`).
pub const INK2_CORE_LAYERS: c_int = INK2_CORE_END - INK2_CORE_START;
/// Number of passes executed over the looped core.
pub const INK2_LOOP_PASSES: c_int = 3;
/// Total unrolled logical layer visits (`24 + 2 * 12 = 48`).
pub const INK2_TOTAL_LAYERS: c_int = INK2_PHYS_LAYERS + (INK2_LOOP_PASSES - 1) * INK2_CORE_LAYERS;

/// Number of layers per Block Attention Residuals span.
pub const INK2_BLOCK_SPAN: c_int = 6;
/// Maximum completed Block Attention Residuals blocks per sequence.
pub const INK2_MAX_BLOCKS: c_int = INK2_PHYS_LAYERS / INK2_BLOCK_SPAN;

/// Padded embedding and unembedding row count in the checkpoint.
pub const INK2_VOCAB_PADDED: c_int = 201_024;
/// Active unpadded vocabulary size.
pub const INK2_VOCAB: c_int = 200_058;
/// Default end-of-sequence token ID.
pub const INK2_EOS_TOKEN: c_int = 200_006;
/// Placeholder token ID replaced by encoded image spans.
pub const INK2_IMAGE_TOKEN: c_int = 200_054;

/// Number of query attention heads.
pub const INK2_HEADS: c_int = 24;
/// Number of key/value attention heads.
pub const INK2_KV_HEADS: c_int = 8;
/// Grouped-query attention repeat factor (`24 / 8 = 3`).
pub const INK2_GQA: c_int = INK2_HEADS / INK2_KV_HEADS;
/// Channel width per attention head.
pub const INK2_HEAD_DIM: c_int = 128;
/// Total query projection width (`24 * 128 = 3072`).
pub const INK2_Q_DIM: c_int = INK2_HEADS * INK2_HEAD_DIM;
/// Total key/value projection width (`8 * 128 = 1024`).
pub const INK2_KV_DIM: c_int = INK2_KV_HEADS * INK2_HEAD_DIM;
/// Relative position bias feature width per head.
pub const INK2_D_REL: c_int = 16;
/// Total relative position projection width (`24 * 16 = 384`).
pub const INK2_R_DIM: c_int = INK2_HEADS * INK2_D_REL;
/// Maximum relative distance table extent.
pub const INK2_REL_EXTENT: c_int = 1024;
/// Sliding-window attention span in tokens.
pub const INK2_WINDOW: c_int = 1024;
/// Short-convolution kernel width.
pub const INK2_SCONV_K: c_int = 4;
/// Short-convolution causal history rows (`4 - 1 = 3`).
pub const INK2_SCONV_HIST: c_int = INK2_SCONV_K - 1;
/// Dynamic short-convolution projection width on global layers (`8 * 4 = 32`).
pub const INK2_SCONV_DYN_DIM: c_int = INK2_KV_HEADS * INK2_SCONV_K;
/// Cross-pass low-rank message gate bottleneck width.
pub const INK2_GATE_RANK: c_int = 64;
/// Number of cross-pass message queries per core layer (`Q`, `K`, `V`, `MLP`).
pub const INK2_MSG_COUNT: c_int = 4;

/// Total routed experts per physical decoder layer.
pub const INK2_EXPERTS: c_int = 128;
/// Routed experts selected per token row.
pub const INK2_TOPK: c_int = 8;
/// SwiGLU intermediate width per routed expert.
pub const INK2_INTER: c_int = 1152;
/// Stacked gate+up row count per routed expert (`2 * 1152 = 2304`).
pub const INK2_W13_ROWS: c_int = 2 * INK2_INTER;
/// Number of initial physical layers quantized in NVFP4 (`0..20`).
pub const INK2_NVFP4_LAYERS: c_int = 20;
/// Quantization block size for NVFP4 routed experts.
pub const INK2_NVFP4_BLOCK: c_int = 16;
/// Quantization block size for MXFP8 routed experts.
pub const INK2_MXFP8_BLOCK: c_int = 32;

/// Number of global full-attention logical visits (`5`, `11x3`, `17x3`, `23`).
pub const INK2_GLOBAL_COUNT: c_int = 8;
/// Number of sliding-window logical visits (`48 - 8 = 40`).
pub const INK2_SLIDE_COUNT: c_int = INK2_TOTAL_LAYERS - INK2_GLOBAL_COUNT;
/// Fixed power-of-two token count stored in each shared global KV page.
pub const INK2_GLOBAL_PAGE_TOKENS: c_int = 256;
/// Global KV page slice index storing MTP context keys.
pub const INK2_MTP_GLOBAL_SLICE_K: c_int = 2 * INK2_GLOBAL_COUNT;
/// Global KV page slice index storing MTP context values.
pub const INK2_MTP_GLOBAL_SLICE_V: c_int = 2 * INK2_GLOBAL_COUNT + 1;

/// Maximum distinct sequence states decoded together in one batched pass.
pub const INK2_MAX_BATCH_ROWS: c_int = 8;
/// Maximum contiguous candidate tokens verified in one speculative pass.
pub const INK2_MAX_VERIFY: c_int = 16;
/// Extra ring slots retained so states can rewind without overwriting history.
pub const INK2_REWIND_MARGIN: c_int = 16;
/// Sliding-window KV ring capacity in rows.
pub const INK2_SLIDE_RING: c_int = INK2_WINDOW + INK2_REWIND_MARGIN;
/// Short-convolution ring capacity in rows.
pub const INK2_SCONV_RING: c_int = INK2_SCONV_HIST + INK2_REWIND_MARGIN;

/// Byte width of one BF16 KV cache row (`1024 * 2 = 2048` bytes).
pub const INK2_BF16_KV_ROW_BYTES: usize = (INK2_KV_DIM as usize) * size_of::<u16>();
/// Byte offset of the 8 FP16 per-head scales inside one FP8 E4M3 KV row.
pub const INK2_FP8_KV_SCALES_OFF: usize = INK2_KV_DIM as usize;
/// Byte width of one packed FP8 E4M3 KV row (`1024 + 8 * 2 = 1040` bytes).
pub const INK2_FP8_KV_ROW_BYTES: usize =
    INK2_FP8_KV_SCALES_OFF + (INK2_KV_HEADS as usize) * size_of::<u16>();

// ---- internal constants ----

/// RMSNorm epsilon from `config.json`.
pub(super) const RMS_EPS: f32 = 1e-6;
/// SwiGLU gate softcap bound.
pub(super) const GATE_SOFTCAP: f32 = 4.0;
/// SwiGLU up softcap bound.
pub(super) const UP_SOFTCAP: f32 = 25.0;
/// Router top-k weight multiplier.
pub(super) const ROUTE_SCALE: f32 = 8.0;
/// Final vocabulary logit softcap bound.
pub(super) const LOGIT_SOFTCAP: f32 = 30.0;
/// Expected `log_scaling_alpha` in `config.json`.
const LOG_SCALING_ALPHA: f64 = 0.1;
/// Expected `log_scaling_n_floor` in `config.json`.
const LOG_SCALING_FLOOR: c_int = 8192;
/// Expected `qk_l2_clip_threshold` in `config.json`.
const QK_L2_CLIP: f64 = 22.627_416_997_969_52;
/// Expected `rel_l2_clip_threshold` in `config.json`.
const REL_L2_CLIP: f64 = 8.0;
/// Validation tolerance for `log_scaling_alpha`.
const ALPHA_TOL: f64 = 1e-6;
/// Validation tolerance for floating-point scaling parameters in `config.json`.
const SCALE_TOL: f64 = 1e-5;

/// Preferred prompt prefill chunk size in tokens.
pub(super) const PREFILL_CHUNK: c_int = 1024;
/// Initial capacity of the GPU global KV page-address table in pages.
const KV_TABLE_START_PAGES: c_int = 16;
/// Geometric growth multiplier for the KV page-address table.
const KV_TABLE_GROW_FACTOR: c_int = 2;
/// Maximum linear growth increment of the KV page-address table in pages.
const KV_TABLE_MAX_GROW_PAGES: c_int = 64;
/// Alignment step of the KV page-address table in pages.
const KV_TABLE_ALIGN_PAGES: c_int = 16;
/// Maximum FlashDecoding key partitions.
pub(super) const MAX_DECODE_PARTS: c_int = 64;
/// Target key rows per FlashDecoding partition for global or multi-row passes.
pub(super) const DECODE_PART_TARGET: c_int = 128;
/// Target key rows per FlashDecoding partition for single-row sliding decode.
pub(super) const DECODE_SLIDE_PART_TARGET: c_int = 64;
/// FP32 elements per FlashDecoding partial (`head_dim + max + sum`).
const DECODE_PART_FLOATS: c_int = INK2_HEAD_DIM + 2;
/// Query rows grouped per threadgroup in multi-row FlashDecoding.
pub(super) const ATTEND_MULTI_ROWS: c_int = 4;
/// Maximum rows that update a short-convolution ring in place without staging.
pub(super) const SCONV_INPLACE_MAX_ROWS: c_int = INK2_SCONV_RING - (INK2_SCONV_K - 1);
/// Head-major Q stride alignment in rows.
const PREFILL_Q_PAD: c_int = 64;
/// Query rows per FlashAttention prefill threadgroup.
pub(super) const PREFILL_Q_GROUP: c_int = 64;
/// Rows dequantized per FP8 prefill BF16 staging slab.
pub(super) const FP8_PREFILL_SLAB_ROWS: c_int = 4096;
/// Standard tiled matrix-matrix M tile size.
pub(super) const MM_TILE_M: c_int = 64;
/// Standard tiled matrix-matrix N tile size.
pub(super) const MM_TILE_N: c_int = 64;
/// Narrow tiled matrix-matrix M tile size.
pub(super) const MM_NARROW_TILE_M: c_int = 32;
/// Maximum N width selecting `ink2_mm_bf16_narrow`.
pub(super) const MM_NARROW_MAX_N: c_int = 128;
/// Minimum prefill rows selecting tiled message-gate matrix kernels.
pub(super) const MSG_GATE_MM_MIN_ROWS: c_int = 32;
/// Routed MoE matrix-matrix tile width.
pub(super) const MOE_MM_TILE: c_int = 64;
/// Maximum pairs grouped into one MoE tile during host grouping.
pub(super) const MOE_MM_GROUP_MAX: c_int = 64;
/// Maximum pair count per tile handled by matrix-vector MoE kernels.
pub(super) const MOE_MV_MAX_M: c_int = 8;
/// Output rows computed per threadgroup in matrix-vector MoE kernels.
pub(super) const MOE_MV_ROWS_PER_TG: c_int = 32;
/// Output channels computed per threadgroup in fused `m = 1` MoE down.
pub(super) const MOE_MV_DOWN_M1_ROWS: u32 = 4;
/// Number of `u32` words in `work.moe_indirect` (5 indirect 3D grids).
const MOE_INDIRECT_UINTS: c_int = 15;
/// Byte offset of `w13` matrix-vector indirect dispatch args.
pub(super) const MOE_IND_OFF_UP_MV: usize = 0;
/// Byte offset of `w2` matrix-vector indirect dispatch args.
pub(super) const MOE_IND_OFF_DN_MV: usize = 3 * size_of::<u32>();
/// Byte offset of activation gather indirect dispatch args.
pub(super) const MOE_IND_OFF_GATHER: usize = 6 * size_of::<u32>();
/// Byte offset of `w13` matrix-matrix indirect dispatch args.
pub(super) const MOE_IND_OFF_UP_MM: usize = 9 * size_of::<u32>();
/// Byte offset of `w2` matrix-matrix indirect dispatch args.
pub(super) const MOE_IND_OFF_DN_MM: usize = 12 * size_of::<u32>();
/// Packed row count of `[wq; gate_attn; wr; sink_proj]` (`6552`).
pub(super) const QGRS_ROWS: c_int = 2 * INK2_Q_DIM + INK2_R_DIM + INK2_HEADS;
/// Packed row count of global `[wk; k_sconv_proj]` or `[wv; v_sconv_proj]` (`1056`).
pub(super) const KV_DYN_ROWS: c_int = INK2_KV_DIM + INK2_SCONV_DYN_DIM;
/// Maximum output width allowed on `mvm_bf16` for verify rows `9..=16`.
pub(super) const BF16_NARROW_MVM_N: c_int = 256;
/// Row stride in floats of `work.logits`.
pub(super) const LOGITS_STRIDE: c_int = INK2_VOCAB;
/// Fallback maximum context length when `options.ctx <= 0`.
const DEFAULT_CTX: c_int = 8192;
/// Minimum tensor byte size eligible for aligned direct I/O reads (1 MiB).
const ALIGN_READ_MIN_BYTES: u64 = 1 << 20;
/// Bit mask verifying 16-byte file offset and span alignment.
const ALIGN_MASK: u64 = 15;
/// Left shift placing BF16 bits into the high half of IEEE-754 FP32.
const BF16_SHIFT: u32 = 16;
/// Stack size allocated for each cooperative pass (4 MiB).
const PASS_STACK_BYTES: usize = 4 << 20;

/// Threadgroup size for row-wise RMSNorm, AttnRes, message prep, and dequant kernels.
pub(super) const ROW_THREADS: u32 = 256;
/// Threadgroup size for `qkvr_prep` kernels.
pub(super) const QKVR_THREADS: u32 = 128;
/// Total Q/K/V/R head groups launched by `qkvr_prep` (`24 + 16 + 24 = 64`).
pub(super) const QKVR_HEADS: u32 = (INK2_HEADS + 2 * INK2_KV_HEADS + INK2_HEADS) as u32;
/// Threadgroup size for FlashDecoding partition kernels.
pub(super) const DECODE_THREADS: u32 = 128;
/// Threadgroup size for FlashDecoding combine and MoE gather kernels.
pub(super) const COMBINE_THREADS: u32 = 32;
/// Threadgroup size for FlashAttention prefill kernels.
pub(super) const PREFILL_THREADS: u32 = 128;
/// Threadgroup size for router top-k and GPU tile-grouping kernels.
pub(super) const ROUTE_THREADS: u32 = 128;
/// Threadgroup size for matrix-vector kernels.
pub(super) const MV_THREADS: u32 = 256;
/// Threadgroup size for tiled matrix-matrix kernels.
pub(super) const MM_THREADS: u32 = 128;
/// Threadgroup size for element-wise copy and softcap kernels.
pub(super) const ELEM_THREADS: u32 = 256;
/// Threadgroup size for short-convolution and MoE combine kernels.
pub(super) const SCONV_THREADS: u32 = 64;
/// Number of floats packed per `float4` vector load.
pub(super) const VEC4_WIDTH: u32 = 4;
/// Output-width threshold selecting 8-way split-K in `mv_bf16`.
pub(super) const BF16_MV_SPLIT_TINY_N: u32 = 128;
/// Output-width threshold selecting 4-way split-K in `mv_bf16`.
pub(super) const BF16_MV_SPLIT_SMALL_N: u32 = 256;
/// Output-width threshold selecting 2-way split-K in `mv_bf16`.
pub(super) const BF16_MV_SPLIT_MID_N: u32 = 1024;
/// Minimum reduction width `k` enabling split-K in `mv_bf16`.
pub(super) const BF16_MV_SPLIT_MIN_K: u32 = 2048;
/// Split-K factor for `n <= 128`.
pub(super) const BF16_MV_SPLIT_TINY: u32 = 8;
/// Split-K factor for `n <= 256`.
pub(super) const BF16_MV_SPLIT_SMALL: u32 = 4;
/// Split-K factor for `n <= 1024`.
pub(super) const BF16_MV_SPLIT_MID: u32 = 2;
/// Output rows handled by one simdgroup in `mv_bf16`.
pub(super) const BF16_MV_ROWS_PER_SG: u32 = 4;
/// Number of simdgroups per `mv_bf16` threadgroup.
pub(super) const BF16_MV_SGS: u32 = 8;
/// Output rows per threadgroup in `ink2_unembed_softcap_m1`.
pub(super) const UNEMBED_M1_ROWS_PER_TG: u32 = 4 * BF16_MV_SGS * BF16_MV_ROWS_PER_SG;
/// Prelude visit index after which the initial GPU batch commits early.
const EARLY_COMMIT_VISIT: c_int = 3;
/// Number of AttnRes queries on global attention layers (`Q`, `K`, `V`).
const ATTNRES_GLOBAL_QUERIES: c_int = 3;
/// Maximum image blocks emitted by `ink2_render_chat_turn`.
const MAX_CHAT_IMAGES: c_int = 16;
/// Upper clamp for thinking effort percentage in `ink2_render_chat_turn`.
const MAX_THINK_PERCENT: c_int = 99;
/// Base-10 step collapsing trailing zeros in `"%.2g"` thinking effort output.
const THINK_TEN_MOD: c_int = 10;

/// Number of checkpoint file spans per routed expert (`w13`, `s13`, `w2`, `s2`).
const EXPERT_PARTS: usize = 4;
/// Packed NVFP4 elements per byte.
const NVFP4_VALUES_PER_BYTE: c_int = 2;
/// Unselected near-miss experts credited per decoded row.
const NEAR_MISSES: usize = INK2_TOPK as usize;
/// Minimum prefill chunk row count enabling full-layer expert read-ahead.
const PREFILL_BULK_ROWS: c_int = 64;
/// Maximum decode/verify rows retained in the latest route inspection table.
const ROUTE_DECODE_CAP: usize = INK2_MAX_VERIFY as usize;
/// Route source code for an expert already resident from demand.
const ROUTE_SOURCE_MEMORY: u8 = 0;
/// Route source code for an expert served from a completed read-ahead.
const ROUTE_SOURCE_AHEAD: u8 = 1;
/// Route source code for an expert whose read-ahead finished while waiting.
const ROUTE_SOURCE_LATE: u8 = 2;
/// Route source code for an expert loaded on demand from SSD.
const ROUTE_SOURCE_SSD: u8 = 4;

/// Byte length of one KV short-convolution ring (`19 * 1024 * 4`).
const CONV_KV_RING_BYTES: usize =
    (INK2_SCONV_RING as usize) * (INK2_KV_DIM as usize) * size_of::<f32>();
/// Byte length of one hidden-width short-convolution ring (`19 * 2304 * 4`).
const CONV_DIM_RING_BYTES: usize =
    (INK2_SCONV_RING as usize) * (INK2_DIM as usize) * size_of::<f32>();
/// Sub-ring byte offset of the key short-convolution ring within one visit.
pub(super) const CONV_K_OFF: usize = 0;
/// Sub-ring byte offset of the value short-convolution ring within one visit.
pub(super) const CONV_V_OFF: usize = CONV_KV_RING_BYTES;
/// Sub-ring byte offset of the post-attention short-convolution ring.
const CONV_ATTN_OFF: usize = 2 * CONV_KV_RING_BYTES;
/// Sub-ring byte offset of the post-MLP short-convolution ring.
pub(super) const CONV_MLP_OFF: usize = 2 * CONV_KV_RING_BYTES + CONV_DIM_RING_BYTES;
/// Total short-convolution ring bytes owned by one logical visit.
const CONV_LAYER_BYTES: usize = 2 * CONV_KV_RING_BYTES + 2 * CONV_DIM_RING_BYTES;
/// Total short-convolution ring bytes across all 48 logical visits.
const CONV_TOTAL_BYTES: usize = (INK2_TOTAL_LAYERS as usize) * CONV_LAYER_BYTES;
/// Byte length of one row of unpadded FP32 vocabulary logits.
const LOGITS_BYTES: usize = (INK2_VOCAB as usize) * size_of::<f32>();
/// Number of short-convolution rings stored per logical visit (`K`, `V`, `attn`, `mlp`).
pub(super) const SCONV_RINGS_PER_LAYER: c_int = 4;
/// Sub-ring index for key short convolution in batched target tables.
const SCONV_KIND_K: c_int = 0;
/// Sub-ring index for value short convolution in batched target tables.
const SCONV_KIND_V: c_int = 1;
/// Sub-ring index for post-attention short convolution in batched target tables.
const SCONV_KIND_ATTN: c_int = 2;
/// Sub-ring index for post-MLP short convolution in batched target tables.
const SCONV_KIND_MLP: c_int = 3;
/// Snapshot `meta[1]` flag recording active MTP rolling rings.
const SNAP_FLAG_MTP: i32 = 1;
/// Snapshot `meta[1]` flag recording FP8 E4M3 KV layout.
const SNAP_FLAG_FP8_KV: i32 = 2;
/// Count of `i32` metadata entries written by `ink2_write_snapshot_parts`.
const SNAP_META_COUNT: c_int = 2;
/// Number of serialized `state_version` increments.
const INK2_STATE_VERSION: c_int = 1;
/// Number of tensors concatenated in packed BF16 projection buffers.
const MAX_PACKED_BF16_TENSORS: usize = 4;
/// Number of resizable `Buf` fields in [`Ink2Work`] (all except `logits`).
const WORK_RESIZABLE_BUF_COUNT: usize = 47;
/// Total `Buf` fields in [`Ink2Work`] (including `logits`).
const WORK_ALL_BUF_COUNT: usize = 48;
/// Number of pass-local variables swapped directly by this module.
const OWN_PASS_VARS: usize = 6;
/// Count of `cur`-sized FP32 scratch buffers (`cur`, `cur2`, `residual`, `pre_loop_cur`, `prev_blk`, `prev_cur`).
const WORK_DIM_BUF_GROUP_A: u64 = 6;
/// Count of `q_in`/`k_in`/`v_in` FP32 scratch buffers.
const WORK_DIM_BUF_GROUP_B: u64 = 3;
/// Count of `q_raw`/`gate`/`attn_out` FP32 scratch buffers.
const WORK_Q_DIM_BUFS: u64 = 3;
/// Count of `k_raw`/`k_conv`/`v_raw`/`v_conv` FP32 scratch buffers.
const WORK_KV_DIM_BUFS: u64 = 4;
/// Count of `r_raw`/`r_out` FP32 scratch buffers.
const WORK_R_DIM_BUFS: u64 = 2;
/// Count of `ptok`/`tp` `i32` scratch buffers.
const WORK_PAIR_INT_BUFS: u64 = 2;
/// Count of `tiles`/`mm_tiles` descriptor buffers.
const WORK_TILE_BUFS: u64 = 2;
/// Count of `deq_k`/`deq_v` BF16 KV staging slab buffers.
const WORK_SLAB_BUFS: u64 = 2;
/// Two softmax state floats (`max`, `sum`) per head in `work.slab_ml`.
const SLAB_ML_FLOATS: usize = 2;
/// Number of concatenated vectors (`[h, m]`) per message gate input.
const MSG_CAT_VECTORS: usize = 2;
/// Global KV slices per attention layer (`K` and `V`).
const KV_SLICES_PER_LAYER: c_int = 2;
/// Number of MLP message stream index inside `work.msg` (`[Q, K, V, MLP]`).
const MSG_STREAM_MLP_IDX: usize = 3;
/// MTP tap index for the final normalized output stream.
const MTP_TAP_FINAL_IDX: c_int = 3;
/// Read-ahead queue capacity multiplier when prefetching a whole expert layer.
const PREFETCH_LAYER_CAP_MULT: c_int = 2;
/// Forward pass logits mode computing no unembedding.
const LOGITS_NONE: c_int = 0;
/// Forward pass logits mode computing last-row logits only.
const LOGITS_LAST: c_int = 1;
/// Forward pass logits mode computing every row's logits.
const LOGITS_ALL: c_int = 2;

// ---- public model.h structs ----

/// One logical layer visit in the 48-step unrolled execution schedule.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Ink2Visit {
    /// Physical layer index in `0..24`.
    pub phys: c_int,
    /// Loop pass index (`0` outside loop or first core pass; `1` or `2` on repeats).
    pub loop_pass: c_int,
    /// Index inside the core loop (`0..12`), or `-1` for prelude and postlude.
    pub loop_idx: c_int,
    /// Nonzero for full-attention layers (physical `5`, `11`, `17`, `23`).
    pub is_global: c_int,
    /// Nonzero when this layer starts a new AttnRes block (`0`, `6`, `12`, `18`).
    pub is_boundary: c_int,
    /// Index into the 8 global KV buffers when `is_global != 0`, else `-1`.
    pub global_slot: c_int,
    /// Index into the 40 sliding KV rings when `is_global == 0`, else `-1`.
    pub slide_slot: c_int,
}

/// One grouped-expert work tile matching `Ink2MoeTile` in `inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Ink2MoeTile {
    /// Expert index in `0..128`.
    pub expert: u32,
    /// First pair index in the grouped `ptok`/`pw` arrays.
    pub start: u32,
    /// Number of pairs in this tile (`1..=64`).
    pub count: u32,
    /// Alignment padding.
    pub pad: u32,
}

// ---- shared conversion helpers ----

/// Returns a zeroed empty GPU buffer descriptor.
pub(super) const fn empty_buf() -> Buf {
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

/// Converts a `safetensors::Tensor` descriptor into a `weights::Tensor` descriptor.
pub(super) const fn to_weight_tensor(t: StTensor) -> WtTensor {
    WtTensor {
        fd: t.fd,
        off: t.off,
        size: t.size,
        dtype: t.dtype,
        shape: t.shape,
        ndim: t.ndim,
    }
}

/// Returns a zeroed [`MemorySlot`] suitable for static initialization.
const fn empty_memory_slot() -> MemorySlot {
    MemorySlot {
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
    }
}

/// Returns a zeroed [`ExpertStoreCounts`] record for static initialization.
const fn empty_counts() -> ExpertStoreCounts {
    ExpertStoreCounts {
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
    }
}

/// Returns a zeroed [`StTensor`] placeholder for static array slots.
const fn empty_st_tensor() -> StTensor {
    StTensor {
        fd: -1,
        off: 0,
        size: 0,
        dtype: 0,
        shape: [0; 5],
        ndim: 0,
    }
}

// ---- internal state structs ----

/// One BF16 linear weight matrix of shape `[n, k]`.
#[derive(Clone, Copy)]
pub(super) struct Bf16Lin {
    /// Raw BF16 weight buffer in GPU memory.
    pub w: Buf,
    /// Output row count.
    pub n: c_int,
    /// Input column count.
    pub k: c_int,
}

impl Bf16Lin {
    /// Returns an empty zero-sized linear weight descriptor.
    const fn empty() -> Self {
        Self {
            w: empty_buf(),
            n: 0,
            k: 0,
        }
    }
}

/// Cross-pass message controller weights for one loop sub-stream.
#[derive(Clone, Copy)]
pub(super) struct MsgController {
    /// Low-rank down projection `[64, 4608]` in BF16.
    pub down: Bf16Lin,
    /// Forget gate projection `[2304, 64]` in BF16.
    pub forget_w: Buf,
    /// Gain gate projection `[2304, 64]` in BF16.
    pub gain_w: Buf,
}

impl MsgController {
    /// Returns an empty message controller descriptor.
    const fn empty() -> Self {
        Self {
            down: Bf16Lin::empty(),
            forget_w: empty_buf(),
            gain_w: empty_buf(),
        }
    }
}

/// All dense weights for one of the 24 physical decoder layers.
#[derive(Clone, Copy)]
pub(super) struct PhysLayer {
    /// Nonzero for full-attention layers (`5`, `11`, `17`, `23`).
    pub is_global: c_int,
    /// Nonzero for core looped layers (`6..18`).
    pub is_loop: c_int,
    /// Nonzero for NVFP4 layers (`0..20`); zero for MXFP8 layers (`20..24`).
    pub is_nvfp4: c_int,
    /// Attention AttnRes query (`[2304]` or `[3, 2304]` FP32; unused on layer 0).
    pub attn_query: Buf,
    /// MLP AttnRes query (`[2304]` FP32).
    pub mlp_query: Buf,
    /// Pre-attention RMSNorm weight on sliding layers (`[2304]` FP32).
    pub attn_norm: Buf,
    /// Query input RMSNorm weight on global layers (`[2304]` FP32).
    pub q_norm: Buf,
    /// Key input RMSNorm weight on global layers (`[2304]` FP32).
    pub k_norm: Buf,
    /// Value input RMSNorm weight on global layers (`[2304]` FP32).
    pub v_norm: Buf,
    /// Pre-MLP RMSNorm weight (`[2304]` FP32).
    pub mlp_norm: Buf,
    /// Query cross-pass message controller (`is_loop != 0`).
    pub ctrl_q: MsgController,
    /// Key cross-pass message controller (`is_loop != 0`).
    pub ctrl_k: MsgController,
    /// Value cross-pass message controller (`is_loop != 0`).
    pub ctrl_v: MsgController,
    /// MLP cross-pass message controller (`is_loop != 0`).
    pub ctrl_mlp: MsgController,
    /// Packed `[wq; gate_attn; wr; sink_proj]` BF16 buffer (`6552 x 2304`).
    pub qgrs_w: Buf,
    /// Packed global `[wk; k_sconv_proj]` BF16 buffer (`1056 x 2304`).
    pub wk_dyn_w: Buf,
    /// Packed global `[wv; v_sconv_proj]` BF16 buffer (`1056 x 2304`).
    pub wv_dyn_w: Buf,
    /// Query projection view aliasing `qgrs_w`.
    pub wq: Bf16Lin,
    /// Key projection (owned on sliding layers, view into `wk_dyn_w` on global).
    pub wk: Bf16Lin,
    /// Value projection (owned on sliding layers, view into `wv_dyn_w` on global).
    pub wv: Bf16Lin,
    /// Attention output projection `[2304, 3072]` in BF16.
    pub wo: Bf16Lin,
    /// Transposed relative position bias projection `[1024, 16]` in BF16.
    pub rel_proj_t: Buf,
    /// Query L2 clip scale vector (FP32).
    pub q_clip_scale: Buf,
    /// Relative feature L2 clip scale vector (FP32).
    pub rel_clip_scale: Buf,
    /// Key short-convolution filter weights (FP32).
    pub k_sconv_w: Buf,
    /// Value short-convolution filter weights (FP32).
    pub v_sconv_w: Buf,
    /// Post-attention static short-convolution filter weights `[2304, 4]` (FP32).
    pub attn_sconv_w: Buf,
    /// Post-MLP static short-convolution filter weights `[2304, 4]` (FP32).
    pub mlp_sconv_w: Buf,
    /// MoE router projection `[128, 2304]` in BF16.
    pub router_w: Bf16Lin,
    /// MoE router bias `[128]` in FP32.
    pub router_bias: Buf,
    /// Precomputed NVFP4 `w13` scale factors `[128]` in FP32 (layers `0..20`).
    pub f13: Buf,
    /// Precomputed NVFP4 `w2` scale factors `[128]` in FP32 (layers `0..20`).
    pub f2: Buf,
}

impl PhysLayer {
    /// Returns an empty zero-initialized physical layer descriptor.
    const fn empty() -> Self {
        Self {
            is_global: 0,
            is_loop: 0,
            is_nvfp4: 0,
            attn_query: empty_buf(),
            mlp_query: empty_buf(),
            attn_norm: empty_buf(),
            q_norm: empty_buf(),
            k_norm: empty_buf(),
            v_norm: empty_buf(),
            mlp_norm: empty_buf(),
            ctrl_q: MsgController::empty(),
            ctrl_k: MsgController::empty(),
            ctrl_v: MsgController::empty(),
            ctrl_mlp: MsgController::empty(),
            qgrs_w: empty_buf(),
            wk_dyn_w: empty_buf(),
            wv_dyn_w: empty_buf(),
            wq: Bf16Lin::empty(),
            wk: Bf16Lin::empty(),
            wv: Bf16Lin::empty(),
            wo: Bf16Lin::empty(),
            rel_proj_t: empty_buf(),
            q_clip_scale: empty_buf(),
            rel_clip_scale: empty_buf(),
            k_sconv_w: empty_buf(),
            v_sconv_w: empty_buf(),
            attn_sconv_w: empty_buf(),
            mlp_sconv_w: empty_buf(),
            router_w: Bf16Lin::empty(),
            router_bias: empty_buf(),
            f13: empty_buf(),
            f2: empty_buf(),
        }
    }
}

/// Per-expert GPU device addresses matching `Ink2ExpertRef` in `inkling2.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct ExpertRef {
    /// Device address of packed `w13` weights.
    pub w13: u64,
    /// Device address of `w13` block scales.
    pub s13: u64,
    /// Device address of packed `w2` weights.
    pub w2: u64,
    /// Device address of `w2` block scales.
    pub s2: u64,
}

/// Routed experts of one physical layer held by the active pass until GPU sync.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HeldExperts {
    /// Physical layer index currently holding individual expert references.
    pub layer: c_int,
    /// Count of held expert indices inside `experts`.
    pub n: c_int,
    /// Held expert indices within `layer`.
    pub experts: [c_int; INK2_EXPERTS as usize],
}

/// Per-sequence attention and short-convolution state.
#[repr(C)]
pub(super) struct Ink2State {
    /// Paged global K and V caches with copy-on-write prefix sharing.
    pub global_kv: KvPageTable,
    /// Rolling K and V rings (BF16 or packed FP8) for all 40 sliding visits.
    pub slide_kv: Buf,
    /// Rolling FP32 short-convolution rings for all 48 logical visits.
    pub conv_ring: Buf,
    /// Optional MTP draft head context KV and Markov feature caches.
    pub mtp: Ink2MtpState,
}

/// Saved rolling state at one sequence position with optional logits.
struct Ink2Snapshot {
    /// Number of positions already processed when captured.
    pos: c_int,
    /// Host buffer holding `slide_kv`, `conv_ring`, and optional MTP rolling rings.
    rows: *mut u8,
    /// Optional host buffer holding `INK2_VOCAB` FP32 logits, or null.
    logits: *mut f32,
}

/// Per-pass reusable GPU scratch buffers.
#[repr(C)]
pub(super) struct Ink2Work {
    /// Row capacity currently allocated across row-scaled buffers.
    pub cap_rows: c_int,
    /// Padded head-major Q row stride (multiple of `PREFILL_Q_PAD`).
    pub q_stride: c_int,
    /// Row capacity currently allocated in `logits`.
    pub logits_rows: c_int,
    /// Input token IDs `[cap_rows]`.
    pub ids: Buf,
    /// Active hidden residual stream `[cap_rows, 2304]`.
    pub cur: Buf,
    /// Secondary activation buffer `[cap_rows, 2304]`.
    pub cur2: Buf,
    /// Post-attention residual stream `[cap_rows, 2304]`.
    pub residual: Buf,
    /// Saved pre-loop hidden state `[cap_rows, 2304]`.
    pub pre_loop_cur: Buf,
    /// Prior loop pass completed block `[cap_rows, 2304]`.
    pub prev_blk: Buf,
    /// Prior loop pass final partial state `[cap_rows, 2304]`.
    pub prev_cur: Buf,
    /// Stacked AttnRes completed blocks `[4, cap_rows, 2304]`.
    pub blk: Buf,
    /// Retrieved cross-pass message streams `[4, cap_rows, 2304]`.
    pub msg: Buf,
    /// AttnRes output buffer `[3, cap_rows, 2304]`.
    pub attn_in: Buf,
    /// Normalized query / MLP input stream `[cap_rows, 2304]`.
    pub q_in: Buf,
    /// Normalized key input stream `[cap_rows, 2304]`.
    pub k_in: Buf,
    /// Normalized value input stream `[cap_rows, 2304]`.
    pub v_in: Buf,
    /// Concatenated normalized `[h, m]` message inputs `[3, cap_rows, 4608]`.
    pub msg_cat: Buf,
    /// Low-rank message bottleneck activations `[3, cap_rows, 64]`.
    pub msg_g: Buf,
    /// Gated message outputs `[3, cap_rows, 2304]`.
    pub msg_gated: Buf,
    /// Raw query projection `[cap_rows, 3072]`.
    pub q_raw: Buf,
    /// Raw key projection `[cap_rows, 1024]`.
    pub k_raw: Buf,
    /// Short-convolved keys `[cap_rows, 1024]`.
    pub k_conv: Buf,
    /// Raw value projection `[cap_rows, 1024]`.
    pub v_raw: Buf,
    /// Short-convolved values `[cap_rows, 1024]`.
    pub v_conv: Buf,
    /// Dynamic short-convolution filter weights `[cap_rows, 32]`.
    pub dyn_w: Buf,
    /// Raw relative bias features `[cap_rows, 384]`.
    pub r_raw: Buf,
    /// Clipped relative bias features `[cap_rows, 384]`.
    pub r_out: Buf,
    /// Attention output gate values `[cap_rows, 3072]`.
    pub gate: Buf,
    /// Per-head attention sink logits `[cap_rows, 24]`.
    pub sink: Buf,
    /// Head-major BF16 query tensor `[24, q_stride, 128]`.
    pub q_hm: Buf,
    /// FlashDecoding partial softmax and accumulators.
    pub part: Buf,
    /// Gated attention output `[cap_rows, 3072]`.
    pub attn_out: Buf,
    /// BF16 staged/dequantized K slab for prefill attention.
    pub deq_k: Buf,
    /// BF16 staged/dequantized V slab for prefill attention.
    pub deq_v: Buf,
    /// Running softmax `(max, sum)` state for multi-slab FP8 global prefill.
    pub slab_ml: Buf,
    /// Router logits `[cap_rows, 128]`.
    pub route_logits: Buf,
    /// Selected top-8 expert IDs.
    pub route_ids: Buf,
    /// Selected top-8 routing weights.
    pub route_w: Buf,
    /// Grouped pair-to-token index map.
    pub ptok: Buf,
    /// Grouped pair routing weights.
    pub pw: Buf,
    /// Inverse `(token, slot) -> pair` map.
    pub tp: Buf,
    /// Primary MoE tile descriptor array.
    pub tiles: Buf,
    /// Large-tile matrix-matrix MoE descriptor array for indirect dispatch.
    pub mm_tiles: Buf,
    /// Indirect 3D grid arguments written by GPU tile grouping.
    pub moe_indirect: Buf,
    /// Streaming per-pass expert device address table `[128]`.
    pub expert_table: Buf,
    /// Gathered FP16 activations entering matrix-matrix `w13` kernels.
    pub x_bf16: Buf,
    /// Expert SwiGLU hidden activations entering `w2` kernels.
    pub h_bf16: Buf,
    /// Per-pair weighted `w2` output vectors `[npairs, 2304]`.
    pub y_pair: Buf,
    /// Final vocabulary logits `[logits_rows, INK2_VOCAB]`.
    pub logits: Buf,
    /// Batched per-row short-convolution target descriptors.
    pub sconv_tgt: Buf,
    /// Batched per-row KV cache target descriptors.
    pub kv_tgt: Buf,
    /// MTP draft head scratch workspace.
    pub mtp: Ink2MtpWork,
}

impl Ink2Work {
    /// Returns a zeroed [`Ink2Work`] descriptor.
    const fn zeroed() -> Self {
        // SAFETY: `Ink2Work` is `#[repr(C)]` containing only integers and `Buf` structs.
        unsafe { MaybeUninit::zeroed().assume_init() }
    }
}

/// Parameters copied into `weight_group_add_generated` for NVFP4 scale factors.
#[repr(C)]
#[derive(Clone, Copy)]
struct FactorFillParam {
    /// Per-expert `amax` tensor `[128]` FP32.
    amax: StTensor,
    /// Outer scale denominator tensor `[1]` FP32.
    denom: StTensor,
}

/// Parameters copied into `weight_group_add_generated` for cross-pass query merge.
#[repr(C)]
#[derive(Clone, Copy)]
struct MsgQueryFillParam {
    /// Source `[12, 2, 2304]` Q/MLP cross-pass queries.
    q_mlp: StTensor,
    /// Source `[12, 2, 2304]` K/V cross-pass queries.
    kv: StTensor,
}

/// Parameters copied into `weight_group_add_generated` for packed BF16 linears.
#[repr(C)]
#[derive(Clone, Copy)]
struct PackedBf16FillParam {
    /// Active tensor count (`1..=4`).
    count: c_int,
    /// Source checkpoint tensors concatenated along rows.
    tensors: [StTensor; MAX_PACKED_BF16_TENSORS],
}

/// Compiled Metal compute pipeline indices resolved on first load.
#[derive(Clone, Copy)]
pub(super) struct Kernels {
    /// Single-row BF16 matrix-vector kernel `mv_bf16`.
    pub mv_bf16: c_int,
    /// Dual single-row BF16 matrix-vector kernel `mv_bf16_2`.
    pub mv_bf16_2: c_int,
    /// Small-batch BF16 matrix-vector kernel `mvm_bf16`.
    pub mvm_bf16: c_int,
    /// Dual small-batch BF16 matrix-vector kernel `mvm_bf16_2`.
    pub mvm_bf16_2: c_int,
    /// Tiled BF16 matrix-matrix kernel `mm_bf16`.
    pub mm_bf16: c_int,
    /// Narrow tiled BF16 matrix-matrix kernel `ink2_mm_bf16_narrow`.
    pub mm_bf16_narrow: c_int,
    /// Packed 4-way Q/gate/R/sink `m = 1` kernel `ink2_qgrs_mv`.
    pub qgrs_mv: c_int,
    /// Packed 4-way Q/gate/R/sink small-batch kernel `ink2_qgrs_mvm`.
    pub qgrs_mvm: c_int,
    /// Packed 4-way Q/gate/R/sink tiled kernel `ink2_qgrs_mm`.
    pub qgrs_mm: c_int,
    /// Dual-input K/V small-batch kernel `ink2_kv_dual_mvm`.
    pub kv_dual_mvm: c_int,
    /// Packed global KV + dynamic-conv small-batch kernel `ink2_kv_dyn_mvm`.
    pub kv_dyn_mvm: c_int,
    /// Packed global KV + dynamic-conv tiled kernel `ink2_kv_dyn_mm`.
    pub kv_dyn_mm: c_int,
    /// Token embedding lookup and RMSNorm kernel `ink2_embed_norm`.
    pub embed_norm: c_int,
    /// Weighted RMSNorm kernel `ink2_rmsnorm`.
    pub rmsnorm: c_int,
    /// Three-stream weighted RMSNorm kernel `ink2_rmsnorm_3`.
    pub rmsnorm_3: c_int,
    /// Block Attention Residuals kernel `ink2_attn_res`.
    pub attn_res: c_int,
    /// Fused AttnRes + weighted RMSNorm kernel `ink2_attn_res_rmsnorm`.
    pub attn_res_rmsnorm: c_int,
    /// Single-stream message concat+norm kernel `ink2_msg_cat_norm`.
    pub msg_cat_norm: c_int,
    /// Three-stream message concat+norm kernel `ink2_msg_cat_norm_3`.
    pub msg_cat_norm_3: c_int,
    /// Three-stream message down projection `mvm` kernel `ink2_msg_down_3`.
    pub msg_down_3: c_int,
    /// Three-stream message down projection `mm` kernel `ink2_msg_down_3_mm`.
    pub msg_down_3_mm: c_int,
    /// Single-stream message gate apply kernel `ink2_msg_gate_apply`.
    pub msg_gate_apply: c_int,
    /// Three-stream message gate apply kernel `ink2_msg_gate_apply_3`.
    pub msg_gate_apply_3: c_int,
    /// Single-stream tiled message gate apply kernel `ink2_msg_gate_apply_mm`.
    pub msg_gate_apply_mm: c_int,
    /// Three-stream tiled message gate apply kernel `ink2_msg_gate_apply_3_mm`.
    pub msg_gate_apply_3_mm: c_int,
    /// Static short-convolution kernel `ink2_sconv_static`.
    pub sconv_static: c_int,
    /// Batched static short-convolution kernel `ink2_sconv_static_batched`.
    pub sconv_static_batched: c_int,
    /// Fused post-attention short-conv + residual kernel `ink2_sconv_static_post`.
    pub sconv_static_post: c_int,
    /// Batched post-attention short-conv kernel `ink2_sconv_static_post_batched`.
    pub sconv_static_post_batched: c_int,
    /// Fused post-MLP short-conv + residual kernel `ink2_sconv_static_add`.
    pub sconv_static_add: c_int,
    /// Dynamic short-convolution kernel `ink2_sconv_dynamic`.
    pub sconv_dynamic: c_int,
    /// Batched dynamic short-convolution kernel `ink2_sconv_dynamic_batched`.
    pub sconv_dynamic_batched: c_int,
    /// Multi-row short-convolution ring tail save kernel `ink2_sconv_ring_save`.
    pub sconv_ring_save: c_int,
    /// BF16 Q/K/V/R head prep kernel `ink2_qkvr_prep`.
    pub qkvr_prep: c_int,
    /// FP8 Q/K/V/R head prep kernel `ink2_qkvr_prep_fp8`.
    pub qkvr_prep_fp8: c_int,
    /// Fused `m = 1` BF16 short-conv + Q/K/V/R prep `ink2_sconv_qkvr_prep_m1`.
    pub sconv_qkvr_m1: c_int,
    /// Fused `m = 1` FP8 short-conv + Q/K/V/R prep `ink2_sconv_qkvr_prep_fp8_m1`.
    pub sconv_qkvr_fp8_m1: c_int,
    /// Fused batched BF16 short-conv + Q/K/V/R prep `ink2_sconv_qkvr_prep_batched`.
    pub sconv_qkvr_batched: c_int,
    /// Fused batched FP8 short-conv + Q/K/V/R prep `ink2_sconv_qkvr_prep_fp8_batched`.
    pub sconv_qkvr_fp8_batched: c_int,
    /// BF16 sliding prefill history staging kernel `ink2_slide_kv_stage`.
    pub slide_kv_stage: c_int,
    /// FP8 sliding prefill history staging kernel `ink2_slide_kv_stage_fp8`.
    pub slide_kv_stage_fp8: c_int,
    /// BF16 sliding prefill Q/K/V/R prep kernel `ink2_qkvr_prep_slide_prefill`.
    pub qkvr_prep_slide_prefill: c_int,
    /// FP8 sliding prefill Q/K/V/R prep kernel `ink2_qkvr_prep_fp8_slide_prefill`.
    pub qkvr_prep_fp8_slide_prefill: c_int,
    /// BF16 single-row FlashDecoding partition kernel `ink2_attend_part_rel`.
    pub attend_part_rel: c_int,
    /// FP8 single-row FlashDecoding partition kernel `ink2_attend_part_fp8_rel`.
    pub attend_part_fp8_rel: c_int,
    /// BF16 multi-row FlashDecoding partition kernel `ink2_attend_part_rel_multi`.
    pub attend_part_rel_multi: c_int,
    /// FP8 multi-row FlashDecoding partition kernel `ink2_attend_part_fp8_rel_multi`.
    pub attend_part_fp8_rel_multi: c_int,
    /// FlashDecoding partition combine kernel `ink2_attend_combine`.
    pub attend_combine: c_int,
    /// FlashAttention prefill kernel with relative bias `ink2_attend_prefill_rel`.
    pub attend_prefill_rel: c_int,
    /// FP8-to-BF16 KV dequantization kernel `ink2_fp8_dequant_kv`.
    pub fp8_dequant_kv: c_int,
    /// Multi-slab FlashAttention prefill kernel `ink2_attend_prefill_slab_rel`.
    pub attend_prefill_slab_rel: c_int,
    /// Router top-k kernel `ink2_route_topk`.
    pub route_topk: c_int,
    /// Single-row router top-k kernel `ink2_route_topk_m1`.
    pub route_topk_m1: c_int,
    /// GPU decode indirect MoE grouping kernel `ink2_moe_group_indirect`.
    pub moe_group_indirect: c_int,
    /// GPU prefill indirect MoE grouping kernel `ink2_moe_group_prefill`.
    pub moe_group_prefill: c_int,
    /// Activation gather to FP16 kernel `ink2_moe_gather_f16`.
    pub moe_gather_f16: c_int,
    /// NVFP4 `m = 1` gate+up kernel `ink2_moe_nvfp4_up_m1`.
    pub nv_up_m1: c_int,
    /// NVFP4 matrix-vector gate+up kernel `ink2_moe_nvfp4_up_mv`.
    pub nv_up_mv: c_int,
    /// NVFP4 matrix-vector down kernel `ink2_moe_nvfp4_down_mv`.
    pub nv_dn_mv: c_int,
    /// NVFP4 fused `m = 1` down+combine+sconv kernel `ink2_moe_nvfp4_down_combine_m1`.
    pub nv_dn_comb_m1: c_int,
    /// NVFP4 tiled matrix-matrix gate+up kernel `ink2_moe_nvfp4_up_mm_f16`.
    pub nv_up_mm_f16: c_int,
    /// NVFP4 tiled matrix-matrix down kernel `ink2_moe_nvfp4_down_mm_f16`.
    pub nv_dn_mm_f16: c_int,
    /// MXFP8 `m = 1` gate+up kernel `ink2_moe_mxfp8_up_m1`.
    pub mx_up_m1: c_int,
    /// MXFP8 matrix-vector gate+up kernel `ink2_moe_mxfp8_up_mv`.
    pub mx_up_mv: c_int,
    /// MXFP8 matrix-vector down kernel `ink2_moe_mxfp8_down_mv`.
    pub mx_dn_mv: c_int,
    /// MXFP8 fused `m = 1` down+combine+sconv kernel `ink2_moe_mxfp8_down_combine_m1`.
    pub mx_dn_comb_m1: c_int,
    /// MXFP8 tiled matrix-matrix gate+up kernel `ink2_moe_mxfp8_up_mm_f16`.
    pub mx_up_mm_f16: c_int,
    /// MXFP8 tiled matrix-matrix down kernel `ink2_moe_mxfp8_down_mm_f16`.
    pub mx_dn_mm_f16: c_int,
    /// Routed MoE pair-combine kernel `ink2_moe_combine`.
    pub moe_combine: c_int,
    /// Batched fused MoE combine + short-conv + residual add kernel.
    pub moe_combine_sconv_add_batched: c_int,
    /// Element-wise float copy kernel `ink2_copy`.
    pub copy: c_int,
    /// Loop-pass reset and cross-pass copy kernel `ink2_loop_reset_copy`.
    pub loop_reset_copy: c_int,
    /// Fused `m = 1` unembed + softcap kernel `ink2_unembed_softcap_m1`.
    pub unembed_softcap_m1: c_int,
    /// Fused small-batch unembed + softcap kernel `ink2_unembed_softcap`.
    pub unembed_softcap: c_int,
    /// Standalone logit softcap kernel `ink2_logit_softcap`.
    pub logit_softcap: c_int,
}

impl Kernels {
    /// Returns a zeroed kernel table prior to `gpu_find_kernel` lookup.
    const fn zeroed() -> Self {
        // SAFETY: Every field in `Kernels` is `c_int`.
        unsafe { MaybeUninit::zeroed().assume_init() }
    }
}

/// Process-wide loaded model handles, weights, expert store, and counters.
pub(super) struct GlobalState {
    /// Active Metal GPU handle.
    pub gpu: *mut Gpu,
    /// Workspace memory slot registered by the model host.
    pub work_slot: *mut MemorySlot,
    /// Automatic state memory slot accounting for KV pages and snapshots.
    pub state_slot: MemorySlot,
    /// Open safetensors checkpoint index.
    pub checkpoint: *mut TensorIndex,
    /// Dense text, MTP, and vision metadata weight group.
    pub text_weights: *mut WeightGroup,
    /// SSD-backed routed expert store across all 24 physical layers.
    pub experts_store: *mut ExpertStore,
    /// File span table `[24][128][4]` backing `experts_store`.
    pub expert_spans:
        [[[FileSpan; EXPERT_PARTS]; INK2_EXPERTS as usize]; INK2_PHYS_LAYERS as usize],
    /// Span count per physical layer (`4` each).
    pub expert_span_counts: [c_int; INK2_PHYS_LAYERS as usize],
    /// Resident GPU expert address table per physical layer.
    pub layer_table: [Buf; INK2_PHYS_LAYERS as usize],
    /// Slot-mapping generation cached in each `layer_table[l]`.
    pub layer_table_gen: [u64; INK2_PHYS_LAYERS as usize],
    /// Nonzero once `expert_store_start` has executed.
    pub store_started: c_int,
    /// Active runtime options copied from the latest `load` call.
    pub opt: Options,
    /// End-of-sequence stop token ID read from `config.json`.
    pub eos_token: c_int,
    /// Unrolled 48-visit execution schedule.
    pub schedule: [Ink2Visit; INK2_TOTAL_LAYERS as usize],
    /// Dense weight descriptors for all 24 physical layers.
    pub layers: [PhysLayer; INK2_PHYS_LAYERS as usize],
    /// Token embedding table `[201024, 2304]` BF16.
    pub embed_w: Buf,
    /// Post-embedding RMSNorm weights `[2304]` FP32.
    pub embed_norm: Buf,
    /// Merged cross-pass message queries `[12, 4, 2304]` FP32.
    pub msg_queries: Buf,
    /// Final output AttnRes query `[2304]` FP32.
    pub output_query: Buf,
    /// Final RMSNorm weights `[2304]` FP32.
    pub final_norm: Buf,
    /// Vocabulary unembedding table `[201024, 2304]` BF16.
    pub unembed_w: Buf,
    /// Minimum bytes required for a full `PREFILL_CHUNK` prompt pass.
    pub required_bytes: u64,
    /// Cached decode row count from the prior `prepare_rows` admission.
    pub prepare_prev_rows: c_int,
    /// Cached `work_slot.payload` from the prior `prepare_rows` admission.
    pub prepare_prev_payload: u64,
    /// Cumulative decoded token rows.
    pub decode_rows_count: u64,
    /// Cumulative prefilled token rows.
    pub prefill_rows_count: u64,
    /// Cumulative wall seconds spent in decode and verify passes.
    pub decode_seconds_total: f64,
    /// Cumulative GPU busy seconds spent in decode and verify passes.
    pub decode_gpu_seconds_total: f64,
    /// Active 1-based logical visit index during prompt prefill (`0` when idle).
    pub prefill_layer_now: c_int,
    /// Active prompt token count including replay estimate (`0` when idle).
    pub prefill_rows_now: c_int,
    /// Expert-store deltas accumulated across decode/verify passes.
    pub decode_stats: ExpertStoreCounts,
    /// Expert-store deltas accumulated across prefill passes.
    pub prefill_stats: ExpertStoreCounts,
    /// Routed expert IDs from the latest decode/verify step.
    pub route_id: [[[u16; INK2_TOPK as usize]; INK2_TOTAL_LAYERS as usize]; ROUTE_DECODE_CAP],
    /// Route source codes from the latest decode/verify step.
    pub route_from: [[[u8; INK2_TOPK as usize]; INK2_TOTAL_LAYERS as usize]; ROUTE_DECODE_CAP],
    /// Monotonic step stamps confirming complete route capture per row and visit.
    pub route_step: [[u64; INK2_TOTAL_LAYERS as usize]; ROUTE_DECODE_CAP],
    /// Latest decode/verify route step counter.
    pub route_steps: u64,
    /// Compiled Metal compute pipeline indices.
    pub kernels: Kernels,
}

impl GlobalState {
    /// Returns the zero-initialized static [`GlobalState`] with default EOS token.
    const fn new() -> Self {
        Self {
            gpu: ptr::null_mut(),
            work_slot: ptr::null_mut(),
            state_slot: empty_memory_slot(),
            checkpoint: ptr::null_mut(),
            text_weights: ptr::null_mut(),
            experts_store: ptr::null_mut(),
            expert_spans: [[[FileSpan {
                fd: 0,
                off: 0,
                len: 0,
            }; EXPERT_PARTS]; INK2_EXPERTS as usize];
                INK2_PHYS_LAYERS as usize],
            expert_span_counts: [0; INK2_PHYS_LAYERS as usize],
            layer_table: [empty_buf(); INK2_PHYS_LAYERS as usize],
            layer_table_gen: [0; INK2_PHYS_LAYERS as usize],
            store_started: 0,
            opt: Options {
                ctx: 0,
                dump_fd: -1,
                routes_fd: -1,
                draft: 0,
                lookup: 0,
                quiet: 0,
                family: FamilyOptions {
                    inkling2: Inkling2Options { fp8_kv: 0 },
                },
            },
            eos_token: INK2_EOS_TOKEN,
            schedule: [Ink2Visit {
                phys: 0,
                loop_pass: 0,
                loop_idx: 0,
                is_global: 0,
                is_boundary: 0,
                global_slot: 0,
                slide_slot: 0,
            }; INK2_TOTAL_LAYERS as usize],
            layers: [PhysLayer::empty(); INK2_PHYS_LAYERS as usize],
            embed_w: empty_buf(),
            embed_norm: empty_buf(),
            msg_queries: empty_buf(),
            output_query: empty_buf(),
            final_norm: empty_buf(),
            unembed_w: empty_buf(),
            required_bytes: 0,
            prepare_prev_rows: 0,
            prepare_prev_payload: 0,
            decode_rows_count: 0,
            prefill_rows_count: 0,
            decode_seconds_total: 0.0,
            decode_gpu_seconds_total: 0.0,
            prefill_layer_now: 0,
            prefill_rows_now: 0,
            decode_stats: empty_counts(),
            prefill_stats: empty_counts(),
            route_id: [[[0; INK2_TOPK as usize]; INK2_TOTAL_LAYERS as usize]; ROUTE_DECODE_CAP],
            route_from: [[[0; INK2_TOPK as usize]; INK2_TOTAL_LAYERS as usize]; ROUTE_DECODE_CAP],
            route_step: [[0; INK2_TOTAL_LAYERS as usize]; ROUTE_DECODE_CAP],
            route_steps: 0,
            kernels: Kernels::zeroed(),
        }
    }
}

/// Pass-local state swapped automatically across concurrent cooperative passes.
#[repr(C)]
pub(super) struct PassLocal {
    /// Reusable GPU activation and scratch workspace.
    pub work: Ink2Work,
    /// Sequence number of the latest command buffer committed by this pass.
    pub last_committed: u64,
    /// Borrowed encoded media slice for negative placeholder injection.
    pub prefill_media: *const Media,
    /// Number of items in `prefill_media`.
    pub prefill_media_count: c_int,
    /// Individual routed experts held open for this pass's streaming command buffer.
    pub held: HeldExperts,
    /// Bitmask of physical layers (`0..24`) currently whole-layer held by this pass.
    pub held_layers: u32,
}

impl PassLocal {
    /// Returns a zero-initialized [`PassLocal`] container.
    const fn new() -> Self {
        Self {
            work: Ink2Work::zeroed(),
            last_committed: 0,
            prefill_media: ptr::null(),
            prefill_media_count: 0,
            held: HeldExperts {
                layer: 0,
                n: 0,
                experts: [0; INK2_EXPERTS as usize],
            },
            held_layers: 0,
        }
    }
}

/// Arguments controlling one call to [`run_forward`].
pub(super) struct ForwardArgs {
    /// Pointer to `rows` states (when `batched != 0`) or 1 state otherwise.
    pub states: *const *mut Ink2State,
    /// Pointer to `rows` input token IDs (negative entries index encoded media).
    pub tokens: *const c_int,
    /// Pointer to `rows` positions (when `batched != 0`) or 1 base position `pos0`.
    pub pos: *const c_int,
    /// Active input token count.
    pub rows: c_int,
    /// Nonzero for multi-state batched decoding.
    pub batched: c_int,
    /// Nonzero for prompt prefill chunks.
    pub is_prefill: c_int,
    /// `0` skips unembed, `1` computes last-row logits, `2` computes all rows.
    pub logits_mode: c_int,
    /// Prompt tokens remaining after this chunk (used by MTP tail injection).
    pub rem_after: c_int,
    /// Exclusive upper visit bound in `0..=48`.
    pub stop_visit: c_int,
    /// Nonzero to suppress global KV writes during rolling-ring replay.
    pub skip_global: c_int,
    /// Optional peer-pass wait handle polled before resident prefill MoE dispatch.
    pub wait: *const PassWait,
}

/// Context passed across logical visit dispatch helpers.
struct VisitCtx {
    /// Logical visit index in `0..48`.
    visit: c_int,
    /// Unrolled schedule entry for `visit`.
    vis: Ink2Visit,
    /// Physical layer weights for `vis.phys`.
    pl: *const PhysLayer,
    /// Active row count.
    rows: c_int,
    /// Token position of row 0.
    pos0: c_int,
    /// Maximum token position represented in this pass.
    max_pos: c_int,
    /// Primary sequence state (used when `batched == 0`).
    state: *const Ink2State,
    /// Nonzero for multi-state batched decoding.
    batched: c_int,
    /// Nonzero for prompt prefill chunks.
    is_prefill: c_int,
    /// Nonzero to suppress global KV writes during replay.
    skip_global: c_int,
    /// Optional cooperative wait condition for interleaving decode passes.
    wait: *const PassWait,
}

/// Shared KV cache addressing values computed once per logical visit.
#[derive(Clone, Copy)]
struct VisitKvInfo {
    /// K/V buffer pointer (`global_kv.gpu_addrs` or `slide_kv`).
    kv_buf: *const Buf,
    /// Byte offset of K ring (`0` for global paged KV).
    k_off: usize,
    /// Byte offset of V ring (`0` for global paged KV).
    v_off: usize,
    /// Ring row capacity (`0` for global paged KV).
    ring_rows: u32,
    /// Log2 tokens per global KV page (`0` for sliding KV).
    page_shift: u32,
    /// Byte offset of this visit's K slice inside a global KV page.
    k_slice_off: u32,
    /// Byte offset of this visit's V slice inside a global KV page.
    v_slice_off: u32,
    /// Byte offset of this visit's batched target slice in `work.kv_tgt`.
    kv_tgt_off: usize,
}

/// Global process-wide Inkling-2-Mini state accessed only via raw pointers.
static mut GLOBAL: GlobalState = GlobalState::new();

/// Active cooperative pass's swapped state accessed only via raw pointers.
static mut PASS: PassLocal = PassLocal::new();

/// Returns a raw mutable pointer to [`GLOBAL`] without forming a Rust reference.
#[inline]
pub(super) fn global() -> *mut GlobalState {
    &raw mut GLOBAL
}

/// Returns a raw mutable pointer to [`PASS`] without forming a Rust reference.
#[inline]
pub(super) fn pass_local() -> *mut PassLocal {
    &raw mut PASS
}

// ---- schedule and tile grouping ----

/// Populates the 48-entry unrolled execution schedule for Inkling-2-Mini:
/// 6 prelude layers, 3 passes over core layers `6..18`, and 6 postlude layers.
///
/// # Safety
/// `out` must be writable for [`INK2_TOTAL_LAYERS`] (`48`) [`Ink2Visit`] entries.
pub unsafe extern "C" fn inkling2_build_schedule(out: *mut Ink2Visit) {
    let mut v = 0usize;
    let mut gslot: c_int = 0;
    let mut sslot: c_int = 0;
    let mut push = |p: c_int, loop_pass: c_int, loop_idx: c_int| {
        let is_g = c_int::from((p % INK2_BLOCK_SPAN) == (INK2_BLOCK_SPAN - 1));
        let entry = Ink2Visit {
            phys: p,
            loop_pass,
            loop_idx,
            is_global: is_g,
            is_boundary: c_int::from((p % INK2_BLOCK_SPAN) == 0),
            global_slot: if is_g != 0 {
                let s = gslot;
                gslot += 1;
                s
            } else {
                -1
            },
            slide_slot: if is_g != 0 {
                -1
            } else {
                let s = sslot;
                sslot += 1;
                s
            },
        };
        // SAFETY: `v` spans `0..48` matching `INK2_TOTAL_LAYERS`.
        unsafe { *out.add(v) = entry };
        v += 1;
    };

    for p in 0..INK2_CORE_START {
        push(p, 0, -1);
    }
    for pass in 0..INK2_LOOP_PASSES {
        for li in 0..INK2_CORE_LAYERS {
            push(INK2_CORE_START + li, pass, li);
        }
    }
    for p in INK2_CORE_END..INK2_PHYS_LAYERS {
        push(p, 0, -1);
    }
}

/// Computes the earliest token position each logical visit must recompute for an
/// exact rolling-ring replay ending at `k`, given `sched` and whether MTP
/// drafting is active (`mtp_on`).
///
/// # Safety
/// `sched` must be readable and `out` must be writable for [`INK2_TOTAL_LAYERS`] entries.
pub unsafe extern "C" fn inkling2_replay_starts(
    k: c_int,
    mtp_on: c_int,
    sched: *const Ink2Visit,
    out: *mut c_int,
) {
    // SAFETY: Caller supplies valid 48-element `sched` and `out` buffers.
    unsafe {
        if k <= 0 {
            for v in 0..INK2_TOTAL_LAYERS as usize {
                *out.add(v) = 0;
            }
            return;
        }
        let mut out_req = k;
        if mtp_on != 0 {
            out_req = out_req.min(k - INK2_MTP_SLIDE_RING);
        }
        for v in (0..INK2_TOTAL_LAYERS).rev() {
            if mtp_on != 0
                && (v == INK2_MTP_TAP_0 - 1 || v == INK2_MTP_TAP_1 - 1 || v == INK2_MTP_TAP_2 - 1)
            {
                out_req = out_req.min(k - INK2_MTP_SLIDE_RING);
            }
            let c_req = (out_req - 2 * INK2_SCONV_HIST).min(k - INK2_SCONV_RING - INK2_SCONV_HIST);
            let a_req = if (*sched.add(v as usize)).is_global != 0 {
                c_req
            } else {
                let b_req = (c_req - (INK2_WINDOW - 1)).min(k - INK2_SLIDE_RING);
                b_req - INK2_SCONV_HIST
            };
            let clamped = a_req.min(k - INK2_SCONV_RING).max(0);
            *out.add(v as usize) = clamped;
            out_req = clamped;
        }
    }
}

/// Groups `rows * INK2_TOPK` routed `(token, expert)` pairs by expert into tiles
/// of at most `max_tile` pairs. Writes per-pair token indices (`ptok`), routing
/// weights (`pw`), inverse token-slot map (`tp`), and tile descriptors (`tiles`).
/// Returns the number of tiles emitted.
///
/// # Safety
/// `route_ids` and `route_w` must be readable for `rows * INK2_TOPK` elements;
/// `ptok`, `pw`, and `tp` must be writable for `rows * INK2_TOPK` elements;
/// `tiles` must hold enough capacity for all emitted tiles (at most `rows * INK2_TOPK + 128`).
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn inkling2_group_expert_tiles(
    route_ids: *const u32,
    route_w: *const f32,
    rows: c_int,
    max_tile: c_int,
    ptok: *mut c_int,
    pw: *mut f32,
    tp: *mut c_int,
    tiles: *mut Ink2MoeTile,
) -> c_int {
    let mut counts = [0 as c_int; INK2_EXPERTS as usize];
    let mut offsets = [0 as c_int; INK2_EXPERTS as usize];
    let npairs = (rows as usize) * (INK2_TOPK as usize);
    // SAFETY: Caller supplies valid input/output slices covering `npairs`.
    unsafe {
        for p in 0..npairs {
            let e = *route_ids.add(p);
            if e >= INK2_EXPERTS as u32 {
                die_msg(&format!("router selected expert {e}"));
            }
            counts[e as usize] += 1;
        }
        let mut cursor: c_int = 0;
        let mut ntiles: c_int = 0;
        for (e, &cnt) in counts.iter().enumerate() {
            offsets[e] = cursor;
            let mut left = cnt;
            let mut start = cursor;
            while left > 0 {
                let take = left.min(max_tile);
                *tiles.add(ntiles as usize) = Ink2MoeTile {
                    expert: e as u32,
                    start: start as u32,
                    count: take as u32,
                    pad: 0,
                };
                ntiles += 1;
                start += take;
                left -= take;
            }
            cursor += cnt;
        }
        for p in 0..npairs {
            let e = *route_ids.add(p) as usize;
            let pos = offsets[e];
            offsets[e] += 1;
            let pos_u = pos as usize;
            *ptok.add(pos_u) = (p / (INK2_TOPK as usize)) as c_int;
            *pw.add(pos_u) = *route_w.add(p);
            *tp.add(p) = pos;
        }
        ntiles
    }
}

// ---- synchronization and buffer helpers ----

/// Commits a command buffer and records its number as this pass's latest submission.
pub(super) unsafe fn model_commit(c: *mut GpuCommandBuffer) {
    // SAFETY: Caller supplies an open `GpuCommandBuffer`.
    unsafe {
        (*pass_local()).last_committed = (*c).number;
        gpu_commit(c);
    }
}

/// Predicate returning nonzero when command buffer `number` has finished.
unsafe extern "C" fn committed_finished(number: *mut c_void) -> c_int {
    // SAFETY: `number` encodes the submitted `u64` command sequence number.
    unsafe { gpu_has_finished((*global()).gpu, number as usize as u64) }
}

/// Blocks until command buffer `number` finishes.
unsafe extern "C" fn committed_wait(number: *mut c_void) {
    // SAFETY: `number` encodes the submitted `u64` command sequence number.
    unsafe { gpu_wait_until_finished((*global()).gpu, number as usize as u64) };
}

/// Signals `target` when command buffer `number` completes.
unsafe extern "C" fn committed_notify(number: *mut c_void, target: *mut ThreadsEvent) {
    // SAFETY: `number` encodes the submitted `u64` sequence and `target` stays live.
    unsafe { gpu_notify_finished((*global()).gpu, number as usize as u64, target) };
}

/// Waits for this pass's GPU work, yielding when inside a cooperative pass.
pub(super) unsafe extern "C" fn model_sync() {
    // SAFETY: Uses only raw pointers across `pass_wait` context switches.
    unsafe {
        let gpu = (*global()).gpu;
        if pass_current().is_null() {
            gpu_sync(gpu);
            return;
        }
        let seq = (*pass_local()).last_committed;
        if seq != 0 {
            let wait = PassWait {
                ready: Some(committed_finished),
                block: Some(committed_wait),
                context: seq as usize as *mut c_void,
                kind: PASS_WAIT_GPU,
                notify: Some(committed_notify),
            };
            pass_wait(&raw const wait);
        }
        gpu_check_finished(gpu);
    }
}

/// Ends the process if a pass yields with an uncommitted command buffer open.
unsafe extern "C" fn before_yield() {
    // SAFETY: Reads the global GPU pointer and checks open queue count.
    unsafe {
        let gpu = (*global()).gpu;
        if !gpu.is_null() && gpu_count_uncommitted_in_queue(gpu) != 0 {
            die_msg("a pass yields with a command buffer open in the queue");
        }
    }
}

/// Allocates a resident GPU buffer counted inside the workspace slot.
pub(super) unsafe fn work_alloc(size: usize) -> Buf {
    // SAFETY: Global `gpu` and `work_slot` are initialized before allocation.
    unsafe {
        let g = global();
        let b = gpu_alloc((*g).gpu, (*g).work_slot, size);
        gpu_set_resident(&raw const b, 1);
        gpu_commit_residency((*g).gpu);
        b
    }
}

/// Allocates a resident GPU buffer counted inside `state_slot`, returning an
/// empty descriptor when memory is refused.
unsafe fn state_try_alloc(size: usize) -> Buf {
    // SAFETY: Global `gpu` and `state_slot` are initialized before allocation.
    unsafe {
        let g = global();
        let b = gpu_try_alloc_required((*g).gpu, &raw mut (*g).state_slot, size);
        if b.obj.is_null() {
            return b;
        }
        gpu_set_resident(&raw const b, 1);
        gpu_commit_residency((*g).gpu);
        b
    }
}

/// Rounds `n` up to a multiple of power-of-two `align`.
#[inline]
const fn align_up(n: c_int, align: c_int) -> c_int {
    (n + align - 1) & !(align - 1)
}

/// Returns the byte width of one KV cache row for the active format.
#[inline]
unsafe fn kv_row_bytes() -> usize {
    // SAFETY: Reads active `fp8_kv` flag from `GLOBAL.opt.family.inkling2`.
    unsafe {
        if (*global()).opt.family.inkling2.fp8_kv != 0 {
            INK2_FP8_KV_ROW_BYTES
        } else {
            INK2_BF16_KV_ROW_BYTES
        }
    }
}

/// Returns the byte size of one sliding-window K or V ring.
#[inline]
unsafe fn slide_kv_one_bytes() -> usize {
    // SAFETY: Delegates to `kv_row_bytes`.
    (INK2_SLIDE_RING as usize) * unsafe { kv_row_bytes() }
}

/// Returns the total byte size of all 40 sliding-window K and V rings.
#[inline]
unsafe fn slide_kv_bytes() -> usize {
    // SAFETY: Delegates to `slide_kv_one_bytes`.
    (INK2_SLIDE_COUNT as usize) * (KV_SLICES_PER_LAYER as usize) * unsafe { slide_kv_one_bytes() }
}

/// Returns the byte offset of `slide_slot`'s K (`is_v == 0`) or V (`is_v == 1`) ring.
#[inline]
pub(super) unsafe fn slide_ring_off(slide_slot: c_int, is_v: c_int) -> usize {
    // SAFETY: Delegates to `slide_kv_one_bytes`.
    ((slide_slot as usize) * (KV_SLICES_PER_LAYER as usize) + (is_v as usize))
        * unsafe { slide_kv_one_bytes() }
}

/// Returns the byte offset of logical visit `visit`'s sub-ring in `conv_ring`.
#[inline]
pub(super) const fn conv_ring_off(visit: c_int, sub_off: usize) -> usize {
    (visit as usize) * CONV_LAYER_BYTES + sub_off
}

// ---- config validation and weight loading ----

/// Looks up one named tensor from `index` without format-string interpolation.
unsafe fn get_tensor(index: *mut TensorIndex, name: &str) -> StTensor {
    let cname = CString::new(name).unwrap_or_else(|_| die_msg("invalid checkpoint tensor name"));
    // SAFETY: `%s` prints one valid NUL-terminated string.
    unsafe { tensor_index_get(index, c"%s".as_ptr(), cname.as_ptr()) }
}

/// Reads a required JSON numeric field from `obj`, terminating if missing or wrong type.
fn json_req_num(obj: &Value, key: &str, path: &Path) -> f64 {
    obj.get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| die_msg(&format!("{}: missing number {key}", path.display())))
}

/// Validates that `dir/config.json` matches Inkling-2-Mini's expected geometry.
unsafe fn check_config(dir: *const c_char) {
    // SAFETY: `dir` is a valid NUL-terminated checkpoint directory path.
    let dir_str = unsafe { CStr::from_ptr(dir) }.to_string_lossy();
    let path = Path::new(dir_str.as_ref()).join("config.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|_| die_msg(&format!("cannot open {}", path.display())));
    let root: Value =
        serde_json::from_str(&text).unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
    let tc = root.get("text_config").unwrap_or(&root);
    if let Some(eos) = root.get("eos_token_id").and_then(Value::as_f64) {
        // SAFETY: Single-threaded initialization updates `eos_token`.
        unsafe { (*global()).eos_token = eos as c_int };
    }

    let dims_ok = json_req_num(tc, "hidden_size", &path) as c_int == INK2_DIM
        && json_req_num(tc, "num_hidden_layers", &path) as c_int == INK2_PHYS_LAYERS
        && json_req_num(tc, "vocab_size", &path) as c_int == INK2_VOCAB_PADDED
        && json_req_num(tc, "unpadded_vocab_size", &path) as c_int == INK2_VOCAB
        && json_req_num(tc, "num_attention_heads", &path) as c_int == INK2_HEADS
        && json_req_num(tc, "num_key_value_heads", &path) as c_int == INK2_KV_HEADS
        && json_req_num(tc, "head_dim", &path) as c_int == INK2_HEAD_DIM
        && json_req_num(tc, "d_rel", &path) as c_int == INK2_D_REL
        && json_req_num(tc, "rel_extent", &path) as c_int == INK2_REL_EXTENT
        && json_req_num(tc, "sliding_window_size", &path) as c_int == INK2_WINDOW
        && json_req_num(tc, "sconv_kernel_size", &path) as c_int == INK2_SCONV_K
        && json_req_num(tc, "n_layers_per_attn_res_block", &path) as c_int == INK2_BLOCK_SPAN
        && json_req_num(tc, "n_routed_experts", &path) as c_int == INK2_EXPERTS
        && json_req_num(tc, "num_experts_per_tok", &path) as c_int == INK2_TOPK
        && json_req_num(tc, "intermediate_size", &path) as c_int == INK2_INTER
        && json_req_num(tc, "log_scaling_n_floor", &path) as c_int == LOG_SCALING_FLOOR;
    if !dims_ok {
        die_msg(&format!(
            "{}: Inkling-2-Mini text_config dimensions do not match",
            path.display()
        ));
    }

    let scales_ok = (json_req_num(tc, "log_scaling_alpha", &path) - LOG_SCALING_ALPHA).abs()
        <= ALPHA_TOL
        && (json_req_num(tc, "qk_l2_clip_threshold", &path) - QK_L2_CLIP).abs() <= SCALE_TOL
        && (json_req_num(tc, "rel_l2_clip_threshold", &path) - REL_L2_CLIP).abs() <= SCALE_TOL
        && (json_req_num(tc, "mlp_gate_softcap", &path) - f64::from(GATE_SOFTCAP)).abs()
            <= SCALE_TOL
        && (json_req_num(tc, "mlp_up_softcap", &path) - f64::from(UP_SOFTCAP)).abs() <= SCALE_TOL
        && (json_req_num(tc, "route_scale", &path) - f64::from(ROUTE_SCALE)).abs() <= SCALE_TOL
        && (json_req_num(tc, "final_logit_softcapping", &path) - f64::from(LOGIT_SOFTCAP)).abs()
            <= SCALE_TOL;
    if !scales_ok {
        die_msg(&format!(
            "{}: Inkling-2-Mini text_config scaling constants do not match",
            path.display()
        ));
    }

    let loop_ok = tc.get("loop_config").is_some_and(|lc| {
        json_req_num(lc, "core_start", &path) as c_int == INK2_CORE_START
            && json_req_num(lc, "core_end", &path) as c_int == INK2_CORE_END
            && json_req_num(lc, "num_passes", &path) as c_int == INK2_LOOP_PASSES
            && json_req_num(lc, "gate_rank", &path) as c_int == INK2_GATE_RANK
    });
    if !loop_ok {
        die_msg(&format!(
            "{}: Inkling-2-Mini loop_config does not match",
            path.display()
        ));
    }
}

/// Adds a raw tensor to `text_weights`, enabling aligned direct reads when large
/// and 16-byte aligned in the safetensors file.
unsafe fn add_raw(dst: *mut Buf, t: StTensor) {
    let aligned = c_int::from(t.size >= ALIGN_READ_MIN_BYTES && (t.off & ALIGN_MASK) == 0);
    // SAFETY: `text_weights` is initialized and `dst` lives inside static `GLOBAL`.
    unsafe { weight_group_add_tensor((*global()).text_weights, dst, to_weight_tensor(t), aligned) };
}

/// Validates a 2D BF16 linear weight tensor's dtype and shape.
fn check_bf16_tensor(t: StTensor, n: c_int, k: c_int) {
    if t.dtype != c_int::from(b'b')
        || t.ndim != 2
        || t.shape[0] != i64::from(n)
        || t.shape[1] != i64::from(k)
    {
        die_msg(&format!(
            "unexpected BF16 linear tensor shape ({}x{}, expected {n}x{k})",
            t.shape[0], t.shape[1]
        ));
    }
}

/// Validates and registers a BF16 linear projection tensor `[n, k]` in `text_weights`.
unsafe fn add_bf16_lin(lin: *mut Bf16Lin, t: StTensor, n: c_int, k: c_int) {
    check_bf16_tensor(t, n, k);
    // SAFETY: `lin` points inside static `GLOBAL.layers`.
    unsafe {
        (*lin).n = n;
        (*lin).k = k;
        add_raw(&raw mut (*lin).w, t);
    }
}

/// Weight-group filler concatenating `p.count` BF16 checkpoint tensors along rows.
unsafe extern "C" fn fill_packed_bf16(buf: *mut Buf, ctx: *const c_void) {
    let p = ctx.cast::<PackedBf16FillParam>();
    // SAFETY: `buf` is a mapped GPU buffer and `p` points to aligned copied params.
    unsafe {
        let dst = (*buf).ptr;
        let total = (*buf).size;
        let mut off = 0usize;
        for i in 0..(*p).count as usize {
            let t = (*p).tensors[i];
            if t.size > (total - off) as u64 {
                die_msg("packed BF16 tensor overflows destination buffer");
            }
            let sz = t.size as usize;
            tensor_read_exact(t, dst.add(off).cast::<c_void>(), sz);
            off += sz;
        }
        if off != total {
            die_msg(&format!(
                "packed BF16 tensors ({off} bytes) did not fill buffer ({total} bytes)"
            ));
        }
    }
}

/// Returns a non-owning buffer view at byte offset `off` inside `base`.
fn make_buf_view(base: Buf, off: usize, size: usize) -> Buf {
    let mut v = base;
    v.off = v.off.wrapping_add(off as u32);
    v.size = size;
    // SAFETY: `off` lies within the mapped Metal buffer backing `base`.
    v.ptr = if base.ptr.is_null() {
        ptr::null_mut()
    } else {
        unsafe { base.ptr.add(off) }
    };
    v.address = if base.address != 0 {
        base.address + off as u64
    } else {
        0
    };
    v.allocated = 0;
    v
}

/// Updates per-projection BF16 views to alias each layer's packed weight buffers.
pub(super) unsafe fn sync_packed_weight_views() {
    let row_bytes = (INK2_DIM as usize) * size_of::<u16>();
    let q_bytes = (INK2_Q_DIM as usize) * row_bytes;
    let kv_bytes = (INK2_KV_DIM as usize) * row_bytes;
    // SAFETY: Called after `text_weights` finishes loading on the engine thread.
    unsafe {
        let g = global();
        for l in 0..INK2_PHYS_LAYERS as usize {
            let pl = &raw mut (*g).layers[l];
            (*pl).wq.w = make_buf_view((*pl).qgrs_w, 0, q_bytes);
            if (*pl).is_global != 0 {
                (*pl).wk.w = make_buf_view((*pl).wk_dyn_w, 0, kv_bytes);
                (*pl).wv.w = make_buf_view((*pl).wv_dyn_w, 0, kv_bytes);
            }
        }
    }
}

/// Weight-group filler computing per-expert NVFP4 FP32 factors `amax[e] / denom[0]`.
unsafe extern "C" fn fill_nvfp4_factor(buf: *mut Buf, ctx: *const c_void) {
    let p = ctx.cast::<FactorFillParam>();
    let mut amax = [0.0f32; INK2_EXPERTS as usize];
    let mut denom = 1.0f32;
    // SAFETY: Reads exact tensor sizes and fills mapped `buf.ptr` with 128 floats.
    unsafe {
        tensor_read_exact(
            (*p).amax,
            amax.as_mut_ptr().cast::<c_void>(),
            size_of::<[f32; INK2_EXPERTS as usize]>(),
        );
        tensor_read_exact(
            (*p).denom,
            (&raw mut denom).cast::<c_void>(),
            size_of::<f32>(),
        );
        let dst = (*buf).ptr.cast::<f32>();
        for (e, &a) in amax.iter().enumerate() {
            *dst.add(e) = a / denom;
        }
    }
}

/// Merges `[12, 2, 2304]` Q/MLP and K/V cross-pass queries into `[12, 4, 2304]`
/// ordered as `[Q, K, V, MLP]`.
unsafe extern "C" fn fill_msg_queries(buf: *mut Buf, ctx: *const c_void) {
    let p = ctx.cast::<MsgQueryFillParam>();
    let dim = INK2_DIM as usize;
    let half_floats = (INK2_CORE_LAYERS as usize) * 2 * dim;
    let half_bytes = half_floats * size_of::<f32>();
    let mut qm = vec![0.0f32; half_floats];
    let mut kv = vec![0.0f32; half_floats];
    // SAFETY: `qm`, `kv`, and `buf` hold exact byte sizes validated by registration.
    unsafe {
        tensor_read_exact((*p).q_mlp, qm.as_mut_ptr().cast::<c_void>(), half_bytes);
        tensor_read_exact((*p).kv, kv.as_mut_ptr().cast::<c_void>(), half_bytes);
        let dst = (*buf).ptr.cast::<f32>();
        for li in 0..INK2_CORE_LAYERS as usize {
            let out = dst.add(li * (INK2_MSG_COUNT as usize) * dim);
            let q_src = qm.as_ptr().add((li * 2) * dim);
            let mlp_src = qm.as_ptr().add((li * 2 + 1) * dim);
            let k_src = kv.as_ptr().add((li * 2) * dim);
            let v_src = kv.as_ptr().add((li * 2 + 1) * dim);
            ptr::copy_nonoverlapping(q_src, out, dim);
            ptr::copy_nonoverlapping(k_src, out.add(dim), dim);
            ptr::copy_nonoverlapping(v_src, out.add(2 * dim), dim);
            ptr::copy_nonoverlapping(mlp_src, out.add(MSG_STREAM_MLP_IDX * dim), dim);
        }
    }
}

/// Transposes `rel_logits_proj.proj` from BF16 `[16, 1024]` to BF16 `[1024, 16]`.
unsafe extern "C" fn fill_rel_proj_t(buf: *mut Buf, ctx: *const c_void) {
    let src_t = ctx.cast::<StTensor>();
    let d_rel = INK2_D_REL as usize;
    let extent = INK2_REL_EXTENT as usize;
    let count = d_rel * extent;
    let raw_bytes = count * size_of::<u16>();
    let mut raw = vec![0u16; count];
    // SAFETY: `raw` and `buf` both hold `16 * 1024` BF16 values.
    unsafe {
        tensor_read_exact(*src_t, raw.as_mut_ptr().cast::<c_void>(), raw_bytes);
        let dst = (*buf).ptr.cast::<u16>();
        for j in 0..d_rel {
            for d in 0..extent {
                *dst.add(d * d_rel + j) = raw[j * extent + d];
            }
        }
    }
}

/// Registers one loop layer's message controller tensors in `text_weights`.
unsafe fn add_controller(ctrl: *mut MsgController, l: c_int, name: &str) {
    // SAFETY: `checkpoint` and `text_weights` are open; `ctrl` resides in `GLOBAL`.
    unsafe {
        let ckpt = (*global()).checkpoint;
        let t_down = get_tensor(
            ckpt,
            &format!("model.llm.layers.{l}.controllers.{name}.down_weight"),
        );
        add_bf16_lin(&raw mut (*ctrl).down, t_down, INK2_GATE_RANK, 2 * INK2_DIM);
        let t_forget = get_tensor(
            ckpt,
            &format!("model.llm.layers.{l}.controllers.{name}.forget_weight"),
        );
        add_raw(&raw mut (*ctrl).forget_w, t_forget);
        let t_gain = get_tensor(
            ckpt,
            &format!("model.llm.layers.{l}.controllers.{name}.gain_weight"),
        );
        add_raw(&raw mut (*ctrl).gain_w, t_gain);
    }
}

/// Registers a single vector tensor into `text_weights` without offset or transform.
unsafe fn add_vec(dst: *mut Buf, name: &str) {
    // SAFETY: `checkpoint` and `text_weights` are live and `dst` stays pinned in `GLOBAL`.
    unsafe {
        let g = global();
        let t = get_tensor((*g).checkpoint, name);
        weight_group_add_vector((*g).text_weights, dst, to_weight_tensor(t), 0.0, 0);
    }
}

/// Registers every dense text backbone weight tensor in `text_weights`.
unsafe fn register_text_weights() {
    // SAFETY: Called once during single-threaded initialization.
    unsafe {
        let g = global();
        let ckpt = (*g).checkpoint;
        let tw = (*g).text_weights;

        add_raw(
            &raw mut (*g).embed_w,
            get_tensor(ckpt, "model.llm.embed.weight"),
        );
        add_vec(&raw mut (*g).embed_norm, "model.llm.embed_norm.weight");
        add_vec(
            &raw mut (*g).output_query,
            "model.llm.attn_res.output_query",
        );
        add_vec(&raw mut (*g).final_norm, "model.llm.norm.weight");
        add_raw(
            &raw mut (*g).unembed_w,
            get_tensor(ckpt, "model.llm.unembed.weight"),
        );

        let mqp = MsgQueryFillParam {
            q_mlp: get_tensor(ckpt, "model.llm.middle_cycle_cross_pass_queries"),
            kv: get_tensor(ckpt, "model.llm.middle_cycle_cross_pass_kv_queries"),
        };
        weight_group_add_generated(
            tw,
            &raw mut (*g).msg_queries,
            (INK2_CORE_LAYERS as usize)
                * (INK2_MSG_COUNT as usize)
                * (INK2_DIM as usize)
                * size_of::<f32>(),
            fill_msg_queries,
            (&raw const mqp).cast::<c_void>(),
            size_of::<MsgQueryFillParam>(),
        );

        for l in 0..INK2_PHYS_LAYERS {
            let pl = &raw mut (*g).layers[l as usize];
            let is_global = (l % INK2_BLOCK_SPAN) == (INK2_BLOCK_SPAN - 1);
            let is_loop = (INK2_CORE_START..INK2_CORE_END).contains(&l);
            let is_nvfp4 = l < INK2_NVFP4_LAYERS;
            (*pl).is_global = c_int::from(is_global);
            (*pl).is_loop = c_int::from(is_loop);
            (*pl).is_nvfp4 = c_int::from(is_nvfp4);

            if l > 0 {
                add_vec(
                    &raw mut (*pl).attn_query,
                    &format!("model.llm.attn_res.attn_queries.{}", l - 1),
                );
            }
            add_vec(
                &raw mut (*pl).mlp_query,
                &format!("model.llm.attn_res.mlp_queries.{l}"),
            );

            if is_global {
                add_vec(
                    &raw mut (*pl).q_norm,
                    &format!("model.llm.layers.{l}.q_input_norm.weight"),
                );
                add_vec(
                    &raw mut (*pl).k_norm,
                    &format!("model.llm.layers.{l}.k_input_norm.weight"),
                );
                add_vec(
                    &raw mut (*pl).v_norm,
                    &format!("model.llm.layers.{l}.v_input_norm.weight"),
                );
            } else {
                add_vec(
                    &raw mut (*pl).attn_norm,
                    &format!("model.llm.layers.{l}.attn_norm.weight"),
                );
            }
            add_vec(
                &raw mut (*pl).mlp_norm,
                &format!("model.llm.layers.{l}.mlp_norm.weight"),
            );

            if is_loop {
                add_controller(&raw mut (*pl).ctrl_q, l, "attn");
                add_controller(&raw mut (*pl).ctrl_k, l, "k");
                add_controller(&raw mut (*pl).ctrl_v, l, "v");
                add_controller(&raw mut (*pl).ctrl_mlp, l, "mlp");
            }

            let t_wq = get_tensor(ckpt, &format!("model.llm.layers.{l}.attn.wq_du.weight"));
            let t_gate = get_tensor(ckpt, &format!("model.llm.layers.{l}.attn.gate_attn.weight"));
            let t_wr = get_tensor(ckpt, &format!("model.llm.layers.{l}.attn.wr_du.weight"));
            let t_sink = get_tensor(
                ckpt,
                &format!("model.llm.layers.{l}.attn.attn_sink_proj.weight"),
            );
            check_bf16_tensor(t_wq, INK2_Q_DIM, INK2_DIM);
            check_bf16_tensor(t_gate, INK2_Q_DIM, INK2_DIM);
            check_bf16_tensor(t_wr, INK2_R_DIM, INK2_DIM);
            check_bf16_tensor(t_sink, INK2_HEADS, INK2_DIM);
            (*pl).wq = Bf16Lin {
                w: empty_buf(),
                n: INK2_Q_DIM,
                k: INK2_DIM,
            };
            let qgrs_p = PackedBf16FillParam {
                count: MAX_PACKED_BF16_TENSORS as c_int,
                tensors: [t_wq, t_gate, t_wr, t_sink],
            };
            weight_group_add_generated(
                tw,
                &raw mut (*pl).qgrs_w,
                (QGRS_ROWS as usize) * (INK2_DIM as usize) * size_of::<u16>(),
                fill_packed_bf16,
                (&raw const qgrs_p).cast::<c_void>(),
                size_of::<PackedBf16FillParam>(),
            );

            let t_wk = get_tensor(ckpt, &format!("model.llm.layers.{l}.attn.wk_dv.weight"));
            let t_wv = get_tensor(ckpt, &format!("model.llm.layers.{l}.attn.wv_dv.weight"));
            if !is_global {
                add_bf16_lin(&raw mut (*pl).wk, t_wk, INK2_KV_DIM, INK2_DIM);
                add_bf16_lin(&raw mut (*pl).wv, t_wv, INK2_KV_DIM, INK2_DIM);
            }
            let t_wo = get_tensor(ckpt, &format!("model.llm.layers.{l}.attn.wo_ud.weight"));
            add_bf16_lin(&raw mut (*pl).wo, t_wo, INK2_DIM, INK2_Q_DIM);

            let rel_t = get_tensor(
                ckpt,
                &format!("model.llm.layers.{l}.attn.rel_logits_proj.proj"),
            );
            if rel_t.dtype != c_int::from(b'b')
                || rel_t.ndim != 2
                || rel_t.shape[0] != i64::from(INK2_D_REL)
                || rel_t.shape[1] != i64::from(INK2_REL_EXTENT)
            {
                die_msg(&format!(
                    "unexpected rel_logits_proj.proj shape on layer {l}"
                ));
            }
            weight_group_add_generated(
                tw,
                &raw mut (*pl).rel_proj_t,
                (INK2_REL_EXTENT as usize) * (INK2_D_REL as usize) * size_of::<u16>(),
                fill_rel_proj_t,
                (&raw const rel_t).cast::<c_void>(),
                size_of::<StTensor>(),
            );
            add_vec(
                &raw mut (*pl).q_clip_scale,
                &format!("model.llm.layers.{l}.attn.q_l2_clip.scale"),
            );
            add_vec(
                &raw mut (*pl).rel_clip_scale,
                &format!("model.llm.layers.{l}.attn.rel_l2_clip.scale"),
            );

            if is_global {
                add_vec(
                    &raw mut (*pl).k_sconv_w,
                    &format!("model.llm.layers.{l}.attn.k_sconv.static_w"),
                );
                let t_kdyn = get_tensor(
                    ckpt,
                    &format!("model.llm.layers.{l}.attn.k_sconv.weight_proj"),
                );
                check_bf16_tensor(t_wk, INK2_KV_DIM, INK2_DIM);
                check_bf16_tensor(t_kdyn, INK2_SCONV_DYN_DIM, INK2_DIM);
                (*pl).wk = Bf16Lin {
                    w: empty_buf(),
                    n: INK2_KV_DIM,
                    k: INK2_DIM,
                };
                let kdyn_p = PackedBf16FillParam {
                    count: 2,
                    tensors: [t_wk, t_kdyn, empty_st_tensor(), empty_st_tensor()],
                };
                weight_group_add_generated(
                    tw,
                    &raw mut (*pl).wk_dyn_w,
                    (KV_DYN_ROWS as usize) * (INK2_DIM as usize) * size_of::<u16>(),
                    fill_packed_bf16,
                    (&raw const kdyn_p).cast::<c_void>(),
                    size_of::<PackedBf16FillParam>(),
                );

                add_vec(
                    &raw mut (*pl).v_sconv_w,
                    &format!("model.llm.layers.{l}.attn.v_sconv.static_w"),
                );
                let t_vdyn = get_tensor(
                    ckpt,
                    &format!("model.llm.layers.{l}.attn.v_sconv.weight_proj"),
                );
                check_bf16_tensor(t_wv, INK2_KV_DIM, INK2_DIM);
                check_bf16_tensor(t_vdyn, INK2_SCONV_DYN_DIM, INK2_DIM);
                (*pl).wv = Bf16Lin {
                    w: empty_buf(),
                    n: INK2_KV_DIM,
                    k: INK2_DIM,
                };
                let vdyn_p = PackedBf16FillParam {
                    count: 2,
                    tensors: [t_wv, t_vdyn, empty_st_tensor(), empty_st_tensor()],
                };
                weight_group_add_generated(
                    tw,
                    &raw mut (*pl).wv_dyn_w,
                    (KV_DYN_ROWS as usize) * (INK2_DIM as usize) * size_of::<u16>(),
                    fill_packed_bf16,
                    (&raw const vdyn_p).cast::<c_void>(),
                    size_of::<PackedBf16FillParam>(),
                );
            } else {
                add_vec(
                    &raw mut (*pl).k_sconv_w,
                    &format!("model.llm.layers.{l}.attn.k_sconv.weight"),
                );
                add_vec(
                    &raw mut (*pl).v_sconv_w,
                    &format!("model.llm.layers.{l}.attn.v_sconv.weight"),
                );
            }

            add_vec(
                &raw mut (*pl).attn_sconv_w,
                &format!("model.llm.layers.{l}.attn_sconv.weight"),
            );
            add_vec(
                &raw mut (*pl).mlp_sconv_w,
                &format!("model.llm.layers.{l}.mlp_sconv.weight"),
            );

            let t_router = get_tensor(ckpt, &format!("model.llm.layers.{l}.mlp.gate.weight"));
            add_bf16_lin(&raw mut (*pl).router_w, t_router, INK2_EXPERTS, INK2_DIM);
            add_vec(
                &raw mut (*pl).router_bias,
                &format!("model.llm.layers.{l}.mlp.gate.bias"),
            );

            if is_nvfp4 {
                let f13 = FactorFillParam {
                    amax: get_tensor(
                        ckpt,
                        &format!("model.llm.layers.{l}.mlp.experts.w13_weight_amax"),
                    ),
                    denom: get_tensor(
                        ckpt,
                        &format!(
                            "model.llm.layers.{l}.mlp.experts.w13_weight_outer_scale_denominator"
                        ),
                    ),
                };
                let f2 = FactorFillParam {
                    amax: get_tensor(
                        ckpt,
                        &format!("model.llm.layers.{l}.mlp.experts.w2_weight_amax"),
                    ),
                    denom: get_tensor(
                        ckpt,
                        &format!(
                            "model.llm.layers.{l}.mlp.experts.w2_weight_outer_scale_denominator"
                        ),
                    ),
                };
                weight_group_add_generated(
                    tw,
                    &raw mut (*pl).f13,
                    (INK2_EXPERTS as usize) * size_of::<f32>(),
                    fill_nvfp4_factor,
                    (&raw const f13).cast::<c_void>(),
                    size_of::<FactorFillParam>(),
                );
                weight_group_add_generated(
                    tw,
                    &raw mut (*pl).f2,
                    (INK2_EXPERTS as usize) * size_of::<f32>(),
                    fill_nvfp4_factor,
                    (&raw const f2).cast::<c_void>(),
                    size_of::<FactorFillParam>(),
                );
            }
        }
    }
}

/// Validates one 3D routed-expert tensor `[128, rows, cols]` and records its
/// 16-byte-aligned [`FileSpan`] entries into `GLOBAL.expert_spans`.
unsafe fn fill_expert_part_spans(
    layer: usize,
    part: usize,
    t: StTensor,
    rows: i64,
    cols: i64,
    dtypes: (u8, u8),
) {
    let (dtype_a, dtype_b) = (c_int::from(dtypes.0), c_int::from(dtypes.1));
    if (t.dtype != dtype_a && t.dtype != dtype_b)
        || t.ndim != 3
        || t.shape[0] != i64::from(INK2_EXPERTS)
        || t.shape[1] != rows
        || t.shape[2] != cols
    {
        die_msg(&format!(
            "layer {layer} expert part {part} has unexpected shape or dtype"
        ));
    }
    let per_expert = (rows as u64) * (cols as u64);
    if t.size != (INK2_EXPERTS as u64) * per_expert {
        die_msg(&format!(
            "layer {layer} expert part {part} byte size mismatch"
        ));
    }
    if (t.off & ALIGN_MASK) != 0 || (per_expert & ALIGN_MASK) != 0 {
        die_msg(&format!(
            "layer {layer} expert part {part} is not 16-byte aligned"
        ));
    }
    // SAFETY: `layer < 24`, `e < 128`, `part < 4` remain within `expert_spans`.
    unsafe {
        let g = global();
        for e in 0..INK2_EXPERTS as usize {
            (*g).expert_spans[layer][e][part] = FileSpan {
                fd: t.fd,
                off: t.off + (e as u64) * per_expert,
                len: per_expert,
            };
        }
    }
}

/// Registers the 4 checkpoint file spans per expert for all 24 physical layers.
unsafe fn register_expert_spans() {
    // SAFETY: Called once during initialization while `checkpoint` is open.
    unsafe {
        let g = global();
        let ckpt = (*g).checkpoint;
        for l in 0..INK2_PHYS_LAYERS {
            let lu = l as usize;
            let w13 = get_tensor(
                ckpt,
                &format!("model.llm.layers.{l}.mlp.experts.w13_weight"),
            );
            let s13 = get_tensor(
                ckpt,
                &format!("model.llm.layers.{l}.mlp.experts.w13_weight_scale"),
            );
            let w2 = get_tensor(ckpt, &format!("model.llm.layers.{l}.mlp.experts.w2_weight"));
            let s2 = get_tensor(
                ckpt,
                &format!("model.llm.layers.{l}.mlp.experts.w2_weight_scale"),
            );
            if l < INK2_NVFP4_LAYERS {
                fill_expert_part_spans(
                    lu,
                    0,
                    w13,
                    i64::from(INK2_W13_ROWS),
                    i64::from(INK2_DIM / NVFP4_VALUES_PER_BYTE),
                    (b'u', b'u'),
                );
                fill_expert_part_spans(
                    lu,
                    1,
                    s13,
                    i64::from(INK2_W13_ROWS),
                    i64::from(INK2_DIM / INK2_NVFP4_BLOCK),
                    (b'8', b'8'),
                );
                fill_expert_part_spans(
                    lu,
                    2,
                    w2,
                    i64::from(INK2_DIM),
                    i64::from(INK2_INTER / NVFP4_VALUES_PER_BYTE),
                    (b'u', b'u'),
                );
                fill_expert_part_spans(
                    lu,
                    3,
                    s2,
                    i64::from(INK2_DIM),
                    i64::from(INK2_INTER / INK2_NVFP4_BLOCK),
                    (b'8', b'8'),
                );
            } else {
                fill_expert_part_spans(
                    lu,
                    0,
                    w13,
                    i64::from(INK2_W13_ROWS),
                    i64::from(INK2_DIM),
                    (b'8', b'8'),
                );
                fill_expert_part_spans(
                    lu,
                    1,
                    s13,
                    i64::from(INK2_W13_ROWS),
                    i64::from(INK2_DIM / INK2_MXFP8_BLOCK),
                    (b'u', b'e'),
                );
                fill_expert_part_spans(
                    lu,
                    2,
                    w2,
                    i64::from(INK2_DIM),
                    i64::from(INK2_INTER),
                    (b'8', b'8'),
                );
                fill_expert_part_spans(
                    lu,
                    3,
                    s2,
                    i64::from(INK2_DIM),
                    i64::from(INK2_INTER / INK2_MXFP8_BLOCK),
                    (b'u', b'e'),
                );
            }
            (*g).expert_span_counts[lu] = EXPERT_PARTS as c_int;
        }
    }
}

// ---- workspace management ----

/// Rounds `size` up to whole hardware pages as `u64`.
#[inline]
unsafe fn round_pages(size: usize) -> u64 {
    // SAFETY: Pure page-size rounding helper from `crate::gpu`.
    unsafe { gpu_round_up_to_pages(size) as u64 }
}

/// Returns the GPU workspace byte count required for `rows` tokens.
pub(super) unsafe fn estimate_work_bytes(rows: c_int) -> u64 {
    let cap = rows.max(INK2_MAX_VERIFY);
    let q_stride = align_up(cap, PREFILL_Q_PAD);
    let npairs = cap * INK2_TOPK;
    let max_tiles = npairs + INK2_EXPERTS;
    let part_rows = cap.min(INK2_MAX_VERIFY);
    let route_id_count = npairs.max(INK2_TOTAL_LAYERS * INK2_MAX_VERIFY * INK2_TOPK);
    let cap_u = cap as usize;
    let npairs_u = npairs as usize;
    // SAFETY: Reads active `fp8_kv` flag and calls pure page-rounding helpers.
    unsafe {
        let fp8 = (*global()).opt.family.inkling2.fp8_kv != 0;
        let mut bytes = 0u64;
        bytes += round_pages(cap_u * size_of::<i32>());
        bytes += WORK_DIM_BUF_GROUP_A * round_pages(cap_u * (INK2_DIM as usize) * size_of::<f32>());
        bytes += round_pages(
            (INK2_MAX_BLOCKS as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>(),
        );
        bytes +=
            round_pages((INK2_MSG_COUNT as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>());
        bytes += round_pages(
            (ATTNRES_GLOBAL_QUERIES as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>(),
        );
        bytes += WORK_DIM_BUF_GROUP_B * round_pages(cap_u * (INK2_DIM as usize) * size_of::<f32>());
        bytes += round_pages(
            (ATTNRES_GLOBAL_QUERIES as usize)
                * cap_u
                * MSG_CAT_VECTORS
                * (INK2_DIM as usize)
                * size_of::<f32>(),
        );
        bytes += round_pages(
            (ATTNRES_GLOBAL_QUERIES as usize)
                * cap_u
                * (INK2_GATE_RANK as usize)
                * size_of::<f32>(),
        );
        bytes += round_pages(
            (ATTNRES_GLOBAL_QUERIES as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>(),
        );
        bytes += WORK_Q_DIM_BUFS * round_pages(cap_u * (INK2_Q_DIM as usize) * size_of::<f32>());
        bytes += WORK_KV_DIM_BUFS * round_pages(cap_u * (INK2_KV_DIM as usize) * size_of::<f32>());
        bytes += round_pages(cap_u * (INK2_SCONV_DYN_DIM as usize) * size_of::<f32>());
        bytes += WORK_R_DIM_BUFS * round_pages(cap_u * (INK2_R_DIM as usize) * size_of::<f32>());
        bytes += round_pages(cap_u * (INK2_HEADS as usize) * size_of::<f32>());
        bytes += round_pages(
            (INK2_HEADS as usize)
                * (q_stride as usize)
                * (INK2_HEAD_DIM as usize)
                * size_of::<u16>(),
        );
        bytes += round_pages(
            (part_rows as usize)
                * (INK2_HEADS as usize)
                * (MAX_DECODE_PARTS as usize)
                * (DECODE_PART_FLOATS as usize)
                * size_of::<f32>(),
        );
        bytes += round_pages(cap_u * (INK2_EXPERTS as usize) * size_of::<f32>());
        bytes += round_pages((route_id_count as usize) * size_of::<u32>());
        bytes += round_pages(npairs_u * size_of::<f32>());
        bytes += WORK_PAIR_INT_BUFS * round_pages(npairs_u * size_of::<i32>());
        bytes += round_pages(npairs_u * size_of::<f32>());
        bytes += WORK_TILE_BUFS * round_pages((max_tiles as usize) * size_of::<Ink2MoeTile>());
        bytes += round_pages((MOE_INDIRECT_UINTS as usize) * size_of::<u32>());
        bytes += round_pages((INK2_EXPERTS as usize) * size_of::<ExpertRef>());
        bytes += round_pages(
            ((npairs + MOE_MM_GROUP_MAX) as usize) * (INK2_DIM as usize) * size_of::<u16>(),
        );
        bytes += round_pages(
            ((npairs + MOE_MM_GROUP_MAX) as usize) * (INK2_INTER as usize) * size_of::<u16>(),
        );
        bytes += round_pages(npairs_u * (INK2_DIM as usize) * size_of::<f32>());
        bytes += round_pages(
            (INK2_TOTAL_LAYERS as usize)
                * (SCONV_RINGS_PER_LAYER as usize)
                * (INK2_MAX_BATCH_ROWS as usize)
                * size_of::<SconvTarget>(),
        );
        bytes += round_pages(
            (INK2_TOTAL_LAYERS as usize) * (INK2_MAX_BATCH_ROWS as usize) * size_of::<KvTarget>(),
        );
        bytes += round_pages((LOGITS_STRIDE as usize) * size_of::<f32>());
        let min_slab = INK2_WINDOW + cap;
        let slab_rows = if fp8 {
            FP8_PREFILL_SLAB_ROWS.max(min_slab)
        } else {
            min_slab
        };
        bytes += WORK_SLAB_BUFS * round_pages((slab_rows as usize) * INK2_BF16_KV_ROW_BYTES);
        if fp8 {
            bytes += round_pages(cap_u * (INK2_HEADS as usize) * SLAB_ML_FLOATS * size_of::<f32>());
        }
        bytes += inkling2_mtp_estimate_work_bytes(cap);
        bytes
    }
}

/// Collects raw pointers to the 47 resizable buffers inside `w` (all except `logits`).
unsafe fn resizable_work_ptrs(w: *const Ink2Work) -> [*const Buf; WORK_RESIZABLE_BUF_COUNT] {
    // SAFETY: Caller passes a valid `Ink2Work` pointer; forms raw addresses only.
    unsafe {
        [
            &raw const (*w).ids,
            &raw const (*w).cur,
            &raw const (*w).cur2,
            &raw const (*w).residual,
            &raw const (*w).pre_loop_cur,
            &raw const (*w).prev_blk,
            &raw const (*w).prev_cur,
            &raw const (*w).blk,
            &raw const (*w).msg,
            &raw const (*w).attn_in,
            &raw const (*w).q_in,
            &raw const (*w).k_in,
            &raw const (*w).v_in,
            &raw const (*w).msg_cat,
            &raw const (*w).msg_g,
            &raw const (*w).msg_gated,
            &raw const (*w).q_raw,
            &raw const (*w).k_raw,
            &raw const (*w).k_conv,
            &raw const (*w).v_raw,
            &raw const (*w).v_conv,
            &raw const (*w).dyn_w,
            &raw const (*w).r_raw,
            &raw const (*w).r_out,
            &raw const (*w).gate,
            &raw const (*w).sink,
            &raw const (*w).q_hm,
            &raw const (*w).part,
            &raw const (*w).attn_out,
            &raw const (*w).deq_k,
            &raw const (*w).deq_v,
            &raw const (*w).slab_ml,
            &raw const (*w).route_logits,
            &raw const (*w).route_ids,
            &raw const (*w).route_w,
            &raw const (*w).ptok,
            &raw const (*w).pw,
            &raw const (*w).tp,
            &raw const (*w).tiles,
            &raw const (*w).mm_tiles,
            &raw const (*w).moe_indirect,
            &raw const (*w).expert_table,
            &raw const (*w).x_bf16,
            &raw const (*w).h_bf16,
            &raw const (*w).y_pair,
            &raw const (*w).sconv_tgt,
            &raw const (*w).kv_tgt,
        ]
    }
}

/// Returns the bytes currently allocated in this pass's resizable workspace
/// buffers (excluding `work.logits`, which persists across capacity changes).
pub(super) unsafe fn work_resizable_bytes() -> u64 {
    // SAFETY: Reads active pass-local workspace buffers via raw pointers.
    unsafe {
        let w = &raw const (*pass_local()).work;
        let list = resizable_work_ptrs(w);
        let mut bytes = inkling2_mtp_work_bytes(&raw const (*w).mtp);
        for b in list {
            bytes += (*b).allocated as u64;
        }
        bytes
    }
}

/// Marks all 48 buffers in `w` and its MTP workspace for deferred GPU release.
pub(super) unsafe fn free_work(w: *mut Ink2Work) {
    // SAFETY: Caller owns exclusive access to `w` on the engine thread.
    unsafe {
        let list: [*mut Buf; WORK_ALL_BUF_COUNT] = [
            &raw mut (*w).ids,
            &raw mut (*w).cur,
            &raw mut (*w).cur2,
            &raw mut (*w).residual,
            &raw mut (*w).pre_loop_cur,
            &raw mut (*w).prev_blk,
            &raw mut (*w).prev_cur,
            &raw mut (*w).blk,
            &raw mut (*w).msg,
            &raw mut (*w).attn_in,
            &raw mut (*w).q_in,
            &raw mut (*w).k_in,
            &raw mut (*w).v_in,
            &raw mut (*w).msg_cat,
            &raw mut (*w).msg_g,
            &raw mut (*w).msg_gated,
            &raw mut (*w).q_raw,
            &raw mut (*w).k_raw,
            &raw mut (*w).k_conv,
            &raw mut (*w).v_raw,
            &raw mut (*w).v_conv,
            &raw mut (*w).dyn_w,
            &raw mut (*w).r_raw,
            &raw mut (*w).r_out,
            &raw mut (*w).gate,
            &raw mut (*w).sink,
            &raw mut (*w).q_hm,
            &raw mut (*w).part,
            &raw mut (*w).attn_out,
            &raw mut (*w).deq_k,
            &raw mut (*w).deq_v,
            &raw mut (*w).slab_ml,
            &raw mut (*w).route_logits,
            &raw mut (*w).route_ids,
            &raw mut (*w).route_w,
            &raw mut (*w).ptok,
            &raw mut (*w).pw,
            &raw mut (*w).tp,
            &raw mut (*w).tiles,
            &raw mut (*w).mm_tiles,
            &raw mut (*w).moe_indirect,
            &raw mut (*w).expert_table,
            &raw mut (*w).x_bf16,
            &raw mut (*w).h_bf16,
            &raw mut (*w).y_pair,
            &raw mut (*w).logits,
            &raw mut (*w).sconv_tgt,
            &raw mut (*w).kv_tgt,
        ];
        for b in list {
            if !(*b).obj.is_null() {
                gpu_mark_to_free(b);
            }
        }
        inkling2_mtp_free_work(&raw mut (*w).mtp);
        *w = Ink2Work::zeroed();
    }
}

/// Ensures the pass-local workspace holds `rows` active rows (shrinking back to
/// `INK2_MAX_VERIFY` for decode passes) and `logits_rows` rows in `work.logits`.
pub(super) unsafe fn ensure_work(rows: c_int, logits_rows: c_int) {
    // SAFETY: Operates on the active pass's workspace via raw pointers.
    unsafe {
        let g = global();
        let w = &raw mut (*pass_local()).work;
        let new_cap = rows.max(INK2_MAX_VERIFY);
        let shrink_to_small = new_cap == INK2_MAX_VERIFY && (*w).cap_rows > INK2_MAX_VERIFY;
        if rows > (*w).cap_rows || shrink_to_small {
            let old_logits_rows = (*w).logits_rows;
            let old_logits = (*w).logits;
            (*w).logits = empty_buf();
            free_work(w);
            (*w).cap_rows = new_cap;
            (*w).q_stride = align_up(new_cap, PREFILL_Q_PAD);
            let npairs = new_cap * INK2_TOPK;
            let max_tiles = npairs + INK2_EXPERTS;
            let part_rows = new_cap.min(INK2_MAX_VERIFY);
            let route_id_count = npairs.max(INK2_TOTAL_LAYERS * INK2_MAX_VERIFY * INK2_TOPK);
            let cap_u = new_cap as usize;
            let npairs_u = npairs as usize;
            let fp8 = (*g).opt.family.inkling2.fp8_kv != 0;

            (*w).ids = work_alloc(cap_u * size_of::<i32>());
            (*w).cur = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).cur2 = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).residual = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).pre_loop_cur = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).prev_blk = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).prev_cur = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).blk = work_alloc(
                (INK2_MAX_BLOCKS as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>(),
            );
            (*w).msg = work_alloc(
                (INK2_MSG_COUNT as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>(),
            );
            (*w).attn_in = work_alloc(
                (ATTNRES_GLOBAL_QUERIES as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>(),
            );
            (*w).q_in = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).k_in = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).v_in = work_alloc(cap_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).msg_cat = work_alloc(
                (ATTNRES_GLOBAL_QUERIES as usize)
                    * cap_u
                    * MSG_CAT_VECTORS
                    * (INK2_DIM as usize)
                    * size_of::<f32>(),
            );
            (*w).msg_g = work_alloc(
                (ATTNRES_GLOBAL_QUERIES as usize)
                    * cap_u
                    * (INK2_GATE_RANK as usize)
                    * size_of::<f32>(),
            );
            (*w).msg_gated = work_alloc(
                (ATTNRES_GLOBAL_QUERIES as usize) * cap_u * (INK2_DIM as usize) * size_of::<f32>(),
            );
            (*w).q_raw = work_alloc(cap_u * (INK2_Q_DIM as usize) * size_of::<f32>());
            (*w).k_raw = work_alloc(cap_u * (INK2_KV_DIM as usize) * size_of::<f32>());
            (*w).k_conv = work_alloc(cap_u * (INK2_KV_DIM as usize) * size_of::<f32>());
            (*w).v_raw = work_alloc(cap_u * (INK2_KV_DIM as usize) * size_of::<f32>());
            (*w).v_conv = work_alloc(cap_u * (INK2_KV_DIM as usize) * size_of::<f32>());
            (*w).dyn_w = work_alloc(cap_u * (INK2_SCONV_DYN_DIM as usize) * size_of::<f32>());
            (*w).r_raw = work_alloc(cap_u * (INK2_R_DIM as usize) * size_of::<f32>());
            (*w).r_out = work_alloc(cap_u * (INK2_R_DIM as usize) * size_of::<f32>());
            (*w).gate = work_alloc(cap_u * (INK2_Q_DIM as usize) * size_of::<f32>());
            (*w).sink = work_alloc(cap_u * (INK2_HEADS as usize) * size_of::<f32>());
            (*w).q_hm = work_alloc(
                (INK2_HEADS as usize)
                    * ((*w).q_stride as usize)
                    * (INK2_HEAD_DIM as usize)
                    * size_of::<u16>(),
            );
            (*w).part = work_alloc(
                (part_rows as usize)
                    * (INK2_HEADS as usize)
                    * (MAX_DECODE_PARTS as usize)
                    * (DECODE_PART_FLOATS as usize)
                    * size_of::<f32>(),
            );
            (*w).attn_out = work_alloc(cap_u * (INK2_Q_DIM as usize) * size_of::<f32>());
            let min_slab = INK2_WINDOW + new_cap;
            let slab_rows = if fp8 {
                FP8_PREFILL_SLAB_ROWS.max(min_slab)
            } else {
                min_slab
            };
            (*w).deq_k = work_alloc((slab_rows as usize) * INK2_BF16_KV_ROW_BYTES);
            (*w).deq_v = work_alloc((slab_rows as usize) * INK2_BF16_KV_ROW_BYTES);
            if fp8 {
                (*w).slab_ml =
                    work_alloc(cap_u * (INK2_HEADS as usize) * SLAB_ML_FLOATS * size_of::<f32>());
            }
            (*w).route_logits = work_alloc(cap_u * (INK2_EXPERTS as usize) * size_of::<f32>());
            (*w).route_ids = work_alloc((route_id_count as usize) * size_of::<u32>());
            (*w).route_w = work_alloc(npairs_u * size_of::<f32>());
            (*w).ptok = work_alloc(npairs_u * size_of::<i32>());
            (*w).pw = work_alloc(npairs_u * size_of::<f32>());
            (*w).tp = work_alloc(npairs_u * size_of::<i32>());
            (*w).tiles = work_alloc((max_tiles as usize) * size_of::<Ink2MoeTile>());
            (*w).mm_tiles = work_alloc((max_tiles as usize) * size_of::<Ink2MoeTile>());
            (*w).moe_indirect = work_alloc((MOE_INDIRECT_UINTS as usize) * size_of::<u32>());
            (*w).expert_table = work_alloc((INK2_EXPERTS as usize) * size_of::<ExpertRef>());
            (*w).x_bf16 = work_alloc(
                ((npairs + MOE_MM_GROUP_MAX) as usize) * (INK2_DIM as usize) * size_of::<u16>(),
            );
            (*w).h_bf16 = work_alloc(
                ((npairs + MOE_MM_GROUP_MAX) as usize) * (INK2_INTER as usize) * size_of::<u16>(),
            );
            (*w).y_pair = work_alloc(npairs_u * (INK2_DIM as usize) * size_of::<f32>());
            (*w).sconv_tgt = work_alloc(
                (INK2_TOTAL_LAYERS as usize)
                    * (SCONV_RINGS_PER_LAYER as usize)
                    * (INK2_MAX_BATCH_ROWS as usize)
                    * size_of::<SconvTarget>(),
            );
            (*w).kv_tgt = work_alloc(
                (INK2_TOTAL_LAYERS as usize)
                    * (INK2_MAX_BATCH_ROWS as usize)
                    * size_of::<KvTarget>(),
            );
            (*w).logits = old_logits;
            (*w).logits_rows = old_logits_rows;
        }
        if logits_rows > (*w).logits_rows {
            if !(*w).logits.obj.is_null() {
                gpu_mark_to_free(&raw mut (*w).logits);
            }
            (*w).logits =
                work_alloc((logits_rows as usize) * (LOGITS_STRIDE as usize) * size_of::<f32>());
            (*w).logits_rows = logits_rows;
        }
        inkling2_mtp_ensure_work((*g).gpu, (*g).work_slot, &raw mut (*w).mtp, (*w).cap_rows);
    }
}

// ---- expert store integration helpers ----

/// Returns the expert store's live counter structure.
#[inline]
unsafe fn expert_stats() -> *mut ExpertStoreCounts {
    // SAFETY: Caller invokes only once `experts_store` has been created.
    unsafe { expert_store_counts((*global()).experts_store) }
}

/// Adds the expert store counter deltas accumulated since `before` into `sum`.
unsafe fn stats_add(sum: *mut ExpertStoreCounts, before: &ExpertStoreCounts) {
    // SAFETY: `sum` and `expert_stats()` are distinct valid counter records.
    unsafe {
        let c = expert_stats();
        (*sum).hits += (*c).hits - before.hits;
        (*sum).misses += (*c).misses - before.misses;
        (*sum).prefetch_hits += (*c).prefetch_hits - before.prefetch_hits;
        (*sum).prefetches += (*c).prefetches - before.prefetches;
        (*sum).bytes += (*c).bytes - before.bytes;
        (*sum).evictions += (*c).evictions - before.evictions;
        (*sum).late += (*c).late - before.late;
        (*sum).cancelled += (*c).cancelled - before.cancelled;
        (*sum).substituted += (*c).substituted - before.substituted;
        (*sum).remaps += (*c).remaps - before.remaps;
        (*sum).given_back += (*c).given_back - before.given_back;
        (*sum).decode_uses += (*c).decode_uses - before.decode_uses;
        (*sum).row_own += (*c).row_own - before.row_own;
        (*sum).row_ahead += (*c).row_ahead - before.row_ahead;
        (*sum).row_late += (*c).row_late - before.row_late;
        (*sum).row_sub += (*c).row_sub - before.row_sub;
        (*sum).row_ssd += (*c).row_ssd - before.row_ssd;
        (*sum).row_unique += (*c).row_unique - before.row_unique;
        (*sum).read_s += (*c).read_s - before.read_s;
    }
}

/// Reserves account memory for a pass of up to `rows` tokens, halving `rows`
/// down to `1` for prompt passes when available memory is tight.
unsafe fn prepare_rows(rows: c_int, prompt: bool) -> c_int {
    // SAFETY: Accesses global handles via raw pointers across `memory_set_minimum` / `model_sync`.
    unsafe {
        let g = global();
        if !prompt
            && !(*g).work_slot.is_null()
            && rows == (*g).prepare_prev_rows
            && (*(*g).work_slot).payload == (*g).prepare_prev_payload
        {
            return rows;
        }
        if (*g).work_slot.is_null() || (*g).text_weights.is_null() || (*g).experts_store.is_null() {
            return rows;
        }
        let mut candidate = if prompt && rows > PREFILL_CHUNK {
            PREFILL_CHUNK
        } else {
            rows
        };
        loop {
            let fixed = (*(*g).work_slot).payload - work_resizable_bytes();
            expert_store_set_pass_rows((*g).experts_store, candidate);
            let required = weight_group_required_bytes((*g).text_weights)
                + fixed
                + estimate_work_bytes(candidate)
                + expert_store_minimum_bytes((*g).experts_store, INK2_PHYS_LAYERS);
            let mode = if candidate > 1 && prompt {
                MemoryAdmission::Workspace
            } else {
                MemoryAdmission::Required
            };
            if memory_set_minimum((*(*g).work_slot).account, required, mode) != 0 {
                (*g).prepare_prev_rows = if prompt { 0 } else { rows };
                (*g).prepare_prev_payload = (*(*g).work_slot).payload;
                return candidate;
            }
            if !prompt || candidate == 1 {
                return 0;
            }
            candidate = (candidate as u32).div_ceil(2) as c_int;
            let w = &raw mut (*pass_local()).work;
            if (*w).cap_rows > candidate {
                model_sync();
                free_work(w);
            }
        }
    }
}

/// Releases all individual expert holds and whole-layer holds owned by this pass.
pub(super) unsafe fn held_release_all() {
    // SAFETY: Called after all GPU commands referencing held experts complete.
    unsafe {
        let store = (*global()).experts_store;
        if store.is_null() {
            return;
        }
        let pl = pass_local();
        if (*pl).held.n != 0 {
            expert_store_release(
                store,
                (*pl).held.layer,
                (*pl).held.experts.as_ptr(),
                (*pl).held.n,
            );
            (*pl).held.n = 0;
        }
        if (*pl).held_layers != 0 {
            for l in 0..INK2_PHYS_LAYERS {
                if ((*pl).held_layers & (1u32 << l)) != 0 {
                    expert_store_release_layer(store, l);
                }
            }
            (*pl).held_layers = 0;
        }
    }
}

/// Requests and holds `experts[..n]` of physical layer `l` until released.
unsafe fn hold_experts(l: c_int, experts: *const c_int, n: c_int) {
    // SAFETY: Caller supplies `n <= INK2_EXPERTS` valid expert indices.
    unsafe {
        let pl = pass_local();
        if (*pl).held.n != 0 {
            die_msg(&format!(
                "Inkling-2-Mini experts of layer {} are still held",
                (*pl).held.layer
            ));
        }
        expert_store_hold((*global()).experts_store, l, experts, n);
        (*pl).held.layer = l;
        (*pl).held.n = n;
        ptr::copy_nonoverlapping(experts, (*pl).held.experts.as_mut_ptr(), n as usize);
    }
}

/// Holds all experts of physical layer `l` once for this pass's open GPU work.
pub(super) unsafe fn hold_layer_if_needed(l: c_int) {
    // SAFETY: `l` lies in `0..INK2_PHYS_LAYERS`.
    unsafe {
        let pl = pass_local();
        let bit = 1u32 << l;
        if ((*pl).held_layers & bit) == 0 {
            expert_store_hold_layer((*global()).experts_store, l);
            (*pl).held_layers |= bit;
        }
    }
}

/// Rebuilds physical layer `l`'s resident address table when its slot mapping
/// generation changes.
pub(super) unsafe fn refresh_layer_table(l: c_int, generation: u64) {
    let lu = l as usize;
    // SAFETY: Caller verified `layer_is_reachable` and holds layer `l`.
    unsafe {
        let g = global();
        if (*g).layer_table_gen[lu] == generation {
            return;
        }
        let table = (*g).layer_table[lu].ptr.cast::<ExpertRef>();
        for e in 0..INK2_EXPERTS {
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh: c_int = 0;
            let b =
                expert_store_get_buffer((*g).experts_store, l, e, at.as_mut_ptr(), &raw mut fresh);
            if b.is_null() {
                die_msg(&format!(
                    "reachable Inkling-2-Mini layer {l} expert {e} has no slot"
                ));
            }
            let base = (*b).address + u64::from((*b).off);
            *table.add(e as usize) = ExpertRef {
                w13: base + u64::from(at[0]),
                s13: base + u64::from(at[1]),
                w2: base + u64::from(at[2]),
                s2: base + u64::from(at[3]),
            };
        }
        (*g).layer_table_gen[lu] = generation;
    }
}

/// Populates `work.expert_table` for active experts `need[..nn]` of layer `l`,
/// declaring GPU reads on slots not yet in committed residency sets.
unsafe fn fill_streaming_table(cmd: *mut GpuCommandBuffer, l: c_int, need: &[c_int]) {
    // SAFETY: Every expert in `need` is currently held and finished reading.
    unsafe {
        let store = (*global()).experts_store;
        let table = (*pass_local()).work.expert_table.ptr.cast::<ExpertRef>();
        for &e in need {
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh: c_int = 0;
            let b = expert_store_get_buffer(store, l, e, at.as_mut_ptr(), &raw mut fresh);
            if b.is_null() {
                die_msg(&format!(
                    "held Inkling-2-Mini layer {l} expert {e} has no slot"
                ));
            }
            let base = (*b).address + u64::from((*b).off);
            *table.add(e as usize) = ExpertRef {
                w13: base + u64::from(at[0]),
                s13: base + u64::from(at[1]),
                w2: base + u64::from(at[2]),
                s2: base + u64::from(at[3]),
            };
            if fresh != 0 {
                gpu_declare_read(cmd, b);
            }
        }
    }
}

/// Credits each decoded row's top `NEAR_MISSES` unselected experts in layer `l`,
/// ranked by `sigmoid(logit) + bias` matching `ink2_route_topk`.
unsafe fn credit_near_misses(l: c_int, rows: c_int, used: &[u8; INK2_EXPERTS as usize]) {
    // SAFETY: Router logits and biases are resident after GPU sync.
    unsafe {
        let g = global();
        let bias = (*g).layers[l as usize].router_bias.ptr.cast::<f32>();
        let logits_base = (*pass_local()).work.route_logits.ptr.cast::<f32>();
        let mut list = [0 as c_int; INK2_EXPERTS as usize];
        let mut n = 0usize;
        let mut listed = [0u8; INK2_EXPERTS as usize];
        for r in 0..rows as usize {
            let lg = logits_base.add(r * (INK2_EXPERTS as usize));
            let mut key = [0.0f32; INK2_EXPERTS as usize];
            for (e, slot) in key.iter_mut().enumerate() {
                *slot = 1.0 / (1.0 + (-*lg.add(e)).exp()) + *bias.add(e);
            }
            let mut top = [0usize; NEAR_MISSES];
            let mut nt = 0usize;
            for (e, &score) in key.iter().enumerate() {
                if used[e] != 0
                    || (nt == NEAR_MISSES
                        && score.partial_cmp(&key[top[nt - 1]]) != Some(Ordering::Greater))
                {
                    continue;
                }
                let mut k = if nt < NEAR_MISSES {
                    let pos = nt;
                    nt += 1;
                    pos
                } else {
                    nt - 1
                };
                while k > 0 && score > key[top[k - 1]] {
                    top[k] = top[k - 1];
                    k -= 1;
                }
                top[k] = e;
            }
            for &e in top.iter().take(nt) {
                if listed[e] == 0 {
                    listed[e] = 1;
                    list[n] = e as c_int;
                    n += 1;
                }
            }
        }
        expert_store_credit_near_misses((*g).experts_store, l, list.as_ptr(), n as c_int);
    }
}

/// Converts an [`ExpertPlace`] location into the route inspection source code.
const fn expert_place_to_route_source(place: ExpertPlace) -> u8 {
    match place {
        ExpertPlace::InMemory => ROUTE_SOURCE_MEMORY,
        ExpertPlace::ReadAhead => ROUTE_SOURCE_AHEAD,
        ExpertPlace::BeingReadAhead => ROUTE_SOURCE_LATE,
        ExpertPlace::OnSsd => ROUTE_SOURCE_SSD,
    }
}

/// Records hit counts, expert-store uses, and decode route history for every
/// resident fast-path visit executed before the latest `model_sync`.
unsafe fn flush_fast_visits(fast_visits: &mut [u8; INK2_TOTAL_LAYERS as usize], rows: c_int) {
    // SAFETY: Called right after `model_sync` so `work.route_ids` is readable.
    unsafe {
        let g = global();
        let store = (*g).experts_store;
        let st = expert_stats();
        let base_rids = (*pass_local()).work.route_ids.ptr.cast::<u32>();
        let rows_u = rows as usize;
        let topk_u = INK2_TOPK as usize;
        for (v, flag) in fast_visits.iter_mut().enumerate() {
            if *flag == 0 {
                continue;
            }
            *flag = 0;
            let l = (*g).schedule[v].phys;
            let rids = base_rids.add(v * rows_u * topk_u);
            let mut used = [0u8; INK2_EXPERTS as usize];
            let mut need = [0 as c_int; INK2_EXPERTS as usize];
            let mut nn = 0usize;
            for r in 0..rows_u {
                for k in 0..topk_u {
                    let e = *rids.add(r * topk_u + k);
                    if e >= INK2_EXPERTS as u32 {
                        die_msg(&format!("router selected expert {e}"));
                    }
                    used[e as usize] = 1;
                    let place = expert_store_locate(store, l, e as c_int);
                    if place == ExpertPlace::ReadAhead {
                        (*st).row_ahead += 1;
                    } else {
                        (*st).row_own += 1;
                    }
                    if r < ROUTE_DECODE_CAP {
                        (*g).route_id[r][v][k] = e as u16;
                        (*g).route_from[r][v][k] = if place == ExpertPlace::ReadAhead {
                            ROUTE_SOURCE_AHEAD
                        } else {
                            ROUTE_SOURCE_MEMORY
                        };
                        (*g).route_step[r][v] = (*g).route_steps;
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
            expert_store_count_use(store, l, need.as_ptr(), nn as c_int);
        }
    }
}

/// Records hit counts for every resident prefill visit executed on GPU without
/// per-layer CPU-GPU syncs.
unsafe fn flush_fast_prefill_visits(fast_visits: &mut [u8; INK2_TOTAL_LAYERS as usize]) {
    let mut all = [0 as c_int; INK2_EXPERTS as usize];
    for (e, slot) in all.iter_mut().enumerate() {
        *slot = e as c_int;
    }
    // SAFETY: `experts_store` is initialized before any forward pass.
    unsafe {
        let g = global();
        for (v, flag) in fast_visits.iter_mut().enumerate() {
            if *flag == 0 {
                continue;
            }
            *flag = 0;
            expert_store_count_use(
                (*g).experts_store,
                (*g).schedule[v].phys,
                all.as_ptr(),
                INK2_EXPERTS,
            );
        }
    }
}

/// Starts background read-ahead for all 128 experts of physical layer `l`
/// during large prefill batches.
unsafe fn prefetch_all_layer_experts(l: c_int) {
    let mut all = [0 as c_int; INK2_EXPERTS as usize];
    for (e, slot) in all.iter_mut().enumerate() {
        *slot = e as c_int;
    }
    // SAFETY: `experts_store` is live and `l` is a valid physical layer index.
    unsafe {
        expert_store_read_ahead(
            (*global()).experts_store,
            l,
            all.as_ptr(),
            INK2_EXPERTS,
            PREFETCH_LAYER_CAP_MULT * INK2_EXPERTS,
        );
    }
}

// ---- state and snapshot management ----

/// Returns the active paged global KV layout and page-table growth policy.
unsafe fn kv_page_layout() -> KvPageLayout {
    // SAFETY: Reads active context length, KV format, and MTP draft state.
    unsafe {
        let mtp_extra = if inkling2_mtp_active_drafts() > 0 {
            KV_SLICES_PER_LAYER
        } else {
            0
        };
        let slices = KV_SLICES_PER_LAYER * INK2_GLOBAL_COUNT + mtp_extra;
        let slice_bytes = (INK2_GLOBAL_PAGE_TOKENS as usize) * kv_row_bytes();
        let ctx = (*global()).opt.ctx;
        let max_pages = if ctx > 0 {
            (ctx as u32).div_ceil(INK2_GLOBAL_PAGE_TOKENS as u32).max(1) as c_int
        } else {
            1
        };
        let table_growth = StateGrowthPolicy {
            start_cap: KV_TABLE_START_PAGES,
            factor: KV_TABLE_GROW_FACTOR,
            max_step: KV_TABLE_MAX_GROW_PAGES,
            align: KV_TABLE_ALIGN_PAGES,
            max_cap: max_pages,
        };
        kv_page_layout_init(INK2_GLOBAL_PAGE_TOKENS, slice_bytes, slices, table_growth)
    }
}

/// Returns the fixed rolling GPU bytes of one [`Ink2State`].
unsafe fn state_rolling_bytes() -> usize {
    // SAFETY: Pure rounding of active ring sizes plus MTP rolling ring size.
    unsafe {
        gpu_round_up_to_pages(slide_kv_bytes())
            + gpu_round_up_to_pages(CONV_TOTAL_BYTES)
            + inkling2_mtp_state_rolling_bytes()
    }
}

/// Returns the rolling snapshot byte size, including MTP rings when active.
unsafe fn snap_rolling_bytes() -> usize {
    // SAFETY: Reads active KV row width and MTP state.
    unsafe { slide_kv_bytes() + CONV_TOTAL_BYTES + inkling2_mtp_snap_rolling_bytes() }
}

/// Returns the snapshot format flag bitmask matching active MTP and FP8 settings.
unsafe fn snap_flags() -> i32 {
    let mtp_bit = if inkling2_mtp_active_drafts() != 0 {
        SNAP_FLAG_MTP
    } else {
        0
    };
    // SAFETY: Reads active `fp8_kv` flag from `GLOBAL.opt`.
    let fp8_bit = unsafe {
        if (*global()).opt.family.inkling2.fp8_kv != 0 {
            SNAP_FLAG_FP8_KV
        } else {
            0
        }
    };
    mtp_bit | fp8_bit
}

/// Ensures global KV pages covering `[pos, pos + count)` are allocated and
/// privately owned, syncing the GPU only when allocation or copy-on-write occurs.
pub(super) unsafe fn state_prepare_write(s: *mut Ink2State, pos: c_int, count: c_int) {
    if count <= 0 {
        return;
    }
    // SAFETY: `s` points to an initialized `Ink2State`.
    unsafe {
        let ctx = (*global()).opt.ctx;
        if pos < 0 || pos + count > ctx {
            die_msg(&format!(
                "sequence length {} exceeds context limit {ctx}",
                pos + count
            ));
        }
        if kv_page_table_needs_sync(&raw const (*s).global_kv, pos, count) == 0 {
            return;
        }
        model_sync();
        if kv_page_table_prepare_write(&raw mut (*s).global_kv, pos, count) == 0 {
            die_msg(&format!(
                "out of memory growing Inkling-2-Mini KV cache to {} tokens",
                pos + count
            ));
        }
    }
}

/// Allocates a new [`Ink2State`], returning null when memory does not fit.
pub(super) unsafe extern "C" fn ink2_state_new() -> *mut ModelState {
    // SAFETY: `Ink2State` is `#[repr(C)]` and valid when zeroed before table init.
    let s = Box::into_raw(Box::new(unsafe {
        MaybeUninit::<Ink2State>::zeroed().assume_init()
    }));
    // SAFETY: Initializes page table, rolling rings, and optional MTP state.
    unsafe {
        let g = global();
        let layout = kv_page_layout();
        kv_page_table_init(
            &raw mut (*s).global_kv,
            kv_page_backend_gpu((*g).gpu, &raw mut (*g).state_slot),
            &raw const layout,
        );
        let slide_bytes = slide_kv_bytes();
        (*s).slide_kv = state_try_alloc(slide_bytes);
        (*s).conv_ring = if !(*s).slide_kv.obj.is_null() {
            state_try_alloc(CONV_TOTAL_BYTES)
        } else {
            empty_buf()
        };
        let mtp_ok = !(*s).conv_ring.obj.is_null()
            && inkling2_mtp_state_init(
                (*g).gpu,
                &raw mut (*g).state_slot,
                &raw mut (*s).mtp,
                &raw const (*s).global_kv,
            ) != 0;
        if !mtp_ok {
            if !(*s).slide_kv.obj.is_null() {
                gpu_free(&raw mut (*s).slide_kv);
            }
            if !(*s).conv_ring.obj.is_null() {
                gpu_free(&raw mut (*s).conv_ring);
            }
            inkling2_mtp_state_free(&raw mut (*s).mtp);
            kv_page_table_free(&raw mut (*s).global_kv);
            drop(Box::from_raw(s));
            return ptr::null_mut();
        }
        ptr::write_bytes((*s).slide_kv.ptr, 0, slide_bytes);
        ptr::write_bytes((*s).conv_ring.ptr, 0, CONV_TOTAL_BYTES);
        s.cast::<ModelState>()
    }
}

/// Frees an [`Ink2State`] and its GPU buffers.
pub(super) unsafe extern "C" fn ink2_state_free(ms: *mut ModelState) {
    let s = ms.cast::<Ink2State>();
    if s.is_null() {
        return;
    }
    // SAFETY: `s` was created by `ink2_state_new` and is owned uniquely.
    unsafe {
        kv_page_table_free(&raw mut (*s).global_kv);
        if !(*s).slide_kv.obj.is_null() {
            gpu_mark_to_free(&raw mut (*s).slide_kv);
        }
        if !(*s).conv_ring.obj.is_null() {
            gpu_mark_to_free(&raw mut (*s).conv_ring);
        }
        inkling2_mtp_state_free(&raw mut (*s).mtp);
        drop(Box::from_raw(s));
    }
}

/// Returns the proportional byte footprint of `ms` (or a new state when null)
/// at `positions` tokens.
unsafe extern "C" fn ink2_state_bytes(ms: *const ModelState, positions: c_int) -> usize {
    let s = ms.cast::<Ink2State>();
    // SAFETY: `kv_page_table_bytes` accepts a null table pointer for estimates.
    unsafe {
        let g = global();
        let layout = kv_page_layout();
        let backend = kv_page_backend_gpu((*g).gpu, &raw mut (*g).state_slot);
        let table = if s.is_null() {
            ptr::null()
        } else {
            &raw const (*s).global_kv
        };
        kv_page_table_bytes(table, &raw const backend, &raw const layout, positions)
            + state_rolling_bytes()
    }
}

/// Returns the extra bytes allocated when copying `positions` tokens from
/// `src_ms` into a new state growing to `target_positions`.
unsafe extern "C" fn ink2_state_copy_bytes(
    src_ms: *const ModelState,
    positions: c_int,
    target_positions: c_int,
) -> usize {
    let src = src_ms.cast::<Ink2State>();
    // SAFETY: `src` is a live initialized `Ink2State`.
    unsafe {
        kv_page_table_fork_delta_bytes(&raw const (*src).global_kv, positions, target_positions)
            + state_rolling_bytes()
    }
}

/// Writes the paged global KV regions of `ms` (16 backbone slices plus 2 MTP
/// slices when active), optionally resizing or making `[keep, positions)` writable.
unsafe extern "C" fn ink2_write_state_regions(
    ms: *mut ModelState,
    keep: c_int,
    positions: c_int,
    fill: c_int,
    out: *mut StateRegion,
) -> c_int {
    let s = ms.cast::<Ink2State>();
    // SAFETY: Caller supplies a live state and writable `out` region array.
    unsafe {
        let cap_tokens = (*s).global_kv.npages * INK2_GLOBAL_PAGE_TOKENS;
        if positions < 0 || keep < 0 || keep > positions || (fill == 0 && positions > cap_tokens) {
            die_msg(&format!(
                "invalid Inkling-2-Mini state regions for {keep}..{positions} positions"
            ));
        }
        model_sync();
        if fill != 0 {
            if keep == 0 {
                if kv_page_table_reset_writable(&raw mut (*s).global_kv, positions) == 0 {
                    die_msg(&format!(
                        "out of memory sizing Inkling-2-Mini state to {positions} tokens"
                    ));
                }
            } else {
                if keep > cap_tokens {
                    die_msg(&format!(
                        "Inkling-2-Mini kept prefix {keep} exceeds state pages {cap_tokens}"
                    ));
                }
                if positions > keep
                    && kv_page_table_prepare_write(&raw mut (*s).global_kv, keep, positions - keep)
                        == 0
                {
                    die_msg(&format!(
                        "out of memory extending Inkling-2-Mini state from {keep} to {positions} tokens"
                    ));
                }
            }
        }
        let row_bytes = kv_row_bytes() as u32;
        let slice_bytes = (*s).global_kv.layout.slice_bytes;
        let host_data = (*s).global_kv.host_ptrs.cast::<c_void>();
        let mut n = 0usize;
        for i in 0..INK2_GLOBAL_COUNT as usize {
            *out.add(n) = StateRegion {
                data: host_data,
                unit: row_bytes,
                ratio: 1,
                guard: 0,
                lag: 0,
                page_rows: INK2_GLOBAL_PAGE_TOKENS as u32,
                page_offset: (2 * i) * slice_bytes,
            };
            n += 1;
            *out.add(n) = StateRegion {
                data: host_data,
                unit: row_bytes,
                ratio: 1,
                guard: 0,
                lag: 0,
                page_rows: INK2_GLOBAL_PAGE_TOKENS as u32,
                page_offset: (2 * i + 1) * slice_bytes,
            };
            n += 1;
        }
        if inkling2_mtp_active_drafts() != 0 {
            let mtp_row_bytes = inkling2_mtp_kv_row_bytes() as u32;
            *out.add(n) = StateRegion {
                data: host_data,
                unit: mtp_row_bytes,
                ratio: 1,
                guard: 0,
                lag: 0,
                page_rows: INK2_GLOBAL_PAGE_TOKENS as u32,
                page_offset: (INK2_MTP_GLOBAL_SLICE_K as usize) * slice_bytes,
            };
            n += 1;
            *out.add(n) = StateRegion {
                data: host_data,
                unit: mtp_row_bytes,
                ratio: 1,
                guard: 0,
                lag: 0,
                page_rows: INK2_GLOBAL_PAGE_TOKENS as u32,
                page_offset: (INK2_MTP_GLOBAL_SLICE_V as usize) * slice_bytes,
            };
            n += 1;
        }
        n as c_int
    }
}

/// Shares complete global KV prefix pages from `src_ms` into `dst_ms` via
/// copy-on-write and copies any partial trailing boundary page before `positions`.
unsafe extern "C" fn ink2_state_copy(
    dst_ms: *mut ModelState,
    src_ms: *const ModelState,
    positions: c_int,
) {
    if dst_ms.cast_const() == src_ms {
        die_msg("cannot copy an Inkling-2-Mini state onto itself");
    }
    let dst = dst_ms.cast::<Ink2State>();
    let src = src_ms.cast::<Ink2State>();
    // SAFETY: `dst` and `src` are distinct live `Ink2State` instances.
    unsafe {
        model_sync();
        if kv_page_table_fork(
            &raw mut (*dst).global_kv,
            &raw const (*src).global_kv,
            positions,
        ) == 0
        {
            die_msg(&format!(
                "out of memory forking Inkling-2-Mini KV cache at {positions} tokens"
            ));
        }
    }
}

/// Captures rolling sliding-window KV, short-convolution, and optional MTP rings
/// of `ms` at `pos`, plus optional logits `lg`.
unsafe extern "C" fn ink2_snapshot_take(
    ms: *mut ModelState,
    pos: c_int,
    lg: *const c_float,
) -> *mut ModelSnapshot {
    let s = ms.cast::<Ink2State>();
    // SAFETY: Syncs GPU work before copying mapped rolling rings into host memory.
    unsafe {
        model_sync();
        let slot = &raw mut (*global()).state_slot;
        let slide_bytes = slide_kv_bytes();
        let base_rolling = slide_bytes + CONV_TOTAL_BYTES;
        let rolling = snap_rolling_bytes();
        let rows = memory_host_alloc_required(slot, rolling).cast::<u8>();
        ptr::copy_nonoverlapping((*s).slide_kv.ptr, rows, slide_bytes);
        ptr::copy_nonoverlapping((*s).conv_ring.ptr, rows.add(slide_bytes), CONV_TOTAL_BYTES);
        if inkling2_mtp_active_drafts() != 0 {
            let mtp_slide = inkling2_mtp_slide_kv_bytes();
            ptr::copy_nonoverlapping((*s).mtp.slide_kv.ptr, rows.add(base_rolling), mtp_slide);
            ptr::copy_nonoverlapping(
                (*s).mtp.frnn.ptr,
                rows.add(base_rolling + mtp_slide),
                INK2_MTP_FRNN_BYTES,
            );
        }
        let logits = if !lg.is_null() {
            let buf = memory_host_alloc_required(slot, LOGITS_BYTES).cast::<f32>();
            ptr::copy_nonoverlapping(lg, buf, INK2_VOCAB as usize);
            buf
        } else {
            ptr::null_mut()
        };
        Box::into_raw(Box::new(Ink2Snapshot { pos, rows, logits })).cast::<ModelSnapshot>()
    }
}

/// Restores rolling sliding-window KV, short-convolution, and optional MTP rings
/// from `mx` into `ms`.
unsafe extern "C" fn ink2_snapshot_restore(ms: *mut ModelState, mx: *const ModelSnapshot) {
    let s = ms.cast::<Ink2State>();
    let x = mx.cast::<Ink2Snapshot>();
    // SAFETY: Syncs GPU work before restoring host bytes into mapped GPU rings.
    unsafe {
        model_sync();
        let slide_bytes = slide_kv_bytes();
        let base_rolling = slide_bytes + CONV_TOTAL_BYTES;
        ptr::copy_nonoverlapping((*x).rows, (*s).slide_kv.ptr, slide_bytes);
        ptr::copy_nonoverlapping(
            (*x).rows.add(slide_bytes),
            (*s).conv_ring.ptr,
            CONV_TOTAL_BYTES,
        );
        if inkling2_mtp_active_drafts() != 0 {
            let mtp_slide = inkling2_mtp_slide_kv_bytes();
            ptr::copy_nonoverlapping(
                (*x).rows.add(base_rolling),
                (*s).mtp.slide_kv.ptr,
                mtp_slide,
            );
            ptr::copy_nonoverlapping(
                (*x).rows.add(base_rolling + mtp_slide),
                (*s).mtp.frnn.ptr,
                INK2_MTP_FRNN_BYTES,
            );
        }
    }
}

/// Frees a snapshot and its accounted host buffers.
pub(super) unsafe extern "C" fn ink2_snapshot_free(mx: *mut ModelSnapshot) {
    let x = mx.cast::<Ink2Snapshot>();
    if x.is_null() {
        return;
    }
    // SAFETY: `x` was allocated by `ink2_snapshot_take` or `ink2_snapshot_new_empty`.
    unsafe {
        let slot = &raw mut (*global()).state_slot;
        if !(*x).rows.is_null() {
            memory_host_free(slot, (*x).rows.cast::<c_void>());
        }
        if !(*x).logits.is_null() {
            memory_host_free(slot, (*x).logits.cast::<c_void>());
        }
        drop(Box::from_raw(x));
    }
}

/// Returns the byte footprint of one snapshot.
unsafe extern "C" fn ink2_snapshot_bytes(with_logits: c_int) -> usize {
    // SAFETY: Reads active rolling ring byte sizes.
    unsafe { snap_rolling_bytes() + if with_logits != 0 { LOGITS_BYTES } else { 0 } }
}

/// Returns the saved logits pointer of `mx`, or null when none were captured.
pub(super) unsafe extern "C" fn ink2_snapshot_logits(mx: *const ModelSnapshot) -> *const c_float {
    let x = mx.cast::<Ink2Snapshot>();
    // SAFETY: Caller supplies a live `Ink2Snapshot` pointer.
    unsafe { (*x).logits }
}

/// Writes serialized parts and metadata of `mx`, or of `ms`'s live rolling rings
/// when `mx` is null.
unsafe extern "C" fn ink2_write_snapshot_parts(
    mx: *mut ModelSnapshot,
    ms: *mut ModelState,
    pos: c_int,
    out: *mut SnapshotPart,
    meta: *mut i32,
    nmeta: *mut c_int,
) -> c_int {
    // SAFETY: Caller provides writable `out`, `meta` (`>= 2`), and `nmeta`.
    unsafe {
        model_sync();
        let x = mx.cast::<Ink2Snapshot>();
        let s = ms.cast::<Ink2State>();
        let mtp_on = inkling2_mtp_active_drafts() != 0;
        *nmeta = SNAP_META_COUNT;
        *meta.add(1) = snap_flags();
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
        *meta = pos;
        *out.add(n) = SnapshotPart {
            data: (*s).slide_kv.ptr.cast::<c_void>(),
            bytes: slide_kv_bytes(),
        };
        n += 1;
        *out.add(n) = SnapshotPart {
            data: (*s).conv_ring.ptr.cast::<c_void>(),
            bytes: CONV_TOTAL_BYTES,
        };
        n += 1;
        if mtp_on {
            *out.add(n) = SnapshotPart {
                data: (*s).mtp.slide_kv.ptr.cast::<c_void>(),
                bytes: inkling2_mtp_slide_kv_bytes(),
            };
            n += 1;
            *out.add(n) = SnapshotPart {
                data: (*s).mtp.frnn.ptr.cast::<c_void>(),
                bytes: INK2_MTP_FRNN_BYTES,
            };
            n += 1;
        }
        n as c_int
    }
}

/// Allocates an empty snapshot matching the serialized metadata, or returns null
/// when flags or arity do not match the active model configuration.
unsafe extern "C" fn ink2_snapshot_new_empty(
    meta: *const i32,
    nmeta: c_int,
    with_logits: c_int,
) -> *mut ModelSnapshot {
    // SAFETY: Reads `meta[0..2]` after checking `nmeta == 2`.
    unsafe {
        if nmeta != SNAP_META_COUNT || *meta < 0 || *meta.add(1) != snap_flags() {
            return ptr::null_mut();
        }
        let slot = &raw mut (*global()).state_slot;
        let rows = memory_host_alloc_required(slot, snap_rolling_bytes()).cast::<u8>();
        let logits = if with_logits != 0 {
            memory_host_alloc_required(slot, LOGITS_BYTES).cast::<f32>()
        } else {
            ptr::null_mut()
        };
        Box::into_raw(Box::new(Ink2Snapshot {
            pos: *meta,
            rows,
            logits,
        }))
        .cast::<ModelSnapshot>()
    }
}

// ---- forward pass helpers ----

/// Encodes attention input AttnRes, optional loop message gates, and input norm,
/// returning `(q_src, k_src, v_src)` buffer pointers.
unsafe fn encode_visit_attn_input(
    cmd: *mut GpuCommandBuffer,
    ctx: &VisitCtx,
    use_msg: bool,
    nblocks: c_int,
) -> (*const Buf, *const Buf, *const Buf) {
    // SAFETY: Active workspace and layer buffers are resident for `cmd`.
    unsafe {
        let w = &raw const (*pass_local()).work;
        let pl = ctx.pl;
        let q_src = &raw const (*w).q_in;
        let mut k_src = q_src;
        let mut v_src = q_src;
        if ctx.vis.phys == 0 {
            run_rmsnorm(
                cmd,
                &raw const (*w).cur,
                0,
                &raw const (*pl).attn_norm,
                &raw const (*w).q_in,
                ctx.rows,
                1,
            );
        } else if (*pl).is_global != 0 {
            if use_msg {
                run_attn_res(
                    cmd,
                    &AttnResArgs {
                        blocks: &raw const (*w).blk,
                        partial: &raw const (*w).cur,
                        queries: &raw const (*pl).attn_query,
                        q_off: 0,
                        out: &raw const (*w).attn_in,
                        rows: ctx.rows,
                        block_stride: (*w).cap_rows,
                        nblocks,
                        nqueries: ATTNRES_GLOBAL_QUERIES,
                        out_stride: (*w).cap_rows,
                    },
                );
                run_msg_gate_3_rmsnorm(
                    cmd,
                    &MsgGate3Args {
                        h: &raw const (*w).attn_in,
                        m: &raw const (*w).msg,
                        ctrl: [
                            &raw const (*pl).ctrl_q,
                            &raw const (*pl).ctrl_k,
                            &raw const (*pl).ctrl_v,
                        ],
                        norm_w: [
                            &raw const (*pl).q_norm,
                            &raw const (*pl).k_norm,
                            &raw const (*pl).v_norm,
                        ],
                        rows: ctx.rows,
                        distinct_h: 1,
                        is_prefill: ctx.is_prefill,
                    },
                );
            } else {
                run_attn_res_rmsnorm(
                    cmd,
                    &AttnResNormArgs {
                        blocks: &raw const (*w).blk,
                        blk_off: 0,
                        partial: &raw const (*w).cur,
                        part_off: 0,
                        queries: &raw const (*pl).attn_query,
                        q_off: 0,
                        w: [
                            &raw const (*pl).q_norm,
                            &raw const (*pl).k_norm,
                            &raw const (*pl).v_norm,
                        ],
                        out: [
                            &raw const (*w).q_in,
                            &raw const (*w).k_in,
                            &raw const (*w).v_in,
                        ],
                        rows: ctx.rows,
                        block_stride: (*w).cap_rows,
                        nblocks,
                        nqueries: ATTNRES_GLOBAL_QUERIES,
                    },
                );
            }
            k_src = &raw const (*w).k_in;
            v_src = &raw const (*w).v_in;
        } else if use_msg {
            run_attn_res(
                cmd,
                &AttnResArgs {
                    blocks: &raw const (*w).blk,
                    partial: &raw const (*w).cur,
                    queries: &raw const (*pl).attn_query,
                    q_off: 0,
                    out: &raw const (*w).attn_in,
                    rows: ctx.rows,
                    block_stride: (*w).cap_rows,
                    nblocks,
                    nqueries: 1,
                    out_stride: (*w).cap_rows,
                },
            );
            let an = &raw const (*pl).attn_norm;
            run_msg_gate_3_rmsnorm(
                cmd,
                &MsgGate3Args {
                    h: &raw const (*w).attn_in,
                    m: &raw const (*w).msg,
                    ctrl: [
                        &raw const (*pl).ctrl_q,
                        &raw const (*pl).ctrl_k,
                        &raw const (*pl).ctrl_v,
                    ],
                    norm_w: [an, an, an],
                    rows: ctx.rows,
                    distinct_h: 0,
                    is_prefill: ctx.is_prefill,
                },
            );
            k_src = &raw const (*w).k_in;
            v_src = &raw const (*w).v_in;
        } else {
            run_attn_res_rmsnorm(
                cmd,
                &AttnResNormArgs {
                    blocks: &raw const (*w).blk,
                    blk_off: 0,
                    partial: &raw const (*w).cur,
                    part_off: 0,
                    queries: &raw const (*pl).attn_query,
                    q_off: 0,
                    w: [&raw const (*pl).attn_norm, ptr::null(), ptr::null()],
                    out: [&raw const (*w).q_in, ptr::null(), ptr::null()],
                    rows: ctx.rows,
                    block_stride: (*w).cap_rows,
                    nblocks,
                    nqueries: 1,
                },
            );
        }
        (q_src, k_src, v_src)
    }
}

/// Encodes `qkvr_prep` and optional sliding prefill history staging, returning
/// the staged historical key row count `slide_hist_n`.
unsafe fn encode_visit_qkvr_prep(
    cmd: *mut GpuCommandBuffer,
    ctx: &VisitCtx,
    kv: &VisitKvInfo,
    fuse_m1: bool,
    fuse_batched: bool,
) -> u32 {
    // SAFETY: All workspace, state, and weight buffers are resident.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        let k_tbl = &raw const (*g).kernels;
        let pl = ctx.pl;
        let fp8 = (*g).opt.family.inkling2.fp8_kv != 0;
        let qp = QkvrParam {
            rows: ctx.rows as u32,
            q_stride: (*w).q_stride as u32,
            pos0: ctx.pos0 as u32,
            ring_rows: kv.ring_rows,
            is_global: (*pl).is_global as u32,
            batched: ctx.batched as u32,
            page_shift: kv.page_shift,
            k_slice_off: kv.k_slice_off,
            v_slice_off: kv.v_slice_off,
            skip_kv: if (*pl).is_global != 0 {
                ctx.skip_global as u32
            } else {
                0
            },
        };
        if ctx.is_prefill != 0 && (*pl).is_global == 0 {
            let hist_lo = if ctx.pos0 + 1 > INK2_WINDOW {
                (ctx.pos0 + 1 - INK2_WINDOW) as u32
            } else {
                0
            };
            let slide_hist_n = (ctx.pos0 as u32) - hist_lo;
            if slide_hist_n > 0 {
                let ssp = SlideStageParam {
                    hist_lo,
                    hist_n: slide_hist_n,
                    ring_rows: INK2_SLIDE_RING as u32,
                };
                gpu_select_kernel(
                    cmd,
                    if fp8 {
                        (*k_tbl).slide_kv_stage_fp8
                    } else {
                        (*k_tbl).slide_kv_stage
                    },
                );
                gpu_bind_buffer(cmd, 0, kv.kv_buf, kv.k_off);
                gpu_bind_buffer(cmd, 1, kv.kv_buf, kv.v_off);
                gpu_bind_buffer(cmd, 2, &raw const (*w).deq_k, 0);
                gpu_bind_buffer(cmd, 3, &raw const (*w).deq_v, 0);
                copy_param(cmd, 4, &ssp);
                gpu_run_kernel(cmd, slide_hist_n, 1, 1, ROW_THREADS, 1, 1);
            }
            let spp = SlidePrepParam {
                rows: ctx.rows as u32,
                q_stride: (*w).q_stride as u32,
                pos0: ctx.pos0 as u32,
                hist_n: slide_hist_n,
                ring_rows: INK2_SLIDE_RING as u32,
            };
            gpu_select_kernel(
                cmd,
                if fp8 {
                    (*k_tbl).qkvr_prep_fp8_slide_prefill
                } else {
                    (*k_tbl).qkvr_prep_slide_prefill
                },
            );
            gpu_bind_buffer(cmd, 0, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*w).k_conv, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*w).v_conv, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*w).r_raw, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*pl).q_clip_scale, 0);
            gpu_bind_buffer(cmd, 5, &raw const (*pl).rel_clip_scale, 0);
            gpu_bind_buffer(cmd, 6, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(cmd, 7, kv.kv_buf, kv.k_off);
            gpu_bind_buffer(cmd, 8, kv.kv_buf, kv.v_off);
            gpu_bind_buffer(cmd, 9, &raw const (*w).deq_k, 0);
            gpu_bind_buffer(cmd, 10, &raw const (*w).deq_v, 0);
            gpu_bind_buffer(cmd, 11, &raw const (*w).r_out, 0);
            copy_param(cmd, 12, &spp);
            gpu_run_kernel(cmd, QKVR_HEADS, ctx.rows as u32, 1, QKVR_THREADS, 1, 1);
            return slide_hist_n;
        }
        if fuse_m1 {
            gpu_select_kernel(
                cmd,
                if fp8 {
                    (*k_tbl).sconv_qkvr_fp8_m1
                } else {
                    (*k_tbl).sconv_qkvr_m1
                },
            );
            gpu_bind_buffer(cmd, 0, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*w).k_raw, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*w).v_raw, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*w).r_raw, 0);
            gpu_bind_buffer(
                cmd,
                4,
                &raw const (*ctx.state).conv_ring,
                conv_ring_off(ctx.visit, CONV_K_OFF),
            );
            gpu_bind_buffer(cmd, 5, &raw const (*pl).k_sconv_w, 0);
            gpu_bind_buffer(
                cmd,
                6,
                &raw const (*ctx.state).conv_ring,
                conv_ring_off(ctx.visit, CONV_V_OFF),
            );
            gpu_bind_buffer(cmd, 7, &raw const (*pl).v_sconv_w, 0);
            gpu_bind_buffer(cmd, 8, &raw const (*pl).q_clip_scale, 0);
            gpu_bind_buffer(cmd, 9, &raw const (*pl).rel_clip_scale, 0);
            gpu_bind_buffer(cmd, 10, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(cmd, 11, kv.kv_buf, kv.k_off);
            gpu_bind_buffer(cmd, 12, kv.kv_buf, kv.v_off);
            gpu_bind_buffer(cmd, 13, &raw const (*w).r_out, 0);
            copy_param(cmd, 14, &qp);
            gpu_run_kernel(cmd, QKVR_HEADS, 1, 1, QKVR_THREADS, 1, 1);
            return 0;
        }
        if fuse_batched {
            let step = (INK2_MAX_BATCH_ROWS as usize) * size_of::<SconvTarget>();
            let k_tgt_off = ((ctx.visit as usize) * (SCONV_RINGS_PER_LAYER as usize)
                + (SCONV_KIND_K as usize))
                * step;
            let v_tgt_off = ((ctx.visit as usize) * (SCONV_RINGS_PER_LAYER as usize)
                + (SCONV_KIND_V as usize))
                * step;
            gpu_select_kernel(
                cmd,
                if fp8 {
                    (*k_tbl).sconv_qkvr_fp8_batched
                } else {
                    (*k_tbl).sconv_qkvr_batched
                },
            );
            gpu_bind_buffer(cmd, 0, &raw const (*w).q_raw, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*w).k_raw, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*w).v_raw, 0);
            gpu_bind_buffer(cmd, 3, &raw const (*w).r_raw, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*w).sconv_tgt, k_tgt_off);
            gpu_bind_buffer(cmd, 5, &raw const (*pl).k_sconv_w, 0);
            gpu_bind_buffer(cmd, 6, &raw const (*w).sconv_tgt, v_tgt_off);
            gpu_bind_buffer(cmd, 7, &raw const (*pl).v_sconv_w, 0);
            gpu_bind_buffer(cmd, 8, &raw const (*pl).q_clip_scale, 0);
            gpu_bind_buffer(cmd, 9, &raw const (*pl).rel_clip_scale, 0);
            gpu_bind_buffer(cmd, 10, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(cmd, 11, &raw const (*w).kv_tgt, kv.kv_tgt_off);
            gpu_bind_buffer(cmd, 12, &raw const (*w).r_out, 0);
            copy_param(cmd, 13, &qp);
            gpu_run_kernel(cmd, QKVR_HEADS, ctx.rows as u32, 1, QKVR_THREADS, 1, 1);
            return 0;
        }
        gpu_select_kernel(
            cmd,
            if fp8 {
                (*k_tbl).qkvr_prep_fp8
            } else {
                (*k_tbl).qkvr_prep
            },
        );
        gpu_bind_buffer(cmd, 0, &raw const (*w).q_raw, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*w).k_conv, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*w).v_conv, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*w).r_raw, 0);
        gpu_bind_buffer(cmd, 4, &raw const (*pl).q_clip_scale, 0);
        gpu_bind_buffer(cmd, 5, &raw const (*pl).rel_clip_scale, 0);
        gpu_bind_buffer(cmd, 6, &raw const (*w).q_hm, 0);
        gpu_bind_buffer(cmd, 7, kv.kv_buf, kv.k_off);
        gpu_bind_buffer(cmd, 8, kv.kv_buf, kv.v_off);
        gpu_bind_buffer(cmd, 9, &raw const (*w).r_out, 0);
        gpu_bind_buffer(cmd, 10, &raw const (*w).kv_tgt, kv.kv_tgt_off);
        copy_param(cmd, 11, &qp);
        gpu_run_kernel(cmd, QKVR_HEADS, ctx.rows as u32, 1, QKVR_THREADS, 1, 1);
        0
    }
}

/// Encodes FlashAttention prefill or FlashDecoding attention with on-the-fly
/// relative position bias.
unsafe fn encode_visit_attention(
    cmd: *mut GpuCommandBuffer,
    ctx: &VisitCtx,
    kv: &VisitKvInfo,
    slide_hist_n: u32,
) {
    // SAFETY: Caller prepared `q_hm`, `r_out`, `sink`, `gate`, and KV buffers.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        let k_tbl = &raw const (*g).kernels;
        let pl = ctx.pl;
        let fp8 = (*g).opt.family.inkling2.fp8_kv != 0;
        let window = if (*pl).is_global != 0 {
            0u32
        } else {
            INK2_WINDOW as u32
        };
        if ctx.is_prefill != 0 {
            let q_tiles = (ctx.rows as u32).div_ceil(PREFILL_Q_GROUP as u32);
            if (*pl).is_global == 0 {
                let app = AttendPrefillParam {
                    rows: ctx.rows as u32,
                    q_stride: (*w).q_stride as u32,
                    pos0: slide_hist_n,
                    ring_rows: 0,
                    window,
                    page_shift: 0,
                    k_slice_off: 0,
                    v_slice_off: 0,
                };
                gpu_select_kernel(cmd, (*k_tbl).attend_prefill_rel);
                gpu_bind_buffer(cmd, 0, &raw const (*w).q_hm, 0);
                gpu_bind_buffer(cmd, 1, &raw const (*w).deq_k, 0);
                gpu_bind_buffer(cmd, 2, &raw const (*w).deq_v, 0);
                gpu_bind_buffer(cmd, 3, &raw const (*w).r_out, 0);
                gpu_bind_buffer(cmd, 4, &raw const (*pl).rel_proj_t, 0);
                gpu_bind_buffer(cmd, 5, &raw const (*w).sink, 0);
                gpu_bind_buffer(cmd, 6, &raw const (*w).gate, 0);
                gpu_bind_buffer(cmd, 7, &raw const (*w).attn_out, 0);
                copy_param(cmd, 8, &app);
                gpu_run_kernel(
                    cmd,
                    q_tiles * (INK2_HEADS as u32),
                    1,
                    1,
                    PREFILL_THREADS,
                    1,
                    1,
                );
            } else if !fp8 {
                let app = AttendPrefillParam {
                    rows: ctx.rows as u32,
                    q_stride: (*w).q_stride as u32,
                    pos0: ctx.pos0 as u32,
                    ring_rows: kv.ring_rows,
                    window,
                    page_shift: kv.page_shift,
                    k_slice_off: kv.k_slice_off,
                    v_slice_off: kv.v_slice_off,
                };
                gpu_select_kernel(cmd, (*k_tbl).attend_prefill_rel);
                gpu_bind_buffer(cmd, 0, &raw const (*w).q_hm, 0);
                gpu_bind_buffer(cmd, 1, kv.kv_buf, kv.k_off);
                gpu_bind_buffer(cmd, 2, kv.kv_buf, kv.v_off);
                gpu_bind_buffer(cmd, 3, &raw const (*w).r_out, 0);
                gpu_bind_buffer(cmd, 4, &raw const (*pl).rel_proj_t, 0);
                gpu_bind_buffer(cmd, 5, &raw const (*w).sink, 0);
                gpu_bind_buffer(cmd, 6, &raw const (*w).gate, 0);
                gpu_bind_buffer(cmd, 7, &raw const (*w).attn_out, 0);
                copy_param(cmd, 8, &app);
                gpu_run_kernel(
                    cmd,
                    q_tiles * (INK2_HEADS as u32),
                    1,
                    1,
                    PREFILL_THREADS,
                    1,
                    1,
                );
            } else if ctx.pos0 + ctx.rows <= FP8_PREFILL_SLAB_ROWS {
                let n_deq = (ctx.pos0 + ctx.rows) as u32;
                let dp = Fp8DequantParam {
                    start_row: 0,
                    n_rows: n_deq,
                    page_shift: kv.page_shift,
                    k_slice_off: kv.k_slice_off,
                    v_slice_off: kv.v_slice_off,
                };
                gpu_select_kernel(cmd, (*k_tbl).fp8_dequant_kv);
                gpu_bind_buffer(cmd, 0, kv.kv_buf, kv.k_off);
                gpu_bind_buffer(cmd, 1, kv.kv_buf, kv.v_off);
                gpu_bind_buffer(cmd, 2, &raw const (*w).deq_k, 0);
                gpu_bind_buffer(cmd, 3, &raw const (*w).deq_v, 0);
                copy_param(cmd, 4, &dp);
                gpu_run_kernel(cmd, n_deq, 1, 1, ROW_THREADS, 1, 1);

                let app = AttendPrefillParam {
                    rows: ctx.rows as u32,
                    q_stride: (*w).q_stride as u32,
                    pos0: ctx.pos0 as u32,
                    ring_rows: 0,
                    window: 0,
                    page_shift: 0,
                    k_slice_off: 0,
                    v_slice_off: 0,
                };
                gpu_select_kernel(cmd, (*k_tbl).attend_prefill_rel);
                gpu_bind_buffer(cmd, 0, &raw const (*w).q_hm, 0);
                gpu_bind_buffer(cmd, 1, &raw const (*w).deq_k, 0);
                gpu_bind_buffer(cmd, 2, &raw const (*w).deq_v, 0);
                gpu_bind_buffer(cmd, 3, &raw const (*w).r_out, 0);
                gpu_bind_buffer(cmd, 4, &raw const (*pl).rel_proj_t, 0);
                gpu_bind_buffer(cmd, 5, &raw const (*w).sink, 0);
                gpu_bind_buffer(cmd, 6, &raw const (*w).gate, 0);
                gpu_bind_buffer(cmd, 7, &raw const (*w).attn_out, 0);
                copy_param(cmd, 8, &app);
                gpu_run_kernel(
                    cmd,
                    q_tiles * (INK2_HEADS as u32),
                    1,
                    1,
                    PREFILL_THREADS,
                    1,
                    1,
                );
            } else {
                let total_k = (ctx.pos0 + ctx.rows) as u32;
                let slab = FP8_PREFILL_SLAB_ROWS as u32;
                let mut ks = 0u32;
                while ks < total_k {
                    let kc = (total_k - ks).min(slab);
                    let dp = Fp8DequantParam {
                        start_row: ks,
                        n_rows: kc,
                        page_shift: kv.page_shift,
                        k_slice_off: kv.k_slice_off,
                        v_slice_off: kv.v_slice_off,
                    };
                    gpu_select_kernel(cmd, (*k_tbl).fp8_dequant_kv);
                    gpu_bind_buffer(cmd, 0, kv.kv_buf, kv.k_off);
                    gpu_bind_buffer(cmd, 1, kv.kv_buf, kv.v_off);
                    gpu_bind_buffer(cmd, 2, &raw const (*w).deq_k, 0);
                    gpu_bind_buffer(cmd, 3, &raw const (*w).deq_v, 0);
                    copy_param(cmd, 4, &dp);
                    gpu_run_kernel(cmd, kc, 1, 1, ROW_THREADS, 1, 1);

                    let sp = AttendSlabParam {
                        rows: ctx.rows as u32,
                        q_stride: (*w).q_stride as u32,
                        pos0: ctx.pos0 as u32,
                        k_start: ks,
                        k_count: kc,
                        is_first: u32::from(ks == 0),
                        is_last: u32::from(ks + kc == total_k),
                    };
                    gpu_select_kernel(cmd, (*k_tbl).attend_prefill_slab_rel);
                    gpu_bind_buffer(cmd, 0, &raw const (*w).q_hm, 0);
                    gpu_bind_buffer(cmd, 1, &raw const (*w).deq_k, 0);
                    gpu_bind_buffer(cmd, 2, &raw const (*w).deq_v, 0);
                    gpu_bind_buffer(cmd, 3, &raw const (*w).r_out, 0);
                    gpu_bind_buffer(cmd, 4, &raw const (*pl).rel_proj_t, 0);
                    gpu_bind_buffer(cmd, 5, &raw const (*w).sink, 0);
                    gpu_bind_buffer(cmd, 6, &raw const (*w).gate, 0);
                    gpu_bind_buffer(cmd, 7, &raw const (*w).attn_out, 0);
                    gpu_bind_buffer(cmd, 8, &raw const (*w).slab_ml, 0);
                    copy_param(cmd, 9, &sp);
                    gpu_run_kernel(
                        cmd,
                        q_tiles * (INK2_HEADS as u32),
                        1,
                        1,
                        PREFILL_THREADS,
                        1,
                        1,
                    );
                    ks += slab;
                }
            }
            return;
        }

        let use_multi = ctx.batched == 0 && ctx.rows >= 2;
        let mut total_k = ctx.max_pos + 1;
        if window != 0 && total_k > window as c_int {
            total_k = window as c_int;
        }
        let part_target = if !use_multi && (*pl).is_global == 0 {
            DECODE_SLIDE_PART_TARGET
        } else {
            DECODE_PART_TARGET
        };
        let nparts = (total_k.max(1) as u32)
            .div_ceil(part_target as u32)
            .clamp(1, MAX_DECODE_PARTS as u32) as c_int;
        let adp = AttendDecodeParam {
            rows: ctx.rows as u32,
            q_stride: (*w).q_stride as u32,
            pos0: ctx.pos0 as u32,
            ring_rows: kv.ring_rows,
            window,
            nparts: nparts as u32,
            part_stride: MAX_DECODE_PARTS as u32,
            batched: ctx.batched as u32,
            page_shift: kv.page_shift,
            k_slice_off: kv.k_slice_off,
            v_slice_off: kv.v_slice_off,
        };
        if use_multi {
            let row_chunks = (ctx.rows as u32).div_ceil(ATTEND_MULTI_ROWS as u32);
            gpu_select_kernel(
                cmd,
                if fp8 {
                    (*k_tbl).attend_part_fp8_rel_multi
                } else {
                    (*k_tbl).attend_part_rel_multi
                },
            );
            gpu_bind_buffer(cmd, 0, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(cmd, 1, kv.kv_buf, kv.k_off);
            gpu_bind_buffer(cmd, 2, kv.kv_buf, kv.v_off);
            gpu_bind_buffer(cmd, 3, &raw const (*w).r_out, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*pl).rel_proj_t, 0);
            gpu_bind_buffer(cmd, 5, &raw const (*w).part, 0);
            copy_param(cmd, 6, &adp);
            gpu_run_kernel(
                cmd,
                (INK2_HEADS as u32) * row_chunks,
                nparts as u32,
                1,
                DECODE_THREADS,
                1,
                1,
            );
        } else {
            gpu_select_kernel(
                cmd,
                if fp8 {
                    (*k_tbl).attend_part_fp8_rel
                } else {
                    (*k_tbl).attend_part_rel
                },
            );
            gpu_bind_buffer(cmd, 0, &raw const (*w).q_hm, 0);
            gpu_bind_buffer(cmd, 1, kv.kv_buf, kv.k_off);
            gpu_bind_buffer(cmd, 2, kv.kv_buf, kv.v_off);
            gpu_bind_buffer(cmd, 3, &raw const (*w).r_out, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*pl).rel_proj_t, 0);
            gpu_bind_buffer(cmd, 5, &raw const (*w).kv_tgt, kv.kv_tgt_off);
            gpu_bind_buffer(cmd, 6, &raw const (*w).part, 0);
            copy_param(cmd, 7, &adp);
            gpu_run_kernel(
                cmd,
                INK2_KV_HEADS as u32,
                nparts as u32,
                ctx.rows as u32,
                DECODE_THREADS,
                1,
                1,
            );
        }

        gpu_select_kernel(cmd, (*k_tbl).attend_combine);
        gpu_bind_buffer(cmd, 0, &raw const (*w).part, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*w).sink, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*w).gate, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*w).attn_out, 0);
        copy_param(cmd, 4, &adp);
        gpu_run_kernel(
            cmd,
            INK2_HEADS as u32,
            ctx.rows as u32,
            1,
            COMBINE_THREADS,
            1,
            1,
        );
    }
}

/// Dispatches GPU indirect tile grouping and expert execution for a resident layer.
unsafe fn encode_visit_moe_resident(
    cmd: *mut GpuCommandBuffer,
    ctx: &VisitCtx,
    group_kernel: c_int,
    route_ids_off: usize,
    generation: u64,
    fast_visits: &mut [u8; INK2_TOTAL_LAYERS as usize],
) {
    let l = ctx.vis.phys;
    // SAFETY: Caller verified `layer_is_reachable(l)` with `generation`.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        hold_layer_if_needed(l);
        refresh_layer_table(l, generation);
        let dim4 = (INK2_DIM as u32) / VEC4_WIDTH;
        let gip = MoeGroupIndParam {
            rows: ctx.rows as u32,
            topk: INK2_TOPK as u32,
            gx13_mv: (INK2_W13_ROWS as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32),
            gx2_mv: (INK2_DIM as u32).div_ceil(MOE_MV_ROWS_PER_TG as u32),
            gx13_mm: (INK2_W13_ROWS as u32).div_ceil(MOE_MM_TILE as u32),
            gx2_mm: (INK2_DIM as u32).div_ceil(MOE_MM_TILE as u32),
            gx_gather: dim4.div_ceil(COMBINE_THREADS),
        };
        gpu_select_kernel(cmd, group_kernel);
        gpu_bind_buffer(cmd, 0, &raw const (*w).route_ids, route_ids_off);
        gpu_bind_buffer(cmd, 1, &raw const (*w).route_w, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*w).ptok, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*w).pw, 0);
        gpu_bind_buffer(cmd, 4, &raw const (*w).tp, 0);
        gpu_bind_buffer(cmd, 5, &raw const (*w).tiles, 0);
        gpu_bind_buffer(cmd, 6, &raw const (*w).mm_tiles, 0);
        gpu_bind_buffer(cmd, 7, &raw const (*w).moe_indirect, 0);
        copy_param(cmd, 8, &gip);
        gpu_run_kernel(cmd, 1, 1, 1, ROUTE_THREADS, 1, 1);
        encode_moe_experts_indirect(
            cmd,
            ctx.pl,
            &raw const (*g).layer_table[l as usize],
            ctx.rows,
            c_int::from(ctx.batched == 0),
        );
        fast_visits[ctx.visit as usize] = 1;
    }
}

/// Syncs, resizes, optionally yields to a waiting decoder, streams needed experts
/// for a prefill visit, and restarts `cmd`.
unsafe fn run_visit_moe_streaming_prefill(
    cmd: *mut GpuCommandBuffer,
    ctx: &VisitCtx,
    decoder_waiting: bool,
    fast_visits: &mut [u8; INK2_TOTAL_LAYERS as usize],
) {
    let l = ctx.vis.phys;
    // SAFETY: Holds no Rust references across `model_sync`, `pass_wait`, or SSD waits.
    unsafe {
        let g = global();
        let store = (*g).experts_store;
        model_commit(cmd);
        model_sync();
        flush_fast_prefill_visits(fast_visits);
        held_release_all();
        expert_store_resize_in_prompt(store, l);
        if decoder_waiting {
            pass_wait(ctx.wait);
        }
        let w = &raw const (*pass_local()).work;
        let ntiles = inkling2_group_expert_tiles(
            (*w).route_ids.ptr.cast::<u32>(),
            (*w).route_w.ptr.cast::<f32>(),
            ctx.rows,
            MOE_MM_GROUP_MAX,
            (*w).ptok.ptr.cast::<c_int>(),
            (*w).pw.ptr.cast::<f32>(),
            (*w).tp.ptr.cast::<c_int>(),
            (*w).tiles.ptr.cast::<Ink2MoeTile>(),
        );
        let mut has_mv: c_int = 0;
        let mut has_mm: c_int = 0;
        let mut need = [0 as c_int; INK2_EXPERTS as usize];
        let mut nn = 0usize;
        let mut used = [0u8; INK2_EXPERTS as usize];
        let tl = (*w).tiles.ptr.cast::<Ink2MoeTile>();
        for t in 0..ntiles as usize {
            let tile = *tl.add(t);
            used[tile.expert as usize] = 1;
            if tile.count <= MOE_MV_MAX_M as u32 {
                has_mv = 1;
            } else {
                has_mm = 1;
            }
        }
        for (e, &u) in used.iter().enumerate() {
            if u != 0 {
                need[nn] = e as c_int;
                nn += 1;
            }
        }
        hold_experts(l, need.as_ptr(), nn as c_int);
        expert_store_cancel_read_aheads(store, l, need.as_ptr(), nn as c_int);
        expert_store_unprotect_read_aheads(store, l);
        if ctx.rows >= PREFILL_BULK_ROWS
            && ctx.visit + 1 < INK2_TOTAL_LAYERS
            && (*g).schedule[(ctx.visit + 1) as usize].phys == l + 1
        {
            prefetch_all_layer_experts(l + 1);
        }
        expert_store_wait_for_reads(store, l, need.as_ptr(), nn as c_int);
        *cmd = gpu_begin((*g).gpu);
        fill_streaming_table(cmd, l, &need[..nn]);
        encode_moe_experts(
            cmd,
            &MoeExpertArgs {
                pl: ctx.pl,
                expert_table: &raw const (*pass_local()).work.expert_table,
                rows: ctx.rows,
                ntiles,
                run_mv: has_mv,
                run_mm: has_mm,
                run_combine: c_int::from(ctx.batched == 0),
            },
        );
    }
}

/// Syncs, logs route origins, credits near-miss experts, streams missing experts
/// for a decode/verify visit, and restarts `cmd`.
unsafe fn run_visit_moe_streaming_decode(
    cmd: *mut GpuCommandBuffer,
    ctx: &VisitCtx,
    fast_visits: &mut [u8; INK2_TOTAL_LAYERS as usize],
) {
    let l = ctx.vis.phys;
    let v = ctx.visit as usize;
    let rows_u = ctx.rows as usize;
    let topk_u = INK2_TOPK as usize;
    // SAFETY: Holds no Rust references across `model_sync` or `expert_store_wait_for_reads`.
    unsafe {
        let g = global();
        let store = (*g).experts_store;
        model_commit(cmd);
        model_sync();
        flush_fast_visits(fast_visits, ctx.rows);
        held_release_all();

        let w = &raw const (*pass_local()).work;
        let rids = (*w).route_ids.ptr.cast::<u32>().add(v * rows_u * topk_u);
        let st = expert_stats();
        let mut used = [0u8; INK2_EXPERTS as usize];
        let mut need = [0 as c_int; INK2_EXPERTS as usize];
        let mut nn = 0usize;
        for r in 0..rows_u {
            for k in 0..topk_u {
                let e = *rids.add(r * topk_u + k);
                if e >= INK2_EXPERTS as u32 {
                    die_msg(&format!("router selected expert {e}"));
                }
                used[e as usize] = 1;
                let place = expert_store_locate(store, l, e as c_int);
                match place {
                    ExpertPlace::InMemory => (*st).row_own += 1,
                    ExpertPlace::ReadAhead => (*st).row_ahead += 1,
                    ExpertPlace::BeingReadAhead => (*st).row_late += 1,
                    ExpertPlace::OnSsd => (*st).row_ssd += 1,
                }
                if r < ROUTE_DECODE_CAP {
                    (*g).route_id[r][v][k] = e as u16;
                    (*g).route_from[r][v][k] = expert_place_to_route_source(place);
                    (*g).route_step[r][v] = (*g).route_steps;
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

        hold_experts(l, need.as_ptr(), nn as c_int);
        expert_store_cancel_read_aheads(store, l, need.as_ptr(), nn as c_int);
        expert_store_unprotect_read_aheads(store, l);
        credit_near_misses(l, ctx.rows, &used);
        expert_store_wait_for_reads(store, l, need.as_ptr(), nn as c_int);

        let w_after = &raw const (*pass_local()).work;
        let rids_after = (*w_after)
            .route_ids
            .ptr
            .cast::<u32>()
            .add(v * rows_u * topk_u);
        let ntiles = inkling2_group_expert_tiles(
            rids_after,
            (*w_after).route_w.ptr.cast::<f32>(),
            ctx.rows,
            MOE_MM_TILE,
            (*w_after).ptok.ptr.cast::<c_int>(),
            (*w_after).pw.ptr.cast::<f32>(),
            (*w_after).tp.ptr.cast::<c_int>(),
            (*w_after).tiles.ptr.cast::<Ink2MoeTile>(),
        );
        let mut has_mv: c_int = 0;
        let mut has_mm: c_int = 0;
        let tl = (*w_after).tiles.ptr.cast::<Ink2MoeTile>();
        for t in 0..ntiles as usize {
            if (*tl.add(t)).count <= MOE_MV_MAX_M as u32 {
                has_mv = 1;
            } else {
                has_mm = 1;
            }
        }
        *cmd = gpu_begin((*g).gpu);
        fill_streaming_table(cmd, l, &need[..nn]);
        encode_moe_experts(
            cmd,
            &MoeExpertArgs {
                pl: ctx.pl,
                expert_table: &raw const (*pass_local()).work.expert_table,
                rows: ctx.rows,
                ntiles,
                run_mv: has_mv,
                run_mm: has_mm,
                run_combine: c_int::from(ctx.batched == 0),
            },
        );
    }
}

/// Runs one logical visit `ctx.visit` (`0..48`) over `ctx.rows` tokens.
unsafe fn run_visit(
    cmd: *mut GpuCommandBuffer,
    ctx: &VisitCtx,
    nblocks: &mut c_int,
    fast_visits: &mut [u8; INK2_TOTAL_LAYERS as usize],
) {
    // SAFETY: Caller prepared workspace and state KV pages; no `&mut` crosses sync points.
    unsafe {
        let g = global();
        let w = &raw const (*pass_local()).work;
        let l = ctx.vis.phys;
        let pl = ctx.pl;
        let stride_bytes = ((*w).cap_rows as usize) * (INK2_DIM as usize) * size_of::<f32>();
        let use_msg = ctx.vis.loop_pass > 0;
        if ctx.is_prefill != 0 {
            expert_store_set_prompt_layer((*g).experts_store, l);
        }

        if use_msg {
            let q_off = (ctx.vis.loop_idx as usize)
                * (INK2_MSG_COUNT as usize)
                * (INK2_DIM as usize)
                * size_of::<f32>();
            run_attn_res(
                cmd,
                &AttnResArgs {
                    blocks: &raw const (*w).prev_blk,
                    partial: &raw const (*w).prev_cur,
                    queries: &raw const (*g).msg_queries,
                    q_off,
                    out: &raw const (*w).msg,
                    rows: ctx.rows,
                    block_stride: (*w).cap_rows,
                    nblocks: 1,
                    nqueries: INK2_MSG_COUNT,
                    out_stride: (*w).cap_rows,
                },
            );
        }

        let (q_src, k_src, v_src) = encode_visit_attn_input(cmd, ctx, use_msg, *nblocks);

        let fuse_kv_prep_m1 = (*pl).is_global == 0 && ctx.rows == 1 && ctx.batched == 0;
        let fuse_kv_prep_batched = (*pl).is_global == 0 && ctx.batched != 0;
        run_qgrs(cmd, pl, q_src, ctx.rows, ctx.is_prefill);
        let k_ring = SconvRingRef {
            state: ctx.state,
            visit: ctx.visit,
            sub_off: CONV_K_OFF,
            kind: SCONV_KIND_K,
            rows: ctx.rows,
            pos0: ctx.pos0,
            batched: ctx.batched,
        };
        let v_ring = SconvRingRef {
            sub_off: CONV_V_OFF,
            kind: SCONV_KIND_V,
            ..k_ring
        };
        if (*pl).is_global == 0 && !use_msg {
            run_bf16_linear2(
                cmd,
                &Bf16Linear2Args {
                    a: &raw const (*pl).wk,
                    ya: &raw const (*w).k_raw,
                    b: &raw const (*pl).wv,
                    yb: &raw const (*w).v_raw,
                    x: q_src,
                    m: ctx.rows,
                    round: 1,
                    is_prefill: ctx.is_prefill,
                },
            );
            if !fuse_kv_prep_m1 && !fuse_kv_prep_batched {
                run_sconv_static(
                    cmd,
                    &raw const (*w).k_raw,
                    &raw const (*pl).k_sconv_w,
                    &raw const (*w).k_conv,
                    INK2_KV_DIM,
                    &k_ring,
                );
                run_sconv_static(
                    cmd,
                    &raw const (*w).v_raw,
                    &raw const (*pl).v_sconv_w,
                    &raw const (*w).v_conv,
                    INK2_KV_DIM,
                    &v_ring,
                );
            }
        } else if (*pl).is_global != 0 {
            run_kv_dyn(
                cmd,
                &raw const (*pl).wk_dyn_w,
                k_src,
                &raw const (*w).k_raw,
                &raw const (*w).dyn_w,
                ctx.rows,
                ctx.is_prefill,
            );
            run_sconv_dynamic(
                cmd,
                &raw const (*w).k_raw,
                &raw const (*pl).k_sconv_w,
                &raw const (*w).dyn_w,
                &raw const (*w).k_conv,
                &k_ring,
            );
            run_kv_dyn(
                cmd,
                &raw const (*pl).wv_dyn_w,
                v_src,
                &raw const (*w).v_raw,
                &raw const (*w).dyn_w,
                ctx.rows,
                ctx.is_prefill,
            );
            run_sconv_dynamic(
                cmd,
                &raw const (*w).v_raw,
                &raw const (*pl).v_sconv_w,
                &raw const (*w).dyn_w,
                &raw const (*w).v_conv,
                &v_ring,
            );
        } else {
            run_kv_dual(cmd, pl, k_src, v_src, ctx.rows, ctx.is_prefill);
            if !fuse_kv_prep_m1 && !fuse_kv_prep_batched {
                run_sconv_static(
                    cmd,
                    &raw const (*w).k_raw,
                    &raw const (*pl).k_sconv_w,
                    &raw const (*w).k_conv,
                    INK2_KV_DIM,
                    &k_ring,
                );
                run_sconv_static(
                    cmd,
                    &raw const (*w).v_raw,
                    &raw const (*pl).v_sconv_w,
                    &raw const (*w).v_conv,
                    INK2_KV_DIM,
                    &v_ring,
                );
            }
        }

        let is_g = (*pl).is_global != 0;
        let slice_bytes = (*ctx.state).global_kv.layout.slice_bytes;
        let kv = VisitKvInfo {
            kv_buf: if is_g {
                &raw const (*ctx.state).global_kv.gpu_addrs
            } else {
                &raw const (*ctx.state).slide_kv
            },
            k_off: if is_g {
                0
            } else {
                slide_ring_off(ctx.vis.slide_slot, 0)
            },
            v_off: if is_g {
                0
            } else {
                slide_ring_off(ctx.vis.slide_slot, 1)
            },
            ring_rows: if is_g { 0 } else { INK2_SLIDE_RING as u32 },
            page_shift: if is_g {
                (*ctx.state).global_kv.layout.page_shift
            } else {
                0
            },
            k_slice_off: if is_g {
                ((2 * ctx.vis.global_slot) as usize * slice_bytes) as u32
            } else {
                0
            },
            v_slice_off: if is_g {
                ((2 * ctx.vis.global_slot + 1) as usize * slice_bytes) as u32
            } else {
                0
            },
            kv_tgt_off: (ctx.visit as usize)
                * (INK2_MAX_BATCH_ROWS as usize)
                * size_of::<KvTarget>(),
        };

        let slide_hist_n =
            encode_visit_qkvr_prep(cmd, ctx, &kv, fuse_kv_prep_m1, fuse_kv_prep_batched);
        encode_visit_attention(cmd, ctx, &kv, slide_hist_n);

        run_bf16_linear(
            cmd,
            &raw const (*pl).wo.w,
            &raw const (*w).attn_out,
            &raw const (*w).cur2,
            LinShape {
                m: ctx.rows,
                n: (*pl).wo.n,
                k: (*pl).wo.k,
                ldy: (*pl).wo.n,
                round: 1,
                is_prefill: ctx.is_prefill,
            },
        );
        let blk_off = if ctx.vis.is_boundary != 0 {
            (*nblocks as usize) * stride_bytes
        } else {
            0
        };
        run_sconv_static_post(
            cmd,
            &SconvPostArgs {
                x: &raw const (*w).cur2,
                w: &raw const (*pl).attn_sconv_w,
                cur: &raw const (*w).cur,
                out: &raw const (*w).residual,
                blk: &raw const (*w).blk,
                blk_off,
                ring: SconvRingRef {
                    sub_off: CONV_ATTN_OFF,
                    kind: SCONV_KIND_ATTN,
                    ..k_ring
                },
                is_boundary: ctx.vis.is_boundary,
            },
        );
        if ctx.vis.is_boundary != 0 {
            *nblocks += 1;
        }

        if use_msg {
            run_attn_res(
                cmd,
                &AttnResArgs {
                    blocks: &raw const (*w).blk,
                    partial: &raw const (*w).residual,
                    queries: &raw const (*pl).mlp_query,
                    q_off: 0,
                    out: &raw const (*w).attn_in,
                    rows: ctx.rows,
                    block_stride: (*w).cap_rows,
                    nblocks: *nblocks,
                    nqueries: 1,
                    out_stride: (*w).cap_rows,
                },
            );
            run_msg_gate(
                cmd,
                &MsgGateArgs {
                    h: &raw const (*w).attn_in,
                    h_off: 0,
                    m: &raw const (*w).msg,
                    m_off: MSG_STREAM_MLP_IDX * stride_bytes,
                    ctrl: &raw const (*pl).ctrl_mlp,
                    out: &raw const (*w).msg_gated,
                    rows: ctx.rows,
                    is_prefill: ctx.is_prefill,
                },
            );
            run_rmsnorm(
                cmd,
                &raw const (*w).msg_gated,
                0,
                &raw const (*pl).mlp_norm,
                &raw const (*w).q_in,
                ctx.rows,
                1,
            );
        } else {
            run_attn_res_rmsnorm(
                cmd,
                &AttnResNormArgs {
                    blocks: &raw const (*w).blk,
                    blk_off: 0,
                    partial: &raw const (*w).residual,
                    part_off: 0,
                    queries: &raw const (*pl).mlp_query,
                    q_off: 0,
                    w: [&raw const (*pl).mlp_norm, ptr::null(), ptr::null()],
                    out: [&raw const (*w).q_in, ptr::null(), ptr::null()],
                    rows: ctx.rows,
                    block_stride: (*w).cap_rows,
                    nblocks: *nblocks,
                    nqueries: 1,
                },
            );
        }

        let route_ids_off = if ctx.is_prefill != 0 {
            0
        } else {
            (ctx.visit as usize) * (ctx.rows as usize) * (INK2_TOPK as usize) * size_of::<u32>()
        };
        run_bf16_linear(
            cmd,
            &raw const (*pl).router_w.w,
            &raw const (*w).q_in,
            &raw const (*w).route_logits,
            LinShape {
                m: ctx.rows,
                n: (*pl).router_w.n,
                k: (*pl).router_w.k,
                ldy: (*pl).router_w.n,
                round: 0,
                is_prefill: ctx.is_prefill,
            },
        );
        let rp = RouteParam {
            rows: ctx.rows as u32,
            experts: INK2_EXPERTS as u32,
            topk: INK2_TOPK as u32,
            scale: ROUTE_SCALE,
        };
        let mut fast_gen = 0u64;
        let fast_m1 = ctx.is_prefill == 0
            && ctx.rows == 1
            && ctx.batched == 0
            && expert_store_layer_is_reachable((*g).experts_store, l, &raw mut fast_gen) != 0;
        if fast_m1 {
            hold_layer_if_needed(l);
            refresh_layer_table(l, fast_gen);
            gpu_select_kernel(cmd, (*g).kernels.route_topk_m1);
            gpu_bind_buffer(cmd, 0, &raw const (*w).route_logits, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*pl).router_bias, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*w).route_ids, route_ids_off);
            gpu_bind_buffer(cmd, 3, &raw const (*w).route_w, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*w).ptok, 0);
            gpu_bind_buffer(cmd, 5, &raw const (*w).pw, 0);
            gpu_bind_buffer(cmd, 6, &raw const (*w).tp, 0);
            gpu_bind_buffer(cmd, 7, &raw const (*w).tiles, 0);
            copy_param(cmd, 8, &rp);
            gpu_run_kernel(cmd, 1, 1, 1, ROUTE_THREADS, 1, 1);
            encode_moe_m1_fused(
                cmd,
                pl,
                &raw const (*g).layer_table[l as usize],
                ctx.state,
                ctx.visit,
                ctx.pos0,
                route_ids_off,
            );
            fast_visits[ctx.visit as usize] = 1;
            return;
        }

        gpu_select_kernel(cmd, (*g).kernels.route_topk);
        gpu_bind_buffer(cmd, 0, &raw const (*w).route_logits, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*pl).router_bias, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*w).route_ids, route_ids_off);
        gpu_bind_buffer(cmd, 3, &raw const (*w).route_w, 0);
        copy_param(cmd, 4, &rp);
        gpu_run_kernel(cmd, ctx.rows as u32, 1, 1, ROUTE_THREADS, 1, 1);

        if ctx.is_prefill != 0 {
            let decoder_waiting = !ctx.wait.is_null()
                && (*ctx.wait)
                    .ready
                    .is_some_and(|pred| pred((*ctx.wait).context) == 0);
            let mut generation = 0u64;
            if !decoder_waiting
                && expert_store_layer_is_reachable((*g).experts_store, l, &raw mut generation) != 0
            {
                encode_visit_moe_resident(
                    cmd,
                    ctx,
                    (*g).kernels.moe_group_prefill,
                    route_ids_off,
                    generation,
                    fast_visits,
                );
            } else {
                run_visit_moe_streaming_prefill(cmd, ctx, decoder_waiting, fast_visits);
            }
        } else {
            let mut generation = 0u64;
            if expert_store_layer_is_reachable((*g).experts_store, l, &raw mut generation) != 0 {
                encode_visit_moe_resident(
                    cmd,
                    ctx,
                    (*g).kernels.moe_group_indirect,
                    route_ids_off,
                    generation,
                    fast_visits,
                );
            } else {
                run_visit_moe_streaming_decode(cmd, ctx, fast_visits);
            }
        }

        let w_post = &raw const (*pass_local()).work;
        if ctx.batched != 0 {
            let sp = SconvParam {
                rows: ctx.rows as u32,
                dim: INK2_DIM as u32,
                ring_rows: INK2_SCONV_RING as u32,
                pos0: ctx.pos0 as u32,
                round: 1,
            };
            let tgt_off = ((ctx.visit as usize) * (SCONV_RINGS_PER_LAYER as usize)
                + (SCONV_KIND_MLP as usize))
                * (INK2_MAX_BATCH_ROWS as usize)
                * size_of::<SconvTarget>();
            gpu_select_kernel(cmd, (*g).kernels.moe_combine_sconv_add_batched);
            gpu_bind_buffer(cmd, 0, &raw const (*w_post).y_pair, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*w_post).tp, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*w_post).sconv_tgt, tgt_off);
            gpu_bind_buffer(cmd, 3, &raw const (*pl).mlp_sconv_w, 0);
            gpu_bind_buffer(cmd, 4, &raw const (*w_post).residual, 0);
            gpu_bind_buffer(cmd, 5, &raw const (*w_post).cur, 0);
            copy_param(cmd, 6, &sp);
            gpu_run_kernel(
                cmd,
                (INK2_DIM as u32).div_ceil(SCONV_THREADS),
                ctx.rows as u32,
                1,
                SCONV_THREADS,
                1,
                1,
            );
        } else {
            run_sconv_static_add(
                cmd,
                &SconvAddArgs {
                    x: &raw const (*w_post).cur2,
                    w: &raw const (*pl).mlp_sconv_w,
                    residual: &raw const (*w_post).residual,
                    out: &raw const (*w_post).cur,
                    state: ctx.state,
                    visit: ctx.visit,
                    rows: ctx.rows,
                    pos0: ctx.pos0,
                },
            );
        }
    }
}

/// Returns the encoded BF16 feature row for prompt position `pos` inside an image span.
unsafe fn find_media_row(pos: c_int) -> *const u16 {
    // SAFETY: `prefill_media` stays alive across the owning prefill call.
    unsafe {
        let pl = pass_local();
        for i in 0..(*pl).prefill_media_count as usize {
            let im = (*pl).prefill_media.add(i);
            let j = pos - (*im).start;
            if j < 0 || j >= (*im).ntokens {
                continue;
            }
            if (*im).rows.is_null() {
                die_msg(&format!(
                    "image at position {} was not encoded",
                    (*im).start
                ));
            }
            return (*im).rows.add((j as usize) * (INK2_DIM as usize));
        }
    }
    die_msg(&format!(
        "position {pos}: negative media token outside registered images"
    ));
}

/// Unpacks encoded BF16 image feature rows into `work.cur` for negative placeholder
/// tokens in `[pos0, pos0 + rows)`. `ink2_embed_norm` skips `id < 0`.
unsafe fn inject_media_rows(tokens: *const c_int, pos0: c_int, rows: c_int) {
    // SAFETY: Caller sized `work.cur` for at least `rows` rows.
    unsafe {
        let cur = (*pass_local()).work.cur.ptr.cast::<f32>();
        let dim = INK2_DIM as usize;
        for r in 0..rows as usize {
            if *tokens.add(r) >= 0 {
                continue;
            }
            let src = find_media_row(pos0 + r as c_int);
            let dst = cur.add(r * dim);
            for d in 0..dim {
                *dst.add(d) = f32::from_bits(u32::from(*src.add(d)) << BF16_SHIFT);
            }
        }
    }
}

/// Builds a [`VisitCtx`] for logical visit `v` inside [`run_forward`].
unsafe fn make_visit_ctx(args: &ForwardArgs, v: c_int, pos0: c_int, max_pos: c_int) -> VisitCtx {
    // SAFETY: `v` lies in `0..INK2_TOTAL_LAYERS` and `args.states` has at least 1 entry.
    unsafe {
        let g = global();
        let vis = (*g).schedule[v as usize];
        VisitCtx {
            visit: v,
            vis,
            pl: &raw const (*g).layers[vis.phys as usize],
            rows: args.rows,
            pos0,
            max_pos,
            state: *args.states,
            batched: args.batched,
            is_prefill: args.is_prefill,
            skip_global: args.skip_global,
            wait: args.wait,
        }
    }
}

/// Runs visits `0..args.stop_visit` of the 48-visit Inkling-2-Mini forward pass.
/// Returns `true` on completion, or `false` if shutdown interrupted a prefill pass.
pub(super) unsafe fn run_forward(args: &ForwardArgs) -> bool {
    // SAFETY: Coordinates GPU submission and pass-local scratch exclusively via raw pointers.
    unsafe {
        let g = global();
        let rows = args.rows;
        let need_logits = match args.logits_mode {
            LOGITS_ALL => rows,
            LOGITS_LAST => 1,
            _ => 0,
        };
        ensure_work(rows, need_logits);
        let w = &raw const (*pass_local()).work;
        ptr::copy_nonoverlapping(args.tokens, (*w).ids.ptr.cast::<c_int>(), rows as usize);

        let pos0 = *args.pos;
        let mut max_pos = pos0;
        if args.batched != 0 {
            for r in 0..rows as usize {
                let pr = *args.pos.add(r);
                state_prepare_write(*args.states.add(r), pr, 1);
                if pr > max_pos {
                    max_pos = pr;
                }
            }
            let st = (*w).sconv_tgt.ptr.cast::<SconvTarget>();
            let kt = (*w).kv_tgt.ptr.cast::<KvTarget>();
            let batch_cap = INK2_MAX_BATCH_ROWS as usize;
            for v in 0..INK2_TOTAL_LAYERS as usize {
                let vis = (*g).schedule[v];
                let base_idx = v * (SCONV_RINGS_PER_LAYER as usize) * batch_cap;
                for r in 0..rows as usize {
                    let sr = *args.states.add(r);
                    let pr = *args.pos.add(r) as u32;
                    let conv_base = (*sr).conv_ring.address
                        + u64::from((*sr).conv_ring.off)
                        + (v * CONV_LAYER_BYTES) as u64;
                    *st.add(base_idx + r) = SconvTarget {
                        ring: conv_base + CONV_K_OFF as u64,
                        pos: pr,
                        pad: 0,
                    };
                    *st.add(base_idx + batch_cap + r) = SconvTarget {
                        ring: conv_base + CONV_V_OFF as u64,
                        pos: pr,
                        pad: 0,
                    };
                    *st.add(base_idx + 2 * batch_cap + r) = SconvTarget {
                        ring: conv_base + CONV_ATTN_OFF as u64,
                        pos: pr,
                        pad: 0,
                    };
                    *st.add(base_idx + (SCONV_KIND_MLP as usize) * batch_cap + r) = SconvTarget {
                        ring: conv_base + CONV_MLP_OFF as u64,
                        pos: pr,
                        pad: 0,
                    };
                    if vis.is_global != 0 {
                        let ga = (*sr).global_kv.gpu_addrs.address
                            + u64::from((*sr).global_kv.gpu_addrs.off);
                        *kt.add(v * batch_cap + r) = KvTarget {
                            k: ga,
                            v: ga,
                            pos: pr,
                            ring_rows: 0,
                        };
                    } else {
                        let sb = (*sr).slide_kv.address + u64::from((*sr).slide_kv.off);
                        *kt.add(v * batch_cap + r) = KvTarget {
                            k: sb + slide_ring_off(vis.slide_slot, 0) as u64,
                            v: sb + slide_ring_off(vis.slide_slot, 1) as u64,
                            pos: pr,
                            ring_rows: INK2_SLIDE_RING as u32,
                        };
                    }
                }
            }
        } else {
            if args.skip_global == 0 {
                state_prepare_write(*args.states, pos0, rows);
            }
            max_pos = pos0 + rows - 1;
            inject_media_rows(args.tokens, pos0, rows);
        }

        if args.is_prefill != 0 && rows >= PREFILL_BULK_ROWS {
            expert_store_set_prompt_layer((*g).experts_store, 0);
            prefetch_all_layer_experts(0);
        }

        let row_floats = ((rows as usize) * (INK2_DIM as usize)) as u32;
        let stride_bytes = ((*w).cap_rows as usize) * (INK2_DIM as usize) * size_of::<f32>();
        let mut fast_visits = [0u8; INK2_TOTAL_LAYERS as usize];
        let mut stopped = false;
        let max_visit = args.stop_visit;
        let full_pass = max_visit == INK2_TOTAL_LAYERS;
        let gpu = (*g).gpu;
        let mut cmd = gpu_begin(gpu);

        let ep = NormParam {
            dim: INK2_DIM as u32,
            round: 1,
            eps: RMS_EPS,
        };
        gpu_select_kernel(&raw mut cmd, (*g).kernels.embed_norm);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*g).embed_w, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*w).ids, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*g).embed_norm, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*w).cur, 0);
        copy_param(&raw mut cmd, 4, &ep);
        gpu_run_kernel(&raw mut cmd, rows as u32, 1, 1, ROW_THREADS, 1, 1);

        let mut nblocks: c_int = 0;
        let pre_end = max_visit.min(INK2_CORE_START);
        for v in 0..pre_end {
            if args.is_prefill != 0 && is_shutdown_requested() {
                stopped = true;
                break;
            }
            if args.is_prefill != 0 {
                (*g).prefill_layer_now = v + 1;
            }
            if full_pass && v == INK2_MTP_TAP_0 {
                let wp = &raw const (*pass_local()).work;
                inkling2_mtp_capture_tap(
                    &raw mut cmd,
                    &raw const (*wp).cur,
                    &raw const (*wp).mtp,
                    0,
                    rows,
                );
            }
            let ctx = make_visit_ctx(args, v, pos0, max_pos);
            run_visit(&raw mut cmd, &ctx, &mut nblocks, &mut fast_visits);
            if v == EARLY_COMMIT_VISIT {
                model_commit(&raw mut cmd);
                cmd = gpu_begin(gpu);
            }
        }

        let pre_loop_blocks = nblocks;
        if !stopped && max_visit > INK2_CORE_START {
            let wp = &raw const (*pass_local()).work;
            run_copy(
                &raw mut cmd,
                &raw const (*wp).cur,
                0,
                &raw const (*wp).pre_loop_cur,
                0,
                row_floats,
            );
        }

        let mut visit = INK2_CORE_START;
        for pass in 0..INK2_LOOP_PASSES {
            if stopped || visit >= max_visit {
                break;
            }
            if pass > 0 {
                let wp = &raw const (*pass_local()).work;
                gpu_select_kernel(&raw mut cmd, (*g).kernels.loop_reset_copy);
                gpu_bind_buffer(
                    &raw mut cmd,
                    0,
                    &raw const (*wp).blk,
                    ((pre_loop_blocks + 1) as usize) * stride_bytes,
                );
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*wp).prev_blk, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const (*wp).cur, 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const (*wp).prev_cur, 0);
                gpu_bind_buffer(&raw mut cmd, 4, &raw const (*wp).pre_loop_cur, 0);
                copy_param(&raw mut cmd, 5, &row_floats);
                gpu_run_kernel(
                    &raw mut cmd,
                    row_floats.div_ceil(ELEM_THREADS),
                    1,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
                nblocks = pre_loop_blocks;
            }
            for _ in 0..INK2_CORE_LAYERS {
                if visit >= max_visit {
                    break;
                }
                if args.is_prefill != 0 && is_shutdown_requested() {
                    stopped = true;
                    break;
                }
                if args.is_prefill != 0 {
                    (*g).prefill_layer_now = visit + 1;
                }
                if full_pass && visit == INK2_MTP_TAP_1 {
                    let wp = &raw const (*pass_local()).work;
                    inkling2_mtp_capture_tap(
                        &raw mut cmd,
                        &raw const (*wp).cur,
                        &raw const (*wp).mtp,
                        1,
                        rows,
                    );
                }
                if full_pass && visit == INK2_MTP_TAP_2 {
                    let wp = &raw const (*pass_local()).work;
                    inkling2_mtp_capture_tap(
                        &raw mut cmd,
                        &raw const (*wp).cur,
                        &raw const (*wp).mtp,
                        2,
                        rows,
                    );
                }
                let ctx = make_visit_ctx(args, visit, pos0, max_pos);
                run_visit(&raw mut cmd, &ctx, &mut nblocks, &mut fast_visits);
                visit += 1;
            }
        }

        while visit < max_visit && !stopped {
            if args.is_prefill != 0 && is_shutdown_requested() {
                stopped = true;
                break;
            }
            if args.is_prefill != 0 {
                (*g).prefill_layer_now = visit + 1;
            }
            let ctx = make_visit_ctx(args, visit, pos0, max_pos);
            run_visit(&raw mut cmd, &ctx, &mut nblocks, &mut fast_visits);
            visit += 1;
        }

        let mtp_on = inkling2_mtp_active_drafts() > 0;
        if !stopped && full_pass && (args.logits_mode > LOGITS_NONE || mtp_on) {
            let wp = &raw mut (*pass_local()).work;
            if mtp_on {
                run_attn_res_rmsnorm(
                    &raw mut cmd,
                    &AttnResNormArgs {
                        blocks: &raw const (*wp).blk,
                        blk_off: 0,
                        partial: &raw const (*wp).cur,
                        part_off: 0,
                        queries: &raw const (*g).output_query,
                        q_off: 0,
                        w: [&raw const (*g).final_norm, ptr::null(), ptr::null()],
                        out: [&raw const (*wp).q_in, ptr::null(), ptr::null()],
                        rows,
                        block_stride: (*wp).cap_rows,
                        nblocks,
                        nqueries: 1,
                    },
                );
                inkling2_mtp_capture_tap(
                    &raw mut cmd,
                    &raw const (*wp).q_in,
                    &raw const (*wp).mtp,
                    MTP_TAP_FINAL_IDX,
                    rows,
                );
                let mut mtp_states = [ptr::null_mut(); INK2_MAX_BATCH_ROWS as usize];
                let mcount = if args.batched != 0 { rows as usize } else { 1 };
                for (r, slot) in mtp_states.iter_mut().take(mcount).enumerate() {
                    *slot = &raw mut (**args.states.add(r)).mtp;
                }
                inkling2_mtp_inject(
                    &raw mut cmd,
                    &raw mut (*wp).mtp,
                    mtp_states.as_ptr(),
                    args.pos,
                    rows,
                    args.batched,
                    args.is_prefill,
                    args.rem_after,
                    args.skip_global,
                );
                if args.logits_mode == LOGITS_LAST {
                    let last_off = ((rows - 1) as usize) * (INK2_DIM as usize) * size_of::<f32>();
                    run_unembed_softcap(
                        &raw mut cmd,
                        &raw const (*wp).q_in,
                        last_off,
                        &raw const (*wp).logits,
                        1,
                        0,
                    );
                } else if args.logits_mode == LOGITS_ALL {
                    run_unembed_softcap(
                        &raw mut cmd,
                        &raw const (*wp).q_in,
                        0,
                        &raw const (*wp).logits,
                        rows,
                        args.is_prefill,
                    );
                }
            } else if args.logits_mode == LOGITS_LAST {
                let last_off = ((rows - 1) as usize) * (INK2_DIM as usize) * size_of::<f32>();
                run_attn_res_rmsnorm(
                    &raw mut cmd,
                    &AttnResNormArgs {
                        blocks: &raw const (*wp).blk,
                        blk_off: last_off,
                        partial: &raw const (*wp).cur,
                        part_off: last_off,
                        queries: &raw const (*g).output_query,
                        q_off: 0,
                        w: [&raw const (*g).final_norm, ptr::null(), ptr::null()],
                        out: [&raw const (*wp).q_in, ptr::null(), ptr::null()],
                        rows: 1,
                        block_stride: (*wp).cap_rows,
                        nblocks,
                        nqueries: 1,
                    },
                );
                run_unembed_softcap(
                    &raw mut cmd,
                    &raw const (*wp).q_in,
                    0,
                    &raw const (*wp).logits,
                    1,
                    0,
                );
            } else {
                run_attn_res_rmsnorm(
                    &raw mut cmd,
                    &AttnResNormArgs {
                        blocks: &raw const (*wp).blk,
                        blk_off: 0,
                        partial: &raw const (*wp).cur,
                        part_off: 0,
                        queries: &raw const (*g).output_query,
                        q_off: 0,
                        w: [&raw const (*g).final_norm, ptr::null(), ptr::null()],
                        out: [&raw const (*wp).q_in, ptr::null(), ptr::null()],
                        rows,
                        block_stride: (*wp).cap_rows,
                        nblocks,
                        nqueries: 1,
                    },
                );
                run_unembed_softcap(
                    &raw mut cmd,
                    &raw const (*wp).q_in,
                    0,
                    &raw const (*wp).logits,
                    rows,
                    args.is_prefill,
                );
            }
        }

        if args.is_prefill != 0 {
            expert_store_set_prompt_layer((*g).experts_store, -1);
        }
        model_commit(&raw mut cmd);
        model_sync();
        if args.is_prefill != 0 {
            flush_fast_prefill_visits(&mut fast_visits);
        } else {
            flush_fast_visits(&mut fast_visits, rows);
        }
        held_release_all();
        !stopped
    }
}

// ---- one-time initialization and ModelOps entry points ----

/// Resolves every compiled Metal compute pipeline required by Inkling-2-Mini.
unsafe fn resolve_kernels(gpu: *mut Gpu) -> Kernels {
    // SAFETY: Every name is a static NUL-terminated kernel symbol in the Metal library.
    unsafe {
        let find = |name: &'static CStr| gpu_find_kernel(gpu, name.as_ptr());
        Kernels {
            mv_bf16: find(c"mv_bf16"),
            mv_bf16_2: find(c"mv_bf16_2"),
            mvm_bf16: find(c"mvm_bf16"),
            mvm_bf16_2: find(c"mvm_bf16_2"),
            mm_bf16: find(c"mm_bf16"),
            mm_bf16_narrow: find(c"ink2_mm_bf16_narrow"),
            qgrs_mv: find(c"ink2_qgrs_mv"),
            qgrs_mvm: find(c"ink2_qgrs_mvm"),
            qgrs_mm: find(c"ink2_qgrs_mm"),
            kv_dual_mvm: find(c"ink2_kv_dual_mvm"),
            kv_dyn_mvm: find(c"ink2_kv_dyn_mvm"),
            kv_dyn_mm: find(c"ink2_kv_dyn_mm"),
            embed_norm: find(c"ink2_embed_norm"),
            rmsnorm: find(c"ink2_rmsnorm"),
            rmsnorm_3: find(c"ink2_rmsnorm_3"),
            attn_res: find(c"ink2_attn_res"),
            attn_res_rmsnorm: find(c"ink2_attn_res_rmsnorm"),
            msg_cat_norm: find(c"ink2_msg_cat_norm"),
            msg_cat_norm_3: find(c"ink2_msg_cat_norm_3"),
            msg_down_3: find(c"ink2_msg_down_3"),
            msg_down_3_mm: find(c"ink2_msg_down_3_mm"),
            msg_gate_apply: find(c"ink2_msg_gate_apply"),
            msg_gate_apply_3: find(c"ink2_msg_gate_apply_3"),
            msg_gate_apply_mm: find(c"ink2_msg_gate_apply_mm"),
            msg_gate_apply_3_mm: find(c"ink2_msg_gate_apply_3_mm"),
            sconv_static: find(c"ink2_sconv_static"),
            sconv_static_batched: find(c"ink2_sconv_static_batched"),
            sconv_static_post: find(c"ink2_sconv_static_post"),
            sconv_static_post_batched: find(c"ink2_sconv_static_post_batched"),
            sconv_static_add: find(c"ink2_sconv_static_add"),
            sconv_dynamic: find(c"ink2_sconv_dynamic"),
            sconv_dynamic_batched: find(c"ink2_sconv_dynamic_batched"),
            sconv_ring_save: find(c"ink2_sconv_ring_save"),
            qkvr_prep: find(c"ink2_qkvr_prep"),
            qkvr_prep_fp8: find(c"ink2_qkvr_prep_fp8"),
            sconv_qkvr_m1: find(c"ink2_sconv_qkvr_prep_m1"),
            sconv_qkvr_fp8_m1: find(c"ink2_sconv_qkvr_prep_fp8_m1"),
            sconv_qkvr_batched: find(c"ink2_sconv_qkvr_prep_batched"),
            sconv_qkvr_fp8_batched: find(c"ink2_sconv_qkvr_prep_fp8_batched"),
            slide_kv_stage: find(c"ink2_slide_kv_stage"),
            slide_kv_stage_fp8: find(c"ink2_slide_kv_stage_fp8"),
            qkvr_prep_slide_prefill: find(c"ink2_qkvr_prep_slide_prefill"),
            qkvr_prep_fp8_slide_prefill: find(c"ink2_qkvr_prep_fp8_slide_prefill"),
            attend_part_rel: find(c"ink2_attend_part_rel"),
            attend_part_fp8_rel: find(c"ink2_attend_part_fp8_rel"),
            attend_part_rel_multi: find(c"ink2_attend_part_rel_multi"),
            attend_part_fp8_rel_multi: find(c"ink2_attend_part_fp8_rel_multi"),
            attend_combine: find(c"ink2_attend_combine"),
            attend_prefill_rel: find(c"ink2_attend_prefill_rel"),
            fp8_dequant_kv: find(c"ink2_fp8_dequant_kv"),
            attend_prefill_slab_rel: find(c"ink2_attend_prefill_slab_rel"),
            route_topk: find(c"ink2_route_topk"),
            route_topk_m1: find(c"ink2_route_topk_m1"),
            moe_group_indirect: find(c"ink2_moe_group_indirect"),
            moe_group_prefill: find(c"ink2_moe_group_prefill"),
            moe_gather_f16: find(c"ink2_moe_gather_f16"),
            nv_up_m1: find(c"ink2_moe_nvfp4_up_m1"),
            nv_up_mv: find(c"ink2_moe_nvfp4_up_mv"),
            nv_dn_mv: find(c"ink2_moe_nvfp4_down_mv"),
            nv_dn_comb_m1: find(c"ink2_moe_nvfp4_down_combine_m1"),
            nv_up_mm_f16: find(c"ink2_moe_nvfp4_up_mm_f16"),
            nv_dn_mm_f16: find(c"ink2_moe_nvfp4_down_mm_f16"),
            mx_up_m1: find(c"ink2_moe_mxfp8_up_m1"),
            mx_up_mv: find(c"ink2_moe_mxfp8_up_mv"),
            mx_dn_mv: find(c"ink2_moe_mxfp8_down_mv"),
            mx_dn_comb_m1: find(c"ink2_moe_mxfp8_down_combine_m1"),
            mx_up_mm_f16: find(c"ink2_moe_mxfp8_up_mm_f16"),
            mx_dn_mm_f16: find(c"ink2_moe_mxfp8_down_mm_f16"),
            moe_combine: find(c"ink2_moe_combine"),
            moe_combine_sconv_add_batched: find(c"ink2_moe_combine_sconv_add_batched"),
            copy: find(c"ink2_copy"),
            loop_reset_copy: find(c"ink2_loop_reset_copy"),
            unembed_softcap_m1: find(c"ink2_unembed_softcap_m1"),
            unembed_softcap: find(c"ink2_unembed_softcap"),
            logit_softcap: find(c"ink2_logit_softcap"),
        }
    }
}

/// Records active options and performs one-time checkpoint, kernel, weight-group,
/// MTP, vision, and unstarted expert-store registration.
pub(super) unsafe fn init_once(
    model_gpu: *mut Gpu,
    work_mem: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) {
    // SAFETY: Called on the engine thread with valid GPU, slot, path, and options.
    unsafe {
        let g = global();
        (*g).opt = *o;
        if (*g).opt.ctx <= 0 {
            (*g).opt.ctx = DEFAULT_CTX;
        }
        if !(*g).checkpoint.is_null() {
            return;
        }
        (*g).gpu = model_gpu;
        (*g).work_slot = work_mem;
        memory_slot_init(
            &raw mut (*g).state_slot,
            (*work_mem).account,
            MemoryKind::State,
            ptr::null_mut(),
            c"Inkling-2-Mini states".as_ptr(),
            None,
            ptr::null_mut(),
        );
        (*g).state_slot.automatic = 1;
        ptr::write(&raw mut pass_before_yield, Some(before_yield));
        check_config(dir);
        inkling2_build_schedule((*g).schedule.as_mut_ptr());
        (*g).kernels = resolve_kernels(model_gpu);

        (*g).checkpoint = tensor_index_open(dir);
        (*g).text_weights = weight_group_new(
            model_gpu,
            (*work_mem).account,
            c"Inkling-2-Mini weights".as_ptr(),
        );
        register_text_weights();
        register_expert_spans();
        inkling2_mtp_init(
            model_gpu,
            (*g).text_weights,
            dir,
            (*g).opt.draft,
            (*g).opt.family.inkling2.fp8_kv,
        );
        inkling2_vision_init(model_gpu, work_mem, (*g).checkpoint, (*g).text_weights);

        let layout = ExpertLayout {
            layers: INK2_PHYS_LAYERS,
            scored_layers: INK2_PHYS_LAYERS,
            experts: INK2_EXPERTS,
            chosen: INK2_TOPK,
            stage_experts: 0,
            parts: EXPERT_PARTS as c_int,
            span: &raw const (*g).expert_spans[0][0][0],
            spans: (*g).expert_span_counts.as_ptr(),
            extra: 0,
            transform: None,
            context: ptr::null_mut(),
        };
        (*g).experts_store = expert_store_new(model_gpu, &raw const layout);
        expert_store_set_backbone((*g).experts_store, weight_group_slot((*g).text_weights));
    }
}

/// Loads the Inkling-2-Mini dense backbone on `model_gpu` and starts its
/// SSD-backed expert store, preloading all routed experts when memory fits.
unsafe extern "C" fn ink2_load(
    model_gpu: *mut Gpu,
    work_mem: *mut MemorySlot,
    dir: *const c_char,
    o: *const Options,
) -> c_int {
    // SAFETY: Caller passes valid live GPU, workspace slot, path, and options.
    unsafe {
        init_once(model_gpu, work_mem, dir, o);
        let g = global();
        let slot = weight_group_slot((*g).text_weights);
        memory_pin(slot, 1);
        expert_store_set_request_running((*g).experts_store, 1);
        let w = &raw mut (*pass_local()).work;
        if (*w).cap_rows > INK2_MAX_VERIFY {
            model_sync();
            free_work(w);
        }
        expert_store_set_pass_rows((*g).experts_store, 1);
        let fixed = (*(*g).work_slot).payload - work_resizable_bytes();
        let minimum = weight_group_required_bytes((*g).text_weights)
            + fixed
            + estimate_work_bytes(INK2_MAX_VERIFY)
            + expert_store_minimum_bytes((*g).experts_store, INK2_PHYS_LAYERS);
        let was_loaded = weight_group_resident_bytes((*g).text_weights) > 0;
        if memory_wait_for_minimum((*slot).account, minimum) == 0
            || weight_group_load((*g).text_weights) == 0
        {
            memory_pin(slot, 0);
            expert_store_set_request_running((*g).experts_store, 0);
            return 0;
        }
        weight_group_set_resident((*g).text_weights, 1);
        gpu_commit_residency((*g).gpu);
        sync_packed_weight_views();
        if !was_loaded {
            inkling2_mtp_prepare_weights((*g).gpu, &raw const (*g).unembed_w);
        }

        if (*g).store_started == 0 {
            for l in 0..INK2_PHYS_LAYERS as usize {
                (*g).layer_table[l] = work_alloc((INK2_EXPERTS as usize) * size_of::<ExpertRef>());
                (*g).layer_table_gen[l] = u64::MAX;
            }
            expert_store_start((*g).experts_store, 0, INK2_PHYS_LAYERS);
            (*g).store_started = 1;
        }
        expert_store_preload_if_fits((*g).experts_store);
        if is_shutdown_requested() {
            memory_pin(slot, 0);
            expert_store_set_request_running((*g).experts_store, 0);
            return 0;
        }

        let load_fixed = (*(*g).work_slot).payload - work_resizable_bytes();
        (*g).required_bytes = weight_group_required_bytes((*g).text_weights)
            + load_fixed
            + estimate_work_bytes(PREFILL_CHUNK)
            + expert_store_pass_minimum_bytes((*g).experts_store, PREFILL_CHUNK, INK2_PHYS_LAYERS);
        (*g).prepare_prev_rows = 0;
        (*g).prepare_prev_payload = 0;
        1
    }
}

/// Returns the memory slot of the loaded dense text weights, or null before load.
unsafe extern "C" fn ink2_dense_weight_slot() -> *mut MemorySlot {
    // SAFETY: Reads nullable `text_weights` pointer.
    unsafe {
        let tw = (*global()).text_weights;
        if tw.is_null() {
            ptr::null_mut()
        } else {
            weight_group_slot(tw)
        }
    }
}

/// Marks whether a request is running so idle expert slots stay protected.
unsafe extern "C" fn ink2_set_request_running(running: c_int) {
    // SAFETY: No-op before `experts_store` initialization.
    unsafe {
        let store = (*global()).experts_store;
        if !store.is_null() {
            expert_store_set_request_running(store, running);
        }
    }
}

/// Returns bytes currently held by the routed expert store, or `0` before load.
unsafe extern "C" fn ink2_cache_bytes() -> u64 {
    // SAFETY: No-op returning `0` before `experts_store` initialization.
    unsafe {
        let store = (*global()).experts_store;
        if store.is_null() {
            0
        } else {
            expert_store_bytes(store)
        }
    }
}

/// Static MoE routing geometry for Inkling-2-Mini (`48` logical routed visits, `top-8`, `64` experts).
pub(super) const INK2_ROUTED_GEOMETRY: crate::bytes::RoutedGeometry =
    crate::bytes::RoutedGeometry::new(
        crate::bytes::RoutedLayers::exact::<{ INK2_TOTAL_LAYERS as usize }>(),
        crate::bytes::ActiveExpertsPerLayer::exact::<{ INK2_TOPK as usize }>(),
        crate::bytes::ExpertsPerLayer::exact::<{ INK2_EXPERTS as usize }>(),
    );

/// Writes the routed expert IDs and source codes chosen for `row` in the latest
/// decode pass across all 48 logical visits. Returns `true` on success or `false` if incomplete.
pub(super) fn ink2_read_routes(row: usize, mut out: crate::bytes::RouteRowMut<'_>) -> bool {
    // SAFETY: Engine thread reads static route telemetry after checking row bounds.
    unsafe {
        let g = global();
        if row >= ROUTE_DECODE_CAP || (*g).route_steps == 0 {
            return false;
        }
        if (*g).route_step[row]
            .iter()
            .any(|&step| step != (*g).route_steps)
        {
            return false;
        }
        out.copy_layers(&(*g).route_id[row], &(*g).route_from[row])
    }
}

/// Writes runtime counters and expert-cache statistics into `c`.
unsafe extern "C" fn ink2_read_counters(c: *mut ModelCounters) {
    // SAFETY: Safe before and after load; `c` is writable per caller contract.
    unsafe {
        let g = global();
        let dense_bytes = if (*g).text_weights.is_null() {
            0
        } else {
            weight_group_resident_bytes((*g).text_weights)
        } + inkling2_vision_resident_bytes();
        *c = ModelCounters {
            decode_rows: (*g).decode_rows_count,
            prefill_rows: (*g).prefill_rows_count,
            decode_seconds: (*g).decode_seconds_total,
            decode_gpu_seconds: (*g).decode_gpu_seconds_total,
            prefill_layer: (*g).prefill_layer_now,
            prefill_rows_now: (*g).prefill_rows_now,
            layers: INK2_TOTAL_LAYERS,
            dense_bytes,
            required_bytes: (*g).required_bytes,
            decode: (*g).decode_stats,
            prefill: (*g).prefill_stats,
            experts: INK2_PHYS_LAYERS * INK2_EXPERTS,
            ..ModelCounters::default()
        };
        (*c).set_routed_geometry(INK2_ROUTED_GEOMETRY);
        let store = (*g).experts_store;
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

/// Returns the unpadded output vocabulary size (`200058`).
unsafe extern "C" fn ink2_vocab_size() -> c_int {
    INK2_VOCAB
}

/// Returns the maximum distinct states decoded in one batched pass (`8`).
unsafe extern "C" fn ink2_max_rows() -> c_int {
    INK2_MAX_BATCH_ROWS
}

/// Returns the maximum rows verified in one speculative verify pass (`16`).
unsafe extern "C" fn ink2_max_verify() -> c_int {
    INK2_MAX_VERIFY
}

/// Returns active MTP draft proposals per pass, or `0` when MTP is disabled.
unsafe extern "C" fn ink2_drafts_per_pass() -> c_int {
    inkling2_mtp_active_drafts()
}

/// Returns how many positions a state can rewind without overwriting rolling rings.
unsafe extern "C" fn ink2_rewind_margin() -> c_int {
    INK2_REWIND_MARGIN
}

/// Returns nonzero when `token` matches the model's end-of-sequence token.
unsafe extern "C" fn ink2_is_stop_token(token: c_int) -> c_int {
    // SAFETY: Reads `eos_token` scalar (initialized to `INK2_EOS_TOKEN` pre-load).
    c_int::from(token == unsafe { (*global()).eos_token })
}

/// Returns the average rows per logical visit an exact replay at `k` recomputes.
unsafe extern "C" fn ink2_replay_rows(k: c_int) -> c_int {
    if k <= 0 {
        return 0;
    }
    let mut sched = [Ink2Visit::default(); INK2_TOTAL_LAYERS as usize];
    let mut first = [0 as c_int; INK2_TOTAL_LAYERS as usize];
    // SAFETY: Local fixed-size arrays hold exactly `INK2_TOTAL_LAYERS` elements.
    unsafe {
        inkling2_build_schedule(sched.as_mut_ptr());
        inkling2_replay_starts(
            k,
            c_int::from(inkling2_mtp_active_drafts() > 0),
            sched.as_ptr(),
            first.as_mut_ptr(),
        );
    }
    let mut rows = 0u64;
    for start in first {
        rows += (k - start) as u64;
    }
    rows.div_ceil(INK2_TOTAL_LAYERS as u64) as c_int
}

/// Returns the earliest token position an exact replay at `k` reads (visit 0).
unsafe extern "C" fn ink2_replay_start(k: c_int) -> c_int {
    if k <= 0 {
        return 0;
    }
    let mut sched = [Ink2Visit::default(); INK2_TOTAL_LAYERS as usize];
    let mut first = [0 as c_int; INK2_TOTAL_LAYERS as usize];
    // SAFETY: Local fixed-size arrays hold exactly `INK2_TOTAL_LAYERS` elements.
    unsafe {
        inkling2_build_schedule(sched.as_mut_ptr());
        inkling2_replay_starts(
            k,
            c_int::from(inkling2_mtp_active_drafts() > 0),
            sched.as_ptr(),
            first.as_mut_ptr(),
        );
    }
    first[0]
}

/// Prefills positions `from..n` of `ms` in memory-admitted chunks of up to
/// `PREFILL_CHUNK` tokens, optionally replaying rolling rings when `replay != 0`
/// and capturing a snapshot at `capture`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn ink2_prefill(
    ms: *mut ModelState,
    tokens: *const c_int,
    n: c_int,
    from: c_int,
    mut replay: c_int,
    capture: c_int,
    captured: *mut *mut ModelSnapshot,
    every: *mut c_float,
    wait: *const PassWait,
) -> *const c_float {
    // SAFETY: Caller supplies a live state, valid `tokens[..n]`, and optional output buffers.
    unsafe {
        let g = global();
        if from < 0 || n <= from || n > (*g).opt.ctx {
            die_msg(&format!(
                "invalid Inkling-2-Mini prefill range {from}..{n} (ctx {})",
                (*g).opt.ctx
            ));
        }
        if from == 0 {
            replay = 0;
        }
        let mut replay_first = [0 as c_int; INK2_TOTAL_LAYERS as usize];
        let mut start = from;
        if replay != 0 {
            inkling2_replay_starts(
                from,
                c_int::from(inkling2_mtp_active_drafts() > 0),
                (*g).schedule.as_ptr(),
                replay_first.as_mut_ptr(),
            );
            start = replay_first[0];
        }
        if capture >= 0 && (capture <= start || capture >= n || captured.is_null()) {
            die_msg(&format!(
                "invalid Inkling-2-Mini capture {capture} in {start}..{n}"
            ));
        }
        if !captured.is_null() {
            *captured = ptr::null_mut();
        }

        let mut s = ms.cast::<Ink2State>();
        if replay != 0 {
            model_sync();
            ptr::write_bytes((*s).slide_kv.ptr, 0, slide_kv_bytes());
            ptr::write_bytes((*s).conv_ring.ptr, 0, CONV_TOTAL_BYTES);
            if inkling2_mtp_active_drafts() != 0 {
                ptr::write_bytes((*s).mtp.slide_kv.ptr, 0, inkling2_mtp_slide_kv_bytes());
                ptr::write_bytes((*s).mtp.frnn.ptr, 0, INK2_MTP_FRNN_BYTES);
            }
        }
        (*g).prefill_rows_now = (n - from)
            + if replay != 0 {
                ink2_replay_rows(from)
            } else {
                0
            };
        let c0 = *expert_stats();
        let mut stopped = false;
        let mut pos = start;
        while pos < n {
            if is_shutdown_requested() {
                stopped = true;
                break;
            }
            let in_replay = pos < from;
            let mut rem = if in_replay { from - pos } else { n - pos };
            if capture > pos && pos + rem > capture {
                rem = capture - pos;
            }
            let chunk = prepare_rows(rem, true);
            if chunk == 0 {
                stopped = true;
                break;
            }
            let mut max_visit = INK2_TOTAL_LAYERS;
            if in_replay {
                max_visit = 0;
                while max_visit < INK2_TOTAL_LAYERS
                    && replay_first[max_visit as usize] < pos + chunk
                {
                    max_visit += 1;
                }
            }
            let is_last = !in_replay && pos + chunk == n;
            let logits_mode = if in_replay {
                LOGITS_NONE
            } else if !every.is_null() {
                LOGITS_ALL
            } else if is_last {
                LOGITS_LAST
            } else {
                LOGITS_NONE
            };
            let mtp_end = if capture > pos { capture } else { n };
            let mtp_rem = mtp_end - (pos + chunk);
            let ok = run_forward(&ForwardArgs {
                states: &raw mut s,
                tokens: tokens.add(pos as usize),
                pos: &raw const pos,
                rows: chunk,
                batched: 0,
                is_prefill: 1,
                logits_mode,
                rem_after: mtp_rem,
                stop_visit: max_visit,
                skip_global: c_int::from(in_replay),
                wait,
            });
            if !ok {
                stopped = true;
                break;
            }
            if !every.is_null() && !in_replay {
                let src = (*pass_local()).work.logits.ptr.cast::<f32>();
                ptr::copy_nonoverlapping(
                    src,
                    every.add(((pos - from) as usize) * (INK2_VOCAB as usize)),
                    (chunk as usize) * (INK2_VOCAB as usize),
                );
            }
            pos += chunk;
            (*g).prefill_rows_count += if in_replay {
                ((chunk as u64) * (max_visit as u64)).div_ceil(INK2_TOTAL_LAYERS as u64)
            } else {
                chunk as u64
            };
            if capture >= 0 && pos == capture && !captured.is_null() {
                *captured = ink2_snapshot_take(ms, capture, ptr::null());
            }
        }
        expert_store_age_and_resize((*g).experts_store);
        stats_add(&raw mut (*g).prefill_stats, &c0);
        (*g).prefill_layer_now = 0;
        (*g).prefill_rows_now = 0;
        if stopped {
            if !captured.is_null() && !(*captured).is_null() {
                ink2_snapshot_free(*captured);
                *captured = ptr::null_mut();
            }
            return ptr::null();
        }
        if !every.is_null() {
            every.add(((n - from - 1) as usize) * (INK2_VOCAB as usize))
        } else {
            (*pass_local()).work.logits.ptr.cast::<c_float>()
        }
    }
}

/// Decodes one token for each of `m` distinct states, returning null on refusal.
pub(super) unsafe extern "C" fn ink2_decode_rows(
    states: *const *mut ModelState,
    tokens: *const c_int,
    pos: *const c_int,
    m: c_int,
) -> *const c_float {
    if !(1..=INK2_MAX_BATCH_ROWS).contains(&m) {
        die_msg(&format!("invalid Inkling-2-Mini decode batch size {m}"));
    }
    // SAFETY: Caller supplies `m` live states, token IDs, and sequence positions.
    unsafe {
        if prepare_rows(m, false) == 0 {
            return ptr::null();
        }
        let g = global();
        let c0 = *expert_stats();
        let t0 = monotonic_seconds();
        let g0 = gpu_times((*g).gpu);
        (*g).route_steps += 1;
        let mut s_arr = [ptr::null_mut(); INK2_MAX_BATCH_ROWS as usize];
        for (i, slot) in s_arr.iter_mut().take(m as usize).enumerate() {
            *slot = (*states.add(i)).cast::<Ink2State>();
        }
        let batched = c_int::from(m > 1);
        run_forward(&ForwardArgs {
            states: s_arr.as_ptr(),
            tokens,
            pos,
            rows: m,
            batched,
            is_prefill: 0,
            logits_mode: if m == 1 { LOGITS_LAST } else { LOGITS_ALL },
            rem_after: 0,
            stop_visit: INK2_TOTAL_LAYERS,
            skip_global: 0,
            wait: ptr::null(),
        });
        expert_store_age_and_resize((*g).experts_store);
        stats_add(&raw mut (*g).decode_stats, &c0);
        let g1 = gpu_times((*g).gpu);
        (*g).decode_rows_count += m as u64;
        (*g).decode_seconds_total += monotonic_seconds() - t0;
        (*g).decode_gpu_seconds_total += g1.busy_seconds - g0.busy_seconds;
        (*pass_local()).work.logits.ptr.cast::<c_float>()
    }
}

/// Proposes `n` draft token IDs after `token` at `pos` via the MTP DSpark head.
pub(super) unsafe extern "C" fn ink2_propose_drafts(
    ms: *mut ModelState,
    token: c_int,
    pos: c_int,
    drafts: *mut c_int,
    n: c_int,
    _sampler: *mut Sampler,
) -> *const c_double {
    let s = ms.cast::<Ink2State>();
    // SAFETY: Caller supplies a live state and writable `drafts[..n]`.
    unsafe {
        let g = global();
        let pl = pass_local();
        inkling2_mtp_propose(
            (*g).gpu,
            (*g).work_slot,
            &raw mut (*pl).work.mtp,
            &raw const (*s).mtp,
            &raw const (*g).embed_w,
            &raw const (*g).embed_norm,
            &raw const (*g).unembed_w,
            token,
            pos,
            drafts,
            n,
            &raw mut (*pl).last_committed,
            model_sync,
        );
    }
    ptr::null()
}

/// Verifies `m` contiguous candidate tokens starting at `pos` on state `ms`.
pub(super) unsafe extern "C" fn ink2_verify(
    ms: *mut ModelState,
    tokens: *const c_int,
    m: c_int,
    pos: c_int,
) -> *const c_float {
    if !(1..=INK2_MAX_VERIFY).contains(&m) {
        die_msg(&format!("invalid Inkling-2-Mini verify length {m}"));
    }
    // SAFETY: Caller supplies a live state and `tokens[..m]`.
    unsafe {
        if prepare_rows(m, false) == 0 {
            return ptr::null();
        }
        let g = global();
        let c0 = *expert_stats();
        let t0 = monotonic_seconds();
        let g0 = gpu_times((*g).gpu);
        (*g).route_steps += 1;
        let mut s = ms.cast::<Ink2State>();
        run_forward(&ForwardArgs {
            states: &raw mut s,
            tokens,
            pos: &raw const pos,
            rows: m,
            batched: 0,
            is_prefill: 0,
            logits_mode: LOGITS_ALL,
            rem_after: 0,
            stop_visit: INK2_TOTAL_LAYERS,
            skip_global: 0,
            wait: ptr::null(),
        });
        expert_store_age_and_resize((*g).experts_store);
        stats_add(&raw mut (*g).decode_stats, &c0);
        let g1 = gpu_times((*g).gpu);
        (*g).decode_rows_count += m as u64;
        (*g).decode_seconds_total += monotonic_seconds() - t0;
        (*g).decode_gpu_seconds_total += g1.busy_seconds - g0.busy_seconds;
        (*pass_local()).work.logits.ptr.cast::<c_float>()
    }
}

/// Accepts the first `n` verified tokens; rejected ring slots are overwritten
/// on subsequent writes and need no rollback.
pub(super) unsafe extern "C" fn ink2_accept(
    _ms: *mut ModelState,
    _tokens: *const c_int,
    _n: c_int,
    _pos: c_int,
) {
}

/// Resizes the routed expert cache while idle and returns the remaining slot count.
unsafe extern "C" fn ink2_run_idle_work() -> c_int {
    // SAFETY: Returns `0` safely before `experts_store` initialization.
    unsafe {
        let store = (*global()).experts_store;
        if store.is_null() {
            return 0;
        }
        expert_store_resize_when_idle(store);
        expert_store_slot_count(store)
    }
}

/// Informs the expert store how many other passes currently hold GPU work.
unsafe extern "C" fn ink2_set_other_passes(passes: c_int) {
    // SAFETY: No-op safely before `experts_store` initialization.
    unsafe {
        let store = (*global()).experts_store;
        if !store.is_null() {
            expert_store_set_other_passes(store, passes);
        }
    }
}

/// Formats one CLI user turn matching `chat_template.jinja`.
unsafe extern "C" fn ink2_render_chat_turn(
    text: *mut c_char,
    cap: usize,
    prompt: *const c_char,
    media_count: c_int,
    think: c_int,
) {
    if cap == 0 || text.is_null() {
        return;
    }
    let effort = if think <= 0 {
        "0".to_owned()
    } else {
        let clamped = think.min(MAX_THINK_PERCENT);
        if clamped % THINK_TEN_MOD == 0 {
            format!("0.{}", clamped / THINK_TEN_MOD)
        } else {
            format!("0.{clamped:02}")
        }
    };
    let mut out = Vec::new();
    out.extend_from_slice(b"<|message_system|><|content_text|>Thinking effort level: ");
    out.extend_from_slice(effort.as_bytes());
    out.extend_from_slice(b"<|end_message|>");
    let images = media_count.clamp(0, MAX_CHAT_IMAGES);
    for _ in 0..images {
        out.extend_from_slice(b"<|message_user|><|content_image|><|unused_200054|><|end_message|>");
    }
    out.extend_from_slice(b"<|message_user|><|content_text|>");
    if !prompt.is_null() {
        // SAFETY: `prompt` is a valid NUL-terminated C string.
        out.extend_from_slice(unsafe { CStr::from_ptr(prompt) }.to_bytes());
    }
    out.extend_from_slice(b"<|end_message|>");
    let copy_len = out.len().min(cap - 1);
    // SAFETY: `text` holds at least `cap` writable bytes.
    unsafe {
        let dst = text.cast::<u8>();
        ptr::copy_nonoverlapping(out.as_ptr(), dst, copy_len);
        *dst.add(copy_len) = 0;
    }
}

/// Records the encoded media items whose spans appear in subsequent prefills.
unsafe extern "C" fn ink2_set_prefill_media(im: *const Media, n: c_int) {
    // SAFETY: Updates pass-local pointers swapped across cooperative passes.
    unsafe {
        let pl = pass_local();
        (*pl).prefill_media = im;
        (*pl).prefill_media_count = n;
    }
}

/// Creates a cooperative pass swapping this module's pass-local variables and
/// any attached expert-store pass variables.
unsafe extern "C" fn ink2_pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    // SAFETY: Registers stable static addresses inside `PASS` and `experts_store`.
    unsafe {
        let pl = pass_local();
        let empty_var = PassVariable {
            address: ptr::null_mut(),
            bytes: 0,
        };
        let mut vars = [empty_var; OWN_PASS_VARS + EXPERT_STORE_PASS_VARIABLES];
        vars[0] = PassVariable {
            address: (&raw mut (*pl).work).cast::<c_void>(),
            bytes: size_of::<Ink2Work>(),
        };
        vars[1] = PassVariable {
            address: (&raw mut (*pl).last_committed).cast::<c_void>(),
            bytes: size_of::<u64>(),
        };
        vars[2] = PassVariable {
            address: (&raw mut (*pl).prefill_media).cast::<c_void>(),
            bytes: size_of::<*const Media>(),
        };
        vars[3] = PassVariable {
            address: (&raw mut (*pl).prefill_media_count).cast::<c_void>(),
            bytes: size_of::<c_int>(),
        };
        vars[4] = PassVariable {
            address: (&raw mut (*pl).held).cast::<c_void>(),
            bytes: size_of::<HeldExperts>(),
        };
        vars[5] = PassVariable {
            address: (&raw mut (*pl).held_layers).cast::<c_void>(),
            bytes: size_of::<u32>(),
        };
        let mut count = OWN_PASS_VARS;
        let store = (*global()).experts_store;
        if !store.is_null() {
            let mut es_vars = [EsPassVariable {
                address: ptr::null_mut(),
                bytes: 0,
            }; EXPERT_STORE_PASS_VARIABLES];
            expert_store_write_pass_variables(store, es_vars.as_mut_ptr());
            for (i, ev) in es_vars.iter().enumerate() {
                vars[OWN_PASS_VARS + i] = PassVariable {
                    address: ev.address,
                    bytes: ev.bytes,
                };
            }
            count += EXPERT_STORE_PASS_VARIABLES;
        }
        let pass = pass_new(body, argument, PASS_STACK_BYTES);
        pass_set_variables(pass, vars.as_ptr(), count as c_int);
        pass
    }
}

/// Initializes pass-local scratch handles and held-expert state on pass entry.
unsafe extern "C" fn ink2_pass_begin() {
    // SAFETY: Resets this cooperative pass's private swapped variables.
    unsafe {
        let pl = pass_local();
        (*pl).work = Ink2Work::zeroed();
        (*pl).last_committed = 0;
        (*pl).prefill_media = ptr::null();
        (*pl).prefill_media_count = 0;
        (*pl).held.n = 0;
        (*pl).held_layers = 0;
        let store = (*global()).experts_store;
        if !store.is_null() {
            expert_store_set_prompt_layer(store, -1);
        }
    }
}

/// Syncs GPU work, releases held experts, and frees scratch buffers on pass exit.
unsafe extern "C" fn ink2_pass_end() {
    // SAFETY: Synchronizes before releasing holds and marking buffers free.
    unsafe {
        model_sync();
        held_release_all();
        free_work(&raw mut (*pass_local()).work);
    }
}

/// Null-terminated `model_type` pointer list marked `Sync` for static export.
#[repr(transparent)]
struct ModelTypeList([*const c_char; 3]);

// SAFETY: Holds only immutable `'static` C string pointers and a trailing null.
unsafe impl Sync for ModelTypeList {}

/// `config.json` `model_type` values served by Inkling-2-Mini.
static INK2_MODEL_TYPES: ModelTypeList = ModelTypeList([
    c"inkling2_loop".as_ptr(),
    c"inkling2_loop_text".as_ptr(),
    ptr::null(),
]);

/// Operations table exported for `thinkingmachines/Inkling-2-Mini`.
#[allow(non_upper_case_globals)]
pub static inkling2_ops: ModelOps = ModelOps {
    family: c"Inkling-2-Mini".as_ptr(),
    model_types: INK2_MODEL_TYPES.0.as_ptr(),
    media_token: c"<|unused_200054|>".as_ptr(),
    max_drafts: INK2_MTP_MAX_DRAFTS,
    load: Some(ink2_load),
    dense_weight_slot: Some(ink2_dense_weight_slot),
    is_loaded: None,
    set_request_running: Some(ink2_set_request_running),
    read_counters: Some(ink2_read_counters),
    expert_store_bytes: Some(ink2_cache_bytes),
    read_last_plan: None,
    vocab_size: Some(ink2_vocab_size),
    max_rows: Some(ink2_max_rows),
    max_verify: Some(ink2_max_verify),
    drafts_per_pass: Some(ink2_drafts_per_pass),
    rewind_margin: Some(ink2_rewind_margin),
    is_stop_token: Some(ink2_is_stop_token),
    state_new: Some(ink2_state_new),
    state_free: Some(ink2_state_free),
    state_bytes: Some(ink2_state_bytes),
    state_copy_bytes: Some(ink2_state_copy_bytes),
    state_copy: Some(ink2_state_copy),
    snapshot_take: Some(ink2_snapshot_take),
    snapshot_restore: Some(ink2_snapshot_restore),
    snapshot_free: Some(ink2_snapshot_free),
    snapshot_bytes: Some(ink2_snapshot_bytes),
    snapshot_logits: Some(ink2_snapshot_logits),
    state_version: INK2_STATE_VERSION,
    write_state_regions: Some(ink2_write_state_regions),
    write_snapshot_parts: Some(ink2_write_snapshot_parts),
    snapshot_new_empty: Some(ink2_snapshot_new_empty),
    prefill: Some(ink2_prefill),
    replay_rows: Some(ink2_replay_rows),
    replay_start: Some(ink2_replay_start),
    decode_rows: Some(ink2_decode_rows),
    decide: None,
    generate_image: None,
    read_image_limits: None,
    fit_image_size: None,
    generate_video: None,
    read_video_limits: None,
    propose_drafts: Some(ink2_propose_drafts),
    verify: Some(ink2_verify),
    accept: Some(ink2_accept),
    set_history: None,
    run_idle_work: Some(ink2_run_idle_work),
    print_report: None,
    prepare_media: Some(inkling2_prepare_media),
    encode_media: Some(inkling2_encode_media),
    set_prefill_media: Some(ink2_set_prefill_media),
    can_align_audio: None,
    align_audio: None,
    read_routes: Some(ink2_read_routes),
    routed_geometry: Some(INK2_ROUTED_GEOMETRY),
    render_chat_turn: Some(ink2_render_chat_turn),
    run_bench: Some(bench::ink2_run_bench),
    pass_new: Some(ink2_pass_new),
    pass_begin: Some(ink2_pass_begin),
    pass_end: Some(ink2_pass_end),
    set_other_passes: Some(ink2_set_other_passes),
    set_turn_budget: None,
    pass_release: None,
};

#[cfg(test)]
mod tests {
    use core::ffi::{CStr, c_char, c_int, c_void};
    use core::mem::{align_of, offset_of, size_of};
    use core::ptr;
    use std::sync::Mutex;

    use crate::engine::media::{Media, media_free};
    use crate::gpu::Buf;
    use crate::model::abi::ModelCounters;
    use crate::platform::image::image_encode_png;
    use crate::traits::ModelFamily;

    use super::*;

    /// Serializes tests inspecting shared static model state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Deterministic test PRNG seed (`xorshift32`).
    const RNG_SEED: u32 = 0x9e37_79b9;
    /// First `xorshift32` left shift.
    const SHIFT_A: u32 = 13;
    /// Second `xorshift32` right shift.
    const SHIFT_B: u32 = 17;
    /// Third `xorshift32` left shift.
    const SHIFT_C: u32 = 5;

    /// Token rows used in `test_tile_grouping`.
    const GROUP_ROWS: usize = 20;
    /// Maximum pairs per tile in `test_tile_grouping`.
    const GROUP_TILE_LIMIT: c_int = 4;
    /// Jitter modulus in `test_tile_grouping`.
    const GROUP_EXPERT_MOD: u32 = 6;
    /// Stack buffer capacity for `render_chat_turn` checks.
    const CHAT_BUF_CAP: usize = 512;
    /// Long sequence position checked in `test_replay_starts`.
    const LONG_K: c_int = 50_000;

    /// Checkerboard test image width.
    const VIS_TEST_W: c_int = 16;
    /// Checkerboard test image height.
    const VIS_TEST_H: c_int = 16;
    /// Padded PNG test image width.
    const VIS_PAD_W: c_int = 25;
    /// Padded PNG test image height.
    const VIS_PAD_H: c_int = 15;
    /// Floating-point tolerance for bilinear taps and axial RoPE checks.
    const VIS_TOL: f32 = 1e-5;
    /// Floating-point tolerance for BF16 normalized pixel values.
    const VIS_BF16_TOL: f32 = 1e-2;
    /// Light gray checkerboard intensity.
    const CHECKER_LIGHT: u8 = 204;
    /// Dark gray checkerboard intensity.
    const CHECKER_DARK: u8 = 153;
    /// Non-square bilinear tap grid height.
    const SMALL_VH: c_int = 4;
    /// Non-square bilinear tap grid width.
    const SMALL_VW: c_int = 6;
    /// Expected number of `Buf` fields inside `Ink2MtpWork`.
    const MTP_WORK_BUFS: usize = 36;

    /// Advances `xorshift32` state and returns the next word.
    fn rng_next(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << SHIFT_A;
        x ^= x >> SHIFT_B;
        x ^= x << SHIFT_C;
        *state = x;
        x
    }

    /// Decodes one IEEE-754 BF16 code into FP32.
    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << BF16_SHIFT)
    }

    /// Verifies the 48-visit looped schedule geometry and cache slot numbering.
    #[test]
    fn test_schedule() {
        let mut s = [Ink2Visit::default(); INK2_TOTAL_LAYERS as usize];
        // SAFETY: `s` has exact capacity `INK2_TOTAL_LAYERS`.
        unsafe { inkling2_build_schedule(s.as_mut_ptr()) };

        let mut global_seen = 0;
        let mut slide_seen = 0;
        let mut boundaries = 0;
        let mut loop_msg_visits = 0;
        for entry in &s {
            if entry.is_global != 0 {
                assert_eq!(entry.global_slot, global_seen);
                assert_eq!(entry.slide_slot, -1);
                global_seen += 1;
            } else {
                assert_eq!(entry.slide_slot, slide_seen);
                assert_eq!(entry.global_slot, -1);
                slide_seen += 1;
            }
            if entry.is_boundary != 0 {
                boundaries += 1;
            }
            if entry.loop_pass > 0 {
                loop_msg_visits += 1;
            }
        }
        assert_eq!(global_seen, INK2_GLOBAL_COUNT);
        assert_eq!(slide_seen, INK2_SLIDE_COUNT);
        assert_eq!(boundaries, 8);
        assert_eq!(loop_msg_visits, 2 * INK2_CORE_LAYERS);
        assert!(s[0].phys == 0 && s[5].phys == 5 && s[5].is_global != 0);
        assert!(s[6].phys == 6 && s[6].loop_pass == 0 && s[6].loop_idx == 0);
        assert!(s[18].phys == 6 && s[18].loop_pass == 1 && s[18].loop_idx == 0);
        assert!(s[30].phys == 6 && s[30].loop_pass == 2 && s[30].loop_idx == 0);
        assert!(
            s[42].phys == 18 && s[42].loop_idx == -1 && s[47].phys == 23 && s[47].is_global != 0
        );
    }

    /// Verifies expert tile grouping splits large experts and preserves inverse
    /// token-slot mappings.
    #[test]
    fn test_tile_grouping() {
        let mut rng = RNG_SEED;
        let topk = INK2_TOPK as usize;
        let npairs = GROUP_ROWS * topk;
        let mut ids = vec![0u32; npairs];
        let mut w = vec![0.0f32; npairs];
        for r in 0..GROUP_ROWS {
            for k in 0..topk {
                let jitter = rng_next(&mut rng) % GROUP_EXPERT_MOD;
                ids[r * topk + k] = ((r as u32) + (k as u32) * 3 + jitter) % (INK2_EXPERTS as u32);
                w[r * topk + k] = ((k + 1) as f32) * 0.1;
            }
        }
        let mut ptok = vec![0 as c_int; npairs];
        let mut tp = vec![0 as c_int; npairs];
        let mut pw = vec![0.0f32; npairs];
        let mut tiles = vec![Ink2MoeTile::default(); npairs + (INK2_EXPERTS as usize)];
        // SAFETY: All slices hold the required pair and worst-case tile capacities.
        let ntiles = unsafe {
            inkling2_group_expert_tiles(
                ids.as_ptr(),
                w.as_ptr(),
                GROUP_ROWS as c_int,
                GROUP_TILE_LIMIT,
                ptok.as_mut_ptr(),
                pw.as_mut_ptr(),
                tp.as_mut_ptr(),
                tiles.as_mut_ptr(),
            )
        };
        assert!(ntiles > 0);

        let mut covered = 0usize;
        let mut pair_expert = vec![0u32; npairs];
        for tile in tiles.iter().take(ntiles as usize) {
            assert!(tile.count > 0 && tile.count <= GROUP_TILE_LIMIT as u32);
            assert_eq!(tile.start as usize, covered);
            for j in 0..tile.count as usize {
                pair_expert[tile.start as usize + j] = tile.expert;
            }
            covered += tile.count as usize;
        }
        assert_eq!(covered, npairs);

        for p in 0..npairs {
            let slot = tp[p] as usize;
            assert!(slot < npairs);
            assert_eq!(pair_expert[slot], ids[p]);
            assert_eq!(ptok[slot], (p / topk) as c_int);
            assert_eq!(pw[slot].to_bits(), w[p].to_bits());
        }
    }

    /// Verifies CLI chat turn formatting and static `ModelOps` properties.
    #[test]
    fn test_chat_and_ops() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let render = inkling2_ops
            .render_chat_turn
            .expect("render_chat_turn present");
        let mut buf = [0 as c_char; CHAT_BUF_CAP];

        // SAFETY: `buf` is writable for `CHAT_BUF_CAP` bytes and inputs are static C strings.
        unsafe {
            render(buf.as_mut_ptr(), buf.len(), c"Hello".as_ptr(), 0, 0);
            assert_eq!(
                CStr::from_ptr(buf.as_ptr()).to_str().unwrap(),
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
            );

            render(buf.as_mut_ptr(), buf.len(), c"Look".as_ptr(), 1, 90);
            assert_eq!(
                CStr::from_ptr(buf.as_ptr()).to_str().unwrap(),
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_text|>Look<|end_message|>"
            );

            render(buf.as_mut_ptr(), buf.len(), c"Max".as_ptr(), 0, 100);
            assert!(
                CStr::from_ptr(buf.as_ptr())
                    .to_str()
                    .unwrap()
                    .contains("Thinking effort level: 0.99<|end_message|>")
            );

            assert_eq!(inkling2_ops.vocab_size.unwrap()(), INK2_VOCAB);
            let replay_rows = inkling2_ops.replay_rows.unwrap();
            let replay_start = inkling2_ops.replay_start.expect("replay_start present");
            assert_eq!(replay_rows(0), 0);
            assert_eq!(replay_rows(22), 22);
            assert!(replay_rows(128) > 0 && replay_rows(128) < 128);
            assert_eq!(replay_start(128), 0);

            assert_eq!(
                CStr::from_ptr(*inkling2_ops.model_types).to_str().unwrap(),
                "inkling2_loop"
            );
            assert_eq!(
                CStr::from_ptr(*inkling2_ops.model_types.add(1))
                    .to_str()
                    .unwrap(),
                "inkling2_loop_text"
            );
            assert!((*inkling2_ops.model_types.add(2)).is_null());
            assert!(inkling2_ops.set_request_running.is_some());
            assert!(inkling2_ops.expert_store_bytes.is_some());
            assert!(inkling2_ops.read_routes.is_some());
            assert!(inkling2_ops.set_other_passes.is_some());
            assert_eq!(inkling2_ops.expert_store_bytes.unwrap()(), 0);

            let mut c = ModelCounters::default();
            inkling2_ops.read_counters.unwrap()(&raw mut c);
            assert_eq!(c.layers, INK2_TOTAL_LAYERS);
            assert_eq!(c.routed_layers, INK2_TOTAL_LAYERS);
            assert_eq!(c.experts_per_layer, INK2_EXPERTS);
            assert_eq!(c.experts_per_row, INK2_TOTAL_LAYERS * INK2_TOPK);
            assert_eq!(c.experts, INK2_PHYS_LAYERS * INK2_EXPERTS);
            assert_eq!(c.dense_bytes, 0);
        }

        assert_eq!(INK2_BF16_KV_ROW_BYTES, (INK2_KV_DIM as usize) * 2);
        assert_eq!(INK2_FP8_KV_SCALES_OFF, INK2_KV_DIM as usize);
        assert_eq!(
            INK2_FP8_KV_ROW_BYTES,
            (INK2_KV_DIM as usize) + (INK2_KV_HEADS as usize) * 2
        );
        assert!(INK2_FP8_KV_ROW_BYTES.is_multiple_of(16));
    }

    /// Verifies exact per-visit replay start schedule and average row cost.
    #[test]
    fn test_replay_starts() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut sched = [Ink2Visit::default(); INK2_TOTAL_LAYERS as usize];
        let mut first = [0 as c_int; INK2_TOTAL_LAYERS as usize];
        // SAFETY: `sched` and `first` hold `INK2_TOTAL_LAYERS` elements.
        unsafe {
            inkling2_build_schedule(sched.as_mut_ptr());
            inkling2_replay_starts(0, 0, sched.as_ptr(), first.as_mut_ptr());
            assert!(first.iter().all(|&x| x == 0));

            let swa_shift = INK2_WINDOW - 1 + 3 * INK2_SCONV_HIST;
            let global_shift = 2 * INK2_SCONV_HIST;
            for mtp_on in 0..=1 {
                inkling2_replay_starts(LONG_K, mtp_on, sched.as_ptr(), first.as_mut_ptr());
                for v in 0..INK2_TOTAL_LAYERS as usize {
                    if v > 0 {
                        assert!(first[v] >= first[v - 1]);
                    }
                    assert!(first[v] <= LONG_K - INK2_SCONV_RING);
                    if sched[v].is_global == 0 {
                        assert!(first[v] + INK2_SCONV_HIST <= LONG_K - INK2_SLIDE_RING);
                    }
                }
                let top_span = if mtp_on != 0 {
                    INK2_MTP_SLIDE_RING + global_shift
                } else {
                    INK2_SCONV_RING + INK2_SCONV_HIST
                };
                assert_eq!(first[(INK2_TOTAL_LAYERS - 1) as usize], LONG_K - top_span);
                let expected_v0 = LONG_K
                    - top_span
                    - INK2_SLIDE_COUNT * swa_shift
                    - (INK2_GLOBAL_COUNT - 1) * global_shift;
                assert_eq!(first[0], expected_v0);
            }

            inkling2_replay_starts(LONG_K, 0, sched.as_ptr(), first.as_mut_ptr());
            let rows = inkling2_ops.replay_rows.unwrap()(LONG_K);
            assert_eq!(inkling2_ops.replay_start.unwrap()(LONG_K), first[0]);
            assert!(rows > 0 && rows < LONG_K / 2);
        }
    }

    /// Verifies 8x8 checkerboard alpha compositing.
    #[test]
    fn test_checkerboard() {
        let mut rgb = [0u8; (VIS_TEST_W * VIS_TEST_H * 3) as usize];
        let mut alpha = [0u8; (VIS_TEST_W * VIS_TEST_H) as usize];
        // SAFETY: `rgb` and `alpha` match `VIS_TEST_W x VIS_TEST_H`.
        unsafe {
            inkling2_vision_composite_checkerboard(
                rgb.as_mut_ptr(),
                alpha.as_ptr(),
                VIS_TEST_W,
                VIS_TEST_H,
            );
        }
        assert_eq!([rgb[0], rgb[1], rgb[2]], [CHECKER_LIGHT; 3]);
        assert_eq!([rgb[8 * 3], rgb[8 * 3 + 1]], [CHECKER_DARK; 2]);
        assert_eq!(rgb[(8 * VIS_TEST_W as usize) * 3], CHECKER_DARK);
        assert_eq!(rgb[(8 * VIS_TEST_W as usize + 8) * 3], CHECKER_LIGHT);

        rgb[0] = 255;
        rgb[1] = 0;
        rgb[2] = 0;
        alpha[0] = 128;
        // SAFETY: Buffers hold at least 1 pixel.
        unsafe {
            inkling2_vision_composite_checkerboard(rgb.as_mut_ptr(), alpha.as_ptr(), 1, 1);
        }
        let exp_r = ((255 * 128 + i32::from(CHECKER_LIGHT) * 127 + 127) / 255) as u8;
        let exp_g = ((i32::from(CHECKER_LIGHT) * 127 + 127) / 255) as u8;
        assert_eq!([rgb[0], rgb[1], rgb[2]], [exp_r, exp_g, exp_g]);
    }

    /// Verifies PNG decode, `-1.0` padding to 40x40 cells, normalization, and
    /// zero-padded 1216-wide patch layout.
    #[test]
    fn test_prepare_media() {
        let mut rgb = vec![0u8; (VIS_PAD_W * VIS_PAD_H * 3) as usize];
        for px in rgb.as_chunks_mut::<3>().0 {
            px[0] = 255;
            px[1] = 0;
            px[2] = 128;
        }
        let mut png_len = 0usize;
        let mut err: *const c_char = ptr::null();
        // SAFETY: Encodes in-memory RGB pixels, prepares `Media`, and frees both buffers.
        unsafe {
            let png = image_encode_png(
                rgb.as_ptr(),
                VIS_PAD_W,
                VIS_PAD_H,
                &raw mut png_len,
                &raw mut err,
            );
            assert!(!png.is_null());

            let mut im = Media::default();
            let ok = inkling2_prepare_media(
                ptr::null(),
                &raw mut im,
                png.cast::<c_void>(),
                png_len,
                &raw mut err,
            );
            assert_ne!(ok, 0);
            assert_eq!((im.th, im.tw, im.vh, im.vw, im.ntokens), (1, 1, 2, 2, 1));

            let r0 = bf16_to_f32(*im.patch);
            let g0 = bf16_to_f32(*im.patch.add(1));
            assert!((r0 - 1.0).abs() < VIS_BF16_TOL);
            assert!((g0 - (-1.0)).abs() < VIS_BF16_TOL);

            let pad_v = bf16_to_f32(*im.patch.add(3 * (INK2_VIS_PATCH_K_PAD as usize)));
            let expected_pad = (-1.0f32 / 255.0 - 0.5) / 0.5;
            assert!((pad_v - expected_pad).abs() < VIS_BF16_TOL);

            for d in (INK2_VIS_PATCH_K as usize)..(INK2_VIS_PATCH_K_PAD as usize) {
                assert_eq!(*im.patch.add(d), 0);
            }

            media_free(&raw mut im);
            libc::free(png.cast::<c_void>());
        }
    }

    /// Verifies 4-tap bilinear position embedding taps and weights.
    #[test]
    fn test_bilinear_taps() {
        let vh = INK2_VIS_POS_GRID;
        let vw = INK2_VIS_POS_GRID;
        let np = (vh * vw) as usize;
        let taps = INK2_VIS_TAPS as usize;
        let mut idx = vec![0u32; np * taps];
        let mut w = vec![0.0f32; np * taps];
        // SAFETY: Output vectors cover `np * 4` entries.
        unsafe { inkling2_vision_bilinear_taps(vh, vw, idx.as_mut_ptr(), w.as_mut_ptr()) };

        let mut p = 0usize;
        for tr in 0..(vh / 2) {
            for tc in 0..(vw / 2) {
                for mr in 0..2 {
                    for mc in 0..2 {
                        let want = ((tr * 2 + mr) * INK2_VIS_POS_GRID + (tc * 2 + mc)) as u32;
                        assert_eq!(idx[p * 4], want);
                        assert!((w[p * 4] - 1.0).abs() <= VIS_TOL);
                        let sum = w[p * 4] + w[p * 4 + 1] + w[p * 4 + 2] + w[p * 4 + 3];
                        assert!((sum - 1.0).abs() <= VIS_TOL);
                        p += 1;
                    }
                }
            }
        }

        let small_n = (SMALL_VH * SMALL_VW) as usize;
        let mut small_idx = vec![0u32; small_n * taps];
        let mut small_w = vec![0.0f32; small_n * taps];
        // SAFETY: Output vectors cover `24 * 4` entries.
        unsafe {
            inkling2_vision_bilinear_taps(
                SMALL_VH,
                SMALL_VW,
                small_idx.as_mut_ptr(),
                small_w.as_mut_ptr(),
            );
        }
        for i in 0..small_n {
            let mut sum = 0.0f32;
            for t in 0..taps {
                assert!(small_idx[i * taps + t] < INK2_VIS_POS_ENTRIES as u32);
                sum += small_w[i * taps + t];
            }
            assert!((sum - 1.0).abs() <= VIS_TOL);
        }
    }

    /// Verifies 2D axial RoPE places CLS at `(0, 0)` and width frequencies before
    /// height frequencies with 1-indexed patch coordinates.
    #[test]
    fn test_rope_table() {
        let vh = 2;
        let vw = 4;
        let seq = (1 + vh * vw) as usize;
        let pairs = INK2_VIS_ROPE_PAIRS as usize;
        let mut cs = vec![0.0f32; seq * pairs * 2];
        // SAFETY: `cs` holds `(1 + vh * vw) * pairs * 2` floats.
        unsafe { inkling2_vision_rope_table(vh, vw, cs.as_mut_ptr()) };

        for pair in 0..pairs {
            assert!((cs[pair * 2] - 1.0).abs() <= VIS_TOL);
            assert!(cs[pair * 2 + 1].abs() <= VIS_TOL);
        }

        let r2 = &cs[2 * pairs * 2..];
        assert!((r2[0] - 2.0f32.cos()).abs() < VIS_TOL);
        assert!((r2[1] - 2.0f32.sin()).abs() < VIS_TOL);
        assert!((r2[16 * 2] - 1.0f32.cos()).abs() < VIS_TOL);
        assert!((r2[16 * 2 + 1] - 1.0f32.sin()).abs() < VIS_TOL);
    }

    /// Verifies `#[repr(C)]` ABI layouts and typed `ModelFamily` trait constants.
    #[test]
    fn test_abi_layout_and_traits() {
        assert_eq!(size_of::<Ink2Visit>(), 7 * size_of::<c_int>());
        assert_eq!(size_of::<Ink2MoeTile>(), 4 * size_of::<u32>());
        assert_eq!(offset_of!(Ink2MtpWork, cap_rows), 0);
        assert_eq!(offset_of!(Ink2MtpWork, taps), align_of::<Buf>());
        assert_eq!(
            size_of::<Ink2MtpWork>(),
            align_of::<Buf>() + MTP_WORK_BUFS * size_of::<Buf>()
        );
        assert_eq!(
            size_of::<Ink2MtpState>(),
            2 * size_of::<Buf>() + size_of::<*const c_void>()
        );
        assert_eq!(Inkling2Model::MAX_DRAFTS.get(), 7);
        assert_eq!(inkling2_ops.max_drafts, 7);
        assert_eq!(Inkling2Model::FAMILY, "Inkling-2-Mini");
        assert_eq!(
            Inkling2Model::MODEL_TYPES,
            &["inkling2_loop", "inkling2_loop_text"]
        );
    }
}
