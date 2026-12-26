//! Global runtime state, weight loading, workspace sizing, KV-paged sequence states,
//! snapshots, and cooperative pass lifecycle for DeepSeek V4.1 Flash.

use core::f64::consts::PI;
use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::AtomicU8;
use std::ffi::CString;

use crate::base::die_msg;
use crate::engine::expert_store::{
    EXPERT_STORE_PASS_VARIABLES, ExpertLayout, ExpertStore, ExpertStoreCounts, FileSpan,
    PassVariable as StorePassVariable, expert_store_minimum_bytes, expert_store_new,
    expert_store_pass_minimum_bytes, expert_store_set_backbone, expert_store_set_pass_rows,
    expert_store_set_request_running, expert_store_write_pass_variables,
};
use crate::engine::gguf::{GG_Q6_K, GgufFiles, GgufTensor, matrix_bytes};
use crate::engine::io::io_read_rows_memory;
use crate::engine::kv_pages::{
    KvPageBackend, KvPageLayout, kv_page_layout_init_packed, kv_page_table_bytes,
    kv_page_table_fork, kv_page_table_fork_delta_bytes, kv_page_table_free, kv_page_table_init,
    kv_page_table_prepare_write, kv_page_table_reset_writable,
};
use crate::engine::media::Media;
use crate::engine::pass::{
    PASS_WAIT_GPU, Pass, PassVariable, PassWait, pass_before_yield, pass_current, pass_new,
    pass_set_resume_callback, pass_set_variables, pass_wait,
};
use crate::engine::safetensors::{
    Tensor as SafetensorsTensor, TensorIndex, tensor_index_get, tensor_index_has, tensor_index_open,
};
use crate::engine::state_file::{SnapshotPart, StateRegion};
use crate::engine::state_growth::StateGrowthPolicy;
use crate::engine::weights::{
    Tensor as WeightTensor, WeightGroup, weight_group_add_alias, weight_group_add_product,
    weight_group_add_tensor, weight_group_add_vector, weight_group_new, weight_group_remove,
    weight_group_required_bytes, weight_group_resident_bytes, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuClockKeeper, GpuCommandBuffer, GpuEvent, gpu_clock_keeper_new,
    gpu_count_uncommitted_in_queue, gpu_find_kernel, gpu_wait_until_finished,
};
use crate::memory::{
    MemoryKind, MemorySlot, WorkspaceResize, memory_host_alloc_required, memory_host_free,
    memory_pin, memory_slot_init,
};
use crate::model::abi::{DeepSeekOptions, Options};
use crate::model::engine_load_moe;

use super::engram::{Engram, engram_init};
use super::ops;
use super::scales::{self, SCALE_LAYER};
use super::traits_impl::DeepSeekModel;
use super::types::{
    ATT_CHUNKS, ATT_ROWS, AttTarget, BATCH_ROWS, BLOCK, CACHE_LAYERS, CED_TOKENS, CHUNK, DIM,
    DRAFT_EXPERTS, DRAFTS, DS_KV_PAGE_TOKENS, DeepSeekForwardInfo, EMPTY_BUF, EMPTY_FILE_SPAN,
    EMPTY_TENSOR, ENGRAM_DIM, ENGRAM_ROWS, ETAB_STRIDE, EXPERT_S, EXPERT_SPANS, EXPERT_W, EXPERTS,
    FEW, GG_CODE_SPECS, GgKernels, HC, HEAD_DIM, HEADS, HISTORY_LEN, HeldExperts, IDX_DIM,
    IDX_HEADS, IDX_TOPK, IMAGE_MARKER_COUNT, INDEX_SOURCES, INDIRECT_WORDS_PER_LAYER, INTER,
    KERNEL_ROWS, KV_SOURCES, KV_TABLE_ALIGN_PAGES, KV_TABLE_MAX_GROW_PAGES, KV_TABLE_START_PAGES,
    KvWinTarget, LAYER_RATIOS, LAYERS, Layer, LayerExpertAddr, Lin, MB, MIX, MOE_PAIR_PAD,
    MXFP4_STAGE_LIMIT, MXFP4_STAGE_MARGIN, NOISE, OGROUPS, ORANK, PACKED_COMP_ROW_BYTES,
    PACKED_KEY_ROW_BYTES, PASS_STACK_BYTES, PHASE_BUCKETS, PREDICT, PassWorkDemand, PrefixCapture,
    QB_ROWS, QRANK, REWIND, RT_ROW_INTS, SCORE_BUF_TARGET_BYTES, STREAM_BYTES, SignalWait,
    Snapshot, State, TOPK, VERIFY_DRAFTS, VOCAB, VitState, WINDOW, XB_K, empty_memory_slot,
    empty_options, from_store_pass_var, to_weight_tensor,
};

/// Initial allocation capacity for the active-pass shared workspace demand array.
const INITIAL_DEMAND_CAP: c_int = 8;
/// Base RoPE frequency for non-compressed layers and DSpark draft stages.
const ROPE_BASE_THETA: f64 = 10_000.0;
/// Base RoPE frequency for compressed global-KV layers.
const ROPE_COMP_THETA: f64 = 160_000.0;
/// Number of frequency pairs per token position in `cs_base` and `cs_comp`.
const ROPE_FREQ_PAIRS: usize = 32;
/// Original pretrained context length used in YaRN ramp scaling.
const YARN_BASE_CTX: f64 = 65_536.0;
/// YaRN high-frequency wavelength divisor.
const YARN_BETA_FAST: f64 = 32.0;
/// YaRN low-frequency extension scaling factor.
const YARN_SCALE: f32 = 16.0;
/// Floats per row in the intermediate hyper-connection reduction buffer `PART`.
const PART_ROW_FLOATS: usize = 400;
/// Floats per chunk-head in `APART` (512 value accumulators plus max and sum).
const APART_HEAD_FLOATS: usize = 514;
/// Number of metadata integers written into every serialized snapshot header.
const SNAPSHOT_META_LEN: c_int = 2;
/// Total per-pass variables swapped by cooperative pass scheduling (`pass_own`).
pub(super) const PASS_OWN_COUNT: usize = 74;
/// Total temporary resizable workspace buffers (`work_buffers`).
pub(super) const WORK_BUF_COUNT: usize = 37;
/// Per-pass temporary workspace buffers (`pass_work_buffers`).
const PASS_WORK_BUF_COUNT: usize = 13;
/// Per-pass fixed-size buffers duplicated on `deepseek_pass_begin`.
const PASS_FIXED_BUF_COUNT: usize = 22;
/// Per-pass request-wide buffers (`pass_request_buffers`).
const PASS_REQUEST_BUF_COUNT: usize = 9;
/// Minimum pending compressor row count for small rewind margins.
const MIN_PENDING_ROWS: c_int = 16;
/// Expanded pending compressor row count when `replay_margin() + 2 > 16`.
const WIDE_PENDING_ROWS: c_int = 32;
/// Alignment multiple in rows for matrix input staging `XB`.
const XB_ROW_ALIGN: usize = 128;
/// Extra host scratch bytes budgeted per layer row inside `pass_memory`.
const LAYER_ROW_HOST_SCRATCH: u64 = 64;

/// Exported file spans `[layer][expert][part]` read by DeepSeek's expert store.
#[allow(non_upper_case_globals)]
pub static mut expert_span: [[[FileSpan; EXPERT_SPANS]; EXPERTS as usize]; CACHE_LAYERS as usize] =
    [[[EMPTY_FILE_SPAN; EXPERT_SPANS]; EXPERTS as usize]; CACHE_LAYERS as usize];

/// Exported per-layer span count (`2` for native MXFP4, `3` for GGUF, `0` unset).
#[allow(non_upper_case_globals)]
pub static mut expert_spans: [c_int; CACHE_LAYERS as usize] = [0; CACHE_LAYERS as usize];

/// Exported cumulative expert cache counts attributed to decode rows.
#[allow(non_upper_case_globals)]
pub static mut decode_stats: ExpertStoreCounts = ExpertStoreCounts::ZERO;

/// Exported cumulative expert cache counts attributed to prompt prefill rows.
#[allow(non_upper_case_globals)]
pub static mut prefill_stats: ExpertStoreCounts = ExpertStoreCounts::ZERO;

/// Exported cumulative decoded token rows since load.
#[allow(non_upper_case_globals)]
pub static mut decode_rows: u64 = 0;

/// Exported cumulative prefilled token rows since load.
#[allow(non_upper_case_globals)]
pub static mut prefill_rows: u64 = 0;

/// Exported cumulative GPU busy seconds spent decoding.
#[allow(non_upper_case_globals)]
pub static mut decode_gpu_s: c_double = 0.0;

/// Exported cumulative wall seconds spent decoding.
#[allow(non_upper_case_globals)]
pub static mut decode_s: c_double = 0.0;

/// Exported active prompt prefill layer (`0` when idle).
#[allow(non_upper_case_globals)]
pub static mut prefill_layer: c_int = 0;

/// Exported active prompt prefill row count (`0` when idle).
#[allow(non_upper_case_globals)]
pub static mut prefill_n: c_int = 0;

/// Active Metal GPU handle executing DeepSeek.
#[allow(non_upper_case_globals)]
pub(super) static mut gpu: *mut Gpu = ptr::null_mut();
/// Model workspace memory slot supplied by the loader.
#[allow(non_upper_case_globals)]
pub(super) static mut work_slot: *mut MemorySlot = ptr::null_mut();
/// Model state memory slot tracking KV pages, rolling rings, and snapshots.
#[allow(non_upper_case_globals)]
pub(super) static mut state_slot: MemorySlot = empty_memory_slot();
/// GPU clock keeper spun during decoding SSD waits.
#[allow(non_upper_case_globals)]
pub(super) static mut clock_keeper: *mut GpuClockKeeper = ptr::null_mut();
/// Shared GPU event signaled by the active pass's command buffers.
#[allow(non_upper_case_globals)]
pub(super) static mut event: *mut GpuEvent = ptr::null_mut();
/// Sequence number of the last command buffer committed by the active pass.
#[allow(non_upper_case_globals)]
pub(super) static mut last_committed: u64 = 0;
/// Count of peer cooperative passes sharing the GPU.
#[allow(non_upper_case_globals)]
pub(super) static mut other_passes: c_int = 0;
/// Observed seconds per demand read from the most recent decode expert wait.
#[allow(non_upper_case_globals)]
pub(super) static mut read_wait_per_read: c_double = 0.0;

/// Engram n-gram hashing layout built from the checkpoint tokenizer.
#[allow(non_upper_case_globals)]
pub(super) static mut ngram: Engram = Engram::zeroed();
/// Open checkpoint safetensors index.
#[allow(non_upper_case_globals)]
pub(super) static mut checkpoint: *mut TensorIndex = ptr::null_mut();
/// Dense backbone weight group.
#[allow(non_upper_case_globals)]
pub(super) static mut core_weights: *mut WeightGroup = ptr::null_mut();
/// Lazily initialized vision encoder weight group.
#[allow(non_upper_case_globals)]
pub(super) static mut vision_weights: *mut WeightGroup = ptr::null_mut();
/// Weight group currently targeted by `load_buf`, `load_vec`, and `load_lin`.
#[allow(non_upper_case_globals)]
pub(super) static mut weight_group: *mut WeightGroup = ptr::null_mut();
/// Learned image delimiter rows (`image_start`, `image_end`, `image_newline`).
#[allow(non_upper_case_globals)]
pub(super) static mut image_markers: [Buf; IMAGE_MARKER_COUNT] = [EMPTY_BUF; IMAGE_MARKER_COUNT];
/// Non-zero once initial model workspace, RoPE, state, and expert store are ready.
#[allow(non_upper_case_globals)]
pub(super) static mut model_buffers_ready: c_int = 0;

/// Backbone transformer layers `0..LAYERS`.
#[allow(non_upper_case_globals)]
pub(super) static mut L: [Layer; LAYERS as usize] = [Layer::zeroed(); LAYERS as usize];
/// DSpark speculative draft stages `0..DRAFTS`.
#[allow(non_upper_case_globals)]
pub(super) static mut D: [Layer; DRAFTS as usize] = [Layer::zeroed(); DRAFTS as usize];
/// Output vocabulary head linear matrix.
#[allow(non_upper_case_globals)]
pub(super) static mut head: Lin = Lin::zeroed();
/// DSpark hidden-state projection (`mtp.0.main_proj`).
#[allow(non_upper_case_globals)]
pub(super) static mut main_proj: Lin = Lin::zeroed();
/// DSpark input RMSNorm weight (`mtp.0.main_norm.weight`).
#[allow(non_upper_case_globals)]
pub(super) static mut main_norm: Buf = EMPTY_BUF;
/// DSpark final RMSNorm weight (`mtp.2.norm.weight`).
#[allow(non_upper_case_globals)]
pub(super) static mut draft_norm: Buf = EMPTY_BUF;
/// Optional DSpark prefix confidence vector, expanded from BF16 to FP32.
#[allow(non_upper_case_globals)]
pub(super) static mut confidence_head: Buf = EMPTY_BUF;
/// DSpark Markov head embedding matrix (`mtp.2.markov_head.embed.weight`).
#[allow(non_upper_case_globals)]
pub(super) static mut markov_embed: Buf = EMPTY_BUF;
/// DSpark Markov head projection matrix (`mtp.2.markov_head.head.weight`).
#[allow(non_upper_case_globals)]
pub(super) static mut markov_head: Buf = EMPTY_BUF;
/// Backbone final RMSNorm weight (`norm.weight`).
#[allow(non_upper_case_globals)]
pub(super) static mut final_norm: Buf = EMPTY_BUF;
/// Precomputed base RoPE `(cos, sin)` table (`theta = 10000`).
#[allow(non_upper_case_globals)]
pub(super) static mut cs_base: Buf = EMPTY_BUF;
/// Precomputed YaRN RoPE `(cos, sin)` table (`theta = 160000`).
#[allow(non_upper_case_globals)]
pub(super) static mut cs_comp: Buf = EMPTY_BUF;
/// Checkpoint descriptor for token embedding rows (`embed.weight`).
#[allow(non_upper_case_globals)]
pub(super) static mut embed_t: SafetensorsTensor = EMPTY_TENSOR;
/// Active model execution options copied at first load.
#[allow(non_upper_case_globals)]
pub(super) static mut opt: Options = empty_options();
/// Non-zero during a speculative verification pass (`deepseek_verify` / `deepseek_accept`).
#[allow(non_upper_case_globals)]
pub(super) static mut verifying: c_int = 0;
/// Non-zero while executing prompt prefill kernels.
#[allow(non_upper_case_globals)]
pub(super) static mut prompt_pass: c_int = 0;
/// Non-zero when dependency-based decoder prefill pruning is active.
#[allow(non_upper_case_globals)]
pub(super) static mut prefill_prune_active: c_int = 0;
/// Exclusive global end position used by decoder prefill pruning.
#[allow(non_upper_case_globals)]
pub(super) static mut prefill_prune_end: c_int = 0;
/// First global token position retained by CED decoder layers (`0` when disabled).
#[allow(non_upper_case_globals)]
pub(super) static mut ced_first: u32 = 0;
/// Non-zero while CED window truncation applies to decoder layers.
#[allow(non_upper_case_globals)]
pub(super) static mut ced_active: c_int = 0;
/// Non-zero when CED skips pre-`ced_first` rows in layers `> 20`.
#[allow(non_upper_case_globals)]
pub(super) static mut ced_compact: c_int = 0;
/// Plan summary recorded for the most recent forward call.
#[allow(non_upper_case_globals)]
pub(super) static mut forward_info: DeepSeekForwardInfo = DeepSeekForwardInfo::zeroed();
/// Non-zero during a CED bounded prefix replay.
#[allow(non_upper_case_globals)]
pub(super) static mut bounded: c_int = 0;
/// Non-zero during an exact prefix replay.
#[allow(non_upper_case_globals)]
pub(super) static mut replaying: c_int = 0;
/// First token position visible to sliding windows during bounded replay.
#[allow(non_upper_case_globals)]
pub(super) static mut bounded_first: u32 = 0;
/// Branch position whose copied compressed KV rows stay untouched during replay.
#[allow(non_upper_case_globals)]
pub(super) static mut replay_keep: u32 = 0;
/// Per-layer starting position for exact prefix replay.
#[allow(non_upper_case_globals)]
pub(super) static mut replay_first: [c_int; LAYERS as usize] = [0; LAYERS as usize];

/// Per-request residual streams `[rows][HC][DIM]` in BF16.
pub(super) static mut HS: Buf = EMPTY_BUF;
/// Per-request FFN hyper-connection mixes `[rows][MIX]` in FP32.
pub(super) static mut MF: Buf = EMPTY_BUF;
/// Per-request sparse attention index selections `[rows][IDX_TOPK + 1]`.
pub(super) static mut SEL: Buf = EMPTY_BUF;
/// Per-request image-span flags (`1` inside an image span).
pub(super) static mut IMG: Buf = EMPTY_BUF;
/// Per-request candidate 8-token block bitmasks `[rows][cand_words]`.
pub(super) static mut CAND: Buf = EMPTY_BUF;
/// Allocated row capacity of request-wide buffers in the active pass.
#[allow(non_upper_case_globals)]
pub(super) static mut request_rows: c_int = 0;
/// Allocated row capacity of shared layer workspace buffers.
#[allow(non_upper_case_globals)]
pub(super) static mut work_rows: c_int = 0;
/// Optional output buffer collecting every prompt row's logits during checks.
#[allow(non_upper_case_globals)]
pub(super) static mut all_logits: *mut f32 = ptr::null_mut();
/// Shared BF16 matrix staging buffer (for `mm_fp8` inputs or `attend_m` rotated queries).
pub(super) static mut XB: Buf = EMPTY_BUF;

/// Post-attention residual streams `[m][HC][DIM]` in BF16 (per-pass).
pub(super) static mut H1: Buf = EMPTY_BUF;
/// Attention hyper-connection mix buffer `[m][MIX]` in FP32.
pub(super) static mut MA: Buf = EMPTY_BUF;
/// Hyper-connection partial reduction buffer `[m][400]` in FP32.
pub(super) static mut PART: Buf = EMPTY_BUF;
/// Normalized layer input buffer `[m][DIM]` in FP32.
pub(super) static mut X: Buf = EMPTY_BUF;
/// Quantized layer input buffer `[m][DIM]` in FP32 (per-pass).
pub(super) static mut XQ: Buf = EMPTY_BUF;
/// Low-rank query projection buffer `[m][QRANK]`.
pub(super) static mut QA: Buf = EMPTY_BUF;
/// Normalized query latent buffer `[m][QRANK]`.
pub(super) static mut QR: Buf = EMPTY_BUF;
/// Quantized query latent buffer `[m][QRANK]`.
pub(super) static mut QRQ: Buf = EMPTY_BUF;
/// Engram inputs, attention queries, then routed expert outputs, in execution order.
pub(super) static mut Q: Buf = EMPTY_BUF;
/// Engram projections, attention outputs, then grouped expert inputs.
pub(super) static mut O: Buf = EMPTY_BUF;
/// Grouped output projection buffer `[m][OGROUPS * ORANK]`.
pub(super) static mut OA: Buf = EMPTY_BUF;
/// Final attention output projection staging `[m][DIM]`.
pub(super) static mut AO: Buf = EMPTY_BUF;
/// Window KV projection staging `[m][HEAD_DIM]`.
pub(super) static mut KV: Buf = EMPTY_BUF;
/// Compressor KV staging `[m + 2][HEAD_DIM]`.
pub(super) static mut CK: Buf = EMPTY_BUF;
/// Compressor gate score staging `[m + 2][HEAD_DIM]`.
pub(super) static mut CS: Buf = EMPTY_BUF;
/// Compressor latent outputs `[m][HEAD_DIM]`.
pub(super) static mut LAT: Buf = EMPTY_BUF;
/// Indexer key projection staging `[m][IDX_DIM]`.
pub(super) static mut IK: Buf = EMPTY_BUF;
/// Indexer query projection staging `[m][IDX_HEADS * IDX_DIM]`.
pub(super) static mut QI: Buf = EMPTY_BUF;
/// Indexer head weight staging `[m][IDX_HEADS]`.
pub(super) static mut IW: Buf = EMPTY_BUF;
/// Indexer score tile buffer `[sc_rows][ctx]`.
pub(super) static mut SC: Buf = EMPTY_BUF;
/// Router logits buffer `[m][EXPERTS]` (per-pass).
pub(super) static mut GL: Buf = EMPTY_BUF;
/// Router top-k output buffer `[m][16]` (per-pass).
pub(super) static mut RT: Buf = EMPTY_BUF;
/// Predicted next-layer expert IDs buffer (per-pass).
pub(super) static mut PR: Buf = EMPTY_BUF;
/// Number of query rows held simultaneously in `SC`.
#[allow(non_upper_case_globals)]
pub(super) static mut sc_rows: c_int = 0;
/// Number of 32-bit words per prompt row in `CAND`.
#[allow(non_upper_case_globals)]
pub(super) static mut cand_words: c_int = 0;

/// Shared expert gate projection staging `[m][INTER]`.
pub(super) static mut SHG: Buf = EMPTY_BUF;
/// Shared expert up projection staging `[m][INTER]`.
pub(super) static mut SHU: Buf = EMPTY_BUF;
/// Shared expert SwiGLU hidden staging `[m][INTER]`.
pub(super) static mut SHH: Buf = EMPTY_BUF;
/// Shared expert output buffer `[m][DIM]` (per-pass).
pub(super) static mut SHO: Buf = EMPTY_BUF;
/// Token embedding staging buffer `[m][DIM]` in BF16 (per-pass).
pub(super) static mut EROW: Buf = EMPTY_BUF;
/// Quantized Engram code rows for layers 1 and 14 (per-pass).
pub(super) static mut EC: [Buf; 2] = [EMPTY_BUF; 2];
/// Quantized Engram scale rows for layers 1 and 14 (per-pass).
pub(super) static mut ES: [Buf; 2] = [EMPTY_BUF; 2];
/// Small-batch MoE expert hidden activations `[min(m, FEW) * TOPK * INTER]`.
pub(super) static mut MH: Buf = EMPTY_BUF;
/// Prefill grouped MoE tile descriptors (per-pass).
pub(super) static mut TILES: Buf = EMPTY_BUF;
/// Prefill pair-ordered token indices (per-pass).
pub(super) static mut PTOK: Buf = EMPTY_BUF;
/// Prefill pair-ordered routing weights (per-pass).
pub(super) static mut PW: Buf = EMPTY_BUF;
/// Prefill token-to-pair scatter index table (per-pass).
pub(super) static mut TP: Buf = EMPTY_BUF;
/// Prefill linear window key staging `[m + WINDOW][HEAD_DIM]` in BF16.
pub(super) static mut WIN: Buf = EMPTY_BUF;
/// Single-row and grouped MoE expert descriptor tables (per-pass).
pub(super) static mut ETAB: Buf = EMPTY_BUF;
/// Output vocabulary logits buffer `[FEW][VOCAB]` (per-pass).
#[allow(non_upper_case_globals)]
pub(super) static mut logits: Buf = EMPTY_BUF;
/// Prefill pair-ordered FP16 hidden activations for grouped MoE.
pub(super) static mut MHH: Buf = EMPTY_BUF;

/// DSpark captured hidden stream means `[WINDOW][3 * DIM]`.
pub(super) static mut MAINH: Buf = EMPTY_BUF;
/// DSpark projected hidden states `[WINDOW][DIM]`.
pub(super) static mut MXA: Buf = EMPTY_BUF;
/// DSpark normalized hidden states `[WINDOW][DIM]`.
pub(super) static mut MXN: Buf = EMPTY_BUF;
/// DSpark quantized hidden states `[WINDOW][DIM]`.
pub(super) static mut MXQ: Buf = EMPTY_BUF;
/// DSpark draft block residual streams `[BLOCK][HC][DIM]` in BF16.
pub(super) static mut DHS: Buf = EMPTY_BUF;
/// DSpark draft block hyper-connection mixes `[BLOCK][MIX]`.
pub(super) static mut DMF: Buf = EMPTY_BUF;
/// DSpark draft block sliding keys `[BLOCK][HEAD_DIM]` in BF16.
pub(super) static mut BLK: Buf = EMPTY_BUF;
/// DSpark draft block constant self-attention selection table.
pub(super) static mut DSEL: Buf = EMPTY_BUF;
/// DSpark logits `[BLOCK][VOCAB]`. After prefix selection, the target can reuse this
/// pass-local buffer for the current sparse attention keys and row IDs.
pub(super) static mut DLOG: Buf = EMPTY_BUF;
/// Per-pass base and draft IDs, followed by one confidence logit per draft.
pub(super) static mut DTOK: Buf = EMPTY_BUF;
/// Prefix chosen while the current pass still owns the proposal destination.
#[allow(non_upper_case_globals)]
pub(super) static mut prepared_width: Option<c_int> = None;
/// DSpark draft input embeddings `[BLOCK][DIM]` in BF16.
pub(super) static mut DEROW: Buf = EMPTY_BUF;

/// Residual-predicted FFN input row staging `[FEW][DIM]`.
pub(super) static mut XP: Buf = EMPTY_BUF;
/// Residual-predicted top `PREDICT` experts for route tracing.
pub(super) static mut PT: Buf = EMPTY_BUF;
/// Residual-predicted top `KEEP` experts per decode row (per-pass).
pub(super) static mut PC: Buf = EMPTY_BUF;
/// Lookahead predicted router logits buffer (per-pass).
pub(super) static mut GP: Buf = EMPTY_BUF;
/// Residual predicted router logits buffer (per-pass).
pub(super) static mut GPR: Buf = EMPTY_BUF;

/// Decoded attention scores `[FEW][HEADS][ATT_ROWS]`.
pub(super) static mut ASC: Buf = EMPTY_BUF;
/// Decoded attention chunk maxima `[FEW][ATT_CHUNKS][HEADS]`.
pub(super) static mut AMAX: Buf = EMPTY_BUF;
/// Decoded attention chunk partial sums `[FEW][ATT_CHUNKS][HEADS][514]`.
pub(super) static mut APART: Buf = EMPTY_BUF;
/// Per-layer batched attention target descriptors (per-pass).
pub(super) static mut ATGT: Buf = EMPTY_BUF;
/// Per-layer batched window write target descriptors (per-pass).
pub(super) static mut KWTGT: Buf = EMPTY_BUF;
/// GPU-side resident expert routing copies for post-sync telemetry (per-pass).
pub(super) static mut FAST_RT: Buf = EMPTY_BUF;
/// Indirect dispatch grid arguments for zero-sync grouped MoE (per-pass).
pub(super) static mut INDIRECT: Buf = EMPTY_BUF;
/// Global cached GPU virtual address tables `[CACHE_LAYERS][EXPERTS]`.
pub(super) static mut LAYER_ADDRS: Buf = EMPTY_BUF;
/// Slot-mapping generation at which each layer's `LAYER_ADDRS` slice was populated.
#[allow(non_upper_case_globals)]
pub(super) static mut layer_addr_gen: [u64; CACHE_LAYERS as usize] = [0; CACHE_LAYERS as usize];
/// Per-(row, slot) expert down-product partial sums `[FEW][DIM * 8]` (per-pass).
pub(super) static mut PARTS: Buf = EMPTY_BUF;

/// Compiled Metal compute pipeline indices for DeepSeek kernels.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mm_fp8: c_int = 0;
/// Pipeline ID for `mm_bf16`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mm_bf16: c_int = 0;
/// Pipeline ID for `mv_fp8`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mv_fp8: c_int = 0;
/// Pipeline ID for `mv_bf16`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mv_bf16: c_int = 0;
/// Pipeline ID for `mvm_fp8`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mvm_fp8: c_int = 0;
/// First FP8 projection width that computes two output rows per SIMD group.
pub(super) const WIDE_FIRST: c_int = 3;
/// Number of fixed widths through one full projection tile.
pub(super) const WIDE_COUNT: usize = (KERNEL_ROWS - WIDE_FIRST + 1) as usize;
/// Single and fused projections in order of increasing input width.
const WIDE_NAMES: [[&core::ffi::CStr; 2]; WIDE_COUNT] = [
    [c"mvm_fp8_w3", c"mvm_fp8_w3_3"],
    [c"mvm_fp8_w4", c"mvm_fp8_w4_3"],
    [c"mvm_fp8_w5", c"mvm_fp8_w5_3"],
    [c"mvm_fp8_w6", c"mvm_fp8_w6_3"],
    [c"mvm_fp8_w7", c"mvm_fp8_w7_3"],
    [c"mvm_fp8_w8", c"mvm_fp8_w8_3"],
];
/// Single and fused projection IDs indexed by input width, starting at three.
pub(super) static mut WIDE_FP8: [[c_int; 2]; WIDE_COUNT] = [[0; 2]; WIDE_COUNT];
/// Pipeline ID for `mvm_bf16`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mvm_bf16: c_int = 0;
/// Pipeline ID for `mv_fp8_3`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mv_fp8_3: c_int = 0;
/// Pipeline ID for `mv_bf16_3`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mv_bf16_3: c_int = 0;
/// Pipeline ID for `mvm_fp8_3`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mvm_fp8_3: c_int = 0;
/// Pipeline ID for `mvm_bf16_3`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mvm_bf16_3: c_int = 0;
/// Pipeline ID for `mv_fp8_hc_post`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mv_fp8_hc_post: c_int = 0;
/// Pipeline ID for `mvm_fp8_hc_post`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_mvm_fp8_hc_post: c_int = 0;
/// Pipeline ID for `moe_up`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_up: c_int = 0;
/// Pipeline ID for `moe_down`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_down: c_int = 0;
/// Pipeline ID for `moe_up_g`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_up_g: c_int = 0;
/// Pipeline ID for `moe_down_g`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_down_g: c_int = 0;
/// Pipeline ID for `moe_up_m`.
#[allow(non_upper_case_globals, dead_code)]
pub(super) static mut K_moe_up_m: c_int = 0;
/// Pipeline ID for `moe_up_m_q`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_up_m_q: c_int = 0;
/// Pipeline ID for `moe_down_m`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_down_m: c_int = 0;
/// Pipeline ID for `gg_gather`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_gg_gather: c_int = 0;
/// Pipeline ID for `gather_mxfp4`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_gather_mxfp4: c_int = 0;
/// Pipeline ID for `act_quant_mxfp4`.
#[allow(non_upper_case_globals, dead_code)]
pub(super) static mut K_act_quant_mxfp4: c_int = 0;
/// Pipeline ID for `moe_combine`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_combine: c_int = 0;
/// Pipeline ID for `moe_parts`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_parts: c_int = 0;
/// Pipeline ID for `moe_parts_m`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_moe_parts_m: c_int = 0;
/// Pipeline ID for `resolve_experts_row`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_resolve_experts_row: c_int = 0;
/// Pipeline ID for `resolve_expert_groups`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_resolve_expert_groups: c_int = 0;
/// Pipeline ID for `act_quant`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_act_quant: c_int = 0;
/// Pipeline ID for `embed`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_embed: c_int = 0;
/// Pipeline ID for `rmsnorm`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_rmsnorm: c_int = 0;
/// Pipeline ID for `hc_mix`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_hc_mix: c_int = 0;
/// Pipeline ID for `hc_pre_norm`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_hc_pre_norm: c_int = 0;
/// Pipeline ID for `hc_post`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_hc_post: c_int = 0;
/// Pipeline ID for `swiglu`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_swiglu: c_int = 0;
/// Pipeline ID for `kv_window`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_kv_window: c_int = 0;
/// Pipeline ID for `kv_window_batch`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_kv_window_batch: c_int = 0;
/// Pipeline ID for `compress`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_compress: c_int = 0;
/// Pipeline ID for `index_key`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_index_key: c_int = 0;
/// Pipeline ID for the selected attention keys and values.
#[allow(non_upper_case_globals)]
pub(super) static mut K_gather_selected_kv: c_int = 0;
/// Pipeline ID for `index_score`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_index_score: c_int = 0;
/// Pipeline ID for `index_topk`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_index_topk: c_int = 0;
/// Pipeline ID for `attend_scores`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attend_scores: c_int = 0;
/// Pipeline ID for `attend_values`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attend_values: c_int = 0;
/// Pipeline ID for `attend_combine`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attend_combine: c_int = 0;
/// Pipeline ID for `attend_scores_batch`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attend_scores_batch: c_int = 0;
/// Pipeline ID for `attend_values_batch`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attend_values_batch: c_int = 0;
/// Pipeline ID for `attend_combine_batch`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attend_combine_batch: c_int = 0;
/// Pipeline ID for `attn_out`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attn_out: c_int = 0;
/// Pipeline ID for `attn_out_batch`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attn_out_batch: c_int = 0;
/// Pipeline ID for `route`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_route: c_int = 0;
/// Pipeline ID for `engram_rows`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_engram_rows: c_int = 0;
/// Pipeline ID for `engram_gate`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_engram_gate: c_int = 0;
/// Pipeline ID for `copy_rows`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_copy_rows: c_int = 0;
/// Pipeline ID for `copy_keys`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_copy_keys: c_int = 0;
/// Pipeline ID for `attend_m`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_attend_m: c_int = 0;
/// Pipeline ID for `hc_mean`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_hc_mean: c_int = 0;
/// Pipeline ID for `markov`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_markov: c_int = 0;
/// Pipeline ID for the DSpark confidence projection.
#[allow(non_upper_case_globals)]
pub(super) static mut K_dspark_confidence: c_int = 0;
/// Pipeline ID for `argmax`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_argmax: c_int = 0;
/// Pipeline ID for `cand_topk`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_cand_topk: c_int = 0;
/// Pipeline ID for `x_bf16`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_x_bf16: c_int = 0;
/// Pipeline ID for `q_rope`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_q_rope: c_int = 0;
/// Pipeline ID for `vit_bias`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_bias: c_int = 0;
/// Pipeline ID for `vit_norm`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_norm: c_int = 0;
/// Pipeline ID for `vit_rope`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_rope: c_int = 0;
/// Pipeline ID for `vit_heads`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_heads: c_int = 0;
/// Pipeline ID for `vit_attn`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_attn: c_int = 0;
/// Pipeline ID for `vit_swiglu`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_swiglu: c_int = 0;
/// Pipeline ID for `vit_add`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_add: c_int = 0;
/// Pipeline ID for `vit_unfold`.
#[allow(non_upper_case_globals)]
pub(super) static mut K_vit_unfold: c_int = 0;

/// Resident dense backbone weight bytes observed at last load.
#[allow(non_upper_case_globals)]
pub(super) static mut dense_bytes: u64 = 0;
/// Minimum memory required for a full prompt pass observed at last load.
#[allow(non_upper_case_globals)]
pub(super) static mut required_bytes: u64 = 0;
/// Active sequence state bound to the current pass.
#[allow(non_upper_case_globals)]
pub(super) static mut active: *mut State = ptr::null_mut();
/// Empty parked state bound whenever an active state is freed or overwritten.
#[allow(non_upper_case_globals)]
pub(super) static mut parked: State = State::zeroed();
/// Active prefix snapshot capture state during prefill.
#[allow(non_upper_case_globals)]
pub(super) static mut prefix_capture: PrefixCapture = PrefixCapture::inactive();
/// Persistent staging buffer for DSpark taps during prefix capture.
#[allow(non_upper_case_globals)]
pub(super) static mut prefix_taps: Buf = EMPTY_BUF;
/// Persistent staging buffers for DSpark draft rings during prefix capture.
#[allow(non_upper_case_globals)]
pub(super) static mut prefix_drings: [Buf; DRAFTS as usize] = [EMPTY_BUF; DRAFTS as usize];

/// Per-layer GGUF expert kernel indices (`up == 0` means native MXFP4).
#[allow(non_upper_case_globals)]
pub(super) static mut gk: [GgKernels; LAYERS as usize] = [GgKernels::zeroed(); LAYERS as usize];
/// Routed expert cache handle.
#[allow(non_upper_case_globals)]
pub(super) static mut experts_store: *mut ExpertStore = ptr::null_mut();
/// Optional GGUF `Q6_K` output head replacing `head.w`.
#[allow(non_upper_case_globals)]
pub(super) static mut head_q6: Buf = EMPTY_BUF;
/// Independent SIMD groups per threadgroup for Q6_K packing and projection.
pub(super) const HEAD_SIMD_GROUPS: u32 = 8;
/// Reorders four raw Q6_K blocks into each tile of the in-memory head.
static mut PACK_Q6_HEAD: c_int = 0;
/// Q6_K vocabulary projection for each supported input width, indexed by width minus one.
pub(super) static mut Q6_HEAD: [c_int; KERNEL_ROWS as usize] = [0; KERNEL_ROWS as usize];

/// Allocated row capacity of the current pass's private work buffers.
#[allow(non_upper_case_globals)]
pub(super) static mut pass_work_rows: c_int = 0;
/// Active cooperative passes' shared workspace row demands.
#[allow(non_upper_case_globals)]
pub(super) static mut pass_work_demands: *mut PassWorkDemand = ptr::null_mut();
/// Active entry count in `pass_work_demands`.
#[allow(non_upper_case_globals)]
pub(super) static mut pass_work_demand_count: c_int = 0;
/// Allocated entry capacity of `pass_work_demands`.
#[allow(non_upper_case_globals)]
pub(super) static mut pass_work_demand_cap: c_int = 0;
/// Shared workspace row demand registered outside any cooperative pass.
#[allow(non_upper_case_globals)]
pub(super) static mut outer_work_demand: c_int = 0;

/// Cumulative per-phase decode timing buckets (seconds).
#[allow(non_upper_case_globals)]
pub(super) static mut phase_s: [c_double; PHASE_BUCKETS] = [0.0; PHASE_BUCKETS];
/// Pointer to the active state's 3-token normalized Engram history.
#[allow(non_upper_case_globals)]
pub(super) static mut history: *mut i32 = ptr::null_mut();
/// Saved 3-token Engram history before speculative verification.
#[allow(non_upper_case_globals)]
pub(super) static mut verify_history: [i32; HISTORY_LEN] = [0; HISTORY_LEN];

/// Per-layer flags set during `step_rows` when all 384 experts are resident and committed.
#[allow(non_upper_case_globals)]
pub(super) static mut step_layer_fast: [u8; LAYERS as usize] = [0; LAYERS as usize];
/// Per-row sequence states during `deepseek_decode_rows`.
#[allow(non_upper_case_globals)]
pub(super) static mut row_state: [*mut State; FEW as usize] = [ptr::null_mut(); FEW as usize];
/// Per-row sequence positions during `deepseek_decode_rows`.
#[allow(non_upper_case_globals)]
pub(super) static mut row_pos: [c_int; FEW as usize] = [0; FEW as usize];
/// Active multi-sequence row count (`0` for single-sequence passes).
#[allow(non_upper_case_globals)]
pub(super) static mut nrows: c_int = 0;
/// Sequence state whose rolling ring/cstate buffers are currently bound to `L`/`D`.
#[allow(non_upper_case_globals)]
pub(super) static mut bound: *const State = ptr::null();

/// Parallel batch-substitution state: current layer index.
#[allow(non_upper_case_globals)]
pub(super) static mut sub_layer: c_int = 0;
/// Parallel batch-substitution state: starting prompt row index.
#[allow(non_upper_case_globals)]
pub(super) static mut sub_row: c_int = 0;
/// Parallel batch-substitution state: pass index (`0` collect required reads, `1` apply).
#[allow(non_upper_case_globals)]
pub(super) static mut sub_pass: c_int = 0;
/// Per-row replacement counts written to disjoint indices by parallel workers.
#[allow(non_upper_case_globals)]
pub(super) static mut sub_count: [c_int; MB as usize] = [0; MB as usize];
/// Atomic per-expert read flags set during pass 0 of `substitute_batch`.
pub(super) static SUB_READ: [AtomicU8; EXPERTS as usize] =
    [const { AtomicU8::new(0) }; EXPERTS as usize];

/// Individual experts held by the active pass's open GPU work.
#[allow(non_upper_case_globals)]
pub(super) static mut held: HeldExperts = HeldExperts::zeroed();
/// Bitmask of cache layers held via `expert_store_hold_layer` by the active pass.
#[allow(non_upper_case_globals)]
pub(super) static mut held_layers: u64 = 0;

/// Latest decoded row routed expert IDs for live route inspection.
#[allow(non_upper_case_globals)]
pub(super) static mut route_id: [[[u16; TOPK as usize]; LAYERS as usize]; FEW as usize] =
    [[[0; TOPK as usize]; LAYERS as usize]; FEW as usize];
/// Latest decoded row routed expert origin codes (`0` mem, `1` ahead, `2` late, `3` sub, `4` ssd).
#[allow(non_upper_case_globals)]
pub(super) static mut route_from: [[[u8; TOPK as usize]; LAYERS as usize]; FEW as usize] =
    [[[0; TOPK as usize]; LAYERS as usize]; FEW as usize];
/// Step counters marking which layers ran for each decoded row.
#[allow(non_upper_case_globals)]
pub(super) static mut route_step: [[u64; LAYERS as usize]; FEW as usize] =
    [[0; LAYERS as usize]; FEW as usize];
/// Monotonic counter incremented on every `step_rows` invocation.
#[allow(non_upper_case_globals)]
pub(super) static mut route_steps: u64 = 0;

/// Configured maximum prompt chunk rows processed in one prefill call.
#[allow(non_upper_case_globals)]
pub(super) static mut prefill_chunk: c_int = CHUNK;
/// Registered vision encoder weights.
#[allow(non_upper_case_globals)]
pub(super) static mut vit: VitState = VitState::zeroed();
/// Borrowed prompt image descriptors set by `deepseek_set_prefill_images`.
#[allow(non_upper_case_globals)]
pub(super) static mut imgs: *const Media = ptr::null();
/// Number of image descriptors in `imgs`.
#[allow(non_upper_case_globals)]
pub(super) static mut nimgs: c_int = 0;

/// Non-zero once `deepseek_state_new` has claimed `deepseek_load`'s initial state.
#[allow(non_upper_case_globals)]
pub(super) static mut taken: c_int = 0;
/// Saved byte sizes of each backbone layer's window ring buffer.
#[allow(non_upper_case_globals)]
pub(super) static mut state_rings: [usize; LAYERS as usize] = [0; LAYERS as usize];
/// Saved byte sizes of each KV source layer's compressor row buffer.
#[allow(non_upper_case_globals)]
pub(super) static mut state_compressors: [usize; LAYERS as usize] = [0; LAYERS as usize];
/// Saved byte sizes of each draft stage's window ring buffer.
#[allow(non_upper_case_globals)]
pub(super) static mut state_drafts: [usize; DRAFTS as usize] = [0; DRAFTS as usize];
/// Total byte length of one packed 256-token KV page across all KV sources.
#[allow(non_upper_case_globals)]
pub(super) static mut kv_page_bytes: usize = 0;
/// Checkpoint `eos_token_id` parsed during `DeepSeekModel::open` (`-1` before load).
#[allow(non_upper_case_globals)]
pub(super) static mut end_token: c_int = -1;

/// Thread-owned FP32 conversion scratch used by `stream_floats` for dumps.
#[allow(non_upper_case_globals)]
static mut stream_float_buf: *mut f32 = ptr::null_mut();
/// Element capacity of `stream_float_buf`.
#[allow(non_upper_case_globals)]
static mut stream_float_cap: usize = 0;

/// Returns a raw pointer to backbone layer `l`.
#[inline(always)]
pub(super) fn layer_ptr(l: c_int) -> *mut Layer {
    // SAFETY: Caller passes `0 <= l < LAYERS`.
    unsafe { (&raw mut L).cast::<Layer>().add(l as usize) }
}

/// Returns a raw pointer to DSpark draft stage `d`.
#[inline(always)]
pub(super) fn draft_ptr(d: c_int) -> *mut Layer {
    // SAFETY: Caller passes `0 <= d < DRAFTS`.
    unsafe { (&raw mut D).cast::<Layer>().add(d as usize) }
}

/// Returns a raw pointer to `gk[l]`.
#[inline(always)]
pub(super) fn gk_ptr(l: c_int) -> *mut GgKernels {
    // SAFETY: Caller passes `0 <= l < LAYERS`.
    unsafe { (&raw mut gk).cast::<GgKernels>().add(l as usize) }
}

/// Returns a copy of the active [`DeepSeekOptions`] union variant.
#[inline(always)]
pub(super) unsafe fn ds_opt() -> DeepSeekOptions {
    // SAFETY: DeepSeek only reads the `deepseek` variant of `opt.family`.
    unsafe { opt.family.deepseek }
}

/// Returns the engine counters of the current pass.
#[inline(always)]
pub(super) unsafe fn expert_stats() -> *mut ExpertStoreCounts {
    // SAFETY: Caller ensures `experts_store` is initialized (or hooked in tests).
    unsafe { ops::expert_store_counts(experts_store) }
}

/// Returns byte size of the pointee type without dereferencing `p`.
const fn ptr_pointee_size<T>(_: *mut T) -> usize {
    size_of::<T>()
}

/// Builds a [`PassVariable`] descriptor from a `static mut` identifier without taking a reference.
macro_rules! pass_var {
    ($var:ident) => {{
        let p = &raw mut $var;
        PassVariable {
            address: p.cast::<c_void>(),
            bytes: ptr_pointee_size(p),
        }
    }};
}

/// Returns the per-pass variable descriptors swapped on cooperative pass switches.
pub(super) fn pass_own_vars() -> [PassVariable; PASS_OWN_COUNT] {
    [
        pass_var!(verifying),
        pass_var!(prompt_pass),
        pass_var!(prefill_prune_active),
        pass_var!(prefill_prune_end),
        pass_var!(ced_first),
        pass_var!(ced_active),
        pass_var!(ced_compact),
        pass_var!(forward_info),
        pass_var!(bounded),
        pass_var!(bounded_first),
        pass_var!(replay_keep),
        pass_var!(request_rows),
        pass_var!(pass_work_rows),
        pass_var!(active),
        pass_var!(prefix_capture),
        pass_var!(history),
        pass_var!(row_state),
        pass_var!(row_pos),
        pass_var!(nrows),
        pass_var!(replay_first),
        pass_var!(replaying),
        pass_var!(verify_history),
        pass_var!(all_logits),
        pass_var!(nimgs),
        pass_var!(imgs),
        pass_var!(held),
        pass_var!(held_layers),
        pass_var!(step_layer_fast),
        pass_var!(HS),
        pass_var!(MF),
        pass_var!(SEL),
        pass_var!(CAND),
        pass_var!(IMG),
        pass_var!(EC),
        pass_var!(ES),
        pass_var!(H1),
        pass_var!(XQ),
        pass_var!(SHO),
        pass_var!(MH),
        pass_var!(RT),
        pass_var!(GL),
        pass_var!(GP),
        pass_var!(PR),
        pass_var!(PC),
        pass_var!(ETAB),
        pass_var!(SCALE_LAYER),
        pass_var!(LAYER_ADDRS),
        pass_var!(layer_addr_gen),
        pass_var!(ATGT),
        pass_var!(KWTGT),
        pass_var!(FAST_RT),
        pass_var!(INDIRECT),
        pass_var!(PARTS),
        pass_var!(logits),
        pass_var!(EROW),
        pass_var!(TILES),
        pass_var!(PTOK),
        pass_var!(PW),
        pass_var!(TP),
        pass_var!(MAINH),
        pass_var!(MXA),
        pass_var!(MXN),
        pass_var!(MXQ),
        pass_var!(DHS),
        pass_var!(DMF),
        pass_var!(BLK),
        pass_var!(DSEL),
        pass_var!(DLOG),
        pass_var!(DTOK),
        pass_var!(prepared_width),
        pass_var!(DEROW),
        pass_var!(GPR),
        pass_var!(event),
        pass_var!(last_committed),
    ]
}

/// Returns the owning descriptors of the resizable layer workspace.
pub(super) fn work_buffer_ptrs() -> [*mut Buf; WORK_BUF_COUNT] {
    [
        &raw mut H1,
        &raw mut MA,
        &raw mut PART,
        &raw mut X,
        &raw mut XQ,
        &raw mut QA,
        &raw mut QR,
        &raw mut QRQ,
        &raw mut Q,
        &raw mut O,
        &raw mut OA,
        &raw mut AO,
        &raw mut KV,
        &raw mut CK,
        &raw mut CS,
        &raw mut LAT,
        &raw mut IK,
        &raw mut QI,
        &raw mut IW,
        &raw mut SC,
        &raw mut GL,
        &raw mut GP,
        &raw mut RT,
        &raw mut PR,
        &raw mut SHG,
        &raw mut SHU,
        &raw mut SHH,
        &raw mut SHO,
        &raw mut EROW,
        &raw mut MH,
        &raw mut TILES,
        &raw mut MHH,
        &raw mut XB,
        &raw mut PTOK,
        &raw mut PW,
        &raw mut TP,
        &raw mut WIN,
    ]
}

/// Returns pointers to the per-pass temporary workspace buffers.
fn pass_work_buffer_ptrs() -> [*mut Buf; PASS_WORK_BUF_COUNT] {
    [
        &raw mut H1,
        &raw mut XQ,
        &raw mut SHO,
        &raw mut MH,
        &raw mut RT,
        &raw mut GL,
        &raw mut GP,
        &raw mut PR,
        &raw mut EROW,
        &raw mut TILES,
        &raw mut PTOK,
        &raw mut PW,
        &raw mut TP,
    ]
}

/// Returns pointers to the per-pass fixed-size buffers copied on `deepseek_pass_begin`.
fn pass_fixed_buffer_ptrs() -> [*mut Buf; PASS_FIXED_BUF_COUNT] {
    [
        &raw mut PC,
        &raw mut GPR,
        &raw mut ETAB,
        &raw mut SCALE_LAYER,
        &raw mut LAYER_ADDRS,
        &raw mut ATGT,
        &raw mut KWTGT,
        &raw mut FAST_RT,
        &raw mut INDIRECT,
        &raw mut PARTS,
        &raw mut logits,
        &raw mut MAINH,
        &raw mut MXA,
        &raw mut MXN,
        &raw mut MXQ,
        &raw mut DHS,
        &raw mut DMF,
        &raw mut BLK,
        &raw mut DSEL,
        &raw mut DLOG,
        &raw mut DTOK,
        &raw mut DEROW,
    ]
}

/// Returns pointers to the 9 per-pass request-wide buffers.
pub(super) fn pass_request_buffer_ptrs() -> [*mut Buf; PASS_REQUEST_BUF_COUNT] {
    // SAFETY: Computing element raw pointers inside static arrays `EC` and `ES`.
    unsafe {
        let ec = (&raw mut EC).cast::<Buf>();
        let es = (&raw mut ES).cast::<Buf>();
        [
            &raw mut HS,
            &raw mut MF,
            &raw mut SEL,
            &raw mut CAND,
            &raw mut IMG,
            ec,
            ec.add(1),
            es,
            es.add(1),
        ]
    }
}

/// Returns whether workspace buffer pointer `b` belongs to the per-pass subset.
fn is_pass_work(b: *const Buf) -> bool {
    pass_work_buffer_ptrs()
        .iter()
        .any(|&p| ptr::eq(p.cast_const(), b))
}

/// Returns the active rewind margin: `max(REWIND, opt.draft, opt.lookup)`.
#[inline]
pub(super) unsafe fn replay_margin() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    unsafe { REWIND.max(opt.draft).max(opt.lookup) }
}

/// Returns the row capacity of each sliding-window ring (`WINDOW + replay_margin()`).
#[inline]
pub(super) unsafe fn ring_rows() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    WINDOW + unsafe { replay_margin() }
}

/// Returns the pending compressor row count (`32` when `replay_margin() + 2 > 16`, else `16`).
#[inline]
pub(super) unsafe fn pending_rows() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    if unsafe { replay_margin() } + 2 > MIN_PENDING_ROWS {
        WIDE_PENDING_ROWS
    } else {
        MIN_PENDING_ROWS
    }
}

/// Returns the minimum workspace row count that serves decode, verify, and batch steps.
#[inline]
pub(super) unsafe fn small_work_rows() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    (unsafe { replay_margin() } + 1).max(BATCH_ROWS)
}

/// Returns whether `m` rows execute on the decode/verify vector-matrix kernels.
#[inline]
pub(super) unsafe fn small_rows(m: c_int) -> bool {
    // SAFETY: Single engine thread reads `prompt_pass` and `verifying`.
    unsafe { prompt_pass == 0 && (m <= BATCH_ROWS || (verifying != 0 && m <= VERIFY_DRAFTS + 1)) }
}

/// Returns the compressed KV row byte width under the active packing option.
#[inline]
pub(super) unsafe fn comp_row_bytes() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    if unsafe { ds_opt().packed_state_rows } != 0 {
        PACKED_COMP_ROW_BYTES
    } else {
        HEAD_DIM * 2
    }
}

/// Returns the index key row byte width under the active packing option.
#[inline]
pub(super) unsafe fn key_row_bytes() -> c_int {
    // SAFETY: Single engine thread reads `opt`.
    if unsafe { ds_opt().packed_state_rows } != 0 {
        PACKED_KEY_ROW_BYTES
    } else {
        IDX_DIM * 2
    }
}

/// Opens a concurrent encoder for prefill and multi-chunk verify, or serial for small decode.
#[inline]
pub(super) unsafe fn begin_ds_cmd(m: c_int) -> GpuCommandBuffer {
    // SAFETY: Single engine thread manages GPU handle and mode flags.
    unsafe {
        if !small_rows(m) || m > KERNEL_ROWS {
            ops::gpu_begin_concurrent(gpu)
        } else {
            ops::gpu_begin(gpu)
        }
    }
}

/// Opens a detached command buffer matching the encoder mode of [`begin_ds_cmd`].
#[inline]
pub(super) unsafe fn begin_ds_detached(m: c_int) -> GpuCommandBuffer {
    // SAFETY: Single engine thread manages GPU handle and mode flags.
    unsafe {
        if !small_rows(m) || m > KERNEL_ROWS {
            ops::gpu_begin_detached_concurrent(gpu)
        } else {
            ops::gpu_begin_detached(gpu)
        }
    }
}

/// Allocates a resident GPU buffer of `size` bytes counted in `work_slot`.
pub(super) unsafe fn resident_alloc(size: usize) -> Buf {
    // SAFETY: Allocates in `work_slot`, marks resident, and commits residency sets.
    unsafe {
        let b = ops::gpu_alloc(gpu, work_slot, size);
        ops::gpu_set_resident(&raw const b, 1);
        ops::gpu_commit_residency(gpu);
        b
    }
}

/// Allocates a resident GPU buffer of `size` bytes counted in `state_slot`.
pub(super) unsafe fn state_alloc(size: usize) -> Buf {
    // SAFETY: Allocates in `state_slot`, marks resident, and commits residency sets.
    unsafe {
        let b = ops::gpu_alloc(gpu, &raw mut state_slot, size);
        ops::gpu_set_resident(&raw const b, 1);
        ops::gpu_commit_residency(gpu);
        b
    }
}

/// Allocates a zero-initialized resident workspace GPU buffer of `n` bytes.
pub(super) unsafe fn zeros(n: usize) -> Buf {
    // SAFETY: `resident_alloc` yields at least `n` writable bytes when `n > 0`.
    unsafe {
        let b = resident_alloc(n);
        if n > 0 {
            ptr::write_bytes(b.ptr, 0, n);
        }
        b
    }
}

/// Allocates a zero-initialized resident state GPU buffer of `bytes` bytes.
pub(super) unsafe fn kv_zeros(bytes: usize) -> Buf {
    // SAFETY: `state_alloc` yields at least `bytes` writable bytes when `bytes > 0`.
    unsafe {
        let b = state_alloc(bytes);
        if bytes > 0 {
            ptr::write_bytes(b.ptr, 0, bytes);
        }
        b
    }
}

/// Commits command buffer `c` and records its sequence number for the running pass.
pub(super) unsafe fn model_commit(c: *mut GpuCommandBuffer) {
    // SAFETY: Caller supplies an active uncommitted command buffer `c`.
    unsafe {
        last_committed = (*c).number;
        ops::gpu_commit(c);
    }
}

/// Readiness predicate checking whether command buffer sequence `number` finished.
unsafe extern "C" fn committed_finished(number: *mut c_void) -> c_int {
    // SAFETY: `number` carries the command buffer sequence number as pointer bits.
    unsafe { ops::gpu_has_finished(gpu, number as usize as u64) }
}

/// Blocking callback waiting until command buffer sequence `number` finishes.
unsafe extern "C" fn committed_wait(number: *mut c_void) {
    // SAFETY: `number` carries the command buffer sequence number as pointer bits.
    unsafe { gpu_wait_until_finished(gpu, number as usize as u64) };
}

/// Waits for committed GPU work of the active pass, yielding inside a cooperative pass.
pub(super) unsafe fn model_sync() {
    // SAFETY: Single engine thread executes pass scheduling and GPU synchronization.
    unsafe {
        if pass_current().is_null() {
            ops::gpu_sync(gpu);
            return;
        }
        if last_committed != 0 {
            let wait = PassWait {
                ready: Some(committed_finished),
                block: Some(committed_wait),
                context: last_committed as usize as *mut c_void,
                kind: PASS_WAIT_GPU,
                notify: None,
            };
            pass_wait(&raw const wait);
        }
        ops::gpu_check_finished(gpu);
    }
}

/// Readiness predicate checking whether a GPU shared event reached its target value.
unsafe extern "C" fn signal_ready(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to a live `SignalWait` on the suspended pass's stack.
    unsafe {
        let wait = &*context.cast::<SignalWait>();
        ops::gpu_has_signaled(wait.event, wait.value)
    }
}

/// Blocking callback waiting until a GPU shared event reaches its target value.
unsafe extern "C" fn signal_block(context: *mut c_void) {
    // SAFETY: `context` points to a live `SignalWait`.
    unsafe {
        let wait = &*context.cast::<SignalWait>();
        ops::gpu_wait_signal(wait.event, wait.value);
    }
}

/// Waits until the running pass's shared GPU event signals `value`, yielding inside a pass.
pub(super) unsafe fn model_wait_signal(value: u64) {
    // SAFETY: `wait` stays alive on this stack across `pass_wait`.
    unsafe {
        let mut wait = SignalWait { event, value };
        if !pass_current().is_null() {
            let desc = PassWait {
                ready: Some(signal_ready),
                block: Some(signal_block),
                context: (&raw mut wait).cast::<c_void>(),
                kind: PASS_WAIT_GPU,
                notify: None,
            };
            pass_wait(&raw const desc);
        } else {
            signal_block((&raw mut wait).cast::<c_void>());
        }
    }
}

/// Spins the GPU clock keeper for `seconds` when no peer passes share the GPU.
pub(super) unsafe fn keep_clock(seconds: c_double) {
    // SAFETY: Single engine thread reads `other_passes` and `clock_keeper`.
    unsafe {
        if other_passes <= 0 {
            ops::gpu_keep_clock_up(clock_keeper, seconds);
        }
    }
}

/// Aborts if a cooperative pass attempts to yield with an uncommitted in-queue command buffer.
pub(super) unsafe extern "C" fn before_yield() {
    // SAFETY: Queries live `gpu` handle.
    unsafe {
        if gpu_count_uncommitted_in_queue(gpu) != 0 {
            die_msg("a pass yields with a command buffer open in the queue");
        }
    }
}

/// Expands `count` BF16 stream entries from `b` starting at `first` into FP32 dump scratch.
pub(super) unsafe fn stream_floats(b: *const Buf, first: usize, count: usize) -> *const f32 {
    // SAFETY: Single engine thread owns `stream_float_buf`; caller guarantees `b` range.
    unsafe {
        if count > stream_float_cap {
            if !stream_float_buf.is_null() {
                memory_host_free(work_slot, stream_float_buf.cast::<c_void>());
            }
            stream_float_buf =
                memory_host_alloc_required(work_slot, count * size_of::<f32>()).cast::<f32>();
            stream_float_cap = count;
        }
        let source = (*b).ptr.cast::<u16>().add(first);
        for i in 0..count {
            let bits = u32::from(*source.add(i)) << 16;
            *stream_float_buf.add(i) = f32::from_bits(bits);
        }
        stream_float_buf.cast_const()
    }
}

/// Looks up tensor `name` in `index`, exiting if absent.
pub(super) unsafe fn get_tensor(index: *const TensorIndex, name: &str) -> SafetensorsTensor {
    let cname = CString::new(name).unwrap_or_else(|_| die_msg("invalid tensor name"));
    // SAFETY: Passes literal `%s` format string with a valid NUL-terminated name.
    unsafe { tensor_index_get(index, c"%s".as_ptr(), cname.as_ptr()) }
}

/// Returns whether tensor `name` exists in `index`.
pub(super) unsafe fn has_tensor(index: *const TensorIndex, name: &str) -> bool {
    let cname = CString::new(name).unwrap_or_else(|_| die_msg("invalid tensor name"));
    // SAFETY: Passes literal `%s` format string with a valid NUL-terminated name.
    unsafe { tensor_index_has(index, c"%s".as_ptr(), cname.as_ptr()) != 0 }
}

/// Registers raw aligned tensor `tensor` in the current `weight_group`.
pub(super) unsafe fn load_buf(target: *mut Buf, tensor: SafetensorsTensor) {
    // SAFETY: Caller supplies a stable target `Buf` pointer.
    unsafe { weight_group_add_tensor(weight_group, target, to_weight_tensor(tensor), 1) };
}

/// Registers an FP32 vector converted from `tensor` in the current `weight_group`.
pub(super) unsafe fn load_vec(target: *mut Buf, tensor: SafetensorsTensor) {
    // SAFETY: Caller supplies a stable target `Buf` pointer.
    unsafe { weight_group_add_vector(weight_group, target, to_weight_tensor(tensor), 0.0, 0) };
}

/// Registers linear projection `stem.weight` (and `stem.scale` for FP8) in `weight_group`.
pub(super) unsafe fn load_lin(line: *mut Lin, stem: &str) {
    // SAFETY: Caller supplies a stable `Lin` pointer and live `checkpoint`.
    unsafe {
        let tensor = get_tensor(checkpoint, &format!("{stem}.weight"));
        *line = Lin {
            w: EMPTY_BUF,
            s: EMPTY_BUF,
            n: tensor.shape[0] as c_int,
            k: tensor.shape[1] as c_int,
            group: 0,
        };
        load_buf(&raw mut (*line).w, tensor);
        if tensor.dtype == c_int::from(b'8') {
            let scale = get_tensor(checkpoint, &format!("{stem}.scale"));
            load_buf(&raw mut (*line).s, scale);
        }
    }
}

/// Populates native checkpoint MXFP4 spans for every layer without GGUF overrides.
pub(super) unsafe fn deepseek_mxfp4_spans(index: *const TensorIndex) {
    // SAFETY: Writes into `expert_span` and `expert_spans` within `CACHE_LAYERS x EXPERTS`.
    unsafe {
        let spans_ptr = (&raw mut expert_spans).cast::<c_int>();
        let table_ptr =
            (&raw mut expert_span).cast::<[[FileSpan; EXPERT_SPANS]; EXPERTS as usize]>();
        for l in 0..CACHE_LAYERS {
            let lu = l as usize;
            if *spans_ptr.add(lu) != 0 {
                continue;
            }
            let count = if l < LAYERS { EXPERTS } else { DRAFT_EXPERTS };
            for e in 0..count {
                let (w_name, s_name) = if l < LAYERS {
                    (
                        format!("layers.{l}.ffn.experts.{e}.w1.weight"),
                        format!("layers.{l}.ffn.experts.{e}.w1.scale"),
                    )
                } else {
                    let stage = l - LAYERS;
                    (
                        format!("mtp.{stage}.ffn.experts.{e}.w1.weight"),
                        format!("mtp.{stage}.ffn.experts.{e}.w1.scale"),
                    )
                };
                let w = get_tensor(index, &w_name);
                let s = get_tensor(index, &s_name);
                let entry = (*table_ptr.add(lu)).as_mut_ptr().add(e as usize);
                (*entry)[0] = FileSpan {
                    fd: w.fd,
                    off: w.off,
                    len: u64::from(EXPERT_W),
                };
                (*entry)[1] = FileSpan {
                    fd: s.fd,
                    off: s.off,
                    len: u64::from(EXPERT_S),
                };
                if e == count - 1 {
                    *spans_ptr.add(lu) = 2;
                }
            }
        }
    }
}

/// Creates DeepSeek's routed expert store covering backbone and DSpark stage layers.
///
/// # Safety
/// The owning engine thread must supply a live GPU and initialized expert span tables.
pub(super) unsafe fn deepseek_expert_store_new(model_gpu: *mut Gpu) -> *mut ExpertStore {
    let layout = ExpertLayout {
        layers: CACHE_LAYERS,
        scored_layers: LAYERS,
        experts: EXPERTS,
        chosen: TOPK,
        stage_experts: DRAFT_EXPERTS,
        parts: EXPERT_SPANS as c_int,
        span: (&raw const expert_span).cast::<FileSpan>(),
        spans: (&raw const expert_spans).cast::<c_int>(),
        extra: 0,
        transform: None,
        context: ptr::null_mut(),
    };
    // SAFETY: The span tables are static and the new store has no readers yet.
    unsafe {
        let store = expert_store_new(model_gpu, &raw const layout);
        let exact = ds_opt().substitute <= 0.0;
        // Three times the recent credit follows changes in expert demand while retaining older hits.
        const EXACT_RECENT_WEIGHT: f64 = 3.0;
        let recent_weight = if exact { EXACT_RECENT_WEIGHT } else { 1.0 };
        crate::engine::expert_store::enable_streamed_decode(store, recent_weight);
        if exact && !ds_opt().experts.is_null() {
            crate::engine::expert_store::use_layer_sized_prefill(store);
        }
        if exact && opt.draft != 0 {
            crate::engine::expert_store::pin_stages_on_use(store);
        }
        store
    }
}

/// A matrix's first expert and the quantization used for each subsequent expert.
struct GgufMatrix {
    /// The first expert's bytes. Every expert in this matrix has this length.
    first: FileSpan,
    /// Index of the kernels for this matrix's ggml format.
    code: usize,
}

/// A checked GGUF directory with its descriptors open until validation or installation ends.
struct GgufExperts {
    /// Owns the descriptors referenced by the matrix and output spans.
    files: GgufFiles,
    /// Gate, up and down projections in each backbone layer.
    layers: Vec<[GgufMatrix; EXPERT_SPANS]>,
    /// Optional quantized output projection.
    output: Option<FileSpan>,
}

/// Checks all routed projections and the optional output head without touching the GPU.
fn read_gguf_experts(path: &CStr) -> Result<GgufExperts, String> {
    let files = GgufFiles::open(path)?;
    let path = path.to_string_lossy();
    // The store needs the size of one matrix and a checked extent for all copies.
    let matrix_span = |t: GgufTensor, name: &str, count: u64| -> Result<FileSpan, String> {
        let len = matrix_bytes(t.ggml_type, t.ne[0], t.ne[1])
            .ok_or_else(|| format!("{path}: invalid matrix size for {name}"))?;
        if count.checked_mul(len).is_none_or(|total| !t.fits(total)) {
            return Err(format!("{path}: {name} extends past end of file"));
        }
        Ok(FileSpan {
            fd: t.fd,
            off: t.off,
            len,
        })
    };
    let mut layers = Vec::with_capacity(LAYERS as usize);
    for l in 0..LAYERS {
        let matrix = |mat: &str, input: c_int, output: c_int| {
            let name = format!("blk.{l}.ffn_{mat}_exps.weight");
            let t = files
                .find(name.as_bytes())
                .ok_or_else(|| format!("{path}: no tensor {name}"))?;
            let Some(code) = GG_CODE_SPECS
                .iter()
                .position(|g| g.ggml_type == t.ggml_type)
            else {
                return Err(format!(
                    "{path}: {name} is in ggml type {}, which this engine does not decode",
                    t.ggml_type
                ));
            };
            if t.ne != [input as u64, output as u64, EXPERTS as u64, 0] {
                return Err(format!(
                    "{path}: {name} is not [{input}, {output}, {EXPERTS}]"
                ));
            }
            Ok(GgufMatrix {
                first: matrix_span(t, &name, EXPERTS as u64)?,
                code,
            })
        };
        let gate = matrix("gate", DIM, INTER)?;
        let up = matrix("up", DIM, INTER)?;
        if gate.code != up.code {
            return Err(format!(
                "{path}: layer {l}'s gate and up projections use different formats"
            ));
        }
        layers.push([gate, up, matrix("down", INTER, DIM)?]);
    }

    let output = if let Some(t) = files.find(b"output.weight")
        && t.ggml_type == GG_Q6_K
        && t.ne == [DIM as u64, VOCAB as u64, 0, 0]
    {
        Some(matrix_span(t, "output.weight", 1)?)
    } else {
        None
    };
    Ok(GgufExperts {
        files,
        layers,
        output,
    })
}

/// Validates a GGUF expert override for the server and closes all temporary files.
pub fn validate_gguf_experts(path: &CStr) -> Result<(), String> {
    read_gguf_experts(path).map(drop)
}

/// Converts a newly loaded output head in place. Both layouts have the
/// same byte count, so the registered weight size and file span stay valid.
///
/// # Safety
/// The loading thread owns the pinned backbone. The descriptor is the
/// complete, validated Q6_K output matrix with no pending readers.
pub(super) unsafe fn pack_q6_head() {
    /// Four Q6_K blocks of 256 weights each are read by one SIMD group.
    const ELEMENTS: u32 = 4 * 256;
    const _: () = assert!((DIM as u32).is_multiple_of(ELEMENTS));
    // The widest projection writes two vocabulary rows per SIMD group.
    const _: () = assert!((VOCAB as u32).is_multiple_of(2 * HEAD_SIMD_GROUPS));
    // SAFETY: The group is pinned until this dispatch completes. The
    // aligned read populated exactly the payload beginning at Buf.off.
    unsafe {
        let b = &raw mut head_q6;
        let bytes =
            matrix_bytes(GG_Q6_K, DIM as u64, VOCAB as u64).expect("whole Q6_K blocks") as usize;
        let offset = (*b).off as usize;
        assert!(offset + bytes <= (*b).size);
        if !offset.is_multiple_of(size_of::<u32>()) {
            // The new planes use word loads, even for files with weaker alignment.
            ptr::copy((*b).ptr.add(offset), (*b).ptr, bytes);
            (*b).off = 0;
        }
        let groups = (DIM as u32 / ELEMENTS) * (VOCAB as u32 / HEAD_SIMD_GROUPS);
        let mut command = ops::gpu_begin(gpu);
        ops::gpu_select_kernel(&raw mut command, PACK_Q6_HEAD);
        ops::gpu_bind_buffer(&raw mut command, 0, b, 0);
        ops::gpu_run_kernel(
            &raw mut command,
            [groups, 1, 1],
            [HEAD_SIMD_GROUPS * 32, 1, 1],
        );
        ops::gpu_commit(&raw mut command);
        ops::gpu_sync(gpu);
    }
}

/// Installs the GGUF backbone and optional Q6_K head. Draft stages keep their native weights.
unsafe fn gguf_experts(path: *const c_char) {
    // SAFETY: The caller supplies a valid NUL-terminated path and initialized GPU and weights.
    unsafe {
        let GgufExperts {
            files,
            layers,
            output,
        } = read_gguf_experts(CStr::from_ptr(path)).unwrap_or_else(|error| die_msg(&error));
        K_gg_gather = gpu_find_kernel(gpu, c"gg_gather".as_ptr());
        let spans_ptr = (&raw mut expert_spans).cast::<c_int>();
        let table_ptr =
            (&raw mut expert_span).cast::<[[FileSpan; EXPERT_SPANS]; EXPERTS as usize]>();
        for (l, matrices) in layers.iter().enumerate() {
            for (k, mat) in matrices.iter().enumerate() {
                for e in 0..EXPERTS as usize {
                    let entry = (*table_ptr.add(l)).as_mut_ptr().add(e);
                    (*entry)[k] = FileSpan {
                        off: mat.first.off + (e as u64) * mat.first.len,
                        ..mat.first
                    };
                }
            }
            *spans_ptr.add(l) = matrices.len() as c_int;
            let g = gk_ptr(l as c_int);
            let [up, _, up_g, _, up_m, _] = GG_CODE_SPECS[matrices[0].code].kernels;
            let [_, down, _, down_g, _, down_m] = GG_CODE_SPECS[matrices[2].code].kernels;
            (*g).up = gpu_find_kernel(gpu, up.as_ptr());
            (*g).down = gpu_find_kernel(gpu, down.as_ptr());
            (*g).up_g = gpu_find_kernel(gpu, up_g.as_ptr());
            (*g).down_g = gpu_find_kernel(gpu, down_g.as_ptr());
            (*g).up_m = gpu_find_kernel(gpu, up_m.as_ptr());
            (*g).down_m = gpu_find_kernel(gpu, down_m.as_ptr());
        }

        if let Some(h) = output {
            weight_group_remove(core_weights, &raw mut head.w);
            weight_group_add_tensor(
                core_weights,
                &raw mut head_q6,
                WeightTensor {
                    fd: h.fd,
                    off: h.off,
                    size: h.len,
                    dtype: 0,
                    shape: [0; 5],
                    ndim: 0,
                },
                1,
            );
            PACK_Q6_HEAD = gpu_find_kernel(gpu, c"gg_pack_head".as_ptr());
            let names = [
                c"gg_head1",
                c"gg_head2",
                c"gg_head3",
                c"gg_head4",
                c"gg_head5",
                c"gg_head6",
                c"gg_head7",
                c"gg_head8",
            ];
            Q6_HEAD = names.map(|name| gpu_find_kernel(gpu, name.as_ptr()));
        }
        // The process keeps one registered DeepSeek checkpoint across idle unloads.
        files.keep_descriptors(|fd| {
            output.is_some_and(|h| h.fd == fd) || layers.iter().flatten().any(|m| m.first.fd == fd)
        });
    }
}

/// Bytes of padded expert inputs for a grouped projection.
pub(super) const fn gathered_bytes(rows: usize) -> usize {
    (rows * TOPK as usize + MOE_PAIR_PAD) * DIM as usize * size_of::<u16>()
}

/// Sizes the buffers reused by sequential Engram, attention and expert dispatches.
pub(super) fn shared_projection_bytes(rows: usize) -> (usize, usize, usize) {
    let pairs = rows * TOPK as usize;
    let attention = rows * (HEADS * HEAD_DIM) as usize * size_of::<f32>();
    let input = rows * (ENGRAM_ROWS * ENGRAM_DIM) as usize * size_of::<f32>();
    let projection = rows * ((HC + 1) * DIM) as usize * size_of::<f32>();
    let routed = pairs * DIM as usize * size_of::<f32>();
    let output = attention.max(projection);
    let matrix = rows.div_ceil(XB_ROW_ALIGN) * XB_ROW_ALIGN * XB_K as usize * size_of::<u16>();
    // Small batches may need more tile padding than fits in the attention output.
    let staging = if gathered_bytes(rows) > output {
        matrix.max(gathered_bytes(rows))
    } else {
        matrix
    };
    (attention.max(input).max(routed), output, staging)
}

/// Computes bytes (and optionally allocates) for shared (`!pass_part`) or per-pass work buffers.
pub(super) unsafe fn work_plan(rows: c_int, allocate: bool, pass_part: bool) -> u64 {
    let mut bytes = 0u64;
    let mut plan_buf = |buf: *mut Buf, size: usize, is_pass: bool| {
        if is_pass != pass_part {
            return;
        }
        // SAFETY: `ops::gpu_round_up_to_pages` and `zeros` run on the single engine thread.
        unsafe {
            bytes += ops::gpu_round_up_to_pages(size) as u64;
            if allocate {
                *buf = zeros(size);
            }
        }
    };

    // SAFETY: Reads `opt` and writes static buffer descriptors on the single engine thread.
    unsafe {
        let m = rows as usize;
        let p = m * (TOPK as usize);
        plan_buf(
            &raw mut H1,
            m * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
            true,
        );
        plan_buf(&raw mut MA, m * (MIX as usize) * 4, false);
        plan_buf(&raw mut PART, m * PART_ROW_FLOATS * 4, false);
        plan_buf(&raw mut X, m * (DIM as usize) * 4, false);
        plan_buf(&raw mut XQ, m * (DIM as usize) * 4, true);
        plan_buf(&raw mut QA, m * (QRANK as usize) * 4, false);
        plan_buf(&raw mut QR, m * (QRANK as usize) * 4, false);
        plan_buf(&raw mut QRQ, m * (QRANK as usize) * 4, false);
        let (queries, outputs, matrix) = shared_projection_bytes(m);
        plan_buf(&raw mut Q, queries, false);
        plan_buf(&raw mut O, outputs, false);
        plan_buf(
            &raw mut OA,
            m * (OGROUPS as usize) * (ORANK as usize) * 4,
            false,
        );
        plan_buf(&raw mut AO, m * (DIM as usize) * 4, false);
        plan_buf(&raw mut KV, m * (HEAD_DIM as usize) * 4, false);
        plan_buf(&raw mut CK, (m + 2) * (HEAD_DIM as usize) * 4, false);
        plan_buf(&raw mut CS, (m + 2) * (HEAD_DIM as usize) * 4, false);
        plan_buf(&raw mut LAT, m * (HEAD_DIM as usize) * 4, false);
        plan_buf(&raw mut IK, m * (IDX_DIM as usize) * 4, false);
        plan_buf(
            &raw mut QI,
            m * (IDX_HEADS as usize) * (IDX_DIM as usize) * 4,
            false,
        );
        plan_buf(&raw mut IW, m * (IDX_HEADS as usize) * 4, false);

        let ctx_u = opt.ctx as usize;
        let score_rows = ((SCORE_BUF_TARGET_BYTES / (ctx_u * 4)) as c_int)
            .min(rows)
            .max(1);
        plan_buf(&raw mut SC, (score_rows as usize) * ctx_u * 4, false);

        let predicted = m.max(2 * (FEW as usize));
        let routed = m;
        plan_buf(&raw mut GL, m * (EXPERTS as usize) * 4, true);
        plan_buf(&raw mut GP, predicted * (EXPERTS as usize) * 4, true);
        plan_buf(&raw mut RT, routed * RT_ROW_INTS * 4, true);
        plan_buf(
            &raw mut PR,
            routed.max(predicted) * (PREDICT as usize) * 4,
            true,
        );
        plan_buf(&raw mut SHG, m * (INTER as usize) * 4, false);
        plan_buf(&raw mut SHU, m * (INTER as usize) * 4, false);
        plan_buf(&raw mut SHH, m * (INTER as usize) * 4, false);
        plan_buf(&raw mut SHO, m * (DIM as usize) * 4, true);
        plan_buf(&raw mut EROW, m * (DIM as usize) * 2, true);
        let mh_rows = m.min(FEW as usize);
        plan_buf(
            &raw mut MH,
            mh_rows * (TOPK as usize) * (INTER as usize) * 4,
            true,
        );
        plan_buf(&raw mut TILES, (p / 32 + (EXPERTS as usize)) * 32, true);
        plan_buf(
            &raw mut MHH,
            (p + MOE_PAIR_PAD) * (INTER as usize) * 2,
            false,
        );

        let queries = m.min(QB_ROWS as usize) * (HEADS as usize) * (HEAD_DIM as usize) * 2;
        let draft = if opt.draft != 0 {
            XB_ROW_ALIGN * 3 * (DIM as usize) * 2
        } else {
            0
        };
        plan_buf(&raw mut XB, matrix.max(queries).max(draft), false);
        plan_buf(&raw mut PTOK, p * 4, true);
        plan_buf(&raw mut PW, p * 4, true);
        plan_buf(&raw mut TP, p * 4, true);
        plan_buf(
            &raw mut WIN,
            (m + (WINDOW as usize)) * (HEAD_DIM as usize) * 2,
            false,
        );
        if allocate && !pass_part {
            sc_rows = score_rows;
        }
    }
    bytes
}

/// Returns total page-rounded bytes for both shared and per-pass work buffers at `rows`.
pub(super) unsafe fn work_bytes(rows: c_int) -> u64 {
    // SAFETY: Delegates to non-allocating `work_plan`.
    unsafe { work_plan(rows, false, false) + work_plan(rows, false, true) }
}

/// Records shared workspace row demand for `pass`, or removes it when `rows <= 0`.
pub(super) unsafe fn set_shared_work_demand(pass: *const Pass, rows: c_int) {
    // SAFETY: Single engine thread owns `pass_work_demands`.
    unsafe {
        if pass.is_null() {
            outer_work_demand = rows;
            return;
        }
        for i in 0..pass_work_demand_count as usize {
            let entry = pass_work_demands.add(i);
            if !ptr::eq((*entry).pass, pass) {
                continue;
            }
            if rows <= 0 {
                pass_work_demand_count -= 1;
                *entry = *pass_work_demands.add(pass_work_demand_count as usize);
            } else {
                (*entry).rows = rows;
            }
            return;
        }
        if rows <= 0 {
            return;
        }
        if pass_work_demand_count == pass_work_demand_cap {
            let next = if pass_work_demand_cap != 0 {
                pass_work_demand_cap * 2
            } else {
                INITIAL_DEMAND_CAP
            };
            let grown = libc::realloc(
                pass_work_demands.cast::<c_void>(),
                (next as usize) * size_of::<PassWorkDemand>(),
            )
            .cast::<PassWorkDemand>();
            if grown.is_null() {
                die_msg("out of memory");
            }
            pass_work_demands = grown;
            pass_work_demand_cap = next;
        }
        let idx = pass_work_demand_count as usize;
        pass_work_demand_count += 1;
        *pass_work_demands.add(idx) = PassWorkDemand { pass, rows };
    }
}

/// Returns peak shared workspace row demand across all active passes and outer callers.
pub(super) unsafe fn shared_work_target(small: c_int) -> c_int {
    // SAFETY: Single engine thread owns `pass_work_demands`.
    unsafe {
        let mut target = outer_work_demand.max(small);
        for i in 0..pass_work_demand_count as usize {
            let r = (*pass_work_demands.add(i)).rows;
            if r > target {
                target = r;
            }
        }
        target
    }
}

/// Resizes shared work buffers to `target` when growing, returning to `small`, or forced.
pub(super) unsafe fn resize_shared_work(target: c_int, small: c_int, force_shrink: bool) {
    // SAFETY: Defers freeing replaced buffers via `gpu_mark_to_free` and reallocates `target`.
    unsafe {
        if target <= work_rows && !(target < work_rows && (target == small || force_shrink)) {
            return;
        }
        let resize_cache = work_rows != 0;
        let reservation = WorkspaceResize::begin(work_slot);
        for buf in work_buffer_ptrs() {
            if !is_pass_work(buf.cast_const()) {
                ops::gpu_mark_to_free(buf);
            }
        }
        let _ = work_plan(target, true, false);
        work_rows = target;
        drop(reservation);
        if resize_cache {
            ops::expert_store_resize_when_idle(experts_store);
        }
    }
}

/// Sizes the active pass's private work buffers and shared work buffers for `rows`.
pub(super) unsafe fn work_capacity(mut rows: c_int) {
    // SAFETY: Single engine thread manages workspace capacities.
    unsafe {
        let small = small_work_rows();
        rows = rows.clamp(small, MB);
        if rows > pass_work_rows || (rows == small && pass_work_rows > small) {
            let _reservation = WorkspaceResize::begin(work_slot);
            for buf in pass_work_buffer_ptrs() {
                ops::gpu_mark_to_free(buf);
            }
            let _ = work_plan(rows, true, true);
            pass_work_rows = rows;
        }
        set_shared_work_demand(pass_current().cast_const(), rows);
        let target = shared_work_target(small);
        resize_shared_work(target, small, false);
    }
}

/// Builds the FP32 `(cos, sin)` RoPE angle table of `ctx` positions, optionally with YaRN scaling.
unsafe fn rope_table(ctx: c_int, base: f64, yarn: bool) -> Buf {
    let mut freq = [0.0f32; ROPE_FREQ_PAIRS];
    for (i, slot) in freq.iter_mut().enumerate() {
        *slot = 1.0f32 / (base as f32).powf((2 * i) as f32 / 64.0);
    }
    if yarn {
        let log_base = 2.0 * base.ln();
        let c32 = 64.0 * (YARN_BASE_CTX / (YARN_BETA_FAST * 2.0 * PI)).ln() / log_base;
        let c1 = 64.0 * (YARN_BASE_CTX / (2.0 * PI)).ln() / log_base;
        let low = c32.floor().max(0.0);
        let high = c1.ceil().min(63.0);
        let span = (high - low).max(1e-3);
        for (i, slot) in freq.iter_mut().enumerate() {
            let ramp = (((i as f64) - low) / span) as f32;
            let clamped = ramp.clamp(0.0, 1.0);
            let smooth = 1.0 - clamped;
            *slot = *slot / YARN_SCALE * (1.0 - smooth) + *slot * smooth;
        }
    }
    // SAFETY: `resident_alloc` allocates `ctx * 32 * 8` writable bytes for FP32 pairs.
    unsafe {
        let b = resident_alloc((ctx as usize) * ROPE_FREQ_PAIRS * 8);
        let cs = b.ptr.cast::<f32>();
        for p in 0..ctx as usize {
            for (i, &f) in freq.iter().enumerate() {
                let a = (p as f32) * f;
                let at = (p * ROPE_FREQ_PAIRS + i) * 2;
                *cs.add(at) = a.cos();
                *cs.add(at + 1) = a.sin();
            }
        }
        b
    }
}

/// Computes bytes (and optionally allocates) for per-request buffers at `rows`.
pub(super) unsafe fn request_plan(rows: c_int, allocate: bool) -> u64 {
    let mut bytes = 0u64;
    let mut plan_buf = |buf: *mut Buf, size: usize| {
        // SAFETY: Runs on the single engine thread.
        unsafe {
            bytes += ops::gpu_round_up_to_pages(size) as u64;
            if allocate {
                *buf = zeros(size);
            }
        }
    };
    let r = rows as usize;
    // SAFETY: Reads `cand_words` and mutates static request buffer descriptors.
    unsafe {
        plan_buf(
            &raw mut HS,
            r * (HC as usize) * (DIM as usize) * (STREAM_BYTES as usize),
        );
        plan_buf(&raw mut MF, r * (MIX as usize) * 4);
        plan_buf(&raw mut SEL, r * ((IDX_TOPK + 1) as usize) * 4);
        plan_buf(&raw mut CAND, r * (cand_words as usize) * 4);
        plan_buf(&raw mut IMG, r);
        let ec = (&raw mut EC).cast::<Buf>();
        let es = (&raw mut ES).cast::<Buf>();
        for e in 0..2 {
            plan_buf(
                ec.add(e),
                r * (ENGRAM_ROWS as usize) * (ENGRAM_DIM as usize),
            );
            plan_buf(es.add(e), r * (ENGRAM_ROWS as usize) * 8);
        }
    }
    bytes
}

/// Sizes request-wide buffers (and layer work buffers when `Q` is already allocated).
pub(super) unsafe fn request_capacity(mut rows: c_int) {
    // SAFETY: Defers freeing replaced buffers via `gpu_mark_to_free`.
    unsafe {
        if !Q.obj.is_null() {
            work_capacity(rows);
        }
        let small = small_work_rows();
        if rows <= small {
            rows = small;
        }
        if rows <= request_rows && !(rows == small && request_rows > small) {
            return;
        }
        let _reservation = WorkspaceResize::begin(work_slot);
        for buf in pass_request_buffer_ptrs() {
            ops::gpu_mark_to_free(buf);
        }
        let _ = request_plan(rows, true);
        request_rows = rows;
    }
}

/// Registers standard block weights (attention, hyper-connections, router, shared expert).
unsafe fn load_block(y: *mut Layer, prefix: &str) {
    // SAFETY: Caller supplies a stable `Layer` pointer inside `L` or `D`.
    unsafe {
        load_lin(&raw mut (*y).wq_a, &format!("{prefix}.attn.wq_a"));
        load_lin(&raw mut (*y).wq_b, &format!("{prefix}.attn.wq_b"));
        load_lin(&raw mut (*y).wkv, &format!("{prefix}.attn.wkv"));
        load_lin(&raw mut (*y).wo_a, &format!("{prefix}.attn.wo_a"));
        load_lin(&raw mut (*y).wo_b, &format!("{prefix}.attn.wo_b"));
        load_lin(&raw mut (*y).gate, &format!("{prefix}.ffn.gate"));
        (*y).wo_a.group = ORANK;
        load_lin(
            &raw mut (*y).sh1,
            &format!("{prefix}.ffn.shared_experts.w1"),
        );
        load_lin(
            &raw mut (*y).sh2,
            &format!("{prefix}.ffn.shared_experts.w2"),
        );
        load_lin(
            &raw mut (*y).sh3,
            &format!("{prefix}.ffn.shared_experts.w3"),
        );
        load_vec(
            &raw mut (*y).attn_norm,
            get_tensor(checkpoint, &format!("{prefix}.attn_norm.weight")),
        );
        load_vec(
            &raw mut (*y).ffn_norm,
            get_tensor(checkpoint, &format!("{prefix}.ffn_norm.weight")),
        );
        load_vec(
            &raw mut (*y).q_norm,
            get_tensor(checkpoint, &format!("{prefix}.attn.q_norm.weight")),
        );
        load_vec(
            &raw mut (*y).kv_norm,
            get_tensor(checkpoint, &format!("{prefix}.attn.kv_norm.weight")),
        );
        load_vec(
            &raw mut (*y).sink,
            get_tensor(checkpoint, &format!("{prefix}.attn.attn_sink")),
        );
        load_vec(
            &raw mut (*y).gate_bias,
            get_tensor(checkpoint, &format!("{prefix}.ffn.gate.bias")),
        );
        let bias_vl_name = format!("{prefix}.ffn.gate.bias_vl");
        if has_tensor(checkpoint, &bias_vl_name) {
            load_vec(
                &raw mut (*y).gate_bias_vl,
                get_tensor(checkpoint, &bias_vl_name),
            );
        } else {
            weight_group_add_alias(
                weight_group,
                &raw mut (*y).gate_bias_vl,
                &raw const (*y).gate_bias,
            );
        }
        load_vec(
            &raw mut (*y).hc_attn_fn,
            get_tensor(checkpoint, &format!("{prefix}.hc_attn_fn")),
        );
        load_vec(
            &raw mut (*y).hc_attn_base,
            get_tensor(checkpoint, &format!("{prefix}.hc_attn_base")),
        );
        load_vec(
            &raw mut (*y).hc_attn_scale,
            get_tensor(checkpoint, &format!("{prefix}.hc_attn_scale")),
        );
        load_vec(
            &raw mut (*y).hc_ffn_fn,
            get_tensor(checkpoint, &format!("{prefix}.hc_ffn_fn")),
        );
        load_vec(
            &raw mut (*y).hc_ffn_base,
            get_tensor(checkpoint, &format!("{prefix}.hc_ffn_base")),
        );
        load_vec(
            &raw mut (*y).hc_ffn_scale,
            get_tensor(checkpoint, &format!("{prefix}.hc_ffn_scale")),
        );
    }
}

/// Computes bytes (and optionally allocates) for fixed non-resizable workspace buffers.
pub(super) unsafe fn fixed_plan(allocate: bool) -> u64 {
    // SAFETY: Reads `opt` and initializes static fixed GPU buffers on the engine thread.
    unsafe {
        let mut bytes =
            2 * (ops::gpu_round_up_to_pages((opt.ctx as usize) * ROPE_FREQ_PAIRS * 8) as u64);
        if allocate {
            cs_base = rope_table(opt.ctx, ROPE_BASE_THETA, false);
            cs_comp = rope_table(opt.ctx, ROPE_COMP_THETA, true);
        }
        bytes += scales::reserved_bytes();
        let mut plan_buf = |buf: *mut Buf, size: usize| {
            bytes += ops::gpu_round_up_to_pages(size) as u64;
            if allocate {
                *buf = zeros(size);
            }
        };
        let few = FEW as usize;
        let layers = LAYERS as usize;
        let drafts = DRAFTS as usize;
        plan_buf(&raw mut ETAB, (2 * layers + drafts) * ETAB_STRIDE);
        plan_buf(&raw mut logits, few * (VOCAB as usize) * 4);
        plan_buf(&raw mut PARTS, few * (DIM as usize) * 8 * 4);
        plan_buf(&raw mut XP, few * (DIM as usize) * 4);
        plan_buf(&raw mut PT, (PREDICT as usize) * 4);
        plan_buf(&raw mut PC, few * (PREDICT as usize) * 4);
        plan_buf(&raw mut GPR, few * (EXPERTS as usize) * 4);
        plan_buf(
            &raw mut ASC,
            few * (HEADS as usize) * (ATT_ROWS as usize) * 4,
        );
        plan_buf(
            &raw mut AMAX,
            few * (ATT_CHUNKS as usize) * (HEADS as usize) * 4,
        );
        plan_buf(
            &raw mut APART,
            few * (ATT_CHUNKS as usize) * (HEADS as usize) * APART_HEAD_FLOATS * 4,
        );
        plan_buf(
            &raw mut ATGT,
            (layers + drafts) * few * size_of::<AttTarget>(),
        );
        plan_buf(&raw mut KWTGT, layers * few * size_of::<KvWinTarget>());
        plan_buf(
            &raw mut FAST_RT,
            layers * few * RT_ROW_INTS * size_of::<c_int>(),
        );
        plan_buf(
            &raw mut INDIRECT,
            (layers + drafts) * INDIRECT_WORDS_PER_LAYER * size_of::<u32>(),
        );
        plan_buf(
            &raw mut LAYER_ADDRS,
            (CACHE_LAYERS as usize) * (EXPERTS as usize) * size_of::<LayerExpertAddr>(),
        );
        if opt.draft != 0 {
            let win = WINDOW as usize;
            let block = BLOCK as usize;
            let dim = DIM as usize;
            plan_buf(&raw mut MAINH, win * 3 * dim * 4);
            plan_buf(&raw mut MXA, win * dim * 4);
            plan_buf(&raw mut MXN, win * dim * 4);
            plan_buf(&raw mut MXQ, win * dim * 4);
            plan_buf(
                &raw mut DHS,
                block * (HC as usize) * dim * (STREAM_BYTES as usize),
            );
            plan_buf(&raw mut DMF, block * (MIX as usize) * 4);
            plan_buf(&raw mut BLK, block * (HEAD_DIM as usize) * 2);
            plan_buf(&raw mut DSEL, ((IDX_TOPK + 1) as usize) * 4);
            plan_buf(&raw mut DLOG, block * (VOCAB as usize) * 4);
            plan_buf(
                &raw mut DTOK,
                super::types::DRAFT_IDS * size_of::<i32>() + block * size_of::<f32>(),
            );
            plan_buf(&raw mut DEROW, block * dim * 2);
            if allocate {
                let sel = DSEL.ptr.cast::<c_int>();
                *sel = BLOCK;
                for r in 0..BLOCK {
                    *sel.add(1 + r as usize) = r;
                }
                let noise = [i64::from(NOISE); (BLOCK - 1) as usize];
                ops::io_read_rows(
                    embed_t.fd,
                    embed_t.off,
                    (DIM * 2) as u32,
                    noise.as_ptr(),
                    BLOCK - 1,
                    DEROW.ptr.add(dim * 2),
                );
            }
        }
        bytes
    }
}

/// Startup pipelines in load order. Only the engine thread writes the IDs.
const STARTUP_KERNELS: &[(*mut c_int, &core::ffi::CStr)] = &[
    (&raw mut K_mm_fp8, c"mm_fp8"),
    (&raw mut K_mm_bf16, c"mm_bf16"),
    (&raw mut K_mv_fp8, c"mv_fp8"),
    (&raw mut K_mv_bf16, c"mv_bf16"),
    (&raw mut K_mvm_fp8, c"mvm_fp8"),
    (&raw mut K_mvm_bf16, c"mvm_bf16"),
    (&raw mut K_mv_fp8_3, c"mv_fp8_3"),
    (&raw mut K_mv_bf16_3, c"mv_bf16_3"),
    (&raw mut K_mvm_fp8_3, c"mvm_fp8_3"),
    (&raw mut K_mvm_bf16_3, c"mvm_bf16_3"),
    (&raw mut K_mv_fp8_hc_post, c"mv_fp8_hc_post"),
    (&raw mut K_mvm_fp8_hc_post, c"mvm_fp8_hc_post"),
    (&raw mut K_moe_up, c"moe_up"),
    (&raw mut K_moe_down, c"moe_down"),
    (&raw mut K_moe_up_g, c"moe_up_g"),
    (&raw mut K_moe_down_g, c"moe_down_g"),
    (&raw mut K_moe_up_m, c"moe_up_m"),
    (&raw mut K_moe_up_m_q, c"moe_up_m_q"),
    (&raw mut K_moe_down_m, c"moe_down_m"),
    (&raw mut K_gather_mxfp4, c"gather_mxfp4"),
    (&raw mut K_act_quant_mxfp4, c"act_quant_mxfp4"),
    (&raw mut K_moe_combine, c"moe_combine"),
    (&raw mut K_moe_parts, c"moe_parts"),
    (&raw mut K_moe_parts_m, c"moe_parts_m"),
    (&raw mut K_resolve_experts_row, c"resolve_experts_row"),
    (&raw mut K_resolve_expert_groups, c"resolve_expert_groups"),
    (&raw mut K_act_quant, c"act_quant"),
    (&raw mut K_embed, c"embed"),
    (&raw mut K_rmsnorm, c"rmsnorm"),
    (&raw mut K_hc_mix, c"hc_mix"),
    (&raw mut K_hc_pre_norm, c"hc_pre_norm"),
    (&raw mut K_hc_post, c"hc_post"),
    (&raw mut K_swiglu, c"swiglu"),
    (&raw mut K_kv_window, c"kv_window"),
    (&raw mut K_kv_window_batch, c"kv_window_batch"),
    (&raw mut K_compress, c"compress"),
    (&raw mut K_index_key, c"index_key"),
    (&raw mut K_gather_selected_kv, c"gather_selected_kv"),
    (&raw mut K_index_score, c"index_score"),
    (&raw mut K_index_topk, c"index_topk"),
    (&raw mut K_attn_out, c"attn_out"),
    (&raw mut K_attn_out_batch, c"attn_out_batch"),
    (&raw mut K_attend_scores, c"attend_scores"),
    (&raw mut K_attend_values, c"attend_values"),
    (&raw mut K_attend_combine, c"attend_combine"),
    (&raw mut K_attend_scores_batch, c"attend_scores_batch"),
    (&raw mut K_attend_values_batch, c"attend_values_batch"),
    (&raw mut K_attend_combine_batch, c"attend_combine_batch"),
    (&raw mut K_route, c"route"),
    (&raw mut K_engram_rows, c"engram_rows"),
    (&raw mut K_engram_gate, c"engram_gate"),
    (&raw mut K_copy_rows, c"copy_rows"),
    (&raw mut K_copy_keys, c"copy_keys"),
    (&raw mut K_attend_m, c"attend_m"),
    (&raw mut K_hc_mean, c"hc_mean"),
    (&raw mut K_markov, c"markov"),
    (&raw mut K_dspark_confidence, c"dspark_confidence"),
    (&raw mut K_argmax, c"argmax"),
    (&raw mut K_cand_topk, c"cand_topk"),
    (&raw mut K_x_bf16, c"x_bf16"),
    (&raw mut K_q_rope, c"q_rope"),
    (&raw mut K_vit_bias, c"vit_bias"),
    (&raw mut K_vit_norm, c"vit_norm"),
    (&raw mut K_vit_rope, c"vit_rope"),
    (&raw mut K_vit_heads, c"vit_heads"),
    (&raw mut K_vit_attn, c"vit_attn"),
    (&raw mut K_vit_swiglu, c"vit_swiglu"),
    (&raw mut K_vit_add, c"vit_add"),
    (&raw mut K_vit_unfold, c"vit_unfold"),
];

/// Names required to open a native checkpoint, in registration order.
pub fn startup_kernel_names() -> impl Iterator<Item = &'static core::ffi::CStr> {
    STARTUP_KERNELS
        .iter()
        .map(|&(_, name)| name)
        .chain(WIDE_NAMES.iter().flatten().copied())
}

/// Validates options, initializes Engram, looks up Metal kernels, and registers weights and spans.
pub(super) unsafe fn prepare_weights(dir: *const c_char, options: *const Options) {
    // SAFETY: Runs once on first model open/load with live `gpu`, `work_slot`, `dir`, `options`.
    unsafe {
        let d_opt = (*options).family.deepseek;
        if d_opt.ced != 0 && (*options).dump_fd >= 0 {
            die_msg("per-layer dumps require --ced off");
        }
        opt = *options;
        super::prediction::reset_predictions();
        if opt.lookup < 0 || opt.lookup > VERIFY_DRAFTS {
            die_msg(&format!(
                "--lookup takes off or 1 to {VERIFY_DRAFTS} drafts"
            ));
        }
        if d_opt.ced != 0 && !CED_TOKENS.contains(&d_opt.ced) {
            die_msg(&format!("--{}", super::ced_error()));
        }
        engram_init(&raw mut ngram, dir);

        for &(slot, name) in STARTUP_KERNELS {
            slot.write(gpu_find_kernel(gpu, name.as_ptr()));
        }
        for (row, names) in WIDE_NAMES.iter().enumerate() {
            WIDE_FP8[row] = names.map(|name| gpu_find_kernel(gpu, name.as_ptr()));
        }

        checkpoint = tensor_index_open(dir);
        core_weights = weight_group_new(
            gpu,
            (*work_slot).account,
            c"DeepSeek dense backbone".as_ptr(),
        );
        weight_group = core_weights;
        experts_store = deepseek_expert_store_new(gpu);
        expert_store_set_backbone(experts_store, weight_group_slot(core_weights));

        for l in 0..LAYERS {
            let y = layer_ptr(l);
            let prefix = format!("layers.{l}");
            load_block(y, &prefix);
            let ratio = c_int::from(LAYER_RATIOS[l as usize]);
            (*y).ratio = ratio;
            (*y).kv_source = c_int::from(KV_SOURCES.contains(&l));
            (*y).index_source = c_int::from(INDEX_SOURCES.contains(&l));
            (*y).src = l;
            if ratio != 0 {
                for &src_layer in &KV_SOURCES {
                    if src_layer <= l {
                        (*y).src = src_layer;
                    }
                }
            }
            if (*y).kv_source != 0 {
                load_lin(
                    &raw mut (*y).c_wkv,
                    &format!("{prefix}.attn.compressor.wkv"),
                );
                if ratio == 2 {
                    load_lin(
                        &raw mut (*y).c_wgate,
                        &format!("{prefix}.attn.compressor.wgate"),
                    );
                }
                load_vec(
                    &raw mut (*y).c_norm,
                    get_tensor(checkpoint, &format!("{prefix}.attn.compressor.norm.weight")),
                );
                load_lin(&raw mut (*y).i_wk, &format!("{prefix}.attn.indexer.wk"));
                load_vec(
                    &raw mut (*y).i_knorm,
                    get_tensor(checkpoint, &format!("{prefix}.attn.indexer.k_norm.weight")),
                );
            }
            if (*y).index_source != 0 {
                load_lin(&raw mut (*y).i_wq_b, &format!("{prefix}.attn.indexer.wq_b"));
                load_lin(
                    &raw mut (*y).i_wproj,
                    &format!("{prefix}.attn.indexer.weights_proj"),
                );
            }
            if l == 1 || l == 14 {
                load_lin(&raw mut (*y).e_wkv, &format!("{prefix}.engram.wkv"));
                weight_group_add_product(
                    core_weights,
                    &raw mut (*y).e_qk,
                    to_weight_tensor(get_tensor(checkpoint, &format!("{prefix}.engram.q_weight"))),
                    to_weight_tensor(get_tensor(checkpoint, &format!("{prefix}.engram.k_weight"))),
                );
                (*y).e_codes = get_tensor(checkpoint, &format!("layers.{l}.engram.embed.weight"));
                (*y).e_scales = get_tensor(checkpoint, &format!("layers.{l}.engram.embed.scale"));
            }
            if opt.quiet == 0 {
                eprint!("\rloading layer {}/{LAYERS}", l + 1);
            }
        }
        load_lin(&raw mut head, "head");
        load_vec(&raw mut final_norm, get_tensor(checkpoint, "norm.weight"));
        embed_t = get_tensor(checkpoint, "embed.weight");
        if opt.draft != 0 {
            for d in 0..DRAFTS {
                load_block(draft_ptr(d), &format!("mtp.{d}"));
            }
            load_lin(&raw mut main_proj, "mtp.0.main_proj");
            load_vec(
                &raw mut main_norm,
                get_tensor(checkpoint, "mtp.0.main_norm.weight"),
            );
            load_vec(
                &raw mut draft_norm,
                get_tensor(checkpoint, "mtp.2.norm.weight"),
            );
            load_buf(
                &raw mut markov_embed,
                get_tensor(checkpoint, "mtp.2.markov_head.embed.weight"),
            );
            load_buf(
                &raw mut markov_head,
                get_tensor(checkpoint, "mtp.2.markov_head.head.weight"),
            );
            let name = "mtp.2.confidence_head.proj.weight";
            if has_tensor(checkpoint, name) {
                let vector = get_tensor(checkpoint, name);
                let width = DIM as usize + super::types::MARKOV_RANK;
                if vector.ndim != 2
                    || vector.shape[..2] != [1, width as i64]
                    || vector.dtype != c_int::from(b'b')
                    || vector.size != (width * size_of::<u16>()) as u64
                {
                    die_msg("invalid DSpark confidence projection");
                }
                load_vec(&raw mut confidence_head, vector);
            }
        }
        const MARKERS: [&str; IMAGE_MARKER_COUNT] = ["image_start", "image_end", "image_newline"];
        let marker_base = (&raw mut image_markers).cast::<Buf>();
        for (i, marker) in MARKERS.iter().enumerate() {
            if has_tensor(checkpoint, marker) {
                load_buf(marker_base.add(i), get_tensor(checkpoint, marker));
            }
        }
        if !d_opt.experts.is_null() {
            gguf_experts(d_opt.experts);
        }
        deepseek_mxfp4_spans(checkpoint);
        cand_words = (opt.ctx / 8 + 31) / 32 + 1;
        expert_store_set_pass_rows(experts_store, 1);
        let total_layers = if opt.draft != 0 { CACHE_LAYERS } else { LAYERS };
        let original_minimum = expert_store_minimum_bytes(experts_store, total_layers);
        let minimum =
            pass_memory(small_work_rows(), fixed_plan(false)).saturating_add(original_minimum);
        scales::configure(d_opt, minimum);
    }
}

/// Initializes process-wide GPU/memory/event hooks and registers checkpoint metadata once.
pub(super) unsafe fn ensure_prepared(
    model_gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    options: *const Options,
) {
    // SAFETY: Initializes globals once when `checkpoint` is null.
    unsafe {
        if checkpoint.is_null() {
            gpu = model_gpu;
            work_slot = work;
            memory_slot_init(
                &raw mut state_slot,
                (*work).account,
                MemoryKind::State,
                ptr::null_mut(),
                c"DeepSeek state".as_ptr(),
                None,
                ptr::null_mut(),
            );
            event = ops::gpu_event_new(gpu);
            pass_before_yield = Some(before_yield);
            prepare_weights(dir, options);
        }
    }
}

/// Validates that native MXFP4 FFN norm weights stay within scaled-half activation staging bounds.
pub(super) unsafe fn validate_mxfp4_ffn_norms() {
    // SAFETY: Reads resident FP32 `ffn_norm` buffers across all layers.
    unsafe {
        if !ds_opt().experts.is_null() {
            return;
        }
        let sqrt_dim = (DIM as f32).sqrt();
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            let norm = (*y).ffn_norm.ptr.cast::<f32>();
            let mut maximum = 0.0f32;
            for d in 0..DIM as usize {
                maximum = maximum.max((*norm.add(d)).abs());
            }
            let scaled = maximum * sqrt_dim * MXFP4_STAGE_MARGIN;
            if scaled.is_nan() || scaled >= MXFP4_STAGE_LIMIT {
                die_msg(&format!(
                    "layer {l} FFN norm exceeds the MXFP4 activation-staging range"
                ));
            }
        }
    }
}

/// Allocates initial rolling rings, request/work buffers, fixed buffers, and clock keeper once.
pub(super) unsafe fn allocate_initial_buffers() {
    // SAFETY: Called once before starting the expert store on first load.
    unsafe {
        if clock_keeper.is_null() {
            clock_keeper = gpu_clock_keeper_new(gpu, work_slot);
        }
        if model_buffers_ready != 0 {
            return;
        }
        let ring_bytes = (ring_rows() as usize) * (HEAD_DIM as usize) * 2;
        let cstate_bytes = 2 * (pending_rows() as usize) * (HEAD_DIM as usize) * 4;
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            (*y).ring = kv_zeros(ring_bytes);
            if (*y).kv_source != 0 {
                (*y).cstate = kv_zeros(cstate_bytes);
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS {
                (*draft_ptr(d)).ring = kv_zeros(ring_bytes);
            }
        }
        let small = small_work_rows();
        request_capacity(1);
        work_capacity(small);
        let _ = fixed_plan(true);
    }
}

/// Loads DeepSeek V4.1 Flash from `dir` onto `model_gpu`, counting workspace in `work`.
///
/// Delegates to [`engine_load_moe`] for [`DeepSeekModel`] and keeps weights pinned and
/// request-running active on success for direct C-ABI test callers.
///
/// # Safety
/// `model_gpu`, `work`, `dir`, and `options` must point to live initialized inputs.
pub unsafe extern "C" fn deepseek_load(
    model_gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    options: *const Options,
) -> c_int {
    // SAFETY: Caller supplies live `model_gpu`, `work`, `dir`, and `options`.
    unsafe {
        let loaded = engine_load_moe::<DeepSeekModel>().call(model_gpu, work, dir, options);
        if loaded != 0 {
            if !core_weights.is_null() {
                memory_pin(weight_group_slot(core_weights), 1);
            }
            if !experts_store.is_null() {
                expert_store_set_request_running(experts_store, 1);
            }
        }
        loaded
    }
}

/// Returns resident dense weight bytes (backbone plus vision encoder when loaded).
///
/// # Safety
/// Must be called on the engine thread after or before initialization.
pub unsafe extern "C" fn deepseek_dense_bytes() -> u64 {
    // SAFETY: `weight_group_resident_bytes` handles null pointers cleanly.
    unsafe {
        weight_group_resident_bytes(core_weights) + weight_group_resident_bytes(vision_weights)
    }
}

/// Returns current logical byte sizes of all resizable request and layer workspace buffers.
///
/// # Safety
/// Must be called on the engine thread.
pub unsafe extern "C" fn deepseek_workspace_bytes() -> u64 {
    // SAFETY: Reads static buffer `size` fields on the engine thread.
    unsafe {
        let mut bytes = 0u64;
        for buf in pass_request_buffer_ptrs() {
            bytes += (*buf).size as u64;
        }
        for buf in work_buffer_ptrs() {
            bytes += (*buf).size as u64;
        }
        bytes
    }
}

/// Returns total allocated (page-counted) bytes of all resizable request and layer buffers.
pub(super) unsafe fn resizable_bytes() -> u64 {
    // SAFETY: Reads static buffer `allocated` fields on the engine thread.
    unsafe {
        let mut bytes = 0u64;
        for buf in work_buffer_ptrs() {
            bytes += (*buf).allocated as u64;
        }
        for buf in pass_request_buffer_ptrs() {
            bytes += (*buf).allocated as u64;
        }
        bytes
    }
}

/// Returns temporary host scratch bytes needed to read Engram rows for `rows` tokens.
#[inline]
pub(super) fn row_scratch(rows: c_int) -> u64 {
    (rows as u64) * (ENGRAM_ROWS as u64) * 8 + io_read_rows_memory(rows * ENGRAM_ROWS)
}

/// Returns non-expert memory bytes required for a pass of `rows` tokens given `fixed` bytes.
pub(super) unsafe fn pass_memory(rows: c_int, fixed: u64) -> u64 {
    // SAFETY: Single engine thread queries workspace plans and `core_weights`.
    unsafe {
        let small = small_work_rows();
        let req_rows = rows.max(small);
        let layer_rows = req_rows.min(MB);
        let workspace = fixed + request_plan(req_rows, false) + work_bytes(layer_rows);
        let host = row_scratch(rows)
            + (rows as u64) * 2 * (ENGRAM_ROWS as u64) * 8
            + (layer_rows as u64) * LAYER_ROW_HOST_SCRATCH;
        weight_group_required_bytes(core_weights) + workspace + host
    }
}

/// Fixed workspace includes the separately reclaimable scale reservation.
pub(super) unsafe fn fixed_workspace_bytes() -> u64 {
    // SAFETY: The engine owns all live workspace descriptors.
    unsafe { (*work_slot).payload.saturating_sub(resizable_bytes()) + scales::reserved_bytes() }
}

/// Updates `required_bytes` for a full prompt chunk pass right after model load.
pub(super) unsafe fn note_required_bytes() {
    // SAFETY: Called after load with valid `work_slot` and `experts_store`.
    unsafe {
        let total_layers = if opt.draft != 0 { CACHE_LAYERS } else { LAYERS };
        required_bytes = pass_memory(prefill_chunk, fixed_workspace_bytes())
            + expert_store_pass_minimum_bytes(experts_store, prefill_chunk, total_layers);
    }
}

/// Returns base-2 logarithm of positive power-of-two `n`.
const fn log2_pow2(n: c_int) -> u32 {
    (n as u32).trailing_zeros()
}

/// Records immutable per-layer rolling buffer sizes and packed 256-token KV page offsets.
pub(super) unsafe fn remember_state_layout() {
    // SAFETY: Reads bound `L`/`D` rolling buffer sizes and populates layout tables.
    unsafe {
        let mut off = 0usize;
        let rings = (&raw mut state_rings).cast::<usize>();
        let comps = (&raw mut state_compressors).cast::<usize>();
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            *rings.add(l as usize) = (*y).ring.size;
            *comps.add(l as usize) = if (*y).kv_source != 0 {
                (*y).cstate.size
            } else {
                0
            };
            if (*y).kv_source == 0 {
                continue;
            }
            let prows = DS_KV_PAGE_TOKENS / (*y).ratio;
            (*y).kv_page_rows = prows as u32;
            (*y).kv_page_shift = log2_pow2(prows);
            (*y).comp_off = off;
            off += (prows as usize) * (comp_row_bytes() as usize);
        }
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            if (*y).kv_source == 0 {
                continue;
            }
            (*y).key_off = off;
            off += ((*y).kv_page_rows as usize) * (key_row_bytes() as usize);
        }
        kv_page_bytes = off;
        let drafts = (&raw mut state_drafts).cast::<usize>();
        for d in 0..DRAFTS {
            *drafts.add(d as usize) = if opt.draft != 0 {
                (*draft_ptr(d)).ring.size
            } else {
                0
            };
        }
    }
}

/// KV page allocation callback routed through `ops` so unit tests can intercept GPU calls.
unsafe extern "C" fn ds_kv_alloc(ctx: *mut c_void, slot: *mut MemorySlot, bytes: usize) -> Buf {
    // SAFETY: Caller passes `gpu` in `ctx` and `state_slot` in `slot`.
    unsafe {
        let b = ops::gpu_try_alloc_required(ctx.cast::<Gpu>(), slot, bytes);
        if !b.obj.is_null() {
            ops::gpu_set_resident(&raw const b, 1);
        }
        b
    }
}

/// KV page deferred-release callback routed through `ops`.
unsafe extern "C" fn ds_kv_release(_ctx: *mut c_void, buf: *mut Buf) {
    // SAFETY: Caller supplies a live `Buf` pointer.
    unsafe {
        if !(*buf).obj.is_null() {
            ops::gpu_mark_to_free(buf);
        }
    }
}

/// KV page residency-commit callback routed through `ops`.
unsafe extern "C" fn ds_kv_commit(ctx: *mut c_void) {
    // SAFETY: Caller passes `gpu` in `ctx`.
    unsafe { ops::gpu_commit_residency(ctx.cast::<Gpu>()) };
}

/// KV page byte-rounding callback routed through `ops`.
unsafe extern "C" fn ds_kv_round(bytes: usize) -> usize {
    // SAFETY: Pure rounding wrapper routed through `ops`.
    unsafe { ops::gpu_round_up_to_pages(bytes) }
}

/// Builds the [`KvPageBackend`] backed by `gpu` and `state_slot`.
pub(super) unsafe fn ds_kv_backend() -> KvPageBackend {
    // SAFETY: Reads `gpu` pointer and takes address of static `state_slot`.
    unsafe {
        KvPageBackend {
            ctx: gpu.cast::<c_void>(),
            slot: &raw mut state_slot,
            alloc: Some(ds_kv_alloc),
            release: Some(ds_kv_release),
            commit: Some(ds_kv_commit),
            round_bytes: Some(ds_kv_round),
        }
    }
}

/// Builds the packed 256-token [`KvPageLayout`] covering all KV sources.
pub(super) unsafe fn ds_kv_layout() -> KvPageLayout {
    // SAFETY: Single engine thread reads `opt.ctx` and `kv_page_bytes`.
    unsafe {
        let max_pages = (opt.ctx + 1 + DS_KV_PAGE_TOKENS - 1) / DS_KV_PAGE_TOKENS;
        let table_growth = StateGrowthPolicy {
            start_cap: KV_TABLE_START_PAGES,
            factor: 2,
            max_step: KV_TABLE_MAX_GROW_PAGES,
            align: KV_TABLE_ALIGN_PAGES,
            max_cap: max_pages,
        };
        kv_page_layout_init_packed(DS_KV_PAGE_TOKENS, kv_page_bytes, table_growth)
    }
}

/// Ensures KV pages covering `[pos, pos + count)` are allocated and privately writable.
pub(super) unsafe fn state_prepare_write(s: *mut State, pos: c_int, count: c_int) {
    if count <= 0 {
        return;
    }
    // SAFETY: Uses raw pointers throughout so no `&mut State` spans `model_sync` or hooks.
    unsafe {
        if pos < 0 || pos + count > opt.ctx + 1 {
            let ctx = opt.ctx;
            die_msg(&format!("context full ({ctx} tokens)"));
        }
        if ops::kv_page_table_needs_sync(&raw const (*s).kv, pos, count) == 0 {
            return;
        }
        model_sync();
        let old_npages = (*s).kv.npages;
        if kv_page_table_prepare_write(&raw mut (*s).kv, pos, count) == 0 {
            die_msg(&format!(
                "out of memory growing KV cache to {} tokens",
                pos + count - 1
            ));
        }
        let page_bytes = (*s).kv.layout.page_bytes;
        for p in old_npages..(*s).kv.npages {
            let page = *(*s).kv.pages.add(p as usize);
            ptr::write_bytes((*page).buf.ptr, 0, page_bytes);
        }
    }
}

/// Returns total bytes of a state's rolling rows (window rings, compressors, drafts, history).
pub(super) unsafe fn saved_bytes() -> usize {
    // SAFETY: Reads static cached state-layout sizes.
    unsafe {
        let mut n = size_of::<[i32; HISTORY_LEN]>();
        let rings = (&raw const state_rings).cast::<usize>();
        let comps = (&raw const state_compressors).cast::<usize>();
        for l in 0..LAYERS as usize {
            n += *rings.add(l) + *comps.add(l);
        }
        if opt.draft != 0 {
            let drafts = (&raw const state_drafts).cast::<usize>();
            for d in 0..DRAFTS as usize {
                n += *drafts.add(d);
            }
        }
        n
    }
}

/// Returns the proportional bytes owned by `s` (or a new state if null) at `positions` tokens.
///
/// # Safety
/// `s` must be null or point to a live [`State`].
pub unsafe extern "C" fn deepseek_state_bytes(s: *const State, positions: c_int) -> usize {
    // SAFETY: Caller passes null or a valid `State` pointer.
    unsafe {
        let layout = ds_kv_layout();
        let backend = ds_kv_backend();
        let saved = saved_bytes();
        let mut n = saved - size_of::<[i32; HISTORY_LEN]>();
        if !s.is_null() && !(*s).saved.is_null() {
            n += saved;
        }
        let kv_ptr = if s.is_null() {
            ptr::null()
        } else {
            &raw const (*s).kv
        };
        n + kv_page_table_bytes(kv_ptr, &raw const backend, &raw const layout, positions + 1)
    }
}

/// Returns incremental bytes allocated when forking `positions` tokens from `src` up to `target_positions`.
///
/// # Safety
/// `src` must point to a live [`State`].
pub unsafe extern "C" fn deepseek_state_copy_bytes(
    src: *const State,
    positions: c_int,
    target_positions: c_int,
) -> usize {
    // SAFETY: Caller supplies a valid `State` pointer.
    unsafe {
        let rolling_bytes = saved_bytes() - size_of::<[i32; HISTORY_LEN]>();
        rolling_bytes
            + kv_page_table_fork_delta_bytes(&raw const (*src).kv, positions, target_positions + 1)
    }
}

/// Wraps `deepseek_load`'s initial rolling buffers as the initial active [`State`].
pub(super) unsafe fn base_state() {
    // SAFETY: Allocates one `State` on the C heap and initializes its page 0.
    unsafe {
        remember_state_layout();
        let s = ops::xmalloc(size_of::<State>()).cast::<State>();
        ptr::write(s, State::zeroed());
        active = s;
        history = (&raw mut (*s).history).cast::<i32>();
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            (*s).ring[l as usize] = (*y).ring;
            if (*y).kv_source != 0 {
                (*s).cstate[l as usize] = (*y).cstate;
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS {
                (*s).dring[d as usize] = (*draft_ptr(d)).ring;
            }
        }
        let layout = ds_kv_layout();
        kv_page_table_init(&raw mut (*s).kv, ds_kv_backend(), &raw const layout);
        if kv_page_table_prepare_write(&raw mut (*s).kv, 0, 1) == 0 {
            die_msg("out of memory allocating initial KV page");
        }
        let page0 = *(*s).kv.pages;
        ptr::write_bytes((*page0).buf.ptr, 0, (*s).kv.layout.page_bytes);
        bound = s.cast_const();
    }
}

/// Allocates a zeroed resident state GPU buffer of `bytes` bytes, returning whether it fits.
unsafe fn state_buffer(b: *mut Buf, bytes: usize) -> bool {
    // SAFETY: Allocates under `state_slot` and zeroes memory on success.
    unsafe {
        *b = ops::gpu_try_alloc_required(gpu, &raw mut state_slot, bytes);
        if (*b).obj.is_null() {
            return false;
        }
        ops::gpu_set_resident(b.cast_const(), 1);
        ops::gpu_commit_residency(gpu);
        if bytes > 0 {
            ptr::write_bytes((*b).ptr, 0, bytes);
        }
        true
    }
}

/// Allocates a new zeroed sequence [`State`], or returns null on memory refusal.
///
/// The first call hands over the initial state created during [`deepseek_load`].
///
/// # Safety
/// Must be called on the engine thread after model load (or test layout initialization).
pub unsafe extern "C" fn deepseek_state_new() -> *mut State {
    // SAFETY: Single engine thread manages state allocation and layout tables.
    unsafe {
        if taken == 0 {
            taken = 1;
            return active;
        }
        let s = ops::xmalloc(size_of::<State>()).cast::<State>();
        ptr::write(s, State::zeroed());
        let layout = ds_kv_layout();
        kv_page_table_init(&raw mut (*s).kv, ds_kv_backend(), &raw const layout);
        let mut fits = kv_page_table_prepare_write(&raw mut (*s).kv, 0, 1) != 0;
        if fits {
            let page0 = *(*s).kv.pages;
            ptr::write_bytes((*page0).buf.ptr, 0, (*s).kv.layout.page_bytes);
        }
        let rings = (&raw const state_rings).cast::<usize>();
        let comps = (&raw const state_compressors).cast::<usize>();
        for l in 0..LAYERS {
            if !fits {
                break;
            }
            let lu = l as usize;
            fits = state_buffer((&raw mut (*s).ring).cast::<Buf>().add(lu), *rings.add(lu));
            if fits && (*layer_ptr(l)).kv_source != 0 {
                fits = state_buffer((&raw mut (*s).cstate).cast::<Buf>().add(lu), *comps.add(lu));
            }
        }
        if opt.draft != 0 {
            let drafts = (&raw const state_drafts).cast::<usize>();
            for d in 0..DRAFTS as usize {
                if !fits {
                    break;
                }
                fits = state_buffer((&raw mut (*s).dring).cast::<Buf>().add(d), *drafts.add(d));
            }
        }
        if !fits {
            deepseek_state_free(s);
            return ptr::null_mut();
        }
        s
    }
}

/// Frees a sequence [`State`] that is not currently active.
///
/// # Safety
/// `s` must point to a live [`State`] not equal to the currently active state.
pub unsafe extern "C" fn deepseek_state_free(s: *mut State) {
    super::prediction::clear_route_history();
    // SAFETY: Caller supplies a valid inactive `State` created by `deepseek_state_new` or `base_state`.
    unsafe {
        if ptr::eq(s, active) {
            die_msg("the attention state in use cannot be freed");
        }
        if ptr::eq(s.cast_const(), bound) {
            bind(&raw const parked);
        }
        kv_page_table_free(&raw mut (*s).kv);
        for l in 0..LAYERS {
            let lu = l as usize;
            ops::gpu_mark_to_free((&raw mut (*s).ring).cast::<Buf>().add(lu));
            if (*layer_ptr(l)).kv_source != 0 {
                ops::gpu_mark_to_free((&raw mut (*s).cstate).cast::<Buf>().add(lu));
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS as usize {
                ops::gpu_mark_to_free((&raw mut (*s).dring).cast::<Buf>().add(d));
            }
        }
        if !(*s).saved.is_null() {
            memory_host_free(&raw mut state_slot, (*s).saved.cast::<c_void>());
        }
        libc::free(s.cast::<c_void>());
    }
}

/// Binds `s`'s rolling ring and compressor buffer descriptors into `L` and `D`.
pub(super) unsafe fn bind(s: *const State) {
    // SAFETY: Caller provides a live `State` pointer.
    unsafe {
        bound = s;
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            let lu = l as usize;
            (*y).ring = (*s).ring[lu];
            if (*y).kv_source != 0 {
                (*y).cstate = (*s).cstate[lu];
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS {
                (*draft_ptr(d)).ring = (*s).dring[d as usize];
            }
        }
    }
}

/// Synchronizes pending GPU work and makes `s` the active sequence state.
///
/// # Safety
/// `s` must point to a live [`State`].
pub unsafe extern "C" fn deepseek_set_state_in_use(s: *mut State) {
    // SAFETY: Caller supplies a valid `State` pointer.
    unsafe {
        model_sync();
        bind(s.cast_const());
        history = (&raw mut (*s).history).cast::<i32>();
        active = s;
    }
}

/// Zeroes the active sequence state's rolling rings, compressors, history, and shrinks KV to page 0.
///
/// # Safety
/// `active` must point to a live initialized [`State`].
pub unsafe extern "C" fn deepseek_zero_state() {
    // SAFETY: Synchronizes GPU work before clearing every buffer of `active`.
    unsafe {
        model_sync();
        if kv_page_table_reset_writable(&raw mut (*active).kv, 1) == 0 {
            die_msg("out of memory resetting attention state");
        }
        let page0 = *(*active).kv.pages;
        ptr::write_bytes((*page0).buf.ptr, 0, (*active).kv.layout.page_bytes);
        if opt.draft != 0 {
            for d in 0..DRAFTS {
                let b = (*draft_ptr(d)).ring;
                ptr::write_bytes(b.ptr, 0, b.size);
            }
        }
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            ptr::write_bytes((*y).ring.ptr, 0, (*y).ring.size);
            if (*y).kv_source != 0 {
                ptr::write_bytes((*y).cstate.ptr, 0, (*y).cstate.size);
            }
        }
        ptr::write_bytes(history.cast::<u8>(), 0, size_of::<[i32; HISTORY_LEN]>());
    }
}

/// Saves or restores the active state's rolling rows and history into `active.saved`.
unsafe fn save_rows(restore: bool) {
    // SAFETY: Synchronizes GPU work before copying rolling buffers.
    unsafe {
        model_sync();
        if (*active).saved.is_null() {
            if restore {
                die_msg("no saved attention state");
            }
            (*active).saved =
                memory_host_alloc_required(&raw mut state_slot, saved_bytes()).cast::<u8>();
        }
        let mut p = (*active).saved;
        let copy_buf = |b: Buf, cursor: &mut *mut u8| {
            if b.size > 0 {
                if restore {
                    ptr::copy_nonoverlapping(*cursor, b.ptr, b.size);
                } else {
                    ptr::copy_nonoverlapping(b.ptr, *cursor, b.size);
                }
                *cursor = (*cursor).add(b.size);
            }
        };
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            copy_buf((*y).ring, &mut p);
            if (*y).kv_source != 0 {
                copy_buf((*y).cstate, &mut p);
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS {
                copy_buf((*draft_ptr(d)).ring, &mut p);
            }
        }
        let hbytes = size_of::<[i32; HISTORY_LEN]>();
        if restore {
            ptr::copy_nonoverlapping(p, history.cast::<u8>(), hbytes);
        } else {
            ptr::copy_nonoverlapping(history.cast::<u8>(), p, hbytes);
        }
    }
}

/// Captures a rewind point of the active state's rolling rows.
///
/// # Safety
/// `active` must point to a live initialized [`State`].
pub unsafe extern "C" fn deepseek_save_rewind_point() {
    // SAFETY: Caller ensures `active` is valid.
    unsafe { save_rows(false) };
}

/// Restores the active state's rolling rows from its saved rewind point.
///
/// # Safety
/// `active` must point to a live [`State`] with a previously saved rewind point.
pub unsafe extern "C" fn deepseek_restore_rewind_point() {
    // SAFETY: Caller ensures `active` is valid.
    unsafe { save_rows(true) };
}

/// Copies `s`'s rolling rows to `p` (`!restore`), or restores `p` into `s` (`restore`).
unsafe fn rolling(s: *mut State, mut p: *mut u8, restore: bool) {
    // SAFETY: Caller guarantees `p` holds `saved_bytes()` non-overlapping with `s`'s buffers.
    unsafe {
        let copy_buf = |b: Buf, cursor: &mut *mut u8| {
            if b.size > 0 {
                if restore {
                    ptr::copy_nonoverlapping(*cursor, b.ptr, b.size);
                } else {
                    ptr::copy_nonoverlapping(b.ptr, *cursor, b.size);
                }
                *cursor = (*cursor).add(b.size);
            }
        };
        for l in 0..LAYERS {
            let lu = l as usize;
            copy_buf((*s).ring[lu], &mut p);
            if (*layer_ptr(l)).kv_source != 0 {
                copy_buf((*s).cstate[lu], &mut p);
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS as usize {
                copy_buf((*s).dring[d], &mut p);
            }
        }
        let h = (&raw mut (*s).history).cast::<u8>();
        let hbytes = size_of::<[i32; HISTORY_LEN]>();
        if restore {
            ptr::copy_nonoverlapping(p, h, hbytes);
        } else {
            ptr::copy_nonoverlapping(h, p, hbytes);
        }
    }
}

/// Takes a snapshot of `s`'s rolling rows at `pos`, optionally copying `VOCAB` logits from `lg`.
///
/// # Safety
/// `s` must point to a live [`State`]; when non-null, `lg` must hold `VOCAB` readable floats.
pub unsafe extern "C" fn deepseek_snapshot_take(
    s: *mut State,
    pos: c_int,
    lg: *const f32,
) -> *mut Snapshot {
    // SAFETY: Synchronizes GPU before copying `s`'s rolling buffers into accounted host memory.
    unsafe {
        model_sync();
        let x = ops::xmalloc(size_of::<Snapshot>()).cast::<Snapshot>();
        let rows = memory_host_alloc_required(&raw mut state_slot, saved_bytes()).cast::<u8>();
        let logits_copy = if lg.is_null() {
            ptr::null_mut()
        } else {
            let bytes = (VOCAB as usize) * size_of::<f32>();
            let dst = memory_host_alloc_required(&raw mut state_slot, bytes).cast::<f32>();
            ptr::copy_nonoverlapping(lg, dst, VOCAB as usize);
            dst
        };
        ptr::write(
            x,
            Snapshot {
                pos,
                extent: LAYERS - 1,
                rows,
                logits: logits_copy,
            },
        );
        rolling(s, rows, false);
        x
    }
}

/// Restores rolling rows from full-state snapshot `x` into `s`.
///
/// # Safety
/// `s` and `x` must point to live initialized structs.
pub unsafe extern "C" fn deepseek_snapshot_restore(s: *mut State, x: *const Snapshot) {
    // SAFETY: Caller supplies live `s` and `x`.
    unsafe {
        if (*x).extent != LAYERS - 1 {
            die_msg("an encoder-only snapshot cannot restore a whole state");
        }
        model_sync();
        rolling(s, (*x).rows, true);
    }
}

/// Releases snapshot `x` and its accounted host buffers.
///
/// # Safety
/// `x` must be null or a pointer previously returned by `deepseek_snapshot_take` or `snapshot_alloc`.
pub unsafe extern "C" fn deepseek_snapshot_free(x: *mut Snapshot) {
    if x.is_null() {
        return;
    }
    // SAFETY: Frees accounted host allocations and C-heap `Snapshot` record once.
    unsafe {
        if !(*x).rows.is_null() {
            memory_host_free(&raw mut state_slot, (*x).rows.cast::<c_void>());
        }
        if !(*x).logits.is_null() {
            memory_host_free(&raw mut state_slot, (*x).logits.cast::<c_void>());
        }
        libc::free(x.cast::<c_void>());
    }
}

/// Returns total byte size of a snapshot with or without stored `VOCAB` logits.
///
/// # Safety
/// Must be called on the engine thread after state layout initialization.
pub unsafe extern "C" fn deepseek_snapshot_bytes(with_logits: c_int) -> usize {
    // SAFETY: Reads static state layout sizes.
    unsafe {
        saved_bytes()
            + if with_logits != 0 {
                (VOCAB as usize) * size_of::<f32>()
            } else {
                0
            }
    }
}

/// Returns the token position captured by snapshot `x`.
///
/// # Safety
/// `x` must point to a live [`Snapshot`].
pub unsafe extern "C" fn deepseek_snapshot_pos(x: *const Snapshot) -> c_int {
    // SAFETY: Caller supplies a live `Snapshot`.
    unsafe { (*x).pos }
}

/// Returns the last layer index stored inside snapshot `x` (`LAYERS - 1`, or `20` under CED).
///
/// # Safety
/// `x` must point to a live [`Snapshot`].
pub unsafe extern "C" fn deepseek_snapshot_extent(x: *const Snapshot) -> c_int {
    // SAFETY: Caller supplies a live `Snapshot`.
    unsafe { (*x).extent }
}

/// Returns a pointer to snapshot `x`'s stored logits, or null when absent.
///
/// # Safety
/// `x` must point to a live [`Snapshot`].
pub unsafe extern "C" fn deepseek_snapshot_logits(x: *const Snapshot) -> *const f32 {
    // SAFETY: Caller supplies a live `Snapshot`.
    unsafe { (*x).logits.cast_const() }
}

/// Describes (and optionally resizes) `s`'s paged global KV regions for state serialization.
pub(super) unsafe fn state_regions(
    s: *mut State,
    keep: c_int,
    positions: c_int,
    fill: c_int,
    out: *mut StateRegion,
) -> c_int {
    // SAFETY: Uses raw pointers across `model_sync` and KV page-table growth.
    unsafe {
        let cap_tokens = (*s).kv.npages * DS_KV_PAGE_TOKENS;
        if positions < 0 || keep < 0 || keep > positions || (fill == 0 && positions >= cap_tokens) {
            die_msg(&format!("invalid rows of {keep}..{positions} positions"));
        }
        model_sync();
        if fill != 0 {
            if keep == 0 {
                if kv_page_table_reset_writable(&raw mut (*s).kv, positions + 1) == 0 {
                    die_msg(&format!(
                        "out of memory sizing state to {positions} positions"
                    ));
                }
            } else {
                if keep >= cap_tokens {
                    die_msg(&format!(
                        "kept prefix {keep} exceeds state pages {cap_tokens}"
                    ));
                }
                let old_npages = (*s).kv.npages;
                if kv_page_table_prepare_write(&raw mut (*s).kv, keep, positions + 1 - keep) == 0 {
                    die_msg(&format!(
                        "out of memory extending state from {keep} to {positions} positions"
                    ));
                }
                let page_bytes = (*s).kv.layout.page_bytes;
                for p in old_npages..(*s).kv.npages {
                    let page = *(*s).kv.pages.add(p as usize);
                    ptr::write_bytes((*page).buf.ptr, 0, page_bytes);
                }
            }
            if !(*s).saved.is_null() {
                memory_host_free(&raw mut state_slot, (*s).saved.cast::<c_void>());
                (*s).saved = ptr::null_mut();
            }
        }
        let mut n = 0usize;
        let comp_u = comp_row_bytes() as u32;
        let key_u = key_row_bytes() as u32;
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            if (*y).kv_source == 0 {
                continue;
            }
            *out.add(n) = StateRegion {
                data: (*s).kv.host_ptrs.cast::<c_void>(),
                unit: comp_u,
                ratio: (*y).ratio as u32,
                guard: 1,
                lag: 0,
                page_rows: (*y).kv_page_rows,
                page_offset: (*y).comp_off,
            };
            n += 1;
            *out.add(n) = StateRegion {
                data: (*s).kv.host_ptrs.cast::<c_void>(),
                unit: key_u,
                ratio: (*y).ratio as u32,
                guard: 1,
                lag: 0,
                page_rows: (*y).kv_page_rows,
                page_offset: (*y).key_off,
            };
            n += 1;
        }
        n as c_int
    }
}

/// Forks global KV rows before `positions` (plus guard row) from `src` into inactive `dst` via CoW.
///
/// # Safety
/// `dst` and `src` must be distinct live [`State`] pointers and `dst` must not be active.
pub unsafe extern "C" fn deepseek_state_copy(dst: *mut State, src: *const State, positions: c_int) {
    // SAFETY: Caller provides distinct live states; `dst` is not active.
    unsafe {
        if ptr::eq(dst, active) || ptr::eq(dst.cast_const(), src) {
            die_msg("the attention state in use cannot be overwritten");
        }
        let src_cap = (*src).kv.npages * DS_KV_PAGE_TOKENS;
        if positions < 0 || positions >= src_cap {
            die_msg(&format!("invalid state copy of {positions} positions"));
        }
        model_sync();
        if kv_page_table_fork(&raw mut (*dst).kv, &raw const (*src).kv, positions + 1) == 0 {
            die_msg(&format!(
                "out of memory forking KV cache at {positions} positions"
            ));
        }
        if !(*dst).saved.is_null() {
            memory_host_free(&raw mut state_slot, (*dst).saved.cast::<c_void>());
            (*dst).saved = ptr::null_mut();
        }
    }
}

/// Describes snapshot `x` (or `s`'s rolling buffers at `pos`) as contiguous [`SnapshotPart`] slices.
pub(super) unsafe fn snapshot_parts(
    x: *mut Snapshot,
    s: *mut State,
    pos: c_int,
    out: *mut SnapshotPart,
    meta: *mut i32,
    nmeta: *mut c_int,
) -> c_int {
    // SAFETY: Caller supplies writable `out`, `meta`, and `nmeta` plus live `x` or `s`.
    unsafe {
        model_sync();
        let mut n = 0usize;
        *nmeta = SNAPSHOT_META_LEN;
        if !x.is_null() {
            *meta = (*x).pos;
            *meta.add(1) = (*x).extent;
            *out.add(n) = SnapshotPart {
                data: (*x).rows.cast::<c_void>(),
                bytes: saved_bytes(),
            };
            n += 1;
            if !(*x).logits.is_null() {
                *out.add(n) = SnapshotPart {
                    data: (*x).logits.cast::<c_void>(),
                    bytes: (VOCAB as usize) * size_of::<f32>(),
                };
                n += 1;
            }
            return n as c_int;
        }
        *meta = pos;
        *meta.add(1) = LAYERS - 1;
        for l in 0..LAYERS {
            let lu = l as usize;
            *out.add(n) = SnapshotPart {
                data: (*s).ring[lu].ptr.cast::<c_void>(),
                bytes: (*s).ring[lu].size,
            };
            n += 1;
            if (*layer_ptr(l)).kv_source != 0 {
                *out.add(n) = SnapshotPart {
                    data: (*s).cstate[lu].ptr.cast::<c_void>(),
                    bytes: (*s).cstate[lu].size,
                };
                n += 1;
            }
        }
        if opt.draft != 0 {
            for d in 0..DRAFTS as usize {
                *out.add(n) = SnapshotPart {
                    data: (*s).dring[d].ptr.cast::<c_void>(),
                    bytes: (*s).dring[d].size,
                };
                n += 1;
            }
        }
        *out.add(n) = SnapshotPart {
            data: (&raw mut (*s).history).cast::<c_void>(),
            bytes: size_of::<[i32; HISTORY_LEN]>(),
        };
        (n + 1) as c_int
    }
}

/// Allocates an empty whole-state [`Snapshot`] matching serialized `meta[..nmeta]`.
pub(super) unsafe fn snapshot_alloc(
    meta: *const i32,
    nmeta: c_int,
    with_logits: c_int,
) -> *mut Snapshot {
    // SAFETY: Caller supplies `meta` readable for `nmeta` elements.
    unsafe {
        if nmeta != SNAPSHOT_META_LEN || *meta.add(1) != LAYERS - 1 {
            return ptr::null_mut();
        }
        let x = ops::xmalloc(size_of::<Snapshot>()).cast::<Snapshot>();
        let rows = memory_host_alloc_required(&raw mut state_slot, saved_bytes()).cast::<u8>();
        let logits_buf = if with_logits != 0 {
            memory_host_alloc_required(&raw mut state_slot, (VOCAB as usize) * size_of::<f32>())
                .cast::<f32>()
        } else {
            ptr::null_mut()
        };
        ptr::write(
            x,
            Snapshot {
                pos: *meta,
                extent: *meta.add(1),
                rows,
                logits: logits_buf,
            },
        );
        x
    }
}

/// Rebuilds the active state's 3-token Engram history immediately preceding `pos`.
///
/// # Safety
/// When `pos > 0`, `tokens` must be readable for at least `pos` entries; `history` and
/// `ngram.map` must be initialized.
pub unsafe extern "C" fn deepseek_continue_at(tokens: *const c_int, pos: c_int) {
    // SAFETY: Caller provides `tokens[..pos]` and initialized `ngram.map`/`history`.
    unsafe {
        for s in 0..HISTORY_LEN as c_int {
            let t = if pos > s {
                *tokens.add((pos - 1 - s) as usize)
            } else {
                0
            };
            *history.add(s as usize) = if t < 0 {
                -1
            } else {
                *ngram.map.add(t as usize)
            };
        }
    }
}

/// Releases all individual expert holds and whole-layer holds owned by the active pass.
pub(super) unsafe fn held_release() {
    // SAFETY: Releases holds tracked in pass-swapped `held` and `held_layers`.
    unsafe {
        if held.n != 0 {
            ops::expert_store_release(
                experts_store,
                held.layer,
                (&raw const held.experts).cast::<c_int>(),
                held.n,
            );
            held.n = 0;
        }
        while held_layers != 0 {
            let l = held_layers.trailing_zeros() as c_int;
            held_layers &= held_layers - 1;
            ops::expert_store_release_layer(experts_store, l);
        }
    }
}

/// Rebinds `L`/`D` rolling buffers whenever a cooperative pass resumes on another state.
unsafe extern "C" fn rebind() {
    // SAFETY: Runs immediately after `pass.rs` swaps per-pass variables.
    unsafe {
        if !active.is_null() && !ptr::eq(active.cast_const(), bound) {
            bind(active.cast_const());
        }
    }
}

/// Creates a cooperative pass running `body(argument)` with DeepSeek's and store's swapped state.
///
/// # Safety
/// `body` must be safe to execute with `argument` on a 64 MiB pass stack; `experts_store` must
/// be initialized.
pub unsafe extern "C" fn deepseek_pass_new(
    body: unsafe extern "C" fn(*mut c_void),
    argument: *mut c_void,
) -> *mut Pass {
    // SAFETY: Registers static variable addresses plus store pass variables on the new `Pass`.
    unsafe {
        let own = pass_own_vars();
        let mut variables = [PassVariable {
            address: ptr::null_mut(),
            bytes: 0,
        }; PASS_OWN_COUNT + EXPERT_STORE_PASS_VARIABLES];
        variables[..PASS_OWN_COUNT].copy_from_slice(&own);
        let mut store_vars = [StorePassVariable {
            address: ptr::null_mut(),
            bytes: 0,
        }; EXPERT_STORE_PASS_VARIABLES];
        expert_store_write_pass_variables(experts_store, store_vars.as_mut_ptr());
        for (dst, src) in variables[PASS_OWN_COUNT..]
            .iter_mut()
            .zip(store_vars.iter())
        {
            *dst = from_store_pass_var(*src);
        }
        let pass = pass_new(body, argument, PASS_STACK_BYTES);
        let saved_active = active;
        let saved_history = history;
        active = &raw mut parked;
        history = (&raw mut parked.history).cast::<i32>();
        pass_set_variables(pass, variables.as_ptr(), variables.len() as c_int);
        active = saved_active;
        history = saved_history;
        pass_set_resume_callback(pass, Some(rebind));
        pass
    }
}

/// Initializes a newly started cooperative pass's own shared event and per-pass GPU buffers.
///
/// # Safety
/// Must be called once inside a pass created by [`deepseek_pass_new`] (or with `pass_own` set).
pub unsafe extern "C" fn deepseek_pass_begin() {
    // SAFETY: Duplicates constant-initialized fixed buffers and zeroes growable pass buffers.
    unsafe {
        event = ops::gpu_event_new(gpu);
        last_committed = 0;
        ops::expert_store_set_prompt_layer(experts_store, -1);
        active = &raw mut parked;
        history = (&raw mut parked.history).cast::<i32>();
        ptr::write_bytes(history.cast::<u8>(), 0, size_of::<[i32; HISTORY_LEN]>());
        held.n = 0;
        held_layers = 0;
        nrows = 0;
        request_rows = 0;
        pass_work_rows = 0;
        ptr::write_bytes((&raw mut step_layer_fast).cast::<u8>(), 0, LAYERS as usize);
        for buf in pass_request_buffer_ptrs() {
            *buf = EMPTY_BUF;
        }
        for buf in pass_work_buffer_ptrs() {
            *buf = EMPTY_BUF;
        }
        for buf in pass_fixed_buffer_ptrs() {
            let outer = *buf;
            if outer.size == 0 {
                continue;
            }
            if ptr::eq(buf, &raw mut LAYER_ADDRS) {
                // Each pass has a different expansion target in its indirect address table.
                layer_addr_gen = [u64::MAX; CACHE_LAYERS as usize];
                *buf = resident_alloc(outer.size);
                continue;
            }
            if ptr::eq(buf, &raw mut SCALE_LAYER) {
                *buf = resident_alloc(outer.size);
                continue;
            }
            let copy = zeros(outer.size);
            ptr::copy_nonoverlapping(outer.ptr, copy.ptr, outer.size);
            *buf = copy;
        }
    }
}

/// Unbinds the active state and shrinks prompt-sized per-pass and shared workspaces between calls.
pub(super) unsafe extern "C" fn deepseek_pass_release() {
    // SAFETY: Runs inside a cooperative pass between scheduler operations.
    unsafe {
        if !ptr::eq(active, &raw mut parked) {
            deepseek_set_state_in_use(&raw mut parked);
        }
        let small = small_work_rows();
        if request_rows > small || pass_work_rows > small {
            request_capacity(small);
        }
        set_shared_work_demand(pass_current().cast_const(), 0);
        if work_rows > small {
            let target = shared_work_target(small);
            resize_shared_work(target, small, true);
        }
    }
}

/// Synchronizes and releases all GPU buffers, holds, and shared event owned by the exiting pass.
///
/// # Safety
/// Must be called inside a pass initialized by [`deepseek_pass_begin`] before returning.
pub unsafe extern "C" fn deepseek_pass_end() {
    // SAFETY: Drains this pass's GPU work, releases holds, marks per-pass buffers free, shrinks shared.
    unsafe {
        model_sync();
        held_release();
        set_shared_work_demand(pass_current().cast_const(), 0);
        for buf in pass_request_buffer_ptrs() {
            ops::gpu_mark_to_free(buf);
        }
        for buf in pass_work_buffer_ptrs() {
            ops::gpu_mark_to_free(buf);
        }
        for buf in pass_fixed_buffer_ptrs() {
            ops::gpu_mark_to_free(buf);
        }
        ops::gpu_event_free(event);
        let small = small_work_rows();
        if work_rows > small {
            let target = shared_work_target(small);
            resize_shared_work(target, small, true);
        }
    }
}
