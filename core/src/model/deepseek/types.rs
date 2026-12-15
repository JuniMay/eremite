//! Constants, ABI-compatible structures, and Metal parameter layouts for DeepSeek V4.1 Flash.

use core::ffi::{CStr, c_char, c_int};
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::AtomicI32;

use crate::engine::expert_store::{ExpertStoreCounts, FileSpan, PassVariable as StorePassVariable};
use crate::engine::gguf::{
    GG_IQ1_M, GG_IQ1_S, GG_IQ2_S, GG_IQ2_XS, GG_IQ2_XXS, GG_IQ3_XXS, GG_Q2_K,
};
use crate::engine::kv_pages::{KvPageBackend, KvPageLayout, KvPageTable};
use crate::engine::pass::{Pass, PassVariable, ThreadsGroup};
use crate::engine::safetensors::Tensor as SafetensorsTensor;
use crate::engine::state_growth::StateGrowthPolicy;
use crate::engine::weights::Tensor as WeightTensor;
use crate::gpu::{Buf, GpuCommandBuffer, GpuEvent};
use crate::memory::{MemoryKind, MemoryRole, MemorySlot};
use crate::model::abi::{DeepSeekOptions, FamilyOptions, Options};

/// Image placeholder token ID (`<｜deepseek_image｜>`).
pub const IMAGE_TOKEN: c_int = 129_264;
/// Vision patch values (`3 x 14 x 14`), zero-padded to a multiple of 64.
pub const VIT_K: c_int = 640;

/// Hidden dimension of the model (`config.json`).
pub const DIM: c_int = 5120;
/// Number of transformer layers in the backbone.
pub const LAYERS: c_int = 40;
/// Vocabulary size in tokens.
pub const VOCAB: c_int = 129_280;
/// Number of parallel hyper-connection residual streams.
pub const HC: c_int = 4;
/// Float count of one row's hyper-connection mix vector.
pub const MIX: c_int = 24;
/// Bytes per residual stream element (BF16).
pub const STREAM_BYTES: c_int = 2;
/// Attention head count per layer.
pub const HEADS: c_int = 64;
/// Value/key head dimension.
pub const HEAD_DIM: c_int = 512;
/// Rotary position embedding dimension.
pub const ROPE_DIM: c_int = 64;
/// Low-rank query projection dimension.
pub const QRANK: c_int = 1280;
/// Output projection group count (`wo_a`).
pub const OGROUPS: c_int = 8;
/// Output projection rank per group (`wo_a`).
pub const ORANK: c_int = 1024;
/// Sliding attention window size in tokens.
pub const WINDOW: c_int = 128;
/// Routed experts per backbone layer.
pub const EXPERTS: c_int = 384;
/// Routed experts selected per token row in backbone layers.
pub const TOPK: c_int = 6;
/// Expert feed-forward intermediate dimension.
pub const INTER: c_int = 2304;
/// Sparse attention indexer head count.
pub const IDX_HEADS: c_int = 32;
/// Sparse attention indexer key/query dimension.
pub const IDX_DIM: c_int = 128;
/// Maximum global compressed rows selected per query by the indexer.
pub const IDX_TOPK: c_int = 512;
/// Engram hash rows retrieved per token per Engram layer (`3 orders * 8 heads`).
pub const ENGRAM_ROWS: c_int = 24;
/// Byte width of one quantized Engram embedding row.
pub const ENGRAM_DIM: c_int = 256;

/// Number of DSpark speculative draft stages (`n_mtp_layers`).
pub const DRAFTS: c_int = 3;
/// Routed experts per DSpark draft stage.
pub const DRAFT_EXPERTS: c_int = 128;
/// Routed experts selected per token row in each draft stage.
pub const DRAFT_TOPK: c_int = 3;
/// Maximum draft tokens proposed by DSpark per pass.
pub const BLOCK: c_int = 5;
/// Markov embedding elements appended to the residual by the confidence head.
pub(super) const MARKOV_RANK: usize = 256;
/// The base token and all proposed ids precede confidence logits in the pass buffer.
pub(super) const DRAFT_IDS: usize = BLOCK as usize + 1;
/// Noise token ID feeding drafted positions after the first.
pub const NOISE: c_int = 128_799;
/// Maximum speculative draft tokens accepted by the target verify pass.
pub const VERIFY_DRAFTS: c_int = 15;
/// Default rewind margin in tokens retained beyond each layer's window ring.
pub const REWIND: c_int = 8;
/// Maximum distinct sequences decoded together in one `deepseek_decode_rows` call.
pub const BATCH_ROWS: c_int = 8;
/// Power-of-two token span per shared copy-on-write KV page.
pub const DS_KV_PAGE_TOKENS: c_int = 256;
/// Total layers tracked by the expert cache (backbone plus DSpark stages).
pub const CACHE_LAYERS: c_int = LAYERS + DRAFTS;

/// RMSNorm epsilon constant from checkpoint configuration.
pub const NORM_EPS: f32 = 1e-20;
/// Hyper-connection normalization epsilon constant.
pub const HC_EPS: f32 = 1e-6;

/// Stored MXFP4 weight-code byte length of one expert (`w1`, `w2`, `w3` concatenated).
pub const EXPERT_W: u32 = 3 * 5_898_240;
/// Stored MXFP4 scale byte length of one expert (`w1`, `w2`, `w3` concatenated).
pub const EXPERT_S: u32 = 3 * 368_640;

/// Maximum rows executed in one prompt matrix batch.
pub const MB: c_int = 8192;
/// Block granularity for dependency-pruned decoder prefill regions.
pub const PRUNE_ROWS: c_int = 256;
/// Next-layer row threshold above which all experts are read ahead.
pub const BULK_ROWS: c_int = 4096;
/// Maximum rows handled by one multi-row vector-matrix kernel dispatch.
pub const KERNEL_ROWS: c_int = 8;
/// First backbone layer whose attention input is captured for DSpark drafting.
pub const TARGET: c_int = 37;
/// Predicted next-layer experts tracked per row.
pub const PREDICT: c_int = 16;
/// Maximum rows attended by one decoded token row (`WINDOW + IDX_TOPK`).
pub const ATT_ROWS: c_int = WINDOW + IDX_TOPK;
/// Maximum rows in one target verification pass (`VERIFY_DRAFTS + 1`).
pub const FEW: c_int = VERIFY_DRAFTS + 1;
/// Number of 64-row attention score chunks per decoded row.
pub const ATT_CHUNKS: c_int = ATT_ROWS / 64;
/// Bytes per gibibyte for progress logs.
pub const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Maximum columns per row in the shared BF16 matrix staging buffer `XB`.
pub const XB_K: c_int = 8192;
/// Query rows processed per tile in `attend_m`.
pub const QB_ROWS: c_int = 512;

/// Packed FP4 compressed KV row size (512 E2M1 codes + 32 E4M3 scales).
pub const PACKED_COMP_ROW_BYTES: c_int = HEAD_DIM / 2 + HEAD_DIM / 16;
/// Packed FP4 index key row size (128 E2M1 codes + 4 E8M0 scales).
pub const PACKED_KEY_ROW_BYTES: c_int = IDX_DIM / 2 + IDX_DIM / 32;
/// Initial KV page-table capacity in pages of [`DS_KV_PAGE_TOKENS`] tokens.
pub const KV_TABLE_START_PAGES: c_int = 64;
/// Maximum single growth step of the KV page table in pages.
pub const KV_TABLE_MAX_GROW_PAGES: c_int = 1024;
/// Alignment granularity of KV page-table growth in pages.
pub const KV_TABLE_ALIGN_PAGES: c_int = 64;

/// Indexer layer writing coarse candidate block bitmasks (`candidate_source_layer`).
pub const CAND_LAYER: c_int = 20;
/// Maximum candidate 8-token blocks retained by [`CAND_LAYER`].
pub const CAND_TOP: c_int = 2048;
/// Top predicted experts prefetched per upcoming layer while decoding.
pub const AHEAD: c_int = 3;
/// Predicted experts retained when cancelling stale unstarted read-aheads.
pub const KEEP: c_int = 6;
/// Per-row inflight read-ahead limit while decoding.
pub const INFLIGHT: c_int = 6;
/// Highest unselected router-logit experts credited as near misses per decode row.
pub const NEAR_MISSES: c_int = 10;
/// Highest-scoring selected experts per row protected from `--substitute` replacement.
pub const SUB_KEEP: c_int = 2;
/// Maximum small-batch row count using fused FP8 `wo_b` + `hc_post` kernels.
pub const MV_HC_POST_MAX_M: c_int = 2;
/// Maximum prompt rows held in one outer prefill pass chunk.
pub const CHUNK: c_int = 16_384;
/// Number of transformer blocks inside the vision encoder (`ViT`).
pub const VIT_LAYERS: usize = 32;
/// First layer index of the decoder half after encoder layer 20.
pub const DECODER_FIRST_LAYER: c_int = 21;
/// Boundary layer producing ratio-1 global KV rows.
pub const ENCODER_LAST_LAYER: c_int = 20;
/// Number of timing buckets recorded in `phase_s`.
pub const PHASE_BUCKETS: usize = 7;
/// Number of prior normalized tokens kept in each sequence's Engram history.
pub const HISTORY_LEN: usize = 3;
/// Number of learned image boundary marker embeddings (`start`, `end`, `newline`).
pub const IMAGE_MARKER_COUNT: usize = 3;
/// Stride in 32-bit slots between rows in the router output buffer `RT`.
pub const RT_ROW_INTS: usize = 16;
/// Offset in 32-bit slots of the routing weights within each `RT` row.
pub const RT_WEIGHT_OFFSET: usize = 8;
/// Byte stride of one single-row `ExpertRef` table inside `ETAB`.
pub const ROW_ETAB_BYTES: usize = 256;
/// Bytes reserved in `ETAB` per layer or draft stage.
pub const ETAB_STRIDE: usize = (FEW as usize) * (TOPK as usize) * size_of::<ExpertGroup>();
/// Maximum user images accepted when formatting a CLI chat turn.
pub const CHAT_MAX_IMAGES: c_int = 16;
/// Cooperative pass stack size in bytes (64 MiB).
pub const PASS_STACK_BYTES: usize = 64 << 20;
/// Target memory budget in bytes for the indexer score staging buffer `SC` (256 MiB).
pub const SCORE_BUF_TARGET_BYTES: usize = 256 << 20;
/// Maximum accepted `--ced` approximate replay token window.
pub const CED_MAX_TOKENS: c_int = 1 << 20;
/// Linear modulus sentinel disabling wrap-around for staged window rows.
pub const LINEAR_MOD: u32 = 1u32 << 30;
/// Number of `u32` words storing indirect up and down grid extents per layer (`2 * 3`).
pub const INDIRECT_WORDS_PER_LAYER: usize = 6;
/// Softplus linear-regime cutoff matching the Metal router kernel.
pub const ROUTER_SOFTPLUS_CUTOFF: f32 = 20.0;
/// Router weight scaling multiplier matching the Metal router kernel.
pub const ROUTER_WEIGHT_SCALE: f32 = 1.5;
/// Small constant preventing division by zero when normalizing substituted router weights.
pub const ROUTER_NORM_EPS: f32 = 1e-20;
/// Maximum allowed scaled FFN norm magnitude before MXFP4 FP16 staging overflow.
pub const MXFP4_STAGE_LIMIT: f32 = 511.75;
/// Rounding margin applied to `max(|ffn_norm|) * sqrt(DIM)` when validating MXFP4 staging.
pub const MXFP4_STAGE_MARGIN: f32 = 1.125;
/// Elements per quantized block in GGUF expert tensors.
pub const GGUF_BLOCK_ELEMS: u64 = 256;
/// Byte width of one 256-element `Q6_K` output-head block.
pub const GGUF_Q6_K_BLOCK_BYTES: u64 = 210;
/// Number of elements processed per threadgroup in vector-matrix products (`m <= 4` or BF16).
pub const MV_ROWS_PER_TG: u32 = 32;
/// Number of elements processed per threadgroup in wide FP8 vector-matrix products (`m > 4`).
pub const MV_WIDE_FP8_ROWS_PER_TG: u32 = 16;
/// Per-layer KV source indices in ascending order.
pub const KV_SOURCES: [c_int; 4] = [2, 8, 14, 20];
/// Per-layer sparse indexer source indices in ascending order.
pub const INDEX_SOURCES: [c_int; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
/// KV compression ratio for every backbone layer (`0` window-only, `2` 2:1, `1` 1:1).
pub const LAYER_RATIOS: [u8; LAYERS as usize] = [
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
];

/// Descriptor for one supported GGUF expert quantization type and its six Metal kernels.
#[derive(Clone, Copy)]
pub struct GgCodeSpec {
    /// ggml tensor type discriminant.
    pub ggml_type: c_int,
    /// Bytes per 256-value quantized block.
    pub bytes: u32,
    /// Kernel names `[up, down, up_g, down_g, up_m, down_m]`.
    pub kernels: [&'static CStr; 6],
}

/// All GGUF quantization formats supported for `--experts` backbone overrides.
pub const GG_CODE_SPECS: [GgCodeSpec; 7] = [
    GgCodeSpec {
        ggml_type: GG_Q2_K,
        bytes: 84,
        kernels: [
            c"gg_up_q2_k",
            c"gg_down_q2_k",
            c"gg_up_g_q2_k",
            c"gg_down_g_q2_k",
            c"gg_up_m_q2_k",
            c"gg_down_m_q2_k",
        ],
    },
    GgCodeSpec {
        ggml_type: GG_IQ2_XXS,
        bytes: 66,
        kernels: [
            c"gg_up_iq2_xxs",
            c"gg_down_iq2_xxs",
            c"gg_up_g_iq2_xxs",
            c"gg_down_g_iq2_xxs",
            c"gg_up_m_iq2_xxs",
            c"gg_down_m_iq2_xxs",
        ],
    },
    GgCodeSpec {
        ggml_type: GG_IQ2_XS,
        bytes: 74,
        kernels: [
            c"gg_up_iq2_xs",
            c"gg_down_iq2_xs",
            c"gg_up_g_iq2_xs",
            c"gg_down_g_iq2_xs",
            c"gg_up_m_iq2_xs",
            c"gg_down_m_iq2_xs",
        ],
    },
    GgCodeSpec {
        ggml_type: GG_IQ2_S,
        bytes: 82,
        kernels: [
            c"gg_up_iq2_s",
            c"gg_down_iq2_s",
            c"gg_up_g_iq2_s",
            c"gg_down_g_iq2_s",
            c"gg_up_m_iq2_s",
            c"gg_down_m_iq2_s",
        ],
    },
    GgCodeSpec {
        ggml_type: GG_IQ3_XXS,
        bytes: 98,
        kernels: [
            c"gg_up_iq3_xxs",
            c"gg_down_iq3_xxs",
            c"gg_up_g_iq3_xxs",
            c"gg_down_g_iq3_xxs",
            c"gg_up_m_iq3_xxs",
            c"gg_down_m_iq3_xxs",
        ],
    },
    GgCodeSpec {
        ggml_type: GG_IQ1_S,
        bytes: 50,
        kernels: [
            c"gg_up_iq1_s",
            c"gg_down_iq1_s",
            c"gg_up_g_iq1_s",
            c"gg_down_g_iq1_s",
            c"gg_up_m_iq1_s",
            c"gg_down_m_iq1_s",
        ],
    },
    GgCodeSpec {
        ggml_type: GG_IQ1_M,
        bytes: 56,
        kernels: [
            c"gg_up_iq1_m",
            c"gg_down_iq1_m",
            c"gg_up_g_iq1_m",
            c"gg_down_g_iq1_m",
            c"gg_up_m_iq1_m",
            c"gg_down_m_iq1_m",
        ],
    },
];

/// Compiled GGUF expert kernel IDs for one backbone layer (`up == 0` selects native MXFP4).
#[derive(Clone, Copy)]
pub struct GgKernels {
    /// Single-row gate/up kernel ID.
    pub up: c_int,
    /// Single-row down kernel ID.
    pub down: c_int,
    /// Grouped small-batch gate/up kernel ID.
    pub up_g: c_int,
    /// Grouped small-batch down kernel ID.
    pub down_g: c_int,
    /// Tiled prefill gate/up kernel ID.
    pub up_m: c_int,
    /// Tiled prefill down kernel ID.
    pub down_m: c_int,
}

impl GgKernels {
    /// Returns zeroed kernel indices selecting native MXFP4.
    pub const fn zeroed() -> Self {
        Self {
            up: 0,
            down: 0,
            up_g: 0,
            down_g: 0,
            up_m: 0,
            down_m: 0,
        }
    }
}

/// Routed expert entry read by single-row Metal MoE kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertRef {
    /// GPU virtual addresses of the expert's three matrices, or `0` when skipped.
    pub p: [u64; 3],
    /// Scalar routing weight for this expert.
    pub weight: f32,
    /// Alignment padding to 32 bytes.
    pub pad: f32,
}

/// Summary of the most recent prefill forward call.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DeepSeekForwardInfo {
    /// Total prompt tokens processed.
    pub tokens: c_int,
    /// Number of prefill chunks executed.
    pub chunks: c_int,
    /// Decoder token rows executed across chunks.
    pub decoder_tokens: c_int,
    /// Configured CED replay token count.
    pub ced_tokens: c_int,
    /// Non-zero when CED compaction applied.
    pub ced_applied: c_int,
    /// Non-zero when dependency pruning reduced decoder rows.
    pub prune_applied: c_int,
    /// Token rows run by layers `21..40`, summed across those layers.
    pub decoder_row_layers: c_int,
    /// Captured prefix snapshot position, or `-1` when none.
    pub prefix_tokens: c_int,
    /// Non-zero when the captured snapshot holds only encoder layers `0..=20`.
    pub prefix_encoder_only: c_int,
}

impl DeepSeekForwardInfo {
    /// Returns an all-zero forward summary suitable for `static mut`.
    pub const fn zeroed() -> Self {
        Self {
            tokens: 0,
            chunks: 0,
            decoder_tokens: 0,
            ced_tokens: 0,
            ced_applied: 0,
            prune_applied: 0,
            decoder_row_layers: 0,
            prefix_tokens: 0,
            prefix_encoder_only: 0,
        }
    }
}

/// Linear weight matrix descriptor (BF16 when `s.obj` is null, FP8 with scales otherwise).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lin {
    /// Weight buffer descriptor.
    pub w: Buf,
    /// Block scale buffer descriptor for FP8 weights, or empty for BF16.
    pub s: Buf,
    /// Output row count.
    pub n: c_int,
    /// Input column count.
    pub k: c_int,
    /// Rows per grouped input slice (`wo_a`), or `0` when ungrouped.
    pub group: c_int,
}

impl Lin {
    /// Returns an empty linear descriptor suitable for `static mut`.
    pub const fn zeroed() -> Self {
        Self {
            w: EMPTY_BUF,
            s: EMPTY_BUF,
            n: 0,
            k: 0,
            group: 0,
        }
    }
}

/// Weights, paging metadata, and bound rolling buffers for one backbone or draft layer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layer {
    /// Compression ratio (`0`, `1`, or `2`).
    pub ratio: c_int,
    /// Non-zero when this layer produces compressed KV rows and index keys.
    pub kv_source: c_int,
    /// Non-zero when this layer computes sparse attention index selections.
    pub index_source: c_int,
    /// Index of the KV source layer read by this layer.
    pub src: c_int,
    /// Low-rank query projection `wq_a`.
    pub wq_a: Lin,
    /// Full query projection `wq_b`.
    pub wq_b: Lin,
    /// Sliding-window key/value projection `wkv`.
    pub wkv: Lin,
    /// Grouped output projection `wo_a`.
    pub wo_a: Lin,
    /// Final attention output projection `wo_b`.
    pub wo_b: Lin,
    /// MoE router projection `gate`.
    pub gate: Lin,
    /// Shared expert gate projection `sh1`.
    pub sh1: Lin,
    /// Shared expert down projection `sh2`.
    pub sh2: Lin,
    /// Shared expert up projection `sh3`.
    pub sh3: Lin,
    /// Attention RMSNorm weight.
    pub attn_norm: Buf,
    /// FFN RMSNorm weight.
    pub ffn_norm: Buf,
    /// Query latent RMSNorm weight.
    pub q_norm: Buf,
    /// Window KV RMSNorm weight.
    pub kv_norm: Buf,
    /// Learned attention sink logits.
    pub sink: Buf,
    /// Router selection bias for text tokens.
    pub gate_bias: Buf,
    /// Router selection bias inside image spans (aliases `gate_bias` when absent).
    pub gate_bias_vl: Buf,
    /// Attention hyper-connection projection matrix.
    pub hc_attn_fn: Buf,
    /// Attention hyper-connection base mix vector.
    pub hc_attn_base: Buf,
    /// Attention hyper-connection scale vector.
    pub hc_attn_scale: Buf,
    /// FFN hyper-connection projection matrix.
    pub hc_ffn_fn: Buf,
    /// FFN hyper-connection base mix vector.
    pub hc_ffn_base: Buf,
    /// FFN hyper-connection scale vector.
    pub hc_ffn_scale: Buf,
    /// KV compressor value projection `c_wkv`.
    pub c_wkv: Lin,
    /// Ratio-2 KV compressor gate projection `c_wgate`.
    pub c_wgate: Lin,
    /// Indexer query projection `i_wq_b`.
    pub i_wq_b: Lin,
    /// Indexer head weight projection `i_wproj`.
    pub i_wproj: Lin,
    /// Indexer key projection `i_wk`.
    pub i_wk: Lin,
    /// KV compressor RMSNorm weight.
    pub c_norm: Buf,
    /// Indexer key RMSNorm weight.
    pub i_knorm: Buf,
    /// Engram value projection `e_wkv`.
    pub e_wkv: Lin,
    /// Pre-multiplied Engram query-key norm weight product `e_qk`.
    pub e_qk: Buf,
    /// Checkpoint tensor descriptor for quantized Engram embedding codes.
    pub e_codes: SafetensorsTensor,
    /// Checkpoint tensor descriptor for Engram embedding scales.
    pub e_scales: SafetensorsTensor,
    /// Bound sliding-window key ring `[RING][HEAD_DIM]` in BF16.
    pub ring: Buf,
    /// Bound ratio-2 compressor pending rows `[2 * PENDING][HEAD_DIM]` in FP32.
    pub cstate: Buf,
    /// Byte offset of this layer's compressed-row slice inside each shared KV page.
    pub comp_off: usize,
    /// Byte offset of this layer's index-key slice inside each shared KV page.
    pub key_off: usize,
    /// Log2 of compressed rows per KV page for this source layer.
    pub kv_page_shift: u32,
    /// Compressed rows per KV page for this source layer.
    pub kv_page_rows: u32,
}

impl Layer {
    /// Returns a zeroed layer record suitable for `static mut`.
    pub const fn zeroed() -> Self {
        Self {
            ratio: 0,
            kv_source: 0,
            index_source: 0,
            src: 0,
            wq_a: Lin::zeroed(),
            wq_b: Lin::zeroed(),
            wkv: Lin::zeroed(),
            wo_a: Lin::zeroed(),
            wo_b: Lin::zeroed(),
            gate: Lin::zeroed(),
            sh1: Lin::zeroed(),
            sh2: Lin::zeroed(),
            sh3: Lin::zeroed(),
            attn_norm: EMPTY_BUF,
            ffn_norm: EMPTY_BUF,
            q_norm: EMPTY_BUF,
            kv_norm: EMPTY_BUF,
            sink: EMPTY_BUF,
            gate_bias: EMPTY_BUF,
            gate_bias_vl: EMPTY_BUF,
            hc_attn_fn: EMPTY_BUF,
            hc_attn_base: EMPTY_BUF,
            hc_attn_scale: EMPTY_BUF,
            hc_ffn_fn: EMPTY_BUF,
            hc_ffn_base: EMPTY_BUF,
            hc_ffn_scale: EMPTY_BUF,
            c_wkv: Lin::zeroed(),
            c_wgate: Lin::zeroed(),
            i_wq_b: Lin::zeroed(),
            i_wproj: Lin::zeroed(),
            i_wk: Lin::zeroed(),
            c_norm: EMPTY_BUF,
            i_knorm: EMPTY_BUF,
            e_wkv: Lin::zeroed(),
            e_qk: EMPTY_BUF,
            e_codes: EMPTY_TENSOR,
            e_scales: EMPTY_TENSOR,
            ring: EMPTY_BUF,
            cstate: EMPTY_BUF,
            comp_off: 0,
            key_off: 0,
            kv_page_shift: 0,
            kv_page_rows: 0,
        }
    }
}

/// Per-sequence mutable KV cache, rolling window rings, draft rings, and Engram history.
#[repr(C)]
pub struct State {
    /// Per-layer sliding-window BF16 key ring buffers.
    pub ring: [Buf; LAYERS as usize],
    /// Per-layer pending compressor row buffers (populated for KV sources).
    pub cstate: [Buf; LAYERS as usize],
    /// Per-stage DSpark sliding-window key ring buffers.
    pub dring: [Buf; DRAFTS as usize],
    /// Reference-counted copy-on-write paged global KV table.
    pub kv: KvPageTable,
    /// Normalized IDs of the previous three tokens (`-1` for image positions).
    pub history: [i32; HISTORY_LEN],
    /// Saved rolling rows for `deepseek_save_rewind_point`, or null.
    pub saved: *mut u8,
}

impl State {
    /// Returns a zeroed sequence state suitable for `static mut` (`parked`).
    pub const fn zeroed() -> Self {
        Self {
            ring: [EMPTY_BUF; LAYERS as usize],
            cstate: [EMPTY_BUF; LAYERS as usize],
            dring: [EMPTY_BUF; DRAFTS as usize],
            kv: empty_kv_page_table(),
            history: [0; HISTORY_LEN],
            saved: ptr::null_mut(),
        }
    }
}

/// Captured rolling state snapshot at one prefix position, with optional logits.
#[repr(C)]
pub struct Snapshot {
    /// Token position where execution continues after restore.
    pub pos: c_int,
    /// Last layer stored in `rows` (`LAYERS - 1`, or `20` for CED encoder-only capture).
    pub extent: c_int,
    /// Accounted host buffer holding `saved_bytes()` of rolling rows and history.
    pub rows: *mut u8,
    /// Optional accounted host buffer holding `VOCAB` FP32 logits, or null.
    pub logits: *mut f32,
}

/// Active in-flight prefix snapshot capture state during prompt prefill.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PrefixCapture {
    /// Target capture token position, or `-1` when inactive.
    pub at: c_int,
    /// Non-zero when CED compaction restricts capture to layers `0..=20`.
    pub encoder_only: c_int,
    /// First token position whose DSpark tap rows are recorded.
    pub tap_first: c_int,
    /// Flags marking layers whose rolling buffers were captured.
    pub captured: [u8; LAYERS as usize],
    /// Destination pointers for each layer's window ring copy.
    pub ring: [*mut u8; LAYERS as usize],
    /// Destination pointers for each KV source layer's compressor row copy.
    pub cstate: [*mut u8; LAYERS as usize],
    /// Destination pointers for each draft stage's window ring copy.
    pub dring: [*mut u8; DRAFTS as usize],
    /// Destination pointer for the 3-token Engram history.
    pub history: *mut u8,
}

impl PrefixCapture {
    /// Returns an inactive prefix capture record (`at = -1`).
    pub const fn inactive() -> Self {
        Self {
            at: -1,
            encoder_only: 0,
            tap_first: 0,
            captured: [0; LAYERS as usize],
            ring: [ptr::null_mut(); LAYERS as usize],
            cstate: [ptr::null_mut(); LAYERS as usize],
            dring: [ptr::null_mut(); DRAFTS as usize],
            history: ptr::null_mut(),
        }
    }
}

/// Shared workspace row demand registered for one live cooperative pass.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PassWorkDemand {
    /// Pointer to the pass owning this demand record.
    pub pass: *const Pass,
    /// Rows currently needed by `pass` in shared workspace buffers.
    pub rows: c_int,
}

/// GPU event handle and target counter value for cooperative signal waits.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SignalWait {
    /// GPU shared event polled for completion.
    pub event: *mut GpuEvent,
    /// Target monotonic counter value.
    pub value: u64,
}

/// Sliding-window or linear staging coordinates passed to Metal attention kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Win {
    /// Position of the first row written or read.
    pub pos: u32,
    /// Base position subtracted prior to modulo indexing.
    pub base: u32,
    /// Ring modulus (or [`LINEAR_MOD`] for flat staging).
    pub modulus: u32,
}

/// Per-row attention parameters matching Metal's `Att` layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Att {
    /// Sliding-window coordinates for this row.
    pub win: Win,
    /// Lower position bound visible in the sliding window.
    pub first: u32,
    /// Non-zero when this row attends global compressed KV rows.
    pub comp_rows: u32,
    /// Non-zero when compressed KV rows are stored packed FP4 rather than BF16.
    pub packed: u32,
    /// Byte offset of this layer's compressed-row slice within each KV page.
    pub slice_off: u64,
    /// Log2 of compressed rows per page, or `0` for flat addressing.
    pub page_shift: u32,
    /// Alignment padding.
    pub pad: u32,
}

/// One tile of up to four `(row, slot)` pairs sharing a routed expert.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertGroup {
    /// GPU virtual addresses of the expert's three matrices.
    pub p: [u64; 3],
    /// Active pairs in this tile (`1..=4`).
    pub count: u32,
    /// Alignment padding.
    pub pad: u32,
    /// Token row indices for each active pair.
    pub row: [u16; 4],
    /// Ascending expert-ID slot indices for each active pair.
    pub slot: [u16; 4],
    /// Routing weights for each active pair.
    pub weight: [f32; 4],
}

/// Cached resident GPU virtual addresses for one expert of a layer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LayerExpertAddr {
    /// GPU virtual addresses of the expert's three matrices.
    pub p: [u64; 3],
    /// Alignment padding to 32 bytes.
    pub pad: u64,
}

/// Inline parameters for GPU-side resident expert group packing (`resolve_expert_groups`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ResolveParams {
    /// Batch row count.
    pub m: u32,
    /// Routed experts selected per row.
    pub topk: u32,
    /// Total experts in the layer.
    pub num_experts: u32,
    /// Indirect threadgroup X grid width for `moe_up_g`.
    pub up_x: u32,
    /// Indirect threadgroup X grid width for `moe_down_g`.
    pub down_x: u32,
    /// Non-zero copies `RT` into `FAST_RT` for post-sync stats.
    pub copy_rt: u32,
    /// Groups processed per threadgroup (`1`).
    pub grp_div: u32,
}

/// Per-row target ring buffer descriptor for `kv_window_batch`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvWinTarget {
    /// GPU virtual address of the target window ring buffer.
    pub ring: u64,
    /// Window coordinates for this row.
    pub win: Win,
    /// Alignment padding to 24 bytes.
    pub pad: u32,
}

/// Per-row buffers and window parameters for batched decode/verify attention.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AttTarget {
    /// GPU address of the query row.
    pub q: u64,
    /// GPU address of the window ring buffer.
    pub ring: u64,
    /// GPU address of the compressed KV buffer or page address table.
    pub comp: u64,
    /// GPU address of the index selections row.
    pub sel: u64,
    /// GPU address of the RoPE angle table.
    pub cs: u64,
    /// GPU address of the attention output row.
    pub o: u64,
    /// Window and compressed-row addressing metadata.
    pub at: Att,
}

/// Inline parameters for single-row matrix-vector kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Mv {
    /// Output row count.
    pub n: u32,
    /// Input column count.
    pub k: u32,
    /// Rows per grouped input slice (`n` when ungrouped).
    pub group_rows: u32,
    /// Input columns per group (`0` when ungrouped).
    pub group_k: u32,
    /// Non-zero rounds outputs to BF16 precision.
    pub round: u32,
    /// K-split factor across simdgroups (`1..=8`).
    pub split: u32,
}

/// Inline parameters for multi-row matrix-vector kernels (`m <= KERNEL_ROWS`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Mvm {
    /// Base single-row parameters.
    pub mv: Mv,
    /// Active row count.
    pub m: u32,
    /// Input row stride in floats.
    pub lda: u32,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// Inline parameters for matrix-matrix prefill kernels (`mm_fp8`, `mm_bf16`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Mm {
    /// Row count.
    pub m: u32,
    /// Output column count.
    pub n: u32,
    /// Inner reduction dimension.
    pub k: u32,
    /// Non-zero rounds outputs to BF16 precision.
    pub round: u32,
    /// Input row stride in elements.
    pub lda: u32,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// One weight matrix and output destination passed to `products`.
#[derive(Clone, Copy)]
pub struct Prod {
    /// Weight matrix descriptor.
    pub w: *const Lin,
    /// Output GPU buffer descriptor.
    pub out: *const Buf,
    /// Byte offset into `out`.
    pub off: usize,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// Inline parameters for `copy_rows` (FP32) and `copy_keys` (BF16) kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CopyParams {
    /// First logical position copied.
    pub first: u32,
    /// Number of consecutive positions copied.
    pub count: u32,
    /// Base position subtracted before source modulo indexing.
    pub src_base: u32,
    /// Source ring modulus.
    pub src_mod: u32,
    /// Base position subtracted before destination modulo indexing.
    pub dst_base: u32,
    /// Destination ring modulus.
    pub dst_mod: u32,
}

/// Context passed to the background worker reading Engram scale rows.
#[repr(C)]
pub struct EngramScaleTask {
    /// Open file descriptor of the scale tensor.
    pub fd: c_int,
    /// Byte offset of the scale tensor inside `fd`.
    pub off: u64,
    /// Row indices to read.
    pub rows: *const i64,
    /// Total row count to read.
    pub count: c_int,
    /// Destination byte pointer for scale rows.
    pub dst: *mut u8,
}

/// Contiguous slice of token rows processed together through a layer.
#[derive(Clone, Copy, Debug, Default)]
pub struct Batch {
    /// Number of rows in this batch.
    pub m: c_int,
    /// Sequence position of the first row.
    pub pos: c_int,
    /// Index of the first row inside request-wide buffers (`HS`, `MF`, `SEL`, `CAND`, `IMG`).
    pub row: c_int,
}

/// Inline parameters for `compress` and `index_key` Metal kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Groups {
    /// Compression ratio (`1` or `2`).
    pub ratio: u32,
    /// First token position of the first completed group.
    pub start: u32,
    /// Starting row index inside staging buffers `CK`/`CS`.
    pub row0: u32,
    /// Non-zero writes packed FP4 rows rather than BF16.
    pub packed: u32,
    /// Byte offset of the slice inside each KV page.
    pub slice_off: u64,
    /// Log2 of rows per KV page, or `0` for flat addressing.
    pub page_shift: u32,
    /// Alignment padding.
    pub pad: u32,
}

/// Inline parameters for `index_score`, `cand_topk`, and `index_topk` kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IndexParams {
    /// Sequence position of the first query row in this tile.
    pub pos: u32,
    /// Compression ratio (`1` or `2`).
    pub ratio: u32,
    /// Row stride of the score matrix `SC`.
    pub stride: u32,
    /// Words per row in candidate bitmask buffer `CAND`, or `0` when unmasked.
    pub cand: u32,
    /// Non-zero reads packed FP4 index keys rather than BF16.
    pub packed: u32,
    /// Log2 of index keys per KV page, or `0` for flat addressing.
    pub page_shift: u32,
    /// Byte offset of the index-key slice inside each KV page.
    pub slice_off: u64,
}

/// One router top-k descriptor passed to `route_top`.
#[derive(Clone, Copy)]
pub struct Routing {
    /// Router logits buffer.
    pub lg: *const Buf,
    /// Byte offset into `lg`.
    pub lg_off: usize,
    /// Layer providing `gate.n`, `gate_bias`, and `gate_bias_vl`.
    pub y: *const Layer,
    /// Destination buffer for selected expert indices (and weights if `weighted != 0`).
    pub out: *const Buf,
    /// Byte offset into `out`.
    pub off: usize,
    /// Number of experts selected per row.
    pub k: u32,
    /// Output row stride in 32-bit slots.
    pub stride: u32,
    /// Non-zero writes normalized routing weights after indices.
    pub weighted: u32,
}

/// Inline parameters copied per routing into `K_route`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RouteParams {
    /// Number of experts selected per row.
    pub k: u32,
    /// Output row stride in 32-bit slots.
    pub stride: u32,
    /// Total candidate experts (`gate.n`).
    pub n: u32,
    /// Non-zero outputs normalized routing weights.
    pub weighted: u32,
}

/// One expert tile dispatched by prefill grouped MoE kernels (`moe_up_m_q`, `moe_down_m`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeTile {
    /// GPU virtual addresses of the expert's three matrices.
    pub p: [u64; 3],
    /// Starting index in the sorted pairs and their input, hidden and output rows.
    pub start: u32,
    /// Pair count covered by this tile (`<= 32` for MXFP4, `<= 64` for GGUF).
    pub count: u32,
}

/// Currently held individual routed experts awaiting GPU completion in the active pass.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HeldExperts {
    /// Layer index of the held experts.
    pub layer: c_int,
    /// Number of entries populated in `experts`.
    pub n: c_int,
    /// Expert indices currently held against eviction.
    pub experts: [c_int; EXPERTS as usize],
}

impl HeldExperts {
    /// Returns an empty hold table suitable for `static mut`.
    pub const fn zeroed() -> Self {
        Self {
            layer: 0,
            n: 0,
            experts: [0; EXPERTS as usize],
        }
    }
}

/// Asynchronous background Engram row-reading state shared with the reader thread.
#[repr(C)]
pub struct Rows {
    /// Pointer to `n` per-token `[2][ENGRAM_ROWS]` table row index matrices.
    pub rows: *const [[i64; ENGRAM_ROWS as usize]; 2],
    /// Number of token rows being fetched.
    pub n: c_int,
    /// Completion task groups for Engram layer 0 (layer 1) and layer 1 (layer 14).
    pub read: [*mut ThreadsGroup; 2],
    /// Workspace slot reserving temporary `io_read_rows` host scratch.
    pub owner: *mut MemorySlot,
    /// Reserved byte count released in `rows_end`.
    pub reserved: u64,
    /// Destination pointers for quantized Engram codes (`EC[0]`, `EC[1]`).
    pub codes: [*mut u8; 2],
    /// Destination pointers for Engram scales (`ES[0]`, `ES[1]`).
    pub scales: [*mut u8; 2],
}

/// One transformer block inside the DeepSeek vision encoder (`ViT`).
#[derive(Clone, Copy)]
pub struct VitBlock {
    /// Pre-attention layer norm weight.
    pub norm1: Buf,
    /// Pre-MLP layer norm weight.
    pub norm2: Buf,
    /// Fused QKV projection bias.
    pub b_qkv: Buf,
    /// Attention output projection bias.
    pub b_o: Buf,
    /// Fused QKV projection weight.
    pub qkv: Lin,
    /// Attention output projection weight.
    pub o: Lin,
    /// SwiGLU gate+up projection weight.
    pub w1: Lin,
    /// SwiGLU down projection weight.
    pub w2: Lin,
}

impl VitBlock {
    /// Returns an empty vision transformer block suitable for `static mut`.
    pub const fn zeroed() -> Self {
        Self {
            norm1: EMPTY_BUF,
            norm2: EMPTY_BUF,
            b_qkv: EMPTY_BUF,
            b_o: EMPTY_BUF,
            qkv: Lin::zeroed(),
            o: Lin::zeroed(),
            w1: Lin::zeroed(),
            w2: Lin::zeroed(),
        }
    }
}

/// Registered weights of the DeepSeek ViT backbone and two-layer MLP aligner.
#[derive(Clone, Copy)]
pub struct VitState {
    /// Non-zero once vision weight descriptors have been registered.
    pub loaded: c_int,
    /// Padded patch projection (`1024 x VIT_K`).
    pub patch: Lin,
    /// First aligner linear layer.
    pub a1: Lin,
    /// Second aligner linear layer.
    pub a2: Lin,
    /// Patch projection bias.
    pub patch_b: Buf,
    /// Final ViT RMSNorm/LayerNorm weight.
    pub norm: Buf,
    /// First aligner bias.
    pub a1_b: Buf,
    /// Second aligner bias.
    pub a2_b: Buf,
    /// The 32 ViT transformer blocks.
    pub b: [VitBlock; VIT_LAYERS],
}

impl VitState {
    /// Returns an unloaded vision state suitable for `static mut`.
    pub const fn zeroed() -> Self {
        Self {
            loaded: 0,
            patch: Lin::zeroed(),
            a1: Lin::zeroed(),
            a2: Lin::zeroed(),
            patch_b: EMPTY_BUF,
            norm: EMPTY_BUF,
            a1_b: EMPTY_BUF,
            a2_b: EMPTY_BUF,
            b: [VitBlock::zeroed(); VIT_LAYERS],
        }
    }
}

/// All-zero empty GPU buffer descriptor constant.
pub const EMPTY_BUF: Buf = Buf {
    gpu: ptr::null_mut(),
    obj: ptr::null_mut(),
    ptr: ptr::null_mut(),
    size: 0,
    off: 0,
    address: 0,
    memory: ptr::null_mut(),
    allocated: 0,
};

/// All-zero empty safetensors descriptor constant.
pub const EMPTY_TENSOR: SafetensorsTensor = SafetensorsTensor {
    fd: 0,
    off: 0,
    size: 0,
    dtype: 0,
    shape: [0; 5],
    ndim: 0,
};

/// All-zero empty file span constant.
pub const EMPTY_FILE_SPAN: FileSpan = FileSpan {
    fd: 0,
    off: 0,
    len: 0,
};

/// All-zero empty command buffer value.
pub const fn empty_cmd() -> GpuCommandBuffer {
    GpuCommandBuffer {
        gpu: ptr::null_mut(),
        buffer: ptr::null_mut(),
        encoder: ptr::null_mut(),
        number: 0,
        in_queue: 0,
        concurrent: 0,
        parallel_depth: 0,
        needs_barrier: 0,
    }
}

/// All-zero empty expert store counter block.
pub const fn empty_store_counts() -> ExpertStoreCounts {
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

/// All-zero empty memory slot suitable for `static mut`.
pub const fn empty_memory_slot() -> MemorySlot {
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

/// All-zero empty KV page table suitable for `static mut`.
pub const fn empty_kv_page_table() -> KvPageTable {
    KvPageTable {
        backend: KvPageBackend {
            ctx: ptr::null_mut(),
            slot: ptr::null_mut(),
            alloc: None,
            release: None,
            commit: None,
            round_bytes: None,
        },
        layout: KvPageLayout {
            page_tokens: 0,
            page_shift: 0,
            slice_bytes: 0,
            slice_count: 0,
            page_bytes: 0,
            table_growth: StateGrowthPolicy {
                start_cap: 0,
                factor: 0,
                max_step: 0,
                align: 0,
                max_cap: 0,
            },
        },
        pages: ptr::null_mut(),
        host_ptrs: ptr::null_mut(),
        gpu_addrs: EMPTY_BUF,
        npages: 0,
        cap_pages: 0,
    }
}

/// Default zeroed DeepSeek runtime [`Options`] suitable for `static mut`.
pub const fn empty_options() -> Options {
    Options {
        ctx: 0,
        dump_fd: -1,
        routes_fd: -1,
        draft: 0,
        lookup: 0,
        quiet: 0,
        family: FamilyOptions {
            deepseek: DeepSeekOptions {
                substitute: 0.0,
                experts: ptr::null(),
                ced: 0,
                prefill_prune: 0,
                packed_state_rows: 0,
            },
        },
    }
}

/// Converts a [`SafetensorsTensor`] into the layout-identical [`WeightTensor`].
#[inline]
pub const fn to_weight_tensor(t: SafetensorsTensor) -> WeightTensor {
    WeightTensor {
        fd: t.fd,
        off: t.off,
        size: t.size,
        dtype: t.dtype,
        shape: t.shape,
        ndim: t.ndim,
    }
}

/// Converts an `expert_store` [`StorePassVariable`] into a `pass` [`PassVariable`].
#[inline]
pub const fn from_store_pass_var(v: StorePassVariable) -> PassVariable {
    PassVariable {
        address: v.address,
        bytes: v.bytes,
    }
}

/// Wrapper storing a static `*const c_char` inside an immutable `Sync` array.
#[repr(transparent)]
pub struct SyncCStrPtr(pub *const c_char);

// SAFETY: Holds only pointers to immutable static NUL-terminated strings or null.
unsafe impl Sync for SyncCStrPtr {}

/// Compile-time assertions mirroring the C `static_assert` Metal ABI invariants.
const _: () = {
    assert!(size_of::<ExpertRef>() == 32);
    assert!(size_of::<ExpertGroup>() == 64);
    assert!(size_of::<LayerExpertAddr>() == 32);
    assert!(size_of::<KvWinTarget>() == 24);
    assert!(size_of::<AttTarget>() == 88);
    assert!(size_of::<Groups>() == 32);
    assert!(size_of::<IndexParams>() == 32);
    assert!(size_of::<MoeTile>() == 32);
    assert!(ETAB_STRIDE >= (FEW as usize) * ROW_ETAB_BYTES);
    assert!(CACHE_LAYERS < 64);
    assert!(AHEAD >= 1 && AHEAD <= KEEP);
    assert!(CHUNK >= MB && CHUNK <= 32_768 && CHUNK % MB == 0);
    assert!(
        (QB_ROWS as usize) * (HEADS as usize) * (HEAD_DIM as usize)
            <= ((MB + 128) as usize) * (XB_K as usize)
    );
};
