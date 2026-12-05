//! Shared geometry constants, C-ABI kernel parameter structs, and low-level helpers
//! for the Nemotron model family.

use core::ffi::{c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use std::ffi::CString;

use crate::base::die_msg;
use crate::engine::expert_store::{ExpertStoreCounts, FileSpan};
use crate::engine::safetensors::{
    Tensor as StTensor, TensorIndex, tensor_index_get, tensor_index_has,
};
use crate::engine::weights::Tensor as WgTensor;
use crate::gpu::Buf;

/// Total transformer and state-space layers in the hybrid backbone.
pub const NEMO_LAYERS: usize = 52;
/// Number of Mamba-2 selective state-space layers in the backbone.
pub const NEMO_MAMBA_LAYERS: usize = 23;
/// Number of NoPE grouped-query attention layers in the backbone.
pub const NEMO_ATTN_LAYERS: usize = 6;
/// Number of mixture-of-experts layers in the backbone.
pub const NEMO_MOE_LAYERS: usize = 23;
/// Hidden representation width of the language model backbone.
pub const NEMO_DIM: usize = 2688;
/// Concatenated embedding and hidden width for the multi-token prediction head.
pub const NEMO_EH_DIM: usize = 2 * NEMO_DIM;
/// Output vocabulary size in tokens.
pub const NEMO_VOCAB: usize = 131_072;
/// Number of query attention heads per attention layer.
pub const NEMO_HEADS: usize = 32;
/// Number of key-value attention heads per attention layer.
pub const NEMO_KV_HEADS: usize = 2;
/// Width of each attention head in elements.
pub const NEMO_HEAD_DIM: usize = 128;
/// Total query projection width across all query heads.
pub const NEMO_Q_DIM: usize = NEMO_HEADS * NEMO_HEAD_DIM;
/// Total key or value projection width across all key-value heads.
pub const NEMO_KV_DIM: usize = NEMO_KV_HEADS * NEMO_HEAD_DIM;
/// Number of Mamba-2 state-space heads per layer.
pub const NEMO_MAMBA_HEADS: usize = 64;
/// Width of each Mamba-2 head in elements.
pub const NEMO_MAMBA_HEAD_DIM: usize = 64;
/// Total Mamba-2 inner projection width across all heads.
pub const NEMO_MAMBA_INNER: usize = NEMO_MAMBA_HEADS * NEMO_MAMBA_HEAD_DIM;
/// Number of Mamba-2 head groups for B, C, and gated RMSNorm.
pub const NEMO_MAMBA_GROUPS: usize = 8;
/// Recurrent state width per Mamba-2 head element.
pub const NEMO_MAMBA_STATE: usize = 128;
/// Combined B or C vector width across all Mamba-2 groups.
pub const NEMO_MAMBA_BC: usize = NEMO_MAMBA_GROUPS * NEMO_MAMBA_STATE;
/// Channel width entering the causal depthwise convolution in Mamba-2.
pub const NEMO_MAMBA_CONV_DIM: usize = NEMO_MAMBA_INNER + 2 * NEMO_MAMBA_BC;
/// Output width of the fused Mamba-2 input projection (`z`, `x`, `B`, `C`, `dt`).
pub const NEMO_MAMBA_IN_DIM: usize = NEMO_MAMBA_INNER + NEMO_MAMBA_CONV_DIM + NEMO_MAMBA_HEADS;
/// Kernel tap count of the causal depthwise convolution in Mamba-2.
pub const NEMO_MAMBA_CONV_K: usize = 4;
/// Saved prior-step rows kept in each Mamba-2 convolution state.
pub const NEMO_MAMBA_CONV_HIST: usize = NEMO_MAMBA_CONV_K - 1;
/// Number of routed experts in each mixture-of-experts layer.
pub const NEMO_EXPERTS: usize = 128;
/// Number of routed experts selected per token row.
pub const NEMO_TOPK: usize = 6;
/// Intermediate width of each routed expert feed-forward network.
pub const NEMO_MOE_INTER: usize = 1856;
/// Intermediate width of the always-resident shared expert network.
pub const NEMO_SHARED_INTER: usize = 3712;
/// Number of quantized weights sharing one E4M3 block scale in NVFP4.
pub const NEMO_NVFP4_BLOCK: usize = 16;
/// Maximum distinct sequence states decoded in one batched pass.
pub const NEMO_MAX_BATCH_ROWS: usize = 8;
/// Maximum sequential rows evaluated in one speculative verify pass.
pub const NEMO_MAX_VERIFY: usize = 16;
/// Maximum draft proposals produced per pass by the multi-token prediction head.
pub const NEMO_MTP_MAX_DRAFTS: c_int = 8;
/// Fixed power-of-two token count per shared KV page (multiple of 64-row attention tile).
pub const NEMO_KV_PAGE_TOKENS: usize = 256;
/// Packed KV head slices per attention layer inside one page (`k0`, `k1`, `v0`, `v1`).
pub const NEMO_KV_SLICES_PER_LAYER: usize = 2 * NEMO_KV_HEADS;

/// Bit shift locating the BF16 exponent and mantissa inside an IEEE-754 `f32`.
const BF16_SHIFT: u32 = 16;
/// Lower-half tie offset used for round-to-nearest-even BF16 conversion.
const BF16_HALF: u32 = 0x7FFF;
/// Bit mask retaining the upper 16 bits of an IEEE-754 `f32`.
const BF16_MASK: u32 = 0xFFFF_0000;

/// FNV-1a 64-bit hash offset basis.
const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;
/// FNV-1a 64-bit hash prime multiplier.
const FNV_PRIME: u64 = 1_099_511_628_211;

/// Empty GPU buffer descriptor suitable for `const` and static initialization.
pub(super) const EMPTY_BUF: Buf = Buf {
    gpu: ptr::null_mut(),
    obj: ptr::null_mut(),
    ptr: ptr::null_mut(),
    size: 0,
    off: 0,
    address: 0,
    memory: ptr::null_mut(),
    allocated: 0,
};

/// Empty file span descriptor suitable for static array initialization.
pub(super) const EMPTY_FILE_SPAN: FileSpan = FileSpan {
    fd: 0,
    off: 0,
    len: 0,
};

/// Zeroed expert store counters suitable for static initialization.
pub(super) const EMPTY_COUNTS: ExpertStoreCounts = ExpertStoreCounts {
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

/// One grouped-expert work tile matching `NemoMoeTile` in `nemotron.metal`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NemoMoeTile {
    /// Expert index in `0..128`.
    pub expert: u32,
    /// First pair index inside the grouped pair buffers.
    pub start: u32,
    /// Number of pairs belonging to this tile.
    pub count: u32,
    /// Explicit alignment padding word.
    pub pad: u32,
}

/// Layer block type inside the 52-layer Nemotron-H hybrid schedule.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum LayerKind {
    /// Mamba-2 selective state-space layer.
    #[default]
    Mamba = 0,
    /// NoPE grouped-query attention layer.
    Attn = 1,
    /// Mixture-of-experts layer with shared and routed experts.
    Moe = 2,
}

/// Base BF16 matrix-vector kernel parameters matching `kernels.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct MvParam {
    /// Output row count.
    pub n: u32,
    /// Input column count.
    pub k: u32,
    /// Group row count.
    pub group_rows: u32,
    /// Group column offset.
    pub group_k: u32,
    /// Non-zero rounds output values to BF16.
    pub round: u32,
    /// Split-K reduction factor.
    pub split: u32,
}

/// Batched BF16 matrix-vector kernel parameters matching `kernels.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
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

/// Tiled BF16 matrix-matrix kernel parameters matching `kernels.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct MmParam {
    /// Active batch row count.
    pub m: u32,
    /// Output column count.
    pub n: u32,
    /// Inner reduction width.
    pub k: u32,
    /// Non-zero rounds output values to BF16.
    pub round: u32,
    /// Input row stride in floats.
    pub lda: u32,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// Embedding and RMSNorm kernel parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct NormParam {
    /// Row width in floats.
    pub dim: u32,
    /// Non-zero rounds output values to BF16.
    pub round: u32,
    /// RMSNorm variance epsilon.
    pub eps: f32,
}

/// Per-tensor FP8 linear projection parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct Fp8LinParam {
    /// Active token rows.
    pub m: u32,
    /// Output width.
    pub n: u32,
    /// Inner width.
    pub k: u32,
    /// Activation selector (`0` none, `1` squared ReLU).
    pub act: u32,
    /// Non-zero adds the residual buffer into the output.
    pub has_res: u32,
    /// Non-zero rounds outputs to BF16.
    pub round: u32,
    /// Per-tensor weight scale multiplied by 256.
    pub scale: f32,
}

/// Dense NVFP4 linear projection parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct Nvfp4LinParam {
    /// Active token rows.
    pub m: u32,
    /// Output width.
    pub n: u32,
    /// Inner width.
    pub k: u32,
    /// Activation selector (`0` none, `1` squared ReLU).
    pub act: u32,
    /// Non-zero adds the residual buffer into the output.
    pub has_res: u32,
    /// Non-zero rounds outputs to BF16.
    pub round: u32,
    /// Per-tensor NVFP4 `weight_scale_2` scalar.
    pub scale2: f32,
}

/// Mamba-2 convolution, recurrence, and gated norm kernel parameters.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct MambaParam {
    /// Active token count.
    pub rows: u32,
    /// RMSNorm epsilon for gated group normalization.
    pub eps: f32,
}

/// Device GPU pointers for one sequence state's Mamba-2 buffers.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct MambaTarget {
    /// Device address of the layer's convolution history buffer.
    pub conv: u64,
    /// Device address of the layer's selective SSM state buffer.
    pub ssm: u64,
}

/// Device GPU pointers and token position for one sequence state's KV cache.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct KvTarget {
    /// Device address of page-table pointers or head-0 key buffer.
    pub k0: u64,
    /// Device address of head-1 key buffer (zero when paged).
    pub k1: u64,
    /// Device address of head-0 value buffer (zero when paged).
    pub v0: u64,
    /// Device address of head-1 value buffer (zero when paged).
    pub v1: u64,
    /// Token position of this state, or skip sentinel.
    pub pos: u32,
    /// Explicit alignment padding word.
    pub pad: u32,
}

/// QKV store and KV-only store kernel parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct QkvParam {
    /// Active token rows.
    pub rows: u32,
    /// Head-major query stride.
    pub q_stride: u32,
    /// Starting position for row 0 in single-state mode.
    pub pos0: u32,
    /// Non-zero when executing batched multi-state decode.
    pub batched: u32,
    /// Base byte offset of this layer's four KV slices inside a page.
    pub kv_base_off: u64,
    /// Byte length of one head slice inside a page.
    pub slice_bytes: u32,
    /// Base-2 logarithm of tokens per KV page.
    pub page_shift: u32,
}

/// Tiled causal attention prefill parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct AttnPrefillParam {
    /// Active query rows.
    pub rows: u32,
    /// Head-major query stride.
    pub q_stride: u32,
    /// Starting position for query row 0.
    pub pos0: u32,
    /// Total allocated KV buffer capacity in tokens.
    pub kv_cap: u32,
    /// Base byte offset of this layer's four KV slices inside a page.
    pub kv_base_off: u64,
    /// Byte length of one head slice inside a page.
    pub slice_bytes: u32,
    /// Base-2 logarithm of tokens per KV page.
    pub page_shift: u32,
}

/// Split-K FlashDecoding attention parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct AttnDecodeParam {
    /// Active query rows.
    pub rows: u32,
    /// Head-major query stride.
    pub q_stride: u32,
    /// Starting position for row 0 in single-state mode.
    pub pos0: u32,
    /// Active split-K partition count.
    pub nparts: u32,
    /// Allocated partition stride in partial reduction buffers.
    pub part_stride: u32,
    /// Non-zero when executing batched multi-state decode.
    pub batched: u32,
    /// Base byte offset of this layer's four KV slices inside a page.
    pub kv_base_off: u64,
    /// Byte length of one head slice inside a page.
    pub slice_bytes: u32,
    /// Base-2 logarithm of tokens per KV page.
    pub page_shift: u32,
}

/// Top-k sigmoid router parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct RouteParam {
    /// Active token rows.
    pub rows: u32,
    /// Total routed experts per layer.
    pub experts: u32,
    /// Experts selected per row.
    pub topk: u32,
    /// Multiplicative weight scaling factor.
    pub scale: f32,
}

/// Grouped MoE expert projection parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct MoeParam {
    /// Matrix output rows.
    pub n: u32,
    /// Matrix inner columns.
    pub k: u32,
    /// Active routed pair count.
    pub npairs: u32,
    /// Grouped work tile count.
    pub ntiles: u32,
}

/// MoE pair-reduction and residual addition parameters matching `nemotron.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct MoeCombineParam {
    /// Active token rows.
    pub rows: u32,
    /// Hidden width.
    pub dim: u32,
    /// Experts selected per row.
    pub topk: u32,
}

/// Multi-token prediction embedding-and-hidden concatenation parameters.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct MtpEhParam {
    /// Active token rows.
    pub rows: u32,
    /// Hidden width.
    pub dim: u32,
    /// Non-zero reads row 0 hidden state from the separate `h0` buffer.
    pub use_h0: u32,
    /// RMSNorm variance epsilon.
    pub eps: f32,
}

/// Per-expert FP8 GPU addresses and scales matching `NemoFp8ExpertRef`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct Fp8ExpertRef {
    /// Raw E4M3 `up_proj` device address.
    pub w_up: u64,
    /// Raw E4M3 `down_proj` device address.
    pub w_down: u64,
    /// Per-tensor `up_proj` weight scale multiplied by 256.
    pub s_up: f32,
    /// Per-tensor `down_proj` weight scale multiplied by 256.
    pub s_down: f32,
}

/// Winning logit and token index for one stage-1 unembed argmax threadgroup.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct ArgmaxPair {
    /// Maximum logit value found by the threadgroup.
    pub val: f32,
    /// First vocabulary index achieving `val`.
    pub idx: i32,
}

/// Fused BF16 unembed and first-maximum argmax parameters.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct UnembedParam {
    /// Vocabulary size in tokens.
    pub vocab: u32,
    /// Hidden width in floats.
    pub k: u32,
}

/// Per-expert NVFP4 GPU device addresses matching `NemoExpertRef`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct ExpertRef {
    /// Packed `up_proj` weight address.
    pub w_up: u64,
    /// Packed `up_proj` E4M3 block-scale address.
    pub s_up: u64,
    /// Packed `down_proj` weight address.
    pub w_down: u64,
    /// Packed `down_proj` E4M3 block-scale address.
    pub s_down: u64,
}

/// One per-tensor FP8 linear projection `[n, k]`.
#[derive(Clone, Copy)]
pub(super) struct Fp8Lin {
    /// Raw E4M3 weight buffer in GPU memory.
    pub w: Buf,
    /// Output rows.
    pub n: usize,
    /// Input columns.
    pub k: usize,
    /// Per-tensor weight scale multiplied by 256.
    pub scale: f32,
}

impl Fp8Lin {
    /// Empty projection descriptor for static initialization.
    pub const EMPTY: Self = Self {
        w: EMPTY_BUF,
        n: 0,
        k: 0,
        scale: 0.0,
    };
}

/// One dense NVFP4 linear projection `[n, k]`.
#[derive(Clone, Copy)]
pub(super) struct Nvfp4Lin {
    /// Packed U8 weight buffer `[n, k / 2]`.
    pub w: Buf,
    /// E4M3 block-scale buffer `[n, k / 16]`.
    pub sc: Buf,
    /// Output rows.
    pub n: usize,
    /// Input columns.
    pub k: usize,
    /// Per-tensor `weight_scale_2` scalar.
    pub scale2: f32,
}

impl Nvfp4Lin {
    /// Empty projection descriptor for static initialization.
    pub const EMPTY: Self = Self {
        w: EMPTY_BUF,
        sc: EMPTY_BUF,
        n: 0,
        k: 0,
        scale2: 0.0,
    };
}

/// Weights for one Mamba-2 selective state-space layer.
#[derive(Clone, Copy)]
pub(super) struct MambaLayer {
    /// Input projection `[10304, 2688]`.
    pub in_proj: Fp8Lin,
    /// Output projection `[2688, 4096]`.
    pub out_proj: Fp8Lin,
    /// Causal convolution filter `[6144, 4]` in FP32.
    pub conv_w: Buf,
    /// Causal convolution bias `[6144]` in FP32.
    pub conv_b: Buf,
    /// Exponentiated `A_log` `[64]` in FP32.
    pub a_exp: Buf,
    /// Skip connection `D` `[64]` in FP32.
    pub d_skip: Buf,
    /// Time-step bias `dt_bias` `[64]` in FP32.
    pub dt_bias: Buf,
    /// Gated group RMSNorm weight `[4096]` in FP32.
    pub norm_w: Buf,
}

impl MambaLayer {
    /// Empty layer descriptor for static initialization.
    pub const EMPTY: Self = Self {
        in_proj: Fp8Lin::EMPTY,
        out_proj: Fp8Lin::EMPTY,
        conv_w: EMPTY_BUF,
        conv_b: EMPTY_BUF,
        a_exp: EMPTY_BUF,
        d_skip: EMPTY_BUF,
        dt_bias: EMPTY_BUF,
        norm_w: EMPTY_BUF,
    };
}

/// Weights for one NoPE GQA 32/2 attention layer.
#[derive(Clone, Copy)]
pub(super) struct AttnLayer {
    /// Query projection `[4096, 2688]`.
    pub q: Nvfp4Lin,
    /// Key projection `[256, 2688]`.
    pub k: Nvfp4Lin,
    /// Value projection `[256, 2688]`.
    pub v: Nvfp4Lin,
    /// Output projection `[2688, 4096]`.
    pub o: Nvfp4Lin,
}

impl AttnLayer {
    /// Empty attention layer descriptor for static initialization.
    pub const EMPTY: Self = Self {
        q: Nvfp4Lin::EMPTY,
        k: Nvfp4Lin::EMPTY,
        v: Nvfp4Lin::EMPTY,
        o: Nvfp4Lin::EMPTY,
    };
}

/// Weights for one MoE layer's router, shared expert, and routed scale factors.
#[derive(Clone, Copy)]
pub(super) struct MoeLayer {
    /// BF16 router weight matrix `[128, 2688]`.
    pub router_w: Buf,
    /// FP32 router score correction bias `[128]`.
    pub router_bias: Buf,
    /// Always-resident NVFP4 shared expert up projection `[3712, 2688]`.
    pub shared_up: Nvfp4Lin,
    /// Always-resident NVFP4 shared expert down projection `[2688, 3712]`.
    pub shared_down: Nvfp4Lin,
    /// Per-expert FP32 `weight_scale_2` array `[128]` for `up_proj`.
    pub factor_up: Buf,
    /// Per-expert FP32 `weight_scale_2` array `[128]` for `down_proj`.
    pub factor_down: Buf,
}

impl MoeLayer {
    /// Empty MoE layer descriptor for static initialization.
    pub const EMPTY: Self = Self {
        router_w: EMPTY_BUF,
        router_bias: EMPTY_BUF,
        shared_up: Nvfp4Lin::EMPTY,
        shared_down: Nvfp4Lin::EMPTY,
        factor_up: EMPTY_BUF,
        factor_down: EMPTY_BUF,
    };
}

/// Weights for the repeated multi-token prediction draft module.
#[derive(Clone, Copy)]
pub(super) struct MtpModel {
    /// Embedding RMSNorm weights `[2688]` in FP32.
    pub enorm_w: Buf,
    /// Hidden-state RMSNorm weights `[2688]` in FP32.
    pub hnorm_w: Buf,
    /// Concatenated embedding and hidden projection `[2688, 5376]` in FP8.
    pub eh_proj: Fp8Lin,
    /// Layer-0 attention pre-norm weights `[2688]` in FP32.
    pub attn_norm_w: Buf,
    /// Layer-0 query projection in FP8.
    pub q: Fp8Lin,
    /// Layer-0 key projection in FP8.
    pub k: Fp8Lin,
    /// Layer-0 value projection in FP8.
    pub v: Fp8Lin,
    /// Layer-0 output projection in FP8.
    pub o: Fp8Lin,
    /// Layer-1 MoE pre-norm weights `[2688]` in FP32.
    pub moe_norm_w: Buf,
    /// Layer-1 final RMSNorm weights `[2688]` in FP32.
    pub final_norm_w: Buf,
    /// Layer-1 BF16 router weights `[128, 2688]`.
    pub router_w: Buf,
    /// Layer-1 FP32 router correction bias `[128]`.
    pub router_bias: Buf,
    /// Layer-1 FP8 shared expert up projection `[3712, 2688]`.
    pub shared_up: Fp8Lin,
    /// Layer-1 FP8 shared expert down projection `[2688, 3712]`.
    pub shared_down: Fp8Lin,
    /// Layer-1 FP8 routed expert `up_proj` buffers.
    pub exp_up: [Buf; NEMO_EXPERTS],
    /// Layer-1 FP8 routed expert `down_proj` buffers.
    pub exp_down: [Buf; NEMO_EXPERTS],
    /// Layer-1 FP8 routed expert `up_proj` scales multiplied by 256.
    pub exp_s_up: [f32; NEMO_EXPERTS],
    /// Layer-1 FP8 routed expert `down_proj` scales multiplied by 256.
    pub exp_s_down: [f32; NEMO_EXPERTS],
}

impl MtpModel {
    /// Empty multi-token prediction model descriptor for static initialization.
    pub const EMPTY: Self = Self {
        enorm_w: EMPTY_BUF,
        hnorm_w: EMPTY_BUF,
        eh_proj: Fp8Lin::EMPTY,
        attn_norm_w: EMPTY_BUF,
        q: Fp8Lin::EMPTY,
        k: Fp8Lin::EMPTY,
        v: Fp8Lin::EMPTY,
        o: Fp8Lin::EMPTY,
        moe_norm_w: EMPTY_BUF,
        final_norm_w: EMPTY_BUF,
        router_w: EMPTY_BUF,
        router_bias: EMPTY_BUF,
        shared_up: Fp8Lin::EMPTY,
        shared_down: Fp8Lin::EMPTY,
        exp_up: [EMPTY_BUF; NEMO_EXPERTS],
        exp_down: [EMPTY_BUF; NEMO_EXPERTS],
        exp_s_up: [0.0; NEMO_EXPERTS],
        exp_s_down: [0.0; NEMO_EXPERTS],
    };
}

/// Descriptor for one layer in the 52-layer hybrid backbone.
#[derive(Clone, Copy)]
pub(super) struct LayerDesc {
    /// Block type of this layer.
    pub kind: LayerKind,
    /// Index into the kind-specific layer array.
    pub sub_idx: usize,
    /// Pre-mixer RMSNorm weights `[2688]` in FP32.
    pub norm_w: Buf,
}

impl LayerDesc {
    /// Empty layer descriptor for static initialization.
    pub const EMPTY: Self = Self {
        kind: LayerKind::Mamba,
        sub_idx: 0,
        norm_w: EMPTY_BUF,
    };
}

/// Converts a safetensors descriptor into a weight-group tensor descriptor.
#[inline]
pub(super) const fn to_weight_tensor(t: StTensor) -> WgTensor {
    WgTensor {
        fd: t.fd,
        off: t.off,
        size: t.size,
        dtype: t.dtype,
        shape: t.shape,
        ndim: t.ndim,
    }
}

/// Rounds `v` to nearest BF16 (ties to even) and returns the raw 16-bit bits.
#[inline]
pub(super) fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    let rounded = u
        .wrapping_add(BF16_HALF)
        .wrapping_add((u >> BF16_SHIFT) & 1)
        & BF16_MASK;
    (rounded >> BF16_SHIFT) as u16
}

/// Rounds `v` to nearest BF16 (ties to even) and widens back to `f32`.
#[inline]
pub(super) fn round_bf16(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(v))
}

/// Converts one raw IEEE BF16 bit pattern to `f32`.
#[inline]
pub(super) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << BF16_SHIFT)
}

/// Rounds `n` up to a multiple of non-zero `align`.
#[inline]
pub(super) const fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

/// Computes the 64-bit FNV-1a hash of `bytes`.
#[inline]
pub(super) fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Allocates zeroed C-heap memory for `count` items of `T`, terminating on failure.
pub(super) fn c_alloc_zeroed<T>(count: usize) -> *mut T {
    let total = count
        .checked_mul(size_of::<T>())
        .unwrap_or_else(|| die_msg("out of memory (allocation size overflow)"));
    let alloc_bytes = total.max(1);
    // SAFETY: `alloc_bytes >= 1`; `libc::calloc` returns zeroed C-heap memory or null.
    let ptr_raw = unsafe { libc::calloc(1, alloc_bytes) };
    if ptr_raw.is_null() {
        die_msg(&format!("out of memory ({total} bytes)"));
    }
    ptr_raw.cast::<T>()
}

/// Copies `slice` into a freshly allocated C-heap array suitable for C `free()`.
pub(super) fn copy_slice_to_c_heap<T: Copy>(slice: &[T]) -> *mut T {
    let dst = c_alloc_zeroed::<T>(slice.len());
    if !slice.is_empty() {
        // SAFETY: `dst` was freshly allocated for `slice.len()` elements of `T`.
        unsafe { ptr::copy_nonoverlapping(slice.as_ptr(), dst, slice.len()) };
    }
    dst
}

/// Copies `bytes` plus a trailing NUL byte into a C-heap string buffer.
pub(super) fn copy_cstr_to_c_heap(bytes: &[u8]) -> *mut c_char {
    let dst = c_alloc_zeroed::<u8>(bytes.len() + 1);
    if !bytes.is_empty() {
        // SAFETY: `dst` holds `bytes.len() + 1` zeroed bytes and does not overlap `bytes`.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
    }
    dst.cast::<c_char>()
}

/// Allocates a `Vec<T>` filled with `len` copies of `value`, calling `die_msg` on OOM.
pub(super) fn vec_filled<T: Clone>(value: T, len: usize) -> Vec<T> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        let bytes = len.saturating_mul(size_of::<T>());
        die_msg(&format!("out of memory ({bytes} bytes)"));
    }
    out.resize(len, value);
    out
}

/// Writes a NUL-terminated error message into `error[..cap]` when non-null.
///
/// # Safety
/// When `error` is non-null and `cap > 0`, `error` must be writable for `cap` bytes.
pub(super) unsafe fn write_c_error(error: *mut c_char, cap: usize, msg: &str) {
    if error.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let take = bytes.len().min(cap - 1);
    // SAFETY: Caller guarantees `error` is writable for `cap` bytes and `take < cap`.
    unsafe {
        if take > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), error.cast::<u8>(), take);
        }
        *error.add(take) = 0;
    }
}

/// Looks up a required tensor named `name` in `index`, terminating if absent.
///
/// # Safety
/// `index` must point to a live `TensorIndex`.
pub(super) unsafe fn get_tensor(index: *const TensorIndex, name: &str) -> StTensor {
    let cname = CString::new(name)
        .unwrap_or_else(|_| die_msg(&format!("invalid tensor name containing NUL: {name}")));
    // SAFETY: `index` is live and `cname` is NUL-terminated matching `%s`.
    unsafe { tensor_index_get(index, c"%s".as_ptr(), cname.as_ptr()) }
}

/// Returns whether a tensor named `name` exists in `index`.
///
/// # Safety
/// `index` must point to a live `TensorIndex`.
pub(super) unsafe fn has_tensor(index: *const TensorIndex, name: &str) -> bool {
    let Ok(cname) = CString::new(name) else {
        return false;
    };
    // SAFETY: `index` is live and `cname` is NUL-terminated matching `%s`.
    unsafe { tensor_index_has(index, c"%s".as_ptr(), cname.as_ptr()) != 0 }
}

/// Reads an arbitrary byte slice `[rel_off .. rel_off + dst.len()]` from `tensor`, retrying `EINTR`.
pub(super) fn pread_tensor_slice(tensor: StTensor, rel_off: u64, dst: &mut [u8], tag: &str) {
    let bytes = dst.len() as u64;
    if rel_off > tensor.size || bytes > tensor.size - rel_off {
        die_msg(&format!("{tag}: tensor slice out of bounds"));
    }
    let mut done = 0usize;
    let mut off = tensor.off + rel_off;
    while done < dst.len() {
        // SAFETY: `dst[done..]` is writable for `dst.len() - done` bytes and `tensor.fd` is open.
        let n = unsafe {
            libc::pread(
                tensor.fd,
                dst.as_mut_ptr().add(done).cast::<c_void>(),
                dst.len() - done,
                off as libc::off_t,
            )
        };
        if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if n <= 0 {
            die_msg(&format!("{tag}: short read on safetensors weight"));
        }
        let got = n as usize;
        done += got;
        off += got as u64;
    }
}

/// Compile-time ABI layout checks for Metal kernel parameter structs.
const _: () = {
    assert!(size_of::<NemoMoeTile>() == 16);
    assert!(size_of::<MvParam>() == 24);
    assert!(size_of::<MvmParam>() == 36);
    assert!(size_of::<MmParam>() == 24);
    assert!(size_of::<NormParam>() == 12);
    assert!(size_of::<Fp8LinParam>() == 28);
    assert!(size_of::<Nvfp4LinParam>() == 28);
    assert!(size_of::<MambaParam>() == 8);
    assert!(size_of::<MambaTarget>() == 16);
    assert!(size_of::<KvTarget>() == 40);
    assert!(size_of::<QkvParam>() == 32);
    assert!(size_of::<AttnPrefillParam>() == 32);
    assert!(size_of::<AttnDecodeParam>() == 40);
    assert!(size_of::<RouteParam>() == 16);
    assert!(size_of::<MoeParam>() == 16);
    assert!(size_of::<MoeCombineParam>() == 12);
    assert!(size_of::<MtpEhParam>() == 16);
    assert!(size_of::<Fp8ExpertRef>() == 24);
    assert!(size_of::<ArgmaxPair>() == 8);
    assert!(size_of::<UnembedParam>() == 8);
    assert!(size_of::<ExpertRef>() == 32);
};
