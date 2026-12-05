//! Parallel Expert Perception audio encoder (`perception.safetensors`) for
//! Nemotron-3.5-Transcribe: 16 kHz log-mel frontend, 32-layer FP8/BF16 ASR
//! Transformer, 31-layer BF16 Sortformer speaker branch, subpixel upsampling,
//! thresholded sinusoidal speaker fusion, and 1280-to-2688 modality projection.

use core::cmp::Ordering;
use core::f64::consts::{LOG2_E, TAU};
use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use std::ffi::CString;

use crate::base::die_msg;
use crate::engine::pass::{PassWait, pass_wait};
use crate::engine::safetensors::{
    Tensor as StTensor, TensorIndex, tensor_index_close, tensor_index_open_file, tensor_read_exact,
    tensor_read_into,
};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_add_vector,
    weight_group_free, weight_group_load, weight_group_new, weight_group_required_bytes,
    weight_group_resident_bytes, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_run_kernel, gpu_select_kernel, gpu_sync, gpu_try_alloc_required,
};
use crate::memory::{MemoryAccount, MemorySlot, memory_pin};
use crate::platform::threads::{ThreadsPriority, parallel_for};

use super::params::{
    EMPTY_BUF, align_up, bf16_to_f32, c_alloc_zeroed, f32_to_bf16, get_tensor, round_bf16,
    to_weight_tensor, vec_filled, write_c_error,
};

/// Audio frontend sampling rate in Hz.
pub const NEMO_AUDIO_SAMPLE_RATE: usize = 16_000;
/// Short-time Fourier transform size in samples.
pub const NEMO_AUDIO_N_FFT: usize = 512;
/// Hann analysis window length in samples (25 ms at 16 kHz).
pub const NEMO_AUDIO_WIN_LEN: usize = 400;
/// Analysis hop length in samples (10 ms at 16 kHz).
pub const NEMO_AUDIO_HOP_LEN: usize = 160;
/// Number of non-negative STFT frequency bins.
pub const NEMO_AUDIO_N_BINS: usize = NEMO_AUDIO_N_FFT / 2 + 1;
/// Number of log-mel filterbank channels.
pub const NEMO_AUDIO_N_MELS: usize = 128;
/// Consecutive mel frames stacked into one encoder token (80 ms per token).
pub const NEMO_AUDIO_SUBSAMPLE: usize = 8;
/// Stacked input feature width per encoder token.
pub const NEMO_AUDIO_STACK_DIM: usize = NEMO_AUDIO_N_MELS * NEMO_AUDIO_SUBSAMPLE;

/// Hidden width of the ASR Transformer branch.
pub const NEMO_AUDIO_ASR_DIM: usize = 1280;
/// Attention head count of the ASR Transformer branch.
pub const NEMO_AUDIO_ASR_HEADS: usize = 10;
/// Per-head width of the ASR Transformer branch.
pub const NEMO_AUDIO_ASR_HEAD_DIM: usize = 128;
/// Feed-forward intermediate width of the ASR Transformer branch.
pub const NEMO_AUDIO_ASR_FFN: usize = 5120;
/// Layer count of the ASR Transformer branch.
pub const NEMO_AUDIO_ASR_LAYERS: usize = 32;
/// Half of the rotated RoPE dimensions in the ASR branch.
pub const NEMO_AUDIO_ASR_HALF_ROT: usize = 32;

/// Hidden width of the Sortformer speaker branch.
pub const NEMO_AUDIO_DIAR_DIM: usize = 512;
/// Attention head count of the Sortformer speaker branch.
pub const NEMO_AUDIO_DIAR_HEADS: usize = 8;
/// Per-head width of the Sortformer speaker branch.
pub const NEMO_AUDIO_DIAR_HEAD_DIM: usize = 64;
/// Feed-forward intermediate width of the Sortformer speaker branch.
pub const NEMO_AUDIO_DIAR_FFN: usize = 2048;
/// Layer count of the Sortformer speaker branch.
pub const NEMO_AUDIO_DIAR_LAYERS: usize = 31;
/// Half of the rotated RoPE dimensions in the Sortformer branch.
pub const NEMO_AUDIO_DIAR_HALF_ROT: usize = 32;
/// Projected channel width feeding the Sortformer speaker head.
pub const NEMO_AUDIO_DIAR_TF_DIM: usize = 192;
/// Maximum tracked speaker channels.
pub const NEMO_AUDIO_NUM_SPK: usize = 8;
/// Temporal upsampling factor of the subpixel speaker head (80 ms to 10 ms).
pub const NEMO_AUDIO_UP_FACTOR: usize = 8;
/// Kernel width of the subpixel upsampling 1D convolution.
pub const NEMO_AUDIO_CONV_K: usize = 3;

/// Modality projection output width matching the language model hidden width.
pub const NEMO_AUDIO_OUT_DIM: usize = 2688;

/// Core window length in tokens for long-form windowed inference (40 s).
pub const NEMO_AUDIO_ONLINE_TOKENS: usize = 500;
/// Left overlap context in tokens for long-form windowed inference (4 s).
pub const NEMO_AUDIO_CTX_LEFT_TOKENS: usize = 50;
/// Right overlap context in tokens for long-form windowed inference (4 s).
pub const NEMO_AUDIO_CTX_RIGHT_TOKENS: usize = 50;
/// Core window length in raw log-mel frames.
pub const NEMO_AUDIO_ONLINE_MEL_FRAMES: usize = NEMO_AUDIO_ONLINE_TOKENS * NEMO_AUDIO_SUBSAMPLE;
/// Retained speaker-cache length in frames for streaming Sortformer.
pub const NEMO_AUDIO_DIAR_SPKCACHE_LEN: usize = 188;
/// Rolling FIFO length in frames for streaming Sortformer.
pub const NEMO_AUDIO_DIAR_FIFO_LEN: usize = 40;
/// Frames popped from FIFO per streaming speaker-cache update.
pub const NEMO_AUDIO_DIAR_UPDATE_PERIOD: usize = 300;
/// Silence placeholder frames appended per speaker during compression.
pub const NEMO_AUDIO_DIAR_SIL_PER_SPK: usize = 1;

/// First-order pre-emphasis filter coefficient from `FilterbankFeatures`.
const PREEMPH_COEFF: f32 = 0.97;
/// Exact `2^-24` log floor guard (`0x3380_0000` in IEEE-754 binary32).
const LOG_ZERO_GUARD: f32 = f32::from_bits(0x3380_0000);
/// Denominator stabilizer added to per-feature standard deviation.
const NORM_EPS: f32 = 1e-5;
/// Variance epsilon for audio encoder LayerNorm kernels.
const LN_EPS: f32 = 1e-5;
/// Probability threshold gating speaker activity during fusion.
const SPK_THRESHOLD: f32 = 0.5;
/// Multiplicative scale applied to sinusoidal speaker kernel infusion.
const SPK_KERNEL_SCALE: f32 = 1.0;
/// Base frequency for rotary position embeddings.
const ROPE_BASE: f64 = 10_000.0;
/// Base frequency for the sinusoidal speaker fusion matrix.
const SINUSOID_BASE: f64 = 10_000.0;
/// Symmetric zero padding on each side of the waveform for centered STFT.
const STFT_PAD: usize = NEMO_AUDIO_N_FFT / 2;
/// Leading zero offset centering the 400-sample window inside 512 STFT samples.
const WIN_OFFSET: usize = (NEMO_AUDIO_N_FFT - NEMO_AUDIO_WIN_LEN) / 2;
/// Mel frames computed per parallel CPU worker block.
const MEL_FRAMES_PER_BLOCK: usize = 64;

/// Probability clamp lower bound in Sortformer speaker-cache log-odds scoring.
const SPK_PRED_SCORE_THRESH: f32 = 0.25;
/// Score bonus given to newly appended frames beyond `spkcache_len`.
const SPK_BOOST_LATEST: f32 = 0.05;
/// Fraction of per-speaker cache slots receiving the strong boost.
const SPK_STRONG_BOOST_RATE: f32 = 0.75;
/// Fraction of per-speaker cache slots receiving the weak boost.
const SPK_WEAK_BOOST_RATE: f32 = 1.5;
/// Minimum positive-score frames before suppressing overlapped frames.
const SPK_MIN_POS_RATE: f32 = 0.5;
/// Probability offset converted to additive log-score boost delta.
const SPK_BOOST_OFFSET: f32 = 0.5;
/// Speech activity probability threshold for keeping candidate frames.
const SPK_SPEECH_THRESH: f32 = 0.5;
/// Strong per-speaker top-K boost multiplier.
const SPK_STRONG_BOOST_SCALE: f32 = 2.0;
/// Weak per-speaker top-K boost multiplier.
const SPK_WEAK_BOOST_SCALE: f32 = 1.0;
/// Sentinel flat index placing disabled slots after all valid frames when sorted.
const SPK_MAX_INDEX: i32 = 99_999;

/// Base matrix tile dimension in `nemotron_audio.metal`.
const AUD_TILE: usize = 64;
/// Row tile dimension for packed FP8 matrix multiplication.
const AUD_FP8_M_TILE: usize = 128;
/// Threadgroup width for tiled matrix multiplication and FlashAttention kernels.
const AUD_MM_THREADS: u32 = 128;
/// Threadgroup width for row-wise LayerNorm and fusion kernels.
const AUD_ROW_THREADS: u32 = 256;
/// Threadgroup width for FP32-to-BF16 packing kernel.
const AUD_PACK_THREADS: u32 = 64;
/// Threadgroup width for subpixel upsampling kernel.
const AUD_UPSAMPLE_THREADS: u32 = 256;
/// Activation selector for identity output.
const AUD_ACT_NONE: u32 = 0;
/// Activation selector for exact GELU output.
const AUD_ACT_GELU: u32 = 1;
/// Activation selector for ReLU output.
const AUD_ACT_RELU: u32 = 2;
/// Factor undoing the exponent shift in fast E4M3 decoding (`2^8`).
const FP8_UNDO_SHIFT: f32 = 256.0;
/// Minimum tensor size in bytes before enabling aligned direct I/O reads.
const ALIGN_READ_MIN_BYTES: u64 = 1 << 20;
/// Bit mask verifying 16-byte file offset alignment for aligned direct reads.
const ALIGN_MASK: u64 = 15;
/// Number of fused attention projections packed into `w_qkv`.
const QKV_COUNT: usize = 3;
/// Vector width for `float4` packing grids.
const VEC4_WIDTH: usize = 4;
/// Precomputed RoPE table length covering streaming Sortformer windows with margin.
const MAX_ENCODER_ROPE_LEN: usize = 2048;

/// LayerNorm kernel parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudLnParam {
    /// Row width in floats.
    dim: u32,
    /// Non-zero rounds outputs to BF16.
    round: u32,
    /// LayerNorm variance epsilon.
    eps: f32,
}

/// FP32-to-BF16 packing kernel parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudPackParam {
    /// Valid input rows.
    rows: u32,
    /// Padded output rows.
    padded_rows: u32,
    /// Row width in floats.
    cols: u32,
}

/// Tiled FP8 or BF16 matrix multiplication parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudMmParam {
    /// Active input rows.
    m: u32,
    /// Output width.
    n: u32,
    /// Inner width.
    k: u32,
    /// 64-aligned weight row count.
    w_rows: u32,
    /// Activation mode code.
    act: u32,
    /// Non-zero adds bias vector.
    has_bias: u32,
    /// Non-zero adds residual matrix.
    has_res: u32,
    /// Non-zero rounds outputs to BF16.
    round: u32,
    /// Per-tensor FP8 weight scale multiplied by 256.
    scale: f32,
}

/// Fused QKV split, optional QK-norm, and RoPE parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudQkvParam {
    /// Active sequence rows.
    rows: u32,
    /// 64-aligned head-major sequence stride.
    seq_stride: u32,
    /// Number of attention heads.
    heads: u32,
    /// Width of each attention head.
    head_dim: u32,
    /// Half of rotated dimensions.
    half_rot: u32,
    /// Non-zero applies per-head LayerNorm to Q and K.
    qk_norm: u32,
    /// Per-head LayerNorm variance epsilon.
    eps: f32,
}

/// Bidirectional FlashAttention kernel parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudAttnParam {
    /// Active sequence rows.
    rows: u32,
    /// 64-aligned head-major sequence stride.
    seq_stride: u32,
    /// Number of attention heads.
    heads: u32,
    /// Attention inverse-sqrt scale multiplied by `log2(e)`.
    log2_scale: f32,
}

/// Subpixel 1D convolution upsampling parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudUpsampleParam {
    /// Encoder frame count.
    frames: u32,
    /// Input channel count.
    in_ch: u32,
    /// Temporal upsampling factor.
    up_factor: u32,
}

/// Temporal speaker-probability pooling parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudPoolParam {
    /// Encoder frame count.
    frames: u32,
    /// Temporal pooling factor.
    factor: u32,
    /// Speaker channel count.
    n_spk: u32,
}

/// Thresholded sinusoidal speaker fusion parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AudFuseParam {
    /// Active frame count.
    rows: u32,
    /// ASR feature width.
    dim: u32,
    /// Speaker channel count.
    n_spk: u32,
    /// LayerNorm variance epsilon.
    eps: f32,
    /// Speaker activity probability threshold.
    threshold: f32,
    /// Sinusoidal kernel infusion scale.
    scale: f32,
}

/// Compile-time ABI layout checks matching `nemotron_audio.metal`.
const _: () = {
    assert!(size_of::<AudLnParam>() == 12);
    assert!(size_of::<AudPackParam>() == 12);
    assert!(size_of::<AudMmParam>() == 36);
    assert!(size_of::<AudQkvParam>() == 28);
    assert!(size_of::<AudAttnParam>() == 16);
    assert!(size_of::<AudUpsampleParam>() == 12);
    assert!(size_of::<AudPoolParam>() == 12);
    assert!(size_of::<AudFuseParam>() == 24);
};

/// One linear projection weight matrix (per-tensor FP8 or BF16) with optional FP32 bias.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudLinear {
    /// Raw E4M3 `[n, k]` or padded BF16 `[w_rows, k]` weight buffer.
    w: Buf,
    /// Optional FP32 bias vector `[n]`.
    bias: Buf,
    /// Output width.
    n: usize,
    /// Input width.
    k: usize,
    /// 64-aligned row count stored in `w`.
    w_rows: usize,
    /// Non-zero for per-tensor FP8 weights, zero for BF16 weights.
    is_fp8: c_int,
    /// Non-zero when `bias` is present.
    has_bias: c_int,
    /// Per-tensor FP8 weight scale multiplied by 256.
    fp8_scale: f32,
}

/// Weights for one ASR or Sortformer Transformer encoder block.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudBlock {
    /// Pre-attention LayerNorm weight vector in FP32.
    norm1_w: Buf,
    /// Pre-attention LayerNorm bias vector in FP32.
    norm1_b: Buf,
    /// Pre-FFN LayerNorm weight vector in FP32.
    norm2_w: Buf,
    /// Pre-FFN LayerNorm bias vector in FP32.
    norm2_b: Buf,
    /// Optional per-head query LayerNorm weight in FP32.
    q_norm_w: Buf,
    /// Optional per-head query LayerNorm bias in FP32.
    q_norm_b: Buf,
    /// Optional per-head key LayerNorm weight in FP32.
    k_norm_w: Buf,
    /// Optional per-head key LayerNorm bias in FP32.
    k_norm_b: Buf,
    /// Fused query-key-value projection.
    w_qkv: AudLinear,
    /// Attention output projection.
    out_proj: AudLinear,
    /// Feed-forward expansion projection.
    ffn_up: AudLinear,
    /// Feed-forward contraction projection.
    ffn_down: AudLinear,
}

/// Context for copying a BF16 matrix into a zero-padded 64-aligned GPU buffer.
#[repr(C)]
#[derive(Clone, Copy)]
struct PadBf16Param {
    /// Source BF16 tensor on disk.
    src: StTensor,
}

/// Context for generating a precomputed RoPE cosine or sine lookup table.
#[repr(C)]
#[derive(Clone, Copy)]
struct RopeFillParam {
    /// Maximum supported sequence length.
    max_len: c_int,
    /// Half of rotated dimensions per head.
    half_rot: c_int,
    /// Non-zero writes sine entries, zero writes cosine entries.
    is_sin: c_int,
}

/// Context for generating the sinusoidal speaker fusion matrix.
#[repr(C)]
#[derive(Clone, Copy)]
struct SinusoidFillParam {
    /// Number of speaker channels.
    n_spk: c_int,
    /// ASR feature width.
    dim: c_int,
}

/// Shared read-only and disjoint-write pointers for parallel log-mel block computation.
struct MelJob {
    /// Pre-emphasized zero-padded waveform slice pointer.
    padded: *const f32,
    /// Hann analysis window pointer of length 400.
    window: *const f32,
    /// Mel filterbank matrix pointer `[128, 257]`.
    fb: *const f32,
    /// Output log-mel buffer pointer `[frames, 128]`.
    out_mel: *mut f32,
    /// Total log-mel frame count.
    frames: usize,
    /// Frames processed per parallel block.
    block: usize,
}

// SAFETY: Worker indices touch strictly disjoint output row ranges inside `out_mel`
// and only perform shared reads from `padded`, `window`, and `fb`.
unsafe impl Sync for MelJob {}

/// Score-index pair used for top-K Sortformer speaker-cache frame selection.
#[derive(Clone, Copy)]
struct ScoreEntry {
    /// Frame importance score.
    score: f32,
    /// Frame or flat speaker-frame index.
    index: i32,
}

/// Streaming Sortformer speaker cache and FIFO held on host across long-form windows.
struct DiarStreamState {
    /// Retained speaker-cache embeddings `[188, 512]`.
    spkcache: Vec<f32>,
    /// Retained speaker-cache probabilities `[188, 8]`.
    spkcache_preds: Vec<f32>,
    /// Valid frames currently stored in `spkcache`.
    spkcache_len: usize,
    /// True after speaker-cache compression has run at least once.
    spkcache_compressed: bool,
    /// Rolling FIFO pre-encoded embeddings `[fifo_len, 512]`.
    fifo: Vec<f32>,
    /// Rolling FIFO speaker probabilities `[fifo_len, 8]`.
    fifo_preds: Vec<f32>,
    /// Valid frames currently stored in `fifo`.
    fifo_len: usize,
}

/// Loaded Parallel Expert Perception Encoder handle.
#[repr(C)]
pub struct NemoAudioEncoder {
    /// Owning GPU handle.
    gpu: *mut Gpu,
    /// Workspace memory slot used for temporary GPU scratch buffers.
    work: *mut MemorySlot,
    /// Open `perception.safetensors` tensor index.
    index: *mut TensorIndex,
    /// Reloadable GPU weight group holding all perception tensors.
    weights: *mut WeightGroup,
    /// Compiled `nemo_aud_layernorm` kernel identifier.
    k_ln: c_int,
    /// Compiled `nemo_aud_f32_to_bf16` kernel identifier.
    k_pack: c_int,
    /// Compiled `nemo_aud_mm_fp8` kernel identifier.
    k_mm_fp8: c_int,
    /// Compiled `nemo_aud_mm_bf16` kernel identifier.
    k_mm_bf16: c_int,
    /// Compiled `nemo_aud_qkv_prep` kernel identifier.
    k_qkv: c_int,
    /// Compiled `nemo_aud_flash_attn_64` kernel identifier.
    k_attn64: c_int,
    /// Compiled `nemo_aud_flash_attn_128` kernel identifier.
    k_attn128: c_int,
    /// Compiled `nemo_aud_subpixel_upsample` kernel identifier.
    k_upsample: c_int,
    /// Compiled `nemo_aud_diar_pool` kernel identifier.
    k_pool: c_int,
    /// Compiled `nemo_aud_fuse` kernel identifier.
    k_fuse: c_int,
    /// Host-resident Hann analysis window `[400]`.
    window: [f32; NEMO_AUDIO_WIN_LEN],
    /// Host-resident mel filterbank matrix `[128, 257]`.
    fb: [f32; NEMO_AUDIO_N_MELS * NEMO_AUDIO_N_BINS],
    /// Host-resident learnable Sortformer silence embedding `[512]`.
    learnable_sil_emb: [f32; NEMO_AUDIO_DIAR_DIM],
    /// Shared BF16-rounded RoPE cosine table `[2048, 32]`.
    rope_cos: Buf,
    /// Shared BF16-rounded RoPE sine table `[2048, 32]`.
    rope_sin: Buf,
    /// Fixed sinusoidal speaker fusion matrix `[8, 1280]`.
    diar_kernel: Buf,
    /// ASR input projection `[1280, 1024]`.
    asr_pre_proj: AudLinear,
    /// ASR embedding LayerNorm weight `[1280]`.
    asr_embed_nw: Buf,
    /// ASR embedding LayerNorm bias `[1280]`.
    asr_embed_nb: Buf,
    /// ASR final LayerNorm weight `[1280]`.
    asr_final_nw: Buf,
    /// ASR final LayerNorm bias `[1280]`.
    asr_final_nb: Buf,
    /// ASR 32-layer Transformer blocks.
    asr_layers: [AudBlock; NEMO_AUDIO_ASR_LAYERS],
    /// Sortformer input projection `[512, 1024]`.
    diar_pre_proj: AudLinear,
    /// Sortformer embedding LayerNorm weight `[512]`.
    diar_embed_nw: Buf,
    /// Sortformer embedding LayerNorm bias `[512]`.
    diar_embed_nb: Buf,
    /// Sortformer final LayerNorm weight `[512]`.
    diar_final_nw: Buf,
    /// Sortformer final LayerNorm bias `[512]`.
    diar_final_nb: Buf,
    /// Sortformer 31-layer Transformer blocks.
    diar_layers: [AudBlock; NEMO_AUDIO_DIAR_LAYERS],
    /// Sortformer post-encoder projection `[192, 512]`.
    diar_enc_proj: AudLinear,
    /// Subpixel upsampling convolution weight `[1536, 192, 3]` in BF16.
    diar_up_w: Buf,
    /// Subpixel upsampling convolution bias `[1536]` in FP32.
    diar_up_b: Buf,
    /// Speaker head hidden-to-hidden projection `[192, 192]`.
    diar_h2h: AudLinear,
    /// Speaker head hidden-to-speakers projection `[8, 192]`.
    diar_h2spks: AudLinear,
    /// Pre-fusion ASR LayerNorm weight `[1280]`.
    asr_fuse_nw: Buf,
    /// Pre-fusion ASR LayerNorm bias `[1280]`.
    asr_fuse_nb: Buf,
    /// Pre-fusion speaker LayerNorm weight `[8]`.
    diar_fuse_nw: Buf,
    /// Pre-fusion speaker LayerNorm bias `[8]`.
    diar_fuse_nb: Buf,
    /// Final modality projection `[2688, 1280]`.
    proj: AudLinear,
}

/// Temporary GPU scratch buffers released automatically on drop.
struct AudScratch {
    /// Stacked mel input buffer.
    input: Buf,
    /// Residual stream hidden state buffer.
    h: Buf,
    /// LayerNorm output scratch buffer.
    norm: Buf,
    /// Fused QKV projection buffer.
    qkv: Buf,
    /// Head-major BF16 query buffer.
    q_hm: Buf,
    /// Head-major BF16 key buffer.
    k_hm: Buf,
    /// Head-major BF16 value buffer.
    v_hm: Buf,
    /// Attention output buffer.
    attn_out: Buf,
    /// Feed-forward intermediate activation buffer.
    ffn: Buf,
    /// Packed BF16 input buffer used by FP8 matrix multiplication.
    x_bf16: Buf,
    /// Sortformer projected 192-wide state buffer.
    diar_proj: Buf,
    /// Subpixel upsampled ReLU state buffer.
    diar_up: Buf,
    /// Intermediate 192-wide speaker head state buffer.
    diar_h1: Buf,
    /// Upsampled 10 ms speaker logits buffer.
    diar_logits: Buf,
    /// Pooled 80 ms speaker probability buffer.
    diar_probs: Buf,
    /// Chunked ASR states fed into speaker fusion.
    fuse_asr: Buf,
    /// Chunked speaker probabilities fed into speaker fusion.
    fuse_probs: Buf,
    /// Speaker-fused ASR feature buffer.
    fused: Buf,
    /// Projected 2688-wide modality embedding buffer.
    proj_out: Buf,
}

impl Default for AudScratch {
    fn default() -> Self {
        Self {
            input: EMPTY_BUF,
            h: EMPTY_BUF,
            norm: EMPTY_BUF,
            qkv: EMPTY_BUF,
            q_hm: EMPTY_BUF,
            k_hm: EMPTY_BUF,
            v_hm: EMPTY_BUF,
            attn_out: EMPTY_BUF,
            ffn: EMPTY_BUF,
            x_bf16: EMPTY_BUF,
            diar_proj: EMPTY_BUF,
            diar_up: EMPTY_BUF,
            diar_h1: EMPTY_BUF,
            diar_logits: EMPTY_BUF,
            diar_probs: EMPTY_BUF,
            fuse_asr: EMPTY_BUF,
            fuse_probs: EMPTY_BUF,
            fused: EMPTY_BUF,
            proj_out: EMPTY_BUF,
        }
    }
}

impl Drop for AudScratch {
    fn drop(&mut self) {
        let list = [
            &raw mut self.input,
            &raw mut self.h,
            &raw mut self.norm,
            &raw mut self.qkv,
            &raw mut self.q_hm,
            &raw mut self.k_hm,
            &raw mut self.v_hm,
            &raw mut self.attn_out,
            &raw mut self.ffn,
            &raw mut self.x_bf16,
            &raw mut self.diar_proj,
            &raw mut self.diar_up,
            &raw mut self.diar_h1,
            &raw mut self.diar_logits,
            &raw mut self.diar_probs,
            &raw mut self.fuse_asr,
            &raw mut self.fuse_probs,
            &raw mut self.fused,
            &raw mut self.proj_out,
        ];
        for buf in list {
            // SAFETY: Each pointer targets a distinct `Buf` owned by `self` after GPU completion.
            unsafe {
                if (*buf).is_valid() {
                    gpu_free(buf);
                }
            }
        }
    }
}

/// Parameters grouping one linear projection dispatch.
struct LinearCall<'a> {
    /// Weight descriptor to multiply by.
    lin: &'a AudLinear,
    /// Input activation buffer.
    x: &'a Buf,
    /// Packed BF16 scratch buffer used when `lin.is_fp8 != 0`.
    x_bf16: &'a Buf,
    /// Optional residual buffer added into the output.
    res: Option<&'a Buf>,
    /// Output buffer.
    y: &'a Buf,
    /// Active input row count.
    m: usize,
    /// Activation selector constant.
    act: u32,
    /// Whether to round outputs to BF16.
    round: bool,
}

/// Geometry and weights selecting either the ASR or Sortformer Transformer branch.
struct BranchSpec<'a> {
    /// Hidden width in floats.
    d_model: usize,
    /// Attention head count.
    heads: usize,
    /// Width per attention head.
    head_dim: usize,
    /// Half of rotated RoPE dimensions.
    half_rot: usize,
    /// Whether per-head Q and K LayerNorm runs before RoPE.
    qk_norm: bool,
    /// True when pre-encoded embeddings already reside in `scratch.h`.
    bypass_pre_encode: bool,
    /// Input projection from stacked mel frames to `d_model`.
    pre_proj: &'a AudLinear,
    /// Embedding LayerNorm weight buffer.
    embed_nw: &'a Buf,
    /// Embedding LayerNorm bias buffer.
    embed_nb: &'a Buf,
    /// Final LayerNorm weight buffer.
    final_nw: &'a Buf,
    /// Final LayerNorm bias buffer.
    final_nb: &'a Buf,
    /// Ordered Transformer block weights.
    layers: &'a [AudBlock],
}

/// Reads an F32 or BF16 safetensors tensor into `dst`.
fn read_tensor_f32(t: StTensor, dst: &mut [f32]) {
    let f_code = c_int::from(b'f');
    let b_code = c_int::from(b'b');
    if t.dtype == f_code {
        // SAFETY: `dst` has exact byte capacity `size_of_val(dst)`.
        unsafe { tensor_read_exact(t, dst.as_mut_ptr().cast::<c_void>(), size_of_val(dst)) };
    } else if t.dtype == b_code {
        let mut raw = vec_filled(0u16, dst.len());
        // SAFETY: `raw` has exact byte capacity `size_of_val(raw.as_slice())`.
        unsafe {
            tensor_read_exact(
                t,
                raw.as_mut_ptr().cast::<c_void>(),
                size_of_val(raw.as_slice()),
            );
        }
        for (out, &bits) in dst.iter_mut().zip(raw.iter()) {
            *out = bf16_to_f32(bits);
        }
    } else {
        die_msg(&format!("perception: unsupported tensor dtype {}", t.dtype));
    }
}

/// Reads a single scalar F32 or BF16 tensor value from disk.
fn read_scalar_f32(t: StTensor) -> f32 {
    let mut val = [0.0f32; 1];
    read_tensor_f32(t, &mut val);
    val[0]
}

/// Returns the number of valid log-mel frames produced from `pcm_samples` at 16 kHz.
#[unsafe(no_mangle)]
pub extern "C" fn nemo_audio_mel_frames(pcm_samples: c_int) -> c_int {
    if pcm_samples <= 0 {
        return 0;
    }
    pcm_samples / (NEMO_AUDIO_HOP_LEN as c_int)
}

/// Returns the number of encoded audio tokens produced from `pcm_samples` at 16 kHz.
#[unsafe(no_mangle)]
pub extern "C" fn nemo_audio_token_count(pcm_samples: c_int) -> c_int {
    let frames = nemo_audio_mel_frames(pcm_samples);
    if frames <= 0 {
        return 0;
    }
    (frames as usize).div_ceil(NEMO_AUDIO_SUBSAMPLE) as c_int
}

/// Runs an in-place 512-point radix-2 Cooley-Tukey complex FFT in FP64.
fn fft512(
    re: &mut [f64; NEMO_AUDIO_N_FFT],
    im: &mut [f64; NEMO_AUDIO_N_FFT],
    tw_r: &[f64; NEMO_AUDIO_N_FFT / 2],
    tw_i: &[f64; NEMO_AUDIO_N_FFT / 2],
) {
    let mut j = 0usize;
    for i in 1..NEMO_AUDIO_N_FFT {
        let mut bit = NEMO_AUDIO_N_FFT >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= NEMO_AUDIO_N_FFT {
        let half = len >> 1;
        let stride = NEMO_AUDIO_N_FFT / len;
        let mut i = 0usize;
        while i < NEMO_AUDIO_N_FFT {
            for k in 0..half {
                let wr = tw_r[k * stride];
                let wi = tw_i[k * stride];
                let u_idx = i + k;
                let v_idx = u_idx + half;
                let vr = re[v_idx] * wr - im[v_idx] * wi;
                let vi = re[v_idx] * wi + im[v_idx] * wr;
                re[v_idx] = re[u_idx] - vr;
                im[v_idx] = im[u_idx] - vi;
                re[u_idx] += vr;
                im[u_idx] += vi;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Computes log-mel frames for one worker block of `job`.
fn run_mel_block(job: &MelJob, block_idx: usize) {
    let start = block_idx * job.block;
    let end = (start + job.block).min(job.frames);

    let mut tw_r = [0.0f64; NEMO_AUDIO_N_FFT / 2];
    let mut tw_i = [0.0f64; NEMO_AUDIO_N_FFT / 2];
    for k in 0..(NEMO_AUDIO_N_FFT / 2) {
        let ang = -TAU * (k as f64) / (NEMO_AUDIO_N_FFT as f64);
        tw_r[k] = ang.cos();
        tw_i[k] = ang.sin();
    }

    // SAFETY: Caller guarantees `window` holds 400 floats and `fb` holds `128 * 257` floats.
    let (window, fb) = unsafe {
        (
            core::slice::from_raw_parts(job.window, NEMO_AUDIO_WIN_LEN),
            core::slice::from_raw_parts(job.fb, NEMO_AUDIO_N_MELS * NEMO_AUDIO_N_BINS),
        )
    };
    let fb_rows = fb.as_chunks::<NEMO_AUDIO_N_BINS>().0;

    let mut re = [0.0f64; NEMO_AUDIO_N_FFT];
    let mut im = [0.0f64; NEMO_AUDIO_N_FFT];
    let mut power = [0.0f64; NEMO_AUDIO_N_BINS];
    for f in start..end {
        // SAFETY: `f < frames` guarantees `f * 160 + WIN_OFFSET + 400 <= pcm_samples + 512`.
        let frame = unsafe {
            core::slice::from_raw_parts(
                job.padded.add(f * NEMO_AUDIO_HOP_LEN + WIN_OFFSET),
                NEMO_AUDIO_WIN_LEN,
            )
        };
        re.fill(0.0);
        im.fill(0.0);
        for ((dst, &sample), &win) in re[WIN_OFFSET..WIN_OFFSET + NEMO_AUDIO_WIN_LEN]
            .iter_mut()
            .zip(frame.iter())
            .zip(window.iter())
        {
            *dst = f64::from(sample * win);
        }
        fft512(&mut re, &mut im, &tw_r, &tw_i);
        for ((p, &r), &i_val) in power.iter_mut().zip(re.iter()).zip(im.iter()) {
            *p = r * r + i_val * i_val;
        }
        // SAFETY: Distinct blocks own disjoint `[start..end)` rows of `out_mel`.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                job.out_mel.add(f * NEMO_AUDIO_N_MELS),
                NEMO_AUDIO_N_MELS,
            )
        };
        for (out_val, fb_row) in dst.iter_mut().zip(fb_rows.iter()) {
            let mut energy = 0.0f64;
            for (&w, &p) in fb_row.iter().zip(power.iter()) {
                energy += f64::from(w) * p;
            }
            *out_val = (energy + f64::from(LOG_ZERO_GUARD)).ln() as f32;
        }
    }
}

/// Computes unnormalized log-mel features `[mel_frames, 128]` from 16 kHz mono PCM.
///
/// # Safety
/// When `nemo_audio_mel_frames(pcm_samples) > 0`, `pcm` must hold `pcm_samples` floats,
/// `window` must hold 400 floats, `fb` must hold `128 * 257` floats, and `out_mel` must
/// hold `mel_frames * 128` writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_mel_spectrogram(
    pcm: *const f32,
    pcm_samples: c_int,
    window: *const f32,
    fb: *const f32,
    out_mel: *mut f32,
) {
    let frames = nemo_audio_mel_frames(pcm_samples);
    if frames <= 0 {
        return;
    }
    let n_samples = pcm_samples as usize;
    let n_frames = frames as usize;
    // SAFETY: Caller supplies `n_samples` readable PCM floats.
    let pcm_slice = unsafe { core::slice::from_raw_parts(pcm, n_samples) };

    let mut padded = vec_filled(0.0f32, n_samples + 2 * STFT_PAD);
    padded[STFT_PAD] = pcm_slice[0];
    for i in 1..n_samples {
        padded[STFT_PAD + i] = pcm_slice[i] - PREEMPH_COEFF * pcm_slice[i - 1];
    }

    let nblocks = n_frames.div_ceil(MEL_FRAMES_PER_BLOCK);
    let job = MelJob {
        padded: padded.as_ptr(),
        window,
        fb,
        out_mel,
        frames: n_frames,
        block: MEL_FRAMES_PER_BLOCK,
    };
    if nblocks <= 1 {
        run_mel_block(&job, 0);
    } else {
        parallel_for(nblocks, ThreadsPriority::Initiated, |idx| {
            run_mel_block(&job, idx);
        });
    }
}

/// Applies per-feature zero-mean unit-variance normalization (`ddof=1`, `+1e-5`)
/// across frames of `[frames, 128]` mel features into `out`.
///
/// # Safety
/// When `frames > 0`, `mel` must be readable and `out` writable for `frames * 128` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_normalize_per_feature(
    mel: *const f32,
    frames: c_int,
    out: *mut f32,
) {
    if frames <= 0 {
        return;
    }
    let n_frames = frames as usize;
    // SAFETY: Caller guarantees `mel` and `out` cover `n_frames * 128` floats (aliasing allowed).
    unsafe {
        for m in 0..NEMO_AUDIO_N_MELS {
            let ref_val = f64::from(*mel.add(m));
            let mut sum = 0.0f64;
            for f in 0..n_frames {
                sum += f64::from(*mel.add(f * NEMO_AUDIO_N_MELS + m)) - ref_val;
            }
            let mean = ref_val + sum / (n_frames as f64);
            let std_v = if n_frames > 1 {
                let mut var_sum = 0.0f64;
                for f in 0..n_frames {
                    let d = f64::from(*mel.add(f * NEMO_AUDIO_N_MELS + m)) - mean;
                    var_sum += d * d;
                }
                (var_sum / ((n_frames - 1) as f64)).sqrt()
            } else {
                0.0
            };
            let inv = 1.0 / (std_v + f64::from(NORM_EPS));
            for f in 0..n_frames {
                let idx = f * NEMO_AUDIO_N_MELS + m;
                let v = (f64::from(*mel.add(idx)) - mean) * inv;
                *out.add(idx) = v as f32;
            }
        }
    }
}

/// Stacks consecutive groups of 8 mel frames from `[frames, 128]` into
/// `[ceil(frames / 8), 1024]`, zero-padding any partial trailing group.
///
/// # Safety
/// When `frames > 0`, `mel` must hold `frames * 128` readable floats and `out_stacked`
/// must hold `ceil(frames / 8) * 1024` writable non-overlapping floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_stack_frames(
    mel: *const f32,
    frames: c_int,
    out_stacked: *mut f32,
) {
    if frames <= 0 {
        return;
    }
    let n_frames = frames as usize;
    let out_frames = n_frames.div_ceil(NEMO_AUDIO_SUBSAMPLE);
    // SAFETY: Caller supplies non-overlapping readable `mel` and writable `out_stacked`.
    let (src, dst) = unsafe {
        (
            core::slice::from_raw_parts(mel, n_frames * NEMO_AUDIO_N_MELS),
            core::slice::from_raw_parts_mut(out_stacked, out_frames * NEMO_AUDIO_STACK_DIM),
        )
    };
    dst.fill(0.0);
    let src_rows = src.as_chunks::<NEMO_AUDIO_N_MELS>().0;
    let dst_rows = dst.as_chunks_mut::<NEMO_AUDIO_STACK_DIM>().0;
    for (t, dst_tok) in dst_rows.iter_mut().enumerate() {
        let dst_slots = dst_tok.as_chunks_mut::<NEMO_AUDIO_N_MELS>().0;
        for (s, slot) in dst_slots.iter_mut().enumerate() {
            let src_f = t * NEMO_AUDIO_SUBSAMPLE + s;
            if src_f >= n_frames {
                break;
            }
            slot.copy_from_slice(&src_rows[src_f]);
        }
    }
}

/// Builds the fixed BF16-rounded sinusoidal speaker fusion matrix `[n_spk, dim]`.
///
/// # Safety
/// When `n_spk > 0` and `dim > 0`, `out_kernel` must hold `n_spk * dim` writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_build_sinusoid_kernel(
    out_kernel: *mut f32,
    n_spk: c_int,
    dim: c_int,
) {
    if n_spk <= 0 || dim <= 0 {
        return;
    }
    let spk_count = n_spk as usize;
    let width = dim as usize;
    // SAFETY: Caller supplies `spk_count * width` writable floats.
    let out = unsafe { core::slice::from_raw_parts_mut(out_kernel, spk_count * width) };
    let log_base = SINUSOID_BASE.ln();
    let step = log_base / (width as f64);
    for s in 0..spk_count {
        let row = &mut out[s * width..(s + 1) * width];
        let (pairs, rem) = row.as_chunks_mut::<2>();
        for (pair_idx, pair) in pairs.iter_mut().enumerate() {
            let d = pair_idx * 2;
            let div_term = (-(d as f64) * step).exp();
            let angle = (s as f64) * div_term;
            pair[0] = round_bf16(angle.sin() as f32);
            pair[1] = round_bf16(angle.cos() as f32);
        }
        if let Some(last) = rem.first_mut() {
            let d = pairs.len() * 2;
            let div_term = (-(d as f64) * step).exp();
            let angle = (s as f64) * div_term;
            *last = round_bf16(angle.sin() as f32);
        }
    }
}

/// Compares two score entries by descending score, breaking ties by smaller index.
fn cmp_score_desc(a: &ScoreEntry, b: &ScoreEntry) -> Ordering {
    if a.score > b.score {
        Ordering::Less
    } else if a.score < b.score {
        Ordering::Greater
    } else {
        a.index.cmp(&b.index)
    }
}

/// Boosts the top `n_boost` finite scores per speaker inside `scores` `[n_frames, n_spk]`.
fn boost_topk_scores(
    scores: &mut [f32],
    n_frames: usize,
    n_spk: usize,
    n_boost: usize,
    scale_factor: f32,
) {
    let take = n_boost.min(n_frames);
    if take == 0 {
        return;
    }
    let delta = -scale_factor * SPK_BOOST_OFFSET.ln();
    let mut buf = vec_filled(
        ScoreEntry {
            score: 0.0,
            index: 0,
        },
        n_frames,
    );
    for s in 0..n_spk {
        for (f, entry) in buf.iter_mut().enumerate() {
            *entry = ScoreEntry {
                score: scores[f * n_spk + s],
                index: f as i32,
            };
        }
        buf.sort_by(cmp_score_desc);
        for entry in &buf[..take] {
            let f = entry.index as usize;
            let slot = &mut scores[f * n_spk + s];
            if slot.is_finite() {
                *slot += delta;
            }
        }
    }
}

/// Compresses `n_frames` Sortformer pre-encoded embeddings and speaker probabilities
/// into `spkcache_len` chronologically ordered slots per speaker with silence markers.
///
/// # Safety
/// `emb_seq` must hold `n_frames * emb_dim` floats, `preds` `n_frames * n_spk` floats,
/// `sil_emb` `emb_dim` floats, `out_embs` `spkcache_len * emb_dim` writable floats, and
/// `out_preds` `spkcache_len * n_spk` writable floats.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_sortformer_compress_spkcache(
    emb_seq: *const f32,
    preds: *const f32,
    n_frames: c_int,
    emb_dim: c_int,
    n_spk: c_int,
    spkcache_len: c_int,
    sil_per_spk: c_int,
    sil_emb: *const f32,
    out_embs: *mut f32,
    out_preds: *mut f32,
) {
    let nf = n_frames as usize;
    let dim = emb_dim as usize;
    let ns = n_spk as usize;
    let clen = spkcache_len as usize;
    let sil_n = sil_per_spk as usize;

    // SAFETY: Caller supplies valid buffers matching the documented dimensions.
    let (emb_s, pred_s, sil_s, out_e, out_p) = unsafe {
        (
            core::slice::from_raw_parts(emb_seq, nf * dim),
            core::slice::from_raw_parts(preds, nf * ns),
            core::slice::from_raw_parts(sil_emb, dim),
            core::slice::from_raw_parts_mut(out_embs, clen * dim),
            core::slice::from_raw_parts_mut(out_preds, clen * ns),
        )
    };

    let spk_per = spkcache_len / n_spk - sil_per_spk;
    let strong_boost = ((spk_per as f32) * SPK_STRONG_BOOST_RATE).floor().max(0.0) as usize;
    let weak_boost = ((spk_per as f32) * SPK_WEAK_BOOST_RATE).floor().max(0.0) as usize;
    let min_pos = ((spk_per as f32) * SPK_MIN_POS_RATE).floor() as c_int;

    let padded_frames = nf + sil_n;
    let mut scores = vec_filled(0.0f32, padded_frames * ns);
    let mut lp = vec_filled(0.0f32, ns);
    let mut l1p = vec_filled(0.0f32, ns);

    let neg_log_half = -SPK_SPEECH_THRESH.ln();
    for f in 0..nf {
        let pr = &pred_s[f * ns..(f + 1) * ns];
        let mut log1p_sum = 0.0f32;
        for s in 0..ns {
            let p = pr[s].max(SPK_PRED_SCORE_THRESH);
            let q = (1.0 - pr[s]).max(SPK_PRED_SCORE_THRESH);
            lp[s] = p.ln();
            l1p[s] = q.ln();
            log1p_sum += l1p[s];
        }
        let sc_row = &mut scores[f * ns..(f + 1) * ns];
        for s in 0..ns {
            sc_row[s] = lp[s] - l1p[s] + log1p_sum + neg_log_half;
        }
    }

    for s in 0..ns {
        let mut pos_cnt: c_int = 0;
        for f in 0..nf {
            let sc = &mut scores[f * ns + s];
            if pred_s[f * ns + s] <= SPK_SPEECH_THRESH {
                *sc = f32::NEG_INFINITY;
            } else if *sc > 0.0 {
                pos_cnt += 1;
            }
        }
        if pos_cnt >= min_pos {
            for f in 0..nf {
                let sc = &mut scores[f * ns + s];
                if sc.is_finite() && *sc <= 0.0 {
                    *sc = f32::NEG_INFINITY;
                }
            }
        }
    }

    for f in clen..nf {
        for sc in &mut scores[f * ns..(f + 1) * ns] {
            if sc.is_finite() {
                *sc += SPK_BOOST_LATEST;
            }
        }
    }

    boost_topk_scores(&mut scores, nf, ns, strong_boost, SPK_STRONG_BOOST_SCALE);
    boost_topk_scores(&mut scores, nf, ns, weak_boost, SPK_WEAK_BOOST_SCALE);

    scores[nf * ns..padded_frames * ns].fill(f32::INFINITY);

    let total_flat = ns * padded_frames;
    let mut flat = vec_filled(
        ScoreEntry {
            score: 0.0,
            index: 0,
        },
        total_flat,
    );
    for s in 0..ns {
        for f in 0..padded_frames {
            let flat_idx = s * padded_frames + f;
            flat[flat_idx] = ScoreEntry {
                score: scores[f * ns + s],
                index: flat_idx as i32,
            };
        }
    }
    flat.sort_by(cmp_score_desc);

    let mut sel = vec_filled(0i32, clen);
    for (dst, entry) in sel.iter_mut().zip(flat.iter().take(clen)) {
        *dst = if entry.score == f32::NEG_INFINITY {
            SPK_MAX_INDEX
        } else {
            entry.index
        };
    }
    sel.sort_unstable();

    for (i, &choice) in sel.iter().enumerate() {
        let dst_e = &mut out_e[i * dim..(i + 1) * dim];
        let dst_p = &mut out_p[i * ns..(i + 1) * ns];
        let mut disabled = choice == SPK_MAX_INDEX;
        let frame = if disabled {
            0
        } else {
            (choice as usize) % padded_frames
        };
        if frame >= nf {
            disabled = true;
        }
        if disabled {
            dst_e.copy_from_slice(sil_s);
            dst_p.fill(0.0);
        } else {
            dst_e.copy_from_slice(&emb_s[frame * dim..(frame + 1) * dim]);
            dst_p.copy_from_slice(&pred_s[frame * ns..(frame + 1) * ns]);
        }
    }
}

/// Fills a zero-padded BF16 weight matrix `[w_rows, k]` from disk.
unsafe extern "C" fn fill_padded_bf16(buf: *mut Buf, ctx: *const c_void) {
    // SAFETY: Weight group passes a valid mapped `buf` and `PadBf16Param` parameter block.
    unsafe {
        let p = &*ctx.cast::<PadBf16Param>();
        ptr::write_bytes((*buf).ptr, 0, (*buf).size);
        tensor_read_into(p.src, (*buf).ptr.cast::<c_void>(), (*buf).size);
    }
}

/// Generates a BF16-rounded RoPE cosine or sine lookup table `[max_len, half_rot]`.
unsafe extern "C" fn fill_rope_table(buf: *mut Buf, ctx: *const c_void) {
    // SAFETY: Weight group supplies a valid `buf` sized for `max_len * half_rot` floats.
    unsafe {
        let p = &*ctx.cast::<RopeFillParam>();
        let max_len = p.max_len as usize;
        let half_rot = p.half_rot as usize;
        let is_sin = p.is_sin != 0;
        let dst = core::slice::from_raw_parts_mut((*buf).ptr.cast::<f32>(), max_len * half_rot);
        let d_rot = (2 * half_rot) as f64;
        let mut inv_freq = vec_filled(0.0f64, half_rot);
        for (j, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / ROPE_BASE.powf(((2 * j) as f64) / d_rot);
        }
        for pos in 0..max_len {
            let row = &mut dst[pos * half_rot..(pos + 1) * half_rot];
            for (slot, &freq) in row.iter_mut().zip(inv_freq.iter()) {
                let angle = (pos as f64) * freq;
                let val = if is_sin { angle.sin() } else { angle.cos() };
                *slot = round_bf16(val as f32);
            }
        }
    }
}

/// Generates the sinusoidal speaker fusion matrix inside a weight-group buffer.
unsafe extern "C" fn fill_sinusoid_kernel(buf: *mut Buf, ctx: *const c_void) {
    // SAFETY: Weight group supplies a valid `buf` sized for `n_spk * dim` floats.
    unsafe {
        let p = &*ctx.cast::<SinusoidFillParam>();
        nemo_audio_build_sinusoid_kernel((*buf).ptr.cast::<f32>(), p.n_spk, p.dim);
    }
}

/// Registers one FP8 or BF16 linear projection and optional FP32 bias inside `wg`.
///
/// # Safety
/// `wg`, `idx`, and `lin` must point to live structs; `lin` must remain at a stable address.
unsafe fn register_linear(
    wg: *mut WeightGroup,
    idx: *const TensorIndex,
    lin: *mut AudLinear,
    prefix: &str,
    shape: (usize, usize),
    expect_bias: bool,
) {
    let (n, k) = shape;
    let w_name = format!("{prefix}.weight");
    // SAFETY: Caller guarantees `idx`, `wg`, and `lin` are live and stable.
    unsafe {
        let tw = get_tensor(idx, &w_name);
        if tw.ndim != 2 || tw.shape[0] != n as i64 || tw.shape[1] != k as i64 {
            die_msg(&format!(
                "perception: {w_name} shape mismatch ({}x{}, expected {n}x{k})",
                tw.shape[0], tw.shape[1]
            ));
        }
        let w_rows = align_up(n, AUD_TILE);
        (*lin).n = n;
        (*lin).k = k;
        (*lin).w_rows = w_rows;
        (*lin).has_bias = c_int::from(expect_bias);

        let aligned = c_int::from(tw.size >= ALIGN_READ_MIN_BYTES && (tw.off & ALIGN_MASK) == 0);
        if tw.dtype == c_int::from(b'8') {
            (*lin).is_fp8 = 1;
            let s_name = format!("{prefix}.weight_scale");
            let w_scale = read_scalar_f32(get_tensor(idx, &s_name));
            (*lin).fp8_scale = w_scale * FP8_UNDO_SHIFT;
            weight_group_add_tensor(wg, &raw mut (*lin).w, to_weight_tensor(tw), aligned);
        } else if tw.dtype == c_int::from(b'b') {
            (*lin).is_fp8 = 0;
            (*lin).fp8_scale = 0.0;
            if w_rows == n {
                weight_group_add_tensor(wg, &raw mut (*lin).w, to_weight_tensor(tw), aligned);
            } else {
                let pp = PadBf16Param { src: tw };
                weight_group_add_generated(
                    wg,
                    &raw mut (*lin).w,
                    w_rows * k * size_of::<u16>(),
                    fill_padded_bf16,
                    (&raw const pp).cast::<c_void>(),
                    size_of::<PadBf16Param>(),
                );
            }
        } else {
            die_msg(&format!(
                "perception: {w_name} unexpected dtype {}",
                tw.dtype
            ));
        }

        if expect_bias {
            let b_name = format!("{prefix}.bias");
            let tb = get_tensor(idx, &b_name);
            if tb.ndim != 1 || tb.shape[0] != n as i64 {
                die_msg(&format!("perception: {b_name} bias shape mismatch"));
            }
            weight_group_add_vector(wg, &raw mut (*lin).bias, to_weight_tensor(tb), 0.0, 0);
        }
    }
}

/// Registers a LayerNorm weight and bias pair in `wg`.
///
/// # Safety
/// `wg`, `idx`, `w`, and `b` must point to live structs at stable addresses.
unsafe fn register_ln(
    wg: *mut WeightGroup,
    idx: *const TensorIndex,
    w: *mut Buf,
    b: *mut Buf,
    prefix: &str,
    dim: usize,
) {
    let wn = format!("{prefix}.weight");
    let bn = format!("{prefix}.bias");
    // SAFETY: Caller supplies live index, group, and stable buffer pointers.
    unsafe {
        let tw = get_tensor(idx, &wn);
        let tb = get_tensor(idx, &bn);
        if tw.ndim != 1 || tw.shape[0] != dim as i64 || tb.ndim != 1 || tb.shape[0] != dim as i64 {
            die_msg(&format!(
                "perception: {prefix} norm shape mismatch (expected {dim})"
            ));
        }
        weight_group_add_vector(wg, w, to_weight_tensor(tw), 0.0, 0);
        weight_group_add_vector(wg, b, to_weight_tensor(tb), 0.0, 0);
    }
}

/// Opens `perception.safetensors` in `dir`, registers its reloadable weight group,
/// and resolves its compiled GPU kernels.
///
/// # Safety
/// `gpu`, `account`, `work`, and NUL-terminated `dir` must remain valid while the
/// returned encoder is open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    work: *mut MemorySlot,
    dir: *const c_char,
) -> *mut NemoAudioEncoder {
    // SAFETY: Caller supplies valid `gpu`, `account`, `work`, and NUL-terminated `dir`.
    unsafe {
        let dir_str = CStr::from_ptr(dir).to_string_lossy();
        let path = CString::new(format!("{dir_str}/perception.safetensors"))
            .unwrap_or_else(|_| die_msg("perception: invalid checkpoint path"));

        let enc = c_alloc_zeroed::<NemoAudioEncoder>(1);
        (*enc).gpu = gpu;
        (*enc).work = work;
        let idx = tensor_index_open_file(path.as_ptr());
        let wg = weight_group_new(gpu, account, c"nemotron perception".as_ptr());
        (*enc).index = idx;
        (*enc).weights = wg;

        (*enc).k_ln = gpu_find_kernel(gpu, c"nemo_aud_layernorm".as_ptr());
        (*enc).k_pack = gpu_find_kernel(gpu, c"nemo_aud_f32_to_bf16".as_ptr());
        (*enc).k_mm_fp8 = gpu_find_kernel(gpu, c"nemo_aud_mm_fp8".as_ptr());
        (*enc).k_mm_bf16 = gpu_find_kernel(gpu, c"nemo_aud_mm_bf16".as_ptr());
        (*enc).k_qkv = gpu_find_kernel(gpu, c"nemo_aud_qkv_prep".as_ptr());
        (*enc).k_attn64 = gpu_find_kernel(gpu, c"nemo_aud_flash_attn_64".as_ptr());
        (*enc).k_attn128 = gpu_find_kernel(gpu, c"nemo_aud_flash_attn_128".as_ptr());
        (*enc).k_upsample = gpu_find_kernel(gpu, c"nemo_aud_subpixel_upsample".as_ptr());
        (*enc).k_pool = gpu_find_kernel(gpu, c"nemo_aud_diar_pool".as_ptr());
        (*enc).k_fuse = gpu_find_kernel(gpu, c"nemo_aud_fuse".as_ptr());

        read_tensor_f32(
            get_tensor(idx, "perception.preprocessor.featurizer.window"),
            core::slice::from_raw_parts_mut(
                (&raw mut (*enc).window).cast::<f32>(),
                NEMO_AUDIO_WIN_LEN,
            ),
        );
        read_tensor_f32(
            get_tensor(idx, "perception.preprocessor.featurizer.fb"),
            core::slice::from_raw_parts_mut(
                (&raw mut (*enc).fb).cast::<f32>(),
                NEMO_AUDIO_N_MELS * NEMO_AUDIO_N_BINS,
            ),
        );
        read_tensor_f32(
            get_tensor(
                idx,
                "perception.encoder.diarization_model.sortformer_modules.learnable_sil_emb",
            ),
            core::slice::from_raw_parts_mut(
                (&raw mut (*enc).learnable_sil_emb).cast::<f32>(),
                NEMO_AUDIO_DIAR_DIM,
            ),
        );

        let rcos = RopeFillParam {
            max_len: MAX_ENCODER_ROPE_LEN as c_int,
            half_rot: NEMO_AUDIO_ASR_HALF_ROT as c_int,
            is_sin: 0,
        };
        let rsin = RopeFillParam {
            max_len: MAX_ENCODER_ROPE_LEN as c_int,
            half_rot: NEMO_AUDIO_ASR_HALF_ROT as c_int,
            is_sin: 1,
        };
        let rope_bytes = MAX_ENCODER_ROPE_LEN * NEMO_AUDIO_ASR_HALF_ROT * size_of::<f32>();
        weight_group_add_generated(
            wg,
            &raw mut (*enc).rope_cos,
            rope_bytes,
            fill_rope_table,
            (&raw const rcos).cast::<c_void>(),
            size_of::<RopeFillParam>(),
        );
        weight_group_add_generated(
            wg,
            &raw mut (*enc).rope_sin,
            rope_bytes,
            fill_rope_table,
            (&raw const rsin).cast::<c_void>(),
            size_of::<RopeFillParam>(),
        );

        let sp = SinusoidFillParam {
            n_spk: NEMO_AUDIO_NUM_SPK as c_int,
            dim: NEMO_AUDIO_ASR_DIM as c_int,
        };
        weight_group_add_generated(
            wg,
            &raw mut (*enc).diar_kernel,
            NEMO_AUDIO_NUM_SPK * NEMO_AUDIO_ASR_DIM * size_of::<f32>(),
            fill_sinusoid_kernel,
            (&raw const sp).cast::<c_void>(),
            size_of::<SinusoidFillParam>(),
        );

        register_linear(
            wg,
            idx,
            &raw mut (*enc).asr_pre_proj,
            "perception.encoder.asr_encoder.pre_encode.proj",
            (NEMO_AUDIO_ASR_DIM, NEMO_AUDIO_STACK_DIM),
            false,
        );
        register_ln(
            wg,
            idx,
            &raw mut (*enc).asr_embed_nw,
            &raw mut (*enc).asr_embed_nb,
            "perception.encoder.asr_encoder.embed_norm",
            NEMO_AUDIO_ASR_DIM,
        );
        register_ln(
            wg,
            idx,
            &raw mut (*enc).asr_final_nw,
            &raw mut (*enc).asr_final_nb,
            "perception.encoder.asr_encoder.final_norm",
            NEMO_AUDIO_ASR_DIM,
        );
        for l in 0..NEMO_AUDIO_ASR_LAYERS {
            let blk = (&raw mut (*enc).asr_layers).cast::<AudBlock>().add(l);
            let base = format!("perception.encoder.asr_encoder.layers.{l}");
            register_ln(
                wg,
                idx,
                &raw mut (*blk).norm1_w,
                &raw mut (*blk).norm1_b,
                &format!("{base}.norm1"),
                NEMO_AUDIO_ASR_DIM,
            );
            register_ln(
                wg,
                idx,
                &raw mut (*blk).norm2_w,
                &raw mut (*blk).norm2_b,
                &format!("{base}.norm2"),
                NEMO_AUDIO_ASR_DIM,
            );
            register_ln(
                wg,
                idx,
                &raw mut (*blk).q_norm_w,
                &raw mut (*blk).q_norm_b,
                &format!("{base}.attn.q_norm"),
                NEMO_AUDIO_ASR_HEAD_DIM,
            );
            register_ln(
                wg,
                idx,
                &raw mut (*blk).k_norm_w,
                &raw mut (*blk).k_norm_b,
                &format!("{base}.attn.k_norm"),
                NEMO_AUDIO_ASR_HEAD_DIM,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).w_qkv,
                &format!("{base}.attn.w_qkv"),
                (QKV_COUNT * NEMO_AUDIO_ASR_DIM, NEMO_AUDIO_ASR_DIM),
                false,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).out_proj,
                &format!("{base}.attn.out_proj"),
                (NEMO_AUDIO_ASR_DIM, NEMO_AUDIO_ASR_DIM),
                true,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).ffn_up,
                &format!("{base}.ffn.net.0"),
                (NEMO_AUDIO_ASR_FFN, NEMO_AUDIO_ASR_DIM),
                true,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).ffn_down,
                &format!("{base}.ffn.net.3"),
                (NEMO_AUDIO_ASR_DIM, NEMO_AUDIO_ASR_FFN),
                true,
            );
        }

        register_linear(
            wg,
            idx,
            &raw mut (*enc).diar_pre_proj,
            "perception.encoder.diarization_model.encoder.pre_encode.proj",
            (NEMO_AUDIO_DIAR_DIM, NEMO_AUDIO_STACK_DIM),
            false,
        );
        register_ln(
            wg,
            idx,
            &raw mut (*enc).diar_embed_nw,
            &raw mut (*enc).diar_embed_nb,
            "perception.encoder.diarization_model.encoder.embed_norm",
            NEMO_AUDIO_DIAR_DIM,
        );
        register_ln(
            wg,
            idx,
            &raw mut (*enc).diar_final_nw,
            &raw mut (*enc).diar_final_nb,
            "perception.encoder.diarization_model.encoder.final_norm",
            NEMO_AUDIO_DIAR_DIM,
        );
        for l in 0..NEMO_AUDIO_DIAR_LAYERS {
            let blk = (&raw mut (*enc).diar_layers).cast::<AudBlock>().add(l);
            let base = format!("perception.encoder.diarization_model.encoder.layers.{l}");
            register_ln(
                wg,
                idx,
                &raw mut (*blk).norm1_w,
                &raw mut (*blk).norm1_b,
                &format!("{base}.norm1"),
                NEMO_AUDIO_DIAR_DIM,
            );
            register_ln(
                wg,
                idx,
                &raw mut (*blk).norm2_w,
                &raw mut (*blk).norm2_b,
                &format!("{base}.norm2"),
                NEMO_AUDIO_DIAR_DIM,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).w_qkv,
                &format!("{base}.attn.w_qkv"),
                (QKV_COUNT * NEMO_AUDIO_DIAR_DIM, NEMO_AUDIO_DIAR_DIM),
                false,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).out_proj,
                &format!("{base}.attn.out_proj"),
                (NEMO_AUDIO_DIAR_DIM, NEMO_AUDIO_DIAR_DIM),
                true,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).ffn_up,
                &format!("{base}.ffn.net.0"),
                (NEMO_AUDIO_DIAR_FFN, NEMO_AUDIO_DIAR_DIM),
                true,
            );
            register_linear(
                wg,
                idx,
                &raw mut (*blk).ffn_down,
                &format!("{base}.ffn.net.3"),
                (NEMO_AUDIO_DIAR_DIM, NEMO_AUDIO_DIAR_FFN),
                true,
            );
        }

        register_linear(
            wg,
            idx,
            &raw mut (*enc).diar_enc_proj,
            "perception.encoder.diarization_model.sortformer_modules.encoder_proj",
            (NEMO_AUDIO_DIAR_TF_DIM, NEMO_AUDIO_DIAR_DIM),
            true,
        );
        let tup_w = get_tensor(
            idx,
            "perception.encoder.diarization_model.sortformer_modules.subpixel_upsample.weight",
        );
        let tup_b = get_tensor(
            idx,
            "perception.encoder.diarization_model.sortformer_modules.subpixel_upsample.bias",
        );
        let up_out = (NEMO_AUDIO_UP_FACTOR * NEMO_AUDIO_DIAR_TF_DIM) as i64;
        if tup_w.dtype != c_int::from(b'b')
            || tup_w.ndim != 3
            || tup_w.shape[0] != up_out
            || tup_w.shape[1] != NEMO_AUDIO_DIAR_TF_DIM as i64
            || tup_w.shape[2] != NEMO_AUDIO_CONV_K as i64
        {
            die_msg("perception: subpixel_upsample.weight shape mismatch");
        }
        weight_group_add_tensor(wg, &raw mut (*enc).diar_up_w, to_weight_tensor(tup_w), 0);
        weight_group_add_vector(
            wg,
            &raw mut (*enc).diar_up_b,
            to_weight_tensor(tup_b),
            0.0,
            0,
        );

        register_linear(
            wg,
            idx,
            &raw mut (*enc).diar_h2h,
            "perception.encoder.diarization_model.sortformer_modules.first_hidden_to_hidden",
            (NEMO_AUDIO_DIAR_TF_DIM, NEMO_AUDIO_DIAR_TF_DIM),
            true,
        );
        register_linear(
            wg,
            idx,
            &raw mut (*enc).diar_h2spks,
            "perception.encoder.diarization_model.sortformer_modules.single_hidden_to_spks",
            (NEMO_AUDIO_NUM_SPK, NEMO_AUDIO_DIAR_TF_DIM),
            true,
        );

        register_ln(
            wg,
            idx,
            &raw mut (*enc).asr_fuse_nw,
            &raw mut (*enc).asr_fuse_nb,
            "perception.encoder.asr_norm",
            NEMO_AUDIO_ASR_DIM,
        );
        register_ln(
            wg,
            idx,
            &raw mut (*enc).diar_fuse_nw,
            &raw mut (*enc).diar_fuse_nb,
            "perception.encoder.diar_norm",
            NEMO_AUDIO_NUM_SPK,
        );
        register_linear(
            wg,
            idx,
            &raw mut (*enc).proj,
            "perception.proj",
            (NEMO_AUDIO_OUT_DIM, NEMO_AUDIO_ASR_DIM),
            true,
        );

        enc
    }
}

/// Releases all weights, file handles, and host memory owned by `enc`.
///
/// # Safety
/// `enc` must be null or a pointer returned by opening the audio encoder with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_close(enc: *mut NemoAudioEncoder) {
    if enc.is_null() {
        return;
    }
    // SAFETY: Caller transfers sole ownership of `enc`.
    unsafe {
        weight_group_free((*enc).weights);
        tensor_index_close((*enc).index);
        libc::free(enc.cast::<c_void>());
    }
}

/// Pins or unpins the perception weight group while a request runs.
///
/// # Safety
/// `enc` must be null or point to a live `NemoAudioEncoder`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_pin(enc: *mut NemoAudioEncoder, active: c_int) {
    if enc.is_null() {
        return;
    }
    // SAFETY: `enc` holds an initialized `WeightGroup`.
    unsafe { memory_pin(weight_group_slot((*enc).weights), active) };
}

/// Returns non-zero when perception weights are currently resident in GPU memory.
///
/// # Safety
/// `enc` must be null or point to a live `NemoAudioEncoder`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_is_loaded(enc: *const NemoAudioEncoder) -> c_int {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: `enc` holds an initialized `WeightGroup`.
    unsafe { c_int::from(weight_group_resident_bytes((*enc).weights) > 0) }
}

/// Returns the accounting slot of the perception weight group, or null when `enc` is null.
///
/// # Safety
/// `enc` must be null or point to a live `NemoAudioEncoder`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_weight_slot(enc: *mut NemoAudioEncoder) -> *mut MemorySlot {
    if enc.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `enc` holds an initialized `WeightGroup`.
    unsafe { weight_group_slot((*enc).weights) }
}

/// Returns the byte footprint required to hold the perception weights.
///
/// # Safety
/// `enc` must be null or point to a live `NemoAudioEncoder`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_weight_bytes(enc: *const NemoAudioEncoder) -> u64 {
    if enc.is_null() {
        return 0;
    }
    // SAFETY: `enc` holds an initialized `WeightGroup`.
    unsafe { weight_group_required_bytes((*enc).weights) }
}

/// Dispatches LayerNorm over `rows` rows of width `dim`.
///
/// # Safety
/// `cb` must be an open command buffer and all bound GPU buffers must stay valid.
unsafe fn run_ln(
    cb: *mut GpuCommandBuffer,
    k_ln: c_int,
    x: &Buf,
    wb: (&Buf, &Buf),
    y: &Buf,
    rows: usize,
    dim: usize,
) {
    let p = AudLnParam {
        dim: dim as u32,
        round: 1,
        eps: LN_EPS,
    };
    // SAFETY: Caller supplies an open command buffer and live buffers.
    unsafe {
        gpu_select_kernel(cb, k_ln);
        gpu_bind_buffer(cb, 0, ptr::from_ref(x), 0);
        gpu_bind_buffer(cb, 1, ptr::from_ref(wb.0), 0);
        gpu_bind_buffer(cb, 2, ptr::from_ref(wb.1), 0);
        gpu_bind_buffer(cb, 3, ptr::from_ref(y), 0);
        gpu_copy_bytes(cb, 4, (&raw const p).cast::<c_void>(), size_of_val(&p));
        gpu_run_kernel(cb, rows as u32, 1, 1, AUD_ROW_THREADS, 1, 1);
    }
}

/// Dispatches one FP8 or BF16 linear projection with optional bias, activation, and residual.
///
/// # Safety
/// `cb` must be an open command buffer and all buffers inside `call` must be resident/valid.
unsafe fn run_linear(cb: *mut GpuCommandBuffer, enc: &NemoAudioEncoder, call: &LinearCall<'_>) {
    let p = AudMmParam {
        m: call.m as u32,
        n: call.lin.n as u32,
        k: call.lin.k as u32,
        w_rows: call.lin.w_rows as u32,
        act: call.act,
        has_bias: call.lin.has_bias as u32,
        has_res: u32::from(call.res.is_some()),
        round: u32::from(call.round),
        scale: call.lin.fp8_scale,
    };
    let bias_b = if call.lin.has_bias != 0 {
        &call.lin.bias
    } else {
        call.y
    };
    let res_b = call.res.unwrap_or(call.y);

    // SAFETY: Caller guarantees open `cb` and sized GPU buffers.
    unsafe {
        if call.lin.is_fp8 != 0 {
            let m_pad = align_up(call.m, AUD_FP8_M_TILE);
            let pp = AudPackParam {
                rows: call.m as u32,
                padded_rows: m_pad as u32,
                cols: call.lin.k as u32,
            };
            gpu_select_kernel(cb, enc.k_pack);
            gpu_bind_buffer(cb, 0, ptr::from_ref(call.x), 0);
            gpu_bind_buffer(cb, 1, ptr::from_ref(call.x_bf16), 0);
            gpu_copy_bytes(cb, 2, (&raw const pp).cast::<c_void>(), size_of_val(&pp));
            let cols4 = (call.lin.k / VEC4_WIDTH) as u32;
            let gx = cols4.div_ceil(AUD_PACK_THREADS);
            gpu_run_kernel(cb, gx, m_pad as u32, 1, AUD_PACK_THREADS, 1, 1);

            let tiles_m = (m_pad / AUD_FP8_M_TILE) as u32;
            let tiles_n = call.lin.n.div_ceil(AUD_TILE) as u32;
            gpu_select_kernel(cb, enc.k_mm_fp8);
            gpu_bind_buffer(cb, 0, &raw const call.lin.w, 0);
            gpu_bind_buffer(cb, 1, ptr::from_ref(call.x_bf16), 0);
            gpu_bind_buffer(cb, 2, ptr::from_ref(bias_b), 0);
            gpu_bind_buffer(cb, 3, ptr::from_ref(res_b), 0);
            gpu_bind_buffer(cb, 4, ptr::from_ref(call.y), 0);
            gpu_copy_bytes(cb, 5, (&raw const p).cast::<c_void>(), size_of_val(&p));
            gpu_run_kernel(cb, tiles_m * tiles_n, 1, 1, AUD_MM_THREADS, 1, 1);
        } else {
            let tiles_m = call.m.div_ceil(AUD_TILE) as u32;
            let tiles_n = call.lin.n.div_ceil(AUD_TILE) as u32;
            gpu_select_kernel(cb, enc.k_mm_bf16);
            gpu_bind_buffer(cb, 0, &raw const call.lin.w, 0);
            gpu_bind_buffer(cb, 1, ptr::from_ref(call.x), 0);
            gpu_bind_buffer(cb, 2, ptr::from_ref(bias_b), 0);
            gpu_bind_buffer(cb, 3, ptr::from_ref(res_b), 0);
            gpu_bind_buffer(cb, 4, ptr::from_ref(call.y), 0);
            gpu_copy_bytes(cb, 5, (&raw const p).cast::<c_void>(), size_of_val(&p));
            gpu_run_kernel(cb, tiles_m * tiles_n, 1, 1, AUD_MM_THREADS, 1, 1);
        }
    }
}

/// Allocates one required GPU scratch buffer under `slot`, returning `false` on refusal.
///
/// # Safety
/// `gpu` and `slot` must point to live objects.
unsafe fn try_buf(gpu: *mut Gpu, slot: *mut MemorySlot, dst: &mut Buf, bytes: usize) -> bool {
    // SAFETY: Caller supplies live `gpu` and `slot`.
    *dst = unsafe { gpu_try_alloc_required(gpu, slot, bytes) };
    dst.is_valid()
}

/// Runs the ASR or Sortformer Transformer branch on `tokens` rows, leaving `final_norm` in `s.h`.
///
/// # Safety
/// `enc` weights must be loaded and `s` buffers must be sized for at least `tokens` rows.
unsafe fn run_transformer_window(
    enc: &NemoAudioEncoder,
    s: &AudScratch,
    tokens: usize,
    spec: &BranchSpec<'_>,
    wait: *const PassWait,
) {
    let seq_stride = align_up(tokens, AUD_TILE);
    let attn_kernel = if spec.head_dim == NEMO_AUDIO_ASR_HEAD_DIM {
        enc.k_attn128
    } else {
        enc.k_attn64
    };
    let log2_scale = (LOG2_E / (spec.head_dim as f64).sqrt()) as f32;

    // SAFETY: Weights and scratch buffers stay valid throughout encoding.
    unsafe {
        let mut cb = gpu_begin(enc.gpu);
        if !spec.bypass_pre_encode {
            run_linear(
                &raw mut cb,
                enc,
                &LinearCall {
                    lin: spec.pre_proj,
                    x: &s.input,
                    x_bf16: &s.x_bf16,
                    res: None,
                    y: &s.h,
                    m: tokens,
                    act: AUD_ACT_NONE,
                    round: true,
                },
            );
        }
        run_ln(
            &raw mut cb,
            enc.k_ln,
            &s.h,
            (spec.embed_nw, spec.embed_nb),
            &s.h,
            tokens,
            spec.d_model,
        );
        gpu_commit(&raw mut cb);

        for blk in spec.layers {
            if !wait.is_null() {
                pass_wait(wait);
            }
            let mut lcb = gpu_begin(enc.gpu);

            run_ln(
                &raw mut lcb,
                enc.k_ln,
                &s.h,
                (&blk.norm1_w, &blk.norm1_b),
                &s.norm,
                tokens,
                spec.d_model,
            );
            run_linear(
                &raw mut lcb,
                enc,
                &LinearCall {
                    lin: &blk.w_qkv,
                    x: &s.norm,
                    x_bf16: &s.x_bf16,
                    res: None,
                    y: &s.qkv,
                    m: tokens,
                    act: AUD_ACT_NONE,
                    round: true,
                },
            );

            let qp = AudQkvParam {
                rows: tokens as u32,
                seq_stride: seq_stride as u32,
                heads: spec.heads as u32,
                head_dim: spec.head_dim as u32,
                half_rot: spec.half_rot as u32,
                qk_norm: u32::from(spec.qk_norm),
                eps: LN_EPS,
            };
            let qnw = if spec.qk_norm {
                &blk.q_norm_w
            } else {
                &enc.rope_cos
            };
            let qnb = if spec.qk_norm {
                &blk.q_norm_b
            } else {
                &enc.rope_cos
            };
            let knw = if spec.qk_norm {
                &blk.k_norm_w
            } else {
                &enc.rope_cos
            };
            let knb = if spec.qk_norm {
                &blk.k_norm_b
            } else {
                &enc.rope_cos
            };
            gpu_select_kernel(&raw mut lcb, enc.k_qkv);
            gpu_bind_buffer(&raw mut lcb, 0, &raw const s.qkv, 0);
            gpu_bind_buffer(&raw mut lcb, 1, ptr::from_ref(qnw), 0);
            gpu_bind_buffer(&raw mut lcb, 2, ptr::from_ref(qnb), 0);
            gpu_bind_buffer(&raw mut lcb, 3, ptr::from_ref(knw), 0);
            gpu_bind_buffer(&raw mut lcb, 4, ptr::from_ref(knb), 0);
            gpu_bind_buffer(&raw mut lcb, 5, &raw const enc.rope_cos, 0);
            gpu_bind_buffer(&raw mut lcb, 6, &raw const enc.rope_sin, 0);
            gpu_bind_buffer(&raw mut lcb, 7, &raw const s.q_hm, 0);
            gpu_bind_buffer(&raw mut lcb, 8, &raw const s.k_hm, 0);
            gpu_bind_buffer(&raw mut lcb, 9, &raw const s.v_hm, 0);
            gpu_copy_bytes(
                &raw mut lcb,
                10,
                (&raw const qp).cast::<c_void>(),
                size_of_val(&qp),
            );
            gpu_run_kernel(
                &raw mut lcb,
                spec.heads as u32,
                seq_stride as u32,
                1,
                spec.head_dim as u32,
                1,
                1,
            );

            let ap = AudAttnParam {
                rows: tokens as u32,
                seq_stride: seq_stride as u32,
                heads: spec.heads as u32,
                log2_scale,
            };
            gpu_select_kernel(&raw mut lcb, attn_kernel);
            gpu_bind_buffer(&raw mut lcb, 0, &raw const s.q_hm, 0);
            gpu_bind_buffer(&raw mut lcb, 1, &raw const s.k_hm, 0);
            gpu_bind_buffer(&raw mut lcb, 2, &raw const s.v_hm, 0);
            gpu_bind_buffer(&raw mut lcb, 3, &raw const s.attn_out, 0);
            gpu_copy_bytes(
                &raw mut lcb,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of_val(&ap),
            );
            gpu_run_kernel(
                &raw mut lcb,
                (seq_stride / AUD_TILE) as u32,
                spec.heads as u32,
                1,
                AUD_MM_THREADS,
                1,
                1,
            );

            run_linear(
                &raw mut lcb,
                enc,
                &LinearCall {
                    lin: &blk.out_proj,
                    x: &s.attn_out,
                    x_bf16: &s.x_bf16,
                    res: Some(&s.h),
                    y: &s.h,
                    m: tokens,
                    act: AUD_ACT_NONE,
                    round: true,
                },
            );

            run_ln(
                &raw mut lcb,
                enc.k_ln,
                &s.h,
                (&blk.norm2_w, &blk.norm2_b),
                &s.norm,
                tokens,
                spec.d_model,
            );
            run_linear(
                &raw mut lcb,
                enc,
                &LinearCall {
                    lin: &blk.ffn_up,
                    x: &s.norm,
                    x_bf16: &s.x_bf16,
                    res: None,
                    y: &s.ffn,
                    m: tokens,
                    act: AUD_ACT_GELU,
                    round: true,
                },
            );
            run_linear(
                &raw mut lcb,
                enc,
                &LinearCall {
                    lin: &blk.ffn_down,
                    x: &s.ffn,
                    x_bf16: &s.x_bf16,
                    res: Some(&s.h),
                    y: &s.h,
                    m: tokens,
                    act: AUD_ACT_NONE,
                    round: true,
                },
            );
            gpu_commit(&raw mut lcb);
        }

        let mut fcb = gpu_begin(enc.gpu);
        run_ln(
            &raw mut fcb,
            enc.k_ln,
            &s.h,
            (spec.final_nw, spec.final_nb),
            &s.h,
            tokens,
            spec.d_model,
        );
        gpu_commit(&raw mut fcb);
    }
}

/// Builds the ASR Transformer branch descriptor for `enc`.
fn asr_branch(enc: &NemoAudioEncoder) -> BranchSpec<'_> {
    BranchSpec {
        d_model: NEMO_AUDIO_ASR_DIM,
        heads: NEMO_AUDIO_ASR_HEADS,
        head_dim: NEMO_AUDIO_ASR_HEAD_DIM,
        half_rot: NEMO_AUDIO_ASR_HALF_ROT,
        qk_norm: true,
        bypass_pre_encode: false,
        pre_proj: &enc.asr_pre_proj,
        embed_nw: &enc.asr_embed_nw,
        embed_nb: &enc.asr_embed_nb,
        final_nw: &enc.asr_final_nw,
        final_nb: &enc.asr_final_nb,
        layers: &enc.asr_layers,
    }
}

/// Builds the Sortformer speaker Transformer branch descriptor for `enc`.
fn diar_branch(enc: &NemoAudioEncoder, bypass_pre_encode: bool) -> BranchSpec<'_> {
    BranchSpec {
        d_model: NEMO_AUDIO_DIAR_DIM,
        heads: NEMO_AUDIO_DIAR_HEADS,
        head_dim: NEMO_AUDIO_DIAR_HEAD_DIM,
        half_rot: NEMO_AUDIO_DIAR_HALF_ROT,
        qk_norm: false,
        bypass_pre_encode,
        pre_proj: &enc.diar_pre_proj,
        embed_nw: &enc.diar_embed_nw,
        embed_nb: &enc.diar_embed_nb,
        final_nw: &enc.diar_final_nw,
        final_nb: &enc.diar_final_nb,
        layers: &enc.diar_layers,
    }
}

/// Runs the Sortformer post-encoder upsampling and speaker-probability head on `s.h`.
///
/// # Safety
/// `enc` weights must be loaded and `s` Sortformer head buffers sized for `tokens`.
unsafe fn run_sortformer_head(enc: &NemoAudioEncoder, s: &AudScratch, tokens: usize) {
    let up_frames = tokens * NEMO_AUDIO_UP_FACTOR;
    let up_out_ch = (NEMO_AUDIO_UP_FACTOR * NEMO_AUDIO_DIAR_TF_DIM) as u32;
    // SAFETY: Caller supplies loaded weights and allocated scratch buffers.
    unsafe {
        let mut cb = gpu_begin(enc.gpu);
        run_linear(
            &raw mut cb,
            enc,
            &LinearCall {
                lin: &enc.diar_enc_proj,
                x: &s.h,
                x_bf16: &s.x_bf16,
                res: None,
                y: &s.diar_proj,
                m: tokens,
                act: AUD_ACT_NONE,
                round: true,
            },
        );

        let up = AudUpsampleParam {
            frames: tokens as u32,
            in_ch: NEMO_AUDIO_DIAR_TF_DIM as u32,
            up_factor: NEMO_AUDIO_UP_FACTOR as u32,
        };
        gpu_select_kernel(&raw mut cb, enc.k_upsample);
        gpu_bind_buffer(&raw mut cb, 0, &raw const s.diar_proj, 0);
        gpu_bind_buffer(&raw mut cb, 1, &raw const enc.diar_up_w, 0);
        gpu_bind_buffer(&raw mut cb, 2, &raw const enc.diar_up_b, 0);
        gpu_bind_buffer(&raw mut cb, 3, &raw const s.diar_up, 0);
        gpu_copy_bytes(
            &raw mut cb,
            4,
            (&raw const up).cast::<c_void>(),
            size_of_val(&up),
        );
        let up_gx = up_out_ch.div_ceil(AUD_UPSAMPLE_THREADS);
        gpu_run_kernel(
            &raw mut cb,
            up_gx,
            tokens as u32,
            1,
            AUD_UPSAMPLE_THREADS,
            1,
            1,
        );

        run_linear(
            &raw mut cb,
            enc,
            &LinearCall {
                lin: &enc.diar_h2h,
                x: &s.diar_up,
                x_bf16: &s.x_bf16,
                res: None,
                y: &s.diar_h1,
                m: up_frames,
                act: AUD_ACT_RELU,
                round: true,
            },
        );
        run_linear(
            &raw mut cb,
            enc,
            &LinearCall {
                lin: &enc.diar_h2spks,
                x: &s.diar_h1,
                x_bf16: &s.x_bf16,
                res: None,
                y: &s.diar_logits,
                m: up_frames,
                act: AUD_ACT_NONE,
                round: true,
            },
        );

        let pp = AudPoolParam {
            frames: tokens as u32,
            factor: NEMO_AUDIO_UP_FACTOR as u32,
            n_spk: NEMO_AUDIO_NUM_SPK as u32,
        };
        gpu_select_kernel(&raw mut cb, enc.k_pool);
        gpu_bind_buffer(&raw mut cb, 0, &raw const s.diar_logits, 0);
        gpu_bind_buffer(&raw mut cb, 1, &raw const s.diar_probs, 0);
        gpu_copy_bytes(
            &raw mut cb,
            2,
            (&raw const pp).cast::<c_void>(),
            size_of_val(&pp),
        );
        gpu_run_kernel(
            &raw mut cb,
            1,
            tokens as u32,
            1,
            NEMO_AUDIO_NUM_SPK as u32,
            1,
            1,
        );
        gpu_commit(&raw mut cb);
    }
}

/// Updates the streaming Sortformer FIFO and speaker cache from one window's output.
fn diar_stream_update(
    st: &mut DiarStreamState,
    chunk_pre: &[f32],
    chunk_len_total: usize,
    all_preds: &[f32],
    ctx_enc: (usize, usize),
    sil_emb: &[f32; NEMO_AUDIO_DIAR_DIM],
) {
    let (lc_enc, rc_enc) = ctx_enc;
    if chunk_len_total <= lc_enc + rc_enc {
        return;
    }
    let s_len = st.spkcache_len;
    let f_len = st.fifo_len;
    let core_len = chunk_len_total - lc_enc - rc_enc;

    let fifo_preds_fresh = &all_preds[s_len * NEMO_AUDIO_NUM_SPK..];
    let chunk_core_emb = &chunk_pre[lc_enc * NEMO_AUDIO_DIAR_DIM..];
    let chunk_core_preds = &all_preds[(s_len + f_len + lc_enc) * NEMO_AUDIO_NUM_SPK..];

    let new_fifo = f_len + core_len;
    if new_fifo * NEMO_AUDIO_DIAR_DIM > st.fifo.len() {
        let next_cap = new_fifo * 2;
        st.fifo.resize(next_cap * NEMO_AUDIO_DIAR_DIM, 0.0);
        st.fifo_preds.resize(next_cap * NEMO_AUDIO_NUM_SPK, 0.0);
    }
    if f_len > 0 {
        let n = f_len * NEMO_AUDIO_NUM_SPK;
        st.fifo_preds[..n].copy_from_slice(&fifo_preds_fresh[..n]);
    }
    st.fifo[f_len * NEMO_AUDIO_DIAR_DIM..new_fifo * NEMO_AUDIO_DIAR_DIM]
        .copy_from_slice(&chunk_core_emb[..core_len * NEMO_AUDIO_DIAR_DIM]);
    st.fifo_preds[f_len * NEMO_AUDIO_NUM_SPK..new_fifo * NEMO_AUDIO_NUM_SPK]
        .copy_from_slice(&chunk_core_preds[..core_len * NEMO_AUDIO_NUM_SPK]);
    st.fifo_len = new_fifo;

    if st.fifo_len > NEMO_AUDIO_DIAR_FIFO_LEN {
        let overflow = st.fifo_len - NEMO_AUDIO_DIAR_FIFO_LEN;
        let pop_len = NEMO_AUDIO_DIAR_UPDATE_PERIOD.max(overflow).min(st.fifo_len);

        let cand_len = s_len + pop_len;
        let mut cand_e = vec_filled(0.0f32, cand_len * NEMO_AUDIO_DIAR_DIM);
        let mut cand_p = vec_filled(0.0f32, cand_len * NEMO_AUDIO_NUM_SPK);
        if s_len > 0 {
            cand_e[..s_len * NEMO_AUDIO_DIAR_DIM]
                .copy_from_slice(&st.spkcache[..s_len * NEMO_AUDIO_DIAR_DIM]);
            let old_p = if st.spkcache_compressed {
                &st.spkcache_preds[..s_len * NEMO_AUDIO_NUM_SPK]
            } else {
                &all_preds[..s_len * NEMO_AUDIO_NUM_SPK]
            };
            cand_p[..s_len * NEMO_AUDIO_NUM_SPK].copy_from_slice(old_p);
        }
        cand_e[s_len * NEMO_AUDIO_DIAR_DIM..cand_len * NEMO_AUDIO_DIAR_DIM]
            .copy_from_slice(&st.fifo[..pop_len * NEMO_AUDIO_DIAR_DIM]);
        cand_p[s_len * NEMO_AUDIO_NUM_SPK..cand_len * NEMO_AUDIO_NUM_SPK]
            .copy_from_slice(&st.fifo_preds[..pop_len * NEMO_AUDIO_NUM_SPK]);

        let rem = st.fifo_len - pop_len;
        if rem > 0 {
            st.fifo.copy_within(
                pop_len * NEMO_AUDIO_DIAR_DIM..st.fifo_len * NEMO_AUDIO_DIAR_DIM,
                0,
            );
            st.fifo_preds.copy_within(
                pop_len * NEMO_AUDIO_NUM_SPK..st.fifo_len * NEMO_AUDIO_NUM_SPK,
                0,
            );
        }
        st.fifo_len = rem;

        if cand_len > NEMO_AUDIO_DIAR_SPKCACHE_LEN {
            // SAFETY: All slices are sized exactly for the passed dimensions.
            unsafe {
                nemo_audio_sortformer_compress_spkcache(
                    cand_e.as_ptr(),
                    cand_p.as_ptr(),
                    cand_len as c_int,
                    NEMO_AUDIO_DIAR_DIM as c_int,
                    NEMO_AUDIO_NUM_SPK as c_int,
                    NEMO_AUDIO_DIAR_SPKCACHE_LEN as c_int,
                    NEMO_AUDIO_DIAR_SIL_PER_SPK as c_int,
                    sil_emb.as_ptr(),
                    st.spkcache.as_mut_ptr(),
                    st.spkcache_preds.as_mut_ptr(),
                );
            }
            st.spkcache_len = NEMO_AUDIO_DIAR_SPKCACHE_LEN;
            st.spkcache_compressed = true;
        } else {
            st.spkcache[..cand_len * NEMO_AUDIO_DIAR_DIM].copy_from_slice(&cand_e);
            st.spkcache_preds[..cand_len * NEMO_AUDIO_NUM_SPK].copy_from_slice(&cand_p);
            st.spkcache_len = cand_len;
        }
    }
}

/// Allocates common Transformer scratch buffers inside `s` for up to `max_tokens` rows.
///
/// # Safety
/// `gpu` and `slot` must point to live objects.
unsafe fn alloc_transformer_scratch(
    gpu: *mut Gpu,
    slot: *mut MemorySlot,
    s: &mut AudScratch,
    max_tokens: usize,
) -> bool {
    let max_seq_stride = align_up(max_tokens, AUD_TILE);
    let max_fp8_pad = align_up(max_tokens, AUD_FP8_M_TILE);
    let hm_bytes =
        NEMO_AUDIO_ASR_HEADS * max_seq_stride * NEMO_AUDIO_ASR_HEAD_DIM * size_of::<u16>();
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe {
        try_buf(
            gpu,
            slot,
            &mut s.input,
            max_tokens * NEMO_AUDIO_STACK_DIM * size_of::<f32>(),
        ) && try_buf(
            gpu,
            slot,
            &mut s.h,
            max_tokens * NEMO_AUDIO_ASR_DIM * size_of::<f32>(),
        ) && try_buf(
            gpu,
            slot,
            &mut s.norm,
            max_tokens * NEMO_AUDIO_ASR_DIM * size_of::<f32>(),
        ) && try_buf(
            gpu,
            slot,
            &mut s.qkv,
            max_tokens * QKV_COUNT * NEMO_AUDIO_ASR_DIM * size_of::<f32>(),
        ) && try_buf(gpu, slot, &mut s.q_hm, hm_bytes)
            && try_buf(gpu, slot, &mut s.k_hm, hm_bytes)
            && try_buf(gpu, slot, &mut s.v_hm, hm_bytes)
            && try_buf(
                gpu,
                slot,
                &mut s.attn_out,
                max_tokens * NEMO_AUDIO_ASR_DIM * size_of::<f32>(),
            )
            && try_buf(
                gpu,
                slot,
                &mut s.ffn,
                max_tokens * NEMO_AUDIO_ASR_FFN * size_of::<f32>(),
            )
            && try_buf(
                gpu,
                slot,
                &mut s.x_bf16,
                max_fp8_pad * NEMO_AUDIO_ASR_FFN * size_of::<u16>(),
            )
    }
}

/// Allocates Sortformer head and fusion/projection scratch buffers inside `s`.
///
/// # Safety
/// `gpu` and `slot` must point to live objects.
unsafe fn alloc_diar_and_fuse_scratch(
    gpu: *mut Gpu,
    slot: *mut MemorySlot,
    s: &mut AudScratch,
    max_diar_win: usize,
    fuse_chunk: usize,
) -> bool {
    let up_tf_bytes =
        max_diar_win * NEMO_AUDIO_UP_FACTOR * NEMO_AUDIO_DIAR_TF_DIM * size_of::<f32>();
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe {
        try_buf(
            gpu,
            slot,
            &mut s.diar_proj,
            max_diar_win * NEMO_AUDIO_DIAR_TF_DIM * size_of::<f32>(),
        ) && try_buf(gpu, slot, &mut s.diar_up, up_tf_bytes)
            && try_buf(gpu, slot, &mut s.diar_h1, up_tf_bytes)
            && try_buf(
                gpu,
                slot,
                &mut s.diar_logits,
                max_diar_win * NEMO_AUDIO_UP_FACTOR * NEMO_AUDIO_NUM_SPK * size_of::<f32>(),
            )
            && try_buf(
                gpu,
                slot,
                &mut s.diar_probs,
                max_diar_win * NEMO_AUDIO_NUM_SPK * size_of::<f32>(),
            )
            && try_buf(
                gpu,
                slot,
                &mut s.fuse_asr,
                fuse_chunk * NEMO_AUDIO_ASR_DIM * size_of::<f32>(),
            )
            && try_buf(
                gpu,
                slot,
                &mut s.fuse_probs,
                fuse_chunk * NEMO_AUDIO_NUM_SPK * size_of::<f32>(),
            )
            && try_buf(
                gpu,
                slot,
                &mut s.fused,
                fuse_chunk * NEMO_AUDIO_ASR_DIM * size_of::<f32>(),
            )
            && try_buf(
                gpu,
                slot,
                &mut s.proj_out,
                fuse_chunk * NEMO_AUDIO_OUT_DIM * size_of::<f32>(),
            )
    }
}

/// Packs `src` FP32 floats into a C-heap allocated BF16 array (ties to even).
fn pack_f32_to_bf16_alloc(src: &[f32]) -> *mut u16 {
    let dst = c_alloc_zeroed::<u16>(src.len());
    // SAFETY: `dst` holds `src.len()` writable `u16` elements.
    let out = unsafe { core::slice::from_raw_parts_mut(dst, src.len()) };
    for (o, &v) in out.iter_mut().zip(src.iter()) {
        *o = f32_to_bf16(v);
    }
    dst
}

/// Encodes 16 kHz mono PCM into modality embeddings `[*out_tokens, 2688]` and,
/// when `out_asr_bf16` is non-null, raw pre-fusion BF16 ASR states `[*out_tokens, 1280]`.
///
/// # Safety
/// `enc` must point to a live `NemoAudioEncoder`; `pcm` must hold `pcm_samples` floats;
/// non-null output pointers and `error[..error_cap]` must be writable. Caller frees
/// non-null `*out_embeds` and `*out_asr_bf16` via `free()`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_encode_with_asr(
    enc: *mut NemoAudioEncoder,
    pcm: *const f32,
    pcm_samples: c_int,
    wait: *const PassWait,
    out_embeds: *mut *mut f32,
    out_asr_bf16: *mut *mut u16,
    out_tokens: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Caller supplies valid pointers per function contract.
    unsafe {
        if !out_embeds.is_null() {
            *out_embeds = ptr::null_mut();
        }
        if !out_asr_bf16.is_null() {
            *out_asr_bf16 = ptr::null_mut();
        }
        if !out_tokens.is_null() {
            *out_tokens = 0;
        }
        if enc.is_null() || pcm.is_null() || pcm_samples < NEMO_AUDIO_HOP_LEN as c_int {
            write_c_error(error, error_cap, "audio clip is too short to encode");
            return 0;
        }

        if weight_group_load((*enc).weights) == 0 {
            write_c_error(
                error,
                error_cap,
                "perception weights do not fit in available memory",
            );
            return 0;
        }

        let enc_ref = &*enc;
        let mel_frames = nemo_audio_mel_frames(pcm_samples) as usize;
        let total_tokens = nemo_audio_token_count(pcm_samples) as usize;

        let mut mel_raw = vec_filled(0.0f32, mel_frames * NEMO_AUDIO_N_MELS);
        let mut mel_asr = vec_filled(0.0f32, mel_frames * NEMO_AUDIO_N_MELS);
        nemo_audio_mel_spectrogram(
            pcm,
            pcm_samples,
            enc_ref.window.as_ptr(),
            enc_ref.fb.as_ptr(),
            mel_raw.as_mut_ptr(),
        );
        nemo_audio_normalize_per_feature(
            mel_raw.as_ptr(),
            mel_frames as c_int,
            mel_asr.as_mut_ptr(),
        );

        let use_online = mel_frames > NEMO_AUDIO_ONLINE_MEL_FRAMES;
        let max_asr_win = if use_online {
            NEMO_AUDIO_ONLINE_TOKENS + NEMO_AUDIO_CTX_LEFT_TOKENS + NEMO_AUDIO_CTX_RIGHT_TOKENS
        } else {
            total_tokens
        };
        let max_diar_win = if use_online {
            NEMO_AUDIO_DIAR_SPKCACHE_LEN + NEMO_AUDIO_DIAR_FIFO_LEN + max_asr_win
        } else {
            total_tokens
        };
        let max_tokens = max_asr_win.max(max_diar_win);
        let fuse_chunk = total_tokens.min(NEMO_AUDIO_ONLINE_TOKENS);

        let mut s = AudScratch::default();
        let alloc_ok = alloc_transformer_scratch(enc_ref.gpu, enc_ref.work, &mut s, max_tokens)
            && alloc_diar_and_fuse_scratch(
                enc_ref.gpu,
                enc_ref.work,
                &mut s,
                max_diar_win,
                fuse_chunk,
            );
        if !alloc_ok {
            write_c_error(
                error,
                error_cap,
                "perception workspace does not fit in available memory",
            );
            return 0;
        }

        let mut asr_all = vec_filled(0.0f32, total_tokens * NEMO_AUDIO_ASR_DIM);
        let mut probs_all = vec_filled(0.0f32, total_tokens * NEMO_AUDIO_NUM_SPK);
        let asr_spec = asr_branch(enc_ref);

        if !use_online {
            let diar_spec = diar_branch(enc_ref, false);
            nemo_audio_stack_frames(
                mel_asr.as_ptr(),
                mel_frames as c_int,
                s.input.ptr.cast::<f32>(),
            );
            run_transformer_window(enc_ref, &s, total_tokens, &asr_spec, wait);
            gpu_sync(enc_ref.gpu);
            ptr::copy_nonoverlapping(
                s.h.ptr.cast::<f32>(),
                asr_all.as_mut_ptr(),
                total_tokens * NEMO_AUDIO_ASR_DIM,
            );

            nemo_audio_stack_frames(
                mel_raw.as_ptr(),
                mel_frames as c_int,
                s.input.ptr.cast::<f32>(),
            );
            run_transformer_window(enc_ref, &s, total_tokens, &diar_spec, wait);
            run_sortformer_head(enc_ref, &s, total_tokens);
            gpu_sync(enc_ref.gpu);
            ptr::copy_nonoverlapping(
                s.diar_probs.ptr.cast::<f32>(),
                probs_all.as_mut_ptr(),
                total_tokens * NEMO_AUDIO_NUM_SPK,
            );
        } else {
            let diar_spec = diar_branch(enc_ref, true);
            let chunk_feat = NEMO_AUDIO_ONLINE_MEL_FRAMES;
            let left_ctx_feat = NEMO_AUDIO_CTX_LEFT_TOKENS * NEMO_AUDIO_SUBSAMPLE;
            let right_ctx_feat = NEMO_AUDIO_CTX_RIGHT_TOKENS * NEMO_AUDIO_SUBSAMPLE;
            let num_chunks = mel_frames.div_ceil(chunk_feat);
            let init_fifo_cap = NEMO_AUDIO_DIAR_FIFO_LEN + max_asr_win;

            let mut st = DiarStreamState {
                spkcache: vec_filled(0.0f32, NEMO_AUDIO_DIAR_SPKCACHE_LEN * NEMO_AUDIO_DIAR_DIM),
                spkcache_preds: vec_filled(
                    0.0f32,
                    NEMO_AUDIO_DIAR_SPKCACHE_LEN * NEMO_AUDIO_NUM_SPK,
                ),
                spkcache_len: 0,
                spkcache_compressed: false,
                fifo: vec_filled(0.0f32, init_fifo_cap * NEMO_AUDIO_DIAR_DIM),
                fifo_preds: vec_filled(0.0f32, init_fifo_cap * NEMO_AUDIO_NUM_SPK),
                fifo_len: 0,
            };
            let mut chunk_pre = vec_filled(0.0f32, max_asr_win * NEMO_AUDIO_DIAR_DIM);

            for ci in 0..num_chunks {
                let start = ci * chunk_feat;
                let end = (start + chunk_feat).min(mel_frames);
                let ctx_start = start.saturating_sub(left_ctx_feat);
                let ctx_end = (end + right_ctx_feat).min(mel_frames);

                let win_mel = ctx_end - ctx_start;
                let win_toks = win_mel.div_ceil(NEMO_AUDIO_SUBSAMPLE);
                let left_off = start - ctx_start;
                let right_off = ctx_end - end;
                let left_drop = left_off / NEMO_AUDIO_SUBSAMPLE;
                let out_pos = start.div_ceil(NEMO_AUDIO_SUBSAMPLE);
                let out_end = end.div_ceil(NEMO_AUDIO_SUBSAMPLE);
                let core_len = out_end - out_pos;

                nemo_audio_stack_frames(
                    mel_asr.as_ptr().add(ctx_start * NEMO_AUDIO_N_MELS),
                    win_mel as c_int,
                    s.input.ptr.cast::<f32>(),
                );
                run_transformer_window(enc_ref, &s, win_toks, &asr_spec, wait);
                gpu_sync(enc_ref.gpu);
                ptr::copy_nonoverlapping(
                    s.h.ptr.cast::<f32>().add(left_drop * NEMO_AUDIO_ASR_DIM),
                    asr_all.as_mut_ptr().add(out_pos * NEMO_AUDIO_ASR_DIM),
                    core_len * NEMO_AUDIO_ASR_DIM,
                );

                nemo_audio_stack_frames(
                    mel_raw.as_ptr().add(ctx_start * NEMO_AUDIO_N_MELS),
                    win_mel as c_int,
                    s.input.ptr.cast::<f32>(),
                );
                let mut cb = gpu_begin(enc_ref.gpu);
                run_linear(
                    &raw mut cb,
                    enc_ref,
                    &LinearCall {
                        lin: &enc_ref.diar_pre_proj,
                        x: &s.input,
                        x_bf16: &s.x_bf16,
                        res: None,
                        y: &s.h,
                        m: win_toks,
                        act: AUD_ACT_NONE,
                        round: true,
                    },
                );
                gpu_commit(&raw mut cb);
                gpu_sync(enc_ref.gpu);
                ptr::copy_nonoverlapping(
                    s.h.ptr.cast::<f32>(),
                    chunk_pre.as_mut_ptr(),
                    win_toks * NEMO_AUDIO_DIAR_DIM,
                );

                let cat_toks = st.spkcache_len + st.fifo_len + win_toks;
                let cat_dst = s.h.ptr.cast::<f32>();
                if st.spkcache_len > 0 {
                    ptr::copy_nonoverlapping(
                        st.spkcache.as_ptr(),
                        cat_dst,
                        st.spkcache_len * NEMO_AUDIO_DIAR_DIM,
                    );
                }
                if st.fifo_len > 0 {
                    ptr::copy_nonoverlapping(
                        st.fifo.as_ptr(),
                        cat_dst.add(st.spkcache_len * NEMO_AUDIO_DIAR_DIM),
                        st.fifo_len * NEMO_AUDIO_DIAR_DIM,
                    );
                }
                ptr::copy_nonoverlapping(
                    chunk_pre.as_ptr(),
                    cat_dst.add((st.spkcache_len + st.fifo_len) * NEMO_AUDIO_DIAR_DIM),
                    win_toks * NEMO_AUDIO_DIAR_DIM,
                );

                run_transformer_window(enc_ref, &s, cat_toks, &diar_spec, wait);
                run_sortformer_head(enc_ref, &s, cat_toks);
                gpu_sync(enc_ref.gpu);

                let lc_enc = left_off / NEMO_AUDIO_SUBSAMPLE;
                let rc_enc = right_off.div_ceil(NEMO_AUDIO_SUBSAMPLE);
                let diar_core = win_toks.saturating_sub(lc_enc + rc_enc);
                let all_p = core::slice::from_raw_parts(
                    s.diar_probs.ptr.cast::<f32>(),
                    cat_toks * NEMO_AUDIO_NUM_SPK,
                );
                let win_p_base = (st.spkcache_len + st.fifo_len + lc_enc) * NEMO_AUDIO_NUM_SPK;
                for t in 0..core_len {
                    let src_t = if t < diar_core {
                        t
                    } else {
                        diar_core.saturating_sub(1)
                    };
                    let src_off = win_p_base + src_t * NEMO_AUDIO_NUM_SPK;
                    let dst_off = (out_pos + t) * NEMO_AUDIO_NUM_SPK;
                    probs_all[dst_off..dst_off + NEMO_AUDIO_NUM_SPK]
                        .copy_from_slice(&all_p[src_off..src_off + NEMO_AUDIO_NUM_SPK]);
                }

                if ci + 1 < num_chunks {
                    diar_stream_update(
                        &mut st,
                        &chunk_pre,
                        win_toks,
                        all_p,
                        (lc_enc, rc_enc),
                        &enc_ref.learnable_sil_emb,
                    );
                }
            }
        }

        drop(mel_raw);
        drop(mel_asr);

        let embeds = c_alloc_zeroed::<f32>(total_tokens * NEMO_AUDIO_OUT_DIM);
        let mut pos = 0usize;
        while pos < total_tokens {
            let rows = (total_tokens - pos).min(fuse_chunk);
            ptr::copy_nonoverlapping(
                asr_all.as_ptr().add(pos * NEMO_AUDIO_ASR_DIM),
                s.fuse_asr.ptr.cast::<f32>(),
                rows * NEMO_AUDIO_ASR_DIM,
            );
            ptr::copy_nonoverlapping(
                probs_all.as_ptr().add(pos * NEMO_AUDIO_NUM_SPK),
                s.fuse_probs.ptr.cast::<f32>(),
                rows * NEMO_AUDIO_NUM_SPK,
            );

            let mut cb = gpu_begin(enc_ref.gpu);
            let fp = AudFuseParam {
                rows: rows as u32,
                dim: NEMO_AUDIO_ASR_DIM as u32,
                n_spk: NEMO_AUDIO_NUM_SPK as u32,
                eps: LN_EPS,
                threshold: SPK_THRESHOLD,
                scale: SPK_KERNEL_SCALE,
            };
            gpu_select_kernel(&raw mut cb, enc_ref.k_fuse);
            gpu_bind_buffer(&raw mut cb, 0, &raw const s.fuse_asr, 0);
            gpu_bind_buffer(&raw mut cb, 1, &raw const s.fuse_probs, 0);
            gpu_bind_buffer(&raw mut cb, 2, &raw const enc_ref.asr_fuse_nw, 0);
            gpu_bind_buffer(&raw mut cb, 3, &raw const enc_ref.asr_fuse_nb, 0);
            gpu_bind_buffer(&raw mut cb, 4, &raw const enc_ref.diar_fuse_nw, 0);
            gpu_bind_buffer(&raw mut cb, 5, &raw const enc_ref.diar_fuse_nb, 0);
            gpu_bind_buffer(&raw mut cb, 6, &raw const enc_ref.diar_kernel, 0);
            gpu_bind_buffer(&raw mut cb, 7, &raw const s.fused, 0);
            gpu_copy_bytes(
                &raw mut cb,
                8,
                (&raw const fp).cast::<c_void>(),
                size_of_val(&fp),
            );
            gpu_run_kernel(&raw mut cb, rows as u32, 1, 1, AUD_ROW_THREADS, 1, 1);

            run_linear(
                &raw mut cb,
                enc_ref,
                &LinearCall {
                    lin: &enc_ref.proj,
                    x: &s.fused,
                    x_bf16: &s.x_bf16,
                    res: None,
                    y: &s.proj_out,
                    m: rows,
                    act: AUD_ACT_NONE,
                    round: true,
                },
            );
            gpu_commit(&raw mut cb);
            gpu_sync(enc_ref.gpu);

            ptr::copy_nonoverlapping(
                s.proj_out.ptr.cast::<f32>(),
                embeds.add(pos * NEMO_AUDIO_OUT_DIM),
                rows * NEMO_AUDIO_OUT_DIM,
            );
            pos += rows;
        }

        if !out_asr_bf16.is_null() {
            *out_asr_bf16 = pack_f32_to_bf16_alloc(&asr_all);
        }
        if !out_embeds.is_null() {
            *out_embeds = embeds;
        } else {
            libc::free(embeds.cast::<c_void>());
        }
        if !out_tokens.is_null() {
            *out_tokens = total_tokens as c_int;
        }
        1
    }
}

/// Encodes 16 kHz mono PCM into C-heap allocated BF16-rounded FP32 embeddings `[*out_tokens, 2688]`.
///
/// # Safety
/// `enc` must point to a live `NemoAudioEncoder`; `pcm` must hold `pcm_samples` floats;
/// non-null output pointers and `error[..error_cap]` must be writable. Caller frees `*out_embeds`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_encode(
    enc: *mut NemoAudioEncoder,
    pcm: *const f32,
    pcm_samples: c_int,
    wait: *const PassWait,
    out_embeds: *mut *mut f32,
    out_tokens: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Forwards validated pointers with a null optional ASR output pointer.
    unsafe {
        nemo_audio_encode_with_asr(
            enc,
            pcm,
            pcm_samples,
            wait,
            out_embeds,
            ptr::null_mut(),
            out_tokens,
            error,
            error_cap,
        )
    }
}

/// Runs only the 32-layer ASR encoder branch on 16 kHz mono PCM and outputs
/// BF16-packed ASR encoder states `[*out_tokens, 1280]` into `*out_asr_bf16`.
///
/// # Safety
/// `enc` must point to a live `NemoAudioEncoder`; `pcm` must hold `pcm_samples` floats;
/// non-null output pointers and `error[..error_cap]` must be writable. Caller frees `*out_asr_bf16`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_audio_encode_asr_only(
    enc: *mut NemoAudioEncoder,
    pcm: *const f32,
    pcm_samples: c_int,
    wait: *const PassWait,
    out_asr_bf16: *mut *mut u16,
    out_tokens: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Caller supplies valid pointers per function contract.
    unsafe {
        if !out_asr_bf16.is_null() {
            *out_asr_bf16 = ptr::null_mut();
        }
        if !out_tokens.is_null() {
            *out_tokens = 0;
        }
        if enc.is_null() || pcm.is_null() || pcm_samples < NEMO_AUDIO_HOP_LEN as c_int {
            write_c_error(error, error_cap, "audio clip is too short to encode");
            return 0;
        }
        if weight_group_load((*enc).weights) == 0 {
            write_c_error(
                error,
                error_cap,
                "perception weights do not fit in available memory",
            );
            return 0;
        }

        let enc_ref = &*enc;
        let mel_frames = nemo_audio_mel_frames(pcm_samples) as usize;
        let total_tokens = nemo_audio_token_count(pcm_samples) as usize;

        let mut mel_raw = vec_filled(0.0f32, mel_frames * NEMO_AUDIO_N_MELS);
        let mut mel_asr = vec_filled(0.0f32, mel_frames * NEMO_AUDIO_N_MELS);
        nemo_audio_mel_spectrogram(
            pcm,
            pcm_samples,
            enc_ref.window.as_ptr(),
            enc_ref.fb.as_ptr(),
            mel_raw.as_mut_ptr(),
        );
        nemo_audio_normalize_per_feature(
            mel_raw.as_ptr(),
            mel_frames as c_int,
            mel_asr.as_mut_ptr(),
        );
        drop(mel_raw);

        let use_online = mel_frames > NEMO_AUDIO_ONLINE_MEL_FRAMES;
        let max_tokens = if use_online {
            NEMO_AUDIO_ONLINE_TOKENS + NEMO_AUDIO_CTX_LEFT_TOKENS + NEMO_AUDIO_CTX_RIGHT_TOKENS
        } else {
            total_tokens
        };

        let mut s = AudScratch::default();
        if !alloc_transformer_scratch(enc_ref.gpu, enc_ref.work, &mut s, max_tokens) {
            write_c_error(
                error,
                error_cap,
                "perception workspace does not fit in available memory",
            );
            return 0;
        }

        let mut asr_all = vec_filled(0.0f32, total_tokens * NEMO_AUDIO_ASR_DIM);
        let asr_spec = asr_branch(enc_ref);

        if !use_online {
            nemo_audio_stack_frames(
                mel_asr.as_ptr(),
                mel_frames as c_int,
                s.input.ptr.cast::<f32>(),
            );
            run_transformer_window(enc_ref, &s, total_tokens, &asr_spec, wait);
            gpu_sync(enc_ref.gpu);
            ptr::copy_nonoverlapping(
                s.h.ptr.cast::<f32>(),
                asr_all.as_mut_ptr(),
                total_tokens * NEMO_AUDIO_ASR_DIM,
            );
        } else {
            let chunk_feat = NEMO_AUDIO_ONLINE_MEL_FRAMES;
            let left_ctx_feat = NEMO_AUDIO_CTX_LEFT_TOKENS * NEMO_AUDIO_SUBSAMPLE;
            let right_ctx_feat = NEMO_AUDIO_CTX_RIGHT_TOKENS * NEMO_AUDIO_SUBSAMPLE;
            let num_chunks = mel_frames.div_ceil(chunk_feat);
            for ci in 0..num_chunks {
                let start = ci * chunk_feat;
                let end = (start + chunk_feat).min(mel_frames);
                let ctx_start = start.saturating_sub(left_ctx_feat);
                let ctx_end = (end + right_ctx_feat).min(mel_frames);

                let win_mel = ctx_end - ctx_start;
                let win_toks = win_mel.div_ceil(NEMO_AUDIO_SUBSAMPLE);
                let left_drop = (start - ctx_start) / NEMO_AUDIO_SUBSAMPLE;
                let out_pos = start.div_ceil(NEMO_AUDIO_SUBSAMPLE);
                let out_end = end.div_ceil(NEMO_AUDIO_SUBSAMPLE);
                let core_len = out_end - out_pos;

                nemo_audio_stack_frames(
                    mel_asr.as_ptr().add(ctx_start * NEMO_AUDIO_N_MELS),
                    win_mel as c_int,
                    s.input.ptr.cast::<f32>(),
                );
                run_transformer_window(enc_ref, &s, win_toks, &asr_spec, wait);
                gpu_sync(enc_ref.gpu);
                ptr::copy_nonoverlapping(
                    s.h.ptr.cast::<f32>().add(left_drop * NEMO_AUDIO_ASR_DIM),
                    asr_all.as_mut_ptr().add(out_pos * NEMO_AUDIO_ASR_DIM),
                    core_len * NEMO_AUDIO_ASR_DIM,
                );
            }
        }

        let packed = pack_f32_to_bf16_alloc(&asr_all);
        if !out_asr_bf16.is_null() {
            *out_asr_bf16 = packed;
        } else {
            libc::free(packed.cast::<c_void>());
        }
        if !out_tokens.is_null() {
            *out_tokens = total_tokens as c_int;
        }
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Maximum allowed absolute error between FFT and direct DFT log-mel frames.
    const TOL_MEL: f32 = 1e-4;
    /// Maximum allowed mean offset after per-feature normalization.
    const TOL_NORM: f32 = 1e-5;
    /// Maximum allowed BF16 quantization error on sinusoidal speaker kernel values.
    const TOL_SIN: f32 = 1e-2;
    /// Sample count representing 0.1 s at 16 kHz for the frontend DFT test.
    const TEST_SAMPLES: usize = 1600;
    /// Constant-mel frame count used to verify zero-variance normalization.
    const CONST_FRAMES: usize = 4;
    /// Constant negative mel value used for the zero-variance test.
    const CONST_MEL_VAL: f32 = -7.25;
    /// Number of input frames used in the speaker-cache compression test.
    const COMP_FRAMES: usize = 240;
    /// Compact embedding width used in the speaker-cache compression test.
    const COMP_DIM: usize = 8;
    /// Marker value placed inside the synthetic silence embedding vector.
    const SIL_TAG: f32 = -99.0;

    /// Computes an independent direct DFT reference for one log-mel frame.
    fn ref_mel_frame(padded: &[f32], frame: usize, window: &[f32], fb: &[f32]) -> Vec<f32> {
        let mut x = [0.0f32; NEMO_AUDIO_N_FFT];
        let base = &padded[frame * NEMO_AUDIO_HOP_LEN..];
        for i in 0..NEMO_AUDIO_WIN_LEN {
            x[WIN_OFFSET + i] = base[WIN_OFFSET + i] * window[i];
        }
        let mut power = [0.0f64; NEMO_AUDIO_N_BINS];
        for (k, p) in power.iter_mut().enumerate() {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &xv) in x.iter().enumerate() {
                let ang = -TAU * (k as f64) * (n as f64) / (NEMO_AUDIO_N_FFT as f64);
                re += f64::from(xv) * ang.cos();
                im += f64::from(xv) * ang.sin();
            }
            *p = re * re + im * im;
        }
        let mut out = vec![0.0f32; NEMO_AUDIO_N_MELS];
        let fb_rows = fb.as_chunks::<NEMO_AUDIO_N_BINS>().0;
        for (dst, row) in out.iter_mut().zip(fb_rows.iter()) {
            let mut e = 0.0f64;
            for (&w, &p) in row.iter().zip(power.iter()) {
                e += f64::from(w) * p;
            }
            *dst = (e + f64::from(LOG_ZERO_GUARD)).ln() as f32;
        }
        out
    }

    #[test]
    fn frontend_counts_fft_norm_and_stacking() {
        assert_eq!(nemo_audio_mel_frames(0), 0);
        assert_eq!(nemo_audio_token_count(0), 0);
        assert_eq!(nemo_audio_mel_frames(159), 0);
        assert_eq!(nemo_audio_token_count(159), 0);
        assert_eq!(nemo_audio_mel_frames(160), 1);
        assert_eq!(nemo_audio_token_count(160), 1);
        assert_eq!(nemo_audio_mel_frames(16_000), 100);
        assert_eq!(nemo_audio_token_count(16_000), 13);
        assert_eq!(nemo_audio_mel_frames(480_000), 3000);
        assert_eq!(nemo_audio_token_count(480_000), 375);

        let mut pcm = vec![0.0f32; TEST_SAMPLES];
        for (i, sample) in pcm.iter_mut().enumerate() {
            let t = (i as f64) / (NEMO_AUDIO_SAMPLE_RATE as f64);
            *sample =
                0.4 * ((TAU * 440.0 * t).sin() as f32) + 0.25 * ((TAU * 1320.0 * t).cos() as f32);
        }
        let mut window = vec![0.0f32; NEMO_AUDIO_WIN_LEN];
        for (i, w) in window.iter_mut().enumerate() {
            let phase = TAU * (i as f64) / ((NEMO_AUDIO_WIN_LEN - 1) as f64);
            *w = 0.5 * (1.0 - (phase.cos() as f32));
        }
        let mut fb = vec![0.0f32; NEMO_AUDIO_N_MELS * NEMO_AUDIO_N_BINS];
        for m in 0..NEMO_AUDIO_N_MELS {
            let bin = 1 + (m * (NEMO_AUDIO_N_BINS - 2)) / NEMO_AUDIO_N_MELS;
            fb[m * NEMO_AUDIO_N_BINS + bin] = 0.5;
            fb[m * NEMO_AUDIO_N_BINS + bin + 1] = 0.5;
        }

        let frames = nemo_audio_mel_frames(TEST_SAMPLES as c_int) as usize;
        let mut mel = vec![0.0f32; frames * NEMO_AUDIO_N_MELS];
        // SAFETY: All slices match the exact required dimensions.
        unsafe {
            nemo_audio_mel_spectrogram(
                pcm.as_ptr(),
                TEST_SAMPLES as c_int,
                window.as_ptr(),
                fb.as_ptr(),
                mel.as_mut_ptr(),
            );
        }

        let mut padded = vec![0.0f32; TEST_SAMPLES + 2 * STFT_PAD];
        padded[STFT_PAD] = pcm[0];
        for i in 1..TEST_SAMPLES {
            padded[STFT_PAD + i] = pcm[i] - PREEMPH_COEFF * pcm[i - 1];
        }

        let mut max_err = 0.0f32;
        for f in (0..frames).step_by(3) {
            let reference = ref_mel_frame(&padded, f, &window, &fb);
            let got = &mel[f * NEMO_AUDIO_N_MELS..(f + 1) * NEMO_AUDIO_N_MELS];
            for (&g, &r) in got.iter().zip(reference.iter()) {
                max_err = max_err.max((g - r).abs());
            }
        }
        assert!(
            max_err < TOL_MEL,
            "log-mel FFT matches direct DFT (max={max_err:.2e})"
        );

        let mut norm = vec![0.0f32; frames * NEMO_AUDIO_N_MELS];
        // SAFETY: `mel` and `norm` hold `frames * 128` floats.
        unsafe {
            nemo_audio_normalize_per_feature(mel.as_ptr(), frames as c_int, norm.as_mut_ptr());
        }
        let mut norm_mean_err = 0.0f32;
        for m in 0..NEMO_AUDIO_N_MELS {
            let mut s = 0.0f64;
            for f in 0..frames {
                s += f64::from(norm[f * NEMO_AUDIO_N_MELS + m]);
            }
            norm_mean_err = norm_mean_err.max((s / (frames as f64)).abs() as f32);
        }
        assert!(
            norm_mean_err < TOL_NORM,
            "per-feature norm zero mean (max={norm_mean_err:.2e})"
        );

        let const_mel = vec![CONST_MEL_VAL; CONST_FRAMES * NEMO_AUDIO_N_MELS];
        let mut const_norm = vec![0.0f32; CONST_FRAMES * NEMO_AUDIO_N_MELS];
        // SAFETY: Both slices hold `CONST_FRAMES * 128` floats.
        unsafe {
            nemo_audio_normalize_per_feature(
                const_mel.as_ptr(),
                CONST_FRAMES as c_int,
                const_norm.as_mut_ptr(),
            );
        }
        assert!(
            const_norm
                .iter()
                .all(|&v| v.is_finite() && v.abs() <= NORM_EPS),
            "constant mel normalizes cleanly without NaN"
        );

        let mut stacked = vec![0.0f32; 2 * NEMO_AUDIO_STACK_DIM];
        // SAFETY: `norm` holds 10 frames and `stacked` holds 2 stacked tokens.
        unsafe {
            nemo_audio_stack_frames(norm.as_ptr(), frames as c_int, stacked.as_mut_ptr());
        }
        for s in 0..NEMO_AUDIO_SUBSAMPLE {
            assert_eq!(
                &stacked[s * NEMO_AUDIO_N_MELS..(s + 1) * NEMO_AUDIO_N_MELS],
                &norm[s * NEMO_AUDIO_N_MELS..(s + 1) * NEMO_AUDIO_N_MELS]
            );
        }
        for s in 0..2 {
            assert_eq!(
                &stacked[NEMO_AUDIO_STACK_DIM + s * NEMO_AUDIO_N_MELS
                    ..NEMO_AUDIO_STACK_DIM + (s + 1) * NEMO_AUDIO_N_MELS],
                &norm[(8 + s) * NEMO_AUDIO_N_MELS..(9 + s) * NEMO_AUDIO_N_MELS]
            );
        }
        assert!(
            stacked[NEMO_AUDIO_STACK_DIM + 2 * NEMO_AUDIO_N_MELS..]
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn sinusoid_kernel_matches_speakers_zero_and_one() {
        let mut k = vec![0.0f32; NEMO_AUDIO_NUM_SPK * NEMO_AUDIO_ASR_DIM];
        // SAFETY: `k` holds `8 * 1280` writable floats.
        unsafe {
            nemo_audio_build_sinusoid_kernel(
                k.as_mut_ptr(),
                NEMO_AUDIO_NUM_SPK as c_int,
                NEMO_AUDIO_ASR_DIM as c_int,
            );
        }
        for pair in k[..NEMO_AUDIO_ASR_DIM].as_chunks::<2>().0 {
            assert_eq!(pair[0], 0.0);
            assert_eq!(pair[1], 1.0);
        }
        assert!((k[NEMO_AUDIO_ASR_DIM] - 1.0f32.sin()).abs() < TOL_SIN);
        assert!((k[NEMO_AUDIO_ASR_DIM + 1] - 1.0f32.cos()).abs() < TOL_SIN);
    }

    #[test]
    fn sortformer_compress_keeps_order_and_silence() {
        let mut embs = vec![0.0f32; COMP_FRAMES * COMP_DIM];
        let mut preds = vec![0.0f32; COMP_FRAMES * NEMO_AUDIO_NUM_SPK];
        let sil = [SIL_TAG; COMP_DIM];

        for f in 0..COMP_FRAMES {
            embs[f * COMP_DIM..(f + 1) * COMP_DIM].fill(f as f32);
            if f < 100 {
                preds[f * NEMO_AUDIO_NUM_SPK] = 0.95;
            } else if f < 200 {
                preds[f * NEMO_AUDIO_NUM_SPK + 1] = 0.92;
            }
        }

        let mut out_e = vec![0.0f32; NEMO_AUDIO_DIAR_SPKCACHE_LEN * COMP_DIM];
        let mut out_p = vec![0.0f32; NEMO_AUDIO_DIAR_SPKCACHE_LEN * NEMO_AUDIO_NUM_SPK];
        // SAFETY: All slices satisfy the required dimensions.
        unsafe {
            nemo_audio_sortformer_compress_spkcache(
                embs.as_ptr(),
                preds.as_ptr(),
                COMP_FRAMES as c_int,
                COMP_DIM as c_int,
                NEMO_AUDIO_NUM_SPK as c_int,
                NEMO_AUDIO_DIAR_SPKCACHE_LEN as c_int,
                NEMO_AUDIO_DIAR_SIL_PER_SPK as c_int,
                sil.as_ptr(),
                out_e.as_mut_ptr(),
                out_p.as_mut_ptr(),
            );
        }

        let mut spk0_cnt = 0usize;
        let mut spk1_cnt = 0usize;
        let mut sil_cnt = 0usize;
        let mut ordered = true;
        let mut prev0 = -1.0f32;
        let mut prev1 = -1.0f32;
        for i in 0..NEMO_AUDIO_DIAR_SPKCACHE_LEN {
            let tag = out_e[i * COMP_DIM];
            let p_row = &out_p[i * NEMO_AUDIO_NUM_SPK..(i + 1) * NEMO_AUDIO_NUM_SPK];
            if tag == SIL_TAG {
                sil_cnt += 1;
                if p_row.iter().any(|&v| v != 0.0) {
                    ordered = false;
                }
            } else if p_row[0] > 0.5 {
                spk0_cnt += 1;
                if tag <= prev0 {
                    ordered = false;
                }
                prev0 = tag;
            } else if p_row[1] > 0.5 {
                spk1_cnt += 1;
                if tag <= prev1 {
                    ordered = false;
                }
                prev1 = tag;
            }
        }
        assert!(
            spk0_cnt > 50 && spk1_cnt > 50 && sil_cnt >= NEMO_AUDIO_NUM_SPK,
            "spkcache keeps both speakers and silence markers ({spk0_cnt}, {spk1_cnt}, {sil_cnt})"
        );
        assert!(
            ordered,
            "spkcache preserves per-speaker frame order and zero silence"
        );
    }
}
