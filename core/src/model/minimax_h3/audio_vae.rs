//! MiniMax-H3 Audio VAE: a 32 kHz stereo waveform codec with a BigVGAN decoder
//! and a DAC encoder plus causal attention projection (40 latent frames/s,
//! 800 samples per latent frame, 32 latent channels per stereo channel).

use core::ffi::{c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;

use crate::base::die_msg;
use crate::engine::safetensors::{Tensor, TensorIndex, tensor_index_close, tensor_index_open_file};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_free,
    weight_group_load, weight_group_new, weight_group_required_bytes, weight_group_resident_bytes,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_round_up_to_pages, gpu_run_kernel, gpu_select_kernel,
    gpu_try_alloc_required,
};
use crate::memory::{MemoryAccount, MemoryKind, MemorySlot, memory_slot_init, memory_slot_remove};

use super::image_vae::LayerNormParam;
use super::quant::{
    MINIMAX_H3_QKV_PARTS, MinimaxH3RunHooks, c_alloc_zeroed, get_tensor, minimax_h3_gpu_wait_hooks,
    minimax_h3_read_tensor_bytes, minimax_h3_should_stop, to_weight_tensor,
};

/// Audio output sample rate in Hz.
pub const MINIMAX_H3_AUDIO_SAMPLE_RATE: c_int = 32_000;

/// PCM samples per audio latent frame.
pub const MINIMAX_H3_AUDIO_HOP_LENGTH: c_int = 800;

/// Audio latent frames per second (`sample_rate / hop_length = 40`).
pub const MINIMAX_H3_AUDIO_LATENT_RATE: c_int =
    MINIMAX_H3_AUDIO_SAMPLE_RATE / MINIMAX_H3_AUDIO_HOP_LENGTH;

/// Channels per stereo audio latent frame.
pub const MINIMAX_H3_AUDIO_LATENT_CHANNELS: c_int = 32;

/// Stereo waveform channel count.
pub const MINIMAX_H3_AUDIO_STEREO_CHANNELS: c_int = 2;

/// Internal hidden width shared by DAC encoder output and BigVGAN decoder input.
const AUDIO_LATENT_DIM: c_int = 2048;

/// Initial channel count produced by BigVGAN `conv_pre`.
const AUDIO_DEC_INIT_CH: c_int = 1024;

/// Initial channel count produced by DAC encoder input convolution.
const AUDIO_ENC_INIT_CH: c_int = 64;

/// Number of BigVGAN transposed-convolution upsampling stages.
const AUDIO_UP_STAGES: usize = 7;

/// Number of parallel residual kernel sizes per BigVGAN upsampling stage.
const AUDIO_RES_KERNELS: usize = 3;

/// Number of dilated convolutions inside each BigVGAN AMPBlock1.
const AUDIO_RES_DILS: usize = 3;

/// Number of anti-aliased SnakeBeta activations inside each AMPBlock1 (`2 * AUDIO_RES_DILS`).
const AUDIO_RES_ACTS: usize = 2 * AUDIO_RES_DILS;

/// Total BigVGAN AMPBlock1 residual blocks (`7 * 3 = 21`).
const AUDIO_RES_BLOCKS: usize = AUDIO_UP_STAGES * AUDIO_RES_KERNELS;

/// Number of DAC encoder downsampling stages.
const AUDIO_ENC_STAGES: usize = 5;

/// Number of dilated residual units per DAC encoder stage.
const AUDIO_ENC_RES_UNITS: usize = 3;

/// Tap count of each Kaiser-sinc upsample and downsample low-pass filter.
const AUDIO_ACT_FILTER_K: c_int = 12;

/// Hidden width of the encoder GeGLU projection MLP.
const AUDIO_ATTN_MLP_HIDDEN: c_int = 64;

/// Kernel width of BigVGAN `conv_pre`.
const AUDIO_CONV_PRE_K: c_int = 7;

/// Symmetric zero padding of BigVGAN `conv_pre`.
const AUDIO_CONV_PRE_PAD: c_int = 3;

/// Kernel width of BigVGAN `conv_post`.
const AUDIO_CONV_POST_K: c_int = 7;

/// Symmetric zero padding of BigVGAN `conv_post`.
const AUDIO_CONV_POST_PAD: c_int = 3;

/// Kernel width of the DAC encoder stem convolution.
const AUDIO_ENC_IN_K: c_int = 7;

/// Symmetric zero padding of the DAC encoder stem convolution.
const AUDIO_ENC_IN_PAD: c_int = 3;

/// Kernel width of each DAC encoder dilated residual convolution.
const AUDIO_ENC_RES_K: c_int = 7;

/// Kernel width of the DAC encoder final convolution.
const AUDIO_ENC_OUT_K: c_int = 3;

/// Symmetric zero padding of the DAC encoder final convolution.
const AUDIO_ENC_OUT_PAD: c_int = 1;

/// Kernel width for pointwise `1 x 1` 1D convolutions.
const AUDIO_CONV_K1: c_int = 1;

/// Tensor rank for 1D convolution weights (`[d0, d1, k]`).
const AUDIO_CONV_RANK: c_int = 3;

/// Tensor rank for 2D linear projection weights (`[n, k]`).
const AUDIO_LIN_RANK: c_int = 2;

/// Combined QKV projection output width (`3 * AUDIO_LATENT_DIM`).
const AUDIO_QKV_WIDTH: c_int = MINIMAX_H3_QKV_PARTS * AUDIO_LATENT_DIM;

/// Channel multiplier applied across each DAC encoder downsampling stage.
const AUDIO_ENC_CH_MULT: c_int = 2;

/// LayerNorm epsilon in encoder attention projection and GeGLU MLP.
const AUDIO_NORM_EPS: f32 = 1e-5;

/// Minimum tensor byte size for sector-aligned uncached weight reads.
const ALIGN_READ_MIN_BYTES: u64 = 65_536;

/// BigVGAN upsampling factors per stage (product equals 800).
const UP_RATES: [c_int; AUDIO_UP_STAGES] = [5, 5, 2, 2, 2, 2, 2];

/// BigVGAN transposed-convolution kernel widths per stage.
const UP_KERNELS: [c_int; AUDIO_UP_STAGES] = [9, 9, 4, 4, 4, 4, 4];

/// BigVGAN transposed-convolution paddings per stage.
const UP_PADS: [c_int; AUDIO_UP_STAGES] = [2, 2, 1, 1, 1, 1, 1];

/// BigVGAN AMPBlock1 residual kernel sizes.
const RES_KERNELS: [c_int; AUDIO_RES_KERNELS] = [3, 7, 11];

/// BigVGAN AMPBlock1 convolution dilations.
const RES_DILATIONS: [c_int; AUDIO_RES_DILS] = [1, 3, 5];

/// DAC encoder downsampling strides per stage (product equals 800).
const ENC_RATES: [c_int; AUDIO_ENC_STAGES] = [2, 4, 4, 5, 5];

/// DAC encoder residual unit dilations.
const ENC_DILATIONS: [c_int; AUDIO_ENC_RES_UNITS] = [1, 3, 9];

/// Peak `channels * length` elements per latent frame in the decode workspace (`256 * 25`).
const DEC_MAX_ELEMS_PER_FRAME: u64 = 6_400;

/// Peak `channels * length` elements per latent frame in the encode workspace (`64 * 800`).
const ENC_MAX_ELEMS_PER_FRAME: u64 = 51_200;

/// Count of equal-sized GPU buffers in the decode workspace (`x, t0, t1, b0, b1, b2`).
const DEC_WORK_BUFS: usize = 6;

/// Count of full-size GPU buffers in the encode workspace (`ws[0..3]`).
const ENC_WORK_BUFS: usize = 3;

/// Count of compact attention-projection scratch GPU buffers in the encode workspace.
const ENC_SMALL_BUFS: usize = 4;

/// Metal SIMD width in lanes matching `minimax_h3_audio_vae.metal`.
const SIMD_W: u32 = 32;

/// Output channel tile size for 1D convolution threadgroups.
const CONV_TILE_CO: u32 = 32;

/// Threads per threadgroup for 1D convolution and transposed convolution kernels.
const CONV_THREADS: u32 = 128;

/// Row tile height for FP32 linear projection threadgroups.
const LIN_TILE_M: u32 = 64;

/// Output column tile width for FP32 linear projection threadgroups.
const LIN_TILE_N: u32 = 32;

/// Threads per threadgroup for FP32 linear projection kernels.
const LIN_THREADS: u32 = 128;

/// Temporal tile width and threadgroup size for fused anti-aliased SnakeBeta activation.
const ACT_TILE_T: u32 = 256;

/// Threads per threadgroup for elementwise audio kernels.
const ELEM_THREADS: u32 = 64;

/// Square tile side length for 2D matrix transpose threadgroups.
const TRANS_TILE: u32 = 16;

/// LayerNorm threadgroup size for wide rows (`dim >= 256`).
const NORM_THREADS_WIDE: u32 = 256;

/// LayerNorm threadgroup size for narrow rows (`dim < 256`).
const NORM_THREADS_NARROW: u32 = 32;

/// Threads per threadgroup for causal attention pooling.
const ATTN_THREADS: u32 = 256;

/// Parameters passed to `minimax_h3_audio_conv1d`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioConv1dParam {
    /// Input channel count.
    c_in: u32,
    /// Output channel count.
    c_out: u32,
    /// Input temporal length.
    l_in: u32,
    /// Output temporal length.
    l_out: u32,
    /// Kernel width.
    k: u32,
    /// Temporal stride.
    stride: u32,
    /// Symmetric zero padding.
    pad: u32,
    /// Kernel dilation.
    dilation: u32,
    /// Non-zero when a bias vector is added.
    has_bias: u32,
    /// Non-zero when a residual tensor is added.
    add_res: u32,
    /// Leading and trailing residual crop length.
    res_crop: u32,
    /// Non-zero when output values are clamped to `[-1, 1]`.
    clamp_out: u32,
}

/// Parameters passed to `minimax_h3_audio_conv_transpose1d`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioConvT1dParam {
    /// Input channel count.
    c_in: u32,
    /// Output channel count.
    c_out: u32,
    /// Input temporal length.
    l_in: u32,
    /// Output temporal length.
    l_out: u32,
    /// Kernel width.
    k: u32,
    /// Temporal upsampling stride.
    stride: u32,
    /// Transposed-convolution padding.
    pad: u32,
}

/// Parameters passed to `minimax_h3_audio_snake1d` and `minimax_h3_audio_act1d_snakebeta`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioChLenParam {
    /// Channel count.
    channels: u32,
    /// Sequence length in samples or frames.
    length: u32,
}

/// Parameters passed to `minimax_h3_audio_affine_ch`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioAffineParam {
    /// Channel count.
    channels: u32,
    /// Sequence length in frames.
    length: u32,
    /// Direction flag (`0` denormalize, `1` normalize).
    invert: u32,
}

/// Parameters passed to `minimax_h3_audio_transpose`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioTransposeParam {
    /// Input row count.
    rows: u32,
    /// Input column count.
    cols: u32,
}

/// Parameters passed to `minimax_h3_audio_linear_f32`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioLinearParam {
    /// Input row count.
    m: u32,
    /// Output width in floats.
    n: u32,
    /// Input width in floats.
    k: u32,
    /// Non-zero when bias is added.
    has_bias: u32,
    /// Non-zero when a residual buffer is added.
    add_res: u32,
}

/// Parameters passed to `minimax_h3_audio_geglu_tanh`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioGeGluParam {
    /// Total element count.
    n: u32,
}

/// Parameters passed to `minimax_h3_audio_causal_attn_pool`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioCausalAttnParam {
    /// Sequence length in latent frames.
    seq_len: u32,
}

/// FP32 1D convolution weights and optional bias.
struct AudioConv {
    /// Convolution weight `[c_out, c_in, k]` (or `[c_in, c_out, k]` when transposed).
    w: Buf,
    /// Optional bias vector `[c_out]`.
    b: Buf,
    /// Input channel count.
    c_in: c_int,
    /// Output channel count.
    c_out: c_int,
    /// Kernel width.
    k: c_int,
    /// Temporal stride.
    stride: c_int,
    /// Zero padding.
    pad: c_int,
    /// Kernel dilation.
    dilation: c_int,
    /// Non-zero when `b` holds a bias vector.
    has_bias: c_int,
}

/// BigVGAN anti-aliased `Activation1d(SnakeBeta)` parameters.
struct AudioAct1d {
    /// Log-scale SnakeBeta frequency parameter `[channels]`.
    alpha: Buf,
    /// Log-scale SnakeBeta magnitude parameter `[channels]`.
    beta: Buf,
    /// 12-tap Kaiser-sinc upsample filter `[1, 1, 12]`.
    f_up: Buf,
    /// 12-tap Kaiser-sinc downsample low-pass filter `[1, 1, 12]`.
    f_down: Buf,
}

/// BigVGAN `AMPBlock1` residual block weights.
struct AudioAmpBlock {
    /// Three dilated convolutions.
    convs1: [AudioConv; AUDIO_RES_DILS],
    /// Three unit-dilation convolutions.
    convs2: [AudioConv; AUDIO_RES_DILS],
    /// Six anti-aliased SnakeBeta activations paired with `convs1` and `convs2`.
    acts: [AudioAct1d; AUDIO_RES_ACTS],
}

/// DAC encoder dilated residual unit weights.
struct AudioEncResUnit {
    /// Per-channel Snake1d frequency parameter before `conv1`.
    alpha1: Buf,
    /// Per-channel Snake1d frequency parameter before `conv2`.
    alpha2: Buf,
    /// Dilated `k = 7` convolution.
    conv1: AudioConv,
    /// Pointwise `k = 1` projection.
    conv2: AudioConv,
}

/// DAC encoder downsampling stage weights.
struct AudioEncStage {
    /// Three residual units with dilations 1, 3, and 9.
    units: [AudioEncResUnit; AUDIO_ENC_RES_UNITS],
    /// Snake1d frequency parameter before strided downsampling.
    alpha: Buf,
    /// Strided downsampling convolution.
    down: AudioConv,
}

/// FP32 affine LayerNorm weight and bias pair.
struct AudioNorm {
    /// Scale weight vector.
    w: Buf,
    /// Bias vector.
    b: Buf,
}

/// FP32 linear projection weight and bias pair.
struct AudioLinear {
    /// Row-major weight matrix `[n, k]`.
    w: Buf,
    /// Bias vector `[n]`.
    b: Buf,
    /// Output width.
    n: c_int,
    /// Input width.
    k: c_int,
}

/// Three checkpoint bias tensors concatenated into the attention projection QKV bias.
#[repr(C)]
#[derive(Clone, Copy)]
struct QkvBiasParam {
    /// Query bias tensor `[AUDIO_LATENT_DIM]`.
    q_bias: Tensor,
    /// Zeroed key bias tensor `[AUDIO_LATENT_DIM]`.
    k_bias: Tensor,
    /// Value bias tensor `[AUDIO_LATENT_DIM]`.
    v_bias: Tensor,
}

/// Loaded MiniMax-H3 Audio VAE handle.
pub struct MinimaxH3AudioVae {
    /// GPU device handle.
    gpu: *mut Gpu,
    /// Automatic workspace memory slot for transient decode and encode buffers.
    workspace_slot: MemorySlot,
    /// Open safetensors index for the audio VAE checkpoint file.
    tensors: *mut TensorIndex,
    /// Decoder weight group.
    dec_weights: *mut WeightGroup,
    /// Encoder weight group.
    enc_weights: *mut WeightGroup,

    /// Decoder per-channel latent mean `[32]`.
    dec_mean: Buf,
    /// Decoder per-channel latent standard deviation `[32]`.
    dec_std: Buf,
    /// Decoder input pointwise projection (`32 -> 2048`, `k = 1`).
    dec_in_proj: AudioConv,
    /// BigVGAN pre-upsampling convolution (`2048 -> 1024`, `k = 7`).
    conv_pre: AudioConv,
    /// Seven BigVGAN transposed-convolution upsampling stages.
    ups: [AudioConv; AUDIO_UP_STAGES],
    /// Twenty-one BigVGAN `AMPBlock1` residual blocks (`7 * 3`).
    resblocks: [AudioAmpBlock; AUDIO_RES_BLOCKS],
    /// Final anti-aliased activation before waveform projection.
    act_post: AudioAct1d,
    /// Final bias-free convolution producing mono waveform `[1, L]`.
    conv_post: AudioConv,

    /// Encoder per-channel latent mean `[32]`.
    enc_mean: Buf,
    /// Encoder per-channel latent standard deviation `[32]`.
    enc_std: Buf,
    /// DAC initial stem convolution (`1 -> 64`, `k = 7`).
    enc_in: AudioConv,
    /// Five DAC encoder downsampling stages.
    enc_stages: [AudioEncStage; AUDIO_ENC_STAGES],
    /// Final DAC encoder Snake1d parameter `[1, 2048, 1]`.
    enc_out_alpha: Buf,
    /// Final DAC encoder convolution (`2048 -> 2048`, `k = 3`).
    enc_out: AudioConv,
    /// Attention projection pre-attention LayerNorm (`2048`).
    norm1: AudioNorm,
    /// Attention projection pre-MLP LayerNorm (`32`).
    norm2: AudioNorm,
    /// Attention projection skip-branch LayerNorm (`2048`).
    norm3: AudioNorm,
    /// GeGLU MLP inner LayerNorm (`32`).
    mlp_norm: AudioNorm,
    /// Attention projection fused QKV linear (`6144 x 2048`).
    attn_qkv: AudioLinear,
    /// Attention output linear (`32 x 32`).
    attn_proj: AudioLinear,
    /// Skip-branch linear (`32 x 2048`).
    skip_proj: AudioLinear,
    /// GeGLU gate linear (`64 x 32`).
    mlp_w0: AudioLinear,
    /// GeGLU value linear (`64 x 32`).
    mlp_w1: AudioLinear,
    /// GeGLU output linear (`32 x 64`).
    mlp_w2: AudioLinear,
    /// Posterior mean pointwise projection (`32 -> 32`, `k = 1`).
    mean_proj: AudioConv,

    /// Compiled `minimax_h3_audio_conv1d` kernel index.
    k_conv1d: c_int,
    /// Compiled `minimax_h3_audio_conv_transpose1d` kernel index.
    k_conv_t1d: c_int,
    /// Compiled `minimax_h3_audio_snake1d` kernel index.
    k_snake1d: c_int,
    /// Compiled `minimax_h3_audio_act1d_snakebeta` kernel index.
    k_act1d: c_int,
    /// Compiled `minimax_h3_audio_avg3` kernel index.
    k_avg3: c_int,
    /// Compiled `minimax_h3_audio_affine_ch` kernel index.
    k_affine: c_int,
    /// Compiled `minimax_h3_audio_transpose` kernel index.
    k_transpose: c_int,
    /// Compiled `minimax_h3_audio_linear_f32` kernel index.
    k_linear: c_int,
    /// Compiled `minimax_h3_audio_geglu_tanh` kernel index.
    k_geglu: c_int,
    /// Compiled `minimax_h3_audio_causal_attn_pool` kernel index.
    k_causal_attn: c_int,
    /// Compiled `minimax_h3_layernorm` kernel index.
    k_layernorm: c_int,
}

/// Adds an FP32 tensor verified to match `expected_elems` to `group`.
unsafe fn add_f32_tensor(
    group: *mut WeightGroup,
    dst: *mut Buf,
    t: Tensor,
    expected_elems: u64,
    label: &str,
) {
    let expected_bytes = expected_elems * size_of::<f32>() as u64;
    if t.dtype != c_int::from(b'f') || t.size != expected_bytes {
        let dtype_ch = u8::try_from(t.dtype).map(char::from).unwrap_or('?');
        die_msg(&format!(
            "unexpected FP32 tensor {label} (dtype {dtype_ch}, size {}, expected {expected_bytes})",
            t.size
        ));
    }
    let aligned = c_int::from(t.size >= ALIGN_READ_MIN_BYTES);
    // SAFETY: Caller supplies live `group` and stable target `dst`.
    unsafe {
        weight_group_add_tensor(group, dst, to_weight_tensor(t), aligned);
    }
}

/// Registers one FP32 1D convolution and optional bias into `group`.
#[allow(clippy::too_many_arguments)]
unsafe fn add_conv1d(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    conv: *mut AudioConv,
    c_in: c_int,
    c_out: c_int,
    k: c_int,
    stride: c_int,
    pad: c_int,
    dilation: c_int,
    has_bias: bool,
    is_transpose: bool,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `conv`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let d0 = if is_transpose { c_in } else { c_out };
        let d1 = if is_transpose { c_out } else { c_in };
        if w.dtype != c_int::from(b'f')
            || w.ndim != AUDIO_CONV_RANK
            || w.shape[0] != i64::from(d0)
            || w.shape[1] != i64::from(d1)
            || w.shape[2] != i64::from(k)
        {
            die_msg(&format!("unexpected audio conv weight shape for {prefix}"));
        }
        (*conv).c_in = c_in;
        (*conv).c_out = c_out;
        (*conv).k = k;
        (*conv).stride = stride;
        (*conv).pad = pad;
        (*conv).dilation = dilation;
        (*conv).has_bias = c_int::from(has_bias);
        weight_group_add_tensor(
            group,
            &raw mut (*conv).w,
            to_weight_tensor(w),
            c_int::from(w.size >= ALIGN_READ_MIN_BYTES),
        );
        if has_bias {
            let b = get_tensor(tensors, &format!("{prefix}.bias"));
            if b.dtype != c_int::from(b'f') || b.ndim != 1 || b.shape[0] != i64::from(c_out) {
                die_msg(&format!("unexpected audio conv bias shape for {prefix}"));
            }
            weight_group_add_tensor(group, &raw mut (*conv).b, to_weight_tensor(b), 0);
        }
    }
}

/// Registers one BigVGAN `Activation1d(SnakeBeta)` parameter set into `group`.
unsafe fn add_act1d(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    act: *mut AudioAct1d,
    channels: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `act`.
    unsafe {
        add_f32_tensor(
            group,
            &raw mut (*act).alpha,
            get_tensor(tensors, &format!("{prefix}.act.alpha")),
            channels as u64,
            prefix,
        );
        add_f32_tensor(
            group,
            &raw mut (*act).beta,
            get_tensor(tensors, &format!("{prefix}.act.beta")),
            channels as u64,
            prefix,
        );
        add_f32_tensor(
            group,
            &raw mut (*act).f_up,
            get_tensor(tensors, &format!("{prefix}.upsample.filter")),
            AUDIO_ACT_FILTER_K as u64,
            prefix,
        );
        add_f32_tensor(
            group,
            &raw mut (*act).f_down,
            get_tensor(tensors, &format!("{prefix}.downsample.lowpass.filter")),
            AUDIO_ACT_FILTER_K as u64,
            prefix,
        );
    }
}

/// Registers one FP32 affine LayerNorm weight and bias pair into `group`.
unsafe fn add_norm(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    norm: *mut AudioNorm,
    dim: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `norm`.
    unsafe {
        add_f32_tensor(
            group,
            &raw mut (*norm).w,
            get_tensor(tensors, &format!("{prefix}.weight")),
            dim as u64,
            prefix,
        );
        add_f32_tensor(
            group,
            &raw mut (*norm).b,
            get_tensor(tensors, &format!("{prefix}.bias")),
            dim as u64,
            prefix,
        );
    }
}

/// Registers one FP32 linear projection (weight and bias) into `group`.
unsafe fn add_linear(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    lin: *mut AudioLinear,
    n: c_int,
    k: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `lin`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        if w.dtype != c_int::from(b'f')
            || w.ndim != AUDIO_LIN_RANK
            || w.shape[0] != i64::from(n)
            || w.shape[1] != i64::from(k)
        {
            die_msg(&format!(
                "unexpected audio linear weight shape for {prefix}"
            ));
        }
        (*lin).n = n;
        (*lin).k = k;
        weight_group_add_tensor(
            group,
            &raw mut (*lin).w,
            to_weight_tensor(w),
            c_int::from(w.size >= ALIGN_READ_MIN_BYTES),
        );
        add_f32_tensor(
            group,
            &raw mut (*lin).b,
            get_tensor(tensors, &format!("{prefix}.bias")),
            n as u64,
            prefix,
        );
    }
}

/// Concatenates `q_bias`, `zero_k_bias`, and `v_bias` into one contiguous FP32 buffer.
unsafe extern "C" fn fill_qkv_bias(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` holds a copied `QkvBiasParam`; `(*buffer).ptr` holds `3 * part` bytes.
    unsafe {
        let p = *context.cast::<QkvBiasParam>();
        let dst = (*buffer).ptr;
        let part = (AUDIO_LATENT_DIM as usize) * size_of::<f32>();
        minimax_h3_read_tensor_bytes(p.q_bias, dst.cast::<c_void>(), part);
        minimax_h3_read_tensor_bytes(p.k_bias, dst.add(part).cast::<c_void>(), part);
        minimax_h3_read_tensor_bytes(p.v_bias, dst.add(2 * part).cast::<c_void>(), part);
    }
}

/// Encodes one FP32 1D convolution dispatch into `cmd`.
#[allow(clippy::too_many_arguments)]
unsafe fn enc_conv1d(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    conv: *const AudioConv,
    x: *const Buf,
    l_in: u32,
    res: *const Buf,
    y: *const Buf,
    l_out: u32,
    clamp_out: bool,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let c_out = (*conv).c_out as u32;
        let p = AudioConv1dParam {
            c_in: (*conv).c_in as u32,
            c_out,
            l_in,
            l_out,
            k: (*conv).k as u32,
            stride: (*conv).stride as u32,
            pad: (*conv).pad as u32,
            dilation: (*conv).dilation as u32,
            has_bias: (*conv).has_bias as u32,
            add_res: u32::from(!res.is_null()),
            res_crop: 0,
            clamp_out: u32::from(clamp_out),
        };
        let bias_buf = if (*conv).has_bias != 0 {
            &raw const (*conv).b
        } else {
            x
        };
        let res_buf = if res.is_null() { x } else { res };
        gpu_select_kernel(cmd, (*vae).k_conv1d);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*conv).w, 0);
        gpu_bind_buffer(cmd, 2, bias_buf, 0);
        gpu_bind_buffer(cmd, 3, res_buf, 0);
        gpu_bind_buffer(cmd, 4, y, 0);
        gpu_copy_bytes(
            cmd,
            5,
            (&raw const p).cast::<c_void>(),
            size_of::<AudioConv1dParam>(),
        );
        gpu_run_kernel(
            cmd,
            l_out.div_ceil(SIMD_W),
            c_out.div_ceil(CONV_TILE_CO),
            1,
            CONV_THREADS,
            1,
            1,
        );
    }
}

/// Encodes one BigVGAN transposed 1D convolution dispatch into `cmd`.
unsafe fn enc_conv_t1d(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    conv: *const AudioConv,
    x: *const Buf,
    l_in: u32,
    y: *const Buf,
    l_out: u32,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let c_out = (*conv).c_out as u32;
        let stride = (*conv).stride as u32;
        let p = AudioConvT1dParam {
            c_in: (*conv).c_in as u32,
            c_out,
            l_in,
            l_out,
            k: (*conv).k as u32,
            stride,
            pad: (*conv).pad as u32,
        };
        let t_slots = l_out.div_ceil(stride);
        gpu_select_kernel(cmd, (*vae).k_conv_t1d);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*conv).w, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*conv).b, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<AudioConvT1dParam>(),
        );
        gpu_run_kernel(
            cmd,
            t_slots.div_ceil(SIMD_W),
            c_out.div_ceil(CONV_TILE_CO),
            stride,
            CONV_THREADS,
            1,
            1,
        );
    }
}

/// Encodes one BigVGAN anti-aliased `Activation1d(SnakeBeta)` dispatch into `cmd`.
unsafe fn enc_act1d(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    act: *const AudioAct1d,
    x: *const Buf,
    y: *const Buf,
    channels: u32,
    length: u32,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let p = AudioChLenParam { channels, length };
        gpu_select_kernel(cmd, (*vae).k_act1d);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*act).alpha, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*act).beta, 0);
        gpu_bind_buffer(cmd, 3, &raw const (*act).f_up, 0);
        gpu_bind_buffer(cmd, 4, &raw const (*act).f_down, 0);
        gpu_bind_buffer(cmd, 5, y, 0);
        gpu_copy_bytes(
            cmd,
            6,
            (&raw const p).cast::<c_void>(),
            size_of::<AudioChLenParam>(),
        );
        gpu_run_kernel(
            cmd,
            length.div_ceil(ACT_TILE_T),
            channels,
            1,
            ACT_TILE_T,
            1,
            1,
        );
    }
}

/// Encodes one DAC encoder `Snake1d` dispatch into `cmd`.
unsafe fn enc_snake1d(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    alpha: *const Buf,
    x: *const Buf,
    y: *const Buf,
    channels: u32,
    length: u32,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let p = AudioChLenParam { channels, length };
        gpu_select_kernel(cmd, (*vae).k_snake1d);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, alpha, 0);
        gpu_bind_buffer(cmd, 2, y, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const p).cast::<c_void>(),
            size_of::<AudioChLenParam>(),
        );
        gpu_run_kernel(
            cmd,
            length.div_ceil(ELEM_THREADS),
            channels,
            1,
            ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Encodes one per-channel affine normalization or denormalization dispatch into `cmd`.
#[allow(clippy::too_many_arguments)]
unsafe fn enc_affine_ch(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    mean: *const Buf,
    std: *const Buf,
    y: *const Buf,
    channels: u32,
    length: u32,
    invert: u32,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let p = AudioAffineParam {
            channels,
            length,
            invert,
        };
        gpu_select_kernel(cmd, (*vae).k_affine);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, mean, 0);
        gpu_bind_buffer(cmd, 2, std, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<AudioAffineParam>(),
        );
        gpu_run_kernel(
            cmd,
            length.div_ceil(ELEM_THREADS),
            channels,
            1,
            ELEM_THREADS,
            1,
            1,
        );
    }
}

/// Encodes one FP32 affine LayerNorm dispatch into `cmd`.
unsafe fn enc_layernorm(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    norm: *const AudioNorm,
    x: *const Buf,
    y: *const Buf,
    rows: u32,
    dim: u32,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let p = LayerNormParam {
            n: dim,
            eps: AUDIO_NORM_EPS,
        };
        let nt = if dim >= NORM_THREADS_WIDE {
            NORM_THREADS_WIDE
        } else {
            NORM_THREADS_NARROW
        };
        gpu_select_kernel(cmd, (*vae).k_layernorm);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*norm).w, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*norm).b, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<LayerNormParam>(),
        );
        gpu_run_kernel(cmd, rows, 1, 1, nt, 1, 1);
    }
}

/// Encodes one FP32 row-major linear projection dispatch into `cmd`.
unsafe fn enc_linear(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    lin: *const AudioLinear,
    x: *const Buf,
    res: *const Buf,
    y: *const Buf,
    rows: u32,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let n = (*lin).n as u32;
        let p = AudioLinearParam {
            m: rows,
            n,
            k: (*lin).k as u32,
            has_bias: 1,
            add_res: u32::from(!res.is_null()),
        };
        let res_buf = if res.is_null() { x } else { res };
        gpu_select_kernel(cmd, (*vae).k_linear);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*lin).w, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*lin).b, 0);
        gpu_bind_buffer(cmd, 3, res_buf, 0);
        gpu_bind_buffer(cmd, 4, y, 0);
        gpu_copy_bytes(
            cmd,
            5,
            (&raw const p).cast::<c_void>(),
            size_of::<AudioLinearParam>(),
        );
        gpu_run_kernel(
            cmd,
            n.div_ceil(LIN_TILE_N),
            rows.div_ceil(LIN_TILE_M),
            1,
            LIN_THREADS,
            1,
            1,
        );
    }
}

/// Registers all BigVGAN decoder weights into `vae.dec_weights`.
unsafe fn register_decoder_weights(vae: *mut MinimaxH3AudioVae) {
    // SAFETY: Caller provides a newly allocated `MinimaxH3AudioVae` with open `tensors`.
    unsafe {
        let group = (*vae).dec_weights;
        let tensors = (*vae).tensors;
        add_f32_tensor(
            group,
            &raw mut (*vae).dec_mean,
            get_tensor(tensors, "latents_mean"),
            MINIMAX_H3_AUDIO_LATENT_CHANNELS as u64,
            "latents_mean",
        );
        add_f32_tensor(
            group,
            &raw mut (*vae).dec_std,
            get_tensor(tensors, "latents_std"),
            MINIMAX_H3_AUDIO_LATENT_CHANNELS as u64,
            "latents_std",
        );
        add_conv1d(
            group,
            tensors,
            &raw mut (*vae).dec_in_proj,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            AUDIO_LATENT_DIM,
            AUDIO_CONV_K1,
            1,
            0,
            1,
            true,
            false,
            "dec_in_proj",
        );
        add_conv1d(
            group,
            tensors,
            &raw mut (*vae).conv_pre,
            AUDIO_LATENT_DIM,
            AUDIO_DEC_INIT_CH,
            AUDIO_CONV_PRE_K,
            1,
            AUDIO_CONV_PRE_PAD,
            1,
            true,
            false,
            "decoder.conv_pre",
        );

        for i in 0..AUDIO_UP_STAGES {
            let c_in = AUDIO_DEC_INIT_CH >> i;
            let c_out = AUDIO_DEC_INIT_CH >> (i + 1);
            let up = (&raw mut (*vae).ups).cast::<AudioConv>().add(i);
            add_conv1d(
                group,
                tensors,
                up,
                c_in,
                c_out,
                UP_KERNELS[i],
                UP_RATES[i],
                UP_PADS[i],
                1,
                true,
                true,
                &format!("decoder.ups.{i}.0"),
            );
            for (j, &rk) in RES_KERNELS.iter().enumerate() {
                let r = i * AUDIO_RES_KERNELS + j;
                let blk = (&raw mut (*vae).resblocks).cast::<AudioAmpBlock>().add(r);
                for (d, &dil) in RES_DILATIONS.iter().enumerate() {
                    let pad1 = (rk * dil - dil) / 2;
                    let pad2 = (rk - 1) / 2;
                    let c1 = (&raw mut (*blk).convs1).cast::<AudioConv>().add(d);
                    let c2 = (&raw mut (*blk).convs2).cast::<AudioConv>().add(d);
                    add_conv1d(
                        group,
                        tensors,
                        c1,
                        c_out,
                        c_out,
                        rk,
                        1,
                        pad1,
                        dil,
                        true,
                        false,
                        &format!("decoder.resblocks.{r}.convs1.{d}"),
                    );
                    add_conv1d(
                        group,
                        tensors,
                        c2,
                        c_out,
                        c_out,
                        rk,
                        1,
                        pad2,
                        1,
                        true,
                        false,
                        &format!("decoder.resblocks.{r}.convs2.{d}"),
                    );
                }
                for a in 0..AUDIO_RES_ACTS {
                    let act = (&raw mut (*blk).acts).cast::<AudioAct1d>().add(a);
                    add_act1d(
                        group,
                        tensors,
                        act,
                        c_out,
                        &format!("decoder.resblocks.{r}.activations.{a}"),
                    );
                }
            }
        }
        let final_ch = AUDIO_DEC_INIT_CH >> AUDIO_UP_STAGES;
        add_act1d(
            group,
            tensors,
            &raw mut (*vae).act_post,
            final_ch,
            "decoder.activation_post",
        );
        add_conv1d(
            group,
            tensors,
            &raw mut (*vae).conv_post,
            final_ch,
            1,
            AUDIO_CONV_POST_K,
            1,
            AUDIO_CONV_POST_PAD,
            1,
            false,
            false,
            "decoder.conv_post",
        );
    }
}

/// Registers all DAC encoder and attention-projection weights into `vae.enc_weights`.
unsafe fn register_encoder_weights(vae: *mut MinimaxH3AudioVae) {
    // SAFETY: Caller provides a newly allocated `MinimaxH3AudioVae` with open `tensors`.
    unsafe {
        let group = (*vae).enc_weights;
        let tensors = (*vae).tensors;
        add_f32_tensor(
            group,
            &raw mut (*vae).enc_mean,
            get_tensor(tensors, "latents_mean"),
            MINIMAX_H3_AUDIO_LATENT_CHANNELS as u64,
            "latents_mean",
        );
        add_f32_tensor(
            group,
            &raw mut (*vae).enc_std,
            get_tensor(tensors, "latents_std"),
            MINIMAX_H3_AUDIO_LATENT_CHANNELS as u64,
            "latents_std",
        );
        add_conv1d(
            group,
            tensors,
            &raw mut (*vae).enc_in,
            1,
            AUDIO_ENC_INIT_CH,
            AUDIO_ENC_IN_K,
            1,
            AUDIO_ENC_IN_PAD,
            1,
            true,
            false,
            "encoder.block.0",
        );

        let mut ch = AUDIO_ENC_INIT_CH;
        for (s, &stride) in ENC_RATES.iter().enumerate() {
            let next_ch = ch * AUDIO_ENC_CH_MULT;
            let blk_idx = s + 1;
            let st = (&raw mut (*vae).enc_stages).cast::<AudioEncStage>().add(s);
            for (u, &dil) in ENC_DILATIONS.iter().enumerate() {
                let pad = ((AUDIO_ENC_RES_K - 1) * dil) / 2;
                let ru = (&raw mut (*st).units).cast::<AudioEncResUnit>().add(u);
                let a1_name = format!("encoder.block.{blk_idx}.block.{u}.block.0.alpha");
                add_f32_tensor(
                    group,
                    &raw mut (*ru).alpha1,
                    get_tensor(tensors, &a1_name),
                    ch as u64,
                    &a1_name,
                );
                add_conv1d(
                    group,
                    tensors,
                    &raw mut (*ru).conv1,
                    ch,
                    ch,
                    AUDIO_ENC_RES_K,
                    1,
                    pad,
                    dil,
                    true,
                    false,
                    &format!("encoder.block.{blk_idx}.block.{u}.block.1"),
                );
                let a2_name = format!("encoder.block.{blk_idx}.block.{u}.block.2.alpha");
                add_f32_tensor(
                    group,
                    &raw mut (*ru).alpha2,
                    get_tensor(tensors, &a2_name),
                    ch as u64,
                    &a2_name,
                );
                add_conv1d(
                    group,
                    tensors,
                    &raw mut (*ru).conv2,
                    ch,
                    ch,
                    AUDIO_CONV_K1,
                    1,
                    0,
                    1,
                    true,
                    false,
                    &format!("encoder.block.{blk_idx}.block.{u}.block.3"),
                );
            }
            let alpha_name = format!("encoder.block.{blk_idx}.block.3.alpha");
            add_f32_tensor(
                group,
                &raw mut (*st).alpha,
                get_tensor(tensors, &alpha_name),
                ch as u64,
                &alpha_name,
            );
            add_conv1d(
                group,
                tensors,
                &raw mut (*st).down,
                ch,
                next_ch,
                2 * stride,
                stride,
                (stride + 1) / 2,
                1,
                true,
                false,
                &format!("encoder.block.{blk_idx}.block.4"),
            );
            ch = next_ch;
        }
        add_f32_tensor(
            group,
            &raw mut (*vae).enc_out_alpha,
            get_tensor(tensors, "encoder.block.6.alpha"),
            ch as u64,
            "encoder.block.6.alpha",
        );
        add_conv1d(
            group,
            tensors,
            &raw mut (*vae).enc_out,
            ch,
            AUDIO_LATENT_DIM,
            AUDIO_ENC_OUT_K,
            1,
            AUDIO_ENC_OUT_PAD,
            1,
            true,
            false,
            "encoder.block.7",
        );

        add_norm(
            group,
            tensors,
            &raw mut (*vae).norm1,
            AUDIO_LATENT_DIM,
            "pre_block.norm1",
        );
        add_norm(
            group,
            tensors,
            &raw mut (*vae).norm2,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            "pre_block.norm2",
        );
        add_norm(
            group,
            tensors,
            &raw mut (*vae).norm3,
            AUDIO_LATENT_DIM,
            "pre_block.norm3",
        );
        add_norm(
            group,
            tensors,
            &raw mut (*vae).mlp_norm,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            "pre_block.mlp.norm",
        );

        let qkv_w = get_tensor(tensors, "pre_block.attn.qkv.weight");
        if qkv_w.dtype != c_int::from(b'f')
            || qkv_w.ndim != AUDIO_LIN_RANK
            || qkv_w.shape[0] != i64::from(AUDIO_QKV_WIDTH)
            || qkv_w.shape[1] != i64::from(AUDIO_LATENT_DIM)
        {
            die_msg("unexpected pre_block.attn.qkv.weight shape");
        }
        (*vae).attn_qkv.n = AUDIO_QKV_WIDTH;
        (*vae).attn_qkv.k = AUDIO_LATENT_DIM;
        weight_group_add_tensor(
            group,
            &raw mut (*vae).attn_qkv.w,
            to_weight_tensor(qkv_w),
            1,
        );

        let qbp = QkvBiasParam {
            q_bias: get_tensor(tensors, "pre_block.attn.q_bias"),
            k_bias: get_tensor(tensors, "pre_block.attn.zero_k_bias"),
            v_bias: get_tensor(tensors, "pre_block.attn.v_bias"),
        };
        let expected_bias_bytes = (AUDIO_LATENT_DIM as u64) * size_of::<f32>() as u64;
        if qbp.q_bias.size != expected_bias_bytes
            || qbp.k_bias.size != expected_bias_bytes
            || qbp.v_bias.size != expected_bias_bytes
        {
            die_msg("unexpected pre_block.attn QKV bias size");
        }
        weight_group_add_generated(
            group,
            &raw mut (*vae).attn_qkv.b,
            (AUDIO_QKV_WIDTH as usize) * size_of::<f32>(),
            fill_qkv_bias,
            (&raw const qbp).cast::<c_void>(),
            size_of::<QkvBiasParam>(),
        );

        add_linear(
            group,
            tensors,
            &raw mut (*vae).attn_proj,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            "pre_block.attn.proj",
        );
        add_linear(
            group,
            tensors,
            &raw mut (*vae).skip_proj,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            AUDIO_LATENT_DIM,
            "pre_block.proj",
        );
        add_linear(
            group,
            tensors,
            &raw mut (*vae).mlp_w0,
            AUDIO_ATTN_MLP_HIDDEN,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            "pre_block.mlp.w0",
        );
        add_linear(
            group,
            tensors,
            &raw mut (*vae).mlp_w1,
            AUDIO_ATTN_MLP_HIDDEN,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            "pre_block.mlp.w1",
        );
        add_linear(
            group,
            tensors,
            &raw mut (*vae).mlp_w2,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            AUDIO_ATTN_MLP_HIDDEN,
            "pre_block.mlp.w2",
        );
        add_conv1d(
            group,
            tensors,
            &raw mut (*vae).mean_proj,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            MINIMAX_H3_AUDIO_LATENT_CHANNELS,
            AUDIO_CONV_K1,
            1,
            0,
            1,
            true,
            false,
            "mean_proj",
        );
    }
}

/// Opens the FP32 audio VAE safetensors file at `weights_path` and registers
/// decoder and encoder weight groups in `account` without loading GPU buffers.
///
/// # Safety
/// `gpu` and `account` must point to live objects outliving the returned handle,
/// and `weights_path` must be a valid NUL-terminated filesystem path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    weights_path: *const c_char,
) -> *mut MinimaxH3AudioVae {
    let vae = c_alloc_zeroed(size_of::<MinimaxH3AudioVae>()).cast::<MinimaxH3AudioVae>();
    // SAFETY: `vae` occupies a stable zeroed heap block for intrusive slot and buffer targets.
    unsafe {
        (*vae).gpu = gpu;
        memory_slot_init(
            &raw mut (*vae).workspace_slot,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"minimax-h3-audio-vae-workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        (*vae).workspace_slot.automatic = 1;
        (*vae).tensors = tensor_index_open_file(weights_path);
        (*vae).dec_weights =
            weight_group_new(gpu, account, c"minimax-h3-audio-vae-decoder".as_ptr());
        (*vae).enc_weights =
            weight_group_new(gpu, account, c"minimax-h3-audio-vae-encoder".as_ptr());

        (*vae).k_conv1d = gpu_find_kernel(gpu, c"minimax_h3_audio_conv1d".as_ptr());
        (*vae).k_conv_t1d = gpu_find_kernel(gpu, c"minimax_h3_audio_conv_transpose1d".as_ptr());
        (*vae).k_snake1d = gpu_find_kernel(gpu, c"minimax_h3_audio_snake1d".as_ptr());
        (*vae).k_act1d = gpu_find_kernel(gpu, c"minimax_h3_audio_act1d_snakebeta".as_ptr());
        (*vae).k_avg3 = gpu_find_kernel(gpu, c"minimax_h3_audio_avg3".as_ptr());
        (*vae).k_affine = gpu_find_kernel(gpu, c"minimax_h3_audio_affine_ch".as_ptr());
        (*vae).k_transpose = gpu_find_kernel(gpu, c"minimax_h3_audio_transpose".as_ptr());
        (*vae).k_linear = gpu_find_kernel(gpu, c"minimax_h3_audio_linear_f32".as_ptr());
        (*vae).k_geglu = gpu_find_kernel(gpu, c"minimax_h3_audio_geglu_tanh".as_ptr());
        (*vae).k_causal_attn = gpu_find_kernel(gpu, c"minimax_h3_audio_causal_attn_pool".as_ptr());
        (*vae).k_layernorm = gpu_find_kernel(gpu, c"minimax_h3_layernorm".as_ptr());

        register_decoder_weights(vae);
        register_encoder_weights(vae);
    }
    vae
}

/// Frees the audio VAE handle, its weight groups, its workspace slot, and its safetensors file.
///
/// # Safety
/// `vae` must be null or a pointer returned by [`minimax_h3_audio_vae_open`] with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_close(vae: *mut MinimaxH3AudioVae) {
    if vae.is_null() {
        return;
    }
    // SAFETY: Reclaims owned weight groups, slot, tensor index, and heap block once.
    unsafe {
        weight_group_free((*vae).enc_weights);
        weight_group_free((*vae).dec_weights);
        memory_slot_remove(&raw mut (*vae).workspace_slot);
        tensor_index_close((*vae).tensors);
        libc::free(vae.cast::<c_void>());
    }
}

/// Returns the audio decoder's weight group.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_weights(
    vae: *mut MinimaxH3AudioVae,
) -> *mut WeightGroup {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).dec_weights }
}

/// Returns the GPU bytes required to keep the audio decoder weights resident.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_required_bytes(vae: *const MinimaxH3AudioVae) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_required_bytes((*vae).dec_weights) }
}

/// Returns the GPU bytes currently resident for the audio decoder weights.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_resident_bytes(vae: *const MinimaxH3AudioVae) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_resident_bytes((*vae).dec_weights) }
}

/// Loads the audio decoder weights into GPU memory if not already resident.
/// Returns `1` on success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_load(vae: *mut MinimaxH3AudioVae) -> c_int {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_load((*vae).dec_weights) }
}

/// Returns the audio encoder's weight group.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_encoder_weights(
    vae: *mut MinimaxH3AudioVae,
) -> *mut WeightGroup {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).enc_weights }
}

/// Returns the GPU bytes required to keep the audio encoder weights resident.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_encoder_required_bytes(
    vae: *const MinimaxH3AudioVae,
) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_required_bytes((*vae).enc_weights) }
}

/// Returns the GPU bytes currently resident for the audio encoder weights.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_encoder_resident_bytes(
    vae: *const MinimaxH3AudioVae,
) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_resident_bytes((*vae).enc_weights) }
}

/// Loads the audio encoder weights into GPU memory if not already resident.
/// Returns `1` on success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3AudioVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_load_encoder(vae: *mut MinimaxH3AudioVae) -> c_int {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_load((*vae).enc_weights) }
}

/// Returns the number of latent frames produced for `samples` PCM frames per channel
/// (`ceil(samples / 800)`), or `0` when `samples <= 0`.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_audio_vae_encoded_frames(samples: c_int) -> c_int {
    if samples <= 0 {
        return 0;
    }
    (samples as u32).div_ceil(MINIMAX_H3_AUDIO_HOP_LENGTH as u32) as c_int
}

/// Returns the GPU workspace bytes needed to decode `audio_t` latent frames.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_audio_vae_decode_workspace_bytes(audio_t: c_int) -> u64 {
    if audio_t <= 0 {
        return 0;
    }
    let raw = (audio_t as u64) * DEC_MAX_ELEMS_PER_FRAME * size_of::<f32>() as u64;
    // SAFETY: Pure page-rounding helper.
    let one = unsafe { gpu_round_up_to_pages(raw as usize) as u64 };
    one * DEC_WORK_BUFS as u64
}

/// Returns the GPU workspace bytes needed to encode `samples` PCM frames per channel.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_audio_vae_encode_workspace_bytes(samples: c_int) -> u64 {
    let audio_t = minimax_h3_audio_vae_encoded_frames(samples);
    if audio_t <= 0 {
        return 0;
    }
    let raw_main = (audio_t as u64) * ENC_MAX_ELEMS_PER_FRAME * size_of::<f32>() as u64;
    let raw_small = (audio_t as u64) * (AUDIO_ATTN_MLP_HIDDEN as u64) * size_of::<f32>() as u64;
    // SAFETY: Pure page-rounding helper.
    let (one, small_one) = unsafe {
        (
            gpu_round_up_to_pages(raw_main as usize) as u64,
            gpu_round_up_to_pages(raw_small as usize) as u64,
        )
    };
    one * ENC_WORK_BUFS as u64 + small_one * ENC_SMALL_BUFS as u64
}

/// Frees all GPU buffers in `bufs` in reverse order.
unsafe fn free_bufs(bufs: &mut [Buf]) {
    // SAFETY: Each slot is freed once and cleared by `gpu_free`.
    unsafe {
        for buf in bufs.iter_mut().rev() {
            gpu_free(ptr::from_mut(buf));
        }
    }
}

/// Allocates `bufs.len()` GPU buffers of `bytes` each, freeing partial allocations on failure.
unsafe fn alloc_bufs(vae: *mut MinimaxH3AudioVae, bufs: &mut [Buf], bytes: usize) -> bool {
    // SAFETY: Caller supplies a live `vae`; raw slot projection avoids borrowing `*vae`.
    unsafe {
        let gpu = (*vae).gpu;
        let slot = &raw mut (*vae).workspace_slot;
        for i in 0..bufs.len() {
            bufs[i] = gpu_try_alloc_required(gpu, slot, bytes);
            if bufs[i].ptr.is_null() {
                free_bufs(&mut bufs[..i]);
                return false;
            }
        }
        true
    }
}

/// Encodes one BigVGAN `AMPBlock1` on input `x` into `out`, using `t0` and `t1` as scratch.
#[allow(clippy::too_many_arguments)]
unsafe fn enc_amp_block(
    vae: *const MinimaxH3AudioVae,
    cmd: *mut GpuCommandBuffer,
    blk: *const AudioAmpBlock,
    x: *const Buf,
    t0: *const Buf,
    t1: *const Buf,
    out: *const Buf,
    channels: u32,
    length: u32,
) {
    // SAFETY: Caller supplies an active command buffer and valid Metal buffers.
    unsafe {
        let acts = (&raw const (*blk).acts).cast::<AudioAct1d>();
        let convs1 = (&raw const (*blk).convs1).cast::<AudioConv>();
        let convs2 = (&raw const (*blk).convs2).cast::<AudioConv>();

        // d = 0: x -> out (leaves x intact for sibling branches).
        enc_act1d(vae, cmd, acts, x, t0, channels, length);
        enc_conv1d(vae, cmd, convs1, t0, length, ptr::null(), t1, length, false);
        enc_act1d(vae, cmd, acts.add(1), t1, t0, channels, length);
        enc_conv1d(vae, cmd, convs2, t0, length, x, out, length, false);

        // d = 1: out -> t1.
        enc_act1d(vae, cmd, acts.add(2), out, t0, channels, length);
        enc_conv1d(
            vae,
            cmd,
            convs1.add(1),
            t0,
            length,
            ptr::null(),
            t1,
            length,
            false,
        );
        enc_act1d(vae, cmd, acts.add(3), t1, t0, channels, length);
        enc_conv1d(vae, cmd, convs2.add(1), t0, length, out, t1, length, false);

        // d = 2: t1 -> out.
        enc_act1d(vae, cmd, acts.add(4), t1, t0, channels, length);
        enc_conv1d(
            vae,
            cmd,
            convs1.add(2),
            t0,
            length,
            ptr::null(),
            out,
            length,
            false,
        );
        enc_act1d(vae, cmd, acts.add(5), out, t0, channels, length);
        enc_conv1d(vae, cmd, convs2.add(2), t0, length, t1, out, length, false);
    }
}

/// Decodes normalized audio latents `[32, 2, audio_t]` into planar stereo FP32
/// PCM `[2, audio_t * 800]` in `[-1, 1]` written to `out_pcm`.
/// Returns `1` on success or `0` on load, workspace, argument, or stop failure.
///
/// # Safety
/// When non-null and `audio_t > 0`, `vae` must be live, `latents` must hold
/// `32 * 2 * audio_t` readable `f32` values, `out_pcm` must hold
/// `2 * audio_t * 800` writable `f32` values, and `hooks` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_decode(
    vae: *mut MinimaxH3AudioVae,
    latents: *const f32,
    audio_t: c_int,
    out_pcm: *mut f32,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if vae.is_null() || latents.is_null() || out_pcm.is_null() || audio_t <= 0 {
        return 0;
    }
    // SAFETY: Caller supplies valid non-null buffers and nullable `hooks`.
    unsafe {
        if minimax_h3_audio_vae_load(vae) == 0 {
            return 0;
        }
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }

        let audio_t_u = audio_t as usize;
        let buf_bytes = audio_t_u * (DEC_MAX_ELEMS_PER_FRAME as usize) * size_of::<f32>();
        let mut ws = [Buf::default(); DEC_WORK_BUFS];
        if !alloc_bufs(vae, &mut ws, buf_bytes) {
            return 0;
        }

        // Workspace roles: ws[0] = x, ws[1] = t0, ws[2] = t1, ws[3..6] = b0..b2.
        let mut ok = true;
        let out_samples = audio_t_u * (MINIMAX_H3_AUDIO_HOP_LENGTH as usize);
        let stereo_ch = MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize;
        let lat_ch = MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize;
        let gpu = (*vae).gpu;

        for ch in 0..stereo_ch {
            if minimax_h3_should_stop(hooks) != 0 {
                ok = false;
                break;
            }
            // Extract mono latent `[32, audio_t]` from stereo `[32, 2, audio_t]`.
            let z_dst = ws[1].ptr.cast::<f32>();
            for c in 0..lat_ch {
                let src = latents.add((c * stereo_ch + ch) * audio_t_u);
                ptr::copy_nonoverlapping(src, z_dst.add(c * audio_t_u), audio_t_u);
            }

            let mut len = audio_t as u32;
            let mut cmd = gpu_begin(gpu);
            enc_affine_ch(
                vae,
                &raw mut cmd,
                &raw const ws[1],
                &raw const (*vae).dec_mean,
                &raw const (*vae).dec_std,
                &raw const ws[0],
                MINIMAX_H3_AUDIO_LATENT_CHANNELS as u32,
                len,
                0,
            );
            enc_conv1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).dec_in_proj,
                &raw const ws[0],
                len,
                ptr::null(),
                &raw const ws[1],
                len,
                false,
            );
            enc_conv1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).conv_pre,
                &raw const ws[1],
                len,
                ptr::null(),
                &raw const ws[0],
                len,
                false,
            );
            let mut cb = cmd.number;
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait_hooks(gpu, cb, hooks);

            for (stage, &up_rate) in UP_RATES.iter().enumerate() {
                if minimax_h3_should_stop(hooks) != 0 {
                    ok = false;
                    break;
                }
                let next_len = len * (up_rate as u32);
                let stage_ch = (AUDIO_DEC_INIT_CH >> (stage + 1)) as u32;
                let total_elems = stage_ch * next_len;
                let up = (&raw const (*vae).ups).cast::<AudioConv>().add(stage);

                cmd = gpu_begin(gpu);
                enc_conv_t1d(
                    vae,
                    &raw mut cmd,
                    up,
                    &raw const ws[0],
                    len,
                    &raw const ws[1],
                    next_len,
                );
                cb = cmd.number;
                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
                // Swap ws[0] and ws[1] so ws[0] holds the upsampled input.
                ws.swap(0, 1);
                len = next_len;

                for j in 0..AUDIO_RES_KERNELS {
                    if minimax_h3_should_stop(hooks) != 0 {
                        ok = false;
                        break;
                    }
                    let r = stage * AUDIO_RES_KERNELS + j;
                    let blk = (&raw const (*vae).resblocks).cast::<AudioAmpBlock>().add(r);
                    cmd = gpu_begin(gpu);
                    enc_amp_block(
                        vae,
                        &raw mut cmd,
                        blk,
                        &raw const ws[0],
                        &raw const ws[1],
                        &raw const ws[2],
                        &raw const ws[3 + j],
                        stage_ch,
                        len,
                    );
                    cb = cmd.number;
                    gpu_commit(&raw mut cmd);
                    minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
                }
                if !ok {
                    break;
                }

                cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, (*vae).k_avg3);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const ws[3], 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const ws[4], 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const ws[5], 0);
                gpu_bind_buffer(&raw mut cmd, 3, &raw const ws[0], 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const total_elems).cast::<c_void>(),
                    size_of::<u32>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    total_elems.div_ceil(ELEM_THREADS),
                    1,
                    1,
                    ELEM_THREADS,
                    1,
                    1,
                );
                cb = cmd.number;
                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
            }
            if !ok {
                break;
            }

            let final_ch = (AUDIO_DEC_INIT_CH >> AUDIO_UP_STAGES) as u32;
            cmd = gpu_begin(gpu);
            enc_act1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).act_post,
                &raw const ws[0],
                &raw const ws[1],
                final_ch,
                len,
            );
            enc_conv1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).conv_post,
                &raw const ws[1],
                len,
                ptr::null(),
                &raw const ws[0],
                len,
                true,
            );
            cb = cmd.number;
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait_hooks(gpu, cb, hooks);

            ptr::copy_nonoverlapping(
                ws[0].ptr.cast::<f32>(),
                out_pcm.add(ch * out_samples),
                out_samples,
            );
        }

        free_bufs(&mut ws);
        c_int::from(ok)
    }
}

/// Encodes planar stereo FP32 PCM `[2, samples]` at 32 kHz (zero-padded to a
/// multiple of 800 samples) into normalized latents `[32, 2, audio_t]` written to
/// `out_latents`, where `audio_t = ceil(samples / 800)`.
/// Returns `1` on success or `0` on load, workspace, argument, or stop failure.
///
/// # Safety
/// When non-null and `samples > 0`, `vae` must be live, `pcm` must hold
/// `2 * samples` readable `f32` values, `out_latents` must hold
/// `32 * 2 * ceil(samples / 800)` writable `f32` values, and `hooks` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_audio_vae_encode(
    vae: *mut MinimaxH3AudioVae,
    pcm: *const f32,
    samples: c_int,
    out_latents: *mut f32,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if vae.is_null() || pcm.is_null() || out_latents.is_null() || samples <= 0 {
        return 0;
    }
    // SAFETY: Caller supplies valid non-null buffers and nullable `hooks`.
    unsafe {
        if minimax_h3_audio_vae_load_encoder(vae) == 0 {
            return 0;
        }
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }

        let audio_t = minimax_h3_audio_vae_encoded_frames(samples);
        let audio_t_u = audio_t as usize;
        let samples_u = samples as usize;
        let padded_len = (audio_t as u32) * (MINIMAX_H3_AUDIO_HOP_LENGTH as u32);
        let buf_bytes = audio_t_u * (ENC_MAX_ELEMS_PER_FRAME as usize) * size_of::<f32>();
        let mut ws = [Buf::default(); ENC_WORK_BUFS];
        if !alloc_bufs(vae, &mut ws, buf_bytes) {
            return 0;
        }

        // Small attention-projection scratch buffers allocated alongside ws[0..3].
        let mut small = [Buf::default(); ENC_SMALL_BUFS];
        let small_bytes = audio_t_u * (AUDIO_ATTN_MLP_HIDDEN as usize) * size_of::<f32>();
        if !alloc_bufs(vae, &mut small, small_bytes) {
            free_bufs(&mut ws);
            return 0;
        }

        let mut ok = true;
        let stereo_ch = MINIMAX_H3_AUDIO_STEREO_CHANNELS as usize;
        let lat_ch = MINIMAX_H3_AUDIO_LATENT_CHANNELS as usize;
        let gpu = (*vae).gpu;

        for ch in 0..stereo_ch {
            if minimax_h3_should_stop(hooks) != 0 {
                ok = false;
                break;
            }
            let in_dst = ws[1].ptr.cast::<f32>();
            ptr::copy_nonoverlapping(pcm.add(ch * samples_u), in_dst, samples_u);
            let padded_u = padded_len as usize;
            if padded_u > samples_u {
                ptr::write_bytes(in_dst.add(samples_u), 0, padded_u - samples_u);
            }

            let mut len = padded_len;
            let mut cmd = gpu_begin(gpu);
            enc_conv1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).enc_in,
                &raw const ws[1],
                len,
                ptr::null(),
                &raw const ws[0],
                len,
                false,
            );
            let mut cb = cmd.number;
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait_hooks(gpu, cb, hooks);

            let mut c_cur = AUDIO_ENC_INIT_CH as u32;
            for (s, &rate) in ENC_RATES.iter().enumerate() {
                if minimax_h3_should_stop(hooks) != 0 {
                    ok = false;
                    break;
                }
                let st = (&raw const (*vae).enc_stages)
                    .cast::<AudioEncStage>()
                    .add(s);
                for u in 0..AUDIO_ENC_RES_UNITS {
                    let ru = (&raw const (*st).units).cast::<AudioEncResUnit>().add(u);
                    cmd = gpu_begin(gpu);
                    enc_snake1d(
                        vae,
                        &raw mut cmd,
                        &raw const (*ru).alpha1,
                        &raw const ws[0],
                        &raw const ws[1],
                        c_cur,
                        len,
                    );
                    enc_conv1d(
                        vae,
                        &raw mut cmd,
                        &raw const (*ru).conv1,
                        &raw const ws[1],
                        len,
                        ptr::null(),
                        &raw const ws[2],
                        len,
                        false,
                    );
                    enc_snake1d(
                        vae,
                        &raw mut cmd,
                        &raw const (*ru).alpha2,
                        &raw const ws[2],
                        &raw const ws[1],
                        c_cur,
                        len,
                    );
                    enc_conv1d(
                        vae,
                        &raw mut cmd,
                        &raw const (*ru).conv2,
                        &raw const ws[1],
                        len,
                        &raw const ws[0],
                        &raw const ws[2],
                        len,
                        false,
                    );
                    cb = cmd.number;
                    gpu_commit(&raw mut cmd);
                    minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
                    ws.swap(0, 2);
                }
                let next_len = len / (rate as u32);
                cmd = gpu_begin(gpu);
                enc_snake1d(
                    vae,
                    &raw mut cmd,
                    &raw const (*st).alpha,
                    &raw const ws[0],
                    &raw const ws[1],
                    c_cur,
                    len,
                );
                enc_conv1d(
                    vae,
                    &raw mut cmd,
                    &raw const (*st).down,
                    &raw const ws[1],
                    len,
                    ptr::null(),
                    &raw const ws[0],
                    next_len,
                    false,
                );
                cb = cmd.number;
                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
                c_cur *= AUDIO_ENC_CH_MULT as u32;
                len = next_len;
            }
            if !ok {
                break;
            }

            // Final DAC Snake1d + conv, then transpose `[2048, T]` -> `[T, 2048]`.
            let tr_in = AudioTransposeParam {
                rows: AUDIO_LATENT_DIM as u32,
                cols: len,
            };
            let cap = AudioCausalAttnParam { seq_len: len };
            let gp = AudioGeGluParam {
                n: len * (AUDIO_ATTN_MLP_HIDDEN as u32),
            };
            let tr_out = AudioTransposeParam {
                rows: len,
                cols: MINIMAX_H3_AUDIO_LATENT_CHANNELS as u32,
            };

            cmd = gpu_begin(gpu);
            enc_snake1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).enc_out_alpha,
                &raw const ws[0],
                &raw const ws[1],
                c_cur,
                len,
            );
            enc_conv1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).enc_out,
                &raw const ws[1],
                len,
                ptr::null(),
                &raw const ws[2],
                len,
                false,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_transpose);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws[2], 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws[0], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const tr_in).cast::<c_void>(),
                size_of::<AudioTransposeParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                len.div_ceil(TRANS_TILE),
                (AUDIO_LATENT_DIM as u32).div_ceil(TRANS_TILE),
                1,
                TRANS_TILE,
                TRANS_TILE,
                1,
            );

            // Attention projection: attn(norm1(x)) -> small[0],
            // proj(norm3(x)) + small[0] -> small[1].
            enc_layernorm(
                vae,
                &raw mut cmd,
                &raw const (*vae).norm1,
                &raw const ws[0],
                &raw const ws[1],
                len,
                AUDIO_LATENT_DIM as u32,
            );
            enc_linear(
                vae,
                &raw mut cmd,
                &raw const (*vae).attn_qkv,
                &raw const ws[1],
                ptr::null(),
                &raw const ws[2],
                len,
            );
            gpu_select_kernel(&raw mut cmd, (*vae).k_causal_attn);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws[2], 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const small[2], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const cap).cast::<c_void>(),
                size_of::<AudioCausalAttnParam>(),
            );
            gpu_run_kernel(&raw mut cmd, len, 1, 1, ATTN_THREADS, 1, 1);
            enc_linear(
                vae,
                &raw mut cmd,
                &raw const (*vae).attn_proj,
                &raw const small[2],
                ptr::null(),
                &raw const small[0],
                len,
            );

            enc_layernorm(
                vae,
                &raw mut cmd,
                &raw const (*vae).norm3,
                &raw const ws[0],
                &raw const ws[1],
                len,
                AUDIO_LATENT_DIM as u32,
            );
            enc_linear(
                vae,
                &raw mut cmd,
                &raw const (*vae).skip_proj,
                &raw const ws[1],
                &raw const small[0],
                &raw const small[1],
                len,
            );

            // GeGLU MLP: mlp(norm2(h)) + h -> small[0].
            enc_layernorm(
                vae,
                &raw mut cmd,
                &raw const (*vae).norm2,
                &raw const small[1],
                &raw const small[2],
                len,
                MINIMAX_H3_AUDIO_LATENT_CHANNELS as u32,
            );
            enc_layernorm(
                vae,
                &raw mut cmd,
                &raw const (*vae).mlp_norm,
                &raw const small[2],
                &raw const small[3],
                len,
                MINIMAX_H3_AUDIO_LATENT_CHANNELS as u32,
            );
            enc_linear(
                vae,
                &raw mut cmd,
                &raw const (*vae).mlp_w0,
                &raw const small[3],
                ptr::null(),
                &raw const small[0],
                len,
            );
            enc_linear(
                vae,
                &raw mut cmd,
                &raw const (*vae).mlp_w1,
                &raw const small[3],
                ptr::null(),
                &raw const small[2],
                len,
            );
            gpu_select_kernel(&raw mut cmd, (*vae).k_geglu);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const small[0], 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const small[2], 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const small[3], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const gp).cast::<c_void>(),
                size_of::<AudioGeGluParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                gp.n.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );
            enc_linear(
                vae,
                &raw mut cmd,
                &raw const (*vae).mlp_w2,
                &raw const small[3],
                &raw const small[1],
                &raw const small[0],
                len,
            );

            // Transpose `[T, 32]` -> `[32, T]`, run `mean_proj`, and normalize.
            gpu_select_kernel(&raw mut cmd, (*vae).k_transpose);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const small[0], 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws[1], 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const tr_out).cast::<c_void>(),
                size_of::<AudioTransposeParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (MINIMAX_H3_AUDIO_LATENT_CHANNELS as u32).div_ceil(TRANS_TILE),
                len.div_ceil(TRANS_TILE),
                1,
                TRANS_TILE,
                TRANS_TILE,
                1,
            );
            enc_conv1d(
                vae,
                &raw mut cmd,
                &raw const (*vae).mean_proj,
                &raw const ws[1],
                len,
                ptr::null(),
                &raw const ws[2],
                len,
                false,
            );
            enc_affine_ch(
                vae,
                &raw mut cmd,
                &raw const ws[2],
                &raw const (*vae).enc_mean,
                &raw const (*vae).enc_std,
                &raw const ws[0],
                MINIMAX_H3_AUDIO_LATENT_CHANNELS as u32,
                len,
                1,
            );
            cb = cmd.number;
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait_hooks(gpu, cb, hooks);

            let z_src = ws[0].ptr.cast::<f32>();
            for c in 0..lat_ch {
                let dst = out_latents.add((c * stereo_ch + ch) * audio_t_u);
                ptr::copy_nonoverlapping(z_src.add(c * audio_t_u), dst, audio_t_u);
            }
        }

        free_bufs(&mut small);
        free_bufs(&mut ws);
        c_int::from(ok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_frames_and_workspace_estimates_match_hop_geometry() {
        assert_eq!(MINIMAX_H3_AUDIO_LATENT_RATE, 40);
        assert_eq!(minimax_h3_audio_vae_encoded_frames(0), 0);
        assert_eq!(minimax_h3_audio_vae_encoded_frames(-10), 0);
        assert_eq!(minimax_h3_audio_vae_encoded_frames(1), 1);
        assert_eq!(minimax_h3_audio_vae_encoded_frames(800), 1);
        assert_eq!(minimax_h3_audio_vae_encoded_frames(801), 2);
        assert_eq!(
            minimax_h3_audio_vae_encoded_frames(MINIMAX_H3_AUDIO_SAMPLE_RATE),
            MINIMAX_H3_AUDIO_LATENT_RATE
        );
        assert_eq!(minimax_h3_audio_vae_decode_workspace_bytes(0), 0);
        assert_eq!(minimax_h3_audio_vae_encode_workspace_bytes(0), 0);
        assert!(minimax_h3_audio_vae_decode_workspace_bytes(40) > 0);
        assert!(minimax_h3_audio_vae_encode_workspace_bytes(32_000) > 0);
    }
}
