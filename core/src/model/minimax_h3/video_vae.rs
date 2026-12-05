//! MiniMax-H3 Video VAE: a 24-channel spatial-16x, temporal-4x causal video VAE
//! with a 36-layer INT8-ConvRot 3D ViT decoder, a 6-level FP16 3D causal CNN
//! encoder, spatial tiling (256 px tiles, minimum 64 px overlap), and temporal
//! chunking (17-frame clips, 5-latent stride, 2-latent overlap).

use core::ffi::{c_char, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;

use crate::base::die_msg;
use crate::engine::safetensors::{Tensor, TensorIndex, tensor_index_close, tensor_index_open_file};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_add_vector,
    weight_group_free, weight_group_load, weight_group_new, weight_group_required_bytes,
    weight_group_resident_bytes,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_round_up_to_pages, gpu_run_kernel, gpu_select_kernel,
    gpu_try_alloc_required,
};
use crate::memory::{MemoryAccount, MemoryKind, MemorySlot, memory_slot_init, memory_slot_remove};

use super::image_vae::{
    AddScaledParam, F16MMParam, F16XParam, IMAGENET_MEAN, IMAGENET_STD, LayerNormParam,
    MINIMAX_H3_VAE_LATENT_CHANNELS, MINIMAX_H3_VAE_SPATIAL_RATIO, VAE_ROPE_FREQS, VAE_TILE_SIZE,
    fill_vae_inv_freq, finalize_imagenet_pixel, minimax_h3_image_vae_split_tiles,
};
use super::quant::{
    MINIMAX_H3_PIXEL_MAX, MINIMAX_H3_QKV_PARTS, MINIMAX_H3_RGB_CHANNELS, MINIMAX_H3_VEC4_WIDTH,
    MinimaxH3RunHooks, c_alloc_zeroed, get_tensor, minimax_h3_gpu_wait_hooks,
    minimax_h3_read_tensor_bytes, minimax_h3_should_stop, to_weight_tensor, vec_zeroed,
};

/// Temporal compression factor of the video VAE (frames per latent token).
pub const MINIMAX_H3_VVAE_TEMPORAL_RATIO: c_int = 4;

/// Video frames per temporal encoding clip.
pub const MINIMAX_H3_VVAE_CLIP_LENGTH: c_int = 17;

/// Trailing latent tokens dropped after temporal encoding.
pub const MINIMAX_H3_VVAE_TOKEN_DROP: c_int = 3;

/// Latent tokens per decoded chunk stride.
pub const MINIMAX_H3_VVAE_CHUNK_TOKENS: c_int = 5;

/// Overlapping latent tokens decoded at the end of each temporal chunk.
pub const MINIMAX_H3_VVAE_TOKEN_OVERLAP: c_int = 2;

/// Leading pre-padding frames discarded from each decoded sub-split.
pub const MINIMAX_H3_VVAE_FRAME_PRE_PAD: c_int = 3;

/// Overlapping RGB frames linearly blended between adjacent temporal chunks.
pub const MINIMAX_H3_VVAE_FRAME_OVERLAP: c_int = 5;

/// Number of transformer blocks in the 3D ViT decoder.
const VVAE_LAYERS: usize = 36;

/// Hidden width of the 3D ViT decoder residual stream.
const VVAE_DIM: c_int = 2048;

/// Number of attention heads per 3D ViT decoder block.
const VVAE_HEADS: c_int = 32;

/// Channel width of each 3D ViT decoder attention head.
const VVAE_HEAD_DIM: c_int = 64;

/// Inner width of the gated SwiGLU feed-forward network.
const VVAE_FFN_INNER: c_int = 8192;

/// Combined QKV projection output width (`3 * VVAE_DIM`).
const VVAE_QKV_WIDTH: c_int = MINIMAX_H3_QKV_PARTS * VVAE_DIM;

/// SwiGLU gate and value projection output width (`2 * VVAE_FFN_INNER`).
const VVAE_W1_WIDTH: c_int = 2 * VVAE_FFN_INNER;

/// Output floats emitted per decoded `4 x 16 x 16` RGB video patch (`3 * 4 * 16 * 16`).
const VVAE_PATCH_OUT: c_int = MINIMAX_H3_RGB_CHANNELS
    * MINIMAX_H3_VVAE_TEMPORAL_RATIO
    * MINIMAX_H3_VAE_SPATIAL_RATIO
    * MINIMAX_H3_VAE_SPATIAL_RATIO;

/// Number of learned register tokens appended after patch tokens.
const VVAE_REGISTERS: c_int = 4;

/// Total suffix tokens appended after patch tokens (4 registers plus 1 zero token).
const VVAE_SUFFIX_TOKENS: c_int = VVAE_REGISTERS + 1;

/// Maximum latent frames decoded in one temporal chunk (`5 + 2 = 7`).
const VVAE_MAX_CHUNK_LATENTS: c_int = MINIMAX_H3_VVAE_CHUNK_TOKENS + MINIMAX_H3_VVAE_TOKEN_OVERLAP;

/// Latent cells along one side of a full `256 x 256` spatial tile.
const VVAE_TILE_CELLS: c_int = VAE_TILE_SIZE / MINIMAX_H3_VAE_SPATIAL_RATIO;

/// Number of temporal sub-splits extracted from each decoded 7-latent chunk.
const VVAE_SPLIT_COUNT: c_int = 2;

/// Raw decoded frames per temporal sub-split before pre-pad trimming (`5 * 4 = 20`).
const VVAE_CHUNK_DEC_FRAMES: c_int = MINIMAX_H3_VVAE_CHUNK_TOKENS * MINIMAX_H3_VVAE_TEMPORAL_RATIO;

/// Number of hidden-stream FP32 buffers (`h` and `norm`) in the decode workspace.
const DEC_STREAM_BUFS: u64 = 2;

/// RMSNorm and LayerNorm epsilon for the 3D ViT decoder.
const VVAE_NORM_EPS: f32 = 1e-5;

/// GroupNorm epsilon for the 3D causal CNN encoder.
const VVAE_ENC_GN_EPS: f32 = 1e-6;

/// Number of resolution levels in the 3D causal CNN encoder.
const ENC_LEVELS: usize = 6;

/// Number of residual blocks per encoder resolution level.
const ENC_BLOCKS: usize = 2;

/// Number of normalization groups for temporal-isolated encoder GroupNorm.
const ENC_GN_GROUPS: c_int = 32;

/// Number of encoder output channels before keeping the first 24 posterior means.
const ENC_MOMENT_CH: c_int = 2 * MINIMAX_H3_VAE_LATENT_CHANNELS;

/// Base channel count produced by the encoder stem convolution.
const ENC_BASE_CH: c_int = 128;

/// Tensor rank of 5D Conv3d weights (`[cout, cin, kt, kh, kw]`).
const ENC_CONV_RANK: c_int = 5;

/// Tensor rank of 2D linear projection weights (`[n, k]`).
const LINEAR_RANK: c_int = 2;

/// Kernel size for pointwise `1 x 1 x 1` convolutions.
const ENC_CONV_K1: c_int = 1;

/// Kernel size for `3 x 3 x 3` causal convolutions.
const ENC_CONV_K3: c_int = 3;

/// Causal front-frame replication padding for `kt = 3` convolutions (`kt - 1 = 2`).
const ENC_FRONT_PAD_K3: c_int = 2;

/// Spatial stride value that uses zero top/left padding (right/bottom reflect only).
const ENC_DOWN_STRIDE_2: c_int = 2;

/// Count of ping-pong NDHWC FP32 activation buffers (`a`, `b`, and `c`).
const ENC_ACT_BUFS: u64 = 3;

/// Output channel width for each of the six encoder levels.
const ENC_CH: [c_int; ENC_LEVELS] = [128, 256, 256, 512, 512, 1024];

/// Spatial downsampling stride at the end of each encoder level.
const ENC_SPACE_DOWN: [c_int; ENC_LEVELS] = [2, 2, 2, 2, 1, 1];

/// Temporal downsampling stride at the end of each encoder level.
const ENC_TIME_DOWN: [c_int; ENC_LEVELS] = [1, 2, 2, 1, 1, 1];

/// FP16 3D im2col staging capacity in halfs (`256 * 27648 = 13.5 MiB`).
const ENC_IM2COL_MAX_HALFS: usize = 256 * 27_648;

/// FP16 matmul and attention row tile height matching Metal kernels.
const TILE_M: u32 = 64;

/// INT8 matmul row tile height matching `minimax_h3_quant.metal`.
const TILE_M_I8: u32 = 128;

/// Output column tile width matching Metal matmul kernels.
const TILE_N: u32 = 64;

/// Threads per threadgroup for cooperative INT8 and FP16 matmul kernels.
const MM_THREADS: u32 = 128;

/// Threads per threadgroup for ConvRot Hadamard rotation and INT8 quantization.
const CONVROT_THREADS: u32 = 256;

/// Threads per threadgroup for LayerNorm and 3D GroupNorm kernels.
const NORM_THREADS: u32 = 256;

/// Threads per threadgroup for the 3D tile embedding kernel.
const EMBED_THREADS: u32 = 256;

/// Threads per threadgroup for 32-head QKV split, QK-Norm, and 3D RoPE.
const HEADS_THREADS: u32 = 32;

/// Query rows processed per threadgroup in `minimax_h3_vvae_attend`.
const ATTN_GROUP_ROWS: u32 = 64;

/// Threads per threadgroup for `minimax_h3_vvae_attend`.
const ATTN_THREADS: u32 = 128;

/// Threads per threadgroup along X for elementwise kernels.
const ELEM_THREADS: u32 = 32;

/// Threads per threadgroup for flat residual addition.
const ADD_THREADS: u32 = 256;

/// Threadgroup width along K for 3D im2col extraction.
const IM2COL_TX: u32 = 32;

/// Threadgroup height along M for 3D im2col extraction.
const IM2COL_TY: u32 = 8;

/// Right shift moving an IEEE-754 binary32 sign bit into binary16 bit 15.
const F32_TO_F16_SIGN_SHIFT: u32 = 16;

/// Mask isolating the sign bit of an IEEE-754 binary16 word.
const F16_SIGN_MASK: u32 = 0x8000;

/// Mask isolating the 8-bit biased exponent of an IEEE-754 binary32 word.
const F32_EXP_MASK: u32 = 0xff;

/// Right shift placing an IEEE-754 binary32 exponent in the low bits.
const F32_EXP_SHIFT: u32 = 23;

/// Mask isolating the 23-bit significand of an IEEE-754 binary32 word.
const F32_FRAC_MASK: u32 = 0x007f_ffff;

/// Implicit leading bit of a normalized IEEE-754 binary32 significand.
const F32_IMPLICIT_BIT: u32 = 0x0080_0000;

/// Difference between binary32 exponent bias (127) and binary16 bias (15).
const F16_BIAS_DIFF: i32 = 112;

/// Biased binary16 exponent representing infinity and NaN (`31`).
const F16_EXP_INF: u32 = 0x1f;

/// Left shift placing the binary16 exponent field at bits 10..15.
const F16_EXP_SHIFT: u32 = 10;

/// Quiet NaN payload bit in an IEEE-754 binary16 word.
const F16_QNAN_BIT: u32 = 0x0200;

/// Difference in significand bit widths between binary32 and binary16 (`23 - 10`).
const F16_FRAC_SHIFT: u32 = 13;

/// Rounding bias for round-to-nearest-even across 13 dropped binary32 fraction bits.
const F16_ROUND_BIAS: u32 = (1 << (F16_FRAC_SHIFT - 1)) - 1;

/// Lowest rebiased exponent (`exp - 112 = -10`, `2^-25`) that can round up to `0x0001`.
const F16_MIN_SUBNORMAL_EXP: i32 = -10;

/// Base right shift placing binary32 bit 23 at binary16 bit 9 when `h_exp == 0`.
const F16_SUBNORMAL_BASE_SHIFT: i32 = 14;

/// Temporal decoding chunk plan for a latent sequence of `z_len` frames.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MinimaxH3VvaeTemporalPlan {
    /// Trailing duplicate latent frames padded before chunked decoding.
    pub pad_tokens: c_int,
    /// Number of 7-latent (chunk plus overlap) decoder chunks.
    pub num_chunks: c_int,
    /// Final decoded RGB frame count after trimming temporal padding.
    pub out_frames: c_int,
}

const _: () = {
    assert!(size_of::<MinimaxH3VvaeTemporalPlan>() == 12);
    assert!(offset_of!(MinimaxH3VvaeTemporalPlan, pad_tokens) == 0);
    assert!(offset_of!(MinimaxH3VvaeTemporalPlan, num_chunks) == 4);
    assert!(offset_of!(MinimaxH3VvaeTemporalPlan, out_frames) == 8);
};

/// Parameters passed to `minimax_h3_rmsnorm_convrot`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormConvRotParam {
    /// Active row count.
    m: u32,
    /// Row width in floats.
    k: u32,
    /// Normalization epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_convrot_quant_i8`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ConvRotParam {
    /// Active row count.
    m: u32,
    /// Inner dimension width.
    k: u32,
    /// Input row stride in floats.
    lda: u32,
}

/// Parameters passed to `minimax_h3_mm_int8`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Int8MMParam {
    /// Active row count.
    m: u32,
    /// Output width in floats.
    n: u32,
    /// Inner width in bytes.
    k: u32,
    /// Output row stride in floats.
    ldy: u32,
    /// Non-zero when bias is added.
    has_bias: u32,
}

/// Parameters passed to `minimax_h3_swiglu_convrot`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluConvRotParam {
    /// Active row count.
    m: u32,
    /// Half-width inner dimension.
    k: u32,
}

/// Parameters passed to `minimax_h3_vvae_embed`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VvaeEmbedParam {
    /// Latent tile temporal length.
    t_lat: u32,
    /// Latent tile height.
    h_lat: u32,
    /// Latent tile width.
    w_lat: u32,
}

/// Parameters passed to `minimax_h3_vvae_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VvaeHeadsParam {
    /// Active sequence length (patches plus 5 suffix tokens).
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
    /// Latent tile temporal length.
    t_lat: u32,
    /// Latent tile height.
    h_lat: u32,
    /// Latent tile width.
    w_lat: u32,
    /// Per-head non-affine QK RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_vvae_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VvaeAttendParam {
    /// Active sequence length.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
}

/// Parameters passed to `minimax_h3_vvae_gn_silu_3d`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VvaeGn3dParam {
    /// Spatial pixels per frame.
    hw: u32,
    /// Total channel count.
    channels: u32,
    /// Normalization group count.
    groups: u32,
    /// GroupNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_vvae_im2col_3d_f16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VvaeIm2Col3dParam {
    /// Input temporal frame count.
    in_t: u32,
    /// Input spatial height.
    in_h: u32,
    /// Input spatial width.
    in_w: u32,
    /// Input channel count.
    cin: u32,
    /// Output spatial width.
    out_w: u32,
    /// Output frame index.
    ot: u32,
    /// Starting output row in this strip.
    out_y0: u32,
    /// Output row count in this strip.
    strip_h: u32,
    /// Temporal kernel size.
    kt: u32,
    /// Spatial kernel side length.
    ks: u32,
    /// Temporal stride.
    time_stride: u32,
    /// Spatial stride.
    space_stride: u32,
    /// Causal front-frame replication pad count.
    front_pad: u32,
    /// Top spatial reflect padding.
    pad_h: u32,
    /// Left spatial reflect padding.
    pad_w: u32,
    /// Inner column width padded to a multiple of 64.
    k_padded: u32,
}

/// Parameter block for repacking a 5D FP16 Conv3d weight into 2D FP16 im2col order.
#[repr(C)]
#[derive(Clone, Copy)]
struct EncConv3dParam {
    /// Source 5D FP16 weight tensor in the checkpoint.
    tensor: Tensor,
    /// Output channel count.
    cout: c_int,
    /// Input channel count.
    cin: c_int,
    /// Temporal kernel size.
    kt: c_int,
    /// Spatial kernel side length.
    ks: c_int,
    /// Output channels padded to a multiple of 64.
    cout_padded: c_int,
    /// Inner width padded to a multiple of 64.
    k_padded: c_int,
}

/// One 3D causal CNN encoder convolution weight and bias.
struct EncConv3d {
    /// Repacked FP16 matrix `[cout_padded, k_padded]` in `(kt, ky, kx, ci)` tap order.
    w: Buf,
    /// FP32 bias vector `[cout]`.
    bias: Buf,
    /// Input channel count.
    cin: c_int,
    /// Output channel count.
    cout: c_int,
    /// Temporal kernel size.
    kt: c_int,
    /// Spatial kernel side length.
    ks: c_int,
    /// Temporal stride.
    time_stride: c_int,
    /// Spatial stride.
    space_stride: c_int,
    /// Causal front-frame replication padding.
    front_pad: c_int,
    /// Top spatial reflect padding.
    pad_h: c_int,
    /// Left spatial reflect padding.
    pad_w: c_int,
    /// Inner width padded to a multiple of 64.
    k_padded: c_int,
}

/// One 3D residual block in the causal CNN encoder.
struct EncResBlock3d {
    /// Pre-conv1 temporal-isolated GroupNorm weight.
    norm1_w: Buf,
    /// Pre-conv1 temporal-isolated GroupNorm bias.
    norm1_b: Buf,
    /// Pre-conv2 temporal-isolated GroupNorm weight.
    norm2_w: Buf,
    /// Pre-conv2 temporal-isolated GroupNorm bias.
    norm2_b: Buf,
    /// First `3 x 3 x 3` causal convolution.
    conv1: EncConv3d,
    /// Second `3 x 3 x 3` causal convolution.
    conv2: EncConv3d,
    /// Optional `1 x 1 x 1` channel-change shortcut convolution.
    shortcut: EncConv3d,
    /// Non-zero when `cin != cout` and `shortcut` is present.
    has_shortcut: c_int,
}

/// One downsampling level of the 3D causal CNN encoder.
struct EncLevel3d {
    /// Two 3D residual blocks.
    blocks: [EncResBlock3d; ENC_BLOCKS],
    /// Optional spatial or temporal downsampling convolution.
    downsample: EncConv3d,
    /// Non-zero when this level includes a downsampling convolution.
    has_downsample: c_int,
}

/// Transient GPU buffers allocated for encoding one 3D clip tile.
#[derive(Default)]
struct VvaeEncodeWorkspace {
    /// First ping-pong NDHWC FP32 activation buffer.
    a: Buf,
    /// Second ping-pong NDHWC FP32 activation buffer.
    b: Buf,
    /// Third ping-pong NDHWC FP32 activation buffer.
    c: Buf,
    /// Padded FP16 3D im2col staging buffer.
    im2col: Buf,
}

/// INT8-ConvRot linear layer (rotated INT8 weight, per-row FP32 scale, FP32 bias).
struct VvaeInt8Lin {
    /// Rotated INT8 weight matrix `[n, k]`.
    w: Buf,
    /// Per-row FP32 dequantization scale `[n]`.
    ws: Buf,
    /// FP32 bias vector `[n]`.
    bias: Buf,
    /// Output width.
    n: c_int,
    /// Input width.
    k: c_int,
}

/// One 3D ViT decoder transformer block.
struct VvaeBlock {
    /// Pre-attention RMSNorm weight `[2048]`.
    norm1: Buf,
    /// Pre-FFN RMSNorm weight `[2048]`.
    norm2: Buf,
    /// Attention residual branch scale `[2048]`.
    scale1: Buf,
    /// Feed-forward residual branch scale `[2048]`.
    scale2: Buf,
    /// INT8-ConvRot fused QKV projection (`6144 x 2048`).
    to_qkv: VvaeInt8Lin,
    /// INT8-ConvRot attention output projection (`2048 x 2048`).
    to_out: VvaeInt8Lin,
    /// INT8-ConvRot SwiGLU gate and up projection (`16384 x 2048`).
    ff_w1: VvaeInt8Lin,
    /// INT8-ConvRot SwiGLU down projection (`2048 x 8192`).
    ff_w2: VvaeInt8Lin,
}

/// Parameter block for converting an FP32 matrix tensor to FP16 on load.
#[repr(C)]
#[derive(Clone, Copy)]
struct F32ToF16Param {
    /// Source FP32 tensor in the checkpoint.
    tensor: Tensor,
    /// Total element count of the matrix.
    elems: usize,
}

/// Transient GPU buffers allocated for decoding one 7-latent `256 x 256` tile.
#[derive(Default)]
struct VvaeDecodeWorkspace {
    /// Channel-first tile latent input (`24 x max_patches`).
    z_tile: Buf,
    /// Hidden residual stream (`max_seq x 2048`).
    h: Buf,
    /// Normalized or projected staging stream (`max_seq x 2048`).
    norm: Buf,
    /// ConvRot-rotated INT8 quantized activations (`max_padded_i8 x 8192`).
    xq: Buf,
    /// Per-row FP32 quantization scales (`max_padded_i8`).
    x_scale: Buf,
    /// Shared wide FP32 output buffer (`qkv`, `ff_up`, `proj_out`).
    wide: Buf,
    /// Shared medium FP32 buffer (`attn_out`, `ff_mid`).
    mid: Buf,
    /// Head-major FP16 queries (`32 x max_padded x 64`).
    qh: Buf,
    /// Head-major FP16 keys (`32 x max_padded x 64`).
    kh: Buf,
    /// Head-major FP16 values (`32 x max_padded x 64`).
    vh: Buf,
    /// Padded FP16 activations for `proj_out` (`max_padded x 2048`).
    xh: Buf,
}

/// Loaded MiniMax-H3 Video VAE handle.
pub struct MinimaxH3VideoVae {
    /// GPU device handle.
    gpu: *mut Gpu,
    /// Automatic workspace memory slot for transient GPU buffers.
    workspace_slot: MemorySlot,
    /// Open safetensors index.
    tensors: *mut TensorIndex,
    /// Decoder weight group.
    dec_weights: *mut WeightGroup,
    /// Encoder weight group.
    enc_weights: *mut WeightGroup,

    /// Per-channel latent mean read from checkpoint tensor `[24]`.
    latents_mean: [f32; MINIMAX_H3_VAE_LATENT_CHANNELS as usize],
    /// Per-channel latent standard deviation read from checkpoint tensor `[24]`.
    latents_std: [f32; MINIMAX_H3_VAE_LATENT_CHANNELS as usize],

    /// Decoder `post_quant_conv` weight (`FP32`).
    pqc_w: Buf,
    /// Decoder `post_quant_conv` bias (`FP32`).
    pqc_b: Buf,
    /// Decoder `x_embedder` weight (`FP32`).
    emb_w: Buf,
    /// Decoder `x_embedder` bias (`FP32`).
    emb_b: Buf,
    /// Learned register tokens (`FP32`).
    reg_tokens: Buf,
    /// Per-axis 3D RoPE inverse frequencies (`FP32`, 8).
    inv_freq: Buf,
    /// Thirty-six INT8-ConvRot 3D ViT decoder blocks.
    blocks: [VvaeBlock; VVAE_LAYERS],
    /// Final LayerNorm weight (`FP32`, 2048).
    norm_out_w: Buf,
    /// Final LayerNorm bias (`FP32`, 2048).
    norm_out_b: Buf,
    /// FP16-converted patch output head weight (`3072 x 2048`).
    proj_out_w: Buf,
    /// FP32 patch output head bias (`3072`).
    proj_out_b: Buf,

    /// Encoder input `3 x 3 x 3` causal convolution (`3 -> 128`).
    enc_conv_in: EncConv3d,
    /// Encoder output `3 x 3 x 3` causal convolution (`1024 -> 48`).
    enc_conv_out: EncConv3d,
    /// Encoder `1 x 1 x 1` `quant_conv` projection (`48 -> 48`).
    enc_quant_conv: EncConv3d,
    /// Six encoder resolution levels.
    enc_levels: [EncLevel3d; ENC_LEVELS],
    /// Encoder output temporal-isolated GroupNorm weight.
    enc_norm_out_w: Buf,
    /// Encoder output temporal-isolated GroupNorm bias.
    enc_norm_out_b: Buf,

    /// Compiled `minimax_h3_rmsnorm_convrot` kernel index.
    k_rmsnorm_convrot: c_int,
    /// Compiled `minimax_h3_layernorm` kernel index.
    k_layernorm: c_int,
    /// Compiled `minimax_h3_convrot_quant_i8` kernel index.
    k_convrot: c_int,
    /// Compiled `minimax_h3_mm_int8` kernel index.
    k_mm_i8: c_int,
    /// Compiled `minimax_h3_x_f16` kernel index.
    k_x_f16: c_int,
    /// Compiled `minimax_h3_mm_f16` kernel index.
    k_mm_f16: c_int,
    /// Compiled `minimax_h3_add_scaled` kernel index.
    k_add_scaled: c_int,
    /// Compiled `minimax_h3_swiglu_convrot` kernel index.
    k_swiglu_convrot: c_int,
    /// Compiled `minimax_h3_vvae_embed` kernel index.
    k_embed: c_int,
    /// Compiled `minimax_h3_vvae_heads` kernel index.
    k_heads: c_int,
    /// Compiled `minimax_h3_vvae_attend` kernel index.
    k_attend: c_int,
    /// Compiled `minimax_h3_vvae_gn_silu_3d` kernel index.
    k_gn3d: c_int,
    /// Compiled `minimax_h3_vvae_im2col_3d_f16` kernel index.
    k_im2col3d: c_int,
    /// Compiled `minimax_h3_add` kernel index.
    k_add: c_int,
}

/// Converts an IEEE-754 binary32 float to a binary16 bit pattern using round-to-nearest-even.
#[inline]
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> F32_TO_F16_SIGN_SHIFT) & F16_SIGN_MASK;
    let exp = (bits >> F32_EXP_SHIFT) & F32_EXP_MASK;
    let frac = bits & F32_FRAC_MASK;
    if exp == F32_EXP_MASK {
        if frac == 0 {
            return (sign | (F16_EXP_INF << F16_EXP_SHIFT)) as u16;
        }
        return (sign | (F16_EXP_INF << F16_EXP_SHIFT) | F16_QNAN_BIT | (frac >> F16_FRAC_SHIFT))
            as u16;
    }
    let h_exp = (exp as i32) - F16_BIAS_DIFF;
    if h_exp <= 0 {
        if h_exp < F16_MIN_SUBNORMAL_EXP {
            return sign as u16;
        }
        let shift = (F16_SUBNORMAL_BASE_SHIFT - h_exp) as u32;
        let mant = F32_IMPLICIT_BIT | frac;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mut q = mant >> shift;
        let rem = mant & mask;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return (sign | q) as u16;
    }
    if h_exp >= F16_EXP_INF as i32 {
        return (sign | (F16_EXP_INF << F16_EXP_SHIFT)) as u16;
    }
    let rounded_frac = (frac + F16_ROUND_BIAS + ((frac >> F16_FRAC_SHIFT) & 1)) >> F16_FRAC_SHIFT;
    let combined = ((h_exp as u32) << F16_EXP_SHIFT) + rounded_frac;
    (sign | combined) as u16
}

/// Converts an FP32 checkpoint matrix tensor to FP16 in `buffer` on load.
unsafe extern "C" fn fill_f32_to_f16(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` holds a copied `F32ToF16Param`; `(*buffer).ptr` holds `elems` halfs.
    unsafe {
        let p = *context.cast::<F32ToF16Param>();
        let mut raw = vec_zeroed(p.elems, 0.0_f32);
        minimax_h3_read_tensor_bytes(
            p.tensor,
            raw.as_mut_ptr().cast::<c_void>(),
            p.elems * size_of::<f32>(),
        );
        let dst = (*buffer).ptr.cast::<u16>();
        for (i, &val) in raw.iter().enumerate() {
            *dst.add(i) = f32_to_f16(val);
        }
    }
}

/// Registers one INT8-ConvRot linear layer (`weight`, `weight_scale`, and `bias`) into `group`.
unsafe fn add_i8_lin(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    lin: *mut VvaeInt8Lin,
    n: c_int,
    k: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `lin`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let ws = get_tensor(tensors, &format!("{prefix}.weight_scale"));
        let b = get_tensor(tensors, &format!("{prefix}.bias"));
        if w.dtype != c_int::from(b'i')
            || w.ndim != LINEAR_RANK
            || w.shape[0] != i64::from(n)
            || w.shape[1] != i64::from(k)
        {
            die_msg(&format!(
                "unexpected video VAE INT8 weight shape for {prefix}"
            ));
        }
        if ws.dtype != c_int::from(b'f') || ws.size != (n as u64) * size_of::<f32>() as u64 {
            die_msg(&format!(
                "unexpected video VAE INT8 scale shape for {prefix}"
            ));
        }
        if b.dtype != c_int::from(b'f') || b.ndim != 1 || b.shape[0] != i64::from(n) {
            die_msg(&format!("unexpected video VAE bias shape for {prefix}"));
        }
        (*lin).n = n;
        (*lin).k = k;
        weight_group_add_tensor(group, &raw mut (*lin).w, to_weight_tensor(w), 1);
        weight_group_add_tensor(group, &raw mut (*lin).ws, to_weight_tensor(ws), 0);
        weight_group_add_tensor(group, &raw mut (*lin).bias, to_weight_tensor(b), 0);
    }
}

/// Repacks a 5D FP16 Conv3d weight `[cout, cin, kt, ks, ks]` into padded 2D FP16
/// `[cout_padded, k_padded]` in `(kt, ky, kx, ci)` tap order.
unsafe extern "C" fn fill_enc_conv3d_weight(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` holds a copied `EncConv3dParam`; `(*buffer).ptr` holds `out_bytes`.
    unsafe {
        let p = *context.cast::<EncConv3dParam>();
        let cout = p.cout as usize;
        let cin = p.cin as usize;
        let kt = p.kt as usize;
        let ks = p.ks as usize;
        let cout_padded = p.cout_padded as usize;
        let k_padded = p.k_padded as usize;
        let raw_elems = cout * cin * kt * ks * ks;
        let mut raw = vec_zeroed(raw_elems, 0u16);
        minimax_h3_read_tensor_bytes(
            p.tensor,
            raw.as_mut_ptr().cast::<c_void>(),
            raw_elems * size_of::<u16>(),
        );
        ptr::write_bytes((*buffer).ptr, 0, cout_padded * k_padded * size_of::<u16>());
        let dst = (*buffer).ptr.cast::<u16>();
        for co in 0..cout {
            let drow = dst.add(co * k_padded);
            for ci in 0..cin {
                for tk in 0..kt {
                    for ky in 0..ks {
                        for kx in 0..ks {
                            let sidx = (((co * cin + ci) * kt + tk) * ks + ky) * ks + kx;
                            let tap = (tk * ks + ky) * ks + kx;
                            *drow.add(tap * cin + ci) = raw[sidx];
                        }
                    }
                }
            }
        }
    }
}

/// Registers one 5D FP16 causal Conv3d weight and FP32-converted bias into `group`.
#[allow(clippy::too_many_arguments)]
unsafe fn add_enc_conv3d(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    conv: *mut EncConv3d,
    cin: c_int,
    cout: c_int,
    kt: c_int,
    ks: c_int,
    time_stride: c_int,
    space_stride: c_int,
    front_pad: c_int,
    pad_h: c_int,
    pad_w: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `conv`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let b = get_tensor(tensors, &format!("{prefix}.bias"));
        if w.dtype != c_int::from(b'h')
            || w.ndim != ENC_CONV_RANK
            || w.shape[0] != i64::from(cout)
            || w.shape[1] != i64::from(cin)
            || w.shape[2] != i64::from(kt)
            || w.shape[3] != i64::from(ks)
            || w.shape[4] != i64::from(ks)
        {
            die_msg(&format!(
                "unexpected video VAE encoder conv3d weight shape for {prefix}"
            ));
        }
        if b.ndim != 1 || b.shape[0] != i64::from(cout) {
            die_msg(&format!(
                "unexpected video VAE encoder conv3d bias shape for {prefix}"
            ));
        }
        let cout_padded = (cout as u32).next_multiple_of(TILE_N) as c_int;
        let k_raw = (kt * ks * ks * cin) as u32;
        let k_padded = k_raw.next_multiple_of(TILE_N) as c_int;
        (*conv).cin = cin;
        (*conv).cout = cout;
        (*conv).kt = kt;
        (*conv).ks = ks;
        (*conv).time_stride = time_stride;
        (*conv).space_stride = space_stride;
        (*conv).front_pad = front_pad;
        (*conv).pad_h = pad_h;
        (*conv).pad_w = pad_w;
        (*conv).k_padded = k_padded;
        let param = EncConv3dParam {
            tensor: w,
            cout,
            cin,
            kt,
            ks,
            cout_padded,
            k_padded,
        };
        weight_group_add_generated(
            group,
            &raw mut (*conv).w,
            (cout_padded as usize) * (k_padded as usize) * size_of::<u16>(),
            fill_enc_conv3d_weight,
            (&raw const param).cast::<c_void>(),
            size_of::<EncConv3dParam>(),
        );
        weight_group_add_vector(group, &raw mut (*conv).bias, to_weight_tensor(b), 0.0, 0);
    }
}

/// Registers all 3D causal CNN encoder weights into `vae.enc_weights`.
unsafe fn register_encoder_weights(vae: *mut MinimaxH3VideoVae) {
    // SAFETY: Caller provides a newly allocated `MinimaxH3VideoVae` with open `tensors`.
    unsafe {
        let group = (*vae).enc_weights;
        let tensors = (*vae).tensors;
        add_enc_conv3d(
            group,
            tensors,
            &raw mut (*vae).enc_conv_in,
            MINIMAX_H3_RGB_CHANNELS,
            ENC_BASE_CH,
            ENC_CONV_K3,
            ENC_CONV_K3,
            1,
            1,
            ENC_FRONT_PAD_K3,
            1,
            1,
            "encoder.conv_in",
        );

        for lv in 0..ENC_LEVELS {
            let in_ch = if lv == 0 { ENC_BASE_CH } else { ENC_CH[lv - 1] };
            let out_ch = ENC_CH[lv];
            let level = (&raw mut (*vae).enc_levels).cast::<EncLevel3d>().add(lv);
            for bi in 0..ENC_BLOCKS {
                let bc_in = if bi == 0 { in_ch } else { out_ch };
                let rb = (&raw mut (*level).blocks).cast::<EncResBlock3d>().add(bi);
                weight_group_add_vector(
                    group,
                    &raw mut (*rb).norm1_w,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm1.weight"),
                    )),
                    0.0,
                    0,
                );
                weight_group_add_vector(
                    group,
                    &raw mut (*rb).norm1_b,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm1.bias"),
                    )),
                    0.0,
                    0,
                );
                add_enc_conv3d(
                    group,
                    tensors,
                    &raw mut (*rb).conv1,
                    bc_in,
                    out_ch,
                    ENC_CONV_K3,
                    ENC_CONV_K3,
                    1,
                    1,
                    ENC_FRONT_PAD_K3,
                    1,
                    1,
                    &format!("encoder.down.{lv}.block.{bi}.conv1"),
                );
                weight_group_add_vector(
                    group,
                    &raw mut (*rb).norm2_w,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm2.weight"),
                    )),
                    0.0,
                    0,
                );
                weight_group_add_vector(
                    group,
                    &raw mut (*rb).norm2_b,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm2.bias"),
                    )),
                    0.0,
                    0,
                );
                add_enc_conv3d(
                    group,
                    tensors,
                    &raw mut (*rb).conv2,
                    out_ch,
                    out_ch,
                    ENC_CONV_K3,
                    ENC_CONV_K3,
                    1,
                    1,
                    ENC_FRONT_PAD_K3,
                    1,
                    1,
                    &format!("encoder.down.{lv}.block.{bi}.conv2"),
                );
                if bc_in != out_ch {
                    (*rb).has_shortcut = 1;
                    add_enc_conv3d(
                        group,
                        tensors,
                        &raw mut (*rb).shortcut,
                        bc_in,
                        out_ch,
                        ENC_CONV_K1,
                        ENC_CONV_K1,
                        1,
                        1,
                        0,
                        0,
                        0,
                        &format!("encoder.down.{lv}.block.{bi}.nin_shortcut"),
                    );
                }
            }
            if ENC_SPACE_DOWN[lv] * ENC_TIME_DOWN[lv] > 1 {
                (*level).has_downsample = 1;
                let pad_s = if ENC_SPACE_DOWN[lv] == ENC_DOWN_STRIDE_2 {
                    0
                } else {
                    1
                };
                add_enc_conv3d(
                    group,
                    tensors,
                    &raw mut (*level).downsample,
                    out_ch,
                    out_ch,
                    ENC_CONV_K3,
                    ENC_CONV_K3,
                    ENC_TIME_DOWN[lv],
                    ENC_SPACE_DOWN[lv],
                    ENC_FRONT_PAD_K3,
                    pad_s,
                    pad_s,
                    &format!("encoder.down.{lv}.downsample.conv"),
                );
            }
        }
        weight_group_add_vector(
            group,
            &raw mut (*vae).enc_norm_out_w,
            to_weight_tensor(get_tensor(tensors, "encoder.norm_out.weight")),
            0.0,
            0,
        );
        weight_group_add_vector(
            group,
            &raw mut (*vae).enc_norm_out_b,
            to_weight_tensor(get_tensor(tensors, "encoder.norm_out.bias")),
            0.0,
            0,
        );
        add_enc_conv3d(
            group,
            tensors,
            &raw mut (*vae).enc_conv_out,
            ENC_CH[ENC_LEVELS - 1],
            ENC_MOMENT_CH,
            ENC_CONV_K3,
            ENC_CONV_K3,
            1,
            1,
            ENC_FRONT_PAD_K3,
            1,
            1,
            "encoder.conv_out",
        );
        add_enc_conv3d(
            group,
            tensors,
            &raw mut (*vae).enc_quant_conv,
            ENC_MOMENT_CH,
            ENC_MOMENT_CH,
            ENC_CONV_K1,
            ENC_CONV_K1,
            1,
            1,
            0,
            0,
            0,
            "quant_conv",
        );
    }
}

/// Computes the temporal decoding chunk plan and final frame count for `z_len`
/// video latent frames (`z_len >= 1`).
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_vae_decode_plan(z_len: c_int) -> MinimaxH3VvaeTemporalPlan {
    if z_len <= 0 {
        die_msg(&format!("video VAE latent length {z_len} must be positive"));
    }
    if z_len == 1 {
        return MinimaxH3VvaeTemporalPlan {
            pad_tokens: 0,
            num_chunks: 1,
            out_frames: 1,
        };
    }

    let mut pseudo = z_len + MINIMAX_H3_VVAE_TOKEN_DROP;
    let rem = pseudo % MINIMAX_H3_VVAE_CHUNK_TOKENS;
    let mut pad_tokens = if rem == 0 {
        0
    } else {
        MINIMAX_H3_VVAE_CHUNK_TOKENS - rem
    };
    pseudo += pad_tokens;
    let mut num_chunks = pseudo / MINIMAX_H3_VVAE_CHUNK_TOKENS - 1;
    if num_chunks < 1 {
        pad_tokens += MINIMAX_H3_VVAE_CHUNK_TOKENS;
        num_chunks += 1;
    }

    let z_padded = z_len + pad_tokens;
    let mut total_frames = 0;
    let mut final_overlap = 0;
    for i in 0..num_chunks {
        let t_start = i * MINIMAX_H3_VVAE_CHUNK_TOKENS;
        let t_end = t_start + VVAE_MAX_CHUNK_LATENTS;
        let clip_end = t_end.min(z_padded);
        let clip_start = t_start.min(z_padded);
        let clip_tokens = (clip_end - clip_start).max(0);
        let clip_frames = clip_tokens * MINIMAX_H3_VVAE_TEMPORAL_RATIO;
        for j in 0..VVAE_SPLIT_COUNT {
            let f_start = j * VVAE_CHUNK_DEC_FRAMES;
            let f_end = (f_start + VVAE_CHUNK_DEC_FRAMES).min(clip_frames);
            let chunk_f = (f_end - f_start - MINIMAX_H3_VVAE_FRAME_PRE_PAD).max(0);
            if j == 0 {
                total_frames += chunk_f;
            } else {
                final_overlap = chunk_f;
            }
        }
    }
    total_frames += final_overlap;

    let intra_tail = MINIMAX_H3_VVAE_CLIP_LENGTH % MINIMAX_H3_VVAE_TEMPORAL_RATIO;
    let mut pad_frames = 0;
    for k in 0..pad_tokens {
        let is_boundary = (z_len + k) % MINIMAX_H3_VVAE_CHUNK_TOKENS == 0;
        pad_frames += if is_boundary {
            intra_tail
        } else {
            MINIMAX_H3_VVAE_TEMPORAL_RATIO
        };
    }
    MinimaxH3VvaeTemporalPlan {
        pad_tokens,
        num_chunks,
        out_frames: total_frames - pad_frames,
    }
}

/// Returns the latent temporal length produced by encoding `frame_count` video
/// frames (`frame_count >= 1`).
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_vae_encode_latent_t(frame_count: c_int) -> c_int {
    if frame_count <= 0 {
        die_msg(&format!(
            "video VAE frame count {frame_count} must be positive"
        ));
    }
    if frame_count == 1 {
        return 1;
    }
    let clips = (frame_count as u32).div_ceil(MINIMAX_H3_VVAE_CLIP_LENGTH as u32) as c_int;
    clips * MINIMAX_H3_VVAE_CHUNK_TOKENS - MINIMAX_H3_VVAE_TOKEN_DROP
}

/// Opens the INT8-ConvRot video VAE safetensors file at `weights_path` and
/// registers decoder and encoder weights in `account` without loading GPU buffers.
///
/// # Safety
/// `gpu` and `account` must point to live objects outliving the returned handle,
/// and `weights_path` must be a valid NUL-terminated filesystem path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    weights_path: *const c_char,
) -> *mut MinimaxH3VideoVae {
    let vae = c_alloc_zeroed(size_of::<MinimaxH3VideoVae>()).cast::<MinimaxH3VideoVae>();
    // SAFETY: `vae` occupies a stable zeroed heap block for intrusive slot and buffer targets.
    unsafe {
        (*vae).gpu = gpu;
        memory_slot_init(
            &raw mut (*vae).workspace_slot,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"minimax-h3-video-vae-workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        (*vae).workspace_slot.automatic = 1;
        (*vae).tensors = tensor_index_open_file(weights_path);
        (*vae).dec_weights =
            weight_group_new(gpu, account, c"minimax-h3-video-vae-decoder".as_ptr());
        (*vae).enc_weights =
            weight_group_new(gpu, account, c"minimax-h3-video-vae-encoder".as_ptr());

        let tensors = (*vae).tensors;
        let dec = (*vae).dec_weights;
        let stats_bytes = (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * size_of::<f32>();
        let lm = get_tensor(tensors, "latents_mean");
        let ls = get_tensor(tensors, "latents_std");
        if lm.dtype != c_int::from(b'f')
            || lm.size != stats_bytes as u64
            || ls.dtype != c_int::from(b'f')
            || ls.size != stats_bytes as u64
        {
            die_msg("unexpected video VAE latents_mean/latents_std tensors");
        }
        minimax_h3_read_tensor_bytes(
            lm,
            (&raw mut (*vae).latents_mean).cast::<c_void>(),
            stats_bytes,
        );
        minimax_h3_read_tensor_bytes(
            ls,
            (&raw mut (*vae).latents_std).cast::<c_void>(),
            stats_bytes,
        );

        (*vae).k_rmsnorm_convrot = gpu_find_kernel(gpu, c"minimax_h3_rmsnorm_convrot".as_ptr());
        (*vae).k_layernorm = gpu_find_kernel(gpu, c"minimax_h3_layernorm".as_ptr());
        (*vae).k_convrot = gpu_find_kernel(gpu, c"minimax_h3_convrot_quant_i8".as_ptr());
        (*vae).k_mm_i8 = gpu_find_kernel(gpu, c"minimax_h3_mm_int8".as_ptr());
        (*vae).k_x_f16 = gpu_find_kernel(gpu, c"minimax_h3_x_f16".as_ptr());
        (*vae).k_mm_f16 = gpu_find_kernel(gpu, c"minimax_h3_mm_f16".as_ptr());
        (*vae).k_add_scaled = gpu_find_kernel(gpu, c"minimax_h3_add_scaled".as_ptr());
        (*vae).k_swiglu_convrot = gpu_find_kernel(gpu, c"minimax_h3_swiglu_convrot".as_ptr());
        (*vae).k_embed = gpu_find_kernel(gpu, c"minimax_h3_vvae_embed".as_ptr());
        (*vae).k_heads = gpu_find_kernel(gpu, c"minimax_h3_vvae_heads".as_ptr());
        (*vae).k_attend = gpu_find_kernel(gpu, c"minimax_h3_vvae_attend".as_ptr());
        (*vae).k_gn3d = gpu_find_kernel(gpu, c"minimax_h3_vvae_gn_silu_3d".as_ptr());
        (*vae).k_im2col3d = gpu_find_kernel(gpu, c"minimax_h3_vvae_im2col_3d_f16".as_ptr());
        (*vae).k_add = gpu_find_kernel(gpu, c"minimax_h3_add".as_ptr());

        weight_group_add_vector(
            dec,
            &raw mut (*vae).pqc_w,
            to_weight_tensor(get_tensor(tensors, "post_quant_conv.weight")),
            0.0,
            0,
        );
        weight_group_add_vector(
            dec,
            &raw mut (*vae).pqc_b,
            to_weight_tensor(get_tensor(tensors, "post_quant_conv.bias")),
            0.0,
            0,
        );
        weight_group_add_vector(
            dec,
            &raw mut (*vae).emb_w,
            to_weight_tensor(get_tensor(tensors, "decoder.x_embedder.weight")),
            0.0,
            0,
        );
        weight_group_add_vector(
            dec,
            &raw mut (*vae).emb_b,
            to_weight_tensor(get_tensor(tensors, "decoder.x_embedder.bias")),
            0.0,
            0,
        );
        weight_group_add_vector(
            dec,
            &raw mut (*vae).reg_tokens,
            to_weight_tensor(get_tensor(tensors, "decoder.register_tokens")),
            0.0,
            0,
        );
        weight_group_add_generated(
            dec,
            &raw mut (*vae).inv_freq,
            VAE_ROPE_FREQS * size_of::<f32>(),
            fill_vae_inv_freq,
            ptr::null(),
            0,
        );

        for i in 0..VVAE_LAYERS {
            let b = (&raw mut (*vae).blocks).cast::<VvaeBlock>().add(i);
            weight_group_add_vector(
                dec,
                &raw mut (*b).norm1,
                to_weight_tensor(get_tensor(
                    tensors,
                    &format!("decoder.transformer_blocks.{i}.norm1.weight"),
                )),
                0.0,
                0,
            );
            weight_group_add_vector(
                dec,
                &raw mut (*b).norm2,
                to_weight_tensor(get_tensor(
                    tensors,
                    &format!("decoder.transformer_blocks.{i}.norm2.weight"),
                )),
                0.0,
                0,
            );
            weight_group_add_vector(
                dec,
                &raw mut (*b).scale1,
                to_weight_tensor(get_tensor(
                    tensors,
                    &format!("decoder.transformer_blocks.{i}.scale1"),
                )),
                0.0,
                0,
            );
            weight_group_add_vector(
                dec,
                &raw mut (*b).scale2,
                to_weight_tensor(get_tensor(
                    tensors,
                    &format!("decoder.transformer_blocks.{i}.scale2"),
                )),
                0.0,
                0,
            );
            add_i8_lin(
                dec,
                tensors,
                &raw mut (*b).to_qkv,
                VVAE_QKV_WIDTH,
                VVAE_DIM,
                &format!("decoder.transformer_blocks.{i}.attn.to_qkv"),
            );
            add_i8_lin(
                dec,
                tensors,
                &raw mut (*b).to_out,
                VVAE_DIM,
                VVAE_DIM,
                &format!("decoder.transformer_blocks.{i}.attn.to_out"),
            );
            add_i8_lin(
                dec,
                tensors,
                &raw mut (*b).ff_w1,
                VVAE_W1_WIDTH,
                VVAE_DIM,
                &format!("decoder.transformer_blocks.{i}.ff.w1"),
            );
            add_i8_lin(
                dec,
                tensors,
                &raw mut (*b).ff_w2,
                VVAE_DIM,
                VVAE_FFN_INNER,
                &format!("decoder.transformer_blocks.{i}.ff.w2"),
            );
        }

        weight_group_add_vector(
            dec,
            &raw mut (*vae).norm_out_w,
            to_weight_tensor(get_tensor(tensors, "decoder.norm_out.weight")),
            0.0,
            0,
        );
        weight_group_add_vector(
            dec,
            &raw mut (*vae).norm_out_b,
            to_weight_tensor(get_tensor(tensors, "decoder.norm_out.bias")),
            0.0,
            0,
        );
        let po_w = get_tensor(tensors, "decoder.proj_out.weight");
        if po_w.dtype != c_int::from(b'f')
            || po_w.ndim != LINEAR_RANK
            || po_w.shape[0] != i64::from(VVAE_PATCH_OUT)
            || po_w.shape[1] != i64::from(VVAE_DIM)
        {
            die_msg("unexpected decoder.proj_out.weight shape");
        }
        let po_elems = (VVAE_PATCH_OUT as usize) * (VVAE_DIM as usize);
        let po_param = F32ToF16Param {
            tensor: po_w,
            elems: po_elems,
        };
        weight_group_add_generated(
            dec,
            &raw mut (*vae).proj_out_w,
            po_elems * size_of::<u16>(),
            fill_f32_to_f16,
            (&raw const po_param).cast::<c_void>(),
            size_of::<F32ToF16Param>(),
        );
        weight_group_add_vector(
            dec,
            &raw mut (*vae).proj_out_b,
            to_weight_tensor(get_tensor(tensors, "decoder.proj_out.bias")),
            0.0,
            0,
        );
        register_encoder_weights(vae);
    }
    vae
}

/// Frees the video VAE handle, its weight groups, its workspace slot, and its safetensors file.
///
/// # Safety
/// `vae` must be null or a pointer returned by [`minimax_h3_video_vae_open`] with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_close(vae: *mut MinimaxH3VideoVae) {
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

/// Returns the video decoder's weight group.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_weights(
    vae: *mut MinimaxH3VideoVae,
) -> *mut WeightGroup {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).dec_weights }
}

/// Returns the GPU bytes required to keep the video decoder weights resident.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_required_bytes(vae: *const MinimaxH3VideoVae) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_required_bytes((*vae).dec_weights) }
}

/// Returns the GPU bytes currently resident for the video decoder weights.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_resident_bytes(vae: *const MinimaxH3VideoVae) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_resident_bytes((*vae).dec_weights) }
}

/// Loads the video decoder weights into GPU memory if not already resident.
/// Returns `1` on success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_load(vae: *mut MinimaxH3VideoVae) -> c_int {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_load((*vae).dec_weights) }
}

/// Returns the video encoder's weight group.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_encoder_weights(
    vae: *mut MinimaxH3VideoVae,
) -> *mut WeightGroup {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).enc_weights }
}

/// Returns the GPU bytes required to keep the video encoder weights resident.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_encoder_required_bytes(
    vae: *const MinimaxH3VideoVae,
) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_required_bytes((*vae).enc_weights) }
}

/// Returns the GPU bytes currently resident for the video encoder weights.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_encoder_resident_bytes(
    vae: *const MinimaxH3VideoVae,
) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_resident_bytes((*vae).enc_weights) }
}

/// Loads the video encoder weights into GPU memory if not already resident.
/// Returns `1` on success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3VideoVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_load_encoder(vae: *mut MinimaxH3VideoVae) -> c_int {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_load((*vae).enc_weights) }
}

/// Returns the GPU workspace bytes needed to encode `frame_count` frames of
/// `width` by `height` pixels (positive multiples of 16).
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_vae_encode_workspace_bytes(
    frame_count: c_int,
    width: c_int,
    height: c_int,
) -> u64 {
    if frame_count <= 0 || width <= 0 || height <= 0 {
        return 0;
    }
    let yp = minimax_h3_image_vae_split_tiles(height);
    let xp = minimax_h3_image_vae_split_tiles(width);
    let clip_t = if frame_count == 1 {
        1
    } else {
        MINIMAX_H3_VVAE_CLIP_LENGTH
    };
    let raw_act = (clip_t as usize)
        * (yp.len[0] as usize)
        * (xp.len[0] as usize)
        * (ENC_BASE_CH as usize)
        * size_of::<f32>();
    let raw_im2col = ENC_IM2COL_MAX_HALFS * size_of::<u16>();
    // SAFETY: Pure page-rounding helper.
    let (act_bytes, im2col_bytes) = unsafe {
        (
            gpu_round_up_to_pages(raw_act) as u64,
            gpu_round_up_to_pages(raw_im2col) as u64,
        )
    };
    act_bytes * ENC_ACT_BUFS + im2col_bytes
}

/// Returns the GPU workspace bytes needed to decode one 7-latent `256 x 256` tile.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_video_vae_decode_workspace_bytes() -> u64 {
    let max_patches =
        (VVAE_MAX_CHUNK_LATENTS as usize) * (VVAE_TILE_CELLS as usize) * (VVAE_TILE_CELLS as usize);
    let max_seq = max_patches + (VVAE_SUFFIX_TOKENS as usize);
    let max_padded = (max_seq as u32).next_multiple_of(TILE_M) as usize;
    let max_padded_i8 = (max_seq as u32).next_multiple_of(TILE_M_I8) as usize;
    let f32_bytes = size_of::<f32>();
    let f16_bytes = size_of::<u16>();
    // SAFETY: Pure page-rounding helper.
    unsafe {
        let mut bytes = 0u64;
        bytes += gpu_round_up_to_pages(
            (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * max_patches * f32_bytes,
        ) as u64;
        bytes += DEC_STREAM_BUFS
            * gpu_round_up_to_pages(max_seq * (VVAE_DIM as usize) * f32_bytes) as u64;
        bytes += gpu_round_up_to_pages(max_padded_i8 * (VVAE_FFN_INNER as usize)) as u64;
        bytes += gpu_round_up_to_pages(max_padded_i8 * f32_bytes) as u64;
        bytes += gpu_round_up_to_pages(max_seq * (VVAE_W1_WIDTH as usize) * f32_bytes) as u64;
        bytes += gpu_round_up_to_pages(max_seq * (VVAE_FFN_INNER as usize) * f32_bytes) as u64;
        bytes += (MINIMAX_H3_QKV_PARTS as u64)
            * gpu_round_up_to_pages(
                (VVAE_HEADS as usize) * max_padded * (VVAE_HEAD_DIM as usize) * f16_bytes,
            ) as u64;
        bytes += gpu_round_up_to_pages(max_padded * (VVAE_DIM as usize) * f16_bytes) as u64;
        bytes
    }
}

/// Frees all GPU buffers in a decode workspace.
unsafe fn free_decode_ws(ws: *mut VvaeDecodeWorkspace) {
    // SAFETY: Each `Buf` descriptor is freed once and cleared by `gpu_free`.
    unsafe {
        gpu_free(&raw mut (*ws).xh);
        gpu_free(&raw mut (*ws).vh);
        gpu_free(&raw mut (*ws).kh);
        gpu_free(&raw mut (*ws).qh);
        gpu_free(&raw mut (*ws).mid);
        gpu_free(&raw mut (*ws).wide);
        gpu_free(&raw mut (*ws).x_scale);
        gpu_free(&raw mut (*ws).xq);
        gpu_free(&raw mut (*ws).norm);
        gpu_free(&raw mut (*ws).h);
        gpu_free(&raw mut (*ws).z_tile);
    }
}

/// Allocates a decode workspace sized for up to `max_t x max_h x max_w` latents.
unsafe fn alloc_decode_ws(
    vae: *mut MinimaxH3VideoVae,
    ws: *mut VvaeDecodeWorkspace,
    max_t: c_int,
    max_h: c_int,
    max_w: c_int,
) -> bool {
    // SAFETY: Caller supplies a live `vae` and writable `ws`.
    unsafe {
        *ws = VvaeDecodeWorkspace::default();
        let max_patches = (max_t as usize) * (max_h as usize) * (max_w as usize);
        let max_seq = max_patches + (VVAE_SUFFIX_TOKENS as usize);
        let max_padded = (max_seq as u32).next_multiple_of(TILE_M) as usize;
        let max_padded_i8 = (max_seq as u32).next_multiple_of(TILE_M_I8) as usize;
        let head_bytes =
            (VVAE_HEADS as usize) * max_padded * (VVAE_HEAD_DIM as usize) * size_of::<u16>();
        let gpu = (*vae).gpu;
        let s = &raw mut (*vae).workspace_slot;
        (*ws).z_tile = gpu_try_alloc_required(
            gpu,
            s,
            (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * max_patches * size_of::<f32>(),
        );
        (*ws).h = gpu_try_alloc_required(gpu, s, max_seq * (VVAE_DIM as usize) * size_of::<f32>());
        (*ws).norm =
            gpu_try_alloc_required(gpu, s, max_seq * (VVAE_DIM as usize) * size_of::<f32>());
        (*ws).xq = gpu_try_alloc_required(gpu, s, max_padded_i8 * (VVAE_FFN_INNER as usize));
        (*ws).x_scale = gpu_try_alloc_required(gpu, s, max_padded_i8 * size_of::<f32>());
        (*ws).wide = gpu_try_alloc_required(
            gpu,
            s,
            max_seq * (VVAE_W1_WIDTH as usize) * size_of::<f32>(),
        );
        (*ws).mid = gpu_try_alloc_required(
            gpu,
            s,
            max_seq * (VVAE_FFN_INNER as usize) * size_of::<f32>(),
        );
        (*ws).qh = gpu_try_alloc_required(gpu, s, head_bytes);
        (*ws).kh = gpu_try_alloc_required(gpu, s, head_bytes);
        (*ws).vh = gpu_try_alloc_required(gpu, s, head_bytes);
        (*ws).xh =
            gpu_try_alloc_required(gpu, s, max_padded * (VVAE_DIM as usize) * size_of::<u16>());
        if (*ws).z_tile.ptr.is_null()
            || (*ws).h.ptr.is_null()
            || (*ws).norm.ptr.is_null()
            || (*ws).xq.ptr.is_null()
            || (*ws).x_scale.ptr.is_null()
            || (*ws).wide.ptr.is_null()
            || (*ws).mid.ptr.is_null()
            || (*ws).qh.ptr.is_null()
            || (*ws).kh.ptr.is_null()
            || (*ws).vh.ptr.is_null()
            || (*ws).xh.ptr.is_null()
        {
            free_decode_ws(ws);
            return false;
        }
        true
    }
}

/// Encodes native INT8 matmul with bias on already-rotated `xq` and `xs` into `cmd`.
#[allow(clippy::too_many_arguments)]
unsafe fn enc_mm_i8(
    vae: *const MinimaxH3VideoVae,
    cmd: *mut GpuCommandBuffer,
    lin: *const VvaeInt8Lin,
    xq: *const Buf,
    xs: *const Buf,
    y: *const Buf,
    rows: u32,
    padded_i8: u32,
) {
    // SAFETY: Caller supplies an active command buffer and sized GPU buffers.
    unsafe {
        let n = (*lin).n as u32;
        let mp = Int8MMParam {
            m: rows,
            n,
            k: (*lin).k as u32,
            ldy: n,
            has_bias: 1,
        };
        gpu_select_kernel(cmd, (*vae).k_mm_i8);
        gpu_bind_buffer(cmd, 0, &raw const (*lin).w, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*lin).ws, 0);
        gpu_bind_buffer(cmd, 2, xq, 0);
        gpu_bind_buffer(cmd, 3, xs, 0);
        gpu_bind_buffer(cmd, 4, &raw const (*lin).bias, 0);
        gpu_bind_buffer(cmd, 5, y, 0);
        gpu_copy_bytes(
            cmd,
            6,
            (&raw const mp).cast::<c_void>(),
            size_of::<Int8MMParam>(),
        );
        gpu_run_kernel(
            cmd,
            n.div_ceil(TILE_N) * (padded_i8 / TILE_M_I8),
            1,
            1,
            MM_THREADS,
            1,
            1,
        );
    }
}

/// Encodes ConvRot INT8 quantization followed by INT8 matmul with bias into `cmd`.
#[allow(clippy::too_many_arguments)]
unsafe fn enc_i8_lin(
    vae: *const MinimaxH3VideoVae,
    cmd: *mut GpuCommandBuffer,
    lin: *const VvaeInt8Lin,
    x: *const Buf,
    xq: *const Buf,
    xs: *const Buf,
    y: *const Buf,
    rows: u32,
    padded_i8: u32,
) {
    // SAFETY: Caller supplies an active command buffer and sized GPU buffers.
    unsafe {
        let k = (*lin).k as u32;
        let cp = ConvRotParam { m: rows, k, lda: k };
        gpu_select_kernel(cmd, (*vae).k_convrot);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, xq, 0);
        gpu_bind_buffer(cmd, 2, xs, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const cp).cast::<c_void>(),
            size_of::<ConvRotParam>(),
        );
        gpu_run_kernel(cmd, padded_i8, 1, 1, CONVROT_THREADS, 1, 1);
        enc_mm_i8(vae, cmd, lin, xq, xs, y, rows, padded_i8);
    }
}

/// Decodes one denormalized latent tile `[24, t_lat, h_lat, w_lat]` in `ws.z_tile`
/// into ImageNet-normalized FP32 frames `[t_lat * 4, 3, h_lat * 16, w_lat * 16]`
/// in `out_tile` (frame-major, channel-first per frame).
unsafe fn decode_tile_3d(
    vae: *mut MinimaxH3VideoVae,
    ws: *const VvaeDecodeWorkspace,
    t_lat: c_int,
    h_lat: c_int,
    w_lat: c_int,
    out_tile: &mut [f32],
    hooks: *const MinimaxH3RunHooks,
) -> bool {
    let patches = (t_lat * h_lat * w_lat) as u32;
    let rows = patches + VVAE_SUFFIX_TOKENS as u32;
    let padded = rows.next_multiple_of(TILE_M);
    let padded_i8 = rows.next_multiple_of(TILE_M_I8);

    // SAFETY: Caller holds loaded decoder weights and sized `ws` buffers.
    unsafe {
        let gpu = (*vae).gpu;
        let ep = VvaeEmbedParam {
            t_lat: t_lat as u32,
            h_lat: h_lat as u32,
            w_lat: w_lat as u32,
        };
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, (*vae).k_embed);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).z_tile, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vae).pqc_w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vae).pqc_b, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*vae).emb_w, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const (*vae).emb_b, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const (*vae).reg_tokens, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const (*ws).h, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            7,
            (&raw const ep).cast::<c_void>(),
            size_of::<VvaeEmbedParam>(),
        );
        gpu_run_kernel(&raw mut cmd, rows, 1, 1, EMBED_THREADS, 1, 1);
        let mut cb = cmd.number;
        gpu_commit(&raw mut cmd);
        minimax_h3_gpu_wait_hooks(gpu, cb, hooks);

        let rnp = RmsNormConvRotParam {
            m: rows,
            k: VVAE_DIM as u32,
            eps: VVAE_NORM_EPS,
        };
        let hp = VvaeHeadsParam {
            rows,
            padded,
            t_lat: t_lat as u32,
            h_lat: h_lat as u32,
            w_lat: w_lat as u32,
            eps: VVAE_NORM_EPS,
        };
        let ap = VvaeAttendParam { rows, padded };
        let asp = AddScaledParam {
            rows,
            dim: VVAE_DIM as u32,
        };
        let swp = SwigluConvRotParam {
            m: rows,
            k: VVAE_FFN_INNER as u32,
        };

        for li in 0..VVAE_LAYERS {
            if minimax_h3_should_stop(hooks) != 0 {
                return false;
            }
            let b = (&raw const (*vae).blocks).cast::<VvaeBlock>().add(li);
            cmd = gpu_begin(gpu);

            gpu_select_kernel(&raw mut cmd, (*vae).k_rmsnorm_convrot);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm1, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).xq, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).x_scale, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const rnp).cast::<c_void>(),
                size_of::<RmsNormConvRotParam>(),
            );
            gpu_run_kernel(&raw mut cmd, padded_i8, 1, 1, CONVROT_THREADS, 1, 1);

            enc_mm_i8(
                vae,
                &raw mut cmd,
                &raw const (*b).to_qkv,
                &raw const (*ws).xq,
                &raw const (*ws).x_scale,
                &raw const (*ws).wide,
                rows,
                padded_i8,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).wide, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vae).inv_freq, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).qh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).kh, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*ws).vh, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const hp).cast::<c_void>(),
                size_of::<VvaeHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (MINIMAX_H3_QKV_PARTS * VVAE_HEADS) as u32,
                padded,
                1,
                HEADS_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).qh, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).kh, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).vh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).mid, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<VvaeAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                rows.div_ceil(ATTN_GROUP_ROWS) * (VVAE_HEADS as u32),
                1,
                1,
                ATTN_THREADS,
                1,
                1,
            );

            enc_i8_lin(
                vae,
                &raw mut cmd,
                &raw const (*b).to_out,
                &raw const (*ws).mid,
                &raw const (*ws).xq,
                &raw const (*ws).x_scale,
                &raw const (*ws).norm,
                rows,
                padded_i8,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_add_scaled);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).scale1, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const asp).cast::<c_void>(),
                size_of::<AddScaledParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (VVAE_DIM as u32).div_ceil(ELEM_THREADS),
                rows,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_rmsnorm_convrot);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm2, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).xq, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).x_scale, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const rnp).cast::<c_void>(),
                size_of::<RmsNormConvRotParam>(),
            );
            gpu_run_kernel(&raw mut cmd, padded_i8, 1, 1, CONVROT_THREADS, 1, 1);

            enc_mm_i8(
                vae,
                &raw mut cmd,
                &raw const (*b).ff_w1,
                &raw const (*ws).xq,
                &raw const (*ws).x_scale,
                &raw const (*ws).wide,
                rows,
                padded_i8,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_swiglu_convrot);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).wide, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).xq, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).x_scale, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const swp).cast::<c_void>(),
                size_of::<SwigluConvRotParam>(),
            );
            gpu_run_kernel(&raw mut cmd, padded_i8, 1, 1, CONVROT_THREADS, 1, 1);

            enc_mm_i8(
                vae,
                &raw mut cmd,
                &raw const (*b).ff_w2,
                &raw const (*ws).xq,
                &raw const (*ws).x_scale,
                &raw const (*ws).norm,
                rows,
                padded_i8,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_add_scaled);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).scale2, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const asp).cast::<c_void>(),
                size_of::<AddScaledParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (VVAE_DIM as u32).div_ceil(ELEM_THREADS),
                rows,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            cb = cmd.number;
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
        }

        // Final LayerNorm and FP16 `proj_out` on the patch tokens only.
        let patch_padded = patches.next_multiple_of(TILE_M);
        let lnp = LayerNormParam {
            n: VVAE_DIM as u32,
            eps: VVAE_NORM_EPS,
        };
        let xp = F16XParam {
            m: patches,
            k: VVAE_DIM as u32,
            lda: VVAE_DIM as u32,
        };
        let mp = F16MMParam {
            m: patches,
            n: VVAE_PATCH_OUT as u32,
            k: VVAE_DIM as u32,
            ldy: VVAE_PATCH_OUT as u32,
            has_bias: 1,
        };

        cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, (*vae).k_layernorm);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vae).norm_out_w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vae).norm_out_b, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).norm, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const lnp).cast::<c_void>(),
            size_of::<LayerNormParam>(),
        );
        gpu_run_kernel(&raw mut cmd, patches, 1, 1, NORM_THREADS, 1, 1);

        gpu_select_kernel(&raw mut cmd, (*vae).k_x_f16);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).norm, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).xh, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const xp).cast::<c_void>(),
            size_of::<F16XParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            ((VVAE_DIM as u32) / MINIMAX_H3_VEC4_WIDTH).div_ceil(ELEM_THREADS),
            patch_padded,
            1,
            ELEM_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, (*vae).k_mm_f16);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*vae).proj_out_w, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).xh, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vae).proj_out_b, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).wide, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const mp).cast::<c_void>(),
            size_of::<F16MMParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (VVAE_PATCH_OUT as u32).div_ceil(TILE_N),
            patch_padded / TILE_M,
            1,
            MM_THREADS,
            1,
            1,
        );
        cb = cmd.number;
        gpu_commit(&raw mut cmd);
        minimax_h3_gpu_wait_hooks(gpu, cb, hooks);

        // Unpatchify `[t_lat*h_lat*w_lat, 3*4*16*16]` -> `[t_lat*4, 3, h_lat*16, w_lat*16]`.
        let patch_out = VVAE_PATCH_OUT as usize;
        let po = core::slice::from_raw_parts(
            (*ws).wide.ptr.cast::<f32>(),
            (patches as usize) * patch_out,
        );
        let t_u = t_lat as usize;
        let h_u = h_lat as usize;
        let w_u = w_lat as usize;
        let p = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
        let tr = MINIMAX_H3_VVAE_TEMPORAL_RATIO as usize;
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let tile_h = h_u * p;
        let tile_w = w_u * p;
        let plane = tile_h * tile_w;
        let frame_elems = rgb_ch * plane;
        let patch_area = p * p;

        for pt in 0..t_u {
            for py in 0..h_u {
                for px in 0..w_u {
                    let tok = (pt * h_u + py) * w_u + px;
                    let src = &po[tok * patch_out..];
                    for c in 0..rgb_ch {
                        for dt in 0..tr {
                            let dst_plane = (pt * tr + dt) * frame_elems + c * plane;
                            let sp = (c * tr + dt) * patch_area;
                            for dy in 0..p {
                                let dst_off = dst_plane + (py * p + dy) * tile_w + px * p;
                                let src_off = sp + dy * p;
                                out_tile[dst_off..dst_off + p]
                                    .copy_from_slice(&src[src_off..src_off + p]);
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

/// Decodes one temporal latent chunk `[24, clip_t, h_lat, w_lat]` using spatial
/// tiling and linear overlap blending into `[clip_t * 4, 3, height, width]`.
#[allow(clippy::too_many_arguments)]
unsafe fn decode_chunk_tiled(
    vae: *mut MinimaxH3VideoVae,
    ws: *const VvaeDecodeWorkspace,
    z_chunk: &[f32],
    clip_t: c_int,
    h_lat: c_int,
    w_lat: c_int,
    canvas: &mut [f32],
    hooks: *const MinimaxH3RunHooks,
) -> bool {
    let ratio = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
    let tr = MINIMAX_H3_VVAE_TEMPORAL_RATIO as usize;
    let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
    let lat_ch = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
    let height = h_lat * MINIMAX_H3_VAE_SPATIAL_RATIO;
    let width = w_lat * MINIMAX_H3_VAE_SPATIAL_RATIO;
    let height_u = height as usize;
    let width_u = width as usize;
    let clip_t_u = clip_t as usize;
    let h_lat_u = h_lat as usize;
    let w_lat_u = w_lat as usize;
    let frames = clip_t_u * tr;

    let y_plan = minimax_h3_image_vae_split_tiles(height);
    let x_plan = minimax_h3_image_vae_split_tiles(width);
    let y_count = y_plan.count as usize;
    let x_count = x_plan.count as usize;

    let canvas_plane = height_u * width_u;
    let canvas_frame = rgb_ch * canvas_plane;
    let max_tile_side = VAE_TILE_SIZE as usize;
    let mut tile = vec_zeroed(frames * rgb_ch * max_tile_side * max_tile_side, 0.0_f32);
    let mut strip: Vec<f32> = Vec::new();
    let mut ok = true;
    let mut out_y = 0usize;

    for i in 0..y_count {
        if !ok {
            break;
        }
        let ty = y_plan.start[i] as usize / ratio;
        let th_lat = y_plan.len[i] as usize / ratio;
        let tile_h = y_plan.len[i] as usize;
        let ov_top = if i > 0 {
            y_plan.overlap[i - 1] as usize
        } else {
            0
        };
        let ov_bot = if i + 1 < y_count {
            y_plan.overlap[i] as usize
        } else {
            0
        };
        let keep_h = tile_h - ov_bot;

        let mut new_strip = if ov_bot > 0 {
            vec_zeroed(frames * rgb_ch * ov_bot * width_u, 0.0_f32)
        } else {
            Vec::new()
        };
        let mut left_tail: Vec<f32> = Vec::new();
        let mut out_x = 0usize;

        for j in 0..x_count {
            let tx = x_plan.start[j] as usize / ratio;
            let tw_lat = x_plan.len[j] as usize / ratio;
            let tile_w = x_plan.len[j] as usize;
            let ov_left = if j > 0 {
                x_plan.overlap[j - 1] as usize
            } else {
                0
            };
            let ov_right = if j + 1 < x_count {
                x_plan.overlap[j] as usize
            } else {
                0
            };

            // Copy denormalized tile `[24, clip_t, th_lat, tw_lat]` into `ws.z_tile`.
            // SAFETY: Caller supplies sized `ws.z_tile` holding `lat_ch * dst_ch_stride` floats.
            let decoded = unsafe {
                let zd = (*ws).z_tile.ptr.cast::<f32>();
                let src_ch_stride = clip_t_u * h_lat_u * w_lat_u;
                let dst_ch_stride = clip_t_u * th_lat * tw_lat;
                for c in 0..lat_ch {
                    for pt in 0..clip_t_u {
                        for py in 0..th_lat {
                            let src_off =
                                c * src_ch_stride + (pt * h_lat_u + (ty + py)) * w_lat_u + tx;
                            let dst_off = c * dst_ch_stride + (pt * th_lat + py) * tw_lat;
                            ptr::copy_nonoverlapping(
                                z_chunk.as_ptr().add(src_off),
                                zd.add(dst_off),
                                tw_lat,
                            );
                        }
                    }
                }
                decode_tile_3d(
                    vae,
                    ws,
                    clip_t,
                    th_lat as c_int,
                    tw_lat as c_int,
                    &mut tile,
                    hooks,
                )
            };
            if !decoded {
                ok = false;
                break;
            }

            let tile_plane = tile_h * tile_w;
            let tile_frame = rgb_ch * tile_plane;
            if ov_top > 0 {
                let s_plane = ov_top * width_u;
                let s_frame = rgb_ch * s_plane;
                let x_start = x_plan.start[j] as usize;
                for f in 0..frames {
                    for c in 0..rgb_ch {
                        let tp = f * tile_frame + c * tile_plane;
                        let sp = f * s_frame + c * s_plane;
                        for y in 0..ov_top {
                            let wb = (y as f32) / (ov_top as f32);
                            let wa = 1.0 - wb;
                            let tr_row = &mut tile[tp + y * tile_w..tp + (y + 1) * tile_w];
                            let sr_row = &strip[sp + y * width_u + x_start..];
                            for x in 0..tile_w {
                                tr_row[x] = sr_row[x] * wa + tr_row[x] * wb;
                            }
                        }
                    }
                }
            }

            if ov_left > 0 {
                let l_plane = tile_h * ov_left;
                let l_frame = rgb_ch * l_plane;
                for f in 0..frames {
                    for c in 0..rgb_ch {
                        let tp = f * tile_frame + c * tile_plane;
                        let lp = f * l_frame + c * l_plane;
                        for y in 0..tile_h {
                            let tr_row = &mut tile[tp + y * tile_w..];
                            let lr_row = &left_tail[lp + y * ov_left..];
                            for x in 0..ov_left {
                                let wb = (x as f32) / (ov_left as f32);
                                let wa = 1.0 - wb;
                                tr_row[x] = lr_row[x] * wa + tr_row[x] * wb;
                            }
                        }
                    }
                }
            }

            left_tail.clear();
            if ov_right > 0 {
                let r_plane = tile_h * ov_right;
                let r_frame = rgb_ch * r_plane;
                left_tail = vec_zeroed(frames * r_frame, 0.0_f32);
                for f in 0..frames {
                    for c in 0..rgb_ch {
                        let tp = f * tile_frame + c * tile_plane;
                        let rp = f * r_frame + c * r_plane;
                        for y in 0..tile_h {
                            let src_off = tp + y * tile_w + (tile_w - ov_right);
                            let dst_off = rp + y * ov_right;
                            left_tail[dst_off..dst_off + ov_right]
                                .copy_from_slice(&tile[src_off..src_off + ov_right]);
                        }
                    }
                }
            }

            let keep_w = tile_w - ov_right;
            if ov_bot > 0 {
                let ns_plane = ov_bot * width_u;
                let ns_frame = rgb_ch * ns_plane;
                for f in 0..frames {
                    for c in 0..rgb_ch {
                        let tp = f * tile_frame + c * tile_plane;
                        let np = f * ns_frame + c * ns_plane;
                        for y in 0..ov_bot {
                            let src_off = tp + (keep_h + y) * tile_w;
                            let dst_off = np + y * width_u + out_x;
                            new_strip[dst_off..dst_off + keep_w]
                                .copy_from_slice(&tile[src_off..src_off + keep_w]);
                        }
                    }
                }
            }

            for f in 0..frames {
                for c in 0..rgb_ch {
                    let tp = f * tile_frame + c * tile_plane;
                    let cp = f * canvas_frame + c * canvas_plane;
                    for y in 0..keep_h {
                        let src_off = tp + y * tile_w;
                        let dst_off = cp + (out_y + y) * width_u + out_x;
                        canvas[dst_off..dst_off + keep_w]
                            .copy_from_slice(&tile[src_off..src_off + keep_w]);
                    }
                }
            }
            out_x += keep_w;
        }

        strip = new_strip;
        out_y += keep_h;
    }

    ok
}

/// Converts ImageNet-normalized FP32 frames `[count, 3, height, width]` into
/// interleaved 8-bit sRGB frames appended to `out_rgb` at `*write_pos`.
unsafe fn finalize_frames(
    part: &[f32],
    count: c_int,
    width: c_int,
    height: c_int,
    max_frames: c_int,
    out_rgb: *mut u8,
    write_pos: &mut c_int,
) {
    let copy = count.min(max_frames - *write_pos);
    if copy <= 0 {
        return;
    }
    let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
    let plane = (width as usize) * (height as usize);
    let f_floats = rgb_ch * plane;
    let f_bytes = plane * rgb_ch;
    // SAFETY: Caller supplies `out_rgb` with space for `max_frames * f_bytes` bytes.
    unsafe {
        for f in 0..copy as usize {
            let fp = &part[f * f_floats..];
            let dst = out_rgb.add((*write_pos as usize + f) * f_bytes);
            for p in 0..plane {
                for c in 0..rgb_ch {
                    *dst.add(p * rgb_ch + c) = finalize_imagenet_pixel(fp[c * plane + p], c);
                }
            }
        }
    }
    *write_pos += copy;
}

/// Decodes normalized channel-first FP32 latents `[24, t_lat, h_lat, w_lat]` into
/// interleaved 8-bit sRGB frames `[out_frames, h_lat * 16, w_lat * 16, 3]` written to
/// `out_rgb`, where `out_frames = decode_plan(t_lat).out_frames`.
/// Returns `1` on success or `0` on load, workspace, argument, or stop failure.
///
/// # Safety
/// When non-null with positive dimensions, `vae` must be live, `latents` must hold
/// `24 * t_lat * h_lat * w_lat` readable `f32` values, `out_rgb` must hold
/// `decode_plan(t_lat).out_frames * (h_lat * 16) * (w_lat * 16) * 3` writable bytes,
/// and `hooks` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_decode(
    vae: *mut MinimaxH3VideoVae,
    latents: *const f32,
    t_lat: c_int,
    h_lat: c_int,
    w_lat: c_int,
    out_rgb: *mut u8,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if vae.is_null()
        || latents.is_null()
        || out_rgb.is_null()
        || t_lat <= 0
        || h_lat <= 0
        || w_lat <= 0
    {
        return 0;
    }
    // SAFETY: Caller supplies valid non-null buffers and nullable `hooks`.
    unsafe {
        if minimax_h3_video_vae_load(vae) == 0 {
            return 0;
        }
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }

        let height = h_lat * MINIMAX_H3_VAE_SPATIAL_RATIO;
        let width = w_lat * MINIMAX_H3_VAE_SPATIAL_RATIO;
        let yp = minimax_h3_image_vae_split_tiles(height);
        let xp = minimax_h3_image_vae_split_tiles(width);
        let max_th = yp.len[0] / MINIMAX_H3_VAE_SPATIAL_RATIO;
        let max_tw = xp.len[0] / MINIMAX_H3_VAE_SPATIAL_RATIO;
        let max_ct = if t_lat == 1 {
            MINIMAX_H3_VVAE_CHUNK_TOKENS
        } else {
            VVAE_MAX_CHUNK_LATENTS
        };

        let mut ws = VvaeDecodeWorkspace::default();
        if !alloc_decode_ws(vae, &raw mut ws, max_ct, max_th, max_tw) {
            return 0;
        }

        let lat_ch = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let tr = MINIMAX_H3_VVAE_TEMPORAL_RATIO as usize;
        let hw_lat = (h_lat as usize) * (w_lat as usize);
        let frame_floats = rgb_ch * (height as usize) * (width as usize);
        let mean_arr = (*vae).latents_mean;
        let std_arr = (*vae).latents_std;

        if t_lat == 1 {
            // Still latent: repeat to 5 latents and keep frame `MINIMAX_H3_VVAE_FRAME_PRE_PAD`.
            let clip_t = MINIMAX_H3_VVAE_CHUNK_TOKENS;
            let clip_t_u = clip_t as usize;
            let mut z_rep = vec_zeroed(lat_ch * clip_t_u * hw_lat, 0.0_f32);
            for c in 0..lat_ch {
                let m = mean_arr[c];
                let s = std_arr[c];
                let src = latents.add(c * hw_lat);
                for pt in 0..clip_t_u {
                    let dst = &mut z_rep[(c * clip_t_u + pt) * hw_lat..];
                    for (p, out) in dst.iter_mut().enumerate().take(hw_lat) {
                        *out = *src.add(p) * s + m;
                    }
                }
            }
            let mut canvas = vec_zeroed(clip_t_u * tr * frame_floats, 0.0_f32);
            let ok = decode_chunk_tiled(
                vae,
                &raw const ws,
                &z_rep,
                clip_t,
                h_lat,
                w_lat,
                &mut canvas,
                hooks,
            );
            if ok {
                let mut pos = 0;
                let off = (MINIMAX_H3_VVAE_FRAME_PRE_PAD as usize) * frame_floats;
                finalize_frames(&canvas[off..], 1, width, height, 1, out_rgb, &mut pos);
            }
            free_decode_ws(&raw mut ws);
            return c_int::from(ok);
        }

        let plan = minimax_h3_video_vae_decode_plan(t_lat);
        let z_padded_t = t_lat + plan.pad_tokens;
        let max_chunk_u = VVAE_MAX_CHUNK_LATENTS as usize;
        let t_lat_u = t_lat as usize;
        let mut z_chunk = vec_zeroed(lat_ch * max_chunk_u * hw_lat, 0.0_f32);
        let mut canvas = vec_zeroed(max_chunk_u * tr * frame_floats, 0.0_f32);
        let mut overlap: Vec<f32> = Vec::new();
        let mut overlap_frames: c_int = 0;
        let mut write_pos: c_int = 0;
        let mut ok = true;

        for i in 0..plan.num_chunks {
            let t_start = i * MINIMAX_H3_VVAE_CHUNK_TOKENS;
            let t_end = (t_start + VVAE_MAX_CHUNK_LATENTS).min(z_padded_t);
            let clip_t = t_end - t_start;
            let clip_t_u = clip_t as usize;

            for c in 0..lat_ch {
                let m = mean_arr[c];
                let s = std_arr[c];
                for dt in 0..clip_t_u {
                    let src_t = ((t_start + dt as c_int).min(t_lat - 1)) as usize;
                    let src = latents.add((c * t_lat_u + src_t) * hw_lat);
                    let dst = &mut z_chunk[(c * clip_t_u + dt) * hw_lat..];
                    for (p, out) in dst.iter_mut().enumerate().take(hw_lat) {
                        *out = *src.add(p) * s + m;
                    }
                }
            }

            if !decode_chunk_tiled(
                vae,
                &raw const ws,
                &z_chunk,
                clip_t,
                h_lat,
                w_lat,
                &mut canvas,
                hooks,
            ) {
                ok = false;
                break;
            }

            let clip_frames = clip_t * MINIMAX_H3_VVAE_TEMPORAL_RATIO;
            for j in 0..VVAE_SPLIT_COUNT {
                let f_start = j * VVAE_CHUNK_DEC_FRAMES;
                let f_end = (f_start + VVAE_CHUNK_DEC_FRAMES).min(clip_frames);
                let keep_start = f_start + MINIMAX_H3_VVAE_FRAME_PRE_PAD;
                let keep_n = f_end - keep_start;
                if keep_n <= 0 {
                    continue;
                }
                let part_off = (keep_start as usize) * frame_floats;
                let part_len = (keep_n as usize) * frame_floats;

                if j == 0 {
                    if !overlap.is_empty() {
                        let blend_n = MINIMAX_H3_VVAE_FRAME_OVERLAP
                            .min(overlap_frames)
                            .min(keep_n) as usize;
                        let ov_base = (overlap_frames as usize) - blend_n;
                        for f in 0..blend_n {
                            let wb = (f as f32) / (blend_n as f32);
                            let wa = 1.0 - wb;
                            let ap = &overlap[(ov_base + f) * frame_floats..];
                            let bp = &mut canvas[part_off + f * frame_floats..];
                            for p in 0..frame_floats {
                                bp[p] = ap[p] * wa + bp[p] * wb;
                            }
                        }
                        overlap.clear();
                        overlap_frames = 0;
                    }
                    finalize_frames(
                        &canvas[part_off..part_off + part_len],
                        keep_n,
                        width,
                        height,
                        plan.out_frames,
                        out_rgb,
                        &mut write_pos,
                    );
                } else {
                    overlap = vec_zeroed(part_len, 0.0_f32);
                    overlap.copy_from_slice(&canvas[part_off..part_off + part_len]);
                    overlap_frames = keep_n;
                }
            }

            if i == plan.num_chunks - 1 && !overlap.is_empty() {
                finalize_frames(
                    &overlap,
                    overlap_frames,
                    width,
                    height,
                    plan.out_frames,
                    out_rgb,
                    &mut write_pos,
                );
                overlap.clear();
                overlap_frames = 0;
            }
        }

        free_decode_ws(&raw mut ws);
        c_int::from(ok)
    }
}

/// Frees all GPU buffers in an encode workspace.
unsafe fn free_encode_ws(ws: *mut VvaeEncodeWorkspace) {
    // SAFETY: Each `Buf` descriptor is freed once and cleared by `gpu_free`.
    unsafe {
        gpu_free(&raw mut (*ws).im2col);
        gpu_free(&raw mut (*ws).c);
        gpu_free(&raw mut (*ws).b);
        gpu_free(&raw mut (*ws).a);
    }
}

/// Allocates a 3D encoder workspace sized for `clip_t` frames of `max_h` by `max_w` pixels.
unsafe fn alloc_encode_ws(
    vae: *mut MinimaxH3VideoVae,
    ws: *mut VvaeEncodeWorkspace,
    clip_t: c_int,
    max_h: c_int,
    max_w: c_int,
) -> bool {
    // SAFETY: Caller supplies a live `vae` and writable `ws`.
    unsafe {
        *ws = VvaeEncodeWorkspace::default();
        let act_bytes = (clip_t as usize)
            * (max_h as usize)
            * (max_w as usize)
            * (ENC_BASE_CH as usize)
            * size_of::<f32>();
        let im_bytes = ENC_IM2COL_MAX_HALFS * size_of::<u16>();
        let gpu = (*vae).gpu;
        let s = &raw mut (*vae).workspace_slot;
        (*ws).a = gpu_try_alloc_required(gpu, s, act_bytes);
        (*ws).b = gpu_try_alloc_required(gpu, s, act_bytes);
        (*ws).c = gpu_try_alloc_required(gpu, s, act_bytes);
        (*ws).im2col = gpu_try_alloc_required(gpu, s, im_bytes);
        if (*ws).a.ptr.is_null()
            || (*ws).b.ptr.is_null()
            || (*ws).c.ptr.is_null()
            || (*ws).im2col.ptr.is_null()
        {
            free_encode_ws(ws);
            return false;
        }
        true
    }
}

/// Runs one 3D causal convolution on NDHWC `src` `[in_t, in_h, in_w, cin]` into
/// NDHWC `dst` `[out_t, out_h, out_w, cout]`, returning `Some((out_t, out_h, out_w))`
/// on completion or `None` if stopped.
#[allow(clippy::too_many_arguments)]
unsafe fn run_enc_conv3d(
    vae: *mut MinimaxH3VideoVae,
    ws: *const VvaeEncodeWorkspace,
    conv: *const EncConv3d,
    src: *const Buf,
    in_t: c_int,
    in_h: c_int,
    in_w: c_int,
    dst: *const Buf,
    hooks: *const MinimaxH3RunHooks,
) -> Option<(c_int, c_int, c_int)> {
    // SAFETY: Caller holds loaded encoder weights and sized workspace buffers.
    unsafe {
        let out_t = (in_t + (*conv).front_pad - (*conv).kt) / (*conv).time_stride + 1;
        let out_h = in_h / (*conv).space_stride;
        let out_w = in_w / (*conv).space_stride;
        let k_padded_u = (*conv).k_padded as u32;
        let max_rows = (((ENC_IM2COL_MAX_HALFS / ((*conv).k_padded as usize)) as u32) / TILE_M
            * TILE_M)
            .max(TILE_M);
        let max_strip_h = ((max_rows / (out_w as u32)) as c_int).max(1);
        let gpu = (*vae).gpu;

        for ot in 0..out_t {
            if minimax_h3_should_stop(hooks) != 0 {
                return None;
            }
            let mut cmd = gpu_begin(gpu);
            let mut y0 = 0;
            while y0 < out_h {
                let strip_h = (out_h - y0).min(max_strip_h);
                let m = (strip_h * out_w) as u32;
                let m_pad = m.next_multiple_of(TILE_M);
                let dst_off = ((ot as usize) * (out_h as usize) + (y0 as usize))
                    * (out_w as usize)
                    * ((*conv).cout as usize)
                    * size_of::<f32>();

                let ip = VvaeIm2Col3dParam {
                    in_t: in_t as u32,
                    in_h: in_h as u32,
                    in_w: in_w as u32,
                    cin: (*conv).cin as u32,
                    out_w: out_w as u32,
                    ot: ot as u32,
                    out_y0: y0 as u32,
                    strip_h: strip_h as u32,
                    kt: (*conv).kt as u32,
                    ks: (*conv).ks as u32,
                    time_stride: (*conv).time_stride as u32,
                    space_stride: (*conv).space_stride as u32,
                    front_pad: (*conv).front_pad as u32,
                    pad_h: (*conv).pad_h as u32,
                    pad_w: (*conv).pad_w as u32,
                    k_padded: k_padded_u,
                };
                let mp = F16MMParam {
                    m,
                    n: (*conv).cout as u32,
                    k: k_padded_u,
                    ldy: (*conv).cout as u32,
                    has_bias: 1,
                };

                gpu_select_kernel(&raw mut cmd, (*vae).k_im2col3d);
                gpu_bind_buffer(&raw mut cmd, 0, src, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).im2col, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    2,
                    (&raw const ip).cast::<c_void>(),
                    size_of::<VvaeIm2Col3dParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    k_padded_u.div_ceil(IM2COL_TX),
                    m_pad.div_ceil(IM2COL_TY),
                    1,
                    IM2COL_TX,
                    IM2COL_TY,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, (*vae).k_mm_f16);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const (*conv).w, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).im2col, 0);
                gpu_bind_buffer(&raw mut cmd, 2, &raw const (*conv).bias, 0);
                gpu_bind_buffer(&raw mut cmd, 3, dst, dst_off);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const mp).cast::<c_void>(),
                    size_of::<F16MMParam>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    ((*conv).cout as u32).div_ceil(TILE_N),
                    m_pad / TILE_M,
                    1,
                    MM_THREADS,
                    1,
                    1,
                );
                y0 += max_strip_h;
            }
            let cb = cmd.number;
            gpu_commit(&raw mut cmd);
            minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
        }
        Some((out_t, out_h, out_w))
    }
}

/// Runs temporal-isolated `GroupNorm + SiLU` over NDHWC `[t, h, w_px, ch]`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_enc_gn_silu(
    vae: *mut MinimaxH3VideoVae,
    x: *const Buf,
    w: *const Buf,
    b: *const Buf,
    y: *const Buf,
    t: c_int,
    h: c_int,
    w_px: c_int,
    ch: c_int,
    hooks: *const MinimaxH3RunHooks,
) {
    // SAFETY: Caller supplies valid GPU buffers sized for `[t, h, w_px, ch]`.
    unsafe {
        let gp = VvaeGn3dParam {
            hw: (h * w_px) as u32,
            channels: ch as u32,
            groups: ENC_GN_GROUPS as u32,
            eps: VVAE_ENC_GN_EPS,
        };
        let gpu = (*vae).gpu;
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, (*vae).k_gn3d);
        gpu_bind_buffer(&raw mut cmd, 0, x, 0);
        gpu_bind_buffer(&raw mut cmd, 1, w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, b, 0);
        gpu_bind_buffer(&raw mut cmd, 3, y, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const gp).cast::<c_void>(),
            size_of::<VvaeGn3dParam>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            ENC_GN_GROUPS as u32,
            t as u32,
            1,
            NORM_THREADS,
            1,
            1,
        );
        let cb = cmd.number;
        gpu_commit(&raw mut cmd);
        minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
    }
}

/// Encodes one ImageNet-normalized NDHWC tile `[clip_t, tile_h, tile_w, 3]` in
/// `ws.a` into channel-first posterior mean `[24, t_lat, h_lat, w_lat]` in `out_z`.
unsafe fn encode_tile_3d(
    vae: *mut MinimaxH3VideoVae,
    ws: *const VvaeEncodeWorkspace,
    clip_t: c_int,
    tile_h: c_int,
    tile_w: c_int,
    out_z: &mut [f32],
    hooks: *const MinimaxH3RunHooks,
) -> bool {
    // SAFETY: Caller holds loaded encoder weights and sized `ws` buffers.
    unsafe {
        let Some((mut t, mut h, mut w)) = run_enc_conv3d(
            vae,
            ws,
            &raw const (*vae).enc_conv_in,
            &raw const (*ws).a,
            clip_t,
            tile_h,
            tile_w,
            &raw const (*ws).b,
            hooks,
        ) else {
            return false;
        };
        let mut cur = (*ws).b;
        let mut tmp = (*ws).a;
        let mut alt = (*ws).c;
        let gpu = (*vae).gpu;

        for lv in 0..ENC_LEVELS {
            let level = (&raw const (*vae).enc_levels).cast::<EncLevel3d>().add(lv);
            let in_ch = if lv == 0 { ENC_BASE_CH } else { ENC_CH[lv - 1] };
            let out_ch = ENC_CH[lv];
            for bi in 0..ENC_BLOCKS {
                if minimax_h3_should_stop(hooks) != 0 {
                    return false;
                }
                let rb = (&raw const (*level).blocks).cast::<EncResBlock3d>().add(bi);
                let bc_in = if bi == 0 { in_ch } else { out_ch };

                run_enc_gn_silu(
                    vae,
                    &raw const cur,
                    &raw const (*rb).norm1_w,
                    &raw const (*rb).norm1_b,
                    &raw const tmp,
                    t,
                    h,
                    w,
                    bc_in,
                    hooks,
                );
                if run_enc_conv3d(
                    vae,
                    ws,
                    &raw const (*rb).conv1,
                    &raw const tmp,
                    t,
                    h,
                    w,
                    &raw const alt,
                    hooks,
                )
                .is_none()
                {
                    return false;
                }
                run_enc_gn_silu(
                    vae,
                    &raw const alt,
                    &raw const (*rb).norm2_w,
                    &raw const (*rb).norm2_b,
                    &raw const tmp,
                    t,
                    h,
                    w,
                    out_ch,
                    hooks,
                );
                if (*rb).has_shortcut != 0 {
                    if run_enc_conv3d(
                        vae,
                        ws,
                        &raw const (*rb).shortcut,
                        &raw const cur,
                        t,
                        h,
                        w,
                        &raw const alt,
                        hooks,
                    )
                    .is_none()
                    {
                        return false;
                    }
                    core::mem::swap(&mut cur, &mut alt);
                }
                if run_enc_conv3d(
                    vae,
                    ws,
                    &raw const (*rb).conv2,
                    &raw const tmp,
                    t,
                    h,
                    w,
                    &raw const alt,
                    hooks,
                )
                .is_none()
                {
                    return false;
                }

                let count = ((t as usize) * (h as usize) * (w as usize) * (out_ch as usize)) as u32;
                let mut cmd = gpu_begin(gpu);
                gpu_select_kernel(&raw mut cmd, (*vae).k_add);
                gpu_bind_buffer(&raw mut cmd, 0, &raw const cur, 0);
                gpu_bind_buffer(&raw mut cmd, 1, &raw const alt, 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    2,
                    (&raw const count).cast::<c_void>(),
                    size_of::<u32>(),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    count.div_ceil(ADD_THREADS),
                    1,
                    1,
                    ADD_THREADS,
                    1,
                    1,
                );
                let cb = cmd.number;
                gpu_commit(&raw mut cmd);
                minimax_h3_gpu_wait_hooks(gpu, cb, hooks);
            }
            if (*level).has_downsample != 0 {
                let Some((nt, nh, nw)) = run_enc_conv3d(
                    vae,
                    ws,
                    &raw const (*level).downsample,
                    &raw const cur,
                    t,
                    h,
                    w,
                    &raw const tmp,
                    hooks,
                ) else {
                    return false;
                };
                core::mem::swap(&mut cur, &mut tmp);
                t = nt;
                h = nh;
                w = nw;
            }
        }

        run_enc_gn_silu(
            vae,
            &raw const cur,
            &raw const (*vae).enc_norm_out_w,
            &raw const (*vae).enc_norm_out_b,
            &raw const tmp,
            t,
            h,
            w,
            ENC_CH[ENC_LEVELS - 1],
            hooks,
        );
        if run_enc_conv3d(
            vae,
            ws,
            &raw const (*vae).enc_conv_out,
            &raw const tmp,
            t,
            h,
            w,
            &raw const alt,
            hooks,
        )
        .is_none()
        {
            return false;
        }
        if run_enc_conv3d(
            vae,
            ws,
            &raw const (*vae).enc_quant_conv,
            &raw const alt,
            t,
            h,
            w,
            &raw const cur,
            hooks,
        )
        .is_none()
        {
            return false;
        }

        // Keep posterior mean (first 24 of 48 channels), converting NDHWC -> NCDHW.
        let mom_ch = ENC_MOMENT_CH as usize;
        let lat_ch = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
        let plane = (t as usize) * (h as usize) * (w as usize);
        let mom = core::slice::from_raw_parts(cur.ptr.cast::<f32>(), plane * mom_ch);
        for p in 0..plane {
            let mp = &mom[p * mom_ch..];
            for c in 0..lat_ch {
                out_z[c * plane + p] = mp[c];
            }
        }
        true
    }
}

/// Encodes one clip of `clip_t` frames (repeating the last frame when `avail_frames < clip_t`)
/// with spatial tiling into unnormalized posterior means `[24, t_lat, h_lat, w_lat]`.
#[allow(clippy::too_many_arguments)]
unsafe fn encode_clip_tiled(
    vae: *mut MinimaxH3VideoVae,
    ws: *const VvaeEncodeWorkspace,
    rgb_start: *const u8,
    avail_frames: c_int,
    clip_t: c_int,
    width: c_int,
    height: c_int,
    clip_out: *mut f32,
    hooks: *const MinimaxH3RunHooks,
) -> bool {
    let ratio = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
    let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
    let lat_ch = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
    let yp = minimax_h3_image_vae_split_tiles(height);
    let xp = minimax_h3_image_vae_split_tiles(width);
    let y_count = yp.count as usize;
    let x_count = xp.count as usize;
    let t_lat = if clip_t == 1 {
        1
    } else {
        MINIMAX_H3_VVAE_CHUNK_TOKENS as usize
    };
    let h_lat = height as usize / ratio;
    let w_lat = width as usize / ratio;
    let width_u = width as usize;
    let height_u = height as usize;
    let clip_t_u = clip_t as usize;
    let frame_bytes = height_u * width_u * rgb_ch;

    let n_tiles = y_count * x_count;
    let mut raw_tiles: Vec<Vec<f32>> = Vec::with_capacity(n_tiles);
    raw_tiles.resize_with(n_tiles, Vec::new);

    let mut ok = true;
    // SAFETY: Caller provides readable `rgb_start` frames, sized `ws`, and writable `clip_out`.
    unsafe {
        for i in 0..y_count {
            if !ok {
                break;
            }
            let th = yp.len[i] as usize;
            let th_lat = th / ratio;
            let y_start = yp.start[i] as usize;
            for j in 0..x_count {
                let tw = xp.len[j] as usize;
                let tw_lat = tw / ratio;
                let x_start = xp.start[j] as usize;

                // Load tile into `ws.a` in ImageNet-normalized NDHWC FP32.
                let dst = (*ws).a.ptr.cast::<f32>();
                for f in 0..clip_t_u {
                    let sf = (f as c_int).min(avail_frames - 1) as usize;
                    let fr = rgb_start.add(sf * frame_bytes);
                    for y in 0..th {
                        let sr = fr.add(((y_start + y) * width_u + x_start) * rgb_ch);
                        let dr = dst.add((f * th + y) * tw * rgb_ch);
                        for x in 0..tw {
                            for c in 0..rgb_ch {
                                let v = f32::from(*sr.add(x * rgb_ch + c)) / MINIMAX_H3_PIXEL_MAX;
                                *dr.add(x * rgb_ch + c) = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                            }
                        }
                    }
                }
                let mut tile_z = vec_zeroed(lat_ch * t_lat * th_lat * tw_lat, 0.0_f32);
                if !encode_tile_3d(
                    vae,
                    ws,
                    clip_t,
                    th as c_int,
                    tw as c_int,
                    &mut tile_z,
                    hooks,
                ) {
                    ok = false;
                    break;
                }
                raw_tiles[i * x_count + j] = tile_z;
            }
        }

        if ok {
            // Spatial blend in latent space against raw neighbor tiles.
            let out_ct = t_lat * h_lat * w_lat;
            let mut out_y = 0usize;
            for i in 0..y_count {
                let th_lat = yp.len[i] as usize / ratio;
                let ov_top = if i > 0 {
                    yp.overlap[i - 1] as usize / ratio
                } else {
                    0
                };
                let ov_bot = if i + 1 < y_count {
                    yp.overlap[i] as usize / ratio
                } else {
                    0
                };
                let keep_h = th_lat - ov_bot;
                let mut out_x = 0usize;

                for j in 0..x_count {
                    let tw_lat = xp.len[j] as usize / ratio;
                    let ov_left = if j > 0 {
                        xp.overlap[j - 1] as usize / ratio
                    } else {
                        0
                    };
                    let ov_right = if j + 1 < x_count {
                        xp.overlap[j] as usize / ratio
                    } else {
                        0
                    };
                    let keep_w = tw_lat - ov_right;

                    let tile_ct = t_lat * th_lat * tw_lat;
                    let mut cur = vec_zeroed(lat_ch * tile_ct, 0.0_f32);
                    cur.copy_from_slice(&raw_tiles[i * x_count + j]);

                    if ov_top > 0 {
                        let prev_h = yp.len[i - 1] as usize / ratio;
                        let above = &raw_tiles[(i - 1) * x_count + j];
                        let prev_ct = t_lat * prev_h * tw_lat;
                        for c in 0..lat_ch {
                            for pt in 0..t_lat {
                                for y in 0..ov_top {
                                    let wb = (y as f32) / (ov_top as f32);
                                    let wa = 1.0 - wb;
                                    let above_off = c * prev_ct
                                        + (pt * prev_h + (prev_h - ov_top + y)) * tw_lat;
                                    let ap = &above[above_off..];
                                    let bp = &mut cur[c * tile_ct + (pt * th_lat + y) * tw_lat..];
                                    for x in 0..tw_lat {
                                        bp[x] = ap[x] * wa + bp[x] * wb;
                                    }
                                }
                            }
                        }
                    }
                    if ov_left > 0 {
                        let prev_w = xp.len[j - 1] as usize / ratio;
                        let left = &raw_tiles[i * x_count + (j - 1)];
                        let prev_ct = t_lat * th_lat * prev_w;
                        for c in 0..lat_ch {
                            for pt in 0..t_lat {
                                for y in 0..th_lat {
                                    let ap = &left[c * prev_ct
                                        + (pt * th_lat + y) * prev_w
                                        + (prev_w - ov_left)..];
                                    let bp = &mut cur[c * tile_ct + (pt * th_lat + y) * tw_lat..];
                                    for x in 0..ov_left {
                                        let wb = (x as f32) / (ov_left as f32);
                                        let wa = 1.0 - wb;
                                        bp[x] = ap[x] * wa + bp[x] * wb;
                                    }
                                }
                            }
                        }
                    }

                    for c in 0..lat_ch {
                        for pt in 0..t_lat {
                            for y in 0..keep_h {
                                let sp = cur.as_ptr().add(c * tile_ct + (pt * th_lat + y) * tw_lat);
                                let dp = clip_out
                                    .add(c * out_ct + (pt * h_lat + (out_y + y)) * w_lat + out_x);
                                ptr::copy_nonoverlapping(sp, dp, keep_w);
                            }
                        }
                    }
                    out_x += keep_w;
                }
                out_y += keep_h;
            }
        }
    }
    ok
}

/// Encodes interleaved 8-bit sRGB frames `[frame_count, height, width, 3]`
/// (width and height positive multiples of 16) into normalized channel-first
/// FP32 posterior mean latents `[24, t_lat, height / 16, width / 16]` written to
/// `out_latents`, where `t_lat = encode_latent_t(frame_count)`.
/// Returns `1` on success or `0` on load, workspace, argument, or stop failure.
///
/// # Safety
/// When non-null with valid dimensions, `vae` must be live, `rgb` must hold
/// `frame_count * height * width * 3` readable bytes, `out_latents` must hold
/// `24 * encode_latent_t(frame_count) * (height / 16) * (width / 16)` writable
/// `f32` values, and `hooks` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_video_vae_encode(
    vae: *mut MinimaxH3VideoVae,
    rgb: *const u8,
    frame_count: c_int,
    width: c_int,
    height: c_int,
    out_latents: *mut f32,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if vae.is_null()
        || rgb.is_null()
        || out_latents.is_null()
        || frame_count <= 0
        || width <= 0
        || height <= 0
        || width % MINIMAX_H3_VAE_SPATIAL_RATIO != 0
        || height % MINIMAX_H3_VAE_SPATIAL_RATIO != 0
    {
        return 0;
    }
    // SAFETY: Caller supplies valid non-null buffers and nullable `hooks`.
    unsafe {
        if minimax_h3_video_vae_load_encoder(vae) == 0 {
            return 0;
        }
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }

        let yp = minimax_h3_image_vae_split_tiles(height);
        let xp = minimax_h3_image_vae_split_tiles(width);
        let clip_t = if frame_count == 1 {
            1
        } else {
            MINIMAX_H3_VVAE_CLIP_LENGTH
        };
        let ratio = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
        let lat_ch = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let h_lat = height as usize / ratio;
        let w_lat = width as usize / ratio;
        let total_t = minimax_h3_video_vae_encode_latent_t(frame_count);
        let total_t_u = total_t as usize;

        let mut ws = VvaeEncodeWorkspace::default();
        if !alloc_encode_ws(vae, &raw mut ws, clip_t, yp.len[0], xp.len[0]) {
            return 0;
        }

        let hw_lat = h_lat * w_lat;
        let frame_bytes = (height as usize) * (width as usize) * rgb_ch;
        let mean_arr = (*vae).latents_mean;
        let std_arr = (*vae).latents_std;

        if frame_count == 1 {
            let ok = encode_clip_tiled(
                vae,
                &raw const ws,
                rgb,
                1,
                1,
                width,
                height,
                out_latents,
                hooks,
            );
            if ok {
                for c in 0..lat_ch {
                    let m = mean_arr[c];
                    let inv_s = 1.0_f32 / std_arr[c];
                    let zp = out_latents.add(c * hw_lat);
                    for p in 0..hw_lat {
                        *zp.add(p) = (*zp.add(p) - m) * inv_s;
                    }
                }
            }
            free_encode_ws(&raw mut ws);
            return c_int::from(ok);
        }

        let clips = (frame_count as u32).div_ceil(MINIMAX_H3_VVAE_CLIP_LENGTH as u32) as c_int;
        let chunk_t = MINIMAX_H3_VVAE_CHUNK_TOKENS;
        let chunk_t_u = chunk_t as usize;
        let mut clip_z = vec_zeroed(lat_ch * chunk_t_u * hw_lat, 0.0_f32);
        let mut ok = true;

        for ci in 0..clips {
            let f0 = ci * MINIMAX_H3_VVAE_CLIP_LENGTH;
            let avail = (frame_count - f0).min(MINIMAX_H3_VVAE_CLIP_LENGTH);
            if !encode_clip_tiled(
                vae,
                &raw const ws,
                rgb.add((f0 as usize) * frame_bytes),
                avail,
                MINIMAX_H3_VVAE_CLIP_LENGTH,
                width,
                height,
                clip_z.as_mut_ptr(),
                hooks,
            ) {
                ok = false;
                break;
            }
            // Append clip latents and normalize, dropping the trailing `token_drop = 3`.
            let dst_t0 = ci * chunk_t;
            let keep_t = chunk_t.min(total_t - dst_t0) as usize;
            for c in 0..lat_ch {
                let m = mean_arr[c];
                let inv_s = 1.0_f32 / std_arr[c];
                for dt in 0..keep_t {
                    let src = &clip_z[(c * chunk_t_u + dt) * hw_lat..];
                    let dst = out_latents.add((c * total_t_u + (dst_t0 as usize + dt)) * hw_lat);
                    for (p, &val) in src.iter().enumerate().take(hw_lat) {
                        *dst.add(p) = (val - m) * inv_s;
                    }
                }
            }
        }

        free_encode_ws(&raw mut ws);
        c_int::from(ok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frame step between aligned clip counts (`17 * k + 5`).
    const ALIGN_FRAME_STEP: c_int = 17;

    /// Base frame count for aligned clip counts (`17 * k + 5`).
    const ALIGN_FRAME_BASE: c_int = 5;

    /// Latent step between aligned clip counts (`5 * k + 2`).
    const ALIGN_LATENT_STEP: c_int = 5;

    /// Base latent count for aligned clip counts (`5 * k + 2`).
    const ALIGN_LATENT_BASE: c_int = 2;

    /// Upper clip index tested for aligned round-trip chunking.
    const MAX_TEST_K: c_int = 22;

    /// Upper latent length tested for strictly increasing decoded frame counts.
    const MAX_MONO_Z: c_int = 60;

    #[test]
    fn temporal_chunking_plans_and_workspace_match_geometry() {
        let still = minimax_h3_video_vae_decode_plan(1);
        assert_eq!(still.out_frames, 1);
        assert_eq!(still.num_chunks, 1);
        assert_eq!(still.pad_tokens, 0);
        assert_eq!(minimax_h3_video_vae_encode_latent_t(1), 1);

        for k in 0..=MAX_TEST_K {
            let t_lat = ALIGN_LATENT_STEP * k + ALIGN_LATENT_BASE;
            let frames = ALIGN_FRAME_STEP * k + ALIGN_FRAME_BASE;
            let plan = minimax_h3_video_vae_decode_plan(t_lat);
            assert_eq!(plan.out_frames, frames, "k={k} t_lat={t_lat}");
            if k > 0 {
                assert_eq!(plan.pad_tokens, 0, "k={k}");
                assert_eq!(plan.num_chunks, k, "k={k}");
            }
            assert_eq!(
                minimax_h3_video_vae_encode_latent_t(frames),
                t_lat,
                "k={k} frames={frames}"
            );
        }

        let mut prev = 0;
        for z in 1..=MAX_MONO_Z {
            let p = minimax_h3_video_vae_decode_plan(z);
            assert!(
                p.out_frames > prev,
                "z={z} out_frames={} prev={prev}",
                p.out_frames
            );
            assert!(p.num_chunks >= 1, "z={z}");
            prev = p.out_frames;
        }

        assert!(minimax_h3_video_vae_decode_workspace_bytes() > 0);
        assert_eq!(minimax_h3_video_vae_encode_workspace_bytes(0, 256, 256), 0);
        assert!(minimax_h3_video_vae_encode_workspace_bytes(1, 256, 256) > 0);
        assert!(minimax_h3_video_vae_encode_workspace_bytes(22, 320, 320) > 0);
    }

    #[test]
    fn f32_to_f16_matches_ieee754_round_to_nearest_even() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(65_504.0), 0x7bff);
        assert_eq!(f32_to_f16(65_519.0), 0x7bff);
        assert_eq!(f32_to_f16(65_520.0), 0x7c00);
        assert_eq!(f32_to_f16(-65_520.0), 0xfc00);
        assert_eq!(f32_to_f16(65_536.0), 0x7c00);
        assert_eq!(f32_to_f16(2.0_f32.powi(-14)), 0x0400);
        assert_eq!(f32_to_f16(2.0_f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(
            f32_to_f16(f32::from_bits(2.0_f32.powi(-25).to_bits() + 1)),
            0x0001
        );
        assert_eq!(f32_to_f16(3.0 * 2.0_f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_f16(2.0_f32.powi(-14) - 2.0_f32.powi(-25)), 0x0400);
        assert_eq!(f32_to_f16(1.0 + 2.0_f32.powi(-11)), 0x3c00);
        assert_eq!(
            f32_to_f16(1.0 + 2.0_f32.powi(-10) + 2.0_f32.powi(-11)),
            0x3c02
        );
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        let qnan = f32_to_f16(f32::from_bits(0x7f80_0001));
        assert_eq!(qnan & 0x7c00, 0x7c00);
        assert_ne!(qnan & 0x03ff, 0);
    }
}
