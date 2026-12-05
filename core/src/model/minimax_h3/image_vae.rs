//! MiniMax-H3-Image VAE: a 24-channel spatial-16x VAE with a 24-layer FP16 2D
//! ViT decoder, a 6-level 3D causal CNN encoder (single-frame `T = 1`), and
//! spatial tiling (256 px tiles, minimum 64 px linear overlap).

use core::ffi::{c_char, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;

use crate::base::die_msg;
use crate::engine::safetensors::{Tensor, TensorIndex, tensor_index_close, tensor_index_open_file};
use crate::engine::weights::{
    WeightGroup, weight_group_add_generated, weight_group_add_tensor, weight_group_add_vector,
    weight_group_free, weight_group_load, weight_group_new, weight_group_required_bytes,
    weight_group_resident_bytes, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_run_kernel, gpu_select_kernel, gpu_try_alloc_required,
};
use crate::memory::{
    MemoryAccount, MemoryKind, MemorySlot, memory_pin, memory_slot_init, memory_slot_remove,
    memory_touch,
};

use super::quant::{
    MINIMAX_H3_PIXEL_MAX, MINIMAX_H3_QKV_PARTS, MINIMAX_H3_RGB_CHANNELS, MINIMAX_H3_VEC4_WIDTH,
    MinimaxH3RunHooks, c_alloc_zeroed, get_tensor, minimax_h3_fill_gaussian, minimax_h3_gpu_wait,
    minimax_h3_gpu_wait_hooks, minimax_h3_hooks_contended, minimax_h3_read_tensor_bytes,
    minimax_h3_should_stop, to_weight_tensor, vec_zeroed,
};

/// Number of channels in MiniMax-H3 image latents.
pub const MINIMAX_H3_VAE_LATENT_CHANNELS: c_int = 24;

/// Spatial compression factor of the VAE in pixels per latent cell.
pub const MINIMAX_H3_VAE_SPATIAL_RATIO: c_int = 16;

/// Maximum number of spatial tiles along one image axis.
pub const MINIMAX_H3_VAE_MAX_TILES: c_int = 64;

/// Number of transformer blocks in the 2D ViT decoder.
const VAE_LAYERS: usize = 24;

/// Hidden width of the 2D ViT decoder residual stream.
const VAE_DIM: c_int = 1024;

/// Number of attention heads per 2D ViT decoder block.
const VAE_HEADS: c_int = 16;

/// Channel width of each 2D ViT decoder attention head.
const VAE_HEAD_DIM: c_int = 64;

/// Inner width of the gated SwiGLU feed-forward network.
const VAE_FFN_INNER: c_int = 4096;

/// Combined QKV projection output width (`3 * VAE_DIM`).
const VAE_QKV_WIDTH: c_int = MINIMAX_H3_QKV_PARTS * VAE_DIM;

/// SwiGLU gate and value projection output width (`2 * VAE_FFN_INNER`).
const VAE_W1_WIDTH: c_int = 2 * VAE_FFN_INNER;

/// Output floats emitted per decoded `16 x 16` RGB patch (`3 * 16 * 16`).
const VAE_PATCH_OUT: c_int =
    MINIMAX_H3_RGB_CHANNELS * MINIMAX_H3_VAE_SPATIAL_RATIO * MINIMAX_H3_VAE_SPATIAL_RATIO;

/// Number of learned register tokens appended after patch tokens.
const VAE_REGISTERS: c_int = 4;

/// Total suffix tokens appended after patch tokens (4 registers plus 1 zero token).
const VAE_SUFFIX_TOKENS: c_int = VAE_REGISTERS + 1;

/// Per-axis inverse frequency count for partial rotary embeddings.
pub(super) const VAE_ROPE_FREQS: usize = 8;

/// Spatial tile side length in pixels.
pub(super) const VAE_TILE_SIZE: c_int = 256;

/// Minimum spatial overlap in pixels between adjacent tiles.
const VAE_TILE_OVERLAP_MIN: c_int = 64;

/// RMSNorm and LayerNorm epsilon for the 2D ViT decoder.
const VAE_NORM_EPS: f32 = 1e-5;

/// Base frequency theta for rotary embeddings.
const VAE_ROPE_THETA: f64 = 100.0;

/// Number of resolution levels in the 3D causal CNN encoder.
const ENC_LEVELS: usize = 6;

/// Number of residual blocks per encoder resolution level.
const ENC_BLOCKS_PER_LEVEL: usize = 2;

/// Number of normalization groups for encoder GroupNorm.
const ENC_GN_GROUPS: c_int = 32;

/// Number of output channels from the encoder (24 mean plus 24 log-variance).
const ENC_MOMENT_CH: c_int = 2 * MINIMAX_H3_VAE_LATENT_CHANNELS;

/// Base channel count produced by the encoder stem convolution.
const ENC_BASE_CH: c_int = 128;

/// Tensor rank of 5D Conv3d weights (`[cout, cin, kt, kh, kw]`).
const ENC_CONV_RANK: c_int = 5;

/// Spatial and temporal side length for pointwise convolutions.
const ENC_CONV_K1: c_int = 1;

/// Spatial and temporal side length for `3 x 3` convolutions.
const ENC_CONV_K3: c_int = 3;

/// Spatial tap count for a `3 x 3` convolution kernel.
const ENC_CONV_TAPS_3X3: usize = (ENC_CONV_K3 * ENC_CONV_K3) as usize;

/// Unit spatial stride.
const ENC_STRIDE_1: c_int = 1;

/// Two-to-one spatial downsampling stride.
const ENC_STRIDE_2: c_int = 2;

/// Zero top/left spatial reflect padding.
const ENC_PAD_0: c_int = 0;

/// One-pixel top/left spatial reflect padding.
const ENC_PAD_1: c_int = 1;

/// GroupNorm epsilon for the 3D causal CNN encoder.
const ENC_GN_EPS: f32 = 1e-6;

/// Lower clamp applied to posterior log-variance during sampling.
const ENC_LOGVAR_MIN: f32 = -30.0;

/// Upper clamp applied to posterior log-variance during sampling.
const ENC_LOGVAR_MAX: f32 = 20.0;

/// Multiplier converting log-variance to log standard deviation (`0.5`).
const ENC_LOGVAR_HALF_SCALE: f32 = 0.5;

/// Fixed PRNG seed for deterministic posterior sampling on image encode.
const ENC_POSTERIOR_SEED: u64 = 42;

/// Count of ping-pong NHWC FP32 activation buffers (`a`, `b`, and `c`).
const ENC_ACTIVATION_BUFFERS: usize = 3;

/// Number of hidden-stream FP32 buffers (`h` and `norm`) in the decode workspace.
const DEC_STREAM_BUFFERS: u64 = 2;

/// Upper cap on FP16 im2col staging elements (`16384 * 1152 = 36 MiB`) per conv strip.
const ENC_IM2COL_MAX_HALFS: usize = 16_384 * 1_152;

/// Lower floor on FP16 im2col staging elements (`256 * 9216`) for deep-level kernels.
const ENC_IM2COL_MIN_HALFS: usize = 256 * 9_216;

/// Output channel width for each of the six encoder levels.
const ENC_CH: [c_int; ENC_LEVELS] = [128, 256, 256, 512, 512, 1024];

/// Spatial downsampling stride at the end of each encoder level.
const ENC_SPACE_DOWN: [c_int; ENC_LEVELS] = [2, 2, 2, 2, 1, 1];

/// Matrix multiplication row tile height matching `minimax_h3_vae.metal`.
const TILE_M: u32 = 64;

/// Matrix multiplication output column tile width matching `minimax_h3_vae.metal`.
const TILE_N: u32 = 64;

/// Threads per threadgroup for cooperative FP16 matrix multiplication and attention.
const MM_THREADS: u32 = 128;

/// Threads per threadgroup for RMSNorm, LayerNorm, and GroupNorm kernels.
const NORM_THREADS: u32 = 256;

/// Threads per threadgroup for the tile embedding kernel.
const EMBED_THREADS: u32 = 256;

/// Threads per threadgroup for QKV split, QK-Norm, and 2D RoPE.
const HEADS_THREADS: u32 = 32;

/// Threads per threadgroup along X for elementwise and im2col kernels.
const ELEM_THREADS: u32 = 32;

/// Threads per threadgroup for flat residual addition.
const ADD_THREADS: u32 = 256;

/// Two-dimensional weight tensor rank for linear projections.
const LINEAR_RANK: c_int = 2;

/// Per-channel latent mean matching the image VAE configuration.
#[allow(clippy::excessive_precision)]
const LATENTS_MEAN: [f32; MINIMAX_H3_VAE_LATENT_CHANNELS as usize] = [
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
];

/// Per-channel latent standard deviation matching the image VAE configuration.
#[allow(clippy::excessive_precision)]
const LATENTS_STD: [f32; MINIMAX_H3_VAE_LATENT_CHANNELS as usize] = [
    1.2223774194717407,
    1.2767263650894165,
    1.6831774711608887,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.9653137922286987,
    1.0569885969161987,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.44988900423049927,
    0.7197399735450745,
    0.6936293244361877,
    2.961095094680786,
    2.7694199085235596,
    3.0496184825897217,
    2.1088054180145264,
    3.276226282119751,
    3.1627357006073,
    2.2816812992095947,
    2.6127843856811523,
];

/// ImageNet per-channel RGB mean.
pub(super) const IMAGENET_MEAN: [f32; MINIMAX_H3_RGB_CHANNELS as usize] = [0.485, 0.456, 0.406];

/// ImageNet per-channel RGB standard deviation.
pub(super) const IMAGENET_STD: [f32; MINIMAX_H3_RGB_CHANNELS as usize] = [0.229, 0.224, 0.225];

/// One axis's spatial tiling plan in pixels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MinimaxH3VaeTilePlan {
    /// Number of tiles along this axis.
    pub count: c_int,
    /// Starting pixel coordinate of each tile.
    pub start: [c_int; MINIMAX_H3_VAE_MAX_TILES as usize],
    /// Pixel length of each tile.
    pub len: [c_int; MINIMAX_H3_VAE_MAX_TILES as usize],
    /// Pixel overlap between tile `i` and tile `i + 1` (`count - 1` entries).
    pub overlap: [c_int; MINIMAX_H3_VAE_MAX_TILES as usize],
}

impl Default for MinimaxH3VaeTilePlan {
    fn default() -> Self {
        Self {
            count: 0,
            start: [0; MINIMAX_H3_VAE_MAX_TILES as usize],
            len: [0; MINIMAX_H3_VAE_MAX_TILES as usize],
            overlap: [0; MINIMAX_H3_VAE_MAX_TILES as usize],
        }
    }
}

const _: () = {
    assert!(size_of::<MinimaxH3VaeTilePlan>() == 772);
    assert!(offset_of!(MinimaxH3VaeTilePlan, count) == 0);
    assert!(offset_of!(MinimaxH3VaeTilePlan, start) == 4);
    assert!(offset_of!(MinimaxH3VaeTilePlan, len) == 260);
    assert!(offset_of!(MinimaxH3VaeTilePlan, overlap) == 516);
};

/// Parameters passed to `minimax_h3_x_f16`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct F16XParam {
    /// Active row count.
    pub m: u32,
    /// Inner column count.
    pub k: u32,
    /// Input row stride in floats.
    pub lda: u32,
}

/// Parameters passed to `minimax_h3_mm_f16`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct F16MMParam {
    /// Active row count.
    pub m: u32,
    /// Output width in floats.
    pub n: u32,
    /// Inner width in halfs.
    pub k: u32,
    /// Output row stride in floats.
    pub ldy: u32,
    /// Non-zero when bias is added.
    pub has_bias: u32,
}

/// Parameters passed to `minimax_h3_rmsnorm`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParam {
    /// Row width in floats.
    n: u32,
    /// Normalization epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_add_scaled`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AddScaledParam {
    /// Row count.
    pub rows: u32,
    /// Channel width per row.
    pub dim: u32,
}

/// Parameters passed to `minimax_h3_swiglu_chunked`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluChunkedParam {
    /// Row count.
    rows: u32,
    /// Output inner width (half of input width).
    inner: u32,
}

/// Parameters passed to `minimax_h3_layernorm`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct LayerNormParam {
    /// Row width in floats.
    pub n: u32,
    /// Normalization epsilon.
    pub eps: f32,
}

/// Parameters passed to `minimax_h3_vae_embed`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VaeEmbedParam {
    /// Tile height in latent cells.
    h_lat: u32,
    /// Tile width in latent cells.
    w_lat: u32,
}

/// Parameters passed to `minimax_h3_vae_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VaeHeadsParam {
    /// Total tokens (patches plus 5 suffix tokens).
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
    /// Tile height in latent cells.
    h_lat: u32,
    /// Tile width in latent cells.
    w_lat: u32,
    /// Per-head non-affine QK RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_vae_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VaeAttendParam {
    /// Total tokens.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
}

/// Parameters passed to `minimax_h3_groupnorm_silu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupNormParam {
    /// Spatial pixel count per tile.
    hw: u32,
    /// Total channel count.
    channels: u32,
    /// Normalization group count.
    groups: u32,
    /// GroupNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_im2col_f16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Im2ColParam {
    /// Input spatial height in pixels.
    in_h: u32,
    /// Input spatial width in pixels.
    in_w: u32,
    /// Input channel count.
    cin: u32,
    /// Output spatial width in pixels.
    out_w: u32,
    /// First output row in this strip.
    out_y0: u32,
    /// Output row count in this strip.
    strip_h: u32,
    /// Spatial kernel side length (1 or 3).
    ksize: u32,
    /// Spatial stride (1 or 2).
    stride: u32,
    /// Top reflect padding in pixels.
    pad_t: u32,
    /// Left reflect padding in pixels.
    pad_l: u32,
    /// Inner column width padded to a multiple of 64.
    k_padded: u32,
}

/// Parameters for slicing the last temporal tap of a 5D FP16 Conv3d weight tensor.
#[repr(C)]
#[derive(Clone, Copy)]
struct EncConvWeightParam {
    /// Source 5D FP16 Conv3d weight tensor `[cout, cin, kt, ksize, ksize]`.
    tensor: Tensor,
    /// Output channel count.
    cout: c_int,
    /// Input channel count.
    cin: c_int,
    /// Temporal kernel size.
    kt: c_int,
    /// Spatial kernel side length.
    ksize: c_int,
    /// Output channels padded to a multiple of 64.
    cout_padded: c_int,
    /// Inner width padded to a multiple of 64.
    k_padded: c_int,
}

/// One single-frame 2D convolution extracted from a causal 3D convolution layer.
struct EncConv {
    /// Padded FP16 weight matrix `[cout_padded, k_padded]` in tap-major NHWC layout.
    w: Buf,
    /// FP32 bias vector `[cout]`.
    bias: Buf,
    /// Input channel count.
    cin: c_int,
    /// Output channel count.
    cout: c_int,
    /// Spatial kernel side length (1 or 3).
    ksize: c_int,
    /// Inner width padded to a multiple of 64.
    k_padded: c_int,
    /// Spatial stride (1 or 2).
    stride: c_int,
    /// Top and left reflect padding (0 or 1).
    pad: c_int,
}

/// Weights for one single-frame encoder residual block.
struct EncResBlock {
    /// Pre-conv1 GroupNorm weight (`FP32`, `cin`).
    norm1_w: Buf,
    /// Pre-conv1 GroupNorm bias (`FP32`, `cin`).
    norm1_b: Buf,
    /// Pre-conv2 GroupNorm weight (`FP32`, `cout`).
    norm2_w: Buf,
    /// Pre-conv2 GroupNorm bias (`FP32`, `cout`).
    norm2_b: Buf,
    /// First `3 x 3` convolution.
    conv1: EncConv,
    /// Second `3 x 3` convolution.
    conv2: EncConv,
    /// Optional `1 x 1` channel-change shortcut convolution.
    shortcut: EncConv,
    /// Non-zero when `cin != cout` and `shortcut` is present.
    has_shortcut: c_int,
}

/// Weights for one encoder resolution level.
struct EncLevel {
    /// Two residual blocks at this resolution.
    blocks: [EncResBlock; ENC_BLOCKS_PER_LEVEL],
    /// Optional stride-2 spatial downsampling convolution.
    downsample: EncConv,
    /// Non-zero when this level downsamples spatially by 2x.
    has_downsample: c_int,
}

/// Byte sizes of the VAE encoder's working buffers for one tile size.
struct EncWorkspaceSizes {
    /// Byte size of one NHWC FP32 activation buffer at `ENC_BASE_CH` channels.
    activation: usize,
    /// Im2col staging capacity in 16-bit half elements.
    im2col_halfs: usize,
}

/// Transient workspace buffers reused across all tiles of one encode call.
#[derive(Default)]
struct EncWorkspace {
    /// First ping-pong NHWC FP32 activation buffer.
    a: Buf,
    /// Second ping-pong NHWC FP32 activation buffer.
    b: Buf,
    /// Third ping-pong NHWC FP32 activation buffer.
    c: Buf,
    /// Padded FP16 im2col staging buffer.
    im2col: Buf,
    /// Capacity of `im2col` in 16-bit half elements.
    im2col_halfs: usize,
}

/// One FP16 linear projection with FP32 bias.
struct F16Lin {
    /// FP16 weight matrix `[n, k]`, sector-aligned.
    w: Buf,
    /// FP32 bias vector `[n]`.
    bias: Buf,
    /// Output width.
    n: c_int,
    /// Inner width.
    k: c_int,
}

/// Weights for one 2D ViT decoder transformer block.
struct VaeBlock {
    /// Pre-attention RMSNorm weight (`FP32`, 1024).
    norm1: Buf,
    /// Pre-FFN RMSNorm weight (`FP32`, 1024).
    norm2: Buf,
    /// Attention residual branch scale (`FP32`, 1024).
    scale1: Buf,
    /// Feed-forward residual branch scale (`FP32`, 1024).
    scale2: Buf,
    /// Head-interleaved QKV projection (`3072 x 1024`).
    to_qkv: F16Lin,
    /// Attention output projection (`1024 x 1024`).
    to_out: F16Lin,
    /// SwiGLU gate and up projection (`8192 x 1024`).
    ff_w1: F16Lin,
    /// SwiGLU down projection (`1024 x 4096`).
    ff_w2: F16Lin,
}

/// Transient workspace buffers reused across all tiles of one decode call.
#[derive(Default)]
struct VaeWorkspace {
    /// Channel-first tile latent input (`24 x max_patches`).
    z_tile: Buf,
    /// Hidden state stream (`max_seq x 1024`).
    h: Buf,
    /// Normalized activation staging (`max_seq x 1024`).
    norm: Buf,
    /// Padded FP16 activation staging (`max_padded x 4096`).
    xh: Buf,
    /// QKV projection output (`max_seq x 3072`).
    qkv: Buf,
    /// Attention output (`max_seq x 1024`).
    attn_out: Buf,
    /// Head-major FP16 queries (`16 x max_padded x 64`).
    qh: Buf,
    /// Head-major FP16 keys (`16 x max_padded x 64`).
    kh: Buf,
    /// Head-major FP16 values (`16 x max_padded x 64`).
    vh: Buf,
    /// FFN gate and up output (`max_seq x 8192`).
    ff_up: Buf,
    /// SwiGLU inner activation (`max_seq x 4096`).
    ff_mid: Buf,
    /// Patch projection output (`max_patches x 768`).
    proj_out: Buf,
}

/// Loaded MiniMax-H3-Image VAE handle.
pub struct MinimaxH3ImageVae {
    /// GPU device handle owning the VAE buffers.
    gpu: *mut Gpu,
    /// Automatic non-evictable slot tracking transient workspace buffers.
    workspace_slot: MemorySlot,
    /// Open safetensors file index for the FP16 VAE checkpoint.
    tensors: *mut TensorIndex,
    /// Full-residence weight group for all 2D ViT decoder weights.
    weights: *mut WeightGroup,
    /// Full-residence weight group for single-frame 3D causal CNN encoder weights.
    enc_weights: *mut WeightGroup,
    /// Decoder `post_quant_conv` weight (`FP32`, `24 x 24`).
    pqc_w: Buf,
    /// Decoder `post_quant_conv` bias (`FP32`, 24).
    pqc_b: Buf,
    /// Decoder `x_embedder` weight (`FP32`, `1024 x 24`).
    emb_w: Buf,
    /// Decoder `x_embedder` bias (`FP32`, 1024).
    emb_b: Buf,
    /// Learned register tokens (`FP32`, `4 x 1024`).
    register_tokens: Buf,
    /// Per-axis 2D RoPE inverse frequencies (`FP32`, 8).
    inv_freq: Buf,
    /// Twenty-four ViT transformer blocks.
    blocks: [VaeBlock; VAE_LAYERS],
    /// Final LayerNorm weight (`FP32`, 1024).
    norm_out_w: Buf,
    /// Final LayerNorm bias (`FP32`, 1024).
    norm_out_b: Buf,
    /// Patch projection from decoder width to `16 x 16` RGB patch outputs.
    proj_out: F16Lin,
    /// Single-frame encoder input convolution (`3 -> 128`).
    enc_conv_in: EncConv,
    /// Six encoder resolution levels.
    enc_levels: [EncLevel; ENC_LEVELS],
    /// Encoder output GroupNorm weight (`FP32`, 1024).
    enc_norm_out_w: Buf,
    /// Encoder output GroupNorm bias (`FP32`, 1024).
    enc_norm_out_b: Buf,
    /// Encoder output convolution (`1024 -> 48`).
    enc_conv_out: EncConv,
    /// Encoder `1 x 1` `quant_conv` projection (`48 -> 48`).
    enc_quant_conv: EncConv,
    /// Compiled `minimax_h3_x_f16` kernel index.
    k_x_f16: c_int,
    /// Compiled `minimax_h3_mm_f16` kernel index.
    k_mm_f16: c_int,
    /// Compiled `minimax_h3_rmsnorm` kernel index.
    k_rmsnorm: c_int,
    /// Compiled `minimax_h3_add_scaled` kernel index.
    k_add_scaled: c_int,
    /// Compiled `minimax_h3_swiglu_chunked` kernel index.
    k_swiglu_chunked: c_int,
    /// Compiled `minimax_h3_layernorm` kernel index.
    k_layernorm: c_int,
    /// Compiled `minimax_h3_vae_embed` kernel index.
    k_embed: c_int,
    /// Compiled `minimax_h3_vae_heads` kernel index.
    k_heads: c_int,
    /// Compiled `minimax_h3_vae_attend` kernel index.
    k_attend: c_int,
    /// Compiled `minimax_h3_add` kernel index.
    k_add: c_int,
    /// Compiled `minimax_h3_groupnorm_silu` kernel index.
    k_groupnorm_silu: c_int,
    /// Compiled `minimax_h3_im2col_f16` kernel index.
    k_im2col_f16: c_int,
}

/// Converts one ImageNet-normalized FP32 pixel channel into a rounded 8-bit sRGB byte.
#[inline]
pub(super) fn finalize_imagenet_pixel(val: f32, channel: usize) -> u8 {
    let unit = (val * IMAGENET_STD[channel] + IMAGENET_MEAN[channel]).clamp(0.0, 1.0);
    (unit * MINIMAX_H3_PIXEL_MAX).round() as u8
}

/// Generates the 8 FP32 per-axis inverse frequencies `100^(-i / 8)` for rotary embeddings.
///
/// # Safety
/// `buffer` must point to a mapped `Buf` holding at least `VAE_ROPE_FREQS` writable `f32` values.
pub(super) unsafe extern "C" fn fill_vae_inv_freq(buffer: *mut Buf, _context: *const c_void) {
    // SAFETY: Caller provides a mapped GPU buffer sized for `VAE_ROPE_FREQS` floats.
    unsafe {
        let out = (*buffer).ptr.cast::<f32>();
        for i in 0..VAE_ROPE_FREQS {
            *out.add(i) = (1.0_f64 / VAE_ROPE_THETA.powf(i as f64 / VAE_ROPE_FREQS as f64)) as f32;
        }
    }
}

/// Extracts the last temporal slice (`t = kt - 1`) of a 5D FP16 Conv3d weight tensor and writes
/// a padded 2D FP16 matrix `[cout_padded, k_padded]` in tap-major NHWC order `(ky, kx, ci)`.
unsafe extern "C" fn fill_enc_conv_weight(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` holds a copied `EncConvWeightParam`; `(*buffer).ptr` holds `out_bytes`.
    unsafe {
        let p = *context.cast::<EncConvWeightParam>();
        let cout = p.cout as usize;
        let cin = p.cin as usize;
        let kt = p.kt as usize;
        let ksize = p.ksize as usize;
        let cout_padded = p.cout_padded as usize;
        let k_padded = p.k_padded as usize;
        let raw_elems = cout * cin * kt * ksize * ksize;
        let mut raw = vec_zeroed(raw_elems, 0u16);
        minimax_h3_read_tensor_bytes(
            p.tensor,
            raw.as_mut_ptr().cast::<c_void>(),
            raw_elems * size_of::<u16>(),
        );
        let out_bytes = cout_padded * k_padded * size_of::<u16>();
        ptr::write_bytes((*buffer).ptr, 0, out_bytes);
        let dst = (*buffer).ptr.cast::<u16>();
        let t_last = kt - 1;
        for co in 0..cout {
            let drow = dst.add(co * k_padded);
            for ci in 0..cin {
                for ky in 0..ksize {
                    for kx in 0..ksize {
                        let sidx = (((co * cin + ci) * kt + t_last) * ksize + ky) * ksize + kx;
                        let didx = (ky * ksize + kx) * cin + ci;
                        *drow.add(didx) = raw[sidx];
                    }
                }
            }
        }
    }
}

/// Registers one single-frame encoder convolution (5D FP16 weight and 1D FP16 bias) into `group`.
#[allow(clippy::too_many_arguments)]
unsafe fn add_enc_conv(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    conv: *mut EncConv,
    cin: c_int,
    cout: c_int,
    ksize: c_int,
    stride: c_int,
    pad: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `conv`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let b = get_tensor(tensors, &format!("{prefix}.bias"));
        let kt = ksize;
        if w.dtype != c_int::from(b'h')
            || w.ndim != ENC_CONV_RANK
            || w.shape[0] != i64::from(cout)
            || w.shape[1] != i64::from(cin)
            || w.shape[2] != i64::from(kt)
            || w.shape[3] != i64::from(ksize)
            || w.shape[4] != i64::from(ksize)
        {
            die_msg(&format!(
                "unexpected encoder conv weight shape for {prefix}"
            ));
        }
        if b.dtype != c_int::from(b'h') || b.ndim != 1 || b.shape[0] != i64::from(cout) {
            die_msg(&format!("unexpected encoder conv bias shape for {prefix}"));
        }
        let cout_padded = (cout as u32).next_multiple_of(TILE_N) as c_int;
        let k_raw = (ksize * ksize * cin) as u32;
        let k_padded = k_raw.next_multiple_of(TILE_N) as c_int;
        (*conv).cin = cin;
        (*conv).cout = cout;
        (*conv).ksize = ksize;
        (*conv).k_padded = k_padded;
        (*conv).stride = stride;
        (*conv).pad = pad;
        let param = EncConvWeightParam {
            tensor: w,
            cout,
            cin,
            kt,
            ksize,
            cout_padded,
            k_padded,
        };
        weight_group_add_generated(
            group,
            &raw mut (*conv).w,
            (cout_padded as usize) * (k_padded as usize) * size_of::<u16>(),
            fill_enc_conv_weight,
            (&raw const param).cast::<c_void>(),
            size_of::<EncConvWeightParam>(),
        );
        weight_group_add_vector(group, &raw mut (*conv).bias, to_weight_tensor(b), 0.0, 0);
    }
}

/// Registers an FP16 linear projection (weight and bias) into `group`.
unsafe fn add_f16_lin(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    lin: *mut F16Lin,
    n: c_int,
    k: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable heap target `lin`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let b = get_tensor(tensors, &format!("{prefix}.bias"));
        if w.dtype != c_int::from(b'h')
            || w.ndim != LINEAR_RANK
            || w.shape[0] != i64::from(n)
            || w.shape[1] != i64::from(k)
        {
            die_msg(&format!("unexpected FP16 weight shape for {prefix}"));
        }
        if b.dtype != c_int::from(b'h') || b.ndim != 1 || b.shape[0] != i64::from(n) {
            die_msg(&format!("unexpected FP16 bias shape for {prefix}"));
        }
        (*lin).n = n;
        (*lin).k = k;
        weight_group_add_tensor(group, &raw mut (*lin).w, to_weight_tensor(w), 1);
        weight_group_add_vector(group, &raw mut (*lin).bias, to_weight_tensor(b), 0.0, 0);
    }
}

/// Computes the spatial tiling plan for an axis of length `input_len` pixels
/// (must be a positive multiple of `MINIMAX_H3_VAE_SPATIAL_RATIO`).
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_image_vae_split_tiles(input_len: c_int) -> MinimaxH3VaeTilePlan {
    if input_len <= 0 || input_len % MINIMAX_H3_VAE_SPATIAL_RATIO != 0 {
        die_msg(&format!(
            "VAE image dimension {input_len} must be a positive multiple of \
             {MINIMAX_H3_VAE_SPATIAL_RATIO}"
        ));
    }
    let mut plan = MinimaxH3VaeTilePlan::default();
    if VAE_TILE_SIZE >= input_len {
        plan.count = 1;
        plan.start[0] = 0;
        plan.len[0] = input_len;
        return plan;
    }
    let mut n = (input_len as u32).div_ceil(VAE_TILE_SIZE as u32) as c_int;
    let remaining;
    loop {
        let rem = VAE_TILE_SIZE * n - VAE_TILE_OVERLAP_MIN * (n - 1) - input_len;
        if rem >= 0 {
            remaining = rem;
            break;
        }
        n += 1;
    }
    if n > MINIMAX_H3_VAE_MAX_TILES {
        die_msg(&format!(
            "VAE image dimension {input_len} needs too many tiles ({n})"
        ));
    }
    let n_u = n as usize;
    plan.count = n;
    for slot in &mut plan.overlap[..n_u - 1] {
        *slot = VAE_TILE_OVERLAP_MIN;
    }
    let units = (remaining / MINIMAX_H3_VAE_SPATIAL_RATIO) as usize;
    for i in 0..units {
        plan.overlap[i % (n_u - 1)] += MINIMAX_H3_VAE_SPATIAL_RATIO;
    }
    plan.start[0] = 0;
    plan.len[0] = VAE_TILE_SIZE;
    for i in 1..n_u {
        plan.start[i] = plan.start[i - 1] + VAE_TILE_SIZE - plan.overlap[i - 1];
        plan.len[i] = VAE_TILE_SIZE;
    }
    plan
}

/// Opens the FP16 VAE safetensors file at `weights_path` and registers decoder
/// and encoder weights in `account` without loading GPU buffers.
///
/// # Safety
/// `gpu` and `account` must point to live objects outliving the returned handle,
/// and `weights_path` must be a valid NUL-terminated filesystem path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    weights_path: *const c_char,
) -> *mut MinimaxH3ImageVae {
    let vae = c_alloc_zeroed(size_of::<MinimaxH3ImageVae>()).cast::<MinimaxH3ImageVae>();
    // SAFETY: `vae` occupies a stable zeroed heap block for intrusive slot and buffer targets.
    unsafe {
        (*vae).gpu = gpu;
        memory_slot_init(
            &raw mut (*vae).workspace_slot,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"minimax-h3-vae-workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        // The workspace counts only its buffers in use, so freed buffers stop counting at once.
        (*vae).workspace_slot.automatic = 1;
        (*vae).tensors = tensor_index_open_file(weights_path);
        (*vae).weights = weight_group_new(gpu, account, c"minimax-h3-image-vae-decoder".as_ptr());
        (*vae).enc_weights =
            weight_group_new(gpu, account, c"minimax-h3-image-vae-encoder".as_ptr());

        (*vae).k_x_f16 = gpu_find_kernel(gpu, c"minimax_h3_x_f16".as_ptr());
        (*vae).k_mm_f16 = gpu_find_kernel(gpu, c"minimax_h3_mm_f16".as_ptr());
        (*vae).k_rmsnorm = gpu_find_kernel(gpu, c"minimax_h3_rmsnorm".as_ptr());
        (*vae).k_add_scaled = gpu_find_kernel(gpu, c"minimax_h3_add_scaled".as_ptr());
        (*vae).k_swiglu_chunked = gpu_find_kernel(gpu, c"minimax_h3_swiglu_chunked".as_ptr());
        (*vae).k_layernorm = gpu_find_kernel(gpu, c"minimax_h3_layernorm".as_ptr());
        (*vae).k_embed = gpu_find_kernel(gpu, c"minimax_h3_vae_embed".as_ptr());
        (*vae).k_heads = gpu_find_kernel(gpu, c"minimax_h3_vae_heads".as_ptr());
        (*vae).k_attend = gpu_find_kernel(gpu, c"minimax_h3_vae_attend".as_ptr());
        (*vae).k_add = gpu_find_kernel(gpu, c"minimax_h3_add".as_ptr());
        (*vae).k_groupnorm_silu = gpu_find_kernel(gpu, c"minimax_h3_groupnorm_silu".as_ptr());
        (*vae).k_im2col_f16 = gpu_find_kernel(gpu, c"minimax_h3_im2col_f16".as_ptr());

        let tensors = (*vae).tensors;
        let dec = (*vae).weights;
        let enc = (*vae).enc_weights;

        // Small embedding matrices and register tokens are stored as FP32 vectors.
        let pqc_w = get_tensor(tensors, "post_quant_conv.weight");
        let pqc_b = get_tensor(tensors, "post_quant_conv.bias");
        let emb_w = get_tensor(tensors, "decoder.x_embedder.weight");
        let emb_b = get_tensor(tensors, "decoder.x_embedder.bias");
        let reg = get_tensor(tensors, "decoder.register_tokens");
        if pqc_w.shape[0] != i64::from(MINIMAX_H3_VAE_LATENT_CHANNELS)
            || pqc_w.shape[1] != i64::from(MINIMAX_H3_VAE_LATENT_CHANNELS)
        {
            die_msg("unexpected post_quant_conv.weight shape");
        }
        if emb_w.shape[0] != i64::from(VAE_DIM)
            || emb_w.shape[1] != i64::from(MINIMAX_H3_VAE_LATENT_CHANNELS)
        {
            die_msg("unexpected decoder.x_embedder.weight shape");
        }
        let expected_reg_bytes =
            (VAE_REGISTERS as u64) * (VAE_DIM as u64) * size_of::<u16>() as u64;
        if reg.size != expected_reg_bytes {
            die_msg("unexpected decoder.register_tokens size");
        }
        weight_group_add_vector(dec, &raw mut (*vae).pqc_w, to_weight_tensor(pqc_w), 0.0, 0);
        weight_group_add_vector(dec, &raw mut (*vae).pqc_b, to_weight_tensor(pqc_b), 0.0, 0);
        weight_group_add_vector(dec, &raw mut (*vae).emb_w, to_weight_tensor(emb_w), 0.0, 0);
        weight_group_add_vector(dec, &raw mut (*vae).emb_b, to_weight_tensor(emb_b), 0.0, 0);
        weight_group_add_vector(
            dec,
            &raw mut (*vae).register_tokens,
            to_weight_tensor(reg),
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

        for i in 0..VAE_LAYERS {
            let b = (&raw mut (*vae).blocks).cast::<VaeBlock>().add(i);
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
            add_f16_lin(
                dec,
                tensors,
                &raw mut (*b).to_qkv,
                VAE_QKV_WIDTH,
                VAE_DIM,
                &format!("decoder.transformer_blocks.{i}.attn.to_qkv"),
            );
            add_f16_lin(
                dec,
                tensors,
                &raw mut (*b).to_out,
                VAE_DIM,
                VAE_DIM,
                &format!("decoder.transformer_blocks.{i}.attn.to_out"),
            );
            add_f16_lin(
                dec,
                tensors,
                &raw mut (*b).ff_w1,
                VAE_W1_WIDTH,
                VAE_DIM,
                &format!("decoder.transformer_blocks.{i}.ff.w1"),
            );
            add_f16_lin(
                dec,
                tensors,
                &raw mut (*b).ff_w2,
                VAE_DIM,
                VAE_FFN_INNER,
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
        add_f16_lin(
            dec,
            tensors,
            &raw mut (*vae).proj_out,
            VAE_PATCH_OUT,
            VAE_DIM,
            "decoder.proj_out",
        );

        // Single-frame 3D causal CNN encoder weights (loaded on demand for edits).
        add_enc_conv(
            enc,
            tensors,
            &raw mut (*vae).enc_conv_in,
            MINIMAX_H3_RGB_CHANNELS,
            ENC_BASE_CH,
            ENC_CONV_K3,
            ENC_STRIDE_1,
            ENC_PAD_1,
            "encoder.conv_in",
        );
        for lv in 0..ENC_LEVELS {
            let el = (&raw mut (*vae).enc_levels).cast::<EncLevel>().add(lv);
            let c_in_lv = if lv == 0 { ENC_CH[0] } else { ENC_CH[lv - 1] };
            let c_out_lv = ENC_CH[lv];
            for bi in 0..ENC_BLOCKS_PER_LEVEL {
                let rb = (&raw mut (*el).blocks).cast::<EncResBlock>().add(bi);
                let cin = if bi == 0 { c_in_lv } else { c_out_lv };
                let cout = c_out_lv;
                weight_group_add_vector(
                    enc,
                    &raw mut (*rb).norm1_w,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm1.weight"),
                    )),
                    0.0,
                    0,
                );
                weight_group_add_vector(
                    enc,
                    &raw mut (*rb).norm1_b,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm1.bias"),
                    )),
                    0.0,
                    0,
                );
                weight_group_add_vector(
                    enc,
                    &raw mut (*rb).norm2_w,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm2.weight"),
                    )),
                    0.0,
                    0,
                );
                weight_group_add_vector(
                    enc,
                    &raw mut (*rb).norm2_b,
                    to_weight_tensor(get_tensor(
                        tensors,
                        &format!("encoder.down.{lv}.block.{bi}.norm2.bias"),
                    )),
                    0.0,
                    0,
                );
                add_enc_conv(
                    enc,
                    tensors,
                    &raw mut (*rb).conv1,
                    cin,
                    cout,
                    ENC_CONV_K3,
                    ENC_STRIDE_1,
                    ENC_PAD_1,
                    &format!("encoder.down.{lv}.block.{bi}.conv1"),
                );
                add_enc_conv(
                    enc,
                    tensors,
                    &raw mut (*rb).conv2,
                    cout,
                    cout,
                    ENC_CONV_K3,
                    ENC_STRIDE_1,
                    ENC_PAD_1,
                    &format!("encoder.down.{lv}.block.{bi}.conv2"),
                );
                (*rb).has_shortcut = c_int::from(cin != cout);
                if (*rb).has_shortcut != 0 {
                    add_enc_conv(
                        enc,
                        tensors,
                        &raw mut (*rb).shortcut,
                        cin,
                        cout,
                        ENC_CONV_K1,
                        ENC_STRIDE_1,
                        ENC_PAD_0,
                        &format!("encoder.down.{lv}.block.{bi}.nin_shortcut"),
                    );
                }
            }
            (*el).has_downsample = c_int::from(ENC_SPACE_DOWN[lv] > 1);
            if (*el).has_downsample != 0 {
                add_enc_conv(
                    enc,
                    tensors,
                    &raw mut (*el).downsample,
                    c_out_lv,
                    c_out_lv,
                    ENC_CONV_K3,
                    ENC_STRIDE_2,
                    ENC_PAD_0,
                    &format!("encoder.down.{lv}.downsample.conv"),
                );
            }
        }
        weight_group_add_vector(
            enc,
            &raw mut (*vae).enc_norm_out_w,
            to_weight_tensor(get_tensor(tensors, "encoder.norm_out.weight")),
            0.0,
            0,
        );
        weight_group_add_vector(
            enc,
            &raw mut (*vae).enc_norm_out_b,
            to_weight_tensor(get_tensor(tensors, "encoder.norm_out.bias")),
            0.0,
            0,
        );
        add_enc_conv(
            enc,
            tensors,
            &raw mut (*vae).enc_conv_out,
            ENC_CH[ENC_LEVELS - 1],
            ENC_MOMENT_CH,
            ENC_CONV_K3,
            ENC_STRIDE_1,
            ENC_PAD_1,
            "encoder.conv_out",
        );
        add_enc_conv(
            enc,
            tensors,
            &raw mut (*vae).enc_quant_conv,
            ENC_MOMENT_CH,
            ENC_MOMENT_CH,
            ENC_CONV_K1,
            ENC_STRIDE_1,
            ENC_PAD_0,
            "quant_conv",
        );
    }
    vae
}

/// Frees the VAE handle, its weight groups, its workspace slot, and its open safetensors file.
///
/// # Safety
/// `vae` must be null or a pointer returned by [`minimax_h3_image_vae_open`] with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_close(vae: *mut MinimaxH3ImageVae) {
    if vae.is_null() {
        return;
    }
    // SAFETY: Reclaims owned weight groups, slot, tensor index, and heap block once.
    unsafe {
        weight_group_free((*vae).enc_weights);
        weight_group_free((*vae).weights);
        memory_slot_remove(&raw mut (*vae).workspace_slot);
        tensor_index_close((*vae).tensors);
        libc::free(vae.cast::<c_void>());
    }
}

/// Returns the open safetensors index shared with the VAE encoder.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_tensors(
    vae: *const MinimaxH3ImageVae,
) -> *const TensorIndex {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).tensors }
}

/// Returns the VAE's GPU handle.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_gpu(vae: *const MinimaxH3ImageVae) -> *mut Gpu {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).gpu }
}

/// Returns the VAE decoder's weight group.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_weights(
    vae: *mut MinimaxH3ImageVae,
) -> *mut WeightGroup {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).weights }
}

/// Returns the GPU bytes required to keep the VAE decoder weights resident.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_required_bytes(vae: *const MinimaxH3ImageVae) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_required_bytes((*vae).weights) }
}

/// Returns the GPU bytes currently resident for the VAE decoder weights.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_resident_bytes(vae: *const MinimaxH3ImageVae) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_resident_bytes((*vae).weights) }
}

/// Loads the VAE decoder weights into GPU memory if not already resident.
/// Returns `1` on success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_load(vae: *mut MinimaxH3ImageVae) -> c_int {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_load((*vae).weights) }
}

/// Returns the VAE encoder's weight group.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_encoder_weights(
    vae: *mut MinimaxH3ImageVae,
) -> *mut WeightGroup {
    // SAFETY: Caller provides a live handle.
    unsafe { (*vae).enc_weights }
}

/// Returns the GPU bytes required to keep the VAE encoder weights resident.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_encoder_required_bytes(
    vae: *const MinimaxH3ImageVae,
) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_required_bytes((*vae).enc_weights) }
}

/// Returns the GPU bytes currently resident for the VAE encoder weights.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_encoder_resident_bytes(
    vae: *const MinimaxH3ImageVae,
) -> u64 {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_resident_bytes((*vae).enc_weights) }
}

/// Loads the single-frame VAE encoder weights into GPU memory if not already resident.
/// Returns `1` on success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_load_encoder(vae: *mut MinimaxH3ImageVae) -> c_int {
    // SAFETY: Caller provides a live handle.
    unsafe { weight_group_load((*vae).enc_weights) }
}

/// Frees all transient GPU buffers of a decode workspace.
unsafe fn free_vae_workspace(ws: *mut VaeWorkspace) {
    // SAFETY: Each `Buf` descriptor is freed once and cleared by `gpu_free`.
    unsafe {
        gpu_free(&raw mut (*ws).proj_out);
        gpu_free(&raw mut (*ws).ff_mid);
        gpu_free(&raw mut (*ws).ff_up);
        gpu_free(&raw mut (*ws).vh);
        gpu_free(&raw mut (*ws).kh);
        gpu_free(&raw mut (*ws).qh);
        gpu_free(&raw mut (*ws).attn_out);
        gpu_free(&raw mut (*ws).qkv);
        gpu_free(&raw mut (*ws).xh);
        gpu_free(&raw mut (*ws).norm);
        gpu_free(&raw mut (*ws).h);
        gpu_free(&raw mut (*ws).z_tile);
    }
}

/// Returns the GPU workspace bytes needed to decode one full spatial tile.
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_image_vae_workspace_bytes() -> u64 {
    let tile_cells = (VAE_TILE_SIZE / MINIMAX_H3_VAE_SPATIAL_RATIO) as u64;
    let max_patches = tile_cells * tile_cells;
    let max_seq = max_patches + VAE_SUFFIX_TOKENS as u64;
    let max_padded = max_seq.next_multiple_of(u64::from(TILE_M));
    let f32_bytes = size_of::<f32>() as u64;
    let f16_bytes = size_of::<u16>() as u64;
    let mut bytes = 0u64;
    bytes += (MINIMAX_H3_VAE_LATENT_CHANNELS as u64) * max_patches * f32_bytes;
    bytes += DEC_STREAM_BUFFERS * max_seq * (VAE_DIM as u64) * f32_bytes;
    bytes += max_padded * (VAE_FFN_INNER as u64) * f16_bytes;
    bytes += max_seq * (VAE_QKV_WIDTH as u64) * f32_bytes;
    bytes += max_seq * (VAE_DIM as u64) * f32_bytes;
    bytes += (MINIMAX_H3_QKV_PARTS as u64)
        * (VAE_HEADS as u64)
        * max_padded
        * (VAE_HEAD_DIM as u64)
        * f16_bytes;
    bytes += max_seq * (VAE_W1_WIDTH as u64) * f32_bytes;
    bytes += max_seq * (VAE_FFN_INNER as u64) * f32_bytes;
    bytes += max_patches * (VAE_PATCH_OUT as u64) * f32_bytes;
    bytes
}

/// Allocates transient GPU buffers large enough for `max_patches` latent cells.
unsafe fn alloc_vae_workspace(
    vae: *mut MinimaxH3ImageVae,
    max_patches: c_int,
    ws: *mut VaeWorkspace,
) -> bool {
    // SAFETY: Caller supplies a live `vae` and writable `ws`.
    unsafe {
        *ws = VaeWorkspace::default();
        let max_patches_u = max_patches as usize;
        let max_seq = (max_patches + VAE_SUFFIX_TOKENS) as usize;
        let max_padded = (max_seq as u32).next_multiple_of(TILE_M) as usize;
        let gpu = (*vae).gpu;
        let slot = &raw mut (*vae).workspace_slot;
        let head_bytes =
            (VAE_HEADS as usize) * max_padded * (VAE_HEAD_DIM as usize) * size_of::<u16>();
        (*ws).z_tile = gpu_try_alloc_required(
            gpu,
            slot,
            (MINIMAX_H3_VAE_LATENT_CHANNELS as usize) * max_patches_u * size_of::<f32>(),
        );
        (*ws).h =
            gpu_try_alloc_required(gpu, slot, max_seq * (VAE_DIM as usize) * size_of::<f32>());
        (*ws).norm =
            gpu_try_alloc_required(gpu, slot, max_seq * (VAE_DIM as usize) * size_of::<f32>());
        (*ws).xh = gpu_try_alloc_required(
            gpu,
            slot,
            max_padded * (VAE_FFN_INNER as usize) * size_of::<u16>(),
        );
        (*ws).qkv = gpu_try_alloc_required(
            gpu,
            slot,
            max_seq * (VAE_QKV_WIDTH as usize) * size_of::<f32>(),
        );
        (*ws).attn_out =
            gpu_try_alloc_required(gpu, slot, max_seq * (VAE_DIM as usize) * size_of::<f32>());
        (*ws).qh = gpu_try_alloc_required(gpu, slot, head_bytes);
        (*ws).kh = gpu_try_alloc_required(gpu, slot, head_bytes);
        (*ws).vh = gpu_try_alloc_required(gpu, slot, head_bytes);
        (*ws).ff_up = gpu_try_alloc_required(
            gpu,
            slot,
            max_seq * (VAE_W1_WIDTH as usize) * size_of::<f32>(),
        );
        (*ws).ff_mid = gpu_try_alloc_required(
            gpu,
            slot,
            max_seq * (VAE_FFN_INNER as usize) * size_of::<f32>(),
        );
        (*ws).proj_out = gpu_try_alloc_required(
            gpu,
            slot,
            max_patches_u * (VAE_PATCH_OUT as usize) * size_of::<f32>(),
        );
        if !(*ws).z_tile.is_valid()
            || !(*ws).h.is_valid()
            || !(*ws).norm.is_valid()
            || !(*ws).xh.is_valid()
            || !(*ws).qkv.is_valid()
            || !(*ws).attn_out.is_valid()
            || !(*ws).qh.is_valid()
            || !(*ws).kh.is_valid()
            || !(*ws).vh.is_valid()
            || !(*ws).ff_up.is_valid()
            || !(*ws).ff_mid.is_valid()
            || !(*ws).proj_out.is_valid()
        {
            free_vae_workspace(ws);
            return false;
        }
        true
    }
}

/// Encodes FP32 `x` into padded FP16 `xh`, then runs native FP16 matmul with bias into `y`.
unsafe fn run_f16_linear(
    vae: *const MinimaxH3ImageVae,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    xh: *const Buf,
    lin: *const F16Lin,
    y: *const Buf,
    rows: c_int,
) {
    // SAFETY: Caller supplies an active command buffer and sized GPU buffers.
    unsafe {
        let rows_u = rows as u32;
        let n_u = (*lin).n as u32;
        let k_u = (*lin).k as u32;
        let padded = rows_u.next_multiple_of(TILE_M);
        let xp = F16XParam {
            m: rows_u,
            k: k_u,
            lda: k_u,
        };
        gpu_select_kernel(cmd, (*vae).k_x_f16);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, xh, 0);
        gpu_copy_bytes(
            cmd,
            2,
            (&raw const xp).cast::<c_void>(),
            size_of::<F16XParam>(),
        );
        gpu_run_kernel(
            cmd,
            (k_u / MINIMAX_H3_VEC4_WIDTH).div_ceil(ELEM_THREADS),
            padded,
            1,
            ELEM_THREADS,
            1,
            1,
        );

        let mp = F16MMParam {
            m: rows_u,
            n: n_u,
            k: k_u,
            ldy: n_u,
            has_bias: 1,
        };
        gpu_select_kernel(cmd, (*vae).k_mm_f16);
        gpu_bind_buffer(cmd, 0, &raw const (*lin).w, 0);
        gpu_bind_buffer(cmd, 1, xh, 0);
        gpu_bind_buffer(cmd, 2, &raw const (*lin).bias, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const mp).cast::<c_void>(),
            size_of::<F16MMParam>(),
        );
        gpu_run_kernel(
            cmd,
            n_u.div_ceil(TILE_N),
            padded / TILE_M,
            1,
            MM_THREADS,
            1,
            1,
        );
    }
}

/// Runs the 24-layer 2D ViT decoder on one tile already copied into `ws.z_tile`,
/// and unpatchifies the result into channel-first FP32 `tile_out` (`[3, tile_h, tile_w]`).
unsafe fn decode_one_tile(
    vae: *mut MinimaxH3ImageVae,
    ws: *const VaeWorkspace,
    h_lat: c_int,
    w_lat: c_int,
    tile_out: &mut [f32],
    hooks: *const MinimaxH3RunHooks,
) {
    let patches = h_lat * w_lat;
    let seq = patches + VAE_SUFFIX_TOKENS;
    let seq_u = seq as u32;
    let padded = seq_u.next_multiple_of(TILE_M);

    // SAFETY: Caller holds pinned loaded decoder weights and sized `ws` buffers.
    unsafe {
        let mut cmd = gpu_begin((*vae).gpu);
        let ep = VaeEmbedParam {
            h_lat: h_lat as u32,
            w_lat: w_lat as u32,
        };
        gpu_select_kernel(&raw mut cmd, (*vae).k_embed);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).z_tile, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vae).pqc_w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const (*vae).pqc_b, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const (*vae).emb_w, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const (*vae).emb_b, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const (*vae).register_tokens, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const (*ws).h, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            7,
            (&raw const ep).cast::<c_void>(),
            size_of::<VaeEmbedParam>(),
        );
        gpu_run_kernel(&raw mut cmd, seq_u, 1, 1, EMBED_THREADS, 1, 1);

        let np = RmsNormParam {
            n: VAE_DIM as u32,
            eps: VAE_NORM_EPS,
        };
        let sp = AddScaledParam {
            rows: seq_u,
            dim: VAE_DIM as u32,
        };
        let swp = SwigluChunkedParam {
            rows: seq_u,
            inner: VAE_FFN_INNER as u32,
        };
        let hp = VaeHeadsParam {
            rows: seq_u,
            padded,
            h_lat: h_lat as u32,
            w_lat: w_lat as u32,
            eps: VAE_NORM_EPS,
        };
        let ap = VaeAttendParam {
            rows: seq_u,
            padded,
        };

        for i in 0..VAE_LAYERS {
            let b = (&raw const (*vae).blocks).cast::<VaeBlock>().add(i);

            // Attention branch: norm1 -> QKV -> QK-Norm + 2D RoPE -> attention -> to_out.
            gpu_select_kernel(&raw mut cmd, (*vae).k_rmsnorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm1, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const np).cast::<c_void>(),
                size_of::<RmsNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, seq_u, 1, 1, NORM_THREADS, 1, 1);

            run_f16_linear(
                vae,
                &raw mut cmd,
                &raw const (*ws).norm,
                &raw const (*ws).xh,
                &raw const (*b).to_qkv,
                &raw const (*ws).qkv,
                seq,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).qkv, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*vae).inv_freq, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).qh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).kh, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*ws).vh, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const hp).cast::<c_void>(),
                size_of::<VaeHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (MINIMAX_H3_QKV_PARTS * VAE_HEADS) as u32,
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
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*ws).attn_out, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<VaeAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (padded / TILE_M) * (VAE_HEADS as u32),
                1,
                1,
                MM_THREADS,
                1,
                1,
            );

            run_f16_linear(
                vae,
                &raw mut cmd,
                &raw const (*ws).attn_out,
                &raw const (*ws).xh,
                &raw const (*b).to_out,
                &raw const (*ws).norm,
                seq,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_add_scaled);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).scale1, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const sp).cast::<c_void>(),
                size_of::<AddScaledParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (VAE_DIM as u32) / ELEM_THREADS,
                seq_u,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            // Feed-forward branch: norm2 -> w1 -> SwiGLU -> w2 -> scaled residual add.
            gpu_select_kernel(&raw mut cmd, (*vae).k_rmsnorm);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*b).norm2, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*ws).norm, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const np).cast::<c_void>(),
                size_of::<RmsNormParam>(),
            );
            gpu_run_kernel(&raw mut cmd, seq_u, 1, 1, NORM_THREADS, 1, 1);

            run_f16_linear(
                vae,
                &raw mut cmd,
                &raw const (*ws).norm,
                &raw const (*ws).xh,
                &raw const (*b).ff_w1,
                &raw const (*ws).ff_up,
                seq,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_swiglu_chunked);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).ff_up, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).ff_mid, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const swp).cast::<c_void>(),
                size_of::<SwigluChunkedParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (VAE_FFN_INNER as u32) / ELEM_THREADS,
                seq_u,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            run_f16_linear(
                vae,
                &raw mut cmd,
                &raw const (*ws).ff_mid,
                &raw const (*ws).xh,
                &raw const (*b).ff_w2,
                &raw const (*ws).norm,
                seq,
            );

            gpu_select_kernel(&raw mut cmd, (*vae).k_add_scaled);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const (*ws).h, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const (*ws).norm, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const (*b).scale2, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const sp).cast::<c_void>(),
                size_of::<AddScaledParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (VAE_DIM as u32) / ELEM_THREADS,
                seq_u,
                1,
                ELEM_THREADS,
                1,
                1,
            );
        }

        // Final LayerNorm and proj_out on the patch tokens (suffix tokens dropped).
        let lnp = LayerNormParam {
            n: VAE_DIM as u32,
            eps: VAE_NORM_EPS,
        };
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
        gpu_run_kernel(&raw mut cmd, patches as u32, 1, 1, NORM_THREADS, 1, 1);

        run_f16_linear(
            vae,
            &raw mut cmd,
            &raw const (*ws).norm,
            &raw const (*ws).xh,
            &raw const (*vae).proj_out,
            &raw const (*ws).proj_out,
            patches,
        );

        let cb = cmd.number;
        gpu_commit(&raw mut cmd);
        minimax_h3_gpu_wait_hooks((*vae).gpu, cb, hooks);

        // Unpatchify `[h_lat * w_lat, 3 * 16 * 16]` -> `[3, h_lat * 16, w_lat * 16]`.
        let src = core::slice::from_raw_parts(
            (*ws).proj_out.ptr.cast::<f32>(),
            (patches as usize) * (VAE_PATCH_OUT as usize),
        );
        let p = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
        let h_u = h_lat as usize;
        let w_u = w_lat as usize;
        let tile_h = h_u * p;
        let tile_w = w_u * p;
        let plane = tile_h * tile_w;
        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let patch_out = VAE_PATCH_OUT as usize;
        for py in 0..h_u {
            for px in 0..w_u {
                let tok = &src[(py * w_u + px) * patch_out..];
                for c in 0..rgb_ch {
                    let dst_base = c * plane;
                    for ly in 0..p {
                        let dst_off = dst_base + (py * p + ly) * tile_w + px * p;
                        let src_off = (c * p + ly) * p;
                        tile_out[dst_off..dst_off + p].copy_from_slice(&tok[src_off..src_off + p]);
                    }
                }
            }
        }
    }
}

/// Decodes normalized channel-first FP32 latents `[24, h_lat, w_lat]` into
/// interleaved 8-bit sRGB pixels `[h_lat * 16, w_lat * 16, 3]` in `out_rgb`.
/// Returns `1` on success or `0` on failure or cancellation.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`], `latents` must hold
/// `24 * h_lat * w_lat` readable `f32` values, `out_rgb` must hold
/// `(h_lat * 16) * (w_lat * 16) * 3` writable bytes, and `hooks` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_decode(
    vae: *mut MinimaxH3ImageVae,
    latents: *const f32,
    h_lat: c_int,
    w_lat: c_int,
    out_rgb: *mut u8,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if h_lat <= 0 || w_lat <= 0 || latents.is_null() || out_rgb.is_null() {
        die_msg("invalid VAE decode arguments");
    }
    // SAFETY: Caller supplies valid `vae`, `latents`, `out_rgb`, and nullable `hooks`.
    unsafe {
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }
        if minimax_h3_image_vae_load(vae) == 0 {
            return 0;
        }

        let height = h_lat * MINIMAX_H3_VAE_SPATIAL_RATIO;
        let width = w_lat * MINIMAX_H3_VAE_SPATIAL_RATIO;
        let y_plan = minimax_h3_image_vae_split_tiles(height);
        let x_plan = minimax_h3_image_vae_split_tiles(width);
        let y_count = y_plan.count as usize;
        let x_count = x_plan.count as usize;

        let mut max_tile_h_lat = 0;
        for &len in &y_plan.len[..y_count] {
            max_tile_h_lat = max_tile_h_lat.max(len / MINIMAX_H3_VAE_SPATIAL_RATIO);
        }
        let mut max_tile_w_lat = 0;
        for &len in &x_plan.len[..x_count] {
            max_tile_w_lat = max_tile_w_lat.max(len / MINIMAX_H3_VAE_SPATIAL_RATIO);
        }

        let wslot = weight_group_slot((*vae).weights);
        let was_pinned = (*wslot).pins;
        memory_pin(wslot, 1);
        let mut ws = VaeWorkspace::default();
        if !alloc_vae_workspace(vae, max_tile_h_lat * max_tile_w_lat, &raw mut ws) {
            memory_pin(wslot, was_pinned as c_int);
            return 0;
        }

        let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
        let lat_ch = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
        let ratio = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
        let height_u = height as usize;
        let width_u = width as usize;
        let h_lat_u = h_lat as usize;
        let w_lat_u = w_lat as usize;
        let canvas_plane = height_u * width_u;
        let mut canvas = vec_zeroed(rgb_ch * canvas_plane, 0.0_f32);
        let max_tile_px = (max_tile_h_lat as usize * ratio) * (max_tile_w_lat as usize * ratio);
        let mut tile = vec_zeroed(rgb_ch * max_tile_px, 0.0_f32);
        let mut strip: Vec<f32> = Vec::new();
        let mut left_tail: Vec<f32> = Vec::new();

        let mut out_y = 0usize;
        let mut stopped = false;
        let lat_plane = h_lat_u * w_lat_u;
        for i in 0..y_count {
            if stopped {
                break;
            }
            let ty_lat = y_plan.start[i] as usize / ratio;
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
            let mut new_strip = if ov_bot > 0 {
                vec_zeroed(rgb_ch * ov_bot * width_u, 0.0_f32)
            } else {
                Vec::new()
            };

            let mut out_x = 0usize;
            let keep_h = tile_h - ov_bot;
            for j in 0..x_count {
                if minimax_h3_should_stop(hooks) != 0 {
                    stopped = true;
                    break;
                }
                let tx_lat = x_plan.start[j] as usize / ratio;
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

                // Copy and denormalize the tile's 24-channel latents into `ws.z_tile`.
                let z_dst = ws.z_tile.ptr.cast::<f32>();
                let tile_lat_plane = th_lat * tw_lat;
                for c in 0..lat_ch {
                    let mean = LATENTS_MEAN[c];
                    let std = LATENTS_STD[c];
                    let src_c = latents.add(c * lat_plane);
                    let dst_c = z_dst.add(c * tile_lat_plane);
                    for y in 0..th_lat {
                        let srow = src_c.add((ty_lat + y) * w_lat_u + tx_lat);
                        let drow = dst_c.add(y * tw_lat);
                        for x in 0..tw_lat {
                            *drow.add(x) = *srow.add(x) * std + mean;
                        }
                    }
                }

                decode_one_tile(
                    vae,
                    &raw const ws,
                    th_lat as c_int,
                    tw_lat as c_int,
                    &mut tile,
                    hooks,
                );

                let tile_plane = tile_h * tile_w;
                // Vertical linear ramp blend with the previous tile row's bottom strip.
                if ov_top > 0 {
                    let strip_plane = ov_top * width_u;
                    let x_start = x_plan.start[j] as usize;
                    for c in 0..rgb_ch {
                        let tp = c * tile_plane;
                        let sp = c * strip_plane;
                        for y in 0..ov_top {
                            let wb = (y as f32) / (ov_top as f32);
                            let wa = 1.0 - wb;
                            let trow = &mut tile[tp + y * tile_w..tp + (y + 1) * tile_w];
                            let srow = &strip[sp + y * width_u + x_start..];
                            for x in 0..tile_w {
                                trow[x] = srow[x] * wa + trow[x] * wb;
                            }
                        }
                    }
                }

                // Horizontal linear ramp blend with the previous tile's right edge.
                if ov_left > 0 {
                    let tail_plane = tile_h * ov_left;
                    for c in 0..rgb_ch {
                        let tp = c * tile_plane;
                        let lp = c * tail_plane;
                        for y in 0..tile_h {
                            let trow = &mut tile[tp + y * tile_w..];
                            let lrow = &left_tail[lp + y * ov_left..];
                            for x in 0..ov_left {
                                let wb = (x as f32) / (ov_left as f32);
                                let wa = 1.0 - wb;
                                trow[x] = lrow[x] * wa + trow[x] * wb;
                            }
                        }
                    }
                }

                left_tail.clear();
                if ov_right > 0 {
                    let tail_plane = tile_h * ov_right;
                    left_tail = vec_zeroed(rgb_ch * tail_plane, 0.0_f32);
                    for c in 0..rgb_ch {
                        let tp = c * tile_plane;
                        let lp = c * tail_plane;
                        for y in 0..tile_h {
                            let src_off = tp + y * tile_w + (tile_w - ov_right);
                            let dst_off = lp + y * ov_right;
                            left_tail[dst_off..dst_off + ov_right]
                                .copy_from_slice(&tile[src_off..src_off + ov_right]);
                        }
                    }
                }

                let keep_w = tile_w - ov_right;
                if ov_bot > 0 {
                    let strip_plane = ov_bot * width_u;
                    for c in 0..rgb_ch {
                        let tp = c * tile_plane;
                        let np = c * strip_plane;
                        for y in 0..ov_bot {
                            let src_off = tp + (keep_h + y) * tile_w;
                            let dst_off = np + y * width_u + out_x;
                            new_strip[dst_off..dst_off + keep_w]
                                .copy_from_slice(&tile[src_off..src_off + keep_w]);
                        }
                    }
                }

                for c in 0..rgb_ch {
                    let tp = c * tile_plane;
                    let cp = c * canvas_plane;
                    for y in 0..keep_h {
                        let src_off = tp + y * tile_w;
                        let dst_off = cp + (out_y + y) * width_u + out_x;
                        canvas[dst_off..dst_off + keep_w]
                            .copy_from_slice(&tile[src_off..src_off + keep_w]);
                    }
                }
                out_x += keep_w;
            }

            left_tail.clear();
            strip = new_strip;
            out_y += keep_h;
        }

        free_vae_workspace(&raw mut ws);
        memory_pin(wslot, was_pinned as c_int);
        memory_touch(wslot);
        if stopped {
            return 0;
        }

        // Finalize ImageNet-normalized FP32 canvas to 8-bit interleaved RGB pixels.
        for idx in 0..canvas_plane {
            let px = out_rgb.add(idx * rgb_ch);
            for c in 0..rgb_ch {
                *px.add(c) = finalize_imagenet_pixel(canvas[c * canvas_plane + idx], c);
            }
        }
        1
    }
}

/// Frees all transient GPU buffers of an encoder workspace.
unsafe fn free_enc_workspace(ws: *mut EncWorkspace) {
    // SAFETY: Each `Buf` descriptor is freed once and cleared by `gpu_free`.
    unsafe {
        gpu_free(&raw mut (*ws).im2col);
        gpu_free(&raw mut (*ws).c);
        gpu_free(&raw mut (*ws).b);
        gpu_free(&raw mut (*ws).a);
    }
}

/// Returns the byte sizes of the working buffers for tiles up to `max_tile_h` by `max_tile_w`.
fn enc_workspace_sizes(max_tile_h: c_int, max_tile_w: c_int) -> EncWorkspaceSizes {
    let pixels = (max_tile_h as usize) * (max_tile_w as usize);
    let halfs = (pixels * ENC_CONV_TAPS_3X3 * (ENC_BASE_CH as usize))
        .clamp(ENC_IM2COL_MIN_HALFS, ENC_IM2COL_MAX_HALFS);
    EncWorkspaceSizes {
        activation: pixels * (ENC_BASE_CH as usize) * size_of::<f32>(),
        im2col_halfs: halfs,
    }
}

/// Returns the longest tile pixel length inside `plan`.
fn longest_tile(plan: &MinimaxH3VaeTilePlan) -> c_int {
    let mut longest = 0;
    for &len in &plan.len[..plan.count as usize] {
        longest = longest.max(len);
    }
    longest
}

/// Returns the GPU workspace bytes held while encoding a `width` by `height` image
/// (positive multiples of 16).
#[unsafe(no_mangle)]
pub extern "C" fn minimax_h3_image_vae_encoder_workspace_bytes(width: c_int, height: c_int) -> u64 {
    let y_plan = minimax_h3_image_vae_split_tiles(height);
    let x_plan = minimax_h3_image_vae_split_tiles(width);
    let sizes = enc_workspace_sizes(longest_tile(&y_plan), longest_tile(&x_plan));
    (ENC_ACTIVATION_BUFFERS * sizes.activation + sizes.im2col_halfs * size_of::<u16>()) as u64
}

/// Allocates transient GPU buffers for encoder tiles up to `max_tile_h` by `max_tile_w`.
unsafe fn alloc_enc_workspace(
    vae: *mut MinimaxH3ImageVae,
    max_tile_h: c_int,
    max_tile_w: c_int,
    ws: *mut EncWorkspace,
) -> bool {
    // SAFETY: Caller supplies a live `vae` and writable `ws`.
    unsafe {
        *ws = EncWorkspace::default();
        let sizes = enc_workspace_sizes(max_tile_h, max_tile_w);
        (*ws).im2col_halfs = sizes.im2col_halfs;

        let gpu = (*vae).gpu;
        let slot = &raw mut (*vae).workspace_slot;
        (*ws).a = gpu_try_alloc_required(gpu, slot, sizes.activation);
        (*ws).b = gpu_try_alloc_required(gpu, slot, sizes.activation);
        (*ws).c = gpu_try_alloc_required(gpu, slot, sizes.activation);
        (*ws).im2col = gpu_try_alloc_required(gpu, slot, sizes.im2col_halfs * size_of::<u16>());
        if !(*ws).a.is_valid()
            || !(*ws).b.is_valid()
            || !(*ws).c.is_valid()
            || !(*ws).im2col.is_valid()
        {
            free_enc_workspace(ws);
            return false;
        }
        true
    }
}

/// Encodes fused NHWC `GroupNorm(32, channels, eps = 1e-6) + SiLU`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_enc_gn_silu(
    vae: *const MinimaxH3ImageVae,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    w: *const Buf,
    b: *const Buf,
    y: *const Buf,
    h: c_int,
    w_px: c_int,
    channels: c_int,
) {
    // SAFETY: Caller supplies an active command buffer and sized GPU buffers.
    unsafe {
        let p = GroupNormParam {
            hw: (h * w_px) as u32,
            channels: channels as u32,
            groups: ENC_GN_GROUPS as u32,
            eps: ENC_GN_EPS,
        };
        gpu_select_kernel(cmd, (*vae).k_groupnorm_silu);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, w, 0);
        gpu_bind_buffer(cmd, 2, b, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const p).cast::<c_void>(),
            size_of::<GroupNormParam>(),
        );
        gpu_run_kernel(cmd, ENC_GN_GROUPS as u32, 1, 1, NORM_THREADS, 1, 1);
    }
}

/// Encodes a single-frame 2D convolution via strip-chunked FP16 im2col and matmul.
#[allow(clippy::too_many_arguments)]
unsafe fn run_enc_conv(
    vae: *const MinimaxH3ImageVae,
    cmd: *mut GpuCommandBuffer,
    ws: *const EncWorkspace,
    x: *const Buf,
    conv: *const EncConv,
    y: *const Buf,
    in_h: c_int,
    in_w: c_int,
) {
    // SAFETY: Caller supplies an active command buffer and sized workspace/weight buffers.
    unsafe {
        let stride = (*conv).stride;
        let out_h = in_h / stride;
        let out_w = in_w / stride;
        let k_padded = (*conv).k_padded as usize;
        let max_rows = (*ws).im2col_halfs / k_padded;
        let tile_m_u = TILE_M as usize;
        let max_padded_rows = (max_rows / tile_m_u) * tile_m_u;
        let strip_h = ((max_padded_rows / (out_w as usize)) as c_int).clamp(1, out_h.max(1));

        let mut y0 = 0;
        while y0 < out_h {
            let sh = (out_h - y0).min(strip_h);
            let m = (sh * out_w) as u32;
            let padded_m = m.next_multiple_of(TILE_M);
            let ip = Im2ColParam {
                in_h: in_h as u32,
                in_w: in_w as u32,
                cin: (*conv).cin as u32,
                out_w: out_w as u32,
                out_y0: y0 as u32,
                strip_h: sh as u32,
                ksize: (*conv).ksize as u32,
                stride: stride as u32,
                pad_t: (*conv).pad as u32,
                pad_l: (*conv).pad as u32,
                k_padded: (*conv).k_padded as u32,
            };
            gpu_select_kernel(cmd, (*vae).k_im2col_f16);
            gpu_bind_buffer(cmd, 0, x, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*ws).im2col, 0);
            gpu_copy_bytes(
                cmd,
                2,
                (&raw const ip).cast::<c_void>(),
                size_of::<Im2ColParam>(),
            );
            gpu_run_kernel(
                cmd,
                ((*conv).k_padded as u32).div_ceil(ELEM_THREADS),
                padded_m,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            let mp = F16MMParam {
                m,
                n: (*conv).cout as u32,
                k: (*conv).k_padded as u32,
                ldy: (*conv).cout as u32,
                has_bias: 1,
            };
            let y_off =
                (y0 as usize) * (out_w as usize) * ((*conv).cout as usize) * size_of::<f32>();
            gpu_select_kernel(cmd, (*vae).k_mm_f16);
            gpu_bind_buffer(cmd, 0, &raw const (*conv).w, 0);
            gpu_bind_buffer(cmd, 1, &raw const (*ws).im2col, 0);
            gpu_bind_buffer(cmd, 2, &raw const (*conv).bias, 0);
            gpu_bind_buffer(cmd, 3, y, y_off);
            gpu_copy_bytes(
                cmd,
                4,
                (&raw const mp).cast::<c_void>(),
                size_of::<F16MMParam>(),
            );
            gpu_run_kernel(
                cmd,
                ((*conv).cout as u32).div_ceil(TILE_N),
                padded_m / TILE_M,
                1,
                MM_THREADS,
                1,
                1,
            );
            y0 += strip_h;
        }
    }
}

/// Encodes in-place elementwise addition `dst[i] += src[i]` over `count` floats.
unsafe fn run_enc_add(
    vae: *const MinimaxH3ImageVae,
    cmd: *mut GpuCommandBuffer,
    dst: *const Buf,
    src: *const Buf,
    count: u32,
) {
    // SAFETY: Caller supplies an active command buffer and sized GPU buffers.
    unsafe {
        gpu_select_kernel(cmd, (*vae).k_add);
        gpu_bind_buffer(cmd, 0, dst, 0);
        gpu_bind_buffer(cmd, 1, src, 0);
        gpu_copy_bytes(
            cmd,
            2,
            (&raw const count).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(cmd, count.div_ceil(ADD_THREADS), 1, 1, ADD_THREADS, 1, 1);
    }
}

/// Runs the single-frame 3D causal CNN encoder and `quant_conv` on one RGB tile
/// `[tile_h, tile_w, 3]` and writes channel-first FP32 moments `[48, h_lat, w_lat]`.
#[allow(clippy::too_many_arguments)]
unsafe fn encode_one_tile(
    vae: *mut MinimaxH3ImageVae,
    ws: *const EncWorkspace,
    rgb: *const u8,
    full_w: c_int,
    y0: c_int,
    x0: c_int,
    tile_h: c_int,
    tile_w: c_int,
    out_moments: &mut [f32],
    hooks: *const MinimaxH3RunHooks,
) -> bool {
    let rgb_ch = MINIMAX_H3_RGB_CHANNELS as usize;
    let inv_pixel_max = 1.0_f32 / MINIMAX_H3_PIXEL_MAX;
    let full_w_u = full_w as usize;
    let y0_u = y0 as usize;
    let x0_u = x0 as usize;
    let tile_h_u = tile_h as usize;
    let tile_w_u = tile_w as usize;

    // SAFETY: Caller holds pinned loaded encoder weights, sized `ws`, and valid `rgb` region.
    unsafe {
        // Normalize tile RGB pixels into NHWC FP32 in `ws.b`.
        let in_px = (*ws).b.ptr.cast::<f32>();
        for y in 0..tile_h_u {
            let srow = rgb.add(((y0_u + y) * full_w_u + x0_u) * rgb_ch);
            let drow = in_px.add(y * tile_w_u * rgb_ch);
            for x in 0..tile_w_u {
                for c in 0..rgb_ch {
                    let p = f32::from(*srow.add(x * rgb_ch + c)) * inv_pixel_max;
                    *drow.add(x * rgb_ch + c) = (p - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                }
            }
        }

        let mut cur: *const Buf = &raw const (*ws).a;
        let mut alt: *const Buf = &raw const (*ws).b;
        let tmp: *const Buf = &raw const (*ws).c;
        let mut h = tile_h;
        let mut w = tile_w;

        let mut cmd = gpu_begin((*vae).gpu);
        run_enc_conv(
            vae,
            &raw mut cmd,
            ws,
            alt,
            &raw const (*vae).enc_conv_in,
            cur,
            h,
            w,
        );
        let mut prev_cmd = cmd.number;
        gpu_commit(&raw mut cmd);

        for lv in 0..ENC_LEVELS {
            if minimax_h3_should_stop(hooks) != 0 {
                minimax_h3_gpu_wait((*vae).gpu, prev_cmd);
                return false;
            }
            let el = (&raw const (*vae).enc_levels).cast::<EncLevel>().add(lv);
            cmd = gpu_begin((*vae).gpu);
            for bi in 0..ENC_BLOCKS_PER_LEVEL {
                let rb = (&raw const (*el).blocks).cast::<EncResBlock>().add(bi);
                run_enc_gn_silu(
                    vae,
                    &raw mut cmd,
                    cur,
                    &raw const (*rb).norm1_w,
                    &raw const (*rb).norm1_b,
                    tmp,
                    h,
                    w,
                    (*rb).conv1.cin,
                );
                run_enc_conv(
                    vae,
                    &raw mut cmd,
                    ws,
                    tmp,
                    &raw const (*rb).conv1,
                    alt,
                    h,
                    w,
                );
                let elem_count = ((h as usize) * (w as usize) * ((*rb).conv2.cout as usize)) as u32;
                if (*rb).has_shortcut != 0 {
                    run_enc_conv(
                        vae,
                        &raw mut cmd,
                        ws,
                        cur,
                        &raw const (*rb).shortcut,
                        tmp,
                        h,
                        w,
                    );
                    run_enc_gn_silu(
                        vae,
                        &raw mut cmd,
                        alt,
                        &raw const (*rb).norm2_w,
                        &raw const (*rb).norm2_b,
                        cur,
                        h,
                        w,
                        (*rb).conv2.cin,
                    );
                    run_enc_conv(
                        vae,
                        &raw mut cmd,
                        ws,
                        cur,
                        &raw const (*rb).conv2,
                        alt,
                        h,
                        w,
                    );
                    run_enc_add(vae, &raw mut cmd, alt, tmp, elem_count);
                } else {
                    run_enc_gn_silu(
                        vae,
                        &raw mut cmd,
                        alt,
                        &raw const (*rb).norm2_w,
                        &raw const (*rb).norm2_b,
                        tmp,
                        h,
                        w,
                        (*rb).conv2.cin,
                    );
                    run_enc_conv(
                        vae,
                        &raw mut cmd,
                        ws,
                        tmp,
                        &raw const (*rb).conv2,
                        alt,
                        h,
                        w,
                    );
                    run_enc_add(vae, &raw mut cmd, alt, cur, elem_count);
                }
                core::mem::swap(&mut cur, &mut alt);
            }
            if (*el).has_downsample != 0 {
                run_enc_conv(
                    vae,
                    &raw mut cmd,
                    ws,
                    cur,
                    &raw const (*el).downsample,
                    alt,
                    h,
                    w,
                );
                h /= ENC_STRIDE_2;
                w /= ENC_STRIDE_2;
                core::mem::swap(&mut cur, &mut alt);
            }
            let cur_cmd = cmd.number;
            gpu_commit(&raw mut cmd);
            if minimax_h3_hooks_contended(hooks) != 0 {
                minimax_h3_gpu_wait_hooks((*vae).gpu, cur_cmd, hooks);
                prev_cmd = 0;
            } else {
                minimax_h3_gpu_wait_hooks((*vae).gpu, prev_cmd, hooks);
                prev_cmd = cur_cmd;
            }
        }

        cmd = gpu_begin((*vae).gpu);
        run_enc_gn_silu(
            vae,
            &raw mut cmd,
            cur,
            &raw const (*vae).enc_norm_out_w,
            &raw const (*vae).enc_norm_out_b,
            tmp,
            h,
            w,
            ENC_CH[ENC_LEVELS - 1],
        );
        run_enc_conv(
            vae,
            &raw mut cmd,
            ws,
            tmp,
            &raw const (*vae).enc_conv_out,
            alt,
            h,
            w,
        );
        run_enc_conv(
            vae,
            &raw mut cmd,
            ws,
            alt,
            &raw const (*vae).enc_quant_conv,
            cur,
            h,
            w,
        );
        let final_cmd = cmd.number;
        gpu_commit(&raw mut cmd);
        minimax_h3_gpu_wait((*vae).gpu, prev_cmd);
        minimax_h3_gpu_wait_hooks((*vae).gpu, final_cmd, hooks);

        // Transpose NHWC `[h * w, 48]` -> channel-first `[48, h, w]`.
        let mom_ch = ENC_MOMENT_CH as usize;
        let plane = (h as usize) * (w as usize);
        let src = core::slice::from_raw_parts((*cur).ptr.cast::<f32>(), plane * mom_ch);
        for p in 0..plane {
            let pix = &src[p * mom_ch..];
            for c in 0..mom_ch {
                out_moments[c * plane + p] = pix[c];
            }
        }
        true
    }
}

/// Encodes interleaved 8-bit sRGB pixels `[height, width, 3]` (both positive
/// multiples of 16) into normalized channel-first FP32 latents
/// `[24, height / 16, width / 16]` in `out_latents` using spatial tiling and
/// deterministic posterior sampling (seed 42). Returns `1` on success or `0` on failure or stop.
///
/// # Safety
/// `vae` must point to a live [`MinimaxH3ImageVae`], `rgb` must hold `height * width * 3`
/// readable bytes, `out_latents` must hold `24 * (height / 16) * (width / 16)` writable
/// `f32` values, and `hooks` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_image_vae_encode(
    vae: *mut MinimaxH3ImageVae,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    out_latents: *mut f32,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if width <= 0
        || height <= 0
        || width % MINIMAX_H3_VAE_SPATIAL_RATIO != 0
        || height % MINIMAX_H3_VAE_SPATIAL_RATIO != 0
        || rgb.is_null()
        || out_latents.is_null()
    {
        die_msg("invalid VAE encode arguments");
    }
    // SAFETY: Caller supplies valid `vae`, `rgb`, `out_latents`, and nullable `hooks`.
    unsafe {
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }
        if minimax_h3_image_vae_load_encoder(vae) == 0 {
            return 0;
        }

        let y_plan = minimax_h3_image_vae_split_tiles(height);
        let x_plan = minimax_h3_image_vae_split_tiles(width);
        let y_count = y_plan.count as usize;
        let x_count = x_plan.count as usize;
        let max_tile_h = longest_tile(&y_plan);
        let max_tile_w = longest_tile(&x_plan);

        let wslot = weight_group_slot((*vae).enc_weights);
        let was_pinned = (*wslot).pins;
        memory_pin(wslot, 1);
        let mut ws = EncWorkspace::default();
        if !alloc_enc_workspace(vae, max_tile_h, max_tile_w, &raw mut ws) {
            memory_pin(wslot, was_pinned as c_int);
            return 0;
        }

        // Encode all tiles into raw `[48, th_lat, tw_lat]` buffers for raw-neighbor blending.
        let ratio = MINIMAX_H3_VAE_SPATIAL_RATIO as usize;
        let mom_ch = ENC_MOMENT_CH as usize;
        let total_tiles = y_count * x_count;
        let mut raw_tiles: Vec<Vec<f32>> = Vec::with_capacity(total_tiles);
        raw_tiles.resize_with(total_tiles, Vec::new);
        let mut stopped = false;
        for i in 0..y_count {
            if stopped {
                break;
            }
            let th_lat = y_plan.len[i] as usize / ratio;
            for j in 0..x_count {
                let tw_lat = x_plan.len[j] as usize / ratio;
                let mut buf = vec_zeroed(mom_ch * th_lat * tw_lat, 0.0_f32);
                if !encode_one_tile(
                    vae,
                    &raw const ws,
                    rgb,
                    width,
                    y_plan.start[i],
                    x_plan.start[j],
                    y_plan.len[i],
                    x_plan.len[j],
                    &mut buf,
                    hooks,
                ) {
                    stopped = true;
                    break;
                }
                raw_tiles[i * x_count + j] = buf;
            }
        }

        free_enc_workspace(&raw mut ws);
        memory_pin(wslot, was_pinned as c_int);
        memory_touch(wslot);
        if stopped {
            return 0;
        }

        // Blend tile overlaps along height then width, trim trailing overlaps, and assemble.
        let h_lat = height as usize / ratio;
        let w_lat = width as usize / ratio;
        let full_plane = h_lat * w_lat;
        let mut moments = vec_zeroed(mom_ch * full_plane, 0.0_f32);
        let max_tile_floats =
            mom_ch * (max_tile_h as usize / ratio) * (max_tile_w as usize / ratio);
        let mut blended = vec_zeroed(max_tile_floats, 0.0_f32);

        let mut out_y = 0usize;
        for i in 0..y_count {
            let th = y_plan.len[i] as usize / ratio;
            let ov_top = if i > 0 {
                y_plan.overlap[i - 1] as usize / ratio
            } else {
                0
            };
            let ov_bot = if i + 1 < y_count {
                y_plan.overlap[i] as usize / ratio
            } else {
                0
            };
            let keep_h = th - ov_bot;
            let mut out_x = 0usize;
            for j in 0..x_count {
                let tw = x_plan.len[j] as usize / ratio;
                let ov_left = if j > 0 {
                    x_plan.overlap[j - 1] as usize / ratio
                } else {
                    0
                };
                let ov_right = if j + 1 < x_count {
                    x_plan.overlap[j] as usize / ratio
                } else {
                    0
                };
                let keep_w = tw - ov_right;
                let tplane = th * tw;
                let tile_len = mom_ch * tplane;
                blended[..tile_len].copy_from_slice(&raw_tiles[i * x_count + j][..tile_len]);

                if ov_top > 0 {
                    let above = &raw_tiles[(i - 1) * x_count + j];
                    let ah = y_plan.len[i - 1] as usize / ratio;
                    let aplane = ah * tw;
                    for c in 0..mom_ch {
                        let tp = c * tplane;
                        let ap = c * aplane;
                        for y in 0..ov_top {
                            let wb = (y as f32) / (ov_top as f32);
                            let wa = 1.0 - wb;
                            let trow = &mut blended[tp + y * tw..tp + (y + 1) * tw];
                            let arow = &above[ap + (ah - ov_top + y) * tw..];
                            for x in 0..tw {
                                trow[x] = arow[x] * wa + trow[x] * wb;
                            }
                        }
                    }
                }
                if ov_left > 0 {
                    let left = &raw_tiles[i * x_count + (j - 1)];
                    let lw = x_plan.len[j - 1] as usize / ratio;
                    let lplane = th * lw;
                    for c in 0..mom_ch {
                        let tp = c * tplane;
                        let lp = c * lplane;
                        for y in 0..th {
                            let trow = &mut blended[tp + y * tw..];
                            let lrow = &left[lp + y * lw + (lw - ov_left)..];
                            for x in 0..ov_left {
                                let wb = (x as f32) / (ov_left as f32);
                                let wa = 1.0 - wb;
                                trow[x] = lrow[x] * wa + trow[x] * wb;
                            }
                        }
                    }
                }

                for c in 0..mom_ch {
                    let tp = c * tplane;
                    let mp = c * full_plane;
                    for y in 0..keep_h {
                        let src_off = tp + y * tw;
                        let dst_off = mp + (out_y + y) * w_lat + out_x;
                        moments[dst_off..dst_off + keep_w]
                            .copy_from_slice(&blended[src_off..src_off + keep_w]);
                    }
                }
                out_x += keep_w;
            }
            out_y += keep_h;
        }
        drop(raw_tiles);
        drop(blended);

        // Sample posterior with fixed seed 42 and normalize to unit latent scale.
        let lat_ch = MINIMAX_H3_VAE_LATENT_CHANNELS as usize;
        let lat_floats = lat_ch * full_plane;
        let mut noise = vec_zeroed(lat_floats, 0.0_f32);
        minimax_h3_fill_gaussian(noise.as_mut_ptr(), lat_floats, ENC_POSTERIOR_SEED);
        for c in 0..lat_ch {
            let mean_c = &moments[c * full_plane..];
            let lv_c = &moments[(c + lat_ch) * full_plane..];
            let n_c = &noise[c * full_plane..];
            let out_c = out_latents.add(c * full_plane);
            let lm = LATENTS_MEAN[c];
            let inv_ls = 1.0_f32 / LATENTS_STD[c];
            for p in 0..full_plane {
                let lv = lv_c[p].clamp(ENC_LOGVAR_MIN, ENC_LOGVAR_MAX);
                let lat = mean_c[p] + (ENC_LOGVAR_HALF_SCALE * lv).exp() * n_c[p];
                *out_c.add(p) = (lat - lm) * inv_ls;
            }
        }
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_tiles_covers_single_and_multi_tile_axes_with_alignment() {
        let p256 = minimax_h3_image_vae_split_tiles(256);
        assert_eq!(p256.count, 1);
        assert_eq!(p256.start[0], 0);
        assert_eq!(p256.len[0], 256);

        let p1024 = minimax_h3_image_vae_split_tiles(1024);
        assert_eq!(p1024.count, 5);
        assert_eq!(p1024.start[0], 0);
        assert_eq!(p1024.start[4] + p1024.len[4], 1024);
        assert_eq!(&p1024.overlap[..4], &[64, 64, 64, 64]);

        for len in [128, 320, 512, 768, 1088, 1440, 2048] {
            let p = minimax_h3_image_vae_split_tiles(len);
            let n = p.count as usize;
            assert!(n >= 1);
            assert_eq!(p.start[0], 0);
            assert_eq!(p.start[n - 1] + p.len[n - 1], len);
            for i in 0..n {
                assert_eq!(p.start[i] % MINIMAX_H3_VAE_SPATIAL_RATIO, 0);
                assert_eq!(p.len[i] % MINIMAX_H3_VAE_SPATIAL_RATIO, 0);
            }
            for i in 0..n - 1 {
                assert!(p.overlap[i] >= VAE_TILE_OVERLAP_MIN);
                assert_eq!(p.overlap[i] % MINIMAX_H3_VAE_SPATIAL_RATIO, 0);
                assert_eq!(p.start[i] + p.len[i] - p.overlap[i], p.start[i + 1]);
            }
        }
    }

    #[test]
    fn workspace_byte_estimates_are_positive() {
        assert!(minimax_h3_image_vae_workspace_bytes() > 0);
        assert!(minimax_h3_image_vae_encoder_workspace_bytes(256, 256) > 0);
        assert!(minimax_h3_image_vae_encoder_workspace_bytes(1024, 1024) > 0);
    }
}
