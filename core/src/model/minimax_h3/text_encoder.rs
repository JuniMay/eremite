//! MiniMax-H3 shared text encoder: Qwen3-VL-32B truncated to layers 0 through 49.
//!
//! Uses Comfy-Org NVFP4 plus optional AWQ `pre_quant_scale` weights and row-scaled
//! INT8 embeddings. Prompts are tokenized as raw text without a chat template; empty
//! prompts fall back to the pad token. Output is the unnormalized FP32 hidden state
//! after layer 49.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::size_of;
use core::ptr;

use crate::base::die_msg;
use crate::engine::safetensors::{TensorIndex, tensor_index_close, tensor_index_open_file};
use crate::engine::tokenizer::{
    TokenizeMode, Tokenizer, tokenizer_close, tokenizer_encode_bytes, tokenizer_open,
};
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
    MINIMAX_H3_NVFP4_GROUP, MINIMAX_H3_POS_AXES, MINIMAX_H3_VEC4_WIDTH, MinimaxH3RunHooks,
    c_alloc_zeroed, get_tensor, has_tensor, minimax_h3_gpu_wait, minimax_h3_gpu_wait_hooks,
    minimax_h3_hooks_contended, minimax_h3_nvfp4_scales_add, minimax_h3_read_scalar_f32,
    minimax_h3_should_stop, to_weight_tensor, vec_zeroed,
};

/// Width of each output hidden-state vector (`hidden_size = 5120`).
pub const MINIMAX_H3_TEXT_DIM: c_int = 5120;

/// Number of Qwen3-VL transformer layers executed for MiniMax-H3 conditioning (layers 0..50).
pub const MINIMAX_H3_TEXT_LAYERS: c_int = 50;

/// Number of DeepStack visual feature tensors injected after layers 0, 1, and 2.
pub const MINIMAX_H3_TEXT_DEEPSTACK_LAYERS: c_int = 3;

/// Pad token ID used when an unconditioned prompt is empty.
pub const MINIMAX_H3_TEXT_PAD_TOKEN: c_int = 151_643;

/// Delimiter token ID opening a vision embedding block.
pub const MINIMAX_H3_TEXT_VISION_START_TOKEN: c_int = 151_652;

/// Delimiter token ID closing a vision embedding block.
pub const MINIMAX_H3_TEXT_VISION_END_TOKEN: c_int = 151_653;

/// Special token ID for `<d>` in MiniMax-H3 video prompts.
pub const MINIMAX_H3_TEXT_DIALOGUE_START_TOKEN: c_int = 151_669;

/// Special token ID for `</d>` in MiniMax-H3 video prompts.
pub const MINIMAX_H3_TEXT_DIALOGUE_END_TOKEN: c_int = 151_670;

/// Special token ID for `<|cutoff|>` in MiniMax-H3 video prompts.
pub const MINIMAX_H3_TEXT_CUTOFF_TOKEN: c_int = 151_671;

/// Special token ID for `<|lyrics_start|>` in MiniMax-H3 video prompts.
pub const MINIMAX_H3_TEXT_LYRICS_START_TOKEN: c_int = 151_672;

/// Special token ID for `<|lyrics_end|>` in MiniMax-H3 video prompts.
pub const MINIMAX_H3_TEXT_LYRICS_END_TOKEN: c_int = 151_673;

/// Special token ID for `<|caption_start|>` in MiniMax-H3 video prompts.
pub const MINIMAX_H3_TEXT_CAPTION_START_TOKEN: c_int = 151_674;

/// Special token ID for `<|caption_end|>` in MiniMax-H3 video prompts.
pub const MINIMAX_H3_TEXT_CAPTION_END_TOKEN: c_int = 151_675;

/// Maximum tokens kept from a prompt's text before truncation.
pub const MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS: c_int = 4096;

/// Vocabulary size of Qwen3-VL-32B (`vocab_size = 151936`).
const QWEN_VOCAB: c_int = 151_936;

/// Number of attention query heads in Qwen3-VL-32B.
const QWEN_HEADS: c_int = 64;

/// Number of attention key/value heads in Qwen3-VL-32B.
const QWEN_KV_HEADS: c_int = 8;

/// Width of each Qwen3-VL-32B attention head.
const QWEN_HEAD_DIM: c_int = 128;

/// Total query projection width (`64 * 128 = 8192`).
const QWEN_Q_WIDTH: c_int = QWEN_HEADS * QWEN_HEAD_DIM;

/// Total key or value projection width (`8 * 128 = 1024`).
const QWEN_KV_WIDTH: c_int = QWEN_KV_HEADS * QWEN_HEAD_DIM;

/// SwiGLU feed-forward intermediate width (`intermediate_size = 25600`).
const QWEN_FFN_DIM: c_int = 25_600;

/// Number of RoPE rotation pairs per attention head (`128 / 2 = 64`).
const QWEN_ROPE_PAIRS: c_int = QWEN_HEAD_DIM / 2;

/// Number of NVFP4 4-bit weights packed into each byte.
const NVFP4_PER_BYTE: c_int = 2;

/// RMSNorm epsilon from Qwen3-VL-32B `config.json`.
const QWEN_RMS_EPS: f32 = 1e-6;

/// MRoPE base frequency from Qwen3-VL-32B `config.json`.
const QWEN_ROPE_THETA: f64 = 5_000_000.0;

/// Row tile height matching `minimax_h3_quant.metal`.
const TILE_M: u32 = 128;

/// Output column tile width matching `minimax_h3_quant.metal`.
const TILE_N: u32 = 64;

/// Row padding multiple for attention head buffers matching `minimax_h3_qwen.metal`.
const ATTN_PAD: u32 = 64;

/// Threads per threadgroup for cooperative matrix multiplication and attention.
const MM_THREADS: u32 = 128;

/// Threads per threadgroup for `minimax_h3_rmsnorm`.
const NORM_THREADS: u32 = 256;

/// Threads per threadgroup for elementwise kernels (`swiglu`, `add`).
const ELEM_THREADS: u32 = 256;

/// Threads per threadgroup along X for `minimax_h3_x_bf16`.
const BF16X_THREADS: u32 = 32;

/// Threads per threadgroup along X for `minimax_h3_embed_int8` and `minimax_h3_add_indexed`.
const EMBED_THREADS: u32 = 64;

/// Extra slots added above a UTF-8 span's byte length when calling the BPE tokenizer.
const TOKEN_ENC_SLACK: c_int = 2;

/// One extra MiniMax-H3 video control token spelling and fixed vocabulary ID.
struct VideoExtraToken {
    /// Exact ASCII spelling matched in raw video prompts.
    bytes: &'static [u8],
    /// Fixed token ID assigned by the released MiniMax-H3 tokenizer.
    id: c_int,
}

/// Extra MiniMax-H3 video control tokens matched in raw video prompts.
const VIDEO_EXTRA_TOKENS: [VideoExtraToken; 7] = [
    VideoExtraToken {
        bytes: b"<d>",
        id: MINIMAX_H3_TEXT_DIALOGUE_START_TOKEN,
    },
    VideoExtraToken {
        bytes: b"</d>",
        id: MINIMAX_H3_TEXT_DIALOGUE_END_TOKEN,
    },
    VideoExtraToken {
        bytes: b"<|cutoff|>",
        id: MINIMAX_H3_TEXT_CUTOFF_TOKEN,
    },
    VideoExtraToken {
        bytes: b"<|lyrics_start|>",
        id: MINIMAX_H3_TEXT_LYRICS_START_TOKEN,
    },
    VideoExtraToken {
        bytes: b"<|lyrics_end|>",
        id: MINIMAX_H3_TEXT_LYRICS_END_TOKEN,
    },
    VideoExtraToken {
        bytes: b"<|caption_start|>",
        id: MINIMAX_H3_TEXT_CAPTION_START_TOKEN,
    },
    VideoExtraToken {
        bytes: b"<|caption_end|>",
        id: MINIMAX_H3_TEXT_CAPTION_END_TOKEN,
    },
];

/// Parameters passed to `minimax_h3_x_bf16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16XParam {
    /// Active row count.
    m: u32,
    /// Inner width in floats.
    k: u32,
    /// Input row stride in floats.
    lda: u32,
    /// Non-zero when `pre_quant_scale` is applied.
    has_scale: u32,
}

/// Parameters passed to `minimax_h3_mm_nvfp4`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Nvfp4MMParam {
    /// Active row count.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner width in columns.
    k: u32,
    /// Output row stride in floats.
    ldy: u32,
    /// Per-tensor NVFP4 `weight_scale_2` scalar.
    scale2: f32,
}

/// Parameters passed to `minimax_h3_rmsnorm`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParam {
    /// Row length in floats.
    n: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_add_indexed`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AddIndexedParam {
    /// Number of indexed rows.
    count: u32,
    /// Row width in floats.
    dim: u32,
}

/// Parameters passed to `minimax_h3_qwen_heads`.
#[repr(C)]
#[derive(Clone, Copy)]
struct QwenHeadsParam {
    /// Active sequence length in tokens.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
    /// Per-head QK RMSNorm epsilon.
    eps: f32,
}

/// Parameters passed to `minimax_h3_qwen_attend`.
#[repr(C)]
#[derive(Clone, Copy)]
struct QwenAttendParam {
    /// Active sequence length in tokens.
    rows: u32,
    /// Padded head stride in rows.
    padded: u32,
}

const _: () = {
    assert!(size_of::<Bf16XParam>() == 16);
    assert!(size_of::<Nvfp4MMParam>() == 20);
    assert!(size_of::<RmsNormParam>() == 8);
    assert!(size_of::<AddIndexedParam>() == 8);
    assert!(size_of::<QwenHeadsParam>() == 12);
    assert!(size_of::<QwenAttendParam>() == 8);
};

/// One NVFP4 plus optional AWQ `pre_quant_scale` linear projection.
#[derive(Clone, Copy, Default)]
struct Nvfp4Lin {
    /// Packed hi-nibble-first FP4 E2M1 weight bytes (`n` by `k / 2`).
    w: Buf,
    /// Unswizzled row-major FP8 E4M3 block-16 scales (`n` by `k / 16`).
    scale: Buf,
    /// Optional BF16 per-channel activation `pre_quant_scale` (`k`).
    pre_scale: Buf,
    /// Per-tensor FP32 global weight scale.
    scale2: f32,
    /// Output width in columns.
    n: c_int,
    /// Inner width in columns.
    k: c_int,
    /// Non-zero when `pre_scale` is present.
    has_pre_scale: c_int,
}

/// Weights for one Qwen3-VL-32B transformer layer.
#[derive(Clone, Copy, Default)]
struct QwenLayer {
    /// Pre-attention RMSNorm weights (FP32, 5120).
    input_norm: Buf,
    /// Pre-MLP RMSNorm weights (FP32, 5120).
    post_norm: Buf,
    /// Per-head Q RMSNorm weights (FP32, 128).
    q_norm: Buf,
    /// Per-head K RMSNorm weights (FP32, 128).
    k_norm: Buf,
    /// Attention query projection (`8192 x 5120`).
    q_proj: Nvfp4Lin,
    /// Attention key projection (`1024 x 5120`).
    k_proj: Nvfp4Lin,
    /// Attention value projection (`1024 x 5120`).
    v_proj: Nvfp4Lin,
    /// Attention output projection (`5120 x 8192`).
    o_proj: Nvfp4Lin,
    /// SwiGLU MLP gate projection (`25600 x 5120`).
    gate_proj: Nvfp4Lin,
    /// SwiGLU MLP up projection (`25600 x 5120`).
    up_proj: Nvfp4Lin,
    /// SwiGLU MLP down projection (`5120 x 25600`).
    down_proj: Nvfp4Lin,
}

/// Transient workspace buffers allocated for one `encode_tokens` call.
#[derive(Default)]
struct TextWorkspace {
    /// Token IDs (`seq_len`).
    ids: Buf,
    /// 3D MRoPE position IDs (`seq_len` by 3).
    pos_ids: Buf,
    /// RMSNorm and output projection staging (`seq_len` by 5120).
    norm: Buf,
    /// Padded BF16 activation staging (`padded_m` by 25600).
    xb: Buf,
    /// Attention Q and output buffer (`seq_len` by 8192).
    q: Buf,
    /// Attention K buffer (`seq_len` by 1024).
    k: Buf,
    /// Attention V buffer (`seq_len` by 1024).
    v: Buf,
    /// Head-major BF16 Q buffer (`64` heads).
    qh: Buf,
    /// Head-major BF16 K buffer (`8` heads).
    kh: Buf,
    /// Head-major BF16 V buffer (`8` heads).
    vh: Buf,
    /// SwiGLU MLP gate intermediate (`seq_len` by 25600).
    gate: Buf,
    /// SwiGLU MLP up intermediate (`seq_len` by 25600).
    up: Buf,
    /// Optional DeepStack destination row indices (`visual_count`).
    visual_indices: Buf,
}

/// Loaded MiniMax-H3 Qwen3-VL-32B text encoder handle.
pub struct MinimaxH3TextEncoder {
    /// GPU device running the encoder kernels.
    gpu: *mut Gpu,
    /// Non-evictable automatic slot tracking transient encode buffers.
    workspace_slot: MemorySlot,
    /// Open safetensors checkpoint file shared with the vision tower.
    tensors: *mut TensorIndex,
    /// Byte-level BPE tokenizer from the model's tokenizer directory.
    tokenizer: *mut Tokenizer,
    /// Full-residence weight group for embeddings, RoPE table, and 50 layers.
    weights: *mut WeightGroup,
    /// Row-scaled INT8 token embedding table (`151936 x 5120`).
    embed_w: Buf,
    /// Per-row FP32 embedding scales (`151936`).
    embed_scale: Buf,
    /// Precomputed RoPE inverse frequencies (FP32, 64).
    inv_freq: Buf,
    /// Transformer layers 0 through 49.
    layers: [QwenLayer; MINIMAX_H3_TEXT_LAYERS as usize],
    /// Compiled `minimax_h3_embed_int8` kernel index.
    k_embed: c_int,
    /// Compiled `minimax_h3_rmsnorm` kernel index.
    k_rmsnorm: c_int,
    /// Compiled `minimax_h3_swiglu` kernel index.
    k_swiglu: c_int,
    /// Compiled `minimax_h3_add` kernel index.
    k_add: c_int,
    /// Compiled `minimax_h3_add_indexed` kernel index.
    k_add_indexed: c_int,
    /// Compiled `minimax_h3_x_bf16` kernel index.
    k_x_bf16: c_int,
    /// Compiled `minimax_h3_mm_nvfp4` kernel index.
    k_mm_nvfp4: c_int,
    /// Compiled `minimax_h3_qwen_heads` kernel index.
    k_heads: c_int,
    /// Compiled `minimax_h3_qwen_attend` kernel index.
    k_attend: c_int,
}

/// Generates the 64 FP32 RoPE inverse frequencies for `theta = 5,000,000`.
unsafe extern "C" fn fill_inv_freq(buffer: *mut Buf, _context: *const c_void) {
    // SAFETY: `(*buffer).ptr` is a page-aligned GPU buffer sized for `QWEN_ROPE_PAIRS` floats.
    let out = unsafe {
        core::slice::from_raw_parts_mut((*buffer).ptr.cast::<f32>(), QWEN_ROPE_PAIRS as usize)
    };
    let head_dim = f64::from(QWEN_HEAD_DIM);
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (1.0 / QWEN_ROPE_THETA.powf((2 * i) as f64 / head_dim)) as f32;
    }
}

/// Registers one NVFP4 linear projection from `tensors` into `group`.
///
/// # Safety
/// `group`, `tensors`, and `lin` must point to live objects, with `lin` at a stable address.
unsafe fn add_nvfp4_lin(
    group: *mut WeightGroup,
    tensors: *const TensorIndex,
    lin: *mut Nvfp4Lin,
    n: c_int,
    k: c_int,
    prefix: &str,
) {
    // SAFETY: Caller supplies live `group`, `tensors`, and stable `lin`.
    unsafe {
        let w = get_tensor(tensors, &format!("{prefix}.weight"));
        let s = get_tensor(tensors, &format!("{prefix}.weight_scale"));
        let s2 = get_tensor(tensors, &format!("{prefix}.weight_scale_2"));
        if w.dtype != c_int::from(b'u')
            || w.ndim != 2
            || w.shape[0] != i64::from(n)
            || w.shape[1] != i64::from(k / NVFP4_PER_BYTE)
        {
            die_msg(&format!("unexpected NVFP4 weight shape for {prefix}"));
        }
        (*lin).n = n;
        (*lin).k = k;
        (*lin).scale2 = minimax_h3_read_scalar_f32(s2);
        weight_group_add_tensor(group, &raw mut (*lin).w, to_weight_tensor(w), 0);
        minimax_h3_nvfp4_scales_add(
            group,
            &raw mut (*lin).scale,
            s,
            n,
            k / MINIMAX_H3_NVFP4_GROUP,
        );
        let ps_name = format!("{prefix}.pre_quant_scale");
        let has_ps = has_tensor(tensors, &ps_name);
        (*lin).has_pre_scale = c_int::from(has_ps);
        if has_ps {
            let ps = get_tensor(tensors, &ps_name);
            if ps.dtype != c_int::from(b'b') || ps.ndim != 1 || ps.shape[0] != i64::from(k) {
                die_msg(&format!("unexpected pre_quant_scale shape for {prefix}"));
            }
            weight_group_add_tensor(group, &raw mut (*lin).pre_scale, to_weight_tensor(ps), 0);
        }
    }
}

/// Opens the Qwen3-VL-32B NVFP4 safetensors checkpoint at `weights_path` and the tokenizer in
/// `tokenizer_dir`. Does not load GPU weight buffers until requested.
///
/// # Safety
/// `gpu` and `account` must outlive the returned handle; `weights_path` and `tokenizer_dir`
/// must be valid NUL-terminated filesystem path strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    weights_path: *const c_char,
    tokenizer_dir: *const c_char,
) -> *mut MinimaxH3TextEncoder {
    let enc = c_alloc_zeroed(size_of::<MinimaxH3TextEncoder>()).cast::<MinimaxH3TextEncoder>();
    // SAFETY: `enc` is freshly allocated at a stable heap address for intrusive slot and
    // weight-group target pointers; caller guarantees valid `gpu`, `account`, and paths.
    unsafe {
        (*enc).gpu = gpu;
        memory_slot_init(
            &raw mut (*enc).workspace_slot,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"minimax-h3-text-workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        // The workspace counts only its buffers in use, so freed buffers stop counting at once.
        (*enc).workspace_slot.automatic = 1;
        (*enc).tensors = tensor_index_open_file(weights_path);
        (*enc).tokenizer = tokenizer_open(tokenizer_dir, ptr::null());
        (*enc).weights = weight_group_new(gpu, account, c"minimax-h3-text-encoder".as_ptr());

        (*enc).k_embed = gpu_find_kernel(gpu, c"minimax_h3_embed_int8".as_ptr());
        (*enc).k_rmsnorm = gpu_find_kernel(gpu, c"minimax_h3_rmsnorm".as_ptr());
        (*enc).k_swiglu = gpu_find_kernel(gpu, c"minimax_h3_swiglu".as_ptr());
        (*enc).k_add = gpu_find_kernel(gpu, c"minimax_h3_add".as_ptr());
        (*enc).k_add_indexed = gpu_find_kernel(gpu, c"minimax_h3_add_indexed".as_ptr());
        (*enc).k_x_bf16 = gpu_find_kernel(gpu, c"minimax_h3_x_bf16".as_ptr());
        (*enc).k_mm_nvfp4 = gpu_find_kernel(gpu, c"minimax_h3_mm_nvfp4".as_ptr());
        (*enc).k_heads = gpu_find_kernel(gpu, c"minimax_h3_qwen_heads".as_ptr());
        (*enc).k_attend = gpu_find_kernel(gpu, c"minimax_h3_qwen_attend".as_ptr());

        let tensors = (*enc).tensors;
        let weights = (*enc).weights;
        let ew = get_tensor(tensors, "model.embed_tokens.weight");
        let es = get_tensor(tensors, "model.embed_tokens.weight_scale");
        if ew.dtype != c_int::from(b'i')
            || ew.ndim != 2
            || ew.shape[0] != i64::from(QWEN_VOCAB)
            || ew.shape[1] != i64::from(MINIMAX_H3_TEXT_DIM)
        {
            die_msg("unexpected Qwen3-VL embed_tokens.weight shape");
        }
        if es.dtype != c_int::from(b'f') || es.shape[0] != i64::from(QWEN_VOCAB) {
            die_msg("unexpected Qwen3-VL embed_tokens.weight_scale shape");
        }
        weight_group_add_tensor(weights, &raw mut (*enc).embed_w, to_weight_tensor(ew), 0);
        weight_group_add_tensor(
            weights,
            &raw mut (*enc).embed_scale,
            to_weight_tensor(es),
            0,
        );
        weight_group_add_generated(
            weights,
            &raw mut (*enc).inv_freq,
            (QWEN_ROPE_PAIRS as usize) * size_of::<f32>(),
            fill_inv_freq,
            ptr::null(),
            0,
        );

        let layers_ptr = (&raw mut (*enc).layers).cast::<QwenLayer>();
        for i in 0..MINIMAX_H3_TEXT_LAYERS {
            let layer = layers_ptr.add(i as usize);
            let in_norm = get_tensor(tensors, &format!("model.layers.{i}.input_layernorm.weight"));
            let post_norm = get_tensor(
                tensors,
                &format!("model.layers.{i}.post_attention_layernorm.weight"),
            );
            let q_norm = get_tensor(
                tensors,
                &format!("model.layers.{i}.self_attn.q_norm.weight"),
            );
            let k_norm = get_tensor(
                tensors,
                &format!("model.layers.{i}.self_attn.k_norm.weight"),
            );
            weight_group_add_vector(
                weights,
                &raw mut (*layer).input_norm,
                to_weight_tensor(in_norm),
                0.0,
                0,
            );
            weight_group_add_vector(
                weights,
                &raw mut (*layer).post_norm,
                to_weight_tensor(post_norm),
                0.0,
                0,
            );
            weight_group_add_vector(
                weights,
                &raw mut (*layer).q_norm,
                to_weight_tensor(q_norm),
                0.0,
                0,
            );
            weight_group_add_vector(
                weights,
                &raw mut (*layer).k_norm,
                to_weight_tensor(k_norm),
                0.0,
                0,
            );

            add_nvfp4_lin(
                weights,
                tensors,
                &raw mut (*layer).q_proj,
                QWEN_Q_WIDTH,
                MINIMAX_H3_TEXT_DIM,
                &format!("model.layers.{i}.self_attn.q_proj"),
            );
            add_nvfp4_lin(
                weights,
                tensors,
                &raw mut (*layer).k_proj,
                QWEN_KV_WIDTH,
                MINIMAX_H3_TEXT_DIM,
                &format!("model.layers.{i}.self_attn.k_proj"),
            );
            add_nvfp4_lin(
                weights,
                tensors,
                &raw mut (*layer).v_proj,
                QWEN_KV_WIDTH,
                MINIMAX_H3_TEXT_DIM,
                &format!("model.layers.{i}.self_attn.v_proj"),
            );
            add_nvfp4_lin(
                weights,
                tensors,
                &raw mut (*layer).o_proj,
                MINIMAX_H3_TEXT_DIM,
                QWEN_Q_WIDTH,
                &format!("model.layers.{i}.self_attn.o_proj"),
            );
            add_nvfp4_lin(
                weights,
                tensors,
                &raw mut (*layer).gate_proj,
                QWEN_FFN_DIM,
                MINIMAX_H3_TEXT_DIM,
                &format!("model.layers.{i}.mlp.gate_proj"),
            );
            add_nvfp4_lin(
                weights,
                tensors,
                &raw mut (*layer).up_proj,
                QWEN_FFN_DIM,
                MINIMAX_H3_TEXT_DIM,
                &format!("model.layers.{i}.mlp.up_proj"),
            );
            add_nvfp4_lin(
                weights,
                tensors,
                &raw mut (*layer).down_proj,
                MINIMAX_H3_TEXT_DIM,
                QWEN_FFN_DIM,
                &format!("model.layers.{i}.mlp.down_proj"),
            );
        }
    }
    enc
}

/// Frees the encoder, its weight group, tokenizer, and open file handle.
///
/// # Safety
/// `enc` must be null or returned by `minimax_h3_text_encoder_open`, after closing any
/// dependent vision encoder sharing its tensor index.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_close(enc: *mut MinimaxH3TextEncoder) {
    if enc.is_null() {
        return;
    }
    // SAFETY: Reclaims owned weight group, slot, tokenizer, tensor index, and heap block once.
    unsafe {
        weight_group_free((*enc).weights);
        memory_slot_remove(&raw mut (*enc).workspace_slot);
        tokenizer_close((*enc).tokenizer);
        tensor_index_close((*enc).tensors);
        libc::free(enc.cast::<c_void>());
    }
}

/// Returns the open safetensors index shared with the Qwen3-VL vision tower.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_tensors(
    enc: *const MinimaxH3TextEncoder,
) -> *const TensorIndex {
    // SAFETY: Caller supplies a live `MinimaxH3TextEncoder`.
    unsafe { (*enc).tensors }
}

/// Returns the encoder's GPU handle.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_gpu(enc: *const MinimaxH3TextEncoder) -> *mut Gpu {
    // SAFETY: Caller supplies a live `MinimaxH3TextEncoder`.
    unsafe { (*enc).gpu }
}

/// Returns the encoder's open Qwen3-VL tokenizer.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_tokenizer(
    enc: *const MinimaxH3TextEncoder,
) -> *mut Tokenizer {
    // SAFETY: Caller supplies a live `MinimaxH3TextEncoder`.
    unsafe { (*enc).tokenizer }
}

/// Returns the encoder's weight group so dependent groups can share its account.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_weights(
    enc: *mut MinimaxH3TextEncoder,
) -> *mut WeightGroup {
    // SAFETY: Caller supplies a live `MinimaxH3TextEncoder`.
    unsafe { (*enc).weights }
}

/// Returns the GPU bytes required to keep the text encoder weights resident.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_required_bytes(
    enc: *const MinimaxH3TextEncoder,
) -> u64 {
    // SAFETY: Caller supplies a live `MinimaxH3TextEncoder`.
    unsafe { weight_group_required_bytes((*enc).weights) }
}

/// Returns the GPU bytes currently resident for the text encoder weights.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_resident_bytes(
    enc: *const MinimaxH3TextEncoder,
) -> u64 {
    // SAFETY: Caller supplies a live `MinimaxH3TextEncoder`.
    unsafe { weight_group_resident_bytes((*enc).weights) }
}

/// Loads the text encoder weights into GPU memory if not already resident. Returns `1` on
/// success or `0` if memory did not fit or shutdown interrupted.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_load(enc: *mut MinimaxH3TextEncoder) -> c_int {
    // SAFETY: Caller supplies a live `MinimaxH3TextEncoder`.
    unsafe { weight_group_load((*enc).weights) }
}

/// Appends up to remaining plain-text tokens from `text` into `ids[*out..max_ids]`.
///
/// # Safety
/// `tokenizer` must point to a live `Tokenizer`, and `ids` must hold `max_ids` writable `c_int`
/// entries.
unsafe fn append_plain_tokens(
    tokenizer: *mut Tokenizer,
    text: &[u8],
    ids: *mut c_int,
    max_ids: c_int,
    out: &mut c_int,
) {
    if text.is_empty() || *out >= max_ids {
        return;
    }
    let len_i32 = c_int::try_from(text.len()).unwrap_or_else(|_| die_msg("prompt too long"));
    let cap = len_i32
        .checked_add(TOKEN_ENC_SLACK)
        .unwrap_or_else(|| die_msg("prompt too long"));
    let mut tmp = vec_zeroed(cap as usize, 0 as c_int);
    // SAFETY: `tokenizer` is live, `text` is readable, and `ids` holds `max_ids` writable entries.
    unsafe {
        let total = tokenizer_encode_bytes(
            tokenizer,
            text.as_ptr().cast::<c_char>(),
            text.len(),
            TokenizeMode::Text as c_int,
            tmp.as_mut_ptr(),
            cap,
        );
        let keep = total.min(max_ids - *out);
        if keep > 0 {
            ptr::copy_nonoverlapping(tmp.as_ptr(), ids.add(*out as usize), keep as usize);
            *out += keep;
        }
    }
}

/// Encodes raw prompt text into token IDs (no special-token parsing; empty prompt produces a
/// single pad token). Returns the token count.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`], `prompt` must be null or NUL-terminated,
/// and when `max_ids > 0`, `ids` must hold `max_ids` writable `c_int` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_tokenize(
    enc: *const MinimaxH3TextEncoder,
    prompt: *const c_char,
    ids: *mut c_int,
    max_ids: c_int,
) -> c_int {
    if max_ids <= 0 {
        return 0;
    }
    let mut n: c_int = 0;
    // SAFETY: Caller supplies live `enc`, nullable NUL-terminated `prompt`, and writable `ids`.
    unsafe {
        if !prompt.is_null() {
            let bytes = CStr::from_ptr(prompt).to_bytes();
            if !bytes.is_empty() {
                append_plain_tokens((*enc).tokenizer, bytes, ids, max_ids, &mut n);
            }
        }
        if n == 0 {
            *ids = MINIMAX_H3_TEXT_PAD_TOKEN;
            n = 1;
        }
    }
    n
}

/// Encodes video prompt text with `tokenizer` into token IDs, matching the seven MiniMax-H3
/// video control tokens and encoding all other spans as plain text.
///
/// When `allow_empty` is zero, an empty result falls back to a single pad token. Returns the
/// token count.
///
/// # Safety
/// `tokenizer` must be live (null aborts via `die`), `text` must be null or NUL-terminated,
/// and when `max_ids > 0`, `ids` must hold `max_ids` writable `c_int` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_tokenize_video_text(
    tokenizer: *mut Tokenizer,
    text: *const c_char,
    allow_empty: c_int,
    ids: *mut c_int,
    max_ids: c_int,
) -> c_int {
    if tokenizer.is_null() {
        die_msg("null tokenizer for video text tokenization");
    }
    if max_ids <= 0 {
        return 0;
    }
    let mut n: c_int = 0;
    // SAFETY: Checked non-null `tokenizer`; caller passes nullable NUL-terminated `text` and
    // writable `ids`.
    unsafe {
        if !text.is_null() {
            let bytes = CStr::from_ptr(text).to_bytes();
            let mut seg_start = 0usize;
            let mut pos = 0usize;
            while pos < bytes.len() && n < max_ids {
                let matched = if bytes[pos] == b'<' {
                    VIDEO_EXTRA_TOKENS
                        .iter()
                        .find(|tok| bytes[pos..].starts_with(tok.bytes))
                } else {
                    None
                };
                if let Some(tok) = matched {
                    append_plain_tokens(tokenizer, &bytes[seg_start..pos], ids, max_ids, &mut n);
                    if n < max_ids {
                        *ids.add(n as usize) = tok.id;
                        n += 1;
                    }
                    pos += tok.bytes.len();
                    seg_start = pos;
                } else {
                    pos += 1;
                }
            }
            if pos > seg_start && n < max_ids {
                append_plain_tokens(tokenizer, &bytes[seg_start..pos], ids, max_ids, &mut n);
            }
        }
        if n == 0 && allow_empty == 0 {
            *ids = MINIMAX_H3_TEXT_PAD_TOKEN;
            n = 1;
        }
    }
    n
}

/// Encodes raw MiniMax-H3 video prompt text into token IDs, matching the seven MiniMax-H3 video
/// control tokens (empty prompt produces a single pad token). Returns the token count.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`], `prompt` must be null or NUL-terminated,
/// and when `max_ids > 0`, `ids` must hold `max_ids` writable `c_int` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_tokenize_video(
    enc: *const MinimaxH3TextEncoder,
    prompt: *const c_char,
    ids: *mut c_int,
    max_ids: c_int,
) -> c_int {
    // SAFETY: Caller supplies live `enc`, nullable NUL-terminated `prompt`, and writable `ids`.
    unsafe { minimax_h3_tokenize_video_text((*enc).tokenizer, prompt, 0, ids, max_ids) }
}

/// Frees all GPU buffers held by a transient text workspace.
///
/// # Safety
/// `ws` must point to an initialized [`TextWorkspace`].
unsafe fn free_workspace(ws: *mut TextWorkspace) {
    // SAFETY: Each pointer targets a distinct `Buf` inside `ws`.
    unsafe {
        gpu_free(&raw mut (*ws).visual_indices);
        gpu_free(&raw mut (*ws).up);
        gpu_free(&raw mut (*ws).gate);
        gpu_free(&raw mut (*ws).vh);
        gpu_free(&raw mut (*ws).kh);
        gpu_free(&raw mut (*ws).qh);
        gpu_free(&raw mut (*ws).v);
        gpu_free(&raw mut (*ws).k);
        gpu_free(&raw mut (*ws).q);
        gpu_free(&raw mut (*ws).xb);
        gpu_free(&raw mut (*ws).norm);
        gpu_free(&raw mut (*ws).pos_ids);
        gpu_free(&raw mut (*ws).ids);
    }
}

/// Returns the GPU workspace bytes needed by one text-encoder pass over `seq_len` tokens with
/// `visual_count` DeepStack visual positions.
///
/// # Safety
/// `seq_len` must be non-negative so byte counts do not overflow.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_workspace_bytes(
    seq_len: c_int,
    visual_count: c_int,
) -> u64 {
    let seq = seq_len as u64;
    let padded_m = seq.next_multiple_of(u64::from(TILE_M));
    let padded_attn = seq.next_multiple_of(u64::from(ATTN_PAD));
    let int_b = size_of::<c_int>() as u64;
    let f32_b = size_of::<f32>() as u64;
    let bf16_b = size_of::<u16>() as u64;
    let mut bytes = 0u64;
    bytes += seq * int_b;
    bytes += seq * (MINIMAX_H3_POS_AXES as u64) * int_b;
    bytes += seq * (MINIMAX_H3_TEXT_DIM as u64) * f32_b;
    bytes += padded_m * (QWEN_FFN_DIM as u64) * bf16_b;
    bytes += seq * (QWEN_Q_WIDTH as u64) * f32_b;
    bytes += 2 * seq * (QWEN_KV_WIDTH as u64) * f32_b;
    bytes +=
        ((QWEN_HEADS + 2 * QWEN_KV_HEADS) as u64) * padded_attn * (QWEN_HEAD_DIM as u64) * bf16_b;
    bytes += 2 * seq * (QWEN_FFN_DIM as u64) * f32_b;
    if visual_count > 0 {
        bytes += (visual_count as u64) * int_b;
    }
    bytes
}

/// Allocates transient GPU buffers for encoding `seq_len` tokens, returning `false` on refusal.
///
/// # Safety
/// `enc` must point to a live [`MinimaxH3TextEncoder`] and `ws` must be writable.
unsafe fn alloc_workspace(
    enc: *mut MinimaxH3TextEncoder,
    seq_len: c_int,
    visual_count: c_int,
    ws: *mut TextWorkspace,
) -> bool {
    // SAFETY: Initializes every `Buf` in `ws` under `enc.workspace_slot`.
    unsafe {
        *ws = TextWorkspace::default();
        let seq = seq_len as usize;
        let padded_m = (seq_len as u32).next_multiple_of(TILE_M) as usize;
        let padded_attn = (seq_len as u32).next_multiple_of(ATTN_PAD) as usize;
        let gpu = (*enc).gpu;
        let slot = &raw mut (*enc).workspace_slot;
        (*ws).ids = gpu_try_alloc_required(gpu, slot, seq * size_of::<c_int>());
        (*ws).pos_ids = gpu_try_alloc_required(
            gpu,
            slot,
            seq * (MINIMAX_H3_POS_AXES as usize) * size_of::<c_int>(),
        );
        (*ws).norm = gpu_try_alloc_required(
            gpu,
            slot,
            seq * (MINIMAX_H3_TEXT_DIM as usize) * size_of::<f32>(),
        );
        (*ws).xb = gpu_try_alloc_required(
            gpu,
            slot,
            padded_m * (QWEN_FFN_DIM as usize) * size_of::<u16>(),
        );
        (*ws).q =
            gpu_try_alloc_required(gpu, slot, seq * (QWEN_Q_WIDTH as usize) * size_of::<f32>());
        (*ws).k =
            gpu_try_alloc_required(gpu, slot, seq * (QWEN_KV_WIDTH as usize) * size_of::<f32>());
        (*ws).v =
            gpu_try_alloc_required(gpu, slot, seq * (QWEN_KV_WIDTH as usize) * size_of::<f32>());
        (*ws).qh = gpu_try_alloc_required(
            gpu,
            slot,
            (QWEN_HEADS as usize) * padded_attn * (QWEN_HEAD_DIM as usize) * size_of::<u16>(),
        );
        (*ws).kh = gpu_try_alloc_required(
            gpu,
            slot,
            (QWEN_KV_HEADS as usize) * padded_attn * (QWEN_HEAD_DIM as usize) * size_of::<u16>(),
        );
        (*ws).vh = gpu_try_alloc_required(
            gpu,
            slot,
            (QWEN_KV_HEADS as usize) * padded_attn * (QWEN_HEAD_DIM as usize) * size_of::<u16>(),
        );
        (*ws).gate =
            gpu_try_alloc_required(gpu, slot, seq * (QWEN_FFN_DIM as usize) * size_of::<f32>());
        (*ws).up =
            gpu_try_alloc_required(gpu, slot, seq * (QWEN_FFN_DIM as usize) * size_of::<f32>());
        if visual_count > 0 {
            (*ws).visual_indices =
                gpu_try_alloc_required(gpu, slot, (visual_count as usize) * size_of::<c_int>());
        }
        let ok = (*ws).ids.is_valid()
            && (*ws).pos_ids.is_valid()
            && (*ws).norm.is_valid()
            && (*ws).xb.is_valid()
            && (*ws).q.is_valid()
            && (*ws).k.is_valid()
            && (*ws).v.is_valid()
            && (*ws).qh.is_valid()
            && (*ws).kh.is_valid()
            && (*ws).vh.is_valid()
            && (*ws).gate.is_valid()
            && (*ws).up.is_valid()
            && (visual_count <= 0 || (*ws).visual_indices.is_valid());
        if !ok {
            free_workspace(ws);
        }
        ok
    }
}

/// Encodes FP32 activations `x` into padded BF16 rows in `xb`, applying `pre_quant_scale` when
/// `lin.has_pre_scale` is non-zero.
///
/// # Safety
/// `enc`, `cmd`, `x`, `xb`, and `lin` must point to live objects sized for `seq_len` rows.
unsafe fn stage_bf16_x(
    enc: *const MinimaxH3TextEncoder,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    xb: *const Buf,
    lin: *const Nvfp4Lin,
    seq_len: c_int,
) {
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        let padded_m = (seq_len as u32).next_multiple_of(TILE_M);
        let k_u = (*lin).k as u32;
        let xp = Bf16XParam {
            m: seq_len as u32,
            k: k_u,
            lda: k_u,
            has_scale: (*lin).has_pre_scale as u32,
        };
        let scale_buf = if (*lin).has_pre_scale != 0 {
            &raw const (*lin).pre_scale
        } else {
            &raw const (*enc).inv_freq
        };
        gpu_select_kernel(cmd, (*enc).k_x_bf16);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, scale_buf, 0);
        gpu_bind_buffer(cmd, 2, xb, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const xp).cast::<c_void>(),
            size_of::<Bf16XParam>(),
        );
        gpu_run_kernel(
            cmd,
            (k_u / MINIMAX_H3_VEC4_WIDTH).div_ceil(BF16X_THREADS),
            padded_m,
            1,
            BF16X_THREADS,
            1,
            1,
        );
    }
}

/// Dispatches an NVFP4 linear projection from pre-staged BF16 activations `xb`.
///
/// # Safety
/// `enc`, `cmd`, `xb`, `lin`, and `y` must point to live objects sized for `seq_len` rows.
unsafe fn run_nvfp4_from_xb(
    enc: *const MinimaxH3TextEncoder,
    cmd: *mut GpuCommandBuffer,
    xb: *const Buf,
    lin: *const Nvfp4Lin,
    y: *const Buf,
    seq_len: c_int,
) {
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        let seq_u = seq_len as u32;
        let n_u = (*lin).n as u32;
        let k_u = (*lin).k as u32;
        let mp = Nvfp4MMParam {
            m: seq_u,
            n: n_u,
            k: k_u,
            ldy: n_u,
            scale2: (*lin).scale2,
        };
        gpu_select_kernel(cmd, (*enc).k_mm_nvfp4);
        gpu_bind_buffer(cmd, 0, &raw const (*lin).w, 0);
        gpu_bind_buffer(cmd, 1, &raw const (*lin).scale, 0);
        gpu_bind_buffer(cmd, 2, xb, 0);
        gpu_bind_buffer(cmd, 3, y, 0);
        gpu_copy_bytes(
            cmd,
            4,
            (&raw const mp).cast::<c_void>(),
            size_of::<Nvfp4MMParam>(),
        );
        gpu_run_kernel(
            cmd,
            n_u.div_ceil(TILE_N),
            seq_u.div_ceil(TILE_M),
            1,
            MM_THREADS,
            1,
            1,
        );
    }
}

/// Encodes RMSNorm of `seq_len` rows of `MINIMAX_H3_TEXT_DIM` floats.
///
/// # Safety
/// `enc`, `cmd`, `x`, `w`, and `y` must point to live objects sized for `seq_len` rows.
unsafe fn run_rmsnorm(
    enc: *const MinimaxH3TextEncoder,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    w: *const Buf,
    y: *const Buf,
    seq_len: c_int,
) {
    let p = RmsNormParam {
        n: MINIMAX_H3_TEXT_DIM as u32,
        eps: QWEN_RMS_EPS,
    };
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        gpu_select_kernel(cmd, (*enc).k_rmsnorm);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, w, 0);
        gpu_bind_buffer(cmd, 2, y, 0);
        gpu_copy_bytes(
            cmd,
            3,
            (&raw const p).cast::<c_void>(),
            size_of::<RmsNormParam>(),
        );
        gpu_run_kernel(cmd, seq_len as u32, 1, 1, NORM_THREADS, 1, 1);
    }
}

/// Encodes in-place residual addition `x += y` for `count` floats.
///
/// # Safety
/// `enc`, `cmd`, `x`, and `y` must point to live objects holding at least `count` floats.
unsafe fn run_add(
    enc: *const MinimaxH3TextEncoder,
    cmd: *mut GpuCommandBuffer,
    x: *const Buf,
    y: *const Buf,
    count: u32,
) {
    // SAFETY: Caller supplies live buffers and an active command buffer.
    unsafe {
        gpu_select_kernel(cmd, (*enc).k_add);
        gpu_bind_buffer(cmd, 0, x, 0);
        gpu_bind_buffer(cmd, 1, y, 0);
        gpu_copy_bytes(
            cmd,
            2,
            (&raw const count).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(cmd, count.div_ceil(ELEM_THREADS), 1, 1, ELEM_THREADS, 1, 1);
    }
}

/// Runs Qwen3-VL layers 0 through 49 on `seq_len` tokens and writes unnormalized FP32 hidden
/// states (`seq_len` by `MINIMAX_H3_TEXT_DIM`) into `out_hidden`.
///
/// Negative entries in `ids` preserve rows pre-filled from `embeds_override`. When `pos_ids` is
/// null, position `i` receives `(i, i, i)`. When `deepstack` is non-null, its 3 nullable buffer
/// pointers (`visual_count` by `5120` FP32) are added at `visual_indices` after layers 0, 1,
/// and 2. Returns `1` on success or `0` on load failure, allocation refusal, or stop request.
///
/// # Safety
/// `enc`, `ids` (`seq_len` elements), and `out_hidden` (`>= seq_len * 5120` floats) must be
/// live. Optional `pos_ids` (`seq_len * 3`), `embeds_override` (`seq_len * 5120` floats),
/// `deepstack` (3 `*const Buf`), `visual_indices` (`visual_count`), and `hooks` must be valid
/// when non-null.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_encode_tokens(
    enc: *mut MinimaxH3TextEncoder,
    ids: *const c_int,
    pos_ids: *const c_int,
    embeds_override: *const Buf,
    deepstack: *const *const Buf,
    visual_indices: *const c_int,
    visual_count: c_int,
    seq_len: c_int,
    out_hidden: *mut Buf,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    if seq_len <= 0 {
        die_msg("text encoder requires at least one token");
    }
    let seq = seq_len as usize;
    let hidden_bytes = seq * (MINIMAX_H3_TEXT_DIM as usize) * size_of::<f32>();
    // SAFETY: Uses raw pointers throughout so weight loads and cooperative yields never alias
    // live Rust `&mut` references.
    unsafe {
        if out_hidden.is_null() || (*out_hidden).size < hidden_bytes {
            die_msg("text encoder output buffer is too small");
        }
        if minimax_h3_should_stop(hooks) != 0 {
            return 0;
        }
        if minimax_h3_text_encoder_load(enc) == 0 {
            return 0;
        }

        let wslot = weight_group_slot((*enc).weights);
        let was_pinned = (*wslot).pins;
        memory_pin(wslot, 1);
        let mut ws = TextWorkspace::default();
        if !alloc_workspace(enc, seq_len, visual_count, &raw mut ws) {
            memory_pin(wslot, was_pinned as c_int);
            return 0;
        }

        ptr::copy_nonoverlapping(ids, ws.ids.ptr.cast::<c_int>(), seq);
        let pos_dst = ws.pos_ids.ptr.cast::<c_int>();
        let axes = MINIMAX_H3_POS_AXES as usize;
        if !pos_ids.is_null() {
            ptr::copy_nonoverlapping(pos_ids, pos_dst, seq * axes);
        } else {
            for i in 0..seq_len {
                let base = (i as usize) * axes;
                *pos_dst.add(base) = i;
                *pos_dst.add(base + 1) = i;
                *pos_dst.add(base + 2) = i;
            }
        }
        if visual_count > 0 && !visual_indices.is_null() {
            ptr::copy_nonoverlapping(
                visual_indices,
                ws.visual_indices.ptr.cast::<c_int>(),
                visual_count as usize,
            );
        }
        if !embeds_override.is_null() {
            ptr::copy_nonoverlapping((*embeds_override).ptr, (*out_hidden).ptr, hidden_bytes);
        }

        let seq_u = seq_len as u32;
        let padded_attn = seq_u.next_multiple_of(ATTN_PAD);
        let dim = MINIMAX_H3_TEXT_DIM as u32;
        let hidden_count = seq_u * dim;
        let ffn_count = seq_u * (QWEN_FFN_DIM as u32);
        let gpu = (*enc).gpu;

        // Token embedding lookup (skips negative IDs pre-filled by embeds_override).
        let mut cmd = gpu_begin(gpu);
        gpu_select_kernel(&raw mut cmd, (*enc).k_embed);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const (*enc).embed_w, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const (*enc).embed_scale, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.ids, 0);
        gpu_bind_buffer(&raw mut cmd, 3, out_hidden, 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const dim).cast::<c_void>(),
            size_of::<u32>(),
        );
        gpu_run_kernel(
            &raw mut cmd,
            dim / EMBED_THREADS,
            seq_u,
            1,
            EMBED_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        let mut prev_cmd = cmd.number;

        // Run layers 0 through 49, yielding cooperatively between layers.
        if !hooks.is_null() && !(*hooks).prefill_rows_now.is_null() {
            *(*hooks).prefill_rows_now = seq_len;
        }
        let layers_ptr = (&raw const (*enc).layers).cast::<QwenLayer>();
        let mut stopped = false;
        for i in 0..MINIMAX_H3_TEXT_LAYERS {
            if minimax_h3_should_stop(hooks) != 0 {
                stopped = true;
                break;
            }
            if !hooks.is_null() && !(*hooks).prefill_layer.is_null() {
                *(*hooks).prefill_layer = i + 1;
            }
            let layer = layers_ptr.add(i as usize);
            cmd = gpu_begin(gpu);

            // Self-attention: RMSNorm -> Q/K/V -> QK-Norm + MRoPE -> causal GQA -> O.
            run_rmsnorm(
                enc,
                &raw mut cmd,
                out_hidden,
                &raw const (*layer).input_norm,
                &raw const ws.norm,
                seq_len,
            );
            stage_bf16_x(
                enc,
                &raw mut cmd,
                &raw const ws.norm,
                &raw const ws.xb,
                &raw const (*layer).q_proj,
                seq_len,
            );
            run_nvfp4_from_xb(
                enc,
                &raw mut cmd,
                &raw const ws.xb,
                &raw const (*layer).q_proj,
                &raw const ws.q,
                seq_len,
            );
            run_nvfp4_from_xb(
                enc,
                &raw mut cmd,
                &raw const ws.xb,
                &raw const (*layer).k_proj,
                &raw const ws.k,
                seq_len,
            );
            run_nvfp4_from_xb(
                enc,
                &raw mut cmd,
                &raw const ws.xb,
                &raw const (*layer).v_proj,
                &raw const ws.v,
                seq_len,
            );

            let hp = QwenHeadsParam {
                rows: seq_u,
                padded: padded_attn,
                eps: QWEN_RMS_EPS,
            };
            gpu_select_kernel(&raw mut cmd, (*enc).k_heads);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.q, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws.k, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.v, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const (*layer).q_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const (*layer).k_norm, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const (*enc).inv_freq, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const ws.pos_ids, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const ws.qh, 0);
            gpu_bind_buffer(&raw mut cmd, 8, &raw const ws.kh, 0);
            gpu_bind_buffer(&raw mut cmd, 9, &raw const ws.vh, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                10,
                (&raw const hp).cast::<c_void>(),
                size_of::<QwenHeadsParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (QWEN_HEADS + 2 * QWEN_KV_HEADS) as u32,
                padded_attn,
                1,
                QWEN_ROPE_PAIRS as u32,
                1,
                1,
            );

            let ap = QwenAttendParam {
                rows: seq_u,
                padded: padded_attn,
            };
            gpu_select_kernel(&raw mut cmd, (*enc).k_attend);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.qh, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws.kh, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.vh, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const ws.q, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const ap).cast::<c_void>(),
                size_of::<QwenAttendParam>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                seq_u.div_ceil(ATTN_PAD) * (QWEN_HEADS as u32),
                1,
                1,
                MM_THREADS,
                1,
                1,
            );

            stage_bf16_x(
                enc,
                &raw mut cmd,
                &raw const ws.q,
                &raw const ws.xb,
                &raw const (*layer).o_proj,
                seq_len,
            );
            run_nvfp4_from_xb(
                enc,
                &raw mut cmd,
                &raw const ws.xb,
                &raw const (*layer).o_proj,
                &raw const ws.norm,
                seq_len,
            );
            run_add(
                enc,
                &raw mut cmd,
                out_hidden,
                &raw const ws.norm,
                hidden_count,
            );

            // Feed-forward: RMSNorm -> gate/up -> SwiGLU -> down -> residual add.
            run_rmsnorm(
                enc,
                &raw mut cmd,
                out_hidden,
                &raw const (*layer).post_norm,
                &raw const ws.norm,
                seq_len,
            );
            stage_bf16_x(
                enc,
                &raw mut cmd,
                &raw const ws.norm,
                &raw const ws.xb,
                &raw const (*layer).gate_proj,
                seq_len,
            );
            run_nvfp4_from_xb(
                enc,
                &raw mut cmd,
                &raw const ws.xb,
                &raw const (*layer).gate_proj,
                &raw const ws.gate,
                seq_len,
            );
            run_nvfp4_from_xb(
                enc,
                &raw mut cmd,
                &raw const ws.xb,
                &raw const (*layer).up_proj,
                &raw const ws.up,
                seq_len,
            );

            gpu_select_kernel(&raw mut cmd, (*enc).k_swiglu);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const ws.gate, 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const ws.up, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.gate, 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const ffn_count).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(
                &raw mut cmd,
                ffn_count.div_ceil(ELEM_THREADS),
                1,
                1,
                ELEM_THREADS,
                1,
                1,
            );

            stage_bf16_x(
                enc,
                &raw mut cmd,
                &raw const ws.gate,
                &raw const ws.xb,
                &raw const (*layer).down_proj,
                seq_len,
            );
            run_nvfp4_from_xb(
                enc,
                &raw mut cmd,
                &raw const ws.xb,
                &raw const (*layer).down_proj,
                &raw const ws.norm,
                seq_len,
            );
            run_add(
                enc,
                &raw mut cmd,
                out_hidden,
                &raw const ws.norm,
                hidden_count,
            );

            // DeepStack: add visual features at image token positions after layers 0..3.
            if i < MINIMAX_H3_TEXT_DEEPSTACK_LAYERS && !deepstack.is_null() && visual_count > 0 {
                let ds_buf = *deepstack.add(i as usize);
                if !ds_buf.is_null() {
                    let dp = AddIndexedParam {
                        count: visual_count as u32,
                        dim,
                    };
                    gpu_select_kernel(&raw mut cmd, (*enc).k_add_indexed);
                    gpu_bind_buffer(&raw mut cmd, 0, out_hidden, 0);
                    gpu_bind_buffer(&raw mut cmd, 1, ds_buf, 0);
                    gpu_bind_buffer(&raw mut cmd, 2, &raw const ws.visual_indices, 0);
                    gpu_copy_bytes(
                        &raw mut cmd,
                        3,
                        (&raw const dp).cast::<c_void>(),
                        size_of::<AddIndexedParam>(),
                    );
                    gpu_run_kernel(
                        &raw mut cmd,
                        dim / EMBED_THREADS,
                        visual_count as u32,
                        1,
                        EMBED_THREADS,
                        1,
                        1,
                    );
                }
            }

            gpu_commit(&raw mut cmd);
            if minimax_h3_hooks_contended(hooks) != 0 {
                minimax_h3_gpu_wait_hooks(gpu, cmd.number, hooks);
                prev_cmd = 0;
            } else {
                minimax_h3_gpu_wait_hooks(gpu, prev_cmd, hooks);
                prev_cmd = cmd.number;
            }
        }

        minimax_h3_gpu_wait(gpu, prev_cmd);
        if !stopped && !hooks.is_null() && !(*hooks).prefill_rows_total.is_null() {
            *(*hooks).prefill_rows_total += seq_len as u64;
        }
        if !hooks.is_null() && !(*hooks).prefill_layer.is_null() {
            *(*hooks).prefill_layer = 0;
        }
        if !hooks.is_null() && !(*hooks).prefill_rows_now.is_null() {
            *(*hooks).prefill_rows_now = 0;
        }
        free_workspace(&raw mut ws);
        memory_pin(wslot, was_pinned as c_int);
        memory_touch(wslot);
        c_int::from(!stopped)
    }
}

/// Convenience wrapper for text-only prompts: tokenizes `prompt` (truncating to 4096 tokens),
/// allocates `out_hidden` in `out_slot`, runs the text encoder with optional `hooks`, and sets
/// `*out_seq_len`. Returns `1` on success or `0` on failure.
///
/// # Safety
/// `enc`, `out_slot`, `out_hidden`, and `out_seq_len` must point to live objects; `prompt` and
/// `hooks` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn minimax_h3_text_encoder_encode_prompt(
    enc: *mut MinimaxH3TextEncoder,
    prompt: *const c_char,
    out_slot: *mut MemorySlot,
    out_hidden: *mut Buf,
    out_seq_len: *mut c_int,
    hooks: *const MinimaxH3RunHooks,
) -> c_int {
    let mut ids = [0 as c_int; MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as usize];
    // SAFETY: Caller supplies live encoder, slot, output pointers, and nullable prompt/hooks.
    unsafe {
        let seq_len = minimax_h3_text_encoder_tokenize(
            enc,
            prompt,
            ids.as_mut_ptr(),
            MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS,
        );
        let bytes = (seq_len as usize) * (MINIMAX_H3_TEXT_DIM as usize) * size_of::<f32>();
        let mut hidden = gpu_try_alloc_required((*enc).gpu, out_slot, bytes);
        if !hidden.is_valid() {
            return 0;
        }
        if minimax_h3_text_encoder_encode_tokens(
            enc,
            ids.as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            seq_len,
            &raw mut hidden,
            hooks,
        ) == 0
        {
            gpu_free(&raw mut hidden);
            return 0;
        }
        *out_hidden = hidden;
        *out_seq_len = seq_len;
        1
    }
}
