//! Auxiliary CTC word-timestamp aligner (`model-ctc-bf16.safetensors`) for
//! Nemotron-3.5-Transcribe: embedded SentencePiece BPE tokenizer with Darts
//! `nmt_nfkc` normalization, UTF-8/CJK word splitting, 2x ConvTranspose1d
//! temporal upsampling, 2-layer bridging Transformer, scaled residual blend,
//! chunked 23863-class log-softmax gather, and streaming banded CTC Viterbi
//! forced alignment.

use core::f64::consts::LOG2_E;
use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use std::collections::HashMap;
use std::ffi::CString;

use crate::base::die_msg;
use crate::engine::pass::{PassWait, pass_wait};
use crate::engine::safetensors::{
    Tensor as StTensor, TensorIndex, tensor_index_close, tensor_index_open_file,
};
use crate::engine::weights::{
    WeightGroup, weight_group_add_alias, weight_group_add_generated, weight_group_add_vector,
    weight_group_free, weight_group_load, weight_group_new, weight_group_required_bytes,
    weight_group_resident_bytes, weight_group_slot,
};
use crate::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_begin, gpu_bind_buffer, gpu_commit, gpu_copy_bytes,
    gpu_find_kernel, gpu_free, gpu_run_kernel, gpu_select_kernel, gpu_sync, gpu_try_alloc_required,
};
use crate::memory::{MemoryAccount, MemorySlot, memory_pin};

use super::audio::{
    NEMO_AUDIO_CTX_LEFT_TOKENS, NEMO_AUDIO_CTX_RIGHT_TOKENS, NEMO_AUDIO_ONLINE_TOKENS,
};
use super::params::{
    EMPTY_BUF, align_up, bf16_to_f32, c_alloc_zeroed, copy_cstr_to_c_heap, copy_slice_to_c_heap,
    f32_to_bf16, get_tensor, has_tensor, pread_tensor_slice, to_weight_tensor, vec_filled,
    write_c_error,
};

/// Hidden width of the CTC upsampler and bridging Transformer.
pub const NEMO_CTC_DIM: usize = 1280;
/// Attention head count of the CTC bridging Transformer.
pub const NEMO_CTC_HEADS: usize = 16;
/// Per-head width of the CTC bridging Transformer.
pub const NEMO_CTC_HEAD_DIM: usize = 80;
/// Half of rotated RoPE dimensions per head.
pub const NEMO_CTC_HALF_ROT: usize = 20;
/// Feed-forward intermediate width of the CTC bridging Transformer.
pub const NEMO_CTC_FFN: usize = 640;
/// Layer count of the CTC bridging Transformer.
pub const NEMO_CTC_LAYERS: usize = 2;
/// Temporal upsampling factor converting 80 ms frames to 40 ms frames.
pub const NEMO_CTC_UP_FACTOR: usize = 2;
/// Number of non-blank SentencePiece vocabulary pieces.
pub const NEMO_CTC_VOCAB: usize = 23_862;
/// Class index reserved for the CTC blank symbol.
pub const NEMO_CTC_BLANK_ID: usize = 23_862;
/// Total output classes including the trailing blank symbol.
pub const NEMO_CTC_CLASSES: usize = NEMO_CTC_VOCAB + 1;
/// Duration of one upsampled CTC frame in seconds (40 ms).
pub const NEMO_CTC_FRAME_SECONDS: f64 = 0.04;

/// Checkpoint filename holding the optional CTC timestamp weights.
const CTC_FILENAME: &str = "model-ctc-bf16.safetensors";
/// Default scalar multiplier blending bridged Transformer states into upsampled states.
const DEFAULT_RESIDUAL_SCALE: f32 = 0.1;
/// Variance epsilon for CTC LayerNorm kernels.
const CTC_LN_EPS: f32 = 1e-5;
/// Base frequency for CTC rotary position embeddings.
const CTC_ROPE_BASE: f64 = 10_000.0;
/// Minimum reported word duration in seconds when clamping timestamps.
const CTC_MIN_WORD_SECONDS: f64 = 0.005;
/// End-time emission lag offset added to aligned word end frames in seconds.
const CTC_END_OFFSET_SECONDS: f64 = 0.12;
/// Fraction of expanded CTC states defining the diagonal Viterbi half-band.
const CTC_BAND_RATIO: f64 = 0.12;
/// Minimum diagonal Viterbi half-band width in expanded states.
const CTC_BAND_MIN_STATES: usize = 512;
/// Frame-by-state DP cell threshold above which banded Viterbi runs first.
const CTC_FULL_VITERBI_CELLS: i64 = 16_000_000;
/// Precomputed RoPE table length covering long windowed CTC chunks with margin.
const CTC_MAX_ROPE_LEN: usize = 2048;
/// Maximum upsampled frames evaluated per vocabulary projection chunk.
const CTC_LOGIT_CHUNK: usize = 256;
/// Row chunk size when streaming F32 matrices to BF16 during weight loading.
const CTC_F32_LOAD_ROWS: usize = 256;
/// Maximum BPE tokens accepted per transcript word during alignment.
const CTC_MAX_WORD_TOKENS: usize = 256;
/// Initial minimum backpointer byte buffer capacity.
const VIT_MIN_BP_BYTES: usize = 256;
/// Number of fused attention projections packed into `w_qkv`.
const QKV_COUNT: usize = 3;
/// Vector width for `float4` GPU kernels.
const VEC4_WIDTH: usize = 4;

/// Matrix tile dimension matching `nemotron_audio.metal`.
const CTC_TILE: usize = 64;
/// Threadgroup width for tiled BF16 matrix multiplication and FlashAttention.
const CTC_MM_THREADS: u32 = 128;
/// Threadgroup width for LayerNorm and log-softmax gather kernels.
const CTC_ROW_THREADS: u32 = 256;
/// Threadgroup width for even/odd frame interleave kernel.
const CTC_PACK_THREADS: u32 = 64;
/// Threadgroup width for residual blend kernel.
const CTC_RESID_THREADS: u32 = 256;
/// Activation selector for identity output.
const CTC_ACT_NONE: u32 = 0;
/// Activation selector for exact GELU output.
const CTC_ACT_GELU: u32 = 1;

/// Protobuf wire type for unsigned varint values.
const PB_WIRE_VARINT: u32 = 0;
/// Protobuf wire type for 64-bit fixed-width values.
const PB_WIRE_FIXED64: u32 = 1;
/// Protobuf wire type for length-delimited byte fields.
const PB_WIRE_BYTES: u32 = 2;
/// Protobuf wire type for 32-bit fixed-width values.
const PB_WIRE_FIXED32: u32 = 5;
/// `ModelProto.pieces` field number.
const SPM_FIELD_PIECES: u32 = 1;
/// `ModelProto.normalizer_spec` field number.
const SPM_FIELD_NORM_SPEC: u32 = 3;
/// `SentencePiece.piece` field number.
const SPM_PIECE_STR: u32 = 1;
/// `SentencePiece.score` field number.
const SPM_PIECE_SCORE: u32 = 2;
/// `SentencePiece.type` field number.
const SPM_PIECE_TYPE: u32 = 3;
/// `NormalizerSpec.precompiled_charsmap` field number.
const SPM_NORM_CHARSMAP: u32 = 2;
/// SentencePiece normal token type code.
const SPM_TYPE_NORMAL: c_int = 1;
/// SentencePiece unknown token type code.
const SPM_TYPE_UNKNOWN: c_int = 2;
/// SentencePiece user-defined special token type code.
const SPM_TYPE_USER_DEFINED: c_int = 4;

/// SentencePiece word-boundary marker (U+2581) encoded in UTF-8.
const SPM_SPACE_UTF8: &[u8] = b"\xE2\x96\x81";

/// Leaf indicator bit in Darts double-array trie units.
const DARTS_LEAF_BIT: u32 = 1u32 << 31;
/// Mask extracting the replacement pool byte offset from a Darts leaf unit.
const DARTS_VALUE_MASK: u32 = DARTS_LEAF_BIT - 1;
/// Bit shift of the `has_leaf` flag inside a Darts transition unit.
const DARTS_HAS_LEAF_SHIFT: u32 = 8;
/// Extension shift bit multiplying the transition offset by 256 when set.
const DARTS_EXT_BIT: u32 = 1u32 << 9;
/// Right shift turning `DARTS_EXT_BIT` into a left shift amount (0 or 8).
const DARTS_EXT_SHIFT: u32 = 6;
/// Bit shift locating the transition offset inside a Darts unit.
const DARTS_OFFSET_SHIFT: u32 = 10;
/// Bit mask verifying the incoming label byte against a Darts unit.
const DARTS_LABEL_MASK: u32 = DARTS_LEAF_BIT | 0xFF;

/// Two-bit Viterbi backpointer indicating self-loop (`s -> s`).
const VIT_STAY: u8 = 0;
/// Two-bit Viterbi backpointer indicating single step (`s - 1 -> s`).
const VIT_PREV1: u8 = 1;
/// Two-bit Viterbi backpointer indicating blank-skip transition (`s - 2 -> s`).
const VIT_PREV2: u8 = 2;
/// Bit mask covering one two-bit Viterbi backpointer code.
const VIT_CODE_MASK: u8 = 3;

/// Number of Viterbi alignment attempts (diagonal banded, then full band).
const VITERBI_MAX_ATTEMPTS: usize = 2;

/// One aligned word span referencing UTF-8 byte offsets in the input transcript.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NemoCtcWord {
    /// Start byte offset (inclusive) of this word in the UTF-8 transcript.
    pub byte_start: c_int,
    /// End byte offset (exclusive) of this word in the UTF-8 transcript.
    pub byte_end: c_int,
    /// Aligned word start time in seconds within `[0, duration]`.
    pub start: c_double,
    /// Aligned word end time in seconds within `[start, duration]`.
    pub end: c_double,
}

/// LayerNorm kernel parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CtcLnParam {
    /// Row width in floats.
    dim: u32,
    /// Non-zero rounds outputs to BF16.
    round: u32,
    /// LayerNorm variance epsilon.
    eps: f32,
}

/// Tiled BF16 matrix multiplication parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CtcMmParam {
    /// Active input rows.
    m: u32,
    /// Output width.
    n: u32,
    /// Inner width.
    k: u32,
    /// 64-aligned weight row count.
    w_rows: u32,
    /// Activation selector constant.
    act: u32,
    /// Non-zero adds bias vector.
    has_bias: u32,
    /// Non-zero adds residual matrix.
    has_res: u32,
    /// Non-zero rounds outputs to BF16.
    round: u32,
    /// Unused FP8 scale field retained for shared kernel parameter layout.
    scale: f32,
}

/// Fused QKV split, QK-norm, and RoPE parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CtcQkvParam {
    /// Sequence rows.
    rows: u32,
    /// 64-aligned head-major sequence stride.
    seq_stride: u32,
    /// Attention head count.
    heads: u32,
    /// Width per attention head.
    head_dim: u32,
    /// Half of rotated dimensions per head.
    half_rot: u32,
    /// Non-zero applies per-head Q and K LayerNorm.
    qk_norm: u32,
    /// Per-head LayerNorm epsilon.
    eps: f32,
}

/// Bidirectional FlashAttention parameters matching `nemotron_audio.metal`.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CtcAttnParam {
    /// Sequence rows.
    rows: u32,
    /// 64-aligned head-major sequence stride.
    seq_stride: u32,
    /// Attention head count.
    heads: u32,
    /// Attention scale multiplied by `log2(e)`.
    log2_scale: f32,
}

/// Even/odd upsampled frame interleave kernel parameters.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CtcInterleaveParam {
    /// Input encoder frame count before 2x interleave.
    frames: u32,
    /// Feature width in floats (multiple of 4).
    dim: u32,
}

/// Scaled residual blend kernel parameters (`up + scale * bridged`).
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CtcResidParam {
    /// Total `float4` vector elements.
    count4: u32,
    /// Non-zero rounds outputs to BF16.
    round: u32,
    /// Scalar multiplier on the bridged Transformer output.
    scale: f32,
}

/// Chunked vocabulary log-softmax gather and argmax kernel parameters.
#[repr(C)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CtcLogSoftmaxParam {
    /// Active chunk row count.
    rows: u32,
    /// Full CTC class count including blank.
    vocab: u32,
    /// Number of gathered target columns.
    n_gather: u32,
}

/// Compile-time ABI checks for `NemoCtcWord` and Metal parameter structs.
const _: () = {
    assert!(size_of::<NemoCtcWord>() == 24);
    assert!(size_of::<CtcLnParam>() == 12);
    assert!(size_of::<CtcMmParam>() == 36);
    assert!(size_of::<CtcQkvParam>() == 28);
    assert!(size_of::<CtcAttnParam>() == 16);
    assert!(size_of::<CtcInterleaveParam>() == 8);
    assert!(size_of::<CtcResidParam>() == 12);
    assert!(size_of::<CtcLogSoftmaxParam>() == 12);
};

/// Decodes one UTF-8 codepoint from the start of non-empty `bytes`, returning `(codepoint, len)`.
/// Invalid byte sequences yield the raw leading byte with length `1`.
fn utf8_decode(bytes: &[u8]) -> (u32, usize) {
    let b0 = bytes[0];
    if b0 < 0x80 {
        return (u32::from(b0), 1);
    }
    if (b0 & 0xE0) == 0xC0 && bytes.len() >= 2 && (bytes[1] & 0xC0) == 0x80 {
        let cp = (u32::from(b0 & 0x1F) << 6) | u32::from(bytes[1] & 0x3F);
        return (cp, 2);
    }
    if (b0 & 0xF0) == 0xE0
        && bytes.len() >= 3
        && (bytes[1] & 0xC0) == 0x80
        && (bytes[2] & 0xC0) == 0x80
    {
        let cp = (u32::from(b0 & 0x0F) << 12)
            | (u32::from(bytes[1] & 0x3F) << 6)
            | u32::from(bytes[2] & 0x3F);
        return (cp, 3);
    }
    if (b0 & 0xF8) == 0xF0
        && bytes.len() >= 4
        && (bytes[1] & 0xC0) == 0x80
        && (bytes[2] & 0xC0) == 0x80
        && (bytes[3] & 0xC0) == 0x80
    {
        let cp = (u32::from(b0 & 0x07) << 18)
            | (u32::from(bytes[1] & 0x3F) << 12)
            | (u32::from(bytes[2] & 0x3F) << 6)
            | u32::from(bytes[3] & 0x3F);
        return (cp, 4);
    }
    (u32::from(b0), 1)
}

/// One SentencePiece vocabulary entry with an owned NUL-terminated UTF-8 buffer.
struct SpmPiece {
    /// NUL-terminated UTF-8 piece spelling (`text_nul.len() == byte_len + 1`).
    text_nul: Box<[u8]>,
    /// Piece merge priority score (higher merges earlier).
    score: f32,
    /// SentencePiece piece type code.
    kind: c_int,
}

impl SpmPiece {
    /// Returns the piece bytes excluding the trailing NUL terminator.
    fn as_bytes(&self) -> &[u8] {
        &self.text_nul[..self.text_nul.len() - 1]
    }
}

/// Loaded SentencePiece BPE tokenizer parsed from a serialized `ModelProto`.
pub struct NemoSpmTokenizer {
    /// Vocabulary pieces indexed by piece ID.
    pieces: Vec<SpmPiece>,
    /// Vocabulary ID of the unknown token piece.
    unk_id: c_int,
    /// Lookup map from normal piece UTF-8 bytes to first matching piece ID.
    normal_map: HashMap<Box<[u8]>, c_int>,
    /// Vocabulary IDs of user-defined special tokens.
    user_ids: Vec<c_int>,
    /// Darts double-array trie units for `nmt_nfkc` normalization.
    trie: Vec<u32>,
    /// NUL-terminated UTF-8 replacement string pool indexed by Darts leaf values.
    pool: Vec<u8>,
}

/// Reads an unsigned protobuf varint starting at `*pos` inside `buf`.
fn pb_read_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
    }
    None
}

/// Skips one protobuf field of `wire_type` starting at `*pos` inside `buf`.
fn pb_skip(buf: &[u8], pos: &mut usize, wire_type: u32) -> bool {
    match wire_type {
        PB_WIRE_VARINT => pb_read_varint(buf, pos).is_some(),
        PB_WIRE_FIXED64 => {
            if buf.len() - *pos < 8 {
                return false;
            }
            *pos += 8;
            true
        }
        PB_WIRE_BYTES => {
            let Some(len) = pb_read_varint(buf, pos) else {
                return false;
            };
            let Ok(len_us) = usize::try_from(len) else {
                return false;
            };
            if len_us > buf.len() - *pos {
                return false;
            }
            *pos += len_us;
            true
        }
        PB_WIRE_FIXED32 => {
            if buf.len() - *pos < 4 {
                return false;
            }
            *pos += 4;
            true
        }
        _ => false,
    }
}

/// Parses one `SentencePiece` submessage from `buf`.
fn pb_parse_piece(buf: &[u8]) -> Option<SpmPiece> {
    let mut text: Option<Box<[u8]>> = None;
    let mut score = 0.0f32;
    let mut kind = SPM_TYPE_NORMAL;
    let mut pos = 0usize;
    while pos < buf.len() {
        let tag = pb_read_varint(buf, &mut pos)?;
        let fn_num = (tag >> 3) as u32;
        let wire = (tag & 7) as u32;
        if fn_num == SPM_PIECE_STR && wire == PB_WIRE_BYTES {
            let slen = usize::try_from(pb_read_varint(buf, &mut pos)?).ok()?;
            if slen > buf.len() - pos {
                return None;
            }
            let mut owned = Vec::with_capacity(slen + 1);
            owned.extend_from_slice(&buf[pos..pos + slen]);
            owned.push(0);
            text = Some(owned.into_boxed_slice());
            pos += slen;
        } else if fn_num == SPM_PIECE_SCORE && wire == PB_WIRE_FIXED32 {
            if buf.len() - pos < 4 {
                return None;
            }
            let raw: [u8; 4] = buf[pos..pos + 4].try_into().ok()?;
            score = f32::from_le_bytes(raw);
            pos += 4;
        } else if fn_num == SPM_PIECE_TYPE && wire == PB_WIRE_VARINT {
            kind = pb_read_varint(buf, &mut pos)? as c_int;
        } else if !pb_skip(buf, &mut pos, wire) {
            return None;
        }
    }
    let text_nul = text.unwrap_or_else(|| Box::from([0u8]));
    Some(SpmPiece {
        text_nul,
        score,
        kind,
    })
}

/// Parses a `NormalizerSpec.precompiled_charsmap` blob into Darts trie and string pool.
fn parse_precompiled_charsmap(buf: &[u8]) -> Option<(Vec<u32>, Vec<u8>)> {
    if buf.len() < 4 {
        return None;
    }
    let trie_bytes = u32::from_le_bytes(buf[..4].try_into().ok()?) as usize;
    if trie_bytes < 4 || !trie_bytes.is_multiple_of(4) || trie_bytes > buf.len() - 4 {
        return None;
    }
    let trie_slice = &buf[4..4 + trie_bytes];
    let mut trie = Vec::with_capacity(trie_bytes / 4);
    for chunk in trie_slice.as_chunks::<4>().0 {
        trie.push(u32::from_le_bytes(*chunk));
    }
    let pool_slice = &buf[4 + trie_bytes..];
    let mut pool = Vec::with_capacity(pool_slice.len() + 1);
    pool.extend_from_slice(pool_slice);
    pool.push(0);
    Some((trie, pool))
}

/// Looks up a user-defined special token by exact UTF-8 bytes.
fn spm_lookup_user(tk: &NemoSpmTokenizer, word: &[u8]) -> Option<c_int> {
    tk.user_ids
        .iter()
        .find(|&&id| tk.pieces[id as usize].as_bytes() == word)
        .copied()
}

/// Finds the longest Darts double-array trie prefix match at the start of `src`.
fn darts_longest_match<'a>(tk: &'a NemoSpmTokenizer, src: &[u8]) -> Option<(usize, &'a [u8])> {
    if tk.trie.is_empty() || src.is_empty() {
        return None;
    }
    let mut node = 0u32;
    let mut unit = tk.trie[0];
    node ^= (unit >> DARTS_OFFSET_SHIFT).wrapping_shl((unit & DARTS_EXT_BIT) >> DARTS_EXT_SHIFT);
    let mut best_len = 0usize;
    let mut best_val = 0usize;
    for (i, &b) in src.iter().enumerate() {
        node ^= u32::from(b);
        let idx = node as usize;
        if idx >= tk.trie.len() {
            break;
        }
        unit = tk.trie[idx];
        if (unit & DARTS_LABEL_MASK) != u32::from(b) {
            break;
        }
        node ^=
            (unit >> DARTS_OFFSET_SHIFT).wrapping_shl((unit & DARTS_EXT_BIT) >> DARTS_EXT_SHIFT);
        if ((unit >> DARTS_HAS_LEAF_SHIFT) & 1) != 0 {
            let leaf_idx = node as usize;
            if leaf_idx >= tk.trie.len() {
                break;
            }
            best_len = i + 1;
            best_val = (tk.trie[leaf_idx] & DARTS_VALUE_MASK) as usize;
        }
    }
    let pool_len = tk.pool.len().saturating_sub(1);
    if best_len > 0 && best_val < pool_len {
        let tail = &tk.pool[best_val..];
        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        return Some((best_len, &tail[..end]));
    }
    None
}

/// Normalizes `text` into a Rust `Vec<u8>` using the optional tokenizer's Darts map.
fn normalize_bytes(tk: Option<&NemoSpmTokenizer>, text: &[u8]) -> Vec<u8> {
    let mut dst = Vec::with_capacity(text.len() + 16);
    let mut i = 0usize;
    while i < text.len() {
        if let Some(tok) = tk
            && let Some((mlen, repl)) = darts_longest_match(tok, &text[i..])
        {
            dst.extend_from_slice(repl);
            i += mlen;
        } else {
            let (_, clen) = utf8_decode(&text[i..]);
            dst.extend_from_slice(&text[i..i + clen]);
            i += clen;
        }
    }
    dst
}

/// Parses a SentencePiece BPE `ModelProto` byte buffer into a tokenizer handle.
/// Returns null if the buffer is malformed or contains no pieces.
///
/// # Safety
/// When `proto_len > 0`, `proto` must point to `proto_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_spm_open_bytes(
    proto: *const u8,
    proto_len: usize,
) -> *mut NemoSpmTokenizer {
    if proto.is_null() || proto_len == 0 {
        return ptr::null_mut();
    }
    // SAFETY: Caller provides `proto_len` readable bytes.
    let buf = unsafe { core::slice::from_raw_parts(proto, proto_len) };

    let mut pieces: Vec<SpmPiece> = Vec::with_capacity(256);
    let mut unk_id: c_int = 0;
    let mut trie: Vec<u32> = Vec::new();
    let mut pool: Vec<u8> = Vec::new();
    let mut pos = 0usize;

    while pos < buf.len() {
        let Some(tag) = pb_read_varint(buf, &mut pos) else {
            return ptr::null_mut();
        };
        let fn_num = (tag >> 3) as u32;
        let wire = (tag & 7) as u32;
        if fn_num == SPM_FIELD_PIECES && wire == PB_WIRE_BYTES {
            let Some(raw_len) = pb_read_varint(buf, &mut pos) else {
                return ptr::null_mut();
            };
            let Ok(mlen) = usize::try_from(raw_len) else {
                return ptr::null_mut();
            };
            if mlen > buf.len() - pos {
                return ptr::null_mut();
            }
            let Some(piece) = pb_parse_piece(&buf[pos..pos + mlen]) else {
                return ptr::null_mut();
            };
            if piece.kind == SPM_TYPE_UNKNOWN {
                unk_id = pieces.len() as c_int;
            }
            pieces.push(piece);
            pos += mlen;
        } else if fn_num == SPM_FIELD_NORM_SPEC && wire == PB_WIRE_BYTES {
            let Some(raw_len) = pb_read_varint(buf, &mut pos) else {
                return ptr::null_mut();
            };
            let Ok(mlen) = usize::try_from(raw_len) else {
                return ptr::null_mut();
            };
            if mlen > buf.len() - pos {
                return ptr::null_mut();
            }
            let nbuf = &buf[pos..pos + mlen];
            let mut npos = 0usize;
            while npos < nbuf.len() {
                let Some(ntag) = pb_read_varint(nbuf, &mut npos) else {
                    return ptr::null_mut();
                };
                let nfn = (ntag >> 3) as u32;
                let nwt = (ntag & 7) as u32;
                if nfn == SPM_NORM_CHARSMAP && nwt == PB_WIRE_BYTES {
                    let Some(raw_clen) = pb_read_varint(nbuf, &mut npos) else {
                        return ptr::null_mut();
                    };
                    let Ok(clen) = usize::try_from(raw_clen) else {
                        return ptr::null_mut();
                    };
                    if clen > nbuf.len() - npos {
                        return ptr::null_mut();
                    }
                    if clen > 0 {
                        let Some((parsed_trie, parsed_pool)) =
                            parse_precompiled_charsmap(&nbuf[npos..npos + clen])
                        else {
                            return ptr::null_mut();
                        };
                        trie = parsed_trie;
                        pool = parsed_pool;
                    }
                    npos += clen;
                } else if !pb_skip(nbuf, &mut npos, nwt) {
                    return ptr::null_mut();
                }
            }
            pos += mlen;
        } else if !pb_skip(buf, &mut pos, wire) {
            return ptr::null_mut();
        }
    }

    if pieces.is_empty() {
        return ptr::null_mut();
    }

    let mut normal_map = HashMap::with_capacity(pieces.len());
    let mut user_ids = Vec::new();
    for (idx, piece) in pieces.iter().enumerate() {
        let id = idx as c_int;
        if piece.kind == SPM_TYPE_USER_DEFINED {
            user_ids.push(id);
        } else if piece.kind == SPM_TYPE_NORMAL {
            normal_map
                .entry(Box::<[u8]>::from(piece.as_bytes()))
                .or_insert(id);
        }
    }

    Box::into_raw(Box::new(NemoSpmTokenizer {
        pieces,
        unk_id,
        normal_map,
        user_ids,
        trie,
        pool,
    }))
}

/// Releases all memory owned by `tk`.
///
/// # Safety
/// `tk` must be null or a pointer returned by opening a tokenizer with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_spm_close(tk: *mut NemoSpmTokenizer) {
    if !tk.is_null() {
        // SAFETY: Reclaims uniquely owned `Box<NemoSpmTokenizer>`.
        unsafe { drop(Box::from_raw(tk)) };
    }
}

/// Returns the number of vocabulary pieces in `tk`, or `0` when null.
///
/// # Safety
/// `tk` must be null or point to a live `NemoSpmTokenizer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_spm_vocab_size(tk: *const NemoSpmTokenizer) -> c_int {
    if tk.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies a live `NemoSpmTokenizer`.
    unsafe { (*tk).pieces.len() as c_int }
}

/// Returns the NUL-terminated UTF-8 spelling of piece `id`, or `""` if out of range.
///
/// # Safety
/// `tk` must be null or point to a live `NemoSpmTokenizer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_spm_piece(tk: *const NemoSpmTokenizer, id: c_int) -> *const c_char {
    if tk.is_null() || id < 0 {
        return c"".as_ptr();
    }
    // SAFETY: Caller supplies a live `NemoSpmTokenizer`.
    let pieces = unsafe { &(*tk).pieces };
    match pieces.get(id as usize) {
        Some(p) => p.text_nul.as_ptr().cast::<c_char>(),
        None => c"".as_ptr(),
    }
}

/// Applies the precompiled `nmt_nfkc` character map to `text[..len]`, writing a
/// C-heap NUL-terminated string into `*out` and its byte length into `*out_len`.
///
/// # Safety
/// `tk` may be null or live; when `len > 0`, `text` must be readable for `len` bytes;
/// `out` must be writable and `out_len` may be null or writable. Caller frees `*out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_spm_normalize(
    tk: *const NemoSpmTokenizer,
    text: *const c_char,
    len: usize,
    out: *mut *mut c_char,
    out_len: *mut usize,
) {
    let tk_ref = if tk.is_null() {
        None
    } else {
        // SAFETY: Caller supplies a live `NemoSpmTokenizer`.
        Some(unsafe { &*tk })
    };
    let input = if len == 0 || text.is_null() {
        &[]
    } else {
        // SAFETY: Caller supplies `len` readable bytes.
        unsafe { core::slice::from_raw_parts(text.cast::<u8>(), len) }
    };
    let normalized = normalize_bytes(tk_ref, input);
    let c_buf = copy_cstr_to_c_heap(&normalized);
    // SAFETY: Caller supplies writable `out` and optional writable `out_len`.
    unsafe {
        if !out.is_null() {
            *out = c_buf;
        } else {
            libc::free(c_buf.cast::<c_void>());
        }
        if !out_len.is_null() {
            *out_len = normalized.len();
        }
    }
}

/// Doubly-linked symbol node maintained during score-ordered BPE merging.
#[derive(Clone, Copy)]
struct BpeSym {
    /// Previous symbol index, or `-1` at the start of the word.
    prev: i32,
    /// Next symbol index, or `-1` at the end of the word.
    next: i32,
    /// Starting byte offset inside the normalized word buffer.
    start: usize,
    /// Byte length inside the normalized word buffer (`0` once absorbed by a merge).
    len: usize,
}

/// Candidate adjacent BPE merge ordered by descending score then ascending left index.
#[derive(Clone, Copy)]
struct BpeMerge {
    /// Merge priority score from the vocabulary.
    score: f32,
    /// Left symbol index.
    left: usize,
    /// Right symbol index.
    right: usize,
    /// Combined byte length when queued.
    merged_len: usize,
}

/// Returns whether candidate `a` takes merge priority over candidate `b`.
fn bpe_merge_better(a: BpeMerge, b: BpeMerge) -> bool {
    if a.score != b.score {
        a.score > b.score
    } else {
        a.left < b.left
    }
}

/// Binary max-heap of adjacent BPE merge candidates.
#[derive(Default)]
struct BpeHeap {
    /// Heap-ordered candidate entries.
    items: Vec<BpeMerge>,
}

impl BpeHeap {
    /// Inserts one candidate merge into the heap.
    fn push(&mut self, m: BpeMerge) {
        let mut i = self.items.len();
        self.items.push(m);
        while i > 0 {
            let p = (i - 1) / 2;
            if !bpe_merge_better(self.items[i], self.items[p]) {
                break;
            }
            self.items.swap(i, p);
            i = p;
        }
    }

    /// Removes and returns the highest-priority candidate merge.
    fn pop(&mut self) -> Option<BpeMerge> {
        if self.items.is_empty() {
            return None;
        }
        let top = self.items[0];
        let last = self.items.pop()?;
        if !self.items.is_empty() {
            self.items[0] = last;
            let mut i = 0usize;
            let len = self.items.len();
            loop {
                let l = 2 * i + 1;
                let r = l + 1;
                let mut best = i;
                if l < len && bpe_merge_better(self.items[l], self.items[best]) {
                    best = l;
                }
                if r < len && bpe_merge_better(self.items[r], self.items[best]) {
                    best = r;
                }
                if best == i {
                    break;
                }
                self.items.swap(i, best);
                i = best;
            }
        }
        Some(top)
    }
}

/// Queues a merge candidate if `syms[left]` followed by `syms[right]` is a normal piece.
fn bpe_try_pair(
    tk: &NemoSpmTokenizer,
    buf: &[u8],
    syms: &[BpeSym],
    left: i32,
    right: i32,
    heap: &mut BpeHeap,
) {
    if left < 0 || right < 0 {
        return;
    }
    let li = left as usize;
    let ri = right as usize;
    if syms[li].len == 0 || syms[ri].len == 0 {
        return;
    }
    let merged_len = syms[li].len + syms[ri].len;
    let slice = &buf[syms[li].start..syms[li].start + merged_len];
    if let Some(&id) = tk.normal_map.get(slice) {
        heap.push(BpeMerge {
            score: tk.pieces[id as usize].score,
            left: li,
            right: ri,
            merged_len,
        });
    }
}

/// Encodes one UTF-8 word into BPE piece IDs written to `out[..max]`.
///
/// # Safety
/// `tk` must be null or live; when `len > 0`, `word` must be readable for `len` bytes;
/// when `max > 0`, `out` must be writable for `max` `c_int` slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_spm_encode_word(
    tk: *const NemoSpmTokenizer,
    word: *const c_char,
    len: usize,
    add_prefix: c_int,
    out: *mut c_int,
    max: c_int,
) -> c_int {
    if tk.is_null() || word.is_null() || len == 0 || max <= 0 || out.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies live `tk`, readable `word[..len]`, and writable `out[..max]`.
    let (tk_ref, word_bytes, out_slice) = unsafe {
        (
            &*tk,
            core::slice::from_raw_parts(word.cast::<u8>(), len),
            core::slice::from_raw_parts_mut(out, max as usize),
        )
    };

    if let Some(uid) = spm_lookup_user(tk_ref, word_bytes) {
        out_slice[0] = uid;
        return 1;
    }

    let norm = normalize_bytes(Some(tk_ref), word_bytes);
    let mut buf = Vec::with_capacity(norm.len() * SPM_SPACE_UTF8.len() + SPM_SPACE_UTF8.len());
    if add_prefix != 0 {
        buf.extend_from_slice(SPM_SPACE_UTF8);
    }
    for &b in &norm {
        if b == b' ' {
            buf.extend_from_slice(SPM_SPACE_UTF8);
        } else {
            buf.push(b);
        }
    }
    if buf.is_empty() {
        return 0;
    }

    let mut syms: Vec<BpeSym> = Vec::with_capacity(buf.len());
    let mut pos = 0usize;
    while pos < buf.len() {
        let (_, clen) = utf8_decode(&buf[pos..]);
        let idx = syms.len() as i32;
        if let Some(prev) = syms.last_mut() {
            prev.next = idx;
        }
        syms.push(BpeSym {
            prev: idx - 1,
            next: -1,
            start: pos,
            len: clen,
        });
        pos += clen;
    }

    let mut heap = BpeHeap::default();
    for i in 0..syms.len().saturating_sub(1) {
        bpe_try_pair(tk_ref, &buf, &syms, i as i32, (i + 1) as i32, &mut heap);
    }

    while let Some(m) = heap.pop() {
        if syms[m.left].len == 0 || syms[m.right].len == 0 {
            continue;
        }
        if syms[m.left].next != m.right as i32 {
            continue;
        }
        if syms[m.left].len + syms[m.right].len != m.merged_len {
            continue;
        }
        let after = syms[m.right].next;
        syms[m.left].len = m.merged_len;
        syms[m.left].next = after;
        if after >= 0 {
            syms[after as usize].prev = m.left as i32;
        }
        syms[m.right].len = 0;
        let prev_idx = syms[m.left].prev;
        let next_idx = syms[m.left].next;
        bpe_try_pair(tk_ref, &buf, &syms, prev_idx, m.left as i32, &mut heap);
        bpe_try_pair(tk_ref, &buf, &syms, m.left as i32, next_idx, &mut heap);
    }

    let mut count = 0usize;
    let mut idx: i32 = 0;
    while idx >= 0 && count < out_slice.len() {
        let sym = syms[idx as usize];
        if sym.len > 0 {
            let piece_bytes = &buf[sym.start..sym.start + sym.len];
            let id = tk_ref
                .normal_map
                .get(piece_bytes)
                .copied()
                .unwrap_or(tk_ref.unk_id);
            out_slice[count] = id;
            count += 1;
        }
        idx = sym.next;
    }
    count as c_int
}

/// Decodes piece `ids[..count]` into a C-heap NUL-terminated UTF-8 string,
/// replacing SentencePiece word-boundary markers with ASCII spaces.
///
/// # Safety
/// `tk` may be null or live; when `count > 0`, `ids` must be readable for `count` items.
/// Caller frees the returned pointer via `free()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_spm_decode(
    tk: *const NemoSpmTokenizer,
    ids: *const c_int,
    count: c_int,
) -> *mut c_char {
    if tk.is_null() || ids.is_null() || count <= 0 {
        return copy_cstr_to_c_heap(&[]);
    }
    // SAFETY: Caller provides live `tk` and `count` readable piece IDs.
    let (tk_ref, id_slice) = unsafe { (&*tk, core::slice::from_raw_parts(ids, count as usize)) };
    let mut out = Vec::with_capacity(64);
    for &id in id_slice {
        if id < 0 {
            continue;
        }
        let Some(piece) = tk_ref.pieces.get(id as usize) else {
            continue;
        };
        let bytes = piece.as_bytes();
        let mut j = 0usize;
        while j < bytes.len() {
            if bytes[j..].starts_with(SPM_SPACE_UTF8) {
                if !out.is_empty() {
                    out.push(b' ');
                }
                j += SPM_SPACE_UTF8.len();
            } else {
                out.push(bytes[j]);
                j += 1;
            }
        }
    }
    copy_cstr_to_c_heap(&out)
}

/// Returns whether Unicode codepoint `cp` acts as a word-breaking space.
const fn is_space_cp(cp: u32) -> bool {
    cp <= 0x20 || cp == 0x00A0 || cp == 0x3000
}

/// Returns whether Unicode codepoint `cp` is a CJK ideograph or Japanese kana character.
const fn is_cjk_char(cp: u32) -> bool {
    matches!(
        cp,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF
    )
}

/// Returns whether Unicode codepoint `cp` is trailing CJK sentence punctuation.
const fn is_cjk_punct(cp: u32) -> bool {
    matches!(
        cp,
        0x3001..=0x303F
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
    )
}

/// Splits UTF-8 `transcript[..len]` into byte-offset word spans stored in a `Vec`.
fn split_words_vec(transcript: &[u8]) -> Vec<NemoCtcWord> {
    let mut words: Vec<NemoCtcWord> = Vec::new();
    let mut i = 0usize;
    while i < transcript.len() {
        let (cp, clen) = utf8_decode(&transcript[i..]);
        if is_space_cp(cp) {
            i += clen;
            continue;
        }
        let tok_start = i;
        let mut in_non_cjk = false;
        let mut run_start = i;
        while i < transcript.len() {
            let (cp2, clen2) = utf8_decode(&transcript[i..]);
            if is_space_cp(cp2) {
                break;
            }
            if is_cjk_char(cp2) {
                if in_non_cjk && i > run_start {
                    words.push(NemoCtcWord {
                        byte_start: run_start as c_int,
                        byte_end: i as c_int,
                        start: 0.0,
                        end: 0.0,
                    });
                    in_non_cjk = false;
                }
                let c_start = i;
                i += clen2;
                while i < transcript.len() {
                    let (next_cp, nlen) = utf8_decode(&transcript[i..]);
                    if !is_cjk_punct(next_cp) {
                        break;
                    }
                    i += nlen;
                }
                words.push(NemoCtcWord {
                    byte_start: c_start as c_int,
                    byte_end: i as c_int,
                    start: 0.0,
                    end: 0.0,
                });
                run_start = i;
            } else if is_cjk_punct(cp2)
                && !in_non_cjk
                && let Some(prev) = words.last_mut()
                && prev.byte_end == i as c_int
            {
                i += clen2;
                prev.byte_end = i as c_int;
                run_start = i;
            } else {
                if !in_non_cjk {
                    run_start = i;
                    in_non_cjk = true;
                }
                i += clen2;
            }
        }
        if in_non_cjk && i > run_start {
            words.push(NemoCtcWord {
                byte_start: run_start as c_int,
                byte_end: i as c_int,
                start: 0.0,
                end: 0.0,
            });
        }
        if i == tok_start {
            i += 1;
        }
    }
    words
}

/// Splits UTF-8 `transcript[..len]` into word spans referencing byte offsets in `transcript`.
///
/// # Safety
/// When `len > 0`, `transcript` must be readable for `len` bytes; `out_words` and `out_count`
/// must be writable. Caller frees non-null `*out_words` via `free()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_split_words(
    transcript: *const c_char,
    len: usize,
    out_words: *mut *mut NemoCtcWord,
    out_count: *mut c_int,
) {
    // SAFETY: Caller supplies writable output pointers.
    unsafe {
        if !out_words.is_null() {
            *out_words = ptr::null_mut();
        }
        if !out_count.is_null() {
            *out_count = 0;
        }
    }
    if transcript.is_null() || len == 0 {
        return;
    }
    // SAFETY: Caller supplies `len` readable bytes.
    let bytes = unsafe { core::slice::from_raw_parts(transcript.cast::<u8>(), len) };
    let words = split_words_vec(bytes);
    if words.is_empty() {
        return;
    }
    let raw = copy_slice_to_c_heap(&words);
    // SAFETY: Caller supplies writable output pointers.
    unsafe {
        if !out_words.is_null() {
            *out_words = raw;
        } else {
            libc::free(raw.cast::<c_void>());
        }
        if !out_count.is_null() {
            *out_count = words.len() as c_int;
        }
    }
}

/// Computes the minimum CTC frame count required to emit `tokens`.
fn viterbi_min_frames(tokens: &[c_int]) -> usize {
    if tokens.is_empty() {
        return 0;
    }
    let repeats = tokens.windows(2).filter(|pair| pair[0] == pair[1]).count();
    tokens.len() + repeats
}

/// Streaming frame-by-frame CTC Viterbi aligner with two-bit packed backpointers.
struct CtcViterbi<'a> {
    /// Total expected CTC frames.
    total_frames: usize,
    /// Target token sequence length.
    n_tokens: usize,
    /// Expanded CTC state count (`2 * n_tokens + 1`).
    n_states: usize,
    /// Column index of the CTC blank class inside gathered log-probability rows.
    blank_slot: usize,
    /// Half-width of the diagonal DP band (`n_states` disables banding).
    band_half: usize,
    /// Count of frames stepped so far.
    cur_frame: usize,
    /// Target token IDs `[n_tokens]`.
    tokens: &'a [c_int],
    /// Gathered column indices `[n_tokens]`.
    token_slot: &'a [c_int],
    /// Earliest reachable frame per expanded state.
    min_t: Vec<usize>,
    /// Minimum remaining frames required from each expanded state.
    rem_t: Vec<usize>,
    /// Inclusive lower active state bound per frame.
    row_lo: Vec<usize>,
    /// Inclusive upper active state bound per frame.
    row_hi: Vec<usize>,
    /// Starting bit offset into `bp_bytes` per frame.
    row_bit_off: Vec<u64>,
    /// Two-bit packed transition backpointers.
    bp_bytes: Vec<u8>,
    /// Cumulative bit length written to `bp_bytes`.
    bp_bits: u64,
    /// Previous frame DP score row `[n_states]`.
    prev_dp: Vec<f32>,
    /// Current frame DP score row `[n_states]`.
    curr_dp: Vec<f32>,
}

impl<'a> CtcViterbi<'a> {
    /// Initializes a streaming CTC Viterbi aligner (`band_half == 0` uses the full band).
    fn new(
        total_frames: usize,
        tokens: &'a [c_int],
        token_slot: &'a [c_int],
        blank_slot: usize,
        band_half: usize,
    ) -> Option<Self> {
        let n_tokens = tokens.len();
        if total_frames == 0 || n_tokens == 0 || token_slot.len() != n_tokens {
            return None;
        }
        if total_frames < viterbi_min_frames(tokens) {
            return None;
        }
        let n_states = 2 * n_tokens + 1;
        let eff_band = if band_half > 0 { band_half } else { n_states };

        let mut min_t = vec_filled(0usize, n_states);
        let mut rem_t = vec_filled(0usize, n_states);
        for s in 2..n_states {
            let mut best = min_t[s - 1] + 1;
            if can_skip_state(tokens, s) && min_t[s - 2] + 1 < best {
                best = min_t[s - 2] + 1;
            }
            min_t[s] = best;
        }
        for s in (0..n_states - 2).rev() {
            let mut best = rem_t[s + 1] + 1;
            if can_skip_state(tokens, s + 2) && rem_t[s + 2] + 1 < best {
                best = rem_t[s + 2] + 1;
            }
            rem_t[s] = best;
        }

        let est_w = (eff_band.saturating_mul(2).saturating_add(1)).min(n_states);
        let est_bits = (total_frames as u64)
            .saturating_mul(est_w as u64)
            .saturating_mul(2);
        let est_bytes = (est_bits.div_ceil(8) as usize).max(VIT_MIN_BP_BYTES);

        Some(Self {
            total_frames,
            n_tokens,
            n_states,
            blank_slot,
            band_half: eff_band,
            cur_frame: 0,
            tokens,
            token_slot,
            min_t,
            rem_t,
            row_lo: vec_filled(0usize, total_frames),
            row_hi: vec_filled(0usize, total_frames),
            row_bit_off: vec_filled(0u64, total_frames),
            bp_bytes: vec_filled(0u8, est_bytes),
            bp_bits: 0,
            prev_dp: vec_filled(f32::NEG_INFINITY, n_states),
            curr_dp: vec_filled(f32::NEG_INFINITY, n_states),
        })
    }

    /// Returns the gathered log-probability column index emitted by expanded state `s`.
    #[inline]
    fn state_col(&self, s: usize) -> usize {
        if (s & 1) != 0 {
            self.token_slot[s >> 1] as usize
        } else {
            self.blank_slot
        }
    }

    /// Grows `bp_bytes` geometrically so it holds at least `total_bits` bits.
    fn ensure_bp(&mut self, total_bits: u64) {
        let need = total_bits.div_ceil(8) as usize;
        if need <= self.bp_bytes.len() {
            return;
        }
        let mut ncap = self.bp_bytes.len().max(VIT_MIN_BP_BYTES);
        while ncap < need {
            ncap = ncap.saturating_mul(2);
        }
        let add = ncap - self.bp_bytes.len();
        if self.bp_bytes.try_reserve_exact(add).is_err() {
            die_msg(&format!("out of memory ({ncap} bytes)"));
        }
        self.bp_bytes.resize(ncap, 0);
    }

    /// Advances Viterbi DP by one CTC frame using gathered log-probabilities `logp`.
    fn step(&mut self, logp: &[f32]) {
        let t = self.cur_frame;
        self.cur_frame += 1;
        let s_count = self.n_states;
        let rem_frames = self.total_frames - 1 - t;

        if t == 0 {
            self.row_lo[0] = 0;
            self.row_hi[0] = 1;
            self.row_bit_off[0] = self.bp_bits;
            self.bp_bits += 4;
            self.ensure_bp(self.bp_bits);
            self.prev_dp[0] = logp[self.state_col(0)];
            self.prev_dp[1] = logp[self.state_col(1)];
            return;
        }

        let lo_f = self
            .rem_t
            .partition_point(|&r| r > rem_frames)
            .min(s_count - 1);
        let count_le = self.min_t[lo_f..].partition_point(|&mt| mt <= t);
        let hi_f = if count_le == 0 {
            lo_f
        } else {
            lo_f + count_le - 1
        };

        let mut s_lo = lo_f;
        let mut s_hi = hi_f;
        if self.band_half < s_count {
            let denom = (self.total_frames - 1).max(1) as u64;
            let center = ((t as u64) * ((s_count - 1) as u64) / denom) as usize;
            let b_lo = center.saturating_sub(self.band_half);
            let b_hi = center.saturating_add(self.band_half);
            s_lo = s_lo.max(b_lo);
            s_hi = s_hi.min(b_hi);
            if s_lo > s_hi {
                s_lo = lo_f;
                s_hi = hi_f;
            }
        }

        self.row_lo[t] = s_lo;
        self.row_hi[t] = s_hi;
        let bit_off = self.bp_bits;
        self.row_bit_off[t] = bit_off;
        let width = s_hi - s_lo + 1;
        self.bp_bits += (width as u64) * 2;
        self.ensure_bp(self.bp_bits);

        let prev_lo = self.row_lo[t - 1];
        let prev_hi = self.row_hi[t - 1];
        for s in s_lo..=s_hi {
            let mut best = if (prev_lo..=prev_hi).contains(&s) {
                self.prev_dp[s]
            } else {
                f32::NEG_INFINITY
            };
            let mut code = VIT_STAY;
            if s >= 1 && (prev_lo..=prev_hi).contains(&(s - 1)) && self.prev_dp[s - 1] > best {
                best = self.prev_dp[s - 1];
                code = VIT_PREV1;
            }
            if can_skip_state(self.tokens, s)
                && (prev_lo..=prev_hi).contains(&(s - 2))
                && self.prev_dp[s - 2] > best
            {
                best = self.prev_dp[s - 2];
                code = VIT_PREV2;
            }
            self.curr_dp[s] = if best.is_finite() {
                best + logp[self.state_col(s)]
            } else {
                f32::NEG_INFINITY
            };
            let bpos = bit_off + ((s - s_lo) as u64) * 2;
            let byte_idx = (bpos >> 3) as usize;
            let shift = (bpos & 7) as u32;
            self.bp_bytes[byte_idx] =
                (self.bp_bytes[byte_idx] & !(VIT_CODE_MASK << shift)) | (code << shift);
        }

        self.prev_dp[prev_lo..=prev_hi].fill(f32::NEG_INFINITY);
        core::mem::swap(&mut self.prev_dp, &mut self.curr_dp);
    }

    /// Backtracks the optimal alignment path into `tok_first` and `tok_last`.
    fn finish(&self, tok_first: &mut [c_int], tok_last: &mut [c_int]) -> bool {
        if self.cur_frame != self.total_frames {
            return false;
        }
        let s_count = self.n_states;
        let last_t = self.total_frames - 1;
        let lo = self.row_lo[last_t];
        let hi = self.row_hi[last_t];
        let s_end = if (lo..=hi).contains(&(s_count - 1)) {
            self.prev_dp[s_count - 1]
        } else {
            f32::NEG_INFINITY
        };
        let s_pen = if (lo..=hi).contains(&(s_count - 2)) {
            self.prev_dp[s_count - 2]
        } else {
            f32::NEG_INFINITY
        };
        if !s_end.is_finite() && !s_pen.is_finite() {
            return false;
        }

        tok_first.fill(-1);
        tok_last.fill(-1);

        let mut s = if s_end >= s_pen {
            s_count - 1
        } else {
            s_count - 2
        };
        for t in (0..=last_t).rev() {
            if (s & 1) != 0 {
                let ti = s >> 1;
                tok_first[ti] = t as c_int;
                if tok_last[ti] < 0 {
                    tok_last[ti] = t as c_int;
                }
            }
            if t == 0 {
                break;
            }
            let rlo = self.row_lo[t];
            let bpos = self.row_bit_off[t] + ((s - rlo) as u64) * 2;
            let code = (self.bp_bytes[(bpos >> 3) as usize] >> ((bpos & 7) as u32)) & VIT_CODE_MASK;
            if code == VIT_PREV1 {
                s -= 1;
            } else if code == VIT_PREV2 {
                s -= 2;
            }
        }

        (0..self.n_tokens).all(|i| tok_first[i] >= 0 && tok_last[i] >= tok_first[i])
    }
}

/// Returns whether expanded state `s` may skip the preceding blank (`s - 2 -> s`).
#[inline]
fn can_skip_state(tokens: &[c_int], s: usize) -> bool {
    if (s & 1) == 0 || s < 3 {
        return false;
    }
    let tok_idx = s >> 1;
    tokens[tok_idx] != tokens[tok_idx - 1]
}

/// Runs full-band CTC Viterbi forced alignment of `tokens[..n_tokens]` against
/// gathered log-probabilities `logp[frames, n_gather]`.
///
/// # Safety
/// `logp` must hold `frames * n_gather` floats; `tokens` and `token_slot` must hold
/// `n_tokens` entries; `tok_first` and `tok_last` must hold `n_tokens` writable slots.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_viterbi_align(
    logp: *const f32,
    frames: c_int,
    n_gather: c_int,
    tokens: *const c_int,
    token_slot: *const c_int,
    n_tokens: c_int,
    blank_slot: c_int,
    tok_first: *mut c_int,
    tok_last: *mut c_int,
) -> c_int {
    if frames <= 0
        || n_gather <= 0
        || n_tokens <= 0
        || blank_slot < 0
        || logp.is_null()
        || tokens.is_null()
        || token_slot.is_null()
        || tok_first.is_null()
        || tok_last.is_null()
    {
        return 0;
    }
    let nf = frames as usize;
    let ng = n_gather as usize;
    let nt = n_tokens as usize;
    // SAFETY: Caller guarantees every slice length matches the supplied dimensions.
    let (lp, toks, slots, first, last) = unsafe {
        (
            core::slice::from_raw_parts(logp, nf * ng),
            core::slice::from_raw_parts(tokens, nt),
            core::slice::from_raw_parts(token_slot, nt),
            core::slice::from_raw_parts_mut(tok_first, nt),
            core::slice::from_raw_parts_mut(tok_last, nt),
        )
    };
    let Some(mut vit) = CtcViterbi::new(nf, toks, slots, blank_slot as usize, 0) else {
        return 0;
    };
    for t in 0..nf {
        vit.step(&lp[t * ng..(t + 1) * ng]);
    }
    c_int::from(vit.finish(first, last))
}

/// Linear projection in zero-padded BF16 `[w_rows, k]` with optional FP32 bias `[n]`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CtcLinear {
    /// Zero-padded BF16 weight matrix `[w_rows, k]`.
    w: Buf,
    /// Optional FP32 bias `[n]`.
    bias: Buf,
    /// Output width.
    n: usize,
    /// Input width.
    k: usize,
    /// 64-aligned weight row count.
    w_rows: usize,
    /// Non-zero when `bias` is registered.
    has_bias: c_int,
}

/// Weights for one CTC bridging Transformer block.
#[repr(C)]
#[derive(Clone, Copy)]
struct CtcBlock {
    /// Pre-attention LayerNorm weight `[1280]`.
    norm1_w: Buf,
    /// Pre-attention LayerNorm bias `[1280]`.
    norm1_b: Buf,
    /// Pre-FFN LayerNorm weight `[1280]`.
    norm2_w: Buf,
    /// Pre-FFN LayerNorm bias `[1280]`.
    norm2_b: Buf,
    /// Per-head query LayerNorm weight `[80]`.
    q_norm_w: Buf,
    /// Per-head query LayerNorm bias `[80]`.
    q_norm_b: Buf,
    /// Per-head key LayerNorm weight `[80]`.
    k_norm_w: Buf,
    /// Per-head key LayerNorm bias `[80]`.
    k_norm_b: Buf,
    /// Fused query-key-value projection `[3840, 1280]`.
    w_qkv: CtcLinear,
    /// Attention output projection `[1280, 1280]`.
    out_proj: CtcLinear,
    /// Feed-forward up projection `[640, 1280]`.
    ffn_up: CtcLinear,
    /// Feed-forward down projection `[1280, 640]`.
    ffn_down: CtcLinear,
}

/// Context for converting an F32 or BF16 matrix on disk into padded BF16 GPU storage.
#[repr(C)]
#[derive(Clone, Copy)]
struct CtcMatFillParam {
    /// Source safetensors matrix descriptor.
    src: StTensor,
    /// Active row count.
    n: usize,
    /// 64-aligned padded row count.
    w_rows: usize,
    /// Column count.
    k: usize,
}

/// Context for transposing one temporal offset of `ConvTranspose1d` `[dim, dim, 2]`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CtcUpFillParam {
    /// Source `ConvTranspose1d` weight descriptor.
    src: StTensor,
    /// Feature width (1280).
    dim: usize,
    /// Temporal tap offset (`0` even, `1` odd).
    k_idx: usize,
}

/// Context for generating CTC RoPE cosine or sine lookup tables.
#[repr(C)]
#[derive(Clone, Copy)]
struct CtcRopeFillParam {
    /// Maximum supported upsampled sequence length.
    max_len: usize,
    /// Half of rotated dimensions per head.
    half_rot: usize,
    /// Non-zero for sine entries, zero for cosine entries.
    is_sin: c_int,
}

/// Transient GPU workspace buffers for one CTC decoder pass, freed automatically on drop.
struct CtcScratch {
    /// Unpacked FP32 input ASR frames `[max_asr, 1280]`.
    asr_in: Buf,
    /// Even-frame upsampled projection output `[max_asr, 1280]`.
    up_even: Buf,
    /// Odd-frame upsampled projection output `[max_asr, 1280]`.
    up_odd: Buf,
    /// Interleaved upsampled frames `[max_up, 1280]`.
    up: Buf,
    /// Bridging Transformer residual stream `[max_up, 1280]`.
    h: Buf,
    /// LayerNorm scratch buffer `[max_up, 1280]`.
    norm: Buf,
    /// Post-`final_norm` bridged states `[max_up, 1280]`.
    bridged: Buf,
    /// Fused QKV projection scratch `[max_up, 3840]`.
    qkv: Buf,
    /// Head-major BF16 query buffer.
    q_hm: Buf,
    /// Head-major BF16 key buffer.
    k_hm: Buf,
    /// Head-major BF16 value buffer.
    v_hm: Buf,
    /// Attention output buffer `[max_up, 1280]`.
    attn_out: Buf,
    /// FFN intermediate activation buffer `[max_up, 640]`.
    ffn: Buf,
    /// Chunked full-vocabulary logits `[chunk, 23863]`.
    logits: Buf,
    /// Target class IDs gathered per chunk `[gather_alloc]`.
    gather_ids: Buf,
    /// Gathered log-probabilities `[chunk, gather_alloc]`.
    out_logp: Buf,
    /// Per-frame argmax class indices `[chunk]`.
    out_argmax: Buf,
}

impl Default for CtcScratch {
    fn default() -> Self {
        Self {
            asr_in: EMPTY_BUF,
            up_even: EMPTY_BUF,
            up_odd: EMPTY_BUF,
            up: EMPTY_BUF,
            h: EMPTY_BUF,
            norm: EMPTY_BUF,
            bridged: EMPTY_BUF,
            qkv: EMPTY_BUF,
            q_hm: EMPTY_BUF,
            k_hm: EMPTY_BUF,
            v_hm: EMPTY_BUF,
            attn_out: EMPTY_BUF,
            ffn: EMPTY_BUF,
            logits: EMPTY_BUF,
            gather_ids: EMPTY_BUF,
            out_logp: EMPTY_BUF,
            out_argmax: EMPTY_BUF,
        }
    }
}

impl Drop for CtcScratch {
    fn drop(&mut self) {
        let list = [
            &raw mut self.out_argmax,
            &raw mut self.out_logp,
            &raw mut self.gather_ids,
            &raw mut self.logits,
            &raw mut self.ffn,
            &raw mut self.attn_out,
            &raw mut self.v_hm,
            &raw mut self.k_hm,
            &raw mut self.q_hm,
            &raw mut self.qkv,
            &raw mut self.bridged,
            &raw mut self.norm,
            &raw mut self.h,
            &raw mut self.up,
            &raw mut self.up_odd,
            &raw mut self.up_even,
            &raw mut self.asr_in,
        ];
        for buf in list {
            // SAFETY: Each pointer targets a distinct buffer owned by `self` after GPU sync.
            unsafe {
                if (*buf).is_valid() {
                    gpu_free(buf);
                }
            }
        }
    }
}

/// Loaded Nemotron CTC timestamp decoder and forced aligner handle.
#[repr(C)]
pub struct NemoCtcAligner {
    /// Owning GPU handle.
    gpu: *mut Gpu,
    /// Workspace memory slot for transient GPU buffers.
    work: *mut MemorySlot,
    /// Open `model-ctc-bf16.safetensors` tensor index.
    index: *mut TensorIndex,
    /// Reloadable GPU weight group holding the BF16 CTC decoder weights.
    weights: *mut WeightGroup,
    /// Embedded SentencePiece BPE tokenizer.
    spm: *mut NemoSpmTokenizer,
    /// Scalar multiplier on the bridged Transformer residual branch.
    residual_scale: f32,
    /// Compiled `nemo_aud_layernorm` kernel identifier.
    k_ln: c_int,
    /// Compiled `nemo_aud_mm_bf16` kernel identifier.
    k_mm_bf16: c_int,
    /// Compiled `nemo_aud_qkv_prep` kernel identifier.
    k_qkv: c_int,
    /// Compiled `nemo_aud_flash_attn_80` kernel identifier.
    k_attn80: c_int,
    /// Compiled `nemo_ctc_interleave` kernel identifier.
    k_interleave: c_int,
    /// Compiled `nemo_ctc_residual_add` kernel identifier.
    k_resid: c_int,
    /// Compiled `nemo_ctc_log_softmax_gather` kernel identifier.
    k_logsoftmax: c_int,
    /// Precomputed RoPE cosine table `[2048, 20]`.
    rope_cos: Buf,
    /// Precomputed RoPE sine table `[2048, 20]`.
    rope_sin: Buf,
    /// Even-frame 2x `ConvTranspose1d` projection `[1280, 1280]`.
    up0: CtcLinear,
    /// Odd-frame 2x `ConvTranspose1d` projection `[1280, 1280]` sharing `up0.bias`.
    up1: CtcLinear,
    /// Bridging Transformer embedding LayerNorm weight `[1280]`.
    embed_nw: Buf,
    /// Bridging Transformer embedding LayerNorm bias `[1280]`.
    embed_nb: Buf,
    /// Bridging Transformer final LayerNorm weight `[1280]`.
    final_nw: Buf,
    /// Bridging Transformer final LayerNorm bias `[1280]`.
    final_nb: Buf,
    /// Two bridging Transformer encoder layers.
    layers: [CtcBlock; NEMO_CTC_LAYERS],
    /// CTC output vocabulary projection `[23863, 1280]` padded to `23872`.
    head: CtcLinear,
}

/// Parameters grouping one tiled BF16 matrix multiplication call in the CTC decoder.
struct CtcMmCall<'a> {
    /// Linear weight descriptor.
    lin: &'a CtcLinear,
    /// Input activation buffer.
    x: &'a Buf,
    /// Byte offset inside `x`.
    x_off: usize,
    /// Optional residual buffer added into the output.
    res: Option<&'a Buf>,
    /// Destination buffer.
    y: &'a Buf,
    /// Active input rows.
    m: usize,
    /// Activation selector constant.
    act: u32,
    /// Whether to round outputs to BF16.
    round: bool,
}

/// Streams an F32 or BF16 matrix `[n, k]` into a zero-padded BF16 GPU buffer `[w_rows, k]`.
unsafe extern "C" fn fill_mat_bf16_padded(buffer: *mut Buf, parameters: *const c_void) {
    // SAFETY: Weight group supplies a live `buffer` sized for `w_rows * k` BF16 values.
    unsafe {
        let p = &*parameters.cast::<CtcMatFillParam>();
        let total = p.w_rows * p.k;
        let dst = core::slice::from_raw_parts_mut((*buffer).ptr.cast::<u16>(), total);
        if p.src.dtype == c_int::from(b'f') {
            let mut tmp = vec_filled(0.0f32, CTC_F32_LOAD_ROWS * p.k);
            let mut r = 0usize;
            while r < p.n {
                let take = (p.n - r).min(CTC_F32_LOAD_ROWS);
                let elems = take * p.k;
                let byte_view = core::slice::from_raw_parts_mut(
                    tmp.as_mut_ptr().cast::<u8>(),
                    elems * size_of::<f32>(),
                );
                let rel_off = (r * p.k * size_of::<f32>()) as u64;
                pread_tensor_slice(p.src, rel_off, byte_view, "ctc");
                let row_dst = &mut dst[r * p.k..r * p.k + elems];
                for (o, &v) in row_dst.iter_mut().zip(tmp[..elems].iter()) {
                    *o = f32_to_bf16(v);
                }
                r += take;
            }
        } else if p.src.dtype == c_int::from(b'b') {
            let valid_bytes = p.n * p.k * size_of::<u16>();
            let byte_dst = core::slice::from_raw_parts_mut((*buffer).ptr, valid_bytes);
            pread_tensor_slice(p.src, 0, byte_dst, "ctc");
        } else {
            die_msg(&format!("ctc: unsupported matrix dtype {}", p.src.dtype));
        }
        let valid = p.n * p.k;
        if valid < total {
            dst[valid..total].fill(0);
        }
    }
}

/// Transposes one tap of `ConvTranspose1d` `[dim, dim, 2]` into BF16 row-major `[dim, dim]`.
unsafe extern "C" fn fill_upsample_half(buffer: *mut Buf, parameters: *const c_void) {
    // SAFETY: Weight group supplies a live `buffer` sized for `dim * dim` BF16 values.
    unsafe {
        let p = &*parameters.cast::<CtcUpFillParam>();
        let elems = p.dim * p.dim * NEMO_CTC_UP_FACTOR;
        let dst = core::slice::from_raw_parts_mut((*buffer).ptr.cast::<u16>(), p.dim * p.dim);
        if p.src.dtype == c_int::from(b'f') {
            let mut src = vec_filled(0.0f32, elems);
            let bytes = core::slice::from_raw_parts_mut(
                src.as_mut_ptr().cast::<u8>(),
                elems * size_of::<f32>(),
            );
            pread_tensor_slice(p.src, 0, bytes, "ctc");
            for ic in 0..p.dim {
                for oc in 0..p.dim {
                    let sidx = (ic * p.dim + oc) * NEMO_CTC_UP_FACTOR + p.k_idx;
                    dst[oc * p.dim + ic] = f32_to_bf16(src[sidx]);
                }
            }
        } else if p.src.dtype == c_int::from(b'b') {
            let mut src = vec_filled(0u16, elems);
            let bytes = core::slice::from_raw_parts_mut(
                src.as_mut_ptr().cast::<u8>(),
                elems * size_of::<u16>(),
            );
            pread_tensor_slice(p.src, 0, bytes, "ctc");
            for ic in 0..p.dim {
                for oc in 0..p.dim {
                    let sidx = (ic * p.dim + oc) * NEMO_CTC_UP_FACTOR + p.k_idx;
                    dst[oc * p.dim + ic] = src[sidx];
                }
            }
        } else {
            die_msg(&format!("ctc: unsupported upsample dtype {}", p.src.dtype));
        }
    }
}

/// Precomputes FP32 RoPE cosine or sine tables `[max_len, half_rot]`.
unsafe extern "C" fn fill_ctc_rope(buffer: *mut Buf, parameters: *const c_void) {
    // SAFETY: Weight group supplies a live `buffer` sized for `max_len * half_rot` floats.
    unsafe {
        let p = &*parameters.cast::<CtcRopeFillParam>();
        let is_sin = p.is_sin != 0;
        let dst =
            core::slice::from_raw_parts_mut((*buffer).ptr.cast::<f32>(), p.max_len * p.half_rot);
        let rot_dim = (2 * p.half_rot) as f64;
        for pos in 0..p.max_len {
            let row = &mut dst[pos * p.half_rot..(pos + 1) * p.half_rot];
            for (j, slot) in row.iter_mut().enumerate() {
                let freq = 1.0 / CTC_ROPE_BASE.powf(((2 * j) as f64) / rot_dim);
                let angle = (pos as f64) * freq;
                *slot = (if is_sin { angle.sin() } else { angle.cos() }) as f32;
            }
        }
    }
}

/// Registers a zero-padded BF16 linear projection and optional FP32 bias in `group`.
///
/// # Safety
/// `group`, `idx`, and `lin` must point to live structs at stable addresses.
unsafe fn add_ctc_linear(
    group: *mut WeightGroup,
    idx: *const TensorIndex,
    lin: *mut CtcLinear,
    w_name: &str,
    b_name: Option<&str>,
    shape: (usize, usize),
) {
    let (n, k) = shape;
    let w_rows = align_up(n, CTC_TILE);
    // SAFETY: Caller supplies live `group`, `idx`, and stable `lin`.
    unsafe {
        let wt = get_tensor(idx, w_name);
        (*lin).n = n;
        (*lin).k = k;
        (*lin).w_rows = w_rows;
        (*lin).has_bias = c_int::from(b_name.is_some());
        let mp = CtcMatFillParam {
            src: wt,
            n,
            w_rows,
            k,
        };
        weight_group_add_generated(
            group,
            &raw mut (*lin).w,
            w_rows * k * size_of::<u16>(),
            fill_mat_bf16_padded,
            (&raw const mp).cast::<c_void>(),
            size_of::<CtcMatFillParam>(),
        );
        if let Some(bn) = b_name {
            weight_group_add_vector(
                group,
                &raw mut (*lin).bias,
                to_weight_tensor(get_tensor(idx, bn)),
                0.0,
                0,
            );
        }
    }
}

/// Returns non-zero when `dir` contains a readable `model-ctc-bf16.safetensors`.
///
/// # Safety
/// `dir` must be null or a valid NUL-terminated directory path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_available(dir: *const c_char) -> c_int {
    if dir.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies a valid NUL-terminated string.
    let dir_str = unsafe { CStr::from_ptr(dir) }.to_string_lossy();
    let Ok(path) = CString::new(format!("{dir_str}/{CTC_FILENAME}")) else {
        return 0;
    };
    // SAFETY: `path` is a valid NUL-terminated filesystem path.
    c_int::from(unsafe { libc::access(path.as_ptr(), libc::R_OK) == 0 })
}

/// Opens `model-ctc-bf16.safetensors` in `dir`, parses its SentencePiece tokenizer,
/// registers its reloadable weight group, and resolves its GPU kernels.
///
/// # Safety
/// `gpu`, `account`, `work`, and NUL-terminated `dir` must remain valid while the
/// returned aligner stays open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_open(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    work: *mut MemorySlot,
    dir: *const c_char,
) -> *mut NemoCtcAligner {
    // SAFETY: Caller supplies valid pointers or nulls checked immediately below.
    unsafe {
        if gpu.is_null()
            || account.is_null()
            || work.is_null()
            || dir.is_null()
            || nemo_ctc_available(dir) == 0
        {
            return ptr::null_mut();
        }
        let dir_str = CStr::from_ptr(dir).to_string_lossy();
        let Ok(path) = CString::new(format!("{dir_str}/{CTC_FILENAME}")) else {
            return ptr::null_mut();
        };
        let idx = tensor_index_open_file(path.as_ptr());
        if idx.is_null() {
            return ptr::null_mut();
        }

        let proto_t = get_tensor(idx, "ctc_timestamp.tokenizer.model_proto");
        let mut proto_bytes = vec_filled(0u8, proto_t.size as usize);
        pread_tensor_slice(proto_t, 0, &mut proto_bytes, "ctc");
        let spm = nemo_spm_open_bytes(proto_bytes.as_ptr(), proto_bytes.len());
        drop(proto_bytes);
        if spm.is_null() || nemo_spm_vocab_size(spm) != NEMO_CTC_VOCAB as c_int {
            nemo_spm_close(spm);
            tensor_index_close(idx);
            return ptr::null_mut();
        }

        let ctc = c_alloc_zeroed::<NemoCtcAligner>(1);
        (*ctc).gpu = gpu;
        (*ctc).work = work;
        (*ctc).index = idx;
        (*ctc).spm = spm;
        (*ctc).residual_scale = DEFAULT_RESIDUAL_SCALE;

        if has_tensor(idx, "ctc_timestamp.decoder.residual_scale") {
            let rs = get_tensor(idx, "ctc_timestamp.decoder.residual_scale");
            if rs.dtype == c_int::from(b'f') && rs.size == size_of::<f32>() as u64 {
                let mut raw = [0u8; 4];
                pread_tensor_slice(rs, 0, &mut raw, "ctc");
                (*ctc).residual_scale = f32::from_le_bytes(raw);
            } else if rs.dtype == c_int::from(b'b') && rs.size == size_of::<u16>() as u64 {
                let mut raw = [0u8; 2];
                pread_tensor_slice(rs, 0, &mut raw, "ctc");
                (*ctc).residual_scale = bf16_to_f32(u16::from_le_bytes(raw));
            }
        }

        (*ctc).k_ln = gpu_find_kernel(gpu, c"nemo_aud_layernorm".as_ptr());
        (*ctc).k_mm_bf16 = gpu_find_kernel(gpu, c"nemo_aud_mm_bf16".as_ptr());
        (*ctc).k_qkv = gpu_find_kernel(gpu, c"nemo_aud_qkv_prep".as_ptr());
        (*ctc).k_attn80 = gpu_find_kernel(gpu, c"nemo_aud_flash_attn_80".as_ptr());
        (*ctc).k_interleave = gpu_find_kernel(gpu, c"nemo_ctc_interleave".as_ptr());
        (*ctc).k_resid = gpu_find_kernel(gpu, c"nemo_ctc_residual_add".as_ptr());
        (*ctc).k_logsoftmax = gpu_find_kernel(gpu, c"nemo_ctc_log_softmax_gather".as_ptr());

        let g = weight_group_new(gpu, account, c"nemotron_ctc".as_ptr());
        (*ctc).weights = g;

        let rope_bytes = CTC_MAX_ROPE_LEN * NEMO_CTC_HALF_ROT * size_of::<f32>();
        let cp = CtcRopeFillParam {
            max_len: CTC_MAX_ROPE_LEN,
            half_rot: NEMO_CTC_HALF_ROT,
            is_sin: 0,
        };
        let sp = CtcRopeFillParam {
            max_len: CTC_MAX_ROPE_LEN,
            half_rot: NEMO_CTC_HALF_ROT,
            is_sin: 1,
        };
        weight_group_add_generated(
            g,
            &raw mut (*ctc).rope_cos,
            rope_bytes,
            fill_ctc_rope,
            (&raw const cp).cast::<c_void>(),
            size_of::<CtcRopeFillParam>(),
        );
        weight_group_add_generated(
            g,
            &raw mut (*ctc).rope_sin,
            rope_bytes,
            fill_ctc_rope,
            (&raw const sp).cast::<c_void>(),
            size_of::<CtcRopeFillParam>(),
        );

        let up_w = get_tensor(idx, "ctc_timestamp.decoder.upsample.weight");
        let up_b = get_tensor(idx, "ctc_timestamp.decoder.upsample.bias");
        let up_mat_bytes = NEMO_CTC_DIM * NEMO_CTC_DIM * size_of::<u16>();
        let u0 = CtcUpFillParam {
            src: up_w,
            dim: NEMO_CTC_DIM,
            k_idx: 0,
        };
        let u1 = CtcUpFillParam {
            src: up_w,
            dim: NEMO_CTC_DIM,
            k_idx: 1,
        };
        let base_up = CtcLinear {
            w: EMPTY_BUF,
            bias: EMPTY_BUF,
            n: NEMO_CTC_DIM,
            k: NEMO_CTC_DIM,
            w_rows: NEMO_CTC_DIM,
            has_bias: 1,
        };
        (*ctc).up0 = base_up;
        (*ctc).up1 = base_up;
        weight_group_add_generated(
            g,
            &raw mut (*ctc).up0.w,
            up_mat_bytes,
            fill_upsample_half,
            (&raw const u0).cast::<c_void>(),
            size_of::<CtcUpFillParam>(),
        );
        weight_group_add_generated(
            g,
            &raw mut (*ctc).up1.w,
            up_mat_bytes,
            fill_upsample_half,
            (&raw const u1).cast::<c_void>(),
            size_of::<CtcUpFillParam>(),
        );
        weight_group_add_vector(g, &raw mut (*ctc).up0.bias, to_weight_tensor(up_b), 0.0, 0);
        weight_group_add_alias(g, &raw mut (*ctc).up1.bias, &raw const (*ctc).up0.bias);

        weight_group_add_vector(
            g,
            &raw mut (*ctc).embed_nw,
            to_weight_tensor(get_tensor(
                idx,
                "ctc_timestamp.decoder.transformer.embed_norm.weight",
            )),
            0.0,
            0,
        );
        weight_group_add_vector(
            g,
            &raw mut (*ctc).embed_nb,
            to_weight_tensor(get_tensor(
                idx,
                "ctc_timestamp.decoder.transformer.embed_norm.bias",
            )),
            0.0,
            0,
        );
        weight_group_add_vector(
            g,
            &raw mut (*ctc).final_nw,
            to_weight_tensor(get_tensor(
                idx,
                "ctc_timestamp.decoder.transformer.final_norm.weight",
            )),
            0.0,
            0,
        );
        weight_group_add_vector(
            g,
            &raw mut (*ctc).final_nb,
            to_weight_tensor(get_tensor(
                idx,
                "ctc_timestamp.decoder.transformer.final_norm.bias",
            )),
            0.0,
            0,
        );

        for l in 0..NEMO_CTC_LAYERS {
            let blk = (&raw mut (*ctc).layers).cast::<CtcBlock>().add(l);
            let pfx = format!("ctc_timestamp.decoder.transformer.layers.{l}");
            weight_group_add_vector(
                g,
                &raw mut (*blk).norm1_w,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.norm1.weight"))),
                0.0,
                0,
            );
            weight_group_add_vector(
                g,
                &raw mut (*blk).norm1_b,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.norm1.bias"))),
                0.0,
                0,
            );
            add_ctc_linear(
                g,
                idx,
                &raw mut (*blk).w_qkv,
                &format!("{pfx}.attn.w_qkv.weight"),
                None,
                (QKV_COUNT * NEMO_CTC_DIM, NEMO_CTC_DIM),
            );
            weight_group_add_vector(
                g,
                &raw mut (*blk).q_norm_w,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.attn.q_norm.weight"))),
                0.0,
                0,
            );
            weight_group_add_vector(
                g,
                &raw mut (*blk).q_norm_b,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.attn.q_norm.bias"))),
                0.0,
                0,
            );
            weight_group_add_vector(
                g,
                &raw mut (*blk).k_norm_w,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.attn.k_norm.weight"))),
                0.0,
                0,
            );
            weight_group_add_vector(
                g,
                &raw mut (*blk).k_norm_b,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.attn.k_norm.bias"))),
                0.0,
                0,
            );
            let out_b = format!("{pfx}.attn.out_proj.bias");
            add_ctc_linear(
                g,
                idx,
                &raw mut (*blk).out_proj,
                &format!("{pfx}.attn.out_proj.weight"),
                Some(&out_b),
                (NEMO_CTC_DIM, NEMO_CTC_DIM),
            );
            weight_group_add_vector(
                g,
                &raw mut (*blk).norm2_w,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.norm2.weight"))),
                0.0,
                0,
            );
            weight_group_add_vector(
                g,
                &raw mut (*blk).norm2_b,
                to_weight_tensor(get_tensor(idx, &format!("{pfx}.norm2.bias"))),
                0.0,
                0,
            );
            let up_bias = format!("{pfx}.ffn.net.0.bias");
            add_ctc_linear(
                g,
                idx,
                &raw mut (*blk).ffn_up,
                &format!("{pfx}.ffn.net.0.weight"),
                Some(&up_bias),
                (NEMO_CTC_FFN, NEMO_CTC_DIM),
            );
            let dn_bias = format!("{pfx}.ffn.net.3.bias");
            add_ctc_linear(
                g,
                idx,
                &raw mut (*blk).ffn_down,
                &format!("{pfx}.ffn.net.3.weight"),
                Some(&dn_bias),
                (NEMO_CTC_DIM, NEMO_CTC_FFN),
            );
        }

        add_ctc_linear(
            g,
            idx,
            &raw mut (*ctc).head,
            "ctc_timestamp.decoder.decoder_layers.0.weight",
            Some("ctc_timestamp.decoder.decoder_layers.0.bias"),
            (NEMO_CTC_CLASSES, NEMO_CTC_DIM),
        );

        ctc
    }
}

/// Releases all weights, file handles, tokenizer data, and memory owned by `ctc`.
///
/// # Safety
/// `ctc` must be null or a pointer returned by opening the CTC aligner with no further uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_close(ctc: *mut NemoCtcAligner) {
    if ctc.is_null() {
        return;
    }
    // SAFETY: Caller transfers sole ownership of `ctc`.
    unsafe {
        if !(*ctc).weights.is_null() {
            weight_group_free((*ctc).weights);
        }
        nemo_spm_close((*ctc).spm);
        if !(*ctc).index.is_null() {
            tensor_index_close((*ctc).index);
        }
        libc::free(ctc.cast::<c_void>());
    }
}

/// Pins or unpins the CTC weight group while an alignment call runs.
///
/// # Safety
/// `ctc` must be null or point to a live `NemoCtcAligner`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_pin(ctc: *mut NemoCtcAligner, active: c_int) {
    if ctc.is_null() {
        return;
    }
    // SAFETY: `ctc` is live.
    unsafe {
        if !(*ctc).weights.is_null() {
            memory_pin(weight_group_slot((*ctc).weights), active);
        }
    }
}

/// Returns non-zero when CTC weights are currently resident in GPU memory.
///
/// # Safety
/// `ctc` must be null or point to a live `NemoCtcAligner`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_is_loaded(ctc: *const NemoCtcAligner) -> c_int {
    if ctc.is_null() {
        return 0;
    }
    // SAFETY: `ctc` is live.
    unsafe {
        c_int::from(!(*ctc).weights.is_null() && weight_group_resident_bytes((*ctc).weights) > 0)
    }
}

/// Returns the byte footprint required to hold the CTC weights.
///
/// # Safety
/// `ctc` must be null or point to a live `NemoCtcAligner`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_weight_bytes(ctc: *const NemoCtcAligner) -> u64 {
    if ctc.is_null() {
        return 0;
    }
    // SAFETY: `ctc` is live.
    unsafe {
        if (*ctc).weights.is_null() {
            0
        } else {
            weight_group_required_bytes((*ctc).weights)
        }
    }
}

/// Allocates one required GPU scratch buffer under `work`, returning `false` on refusal.
///
/// # Safety
/// `gpu` and `work` must point to live objects.
unsafe fn try_ctc_buf(gpu: *mut Gpu, work: *mut MemorySlot, out: &mut Buf, bytes: usize) -> bool {
    // SAFETY: Caller supplies live `gpu` and `work`.
    *out = unsafe { gpu_try_alloc_required(gpu, work, bytes) };
    out.is_valid()
}

/// Allocates bounded GPU scratch buffers for windows up to `max_asr` ASR tokens.
///
/// # Safety
/// `ctc.gpu` and `ctc.work` must point to live objects.
unsafe fn alloc_ctc_scratch(
    ctc: &NemoCtcAligner,
    s: &mut CtcScratch,
    max_asr: usize,
    n_gather: usize,
) -> bool {
    let max_up = max_asr * NEMO_CTC_UP_FACTOR;
    let seq_stride = align_up(max_up, CTC_TILE);
    let chunk = max_up.min(CTC_LOGIT_CHUNK);
    let gather_alloc = n_gather.max(1);
    let asr_bytes = max_asr * NEMO_CTC_DIM * size_of::<f32>();
    let up_bytes = max_up * NEMO_CTC_DIM * size_of::<f32>();
    let hm_bytes = NEMO_CTC_HEADS * seq_stride * NEMO_CTC_HEAD_DIM * size_of::<u16>();

    // SAFETY: Caller supplies live `gpu` and `work`.
    unsafe {
        try_ctc_buf(ctc.gpu, ctc.work, &mut s.asr_in, asr_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.up_even, asr_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.up_odd, asr_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.up, up_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.h, up_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.norm, up_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.bridged, up_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.qkv, up_bytes * QKV_COUNT)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.q_hm, hm_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.k_hm, hm_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.v_hm, hm_bytes)
            && try_ctc_buf(ctc.gpu, ctc.work, &mut s.attn_out, up_bytes)
            && try_ctc_buf(
                ctc.gpu,
                ctc.work,
                &mut s.ffn,
                max_up * NEMO_CTC_FFN * size_of::<f32>(),
            )
            && try_ctc_buf(
                ctc.gpu,
                ctc.work,
                &mut s.logits,
                chunk * NEMO_CTC_CLASSES * size_of::<f32>(),
            )
            && try_ctc_buf(
                ctc.gpu,
                ctc.work,
                &mut s.gather_ids,
                gather_alloc * size_of::<u32>(),
            )
            && try_ctc_buf(
                ctc.gpu,
                ctc.work,
                &mut s.out_logp,
                chunk * gather_alloc * size_of::<f32>(),
            )
            && try_ctc_buf(
                ctc.gpu,
                ctc.work,
                &mut s.out_argmax,
                chunk * size_of::<u32>(),
            )
    }
}

/// Dispatches LayerNorm over `rows` rows of width `NEMO_CTC_DIM`.
///
/// # Safety
/// `cb` must be an open command buffer and all bound buffers must remain valid.
unsafe fn run_ctc_ln(
    cb: *mut GpuCommandBuffer,
    k_ln: c_int,
    x: &Buf,
    wb: (&Buf, &Buf),
    y: &Buf,
    rows: usize,
) {
    let p = CtcLnParam {
        dim: NEMO_CTC_DIM as u32,
        round: 1,
        eps: CTC_LN_EPS,
    };
    // SAFETY: Caller supplies an open command buffer and live buffers.
    unsafe {
        gpu_select_kernel(cb, k_ln);
        gpu_bind_buffer(cb, 0, ptr::from_ref(x), 0);
        gpu_bind_buffer(cb, 1, ptr::from_ref(wb.0), 0);
        gpu_bind_buffer(cb, 2, ptr::from_ref(wb.1), 0);
        gpu_bind_buffer(cb, 3, ptr::from_ref(y), 0);
        gpu_copy_bytes(cb, 4, (&raw const p).cast::<c_void>(), size_of_val(&p));
        gpu_run_kernel(cb, rows as u32, 1, 1, CTC_ROW_THREADS, 1, 1);
    }
}

/// Dispatches a BF16 tiled matrix multiplication inside `cb`.
///
/// # Safety
/// `cb` must be an open command buffer and all buffers in `call` must be valid.
unsafe fn run_ctc_mm(cb: *mut GpuCommandBuffer, k_mm_bf16: c_int, call: &CtcMmCall<'_>) {
    let p = CtcMmParam {
        m: call.m as u32,
        n: call.lin.n as u32,
        k: call.lin.k as u32,
        w_rows: call.lin.w_rows as u32,
        act: call.act,
        has_bias: call.lin.has_bias as u32,
        has_res: u32::from(call.res.is_some()),
        round: u32::from(call.round),
        scale: 1.0,
    };
    let tiles_m = call.m.div_ceil(CTC_TILE) as u32;
    let tiles_n = call.lin.n.div_ceil(CTC_TILE) as u32;
    let bias = if call.lin.has_bias != 0 {
        &call.lin.bias
    } else {
        &call.lin.w
    };
    let rbuf = call.res.unwrap_or(call.y);
    // SAFETY: Caller supplies an open command buffer and valid buffers.
    unsafe {
        gpu_select_kernel(cb, k_mm_bf16);
        gpu_bind_buffer(cb, 0, &raw const call.lin.w, 0);
        gpu_bind_buffer(cb, 1, ptr::from_ref(call.x), call.x_off);
        gpu_bind_buffer(cb, 2, ptr::from_ref(bias), 0);
        gpu_bind_buffer(cb, 3, ptr::from_ref(rbuf), 0);
        gpu_bind_buffer(cb, 4, ptr::from_ref(call.y), 0);
        gpu_copy_bytes(cb, 5, (&raw const p).cast::<c_void>(), size_of_val(&p));
        gpu_run_kernel(cb, tiles_m * tiles_n, 1, 1, CTC_MM_THREADS, 1, 1);
    }
}

/// Runs the 2x upsampler, 2-layer bridging Transformer, and residual blend on `s.asr_in`.
///
/// # Safety
/// `ctc` weights must be loaded and `s` buffers sized for `win_toks` ASR frames.
unsafe fn run_ctc_backbone_window(
    ctc: &NemoCtcAligner,
    s: &CtcScratch,
    win_toks: usize,
    wait: *const PassWait,
) {
    let up_len = win_toks * NEMO_CTC_UP_FACTOR;
    let seq_stride = align_up(up_len, CTC_TILE);
    let log2_scale = (LOG2_E / (NEMO_CTC_HEAD_DIM as f64).sqrt()) as f32;

    // SAFETY: Weights and scratch buffers remain live across all dispatches.
    unsafe {
        let mut cb = gpu_begin(ctc.gpu);
        run_ctc_mm(
            &raw mut cb,
            ctc.k_mm_bf16,
            &CtcMmCall {
                lin: &ctc.up0,
                x: &s.asr_in,
                x_off: 0,
                res: None,
                y: &s.up_even,
                m: win_toks,
                act: CTC_ACT_NONE,
                round: true,
            },
        );
        run_ctc_mm(
            &raw mut cb,
            ctc.k_mm_bf16,
            &CtcMmCall {
                lin: &ctc.up1,
                x: &s.asr_in,
                x_off: 0,
                res: None,
                y: &s.up_odd,
                m: win_toks,
                act: CTC_ACT_NONE,
                round: true,
            },
        );

        let ip = CtcInterleaveParam {
            frames: win_toks as u32,
            dim: NEMO_CTC_DIM as u32,
        };
        gpu_select_kernel(&raw mut cb, ctc.k_interleave);
        gpu_bind_buffer(&raw mut cb, 0, &raw const s.up_even, 0);
        gpu_bind_buffer(&raw mut cb, 1, &raw const s.up_odd, 0);
        gpu_bind_buffer(&raw mut cb, 2, &raw const s.up, 0);
        gpu_copy_bytes(
            &raw mut cb,
            3,
            (&raw const ip).cast::<c_void>(),
            size_of_val(&ip),
        );
        let gx = ((NEMO_CTC_DIM / VEC4_WIDTH) as u32).div_ceil(CTC_PACK_THREADS);
        gpu_run_kernel(&raw mut cb, gx, win_toks as u32, 1, CTC_PACK_THREADS, 1, 1);

        run_ctc_ln(
            &raw mut cb,
            ctc.k_ln,
            &s.up,
            (&ctc.embed_nw, &ctc.embed_nb),
            &s.h,
            up_len,
        );
        gpu_commit(&raw mut cb);

        for blk in &ctc.layers {
            if !wait.is_null() {
                pass_wait(wait);
            }
            let mut lcb = gpu_begin(ctc.gpu);
            run_ctc_ln(
                &raw mut lcb,
                ctc.k_ln,
                &s.h,
                (&blk.norm1_w, &blk.norm1_b),
                &s.norm,
                up_len,
            );
            run_ctc_mm(
                &raw mut lcb,
                ctc.k_mm_bf16,
                &CtcMmCall {
                    lin: &blk.w_qkv,
                    x: &s.norm,
                    x_off: 0,
                    res: None,
                    y: &s.qkv,
                    m: up_len,
                    act: CTC_ACT_NONE,
                    round: true,
                },
            );

            let qp = CtcQkvParam {
                rows: up_len as u32,
                seq_stride: seq_stride as u32,
                heads: NEMO_CTC_HEADS as u32,
                head_dim: NEMO_CTC_HEAD_DIM as u32,
                half_rot: NEMO_CTC_HALF_ROT as u32,
                qk_norm: 1,
                eps: CTC_LN_EPS,
            };
            gpu_select_kernel(&raw mut lcb, ctc.k_qkv);
            gpu_bind_buffer(&raw mut lcb, 0, &raw const s.qkv, 0);
            gpu_bind_buffer(&raw mut lcb, 1, &raw const blk.q_norm_w, 0);
            gpu_bind_buffer(&raw mut lcb, 2, &raw const blk.q_norm_b, 0);
            gpu_bind_buffer(&raw mut lcb, 3, &raw const blk.k_norm_w, 0);
            gpu_bind_buffer(&raw mut lcb, 4, &raw const blk.k_norm_b, 0);
            gpu_bind_buffer(&raw mut lcb, 5, &raw const ctc.rope_cos, 0);
            gpu_bind_buffer(&raw mut lcb, 6, &raw const ctc.rope_sin, 0);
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
                NEMO_CTC_HEADS as u32,
                seq_stride as u32,
                1,
                NEMO_CTC_HEAD_DIM as u32,
                1,
                1,
            );

            let ap = CtcAttnParam {
                rows: up_len as u32,
                seq_stride: seq_stride as u32,
                heads: NEMO_CTC_HEADS as u32,
                log2_scale,
            };
            gpu_select_kernel(&raw mut lcb, ctc.k_attn80);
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
                (seq_stride / CTC_TILE) as u32,
                NEMO_CTC_HEADS as u32,
                1,
                CTC_MM_THREADS,
                1,
                1,
            );

            run_ctc_mm(
                &raw mut lcb,
                ctc.k_mm_bf16,
                &CtcMmCall {
                    lin: &blk.out_proj,
                    x: &s.attn_out,
                    x_off: 0,
                    res: Some(&s.h),
                    y: &s.h,
                    m: up_len,
                    act: CTC_ACT_NONE,
                    round: true,
                },
            );

            run_ctc_ln(
                &raw mut lcb,
                ctc.k_ln,
                &s.h,
                (&blk.norm2_w, &blk.norm2_b),
                &s.norm,
                up_len,
            );
            run_ctc_mm(
                &raw mut lcb,
                ctc.k_mm_bf16,
                &CtcMmCall {
                    lin: &blk.ffn_up,
                    x: &s.norm,
                    x_off: 0,
                    res: None,
                    y: &s.ffn,
                    m: up_len,
                    act: CTC_ACT_GELU,
                    round: true,
                },
            );
            run_ctc_mm(
                &raw mut lcb,
                ctc.k_mm_bf16,
                &CtcMmCall {
                    lin: &blk.ffn_down,
                    x: &s.ffn,
                    x_off: 0,
                    res: Some(&s.h),
                    y: &s.h,
                    m: up_len,
                    act: CTC_ACT_NONE,
                    round: true,
                },
            );
            gpu_commit(&raw mut lcb);
        }

        let mut fcb = gpu_begin(ctc.gpu);
        run_ctc_ln(
            &raw mut fcb,
            ctc.k_ln,
            &s.h,
            (&ctc.final_nw, &ctc.final_nb),
            &s.bridged,
            up_len,
        );
        let count4 = ((up_len * NEMO_CTC_DIM) / VEC4_WIDTH) as u32;
        let rp = CtcResidParam {
            count4,
            round: 1,
            scale: ctc.residual_scale,
        };
        gpu_select_kernel(&raw mut fcb, ctc.k_resid);
        gpu_bind_buffer(&raw mut fcb, 0, &raw const s.up, 0);
        gpu_bind_buffer(&raw mut fcb, 1, &raw const s.bridged, 0);
        gpu_bind_buffer(&raw mut fcb, 2, &raw const s.h, 0);
        gpu_copy_bytes(
            &raw mut fcb,
            3,
            (&raw const rp).cast::<c_void>(),
            size_of_val(&rp),
        );
        gpu_run_kernel(
            &raw mut fcb,
            count4.div_ceil(CTC_RESID_THREADS),
            1,
            1,
            CTC_RESID_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut fcb);
    }
}

/// Streams BF16 ASR frames through the windowed CTC decoder, invoking `on_chunk` per
/// contiguous chunk of up to 256 upsampled frames.
///
/// # Safety
/// `ctc` must point to a live `NemoCtcAligner`; `error[..error_cap]` must be writable when non-null.
unsafe fn run_ctc_stream(
    ctc: *mut NemoCtcAligner,
    asr_bf16: &[u16],
    gather_ids: &[u32],
    wait: *const PassWait,
    mut on_chunk: impl FnMut(&[f32], &[u32], usize, usize),
    err_out: (*mut c_char, usize),
) -> bool {
    let (error, error_cap) = err_out;
    // SAFETY: Caller provides live `ctc` and valid optional error buffer.
    unsafe {
        if weight_group_load((*ctc).weights) == 0 {
            write_c_error(
                error,
                error_cap,
                "CTC timestamp weights do not fit in available memory",
            );
            return false;
        }
        let ctc_ref = &*ctc;
        let asr_tokens = asr_bf16.len() / NEMO_CTC_DIM;
        let use_window = asr_tokens > NEMO_AUDIO_ONLINE_TOKENS;
        let max_asr = if use_window {
            NEMO_AUDIO_ONLINE_TOKENS + NEMO_AUDIO_CTX_LEFT_TOKENS + NEMO_AUDIO_CTX_RIGHT_TOKENS
        } else {
            asr_tokens
        };
        let mut s = CtcScratch::default();
        if !alloc_ctc_scratch(ctc_ref, &mut s, max_asr, gather_ids.len()) {
            write_c_error(
                error,
                error_cap,
                "CTC timestamp workspace does not fit in available memory",
            );
            return false;
        }

        let eff_gather = if !gather_ids.is_empty() {
            ptr::copy_nonoverlapping(
                gather_ids.as_ptr(),
                s.gather_ids.ptr.cast::<u32>(),
                gather_ids.len(),
            );
            gather_ids.len()
        } else {
            *s.gather_ids.ptr.cast::<u32>() = NEMO_CTC_BLANK_ID as u32;
            1
        };

        let num_windows = if use_window {
            asr_tokens.div_ceil(NEMO_AUDIO_ONLINE_TOKENS)
        } else {
            1
        };
        for wi in 0..num_windows {
            let core_start = wi * NEMO_AUDIO_ONLINE_TOKENS;
            let core_end = if use_window {
                (core_start + NEMO_AUDIO_ONLINE_TOKENS).min(asr_tokens)
            } else {
                asr_tokens
            };
            let ctx_start = if use_window {
                core_start.saturating_sub(NEMO_AUDIO_CTX_LEFT_TOKENS)
            } else {
                0
            };
            let ctx_end = if use_window {
                (core_end + NEMO_AUDIO_CTX_RIGHT_TOKENS).min(asr_tokens)
            } else {
                asr_tokens
            };
            let win_toks = ctx_end - ctx_start;
            let up_core_start = (core_start - ctx_start) * NEMO_CTC_UP_FACTOR;
            let up_core_len = (core_end - core_start) * NEMO_CTC_UP_FACTOR;

            let src_win = &asr_bf16[ctx_start * NEMO_CTC_DIM..ctx_end * NEMO_CTC_DIM];
            let dst_win =
                core::slice::from_raw_parts_mut(s.asr_in.ptr.cast::<f32>(), src_win.len());
            for (d, &bits) in dst_win.iter_mut().zip(src_win.iter()) {
                *d = bf16_to_f32(bits);
            }
            run_ctc_backbone_window(ctc_ref, &s, win_toks, wait);

            let mut off = 0usize;
            while off < up_core_len {
                if !wait.is_null() {
                    pass_wait(wait);
                }
                let rows = (up_core_len - off).min(CTC_LOGIT_CHUNK);
                let h_byte_off = (up_core_start + off) * NEMO_CTC_DIM * size_of::<f32>();

                let mut cb = gpu_begin(ctc_ref.gpu);
                run_ctc_mm(
                    &raw mut cb,
                    ctc_ref.k_mm_bf16,
                    &CtcMmCall {
                        lin: &ctc_ref.head,
                        x: &s.h,
                        x_off: h_byte_off,
                        res: None,
                        y: &s.logits,
                        m: rows,
                        act: CTC_ACT_NONE,
                        round: false,
                    },
                );
                let lp = CtcLogSoftmaxParam {
                    rows: rows as u32,
                    vocab: NEMO_CTC_CLASSES as u32,
                    n_gather: eff_gather as u32,
                };
                gpu_select_kernel(&raw mut cb, ctc_ref.k_logsoftmax);
                gpu_bind_buffer(&raw mut cb, 0, &raw const s.logits, 0);
                gpu_bind_buffer(&raw mut cb, 1, &raw const s.gather_ids, 0);
                gpu_bind_buffer(&raw mut cb, 2, &raw const s.out_logp, 0);
                gpu_bind_buffer(&raw mut cb, 3, &raw const s.out_argmax, 0);
                gpu_copy_bytes(
                    &raw mut cb,
                    4,
                    (&raw const lp).cast::<c_void>(),
                    size_of_val(&lp),
                );
                gpu_run_kernel(&raw mut cb, rows as u32, 1, 1, CTC_ROW_THREADS, 1, 1);
                gpu_commit(&raw mut cb);
                gpu_sync(ctc_ref.gpu);

                let logp_slice =
                    core::slice::from_raw_parts(s.out_logp.ptr.cast::<f32>(), rows * eff_gather);
                let argmax_slice =
                    core::slice::from_raw_parts(s.out_argmax.ptr.cast::<u32>(), rows);
                on_chunk(logp_slice, argmax_slice, rows, eff_gather);
                off += rows;
            }
        }
        true
    }
}

/// Assigns proportional fallback timestamps across `[0, duration]` by UTF-8 byte length.
fn assign_proportional_times(words: &mut [NemoCtcWord], duration: f64) {
    if words.is_empty() {
        return;
    }
    let dur = duration.max(0.0);
    let total_weight: f64 = words
        .iter()
        .map(|w| f64::from((w.byte_end - w.byte_start).max(1)))
        .sum();
    let last_idx = words.len() - 1;
    let mut cur = 0.0f64;
    for (i, w) in words.iter_mut().enumerate() {
        let weight = f64::from((w.byte_end - w.byte_start).max(1));
        let share = dur * (weight / total_weight);
        w.start = cur;
        w.end = if i == last_idx { dur } else { cur + share };
        cur = w.end;
    }
}

/// Returns whether a piece consists solely of punctuation and optional leading markers.
fn is_punct_piece(text: &[u8]) -> bool {
    if text.is_empty() {
        return false;
    }
    let mut i = 0usize;
    let mut saw_punct = false;
    while i < text.len() {
        if text[i..].starts_with(SPM_SPACE_UTF8) {
            i += SPM_SPACE_UTF8.len();
            continue;
        }
        let (cp, clen) = utf8_decode(&text[i..]);
        i += clen;
        let ascii_p = (0x21..=0x2F).contains(&cp)
            || (0x3A..=0x40).contains(&cp)
            || (0x5B..=0x60).contains(&cp)
            || (0x7B..=0x7E).contains(&cp);
        let uni_p =
            (0x2010..=0x2027).contains(&cp) || (0x2030..=0x205E).contains(&cp) || is_cjk_punct(cp);
        if !ascii_p && !uni_p {
            return false;
        }
        saw_punct = true;
    }
    saw_punct
}

/// Interpolates timestamps for words lacking any non-unknown CTC tokens.
fn fill_unaligned_words(words: &mut [NemoCtcWord], has_time: &[bool], duration: f64) {
    let n = words.len();
    let mut i = 0usize;
    while i < n {
        if has_time[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !has_time[j] {
            j += 1;
        }
        let t0 = if i > 0 { words[i - 1].end } else { 0.0 };
        let t1 = if j < n { words[j].start } else { duration }.max(t0);
        let run = (j - i) as f64;
        for k in 0..(j - i) {
            words[i + k].start = t0 + (t1 - t0) * ((k as f64) / run);
            words[i + k].end = t0 + (t1 - t0) * (((k + 1) as f64) / run);
        }
        i = j;
    }
}

/// Aligns UTF-8 `transcript[..transcript_len]` against BF16 ASR encoder states
/// `asr_bf16[asr_tokens, 1280]` for a clip of `duration` seconds.
///
/// # Safety
/// `ctc` must point to a live `NemoCtcAligner`; `asr_bf16` must hold `asr_tokens * 1280`
/// BF16 values; `transcript` must hold `transcript_len` bytes when non-zero; non-null
/// output pointers and `error[..error_cap]` must be writable. Caller frees `*out_words`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_align(
    ctc: *mut NemoCtcAligner,
    asr_bf16: *const u16,
    asr_tokens: c_int,
    duration: c_double,
    transcript: *const c_char,
    transcript_len: usize,
    wait: *const PassWait,
    out_words: *mut *mut NemoCtcWord,
    out_count: *mut c_int,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Caller supplies valid pointers per function contract.
    unsafe {
        if !out_words.is_null() {
            *out_words = ptr::null_mut();
        }
        if !out_count.is_null() {
            *out_count = 0;
        }
        if ctc.is_null() || asr_bf16.is_null() || asr_tokens <= 0 {
            write_c_error(error, error_cap, "invalid CTC alignment input");
            return 0;
        }
        let n_asr = asr_tokens as usize;
        let clip_dur = if duration > 0.0 {
            duration
        } else {
            ((n_asr * NEMO_CTC_UP_FACTOR) as f64) * NEMO_CTC_FRAME_SECONDS
        };

        let text_bytes = if transcript.is_null() || transcript_len == 0 {
            &[]
        } else {
            core::slice::from_raw_parts(transcript.cast::<u8>(), transcript_len)
        };
        let mut words = split_words_vec(text_bytes);
        if words.is_empty() {
            return 1;
        }

        let spm_ptr = (*ctc).spm;
        let spm_ref = &*spm_ptr;
        let n_words = words.len();
        let mut word_tok_start = vec_filled(0usize, n_words);
        let mut word_tok_end = vec_filled(0usize, n_words);
        let mut tokens: Vec<c_int> = Vec::with_capacity(n_words * 4 + 16);
        let mut token_slot: Vec<c_int> = Vec::with_capacity(n_words * 4 + 16);
        let mut vocab_to_slot: Vec<c_int> = vec_filled(-1, NEMO_CTC_CLASSES);
        let mut gather_ids: Vec<u32> = Vec::with_capacity(n_words * 2 + 16);
        let mut piece_buf: [c_int; CTC_MAX_WORD_TOKENS] = [0; CTC_MAX_WORD_TOKENS];

        for (w, word) in words.iter().enumerate() {
            let start_b = word.byte_start as usize;
            let end_b = word.byte_end as usize;
            let add_prefix = if start_b > 0 {
                let mut prev_i = start_b - 1;
                while prev_i > 0 && (text_bytes[prev_i] & 0xC0) == 0x80 {
                    prev_i -= 1;
                }
                let (prev_cp, _) = utf8_decode(&text_bytes[prev_i..start_b]);
                c_int::from(is_space_cp(prev_cp))
            } else {
                1
            };
            let np = nemo_spm_encode_word(
                spm_ptr,
                transcript.add(start_b),
                end_b - start_b,
                add_prefix,
                piece_buf.as_mut_ptr(),
                CTC_MAX_WORD_TOKENS as c_int,
            ) as usize;
            word_tok_start[w] = tokens.len();
            for &tid in &piece_buf[..np] {
                if tid == spm_ref.unk_id || tid < 0 || (tid as usize) >= NEMO_CTC_VOCAB {
                    continue;
                }
                let tu = tid as usize;
                let mut slot = vocab_to_slot[tu];
                if slot < 0 {
                    slot = gather_ids.len() as c_int;
                    vocab_to_slot[tu] = slot;
                    gather_ids.push(tid as u32);
                }
                tokens.push(tid);
                token_slot.push(slot);
            }
            word_tok_end[w] = tokens.len();
        }
        drop(vocab_to_slot);

        let blank_slot = gather_ids.len();
        gather_ids.push(NEMO_CTC_BLANK_ID as u32);

        let total_frames = n_asr * NEMO_CTC_UP_FACTOR;
        let n_tokens = tokens.len();
        let n_states = 2 * n_tokens + 1;
        let min_frames = viterbi_min_frames(&tokens);

        if n_tokens == 0 || total_frames < min_frames {
            assign_proportional_times(&mut words, clip_dur);
            let raw = copy_slice_to_c_heap(&words);
            if !out_words.is_null() {
                *out_words = raw;
            } else {
                libc::free(raw.cast::<c_void>());
            }
            if !out_count.is_null() {
                *out_count = n_words as c_int;
            }
            return 1;
        }

        let full_cells = (total_frames as i64) * (n_states as i64);
        let band_half = if full_cells > CTC_FULL_VITERBI_CELLS {
            ((CTC_BAND_RATIO * (n_states as f64)).ceil() as usize).max(CTC_BAND_MIN_STATES)
        } else {
            0
        };

        let asr_slice = core::slice::from_raw_parts(asr_bf16, n_asr * NEMO_CTC_DIM);
        let mut tok_first: Vec<c_int> = vec_filled(0, n_tokens);
        let mut tok_last: Vec<c_int> = vec_filled(0, n_tokens);
        let mut aligned = false;

        for attempt in 0..VITERBI_MAX_ATTEMPTS {
            let cur_band = if attempt == 0 { band_half } else { 0 };
            let Some(mut vit) =
                CtcViterbi::new(total_frames, &tokens, &token_slot, blank_slot, cur_band)
            else {
                break;
            };
            let ok = run_ctc_stream(
                ctc,
                asr_slice,
                &gather_ids,
                wait,
                |logp, _argmax, rows, ng| {
                    for r in 0..rows {
                        vit.step(&logp[r * ng..(r + 1) * ng]);
                    }
                },
                (error, error_cap),
            );
            if !ok {
                return 0;
            }
            aligned = vit.finish(&mut tok_first, &mut tok_last);
            if aligned || cur_band == 0 {
                break;
            }
        }

        if !aligned {
            assign_proportional_times(&mut words, clip_dur);
        } else {
            let mut has_time = vec_filled(false, n_words);
            for w in 0..n_words {
                let ts = word_tok_start[w];
                let te = word_tok_end[w];
                if ts < te {
                    let mut first_i = ts;
                    let mut last_i = te - 1;
                    while first_i < te
                        && is_punct_piece(spm_ref.pieces[tokens[first_i] as usize].as_bytes())
                    {
                        first_i += 1;
                    }
                    while last_i >= ts
                        && is_punct_piece(spm_ref.pieces[tokens[last_i] as usize].as_bytes())
                    {
                        if last_i == 0 {
                            first_i = te;
                            break;
                        }
                        last_i -= 1;
                    }
                    if first_i > last_i {
                        first_i = ts;
                        last_i = te - 1;
                    }
                    let f0 = tok_first[first_i];
                    let f1 = tok_last[last_i];
                    let s_sec = (f64::from(f0) * NEMO_CTC_FRAME_SECONDS).max(0.0);
                    let e_sec = (f64::from(f1 + 1) * NEMO_CTC_FRAME_SECONDS
                        + CTC_END_OFFSET_SECONDS)
                        .min(clip_dur)
                        .max(s_sec);
                    words[w].start = s_sec;
                    words[w].end = e_sec;
                    has_time[w] = true;
                }
            }
            fill_unaligned_words(&mut words, &has_time, clip_dur);

            for w in 0..n_words {
                if w + 1 < n_words && words[w].end > words[w + 1].start {
                    words[w].end = words[w + 1].start;
                }
                if w > 0 && words[w].start < words[w - 1].end {
                    words[w].start = words[w - 1].end;
                }
                if words[w].start > clip_dur {
                    words[w].start = clip_dur;
                }
                if words[w].end < words[w].start + CTC_MIN_WORD_SECONDS {
                    let mut target = words[w].start + CTC_MIN_WORD_SECONDS;
                    if w + 1 < n_words
                        && target > words[w + 1].start
                        && words[w + 1].start >= words[w].start
                    {
                        target = words[w + 1].start;
                    }
                    words[w].end = target.min(clip_dur);
                }
                if words[w].end > clip_dur {
                    words[w].end = clip_dur;
                }
            }
        }

        let raw = copy_slice_to_c_heap(&words);
        if !out_words.is_null() {
            *out_words = raw;
        } else {
            libc::free(raw.cast::<c_void>());
        }
        if !out_count.is_null() {
            *out_count = n_words as c_int;
        }
        1
    }
}

/// Runs greedy CTC decoding over BF16-packed ASR encoder states `asr_bf16[asr_tokens, 1280]`
/// and writes a C-heap NUL-terminated UTF-8 transcript to `*out_text`.
///
/// # Safety
/// `ctc` must point to a live `NemoCtcAligner`; `asr_bf16` must hold `asr_tokens * 1280`
/// BF16 values; non-null `out_text` and `error[..error_cap]` must be writable.
/// Caller frees `*out_text` via `free()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_ctc_greedy_decode(
    ctc: *mut NemoCtcAligner,
    asr_bf16: *const u16,
    asr_tokens: c_int,
    wait: *const PassWait,
    out_text: *mut *mut c_char,
    error: *mut c_char,
    error_cap: usize,
) -> c_int {
    // SAFETY: Caller supplies valid pointers per function contract.
    unsafe {
        if !out_text.is_null() {
            *out_text = ptr::null_mut();
        }
        if ctc.is_null() || asr_bf16.is_null() || asr_tokens <= 0 {
            write_c_error(error, error_cap, "invalid CTC decode input");
            return 0;
        }
        let n_asr = asr_tokens as usize;
        let asr_slice = core::slice::from_raw_parts(asr_bf16, n_asr * NEMO_CTC_DIM);
        let blank = [NEMO_CTC_BLANK_ID as u32];
        let mut ids: Vec<c_int> = Vec::with_capacity(128);
        let mut prev_id: c_int = -1;
        let ok = run_ctc_stream(
            ctc,
            asr_slice,
            &blank,
            wait,
            |_logp, argmax, _rows, _ng| {
                for &raw_id in argmax {
                    let id = raw_id as c_int;
                    if id != prev_id
                        && id != NEMO_CTC_BLANK_ID as c_int
                        && id >= 0
                        && (id as usize) < NEMO_CTC_VOCAB
                    {
                        ids.push(id);
                    }
                    prev_id = id;
                }
            },
            (error, error_cap),
        );
        if !ok {
            return 0;
        }
        let decoded = nemo_spm_decode((*ctc).spm, ids.as_ptr(), ids.len() as c_int);
        if !out_text.is_null() {
            *out_text = decoded;
        } else {
            libc::free(decoded.cast::<c_void>());
        }
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blank column index used in synthetic Viterbi emission tables.
    const TEST_BLANK: c_int = 3;
    /// Total gathered columns used in synthetic Viterbi emission tables.
    const TEST_GATHER: usize = 4;

    /// Appends an unsigned protobuf varint to `out`.
    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    /// Appends a length-delimited protobuf field to `out`.
    fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_varint(out, (u64::from(field) << 3) | u64::from(PB_WIRE_BYTES));
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    /// Appends one `SentencePiece` submessage (field 1 of `ModelProto`) to `out`.
    fn pb_add_piece(out: &mut Vec<u8>, text: &[u8], score: f32, kind: c_int) {
        let mut sub = Vec::new();
        pb_bytes(&mut sub, SPM_PIECE_STR, text);
        pb_varint(
            &mut sub,
            (u64::from(SPM_PIECE_SCORE) << 3) | u64::from(PB_WIRE_FIXED32),
        );
        sub.extend_from_slice(&score.to_le_bytes());
        if kind != SPM_TYPE_NORMAL {
            pb_varint(
                &mut sub,
                (u64::from(SPM_PIECE_TYPE) << 3) | u64::from(PB_WIRE_VARINT),
            );
            pb_varint(&mut sub, kind as u64);
        }
        pb_bytes(out, SPM_FIELD_PIECES, &sub);
    }

    #[test]
    fn spm_bpe_parsing_encoding_and_decoding() {
        let mut pb = Vec::new();
        pb_add_piece(&mut pb, b"<unk>", 0.0, SPM_TYPE_UNKNOWN);
        pb_add_piece(&mut pb, b"<spk:0>", 0.0, SPM_TYPE_USER_DEFINED);
        pb_add_piece(&mut pb, SPM_SPACE_UTF8, -100.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"h", -101.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"e", -102.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"l", -103.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"o", -104.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"!", -105.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"he", -1.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"\xE2\x96\x81he", -2.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"ll", -3.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"llo", -4.0, SPM_TYPE_NORMAL);
        pb_add_piece(&mut pb, b"\xE2\x96\x81hello", -5.0, SPM_TYPE_NORMAL);

        // SAFETY: Valid synthetic protobuf payload and writable output arrays.
        unsafe {
            let tk = nemo_spm_open_bytes(pb.as_ptr(), pb.len());
            assert!(!tk.is_null());
            assert_eq!(nemo_spm_vocab_size(tk), 13);
            assert_eq!(CStr::from_ptr(nemo_spm_piece(tk, 8)).to_bytes(), b"he");
            assert_eq!(CStr::from_ptr(nemo_spm_piece(tk, 99)).to_bytes(), b"");

            let mut ids: [c_int; 16] = [0; 16];
            let n = nemo_spm_encode_word(tk, c"hello!".as_ptr(), 6, 1, ids.as_mut_ptr(), 16);
            assert_eq!(n, 2);
            assert_eq!(&ids[..2], &[12, 7]);

            let n = nemo_spm_encode_word(tk, c"hello".as_ptr(), 5, 0, ids.as_mut_ptr(), 16);
            assert_eq!(n, 2);
            assert_eq!(&ids[..2], &[8, 11]);

            let n = nemo_spm_encode_word(tk, c"<spk:0>".as_ptr(), 7, 1, ids.as_mut_ptr(), 16);
            assert_eq!(n, 1);
            assert_eq!(ids[0], 1);

            let n = nemo_spm_encode_word(tk, c"z".as_ptr(), 1, 0, ids.as_mut_ptr(), 16);
            assert_eq!(n, 1);
            assert_eq!(ids[0], 0);

            let dec_ids: [c_int; 3] = [12, 7, 12];
            let decoded = nemo_spm_decode(tk, dec_ids.as_ptr(), 3);
            assert_eq!(CStr::from_ptr(decoded).to_bytes(), b"hello! hello");
            libc::free(decoded.cast::<c_void>());

            let bad = [0x0Au8, 0x7F, 0x00];
            assert!(nemo_spm_open_bytes(bad.as_ptr(), bad.len()).is_null());

            nemo_spm_close(tk);
        }
    }

    #[test]
    fn word_splitting_english_and_cjk() {
        let en = b"  The quick,  don't\n3.5!\t";
        let mut words: *mut NemoCtcWord = ptr::null_mut();
        let mut count: c_int = 0;
        // SAFETY: Valid input slices and writable output pointers.
        unsafe {
            nemo_ctc_split_words(
                en.as_ptr().cast::<c_char>(),
                en.len(),
                &raw mut words,
                &raw mut count,
            );
            assert_eq!(count, 4);
            let slice = core::slice::from_raw_parts(words, count as usize);
            assert_eq!(
                &en[slice[0].byte_start as usize..slice[0].byte_end as usize],
                b"The"
            );
            assert_eq!(
                &en[slice[1].byte_start as usize..slice[1].byte_end as usize],
                b"quick,"
            );
            assert_eq!(
                &en[slice[2].byte_start as usize..slice[2].byte_end as usize],
                b"don't"
            );
            assert_eq!(
                &en[slice[3].byte_start as usize..slice[3].byte_end as usize],
                b"3.5!"
            );
            libc::free(words.cast::<c_void>());

            let mix = "\u{4F60}\u{597D}\u{FF0C}world\u{3002}".as_bytes();
            nemo_ctc_split_words(
                mix.as_ptr().cast::<c_char>(),
                mix.len(),
                &raw mut words,
                &raw mut count,
            );
            assert_eq!(count, 3);
            let slice = core::slice::from_raw_parts(words, count as usize);
            assert_eq!(slice[0].byte_end - slice[0].byte_start, 3);
            assert_eq!(slice[1].byte_end - slice[1].byte_start, 6);
            assert_eq!(
                &mix[slice[2].byte_start as usize..slice[2].byte_end as usize],
                "world\u{3002}".as_bytes()
            );
            libc::free(words.cast::<c_void>());

            let ws = b"   \t\n ";
            nemo_ctc_split_words(
                ws.as_ptr().cast::<c_char>(),
                ws.len(),
                &raw mut words,
                &raw mut count,
            );
            assert_eq!(count, 0);
            assert!(words.is_null());
        }
    }

    #[test]
    fn viterbi_align_spans_repeats_silence_and_infeasible() {
        let blank_col = TEST_BLANK as usize;
        // Distinct tokens [10, 20, 30] placed at frames 2..=3, 6, 9..=10 of 12.
        const F1: usize = 12;
        let mut lp1 = [-10.0f32; F1 * TEST_GATHER];
        for t in 0..F1 {
            lp1[t * TEST_GATHER + blank_col] = -0.1;
        }
        lp1[2 * TEST_GATHER] = -0.05;
        lp1[3 * TEST_GATHER] = -0.05;
        lp1[6 * TEST_GATHER + 1] = -0.05;
        lp1[9 * TEST_GATHER + 2] = -0.05;
        lp1[10 * TEST_GATHER + 2] = -0.05;
        let toks1: [c_int; 3] = [10, 20, 30];
        let slots1: [c_int; 3] = [0, 1, 2];
        let mut first1: [c_int; 3] = [0; 3];
        let mut last1: [c_int; 3] = [0; 3];

        // Repeated identical tokens [10, 10] separated by a blank dip at frame 3.
        const F2: usize = 8;
        let mut lp2 = [-10.0f32; F2 * TEST_GATHER];
        for t in 0..F2 {
            lp2[t * TEST_GATHER + blank_col] = -0.1;
        }
        lp2[TEST_GATHER] = -0.05;
        lp2[2 * TEST_GATHER] = -0.05;
        lp2[3 * TEST_GATHER] = -2.0;
        lp2[3 * TEST_GATHER + blank_col] = -0.2;
        lp2[4 * TEST_GATHER] = -0.05;
        lp2[5 * TEST_GATHER] = -0.05;
        let toks2: [c_int; 2] = [10, 10];
        let slots2: [c_int; 2] = [0, 0];
        let mut first2: [c_int; 2] = [0; 2];
        let mut last2: [c_int; 2] = [0; 2];

        // Long leading silence before speech at frames 37, 38, 39.
        const F3: usize = 40;
        let mut lp3 = vec![-10.0f32; F3 * TEST_GATHER];
        for t in 0..F3 {
            lp3[t * TEST_GATHER + blank_col] = -0.05;
        }
        lp3[37 * TEST_GATHER] = -0.01;
        lp3[38 * TEST_GATHER + 1] = -0.01;
        lp3[39 * TEST_GATHER + 2] = -0.01;

        // SAFETY: All arrays match their passed lengths.
        unsafe {
            let ok1 = nemo_ctc_viterbi_align(
                lp1.as_ptr(),
                F1 as c_int,
                TEST_GATHER as c_int,
                toks1.as_ptr(),
                slots1.as_ptr(),
                3,
                TEST_BLANK,
                first1.as_mut_ptr(),
                last1.as_mut_ptr(),
            );
            assert_eq!(ok1, 1);
            assert_eq!(first1, [2, 6, 9]);
            assert_eq!(last1, [3, 6, 10]);

            let ok2 = nemo_ctc_viterbi_align(
                lp2.as_ptr(),
                F2 as c_int,
                TEST_GATHER as c_int,
                toks2.as_ptr(),
                slots2.as_ptr(),
                2,
                TEST_BLANK,
                first2.as_mut_ptr(),
                last2.as_mut_ptr(),
            );
            assert_eq!(ok2, 1);
            assert_eq!(first2, [1, 4]);
            assert_eq!(last2, [2, 5]);

            let ok3 = nemo_ctc_viterbi_align(
                lp3.as_ptr(),
                F3 as c_int,
                TEST_GATHER as c_int,
                toks1.as_ptr(),
                slots1.as_ptr(),
                3,
                TEST_BLANK,
                first1.as_mut_ptr(),
                last1.as_mut_ptr(),
            );
            assert_eq!(ok3, 1);
            assert_eq!(first1, [37, 38, 39]);

            let ok4 = nemo_ctc_viterbi_align(
                lp2.as_ptr(),
                2,
                TEST_GATHER as c_int,
                toks2.as_ptr(),
                slots2.as_ptr(),
                2,
                TEST_BLANK,
                first2.as_mut_ptr(),
                last2.as_mut_ptr(),
            );
            assert_eq!(ok4, 0);
        }
    }
}
