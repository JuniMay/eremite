//! Metal 4.1 GPU kernel tests for Qwen4-35B-A3B (`core/kernels/qwen4.metal`).

use core::ffi::{CStr, c_void};
use core::mem::size_of;

use eremite_core::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_barrier, gpu_begin_concurrent, gpu_bind_buffer,
    gpu_commit, gpu_commit_residency, gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_new,
    gpu_run_kernel, gpu_select_kernel, gpu_set_resident, gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{
    Memory, MemorySlot, memory_free, memory_new, memory_set_limit, memory_shared,
};
use eremite_core::model::qwen4::params::Q4ExpertAddr as ExpertAddr;

/// Memory limit configured for each Qwen4 GPU test (1 GiB).
const TEST_MEMORY_LIMIT: u64 = 1u64 << 30;
/// Hidden dimension of Qwen4-35B-A3B.
const HIDDEN: usize = 2048;
/// Number of hyper-connection residual streams.
const HC: usize = 4;
/// Total hyper-connection width (`4 * 2048`).
const HC_HIDDEN: usize = HIDDEN * HC;
/// Hyper-connection low-rank bottleneck dimension.
const HC_RANK: usize = 256;
/// Number of Gated DeltaNet key/query heads.
const GDN_KH: usize = 16;
/// Number of Gated DeltaNet value heads.
const GDN_VH: usize = 32;
/// Gated DeltaNet per-head dimension.
const GDN_HD: usize = 128;
/// Gated DeltaNet concatenated QKV convolution channel count (`2*2048 + 4096`).
const GDN_CONV_DIM: usize = 8192;
/// Gated DeltaNet value projection width (`32 * 128`).
const GDN_V_DIM: usize = GDN_VH * GDN_HD;
/// Gated DeltaNet convolution kernel size.
const GDN_CONV_K: usize = 4;
/// Gated DeltaNet causal convolution state rows (`k - 1`).
const GDN_STATE_K: usize = GDN_CONV_K - 1;
/// Gated DeltaNet chunk size for WY/UT prefill.
const GDN_CHUNK: usize = 64;
/// QSA query head count.
const ATTN_QH: usize = 16;
/// QSA key/value head count.
const ATTN_KVH: usize = 2;
/// QSA per-head dimension.
const ATTN_HD: usize = 256;
/// Partial rotary dimension (`0.25 * 256`).
const ROPE_DIM: usize = 64;
/// Number of rotary frequency pairs (`64 / 2`).
const ROPE_HALF: usize = ROPE_DIM / 2;
/// QSA indexer query head count.
const IDX_QH: usize = 4;
/// QSA indexer head dimension.
const IDX_HD: usize = 128;
/// Tokens compressed into one indexer group.
const IDX_GROUP: usize = 4;
/// Sparse attention group budget (`2048 / 4`).
const IDX_BUDGET_GROUPS: usize = 512;
/// KV page size in tokens (`256`).
const KV_PAGE_TOKENS: usize = 256;
/// Compressed indexer groups per KV page (`256 / 4`).
const KV_PAGE_GROUPS: usize = KV_PAGE_TOKENS / IDX_GROUP;
/// Total `u16` (BF16) elements in one combined `K + V + IK` KV page.
const KV_PAGE_ELEMS: usize = KV_PAGE_TOKENS * ATTN_KVH * ATTN_HD * 2 + KV_PAGE_GROUPS * IDX_HD;
/// Byte offset element index of `V` inside one KV page.
const KV_V_OFF: usize = KV_PAGE_TOKENS * ATTN_KVH * ATTN_HD;
/// Byte offset element index of `IK` inside one KV page.
const KV_IK_OFF: usize = KV_V_OFF * 2;
/// Byte width of one FP8 E4M3 KV code row (`2` KV heads × `256` dims = `512 B`).
const KV_FP8_ROW_BYTES: usize = ATTN_KVH * ATTN_HD;
/// Byte width of one token's paired FP16 `(K, V)` scale row (`4 x half = 8 B`).
const KV_FP8_SCALES_ROW_BYTES: usize = ATTN_KVH * 2 * size_of::<u16>();
/// Byte offset of FP8 `V` codes inside one FP8 combined KV page (`128 KiB`).
const KV_FP8_V_BYTE_OFF: usize = KV_PAGE_TOKENS * KV_FP8_ROW_BYTES;
/// Byte offset of BF16 `IK` inside one FP8 combined KV page (`256 KiB`).
const KV_FP8_IK_BYTE_OFF: usize = KV_FP8_V_BYTE_OFF * 2;
/// BF16 element offset of `IK` inside one FP8 combined KV page (`131,072` bfloats).
const KV_FP8_IK_BF_OFF: usize = KV_FP8_IK_BYTE_OFF / size_of::<u16>();
/// Byte offset of paired FP16 `(K, V)` per-head scales inside one FP8 combined KV page (`272 KiB`).
const KV_FP8_SCALES_BYTE_OFF: usize =
    KV_FP8_IK_BYTE_OFF + KV_PAGE_GROUPS * IDX_HD * size_of::<u16>();
/// Total byte length of one FP8 combined `K + V + IK + scales` KV page (`274 KiB`).
const KV_FP8_PAGE_BYTES: usize = KV_FP8_SCALES_BYTE_OFF + KV_PAGE_TOKENS * KV_FP8_SCALES_ROW_BYTES;
/// Scale factor folded into FP8 KV FP16 per-head scales (`2^8`).
const FP8_KV_SCALE_FACTOR: f32 = 256.0;
/// Largest finite FP8 E4M3 magnitude (`448.0`).
const FP8_KV_MAX_VAL: f32 = 448.0;
/// Smallest positive normal FP16 magnitude (`2^-14`).
const FP16_MIN_NORMAL: f32 = 6.103_515_6e-5;
/// Largest finite FP16 magnitude (`65504.0`).
const FP16_MAX_VAL: f32 = 65_504.0;
/// Number of routed experts per MoE layer.
const EXPERTS: usize = 256;
/// Active routed experts selected per token.
const TOPK: usize = 8;
/// Routed expert intermediate width.
const MOE_INTER: usize = 512;
/// FP8 weight block quantization edge.
const FP8_BLK: usize = 128;
/// PLE convolution kernel width.
const PLE_CONV_K: usize = 4;
/// PLE convolution dilation (`ngram_size = 3`).
const PLE_CONV_D: usize = 3;
/// PLE retained convolution state rows (`(4 - 1) * 3`).
const PLE_STATE_LEN: usize = (PLE_CONV_K - 1) * PLE_CONV_D;
/// RMSNorm epsilon from `config.json`.
const RMS_EPS: f32 = 1e-6;
/// Text RoPE base frequency from `config.json`.
const ROPE_THETA: f64 = 10_000_000.0;
/// Deterministic PRNG initial state.
const SEED: u64 = 0x1234_5678_9abc_def1;
/// Exact `2^-53` scale factor turning 53-bit integers into `[0, 1)`.
const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);

/// Deterministic xorshift64 pseudo-random generator.
struct Rng(u64);

impl Rng {
    /// Creates a new generator seeded with `seed`.
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns a value uniformly distributed in `[-1, 1)`.
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (((self.0 >> 11) as f64) * INV_2_53 * 2.0 - 1.0) as f32
    }

    /// Returns a deterministic non-NaN FP8 E4M3 code byte.
    fn next_fp8(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let b = (self.0 & 0xff) as u8;
        if (b & 0x7f) == 0x7f { b & 0xfe } else { b }
    }
}

/// Converts raw BF16 bits to `f32`.
const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Rounds `v` to the nearest BF16 bit pattern (ties to even).
const fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

/// Rounds `v` to BF16 precision and returns it as `f32`.
const fn bf(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(v))
}

/// Decodes one non-NaN FP8 E4M3 byte to `f32`.
fn fp8_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0_f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0_f32.powi(exp - 7)
    }
}

/// Decodes one IEEE 754 binary16 bit pattern to `f32`.
fn fp16_to_f32(bits: u16) -> f32 {
    let sign = if (bits & 0x8000) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as f32;
    if exp == 0 {
        sign * (mant / 1024.0) * 2.0_f32.powi(-14)
    } else if exp == 31 {
        if mant == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + mant / 1024.0) * 2.0_f32.powi(exp - 15)
    }
}

/// Encodes one finite positive normal `f32` to IEEE 754 binary16 (round-to-nearest-even).
fn f32_to_fp16(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let u = v.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xff) as i32 - 127 + 15;
    let mant = u & 0x007f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    let round_bit = 1u32 << 12;
    let lsb = (mant >> 13) & 1;
    let rounded = mant + (round_bit - 1) + lsb;
    let m10 = rounded >> 13;
    if m10 >= 1024 {
        sign | (((exp + 1) as u16) << 10)
    } else {
        sign | ((exp as u16) << 10) | (m10 as u16)
    }
}

/// Encodes one `f32` into a finite FP8 E4M3 code byte matching `q4_fp8_encode`.
fn f32_to_fp8(v: f32) -> u8 {
    let sign = ((v.to_bits() >> 24) & 0x80) as u8;
    let a = v.abs().min(FP8_KV_MAX_VAL);
    if a < 0.015_625 {
        return sign | ((a * 512.0).round_ties_even() as u8);
    }
    let e = (((a.to_bits() >> 23) & 0xff) as i32) - 127;
    let scaled = a * f32::from_bits(((3 - e + 127) as u32) << 23);
    let q = scaled.round_ties_even() as u32;
    let code = (((e + 7) as u32) << 3) + (q - 8);
    sign | (code.min(0x7e) as u8)
}

/// Packs one 256-dim KV head into a page's aligned `K` or `V` FP8 code region and paired scale table.
fn fp8_kv_pack_head(page: &mut [u8], slot: usize, kvh: usize, is_v: bool, src: &[f32; ATTN_HD]) {
    let amax = src.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
    let (hscale, inv) = if amax > 0.0 {
        let s256 =
            (amax * (FP8_KV_SCALE_FACTOR / FP8_KV_MAX_VAL)).clamp(FP16_MIN_NORMAL, FP16_MAX_VAL);
        let h = f32_to_fp16(s256);
        (h, FP8_KV_SCALE_FACTOR / fp16_to_f32(h))
    } else {
        (0u16, 0.0_f32)
    };
    let sc_off = KV_FP8_SCALES_BYTE_OFF + ((slot * ATTN_KVH + kvh) * 2 + usize::from(is_v)) * 2;
    page[sc_off..sc_off + 2].copy_from_slice(&hscale.to_ne_bytes());
    let base = if is_v { KV_FP8_V_BYTE_OFF } else { 0 } + (slot * ATTN_KVH + kvh) * ATTN_HD;
    let dst = &mut page[base..base + ATTN_HD];
    for (slot_b, &val) in dst.iter_mut().zip(src.iter()) {
        *slot_b = if amax > 0.0 { f32_to_fp8(val * inv) } else { 0 };
    }
}

/// Decodes one element from a page's aligned FP8 E4M3 `K` or `V` region and paired scale table.
fn fp8_kv_get(page: &[u8], slot: usize, kvh: usize, is_v: bool, d: usize) -> f32 {
    let sc_off = KV_FP8_SCALES_BYTE_OFF + ((slot * ATTN_KVH + kvh) * 2 + usize::from(is_v)) * 2;
    let hscale = u16::from_ne_bytes([page[sc_off], page[sc_off + 1]]);
    let scale = fp16_to_f32(hscale) / FP8_KV_SCALE_FACTOR;
    let base = if is_v { KV_FP8_V_BYTE_OFF } else { 0 } + (slot * ATTN_KVH + kvh) * ATTN_HD;
    fp8_to_f32(page[base + d]) * scale
}

/// Logistic sigmoid in `f32`.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU activation `x * sigmoid(x)`.
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Stable softplus in `f32`.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Owned Metal context for one GPU integration test.
struct GpuEnv {
    /// Owning memory governor.
    memory: *mut Memory,
    /// Shared test allocation slot.
    slot: *mut MemorySlot,
    /// Compiled GPU handle.
    gpu: *mut Gpu,
}

impl GpuEnv {
    /// Opens a fresh GPU handle with the embedded Metal shader library.
    unsafe fn open() -> Self {
        // SAFETY: Static kernel source lives for the process duration.
        unsafe {
            let memory = memory_new();
            memory_set_limit(memory, TEST_MEMORY_LIMIT);
            let slot = memory_shared(memory);
            let mut len = 0usize;
            let src = kernel_library_source(&raw mut len);
            let gpu = gpu_new(src, len);
            Self { memory, slot, gpu }
        }
    }

    /// Allocates a buffer of `bytes` bytes in `self.slot` and marks it resident for indirect addressing.
    unsafe fn alloc(&self, bytes: usize) -> Buf {
        // SAFETY: `self.gpu` and `self.slot` stay live for `&self`.
        unsafe {
            let b = gpu_alloc(self.gpu, self.slot, bytes.max(16));
            gpu_set_resident(&raw const b, 1);
            b
        }
    }

    /// Commits pending residency-set updates and opens a concurrent command buffer.
    unsafe fn begin(&self) -> GpuCommandBuffer {
        // SAFETY: `self.gpu` stays live for `&self`.
        unsafe {
            gpu_commit_residency(self.gpu);
            gpu_begin_concurrent(self.gpu)
        }
    }

    /// Looks up a compiled kernel by NUL-terminated name.
    unsafe fn kernel(&self, name: &CStr) -> i32 {
        // SAFETY: `self.gpu` is live and `name` is valid UTF-8 CStr.
        let id = unsafe { gpu_find_kernel(self.gpu, name.as_ptr()) };
        assert!(id >= 0, "missing Metal kernel {:?}", name);
        id
    }

    /// Frees `self.memory` after all buffers have been released.
    unsafe fn close(self) {
        // SAFETY: Caller has freed every GPU buffer allocated in `self.slot`.
        unsafe { memory_free(self.memory) };
    }
}

/// Copies a plain value into command buffer binding `index`.
unsafe fn bind_val<T>(cmd: *mut GpuCommandBuffer, index: i32, value: &T) {
    // SAFETY: Caller supplies a valid open `Cmd` and initialized `value`.
    unsafe {
        gpu_copy_bytes(
            cmd,
            index,
            (value as *const T).cast::<c_void>(),
            size_of::<T>(),
        )
    };
}

/// Parameter block for `q4_rmsnorm_grouped`.
#[repr(C)]
struct NormParam {
    /// Number of token rows.
    rows: u32,
    /// Elements per normalization group.
    group_size: u32,
    /// Number of independent groups per row.
    groups: u32,
    /// Variance epsilon.
    eps: f32,
}

/// Parameter block for `q4_hc_silu_scale`.
#[repr(C)]
struct HcScaleParam {
    /// Number of token rows.
    rows: u32,
    /// Bottleneck rank width.
    rank: u32,
    /// Number of residual streams.
    hc: u32,
    /// Non-zero when residual injection gates are present.
    has_inject: u32,
}

/// Parameter block for hyper-connection mixing and injection kernels.
#[repr(C)]
struct HcMixParam {
    /// Number of token rows.
    rows: u32,
    /// Per-stream hidden width.
    dim: u32,
    /// Number of residual streams.
    hc: u32,
}

/// Parameter block for `q4_ple_dequant`.
#[repr(C)]
struct PleDequantParam {
    /// Total FP8 elements to dequantize.
    count: u32,
    /// Scalar dequantization multiplier.
    scale: f32,
}

/// Parameter block for `q4_ple_gate`.
#[repr(C)]
struct PleGateParam {
    /// Number of token rows.
    rows: u32,
    /// Per-stream hidden width.
    dim: u32,
    /// Number of residual streams.
    hc: u32,
}

/// Parameter block for `q4_ple_conv_add`.
#[repr(C)]
struct PleConvParam {
    /// Number of token rows.
    rows: u32,
    /// Number of convolution channels.
    channels: u32,
    /// Non-zero for batched single-token decode mode.
    is_batch: u32,
    /// Non-zero to write updated convolution state.
    write_state: u32,
}

/// Parameter block for `q4_gdn_conv_silu`.
#[repr(C)]
struct GdnConvParam {
    /// Number of token rows.
    rows: u32,
    /// Number of convolution channels.
    channels: u32,
    /// Non-zero for batched single-token decode mode.
    is_batch: u32,
    /// Non-zero to write updated convolution state.
    write_state: u32,
}

/// Parameter block for `q4_gdn_recurrent_decode`.
#[repr(C)]
struct GdnDecodeParam {
    /// Number of sequences in the batch.
    rows: u32,
    /// Non-zero to commit updated recurrent state.
    write_state: u32,
}

/// Parameter block for `q4_gdn_recurrent_seq`.
#[repr(C)]
struct GdnVerifyParam {
    /// Number of sequential tokens.
    rows: u32,
    /// Non-zero to commit updated recurrent state.
    write_state: u32,
}

/// Parameter block for chunked Gated DeltaNet prep and scan kernels.
#[repr(C)]
struct GdnChunkParam {
    /// Sequence length in tokens.
    seq_len: u32,
    /// Number of 64-token chunks.
    num_chunks: u32,
    /// Non-zero to write updated recurrent state.
    write_state: u32,
}

/// Parameter block for `q4_gdn_norm_sigmoid`.
#[repr(C)]
struct GdnNormParam {
    /// Number of token rows.
    rows: u32,
    /// Variance epsilon.
    eps: f32,
}

/// Parameter block for `q4_qsa_qk_store`.
#[repr(C)]
struct QsaStoreParam {
    /// Number of token rows.
    rows: u32,
    /// Non-zero for batched single-token decode mode.
    is_batch: u32,
    /// Variance epsilon.
    eps: f32,
    /// Non-zero to write keys and values into paged KV memory.
    write_kv: u32,
}

/// Parameter block for indexer query prep and key compression kernels.
#[repr(C)]
struct IdxPrepParam {
    /// Number of token rows.
    rows: u32,
    /// Non-zero for batched single-token decode mode.
    is_batch: u32,
    /// Variance epsilon.
    eps: f32,
    /// Non-zero to persist unfinished group tail keys.
    write_tail: u32,
    /// BF16 element offset of compressed `IK` inside one KV page.
    ik_bf_off: u32,
}

/// Parameter block for `q4_idx_score`.
#[repr(C)]
struct IdxScoreParam {
    /// Number of token rows.
    rows: u32,
    /// Output score stride in groups.
    max_groups: u32,
    /// Non-zero for batched single-token decode mode.
    is_batch: u32,
    /// BF16 element offset of compressed `IK` inside one KV page.
    ik_bf_off: u32,
}

/// Parameter block for `q4_idx_topk_512`.
#[repr(C)]
struct IdxTopkParam {
    /// Number of token rows.
    rows: u32,
    /// Input score stride in groups.
    score_stride: u32,
    /// Non-zero for batched single-token decode mode.
    is_batch: u32,
}

/// Parameter block for split-K QSA decode attention kernels.
#[repr(C)]
struct AttendDecodeParam {
    /// Number of token rows.
    rows: u32,
    /// Number of split-K partitions.
    nparts: u32,
    /// Non-zero for batched single-token decode mode.
    is_batch: u32,
    /// Non-zero when sparse group selection indices are bound.
    has_sel: u32,
}

/// Parameter block for `q4_qsa_attend_prefill`.
#[repr(C)]
struct AttendPrefillParam {
    /// Number of token rows.
    rows: u32,
    /// Sequence position of row zero.
    start_pos: u32,
    /// Non-zero to use sparse selected indexer groups.
    use_sparse: u32,
}

/// Parameter block for `q4_route_topk`.
#[repr(C)]
struct RouteParam {
    /// Number of token rows.
    rows: u32,
}

/// Parameter block for decode MoE matrix-vector kernels.
#[repr(C)]
struct MoeMvParam {
    /// Number of token rows.
    rows: u32,
    /// Non-zero to add gated shared-expert output.
    has_shared: u32,
    /// Non-zero to multiply by per-stream injection weights.
    has_inject: u32,
}

/// Work tile descriptor mapping one expert to a contiguous pair slice.
#[repr(C)]
#[derive(Clone, Copy)]
struct MoeTile {
    /// Expert index in `0..256`.
    expert: u32,
    /// Starting index in the sorted pair list.
    start: u32,
    /// Number of token-expert pairs in this tile.
    count: u32,
    /// Alignment padding word.
    pad: u32,
}

/// Parameter block for cooperative prefill MoE matrix-matrix kernels.
#[repr(C)]
struct MoeMmParam {
    /// Number of active tiles.
    ntiles: u32,
    /// Output width per row.
    n: u32,
    /// Reduction width per row.
    k: u32,
}

/// Parameter block for `q4_moe_combine_inject`.
#[repr(C)]
struct MoeCombineParam {
    /// Number of token rows.
    rows: u32,
    /// Per-stream hidden width.
    dim: u32,
    /// Number of residual streams.
    hc: u32,
}

/// Parameter block for `q4_mtp_combine`.
#[repr(C)]
struct MtpCombineParam {
    /// Number of token rows.
    rows: u32,
    /// Per-stream hidden width.
    dim: u32,
    /// Number of residual streams.
    hc: u32,
}

/// Verifies grouped zero-centered RMSNorm, hyper-connections, PLE, and MTP combine kernels.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_qwen4_norm_hc_ple() {
    // SAFETY: All Metal buffers are sized for their dispatches and freed after `gpu_sync`.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new(SEED);

        // 1. Grouped zero-centered RMSNorm (`1 + w`).
        const ROWS: usize = 3;
        let x = env.alloc(ROWS * HC_HIDDEN * size_of::<f32>());
        let w = env.alloc(HC_HIDDEN * size_of::<u16>());
        let y = env.alloc(ROWS * HC_HIDDEN * size_of::<f32>());
        let xs = core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), ROWS * HC_HIDDEN);
        let ws = core::slice::from_raw_parts_mut(w.ptr.cast::<u16>(), HC_HIDDEN);
        for v in xs.iter_mut() {
            *v = bf(rng.next_f32());
        }
        for v in ws.iter_mut() {
            *v = f32_to_bf16(rng.next_f32() * 0.5);
        }
        let k_norm = env.kernel(c"q4_rmsnorm_grouped");
        let np = NormParam {
            rows: ROWS as u32,
            group_size: HIDDEN as u32,
            groups: HC as u32,
            eps: RMS_EPS,
        };
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_norm);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const x, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const y, 0);
        bind_val(&raw mut cmd, 3, &np);
        gpu_run_kernel(&raw mut cmd, HC as u32, ROWS as u32, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let ys = core::slice::from_raw_parts(y.ptr.cast::<f32>(), ROWS * HC_HIDDEN);
        let mut worst = 0.0_f32;
        for r in 0..ROWS {
            for g in 0..HC {
                let base = r * HC_HIDDEN + g * HIDDEN;
                let sq: f32 = xs[base..base + HIDDEN].iter().map(|&v| v * v).sum();
                let inv = (sq / (HIDDEN as f32) + RMS_EPS).sqrt().recip();
                for d in 0..HIDDEN {
                    let want = bf(xs[base + d] * inv * (1.0 + bf16_to_f32(ws[g * HIDDEN + d])));
                    worst = worst.max((ys[base + d] - want).abs());
                }
            }
        }
        assert!(worst <= 0.02, "q4_rmsnorm_grouped max diff {worst}");

        // 2. Fused `q4_hc_up_mix_mv` vs CPU matmul + `q4_hc_mix_mean` + `q4_hc_silu_scale` + `q4_hc_inject_add`.
        let down = env.alloc(ROWS * HC_RANK * size_of::<f32>());
        let inj = env.alloc(ROWS * HC * size_of::<f32>());
        let w_up = env.alloc(HC_HIDDEN * HC_RANK * size_of::<u16>());
        let mixed = env.alloc(ROWS * HIDDEN * size_of::<f32>());
        let ds = core::slice::from_raw_parts_mut(down.ptr.cast::<f32>(), ROWS * HC_RANK);
        let is = core::slice::from_raw_parts_mut(inj.ptr.cast::<f32>(), ROWS * HC);
        let wu = core::slice::from_raw_parts_mut(w_up.ptr.cast::<u16>(), HC_HIDDEN * HC_RANK);
        for v in ds.iter_mut() {
            *v = bf(rng.next_f32());
        }
        for v in is.iter_mut() {
            *v = bf(rng.next_f32());
        }
        for v in wu.iter_mut() {
            *v = f32_to_bf16(rng.next_f32() * 0.2);
        }
        let orig_ds = ds.to_vec();
        let orig_is = is.to_vec();
        let k_scale = env.kernel(c"q4_hc_silu_scale");
        let k_upmix = env.kernel(c"q4_hc_up_mix_mv");
        let k_inj = env.kernel(c"q4_hc_inject_add");
        let sp = HcScaleParam {
            rows: ROWS as u32,
            rank: HC_RANK as u32,
            hc: HC as u32,
            has_inject: 1,
        };
        let mp = HcMixParam {
            rows: ROWS as u32,
            dim: HIDDEN as u32,
            hc: HC as u32,
        };
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_scale);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const down, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const inj, 0);
        bind_val(&raw mut cmd, 2, &sp);
        gpu_run_kernel(
            &raw mut cmd,
            (HC_RANK / 64) as u32,
            ROWS as u32,
            1,
            64,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);
        gpu_select_kernel(&raw mut cmd, k_upmix);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const w_up, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const down, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const y, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const mixed, 0);
        bind_val(&raw mut cmd, 4, &mp);
        gpu_run_kernel(
            &raw mut cmd,
            (HIDDEN / 32) as u32,
            ROWS as u32,
            1,
            256,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);
        let h_before = xs.to_vec();
        gpu_select_kernel(&raw mut cmd, k_inj);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const x, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const mixed, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const inj, 0);
        bind_val(&raw mut cmd, 3, &mp);
        gpu_run_kernel(
            &raw mut cmd,
            (HIDDEN / 256) as u32,
            ROWS as u32,
            1,
            256,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let ms = core::slice::from_raw_parts(mixed.ptr.cast::<f32>(), ROWS * HIDDEN);
        let mut hc_worst = 0.0_f32;
        for r in 0..ROWS {
            let down_ref: Vec<f32> = (0..HC_RANK)
                .map(|c| bf(silu(bf(orig_ds[r * HC_RANK + c] * 0.25))))
                .collect();
            for d in 0..HIDDEN {
                let mut acc = 0.0_f32;
                for s in 0..HC {
                    let row_w = &wu[(s * HIDDEN + d) * HC_RANK..(s * HIDDEN + d + 1) * HC_RANK];
                    let dot: f32 = row_w
                        .iter()
                        .zip(&down_ref)
                        .map(|(&wb, &dv)| bf16_to_f32(wb) * dv)
                        .sum();
                    let g = bf(sigmoid(bf(dot)));
                    acc += bf(g * ys[r * HC_HIDDEN + s * HIDDEN + d]);
                }
                let want_m = bf(acc * 0.25);
                hc_worst = hc_worst.max((ms[r * HIDDEN + d] - want_m).abs());
                for s in 0..HC {
                    let iw = bf(2.0 * sigmoid(bf(orig_is[r * HC + s] * 0.25)));
                    let want_h = bf(h_before[r * HC_HIDDEN + s * HIDDEN + d] + bf(want_m * iw));
                    let got_h = xs[r * HC_HIDDEN + s * HIDDEN + d];
                    hc_worst = hc_worst.max((got_h - want_h).abs());
                }
            }
        }
        assert!(hc_worst <= 0.03, "hyper-connection max diff {hc_worst}");

        // 3. PLE dequant + signed-sqrt gate + dilated conv1d (`k=4, d=3, state_len=9`):
        // verify sequential prefill (`T = 14`) matches 14 single-step batch decodes.
        const T_PLE: usize = 14;
        const CH_PLE: usize = 512;
        let codes = env.alloc(HIDDEN);
        let deq = env.alloc(HIDDEN * size_of::<f32>());
        let cb = core::slice::from_raw_parts_mut(codes.ptr, HIDDEN);
        for b in cb.iter_mut() {
            *b = rng.next_fp8();
        }
        let ple_scale = 21.0_f32 / 4096.0_f32;
        let p_deq = PleDequantParam {
            count: HIDDEN as u32,
            scale: ple_scale,
        };
        let ple_k = env.alloc(HC_HIDDEN * size_of::<f32>());
        let ple_q = env.alloc(HC_HIDDEN * size_of::<f32>());
        let ple_v = env.alloc(HIDDEN * size_of::<f32>());
        let ple_g = env.alloc(HC_HIDDEN * size_of::<f32>());
        for s in core::slice::from_raw_parts_mut(ple_k.ptr.cast::<f32>(), HC_HIDDEN) {
            *s = bf(rng.next_f32());
        }
        for s in core::slice::from_raw_parts_mut(ple_q.ptr.cast::<f32>(), HC_HIDDEN) {
            *s = bf(rng.next_f32());
        }
        // Force stream 0 to exact zero dot product to test sign(0) == 0.
        core::slice::from_raw_parts_mut(ple_k.ptr.cast::<f32>(), HIDDEN).fill(0.0);
        for s in core::slice::from_raw_parts_mut(ple_v.ptr.cast::<f32>(), HIDDEN) {
            *s = bf(rng.next_f32());
        }
        let st_seq = env.alloc(PLE_STATE_LEN * CH_PLE * size_of::<u16>());
        let st_step = env.alloc(PLE_STATE_LEN * CH_PLE * size_of::<u16>());
        let cw = env.alloc(CH_PLE * PLE_CONV_K * size_of::<u16>());
        let g_in = env.alloc(T_PLE * CH_PLE * size_of::<f32>());
        let gn_in = env.alloc(T_PLE * CH_PLE * size_of::<f32>());
        let h_seq = env.alloc(T_PLE * CH_PLE * size_of::<f32>());
        let h_step = env.alloc(T_PLE * CH_PLE * size_of::<f32>());
        let ptr_seq = env.alloc(size_of::<u64>());
        let ptr_step = env.alloc(size_of::<u64>());
        core::slice::from_raw_parts_mut(st_seq.ptr.cast::<u16>(), PLE_STATE_LEN * CH_PLE).fill(0);
        core::slice::from_raw_parts_mut(st_step.ptr.cast::<u16>(), PLE_STATE_LEN * CH_PLE).fill(0);
        for v in core::slice::from_raw_parts_mut(cw.ptr.cast::<u16>(), CH_PLE * PLE_CONV_K) {
            *v = f32_to_bf16(rng.next_f32() * 0.5);
        }
        for v in core::slice::from_raw_parts_mut(g_in.ptr.cast::<f32>(), T_PLE * CH_PLE) {
            *v = bf(rng.next_f32());
        }
        for v in core::slice::from_raw_parts_mut(gn_in.ptr.cast::<f32>(), T_PLE * CH_PLE) {
            *v = bf(rng.next_f32());
        }
        core::slice::from_raw_parts_mut(h_seq.ptr.cast::<f32>(), T_PLE * CH_PLE).fill(1.0);
        core::slice::from_raw_parts_mut(h_step.ptr.cast::<f32>(), T_PLE * CH_PLE).fill(1.0);
        *ptr_seq.ptr.cast::<u64>() = st_seq.address;
        *ptr_step.ptr.cast::<u64>() = st_step.address;

        let k_deq = env.kernel(c"q4_ple_dequant");
        let k_pgate = env.kernel(c"q4_ple_gate");
        let k_pconv = env.kernel(c"q4_ple_conv_add");
        let pgp = PleGateParam {
            rows: 1,
            dim: HIDDEN as u32,
            hc: HC as u32,
        };
        let pcp_seq = PleConvParam {
            rows: T_PLE as u32,
            channels: CH_PLE as u32,
            is_batch: 0,
            write_state: 1,
        };
        let pcp_one = PleConvParam {
            rows: 1,
            channels: CH_PLE as u32,
            is_batch: 1,
            write_state: 1,
        };
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_deq);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const codes, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const deq, 0);
        bind_val(&raw mut cmd, 2, &p_deq);
        gpu_run_kernel(&raw mut cmd, (HIDDEN / 256) as u32, 1, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_pgate);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const ple_k, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const ple_q, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const ple_v, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const ple_g, 0);
        bind_val(&raw mut cmd, 4, &pgp);
        gpu_run_kernel(&raw mut cmd, HC as u32, 1, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_pconv);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const h_seq, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const g_in, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const gn_in, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const cw, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const ptr_seq, 0);
        bind_val(&raw mut cmd, 5, &pcp_seq);
        gpu_run_kernel(&raw mut cmd, (CH_PLE / 256) as u32, 1, 1, 256, 1, 1);

        for t in 0..T_PLE {
            let off = t * CH_PLE * size_of::<f32>();
            gpu_select_kernel(&raw mut cmd, k_pconv);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const h_step, off);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const g_in, off);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const gn_in, off);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const cw, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const ptr_step, 0);
            bind_val(&raw mut cmd, 5, &pcp_one);
            gpu_run_kernel(&raw mut cmd, (CH_PLE / 256) as u32, 1, 1, 256, 1, 1);
            gpu_barrier(&raw mut cmd);
        }
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let deqs = core::slice::from_raw_parts(deq.ptr.cast::<f32>(), HIDDEN);
        for i in 0..HIDDEN {
            let want = bf(fp8_to_f32(cb[i]) * ple_scale);
            assert_eq!(deqs[i].to_bits(), want.to_bits(), "ple dequant at {i}");
        }
        let pgs = core::slice::from_raw_parts(ple_g.ptr.cast::<f32>(), HC_HIDDEN);
        let pvs = core::slice::from_raw_parts(ple_v.ptr.cast::<f32>(), HIDDEN);
        for d in 0..HIDDEN {
            assert_eq!(
                pgs[d].to_bits(),
                bf(0.5 * pvs[d]).to_bits(),
                "zero-dot PLE gate must equal sigmoid(0)=0.5"
            );
        }
        let hs_a = core::slice::from_raw_parts(h_seq.ptr.cast::<f32>(), T_PLE * CH_PLE);
        let hs_b = core::slice::from_raw_parts(h_step.ptr.cast::<f32>(), T_PLE * CH_PLE);
        assert_eq!(
            hs_a, hs_b,
            "PLE conv prefill vs decode must match bit-exact"
        );
        let ss_a = core::slice::from_raw_parts(st_seq.ptr.cast::<u16>(), PLE_STATE_LEN * CH_PLE);
        let ss_b = core::slice::from_raw_parts(st_step.ptr.cast::<u16>(), PLE_STATE_LEN * CH_PLE);
        assert_eq!(ss_a, ss_b, "PLE conv states must match bit-exact");

        // 4. MTP combine check.
        let ep = env.alloc(HIDDEN * size_of::<f32>());
        let hp = env.alloc(HC_HIDDEN * size_of::<f32>());
        let mo = env.alloc(HC_HIDDEN * size_of::<f32>());
        let eps = core::slice::from_raw_parts_mut(ep.ptr.cast::<f32>(), HIDDEN);
        let hps = core::slice::from_raw_parts_mut(hp.ptr.cast::<f32>(), HC_HIDDEN);
        for v in eps.iter_mut() {
            *v = bf(rng.next_f32());
        }
        for v in hps.iter_mut() {
            *v = bf(rng.next_f32());
        }
        let k_mtp = env.kernel(c"q4_mtp_combine");
        let mtpp = MtpCombineParam {
            rows: 1,
            dim: HIDDEN as u32,
            hc: HC as u32,
        };
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_mtp);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const ep, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const hp, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const mo, 0);
        bind_val(&raw mut cmd, 3, &mtpp);
        gpu_run_kernel(&raw mut cmd, (HIDDEN / 256) as u32, 1, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);
        let mos = core::slice::from_raw_parts(mo.ptr.cast::<f32>(), HC_HIDDEN);
        for s in 0..HC {
            for d in 0..HIDDEN {
                assert_eq!(
                    mos[s * HIDDEN + d].to_bits(),
                    bf(eps[d] + hps[s * HIDDEN + d]).to_bits()
                );
            }
        }

        for mut b in [
            x, w, y, down, inj, w_up, mixed, codes, deq, ple_k, ple_q, ple_v, ple_g, st_seq,
            st_step, cw, g_in, gn_in, h_seq, h_step, ptr_seq, ptr_step, ep, hp, mo,
        ] {
            gpu_free(&raw mut b);
        }
        env.close();
    }
}

/// Verifies Gated DeltaNet causal conv1d, recurrent decode/seq, chunked WY/UT prefill, and sigmoid RMSNorm.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_qwen4_gated_deltanet() {
    // SAFETY: All Metal buffers are properly sized and freed after `gpu_sync`.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new(SEED ^ 0x5555);
        const SEQ: usize = 135; // Non-multiple of 64 (3 chunks, padded tail).
        const CHUNKS: usize = SEQ.div_ceil(GDN_CHUNK);
        let state_elems = GDN_VH * GDN_HD * GDN_HD;

        let qkv_raw = env.alloc(SEQ * GDN_CONV_DIM * size_of::<f32>());
        let qkv_seq = env.alloc(SEQ * GDN_CONV_DIM * size_of::<f32>());
        let qkv_step = env.alloc(SEQ * GDN_CONV_DIM * size_of::<f32>());
        let conv_w = env.alloc(GDN_CONV_DIM * GDN_CONV_K * size_of::<u16>());
        let cst_seq = env.alloc(GDN_STATE_K * GDN_CONV_DIM * size_of::<u16>());
        let cst_step = env.alloc(GDN_STATE_K * GDN_CONV_DIM * size_of::<u16>());
        let cp_seq = env.alloc(size_of::<u64>());
        let cp_step = env.alloc(size_of::<u64>());
        for v in core::slice::from_raw_parts_mut(qkv_raw.ptr.cast::<f32>(), SEQ * GDN_CONV_DIM) {
            *v = bf(rng.next_f32() * 0.5);
        }
        for v in
            core::slice::from_raw_parts_mut(conv_w.ptr.cast::<u16>(), GDN_CONV_DIM * GDN_CONV_K)
        {
            *v = f32_to_bf16(rng.next_f32() * 0.3);
        }
        core::slice::from_raw_parts_mut(cst_seq.ptr.cast::<u16>(), GDN_STATE_K * GDN_CONV_DIM)
            .fill(0);
        core::slice::from_raw_parts_mut(cst_step.ptr.cast::<u16>(), GDN_STATE_K * GDN_CONV_DIM)
            .fill(0);
        *cp_seq.ptr.cast::<u64>() = cst_seq.address;
        *cp_step.ptr.cast::<u64>() = cst_step.address;

        let a_in = env.alloc(SEQ * GDN_VH * size_of::<f32>());
        let b_in = env.alloc(SEQ * GDN_VH * size_of::<f32>());
        let a_log = env.alloc(GDN_VH * size_of::<u16>());
        let dt_bias = env.alloc(GDN_VH * size_of::<u16>());
        for v in core::slice::from_raw_parts_mut(a_in.ptr.cast::<f32>(), SEQ * GDN_VH) {
            *v = bf(rng.next_f32() * 0.5);
        }
        for v in core::slice::from_raw_parts_mut(b_in.ptr.cast::<f32>(), SEQ * GDN_VH) {
            *v = bf(rng.next_f32());
        }
        for v in core::slice::from_raw_parts_mut(a_log.ptr.cast::<u16>(), GDN_VH) {
            *v = f32_to_bf16(-1.5 + rng.next_f32());
        }
        for v in core::slice::from_raw_parts_mut(dt_bias.ptr.cast::<u16>(), GDN_VH) {
            *v = f32_to_bf16(rng.next_f32() * 0.5);
        }

        let s_dec = env.alloc(state_elems * size_of::<f32>());
        let s_seq = env.alloc(state_elems * size_of::<f32>());
        let s_chk = env.alloc(state_elems * size_of::<f32>());
        let sp_dec = env.alloc(size_of::<u64>());
        let mut s_init_h0 = Vec::with_capacity(GDN_HD * GDN_HD);
        for i in 0..state_elems {
            let init = rng.next_f32() * 0.1;
            *s_dec.ptr.cast::<f32>().add(i) = init;
            *s_seq.ptr.cast::<f32>().add(i) = init;
            *s_chk.ptr.cast::<f32>().add(i) = init;
            if s_init_h0.len() < GDN_HD * GDN_HD {
                s_init_h0.push(init);
            }
        }
        *sp_dec.ptr.cast::<u64>() = s_dec.address;

        let out_dec = env.alloc(SEQ * GDN_V_DIM * size_of::<f32>());
        let out_seq = env.alloc(SEQ * GDN_V_DIM * size_of::<f32>());
        let out_chk = env.alloc(SEQ * GDN_V_DIM * size_of::<f32>());
        let chk_hd = CHUNKS * GDN_VH * GDN_CHUNK * GDN_HD * size_of::<f32>();
        let q_dec = env.alloc(chk_hd);
        let k_dec = env.alloc(chk_hd);
        let w_buf = env.alloc(chk_hd);
        let u_buf = env.alloc(chk_hd);
        let intra = env.alloc(CHUNKS * GDN_VH * GDN_CHUNK * GDN_CHUNK * size_of::<f32>());
        let cdecay = env.alloc(CHUNKS * GDN_VH * size_of::<f32>());

        let k_conv = env.kernel(c"q4_gdn_conv_silu");
        let k_rdec = env.kernel(c"q4_gdn_recurrent_decode");
        let k_rseq = env.kernel(c"q4_gdn_recurrent_seq");
        let k_prep = env.kernel(c"q4_gdn_chunk_prep");
        let k_scan = env.kernel(c"q4_gdn_chunk_scan");
        let k_gnorm = env.kernel(c"q4_gdn_norm_sigmoid");

        let mut cmd = env.begin();
        // Conv prefill vs step-by-step decode.
        gpu_select_kernel(&raw mut cmd, k_conv);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const qkv_seq, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const conv_w, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const cp_seq, 0);
        bind_val(
            &raw mut cmd,
            4,
            &GdnConvParam {
                rows: SEQ as u32,
                channels: GDN_CONV_DIM as u32,
                is_batch: 0,
                write_state: 1,
            },
        );
        gpu_run_kernel(&raw mut cmd, (GDN_CONV_DIM / 256) as u32, 1, 1, 256, 1, 1);

        for t in 0..SEQ {
            let off = t * GDN_CONV_DIM * size_of::<f32>();
            gpu_select_kernel(&raw mut cmd, k_conv);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv_raw, off);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const qkv_step, off);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const conv_w, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const cp_step, 0);
            bind_val(
                &raw mut cmd,
                4,
                &GdnConvParam {
                    rows: 1,
                    channels: GDN_CONV_DIM as u32,
                    is_batch: 1,
                    write_state: 1,
                },
            );
            gpu_run_kernel(&raw mut cmd, (GDN_CONV_DIM / 256) as u32, 1, 1, 256, 1, 1);
            gpu_barrier(&raw mut cmd);
        }

        // Recurrent decode step-by-step.
        for t in 0..SEQ {
            gpu_select_kernel(&raw mut cmd, k_rdec);
            gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv_seq, t * GDN_CONV_DIM * 4);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const a_in, t * GDN_VH * 4);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const b_in, t * GDN_VH * 4);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const a_log, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const dt_bias, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const sp_dec, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const out_dec, t * GDN_V_DIM * 4);
            bind_val(
                &raw mut cmd,
                7,
                &GdnDecodeParam {
                    rows: 1,
                    write_state: 1,
                },
            );
            gpu_run_kernel(&raw mut cmd, (GDN_VH * 4) as u32, 1, 1, 128, 1, 1);
            gpu_barrier(&raw mut cmd);
        }

        // Recurrent multi-row seq kernel.
        gpu_select_kernel(&raw mut cmd, k_rseq);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv_seq, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const a_in, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const b_in, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const a_log, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const dt_bias, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const s_seq, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const out_seq, 0);
        bind_val(
            &raw mut cmd,
            7,
            &GdnVerifyParam {
                rows: SEQ as u32,
                write_state: 1,
            },
        );
        gpu_run_kernel(&raw mut cmd, (GDN_VH * 4) as u32, 1, 1, 128, 1, 1);

        // Chunked WY/UT prefill (prep + scan).
        let cparam = GdnChunkParam {
            seq_len: SEQ as u32,
            num_chunks: CHUNKS as u32,
            write_state: 1,
        };
        gpu_select_kernel(&raw mut cmd, k_prep);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const qkv_seq, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const a_in, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const b_in, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const a_log, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const dt_bias, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const q_dec, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const k_dec, 0);
        gpu_bind_buffer(&raw mut cmd, 7, &raw const w_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 8, &raw const u_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 9, &raw const intra, 0);
        gpu_bind_buffer(&raw mut cmd, 10, &raw const cdecay, 0);
        bind_val(&raw mut cmd, 11, &cparam);
        gpu_run_kernel(&raw mut cmd, CHUNKS as u32, GDN_VH as u32, 1, 128, 1, 1);
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_scan);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const q_dec, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const k_dec, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const w_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const u_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const intra, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const cdecay, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const s_chk, 0);
        gpu_bind_buffer(&raw mut cmd, 7, &raw const out_chk, 0);
        bind_val(&raw mut cmd, 8, &cparam);
        gpu_run_kernel(&raw mut cmd, (GDN_VH * 4) as u32, 1, 1, 128, 1, 1);

        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let qs_sl = core::slice::from_raw_parts(qkv_seq.ptr.cast::<f32>(), SEQ * GDN_CONV_DIM);
        let qt_sl = core::slice::from_raw_parts(qkv_step.ptr.cast::<f32>(), SEQ * GDN_CONV_DIM);
        if let Some(idx) = qs_sl
            .iter()
            .zip(qt_sl)
            .position(|(a, b)| a.to_bits() != b.to_bits())
        {
            let t = idx / GDN_CONV_DIM;
            let c = idx % GDN_CONV_DIM;
            let max_d = qs_sl
                .iter()
                .zip(qt_sl)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            panic!(
                "GDN conv mismatch at t={t} c={c}: seq={} step={} (max_diff={max_d})",
                qs_sl[idx], qt_sl[idx]
            );
        }
        let od = core::slice::from_raw_parts(out_dec.ptr.cast::<f32>(), SEQ * GDN_V_DIM);
        let os = core::slice::from_raw_parts(out_seq.ptr.cast::<f32>(), SEQ * GDN_V_DIM);
        let oc = core::slice::from_raw_parts(out_chk.ptr.cast::<f32>(), SEQ * GDN_V_DIM);
        let mut diff_seq = 0.0_f32;
        let mut diff_chk = 0.0_f32;
        for i in 0..od.len() {
            diff_seq = diff_seq.max((od[i] - os[i]).abs());
            diff_chk = diff_chk.max((od[i] - oc[i]).abs());
        }
        assert!(diff_seq <= 1e-4, "GDN decode vs seq diff {diff_seq}");
        assert!(diff_chk <= 2e-2, "GDN decode vs chunked diff {diff_chk}");

        let sd = core::slice::from_raw_parts(s_dec.ptr.cast::<f32>(), state_elems);
        let sc = core::slice::from_raw_parts(s_chk.ptr.cast::<f32>(), state_elems);
        let st_diff = sd
            .iter()
            .zip(sc)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            st_diff <= 1e-3,
            "GDN final state decode vs chunk diff {st_diff}"
        );

        // Cross-check head 0 of `out_dec` on CPU against reference recurrent delta rule.
        let qkvs = core::slice::from_raw_parts(qkv_seq.ptr.cast::<f32>(), SEQ * GDN_CONV_DIM);
        let ain = core::slice::from_raw_parts(a_in.ptr.cast::<f32>(), SEQ * GDN_VH);
        let bin = core::slice::from_raw_parts(b_in.ptr.cast::<f32>(), SEQ * GDN_VH);
        let alog0 = bf16_to_f32(*a_log.ptr.cast::<u16>());
        let dtb0 = bf16_to_f32(*dt_bias.ptr.cast::<u16>());
        let k_dim = GDN_KH * GDN_HD;
        let q_scale = (GDN_HD as f32).sqrt().recip();
        let mut s_cpu = s_init_h0;
        let mut cpu_gdn_diff = 0.0_f32;
        for t in 0..SEQ {
            let row = &qkvs[t * GDN_CONV_DIM..(t + 1) * GDN_CONV_DIM];
            let q_raw_h = &row[..GDN_HD];
            let k_raw_h = &row[k_dim..k_dim + GDN_HD];
            let v_raw_h = &row[2 * k_dim..2 * k_dim + GDN_HD];
            let q_inv = (q_raw_h.iter().map(|&v| v * v).sum::<f32>() + RMS_EPS)
                .sqrt()
                .recip()
                * q_scale;
            let k_inv = (k_raw_h.iter().map(|&v| v * v).sum::<f32>() + RMS_EPS)
                .sqrt()
                .recip();
            let decay = (-alog0.exp() * softplus(ain[t * GDN_VH] + dtb0)).exp();
            let beta = sigmoid(bin[t * GDN_VH]);
            for v in s_cpu.iter_mut() {
                *v *= decay;
            }
            for vc in 0..GDN_HD {
                let mut kv_mem = 0.0_f32;
                for kr in 0..GDN_HD {
                    kv_mem += s_cpu[kr * GDN_HD + vc] * (k_raw_h[kr] * k_inv);
                }
                let delta = (v_raw_h[vc] - kv_mem) * beta;
                let mut oy = 0.0_f32;
                for kr in 0..GDN_HD {
                    let sv = s_cpu[kr * GDN_HD + vc] + (k_raw_h[kr] * k_inv) * delta;
                    s_cpu[kr * GDN_HD + vc] = sv;
                    oy += sv * (q_raw_h[kr] * q_inv);
                }
                cpu_gdn_diff = cpu_gdn_diff.max((od[t * GDN_V_DIM + vc] - bf(oy)).abs());
            }
        }
        assert!(
            cpu_gdn_diff <= 1e-2,
            "GDN head 0 decode vs CPU ref diff {cpu_gdn_diff}"
        );

        // Verify sigmoid-gated RMSNorm (standard weight, NOT `1 + weight`).
        let gn_y = env.alloc(GDN_V_DIM * size_of::<f32>());
        let gn_z = env.alloc(GDN_V_DIM * size_of::<f32>());
        let gn_w = env.alloc(GDN_HD * size_of::<u16>());
        let gys = core::slice::from_raw_parts_mut(gn_y.ptr.cast::<f32>(), GDN_V_DIM);
        let gzs = core::slice::from_raw_parts_mut(gn_z.ptr.cast::<f32>(), GDN_V_DIM);
        let gws = core::slice::from_raw_parts_mut(gn_w.ptr.cast::<u16>(), GDN_HD);
        gys.copy_from_slice(&od[..GDN_V_DIM]);
        for v in gzs.iter_mut() {
            *v = bf(rng.next_f32());
        }
        for v in gws.iter_mut() {
            *v = f32_to_bf16(0.8 + rng.next_f32() * 0.4);
        }
        let gys_in = gys.to_vec();
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_gnorm);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const gn_y, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const gn_z, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const gn_w, 0);
        bind_val(
            &raw mut cmd,
            3,
            &GdnNormParam {
                rows: 1,
                eps: RMS_EPS,
            },
        );
        gpu_run_kernel(&raw mut cmd, GDN_VH as u32, 1, 1, 128, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let mut gdiff = 0.0_f32;
        for h in 0..GDN_VH {
            let base = h * GDN_HD;
            let sq: f32 = gys_in[base..base + GDN_HD].iter().map(|&v| v * v).sum();
            let inv = (sq / (GDN_HD as f32) + RMS_EPS).sqrt().recip();
            for d in 0..GDN_HD {
                let want =
                    bf(bf(bf16_to_f32(gws[d]) * bf(gys_in[base + d] * inv))
                        * sigmoid(gzs[base + d]));
                gdiff = gdiff.max((gys[base + d] - want).abs());
            }
        }
        assert!(gdiff <= 0.01, "q4_gdn_norm_sigmoid max diff {gdiff}");

        for mut b in [
            qkv_raw, qkv_seq, qkv_step, conv_w, cst_seq, cst_step, cp_seq, cp_step, a_in, b_in,
            a_log, dt_bias, s_dec, s_seq, s_chk, sp_dec, out_dec, out_seq, out_chk, q_dec, k_dec,
            w_buf, u_buf, intra, cdecay, gn_y, gn_z, gn_w,
        ] {
            gpu_free(&raw mut b);
        }
        env.close();
    }
}

/// Verifies QSA paged KV store, block-4 indexer compression/scoring, deterministic radix top-512,
/// and dense + sparse split-K / prefill attention with tail tokens and sigmoid output gate.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_qwen4_qsa_and_indexer() {
    // SAFETY: All GPU page tables and buffers remain valid across command execution.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new(SEED ^ 0x9999);

        // 1. Deterministic radix top-512 over 1027 groups with intentional ties.
        const N_GROUPS: usize = 1027;
        const POS_TOPK: i32 = (N_GROUPS as i32) * 4 + 2; // 3 tail tokens!
        let scores = env.alloc(N_GROUPS * size_of::<f32>());
        let pos_buf = env.alloc(size_of::<i32>());
        let sel = env.alloc(IDX_BUDGET_GROUPS * size_of::<i32>());
        let ss = core::slice::from_raw_parts_mut(scores.ptr.cast::<f32>(), N_GROUPS);
        for (i, slot) in ss.iter_mut().enumerate() {
            *slot = if i % 5 == 0 {
                1.25
            } else {
                (rng.next_f32() + 1.0) * 2.0
            };
        }
        *pos_buf.ptr.cast::<i32>() = POS_TOPK;

        let k_topk = env.kernel(c"q4_idx_topk_512");
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_topk);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const scores, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const pos_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const sel, 0);
        bind_val(
            &raw mut cmd,
            3,
            &IdxTopkParam {
                rows: 1,
                score_stride: N_GROUPS as u32,
                is_batch: 0,
            },
        );
        gpu_run_kernel(&raw mut cmd, 1, 1, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let mut expected: Vec<usize> = (0..N_GROUPS).collect();
        expected.sort_by(|&a, &b| ss[b].total_cmp(&ss[a]).then_with(|| a.cmp(&b)));
        expected.truncate(IDX_BUDGET_GROUPS);
        expected.sort_unstable();
        let mut got: Vec<usize> =
            core::slice::from_raw_parts(sel.ptr.cast::<i32>(), IDX_BUDGET_GROUPS)
                .iter()
                .map(|&v| usize::try_from(v).expect("valid group index"))
                .collect();
        got.sort_unstable();
        assert_eq!(
            got, expected,
            "q4_idx_topk_512 must match exact top-512 with tie-breaking"
        );

        // 2. End-to-end sparse QSA store -> indexer compress -> score -> topk -> decode split-K vs prefill vs CPU.
        const TOTAL_TOK: usize = 2307; // 576 complete groups (2304) + 3 tail tokens (2304, 2305, 2306).
        const NPAGES: usize = TOTAL_TOK.div_ceil(KV_PAGE_TOKENS);
        let mut pages = Vec::with_capacity(NPAGES);
        for _ in 0..NPAGES {
            pages.push(env.alloc(KV_PAGE_ELEMS * size_of::<u16>()));
        }
        let pt_buf = env.alloc(NPAGES * size_of::<u64>());
        for (i, pg) in pages.iter().enumerate() {
            *pt_buf.ptr.cast::<u64>().add(i) = pg.address;
        }
        let pts_buf = env.alloc(size_of::<u64>());
        *pts_buf.ptr.cast::<u64>() = pt_buf.address;

        let inv_freq = env.alloc(ROPE_HALF * size_of::<f32>());
        for i in 0..ROPE_HALF {
            let v = 1.0 / ROPE_THETA.powf((2 * i) as f64 / (ROPE_DIM as f64));
            *inv_freq.ptr.cast::<f32>().add(i) = v as f32;
        }
        let qn_w = env.alloc(ATTN_HD * size_of::<u16>());
        let kn_w = env.alloc(ATTN_HD * size_of::<u16>());
        let iqn_w = env.alloc(IDX_HD * size_of::<u16>());
        let ikn_w = env.alloc(IDX_HD * size_of::<u16>());
        core::slice::from_raw_parts_mut(qn_w.ptr.cast::<u16>(), ATTN_HD).fill(0);
        core::slice::from_raw_parts_mut(kn_w.ptr.cast::<u16>(), ATTN_HD).fill(0);
        core::slice::from_raw_parts_mut(iqn_w.ptr.cast::<u16>(), IDX_HD).fill(0);
        core::slice::from_raw_parts_mut(ikn_w.ptr.cast::<u16>(), IDX_HD).fill(0);

        // Fill pre-existing KV + compressed IK pages directly for tokens 0..TOTAL_TOK-1,
        // then test `q4_qsa_qk_store`, `q4_idx_q_prep`, `q4_idx_k_compress` on the final 7 tokens.
        for pg in &pages {
            let sl = core::slice::from_raw_parts_mut(pg.ptr.cast::<u16>(), KV_PAGE_ELEMS);
            for v in sl.iter_mut() {
                *v = f32_to_bf16(rng.next_f32() * 0.25);
            }
        }
        let tail_k = env.alloc(4 * IDX_HD * size_of::<u16>());
        let tail_pos = env.alloc(4 * size_of::<i32>());
        let tk_ptr = env.alloc(size_of::<u64>());
        let tp_ptr = env.alloc(size_of::<u64>());
        *tk_ptr.ptr.cast::<u64>() = tail_k.address;
        *tp_ptr.ptr.cast::<u64>() = tail_pos.address;
        core::slice::from_raw_parts_mut(tail_k.ptr.cast::<u16>(), 4 * IDX_HD).fill(0);
        core::slice::from_raw_parts_mut(tail_pos.ptr.cast::<i32>(), 4).fill(0);

        const LAST_M: usize = 7;
        const START: usize = TOTAL_TOK - LAST_M; // 2300 (group-aligned: 2300..2303 completes group 575, 2304..2306 tail!)
        let qg_raw = env.alloc(LAST_M * ATTN_QH * ATTN_HD * 2 * size_of::<f32>());
        let k_raw = env.alloc(LAST_M * ATTN_KVH * ATTN_HD * size_of::<f32>());
        let v_raw = env.alloc(LAST_M * ATTN_KVH * ATTN_HD * size_of::<f32>());
        let iqk_raw = env.alloc(LAST_M * (IDX_QH + 1) * IDX_HD * size_of::<f32>());
        let q_out = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<u16>());
        let g_out = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<u16>());
        let iq_out = env.alloc(LAST_M * IDX_QH * IDX_HD * size_of::<u16>());
        let mpos = env.alloc(LAST_M * 4 * size_of::<i32>());
        let poss = env.alloc(LAST_M * size_of::<i32>());
        for v in core::slice::from_raw_parts_mut(
            qg_raw.ptr.cast::<f32>(),
            LAST_M * ATTN_QH * ATTN_HD * 2,
        ) {
            *v = bf(rng.next_f32() * 0.5);
        }
        for v in
            core::slice::from_raw_parts_mut(k_raw.ptr.cast::<f32>(), LAST_M * ATTN_KVH * ATTN_HD)
        {
            *v = bf(rng.next_f32() * 0.5);
        }
        for v in
            core::slice::from_raw_parts_mut(v_raw.ptr.cast::<f32>(), LAST_M * ATTN_KVH * ATTN_HD)
        {
            *v = bf(rng.next_f32() * 0.5);
        }
        for v in core::slice::from_raw_parts_mut(
            iqk_raw.ptr.cast::<f32>(),
            LAST_M * (IDX_QH + 1) * IDX_HD,
        ) {
            *v = bf(rng.next_f32() * 0.5);
        }
        for r in 0..LAST_M {
            let p = (START + r) as i32;
            *poss.ptr.cast::<i32>().add(r) = p;
            let mp = mpos.ptr.cast::<i32>().add(r * 4);
            *mp = p;
            *mp.add(1) = p;
            *mp.add(2) = p;
            *mp.add(3) = 0;
        }

        let max_g = TOTAL_TOK / IDX_GROUP; // 576
        let sc2 = env.alloc(LAST_M * max_g * size_of::<f32>());
        let sel2 = env.alloc(LAST_M * IDX_BUDGET_GROUPS * size_of::<i32>());
        const NPARTS: usize = 8;
        let part_o = env.alloc(LAST_M * NPARTS * ATTN_QH * ATTN_HD * size_of::<f32>());
        let part_ml = env.alloc(LAST_M * NPARTS * ATTN_QH * 2 * size_of::<f32>());
        let out_dec = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<f32>());
        let out_pf = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<f32>());

        let k_store = env.kernel(c"q4_qsa_qk_store");
        let k_iq = env.kernel(c"q4_idx_q_prep");
        let k_ik = env.kernel(c"q4_idx_k_compress");
        let k_isc = env.kernel(c"q4_idx_score");
        let k_ap = env.kernel(c"q4_qsa_attend_part");
        let k_ac = env.kernel(c"q4_qsa_attend_combine");
        let k_apf = env.kernel(c"q4_qsa_attend_prefill");

        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_store);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const qg_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const k_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const v_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const qn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const kn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const inv_freq, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const mpos, 0);
        gpu_bind_buffer(&raw mut cmd, 7, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 8, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 9, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 10, &raw const g_out, 0);
        bind_val(
            &raw mut cmd,
            11,
            &QsaStoreParam {
                rows: LAST_M as u32,
                is_batch: 0,
                eps: RMS_EPS,
                write_kv: 1,
            },
        );
        gpu_run_kernel(
            &raw mut cmd,
            (ATTN_QH + ATTN_KVH) as u32,
            LAST_M as u32,
            1,
            256,
            1,
            1,
        );

        let ip = IdxPrepParam {
            rows: LAST_M as u32,
            is_batch: 0,
            eps: RMS_EPS,
            write_tail: 1,
            ik_bf_off: KV_IK_OFF as u32,
        };
        gpu_select_kernel(&raw mut cmd, k_iq);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const iqk_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const iqn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const inv_freq, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const mpos, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const iq_out, 0);
        bind_val(&raw mut cmd, 5, &ip);
        gpu_run_kernel(&raw mut cmd, IDX_QH as u32, LAST_M as u32, 1, 128, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_ik);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const iqk_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const ikn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const inv_freq, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const mpos, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const tk_ptr, 0);
        gpu_bind_buffer(&raw mut cmd, 7, &raw const tp_ptr, 0);
        bind_val(&raw mut cmd, 8, &ip);
        gpu_run_kernel(&raw mut cmd, 1, 1, 1, 128, 1, 1);
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_isc);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const iq_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sc2, 0);
        bind_val(
            &raw mut cmd,
            4,
            &IdxScoreParam {
                rows: LAST_M as u32,
                max_groups: max_g as u32,
                is_batch: 0,
                ik_bf_off: KV_IK_OFF as u32,
            },
        );
        gpu_run_kernel(
            &raw mut cmd,
            max_g.div_ceil(8) as u32,
            LAST_M as u32,
            1,
            256,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_topk);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const sc2, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const sel2, 0);
        bind_val(
            &raw mut cmd,
            3,
            &IdxTopkParam {
                rows: LAST_M as u32,
                score_stride: max_g as u32,
                is_batch: 0,
            },
        );
        gpu_run_kernel(&raw mut cmd, LAST_M as u32, 1, 1, 256, 1, 1);
        gpu_barrier(&raw mut cmd);

        let adp = AttendDecodeParam {
            rows: LAST_M as u32,
            nparts: NPARTS as u32,
            is_batch: 0,
            has_sel: 1,
        };
        gpu_select_kernel(&raw mut cmd, k_ap);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sel2, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const part_o, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const part_ml, 0);
        bind_val(&raw mut cmd, 6, &adp);
        gpu_run_kernel(
            &raw mut cmd,
            (NPARTS * ATTN_KVH) as u32,
            LAST_M as u32,
            1,
            256,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_ac);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const part_o, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const part_ml, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const g_out, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const out_dec, 0);
        bind_val(&raw mut cmd, 4, &adp);
        gpu_run_kernel(&raw mut cmd, ATTN_QH as u32, LAST_M as u32, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_apf);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const g_out, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pt_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sel2, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const out_pf, 0);
        bind_val(
            &raw mut cmd,
            5,
            &AttendPrefillParam {
                rows: LAST_M as u32,
                start_pos: START as u32,
                use_sparse: 1,
            },
        );
        gpu_run_kernel(&raw mut cmd, ATTN_KVH as u32, LAST_M as u32, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let od = core::slice::from_raw_parts(out_dec.ptr.cast::<f32>(), LAST_M * ATTN_QH * ATTN_HD);
        let op = core::slice::from_raw_parts(out_pf.ptr.cast::<f32>(), LAST_M * ATTN_QH * ATTN_HD);
        let max_d = od
            .iter()
            .zip(op)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d <= 0.01, "sparse QSA split-K vs prefill diff {max_d}");

        // Verify compressed indexer key for completed group 575 (tokens 2300..2303) is finite and non-zero.
        let grp575_page = core::slice::from_raw_parts(
            pages[575 / KV_PAGE_GROUPS].ptr.cast::<u16>(),
            KV_PAGE_ELEMS,
        );
        let grp575_ik = &grp575_page[KV_IK_OFF + (575 % KV_PAGE_GROUPS) * IDX_HD
            ..KV_IK_OFF + ((575 % KV_PAGE_GROUPS) + 1) * IDX_HD];
        assert!(
            grp575_ik.iter().any(|&b| bf16_to_f32(b).abs() > 1e-4)
                && grp575_ik.iter().all(|&b| bf16_to_f32(b).is_finite()),
            "group 575 compressed indexer key must be finite and non-zero"
        );

        // Cross-check last row (pos = 2306, 512 selected groups + 3 tail tokens) head 0 on CPU!
        let r = LAST_M - 1;
        let q_sl = core::slice::from_raw_parts(
            q_out.ptr.cast::<u16>().add(r * ATTN_QH * ATTN_HD),
            ATTN_HD,
        );
        let g_sl = core::slice::from_raw_parts(
            g_out.ptr.cast::<u16>().add(r * ATTN_QH * ATTN_HD),
            ATTN_HD,
        );
        let sel_r = core::slice::from_raw_parts(
            sel2.ptr.cast::<i32>().add(r * IDX_BUDGET_GROUPS),
            IDX_BUDGET_GROUPS,
        );
        let mut kv_list = Vec::with_capacity(IDX_BUDGET_GROUPS * 4 + 3);
        for &grp in sel_r {
            for off in 0..4 {
                kv_list.push((grp as usize) * 4 + off);
            }
        }
        kv_list.extend([2304usize, 2305, 2306]);
        let mut logits = Vec::with_capacity(kv_list.len());
        let scale = (ATTN_HD as f32).sqrt().recip();
        for &kp in &kv_list {
            let pg = core::slice::from_raw_parts(
                pages[kp / KV_PAGE_TOKENS].ptr.cast::<u16>(),
                KV_PAGE_ELEMS,
            );
            let lo = kp % KV_PAGE_TOKENS;
            let base = (lo * ATTN_KVH) * ATTN_HD;
            let dot: f32 = (0..ATTN_HD)
                .map(|d| bf16_to_f32(q_sl[d]) * bf16_to_f32(pg[base + d]))
                .sum();
            logits.push(dot * scale);
        }
        let lmax = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - lmax).exp()).collect();
        let esum: f32 = exps.iter().sum();
        let mut cpu_diff = 0.0_f32;
        for d in 0..ATTN_HD {
            let mut acc = 0.0_f32;
            for (&kp, &w) in kv_list.iter().zip(&exps) {
                let pg = core::slice::from_raw_parts(
                    pages[kp / KV_PAGE_TOKENS].ptr.cast::<u16>(),
                    KV_PAGE_ELEMS,
                );
                let lo = kp % KV_PAGE_TOKENS;
                acc += w * bf16_to_f32(pg[KV_V_OFF + (lo * ATTN_KVH) * ATTN_HD + d]);
            }
            let want = bf(bf(acc / esum) * sigmoid(bf16_to_f32(g_sl[d])));
            cpu_diff = cpu_diff.max((od[r * ATTN_QH * ATTN_HD + d] - want).abs());
        }
        assert!(cpu_diff <= 0.01, "sparse QSA vs CPU ref diff {cpu_diff}");

        for mut pg in pages {
            gpu_free(&raw mut pg);
        }
        for mut b in [
            scores, pos_buf, sel, pt_buf, pts_buf, inv_freq, qn_w, kn_w, iqn_w, ikn_w, tail_k,
            tail_pos, tk_ptr, tp_ptr, qg_raw, k_raw, v_raw, iqk_raw, q_out, g_out, iq_out, mpos,
            poss, sc2, sel2, part_o, part_ml, out_dec, out_pf,
        ] {
            gpu_free(&raw mut b);
        }
        env.close();
    }
}

/// Verifies FP8 E4M3 QSA KV store, parameterized BF16 `IK` indexing, and split-K/prefill attention
/// in both dense and sparse modes against an FP32 CPU reference.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_qwen4_qsa_fp8_kv() {
    // SAFETY: All GPU page tables and buffers remain valid across command execution.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new(SEED ^ 0x5157_4650);

        const TOTAL_TOK: usize = 2307;
        const NPAGES: usize = TOTAL_TOK.div_ceil(KV_PAGE_TOKENS);
        const LAST_M: usize = 7;
        const START: usize = TOTAL_TOK - LAST_M;
        const NPARTS: usize = 8;

        let mut pages = Vec::with_capacity(NPAGES);
        for _ in 0..NPAGES {
            pages.push(env.alloc(KV_FP8_PAGE_BYTES));
        }
        let pt_buf = env.alloc(NPAGES * size_of::<u64>());
        for (i, pg) in pages.iter().enumerate() {
            *pt_buf.ptr.cast::<u64>().add(i) = pg.address;
        }
        let pts_buf = env.alloc(size_of::<u64>());
        *pts_buf.ptr.cast::<u64>() = pt_buf.address;

        let inv_freq = env.alloc(ROPE_HALF * size_of::<f32>());
        for i in 0..ROPE_HALF {
            let v = 1.0 / ROPE_THETA.powf((2 * i) as f64 / (ROPE_DIM as f64));
            *inv_freq.ptr.cast::<f32>().add(i) = v as f32;
        }
        let qn_w = env.alloc(ATTN_HD * size_of::<u16>());
        let kn_w = env.alloc(ATTN_HD * size_of::<u16>());
        let iqn_w = env.alloc(IDX_HD * size_of::<u16>());
        let ikn_w = env.alloc(IDX_HD * size_of::<u16>());
        core::slice::from_raw_parts_mut(qn_w.ptr.cast::<u16>(), ATTN_HD).fill(0);
        core::slice::from_raw_parts_mut(kn_w.ptr.cast::<u16>(), ATTN_HD).fill(0);
        core::slice::from_raw_parts_mut(iqn_w.ptr.cast::<u16>(), IDX_HD).fill(0);
        core::slice::from_raw_parts_mut(ikn_w.ptr.cast::<u16>(), IDX_HD).fill(0);

        // Populate pre-existing aligned FP8 K/V codes, paired FP16 scales, and BF16 IK rows across all pages.
        let mut head_tmp = [0.0_f32; ATTN_HD];
        for pg in &pages {
            let bytes = core::slice::from_raw_parts_mut(pg.ptr, KV_FP8_PAGE_BYTES);
            for slot in 0..KV_PAGE_TOKENS {
                for is_v in [false, true] {
                    for kvh in 0..ATTN_KVH {
                        for v in &mut head_tmp {
                            *v = rng.next_f32() * 0.25;
                        }
                        fp8_kv_pack_head(bytes, slot, kvh, is_v, &head_tmp);
                    }
                }
            }
            let ik = core::slice::from_raw_parts_mut(
                pg.ptr.add(KV_FP8_IK_BYTE_OFF).cast::<u16>(),
                KV_PAGE_GROUPS * IDX_HD,
            );
            for v in ik.iter_mut() {
                *v = f32_to_bf16(rng.next_f32() * 0.25);
            }
        }

        let tail_k = env.alloc(4 * IDX_HD * size_of::<u16>());
        let tail_pos = env.alloc(4 * size_of::<i32>());
        let tk_ptr = env.alloc(size_of::<u64>());
        let tp_ptr = env.alloc(size_of::<u64>());
        *tk_ptr.ptr.cast::<u64>() = tail_k.address;
        *tp_ptr.ptr.cast::<u64>() = tail_pos.address;
        core::slice::from_raw_parts_mut(tail_k.ptr.cast::<u16>(), 4 * IDX_HD).fill(0);
        core::slice::from_raw_parts_mut(tail_pos.ptr.cast::<i32>(), 4).fill(0);

        let qg_raw = env.alloc(LAST_M * ATTN_QH * ATTN_HD * 2 * size_of::<f32>());
        let k_raw = env.alloc(LAST_M * ATTN_KVH * ATTN_HD * size_of::<f32>());
        let v_raw = env.alloc(LAST_M * ATTN_KVH * ATTN_HD * size_of::<f32>());
        let iqk_raw = env.alloc(LAST_M * (IDX_QH + 1) * IDX_HD * size_of::<f32>());
        let q_out = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<u16>());
        let g_out = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<u16>());
        let iq_out = env.alloc(LAST_M * IDX_QH * IDX_HD * size_of::<u16>());
        let mpos = env.alloc(LAST_M * 4 * size_of::<i32>());
        let poss = env.alloc(LAST_M * size_of::<i32>());
        for v in core::slice::from_raw_parts_mut(
            qg_raw.ptr.cast::<f32>(),
            LAST_M * ATTN_QH * ATTN_HD * 2,
        ) {
            *v = bf(rng.next_f32() * 0.5);
        }
        let k_sl =
            core::slice::from_raw_parts_mut(k_raw.ptr.cast::<f32>(), LAST_M * ATTN_KVH * ATTN_HD);
        for v in k_sl.iter_mut() {
            *v = bf(rng.next_f32() * 0.5);
        }
        let v_sl =
            core::slice::from_raw_parts_mut(v_raw.ptr.cast::<f32>(), LAST_M * ATTN_KVH * ATTN_HD);
        for v in v_sl.iter_mut() {
            *v = bf(rng.next_f32() * 0.5);
        }
        // Leave row 0, KV head 1 value all-zero to test the zero-amax scale path.
        v_sl[ATTN_HD..2 * ATTN_HD].fill(0.0);
        for v in core::slice::from_raw_parts_mut(
            iqk_raw.ptr.cast::<f32>(),
            LAST_M * (IDX_QH + 1) * IDX_HD,
        ) {
            *v = bf(rng.next_f32() * 0.5);
        }
        for r in 0..LAST_M {
            let p = (START + r) as i32;
            *poss.ptr.cast::<i32>().add(r) = p;
            let mp = mpos.ptr.cast::<i32>().add(r * 4);
            *mp = p;
            *mp.add(1) = p;
            *mp.add(2) = p;
            *mp.add(3) = 0;
        }

        let max_g = TOTAL_TOK / IDX_GROUP;
        let sc2 = env.alloc(LAST_M * max_g * size_of::<f32>());
        let sel2 = env.alloc(LAST_M * IDX_BUDGET_GROUPS * size_of::<i32>());
        let part_o = env.alloc(LAST_M * NPARTS * ATTN_QH * ATTN_HD * size_of::<f32>());
        let part_ml = env.alloc(LAST_M * NPARTS * ATTN_QH * 2 * size_of::<f32>());
        let out_dec = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<f32>());
        let out_pf = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<f32>());
        let out_dense_dec = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<f32>());
        let out_dense_pf = env.alloc(LAST_M * ATTN_QH * ATTN_HD * size_of::<f32>());

        let k_store = env.kernel(c"q4_qsa_qk_store_fp8");
        let k_iq = env.kernel(c"q4_idx_q_prep");
        let k_ik = env.kernel(c"q4_idx_k_compress");
        let k_isc = env.kernel(c"q4_idx_score");
        let k_topk = env.kernel(c"q4_idx_topk_512");
        let k_ap = env.kernel(c"q4_qsa_attend_part_fp8");
        let k_ac = env.kernel(c"q4_qsa_attend_combine");
        let k_apf = env.kernel(c"q4_qsa_attend_prefill_fp8");

        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_store);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const qg_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const k_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const v_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const qn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const kn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const inv_freq, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const mpos, 0);
        gpu_bind_buffer(&raw mut cmd, 7, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 8, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 9, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 10, &raw const g_out, 0);
        bind_val(
            &raw mut cmd,
            11,
            &QsaStoreParam {
                rows: LAST_M as u32,
                is_batch: 0,
                eps: RMS_EPS,
                write_kv: 1,
            },
        );
        gpu_run_kernel(
            &raw mut cmd,
            (ATTN_QH + ATTN_KVH) as u32,
            LAST_M as u32,
            1,
            256,
            1,
            1,
        );

        let ip = IdxPrepParam {
            rows: LAST_M as u32,
            is_batch: 0,
            eps: RMS_EPS,
            write_tail: 1,
            ik_bf_off: KV_FP8_IK_BF_OFF as u32,
        };
        gpu_select_kernel(&raw mut cmd, k_iq);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const iqk_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const iqn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const inv_freq, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const mpos, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const iq_out, 0);
        bind_val(&raw mut cmd, 5, &ip);
        gpu_run_kernel(&raw mut cmd, IDX_QH as u32, LAST_M as u32, 1, 128, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_ik);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const iqk_raw, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const ikn_w, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const inv_freq, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const mpos, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const tk_ptr, 0);
        gpu_bind_buffer(&raw mut cmd, 7, &raw const tp_ptr, 0);
        bind_val(&raw mut cmd, 8, &ip);
        gpu_run_kernel(&raw mut cmd, 1, 1, 1, 128, 1, 1);
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_isc);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const iq_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sc2, 0);
        bind_val(
            &raw mut cmd,
            4,
            &IdxScoreParam {
                rows: LAST_M as u32,
                max_groups: max_g as u32,
                is_batch: 0,
                ik_bf_off: KV_FP8_IK_BF_OFF as u32,
            },
        );
        gpu_run_kernel(
            &raw mut cmd,
            max_g.div_ceil(8) as u32,
            LAST_M as u32,
            1,
            256,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_topk);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const sc2, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const sel2, 0);
        bind_val(
            &raw mut cmd,
            3,
            &IdxTopkParam {
                rows: LAST_M as u32,
                score_stride: max_g as u32,
                is_batch: 0,
            },
        );
        gpu_run_kernel(&raw mut cmd, LAST_M as u32, 1, 1, 256, 1, 1);
        gpu_barrier(&raw mut cmd);

        // Sparse FP8 split-K decode and prefill.
        let adp_sparse = AttendDecodeParam {
            rows: LAST_M as u32,
            nparts: NPARTS as u32,
            is_batch: 0,
            has_sel: 1,
        };
        gpu_select_kernel(&raw mut cmd, k_ap);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sel2, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const part_o, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const part_ml, 0);
        bind_val(&raw mut cmd, 6, &adp_sparse);
        gpu_run_kernel(
            &raw mut cmd,
            (NPARTS * ATTN_KVH) as u32,
            LAST_M as u32,
            1,
            256,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_ac);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const part_o, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const part_ml, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const g_out, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const out_dec, 0);
        bind_val(&raw mut cmd, 4, &adp_sparse);
        gpu_run_kernel(&raw mut cmd, ATTN_QH as u32, LAST_M as u32, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_apf);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const g_out, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pt_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sel2, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const out_pf, 0);
        bind_val(
            &raw mut cmd,
            5,
            &AttendPrefillParam {
                rows: LAST_M as u32,
                start_pos: START as u32,
                use_sparse: 1,
            },
        );
        gpu_run_kernel(&raw mut cmd, ATTN_KVH as u32, LAST_M as u32, 1, 256, 1, 1);
        gpu_barrier(&raw mut cmd);

        // Dense FP8 split-K decode and prefill (attending over all 2300..2306 tokens).
        let adp_dense = AttendDecodeParam {
            rows: LAST_M as u32,
            nparts: NPARTS as u32,
            is_batch: 0,
            has_sel: 0,
        };
        gpu_select_kernel(&raw mut cmd, k_ap);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const poss, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pts_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sel2, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const part_o, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const part_ml, 0);
        bind_val(&raw mut cmd, 6, &adp_dense);
        gpu_run_kernel(
            &raw mut cmd,
            (NPARTS * ATTN_KVH) as u32,
            LAST_M as u32,
            1,
            256,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_ac);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const part_o, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const part_ml, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const g_out, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const out_dense_dec, 0);
        bind_val(&raw mut cmd, 4, &adp_dense);
        gpu_run_kernel(&raw mut cmd, ATTN_QH as u32, LAST_M as u32, 1, 256, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_apf);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const q_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const g_out, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pt_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const sel2, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const out_dense_pf, 0);
        bind_val(
            &raw mut cmd,
            5,
            &AttendPrefillParam {
                rows: LAST_M as u32,
                start_pos: START as u32,
                use_sparse: 0,
            },
        );
        gpu_run_kernel(&raw mut cmd, ATTN_KVH as u32, LAST_M as u32, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        // Verify stored FP8 V quantization accuracy and zero-head handling on row 0 (pos = START).
        let p0_slot = START % KV_PAGE_TOKENS;
        let p0_bytes =
            core::slice::from_raw_parts(pages[START / KV_PAGE_TOKENS].ptr, KV_FP8_PAGE_BYTES);
        let p0_vbase = KV_FP8_V_BYTE_OFF + p0_slot * KV_FP8_ROW_BYTES;
        assert!(
            p0_bytes[p0_vbase..p0_vbase + ATTN_KVH * ATTN_HD]
                .iter()
                .all(|&b| (b & 0x7f) != 0x7f),
            "FP8 KV store must never emit NaN codes"
        );
        let v0_amax = v_sl[..ATTN_HD]
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        for (d, &want_v) in v_sl.iter().enumerate().take(ATTN_HD) {
            let err =
                (fp8_kv_get(p0_bytes, p0_slot, 0, true, d) - want_v).abs() / v0_amax.max(1e-6);
            assert!(err <= 0.08, "FP8 V head 0 dim {d} relative error {err}");
            assert_eq!(
                fp8_kv_get(p0_bytes, p0_slot, 1, true, d),
                0.0,
                "zero V head must decode to exact zero"
            );
        }

        // Verify split-K vs prefill parity in both sparse and dense FP8 modes.
        let od = core::slice::from_raw_parts(out_dec.ptr.cast::<f32>(), LAST_M * ATTN_QH * ATTN_HD);
        let op = core::slice::from_raw_parts(out_pf.ptr.cast::<f32>(), LAST_M * ATTN_QH * ATTN_HD);
        let sparse_diff = od
            .iter()
            .zip(op)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            sparse_diff <= 0.01,
            "sparse FP8 QSA split-K vs prefill diff {sparse_diff}"
        );
        let odd = core::slice::from_raw_parts(
            out_dense_dec.ptr.cast::<f32>(),
            LAST_M * ATTN_QH * ATTN_HD,
        );
        let odp =
            core::slice::from_raw_parts(out_dense_pf.ptr.cast::<f32>(), LAST_M * ATTN_QH * ATTN_HD);
        let dense_diff = odd
            .iter()
            .zip(odp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            dense_diff <= 0.01,
            "dense FP8 QSA split-K vs prefill diff {dense_diff}"
        );

        // Cross-check both KV heads (`qh = 0` -> `kvh = 0` and `qh = 8` -> `kvh = 1`) on the final row against CPU FP32 reference.
        let r = LAST_M - 1;
        let sel_r = core::slice::from_raw_parts(
            sel2.ptr.cast::<i32>().add(r * IDX_BUDGET_GROUPS),
            IDX_BUDGET_GROUPS,
        );
        let mut sparse_kv = Vec::with_capacity(IDX_BUDGET_GROUPS * 4 + 3);
        for &grp in sel_r {
            for off in 0..4 {
                sparse_kv.push((grp as usize) * 4 + off);
            }
        }
        sparse_kv.extend([2304usize, 2305, 2306]);
        let dense_kv: Vec<usize> = (0..TOTAL_TOK).collect();
        let scale = (ATTN_HD as f32).sqrt().recip();

        for (label, kv_list, gpu_out) in [
            ("sparse", sparse_kv.as_slice(), od),
            ("dense", dense_kv.as_slice(), odd),
        ] {
            for (qh, kvh) in [(0usize, 0usize), (8usize, 1usize)] {
                let q_sl = core::slice::from_raw_parts(
                    q_out.ptr.cast::<u16>().add((r * ATTN_QH + qh) * ATTN_HD),
                    ATTN_HD,
                );
                let g_sl = core::slice::from_raw_parts(
                    g_out.ptr.cast::<u16>().add((r * ATTN_QH + qh) * ATTN_HD),
                    ATTN_HD,
                );
                let mut logits = Vec::with_capacity(kv_list.len());
                for &kp in kv_list {
                    let pg = core::slice::from_raw_parts(
                        pages[kp / KV_PAGE_TOKENS].ptr,
                        KV_FP8_PAGE_BYTES,
                    );
                    let lo = kp % KV_PAGE_TOKENS;
                    let dot: f32 = (0..ATTN_HD)
                        .map(|d| bf16_to_f32(q_sl[d]) * fp8_kv_get(pg, lo, kvh, false, d))
                        .sum();
                    logits.push(dot * scale);
                }
                let lmax = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|&v| (v - lmax).exp()).collect();
                let esum: f32 = exps.iter().sum();
                let mut cpu_diff = 0.0_f32;
                for d in 0..ATTN_HD {
                    let mut acc = 0.0_f32;
                    for (&kp, &w) in kv_list.iter().zip(&exps) {
                        let pg = core::slice::from_raw_parts(
                            pages[kp / KV_PAGE_TOKENS].ptr,
                            KV_FP8_PAGE_BYTES,
                        );
                        let lo = kp % KV_PAGE_TOKENS;
                        acc += w * fp8_kv_get(pg, lo, kvh, true, d);
                    }
                    let want = bf(bf(acc / esum) * sigmoid(bf16_to_f32(g_sl[d])));
                    let got = gpu_out[(r * ATTN_QH + qh) * ATTN_HD + d];
                    cpu_diff = cpu_diff.max((got - want).abs());
                }
                assert!(
                    cpu_diff <= 0.01,
                    "{label} FP8 QSA qh={qh} vs CPU ref diff {cpu_diff}"
                );
            }
        }

        for mut pg in pages {
            gpu_free(&raw mut pg);
        }
        for mut b in [
            pt_buf,
            pts_buf,
            inv_freq,
            qn_w,
            kn_w,
            iqn_w,
            ikn_w,
            tail_k,
            tail_pos,
            tk_ptr,
            tp_ptr,
            qg_raw,
            k_raw,
            v_raw,
            iqk_raw,
            q_out,
            g_out,
            iq_out,
            mpos,
            poss,
            sc2,
            sel2,
            part_o,
            part_ml,
            out_dec,
            out_pf,
            out_dense_dec,
            out_dense_pf,
        ] {
            gpu_free(&raw mut b);
        }
        env.close();
    }
}

/// Verifies top-8 softmax router and FP8 `[128, 128]` block-scaled MoE (decode MV vs prefill MM vs CPU).
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_qwen4_router_and_fp8_moe() {
    // SAFETY: All GPU buffers are properly sized and freed after `gpu_sync`.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new(SEED ^ 0xbeef);
        const ROWS: usize = 3;
        const NUM_TEST_EXPERTS: usize = 12;

        // 1. Router top-8 normalization + tie breaking.
        let rlog = env.alloc(ROWS * EXPERTS * size_of::<f32>());
        let rids = env.alloc(ROWS * TOPK * size_of::<u32>());
        let rwts = env.alloc(ROWS * TOPK * size_of::<f32>());
        let rls = core::slice::from_raw_parts_mut(rlog.ptr.cast::<f32>(), ROWS * EXPERTS);
        for v in rls.iter_mut() {
            *v = -10.0;
        }
        for r in 0..ROWS {
            for e in 0..NUM_TEST_EXPERTS {
                rls[r * EXPERTS + e] = rng.next_f32() * 2.0;
            }
        }
        let k_route = env.kernel(c"q4_route_topk");
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_route);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const rlog, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const rids, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const rwts, 0);
        bind_val(&raw mut cmd, 3, &RouteParam { rows: ROWS as u32 });
        gpu_run_kernel(&raw mut cmd, ROWS as u32, 1, 1, 256, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        let ids_got = core::slice::from_raw_parts(rids.ptr.cast::<u32>(), ROWS * TOPK);
        let wts_got = core::slice::from_raw_parts(rwts.ptr.cast::<f32>(), ROWS * TOPK);
        for r in 0..ROWS {
            let row = &rls[r * EXPERTS..(r + 1) * EXPERTS];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
            let s: f32 = ex.iter().sum();
            let probs: Vec<f32> = ex.iter().map(|&v| v / s).collect();
            let mut order: Vec<usize> = (0..EXPERTS).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
            let top_sum: f32 = order[..TOPK].iter().map(|&e| probs[e]).sum();
            for k in 0..TOPK {
                assert_eq!(ids_got[r * TOPK + k] as usize, order[k]);
                let want_w = bf(probs[order[k]] / top_sum);
                assert!((wts_got[r * TOPK + k] - want_w).abs() <= 0.01);
            }
        }

        // 2. Allocate 12 synthetic FP8 [128, 128] block-scaled experts.
        let wg_bytes = MOE_INTER * HIDDEN;
        let sg_elems = (MOE_INTER / FP8_BLK) * (HIDDEN / FP8_BLK);
        let wd_bytes = HIDDEN * MOE_INTER;
        let sd_elems = (HIDDEN / FP8_BLK) * (MOE_INTER / FP8_BLK);
        let mut exp_bufs = Vec::new();
        let addrs_buf = env.alloc(EXPERTS * size_of::<ExpertAddr>());
        let addrs = core::slice::from_raw_parts_mut(addrs_buf.ptr.cast::<ExpertAddr>(), EXPERTS);
        addrs.fill(ExpertAddr::default());
        for slot in addrs.iter_mut().take(NUM_TEST_EXPERTS) {
            let wg = env.alloc(wg_bytes);
            let sg = env.alloc(sg_elems * size_of::<f32>());
            let wu = env.alloc(wg_bytes);
            let su = env.alloc(sg_elems * size_of::<f32>());
            let wd = env.alloc(wd_bytes);
            let sd = env.alloc(sd_elems * size_of::<f32>());
            for b in core::slice::from_raw_parts_mut(wg.ptr, wg_bytes) {
                *b = rng.next_fp8();
            }
            for b in core::slice::from_raw_parts_mut(wu.ptr, wg_bytes) {
                *b = rng.next_fp8();
            }
            for b in core::slice::from_raw_parts_mut(wd.ptr, wd_bytes) {
                *b = rng.next_fp8();
            }
            for v in core::slice::from_raw_parts_mut(sg.ptr.cast::<f32>(), sg_elems) {
                *v = 0.002 + (rng.next_f32().abs()) * 0.002;
            }
            for v in core::slice::from_raw_parts_mut(su.ptr.cast::<f32>(), sg_elems) {
                *v = 0.002 + (rng.next_f32().abs()) * 0.002;
            }
            for v in core::slice::from_raw_parts_mut(sd.ptr.cast::<f32>(), sd_elems) {
                *v = 0.002 + (rng.next_f32().abs()) * 0.002;
            }
            *slot = ExpertAddr {
                w_gate: wg.address,
                s_gate: sg.address,
                w_up: wu.address,
                s_up: su.address,
                w_down: wd.address,
                s_down: sd.address,
                factor: [1.0; 4],
            };
            exp_bufs.extend([wg, sg, wu, su, wd, sd]);
        }

        let x = env.alloc(ROWS * HIDDEN * size_of::<f32>());
        let shared_out = env.alloc(ROWS * HIDDEN * size_of::<f32>());
        let shared_gate = env.alloc(ROWS * size_of::<f32>());
        let inj = env.alloc(ROWS * HC * size_of::<f32>());
        let h_mv = env.alloc(ROWS * HC_HIDDEN * size_of::<f32>());
        let h_mm = env.alloc(ROWS * HC_HIDDEN * size_of::<f32>());
        let inter_mv = env.alloc(ROWS * TOPK * MOE_INTER * size_of::<u16>());
        for v in core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), ROWS * HIDDEN) {
            *v = bf(rng.next_f32() * 0.5);
        }
        for v in core::slice::from_raw_parts_mut(shared_out.ptr.cast::<f32>(), ROWS * HIDDEN) {
            *v = bf(rng.next_f32() * 0.2);
        }
        for v in core::slice::from_raw_parts_mut(shared_gate.ptr.cast::<f32>(), ROWS) {
            *v = bf(rng.next_f32());
        }
        for v in core::slice::from_raw_parts_mut(inj.ptr.cast::<f32>(), ROWS * HC) {
            *v = bf(0.5 + rng.next_f32().abs());
        }
        for i in 0..ROWS * HC_HIDDEN {
            let v = bf(rng.next_f32() * 0.5);
            *h_mv.ptr.cast::<f32>().add(i) = v;
            *h_mm.ptr.cast::<f32>().add(i) = v;
        }

        // Group `(row, k)` pairs by expert for the cooperative prefill MM kernels.
        let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); NUM_TEST_EXPERTS];
        for r in 0..ROWS {
            for k in 0..TOPK {
                let e = ids_got[r * TOPK + k] as usize;
                buckets[e].push((r, k, wts_got[r * TOPK + k]));
            }
        }
        let mut ptok_v = Vec::new();
        let mut pw_v = Vec::new();
        let mut tiles_v = Vec::new();
        let mut tok_pairs_v = vec![0u32; ROWS * TOPK];
        for (e, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let start = ptok_v.len() as u32;
            for &(r, k, w) in items {
                let pidx = ptok_v.len() as u32;
                ptok_v.push(r as u32);
                pw_v.push(w);
                tok_pairs_v[r * TOPK + k] = pidx;
            }
            tiles_v.push(MoeTile {
                expert: e as u32,
                start,
                count: items.len() as u32,
                pad: 0,
            });
        }

        let ptok_b = env.alloc(ptok_v.len() * size_of::<u32>());
        let pw_b = env.alloc(pw_v.len() * size_of::<f32>());
        let tiles_b = env.alloc(tiles_v.len() * size_of::<MoeTile>());
        let tpairs_b = env.alloc(tok_pairs_v.len() * size_of::<u32>());
        let inter_mm = env.alloc(ptok_v.len() * MOE_INTER * size_of::<u16>());
        let pair_out = env.alloc(ptok_v.len() * HIDDEN * size_of::<f32>());
        core::slice::from_raw_parts_mut(ptok_b.ptr.cast::<u32>(), ptok_v.len())
            .copy_from_slice(&ptok_v);
        core::slice::from_raw_parts_mut(pw_b.ptr.cast::<f32>(), pw_v.len()).copy_from_slice(&pw_v);
        core::slice::from_raw_parts_mut(tiles_b.ptr.cast::<MoeTile>(), tiles_v.len())
            .copy_from_slice(&tiles_v);
        core::slice::from_raw_parts_mut(tpairs_b.ptr.cast::<u32>(), tok_pairs_v.len())
            .copy_from_slice(&tok_pairs_v);

        let k_up_mv = env.kernel(c"q4_moe_fp8_up_swiglu_mv");
        let k_dn_mv = env.kernel(c"q4_moe_fp8_down_reduce_mv");
        let k_up_mm = env.kernel(c"q4_moe_fp8_up_swiglu_mm");
        let k_dn_mm = env.kernel(c"q4_moe_fp8_down_mm");
        let k_comb = env.kernel(c"q4_moe_combine_inject");

        let mvp = MoeMvParam {
            rows: ROWS as u32,
            has_shared: 1,
            has_inject: 1,
        };
        let mut cmd = env.begin();
        gpu_select_kernel(&raw mut cmd, k_up_mv);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const addrs_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const x, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const rids, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const inter_mv, 0);
        bind_val(&raw mut cmd, 4, &mvp);
        gpu_run_kernel(
            &raw mut cmd,
            (MOE_INTER / 32) as u32,
            (ROWS * TOPK) as u32,
            1,
            256,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_dn_mv);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const addrs_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const inter_mv, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const rids, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const rwts, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const shared_out, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const shared_gate, 0);
        gpu_bind_buffer(&raw mut cmd, 6, &raw const inj, 0);
        gpu_bind_buffer(&raw mut cmd, 7, &raw const h_mv, 0);
        bind_val(&raw mut cmd, 8, &mvp);
        gpu_run_kernel(
            &raw mut cmd,
            (HIDDEN / 16) as u32,
            ROWS as u32,
            1,
            128,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_up_mm);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const addrs_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const x, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const ptok_b, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const tiles_b, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const inter_mm, 0);
        bind_val(
            &raw mut cmd,
            5,
            &MoeMmParam {
                ntiles: tiles_v.len() as u32,
                n: MOE_INTER as u32,
                k: HIDDEN as u32,
            },
        );
        gpu_run_kernel(
            &raw mut cmd,
            (MOE_INTER / 64) as u32,
            tiles_v.len() as u32,
            1,
            128,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_dn_mm);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const addrs_buf, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const inter_mm, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pw_b, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const tiles_b, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const pair_out, 0);
        bind_val(
            &raw mut cmd,
            5,
            &MoeMmParam {
                ntiles: tiles_v.len() as u32,
                n: HIDDEN as u32,
                k: MOE_INTER as u32,
            },
        );
        gpu_run_kernel(
            &raw mut cmd,
            (HIDDEN / 64) as u32,
            tiles_v.len() as u32,
            1,
            128,
            1,
            1,
        );
        gpu_barrier(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_comb);
        gpu_bind_buffer(&raw mut cmd, 0, &raw const pair_out, 0);
        gpu_bind_buffer(&raw mut cmd, 1, &raw const tpairs_b, 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const shared_out, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const shared_gate, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const inj, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const h_mm, 0);
        bind_val(
            &raw mut cmd,
            6,
            &MoeCombineParam {
                rows: ROWS as u32,
                dim: HIDDEN as u32,
                hc: HC as u32,
            },
        );
        gpu_run_kernel(
            &raw mut cmd,
            (HIDDEN / 256) as u32,
            ROWS as u32,
            1,
            256,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(env.gpu);

        // Verify decode MV `inter_mv` for pair (0, 0) against exact CPU FP8 block-128 matmul.
        let e0 = ids_got[0] as usize;
        let wg0 = core::slice::from_raw_parts(exp_bufs[e0 * 6].ptr, wg_bytes);
        let sg0 = core::slice::from_raw_parts(exp_bufs[e0 * 6 + 1].ptr.cast::<f32>(), sg_elems);
        let wu0 = core::slice::from_raw_parts(exp_bufs[e0 * 6 + 2].ptr, wg_bytes);
        let su0 = core::slice::from_raw_parts(exp_bufs[e0 * 6 + 3].ptr.cast::<f32>(), sg_elems);
        let x0 = core::slice::from_raw_parts(x.ptr.cast::<f32>(), HIDDEN);
        let imv = core::slice::from_raw_parts(inter_mv.ptr.cast::<u16>(), MOE_INTER);
        let mut cpu_diff = 0.0_f32;
        let mut worst_row = 0usize;
        let mut worst_got = 0.0_f32;
        let mut worst_want = 0.0_f32;
        for row_n in 0..MOE_INTER {
            let nb = row_n / FP8_BLK;
            let mut ag = 0.0_f32;
            let mut au = 0.0_f32;
            for kb in 0..(HIDDEN / FP8_BLK) {
                let scg = sg0[nb * (HIDDEN / FP8_BLK) + kb];
                let scu = su0[nb * (HIDDEN / FP8_BLK) + kb];
                let mut dg = 0.0_f32;
                let mut du = 0.0_f32;
                for c in 0..FP8_BLK {
                    let k = kb * FP8_BLK + c;
                    dg += fp8_to_f32(wg0[row_n * HIDDEN + k]) * x0[k];
                    du += fp8_to_f32(wu0[row_n * HIDDEN + k]) * x0[k];
                }
                ag += dg * scg;
                au += du * scu;
            }
            let want = bf(bf(silu(bf(ag))) * bf(au));
            let got = bf16_to_f32(imv[row_n]);
            let d = (got - want).abs();
            if d > cpu_diff {
                cpu_diff = d;
                worst_row = row_n;
                worst_got = got;
                worst_want = want;
            }
        }
        assert!(
            cpu_diff <= 0.1,
            "FP8 MoE up_swiglu MV vs CPU diff {cpu_diff} at row {worst_row}: got={worst_got} want={worst_want} (e0={e0})"
        );

        // Verify prefill cooperative MM `inter_mm` matches decode MV `inter_mv` for every pair.
        let imv_all =
            core::slice::from_raw_parts(inter_mv.ptr.cast::<u16>(), ROWS * TOPK * MOE_INTER);
        let imm_all =
            core::slice::from_raw_parts(inter_mm.ptr.cast::<u16>(), ROWS * TOPK * MOE_INTER);
        let mut inter_max = 0.0_f32;
        let mut inter_diff = 0.0_f32;
        for r in 0..ROWS {
            for k in 0..TOPK {
                let mv_base = (r * TOPK + k) * MOE_INTER;
                let mm_base = (tok_pairs_v[r * TOPK + k] as usize) * MOE_INTER;
                for d in 0..MOE_INTER {
                    let a = bf16_to_f32(imv_all[mv_base + d]);
                    let b = bf16_to_f32(imm_all[mm_base + d]);
                    inter_max = inter_max.max(a.abs()).max(b.abs());
                    inter_diff = inter_diff.max((a - b).abs());
                }
            }
        }
        assert!(
            inter_max > 1.0 && inter_diff <= 0.025 * inter_max,
            "FP8 MoE inter MV vs MM diff {inter_diff} (max_abs={inter_max})"
        );

        // Verify decode MV final 4-stream `h` matches cooperative prefill MM final 4-stream `h`.
        let hmv_s = core::slice::from_raw_parts(h_mv.ptr.cast::<f32>(), ROWS * HC_HIDDEN);
        let hmm_s = core::slice::from_raw_parts(h_mm.ptr.cast::<f32>(), ROWS * HC_HIDDEN);
        let mut h_max = 0.0_f32;
        let mut mv_mm_diff = 0.0_f32;
        let mut worst_mv = 0.0_f32;
        let mut worst_mm = 0.0_f32;
        for (&a, &b) in hmv_s.iter().zip(hmm_s) {
            h_max = h_max.max(a.abs()).max(b.abs());
            let d = (a - b).abs();
            if d > mv_mm_diff {
                mv_mm_diff = d;
                worst_mv = a;
                worst_mm = b;
            }
        }
        assert!(
            h_max > 1.0 && mv_mm_diff <= 0.025 * h_max,
            "FP8 MoE MV vs MM max diff {mv_mm_diff} (mv={worst_mv}, mm={worst_mm}, max_abs={h_max})"
        );

        for mut b in exp_bufs {
            gpu_free(&raw mut b);
        }
        for mut b in [
            rlog,
            rids,
            rwts,
            addrs_buf,
            x,
            shared_out,
            shared_gate,
            inj,
            h_mv,
            h_mm,
            inter_mv,
            ptok_b,
            pw_b,
            tiles_b,
            tpairs_b,
            inter_mm,
            pair_out,
        ] {
            gpu_free(&raw mut b);
        }
        env.close();
    }
}

/// The eight magnitudes encoded by an E2M1 nibble, in code order.
const FP4_LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Independent scalar reference. Compare against midpoints and resolve ties by code parity.
fn nvfp4_reference(input: &[f32], scale: f32) -> Vec<f32> {
    let mut result = Vec::with_capacity(input.len());
    for block in input.as_chunks::<16>().0 {
        let max = block.iter().copied().map(f32::abs).fold(0.0, f32::max);
        let per_block = fp8_to_f32(f32_to_fp8((max / (6.0 * scale)).clamp(1.0 / 512.0, 448.0)));
        for &v in block {
            let normalized = v.abs() * (scale * per_block).recip();
            let index = FP4_LEVELS
                .windows(2)
                .enumerate()
                .position(|(i, pair)| {
                    let mid = (pair[0] + pair[1]) * 0.5;
                    normalized < mid || (normalized == mid && i.is_multiple_of(2))
                })
                .unwrap_or(7);
            result.push((FP4_LEVELS[index] * per_block).copysign(v));
        }
    }
    result
}

/// Checks all E2M1 ties, zero groups, saturation and very small block scales.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_qwen4_nvfp4_activation() {
    // SAFETY: Both buffers span one full dispatch and remain live until synchronization.
    unsafe {
        let env = GpuEnv::open();
        let gate = env.alloc(HIDDEN * size_of::<f32>());
        let down = env.alloc(HIDDEN * size_of::<u16>());
        let mut rng = Rng::new(SEED);
        let mut input: Vec<f32> = (0..HIDDEN).map(|_| bf(rng.next_f32() * 4.0)).collect();
        input[..16].copy_from_slice(&[
            6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -6.0, -0.25, -0.75, -1.25, -1.75, -2.5,
            -3.5, -5.0,
        ]);
        input[16..32].fill(0.0);
        input[32..48].fill(1.0 / 512.0);
        input[48..64].fill(8192.0);
        for scale in [1.0, 0.0015811012, 17.904762] {
            core::slice::from_raw_parts_mut(gate.ptr.cast::<f32>(), HIDDEN).copy_from_slice(&input);
            for (i, &v) in input.iter().enumerate() {
                *down.ptr.cast::<u16>().add(i) = f32_to_bf16(v);
            }
            let mut cmd = env.begin();
            for (kernel, buf) in [
                (c"q4_nvfp4_quant_gate_up", &gate),
                (c"q4_nvfp4_quant_down", &down),
            ] {
                gpu_select_kernel(&raw mut cmd, env.kernel(kernel));
                gpu_bind_buffer(&raw mut cmd, 0, buf, 0);
                bind_val(&raw mut cmd, 1, &scale);
                gpu_run_kernel(&raw mut cmd, (HIDDEN / 1024) as u32, 1, 1, 256, 1, 1);
            }
            gpu_commit(&raw mut cmd);
            gpu_sync(env.gpu);
            for (i, want) in nvfp4_reference(&input, scale).into_iter().enumerate() {
                assert_eq!(
                    *gate.ptr.cast::<f32>().add(i),
                    want,
                    "gate {i}, scale {scale}"
                );
                assert_eq!(
                    bf16_to_f32(*down.ptr.cast::<u16>().add(i)),
                    want,
                    "down {i}, scale {scale}"
                );
            }
        }
        for mut b in [gate, down] {
            gpu_free(&raw mut b);
        }
        env.close();
    }
}

/// Compares a packed expert's products with scalar unpacking in double precision.
fn assert_projection(name: &str, reference: &[f32], actual: &[f32]) {
    assert_eq!(reference.len(), actual.len());
    let mut energy = 0.0f64;
    let mut noise = 0.0f64;
    let mut peak = 0.0f32;
    for (&expected, &got) in reference.iter().zip(actual) {
        assert!(expected.is_finite() && got.is_finite());
        energy += f64::from(expected).powi(2);
        noise += f64::from(expected - got).powi(2);
        peak = peak.max((expected - got).abs());
    }
    let snr = 10.0 * (energy / noise).log10();
    println!("{name}: {snr:.2} dB, max absolute error {peak}");
    // Permit only small changes in rounding order between GPU generations.
    const MIN_SNR_DB: f64 = 50.0;
    assert!(energy > 0.0 && snr >= MIN_SNR_DB, "{name}: {snr:.2} dB");
}

/// Synthetic inputs isolate each W4A4 projection and the full-precision draft projections.
/// Select one expert with unit weight to expose the down projection before residual addition.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_qwen4_nvfp4_and_bf16_draft_experts() {
    // SAFETY: Allocations cover the full expert, all eight routing slots, and every output.
    // Commit the resident buffers before GPU use and release them only after synchronization.
    unsafe {
        let env = GpuEnv::open();
        let mut rng = Rng::new(SEED);
        let mut addrs = env.alloc(size_of::<ExpertAddr>());
        let ids = env.alloc(TOPK * size_of::<u32>());
        let route = env.alloc(TOPK * size_of::<f32>());
        core::slice::from_raw_parts_mut(ids.ptr.cast::<u32>(), TOPK).fill(0);
        core::slice::from_raw_parts_mut(route.ptr.cast::<f32>(), TOPK).fill(0.0);
        *route.ptr.cast::<f32>() = 1.0;
        let tile = env.alloc(size_of::<MoeTile>());
        *tile.ptr.cast::<MoeTile>() = MoeTile {
            expert: 0,
            start: 0,
            count: 1,
            pad: 0,
        };
        let x = env.alloc(HIDDEN * size_of::<f32>());
        let mid = env.alloc(TOPK * MOE_INTER * size_of::<u16>());
        let prefill_mid = env.alloc(MOE_INTER * size_of::<u16>());
        let inputs = env.alloc(TOPK * MOE_INTER * size_of::<u16>());
        let result = env.alloc(HIDDEN * size_of::<f32>());
        let prefill_result = env.alloc(HIDDEN * size_of::<f32>());
        let input = nvfp4_reference(
            &(0..HIDDEN)
                .map(|_| bf(rng.next_f32() * 2.0))
                .collect::<Vec<_>>(),
            1.0,
        );
        let activations = nvfp4_reference(
            &(0..MOE_INTER)
                .map(|_| bf(rng.next_f32() * 4.0))
                .collect::<Vec<_>>(),
            1.0,
        );
        core::slice::from_raw_parts_mut(x.ptr.cast::<f32>(), HIDDEN).copy_from_slice(&input);
        for i in 0..TOPK * MOE_INTER {
            *inputs.ptr.cast::<u16>().add(i) = f32_to_bf16(activations[i % MOE_INTER]);
        }
        let mvp = MoeMvParam {
            rows: 1,
            has_shared: 0,
            has_inject: 0,
        };
        // Deliberately use the checkpoint's weaker eight-byte alignment.
        let offset = 8;
        for packed in [true, false] {
            let mut weights = Vec::new();
            let mut projections = Vec::new();
            let mut pointers = Vec::new();
            let factor = if packed {
                [0.015625, 0.03125, 0.0078125, 0.0]
            } else {
                [1.0; 4]
            };
            for (i, n) in [MOE_INTER, MOE_INTER, HIDDEN].into_iter().enumerate() {
                let inp = if i == 2 { &activations } else { &input };
                let k = inp.len();
                let count = n * k;
                let w = env.alloc(offset + if packed { count / 2 } else { count * 2 });
                let s = env.alloc(count / 16);
                let scales = core::slice::from_raw_parts_mut(s.ptr, count / 16);
                for sc in scales.iter_mut() {
                    *sc = 1 + rng.next_fp8() % 64;
                }
                let mut product = vec![0.0f32; n];
                for (row, out) in product.iter_mut().enumerate() {
                    let mut sum = 0.0f64;
                    for (j, &v) in inp.iter().enumerate() {
                        let index = row * k + j;
                        let value = if packed {
                            let byte = w.ptr.add(offset + index / 2);
                            if index.is_multiple_of(2) {
                                *byte = rng.next_fp8();
                            }
                            let nib = (*byte >> ((index % 2) * 4)) & 15;
                            let mag = FP4_LEVELS[(nib & 7) as usize];
                            (if nib < 8 { mag } else { -mag }) * fp8_to_f32(scales[index / 16])
                        } else {
                            let bits = f32_to_bf16(rng.next_f32() * 0.05);
                            *w.ptr.add(offset).cast::<u16>().add(index) = bits;
                            bf16_to_f32(bits)
                        };
                        sum += f64::from(value) * f64::from(v);
                    }
                    *out = bf((sum * f64::from(factor[i])) as f32);
                }
                projections.push(product);
                pointers.push((w.address + offset as u64, s.address));
                weights.extend([w, s]);
            }
            *addrs.ptr.cast::<ExpertAddr>() = ExpertAddr {
                w_gate: pointers[0].0,
                s_gate: pointers[0].1,
                w_up: pointers[1].0,
                s_up: pointers[1].1,
                w_down: pointers[2].0,
                s_down: pointers[2].1,
                factor,
            };
            let mut cmd = env.begin();
            let mut select = |kernel: &CStr, bu: &[&Buf]| {
                gpu_select_kernel(&raw mut cmd, env.kernel(kernel));
                for (index, &buf) in bu.iter().enumerate() {
                    gpu_bind_buffer(&raw mut cmd, index as i32, buf, 0);
                }
                &raw mut cmd
            };
            let c = select(
                if packed {
                    c"q4_moe_nvfp4_up_swiglu_mv"
                } else {
                    c"q4_moe_bf16_up_swiglu_mv"
                },
                &[&addrs, &x, &ids, &mid],
            );
            bind_val(c, 4, &mvp);
            gpu_run_kernel(c, (MOE_INTER / 32) as u32, TOPK as u32, 1, 256, 1, 1);
            let c = select(
                if packed {
                    c"q4_moe_nvfp4_down_reduce_mv"
                } else {
                    c"q4_moe_bf16_down_reduce_mv"
                },
                &[&addrs, &inputs, &ids, &route, &x, &x, &x, &result],
            );
            bind_val(c, 8, &mvp);
            gpu_run_kernel(c, (HIDDEN / 16) as u32, 1, 1, 128, 1, 1);
            if packed {
                let c = select(
                    c"q4_moe_nvfp4_up_swiglu_mm",
                    &[&addrs, &x, &ids, &tile, &prefill_mid],
                );
                bind_val(
                    c,
                    5,
                    &MoeMmParam {
                        ntiles: 1,
                        n: MOE_INTER as u32,
                        k: HIDDEN as u32,
                    },
                );
                gpu_run_kernel(c, (MOE_INTER / 64) as u32, 1, 1, 128, 1, 1);
                let c = select(
                    c"q4_moe_nvfp4_down_mm",
                    &[&addrs, &inputs, &route, &tile, &prefill_result],
                );
                bind_val(
                    c,
                    5,
                    &MoeMmParam {
                        ntiles: 1,
                        n: HIDDEN as u32,
                        k: MOE_INTER as u32,
                    },
                );
                gpu_run_kernel(c, (HIDDEN / 64) as u32, 1, 1, 128, 1, 1);
            }
            gpu_commit(&raw mut cmd);
            gpu_sync(env.gpu);
            let expected: Vec<f32> = projections[0]
                .iter()
                .zip(&projections[1])
                .map(|(&g, &u)| bf(bf(silu(g)) * u))
                .collect();
            let read_mid = |buf: &Buf| {
                core::slice::from_raw_parts(buf.ptr.cast::<u16>(), MOE_INTER)
                    .iter()
                    .copied()
                    .map(bf16_to_f32)
                    .collect::<Vec<_>>()
            };
            let read_out =
                |buf: &Buf| core::slice::from_raw_parts(buf.ptr.cast::<f32>(), HIDDEN).to_vec();
            let label = if packed { "NVFP4" } else { "BF16 draft" };
            assert_projection(&format!("{label} up MV"), &expected, &read_mid(&mid));
            assert_projection(
                &format!("{label} down MV"),
                &projections[2],
                &read_out(&result),
            );
            if packed {
                assert_projection("NVFP4 up MM", &expected, &read_mid(&prefill_mid));
                assert_projection("NVFP4 down MM", &projections[2], &read_out(&prefill_result));
            }
            for mut b in weights {
                gpu_free(&raw mut b);
            }
        }
        gpu_free(&raw mut addrs);
        for mut b in [
            ids,
            route,
            tile,
            x,
            mid,
            prefill_mid,
            inputs,
            result,
            prefill_result,
        ] {
            gpu_free(&raw mut b);
        }
        env.close();
    }
}
