//! Metal GPU integration tests for Nemotron-H and Nemotron-3.5-Transcribe kernels.

use core::ffi::{CStr, c_int, c_void};
use core::ptr;
use eremite_core::engine::kv_pages::{
    KvPageTable, kv_page_backend_gpu, kv_page_layout_init, kv_page_table_fork, kv_page_table_free,
    kv_page_table_init, kv_page_table_prepare_write,
};
use eremite_core::engine::state_growth::StateGrowthPolicy;
use eremite_core::gpu::{
    Buf, Gpu, gpu_alloc, gpu_begin, gpu_begin_concurrent, gpu_bind_buffer, gpu_commit,
    gpu_commit_residency, gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_new, gpu_parallel_begin,
    gpu_parallel_end, gpu_return_freed_memory, gpu_run_kernel, gpu_select_kernel, gpu_set_resident,
    gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{
    MemoryAccount, MemoryKind, MemorySlot, memory_account_init, memory_free, memory_new,
    memory_slot_init, memory_slot_remove,
};
use eremite_core::model::nemotron::{
    NEMO_HEAD_DIM, NEMO_HEADS, NEMO_KV_DIM, NEMO_KV_HEADS, NEMO_KV_PAGE_TOKENS,
    NEMO_KV_SLICES_PER_LAYER, NEMO_MAMBA_BC, NEMO_MAMBA_CONV_DIM, NEMO_MAMBA_CONV_HIST,
    NEMO_MAMBA_GROUPS, NEMO_MAMBA_HEAD_DIM, NEMO_MAMBA_HEADS, NEMO_MAMBA_IN_DIM, NEMO_MAMBA_INNER,
    NEMO_MAMBA_STATE, NEMO_NVFP4_BLOCK, NEMO_Q_DIM, NemoMoeTile, nemotron_group_expert_tiles,
};

/// RMSNorm variance epsilon matching `nemotron.metal`.
const RMS_EPS: f32 = 1e-5;
/// FP8 dequantization exponent correction factor (2^8).
const FP8_UNDO: f32 = 256.0;
/// Multiplicative scale applied after top-6 sigmoid routing.
const ROUTE_SCALE: f32 = 2.5;
/// Denominator guard for normalized routing weights.
const ROUTE_EPS: f64 = 1e-20;
/// Bit shift between FP32 and BF16 representations.
const BF16_SHIFT: u32 = 16;
/// Half-ULP bias for round-to-nearest ties-to-even BF16 rounding.
const BF16_HALF: u32 = 0x7FFF;
/// High-half mask preserving BF16 bits in an FP32 word.
const BF16_MASK: u32 = 0xFFFF_0000;
/// Activation code for identity output.
const ACT_NONE: u32 = 0;
/// Activation code for squared ReLU.
const ACT_RELU2: u32 = 1;
/// Sentinel KV position skipping a batched row write.
const KV_SKIP_POS: u32 = 0xFFFF_FFFF;
/// Threads per threadgroup for row-wise embed, norm, and final argmax kernels.
const ROW_THREADS: u32 = 256;
/// Threads per threadgroup for FP8 matrix-vector and stage-1 argmax kernels.
const FP8_MV_THREADS: u32 = 256;
/// Threads per threadgroup for NVFP4 matrix-vector kernels.
const NV_MV_THREADS: u32 = 128;
/// Threads per threadgroup for tiled matrix-matrix kernels.
const MM_THREADS: u32 = 128;
/// Threads per threadgroup for Mamba-2 convolution kernels.
const CONV_THREADS: u32 = 256;
/// Threads per threadgroup for Mamba-2 SSM kernels.
const SSM_THREADS: u32 = 128;
/// Threads per threadgroup for QKV store kernels.
const QKV_THREADS: u32 = 128;
/// Threads per threadgroup for causal prefill attention kernels.
const PREFILL_THREADS: u32 = 128;
/// Threads per threadgroup for FlashDecoding partition kernels.
const DECODE_PART_THREADS: u32 = 512;
/// Threads per threadgroup for FlashDecoding combine kernels.
const DECODE_COMBINE_THREADS: u32 = 32;
/// Threads per threadgroup for MoE routing and GPU grouping kernels.
const ROUTE_THREADS: u32 = 128;
/// Threads per threadgroup for MoE matrix-vector kernels.
const MOE_MV_THREADS: u32 = 256;
/// Threads per threadgroup for MoE combine-and-add kernels.
const MOE_COMBINE_THREADS: u32 = 64;
/// Threads per threadgroup for BF16 input packing kernels.
const PACK_THREADS: u32 = 64;
/// Double row tile height for dense matrix-matrix kernels.
const TILE_M2: u32 = 128;
/// Column tile width for dense matrix-matrix kernels.
const TILE_N: u32 = 64;
/// Maximum batch row count routed to matrix-vector kernels.
const MOE_MV_MAX_M: u32 = 8;
/// Maximum pair count in one grouped MoE tile.
const MOE_MM_TILE: c_int = 64;
/// Non-16-byte-aligned byte offset verifying unaligned weight buffer views.
const OFF8: usize = 8;
/// Maximum absolute error allowed for FP32 norms and routing weights.
const TOL_F32: f32 = 1e-4;
/// Maximum absolute error allowed for BF16 MTP concatenation outputs.
const TOL_BF16: f32 = 3e-2;
/// Maximum relative error allowed for quantized BF16 linear and MoE outputs.
const TOL_REL_BF16: f32 = 2e-2;
/// Maximum absolute error allowed for NoPE grouped-query attention.
const TOL_ATTN: f32 = 2e-2;
/// Maximum absolute error allowed for Mamba-2 recurrence and gated norm.
const TOL_SSM: f32 = 1e-2;

/// Lookup table mapping 3-bit E2M1 magnitude nibbles to FP32 values.
const E2M1_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Parameter block for `nemo_embed` and `nemo_rmsnorm`.
#[repr(C)]
#[allow(dead_code)]
struct NormParam {
    /// Row width in elements.
    dim: u32,
    /// Non-zero to round outputs to BF16.
    round: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameter block for `nemo_fp8_mv` and `nemo_fp8_mm`.
#[repr(C)]
#[allow(dead_code)]
struct Fp8LinParam {
    /// Active input rows.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner contraction width.
    k: u32,
    /// Activation selector (`ACT_NONE` or `ACT_RELU2`).
    act: u32,
    /// Non-zero to add a residual matrix.
    has_res: u32,
    /// Non-zero to round outputs to BF16.
    round: u32,
    /// Per-tensor weight scale multiplied by 256.
    scale: f32,
}

/// Parameter block for `nemo_nvfp4_mv` and `nemo_nvfp4_mm`.
#[repr(C)]
#[allow(dead_code)]
struct Nvfp4LinParam {
    /// Active input rows.
    m: u32,
    /// Output width in columns.
    n: u32,
    /// Inner contraction width.
    k: u32,
    /// Activation selector (`ACT_NONE` or `ACT_RELU2`).
    act: u32,
    /// Non-zero to add a residual matrix.
    has_res: u32,
    /// Non-zero to round outputs to BF16.
    round: u32,
    /// Per-tensor second-level NVFP4 scale.
    scale2: f32,
}

/// Parameter block for Mamba-2 convolution, SSM, and gated RMSNorm kernels.
#[repr(C)]
#[allow(dead_code)]
struct MambaParam {
    /// Active token rows or batched states.
    rows: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Device addresses of one sequence state's Mamba-2 convolution and SSM buffers.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MambaTarget {
    /// GPU virtual address of the convolution history buffer.
    conv: u64,
    /// GPU virtual address of the SSM recurrent state buffer.
    ssm: u64,
}

/// Device addresses and position of one sequence state's KV cache slices or page table.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct KvTarget {
    /// GPU address of head-0 key buffer (or page-address table when paged).
    k0: u64,
    /// GPU address of head-1 key buffer.
    k1: u64,
    /// GPU address of head-0 value buffer.
    v0: u64,
    /// GPU address of head-1 value buffer.
    v1: u64,
    /// Target token position, or `KV_SKIP_POS` to skip writing.
    pos: u32,
    /// Explicit alignment padding word.
    pad: u32,
}

/// Parameter block for `nemo_qkv_store` and `nemo_kv_store`.
#[repr(C)]
#[allow(dead_code)]
struct QkvParam {
    /// Active input rows.
    rows: u32,
    /// Stride in rows between packed query heads.
    q_stride: u32,
    /// Starting token position for single-state runs.
    pos0: u32,
    /// Non-zero for multi-state batched dispatch using `KvTarget`.
    batched: u32,
    /// Base byte offset of this layer's 4 KV slices inside a page.
    kv_base_off: u64,
    /// Byte size of one head slice inside a page.
    slice_bytes: u32,
    /// Log2 of tokens per page (`0` selects flat KV buffers).
    page_shift: u32,
}

/// Parameter block for `nemo_attend_prefill`.
#[repr(C)]
#[allow(dead_code)]
struct AttnPrefillParam {
    /// Active query rows.
    rows: u32,
    /// Padded row stride between query heads.
    q_stride: u32,
    /// Position of query row 0.
    pos0: u32,
    /// Total KV cache position capacity.
    kv_cap: u32,
    /// Base byte offset of this layer's 4 KV slices inside a page.
    kv_base_off: u64,
    /// Byte size of one head slice inside a page.
    slice_bytes: u32,
    /// Log2 of tokens per page (`0` selects flat KV buffers).
    page_shift: u32,
}

/// Parameter block for `nemo_attend_part` and `nemo_attend_combine`.
#[repr(C)]
#[allow(dead_code)]
struct AttnDecodeParam {
    /// Active decode rows.
    rows: u32,
    /// Row stride between query heads.
    q_stride: u32,
    /// Token position for single-state decode.
    pos0: u32,
    /// Active FlashDecoding partition count.
    nparts: u32,
    /// Stride in partitions allocated per head.
    part_stride: u32,
    /// Non-zero for batched multi-state decode.
    batched: u32,
    /// Base byte offset of this layer's 4 KV slices inside a page.
    kv_base_off: u64,
    /// Byte size of one head slice inside a page.
    slice_bytes: u32,
    /// Log2 of tokens per page (`0` selects flat KV buffers).
    page_shift: u32,
}

/// Parameter block for `nemo_route_topk`.
#[repr(C)]
#[allow(dead_code)]
struct RouteParam {
    /// Active token rows.
    rows: u32,
    /// Total routed expert count.
    experts: u32,
    /// Number of selected experts per row.
    topk: u32,
    /// Scaling factor applied to normalized top-k weights.
    scale: f32,
}

/// Device addresses for one NVFP4 routed expert's packed weights and block scales.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ExpertRef {
    /// GPU address of up-projection packed nibbles.
    w_up: u64,
    /// GPU address of up-projection E4M3 block scales.
    s_up: u64,
    /// GPU address of down-projection packed nibbles.
    w_down: u64,
    /// GPU address of down-projection E4M3 block scales.
    s_down: u64,
}

/// Parameter block for routed MoE up and down kernels.
#[repr(C)]
#[allow(dead_code)]
struct MoeParam {
    /// Output width in columns.
    n: u32,
    /// Inner contraction width.
    k: u32,
    /// Total active token-expert pairs.
    npairs: u32,
    /// Total grouped expert work tiles.
    ntiles: u32,
}

/// Parameter block for `nemo_moe_combine_add`.
#[repr(C)]
#[allow(dead_code)]
struct MoeCombineParam {
    /// Active token rows.
    rows: u32,
    /// Model hidden width.
    dim: u32,
    /// Number of routed experts per row.
    topk: u32,
}

/// Parameter block for `nemo_mtp_eh_cat`.
#[repr(C)]
#[allow(dead_code)]
struct MtpEhParam {
    /// Active token rows.
    rows: u32,
    /// Hidden width of each concatenated branch.
    dim: u32,
    /// Non-zero to source row 0's hidden vector from `h0` and shift remaining rows.
    use_h0: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Device addresses and scales for one FP8 routed MTP expert.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Fp8ExpertRef {
    /// GPU address of FP8 up-projection weights.
    w_up: u64,
    /// GPU address of FP8 down-projection weights.
    w_down: u64,
    /// Per-tensor up-projection scale multiplied by 256.
    s_up: f32,
    /// Per-tensor down-projection scale multiplied by 256.
    s_down: f32,
}

/// Winning logit value and vocabulary index emitted by stage-1 unembed argmax.
#[repr(C)]
#[allow(dead_code)]
struct ArgmaxPair {
    /// Maximum logit seen by the threadgroup.
    val: f32,
    /// Lowest vocabulary index achieving `val`.
    idx: i32,
}

/// Parameter block for `nemo_unembed_argmax_part`.
#[repr(C)]
#[allow(dead_code)]
struct UnembedParam {
    /// Vocabulary row count.
    vocab: u32,
    /// Hidden width.
    k: u32,
}

/// Resident Metal GPU buffer released automatically on drop.
struct OwnedBuf {
    /// Underlying Metal buffer descriptor.
    raw: Buf,
}

impl OwnedBuf {
    /// Allocates a resident buffer of `bytes` bytes on `gpu` inside `work`.
    fn make(gpu: *mut Gpu, work: *mut MemorySlot, bytes: usize) -> Self {
        // SAFETY: `gpu` and `work` outlive all `OwnedBuf` instances inside the test.
        let raw = unsafe {
            let b = gpu_alloc(gpu, work, bytes);
            gpu_set_resident(&raw const b, 1);
            gpu_commit_residency(gpu);
            b
        };
        Self { raw }
    }

    /// Returns a pointer to the raw `Buf` descriptor.
    fn as_ptr(&self) -> *const Buf {
        &raw const self.raw
    }

    /// Returns the 64-bit GPU virtual address of byte 0 of this buffer view.
    fn gpu_addr(&self) -> u64 {
        self.raw.address + u64::from(self.raw.off)
    }

    /// Zero-fills the entire mapped buffer region.
    fn zero(&mut self) {
        // SAFETY: Exclusive borrow of valid mapped unified-memory buffer.
        unsafe { ptr::write_bytes(self.raw.ptr, 0, self.raw.size) };
    }

    /// Returns a shared typed slice of `len` items starting at byte offset 0.
    fn as_slice<T>(&self, len: usize) -> &[T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Page-aligned unified memory sized for at least `len` values of `T`.
        unsafe { core::slice::from_raw_parts(self.raw.ptr.cast::<T>(), len) }
    }

    /// Returns a mutable typed slice of `len` items starting at byte offset 0.
    fn as_mut_slice<T>(&mut self, len: usize) -> &mut [T] {
        assert!(len * core::mem::size_of::<T>() <= self.raw.size);
        // SAFETY: Exclusive borrow of page-aligned unified memory sized for `len` values of `T`.
        unsafe { core::slice::from_raw_parts_mut(self.raw.ptr.cast::<T>(), len) }
    }

    /// Returns a shared byte slice starting at byte offset `off` with length `len`.
    fn byte_slice(&self, off: usize, len: usize) -> &[u8] {
        assert!(off + len <= self.raw.size);
        // SAFETY: Range stays within the mapped unified-memory allocation.
        unsafe { core::slice::from_raw_parts(self.raw.ptr.add(off), len) }
    }

    /// Returns a mutable byte slice starting at byte offset `off` with length `len`.
    fn byte_slice_mut(&mut self, off: usize, len: usize) -> &mut [u8] {
        assert!(off + len <= self.raw.size);
        // SAFETY: Exclusive borrow of byte range within the mapped allocation.
        unsafe { core::slice::from_raw_parts_mut(self.raw.ptr.add(off), len) }
    }
}

impl Drop for OwnedBuf {
    /// Releases the Metal GPU buffer once while its `MemorySlot` is live.
    fn drop(&mut self) {
        if self.raw.is_valid() {
            // SAFETY: Releases the allocation once while its `MemorySlot` is still live.
            unsafe { gpu_free(&raw mut self.raw) };
        }
    }
}

/// Shared GPU handle, accounting slot, deterministic xorshift64* PRNG, and failure count.
struct TestCtx {
    /// Live Metal GPU handle.
    gpu: *mut Gpu,
    /// Live memory accounting slot.
    work: *mut MemorySlot,
    /// Deterministic xorshift64* state.
    rng_state: u64,
    /// Count of failed assertions.
    failures: usize,
}

impl TestCtx {
    /// Allocates a resident GPU buffer of `bytes` bytes.
    fn make_buf(&self, bytes: usize) -> OwnedBuf {
        OwnedBuf::make(self.gpu, self.work, bytes)
    }

    /// Looks up a compiled Metal kernel by NUL-terminated name.
    fn kernel(&self, name: &CStr) -> c_int {
        // SAFETY: `self.gpu` is live and `name` is NUL-terminated.
        unsafe { gpu_find_kernel(self.gpu, name.as_ptr()) }
    }

    /// Returns the next deterministic 32-bit unsigned integer from xorshift64*.
    fn randu(&mut self) -> u32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        (x.wrapping_mul(2_685_821_657_736_338_717) >> 32) as u32
    }

    /// Returns a uniform pseudo-random float in `[-1, 1)`.
    fn randf(&mut self) -> f32 {
        ((self.randu() & 0xFFFF) as f32 / 32_768.0) - 1.0
    }

    /// Returns a random non-NaN E4M3FN byte (positive and at least `0x10` when `pos_only`).
    fn rand_e4m3(&mut self, pos_only: bool) -> u8 {
        let mask = if pos_only { 0x7F } else { 0xFF };
        loop {
            let c = (self.randu() & mask) as u8;
            if (c & 0x7F) != 0x7F && (!pos_only || (c & 0x7F) >= 0x10) {
                return c;
            }
        }
    }

    /// Prints and records a single check result.
    fn check(&mut self, ok: bool, what: &str) {
        println!("{}: {what}", if ok { "ok" } else { "FAIL" });
        if !ok {
            self.failures += 1;
        }
    }
}

/// Converts `v` to a raw BF16 bit pattern using round-to-nearest ties-to-even.
fn f32_to_bf16(v: f32) -> u16 {
    let mut u = v.to_bits();
    u = u
        .wrapping_add(BF16_HALF)
        .wrapping_add((u >> BF16_SHIFT) & 1)
        & BF16_MASK;
    (u >> BF16_SHIFT) as u16
}

/// Decodes a raw BF16 bit pattern to FP32.
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << BF16_SHIFT)
}

/// Rounds `v` to the nearest BF16 value represented as FP32.
fn round_bf(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(v))
}

/// Decodes one FP8 E4M3FN byte to FP32.
fn e4m3_to_f32(code: u8) -> f32 {
    let sign = (code >> 7) & 1;
    let exp = (code >> 3) & 15;
    let mant = code & 7;
    let val = if exp == 0 {
        f32::from(mant) * 2.0_f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        return f32::NAN;
    } else {
        (1.0 + f32::from(mant) / 8.0) * 2.0_f32.powi(i32::from(exp) - 7)
    };
    if sign != 0 { -val } else { val }
}

/// Decodes one NVFP4 E2M1 nibble (`0..16`) to FP32.
fn e2m1_to_f32(nib: u8) -> f32 {
    let v = E2M1_LUT[(nib & 7) as usize];
    if (nib & 8) != 0 { -v } else { v }
}

/// Returns the maximum absolute difference across two slices, or infinity on non-finite values.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut mx = 0.0_f32;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        if !av.is_finite() || !bv.is_finite() {
            return f32::INFINITY;
        }
        let d = (av - bv).abs();
        if d > mx {
            mx = d;
        }
    }
    mx
}

/// Returns the maximum relative difference scaled by `max(1, |b[i]|)`.
fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut mx = 0.0_f32;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        if !av.is_finite() || !bv.is_finite() {
            return f32::INFINITY;
        }
        let d = (av - bv).abs() / bv.abs().max(1.0);
        if d > mx {
            mx = d;
        }
    }
    mx
}

/// Computes the SiLU activation in FP32.
fn siluf(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Computes numerically clamped softplus in FP32.
fn softplusf(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Computes squared ReLU in FP32.
fn relu2f(x: f32) -> f32 {
    if x > 0.0 { x * x } else { 0.0 }
}

/// Tests `nemo_embed` (including negative media skip) and `nemo_rmsnorm`.
fn test_embed_and_norm(ctx: &mut TestCtx) {
    const VOCAB: usize = 16;
    const DIM: usize = 256;
    const ROWS: usize = 5;
    let mut table = ctx.make_buf(VOCAB * DIM * core::mem::size_of::<u16>());
    let mut ids = ctx.make_buf(ROWS * core::mem::size_of::<i32>());
    let mut cur = ctx.make_buf(ROWS * DIM * core::mem::size_of::<f32>());
    let mut nw = ctx.make_buf(DIM * core::mem::size_of::<f32>());
    let out = ctx.make_buf(ROWS * DIM * core::mem::size_of::<f32>());

    for v in table.as_mut_slice::<u16>(VOCAB * DIM) {
        *v = f32_to_bf16(ctx.randf());
    }
    let id_vals: [i32; ROWS] = [3, -7, 12, -1, 0];
    ids.as_mut_slice::<i32>(ROWS).copy_from_slice(&id_vals);
    cur.as_mut_slice::<f32>(ROWS * DIM).fill(42.5);
    for v in nw.as_mut_slice::<f32>(DIM) {
        *v = 0.8 + 0.4 * ctx.randf();
    }

    let tp = table.as_slice::<u16>(VOCAB * DIM);
    let mut ref_emb = vec![0.0_f32; ROWS * DIM];
    for (r, &id) in id_vals.iter().enumerate() {
        let row = &mut ref_emb[r * DIM..(r + 1) * DIM];
        if id < 0 {
            row.fill(42.5);
        } else {
            let src = &tp[id as usize * DIM..(id as usize + 1) * DIM];
            for (dst, &sv) in row.iter_mut().zip(src.iter()) {
                *dst = bf16_to_f32(sv);
            }
        }
    }

    let p = NormParam {
        dim: DIM as u32,
        round: 1,
        eps: RMS_EPS,
    };
    let k_emb = ctx.kernel(c"nemo_embed");
    let k_norm = ctx.kernel(c"nemo_rmsnorm");
    // SAFETY: Bound buffers match kernel parameter dimensions and outlive `gpu_sync`.
    unsafe {
        let mut cmd = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cmd, k_emb);
        gpu_bind_buffer(&raw mut cmd, 0, table.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, ids.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, cur.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const p).cast::<c_void>(),
            core::mem::size_of_val(&p),
        );
        gpu_run_kernel(&raw mut cmd, ROWS as u32, 1, 1, ROW_THREADS, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_norm);
        gpu_bind_buffer(&raw mut cmd, 0, cur.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, nw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, out.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const p).cast::<c_void>(),
            core::mem::size_of_val(&p),
        );
        gpu_run_kernel(&raw mut cmd, ROWS as u32, 1, 1, ROW_THREADS, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(ctx.gpu);
    }

    ctx.check(
        max_abs_diff(cur.as_slice::<f32>(ROWS * DIM), &ref_emb) == 0.0,
        "nemo_embed skips negative media rows and matches CPU",
    );

    let wp = nw.as_slice::<f32>(DIM);
    let mut ref_norm = vec![0.0_f32; ROWS * DIM];
    for r in 0..ROWS {
        let row = &ref_emb[r * DIM..(r + 1) * DIM];
        let sq = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>();
        let inv = 1.0 / ((sq / DIM as f64) as f32 + RMS_EPS).sqrt();
        let out_row = &mut ref_norm[r * DIM..(r + 1) * DIM];
        for d in 0..DIM {
            out_row[d] = round_bf(wp[d] * (row[d] * inv));
        }
    }
    let diff = max_abs_diff(out.as_slice::<f32>(ROWS * DIM), &ref_norm);
    ctx.check(
        diff <= TOL_F32,
        &format!("nemo_rmsnorm matches CPU (max={diff:.2e})"),
    );
}

/// Tests `nemo_fp8_mv` (`m=1,2,4,7`) and `nemo_fp8_mm` (`m=19,137`) with 8-byte offset weights.
fn test_fp8_linear(ctx: &mut TestCtx) {
    const N: usize = 192;
    const K: usize = 256;
    const MAX_M: usize = 137;
    const MS: [usize; 6] = [1, 2, 4, 7, 19, 137];
    const W_SCALE: f32 = 0.0025;

    let mut w = ctx.make_buf(OFF8 + N * K);
    let mut x = ctx.make_buf(MAX_M * K * core::mem::size_of::<f32>());
    let mut res = ctx.make_buf(MAX_M * N * core::mem::size_of::<f32>());
    let y = ctx.make_buf(MAX_M * N * core::mem::size_of::<f32>());
    let x_pack = ctx.make_buf(256 * K * core::mem::size_of::<u16>());

    for b in w.byte_slice_mut(OFF8, N * K) {
        *b = ctx.rand_e4m3(false);
    }
    for v in x.as_mut_slice::<f32>(MAX_M * K) {
        *v = round_bf(ctx.randf());
    }
    for v in res.as_mut_slice::<f32>(MAX_M * N) {
        *v = round_bf(ctx.randf() * 0.5);
    }

    let mut ref_out = vec![0.0_f32; MAX_M * N];
    let k_mv = ctx.kernel(c"nemo_fp8_mv");
    let k_mm = ctx.kernel(c"nemo_fp8_mm");
    let k_pack = ctx.kernel(c"nemo_pack_bf16");
    let wp = w.byte_slice(OFF8, N * K);
    let xp = x.as_slice::<f32>(MAX_M * K);
    let rp = res.as_slice::<f32>(MAX_M * N);

    for (mi, &m) in MS.iter().enumerate() {
        let act = if mi % 3 == 1 { ACT_RELU2 } else { ACT_NONE };
        let has_res = u32::from((mi & 1) != 0);
        for r in 0..m {
            let xr = &xp[r * K..(r + 1) * K];
            for o in 0..N {
                let wo = &wp[o * K..(o + 1) * K];
                let mut acc = 0.0_f64;
                for (&xv, &wv) in xr.iter().zip(wo.iter()) {
                    acc += f64::from(xv) * f64::from(e4m3_to_f32(wv));
                }
                let mut v = round_bf((acc * f64::from(W_SCALE)) as f32);
                if act == ACT_RELU2 {
                    v = round_bf(relu2f(v));
                }
                if has_res != 0 {
                    v = round_bf(v + rp[r * N + o]);
                }
                ref_out[r * N + o] = v;
            }
        }

        let p = Fp8LinParam {
            m: m as u32,
            n: N as u32,
            k: K as u32,
            act,
            has_res,
            round: 1,
            scale: W_SCALE * FP8_UNDO,
        };
        // SAFETY: Bound buffers cover offset `OFF8` and parameter extents through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            if m <= MOE_MV_MAX_M as usize {
                gpu_select_kernel(&raw mut cmd, k_mv);
                gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), OFF8);
                gpu_bind_buffer(&raw mut cmd, 1, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, res.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, y.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const p).cast::<c_void>(),
                    core::mem::size_of_val(&p),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    (N as u32).div_ceil(32),
                    1,
                    1,
                    FP8_MV_THREADS,
                    1,
                    1,
                );
            } else {
                let padded = (m as u32).div_ceil(TILE_M2) * TILE_M2;
                let rc: [u32; 3] = [m as u32, padded, (K / 4) as u32];
                gpu_select_kernel(&raw mut cmd, k_pack);
                gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, x_pack.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    2,
                    rc.as_ptr().cast::<c_void>(),
                    core::mem::size_of_val(&rc),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    ((K / 4) as u32).div_ceil(PACK_THREADS),
                    padded,
                    1,
                    PACK_THREADS,
                    1,
                    1,
                );
                gpu_select_kernel(&raw mut cmd, k_mm);
                gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), OFF8);
                gpu_bind_buffer(&raw mut cmd, 1, x_pack.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, res.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, y.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const p).cast::<c_void>(),
                    core::mem::size_of_val(&p),
                );
                let tm = (m as u32).div_ceil(TILE_M2);
                let tn = (N as u32).div_ceil(TILE_N);
                gpu_run_kernel(&raw mut cmd, tm * tn, 1, 1, MM_THREADS, 1, 1);
            }
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }

        let diff = max_rel_diff(y.as_slice::<f32>(m * N), &ref_out[..m * N]);
        let kind = if m <= MOE_MV_MAX_M as usize {
            "mv"
        } else {
            "mm"
        };
        ctx.check(
            diff <= TOL_REL_BF16,
            &format!(
                "nemo_fp8_{kind} m={m} act={act} res={has_res} (off=8) matches CPU (rel={diff:.2e})"
            ),
        );
    }
}

/// Tests `nemo_nvfp4_mv` and `nemo_nvfp4_mm` with 8-byte offset weights, relu2, and residual add.
fn test_nvfp4_linear(ctx: &mut TestCtx) {
    const N: usize = 192;
    const K: usize = 256;
    const MAX_M: usize = 137;
    const MS: [usize; 6] = [1, 2, 4, 7, 19, 137];
    const SCALE2: f32 = 0.015;

    let blocks = K / NEMO_NVFP4_BLOCK;
    let mut w = ctx.make_buf(OFF8 + N * (K / 2));
    let mut sc = ctx.make_buf(OFF8 + N * blocks);
    let mut x = ctx.make_buf(MAX_M * K * core::mem::size_of::<f32>());
    let mut res = ctx.make_buf(MAX_M * N * core::mem::size_of::<f32>());
    let y = ctx.make_buf(MAX_M * N * core::mem::size_of::<f32>());
    let x_pack = ctx.make_buf(256 * K * core::mem::size_of::<u16>());

    for b in w.byte_slice_mut(OFF8, N * (K / 2)) {
        *b = (ctx.randu() & 0xFF) as u8;
    }
    for b in sc.byte_slice_mut(OFF8, N * blocks) {
        *b = ctx.rand_e4m3(true);
    }
    for v in x.as_mut_slice::<f32>(MAX_M * K) {
        *v = round_bf(ctx.randf() * 0.2);
    }
    for v in res.as_mut_slice::<f32>(MAX_M * N) {
        *v = round_bf(ctx.randf() * 0.5);
    }

    let mut ref_out = vec![0.0_f32; MAX_M * N];
    let k_mv = ctx.kernel(c"nemo_nvfp4_mv");
    let k_mm = ctx.kernel(c"nemo_nvfp4_mm");
    let k_pack = ctx.kernel(c"nemo_pack_bf16");
    let wp = w.byte_slice(OFF8, N * (K / 2));
    let sp = sc.byte_slice(OFF8, N * blocks);
    let xp = x.as_slice::<f32>(MAX_M * K);
    let rp = res.as_slice::<f32>(MAX_M * N);

    for (mi, &m) in MS.iter().enumerate() {
        let act = if (mi & 1) != 0 { ACT_RELU2 } else { ACT_NONE };
        let has_res = u32::from(mi.is_multiple_of(3));
        for r in 0..m {
            for o in 0..N {
                let mut acc = 0.0_f64;
                for b in 0..blocks {
                    let s = e4m3_to_f32(sp[o * blocks + b]);
                    let mut bsum = 0.0_f64;
                    for j in 0..NEMO_NVFP4_BLOCK {
                        let col = b * NEMO_NVFP4_BLOCK + j;
                        let byte = wp[o * (K / 2) + col / 2];
                        let nib = if (col & 1) != 0 { byte >> 4 } else { byte & 15 };
                        bsum += f64::from(e2m1_to_f32(nib)) * f64::from(xp[r * K + col]);
                    }
                    acc += bsum * f64::from(s);
                }
                let mut v = round_bf((acc * f64::from(SCALE2)) as f32);
                if act == ACT_RELU2 {
                    v = round_bf(relu2f(v));
                }
                if has_res != 0 {
                    v = round_bf(v + rp[r * N + o]);
                }
                ref_out[r * N + o] = v;
            }
        }

        let p = Nvfp4LinParam {
            m: m as u32,
            n: N as u32,
            k: K as u32,
            act,
            has_res,
            round: 1,
            scale2: SCALE2,
        };
        // SAFETY: Bound buffers cover offset `OFF8` and parameter extents through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            if m <= MOE_MV_MAX_M as usize {
                gpu_select_kernel(&raw mut cmd, k_mv);
                gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), OFF8);
                gpu_bind_buffer(&raw mut cmd, 1, sc.as_ptr(), OFF8);
                gpu_bind_buffer(&raw mut cmd, 2, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, res.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, y.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const p).cast::<c_void>(),
                    core::mem::size_of_val(&p),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    (N as u32).div_ceil(16),
                    1,
                    1,
                    NV_MV_THREADS,
                    1,
                    1,
                );
            } else {
                let padded = (m as u32).div_ceil(TILE_M2) * TILE_M2;
                let rc: [u32; 3] = [m as u32, padded, (K / 4) as u32];
                gpu_select_kernel(&raw mut cmd, k_pack);
                gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, x_pack.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    2,
                    rc.as_ptr().cast::<c_void>(),
                    core::mem::size_of_val(&rc),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    ((K / 4) as u32).div_ceil(PACK_THREADS),
                    padded,
                    1,
                    PACK_THREADS,
                    1,
                    1,
                );
                gpu_select_kernel(&raw mut cmd, k_mm);
                gpu_bind_buffer(&raw mut cmd, 0, w.as_ptr(), OFF8);
                gpu_bind_buffer(&raw mut cmd, 1, sc.as_ptr(), OFF8);
                gpu_bind_buffer(&raw mut cmd, 2, x_pack.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, res.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, y.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const p).cast::<c_void>(),
                    core::mem::size_of_val(&p),
                );
                let tm = (m as u32).div_ceil(TILE_M2);
                let tn = (N as u32).div_ceil(TILE_N);
                gpu_run_kernel(&raw mut cmd, tm * tn, 1, 1, MM_THREADS, 1, 1);
            }
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }

        let diff = max_rel_diff(y.as_slice::<f32>(m * N), &ref_out[..m * N]);
        let kind = if m <= MOE_MV_MAX_M as usize {
            "mv"
        } else {
            "mm"
        };
        ctx.check(
            diff <= TOL_REL_BF16,
            &format!(
                "nemo_nvfp4_{kind} m={m} act={act} res={has_res} (off=8) matches CPU (rel={diff:.2e})"
            ),
        );
    }
}

/// Tests Mamba-2 chunked prefill, batched decode, and group-512 gated RMSNorm on 2 states.
fn test_mamba2(ctx: &mut TestCtx) {
    const CH1: usize = 7;
    const CH2: usize = 5;
    const DEC: usize = 3;
    const TOT: usize = CH1 + CH2 + DEC;
    const NB: usize = 2;

    let conv_bytes = NEMO_MAMBA_CONV_HIST * NEMO_MAMBA_CONV_DIM * core::mem::size_of::<f32>();
    let ssm_elems = NEMO_MAMBA_HEADS * NEMO_MAMBA_HEAD_DIM * NEMO_MAMBA_STATE;
    let ssm_bytes = ssm_elems * core::mem::size_of::<f32>();

    let mut zxbcdt_all = Vec::with_capacity(NB);
    let mut conv_st = Vec::with_capacity(NB);
    let mut ssm_st = Vec::with_capacity(NB);
    for _ in 0..NB {
        let mut z = ctx.make_buf(TOT * NEMO_MAMBA_IN_DIM * core::mem::size_of::<f32>());
        for v in z.as_mut_slice::<f32>(TOT * NEMO_MAMBA_IN_DIM) {
            *v = round_bf(ctx.randf() * 0.25);
        }
        let mut cs = ctx.make_buf(conv_bytes);
        let mut ss = ctx.make_buf(ssm_bytes);
        cs.zero();
        ss.zero();
        zxbcdt_all.push(z);
        conv_st.push(cs);
        ssm_st.push(ss);
    }

    let mut conv_w = ctx.make_buf(NEMO_MAMBA_CONV_DIM * 4 * core::mem::size_of::<f32>());
    let mut conv_b = ctx.make_buf(NEMO_MAMBA_CONV_DIM * core::mem::size_of::<f32>());
    let mut a_exp = ctx.make_buf(NEMO_MAMBA_HEADS * core::mem::size_of::<f32>());
    let mut d_skip = ctx.make_buf(NEMO_MAMBA_HEADS * core::mem::size_of::<f32>());
    let mut dt_bias = ctx.make_buf(NEMO_MAMBA_HEADS * core::mem::size_of::<f32>());
    let mut norm_w = ctx.make_buf(NEMO_MAMBA_INNER * core::mem::size_of::<f32>());

    for v in conv_w.as_mut_slice::<f32>(NEMO_MAMBA_CONV_DIM * 4) {
        *v = ctx.randf() * 0.2;
    }
    for v in conv_b.as_mut_slice::<f32>(NEMO_MAMBA_CONV_DIM) {
        *v = ctx.randf() * 0.1;
    }
    for h in 0..NEMO_MAMBA_HEADS {
        a_exp.as_mut_slice::<f32>(NEMO_MAMBA_HEADS)[h] = 0.5 + 0.5 * ctx.randf().abs();
        d_skip.as_mut_slice::<f32>(NEMO_MAMBA_HEADS)[h] = 0.5 + ctx.randf() * 0.3;
        dt_bias.as_mut_slice::<f32>(NEMO_MAMBA_HEADS)[h] = -1.5 + ctx.randf() * 0.5;
    }
    for v in norm_w.as_mut_slice::<f32>(NEMO_MAMBA_INNER) {
        *v = 0.8 + 0.3 * ctx.randf();
    }

    let xbc = ctx.make_buf(TOT * NEMO_MAMBA_CONV_DIM * core::mem::size_of::<f32>());
    let y_ssm = ctx.make_buf(TOT * NEMO_MAMBA_INNER * core::mem::size_of::<f32>());
    let y_norm = ctx.make_buf(TOT * NEMO_MAMBA_INNER * core::mem::size_of::<f32>());
    let mut dec_in = ctx.make_buf(NB * NEMO_MAMBA_IN_DIM * core::mem::size_of::<f32>());
    let mut tgt = ctx.make_buf(NB * core::mem::size_of::<MambaTarget>());

    let k_cp = ctx.kernel(c"nemo_mamba_conv_prefill");
    let k_cs = ctx.kernel(c"nemo_mamba_conv_save");
    let k_cd = ctx.kernel(c"nemo_mamba_conv_decode");
    let k_sp = ctx.kernel(c"nemo_mamba_ssm_prefill");
    let k_sd = ctx.kernel(c"nemo_mamba_ssm_decode");
    let k_ng = ctx.kernel(c"nemo_mamba_norm_gated");

    let conv_gx = (NEMO_MAMBA_CONV_DIM as u32).div_ceil(CONV_THREADS);
    let ssm_gx = (NEMO_MAMBA_HEAD_DIM / 4) as u32;

    let mut gpu_out = vec![vec![0.0_f32; TOT * NEMO_MAMBA_INNER]; NB];
    for b in 0..NB {
        let mut off = 0usize;
        for rows in [CH1, CH2] {
            let mp = MambaParam {
                rows: rows as u32,
                eps: RMS_EPS,
            };
            let zoff = off * NEMO_MAMBA_IN_DIM * core::mem::size_of::<f32>();
            // SAFETY: Bound buffers match Mamba-2 geometry and stay live through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(ctx.gpu);
                gpu_select_kernel(&raw mut cmd, k_cp);
                gpu_bind_buffer(&raw mut cmd, 0, zxbcdt_all[b].as_ptr(), zoff);
                gpu_bind_buffer(&raw mut cmd, 1, conv_st[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, conv_w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, conv_b.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, xbc.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    5,
                    (&raw const mp).cast::<c_void>(),
                    core::mem::size_of_val(&mp),
                );
                gpu_run_kernel(&raw mut cmd, conv_gx, rows as u32, 1, CONV_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_cs);
                gpu_bind_buffer(&raw mut cmd, 0, zxbcdt_all[b].as_ptr(), zoff);
                gpu_bind_buffer(&raw mut cmd, 1, conv_st[b].as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    2,
                    (&raw const mp).cast::<c_void>(),
                    core::mem::size_of_val(&mp),
                );
                gpu_run_kernel(&raw mut cmd, conv_gx, 1, 1, CONV_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_sp);
                gpu_bind_buffer(&raw mut cmd, 0, zxbcdt_all[b].as_ptr(), zoff);
                gpu_bind_buffer(&raw mut cmd, 1, xbc.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, ssm_st[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, a_exp.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, d_skip.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 5, dt_bias.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 6, y_ssm.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    7,
                    (&raw const mp).cast::<c_void>(),
                    core::mem::size_of_val(&mp),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    ssm_gx,
                    NEMO_MAMBA_HEADS as u32,
                    1,
                    SSM_THREADS,
                    1,
                    1,
                );

                gpu_select_kernel(&raw mut cmd, k_ng);
                gpu_bind_buffer(&raw mut cmd, 0, y_ssm.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, zxbcdt_all[b].as_ptr(), zoff);
                gpu_bind_buffer(&raw mut cmd, 2, norm_w.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, y_norm.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    4,
                    (&raw const mp).cast::<c_void>(),
                    core::mem::size_of_val(&mp),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    NEMO_MAMBA_GROUPS as u32,
                    rows as u32,
                    1,
                    ROW_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(ctx.gpu);
            }
            let src = y_norm.as_slice::<f32>(rows * NEMO_MAMBA_INNER);
            gpu_out[b][off * NEMO_MAMBA_INNER..(off + rows) * NEMO_MAMBA_INNER]
                .copy_from_slice(src);
            off += rows;
        }
    }

    // Batched 2-state decode for final DEC tokens.
    let tp = tgt.as_mut_slice::<MambaTarget>(NB);
    for b in 0..NB {
        tp[b] = MambaTarget {
            conv: conv_st[b].gpu_addr(),
            ssm: ssm_st[b].gpu_addr(),
        };
    }
    for step in 0..DEC {
        let tok = CH1 + CH2 + step;
        let dec_slice = dec_in.as_mut_slice::<f32>(NB * NEMO_MAMBA_IN_DIM);
        for (b, zbuf) in zxbcdt_all.iter().enumerate() {
            let src = &zbuf.as_slice::<f32>(TOT * NEMO_MAMBA_IN_DIM)
                [tok * NEMO_MAMBA_IN_DIM..(tok + 1) * NEMO_MAMBA_IN_DIM];
            dec_slice[b * NEMO_MAMBA_IN_DIM..(b + 1) * NEMO_MAMBA_IN_DIM].copy_from_slice(src);
        }
        let mp = MambaParam {
            rows: NB as u32,
            eps: RMS_EPS,
        };
        // SAFETY: Resident state addresses in `tgt` and bound buffers stay live through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_cd);
            gpu_bind_buffer(&raw mut cmd, 0, dec_in.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, tgt.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, conv_w.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, conv_b.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, xbc.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const mp).cast::<c_void>(),
                core::mem::size_of_val(&mp),
            );
            gpu_run_kernel(&raw mut cmd, conv_gx, NB as u32, 1, CONV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_sd);
            gpu_bind_buffer(&raw mut cmd, 0, dec_in.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, xbc.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, tgt.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, a_exp.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, d_skip.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, dt_bias.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, y_ssm.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const mp).cast::<c_void>(),
                core::mem::size_of_val(&mp),
            );
            gpu_run_kernel(
                &raw mut cmd,
                ssm_gx,
                NEMO_MAMBA_HEADS as u32,
                NB as u32,
                SSM_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_ng);
            gpu_bind_buffer(&raw mut cmd, 0, y_ssm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, dec_in.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, norm_w.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, y_norm.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const mp).cast::<c_void>(),
                core::mem::size_of_val(&mp),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_MAMBA_GROUPS as u32,
                NB as u32,
                1,
                ROW_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }
        let yn = y_norm.as_slice::<f32>(NB * NEMO_MAMBA_INNER);
        for (b, gout) in gpu_out.iter_mut().enumerate() {
            gout[tok * NEMO_MAMBA_INNER..(tok + 1) * NEMO_MAMBA_INNER]
                .copy_from_slice(&yn[b * NEMO_MAMBA_INNER..(b + 1) * NEMO_MAMBA_INNER]);
        }
    }

    let mut cpu_xbc = vec![0.0_f32; TOT * NEMO_MAMBA_CONV_DIM];
    let mut cpu_ssm = vec![0.0_f32; ssm_elems];
    let mut cpu_out = vec![0.0_f32; TOT * NEMO_MAMBA_INNER];
    let mut yrow = vec![0.0_f32; NEMO_MAMBA_INNER];
    let cw = conv_w.as_slice::<f32>(NEMO_MAMBA_CONV_DIM * 4);
    let cb = conv_b.as_slice::<f32>(NEMO_MAMBA_CONV_DIM);
    let ae = a_exp.as_slice::<f32>(NEMO_MAMBA_HEADS);
    let ds = d_skip.as_slice::<f32>(NEMO_MAMBA_HEADS);
    let db = dt_bias.as_slice::<f32>(NEMO_MAMBA_HEADS);
    let nw = norm_w.as_slice::<f32>(NEMO_MAMBA_INNER);

    let mut worst = 0.0_f32;
    let heads_per_group = NEMO_MAMBA_HEADS / NEMO_MAMBA_GROUPS;
    let gsize = NEMO_MAMBA_INNER / NEMO_MAMBA_GROUPS;
    for b in 0..NB {
        let zp = zxbcdt_all[b].as_slice::<f32>(TOT * NEMO_MAMBA_IN_DIM);
        for t in 0..TOT {
            for c in 0..NEMO_MAMBA_CONV_DIM {
                let mut acc = cb[c];
                for k in 0..4isize {
                    let sr = t as isize + k - 3;
                    let xv = if sr >= 0 {
                        zp[sr as usize * NEMO_MAMBA_IN_DIM + NEMO_MAMBA_INNER + c]
                    } else {
                        0.0
                    };
                    acc += cw[c * 4 + k as usize] * xv;
                }
                cpu_xbc[t * NEMO_MAMBA_CONV_DIM + c] = round_bf(siluf(round_bf(acc)));
            }
        }
        cpu_ssm.fill(0.0);
        for t in 0..TOT {
            let xbc_t = &cpu_xbc[t * NEMO_MAMBA_CONV_DIM..(t + 1) * NEMO_MAMBA_CONV_DIM];
            let z_t = &zp[t * NEMO_MAMBA_IN_DIM..(t + 1) * NEMO_MAMBA_IN_DIM];
            for h in 0..NEMO_MAMBA_HEADS {
                let grp = h / heads_per_group;
                let dt = softplusf(z_t[NEMO_MAMBA_INNER + NEMO_MAMBA_CONV_DIM + h] + db[h]);
                let da = (dt * (-ae[h])).exp();
                let bp = &xbc_t[NEMO_MAMBA_INNER + grp * NEMO_MAMBA_STATE
                    ..NEMO_MAMBA_INNER + (grp + 1) * NEMO_MAMBA_STATE];
                let cp = &xbc_t[NEMO_MAMBA_INNER + NEMO_MAMBA_BC + grp * NEMO_MAMBA_STATE
                    ..NEMO_MAMBA_INNER + NEMO_MAMBA_BC + (grp + 1) * NEMO_MAMBA_STATE];
                for p in 0..NEMO_MAMBA_HEAD_DIM {
                    let xv = xbc_t[h * NEMO_MAMBA_HEAD_DIM + p];
                    let hs_off = (h * NEMO_MAMBA_HEAD_DIM + p) * NEMO_MAMBA_STATE;
                    let hs = &mut cpu_ssm[hs_off..hs_off + NEMO_MAMBA_STATE];
                    let mut dot = 0.0_f64;
                    for n in 0..NEMO_MAMBA_STATE {
                        hs[n] = hs[n] * da + (dt * xv) * bp[n];
                        dot += f64::from(hs[n]) * f64::from(cp[n]);
                    }
                    yrow[h * NEMO_MAMBA_HEAD_DIM + p] = dot as f32 + ds[h] * xv;
                }
            }
            for gr in 0..NEMO_MAMBA_GROUPS {
                let base = gr * gsize;
                let mut sq = 0.0_f64;
                for i in 0..gsize {
                    let v = yrow[base + i] * siluf(z_t[base + i]);
                    sq += f64::from(v) * f64::from(v);
                }
                let inv = 1.0 / ((sq / gsize as f64) as f32 + RMS_EPS).sqrt();
                for i in 0..gsize {
                    let v = yrow[base + i] * siluf(z_t[base + i]);
                    cpu_out[t * NEMO_MAMBA_INNER + base + i] =
                        round_bf(nw[base + i] * round_bf(v * inv));
                }
            }
        }
        let d = max_abs_diff(&gpu_out[b], &cpu_out);
        if d > worst {
            worst = d;
        }
    }
    ctx.check(
        worst <= TOL_SSM,
        &format!(
            "Mamba-2 chunked prefill + batched decode + gated norm matches CPU (max={worst:.2e})"
        ),
    );
}

/// Tests NoPE GQA 32/2 causal prefill (50 + 35) and 2-state batched FlashDecoding decode.
fn test_nope_attention(ctx: &mut TestCtx) {
    const C1: usize = 50;
    const C2: usize = 35;
    const TOT: usize = C1 + C2 + 1;
    const CAP: usize = 128;
    const NB: usize = 2;
    const NPARTS: u32 = 2;
    const PART_STRIDE: u32 = 4;

    let kv_bytes = CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>();
    let mut k0 = Vec::with_capacity(NB);
    let mut k1 = Vec::with_capacity(NB);
    let mut v0 = Vec::with_capacity(NB);
    let mut v1 = Vec::with_capacity(NB);
    let mut q_all = vec![vec![0.0_f32; TOT * NEMO_Q_DIM]; NB];
    let mut k_all = vec![vec![0.0_f32; TOT * NEMO_KV_DIM]; NB];
    let mut v_all = vec![vec![0.0_f32; TOT * NEMO_KV_DIM]; NB];

    for b in 0..NB {
        let mut bk0 = ctx.make_buf(kv_bytes);
        let mut bk1 = ctx.make_buf(kv_bytes);
        let mut bv0 = ctx.make_buf(kv_bytes);
        let mut bv1 = ctx.make_buf(kv_bytes);
        bk0.zero();
        bk1.zero();
        bv0.zero();
        bv1.zero();
        k0.push(bk0);
        k1.push(bk1);
        v0.push(bv0);
        v1.push(bv1);
        for v in &mut q_all[b] {
            *v = round_bf(ctx.randf() * 0.4);
        }
        for i in 0..TOT * NEMO_KV_DIM {
            k_all[b][i] = round_bf(ctx.randf() * 0.4);
            v_all[b][i] = round_bf(ctx.randf() * 0.4);
        }
    }

    let mut q_raw = ctx.make_buf(CAP * NEMO_Q_DIM * core::mem::size_of::<f32>());
    let mut k_raw = ctx.make_buf(CAP * NEMO_KV_DIM * core::mem::size_of::<f32>());
    let mut v_raw = ctx.make_buf(CAP * NEMO_KV_DIM * core::mem::size_of::<f32>());
    let q_hm = ctx.make_buf(NEMO_HEADS * CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>());
    let out = ctx.make_buf(CAP * NEMO_Q_DIM * core::mem::size_of::<f32>());
    let part = ctx.make_buf(
        NB * NEMO_HEADS * PART_STRIDE as usize * (NEMO_HEAD_DIM + 2) * core::mem::size_of::<f32>(),
    );
    let mut kt = ctx.make_buf(NB * core::mem::size_of::<KvTarget>());

    let k_store = ctx.kernel(c"nemo_qkv_store");
    let k_pre = ctx.kernel(c"nemo_attend_prefill");
    let k_part = ctx.kernel(c"nemo_attend_part");
    let k_comb = ctx.kernel(c"nemo_attend_combine");

    let mut gpu_out = vec![vec![0.0_f32; TOT * NEMO_Q_DIM]; NB];
    for b in 0..NB {
        let mut pos0 = 0usize;
        for rows in [C1, C2] {
            let qs = rows.div_ceil(64) * 64;
            q_raw
                .as_mut_slice::<f32>(rows * NEMO_Q_DIM)
                .copy_from_slice(&q_all[b][pos0 * NEMO_Q_DIM..(pos0 + rows) * NEMO_Q_DIM]);
            k_raw
                .as_mut_slice::<f32>(rows * NEMO_KV_DIM)
                .copy_from_slice(&k_all[b][pos0 * NEMO_KV_DIM..(pos0 + rows) * NEMO_KV_DIM]);
            v_raw
                .as_mut_slice::<f32>(rows * NEMO_KV_DIM)
                .copy_from_slice(&v_all[b][pos0 * NEMO_KV_DIM..(pos0 + rows) * NEMO_KV_DIM]);
            let qp = QkvParam {
                rows: rows as u32,
                q_stride: qs as u32,
                pos0: pos0 as u32,
                batched: 0,
                kv_base_off: 0,
                slice_bytes: 0,
                page_shift: 0,
            };
            let ap = AttnPrefillParam {
                rows: rows as u32,
                q_stride: qs as u32,
                pos0: pos0 as u32,
                kv_cap: CAP as u32,
                kv_base_off: 0,
                slice_bytes: 0,
                page_shift: 0,
            };
            // SAFETY: Bound buffers cover `qs` padded rows and `CAP` KV slots through `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(ctx.gpu);
                gpu_select_kernel(&raw mut cmd, k_store);
                gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, k0[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 5, k1[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 6, v0[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 7, v1[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 8, kt.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    9,
                    (&raw const qp).cast::<c_void>(),
                    core::mem::size_of_val(&qp),
                );
                gpu_run_kernel(&raw mut cmd, 36, qs as u32, 1, QKV_THREADS, 1, 1);

                gpu_select_kernel(&raw mut cmd, k_pre);
                gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, k0[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, k1[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, v0[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, v1[b].as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 5, out.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    6,
                    (&raw const ap).cast::<c_void>(),
                    core::mem::size_of_val(&ap),
                );
                gpu_run_kernel(
                    &raw mut cmd,
                    (qs / 64) as u32,
                    NEMO_HEADS as u32,
                    1,
                    PREFILL_THREADS,
                    1,
                    1,
                );
                gpu_commit(&raw mut cmd);
                gpu_sync(ctx.gpu);
            }
            gpu_out[b][pos0 * NEMO_Q_DIM..(pos0 + rows) * NEMO_Q_DIM]
                .copy_from_slice(out.as_slice::<f32>(rows * NEMO_Q_DIM));
            pos0 += rows;
        }
    }

    // Batched 2-state decode at position C1 + C2.
    let dec_pos = C1 + C2;
    for b in 0..NB {
        kt.as_mut_slice::<KvTarget>(NB)[b] = KvTarget {
            k0: k0[b].gpu_addr(),
            k1: k1[b].gpu_addr(),
            v0: v0[b].gpu_addr(),
            v1: v1[b].gpu_addr(),
            pos: dec_pos as u32,
            pad: 0,
        };
        q_raw.as_mut_slice::<f32>(NB * NEMO_Q_DIM)[b * NEMO_Q_DIM..(b + 1) * NEMO_Q_DIM]
            .copy_from_slice(&q_all[b][dec_pos * NEMO_Q_DIM..(dec_pos + 1) * NEMO_Q_DIM]);
        k_raw.as_mut_slice::<f32>(NB * NEMO_KV_DIM)[b * NEMO_KV_DIM..(b + 1) * NEMO_KV_DIM]
            .copy_from_slice(&k_all[b][dec_pos * NEMO_KV_DIM..(dec_pos + 1) * NEMO_KV_DIM]);
        v_raw.as_mut_slice::<f32>(NB * NEMO_KV_DIM)[b * NEMO_KV_DIM..(b + 1) * NEMO_KV_DIM]
            .copy_from_slice(&v_all[b][dec_pos * NEMO_KV_DIM..(dec_pos + 1) * NEMO_KV_DIM]);
    }
    let qp = QkvParam {
        rows: NB as u32,
        q_stride: NB as u32,
        pos0: 0,
        batched: 1,
        kv_base_off: 0,
        slice_bytes: 0,
        page_shift: 0,
    };
    let dp = AttnDecodeParam {
        rows: NB as u32,
        q_stride: NB as u32,
        pos0: 0,
        nparts: NPARTS,
        part_stride: PART_STRIDE,
        batched: 1,
        kv_base_off: 0,
        slice_bytes: 0,
        page_shift: 0,
    };
    // SAFETY: Resident KV targets and bound buffers remain live through `gpu_sync`.
    unsafe {
        let mut cmd = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cmd, k_store);
        gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, k0[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, k1[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 6, v0[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 7, v1[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 8, kt.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            9,
            (&raw const qp).cast::<c_void>(),
            core::mem::size_of_val(&qp),
        );
        gpu_run_kernel(&raw mut cmd, 36, NB as u32, 1, QKV_THREADS, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_part);
        gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, k0[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, k1[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, v0[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, v1[0].as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, kt.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 6, part.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            7,
            (&raw const dp).cast::<c_void>(),
            core::mem::size_of_val(&dp),
        );
        gpu_run_kernel(
            &raw mut cmd,
            NEMO_KV_HEADS as u32,
            NPARTS,
            NB as u32,
            DECODE_PART_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_comb);
        gpu_bind_buffer(&raw mut cmd, 0, part.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, out.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            2,
            (&raw const dp).cast::<c_void>(),
            core::mem::size_of_val(&dp),
        );
        gpu_run_kernel(
            &raw mut cmd,
            NEMO_HEADS as u32,
            NB as u32,
            1,
            DECODE_COMBINE_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(ctx.gpu);
    }
    let out_s = out.as_slice::<f32>(NB * NEMO_Q_DIM);
    for (b, gout) in gpu_out.iter_mut().enumerate() {
        gout[dec_pos * NEMO_Q_DIM..(dec_pos + 1) * NEMO_Q_DIM]
            .copy_from_slice(&out_s[b * NEMO_Q_DIM..(b + 1) * NEMO_Q_DIM]);
    }

    let mut worst_pre = 0.0_f32;
    let mut worst_dec = 0.0_f32;
    let scale = 1.0 / (NEMO_HEAD_DIM as f64).sqrt();
    let heads_per_kv = NEMO_HEADS / NEMO_KV_HEADS;
    let mut scs = [0.0_f64; TOT];
    for b in 0..NB {
        for t in 0..TOT {
            for h in 0..NEMO_HEADS {
                let kvh = h / heads_per_kv;
                let qv = &q_all[b]
                    [t * NEMO_Q_DIM + h * NEMO_HEAD_DIM..t * NEMO_Q_DIM + (h + 1) * NEMO_HEAD_DIM];
                let mut mx = -1e30_f64;
                for (s, sc) in scs[..=t].iter_mut().enumerate() {
                    let kv = &k_all[b][s * NEMO_KV_DIM + kvh * NEMO_HEAD_DIM
                        ..s * NEMO_KV_DIM + (kvh + 1) * NEMO_HEAD_DIM];
                    let mut dot = 0.0_f64;
                    for (&qval, &kval) in qv.iter().zip(kv.iter()) {
                        dot += f64::from(qval) * f64::from(kval);
                    }
                    *sc = dot * scale;
                    if *sc > mx {
                        mx = *sc;
                    }
                }
                let mut sum = 0.0_f64;
                for sc in &mut scs[..=t] {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                for d in 0..NEMO_HEAD_DIM {
                    let mut acc = 0.0_f64;
                    for (s, &sc) in scs[..=t].iter().enumerate() {
                        acc += (sc / sum)
                            * f64::from(v_all[b][s * NEMO_KV_DIM + kvh * NEMO_HEAD_DIM + d]);
                    }
                    let refv = round_bf(acc as f32);
                    let gv = gpu_out[b][t * NEMO_Q_DIM + h * NEMO_HEAD_DIM + d];
                    let diff = (gv - refv).abs();
                    if t < dec_pos {
                        if diff > worst_pre {
                            worst_pre = diff;
                        }
                    } else if diff > worst_dec {
                        worst_dec = diff;
                    }
                }
            }
        }
    }
    ctx.check(
        worst_pre <= TOL_ATTN,
        &format!("NoPE GQA 32/2 chunked causal prefill matches CPU (max={worst_pre:.2e})"),
    );
    ctx.check(
        worst_dec <= TOL_ATTN,
        &format!("NoPE GQA 32/2 batched FlashDecoding matches CPU (max={worst_dec:.2e})"),
    );
}

/// Tests MoE top-6 routing, CPU/GPU tile grouping, NVFP4 MV and MM kernels, and combine+add.
fn test_moe_pipeline(ctx: &mut TestCtx) {
    const DIM: usize = 128;
    const INTER: usize = 128;
    const EXPS: usize = 128;
    const TOPK: usize = 6;
    const ROWS: usize = 24;
    const NPAIRS: usize = ROWS * TOPK;
    let blocks_up = DIM / NEMO_NVFP4_BLOCK;
    let blocks_dn = INTER / NEMO_NVFP4_BLOCK;
    let w_up_bytes = INTER * (DIM / 2);
    let s_up_bytes = INTER * blocks_up;
    let w_dn_bytes = DIM * (INTER / 2);
    let s_dn_bytes = DIM * blocks_dn;
    let one_exp = OFF8 + w_up_bytes + s_up_bytes + w_dn_bytes + s_dn_bytes;

    let mut pool = ctx.make_buf(EXPS * one_exp);
    let mut etable = ctx.make_buf(EXPS * core::mem::size_of::<ExpertRef>());
    let mut f_up = ctx.make_buf(EXPS * core::mem::size_of::<f32>());
    let mut f_dn = ctx.make_buf(EXPS * core::mem::size_of::<f32>());
    let mut rlogits = ctx.make_buf(ROWS * EXPS * core::mem::size_of::<f32>());
    let mut rbias = ctx.make_buf(EXPS * core::mem::size_of::<f32>());
    let rids = ctx.make_buf(NPAIRS * core::mem::size_of::<u32>());
    let rw = ctx.make_buf(NPAIRS * core::mem::size_of::<f32>());
    let mut ptok = ctx.make_buf(NPAIRS * core::mem::size_of::<c_int>());
    let mut pw = ctx.make_buf(NPAIRS * core::mem::size_of::<f32>());
    let mut tp = ctx.make_buf(NPAIRS * core::mem::size_of::<c_int>());
    let mut tiles = ctx.make_buf((NPAIRS + EXPS) * core::mem::size_of::<NemoMoeTile>());
    let mut x = ctx.make_buf(ROWS * DIM * core::mem::size_of::<f32>());
    let mut shared = ctx.make_buf(ROWS * DIM * core::mem::size_of::<f32>());
    let mut cur = ctx.make_buf(ROWS * DIM * core::mem::size_of::<f32>());
    let x_bf16 = ctx.make_buf((NPAIRS + 64) * DIM * core::mem::size_of::<u16>());
    let mut h_bf16 = ctx.make_buf((NPAIRS + 64) * INTER * core::mem::size_of::<u16>());
    let mut y_pair = ctx.make_buf(NPAIRS * DIM * core::mem::size_of::<f32>());

    // Populate 128 experts at 8-byte (non-16-byte) aligned offsets.
    let pool_base_addr = pool.gpu_addr();
    for e in 0..EXPS {
        let base_off = e * one_exp + OFF8;
        let ga = pool_base_addr + base_off as u64;
        let dn_off = w_up_bytes + s_up_bytes;
        let bp = pool.byte_slice_mut(base_off, w_up_bytes + s_up_bytes + w_dn_bytes + s_dn_bytes);
        for b in &mut bp[..w_up_bytes] {
            *b = (ctx.randu() & 0xFF) as u8;
        }
        for b in &mut bp[w_up_bytes..dn_off] {
            *b = ctx.rand_e4m3(true);
        }
        for b in &mut bp[dn_off..dn_off + w_dn_bytes] {
            *b = (ctx.randu() & 0xFF) as u8;
        }
        for b in &mut bp[dn_off + w_dn_bytes..] {
            *b = ctx.rand_e4m3(true);
        }
        etable.as_mut_slice::<ExpertRef>(EXPS)[e] = ExpertRef {
            w_up: ga,
            s_up: ga + w_up_bytes as u64,
            w_down: ga + dn_off as u64,
            s_down: ga + (dn_off + w_dn_bytes) as u64,
        };
        f_up.as_mut_slice::<f32>(EXPS)[e] = 0.0005 + 0.0003 * ctx.randf().abs();
        f_dn.as_mut_slice::<f32>(EXPS)[e] = 0.0005 + 0.0003 * ctx.randf().abs();
    }

    // Bias experts 0..4 heavily so both MV (<= 8) and MM (> 8) tiles occur together.
    for e in 0..EXPS {
        let bias = if e < 4 { 1.5 } else { 0.0 };
        rbias.as_mut_slice::<f32>(EXPS)[e] = bias + 0.05 * ctx.randf();
    }
    for v in rlogits.as_mut_slice::<f32>(ROWS * EXPS) {
        *v = ctx.randf() * 1.2;
    }
    let mut orig_cur = vec![0.0_f32; ROWS * DIM];
    for (i, oc) in orig_cur.iter_mut().enumerate() {
        x.as_mut_slice::<f32>(ROWS * DIM)[i] = round_bf(ctx.randf() * 0.25);
        shared.as_mut_slice::<f32>(ROWS * DIM)[i] = round_bf(ctx.randf() * 0.2);
        let cv = round_bf(ctx.randf() * 0.3);
        cur.as_mut_slice::<f32>(ROWS * DIM)[i] = cv;
        *oc = cv;
    }

    let rp = RouteParam {
        rows: ROWS as u32,
        experts: EXPS as u32,
        topk: TOPK as u32,
        scale: ROUTE_SCALE,
    };
    let k_route = ctx.kernel(c"nemo_route_topk");
    // SAFETY: Bound buffers match `RouteParam` dimensions and stay live past `gpu_sync`.
    unsafe {
        let mut cmd = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cmd, k_route);
        gpu_bind_buffer(&raw mut cmd, 0, rlogits.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, rbias.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, rids.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, rw.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const rp).cast::<c_void>(),
            core::mem::size_of_val(&rp),
        );
        gpu_run_kernel(&raw mut cmd, ROWS as u32, 1, 1, ROUTE_THREADS, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(ctx.gpu);
    }

    let rlp = rlogits.as_slice::<f32>(ROWS * EXPS);
    let rbp = rbias.as_slice::<f32>(EXPS);
    let got_ids = rids.as_slice::<u32>(NPAIRS);
    let got_w = rw.as_slice::<f32>(NPAIRS);
    let mut route_ok = true;
    let mut route_w_err = 0.0_f32;
    for r in 0..ROWS {
        let mut sc = [0.0_f32; EXPS];
        let mut key = [0.0_f32; EXPS];
        for e in 0..EXPS {
            sc[e] = 1.0 / (1.0 + (-rlp[r * EXPS + e]).exp());
            key[e] = sc[e] + rbp[e];
        }
        let mut best = [0usize; TOPK];
        let mut picked = [false; EXPS];
        for bslot in &mut best {
            let mut bi: Option<usize> = None;
            for e in 0..EXPS {
                if !picked[e] && bi.is_none_or(|cur_best| key[e] > key[cur_best]) {
                    bi = Some(e);
                }
            }
            let win = bi.expect("expert candidate exists");
            picked[win] = true;
            *bslot = win;
        }
        let sum = best.iter().map(|&idx| f64::from(sc[idx])).sum::<f64>();
        for k in 0..TOPK {
            let ge = got_ids[r * TOPK + k] as usize;
            if ge >= EXPS || !picked[ge] {
                route_ok = false;
                continue;
            }
            let ew = (f64::from(sc[ge]) / (sum + ROUTE_EPS) * f64::from(ROUTE_SCALE)) as f32;
            let d = (got_w[r * TOPK + k] - ew).abs();
            if d > route_w_err {
                route_w_err = d;
            }
        }
    }
    ctx.check(
        route_ok && route_w_err < TOL_F32,
        &format!("nemo_route_topk matches CPU top-6 sigmoid+bias*2.5 (w_err={route_w_err:.2e})"),
    );

    // SAFETY: Buffers hold `NPAIRS` elements and `NPAIRS + EXPS` output tiles.
    let ntiles = unsafe {
        nemotron_group_expert_tiles(
            rids.as_slice::<u32>(NPAIRS).as_ptr(),
            rw.as_slice::<f32>(NPAIRS).as_ptr(),
            ROWS as c_int,
            MOE_MM_TILE,
            ptok.as_mut_slice::<c_int>(NPAIRS).as_mut_ptr(),
            pw.as_mut_slice::<f32>(NPAIRS).as_mut_ptr(),
            tp.as_mut_slice::<c_int>(NPAIRS).as_mut_ptr(),
            tiles
                .as_mut_slice::<NemoMoeTile>(NPAIRS + EXPS)
                .as_mut_ptr(),
        )
    };
    let mut has_mv = false;
    let mut has_mm = false;
    for tile in tiles.as_slice::<NemoMoeTile>(ntiles as usize) {
        if tile.count <= MOE_MV_MAX_M {
            has_mv = true;
        } else {
            has_mm = true;
        }
    }
    ctx.check(
        has_mv && has_mm,
        &format!("grouped {ntiles} tiles covering both MV (<=8) and MM (>8) paths"),
    );

    let dim4 = (DIM / 4) as u32;
    let mp_up = MoeParam {
        n: INTER as u32,
        k: DIM as u32,
        npairs: NPAIRS as u32,
        ntiles: ntiles as u32,
    };
    let mp_dn = MoeParam {
        n: DIM as u32,
        k: INTER as u32,
        npairs: NPAIRS as u32,
        ntiles: ntiles as u32,
    };
    let mcp = MoeCombineParam {
        rows: ROWS as u32,
        dim: DIM as u32,
        topk: TOPK as u32,
    };
    let k_gather = ctx.kernel(c"nemo_moe_gather_bf16");
    let k_up_mv = ctx.kernel(c"nemo_moe_nvfp4_up_mv");
    let k_up_mm = ctx.kernel(c"nemo_moe_nvfp4_up_mm");
    let k_dn_mv = ctx.kernel(c"nemo_moe_nvfp4_down_mv");
    let k_dn_mm = ctx.kernel(c"nemo_moe_nvfp4_down_mm");
    let k_comb = ctx.kernel(c"nemo_moe_combine_add");

    // SAFETY: Resident expert pool addresses and bound buffers stay live through `gpu_sync`.
    unsafe {
        let mut cmd = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cmd, k_gather);
        gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, ptok.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x_bf16.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const dim4).cast::<c_void>(),
            core::mem::size_of_val(&dim4),
        );
        gpu_run_kernel(&raw mut cmd, dim4.div_ceil(32), NPAIRS as u32, 1, 32, 1, 1);

        gpu_select_kernel(&raw mut cmd, k_up_mv);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_up.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, ptok.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, h_bf16.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            6,
            (&raw const mp_up).cast::<c_void>(),
            core::mem::size_of_val(&mp_up),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (INTER as u32).div_ceil(32),
            ntiles as u32,
            1,
            MOE_MV_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_up_mm);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_up.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x_bf16.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, h_bf16.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            5,
            (&raw const mp_up).cast::<c_void>(),
            core::mem::size_of_val(&mp_up),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (INTER / 64) as u32,
            ntiles as u32,
            1,
            MM_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_dn_mv);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_dn.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, h_bf16.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, pw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, y_pair.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            6,
            (&raw const mp_dn).cast::<c_void>(),
            core::mem::size_of_val(&mp_dn),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (DIM as u32).div_ceil(32),
            ntiles as u32,
            1,
            MOE_MV_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_dn_mm);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_dn.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, h_bf16.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, pw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, y_pair.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            6,
            (&raw const mp_dn).cast::<c_void>(),
            core::mem::size_of_val(&mp_dn),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (DIM / 64) as u32,
            ntiles as u32,
            1,
            MM_THREADS,
            1,
            1,
        );

        gpu_select_kernel(&raw mut cmd, k_comb);
        gpu_bind_buffer(&raw mut cmd, 0, y_pair.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, tp.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, shared.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, cur.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const mcp).cast::<c_void>(),
            core::mem::size_of_val(&mcp),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (DIM as u32).div_ceil(MOE_COMBINE_THREADS),
            ROWS as u32,
            1,
            MOE_COMBINE_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(ctx.gpu);
    }

    let xp = x.as_slice::<f32>(ROWS * DIM);
    let shp = shared.as_slice::<f32>(ROWS * DIM);
    let fup_s = f_up.as_slice::<f32>(EXPS);
    let fdn_s = f_dn.as_slice::<f32>(EXPS);
    let mut ref_cur = vec![0.0_f32; ROWS * DIM];
    for r in 0..ROWS {
        let mut routed = [0.0_f32; DIM];
        for k in 0..TOPK {
            let e = got_ids[r * TOPK + k] as usize;
            let rw_val = got_w[r * TOPK + k];
            let bp = pool.byte_slice(
                e * one_exp + OFF8,
                w_up_bytes + s_up_bytes + w_dn_bytes + s_dn_bytes,
            );
            let wu = &bp[..w_up_bytes];
            let su = &bp[w_up_bytes..w_up_bytes + s_up_bytes];
            let wd = &bp[w_up_bytes + s_up_bytes..w_up_bytes + s_up_bytes + w_dn_bytes];
            let sd = &bp[w_up_bytes + s_up_bytes + w_dn_bytes..];
            let efu = fup_s[e];
            let efd = fdn_s[e];
            let mut h = [0.0_f32; INTER];
            for (o, hv) in h.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for b in 0..blocks_up {
                    let s = e4m3_to_f32(su[o * blocks_up + b]);
                    let mut bs = 0.0_f64;
                    for j in 0..NEMO_NVFP4_BLOCK {
                        let col = b * NEMO_NVFP4_BLOCK + j;
                        let byte = wu[o * (DIM / 2) + col / 2];
                        let nib = if (col & 1) != 0 { byte >> 4 } else { byte & 15 };
                        bs += f64::from(e2m1_to_f32(nib)) * f64::from(xp[r * DIM + col]);
                    }
                    acc += bs * f64::from(s);
                }
                *hv = round_bf(relu2f(round_bf((acc * f64::from(efu)) as f32)));
            }
            for (o, rv) in routed.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for b in 0..blocks_dn {
                    let s = e4m3_to_f32(sd[o * blocks_dn + b]);
                    let mut bs = 0.0_f64;
                    for j in 0..NEMO_NVFP4_BLOCK {
                        let col = b * NEMO_NVFP4_BLOCK + j;
                        let byte = wd[o * (INTER / 2) + col / 2];
                        let nib = if (col & 1) != 0 { byte >> 4 } else { byte & 15 };
                        bs += f64::from(e2m1_to_f32(nib)) * f64::from(h[col]);
                    }
                    acc += bs * f64::from(s);
                }
                *rv += round_bf((acc * f64::from(efd)) as f32) * rw_val;
            }
        }
        for d in 0..DIM {
            let moe = round_bf(round_bf(routed[d]) + shp[r * DIM + d]);
            ref_cur[r * DIM + d] = round_bf(orig_cur[r * DIM + d] + moe);
        }
    }
    let diff = max_rel_diff(cur.as_slice::<f32>(ROWS * DIM), &ref_cur);
    ctx.check(
        diff <= TOL_REL_BF16,
        &format!("MoE NVFP4 relu2 MV+MM (off=8) + combine_add matches CPU (rel={diff:.2e})"),
    );

    // Confirm concurrent MV||MM up and down dispatch matches serial output bit-for-bit.
    let cur_bytes = ROWS * DIM * core::mem::size_of::<f32>();
    let serial_cur = cur.byte_slice(0, cur_bytes).to_vec();
    cur.as_mut_slice::<f32>(ROWS * DIM)
        .copy_from_slice(&orig_cur);
    h_bf16.zero();
    y_pair.zero();
    // SAFETY: MV and MM tiles write disjoint pair ranges inside `h_bf16` and `y_pair`.
    unsafe {
        let mut cmd = gpu_begin_concurrent(ctx.gpu);
        gpu_select_kernel(&raw mut cmd, k_gather);
        gpu_bind_buffer(&raw mut cmd, 0, x.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, ptok.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x_bf16.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            3,
            (&raw const dim4).cast::<c_void>(),
            core::mem::size_of_val(&dim4),
        );
        gpu_run_kernel(&raw mut cmd, dim4.div_ceil(32), NPAIRS as u32, 1, 32, 1, 1);

        gpu_parallel_begin(&raw mut cmd);
        gpu_select_kernel(&raw mut cmd, k_up_mv);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_up.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, ptok.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, h_bf16.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            6,
            (&raw const mp_up).cast::<c_void>(),
            core::mem::size_of_val(&mp_up),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (INTER as u32).div_ceil(32),
            ntiles as u32,
            1,
            MOE_MV_THREADS,
            1,
            1,
        );
        gpu_select_kernel(&raw mut cmd, k_up_mm);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_up.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, x_bf16.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, h_bf16.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            5,
            (&raw const mp_up).cast::<c_void>(),
            core::mem::size_of_val(&mp_up),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (INTER / 64) as u32,
            ntiles as u32,
            1,
            MM_THREADS,
            1,
            1,
        );
        gpu_parallel_end(&raw mut cmd);

        gpu_parallel_begin(&raw mut cmd);
        gpu_select_kernel(&raw mut cmd, k_dn_mv);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_dn.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, h_bf16.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, pw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, y_pair.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            6,
            (&raw const mp_dn).cast::<c_void>(),
            core::mem::size_of_val(&mp_dn),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (DIM as u32).div_ceil(32),
            ntiles as u32,
            1,
            MOE_MV_THREADS,
            1,
            1,
        );
        gpu_select_kernel(&raw mut cmd, k_dn_mm);
        gpu_bind_buffer(&raw mut cmd, 0, etable.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, f_dn.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, h_bf16.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, pw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, tiles.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, y_pair.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            6,
            (&raw const mp_dn).cast::<c_void>(),
            core::mem::size_of_val(&mp_dn),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (DIM / 64) as u32,
            ntiles as u32,
            1,
            MM_THREADS,
            1,
            1,
        );
        gpu_parallel_end(&raw mut cmd);

        gpu_select_kernel(&raw mut cmd, k_comb);
        gpu_bind_buffer(&raw mut cmd, 0, y_pair.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, tp.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, shared.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, cur.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            4,
            (&raw const mcp).cast::<c_void>(),
            core::mem::size_of_val(&mcp),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (DIM as u32).div_ceil(MOE_COMBINE_THREADS),
            ROWS as u32,
            1,
            MOE_COMBINE_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(ctx.gpu);
    }
    ctx.check(
        cur.byte_slice(0, cur_bytes) == serial_cur.as_slice(),
        "concurrent MoE NVFP4 MV||MM matches serial output bit-for-bit",
    );

    // Also test GPU `nemo_moe_group` on 3 decode rows.
    let mt: [u32; 2] = [3, TOPK as u32];
    let k_group = ctx.kernel(c"nemo_moe_group");
    // SAFETY: Buffers hold at least `3 * TOPK` entries and stay live through `gpu_sync`.
    unsafe {
        let mut cmd = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cmd, k_group);
        gpu_bind_buffer(&raw mut cmd, 0, rids.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, rw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, ptok.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 3, pw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 4, tp.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 5, tiles.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            6,
            mt.as_ptr().cast::<c_void>(),
            core::mem::size_of_val(&mt),
        );
        gpu_run_kernel(&raw mut cmd, 1, 1, 1, ROUTE_THREADS, 1, 1);
        gpu_commit(&raw mut cmd);
        gpu_sync(ctx.gpu);
    }

    let mut grp_ok = true;
    let total_cnt: u32 = tiles
        .as_slice::<NemoMoeTile>(3 * TOPK)
        .iter()
        .map(|t| t.count)
        .sum();
    if total_cnt != (3 * TOPK) as u32 {
        grp_ok = false;
    }
    let tp_s = tp.as_slice::<c_int>(3 * TOPK);
    let ptok_s = ptok.as_slice::<c_int>(3 * TOPK);
    let pw_s = pw.as_slice::<f32>(3 * TOPK);
    for r in 0..3 {
        for k in 0..TOPK {
            let dst = tp_s[r * TOPK + k];
            if !(0..(3 * TOPK) as c_int).contains(&dst)
                || ptok_s[dst as usize] != r as c_int
                || pw_s[dst as usize].to_bits() != got_w[r * TOPK + k].to_bits()
            {
                grp_ok = false;
            }
        }
    }
    ctx.check(
        grp_ok,
        "nemo_moe_group matches routing inverse map on 3 decode rows",
    );
}

/// Tests MTP kernels: `nemo_kv_store`, `nemo_mtp_eh_cat`, FP8 MoE MV, and fused unembed argmax.
fn test_mtp_kernels(ctx: &mut TestCtx) {
    // 1. nemo_kv_store: single-state write at pos0=3 (rows=2) + batched write with skip.
    {
        const KV_CAP: usize = 16;
        const KV_ROWS: usize = 2;
        const KV_POS0: usize = 3;
        let mut k_raw = ctx.make_buf(KV_ROWS * NEMO_KV_DIM * core::mem::size_of::<f32>());
        let mut v_raw = ctx.make_buf(KV_ROWS * NEMO_KV_DIM * core::mem::size_of::<f32>());
        let mut k0 = ctx.make_buf(KV_CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>());
        let mut k1 = ctx.make_buf(KV_CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>());
        let mut v0 = ctx.make_buf(KV_CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>());
        let mut v1 = ctx.make_buf(KV_CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>());
        let mut kt = ctx.make_buf(KV_ROWS * core::mem::size_of::<KvTarget>());
        k0.zero();
        k1.zero();
        v0.zero();
        v1.zero();
        for i in 0..KV_ROWS * NEMO_KV_DIM {
            k_raw.as_mut_slice::<f32>(KV_ROWS * NEMO_KV_DIM)[i] = round_bf(ctx.randf());
            v_raw.as_mut_slice::<f32>(KV_ROWS * NEMO_KV_DIM)[i] = round_bf(ctx.randf());
        }
        let qp_single = QkvParam {
            rows: KV_ROWS as u32,
            q_stride: KV_ROWS as u32,
            pos0: KV_POS0 as u32,
            batched: 0,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        let k_kv_store = ctx.kernel(c"nemo_kv_store");
        // SAFETY: Bound buffers cover `KV_CAP` slots and live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_kv_store);
            gpu_bind_buffer(&raw mut cmd, 0, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, k0.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, k1.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, v0.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, v1.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, kt.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const qp_single).cast::<c_void>(),
                core::mem::size_of_val(&qp_single),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (2 * NEMO_KV_HEADS) as u32,
                KV_ROWS as u32,
                1,
                QKV_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }

        let kr = k_raw.as_slice::<f32>(KV_ROWS * NEMO_KV_DIM);
        let vr = v_raw.as_slice::<f32>(KV_ROWS * NEMO_KV_DIM);
        let mut kv_ok = true;
        {
            let k0s = k0.as_slice::<u16>(KV_CAP * NEMO_HEAD_DIM);
            let k1s = k1.as_slice::<u16>(KV_CAP * NEMO_HEAD_DIM);
            let v0s = v0.as_slice::<u16>(KV_CAP * NEMO_HEAD_DIM);
            let v1s = v1.as_slice::<u16>(KV_CAP * NEMO_HEAD_DIM);
            for r in 0..KV_ROWS {
                let p = KV_POS0 + r;
                for d in 0..NEMO_HEAD_DIM {
                    if bf16_to_f32(k0s[p * NEMO_HEAD_DIM + d]) != kr[r * NEMO_KV_DIM + d]
                        || bf16_to_f32(k1s[p * NEMO_HEAD_DIM + d])
                            != kr[r * NEMO_KV_DIM + NEMO_HEAD_DIM + d]
                        || bf16_to_f32(v0s[p * NEMO_HEAD_DIM + d]) != vr[r * NEMO_KV_DIM + d]
                        || bf16_to_f32(v1s[p * NEMO_HEAD_DIM + d])
                            != vr[r * NEMO_KV_DIM + NEMO_HEAD_DIM + d]
                    {
                        kv_ok = false;
                    }
                }
            }
        }
        let kts = kt.as_mut_slice::<KvTarget>(KV_ROWS);
        kts[0] = KvTarget {
            k0: k0.gpu_addr(),
            k1: k1.gpu_addr(),
            v0: v0.gpu_addr(),
            v1: v1.gpu_addr(),
            pos: 9,
            pad: 0,
        };
        kts[1] = KvTarget {
            k0: k0.gpu_addr(),
            k1: k1.gpu_addr(),
            v0: v0.gpu_addr(),
            v1: v1.gpu_addr(),
            pos: KV_SKIP_POS,
            pad: 0,
        };
        let qp_batch = QkvParam {
            rows: KV_ROWS as u32,
            q_stride: KV_ROWS as u32,
            pos0: 0,
            batched: 1,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        // SAFETY: Resident KV addresses in `kt` and bound buffers stay live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_kv_store);
            gpu_bind_buffer(&raw mut cmd, 0, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, k0.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, k1.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, v0.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, v1.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, kt.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const qp_batch).cast::<c_void>(),
                core::mem::size_of_val(&qp_batch),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (2 * NEMO_KV_HEADS) as u32,
                KV_ROWS as u32,
                1,
                QKV_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }
        let k0s = k0.as_slice::<u16>(KV_CAP * NEMO_HEAD_DIM);
        let v1s = v1.as_slice::<u16>(KV_CAP * NEMO_HEAD_DIM);
        for d in 0..NEMO_HEAD_DIM {
            if bf16_to_f32(k0s[9 * NEMO_HEAD_DIM + d]) != kr[d]
                || bf16_to_f32(v1s[9 * NEMO_HEAD_DIM + d]) != vr[NEMO_HEAD_DIM + d]
            {
                kv_ok = false;
            }
        }
        ctx.check(
            kv_ok,
            "nemo_kv_store single-state and batched+skip match CPU",
        );
    }

    // 2. nemo_mtp_eh_cat for use_h0 = 0 and use_h0 = 1.
    {
        const EH_ROWS: usize = 4;
        const EH_DIM: usize = 256;
        let mut emb = ctx.make_buf(EH_ROWS * EH_DIM * core::mem::size_of::<f32>());
        let mut h0 = ctx.make_buf(EH_DIM * core::mem::size_of::<f32>());
        let mut hseq = ctx.make_buf(EH_ROWS * EH_DIM * core::mem::size_of::<f32>());
        let mut ew = ctx.make_buf(EH_DIM * core::mem::size_of::<f32>());
        let mut hw = ctx.make_buf(EH_DIM * core::mem::size_of::<f32>());
        let eh_out = ctx.make_buf(EH_ROWS * 2 * EH_DIM * core::mem::size_of::<f32>());
        for i in 0..EH_ROWS * EH_DIM {
            emb.as_mut_slice::<f32>(EH_ROWS * EH_DIM)[i] = ctx.randf();
            hseq.as_mut_slice::<f32>(EH_ROWS * EH_DIM)[i] = ctx.randf();
        }
        for i in 0..EH_DIM {
            h0.as_mut_slice::<f32>(EH_DIM)[i] = ctx.randf();
            ew.as_mut_slice::<f32>(EH_DIM)[i] = 0.25 + 0.1 * ctx.randf();
            hw.as_mut_slice::<f32>(EH_DIM)[i] = 1.8 + 0.3 * ctx.randf();
        }
        let mut eh_ref = vec![0.0_f32; EH_ROWS * 2 * EH_DIM];
        let k_eh = ctx.kernel(c"nemo_mtp_eh_cat");
        let emb_s = emb.as_slice::<f32>(EH_ROWS * EH_DIM);
        let h0_s = h0.as_slice::<f32>(EH_DIM);
        let hseq_s = hseq.as_slice::<f32>(EH_ROWS * EH_DIM);
        let ew_s = ew.as_slice::<f32>(EH_DIM);
        let hw_s = hw.as_slice::<f32>(EH_DIM);
        for use_h0 in 0..=1u32 {
            let ep = MtpEhParam {
                rows: EH_ROWS as u32,
                dim: EH_DIM as u32,
                use_h0,
                eps: RMS_EPS,
            };
            // SAFETY: Bound buffers match `MtpEhParam` dimensions and live past `gpu_sync`.
            unsafe {
                let mut cmd = gpu_begin(ctx.gpu);
                gpu_select_kernel(&raw mut cmd, k_eh);
                gpu_bind_buffer(&raw mut cmd, 0, emb.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 1, h0.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 2, hseq.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 3, ew.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 4, hw.as_ptr(), 0);
                gpu_bind_buffer(&raw mut cmd, 5, eh_out.as_ptr(), 0);
                gpu_copy_bytes(
                    &raw mut cmd,
                    6,
                    (&raw const ep).cast::<c_void>(),
                    core::mem::size_of_val(&ep),
                );
                gpu_run_kernel(&raw mut cmd, EH_ROWS as u32, 1, 1, ROW_THREADS, 1, 1);
                gpu_commit(&raw mut cmd);
                gpu_sync(ctx.gpu);
            }
            for r in 0..EH_ROWS {
                let er = &emb_s[r * EH_DIM..(r + 1) * EH_DIM];
                let hr = if use_h0 != 0 && r == 0 {
                    h0_s
                } else {
                    let src_r = if use_h0 != 0 { r - 1 } else { r };
                    &hseq_s[src_r * EH_DIM..(src_r + 1) * EH_DIM]
                };
                let sqe = er.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
                let sqh = hr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
                let inve = 1.0 / ((sqe / EH_DIM as f64) as f32 + RMS_EPS).sqrt();
                let invh = 1.0 / ((sqh / EH_DIM as f64) as f32 + RMS_EPS).sqrt();
                for d in 0..EH_DIM {
                    eh_ref[r * 2 * EH_DIM + d] = round_bf(ew_s[d] * (er[d] * inve));
                    eh_ref[r * 2 * EH_DIM + EH_DIM + d] = round_bf(hw_s[d] * (hr[d] * invh));
                }
            }
            let diff = max_abs_diff(eh_out.as_slice::<f32>(EH_ROWS * 2 * EH_DIM), &eh_ref);
            ctx.check(
                diff <= TOL_BF16,
                &format!("nemo_mtp_eh_cat use_h0={use_h0} matches CPU (max={diff:.2e})"),
            );
        }
    }

    // 3. nemo_moe_fp8_up_mv + nemo_moe_fp8_down_mv + nemo_moe_combine_add (8-byte offsets).
    {
        const FDIM: usize = 128;
        const FINTER: usize = 128;
        const FEXPS: usize = 16;
        const FTOPK: usize = 6;
        const FROWS: usize = 2;
        const FNPAIRS: usize = FROWS * FTOPK;
        let fu_bytes = FINTER * FDIM;
        let fd_bytes = FDIM * FINTER;
        let fone = OFF8 + fu_bytes + fd_bytes;
        let mut fpool = ctx.make_buf(FEXPS * fone);
        let mut ftab = ctx.make_buf(FEXPS * core::mem::size_of::<Fp8ExpertRef>());
        let mut fx = ctx.make_buf(FROWS * FDIM * core::mem::size_of::<f32>());
        let mut fsh = ctx.make_buf(FROWS * FDIM * core::mem::size_of::<f32>());
        let mut fcur = ctx.make_buf(FROWS * FDIM * core::mem::size_of::<f32>());
        let mut fptok = ctx.make_buf(FNPAIRS * core::mem::size_of::<c_int>());
        let mut fpw = ctx.make_buf(FNPAIRS * core::mem::size_of::<f32>());
        let mut ftp = ctx.make_buf(FNPAIRS * core::mem::size_of::<c_int>());
        let mut ftiles = ctx.make_buf((FNPAIRS + FEXPS) * core::mem::size_of::<NemoMoeTile>());
        let fh = ctx.make_buf(FNPAIRS * FINTER * core::mem::size_of::<u16>());
        let fyp = ctx.make_buf(FNPAIRS * FDIM * core::mem::size_of::<f32>());

        let fpool_addr = fpool.gpu_addr();
        let mut fsu_raw = [0.0_f32; FEXPS];
        let mut fsd_raw = [0.0_f32; FEXPS];
        for e in 0..FEXPS {
            let base_off = e * fone + OFF8;
            let ga = fpool_addr + base_off as u64;
            for b in fpool.byte_slice_mut(base_off, fu_bytes + fd_bytes) {
                *b = ctx.rand_e4m3(false);
            }
            fsu_raw[e] = 0.002 + 0.001 * ctx.randf().abs();
            fsd_raw[e] = 0.002 + 0.001 * ctx.randf().abs();
            ftab.as_mut_slice::<Fp8ExpertRef>(FEXPS)[e] = Fp8ExpertRef {
                w_up: ga,
                w_down: ga + fu_bytes as u64,
                s_up: fsu_raw[e] * FP8_UNDO,
                s_down: fsd_raw[e] * FP8_UNDO,
            };
        }
        let mut fcur0 = [0.0_f32; FROWS * FDIM];
        for (i, c0) in fcur0.iter_mut().enumerate() {
            fx.as_mut_slice::<f32>(FROWS * FDIM)[i] = round_bf(ctx.randf() * 0.25);
            fsh.as_mut_slice::<f32>(FROWS * FDIM)[i] = round_bf(ctx.randf() * 0.2);
            let cv = round_bf(ctx.randf() * 0.3);
            fcur.as_mut_slice::<f32>(FROWS * FDIM)[i] = cv;
            *c0 = cv;
        }
        let frids: [u32; FNPAIRS] = [0, 1, 2, 3, 4, 5, 0, 1, 6, 7, 8, 9];
        let mut frw = [0.0_f32; FNPAIRS];
        for v in &mut frw {
            *v = 0.3 + 0.2 * ctx.randf().abs();
        }
        // SAFETY: Output slices are sized for `FNPAIRS` pairs and `FNPAIRS + FEXPS` tiles.
        let fntiles = unsafe {
            nemotron_group_expert_tiles(
                frids.as_ptr(),
                frw.as_ptr(),
                FROWS as c_int,
                MOE_MM_TILE,
                fptok.as_mut_slice::<c_int>(FNPAIRS).as_mut_ptr(),
                fpw.as_mut_slice::<f32>(FNPAIRS).as_mut_ptr(),
                ftp.as_mut_slice::<c_int>(FNPAIRS).as_mut_ptr(),
                ftiles
                    .as_mut_slice::<NemoMoeTile>(FNPAIRS + FEXPS)
                    .as_mut_ptr(),
            )
        };
        let fmp_up = MoeParam {
            n: FINTER as u32,
            k: FDIM as u32,
            npairs: FNPAIRS as u32,
            ntiles: fntiles as u32,
        };
        let fmp_dn = MoeParam {
            n: FDIM as u32,
            k: FINTER as u32,
            npairs: FNPAIRS as u32,
            ntiles: fntiles as u32,
        };
        let fmcp = MoeCombineParam {
            rows: FROWS as u32,
            dim: FDIM as u32,
            topk: FTOPK as u32,
        };
        let k_fup = ctx.kernel(c"nemo_moe_fp8_up_mv");
        let k_fdn = ctx.kernel(c"nemo_moe_fp8_down_mv");
        let k_comb = ctx.kernel(c"nemo_moe_combine_add");
        // SAFETY: Resident FP8 expert pool and bound buffers remain live through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_fup);
            gpu_bind_buffer(&raw mut cmd, 0, ftab.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, fx.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, fptok.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, ftiles.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fh.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const fmp_up).cast::<c_void>(),
                core::mem::size_of_val(&fmp_up),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (FINTER as u32).div_ceil(32),
                fntiles as u32,
                1,
                MOE_MV_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_fdn);
            gpu_bind_buffer(&raw mut cmd, 0, ftab.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, fh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, fpw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, ftiles.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fyp.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                5,
                (&raw const fmp_dn).cast::<c_void>(),
                core::mem::size_of_val(&fmp_dn),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (FDIM as u32).div_ceil(32),
                fntiles as u32,
                1,
                MOE_MV_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_comb);
            gpu_bind_buffer(&raw mut cmd, 0, fyp.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, ftp.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, fsh.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, fcur.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                4,
                (&raw const fmcp).cast::<c_void>(),
                core::mem::size_of_val(&fmcp),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (FDIM as u32).div_ceil(MOE_COMBINE_THREADS),
                FROWS as u32,
                1,
                MOE_COMBINE_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }

        let fx_s = fx.as_slice::<f32>(FROWS * FDIM);
        let fsh_s = fsh.as_slice::<f32>(FROWS * FDIM);
        let mut fref = [0.0_f32; FROWS * FDIM];
        for r in 0..FROWS {
            let mut routed = [0.0_f32; FDIM];
            for k in 0..FTOPK {
                let e = frids[r * FTOPK + k] as usize;
                let rw_val = frw[r * FTOPK + k];
                let bp = fpool.byte_slice(e * fone + OFF8, fu_bytes + fd_bytes);
                let wu = &bp[..fu_bytes];
                let wd = &bp[fu_bytes..];
                let mut hv = [0.0_f32; FINTER];
                for (o, hslot) in hv.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for c in 0..FDIM {
                        acc += f64::from(fx_s[r * FDIM + c])
                            * f64::from(e4m3_to_f32(wu[o * FDIM + c]));
                    }
                    *hslot = round_bf(relu2f(round_bf((acc * f64::from(fsu_raw[e])) as f32)));
                }
                for (o, rslot) in routed.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (c, &hval) in hv.iter().enumerate() {
                        acc += f64::from(hval) * f64::from(e4m3_to_f32(wd[o * FINTER + c]));
                    }
                    *rslot += round_bf((acc * f64::from(fsd_raw[e])) as f32) * rw_val;
                }
            }
            for d in 0..FDIM {
                let moe = round_bf(round_bf(routed[d]) + fsh_s[r * FDIM + d]);
                fref[r * FDIM + d] = round_bf(fcur0[r * FDIM + d] + moe);
            }
        }
        let fdiff = max_rel_diff(fcur.as_slice::<f32>(FROWS * FDIM), &fref);
        ctx.check(
            fdiff <= TOL_REL_BF16,
            &format!(
                "nemo_moe_fp8_up_mv + down_mv (off=8) + combine_add matches CPU (rel={fdiff:.2e})"
            ),
        );
    }

    // 4. nemo_unembed_argmax_part + nemo_unembed_argmax_final (tie breaks to lowest index).
    {
        const UVOCAB: usize = 1005;
        const UK: usize = 256;
        const TIE_LOW: usize = 317;
        const TIE_HIGH: usize = 829;
        let unparts = (UVOCAB as u32).div_ceil(32);
        let mut uw = ctx.make_buf(UVOCAB * UK * core::mem::size_of::<u16>());
        let mut ux = ctx.make_buf(UK * core::mem::size_of::<f32>());
        let uparts = ctx.make_buf(unparts as usize * core::mem::size_of::<ArgmaxPair>());
        let utok = ctx.make_buf(core::mem::size_of::<i32>());

        for v in uw.as_mut_slice::<u16>(UVOCAB * UK) {
            *v = f32_to_bf16(ctx.randf() * 0.25);
        }
        for v in ux.as_mut_slice::<f32>(UK) {
            *v = round_bf(0.2 + 0.1 * ctx.randf().abs());
        }
        let big = f32_to_bf16(2.0);
        let uwp = uw.as_mut_slice::<u16>(UVOCAB * UK);
        uwp[TIE_LOW * UK..(TIE_LOW + 1) * UK].fill(big);
        uwp[TIE_HIGH * UK..(TIE_HIGH + 1) * UK].fill(big);

        let up = UnembedParam {
            vocab: UVOCAB as u32,
            k: UK as u32,
        };
        let k_part = ctx.kernel(c"nemo_unembed_argmax_part");
        let k_final = ctx.kernel(c"nemo_unembed_argmax_final");
        // SAFETY: Bound buffers cover `UVOCAB * UK` and `unparts` entries through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_part);
            gpu_bind_buffer(&raw mut cmd, 0, uw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, ux.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, uparts.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                3,
                (&raw const up).cast::<c_void>(),
                core::mem::size_of_val(&up),
            );
            gpu_run_kernel(&raw mut cmd, unparts, 1, 1, FP8_MV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_final);
            gpu_bind_buffer(&raw mut cmd, 0, uparts.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, utok.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const unparts).cast::<c_void>(),
                core::mem::size_of_val(&unparts),
            );
            gpu_run_kernel(&raw mut cmd, 1, 1, 1, ROW_THREADS, 1, 1);
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }

        let got_tok = utok.as_slice::<i32>(1)[0];
        ctx.check(
            got_tok == TIE_LOW as i32,
            &format!(
                "nemo_unembed_argmax selects first-maximum winner (got={got_tok} expect={TIE_LOW})"
            ),
        );
    }
}

/// Tests paged NoPE GQA 32/2 attention across the 256-token page boundary against flat kernels.
fn test_paged_attention(ctx: &mut TestCtx) {
    const C1: usize = 190;
    const C2: usize = 115;
    const PREFIX: usize = C1 + C2;
    const EXTRA: usize = 2;
    const TOT: usize = PREFIX + EXTRA;
    const CAP: usize = 512;
    const NB: usize = 2;
    const NPARTS: u32 = 4;
    const PART_STRIDE: u32 = 4;
    const LAYERS: usize = 2;
    const LAYER_IDX: usize = 1;

    let slice_bytes = NEMO_KV_PAGE_TOKENS * NEMO_HEAD_DIM * core::mem::size_of::<u16>();
    let growth = StateGrowthPolicy {
        start_cap: 4,
        factor: 2,
        max_step: 16,
        align: 4,
        max_cap: 64,
    };
    let layout = kv_page_layout_init(
        NEMO_KV_PAGE_TOKENS as c_int,
        slice_bytes,
        (LAYERS * NEMO_KV_SLICES_PER_LAYER) as c_int,
        growth,
    );
    let backend = kv_page_backend_gpu(ctx.gpu, ctx.work);
    let kv_base_off = (LAYER_IDX * NEMO_KV_SLICES_PER_LAYER * slice_bytes) as u64;

    let mut pt = [KvPageTable::default(), KvPageTable::default()];
    for table in &mut pt {
        // SAFETY: `table` is valid writable memory and `layout` is initialized.
        unsafe { kv_page_table_init(table, backend, &raw const layout) };
    }
    // SAFETY: `pt[0]` is initialized with the live GPU backend.
    let prep0 = unsafe { kv_page_table_prepare_write(&raw mut pt[0], 0, PREFIX as c_int) };
    ctx.check(
        prep0 != 0,
        "allocate paged KV for Nemotron prefix across page boundary",
    );

    let flat_bytes = CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>();
    let mut fk0 = Vec::with_capacity(NB);
    let mut fk1 = Vec::with_capacity(NB);
    let mut fv0 = Vec::with_capacity(NB);
    let mut fv1 = Vec::with_capacity(NB);
    let mut q_all = vec![vec![0.0_f32; TOT * NEMO_Q_DIM]; NB];
    let mut k_all = vec![vec![0.0_f32; TOT * NEMO_KV_DIM]; NB];
    let mut v_all = vec![vec![0.0_f32; TOT * NEMO_KV_DIM]; NB];
    for b in 0..NB {
        let mut bk0 = ctx.make_buf(flat_bytes);
        let mut bk1 = ctx.make_buf(flat_bytes);
        let mut bv0 = ctx.make_buf(flat_bytes);
        let mut bv1 = ctx.make_buf(flat_bytes);
        bk0.zero();
        bk1.zero();
        bv0.zero();
        bv1.zero();
        fk0.push(bk0);
        fk1.push(bk1);
        fv0.push(bv0);
        fv1.push(bv1);
        for v in &mut q_all[b] {
            *v = round_bf(ctx.randf() * 0.4);
        }
        for i in 0..TOT * NEMO_KV_DIM {
            k_all[b][i] = round_bf(ctx.randf() * 0.4);
            v_all[b][i] = round_bf(ctx.randf() * 0.4);
        }
    }
    // Branch 1 shares prefix [0, PREFIX) with branch 0 and diverges afterward.
    let (q0, q1) = q_all.split_at_mut(1);
    q1[0][..PREFIX * NEMO_Q_DIM].copy_from_slice(&q0[0][..PREFIX * NEMO_Q_DIM]);
    let (ka0, ka1) = k_all.split_at_mut(1);
    ka1[0][..PREFIX * NEMO_KV_DIM].copy_from_slice(&ka0[0][..PREFIX * NEMO_KV_DIM]);
    let (va0, va1) = v_all.split_at_mut(1);
    va1[0][..PREFIX * NEMO_KV_DIM].copy_from_slice(&va0[0][..PREFIX * NEMO_KV_DIM]);

    let mut q_raw = ctx.make_buf(CAP * NEMO_Q_DIM * core::mem::size_of::<f32>());
    let mut k_raw = ctx.make_buf(CAP * NEMO_KV_DIM * core::mem::size_of::<f32>());
    let mut v_raw = ctx.make_buf(CAP * NEMO_KV_DIM * core::mem::size_of::<f32>());
    let q_hm = ctx.make_buf(NEMO_HEADS * CAP * NEMO_HEAD_DIM * core::mem::size_of::<u16>());
    let out_flat = ctx.make_buf(CAP * NEMO_Q_DIM * core::mem::size_of::<f32>());
    let out_paged = ctx.make_buf(CAP * NEMO_Q_DIM * core::mem::size_of::<f32>());
    let part = ctx.make_buf(
        NB * NEMO_HEADS * PART_STRIDE as usize * (NEMO_HEAD_DIM + 2) * core::mem::size_of::<f32>(),
    );
    let mut kt_flat = ctx.make_buf(NB * core::mem::size_of::<KvTarget>());
    let mut kt_paged = ctx.make_buf(NB * core::mem::size_of::<KvTarget>());

    let k_store = ctx.kernel(c"nemo_qkv_store");
    let k_kv = ctx.kernel(c"nemo_kv_store");
    let k_pre = ctx.kernel(c"nemo_attend_prefill");
    let k_part = ctx.kernel(c"nemo_attend_part");
    let k_comb = ctx.kernel(c"nemo_attend_combine");

    // 1. Chunked causal prefill across page boundary 256 (190 + 115 = 305).
    let mut pre_diff = 0.0_f32;
    let mut pos0 = 0usize;
    for rows in [C1, C2] {
        let qs = rows.div_ceil(64) * 64;
        q_raw
            .as_mut_slice::<f32>(rows * NEMO_Q_DIM)
            .copy_from_slice(&q_all[0][pos0 * NEMO_Q_DIM..(pos0 + rows) * NEMO_Q_DIM]);
        k_raw
            .as_mut_slice::<f32>(rows * NEMO_KV_DIM)
            .copy_from_slice(&k_all[0][pos0 * NEMO_KV_DIM..(pos0 + rows) * NEMO_KV_DIM]);
        v_raw
            .as_mut_slice::<f32>(rows * NEMO_KV_DIM)
            .copy_from_slice(&v_all[0][pos0 * NEMO_KV_DIM..(pos0 + rows) * NEMO_KV_DIM]);
        let qf = QkvParam {
            rows: rows as u32,
            q_stride: qs as u32,
            pos0: pos0 as u32,
            batched: 0,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        let af = AttnPrefillParam {
            rows: rows as u32,
            q_stride: qs as u32,
            pos0: pos0 as u32,
            kv_cap: CAP as u32,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        let qp = QkvParam {
            rows: rows as u32,
            q_stride: qs as u32,
            pos0: pos0 as u32,
            batched: 0,
            kv_base_off,
            slice_bytes: slice_bytes as u32,
            page_shift: layout.page_shift,
        };
        let ap = AttnPrefillParam {
            rows: rows as u32,
            q_stride: qs as u32,
            pos0: pos0 as u32,
            kv_cap: (pt[0].npages as usize * NEMO_KV_PAGE_TOKENS) as u32,
            kv_base_off,
            slice_bytes: slice_bytes as u32,
            page_shift: layout.page_shift,
        };
        // SAFETY: Both flat and paged buffers cover `pos0 + rows` and stay live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_store);
            gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fk0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, fk1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, fv0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 7, fv1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 8, kt_flat.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                9,
                (&raw const qf).cast::<c_void>(),
                core::mem::size_of_val(&qf),
            );
            gpu_run_kernel(&raw mut cmd, 36, qs as u32, 1, QKV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_pre);
            gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, fk0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, fk1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, fv0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fv1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, out_flat.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                6,
                (&raw const af).cast::<c_void>(),
                core::mem::size_of_val(&af),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (qs / 64) as u32,
                NEMO_HEADS as u32,
                1,
                PREFILL_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_store);
            gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 8, kt_paged.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                9,
                (&raw const qp).cast::<c_void>(),
                core::mem::size_of_val(&qp),
            );
            gpu_run_kernel(&raw mut cmd, 36, qs as u32, 1, QKV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_pre);
            gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 5, out_paged.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                6,
                (&raw const ap).cast::<c_void>(),
                core::mem::size_of_val(&ap),
            );
            gpu_run_kernel(
                &raw mut cmd,
                (qs / 64) as u32,
                NEMO_HEADS as u32,
                1,
                PREFILL_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }
        let d = max_abs_diff(
            out_paged.as_slice::<f32>(rows * NEMO_Q_DIM),
            out_flat.as_slice::<f32>(rows * NEMO_Q_DIM),
        );
        if d > pre_diff {
            pre_diff = d;
        }
        pos0 += rows;
    }
    ctx.check(
        pre_diff == 0.0,
        &format!(
            "paged nemo_attend_prefill matches flat across 256-token boundary (max={pre_diff:.2e})"
        ),
    );

    // 2. Fork branch 1 from branch 0 at PREFIX (page 0 shared, page 1 copied).
    // SAFETY: `pt[0]` and `pt[1]` are distinct initialized tables.
    let forked = unsafe { kv_page_table_fork(&raw mut pt[1], &raw const pt[0], PREFIX as c_int) };
    ctx.check(forked != 0, "fork Nemotron paged KV at 305 tokens");
    // SAFETY: After forking `PREFIX = 305` tokens across 256-token pages, pages 0 and 1 exist.
    let cow_ok = unsafe {
        let p0_0 = *pt[0].pages;
        let p1_0 = *pt[1].pages;
        let p0_1 = *pt[0].pages.add(1);
        let p1_1 = *pt[1].pages.add(1);
        ptr::eq(p0_0, p1_0) && (*p0_0).refs == 2 && !ptr::eq(p0_1, p1_1) && (*p1_1).refs == 1
    };
    ctx.check(
        cow_ok,
        "Nemotron fork shares full prefix page 0 and copies partial page 1",
    );
    let prefix_kv_bytes = PREFIX * NEMO_HEAD_DIM * core::mem::size_of::<u16>();
    for pair in [&mut fk0, &mut fk1, &mut fv0, &mut fv1] {
        let (first, second) = pair.split_at_mut(1);
        second[0]
            .byte_slice_mut(0, prefix_kv_bytes)
            .copy_from_slice(first[0].byte_slice(0, prefix_kv_bytes));
    }

    // 3. Single-state paged FlashDecoding on branch 0 at pos = PREFIX.
    // SAFETY: `pt[0]` is a live page table.
    let prep_dec1 = unsafe { kv_page_table_prepare_write(&raw mut pt[0], PREFIX as c_int, 1) };
    ctx.check(prep_dec1 != 0, "prepare write for single-state decode");
    q_raw
        .as_mut_slice::<f32>(NEMO_Q_DIM)
        .copy_from_slice(&q_all[0][PREFIX * NEMO_Q_DIM..(PREFIX + 1) * NEMO_Q_DIM]);
    k_raw
        .as_mut_slice::<f32>(NEMO_KV_DIM)
        .copy_from_slice(&k_all[0][PREFIX * NEMO_KV_DIM..(PREFIX + 1) * NEMO_KV_DIM]);
    v_raw
        .as_mut_slice::<f32>(NEMO_KV_DIM)
        .copy_from_slice(&v_all[0][PREFIX * NEMO_KV_DIM..(PREFIX + 1) * NEMO_KV_DIM]);
    {
        let qf = QkvParam {
            rows: 1,
            q_stride: 1,
            pos0: PREFIX as u32,
            batched: 0,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        let df = AttnDecodeParam {
            rows: 1,
            q_stride: 1,
            pos0: PREFIX as u32,
            nparts: NPARTS,
            part_stride: PART_STRIDE,
            batched: 0,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        let qp = QkvParam {
            rows: 1,
            q_stride: 1,
            pos0: PREFIX as u32,
            batched: 0,
            kv_base_off,
            slice_bytes: slice_bytes as u32,
            page_shift: layout.page_shift,
        };
        let dp = AttnDecodeParam {
            rows: 1,
            q_stride: 1,
            pos0: PREFIX as u32,
            nparts: NPARTS,
            part_stride: PART_STRIDE,
            batched: 0,
            kv_base_off,
            slice_bytes: slice_bytes as u32,
            page_shift: layout.page_shift,
        };
        // SAFETY: Flat and paged buffers cover position `PREFIX` and live past `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_store);
            gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fk0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, fk1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, fv0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 7, fv1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 8, kt_flat.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                9,
                (&raw const qf).cast::<c_void>(),
                core::mem::size_of_val(&qf),
            );
            gpu_run_kernel(&raw mut cmd, 36, 1, 1, QKV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_part);
            gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, fk0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, fk1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, fv0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fv1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, kt_flat.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, part.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const df).cast::<c_void>(),
                core::mem::size_of_val(&df),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_KV_HEADS as u32,
                NPARTS,
                1,
                DECODE_PART_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_comb);
            gpu_bind_buffer(&raw mut cmd, 0, part.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, out_flat.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const df).cast::<c_void>(),
                core::mem::size_of_val(&df),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_HEADS as u32,
                1,
                1,
                DECODE_COMBINE_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_store);
            gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 8, kt_paged.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                9,
                (&raw const qp).cast::<c_void>(),
                core::mem::size_of_val(&qp),
            );
            gpu_run_kernel(&raw mut cmd, 36, 1, 1, QKV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_part);
            gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 5, kt_paged.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, part.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const dp).cast::<c_void>(),
                core::mem::size_of_val(&dp),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_KV_HEADS as u32,
                NPARTS,
                1,
                DECODE_PART_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_comb);
            gpu_bind_buffer(&raw mut cmd, 0, part.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, out_paged.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const dp).cast::<c_void>(),
                core::mem::size_of_val(&dp),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_HEADS as u32,
                1,
                1,
                DECODE_COMBINE_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }
    }
    let dec1_diff = max_abs_diff(
        out_paged.as_slice::<f32>(NEMO_Q_DIM),
        out_flat.as_slice::<f32>(NEMO_Q_DIM),
    );
    ctx.check(
        dec1_diff == 0.0,
        &format!("paged single-state FlashDecoding matches flat (max={dec1_diff:.2e})"),
    );

    // 4. Batched 2-state decode at differing positions (PREFIX + 1 vs PREFIX).
    let bpos: [usize; NB] = [PREFIX + 1, PREFIX];
    for (b, &bp) in bpos.iter().enumerate() {
        // SAFETY: `pt[b]` is a live page table.
        let prep_b = unsafe { kv_page_table_prepare_write(&raw mut pt[b], bp as c_int, 1) };
        ctx.check(prep_b != 0, "prepare write for batched decode");
        kt_flat.as_mut_slice::<KvTarget>(NB)[b] = KvTarget {
            k0: fk0[b].gpu_addr(),
            k1: fk1[b].gpu_addr(),
            v0: fv0[b].gpu_addr(),
            v1: fv1[b].gpu_addr(),
            pos: bp as u32,
            pad: 0,
        };
        kt_paged.as_mut_slice::<KvTarget>(NB)[b] = KvTarget {
            k0: pt[b].gpu_addrs.address + u64::from(pt[b].gpu_addrs.off),
            k1: 0,
            v0: 0,
            v1: 0,
            pos: bp as u32,
            pad: 0,
        };
        q_raw.as_mut_slice::<f32>(NB * NEMO_Q_DIM)[b * NEMO_Q_DIM..(b + 1) * NEMO_Q_DIM]
            .copy_from_slice(&q_all[b][bp * NEMO_Q_DIM..(bp + 1) * NEMO_Q_DIM]);
        k_raw.as_mut_slice::<f32>(NB * NEMO_KV_DIM)[b * NEMO_KV_DIM..(b + 1) * NEMO_KV_DIM]
            .copy_from_slice(&k_all[b][bp * NEMO_KV_DIM..(bp + 1) * NEMO_KV_DIM]);
        v_raw.as_mut_slice::<f32>(NB * NEMO_KV_DIM)[b * NEMO_KV_DIM..(b + 1) * NEMO_KV_DIM]
            .copy_from_slice(&v_all[b][bp * NEMO_KV_DIM..(bp + 1) * NEMO_KV_DIM]);
    }
    {
        let qf = QkvParam {
            rows: NB as u32,
            q_stride: NB as u32,
            pos0: 0,
            batched: 1,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        let df = AttnDecodeParam {
            rows: NB as u32,
            q_stride: NB as u32,
            pos0: 0,
            nparts: NPARTS,
            part_stride: PART_STRIDE,
            batched: 1,
            kv_base_off: 0,
            slice_bytes: 0,
            page_shift: 0,
        };
        let qp = QkvParam {
            rows: NB as u32,
            q_stride: NB as u32,
            pos0: 0,
            batched: 1,
            kv_base_off,
            slice_bytes: slice_bytes as u32,
            page_shift: layout.page_shift,
        };
        let dp = AttnDecodeParam {
            rows: NB as u32,
            q_stride: NB as u32,
            pos0: 0,
            nparts: NPARTS,
            part_stride: PART_STRIDE,
            batched: 1,
            kv_base_off,
            slice_bytes: slice_bytes as u32,
            page_shift: layout.page_shift,
        };
        // SAFETY: Resident flat and paged branch tables remain live through `gpu_sync`.
        unsafe {
            let mut cmd = gpu_begin(ctx.gpu);
            gpu_select_kernel(&raw mut cmd, k_store);
            gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fk0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, fk1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, fv0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 7, fv1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 8, kt_flat.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                9,
                (&raw const qf).cast::<c_void>(),
                core::mem::size_of_val(&qf),
            );
            gpu_run_kernel(&raw mut cmd, 36, NB as u32, 1, QKV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_part);
            gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, fk0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, fk1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, fv0[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, fv1[0].as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 5, kt_flat.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, part.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const df).cast::<c_void>(),
                core::mem::size_of_val(&df),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_KV_HEADS as u32,
                NPARTS,
                NB as u32,
                DECODE_PART_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_comb);
            gpu_bind_buffer(&raw mut cmd, 0, part.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, out_flat.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const df).cast::<c_void>(),
                core::mem::size_of_val(&df),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_HEADS as u32,
                NB as u32,
                1,
                DECODE_COMBINE_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_store);
            gpu_bind_buffer(&raw mut cmd, 0, q_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, k_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 2, v_raw.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 3, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 5, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 6, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 7, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 8, kt_paged.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                9,
                (&raw const qp).cast::<c_void>(),
                core::mem::size_of_val(&qp),
            );
            gpu_run_kernel(&raw mut cmd, 36, NB as u32, 1, QKV_THREADS, 1, 1);

            gpu_select_kernel(&raw mut cmd, k_part);
            gpu_bind_buffer(&raw mut cmd, 0, q_hm.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 2, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 3, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 4, &raw const pt[0].gpu_addrs, 0);
            gpu_bind_buffer(&raw mut cmd, 5, kt_paged.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 6, part.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                7,
                (&raw const dp).cast::<c_void>(),
                core::mem::size_of_val(&dp),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_KV_HEADS as u32,
                NPARTS,
                NB as u32,
                DECODE_PART_THREADS,
                1,
                1,
            );

            gpu_select_kernel(&raw mut cmd, k_comb);
            gpu_bind_buffer(&raw mut cmd, 0, part.as_ptr(), 0);
            gpu_bind_buffer(&raw mut cmd, 1, out_paged.as_ptr(), 0);
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                (&raw const dp).cast::<c_void>(),
                core::mem::size_of_val(&dp),
            );
            gpu_run_kernel(
                &raw mut cmd,
                NEMO_HEADS as u32,
                NB as u32,
                1,
                DECODE_COMBINE_THREADS,
                1,
                1,
            );
            gpu_commit(&raw mut cmd);
            gpu_sync(ctx.gpu);
        }
    }
    let decb_diff = max_abs_diff(
        out_paged.as_slice::<f32>(NB * NEMO_Q_DIM),
        out_flat.as_slice::<f32>(NB * NEMO_Q_DIM),
    );
    ctx.check(
        decb_diff == 0.0,
        &format!("paged batched FlashDecoding matches flat on CoW branches (max={decb_diff:.2e})"),
    );

    // 5. Paged nemo_kv_store (layer 0, batched with KV_SKIP_POS on row 1).
    let target_pos = NEMO_KV_PAGE_TOKENS as u32 + 7;
    let ktp = kt_paged.as_mut_slice::<KvTarget>(NB);
    ktp[0] = KvTarget {
        k0: pt[0].gpu_addrs.address + u64::from(pt[0].gpu_addrs.off),
        k1: 0,
        v0: 0,
        v1: 0,
        pos: target_pos,
        pad: 0,
    };
    ktp[1] = KvTarget {
        k0: pt[1].gpu_addrs.address + u64::from(pt[1].gpu_addrs.off),
        k1: 0,
        v0: 0,
        v1: 0,
        pos: KV_SKIP_POS,
        pad: 0,
    };
    let qp_kv = QkvParam {
        rows: NB as u32,
        q_stride: NB as u32,
        pos0: 0,
        batched: 1,
        kv_base_off: 0,
        slice_bytes: slice_bytes as u32,
        page_shift: layout.page_shift,
    };
    // SAFETY: Page 1 of both branches holds at least `4 * slice_bytes` bytes.
    unsafe {
        let p1_buf = (*(*pt[1].pages.add(1))).buf.ptr;
        ptr::write_bytes(p1_buf, 0, slice_bytes * 4);
        let mut cmd = gpu_begin(ctx.gpu);
        gpu_select_kernel(&raw mut cmd, k_kv);
        gpu_bind_buffer(&raw mut cmd, 0, k_raw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 1, v_raw.as_ptr(), 0);
        gpu_bind_buffer(&raw mut cmd, 2, &raw const pt[0].gpu_addrs, 0);
        gpu_bind_buffer(&raw mut cmd, 3, &raw const pt[0].gpu_addrs, 0);
        gpu_bind_buffer(&raw mut cmd, 4, &raw const pt[0].gpu_addrs, 0);
        gpu_bind_buffer(&raw mut cmd, 5, &raw const pt[0].gpu_addrs, 0);
        gpu_bind_buffer(&raw mut cmd, 6, kt_paged.as_ptr(), 0);
        gpu_copy_bytes(
            &raw mut cmd,
            7,
            (&raw const qp_kv).cast::<c_void>(),
            core::mem::size_of_val(&qp_kv),
        );
        gpu_run_kernel(
            &raw mut cmd,
            (2 * NEMO_KV_HEADS) as u32,
            NB as u32,
            1,
            QKV_THREADS,
            1,
            1,
        );
        gpu_commit(&raw mut cmd);
        gpu_sync(ctx.gpu);
    }

    let mut pkv_ok = true;
    let slot_idx = (target_pos as usize) & (NEMO_KV_PAGE_TOKENS - 1);
    let kr = k_raw.as_slice::<f32>(NEMO_KV_DIM);
    let vr = v_raw.as_slice::<f32>(NEMO_KV_DIM);
    let slice_u16 = slice_bytes / core::mem::size_of::<u16>();
    // SAFETY: Page 1 buffers are page-aligned unified memory containing 4 uniform slices.
    let (p0_s, p1_s) = unsafe {
        let p0 = (*(*pt[0].pages.add(1))).buf.ptr.cast::<u16>();
        let p1 = (*(*pt[1].pages.add(1))).buf.ptr.cast::<u16>();
        (
            core::slice::from_raw_parts(p0, slice_u16 * 4),
            core::slice::from_raw_parts(p1, slice_u16),
        )
    };
    for d in 0..NEMO_HEAD_DIM {
        let off = slot_idx * NEMO_HEAD_DIM + d;
        let k0v = p0_s[off];
        let k1v = p0_s[slice_u16 + off];
        let v0v = p0_s[2 * slice_u16 + off];
        let v1v = p0_s[3 * slice_u16 + off];
        if bf16_to_f32(k0v) != kr[d]
            || bf16_to_f32(k1v) != kr[NEMO_HEAD_DIM + d]
            || bf16_to_f32(v0v) != vr[d]
            || bf16_to_f32(v1v) != vr[NEMO_HEAD_DIM + d]
            || p1_s[off] != 0
        {
            pkv_ok = false;
        }
    }
    ctx.check(pkv_ok, "paged nemo_kv_store batched+skip matches CPU");

    for table in &mut pt {
        // SAFETY: Releases all page buffers and address table owned by `table`.
        unsafe { kv_page_table_free(table) };
    }
}

/// Runs all Nemotron backbone, Mamba-2, attention, paged KV, MoE, and MTP Metal kernel checks.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_nemotron() {
    let mem = memory_new();
    let mut account = MemoryAccount::default();
    let mut work = MemorySlot::default();
    // SAFETY: Initializes a fresh test memory account, workspace slot, and Metal GPU handle.
    let gpu = unsafe {
        memory_account_init(
            mem,
            &raw mut account,
            c"nemotron-gpu-test".as_ptr(),
            u64::MAX,
        );
        memory_slot_init(
            &raw mut work,
            &raw mut account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"test work".as_ptr(),
            None,
            ptr::null_mut(),
        );
        work.automatic = 1;
        let mut len = 0usize;
        let src = kernel_library_source(&raw mut len);
        gpu_new(src, len)
    };

    let mut ctx = TestCtx {
        gpu,
        work: &raw mut work,
        rng_state: 0x243F_6A88_85A3_08D3,
        failures: 0,
    };

    test_embed_and_norm(&mut ctx);
    test_fp8_linear(&mut ctx);
    test_nvfp4_linear(&mut ctx);
    test_mamba2(&mut ctx);
    test_nope_attention(&mut ctx);
    test_paged_attention(&mut ctx);
    test_moe_pipeline(&mut ctx);
    test_mtp_kernels(&mut ctx);

    let failures = ctx.failures;
    // SAFETY: All test GPU buffers and page tables are freed; drain deferred releases.
    unsafe {
        gpu_return_freed_memory(gpu);
        memory_slot_remove(&raw mut work);
        memory_free(mem);
    }
    assert_eq!(failures, 0, "nemotron: {failures} check(s) failed");
}
