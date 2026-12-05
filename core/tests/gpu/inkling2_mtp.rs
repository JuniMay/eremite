//! GPU kernel integration tests for `core/kernels/inkling2_mtp.metal`.

use core::ffi::{CStr, c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::slice;

use eremite_core::engine::kv_pages::{
    KvPageLayout, KvPageTable, kv_page_backend_gpu, kv_page_layout_init, kv_page_table_free,
    kv_page_table_init, kv_page_table_prepare_write,
};
use eremite_core::engine::state_growth::StateGrowthPolicy;
use eremite_core::gpu::{
    Buf, Gpu, GpuCommandBuffer, gpu_alloc, gpu_begin, gpu_bind_buffer, gpu_commit,
    gpu_commit_residency, gpu_copy_bytes, gpu_find_kernel, gpu_free, gpu_new,
    gpu_return_freed_memory, gpu_run_kernel, gpu_select_kernel, gpu_set_resident, gpu_sync,
};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{Memory, MemorySlot, memory_free, memory_new, memory_shared};
use eremite_core::model::inkling2::{
    INK2_DIM, INK2_FP8_KV_ROW_BYTES, INK2_FP8_KV_SCALES_OFF, INK2_GQA, INK2_HEAD_DIM, INK2_HEADS,
    INK2_KV_DIM, INK2_KV_HEADS, INK2_MTP_BLOCK_SIZE, INK2_MTP_MARKOV_RANK, INK2_MTP_RNN_IN,
    INK2_MTP_RNN_OUT, INK2_Q_DIM,
};

/// RMSNorm epsilon matching `mtp_config` in `config.json`.
const TEST_EPS: f32 = 1e-6;
/// NeoX split-half RoPE base frequency for MTP attention layers.
const TEST_ROPE_THETA: f32 = 1_000_000.0;
/// Max-error tolerance for FP32 MTP kernel outputs.
const TOL_F32: f32 = 2e-5;
/// Max-error tolerance for BF16-stored MTP kernel outputs.
const TOL_BF16: f32 = 2e-2;
/// Max-diff tolerance verifying paged global KV equals flat global KV.
const TOL_PAGED: f32 = 1e-6;
/// Relative quantization tolerance for FP8 E4M3 KV packing across wide scales.
const TOL_FP8_REL: f32 = 0.07;
/// Bit shift between BF16 and the upper 16 bits of an IEEE-754 binary32 word.
const BF16_SHIFT: u32 = 16;
/// Rounding tie constant for FP32-to-BF16 round-to-nearest-even conversion.
const BF16_HALF: u32 = 0x7fff;
/// Maximum finite magnitude representable in FP8 E4M3FN.
const FP8_MAX_VAL: f32 = 448.0;
/// Scale multiplier lifting FP8 per-head KV scales into normal FP16 range.
const FP8_SCALE_FACTOR: f32 = 256.0;
/// Smallest positive normal IEEE-754 binary16 value (`2^-14`).
const FP16_MIN_NORM: f32 = 1.0 / 16_384.0;
/// Largest finite IEEE-754 binary16 value.
const FP16_MAX_VAL: f32 = 65_504.0;
/// IEEE-754 binary32 exponent bias.
const F32_EXP_BIAS: i32 = 127;
/// Bit shift of the IEEE-754 binary32 exponent field.
const F32_EXP_SHIFT: u32 = 23;
/// Final vocabulary logit softcap bound used during greedy draft argmax.
const LOGIT_CAP: f32 = 30.0;
/// Threads per threadgroup for row-wise normalization and fusion kernels.
const ROW_THREADS: u32 = 256;
/// Threads per threadgroup for per-head KV and QK prep kernels.
const HEAD_THREADS: u32 = 64;
/// Threads per threadgroup for FlashDecoding partial attention kernels.
const ATTEND_THREADS: u32 = 128;
/// Threads per threadgroup for FlashDecoding combine kernels.
const COMBINE_THREADS: u32 = 32;
/// Threads per threadgroup for elementwise MTP kernels.
const ELEM_THREADS: u32 = 256;
/// Number of hidden taps fused by `ink2_mtp_fuse_norm`.
const TAP_COUNT: usize = 4;
/// Vocabulary rows processed per partial unembed argmax threadgroup.
const ARGMAX_PART_ROWS: u32 = 32;
/// Output rows per threadgroup for `ink2_mtp_build_markov_unembed` and RNN projections.
const FAST_ROW_TILE: u32 = 16;
/// Threads per threadgroup for `ink2_mtp_build_markov_unembed`.
const BUILD_THREADS: u32 = 128;
/// Hidden width as `usize`.
const DIM: usize = INK2_DIM as usize;
/// Query head count as `usize`.
const HEADS: usize = INK2_HEADS as usize;
/// Key/value head count as `usize`.
const KV_HEADS: usize = INK2_KV_HEADS as usize;
/// Grouped-query repeat factor as `usize`.
const GQA: usize = INK2_GQA as usize;
/// Channel width per head as `usize`.
const HEAD_DIM: usize = INK2_HEAD_DIM as usize;
/// Query projection width as `usize`.
const Q_DIM: usize = INK2_Q_DIM as usize;
/// Key/value projection width as `usize`.
const KV_DIM: usize = INK2_KV_DIM as usize;
/// Draft block size (1 anchor plus 7 mask slots) as `usize`.
const BLOCK_SIZE: usize = INK2_MTP_BLOCK_SIZE as usize;
/// Sequential Markov GRU hidden rank as `usize`.
const MARKOV_RANK: usize = INK2_MTP_MARKOV_RANK as usize;
/// Markov RNN input width as `usize`.
const RNN_IN: usize = INK2_MTP_RNN_IN as usize;
/// Markov RNN output width as `usize`.
const RNN_OUT: usize = INK2_MTP_RNN_OUT as usize;

/// Per-row target address matching `Ink2MtpFrnnTarget`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct FrnnTarget {
    /// Device GPU address of the destination FP32 `f_rnn` ring buffer.
    ring: u64,
    /// Token position written into the ring.
    pos: u32,
    /// Struct alignment padding.
    pad: u32,
}

/// Per-row target descriptor matching `Ink2MtpKvTarget`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct KvTarget {
    /// Device GPU address of the destination K buffer.
    k: u64,
    /// Device GPU address of the destination V buffer.
    v: u64,
    /// Token position written into the cache.
    pos: u32,
    /// Ring capacity in rows (`0` for linear global KV).
    ring_rows: u32,
}

/// Parameters matching `Ink2MtpFuseParam`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct FuseParam {
    /// Weight for tap 0.
    w0: f32,
    /// Weight for tap 1.
    w1: f32,
    /// Weight for tap 2.
    w2: f32,
    /// Weight for tap 3.
    w3: f32,
    /// Active row count.
    rows: u32,
    /// Row stride between tap slices.
    tap_stride: u32,
    /// Hidden width in floats.
    dim: u32,
    /// Token position of row 0.
    pos0: u32,
    /// Ring capacity in rows (`0` for contiguous output).
    frnn_ring: u32,
    /// Nonzero to route each row via `FrnnTarget`.
    batched: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters matching `Ink2MtpCtxKvParam`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct CtxKvParam {
    /// Active row count.
    rows: u32,
    /// Token position of row 0.
    pos0: u32,
    /// Ring capacity in rows (`0` for global KV).
    ring_rows: u32,
    /// Nonzero to route each row via `KvTarget`.
    batched: u32,
    /// NeoX RoPE base frequency.
    rope_theta: f32,
    /// RMSNorm epsilon.
    eps: f32,
    /// Log2 page token count (`0` for flat storage).
    page_shift: u32,
    /// Byte offset of the K slice inside each page.
    k_slice_off: u32,
    /// Byte offset of the V slice inside each page.
    v_slice_off: u32,
}

/// Parameters matching `Ink2MtpBlockInitParam`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct BlockInitParam {
    /// Anchor token ID embedded at block slot 0.
    anchor: u32,
    /// Hidden width in floats.
    dim: u32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters matching `Ink2MtpBlockQkParam`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct BlockQkParam {
    /// Starting token position of block row 0.
    pos0: u32,
    /// NeoX RoPE base frequency.
    rope_theta: f32,
    /// RMSNorm epsilon.
    eps: f32,
}

/// Parameters matching `Ink2MtpAttendParam`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct AttendParam {
    /// Number of context tokens before the draft block.
    pos0: u32,
    /// Draft block length.
    block: u32,
    /// Context ring capacity (`0` for global KV).
    ring_rows: u32,
    /// Sliding window span (`0` for full global context).
    window: u32,
    /// Active FlashDecoding partition count.
    nparts: u32,
    /// Allocated partition stride in `part`.
    part_stride: u32,
    /// Log2 page token count (`0` for flat storage).
    page_shift: u32,
    /// Byte offset of the K slice inside each page.
    k_slice_off: u32,
    /// Byte offset of the V slice inside each page.
    v_slice_off: u32,
}

/// Parameters matching `Ink2MtpMarkovParam`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MarkovParam {
    /// 1-based Markov draft step index.
    step_idx: u32,
    /// Starting token position of the draft block.
    pos0: u32,
    /// Rolling `f_rnn` ring capacity in rows.
    frnn_ring: u32,
    /// Hidden width in floats.
    dim: u32,
    /// Markov GRU hidden rank.
    rank: u32,
}

/// Parameters for `ink2_mtp_unembed_argmax_part`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct UnembedParam {
    /// Vocabulary row count.
    vocab: u32,
    /// Input width in floats.
    k: u32,
    /// Logit softcap bound.
    cap: f32,
}

/// Partial `(value, index)` pair produced by argmax partition kernels.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ArgmaxPair {
    /// Best logit value in the partition.
    val: f32,
    /// Lowest vocabulary token index achieving `val`.
    idx: i32,
}

/// Parameters for `ink2_mtp_build_markov_unembed`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct BuildParam {
    /// Vocabulary row count.
    vocab: u32,
    /// Hidden width.
    dim: u32,
    /// Markov low-rank projection width.
    rank: u32,
}

/// Parameters for `ink2_mtp_base_unembed_part`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct BaseParam {
    /// Draft step count `m`.
    m: u32,
    /// Vocabulary row count.
    vocab: u32,
    /// Hidden width `k`.
    k: u32,
    /// Partition count across vocabulary.
    nparts: u32,
}

/// Parameters for `ink2_mtp_rnn_static` and `ink2_mtp_rnn_dyn`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct RnnParam {
    /// Number of sequential draft steps.
    steps: u32,
    /// Active 1-based step index for dynamic projection.
    step_idx: u32,
    /// Starting token position of the draft block.
    pos0: u32,
    /// Rolling `f_rnn` ring capacity.
    frnn_ring: u32,
    /// Hidden width.
    dim: u32,
    /// Markov GRU rank.
    rank: u32,
    /// Total RNN projection output width (`3 * rank`).
    rnn_out: u32,
    /// Total RNN projection input width (`2 * rank + 2 * dim`).
    rnn_in: u32,
}

/// Parameters for `ink2_mtp_markov_gru_bound` and `ink2_mtp_markov_argmax_part`.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct MkParam {
    /// Active 1-based draft step index.
    step_idx: u32,
    /// Vocabulary row count.
    vocab: u32,
    /// Markov GRU rank.
    rank: u32,
    /// Logit softcap bound.
    cap: f32,
}

/// Accumulates pass and fail check lines without halting at the first failure.
struct Checks {
    /// Total failed assertions recorded in this run.
    failures: usize,
}

impl Checks {
    /// Creates an empty check accumulator.
    fn new() -> Self {
        Self { failures: 0 }
    }

    /// Prints an `ok` or `FAIL` line and increments `failures` on failure.
    fn check(&mut self, ok: bool, what: &str) {
        let tag = if ok { "ok" } else { "FAIL" };
        println!("{tag}: {what}");
        if !ok {
            self.failures += 1;
        }
    }
}

/// Owned Metal GPU handle and memory controller released on drop.
struct TestGpu {
    /// Root memory accounting object owning `slot`.
    memory: *mut Memory,
    /// Shared slot counting GPU allocations.
    slot: *mut MemorySlot,
    /// Live compiled Metal GPU handle.
    gpu: *mut Gpu,
}

impl TestGpu {
    /// Initializes memory accounting and compiles the embedded Metal shader library.
    fn new() -> Self {
        let memory = memory_new();
        let mut len = 0usize;
        // SAFETY: `memory` is freshly created and shader source bytes are `'static`.
        let (slot, gpu) = unsafe {
            let slot = memory_shared(memory);
            let src = kernel_library_source(&raw mut len);
            let gpu = gpu_new(src, len);
            (slot, gpu)
        };
        Self { memory, slot, gpu }
    }

    /// Waits for submitted GPU work and reclaims deferred buffer frees.
    fn drain(&self) {
        // SAFETY: `self.gpu` is live for `&self`.
        unsafe {
            gpu_sync(self.gpu);
            gpu_return_freed_memory(self.gpu);
        }
    }
}

impl Drop for TestGpu {
    fn drop(&mut self) {
        self.drain();
        // SAFETY: All `TestBuf` and `PagedTable` values drop before `TestGpu`.
        unsafe { memory_free(self.memory) };
    }
}

/// Owned resident Metal GPU buffer freed on drop.
struct TestBuf(Buf);

impl TestBuf {
    /// Allocates a resident GPU buffer of `bytes` in `slot` and commits residency.
    fn make_resident(gpu: *mut Gpu, slot: *mut MemorySlot, bytes: usize) -> Self {
        // SAFETY: Caller provides live `gpu` and `slot` handles.
        let buf = unsafe {
            let b = gpu_alloc(gpu, slot, bytes);
            gpu_set_resident(&raw const b, 1);
            gpu_commit_residency(gpu);
            b
        };
        Self(buf)
    }

    /// Borrows the raw [`Buf`] descriptor.
    fn as_buf(&self) -> &Buf {
        &self.0
    }

    /// Returns the 64-bit GPU virtual address including view byte offset.
    fn gpu_addr(&self) -> u64 {
        self.0.address + u64::from(self.0.off)
    }

    /// Views the mapped buffer as bytes.
    fn as_u8(&self) -> &[u8] {
        // SAFETY: Unified-memory Metal buffer stays valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast_const(), self.0.size) }
    }

    /// Mutably views the mapped buffer as bytes.
    fn as_u8_mut(&mut self) -> &mut [u8] {
        // SAFETY: Unified-memory Metal buffer is exclusively owned for `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.0.ptr, self.0.size) }
    }

    /// Views the mapped buffer as `u16` elements.
    fn as_u16(&self) -> &[u16] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<u16>(), self.0.size / size_of::<u16>()) }
    }

    /// Mutably views the mapped buffer as `u16` elements.
    fn as_u16_mut(&mut self) -> &mut [u16] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<u16>(), self.0.size / size_of::<u16>())
        }
    }

    /// Views the mapped buffer as `i32` elements.
    fn as_i32(&self) -> &[i32] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<i32>(), self.0.size / size_of::<i32>()) }
    }

    /// Mutably views the mapped buffer as `i32` elements.
    fn as_i32_mut(&mut self) -> &mut [i32] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<i32>(), self.0.size / size_of::<i32>())
        }
    }

    /// Views the mapped buffer as `f32` elements.
    fn as_f32(&self) -> &[f32] {
        // SAFETY: Metal buffers are page-aligned and valid for `&self`.
        unsafe { slice::from_raw_parts(self.0.ptr.cast::<f32>(), self.0.size / size_of::<f32>()) }
    }

    /// Mutably views the mapped buffer as `f32` elements.
    fn as_f32_mut(&mut self) -> &mut [f32] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe {
            slice::from_raw_parts_mut(self.0.ptr.cast::<f32>(), self.0.size / size_of::<f32>())
        }
    }

    /// Mutably views the mapped buffer as elements of `T`.
    fn as_slice_mut<T: Copy>(&mut self) -> &mut [T] {
        // SAFETY: Metal buffers are page-aligned and exclusively owned for `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.0.ptr.cast::<T>(), self.0.size / size_of::<T>()) }
    }
}

impl Drop for TestBuf {
    fn drop(&mut self) {
        if self.0.is_valid() {
            // SAFETY: Releases the owned Metal buffer and memory claim once.
            unsafe { gpu_free(&raw mut self.0) };
        }
    }
}

/// Owned copy-on-write KV page table freed on drop.
struct PagedTable(KvPageTable);

impl PagedTable {
    /// Creates an empty paged KV table backed by `gpu` and `slot`.
    fn new(gpu: *mut Gpu, slot: *mut MemorySlot, layout: &KvPageLayout) -> Self {
        let mut raw = KvPageTable::default();
        let backend = kv_page_backend_gpu(gpu, slot);
        // SAFETY: `raw` is writable and `layout` is a valid page layout.
        unsafe { kv_page_table_init(&raw mut raw, backend, layout) };
        Self(raw)
    }

    /// Allocates and isolates pages covering `[pos, pos + count)`.
    fn prepare_write(&mut self, pos: c_int, count: c_int) -> bool {
        // SAFETY: `self.0` is an initialized `KvPageTable`.
        unsafe { kv_page_table_prepare_write(&raw mut self.0, pos, count) == 1 }
    }

    /// Returns the mutable host byte slice for allocated page `page_idx`.
    fn page_bytes_mut(&mut self, page_idx: usize) -> &mut [u8] {
        // SAFETY: Caller passes an allocated page index `< self.0.npages`.
        unsafe {
            let base = (*self.0.host_ptrs.add(page_idx)).cast::<u8>();
            slice::from_raw_parts_mut(base, self.0.layout.page_bytes)
        }
    }

    /// Borrows the device page-address table buffer.
    fn gpu_addrs(&self) -> &Buf {
        &self.0.gpu_addrs
    }
}

impl Drop for PagedTable {
    fn drop(&mut self) {
        // SAFETY: `self.0` was initialized by `kv_page_table_init`.
        unsafe { kv_page_table_free(&raw mut self.0) };
    }
}

/// Resolves a compiled Metal kernel index by NUL-terminated name.
fn find_kernel(gpu: *mut Gpu, name: &'static CStr) -> c_int {
    // SAFETY: `gpu` is live and `name` is a static NUL-terminated string.
    unsafe { gpu_find_kernel(gpu, name.as_ptr()) }
}

/// Encodes one kernel dispatch binding `bufs` at `0..bufs.len()` and `param` after them.
fn run_op<T: Copy>(
    cmd: &mut GpuCommandBuffer,
    kernel: c_int,
    bufs: &[&Buf],
    param: &T,
    grid: [u32; 3],
    threads: [u32; 3],
) {
    // SAFETY: Caller provides an open command buffer and live buffers sized for `grid`.
    unsafe {
        gpu_select_kernel(cmd, kernel);
        for (i, &buf) in bufs.iter().enumerate() {
            gpu_bind_buffer(cmd, i as c_int, buf, 0);
        }
        gpu_copy_bytes(
            cmd,
            bufs.len() as c_int,
            ptr::from_ref(param).cast::<c_void>(),
            size_of::<T>(),
        );
        gpu_run_kernel(
            cmd, grid[0], grid[1], grid[2], threads[0], threads[1], threads[2],
        );
    }
}

/// Commits `cmd` and blocks until all GPU work finishes.
fn commit_and_sync(gpu: *mut Gpu, cmd: &mut GpuCommandBuffer) {
    // SAFETY: `cmd` is an open command buffer created on live `gpu`.
    unsafe {
        gpu_commit(cmd);
        gpu_sync(gpu);
    }
}

/// Returns the exact normal binary32 power of two `2^exp` for `-126 <= exp <= 127`.
fn pow2_f32(exp: i32) -> f32 {
    f32::from_bits(((F32_EXP_BIAS + exp) as u32) << F32_EXP_SHIFT)
}

/// Converts FP32 to BF16 using round-to-nearest-even.
fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    let lsb = (u >> BF16_SHIFT) & 1;
    (u.wrapping_add(BF16_HALF).wrapping_add(lsb) >> BF16_SHIFT) as u16
}

/// Converts a 16-bit BF16 bit pattern to FP32.
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << BF16_SHIFT)
}

/// Decodes an FP8 E4M3FN byte to FP32.
fn e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = i32::from((b >> 3) & 0x0f);
    let mant = f32::from(b & 0x07);
    let v = if exp == 0 {
        (mant / 8.0) * pow2_f32(-6)
    } else {
        (1.0 + mant / 8.0) * pow2_f32(exp - 7)
    };
    if sign != 0 { -v } else { v }
}

/// Decodes an IEEE-754 binary16 bit pattern to FP32.
fn fp16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = i32::from((h >> 10) & 0x1f);
    let mant = h & 0x03ff;
    let v = if exp == 0 {
        f32::from(mant) * pow2_f32(-24)
    } else if exp == 31 {
        if mant != 0 { f32::NAN } else { f32::INFINITY }
    } else {
        (1.0 + f32::from(mant) / 1024.0) * pow2_f32(exp - 15)
    };
    if sign != 0 { -v } else { v }
}

/// Encodes an FP32 value to a finite IEEE-754 binary16 bit pattern.
fn f32_to_fp16(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let mut exp = ((u >> F32_EXP_SHIFT) & 0xff) as i32 - F32_EXP_BIAS + 15;
    let mant = u & 0x007f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    let mut m = mant + 0x1000 + ((mant >> 13) & 1);
    if (m & 0x0080_0000) != 0 {
        m = 0;
        exp += 1;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    sign | ((exp as u16) << 10) | ((m >> 13) as u16)
}

/// Encodes an FP32 value to finite FP8 E4M3 using round-to-nearest-even.
fn f32_to_e4m3(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(FP8_MAX_VAL);
    if a < 0.015_625 {
        return sign | ((a * 512.0).round_ties_even() as u8);
    }
    let exp = ((a.to_bits() >> F32_EXP_SHIFT) & 0xff) as i32 - F32_EXP_BIAS;
    let q = (a * pow2_f32(3 - exp)).round_ties_even() as u32;
    let exp_bits = ((exp + 7) as u32) << 3;
    let code = (exp_bits + (q - 8)).min(0x7e);
    sign | (code as u8)
}

/// Packs one KV head of 128 floats into a packed FP8 E4M3 row.
fn fp8_kv_pack_head(base: &mut [u8], slot_idx: usize, kh: usize, src: &[f32; HEAD_DIM]) {
    let row_off = slot_idx * INK2_FP8_KV_ROW_BYTES;
    let row = &mut base[row_off..(row_off + INK2_FP8_KV_ROW_BYTES)];
    let mut amax = 0.0f32;
    for &val in src {
        amax = amax.max(val.abs());
    }
    let mut hscale = 0u16;
    let mut inv = 0.0f32;
    if amax > 0.0 {
        let s256 = (amax * (FP8_SCALE_FACTOR / FP8_MAX_VAL)).clamp(FP16_MIN_NORM, FP16_MAX_VAL);
        hscale = f32_to_fp16(s256);
        inv = FP8_SCALE_FACTOR / fp16_to_f32(hscale);
    }
    let sc_off = INK2_FP8_KV_SCALES_OFF + kh * size_of::<u16>();
    row[sc_off..(sc_off + 2)].copy_from_slice(&hscale.to_ne_bytes());
    let head_dst = &mut row[(kh * HEAD_DIM)..((kh + 1) * HEAD_DIM)];
    for (dst, &val) in head_dst.iter_mut().zip(src.iter()) {
        *dst = if amax > 0.0 {
            f32_to_e4m3(val * inv)
        } else {
            0
        };
    }
}

/// Decodes one element from a packed FP8 E4M3 KV row.
fn fp8_kv_get(base: &[u8], slot_idx: usize, kh: usize, d: usize) -> f32 {
    let row_off = slot_idx * INK2_FP8_KV_ROW_BYTES;
    let row = &base[row_off..(row_off + INK2_FP8_KV_ROW_BYTES)];
    let sc_off = INK2_FP8_KV_SCALES_OFF + kh * size_of::<u16>();
    let hscale = u16::from_ne_bytes([row[sc_off], row[sc_off + 1]]);
    let scale = fp16_to_f32(hscale) / FP8_SCALE_FACTOR;
    e4m3_to_f32(row[kh * HEAD_DIM + d]) * scale
}

/// Draws a deterministic pseudo-random float in `[-1, 1]` from a 64-bit LCG state.
fn rand_f32(st: &mut u64) -> f32 {
    *st = st
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let v = (((*st >> 32) & 0xffff) as i32) - 32_768;
    v as f32 / 32_768.0
}

/// Applies per-head RMSNorm and NeoX split-half RoPE to one 128-wide head on CPU.
fn cpu_head_norm_rope(input: &[f32], weight: &[f32], pos: usize, out: &mut [f32; HEAD_DIM]) {
    let mut s2 = 0.0f64;
    for &val in &input[..HEAD_DIM] {
        let vf = f64::from(val);
        s2 += vf * vf;
    }
    let inv = 1.0f32 / ((s2 / HEAD_DIM as f64) as f32 + TEST_EPS).sqrt();
    let half = HEAD_DIM / 2;
    for d in 0..half {
        let x0 = input[d] * inv * weight[d];
        let x1 = input[d + half] * inv * weight[d + half];
        let freq = TEST_ROPE_THETA.powf(-((2 * d) as f32) / HEAD_DIM as f32);
        let ang = (pos as f32) * freq;
        let (sn, cs) = ang.sin_cos();
        out[d] = x0 * cs - x1 * sn;
        out[d + half] = x0 * sn + x1 * cs;
    }
}

/// Verifies `ink2_mtp_fuse_norm` in contiguous, single-state ring, and batched ring modes.
fn test_fuse_norm(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_fuse = find_kernel(gpu, c"ink2_mtp_fuse_norm");
    let rows = 3usize;
    let stride = 5usize;
    let ring = 8usize;
    let pos0 = 6usize;

    let mut taps = TestBuf::make_resident(gpu, slot, TAP_COUNT * stride * DIM * size_of::<f32>());
    let mut nw = TestBuf::make_resident(gpu, slot, DIM * size_of::<f32>());
    let mut out = TestBuf::make_resident(gpu, slot, ring * DIM * size_of::<f32>());
    let out_b0 = TestBuf::make_resident(gpu, slot, ring * DIM * size_of::<f32>());
    let out_b1 = TestBuf::make_resident(gpu, slot, ring * DIM * size_of::<f32>());
    let mut tgt = TestBuf::make_resident(gpu, slot, rows * size_of::<FrnnTarget>());

    let mut st = 101u64;
    for val in taps.as_f32_mut() {
        *val = rand_f32(&mut st);
    }
    for val in nw.as_f32_mut() {
        *val = 0.5 + 0.5 * rand_f32(&mut st);
    }
    let w = [0.15f32, 0.25, 0.35, 0.25];

    // Mode 1: contiguous output.
    let mut fp = FuseParam {
        w0: w[0],
        w1: w[1],
        w2: w[2],
        w3: w[3],
        rows: rows as u32,
        tap_stride: stride as u32,
        dim: DIM as u32,
        pos0: pos0 as u32,
        frnn_ring: 0,
        batched: 0,
        eps: TEST_EPS,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_fuse,
        &[taps.as_buf(), nw.as_buf(), out.as_buf(), tgt.as_buf()],
        &fp,
        [rows as u32, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut worst = 0.0f32;
    let mut reference = vec![0.0f32; rows * DIM];
    {
        let tp = taps.as_f32();
        let wp = nw.as_f32();
        let op = out.as_f32();
        for r in 0..rows {
            let mut s2 = 0.0f64;
            for d in 0..DIM {
                let mut v = 0.0f32;
                for (t, &wt) in w.iter().enumerate() {
                    v += wt * tp[(t * stride + r) * DIM + d];
                }
                reference[r * DIM + d] = v;
                let vf = f64::from(v);
                s2 += vf * vf;
            }
            let inv = 1.0f32 / ((s2 / DIM as f64) as f32 + TEST_EPS).sqrt();
            for d in 0..DIM {
                let val = reference[r * DIM + d] * inv * wp[d];
                reference[r * DIM + d] = val;
                worst = worst.max((op[r * DIM + d] - val).abs());
            }
        }
    }
    println!("ink2_mtp_fuse_norm contiguous max err: {worst:.6}");
    checks.check(worst < TOL_F32, "ink2_mtp_fuse_norm contiguous matches CPU");

    // Mode 2: single-state ring write wrapping around ring capacity.
    out.as_u8_mut().fill(0);
    fp.frnn_ring = ring as u32;
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_fuse,
        &[taps.as_buf(), nw.as_buf(), out.as_buf(), tgt.as_buf()],
        &fp,
        [rows as u32, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    worst = 0.0;
    {
        let op = out.as_f32();
        for r in 0..rows {
            let slot_idx = (pos0 + r) % ring;
            for d in 0..DIM {
                worst = worst.max((op[slot_idx * DIM + d] - reference[r * DIM + d]).abs());
            }
        }
    }
    println!("ink2_mtp_fuse_norm ring max err: {worst:.6}");
    checks.check(worst < TOL_F32, "ink2_mtp_fuse_norm ring wrap matches CPU");

    // Mode 3: batched multi-state ring write.
    {
        let ft = tgt.as_slice_mut::<FrnnTarget>();
        ft[0] = FrnnTarget {
            ring: out_b0.gpu_addr(),
            pos: 3,
            pad: 0,
        };
        ft[1] = FrnnTarget {
            ring: out_b1.gpu_addr(),
            pos: 11,
            pad: 0,
        };
    }
    fp.rows = 2;
    fp.batched = 1;
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_fuse,
        &[taps.as_buf(), nw.as_buf(), out.as_buf(), tgt.as_buf()],
        &fp,
        [2, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let b0 = out_b0.as_f32();
    let b1 = out_b1.as_f32();
    worst = 0.0;
    for d in 0..DIM {
        let e0 = (b0[3 * DIM + d] - reference[d]).abs();
        let e1 = (b1[(11 % ring) * DIM + d] - reference[DIM + d]).abs();
        worst = worst.max(e0).max(e1);
    }
    println!("ink2_mtp_fuse_norm batched max err: {worst:.6}");
    checks.check(worst < TOL_F32, "ink2_mtp_fuse_norm batched matches CPU");
}

/// Verifies `ink2_mtp_ctx_kv_store` in rolling ring mode.
fn test_ctx_kv_store(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_store = find_kernel(gpu, c"ink2_mtp_ctx_kv_store");
    let rows = 3usize;
    let ring = 8usize;
    let pos0 = 6usize;

    let mut kr = TestBuf::make_resident(gpu, slot, rows * KV_DIM * size_of::<f32>());
    let mut vr = TestBuf::make_resident(gpu, slot, rows * KV_DIM * size_of::<f32>());
    let mut kn = TestBuf::make_resident(gpu, slot, HEAD_DIM * size_of::<f32>());
    let kd = TestBuf::make_resident(gpu, slot, ring * KV_DIM * size_of::<u16>());
    let vd = TestBuf::make_resident(gpu, slot, ring * KV_DIM * size_of::<u16>());
    let tgt = TestBuf::make_resident(gpu, slot, rows * size_of::<KvTarget>());

    let mut st = 202u64;
    {
        let kp = kr.as_f32_mut();
        let vp = vr.as_f32_mut();
        for i in 0..(rows * KV_DIM) {
            kp[i] = rand_f32(&mut st);
            vp[i] = rand_f32(&mut st);
        }
    }
    for val in kn.as_f32_mut() {
        *val = 0.7 + 0.3 * rand_f32(&mut st);
    }

    let p = CtxKvParam {
        rows: rows as u32,
        pos0: pos0 as u32,
        ring_rows: ring as u32,
        batched: 0,
        rope_theta: TEST_ROPE_THETA,
        eps: TEST_EPS,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_store,
        &[
            kr.as_buf(),
            vr.as_buf(),
            kn.as_buf(),
            kd.as_buf(),
            vd.as_buf(),
            tgt.as_buf(),
        ],
        &p,
        [KV_HEADS as u32, rows as u32, 1],
        [HEAD_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let kp = kr.as_f32();
    let vp = vr.as_f32();
    let knp = kn.as_f32();
    let kout = kd.as_u16();
    let vout = vd.as_u16();
    let mut worst = 0.0f32;
    let mut reference = [0.0f32; HEAD_DIM];
    for r in 0..rows {
        let pos = pos0 + r;
        let sidx = pos % ring;
        for kh in 0..KV_HEADS {
            let in_off = r * KV_DIM + kh * HEAD_DIM;
            cpu_head_norm_rope(&kp[in_off..], knp, pos, &mut reference);
            for (d, &ref_k) in reference.iter().enumerate() {
                let oidx = sidx * KV_DIM + kh * HEAD_DIM + d;
                let ek = (bf16_to_f32(kout[oidx]) - ref_k).abs();
                let ev = (bf16_to_f32(vout[oidx]) - vp[in_off + d]).abs();
                worst = worst.max(ek).max(ev);
            }
        }
    }
    println!("ink2_mtp_ctx_kv_store ring max err: {worst:.6}");
    checks.check(worst < TOL_BF16, "ink2_mtp_ctx_kv_store matches CPU");
}

/// Verifies `ink2_mtp_ctx_kv_store_fp8` in ring and batched modes across wide V scales.
fn test_ctx_kv_store_fp8(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_store = find_kernel(gpu, c"ink2_mtp_ctx_kv_store_fp8");
    let rows = 3usize;
    let ring = 8usize;
    let pos0 = 6usize;

    let mut kr = TestBuf::make_resident(gpu, slot, rows * KV_DIM * size_of::<f32>());
    let mut vr = TestBuf::make_resident(gpu, slot, rows * KV_DIM * size_of::<f32>());
    let mut kn = TestBuf::make_resident(gpu, slot, HEAD_DIM * size_of::<f32>());
    let kd = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let vd = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let kd_b0 = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let vd_b0 = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let kd_b1 = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let vd_b1 = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let mut tgt = TestBuf::make_resident(gpu, slot, rows * size_of::<KvTarget>());

    let mut st = 209u64;
    {
        let kp = kr.as_f32_mut();
        let vp = vr.as_f32_mut();
        for i in 0..(rows * KV_DIM) {
            kp[i] = rand_f32(&mut st);
            vp[i] = rand_f32(&mut st);
        }
        // Exercise unnormalized V scales: head 0 = 0, head 1 ~ 1e-3, head 2 ~ 100.
        for d in 0..HEAD_DIM {
            vp[d] = 0.0;
            vp[HEAD_DIM + d] *= 1e-3;
            vp[2 * HEAD_DIM + d] *= 100.0;
        }
    }
    for val in kn.as_f32_mut() {
        *val = 0.7 + 0.3 * rand_f32(&mut st);
    }

    let mut p = CtxKvParam {
        rows: rows as u32,
        pos0: pos0 as u32,
        ring_rows: ring as u32,
        batched: 0,
        rope_theta: TEST_ROPE_THETA,
        eps: TEST_EPS,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_store,
        &[
            kr.as_buf(),
            vr.as_buf(),
            kn.as_buf(),
            kd.as_buf(),
            vd.as_buf(),
            tgt.as_buf(),
        ],
        &p,
        [KV_HEADS as u32, rows as u32, 1],
        [HEAD_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    {
        let kp = kr.as_f32();
        let vp = vr.as_f32();
        let knp = kn.as_f32();
        let kout = kd.as_u8();
        let vout = vd.as_u8();
        let mut no_nan = true;
        let mut zero_ok = true;
        let mut worst_rel = 0.0f32;
        let mut reference = [0.0f32; HEAD_DIM];
        for r in 0..rows {
            let pos = pos0 + r;
            let sidx = pos % ring;
            let row_off = sidx * INK2_FP8_KV_ROW_BYTES;
            let krow = &kout[row_off..(row_off + INK2_FP8_KV_ROW_BYTES)];
            let vrow = &vout[row_off..(row_off + INK2_FP8_KV_ROW_BYTES)];
            for i in 0..KV_DIM {
                if (krow[i] & 0x7f) == 0x7f || (vrow[i] & 0x7f) == 0x7f {
                    no_nan = false;
                }
            }
            for kh in 0..KV_HEADS {
                let in_off = r * KV_DIM + kh * HEAD_DIM;
                cpu_head_norm_rope(&kp[in_off..], knp, pos, &mut reference);
                let vrh = &vp[in_off..(in_off + HEAD_DIM)];
                let mut kamax = 0.0f32;
                let mut vamax = 0.0f32;
                for (&rk, &rv) in reference.iter().zip(vrh.iter()) {
                    kamax = kamax.max(rk.abs());
                    vamax = vamax.max(rv.abs());
                }
                if r == 0 && kh == 0 {
                    let vs16 = u16::from_ne_bytes([
                        vrow[INK2_FP8_KV_SCALES_OFF],
                        vrow[INK2_FP8_KV_SCALES_OFF + 1],
                    ]);
                    if vs16 != 0 || vrow[..HEAD_DIM].iter().any(|&b| b != 0) {
                        zero_ok = false;
                    }
                }
                for (d, (&rk, &rv)) in reference.iter().zip(vrh.iter()).enumerate() {
                    let ek = (fp8_kv_get(kout, sidx, kh, d) - rk).abs() / kamax.max(1e-6);
                    worst_rel = worst_rel.max(ek);
                    if vamax > 0.0 {
                        let ev = (fp8_kv_get(vout, sidx, kh, d) - rv).abs() / vamax;
                        worst_rel = worst_rel.max(ev);
                    }
                }
            }
        }
        println!("ink2_mtp_ctx_kv_store_fp8 ring max rel err: {worst_rel:.6}");
        checks.check(no_nan, "ink2_mtp_ctx_kv_store_fp8 emits no FP8 NaN codes");
        checks.check(
            zero_ok,
            "ink2_mtp_ctx_kv_store_fp8 encodes all-zero V head cleanly",
        );
        checks.check(
            worst_rel < TOL_FP8_REL,
            "ink2_mtp_ctx_kv_store_fp8 matches CPU across scale range",
        );
    }

    // Batched mode must emit byte-identical rows to single-state mode.
    {
        let kt = tgt.as_slice_mut::<KvTarget>();
        kt[0] = KvTarget {
            k: kd_b0.gpu_addr(),
            v: vd_b0.gpu_addr(),
            pos: pos0 as u32,
            ring_rows: ring as u32,
        };
        kt[1] = KvTarget {
            k: kd_b1.gpu_addr(),
            v: vd_b1.gpu_addr(),
            pos: (pos0 + 1) as u32,
            ring_rows: ring as u32,
        };
    }
    p.rows = 2;
    p.batched = 1;
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_store,
        &[
            kr.as_buf(),
            vr.as_buf(),
            kn.as_buf(),
            kd.as_buf(),
            vd.as_buf(),
            tgt.as_buf(),
        ],
        &p,
        [KV_HEADS as u32, 2, 1],
        [HEAD_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let kout = kd.as_u8();
    let vout = vd.as_u8();
    let s0 = (pos0 % ring) * INK2_FP8_KV_ROW_BYTES;
    let s1 = ((pos0 + 1) % ring) * INK2_FP8_KV_ROW_BYTES;
    let len = INK2_FP8_KV_ROW_BYTES;
    let batched_ok = kd_b0.as_u8()[s0..(s0 + len)] == kout[s0..(s0 + len)]
        && vd_b0.as_u8()[s0..(s0 + len)] == vout[s0..(s0 + len)]
        && kd_b1.as_u8()[s1..(s1 + len)] == kout[s1..(s1 + len)]
        && vd_b1.as_u8()[s1..(s1 + len)] == vout[s1..(s1 + len)];
    checks.check(
        batched_ok,
        "ink2_mtp_ctx_kv_store_fp8 batched matches single-state bytes",
    );
}

/// Verifies `ink2_mtp_block_init` and `ink2_mtp_block_qk_prep`.
fn test_block_init_and_qk(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_init = find_kernel(gpu, c"ink2_mtp_block_init");
    let k_qk = find_kernel(gpu, c"ink2_mtp_block_qk_prep");
    let vocab = 16usize;
    let anchor = 7usize;
    let pos0 = 42usize;

    let mut emb = TestBuf::make_resident(gpu, slot, vocab * DIM * size_of::<u16>());
    let mut en = TestBuf::make_resident(gpu, slot, DIM * size_of::<f32>());
    let mut mask = TestBuf::make_resident(gpu, slot, DIM * size_of::<f32>());
    let cur = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * DIM * size_of::<f32>());

    let mut st = 303u64;
    for val in emb.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st));
    }
    {
        let enp = en.as_f32_mut();
        let mp = mask.as_f32_mut();
        for i in 0..DIM {
            enp[i] = 0.5 + 0.5 * rand_f32(&mut st);
            mp[i] = rand_f32(&mut st);
        }
    }

    let bip = BlockInitParam {
        anchor: anchor as u32,
        dim: DIM as u32,
        eps: TEST_EPS,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_init,
        &[emb.as_buf(), en.as_buf(), mask.as_buf(), cur.as_buf()],
        &bip,
        [BLOCK_SIZE as u32, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let ep = emb.as_u16();
    let enp = en.as_f32();
    let mp = mask.as_f32();
    let cp = cur.as_f32();
    let mut s2 = 0.0f64;
    for &code in &ep[(anchor * DIM)..((anchor + 1) * DIM)] {
        let vf = f64::from(bf16_to_f32(code));
        s2 += vf * vf;
    }
    let inv = 1.0f32 / ((s2 / DIM as f64) as f32 + TEST_EPS).sqrt();
    let mut worst = 0.0f32;
    for d in 0..DIM {
        let expected = bf16_to_f32(ep[anchor * DIM + d]) * inv * enp[d];
        worst = worst.max((cp[d] - expected).abs());
        for r in 1..BLOCK_SIZE {
            worst = worst.max((cp[r * DIM + d] - mp[d]).abs());
        }
    }
    println!("ink2_mtp_block_init max err: {worst:.6}");
    checks.check(worst < TOL_F32, "ink2_mtp_block_init matches CPU");

    let mut qr = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<f32>());
    let mut kr = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<f32>());
    let mut vr = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<f32>());
    let mut qn = TestBuf::make_resident(gpu, slot, HEAD_DIM * size_of::<f32>());
    let mut kn = TestBuf::make_resident(gpu, slot, HEAD_DIM * size_of::<f32>());
    let qb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<u16>());
    let kb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let vb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());

    for val in qr.as_f32_mut() {
        *val = rand_f32(&mut st);
    }
    {
        let krp = kr.as_f32_mut();
        let vrp = vr.as_f32_mut();
        for i in 0..(BLOCK_SIZE * KV_DIM) {
            krp[i] = rand_f32(&mut st);
            vrp[i] = rand_f32(&mut st);
        }
    }
    {
        let qnp = qn.as_f32_mut();
        let knp = kn.as_f32_mut();
        for i in 0..HEAD_DIM {
            qnp[i] = 0.6 + 0.4 * rand_f32(&mut st);
            knp[i] = 0.6 + 0.4 * rand_f32(&mut st);
        }
    }

    let qkp = BlockQkParam {
        pos0: pos0 as u32,
        rope_theta: TEST_ROPE_THETA,
        eps: TEST_EPS,
    };
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_qk,
        &[
            qr.as_buf(),
            kr.as_buf(),
            vr.as_buf(),
            qn.as_buf(),
            kn.as_buf(),
            qb.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
        ],
        &qkp,
        [(HEADS + KV_HEADS) as u32, BLOCK_SIZE as u32, 1],
        [HEAD_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let qrp = qr.as_f32();
    let krp = kr.as_f32();
    let vrp = vr.as_f32();
    let qnp = qn.as_f32();
    let knp = kn.as_f32();
    let qbp = qb.as_u16();
    let kbp = kb.as_u16();
    let vbp = vb.as_u16();
    worst = 0.0;
    let mut reference = [0.0f32; HEAD_DIM];
    for r in 0..BLOCK_SIZE {
        for h in 0..HEADS {
            let off = r * Q_DIM + h * HEAD_DIM;
            cpu_head_norm_rope(&qrp[off..], qnp, pos0 + r, &mut reference);
            for (d, &ref_q) in reference.iter().enumerate() {
                worst = worst.max((bf16_to_f32(qbp[off + d]) - ref_q).abs());
            }
        }
        for kh in 0..KV_HEADS {
            let off = r * KV_DIM + kh * HEAD_DIM;
            cpu_head_norm_rope(&krp[off..], knp, pos0 + r, &mut reference);
            for (d, &ref_k) in reference.iter().enumerate() {
                let idx = off + d;
                let ek = (bf16_to_f32(kbp[idx]) - ref_k).abs();
                let ev = (bf16_to_f32(vbp[idx]) - vrp[idx]).abs();
                worst = worst.max(ek).max(ev);
            }
        }
    }
    println!("ink2_mtp_block_qk_prep max err: {worst:.6}");
    checks.check(worst < TOL_BF16, "ink2_mtp_block_qk_prep matches CPU");
}

/// Verifies `ink2_mtp_attend_part` and `ink2_mtp_attend_combine` with SWA ring wrap.
fn test_attend(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_part = find_kernel(gpu, c"ink2_mtp_attend_part");
    let k_comb = find_kernel(gpu, c"ink2_mtp_attend_combine");
    let ring = 40usize;
    let window = 32usize;
    let pos0 = 50usize;
    let nparts = 3usize;
    let part_stride = 4usize;
    let ctx_lo = pos0 - window;
    let ctx_len = window;
    let total_k = ctx_len + BLOCK_SIZE;

    let mut qb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<u16>());
    let mut kc = TestBuf::make_resident(gpu, slot, ring * KV_DIM * size_of::<u16>());
    let mut vc = TestBuf::make_resident(gpu, slot, ring * KV_DIM * size_of::<u16>());
    let mut kb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let mut vb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let part = TestBuf::make_resident(
        gpu,
        slot,
        BLOCK_SIZE * HEADS * part_stride * (HEAD_DIM + 2) * size_of::<f32>(),
    );
    let out = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<f32>());

    let mut st = 404u64;
    for val in qb.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st));
    }
    {
        let kcp = kc.as_u16_mut();
        let vcp = vc.as_u16_mut();
        for i in 0..(ring * KV_DIM) {
            kcp[i] = f32_to_bf16(rand_f32(&mut st));
            vcp[i] = f32_to_bf16(rand_f32(&mut st));
        }
    }
    {
        let kbp = kb.as_u16_mut();
        let vbp = vb.as_u16_mut();
        for i in 0..(BLOCK_SIZE * KV_DIM) {
            kbp[i] = f32_to_bf16(rand_f32(&mut st));
            vbp[i] = f32_to_bf16(rand_f32(&mut st));
        }
    }

    let ap = AttendParam {
        pos0: pos0 as u32,
        block: BLOCK_SIZE as u32,
        ring_rows: ring as u32,
        window: window as u32,
        nparts: nparts as u32,
        part_stride: part_stride as u32,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part,
        &[
            qb.as_buf(),
            kc.as_buf(),
            vc.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out.as_buf()],
        &ap,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let qbp = qb.as_u16();
    let kcp = kc.as_u16();
    let vcp = vc.as_u16();
    let kbp = kb.as_u16();
    let vbp = vb.as_u16();
    let op = out.as_f32();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let mut worst = 0.0f32;
    let mut scores = vec![0.0f32; total_k];
    for r in 0..BLOCK_SIZE {
        for h in 0..HEADS {
            let kh = h / GQA;
            let qrow = &qbp[(r * Q_DIM + h * HEAD_DIM)..(r * Q_DIM + (h + 1) * HEAD_DIM)];
            let mut mx = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate() {
                let krow = if ki < ctx_len {
                    let off = ((ctx_lo + ki) % ring) * KV_DIM + kh * HEAD_DIM;
                    &kcp[off..(off + HEAD_DIM)]
                } else {
                    let off = (ki - ctx_len) * KV_DIM + kh * HEAD_DIM;
                    &kbp[off..(off + HEAD_DIM)]
                };
                let mut dot = 0.0f64;
                for (&qc, &kc_val) in qrow.iter().zip(krow.iter()) {
                    dot += f64::from(bf16_to_f32(qc)) * f64::from(bf16_to_f32(kc_val));
                }
                let val = (dot as f32) * scale;
                *score = val;
                if val > mx {
                    mx = val;
                }
            }
            let mut lsum = 0.0f64;
            for score in &mut scores {
                *score = (*score - mx).exp();
                lsum += f64::from(*score);
            }
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f64;
                for (ki, &score) in scores.iter().enumerate() {
                    let vcode = if ki < ctx_len {
                        vcp[((ctx_lo + ki) % ring) * KV_DIM + kh * HEAD_DIM + d]
                    } else {
                        vbp[(ki - ctx_len) * KV_DIM + kh * HEAD_DIM + d]
                    };
                    acc += f64::from(score) * f64::from(bf16_to_f32(vcode));
                }
                let expected = (acc / lsum) as f32;
                let got = op[r * Q_DIM + h * HEAD_DIM + d];
                worst = worst.max((got - expected).abs());
            }
        }
    }
    println!("ink2_mtp_attend SWA multi-part max err: {worst:.6}");
    checks.check(
        worst < TOL_F32,
        "ink2_mtp_attend matches CPU noncausal reference",
    );
}

/// Verifies `ink2_mtp_attend_part_fp8` and `ink2_mtp_attend_combine` with SWA ring wrap.
fn test_attend_fp8(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_part = find_kernel(gpu, c"ink2_mtp_attend_part_fp8");
    let k_comb = find_kernel(gpu, c"ink2_mtp_attend_combine");
    let ring = 40usize;
    let window = 32usize;
    let pos0 = 50usize;
    let nparts = 3usize;
    let part_stride = 4usize;
    let ctx_lo = pos0 - window;
    let ctx_len = window;
    let total_k = ctx_len + BLOCK_SIZE;

    let mut qb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<u16>());
    let mut kc = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let mut vc = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let mut kb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let mut vb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let part = TestBuf::make_resident(
        gpu,
        slot,
        BLOCK_SIZE * HEADS * part_stride * (HEAD_DIM + 2) * size_of::<f32>(),
    );
    let out = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<f32>());

    let mut st = 409u64;
    for val in qb.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st));
    }
    {
        let kcp = kc.as_u8_mut();
        let vcp = vc.as_u8_mut();
        for sl in 0..ring {
            for kh in 0..KV_HEADS {
                let mut khv = [0.0f32; HEAD_DIM];
                let mut vhv = [0.0f32; HEAD_DIM];
                for d in 0..HEAD_DIM {
                    khv[d] = rand_f32(&mut st);
                    vhv[d] = rand_f32(&mut st) * 3.0;
                }
                fp8_kv_pack_head(kcp, sl, kh, &khv);
                fp8_kv_pack_head(vcp, sl, kh, &vhv);
            }
        }
    }
    {
        let kbp = kb.as_u16_mut();
        let vbp = vb.as_u16_mut();
        for i in 0..(BLOCK_SIZE * KV_DIM) {
            kbp[i] = f32_to_bf16(rand_f32(&mut st));
            vbp[i] = f32_to_bf16(rand_f32(&mut st) * 3.0);
        }
    }

    let ap = AttendParam {
        pos0: pos0 as u32,
        block: BLOCK_SIZE as u32,
        ring_rows: ring as u32,
        window: window as u32,
        nparts: nparts as u32,
        part_stride: part_stride as u32,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part,
        &[
            qb.as_buf(),
            kc.as_buf(),
            vc.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out.as_buf()],
        &ap,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let qbp = qb.as_u16();
    let kcp = kc.as_u8();
    let vcp = vc.as_u8();
    let kbp = kb.as_u16();
    let vbp = vb.as_u16();
    let op = out.as_f32();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let mut worst = 0.0f32;
    let mut scores = vec![0.0f32; total_k];
    for r in 0..BLOCK_SIZE {
        for h in 0..HEADS {
            let kh = h / GQA;
            let qrow = &qbp[(r * Q_DIM + h * HEAD_DIM)..(r * Q_DIM + (h + 1) * HEAD_DIM)];
            let mut mx = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f64;
                if ki < ctx_len {
                    let sl = (ctx_lo + ki) % ring;
                    for (d, &qc) in qrow.iter().enumerate() {
                        dot += f64::from(bf16_to_f32(qc)) * f64::from(fp8_kv_get(kcp, sl, kh, d));
                    }
                } else {
                    let off = (ki - ctx_len) * KV_DIM + kh * HEAD_DIM;
                    for (&qc, &kc_val) in qrow.iter().zip(kbp[off..(off + HEAD_DIM)].iter()) {
                        dot += f64::from(bf16_to_f32(qc)) * f64::from(bf16_to_f32(kc_val));
                    }
                }
                let val = (dot as f32) * scale;
                *score = val;
                if val > mx {
                    mx = val;
                }
            }
            let mut lsum = 0.0f64;
            for score in &mut scores {
                *score = (*score - mx).exp();
                lsum += f64::from(*score);
            }
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f64;
                for (ki, &score) in scores.iter().enumerate() {
                    let vv = if ki < ctx_len {
                        fp8_kv_get(vcp, (ctx_lo + ki) % ring, kh, d)
                    } else {
                        bf16_to_f32(vbp[(ki - ctx_len) * KV_DIM + kh * HEAD_DIM + d])
                    };
                    acc += f64::from(score) * f64::from(vv);
                }
                let expected = (acc / lsum) as f32;
                let got = op[r * Q_DIM + h * HEAD_DIM + d];
                worst = worst.max((got - expected).abs());
            }
        }
    }
    println!("ink2_mtp_attend_fp8 SWA multi-part max err: {worst:.6}");
    checks.check(
        worst < TOL_F32,
        "ink2_mtp_attend_fp8 matches CPU noncausal reference",
    );
}

/// Verifies `ink2_mtp_swiglu` and the three Markov RNN head kernels across two steps.
fn test_swiglu_and_markov(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_swiglu = find_kernel(gpu, c"ink2_mtp_swiglu");
    let k_cat = find_kernel(gpu, c"ink2_mtp_markov_concat");
    let k_gru = find_kernel(gpu, c"ink2_mtp_markov_gru");
    let k_add = find_kernel(gpu, c"ink2_mtp_markov_add");

    let n = 4096u32;
    let n_us = n as usize;
    let mut g = TestBuf::make_resident(gpu, slot, n_us * size_of::<f32>());
    let mut u = TestBuf::make_resident(gpu, slot, n_us * size_of::<f32>());
    let o = TestBuf::make_resident(gpu, slot, n_us * size_of::<f32>());
    let mut st = 505u64;
    {
        let gp = g.as_f32_mut();
        let up = u.as_f32_mut();
        for i in 0..n_us {
            gp[i] = 3.0 * rand_f32(&mut st);
            up[i] = 2.0 * rand_f32(&mut st);
        }
    }
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_swiglu,
        &[g.as_buf(), u.as_buf(), o.as_buf()],
        &n,
        [n.div_ceil(ELEM_THREADS), 1, 1],
        [ELEM_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let gp = g.as_f32();
    let up = u.as_f32();
    let op = o.as_f32();
    let mut worst = 0.0f32;
    for i in 0..n_us {
        let gv = gp[i];
        let expected = (gv / (1.0 + (-gv).exp())) * up[i];
        worst = worst.max((op[i] - expected).abs());
    }
    println!("ink2_mtp_swiglu max err: {worst:.6}");
    checks.check(worst < TOL_F32, "ink2_mtp_swiglu matches CPU");
    drop(g);
    drop(u);
    drop(o);

    let vocab = 16usize;
    let fr_ring = 8usize;
    let pos0 = 10usize;
    let mut rstate = TestBuf::make_resident(gpu, slot, MARKOV_RANK * size_of::<f32>());
    let mut mw1 = TestBuf::make_resident(gpu, slot, vocab * MARKOV_RANK * size_of::<u16>());
    let mut tok = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * size_of::<i32>());
    let mut hblk = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * DIM * size_of::<f32>());
    let mut frnn = TestBuf::make_resident(gpu, slot, fr_ring * DIM * size_of::<f32>());
    let joint = TestBuf::make_resident(gpu, slot, RNN_IN * size_of::<f32>());
    let mut proj = TestBuf::make_resident(gpu, slot, RNN_OUT * size_of::<f32>());
    let mut rbias = TestBuf::make_resident(gpu, slot, RNN_OUT * size_of::<f32>());
    let lat = TestBuf::make_resident(gpu, slot, MARKOV_RANK * size_of::<f32>());
    let mut corr = TestBuf::make_resident(gpu, slot, DIM * size_of::<f32>());
    let mut hbias = TestBuf::make_resident(gpu, slot, DIM * size_of::<f32>());
    let heff = TestBuf::make_resident(gpu, slot, DIM * size_of::<f32>());

    // Must be ignored on step 1.
    rstate.as_f32_mut().fill(99.0);
    for val in mw1.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st));
    }
    {
        let tp = tok.as_i32_mut();
        tp[0] = 5;
        tp[1] = 11;
    }
    for val in hblk.as_f32_mut() {
        *val = rand_f32(&mut st);
    }
    for val in frnn.as_f32_mut() {
        *val = rand_f32(&mut st);
    }
    {
        let pp = proj.as_f32_mut();
        let rbp = rbias.as_f32_mut();
        for i in 0..RNN_OUT {
            pp[i] = rand_f32(&mut st);
            rbp[i] = rand_f32(&mut st);
        }
    }
    {
        let cp = corr.as_f32_mut();
        let hbp = hbias.as_f32_mut();
        for i in 0..DIM {
            cp[i] = rand_f32(&mut st);
            hbp[i] = rand_f32(&mut st);
        }
    }

    let mut ref_state = [0.0f32; MARKOV_RANK];
    worst = 0.0;
    for step in 1usize..=2 {
        let mp = MarkovParam {
            step_idx: step as u32,
            pos0: pos0 as u32,
            frnn_ring: fr_ring as u32,
            dim: DIM as u32,
            rank: MARKOV_RANK as u32,
        };
        // SAFETY: `gpu` is live.
        cmd = unsafe { gpu_begin(gpu) };
        run_op(
            &mut cmd,
            k_cat,
            &[
                rstate.as_buf(),
                mw1.as_buf(),
                tok.as_buf(),
                hblk.as_buf(),
                frnn.as_buf(),
                joint.as_buf(),
            ],
            &mp,
            [(RNN_IN as u32).div_ceil(ELEM_THREADS), 1, 1],
            [ELEM_THREADS, 1, 1],
        );
        run_op(
            &mut cmd,
            k_gru,
            &[proj.as_buf(), rbias.as_buf(), rstate.as_buf(), lat.as_buf()],
            &mp,
            [1, 1, 1],
            [MARKOV_RANK as u32, 1, 1],
        );
        run_op(
            &mut cmd,
            k_add,
            &[hblk.as_buf(), corr.as_buf(), hbias.as_buf(), heff.as_buf()],
            &mp,
            [(DIM as u32).div_ceil(ELEM_THREADS), 1, 1],
            [ELEM_THREADS, 1, 1],
        );
        commit_and_sync(gpu, &mut cmd);

        let prev = tok.as_i32()[step - 1] as usize;
        let fr_slot = (pos0 - 1) % fr_ring;
        let jp = joint.as_f32();
        let mw1p = mw1.as_u16();
        let hblkp = hblk.as_f32();
        let frnnp = frnn.as_f32();
        let heffp = heff.as_f32();
        let corrp = corr.as_f32();
        let hbiasp = hbias.as_f32();
        let projp = proj.as_f32();
        let rbiasp = rbias.as_f32();
        let rstatep = rstate.as_f32();
        let latp = lat.as_f32();

        for (i, &rs_val) in ref_state.iter().enumerate() {
            let e0 = (jp[i] - rs_val).abs();
            let e1 = (jp[MARKOV_RANK + i] - bf16_to_f32(mw1p[prev * MARKOV_RANK + i])).abs();
            worst = worst.max(e0).max(e1);
        }
        for d in 0..DIM {
            let hb = hblkp[step * DIM + d];
            let e2 = (jp[2 * MARKOV_RANK + d] - hb).abs();
            let e3 = (jp[2 * MARKOV_RANK + DIM + d] - frnnp[fr_slot * DIM + d]).abs();
            let ea = (heffp[d] - (hb + corrp[d] + hbiasp[d])).abs();
            worst = worst.max(e2).max(e3).max(ea);
        }
        for (i, rs_slot) in ref_state.iter_mut().enumerate() {
            let c0 = projp[i] + rbiasp[i];
            let c1 = projp[MARKOV_RANK + i] + rbiasp[MARKOV_RANK + i];
            let c2 = projp[2 * MARKOV_RANK + i] + rbiasp[2 * MARKOV_RANK + i];
            let gate = 1.0 / (1.0 + (-c0).exp());
            let cand = c1.tanh();
            *rs_slot = cand + gate * (*rs_slot - cand);
            let ref_lat = c2.tanh();
            let es = (rstatep[i] - *rs_slot).abs();
            let el = (latp[i] - ref_lat).abs();
            worst = worst.max(es).max(el);
        }
    }
    println!("ink2_mtp_markov (2 steps) max err: {worst:.6}");
    checks.check(worst < TOL_F32, "ink2_mtp_markov concat/gru/add match CPU");
}

/// Verifies fused unembed + softcap + first-maximum argmax including tail rows and ties.
fn test_unembed_argmax(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_part = find_kernel(gpu, c"ink2_mtp_unembed_argmax_part");
    let k_final = find_kernel(gpu, c"ink2_mtp_unembed_argmax_final");

    let vocab = 357u32;
    let k = 256u32;
    let nparts = vocab.div_ceil(ARGMAX_PART_ROWS);
    let vocab_us = vocab as usize;
    let k_us = k as usize;
    let nparts_us = nparts as usize;

    let mut w = TestBuf::make_resident(gpu, slot, vocab_us * k_us * size_of::<u16>());
    let mut x = TestBuf::make_resident(gpu, slot, k_us * size_of::<f32>());
    let parts = TestBuf::make_resident(gpu, slot, nparts_us * size_of::<ArgmaxPair>());
    let out = TestBuf::make_resident(gpu, slot, size_of::<i32>());

    let mut st = 606u64;
    for val in w.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st));
    }
    for val in x.as_f32_mut() {
        *val = rand_f32(&mut st);
    }
    // Tie rows 123 and 355 (unsaturated under softcap 30) to check tail and lowest-index rule.
    {
        let xp = x.as_f32();
        let wp = w.as_u16_mut();
        for (i, &xv) in xp.iter().enumerate() {
            let v = f32_to_bf16(if xv >= 0.0 { 0.1 } else { -0.1 });
            wp[123 * k_us + i] = v;
            wp[355 * k_us + i] = v;
        }
    }

    let up = UnembedParam {
        vocab,
        k,
        cap: LOGIT_CAP,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part,
        &[w.as_buf(), x.as_buf(), parts.as_buf()],
        &up,
        [nparts, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_final,
        &[parts.as_buf(), out.as_buf()],
        &nparts,
        [1, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let got_tie = out.as_i32()[0];
    println!("ink2_mtp_unembed_argmax tie-break winner: {got_tie} (expected 123)");
    checks.check(
        got_tie == 123,
        "ink2_mtp_unembed_argmax picks first maximum on tie",
    );

    // Break tie in favor of tail row 355.
    let x0 = x.as_f32()[0];
    w.as_u16_mut()[355 * k_us] = f32_to_bf16(if x0 >= 0.0 { 2.0 } else { -2.0 });
    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part,
        &[w.as_buf(), x.as_buf(), parts.as_buf()],
        &up,
        [nparts, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_final,
        &[parts.as_buf(), out.as_buf()],
        &nparts,
        [1, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let got_tail = out.as_i32()[0];
    println!("ink2_mtp_unembed_argmax tail winner: {got_tail} (expected 355)");
    checks.check(
        got_tail == 355,
        "ink2_mtp_unembed_argmax handles non-multiple-of-32 tail",
    );
}

/// Verifies paged global MTP context store and attention in BF16 and FP8 across a page boundary.
fn test_paged_global_mtp(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_store = find_kernel(gpu, c"ink2_mtp_ctx_kv_store");
    let k_store_fp8 = find_kernel(gpu, c"ink2_mtp_ctx_kv_store_fp8");
    let k_part = find_kernel(gpu, c"ink2_mtp_attend_part");
    let k_part_fp8 = find_kernel(gpu, c"ink2_mtp_attend_part_fp8");
    let k_comb = find_kernel(gpu, c"ink2_mtp_attend_combine");

    let page_tokens = 256usize;
    let page_shift = 8u32;
    let pos0 = 250usize;
    let add_rows = 12usize;
    let ctx_end = pos0 + add_rows;
    let nparts = 3usize;
    let part_stride = 4usize;
    let slice_count: c_int = 4;
    let k_slice = 2usize;
    let v_slice = 3usize;
    let tg = StateGrowthPolicy {
        start_cap: 4,
        factor: 2,
        max_step: 8,
        align: 4,
        max_cap: 32,
    };

    let mut kr = TestBuf::make_resident(gpu, slot, add_rows * KV_DIM * size_of::<f32>());
    let mut vr = TestBuf::make_resident(gpu, slot, add_rows * KV_DIM * size_of::<f32>());
    let mut kn = TestBuf::make_resident(gpu, slot, HEAD_DIM * size_of::<f32>());
    let mut qb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<u16>());
    let mut kb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let mut vb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let part = TestBuf::make_resident(
        gpu,
        slot,
        BLOCK_SIZE * HEADS * part_stride * (HEAD_DIM + 2) * size_of::<f32>(),
    );
    let out_flat = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<f32>());
    let out_paged = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<f32>());
    let tgt = TestBuf::make_resident(gpu, slot, size_of::<KvTarget>());

    let mut st = 777u64;
    {
        let krp = kr.as_f32_mut();
        let vrp = vr.as_f32_mut();
        for i in 0..(add_rows * KV_DIM) {
            krp[i] = rand_f32(&mut st);
            vrp[i] = rand_f32(&mut st);
        }
    }
    for val in kn.as_f32_mut() {
        *val = 0.7 + 0.3 * rand_f32(&mut st);
    }
    for val in qb.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st));
    }
    {
        let kbp = kb.as_u16_mut();
        let vbp = vb.as_u16_mut();
        for i in 0..(BLOCK_SIZE * KV_DIM) {
            kbp[i] = f32_to_bf16(rand_f32(&mut st));
            vbp[i] = f32_to_bf16(rand_f32(&mut st));
        }
    }

    // BF16 flat vs paged across pages 0 and 1.
    let bf_row = KV_DIM * size_of::<u16>();
    let bf_slice = page_tokens * bf_row;
    let bf_layout = kv_page_layout_init(page_tokens as c_int, bf_slice, slice_count, tg);
    let mut pt_bf = PagedTable::new(gpu, slot, &bf_layout);
    checks.check(
        pt_bf.prepare_write(0, ctx_end as c_int),
        "MTP paged BF16 table allocates 2 pages",
    );
    let mut kc_bf = TestBuf::make_resident(gpu, slot, ctx_end * bf_row);
    let mut vc_bf = TestBuf::make_resident(gpu, slot, ctx_end * bf_row);
    for pos in 0..pos0 {
        {
            let kcp = kc_bf.as_u16_mut();
            let vcp = vc_bf.as_u16_mut();
            for i in 0..KV_DIM {
                kcp[pos * KV_DIM + i] = f32_to_bf16(rand_f32(&mut st));
                vcp[pos * KV_DIM + i] = f32_to_bf16(rand_f32(&mut st));
            }
        }
        let p = pos >> page_shift;
        let in_p = pos & (page_tokens - 1);
        let page = pt_bf.page_bytes_mut(p);
        let k_dst = k_slice * bf_slice + in_p * bf_row;
        let v_dst = v_slice * bf_slice + in_p * bf_row;
        let src_off = pos * bf_row;
        page[k_dst..(k_dst + bf_row)].copy_from_slice(&kc_bf.as_u8()[src_off..(src_off + bf_row)]);
        page[v_dst..(v_dst + bf_row)].copy_from_slice(&vc_bf.as_u8()[src_off..(src_off + bf_row)]);
    }

    let k_off_bf = (k_slice * bf_slice) as u32;
    let v_off_bf = (v_slice * bf_slice) as u32;
    let sp_flat = CtxKvParam {
        rows: add_rows as u32,
        pos0: pos0 as u32,
        ring_rows: 0,
        batched: 0,
        rope_theta: TEST_ROPE_THETA,
        eps: TEST_EPS,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };
    let mut sp_paged = CtxKvParam {
        page_shift,
        k_slice_off: k_off_bf,
        v_slice_off: v_off_bf,
        ..sp_flat
    };
    let ap_flat = AttendParam {
        pos0: ctx_end as u32,
        block: BLOCK_SIZE as u32,
        ring_rows: 0,
        window: 0,
        nparts: nparts as u32,
        part_stride: part_stride as u32,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };
    let mut ap_paged = AttendParam {
        page_shift,
        k_slice_off: k_off_bf,
        v_slice_off: v_off_bf,
        ..ap_flat
    };

    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_store,
        &[
            kr.as_buf(),
            vr.as_buf(),
            kn.as_buf(),
            kc_bf.as_buf(),
            vc_bf.as_buf(),
            tgt.as_buf(),
        ],
        &sp_flat,
        [KV_HEADS as u32, add_rows as u32, 1],
        [HEAD_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            qb.as_buf(),
            kc_bf.as_buf(),
            vc_bf.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap_flat,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_flat.as_buf()],
        &ap_flat,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_store,
        &[
            kr.as_buf(),
            vr.as_buf(),
            kn.as_buf(),
            pt_bf.gpu_addrs(),
            pt_bf.gpu_addrs(),
            tgt.as_buf(),
        ],
        &sp_paged,
        [KV_HEADS as u32, add_rows as u32, 1],
        [HEAD_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part,
        &[
            qb.as_buf(),
            pt_bf.gpu_addrs(),
            pt_bf.gpu_addrs(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap_paged,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_paged.as_buf()],
        &ap_paged,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut worst_bf = 0.0f32;
    for (&a, &b) in out_flat.as_f32().iter().zip(out_paged.as_f32().iter()) {
        worst_bf = worst_bf.max((a - b).abs());
    }
    println!("ink2_mtp paged global BF16 max diff: {worst_bf:.6}");
    checks.check(
        worst_bf < TOL_PAGED,
        "MTP paged global BF16 store+attend matches flat",
    );

    // FP8 flat vs paged across pages 0 and 1.
    let fp8_slice = page_tokens * INK2_FP8_KV_ROW_BYTES;
    let fp8_layout = kv_page_layout_init(page_tokens as c_int, fp8_slice, slice_count, tg);
    let mut pt_fp8 = PagedTable::new(gpu, slot, &fp8_layout);
    checks.check(
        pt_fp8.prepare_write(0, ctx_end as c_int),
        "MTP paged FP8 table allocates 2 pages",
    );
    let mut kc_fp8 = TestBuf::make_resident(gpu, slot, ctx_end * INK2_FP8_KV_ROW_BYTES);
    let mut vc_fp8 = TestBuf::make_resident(gpu, slot, ctx_end * INK2_FP8_KV_ROW_BYTES);
    {
        let kbf = kc_bf.as_u16();
        let vbf = vc_bf.as_u16();
        for pos in 0..pos0 {
            for kh in 0..KV_HEADS {
                let mut khv = [0.0f32; HEAD_DIM];
                let mut vhv = [0.0f32; HEAD_DIM];
                let base = pos * KV_DIM + kh * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    khv[d] = bf16_to_f32(kbf[base + d]);
                    vhv[d] = bf16_to_f32(vbf[base + d]);
                }
                fp8_kv_pack_head(kc_fp8.as_u8_mut(), pos, kh, &khv);
                fp8_kv_pack_head(vc_fp8.as_u8_mut(), pos, kh, &vhv);
            }
            let p = pos >> page_shift;
            let in_p = pos & (page_tokens - 1);
            let page = pt_fp8.page_bytes_mut(p);
            let row_len = INK2_FP8_KV_ROW_BYTES;
            let k_dst = k_slice * fp8_slice + in_p * row_len;
            let v_dst = v_slice * fp8_slice + in_p * row_len;
            let src_off = pos * row_len;
            page[k_dst..(k_dst + row_len)]
                .copy_from_slice(&kc_fp8.as_u8()[src_off..(src_off + row_len)]);
            page[v_dst..(v_dst + row_len)]
                .copy_from_slice(&vc_fp8.as_u8()[src_off..(src_off + row_len)]);
        }
    }

    let k_off_fp8 = (k_slice * fp8_slice) as u32;
    let v_off_fp8 = (v_slice * fp8_slice) as u32;
    sp_paged.k_slice_off = k_off_fp8;
    sp_paged.v_slice_off = v_off_fp8;
    ap_paged.k_slice_off = k_off_fp8;
    ap_paged.v_slice_off = v_off_fp8;

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_store_fp8,
        &[
            kr.as_buf(),
            vr.as_buf(),
            kn.as_buf(),
            kc_fp8.as_buf(),
            vc_fp8.as_buf(),
            tgt.as_buf(),
        ],
        &sp_flat,
        [KV_HEADS as u32, add_rows as u32, 1],
        [HEAD_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_fp8,
        &[
            qb.as_buf(),
            kc_fp8.as_buf(),
            vc_fp8.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap_flat,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_flat.as_buf()],
        &ap_flat,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_store_fp8,
        &[
            kr.as_buf(),
            vr.as_buf(),
            kn.as_buf(),
            pt_fp8.gpu_addrs(),
            pt_fp8.gpu_addrs(),
            tgt.as_buf(),
        ],
        &sp_paged,
        [KV_HEADS as u32, add_rows as u32, 1],
        [HEAD_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_fp8,
        &[
            qb.as_buf(),
            pt_fp8.gpu_addrs(),
            pt_fp8.gpu_addrs(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap_paged,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_paged.as_buf()],
        &ap_paged,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut worst_fp8 = 0.0f32;
    for (&a, &b) in out_flat.as_f32().iter().zip(out_paged.as_f32().iter()) {
        worst_fp8 = worst_fp8.max((a - b).abs());
    }
    println!("ink2_mtp paged global FP8 max diff: {worst_fp8:.6}");
    checks.check(
        worst_fp8 < TOL_PAGED,
        "MTP paged global FP8 store+attend matches flat",
    );
}

/// Verifies shared-KV block attention and the factored Markov RNN + pruned unembed pipeline.
fn test_fast_mtp_kernels(gpu: *mut Gpu, slot: *mut MemorySlot, checks: &mut Checks) {
    let k_part = find_kernel(gpu, c"ink2_mtp_attend_part");
    let k_part_blk = find_kernel(gpu, c"ink2_mtp_attend_part_block");
    let k_part_fp8 = find_kernel(gpu, c"ink2_mtp_attend_part_fp8");
    let k_part_fp8_blk = find_kernel(gpu, c"ink2_mtp_attend_part_fp8_block");
    let k_comb = find_kernel(gpu, c"ink2_mtp_attend_combine");

    let ring = 40usize;
    let window = 32usize;
    let pos0 = 50usize;
    let nparts = 3usize;
    let part_stride = 4usize;

    let mut qb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<u16>());
    let mut kc = TestBuf::make_resident(gpu, slot, ring * KV_DIM * size_of::<u16>());
    let mut vc = TestBuf::make_resident(gpu, slot, ring * KV_DIM * size_of::<u16>());
    let mut kc8 = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let mut vc8 = TestBuf::make_resident(gpu, slot, ring * INK2_FP8_KV_ROW_BYTES);
    let mut kb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let mut vb = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * KV_DIM * size_of::<u16>());
    let part = TestBuf::make_resident(
        gpu,
        slot,
        BLOCK_SIZE * HEADS * part_stride * (HEAD_DIM + 2) * size_of::<f32>(),
    );
    let out_ref = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<f32>());
    let out_blk = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * Q_DIM * size_of::<f32>());

    let mut st = 707u64;
    for val in qb.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st));
    }
    {
        let kcp = kc.as_u16_mut();
        let vcp = vc.as_u16_mut();
        for i in 0..(ring * KV_DIM) {
            kcp[i] = f32_to_bf16(rand_f32(&mut st));
            vcp[i] = f32_to_bf16(rand_f32(&mut st));
        }
    }
    {
        let k8 = kc8.as_u8_mut();
        let v8 = vc8.as_u8_mut();
        for r in 0..ring {
            for kh in 0..KV_HEADS {
                let mut kf = [0.0f32; HEAD_DIM];
                let mut vf = [0.0f32; HEAD_DIM];
                for d in 0..HEAD_DIM {
                    kf[d] = rand_f32(&mut st);
                    vf[d] = rand_f32(&mut st);
                }
                fp8_kv_pack_head(k8, r, kh, &kf);
                fp8_kv_pack_head(v8, r, kh, &vf);
            }
        }
    }
    {
        let kbp = kb.as_u16_mut();
        let vbp = vb.as_u16_mut();
        for i in 0..(BLOCK_SIZE * KV_DIM) {
            kbp[i] = f32_to_bf16(rand_f32(&mut st));
            vbp[i] = f32_to_bf16(rand_f32(&mut st));
        }
    }

    let ap = AttendParam {
        pos0: pos0 as u32,
        block: BLOCK_SIZE as u32,
        ring_rows: ring as u32,
        window: window as u32,
        nparts: nparts as u32,
        part_stride: part_stride as u32,
        page_shift: 0,
        k_slice_off: 0,
        v_slice_off: 0,
    };
    // SAFETY: `gpu` is live.
    let mut cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part,
        &[
            qb.as_buf(),
            kc.as_buf(),
            vc.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_ref.as_buf()],
        &ap,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_blk,
        &[
            qb.as_buf(),
            kc.as_buf(),
            vc.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap,
        [(HEADS * 2) as u32, nparts as u32, 1],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_blk.as_buf()],
        &ap,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut worst_bf = 0.0f32;
    for (&a, &b) in out_ref.as_f32().iter().zip(out_blk.as_f32().iter()) {
        worst_bf = worst_bf.max((a - b).abs());
    }
    println!("ink2_mtp_attend_part_block BF16 max diff: {worst_bf:.6}");
    checks.check(
        worst_bf < TOL_F32,
        "ink2_mtp_attend_part_block matches reference",
    );

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_part_fp8,
        &[
            qb.as_buf(),
            kc8.as_buf(),
            vc8.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap,
        [KV_HEADS as u32, nparts as u32, BLOCK_SIZE as u32],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_ref.as_buf()],
        &ap,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_part_fp8_blk,
        &[
            qb.as_buf(),
            kc8.as_buf(),
            vc8.as_buf(),
            kb.as_buf(),
            vb.as_buf(),
            part.as_buf(),
        ],
        &ap,
        [(HEADS * 2) as u32, nparts as u32, 1],
        [ATTEND_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_comb,
        &[part.as_buf(), out_blk.as_buf()],
        &ap,
        [HEADS as u32, BLOCK_SIZE as u32, 1],
        [COMBINE_THREADS, 1, 1],
    );
    commit_and_sync(gpu, &mut cmd);

    let mut worst_fp8 = 0.0f32;
    for (&a, &b) in out_ref.as_f32().iter().zip(out_blk.as_f32().iter()) {
        worst_fp8 = worst_fp8.max((a - b).abs());
    }
    println!("ink2_mtp_attend_part_fp8_block FP8 max diff: {worst_fp8:.6}");
    checks.check(
        worst_fp8 < TOL_F32,
        "ink2_mtp_attend_part_fp8_block matches reference",
    );

    // Factored Markov RNN + Cauchy-Schwarz pruned unembed across 5 steps.
    let k_build = find_kernel(gpu, c"ink2_mtp_build_markov_unembed");
    let k_hadd = find_kernel(gpu, c"ink2_mtp_h_add_bias");
    let k_base_p = find_kernel(gpu, c"ink2_mtp_base_unembed_part");
    let k_base_f = find_kernel(gpu, c"ink2_mtp_base_argmax_final");
    let k_rnn_st = find_kernel(gpu, c"ink2_mtp_rnn_static");
    let k_rnn_dy = find_kernel(gpu, c"ink2_mtp_rnn_dyn");
    let k_gru_b = find_kernel(gpu, c"ink2_mtp_markov_gru_bound");
    let k_mk_p = find_kernel(gpu, c"ink2_mtp_markov_argmax_part");
    let k_fin = find_kernel(gpu, c"ink2_mtp_unembed_argmax_final");

    let vocab = 357u32;
    let dim = 256u32;
    let rank = 256u32;
    let steps = 5u32;
    let rnn_out = 3 * rank;
    let rnn_in = 2 * rank + 2 * dim;
    let mk_nparts = vocab.div_ceil(ARGMAX_PART_ROWS);
    let frnn_ring = 8u32;
    let pos_mk = 5u32;

    let vocab_us = vocab as usize;
    let dim_us = dim as usize;
    let rank_us = rank as usize;
    let steps_us = steps as usize;
    let rnn_out_us = rnn_out as usize;
    let rnn_in_us = rnn_in as usize;
    let mk_nparts_us = mk_nparts as usize;
    let frnn_ring_us = frnn_ring as usize;

    let mut uw = TestBuf::make_resident(gpu, slot, vocab_us * dim_us * size_of::<u16>());
    let mut hout = TestBuf::make_resident(gpu, slot, dim_us * rank_us * size_of::<u16>());
    let mut hbias = TestBuf::make_resident(gpu, slot, dim_us * size_of::<f32>());
    let u_unit = TestBuf::make_resident(gpu, slot, vocab_us * rank_us * size_of::<u16>());
    let u_norm = TestBuf::make_resident(gpu, slot, vocab_us * size_of::<f32>());
    let mut hfin = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * dim_us * size_of::<f32>());
    let hbase = TestBuf::make_resident(gpu, slot, steps_us * dim_us * size_of::<f32>());
    let blog = TestBuf::make_resident(gpu, slot, steps_us * vocab_us * size_of::<f32>());
    let bparts =
        TestBuf::make_resident(gpu, slot, steps_us * mk_nparts_us * size_of::<ArgmaxPair>());
    let bbest = TestBuf::make_resident(gpu, slot, steps_us * size_of::<i32>());
    let mut rproj = TestBuf::make_resident(gpu, slot, rnn_out_us * rnn_in_us * size_of::<u16>());
    let mut rbias = TestBuf::make_resident(gpu, slot, rnn_out_us * size_of::<f32>());
    let mut frnn = TestBuf::make_resident(gpu, slot, frnn_ring_us * dim_us * size_of::<f32>());
    let mut mw1 = TestBuf::make_resident(gpu, slot, vocab_us * rank_us * size_of::<u16>());
    let pstat = TestBuf::make_resident(gpu, slot, steps_us * rnn_out_us * size_of::<f32>());
    let pout = TestBuf::make_resident(gpu, slot, rnn_out_us * size_of::<f32>());
    let rstate = TestBuf::make_resident(gpu, slot, rank_us * size_of::<f32>());
    let lat = TestBuf::make_resident(gpu, slot, rank_us * size_of::<f32>());
    let sbound = TestBuf::make_resident(gpu, slot, 2 * size_of::<f32>());
    let mk_parts = TestBuf::make_resident(gpu, slot, mk_nparts_us * size_of::<ArgmaxPair>());
    let mut tok = TestBuf::make_resident(gpu, slot, BLOCK_SIZE * size_of::<i32>());

    for val in uw.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st) * 0.25);
    }
    for val in hout.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st) * 0.15);
    }
    for val in hbias.as_f32_mut() {
        *val = rand_f32(&mut st) * 0.1;
    }
    for val in hfin.as_f32_mut() {
        *val = rand_f32(&mut st) * 0.5;
    }
    for val in rproj.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st) * 0.1);
    }
    for val in rbias.as_f32_mut() {
        *val = rand_f32(&mut st) * 0.1;
    }
    for val in frnn.as_f32_mut() {
        *val = rand_f32(&mut st) * 0.5;
    }
    for val in mw1.as_u16_mut() {
        *val = f32_to_bf16(rand_f32(&mut st) * 0.2);
    }
    tok.as_i32_mut()[0] = 17;

    let bp = BuildParam { vocab, dim, rank };
    let ndim = [steps, dim];
    let basep = BaseParam {
        m: steps,
        vocab,
        k: dim,
        nparts: mk_nparts,
    };
    let mut rp = RnnParam {
        steps,
        step_idx: 0,
        pos0: pos_mk,
        frnn_ring,
        dim,
        rank,
        rnn_out,
        rnn_in,
    };
    let rnn_tgs = rnn_out.div_ceil(FAST_ROW_TILE);

    // SAFETY: `gpu` is live.
    cmd = unsafe { gpu_begin(gpu) };
    run_op(
        &mut cmd,
        k_build,
        &[uw.as_buf(), hout.as_buf(), u_unit.as_buf(), u_norm.as_buf()],
        &bp,
        [vocab.div_ceil(FAST_ROW_TILE), 1, 1],
        [BUILD_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_hadd,
        &[hfin.as_buf(), hbias.as_buf(), hbase.as_buf()],
        &ndim,
        [(steps * dim).div_ceil(ROW_THREADS), 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_base_p,
        &[uw.as_buf(), hbase.as_buf(), blog.as_buf(), bparts.as_buf()],
        &basep,
        [mk_nparts, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_base_f,
        &[bparts.as_buf(), bbest.as_buf()],
        &mk_nparts,
        [steps, 1, 1],
        [ROW_THREADS, 1, 1],
    );
    run_op(
        &mut cmd,
        k_rnn_st,
        &[
            rproj.as_buf(),
            rbias.as_buf(),
            hfin.as_buf(),
            frnn.as_buf(),
            pstat.as_buf(),
        ],
        &rp,
        [rnn_tgs, 1, 1],
        [ROW_THREADS, 1, 1],
    );

    for s in 1..=steps {
        rp.step_idx = s;
        run_op(
            &mut cmd,
            k_rnn_dy,
            &[
                rproj.as_buf(),
                rstate.as_buf(),
                mw1.as_buf(),
                tok.as_buf(),
                pstat.as_buf(),
                pout.as_buf(),
            ],
            &rp,
            [rnn_tgs, 1, 1],
            [ROW_THREADS, 1, 1],
        );
        let mp = MkParam {
            step_idx: s,
            vocab,
            rank,
            cap: LOGIT_CAP,
        };
        run_op(
            &mut cmd,
            k_gru_b,
            &[
                pout.as_buf(),
                rstate.as_buf(),
                lat.as_buf(),
                blog.as_buf(),
                bbest.as_buf(),
                u_unit.as_buf(),
                u_norm.as_buf(),
                sbound.as_buf(),
            ],
            &mp,
            [1, 1, 1],
            [rank, 1, 1],
        );
        run_op(
            &mut cmd,
            k_mk_p,
            &[
                blog.as_buf(),
                u_unit.as_buf(),
                u_norm.as_buf(),
                lat.as_buf(),
                sbound.as_buf(),
                mk_parts.as_buf(),
            ],
            &mp,
            [mk_nparts, 1, 1],
            [ROW_THREADS, 1, 1],
        );
        // SAFETY: Binds `tok` at byte offset `s * size_of::<i32>()` for step `s`'s winner.
        unsafe {
            gpu_select_kernel(&raw mut cmd, k_fin);
            gpu_bind_buffer(&raw mut cmd, 0, mk_parts.as_buf(), 0);
            gpu_bind_buffer(
                &raw mut cmd,
                1,
                tok.as_buf(),
                (s as usize) * size_of::<i32>(),
            );
            gpu_copy_bytes(
                &raw mut cmd,
                2,
                ptr::from_ref(&mk_nparts).cast::<c_void>(),
                size_of::<u32>(),
            );
            gpu_run_kernel(&raw mut cmd, 1, 1, 1, ROW_THREADS, 1, 1);
        }
    }
    commit_and_sync(gpu, &mut cmd);

    let uwp = uw.as_u16();
    let houtp = hout.as_u16();
    let hbiasp = hbias.as_f32();
    let hfinp = hfin.as_f32();
    let rprojp = rproj.as_u16();
    let rbiasp = rbias.as_f32();
    let frnnp = frnn.as_f32();
    let mw1p = mw1.as_u16();
    let tokp = tok.as_i32();

    let mut cpu_state = vec![0.0f32; rank_us];
    let mut cpu_joint = vec![0.0f32; rnn_in_us];
    let mut cpu_proj = vec![0.0f32; rnn_out_us];
    let mut cpu_lat = vec![0.0f32; rank_us];
    let mut cpu_heff = vec![0.0f32; dim_us];
    let mut cpu_tok = [0i32; BLOCK_SIZE];
    cpu_tok[0] = 17;
    let mut all_match = true;
    let fr_slot = ((pos_mk - 1) % frnn_ring) as usize;

    for s in 1..=steps_us {
        if s == 1 {
            cpu_joint[..rank_us].fill(0.0);
        } else {
            cpu_joint[..rank_us].copy_from_slice(&cpu_state);
        }
        let prev = cpu_tok[s - 1] as usize;
        for j in 0..rank_us {
            cpu_joint[rank_us + j] = bf16_to_f32(mw1p[prev * rank_us + j]);
        }
        cpu_joint[(2 * rank_us)..(2 * rank_us + dim_us)]
            .copy_from_slice(&hfinp[(s * dim_us)..((s + 1) * dim_us)]);
        cpu_joint[(2 * rank_us + dim_us)..(2 * rank_us + 2 * dim_us)]
            .copy_from_slice(&frnnp[(fr_slot * dim_us)..((fr_slot + 1) * dim_us)]);
        for (r, slot_proj) in cpu_proj.iter_mut().enumerate() {
            let mut acc = f64::from(rbiasp[r]);
            let row = &rprojp[(r * rnn_in_us)..((r + 1) * rnn_in_us)];
            for (&wc, &jv) in row.iter().zip(cpu_joint.iter()) {
                acc += f64::from(bf16_to_f32(wc)) * f64::from(jv);
            }
            *slot_proj = acc as f32;
        }
        for j in 0..rank_us {
            let g_val = 1.0 / (1.0 + (-cpu_proj[j]).exp());
            let c_val = cpu_proj[rank_us + j].tanh();
            let ps = if s == 1 { 0.0 } else { cpu_state[j] };
            cpu_state[j] = c_val + g_val * (ps - c_val);
            cpu_lat[j] = cpu_proj[2 * rank_us + j].tanh();
        }
        for (d, slot_h) in cpu_heff.iter_mut().enumerate() {
            let mut acc = f64::from(hfinp[s * dim_us + d] + hbiasp[d]);
            let row = &houtp[(d * rank_us)..((d + 1) * rank_us)];
            for (&wc, &lv) in row.iter().zip(cpu_lat.iter()) {
                acc += f64::from(bf16_to_f32(wc)) * f64::from(lv);
            }
            *slot_h = acc as f32;
        }
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = -1i32;
        for v in 0..vocab_us {
            let mut acc = 0.0f64;
            let row = &uwp[(v * dim_us)..((v + 1) * dim_us)];
            for (&wc, &hv) in row.iter().zip(cpu_heff.iter()) {
                acc += f64::from(bf16_to_f32(wc)) * f64::from(hv);
            }
            let lv = LOGIT_CAP * ((acc as f32) / LOGIT_CAP).tanh();
            if lv > best_v {
                best_v = lv;
                best_i = v as i32;
            }
        }
        cpu_tok[s] = best_i;
        if tokp[s] != best_i {
            all_match = false;
        }
    }
    println!(
        "factored Markov 5-step tokens: GPU [{},{},{},{},{}] vs CPU [{},{},{},{},{}]",
        tokp[1],
        tokp[2],
        tokp[3],
        tokp[4],
        tokp[5],
        cpu_tok[1],
        cpu_tok[2],
        cpu_tok[3],
        cpu_tok[4],
        cpu_tok[5]
    );
    checks.check(
        all_match,
        "factored Markov RNN + Cauchy-Schwarz unembed matches CPU reference",
    );
}

/// Runs all Inkling-2-Mini MTP Metal kernel checks against CPU references.
#[test]
#[ignore = "requires Metal GPU"]
fn gpu_inkling2_mtp() {
    let ctx = TestGpu::new();
    let mut checks = Checks::new();
    test_fuse_norm(ctx.gpu, ctx.slot, &mut checks);
    test_ctx_kv_store(ctx.gpu, ctx.slot, &mut checks);
    test_ctx_kv_store_fp8(ctx.gpu, ctx.slot, &mut checks);
    test_block_init_and_qk(ctx.gpu, ctx.slot, &mut checks);
    test_attend(ctx.gpu, ctx.slot, &mut checks);
    test_attend_fp8(ctx.gpu, ctx.slot, &mut checks);
    test_paged_global_mtp(ctx.gpu, ctx.slot, &mut checks);
    ctx.drain();
    test_swiglu_and_markov(ctx.gpu, ctx.slot, &mut checks);
    test_unembed_argmax(ctx.gpu, ctx.slot, &mut checks);
    test_fast_mtp_kernels(ctx.gpu, ctx.slot, &mut checks);
    assert_eq!(
        checks.failures, 0,
        "{} MTP GPU check(s) failed",
        checks.failures
    );
}
