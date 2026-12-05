//! Weight groups that admit, load, convert, track residency for, and evict GPU weights together.
//!
//! Each `WeightGroup` owns a single `MemorySlot` registered in a model's
//! `MemoryAccount`. Weights may be raw tensors (aligned for direct uncached I/O
//! or read in whole 16 KiB sectors), compressed NVFP4 scales, FP32 vectors or
//! elementwise products, row-padded BF16 matrices, quantized matrices expanded
//! to BF16, caller-generated buffers, or buffer aliases.

use core::cell::Cell;
use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicI32, Ordering};
use std::alloc::{Layout, alloc_zeroed, dealloc};

use crate::base::{die_msg, is_shutdown_requested};
use crate::bytes::ModelBytes;
use crate::gpu::{
    Buf, Gpu, gpu_alloc, gpu_commit_residency, gpu_free, gpu_round_up_to_pages, gpu_set_resident,
};
use crate::memory::{
    MemoryAccount, MemoryAdmission, MemoryKind, MemoryRole, MemorySlot, memory_admit,
    memory_host_alloc_required, memory_host_free, memory_pin, memory_ready, memory_set_ready,
    memory_shrink, memory_slot_init, memory_slot_remove, memory_slot_set_role, memory_touch,
};
use crate::traits::{PinTarget, WeightGroupBackend, WeightGroupHandle};

/// Maximum number of dimensions stored inside a `Tensor` shape array.
pub const TENSOR_MAX_DIMS: usize = 5;

/// Vector conversion flag adding a scalar constant before optional exponentiation.
pub const WEIGHT_ADD: c_int = 1;
/// Vector conversion flag exponentiating each element after addition and multiplication.
pub const WEIGHT_EXP: c_int = 2;

/// Callback populating a newly allocated GPU buffer from copied parameter bytes.
pub type WeightFill = unsafe extern "C" fn(buffer: *mut Buf, parameters: *const c_void);

/// Sector alignment (16 KiB) required so uncached reads bypass the macOS page cache.
const READ_ALIGN: usize = 16_384;
/// Maximum byte length of a single sector-aligned `pread` chunk (16 MiB).
const READ_PIECE: usize = 16 << 20;
/// Extra padding bytes allocated for aligned direct-I/O tensor buffers (two 16 KiB sectors).
const ALIGNED_EXTRA_BYTES: u64 = 2 * READ_ALIGN as u64;
/// Alignment used for copied `WeightFill` parameter blocks (matches `max_align_t` on arm64).
const PARAM_ALIGN: usize = 16;

/// Number of rows grouped inside one compressed scale slab.
const CSF_SLAB_ROWS: usize = 16;
/// Number of 4-bit nibble offsets packed into one byte.
const CSF_NIBBLES_PER_BYTE: usize = 2;
/// Largest row base allowing all 4-bit offsets (`0..=15`) to fit inside `u8`.
const CSF_MAX_BASE: u8 = 240;
/// Maximum total elements addressable by 24-bit compressed scale exception positions.
const CSF_MAX_ELEMENTS: usize = 1 << 24;
/// Bitmask extracting the 4-bit scale offset nibble.
const CSF_NIBBLE_MASK: u8 = 0x0f;
/// Bit width of one packed scale offset nibble.
const CSF_NIBBLE_BITS: usize = 4;
/// Bitmask extracting the 24-bit element index from an exception word.
const CSF_POS_MASK: u32 = 0x00ff_ffff;
/// Bit shift extracting the replacement scale byte from an exception word.
const CSF_VAL_SHIFT: u32 = 24;
/// Byte size of one `u32` compressed scale exception entry.
const CSF_EXCEPTION_BYTES: u64 = 4;

/// Elements streamed per chunk when converting vectors on the stack.
const VECTOR_CHUNK_ELEMS: usize = 4096;
/// Byte width of one BF16 or FP16 element.
const HALF_BYTES: usize = 2;
/// Byte width of one FP32 element.
const FP32_BYTES: usize = 4;
/// Stack buffer capacity in bytes for one vector conversion chunk.
const VECTOR_CHUNK_BYTES: usize = VECTOR_CHUNK_ELEMS * FP32_BYTES;

/// IEEE-754 binary16 sign bit mask.
const F16_SIGN_MASK: u16 = 0x8000;
/// IEEE-754 binary16 exponent shift.
const F16_EXP_SHIFT: u32 = 10;
/// IEEE-754 binary16 5-bit exponent mask.
const F16_EXP_MASK: u16 = 0x1f;
/// IEEE-754 binary16 10-bit significand mask.
const F16_FRAC_MASK: u16 = 0x03ff;
/// Implicit leading bit of a normalized binary16 significand.
const F16_IMPLICIT_BIT: u32 = 0x0400;
/// Difference between binary32 exponent bias (`127`) and binary16 bias (`15`).
const F16_TO_F32_BIAS_DIFF: u32 = 112;
/// Exponent bias assigned to the largest binary16 subnormal before normalization.
const F16_SUBNORMAL_EXP: u32 = 113;
/// Left shift placing a binary16 significand at the top of a binary32 significand.
const F16_TO_F32_FRAC_SHIFT: u32 = 13;
/// Quiet NaN payload mask matching IEEE-754 binary32 quiet NaN promotion.
const F32_QNAN_BITS: u32 = 0x7fc0_0000;
/// Positive infinity bit pattern for IEEE-754 binary32.
const F32_INF_BITS: u32 = 0x7f80_0000;
/// Bit shift of the IEEE-754 binary32 exponent field.
const F32_EXP_SHIFT: u32 = 23;
/// Subnormal bit pattern representing `2^-127` in IEEE-754 binary32.
const F32_TWO_POW_NEG_127_BITS: u32 = 0x0040_0000;
/// Difference between binary32 bias (`127`) and FP8 E4M3 bias (`7`).
const E4M3_TO_F32_BIAS_DIFF: u32 = 120;
/// Exponent bits for `2^-9` used to decode FP8 E4M3 subnormals.
const E4M3_SUBNORMAL_SCALE_BITS: u32 = (127 - 9) << F32_EXP_SHIFT;
/// Step size `1/8` of the 3-bit FP8 E4M3 mantissa.
const E4M3_MANTISSA_STEP: f32 = 0.125;
/// Rounding tie constant for round-to-nearest-even conversion from FP32 to BF16.
const BF16_ROUND_BIAS: u32 = 0x7fff;
/// Columns sharing one FP8 E4M3 scale in NVFP4 weights.
const NVFP4_GROUP_COLS: usize = 16;
/// Columns sharing one E8M0 scale in block-scaled FP8 E4M3 weights.
const E8M0_GROUP_COLS: usize = 32;
/// Positive magnitudes encoded by the low 3 bits of an NVFP4 nibble.
const NVFP4_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Checkpoint tensor descriptor matching `Tensor` in `src/engine/safetensors.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Tensor {
    /// Open file descriptor containing the tensor bytes.
    pub fd: c_int,
    /// Byte offset where the tensor begins inside `fd`.
    pub off: u64,
    /// Byte length of the tensor payload.
    pub size: u64,
    /// Type tag (`'b'`, `'h'`, `'f'`, `'8'`, `'e'`, `'i'`, `'u'`, `'U'`, `'l'`, or `'?'`).
    pub dtype: c_int,
    /// Dimensions ordered from slowest to fastest axis.
    pub shape: [i64; TENSOR_MAX_DIMS],
    /// Number of valid dimensions in `shape`.
    pub ndim: c_int,
}

#[allow(improper_ctypes)]
unsafe extern "C" {
    /// Reads `len` bytes at `off` from `fd` into sector-padded GPU buffer `dst`.
    fn io_read(fd: c_int, off: u64, len: u64, dst: *mut Buf);
}

/// Non-zero when a process stop request aborts in-progress weight loads.
static STOP_ON_QUIT: AtomicI32 = AtomicI32::new(0);

thread_local! {
    /// Active weight group currently running fill callbacks on this thread.
    static READING_GROUP: Cell<*mut WeightGroup> = const { Cell::new(ptr::null_mut()) };
}

/// Returns whether a load should abort because quitting stops loads and shutdown was requested.
fn quitting() -> bool {
    STOP_ON_QUIT.load(Ordering::Relaxed) != 0 && is_shutdown_requested()
}

/// Low-level GPU and I/O hooks overridden inside unit tests when no Metal device is used.
#[cfg(test)]
#[derive(Clone, Copy)]
struct TestOps {
    /// Replacement for `libc::pread`.
    pread: unsafe fn(c_int, *mut c_void, usize, libc::off_t) -> isize,
    /// Replacement for `gpu_alloc`.
    gpu_alloc: unsafe fn(*mut Gpu, *mut MemorySlot, usize) -> Buf,
    /// Replacement for `gpu_free`.
    gpu_free: unsafe fn(*mut Buf),
    /// Replacement for `gpu_round_up_to_pages`.
    gpu_round_up_to_pages: unsafe fn(usize) -> usize,
    /// Replacement for `gpu_set_resident`.
    gpu_set_resident: unsafe fn(*const Buf, c_int),
    /// Replacement for `gpu_commit_residency`.
    gpu_commit_residency: unsafe fn(*mut Gpu),
    /// Replacement for `io_read`.
    io_read: unsafe fn(c_int, u64, u64, *mut Buf),
}

#[cfg(test)]
thread_local! {
    /// Optional per-thread I/O and GPU override active during unit tests.
    static TEST_OPS: Cell<Option<TestOps>> = const { Cell::new(None) };
}

/// Calls `libc::pread` (or the active unit-test hook).
unsafe fn ops_pread(fd: c_int, buf: *mut c_void, count: usize, offset: libc::off_t) -> isize {
    #[cfg(test)]
    if let Some(ops) = TEST_OPS.get() {
        // SAFETY: Test hook obeys `pread` parameter contracts.
        return unsafe { (ops.pread)(fd, buf, count, offset) };
    }
    // SAFETY: Caller supplies a valid writable buffer of `count` bytes and open `fd`.
    unsafe { libc::pread(fd, buf, count, offset) }
}

/// Calls `gpu_alloc` (or the active unit-test hook).
unsafe fn ops_gpu_alloc(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
    #[cfg(test)]
    if let Some(ops) = TEST_OPS.get() {
        // SAFETY: Test hook obeys `gpu_alloc` parameter contracts.
        return unsafe { (ops.gpu_alloc)(gpu, slot, size) };
    }
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe { gpu_alloc(gpu, slot, size) }
}

/// Calls `gpu_free` (or the active unit-test hook).
unsafe fn ops_gpu_free(buf: *mut Buf) {
    #[cfg(test)]
    if let Some(ops) = TEST_OPS.get() {
        // SAFETY: Test hook obeys `gpu_free` parameter contracts.
        unsafe { (ops.gpu_free)(buf) };
        return;
    }
    // SAFETY: Caller supplies a valid `Buf` pointer.
    unsafe { gpu_free(buf) };
}

/// Calls `gpu_round_up_to_pages` (or the active unit-test hook).
unsafe fn ops_gpu_round_up_to_pages(size: usize) -> usize {
    #[cfg(test)]
    if let Some(ops) = TEST_OPS.get() {
        // SAFETY: Test hook obeys `gpu_round_up_to_pages` contract.
        return unsafe { (ops.gpu_round_up_to_pages)(size) };
    }
    // SAFETY: Pure page-rounding helper.
    unsafe { gpu_round_up_to_pages(size) }
}

/// Calls `gpu_set_resident` (or the active unit-test hook).
unsafe fn ops_gpu_set_resident(buf: *const Buf, resident: c_int) {
    #[cfg(test)]
    if let Some(ops) = TEST_OPS.get() {
        // SAFETY: Test hook obeys `gpu_set_resident` contract.
        unsafe { (ops.gpu_set_resident)(buf, resident) };
        return;
    }
    // SAFETY: Caller supplies a valid `Buf` pointer.
    unsafe { gpu_set_resident(buf, resident) };
}

/// Calls `gpu_commit_residency` (or the active unit-test hook).
unsafe fn ops_gpu_commit_residency(gpu: *mut Gpu) {
    #[cfg(test)]
    if let Some(ops) = TEST_OPS.get() {
        // SAFETY: Test hook obeys `gpu_commit_residency` contract.
        unsafe { (ops.gpu_commit_residency)(gpu) };
        return;
    }
    // SAFETY: Caller supplies a valid `Gpu` handle.
    unsafe { gpu_commit_residency(gpu) };
}

/// Calls `io_read` (or the active unit-test hook).
unsafe fn ops_io_read(fd: c_int, off: u64, len: u64, dst: *mut Buf) {
    #[cfg(test)]
    if let Some(ops) = TEST_OPS.get() {
        // SAFETY: Test hook obeys `io_read` contract.
        unsafe { (ops.io_read)(fd, off, len, dst) };
        return;
    }
    // SAFETY: Caller supplies valid `fd`, range, and destination `Buf`.
    unsafe { io_read(fd, off, len, dst) };
}

/// Owned 16-byte-aligned byte block storing copied parameters for a `WeightFill` callback.
struct AlignedParams {
    /// Aligned heap pointer, or null when `size == 0`.
    ptr: *mut u8,
    /// Allocation byte length.
    size: usize,
}

impl AlignedParams {
    /// Returns an empty parameter block represented as a null pointer.
    const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            size: 0,
        }
    }

    /// Copies `size` bytes from `src` into a 16-byte-aligned heap allocation.
    ///
    /// # Safety
    /// When `size > 0`, `src` must point to `size` readable bytes.
    unsafe fn copy_from(src: *const c_void, size: usize) -> Self {
        if size == 0 {
            return Self::empty();
        }
        let layout = Layout::from_size_align(size, PARAM_ALIGN)
            .unwrap_or_else(|_| die_msg("out of memory for weight metadata"));
        // SAFETY: `size > 0` and `PARAM_ALIGN` is a power of two.
        let dst = unsafe { alloc_zeroed(layout) };
        if dst.is_null() {
            die_msg("out of memory for weight metadata");
        }
        // SAFETY: Caller provides `size` readable bytes at `src`, disjoint from fresh `dst`.
        unsafe { ptr::copy_nonoverlapping(src.cast::<u8>(), dst, size) };
        Self { ptr: dst, size }
    }

    /// Returns the raw const pointer passed to `WeightFill`.
    const fn as_ptr(&self) -> *const c_void {
        self.ptr.cast::<c_void>()
    }
}

impl Drop for AlignedParams {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.size > 0 {
            if let Ok(layout) = Layout::from_size_align(self.size, PARAM_ALIGN) {
                // SAFETY: `self.ptr` was allocated with this exact layout.
                unsafe { dealloc(self.ptr, layout) };
            }
            self.ptr = ptr::null_mut();
            self.size = 0;
        }
    }
}

/// Sector-aligned temporary buffer freed automatically when a read finishes.
struct AlignedReadBuf {
    /// Base pointer aligned to `READ_ALIGN`.
    ptr: *mut u8,
}

impl AlignedReadBuf {
    /// Allocates `size` bytes aligned to `READ_ALIGN` via `posix_memalign`.
    fn alloc(size: usize) -> Self {
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `READ_ALIGN` is a power-of-two multiple of `size_of::<*mut c_void>()`.
        let rc = unsafe { libc::posix_memalign(&raw mut raw, READ_ALIGN, size) };
        if rc != 0 || raw.is_null() {
            die_msg(&format!("out of memory for a {size}-byte read buffer"));
        }
        Self {
            ptr: raw.cast::<u8>(),
        }
    }
}

impl Drop for AlignedReadBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was returned by `posix_memalign`.
            unsafe { libc::free(self.ptr.cast::<c_void>()) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// One registered buffer or alias inside a `WeightGroup`.
struct WeightItem {
    /// Destination buffer descriptor updated on load and cleared on unload.
    target: *mut Buf,
    /// Source buffer copied on load when this item is an alias, or null.
    alias: *const Buf,
    /// Requested allocation size in bytes (`0` for aliases).
    bytes: usize,
    /// Callback that fills `target` on load (`None` for aliases).
    fill: Option<WeightFill>,
    /// Copied 16-byte-aligned parameter payload passed to `fill`.
    parameters: AlignedParams,
}

/// Group of GPU weight buffers admitted, loaded, and evicted as one memory slot.
pub struct WeightGroup {
    /// Metal device handle that owns the group's buffers.
    gpu: *mut Gpu,
    /// Intrusive accounting slot linked into the owning `MemoryAccount`.
    slot: MemorySlot,
    /// Registered weight buffers and aliases in load order.
    items: Vec<WeightItem>,
    /// Sum of page-rounded buffer bytes across non-alias items.
    required: u64,
    /// Largest temporary host staging allocation required by any single conversion.
    scratch: u64,
    /// Cumulative bytes read during the current load pass.
    read_bytes: u64,
    /// `ECANCELED` when a stop request ended the current load, otherwise `0`.
    read_error: c_int,
}

/// Parameters stored for a raw tensor copy.
#[repr(C)]
#[derive(Clone, Copy)]
struct RawParams {
    /// Source tensor descriptor.
    tensor: Tensor,
    /// Non-zero when reading straight into a 32 KiB-padded buffer via `io_read`.
    aligned: c_int,
}

/// Parameters stored for compressed NVFP4 scale decoding.
#[repr(C)]
#[derive(Clone, Copy)]
struct CompressedScaleParams {
    /// U8 slab tensor holding bases and packed nibble offsets.
    fixed: Tensor,
    /// U32 exception tensor holding sorted `(value << 24 | position)` entries.
    exceptions: Tensor,
    /// Matrix row count.
    rows: c_int,
    /// Matrix column count.
    cols: c_int,
}

/// Parameters stored for FP32 vector conversions and elementwise products.
#[repr(C)]
#[derive(Clone, Copy)]
struct VectorParams {
    /// First (or only) input vector tensor.
    first: Tensor,
    /// Second input vector tensor when `product != 0`.
    second: Tensor,
    /// Scalar offset added when `operations & WEIGHT_ADD != 0`.
    add: f32,
    /// Bitmask of `WEIGHT_ADD` and `WEIGHT_EXP`.
    operations: c_int,
    /// Non-zero when multiplying `first` elementwise by `second`.
    product: c_int,
}

/// Parameters stored for row-padded BF16 matrices.
#[repr(C)]
#[derive(Clone, Copy)]
struct PaddedParams {
    /// Source BF16 matrix tensor.
    tensor: Tensor,
    /// Padded output row stride in BF16 elements.
    stride: c_int,
}

/// Parameters stored for quantized matrices expanded to padded BF16 rows.
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpandedParams {
    /// Source quantized weight tensor.
    weight: Tensor,
    /// Block scale tensor (empty when `kind` is neither `'n'` nor `'m'`).
    scales: Tensor,
    /// Quantization kind (`'n'` NVFP4, `'m'` block-scaled E4M3, other plain E4M3).
    kind: c_int,
    /// Logical column count before padding.
    cols: c_int,
    /// Padded output row stride in BF16 elements.
    stride: c_int,
}

/// Eviction callback freeing every non-alias buffer in `context` and committing residency.
unsafe extern "C" fn unload(context: *mut c_void) {
    let group = context.cast::<WeightGroup>();
    // SAFETY: `context` points to the live `WeightGroup` registered with `memory_slot_init`.
    // Raw field projections prevent aliasing `(*group).slot` inside `ops_gpu_free`.
    unsafe {
        let count = (*group).items.len();
        for i in 0..count {
            let item = (*group).items.as_ptr().add(i);
            let target = (*item).target;
            if !(*item).alias.is_null() {
                *target = Buf::default();
            } else {
                ops_gpu_free(target);
            }
        }
        ops_gpu_commit_residency((*group).gpu);
    }
}

/// Reads `bytes` starting at `tensor.off + offset` in whole 16 KiB sectors into `target`.
unsafe fn read_bytes(tensor: Tensor, offset: usize, target: *mut u8, bytes: usize) {
    if bytes == 0 {
        return;
    }
    let group = READING_GROUP.get();
    let align = READ_ALIGN as u64;
    let align_mask = align - 1;
    // SAFETY: `group` is the active `WeightGroup` set by `fill_group`; `target` holds `bytes`.
    unsafe {
        (*group).read_bytes += bytes as u64;
        let from = tensor.off + offset as u64;
        let end = from + bytes as u64;
        let mut at = from & !align_mask;
        let span = (end - at + align_mask) & !align_mask;
        let room = (span.min(READ_PIECE as u64)) as usize;
        let buffer = AlignedReadBuf::alloc(room);
        while at < end {
            if quitting() {
                (*group).read_error = libc::ECANCELED;
                break;
            }
            let left = (end - at + align_mask) & !align_mask;
            let part = (left.min(room as u64)) as usize;
            let first = at.max(from);
            let last = (at + part as u64).min(end);
            let n = ops_pread(
                tensor.fd,
                buffer.ptr.cast::<c_void>(),
                part,
                at as libc::off_t,
            );
            if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            let wanted = (last - at) as isize;
            if n < wanted {
                die_msg(&format!("cannot reload weight data at offset {at}"));
            }
            ptr::copy_nonoverlapping(
                buffer.ptr.add((first - at) as usize),
                target.add((first - from) as usize),
                (last - first) as usize,
            );
            at += part as u64;
        }
    }
}

/// Fill callback reading a raw tensor directly via `io_read` or sector-aligned `read_bytes`.
unsafe extern "C" fn raw_fill(buffer: *mut Buf, context: *const c_void) {
    // SAFETY: `context` points to a 16-byte-aligned `RawParams`; `buffer` is valid and sized.
    unsafe {
        let raw = *context.cast::<RawParams>();
        if raw.aligned != 0 {
            let group = READING_GROUP.get();
            (*group).read_bytes += raw.tensor.size;
            ops_io_read(raw.tensor.fd, raw.tensor.off, raw.tensor.size, buffer);
        } else {
            read_bytes(raw.tensor, 0, (*buffer).ptr, raw.tensor.size as usize);
        }
    }
}

/// Fill callback staging and decoding compressed NVFP4 scales into `buffer`.
unsafe extern "C" fn csf_fill(buffer: *mut Buf, context: *const c_void) {
    let group = READING_GROUP.get();
    // SAFETY: `group` is active, `context` points to `CompressedScaleParams`, `buffer` is valid.
    unsafe {
        let scales = *context.cast::<CompressedScaleParams>();
        let slot = &raw mut (*group).slot;
        let fixed = memory_host_alloc_required(slot, scales.fixed.size as usize);
        let exceptions = memory_host_alloc_required(slot, scales.exceptions.size as usize);
        read_bytes(
            scales.fixed,
            0,
            fixed.cast::<u8>(),
            scales.fixed.size as usize,
        );
        if (*group).read_error == 0 {
            read_bytes(
                scales.exceptions,
                0,
                exceptions.cast::<u8>(),
                scales.exceptions.size as usize,
            );
        }
        let decoded = (*group).read_error == 0
            && weight_group_decode_compressed_scales(
                (*buffer).ptr,
                fixed.cast::<u8>(),
                scales.fixed.size as usize,
                exceptions.cast::<u32>(),
                (scales.exceptions.size / CSF_EXCEPTION_BYTES) as usize,
                scales.rows as usize,
                scales.cols as usize,
            ) != 0;
        memory_host_free(slot, fixed);
        memory_host_free(slot, exceptions);
        if (*group).read_error == 0 && !decoded {
            die_msg("invalid compressed NVFP4 scale stream");
        }
    }
}

/// Converts an IEEE-754 binary16 bit pattern to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & F16_SIGN_MASK) << 16;
    let exp = u32::from((bits >> F16_EXP_SHIFT) & F16_EXP_MASK);
    let frac = u32::from(bits & F16_FRAC_MASK);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut mantissa = frac;
        let mut shift_exp = F16_SUBNORMAL_EXP;
        while (mantissa & F16_IMPLICIT_BIT) == 0 {
            mantissa <<= 1;
            shift_exp -= 1;
        }
        mantissa &= u32::from(F16_FRAC_MASK);
        return f32::from_bits(
            sign | (shift_exp << F32_EXP_SHIFT) | (mantissa << F16_TO_F32_FRAC_SHIFT),
        );
    }
    if exp == u32::from(F16_EXP_MASK) {
        if frac == 0 {
            return f32::from_bits(sign | F32_INF_BITS);
        }
        return f32::from_bits(sign | F32_QNAN_BITS | (frac << F16_TO_F32_FRAC_SHIFT));
    }
    f32::from_bits(
        sign | ((exp + F16_TO_F32_BIAS_DIFF) << F32_EXP_SHIFT) | (frac << F16_TO_F32_FRAC_SHIFT),
    )
}

/// Decodes one BF16, FP16, or FP32 element at `index` inside `bytes`.
fn decode_vector_value(bytes: &[u8], index: usize, dtype: c_int) -> f32 {
    if dtype == c_int::from(b'b') {
        let off = index * HALF_BYTES;
        let short_bits = u16::from_ne_bytes([bytes[off], bytes[off + 1]]);
        return f32::from_bits(u32::from(short_bits) << 16);
    }
    if dtype == c_int::from(b'h') {
        let off = index * HALF_BYTES;
        let short_bits = u16::from_ne_bytes([bytes[off], bytes[off + 1]]);
        return f16_to_f32(short_bits);
    }
    let off = index * FP32_BYTES;
    f32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Returns the element width in bytes for a vector tensor (`2` for BF16/FP16, `4` for FP32).
fn vector_element_bytes(dtype: c_int) -> usize {
    if dtype == c_int::from(b'b') || dtype == c_int::from(b'h') {
        HALF_BYTES
    } else {
        FP32_BYTES
    }
}

/// Fill callback streaming vector elements into FP32 output with optional add, multiply, and exp.
unsafe extern "C" fn vector_fill(buffer: *mut Buf, context: *const c_void) {
    let group = READING_GROUP.get();
    // SAFETY: `context` points to `VectorParams` and `buffer` holds `count * 4` bytes.
    unsafe {
        let vector = *context.cast::<VectorParams>();
        let mut first = [0u8; VECTOR_CHUNK_BYTES];
        let mut second = [0u8; VECTOR_CHUNK_BYTES];
        let width = vector_element_bytes(vector.first.dtype);
        let other_width = vector_element_bytes(vector.second.dtype);
        let count = (vector.first.size as usize) / width;
        let mut at = 0usize;
        while at < count {
            let n = (count - at).min(VECTOR_CHUNK_ELEMS);
            read_bytes(vector.first, at * width, first.as_mut_ptr(), n * width);
            if (*group).read_error != 0 {
                break;
            }
            if vector.product != 0 {
                read_bytes(
                    vector.second,
                    at * other_width,
                    second.as_mut_ptr(),
                    n * other_width,
                );
                if (*group).read_error != 0 {
                    break;
                }
            }
            for i in 0..n {
                let mut val = decode_vector_value(&first, i, vector.first.dtype);
                if (vector.operations & WEIGHT_ADD) != 0 {
                    val += vector.add;
                }
                if vector.product != 0 {
                    val *= decode_vector_value(&second, i, vector.second.dtype);
                }
                if (vector.operations & WEIGHT_EXP) != 0 {
                    val = val.exp();
                }
                let raw = val.to_ne_bytes();
                ptr::copy_nonoverlapping(
                    raw.as_ptr(),
                    (*buffer).ptr.add((at + i) * FP32_BYTES),
                    FP32_BYTES,
                );
            }
            at += n;
        }
    }
}

/// Fill callback zeroing `buffer` and copying each BF16 row at stride `padded.stride`.
unsafe extern "C" fn padded_fill(buffer: *mut Buf, context: *const c_void) {
    let group = READING_GROUP.get();
    // SAFETY: `context` points to `PaddedParams` and `buffer` holds `rows * stride * 2` bytes.
    unsafe {
        let padded = *context.cast::<PaddedParams>();
        let rows = padded.tensor.shape[0] as usize;
        let row_bytes = (padded.tensor.size as usize) / rows;
        let stride_bytes = (padded.stride as usize) * HALF_BYTES;
        if (*buffer).size > 0 {
            ptr::write_bytes((*buffer).ptr, 0, (*buffer).size);
        }
        for row in 0..rows {
            read_bytes(
                padded.tensor,
                row * row_bytes,
                (*buffer).ptr.add(row * stride_bytes),
                row_bytes,
            );
            if (*group).read_error != 0 {
                break;
            }
        }
    }
}

/// Decodes an 8-bit E4M3 float code matching `ldexpf`-based finite conversion.
fn e4m3_to_f32(code: u8) -> f32 {
    let exponent = u32::from((code >> 3) & 0x0f);
    let mantissa = code & 0x07;
    let magnitude = if exponent != 0 {
        let scale = f32::from_bits((exponent + E4M3_TO_F32_BIAS_DIFF) << F32_EXP_SHIFT);
        (1.0 + f32::from(mantissa) * E4M3_MANTISSA_STEP) * scale
    } else {
        f32::from(mantissa) * f32::from_bits(E4M3_SUBNORMAL_SCALE_BITS)
    };
    if (code & 0x80) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Decodes an 8-bit unsigned E8M0 power-of-two scale (`2^(code - 127)`).
fn e8m0_to_f32(code: u8) -> f32 {
    if code == 0 {
        f32::from_bits(F32_TWO_POW_NEG_127_BITS)
    } else {
        f32::from_bits(u32::from(code) << F32_EXP_SHIFT)
    }
}

/// Rounds an `f32` value to a BF16 bit pattern using round-to-nearest-even.
fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits
        .wrapping_add(BF16_ROUND_BIAS)
        .wrapping_add((bits >> 16) & 1)
        >> 16;
    rounded as u16
}

/// Fill callback reading quantized weights and scales, then expanding into padded BF16 rows.
unsafe extern "C" fn expanded_fill(buffer: *mut Buf, context: *const c_void) {
    let group = READING_GROUP.get();
    // SAFETY: `group` is active, `context` points to `ExpandedParams`, and `buffer` is valid.
    unsafe {
        let params = *context.cast::<ExpandedParams>();
        let slot = &raw mut (*group).slot;
        let weight_raw = memory_host_alloc_required(slot, params.weight.size as usize);
        let scales_raw = memory_host_alloc_required(slot, params.scales.size as usize);
        let weight_ptr = weight_raw.cast::<u8>();
        let scales_ptr = scales_raw.cast::<u8>();
        read_bytes(params.weight, 0, weight_ptr, params.weight.size as usize);
        if (*group).read_error == 0 && params.scales.size > 0 {
            read_bytes(params.scales, 0, scales_ptr, params.scales.size as usize);
        }
        if (*group).read_error == 0 {
            if (*buffer).size > 0 {
                ptr::write_bytes((*buffer).ptr, 0, (*buffer).size);
            }
            let rows = params.weight.shape[0].max(0) as usize;
            let cols = params.cols.max(0) as usize;
            let stride = params.stride as usize;
            let is_nvfp4 = params.kind == c_int::from(b'n');
            let is_e8m0 = params.kind == c_int::from(b'm');
            for row in 0..rows {
                for col in 0..cols {
                    let val = if is_nvfp4 {
                        let packed = *weight_ptr.add(row * (cols / 2) + col / 2);
                        let code = packed >> ((col % 2) * CSF_NIBBLE_BITS);
                        let mut mag = NVFP4_MAGNITUDES[usize::from(code & 0x07)];
                        if (code & 0x08) != 0 {
                            mag = -mag;
                        }
                        let scale_code = *scales_ptr
                            .add(row * (cols / NVFP4_GROUP_COLS) + col / NVFP4_GROUP_COLS);
                        mag * e4m3_to_f32(scale_code)
                    } else {
                        let mut base = e4m3_to_f32(*weight_ptr.add(row * cols + col));
                        if is_e8m0 {
                            let scale_code = *scales_ptr
                                .add(row * (cols / E8M0_GROUP_COLS) + col / E8M0_GROUP_COLS);
                            base *= e8m0_to_f32(scale_code);
                        }
                        base
                    };
                    let bf16_bytes = f32_to_bf16_rne(val).to_ne_bytes();
                    ptr::copy_nonoverlapping(
                        bf16_bytes.as_ptr(),
                        (*buffer).ptr.add((row * stride + col) * HALF_BYTES),
                        HALF_BYTES,
                    );
                }
            }
        }
        memory_host_free(slot, weight_raw);
        memory_host_free(slot, scales_raw);
    }
}

/// Admits memory and allocates every non-alias buffer in `group`.
unsafe fn allocate_group(group: *mut WeightGroup, mark_resident: bool) -> bool {
    // SAFETY: Caller provides a live `WeightGroup`; uses raw pointers across memory/GPU calls.
    unsafe {
        let slot = &raw mut (*group).slot;
        let slots = [slot];
        let required = weight_group_required_bytes(group);
        if memory_admit(
            slots.as_ptr(),
            &raw const required,
            1,
            MemoryAdmission::Required,
        ) == 0
        {
            return false;
        }
        memory_pin(slot, 1);
        (*group).read_bytes = 0;
        (*group).read_error = 0;
        let count = (*group).items.len();
        for i in 0..count {
            let item = (*group).items.as_ptr().add(i);
            if !(*item).alias.is_null() {
                continue;
            }
            let target = (*item).target;
            let bytes = (*item).bytes;
            *target = ops_gpu_alloc((*group).gpu, slot, bytes);
            if mark_resident {
                ops_gpu_set_resident(target, 1);
            }
        }
        true
    }
}

/// Executes each non-alias fill callback while `READING_GROUP` points to `group`.
unsafe fn fill_group(group: *mut WeightGroup) {
    let previous = READING_GROUP.replace(group);
    // SAFETY: Caller allocated buffers for every non-alias item in `group`.
    unsafe {
        let count = (*group).items.len();
        for i in 0..count {
            if (*group).read_error != 0 {
                break;
            }
            if quitting() {
                (*group).read_error = libc::ECANCELED;
                break;
            }
            let item = (*group).items.as_ptr().add(i);
            if (*item).alias.is_null()
                && let Some(fill) = (*item).fill
            {
                let target = (*item).target;
                let params = (*item).parameters.as_ptr();
                fill(target, params);
            }
        }
    }
    READING_GROUP.set(previous);
}

/// Finalizes aliases, shrinks the slot to allocated bytes, marks ready, and restores pin state.
unsafe fn finish_group(group: *mut WeightGroup, pinned: c_uint) {
    // SAFETY: Caller filled all non-alias buffers in `group`.
    unsafe {
        let count = (*group).items.len();
        for i in 0..count {
            let item = (*group).items.as_ptr().add(i);
            if !(*item).alias.is_null() {
                *(*item).target = *(*item).alias;
            }
        }
        let slot = &raw mut (*group).slot;
        memory_shrink(slot);
        memory_set_ready(slot, 1);
        memory_pin(slot, c_int::from(pinned != 0));
    }
}

/// Releases buffers from a stopped load and restores the group's prior pin state.
unsafe fn discard_group(group: *mut WeightGroup, pinned: c_uint) {
    // SAFETY: Caller holds a live partially loaded `WeightGroup`.
    unsafe {
        unload(group.cast::<c_void>());
        let slot = &raw mut (*group).slot;
        memory_shrink(slot);
        memory_pin(slot, c_int::from(pinned != 0));
    }
}

/// Allocates, fills, and finishes `group`, returning `(ok, freshly_loaded)`.
unsafe fn load_group_inner(group: *mut WeightGroup, mark_resident: bool) -> (bool, bool) {
    // SAFETY: Caller supplies a live `WeightGroup`.
    unsafe {
        let slot = &raw mut (*group).slot;
        if memory_ready(slot) != 0 {
            memory_touch(slot);
            return (true, false);
        }
        let pinned = (*group).slot.pins;
        if !allocate_group(group, mark_resident) {
            return (false, false);
        }
        fill_group(group);
        if (*group).read_error != 0 {
            discard_group(group, pinned);
            return (false, false);
        }
        finish_group(group, pinned);
        (true, true)
    }
}

/// Creates an empty weight group tracked in `account` with buffers allocated on `gpu`.
///
/// # Safety
/// `account` must point to a live `MemoryAccount`; `gpu` must be valid when allocating buffers;
/// `name` must remain valid for the lifetime of the group (or be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_new(
    gpu: *mut Gpu,
    account: *mut MemoryAccount,
    name: *const c_char,
) -> *mut WeightGroup {
    let group = Box::into_raw(Box::new(WeightGroup {
        gpu,
        slot: MemorySlot::default(),
        items: Vec::new(),
        required: 0,
        scratch: 0,
        read_bytes: 0,
        read_error: 0,
    }));
    // SAFETY: `group` sits at a stable heap address for the intrusive `MemorySlot`.
    unsafe {
        let slot = &raw mut (*group).slot;
        memory_slot_init(
            slot,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            name,
            Some(unload),
            group.cast::<c_void>(),
        );
        memory_slot_set_role(slot, MemoryRole::Weights as c_int);
    }
    group
}

/// Creates an empty weight group sharing `backbone`'s GPU and account, evicted before `backbone`.
///
/// # Safety
/// `backbone` must point to a live `WeightGroup`; `name` must remain valid for the group's life.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_new_dependent(
    backbone: *mut WeightGroup,
    name: *const c_char,
) -> *mut WeightGroup {
    // SAFETY: `backbone` is a live `WeightGroup` with an initialized `slot`.
    unsafe {
        let group = Box::into_raw(Box::new(WeightGroup {
            gpu: (*backbone).gpu,
            slot: MemorySlot::default(),
            items: Vec::new(),
            required: 0,
            scratch: 0,
            read_bytes: 0,
            read_error: 0,
        }));
        let slot = &raw mut (*group).slot;
        memory_slot_init(
            slot,
            (*backbone).slot.account,
            MemoryKind::Model,
            &raw mut (*backbone).slot,
            name,
            Some(unload),
            group.cast::<c_void>(),
        );
        memory_slot_set_role(slot, MemoryRole::Weights as c_int);
        group
    }
}

/// Returns a pointer to the accounting slot owned by `group`.
///
/// # Safety
/// `group` must point to a live `WeightGroup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_slot(group: *mut WeightGroup) -> *mut MemorySlot {
    // SAFETY: Caller supplies a live `WeightGroup`.
    unsafe { &raw mut (*group).slot }
}

/// Returns total bytes required to load `group` (buffers plus peak conversion staging).
///
/// # Safety
/// `group` must be null or point to a live `WeightGroup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_required_bytes(group: *const WeightGroup) -> u64 {
    if group.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null; caller supplies a live `WeightGroup`.
    unsafe { (*group).required + (*group).scratch }
}

/// Returns resident payload bytes while `group` is loaded, or `0` otherwise.
///
/// # Safety
/// `group` must be null or point to a live `WeightGroup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_resident_bytes(group: *const WeightGroup) -> u64 {
    if group.is_null() {
        return 0;
    }
    // SAFETY: Checked non-null; caller supplies a live `WeightGroup`.
    unsafe {
        if memory_ready(&raw const (*group).slot) != 0 {
            (*group).slot.payload
        } else {
            0
        }
    }
}

/// Registers a weight buffer of `bytes` populated by `fill` from a copy of `parameters`.
///
/// # Safety
/// `group` and `target` must be live (and `target` must stay at a stable address until removed
/// or freed). When `parameter_bytes > 0`, `parameters` must point to `parameter_bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_generated(
    group: *mut WeightGroup,
    target: *mut Buf,
    bytes: usize,
    fill: WeightFill,
    parameters: *const c_void,
    parameter_bytes: usize,
) {
    // SAFETY: Copies parameter bytes into a 16-byte-aligned block and appends the item.
    unsafe {
        let params = AlignedParams::copy_from(parameters, parameter_bytes);
        (*group).items.push(WeightItem {
            target,
            alias: ptr::null(),
            bytes,
            fill: Some(fill),
            parameters: params,
        });
        (*group).required += ops_gpu_round_up_to_pages(bytes) as u64;
        (*target).size = bytes;
    }
}

/// Registers `target` as a descriptor alias copied from `source` whenever `group` loads.
///
/// # Safety
/// `group`, `target`, and `source` must remain at valid stable addresses until removed or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_alias(
    group: *mut WeightGroup,
    target: *mut Buf,
    source: *const Buf,
) {
    // SAFETY: Caller supplies a live `WeightGroup` and stable buffer addresses.
    unsafe {
        (*group).items.push(WeightItem {
            target,
            alias: source,
            bytes: 0,
            fill: None,
            parameters: AlignedParams::empty(),
        });
    }
}

/// Registers a tensor as stored; when `aligned != 0`, allocates 32 KiB extra for direct I/O.
///
/// # Safety
/// `group` and `target` must remain at live stable addresses until removed or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_tensor(
    group: *mut WeightGroup,
    target: *mut Buf,
    tensor: Tensor,
    aligned: c_int,
) {
    let raw = RawParams { tensor, aligned };
    let extra = if aligned != 0 { ALIGNED_EXTRA_BYTES } else { 0 };
    let total = (tensor.size + extra) as usize;
    // SAFETY: `raw` is a valid stack struct copied by `weight_group_add_generated`.
    unsafe {
        weight_group_add_generated(
            group,
            target,
            total,
            raw_fill,
            (&raw const raw).cast::<c_void>(),
            core::mem::size_of::<RawParams>(),
        );
    }
}

/// Decodes a `rows x cols` compressed NVFP4 scale stream into `out`, returning `0` if malformed.
///
/// # Safety
/// When dimensions and sizes are valid, `out` must hold `rows * cols` writable bytes,
/// `fixed` must hold `fixed_bytes` readable bytes, and when `exception_count > 0`,
/// `exceptions` must hold `exception_count` readable `u32` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_decode_compressed_scales(
    out: *mut u8,
    fixed: *const u8,
    fixed_bytes: usize,
    exceptions: *const u32,
    exception_count: usize,
    rows: usize,
    cols: usize,
) -> c_int {
    if rows == 0
        || !rows.is_multiple_of(CSF_SLAB_ROWS)
        || cols == 0
        || !cols.is_multiple_of(CSF_NIBBLES_PER_BYTE)
        || rows > CSF_MAX_ELEMENTS / cols
    {
        return 0;
    }
    let stride = CSF_SLAB_ROWS + cols * (CSF_SLAB_ROWS / CSF_NIBBLES_PER_BYTE);
    if fixed_bytes != (rows / CSF_SLAB_ROWS) * stride {
        return 0;
    }
    let total = rows * cols;
    // SAFETY: Caller supplies valid slices for the validated byte lengths.
    let fixed_slice = unsafe { core::slice::from_raw_parts(fixed, fixed_bytes) };
    // SAFETY: Caller supplies `total` writable output bytes.
    let out_slice = unsafe { core::slice::from_raw_parts_mut(out, total) };
    let half_cols = cols / CSF_NIBBLES_PER_BYTE;
    for row in 0..rows {
        let slab = &fixed_slice[(row / CSF_SLAB_ROWS) * stride..];
        let local_row = row % CSF_SLAB_ROWS;
        let base = slab[local_row];
        if base > CSF_MAX_BASE {
            return 0;
        }
        let codes = &slab[CSF_SLAB_ROWS + local_row * half_cols..];
        let dst_row = &mut out_slice[row * cols..row * cols + cols];
        for (col, cell) in dst_row.iter_mut().enumerate() {
            let nibble = (codes[col / CSF_NIBBLES_PER_BYTE]
                >> (CSF_NIBBLE_BITS * (col % CSF_NIBBLES_PER_BYTE)))
                & CSF_NIBBLE_MASK;
            *cell = base + nibble;
        }
    }
    if exception_count > 0 {
        // SAFETY: Checked `exception_count > 0`; caller guarantees readable `exceptions`.
        let exc_slice = unsafe { core::slice::from_raw_parts(exceptions, exception_count) };
        let mut previous = 0u32;
        for (i, &entry) in exc_slice.iter().enumerate() {
            let position = entry & CSF_POS_MASK;
            if (position as usize) >= total || (i > 0 && position <= previous) {
                return 0;
            }
            out_slice[position as usize] = (entry >> CSF_VAL_SHIFT) as u8;
            previous = position;
        }
    }
    1
}

/// Registers compressed NVFP4 scales decoded from U8 codes and U32 exceptions.
///
/// # Safety
/// `group` and `target` must remain at live stable addresses until removed or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_compressed_scales(
    group: *mut WeightGroup,
    target: *mut Buf,
    fixed: Tensor,
    exceptions: Tensor,
    rows: c_int,
    cols: c_int,
) {
    if fixed.dtype != c_int::from(b'u')
        || exceptions.dtype != c_int::from(b'U')
        || !exceptions.size.is_multiple_of(CSF_EXCEPTION_BYTES)
    {
        die_msg("compressed NVFP4 scales require U8 codes and U32 exceptions");
    }
    let scratch = fixed.size + exceptions.size;
    let scales = CompressedScaleParams {
        fixed,
        exceptions,
        rows,
        cols,
    };
    // SAFETY: Caller supplies live `group` and stable `target`.
    unsafe {
        if scratch > (*group).scratch {
            (*group).scratch = scratch;
        }
        weight_group_add_generated(
            group,
            target,
            (rows as usize) * (cols as usize),
            csf_fill,
            (&raw const scales).cast::<c_void>(),
            core::mem::size_of::<CompressedScaleParams>(),
        );
    }
}

/// Registers a BF16, FP16, or FP32 vector converted to FP32 with optional add and exp.
///
/// # Safety
/// `group` and `target` must remain at live stable addresses until removed or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_vector(
    group: *mut WeightGroup,
    target: *mut Buf,
    tensor: Tensor,
    add: f32,
    operations: c_int,
) {
    if tensor.dtype != c_int::from(b'b')
        && tensor.dtype != c_int::from(b'h')
        && tensor.dtype != c_int::from(b'f')
    {
        die_msg("weight vector must use BF16, F16 or FP32");
    }
    let vector = VectorParams {
        first: tensor,
        second: Tensor::default(),
        add,
        operations,
        product: 0,
    };
    let bytes = ((tensor.size as usize) / vector_element_bytes(tensor.dtype)) * FP32_BYTES;
    // SAFETY: Caller supplies live `group` and stable `target`.
    unsafe {
        weight_group_add_generated(
            group,
            target,
            bytes,
            vector_fill,
            (&raw const vector).cast::<c_void>(),
            core::mem::size_of::<VectorParams>(),
        );
    }
}

/// Registers the FP32 elementwise product of two equal-length vectors.
///
/// # Safety
/// `group` and `target` must remain at live stable addresses until removed or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_product(
    group: *mut WeightGroup,
    target: *mut Buf,
    first: Tensor,
    second: Tensor,
) {
    let n = (first.size as usize) / vector_element_bytes(first.dtype);
    if n != (second.size as usize) / vector_element_bytes(second.dtype) {
        die_msg("weight product sizes differ");
    }
    let vector = VectorParams {
        first,
        second,
        add: 0.0,
        operations: 0,
        product: 1,
    };
    // SAFETY: Caller supplies live `group` and stable `target`.
    unsafe {
        weight_group_add_generated(
            group,
            target,
            n * FP32_BYTES,
            vector_fill,
            (&raw const vector).cast::<c_void>(),
            core::mem::size_of::<VectorParams>(),
        );
    }
}

/// Registers a BF16 matrix with each row zero-padded to `stride` BF16 elements.
///
/// # Safety
/// `group` and `target` must remain at live stable addresses until removed or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_padded(
    group: *mut WeightGroup,
    target: *mut Buf,
    tensor: Tensor,
    stride: c_int,
) {
    if tensor.dtype != c_int::from(b'b')
        || tensor.shape[0] <= 0
        || stride < 0
        || (stride as u64) * (HALF_BYTES as u64) < tensor.size / (tensor.shape[0] as u64)
    {
        die_msg("invalid padded BF16 weight");
    }
    let padded = PaddedParams { tensor, stride };
    let bytes = (tensor.shape[0] as usize) * (stride as usize) * HALF_BYTES;
    // SAFETY: Caller supplies live `group` and stable `target`.
    unsafe {
        weight_group_add_generated(
            group,
            target,
            bytes,
            padded_fill,
            (&raw const padded).cast::<c_void>(),
            core::mem::size_of::<PaddedParams>(),
        );
    }
}

/// Registers a quantized matrix expanded to BF16 rows padded to `stride` elements.
///
/// # Safety
/// `group` and `target` must remain at live stable addresses until removed or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_add_expanded(
    group: *mut WeightGroup,
    target: *mut Buf,
    weight: Tensor,
    scales: Tensor,
    kind: c_int,
    cols: c_int,
    stride: c_int,
) {
    let params = ExpandedParams {
        weight,
        scales,
        kind,
        cols,
        stride,
    };
    let scratch = weight.size + scales.size;
    let bytes = (weight.shape[0] as usize) * (stride as usize) * HALF_BYTES;
    // SAFETY: Caller supplies live `group` and stable `target`.
    unsafe {
        if scratch > (*group).scratch {
            (*group).scratch = scratch;
        }
        weight_group_add_generated(
            group,
            target,
            bytes,
            expanded_fill,
            (&raw const params).cast::<c_void>(),
            core::mem::size_of::<ExpandedParams>(),
        );
    }
}

/// Loads `group` unless already resident, returning `0` on refusal or stop cancellation.
///
/// # Safety
/// `group` must point to a live `WeightGroup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_load(group: *mut WeightGroup) -> c_int {
    // SAFETY: Caller supplies a live `WeightGroup`.
    unsafe {
        let (ok, freshly_loaded) = load_group_inner(group, true);
        if ok && freshly_loaded {
            ops_gpu_commit_residency((*group).gpu);
        }
        c_int::from(ok)
    }
}

/// Controls whether a shutdown request aborts active weight loads.
#[unsafe(no_mangle)]
pub extern "C" fn weight_group_set_stop_on_quit(on: c_int) {
    STOP_ON_QUIT.store(on, Ordering::Relaxed);
}

/// Sets GPU residency on every non-alias buffer of a loaded `group`.
///
/// # Safety
/// `group` must be null or point to a live `WeightGroup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_set_resident(group: *mut WeightGroup, resident: c_int) {
    if group.is_null() {
        return;
    }
    // SAFETY: Checked non-null; caller supplies a live `WeightGroup`.
    unsafe {
        if memory_ready(&raw const (*group).slot) == 0 {
            return;
        }
        let count = (*group).items.len();
        for i in 0..count {
            let item = (*group).items.as_ptr().add(i);
            if (*item).alias.is_null() {
                ops_gpu_set_resident((*item).target, resident);
            }
        }
    }
}

/// Unloads, unregisters, and frees `group` along with its buffers and parameter copies.
///
/// # Safety
/// `group` must be null or a live pointer returned by `weight_group_new` or
/// `weight_group_new_dependent`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_free(group: *mut WeightGroup) {
    if group.is_null() {
        return;
    }
    // SAFETY: Reclaims buffers, unlinks slot, and drops the heap allocation once.
    unsafe {
        unload(group.cast::<c_void>());
        let slot = &raw mut (*group).slot;
        memory_shrink(slot);
        memory_slot_remove(slot);
        drop(Box::from_raw(group));
    }
}

/// Removes the item writing to `target` from an unloaded `group` and clears `*target`.
///
/// # Safety
/// `group` and `target` must point to live objects, and `group` must not be resident.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn weight_group_remove(group: *mut WeightGroup, target: *mut Buf) {
    // SAFETY: Caller provides a live `WeightGroup` and `target`.
    unsafe {
        if memory_ready(&raw const (*group).slot) != 0 {
            die_msg("cannot change a resident weight group");
        }
        if let Some(pos) = (*group).items.iter().position(|item| item.target == target) {
            let removed = (*group).items.remove(pos);
            if removed.alias.is_null() {
                (*group).required -= ops_gpu_round_up_to_pages(removed.bytes) as u64;
            }
            *target = Buf::default();
        }
    }
}

/// Owned Rust adapter over `WeightGroup` implementing `WeightGroupBackend` for `WeightGroupHandle`.
pub struct OwnedWeightGroup {
    /// Non-null owning pointer freed on drop.
    raw: NonNull<WeightGroup>,
}

impl OwnedWeightGroup {
    /// Allocates a new owned weight group in `account` targeting `gpu`.
    ///
    /// # Safety
    /// `account` and `gpu` must remain valid until the returned group is dropped.
    pub unsafe fn new(gpu: *mut Gpu, account: *mut MemoryAccount, name: &'static CStr) -> Self {
        // SAFETY: Caller guarantees `gpu` and `account` outlive the group; `name` is `'static`.
        let ptr = unsafe { weight_group_new(gpu, account, name.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("weight_group_new returned null"),
        }
    }

    /// Allocates a new owned weight group evicted before `backbone`.
    ///
    /// # Safety
    /// `backbone` must outlive the returned dependent group.
    pub unsafe fn new_dependent(backbone: &Self, name: &'static CStr) -> Self {
        // SAFETY: Caller guarantees `backbone` outlives the dependent group; `name` is `'static`.
        let ptr = unsafe { weight_group_new_dependent(backbone.raw.as_ptr(), name.as_ptr()) };
        Self {
            raw: NonNull::new(ptr).expect("weight_group_new_dependent returned null"),
        }
    }

    /// Adopts ownership of an existing raw `WeightGroup` pointer, freeing it on drop.
    ///
    /// # Safety
    /// `raw` must be uniquely owned and live, with its GPU and account outliving `Self`.
    pub unsafe fn from_raw(raw: NonNull<WeightGroup>) -> Self {
        Self { raw }
    }

    /// Returns the underlying raw `WeightGroup` pointer.
    pub const fn as_ptr(&self) -> *mut WeightGroup {
        self.raw.as_ptr()
    }

    /// Returns the accounting `MemorySlot` pointer for this group.
    pub fn slot_ptr(&self) -> *mut MemorySlot {
        // SAFETY: `self.raw` points to a live `WeightGroup`.
        unsafe { weight_group_slot(self.raw.as_ptr()) }
    }

    /// Sets residency on every loaded non-alias buffer in this group.
    pub fn set_resident(&self, resident: bool) {
        // SAFETY: `self.raw` points to a live `WeightGroup`.
        unsafe { weight_group_set_resident(self.raw.as_ptr(), c_int::from(resident)) };
    }

    /// Wraps this group in a typed `WeightGroupHandle` enforcing pin and minimum proofs.
    pub fn into_handle(self) -> WeightGroupHandle<Self> {
        WeightGroupHandle::new(self)
    }

    /// Releases ownership without freeing and returns the raw `WeightGroup` pointer.
    pub fn into_raw(self) -> *mut WeightGroup {
        let ptr = self.raw.as_ptr();
        core::mem::forget(self);
        ptr
    }
}

impl PinTarget for OwnedWeightGroup {
    fn set_pinned(&self, pinned: bool) {
        // SAFETY: `self.raw` owns a live `MemorySlot`.
        unsafe { memory_pin(self.slot_ptr(), c_int::from(pinned)) };
    }
}

impl WeightGroupBackend for OwnedWeightGroup {
    fn required_bytes(&self) -> ModelBytes {
        // SAFETY: `self.raw` points to a live `WeightGroup`.
        ModelBytes::new(unsafe { weight_group_required_bytes(self.raw.as_ptr()) })
    }

    fn resident_bytes(&self) -> ModelBytes {
        // SAFETY: `self.raw` points to a live `WeightGroup`.
        ModelBytes::new(unsafe { weight_group_resident_bytes(self.raw.as_ptr()) })
    }

    fn load_buffers(&mut self) -> bool {
        // SAFETY: `self.raw` points to a live `WeightGroup`; residency is marked in `commit_residency`.
        unsafe { load_group_inner(self.raw.as_ptr(), false).0 }
    }

    fn commit_residency(&mut self) {
        // SAFETY: `self.raw` points to a live `WeightGroup`.
        unsafe {
            weight_group_set_resident(self.raw.as_ptr(), 1);
            ops_gpu_commit_residency((*self.raw.as_ptr()).gpu);
        }
    }
}

impl Drop for OwnedWeightGroup {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is uniquely owned and freed once here.
        unsafe { weight_group_free(self.raw.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    use crate::base::request_shutdown;
    use crate::memory::{
        memory_account_init, memory_claim, memory_free, memory_new, memory_release,
        memory_set_limit, memory_unload, memory_usage,
    };
    use crate::traits::{MinimumGuard, PinGuard};

    /// Per-thread synthetic storage and call counters for host-only weight tests.
    struct MockState {
        /// In-memory checkpoint byte image.
        file: Vec<u8>,
        /// Slots of freed buffers recorded in eviction order.
        freed: Vec<usize>,
        /// Number of `gpu_set_resident` calls observed.
        resident_calls: usize,
        /// Number of `gpu_commit_residency` calls observed.
        commit_calls: usize,
        /// Total `pread` calls observed.
        reads: usize,
        /// Count of `pread` calls violating 16 KiB offset, length, or pointer alignment.
        unaligned: usize,
    }

    thread_local! {
        /// Per-thread mock state accessed by `TEST_OPS` callbacks.
        static MOCK: RefCell<MockState> = const {
            RefCell::new(MockState {
                file: Vec::new(),
                freed: Vec::new(),
                resident_calls: 0,
                commit_calls: 0,
                reads: 0,
                unaligned: 0,
            })
        };
    }

    /// RAII guard restoring `TEST_OPS` to `None` when a test finishes.
    struct MockGuard;

    impl MockGuard {
        /// Installs host-memory GPU and I/O hooks backed by an array of `file_len` zero bytes.
        fn install(file_len: usize) -> Self {
            MOCK.with(|cell| {
                let mut state = cell.borrow_mut();
                state.file = vec![0u8; file_len];
                state.freed.clear();
                state.resident_calls = 0;
                state.commit_calls = 0;
                state.reads = 0;
                state.unaligned = 0;
            });
            TEST_OPS.set(Some(TestOps {
                pread: mock_pread,
                gpu_alloc: mock_gpu_alloc,
                gpu_free: mock_gpu_free,
                gpu_round_up_to_pages: mock_round_up,
                gpu_set_resident: mock_set_resident,
                gpu_commit_residency: mock_commit_residency,
                io_read: mock_io_read,
            }));
            Self
        }
    }

    impl Drop for MockGuard {
        fn drop(&mut self) {
            TEST_OPS.set(None);
            MOCK.with(|cell| {
                let mut state = cell.borrow_mut();
                state.file.clear();
                state.freed.clear();
            });
        }
    }

    /// Copies bytes from `MOCK.file` and counts any unaligned sector reads.
    unsafe fn mock_pread(
        _fd: c_int,
        buffer: *mut c_void,
        bytes: usize,
        offset: libc::off_t,
    ) -> isize {
        MOCK.with(|cell| {
            let mut state = cell.borrow_mut();
            state.reads += 1;
            let off = offset as usize;
            if !off.is_multiple_of(READ_ALIGN)
                || !bytes.is_multiple_of(READ_ALIGN)
                || !(buffer as usize).is_multiple_of(READ_ALIGN)
            {
                state.unaligned += 1;
            }
            if off >= state.file.len() {
                return 0;
            }
            let avail = (state.file.len() - off).min(bytes);
            // SAFETY: Caller supplies a writable buffer of at least `bytes`.
            unsafe {
                ptr::copy_nonoverlapping(state.file.as_ptr().add(off), buffer.cast::<u8>(), avail);
            }
            avail as isize
        })
    }

    /// Allocates a plain host buffer counted in `slot`.
    unsafe fn mock_gpu_alloc(_gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
        // SAFETY: `slot` is a live `MemorySlot` registered in the test `Memory`.
        unsafe {
            if memory_claim(slot, size as u64, MemoryAdmission::Required) == 0 {
                die_msg(&format!("test memory refused {size} bytes"));
            }
            let ptr_raw = libc::calloc(1, size.max(1)).cast::<u8>();
            Buf {
                gpu: ptr::null_mut(),
                obj: ptr_raw.cast::<c_void>(),
                ptr: ptr_raw,
                size,
                off: 0,
                address: 0,
                memory: slot,
                allocated: size,
            }
        }
    }

    /// Releases a host buffer allocated by `mock_gpu_alloc` and records its slot.
    unsafe fn mock_gpu_free(buf: *mut Buf) {
        // SAFETY: `buf` points to a valid `Buf` descriptor.
        unsafe {
            if !(*buf).obj.is_null() {
                let slot_addr = (*buf).memory as usize;
                MOCK.with(|cell| cell.borrow_mut().freed.push(slot_addr));
                memory_release((*buf).memory, (*buf).allocated as u64);
                libc::free((*buf).ptr.cast::<c_void>());
            }
            *buf = Buf::default();
        }
    }

    /// Returns exact unrounded byte sizes so unit tests check exact sums.
    unsafe fn mock_round_up(size: usize) -> usize {
        size
    }

    /// Counts residency updates without touching Metal.
    unsafe fn mock_set_resident(_buf: *const Buf, _on: c_int) {
        MOCK.with(|cell| cell.borrow_mut().resident_calls += 1);
    }

    /// Counts residency commits without touching Metal.
    unsafe fn mock_commit_residency(_gpu: *mut Gpu) {
        MOCK.with(|cell| cell.borrow_mut().commit_calls += 1);
    }

    /// Copies aligned tensor bytes directly out of `MOCK.file`.
    unsafe fn mock_io_read(_fd: c_int, off: u64, len: u64, dst: *mut Buf) {
        MOCK.with(|cell| {
            let state = cell.borrow();
            // SAFETY: Caller passes a valid `Buf` holding at least `len` bytes.
            unsafe {
                ptr::copy_nonoverlapping(
                    state.file.as_ptr().add(off as usize),
                    (*dst).ptr,
                    len as usize,
                );
                (*dst).off = 0;
            }
        });
    }

    /// Builds a 1-D test `Tensor` at `off` with length `size`, `dtype`, and `rows`.
    fn tensor_at(off: u64, size: u64, dtype: u8, rows: i64) -> Tensor {
        Tensor {
            fd: 3,
            off,
            size,
            dtype: c_int::from(dtype),
            shape: [rows, 0, 0, 0, 0],
            ndim: 1,
        }
    }

    /// Returns exact BF16 bits for values representable without rounding.
    fn bf16_bits(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    /// Writes `values` as BF16 into `file` starting at `off`.
    fn put_bf16(file: &mut [u8], off: usize, values: &[f32]) {
        for (i, &val) in values.iter().enumerate() {
            let raw = bf16_bits(val).to_ne_bytes();
            file[off + i * 2..off + i * 2 + 2].copy_from_slice(&raw);
        }
    }

    /// Returns whether `buf` holds the exact BF16 bit patterns of `values`.
    unsafe fn holds_bf16(buf: &Buf, values: &[f32]) -> bool {
        // SAFETY: Caller guarantees `buf.ptr` holds `values.len() * 2` bytes.
        let bytes = unsafe { core::slice::from_raw_parts(buf.ptr, values.len() * 2) };
        values
            .iter()
            .enumerate()
            .all(|(i, &val)| u16::from_ne_bytes([bytes[i * 2], bytes[i * 2 + 1]]) == bf16_bits(val))
    }

    /// Reads `count` FP32 values from `buf` as raw `u32` bit patterns.
    unsafe fn read_f32_bits(buf: &Buf, count: usize) -> Vec<u32> {
        // SAFETY: Caller guarantees `buf.ptr` holds `count * 4` bytes.
        let bytes = unsafe { core::slice::from_raw_parts(buf.ptr, count * 4) };
        (0..count)
            .map(|i| {
                let off = i * 4;
                u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            })
            .collect()
    }

    /// Fills a generated test buffer with the single parameter byte.
    unsafe extern "C" fn fill_with_byte(buffer: *mut Buf, parameters: *const c_void) {
        // SAFETY: Caller provides a valid buffer and a 1-byte parameter copy.
        unsafe {
            let byte = *parameters.cast::<u8>();
            ptr::write_bytes((*buffer).ptr, byte, (*buffer).size);
        }
    }

    #[test]
    fn compressed_scales_decode_and_reject_malformed_streams() {
        const ROWS: usize = 32;
        const COLS: usize = 40;
        const STRIDE: usize = 16 + 8 * COLS;

        let mut fixed = [0u8; 2 * STRIDE];
        let mut expected = [0u8; ROWS * COLS];
        let mut decoded = [0u8; ROWS * COLS];
        for row in 0..ROWS {
            let slab_off = (row / 16) * STRIDE;
            let base = (80 + row) as u8;
            fixed[slab_off + row % 16] = base;
            for col in 0..COLS {
                let code = ((row * 7 + col * 3) % 16) as u8;
                fixed[slab_off + 16 + (row % 16) * (COLS / 2) + col / 2] |= code << (4 * (col % 2));
                expected[row * COLS + col] = base + code;
            }
        }
        let mut exceptions = [254u32 << 24, (3u32 << 24) | (17 * COLS + 39) as u32];
        expected[0] = 254;
        expected[17 * COLS + 39] = 3;

        // SAFETY: All slices have valid sizes matching the passed counts.
        unsafe {
            assert_eq!(
                weight_group_decode_compressed_scales(
                    decoded.as_mut_ptr(),
                    fixed.as_ptr(),
                    fixed.len(),
                    exceptions.as_ptr(),
                    exceptions.len(),
                    ROWS,
                    COLS,
                ),
                1
            );
            assert_eq!(decoded, expected);

            assert_eq!(
                weight_group_decode_compressed_scales(
                    decoded.as_mut_ptr(),
                    fixed.as_ptr(),
                    fixed.len() - 1,
                    exceptions.as_ptr(),
                    exceptions.len(),
                    ROWS,
                    COLS,
                ),
                0
            );

            exceptions[1] = (ROWS * COLS) as u32;
            assert_eq!(
                weight_group_decode_compressed_scales(
                    decoded.as_mut_ptr(),
                    fixed.as_ptr(),
                    fixed.len(),
                    exceptions.as_ptr(),
                    exceptions.len(),
                    ROWS,
                    COLS,
                ),
                0
            );

            let unsorted = [5u32, 5u32];
            assert_eq!(
                weight_group_decode_compressed_scales(
                    decoded.as_mut_ptr(),
                    fixed.as_ptr(),
                    fixed.len(),
                    unsorted.as_ptr(),
                    unsorted.len(),
                    ROWS,
                    COLS,
                ),
                0
            );

            fixed[0] = 241;
            assert_eq!(
                weight_group_decode_compressed_scales(
                    decoded.as_mut_ptr(),
                    fixed.as_ptr(),
                    fixed.len(),
                    ptr::null(),
                    0,
                    ROWS,
                    COLS,
                ),
                0
            );
        }
    }

    #[test]
    fn f16_to_f32_handles_normals_subnormals_zeros_infinities_and_nan() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3c00).to_bits(), 1.0f32.to_bits());
        assert_eq!(f16_to_f32(0xc000).to_bits(), (-2.0f32).to_bits());
        assert_eq!(f16_to_f32(0x7bff).to_bits(), 65504.0f32.to_bits());
        assert_eq!(f16_to_f32(0x0400).to_bits(), 2.0f32.powi(-14).to_bits());
        assert_eq!(f16_to_f32(0x0001).to_bits(), 2.0f32.powi(-24).to_bits());
        assert_eq!(
            f16_to_f32(0x03ff).to_bits(),
            (1023.0f32 * 2.0f32.powi(-24)).to_bits()
        );
        assert_eq!(f16_to_f32(0x7c00).to_bits(), f32::INFINITY.to_bits());
        assert_eq!(f16_to_f32(0xfc00).to_bits(), f32::NEG_INFINITY.to_bits());
        assert!(f16_to_f32(0x7e01).is_nan());
    }

    #[test]
    fn weight_conversions_lifecycle_and_dependent_eviction() {
        const FILE_BYTES: usize = 1 << 16;
        const BF16_VECTOR: usize = 1000;
        const F32_VECTOR: usize = 2000;
        const BF16_MATRIX: usize = 3000;
        const E4M3: usize = 4000;
        const E4M3_BLOCK: usize = 5000;
        const E8M0_SCALE: usize = 5100;
        const NVFP4: usize = 6000;
        const NVFP4_SCALE: usize = 6100;
        const CSF_FIXED: usize = 7000;
        const CSF_EXCEPTIONS: usize = 7100;
        const F16_VECTOR: usize = 8000;
        const CSF_ROWS: usize = 16;
        const CSF_COLS: usize = 2;

        let _mock = MockGuard::install(FILE_BYTES);
        let bf16_values = [1.0f32, -2.0, 0.5, 3.0];
        let f32_values = [2.0f32, 4.0, -1.0, 0.25];
        let matrix = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let f16_raw: [u16; 2] = [0x3c00, 0xc000]; // 1.0, -2.0
        let mut expected_scales = [0u8; CSF_ROWS * CSF_COLS];

        MOCK.with(|cell| {
            let file = &mut cell.borrow_mut().file;
            put_bf16(file, BF16_VECTOR, &bf16_values);
            for (i, &v) in f32_values.iter().enumerate() {
                file[F32_VECTOR + i * 4..F32_VECTOR + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
            put_bf16(file, BF16_MATRIX, &matrix);
            file[E4M3..E4M3 + 4].copy_from_slice(&[0x38, 0x40, 0xb8, 0x34]);
            file[E4M3_BLOCK..E4M3_BLOCK + 32].fill(0x38);
            file[E8M0_SCALE] = 128;
            file[NVFP4..NVFP4 + 2].copy_from_slice(&[0xa2, 0x17]);
            file[NVFP4_SCALE] = 0x40;
            for row in 0..CSF_ROWS {
                file[CSF_FIXED + row] = (10 + row) as u8;
                file[CSF_FIXED + 16 + row] = (row | ((15 - row) << 4)) as u8;
                expected_scales[row * CSF_COLS] = (10 + row + row) as u8;
                expected_scales[row * CSF_COLS + 1] = (10 + row + 15 - row) as u8;
            }
            let exc: u32 = (200u32 << 24) | 5;
            file[CSF_EXCEPTIONS..CSF_EXCEPTIONS + 4].copy_from_slice(&exc.to_ne_bytes());
            expected_scales[5] = 200;
            for (i, &bits) in f16_raw.iter().enumerate() {
                file[F16_VECTOR + i * 2..F16_VECTOR + i * 2 + 2]
                    .copy_from_slice(&bits.to_ne_bytes());
            }
        });

        // SAFETY: All `Buf` descriptors and `account` remain pinned on stack until `weight_group_free`.
        unsafe {
            let memory = memory_new();
            memory_set_limit(memory, 1u64 << 30);
            let mut account = MemoryAccount::default();
            memory_account_init(memory, &raw mut account, c"test model".as_ptr(), 0);
            let fake_gpu = core::ptr::dangling_mut::<Gpu>();
            let set = weight_group_new(fake_gpu, &raw mut account, c"test weights".as_ptr());

            let bf16_vec = tensor_at(BF16_VECTOR as u64, 8, b'b', 4);
            let f32_vec = tensor_at(F32_VECTOR as u64, 16, b'f', 4);
            let f16_vec = tensor_at(F16_VECTOR as u64, 4, b'h', 2);
            let bf16_mat = tensor_at(BF16_MATRIX as u64, 12, b'b', 2);
            let no_scales = tensor_at(0, 0, b'u', 0);

            let mut plain = Buf::default();
            let mut added = Buf::default();
            let mut exponential = Buf::default();
            let mut product = Buf::default();
            let mut half_vec = Buf::default();
            let mut padded = Buf::default();
            let mut e4m3 = Buf::default();
            let mut scaled = Buf::default();
            let mut nvfp4 = Buf::default();
            let mut scales = Buf::default();
            let mut generated = Buf::default();
            let mut alias = Buf::default();

            weight_group_add_vector(set, &raw mut plain, bf16_vec, 0.0, 0);
            weight_group_add_vector(set, &raw mut added, bf16_vec, 1.0, WEIGHT_ADD);
            weight_group_add_vector(
                set,
                &raw mut exponential,
                f32_vec,
                0.5,
                WEIGHT_ADD | WEIGHT_EXP,
            );
            weight_group_add_product(set, &raw mut product, bf16_vec, f32_vec);
            weight_group_add_vector(set, &raw mut half_vec, f16_vec, 0.0, 0);
            weight_group_add_padded(set, &raw mut padded, bf16_mat, 4);
            weight_group_add_expanded(
                set,
                &raw mut e4m3,
                tensor_at(E4M3 as u64, 4, b'8', 1),
                no_scales,
                c_int::from(b'e'),
                4,
                6,
            );
            weight_group_add_expanded(
                set,
                &raw mut scaled,
                tensor_at(E4M3_BLOCK as u64, 32, b'8', 1),
                tensor_at(E8M0_SCALE as u64, 1, b'e', 1),
                c_int::from(b'm'),
                32,
                32,
            );
            weight_group_add_expanded(
                set,
                &raw mut nvfp4,
                tensor_at(NVFP4 as u64, 8, b'u', 1),
                tensor_at(NVFP4_SCALE as u64, 1, b'8', 1),
                c_int::from(b'n'),
                16,
                16,
            );
            weight_group_add_compressed_scales(
                set,
                &raw mut scales,
                tensor_at(CSF_FIXED as u64, 32, b'u', 1),
                tensor_at(CSF_EXCEPTIONS as u64, 4, b'U', 1),
                CSF_ROWS as c_int,
                CSF_COLS as c_int,
            );
            let mut byte: u8 = 0x5a;
            weight_group_add_generated(
                set,
                &raw mut generated,
                100,
                fill_with_byte,
                (&raw const byte).cast::<c_void>(),
                1,
            );
            byte = 0;
            core::hint::black_box(byte);
            weight_group_add_alias(set, &raw mut alias, &raw const plain);

            const BUFFERS: u64 = 5 * 16 + 8 + 12 + 64 + 32 + 32 + 100;
            const SCRATCH: u64 = 36;
            assert_eq!(weight_group_required_bytes(set), BUFFERS + SCRATCH);
            assert_eq!(weight_group_resident_bytes(set), 0);

            assert_eq!(weight_group_load(set), 1);
            assert_eq!(MOCK.with(|c| c.borrow().resident_calls), 11);
            assert_eq!(weight_group_resident_bytes(set), BUFFERS);

            assert_eq!(
                read_f32_bits(&plain, 4),
                bf16_values.map(f32::to_bits).to_vec()
            );
            assert_eq!(
                read_f32_bits(&added, 4),
                [2.0f32, -1.0, 1.5, 4.0].map(f32::to_bits).to_vec()
            );
            assert_eq!(
                read_f32_bits(&exponential, 4),
                [2.5f32.exp(), 4.5f32.exp(), (-0.5f32).exp(), 0.75f32.exp()]
                    .map(f32::to_bits)
                    .to_vec()
            );
            assert_eq!(
                read_f32_bits(&product, 4),
                [2.0f32, -8.0, -0.5, 0.75].map(f32::to_bits).to_vec()
            );
            assert_eq!(
                read_f32_bits(&half_vec, 2),
                [1.0f32, -2.0].map(f32::to_bits).to_vec()
            );
            assert!(holds_bf16(
                &padded,
                &[1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0]
            ));
            assert!(holds_bf16(&e4m3, &[1.0, 2.0, -1.0, 0.75, 0.0, 0.0]));
            assert!(holds_bf16(&scaled, &[2.0; 32]));
            let mut expect_nvfp4 = [0.0f32; 16];
            expect_nvfp4[..4].copy_from_slice(&[2.0, -2.0, 12.0, 1.0]);
            assert!(holds_bf16(&nvfp4, &expect_nvfp4));
            assert_eq!(
                core::slice::from_raw_parts(scales.ptr, expected_scales.len()),
                &expected_scales
            );
            assert!(
                core::slice::from_raw_parts(generated.ptr, 100)
                    .iter()
                    .all(|&b| b == 0x5a)
            );
            assert_eq!(alias.ptr, plain.ptr);
            assert_eq!(alias.size, plain.size);

            MOCK.with(|c| c.borrow_mut().resident_calls = 0);
            weight_group_set_resident(set, 0);
            assert_eq!(MOCK.with(|c| c.borrow().resident_calls), 11);

            let dependent = weight_group_new_dependent(set, c"test dependent".as_ptr());
            let mut extra = Buf::default();
            weight_group_add_vector(dependent, &raw mut extra, bf16_vec, 0.0, 0);
            assert_eq!(weight_group_load(dependent), 1);
            assert_eq!(
                (*weight_group_slot(dependent)).dependency,
                weight_group_slot(set)
            );
            assert_eq!((*weight_group_slot(dependent)).account, &raw mut account);
            assert_eq!((*dependent).gpu, fake_gpu);

            MOCK.with(|c| c.borrow_mut().freed.clear());
            memory_unload(&raw mut account);
            MOCK.with(|c| {
                let freed = &c.borrow().freed;
                assert_eq!(freed.len(), 12);
                assert_eq!(freed[0], weight_group_slot(dependent) as usize);
            });
            assert_eq!(weight_group_resident_bytes(set), 0);

            weight_group_remove(set, &raw mut generated);
            assert_eq!(weight_group_required_bytes(set), BUFFERS - 100 + SCRATCH);
            assert!(generated.obj.is_null());
            assert_eq!(generated.size, 0);

            assert_eq!(weight_group_load(set), 1);
            assert_eq!(
                read_f32_bits(&plain, 4),
                bf16_values.map(f32::to_bits).to_vec()
            );

            weight_group_free(dependent);
            weight_group_free(set);
            assert_eq!(memory_usage(memory).allocated, 0);
            memory_free(memory);
        }
    }

    #[test]
    fn removing_weight_from_resident_group_terminates_process() {
        const ENV_KEY: &str = "EREMITE_TEST_WEIGHTS_REMOVE_RESIDENT";
        if std::env::var_os(ENV_KEY).is_some() {
            let _mock = MockGuard::install(64);
            // SAFETY: Isolated child process testing fatal removal while loaded.
            unsafe {
                let memory = memory_new();
                memory_set_limit(memory, 1u64 << 20);
                let mut account = MemoryAccount::default();
                memory_account_init(memory, &raw mut account, c"test model".as_ptr(), 0);
                let set =
                    weight_group_new(ptr::null_mut(), &raw mut account, c"test weights".as_ptr());
                let mut target = Buf::default();
                let byte: u8 = 1;
                weight_group_add_generated(
                    set,
                    &raw mut target,
                    16,
                    fill_with_byte,
                    (&raw const byte).cast::<c_void>(),
                    1,
                );
                assert_eq!(weight_group_load(set), 1);
                weight_group_remove(set, &raw mut target);
            }
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "engine::weights::tests::removing_weight_from_resident_group_terminates_process",
            ])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn child test");
        assert_eq!(output.status.code(), Some(1));
    }

    #[test]
    fn tensor_reads_cover_whole_aligned_sectors() {
        const FILE_BYTES: usize = 1 << 20;
        let _mock = MockGuard::install(FILE_BYTES);
        MOCK.with(|cell| {
            let file = &mut cell.borrow_mut().file;
            for (i, byte) in file.iter_mut().enumerate() {
                *byte = ((i as u32).wrapping_mul(2_654_435_761) >> 24) as u8;
            }
        });
        let spans = [
            (12_345u64, 100_000usize),
            (200_001, 3),
            (300_000, 70_000),
            ((FILE_BYTES - 5_000) as u64, 5_000),
        ];
        // SAFETY: Stack `targets` and `account` outlive `weight_group_free`.
        unsafe {
            let memory = memory_new();
            memory_set_limit(memory, 1u64 << 30);
            let mut account = MemoryAccount::default();
            memory_account_init(memory, &raw mut account, c"test model".as_ptr(), 0);
            let set = weight_group_new(ptr::null_mut(), &raw mut account, c"test weights".as_ptr());
            let mut targets = [Buf::default(); 4];
            for (i, &(off, size)) in spans.iter().enumerate() {
                weight_group_add_tensor(
                    set,
                    &raw mut targets[i],
                    Tensor {
                        fd: 3,
                        off,
                        size: size as u64,
                        ..Tensor::default()
                    },
                    0,
                );
            }
            assert_eq!(weight_group_load(set), 1);
            MOCK.with(|cell| {
                let state = cell.borrow();
                assert!(state.reads > 0);
                assert_eq!(state.unaligned, 0);
                for (i, &(off, size)) in spans.iter().enumerate() {
                    let actual = core::slice::from_raw_parts(targets[i].ptr, size);
                    let expected = &state.file[off as usize..off as usize + size];
                    assert_eq!(actual, expected);
                }
            });
            weight_group_free(set);
            memory_free(memory);
        }
    }

    #[test]
    fn stop_request_cancels_model_load_but_completes_pass_load() {
        const ENV_KEY: &str = "EREMITE_TEST_WEIGHTS_STOP_MODE";
        const WEIGHTS: usize = 8;
        const BYTES: usize = 4096;

        if let Ok(mode) = std::env::var(ENV_KEY) {
            static FILLS: AtomicI32 = AtomicI32::new(0);

            unsafe extern "C" fn trigger_stop(_buf: *mut Buf, _params: *const c_void) {
                if FILLS.fetch_add(1, Ordering::Relaxed) == 0 {
                    request_shutdown();
                }
            }

            let model_load = mode == "model";
            let _mock = MockGuard::install(64);
            // SAFETY: Runs inside an isolated child process with clean shutdown flag.
            unsafe {
                let memory = memory_new();
                memory_set_limit(memory, 1u64 << 30);
                let mut account = MemoryAccount::default();
                memory_account_init(memory, &raw mut account, c"test model".as_ptr(), 0);
                let set =
                    weight_group_new(ptr::null_mut(), &raw mut account, c"test weights".as_ptr());
                let mut targets = [Buf::default(); WEIGHTS];
                for target in &mut targets {
                    weight_group_add_generated(set, target, BYTES, trigger_stop, ptr::null(), 0);
                }
                weight_group_set_stop_on_quit(c_int::from(model_load));
                let loaded = weight_group_load(set);
                let fills = FILLS.load(Ordering::Relaxed) as usize;
                if model_load {
                    assert_eq!(fills, 1);
                    assert_eq!(loaded, 0);
                    assert_eq!(memory_ready(weight_group_slot(set)), 0);
                    assert_eq!(memory_usage(memory).allocated, 0);
                    assert_eq!(memory_usage(memory).committed, 0);
                } else {
                    assert_eq!(fills, WEIGHTS);
                    assert_eq!(loaded, 1);
                    assert_eq!(memory_ready(weight_group_slot(set)), 1);
                }
                weight_group_free(set);
                memory_free(memory);
            }
            return;
        }

        let exe = std::env::current_exe().expect("current test binary");
        for mode in ["model", "pass"] {
            let output = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "engine::weights::tests::stop_request_cancels_model_load_but_completes_pass_load",
                    "--test-threads=1",
                ])
                .env(ENV_KEY, mode)
                .output()
                .expect("spawn child test");
            assert!(output.status.success(), "{mode} failed: {output:?}");
        }
    }

    #[test]
    fn owned_weight_group_adapter_works_inside_handle() {
        /// External pin target forwarding to a slot while a handle is mutably borrowed.
        struct SlotPin(*mut MemorySlot);
        impl PinTarget for SlotPin {
            fn set_pinned(&self, pinned: bool) {
                // SAFETY: `self.0` stays live inside the enclosing test scope.
                unsafe { memory_pin(self.0, c_int::from(pinned)) };
            }
        }

        let _mock = MockGuard::install(64);
        // SAFETY: `memory`, `account`, and `target` outlive `handle`.
        unsafe {
            let memory = memory_new();
            memory_set_limit(memory, 1u64 << 20);
            let mut account = MemoryAccount::default();
            memory_account_init(memory, &raw mut account, c"test model".as_ptr(), 0);
            let owned = OwnedWeightGroup::new(ptr::null_mut(), &raw mut account, c"owned");
            let mut target = Buf::default();
            let byte: u8 = 0x3c;
            weight_group_add_generated(
                owned.as_ptr(),
                &raw mut target,
                64,
                fill_with_byte,
                (&raw const byte).cast::<c_void>(),
                1,
            );
            let mut handle = owned.into_handle();
            assert_eq!(handle.required_bytes(), ModelBytes::new(64));
            assert_eq!(handle.resident_bytes(), ModelBytes::ZERO);

            let slot_pin = SlotPin(handle.inner().slot_ptr());
            let pin = PinGuard::acquire(&slot_pin);
            assert_eq!((*handle.inner().slot_ptr()).pins, 1);
            let min = MinimumGuard::new(handle.required_bytes());
            let loaded = handle.load(&pin, &min).expect("load succeeds");
            assert_eq!(loaded.resident_bytes(), ModelBytes::new(64));
            assert_eq!(MOCK.with(|c| c.borrow().resident_calls), 1);
            assert_eq!(MOCK.with(|c| c.borrow().commit_calls), 1);
            assert!(
                core::slice::from_raw_parts(target.ptr, 64)
                    .iter()
                    .all(|&b| b == 0x3c)
            );
            assert!(handle.confirm_loaded(&pin).is_some());
            drop(pin);
            assert_eq!((*handle.inner().slot_ptr()).pins, 0);

            drop(handle);
            assert_eq!(memory_usage(memory).allocated, 0);
            memory_free(memory);
        }
    }
}
