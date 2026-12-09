//! Safe Rust wrappers around the thin Metal 4.1 Objective-C shim (`core/objc/metal.m`).
//!
//! [`ClaimedGpuBuf`] has a private constructor so callers cannot forge an
//! uncounted Metal buffer, and frees its buffer on drop (or defers release via
//! [`ClaimedGpuBuf::mark_to_free`]). [`DeferredGpuBuf`] restricts release to
//! deferred GPU reclamation on drop so in-flight GPU work cannot observe a
//! freed buffer. Concurrent encoders implement [`ConcurrentEncoderBackend`] so
//! parallel dispatch groups are enforced to be strictly balanced via
//! closure-scoped [`ParallelScope`].
//!
//! ```compile_fail
//! use eremite_core::gpu::{Buf, ClaimedGpuBuf};
//! let _forged = ClaimedGpuBuf { raw: Buf::default() };
//! ```
//!
//! ```compile_fail
//! use eremite_core::gpu::{Buf, DeferredGpuBuf};
//! let _forged = DeferredGpuBuf { raw: Buf::default() };
//! ```
//!
//! ```compile_fail
//! use eremite_core::gpu::{Buf, DeferredGpuBuf, gpu_free};
//! let mut buf = DeferredGpuBuf::default();
//! let raw: &mut Buf = buf.as_buf();
//! unsafe { gpu_free(raw as *mut Buf) };
//! ```
//!
//! ```compile_fail
//! use eremite_core::gpu::Buf;
//! let buf = Buf::default();
//! let _bad: &[bool] = unsafe { buf.as_slice::<bool>() };
//! ```

use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use core::ptr;

use crate::bytes::PageAlignedBytes;
use crate::memory::{MemoryAdmission, MemorySlot};
use crate::platform::threads::ThreadsEvent;
use crate::traits::{ConcurrentCommandEncoder, ConcurrentEncoderBackend, ParallelScope};

/// Maximum tracked committing-thread states reported inside [`GpuTimes`].
pub const GPU_THREAD_STATES: usize = 8;

/// Opaque Metal GPU handle managed by `core/objc/metal.m`.
#[repr(C)]
pub struct Gpu {
    _private: [u8; 0],
}

/// Opaque GPU event counter managed by `core/objc/metal.m`.
#[repr(C)]
pub struct GpuEvent {
    _private: [u8; 0],
}

/// Opaque GPU clock-keeper handle managed by `core/objc/metal.m`.
#[repr(C)]
pub struct GpuClockKeeper {
    _private: [u8; 0],
}

/// Compiled Metal compute pipeline handle returned by [`find_kernel`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct KernelId(c_int);

impl KernelId {
    /// Returns the raw integer kernel table index.
    pub const fn raw(self) -> c_int {
        self.0
    }
}

/// Marker trait for plain numeric element types safely readable from any initialized byte pattern.
///
/// # Safety
/// Every possible bit pattern of `Self` must be a valid initialized value with no interior
/// padding requirements or pointer provenance constraints.
pub unsafe trait HostElement: Copy {}

// SAFETY: Primitive integers and IEEE-754 floats accept every bit pattern with no padding.
unsafe impl HostElement for u8 {}
// SAFETY: Primitive signed byte accepts every bit pattern.
unsafe impl HostElement for i8 {}
// SAFETY: Primitive 16-bit unsigned integer accepts every bit pattern.
unsafe impl HostElement for u16 {}
// SAFETY: Primitive 16-bit signed integer accepts every bit pattern.
unsafe impl HostElement for i16 {}
// SAFETY: Primitive 32-bit unsigned integer accepts every bit pattern.
unsafe impl HostElement for u32 {}
// SAFETY: Primitive 32-bit signed integer accepts every bit pattern.
unsafe impl HostElement for i32 {}
// SAFETY: Primitive 64-bit unsigned integer accepts every bit pattern.
unsafe impl HostElement for u64 {}
// SAFETY: Primitive 64-bit signed integer accepts every bit pattern.
unsafe impl HostElement for i64 {}
// SAFETY: Pointer-sized unsigned integer accepts every bit pattern.
unsafe impl HostElement for usize {}
// SAFETY: Pointer-sized signed integer accepts every bit pattern.
unsafe impl HostElement for isize {}
// SAFETY: IEEE-754 binary32 accepts every bit pattern.
unsafe impl HostElement for f32 {}
// SAFETY: IEEE-754 binary64 accepts every bit pattern.
unsafe impl HostElement for f64 {}

/// ABI-compatible GPU buffer or view descriptor matching `Buf` in `core/objc/gpu.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Buf {
    /// Owning GPU handle.
    pub gpu: *mut Gpu,
    /// Underlying `id<MTLBuffer>` pointer.
    pub obj: *mut c_void,
    /// CPU-visible base pointer of this view.
    pub ptr: *mut u8,
    /// Byte length of this view.
    pub size: usize,
    /// Byte offset from the start of the underlying Metal buffer.
    pub off: u32,
    /// 64-bit GPU virtual address of byte 0 of the underlying Metal buffer.
    pub address: u64,
    /// Accounting slot owning this buffer (`null` for unowned views).
    pub memory: *mut MemorySlot,
    /// Counted allocation size (`0` for views).
    pub allocated: usize,
}

impl Default for Buf {
    fn default() -> Self {
        Self {
            gpu: ptr::null_mut(),
            obj: ptr::null_mut(),
            ptr: ptr::null_mut(),
            size: 0,
            off: 0,
            address: 0,
            memory: ptr::null_mut(),
            allocated: 0,
        }
    }
}

impl Buf {
    /// Returns whether this descriptor carries a live Metal buffer object.
    pub const fn is_valid(&self) -> bool {
        !self.obj.is_null()
    }

    /// Returns a zero-cost sub-view starting at `offset` with `len` bytes.
    pub fn slice(&self, offset: usize, len: usize) -> Option<Self> {
        let end = offset.checked_add(len)?;
        if !self.is_valid() || end > self.size {
            return None;
        }
        let off = u32::try_from(usize::try_from(self.off).ok()?.checked_add(offset)?).ok()?;
        // SAFETY: `offset <= self.size` stays within the single mapped Metal allocation.
        let ptr_sub = if self.ptr.is_null() {
            ptr::null_mut()
        } else {
            unsafe { self.ptr.add(offset) }
        };
        Some(Self {
            gpu: self.gpu,
            obj: self.obj,
            ptr: ptr_sub,
            size: len,
            off,
            address: self.address,
            memory: self.memory,
            allocated: 0,
        })
    }

    /// Returns a shared byte slice bounded strictly by `self.size`.
    ///
    /// Panics if `self.size > 0` and `self.ptr` is null.
    ///
    /// # Safety
    /// When `self.size > 0`, `self.ptr` must point to `self.size` live, initialized bytes
    /// without concurrent CPU or GPU writers for the returned lifetime.
    pub unsafe fn as_bytes(&self) -> &[u8] {
        if self.size == 0 {
            return &[];
        }
        assert!(
            !self.ptr.is_null(),
            "Buf::as_bytes called on null ptr with size {}",
            self.size
        );
        // SAFETY: Caller guarantees `self.ptr[..self.size]` is live, initialized, and immutable.
        unsafe { core::slice::from_raw_parts(self.ptr, self.size) }
    }

    /// Returns a mutable byte slice bounded strictly by `self.size`.
    ///
    /// Panics if `self.size > 0` and `self.ptr` is null.
    ///
    /// # Safety
    /// When `self.size > 0`, `self.ptr` must point to `self.size` live, initialized bytes
    /// with exclusive access (no concurrent CPU or GPU access) for the returned lifetime.
    pub unsafe fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.size == 0 {
            return &mut [];
        }
        assert!(
            !self.ptr.is_null(),
            "Buf::as_bytes_mut called on null ptr with size {}",
            self.size
        );
        // SAFETY: Caller guarantees exclusive access to `self.ptr[..self.size]`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    /// Fills the entire `self.size` span with `value`.
    ///
    /// Panics if `self.size > 0` and `self.ptr` is null.
    ///
    /// # Safety
    /// Same preconditions as [`Self::as_bytes_mut`].
    pub unsafe fn fill_bytes(&mut self, value: u8) {
        // SAFETY: Forwarded to caller's exclusive-access guarantee.
        unsafe { self.as_bytes_mut() }.fill(value);
    }

    /// Zeroes the entire `self.size` span.
    ///
    /// Panics if `self.size > 0` and `self.ptr` is null.
    ///
    /// # Safety
    /// Same preconditions as [`Self::as_bytes_mut`].
    pub unsafe fn zero_fill(&mut self) {
        // SAFETY: Forwarded to caller's exclusive-access guarantee.
        unsafe { self.fill_bytes(0) };
    }

    /// Zeroes the first `len` bytes of this buffer, panicking if `len > self.size`.
    ///
    /// # Safety
    /// Same preconditions as [`Self::as_bytes_mut`].
    pub unsafe fn zero_prefix(&mut self, len: usize) {
        assert!(
            len <= self.size,
            "Buf::zero_prefix length {len} exceeds buffer size {}",
            self.size
        );
        // SAFETY: Forwarded to caller's exclusive-access guarantee; `len <= self.size`.
        let bytes = unsafe { self.as_bytes_mut() };
        bytes[..len].fill(0);
    }

    /// Copies `src` into the start of this buffer, panicking if `src.len() > self.size`.
    ///
    /// # Safety
    /// Same preconditions as [`Self::as_bytes_mut`]; `src` must not alias `self.ptr`.
    pub unsafe fn copy_from_bytes(&mut self, src: &[u8]) {
        assert!(
            src.len() <= self.size,
            "Buf::copy_from_bytes length {} exceeds buffer size {}",
            src.len(),
            self.size
        );
        // SAFETY: Forwarded to caller's exclusive-access guarantee; `src.len() <= self.size`.
        let bytes = unsafe { self.as_bytes_mut() };
        bytes[..src.len()].copy_from_slice(src);
    }

    /// Returns a shared typed slice covering `self.size / size_of::<T>()` elements.
    ///
    /// Panics if `self.size >= size_of::<T>()` and `self.ptr` is null or misaligned for `T`.
    ///
    /// # Safety
    /// Same preconditions as [`Self::as_bytes`].
    pub unsafe fn as_slice<T: HostElement>(&self) -> &[T] {
        let elem = core::mem::size_of::<T>();
        assert!(elem > 0, "Buf::as_slice does not accept zero-sized types");
        let count = self.size / elem;
        if count == 0 {
            return &[];
        }
        assert!(
            !self.ptr.is_null(),
            "Buf::as_slice called on null ptr with size {}",
            self.size
        );
        let align = core::mem::align_of::<T>();
        assert!(
            (self.ptr as usize).is_multiple_of(align),
            "Buf::as_slice pointer {:p} is not aligned to {align}",
            self.ptr
        );
        // SAFETY: Alignment verified, `count * elem <= self.size`, and `T: HostElement`.
        unsafe { core::slice::from_raw_parts(self.ptr.cast::<T>(), count) }
    }

    /// Returns a mutable typed slice covering `self.size / size_of::<T>()` elements.
    ///
    /// Panics if `self.size >= size_of::<T>()` and `self.ptr` is null or misaligned for `T`.
    ///
    /// # Safety
    /// Same preconditions as [`Self::as_bytes_mut`].
    pub unsafe fn as_slice_mut<T: HostElement>(&mut self) -> &mut [T] {
        let elem = core::mem::size_of::<T>();
        assert!(
            elem > 0,
            "Buf::as_slice_mut does not accept zero-sized types"
        );
        let count = self.size / elem;
        if count == 0 {
            return &mut [];
        }
        assert!(
            !self.ptr.is_null(),
            "Buf::as_slice_mut called on null ptr with size {}",
            self.size
        );
        let align = core::mem::align_of::<T>();
        assert!(
            (self.ptr as usize).is_multiple_of(align),
            "Buf::as_slice_mut pointer {:p} is not aligned to {align}",
            self.ptr
        );
        // SAFETY: Alignment verified, `count * elem <= self.size`, exclusive access, and `T: HostElement`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.cast::<T>(), count) }
    }
}

/// ABI-compatible command buffer state matching `GpuCommandBuffer`.
#[repr(C)]
pub struct GpuCommandBuffer {
    /// Owning GPU handle.
    pub gpu: *mut Gpu,
    /// Active Metal command buffer (`null` after commit).
    pub buffer: *mut c_void,
    /// Active compute encoder (`null` after commit).
    pub encoder: *mut c_void,
    /// Monotonic command buffer sequence number.
    pub number: u64,
    /// Non-zero when begun inside the main queue order.
    pub in_queue: c_int,
    /// Non-zero when using a concurrent compute encoder.
    pub concurrent: c_int,
    /// Active parallel-group nesting depth.
    pub parallel_depth: c_int,
    /// Non-zero when a prior dispatch requires a barrier before the next one.
    pub needs_barrier: c_int,
}

/// Residency set summary matching `GpuResidency`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GpuResidency {
    /// Count of active Metal residency sets.
    pub sets: u32,
    /// Count of buffers currently attached to residency sets.
    pub buffers: u32,
    /// Total bytes across all residency sets after the next commit.
    pub bytes: u64,
    /// Byte size of the largest single residency set.
    pub largest_set: u64,
}

/// GPU busy and idle timing breakdown matching `GpuTimes`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTimes {
    /// Seconds the GPU ran checked command buffers.
    pub busy_seconds: c_double,
    /// Seconds the GPU sat idle between checked command buffers.
    pub idle_seconds: c_double,
    /// Seconds spent by the committing thread in each state index.
    pub thread_seconds: [c_double; GPU_THREAD_STATES],
    /// GPU idle seconds accumulated while the thread was in each state index.
    pub idle_by_state: [c_double; GPU_THREAD_STATES],
}

#[allow(improper_ctypes)]
unsafe extern "C" {
    /// Opens the default Metal device and compiles `source[..len]` as Metal 4.1.
    pub fn gpu_new(source: *const c_char, len: usize) -> *mut Gpu;
    /// Resolves a kernel by NUL-terminated name or terminates on missing symbol.
    pub fn gpu_find_kernel(gpu: *mut Gpu, name: *const c_char) -> c_int;
    /// Rounds `size` up to whole hardware pages.
    pub fn gpu_round_up_to_pages(size: usize) -> usize;
    /// Allocates a buffer under `Required` admission with wait-for-return retries.
    pub fn gpu_try_alloc_required(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf;
    /// Allocates a required buffer or aborts if it does not fit.
    pub fn gpu_alloc(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf;
    /// Allocates a buffer under `mode`, returning an empty `Buf` on refusal.
    pub fn gpu_try_alloc(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: usize,
        mode: MemoryAdmission,
    ) -> Buf;
    /// Returns Metal's recommended working-set size in bytes.
    pub fn gpu_recommended_working_set(gpu: *mut Gpu) -> u64;
    /// Frees `b`, releases its memory claim, and clears `*b`.
    pub fn gpu_free(b: *mut Buf);
    /// Defers freeing `b` until all previously begun command buffers complete.
    pub fn gpu_mark_to_free(b: *mut Buf);
    /// Marks `b`'s underlying buffer resident (`resident != 0`) or non-resident.
    pub fn gpu_set_resident(b: *const Buf, resident: c_int);
    /// Commits pending residency-set updates.
    pub fn gpu_commit_residency(gpu: *mut Gpu);
    /// Sets the target maximum byte size per residency set.
    pub fn gpu_set_residency_set_bytes(gpu: *mut Gpu, bytes: u64);
    /// Returns current residency-set totals.
    pub fn gpu_residency(gpu: *mut Gpu) -> GpuResidency;
    /// Begins an in-order serial command buffer.
    pub fn gpu_begin(gpu: *mut Gpu) -> GpuCommandBuffer;
    /// Begins a detached serial command buffer.
    pub fn gpu_begin_detached(gpu: *mut Gpu) -> GpuCommandBuffer;
    /// Begins an in-order concurrent command buffer.
    pub fn gpu_begin_concurrent(gpu: *mut Gpu) -> GpuCommandBuffer;
    /// Begins a detached concurrent command buffer.
    pub fn gpu_begin_detached_concurrent(gpu: *mut Gpu) -> GpuCommandBuffer;
    /// Inserts a memory barrier on a concurrent compute encoder.
    pub fn gpu_barrier(c: *mut GpuCommandBuffer);
    /// Opens a parallel dispatch group on a concurrent compute encoder.
    pub fn gpu_parallel_begin(c: *mut GpuCommandBuffer);
    /// Closes a parallel dispatch group on a concurrent compute encoder.
    pub fn gpu_parallel_end(c: *mut GpuCommandBuffer);
    /// Ends encoding and commits `c`.
    pub fn gpu_commit(c: *mut GpuCommandBuffer);
    /// Selects compiled kernel `k`.
    pub fn gpu_select_kernel(c: *mut GpuCommandBuffer, k: c_int);
    /// Binds buffer `b` at byte offset `off` to argument index `idx`.
    pub fn gpu_bind_buffer(c: *mut GpuCommandBuffer, idx: c_int, b: *const Buf, off: usize);
    /// Copies `n` inline parameter bytes to argument index `idx`.
    pub fn gpu_copy_bytes(c: *mut GpuCommandBuffer, idx: c_int, p: *const c_void, n: usize);
    /// Declares device-address read usage of `b`.
    pub fn gpu_declare_read(c: *mut GpuCommandBuffer, b: *const Buf);
    /// Dispatches a compute grid of threadgroups.
    pub fn gpu_run_kernel(
        c: *mut GpuCommandBuffer,
        groups_x: u32,
        groups_y: u32,
        groups_z: u32,
        threads_x: u32,
        threads_y: u32,
        threads_z: u32,
    );
    /// Dispatches an indirect compute grid from `(u32, u32, u32)` at `off` in `indirect`.
    pub fn gpu_run_kernel_indirect(
        c: *mut GpuCommandBuffer,
        indirect: *const Buf,
        off: usize,
        threads_x: u32,
        threads_y: u32,
        threads_z: u32,
    );
    /// Creates a GPU shared event initialized to 0.
    pub fn gpu_event_new(gpu: *mut Gpu) -> *mut GpuEvent;
    /// Frees a GPU shared event.
    pub fn gpu_event_free(event: *mut GpuEvent);
    /// Encodes a signal increment on `event` and returns the signaled value.
    pub fn gpu_signal(c: *mut GpuCommandBuffer, event: *mut GpuEvent) -> u64;
    /// Waits for `event` to reach `value`.
    pub fn gpu_wait_signal(event: *mut GpuEvent, value: u64);
    /// Polls whether `event` has reached `value`.
    pub fn gpu_has_signaled(event: *mut GpuEvent, value: u64) -> c_int;
    /// Signals `target` once `event` reaches `value`.
    pub fn gpu_event_notify(event: *mut GpuEvent, value: u64, target: *mut ThreadsEvent);
    /// Sets the GPU signal wait timeout in seconds.
    pub fn gpu_set_signal_timeout(gpu: *mut Gpu, seconds: c_double);
    /// Creates a GPU clock keeper backed by `slot`.
    pub fn gpu_clock_keeper_new(gpu: *mut Gpu, slot: *mut MemorySlot) -> *mut GpuClockKeeper;
    /// Schedules a low-overhead clock-keep spin for `seconds`.
    pub fn gpu_keep_clock_up(keeper: *mut GpuClockKeeper, seconds: c_double);
    /// Waits for pending clock-keeper spins to finish.
    pub fn gpu_wait_for_clock_keeper(keeper: *mut GpuClockKeeper);
    /// Waits for all committed command buffers on `gpu`.
    pub fn gpu_sync(gpu: *mut Gpu);
    /// Polls finished command buffers and reclaims eligible deferred buffers.
    pub fn gpu_check_finished(gpu: *mut Gpu);
    /// Returns the last committed command buffer number.
    pub fn gpu_last_committed(gpu: *mut Gpu) -> u64;
    /// Polls whether command buffer `number` finished.
    pub fn gpu_has_finished(gpu: *mut Gpu, number: u64) -> c_int;
    /// Waits until command buffer `number` finishes.
    pub fn gpu_wait_until_finished(gpu: *mut Gpu, number: u64);
    /// Signals `target` when command buffer `number` finishes.
    pub fn gpu_notify_finished(gpu: *mut Gpu, number: u64, target: *mut ThreadsEvent);
    /// Returns count of uncommitted in-queue command buffers.
    pub fn gpu_count_uncommitted_in_queue(gpu: *mut Gpu) -> c_int;
    /// Sets the active thread state index for GPU idle attribution.
    pub fn gpu_set_thread_state(gpu: *mut Gpu, state: c_int);
    /// Returns accumulated GPU timing counters.
    pub fn gpu_times(gpu: *mut Gpu) -> GpuTimes;
    /// Reclaims deferred buffers, commits residency sets, and drains autorelease pool.
    pub fn gpu_return_freed_memory(gpu: *mut Gpu);
}

/// Owned Metal GPU buffer counted in a [`MemorySlot`] and freed on [`Drop`].
///
/// The `raw` field is private so callers can obtain a [`ClaimedGpuBuf`] only
/// through [`ClaimedGpuBuf::try_alloc`], [`ClaimedGpuBuf::try_alloc_required`],
/// or [`ClaimedGpuBuf::alloc_required`].
pub struct ClaimedGpuBuf {
    /// Underlying counted Metal buffer descriptor.
    raw: Buf,
}

impl ClaimedGpuBuf {
    /// Attempts to allocate `size` bytes under `mode`, returning `None` if refused.
    ///
    /// # Safety
    /// `gpu` and `slot` must point to live objects that outlive the returned buffer.
    pub unsafe fn try_alloc(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: usize,
        mode: MemoryAdmission,
    ) -> Option<Self> {
        // SAFETY: Caller guarantees `gpu` and `slot` are live.
        let raw = unsafe { gpu_try_alloc(gpu, slot, size, mode) };
        if raw.is_valid() {
            Some(Self { raw })
        } else {
            None
        }
    }

    /// Attempts to allocate `size` bytes as required memory, waiting while RAM returns.
    ///
    /// # Safety
    /// `gpu` and `slot` must point to live objects that outlive the returned buffer.
    pub unsafe fn try_alloc_required(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: usize,
    ) -> Option<Self> {
        // SAFETY: Caller guarantees `gpu` and `slot` are live.
        let raw = unsafe { gpu_try_alloc_required(gpu, slot, size) };
        if raw.is_valid() {
            Some(Self { raw })
        } else {
            None
        }
    }

    /// Allocates `size` page-aligned bytes as required memory or aborts.
    ///
    /// # Safety
    /// `gpu` and `slot` must point to live objects that outlive the returned buffer.
    pub unsafe fn alloc_aligned_required(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: PageAlignedBytes,
    ) -> Self {
        // SAFETY: Caller guarantees `gpu` and `slot` are live.
        let raw = unsafe { gpu_alloc(gpu, slot, size.get() as usize) };
        Self { raw }
    }

    /// Borrows the underlying raw [`Buf`] descriptor.
    pub const fn as_buf(&self) -> &Buf {
        &self.raw
    }

    /// Returns the CPU-mapped byte slice (`size` bytes).
    pub fn as_slice(&self) -> &[u8] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &[]
        } else {
            // SAFETY: Unified-memory Metal buffer stays valid for `&self`.
            unsafe { core::slice::from_raw_parts(self.raw.ptr, self.raw.size) }
        }
    }

    /// Returns the mutable CPU-mapped byte slice (`size` bytes).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &mut []
        } else {
            // SAFETY: Unified-memory Metal buffer stays exclusively owned for `&mut self`.
            unsafe { core::slice::from_raw_parts_mut(self.raw.ptr, self.raw.size) }
        }
    }

    /// Fills all CPU-mapped bytes of this buffer with `value`.
    pub fn fill_bytes(&mut self, value: u8) {
        self.as_mut_slice().fill(value);
    }

    /// Zeroes all CPU-mapped bytes of this buffer.
    pub fn zero_fill(&mut self) {
        self.fill_bytes(0);
    }

    /// Returns a shared typed slice over the CPU-mapped unified-memory bytes.
    ///
    /// Panics if the mapped base pointer is misaligned for `T`.
    pub fn as_typed_slice<T: HostElement>(&self) -> &[T] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &[]
        } else {
            // SAFETY: `ClaimedGpuBuf` owns the live unified-memory buffer for `&self`.
            unsafe { self.raw.as_slice::<T>() }
        }
    }

    /// Returns a mutable typed slice over the CPU-mapped unified-memory bytes.
    ///
    /// Panics if the mapped base pointer is misaligned for `T`.
    pub fn as_typed_slice_mut<T: HostElement>(&mut self) -> &mut [T] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &mut []
        } else {
            // SAFETY: `ClaimedGpuBuf` exclusively owns the live buffer for `&mut self`.
            unsafe { self.raw.as_slice_mut::<T>() }
        }
    }

    /// Sets whether this buffer belongs to a Metal residency set.
    pub fn set_resident(&self, resident: bool) {
        // SAFETY: `self.raw` is a valid live `Buf`.
        unsafe { gpu_set_resident(&raw const self.raw, c_int::from(resident)) };
    }

    /// Defers buffer release until all earlier GPU command buffers finish,
    /// consuming `self` so it cannot be used after marking.
    pub fn mark_to_free(mut self) {
        if self.raw.is_valid() {
            // SAFETY: Transfers ownership to Metal's deferred-free queue and clears `self.raw`.
            unsafe { gpu_mark_to_free(&raw mut self.raw) };
        }
    }

    /// Converts this buffer into a deferred-reclaim GPU buffer.
    pub fn into_deferred(self) -> DeferredGpuBuf {
        let this = core::mem::ManuallyDrop::new(self);
        DeferredGpuBuf { raw: this.raw }
    }
}

impl Drop for ClaimedGpuBuf {
    fn drop(&mut self) {
        if self.raw.is_valid() {
            // SAFETY: Releases the Metal buffer and its `MemorySlot` claim once.
            unsafe { gpu_free(&raw mut self.raw) };
        }
    }
}

/// Owned Metal GPU buffer whose drop always defers release until pending GPU work finishes.
///
/// The `raw` field is private and no mutable descriptor accessor is exposed so
/// callers cannot pass the underlying buffer to immediate GPU release.
#[derive(Default)]
pub struct DeferredGpuBuf {
    /// Underlying counted Metal buffer descriptor.
    raw: Buf,
}

impl DeferredGpuBuf {
    /// Attempts to allocate `size` bytes under `mode`, returning `None` if refused.
    ///
    /// # Safety
    /// `gpu` and `slot` must point to live objects that outlive the returned buffer.
    pub unsafe fn try_alloc(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: usize,
        mode: MemoryAdmission,
    ) -> Option<Self> {
        // SAFETY: Caller guarantees `gpu` and `slot` are live.
        unsafe { ClaimedGpuBuf::try_alloc(gpu, slot, size, mode) }.map(Self::from_claimed)
    }

    /// Attempts to allocate `size` bytes as required memory, waiting while RAM returns.
    ///
    /// # Safety
    /// `gpu` and `slot` must point to live objects that outlive the returned buffer.
    pub unsafe fn try_alloc_required(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: usize,
    ) -> Option<Self> {
        // SAFETY: Caller guarantees `gpu` and `slot` are live.
        unsafe { ClaimedGpuBuf::try_alloc_required(gpu, slot, size) }.map(Self::from_claimed)
    }

    /// Takes ownership of a claimed GPU buffer so it drops through deferred release.
    pub fn from_claimed(buf: ClaimedGpuBuf) -> Self {
        buf.into_deferred()
    }

    /// Takes ownership of an existing raw GPU buffer descriptor for deferred release.
    ///
    /// # Safety
    /// `raw` must be empty or uniquely owned and allocated from a live GPU and memory slot.
    pub unsafe fn from_raw(raw: Buf) -> Self {
        Self { raw }
    }

    /// Returns whether this buffer holds a non-null Metal object.
    pub const fn is_valid(&self) -> bool {
        self.raw.is_valid()
    }

    /// Borrows the underlying raw descriptor as read-only.
    pub const fn as_buf(&self) -> &Buf {
        &self.raw
    }

    /// Returns the CPU-mapped byte slice.
    pub fn as_slice(&self) -> &[u8] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &[]
        } else {
            // SAFETY: Unified-memory Metal buffer stays valid for `&self`.
            unsafe { core::slice::from_raw_parts(self.raw.ptr, self.raw.size) }
        }
    }

    /// Returns the mutable CPU-mapped byte slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &mut []
        } else {
            // SAFETY: Unified-memory Metal buffer stays exclusively owned for `&mut self`.
            unsafe { core::slice::from_raw_parts_mut(self.raw.ptr, self.raw.size) }
        }
    }

    /// Fills all CPU-mapped bytes of this buffer with `value`.
    pub fn fill_bytes(&mut self, value: u8) {
        self.as_mut_slice().fill(value);
    }

    /// Zeroes all CPU-mapped bytes of this buffer.
    pub fn zero_fill(&mut self) {
        self.fill_bytes(0);
    }

    /// Returns a shared typed slice over the CPU-mapped unified-memory bytes.
    pub fn as_typed_slice<T: HostElement>(&self) -> &[T] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &[]
        } else {
            // SAFETY: Buffer owns the live unified-memory allocation for `&self`.
            unsafe { self.raw.as_slice::<T>() }
        }
    }

    /// Returns a mutable typed slice over the CPU-mapped unified-memory bytes.
    pub fn as_typed_slice_mut<T: HostElement>(&mut self) -> &mut [T] {
        if self.raw.ptr.is_null() || self.raw.size == 0 {
            &mut []
        } else {
            // SAFETY: Buffer exclusively owns the live allocation for `&mut self`.
            unsafe { self.raw.as_slice_mut::<T>() }
        }
    }

    /// Sets whether this buffer belongs to a Metal residency set.
    pub fn set_resident(&self, resident: bool) {
        // SAFETY: `self.raw` is a valid live `Buf`.
        unsafe { gpu_set_resident(&raw const self.raw, c_int::from(resident)) };
    }
}

impl From<ClaimedGpuBuf> for DeferredGpuBuf {
    fn from(buf: ClaimedGpuBuf) -> Self {
        Self::from_claimed(buf)
    }
}

impl Drop for DeferredGpuBuf {
    fn drop(&mut self) {
        if self.raw.is_valid() {
            // SAFETY: Enqueues release until all earlier GPU command buffers complete.
            unsafe { gpu_mark_to_free(&raw mut self.raw) };
        }
    }
}

/// Resolves a named Metal kernel into a typed [`KernelId`].
///
/// # Safety
/// `gpu` must point to a live [`Gpu`] handle.
pub unsafe fn find_kernel(gpu: *mut Gpu, name: &'static CStr) -> KernelId {
    // SAFETY: `name` has `'static` lifetime matching `gpu_find_kernel`'s contract.
    KernelId(unsafe { gpu_find_kernel(gpu, name.as_ptr()) })
}

/// Adapter backing [`ConcurrentCommandEncoder`] with a live Metal concurrent encoder.
pub struct MetalConcurrentBackend {
    /// Active Metal command buffer with `concurrent == 1`.
    cmd: GpuCommandBuffer,
}

impl MetalConcurrentBackend {
    /// Begins an in-queue concurrent Metal command buffer wrapped in [`ConcurrentCommandEncoder`].
    ///
    /// # Safety
    /// `gpu` must point to a live [`Gpu`].
    pub unsafe fn begin(gpu: *mut Gpu) -> ConcurrentCommandEncoder<Self> {
        // SAFETY: Caller provides a live `Gpu`.
        ConcurrentCommandEncoder::new(Self {
            cmd: unsafe { gpu_begin_concurrent(gpu) },
        })
    }

    /// Begins a detached concurrent Metal command buffer wrapped in [`ConcurrentCommandEncoder`].
    ///
    /// # Safety
    /// `gpu` must point to a live [`Gpu`].
    pub unsafe fn begin_detached(gpu: *mut Gpu) -> ConcurrentCommandEncoder<Self> {
        // SAFETY: Caller provides a live `Gpu`.
        ConcurrentCommandEncoder::new(Self {
            cmd: unsafe { gpu_begin_detached_concurrent(gpu) },
        })
    }

    /// Returns the raw [`GpuCommandBuffer`] pointer for kernel dispatch helpers.
    pub fn raw_mut(&mut self) -> *mut GpuCommandBuffer {
        &raw mut self.cmd
    }

    /// Commits the command buffer, consuming `self` so post-commit encoding cannot compile.
    pub fn commit(mut self) {
        if !self.cmd.buffer.is_null() {
            // SAFETY: Valid uncommitted command buffer.
            unsafe { gpu_commit(&raw mut self.cmd) };
        }
    }
}

impl ConcurrentEncoderBackend for MetalConcurrentBackend {
    fn parallel_begin(&mut self) {
        // SAFETY: `self.cmd` is an active concurrent command buffer.
        unsafe { gpu_parallel_begin(&raw mut self.cmd) };
    }

    fn parallel_end(&mut self) {
        // SAFETY: Called strictly paired with `parallel_begin` by `ParallelScope`.
        unsafe { gpu_parallel_end(&raw mut self.cmd) };
    }

    fn barrier(&mut self) {
        // SAFETY: `self.cmd` is an active concurrent command buffer.
        unsafe { gpu_barrier(&raw mut self.cmd) };
    }
}

/// Encodes a typed kernel dispatch inside a [`ParallelScope`].
pub fn dispatch_in_scope<F>(scope: &mut ParallelScope<'_, MetalConcurrentBackend>, encode: F)
where
    F: FnOnce(*mut GpuCommandBuffer),
{
    encode(scope.encoder_mut().raw_mut());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wraps an aligned byte slice in a non-owning `Buf` view for host unit tests.
    fn host_buf(bytes: &mut [u8]) -> Buf {
        Buf {
            ptr: bytes.as_mut_ptr(),
            size: bytes.len(),
            ..Buf::default()
        }
    }

    #[test]
    fn buf_checked_byte_and_typed_slices_round_trip() {
        let mut backing = [0u32; 4];
        let raw_bytes = backing.as_mut_ptr().cast::<u8>();
        let mut buf = Buf {
            ptr: raw_bytes,
            size: core::mem::size_of_val(&backing) - 2,
            ..Buf::default()
        };
        // SAFETY: `backing` stays uniquely owned by `buf` for this test scope.
        unsafe {
            buf.fill_bytes(0xAB);
            assert_eq!(buf.as_bytes().len(), 14);
            assert!(buf.as_bytes().iter().all(|&b| b == 0xAB));
            buf.zero_prefix(4);
            assert_eq!(&buf.as_bytes()[..4], &[0, 0, 0, 0]);
            assert_eq!(buf.as_bytes()[4], 0xAB);
            buf.copy_from_bytes(&[1, 2, 3, 4]);
            assert_eq!(&buf.as_bytes()[..4], &[1, 2, 3, 4]);
            buf.zero_fill();
            assert!(buf.as_bytes().iter().all(|&b| b == 0));

            let ints = buf.as_slice_mut::<i32>();
            assert_eq!(ints.len(), 3);
            ints.copy_from_slice(&[10, -20, 30]);
            assert_eq!(buf.as_slice::<i32>(), &[10, -20, 30]);
        }

        let mut empty = Buf::default();
        // SAFETY: Zero-length `Buf` produces empty slices without dereferencing `ptr`.
        unsafe {
            assert!(empty.as_bytes().is_empty());
            assert!(empty.as_bytes_mut().is_empty());
            assert!(empty.as_slice::<i32>().is_empty());
            assert!(empty.as_slice_mut::<i32>().is_empty());
            empty.zero_fill();
            empty.zero_prefix(0);
            empty.copy_from_bytes(&[]);
        }
    }

    #[test]
    #[should_panic(expected = "exceeds buffer size")]
    fn buf_zero_prefix_panics_on_overflow() {
        let mut backing = [0u8; 8];
        let mut buf = host_buf(&mut backing);
        // SAFETY: Panics before writing past `buf.size`.
        unsafe { buf.zero_prefix(9) };
    }

    #[test]
    #[should_panic(expected = "exceeds buffer size")]
    fn buf_copy_from_bytes_panics_on_overflow() {
        let mut backing = [0u8; 4];
        let mut buf = host_buf(&mut backing);
        // SAFETY: Panics before copying past `buf.size`.
        unsafe { buf.copy_from_bytes(&[1, 2, 3, 4, 5]) };
    }

    #[test]
    #[should_panic(expected = "not aligned")]
    fn buf_as_slice_panics_when_misaligned() {
        let mut backing = [0u64; 2];
        // SAFETY: Byte offset 1 stays inside `backing` and guarantees `u32` misalignment.
        let unaligned = unsafe { backing.as_mut_ptr().cast::<u8>().add(1) };
        let buf = Buf {
            ptr: unaligned,
            size: 8,
            ..Buf::default()
        };
        // SAFETY: Panics on alignment check before creating the slice.
        let _ = unsafe { buf.as_slice::<u32>() };
    }

    #[test]
    #[should_panic(expected = "null ptr")]
    fn buf_as_bytes_panics_on_null_with_nonzero_size() {
        let buf = Buf {
            size: 16,
            ..Buf::default()
        };
        // SAFETY: Panics on null pointer check before dereferencing.
        let _ = unsafe { buf.as_bytes() };
    }

    #[test]
    fn deferred_gpu_buf_default_is_empty_and_drops_safely() {
        let mut buf = DeferredGpuBuf::default();
        assert!(!buf.is_valid());
        assert!(buf.as_slice().is_empty());
        assert!(buf.as_mut_slice().is_empty());
        assert!(buf.as_typed_slice::<u32>().is_empty());
        assert!(buf.as_typed_slice_mut::<u32>().is_empty());
        assert!(!buf.as_buf().is_valid());
    }
}
