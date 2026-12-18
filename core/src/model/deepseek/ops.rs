//! Zero-overhead dispatch shims for Metal GPU, expert store, KV pages, I/O, and threads.
//!
//! Outside `#[cfg(test)]` every call inlines directly to the underlying runtime function
//! and routes concurrent encoder creation through [`MetalConcurrentBackend`] and parallel
//! dispatch scopes through [`ConcurrentCommandEncoder::parallel`]. Under `#[cfg(test)]`,
//! unit tests can install scoped per-thread stand-in hooks via [`TestHooks`].

#[cfg(test)]
use core::cell::Cell;
use core::ffi::{c_double, c_int, c_void};
use core::ptr;

use crate::engine::expert_store::{
    ExpertPlace, ExpertStore, ExpertStoreCounts, expert_store_active_counts as real_es_counts,
    expert_store_age_and_resize as real_es_age, expert_store_cancel_read_aheads as real_es_cancel,
    expert_store_count_use as real_es_count_use,
    expert_store_credit_near_misses as real_es_credit_near,
    expert_store_get_buffer as real_es_get_buffer, expert_store_hold as real_es_hold,
    expert_store_hold_layer as real_es_hold_layer, expert_store_is_ready as real_es_is_ready,
    expert_store_layer_is_reachable as real_es_layer_reachable,
    expert_store_locate as real_es_locate, expert_store_mapped_count as real_es_mapped_count,
    expert_store_read_ahead as real_es_read_ahead, expert_store_release as real_es_release,
    expert_store_release_layer as real_es_release_layer,
    expert_store_resize_when_idle as real_es_resize_idle,
    expert_store_set_prompt_layer as real_es_set_prompt_layer,
    expert_store_slot_count as real_es_slot_count,
    expert_store_unprotect_read_aheads as real_es_unprotect,
    expert_store_wait_for_reads as real_es_wait_reads,
};
use crate::engine::io::io_read_rows as real_io_read_rows;
use crate::engine::kv_pages::{KvPageTable, kv_page_table_needs_sync as real_kv_needs_sync};
use crate::engine::pass::ThreadsGroup;
use crate::gpu::{
    Buf, Gpu, GpuClockKeeper, GpuCommandBuffer, GpuEvent, MetalConcurrentBackend,
    gpu_alloc as real_gpu_alloc, gpu_barrier as real_gpu_barrier, gpu_begin as real_gpu_begin,
    gpu_begin_detached as real_gpu_begin_detached, gpu_bind_buffer as real_gpu_bind_buffer,
    gpu_check_finished as real_gpu_check_finished, gpu_commit as real_gpu_commit,
    gpu_commit_residency as real_gpu_commit_residency, gpu_copy_bytes as real_gpu_copy_bytes,
    gpu_declare_read as real_gpu_declare_read, gpu_event_free as real_gpu_event_free,
    gpu_event_new as real_gpu_event_new, gpu_free as real_gpu_free,
    gpu_has_finished as real_gpu_has_finished, gpu_has_signaled as real_gpu_has_signaled,
    gpu_keep_clock_up as real_gpu_keep_clock_up, gpu_mark_to_free as real_gpu_mark_to_free,
    gpu_parallel_begin as real_gpu_parallel_begin, gpu_parallel_end as real_gpu_parallel_end,
    gpu_round_up_to_pages as real_gpu_round_up_to_pages, gpu_run_kernel as real_gpu_run_kernel,
    gpu_run_kernel_indirect as real_gpu_run_kernel_indirect,
    gpu_select_kernel as real_gpu_select_kernel, gpu_set_resident as real_gpu_set_resident,
    gpu_signal as real_gpu_signal, gpu_sync as real_gpu_sync,
    gpu_try_alloc_required as real_gpu_try_alloc_required, gpu_wait_signal as real_gpu_wait_signal,
};
use crate::memory::MemorySlot;
use crate::platform::threads::{ThreadsPriority, parallel_for};
use crate::traits::{ConcurrentCommandEncoder, ConcurrentEncoderBackend};

/// macOS `QOS_CLASS_USER_INTERACTIVE` queue identifier for GCD dispatch.
#[cfg(not(threads_pthread))]
const QOS_CLASS_USER_INTERACTIVE: isize = 33;
/// macOS `QOS_CLASS_USER_INITIATED` queue identifier for GCD dispatch.
#[cfg(not(threads_pthread))]
const QOS_CLASS_USER_INITIATED: isize = 25;
/// Unbounded GCD wait timeout (`DISPATCH_TIME_FOREVER`).
#[cfg(not(threads_pthread))]
const DISPATCH_TIME_FOREVER: u64 = u64::MAX;

use crate::base::xmalloc as real_xmalloc;

#[cfg(not(threads_pthread))]
unsafe extern "C" {
    /// Creates a new retained Grand Central Dispatch group.
    fn dispatch_group_create() -> *mut c_void;
    /// Releases a retained Grand Central Dispatch object.
    fn dispatch_release(obj: *mut c_void);
    /// Increments the outstanding count of `group`.
    fn dispatch_group_enter(group: *mut c_void);
    /// Decrements the outstanding count of `group`.
    fn dispatch_group_leave(group: *mut c_void);
    /// Waits for `group` until completion or timeout.
    fn dispatch_group_wait(group: *mut c_void, timeout: u64) -> isize;
    /// Returns a global concurrent GCD queue for the requested QoS class.
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    /// Enqueues `work(context)` asynchronously on `queue`.
    fn dispatch_async_f(
        queue: *mut c_void,
        context: *mut c_void,
        work: unsafe extern "C" fn(*mut c_void),
    );
    /// Enqueues `work(context)` on `queue` tracked by `group`.
    fn dispatch_group_async_f(
        group: *mut c_void,
        queue: *mut c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
}

#[cfg(threads_pthread)]
use crate::platform::threads::{
    threads_async as real_threads_async, threads_group_enter as real_threads_group_enter,
    threads_group_free as real_threads_group_free, threads_group_leave as real_threads_group_leave,
    threads_group_new as real_threads_group_new, threads_group_wait as real_threads_group_wait,
};

/// Raw mutable pointer wrapper shared across parallel workers touching disjoint elements.
struct SyncPtr(*mut c_void);

// SAFETY: Callers only dereference strictly disjoint element offsets from each worker index.
unsafe impl Sync for SyncPtr {}

/// Hook callback type standing in for `gpu_alloc` and `gpu_try_alloc_required`.
#[cfg(test)]
pub(super) type GpuAllocHook = unsafe fn(*mut Gpu, *mut MemorySlot, usize) -> Buf;
/// Hook callback type standing in for `gpu_free` and `gpu_mark_to_free`.
#[cfg(test)]
pub(super) type GpuFreeHook = unsafe fn(*mut Buf);
/// Hook callback type standing in for `gpu_set_resident`.
#[cfg(test)]
pub(super) type GpuSetResidentHook = unsafe fn(*const Buf, c_int);
/// Hook callback type standing in for `gpu_commit_residency`, `gpu_sync`, and `gpu_check_finished`.
#[cfg(test)]
pub(super) type GpuVoidHook = unsafe fn(*mut Gpu);
/// Hook callback type standing in for `gpu_round_up_to_pages`.
#[cfg(test)]
pub(super) type GpuRoundHook = unsafe fn(usize) -> usize;
/// Hook callback type standing in for command buffer begin calls.
#[cfg(test)]
pub(super) type GpuBeginHook = unsafe fn(*mut Gpu) -> GpuCommandBuffer;
/// Hook callback type standing in for single-command-buffer void operations.
#[cfg(test)]
pub(super) type GpuCmdHook = unsafe fn(*mut GpuCommandBuffer);
/// Hook callback type standing in for `gpu_select_kernel`.
#[cfg(test)]
pub(super) type GpuSelectKernelHook = unsafe fn(*mut GpuCommandBuffer, c_int);
/// Hook callback type standing in for `gpu_bind_buffer`.
#[cfg(test)]
pub(super) type GpuBindBufHook = unsafe fn(*mut GpuCommandBuffer, c_int, *const Buf, usize);
/// Hook callback type standing in for `gpu_copy_bytes`.
#[cfg(test)]
pub(super) type GpuCopyBytesHook = unsafe fn(*mut GpuCommandBuffer, c_int, *const c_void, usize);
/// Hook callback type standing in for `gpu_run_kernel`.
#[cfg(test)]
pub(super) type GpuRunKernelHook = unsafe fn(*mut GpuCommandBuffer, u32, u32, u32, u32, u32, u32);
/// Hook callback type standing in for `gpu_run_kernel_indirect`.
#[cfg(test)]
pub(super) type GpuRunIndirectHook =
    unsafe fn(*mut GpuCommandBuffer, *const Buf, usize, u32, u32, u32);
/// Hook callback type standing in for `gpu_declare_read`.
#[cfg(test)]
pub(super) type GpuDeclareReadHook = unsafe fn(*mut GpuCommandBuffer, *const Buf);
/// Hook callback type standing in for `gpu_signal`.
#[cfg(test)]
pub(super) type GpuSignalHook = unsafe fn(*mut GpuCommandBuffer, *mut GpuEvent) -> u64;
/// Hook callback type standing in for `gpu_wait_signal`.
#[cfg(test)]
pub(super) type GpuWaitSignalHook = unsafe fn(*mut GpuEvent, u64);
/// Hook callback type standing in for `gpu_keep_clock_up`.
#[cfg(test)]
pub(super) type GpuKeepClockHook = unsafe fn(*mut GpuClockKeeper, c_double);
/// Hook callback type standing in for `gpu_has_finished`.
#[cfg(test)]
pub(super) type GpuHasFinishedHook = unsafe fn(*mut Gpu, u64) -> c_int;
/// Hook callback type standing in for `gpu_has_signaled`.
#[cfg(test)]
pub(super) type GpuHasSignaledHook = unsafe fn(*mut GpuEvent, u64) -> c_int;
/// Hook callback type standing in for `gpu_event_new`.
#[cfg(test)]
pub(super) type GpuEventNewHook = unsafe fn(*mut Gpu) -> *mut GpuEvent;
/// Hook callback type standing in for `gpu_event_free`.
#[cfg(test)]
pub(super) type GpuEventFreeHook = unsafe fn(*mut GpuEvent);
/// Hook callback type standing in for `kv_page_table_needs_sync`.
#[cfg(test)]
pub(super) type KvNeedsSyncHook = unsafe fn(*const KvPageTable, c_int, c_int) -> c_int;
/// Hook callback type standing in for `io_read_rows`.
#[cfg(test)]
pub(super) type IoReadRowsHook = unsafe fn(c_int, u64, u32, *const i64, c_int, *mut u8);
/// Hook callback type standing in for `threads_async`.
#[cfg(test)]
pub(super) type ThreadsAsyncHook =
    unsafe fn(*mut ThreadsGroup, ThreadsPriority, *mut c_void, extern "C" fn(*mut c_void));
/// Hook callback type standing in for `xmalloc`.
#[cfg(test)]
pub(super) type XmallocHook = unsafe fn(usize) -> *mut c_void;
/// Hook callback type standing in for store void calls (`age_and_resize`, `resize_when_idle`).
#[cfg(test)]
pub(super) type EsVoidHook = unsafe fn(*mut ExpertStore);
/// Hook callback type standing in for store count queries.
#[cfg(test)]
pub(super) type EsIntHook = unsafe fn(*mut ExpertStore) -> c_int;
/// Hook callback type standing in for `expert_store_layer_is_reachable`.
#[cfg(test)]
pub(super) type EsReachableHook = unsafe fn(*mut ExpertStore, c_int, *mut u64) -> c_int;
/// Hook callback type standing in for `expert_store_active_counts`.
#[cfg(test)]
pub(super) type EsCountsHook = unsafe fn(*mut ExpertStore) -> *mut ExpertStoreCounts;
/// Hook callback type standing in for `expert_store_locate`.
#[cfg(test)]
pub(super) type EsLocateHook = unsafe fn(*mut ExpertStore, c_int, c_int) -> ExpertPlace;
/// Hook callback type standing in for `expert_store_hold`.
#[cfg(test)]
pub(super) type EsHoldHook = unsafe fn(*mut ExpertStore, c_int, *const c_int, c_int) -> c_int;
/// Hook callback type standing in for expert-list void store operations.
#[cfg(test)]
pub(super) type EsListHook = unsafe fn(*mut ExpertStore, c_int, *const c_int, c_int);
/// Hook callback type standing in for per-layer void store operations.
#[cfg(test)]
pub(super) type EsLayerHook = unsafe fn(*mut ExpertStore, c_int);
/// Hook callback type standing in for `expert_store_read_ahead`.
#[cfg(test)]
pub(super) type EsReadAheadHook = unsafe fn(*mut ExpertStore, c_int, *const c_int, c_int, c_int);
/// Hook callback type standing in for `expert_store_is_ready`.
#[cfg(test)]
pub(super) type EsIsReadyHook = unsafe fn(*mut ExpertStore, c_int, c_int) -> c_int;
/// Hook callback type standing in for `expert_store_get_buffer`.
#[cfg(test)]
pub(super) type EsGetBufHook =
    unsafe fn(*mut ExpertStore, c_int, c_int, *mut u32, *mut c_int) -> *const Buf;

/// Optional per-thread host stand-in hooks used only inside unit tests.
#[cfg(test)]
#[derive(Clone, Copy, Default)]
pub(super) struct TestHooks {
    /// Override for `gpu_alloc`.
    pub gpu_alloc: Option<GpuAllocHook>,
    /// Override for `gpu_try_alloc_required`.
    pub gpu_try_alloc_required: Option<GpuAllocHook>,
    /// Override for `gpu_free`.
    pub gpu_free: Option<GpuFreeHook>,
    /// Override for `gpu_mark_to_free`.
    pub gpu_mark_to_free: Option<GpuFreeHook>,
    /// Override for `gpu_set_resident`.
    pub gpu_set_resident: Option<GpuSetResidentHook>,
    /// Override for `gpu_commit_residency`.
    pub gpu_commit_residency: Option<GpuVoidHook>,
    /// Override for `gpu_round_up_to_pages`.
    pub gpu_round_up_to_pages: Option<GpuRoundHook>,
    /// Override for `gpu_begin`.
    pub gpu_begin: Option<GpuBeginHook>,
    /// Override for `gpu_begin_detached`.
    pub gpu_begin_detached: Option<GpuBeginHook>,
    /// Override for `gpu_begin_concurrent`.
    pub gpu_begin_concurrent: Option<GpuBeginHook>,
    /// Override for `gpu_begin_detached_concurrent`.
    pub gpu_begin_detached_concurrent: Option<GpuBeginHook>,
    /// Override for `gpu_parallel_begin`.
    pub gpu_parallel_begin: Option<GpuCmdHook>,
    /// Override for `gpu_parallel_end`.
    pub gpu_parallel_end: Option<GpuCmdHook>,
    /// Override for `gpu_commit`.
    pub gpu_commit: Option<GpuCmdHook>,
    /// Override for `gpu_select_kernel`.
    pub gpu_select_kernel: Option<GpuSelectKernelHook>,
    /// Override for `gpu_bind_buffer`.
    pub gpu_bind_buffer: Option<GpuBindBufHook>,
    /// Override for `gpu_copy_bytes`.
    pub gpu_copy_bytes: Option<GpuCopyBytesHook>,
    /// Override for `gpu_run_kernel`.
    pub gpu_run_kernel: Option<GpuRunKernelHook>,
    /// Override for `gpu_run_kernel_indirect`.
    pub gpu_run_kernel_indirect: Option<GpuRunIndirectHook>,
    /// Override for `gpu_declare_read`.
    pub gpu_declare_read: Option<GpuDeclareReadHook>,
    /// Override for `gpu_signal`.
    pub gpu_signal: Option<GpuSignalHook>,
    /// Override for `gpu_sync`.
    pub gpu_sync: Option<GpuVoidHook>,
    /// Override for `gpu_check_finished`.
    pub gpu_check_finished: Option<GpuVoidHook>,
    /// Override for `gpu_wait_signal`.
    pub gpu_wait_signal: Option<GpuWaitSignalHook>,
    /// Override for `gpu_keep_clock_up`.
    pub gpu_keep_clock_up: Option<GpuKeepClockHook>,
    /// Override for `gpu_has_finished`.
    pub gpu_has_finished: Option<GpuHasFinishedHook>,
    /// Override for `gpu_has_signaled`.
    pub gpu_has_signaled: Option<GpuHasSignaledHook>,
    /// Override for `gpu_event_new`.
    pub gpu_event_new: Option<GpuEventNewHook>,
    /// Override for `gpu_event_free`.
    pub gpu_event_free: Option<GpuEventFreeHook>,
    /// Override for `kv_page_table_needs_sync`.
    pub kv_needs_sync: Option<KvNeedsSyncHook>,
    /// Override for `io_read_rows`.
    pub io_read_rows: Option<IoReadRowsHook>,
    /// Override for `threads_async`.
    pub threads_async: Option<ThreadsAsyncHook>,
    /// Override for `xmalloc`.
    pub xmalloc: Option<XmallocHook>,
    /// Override for `expert_store_age_and_resize`.
    pub es_age_and_resize: Option<EsVoidHook>,
    /// Override for `expert_store_slot_count`.
    pub es_slot_count: Option<EsIntHook>,
    /// Override for `expert_store_mapped_count`.
    pub es_mapped_count: Option<EsIntHook>,
    /// Override for `expert_store_layer_is_reachable`.
    pub es_layer_is_reachable: Option<EsReachableHook>,
    /// Override for `expert_store_active_counts`.
    pub es_counts: Option<EsCountsHook>,
    /// Override for `expert_store_locate`.
    pub es_locate: Option<EsLocateHook>,
    /// Override for `expert_store_hold`.
    pub es_hold: Option<EsHoldHook>,
    /// Override for `expert_store_release`.
    pub es_release: Option<EsListHook>,
    /// Override for `expert_store_hold_layer`.
    pub es_hold_layer: Option<EsLayerHook>,
    /// Override for `expert_store_release_layer`.
    pub es_release_layer: Option<EsLayerHook>,
    /// Override for `expert_store_cancel_read_aheads`.
    pub es_cancel_read_aheads: Option<EsListHook>,
    /// Override for `expert_store_unprotect_read_aheads`.
    pub es_unprotect_read_aheads: Option<EsLayerHook>,
    /// Override for `expert_store_credit_near_misses`.
    pub es_credit_near_misses: Option<EsListHook>,
    /// Override for `expert_store_read_ahead`.
    pub es_read_ahead: Option<EsReadAheadHook>,
    /// Override for `expert_store_is_ready`.
    pub es_is_ready: Option<EsIsReadyHook>,
    /// Override for `expert_store_wait_for_reads`.
    pub es_wait_for_reads: Option<EsListHook>,
    /// Override for `expert_store_get_buffer`.
    pub es_get_buffer: Option<EsGetBufHook>,
    /// Override for `expert_store_count_use`.
    pub es_count_use: Option<EsListHook>,
    /// Override for `expert_store_resize_when_idle`.
    pub es_resize_when_idle: Option<EsVoidHook>,
    /// Override for `expert_store_set_prompt_layer`.
    pub es_set_prompt_layer: Option<EsLayerHook>,
}

#[cfg(test)]
thread_local! {
    /// Active per-thread test hook table pointer (`null` when calling real runtime functions).
    static ACTIVE_HOOKS: Cell<*const TestHooks> = const { Cell::new(ptr::null()) };
}

/// RAII guard restoring the previous test hook table on drop.
#[cfg(test)]
pub(super) struct HookGuard {
    /// Previously installed hook pointer restored when this guard drops.
    previous: *const TestHooks,
}

#[cfg(test)]
impl HookGuard {
    /// Installs `hooks` on the calling thread until the returned guard is dropped.
    ///
    /// # Safety
    /// `hooks` must stay alive and unmoved until the returned guard is dropped.
    pub(super) unsafe fn install(hooks: &TestHooks) -> Self {
        let previous = ACTIVE_HOOKS.with(|cell| cell.replace(ptr::from_ref(hooks)));
        Self { previous }
    }
}

#[cfg(test)]
impl Drop for HookGuard {
    fn drop(&mut self) {
        ACTIVE_HOOKS.with(|cell| cell.set(self.previous));
    }
}

/// Reads an optional test hook function pointer from the active thread-local table.
#[cfg(test)]
#[inline]
fn get_hook<F: Copy>(select: impl FnOnce(&TestHooks) -> Option<F>) -> Option<F> {
    ACTIVE_HOOKS.with(|cell| {
        let p = cell.get();
        if p.is_null() {
            None
        } else {
            // SAFETY: `HookGuard` keeps the referenced `TestHooks` alive for this scope.
            select(unsafe { &*p })
        }
    })
}

/// Allocates zeroed C-heap memory via `xmalloc` (or the active test hook).
#[inline(always)]
pub(super) unsafe fn xmalloc(n: usize) -> *mut c_void {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.xmalloc) {
        // SAFETY: Caller satisfies `xmalloc` preconditions.
        return unsafe { f(n) };
    }
    real_xmalloc(n)
}

/// Allocates zeroed C-heap memory directly via the real `xmalloc` without triggering hooks.
#[cfg(test)]
#[inline(always)]
pub(super) unsafe fn raw_xmalloc(n: usize) -> *mut c_void {
    real_xmalloc(n)
}

/// Allocates a required GPU buffer counted in `slot`.
#[inline(always)]
pub(super) unsafe fn gpu_alloc(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_alloc) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu, slot, size) };
    }
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe { real_gpu_alloc(gpu, slot, size) }
}

/// Attempts to allocate a required GPU buffer counted in `slot`.
#[inline(always)]
pub(super) unsafe fn gpu_try_alloc_required(
    gpu: *mut Gpu,
    slot: *mut MemorySlot,
    size: usize,
) -> Buf {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_try_alloc_required) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu, slot, size) };
    }
    // SAFETY: Caller supplies live `gpu` and `slot`.
    unsafe { real_gpu_try_alloc_required(gpu, slot, size) }
}

/// Immediately frees a GPU buffer descriptor and clears `*b`.
#[inline(always)]
pub(super) unsafe fn gpu_free(b: *mut Buf) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_free) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(b) };
        return;
    }
    // SAFETY: Caller supplies valid `b`.
    unsafe { real_gpu_free(b) };
}

/// Defers freeing `b` until prior GPU command buffers complete.
#[inline(always)]
pub(super) unsafe fn gpu_mark_to_free(b: *mut Buf) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_mark_to_free) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(b) };
        return;
    }
    // SAFETY: Caller supplies valid `b`.
    unsafe { real_gpu_mark_to_free(b) };
}

/// Marks `b` resident or non-resident in Metal residency sets.
#[inline(always)]
pub(super) unsafe fn gpu_set_resident(b: *const Buf, resident: c_int) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_set_resident) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(b, resident) };
        return;
    }
    // SAFETY: Caller supplies valid `b`.
    unsafe { real_gpu_set_resident(b, resident) };
}

/// Commits pending residency-set updates on `gpu`.
#[inline(always)]
pub(super) unsafe fn gpu_commit_residency(gpu: *mut Gpu) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_commit_residency) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(gpu) };
        return;
    }
    // SAFETY: Caller supplies live `gpu`.
    unsafe { real_gpu_commit_residency(gpu) };
}

/// Rounds `size` up to whole hardware page boundaries.
#[inline(always)]
pub(super) unsafe fn gpu_round_up_to_pages(size: usize) -> usize {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_round_up_to_pages) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(size) };
    }
    // SAFETY: Pure page-size rounding call.
    unsafe { real_gpu_round_up_to_pages(size) }
}

/// Begins an in-queue serial command buffer on `gpu`.
#[inline(always)]
pub(super) unsafe fn gpu_begin(gpu: *mut Gpu) -> GpuCommandBuffer {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_begin) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu) };
    }
    // SAFETY: Caller supplies live `gpu`.
    unsafe { real_gpu_begin(gpu) }
}

/// Begins a detached serial command buffer on `gpu`.
#[inline(always)]
pub(super) unsafe fn gpu_begin_detached(gpu: *mut Gpu) -> GpuCommandBuffer {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_begin_detached) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu) };
    }
    // SAFETY: Caller supplies live `gpu`.
    unsafe { real_gpu_begin_detached(gpu) }
}

/// Begins an in-queue concurrent command buffer via [`MetalConcurrentBackend`].
#[inline(always)]
pub(super) unsafe fn gpu_begin_concurrent(gpu: *mut Gpu) -> GpuCommandBuffer {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_begin_concurrent) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu) };
    }
    // SAFETY: `MetalConcurrentBackend` has no `Drop` impl, so reading its inner descriptor
    // transfers single ownership cleanly to the caller.
    unsafe {
        let mut backend = MetalConcurrentBackend::begin(gpu).into_inner();
        ptr::read(backend.raw_mut())
    }
}

/// Begins a detached concurrent command buffer via [`MetalConcurrentBackend`].
#[inline(always)]
pub(super) unsafe fn gpu_begin_detached_concurrent(gpu: *mut Gpu) -> GpuCommandBuffer {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_begin_detached_concurrent) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu) };
    }
    // SAFETY: `MetalConcurrentBackend` has no `Drop` impl, so reading its inner descriptor
    // transfers single ownership cleanly to the caller.
    unsafe {
        let mut backend = MetalConcurrentBackend::begin_detached(gpu).into_inner();
        ptr::read(backend.raw_mut())
    }
}

/// Inserts an explicit buffer barrier on concurrent command buffer `c`.
#[inline(always)]
pub(super) unsafe fn gpu_barrier(c: *mut GpuCommandBuffer) {
    // SAFETY: Caller supplies active command buffer `c`.
    unsafe { real_gpu_barrier(c) };
}

/// Opens an overlapping parallel dispatch group on `c`.
#[inline(always)]
pub(super) unsafe fn gpu_parallel_begin(c: *mut GpuCommandBuffer) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_parallel_begin) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c) };
        return;
    }
    // SAFETY: Caller supplies active command buffer `c`.
    unsafe { real_gpu_parallel_begin(c) };
}

/// Closes an overlapping parallel dispatch group on `c`.
#[inline(always)]
pub(super) unsafe fn gpu_parallel_end(c: *mut GpuCommandBuffer) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_parallel_end) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c) };
        return;
    }
    // SAFETY: Caller supplies active command buffer `c`.
    unsafe { real_gpu_parallel_end(c) };
}

/// Adapter binding a borrowed [`GpuCommandBuffer`] to [`ConcurrentEncoderBackend`].
struct BorrowedConcurrentCmd {
    /// Active command buffer receiving balanced parallel group boundaries.
    cmd: *mut GpuCommandBuffer,
}

impl ConcurrentEncoderBackend for BorrowedConcurrentCmd {
    fn barrier(&mut self) {
        // SAFETY: `self.cmd` stays live for the duration of the encoder scope.
        unsafe { gpu_barrier(self.cmd) };
    }

    fn parallel_begin(&mut self) {
        // SAFETY: `self.cmd` stays live for the duration of the encoder scope.
        unsafe { gpu_parallel_begin(self.cmd) };
    }

    fn parallel_end(&mut self) {
        // SAFETY: Paired strictly with `parallel_begin` by `ConcurrentCommandEncoder::parallel`.
        unsafe { gpu_parallel_end(self.cmd) };
    }
}

/// Runs `body` inside a balanced [`ConcurrentCommandEncoder::parallel`] scope on `c`.
#[inline(always)]
pub(super) unsafe fn parallel_group(
    c: *mut GpuCommandBuffer,
    body: impl FnOnce(*mut GpuCommandBuffer),
) {
    let mut enc = ConcurrentCommandEncoder::new(BorrowedConcurrentCmd { cmd: c });
    enc.parallel(|scope| body(scope.encoder_mut().cmd));
}

/// Conditionally runs `body` inside a balanced [`ConcurrentCommandEncoder::parallel`] scope.
#[inline(always)]
pub(super) unsafe fn parallel_group_if(
    c: *mut GpuCommandBuffer,
    enabled: bool,
    body: impl FnOnce(*mut GpuCommandBuffer),
) {
    if enabled {
        // SAFETY: Caller supplies active command buffer `c`.
        unsafe { parallel_group(c, body) };
    } else {
        body(c);
    }
}

/// Ends encoding and commits `c`.
#[inline(always)]
pub(super) unsafe fn gpu_commit(c: *mut GpuCommandBuffer) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_commit) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c) };
        return;
    }
    // SAFETY: Caller supplies active command buffer `c`.
    unsafe { real_gpu_commit(c) };
}

/// Selects compiled pipeline kernel `k` on `c`.
#[inline(always)]
pub(super) unsafe fn gpu_select_kernel(c: *mut GpuCommandBuffer, k: c_int) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_select_kernel) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c, k) };
        return;
    }
    // SAFETY: Caller supplies active command buffer `c`.
    unsafe { real_gpu_select_kernel(c, k) };
}

/// Binds buffer `b` at byte offset `off` to argument slot `idx`.
#[inline(always)]
pub(super) unsafe fn gpu_bind_buffer(
    c: *mut GpuCommandBuffer,
    idx: c_int,
    b: *const Buf,
    off: usize,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_bind_buffer) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c, idx, b, off) };
        return;
    }
    // SAFETY: Caller supplies active `c` and valid `b`.
    unsafe { real_gpu_bind_buffer(c, idx, b, off) };
}

/// Copies `n` inline parameter bytes from `p` to argument slot `idx`.
#[inline(always)]
pub(super) unsafe fn gpu_copy_bytes(
    c: *mut GpuCommandBuffer,
    idx: c_int,
    p: *const c_void,
    n: usize,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_copy_bytes) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c, idx, p, n) };
        return;
    }
    // SAFETY: Caller supplies active `c` and `n` readable bytes at `p`.
    unsafe { real_gpu_copy_bytes(c, idx, p, n) };
}

/// Dispatches a compute threadgroup grid on `c`.
#[inline(always)]
pub(super) unsafe fn gpu_run_kernel(c: *mut GpuCommandBuffer, groups: [u32; 3], threads: [u32; 3]) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_run_kernel) {
        // SAFETY: Forwarded to active test hook.
        unsafe {
            f(
                c, groups[0], groups[1], groups[2], threads[0], threads[1], threads[2],
            );
        }
        return;
    }
    // SAFETY: Caller supplies active command buffer `c`.
    unsafe {
        real_gpu_run_kernel(
            c, groups[0], groups[1], groups[2], threads[0], threads[1], threads[2],
        );
    }
}

/// Dispatches an indirect compute grid from `indirect` at byte offset `off`.
#[inline(always)]
pub(super) unsafe fn gpu_run_kernel_indirect(
    c: *mut GpuCommandBuffer,
    indirect: *const Buf,
    off: usize,
    threads: [u32; 3],
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_run_kernel_indirect) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c, indirect, off, threads[0], threads[1], threads[2]) };
        return;
    }
    // SAFETY: Caller supplies active `c` and valid `indirect`.
    unsafe { real_gpu_run_kernel_indirect(c, indirect, off, threads[0], threads[1], threads[2]) };
}

/// Declares device-address read usage of `b` on `c`.
#[inline(always)]
pub(super) unsafe fn gpu_declare_read(c: *mut GpuCommandBuffer, b: *const Buf) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_declare_read) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(c, b) };
        return;
    }
    // SAFETY: Caller supplies active `c` and valid `b`.
    unsafe { real_gpu_declare_read(c, b) };
}

/// Encodes a shared-event signal increment on `c` and returns the signaled value.
#[inline(always)]
pub(super) unsafe fn gpu_signal(c: *mut GpuCommandBuffer, event: *mut GpuEvent) -> u64 {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_signal) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(c, event) };
    }
    // SAFETY: Caller supplies active `c` and live `event`.
    unsafe { real_gpu_signal(c, event) }
}

/// Waits for all committed command buffers on `gpu`.
#[inline(always)]
pub(super) unsafe fn gpu_sync(gpu: *mut Gpu) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_sync) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(gpu) };
        return;
    }
    // SAFETY: Caller supplies live `gpu`.
    unsafe { real_gpu_sync(gpu) };
}

/// Reclaims finished command buffers and eligible deferred buffers on `gpu`.
#[inline(always)]
pub(super) unsafe fn gpu_check_finished(gpu: *mut Gpu) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_check_finished) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(gpu) };
        return;
    }
    // SAFETY: Caller supplies live `gpu`.
    unsafe { real_gpu_check_finished(gpu) };
}

/// Blocks until `event` signals `value`.
#[inline(always)]
pub(super) unsafe fn gpu_wait_signal(event: *mut GpuEvent, value: u64) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_wait_signal) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(event, value) };
        return;
    }
    // SAFETY: Caller supplies live `event`.
    unsafe { real_gpu_wait_signal(event, value) };
}

/// Keeps the GPU clock active for `seconds` while waiting for expert reads.
#[inline(always)]
pub(super) unsafe fn gpu_keep_clock_up(keeper: *mut GpuClockKeeper, seconds: c_double) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_keep_clock_up) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(keeper, seconds) };
        return;
    }
    // SAFETY: Caller supplies live `keeper`.
    unsafe { real_gpu_keep_clock_up(keeper, seconds) };
}

/// Polls whether command buffer `number` has completed on `gpu`.
#[inline(always)]
pub(super) unsafe fn gpu_has_finished(gpu: *mut Gpu, number: u64) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_has_finished) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu, number) };
    }
    // SAFETY: Caller supplies live `gpu`.
    unsafe { real_gpu_has_finished(gpu, number) }
}

/// Polls whether shared event `event` has reached `value`.
#[inline(always)]
pub(super) unsafe fn gpu_has_signaled(event: *mut GpuEvent, value: u64) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_has_signaled) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(event, value) };
    }
    // SAFETY: Caller supplies live `event`.
    unsafe { real_gpu_has_signaled(event, value) }
}

/// Allocates a new GPU shared event on `gpu`.
#[inline(always)]
pub(super) unsafe fn gpu_event_new(gpu: *mut Gpu) -> *mut GpuEvent {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_event_new) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(gpu) };
    }
    // SAFETY: Caller supplies live `gpu`.
    unsafe { real_gpu_event_new(gpu) }
}

/// Frees a GPU shared event.
#[inline(always)]
pub(super) unsafe fn gpu_event_free(event: *mut GpuEvent) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.gpu_event_free) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(event) };
        return;
    }
    // SAFETY: Caller supplies live or null `event`.
    unsafe { real_gpu_event_free(event) };
}

/// Returns non-zero when `[pos, pos + count)` needs allocation or copy-on-write sync.
#[inline(always)]
pub(super) unsafe fn kv_page_table_needs_sync(
    t: *const KvPageTable,
    pos: c_int,
    count: c_int,
) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.kv_needs_sync) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(t, pos, count) };
    }
    // SAFETY: Caller supplies live `t`.
    unsafe { real_kv_needs_sync(t, pos, count) }
}

/// Reads `n` fixed-size rows from `fd` at `base` into `dst`.
#[inline(always)]
pub(super) unsafe fn io_read_rows(
    fd: c_int,
    base: u64,
    rowbytes: u32,
    rows: *const i64,
    n: c_int,
    dst: *mut u8,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.io_read_rows) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(fd, base, rowbytes, rows, n, dst) };
        return;
    }
    // SAFETY: Caller supplies valid row indices and destination slice.
    unsafe { real_io_read_rows(fd, base, rowbytes, rows, n, dst) };
}

/// Allocates a new background task group using the active threading backend.
#[inline(always)]
pub(super) unsafe fn threads_group_new() -> *mut ThreadsGroup {
    #[cfg(not(threads_pthread))]
    // SAFETY: `ThreadsGroup` represents `dispatch_group_t` under the GCD backend.
    {
        unsafe { dispatch_group_create().cast::<ThreadsGroup>() }
    }
    #[cfg(threads_pthread)]
    {
        real_threads_group_new()
    }
}

/// Releases a background task group created by [`threads_group_new`].
#[inline(always)]
pub(super) unsafe fn threads_group_free(group: *mut ThreadsGroup) {
    #[cfg(not(threads_pthread))]
    // SAFETY: `group` is a retained `dispatch_group_t`.
    unsafe {
        dispatch_release(group.cast::<c_void>());
    }
    #[cfg(threads_pthread)]
    // SAFETY: `group` was returned by `threads_group_new`.
    unsafe {
        real_threads_group_free(group);
    }
}

/// Increments the outstanding task count of `group`.
#[inline(always)]
pub(super) unsafe fn threads_group_enter(group: *mut ThreadsGroup) {
    #[cfg(not(threads_pthread))]
    // SAFETY: `group` is a live `dispatch_group_t`.
    unsafe {
        dispatch_group_enter(group.cast::<c_void>());
    }
    #[cfg(threads_pthread)]
    // SAFETY: `group` is a live pthread group.
    unsafe {
        real_threads_group_enter(group);
    }
}

/// Decrements the outstanding task count of `group`.
#[inline(always)]
pub(super) unsafe fn threads_group_leave(group: *mut ThreadsGroup) {
    #[cfg(not(threads_pthread))]
    // SAFETY: Caller balances each `leave` with a prior `enter`.
    unsafe {
        dispatch_group_leave(group.cast::<c_void>());
    }
    #[cfg(threads_pthread)]
    // SAFETY: Caller balances each `leave` with a prior `enter`.
    unsafe {
        real_threads_group_leave(group);
    }
}

/// Blocks until `group`'s outstanding task count reaches zero.
#[inline(always)]
pub(super) unsafe fn threads_group_wait(group: *mut ThreadsGroup) {
    #[cfg(not(threads_pthread))]
    // SAFETY: `group` is a live `dispatch_group_t`.
    unsafe {
        let _ = dispatch_group_wait(group.cast::<c_void>(), DISPATCH_TIME_FOREVER);
    }
    #[cfg(threads_pthread)]
    // SAFETY: `group` is a live pthread group.
    unsafe {
        real_threads_group_wait(group);
    }
}

/// Submits `func(ctx)` asynchronously at `priority`, optionally tracked by `group`.
#[inline(always)]
pub(super) unsafe fn threads_async(
    group: *mut ThreadsGroup,
    priority: ThreadsPriority,
    ctx: *mut c_void,
    func: extern "C" fn(*mut c_void),
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.threads_async) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(group, priority, ctx, func) };
        return;
    }
    #[cfg(not(threads_pthread))]
    // SAFETY: Caller guarantees `ctx` outlives `func`'s completion.
    unsafe {
        let qos = match priority {
            ThreadsPriority::Interactive => QOS_CLASS_USER_INTERACTIVE,
            ThreadsPriority::Initiated => QOS_CLASS_USER_INITIATED,
        };
        let queue = dispatch_get_global_queue(qos, 0);
        if group.is_null() {
            dispatch_async_f(queue, ctx, func);
        } else {
            dispatch_group_async_f(group.cast::<c_void>(), queue, ctx, func);
        }
    }
    #[cfg(threads_pthread)]
    // SAFETY: Caller guarantees `ctx` outlives `func`'s completion.
    unsafe {
        real_threads_async(group, priority, ctx, func);
    }
}

/// Executes `func(ctx, i)` for `0..count` across worker threads and waits for completion.
#[inline(always)]
pub(super) unsafe fn threads_apply(
    count: usize,
    priority: ThreadsPriority,
    ctx: *mut c_void,
    func: unsafe fn(*mut c_void, usize),
) {
    let shared = SyncPtr(ctx);
    parallel_for(count, priority, |i| {
        let holder = &shared;
        // SAFETY: Caller guarantees `func(ctx, i)` is safe across disjoint indices `i`.
        unsafe { func(holder.0, i) };
    });
}

/// Advances expert scores and resizes ceilings between tokens.
#[inline(always)]
pub(super) unsafe fn expert_store_age_and_resize(st: *mut ExpertStore) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_age_and_resize) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st) };
        return;
    }
    // SAFETY: Caller supplies live `st`.
    unsafe { real_es_age(st) };
}

/// Returns allocated scored expert slot count in `st`.
#[inline(always)]
pub(super) unsafe fn expert_store_slot_count(st: *mut ExpertStore) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_slot_count) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st) };
    }
    // SAFETY: Caller supplies live `st`.
    unsafe { real_es_slot_count(st) }
}

/// Returns mapped GPU-resident scored slot count in `st`.
#[inline(always)]
pub(super) unsafe fn expert_store_mapped_count(st: *mut ExpertStore) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_mapped_count) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st) };
    }
    // SAFETY: Caller supplies live `st`.
    unsafe { real_es_mapped_count(st) }
}

/// Returns `1` if every expert of `layer` is resident, mapped, and committed.
#[inline(always)]
pub(super) unsafe fn expert_store_layer_is_reachable(
    st: *mut ExpertStore,
    layer: c_int,
    generation: *mut u64,
) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_layer_is_reachable) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st, layer, generation) };
    }
    // SAFETY: Caller supplies live `st` and writable `generation`.
    unsafe { real_es_layer_reachable(st, layer, generation) }
}

/// Returns a mutable pointer to `st`'s cumulative counters.
#[inline(always)]
pub(super) unsafe fn expert_store_counts(st: *mut ExpertStore) -> *mut ExpertStoreCounts {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_counts) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st) };
    }
    // SAFETY: Caller supplies live `st`.
    unsafe { real_es_counts(st) }
}

/// Returns the current storage location of `(layer, expert)`.
#[inline(always)]
pub(super) unsafe fn expert_store_locate(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
) -> ExpertPlace {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_locate) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st, layer, expert) };
    }
    // SAFETY: Caller supplies live `st` and valid indices.
    unsafe { real_es_locate(st, layer, expert) }
}

/// Returns the remaining fraction of reads held by this layer.
///
/// # Safety
/// All the requested experts are held in the live cache.
pub(super) unsafe fn pending_work(st: *const ExpertStore, layer: c_int, ids: &[c_int]) -> f64 {
    #[cfg(test)]
    if get_hook(|h| h.es_locate).is_some() {
        return 0.0;
    }
    // SAFETY: This pass holds each selected slot.
    unsafe { crate::engine::expert_store::pending_work(st, layer, ids) }
}

/// Returns the observed fraction of a useful forecast served by selection time.
///
/// # Safety
/// The engine thread owns the store throughout the call.
pub(super) unsafe fn transfer_benefit(st: *const ExpertStore) -> f32 {
    #[cfg(test)]
    if get_hook(|h| h.es_locate).is_some() {
        return 1.0;
    }
    // SAFETY: The engine still owns the live store.
    unsafe { crate::engine::expert_store::transfer_benefit(st) }
}

/// Temporarily credits an expert predicted for an upcoming layer.
///
/// # Safety
/// The caller supplies a live store and a valid routed expert.
#[inline(always)]
pub(super) unsafe fn favor_predicted(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
    chance: f32,
) {
    #[cfg(test)]
    if get_hook(|h| h.es_locate).is_some() {
        return;
    }
    // SAFETY: The engine still owns this store and layer.
    unsafe { crate::engine::expert_store::favor_predicted(st, layer, expert, chance) };
}

/// Starts reads and places eviction holds on `experts[..n]` in `layer`.
#[inline(always)]
pub(super) unsafe fn expert_store_hold(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_hold) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st, layer, experts, n) };
    }
    // SAFETY: Caller supplies live `st` and valid expert list.
    unsafe { real_es_hold(st, layer, experts, n) }
}

/// Releases eviction holds from `experts[..n]` in `layer`.
#[inline(always)]
pub(super) unsafe fn expert_store_release(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_release) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer, experts, n) };
        return;
    }
    // SAFETY: Caller supplies live `st` and held expert list.
    unsafe { real_es_release(st, layer, experts, n) };
}

/// Adds one whole-layer hold on `layer`.
#[inline(always)]
pub(super) unsafe fn expert_store_hold_layer(st: *mut ExpertStore, layer: c_int) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_hold_layer) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer) };
        return;
    }
    // SAFETY: Caller supplies live `st` and valid `layer`.
    unsafe { real_es_hold_layer(st, layer) };
}

/// Releases one whole-layer hold on `layer`.
#[inline(always)]
pub(super) unsafe fn expert_store_release_layer(st: *mut ExpertStore, layer: c_int) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_release_layer) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer) };
        return;
    }
    // SAFETY: Caller supplies live `st` and held `layer`.
    unsafe { real_es_release_layer(st, layer) };
}

/// Cancels unstarted read-aheads for `layer`, sparing `keep[..n]`.
#[inline(always)]
pub(super) unsafe fn expert_store_cancel_read_aheads(
    st: *mut ExpertStore,
    layer: c_int,
    keep: *const c_int,
    n: c_int,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_cancel_read_aheads) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer, keep, n) };
        return;
    }
    // SAFETY: Caller supplies live `st` and valid `keep`.
    unsafe { real_es_cancel(st, layer, keep, n) };
}

/// Stops unnecessary transfers after routing has selected the final experts.
///
/// # Safety
/// The engine thread holds the selected experts in this active layer.
#[inline(always)]
pub(super) unsafe fn retire_unselected(st: *mut ExpertStore, layer: c_int, selected: &[c_int]) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_cancel_read_aheads) {
        // SAFETY: No reader is active in the mock store.
        unsafe { f(st, layer, selected.as_ptr(), selected.len() as c_int) };
        return;
    }
    // SAFETY: The engine still holds every selected slot.
    unsafe { crate::engine::expert_store::retire_unselected(st, layer, selected) };
}

/// Clears read-ahead protection on the active pass's slots for `layer`.
#[inline(always)]
pub(super) unsafe fn expert_store_unprotect_read_aheads(st: *mut ExpertStore, layer: c_int) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_unprotect_read_aheads) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer) };
        return;
    }
    // SAFETY: Caller supplies live `st` and valid `layer`.
    unsafe { real_es_unprotect(st, layer) };
}

/// Credits predicted usage until the next pass refreshes slot scores.
///
/// # Safety
/// The engine owns the active scored store.
pub(super) unsafe fn credit_neighbors(st: *mut ExpertStore, credit: &[u16], layer: Option<c_int>) {
    #[cfg(test)]
    if get_hook(|h| h.es_locate).is_some() {
        return;
    }
    // SAFETY: This is the current engine's live scored store.
    unsafe { crate::engine::expert_store::credit_neighbors(st, credit, layer) }
}

/// Records near misses and the best rank for each selected expert in a decode layer.
///
/// # Safety
/// The caller holds the selected slots in this scored layer of a live store.
#[inline(always)]
pub(super) unsafe fn finish_decode_layer(
    st: *mut ExpertStore,
    layer: c_int,
    near: &[c_int],
    votes: &[u8],
    counts: &ExpertStoreCounts,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_credit_near_misses) {
        // SAFETY: The test hook receives the same near misses as a live store.
        unsafe { f(st, layer, near.as_ptr(), near.len() as c_int) };
        return;
    }
    // SAFETY: The engine thread owns this layer and both slices are live for the call.
    unsafe {
        real_es_credit_near(st, layer, near.as_ptr(), near.len() as c_int);
        crate::engine::expert_store::score_completed_layer(st, layer, votes, counts);
    }
}

/// Queues predicted read-aheads for `experts[..n]` in `layer` up to `inflight`.
#[inline(always)]
pub(super) unsafe fn expert_store_read_ahead(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
    inflight: c_int,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_read_ahead) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer, experts, n, inflight) };
        return;
    }
    // SAFETY: Caller supplies live `st` and valid expert list.
    unsafe { real_es_read_ahead(st, layer, experts, n, inflight) };
}

/// Returns `1` when `(layer, expert)` has a completed resident slot.
#[inline(always)]
pub(super) unsafe fn expert_store_is_ready(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
) -> c_int {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_is_ready) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st, layer, expert) };
    }
    // SAFETY: Caller supplies live `st` and valid indices.
    unsafe { real_es_is_ready(st, layer, expert) }
}

/// Waits for `experts[..n]` in `layer` to finish reading.
#[inline(always)]
pub(super) unsafe fn expert_store_wait_for_reads(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_wait_for_reads) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer, experts, n) };
        return;
    }
    // SAFETY: Caller supplies live `st` and held expert list.
    unsafe { real_es_wait_reads(st, layer, experts, n) };
}

/// Returns the mapped buffer descriptor for `(layer, expert)` and writes span offsets and fresh flag.
#[inline(always)]
pub(super) unsafe fn expert_store_get_buffer(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
    at: *mut u32,
    fresh: *mut c_int,
) -> *const Buf {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_get_buffer) {
        // SAFETY: Forwarded to active test hook.
        return unsafe { f(st, layer, expert, at, fresh) };
    }
    // SAFETY: Caller supplies live `st`, valid indices, and writable outputs.
    unsafe { real_es_get_buffer(st, layer, expert, at, fresh) }
}

/// Counts resident experts `experts[..n]` as used without starting disk reads.
#[inline(always)]
pub(super) unsafe fn expert_store_count_use(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_count_use) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer, experts, n) };
        return;
    }
    // SAFETY: Caller supplies live `st` and valid expert list.
    unsafe { real_es_count_use(st, layer, experts, n) };
}

/// Re-evaluates expert cache slot capacity while idle.
#[inline(always)]
pub(super) unsafe fn expert_store_resize_when_idle(st: *mut ExpertStore) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_resize_when_idle) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st) };
        return;
    }
    // SAFETY: Caller supplies live `st`.
    unsafe { real_es_resize_idle(st) };
}

/// Sets the active prompt layer on `st`, or `-1` while decoding.
#[inline(always)]
pub(super) unsafe fn expert_store_set_prompt_layer(st: *mut ExpertStore, layer: c_int) {
    #[cfg(test)]
    if let Some(f) = get_hook(|h| h.es_set_prompt_layer) {
        // SAFETY: Forwarded to active test hook.
        unsafe { f(st, layer) };
        return;
    }
    // SAFETY: Caller supplies live `st`.
    unsafe { real_es_set_prompt_layer(st, layer) };
}
