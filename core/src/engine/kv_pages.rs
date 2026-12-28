//! Paged KV cache with reference-counted copy-on-write prefix sharing.
//!
//! Each page stores a power-of-two number of token positions across a fixed
//! sequence of uniform slices or one opaque packed region. Forking a table
//! shares complete prefix pages by incrementing reference counts and copies
//! only the occupied prefix of a partial trailing boundary page. Writing to a
//! shared page duplicates it privately before mutation.

use core::ffi::{c_int, c_void};
use core::mem::size_of;
use core::ptr;

use crate::base::die_msg;
use crate::gpu::{
    Buf, Gpu, gpu_commit_residency, gpu_mark_to_free, gpu_round_up_to_pages, gpu_set_resident,
    gpu_try_alloc_required,
};
use crate::memory::MemorySlot;

use super::state_growth::StateGrowthPolicy;
use crate::base::xmalloc;

/// Backend hook allocating a buffer of `bytes`, returning an empty `Buf` on refusal.
pub type KvPageAllocFn = unsafe extern "C" fn(*mut c_void, *mut MemorySlot, usize) -> Buf;
/// Backend hook releasing a buffer once device work referencing it finishes.
pub type KvPageReleaseFn = unsafe extern "C" fn(*mut c_void, *mut Buf);
/// Backend hook committing pending residency updates after a batch of changes.
pub type KvPageCommitFn = unsafe extern "C" fn(*mut c_void);
/// Backend hook rounding a byte length up to allocation granularity.
pub type KvPageRoundBytesFn = unsafe extern "C" fn(usize) -> usize;

/// Allocation backend for KV page buffers and device page-address tables.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KvPageBackend {
    /// Opaque backend context, such as a GPU handle.
    pub ctx: *mut c_void,
    /// Memory slot counting allocated page and address-table buffers.
    pub slot: *mut MemorySlot,
    /// Allocates a buffer of the requested size, returning an empty buffer on refusal.
    pub alloc: Option<KvPageAllocFn>,
    /// Releases a buffer once in-flight device work completes.
    pub release: Option<KvPageReleaseFn>,
    /// Optional callback committing residency updates after allocation or release batches.
    pub commit: Option<KvPageCommitFn>,
    /// Optional callback rounding a byte size up to backend allocation granularity.
    pub round_bytes: Option<KvPageRoundBytesFn>,
}

impl Default for KvPageBackend {
    fn default() -> Self {
        Self {
            ctx: ptr::null_mut(),
            slot: ptr::null_mut(),
            alloc: None,
            release: None,
            commit: None,
            round_bytes: None,
        }
    }
}

/// Geometry and growth policy for a paged KV cache.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct KvPageLayout {
    /// Power-of-two token positions stored in each page.
    pub page_tokens: c_int,
    /// Base-2 logarithm of `page_tokens` for shift indexing.
    pub page_shift: u32,
    /// Byte size of one uniform slice inside a page, or `0` for packed heterogeneous pages.
    pub slice_bytes: usize,
    /// Number of sequential slices inside each page (`1` when packed).
    pub slice_count: c_int,
    /// Total byte size of one page buffer.
    pub page_bytes: usize,
    /// Growth policy for the page-address table array, measured in pages.
    pub table_growth: StateGrowthPolicy,
}

impl KvPageLayout {
    /// Builds a uniform-slice page layout, terminating the process on invalid geometry.
    pub fn uniform(
        page_tokens: c_int,
        slice_bytes: usize,
        slice_count: c_int,
        table_growth: StateGrowthPolicy,
    ) -> Self {
        if page_tokens <= 0 || !(page_tokens as u32).is_power_of_two() {
            die_msg(&format!(
                "KV page_tokens {page_tokens} must be a positive power of two"
            ));
        }
        if slice_bytes == 0 || slice_count <= 0 {
            die_msg(&format!(
                "invalid KV page slice geometry ({slice_bytes} bytes x {slice_count} slices)"
            ));
        }
        Self {
            page_tokens,
            page_shift: (page_tokens as u32).trailing_zeros(),
            slice_bytes,
            slice_count,
            page_bytes: slice_bytes * slice_count as usize,
            table_growth,
        }
    }

    /// Builds a packed heterogeneous page layout, terminating the process on invalid geometry.
    pub fn packed(page_tokens: c_int, page_bytes: usize, table_growth: StateGrowthPolicy) -> Self {
        if page_tokens <= 0 || !(page_tokens as u32).is_power_of_two() {
            die_msg(&format!(
                "KV page_tokens {page_tokens} must be a positive power of two"
            ));
        }
        if page_bytes == 0 {
            die_msg(&format!("invalid packed KV page size {page_bytes}"));
        }
        Self {
            page_tokens,
            page_shift: (page_tokens as u32).trailing_zeros(),
            slice_bytes: 0,
            slice_count: 1,
            page_bytes,
            table_growth,
        }
    }

    /// Returns the number of pages needed to cover `positions` tokens.
    pub const fn pages_for_positions(&self, positions: c_int) -> c_int {
        if positions <= 0 {
            return 0;
        }
        (positions as u32).div_ceil(self.page_tokens as u32) as c_int
    }

    /// Returns the next table capacity covering `need_pages`, terminating if `max_cap` is exceeded.
    fn grown_table_cap(&self, current_cap: c_int, need_pages: c_int) -> c_int {
        if need_pages <= current_cap {
            return current_cap;
        }
        self.table_growth
            .next_capacity(current_cap, need_pages)
            .unwrap_or_else(|| {
                die_msg(&format!(
                    "KV page table need {need_pages} exceeds max {}",
                    self.table_growth.max_cap
                ))
            })
    }
}

/// One reference-counted fixed-size page shared across tables via copy-on-write.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvPage {
    /// Backing buffer storing all slices for one page of token positions.
    pub buf: Buf,
    /// Number of page tables currently referencing this page.
    pub refs: u32,
}

/// Per-state table mapping logical page indices to shared `KvPage` buffers.
#[repr(C)]
pub struct KvPageTable {
    /// Allocation backend for page buffers and the device address table.
    pub backend: KvPageBackend,
    /// Page geometry and address-table growth policy.
    pub layout: KvPageLayout,
    /// Array of `cap_pages` page pointers; indices `0..npages` are populated.
    pub pages: *mut *mut KvPage,
    /// Host pointer array mirroring `pages[p].buf.ptr` for state file I/O.
    pub host_ptrs: *mut *mut c_void,
    /// Device buffer holding `cap_pages` 64-bit addresses (`buf.address + buf.off`).
    pub gpu_addrs: Buf,
    /// Active number of populated pages.
    pub npages: c_int,
    /// Allocated capacity of `pages`, `host_ptrs`, and `gpu_addrs`.
    pub cap_pages: c_int,
}

impl Default for KvPageTable {
    fn default() -> Self {
        Self {
            backend: KvPageBackend::default(),
            layout: KvPageLayout::default(),
            pages: ptr::null_mut(),
            host_ptrs: ptr::null_mut(),
            gpu_addrs: Buf::default(),
            npages: 0,
            cap_pages: 0,
        }
    }
}

/// Allocates a resident Metal GPU buffer in `slot`, returning an empty buffer on refusal.
unsafe extern "C" fn gpu_backend_alloc(
    ctx: *mut c_void,
    slot: *mut MemorySlot,
    bytes: usize,
) -> Buf {
    // SAFETY: `ctx` is a live `Gpu` handle provided when constructing the GPU backend.
    unsafe {
        let buf = gpu_try_alloc_required(ctx.cast::<Gpu>(), slot, bytes);
        if !buf.obj.is_null() {
            gpu_set_resident(&raw const buf, 1);
        }
        buf
    }
}

/// Marks a Metal GPU buffer for deferred release after in-flight command buffers finish.
unsafe extern "C" fn gpu_backend_release(_ctx: *mut c_void, buf: *mut Buf) {
    // SAFETY: Caller supplies a valid writable `Buf`.
    unsafe {
        if !(*buf).obj.is_null() {
            gpu_mark_to_free(buf);
        }
    }
}

/// Commits pending residency-set updates on the Metal GPU.
unsafe extern "C" fn gpu_backend_commit(ctx: *mut c_void) {
    // SAFETY: `ctx` is a live `Gpu` handle.
    unsafe { gpu_commit_residency(ctx.cast::<Gpu>()) };
}

/// Rounds a GPU buffer byte length up to hardware page granularity.
unsafe extern "C" fn gpu_backend_round_bytes(bytes: usize) -> usize {
    // SAFETY: Pure rounding query into the GPU shim.
    unsafe { gpu_round_up_to_pages(bytes) }
}

/// Rounds `bytes` using `backend.round_bytes` when provided and `bytes > 0`.
unsafe fn round_backend_bytes(backend: *const KvPageBackend, bytes: usize) -> usize {
    if bytes == 0 || backend.is_null() {
        return bytes;
    }
    // SAFETY: `backend` is non-null and valid for shared reads.
    unsafe {
        match (*backend).round_bytes {
            Some(round_fn) => round_fn(bytes),
            None => bytes,
        }
    }
}

/// Invokes the backend commit callback when installed.
unsafe fn commit_backend(backend: &KvPageBackend) {
    if let Some(commit_fn) = backend.commit {
        // SAFETY: Caller holds a valid `KvPageBackend` with no conflicting `&mut` table borrow.
        unsafe { commit_fn(backend.ctx) };
    }
}

/// Allocates a new private `KvPage` with `refs == 1`, or returns null on refusal.
unsafe fn page_alloc(backend: &KvPageBackend, layout: &KvPageLayout) -> *mut KvPage {
    let Some(alloc_fn) = backend.alloc else {
        return ptr::null_mut();
    };
    // SAFETY: Backend allocator returns a valid buffer or one with a null `ptr`.
    unsafe {
        let buf = alloc_fn(backend.ctx, backend.slot, layout.page_bytes);
        if buf.ptr.is_null() {
            return ptr::null_mut();
        }
        let page = xmalloc(size_of::<KvPage>()).cast::<KvPage>();
        ptr::write(page, KvPage { buf, refs: 1 });
        page
    }
}

/// Decrements `page.refs` and releases its backing buffer and record when it reaches zero.
unsafe fn page_unref(backend: &KvPageBackend, page: *mut KvPage) {
    if page.is_null() {
        return;
    }
    // SAFETY: `page` points to a live `KvPage` allocated with `xmalloc`.
    unsafe {
        if (*page).refs == 0 {
            die_msg("KV page reference count underflow");
        }
        (*page).refs -= 1;
        if (*page).refs == 0 {
            if let Some(release_fn) = backend.release {
                release_fn(backend.ctx, &raw mut (*page).buf);
            }
            libc::free(page.cast::<c_void>());
        }
    }
}

/// Ensures host pointer arrays and `gpu_addrs` hold at least `need_pages` entries.
///
/// Uses raw `*mut KvPageTable` so no `&mut` reference is held across backend callbacks.
unsafe fn table_reserve(t: *mut KvPageTable, need_pages: c_int) -> bool {
    // SAFETY: Caller passes a live `KvPageTable` pointer.
    unsafe {
        let cap_pages = (*t).cap_pages;
        if need_pages <= cap_pages {
            return true;
        }
        let layout = (*t).layout;
        let backend = (*t).backend;
        let next_cap = layout.grown_table_cap(cap_pages, need_pages);
        let Some(alloc_fn) = backend.alloc else {
            return false;
        };
        let addr_bytes = (next_cap as usize) * size_of::<u64>();
        let new_addrs = alloc_fn(backend.ctx, backend.slot, addr_bytes);
        if new_addrs.ptr.is_null() {
            return false;
        }
        let npages = (*t).npages;
        if npages > 0 && !(*t).gpu_addrs.ptr.is_null() {
            ptr::copy_nonoverlapping(
                (*t).gpu_addrs.ptr,
                new_addrs.ptr,
                (npages as usize) * size_of::<u64>(),
            );
        }
        if !(*t).gpu_addrs.ptr.is_null()
            && let Some(release_fn) = backend.release
        {
            release_fn(backend.ctx, &raw mut (*t).gpu_addrs);
        }
        (*t).gpu_addrs = new_addrs;

        let new_pages = libc::realloc(
            (*t).pages.cast::<c_void>(),
            (next_cap as usize) * size_of::<*mut KvPage>(),
        )
        .cast::<*mut KvPage>();
        let new_host = libc::realloc(
            (*t).host_ptrs.cast::<c_void>(),
            (next_cap as usize) * size_of::<*mut c_void>(),
        )
        .cast::<*mut c_void>();
        if new_pages.is_null() || new_host.is_null() {
            die_msg("out of memory growing KV page table");
        }
        (*t).pages = new_pages;
        (*t).host_ptrs = new_host;
        (*t).cap_pages = next_cap;
        true
    }
}

/// Installs `page` into logical slot `idx` of `t`, mirroring its host pointer and device address.
unsafe fn table_set_slot(t: *mut KvPageTable, idx: c_int, page: *mut KvPage) {
    let pos = idx as usize;
    // SAFETY: Caller guarantees `0 <= idx < (*t).cap_pages` and `page` is live.
    unsafe {
        *(*t).pages.add(pos) = page;
        *(*t).host_ptrs.add(pos) = (*page).buf.ptr.cast::<c_void>();
        let dev_addr = (*page).buf.address.wrapping_add(u64::from((*page).buf.off));
        ptr::write_unaligned((*t).gpu_addrs.ptr.cast::<u64>().add(pos), dev_addr);
    }
}

/// Returns a Metal GPU page backend counting allocations in `slot`.
pub extern "C" fn kv_page_backend_gpu(gpu: *mut Gpu, slot: *mut MemorySlot) -> KvPageBackend {
    KvPageBackend {
        ctx: gpu.cast::<c_void>(),
        slot,
        alloc: Some(gpu_backend_alloc),
        release: Some(gpu_backend_release),
        commit: Some(gpu_backend_commit),
        round_bytes: Some(gpu_backend_round_bytes),
    }
}

/// Initializes a page layout with `slice_count` uniform slices of `slice_bytes` bytes each.
pub extern "C" fn kv_page_layout_init(
    page_tokens: c_int,
    slice_bytes: usize,
    slice_count: c_int,
    table_growth: StateGrowthPolicy,
) -> KvPageLayout {
    KvPageLayout::uniform(page_tokens, slice_bytes, slice_count, table_growth)
}

/// Initializes a packed page layout covering `page_tokens` positions in `page_bytes` bytes.
pub extern "C" fn kv_page_layout_init_packed(
    page_tokens: c_int,
    page_bytes: usize,
    table_growth: StateGrowthPolicy,
) -> KvPageLayout {
    KvPageLayout::packed(page_tokens, page_bytes, table_growth)
}

/// Initializes an empty page table at `t` with `backend` and `layout`.
///
/// # Safety
/// `t` must be non-null, aligned, and writable (it may be uninitialized). `layout` must point to
/// a live `KvPageLayout`.
pub unsafe extern "C" fn kv_page_table_init(
    t: *mut KvPageTable,
    backend: KvPageBackend,
    layout: *const KvPageLayout,
) {
    // SAFETY: Writes every field directly without reading uninitialized memory in `*t`.
    unsafe {
        ptr::write(
            t,
            KvPageTable {
                backend,
                layout: *layout,
                ..KvPageTable::default()
            },
        );
    }
}

/// Releases all page references and table buffers owned by `t`.
///
/// # Safety
/// `t` must be null or point to an initialized `KvPageTable`.
pub unsafe extern "C" fn kv_page_table_free(t: *mut KvPageTable) {
    if t.is_null() {
        return;
    }
    // SAFETY: Operates through raw `*mut KvPageTable` across backend release and commit hooks.
    unsafe {
        let backend = (*t).backend;
        let npages = (*t).npages;
        let mut released_any = false;
        for p in 0..npages {
            let page = *(*t).pages.add(p as usize);
            if !page.is_null() && (*page).refs == 1 {
                released_any = true;
            }
            page_unref(&backend, page);
        }
        if !(*t).gpu_addrs.ptr.is_null() {
            if let Some(release_fn) = backend.release {
                release_fn(backend.ctx, &raw mut (*t).gpu_addrs);
            }
            released_any = true;
        }
        if released_any {
            commit_backend(&backend);
        }
        libc::free((*t).pages.cast::<c_void>());
        libc::free((*t).host_ptrs.cast::<c_void>());
        (*t).pages = ptr::null_mut();
        (*t).host_ptrs = ptr::null_mut();
        (*t).npages = 0;
        (*t).cap_pages = 0;
    }
}

/// Returns `1` when writing `count` positions at `pos` requires page allocation or copy-on-write,
/// or `0` when every target page is already allocated and privately owned.
///
/// # Safety
/// `t` must point to a live, initialized `KvPageTable`.
pub unsafe extern "C" fn kv_page_table_needs_sync(
    t: *const KvPageTable,
    pos: c_int,
    count: c_int,
) -> c_int {
    if count <= 0 {
        return 0;
    }
    if pos < 0 {
        die_msg(&format!("negative KV write position {pos}"));
    }
    // SAFETY: Caller supplies a live `KvPageTable` with valid `pages[0..npages]`.
    unsafe {
        let shift = (*t).layout.page_shift;
        let first = pos >> shift;
        let last = (pos + count - 1) >> shift;
        if last >= (*t).npages {
            return 1;
        }
        for p in first..=last {
            if (**(*t).pages.add(p as usize)).refs > 1 {
                return 1;
            }
        }
        0
    }
}

/// Ensures pages covering `[pos, pos + count)` are allocated and privately owned, duplicating any
/// shared page in that range via copy-on-write.
///
/// Returns `1` on success or `0` on allocation refusal while keeping existing page pointers intact.
///
/// # Safety
/// `t` must point to a live, initialized `KvPageTable`.
pub unsafe extern "C" fn kv_page_table_prepare_write(
    t: *mut KvPageTable,
    pos: c_int,
    count: c_int,
) -> c_int {
    if count <= 0 {
        return 1;
    }
    if pos < 0 {
        die_msg(&format!("negative KV write position {pos}"));
    }
    // SAFETY: Operates on raw `*mut KvPageTable` across backend allocation, release, and commit.
    unsafe {
        let layout = (*t).layout;
        let backend = (*t).backend;
        let first = pos >> layout.page_shift;
        let last = (pos + count - 1) >> layout.page_shift;
        let need_pages = last + 1;
        if need_pages > layout.table_growth.max_cap {
            return 0;
        }

        let old_cap = (*t).cap_pages;
        if !table_reserve(t, need_pages) {
            return 0;
        }
        let allocated_any = (*t).cap_pages != old_cap;

        let npages = (*t).npages;
        let cow_end = if last < npages { last } else { npages - 1 };
        let mut cow_count = 0usize;
        for p in first..=cow_end {
            if (**(*t).pages.add(p as usize)).refs > 1 {
                cow_count += 1;
            }
        }
        let append_count = if need_pages > npages {
            (need_pages - npages) as usize
        } else {
            0
        };
        let total_new = cow_count + append_count;
        if total_new == 0 {
            if allocated_any {
                commit_backend(&backend);
            }
            return 1;
        }

        let mut staged = Vec::with_capacity(total_new);
        for _ in 0..total_new {
            let page = page_alloc(&backend, &layout);
            if page.is_null() {
                for prior in staged {
                    page_unref(&backend, prior);
                }
                if allocated_any {
                    commit_backend(&backend);
                }
                return 0;
            }
            staged.push(page);
        }

        let mut si = 0usize;
        for p in first..=cow_end {
            let old_page = *(*t).pages.add(p as usize);
            if (*old_page).refs > 1 {
                let copy = staged[si];
                si += 1;
                ptr::copy_nonoverlapping((*old_page).buf.ptr, (*copy).buf.ptr, layout.page_bytes);
                table_set_slot(t, p, copy);
                page_unref(&backend, old_page);
            }
        }
        for p in npages..need_pages {
            table_set_slot(t, p, staged[si]);
            si += 1;
        }
        if need_pages > npages {
            (*t).npages = need_pages;
        }
        commit_backend(&backend);
        1
    }
}

/// Prepares a cold restore or a suffix write into a forked table.
/// Only touched pages become private. An absent prefix cannot be recovered by allocating it.
///
/// # Safety
/// The table must be initialized, synchronized and exclusively borrowed for the restore.
pub(crate) unsafe fn kv_page_table_prepare_restore(
    table: *mut KvPageTable,
    keep: c_int,
    end: c_int,
) -> bool {
    if keep < 0 || keep > end {
        return false;
    }
    // SAFETY: The checked range is within the supplied synchronized table or its extension.
    unsafe {
        if (*table).layout.pages_for_positions(keep) > (*table).npages {
            return false;
        }
        if keep == 0 {
            kv_page_table_reset_writable(table, end) != 0
        } else {
            kv_page_table_prepare_write(table, keep, end - keep) != 0
        }
    }
}

/// Resets `t` to hold privately owned pages for `positions` tokens, replacing shared pages and
/// releasing excess trailing pages.
///
/// Returns `1` on success or `0` on allocation refusal.
///
/// # Safety
/// `t` must point to a live, initialized `KvPageTable`.
pub unsafe extern "C" fn kv_page_table_reset_writable(
    t: *mut KvPageTable,
    positions: c_int,
) -> c_int {
    if positions < 0 {
        die_msg(&format!("negative KV positions {positions}"));
    }
    // SAFETY: Operates on raw `*mut KvPageTable` across backend hooks.
    unsafe {
        let layout = (*t).layout;
        let backend = (*t).backend;
        let need_pages = layout.pages_for_positions(positions);
        if need_pages > layout.table_growth.max_cap {
            return 0;
        }

        let old_cap = (*t).cap_pages;
        if need_pages > 0 && !table_reserve(t, need_pages) {
            return 0;
        }
        let mut allocated_any = (*t).cap_pages != old_cap;

        let npages = (*t).npages;
        let replace_end = need_pages.min(npages);
        let mut need_new = 0usize;
        for p in 0..replace_end {
            if (**(*t).pages.add(p as usize)).refs > 1 {
                need_new += 1;
            }
        }
        if need_pages > npages {
            need_new += (need_pages - npages) as usize;
        }

        let mut staged = Vec::with_capacity(need_new);
        for _ in 0..need_new {
            let page = page_alloc(&backend, &layout);
            if page.is_null() {
                for prior in staged {
                    page_unref(&backend, prior);
                }
                if allocated_any {
                    commit_backend(&backend);
                }
                return 0;
            }
            staged.push(page);
            allocated_any = true;
        }

        let mut si = 0usize;
        for p in 0..replace_end {
            let old_page = *(*t).pages.add(p as usize);
            if (*old_page).refs > 1 {
                table_set_slot(t, p, staged[si]);
                si += 1;
                page_unref(&backend, old_page);
            }
        }
        for p in npages..need_pages {
            table_set_slot(t, p, staged[si]);
            si += 1;
        }
        for p in need_pages..npages {
            let slot_idx = p as usize;
            page_unref(&backend, *(*t).pages.add(slot_idx));
            *(*t).pages.add(slot_idx) = ptr::null_mut();
            *(*t).host_ptrs.add(slot_idx) = ptr::null_mut();
        }
        (*t).npages = need_pages;
        if allocated_any {
            commit_backend(&backend);
        }
        1
    }
}

/// Replaces `dst` with a copy-on-write fork of `src` covering `positions` tokens.
///
/// Full prefix pages are shared by incrementing reference counts; any partial trailing page is
/// copied privately into `dst`. Returns `1` on success or `0` on allocation refusal.
///
/// # Safety
/// `dst` and `src` must point to distinct, live, initialized `KvPageTable` values.
pub unsafe extern "C" fn kv_page_table_fork(
    dst: *mut KvPageTable,
    src: *const KvPageTable,
    positions: c_int,
) -> c_int {
    if ptr::eq(dst, src) {
        die_msg("cannot fork a KV page table onto itself");
    }
    if positions < 0 {
        die_msg(&format!("negative KV fork positions {positions}"));
    }
    // SAFETY: `dst` and `src` are distinct valid tables; no `&mut` borrow spans backend hooks.
    unsafe {
        let src_layout = (*src).layout;
        let src_npages = (*src).npages;
        let full_pages = positions >> src_layout.page_shift;
        let rem_rows = positions & (src_layout.page_tokens - 1);
        let need_pages = full_pages + c_int::from(rem_rows > 0);
        if need_pages > src_npages {
            die_msg(&format!(
                "KV fork of {positions} positions exceeds source page count {src_npages}"
            ));
        }

        let dst_layout = (*dst).layout;
        let dst_backend = (*dst).backend;
        let old_cap = (*dst).cap_pages;
        if need_pages > 0 && !table_reserve(dst, need_pages) {
            return 0;
        }
        let mut allocated_any = (*dst).cap_pages != old_cap;

        let mut boundary = ptr::null_mut();
        if rem_rows > 0 {
            boundary = page_alloc(&dst_backend, &dst_layout);
            if boundary.is_null() {
                if allocated_any {
                    commit_backend(&dst_backend);
                }
                return 0;
            }
            allocated_any = true;
            let src_base = (**(*src).pages.add(full_pages as usize)).buf.ptr;
            let dst_base = (*boundary).buf.ptr;
            if dst_layout.slice_bytes == 0 {
                ptr::copy_nonoverlapping(src_base, dst_base, dst_layout.page_bytes);
            } else {
                let row_bytes = dst_layout.slice_bytes / dst_layout.page_tokens as usize;
                let copy_bytes = (rem_rows as usize) * row_bytes;
                for s in 0..dst_layout.slice_count {
                    let off = (s as usize) * dst_layout.slice_bytes;
                    ptr::copy_nonoverlapping(src_base.add(off), dst_base.add(off), copy_bytes);
                }
            }
        }

        let old_npages = (*dst).npages;
        for p in 0..old_npages {
            page_unref(&dst_backend, *(*dst).pages.add(p as usize));
        }
        for p in 0..full_pages {
            let shared = *(*src).pages.add(p as usize);
            (*shared).refs += 1;
            table_set_slot(dst, p, shared);
        }
        if !boundary.is_null() {
            table_set_slot(dst, full_pages, boundary);
        }
        (*dst).npages = need_pages;
        if allocated_any {
            commit_backend(&dst_backend);
        }
        1
    }
}

/// Returns the proportional allocated bytes of `t` (or a fresh table when `t` is null) at
/// `target_positions` tokens, dividing shared pages by their reference counts.
///
/// # Safety
/// `t` and `backend` may be null or live; `layout` must point to a live `KvPageLayout`.
pub unsafe extern "C" fn kv_page_table_bytes(
    t: *const KvPageTable,
    backend: *const KvPageBackend,
    layout: *const KvPageLayout,
    target_positions: c_int,
) -> usize {
    // SAFETY: Caller supplies a valid `layout` and nullable `t` and `backend`.
    unsafe {
        let lay = *layout;
        let need_pages = lay.pages_for_positions(target_positions);
        let page_bytes = round_backend_bytes(backend, lay.page_bytes);
        if t.is_null() {
            let cap = if need_pages > 0 {
                lay.grown_table_cap(0, need_pages)
            } else {
                0
            };
            let addr_bytes = if cap > 0 {
                round_backend_bytes(backend, (cap as usize) * size_of::<u64>())
            } else {
                0
            };
            return (need_pages as usize) * page_bytes + addr_bytes;
        }
        let npages = (*t).npages;
        let cap_pages = (*t).cap_pages;
        let pages_count = need_pages.max(npages);
        let cap = if pages_count > cap_pages {
            lay.grown_table_cap(cap_pages, pages_count)
        } else {
            cap_pages
        };
        let addr_bytes = if cap > 0 {
            round_backend_bytes(backend, (cap as usize) * size_of::<u64>())
        } else {
            0
        };
        let mut total = addr_bytes;
        for p in 0..npages {
            let page = *(*t).pages.add(p as usize);
            let refs = (*page).refs.max(1);
            total += page_bytes / refs as usize;
        }
        if need_pages > npages {
            total += ((need_pages - npages) as usize) * page_bytes;
        }
        total
    }
}

/// Returns the additional bytes allocated when forking `shared_positions` tokens from `src` and
/// growing the forked state to `target_positions` tokens.
///
/// # Safety
/// `src` must point to a live, initialized `KvPageTable`.
pub unsafe extern "C" fn kv_page_table_fork_delta_bytes(
    src: *const KvPageTable,
    shared_positions: c_int,
    target_positions: c_int,
) -> usize {
    // SAFETY: Caller supplies a valid `src` page table.
    unsafe {
        let lay = (*src).layout;
        let full_shared = if shared_positions > 0 {
            (shared_positions >> lay.page_shift).min((*src).npages)
        } else {
            0
        };
        let target_pages = lay.pages_for_positions(target_positions);
        let new_pages = (target_pages - full_shared).max(0) as usize;
        let cap = if target_pages > 0 {
            lay.grown_table_cap(0, target_pages)
        } else {
            0
        };
        let backend_ptr = &raw const (*src).backend;
        let addr_bytes = if cap > 0 {
            round_backend_bytes(backend_ptr, (cap as usize) * size_of::<u64>())
        } else {
            0
        };
        new_pages * round_backend_bytes(backend_ptr, lay.page_bytes) + addr_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::MaybeUninit;

    use crate::memory::{
        MemoryAccount, MemoryAdmission, MemoryKind, memory_account_init, memory_claim, memory_free,
        memory_new, memory_release, memory_set_limit, memory_slot_init,
    };

    /// Token positions stored per page in the host-backend unit test.
    const TEST_PAGE_TOKENS: c_int = 16;
    /// Byte length of one row inside a test page slice.
    const TEST_ROW_BYTES: usize = 8;
    /// Byte length of one test slice (`16 * 8 = 128`).
    const TEST_SLICE_BYTES: usize = TEST_PAGE_TOKENS as usize * TEST_ROW_BYTES;
    /// Number of uniform slices packed inside each test page.
    const TEST_SLICE_COUNT: c_int = 4;
    /// Allocation alignment granularity of the host-memory test backend.
    const TEST_ALIGN_BYTES: usize = 64;
    /// Maximum pages allowed by the test growth policy.
    const TEST_MAX_PAGES: c_int = 64;

    /// Counters and fault-injection state for the in-memory test backend.
    struct HostBackendCtx {
        /// Successful allocations performed so far.
        alloc_count: c_int,
        /// Non-null buffers released so far.
        release_count: c_int,
        /// Residency commit invocations recorded so far.
        commit_count: c_int,
        /// Allocation index at which to start returning empty buffers, or `-1` when disabled.
        fail_after: c_int,
    }

    /// Rounds `bytes` up to a multiple of `TEST_ALIGN_BYTES`.
    unsafe extern "C" fn host_round_bytes(bytes: usize) -> usize {
        bytes.next_multiple_of(TEST_ALIGN_BYTES)
    }

    /// Allocates a zeroed host buffer counted in `slot`, failing once `fail_after` is reached.
    unsafe extern "C" fn host_alloc(
        ctx_ptr: *mut c_void,
        slot: *mut MemorySlot,
        bytes: usize,
    ) -> Buf {
        // SAFETY: `ctx_ptr` and `slot` stay alive for the test duration.
        unsafe {
            let ctx = &mut *ctx_ptr.cast::<HostBackendCtx>();
            if ctx.fail_after >= 0 && ctx.alloc_count >= ctx.fail_after {
                return Buf::default();
            }
            let rounded = host_round_bytes(bytes);
            if memory_claim(slot, rounded as u64, MemoryAdmission::Required) == 0 {
                return Buf::default();
            }
            let raw = libc::calloc(1, rounded).cast::<u8>();
            ctx.alloc_count += 1;
            Buf {
                gpu: ptr::null_mut(),
                obj: ptr::null_mut(),
                ptr: raw,
                size: bytes,
                off: 0,
                address: raw as usize as u64,
                memory: slot,
                allocated: rounded,
            }
        }
    }

    /// Releases a host buffer back to `libc::free` and its `MemorySlot`.
    unsafe extern "C" fn host_release(ctx_ptr: *mut c_void, buf: *mut Buf) {
        // SAFETY: `ctx_ptr` and `buf` are valid live pointers.
        unsafe {
            let ctx = &mut *ctx_ptr.cast::<HostBackendCtx>();
            if (*buf).ptr.is_null() {
                return;
            }
            memory_release((*buf).memory, (*buf).allocated as u64);
            libc::free((*buf).ptr.cast::<c_void>());
            *buf = Buf::default();
            ctx.release_count += 1;
        }
    }

    /// Increments the host backend's commit counter.
    unsafe extern "C" fn host_commit(ctx_ptr: *mut c_void) {
        // SAFETY: `ctx_ptr` points to a live `HostBackendCtx`.
        unsafe {
            (*ctx_ptr.cast::<HostBackendCtx>()).commit_count += 1;
        }
    }

    /// Builds a `KvPageBackend` wired to `ctx` and `slot`.
    fn make_backend(ctx: *mut HostBackendCtx, slot: *mut MemorySlot) -> KvPageBackend {
        KvPageBackend {
            ctx: ctx.cast::<c_void>(),
            slot,
            alloc: Some(host_alloc),
            release: Some(host_release),
            commit: Some(host_commit),
            round_bytes: Some(host_round_bytes),
        }
    }

    /// Writes `val` at slice `slice_idx`, token position `pos` inside `t`.
    unsafe fn write_row(t: *mut KvPageTable, slice_idx: c_int, pos: c_int, val: u64) {
        // SAFETY: Caller ensures `pos` maps to a privately owned page and valid slice.
        unsafe {
            let page_idx = (pos >> (*t).layout.page_shift) as usize;
            let in_page = (pos & ((*t).layout.page_tokens - 1)) as usize;
            let base = (*(*t).host_ptrs.add(page_idx))
                .cast::<u8>()
                .add((slice_idx as usize) * (*t).layout.slice_bytes + in_page * TEST_ROW_BYTES);
            ptr::copy_nonoverlapping(val.to_ne_bytes().as_ptr(), base, size_of::<u64>());
        }
    }

    /// Reads the `u64` stored at slice `slice_idx`, token position `pos` inside `t`.
    unsafe fn read_row(t: *const KvPageTable, slice_idx: c_int, pos: c_int) -> u64 {
        // SAFETY: Caller ensures `pos` maps to a live page and valid slice.
        unsafe {
            let page_idx = (pos >> (*t).layout.page_shift) as usize;
            let in_page = (pos & ((*t).layout.page_tokens - 1)) as usize;
            let base = (*(*t).host_ptrs.add(page_idx))
                .cast::<u8>()
                .add((slice_idx as usize) * (*t).layout.slice_bytes + in_page * TEST_ROW_BYTES);
            let mut bytes = [0u8; size_of::<u64>()];
            ptr::copy_nonoverlapping(base, bytes.as_mut_ptr(), size_of::<u64>());
            u64::from_ne_bytes(bytes)
        }
    }

    #[test]
    fn paged_growth_fork_cow_oom_rollback_and_packed_layout() {
        let memory = memory_new();
        let mut account = MemoryAccount::default();
        let mut slot = MemorySlot::default();
        let mut ctx = HostBackendCtx {
            alloc_count: 0,
            release_count: 0,
            commit_count: 0,
            fail_after: -1,
        };
        let table_growth = StateGrowthPolicy {
            start_cap: 4,
            factor: 2,
            max_step: 8,
            align: 4,
            max_cap: TEST_MAX_PAGES,
        };
        let layout = kv_page_layout_init(
            TEST_PAGE_TOKENS,
            TEST_SLICE_BYTES,
            TEST_SLICE_COUNT,
            table_growth,
        );

        // SAFETY: All stack objects remain pinned at stable addresses until `memory_free`.
        unsafe {
            memory_set_limit(memory, 16 << 20);
            memory_account_init(memory, &raw mut account, c"kv-pages-test".as_ptr(), 0);
            memory_slot_init(
                &raw mut slot,
                &raw mut account,
                MemoryKind::State,
                ptr::null_mut(),
                c"kv pages".as_ptr(),
                None,
                ptr::null_mut(),
            );
            slot.automatic = 1;

            let backend = make_backend(&raw mut ctx, &raw mut slot);
            let page_alloc_bytes = round_backend_bytes(&raw const backend, layout.page_bytes);

            // 1. Linear page allocation and fast-path sync query.
            let mut a_raw = MaybeUninit::<KvPageTable>::uninit();
            let a = a_raw.as_mut_ptr();
            kv_page_table_init(a, backend, &raw const layout);
            assert_eq!(kv_page_table_needs_sync(a, 0, 1), 1);
            assert_eq!(kv_page_table_prepare_write(a, 0, 40), 1);
            assert_eq!((*a).npages, 3);
            assert_eq!(kv_page_table_needs_sync(a, 40, 8), 0);
            assert_eq!(kv_page_table_needs_sync(a, 48, 1), 1);

            for p in 0..40 {
                for s in 0..TEST_SLICE_COUNT {
                    write_row(a, s, p, (p * 100 + s + 1) as u64);
                }
            }
            let addrs_a = (*a).gpu_addrs.ptr.cast::<u64>();
            assert_eq!(*addrs_a, (**(*a).pages).buf.address);
            assert_eq!(*addrs_a.add(2), (**(*a).pages.add(2)).buf.address);

            // 2. Exact page-boundary fork shares prefix pages without page allocation.
            let allocs_before = ctx.alloc_count;
            let mut b = KvPageTable::default();
            kv_page_table_init(&raw mut b, backend, &raw const layout);
            let est_exact = kv_page_table_fork_delta_bytes(a, 32, 32);
            assert_eq!(est_exact, host_round_bytes(4 * size_of::<u64>()));
            assert_eq!(kv_page_table_fork(&raw mut b, a, 32), 1);
            assert_eq!(b.npages, 2);
            assert!(ptr::eq(*b.pages, *(*a).pages));
            assert!(ptr::eq(*b.pages.add(1), *(*a).pages.add(1)));
            assert_eq!((**(*a).pages).refs, 2);
            assert_eq!((**(*a).pages.add(1)).refs, 2);
            assert_eq!((**(*a).pages.add(2)).refs, 1);
            assert_eq!(ctx.alloc_count, allocs_before + 1);

            // 3. Mid-page boundary fork shares full pages and copies boundary prefix rows.
            let mut c = KvPageTable::default();
            kv_page_table_init(&raw mut c, backend, &raw const layout);
            let est_partial = kv_page_table_fork_delta_bytes(a, 37, 48);
            assert_eq!(
                est_partial,
                page_alloc_bytes + host_round_bytes(4 * size_of::<u64>())
            );
            assert_eq!(kv_page_table_fork(&raw mut c, a, 37), 1);
            assert_eq!(c.npages, 3);
            assert!(ptr::eq(*c.pages, *(*a).pages));
            assert!(ptr::eq(*c.pages.add(1), *(*a).pages.add(1)));
            assert!(!ptr::eq(*c.pages.add(2), *(*a).pages.add(2)));
            assert_eq!((**c.pages.add(2)).refs, 1);
            for p in 0..37 {
                for s in 0..TEST_SLICE_COUNT {
                    assert_eq!(read_row(&raw const c, s, p), (p * 100 + s + 1) as u64);
                }
            }

            // 4. Proportional accounting sums within integer-division rounding of actual slot bytes.
            let sum_bytes = kv_page_table_bytes(a, &raw const backend, &raw const layout, 40)
                + kv_page_table_bytes(&raw const b, &raw const backend, &raw const layout, 32)
                + kv_page_table_bytes(&raw const c, &raw const backend, &raw const layout, 37);
            assert!(sum_bytes as u64 <= slot.bytes);
            assert!(slot.bytes - sum_bytes as u64 <= 6);
            assert_eq!(
                kv_page_table_bytes(ptr::null(), &raw const backend, &raw const layout, 16),
                page_alloc_bytes + host_round_bytes(4 * size_of::<u64>())
            );

            // 5. Copy-on-write splits only modified shared pages and preserves tail pages.
            assert_eq!(kv_page_table_needs_sync(&raw const b, 20, 4), 1);
            assert_eq!(kv_page_table_prepare_write(&raw mut b, 20, 4), 1);
            assert!(ptr::eq(*b.pages, *(*a).pages));
            assert_eq!((**(*a).pages).refs, 3);
            assert!(!ptr::eq(*b.pages.add(1), *(*a).pages.add(1)));
            assert_eq!((**b.pages.add(1)).refs, 1);
            assert_eq!((**(*a).pages.add(1)).refs, 2);
            for s in 0..TEST_SLICE_COUNT {
                write_row(&raw mut b, s, 20, (99_999 + s) as u64);
            }
            assert_eq!(read_row(a, 0, 20), 2001);
            assert_eq!(read_row(&raw const c, 0, 20), 2001);
            assert_eq!(read_row(&raw const b, 0, 20), 99_999);
            assert_eq!(read_row(&raw const b, 0, 16), 1601);

            let c_p0 = *c.pages;
            let c_p2 = *c.pages.add(2);
            assert_eq!(kv_page_table_prepare_write(&raw mut c, 16, 1), 1);
            assert_eq!(c.npages, 3);
            assert!(ptr::eq(*c.pages, c_p0));
            assert!(ptr::eq(*c.pages.add(2), c_p2));
            assert!(!ptr::eq(*c.pages.add(1), *(*a).pages.add(1)));
            assert_eq!((**(*a).pages.add(1)).refs, 1);

            // 6. Allocation refusal rolls back staged pages without altering existing pointers.
            ctx.fail_after = ctx.alloc_count + 1;
            let orig_p0 = *b.pages;
            let orig_npages = b.npages;
            let orig_refs = (*orig_p0).refs;
            assert_eq!(kv_page_table_prepare_write(&raw mut b, 0, 64), 0);
            assert!(ptr::eq(*b.pages, orig_p0));
            assert_eq!(b.npages, orig_npages);
            assert_eq!((*orig_p0).refs, orig_refs);
            ctx.fail_after = -1;

            // 7. Reset writable replaces shared pages and frees excess pages.
            assert_eq!(kv_page_table_reset_writable(&raw mut c, 16), 1);
            assert_eq!(c.npages, 1);
            assert_eq!((**c.pages).refs, 1);
            assert_eq!((**(*a).pages).refs, 2);

            // 8. Freeing all tables commits residency removal and releases every accounted byte.
            let commits_before_free = ctx.commit_count;
            kv_page_table_free(a);
            assert_eq!(ctx.commit_count, commits_before_free + 1);
            kv_page_table_free(&raw mut b);
            kv_page_table_free(&raw mut c);
            assert_eq!(slot.bytes, 0);
            assert_eq!(account.bytes, 0);
            assert_eq!(ctx.release_count, ctx.alloc_count);

            // 9. Packed layout copies the full boundary page on mid-page fork.
            let packed = kv_page_layout_init_packed(TEST_PAGE_TOKENS, 320, table_growth);
            let mut pa = KvPageTable::default();
            let mut pb = KvPageTable::default();
            kv_page_table_init(&raw mut pa, backend, &raw const packed);
            kv_page_table_init(&raw mut pb, backend, &raw const packed);
            assert_eq!(kv_page_table_prepare_write(&raw mut pa, 0, 20), 1);
            ptr::write_bytes((*pa.host_ptrs).cast::<u8>(), 0x3A, packed.page_bytes);
            ptr::write_bytes((*pa.host_ptrs.add(1)).cast::<u8>(), 0x5C, packed.page_bytes);
            assert_eq!(kv_page_table_fork(&raw mut pb, &raw const pa, 20), 1);
            assert!(ptr::eq(*pb.pages, *pa.pages));
            assert_eq!((**pa.pages).refs, 2);
            assert!(!ptr::eq(*pb.pages.add(1), *pa.pages.add(1)));
            assert_eq!((**pb.pages.add(1)).refs, 1);
            let pb_tail =
                core::slice::from_raw_parts((*pb.host_ptrs.add(1)).cast::<u8>(), packed.page_bytes);
            let pa_tail =
                core::slice::from_raw_parts((*pa.host_ptrs.add(1)).cast::<u8>(), packed.page_bytes);
            assert_eq!(pb_tail, pa_tail);

            kv_page_table_free(&raw mut pa);
            kv_page_table_free(&raw mut pb);
            kv_page_table_free(ptr::null_mut());
            assert_eq!(slot.bytes, 0);
            assert_eq!(account.bytes, 0);
            memory_free(memory);
        }
    }

    #[test]
    fn invalid_page_tokens_terminates_process() {
        const ENV_KEY: &str = "EREMITE_TEST_KV_INVALID_PAGE_TOKENS";
        if std::env::var_os(ENV_KEY).is_some() {
            let _ = kv_page_layout_init(12, TEST_SLICE_BYTES, 1, StateGrowthPolicy::default());
            return;
        }
        let mod_path = module_path!().split_once("::").map_or("", |(_, rest)| rest);
        let test_name = format!("{mod_path}::invalid_page_tokens_terminates_process");
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args(["--exact", &test_name])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn child test");
        assert_eq!(output.status.code(), Some(1));
    }
}
