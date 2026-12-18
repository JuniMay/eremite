//! Memory accounting, admission control, eviction ordering, reserve tracking,
//! guard-pool coordination, and owned host buffer allocations.
//!
//! Models are grouped into [`MemoryAccount`] instances whose bytes are split
//! into [`MemorySlot`] entries (`weights`, `experts`, `workspace`, and
//! `state`). Synchronous guard-pool release on [`memory_claim`] checks
//! immediately free physical memory ([`FreeBytes`]) against [`ReserveBytes`]
//! so guard chunks yield before macOS has to evict file cache or compress RAM.
//!
//! External callers cannot construct [`ClaimedHostBuf`] directly without going
//! through [`ClaimedHostBuf::alloc`]:
//!
//! ```compile_fail
//! use core::ptr::NonNull;
//! use eremite_core::bytes::{AlignedIoBytes, LogicalBytes};
//! use eremite_core::memory::ClaimedHostBuf;
//!
//! let _buf = ClaimedHostBuf {
//!     ptr: NonNull::dangling(),
//!     capacity: AlignedIoBytes::round_up_sector(LogicalBytes::new(4096)),
//!     slot: core::ptr::null_mut(),
//! };
//! ```
//!
//! External callers cannot forge a [`BackboneSlotRef`] directly:
//!
//! ```compile_fail
//! use core::ptr::NonNull;
//! use eremite_core::memory::BackboneSlotRef;
//!
//! let _dep = BackboneSlotRef { raw: NonNull::dangling() };
//! ```

use core::ffi::{CStr, c_char, c_double, c_int, c_uint, c_void};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicI32, Ordering};
use std::alloc::{Layout, alloc_zeroed, dealloc};

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds, say_msg, sleep_secs};
use crate::bytes::{
    AlignedIoBytes, ExternalAvailableBytes, FileCacheBytes, FreeBytes, GuardPoolBytes,
    IO_SECTOR_BYTES, KeptFileCacheBytes, ModelBytes, ReserveBytes,
};
use crate::platform::memory_policy::{
    PlatformMemory, PlatformMemoryState, platform_memory_hysteresis_bytes,
    platform_memory_occupied_bytes, platform_memory_occupy_enabled,
    platform_memory_raise_file_cache_floor, platform_memory_read, platform_memory_release_occupied,
    platform_memory_set_occupied,
};
use crate::platform::system_memory::{SystemMemoryCounters, SystemMemoryPressure};
use crate::traits::{AccountAdmission, AdmissionMode};

/// Sentinel timestamp representing a moment before any reading or release.
const LONG_AGO: f64 = -1e9;
/// Bytes per gibibyte as a double for human-readable log formatting.
const GIB_F: f64 = 1_073_741_824.0;
/// Single-request growth (1 GiB) that forces an immediate system memory read.
const IMMEDIATE_READ_THRESHOLD: u64 = 1 << 30;
/// Evictions freeing at least this many bytes (1 GiB) are logged.
const LOGGED_EVICTION: u64 = 1 << 30;
/// Process-local compression increase (16 MiB) treated as active squeeze.
const OWN_COMPRESSED_DELTA: u64 = 16 << 20;
/// Multiplier on compression growth when shedding guard chunks under normal pressure.
const COMPRESSED_SHED_MULTIPLIER: u64 = 4;
/// Free RAM threshold (256 MiB) below which heavy/growing system compression sheds guard chunks.
const LOW_FREE_YIELD_BYTES: u64 = 256 << 20;
/// Fraction denominator (`1/4 = 25%` of RAM) of system VM compressor occupancy treated as saturated.
const HIGH_COMPRESSOR_SHARE_DENOM: u64 = 4;
/// Minimum cap on post-squeeze growth backoff (2 GiB) to prevent shed/refill oscillation.
const MIN_SQUEEZE_BACKOFF_CAP: u64 = 2 << 30;
/// Divisor decaying post-squeeze growth backoff on each clean growth slice.
const SQUEEZE_BACKOFF_DECAY_DIV: u64 = 2;
/// Number of slot reporting categories inside [`MemoryAccount::role_bytes`].
pub const MEMORY_ROLE_COUNT: usize = 4;

/// Default timing configuration used when a [`MemoryTimes`] field is `0`.
pub const MEMORY_DEFAULT_TIMES: MemoryTimes = MemoryTimes {
    freed_memory_delay: 1.5,
    available_memory_reading_interval: 1.0,
    available_memory_reading_max_age: 5.0,
    keep_recently_used_weights: 30.0,
};

#[cfg(not(test))]
fn clock_now() -> f64 {
    monotonic_seconds()
}

#[cfg(not(test))]
fn clock_sleep(seconds: f64) {
    sleep_secs(seconds);
}

#[cfg(test)]
mod test_clock {
    use core::cell::RefCell;

    pub(super) struct ClockOverride {
        pub now: fn() -> f64,
        pub sleep: fn(f64),
    }

    std::thread_local! {
        pub(super) static OVERRIDE: RefCell<Option<ClockOverride>> = const { RefCell::new(None) };
    }
}

#[cfg(test)]
fn clock_now() -> f64 {
    test_clock::OVERRIDE.with(|slot| match *slot.borrow() {
        Some(ref ov) => (ov.now)(),
        None => monotonic_seconds(),
    })
}

#[cfg(test)]
fn clock_sleep(seconds: f64) {
    test_clock::OVERRIDE.with(|slot| match *slot.borrow() {
        Some(ref ov) => (ov.sleep)(seconds),
        None => sleep_secs(seconds),
    });
}

/// Eviction rules applied when adding memory under contention.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryAdmission {
    /// For needed memory; may evict any idle slot.
    Required = 0,
    /// For growing a cache; may evict idle slots of other accounts without a
    /// minimum, except recently used root slots.
    Cache = 1,
    /// For optional memory; evicts nothing and leaves its own size free above reserve.
    Speculative = 2,
    /// For a shrinkable workspace; may evict only slots that depend on another slot.
    Workspace = 3,
}

/// Whether a slot holds model runtime bytes or per-request/session state.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryKind {
    /// Weights, cached experts, or a pass workspace.
    Model = 0,
    /// A request's or conversation's state, such as KV cache pages.
    State = 1,
}

/// Reporting category of a slot within its account.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryRole {
    /// Pass workspaces and shared runtime allocations.
    Workspace = 0,
    /// Resident model weights.
    Weights = 1,
    /// Routed expert cache slots.
    Experts = 2,
    /// Request and conversation states and snapshots.
    State = 3,
}

impl MemoryRole {
    /// Converts a raw C enum value into [`MemoryRole`].
    const fn from_raw(raw: c_int) -> Option<Self> {
        match raw {
            0 => Some(Self::Workspace),
            1 => Some(Self::Weights),
            2 => Some(Self::Experts),
            3 => Some(Self::State),
            _ => None,
        }
    }

    /// Returns the array index into [`MemoryAccount::role_bytes`].
    const fn index(self) -> usize {
        self as usize
    }
}

/// Canonical byte breakdown of one account by slot role, plus their sum.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryAccountBreakdown {
    /// Bytes counted in weight slots.
    pub weights: u64,
    /// Bytes counted in routed expert cache slots.
    pub experts: u64,
    /// Bytes counted in workspace slots.
    pub workspace: u64,
    /// Bytes counted in state slots.
    pub states: u64,
    /// Total bytes counted across all slots of the account.
    pub total: u64,
}

/// Accounting bucket representing one model (or the shared runtime).
#[repr(C)]
pub struct MemoryAccount {
    /// Owning [`Memory`] controller.
    pub memory: *mut Memory,
    /// Next account in [`Memory::accounts`].
    pub next: *mut MemoryAccount,
    /// NUL-terminated account label for logs.
    pub name: *const c_char,
    /// Total bytes counted across all slots of this account.
    pub bytes: u64,
    /// Minimum counted bytes reserved for this account's model slots.
    pub minimum: u64,
    /// Non-zero while raising `minimum` so this account's slots are not evicted.
    pub admitting: c_int,
    /// Total bytes counted in state slots of this account.
    pub state_bytes: u64,
    /// Total bytes counted per reporting role.
    pub role_bytes: [u64; MEMORY_ROLE_COUNT],
    /// Maximum counted bytes for this account (`u64::MAX` for unlimited).
    pub limit: u64,
}

impl Default for MemoryAccount {
    fn default() -> Self {
        Self {
            memory: ptr::null_mut(),
            next: ptr::null_mut(),
            name: ptr::null(),
            bytes: 0,
            minimum: 0,
            admitting: 0,
            state_bytes: 0,
            role_bytes: [0; MEMORY_ROLE_COUNT],
            limit: u64::MAX,
        }
    }
}

/// Single evictable or fixed memory region tracked within a [`MemoryAccount`].
#[repr(C)]
pub struct MemorySlot {
    /// Next slot in [`Memory::slots`].
    pub next: *mut MemorySlot,
    /// Account owning this slot.
    pub account: *mut MemoryAccount,
    /// Model or state kind.
    pub kind: MemoryKind,
    /// Reporting role within `account`.
    pub role: MemoryRole,
    /// Dependency slot evicted after this slot, or null.
    pub dependency: *mut MemorySlot,
    /// First child slot depending on this one, or null.
    pub children: *mut MemorySlot,
    /// Next sibling slot sharing `dependency`, or null.
    pub sibling: *mut MemorySlot,
    /// NUL-terminated slot label for logs and diagnostics.
    pub name: *const c_char,
    /// Admitted bytes counted for this slot.
    pub bytes: u64,
    /// Bytes currently in use inside this slot.
    pub payload: u64,
    /// Non-zero while pinned against eviction.
    pub pins: c_uint,
    /// Monotonic timestamp of the slot's last touch.
    pub touched: c_double,
    /// When non-zero, `bytes` shrinks automatically on release.
    pub automatic: c_int,
    /// Atomic flag indicating whether the slot's contents are ready.
    pub ready: AtomicI32,
    /// Optional predicate returning non-zero when the slot may be evicted.
    pub can_evict: Option<unsafe extern "C" fn(*mut c_void, c_int) -> c_int>,
    /// Optional callback freeing the slot's contents; null means non-evictable.
    pub evict: Option<unsafe extern "C" fn(*mut c_void)>,
    /// Opaque argument passed to `can_evict` and `evict`.
    pub context: *mut c_void,
}

impl Default for MemorySlot {
    fn default() -> Self {
        Self {
            next: ptr::null_mut(),
            account: ptr::null_mut(),
            kind: MemoryKind::Model,
            role: MemoryRole::Workspace,
            dependency: ptr::null_mut(),
            children: ptr::null_mut(),
            sibling: ptr::null_mut(),
            name: ptr::null(),
            bytes: 0,
            payload: 0,
            pins: 0,
            touched: 0.0,
            automatic: 0,
            ready: AtomicI32::new(0),
            can_evict: None,
            evict: None,
            context: ptr::null_mut(),
        }
    }
}

/// Summary counters for one [`Memory`] controller.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryUsage {
    /// Configured total limit (`u64::MAX` when unbounded).
    pub limit: u64,
    /// Bytes physically allocated across all slots.
    pub allocated: u64,
    /// Bytes counted (committed, including minimums) across all accounts.
    pub committed: u64,
    /// Peak `committed` observed since creation.
    pub peak: u64,
    /// Number of slot evictions completed.
    pub evictions: u64,
    /// Number of refused admission or claim requests.
    pub refusals: u64,
}

/// Timing knobs controlling system memory reading cadence and eviction aging.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemoryTimes {
    /// Seconds freed memory takes to appear in OS counters (default `1.5`).
    pub freed_memory_delay: c_double,
    /// Seconds between OS readings for sub-1-GiB requests (default `1.0`).
    pub available_memory_reading_interval: c_double,
    /// Maximum age in seconds before refreshing even after a release (default `5.0`).
    pub available_memory_reading_max_age: c_double,
    /// Seconds recently used root weights stay protected from cache growth (default `30.0`).
    pub keep_recently_used_weights: c_double,
}

/// Linked-list record for host memory allocated through [`memory_host_alloc`].
#[repr(C)]
struct HostAllocation {
    /// Next record in [`Memory::host_allocations`].
    next: *mut HostAllocation,
    /// Allocation base pointer.
    pointer: *mut c_void,
    /// Slot counting this allocation.
    slot: *mut MemorySlot,
    /// Claimed byte count.
    bytes: usize,
}

/// Central controller tracking all model accounts, limits, reserves, and guard-pool policy.
///
/// Allocated with `libc::calloc` during migration so existing C callers using
/// `free(memory)` stay allocator-compatible; contains no Rust heap containers.
#[repr(C)]
pub struct Memory {
    /// Head of the intrusive list of accounts.
    accounts: *mut MemoryAccount,
    /// Head of the intrusive list of slots.
    slots: *mut MemorySlot,
    /// Global limit and usage counters.
    usage: MemoryUsage,
    /// Optional callback fired immediately after one or more slots are evicted.
    eviction_callback: Option<unsafe extern "C" fn(*mut c_void)>,
    /// Argument passed to `eviction_callback`.
    eviction_context: *mut c_void,
    /// Optional platform memory policy owning the file-cache floor and guard pool.
    policy: *mut PlatformMemory,
    /// Last observed process-local compressed byte count.
    last_own_compressed: u64,
    /// Non-zero once `last_own_compressed` holds a baseline.
    has_own_compressed: c_int,
    /// Last observed system VM compressor byte occupancy.
    last_compressor: u64,
    /// Last observed cumulative kernel swap-out page count.
    last_swapouts: u64,
    /// Non-zero once `last_compressor` and `last_swapouts` hold a baseline.
    has_sys_compressor: c_int,
    /// Extra headroom above `reserve + hysteresis` required after a squeeze shed.
    squeeze_backoff: u64,
    /// Fallback counter reader when no platform policy is attached.
    read_counters: Option<unsafe extern "C" fn() -> SystemMemoryCounters>,
    /// Optional reader for counted bytes whose pages are not yet faulted.
    read_unwritten: Option<unsafe extern "C" fn() -> u64>,
    /// Reserve kept free for other programs on the machine.
    reserve: u64,
    /// Kept OS file-cache floor (`u64::MAX` before the first reading).
    kept_file_cache: u64,
    /// Last total usable reading (`free + reclaimable_file + guard_pool`).
    read_bytes: u64,
    /// Immediately free RAM captured during the last reading.
    read_free: FreeBytes,
    /// Guard-pool occupancy captured during the last reading.
    read_occupied: GuardPoolBytes,
    /// Physical `usage.allocated` captured during the last reading.
    read_used: u64,
    /// Unwritten counted bytes captured during the last reading.
    read_pending: u64,
    /// Non-zero when the last system reading observed active pressure, swapouts, or squeeze.
    read_pressured: u8,
    /// Monotonic timestamp of the last OS reading.
    read_at: f64,
    /// Monotonic timestamp of the last slot eviction.
    released_at: f64,
    /// Resolved timing parameters.
    times: MemoryTimes,
    /// Intrusive list of `memory_host_alloc` records.
    host_allocations: *mut HostAllocation,
    /// Mutex guarding `host_allocations`.
    host_lock: libc::pthread_mutex_t,
    /// Built-in account for unowned shared runtime allocations.
    shared_account: MemoryAccount,
    /// Built-in automatic slot for unowned shared runtime allocations.
    shared: MemorySlot,
}

/// Non-null proof token referencing a model's root backbone [`MemorySlot`].
///
/// Optional host caches require a [`BackboneSlotRef`] so they cannot register as
/// independent root slots.
#[derive(Clone, Copy)]
pub struct BackboneSlotRef {
    /// Non-null pointer to the parent backbone weight slot.
    raw: NonNull<MemorySlot>,
}

impl BackboneSlotRef {
    /// Wraps a non-null backbone [`MemorySlot`] pointer.
    ///
    /// # Safety
    /// `slot` must point to a live, initialized root weight slot that outlives
    /// all dependent slots registered against it.
    pub unsafe fn new(slot: *mut MemorySlot) -> Option<Self> {
        NonNull::new(slot).map(|raw| Self { raw })
    }

    /// Returns the raw parent backbone slot pointer.
    pub const fn as_ptr(self) -> *mut MemorySlot {
        self.raw.as_ptr()
    }
}

/// Keeps the existing charge while a workspace replaces buffers. Deferred frees still
/// count as live payload. Only the amount actually released can fund replacements.
pub(crate) struct WorkspaceResize {
    /// Automatic model slot whose charge stays in place until the resize ends.
    slot: NonNull<MemorySlot>,
    /// Release policy to restore when replacement finishes.
    automatic: c_int,
}

impl WorkspaceResize {
    /// Retains an automatic workspace's charge while its old buffers are released.
    ///
    /// # Safety
    /// A non-null slot must be a live model workspace owned by this engine thread.
    /// It must remain registered and in use until the returned guard drops.
    pub(crate) unsafe fn begin(slot: *mut MemorySlot) -> Option<Self> {
        let slot = NonNull::new(slot)?;
        // SAFETY: The engine owns this slot. Do not borrow it across allocation callbacks.
        unsafe {
            let automatic = (*slot.as_ptr()).automatic;
            if automatic == 0 {
                return None;
            }
            debug_assert!((*slot.as_ptr()).kind == MemoryKind::Model);
            (*slot.as_ptr()).automatic = 0;
            Some(Self { slot, automatic })
        }
    }
}

impl Drop for WorkspaceResize {
    /// Returns unused bytes and restores automatic shrinking on future releases.
    fn drop(&mut self) {
        // SAFETY: The caller keeps the slot registered throughout the resize.
        unsafe {
            (*self.slot.as_ptr()).automatic = self.automatic;
            memory_shrink(self.slot.as_ptr());
        }
    }
}

/// Live [`AccountAdmission`] adapter backed by a model's [`MemoryAccount`].
pub struct MemoryAccountAdmission {
    /// Non-null account whose minimum reservation is adjusted during loads and passes.
    account: NonNull<MemoryAccount>,
}

impl MemoryAccountAdmission {
    /// Wraps a live [`MemoryAccount`] for [`crate::traits::EngineModel`] admission calls.
    ///
    /// # Safety
    /// `account` must point to a live, initialized [`MemoryAccount`] for the
    /// lifetime of the returned adapter.
    pub unsafe fn new(account: *mut MemoryAccount) -> Option<Self> {
        NonNull::new(account).map(|account| Self { account })
    }
}

impl AccountAdmission for MemoryAccountAdmission {
    fn set_minimum(&mut self, bytes: ModelBytes, mode: AdmissionMode) -> bool {
        let raw_mode = match mode {
            AdmissionMode::Required => MemoryAdmission::Required,
            AdmissionMode::Cache => MemoryAdmission::Cache,
            AdmissionMode::Speculative => MemoryAdmission::Speculative,
            AdmissionMode::Workspace => MemoryAdmission::Workspace,
        };
        // SAFETY: `self.account` points to a live `MemoryAccount`.
        unsafe { memory_set_minimum(self.account.as_ptr(), bytes.get(), raw_mode) != 0 }
    }

    fn wait_for_minimum(&mut self, bytes: ModelBytes) -> bool {
        // SAFETY: `self.account` points to a live `MemoryAccount`.
        unsafe { memory_wait_for_minimum(self.account.as_ptr(), bytes.get()) != 0 }
    }

    fn shutdown_requested(&self) -> bool {
        is_shutdown_requested()
    }

    fn current_minimum(&self) -> Option<ModelBytes> {
        // SAFETY: `self.account` points to a live `MemoryAccount`.
        Some(ModelBytes::new(unsafe { (*self.account.as_ptr()).minimum }))
    }
}

/// Owned, sector-aligned host buffer whose bytes are admitted, guard-released,
/// and automatically released back to its [`MemorySlot`] on drop.
///
/// The constructor is private so callers cannot forge an uncounted host buffer
/// or pass an unpadded logical length instead of [`AlignedIoBytes`].
pub struct ClaimedHostBuf {
    /// Base pointer aligned to [`IO_SECTOR_BYTES`].
    ptr: NonNull<u8>,
    /// Exact sector-padded byte count claimed in `slot`.
    capacity: AlignedIoBytes,
    /// Non-null pointer to the owning slot; `slot` must outlive this buffer.
    slot: *mut MemorySlot,
}

impl ClaimedHostBuf {
    /// Claims `capacity` in `slot` (synchronously releasing guard-pool chunks
    /// when free RAM falls below reserve) and returns a zeroed sector-aligned
    /// host buffer, or `None` if admission or allocation fails.
    ///
    /// # Safety
    /// `slot` must be initialized inside a live [`Memory`] and must remain at a
    /// stable address until the returned [`ClaimedHostBuf`] is dropped.
    pub unsafe fn alloc(
        slot: *mut MemorySlot,
        capacity: AlignedIoBytes,
        mode: MemoryAdmission,
    ) -> Option<Self> {
        if slot.is_null() {
            return None;
        }
        // SAFETY: Caller guarantees `slot` belongs to a live `Memory`.
        if unsafe { memory_claim(slot, capacity.get(), mode) } == 0 {
            return None;
        }
        let alloc_size = usize::try_from(capacity.get()).ok()?.max(1);
        let align = usize::try_from(IO_SECTOR_BYTES).ok()?;
        let layout = Layout::from_size_align(alloc_size, align).ok()?;
        // SAFETY: `layout` has non-zero size and power-of-two sector alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        match NonNull::new(raw) {
            Some(ptr) => Some(Self {
                ptr,
                capacity,
                slot,
            }),
            None => {
                // SAFETY: Release the claim we just acquired before returning `None`.
                unsafe { memory_release(slot, capacity.get()) };
                None
            }
        }
    }

    /// Claims `capacity` in a backbone-dependent optional cache slot using
    /// `MemoryAdmission::Speculative`, refusing unattached root slots and active
    /// memory pressure or swap-out growth.
    ///
    /// # Safety
    /// `slot` must be initialized inside a live [`Memory`] and outlive the returned buffer.
    pub unsafe fn alloc_optional(slot: *mut MemorySlot, capacity: AlignedIoBytes) -> Option<Self> {
        // SAFETY: Checks non-null before reading `dependency` and delegating to `alloc`.
        unsafe {
            if slot.is_null() || (*slot).dependency.is_null() {
                return None;
            }
            Self::alloc(slot, capacity, MemoryAdmission::Speculative)
        }
    }

    /// Returns the claimed sector-padded capacity.
    pub const fn capacity(&self) -> AlignedIoBytes {
        self.capacity
    }

    /// Returns the buffer's contents as an immutable byte slice.
    pub fn as_slice(&self) -> &[u8] {
        let len = self.capacity.get() as usize;
        // SAFETY: `self.ptr` points to `len` initialized writable bytes for `&self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }

    /// Returns the buffer's contents as a mutable byte slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.capacity.get() as usize;
        // SAFETY: `self.ptr` points to `len` initialized writable bytes owned exclusively.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }

    /// Returns the immutable base pointer aligned to [`IO_SECTOR_BYTES`].
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns the mutable base pointer aligned to [`IO_SECTOR_BYTES`].
    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for ClaimedHostBuf {
    fn drop(&mut self) {
        let alloc_size = (self.capacity.get() as usize).max(1);
        let align = IO_SECTOR_BYTES as usize;
        if let Ok(layout) = Layout::from_size_align(alloc_size, align) {
            // SAFETY: `self.ptr` was allocated with this exact `layout` in `alloc`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
        // SAFETY: `self.slot` outlives `self` per `ClaimedHostBuf::alloc`.
        unsafe { memory_release(self.slot, self.capacity.get()) };
    }
}

/// Optional host-memory shard that clears its allocation and releases memory on eviction.
#[derive(Default)]
pub struct EvictableHostShard {
    /// Resident claimed buffer, or `None` when evicted/empty.
    buf: Option<ClaimedHostBuf>,
}

impl EvictableHostShard {
    /// Creates an empty non-resident host shard.
    pub const fn empty() -> Self {
        Self { buf: None }
    }

    /// Returns whether the shard currently holds a resident buffer.
    pub const fn is_resident(&self) -> bool {
        self.buf.is_some()
    }

    /// Returns the claimed byte size currently held (`0` when empty).
    pub const fn bytes(&self) -> AlignedIoBytes {
        match &self.buf {
            Some(b) => b.capacity(),
            None => AlignedIoBytes::round_up_sector(crate::bytes::LogicalBytes::new(0)),
        }
    }

    /// Installs a newly claimed buffer, dropping and releasing any prior one first.
    pub fn replace(&mut self, next: ClaimedHostBuf) {
        self.buf = None;
        self.buf = Some(next);
    }

    /// Borrows the resident buffer if present.
    pub fn get(&self) -> Option<&ClaimedHostBuf> {
        self.buf.as_ref()
    }

    /// Mutably borrows the resident buffer if present.
    pub fn get_mut(&mut self) -> Option<&mut ClaimedHostBuf> {
        self.buf.as_mut()
    }

    /// Evicts the resident buffer, releasing its claimed bytes immediately.
    pub fn evict(&mut self) {
        self.buf = None;
    }
}

/// Formats a nullable C string pointer for diagnostic messages.
unsafe fn cstr_display<'a>(ptr_val: *const c_char) -> std::borrow::Cow<'a, str> {
    if ptr_val.is_null() {
        std::borrow::Cow::Borrowed("(unnamed)")
    } else {
        // SAFETY: Caller provides a valid NUL-terminated string pointer.
        unsafe { CStr::from_ptr(ptr_val) }.to_string_lossy()
    }
}

/// Returns whether `memory` has a platform policy or raw counter reader attached.
const fn has_system_source(memory: &Memory) -> bool {
    !memory.policy.is_null() || memory.read_counters.is_some()
}

/// Returns `ReserveBytes` wrapped from `memory.reserve`.
const fn reserve_bytes(memory: &Memory) -> ReserveBytes {
    ReserveBytes::new(memory.reserve)
}

/// Computes external available bytes from raw counters, lowering `kept_file_cache`
/// whenever the kernel drains file cache below the current floor.
fn available_in(memory: &mut Memory, c: SystemMemoryCounters) -> u64 {
    if c.file < memory.kept_file_cache {
        memory.kept_file_cache = c.file;
    }
    let kept = KeptFileCacheBytes::new(memory.kept_file_cache);
    let reclaimable = FileCacheBytes::new(c.file).reclaimable_above(kept);
    ExternalAvailableBytes::new(FreeBytes::new(c.free), reclaimable).get()
}

/// Reads total usable memory (`free + reclaimable_file + guard_pool`) via the
/// attached platform policy or fallback counter reader.
unsafe fn read_usable(memory: *mut Memory, out: Option<&mut PlatformMemoryState>) -> u64 {
    // SAFETY: Uses raw `*mut Memory` because reader/policy callbacks may call `memory_usage`.
    unsafe {
        if !(*memory).policy.is_null() {
            let s = platform_memory_read((*memory).policy);
            (*memory).kept_file_cache = s.file_cache_kept;
            let usable = s.available.saturating_add(s.occupied);
            if let Some(dst) = out {
                *dst = s;
            }
            return usable;
        }
        let (c, avail) = match (*memory).read_counters {
            Some(reader) => {
                let c = reader();
                let a = available_in(&mut *memory, c);
                (c, a)
            }
            None => (SystemMemoryCounters::default(), 0),
        };
        if let Some(dst) = out {
            *dst = PlatformMemoryState {
                total: c.total,
                free: c.free,
                file_cache: c.file,
                file_cache_kept: kept_file_cache(&*memory),
                available: avail,
                occupied: 0,
                compressor: c.compressor,
                process_compressed: 0,
                swapouts: c.swapouts,
                compressions: c.compressions,
                pressure: SystemMemoryPressure::Normal,
            };
        }
        avail
    }
}

/// Refreshes the cached system reading when elapsed time, request size, or `force` warrants it.
unsafe fn refresh_system_reading_mode(memory: *mut Memory, adding: u64, force: bool) {
    // SAFETY: Uses raw `*mut Memory` across reader and unwritten callbacks.
    unsafe {
        let t = clock_now();
        let times = (*memory).times;
        let should_read = force
            || ((t - (*memory).released_at >= times.freed_memory_delay
                || t - (*memory).read_at >= times.available_memory_reading_max_age)
                && (adding >= IMMEDIATE_READ_THRESHOLD
                    || t - (*memory).read_at >= times.available_memory_reading_interval));
        if should_read {
            let mut state = PlatformMemoryState::default();
            let mut usable = read_usable(memory, Some(&mut state));
            let mut active_squeeze = false;
            if !(*memory).policy.is_null() {
                let comp_delta = own_compressed_growth(&mut *memory, state.process_compressed);
                let freed = yield_guard_pool(
                    &mut *memory,
                    &state,
                    comp_delta,
                    None,
                    Some(&mut active_squeeze),
                );
                if freed > 0 {
                    usable = read_usable(memory, Some(&mut state));
                }
            }
            (*memory).read_bytes = usable;
            (*memory).read_free = FreeBytes::new(state.free);
            (*memory).read_occupied = GuardPoolBytes::new(state.occupied);
            (*memory).read_used = (*memory).usage.allocated;
            (*memory).read_pressured = u8::from(active_squeeze);
            (*memory).read_at = t;
            (*memory).read_pending = match (*memory).read_unwritten {
                Some(reader) => reader(),
                None => 0,
            };
        }
    }
}

/// Refreshes the cached system reading when elapsed time or request size warrants it.
unsafe fn refresh_system_reading(memory: *mut Memory, adding: u64) {
    // SAFETY: Caller supplies a live `Memory`.
    unsafe { refresh_system_reading_mode(memory, adding, false) };
}

/// Returns estimated total usable memory adjusted for allocations since the last reading.
const fn estimated_usable(memory: &Memory) -> u64 {
    let used = memory.usage.allocated;
    let adjusted = if used >= memory.read_used {
        memory.read_bytes.saturating_sub(used - memory.read_used)
    } else {
        memory.read_bytes.saturating_add(memory.read_used - used)
    };
    adjusted.saturating_sub(memory.read_pending)
}

/// Returns estimated immediately free physical RAM adjusted for both physical
/// allocations and synchronous guard-pool releases since the last reading.
const fn estimated_free(memory: &Memory, current_occupied: GuardPoolBytes) -> FreeBytes {
    let used = memory.usage.allocated;
    let mut free = if used >= memory.read_used {
        memory.read_free.saturating_sub_raw(used - memory.read_used)
    } else {
        memory.read_free.saturating_add_raw(memory.read_used - used)
    };
    if memory.read_occupied.get() >= current_occupied.get() {
        free = free.saturating_add_raw(memory.read_occupied.get() - current_occupied.get());
    } else {
        free = free.saturating_sub_raw(current_occupied.get() - memory.read_occupied.get());
    }
    free.saturating_sub_raw(memory.read_pending)
}

/// Returns available memory for admission after subtracting unallocated promises.
unsafe fn available(memory: *mut Memory, adding: u64) -> u64 {
    // SAFETY: Refreshes reading from valid policy/reader.
    unsafe {
        refresh_system_reading(memory, adding);
        let promised = (*memory)
            .usage
            .committed
            .saturating_sub((*memory).usage.allocated);
        estimated_usable(&*memory).saturating_sub(promised)
    }
}

/// Returns how many bytes adding `bytes` would dip below `memory.reserve`.
unsafe fn shortage(memory: *mut Memory, bytes: u64) -> u64 {
    // SAFETY: Valid `memory` pointer.
    unsafe {
        if !has_system_source(&*memory) || bytes == 0 {
            return 0;
        }
        let a = available(memory, bytes);
        let room = reserve_bytes(&*memory).room_in_total(a);
        bytes.saturating_sub(room)
    }
}

/// Returns the kept file-cache floor, or `0` before the first reading.
const fn kept_file_cache(memory: &Memory) -> u64 {
    if memory.kept_file_cache == u64::MAX {
        0
    } else {
        memory.kept_file_cache
    }
}

/// Returns the counted bytes of `account`: `max(model_bytes, minimum) + state_bytes`.
const fn counted(account: &MemoryAccount) -> u64 {
    let model = account.bytes - account.state_bytes;
    let floor = if model > account.minimum {
        model
    } else {
        account.minimum
    };
    floor + account.state_bytes
}

/// Updates `slot.bytes` and propagates deltas to its account, role total, and global usage.
unsafe fn change(slot: *mut MemorySlot, bytes: u64) {
    // SAFETY: `slot`, its `account`, and `account.memory` are live and linked.
    unsafe {
        let account = &mut *(*slot).account;
        let usage = &mut (*account.memory).usage;
        let old = (*slot).bytes;
        let before = counted(account);
        if (*slot).kind == MemoryKind::State {
            account.state_bytes = account.state_bytes - old + bytes;
        }
        let r = (*slot).role.index();
        account.role_bytes[r] = account.role_bytes[r] - old + bytes;
        account.bytes = account.bytes - old + bytes;
        (*slot).bytes = bytes;
        usage.committed = usage.committed - before + counted(account);
        if usage.committed > usage.peak {
            usage.peak = usage.committed;
        }
    }
}

/// Returns the guard-pool shed size for a compression delta, clamped up to `hyst`.
const fn squeeze_shed_bytes(delta: u64, hyst: u64) -> u64 {
    let shed = delta.saturating_mul(COMPRESSED_SHED_MULTIPLIER);
    if shed < hyst { hyst } else { shed }
}

/// Raises both the attached policy's floor and `memory.kept_file_cache` to at least `bytes`.
unsafe fn raise_kept_file_cache(memory: &mut Memory, bytes: u64) {
    // SAFETY: Caller invokes only when `memory.policy` is non-null.
    unsafe { platform_memory_raise_file_cache_floor(memory.policy, bytes) };
    if memory.kept_file_cache == u64::MAX || bytes > memory.kept_file_cache {
        memory.kept_file_cache = bytes;
    }
}

/// Adds `bytes` to `memory.squeeze_backoff`, capped at `max(reserve, 2 GiB)`.
const fn bump_squeeze_backoff(memory: &mut Memory, bytes: u64) {
    let cap = if memory.reserve > MIN_SQUEEZE_BACKOFF_CAP {
        memory.reserve
    } else {
        MIN_SQUEEZE_BACKOFF_CAP
    };
    let next = memory.squeeze_backoff.saturating_add(bytes);
    memory.squeeze_backoff = if next > cap { cap } else { next };
}

/// Returns process-local compression growth since the previous observation and updates baseline.
const fn own_compressed_growth(memory: &mut Memory, current: u64) -> u64 {
    let delta = if memory.has_own_compressed != 0 && current > memory.last_own_compressed {
        current - memory.last_own_compressed
    } else {
        0
    };
    memory.last_own_compressed = current;
    memory.has_own_compressed = 1;
    delta
}

/// Updates system compressor and swap-out baselines and returns `(compressor_delta, swap_grew)`.
const fn observe_system_compressor(memory: &mut Memory, s: &PlatformMemoryState) -> (u64, bool) {
    let comp_delta = if memory.has_sys_compressor != 0 && s.compressor > memory.last_compressor {
        s.compressor - memory.last_compressor
    } else {
        0
    };
    let swap_grew = memory.has_sys_compressor != 0 && s.swapouts > memory.last_swapouts;
    memory.last_compressor = s.compressor;
    memory.last_swapouts = s.swapouts;
    memory.has_sys_compressor = 1;
    (comp_delta, swap_grew)
}

/// Releases guard-pool bytes required by OS pressure, local compression growth,
/// swap-out growth, low free RAM under heavy compression, or availability below reserve.
unsafe fn yield_guard_pool(
    memory: &mut Memory,
    s: &PlatformMemoryState,
    comp_delta: u64,
    pressured: Option<&mut bool>,
    active_squeeze: Option<&mut bool>,
) -> u64 {
    let (sys_comp_delta, swap_grew) = observe_system_compressor(memory, s);
    let comp_squeezed = comp_delta >= OWN_COMPRESSED_DELTA;
    let compressor_high = s.total > 0 && s.compressor >= s.total / HIGH_COMPRESSOR_SHARE_DENOM;
    let low_free_squeeze = s.free < LOW_FREE_YIELD_BYTES
        && (compressor_high || sys_comp_delta >= OWN_COMPRESSED_DELTA || swap_grew);
    let squeezed = comp_squeezed || low_free_squeeze || swap_grew;
    let active = s.pressure >= SystemMemoryPressure::Warning || squeezed;
    if let Some(flag) = active_squeeze {
        *flag = active;
    }
    if let Some(flag) = pressured {
        *flag = active || compressor_high;
    }

    let mut ext_avail = s.available;
    if squeezed {
        // SAFETY: Called only when `memory.policy` is non-null.
        unsafe { raise_kept_file_cache(memory, s.file_cache) };
        ext_avail = s.free;
    }
    if s.occupied == 0 {
        return 0;
    }

    let mut shed = 0u64;
    if s.pressure >= SystemMemoryPressure::Warning {
        shed = s.occupied;
    } else {
        if ext_avail < memory.reserve {
            shed = memory.reserve - ext_avail;
        }
        if squeezed {
            let mut delta = if comp_squeezed { comp_delta } else { 0 };
            if low_free_squeeze && sys_comp_delta > delta {
                delta = sys_comp_delta;
            }
            // SAFETY: `memory.policy` is non-null.
            let hyst = unsafe { platform_memory_hysteresis_bytes(memory.policy) };
            let squeeze_shed = squeeze_shed_bytes(delta, hyst);
            if squeeze_shed > shed {
                shed = squeeze_shed;
            }
        }
    }
    if shed == 0 {
        return 0;
    }
    let drop_bytes = shed.min(s.occupied);
    // SAFETY: `memory.policy` is non-null.
    let freed = unsafe { platform_memory_release_occupied(memory.policy, drop_bytes) };
    if freed > 0 {
        memory.read_at = LONG_AGO;
        if squeezed {
            bump_squeeze_backoff(memory, freed);
        }
    }
    freed
}

/// Returns whether `slot` appears in the `wanted` slice.
fn is_requested(slot: *mut MemorySlot, wanted: &[*mut MemorySlot]) -> bool {
    wanted.contains(&slot)
}

/// Returns whether `slot` currently has any child slot holding non-zero bytes.
unsafe fn has_children(slot: *mut MemorySlot) -> bool {
    // SAFETY: Traverses intrusive sibling list of valid `MemorySlot` pointers.
    unsafe {
        let mut child = (*slot).children;
        while !child.is_null() {
            if (*child).bytes > 0 {
                return true;
            }
            child = (*child).sibling;
        }
    }
    false
}

/// Returns whether `slot` is idle and eligible for eviction under `mode` and `needed`.
unsafe fn is_evictable(
    slot: *mut MemorySlot,
    wanted: &[*mut MemorySlot],
    mode: MemoryAdmission,
    needed: bool,
) -> bool {
    // SAFETY: Caller traverses live slots owned by one `Memory`.
    unsafe {
        let s = &*slot;
        let account = &*s.account;
        if s.bytes == 0
            || s.evict.is_none()
            || s.pins != 0
            || account.admitting != 0
            || is_requested(slot, wanted)
        {
            return false;
        }
        if let Some(can_evict) = s.can_evict
            && can_evict(s.context, c_int::from(needed)) == 0
        {
            return false;
        }
        if s.kind == MemoryKind::State && account.bytes > account.state_bytes {
            return false;
        }
        match mode {
            MemoryAdmission::Speculative => return false,
            MemoryAdmission::Workspace if s.dependency.is_null() => return false,
            MemoryAdmission::Cache => {
                if account.minimum != 0 {
                    return false;
                }
                for &w in wanted {
                    if (*w).account == s.account {
                        return false;
                    }
                }
                if s.dependency.is_null()
                    && clock_now() - s.touched < (*account.memory).times.keep_recently_used_weights
                {
                    return false;
                }
            }
            MemoryAdmission::Required | MemoryAdmission::Workspace => {}
        }
        let mut child = s.children;
        while !child.is_null() {
            if (*child).bytes > 0 && !is_evictable(child, wanted, mode, needed) {
                return false;
            }
            child = (*child).sibling;
        }
        true
    }
}

/// Computes `account`'s bytes of `kind` if `wanted` slots move to `sizes` (`u64::MAX` on overflow).
unsafe fn proposed_bytes(
    account: *const MemoryAccount,
    kind: MemoryKind,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
) -> u64 {
    // SAFETY: Reads valid `account` and `wanted` slot pointers.
    unsafe {
        let acc = &*account;
        let mut proposed = if kind == MemoryKind::State {
            acc.state_bytes
        } else {
            acc.bytes - acc.state_bytes
        };
        for (&w, &sz) in wanted.iter().zip(sizes.iter()) {
            let ws = &*w;
            if core::ptr::eq(ws.account, account) && ws.kind == kind {
                let bytes = sz.max(ws.payload);
                if bytes > ws.bytes && u64::MAX - proposed < bytes - ws.bytes {
                    return u64::MAX;
                }
                proposed = proposed - ws.bytes + bytes;
            }
        }
        proposed
    }
}

/// Computes `account`'s counted total if `wanted` slots move to `sizes` (`u64::MAX` on overflow).
unsafe fn proposed_count(
    account: *const MemoryAccount,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
) -> u64 {
    // SAFETY: Delegates to `proposed_bytes` on valid pointers.
    unsafe {
        let model = proposed_bytes(account, MemoryKind::Model, wanted, sizes);
        let state = proposed_bytes(account, MemoryKind::State, wanted, sizes);
        if model == u64::MAX || state == u64::MAX {
            return u64::MAX;
        }
        let floor = model.max((*account).minimum);
        floor.saturating_add(state)
    }
}

/// Computes total global counted growth if `wanted` slots move to `sizes`.
unsafe fn growth(memory: &Memory, wanted: &[*mut MemorySlot], sizes: &[u64]) -> u64 {
    let mut extra = 0u64;
    let mut a = memory.accounts;
    // SAFETY: Walks live intrusive account list.
    unsafe {
        while !a.is_null() {
            let after = proposed_count(a, wanted, sizes);
            if after == u64::MAX {
                return u64::MAX;
            }
            let cur = counted(&*a);
            if after > cur {
                match extra.checked_add(after - cur) {
                    Some(sum) => extra = sum,
                    None => return u64::MAX,
                }
            }
            a = (*a).next;
        }
    }
    extra
}

/// Returns how many bytes `account` exceeds its own limit at `sizes` (`u64::MAX` on overflow).
unsafe fn over_own_limit(
    account: *const MemoryAccount,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
) -> u64 {
    // SAFETY: Valid account and slot pointers.
    unsafe {
        let after = proposed_count(account, wanted, sizes);
        if after == u64::MAX {
            return u64::MAX;
        }
        after.saturating_sub((*account).limit)
    }
}

/// Returns the maximum counted reduction achievable by evicting `kind` slots of `account`.
unsafe fn reclaim_room(
    account: *const MemoryAccount,
    kind: MemoryKind,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
) -> u64 {
    // SAFETY: Valid account pointer.
    unsafe {
        let acc = &*account;
        if kind == MemoryKind::State {
            return acc.state_bytes;
        }
        let model = acc.bytes - acc.state_bytes;
        let bytes = proposed_bytes(account, MemoryKind::Model, wanted, sizes).max(model);
        bytes.saturating_sub(acc.minimum)
    }
}

/// Returns reclaimable counted bytes for one `(account, kind)` pair under `mode` and `needed`.
unsafe fn reclaimable_of(
    memory: *const Memory,
    account: *const MemoryAccount,
    kind: MemoryKind,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
    mode: MemoryAdmission,
    needed: bool,
) -> u64 {
    let mut possible = 0u64;
    // SAFETY: Walks live intrusive slot list without holding `&Memory` across `can_evict`.
    unsafe {
        let mut s = (*memory).slots;
        while !s.is_null() {
            if core::ptr::eq((*s).account, account)
                && (*s).kind == kind
                && is_evictable(s, wanted, mode, needed)
            {
                possible = possible.saturating_add((*s).bytes);
            }
            s = (*s).next;
        }
        possible.min(reclaim_room(account, kind, wanted, sizes))
    }
}

/// Returns total reclaimable counted bytes within `account`.
unsafe fn reclaimable_in(
    memory: *const Memory,
    account: *const MemoryAccount,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
    mode: MemoryAdmission,
    needed: bool,
) -> u64 {
    // SAFETY: Sums model and state reclaimable counts.
    unsafe {
        reclaimable_of(
            memory,
            account,
            MemoryKind::Model,
            wanted,
            sizes,
            mode,
            needed,
        )
        .saturating_add(reclaimable_of(
            memory,
            account,
            MemoryKind::State,
            wanted,
            sizes,
            mode,
            needed,
        ))
    }
}

/// Returns total reclaimable counted bytes across all accounts in `memory`.
unsafe fn reclaimable_all(
    memory: *const Memory,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
    mode: MemoryAdmission,
    needed: bool,
) -> u64 {
    let mut total = 0u64;
    // SAFETY: Walks live intrusive account list.
    unsafe {
        let mut a = (*memory).accounts;
        while !a.is_null() {
            total = total.saturating_add(reclaimable_in(memory, a, wanted, sizes, mode, needed));
            a = (*a).next;
        }
    }
    total
}

/// Returns whether `extra` bytes fit within `usage.limit`.
const fn fits(usage: &MemoryUsage, extra: u64) -> bool {
    usage.committed <= usage.limit && extra <= usage.limit - usage.committed
}

/// Returns bytes exceeding `usage.limit` when adding `extra` (`u64::MAX` if unrecoverable).
const fn over_limit(usage: &MemoryUsage, extra: u64) -> u64 {
    if fits(usage, extra) {
        return 0;
    }
    if extra == u64::MAX || usage.committed > usage.limit {
        u64::MAX
    } else {
        extra - (usage.limit - usage.committed)
    }
}

/// Selects the next leaf idle slot to evict for `need` bytes using recency-weighted score.
#[allow(clippy::too_many_arguments)]
unsafe fn select_victim(
    memory: *const Memory,
    account_filter: *const MemoryAccount,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
    mode: MemoryAdmission,
    need: u64,
    needed: bool,
) -> *mut MemorySlot {
    let mut best: *mut MemorySlot = ptr::null_mut();
    let mut rank = f64::INFINITY;
    // SAFETY: Walks live intrusive slot list without holding `&Memory` across `can_evict`.
    unsafe {
        let mut s = (*memory).slots;
        while !s.is_null() {
            if (!account_filter.is_null() && !core::ptr::eq((*s).account, account_filter))
                || !is_evictable(s, wanted, mode, needed)
                || has_children(s)
            {
                s = (*s).next;
                continue;
            }
            let mut useful = reclaim_room((*s).account, (*s).kind, wanted, sizes);
            if useful == 0 {
                s = (*s).next;
                continue;
            }
            useful = useful.min((*s).bytes).min(need);
            let age = (clock_now() - (*s).touched).max(0.0);
            let score = (-age / (*memory).times.keep_recently_used_weights).exp()
                * ((*s).bytes as f64)
                / (useful as f64);
            if best.is_null() || score < rank {
                best = s;
                rank = score;
            }
            s = (*s).next;
        }
    }
    best
}

/// Evicts one slot and returns the counted bytes removed from `usage.committed`.
unsafe fn evict_slot(slot: *mut MemorySlot) -> u64 {
    // SAFETY: Uses raw `*mut Memory` because `slot.evict` re-enters `memory_release`.
    unsafe {
        let memory = (*(*slot).account).memory;
        let before = (*memory).usage.committed;
        let Some(evict) = (*slot).evict else {
            die_msg("memory slot without eviction callback selected");
        };
        evict((*slot).context);
        if (*slot).payload != 0 {
            die_msg("memory eviction retained its payload");
        }
        change(slot, 0);
        (*slot).ready.store(0, Ordering::Release);
        (*memory).usage.evictions += 1;
        (*memory).released_at = clock_now();
        before - (*memory).usage.committed
    }
}

/// Reserves the requested sizes and records any new payload before the eviction callback.
unsafe fn admit(
    memory: *mut Memory,
    wanted: &[*mut MemorySlot],
    sizes: &[u64],
    mode: MemoryAdmission,
    record_claim: impl FnOnce(),
) -> bool {
    // SAFETY: Uses raw `*mut Memory` across all `evict` / `can_evict` / counter callbacks.
    unsafe {
        let mut extra = growth(&*memory, wanted, sizes);
        if mode == MemoryAdmission::Speculative && !(*memory).policy.is_null() {
            refresh_system_reading_mode(memory, extra, true);
            if (*memory).read_pressured != 0 {
                (*memory).usage.refusals += 1;
                return false;
            }
        }
        let probe = if mode == MemoryAdmission::Speculative && extra <= u64::MAX / 2 {
            2 * extra
        } else {
            extra
        };
        let short_by = if extra == u64::MAX {
            0
        } else {
            shortage(memory, probe)
        };
        let mut over = over_limit(&(*memory).usage, extra);
        let need = over.max(short_by);
        if mode == MemoryAdmission::Speculative && need > 0 {
            (*memory).usage.refusals += 1;
            return false;
        }
        let needed = mode == MemoryAdmission::Required
            && need > 0
            && need != u64::MAX
            && need > reclaimable_all(memory, wanted, sizes, mode, false);
        if need > 0
            && (need == u64::MAX || need > reclaimable_all(memory, wanted, sizes, mode, needed))
        {
            if short_by > 0 {
                let allocated = (*memory).usage.allocated;
                let committed = (*memory).usage.committed;
                let since = allocated as f64 - (*memory).read_used as f64;
                let promised = committed.saturating_sub(allocated);
                let name = cstr_display((*wanted[0]).name);
                say_msg(&format!(
                    "memory: {name}: refused {:.2} GiB: {:.2} GiB short of the {:.1} GiB \
                     reserve (read {:.2} GiB available {:.1} s ago; since then {:+.2} GiB \
                     used; {:.2} GiB not written; {:.2} GiB promised)",
                    extra as f64 / GIB_F,
                    short_by as f64 / GIB_F,
                    (*memory).reserve as f64 / GIB_F,
                    (*memory).read_bytes as f64 / GIB_F,
                    clock_now() - (*memory).read_at,
                    since / GIB_F,
                    (*memory).read_pending as f64 / GIB_F,
                    promised as f64 / GIB_F
                ));
            }
            (*memory).usage.refusals += 1;
            return false;
        }

        // Verify each account can stay within its own limit using its own slots.
        let mut a = (*memory).accounts;
        while !a.is_null() {
            let own = over_own_limit(a, wanted, sizes);
            if own > 0 {
                let own_needed = mode == MemoryAdmission::Required
                    && own != u64::MAX
                    && own > reclaimable_in(memory, a, wanted, sizes, mode, false);
                if own == u64::MAX
                    || own > reclaimable_in(memory, a, wanted, sizes, mode, own_needed)
                {
                    if mode == MemoryAdmission::Required && own != u64::MAX {
                        let slot_name = cstr_display((*wanted[0]).name);
                        let acc_name = cstr_display((*a).name);
                        say_msg(&format!(
                            "memory: {slot_name}: refused: {:.2} GiB over the {:.1} GiB limit of {acc_name}",
                            own as f64 / GIB_F,
                            (*a).limit as f64 / GIB_F
                        ));
                    }
                    (*memory).usage.refusals += 1;
                    return false;
                }
            }
            a = (*a).next;
        }

        let mut freed = 0u64;
        let mut taken = 0u32;
        let target = (*memory).usage.committed + extra - short_by;

        // First evict each account's own slots down to its own limit.
        let mut a = (*memory).accounts;
        while !a.is_null() {
            loop {
                let own = over_own_limit(a, wanted, sizes);
                if own == 0 {
                    break;
                }
                let mut best = select_victim(memory, a, wanted, sizes, mode, own, false);
                if best.is_null() && mode == MemoryAdmission::Required {
                    best = select_victim(memory, a, wanted, sizes, mode, own, true);
                }
                if best.is_null() {
                    die_msg("memory reservation changed during eviction");
                }
                freed += evict_slot(best);
                taken += 1;
            }
            a = (*a).next;
        }

        extra = growth(&*memory, wanted, sizes);
        loop {
            over = over_limit(&(*memory).usage, extra);
            let total = (*memory).usage.committed + extra;
            let left = total.saturating_sub(target);
            if over == 0 && left == 0 {
                break;
            }
            let want = over.max(left);
            let mut best = select_victim(memory, ptr::null(), wanted, sizes, mode, want, false);
            if best.is_null() && needed {
                best = select_victim(memory, ptr::null(), wanted, sizes, mode, want, true);
            }
            if best.is_null() {
                die_msg("memory reservation changed during eviction");
            }
            freed += evict_slot(best);
            taken += 1;
            extra = growth(&*memory, wanted, sizes);
        }

        if short_by > 0 && freed >= LOGGED_EVICTION {
            let slot_name = cstr_display((*wanted[0]).name);
            say_msg(&format!(
                "memory: {slot_name}: adding {:.2} GiB, {:.2} GiB short of the {:.1} GiB reserve \
                 (reading {:.1} s old): evicted {taken} slots, {:.2} GiB",
                extra as f64 / GIB_F,
                short_by as f64 / GIB_F,
                (*memory).reserve as f64 / GIB_F,
                clock_now() - (*memory).read_at,
                freed as f64 / GIB_F
            ));
        }

        for (&w, &sz) in wanted.iter().zip(sizes.iter()) {
            change(w, sz.max((*w).payload));
        }
        // The callback can free an older buffer in the same slot. Automatic
        // slots shrink to their live payload, which must include the new claim.
        record_claim();
        if taken != 0
            && let Some(cb) = (*memory).eviction_callback
        {
            cb((*memory).eviction_context);
        }
        true
    }
}

/// Retries `attempt` while failed attempts observe strictly growing usable memory.
unsafe fn retry_while_memory_returns(
    memory: *mut Memory,
    mut attempt: impl FnMut() -> bool,
) -> bool {
    // SAFETY: Uses raw `*mut Memory` because `attempt` mutates `memory`.
    unsafe {
        let mut seen = if has_system_source(&*memory) {
            read_usable(memory, None)
        } else {
            0
        };
        while !attempt() {
            if !has_system_source(&*memory) || is_shutdown_requested() {
                return false;
            }
            clock_sleep((*memory).times.freed_memory_delay);
            let now_available = read_usable(memory, None);
            if now_available <= seen {
                return false;
            }
            seen = now_available;
            (*memory).read_at = LONG_AGO;
        }
        true
    }
}

/// Returns whether `slot` is an idle state slot that may be evicted for another state.
unsafe fn is_idle_state(slot: *mut MemorySlot) -> bool {
    // SAFETY: Reads fields through raw pointer across `can_evict`.
    unsafe {
        if (*slot).kind != MemoryKind::State
            || (*slot).bytes == 0
            || (*slot).evict.is_none()
            || (*slot).pins != 0
            || has_children(slot)
        {
            return false;
        }
        match (*slot).can_evict {
            Some(cb) => cb((*slot).context, 0) != 0,
            None => true,
        }
    }
}

/// Evicts oldest idle state slots inside `slot.account` when growing a state slot
/// would exceed the account's own limit even after evicting idle model memory.
unsafe fn make_state_room(slot: *mut MemorySlot, bytes: u64, mode: MemoryAdmission) -> bool {
    // SAFETY: Uses raw `*mut Memory` because `evict_slot` re-enters `memory_release`.
    unsafe {
        let account = (*slot).account;
        let memory = (*account).memory;
        let size = (*slot).payload + bytes;
        let wanted = [slot];
        let sizes = [size];
        let over = over_own_limit(account, &wanted, &sizes);
        if over == 0 {
            return true;
        }
        if over == u64::MAX {
            return false;
        }
        let model = reclaimable_of(
            memory,
            account,
            MemoryKind::Model,
            &wanted,
            &sizes,
            mode,
            false,
        );
        if over <= model {
            return true;
        }
        let mut idle = 0u64;
        let mut s = (*memory).slots;
        while !s.is_null() {
            if (*s).account == account && s != slot && is_idle_state(s) {
                idle = idle.saturating_add((*s).bytes);
            }
            s = (*s).next;
        }
        if over - model > idle {
            return false;
        }
        let mut evicted = false;
        while over_own_limit(account, &wanted, &sizes) > model {
            let mut oldest: *mut MemorySlot = ptr::null_mut();
            let mut s = (*memory).slots;
            while !s.is_null() {
                if (*s).account == account
                    && s != slot
                    && is_idle_state(s)
                    && (oldest.is_null() || (*s).touched < (*oldest).touched)
                {
                    oldest = s;
                }
                s = (*s).next;
            }
            if oldest.is_null() {
                die_msg("state memory changed during eviction");
            }
            evict_slot(oldest);
            evicted = true;
        }
        if evicted && let Some(cb) = (*memory).eviction_callback {
            cb((*memory).eviction_context);
        }
        true
    }
}

/// Synchronously releases guard-pool chunks when physical allocations would
/// push total usage past `usage.limit` or push immediately free physical memory
/// ([`FreeBytes`]) below `memory.reserve`.
unsafe fn release_guard_for_claim(memory: *mut Memory) {
    // SAFETY: Uses raw `*mut Memory` across policy callbacks.
    unsafe {
        let policy = (*memory).policy;
        if policy.is_null() {
            return;
        }
        let occ = GuardPoolBytes::new(platform_memory_occupied_bytes(policy));
        if occ.get() == 0 {
            return;
        }
        let used = (*memory).usage.allocated;
        let limit_room = (*memory).usage.limit.saturating_sub(used);
        let mut need = occ.get().saturating_sub(limit_room);
        if has_system_source(&*memory) {
            let est_free = estimated_free(&*memory, occ);
            let short_by = reserve_bytes(&*memory).shortfall_for_free(est_free);
            if short_by > need {
                need = short_by;
            }
        }
        if need > 0 {
            let _ = platform_memory_release_occupied(policy, need);
        }
    }
}

/// Allocates zeroed host memory already claimed in `slot` and registers it in `host_allocations`.
unsafe fn host_alloc_claimed(slot: *mut MemorySlot, bytes: usize) -> *mut c_void {
    // SAFETY: Allocates via libc `calloc`/`malloc` so `memory_host_free` can call `libc::free`.
    unsafe {
        let pointer = libc::calloc(1, bytes.max(1));
        let record = if pointer.is_null() {
            ptr::null_mut()
        } else {
            libc::malloc(core::mem::size_of::<HostAllocation>()).cast::<HostAllocation>()
        };
        if pointer.is_null() || record.is_null() {
            libc::free(pointer);
            memory_release(slot, bytes as u64);
            return ptr::null_mut();
        }
        let memory = &mut *(*(*slot).account).memory;
        libc::pthread_mutex_lock(&raw mut memory.host_lock);
        *record = HostAllocation {
            next: memory.host_allocations,
            pointer,
            slot,
            bytes,
        };
        memory.host_allocations = record;
        libc::pthread_mutex_unlock(&raw mut memory.host_lock);
        pointer
    }
}

/// Frees a [`Memory`] instance created by [`memory_new`], releasing mutex state.
///
/// # Safety
/// `memory` must be null or returned by [`memory_new`] with no outstanding references.
pub unsafe fn memory_free(memory: *mut Memory) {
    if memory.is_null() {
        return;
    }
    // SAFETY: Destroys `host_lock` and frees the `calloc` allocation.
    unsafe {
        libc::pthread_mutex_destroy(&raw mut (*memory).host_lock);
        libc::free(memory.cast::<c_void>());
    }
}

// ---- Public memory accounting and guard-pool operations ----

/// Allocates and initializes a new [`Memory`] controller with no limit or reserve.
pub extern "C" fn memory_new() -> *mut Memory {
    let size = core::mem::size_of::<Memory>();
    // SAFETY: Allocates zeroed `Memory` with `libc::calloc` so C callers calling `free` stay valid.
    let ptr_mem = unsafe { libc::calloc(1, size).cast::<Memory>() };
    if ptr_mem.is_null() {
        die_msg(&format!("out of memory ({size} bytes)"));
    }
    // SAFETY: `ptr_mem` is uniquely owned and zero-initialized.
    unsafe {
        let m = &mut *ptr_mem;
        m.usage.limit = u64::MAX;
        m.read_at = LONG_AGO;
        m.released_at = LONG_AGO;
        m.kept_file_cache = u64::MAX;
        memory_set_times(ptr_mem, MemoryTimes::default());
        libc::pthread_mutex_init(&raw mut m.host_lock, ptr::null());
        memory_account_init(ptr_mem, &raw mut m.shared_account, c"shared".as_ptr(), 0);
        memory_slot_init(
            &raw mut m.shared,
            &raw mut m.shared_account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"shared runtime".as_ptr(),
            None,
            ptr::null_mut(),
        );
        m.shared.automatic = 1;
    }
    ptr_mem
}

/// Sets the global byte limit for `memory`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_set_limit(memory: *mut Memory, bytes: u64) {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe { (*memory).usage.limit = bytes };
}

/// Updates timing fields on `memory`, replacing non-positive values with defaults.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_set_times(memory: *mut Memory, times: MemoryTimes) {
    let d = MEMORY_DEFAULT_TIMES;
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        (*memory).times = MemoryTimes {
            freed_memory_delay: if times.freed_memory_delay > 0.0 {
                times.freed_memory_delay
            } else {
                d.freed_memory_delay
            },
            available_memory_reading_interval: if times.available_memory_reading_interval > 0.0 {
                times.available_memory_reading_interval
            } else {
                d.available_memory_reading_interval
            },
            available_memory_reading_max_age: if times.available_memory_reading_max_age > 0.0 {
                times.available_memory_reading_max_age
            } else {
                d.available_memory_reading_max_age
            },
            keep_recently_used_weights: if times.keep_recently_used_weights > 0.0 {
                times.keep_recently_used_weights
            } else {
                d.keep_recently_used_weights
            },
        };
    }
}

/// Returns the active resolved timing configuration of `memory`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_times(memory: *const Memory) -> MemoryTimes {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe { (*memory).times }
}

/// Sets the reserve kept free for other programs and optional raw counter/unwritten readers.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_set_reserve(
    memory: *mut Memory,
    bytes: u64,
    reader: Option<unsafe extern "C" fn() -> SystemMemoryCounters>,
    unwritten: Option<unsafe extern "C" fn() -> u64>,
) {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let m = &mut *memory;
        m.reserve = bytes;
        m.read_counters = reader;
        m.read_unwritten = unwritten;
        m.read_at = LONG_AGO;
    }
}

/// Attaches or detaches (`policy == null`) a platform memory policy backend.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_set_policy(memory: *mut Memory, policy: *mut PlatformMemory) {
    // SAFETY: Caller passes a valid `Memory` and either null or a live `PlatformMemory`.
    unsafe {
        let m = &mut *memory;
        m.policy = policy;
        m.last_own_compressed = 0;
        m.has_own_compressed = 0;
        m.last_compressor = 0;
        m.last_swapouts = 0;
        m.has_sys_compressor = 0;
        m.squeeze_backoff = 0;
        m.read_at = LONG_AGO;
    }
}

/// Returns bytes currently held inside the attached platform policy's guard pool.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_occupied(memory: *const Memory) -> u64 {
    if memory.is_null() {
        return 0;
    }
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let policy = (*memory).policy;
        if policy.is_null() {
            0
        } else {
            platform_memory_occupied_bytes(policy)
        }
    }
}

/// Yields guard-pool memory when pressure rises, local compression grows, or availability falls below reserve.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_yield_if_pressured(memory: *mut Memory) -> u64 {
    if memory.is_null() {
        return 0;
    }
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let m = &mut *memory;
        if m.policy.is_null() || platform_memory_occupied_bytes(m.policy) == 0 {
            return 0;
        }
        let s = platform_memory_read(m.policy);
        m.kept_file_cache = s.file_cache_kept;
        let comp_delta = own_compressed_growth(m, s.process_compressed);
        yield_guard_pool(m, &s, comp_delta, None, None)
    }
}

/// Synchronously sheds guard-pool bytes proportional to an observed compression increase.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_yield_compression(memory: *mut Memory, comp_delta: u64) -> u64 {
    if memory.is_null() || comp_delta == 0 {
        return 0;
    }
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let m = &mut *memory;
        if m.policy.is_null() || platform_memory_occupied_bytes(m.policy) == 0 {
            return 0;
        }
        let s = platform_memory_read(m.policy);
        raise_kept_file_cache(m, s.file_cache);
        let hyst = platform_memory_hysteresis_bytes(m.policy);
        let drop_bytes = squeeze_shed_bytes(comp_delta, hyst);
        let freed = platform_memory_release_occupied(m.policy, drop_bytes);
        if freed > 0 {
            m.read_at = LONG_AGO;
            bump_squeeze_backoff(m, freed);
        }
        freed
    }
}

/// Maintains the guard pool: yields under pressure/squeeze or occupies idle headroom above `reserve + hysteresis`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_maintain(memory: *mut Memory, max_grow_bytes: u64) -> u64 {
    if memory.is_null() {
        return 0;
    }
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let m = &mut *memory;
        if m.policy.is_null() {
            return 0;
        }
        let s = platform_memory_read(m.policy);
        m.kept_file_cache = s.file_cache_kept;
        let comp_delta = own_compressed_growth(m, s.process_compressed);
        let mut pressured = false;
        let freed = yield_guard_pool(m, &s, comp_delta, Some(&mut pressured), None);
        if freed > 0 || pressured || s.available < m.reserve {
            return platform_memory_occupied_bytes(m.policy);
        }

        let used = m.usage.allocated;
        let limit_room = m.usage.limit.saturating_sub(used);
        if s.occupied > limit_room {
            let _ = platform_memory_set_occupied(m.policy, limit_room, 0);
            m.read_at = LONG_AGO;
            return platform_memory_occupied_bytes(m.policy);
        }

        if platform_memory_occupy_enabled(m.policy) == 0 {
            return s.occupied;
        }

        let hyst = platform_memory_hysteresis_bytes(m.policy);
        let floor = m
            .reserve
            .saturating_add(hyst.saturating_add(m.squeeze_backoff));
        if s.available > floor {
            let want = s
                .occupied
                .saturating_add(s.available - floor)
                .min(limit_room);
            if want > s.occupied {
                let after = platform_memory_set_occupied(m.policy, want, max_grow_bytes);
                m.read_at = LONG_AGO;
                let after_s = platform_memory_read(m.policy);
                m.kept_file_cache = after_s.file_cache_kept;
                if after_s.file_cache_kept > s.file_cache_kept || after < s.occupied {
                    bump_squeeze_backoff(m, hyst);
                    let after_delta = own_compressed_growth(m, after_s.process_compressed);
                    let _ = yield_guard_pool(m, &after_s, after_delta, None, None);
                } else if after > s.occupied {
                    m.squeeze_backoff /= SQUEEZE_BACKOFF_DECAY_DIV;
                }
            }
        }
        platform_memory_occupied_bytes(m.policy)
    }
}

/// Reads current OS counters and writes total usable bytes (`free + reclaimable_file + guard_pool`) to `*out_available`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_read_system(
    memory: *mut Memory,
    out_available: *mut u64,
) -> SystemMemoryCounters {
    // SAFETY: Caller passes valid `memory` and writable `out_available`.
    unsafe {
        let mut s = PlatformMemoryState::default();
        let usable = read_usable(memory, Some(&mut s));
        if !out_available.is_null() {
            *out_available = if has_system_source(&*memory) {
                usable
            } else {
                0
            };
        }
        SystemMemoryCounters {
            free: s.free,
            file: s.file_cache,
            compressor: s.compressor,
            swapouts: s.swapouts,
            compressions: s.compressions,
            total: s.total,
        }
    }
}

/// Returns the kept OS file-cache floor (`0` before the first reading).
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_kept_file_cache(memory: *const Memory) -> u64 {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe { kept_file_cache(&*memory) }
}

/// Raises the kept file-cache floor when no platform policy owns floor management.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_keep_file_cache(memory: *mut Memory, bytes: u64) {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let m = &mut *memory;
        if !m.policy.is_null() {
            return;
        }
        if m.kept_file_cache == u64::MAX || bytes > m.kept_file_cache {
            m.kept_file_cache = bytes;
            m.read_at = LONG_AGO;
        }
    }
}

/// Returns the maximum bytes models may currently hold within both limit and reserve.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_current_limit(memory: *mut Memory) -> u64 {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        if !has_system_source(&*memory) {
            return (*memory).usage.limit;
        }
        let a = available(memory, 0);
        let room = reserve_bytes(&*memory).room_in_total(a);
        let dynamic = (*memory).usage.committed.saturating_add(room);
        dynamic.min((*memory).usage.limit)
    }
}

/// Returns the static upper bound on model memory (`min(limit, total_ram - reserve)`).
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_ceiling(memory: *mut Memory) -> u64 {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let ceiling = (*memory).usage.limit;
        if !has_system_source(&*memory) {
            return ceiling;
        }
        let mut s = PlatformMemoryState::default();
        let _ = read_usable(memory, Some(&mut s));
        if s.total == 0 {
            return ceiling;
        }
        let room = s.total.saturating_sub((*memory).reserve);
        room.min(ceiling)
    }
}

/// Initializes an empty `account` and prepends it to `memory`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_account_init(
    memory: *mut Memory,
    account: *mut MemoryAccount,
    name: *const c_char,
    limit: u64,
) {
    // SAFETY: Caller provides valid `memory` and stable writable `account`.
    unsafe {
        *account = MemoryAccount {
            memory,
            next: (*memory).accounts,
            name,
            bytes: 0,
            minimum: 0,
            admitting: 0,
            state_bytes: 0,
            role_bytes: [0; MEMORY_ROLE_COUNT],
            limit: if limit != 0 { limit } else { u64::MAX },
        };
        (*memory).accounts = account;
    }
}

/// Initializes an empty `slot` and registers it in `account`'s [`Memory`].
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_slot_init(
    slot: *mut MemorySlot,
    account: *mut MemoryAccount,
    kind: MemoryKind,
    dependency: *mut MemorySlot,
    name: *const c_char,
    evict: Option<unsafe extern "C" fn(*mut c_void)>,
    context: *mut c_void,
) {
    // SAFETY: Caller provides valid `slot`, `account`, and optional `dependency`.
    unsafe {
        let memory = (*account).memory;
        if !dependency.is_null() && (*(*dependency).account).memory != memory {
            let label = cstr_display(name);
            die_msg(&format!("{label}: depends on a slot of another Memory"));
        }
        let role = if kind == MemoryKind::State {
            MemoryRole::State
        } else {
            MemoryRole::Workspace
        };
        *slot = MemorySlot {
            next: (*memory).slots,
            account,
            kind,
            role,
            dependency,
            children: ptr::null_mut(),
            sibling: ptr::null_mut(),
            name,
            bytes: 0,
            payload: 0,
            pins: 0,
            touched: clock_now(),
            automatic: 0,
            ready: AtomicI32::new(0),
            can_evict: None,
            evict,
            context,
        };
        if !dependency.is_null() {
            (*slot).sibling = (*dependency).children;
            (*dependency).children = slot;
        }
        (*memory).slots = slot;
    }
}

/// Changes `slot`'s reporting role, preserving per-role byte totals.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_slot_set_role(slot: *mut MemorySlot, role: c_int) {
    // SAFETY: Caller passes a valid `slot`.
    unsafe {
        let label = cstr_display((*slot).name);
        let Some(parsed) = MemoryRole::from_raw(role) else {
            die_msg(&format!("{label}: invalid memory role {role}"));
        };
        if ((*slot).kind == MemoryKind::State) != (parsed == MemoryRole::State) {
            die_msg(&format!("{label}: slot kind and reporting role disagree"));
        }
        if (*slot).role == parsed {
            return;
        }
        let account = &mut *(*slot).account;
        account.role_bytes[(*slot).role.index()] -= (*slot).bytes;
        (*slot).role = parsed;
        account.role_bytes[parsed.index()] += (*slot).bytes;
    }
}

/// Zeroes `slot`'s counted bytes and unlinks it from its `Memory` and dependency list.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_slot_remove(slot: *mut MemorySlot) {
    // SAFETY: Caller passes a registered `slot`.
    unsafe {
        change(slot, 0);
        let mut at = &raw mut (*(*(*slot).account).memory).slots;
        while !(*at).is_null() && *at != slot {
            at = &raw mut (**at).next;
        }
        if !(*at).is_null() {
            *at = (*slot).next;
        }
        if !(*slot).dependency.is_null() {
            let mut dep_at = &raw mut (*(*slot).dependency).children;
            while !(*dep_at).is_null() && *dep_at != slot {
                dep_at = &raw mut (**dep_at).sibling;
            }
            if !(*dep_at).is_null() {
                *dep_at = (*slot).sibling;
            }
        }
    }
}

/// Marks `slot` as used at the current monotonic timestamp.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_touch(slot: *mut MemorySlot) {
    // SAFETY: Caller passes a valid `slot`.
    unsafe { (*slot).touched = clock_now() };
}

/// Pins (`pinned != 0`) or unpins (`pinned == 0`) `slot`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_pin(slot: *mut MemorySlot, pinned: c_int) {
    // SAFETY: Caller passes a valid `slot`.
    unsafe {
        (*slot).pins = c_uint::from(pinned != 0);
        if pinned != 0 {
            memory_touch(slot);
        }
    }
}

/// Returns non-zero when `slot`'s contents are marked ready.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_ready(slot: *const MemorySlot) -> c_int {
    // SAFETY: Caller passes a valid `slot`.
    unsafe { (*slot).ready.load(Ordering::Acquire) }
}

/// Atomically updates `slot`'s ready flag.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_set_ready(slot: *mut MemorySlot, ready: c_int) {
    // SAFETY: Caller passes a valid `slot`.
    unsafe {
        (*slot)
            .ready
            .store(c_int::from(ready != 0), Ordering::Release)
    };
}

/// Atomically admits `count` non-state slots to `sizes` under `mode`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_admit(
    slots: *const *mut MemorySlot,
    bytes: *const u64,
    count: usize,
    mode: MemoryAdmission,
) -> c_int {
    if count == 0 {
        return 1;
    }
    // SAFETY: Caller supplies valid arrays of length `count`.
    unsafe {
        let wanted = core::slice::from_raw_parts(slots, count);
        let sizes = core::slice::from_raw_parts(bytes, count);
        let memory = (*(*wanted[0]).account).memory;
        for &w in wanted {
            let label = cstr_display((*w).name);
            if (*w).kind == MemoryKind::State {
                die_msg(&format!("{label}: state memory is added only by claims"));
            }
            if (*(*w).account).memory != memory {
                die_msg(&format!("{label}: admitted with slots of another Memory"));
            }
        }
        c_int::from(admit(memory, wanted, sizes, mode, || {}))
    }
}

/// Sets `account`'s model minimum, evicting as `mode` allows when raising it.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_set_minimum(
    account: *mut MemoryAccount,
    bytes: u64,
    mode: MemoryAdmission,
) -> c_int {
    // SAFETY: Caller passes a valid `account`.
    unsafe {
        let old = (*account).minimum;
        let before = counted(&*account);
        (*account).minimum = bytes;
        let after = counted(&*account);
        (*account).minimum = old;
        if after > before {
            let mut promise = MemorySlot::default();
            memory_slot_init(
                &raw mut promise,
                account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"admission".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let extra = after - (*account).bytes;
            let wanted = [&raw mut promise];
            (*account).admitting = 1;
            let admitted = memory_admit(wanted.as_ptr(), &raw const extra, 1, mode);
            (*account).admitting = 0;
            memory_slot_remove(&raw mut promise);
            if admitted == 0 {
                return 0;
            }
        }
        let usage = &mut (*(*account).memory).usage;
        let before_apply = counted(&*account);
        (*account).minimum = bytes;
        usage.committed = usage.committed - before_apply + counted(&*account);
        if usage.committed > usage.peak {
            usage.peak = usage.committed;
        }
        1
    }
}

/// Raises `account`'s minimum under `Required`, waiting while external memory returns.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_wait_for_minimum(account: *mut MemoryAccount, bytes: u64) -> c_int {
    // SAFETY: Caller passes a valid `account`.
    unsafe {
        let memory = (*account).memory;
        c_int::from(retry_while_memory_returns(memory, || {
            memory_set_minimum(account, bytes, MemoryAdmission::Required) != 0
        }))
    }
}

/// Claims `bytes` for `slot`, evicting as `mode` allows and releasing guard-pool chunks as needed.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memory_claim(
    slot: *mut MemorySlot,
    bytes: u64,
    mode: MemoryAdmission,
) -> c_int {
    // SAFETY: Caller passes a valid `slot`.
    unsafe {
        let memory = (*(*slot).account).memory;
        let Some(wanted_size) = (*slot).payload.checked_add(bytes) else {
            return 0;
        };
        if (*slot).kind == MemoryKind::State && !make_state_room(slot, bytes, mode) {
            (*memory).usage.refusals += 1;
            return 0;
        }
        let record_claim = || {
            let policy = (*memory).policy;
            if !policy.is_null() && platform_memory_occupied_bytes(policy) > 0 {
                refresh_system_reading(memory, bytes);
            }
            (*slot).payload += bytes;
            (*memory).usage.allocated += bytes;
        };
        if wanted_size <= (*slot).bytes {
            record_claim();
        } else if !admit(memory, &[slot], &[wanted_size], mode, record_claim) {
            return 0;
        }
        release_guard_for_claim(memory);
        1
    }
}

/// Claims `bytes` for `slot` under `Required`, waiting while external memory returns.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memory_wait_for_claim(slot: *mut MemorySlot, bytes: u64) -> c_int {
    // SAFETY: Caller passes a valid `slot`.
    unsafe {
        let memory = (*(*slot).account).memory;
        c_int::from(retry_while_memory_returns(memory, || {
            memory_claim(slot, bytes, MemoryAdmission::Required) != 0
        }))
    }
}

/// Releases `bytes` from `slot`'s payload and clears guard-pool squeeze backoff.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memory_release(slot: *mut MemorySlot, bytes: u64) {
    // SAFETY: Caller passes a valid `slot` with `payload >= bytes`.
    unsafe {
        (*slot).payload -= bytes;
        let memory = (*(*slot).account).memory;
        (*memory).usage.allocated -= bytes;
        if bytes > 0 {
            (*memory).squeeze_backoff = 0;
        }
        if (*slot).automatic != 0 || (*slot).kind == MemoryKind::State {
            memory_shrink(slot);
        }
    }
}

/// Shrinks `slot.bytes` down to `slot.payload`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_shrink(slot: *mut MemorySlot) {
    // SAFETY: Caller passes a valid `slot`.
    unsafe { change(slot, (*slot).payload) };
}

/// Returns a snapshot of `memory`'s global usage counters.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_usage(memory: *const Memory) -> MemoryUsage {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe { (*memory).usage }
}

/// Registers the callback invoked after slots are evicted.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_set_eviction_callback(
    memory: *mut Memory,
    callback: Option<unsafe extern "C" fn(*mut c_void)>,
    context: *mut c_void,
) {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        (*memory).eviction_callback = callback;
        (*memory).eviction_context = context;
    }
}

/// Returns the global shared runtime slot of `memory`.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_shared(memory: *mut Memory) -> *mut MemorySlot {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe { &raw mut (*memory).shared }
}

/// Returns the bytes `account` may still add within both global and per-account limits.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_room(account: *const MemoryAccount) -> u64 {
    // SAFETY: Caller passes a valid `account`.
    unsafe {
        let acc = &*account;
        let usage = &(*acc.memory).usage;
        let free = usage
            .limit
            .saturating_sub(usage.committed)
            .min(acc.limit.saturating_sub(counted(acc)));
        let model = acc.bytes - acc.state_bytes;
        let own = acc.minimum.saturating_sub(model);
        free.saturating_add(own)
    }
}

/// Returns the bytes counted for `account` (`max(model_bytes, minimum) + state_bytes`).
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_counted(account: *const MemoryAccount) -> u64 {
    // SAFETY: Caller passes a valid `account`.
    unsafe { counted(&*account) }
}

/// Returns `account`'s counted bytes partitioned by reporting role.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_account_breakdown(
    account: *const MemoryAccount,
) -> MemoryAccountBreakdown {
    // SAFETY: Caller passes a valid `account`.
    unsafe {
        let acc = &*account;
        MemoryAccountBreakdown {
            weights: acc.role_bytes[MemoryRole::Weights.index()],
            experts: acc.role_bytes[MemoryRole::Experts.index()],
            workspace: acc.role_bytes[MemoryRole::Workspace.index()],
            states: acc.role_bytes[MemoryRole::State.index()],
            total: acc.bytes,
        }
    }
}

/// Releases guard-pool memory and evicts idle slots until `bytes` are freed or none remain.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_reclaim(memory: *mut Memory, bytes: u64) -> u64 {
    // SAFETY: Caller passes a valid `Memory`.
    unsafe {
        let guard_freed = if (*memory).policy.is_null() {
            0
        } else {
            platform_memory_release_occupied((*memory).policy, bytes)
        };
        if guard_freed > 0 {
            (*memory).read_at = LONG_AGO;
        }
        if guard_freed >= bytes {
            return guard_freed;
        }
        let remain = bytes - guard_freed;
        let before = (*memory).usage.allocated;
        loop {
            let reclaimed = before - (*memory).usage.allocated;
            if reclaimed >= remain {
                break;
            }
            let slot = select_victim(
                memory,
                ptr::null(),
                &[],
                &[],
                MemoryAdmission::Required,
                remain - reclaimed,
                false,
            );
            if slot.is_null() {
                break;
            }
            let _ = evict_slot(slot);
        }
        let freed = before - (*memory).usage.allocated;
        if freed > 0
            && let Some(cb) = (*memory).eviction_callback
        {
            cb((*memory).eviction_context);
        }
        guard_freed + freed
    }
}

/// Evicts all idle slots belonging to `account`, evicting dependents before roots and states last.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_unload(account: *mut MemoryAccount) -> u64 {
    // SAFETY: Caller passes a valid `account`.
    unsafe {
        let memory = (*account).memory;
        let before = (*memory).usage.allocated;
        loop {
            let mut again = false;
            let mut s = (*memory).slots;
            while !s.is_null() {
                if (*s).account == account
                    && !has_children(s)
                    && is_evictable(s, &[], MemoryAdmission::Required, false)
                {
                    let _ = evict_slot(s);
                    again = true;
                }
                s = (*s).next;
            }
            if !again {
                break;
            }
        }
        let freed = before - (*memory).usage.allocated;
        if freed > 0
            && let Some(cb) = (*memory).eviction_callback
        {
            cb((*memory).eviction_context);
        }
        freed
    }
}

/// Allocates zeroed host memory counted in `slot`, returning null if it does not fit.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_host_alloc(slot: *mut MemorySlot, bytes: usize) -> *mut c_void {
    if slot.is_null() {
        die_msg(&format!(
            "host memory of {bytes} bytes without a memory slot"
        ));
    }
    // SAFETY: `slot` is non-null and valid per caller contract.
    unsafe {
        if memory_claim(slot, bytes as u64, MemoryAdmission::Required) == 0 {
            return ptr::null_mut();
        }
        host_alloc_claimed(slot, bytes)
    }
}

/// Allocates zeroed host memory counted in `slot`, waiting for returning RAM or aborting.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_host_alloc_required(
    slot: *mut MemorySlot,
    bytes: usize,
) -> *mut c_void {
    if slot.is_null() {
        die_msg(&format!(
            "host memory of {bytes} bytes without a memory slot"
        ));
    }
    // SAFETY: `slot` is non-null and valid per caller contract.
    unsafe {
        let pointer = if memory_wait_for_claim(slot, bytes as u64) != 0 {
            host_alloc_claimed(slot, bytes)
        } else {
            ptr::null_mut()
        };
        if pointer.is_null() {
            let kind = if (*slot).kind == MemoryKind::State {
                "state"
            } else {
                "model"
            };
            die_msg(&format!("cannot allocate {bytes} bytes of {kind} memory"));
        }
        pointer
    }
}

/// Frees host memory counted in `slot` (or plain `malloc` memory), releasing its byte claim.
///
/// # Safety
/// Pointers passed across the C ABI must refer to live, initialized objects.
pub unsafe extern "C" fn memory_host_free(slot: *mut MemorySlot, pointer: *mut c_void) {
    if slot.is_null() {
        die_msg("host memory freed without a memory slot");
    }
    // SAFETY: `slot` is non-null; `host_lock` guards list removal before release/free.
    unsafe {
        let memory = &mut *(*(*slot).account).memory;
        libc::pthread_mutex_lock(&raw mut memory.host_lock);
        let mut at = &raw mut memory.host_allocations;
        while !(*at).is_null() && (**at).pointer != pointer {
            at = &raw mut (**at).next;
        }
        let record = *at;
        if !record.is_null() {
            *at = (*record).next;
        }
        libc::pthread_mutex_unlock(&raw mut memory.host_lock);
        if !record.is_null() {
            if (*record).slot != slot {
                let owner = cstr_display((*(*record).slot).name);
                let given = cstr_display((*slot).name);
                die_msg(&format!(
                    "host memory counted in {owner} freed with {given}"
                ));
            }
            memory_release((*record).slot, (*record).bytes as u64);
            libc::free(record.cast::<c_void>());
        }
        libc::free(pointer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::request_shutdown;
    use crate::bytes::LogicalBytes;
    use crate::platform::memory_policy::{
        PlatformMemoryMacosConfig, platform_memory_free, platform_memory_new_macos,
    };
    use core::cell::Cell;
    use std::sync::Mutex;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const CHUNK: usize = 64 << 20;
    const HYSTERESIS: u64 = 256 << 20;

    /// Serializes tests that share static C callback state or fork child processes.
    static CALLBACK_LOCK: Mutex<()> = Mutex::new(());

    std::thread_local! {
        static SIM_NOW: Cell<f64> = const { Cell::new(100.0) };
        static SIM_FREE_TL: Cell<u64> = const { Cell::new(0) };
        static SIM_FILE_TL: Cell<u64> = const { Cell::new(0) };
        static SIM_TOTAL_TL: Cell<u64> = const { Cell::new(0) };
        static SIM_RETURNING: Cell<u64> = const { Cell::new(0) };
        static SIM_RETURNING_STEP: Cell<u64> = const { Cell::new(0) };
        static EVICT_ORDER: core::cell::RefCell<Vec<i32>> = const { core::cell::RefCell::new(Vec::new()) };
    }

    fn sim_clock_now() -> f64 {
        SIM_NOW.with(Cell::get)
    }

    fn sim_clock_sleep(seconds: f64) {
        SIM_NOW.with(|c| c.set(c.get() + seconds));
        let rem = SIM_RETURNING.with(Cell::get);
        let step_max = SIM_RETURNING_STEP.with(Cell::get);
        let step = rem.min(step_max);
        SIM_FREE_TL.with(|f| f.set(f.get() + step));
        SIM_RETURNING.with(|r| r.set(rem - step));
    }

    unsafe extern "C" fn sim_tl_counters() -> SystemMemoryCounters {
        SystemMemoryCounters {
            free: SIM_FREE_TL.with(Cell::get),
            file: SIM_FILE_TL.with(Cell::get),
            total: SIM_TOTAL_TL.with(Cell::get),
            ..SystemMemoryCounters::default()
        }
    }

    struct SimClockGuard;

    impl SimClockGuard {
        fn install() -> Self {
            SIM_NOW.with(|c| c.set(100.0));
            SIM_FREE_TL.with(|c| c.set(0));
            SIM_FILE_TL.with(|c| c.set(0));
            SIM_TOTAL_TL.with(|c| c.set(0));
            SIM_RETURNING.with(|c| c.set(0));
            SIM_RETURNING_STEP.with(|c| c.set(0));
            EVICT_ORDER.with(|v| v.borrow_mut().clear());
            test_clock::OVERRIDE.with(|slot| {
                *slot.borrow_mut() = Some(test_clock::ClockOverride {
                    now: sim_clock_now,
                    sleep: sim_clock_sleep,
                });
            });
            Self
        }
    }

    impl Drop for SimClockGuard {
        fn drop(&mut self) {
            test_clock::OVERRIDE.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }

    #[repr(C)]
    struct TrackedSlot {
        slot: MemorySlot,
        id: i32,
        evicted: i32,
    }

    impl TrackedSlot {
        fn new(id: i32) -> Box<Self> {
            Box::new(Self {
                slot: MemorySlot::default(),
                id,
                evicted: 0,
            })
        }
    }

    unsafe extern "C" fn evict_tracked(ctx: *mut c_void) {
        // SAFETY: `ctx` points to a live boxed `TrackedSlot`.
        unsafe {
            let t = &mut *ctx.cast::<TrackedSlot>();
            EVICT_ORDER.with(|v| v.borrow_mut().push(t.id));
            t.evicted += 1;
            memory_release(&raw mut t.slot, t.slot.payload);
        }
    }

    unsafe extern "C" fn keep_unless_needed(_ctx: *mut c_void, needed: c_int) -> c_int {
        needed
    }

    unsafe extern "C" fn count_eviction_cb(ctx: *mut c_void) {
        // SAFETY: `ctx` points to a live `u32`.
        unsafe { *ctx.cast::<u32>() += 1 };
    }

    unsafe fn init_model_slot(
        account: *mut MemoryAccount,
        parent: Option<&mut TrackedSlot>,
        bytes: u64,
        id: i32,
    ) -> Box<TrackedSlot> {
        let mut entry = TrackedSlot::new(id);
        let raw = (&raw mut *entry).cast::<c_void>();
        let dep = match parent {
            Some(p) => &raw mut p.slot,
            None => ptr::null_mut(),
        };
        // SAFETY: Box keeps `entry` at a stable heap address for the lifetime of the test.
        unsafe {
            memory_slot_init(
                &raw mut entry.slot,
                account,
                MemoryKind::Model,
                dep,
                c"model slot".as_ptr(),
                Some(evict_tracked),
                raw,
            );
            assert_eq!(
                memory_claim(&raw mut entry.slot, bytes, MemoryAdmission::Required),
                1
            );
            memory_set_ready(&raw mut entry.slot, 1);
        }
        entry
    }

    unsafe fn init_state_slot(
        account: *mut MemoryAccount,
        bytes: u64,
        id: i32,
    ) -> Box<TrackedSlot> {
        let mut entry = TrackedSlot::new(id);
        let raw = (&raw mut *entry).cast::<c_void>();
        // SAFETY: Box keeps `entry` at a stable heap address for the lifetime of the test.
        unsafe {
            memory_slot_init(
                &raw mut entry.slot,
                account,
                MemoryKind::State,
                ptr::null_mut(),
                c"state".as_ptr(),
                Some(evict_tracked),
                raw,
            );
            assert_eq!(
                memory_claim(&raw mut entry.slot, bytes, MemoryAdmission::Required),
                1
            );
            memory_set_ready(&raw mut entry.slot, 1);
        }
        entry
    }

    #[test]
    fn dependents_are_evicted_before_roots_and_pins_hold() {
        let _clock = SimClockGuard::install();
        unsafe {
            let mem = memory_new();
            memory_set_limit(mem, 120);
            let mut moe = Box::new(MemoryAccount::default());
            let mut dense = Box::new(MemoryAccount::default());
            let mut other = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *moe, c"MoE".as_ptr(), 0);
            memory_account_init(mem, &raw mut *dense, c"dense".as_ptr(), 0);
            memory_account_init(mem, &raw mut *other, c"other".as_ptr(), 0);

            let mut core = init_model_slot(&raw mut *moe, None, 20, 1);
            core.slot.touched = -1000.0;
            let a = init_model_slot(&raw mut *moe, Some(&mut core), 8, 2);
            let b = init_model_slot(&raw mut *moe, Some(&mut core), 12, 3);
            let mut fixed = init_model_slot(&raw mut *dense, None, 60, 4);
            memory_pin(&raw mut fixed.slot, 1);
            let mut wanted = init_model_slot(&raw mut *other, None, 0, 5);

            assert_eq!(
                memory_claim(&raw mut wanted.slot, 40, MemoryAdmission::Required),
                1
            );
            assert_eq!((a.evicted, b.evicted, core.evicted), (1, 1, 0));
            assert_eq!(memory_usage(mem).committed, 120);

            assert_eq!(
                memory_claim(&raw mut wanted.slot, 20, MemoryAdmission::Required),
                1
            );
            assert_eq!((core.evicted, fixed.evicted), (1, 0));
            EVICT_ORDER.with(|v| {
                let ord = v.borrow();
                assert_eq!(ord.len(), 3);
                assert_eq!(ord[2], 1);
            });
            assert_eq!(memory_usage(mem).allocated, 120);
            memory_free(mem);
        }
    }

    #[test]
    fn dense_weights_and_state_pinning_and_account_limits() {
        let _clock = SimClockGuard::install();
        unsafe {
            // Dense eviction resets ready flag.
            let mem = memory_new();
            memory_set_limit(mem, 100);
            let mut a = Box::new(MemoryAccount::default());
            let mut b = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *a, c"A".as_ptr(), 0);
            memory_account_init(mem, &raw mut *b, c"B".as_ptr(), 0);
            let dense = init_model_slot(&raw mut *a, None, 80, 1);
            let mut wanted = init_model_slot(&raw mut *b, None, 10, 2);
            assert_eq!(
                memory_claim(&raw mut wanted.slot, 25, MemoryAdmission::Required),
                1
            );
            assert_eq!(dense.evicted, 1);
            assert_eq!(memory_ready(&raw const dense.slot), 0);
            assert_eq!((dense.slot.bytes, wanted.slot.payload), (0, 35));
            memory_free(mem);

            // Account limit evicts only its own slots, not older slots of another account.
            let mem2 = memory_new();
            memory_set_limit(mem2, 1000);
            let mut model = Box::new(MemoryAccount::default());
            let mut other = Box::new(MemoryAccount::default());
            memory_account_init(mem2, &raw mut *model, c"model".as_ptr(), 100);
            memory_account_init(mem2, &raw mut *other, c"other".as_ptr(), 0);
            let mut old = init_model_slot(&raw mut *other, None, 50, 1);
            old.slot.touched = -1000.0;
            let mut weights = init_model_slot(&raw mut *model, None, 60, 2);
            memory_pin(&raw mut weights.slot, 1);
            let expert = init_model_slot(&raw mut *model, Some(&mut weights), 30, 3);
            let mut growing = init_model_slot(&raw mut *model, None, 0, 4);
            assert_eq!(
                memory_claim(&raw mut growing.slot, 20, MemoryAdmission::Required),
                1
            );
            assert_eq!((expert.evicted, old.evicted), (1, 0));
            assert_eq!(
                (
                    memory_counted(&raw const *model),
                    memory_counted(&raw const *other)
                ),
                (80, 50)
            );
            assert_eq!(
                memory_claim(&raw mut growing.slot, 30, MemoryAdmission::Required),
                0
            );
            assert_eq!((old.evicted, growing.slot.payload), (0, 20));
            assert_eq!(memory_room(&raw const *model), 20);
            assert_eq!(
                memory_claim(&raw mut growing.slot, 20, MemoryAdmission::Cache),
                1
            );
            assert_eq!(
                memory_claim(&raw mut growing.slot, 1, MemoryAdmission::Cache),
                0
            );
            assert_eq!(memory_counted(&raw const *model), 100);
            memory_free(mem2);
        }
    }

    #[test]
    fn state_eviction_order_protection_and_unload() {
        let _clock = SimClockGuard::install();
        unsafe {
            // New state takes idle model memory first, then oldest idle state.
            let mem = memory_new();
            let mut model = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *model, c"model".as_ptr(), 200);
            let mut weights = init_model_slot(&raw mut *model, None, 100, 1);
            memory_pin(&raw mut weights.slot, 1);
            let expert = init_model_slot(&raw mut *model, Some(&mut weights), 30, 2);
            let older = init_state_slot(&raw mut *model, 30, 3);
            SIM_NOW.with(|c| c.set(c.get() + 10.0));
            let mut newer = init_state_slot(&raw mut *model, 30, 4);
            let mut running = init_state_slot(&raw mut *model, 0, 5);
            memory_pin(&raw mut running.slot, 1);
            assert_eq!(
                memory_claim(&raw mut running.slot, 20, MemoryAdmission::Required),
                1
            );
            assert_eq!((expert.evicted, older.evicted, newer.evicted), (1, 0, 0));
            assert_eq!(
                memory_claim(&raw mut running.slot, 30, MemoryAdmission::Required),
                1
            );
            assert_eq!((older.evicted, newer.evicted, weights.evicted), (1, 0, 0));
            assert_eq!(
                (model.state_bytes, memory_counted(&raw const *model)),
                (80, 180)
            );
            memory_pin(&raw mut newer.slot, 1);
            assert_eq!(
                memory_claim(&raw mut running.slot, 30, MemoryAdmission::Required),
                0
            );
            assert_eq!((newer.evicted, model.state_bytes), (0, 80));
            memory_free(mem);

            // Loading experts never evicts state (both own limit and global limit).
            let mem2 = memory_new();
            memory_set_limit(mem2, 100);
            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem2, &raw mut *acc, c"model".as_ptr(), 100);
            let mut w = init_model_slot(&raw mut *acc, None, 50, 1);
            memory_pin(&raw mut w.slot, 1);
            let saved = init_state_slot(&raw mut *acc, 50, 2);
            let mut exp = init_model_slot(&raw mut *acc, Some(&mut w), 0, 3);
            assert_eq!(
                memory_claim(&raw mut exp.slot, 10, MemoryAdmission::Required),
                0
            );
            assert_eq!((saved.evicted, acc.state_bytes), (0, 50));
            memory_free(mem2);

            // Unload evicts model weights before idle state, leaving pinned state.
            EVICT_ORDER.with(|v| v.borrow_mut().clear());
            let mem3 = memory_new();
            let mut m = Box::new(MemoryAccount::default());
            memory_account_init(mem3, &raw mut *m, c"model".as_ptr(), 100);
            let w3 = init_model_slot(&raw mut *m, None, 50, 1);
            let s3 = init_state_slot(&raw mut *m, 20, 2);
            let mut r3 = init_state_slot(&raw mut *m, 10, 3);
            memory_pin(&raw mut r3.slot, 1);
            assert_eq!(memory_unload(&raw mut *m), 70);
            assert_eq!((w3.evicted, s3.evicted, r3.evicted), (1, 1, 0));
            EVICT_ORDER.with(|v| assert_eq!(*v.borrow(), vec![1, 2]));
            assert_eq!(m.state_bytes, 10);
            memory_free(mem3);
        }
    }

    #[test]
    fn minimums_reserve_timings_file_cache_and_retries() {
        let _clock = SimClockGuard::install();
        unsafe {
            // Minimum leaves room beside state and counts unused minimum in room().
            let mem = memory_new();
            memory_set_limit(mem, 100);
            let mut model = Box::new(MemoryAccount::default());
            let mut other = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *model, c"model".as_ptr(), 100);
            memory_account_init(mem, &raw mut *other, c"other".as_ptr(), 0);
            let mut weights = init_model_slot(&raw mut *model, None, 40, 1);
            memory_pin(&raw mut weights.slot, 1);
            let state = init_state_slot(&raw mut *model, 30, 2);
            let mut cache = init_model_slot(&raw mut *model, None, 0, 3);
            let mut wanted = init_model_slot(&raw mut *other, None, 0, 4);
            assert_eq!(
                memory_set_minimum(&raw mut *model, 60, MemoryAdmission::Required),
                1
            );
            assert_eq!(memory_usage(mem).committed, 90);
            assert_eq!(memory_room(&raw const *model), 30);
            assert_eq!(
                memory_claim(&raw mut wanted.slot, 20, MemoryAdmission::Required),
                0
            );
            assert_eq!(
                memory_claim(&raw mut wanted.slot, 10, MemoryAdmission::Required),
                1
            );
            assert_eq!(
                memory_claim(&raw mut cache.slot, 20, MemoryAdmission::Speculative),
                1
            );
            assert_eq!((memory_usage(mem).committed, state.evicted), (100, 0));
            memory_free(mem);

            // Evictions at minimum also reduce growth to meet reserve.
            let mem2 = memory_new();
            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem2, &raw mut *acc, c"model".as_ptr(), 0);
            assert_eq!(
                memory_set_minimum(&raw mut *acc, 80, MemoryAdmission::Required),
                1
            );
            let c2 = init_model_slot(&raw mut *acc, None, 50, 1);
            let mut kept = init_model_slot(&raw mut *acc, None, 50, 2);
            memory_pin(&raw mut kept.slot, 1);
            let mut grow = init_model_slot(&raw mut *acc, None, 0, 3);
            SIM_FREE_TL.with(|f| f.set(110));
            memory_set_reserve(mem2, 100, Some(sim_tl_counters), None);
            assert_eq!(
                memory_claim(&raw mut grow.slot, 40, MemoryAdmission::Required),
                1
            );
            assert_eq!((c2.evicted, memory_usage(mem2).committed), (1, 90));
            memory_free(mem2);

            // Recently used weights stay for keep_recently_used_weights.
            let mem3 = memory_new();
            memory_set_limit(mem3, 100);
            memory_set_times(
                mem3,
                MemoryTimes {
                    keep_recently_used_weights: 10.0,
                    ..MemoryTimes::default()
                },
            );
            let mut a3 = Box::new(MemoryAccount::default());
            let mut b3 = Box::new(MemoryAccount::default());
            memory_account_init(mem3, &raw mut *a3, c"A".as_ptr(), 0);
            memory_account_init(mem3, &raw mut *b3, c"B".as_ptr(), 0);
            let dense3 = init_model_slot(&raw mut *a3, None, 80, 1);
            let mut w3 = init_model_slot(&raw mut *b3, None, 0, 2);
            SIM_NOW.with(|c| c.set(c.get() + 5.0));
            assert_eq!(
                memory_claim(&raw mut w3.slot, 40, MemoryAdmission::Cache),
                0
            );
            SIM_NOW.with(|c| c.set(c.get() + 5.0));
            assert_eq!(
                memory_claim(&raw mut w3.slot, 40, MemoryAdmission::Speculative),
                0
            );
            assert_eq!(dense3.evicted, 0);
            assert_eq!(
                memory_claim(&raw mut w3.slot, 40, MemoryAdmission::Cache),
                1
            );
            assert_eq!(dense3.evicted, 1);
            assert_eq!(memory_times(mem3).freed_memory_delay, 1.5);
            memory_free(mem3);

            // Kept file cache and ceiling checks.
            let mem4 = memory_new();
            memory_set_limit(mem4, 1000);
            memory_set_reserve(mem4, 100, Some(sim_tl_counters), None);
            let mut avail = 0u64;
            assert_eq!(memory_kept_file_cache(mem4), 0);
            SIM_FREE_TL.with(|f| f.set(1000));
            SIM_FILE_TL.with(|f| f.set(500));
            memory_read_system(mem4, &raw mut avail);
            assert_eq!((avail, memory_kept_file_cache(mem4)), (1000, 500));
            SIM_FREE_TL.with(|f| f.set(700));
            SIM_FILE_TL.with(|f| f.set(800));
            memory_read_system(mem4, &raw mut avail);
            assert_eq!((avail, memory_kept_file_cache(mem4)), (1000, 500));
            assert_eq!(memory_current_limit(mem4), 900);
            SIM_FREE_TL.with(|f| f.set(1300));
            SIM_FILE_TL.with(|f| f.set(200));
            memory_read_system(mem4, &raw mut avail);
            assert_eq!((avail, memory_kept_file_cache(mem4)), (1300, 200));
            memory_keep_file_cache(mem4, 600);
            SIM_FREE_TL.with(|f| f.set(900));
            SIM_FILE_TL.with(|f| f.set(600));
            memory_read_system(mem4, &raw mut avail);
            assert_eq!((avail, memory_kept_file_cache(mem4)), (900, 600));
            SIM_TOTAL_TL.with(|t| t.set(800));
            assert_eq!(memory_ceiling(mem4), 700);
            SIM_TOTAL_TL.with(|t| t.set(2000));
            assert_eq!(memory_ceiling(mem4), 1000);
            memory_free(mem4);

            // Wait retries while external memory returns and fails when stalled.
            let mem5 = memory_new();
            let mut a5 = Box::new(MemoryAccount::default());
            memory_account_init(mem5, &raw mut *a5, c"model".as_ptr(), 0);
            SIM_FREE_TL.with(|f| f.set(120));
            SIM_FILE_TL.with(|f| f.set(0));
            SIM_RETURNING.with(|r| r.set(80));
            SIM_RETURNING_STEP.with(|s| s.set(50));
            memory_set_reserve(mem5, 100, Some(sim_tl_counters), None);
            let started = sim_clock_now();
            assert_eq!(memory_wait_for_minimum(&raw mut *a5, 100), 1);
            assert_eq!(
                sim_clock_now() - started,
                2.0 * memory_times(mem5).freed_memory_delay
            );

            let mem6 = memory_new();
            let mut a6 = Box::new(MemoryAccount::default());
            memory_account_init(mem6, &raw mut *a6, c"model".as_ptr(), 0);
            SIM_FREE_TL.with(|f| f.set(120));
            SIM_RETURNING.with(|r| r.set(30));
            SIM_RETURNING_STEP.with(|s| s.set(50));
            memory_set_reserve(mem6, 100, Some(sim_tl_counters), None);
            assert_eq!(memory_wait_for_minimum(&raw mut *a6, 100), 0);
            assert_eq!(memory_usage(mem6).committed, 0);
            memory_free(mem5);
            memory_free(mem6);
        }
    }

    #[test]
    fn kept_slots_reclaim_callbacks_roles_and_claimed_host_buf() {
        let _clock = SimClockGuard::install();
        unsafe {
            let mem = memory_new();
            memory_set_limit(mem, 100);
            let mut callbacks = 0u32;
            memory_set_eviction_callback(
                mem,
                Some(count_eviction_cb),
                (&raw mut callbacks).cast::<c_void>(),
            );
            let mut cache = Box::new(MemoryAccount::default());
            let mut other = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *cache, c"cache".as_ptr(), 0);
            memory_account_init(mem, &raw mut *other, c"other".as_ptr(), 0);

            let mut kept = init_model_slot(&raw mut *cache, None, 50, 1);
            kept.slot.can_evict = Some(keep_unless_needed);
            let mut plain = init_model_slot(&raw mut *cache, None, 20, 2);
            kept.slot.touched = sim_clock_now() - 2000.0;
            plain.slot.touched = sim_clock_now() - 1000.0;
            let mut wanted = init_model_slot(&raw mut *other, None, 0, 3);
            assert_eq!(
                memory_claim(&raw mut wanted.slot, 60, MemoryAdmission::Cache),
                0
            );
            assert_eq!(callbacks, 0);
            assert_eq!(
                memory_claim(&raw mut wanted.slot, 60, MemoryAdmission::Required),
                1
            );
            EVICT_ORDER.with(|v| assert_eq!(*v.borrow(), vec![2, 1]));
            assert_eq!(callbacks, 1);
            assert_eq!(memory_reclaim(mem, 60), 60);
            assert_eq!(callbacks, 2);
            memory_free(mem);

            // Role breakdown + ClaimedHostBuf sector alignment and automatic Drop release.
            let mem2 = memory_new();
            let cap = AlignedIoBytes::round_up_sector(LogicalBytes::new(5000));
            assert_eq!(cap.get(), IO_SECTOR_BYTES);
            memory_set_limit(mem2, 2 * IO_SECTOR_BYTES);
            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem2, &raw mut *acc, c"model".as_ptr(), 0);
            let mut w_slot = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *w_slot,
                &raw mut *acc,
                MemoryKind::Model,
                ptr::null_mut(),
                c"weights".as_ptr(),
                None,
                ptr::null_mut(),
            );
            memory_slot_set_role(&raw mut *w_slot, MemoryRole::Weights as c_int);
            w_slot.automatic = 1;

            let mut shard = EvictableHostShard::empty();
            assert!(!shard.is_resident());
            let mut buf = ClaimedHostBuf::alloc(&raw mut *w_slot, cap, MemoryAdmission::Required)
                .expect("sector-aligned host buffer fits");
            assert_eq!((buf.as_ptr() as usize) % (IO_SECTOR_BYTES as usize), 0);
            assert!(buf.as_slice().iter().all(|&b| b == 0));
            buf.as_mut_slice()[0] = 0x5A;
            shard.replace(buf);
            assert!(shard.is_resident());
            assert_eq!(shard.bytes(), cap);
            let bd = memory_account_breakdown(&raw const *acc);
            assert_eq!(
                (bd.weights, bd.experts, bd.workspace, bd.states, bd.total),
                (cap.get(), 0, 0, 0, cap.get())
            );

            // Over-limit request fails without changing accounting.
            let too_big = AlignedIoBytes::round_up_sector(LogicalBytes::new(2 * IO_SECTOR_BYTES));
            assert!(
                ClaimedHostBuf::alloc(&raw mut *w_slot, too_big, MemoryAdmission::Required)
                    .is_none()
            );
            assert_eq!(memory_usage(mem2).allocated, cap.get());

            shard.evict();
            assert!(!shard.is_resident());
            assert_eq!(memory_usage(mem2).allocated, 0);
            assert_eq!(memory_usage(mem2).committed, 0);
            memory_free(mem2);
        }
    }

    #[test]
    fn fatal_misuse_and_shutdown_stop_checks() {
        const ENV_KEY: &str = "EREMITE_TEST_MEMORY_CASE";
        if let Ok(case) = std::env::var(ENV_KEY) {
            unsafe {
                match case.as_str() {
                    "null_slot" => {
                        let _ = memory_host_alloc(ptr::null_mut(), 60);
                    }
                    "wrong_slot" => {
                        let mem = memory_new();
                        let mut acc = MemoryAccount::default();
                        memory_account_init(mem, &raw mut acc, c"m".as_ptr(), 0);
                        let mut s1 = MemorySlot::default();
                        let mut s2 = MemorySlot::default();
                        memory_slot_init(
                            &raw mut s1,
                            &raw mut acc,
                            MemoryKind::Model,
                            ptr::null_mut(),
                            c"s1".as_ptr(),
                            None,
                            ptr::null_mut(),
                        );
                        memory_slot_init(
                            &raw mut s2,
                            &raw mut acc,
                            MemoryKind::Model,
                            ptr::null_mut(),
                            c"s2".as_ptr(),
                            None,
                            ptr::null_mut(),
                        );
                        memory_host_free(&raw mut s2, memory_host_alloc(&raw mut s1, 60));
                    }
                    "required_over_limit" => {
                        let mem = memory_new();
                        memory_set_limit(mem, 100);
                        let mut acc = MemoryAccount::default();
                        memory_account_init(mem, &raw mut acc, c"m".as_ptr(), 0);
                        let mut work = MemorySlot::default();
                        memory_slot_init(
                            &raw mut work,
                            &raw mut acc,
                            MemoryKind::Model,
                            ptr::null_mut(),
                            c"w".as_ptr(),
                            None,
                            ptr::null_mut(),
                        );
                        let _ = memory_host_alloc_required(&raw mut work, 101);
                    }
                    "cross_memory_dep" => {
                        let m1 = memory_new();
                        let m2 = memory_new();
                        let mut a1 = MemoryAccount::default();
                        let mut a2 = MemoryAccount::default();
                        memory_account_init(m1, &raw mut a1, c"A".as_ptr(), 0);
                        memory_account_init(m2, &raw mut a2, c"B".as_ptr(), 0);
                        let mut s1 = MemorySlot::default();
                        let mut s2 = MemorySlot::default();
                        memory_slot_init(
                            &raw mut s1,
                            &raw mut a1,
                            MemoryKind::Model,
                            ptr::null_mut(),
                            c"s1".as_ptr(),
                            None,
                            ptr::null_mut(),
                        );
                        memory_slot_init(
                            &raw mut s2,
                            &raw mut a2,
                            MemoryKind::Model,
                            &raw mut s1,
                            c"s2".as_ptr(),
                            None,
                            ptr::null_mut(),
                        );
                    }
                    "shutdown_stops_wait" => {
                        let _clock = SimClockGuard::install();
                        let mem = memory_new();
                        let mut acc = MemoryAccount::default();
                        memory_account_init(mem, &raw mut acc, c"m".as_ptr(), 0);
                        SIM_FREE_TL.with(|f| f.set(120));
                        SIM_RETURNING.with(|r| r.set(80));
                        SIM_RETURNING_STEP.with(|s| s.set(50));
                        memory_set_reserve(mem, 100, Some(sim_tl_counters), None);
                        request_shutdown();
                        let t0 = sim_clock_now();
                        assert_eq!(memory_wait_for_minimum(&raw mut acc, 100), 0);
                        assert_eq!(sim_clock_now(), t0);
                    }
                    other => panic!("unexpected case: {other}"),
                }
            }
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        for (case, expected) in [
            ("null_slot", 1),
            ("wrong_slot", 1),
            ("required_over_limit", 1),
            ("cross_memory_dep", 1),
            ("shutdown_stops_wait", 0),
        ] {
            let out = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "memory::tests::fatal_misuse_and_shutdown_stop_checks",
                    "--test-threads=1",
                ])
                .env(ENV_KEY, case)
                .output()
                .expect("spawn child test");
            assert_eq!(out.status.code(), Some(expected), "case {case}: {out:?}");
        }
    }

    // ---- Simulated macOS guard-pool policy harness (ports tests/unit/memory_policy.c) ----

    struct SimHost {
        total: u64,
        free: u64,
        file: u64,
        compressor: u64,
        compressions: u64,
        swapouts: u64,
        own_compressed: u64,
        pressure: SystemMemoryPressure,
        alloc_calls: u64,
        free_calls: u64,
        file_unreclaimable: bool,
        reclaim_file_first: bool,
        own_comp_bump: u64,
        sys_comp_bump: u64,
        swapout_bump: u64,
    }

    static SIM_HOST: Mutex<SimHost> = Mutex::new(SimHost {
        total: 128 * GIB,
        free: 50 * GIB,
        file: 12 * GIB,
        compressor: 0,
        compressions: 100,
        swapouts: 5,
        own_compressed: 0,
        pressure: SystemMemoryPressure::Normal,
        alloc_calls: 0,
        free_calls: 0,
        file_unreclaimable: false,
        reclaim_file_first: false,
        own_comp_bump: 0,
        sys_comp_bump: 0,
        swapout_bump: 0,
    });

    extern "C" fn host_read_counters() -> SystemMemoryCounters {
        let h = SIM_HOST.lock().unwrap_or_else(|e| e.into_inner());
        SystemMemoryCounters {
            free: h.free,
            file: h.file,
            compressor: h.compressor,
            swapouts: h.swapouts,
            compressions: h.compressions,
            total: h.total,
        }
    }

    extern "C" fn host_read_pressure() -> SystemMemoryPressure {
        SIM_HOST.lock().unwrap_or_else(|e| e.into_inner()).pressure
    }

    extern "C" fn host_read_compressed(_peak: c_int) -> u64 {
        SIM_HOST
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .own_compressed
    }

    extern "C" fn host_alloc_chunk(bytes: usize) -> *mut c_void {
        let mut h = SIM_HOST.lock().unwrap_or_else(|e| e.into_inner());
        h.alloc_calls += 1;
        let b = bytes as u64;
        if h.reclaim_file_first && !h.file_unreclaimable && h.file >= b {
            h.file -= b;
        } else if h.free >= b {
            h.free -= b;
        } else {
            let rem = b - h.free;
            h.free = 0;
            if !h.file_unreclaimable {
                h.file = h.file.saturating_sub(rem);
            }
        }
        h.own_compressed += h.own_comp_bump;
        h.compressor += h.sys_comp_bump;
        h.swapouts += h.swapout_bump;
        (0x1000usize + (h.alloc_calls as usize) * 64) as *mut c_void
    }

    extern "C" fn host_free_chunk(_ptr: *mut c_void, bytes: usize) {
        let mut h = SIM_HOST.lock().unwrap_or_else(|e| e.into_inner());
        h.free_calls += 1;
        h.free += bytes as u64;
    }

    fn reset_sim_host() {
        let mut h = SIM_HOST.lock().unwrap_or_else(|e| e.into_inner());
        *h = SimHost {
            total: 128 * GIB,
            free: 50 * GIB,
            file: 12 * GIB,
            compressor: 0,
            compressions: 100,
            swapouts: 5,
            own_compressed: 0,
            pressure: SystemMemoryPressure::Normal,
            alloc_calls: 0,
            free_calls: 0,
            file_unreclaimable: false,
            reclaim_file_first: false,
            own_comp_bump: 0,
            sys_comp_bump: 0,
            swapout_bump: 0,
        };
    }

    fn sim_policy_config(max_occupy_bytes: u64) -> PlatformMemoryMacosConfig {
        PlatformMemoryMacosConfig {
            enable_occupy: 1,
            chunk_bytes: CHUNK,
            hysteresis_bytes: HYSTERESIS,
            max_occupy_bytes,
            read_counters: Some(host_read_counters),
            read_pressure: Some(host_read_pressure),
            read_compressed: Some(host_read_compressed),
            alloc_chunk: Some(host_alloc_chunk),
            free_chunk: Some(host_free_chunk),
        }
    }

    #[test]
    fn claim_releases_guard_pool_when_free_below_reserve_despite_reclaimable_file_cache() {
        let _guard = CALLBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clock = SimClockGuard::install();
        reset_sim_host();
        unsafe {
            let cfg = sim_policy_config(0);
            let pm = platform_memory_new_macos(&raw const cfg);
            let mem = memory_new();
            memory_set_limit(mem, u64::MAX);
            memory_set_reserve(mem, 2 * GIB, None, None);
            memory_set_policy(mem, pm);

            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *acc, c"model".as_ptr(), 0);
            let mut slot = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *slot,
                &raw mut *acc,
                MemoryKind::Model,
                ptr::null_mut(),
                c"weights".as_ptr(),
                None,
                ptr::null_mut(),
            );

            // Establish kept floor = 4 GiB, then fill guard pool with 10 GiB.
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.free = 20 * GIB;
                h.file = 4 * GIB;
            }
            let mut avail = 0u64;
            memory_read_system(mem, &raw mut avail);
            assert_eq!(memory_kept_file_cache(mem), 4 * GIB);
            assert_eq!(memory_maintain(mem, 10 * GIB), 10 * GIB);

            // Now free drops to 1 GiB (< 2 GiB reserve), while file cache grew to
            // 14 GiB (10 GiB reclaimable, so external available = 11 GiB >> 2 GiB reserve).
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.free = GIB;
                h.file = 14 * GIB;
            }
            SIM_NOW.with(|c| c.set(c.get() + 2.0));

            // Claiming 512 MiB leaves estimated free at 512 MiB (1.5 GiB below reserve).
            // Guard pool MUST yield 1.5 GiB synchronously instead of forcing OS file-cache reclaim.
            let cap = AlignedIoBytes::round_up_sector(LogicalBytes::new(512 * MIB));
            let buf = ClaimedHostBuf::alloc(&raw mut *slot, cap, MemoryAdmission::Required)
                .expect("claim succeeds using guard pool");
            assert_eq!(memory_occupied(mem), 10 * GIB - 1536 * MIB);
            drop(buf);
            platform_memory_free(pm);
            memory_free(mem);
        }
    }

    #[test]
    fn guard_pool_lifecycle_probes_and_real_macos_mmap() {
        let _guard = CALLBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_sim_host();
        unsafe {
            let cfg = sim_policy_config(0);
            let pm = platform_memory_new_macos(&raw const cfg);
            let mem = memory_new();
            memory_set_limit(mem, 32 * GIB);
            memory_set_reserve(mem, 10 * GIB, None, None);
            memory_set_policy(mem, pm);

            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *acc, c"model".as_ptr(), 0);
            let mut model_slot = Box::new(MemorySlot::default());
            let mut state_slot = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *model_slot,
                &raw mut *acc,
                MemoryKind::Model,
                ptr::null_mut(),
                c"weights".as_ptr(),
                None,
                ptr::null_mut(),
            );
            memory_slot_set_role(&raw mut *model_slot, MemoryRole::Weights as c_int);
            memory_slot_init(
                &raw mut *state_slot,
                &raw mut *acc,
                MemoryKind::State,
                ptr::null_mut(),
                c"states".as_ptr(),
                None,
                ptr::null_mut(),
            );

            let mut avail = 0u64;
            memory_read_system(mem, &raw mut avail);
            assert_eq!((memory_kept_file_cache(mem), avail), (12 * GIB, 50 * GIB));

            {
                let mut h = SIM_HOST.lock().unwrap();
                h.free -= 8 * GIB;
                h.file += 8 * GIB;
                h.compressions += 1000;
            }
            memory_read_system(mem, &raw mut avail);
            assert_eq!((memory_kept_file_cache(mem), avail), (12 * GIB, 50 * GIB));

            assert_eq!(
                memory_claim(&raw mut *model_slot, 16 * GIB, MemoryAdmission::Required),
                1
            );
            SIM_HOST.lock().unwrap().free -= 16 * GIB;
            assert_eq!(memory_maintain(mem, 0), 16 * GIB);

            // State claim of 4 GiB yields 4 GiB synchronously.
            assert_eq!(
                memory_claim(&raw mut *state_slot, 4 * GIB, MemoryAdmission::Required),
                1
            );
            assert_eq!(memory_occupied(mem), 12 * GIB);
            SIM_HOST.lock().unwrap().free -= 4 * GIB;

            // Release refills immediately.
            memory_release(&raw mut *state_slot, 4 * GIB);
            SIM_HOST.lock().unwrap().free += 4 * GIB;
            assert_eq!(memory_maintain(mem, 0), 16 * GIB);

            // External app growth yields exact reserve shortfall; warning sheds all.
            SIM_HOST.lock().unwrap().free -= 10 * GIB;
            assert_eq!(memory_yield_if_pressured(mem), 2 * GIB);
            assert_eq!(memory_occupied(mem), 14 * GIB);
            SIM_HOST.lock().unwrap().pressure = SystemMemoryPressure::Warning;
            assert_eq!(memory_yield_if_pressured(mem), 14 * GIB);
            assert_eq!(memory_occupied(mem), 0);

            // Drained file cache lowers floor permanently.
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.pressure = SystemMemoryPressure::Normal;
                h.file = 4 * GIB;
            }
            memory_read_system(mem, &raw mut avail);
            assert_eq!(memory_kept_file_cache(mem), 4 * GIB);

            // 128 x 8 MiB small claims release at most 1 GiB + 1 chunk when free sits at reserve + hyst.
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.free = 50 * GIB;
                h.file = 4 * GIB;
                h.own_compressed = 0;
            }
            memory_set_limit(mem, u64::MAX);
            memory_release(&raw mut *model_slot, 16 * GIB);
            memory_shrink(&raw mut *model_slot);
            let full_occ = memory_maintain(mem, 0);
            assert_eq!(full_occ, 40 * GIB - HYSTERESIS);
            assert_eq!(
                memory_set_minimum(&raw mut *acc, 16 * GIB, MemoryAdmission::Required),
                1
            );
            assert_eq!(memory_occupied(mem), full_occ);
            memory_set_minimum(&raw mut *acc, 0, MemoryAdmission::Required);
            for _ in 0..128 {
                assert_eq!(
                    memory_claim(&raw mut *state_slot, 8 * MIB, MemoryAdmission::Required),
                    1
                );
                SIM_HOST.lock().unwrap().free -= 8 * MIB;
            }
            let dropped = full_occ - memory_occupied(mem);
            assert!(dropped <= GIB + CHUNK as u64, "dropped {dropped} bytes");
            memory_release(&raw mut *state_slot, 128 * 8 * MIB);
            SIM_HOST.lock().unwrap().free += 128 * 8 * MIB;

            // Abundant external free memory leaves guard pool intact on claim.
            platform_memory_set_occupied(pm, 0, 0);
            SIM_HOST.lock().unwrap().free = 60 * GIB;
            assert_eq!(memory_maintain(mem, 4 * GIB), 4 * GIB);
            assert_eq!(
                memory_claim(&raw mut *model_slot, 4 * GIB, MemoryAdmission::Required),
                1
            );
            assert_eq!(memory_occupied(mem), 4 * GIB);
            memory_release(&raw mut *model_slot, 4 * GIB);
            memory_shrink(&raw mut *model_slot);

            // Probe squeeze on local compression reverts chunk, raises floor, and sheds reserve shortfall.
            platform_memory_set_occupied(pm, 0, 0);
            memory_set_limit(mem, 105 * GIB);
            memory_set_reserve(mem, 2 * GIB, None, None);
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.free = 20 * GIB;
                h.file = GIB;
                h.own_compressed = 0;
                h.compressor = 0;
            }
            memory_read_system(mem, &raw mut avail);
            assert_eq!(memory_maintain(mem, 10 * GIB), 10 * GIB);
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.free = 100 * MIB;
                h.file = 5 * GIB;
                h.file_unreclaimable = true;
                h.own_comp_bump = 8 * MIB;
            }
            let after_probe = memory_maintain(mem, 2 * CHUNK as u64);
            assert_eq!(memory_kept_file_cache(mem), 5 * GIB);
            assert!(after_probe < 10 * GIB);

            // Positive check: reclaimable file cache reclaims cleanly without raising floor.
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.file_unreclaimable = false;
                h.own_comp_bump = 0;
                h.free = 128 * MIB;
                h.file = 4 * GIB;
                h.own_compressed = 0;
            }
            platform_memory_set_occupied(pm, 0, 0);
            memory_read_system(mem, &raw mut avail);
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.file = 20 * GIB;
                h.reclaim_file_first = true;
            }
            assert_eq!(
                memory_claim(&raw mut *state_slot, 64 * MIB, MemoryAdmission::Required),
                1
            );
            memory_release(&raw mut *state_slot, 64 * MIB);
            assert_eq!(memory_maintain(mem, 4 * GIB), 4 * GIB);
            assert_eq!(SIM_HOST.lock().unwrap().file, 16 * GIB);
            assert_eq!(memory_kept_file_cache(mem), 4 * GIB);

            // Hitting max_occupy_bytes does not build false squeeze backoff.
            let cap_cfg = sim_policy_config(2 * GIB);
            let cap_pm = platform_memory_new_macos(&raw const cap_cfg);
            let cap_mem = memory_new();
            memory_set_limit(cap_mem, 105 * GIB);
            memory_set_reserve(cap_mem, 2 * GIB, None, None);
            memory_set_policy(cap_mem, cap_pm);
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.reclaim_file_first = false;
                h.free = 20 * GIB;
                h.file = 4 * GIB;
            }
            assert_eq!(memory_maintain(cap_mem, 0), 2 * GIB);
            assert_eq!(memory_maintain(cap_mem, 2 * CHUNK as u64), 2 * GIB);
            platform_memory_set_occupied(cap_pm, GIB, 0);
            SIM_HOST.lock().unwrap().free = 2 * GIB + 512 * MIB;
            assert_eq!(memory_maintain(cap_mem, 4 * CHUNK as u64), GIB + 256 * MIB);

            platform_memory_free(cap_pm);
            memory_free(cap_mem);
            platform_memory_free(pm);
            memory_free(mem);

            // Real macOS anonymous mmap + XorShift64* guard pool (128 MiB).
            let real_cfg = PlatformMemoryMacosConfig {
                enable_occupy: 1,
                chunk_bytes: CHUNK,
                max_occupy_bytes: (2 * CHUNK) as u64,
                ..PlatformMemoryMacosConfig::default()
            };
            let real_pm = platform_memory_new_macos(&raw const real_cfg);
            assert_eq!(
                platform_memory_set_occupied(real_pm, (2 * CHUNK) as u64, 0),
                (2 * CHUNK) as u64
            );
            assert_eq!(
                platform_memory_release_occupied(real_pm, (2 * CHUNK) as u64),
                (2 * CHUNK) as u64
            );
            assert_eq!(platform_memory_occupied_bytes(real_pm), 0);
            platform_memory_free(real_pm);
        }
    }

    #[test]
    fn simulated_mac_budget_rules_and_log_threshold() {
        let _guard = CALLBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clock = SimClockGuard::install();

        struct BudgetSim {
            mem: usize,
            base_free: u64,
            file_cache: u64,
            others_growth: u64,
            unwritten: u64,
        }
        static BUDGET_SIM: Mutex<BudgetSim> = Mutex::new(BudgetSim {
            mem: 0,
            base_free: 100 * GIB,
            file_cache: 0,
            others_growth: 0,
            unwritten: 0,
        });
        static LOG_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

        use crate::base::log_hook;
        unsafe extern "C" fn capture_log(line: *const c_char) {
            if !line.is_null() {
                // SAFETY: `log_hook` passes a valid NUL-terminated line.
                let text = unsafe { CStr::from_ptr(line) }
                    .to_string_lossy()
                    .into_owned();
                LOG_LINES.lock().unwrap().push(text);
            }
        }
        unsafe extern "C" fn budget_counters() -> SystemMemoryCounters {
            let s = BUDGET_SIM.lock().unwrap();
            // SAFETY: `s.mem` points to the live `Memory` under `CALLBACK_LOCK`.
            let alloc = unsafe { memory_usage(s.mem as *const Memory).allocated };
            let used = alloc
                .saturating_sub(s.unwritten)
                .saturating_add(s.others_growth);
            SystemMemoryCounters {
                free: s.base_free.saturating_sub(used),
                file: s.file_cache,
                total: 128 * GIB,
                ..SystemMemoryCounters::default()
            }
        }
        unsafe extern "C" fn budget_unwritten() -> u64 {
            BUDGET_SIM.lock().unwrap().unwritten
        }

        unsafe fn fill_30x4g(mem: *mut Memory) -> u64 {
            let mut acc = Box::new(MemoryAccount::default());
            // SAFETY: Valid `mem` and heap-pinned account/slots.
            unsafe {
                memory_account_init(mem, &raw mut *acc, c"model".as_ptr(), 0);
                let mut entries = Vec::new();
                let mut peak = 0u64;
                for i in 0..30 {
                    let mut e = TrackedSlot::new(i);
                    let raw = (&raw mut *e).cast::<c_void>();
                    memory_slot_init(
                        &raw mut e.slot,
                        &raw mut *acc,
                        MemoryKind::Model,
                        ptr::null_mut(),
                        c"weight group".as_ptr(),
                        Some(evict_tracked),
                        raw,
                    );
                    if memory_claim(&raw mut e.slot, 4 * GIB, MemoryAdmission::Required) != 0 {
                        memory_set_ready(&raw mut e.slot, 1);
                    }
                    peak = peak.max(memory_usage(mem).allocated);
                    entries.push(e);
                }
                peak
            }
        }

        unsafe {
            // 1. Without state: model stops at <= 96 GiB (100 - 4 reserve).
            let m1 = memory_new();
            *BUDGET_SIM.lock().unwrap() = BudgetSim {
                mem: m1 as usize,
                base_free: 100 * GIB,
                file_cache: 0,
                others_growth: 0,
                unwritten: 0,
            };
            memory_set_limit(m1, 110 * GIB);
            memory_set_reserve(m1, 4 * GIB, Some(budget_counters), Some(budget_unwritten));
            assert!(fill_30x4g(m1) <= 96 * GIB);
            memory_free(m1);

            // 2. With 20 GiB state: model stops at <= 76 GiB.
            let m2 = memory_new();
            BUDGET_SIM.lock().unwrap().mem = m2 as usize;
            memory_set_limit(m2, 110 * GIB);
            memory_set_reserve(m2, 4 * GIB, Some(budget_counters), Some(budget_unwritten));
            let mut saved = Box::new(MemoryAccount::default());
            memory_account_init(m2, &raw mut *saved, c"saved".as_ptr(), 0);
            let mut st_slot = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *st_slot,
                &raw mut *saved,
                MemoryKind::State,
                ptr::null_mut(),
                c"state".as_ptr(),
                None,
                ptr::null_mut(),
            );
            assert_eq!(
                memory_claim(&raw mut *st_slot, 20 * GIB, MemoryAdmission::Required),
                1
            );
            assert!(fill_30x4g(m2) - 20 * GIB <= 76 * GIB);
            memory_free(m2);

            // 3. Lower explicit limit caps model at exactly 64 GiB.
            let m3 = memory_new();
            BUDGET_SIM.lock().unwrap().mem = m3 as usize;
            memory_set_limit(m3, 64 * GIB);
            memory_set_reserve(m3, 4 * GIB, Some(budget_counters), Some(budget_unwritten));
            assert_eq!(fill_30x4g(m3), 64 * GIB);
            memory_free(m3);

            // 4. Kept file cache (24 of 30 GiB) leaves only 12 GiB above 4 GiB reserve.
            let m4 = memory_new();
            *BUDGET_SIM.lock().unwrap() = BudgetSim {
                mem: m4 as usize,
                base_free: 10 * GIB,
                file_cache: 24 * GIB,
                others_growth: 0,
                unwritten: 0,
            };
            memory_set_limit(m4, 110 * GIB);
            memory_set_reserve(m4, 4 * GIB, Some(budget_counters), Some(budget_unwritten));
            let mut avail = 0u64;
            memory_read_system(m4, &raw mut avail);
            BUDGET_SIM.lock().unwrap().file_cache = 30 * GIB;
            assert!(fill_30x4g(m4) <= 12 * GIB);
            memory_free(m4);

            // 5. Unwritten slots count as used and stop speculative growth at 96 GiB.
            let m5 = memory_new();
            *BUDGET_SIM.lock().unwrap() = BudgetSim {
                mem: m5 as usize,
                base_free: 100 * GIB,
                file_cache: 0,
                others_growth: 0,
                unwritten: 0,
            };
            memory_set_limit(m5, 110 * GIB);
            memory_set_reserve(m5, 4 * GIB, Some(budget_counters), Some(budget_unwritten));
            let mut ds = Box::new(MemoryAccount::default());
            memory_account_init(m5, &raw mut *ds, c"DeepSeek".as_ptr(), 0);
            let mut base_slots = Vec::new();
            for i in 0..20 {
                base_slots.push(init_model_slot(&raw mut *ds, None, 4 * GIB, i));
            }
            let mut pending = Vec::new();
            for _ in 0..40 {
                let mut s = Box::new(MemorySlot::default());
                memory_slot_init(
                    &raw mut *s,
                    &raw mut *ds,
                    MemoryKind::Model,
                    ptr::null_mut(),
                    c"expert slot".as_ptr(),
                    None,
                    ptr::null_mut(),
                );
                if memory_claim(&raw mut *s, GIB, MemoryAdmission::Speculative) == 0 {
                    break;
                }
                BUDGET_SIM.lock().unwrap().unwritten += GIB;
                pending.push(s);
            }
            assert!(memory_usage(m5).allocated <= 96 * GIB);
            memory_free(m5);

            // 6. Eviction log emits nothing for a 64 MiB reclaim and one line for a 4 GiB reclaim.
            let m6 = memory_new();
            *BUDGET_SIM.lock().unwrap() = BudgetSim {
                mem: m6 as usize,
                base_free: 100 * GIB,
                file_cache: 0,
                others_growth: 0,
                unwritten: 0,
            };
            memory_set_limit(m6, 110 * GIB);
            memory_set_reserve(m6, 4 * GIB, Some(budget_counters), Some(budget_unwritten));
            LOG_LINES.lock().unwrap().clear();
            log_hook = Some(capture_log);
            let mut primary = Box::new(MemoryAccount::default());
            let mut secondary = Box::new(MemoryAccount::default());
            memory_account_init(m6, &raw mut *primary, c"DeepSeek".as_ptr(), 0);
            memory_account_init(m6, &raw mut *secondary, c"Nemotron".as_ptr(), 0);
            let mut work = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *work,
                &raw mut *primary,
                MemoryKind::Model,
                ptr::null_mut(),
                c"model workspace".as_ptr(),
                None,
                ptr::null_mut(),
            );
            work.automatic = 1;
            let mut cache_slots = Vec::new();
            for i in 0..1536 {
                cache_slots.push(init_model_slot(&raw mut *primary, None, 64 * MIB, i));
            }
            memory_host_free(&raw mut *work, memory_host_alloc(&raw mut *work, 64));
            assert_eq!(LOG_LINES.lock().unwrap().len(), 0);
            let _big = init_model_slot(&raw mut *secondary, None, 4 * GIB, 9999);
            log_hook = None;
            let lines = LOG_LINES.lock().unwrap();
            assert_eq!(lines.len(), 1);
            assert!(lines[0].contains("evicted"), "unexpected log: {}", lines[0]);
            drop(lines);
            drop(cache_slots);
            memory_free(m6);
        }
    }

    #[test]
    fn memory_claim_yields_guard_pool_and_refuses_speculative_under_pressure_and_swap() {
        let _guard = CALLBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _clock = SimClockGuard::install();
        reset_sim_host();
        unsafe {
            let cfg = sim_policy_config(0);
            let pm = platform_memory_new_macos(&raw const cfg);
            let mem = memory_new();
            memory_set_limit(mem, 64 * GIB);
            memory_set_reserve(mem, 2 * GIB, None, None);
            memory_set_policy(mem, pm);

            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *acc, c"qwen4".as_ptr(), 0);
            let mut slot = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *slot,
                &raw mut *acc,
                MemoryKind::Model,
                ptr::null_mut(),
                c"optional cache".as_ptr(),
                None,
                ptr::null_mut(),
            );
            slot.automatic = 1;

            // Establish baseline with abundant free RAM and 10 GiB guard pool.
            {
                let mut h = SIM_HOST.lock().unwrap();
                h.free = 20 * GIB;
                h.file = 2 * GIB;
                h.swapouts = 10;
                h.own_compressed = 0;
                h.pressure = SystemMemoryPressure::Normal;
            }
            assert_eq!(memory_maintain(mem, 10 * GIB), 10 * GIB);

            // 1. OS Warning pressure must refuse Speculative claims and shed the guard pool.
            SIM_HOST.lock().unwrap().pressure = SystemMemoryPressure::Warning;
            assert_eq!(
                memory_claim(&raw mut *slot, 64 * MIB, MemoryAdmission::Speculative),
                0,
                "Speculative claim must fail under OS Warning pressure"
            );
            assert_eq!(
                memory_occupied(mem),
                0,
                "Warning pressure observed during claim must shed the guard pool"
            );

            // 2. Swapout growth under Normal pressure must refuse Speculative claims.
            SIM_HOST.lock().unwrap().pressure = SystemMemoryPressure::Normal;
            SIM_NOW.with(|c| c.set(c.get() + 2.0));
            assert_eq!(memory_maintain(mem, 4 * GIB), 4 * GIB);
            SIM_HOST.lock().unwrap().swapouts += 512;
            SIM_NOW.with(|c| c.set(c.get() + 2.0));
            assert_eq!(
                memory_claim(&raw mut *slot, 64 * MIB, MemoryAdmission::Speculative),
                0,
                "Speculative claim must fail when swapouts increased"
            );
            assert!(
                memory_occupied(mem) < 4 * GIB,
                "swapout growth during claim must shed guard pool"
            );

            // 3. Process-local compression growth (>= 16 MiB) must refuse Speculative and shed guard pool.
            SIM_NOW.with(|c| c.set(c.get() + 2.0));
            let before_occ = memory_maintain(mem, 4 * GIB);
            assert!(before_occ >= 4 * GIB);
            SIM_HOST.lock().unwrap().own_compressed += 32 * MIB;
            SIM_NOW.with(|c| c.set(c.get() + 2.0));
            assert_eq!(
                memory_claim(&raw mut *slot, 64 * MIB, MemoryAdmission::Speculative),
                0,
                "Speculative claim must fail on process compression growth"
            );
            assert!(
                memory_occupied(mem) < before_occ,
                "process compression growth during claim must shed guard pool"
            );

            platform_memory_free(pm);
            memory_free(mem);
        }
    }

    #[test]
    fn memory_account_admission_and_optional_host_buf_enforce_backbone_dependency() {
        unsafe {
            let mem = memory_new();
            memory_set_limit(mem, 64 * MIB);
            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *acc, c"qwen4".as_ptr(), 0);

            let mut root = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *root,
                &raw mut *acc,
                MemoryKind::Model,
                ptr::null_mut(),
                c"backbone".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let dep = BackboneSlotRef::new(&raw mut *root).expect("non-null backbone");

            let mut child = Box::new(MemorySlot::default());
            memory_slot_init(
                &raw mut *child,
                &raw mut *acc,
                MemoryKind::Model,
                dep.as_ptr(),
                c"optional child".as_ptr(),
                None,
                ptr::null_mut(),
            );
            child.automatic = 1;

            let cap = AlignedIoBytes::round_up_sector(LogicalBytes::new(4096));
            // Root slot without a dependency must be rejected by `alloc_optional`.
            assert!(ClaimedHostBuf::alloc_optional(&raw mut *root, cap).is_none());
            // Backbone-dependent slot succeeds cleanly under `alloc_optional`.
            let buf = ClaimedHostBuf::alloc_optional(&raw mut *child, cap)
                .expect("dependent optional slot succeeds");
            assert_eq!(child.payload, cap.get());
            drop(buf);
            assert_eq!(child.payload, 0);

            // Live `MemoryAccountAdmission` updates `account.minimum` and respects limits.
            let mut adm = MemoryAccountAdmission::new(&raw mut *acc).expect("non-null account");
            assert!(adm.set_minimum(ModelBytes::new(16 * MIB), AdmissionMode::Workspace));
            assert_eq!(acc.minimum, 16 * MIB);
            assert_eq!(adm.current_minimum(), Some(ModelBytes::new(16 * MIB)));
            assert!(!adm.set_minimum(ModelBytes::new(128 * MIB), AdmissionMode::Workspace));
            assert!(adm.wait_for_minimum(ModelBytes::new(32 * MIB)));
            assert_eq!(acc.minimum, 32 * MIB);
            assert_eq!(adm.current_minimum(), Some(ModelBytes::new(32 * MIB)));

            memory_free(mem);
        }
    }

    /// Finishing an old GPU buffer during eviction must not erase a new
    /// workspace claim or let another expert use the same bytes.
    #[test]
    fn deferred_release_preserves_the_growing_workspace_claim() {
        /// The old buffer completes when the eviction callback drains GPU work.
        unsafe extern "C" fn finish_buffer(ctx: *mut c_void) {
            // SAFETY: The workspace owns the old buffer throughout the claim.
            unsafe { memory_release(ctx.cast(), MIB) };
        }

        let _clock = SimClockGuard::install();
        // SAFETY: All slots and the callback context outlive this memory controller.
        unsafe {
            let mem = memory_new();
            memory_set_limit(mem, 10 * MIB);
            let mut account = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *account, c"model".as_ptr(), 0);
            let mut work = init_model_slot(&raw mut *account, None, 4 * MIB, 1);
            work.slot.automatic = 1;
            let slot = &raw mut work.slot;
            let mut expert = init_model_slot(&raw mut *account, None, 6 * MIB, 2);
            memory_set_eviction_callback(mem, Some(finish_buffer), slot.cast());

            // Growing by 4 MiB evicts the 6 MiB expert and frees 1 MiB of old work.
            assert_eq!(memory_claim(slot, 4 * MIB, MemoryAdmission::Required), 1);
            assert_eq!(expert.evicted, 1);
            let used = memory_usage(mem);
            assert_eq!(used.allocated, 7 * MIB);

            // Only 3 MiB remain for the expert.
            let more = &raw mut expert.slot;
            assert_eq!(memory_claim(more, 6 * MIB, MemoryAdmission::Speculative), 0);
            assert_eq!(used.committed, used.allocated);
            assert_eq!(memory_claim(more, 3 * MIB, MemoryAdmission::Speculative), 1);
            let full = memory_usage(mem);
            assert_eq!(full.committed, full.limit);
            assert_eq!(full.allocated, full.limit);
            assert_eq!(full.peak, full.limit);
            memory_free(mem);
        }
    }

    #[test]
    fn state_slot_change_updates_committed_usage_accurately_under_minimum() {
        let _clock = SimClockGuard::install();
        unsafe {
            let mem = memory_new();
            memory_set_limit(mem, 1000);
            let mut acc = Box::new(MemoryAccount::default());
            memory_account_init(mem, &raw mut *acc, c"model".as_ptr(), 1000);
            let _model = init_model_slot(&raw mut *acc, None, 50, 1);
            let mut adm = MemoryAccountAdmission::new(&raw mut *acc).expect("non-null account");
            assert!(adm.set_minimum(ModelBytes::new(100), AdmissionMode::Workspace));
            assert_eq!(memory_counted(&raw const *acc), 100);
            assert_eq!(memory_usage(mem).committed, 100);

            let mut state = init_state_slot(&raw mut *acc, 0, 2);
            for target in [20u64, 40, 120, 30, 0] {
                if target > state.slot.payload {
                    assert_eq!(
                        memory_claim(
                            &raw mut state.slot,
                            target - state.slot.payload,
                            MemoryAdmission::Required,
                        ),
                        1
                    );
                } else {
                    memory_release(&raw mut state.slot, state.slot.payload - target);
                }
                assert_eq!(acc.state_bytes, target);
                assert_eq!(memory_counted(&raw const *acc), 100 + target);
                assert_eq!(
                    memory_usage(mem).committed,
                    100 + target,
                    "committed usage drifted after setting state slot to {target}"
                );
            }

            memory_free(mem);
        }
    }
}
