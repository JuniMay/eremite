//! Per-model routed expert cache with score-based eviction, priority read-ahead,
//! layer holds, lazy GPU residency mapping, and memory-pressure resizing.
//!
//! Each model supplies an [`ExpertLayout`] describing its scored layers, optional
//! pinned stage layers, and per-expert file spans. Background reader threads pull
//! predicted experts from uncached direct I/O into slots while demand reads take
//! priority on interactive worker threads. All intrusive memory-pool callbacks
//! and cross-thread reader loops operate exclusively through raw pointers so no
//! mutable reference aliases across re-entrant evictions or lock drops.
//!
//! Rust callers operate the store through [`ExpertStoreHandle`] wrapped in the
//! [`UnstartedExpertStore`], [`crate::traits::RunningExpertStore`],
//! [`ExpertStoreCell`], and [`crate::traits::LayerHold`] typestates.

use core::ffi::{c_double, c_int, c_uint, c_void};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicI32, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::base::{die_msg, is_shutdown_requested, monotonic_seconds};
use crate::bytes::{
    AlignedIoBytes, FileCacheBytes, FreeBytes, GIB, GuardPoolBytes, KeptFileCacheBytes, LayerCount,
    LogicalBytes, MIB, ModelBytes, PassRows, UsableBytes,
};
use crate::gpu::{
    Buf, Gpu, gpu_alloc, gpu_commit_residency, gpu_free, gpu_recommended_working_set,
    gpu_round_up_to_pages, gpu_set_resident, gpu_try_alloc,
};
use crate::memory::{
    MEMORY_DEFAULT_TIMES, Memory, MemoryAdmission, MemoryKind, MemoryRole, MemorySlot, MemoryTimes,
    memory_admit, memory_occupied, memory_read_system, memory_room, memory_set_limit,
    memory_set_reserve, memory_set_times, memory_slot_init, memory_slot_remove,
    memory_slot_set_role, memory_times, memory_touch, memory_usage, memory_yield_compression,
    memory_yield_if_pressured,
};
use crate::platform::system_memory::{
    SystemMemoryCounters, SystemMemoryPressure, read_compressed, read_counters, read_footprint,
    read_gpu_driver_bytes, read_pressure,
};
use crate::platform::threads::{
    ThreadsEvent, ThreadsPriority, threads_event_signal, threads_spawn,
};
use crate::traits::{
    ActiveRequestTarget, ExpertStoreBackend, ExpertStoreCell, LoadError, MinimumGuard,
    ResidencyMode, StoreBudget, UnstartedExpertStore,
};

/// Maximum routed experts per layer accepted by a store layout.
pub const EXPERT_STORE_EXPERTS_MAX: usize = 512;
/// Maximum file spans per expert accepted by a store layout.
pub const EXPERT_STORE_PARTS: usize = 8;
/// Default GiB kept available to other programs on the machine.
pub const EXPERT_STORE_RESERVE_GIB_DEFAULT: c_int = crate::limits::DEFAULT_RESERVE_GIB as c_int;
/// Minimum configurable GiB kept available to other programs.
pub const EXPERT_STORE_RESERVE_GIB_MIN: c_int = crate::limits::MIN_RESERVE_GIB as c_int;
/// Maximum configurable GiB kept available to other programs.
pub const EXPERT_STORE_RESERVE_GIB_MAX: c_int = crate::limits::MAX_MEMORY_GIB as c_int;
/// Number of per-pass variables exported for cooperative pass switching.
pub const EXPERT_STORE_PASS_VARIABLES: usize = 3;

/// Default seconds after swap-out during which an expert cache grows only into free pages.
const DEFAULT_FREE_PAGES_ONLY_AFTER_SWAPOUT: c_double = 300.0;
/// Default GiB that must stay free above reserve before an expert cache grows.
const DEFAULT_EXPERT_CACHE_GROWTH_MARGIN_GIB: c_double = 4.0;
/// Leave one eighth of Metal's recommended working set for new and recently removed mappings.
const GPU_HEADROOM_DIV: i64 = 8;
/// Start returning mappings when half the headroom has been used.
const GPU_TRIM_DIV: i64 = 2;

/// Default process memory settings applied whenever a field is zero or non-positive.
pub const EXPERT_STORE_DEFAULT_SETTINGS: MemorySettings = MemorySettings {
    model_gib: 0.0,
    reserve_gib: EXPERT_STORE_RESERVE_GIB_DEFAULT as c_double,
    times: MEMORY_DEFAULT_TIMES,
    free_pages_only_after_swapout: DEFAULT_FREE_PAGES_ONLY_AFTER_SWAPOUT,
    expert_cache_growth_margin_gib: DEFAULT_EXPERT_CACHE_GROWTH_MARGIN_GIB,
    gpu_memory_limit_margin_gib: 0.0,
};

/// Maximum byte length of a single sector-aligned direct-I/O read piece (2 MiB).
const IO_PIECE: u64 = 2 << 20;
/// Sentinel timestamp far in the past before any compression event.
const LONG_AGO: f64 = -1e9;
/// Maximum number of direct-I/O read pieces tracked per expert slot.
const MAX_SLOT_PIECES: usize = 16;
/// Bit shift packing a slot index above its 4-bit piece index in queue entries.
const PIECE_INDEX_BITS: u32 = 4;
/// Bit mask extracting the 4-bit piece index from a packed queue entry.
const PIECE_INDEX_MASK: u32 = 15;
/// Bit shift packing the store table index into demand-task context words.
const STORE_INDEX_SHIFT: u32 = 32;
/// Number of background reader threads spawned per started store.
const READERS: usize = 4;
/// Capacity of a store's power-of-two read-ahead piece ring buffer.
const QUEUE: usize = 1 << 14;
/// Maximum number of concurrent expert stores registered in one process.
const STORES: usize = 8;
/// Fractional tolerance divisor (1/16) separating uniform and per-layer slot sizes.
const SIZE_TOLERANCE_DIV: u64 = 16;
/// Forward passes over which selection score weight doubles.
const HALF_LIFE: f64 = 50.0;
/// Forward passes over which near-miss score weight doubles.
const NEAR_HALF_LIFE: f64 = 12.0;
/// Fraction of one selection awarded to each near-miss expert.
const NEAR_CREDIT: f64 = 0.5;
/// Upper bound `2^500` triggering history score rescaling back to weight `1.0`.
const SCORE_RESCALE_LIMIT: f64 = f64::from_bits(0x5f30_0000_0000_0000);
/// Maximum rank below which a fitting buffer is reused instead of converted.
const FIT_RANK: c_int = 64;
/// Active read-ahead list length above which stale entries are pruned before insert.
const PREFETCH_PRUNE_THRESHOLD: usize = 32;
/// Sentinel slot index reporting another pass loaded the expert while waiting.
const TAKE_RESIDENT: c_int = -2;
/// Maximum buffers an optional read-ahead returns during size conversion.
const CONVERT_OPTIONAL: c_int = 2;
/// Maximum buffers a demand request returns during size conversion.
const CONVERT_DEMAND: c_int = 4;
/// Minimum growth in process-local compressed bytes (16 MiB) treated as active squeeze.
const SELF_COMPRESS_THRESHOLD: u64 = 16 << 20;
/// Consecutive calm resize ticks required before raising slot or map ceilings.
const CALM_GROWTH_TICKS: c_int = 32;
/// Fraction divisor (1/4) of used units returned under critical OS memory pressure.
const CRITICAL_GIVE_DIV: c_int = 4;
/// Fraction divisor (1/16) of used units returned under warning pressure or squeeze.
const WARNING_GIVE_DIV: c_int = 16;
/// Fraction divisor (1/4) applied to spare headroom per calm growth step.
const GROWTH_STEP_DIV: u64 = 4;
/// Minimum account room in largest-slot units before probing cache growth.
const POOL_GROWTH_SLOTS: u64 = 4;
/// Experts submitted in parallel per preload batch.
const PRELOAD_BATCH: usize = 32;
/// Wait category for non-GPU, non-read cooperative pass waits.
const PASS_WAIT_OTHER: c_int = 0;
/// Wait category for direct-I/O read waits inside a cooperative pass.
const PASS_WAIT_READ: c_int = 2;
/// Reserve space for the current layer and read-ahead for the next one by default.
const DEFAULT_PASS_LAYERS: c_int = 2;
/// Index of demand read time in the shared SSD timing array.
const SSD_DEMAND_IDX: usize = 0;
/// Index of background read-ahead time in the shared SSD timing array.
const SSD_BACKGROUND_IDX: usize = 1;

/// One contiguous byte span of an expert inside an open file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FileSpan {
    /// Open file descriptor holding this span.
    pub fd: c_int,
    /// Byte offset where the span starts in the file.
    pub off: u64,
    /// Logical byte length of the span, or zero when absent.
    pub len: u64,
}

/// Optional callback invoked after every span of an expert finishes reading.
pub type ExpertTransformFn = unsafe extern "C" fn(
    context: *mut c_void,
    layer: c_int,
    expert: c_int,
    slot: *mut u8,
    at: *const u32,
    slot_bytes: u64,
);

/// Layout describing a model's routed experts and optional pinned stage layers.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExpertLayout {
    /// Total layers the store may hold.
    pub layers: c_int,
    /// Initial layers that share the score-evicted slot pool.
    pub scored_layers: c_int,
    /// Experts per layer, at most `EXPERT_STORE_EXPERTS_MAX`.
    pub experts: c_int,
    /// Experts selected by a single row in a scored layer.
    pub chosen: c_int,
    /// Experts per pinned stage layer, at most `experts`.
    pub stage_experts: c_int,
    /// Maximum spans per expert, at most `EXPERT_STORE_PARTS`.
    pub parts: c_int,
    /// Flattened `[layers][experts][parts]` table of file spans.
    pub span: *const FileSpan,
    /// Per-layer `[layers]` span counts, zero while unknown.
    pub spans: *const c_int,
    /// Extra trailing bytes written at the end of a slot by `transform`.
    pub extra: u64,
    /// Optional post-read transform run before the expert counts as ready.
    pub transform: Option<ExpertTransformFn>,
    /// Opaque context pointer passed to `transform`.
    pub context: *mut c_void,
}

/// Cumulative hit, miss, read-ahead, eviction, and latency counters for one store.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExpertStoreCounts {
    /// Requested experts found resident from prior demand.
    pub hits: u64,
    /// Requested experts not in memory when requested.
    pub misses: u64,
    /// Requested experts satisfied by a read-ahead slot.
    pub prefetch_hits: u64,
    /// Read-aheads started into slots.
    pub prefetches: u64,
    /// Total bytes read across demand and background reads.
    pub bytes: u64,
    /// Slots reused or returned after holding an expert.
    pub evictions: u64,
    /// Read-ahead hits whose reads were still running when requested.
    pub late: u64,
    /// Read-aheads cancelled before any reader claimed a piece.
    pub cancelled: u64,
    /// Experts replaced by substitutes.
    pub substituted: u64,
    /// Slots added back to GPU residency sets after being unmapped.
    pub remaps: u64,
    /// Slots returned when the store shrank for memory.
    pub given_back: u64,
    /// Uses recorded while decoding that raise eviction priority.
    pub decode_uses: u64,
    /// Decoded row selections found in memory from demand.
    pub row_own: u64,
    /// Decoded row selections found ready from read-ahead.
    pub row_ahead: u64,
    /// Decoded row selections found still reading from read-ahead.
    pub row_late: u64,
    /// Decoded row selections replaced by substitutes.
    pub row_sub: u64,
    /// Decoded row selections found only on disk.
    pub row_ssd: u64,
    /// Distinct experts chosen across rows of each small pass.
    pub row_unique: u64,
    /// Cumulative seconds spent waiting for reads.
    pub read_s: c_double,
}

impl ExpertStoreCounts {
    /// Empty counters for a model before its first pass.
    pub(crate) const ZERO: Self = Self {
        hits: 0,
        misses: 0,
        prefetch_hits: 0,
        prefetches: 0,
        bytes: 0,
        evictions: 0,
        late: 0,
        cancelled: 0,
        substituted: 0,
        remaps: 0,
        given_back: 0,
        decode_uses: 0,
        row_own: 0,
        row_ahead: 0,
        row_late: 0,
        row_sub: 0,
        row_ssd: 0,
        row_unique: 0,
        read_s: 0.0,
    };

    /// Combines disjoint work into one total for the whole cache.
    fn add(&mut self, part: &Self) {
        self.hits += part.hits;
        self.misses += part.misses;
        self.prefetch_hits += part.prefetch_hits;
        self.prefetches += part.prefetches;
        self.bytes += part.bytes;
        self.evictions += part.evictions;
        self.late += part.late;
        self.cancelled += part.cancelled;
        self.substituted += part.substituted;
        self.remaps += part.remaps;
        self.given_back += part.given_back;
        self.decode_uses += part.decode_uses;
        self.row_own += part.row_own;
        self.row_ahead += part.row_ahead;
        self.row_late += part.row_late;
        self.row_sub += part.row_sub;
        self.row_ssd += part.row_ssd;
        self.row_unique += part.row_unique;
        self.read_s += part.read_s;
    }
}

/// The phase that requested a selection or started a transfer.
/// Zero-initialized stores and slots start outside an inference pass.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertPhase {
    /// Weight loading, draft preparation and idle work.
    Other = 0,
    /// Processing the prompt.
    Prefill,
    /// Target decoding and verification, including rejected rows.
    Decode,
}

/// One counter block for each possible owner of an expert operation.
const PHASE_COUNT: usize = ExpertPhase::Decode as usize + 1;

/// Only completed bytes are updated by background reader threads.
#[repr(C)]
struct PhaseCounts {
    /// Counters owned by the engine thread.
    engine: ExpertStoreCounts,
    /// Bytes that finished for reads started in this phase.
    completed: AtomicU64,
}

impl PhaseCounts {
    /// Takes a consistent copy of the engine counters with the latest completed byte count.
    fn snapshot(&self) -> ExpertStoreCounts {
        ExpertStoreCounts {
            bytes: self.completed.load(Ordering::Relaxed),
            ..self.engine
        }
    }
}

/// Restores the previous accounting phase when the active pass returns.
#[must_use]
pub(crate) struct ExpertInterval {
    /// Stable phase slot swapped with the cooperative pass.
    owner: *mut ExpertPhase,
    /// Phase to restore on exit.
    previous: ExpertPhase,
}

impl ExpertInterval {
    /// Directs subsequent store events to one phase, including across cooperative waits.
    ///
    /// # Safety
    /// The engine owns this store until the guard drops on the same pass.
    pub(crate) unsafe fn begin(store: *mut ExpertStore, phase: ExpertPhase) -> Self {
        // SAFETY: The engine changes the phase only while running its owning pass.
        unsafe {
            let owner = &raw mut (*store).phase;
            Self {
                owner,
                previous: owner.replace(phase),
            }
        }
    }
}

impl Drop for ExpertInterval {
    fn drop(&mut self) {
        // SAFETY: The owning pass has resumed with its phase slot restored.
        unsafe { *self.owner = self.previous };
    }
}

/// Process-wide memory limits, reserve, timing intervals, and growth margins.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemorySettings {
    /// Maximum GiB of model memory, or zero for no explicit limit.
    pub model_gib: c_double,
    /// GiB kept available to other programs.
    pub reserve_gib: c_double,
    /// Timing parameters governing OS counter reads and eviction aging.
    pub times: MemoryTimes,
    /// Seconds after swap-out during which an expert cache grows only into free memory.
    pub free_pages_only_after_swapout: c_double,
    /// GiB that must stay free above the reserve for an expert cache to grow.
    pub expert_cache_growth_margin_gib: c_double,
    /// GPU mapping headroom in GiB. Zero scales it to the device's recommended working set.
    pub gpu_memory_limit_margin_gib: c_double,
}

/// Current storage location of one routed expert.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertPlace {
    /// Only on disk.
    OnSsd = 0,
    /// Resident in memory from demand.
    InMemory = 1,
    /// Resident in memory from a completed read-ahead.
    ReadAhead = 2,
    /// Assigned a read-ahead slot whose read is still in flight.
    BeingReadAhead = 3,
}

/// The source code for one selection in the route display and row counters.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteSource {
    /// Resident from prior demand.
    Memory = 0,
    /// Read ahead in time.
    Ahead = 1,
    /// Still being read when needed.
    Late = 2,
    /// Replaced by a resident expert.
    Substitute = 3,
    /// Requested from the SSD on demand.
    Ssd = 4,
}

impl From<ExpertPlace> for RouteSource {
    fn from(place: ExpertPlace) -> Self {
        match place {
            ExpertPlace::InMemory => Self::Memory,
            ExpertPlace::ReadAhead => Self::Ahead,
            ExpertPlace::BeingReadAhead => Self::Late,
            ExpertPlace::OnSsd => Self::Ssd,
        }
    }
}

impl RouteSource {
    /// Whether the row used a transfer, including a completed prefetch.
    pub(crate) const fn transferred(self) -> bool {
        matches!(self, Self::Ahead | Self::Late | Self::Ssd)
    }

    /// Counts one selection without borrowing the concurrently updated byte count.
    ///
    /// # Safety
    /// The engine thread owns the row counters of the live store.
    #[inline]
    pub(crate) unsafe fn count(self, stats: *mut ExpertStoreCounts) {
        // SAFETY: Only the engine updates these five fields.
        unsafe {
            match self {
                Self::Memory => (*stats).row_own += 1,
                Self::Ahead => (*stats).row_ahead += 1,
                Self::Late => (*stats).row_late += 1,
                Self::Substitute => (*stats).row_sub += 1,
                Self::Ssd => (*stats).row_ssd += 1,
            }
        }
    }
}

/// Ranks at most K unused experts. Equal scores keep the lower expert ID first.
#[inline]
pub(crate) fn top_unselected<const K: usize>(
    scores: &[f32],
    used: &[u8],
    out: &mut [i32; K],
    higher: impl Fn(f32, f32) -> bool,
) -> usize {
    const { assert!(K > 0) };
    debug_assert_eq!(scores.len(), used.len());
    let mut best = [0.0; K];
    let mut count = 0;
    for (e, (&score, &busy)) in scores.iter().zip(used).enumerate() {
        if busy != 0 || (count == K && !higher(score, best[K - 1])) {
            continue;
        }
        let mut rank = count.min(K - 1);
        while rank > 0 && higher(score, best[rank - 1]) {
            out[rank] = out[rank - 1];
            best[rank] = best[rank - 1];
            rank -= 1;
        }
        out[rank] = e as i32;
        best[rank] = score;
        count = (count + 1).min(K);
    }
    count
}

/// Collects each row's closest unselected experts once, in row and rank order.
pub(crate) fn near_miss_ids<const N: usize, const K: usize>(
    logits: &[[f32; N]],
    bias: &[f32; N],
    used: &[u8; N],
    out: &mut [i32; N],
    score: impl Fn(f32) -> f32,
    mut observe: impl FnMut(&[f32; N]),
) -> usize {
    let mut listed = [false; N];
    let mut n = 0;
    for row in logits {
        let scores = core::array::from_fn(|i| score(row[i]) + bias[i]);
        observe(&scores);
        let mut top = [0; K];
        let len = top_unselected(&scores, used, &mut top, |a, b| a > b);
        for &id in &top[..len] {
            if !listed[id as usize] {
                listed[id as usize] = true;
                out[n] = id;
                n += 1;
            }
        }
    }
    n
}

/// Scores a router logit before the per-expert bias on sigmoid routers.
pub(crate) fn sigmoid_score(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

use crate::engine::io::{IoPiece, io_read_piece, io_split_slice};
pub use crate::engine::pass::PassVariable;
use crate::engine::pass::{Pass, PassWait, pass_current, pass_wait};

/// Returns the padded direct-I/O region size holding `len` logical bytes.
#[inline]
const fn io_region(len: u64) -> u64 {
    AlignedIoBytes::region_for(LogicalBytes::new(len)).get()
}

// ---- Task-group and async dispatch bindings (GCD default or pthread pool) ----

#[cfg(not(threads_pthread))]
mod dispatch_ops {
    use super::*;

    /// macOS `QOS_CLASS_USER_INTERACTIVE` global queue identifier.
    const QOS_CLASS_USER_INTERACTIVE: isize = 33;
    /// Non-blocking poll timeout (`DISPATCH_TIME_NOW`).
    const DISPATCH_TIME_NOW: u64 = 0;
    /// Unbounded wait timeout (`DISPATCH_TIME_FOREVER`).
    const DISPATCH_TIME_FOREVER: u64 = u64::MAX;

    unsafe extern "C" {
        fn dispatch_group_create() -> *mut c_void;
        fn dispatch_release(obj: *mut c_void);
        fn dispatch_group_enter(group: *mut c_void);
        fn dispatch_group_leave(group: *mut c_void);
        fn dispatch_group_wait(group: *mut c_void, timeout: u64) -> isize;
        fn dispatch_group_notify_f(
            group: *mut c_void,
            queue: *mut c_void,
            context: *mut c_void,
            work: unsafe extern "C" fn(*mut c_void),
        );
        fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
        fn dispatch_async_f(
            queue: *mut c_void,
            context: *mut c_void,
            work: unsafe extern "C" fn(*mut c_void),
        );
    }

    /// Trampoline signaling a `ThreadsEvent` when a GCD group reaches zero.
    extern "C" fn signal_event(event: *mut c_void) {
        // SAFETY: `event` stays live until signaled per the pass-wait contract.
        unsafe { threads_event_signal(event.cast::<ThreadsEvent>()) };
    }

    /// Creates a new empty task group.
    pub(super) unsafe fn group_new() -> *mut c_void {
        // SAFETY: Allocates a retained `dispatch_group_t`.
        unsafe { dispatch_group_create() }
    }

    /// Releases a finished task group.
    pub(super) unsafe fn group_free(group: *mut c_void) {
        // SAFETY: Releases the retained `dispatch_group_t` once.
        unsafe { dispatch_release(group) };
    }

    /// Increments the group's pending count by one.
    pub(super) unsafe fn group_enter(group: *mut c_void) {
        // SAFETY: `group` is a live `dispatch_group_t`.
        unsafe { dispatch_group_enter(group) };
    }

    /// Decrements the group's pending count by one.
    pub(super) unsafe fn group_leave(group: *mut c_void) {
        // SAFETY: Balanced with a prior `group_enter`.
        unsafe { dispatch_group_leave(group) };
    }

    /// Returns whether the group's pending count is zero without blocking.
    pub(super) unsafe fn group_done(group: *mut c_void) -> bool {
        // SAFETY: Polls `group` with `DISPATCH_TIME_NOW`.
        unsafe { dispatch_group_wait(group, DISPATCH_TIME_NOW) == 0 }
    }

    /// Blocks until the group's pending count reaches zero.
    pub(super) unsafe fn group_wait(group: *mut c_void) {
        // SAFETY: Waits indefinitely on live `group`.
        unsafe {
            let _ = dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        }
    }

    /// Arranges for `event` to be signaled once `group` reaches zero.
    pub(super) unsafe fn group_notify(group: *mut c_void, event: *mut ThreadsEvent) {
        // SAFETY: `group` and `event` remain live until notification fires.
        unsafe {
            let queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_group_notify_f(group, queue, event.cast::<c_void>(), signal_event);
        }
    }

    /// Dispatches `work(context)` asynchronously on the interactive global queue.
    pub(super) unsafe fn async_interactive(context: *mut c_void, work: extern "C" fn(*mut c_void)) {
        // SAFETY: Dispatches onto the system interactive concurrent queue.
        unsafe {
            let queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_async_f(queue, context, work);
        }
    }
}

#[cfg(threads_pthread)]
mod dispatch_ops {
    use super::*;
    use crate::platform::threads::{
        ThreadsGroup, threads_async, threads_group_done, threads_group_enter, threads_group_free,
        threads_group_leave, threads_group_new, threads_group_notify, threads_group_wait,
    };

    /// Creates a new empty task group.
    pub(super) unsafe fn group_new() -> *mut c_void {
        threads_group_new().cast::<c_void>()
    }

    /// Releases a finished task group.
    pub(super) unsafe fn group_free(group: *mut c_void) {
        // SAFETY: Frees the pthread task group once.
        unsafe { threads_group_free(group.cast::<ThreadsGroup>()) };
    }

    /// Increments the group's pending count by one.
    pub(super) unsafe fn group_enter(group: *mut c_void) {
        // SAFETY: `group` is a live pthread task group.
        unsafe { threads_group_enter(group.cast::<ThreadsGroup>()) };
    }

    /// Decrements the group's pending count by one.
    pub(super) unsafe fn group_leave(group: *mut c_void) {
        // SAFETY: Balanced with a prior `group_enter`.
        unsafe { threads_group_leave(group.cast::<ThreadsGroup>()) };
    }

    /// Returns whether the group's pending count is zero without blocking.
    pub(super) unsafe fn group_done(group: *mut c_void) -> bool {
        // SAFETY: `group` is a live pthread task group.
        unsafe { threads_group_done(group.cast::<ThreadsGroup>()) != 0 }
    }

    /// Blocks until the group's pending count reaches zero.
    pub(super) unsafe fn group_wait(group: *mut c_void) {
        // SAFETY: `group` is a live pthread task group.
        unsafe { threads_group_wait(group.cast::<ThreadsGroup>()) };
    }

    /// Arranges for `event` to be signaled once `group` reaches zero.
    pub(super) unsafe fn group_notify(group: *mut c_void, event: *mut ThreadsEvent) {
        // SAFETY: `group` and `event` remain live until notification fires.
        unsafe { threads_group_notify(group.cast::<ThreadsGroup>(), event) };
    }

    /// Dispatches `work(context)` asynchronously on the interactive thread pool.
    pub(super) unsafe fn async_interactive(context: *mut c_void, work: extern "C" fn(*mut c_void)) {
        // SAFETY: Enqueues `work(context)` onto the global pthread pool.
        unsafe { threads_async(ptr::null_mut(), ThreadsPriority::Interactive, context, work) };
    }
}

// ---- Platform/GPU wrappers (direct calls in production, optional hooks in tests) ----

#[cfg(not(test))]
mod sys {
    use super::*;

    /// Returns current monotonic time in seconds.
    #[inline]
    pub(super) fn clock_now() -> f64 {
        monotonic_seconds()
    }

    /// Reads raw OS page counters.
    #[inline]
    pub(super) fn os_counters() -> SystemMemoryCounters {
        read_counters()
    }

    /// Reads current OS memory pressure level.
    #[inline]
    pub(super) fn os_pressure() -> SystemMemoryPressure {
        read_pressure()
    }

    /// Reads this process's physical memory footprint in bytes.
    #[inline]
    pub(super) fn os_footprint() -> u64 {
        read_footprint()
    }

    /// Reads this process's compressed memory in bytes.
    #[inline]
    pub(super) fn os_compressed(peak: bool) -> u64 {
        read_compressed(peak)
    }

    /// Reads the GPU driver's resident system memory in bytes.
    #[inline]
    pub(super) fn os_gpu_driver() -> u64 {
        read_gpu_driver_bytes()
    }

    /// Returns Metal's recommended working-set size in bytes.
    #[inline]
    pub(super) unsafe fn working_set(gpu: *mut Gpu) -> u64 {
        // SAFETY: Forwarded directly to the Metal shim.
        unsafe { gpu_recommended_working_set(gpu) }
    }

    /// Rounds `size` up to whole hardware pages.
    #[inline]
    pub(super) unsafe fn round_pages(size: usize) -> usize {
        // SAFETY: Forwarded directly to the Metal shim.
        unsafe { gpu_round_up_to_pages(size) }
    }

    /// Allocates a required GPU buffer or aborts.
    #[inline]
    pub(super) unsafe fn alloc_buf(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
        // SAFETY: Forwarded directly to the Metal shim.
        unsafe { gpu_alloc(gpu, slot, size) }
    }

    /// Attempts to allocate a GPU buffer under `mode`.
    #[inline]
    pub(super) unsafe fn try_alloc_buf(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: usize,
        mode: MemoryAdmission,
    ) -> Buf {
        // SAFETY: Forwarded directly to the Metal shim.
        unsafe { gpu_try_alloc(gpu, slot, size, mode) }
    }

    /// Frees a GPU buffer and releases its memory-slot claim.
    #[inline]
    pub(super) unsafe fn free_buf(b: *mut Buf) {
        // SAFETY: Forwarded directly to the Metal shim.
        unsafe { gpu_free(b) };
    }

    /// Adds or removes `b` from the GPU queue's residency sets.
    #[inline]
    pub(super) unsafe fn set_resident(b: *const Buf, resident: c_int) {
        // SAFETY: Forwarded directly to the Metal shim.
        unsafe { gpu_set_resident(b, resident) };
    }

    /// Commits pending GPU residency-set changes.
    #[inline]
    pub(super) unsafe fn commit_residency(gpu: *mut Gpu) {
        // SAFETY: Forwarded directly to the Metal shim.
        unsafe { gpu_commit_residency(gpu) };
    }

    /// Spawns one detached reader thread at `priority`.
    #[inline]
    pub(super) unsafe fn spawn_reader(
        priority: ThreadsPriority,
        entry: extern "C" fn(*mut c_void) -> *mut c_void,
        ctx: *mut c_void,
    ) {
        // SAFETY: Forwarded directly to `threads_spawn`.
        unsafe { threads_spawn(priority, entry, ctx) };
    }

    /// Dispatches one demand read piece on an interactive worker.
    #[inline]
    pub(super) unsafe fn submit_demand_work(
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    ) {
        // SAFETY: Forwarded directly to the active thread backend.
        unsafe { dispatch_ops::async_interactive(context, work) };
    }
}

#[cfg(test)]
mod sys {
    use super::*;
    use core::cell::RefCell;

    /// Hardware page size used by the test buffer allocator (16 KiB on Apple silicon).
    pub(super) const TEST_PAGE_BYTES: usize = 16 * 1024;

    /// Optional thread-local stand-ins enabling deterministic, GPU-free unit tests.
    #[derive(Clone, Copy)]
    pub(super) struct Hooks {
        /// Optional monotonic clock override.
        pub now: Option<fn() -> f64>,
        /// Optional OS page-counter override.
        pub counters: Option<fn() -> SystemMemoryCounters>,
        /// Optional OS pressure-level override.
        pub pressure: Option<fn() -> SystemMemoryPressure>,
        /// Optional process physical footprint override.
        pub footprint: Option<fn() -> u64>,
        /// Optional process compressed-byte override.
        pub compressed: Option<fn(bool) -> u64>,
        /// Optional GPU driver resident-byte override.
        pub gpu_driver: Option<fn() -> u64>,
        /// Optional GPU working-set override.
        pub working_set: Option<fn() -> u64>,
        /// When true, buffer allocation uses `libc::malloc` instead of Metal.
        pub host_buffers: bool,
        /// When false, `spawn_reader` becomes a no-op so tests inspect queues cleanly.
        pub spawn_readers: bool,
        /// When true, demand work is recorded locally instead of dispatched asynchronously.
        pub defer_demand: bool,
        /// Optional callback recording residency additions and removals.
        pub on_resident: Option<fn(bool)>,
        /// Optional callback recording residency commits.
        pub on_commit: Option<fn()>,
    }

    impl Default for Hooks {
        fn default() -> Self {
            Self {
                now: None,
                counters: None,
                pressure: None,
                footprint: None,
                compressed: None,
                gpu_driver: None,
                working_set: None,
                host_buffers: false,
                spawn_readers: true,
                defer_demand: false,
                on_resident: None,
                on_commit: None,
            }
        }
    }

    /// Pending deferred demand read entry saved while `defer_demand` is active.
    pub(super) struct DeferredTask {
        /// Opaque encoded store/slot/piece context word.
        context: usize,
        /// Demand-read callback to execute when flushed.
        work: extern "C" fn(*mut c_void),
    }

    std::thread_local! {
        /// Active thread-local hook table (`None` uses real OS and Metal calls).
        pub(super) static HOOKS: RefCell<Option<Hooks>> = const { RefCell::new(None) };
        /// Queue of deferred demand tasks accumulated during deterministic tests.
        static DEFERRED: RefCell<Vec<DeferredTask>> = const { RefCell::new(Vec::new()) };
    }

    /// Runs every deferred demand task queued on the current thread in FIFO order.
    pub(super) fn run_deferred() {
        loop {
            let batch = DEFERRED.with(|q| core::mem::take(&mut *q.borrow_mut()));
            if batch.is_empty() {
                break;
            }
            for task in batch {
                (task.work)(task.context as *mut c_void);
            }
        }
    }

    /// Clears any unexecuted deferred demand tasks on the current thread.
    pub(super) fn clear_deferred() {
        DEFERRED.with(|q| q.borrow_mut().clear());
    }

    /// Returns active hooks if installed on this thread.
    fn current() -> Option<Hooks> {
        HOOKS.with(|slot| *slot.borrow())
    }

    /// Returns current monotonic time in seconds.
    pub(super) fn clock_now() -> f64 {
        if let Some(f) = current().and_then(|h| h.now) {
            return f();
        }
        monotonic_seconds()
    }

    /// Reads raw OS page counters.
    pub(super) fn os_counters() -> SystemMemoryCounters {
        if let Some(f) = current().and_then(|h| h.counters) {
            return f();
        }
        read_counters()
    }

    /// Reads current OS memory pressure level.
    pub(super) fn os_pressure() -> SystemMemoryPressure {
        if let Some(f) = current().and_then(|h| h.pressure) {
            return f();
        }
        read_pressure()
    }

    /// Reads this process's physical memory footprint in bytes.
    pub(super) fn os_footprint() -> u64 {
        if let Some(f) = current().and_then(|h| h.footprint) {
            return f();
        }
        read_footprint()
    }

    /// Reads this process's compressed memory in bytes.
    pub(super) fn os_compressed(peak: bool) -> u64 {
        if let Some(f) = current().and_then(|h| h.compressed) {
            return f(peak);
        }
        read_compressed(peak)
    }

    /// Reads the GPU driver's resident system memory in bytes.
    pub(super) fn os_gpu_driver() -> u64 {
        if let Some(f) = current().and_then(|h| h.gpu_driver) {
            return f();
        }
        read_gpu_driver_bytes()
    }

    /// Returns Metal's recommended working-set size in bytes.
    pub(super) unsafe fn working_set(gpu: *mut Gpu) -> u64 {
        if let Some(f) = current().and_then(|h| h.working_set) {
            return f();
        }
        // SAFETY: Forwarded to the Metal shim when no test hook is installed.
        unsafe { gpu_recommended_working_set(gpu) }
    }

    /// Rounds `size` up to whole hardware pages.
    pub(super) unsafe fn round_pages(size: usize) -> usize {
        if current().is_some_and(|h| h.host_buffers) {
            let mask = TEST_PAGE_BYTES - 1;
            return size.saturating_add(mask) & !mask;
        }
        // SAFETY: Forwarded to the Metal shim when no test hook is installed.
        unsafe { gpu_round_up_to_pages(size) }
    }

    /// Allocates a test host buffer filled with `0xaa` so zero-reads stand out.
    unsafe fn alloc_host_buf(slot: *mut MemorySlot, size: usize) -> Buf {
        let alloc_len = size.max(1);
        // SAFETY: Allocates plain heap bytes freed by `free_buf`.
        let p = unsafe { libc::malloc(alloc_len).cast::<u8>() };
        if p.is_null() {
            die_msg("out of memory in test buffer allocation");
        }
        // SAFETY: `p` points to `alloc_len` writable bytes.
        unsafe { ptr::write_bytes(p, 0xaa, alloc_len) };
        Buf {
            gpu: ptr::null_mut(),
            obj: p.cast::<c_void>(),
            ptr: p,
            size,
            off: 0,
            address: p as usize as u64,
            memory: slot,
            allocated: size,
        }
    }

    /// Allocates a required buffer using either host memory (under test hooks) or Metal.
    pub(super) unsafe fn alloc_buf(gpu: *mut Gpu, slot: *mut MemorySlot, size: usize) -> Buf {
        if current().is_some_and(|h| h.host_buffers) {
            if !slot.is_null() {
                // SAFETY: Claims required bytes in the caller's live `MemorySlot`.
                let ok = unsafe {
                    crate::memory::memory_claim(slot, size as u64, MemoryAdmission::Required)
                };
                if ok == 0 {
                    die_msg("test memory pool refused required allocation");
                }
            }
            // SAFETY: Allocates heap storage matching `free_buf`.
            return unsafe { alloc_host_buf(slot, size) };
        }
        // SAFETY: Forwarded to the Metal shim.
        unsafe { gpu_alloc(gpu, slot, size) }
    }

    /// Attempts to allocate a buffer under `mode` using host memory or Metal.
    pub(super) unsafe fn try_alloc_buf(
        gpu: *mut Gpu,
        slot: *mut MemorySlot,
        size: usize,
        mode: MemoryAdmission,
    ) -> Buf {
        if current().is_some_and(|h| h.host_buffers) {
            if !slot.is_null() {
                // SAFETY: Attempts admission in the caller's live `MemorySlot`.
                let ok = unsafe { crate::memory::memory_claim(slot, size as u64, mode) };
                if ok == 0 {
                    return Buf::default();
                }
            }
            // SAFETY: Allocates heap storage matching `free_buf`.
            return unsafe { alloc_host_buf(slot, size) };
        }
        // SAFETY: Forwarded to the Metal shim.
        unsafe { gpu_try_alloc(gpu, slot, size, mode) }
    }

    /// Frees a buffer created by `alloc_buf` or `try_alloc_buf`.
    pub(super) unsafe fn free_buf(b: *mut Buf) {
        if current().is_some_and(|h| h.host_buffers) {
            // SAFETY: Releases optional memory claim and frees heap pointer once.
            unsafe {
                if !(*b).memory.is_null() {
                    crate::memory::memory_release((*b).memory, (*b).allocated as u64);
                }
                libc::free((*b).ptr.cast::<c_void>());
                *b = Buf::default();
            }
            return;
        }
        // SAFETY: Forwarded to the Metal shim.
        unsafe { gpu_free(b) };
    }

    /// Records or forwards GPU residency state updates.
    pub(super) unsafe fn set_resident(b: *const Buf, resident: c_int) {
        if let Some(h) = current()
            && h.host_buffers
        {
            if let Some(cb) = h.on_resident {
                cb(resident != 0);
            }
            return;
        }
        // SAFETY: Forwarded to the Metal shim.
        unsafe { gpu_set_resident(b, resident) };
    }

    /// Records or forwards GPU residency commits.
    pub(super) unsafe fn commit_residency(gpu: *mut Gpu) {
        if let Some(h) = current()
            && h.host_buffers
        {
            if let Some(cb) = h.on_commit {
                cb();
            }
            return;
        }
        // SAFETY: Forwarded to the Metal shim.
        unsafe { gpu_commit_residency(gpu) };
    }

    /// Spawns a reader thread unless disabled by active test hooks.
    pub(super) unsafe fn spawn_reader(
        priority: ThreadsPriority,
        entry: extern "C" fn(*mut c_void) -> *mut c_void,
        ctx: *mut c_void,
    ) {
        if current().is_some_and(|h| !h.spawn_readers) {
            return;
        }
        // SAFETY: Forwarded to `threads_spawn`.
        unsafe { threads_spawn(priority, entry, ctx) };
    }

    /// Dispatches or defers one demand read task.
    pub(super) unsafe fn submit_demand_work(
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    ) {
        if current().is_some_and(|h| h.defer_demand) {
            DEFERRED.with(|q| {
                q.borrow_mut().push(DeferredTask {
                    context: context as usize,
                    work,
                });
            });
            return;
        }
        // SAFETY: Forwarded to the active thread backend.
        unsafe { dispatch_ops::async_interactive(context, work) };
    }
}

// ---- Global shared state across stores (atomics and mutexes; no `static mut`) ----

/// Reserve bytes kept available to other programs across every store.
static RESERVE: AtomicU64 = AtomicU64::new(0);
/// Process-wide cache settings with defaults resolved.
static CACHE_SETTINGS: Mutex<MemorySettings> = Mutex::new(EXPERT_STORE_DEFAULT_SETTINGS);
/// Registry of active stores indexed by `ExpertStore::index`.
static STORES_TABLE: [AtomicPtr<ExpertStore>; STORES] =
    [const { AtomicPtr::new(ptr::null_mut()) }; STORES];
/// Number of registered entries populated at the head of `STORES_TABLE`.
static NSTORES: AtomicUsize = AtomicUsize::new(0);
/// Mutex serializing store registration in `STORES_TABLE`.
static STORES_REG_LOCK: Mutex<()> = Mutex::new(());
/// The last reduction shared by all stores while the OS updates its counters.
struct CacheRelease {
    /// Monotonic time when the cache reduced its limit.
    at: f64,
    /// Available bytes observed before the reduction.
    available: u64,
}

/// Pending release shared across stores to avoid returning the same bytes twice.
static LAST_RELEASE: Mutex<CacheRelease> = Mutex::new(CacheRelease {
    at: LONG_AGO,
    available: 0,
});
/// Shared `Memory` controller followed by all stores, or null before configuration.
static CACHE_MEMORY: AtomicPtr<Memory> = AtomicPtr::new(ptr::null_mut());
/// Cached flag enabling stderr trace lines when `EREMITE_CACHE_TRACE` is set.
static CACHE_TRACE: OnceLock<bool> = OnceLock::new();

/// Shared SSD timing counters summed across every store's expert reads.
struct SsdTiming {
    /// Number of reads currently executing.
    reads: i32,
    /// Monotonic start time of the current unbroken busy interval.
    since: f64,
    /// Completed busy seconds with at least one read in flight.
    busy: f64,
    /// Summed per-read durations: index 0 is demand, index 1 is background.
    read: [f64; 2],
}

/// Mutex protecting process-wide SSD busy and per-class read timings.
static SSD_TIMING: Mutex<SsdTiming> = Mutex::new(SsdTiming {
    reads: 0,
    since: 0.0,
    busy: 0.0,
    read: [0.0, 0.0],
});

/// Returns a snapshot of the active resolved memory settings.
fn load_settings() -> MemorySettings {
    *CACHE_SETTINGS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records the start of one expert read and returns its monotonic timestamp.
fn ssd_begin() -> f64 {
    let t = sys::clock_now();
    let mut timing = SSD_TIMING.lock().unwrap_or_else(|e| e.into_inner());
    if timing.reads == 0 {
        timing.since = t;
    }
    timing.reads += 1;
    t
}

/// Records completion of one expert read started at `began`.
fn ssd_end(class_idx: usize, began: f64) {
    let t = sys::clock_now();
    let mut timing = SSD_TIMING.lock().unwrap_or_else(|e| e.into_inner());
    timing.read[class_idx] += t - began;
    timing.reads -= 1;
    if timing.reads == 0 {
        timing.busy += t - timing.since;
    }
}

/// C-ABI counter-reader callback installed on the shared `Memory` controller.
unsafe extern "C" fn read_os_counters_cb() -> SystemMemoryCounters {
    sys::os_counters()
}

/// Reads kernel page counters and writes available bytes to `available`.
unsafe fn read_counters_mem(available: &mut u64) -> SystemMemoryCounters {
    let mem = CACHE_MEMORY.load(Ordering::Acquire);
    if !mem.is_null() {
        // SAFETY: `mem` points to the live configured `Memory` controller.
        return unsafe { memory_read_system(mem, available) };
    }
    let c = sys::os_counters();
    *available = c.free;
    c
}

/// Decomposes total usable bytes into free RAM, reclaimable file cache, and guard pool.
pub(crate) fn startup_memory_parts(avail: u64, free: u64, guard: u64) -> UsableBytes {
    let free_bytes = FreeBytes::new(free);
    let guard_bytes = GuardPoolBytes::new(guard);
    let ext_avail = avail.saturating_sub(guard_bytes.get());
    let reclaimable = FileCacheBytes::new(ext_avail.saturating_sub(free_bytes.get()))
        .reclaimable_above(KeptFileCacheBytes::new(0));
    UsableBytes::from_parts(free_bytes, reclaimable, guard_bytes)
}

/// Allocates zeroed storage for `count` items of `T` via `libc::calloc`, dying on failure.
fn alloc_zeroed_array<T>(count: usize) -> *mut T {
    let elem = core::mem::size_of::<T>();
    let items = count.max(1);
    // SAFETY: Standard C zeroed heap allocation checked immediately for null.
    let ptr_mem = unsafe { libc::calloc(items, elem).cast::<T>() };
    if ptr_mem.is_null() {
        let bytes = items.saturating_mul(elem);
        die_msg(&format!("out of memory ({bytes} bytes)"));
    }
    ptr_mem
}

/// Converts a `usize` count or index to `c_int`, aborting with `label` on overflow.
fn to_c_int(value: usize, label: &str) -> c_int {
    c_int::try_from(value).unwrap_or_else(|_| die_msg(label))
}

// ---- Core `Slot` and `ExpertStore` structures ----

/// One buffer slot holding an expert's concatenated direct-I/O spans.
/// Compact hot slot fields scanned during recency updates, score aging, and eviction.
#[repr(C)]
#[derive(Clone, Copy)]
struct SlotMeta {
    /// Previous (more recent) slot index in the recency list, or `-1`.
    prev: c_int,
    /// Next (less recent) slot index in the recency list, or `-1`.
    next: c_int,
    /// Layer index currently assigned to this slot.
    layer: i16,
    /// Expert index currently assigned to this slot, or `-1` when empty.
    expert: i16,
    /// Active GPU-work hold count preventing eviction or unmapping.
    holds: c_uint,
    /// Byte size of the slot's current buffer, or zero when unallocated.
    buf_size: u64,
}

#[repr(C)]
struct Slot {
    /// Underlying GPU (or test host) buffer descriptor.
    b: Buf,
    /// Byte offsets inside `b` where each span's payload begins.
    at: [u32; EXPERT_STORE_PARTS],
    /// Layer index currently assigned to this slot.
    layer: i16,
    /// Expert index currently assigned to this slot, or `-1` when empty.
    expert: i16,
    /// Non-zero while protected as an unread predicted expert.
    prefetched: c_int,
    /// Pass that predicted this slot; only that pass may cancel or demote it.
    issuer: *const Pass,
    /// Non-zero for stage slots exempt from scored eviction and unmapping.
    pinned: c_int,
    /// Non-zero when mapped after the last residency-set commit.
    fresh: c_int,
    /// Non-zero while this slot index is queued for residency-commit flag clearing.
    fresh_listed: u8,
    /// Requesting phase, fixed until the last outstanding piece completes.
    phase: ExpertPhase,
    /// Non-zero while registered in the GPU queue's residency sets.
    mapped: c_int,
    /// Non-zero after this buffer has been mapped at least once.
    mapped_once: c_int,
    /// Score-clock token number when this slot was last used or queued.
    used: u64,
    /// Active GPU-work hold count preventing eviction or unmapping.
    holds: c_uint,
    /// Active task group for an in-flight or unreaped load, or null.
    loading: *mut c_void,
    /// Signals that both input matrices are ready while the down projection may still be loading.
    inputs: *mut c_void,
    /// Length of the prefix covering every input byte.
    input_pieces: usize,
    /// Count of input pieces pending or discarded.
    inputs_left: AtomicI32,
    /// Direct-I/O read pieces for the current load.
    piece: [IoPiece; MAX_SLOT_PIECES],
    /// Number of valid entries in `piece`.
    npiece: c_int,
    /// Non-zero when the current load holds a read-ahead admission.
    background_load: c_int,
    /// Non-zero when the current load holds a decoding read-ahead admission.
    decode_load: c_int,
    /// Count of pieces neither completed nor dropped yet.
    unfinished: AtomicI32,
    /// Per-piece ownership flags (`1` once claimed by reader, demand, or cancel).
    taken: [AtomicU8; MAX_SLOT_PIECES],
    /// Count of pieces completely read from disk.
    read: AtomicI32,
    /// Total bytes written by the current load when all pieces succeed.
    extent: u64,
    /// High-water bytes written into `b` by completed loads.
    written: u64,
    /// Intrusive accounting slot registered in the shared `Memory` controller.
    memory: MemorySlot,
    /// Owning store back-pointer for memory-pool eviction callbacks.
    store: *mut ExpertStore,
}

/// One model's store of routed experts, scoring tables, slots, and reader queue.
#[repr(C)]
pub struct ExpertStore {
    /// Registration index inside `STORES_TABLE`.
    index: c_int,
    /// GPU handle on which slot buffers are allocated.
    gpu: *mut Gpu,
    /// Count of other concurrent passes with GPU work besides the running one.
    other_passes: AtomicI32,
    /// Active phase, saved and restored with the other pass variables.
    phase: ExpertPhase,
    /// A single pass releases a layer before holding experts from the next one.
    sequential_layers: bool,
    /// New prompt buffers use the current layer's span lengths.
    layer_sized_prefill: bool,
    /// Store-wide counters separated by the phase that initiated each operation.
    traffic: [PhaseCounts; PHASE_COUNT],
    /// Total layers described by the layout.
    layers: c_int,
    /// Number of layers sharing the score-evicted slot pool.
    scored_layers: c_int,
    /// Experts per layer.
    experts: c_int,
    /// Experts selected per row in a scored layer.
    chosen: c_int,
    /// Experts per pinned stage layer.
    stage_experts: c_int,
    /// Maximum spans per expert.
    parts: c_int,
    /// Byte range that the second projection reads from a single-span expert.
    down: core::ops::Range<u64>,
    /// Caller-owned flattened `[layers][experts][parts]` file-span array.
    span: *const FileSpan,
    /// Caller-owned `[layers]` span-count array.
    spans: *const c_int,
    /// Extra trailing bytes appended for `transform` (zero without a transform).
    extra: u64,
    /// Optional post-read transform callback.
    transform: Option<ExpertTransformFn>,
    /// Opaque context pointer passed to `transform`.
    context: *mut c_void,
    /// Byte size of the largest scored expert slot (including extra bytes).
    slot_size: u64,
    /// Per-layer `[scored_layers]` byte sizes, zero while unknown.
    layer_bytes: *mut u64,
    /// Non-zero when scored layers vary by more than 1/16 and use per-layer sizes.
    sized: c_int,
    /// Allocated byte total across scored slots.
    bytes: u64,
    /// Mapped byte total across scored slots in GPU residency sets.
    mapped_bytes: u64,
    /// Budget in largest-slot units, including any room beyond a full scored pool for stage pins.
    max_cap: c_int,
    /// Number of size conversions that returned buffers for another size.
    conversions: u64,
    /// Monotonic token step counter for score aging and current-token checks.
    token: u64,
    /// Heap array of `max_slots + npinned` slots, or null before startup.
    slots: *mut Slot,
    /// Compact parallel metadata array of `max_slots + npinned` entries.
    meta: *mut SlotMeta,
    /// Current prompt layer (`-1` while decoding); swapped per cooperative pass.
    pass_layer: c_int,
    /// Parent backbone `MemorySlot` that expert slots depend on, or null.
    cache_backbone: *mut MemorySlot,
    /// Non-zero while a request runs and recent/current slots are spared.
    cache_busy: c_int,
    /// Slots reserved for the experts the active passes can hold at once.
    minimum_slots: c_int,
    /// Monotonic timestamp of the last cache-growth admission probe.
    last_pool_growth: f64,
    /// Flattened `[layers][experts]` map from expert to slot index, or `-1`.
    where_map: *mut i16,
    /// Per-layer `[layers]` generation counter bumped on every placement change.
    generation: *mut u64,
    /// Cached generation at which each layer was last confirmed reachable.
    ready_generation: *mut u64,
    /// Cached unmap counter at which each layer was last confirmed reachable.
    ready_unmaps: *mut u64,
    /// Cumulative unmap operations performed during residency trimming.
    unmaps: u64,
    /// Monotonic counter incremented on every slot eviction, release, or unmap.
    eviction_gen: u64,
    /// Non-zero when at least one mapped slot has not yet been committed.
    any_fresh: c_int,
    /// Slot indices marked fresh since the last residency-set commit.
    fresh_list: *mut c_int,
    /// Number of valid entries queued in `fresh_list`.
    nfresh: c_int,
    /// Number of linked scored slots currently holding cancelled empty entries.
    cancelled_empty: c_int,
    /// Per-layer `[layers]` lists of slot indices with active read-ahead protection.
    prefetch_lists: *mut Vec<c_int>,
    /// Count of currently allocated scored slots.
    nslots: c_int,
    /// Current slot limit (or byte limit in `slot_size` units when sized).
    cap: c_int,
    /// Total allocated entries in the scored portion of `slots`.
    max_slots: c_int,
    /// Stack of free scored slot indices.
    free_list: *mut c_int,
    /// Number of indices currently stored in `free_list`.
    nfree: c_int,
    /// Number of dedicated stage slot descriptors after `max_slots`.
    npinned: c_int,
    /// Configure each draft expert as pinned when its router first selects it.
    pin_on_use: bool,
    /// Dedicated stage slots claimed on first use, including temporarily evicted pins.
    pins_claimed: c_int,
    /// Count of currently mapped scored slots.
    nmapped: c_int,
    /// Current mapped slot limit (or mapped byte limit in `slot_size` units).
    mcap: c_int,
    /// Worst-case stage reservation for admission, including unused experts.
    pinned_bytes: u64,
    /// Currently resident bytes across allocated pinned stage slots.
    pinned_resident_bytes: u64,
    /// Byte size of one pinned stage slot.
    pinned_slot_size: u64,
    /// Non-zero once layout span sizes have been scanned.
    layout_ready: c_int,
    /// Most recently used scored slot index, or `-1`.
    head: c_int,
    /// Least recently used scored slot index, or `-1`.
    tail: c_int,
    /// Current token's selection score weight.
    weight: f64,
    /// Flattened `[layers][experts]` accumulated selection history.
    escore: *mut f64,
    /// Decode selections and repeated prompt demand used to protect hot slots during prefill.
    dscore: *mut f64,
    /// Relative weight of recent router choices and near misses.
    recent_weight: f64,
    /// Credit for a decode selection on the shorter history clock.
    recent_selection: f64,
    /// Newly demanded decode slots since the last pass.
    demand_fills: u64,
    /// Completed pieces plus half of in-flight pieces at demand, in half-piece units.
    served_halves: u64,
    /// All pieces of useful forecasts, counted twice.
    possible_halves: u64,
    /// Current weight for short-term history.
    near_weight: f64,
    /// Flattened `[layers][experts]` near misses and optional recent selections.
    nscore: *mut f64,
    /// Per-slot cached eviction priority (`+inf` free, `-inf` empty cancelled).
    score: *mut f64,
    /// Circular ring of packed `slot << 4 | piece` read-ahead entries.
    queue: [u32; QUEUE],
    /// Wrapping head cursor for the reader queue.
    qhead: u32,
    /// Wrapping tail cursor for the reader queue.
    qtail: u32,
    /// Priority key per queued piece (`[0, layers)` decode, `[layers, 2*layers)` prompt).
    qlayer: [u16; QUEUE],
    /// Mutex guarding `queue`, `qlayer`, `qhead`, `qtail`, and `taken` checks.
    qlock: libc::pthread_mutex_t,
    /// Condition variable waking readers and blocked queue producers.
    qcond: libc::pthread_cond_t,
    /// Count of queued and executing demand pieces.
    demand: AtomicI32,
    /// Demand pieces in one expert, or zero when demand reads run alone.
    overlap_pieces: c_int,
    /// Count of all in-flight read-ahead slots (decode plus prompt).
    prefetching: AtomicI32,
    /// Count of in-flight decoding read-ahead slots.
    decode_prefetching: AtomicI32,
    /// Layer currently being made resident; swapped per cooperative pass.
    serving: c_int,
    /// Total active expert hold references across all scored slots.
    held_references: c_uint,
    /// Per-layer `[layers]` whole-layer hold counts.
    layer_holds: *mut c_uint,
    /// Previous observation of this process's own compressed bytes.
    own_compressed: u64,
    /// Consecutive calm resize ticks for `cap` growth.
    calm: c_int,
    /// Non-zero once `own_compressed` holds an initial baseline.
    init: c_int,
    /// Last monotonic timestamp when local compression squeezed this cache.
    #[allow(dead_code)]
    bad: f64,
    /// Consecutive calm resize ticks for `mcap` growth.
    calm_map: c_int,
    /// Monotonic timestamp when GPU residency excess was last unmapped.
    unmapped: f64,
    /// Cached reading of the GPU driver's resident bytes.
    gpu_driver_bytes: u64,
    /// Monotonic timestamp when `gpu_driver_bytes` was last sampled.
    gpu_driver_at: f64,
}

// ---- Indexing and geometry helpers ----

/// Returns the flattened `[layer][expert]` key index.
#[inline]
unsafe fn expert_key(st: *const ExpertStore, layer: c_int, expert: c_int) -> usize {
    // SAFETY: Caller supplies valid `st` and in-bounds indices.
    unsafe { (layer as usize) * ((*st).experts as usize) + (expert as usize) }
}

/// Returns the current slot index for `(layer, expert)`, or `-1` when absent.
#[inline]
unsafe fn where_get(st: *const ExpertStore, layer: c_int, expert: c_int) -> c_int {
    // SAFETY: Caller ensures `st`, `layer`, and `expert` are in bounds.
    unsafe { c_int::from(*(*st).where_map.add(expert_key(st, layer, expert))) }
}

/// Returns a pointer to span `k` of `(layer, expert)`.
#[inline]
unsafe fn span_ptr(
    st: *const ExpertStore,
    layer: c_int,
    expert: c_int,
    k: c_int,
) -> *const FileSpan {
    // SAFETY: Caller ensures `st`, `layer`, `expert`, and `k` are in bounds.
    unsafe {
        let base = expert_key(st, layer, expert) * ((*st).parts as usize) + (k as usize);
        (*st).span.add(base)
    }
}

/// Returns Metal's recommended working set, or `i64::MAX` when Metal reports none.
unsafe fn gpu_target(st: *const ExpertStore) -> i64 {
    // SAFETY: Reads `st.gpu` and queries the GPU working set.
    let target = unsafe { sys::working_set((*st).gpu) };
    if target != 0 {
        i64::try_from(target).unwrap_or(i64::MAX)
    } else {
        i64::MAX
    }
}

/// Returns the configured or device-relative headroom in bytes for GPU mappings.
fn gpu_headroom(target: i64, settings: &MemorySettings) -> i64 {
    if target == i64::MAX {
        0
    } else if settings.gpu_memory_limit_margin_gib > 0.0 {
        (settings.gpu_memory_limit_margin_gib * GIB) as i64
    } else {
        target / GPU_HEADROOM_DIV
    }
}

/// Returns recommended GPU working set less cached GPU driver resident bytes.
unsafe fn gpu_room(st: *mut ExpertStore, target: i64) -> i64 {
    // SAFETY: Uses raw pointer access on `st`.
    unsafe {
        if target == i64::MAX {
            return i64::MAX;
        }
        let t = sys::clock_now();
        let interval = load_settings().times.available_memory_reading_interval;
        if (*st).gpu_driver_at == 0.0 || t - (*st).gpu_driver_at >= interval {
            (*st).gpu_driver_bytes = sys::os_gpu_driver();
            (*st).gpu_driver_at = t;
        }
        let driver = i64::try_from((*st).gpu_driver_bytes).unwrap_or(i64::MAX);
        target.saturating_sub(driver)
    }
}

/// Returns whether slot `s` is pinned by an expert hold or a whole-layer hold.
#[inline]
unsafe fn slot_held(st: *const ExpertStore, s: *const Slot) -> bool {
    // SAFETY: Checks `s.expert >= 0` before indexing `layer_holds[s.layer]`.
    unsafe {
        (*s).holds != 0 || ((*s).expert >= 0 && *(*st).layer_holds.add((*s).layer as usize) != 0)
    }
}

/// Assigns `(layer, expert)` to slot `slot_idx` (or `-1`) and bumps the layer generation.
#[inline]
unsafe fn place(st: *mut ExpertStore, layer: c_int, expert: c_int, slot_idx: c_int) {
    // SAFETY: Caller supplies in-bounds `layer` and `expert`.
    unsafe {
        *(*st).where_map.add(expert_key(st, layer, expert)) = slot_idx as i16;
        let slot_gen = (*st).generation.add(layer as usize);
        *slot_gen = (*slot_gen).wrapping_add(1);
    }
}

/// Validated scored backbone layer index (`0..scored_layers`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ScoredLayer(c_int);

/// Validated pinned stage layer index (`scored_layers..layers`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PinnedStageLayer(c_int);

/// Classified layer separating evictable scored layers from dedicated pinned stage layers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExpertLayer {
    /// Scored backbone layer managed by the LRU slot pool.
    Scored(ScoredLayer),
    /// Pinned stage layer backed by fixed stage slots (`max_slots..max_slots + npinned`).
    Stage(PinnedStageLayer),
}

/// Validated slot index within the dedicated pinned stage table (`max_slots..max_slots + npinned`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PinnedSlotIdx(c_int);

/// Classifies raw `layer` into a validated scored or pinned stage layer.
#[inline]
unsafe fn classify_layer(st: *const ExpertStore, layer: c_int) -> ExpertLayer {
    // SAFETY: Reads immutable layer bounds from live `ExpertStore`.
    unsafe {
        if layer < 0 || layer >= (*st).layers {
            die_msg(&format!("invalid expert layer {layer}"));
        }
        if layer < (*st).scored_layers {
            ExpertLayer::Scored(ScoredLayer(layer))
        } else {
            ExpertLayer::Stage(PinnedStageLayer(layer))
        }
    }
}

/// Computes the dedicated [`PinnedSlotIdx`] for `(layer, expert)` in `st`.
#[inline]
unsafe fn pinned_slot_for(
    st: *const ExpertStore,
    layer: PinnedStageLayer,
    expert: c_int,
) -> PinnedSlotIdx {
    // SAFETY: Reads immutable stage layout bounds from live `ExpertStore`.
    unsafe {
        if expert < 0 || expert >= (*st).stage_experts {
            die_msg(&format!(
                "invalid stage expert {expert} in layer {}",
                layer.0
            ));
        }
        let rel = (layer.0 - (*st).scored_layers) * (*st).stage_experts + expert;
        PinnedSlotIdx((*st).max_slots + rel)
    }
}

/// Returns the byte size needed for a scored slot holding an expert of `layer`.
#[inline]
unsafe fn slot_need_scored(st: *const ExpertStore, layer: ScoredLayer) -> u64 {
    // SAFETY: `layer.0` is validated within `0..scored_layers`.
    unsafe {
        if (*st).sized != 0 {
            let lb = *(*st).layer_bytes.add(layer.0 as usize);
            if lb != 0 {
                return lb;
            }
        }
        (*st).slot_size
    }
}

/// Returns the byte size needed for a slot holding an expert of classified `layer`.
#[cfg(test)]
#[inline]
unsafe fn slot_need(st: *const ExpertStore, layer: ExpertLayer) -> u64 {
    // SAFETY: Dispatches scored layers to `slot_need_scored` and stage layers to `pinned_slot_size`.
    unsafe {
        match layer {
            ExpertLayer::Scored(l) => slot_need_scored(st, l),
            ExpertLayer::Stage(_) => (*st).pinned_slot_size,
        }
    }
}

/// Returns whether a buffer of `size` bytes holds `need` bytes with at most 1/16 waste.
#[inline]
const fn slot_fits(size: u64, need: u64) -> bool {
    size >= need && size - need <= need / SIZE_TOLERANCE_DIV
}

/// Returns allocated scored slots in limit units (largest-slot units when sized).
#[inline]
unsafe fn used_units(st: *const ExpertStore) -> c_int {
    // SAFETY: Reads `sized`, `bytes`, `slot_size`, and `nslots`.
    unsafe {
        if (*st).sized != 0 {
            (*st).bytes.div_ceil((*st).slot_size) as c_int
        } else {
            (*st).nslots
        }
    }
}

/// Returns mapped scored slots in limit units (largest-slot units when sized).
#[inline]
unsafe fn mapped_units(st: *const ExpertStore) -> c_int {
    // SAFETY: Reads `sized`, `mapped_bytes`, `slot_size`, and `nmapped`.
    unsafe {
        if (*st).sized != 0 {
            (*st).mapped_bytes.div_ceil((*st).slot_size) as c_int
        } else {
            (*st).nmapped
        }
    }
}

/// Returns whether the store currently exceeds its slot or byte cap.
#[inline]
unsafe fn over_cap(st: *const ExpertStore) -> bool {
    // SAFETY: Reads `sized`, `bytes`, `cap`, `slot_size`, and `nslots`.
    unsafe {
        if (*st).sized != 0 {
            (*st).bytes > ((*st).cap as u64).saturating_mul((*st).slot_size)
        } else {
            (*st).nslots > (*st).cap
        }
    }
}

/// Returns whether the store currently exceeds its mapped slot or byte cap.
#[inline]
unsafe fn over_mcap(st: *const ExpertStore) -> bool {
    // SAFETY: Reads `sized`, `mapped_bytes`, `mcap`, `slot_size`, and `nmapped`.
    unsafe {
        if (*st).sized != 0 {
            (*st).mapped_bytes > ((*st).mcap as u64).saturating_mul((*st).slot_size)
        } else {
            (*st).nmapped > (*st).mcap
        }
    }
}

/// Returns the highest value `cap` and `mcap` may take.
#[inline]
unsafe fn cap_ceiling(st: *const ExpertStore) -> c_int {
    // SAFETY: Only equal-sized pools lend unused stage slots to the backbone.
    unsafe {
        if (*st).sized != 0 {
            (*st).max_cap
        } else {
            (*st).max_slots.min((*st).max_cap - (*st).pins_claimed)
        }
    }
}

/// Returns the minimum slot count needed for passes of `rows` rows.
#[inline]
unsafe fn pass_slots(st: *const ExpertStore, rows: c_int) -> c_int {
    // SAFETY: Reads the live store's layout and peer count on the engine thread.
    unsafe {
        let selected = rows.saturating_mul((*st).chosen).min((*st).experts);
        let slots = DEFAULT_PASS_LAYERS * selected;
        // Keep headroom for read-ahead on small passes. A lone sequential
        // pass never needs more than one entire layer to make progress.
        if (*st).sequential_layers && (*st).other_passes.load(Ordering::Relaxed) == 0 {
            slots.min((*st).experts)
        } else {
            slots
        }
    }
}

// ---- Scoring and recency list ----

/// Combines the long and short histories of expert `key`.
#[inline]
unsafe fn expert_priority(st: *const ExpertStore, key: usize) -> f64 {
    // SAFETY: Caller supplies an in-bounds flattened `key`.
    unsafe {
        *(*st).escore.add(key) / (*st).weight
            + NEAR_CREDIT * *(*st).nscore.add(key) / (*st).near_weight
    }
}

/// Advances the score clock by one pass, rescaling histories when weights pass `2^500`.
unsafe fn advance_score_clock(st: *mut ExpertStore) {
    // SAFETY: Exclusive engine-thread access to scoring tables.
    unsafe {
        (*st).token = (*st).token.wrapping_add(1);
        let total = ((*st).layers as usize) * ((*st).experts as usize);
        // Age the streaming history once per cache turnover. A pass that
        // hits resident experts should not erase evidence at the same rate as a miss burst.
        let age = if (*st).recent_selection != 0.0 && (*st).nslots > 0 {
            (*st).demand_fills as f64 / f64::from((*st).nslots)
        } else {
            1.0 / HALF_LIFE
        };
        (*st).demand_fills = 0;
        (*st).weight *= age.exp2();
        if (*st).weight > SCORE_RESCALE_LIMIT {
            let w = (*st).weight;
            for k in 0..total {
                *(*st).escore.add(k) /= w;
                *(*st).dscore.add(k) /= w;
            }
            let start_pin = (*st).max_slots as usize;
            let end_pin = start_pin + ((*st).npinned as usize);
            for i in start_pin..end_pin {
                *(*st).score.add(i) /= w;
            }
            (*st).weight = 1.0;
        }
        (*st).near_weight *= (1.0 / NEAR_HALF_LIFE).exp2();
        if (*st).near_weight > SCORE_RESCALE_LIMIT {
            let nw = (*st).near_weight;
            for k in 0..total {
                *(*st).nscore.add(k) /= nw;
            }
            (*st).near_weight = 1.0;
        }
        let max_slots = (*st).max_slots as usize;
        let scored_layers = (*st).scored_layers;
        let scores = core::slice::from_raw_parts_mut((*st).score, max_slots);
        let metas = core::slice::from_raw_parts((*st).meta, max_slots);
        for (sc, m) in scores.iter_mut().zip(metas.iter()) {
            if sc.is_finite()
                && m.expert >= 0
                && m.layer >= 0
                && c_int::from(m.layer) < scored_layers
            {
                let key = expert_key(st, c_int::from(m.layer), c_int::from(m.expert));
                *sc = expert_priority(st, key);
            }
        }
    }
}

/// Removes slot `i` from the store's doubly linked recency list.
unsafe fn unlink_slot(st: *mut ExpertStore, i: c_int) {
    // SAFETY: Caller confirms slot `i` is currently linked in `head..tail`.
    unsafe {
        let m = (*st).meta.add(i as usize);
        let prev = (*m).prev;
        let next = (*m).next;
        if prev >= 0 {
            (*(*st).meta.add(prev as usize)).next = next;
        } else {
            (*st).head = next;
        }
        if next >= 0 {
            (*(*st).meta.add(next as usize)).prev = prev;
        } else {
            (*st).tail = prev;
        }
    }
}

/// Appends slot `i` as the least recently used entry (`tail`).
unsafe fn push_back(st: *mut ExpertStore, i: c_int) {
    // SAFETY: Caller confirms slot `i` is currently unlinked.
    unsafe {
        let m = (*st).meta.add(i as usize);
        (*m).next = -1;
        (*m).prev = (*st).tail;
        if (*st).tail >= 0 {
            (*(*st).meta.add((*st).tail as usize)).next = i;
        }
        (*st).tail = i;
        if (*st).head < 0 {
            (*st).head = i;
        }
    }
}

/// Prepends slot `i` as the most recently used entry (`head`).
unsafe fn push_front(st: *mut ExpertStore, i: c_int) {
    // SAFETY: Caller confirms slot `i` is currently unlinked.
    unsafe {
        let m = (*st).meta.add(i as usize);
        (*m).prev = -1;
        (*m).next = (*st).head;
        if (*st).head >= 0 {
            (*(*st).meta.add((*st).head as usize)).prev = i;
        }
        (*st).head = i;
        if (*st).tail < 0 {
            (*st).tail = i;
        }
    }
}

/// Maps slot `i` into the GPU residency sets and marks it fresh until next commit.
unsafe fn map_slot(st: *mut ExpertStore, i: c_int) {
    // SAFETY: Uses raw pointers without holding references across GPU calls.
    unsafe {
        let s = (*st).slots.add(i as usize);
        if (*s).mapped != 0 {
            return;
        }
        sys::set_resident(&raw const (*s).b, 1);
        (*s).mapped = 1;
        (*s).fresh = 1;
        if (*s).fresh_listed == 0 {
            (*s).fresh_listed = 1;
            let pos = (*st).nfresh as usize;
            *(*st).fresh_list.add(pos) = i;
            (*st).nfresh += 1;
        }
        (*st).any_fresh = 1;
        (*st).nmapped += 1;
        (*st).mapped_bytes += (*s).b.size as u64;
        if (*s).mapped_once != 0 {
            (*expert_store_active_counts(st)).remaps += 1;
        }
        (*s).mapped_once = 1;
    }
}

/// Returns slot `i`'s buffer, removes its expert, and pushes `i` back to `free_list`.
unsafe fn release(st: *mut ExpertStore, i: c_int) {
    // SAFETY: Operates solely through raw pointers across `cancel` and `free_buf`.
    unsafe {
        let s = (*st).slots.add(i as usize);
        if slot_held(st, s) {
            die_msg("cannot release an expert that a pass holds");
        }
        cancel(st, i);
        unlink_slot(st, i);
        if (*s).expert >= 0 {
            place(st, c_int::from((*s).layer), c_int::from((*s).expert), -1);
        } else {
            debug_assert!((*st).cancelled_empty > 0);
            (*st).cancelled_empty -= 1;
        }
        let buf_size = (*s).b.size as u64;
        if (*s).mapped != 0 {
            (*st).nmapped -= 1;
            (*st).mapped_bytes -= buf_size;
            (*s).mapped = 0;
        }
        (*st).bytes -= buf_size;
        sys::free_buf(&raw mut (*s).b);
        let m = (*st).meta.add(i as usize);
        (*m).expert = -1;
        (*m).buf_size = 0;
        *(*st).score.add(i as usize) = f64::INFINITY;
        let top = (*st).nfree as usize;
        *(*st).free_list.add(top) = i;
        (*st).nfree += 1;
        (*st).nslots -= 1;
        (*expert_store_active_counts(st)).evictions += 1;
        (*st).eviction_gen = (*st).eviction_gen.wrapping_add(1);
    }
}

// ---- Memory-pool callbacks and buffer allocation ----

/// Memory-pool predicate reporting whether a slot may be evicted now.
unsafe extern "C" fn pool_can_evict(context: *mut c_void, needed: c_int) -> c_int {
    // SAFETY: `context` points to a live `Slot` inside a live `ExpertStore`.
    unsafe {
        let slot = context.cast::<Slot>();
        let st = (*slot).store;
        if (*slot).b.obj.is_null() || slot_held(st, slot) {
            return 0;
        }
        if (*st).cache_busy == 0 {
            return 1;
        }
        if (*slot).pinned != 0 {
            return 0;
        }
        if needed != 0 {
            return 1;
        }
        if (*slot).used == (*st).token {
            return 0;
        }
        c_int::from((*st).pass_layer < 0 || c_int::from((*slot).layer) < (*st).pass_layer - 1)
    }
}

/// Memory-pool callback freeing one evicted slot and committing residency sets.
unsafe extern "C" fn pool_evict(context: *mut c_void) {
    // SAFETY: `context` points to an element of `(*st).slots`; no `&mut` exists in caller.
    unsafe {
        let slot = context.cast::<Slot>();
        let st = (*slot).store;
        let index = slot.offset_from((*st).slots) as c_int;
        if (*slot).pinned != 0 {
            cancel(st, index);
            if (*slot).expert >= 0 {
                place(
                    st,
                    c_int::from((*slot).layer),
                    c_int::from((*slot).expert),
                    -1,
                );
            }
            (*slot).expert = -1;
            let m = (*st).meta.add(index as usize);
            (*m).expert = -1;
            (*m).buf_size = 0;
            let buf_size = (*slot).b.size as u64;
            (*st).pinned_resident_bytes = (*st).pinned_resident_bytes.saturating_sub(buf_size);
            sys::free_buf(&raw mut (*slot).b);
            (*st).eviction_gen = (*st).eviction_gen.wrapping_add(1);
        } else {
            release(st, index);
        }
        (*expert_store_active_counts(st)).given_back += 1;
        sys::commit_residency((*st).gpu);
    }
}

/// Allocates a speculative slot buffer (evicts nothing from other models).
unsafe fn pool_buffer(st: *mut ExpertStore, index: c_int, bytes: usize, mapped: bool) -> Buf {
    // SAFETY: Uses raw pointers across allocator callbacks.
    unsafe {
        let buffer = if !(*st).cache_backbone.is_null() {
            // Speculative claims cannot evict. Avoid an OS query for a claim the
            // model budget already rules out. All other claims still use the guard.
            if (*st).layer_sized_prefill
                && memory_room((*(*st).cache_backbone).account) < bytes as u64
            {
                return Buf::default();
            }
            let mem_slot = &raw mut (*(*st).slots.add(index as usize)).memory;
            sys::try_alloc_buf((*st).gpu, mem_slot, bytes, MemoryAdmission::Speculative)
        } else {
            sys::alloc_buf((*st).gpu, ptr::null_mut(), bytes)
        };
        if !buffer.obj.is_null() && mapped {
            sys::set_resident(&raw const buffer, 1);
            sys::commit_residency((*st).gpu);
        }
        buffer
    }
}

/// Allocates a required slot buffer, letting the pool reclaim idle model memory.
unsafe fn pool_buffer_required(st: *mut ExpertStore, index: c_int, bytes: usize) -> Buf {
    // SAFETY: No `&mut ExpertStore` is live while `try_alloc_buf` may call `pool_evict`.
    unsafe {
        if (*st).cache_backbone.is_null() {
            return sys::alloc_buf((*st).gpu, ptr::null_mut(), bytes);
        }
        let mem_slot = &raw mut (*(*st).slots.add(index as usize)).memory;
        sys::try_alloc_buf((*st).gpu, mem_slot, bytes, MemoryAdmission::Required)
    }
}

// ---- Reader threads, priority ring queue, demand reads, and completion ----

/// Moves only whole pieces contained in the down projection behind both input matrices.
fn prioritize_inputs(pieces: &mut [IoPiece], offset: u64, down: core::ops::Range<u64>) -> usize {
    let Some(start) = offset.checked_add(down.start) else {
        return pieces.len();
    };
    let Some(end) = offset.checked_add(down.end) else {
        return pieces.len();
    };
    let first = pieces.partition_point(|p| p.off < start);
    let last = pieces.partition_point(|p| p.off.saturating_add(p.len) <= end);
    let count = last.saturating_sub(first);
    pieces[first..].rotate_left(count);
    pieces.len() - count
}

/// Marks successful input reads before any worker releases the main group.
unsafe fn complete_matrix(s: *mut Slot, k: usize) {
    // SAFETY: A claimed piece belongs to this group through final completion.
    unsafe {
        if !(*s).inputs.is_null()
            && k < (*s).input_pieces
            && (*s).inputs_left.fetch_sub(1, Ordering::AcqRel) == 1
        {
            dispatch_ops::group_leave((*s).inputs);
        }
    }
}

/// Waits for both input matrices and reports whether a down projection is still pending.
///
/// # Safety
/// The engine thread must hold every requested expert until the final read completes.
pub(crate) unsafe fn wait_inputs(st: *mut ExpertStore, layer: c_int, experts: &[c_int]) -> bool {
    // SAFETY: Selected mappings stay valid through the hold. No cancelled slot can be selected.
    unsafe {
        let t = sys::clock_now();
        let mut wait = ReadsWait {
            st,
            layer,
            experts: experts.as_ptr(),
            n: experts.len() as c_int,
            inputs: true,
        };
        if pass_current().is_null() {
            reads_block((&raw mut wait).cast());
        } else {
            yield_for_reads(&mut wait);
        }
        (*expert_store_active_counts(st)).read_s += sys::clock_now() - t;
        experts
            .iter()
            .any(|&e| slot_reading(st, where_get(st, layer, e)))
    }
}

/// Marks one piece of slot `s` complete (or dropped), running the optional transform on the last.
unsafe fn piece_finished(st: *mut ExpertStore, s: *mut Slot, was_read: bool) {
    // SAFETY: Safe for concurrent calls from reader, demand, and cancellation paths.
    unsafe {
        if was_read {
            (*s).read.fetch_add(1, Ordering::Release);
        }
        let last_piece = (*s).unfinished.fetch_sub(1, Ordering::AcqRel) == 1;
        if last_piece {
            if !(*s).inputs.is_null() && (*s).inputs_left.load(Ordering::Acquire) != 0 {
                dispatch_ops::group_leave((*s).inputs);
            }
            if (*s).background_load != 0 {
                (*st).prefetching.fetch_sub(1, Ordering::Relaxed);
                if (*s).decode_load != 0 {
                    (*st).decode_prefetching.fetch_sub(1, Ordering::Relaxed);
                }
            }
            if let Some(transform) = (*st).transform
                && (*s).read.load(Ordering::Acquire) == (*s).npiece
            {
                let slot_bytes = (*s).b.size as u64;
                transform(
                    (*st).context,
                    c_int::from((*s).layer),
                    c_int::from((*s).expert),
                    (*s).b.ptr,
                    (*s).at.as_ptr(),
                    slot_bytes,
                );
            }
        }
        dispatch_ops::group_leave((*s).loading);
    }
}

/// Inserts a read-ahead piece into the priority ring buffer under `qlock`.
unsafe fn queue_push(st: *mut ExpertStore, entry: u32, layer: u16) {
    // SAFETY: Caller holds `(*st).qlock` and verified the ring is not full.
    unsafe {
        let mut at = (*st).qtail;
        (*st).qtail = at.wrapping_add(1);
        while at != (*st).qhead {
            let prev = at.wrapping_sub(1);
            let prev_idx = (prev as usize) % QUEUE;
            if (*st).qlayer[prev_idx] <= layer {
                break;
            }
            let at_idx = (at as usize) % QUEUE;
            (*st).queue[at_idx] = (*st).queue[prev_idx];
            (*st).qlayer[at_idx] = (*st).qlayer[prev_idx];
            at = prev;
        }
        let at_idx = (at as usize) % QUEUE;
        (*st).queue[at_idx] = entry;
        (*st).qlayer[at_idx] = layer;
    }
}

/// Lets decode predictions overlap the last expert in a demand burst.
fn read_ahead_ready(overlap_pieces: c_int, decode: bool, demand: c_int, others: c_int) -> bool {
    demand == 0 || others > 0 || (decode && demand < overlap_pieces)
}

/// Enables recent-use credit and overlap with the tail of a decode read.
///
/// # Safety
/// The engine thread must exclusively own this store before its readers start.
pub(crate) unsafe fn enable_streamed_decode(st: *mut ExpertStore, recent_weight: f64) {
    // Normalize the two decay windows before applying the model's preference.
    let short_decay = 1.0 - (-1.0 / NEAR_HALF_LIFE).exp2();
    let long_decay = 1.0 - (-1.0 / HALF_LIFE).exp2();
    // SAFETY: Only the owning engine thread can change the store before startup.
    unsafe {
        assert!((*st).slots.is_null());
        (*st).recent_weight = recent_weight;
        (*st).recent_selection = recent_weight * short_decay / (long_decay * NEAR_CREDIT);
    }
}

/// Uses layer sizes for prompt allocation while reserving space for the largest layer.
///
/// # Safety
/// The engine thread must exclusively own the unstarted store.
pub(crate) unsafe fn use_layer_sized_prefill(st: *mut ExpertStore) {
    // SAFETY: Only the owning engine thread configures the store before startup.
    unsafe {
        assert!((*st).slots.is_null());
        (*st).layer_sized_prefill = true;
    }
}

/// Allows one full layer to satisfy a single pass's expert reservation.
///
/// # Safety
/// The engine must own the unstarted store. Each pass must release its
/// current layer before holding the next. Read-ahead must be optional.
pub(crate) unsafe fn use_sequential_layers(st: *mut ExpertStore) {
    // SAFETY: The engine owns the store exclusively before startup.
    unsafe {
        assert!((*st).slots.is_null());
        (*st).sequential_layers = true;
    }
}

/// Pins native draft experts on first use, retaining their dedicated slot identities.
///
/// # Safety
/// The engine owns this store exclusively before startup.
pub(crate) unsafe fn pin_stages_on_use(st: *mut ExpertStore) {
    // SAFETY: The layout and admission checks finish before readers start.
    unsafe {
        assert!((*st).slots.is_null());
        (*st).pin_on_use = true;
    }
}

/// Entry point for each detached background read-ahead thread.
extern "C" fn reader(arg: *mut c_void) -> *mut c_void {
    let st = arg.cast::<ExpertStore>();
    loop {
        // SAFETY: Coordinates with engine and cancellation paths under `qlock`.
        let (s, piece_idx, owned) = unsafe {
            libc::pthread_mutex_lock(&raw mut (*st).qlock);
            while (*st).qhead == (*st).qtail
                || !read_ahead_ready(
                    (*st).overlap_pieces,
                    c_int::from((*st).qlayer[(*st).qhead as usize % QUEUE]) < (*st).layers,
                    (*st).demand.load(Ordering::SeqCst),
                    (*st).other_passes.load(Ordering::Relaxed),
                )
            {
                libc::pthread_cond_wait(&raw mut (*st).qcond, &raw mut (*st).qlock);
            }
            if (*st).qtail.wrapping_sub((*st).qhead) == QUEUE as u32 {
                libc::pthread_cond_broadcast(&raw mut (*st).qcond);
            }
            let head = (*st).qhead;
            (*st).qhead = head.wrapping_add(1);
            let q = (*st).queue[(head as usize) % QUEUE];
            let slot_idx = (q >> PIECE_INDEX_BITS) as usize;
            let piece_idx = (q & PIECE_INDEX_MASK) as usize;
            let s = (*st).slots.add(slot_idx);
            let owned = (*s).taken[piece_idx].swap(1, Ordering::SeqCst) == 0;
            libc::pthread_mutex_unlock(&raw mut (*st).qlock);
            (s, piece_idx, owned)
        };
        if owned {
            let reading = ssd_begin();
            // SAFETY: Winning `taken[piece_idx]` grants exclusive ownership of this piece.
            unsafe {
                io_read_piece((*s).piece.as_mut_ptr().add(piece_idx).cast::<c_void>(), 0);
                complete_matrix(s, piece_idx);
                ssd_end(SSD_BACKGROUND_IDX, reading);
                let len = (*s).piece[piece_idx].len;
                count_completed(st, s, len);
                piece_finished(st, s, true);
            }
        }
    }
}

/// Spawns `READERS` detached background reader threads for `st`.
unsafe fn start_readers(st: *mut ExpertStore) {
    for _ in 0..READERS {
        // SAFETY: `st` remains allocated for the lifetime of the process.
        unsafe { sys::spawn_reader(ThreadsPriority::Initiated, reader, st.cast::<c_void>()) };
    }
}

/// Interactive worker callback reading one demand piece encoded in `ctx`.
extern "C" fn read_demand(ctx: *mut c_void) {
    let entry = ctx as usize as u64;
    let store_idx = (entry >> STORE_INDEX_SHIFT) as usize;
    let st = STORES_TABLE[store_idx].load(Ordering::Acquire);
    let q = entry as u32;
    let slot_idx = (q >> PIECE_INDEX_BITS) as usize;
    let piece_idx = (q & PIECE_INDEX_MASK) as usize;
    // SAFETY: Caller claimed `taken[piece_idx]` and incremented `demand` before submit.
    unsafe {
        let s = (*st).slots.add(slot_idx);
        let reading = ssd_begin();
        io_read_piece((*s).piece.as_mut_ptr().add(piece_idx).cast::<c_void>(), 0);
        complete_matrix(s, piece_idx);
        ssd_end(SSD_DEMAND_IDX, reading);
        let len = (*s).piece[piece_idx].len;
        count_completed(st, s, len);
        piece_finished(st, s, true);
        let before = (*st).demand.fetch_sub(1, Ordering::SeqCst);
        if before == 1 || before == (*st).overlap_pieces {
            libc::pthread_mutex_lock(&raw mut (*st).qlock);
            libc::pthread_cond_broadcast(&raw mut (*st).qcond);
            libc::pthread_mutex_unlock(&raw mut (*st).qlock);
        }
    }
}

/// Submits one packed `slot << 4 | piece` entry for interactive demand reading.
unsafe fn submit_demand(st: *mut ExpertStore, q: u32) {
    // SAFETY: Encodes the store's table index and packed entry in a pointer-sized word.
    unsafe {
        let entry = (((*st).index as u64) << STORE_INDEX_SHIFT) | u64::from(q);
        sys::submit_demand_work(entry as usize as *mut c_void, read_demand);
    }
}

/// Moves every unclaimed piece of slot `i` to interactive demand reads.
unsafe fn claim(st: *mut ExpertStore, i: c_int) {
    // SAFETY: `i` indexes a live slot whose `piece[0..npiece]` are initialized.
    unsafe {
        let s = (*st).slots.add(i as usize);
        let npiece = (*s).npiece as usize;
        for k in 0..npiece {
            if (*s).taken[k].swap(1, Ordering::SeqCst) == 0 {
                (*st).demand.fetch_add(1, Ordering::SeqCst);
                let packed = ((i as u32) << PIECE_INDEX_BITS) | (k as u32);
                submit_demand(st, packed);
            }
        }
    }
}

/// Returns whether slot `i` has an active task group that has not finished yet.
#[inline]
unsafe fn slot_reading(st: *const ExpertStore, i: c_int) -> bool {
    // SAFETY: Reads `loading` pointer owned by the engine thread.
    unsafe {
        let g = (*(*st).slots.add(i as usize)).loading;
        !g.is_null() && !dispatch_ops::group_done(g)
    }
}

/// Waits for slot `i`'s load group to finish, frees it, and advances `written`.
unsafe fn finish(st: *mut ExpertStore, i: c_int) {
    // SAFETY: Engine thread exclusively reaps `loading`.
    unsafe {
        let s = (*st).slots.add(i as usize);
        let g = (*s).loading;
        if g.is_null() {
            return;
        }
        dispatch_ops::group_wait(g);
        dispatch_ops::group_free(g);
        if !(*s).inputs.is_null() {
            dispatch_ops::group_free((*s).inputs);
            (*s).inputs = ptr::null_mut();
        }
        (*s).loading = ptr::null_mut();
        if (*s).read.load(Ordering::Acquire) == (*s).npiece && (*s).extent > (*s).written {
            (*s).written = (*s).extent;
        }
    }
}

/// Drops any unstarted pieces of slot `i` and waits for started ones to finish.
unsafe fn cancel(st: *mut ExpertStore, i: c_int) {
    // SAFETY: Engine thread exclusively cancels before slot reuse or release.
    unsafe {
        let s = (*st).slots.add(i as usize);
        if (*s).loading.is_null() {
            return;
        }
        let npiece = (*s).npiece as usize;
        for k in 0..npiece {
            if (*s).taken[k].swap(1, Ordering::SeqCst) == 0 {
                piece_finished(st, s, false);
            }
        }
        finish(st, i);
    }
}

/// Returns total allocated slot bytes across all stores that no complete load has written.
unsafe extern "C" fn cache_unwritten() -> u64 {
    let mut bytes = 0u64;
    let count = NSTORES.load(Ordering::Acquire);
    for slot_ptr in STORES_TABLE.iter().take(count) {
        let st = slot_ptr.load(Ordering::Acquire);
        if st.is_null() {
            continue;
        }
        // SAFETY: Registered stores stay valid for the process lifetime (or active test guard).
        unsafe {
            if (*st).slots.is_null() {
                continue;
            }
            let total = ((*st).max_slots + (*st).npinned) as usize;
            for i in 0..total {
                let s = (*st).slots.add(i);
                if (*s).b.obj.is_null() {
                    continue;
                }
                let mut written = (*s).written;
                if !(*s).loading.is_null()
                    && (*s).read.load(Ordering::Acquire) == (*s).npiece
                    && (*s).extent > written
                {
                    written = (*s).extent;
                }
                let allocated = (*s).b.allocated as u64;
                if allocated > written {
                    bytes += allocated - written;
                }
            }
        }
    }
    bytes
}

// ---- Victim selection, size conversion, slot acquisition, and load submission ----

/// Returns whether compact slot metadata indicates an active slot or whole-layer hold.
#[inline]
unsafe fn meta_held(st: *const ExpertStore, m: &SlotMeta) -> bool {
    // SAFETY: Checks `m.expert >= 0` before indexing `layer_holds[m.layer]`.
    unsafe { m.holds != 0 || (m.expert >= 0 && *(*st).layer_holds.add(m.layer as usize) != 0) }
}

/// Returns prompt-pass eviction priority from compact slot metadata (empty slots first).
#[inline]
unsafe fn decoding_priority_meta(st: *const ExpertStore, sc: f64, m: &SlotMeta) -> f64 {
    // SAFETY: Caller ensures `m` comes from `st.meta` and `layer`/`expert` are valid when non-negative.
    unsafe {
        if !sc.is_finite() || m.expert < 0 || m.layer < 0 || c_int::from(m.layer) >= (*st).layers {
            return sc;
        }
        let key = expert_key(st, c_int::from(m.layer), c_int::from(m.expert));
        *(*st).dscore.add(key)
    }
}

/// Returns whether an already score-filtered slot `j` is unprotected as a decoding victim.
#[inline]
unsafe fn decode_slot_unprotected(st: *const ExpertStore, j: usize) -> bool {
    // SAFETY: Caller supplies an in-bounds slot index `j` with finite or negative-infinite score.
    unsafe {
        let s = (*st).slots.add(j);
        (*s).prefetched == 0
            && !slot_held(st, s)
            && ((*s).expert >= 0 || !slot_reading(st, j as c_int))
            && !((*s).expert >= 0
                && c_int::from((*s).layer) == (*st).serving
                && (*s).used == (*st).token)
    }
}

/// Selects the best eviction victim slot for uniform-sized caches, or `-1` if none.
unsafe fn victim(st: *const ExpertStore) -> c_int {
    // SAFETY: Scans contiguous `score` and compact `meta` slices via raw pointers.
    unsafe {
        let max_slots = (*st).max_slots as usize;
        let scores = core::slice::from_raw_parts((*st).score, max_slots);
        let mut best = -1;
        let mut lowest = f64::INFINITY;
        if (*st).pass_layer < 0 {
            for (idx, &priority) in scores.iter().enumerate() {
                if priority < lowest && decode_slot_unprotected(st, idx) {
                    best = idx as c_int;
                    lowest = priority;
                }
            }
            return best;
        }
        let metas = core::slice::from_raw_parts((*st).meta, max_slots);
        let no_empty = (*st).cancelled_empty == 0;
        let pass_layer = (*st).pass_layer;
        for later in 0..2 {
            if best >= 0 {
                break;
            }
            let mut j = (*st).tail;
            while j >= 0 {
                let idx = j as usize;
                let m = &metas[idx];
                let l = c_int::from(m.layer);
                let skip = if later != 0 {
                    l <= pass_layer + 1
                } else {
                    l >= pass_layer
                };
                if !skip {
                    let sc = scores[idx];
                    if sc != f64::INFINITY
                        && !meta_held(st, m)
                        && (m.expert >= 0 || !slot_reading(st, j))
                    {
                        let priority = decoding_priority_meta(st, sc, m);
                        if best < 0 || priority < lowest {
                            best = j;
                            lowest = priority;
                            if no_empty && lowest == 0.0 {
                                break;
                            }
                        }
                    }
                }
                j = m.prev;
            }
        }
        best
    }
}

/// Selects the victim slot in a per-layer-sized cache, setting `need_convert` on mismatch.
unsafe fn victim_sized(st: *const ExpertStore, need: u64, need_convert: &mut bool) -> c_int {
    // SAFETY: Scans contiguous `score` and compact `meta` slices via raw pointers.
    unsafe {
        let max_slots = (*st).max_slots as usize;
        let scores = core::slice::from_raw_parts((*st).score, max_slots);
        let metas = core::slice::from_raw_parts((*st).meta, max_slots);
        let mut best = -1;
        let mut fit = -1;
        let mut lowest = f64::INFINITY;
        let mut fit_lowest = f64::INFINITY;
        *need_convert = false;
        if (*st).pass_layer < 0 {
            let mut cutoff = f64::INFINITY;
            for (idx, &priority) in scores.iter().enumerate() {
                if priority < cutoff && decode_slot_unprotected(st, idx) {
                    let j = idx as c_int;
                    if priority < lowest {
                        best = j;
                        lowest = priority;
                    }
                    if priority < fit_lowest && slot_fits(metas[idx].buf_size, need) {
                        fit = j;
                        fit_lowest = priority;
                    }
                    cutoff = lowest.max(fit_lowest);
                }
            }
            if best < 0 || fit == best {
                return best;
            }
            if fit >= 0 {
                if fit_lowest == lowest {
                    return fit;
                }
                let mut below = 0;
                for (idx, &priority) in scores.iter().enumerate() {
                    if priority < fit_lowest && decode_slot_unprotected(st, idx) {
                        below += 1;
                        if below >= FIT_RANK {
                            break;
                        }
                    }
                }
                if below < FIT_RANK {
                    return fit;
                }
            }
            *need_convert = true;
            return best;
        }
        let no_empty = (*st).cancelled_empty == 0;
        let pass_layer = (*st).pass_layer;
        for later in 0..2 {
            if best >= 0 {
                break;
            }
            let mut j = (*st).tail;
            while j >= 0 {
                let idx = j as usize;
                let m = &metas[idx];
                let l = c_int::from(m.layer);
                let skip = if later != 0 {
                    l <= pass_layer + 1
                } else {
                    l >= pass_layer
                };
                if !skip {
                    let sc = scores[idx];
                    let need_only_fit = no_empty && best >= 0 && lowest == 0.0;
                    if sc != f64::INFINITY
                        && (!need_only_fit || m.buf_size >= need)
                        && !meta_held(st, m)
                    {
                        let priority = decoding_priority_meta(st, sc, m);
                        if best < 0 || priority < lowest {
                            best = j;
                            lowest = priority;
                        }
                        if m.buf_size >= need && (fit < 0 || priority < fit_lowest) {
                            fit = j;
                            fit_lowest = priority;
                        }
                        if no_empty && fit >= 0 && lowest == 0.0 && fit_lowest == 0.0 {
                            break;
                        }
                    }
                }
                j = m.prev;
            }
        }
        if best < 0 || metas[best as usize].buf_size >= need {
            return best;
        }
        if fit >= 0 && fit_lowest == lowest {
            return fit;
        }
        *need_convert = true;
        best
    }
}

/// Returns the first allocated unheld slot index, or `-1` when every slot is held.
unsafe fn slot_unheld(st: *const ExpertStore) -> c_int {
    // SAFETY: Checks `score[j] < INFINITY` before inspecting compact `meta[j]`.
    unsafe {
        let max_slots = (*st).max_slots as usize;
        let scores = core::slice::from_raw_parts((*st).score, max_slots);
        let metas = core::slice::from_raw_parts((*st).meta, max_slots);
        for (idx, (&sc, m)) in scores.iter().zip(metas.iter()).enumerate() {
            if sc < f64::INFINITY && !meta_held(st, m) {
                return idx as c_int;
            }
        }
        -1
    }
}

/// Pass-wait predicate returning non-zero once any slot in `store` becomes unheld.
unsafe extern "C" fn slot_released(store: *mut c_void) -> c_int {
    // SAFETY: `store` points to the live `ExpertStore`.
    unsafe { c_int::from(slot_unheld(store.cast::<ExpertStore>()) >= 0) }
}

/// Pass-wait blocker yielding the CPU thread until any slot in `store` becomes unheld.
unsafe extern "C" fn slot_released_block(store: *mut c_void) {
    // SAFETY: `store` points to the live `ExpertStore`.
    unsafe {
        while slot_released(store) == 0 {
            libc::sched_yield();
        }
    }
}

/// Selects the next slot whose buffer a size conversion may return, or `-1` if none.
unsafe fn victim_freeable(st: *const ExpertStore) -> c_int {
    // SAFETY: Scans contiguous `score` and compact `meta` slices via raw pointers.
    unsafe {
        let max_slots = (*st).max_slots as usize;
        let scores = core::slice::from_raw_parts((*st).score, max_slots);
        let mut best = -1;
        let mut lowest = f64::INFINITY;
        if (*st).pass_layer < 0 {
            for (idx, &priority) in scores.iter().enumerate() {
                if priority < lowest {
                    let s = (*st).slots.add(idx);
                    if (*s).prefetched == 0 && !slot_held(st, s) && (*s).used != (*st).token {
                        best = idx as c_int;
                        lowest = priority;
                    }
                }
            }
            return best;
        }
        let metas = core::slice::from_raw_parts((*st).meta, max_slots);
        let no_empty = (*st).cancelled_empty == 0;
        let pass_layer = (*st).pass_layer;
        for later in 0..2 {
            if best >= 0 {
                break;
            }
            let mut j = (*st).tail;
            while j >= 0 {
                let idx = j as usize;
                let m = &metas[idx];
                let l = c_int::from(m.layer);
                let skip = if later != 0 {
                    l <= pass_layer + 1
                } else {
                    l >= pass_layer - 1
                };
                if !skip {
                    let sc = scores[idx];
                    if sc != f64::INFINITY && !meta_held(st, m) {
                        let priority = decoding_priority_meta(st, sc, m);
                        if best < 0 || priority < lowest {
                            best = j;
                            lowest = priority;
                            if no_empty && lowest == 0.0 {
                                break;
                            }
                        }
                    }
                }
                j = m.prev;
            }
        }
        best
    }
}

/// Selects the best unheld slot whose buffer is at least `need` bytes, or `-1` if none.
unsafe fn victim_large_enough(st: *const ExpertStore, need: u64) -> c_int {
    // SAFETY: Walks the compact recency list from least to most recently used.
    unsafe {
        let max_slots = (*st).max_slots as usize;
        let scores = core::slice::from_raw_parts((*st).score, max_slots);
        let metas = core::slice::from_raw_parts((*st).meta, max_slots);
        let mut best = [-1 as c_int; 3];
        let mut lowest = [f64::INFINITY; 3];
        let mut j = (*st).tail;
        while j >= 0 {
            let idx = j as usize;
            let m = &metas[idx];
            let sc = scores[idx];
            if sc != f64::INFINITY && m.buf_size >= need && !meta_held(st, m) {
                let (group, priority) = if (*st).pass_layer < 0 {
                    let s = (*st).slots.add(idx);
                    let protected = (*s).prefetched != 0
                        || (m.expert >= 0
                            && c_int::from(m.layer) == (*st).serving
                            && (*s).used == (*st).token);
                    (if protected { 2 } else { 0 }, sc)
                } else {
                    let l = c_int::from(m.layer);
                    let g = if l < (*st).pass_layer {
                        0
                    } else if l > (*st).pass_layer + 1 {
                        1
                    } else {
                        2
                    };
                    (g, decoding_priority_meta(st, sc, m))
                };
                if best[group] < 0 || priority < lowest[group] {
                    best[group] = j;
                    lowest[group] = priority;
                }
            }
            j = m.prev;
        }
        if best[0] >= 0 {
            best[0]
        } else if best[1] >= 0 {
            best[1]
        } else {
            best[2]
        }
    }
}

/// Returns up to `CONVERT_OPTIONAL` or `CONVERT_DEMAND` buffers until `need` bytes allocate.
unsafe fn convert(st: *mut ExpertStore, need: u64, optional: bool, buffer: &mut Buf) -> c_int {
    let max_given = if optional {
        CONVERT_OPTIONAL
    } else {
        CONVERT_DEMAND
    };
    let mut given = 0;
    // SAFETY: Uses raw pointers across `pool_buffer` and `release`.
    unsafe {
        loop {
            let cap_bytes = ((*st).cap as u64).saturating_mul((*st).slot_size);
            if (*st).nfree > 0 && (*st).bytes.saturating_add(need) <= cap_bytes {
                let j = *(*st).free_list.add(((*st).nfree - 1) as usize);
                *buffer = pool_buffer(st, j, need as usize, false);
                if !buffer.obj.is_null() {
                    if given > 0 {
                        (*st).conversions += 1;
                    }
                    return j;
                }
            }
            if given >= max_given {
                return -1;
            }
            let i = victim_freeable(st);
            if i < 0 || (optional && slot_reading(st, i)) {
                return -1;
            }
            release(st, i);
            given += 1;
        }
    }
}

/// Acquires a free or evicted scored slot for `(layer, expert)`, returning `-1` or `TAKE_RESIDENT`.
unsafe fn take(st: *mut ExpertStore, layer: ScoredLayer, expert: c_int, optional: bool) -> c_int {
    // SAFETY: Uses raw pointers throughout; no `&mut ExpertStore` crosses callbacks or waits.
    unsafe {
        let need = slot_need_scored(st, layer);
        // A later, larger layer can convert an undersized slot just as it does during decode.
        let size = if (*st).pass_layer >= 0 && !(*st).layer_sized_prefill {
            (*st).slot_size
        } else {
            need
        };
        let mut i: c_int;
        let mut reuse: bool;
        let mut buffer: Buf;
        loop {
            i = -1;
            buffer = Buf::default();
            let cap_bytes = ((*st).cap as u64).saturating_mul((*st).slot_size);
            reuse = (if (*st).sized != 0 {
                (*st).bytes.saturating_add(size) > cap_bytes
            } else {
                (*st).nslots >= (*st).cap
            }) || (*st).nfree == 0;
            if !reuse {
                i = *(*st).free_list.add(((*st).nfree - 1) as usize);
                buffer = pool_buffer(st, i, size as usize, false);
                if buffer.obj.is_null() {
                    reuse = true;
                }
            }
            if reuse {
                let mut converting = false;
                i = if (*st).sized != 0 {
                    victim_sized(st, need, &mut converting)
                } else {
                    victim(st)
                };
                if i < 0 {
                    if optional {
                        return -1;
                    }
                    i = slot_unheld(st);
                    if i < 0
                        && !pass_current().is_null()
                        && (*st).other_passes.load(Ordering::Relaxed) > 0
                    {
                        let wait = PassWait {
                            ready: Some(slot_released),
                            block: Some(slot_released_block),
                            context: st.cast::<c_void>(),
                            kind: PASS_WAIT_OTHER,
                            notify: None,
                        };
                        pass_wait(&raw const wait);
                        if where_get(st, layer.0, expert) >= 0 {
                            return TAKE_RESIDENT;
                        }
                        i = slot_unheld(st);
                    }
                    if i < 0 {
                        let count = (*st).nslots;
                        die_msg(&format!(
                            "the expert cache ({count} slots) cannot hold the experts of two layers"
                        ));
                    }
                    converting =
                        (*st).sized != 0 && ((*(*st).slots.add(i as usize)).b.size as u64) < need;
                }
                if optional && slot_reading(st, i) {
                    return -1;
                }
                if converting {
                    i = convert(st, size, optional, &mut buffer);
                    if i >= 0 {
                        reuse = false;
                    } else if optional {
                        return -1;
                    } else {
                        i = victim_large_enough(st, need);
                        if i < 0 {
                            if (*st).nfree > 0 {
                                (*st).nfree -= 1;
                                let reserved = *(*st).free_list.add((*st).nfree as usize);
                                buffer = pool_buffer_required(st, reserved, size as usize);
                                *(*st).free_list.add((*st).nfree as usize) = reserved;
                                (*st).nfree += 1;
                            }
                            if buffer.obj.is_null() {
                                let fallback = victim_large_enough(st, 0);
                                if fallback >= 0 {
                                    release(st, fallback);
                                }
                                continue;
                            }
                            reuse = false;
                        }
                    }
                }
            }
            break;
        }

        if reuse {
            cancel(st, i);
            unlink_slot(st, i);
            let s = (*st).slots.add(i as usize);
            if (*s).expert >= 0 {
                place(st, c_int::from((*s).layer), c_int::from((*s).expert), -1);
            } else {
                debug_assert!((*st).cancelled_empty > 0);
                (*st).cancelled_empty -= 1;
            }
            (*expert_store_active_counts(st)).evictions += 1;
            (*st).eviction_gen = (*st).eviction_gen.wrapping_add(1);
            if (*s).mapped != 0 {
                sys::set_resident(&raw const (*s).b, 0);
                (*s).mapped = 0;
                (*s).fresh = 0;
                (*st).nmapped -= 1;
                (*st).mapped_bytes -= (*s).b.size as u64;
            }
        } else {
            (*st).nfree -= 1;
            i = *(*st).free_list.add((*st).nfree as usize);
            let s = (*st).slots.add(i as usize);
            (*s).b = buffer;
            (*(*st).meta.add(i as usize)).buf_size = buffer.size as u64;
            (*s).written = 0;
            (*s).mapped = 0;
            (*s).fresh = 0;
            (*s).mapped_once = 0;
            (*st).nslots += 1;
            (*st).bytes += buffer.size as u64;
        }
        let s = (*st).slots.add(i as usize);
        if !(*st).cache_backbone.is_null() {
            memory_touch(&raw mut (*s).memory);
        }
        (*s).prefetched = 0;
        (*s).layer = layer.0 as i16;
        (*s).expert = expert as i16;
        let m = (*st).meta.add(i as usize);
        (*m).layer = layer.0 as i16;
        (*m).expert = expert as i16;
        place(st, layer.0, expert, i);
        let key = expert_key(st, layer.0, expert);
        *(*st).score.add(i as usize) = expert_priority(st, key);
        push_front(st, i);
        i
    }
}

/// Allocates and starts reading a missing pinned stage expert into its dedicated [`PinnedSlotIdx`].
unsafe fn allocate_and_start_pinned(
    st: *mut ExpertStore,
    layer: PinnedStageLayer,
    expert: c_int,
    commit_now: bool,
) -> Option<PinnedSlotIdx> {
    // SAFETY: Caller owns engine thread access to `st`; stage slots live in `max_slots..max_slots + npinned`.
    unsafe {
        let idx = pinned_slot_for(st, layer, expert);
        let s = (*st).slots.add(idx.0 as usize);
        if !(*s).b.obj.is_null()
            && (*s).expert == expert as i16
            && where_get(st, layer.0, expert) == idx.0
        {
            return Some(idx);
        }
        let pin_size = (*st).pinned_slot_size;
        // An idle eviction preserves the pin and its charge. Only a newly
        // selected expert reclaims space from the backbone cache.
        let activating = (*st).pin_on_use && (*s).pinned == 0;
        // Only pins that would otherwise exceed the budget need a scored slot.
        let reclaim = activating && (*st).max_cap - (*st).pins_claimed <= (*st).max_slots;
        if reclaim && (*st).nslots >= (*st).cap && (*st).nslots > (*st).minimum_slots {
            let i = victim(st);
            if i >= 0 {
                release(st, i);
            } else if (*st).nslots >= cap_ceiling(st) {
                let i = slot_unheld(st);
                if i < 0 {
                    return None;
                }
                release(st, i);
            }
        }
        let buf = pool_buffer_required(st, idx.0, pin_size as usize);
        if buf.obj.is_null() {
            return None;
        }
        sys::set_resident(&raw const buf, 1);
        if commit_now {
            sys::commit_residency((*st).gpu);
        }
        (*s).b = buf;
        (*s).written = 0;
        (*s).layer = layer.0 as i16;
        (*s).expert = expert as i16;
        if activating {
            (*st).pins_claimed += 1;
        }
        if reclaim {
            (*st).cap = ((*st).cap - 1).max((*st).minimum_slots);
            (*st).mcap = ((*st).mcap - 1).max((*st).minimum_slots);
        }
        (*s).pinned = 1;
        (*s).prefetched = 0;
        (*s).used = (*st).token;
        if !(*st).cache_backbone.is_null() {
            memory_touch(&raw mut (*s).memory);
        }
        let m = (*st).meta.add(idx.0 as usize);
        (*m).layer = layer.0 as i16;
        (*m).expert = expert as i16;
        (*m).buf_size = buf.size as u64;
        (*st).pinned_resident_bytes = (*st).pinned_resident_bytes.saturating_add(buf.size as u64);
        place(st, layer.0, expert, idx.0);
        start(st, idx.0, true);
        Some(idx)
    }
}

/// Loads every currently missing pinned stage expert into its dedicated slot and waits for completion.
unsafe fn load_missing_pinned(st: *mut ExpertStore) -> bool {
    // SAFETY: Engine thread restores missing entries across `max_slots..max_slots + npinned`.
    unsafe {
        if (*st).npinned == 0 {
            return true;
        }
        let mut restored_any = false;
        let mut ok = true;
        let start_pin = (*st).max_slots;
        let end_pin = start_pin + (*st).npinned;
        for i in start_pin..end_pin {
            let s = (*st).slots.add(i as usize);
            if (*st).pin_on_use && (*s).pinned == 0 {
                continue;
            }
            if !(*s).b.obj.is_null() && (*s).expert >= 0 {
                continue;
            }
            if is_shutdown_requested() {
                ok = false;
                break;
            }
            let rel = i - start_pin;
            let layer = PinnedStageLayer((*st).scored_layers + rel / (*st).stage_experts);
            let expert = rel % (*st).stage_experts;
            if allocate_and_start_pinned(st, layer, expert, false).is_none() {
                ok = false;
                break;
            }
            restored_any = true;
        }
        for i in start_pin..end_pin {
            finish(st, i);
        }
        if restored_any {
            sys::commit_residency((*st).gpu);
        }
        ok
    }
}

/// Splits slot `i`'s spans into bounded direct-I/O pieces and queues or claims them.
unsafe fn start(st: *mut ExpertStore, i: c_int, urgent: bool) {
    // SAFETY: Caller owns slot `i` exclusively before releasing `taken[k] = 0`.
    unsafe {
        let s = (*st).slots.add(i as usize);
        let layer = c_int::from((*s).layer);
        let expert = c_int::from((*s).expert);
        let nspans = *(*st).spans.add(layer as usize);
        let buf_slice = if (*s).b.size == 0 {
            &mut []
        } else {
            core::slice::from_raw_parts_mut((*s).b.ptr, (*s).b.size)
        };
        let mut remaining = buf_slice;
        let mut n = 0usize;
        let mut region: u64 = 0;
        for k in 0..nspans {
            let p = *span_ptr(st, layer, expert, k);
            if p.len == 0 {
                continue;
            }
            let span_region = io_region(p.len);
            let span_bytes = usize::try_from(span_region).unwrap_or(usize::MAX);
            if remaining.len() < span_bytes {
                die_msg(&format!(
                    "expert slot buffer too small for layer {layer} expert {expert}: need {} bytes, have {}",
                    region + span_region,
                    (*s).b.size
                ));
            }
            let (dst_slice, rest) = remaining.split_at_mut(span_bytes);
            remaining = rest;
            let piece_slice = core::slice::from_raw_parts_mut(
                (&raw mut (*s).piece).cast::<IoPiece>().add(n),
                MAX_SLOT_PIECES.saturating_sub(n),
            );
            let (added, at_off) = io_split_slice(piece_slice, p.fd, p.off, p.len, dst_slice)
                .unwrap_or_else(|err| {
                    die_msg(&format!(
                        "expert read split failed for layer {layer} expert {expert}: {err:?}"
                    ))
                });
            *(*s).at.as_mut_ptr().add(k as usize) = at_off.wrapping_add(region as u32);
            n += added;
            region += span_region;
        }
        let n = n as c_int;
        (*s).npiece = n;
        let mut extent = (*st).extra;
        for k in 0..(n as usize) {
            extent += (*s).piece[k].len;
        }
        (*s).extent = extent;
        (*s).read.store(0, Ordering::Relaxed);
        let background = !urgent;
        let decode_load = background && (*st).pass_layer < 0;
        (*s).phase = (*st).phase;
        (*s).background_load = c_int::from(background);
        (*s).decode_load = c_int::from(decode_load);
        (*s).unfinished.store(n, Ordering::Relaxed);
        let group = dispatch_ops::group_new();
        (*s).loading = group;
        if (*st).pass_layer < 0 && layer < (*st).scored_layers && nspans == 1 && (*st).down.end != 0
        {
            let off = (*span_ptr(st, layer, expert, 0)).off;
            let prefix = prioritize_inputs(
                &mut (&mut (*s).piece)[..n as usize],
                off,
                (*st).down.clone(),
            );
            if prefix > 0 && prefix < n as usize {
                (*s).input_pieces = prefix;
                (*s).inputs_left.store(prefix as c_int, Ordering::Relaxed);
                (*s).inputs = dispatch_ops::group_new();
                dispatch_ops::group_enter((*s).inputs);
            }
        }
        for _ in 0..n {
            dispatch_ops::group_enter(group);
        }
        if background {
            (*st).prefetching.fetch_add(1, Ordering::Relaxed);
            if decode_load {
                (*st).decode_prefetching.fetch_add(1, Ordering::Relaxed);
            }
        }
        for k in 0..(n as usize) {
            (*s).taken[k].store(0, Ordering::Release);
        }
        if urgent {
            claim(st, i);
            return;
        }
        let priority = if decode_load {
            layer as u16
        } else {
            (layer + (*st).layers) as u16
        };
        libc::pthread_mutex_lock(&raw mut (*st).qlock);
        for k in 0..(n as usize) {
            while (*st).qtail.wrapping_sub((*st).qhead) == QUEUE as u32 {
                libc::pthread_cond_wait(&raw mut (*st).qcond, &raw mut (*st).qlock);
            }
            let packed = ((i as u32) << PIECE_INDEX_BITS) | (k as u32);
            queue_push(st, packed, priority);
        }
        libc::pthread_cond_broadcast(&raw mut (*st).qcond);
        libc::pthread_mutex_unlock(&raw mut (*st).qlock);
    }
}

/// Records an active-token selection on slot `i`, updating selection and decoding scores.
unsafe fn mark_used(st: *mut ExpertStore, layer: c_int, expert: c_int, i: c_int) {
    // SAFETY: Engine thread owns scoring arrays and slot metadata.
    unsafe {
        let s = (*st).slots.add(i as usize);
        (*s).prefetched = 0;
        (*s).used = (*st).token;
        if !(*st).cache_backbone.is_null() {
            memory_touch(&raw mut (*s).memory);
        }
        let key = expert_key(st, layer, expert);
        *(*st).escore.add(key) += (*st).weight;
        *(*st).score.add(i as usize) = if i < (*st).max_slots && layer < (*st).scored_layers {
            if (*st).pass_layer < 0 && (*st).recent_selection != 0.0 {
                *(*st).nscore.add(key) += (*st).recent_selection * (*st).near_weight;
            }
            expert_priority(st, key)
        } else {
            *(*st).escore.add(key)
        };
        if (*st).pass_layer < 0 {
            *(*st).dscore.add(key) += (*st).weight;
            (*expert_store_active_counts(st)).decode_uses += 1;
        }
    }
}

// ---- Cooperative pass wait callbacks for pending expert reads ----

/// Wait context passed to the cooperative pass scheduler while waiting on reads.
#[repr(C)]
struct ReadsWait {
    /// Store owning the awaited expert slots.
    st: *mut ExpertStore,
    /// Layer containing the awaited experts.
    layer: c_int,
    /// Array of `n` expert indices being awaited.
    experts: *const c_int,
    /// Number of experts in `experts`.
    n: c_int,
    /// Whether to wait only for the first projection.
    inputs: bool,
}

/// Chooses a held expert's active completion group for the requested projection.
unsafe fn read_group(w: *const ReadsWait, i: c_int) -> *mut c_void {
    // SAFETY: Each selected slot remains held until both projections finish.
    unsafe {
        let slot = (*(*w).st).slots.add(i as usize);
        if (*w).inputs && !(*slot).inputs.is_null() {
            (*slot).inputs
        } else {
            (*slot).loading
        }
    }
}

/// Yields a cooperative pass until its selected groups are complete.
unsafe fn yield_for_reads(wait: &mut ReadsWait) {
    let desc = PassWait {
        ready: Some(reads_ready),
        block: Some(reads_block),
        context: ptr::from_mut(wait).cast(),
        kind: PASS_WAIT_READ,
        notify: Some(reads_notify),
    };
    // SAFETY: The stack context lives until the cooperative call returns.
    unsafe {
        pass_wait(&raw const desc);
    }
}

/// Pass-wait predicate returning non-zero when every awaited expert finished reading.
unsafe extern "C" fn reads_ready(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to a stack `ReadsWait` kept alive across `pass_wait`.
    unsafe {
        let w = context.cast::<ReadsWait>();
        let st = (*w).st;
        for k in 0..(*w).n {
            let e = *(*w).experts.add(k as usize);
            let g = read_group(w, where_get(st, (*w).layer, e));
            if !g.is_null() && !dispatch_ops::group_done(g) {
                return 0;
            }
        }
        1
    }
}

/// Pass-wait blocker waiting synchronously on every awaited expert's load group.
unsafe extern "C" fn reads_block(context: *mut c_void) {
    // SAFETY: `context` points to a live `ReadsWait`.
    unsafe {
        let w = context.cast::<ReadsWait>();
        let st = (*w).st;
        for k in 0..(*w).n {
            let e = *(*w).experts.add(k as usize);
            let i = where_get(st, (*w).layer, e);
            let g = read_group(w, i);
            if !g.is_null() {
                dispatch_ops::group_wait(g);
            }
        }
    }
}

/// Registers notification on one still-reading expert, or signals `event` if all finished.
unsafe extern "C" fn reads_notify(context: *mut c_void, event: *mut ThreadsEvent) {
    // SAFETY: `context` points to a live `ReadsWait` and `event` to a live `ThreadsEvent`.
    unsafe {
        let w = context.cast::<ReadsWait>();
        let st = (*w).st;
        for k in (0..(*w).n).rev() {
            let e = *(*w).experts.add(k as usize);
            let i = where_get(st, (*w).layer, e);
            let g = read_group(w, i);
            if !g.is_null() && !dispatch_ops::group_done(g) {
                dispatch_ops::group_notify(g, event);
                return;
            }
        }
        threads_event_signal(event);
    }
}

// ---- Read-ahead cancellation, residency cleanup, and dynamic resizing ----

/// Records slot `i` in `layer`'s active read-ahead list without duplicates.
unsafe fn record_prefetch(st: *mut ExpertStore, layer: c_int, i: c_int) {
    // SAFETY: Engine thread holds exclusive access to `prefetch_lists`.
    unsafe {
        let slots = (*st).slots;
        let list = &mut *(*st).prefetch_lists.add(layer as usize);
        if list.len() >= PREFETCH_PRUNE_THRESHOLD {
            list.retain(|&idx| {
                let s = slots.add(idx as usize);
                (*s).prefetched != 0 && c_int::from((*s).layer) == layer && (*s).expert >= 0
            });
        }
        if !list.contains(&i) {
            list.push(i);
        }
    }
}

/// Drops the remaining work for unselected experts after actual routing.
///
/// # Safety
/// The pass holds its selected slots. All indices refer to this live scored layer.
pub(crate) unsafe fn retire_unselected(st: *mut ExpertStore, layer: c_int, selected: &[c_int]) {
    // SAFETY: Another pass may still need a partial read, so leave those intact when shared.
    unsafe {
        let partial = (*st).other_passes.load(Ordering::Relaxed) == 0;
        discard_pieces(st, layer, selected, partial);
    }
}

/// Cancels the active pass's predictions that no reader has started.
///
/// # Safety
/// The caller owns the layer. When `n` is positive, `keep` holds that many expert IDs.
unsafe fn discard_unstarted(
    st: *mut ExpertStore,
    layer: c_int,
    keep: *const c_int,
    n: c_int,
) -> c_int {
    // SAFETY: The caller may pass a null pointer for an empty list.
    unsafe {
        let keep = if n > 0 {
            core::slice::from_raw_parts(keep, n as usize)
        } else {
            &[]
        };
        discard_pieces(st, layer, keep, false)
    }
}

/// Cancels queued pieces, allowing partial retirement only after selection.
///
/// # Safety
/// The engine thread owns the layer. Partial cancellation requires a single active pass.
unsafe fn discard_pieces(
    st: *mut ExpertStore,
    layer: c_int,
    keep: &[c_int],
    partial: bool,
) -> c_int {
    // SAFETY: Double-check piece ownership under the queue lock before cancelling reads.
    unsafe {
        if (*st).prefetching.load(Ordering::SeqCst) == 0 {
            return 0;
        }
        let current_pass = pass_current().cast_const();
        let mut retired = [0 as c_int; EXPERT_STORE_EXPERTS_MAX];
        let mut nc: usize = 0;
        {
            let slots = (*st).slots;
            let list = &mut *(*st).prefetch_lists.add(layer as usize);
            if list.is_empty() {
                return 0;
            }
            list.retain(|&i| {
                let s = slots.add(i as usize);
                let active =
                    (*s).prefetched != 0 && c_int::from((*s).layer) == layer && (*s).expert >= 0;
                if !active {
                    return false;
                }
                if (*s).loading.is_null() || (*s).npiece == 0 || !ptr::eq((*s).issuer, current_pass)
                {
                    return true;
                }
                let e = c_int::from((*s).expert);
                if keep.contains(&e) || slot_held(st, s) {
                    return true;
                }
                let npiece = (*s).npiece as usize;
                let taken =
                    core::slice::from_raw_parts((&raw const (*s).taken).cast::<AtomicU8>(), npiece);
                let can_drop = if partial {
                    taken.iter().any(|flag| flag.load(Ordering::SeqCst) == 0)
                } else {
                    taken.iter().all(|flag| flag.load(Ordering::SeqCst) == 0)
                };
                if can_drop {
                    retired[nc] = i;
                    nc += 1;
                }
                true
            });
        }
        if nc == 0 {
            return 0;
        }
        retired[..nc].sort_unstable_by_key(|&i| (*(*st).slots.add(i as usize)).expert);
        let mut discard = [0u8; EXPERT_STORE_EXPERTS_MAX];
        let mut nr: usize = 0;
        libc::pthread_mutex_lock(&raw mut (*st).qlock);
        for k in 0..nc {
            let i = retired[k];
            let s = (*st).slots.add(i as usize);
            let npiece = (*s).npiece as usize;
            let mut remaining = 0;
            for p in 0..npiece {
                remaining += usize::from((*s).taken[p].load(Ordering::SeqCst) == 0);
            }
            if remaining == 0 || (!partial && remaining != npiece) {
                continue;
            }
            // Reader claims are serialized by the queue lock. Preserve the
            // ownership of started pieces. Only their readers can finish them.
            for p in 0..npiece {
                (*s).taken[p].store(1, Ordering::SeqCst);
            }
            discard[(*s).expert as usize] = remaining as u8;
            retired[nr] = i;
            nr += 1;
        }
        if nr > 0 {
            let end = (*st).qtail;
            let mut write = (*st).qhead;
            let mut read = (*st).qhead;
            while read != end {
                let r_idx = (read as usize) % QUEUE;
                let q = (*st).queue[r_idx];
                let ql = (*st).qlayer[r_idx];
                let s = (*st).slots.add((q >> PIECE_INDEX_BITS) as usize);
                if !(c_int::from((*s).layer) == layer
                    && (*s).expert >= 0
                    && discard[(*s).expert as usize] != 0)
                {
                    let w_idx = (write as usize) % QUEUE;
                    (*st).qlayer[w_idx] = ql;
                    (*st).queue[w_idx] = q;
                    write = write.wrapping_add(1);
                }
                read = read.wrapping_add(1);
            }
            (*st).qtail = write;
            libc::pthread_cond_broadcast(&raw mut (*st).qcond);
        }
        libc::pthread_mutex_unlock(&raw mut (*st).qlock);

        for &i in retired.iter().take(nr) {
            let s = (*st).slots.add(i as usize);
            let expert = c_int::from((*s).expert);
            for _ in 0..discard[expert as usize] {
                piece_finished(st, s, false);
            }
            // A partial load has no published mapping. A started piece can
            // finish later. Slot reuse and release both drain the group first.
            if !slot_reading(st, i) {
                finish(st, i);
            }
            place(st, layer, expert, -1);
            (*s).expert = -1;
            (*(*st).meta.add(i as usize)).expert = -1;
            (*st).cancelled_empty += 1;
            (*s).prefetched = 0;
            (*s).used = (*st).token.wrapping_sub(1);
            *(*st).score.add(i as usize) = f64::NEG_INFINITY;
            unlink_slot(st, i);
            push_back(st, i);
            (*expert_store_active_counts(st)).cancelled += 1;
        }
        if nr > 0 {
            let slots = (*st).slots;
            let list = &mut *(*st).prefetch_lists.add(layer as usize);
            list.retain(|&idx| {
                let s = slots.add(idx as usize);
                (*s).prefetched != 0 && c_int::from((*s).layer) == layer && (*s).expert >= 0
            });
        }
        nr as c_int
    }
}

/// Clears every fresh-slot flag after GPU residency sets have been committed.
unsafe fn clear_fresh_slots(st: *mut ExpertStore) {
    // SAFETY: Visits only the engine-thread slots marked fresh since the previous commit.
    unsafe {
        if (*st).any_fresh == 0 {
            return;
        }
        let fresh = core::slice::from_raw_parts((*st).fresh_list, (*st).nfresh as usize);
        for &i in fresh {
            let s = (*st).slots.add(i as usize);
            (*s).fresh = 0;
            (*s).fresh_listed = 0;
        }
        (*st).nfresh = 0;
        (*st).any_fresh = 0;
    }
}

/// Removes the least valuable GPU mappings without evicting their RAM buffers.
unsafe fn trim_mappings(st: *mut ExpertStore, below: c_int) {
    // SAFETY: The engine owns the scored slots. No mapping is removed from a held
    // layer or from buffers involved in a read, and no slot changes owners here.
    unsafe {
        if !over_mcap(st) {
            return;
        }
        let scores = core::slice::from_raw_parts((*st).score, (*st).max_slots as usize);
        let mut candidates = Vec::with_capacity((*st).nmapped as usize);
        for idx in 0..scores.len() {
            let s = (*st).slots.add(idx);
            if (*s).mapped != 0
                && c_int::from((*s).layer) < below
                && !slot_held(st, s)
                && (*s).loading.is_null()
                && (*s).prefetched == 0
            {
                candidates.push(idx);
            }
        }
        // Match the first minimum of each scan, including ties. Unequal buffers
        // must leave in score order because each can free a different byte count.
        let by_score = |&a: &usize, &b: &usize| scores[a].total_cmp(&scores[b]).then(a.cmp(&b));
        if (*st).sized == 0 {
            let excess = ((*st).nmapped - (*st).mcap) as usize;
            if excess < candidates.len() {
                candidates.select_nth_unstable_by(excess, by_score);
                candidates.truncate(excess);
            }
        } else {
            candidates.sort_unstable_by(by_score);
        }
        for idx in candidates {
            if !over_mcap(st) {
                break;
            }
            let s = (*st).slots.add(idx);
            sys::set_resident(&raw const (*s).b, 0);
            (*s).mapped = 0;
            (*s).fresh = 0;
            (*st).nmapped -= 1;
            (*st).mapped_bytes -= (*s).b.size as u64;
            (*st).unmaps += 1;
            (*st).eviction_gen = (*st).eviction_gen.wrapping_add(1);
        }
    }
}

/// Adjusts slot and GPU map ceilings against pressure, local compression, and available memory.
unsafe fn resize(st: *mut ExpertStore, below: c_int) {
    // SAFETY: Uses raw pointers across memory-policy yields, slot releases, and residency commits.
    unsafe {
        let mem = CACHE_MEMORY.load(Ordering::Acquire);
        let guard_yielded = if !mem.is_null() {
            memory_yield_if_pressured(mem)
        } else {
            0
        };
        let mut avail = 0u64;
        let mut free = read_counters_mem(&mut avail).free;
        let slot = (*st).slot_size;
        let settings = load_settings();
        let growth_margin = (settings.expert_cache_growth_margin_gib * GIB) as u64;
        let freed_memory_delay = settings.times.freed_memory_delay;
        let own_compressed = sys::os_compressed(false);
        if (*st).init == 0 {
            (*st).own_compressed = own_compressed;
            (*st).init = 1;
        }
        let comp_delta = own_compressed.saturating_sub((*st).own_compressed);
        (*st).own_compressed = own_compressed;
        let target = gpu_target(st);
        let room = gpu_room(st, target);
        let gpu_margin = gpu_headroom(target, &settings);
        let used = used_units(st);
        let mapped = mapped_units(st);
        let ceiling = cap_ceiling(st);
        let level = sys::os_pressure();
        let mut squeezed = comp_delta >= SELF_COMPRESS_THRESHOLD && used > (*st).minimum_slots;
        if squeezed && level < SystemMemoryPressure::Critical && !mem.is_null() {
            if guard_yielded > 0 {
                squeezed = false;
            } else if memory_yield_compression(mem, comp_delta) > 0 {
                free = read_counters_mem(&mut avail).free;
                squeezed = false;
            }
        }
        let res = RESERVE.load(Ordering::Relaxed);
        // Give the OS a growth step of warning, bounded by one warning-sized
        // release. The guard pool yields before a live cache loses any slots.
        let advance = if guard_yielded == 0 && (mem.is_null() || memory_occupied(mem) == 0) {
            (res.min(growth_margin) / GROWTH_STEP_DIV).min((used / WARNING_GIVE_DIV) as u64 * slot)
        } else {
            0
        };
        let shortfall = res.saturating_add(advance).saturating_sub(avail);
        let low = level >= SystemMemoryPressure::Warning || squeezed || shortfall > 0;
        if squeezed {
            (*st).bad = sys::clock_now();
        }
        let old_cap = (*st).cap;
        let old_mcap = (*st).mcap;
        let headroom = avail;
        if low {
            (*st).calm = 0;
            let now = sys::clock_now();
            let mut last = LAST_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
            let pending = now - last.at <= freed_memory_delay;
            let mut give = if level >= SystemMemoryPressure::Critical {
                used / CRITICAL_GIVE_DIV
            } else if squeezed || (level >= SystemMemoryPressure::Warning && !pending) {
                used / WARNING_GIVE_DIV + 1
            } else {
                0
            };
            // Even before the previous release shows up, cover any further drop.
            let need = if pending {
                shortfall.min(last.available.saturating_sub(avail))
            } else {
                shortfall
            };
            if slot > 0 {
                give = give.max(need.div_ceil(slot).min(used as u64) as c_int);
            }
            if give > 0 && used > (*st).minimum_slots {
                let keep = (used - give).max((*st).minimum_slots);
                if keep < (*st).cap {
                    (*st).cap = keep;
                    *last = CacheRelease {
                        at: now,
                        available: avail,
                    };
                }
            }
        } else if guard_yielded == 0 {
            (*st).calm = (*st).calm.saturating_add(1);
            if (*st).calm >= CALM_GROWTH_TICKS
                && (*st).cap < ceiling
                && headroom > res.saturating_add(growth_margin)
                && slot > 0
            {
                let step = (headroom - res - growth_margin) / slot / GROWTH_STEP_DIV + 1;
                (*st).cap = ((*st).cap as u64).saturating_add(step).min(ceiling as u64) as c_int;
                (*st).calm = 0;
            }
        }

        // The driver can still count an unmapped buffer. Leave room for that lag
        // between the point where growth stops and the point where we must shrink.
        let trim = gpu_margin / GPU_TRIM_DIV;
        if room < trim && (*st).gpu_driver_at - (*st).unmapped > freed_memory_delay && slot > 0 {
            let excess = (trim.saturating_sub(room) as u64).div_ceil(slot);
            let keep = mapped - excess.min(mapped as u64) as c_int;
            (*st).mcap = (*st).mcap.min(keep.max((*st).minimum_slots));
            (*st).unmapped = sys::clock_now();
        }
        // Count growth from actual demand. An empty or partially filled cache
        // cannot spend the same spare GPU room again on every idle tick.
        if low || guard_yielded > 0 || room <= gpu_margin || mapped < (*st).mcap {
            (*st).calm_map = 0;
        } else {
            (*st).calm_map = (*st).calm_map.saturating_add(1);
            if (*st).calm_map >= CALM_GROWTH_TICKS && (*st).mcap < ceiling && slot > 0 {
                let step = (room - gpu_margin) as u64 / slot / GROWTH_STEP_DIV + 1;
                (*st).mcap = ((*st).mcap as u64).saturating_add(step).min(ceiling as u64) as c_int;
                (*st).calm_map = 0;
            }
        }

        let mut i = (*st).tail;
        while over_cap(st) && i >= 0 {
            let m = *(*st).meta.add(i as usize);
            if c_int::from(m.layer) < below && !meta_held(st, &m) {
                release(st, i);
                (*expert_store_active_counts(st)).given_back += 1;
            }
            i = m.prev;
        }

        trim_mappings(st, below);
        sys::commit_residency((*st).gpu);

        let trace = *CACHE_TRACE.get_or_init(|| std::env::var_os("EREMITE_CACHE_TRACE").is_some());
        if trace && ((*st).cap != old_cap || (*st).mcap != old_mcap) {
            let new_cap = (*st).cap;
            let nslots = (*st).nslots;
            let new_mcap = (*st).mcap;
            let nmapped = (*st).nmapped;
            let max_slots = (*st).max_slots;
            let level_raw = level as c_int;
            let comp_mib = comp_delta as f64 / MIB;
            let avail_gib = avail as f64 / GIB;
            let free_gib = free as f64 / GIB;
            let unwritten_gib = cache_unwritten() as f64 / GIB;
            let room_gib = room as f64 / GIB;
            eprintln!(
                "cache resize: limit {old_cap} -> {new_cap}, allocated {nslots}, \
                 map limit {old_mcap} -> {new_mcap}, mapped {nmapped}, maximum {max_slots}, \
                 pressure {level_raw}, self-compressed +{comp_mib:.2} MiB, \
                 available {avail_gib:.2} GiB, free {free_gib:.2} GiB, \
                 slots not yet written {unwritten_gib:.2} GiB, GPU room {room_gib:.2} GiB"
            );
        }
    }
}

/// Converts a limit in largest-slot units into an equivalent slot count when sized.
#[inline]
unsafe fn units_as_slots(st: *const ExpertStore, units: c_int) -> c_int {
    // SAFETY: Reads `sized`, `slot_size`, `nslots`, and `bytes`.
    unsafe {
        if (*st).sized == 0 {
            return units;
        }
        let limit = (units as u64).saturating_mul((*st).slot_size);
        let extra = if limit > (*st).bytes {
            (limit - (*st).bytes) / (*st).slot_size
        } else {
            0
        };
        (*st).nslots + (extra as c_int)
    }
}

// ---- Public expert store operations ----

/// Allocates and registers a new unstarted store for `layout` on `gpu`.
///
/// # Safety
/// `gpu` must be null (when unused) or a live `Gpu`; `layout` and its `span`/`spans`
/// arrays must be valid and remain alive for the lifetime of the store.
pub unsafe extern "C" fn expert_store_new(
    gpu: *mut Gpu,
    layout: *const ExpertLayout,
) -> *mut ExpertStore {
    if layout.is_null() {
        die_msg("invalid expert layout");
    }
    // SAFETY: Caller passes a valid `ExpertLayout`.
    let l = unsafe { *layout };
    if l.experts < 1
        || l.experts > EXPERT_STORE_EXPERTS_MAX as c_int
        || l.scored_layers < 1
        || l.scored_layers > l.layers
        || l.chosen < 1
        || l.chosen > l.experts
        || l.stage_experts < 0
        || l.stage_experts > l.experts
        || l.parts < 1
        || l.parts > EXPERT_STORE_PARTS as c_int
        || l.span.is_null()
        || l.spans.is_null()
    {
        die_msg("invalid expert layout");
    }

    let reg_guard = STORES_REG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cur = NSTORES.load(Ordering::Relaxed);
    if cur == STORES {
        drop(reg_guard);
        die_msg(&format!("more than {STORES} expert stores"));
    }

    let st: *mut ExpertStore = alloc_zeroed_array(1);
    let layers = l.layers as usize;
    let scored_layers = l.scored_layers as usize;
    let total_experts = layers * (l.experts as usize);

    // SAFETY: `st` is uniquely owned and zero-initialized before publication.
    unsafe {
        (*st).gpu = gpu;
        (*st).pass_layer = -1;
        (*st).cache_busy = 1;
        (*st).head = -1;
        (*st).tail = -1;
        (*st).weight = 1.0;
        (*st).serving = -1;
        (*st).bad = LONG_AGO;
        libc::pthread_mutex_init(&raw mut (*st).qlock, ptr::null());
        libc::pthread_cond_init(&raw mut (*st).qcond, ptr::null());
        (*st).index = cur as c_int;
        (*st).layers = l.layers;
        (*st).scored_layers = l.scored_layers;
        (*st).experts = l.experts;
        (*st).chosen = l.chosen;
        (*st).stage_experts = l.stage_experts;
        (*st).parts = l.parts;
        (*st).span = l.span;
        (*st).spans = l.spans;
        (*st).extra = if l.transform.is_some() { l.extra } else { 0 };
        (*st).transform = l.transform;
        (*st).context = l.context;
        (*st).where_map = alloc_zeroed_array(total_experts);
        (*st).generation = alloc_zeroed_array(layers);
        (*st).ready_generation = alloc_zeroed_array(layers);
        ptr::write_bytes((*st).ready_generation, 0xff, layers);
        (*st).layer_holds = alloc_zeroed_array(layers);
        (*st).ready_unmaps = alloc_zeroed_array(layers);
        (*st).escore = alloc_zeroed_array(total_experts);
        (*st).dscore = alloc_zeroed_array(total_experts);
        (*st).recent_weight = 1.0;
        (*st).nscore = alloc_zeroed_array(total_experts);
        (*st).near_weight = 1.0;
        (*st).layer_bytes = alloc_zeroed_array(scored_layers);
        let lists: Box<[Vec<c_int>]> = vec![Vec::new(); layers].into_boxed_slice();
        (*st).prefetch_lists = Box::into_raw(lists).cast::<Vec<c_int>>();
        (*st).minimum_slots = DEFAULT_PASS_LAYERS * l.experts;
    }

    STORES_TABLE[cur].store(st, Ordering::Release);
    NSTORES.store(cur + 1, Ordering::Release);
    drop(reg_guard);
    st
}

/// Returns the monotonic eviction and unmap generation counter for `st`.
///
/// # Safety
/// `st` may be null or point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_eviction_generation(st: *const ExpertStore) -> u64 {
    if st.is_null() {
        return 0;
    }
    // SAFETY: Caller passes a live `ExpertStore`.
    unsafe { (*st).eviction_gen }
}

/// Returns the current phase's engine counters for a synchronous update.
///
/// # Safety
/// The engine owns the live store. The returned pointer must stay on the current pass.
#[inline]
pub(crate) unsafe fn expert_store_active_counts(st: *mut ExpertStore) -> *mut ExpertStoreCounts {
    // SAFETY: The phase tag indexes a fixed block. Readers only update the separate atomic.
    unsafe { &raw mut (*st).traffic[(*st).phase as usize].engine }
}

/// Credits a completed read to the phase that issued it, even after its pass yielded.
///
/// # Safety
/// The reader owns a piece of this slot until it signals completion.
#[inline]
unsafe fn count_completed(st: *const ExpertStore, slot: *const Slot, bytes: u64) {
    // SAFETY: Both the store and the slot's phase remain stable until the final piece completes.
    unsafe {
        (*st).traffic[(*slot).phase as usize]
            .completed
            .fetch_add(bytes, Ordering::Relaxed)
    };
}

/// Reads one phase's cumulative counters.
///
/// # Safety
/// The engine thread owns the live store and its non-atomic fields.
pub(crate) unsafe fn expert_store_phase_counts(
    st: *const ExpertStore,
    phase: ExpertPhase,
) -> ExpertStoreCounts {
    // SAFETY: Only the atomic byte counter can change during the snapshot.
    unsafe { (*st).traffic[phase as usize].snapshot() }
}

/// Returns the total, prefill and decode counters from one sample of each phase.
///
/// # Safety
/// The engine thread owns this live store.
pub(crate) unsafe fn expert_store_breakdown(
    st: *const ExpertStore,
) -> (ExpertStoreCounts, ExpertStoreCounts, ExpertStoreCounts) {
    // SAFETY: The phases are disjoint and the engine owns all three counter blocks.
    unsafe {
        let prefill = expert_store_phase_counts(st, ExpertPhase::Prefill);
        let decode = expert_store_phase_counts(st, ExpertPhase::Decode);
        let mut total = expert_store_phase_counts(st, ExpertPhase::Other);
        total.add(&prefill);
        total.add(&decode);
        (total, prefill, decode)
    }
}

/// Reads a snapshot of all cumulative expert-store counters.
///
/// # Safety
/// The engine thread owns this live store.
pub unsafe fn expert_store_counts(st: *const ExpertStore) -> ExpertStoreCounts {
    // SAFETY: Only the background byte counters can change during the snapshot.
    unsafe { expert_store_breakdown(st).0 }
}

/// Configures the shared `Memory` controller limit, reserve, timings, and cache margins.
///
/// # Safety
/// `memory` must point to a live, initialized `Memory` controller.
pub unsafe extern "C" fn expert_store_set_memory(memory: *mut Memory, settings: MemorySettings) {
    let d = EXPERT_STORE_DEFAULT_SETTINGS;
    CACHE_MEMORY.store(memory, Ordering::Release);
    let limit = if settings.model_gib > 0.0 {
        (settings.model_gib * GIB) as u64
    } else {
        u64::MAX
    };
    expert_store_set_reserve(settings.reserve_gib);
    let res = RESERVE.load(Ordering::Relaxed);
    // SAFETY: Caller passes a live `Memory` controller.
    let resolved_times = unsafe {
        memory_set_limit(memory, limit);
        memory_set_reserve(
            memory,
            res,
            Some(read_os_counters_cb),
            Some(cache_unwritten),
        );
        memory_set_times(memory, settings.times);
        memory_times(memory)
    };
    let resolved = MemorySettings {
        model_gib: settings.model_gib,
        reserve_gib: if settings.reserve_gib > 0.0 {
            settings.reserve_gib
        } else {
            d.reserve_gib
        },
        times: resolved_times,
        free_pages_only_after_swapout: if settings.free_pages_only_after_swapout > 0.0 {
            settings.free_pages_only_after_swapout
        } else {
            d.free_pages_only_after_swapout
        },
        expert_cache_growth_margin_gib: if settings.expert_cache_growth_margin_gib > 0.0 {
            settings.expert_cache_growth_margin_gib
        } else {
            d.expert_cache_growth_margin_gib
        },
        gpu_memory_limit_margin_gib: if settings.gpu_memory_limit_margin_gib > 0.0 {
            settings.gpu_memory_limit_margin_gib
        } else {
            d.gpu_memory_limit_margin_gib
        },
    };
    *CACHE_SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) = resolved;
}

/// Sets the GiB left available to other programs (`0` or negative selects the default).
pub extern "C" fn expert_store_set_reserve(gib: c_double) {
    let effective = if gib > 0.0 {
        gib
    } else {
        f64::from(EXPERT_STORE_RESERVE_GIB_DEFAULT)
    };
    RESERVE.store((effective * GIB) as u64, Ordering::Relaxed);
}

/// Sets the parent backbone `MemorySlot` that this store's expert slots depend on.
///
/// # Safety
/// `st` must point to a live `ExpertStore`, and `backbone` must be null or outlive `st`.
pub unsafe extern "C" fn expert_store_set_backbone(
    st: *mut ExpertStore,
    backbone: *mut MemorySlot,
) {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { (*st).cache_backbone = backbone };
}

/// Sets whether a request is currently running on `st`.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_set_request_running(st: *mut ExpertStore, running: c_int) {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { (*st).cache_busy = c_int::from(running != 0) };
}

/// Sets how many passes besides the running one currently have GPU work.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_set_other_passes(st: *mut ExpertStore, passes: c_int) {
    // SAFETY: Atomic store synchronizes relaxed visibility with reader threads.
    unsafe { (*st).other_passes.store(passes, Ordering::Relaxed) };
}

/// Sets the token row count for upcoming passes, raising `cap` and `mcap` when needed.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_set_pass_rows(st: *mut ExpertStore, rows: c_int) {
    // SAFETY: Engine thread owns `minimum_slots`, `cap`, and `mcap`.
    unsafe {
        let mut slots = pass_slots(st, rows);
        if (*st).other_passes.load(Ordering::Relaxed) > 0 && slots < (*st).minimum_slots {
            slots = (*st).minimum_slots;
        }
        (*st).minimum_slots = slots;
        if (*st).max_slots != 0 {
            let fewest = (*st).minimum_slots.min(cap_ceiling(st));
            if (*st).cap < fewest {
                (*st).cap = fewest;
            }
            if (*st).mcap < fewest {
                (*st).mcap = fewest;
            }
        }
    }
}

/// Recomputes slot sizes after the model has moved spans into resident storage.
///
/// # Safety
/// The engine exclusively owns this unstarted store and its updated layout.
/// The new layout must fit the memory reservation for the original layout.
pub(crate) unsafe fn rescan_layout(
    st: *mut ExpertStore,
    layers: c_int,
    down: core::ops::Range<u64>,
) {
    // SAFETY: No slots or readers exist before start. The layer size table is already allocated.
    unsafe {
        assert!((*st).slots.is_null());
        (*st).down = down;
        (*st).layout_ready = 0;
        (*st).slot_size = 0;
        (*st).sized = 0;
        ptr::write_bytes((*st).layer_bytes, 0, (*st).scored_layers as usize);
        let _ = expert_store_minimum_bytes(st, layers);
    }
}

/// Returns the minimum bytes `st` requires for `layers` at the current pass row count.
///
/// # Safety
/// `st` must point to a live `ExpertStore` with valid `span` and `spans` arrays.
pub unsafe extern "C" fn expert_store_minimum_bytes(st: *mut ExpertStore, layers: c_int) -> u64 {
    // SAFETY: Reads caller-owned layout arrays and caches computed slot dimensions.
    unsafe {
        if (*st).layout_ready == 0 {
            let mut pin_size = 0u64;
            for l in 0..layers {
                let nspans = *(*st).spans.add(l as usize);
                for e in 0..(*st).experts {
                    let mut size = (*st).extra;
                    let mut pieces = 0u64;
                    for k in 0..nspans {
                        let len = (*span_ptr(st, l, e, k)).len;
                        if len != 0 {
                            let region = io_region(len);
                            size += region;
                            pieces += region.div_ceil(IO_PIECE);
                        }
                    }
                    if pieces > MAX_SLOT_PIECES as u64 {
                        let piece_mib = IO_PIECE >> 20;
                        die_msg(&format!(
                            "layer {l}'s experts take {pieces} reads of {piece_mib} MiB, \
                             more than a slot tracks"
                        ));
                    }
                    if l < (*st).scored_layers {
                        if size > (*st).slot_size {
                            (*st).slot_size = size;
                        }
                        if nspans != 0 {
                            let lb = (*st).layer_bytes.add(l as usize);
                            if size > *lb {
                                *lb = size;
                            }
                        }
                    } else if size > pin_size {
                        pin_size = size;
                    }
                }
            }
            let scored_bound = layers.min((*st).scored_layers);
            let threshold = (*st).slot_size - (*st).slot_size / SIZE_TOLERANCE_DIV;
            for l in 0..scored_bound {
                let lb = *(*st).layer_bytes.add(l as usize);
                if lb != 0 && lb < threshold {
                    (*st).sized = 1;
                }
            }
            (*st).npinned = if layers > (*st).scored_layers {
                (layers - (*st).scored_layers) * (*st).stage_experts
            } else {
                0
            };
            (*st).pinned_bytes = ((*st).npinned as u64) * pin_size;
            (*st).pinned_slot_size = pin_size;
            (*st).layout_ready = 1;
        }
        let scored_page = sys::round_pages((*st).slot_size as usize) as u64;
        let pinned_page = sys::round_pages((*st).pinned_slot_size as usize) as u64;
        ((*st).minimum_slots as u64) * scored_page + ((*st).npinned as u64) * pinned_page
    }
}

/// Returns the minimum bytes `st` requires for `rows` and `layers` without changing pass rows.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_pass_minimum_bytes(
    st: *mut ExpertStore,
    rows: c_int,
    layers: c_int,
) -> u64 {
    // SAFETY: Populates cached layout sizes via `expert_store_minimum_bytes`.
    unsafe {
        let _ = expert_store_minimum_bytes(st, layers);
        let scored_page = sys::round_pages((*st).slot_size as usize) as u64;
        let pinned_page = sys::round_pages((*st).pinned_slot_size as usize) as u64;
        (pass_slots(st, rows) as u64) * scored_page + ((*st).npinned as u64) * pinned_page
    }
}

/// Starts `st`, sizing ceilings, spawning reader threads, and loading pinned stage experts.
///
/// Terminates the process if called more than once on the same store or if a fixed
/// `budget` falls below the store's minimum slot bytes.
///
/// # Safety
/// `st` must point to a live, unstarted `ExpertStore`.
pub unsafe extern "C" fn expert_store_start(st: *mut ExpertStore, budget: u64, layers: c_int) {
    // SAFETY: Initializes slot tables and spawns detached reader threads once.
    unsafe {
        if !(*st).slots.is_null() {
            die_msg("expert_store_start called twice on an active store");
        }
        let _ = expert_store_minimum_bytes(st, layers);
        // The layout scan determines the pieces in a full slot before readers start.
        if (*st).recent_selection != 0.0 {
            (*st).overlap_pieces = (*st).slot_size.div_ceil(IO_PIECE) as c_int;
        }
        let total_map = ((*st).layers as usize) * ((*st).experts as usize);
        ptr::write_bytes((*st).where_map, 0xff, total_map);

        let pin_size = (*st).pinned_slot_size;
        let mut avail = 0u64;
        let counters = read_counters_mem(&mut avail);
        let free = counters.free;
        let gpu_limit = sys::working_set((*st).gpu);
        // Unmapped experts stay available in RAM. Metal limits only the mapped subset.
        let mut limit = u64::MAX;
        if RESERVE.load(Ordering::Relaxed) == 0 {
            expert_store_set_reserve(0.0);
        }
        let res = RESERVE.load(Ordering::Relaxed);
        let fixed = budget > 0;
        let mut effective_budget = if fixed {
            budget
        } else {
            avail.saturating_sub(res)
        };
        if !(*st).cache_backbone.is_null() {
            let account = (*(*st).cache_backbone).account;
            let global_limit = memory_usage((*account).memory).limit;
            if global_limit < limit {
                limit = global_limit;
            }
            if (*account).limit < limit {
                limit = (*account).limit;
            }
        }
        if effective_budget > limit {
            effective_budget = limit;
        }
        let total_scored = ((*st).scored_layers as u64) * ((*st).experts as u64);
        // Keep the direct GPU path when every layer fits. With unequal slot
        // sizes a single scored eviction may not be enough to activate a pin.
        (*st).pin_on_use &= (*st).npinned > 0
            && (*st).sized == 0
            && pin_size == (*st).slot_size
            && effective_budget.saturating_sub((*st).pinned_bytes) / (*st).slot_size < total_scored;
        let initial_pins = if (*st).pin_on_use {
            0
        } else {
            (*st).pinned_bytes
        };
        let scored_budget = effective_budget.saturating_sub((*st).pinned_bytes);
        effective_budget = effective_budget.saturating_sub(initial_pins);

        let bound_bytes = if fixed { effective_budget } else { limit };
        (*st).max_slots = (bound_bytes / (*st).slot_size).min(total_scored) as c_int;
        if (*st).max_slots < (*st).minimum_slots {
            (*st).max_slots = (*st).minimum_slots;
        }
        (*st).max_cap = (*st).max_slots;
        if (*st).sized != 0 {
            let mut smallest = (*st).slot_size;
            let bound = layers.min((*st).scored_layers);
            for l in 0..bound {
                let lb = *(*st).layer_bytes.add(l as usize);
                if lb != 0 && lb < smallest {
                    smallest = lb;
                }
            }
            let most = ((*st).max_cap as u64).saturating_mul((*st).slot_size) / smallest;
            (*st).max_slots = most.min(total_scored) as c_int;
        }

        let min_scored_bytes = ((*st).minimum_slots as u64).saturating_mul((*st).slot_size);
        if fixed && scored_budget < min_scored_bytes {
            die_msg(&format!(
                "an expert cache of {:.1} GiB is too small: a prompt needs {:.1} GiB",
                scored_budget as f64 / GIB,
                f64::from((*st).minimum_slots) * ((*st).slot_size as f64) / GIB
            ));
        }

        let within = avail.saturating_sub(res.saturating_add(initial_pins));
        let available_slots = effective_budget.min(within) / (*st).slot_size;
        if (*st).pin_on_use {
            // Any space beyond all scored experts was never borrowed from draft slots.
            let spare = available_slots
                .saturating_sub(total_scored)
                .min((*st).npinned as u64);
            (*st).max_cap += spare as c_int;
        }
        let ceiling = cap_ceiling(st);
        (*st).cap = available_slots.min(ceiling as u64) as c_int;
        if (*st).cap < (*st).minimum_slots {
            (*st).cap = (*st).minimum_slots;
        }

        // Guard-pool chunks stay out of Metal residency sets, so subtract them from footprint.
        let settings = load_settings();
        let footprint = sys::os_footprint();
        let mem = CACHE_MEMORY.load(Ordering::Acquire);
        let guard = if !mem.is_null() {
            memory_occupied(mem)
        } else {
            0
        };
        let gpu_bound_footprint = footprint.saturating_sub(guard);
        let target = gpu_target(st);
        let room = gpu_room(st, target)
            .saturating_sub(i64::try_from(initial_pins).unwrap_or(i64::MAX))
            .saturating_sub(i64::try_from(gpu_bound_footprint).unwrap_or(i64::MAX))
            .saturating_sub(gpu_headroom(target, &settings));
        let min_i64 = i64::from((*st).minimum_slots).saturating_mul((*st).slot_size as i64);
        (*st).mcap = if room > min_i64 {
            (room / ((*st).slot_size as i64)).min(i64::from(ceiling)) as c_int
        } else {
            (*st).minimum_slots.min(ceiling)
        };

        let total_slots = ((*st).max_slots + (*st).npinned) as usize;
        (*st).slots = alloc_zeroed_array(total_slots);
        (*st).meta = alloc_zeroed_array(total_slots);
        for i in 0..total_slots {
            (*(*st).slots.add(i)).store = st;
            *(*st).meta.add(i) = SlotMeta {
                prev: -1,
                next: -1,
                layer: 0,
                expert: -1,
                holds: 0,
                buf_size: 0,
            };
        }
        if !(*st).cache_backbone.is_null() {
            let account = (*(*st).cache_backbone).account;
            let backbone = (*st).cache_backbone;
            for i in 0..total_slots {
                let slot = (*st).slots.add(i);
                memory_slot_init(
                    &raw mut (*slot).memory,
                    account,
                    MemoryKind::Model,
                    backbone,
                    c"routed expert".as_ptr(),
                    Some(pool_evict),
                    slot.cast::<c_void>(),
                );
                memory_slot_set_role(&raw mut (*slot).memory, MemoryRole::Experts as c_int);
                (*slot).memory.can_evict = Some(pool_can_evict);
                (*slot).memory.automatic = 1;
            }
        }
        (*st).score = alloc_zeroed_array(total_slots);
        for i in 0..total_slots {
            *(*st).score.add(i) = f64::INFINITY;
        }

        start_readers(st);
        (*st).free_list = alloc_zeroed_array((*st).max_slots as usize);
        (*st).fresh_list = alloc_zeroed_array(total_slots);
        for i in (0..(*st).max_slots).rev() {
            let pos = (*st).nfree as usize;
            *(*st).free_list.add(pos) = i;
            (*st).nfree += 1;
        }

        if !load_missing_pinned(st) {
            die_msg("the memory for the stages' experts is unavailable");
        }

        let gpu_left = gpu_room(st, target);
        let guard_after = if !mem.is_null() {
            memory_occupied(mem)
        } else {
            0
        };
        let parts = startup_memory_parts(avail, free, guard_after);
        let cap_val = (*st).cap;
        let cap_gib = f64::from(cap_val) * ((*st).slot_size as f64) / GIB;
        let mcap_val = (*st).mcap;
        let free_gib = parts.free().get() as f64 / GIB;
        let reclaim_gib = parts.reclaimable_file().get() as f64 / GIB;
        let guard_gib = parts.guard_pool().get() as f64 / GIB;
        let reserve_gib = res as f64 / GIB;
        let driver_gib = sys::os_gpu_driver() as f64 / GIB;
        let gpu_limit_gib = gpu_limit as f64 / GIB;
        let gpu_left_note = if gpu_left < i64::MAX {
            format!(
                " ({:.1} GiB below the residency target)",
                gpu_left as f64 / GIB
            )
        } else {
            String::new()
        };
        eprintln!(
            "expert cache: slot ceiling {cap_val} ({cap_gib:.1} GiB) within the shared model \
             budget, up to {mcap_val} mapped for the GPU, {free_gib:.1} GiB free, \
             {reclaim_gib:.1} GiB of reclaimable file cache, and {guard_gib:.1} GiB in the \
             guard pool, {reserve_gib:.1} GiB kept for other programs, GPU resident memory \
             {driver_gib:.1} GiB{gpu_left_note}, GPU working set {gpu_limit_gib:.1} GiB"
        );
        if (*st).sized != 0 {
            let mut smallest = (*st).slot_size;
            let bound = layers.min((*st).scored_layers);
            for l in 0..bound {
                let lb = *(*st).layer_bytes.add(l as usize);
                if lb != 0 && lb < smallest {
                    smallest = lb;
                }
            }
            let smallest_mib = smallest as f64 / MIB;
            let largest_mib = (*st).slot_size as f64 / MIB;
            let max_slots = (*st).max_slots;
            eprintln!(
                "expert slots have their layer's size, {smallest_mib:.2} to {largest_mib:.2} \
                 MiB: the slot ceiling counts the largest, and up to {max_slots} slots fit"
            );
        }
        if (*st).npinned != 0 {
            let npinned = (*st).npinned;
            let pinned_gib = (*st).pinned_bytes as f64 / GIB;
            if (*st).pin_on_use {
                eprintln!(
                    "the stages' {npinned} experts: up to {pinned_gib:.1} GiB, pinned on first use"
                );
            } else {
                eprintln!("the stages' {npinned} experts: {pinned_gib:.1} GiB, resident");
            }
        }
    }
}

/// Returns whether live OS pressure, swapouts, local compression, RAM margin,
/// and GPU headroom allow the requested new RAM and mapping bytes.
unsafe fn preload_headroom_ok(
    st: *mut ExpertStore,
    needed_bytes: u64,
    mapping_bytes: u64,
    start_swapouts: u64,
    start_own_comp: u64,
) -> bool {
    // SAFETY: Reads live counters and GPU driver residency via raw `st`.
    unsafe {
        let mem = CACHE_MEMORY.load(Ordering::Acquire);
        if !mem.is_null() {
            let _ = memory_yield_if_pressured(mem);
        }
        let mut avail = 0u64;
        let counters = read_counters_mem(&mut avail);
        if sys::os_pressure() >= SystemMemoryPressure::Warning {
            return false;
        }
        if counters.swapouts > start_swapouts {
            return false;
        }
        if sys::os_compressed(false).saturating_sub(start_own_comp) >= SELF_COMPRESS_THRESHOLD {
            return false;
        }
        let settings = load_settings();
        let res = RESERVE.load(Ordering::Relaxed);
        let growth_margin = (settings.expert_cache_growth_margin_gib * GIB) as u64;
        let ram_floor = res
            .saturating_add(growth_margin)
            .saturating_add(needed_bytes);
        if avail <= ram_floor {
            return false;
        }
        let target = gpu_target(st);
        if target != i64::MAX {
            let driver = i64::try_from(sys::os_gpu_driver()).unwrap_or(i64::MAX);
            let room = target.saturating_sub(driver);
            let gpu_margin = gpu_headroom(target, &settings);
            let gpu_need = i64::try_from(mapping_bytes).unwrap_or(i64::MAX);
            if room <= gpu_margin.saturating_add(gpu_need) {
                return false;
            }
        }
        true
    }
}

/// Preloads, maps, and commits every missing scored expert when all fit without eviction.
///
/// Returns `1` when every scored expert is resident and committed, or `0` when streaming.
///
/// # Safety
/// `st` may be null or point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_preload_if_fits(st: *mut ExpertStore) -> c_int {
    // SAFETY: Checks null/unstarted before reading fields and allocating batches.
    unsafe {
        if st.is_null() || (*st).slots.is_null() {
            return 0;
        }
        let total_experts = (*st).scored_layers * (*st).experts;
        if (*st).max_slots < total_experts {
            return 0;
        }
        let mut all_bytes = 0u64;
        let mut missing_bytes = 0u64;
        let mut mapping_bytes = 0u64;
        for l in 0..(*st).scored_layers {
            if *(*st).spans.add(l as usize) == 0 {
                continue;
            }
            let slot_sz = sys::round_pages(slot_need_scored(st, ScoredLayer(l)) as usize) as u64;
            all_bytes += ((*st).experts as u64) * slot_sz;
            for e in 0..(*st).experts {
                let i = where_get(st, l, e);
                if i < 0 {
                    missing_bytes += slot_sz;
                    mapping_bytes += slot_sz;
                } else if (*(*st).slots.add(i as usize)).mapped == 0 {
                    mapping_bytes += slot_sz;
                }
            }
        }
        if all_bytes == 0 {
            return 0;
        }
        let cap_bytes = ((*st).cap as u64).saturating_mul((*st).slot_size);
        let mcap_bytes = ((*st).mcap as u64).saturating_mul((*st).slot_size);
        let fits_caps = if (*st).sized != 0 {
            cap_bytes >= all_bytes && mcap_bytes >= all_bytes
        } else {
            (*st).cap >= total_experts && (*st).mcap >= total_experts
        };
        if !fits_caps {
            return 0;
        }
        if mapping_bytes == 0 {
            sys::commit_residency((*st).gpu);
            clear_fresh_slots(st);
            return 1;
        }
        if !(*st).cache_backbone.is_null()
            && memory_room((*(*st).cache_backbone).account) < missing_bytes
        {
            return 0;
        }

        let mut start_avail = 0u64;
        let start_swapouts = read_counters_mem(&mut start_avail).swapouts;
        let start_own_comp = sys::os_compressed(false);
        if !preload_headroom_ok(
            st,
            missing_bytes,
            mapping_bytes,
            start_swapouts,
            start_own_comp,
        ) {
            return 0;
        }

        let mut loaded_all = true;
        let mut batch = [0 as c_int; PRELOAD_BATCH];
        for l in 0..(*st).scored_layers {
            if !loaded_all {
                break;
            }
            if *(*st).spans.add(l as usize) == 0 {
                continue;
            }
            let need = slot_need_scored(st, ScoredLayer(l));
            let rounded = sys::round_pages(need as usize) as u64;
            let mut e = 0;
            while e < (*st).experts && loaded_all {
                if !preload_headroom_ok(
                    st,
                    rounded.min(missing_bytes),
                    rounded,
                    start_swapouts,
                    start_own_comp,
                ) {
                    loaded_all = false;
                    break;
                }
                let mut nb = 0usize;
                while e < (*st).experts && nb < PRELOAD_BATCH {
                    if is_shutdown_requested() {
                        loaded_all = false;
                        break;
                    }
                    let existing = where_get(st, l, e);
                    if existing >= 0 {
                        batch[nb] = existing;
                        nb += 1;
                        e += 1;
                        continue;
                    }
                    let over = if (*st).sized != 0 {
                        (*st).bytes.saturating_add(rounded) > cap_bytes
                    } else {
                        (*st).nslots >= (*st).cap
                    };
                    if (*st).nfree == 0 || over {
                        loaded_all = false;
                        break;
                    }
                    let i = *(*st).free_list.add(((*st).nfree - 1) as usize);
                    let buffer = pool_buffer(st, i, need as usize, false);
                    if buffer.obj.is_null() {
                        loaded_all = false;
                        break;
                    }
                    (*st).nfree -= 1;
                    let s = (*st).slots.add(i as usize);
                    (*s).b = buffer;
                    (*s).written = 0;
                    (*s).mapped = 0;
                    (*s).fresh = 0;
                    (*s).mapped_once = 0;
                    (*s).prefetched = 0;
                    (*s).issuer = ptr::null();
                    (*s).pinned = 0;
                    (*s).holds = 0;
                    (*s).layer = l as i16;
                    (*s).expert = e as i16;
                    let m = (*st).meta.add(i as usize);
                    (*m).holds = 0;
                    (*m).layer = l as i16;
                    (*m).expert = e as i16;
                    (*m).buf_size = buffer.size as u64;
                    (*s).used = (*st).token.wrapping_sub(1);
                    (*st).nslots += 1;
                    (*st).bytes += buffer.size as u64;
                    if !(*st).cache_backbone.is_null() {
                        memory_touch(&raw mut (*s).memory);
                    }
                    place(st, l, e, i);
                    let key = expert_key(st, l, e);
                    *(*st).score.add(i as usize) = expert_priority(st, key);
                    push_front(st, i);
                    start(st, i, true);
                    batch[nb] = i;
                    nb += 1;
                    e += 1;
                }
                for &slot_idx in batch.iter().take(nb) {
                    finish(st, slot_idx);
                    map_slot(st, slot_idx);
                }
            }
            if (*st).any_fresh != 0 {
                sys::commit_residency((*st).gpu);
                clear_fresh_slots(st);
            }
        }
        if (*st).any_fresh != 0 {
            sys::commit_residency((*st).gpu);
            clear_fresh_slots(st);
        }
        c_int::from(loaded_all)
    }
}

/// Returns the mapped buffer for `(layer, expert)`, or null when not resident.
///
/// # Safety
/// `st` must point to a live `ExpertStore`, `at` to at least `parts` writable `u32`s,
/// and `fresh` to a writable `c_int`.
pub unsafe extern "C" fn expert_store_get_buffer(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
    at: *mut u32,
    fresh: *mut c_int,
) -> *const Buf {
    // SAFETY: Caller supplies valid pointers and in-bounds indices.
    unsafe {
        let i = where_get(st, layer, expert);
        if i < 0 {
            return ptr::null();
        }
        let s = (*st).slots.add(i as usize);
        if (*s).pinned == 0 {
            map_slot(st, i);
        }
        *fresh = (*s).fresh;
        ptr::copy_nonoverlapping((*s).at.as_ptr(), at, (*st).parts as usize);
        &raw const (*s).b
    }
}

/// Returns `1` when every configured pinned stage expert is resident, or `0` when any was evicted.
///
/// # Safety
/// `st` may be null or point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_pinned_ready(st: *const ExpertStore) -> c_int {
    // SAFETY: Checks null/unstarted before scanning `max_slots..max_slots + npinned`.
    unsafe {
        if st.is_null() {
            return 1;
        }
        if (*st).npinned == 0 {
            return 1;
        }
        if (*st).slots.is_null() {
            return 0;
        }
        let start_pin = (*st).max_slots;
        let end_pin = start_pin + (*st).npinned;
        for i in start_pin..end_pin {
            let s = (*st).slots.add(i as usize);
            if (*st).pin_on_use && (*s).pinned == 0 {
                continue;
            }
            if (*s).b.obj.is_null() || (*s).expert < 0 {
                return 0;
            }
        }
        1
    }
}

/// Restores every evicted pinned stage expert into its dedicated slot, returning `1` when all fit.
///
/// # Safety
/// `st` must point to a live started `ExpertStore`.
pub unsafe extern "C" fn expert_store_restore_pinned(st: *mut ExpertStore) -> c_int {
    // SAFETY: Engine thread restores missing pinned stage slots under required admission.
    unsafe {
        if st.is_null() || (*st).npinned == 0 {
            return 1;
        }
        if (*st).slots.is_null() {
            return 0;
        }
        c_int::from(load_missing_pinned(st))
    }
}

/// Starts reading missing experts in `experts[..n]` and returns how many are pending.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; when `n > 0`, `experts` must hold `n` valid indices.
pub unsafe extern "C" fn expert_store_start_reads(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) -> c_int {
    // SAFETY: Engine thread accesses slot table through raw pointers.
    unsafe {
        let classified = classify_layer(st, layer);
        let mut reading = 0;
        let mut restored_stage = false;
        (*st).serving = layer;
        for k in 0..n {
            let e = *experts.add(k as usize);
            let i = where_get(st, layer, e);
            if i >= 0 {
                (*(*st).slots.add(i as usize)).used = (*st).token;
            }
        }
        for k in 0..n {
            let e = *experts.add(k as usize);
            let mut i = where_get(st, layer, e);
            let mut fresh = false;
            if i < 0 {
                match classified {
                    ExpertLayer::Scored(scored_layer) => {
                        i = take(st, scored_layer, e, false);
                        if i == TAKE_RESIDENT {
                            i = where_get(st, layer, e);
                        } else {
                            fresh = true;
                        }
                    }
                    ExpertLayer::Stage(stage_layer) => {
                        let Some(pinned) = allocate_and_start_pinned(st, stage_layer, e, false)
                        else {
                            die_msg("the memory for a stage expert is unavailable");
                        };
                        i = pinned.0;
                        restored_stage = true;
                        (*expert_store_active_counts(st)).misses += 1;
                        mark_used(st, layer, e, i);
                        reading += c_int::from(slot_reading(st, i));
                        continue;
                    }
                }
            }
            let pending = if !fresh {
                let s = (*st).slots.add(i as usize);
                if (*s).pinned == 0 {
                    unlink_slot(st, i);
                    push_front(st, i);
                }
                let is_pending = slot_reading(st, i);
                if (*st).pass_layer < 0 && (*st).recent_selection != 0.0 && (*s).prefetched != 0 {
                    let total = (*s).npiece as usize;
                    if is_pending {
                        let done = (*s).read.load(Ordering::Acquire) as usize;
                        let started = (&(*s).taken)[..total]
                            .iter()
                            .filter(|flag| flag.load(Ordering::Relaxed) != 0)
                            .count();
                        // Count completed pieces in full and give half credit to in-flight work.
                        (*st).served_halves += (done + started.max(done)) as u64;
                    } else {
                        (*st).served_halves += 2 * total as u64;
                    }
                    (*st).possible_halves += 2 * total as u64;
                }
                if is_pending {
                    claim(st, i);
                }
                if (*s).prefetched != 0 {
                    (*expert_store_active_counts(st)).prefetch_hits += 1;
                    if is_pending {
                        (*expert_store_active_counts(st)).late += 1;
                    }
                } else {
                    (*expert_store_active_counts(st)).hits += 1;
                }
                is_pending
            } else {
                (*expert_store_active_counts(st)).misses += 1;
                if (*st).pass_layer < 0 && (*st).recent_selection != 0.0 {
                    (*st).demand_fills += 1;
                }
                start(st, i, true);
                slot_reading(st, i)
            };
            mark_used(st, layer, e, i);
            reading += c_int::from(pending);
        }
        if restored_stage {
            sys::commit_residency((*st).gpu);
        }
        reading
    }
}

/// Waits for `experts[..n]` of `layer` to finish reading, yielding inside a pass.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; every listed expert must currently have a slot.
pub unsafe extern "C" fn expert_store_wait_for_reads(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    // SAFETY: `wait` stays alive on this stack across `pass_wait`.
    unsafe {
        let t = sys::clock_now();
        if !pass_current().is_null() {
            let mut wait = ReadsWait {
                st,
                layer,
                experts,
                n,
                inputs: false,
            };
            yield_for_reads(&mut wait);
        }
        for k in 0..n {
            let e = *experts.add(k as usize);
            finish(st, where_get(st, layer, e));
        }
        (*expert_store_active_counts(st)).read_s += sys::clock_now() - t;
    }
}

/// Starts reading `experts[..n]` of `layer` and waits until every read completes.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; when `n > 0`, `experts` must hold `n` valid indices.
pub unsafe extern "C" fn expert_store_read_and_wait(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    // SAFETY: Delegates directly to `expert_store_start_reads` and `expert_store_wait_for_reads`.
    unsafe {
        let _ = expert_store_start_reads(st, layer, experts, n);
        expert_store_wait_for_reads(st, layer, experts, n);
    }
}

/// Counts resident experts in `experts[..n]` as used without starting any reads.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; when `n > 0`, `experts` must hold `n` valid indices.
pub unsafe extern "C" fn expert_store_count_use(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    // SAFETY: Engine thread updates recency list, stats, and scores.
    unsafe {
        for k in 0..n {
            let e = *experts.add(k as usize);
            let i = where_get(st, layer, e);
            if i < 0 {
                continue;
            }
            let s = (*st).slots.add(i as usize);
            if (*s).pinned == 0 {
                unlink_slot(st, i);
                push_front(st, i);
            }
            if (*s).prefetched != 0 {
                (*expert_store_active_counts(st)).prefetch_hits += 1;
            } else {
                (*expert_store_active_counts(st)).hits += 1;
            }
            mark_used(st, layer, e, i);
        }
    }
}

/// Starts reads for `experts[..n]` and adds one eviction hold to each until released.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; `experts` must contain `n` valid expert indices.
pub unsafe extern "C" fn expert_store_hold(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) -> c_int {
    // SAFETY: Bounds-checks `layer`, `n`, and each expert before mutating holds.
    unsafe {
        if layer < 0 || layer >= (*st).scored_layers || n < 1 || n > (*st).experts {
            die_msg("invalid expert set to hold");
        }
        let mut resident = [false; EXPERT_STORE_EXPERTS_MAX];
        for (k, was_resident) in resident.iter_mut().enumerate().take(n as usize) {
            let e = *experts.add(k);
            if e < 0 || e >= (*st).experts {
                die_msg("invalid expert to hold");
            }
            let i = where_get(st, layer, e);
            *was_resident = i >= 0;
            if i >= 0 {
                (*(*st).slots.add(i as usize)).holds += 1;
                (*(*st).meta.add(i as usize)).holds += 1;
            }
        }
        let mut pending = 0;
        for (k, &was_resident) in resident.iter().enumerate().take(n as usize) {
            let e_ptr = experts.add(k);
            pending += expert_store_start_reads(st, layer, e_ptr, 1);
            if !was_resident {
                let i = where_get(st, layer, *e_ptr);
                (*(*st).slots.add(i as usize)).holds += 1;
                (*(*st).meta.add(i as usize)).holds += 1;
            }
        }
        (*st).held_references += n as c_uint;
        pending
    }
}

/// Releases one eviction hold from each expert in `experts[..n]`.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; each listed expert must be currently held.
pub unsafe extern "C" fn expert_store_release(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    // SAFETY: Validates active hold counts before decrementing.
    unsafe {
        for k in 0..n {
            let e = *experts.add(k as usize);
            let i = where_get(st, layer, e);
            if i < 0 || (*(*st).slots.add(i as usize)).holds == 0 {
                die_msg("a held expert lost its slot");
            }
            (*(*st).slots.add(i as usize)).holds -= 1;
            (*(*st).meta.add(i as usize)).holds -= 1;
        }
        if (*st).held_references < n as c_uint {
            die_msg("more experts released than held");
        }
        (*st).held_references -= n as c_uint;
    }
}

/// Adds one whole-layer hold preventing eviction of every expert in `layer`.
///
/// # Safety
/// `st` must point to a live `ExpertStore` and `0 <= layer < layers`.
pub unsafe extern "C" fn expert_store_hold_layer(st: *mut ExpertStore, layer: c_int) {
    // SAFETY: Caller passes an in-bounds layer index.
    unsafe { *(*st).layer_holds.add(layer as usize) += 1 };
}

/// Releases one whole-layer hold on `layer`, aborting on underflow.
///
/// # Safety
/// `st` must point to a live `ExpertStore` and `0 <= layer < layers`.
pub unsafe extern "C" fn expert_store_release_layer(st: *mut ExpertStore, layer: c_int) {
    // SAFETY: Caller passes an in-bounds layer index.
    unsafe {
        let count = (*st).layer_holds.add(layer as usize);
        if *count == 0 {
            die_msg("a layer's hold was released twice");
        }
        *count -= 1;
    }
}

/// Writes the prompt layer, serving layer and accounting phase for cooperative switching.
///
/// # Safety
/// `st` must point to a live `ExpertStore` and `out` to at least `EXPERT_STORE_PASS_VARIABLES` items.
pub unsafe extern "C" fn expert_store_write_pass_variables(
    st: *mut ExpertStore,
    out: *mut PassVariable,
) {
    // SAFETY: Writes addresses of stable heap fields inside `st`.
    unsafe {
        *out = PassVariable {
            address: (&raw mut (*st).pass_layer).cast::<c_void>(),
            bytes: core::mem::size_of::<c_int>(),
        };
        *out.add(1) = PassVariable {
            address: (&raw mut (*st).serving).cast::<c_void>(),
            bytes: core::mem::size_of::<c_int>(),
        };
        *out.add(2) = PassVariable {
            address: (&raw mut (*st).phase).cast::<c_void>(),
            bytes: core::mem::size_of::<ExpertPhase>(),
        };
    }
}

/// Returns `1` when `(layer, expert)` currently owns a slot, or `0` otherwise.
///
/// # Safety
/// `st` must point to a live `ExpertStore` with in-bounds `layer` and `expert`.
pub unsafe extern "C" fn expert_store_has_slot(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
) -> c_int {
    // SAFETY: Caller supplies valid indices.
    unsafe { c_int::from(where_get(st, layer, expert) >= 0) }
}

/// Returns `1` when `(layer, expert)` has a slot whose read has finished, or `0` otherwise.
///
/// # Safety
/// `st` must point to a live `ExpertStore` with in-bounds `layer` and `expert`.
pub unsafe extern "C" fn expert_store_is_ready(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
) -> c_int {
    // SAFETY: Caller supplies valid indices.
    unsafe {
        let i = where_get(st, layer, expert);
        c_int::from(i >= 0 && !slot_reading(st, i))
    }
}

/// Returns `1` when every expert of `layer` is reaped, mapped, and committed, writing `*generation`.
///
/// # Safety
/// `st` must point to a live `ExpertStore` and `generation` to a writable `u64`.
pub unsafe extern "C" fn expert_store_layer_is_reachable(
    st: *mut ExpertStore,
    layer: c_int,
    generation: *mut u64,
) -> c_int {
    // SAFETY: Caller supplies a valid layer index and writable `generation`.
    unsafe {
        let l = layer as usize;
        let current_gen = *(*st).generation.add(l);
        *generation = current_gen;
        if *(*st).ready_generation.add(l) == current_gen
            && *(*st).ready_unmaps.add(l) == (*st).unmaps
        {
            return 1;
        }
        let count = if layer < (*st).scored_layers {
            (*st).experts
        } else {
            (*st).stage_experts
        };
        for e in 0..count {
            let i = where_get(st, layer, e);
            if i < 0 {
                return 0;
            }
            let s = (*st).slots.add(i as usize);
            if !(*s).loading.is_null()
                || ((*s).pinned == 0 && ((*s).mapped == 0 || (*s).fresh != 0))
            {
                return 0;
            }
        }
        *(*st).ready_generation.add(l) = current_gen;
        *(*st).ready_unmaps.add(l) = (*st).unmaps;
        1
    }
}

/// Returns where `(layer, expert)` currently resides.
///
/// # Safety
/// `st` must point to a live `ExpertStore` with in-bounds `layer` and `expert`.
pub unsafe extern "C" fn expert_store_locate(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
) -> ExpertPlace {
    // SAFETY: Caller supplies valid indices.
    unsafe {
        let i = where_get(st, layer, expert);
        if i < 0 {
            ExpertPlace::OnSsd
        } else if (*(*st).slots.add(i as usize)).prefetched == 0 {
            ExpertPlace::InMemory
        } else if slot_reading(st, i) {
            ExpertPlace::BeingReadAhead
        } else {
            ExpertPlace::ReadAhead
        }
    }
}

/// Queues predicted missing experts from `experts[..n]` up to `inflight` per active pass.
///
/// Decoding and prompt passes enforce separate ceilings so bulk prompt read-aheads
/// cannot starve decoding predictions.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; when `n > 0`, `experts` must hold `n` valid indices.
pub unsafe extern "C" fn expert_store_read_ahead(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
    inflight: c_int,
) {
    // SAFETY: Engine thread owns slot acquisition and queue submission.
    unsafe {
        let ExpertLayer::Scored(scored_layer) = classify_layer(st, layer) else {
            return;
        };
        let others = (*st).other_passes.load(Ordering::Relaxed).max(0);
        let limit = inflight.saturating_mul(1 + others);
        let decoding = (*st).pass_layer < 0;
        for k in 0..n {
            let active = if decoding {
                (*st).decode_prefetching.load(Ordering::Relaxed)
            } else {
                (*st).prefetching.load(Ordering::Relaxed)
                    - (*st).decode_prefetching.load(Ordering::Relaxed)
            };
            if active >= limit {
                break;
            }
            let e = *experts.add(k as usize);
            if where_get(st, layer, e) >= 0 {
                continue;
            }
            let i = take(st, scored_layer, e, true);
            if i < 0 {
                return;
            }
            let s = (*st).slots.add(i as usize);
            (*s).prefetched = 1;
            record_prefetch(st, layer, i);
            (*s).issuer = pass_current().cast_const();
            (*s).used = (*st).token;
            if !(*st).cache_backbone.is_null() {
                memory_touch(&raw mut (*s).memory);
            }
            start(st, i, false);
            (*expert_store_active_counts(st)).prefetches += 1;
        }
    }
}

/// Cancels the active pass's unstarted read-aheads for `layer`, sparing `keep[..n]`.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; `keep` may be null only when `n <= 0`.
pub unsafe extern "C" fn expert_store_cancel_read_aheads(
    st: *mut ExpertStore,
    layer: c_int,
    keep: *const c_int,
    n: c_int,
) {
    // SAFETY: Delegates directly to `discard_unstarted`.
    unsafe {
        let _ = discard_unstarted(st, layer, keep, n);
    }
}

/// Clears read-ahead protection on the active pass's predicted slots for `layer`.
///
/// # Safety
/// `st` must point to a live `ExpertStore` with an in-bounds `layer`.
pub unsafe extern "C" fn expert_store_unprotect_read_aheads(st: *mut ExpertStore, layer: c_int) {
    // SAFETY: Engine thread clears `prefetched` only on slots issued by the current pass.
    unsafe {
        let current_pass = pass_current().cast_const();
        let slots = (*st).slots;
        let list = &mut *(*st).prefetch_lists.add(layer as usize);
        if list.is_empty() {
            return;
        }
        list.retain(|&i| {
            let s = slots.add(i as usize);
            if (*s).prefetched == 0 || c_int::from((*s).layer) != layer || (*s).expert < 0 {
                return false;
            }
            if ptr::eq((*s).issuer, current_pass) {
                (*s).prefetched = 0;
                return false;
            }
            true
        });
    }
}

/// Credits repeated routes in a prompt batch without counting them as cache hits.
///
/// # Safety
/// The engine thread owns the store and holds each selected expert in this layer.
pub(crate) unsafe fn credit_prompt_routes(
    st: *mut ExpertStore,
    layer: c_int,
    counts: &[c_int],
    rows: c_int,
) {
    // SAFETY: Only scored layers have selection history. No operation here yields the pass.
    unsafe {
        let ExpertLayer::Scored(_) = classify_layer(st, layer) else {
            return;
        };
        assert_eq!(counts.len(), (*st).experts as usize);
        // During prefill, protect repeated selections for up to one decay horizon.
        let scale = (*st).weight * HALF_LIFE / (HALF_LIFE + f64::from(rows));
        for (expert, &count) in counts.iter().enumerate() {
            // The hold already counted the first use.
            if count <= 1 {
                continue;
            }
            let key = expert_key(st, layer, expert as c_int);
            // During decode, keep the first use plus at most one batch of repeats.
            let repeats = f64::from(count - 1) * scale;
            *(*st).escore.add(key) += repeats / HALF_LIFE;
            *(*st).dscore.add(key) += repeats;
            let index = where_get(st, layer, expert as c_int);
            if (0..(*st).max_slots).contains(&index) {
                *(*st).score.add(index as usize) = expert_priority(st, key);
            }
        }
    }
}

/// Adds conditional demand estimates to the active pass's victim scores.
///
/// # Safety
/// The engine owns the score and mapping tables of the live store.
pub(crate) unsafe fn credit_neighbors(st: *mut ExpertStore, credit: &[u16], layer: Option<c_int>) {
    // SAFETY: The engine owns this store and the bounded layer and slot lookups cannot yield.
    unsafe {
        if (*st).other_passes.load(Ordering::Relaxed) > 0 {
            return;
        }
        let experts = (*st).experts as usize;
        assert_eq!(credit.len(), experts * (*st).scored_layers as usize);
        let begin = layer.unwrap_or(0) as usize * experts;
        let end = if layer.is_some() {
            begin + experts
        } else {
            credit.len()
        };
        for (k, &n) in credit.iter().enumerate().take(end).skip(begin) {
            if n == 0 {
                continue;
            }
            let i = where_get(st, (k / experts) as c_int, (k % experts) as c_int);
            if (0..(*st).max_slots).contains(&i) {
                *(*st).score.add(i as usize) += f64::from(n);
            }
        }
    }
}

/// Returns unfinished work in whole-expert units for this layer's pending reads.
///
/// # Safety
/// The active pass holds each selected expert at the specified layer.
pub(crate) unsafe fn pending_work(st: *const ExpertStore, layer: c_int, experts: &[c_int]) -> f64 {
    // SAFETY: Held slots cannot change. Only the read count can advance concurrently.
    unsafe {
        let mut remaining = 0.0;
        for &e in experts {
            let i = where_get(st, layer, e);
            let slot = (*st).slots.add(i as usize);
            if !(*slot).loading.is_null() {
                let all = (*slot).npiece;
                let done = (*slot).read.load(Ordering::Acquire);
                remaining += f64::from(all.saturating_sub(done)) / f64::from(all.max(1));
            }
        }
        remaining
    }
}

/// Estimates what fraction of a useful read completes before demand.
///
/// # Safety
/// The caller owns the live store on the engine thread.
pub(crate) unsafe fn transfer_benefit(st: *const ExpertStore) -> f32 {
    // SAFETY: Both counters are updated only on this thread.
    unsafe { ((1.0 + (*st).served_halves as f64) / (1.0 + (*st).possible_halves as f64)) as f32 }
}

/// Keeps a resident forecast competitive until its layer consumes the hint.
///
/// # Safety
/// The engine owns the live store, and the router supplied this scored expert.
pub(crate) unsafe fn favor_predicted(
    st: *mut ExpertStore,
    layer: c_int,
    expert: c_int,
    chance: f32,
) {
    // SAFETY: Only held or available scored slots can appear in this layer's table.
    unsafe {
        if (*st).other_passes.load(Ordering::Relaxed) != 0 || (*st).pass_layer >= 0 {
            return;
        }
        let i = where_get(st, layer, expert);
        if (0..(*st).max_slots).contains(&i) {
            let key = expert_key(st, layer, expert);
            let priority = expert_priority(st, key)
                + f64::from(chance) * (1.0 + NEAR_CREDIT * (*st).recent_selection);
            let current = (*st).score.add(i as usize);
            *current = (*current).max(priority);
        }
    }
}

/// Updates the eviction scores of a just-computed layer during single-pass decode.
///
/// # Safety
/// The engine thread holds all selected slots of the scored layer. Each nonzero
/// vote is the number of ranks from the expert's strongest selection to the last rank.
pub(crate) unsafe fn score_completed_layer(
    st: *mut ExpertStore,
    layer: c_int,
    votes: &[u8],
    counts: &ExpertStoreCounts,
) {
    // SAFETY: The engine owns the tables. No slot changes hands during this loop.
    unsafe {
        if (*st).pass_layer >= 0 || (*st).other_passes.load(Ordering::Relaxed) != 0 {
            return;
        }
        assert_eq!(votes.len(), (*st).experts as usize);
        // Until the next pass, prefer layers still ahead. Estimate how much
        // to retain from the fraction of requests already served from memory.
        let hits = counts.hits as f64;
        let keep = if counts.hits == 0 {
            1.0
        } else {
            hits / (hits + counts.misses as f64 + counts.prefetch_hits as f64)
        };
        let ranks = f64::from((*st).chosen + 1);
        for (e, &vote) in votes.iter().enumerate() {
            let slot = where_get(st, layer, e as c_int);
            if !(0..(*st).max_slots).contains(&slot) {
                continue;
            }
            let score = (*st).score.add(slot as usize);
            if vote != 0 {
                // Split the selection credit equally between demand and rank.
                // The hold already added one uniform selection to each history.
                let delta = f64::from(vote) / ranks - 0.5;
                let key = expert_key(st, layer, e as c_int);
                *(*st).escore.add(key) += delta * (*st).weight;
                *(*st).nscore.add(key) += delta * (*st).recent_selection * (*st).near_weight;
            }
            *score = expert_priority(st, expert_key(st, layer, e as c_int)) * keep;
        }
    }
}

/// Adds near-miss credit to `experts[..n]` in scored `layer`, refreshing resident priorities.
///
/// # Safety
/// `st` must point to a live `ExpertStore`; when `n > 0`, `experts` must hold `n` valid indices.
pub unsafe extern "C" fn expert_store_credit_near_misses(
    st: *mut ExpertStore,
    layer: c_int,
    experts: *const c_int,
    n: c_int,
) {
    // SAFETY: Ignores out-of-range or stage layers before updating `nscore` and `score`.
    unsafe {
        if layer < 0 || layer >= (*st).scored_layers {
            return;
        }
        for k in 0..n {
            let e = *experts.add(k as usize);
            let key = expert_key(st, layer, e);
            *(*st).nscore.add(key) += (*st).recent_weight * (*st).near_weight;
            let i = where_get(st, layer, e);
            if (0..(*st).max_slots).contains(&i) {
                let sc = (*st).score.add(i as usize);
                if (*sc).is_finite() {
                    *sc = expert_priority(st, key);
                }
            }
        }
    }
}

/// Sets the active prompt pass's current layer, or `-1` while decoding.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_set_prompt_layer(st: *mut ExpertStore, layer: c_int) {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { (*st).pass_layer = layer };
}

/// Advances the score clock, probes cache growth when due, resizes, and clears fresh flags.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_age_and_resize(st: *mut ExpertStore) {
    // SAFETY: Delegates to `expert_store_resize_in_prompt(st, -1)`.
    unsafe { expert_store_resize_in_prompt(st, -1) };
}

/// Resizes `st` at prompt layer `layer` (releasing only layers before `layer - 1`), or ages if `< 0`.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_resize_in_prompt(st: *mut ExpertStore, layer: c_int) {
    // SAFETY: Uses raw pointers across optional `memory_admit` cache-growth probe and `resize`.
    unsafe {
        if layer < 0 {
            advance_score_clock(st);
        }
        let interval = load_settings().times.available_memory_reading_interval;
        if !(*st).cache_backbone.is_null()
            && layer < 0
            && sys::clock_now() - (*st).last_pool_growth >= interval
            && memory_room((*(*st).cache_backbone).account) < POOL_GROWTH_SLOTS * (*st).slot_size
        {
            let mut growth = MemorySlot::default();
            memory_slot_init(
                &raw mut growth,
                (*(*st).cache_backbone).account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"cache growth".as_ptr(),
                None,
                ptr::null_mut(),
            );
            memory_slot_set_role(&raw mut growth, MemoryRole::Experts as c_int);
            let wanted = [&raw mut growth];
            let bytes = POOL_GROWTH_SLOTS * (*st).slot_size;
            let _ = memory_admit(wanted.as_ptr(), &raw const bytes, 1, MemoryAdmission::Cache);
            memory_slot_remove(&raw mut growth);
            (*st).last_pool_growth = sys::clock_now();
        }
        resize(st, if layer < 0 { (*st).layers } else { layer - 1 });
        if layer < 0 {
            clear_fresh_slots(st);
        }
    }
}

/// Resizes `st` while idle across all layers without aging expert scores.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_resize_when_idle(st: *mut ExpertStore) {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { resize(st, (*st).layers) };
}

/// Waits for every in-flight expert read across all registered stores.
pub extern "C" fn expert_store_wait_for_all_reads() {
    let count = NSTORES.load(Ordering::Acquire);
    for slot_ptr in STORES_TABLE.iter().take(count) {
        let st = slot_ptr.load(Ordering::Acquire);
        if st.is_null() {
            continue;
        }
        // SAFETY: Registered stores stay live while waiting on their slots.
        unsafe {
            if (*st).slots.is_null() {
                continue;
            }
            let total = (*st).max_slots + (*st).npinned;
            for i in 0..total {
                finish(st, i);
            }
        }
    }
}

/// Returns total bytes held by `st` (scored slots plus pinned stage slots).
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_bytes(st: *mut ExpertStore) -> u64 {
    // SAFETY: Reads byte counters on live `st`.
    unsafe {
        let scored = if (*st).sized != 0 {
            (*st).bytes
        } else {
            ((*st).nslots as u64) * (*st).slot_size
        };
        scored + (*st).pinned_resident_bytes
    }
}

/// Returns the number of allocated scored slots in `st`.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_slot_count(st: *mut ExpertStore) -> c_int {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { (*st).nslots }
}

/// Returns the number of scored slots currently mapped for the GPU.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_mapped_count(st: *mut ExpertStore) -> c_int {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { (*st).nmapped }
}

/// Returns the actual bytes of scored slots mapped for the GPU.
///
/// # Safety
/// `st` must point to a live expert store on the engine thread.
pub(crate) unsafe fn expert_store_mapped_bytes(st: *mut ExpertStore) -> u64 {
    // SAFETY: The caller holds the store live for the counter read.
    unsafe { (*st).mapped_bytes }
}

/// Returns the slot count `st` may currently hold.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_slot_limit(st: *mut ExpertStore) -> c_int {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { units_as_slots(st, (*st).cap) }
}

/// Returns the maximum slot count `st` may grow to hold.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_slot_maximum(st: *mut ExpertStore) -> c_int {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { units_as_slots(st, cap_ceiling(st)) }
}

/// Returns a slot's byte size, or the average allocated slot size when per-layer sized.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_slot_bytes(st: *mut ExpertStore) -> u64 {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe {
        if (*st).sized != 0 && (*st).nslots != 0 {
            (*st).bytes / ((*st).nslots as u64)
        } else {
            (*st).slot_size
        }
    }
}

/// Returns how many buffer size conversions `st` has performed.
///
/// # Safety
/// `st` must point to a live `ExpertStore`.
pub unsafe extern "C" fn expert_store_resized_buffer_count(st: *mut ExpertStore) -> u64 {
    // SAFETY: Caller supplies a live `ExpertStore`.
    unsafe { (*st).conversions }
}

/// Returns total payload bytes of scored experts without a slot, writing their count to `*experts`.
///
/// # Safety
/// `st` must point to a live `ExpertStore` and `experts` to a writable `c_int`.
pub unsafe extern "C" fn expert_store_bytes_without_slot(
    st: *mut ExpertStore,
    experts: *mut c_int,
) -> u64 {
    // SAFETY: Reads span lengths for uncached scored experts.
    unsafe {
        let mut total_bytes = 0u64;
        let mut missing = 0 as c_int;
        for l in 0..(*st).scored_layers {
            let nspans = *(*st).spans.add(l as usize);
            for e in 0..(*st).experts {
                if where_get(st, l, e) < 0 {
                    missing += 1;
                    for k in 0..nspans {
                        total_bytes += (*span_ptr(st, l, e, k)).len;
                    }
                }
            }
        }
        *experts = missing;
        total_bytes
    }
}

/// Writes cumulative process-wide busy, demand, and background expert read seconds.
///
/// # Safety
/// `busy`, `demand`, and `background` must each be null or point to a writable `c_double`.
pub unsafe extern "C" fn expert_store_read_times(
    busy: *mut c_double,
    demand: *mut c_double,
    background: *mut c_double,
) {
    let timing = SSD_TIMING.lock().unwrap_or_else(|e| e.into_inner());
    let total_busy = timing.busy
        + if timing.reads != 0 {
            sys::clock_now() - timing.since
        } else {
            0.0
        };
    let demand_s = timing.read[SSD_DEMAND_IDX];
    let background_s = timing.read[SSD_BACKGROUND_IDX];
    drop(timing);
    // SAFETY: Each non-null out-parameter is writable per caller contract.
    unsafe {
        if !busy.is_null() {
            *busy = total_busy;
        }
        if !demand.is_null() {
            *demand = demand_s;
        }
        if !background.is_null() {
            *background = background_s;
        }
    }
}

// ---- Safe Rust typestate backend adapter ----

/// Handle adapting a native [`ExpertStore`] to [`ExpertStoreBackend`] so MoE
/// models operate exclusively through [`UnstartedExpertStore`],
/// [`crate::traits::RunningExpertStore`], [`ExpertStoreCell`], and
/// [`crate::traits::LayerHold`].
///
/// Dropping the handle does not free the underlying store because started stores
/// retain detached reader threads and process-wide registry entries for the life
/// of the engine process.
pub struct ExpertStoreHandle {
    /// Non-null pointer to the registered engine-thread store (`!Send` and `!Sync`).
    raw: NonNull<ExpertStore>,
}

impl ExpertStoreHandle {
    /// Creates a new unstarted store wrapped in [`UnstartedExpertStore`].
    ///
    /// # Safety
    /// `gpu` must be null (when unused) or live; `layout` and its referenced
    /// `span`/`spans` arrays must stay valid for the process lifetime.
    pub unsafe fn new(gpu: *mut Gpu, layout: *const ExpertLayout) -> UnstartedExpertStore<Self> {
        // SAFETY: `expert_store_new` aborts on OOM or invalid layout, so return is non-null.
        let raw = unsafe { expert_store_new(gpu, layout) };
        UnstartedExpertStore::new(Self {
            raw: NonNull::new(raw).expect("expert_store_new returned non-null"),
        })
    }

    /// Creates a new unstarted store directly inside an [`ExpertStoreCell`].
    ///
    /// # Safety
    /// Same lifetime contract as [`Self::new`].
    pub unsafe fn new_cell(gpu: *mut Gpu, layout: *const ExpertLayout) -> ExpertStoreCell<Self> {
        // SAFETY: Caller guarantees `gpu` and `layout` lifetimes.
        ExpertStoreCell::new(unsafe { Self::new(gpu, layout) })
    }

    /// Wraps an existing unstarted store pointer, returning `None` if null or already started.
    ///
    /// # Safety
    /// `raw` must be null or a live `ExpertStore` created by [`expert_store_new`].
    pub unsafe fn from_unstarted_raw(raw: *mut ExpertStore) -> Option<UnstartedExpertStore<Self>> {
        let nn = NonNull::new(raw)?;
        // SAFETY: Caller guarantees `raw` is a live `ExpertStore`.
        if unsafe { !(*nn.as_ptr()).slots.is_null() } {
            return None;
        }
        Some(UnstartedExpertStore::new(Self { raw: nn }))
    }

    /// Returns the underlying raw store pointer for C-ABI interop.
    pub const fn as_ptr(&self) -> *mut ExpertStore {
        self.raw.as_ptr()
    }

    /// Attaches the parent backbone `MemorySlot` before startup.
    ///
    /// # Safety
    /// `backbone` must be null or outlive this store.
    pub unsafe fn set_backbone(&mut self, backbone: *mut MemorySlot) {
        // SAFETY: `self.raw` is live and `backbone` outlives the store.
        unsafe { expert_store_set_backbone(self.raw.as_ptr(), backbone) };
    }

    /// Returns a snapshot of the store's counters, loading `bytes` atomically.
    pub fn counts(&self) -> ExpertStoreCounts {
        // SAFETY: The engine thread owns the store and its non-atomic fields.
        unsafe { expert_store_counts(self.raw.as_ptr()) }
    }

    /// Sets how many other passes currently hold GPU work beside the running pass.
    pub fn set_other_passes(&self, passes: i32) {
        // SAFETY: `self.raw` is a live `ExpertStore`.
        unsafe { expert_store_set_other_passes(self.raw.as_ptr(), passes) };
    }

    /// Sets the active prompt layer, or `None` while decoding.
    pub fn set_prompt_layer(&mut self, layer: Option<usize>) {
        let raw_layer = match layer {
            Some(l) => to_c_int(l, "prompt layer exceeds c_int"),
            None => -1,
        };
        // SAFETY: `self.raw` is a live `ExpertStore`.
        unsafe { expert_store_set_prompt_layer(self.raw.as_ptr(), raw_layer) };
    }

    /// Validates `layer < layers` and returns it as `c_int`.
    fn check_layer(&self, layer: usize) -> c_int {
        let l = to_c_int(layer, "layer index exceeds c_int");
        // SAFETY: `self.raw` points to a live `ExpertStore`.
        let total = unsafe { (*self.raw.as_ptr()).layers };
        assert!(l < total, "layer index {layer} out of range ({total})");
        l
    }

    /// Validates `0 <= expert < experts`.
    fn check_expert(&self, expert: i32) {
        // SAFETY: `self.raw` points to a live `ExpertStore`.
        let total = unsafe { (*self.raw.as_ptr()).experts };
        assert!(
            (0..total).contains(&expert),
            "expert index {expert} out of range ({total})"
        );
    }

    /// Validates every expert index in `experts`.
    fn check_experts(&self, experts: &[i32]) {
        for &e in experts {
            self.check_expert(e);
        }
    }

    /// Starts reads for `experts` in `layer` and returns how many are still pending.
    pub fn start_reads(&mut self, layer: usize, experts: &[i32]) -> usize {
        let l = self.check_layer(layer);
        self.check_experts(experts);
        let n = to_c_int(experts.len(), "expert slice exceeds c_int");
        // SAFETY: `self.raw` is live and `experts` has length `n` of valid indices.
        unsafe { expert_store_start_reads(self.raw.as_ptr(), l, experts.as_ptr(), n) as usize }
    }

    /// Waits for `experts` in `layer` to finish reading, yielding inside a pass.
    pub fn wait_for_reads(&mut self, layer: usize, experts: &[i32]) {
        let l = self.check_layer(layer);
        self.check_experts(experts);
        let n = to_c_int(experts.len(), "expert slice exceeds c_int");
        // SAFETY: `self.raw` is live and `experts` has length `n` of valid indices.
        unsafe { expert_store_wait_for_reads(self.raw.as_ptr(), l, experts.as_ptr(), n) };
    }

    /// Starts reading `experts` in `layer` and waits for completion.
    pub fn read_and_wait(&mut self, layer: usize, experts: &[i32]) {
        let l = self.check_layer(layer);
        self.check_experts(experts);
        let n = to_c_int(experts.len(), "expert slice exceeds c_int");
        // SAFETY: `self.raw` is live and `experts` has length `n` of valid indices.
        unsafe { expert_store_read_and_wait(self.raw.as_ptr(), l, experts.as_ptr(), n) };
    }

    /// Counts resident experts in `experts` as used without starting disk reads.
    pub fn count_use(&mut self, layer: usize, experts: &[i32]) {
        let l = self.check_layer(layer);
        self.check_experts(experts);
        let n = to_c_int(experts.len(), "expert slice exceeds c_int");
        // SAFETY: `self.raw` is live and `experts` has length `n` of valid indices.
        unsafe { expert_store_count_use(self.raw.as_ptr(), l, experts.as_ptr(), n) };
    }

    /// Starts reads and acquires eviction holds for `experts` in `layer`.
    pub fn hold_experts(&mut self, layer: usize, experts: &[i32]) -> usize {
        let l = to_c_int(layer, "layer index exceeds c_int");
        let n = to_c_int(experts.len(), "expert slice exceeds c_int");
        // SAFETY: `self.raw` is live and `expert_store_hold` validates `l`, `n`, and indices.
        unsafe { expert_store_hold(self.raw.as_ptr(), l, experts.as_ptr(), n) as usize }
    }

    /// Releases eviction holds previously acquired for `experts` in `layer`.
    pub fn release_experts(&mut self, layer: usize, experts: &[i32]) {
        let l = self.check_layer(layer);
        self.check_experts(experts);
        let n = to_c_int(experts.len(), "expert slice exceeds c_int");
        // SAFETY: `self.raw` is live and `experts` has length `n` of valid indices.
        unsafe { expert_store_release(self.raw.as_ptr(), l, experts.as_ptr(), n) };
    }

    /// Returns whether `(layer, expert)` currently owns a slot.
    pub fn has_slot(&self, layer: usize, expert: i32) -> bool {
        let l = self.check_layer(layer);
        self.check_expert(expert);
        // SAFETY: `self.raw` is live and indices were validated.
        unsafe { expert_store_has_slot(self.raw.as_ptr(), l, expert) != 0 }
    }

    /// Returns whether `(layer, expert)` is resident and completely read.
    pub fn is_ready(&self, layer: usize, expert: i32) -> bool {
        let l = self.check_layer(layer);
        self.check_expert(expert);
        // SAFETY: `self.raw` is live and indices were validated.
        unsafe { expert_store_is_ready(self.raw.as_ptr(), l, expert) != 0 }
    }

    /// Returns `Some(generation)` when every expert in `layer` is committed and reachable.
    pub fn layer_is_reachable(&self, layer: usize) -> Option<u64> {
        let l = self.check_layer(layer);
        let mut generation = 0u64;
        // SAFETY: `self.raw` is live, `l` is in range, and `generation` is writable.
        let ok =
            unsafe { expert_store_layer_is_reachable(self.raw.as_ptr(), l, &raw mut generation) };
        if ok != 0 { Some(generation) } else { None }
    }

    /// Returns where `(layer, expert)` currently resides.
    pub fn locate(&self, layer: usize, expert: i32) -> ExpertPlace {
        let l = self.check_layer(layer);
        self.check_expert(expert);
        // SAFETY: `self.raw` is live and indices were validated.
        unsafe { expert_store_locate(self.raw.as_ptr(), l, expert) }
    }

    /// Maps `(layer, expert)` for GPU use and returns its buffer pointer, span offsets, and fresh flag.
    pub fn get_buffer(
        &self,
        layer: usize,
        expert: i32,
    ) -> Option<(*const Buf, [u32; EXPERT_STORE_PARTS], bool)> {
        let l = self.check_layer(layer);
        self.check_expert(expert);
        let mut at = [0u32; EXPERT_STORE_PARTS];
        let mut fresh: c_int = 0;
        // SAFETY: `at` holds `EXPERT_STORE_PARTS` entries and `fresh` is writable.
        let buf = unsafe {
            expert_store_get_buffer(
                self.raw.as_ptr(),
                l,
                expert,
                at.as_mut_ptr(),
                &raw mut fresh,
            )
        };
        if buf.is_null() {
            None
        } else {
            Some((buf, at, fresh != 0))
        }
    }

    /// Queues predicted missing experts up to `inflight` per active pass.
    pub fn read_ahead(&mut self, layer: usize, experts: &[i32], inflight: usize) {
        let l = self.check_layer(layer);
        self.check_experts(experts);
        let n = to_c_int(experts.len(), "expert slice exceeds c_int");
        let cap = to_c_int(inflight, "inflight limit exceeds c_int");
        // SAFETY: `self.raw` is live and `experts` has length `n` of valid indices.
        unsafe { expert_store_read_ahead(self.raw.as_ptr(), l, experts.as_ptr(), n, cap) };
    }

    /// Cancels the active pass's unstarted read-aheads for `layer`, keeping `keep`.
    pub fn cancel_read_aheads(&mut self, layer: usize, keep: &[i32]) {
        let l = self.check_layer(layer);
        let n = to_c_int(keep.len(), "keep slice exceeds c_int");
        let ptr_keep = if keep.is_empty() {
            ptr::null()
        } else {
            keep.as_ptr()
        };
        // SAFETY: `self.raw` is live and `ptr_keep` is valid for `n` items.
        unsafe { expert_store_cancel_read_aheads(self.raw.as_ptr(), l, ptr_keep, n) };
    }

    /// Clears read-ahead protection for the active pass's predictions in `layer`.
    pub fn unprotect_read_aheads(&mut self, layer: usize) {
        let l = self.check_layer(layer);
        // SAFETY: `self.raw` is live and `l` is in range.
        unsafe { expert_store_unprotect_read_aheads(self.raw.as_ptr(), l) };
    }

    /// Credits near-miss experts in scored `layer`.
    pub fn credit_near_misses(&mut self, layer: usize, experts: &[i32]) {
        let l = to_c_int(layer, "layer index exceeds c_int");
        // SAFETY: `self.raw` points to a live `ExpertStore`.
        let scored = unsafe { (*self.raw.as_ptr()).scored_layers };
        if l >= scored {
            return;
        }
        self.check_experts(experts);
        let n = to_c_int(experts.len(), "near-miss slice exceeds c_int");
        // SAFETY: `self.raw` is live and `experts` has length `n` of valid indices.
        unsafe { expert_store_credit_near_misses(self.raw.as_ptr(), l, experts.as_ptr(), n) };
    }

    /// Ages expert scores and resizes slot and map ceilings between tokens.
    pub fn age_and_resize(&mut self) {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_age_and_resize(self.raw.as_ptr()) };
    }

    /// Resizes during a prompt pass at `layer`, keeping `layer - 1` and later layers.
    pub fn resize_in_prompt(&mut self, layer: usize) {
        let l = to_c_int(layer, "prompt layer exceeds c_int");
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_resize_in_prompt(self.raw.as_ptr(), l) };
    }

    /// Returns total allocated bytes across scored and resident pinned stage slots.
    pub fn bytes(&self) -> ModelBytes {
        // SAFETY: `self.raw` is live.
        ModelBytes::new(unsafe { expert_store_bytes(self.raw.as_ptr()) })
    }

    /// Returns whether every configured pinned stage expert is currently resident.
    pub fn pinned_ready(&self) -> bool {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_pinned_ready(self.raw.as_ptr()) != 0 }
    }

    /// Restores any evicted pinned stage experts into their dedicated pinned slots.
    pub fn restore_pinned(&mut self) -> bool {
        // SAFETY: `self.raw` is live and started.
        unsafe { expert_store_restore_pinned(self.raw.as_ptr()) != 0 }
    }

    /// Returns the number of allocated scored slots.
    pub fn slot_count(&self) -> usize {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_slot_count(self.raw.as_ptr()) as usize }
    }

    /// Returns the number of mapped scored slots in GPU residency sets.
    pub fn mapped_count(&self) -> usize {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_mapped_count(self.raw.as_ptr()) as usize }
    }

    /// Returns the current slot limit.
    pub fn slot_limit(&self) -> usize {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_slot_limit(self.raw.as_ptr()) as usize }
    }

    /// Returns the maximum slot limit.
    pub fn slot_maximum(&self) -> usize {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_slot_maximum(self.raw.as_ptr()) as usize }
    }

    /// Returns the slot byte size (or average allocated size when per-layer sized).
    pub fn slot_bytes(&self) -> u64 {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_slot_bytes(self.raw.as_ptr()) }
    }

    /// Returns how many buffer size conversions have completed.
    pub fn resized_buffer_count(&self) -> u64 {
        // SAFETY: `self.raw` is live.
        unsafe { expert_store_resized_buffer_count(self.raw.as_ptr()) }
    }

    /// Returns `(bytes, expert_count)` for scored experts currently without a slot.
    pub fn bytes_without_slot(&self) -> (u64, usize) {
        let mut count: c_int = 0;
        // SAFETY: `self.raw` is live and `count` is writable.
        let bytes = unsafe { expert_store_bytes_without_slot(self.raw.as_ptr(), &raw mut count) };
        (bytes, count as usize)
    }

    /// Returns the per-pass variables swapped by the cooperative pass scheduler.
    pub fn write_pass_variables(&self) -> [PassVariable; EXPERT_STORE_PASS_VARIABLES] {
        let mut out = [PassVariable {
            address: ptr::null_mut(),
            bytes: 0,
        }; EXPERT_STORE_PASS_VARIABLES];
        // SAFETY: `out` has length `EXPERT_STORE_PASS_VARIABLES`.
        unsafe { expert_store_write_pass_variables(self.raw.as_ptr(), out.as_mut_ptr()) };
        out
    }
}

impl ActiveRequestTarget for ExpertStoreHandle {
    fn set_request_running(&self, running: bool) {
        // SAFETY: `self.raw` is a live `ExpertStore`.
        unsafe { expert_store_set_request_running(self.raw.as_ptr(), c_int::from(running)) };
    }
}

impl ExpertStoreBackend for ExpertStoreHandle {
    fn set_pass_rows(&mut self, rows: PassRows) {
        let r = to_c_int(rows.get(), "pass row count exceeds c_int");
        // SAFETY: `self.raw` is a live `ExpertStore`.
        unsafe { expert_store_set_pass_rows(self.raw.as_ptr(), r) };
    }

    fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes {
        let l = to_c_int(layers.get(), "layer count exceeds c_int");
        // SAFETY: `self.raw` is a live `ExpertStore` owned by the engine thread.
        ModelBytes::new(unsafe { expert_store_minimum_bytes(self.raw.as_ptr(), l) })
    }

    fn pass_minimum_bytes(&self, rows: PassRows, layers: LayerCount) -> ModelBytes {
        let r = to_c_int(rows.get(), "pass row count exceeds c_int");
        let l = to_c_int(layers.get(), "layer count exceeds c_int");
        // SAFETY: `self.raw` is a live `ExpertStore`.
        ModelBytes::new(unsafe { expert_store_pass_minimum_bytes(self.raw.as_ptr(), r, l) })
    }

    fn start_once(&mut self, budget: StoreBudget, layers: LayerCount) {
        let raw_budget = match budget {
            StoreBudget::Auto => 0,
            StoreBudget::Fixed(bytes) => bytes.get(),
        };
        let l = to_c_int(layers.get(), "layer count exceeds c_int");
        // SAFETY: Called once by `UnstartedExpertStore::start`.
        unsafe { expert_store_start(self.raw.as_ptr(), raw_budget, l) };
    }

    fn preload_if_fits(&mut self) -> ResidencyMode {
        // SAFETY: `self.raw` is a live started `ExpertStore`.
        let all = unsafe { expert_store_preload_if_fits(self.raw.as_ptr()) };
        if all != 0 {
            ResidencyMode::AllResident
        } else {
            ResidencyMode::Streaming
        }
    }

    fn pinned_ready(&self) -> bool {
        // SAFETY: `self.raw` is a live `ExpertStore`.
        unsafe { expert_store_pinned_ready(self.raw.as_ptr()) != 0 }
    }

    fn restore_pinned(&mut self, min: &MinimumGuard<'_>) -> Result<(), LoadError> {
        // SAFETY: `self.raw` is a live started `ExpertStore` with `min` already admitted.
        if unsafe { expert_store_restore_pinned(self.raw.as_ptr()) != 0 } {
            Ok(())
        } else {
            Err(LoadError::OutOfMemory {
                needed: min.reserved(),
            })
        }
    }

    fn resize_when_idle(&mut self) -> usize {
        // SAFETY: `self.raw` is a live started `ExpertStore`.
        unsafe {
            expert_store_resize_when_idle(self.raw.as_ptr());
            expert_store_slot_count(self.raw.as_ptr()) as usize
        }
    }

    fn age_and_resize(&mut self) {
        // SAFETY: `self.raw` is a live started `ExpertStore`.
        unsafe { expert_store_age_and_resize(self.raw.as_ptr()) };
    }

    fn eviction_generation(&self) -> u64 {
        // SAFETY: `self.raw` is a live `ExpertStore`.
        unsafe { expert_store_eviction_generation(self.raw.as_ptr()) }
    }

    fn hold_layer(&self, layer: usize) {
        let l = self.check_layer(layer);
        // SAFETY: `self.raw` is a live `ExpertStore` and `l` is in range.
        unsafe { expert_store_hold_layer(self.raw.as_ptr(), l) };
    }

    fn release_layer(&self, layer: usize) {
        let l = self.check_layer(layer);
        // SAFETY: `self.raw` is a live `ExpertStore` and `l` is in range.
        unsafe { expert_store_release_layer(self.raw.as_ptr(), l) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytes::IO_SECTOR_BYTES;
    use crate::memory::{
        MemoryAccount, memory_account_init, memory_free, memory_maintain, memory_new,
        memory_set_policy,
    };
    use crate::platform::memory_policy::{PlatformMemory, PlatformMemoryOps, PlatformMemoryState};
    use crate::platform::threads::{
        threads_event_free, threads_event_new, threads_event_take, threads_event_wait,
    };
    use core::cell::Cell;
    use std::sync::MutexGuard;

    /// Route display codes and row totals must describe the same source.
    #[test]
    fn route_source_matches_transfer_and_status() {
        let mut counts = ExpertStoreCounts::ZERO;
        for (code, source) in [
            RouteSource::from(ExpertPlace::InMemory),
            RouteSource::from(ExpertPlace::ReadAhead),
            RouteSource::from(ExpertPlace::BeingReadAhead),
            RouteSource::Substitute,
            RouteSource::from(ExpertPlace::OnSsd),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(source as usize, code);
            assert_eq!(source.transferred(), matches!(code, 1 | 2 | 4));
            // SAFETY: The test owns this stack record.
            unsafe { source.count(&raw mut counts) };
        }
        assert_eq!(
            [
                counts.row_own,
                counts.row_ahead,
                counts.row_late,
                counts.row_sub,
                counts.row_ssd
            ],
            [1; 5]
        );
    }

    /// Bounded ranking must preserve total-order ties, signed zeros and NaNs.
    #[test]
    fn bounded_ranking_matches_a_stable_sort() {
        let scores = [
            f32::NAN,
            1.0,
            1.0,
            -0.0,
            0.0,
            f32::INFINITY,
            -f32::NAN,
            -3.0,
        ];
        for mask in 0..=u8::MAX {
            let used: [u8; 8] = core::array::from_fn(|i| (mask >> i) & 1);
            let mut sorted: Vec<i32> = (0..8).filter(|&i| used[i as usize] == 0).collect();
            sorted.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
            let mut top = [0; 4];
            let n = top_unselected(&scores, &used, &mut top, |a, b| a.total_cmp(&b).is_gt());
            assert_eq!(top[..n], sorted[..sorted.len().min(top.len())]);
        }
    }

    /// Repeated near misses earn one vote. Selected experts never earn another.
    #[test]
    fn near_misses_follow_the_biased_router_only_once() {
        let rows = [[1.0, -3.0, 0.0, 6.0], [2.0, 4.0, -3.0, 5.0]];
        let mut ids = [-1; 4];
        let n = near_miss_ids::<4, 2>(
            &rows,
            &[0.0, 0.0, 0.4, 0.0],
            &[0, 0, 0, 2],
            &mut ids,
            sigmoid_score,
            |_| {},
        );
        assert_eq!(&ids[..n], &[2, 0, 1]);
    }

    /// Each engine event contributes once. A delayed I/O completion stays with its issuer.
    #[test]
    fn overlapping_phases_count_each_field_once() {
        let mut live = ExpertStoreCounts {
            hits: 1,
            misses: 2,
            prefetch_hits: 3,
            prefetches: 4,
            bytes: 5,
            evictions: 6,
            late: 7,
            cancelled: 8,
            substituted: 9,
            remaps: 10,
            given_back: 11,
            decode_uses: 12,
            row_own: 13,
            row_ahead: 14,
            row_late: 15,
            row_sub: 16,
            row_ssd: 17,
            row_unique: 18,
            read_s: 0.25,
        };
        // SAFETY: The test owns zeroed store and slot allocations and starts no readers.
        unsafe {
            let store = alloc_zeroed_array::<ExpertStore>(1);
            let pending = alloc_zeroed_array::<Slot>(1);
            let expected = live;
            let bytes = live.bytes;
            live.bytes = 0;
            {
                let _prompt = ExpertInterval::begin(store, ExpertPhase::Prefill);
                *expert_store_active_counts(store) = live;
                (*pending).phase = (*store).phase;
                {
                    let _decode = ExpertInterval::begin(store, ExpertPhase::Decode);
                    (*expert_store_active_counts(store)).hits += 1;
                    count_completed(store, pending, bytes);
                }
                assert_eq!((*store).phase, ExpertPhase::Prefill);
            }
            assert_eq!((*store).phase, ExpertPhase::Other);
            (*expert_store_active_counts(store)).misses += 1;
            let (all, prefill, decode) = expert_store_breakdown(store);
            assert_eq!(prefill, expected);
            assert_eq!(
                decode,
                ExpertStoreCounts {
                    hits: 1,
                    ..ExpertStoreCounts::ZERO
                }
            );
            assert_eq!(
                all,
                ExpertStoreCounts {
                    hits: expected.hits + 1,
                    misses: expected.misses + 1,
                    ..expected
                }
            );
            libc::free(pending.cast());
            libc::free(store.cast());
        }
    }

    /// Unaligned file starts must keep every piece touching either input matrix in front.
    #[test]
    fn projection_order_preserves_boundary_pieces() {
        let matrix = 5_898_240;
        let length = 3 * matrix;
        let mut bytes = vec![0; io_region(length) as usize];
        for offset in [0, 1, IO_SECTOR_BYTES / 2, IO_SECTOR_BYTES - 1] {
            let mut storage = [IoPiece::default(); MAX_SLOT_PIECES];
            let (count, _) = io_split_slice(&mut storage, 0, offset, length, &mut bytes).unwrap();
            let pieces = &mut storage[..count];
            let original = pieces.to_vec();
            let ready = prioritize_inputs(pieces, offset, matrix..2 * matrix);
            assert!(ready > 0 && ready < count);
            for (k, p) in pieces.iter().enumerate() {
                let down_only = p.off >= offset + matrix && p.off + p.len <= offset + 2 * matrix;
                assert_eq!(k >= ready, down_only);
            }
            pieces.sort_unstable_by_key(|p| p.off);
            for (p, q) in pieces.iter().zip(original) {
                assert_eq!((p.off, p.len, p.dst), (q.off, q.len, q.dst));
            }
            assert_eq!(prioritize_inputs(pieces, offset, matrix..matrix + 1), count);
        }
    }

    /// Completion of the first projection is distinct from full completion and from cancellation.
    #[test]
    fn input_group_requires_every_input_piece() {
        // SAFETY: All records are zero-initialized like store slots. No readers are live.
        unsafe {
            let st = alloc_zeroed_array::<ExpertStore>(1);
            let slot = alloc_zeroed_array::<Slot>(1);
            (*st).slots = slot;
            for cancel in [false, true] {
                (*slot).loading = dispatch_ops::group_new();
                (*slot).inputs = dispatch_ops::group_new();
                (*slot).input_pieces = 2;
                (*slot).inputs_left.store(2, Ordering::Relaxed);
                (*slot).npiece = 3;
                (*slot).read.store(0, Ordering::Relaxed);
                (*slot).unfinished.store(3, Ordering::Relaxed);
                dispatch_ops::group_enter((*slot).inputs);
                for _ in 0..3 {
                    dispatch_ops::group_enter((*slot).loading);
                }
                complete_matrix(slot, 1);
                piece_finished(st, slot, true);
                assert!(!dispatch_ops::group_done((*slot).inputs));
                if !cancel {
                    complete_matrix(slot, 0);
                }
                piece_finished(st, slot, !cancel);
                assert_eq!(dispatch_ops::group_done((*slot).inputs), !cancel);
                assert!(slot_reading(st, 0));
                complete_matrix(slot, 2);
                piece_finished(st, slot, true);
                assert!(dispatch_ops::group_done((*slot).inputs));
                assert!(!slot_reading(st, 0));
                finish(st, 0);
                assert!((*slot).inputs.is_null());
            }
            libc::free(slot.cast());
            libc::free(st.cast());
        }
    }

    /// Serializes unit tests that touch the process-global store registry and settings.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Shared synthetic OS counters and GPU telemetry toggled by unit tests.
    struct MockEnv {
        /// Synthetic monotonic clock in seconds.
        now: f64,
        /// Synthetic free physical RAM in bytes.
        free: u64,
        /// Synthetic OS file cache in bytes.
        file: u64,
        /// Synthetic cumulative system compressions.
        compressions: u64,
        /// Synthetic cumulative kernel swap-out page count.
        swapouts: u64,
        /// Synthetic OS pressure level.
        pressure: SystemMemoryPressure,
        /// Synthetic process physical footprint in bytes.
        footprint: u64,
        /// Synthetic process-local compressed bytes.
        compressed: u64,
        /// Synthetic GPU driver resident bytes.
        gpu_driver: u64,
        /// Synthetic GPU recommended working set in bytes.
        working_set: u64,
        /// Total residency-add calls recorded.
        residency_added: usize,
        /// Total residency-remove calls recorded.
        residency_removed: usize,
        /// Total residency-commit calls recorded.
        residency_commits: usize,
    }

    impl MockEnv {
        /// Returns a calm, spacious default environment suitable for sizing tests.
        const fn spacious() -> Self {
            Self {
                now: 100.0,
                free: 48 << 30,
                file: 20 << 30,
                compressions: 0,
                swapouts: 0,
                pressure: SystemMemoryPressure::Normal,
                footprint: 8 << 30,
                compressed: 0,
                gpu_driver: 0,
                working_set: 128 << 30,
                residency_added: 0,
                residency_removed: 0,
                residency_commits: 0,
            }
        }
    }

    /// Global mock environment read by `fn()` hooks while `TEST_LOCK` is held.
    static MOCK_ENV: Mutex<MockEnv> = Mutex::new(MockEnv::spacious());

    /// Reads synthetic monotonic seconds.
    fn mock_now() -> f64 {
        MOCK_ENV.lock().unwrap_or_else(|e| e.into_inner()).now
    }

    /// Reads synthetic OS page counters.
    fn mock_counters() -> SystemMemoryCounters {
        let e = MOCK_ENV.lock().unwrap_or_else(|e| e.into_inner());
        SystemMemoryCounters {
            free: e.free,
            file: e.file,
            compressor: 0,
            swapouts: e.swapouts,
            compressions: e.compressions,
            total: 128 << 30,
        }
    }

    /// Reads synthetic OS memory pressure level.
    fn mock_pressure() -> SystemMemoryPressure {
        MOCK_ENV.lock().unwrap_or_else(|e| e.into_inner()).pressure
    }

    /// Reads synthetic process physical footprint.
    fn mock_footprint() -> u64 {
        MOCK_ENV.lock().unwrap_or_else(|e| e.into_inner()).footprint
    }

    /// Reads synthetic process-local compressed memory.
    fn mock_compressed(_peak: bool) -> u64 {
        MOCK_ENV
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .compressed
    }

    /// Reads synthetic GPU driver resident memory.
    fn mock_gpu_driver() -> u64 {
        MOCK_ENV
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gpu_driver
    }

    /// Reads synthetic GPU recommended working set.
    fn mock_working_set() -> u64 {
        MOCK_ENV
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .working_set
    }

    /// Records residency add/remove events.
    fn mock_on_resident(resident: bool) {
        let mut e = MOCK_ENV.lock().unwrap_or_else(|e| e.into_inner());
        if resident {
            e.residency_added += 1;
        } else {
            e.residency_removed += 1;
        }
    }

    /// Records residency commit events.
    fn mock_on_commit() {
        MOCK_ENV
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .residency_commits += 1;
    }

    /// RAII test harness restoring global store registry, settings, hooks, and open `/dev/zero`.
    struct TestHarness {
        /// Serial lock guard held across the test body.
        _lock: MutexGuard<'static, ()>,
        /// Stores allocated during the test to reclaim on drop.
        owned_stores: Vec<*mut ExpertStore>,
        /// Optional `Memory` controller freed after owned stores are reclaimed.
        owned_memory: *mut Memory,
        /// Open read-only `/dev/zero` descriptor (`-1` when unused).
        zero_fd: c_int,
    }

    impl TestHarness {
        /// Installs deterministic host-buffer hooks with reader spawning disabled.
        fn new(defer_demand: bool) -> Self {
            let lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            *MOCK_ENV.lock().unwrap_or_else(|e| e.into_inner()) = MockEnv::spacious();
            RESERVE.store(0, Ordering::Relaxed);
            *CACHE_SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) =
                EXPERT_STORE_DEFAULT_SETTINGS;
            CACHE_MEMORY.store(ptr::null_mut(), Ordering::Release);
            LAST_RELEASE.lock().unwrap_or_else(|e| e.into_inner()).at = LONG_AGO;
            sys::clear_deferred();
            sys::HOOKS.with(|slot| {
                *slot.borrow_mut() = Some(sys::Hooks {
                    now: Some(mock_now),
                    counters: Some(mock_counters),
                    pressure: Some(mock_pressure),
                    footprint: Some(mock_footprint),
                    compressed: Some(mock_compressed),
                    gpu_driver: Some(mock_gpu_driver),
                    working_set: Some(mock_working_set),
                    host_buffers: true,
                    spawn_readers: false,
                    defer_demand,
                    on_resident: Some(mock_on_resident),
                    on_commit: Some(mock_on_commit),
                });
            });
            // SAFETY: Opens read-only `/dev/zero` for deterministic zero-filled reads.
            let zero_fd = unsafe { libc::open(c"/dev/zero".as_ptr(), libc::O_RDONLY) };
            assert!(zero_fd >= 0, "failed to open /dev/zero");
            Self {
                _lock: lock,
                owned_stores: Vec::new(),
                owned_memory: ptr::null_mut(),
                zero_fd,
            }
        }

        /// Registers a store pointer for teardown on drop.
        fn track_store(&mut self, st: *mut ExpertStore) -> *mut ExpertStore {
            self.owned_stores.push(st);
            st
        }

        /// Attaches a fresh `Memory` controller configured with `settings`.
        fn attach_memory(&mut self, settings: MemorySettings) -> *mut Memory {
            let mem = memory_new();
            self.owned_memory = mem;
            // SAFETY: `mem` stays live until `TestHarness::drop`.
            unsafe { expert_store_set_memory(mem, settings) };
            mem
        }
    }

    impl Drop for TestHarness {
        fn drop(&mut self) {
            sys::run_deferred();
            for &st in self.owned_stores.iter().rev() {
                // SAFETY: Reclaims test store whose detached readers were never spawned.
                unsafe {
                    if !(*st).slots.is_null() {
                        let total = (*st).max_slots + (*st).npinned;
                        for i in 0..total {
                            cancel(st, i);
                            let s = (*st).slots.add(i as usize);
                            if !(*s).b.obj.is_null() {
                                sys::free_buf(&raw mut (*s).b);
                            }
                            if !(*st).cache_backbone.is_null() {
                                memory_slot_remove(&raw mut (*s).memory);
                            }
                        }
                        libc::free((*st).slots.cast::<c_void>());
                        libc::free((*st).meta.cast::<c_void>());
                        libc::free((*st).score.cast::<c_void>());
                        libc::free((*st).free_list.cast::<c_void>());
                        libc::free((*st).fresh_list.cast::<c_void>());
                    }
                    if !(*st).prefetch_lists.is_null() {
                        let slice = ptr::slice_from_raw_parts_mut(
                            (*st).prefetch_lists,
                            (*st).layers as usize,
                        );
                        drop(Box::from_raw(slice));
                    }
                    libc::pthread_cond_destroy(&raw mut (*st).qcond);
                    libc::pthread_mutex_destroy(&raw mut (*st).qlock);
                    libc::free((*st).where_map.cast::<c_void>());
                    libc::free((*st).generation.cast::<c_void>());
                    libc::free((*st).ready_generation.cast::<c_void>());
                    libc::free((*st).layer_holds.cast::<c_void>());
                    libc::free((*st).ready_unmaps.cast::<c_void>());
                    libc::free((*st).escore.cast::<c_void>());
                    libc::free((*st).dscore.cast::<c_void>());
                    libc::free((*st).nscore.cast::<c_void>());
                    libc::free((*st).layer_bytes.cast::<c_void>());
                    libc::free(st.cast::<c_void>());
                }
            }
            for entry in &STORES_TABLE {
                entry.store(ptr::null_mut(), Ordering::Release);
            }
            NSTORES.store(0, Ordering::Release);
            CACHE_MEMORY.store(ptr::null_mut(), Ordering::Release);
            RESERVE.store(0, Ordering::Relaxed);
            *CACHE_SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) =
                EXPERT_STORE_DEFAULT_SETTINGS;
            LAST_RELEASE.lock().unwrap_or_else(|e| e.into_inner()).at = LONG_AGO;
            if !self.owned_memory.is_null() {
                // SAFETY: Every slot referencing `owned_memory` was already removed above.
                unsafe { memory_free(self.owned_memory) };
            }
            if self.zero_fd >= 0 {
                // SAFETY: Valid descriptor opened in `TestHarness::new`.
                unsafe { libc::close(self.zero_fd) };
            }
            sys::clear_deferred();
            sys::HOOKS.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }

    /// Owned span backing arrays for creating clean test layouts.
    struct OwnedLayout {
        /// Flattened `[layers][experts][parts]` span table.
        span: Vec<FileSpan>,
        /// Per-layer span counts.
        spans: Vec<c_int>,
        /// Layout header pointing into `span` and `spans`.
        layout: ExpertLayout,
    }

    impl OwnedLayout {
        /// Builds a layout where layer `l` has one span of `layer_lens[l]` bytes per expert.
        fn single_span(
            fd: c_int,
            scored_layers: c_int,
            experts: c_int,
            chosen: c_int,
            stage_experts: c_int,
            layer_lens: &[u64],
        ) -> Box<Self> {
            let layers = layer_lens.len() as c_int;
            let mut span = Vec::with_capacity((layers * experts) as usize);
            for &len in layer_lens {
                for _ in 0..experts {
                    span.push(FileSpan { fd, off: 0, len });
                }
            }
            let spans = vec![1 as c_int; layer_lens.len()];
            let mut boxed = Box::new(Self {
                span,
                spans,
                layout: ExpertLayout {
                    layers,
                    scored_layers,
                    experts,
                    chosen,
                    stage_experts,
                    parts: 1,
                    span: ptr::null(),
                    spans: ptr::null(),
                    extra: 0,
                    transform: None,
                    context: ptr::null_mut(),
                },
            });
            boxed.layout.span = boxed.span.as_ptr();
            boxed.layout.spans = boxed.spans.as_ptr();
            boxed
        }
    }

    /// Synthetic platform memory policy context exposing a mutable guard-pool size.
    struct GuardCtx {
        /// Bytes currently occupied in the mock guard pool.
        occupied: Cell<u64>,
    }

    /// Reads synthetic `PlatformMemoryState` with `available == free` and `occupied`.
    extern "C" fn guard_read(ctx: *mut c_void) -> PlatformMemoryState {
        // SAFETY: `ctx` points to a live `GuardCtx`.
        let occ = unsafe { (*ctx.cast::<GuardCtx>()).occupied.get() };
        let c = mock_counters();
        PlatformMemoryState {
            total: c.total,
            free: c.free,
            file_cache: c.file,
            file_cache_kept: c.file,
            available: c.free,
            occupied: occ,
            compressor: 0,
            process_compressed: mock_compressed(false),
            swapouts: 0,
            compressions: c.compressions,
            pressure: mock_pressure(),
        }
    }

    /// Returns mock guard-pool occupancy.
    extern "C" fn guard_occupied(ctx: *mut c_void) -> u64 {
        // SAFETY: `ctx` points to a live `GuardCtx`.
        unsafe { (*ctx.cast::<GuardCtx>()).occupied.get() }
    }

    /// Releases up to `bytes` from the mock guard pool.
    extern "C" fn guard_release(ctx: *mut c_void, bytes: u64) -> u64 {
        // SAFETY: `ctx` points to a live `GuardCtx`.
        let g = unsafe { &*ctx.cast::<GuardCtx>() };
        let cur = g.occupied.get();
        let drop_bytes = bytes.min(cur);
        g.occupied.set(cur - drop_bytes);
        drop_bytes
    }

    /// Operations table for the mock guard pool policy.
    static GUARD_OPS: PlatformMemoryOps = PlatformMemoryOps {
        read: Some(guard_read),
        set_occupied: None,
        release_occupied: Some(guard_release),
        occupied_bytes: Some(guard_occupied),
        raise_file_cache_floor: None,
        destroy: None,
    };

    /// Returns whether two doubles match within `1e-12` relative tolerance.
    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * b.abs().max(1e-300)
    }

    /// A single decode can overlap only the tail of demand work. Prompt reads still wait.
    #[test]
    fn decode_overlap_keeps_demand_priority() {
        let busy = MAX_SLOT_PIECES as c_int;
        assert!(!read_ahead_ready(busy, true, busy, 0));
        assert!(read_ahead_ready(busy, true, busy - 1, 0));
        assert!(!read_ahead_ready(busy, false, busy - 1, 0));
        assert!(!read_ahead_ready(0, true, busy - 1, 0));
        assert!(read_ahead_ready(0, false, busy, 1));
        assert!(read_ahead_ready(0, false, 0, 0));
    }

    /// A prompt can keep more small experts without reducing the worst-case reservation.
    #[test]
    fn prompt_slots_follow_the_layer_size() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 1, 0, &[IO_PIECE, 2 * IO_PIECE]);
        // SAFETY: This test owns both layers and the store. No readers are running.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            use_layer_sized_prefill(st);
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 2);
            expert_store_set_prompt_layer(st, 0);
            for e in 0..3 {
                take(st, ScoredLayer(0), e, false);
            }
            assert_eq!(expert_store_bytes(st), 3 * io_region(IO_PIECE));
            assert_eq!((*st).slot_size, io_region(2 * IO_PIECE));
            expert_store_set_prompt_layer(st, 1);
            let i = take(st, ScoredLayer(1), 0, false);
            assert_eq!(
                (*(*st).slots.add(i as usize)).b.size as u64,
                (*st).slot_size
            );
        }
        drop(h);
    }

    /// Another pass can need the same layer, so shared scores keep their original priority.
    #[test]
    fn shared_layer_keeps_its_priority() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: The test owns the store and holds its selection while scoring.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            enable_streamed_decode(st, 1.0);
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            advance_score_clock(st);
            let ids = [0];
            expert_store_hold(st, 0, ids.as_ptr(), 1);
            expert_store_wait_for_reads(st, 0, ids.as_ptr(), 1);
            let slot = where_get(st, 0, 0);
            let score = *(*st).score.add(slot as usize);
            expert_store_set_other_passes(st, 1);
            let stats = ExpertStoreCounts {
                hits: 1,
                misses: 1,
                ..Default::default()
            };
            score_completed_layer(st, 0, &[1, 0, 0, 0], &stats);
            assert_eq!(*(*st).score.add(slot as usize), score);
            expert_store_set_other_passes(st, 0);
            expert_store_release(st, 0, ids.as_ptr(), 1);
        }
    }

    /// Completed layers lose priority for one pass. Held experts stay protected.
    #[test]
    fn rank_credit_survives_the_completed_layer_discount() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 2, 0, &[64; 4]);
        // SAFETY: The harness owns the store. Both selections stay held while scoring.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            enable_streamed_decode(st, 1.0);
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            advance_score_clock(st);
            let ids = [0, 1];
            expert_store_hold(st, 0, ids.as_ptr(), 2);
            expert_store_wait_for_reads(st, 0, ids.as_ptr(), 2);
            let a = where_get(st, 0, 0);
            let b = where_get(st, 0, 1);
            let value = expert_priority(st, 0);
            favor_predicted(st, 0, 0, 0.75);
            let protected = *(*st).score.add(a as usize);
            assert!(protected > value);
            favor_predicted(st, 0, 0, 0.25);
            assert_eq!(*(*st).score.add(a as usize), protected);
            assert_eq!(expert_priority(st, 0), value);
            let stats = ExpertStoreCounts {
                hits: 2,
                misses: 1,
                prefetch_hits: 1,
                ..Default::default()
            };
            score_completed_layer(st, 0, &[2, 1, 0, 0], &stats);
            assert!(expert_priority(st, 0) > expert_priority(st, 1));
            assert!(approx_eq(
                expert_priority(st, 0) + expert_priority(st, 1),
                2.0 * value
            ));
            assert!(approx_eq(
                *(*st).score.add(a as usize),
                expert_priority(st, 0) / 2.0
            ));
            assert_eq!(victim(st), -1);
            expert_store_release(st, 0, ids.as_ptr(), 2);
            advance_score_clock(st);
            assert_eq!(*(*st).score.add(a as usize), expert_priority(st, 0));
            assert_eq!(victim(st), b);
        }
    }

    /// A recent selection beats older repeated selections until its shorter credit fades.
    #[test]
    fn decode_history_tracks_recent_selections() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: The harness owns the store, slots and backing file.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            enable_streamed_decode(st, 1.0);
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            expert_store_set_prompt_layer(st, 0);
            let frequent = take(st, ScoredLayer(0), 0, false);
            let recent = take(st, ScoredLayer(0), 1, false);
            mark_used(st, 0, 0, frequent);
            mark_used(st, 0, 1, recent);
            assert_eq!(*(*st).nscore.add(0), 0.0);
            expert_store_set_prompt_layer(st, -1);
            advance_score_clock(st);
            for _ in 0..3 {
                mark_used(st, 0, 0, frequent);
                advance_score_clock(st);
            }
            for _ in 0..HALF_LIFE as usize {
                advance_score_clock(st);
            }
            mark_used(st, 0, 1, recent);
            advance_score_clock(st);
            assert_eq!(victim(st), frequent);
            for _ in 0..HALF_LIFE as usize {
                advance_score_clock(st);
            }
            assert_eq!(victim(st), recent);
        }
    }

    /// A stronger short history protects a recent route without changing prompt scoring.
    #[test]
    fn recent_weight_only_changes_short_history() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: Both mock stores use the same valid layout on the test thread.
        unsafe {
            let mut observe = |weight| {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                enable_streamed_decode(st, weight);
                expert_store_set_pass_rows(st, 1);
                expert_store_start(st, 0, 4);
                expert_store_set_prompt_layer(st, 0);
                let old = take(st, ScoredLayer(0), 0, false);
                let new = take(st, ScoredLayer(0), 1, false);
                for _ in 0..8 {
                    mark_used(st, 0, 0, old);
                }
                let prompt = expert_priority(st, 0);
                expert_store_set_prompt_layer(st, -1);
                mark_used(st, 0, 1, new);
                expert_store_credit_near_misses(st, 0, &2, 1);
                advance_score_clock(st);
                (prompt, victim(st) == old, expert_priority(st, 2))
            };
            let original = observe(1.0);
            let recent = observe(3.0);
            assert_eq!(recent.0, original.0);
            assert!(!original.1 && recent.1);
            assert!(approx_eq(recent.2, 3.0 * original.2));
        }
    }

    /// Work already claimed by a reader counts only partially until it completes.
    #[test]
    fn forecast_progress_is_measured_before_claiming_demand() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 3, 4, 1, 0, &[IO_PIECE * 2; 3]);
        // SAFETY: The mock does not spawn readers. Both claims belong to the test.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            enable_streamed_decode(st, 1.0);
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 3);
            let ids = [2];
            expert_store_read_ahead(st, 0, ids.as_ptr(), 1, 1);
            let slot = (*st).slots.add(where_get(st, 0, 2) as usize);
            assert_eq!((*slot).npiece, 2);
            (*slot).taken[0].store(1, Ordering::SeqCst);
            (*slot).taken[1].store(1, Ordering::SeqCst);
            piece_finished(st, slot, true);
            assert_eq!(expert_store_hold(st, 0, ids.as_ptr(), 1), 1);
            assert_eq!(transfer_benefit(st), 0.8);
            assert_eq!(pending_work(st, 0, &ids), 0.5);
            piece_finished(st, slot, true);
            expert_store_wait_for_reads(st, 0, ids.as_ptr(), 1);
            assert_eq!(pending_work(st, 0, &ids), 0.0);
            expert_store_release(st, 0, ids.as_ptr(), 1);
        }
    }

    /// A retired slot cannot expose a partial buffer or be reused while a reader owns it.
    #[test]
    fn retire_unselected_waits_for_the_claimed_piece() {
        let mut h = TestHarness::new(false);
        let lens = [IO_PIECE * 2; 3];
        let layout = OwnedLayout::single_span(h.zero_fd, 3, 4, 1, 0, &lens);
        // SAFETY: The test owns the store. No real reader runs in this harness.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 3);
            let predictions = [1, 2];
            expert_store_read_ahead(st, 1, predictions.as_ptr(), 2, 4);
            let i = where_get(st, 1, 1);
            let other = where_get(st, 1, 2);
            let s = (*st).slots.add(i as usize);
            assert!((*s).npiece > 1);
            // A background reader owns the first piece and has not returned it.
            (*s).taken[0].store(1, Ordering::SeqCst);
            let keep = [2];
            assert_eq!(discard_unstarted(st, 1, keep.as_ptr(), 1), 0);
            expert_store_set_other_passes(st, 1);
            retire_unselected(st, 1, &keep);
            assert_eq!(where_get(st, 1, 1), i);
            expert_store_set_other_passes(st, 0);
            retire_unselected(st, 1, &keep);
            assert_eq!(where_get(st, 1, 1), -1);
            assert_eq!(where_get(st, 1, 2), other);
            assert_eq!((*s).unfinished.load(Ordering::Relaxed), 1);
            assert!(slot_reading(st, i));
            assert_ne!(victim(st), i);
            assert_eq!(
                (*st).qtail - (*st).qhead,
                (*(*st).slots.add(other as usize)).npiece as u32
            );
            piece_finished(st, s, true);
            assert_eq!(victim(st), i);
            assert_eq!(expert_store_counts(st).cancelled, 1);
            assert_eq!((*st).prefetching.load(Ordering::Relaxed), 1);
            release(st, i);
            assert_eq!(discard_unstarted(st, 1, ptr::null(), 0), 1);
        }
    }

    /// Prompt frequency breaks eviction ties without inflating the number of hits.
    #[test]
    fn repeated_prompt_routes_survive_prompt_and_decode_eviction() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: The mock store and layout live through all simulated selections.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            expert_store_set_prompt_layer(st, 0);
            let hot = take(st, ScoredLayer(0), 0, false);
            let cold = take(st, ScoredLayer(0), 1, false);
            mark_used(st, 0, 0, hot);
            mark_used(st, 0, 1, cold);
            credit_prompt_routes(st, 0, &[7, 1, 0, 0], 8);
            // Extra prompt uses count once at most in the decode score.
            assert!(expert_priority(st, 0) > expert_priority(st, 1));
            assert!(expert_priority(st, 0) < 2.0);
            assert!(*(*st).dscore > 1.0);
            expert_store_set_prompt_layer(st, 1);
            assert_eq!(victim(st), cold);
            expert_store_set_prompt_layer(st, -1);
            advance_score_clock(st);
            assert_eq!(victim(st), cold);
            assert_eq!(expert_store_counts(st).hits, 0);
            assert_eq!(expert_store_counts(st).decode_uses, 0);
        }
    }

    #[test]
    fn rescale_constant_matches_two_to_500_and_startup_parts_stay_distinct() {
        assert_eq!(SCORE_RESCALE_LIMIT, 2.0_f64.powi(500));
        let free = 26u64 << 30;
        let reclaimable = 10u64 << 30;
        let guard = 28u64 << 30;
        let avail = free + reclaimable + guard;
        let parts = startup_memory_parts(avail, free, guard);
        assert_eq!(parts.free().get(), free);
        assert_eq!(parts.reclaimable_file().get(), reclaimable);
        assert_eq!(parts.guard_pool().get(), guard);
        assert_eq!(parts.total(), avail);
        // Never conflate guard pool with reclaimable file cache when external equals free.
        let no_file = startup_memory_parts(free + guard, free, guard);
        assert_eq!(no_file.reclaimable_file().get(), 0);
        assert_eq!(no_file.guard_pool().get(), guard);
    }

    #[test]
    fn sizing_and_guard_pool_footprint_subtraction() {
        let mut h = TestHarness::new(false);
        let mem = h.attach_memory(MemorySettings {
            reserve_gib: 4.0,
            ..EXPERT_STORE_DEFAULT_SETTINGS
        });
        let guard_ctx = GuardCtx {
            occupied: Cell::new(0),
        };
        let mut policy = PlatformMemory {
            ops: &raw const GUARD_OPS,
            context: (&raw const guard_ctx).cast_mut().cast::<c_void>(),
        };
        // SAFETY: `mem` and `policy` live for this entire test.
        unsafe { memory_set_policy(mem, &raw mut policy) };

        let lens = vec![4u64 << 20; 40];
        let layout = OwnedLayout::single_span(h.zero_fd, 40, 256, 8, 0, &lens);

        // SAFETY: Valid layout under active `TestHarness`.
        unsafe {
            let plain = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            let min_1 = expert_store_pass_minimum_bytes(plain, 1, 40);
            let min_full = expert_store_minimum_bytes(plain, 40);
            assert!(min_1 < min_full);
            expert_store_start(plain, 0, 40);
            let plain_mcap = (*plain).mcap;
            assert!(plain_mcap > (*plain).minimum_slots);

            let occ = 96u64 << 30;
            guard_ctx.occupied.set(occ);
            MOCK_ENV.lock().unwrap().footprint = (8 << 30) + occ;
            let guarded =
                h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_start(guarded, 0, 40);
            assert_eq!((*guarded).mcap, plain_mcap);

            // Detach stack policy before `TestHarness::drop`.
            memory_set_policy(mem, ptr::null_mut());
        }
    }

    #[test]
    fn typestate_cell_starts_once_and_layer_hold_releases_on_drop() {
        let mut h = TestHarness::new(false);
        let lens = [64u64, 64u64];
        let layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 2, 0, &lens);

        // SAFETY: Valid layout kept alive for this test.
        let mut cell =
            unsafe { ExpertStoreHandle::new_cell(ptr::null_mut(), &raw const layout.layout) };
        let raw_ptr = cell
            .ensure_started(StoreBudget::Auto, LayerCount::new(2))
            .inner()
            .as_ptr();
        h.track_store(raw_ptr);
        assert!(cell.is_running());

        // Second `ensure_started` preserves the running store without invoking `expert_store_start`.
        let running = cell.ensure_started(StoreBudget::Auto, LayerCount::new(2));
        assert_eq!(running.inner().as_ptr(), raw_ptr);

        // Already-started pointer cannot be wrapped as `UnstartedExpertStore`.
        // SAFETY: `raw_ptr` is a live started store.
        assert!(unsafe { ExpertStoreHandle::from_unstarted_raw(raw_ptr) }.is_none());

        assert_eq!(running.preload_if_fits(), ResidencyMode::AllResident);
        assert_eq!(running.inner().slot_count(), 8);
        assert_eq!(running.inner().mapped_count(), 8);
        assert!(running.inner().layer_is_reachable(0).is_some());

        // Acquire active-request and nested layer holds; confirm drop restores layer hold count.
        {
            let _req = running.begin_request();
            let hold_a = running.hold_layer(0);
            assert_eq!(hold_a.layer(), 0);
            let _hold_b = running.hold_layer(0);
            // SAFETY: Reads `layer_holds[0]` on live store.
            assert_eq!(unsafe { *(*raw_ptr).layer_holds }, 2);
            drop(hold_a);
            // SAFETY: Reads `layer_holds[0]` on live store.
            assert_eq!(unsafe { *(*raw_ptr).layer_holds }, 1);
        }
        // SAFETY: Reads `layer_holds[0]` and `cache_busy` after guards dropped.
        unsafe {
            assert_eq!(*(*raw_ptr).layer_holds, 0);
            assert_eq!((*raw_ptr).cache_busy, 0);
        }
    }

    #[test]
    fn preload_if_fits_stops_on_pressure_swapouts_compression_and_growth_margin() {
        let mut h = TestHarness::new(false);
        let lens = [64u64, 64u64];

        // 1. OS Warning pressure must refuse preloading before allocating any slot.
        {
            let layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 2, 0, &lens);
            // SAFETY: Valid layout kept alive inside this block.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                expert_store_start(st, 0, 2);
                MOCK_ENV.lock().unwrap().pressure = SystemMemoryPressure::Warning;
                assert_eq!(
                    expert_store_preload_if_fits(st),
                    0,
                    "preload must stop under OS Warning pressure"
                );
                assert_eq!((*st).nslots, 0, "Warning pressure must load zero slots");
            }
        }

        // 2. Available RAM above reserve (10 GiB) but inside reserve + growth margin (14 GiB) refuses preload.
        {
            *MOCK_ENV.lock().unwrap() = MockEnv::spacious();
            let layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 2, 0, &lens);
            // SAFETY: Valid layout kept alive inside this block.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                expert_store_start(st, 0, 2);
                {
                    let mut env = MOCK_ENV.lock().unwrap();
                    env.free = 12 << 30;
                    env.file = 0;
                }
                assert_eq!(
                    expert_store_preload_if_fits(st),
                    0,
                    "preload must respect reserve + expert_cache_growth_margin_gib"
                );
                assert_eq!((*st).nslots, 0);
            }
        }

        // 3. GPU working-set room inside gpu_memory_limit_margin_gib (2 GiB) must refuse preloading.
        {
            *MOCK_ENV.lock().unwrap() = MockEnv::spacious();
            let layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 2, 0, &lens);
            // SAFETY: Valid layout kept alive inside this block.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                expert_store_start(st, 0, 2);
                {
                    let mut env = MOCK_ENV.lock().unwrap();
                    env.working_set = 64 << 30;
                    env.gpu_driver = 63 << 30;
                }
                assert_eq!(
                    expert_store_preload_if_fits(st),
                    0,
                    "preload must respect gpu_memory_limit_margin_gib"
                );
                assert_eq!((*st).nslots, 0);
            }
        }

        // 4. Mid-preload swapout growth stops before layer 1 and commits layer 0 progressively.
        {
            unsafe extern "C" fn bump_swapouts(
                _ctx: *mut c_void,
                layer: c_int,
                expert: c_int,
                _dst: *mut u8,
                _at: *const u32,
                _bytes: u64,
            ) {
                if layer == 0 && expert == 0 {
                    MOCK_ENV.lock().unwrap().swapouts += 64;
                }
            }
            *MOCK_ENV.lock().unwrap() = MockEnv::spacious();
            let mut layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 2, 0, &lens);
            layout.layout.transform = Some(bump_swapouts);
            // SAFETY: Valid layout kept alive inside this block.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                expert_store_start(st, 0, 2);
                assert_eq!(
                    expert_store_preload_if_fits(st),
                    0,
                    "mid-preload swapouts must abort before loading all layers"
                );
                assert_eq!((*st).nslots, 4, "must stop after layer 0 batch");
                assert!(
                    MOCK_ENV.lock().unwrap().residency_commits >= 1,
                    "layer 0 residency must be committed progressively"
                );
            }
        }

        // 5. Mid-preload process compression growth (>= 16 MiB) stops before layer 1.
        {
            unsafe extern "C" fn bump_compressed(
                _ctx: *mut c_void,
                layer: c_int,
                expert: c_int,
                _dst: *mut u8,
                _at: *const u32,
                _bytes: u64,
            ) {
                if layer == 0 && expert == 0 {
                    MOCK_ENV.lock().unwrap().compressed += 32 << 20;
                }
            }
            *MOCK_ENV.lock().unwrap() = MockEnv::spacious();
            let mut layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 2, 0, &lens);
            layout.layout.transform = Some(bump_compressed);
            // SAFETY: Valid layout kept alive inside this block.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                expert_store_start(st, 0, 2);
                assert_eq!(
                    expert_store_preload_if_fits(st),
                    0,
                    "mid-preload compression spike must abort before loading all layers"
                );
                assert_eq!((*st).nslots, 4, "must stop after layer 0 batch");
            }
        }
    }

    /// GPU use can reach the slow range before the driver reports a working-set overrun.
    #[test]
    fn gpu_headroom_unmaps_without_eviction_and_recovers() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: The harness owns all slots and serves completed reads from the mock layout.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            assert_eq!(expert_store_preload_if_fits(st), 1);
            let bytes = expert_store_bytes(st);
            let reads = expert_store_counts(st).bytes;
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.working_set = 215 << 29;
                env.gpu_driver = 102 << 30;
                env.now += 10.0;
            }
            expert_store_age_and_resize(st);
            assert_eq!(
                expert_store_mapped_count(st),
                2,
                "keep only the two layers needed for one row"
            );
            assert_eq!(expert_store_bytes(st), bytes);
            assert_eq!(expert_store_slot_count(st), 16);
            for l in 0..4 {
                for e in 0..4 {
                    assert_eq!(expert_store_is_ready(st, l, e), 1);
                }
            }
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.gpu_driver = 1 << 30;
                env.now += 10.0;
            }
            for _ in 0..CALM_GROWTH_TICKS {
                expert_store_age_and_resize(st);
            }
            assert_eq!(expert_store_preload_if_fits(st), 1);
            assert_eq!(expert_store_mapped_count(st), 16);
            assert_eq!(expert_store_counts(st).bytes, reads);
        }
    }

    /// A warm cache must keep its smaller mapping while other GPU clients need memory.
    #[test]
    fn gpu_headroom_limits_warm_preload() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: The mock layout remains live throughout all resident and streaming calls.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            assert_eq!(expert_store_preload_if_fits(st), 1);
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.gpu_driver = env.working_set + (1 << 30);
                env.now += 10.0;
            }
            expert_store_age_and_resize(st);
            assert_eq!(expert_store_mapped_count(st), 2);
            assert_eq!(expert_store_preload_if_fits(st), 0);
            assert_eq!(expert_store_mapped_count(st), 2);
            assert_eq!(expert_store_slot_count(st), 16);
        }
    }

    /// An idle store has no new demand against which to grow its initial mapping allowance.
    #[test]
    fn gpu_headroom_survives_idle_ticks_before_slots_fill() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 40, 384, 6, 0, &[17 << 20; 40]);
        {
            let mut env = MOCK_ENV.lock().unwrap();
            env.working_set = 215 << 29;
            env.gpu_driver = 3 << 29;
            env.footprint = 12 << 30;
            env.free = 108 << 30;
            env.file = 0;
        }
        // SAFETY: Only slot metadata is allocated. The harness supplies the device counters.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_start(st, 92 << 30, 40);
            let limit = (*st).mcap;
            assert!(limit < expert_store_slot_limit(st));
            for _ in 0..CALM_GROWTH_TICKS * 2 {
                expert_store_resize_when_idle(st);
            }
            assert_eq!((*st).mcap, limit);
        }
    }

    /// A smaller GPU recommendation must not take space from the host cache.
    #[test]
    fn gpu_headroom_keeps_the_ram_budget_independent() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 16, 256, 4, 0, &[8 << 20; 16]);
        // SAFETY: The harness supplies GPU counters. Startup only reserves metadata for these slots.
        unsafe {
            for target in [16 << 30, 0] {
                MOCK_ENV.lock().unwrap().working_set = target;
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                let budget = 24 << 30;
                expert_store_start(st, budget, 16);
                let ram = (budget / (*st).slot_size) as c_int;
                assert_eq!(expert_store_slot_limit(st), ram);
                if target == 0 {
                    assert_eq!((*st).mcap, ram);
                } else {
                    assert!((*st).mcap < ram);
                }
            }
        }
    }

    /// A successful preload must map experts left in RAM by a previous streaming pass.
    #[test]
    fn gpu_headroom_all_resident_includes_warm_and_new_slots() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: Expert zero and the four-layer layout are valid throughout this test.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_start(st, 0, 4);
            expert_store_read_and_wait(st, 0, &0, 1);
            assert_eq!(expert_store_is_ready(st, 0, 0), 1);
            assert_eq!(expert_store_mapped_count(st), 0);
            assert_eq!(expert_store_preload_if_fits(st), 1);
            assert_eq!(expert_store_mapped_count(st), 16);
        }
    }

    /// Streaming may already have mapped all experts without committing the last mappings.
    #[test]
    fn gpu_headroom_preload_commits_fresh_buffers() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 2, 2, 1, 0, &[64; 2]);
        // SAFETY: The layout and offset storage cover every requested layer and expert.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_start(st, 0, 2);
            let mut at = [0u32; EXPERT_STORE_PARTS];
            for layer in 0..2 {
                expert_store_read_and_wait(st, layer, [0, 1].as_ptr(), 2);
                for e in 0..2 {
                    let mut fresh = 0;
                    assert!(
                        !expert_store_get_buffer(st, layer, e, at.as_mut_ptr(), &raw mut fresh)
                            .is_null()
                    );
                    assert_eq!(fresh, 1);
                }
            }
            assert_eq!(expert_store_preload_if_fits(st), 1);
            let mut generation = 0;
            assert_eq!(
                expert_store_layer_is_reachable(st, 0, &raw mut generation),
                1
            );
        }
    }

    /// Device-relative mapping space preserves the pass floor and the user-selected RAM ceiling.
    #[test]
    fn gpu_headroom_scales_across_working_sets() {
        for gib in [8u64, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512] {
            let mut h = TestHarness::new(false);
            let ram = gib << 30;
            let gpu = ram * 3 / 4;
            let driver = ram / 32;
            let footprint = ram / 8;
            let budget = ram * 5 / 8;
            let layout = OwnedLayout::single_span(h.zero_fd, 48, 384, 6, 0, &[ram / 24576; 48]);
            expert_store_set_reserve(2.0);
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.working_set = gpu;
                env.gpu_driver = driver;
                env.footprint = footprint;
                env.free = ram - footprint;
                env.file = 0;
            }
            // SAFETY: Only slot metadata uses real memory. All capacities are synthetic.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                expert_store_start(st, budget, 48);
                let size = (*st).slot_size;
                assert_eq!(expert_store_slot_limit(st), (budget / size) as c_int);
                assert!((*st).mcap >= (*st).minimum_slots);
                let planned = (*st).mcap as u64 * size + driver + footprint;
                assert!(
                    planned <= gpu - gpu / 8 && planned + size > gpu - gpu / 8,
                    "{gib} GiB"
                );
            }
        }
    }

    /// A GPU trim keeps held experts and a RAM shortage yields unheld slots before growing back.
    #[test]
    fn gpu_headroom_protects_holds_and_yields_under_ram_pressure() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &[64; 4]);
        // SAFETY: The harness owns the store. Layer zero stays held until explicitly released.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            assert_eq!(expert_store_preload_if_fits(st), 1);
            expert_store_hold_layer(st, 0);
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.gpu_driver = env.working_set;
                env.now += 10.0;
            }
            expert_store_age_and_resize(st);
            let mut generation = 0;
            assert_eq!(
                expert_store_layer_is_reachable(st, 0, &raw mut generation),
                1
            );
            assert_eq!(expert_store_mapped_count(st), 4);
            assert_eq!(expert_store_slot_count(st), 16);
            expert_store_release_layer(st, 0);
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.gpu_driver = 0;
                env.pressure = SystemMemoryPressure::Warning;
                env.now += 10.0;
            }
            for _ in 0..CALM_GROWTH_TICKS {
                expert_store_resize_when_idle(st);
            }
            assert_eq!(expert_store_mapped_count(st), 2);
            assert_eq!((*st).mcap, 2);
            assert!(expert_store_slot_count(st) < 16);
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.pressure = SystemMemoryPressure::Critical;
                env.free = 0;
                env.now += 10.0;
            }
            expert_store_resize_when_idle(st);
            assert_eq!(expert_store_slot_count(st), 2);
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.pressure = SystemMemoryPressure::Normal;
                env.free = 48 << 30;
                env.now += 10.0;
            }
            for _ in 0..CALM_GROWTH_TICKS {
                expert_store_resize_when_idle(st);
            }
            assert_eq!(expert_store_slot_limit(st), 16);
        }
    }

    /// An unchanged free-page reading must not cause repeated releases. A larger deficit
    /// must get a response even before the OS has accounted for a previous release.
    #[test]
    fn reserve_responds_to_further_loss_during_release_delay() {
        let mut h = TestHarness::new(false);
        expert_store_set_reserve(2.0);
        let layout = OwnedLayout::single_span(h.zero_fd, 8, 8, 1, 0, &[64; 8]);
        // SAFETY: The harness owns all slots and controls the clock and page counters.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 8);
            assert_eq!(expert_store_preload_if_fits(st), 1);
            let slot = (*st).slot_size;
            MOCK_ENV.lock().unwrap().free = (2 << 30) - slot;
            expert_store_age_and_resize(st);
            let after = expert_store_slot_count(st);
            assert!(after < 64 && after > 8);
            expert_store_age_and_resize(st);
            assert_eq!(expert_store_slot_count(st), after);
            MOCK_ENV.lock().unwrap().free -= 4 * slot;
            expert_store_age_and_resize(st);
            assert_eq!(expert_store_slot_count(st), after - 4);
            expert_store_age_and_resize(st);
            assert_eq!(expert_store_slot_count(st), after - 4);
        }
    }

    /// The cache gives other programs space before they exhaust the reserve.
    #[test]
    fn reserve_yields_before_crossing_the_floor() {
        let mut h = TestHarness::new(false);
        expert_store_set_reserve(2.0);
        let layout = OwnedLayout::single_span(h.zero_fd, 8, 8, 1, 0, &[64; 8]);
        // SAFETY: The store uses the test harness's mock buffers and page counters.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_start(st, 0, 8);
            assert_eq!(expert_store_preload_if_fits(st), 1);
            MOCK_ENV.lock().unwrap().free = (2 << 30) + (*st).slot_size;
            expert_store_age_and_resize(st);
            assert!(expert_store_slot_count(st) < 64);
            assert!(expert_store_slot_count(st) >= 16);
        }
    }

    #[test]
    fn eviction_generation_advances_on_release_and_unmap() {
        let mut h = TestHarness::new(false);
        let lens = [64u64; 4];
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 1, 0, &lens);
        // SAFETY: Valid layout kept alive for this test.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            assert_eq!(expert_store_eviction_generation(st), 0);
            assert_eq!(expert_store_preload_if_fits(st), 1);
            let after_preload = expert_store_eviction_generation(st);
            assert_eq!(after_preload, 0);

            // Shrink mcap via GPU residency pressure and confirm unmapping bumps generation.
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.working_set = 4 << 30;
                env.gpu_driver = 8 << 30;
                env.now += 10.0;
            }
            expert_store_age_and_resize(st);
            let after_unmap = expert_store_eviction_generation(st);
            assert!(
                after_unmap > after_preload,
                "unmapping slots during resize must advance eviction_generation"
            );

            // Trigger OS Critical pressure and confirm slot release bumps generation again.
            {
                let mut env = MOCK_ENV.lock().unwrap();
                env.pressure = SystemMemoryPressure::Critical;
                env.now += 10.0;
            }
            expert_store_age_and_resize(st);
            assert!(
                expert_store_eviction_generation(st) > after_unmap,
                "releasing slots under pressure must advance eviction_generation"
            );
        }
    }

    #[test]
    fn duplicate_start_terminates_process() {
        const ENV_KEY: &str = "EREMITE_TEST_DUP_EXPERT_START";
        if std::env::var_os(ENV_KEY).is_some() {
            let mut h = TestHarness::new(false);
            let lens = [64u64; 2];
            let layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 1, 0, &lens);
            // SAFETY: Intentionally calls `expert_store_start` twice inside isolated child.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                expert_store_start(st, 0, 2);
                expert_store_start(st, 0, 2);
            }
            return;
        }
        let mod_tail = module_path!().split_once("::").map_or("", |(_, rest)| rest);
        let test_name = format!("{mod_tail}::duplicate_start_terminates_process");
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args(["--exact", &test_name])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn child test");
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("expert_store_start called twice on an active store"),
            "unexpected stderr: {stderr}"
        );
    }

    /// Only a lone sequential pass can reuse one layer's worth of slots.
    #[test]
    fn sequential_layers_reuse_slots_and_protect_concurrent_passes() {
        let mut h = TestHarness::new(false);
        let all = [0, 1, 2, 3];
        let n = all.len() as c_int;
        let layout = OwnedLayout::single_span(h.zero_fd, 2, n, 1, 0, &[IO_SECTOR_BYTES; 2]);
        // SAFETY: The harness owns the store. It completes reads synchronously
        // and releases each layer before taking the next one.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            let two_layers = expert_store_pass_minimum_bytes(st, n, 2);
            let small = expert_store_pass_minimum_bytes(st, 1, 2);
            use_sequential_layers(st);
            assert_eq!(expert_store_pass_minimum_bytes(st, 1, 2), small);
            expert_store_set_other_passes(st, 1);
            assert_eq!(expert_store_pass_minimum_bytes(st, n, 2), two_layers);
            expert_store_set_other_passes(st, 0);
            expert_store_set_pass_rows(st, n);
            assert_eq!(expert_store_minimum_bytes(st, 2), two_layers / 2);
            expert_store_start(st, 0, 2);
            (*st).cap = n;
            for layer in 0..2 {
                expert_store_hold(st, layer, all.as_ptr(), n);
                expert_store_wait_for_reads(st, layer, all.as_ptr(), n);
                if layer == 0 {
                    expert_store_read_ahead(st, 1, all.as_ptr(), n, n);
                }
                for e in all {
                    assert_eq!(expert_store_has_slot(st, layer, e), 1);
                }
                assert_eq!(expert_store_slot_count(st), n);
                expert_store_release(st, layer, all.as_ptr(), n);
            }
        }
    }

    #[test]
    fn layer_and_expert_holds_block_eviction_and_resize() {
        let mut h = TestHarness::new(false);
        let lens = [16_384u64; 4];
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 4, 2, 0, &lens);
        // SAFETY: Valid started store under active `TestHarness`.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            let all = [0, 1, 2, 3];
            expert_store_read_and_wait(st, 0, all.as_ptr(), 4);
            assert_eq!(expert_store_slot_count(st), 4);
            for (idx, &e) in all.iter().enumerate() {
                let slot = where_get(st, 0, e);
                *(*st).score.add(slot as usize) = (idx + 1) as f64;
            }
            let first_two = [0, 1];
            assert_eq!(expert_store_hold(st, 0, first_two.as_ptr(), 2), 0);
            (*st).serving = 3;
            assert_eq!(victim(st), where_get(st, 0, 2));

            // Additive layer holds exclude every expert in layer 0.
            expert_store_hold_layer(st, 0);
            expert_store_hold_layer(st, 0);
            assert_eq!(victim(st), -1);
            expert_store_release_layer(st, 0);
            assert_eq!(victim(st), -1);
            expert_store_release_layer(st, 0);
            assert_eq!(victim(st), where_get(st, 0, 2));

            // Resizing to 2 slots retains the held experts and releases the unheld ones.
            (*st).cap = 2;
            expert_store_resize_in_prompt(st, 2);
            assert_eq!(expert_store_slot_count(st), 2);
            assert_eq!(expert_store_has_slot(st, 0, 0), 1);
            assert_eq!(expert_store_has_slot(st, 0, 1), 1);
            assert_eq!(expert_store_has_slot(st, 0, 2), 0);
            assert_eq!(expert_store_has_slot(st, 0, 3), 0);
            expert_store_release(st, 0, first_two.as_ptr(), 2);
            assert_eq!((*st).held_references, 0);
        }
    }

    #[test]
    fn admission_priority_keeps_decode_ahead_of_prompt_and_wraps_cleanly() {
        let mut h = TestHarness::new(true);
        let lens = vec![16_384u64; 24];
        let layout = OwnedLayout::single_span(h.zero_fd, 24, 32, 2, 0, &lens);
        // SAFETY: Valid started store with deferred demand execution and no background readers.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 24);
            expert_store_set_other_passes(st, 1);
            // Place ring cursors across the 32-bit wrap boundary.
            (*st).qhead = u32::MAX - 3;
            (*st).qtail = (*st).qhead;

            let prompt_ids: Vec<c_int> = (0..12).collect();
            let decode_ids: Vec<c_int> = (0..9).collect();

            // Prompt pass fills its bulk queue on layer 3.
            expert_store_set_prompt_layer(st, 2);
            expert_store_read_ahead(st, 3, prompt_ids.as_ptr(), 12, 12);
            assert_eq!((*st).prefetching.load(Ordering::Relaxed), 12);
            assert_eq!((*st).decode_prefetching.load(Ordering::Relaxed), 0);

            // Decoding pass on higher layer 20 still admits and lands ahead of prompt pieces.
            expert_store_set_prompt_layer(st, -1);
            expert_store_read_ahead(st, 20, decode_ids.as_ptr(), 4, 4);
            assert_eq!((*st).decode_prefetching.load(Ordering::Relaxed), 4);
            let queued = (*st).qtail.wrapping_sub((*st).qhead);
            assert_eq!(queued, 16);
            for k in 0..4u32 {
                let q = (*st).queue[((*st).qhead.wrapping_add(k) as usize) % QUEUE];
                let slot = (*st).slots.add((q >> PIECE_INDEX_BITS) as usize);
                assert_eq!((*slot).layer, 20);
            }

            // Decoding respects its own per-pass limit `4 * (1 + 1) = 8`.
            expert_store_read_ahead(st, 20, decode_ids.as_ptr().add(4), 5, 4);
            assert_eq!((*st).decode_prefetching.load(Ordering::Relaxed), 8);
            assert_eq!(expert_store_has_slot(st, 20, 8), 0);

            // Cancelling unstarted read-aheads keeps named entries and handles wraparound.
            let keep = [0, 1];
            expert_store_cancel_read_aheads(st, 20, keep.as_ptr(), 2);
            assert_eq!((*st).decode_prefetching.load(Ordering::Relaxed), 2);
            assert_eq!(expert_store_counts(st).cancelled, 6);
            assert_eq!(expert_store_has_slot(st, 20, 0), 1);
            assert_eq!(expert_store_has_slot(st, 20, 2), 0);

            // `reads_notify` skips an already-finished trailing expert to wait on a pending one.
            let pair = [1, 0];
            let s0 = where_get(st, 20, 0);
            let s1 = where_get(st, 20, 1);
            (*(*st).slots.add(s0 as usize)).taken[0].store(1, Ordering::SeqCst);
            piece_finished(st, (*st).slots.add(s0 as usize), true);
            let ev = threads_event_new();
            let mut rw = ReadsWait {
                st,
                layer: 20,
                experts: pair.as_ptr(),
                n: 2,
                inputs: false,
            };
            reads_notify((&raw mut rw).cast::<c_void>(), ev);
            assert_eq!(reads_ready((&raw mut rw).cast::<c_void>()), 0);
            assert_eq!(threads_event_take(ev), 0);
            (*(*st).slots.add(s1 as usize)).taken[0].store(1, Ordering::SeqCst);
            piece_finished(st, (*st).slots.add(s1 as usize), true);
            threads_event_wait(ev);
            assert_eq!(reads_ready((&raw mut rw).cast::<c_void>()), 1);
            threads_event_free(ev);
        }
    }

    #[test]
    fn scoring_sized_conversion_residency_and_guard_compression_yield() {
        let mut h = TestHarness::new(false);
        let small = 16 * IO_SECTOR_BYTES;
        let middle = 17 * IO_SECTOR_BYTES;
        let large = 24 * IO_SECTOR_BYTES;
        assert!(slot_fits(middle, small));
        assert!(!slot_fits(small, middle));
        assert!(!slot_fits(large, small));

        // Layers of 220 KiB -> 16 sectors, 236 KiB -> 17 sectors, 350 KiB -> 24 sectors.
        let lens = [220_000u64, 236_000u64, 350_000u64];
        let layout = OwnedLayout::single_span(h.zero_fd, 3, 8, 2, 0, &lens);

        let mem = h.attach_memory(MemorySettings {
            reserve_gib: 4.0,
            ..EXPERT_STORE_DEFAULT_SETTINGS
        });
        let guard_ctx = GuardCtx {
            occupied: Cell::new(20 << 30),
        };
        let mut policy = PlatformMemory {
            ops: &raw const GUARD_OPS,
            context: (&raw const guard_ctx).cast_mut().cast::<c_void>(),
        };
        let mut account = MemoryAccount::default();
        let mut backbone = MemorySlot::default();

        // SAFETY: All stack memory accounting nodes outlive `st` (or are detached before drop).
        unsafe {
            memory_set_policy(mem, &raw mut policy);
            memory_account_init(mem, &raw mut account, c"model".as_ptr(), 0);
            memory_slot_init(
                &raw mut backbone,
                &raw mut account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"backbone".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_backbone(st, &raw mut backbone);
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 3);
            assert_eq!((*st).sized, 1);
            assert_eq!((*st).slot_size, large);
            assert_eq!(slot_need(st, classify_layer(st, 0)), small);

            // Cap of 2 largest slots (48 sectors) holds 3 small experts (48 sectors).
            (*st).cap = 2;
            (*st).mcap = 2;
            let a = take(st, ScoredLayer(0), 0, false);
            let b = take(st, ScoredLayer(0), 1, false);
            let c = take(st, ScoredLayer(0), 2, false);
            assert_eq!(expert_store_slot_count(st), 3);
            assert_eq!(expert_store_bytes(st), 3 * small);

            // Near misses lift expert 0 above expert 1 immediately, then decay faster.
            *(*st).escore.add(0) = 1.0;
            *(*st).escore.add(1) = 2.0;
            *(*st).escore.add(2) = 4.0;
            *(*st).score.add(a as usize) = 1.0;
            *(*st).score.add(b as usize) = 2.0;
            *(*st).score.add(c as usize) = 4.0;
            let near_id = [0];
            for _ in 0..3 {
                expert_store_credit_near_misses(st, 0, near_id.as_ptr(), 1);
            }
            assert!(approx_eq(
                *(*st).score.add(a as usize),
                1.0 + 3.0 * NEAR_CREDIT
            ));
            assert_eq!(victim(st), b);
            for _ in 0..(NEAR_HALF_LIFE as usize) {
                advance_score_clock(st);
            }
            assert_eq!(victim(st), a);

            // Mark slots older than current token so size conversion can convert 2 small -> 1 large.
            (*(*st).slots.add(a as usize)).used = (*st).token - 1;
            (*(*st).slots.add(b as usize)).used = (*st).token - 1;
            (*(*st).slots.add(c as usize)).used = (*st).token - 1;
            let d = take(st, ScoredLayer(2), 0, false);
            assert_eq!(expert_store_resized_buffer_count(st), 1);
            assert_eq!((*(*st).slots.add(d as usize)).b.size as u64, large);
            assert_eq!(expert_store_slot_count(st), 2);
            assert_eq!(expert_store_bytes(st), small + large);

            // Newly allocated unread buffers count fully as unwritten bytes.
            assert_eq!(cache_unwritten(), small + large);

            // Lazy GPU mapping sets fresh until `age_and_resize` commits residency sets.
            assert_eq!(MOCK_ENV.lock().unwrap().residency_added, 0);
            let mut at = [0u32; EXPERT_STORE_PARTS];
            let mut fresh: c_int = 0;
            assert!(!expert_store_get_buffer(st, 2, 0, at.as_mut_ptr(), &raw mut fresh).is_null());
            assert_eq!(fresh, 1);
            assert_eq!(expert_store_mapped_count(st), 1);
            // Only the large slot is mapped. The small slot still contributes to cache size.
            let mut counters = crate::model::abi::ModelCounters::default();
            counters.read_expert_store(st);
            assert_eq!(counters.mapped_bytes, large);
            assert_eq!(MOCK_ENV.lock().unwrap().residency_added, 1);
            expert_store_age_and_resize(st);
            assert_eq!((*st).any_fresh, 0);
            assert!(MOCK_ENV.lock().unwrap().residency_commits >= 1);

            // Reusing a mapped slot unmaps it; next GPU access counts as a remap.
            *(*st).score.add(d as usize) = -10.0;
            (*st).serving = -1;
            assert_eq!(take(st, ScoredLayer(2), 1, false), d);
            assert_eq!(expert_store_mapped_count(st), 0);
            assert_eq!(MOCK_ENV.lock().unwrap().residency_removed, 1);
            assert!(!expert_store_get_buffer(st, 2, 1, at.as_mut_ptr(), &raw mut fresh).is_null());
            assert_eq!(expert_store_counts(st).remaps, 1);
            assert_eq!(MOCK_ENV.lock().unwrap().residency_added, 2);

            // Unrelated system-wide compression does not shrink the cache; process-local
            // compression sheds guard pool first even after `memory_maintain` updates baseline.
            (*st).cap = 12;
            (*st).nslots = 10;
            (*st).bytes = 10 * large;
            (*st).minimum_slots = 4;
            MOCK_ENV.lock().unwrap().compressed = 0;
            MOCK_ENV.lock().unwrap().free = 8 << 30;
            resize(st, -1);
            let cap_before = (*st).cap;
            MOCK_ENV.lock().unwrap().compressions += 100;
            resize(st, -1);
            assert_eq!((*st).cap, cap_before);
            MOCK_ENV.lock().unwrap().compressed = 128 << 20;
            let _ = memory_maintain(mem, 0);
            let occ_before = guard_ctx.occupied.get();
            resize(st, -1);
            assert_eq!((*st).cap, cap_before);
            assert!(guard_ctx.occupied.get() < occ_before);

            // Restore real slot count/bytes before harness teardown frees allocated slots.
            (*st).nslots = 2;
            (*st).bytes = small + large;
            memory_set_policy(mem, ptr::null_mut());
            // Remove child expert slots before stack `backbone` leaves scope.
            let total = (*st).max_slots + (*st).npinned;
            for i in 0..total {
                let s = (*st).slots.add(i as usize);
                if !(*s).b.obj.is_null() {
                    sys::free_buf(&raw mut (*s).b);
                }
                memory_slot_remove(&raw mut (*s).memory);
            }
            (*st).cache_backbone = ptr::null_mut();
            memory_slot_remove(&raw mut backbone);
        }
    }

    #[test]
    fn victim_cutoff_prefill_zero_floor_fresh_and_prefetch_lists() {
        let mut h = TestHarness::new(false);
        let small = 16_384u64;
        let large = 32_768u64;
        let lens = [small, small, large, large];
        let layout = OwnedLayout::single_span(h.zero_fd, 4, 70, 2, 0, &lens);
        // SAFETY: Operates on a single store created under `TestHarness`.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 4);
            (*st).serving = -1;

            // Load 65 small slots and 1 large slot to exercise decode score cutoff and FIT_RANK.
            let mut small_slots = Vec::new();
            for e in 0..65 {
                let s = take(st, ScoredLayer(0), e, false);
                assert!(s >= 0);
                *(*st).score.add(s as usize) = (e + 1) as f64;
                small_slots.push(s);
            }
            let fit_slot = take(st, ScoredLayer(2), 0, false);
            assert!(fit_slot >= 0);

            // Tied lowest score picks the fitting slot directly without conversion.
            let need_large = slot_need(st, classify_layer(st, 2));
            *(*st).score.add(fit_slot as usize) = 1.0;
            let mut convert_flag = false;
            assert_eq!(victim_sized(st, need_large, &mut convert_flag), fit_slot);
            assert!(!convert_flag);

            // Rank FIT_RANK - 1 (63 scores 1..=63) below fit_lowest reuses the fitting slot.
            *(*st).score.add(fit_slot as usize) = 63.5;
            assert_eq!(victim_sized(st, need_large, &mut convert_flag), fit_slot);
            assert!(!convert_flag);

            // Rank FIT_RANK (64 scores 1..=64) below fit_lowest triggers conversion of the lowest small slot.
            *(*st).score.add(fit_slot as usize) = 64.5;
            assert_eq!(
                victim_sized(st, need_large, &mut convert_flag),
                small_slots[0]
            );
            assert!(convert_flag);

            // Prefill zero-floor returns the least-recent fitting slot with decoding score 0,
            // and yields to a cancelled empty (-inf) slot ahead of zero-scored entries.
            (*st).pass_layer = 3;
            assert_eq!((*st).cancelled_empty, 0);
            assert_eq!(victim_sized(st, need_large, &mut convert_flag), fit_slot);
            assert!(!convert_flag);

            // Read-ahead tracking deduplicates, preserves expert order on cancel, and unprotects.
            let preds = [3, 1, 2];
            expert_store_read_ahead(st, 1, preds.as_ptr(), 3, 8);
            let keep = [2];
            assert_eq!(discard_unstarted(st, 1, keep.as_ptr(), 1), 2);
            assert_eq!((*st).cancelled_empty, 2);
            // Expert 1 cancels before expert 3, so expert 3 lands at tail and is picked first.
            let tail_empty = (*st).tail;
            assert_eq!((*(*st).slots.add(tail_empty as usize)).expert, -1);
            assert_eq!(victim(st), tail_empty);
            release(st, tail_empty);
            assert_eq!((*st).cancelled_empty, 1);

            let kept_slot = where_get(st, 1, 2);
            assert_eq!((*(*st).slots.add(kept_slot as usize)).prefetched, 1);
            expert_store_unprotect_read_aheads(st, 1);
            assert_eq!((*(*st).slots.add(kept_slot as usize)).prefetched, 0);
            assert!((*(*st).prefetch_lists.add(1)).is_empty());

            // Fresh-slot tracking deduplicates remaps before commit and clears cleanly.
            map_slot(st, fit_slot);
            assert_eq!((*st).nfresh, 1);
            (*(*st).slots.add(fit_slot as usize)).mapped = 0;
            (*(*st).slots.add(fit_slot as usize)).fresh = 0;
            (*st).nmapped -= 1;
            (*st).mapped_bytes -= (*(*st).slots.add(fit_slot as usize)).b.size as u64;
            map_slot(st, fit_slot);
            assert_eq!((*st).nfresh, 1);
            clear_fresh_slots(st);
            assert_eq!((*st).nfresh, 0);
            assert_eq!((*st).any_fresh, 0);
            assert_eq!((*(*st).slots.add(fit_slot as usize)).fresh, 0);
            assert_eq!((*(*st).slots.add(fit_slot as usize)).fresh_listed, 0);
        }
    }

    /// Reproduces idle eviction of a larger pinned stage expert followed by a stage read,
    /// requiring the expert to reload into its dedicated pinned slot without overflowing a
    /// smaller scored buffer and keeping reported store bytes accurate.
    #[test]
    fn evicted_pinned_stage_expert_restores_into_pinned_slot_without_overflow() {
        let mut h = TestHarness::new(false);
        let scored_len = 64 * 1024u64;
        let stage_len = 256 * 1024u64;
        let lens = [scored_len, stage_len];
        let layout = OwnedLayout::single_span(h.zero_fd, 1, 4, 1, 2, &lens);
        // SAFETY: Operates on a single store created under `TestHarness`.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 2);

            let pinned_idx = (*st).max_slots;
            let pinned_size = (*st).pinned_slot_size;
            assert!(pinned_size > (*st).slot_size);
            let bytes_before = expert_store_bytes(st);

            // Simulate another model evicting one idle pinned stage slot through `pool_evict`.
            expert_store_set_request_running(st, 0);
            let pinned_slot = (*st).slots.add(pinned_idx as usize);
            assert_eq!(pool_can_evict(pinned_slot.cast::<c_void>(), 1), 1);
            pool_evict(pinned_slot.cast::<c_void>());
            assert_eq!(where_get(st, 1, 0), -1);
            let bytes_after_evict = expert_store_bytes(st);

            // Defer demand I/O while testing `expert_store_start_reads` so an unfixed
            // overflow cannot execute `pread` past a smaller scored buffer.
            sys::HOOKS.with(|slot| {
                slot.borrow_mut().as_mut().expect("hooks").defer_demand = true;
            });
            expert_store_set_request_running(st, 1);
            let target = [0 as c_int];
            let _ = expert_store_start_reads(st, 1, target.as_ptr(), 1);
            let reloaded_idx = where_get(st, 1, 0);
            let reloaded_slot = (*st).slots.add(reloaded_idx as usize);
            let reloaded_size = (*reloaded_slot).b.size as u64;
            let reloaded_pinned = (*reloaded_slot).pinned;
            let fits_buffer = reloaded_size >= pinned_size;

            if !fits_buffer {
                // Drop the oversized deferred demand work before failing so `TestHarness::drop`
                // does not write past the undersized scored buffer.
                sys::clear_deferred();
                let s = reloaded_slot;
                let npiece = (*s).npiece as usize;
                for _ in 0..npiece {
                    piece_finished(st, s, false);
                }
                finish(st, reloaded_idx);
            } else {
                sys::run_deferred();
                expert_store_wait_for_reads(st, 1, target.as_ptr(), 1);
            }

            assert!(
                bytes_after_evict < bytes_before,
                "expert_store_bytes stayed {bytes_after_evict} after evicting pinned slot (was {bytes_before})"
            );
            assert_eq!(
                reloaded_idx, pinned_idx,
                "evicted stage expert landed in scored slot {reloaded_idx} instead of pinned slot {pinned_idx}"
            );
            assert_eq!(reloaded_pinned, 1);
            assert!(
                reloaded_size >= pinned_size,
                "stage expert buffer was {reloaded_size} bytes, smaller than pinned_slot_size {pinned_size}"
            );
            assert_eq!(expert_store_pinned_ready(st), 1);
            assert_eq!(expert_store_bytes(st), bytes_before);
            assert_eq!(slot_need(st, classify_layer(st, 1)), pinned_size);
        }
    }

    /// Full residency and unequal slot sizes both retain eager stage loading.
    #[test]
    fn first_use_requires_streaming_and_equal_slots() {
        let scored = 64 * 1024;
        for stage in [scored, 4 * scored] {
            let mut h = TestHarness::new(false);
            let layout = OwnedLayout::single_span(h.zero_fd, 1, 4, 1, 2, &[scored, stage]);
            // SAFETY: Each harness owns the layout and all simulated direct reads.
            unsafe {
                let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
                pin_stages_on_use(st);
                expert_store_set_pass_rows(st, 1);
                let min = expert_store_minimum_bytes(st, 2);
                let budget = if stage == scored {
                    min + 2 * (*st).slot_size
                } else {
                    min
                };
                expert_store_start(st, budget, 2);
                assert_eq!(expert_store_pinned_ready(st), 1);
                for id in 0..2 {
                    assert_eq!(where_get(st, 1, id), (*st).max_slots + id);
                }
                assert_eq!(expert_store_bytes(st), 2 * (*st).pinned_slot_size);
            }
        }
    }

    /// A budget large enough for every backbone expert can have spare capacity for a draft pin.
    #[test]
    fn stage_with_spare_room_preserves_resident_backbone() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 1, 4, 1, 2, &[65536; 2]);
        // SAFETY: The isolated harness owns both layers and all slot descriptors.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            pin_stages_on_use(st);
            expert_store_set_pass_rows(st, 1);
            expert_store_minimum_bytes(st, 2);
            let all = [0, 1, 2, 3];
            let budget = (all.len() as u64 + 1) * (*st).slot_size;
            expert_store_start(st, budget, 2);
            expert_store_read_and_wait(st, 0, all.as_ptr(), 4);
            let id = [0];
            expert_store_read_and_wait(st, 1, id.as_ptr(), 1);
            assert_eq!(expert_store_slot_count(st), 4);
            assert_eq!(expert_store_slot_maximum(st), 4);
            assert_eq!(expert_store_bytes(st), budget);
            for e in all {
                assert!(where_get(st, 0, e) >= 0);
            }
            // The second pin uses the remaining budget and must displace one slot.
            let second = [1];
            expert_store_read_and_wait(st, 1, second.as_ptr(), 1);
            assert_eq!(expert_store_slot_count(st), 3);
            assert_eq!(expert_store_slot_maximum(st), 3);
            assert_eq!(expert_store_bytes(st), budget);
        }
    }

    /// First use reclaims one scored slot. Eviction must restore the same pin without charging it twice.
    #[test]
    fn pin_on_use_reclaims_one_slot_and_restores_it_after_eviction() {
        let mut h = TestHarness::new(false);
        let layout = OwnedLayout::single_span(h.zero_fd, 2, 4, 1, 2, &[65536; 3]);
        // SAFETY: The harness owns all slots. No reader or pass can race these checks.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            pin_stages_on_use(st);
            expert_store_set_pass_rows(st, 1);
            let budget = expert_store_minimum_bytes(st, 3);
            expert_store_start(st, budget, 3);
            assert_eq!(expert_store_pinned_ready(st), 1);
            assert_eq!(where_get(st, 2, 1), -1);
            let initial = expert_store_slot_maximum(st);
            assert_eq!(initial, 4);
            let all = [0, 1, 2, 3];
            expert_store_read_and_wait(st, 0, all.as_ptr(), 4);
            assert_eq!(expert_store_bytes(st), budget);
            let id = [1];
            expert_store_read_and_wait(st, 2, id.as_ptr(), 1);
            let pin = where_get(st, 2, 1);
            assert_eq!(pin, (*st).max_slots + 1);
            assert_eq!(expert_store_slot_maximum(st), initial - 1);
            assert_eq!(expert_store_slot_count(st), initial - 1);
            assert_eq!(expert_store_bytes(st), budget);
            expert_store_set_request_running(st, 0);
            pool_evict((*st).slots.add(pin as usize).cast::<c_void>());
            assert_eq!(expert_store_pinned_ready(st), 0);
            assert_eq!(expert_store_restore_pinned(st), 1);
            assert_eq!(where_get(st, 2, 1), pin);
            assert_eq!(where_get(st, 2, 0), -1);
            assert_eq!(expert_store_pinned_ready(st), 1);
            assert_eq!(expert_store_slot_maximum(st), initial - 1);
            assert_eq!(expert_store_bytes(st), budget);
        }
    }

    /// Verifies `expert_store_pinned_ready` and `expert_store_restore_pinned` detect and reload
    /// evicted stage slots, and stage read-ahead never inserts into scored slots.
    #[test]
    fn pinned_ready_and_restore_pinned_recover_after_idle_eviction() {
        let mut h = TestHarness::new(false);
        let scored_len = 64 * 1024u64;
        let stage_len = 256 * 1024u64;
        let lens = [scored_len, stage_len];
        let layout = OwnedLayout::single_span(h.zero_fd, 1, 4, 1, 2, &lens);
        // SAFETY: Operates on a single store created under `TestHarness`.
        unsafe {
            let st = h.track_store(expert_store_new(ptr::null_mut(), &raw const layout.layout));
            expert_store_set_pass_rows(st, 1);
            expert_store_start(st, 0, 2);

            assert_eq!(expert_store_pinned_ready(st), 1);
            let bytes_full = expert_store_bytes(st);
            let pinned_idx = (*st).max_slots + 1;

            expert_store_set_request_running(st, 0);
            pool_evict((*st).slots.add(pinned_idx as usize).cast::<c_void>());
            assert_eq!(expert_store_pinned_ready(st), 0);
            assert_eq!(where_get(st, 1, 1), -1);
            assert!(expert_store_bytes(st) < bytes_full);

            // Stage read-ahead must ignore stage layers instead of allocating a scored slot.
            let target = [1 as c_int];
            expert_store_read_ahead(st, 1, target.as_ptr(), 1, 4);
            assert_eq!(where_get(st, 1, 1), -1);
            assert_eq!(expert_store_slot_count(st), 0);

            // `expert_store_restore_pinned` restores all missing stage slots and commits residency.
            let commits_before = MOCK_ENV.lock().unwrap().residency_commits;
            expert_store_set_request_running(st, 1);
            assert_eq!(expert_store_restore_pinned(st), 1);
            assert_eq!(expert_store_pinned_ready(st), 1);
            assert_eq!(where_get(st, 1, 1), pinned_idx);
            assert_eq!(expert_store_bytes(st), bytes_full);
            assert!(MOCK_ENV.lock().unwrap().residency_commits > commits_before);
        }
    }
}
