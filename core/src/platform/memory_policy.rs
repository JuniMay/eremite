//! macOS unified-memory policy backend and releasable incompressible guard pool.
//!
//! Keeps a kept file-cache floor that lowers when macOS drains file cache and
//! rises when a measured guard chunk or compression squeeze shows macOS will
//! not reclaim current file-backed pages. Optionally occupies released and idle
//! headroom above `reserve` in anonymous `mmap` chunks filled with
//! incompressible pseudo-random words so macOS file cache cannot grow into it,
//! probing every chunk against live OS counters and attaching a high-priority
//! Grand Central Dispatch memory-pressure listener that drops all chunks
//! asynchronously on warning or critical pressure.

use core::ffi::{c_int, c_uint, c_ulong, c_void};
use core::ptr;
use std::sync::Mutex;

use crate::bytes::{
    ExternalAvailableBytes, FileCacheBytes, FreeBytes, GuardPoolBytes, KeptFileCacheBytes,
    ReclaimableFileBytes, UsableBytes,
};
use crate::platform::system_memory::{
    SystemMemoryCounters, SystemMemoryPressure, read_compressed, read_counters, read_pressure,
};

/// Default guard-pool chunk size (64 MiB).
pub const DEFAULT_CHUNK_BYTES: usize = 64 << 20;
/// Default safety band left free above `reserve` before occupying (256 MiB).
pub const DEFAULT_HYSTERESIS_BYTES: u64 = 256 << 20;

/// Fixed stack batch size for lock-free `munmap` shedding without heap allocation.
const SHED_BATCH_SIZE: usize = 64;
/// XorShift64* constants for generating incompressible filler pages.
const PRNG_SEED_INIT: u64 = 0x9E37_79B9_7F4A_7C15;
const PRNG_STEP_MULT: u64 = 0x2545_F491_4F6C_DD1D;
const PRNG_SHIFT_A: u32 = 12;
const PRNG_SHIFT_B: u32 = 25;
const PRNG_SHIFT_C: u32 = 27;
const PRNG_LANE_MIX_0: u64 = 0xA076_1D64_78BD_642F;
const PRNG_LANE_MIX_1: u64 = 0xE703_7ED1_A0B4_28DB;
const PRNG_LANE_MIX_2: u64 = 0x8EBC_6AF0_9C88_C6E3;
const PRNG_LANE_MIX_3: u64 = 0x5899_65CC_7537_4CC3;

/// Process-local compression growth (1 MiB) during one probe chunk treated as squeeze.
const PROBE_OWN_COMP_LIMIT: u64 = 1 << 20;
/// System VM compressor growth (16 MiB) during one probe chunk treated as squeeze.
const PROBE_SYS_COMP_LIMIT: u64 = 16 << 20;
/// Fraction denominator (`1/4 = 25%` of RAM) above which growth refuses new chunks.
const MAX_COMPRESSOR_SHARE_DENOM: u64 = 4;
/// Chunk multiple below which free RAM requires observable free/file reclaim.
const PROBE_LOW_FREE_CHUNKS: u64 = 2;
/// Divisor for the minimum free + file-cache drop expected under low free RAM.
const PROBE_MIN_RECLAIM_DIV: u64 = 2;

/// `QOS_CLASS_USER_INTERACTIVE` for the async pressure listener queue.
const QOS_CLASS_USER_INTERACTIVE: c_uint = 33;
/// `DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL`.
const MEMORYPRESSURE_MASK: c_ulong = 2 | 4;
/// `DISPATCH_TIME_FOREVER`.
const DISPATCH_TIME_FOREVER: u64 = u64::MAX;

/// ABI-compatible observation matching `PlatformMemoryState` in C headers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PlatformMemoryState {
    /// Total physical RAM in bytes (`0` when unknown).
    pub total: u64,
    /// Immediately free physical memory in bytes.
    pub free: u64,
    /// Total OS file cache in bytes.
    pub file_cache: u64,
    /// Kept OS file-cache floor in bytes.
    pub file_cache_kept: u64,
    /// External available bytes (`free + reclaimable_file`, excluding guard pool).
    pub available: u64,
    /// Bytes currently held in the releasable guard pool.
    pub occupied: u64,
    /// Physical bytes occupied by the OS VM compressor.
    pub compressor: u64,
    /// This process's bytes stored in the OS VM compressor.
    pub process_compressed: u64,
    /// Cumulative OS swap-out page count since boot.
    pub swapouts: u64,
    /// Cumulative OS compression page count since boot.
    pub compressions: u64,
    /// Current OS memory pressure level.
    pub pressure: SystemMemoryPressure,
}

impl PlatformMemoryState {
    /// Returns the strongly typed [`UsableBytes`] breakdown (keeping free RAM,
    /// reclaimable file cache, and guard pool distinct).
    pub const fn usable(self) -> UsableBytes {
        let free = FreeBytes::new(self.free);
        let file = FileCacheBytes::new(self.file_cache);
        let kept = KeptFileCacheBytes::new(self.file_cache_kept);
        let reclaimable = if self.available > self.free {
            file.reclaimable_above(kept)
        } else {
            ReclaimableFileBytes::ZERO
        };
        UsableBytes::from_parts(free, reclaimable, GuardPoolBytes::new(self.occupied))
    }

    /// Returns typed [`ExternalAvailableBytes`].
    pub const fn external_available(self) -> ExternalAvailableBytes {
        let free = FreeBytes::new(self.free);
        let reclaimable = FileCacheBytes::new(self.file_cache)
            .reclaimable_above(KeptFileCacheBytes::new(self.file_cache_kept));
        ExternalAvailableBytes::new(free, reclaimable)
    }
}

/// C-compatible virtual table matching `PlatformMemoryOps`.
#[repr(C)]
pub struct PlatformMemoryOps {
    /// Reads the current platform memory state.
    pub read: Option<extern "C" fn(*mut c_void) -> PlatformMemoryState>,
    /// Adjusts guard-pool occupancy toward `target_bytes` with optional step cap.
    pub set_occupied: Option<extern "C" fn(*mut c_void, u64, u64) -> u64>,
    /// Synchronously releases at least `bytes` from the guard pool.
    pub release_occupied: Option<extern "C" fn(*mut c_void, u64) -> u64>,
    /// Returns bytes currently held in the guard pool.
    pub occupied_bytes: Option<extern "C" fn(*mut c_void) -> u64>,
    /// Raises the kept file-cache floor to at least `bytes`.
    pub raise_file_cache_floor: Option<extern "C" fn(*mut c_void, u64)>,
    /// Destroys backend context and releases all held guard chunks.
    pub destroy: Option<extern "C" fn(*mut c_void)>,
}

/// C-compatible polymorphic handle matching `PlatformMemory`.
#[repr(C)]
pub struct PlatformMemory {
    /// Virtual operations table.
    pub ops: *const PlatformMemoryOps,
    /// Backend-owned context pointer.
    pub context: *mut c_void,
}

/// Configuration matching `PlatformMemoryMacosConfig` in C headers.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PlatformMemoryMacosConfig {
    /// Non-zero enables guard-pool occupation of released/idle headroom.
    pub enable_occupy: c_int,
    /// Guard chunk size in bytes (`0` -> 64 MiB).
    pub chunk_bytes: usize,
    /// Free band left above reserve before growing (`0` -> 256 MiB).
    pub hysteresis_bytes: u64,
    /// Optional cap on guard-pool bytes (`0` -> unbounded).
    pub max_occupy_bytes: u64,
    /// Optional counter-reader override for deterministic tests.
    pub read_counters: Option<extern "C" fn() -> SystemMemoryCounters>,
    /// Optional pressure-reader override for tests.
    pub read_pressure: Option<extern "C" fn() -> SystemMemoryPressure>,
    /// Optional process-compressed override for tests.
    pub read_compressed: Option<extern "C" fn(c_int) -> u64>,
    /// Optional chunk allocator override for tests.
    pub alloc_chunk: Option<extern "C" fn(usize) -> *mut c_void>,
    /// Optional chunk freer override paired with `alloc_chunk`.
    pub free_chunk: Option<extern "C" fn(*mut c_void, usize)>,
}

/// Raw sample collected outside the policy mutex.
#[derive(Clone, Copy)]
struct MacosSample {
    /// Kernel page counters.
    counters: SystemMemoryCounters,
    /// Kernel pressure level.
    pressure: SystemMemoryPressure,
    /// Bytes of this process currently compressed.
    own_compressed: u64,
}

/// Sendable raw pointer wrapper for owned guard-pool chunk mappings.
#[derive(Clone, Copy)]
struct ChunkPtr(*mut c_void);

// SAFETY: Guard-pool chunks are anonymous unaliased pages accessed exclusively
// by the policy during allocation and `munmap` release.
unsafe impl Send for ChunkPtr {}

/// Mutex-protected state inside [`MacosPolicy`].
struct PolicyInner {
    /// Current kept file-cache floor (`None` before first reading).
    file_cache_floor: Option<KeptFileCacheBytes>,
    /// Active owned guard-pool chunk base pointers.
    chunks: Vec<ChunkPtr>,
    /// Running XorShift64* state for incompressible chunk filling.
    prng: u64,
    /// Monotonic generation bumped on every shed so in-flight allocations discard themselves.
    shed_gen: u64,
}

/// Private state for the macOS unified-memory policy backend.
struct MacosPolicy {
    /// Resolved configuration parameters.
    cfg: PlatformMemoryMacosConfig,
    /// Mutable chunk list and floor protected without spanning `mmap`/`munmap`.
    inner: Mutex<PolicyInner>,
    /// GCD serial queue delivering async memory-pressure notifications.
    pressure_queue: *mut c_void,
    /// GCD memory-pressure dispatch source.
    pressure_source: *mut c_void,
    /// Semaphore signaled once `pressure_source` cancellation completes.
    pressure_cancel_sem: *mut c_void,
}

// SAFETY: Dispatch objects are created once and torn down sequentially in `destroy`;
// all mutable state lives behind `Mutex<PolicyInner>`.
unsafe impl Send for MacosPolicy {}
// SAFETY: Shared access synchronizes through `Mutex<PolicyInner>`.
unsafe impl Sync for MacosPolicy {}

unsafe extern "C" {
    static _dispatch_source_type_memorypressure: c_void;
    fn dispatch_queue_attr_make_with_qos_class(
        attr: *const c_void,
        qos_class: c_uint,
        relative_priority: c_int,
    ) -> *mut c_void;
    fn dispatch_queue_create(label: *const core::ffi::c_char, attr: *const c_void) -> *mut c_void;
    fn dispatch_semaphore_create(value: isize) -> *mut c_void;
    fn dispatch_semaphore_signal(sem: *mut c_void) -> isize;
    fn dispatch_semaphore_wait(sem: *mut c_void, timeout: u64) -> isize;
    fn dispatch_source_create(
        kind: *const c_void,
        handle: usize,
        mask: c_ulong,
        queue: *mut c_void,
    ) -> *mut c_void;
    fn dispatch_set_context(obj: *mut c_void, context: *mut c_void);
    fn dispatch_source_set_event_handler_f(
        source: *mut c_void,
        handler: extern "C" fn(*mut c_void),
    );
    fn dispatch_source_set_cancel_handler_f(
        source: *mut c_void,
        handler: extern "C" fn(*mut c_void),
    );
    fn dispatch_source_cancel(source: *mut c_void);
    fn dispatch_resume(obj: *mut c_void);
    fn dispatch_release(obj: *mut c_void);
}

impl MacosPolicy {
    /// Reads live OS counters, pressure, and process-local compressed bytes
    /// without holding `self.inner`.
    fn sample(&self) -> MacosSample {
        let counters = self.cfg.read_counters.map_or_else(read_counters, |f| f());
        let pressure = self.cfg.read_pressure.map_or_else(read_pressure, |f| f());
        let own_compressed = self
            .cfg
            .read_compressed
            .map_or_else(|| read_compressed(false), |f| f(0));
        MacosSample {
            counters,
            pressure,
            own_compressed,
        }
    }

    /// Allocates one anonymous page-aligned chunk and faults every page with
    /// incompressible pseudo-random bytes so the VM compressor cannot collapse it.
    fn alloc_chunk(&self, bytes: usize, seed: &mut u64) -> *mut c_void {
        if let Some(custom) = self.cfg.alloc_chunk {
            return custom(bytes);
        }
        // SAFETY: Anonymous private mapping of `bytes` with read/write protection.
        let mem = unsafe {
            libc::mmap(
                ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if mem == libc::MAP_FAILED {
            return ptr::null_mut();
        }
        let prng = *seed;
        let mut s0 = prng ^ PRNG_LANE_MIX_0;
        let mut s1 = prng.wrapping_mul(PRNG_STEP_MULT) ^ PRNG_LANE_MIX_1;
        let mut s2 = s1.wrapping_mul(PRNG_STEP_MULT) ^ PRNG_LANE_MIX_2;
        let mut s3 = s2.wrapping_mul(PRNG_STEP_MULT) ^ PRNG_LANE_MIX_3;
        let words = bytes / core::mem::size_of::<u64>();
        // SAFETY: `mmap` returns page-aligned (8-byte-aligned) writable memory of `bytes` bytes.
        let slice = unsafe { core::slice::from_raw_parts_mut(mem.cast::<u64>(), words) };
        let mut i = 0;
        while i + 4 <= words {
            s0 ^= s0 >> PRNG_SHIFT_A;
            s0 ^= s0 << PRNG_SHIFT_B;
            s0 ^= s0 >> PRNG_SHIFT_C;
            s1 ^= s1 >> PRNG_SHIFT_A;
            s1 ^= s1 << PRNG_SHIFT_B;
            s1 ^= s1 >> PRNG_SHIFT_C;
            s2 ^= s2 >> PRNG_SHIFT_A;
            s2 ^= s2 << PRNG_SHIFT_B;
            s2 ^= s2 >> PRNG_SHIFT_C;
            s3 ^= s3 >> PRNG_SHIFT_A;
            s3 ^= s3 << PRNG_SHIFT_B;
            s3 ^= s3 >> PRNG_SHIFT_C;
            slice[i] = s0.wrapping_mul(PRNG_STEP_MULT);
            slice[i + 1] = s1.wrapping_mul(PRNG_STEP_MULT);
            slice[i + 2] = s2.wrapping_mul(PRNG_STEP_MULT);
            slice[i + 3] = s3.wrapping_mul(PRNG_STEP_MULT);
            i += 4;
        }
        while i < words {
            s0 ^= s0 >> PRNG_SHIFT_A;
            s0 ^= s0 << PRNG_SHIFT_B;
            s0 ^= s0 >> PRNG_SHIFT_C;
            slice[i] = s0.wrapping_mul(PRNG_STEP_MULT);
            i += 1;
        }
        let next = s0 ^ s1 ^ s2 ^ s3;
        *seed = if next != 0 { next } else { PRNG_SEED_INIT };
        mem
    }

    /// Frees one guard chunk without holding `self.inner`.
    fn free_chunk(&self, ptr_val: *mut c_void, bytes: usize) {
        if ptr_val.is_null() {
            return;
        }
        if let Some(custom) = self.cfg.free_chunk {
            custom(ptr_val, bytes);
            return;
        }
        // SAFETY: `ptr_val` came from `mmap(..., bytes, ...)` in `alloc_chunk`.
        unsafe {
            libc::munmap(ptr_val, bytes);
        }
    }

    /// Drops up to `drop_count` chunks without allocating heap memory or holding
    /// the mutex across `munmap`. Returns total bytes released.
    fn drop_chunks(&self, mut drop_count: usize) -> u64 {
        let chunk = self.cfg.chunk_bytes;
        let mut freed = 0u64;
        while drop_count > 0 {
            let mut batch = [ptr::null_mut(); SHED_BATCH_SIZE];
            let mut count = 0usize;
            {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                let take = drop_count.min(SHED_BATCH_SIZE).min(inner.chunks.len());
                for slot in batch.iter_mut().take(take) {
                    if let Some(ChunkPtr(p)) = inner.chunks.pop() {
                        *slot = p;
                        count += 1;
                    }
                }
                if count > 0 || drop_count == usize::MAX {
                    inner.shed_gen = inner.shed_gen.wrapping_add(1);
                }
            }
            if count == 0 {
                break;
            }
            for &p in &batch[..count] {
                self.free_chunk(p, chunk);
                freed = freed.saturating_add(chunk as u64);
            }
            drop_count = drop_count.saturating_sub(count);
        }
        freed
    }

    /// Returns bytes currently occupied by the guard pool.
    fn occupied_bytes(&self) -> GuardPoolBytes {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        GuardPoolBytes::new((inner.chunks.len() as u64).saturating_mul(self.cfg.chunk_bytes as u64))
    }

    /// Raises the kept file-cache floor to at least `floor`.
    fn raise_floor(&self, floor: KeptFileCacheBytes) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.file_cache_floor = Some(match inner.file_cache_floor {
            Some(cur) => cur.max(floor),
            None => floor,
        });
    }

    /// Reads current counters, lowers the kept file-cache floor if file cache
    /// drained, and returns the unified-memory state.
    fn read_state(&self) -> PlatformMemoryState {
        let s = self.sample();
        let file = s.counters.file_cache_bytes();
        let (kept, occupied) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let next_floor = match inner.file_cache_floor {
                Some(cur) if file.get() < cur.get() => file.as_kept_floor(),
                Some(cur) => cur,
                None => file.as_kept_floor(),
            };
            inner.file_cache_floor = Some(next_floor);
            let occ = (inner.chunks.len() as u64).saturating_mul(self.cfg.chunk_bytes as u64);
            (next_floor, GuardPoolBytes::new(occ))
        };
        let reclaimable = file.reclaimable_above(kept);
        let external = ExternalAvailableBytes::new(s.counters.free_bytes(), reclaimable);
        PlatformMemoryState {
            total: s.counters.total,
            free: s.counters.free,
            file_cache: s.counters.file,
            file_cache_kept: kept.get(),
            available: external.get(),
            occupied: occupied.get(),
            compressor: s.counters.compressor,
            process_compressed: s.own_compressed,
            swapouts: s.counters.swapouts,
            compressions: s.counters.compressions,
            pressure: s.pressure,
        }
    }

    /// Grows or shrinks the guard pool toward `target_bytes`, adding at most
    /// `max_grow_bytes` (`0` = unbounded) and probing each chunk for squeeze.
    fn set_occupied(&self, mut target_bytes: u64, max_grow_bytes: u64) -> u64 {
        if self.cfg.enable_occupy == 0 {
            target_bytes = 0;
        }
        if self.cfg.max_occupy_bytes > 0 && target_bytes > self.cfg.max_occupy_bytes {
            target_bytes = self.cfg.max_occupy_bytes;
        }
        let chunk = self.cfg.chunk_bytes;
        let target_chunks = (target_bytes / chunk as u64) as usize;
        let cur_chunks = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .chunks
            .len();

        if target_chunks < cur_chunks {
            self.drop_chunks(cur_chunks - target_chunks);
            return self.occupied_bytes().get();
        }

        let mut add = target_chunks - cur_chunks;
        if max_grow_bytes > 0 {
            let mut max_add = (max_grow_bytes / chunk as u64) as usize;
            if max_add == 0 && target_chunks > cur_chunks {
                max_add = 1;
            }
            add = add.min(max_add);
        }

        for _ in 0..add {
            let before = self.sample();
            if before.pressure >= SystemMemoryPressure::Warning {
                break;
            }
            if before.counters.total > 0
                && before.counters.compressor >= before.counters.total / MAX_COMPRESSOR_SHARE_DENOM
            {
                break;
            }
            if before.counters.free < chunk as u64 {
                break;
            }

            let (mut seed, shed_gen) = {
                let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if inner.chunks.len() >= target_chunks {
                    break;
                }
                (inner.prng, inner.shed_gen)
            };

            let mem = self.alloc_chunk(chunk, &mut seed);
            if mem.is_null() {
                break;
            }

            let after = self.sample();
            if probe_chunk_squeezed(&before, &after, chunk) {
                self.free_chunk(mem, chunk);
                self.raise_floor(after.counters.file_cache_bytes().as_kept_floor());
                break;
            }

            let discard = {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if inner.shed_gen != shed_gen {
                    true
                } else {
                    inner.chunks.push(ChunkPtr(mem));
                    inner.prng = seed;
                    false
                }
            };
            if discard {
                self.free_chunk(mem, chunk);
                break;
            }
        }
        self.occupied_bytes().get()
    }
}

/// Returns whether adding one guard chunk squeezed active RAM or the compressor
/// instead of taking free or reclaimable file pages.
fn probe_chunk_squeezed(before: &MacosSample, after: &MacosSample, chunk: usize) -> bool {
    if after.pressure >= SystemMemoryPressure::Warning {
        return true;
    }
    if after.own_compressed.saturating_sub(before.own_compressed) >= PROBE_OWN_COMP_LIMIT {
        return true;
    }
    if after
        .counters
        .compressor
        .saturating_sub(before.counters.compressor)
        >= PROBE_SYS_COMP_LIMIT
    {
        return true;
    }
    if after.counters.swapouts > before.counters.swapouts {
        return true;
    }
    let free_dropped = before.counters.free.saturating_sub(after.counters.free);
    let file_dropped = before.counters.file.saturating_sub(after.counters.file);
    let reclaimed = free_dropped.saturating_add(file_dropped);
    let chunk_u64 = chunk as u64;
    after.counters.free < PROBE_LOW_FREE_CHUNKS.saturating_mul(chunk_u64)
        && reclaimed < chunk_u64 / PROBE_MIN_RECLAIM_DIV
}

/// Async GCD callback releasing all guard chunks immediately on OS memory pressure.
extern "C" fn pressure_event(context: *mut c_void) {
    if !context.is_null() {
        // SAFETY: `context` stays valid until `pressure_cancel_sem` completes in `macos_destroy`.
        unsafe { (&*context.cast::<MacosPolicy>()).drop_chunks(usize::MAX) };
    }
}

/// Async GCD cancellation callback signaling teardown completion.
extern "C" fn pressure_canceled(context: *mut c_void) {
    if !context.is_null() {
        // SAFETY: `pressure_cancel_sem` stays alive until `dispatch_semaphore_wait` returns.
        unsafe {
            let p = &*context.cast::<MacosPolicy>();
            let _ = dispatch_semaphore_signal(p.pressure_cancel_sem);
        }
    }
}

/// Attaches the high-priority GCD memory-pressure source on real macOS policies.
fn setup_pressure_listener(policy: *mut MacosPolicy) {
    // SAFETY: Called once during construction before `policy` is shared.
    unsafe {
        let p = &mut *policy;
        if p.cfg.enable_occupy == 0 || p.cfg.alloc_chunk.is_some() || p.cfg.read_pressure.is_some()
        {
            return;
        }
        let attr =
            dispatch_queue_attr_make_with_qos_class(ptr::null(), QOS_CLASS_USER_INTERACTIVE, 0);
        p.pressure_queue = dispatch_queue_create(c"eremite.memory_pressure".as_ptr(), attr);
        if !attr.is_null() {
            dispatch_release(attr);
        }
        p.pressure_cancel_sem = dispatch_semaphore_create(0);
        if !p.pressure_queue.is_null() && !p.pressure_cancel_sem.is_null() {
            p.pressure_source = dispatch_source_create(
                &raw const _dispatch_source_type_memorypressure,
                0,
                MEMORYPRESSURE_MASK,
                p.pressure_queue,
            );
        }
        if p.pressure_source.is_null() {
            if !p.pressure_queue.is_null() {
                dispatch_release(p.pressure_queue);
                p.pressure_queue = ptr::null_mut();
            }
            if !p.pressure_cancel_sem.is_null() {
                dispatch_release(p.pressure_cancel_sem);
                p.pressure_cancel_sem = ptr::null_mut();
            }
            return;
        }
        dispatch_set_context(p.pressure_source, policy.cast::<c_void>());
        dispatch_source_set_event_handler_f(p.pressure_source, pressure_event);
        dispatch_source_set_cancel_handler_f(p.pressure_source, pressure_canceled);
        dispatch_resume(p.pressure_source);
    }
}

extern "C" fn macos_read(ctx: *mut c_void) -> PlatformMemoryState {
    // SAFETY: `ctx` is a valid `MacosPolicy` created by `platform_memory_new_macos`.
    unsafe { (&*ctx.cast::<MacosPolicy>()).read_state() }
}

extern "C" fn macos_set_occupied(ctx: *mut c_void, target: u64, max_grow: u64) -> u64 {
    // SAFETY: `ctx` is a valid `MacosPolicy`.
    unsafe { (&*ctx.cast::<MacosPolicy>()).set_occupied(target, max_grow) }
}

extern "C" fn macos_release_occupied(ctx: *mut c_void, bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    // SAFETY: `ctx` is a valid `MacosPolicy`.
    let p = unsafe { &*ctx.cast::<MacosPolicy>() };
    let chunk = p.cfg.chunk_bytes as u64;
    let drop_count = bytes.div_ceil(chunk) as usize;
    p.drop_chunks(drop_count)
}

extern "C" fn macos_occupied_bytes(ctx: *mut c_void) -> u64 {
    // SAFETY: `ctx` is a valid `MacosPolicy`.
    unsafe { (&*ctx.cast::<MacosPolicy>()).occupied_bytes().get() }
}

extern "C" fn macos_raise_floor(ctx: *mut c_void, bytes: u64) {
    // SAFETY: `ctx` is a valid `MacosPolicy`.
    unsafe { (&*ctx.cast::<MacosPolicy>()).raise_floor(KeptFileCacheBytes::new(bytes)) };
}

extern "C" fn macos_destroy(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: Takes exclusive ownership back from `Box::into_raw` after cancelling GCD source.
    unsafe {
        let p = &mut *ctx.cast::<MacosPolicy>();
        if !p.pressure_source.is_null() {
            dispatch_source_cancel(p.pressure_source);
            let _ = dispatch_semaphore_wait(p.pressure_cancel_sem, DISPATCH_TIME_FOREVER);
            dispatch_release(p.pressure_source);
            dispatch_release(p.pressure_queue);
            dispatch_release(p.pressure_cancel_sem);
        }
        p.drop_chunks(usize::MAX);
        drop(Box::from_raw(ctx.cast::<MacosPolicy>()));
    }
}

/// Static operations table for the macOS unified-memory backend.
static MACOS_OPS: PlatformMemoryOps = PlatformMemoryOps {
    read: Some(macos_read),
    set_occupied: Some(macos_set_occupied),
    release_occupied: Some(macos_release_occupied),
    occupied_bytes: Some(macos_occupied_bytes),
    raise_file_cache_floor: Some(macos_raise_floor),
    destroy: Some(macos_destroy),
};

// ---- Public Rust / C-ABI functions ----

/// Creates a new macOS unified-memory policy instance.
///
/// # Safety
/// `config` must be null or point to a valid [`PlatformMemoryMacosConfig`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_new_macos(
    config: *const PlatformMemoryMacosConfig,
) -> *mut PlatformMemory {
    // SAFETY: Caller passes either null or a valid `PlatformMemoryMacosConfig`.
    let mut cfg = if config.is_null() {
        PlatformMemoryMacosConfig::default()
    } else {
        unsafe { *config }
    };
    if cfg.chunk_bytes == 0 {
        cfg.chunk_bytes = DEFAULT_CHUNK_BYTES;
    }
    if cfg.hysteresis_bytes == 0 {
        cfg.hysteresis_bytes = DEFAULT_HYSTERESIS_BYTES;
    }
    let policy = Box::into_raw(Box::new(MacosPolicy {
        cfg,
        inner: Mutex::new(PolicyInner {
            file_cache_floor: None,
            chunks: Vec::new(),
            prng: PRNG_SEED_INIT,
            shed_gen: 0,
        }),
        pressure_queue: ptr::null_mut(),
        pressure_source: ptr::null_mut(),
        pressure_cancel_sem: ptr::null_mut(),
    }));
    setup_pressure_listener(policy);
    Box::into_raw(Box::new(PlatformMemory {
        ops: &raw const MACOS_OPS,
        context: policy.cast::<c_void>(),
    }))
}

/// Destroys `pm` and releases all held guard chunks.
///
/// # Safety
/// `pm` must be null or an unfreed handle from [`platform_memory_new_macos`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_free(pm: *mut PlatformMemory) {
    if pm.is_null() {
        return;
    }
    // SAFETY: `pm` was created by `platform_memory_new_macos` (or a compatible heap allocator).
    unsafe {
        if !(*pm).ops.is_null()
            && let Some(destroy) = (*(*pm).ops).destroy
        {
            destroy((*pm).context);
        }
        drop(Box::from_raw(pm));
    }
}

/// Reads the current platform memory state from `pm`.
///
/// # Safety
/// `pm` must be null or point to a live [`PlatformMemory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_read(pm: *mut PlatformMemory) -> PlatformMemoryState {
    if pm.is_null() {
        return PlatformMemoryState::default();
    }
    // SAFETY: Caller provides a valid `PlatformMemory`.
    unsafe {
        if let Some(ops) = (*pm).ops.as_ref()
            && let Some(read) = ops.read
        {
            return read((*pm).context);
        }
    }
    PlatformMemoryState::default()
}

/// Adjusts `pm`'s guard pool toward `target_bytes`, growing by at most `max_grow_bytes`.
///
/// # Safety
/// `pm` must be null or point to a live [`PlatformMemory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_set_occupied(
    pm: *mut PlatformMemory,
    target_bytes: u64,
    max_grow_bytes: u64,
) -> u64 {
    if pm.is_null() {
        return 0;
    }
    // SAFETY: Caller provides a valid `PlatformMemory`.
    unsafe {
        if let Some(ops) = (*pm).ops.as_ref()
            && let Some(set_occ) = ops.set_occupied
        {
            return set_occ((*pm).context, target_bytes, max_grow_bytes);
        }
    }
    0
}

/// Synchronously releases at least `bytes` from `pm`'s guard pool.
///
/// # Safety
/// `pm` must be null or point to a live [`PlatformMemory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_release_occupied(
    pm: *mut PlatformMemory,
    bytes: u64,
) -> u64 {
    if pm.is_null() {
        return 0;
    }
    // SAFETY: Caller provides a valid `PlatformMemory`.
    unsafe {
        if let Some(ops) = (*pm).ops.as_ref()
            && let Some(release) = ops.release_occupied
        {
            return release((*pm).context, bytes);
        }
    }
    0
}

/// Returns bytes currently held in `pm`'s guard pool.
///
/// # Safety
/// `pm` must be null or point to a live [`PlatformMemory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_occupied_bytes(pm: *const PlatformMemory) -> u64 {
    if pm.is_null() {
        return 0;
    }
    // SAFETY: Caller provides a valid `PlatformMemory`.
    unsafe {
        if let Some(ops) = (*pm).ops.as_ref()
            && let Some(occ) = ops.occupied_bytes
        {
            return occ((*pm).context);
        }
    }
    0
}

/// Raises `pm`'s kept file-cache floor to at least `bytes`.
///
/// # Safety
/// `pm` must be null or point to a live [`PlatformMemory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_raise_file_cache_floor(
    pm: *mut PlatformMemory,
    bytes: u64,
) {
    if pm.is_null() {
        return;
    }
    // SAFETY: Caller provides a valid `PlatformMemory`.
    unsafe {
        if let Some(ops) = (*pm).ops.as_ref()
            && let Some(raise) = ops.raise_file_cache_floor
        {
            raise((*pm).context, bytes);
        }
    }
}

/// Returns the configured hysteresis band in bytes for `pm` (`0` for non-macOS backends).
///
/// # Safety
/// `pm` must be null or point to a live [`PlatformMemory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_hysteresis_bytes(pm: *const PlatformMemory) -> u64 {
    if pm.is_null() {
        return 0;
    }
    // SAFETY: Only casts `context` when `ops` equals `&MACOS_OPS`.
    unsafe {
        if !ptr::eq((*pm).ops, &raw const MACOS_OPS) || (*pm).context.is_null() {
            return 0;
        }
        (&*(*pm).context.cast::<MacosPolicy>()).cfg.hysteresis_bytes
    }
}

/// Returns non-zero when `pm` occupies released/idle headroom above reserve.
///
/// # Safety
/// `pm` must be null or point to a live [`PlatformMemory`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn platform_memory_occupy_enabled(pm: *const PlatformMemory) -> c_int {
    if pm.is_null() {
        return 0;
    }
    // SAFETY: Only casts `context` when `ops` equals `&MACOS_OPS`.
    unsafe {
        if !ptr::eq((*pm).ops, &raw const MACOS_OPS) || (*pm).context.is_null() {
            return 0;
        }
        c_int::from((&*(*pm).context.cast::<MacosPolicy>()).cfg.enable_occupy != 0)
    }
}
