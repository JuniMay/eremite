//! Saved state part files, snapshot files, checkpoint identities, and hardware CRC32C.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use std::ffi::CString;

use crate::base::{die_msg, shutdown_request_count};
use crate::bytes::{AlignedIoBytes, IO_SECTOR_BYTES, LogicalBytes};
use crate::platform::threads::{ThreadsPriority, parallel_for};

/// Maximum number of state row regions exported by one model family.
pub const STATE_REGIONS_MAX: usize = 128;

/// Maximum number of byte parts exported by one snapshot.
pub const SNAPSHOT_PARTS_MAX: usize = 160;

/// Maximum number of 32-bit metadata integers stored in one snapshot header.
pub const SNAPSHOT_META_MAX: usize = 8;

/// File offset and span alignment in bytes for uncached reads and writes (16 KiB).
const ALIGN: u64 = IO_SECTOR_BYTES;

/// Byte length of each checksummed payload block moved by one worker (4 MiB).
const BLOCK: u64 = 4 << 20;

/// Number of parallel worker slots running block copies and I/O.
const WORKERS: usize = 4;

/// Format version written into part and snapshot file headers.
const VERSION: u32 = 1;

/// Maximum number of part files accepted when restoring a saved state.
const PARTS_MAX: c_int = 4096;

/// Maximum permitted aligned header length in bytes (64 MiB).
const HEADER_MAX: u64 = 64 << 20;

/// Magic header prefix for saved state row part files.
const ROWS_MAGIC: [u8; 8] = *b"EREMITER";

/// Magic header prefix for saved state snapshot files.
const SNAP_MAGIC: [u8; 8] = *b"EREMITES";

/// Byte length of the fixed prefix inside a state part header.
const ROWS_FIXED: u64 = 40;

/// Byte length of each per-region descriptor inside a state part header.
const ROWS_REGION: u64 = 48;

/// Byte offset of the header CRC32C field inside a state part header.
const ROWS_CRC_AT: usize = 32;

/// Byte offset of the aligned header size field inside both part and snapshot headers.
const HEADER_SIZE_AT: usize = 12;

/// Byte length of the fixed prefix inside a snapshot header.
const SNAP_FIXED: u64 = 80;

/// Byte offset of the header CRC32C field inside a snapshot header.
const SNAP_CRC_AT: usize = 72;

/// Shutdown request threshold that aborts an in-progress state or snapshot write.
const STOP_ABORT_REQUESTS: i32 = 2;

/// Number of bytes hashed from the start and end of each checkpoint weight file (64 KiB).
const IDENTITY_EDGE_BYTES: usize = 65_536;

/// Maximum directory recursion depth when walking a checkpoint folder for identity hashing.
const IDENTITY_MAX_DEPTH: i32 = 8;

/// Filename of a checkpoint's configuration file.
const CONFIG_FILE: &[u8] = b"config.json";

/// Suffix matched for safetensors checkpoint files during identity hashing.
const SAFETENSORS_SUFFIX: &[u8] = b".safetensors";

/// Suffix matched for GGUF checkpoint files during identity hashing.
const GGUF_SUFFIX: &[u8] = b".gguf";

/// Exact byte length of a split GGUF suffix (`-00001-of-00005.gguf`).
const GGUF_SPLIT_SUFFIX_LEN: usize = 20;

/// Exclusive upper bound on five-digit split GGUF shard counts.
const GGUF_SPLIT_MAX_TOTAL: i32 = 100_000;

/// Domain-separation prefix hashed at the start of every state identity (includes trailing NUL).
const IDENTITY_MAGIC: &[u8] = b"eremite saved state\0";

/// Domain-separation tag hashed when a caller supplies a `state_tag` (includes trailing NUL).
const IDENTITY_TAGGED: &[u8] = b"state tag\0";

/// Reflected Castagnoli CRC32C polynomial used when hardware CRC instructions are unavailable.
const CRC32C_POLY: u32 = 0x82F6_3B78;

/// Opaque per-sequence model state handle.
#[repr(C)]
pub struct ModelState {
    /// Prevents external construction.
    _private: [u8; 0],
}

/// Opaque rolling state snapshot handle.
#[repr(C)]
pub struct ModelSnapshot {
    /// Prevents external construction.
    _private: [u8; 0],
}

/// One grow-only array of rows within a model state, flat or paged.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StateRegion {
    /// Flat row array when `page_rows` is `0`, or page base pointer array otherwise.
    pub data: *mut c_void,
    /// Byte width of one row.
    pub unit: u32,
    /// Token positions covered by one row.
    pub ratio: u32,
    /// Trailing guard rows recomputed when resuming from a position.
    pub guard: u32,
    /// Position lag before rows begin.
    pub lag: u32,
    /// Rows stored per page for paged regions, or `0` for flat regions.
    pub page_rows: u32,
    /// Byte offset of this region's slice within each page.
    pub page_offset: usize,
}

impl Default for StateRegion {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            unit: 0,
            ratio: 0,
            guard: 0,
            lag: 0,
            page_rows: 0,
            page_offset: 0,
        }
    }
}

/// One contiguous byte slice within a model snapshot.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SnapshotPart {
    /// Base pointer to the snapshot part's bytes.
    pub data: *mut c_void,
    /// Byte length of the snapshot part.
    pub bytes: usize,
}

impl Default for SnapshotPart {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            bytes: 0,
        }
    }
}

/// Nullable opaque C callback slot for `ModelOps` entries unused by saved state I/O.
pub type OpaqueModelFn = Option<unsafe extern "C" fn()>;

/// Callback freeing a `ModelSnapshot`.
pub type SnapshotFreeFn = Option<unsafe extern "C" fn(*mut ModelSnapshot)>;

/// Callback returning a snapshot's logits pointer, or null when absent.
pub type SnapshotLogitsFn = Option<unsafe extern "C" fn(*const ModelSnapshot) -> *const f32>;

/// Callback writing a state's regions for `positions` (optionally reserving/preparing `[keep, positions)`).
pub type WriteStateRegionsFn =
    Option<unsafe extern "C" fn(*mut ModelState, c_int, c_int, c_int, *mut StateRegion) -> c_int>;

/// Callback listing a snapshot's (or live state's rolling) byte parts and integer metadata.
pub type WriteSnapshotPartsFn = Option<
    unsafe extern "C" fn(
        *mut ModelSnapshot,
        *mut ModelState,
        c_int,
        *mut SnapshotPart,
        *mut i32,
        *mut c_int,
    ) -> c_int,
>;

/// Callback allocating an empty snapshot matching `meta[..nmeta]` and `with_logits`.
pub type SnapshotNewEmptyFn =
    Option<unsafe extern "C" fn(*const i32, c_int, c_int) -> *mut ModelSnapshot>;

/// ABI-compatible model family vtable matching `ModelOps`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ModelOps {
    /// Family name string.
    pub family: *const c_char,
    /// Null-terminated list of supported `model_type` strings.
    pub model_types: *const *const c_char,
    /// Encoded-media placeholder token string, or null.
    pub media_token: *const c_char,
    /// Maximum draft proposals per pass produced by the draft head.
    pub max_drafts: c_int,
    /// Model load callback.
    pub load: OpaqueModelFn,
    /// Dense weight slot getter callback.
    pub dense_weight_slot: OpaqueModelFn,
    /// Loaded-state predicate callback.
    pub is_loaded: OpaqueModelFn,
    /// Request-running flag setter callback.
    pub set_request_running: OpaqueModelFn,
    /// Counter reader callback.
    pub read_counters: OpaqueModelFn,
    /// Expert store byte-size callback.
    pub expert_store_bytes: OpaqueModelFn,
    /// Last prefill plan reader callback.
    pub read_last_plan: OpaqueModelFn,
    /// Vocabulary size callback.
    pub vocab_size: OpaqueModelFn,
    /// Maximum decode rows callback.
    pub max_rows: OpaqueModelFn,
    /// Maximum verify rows callback.
    pub max_verify: OpaqueModelFn,
    /// Drafts per pass callback.
    pub drafts_per_pass: OpaqueModelFn,
    /// Rewind margin callback.
    pub rewind_margin: OpaqueModelFn,
    /// Stop-token predicate callback.
    pub is_stop_token: OpaqueModelFn,
    /// State allocator callback.
    pub state_new: OpaqueModelFn,
    /// State deallocator callback.
    pub state_free: OpaqueModelFn,
    /// State byte-size callback.
    pub state_bytes: OpaqueModelFn,
    /// State copy delta byte-size callback.
    pub state_copy_bytes: OpaqueModelFn,
    /// State prefix copy callback.
    pub state_copy: OpaqueModelFn,
    /// Snapshot capture callback.
    pub snapshot_take: OpaqueModelFn,
    /// Snapshot restore callback.
    pub snapshot_restore: OpaqueModelFn,
    /// Snapshot deallocator callback.
    pub snapshot_free: SnapshotFreeFn,
    /// Snapshot byte-size callback.
    pub snapshot_bytes: OpaqueModelFn,
    /// Snapshot logits accessor callback.
    pub snapshot_logits: SnapshotLogitsFn,
    /// Version of the state region and snapshot part layout.
    pub state_version: c_int,
    /// State region descriptor callback.
    pub write_state_regions: WriteStateRegionsFn,
    /// Snapshot part descriptor callback.
    pub write_snapshot_parts: WriteSnapshotPartsFn,
    /// Empty snapshot allocator callback.
    pub snapshot_new_empty: SnapshotNewEmptyFn,
    /// Prefill forward-pass callback.
    pub prefill: OpaqueModelFn,
    /// Replay row count callback.
    pub replay_rows: OpaqueModelFn,
    /// Replay start position callback.
    pub replay_start: OpaqueModelFn,
    /// Batched decode forward-pass callback.
    pub decode_rows: OpaqueModelFn,
    /// Decision model scoring callback.
    pub decide: OpaqueModelFn,
    /// Image generation callback.
    pub generate_image: OpaqueModelFn,
    /// Image limits reader callback.
    pub read_image_limits: OpaqueModelFn,
    /// Image size fitting callback.
    pub fit_image_size: OpaqueModelFn,
    /// Video generation callback.
    pub generate_video: OpaqueModelFn,
    /// Video limits reader callback.
    pub read_video_limits: OpaqueModelFn,
    /// Draft proposal callback.
    pub propose_drafts: OpaqueModelFn,
    /// Draft verification callback.
    pub verify: OpaqueModelFn,
    /// Accepted-token commit callback.
    pub accept: OpaqueModelFn,
    /// Token history setter callback.
    pub set_history: OpaqueModelFn,
    /// Idle background maintenance callback.
    pub run_idle_work: OpaqueModelFn,
    /// Command-line report printer callback.
    pub print_report: OpaqueModelFn,
    /// Media preparation callback.
    pub prepare_media: OpaqueModelFn,
    /// Media encoding callback.
    pub encode_media: OpaqueModelFn,
    /// Prefill media binding callback.
    pub set_prefill_media: OpaqueModelFn,
    /// Audio alignment support predicate callback.
    pub can_align_audio: OpaqueModelFn,
    /// Audio alignment callback.
    pub align_audio: OpaqueModelFn,
    /// Expert route reader callback.
    pub read_routes: OpaqueModelFn,
    /// Chat turn formatting callback.
    pub render_chat_turn: OpaqueModelFn,
    /// Kernel benchmark callback.
    pub run_bench: OpaqueModelFn,
    /// Pass coroutine creator callback.
    pub pass_new: OpaqueModelFn,
    /// Pass entry callback.
    pub pass_begin: OpaqueModelFn,
    /// Pass exit callback.
    pub pass_end: OpaqueModelFn,
    /// Concurrent peer pass count setter callback.
    pub set_other_passes: OpaqueModelFn,
    /// Turn budget setter callback.
    pub set_turn_budget: OpaqueModelFn,
    /// Bound state release callback.
    pub pass_release: OpaqueModelFn,
}

impl Default for ModelOps {
    fn default() -> Self {
        Self {
            family: ptr::null(),
            model_types: ptr::null(),
            media_token: ptr::null(),
            max_drafts: 0,
            load: None,
            dense_weight_slot: None,
            is_loaded: None,
            set_request_running: None,
            read_counters: None,
            expert_store_bytes: None,
            read_last_plan: None,
            vocab_size: None,
            max_rows: None,
            max_verify: None,
            drafts_per_pass: None,
            rewind_margin: None,
            is_stop_token: None,
            state_new: None,
            state_free: None,
            state_bytes: None,
            state_copy_bytes: None,
            state_copy: None,
            snapshot_take: None,
            snapshot_restore: None,
            snapshot_free: None,
            snapshot_bytes: None,
            snapshot_logits: None,
            state_version: 0,
            write_state_regions: None,
            write_snapshot_parts: None,
            snapshot_new_empty: None,
            prefill: None,
            replay_rows: None,
            replay_start: None,
            decode_rows: None,
            decide: None,
            generate_image: None,
            read_image_limits: None,
            fit_image_size: None,
            generate_video: None,
            read_video_limits: None,
            propose_drafts: None,
            verify: None,
            accept: None,
            set_history: None,
            run_idle_work: None,
            print_report: None,
            prepare_media: None,
            encode_media: None,
            set_prefill_media: None,
            can_align_audio: None,
            align_audio: None,
            read_routes: None,
            render_chat_turn: None,
            run_bench: None,
            pass_new: None,
            pass_begin: None,
            pass_end: None,
            set_other_passes: None,
            set_turn_budget: None,
            pass_release: None,
        }
    }
}

/// ABI-compatible SHA-256 context matching CommonCrypto's `CC_SHA256_CTX`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CcSha256Ctx {
    /// Cumulative hashed bit count words.
    pub count: [u32; 2],
    /// Running SHA-256 state words.
    pub hash: [u32; 8],
    /// Pending 64-byte message block words.
    pub wbuf: [u32; 16],
}

/// Inputs that determine a model's 32-byte saved-state identity digest.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StateIdentity {
    /// Model family name string.
    pub family: *const c_char,
    /// Version of the family's saved state layout.
    pub state_version: c_int,
    /// Checkpoint directory path string.
    pub dir: *const c_char,
    /// Optional tag replacing weights and GGUF experts in the digest, or null.
    pub state_tag: *const c_char,
    /// Non-zero when the model family accepts GGUF experts.
    pub takes_experts: c_int,
    /// Optional path to GGUF experts replacing the checkpoint's experts, or null.
    pub experts: *const c_char,
    /// Pointer to `settings_count` settings affecting state layout, in fixed order.
    pub settings: *const i64,
    /// Number of entries in `settings`.
    pub settings_count: c_int,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<StateRegion>() == 40);
    assert!(offset_of!(StateRegion, data) == 0);
    assert!(offset_of!(StateRegion, unit) == 8);
    assert!(offset_of!(StateRegion, ratio) == 12);
    assert!(offset_of!(StateRegion, guard) == 16);
    assert!(offset_of!(StateRegion, lag) == 20);
    assert!(offset_of!(StateRegion, page_rows) == 24);
    assert!(offset_of!(StateRegion, page_offset) == 32);
    assert!(size_of::<SnapshotPart>() == 16);
    assert!(offset_of!(SnapshotPart, data) == 0);
    assert!(offset_of!(SnapshotPart, bytes) == 8);
    assert!(size_of::<StateIdentity>() == 64);
    assert!(offset_of!(StateIdentity, family) == 0);
    assert!(offset_of!(StateIdentity, state_version) == 8);
    assert!(offset_of!(StateIdentity, dir) == 16);
    assert!(offset_of!(StateIdentity, state_tag) == 24);
    assert!(offset_of!(StateIdentity, takes_experts) == 32);
    assert!(offset_of!(StateIdentity, experts) == 40);
    assert!(offset_of!(StateIdentity, settings) == 48);
    assert!(offset_of!(StateIdentity, settings_count) == 56);
    assert!(size_of::<CcSha256Ctx>() == 104);
    assert!(offset_of!(ModelOps, family) == 0);
    assert!(offset_of!(ModelOps, snapshot_free) == 192);
    assert!(offset_of!(ModelOps, snapshot_logits) == 208);
    assert!(offset_of!(ModelOps, state_version) == 216);
    assert!(offset_of!(ModelOps, write_state_regions) == 224);
    assert!(offset_of!(ModelOps, write_snapshot_parts) == 232);
    assert!(offset_of!(ModelOps, snapshot_new_empty) == 240);
    assert!(size_of::<ModelOps>() == 488);
};

unsafe extern "C" {
    /// Initializes a CommonCrypto SHA-256 context.
    fn CC_SHA256_Init(c: *mut CcSha256Ctx) -> c_int;
    /// Feeds `len` bytes at `data` into a CommonCrypto SHA-256 context.
    fn CC_SHA256_Update(c: *mut CcSha256Ctx, data: *const c_void, len: u32) -> c_int;
    /// Writes the 32-byte digest into `md` and finalizes `c`.
    fn CC_SHA256_Final(md: *mut u8, c: *mut CcSha256Ctx) -> c_int;
}

/// Owned 16 KiB-aligned byte buffer for uncached header and block I/O.
struct AlignedBuf {
    /// Non-null pointer aligned to `ALIGN`.
    ptr: NonNull<u8>,
    /// Allocated byte length.
    len: usize,
}

impl AlignedBuf {
    /// Allocates `len` zeroed bytes aligned to `ALIGN`, or returns `None` on failure.
    fn zeroed(len: usize) -> Option<Self> {
        let layout = Layout::from_size_align(len.max(1), ALIGN as usize).ok()?;
        // SAFETY: `layout` has non-zero size and power-of-two sector alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        NonNull::new(raw).map(|ptr| Self { ptr, len })
    }

    /// Allocates `len` uninitialized bytes aligned to `ALIGN`, or returns `None` on failure.
    fn uninit(len: usize) -> Option<Self> {
        let layout = Layout::from_size_align(len.max(1), ALIGN as usize).ok()?;
        // SAFETY: `layout` has non-zero size and power-of-two sector alignment.
        let raw = unsafe { alloc(layout) };
        NonNull::new(raw).map(|ptr| Self { ptr, len })
    }

    /// Returns the immutable base pointer.
    const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns the mutable base pointer.
    const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Borrows an initialized buffer as an immutable byte slice.
    ///
    /// # Safety
    /// All `self.len` bytes must have been initialized.
    unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: Caller guarantees initialization of `self.len` bytes.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Borrows an initialized buffer as a mutable byte slice.
    ///
    /// # Safety
    /// All `self.len` bytes must have been initialized.
    unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Caller guarantees initialization of `self.len` bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Ok(layout) = Layout::from_size_align(self.len.max(1), ALIGN as usize) {
            // SAFETY: Matches the exact allocation layout from `zeroed` or `uninit`.
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

/// Returns the number of immutable rows in `r` before `positions`.
pub const fn region_stable(r: &StateRegion, positions: c_int) -> i64 {
    if positions < r.lag as c_int {
        0
    } else {
        ((positions - r.lag as c_int) as u32 / r.ratio) as i64
    }
}

/// Returns the total number of stored rows in `r` at `positions`, including guard rows.
pub const fn region_rows(r: &StateRegion, positions: c_int) -> i64 {
    if positions < r.lag as c_int {
        0
    } else {
        region_stable(r, positions) + r.guard as i64
    }
}

/// Rounds `n` up to a multiple of `ALIGN` (16 KiB).
const fn aligned(n: u64) -> usize {
    AlignedIoBytes::round_up_sector(LogicalBytes::new(n)).get() as usize
}

/// Hardware-accelerated ARMv8 CRC32C over an inverted running `crc`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
fn crc32c_aarch64(mut crc: u32, bytes: &[u8]) -> u32 {
    let (chunks, rem) = bytes.as_chunks::<{ size_of::<u64>() }>();
    for &raw in chunks {
        crc = core::arch::aarch64::__crc32cd(crc, u64::from_le_bytes(raw));
    }
    for &b in rem {
        crc = core::arch::aarch64::__crc32cb(crc, b);
    }
    crc
}

/// Software Castagnoli CRC32C over an inverted running `crc`.
fn crc32c_soft(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32C_POLY & mask);
        }
    }
    crc
}

/// Continues a CRC32C (Castagnoli) checksum over `bytes`.
fn crc32c_slice(crc: u32, bytes: &[u8]) -> u32 {
    let init = !crc;
    #[cfg(target_arch = "aarch64")]
    let out = if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: Runtime feature check confirmed ARMv8 CRC support.
        unsafe { crc32c_aarch64(init, bytes) }
    } else {
        crc32c_soft(init, bytes)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let out = crc32c_soft(init, bytes);
    !out
}

/// Continues CRC32C (Castagnoli) over `n` bytes starting at `data`.
///
/// # Safety
/// When `n > 0`, `data` must point to at least `n` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crc32c(crc: u32, data: *const c_void, n: usize) -> u32 {
    if n == 0 {
        return crc;
    }
    // SAFETY: Caller guarantees `data` holds `n` readable bytes.
    let bytes = unsafe { core::slice::from_raw_parts(data.cast::<u8>(), n) };
    crc32c_slice(crc, bytes)
}

/// Writes exact `n` bytes from `ptr` to `fd` at offset `at`, retrying `EINTR`.
///
/// # Safety
/// `ptr` must point to at least `n` readable bytes.
unsafe fn write_all(fd: c_int, ptr: *const u8, n: usize, at: libc::off_t) -> bool {
    let mut done = 0usize;
    while done < n {
        // SAFETY: `ptr` has `n` readable bytes and `done < n`.
        let w = unsafe {
            libc::pwrite(
                fd,
                ptr.add(done).cast::<c_void>(),
                n - done,
                at + done as libc::off_t,
            )
        };
        if w < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if w <= 0 {
            return false;
        }
        done += w as usize;
    }
    true
}

/// Reads exact `n` bytes from `fd` at offset `at` into `ptr`, retrying `EINTR`.
///
/// # Safety
/// `ptr` must point to at least `n` writable bytes.
unsafe fn read_all(fd: c_int, ptr: *mut u8, n: usize, at: libc::off_t) -> bool {
    let mut done = 0usize;
    while done < n {
        // SAFETY: `ptr` has `n` writable bytes and `done < n`.
        let r = unsafe {
            libc::pread(
                fd,
                ptr.add(done).cast::<c_void>(),
                n - done,
                at + done as libc::off_t,
            )
        };
        if r < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if r <= 0 {
            return false;
        }
        done += r as usize;
    }
    true
}

/// Encodes little-endian `v` into `buf[at..at + 4]`.
fn put32(buf: &mut [u8], at: usize, v: u32) {
    buf[at..at + size_of::<u32>()].copy_from_slice(&v.to_le_bytes());
}

/// Encodes little-endian `v` into `buf[at..at + 8]`.
fn put64(buf: &mut [u8], at: usize, v: u64) {
    buf[at..at + size_of::<u64>()].copy_from_slice(&v.to_le_bytes());
}

/// Decodes little-endian `u32` from `buf[at..at + 4]`.
fn get32(buf: &[u8], at: usize) -> u32 {
    let mut raw = [0u8; size_of::<u32>()];
    raw.copy_from_slice(&buf[at..at + size_of::<u32>()]);
    u32::from_le_bytes(raw)
}

/// Decodes little-endian `u64` from `buf[at..at + 8]`.
fn get64(buf: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; size_of::<u64>()];
    raw.copy_from_slice(&buf[at..at + size_of::<u64>()]);
    u64::from_le_bytes(raw)
}

/// One 4 MiB (or shorter trailing) payload block transferred by a worker.
struct Block {
    /// Target or source file descriptor.
    fd: c_int,
    /// Aligned byte offset in the file.
    at: libc::off_t,
    /// Unpadded payload byte length.
    len: u32,
    /// Expected block CRC32C when reading.
    crc: u32,
    /// Inclusive lower byte bound copied into a region after CRC verification.
    lo: u32,
    /// Exclusive upper byte bound copied into a region after CRC verification.
    hi: u32,
    /// Region descriptor for state-part blocks, or null for snapshot streams.
    region: *const StateRegion,
    /// Logical byte offset from row 0 in `region`.
    region_off: u64,
    /// Byte offset inside the concatenated snapshot stream.
    stream: u64,
}

/// Shared worker job parameters executed across `WORKERS` parallel indices.
struct Job<'a> {
    /// Block descriptors in transfer order.
    blocks: &'a [Block],
    /// Computed CRC32C output slots when writing (one per block).
    out_crcs: &'a [AtomicU32],
    /// True for writes, false for verified reads.
    writing: bool,
    /// Snapshot parts referenced when `block.region` is null.
    parts: &'a [SnapshotPart],
    /// Sticky failure flag set by any worker on error, mismatch, or abort.
    failed: AtomicBool,
}

// SAFETY: Workers touch disjoint block indices, disjoint region/stream byte ranges, and atomics.
unsafe impl Sync for Job<'_> {}

/// Copies `len` bytes between `buf` and `region` starting at logical offset `off`.
///
/// When `put` is true, copies from `buf` into `region`; otherwise copies from `region` into `buf`.
///
/// # Safety
/// `region` and its backing flat or paged memory must cover `off..off + len`, and `buf` must cover
/// `len` bytes without aliasing `region`.
unsafe fn region_copy_bytes(
    region: &StateRegion,
    mut off: u64,
    mut buf: *mut u8,
    mut len: usize,
    put: bool,
) {
    if region.page_rows == 0 {
        // SAFETY: Flat region backing storage covers `off..off + len`.
        unsafe {
            let base = region.data.cast::<u8>().add(off as usize);
            if put {
                ptr::copy_nonoverlapping(buf, base, len);
            } else {
                ptr::copy_nonoverlapping(base, buf, len);
            }
        }
        return;
    }
    let pages = region.data.cast::<*mut c_void>();
    let page_bytes = u64::from(region.page_rows) * u64::from(region.unit);
    while len > 0 {
        let page_idx = (off / page_bytes) as usize;
        let in_page = (off % page_bytes) as usize;
        let take = ((page_bytes as usize) - in_page).min(len);
        // SAFETY: `pages[page_idx]` covers `page_offset + page_bytes`.
        unsafe {
            let page_ptr = (*pages.add(page_idx))
                .cast::<u8>()
                .add(region.page_offset + in_page);
            if put {
                ptr::copy_nonoverlapping(buf, page_ptr, take);
            } else {
                ptr::copy_nonoverlapping(page_ptr, buf, take);
            }
            buf = buf.add(take);
        }
        off += take as u64;
        len -= take;
    }
}

/// Copies `len` bytes between `buf` and concatenated `parts` starting at stream offset `at`.
///
/// When `put` is true, copies from `buf` into `parts`; otherwise copies from `parts` into `buf`.
///
/// # Safety
/// Every part covered by `at..at + len` must point to valid memory of `part.bytes` length, and
/// `buf` must cover `len` bytes without aliasing any part.
unsafe fn stream_copy(
    parts: &[SnapshotPart],
    mut at: u64,
    mut buf: *mut u8,
    mut len: usize,
    put: bool,
) {
    let mut base = 0u64;
    for part in parts {
        if len == 0 {
            break;
        }
        let part_len = part.bytes as u64;
        if at < base + part_len {
            let off = (at - base) as usize;
            let take = (part.bytes - off).min(len);
            // SAFETY: `part.data` covers `part.bytes`, and `off + take <= part.bytes`.
            unsafe {
                let target = part.data.cast::<u8>().add(off);
                if put {
                    ptr::copy_nonoverlapping(buf, target, take);
                } else {
                    ptr::copy_nonoverlapping(target, buf, take);
                }
                buf = buf.add(take);
            }
            at += take as u64;
            len -= take;
        }
        base += part_len;
    }
}

/// Runs all blocks in `job` across `WORKERS` parallel threads and returns whether all succeeded.
fn run_job(job: &Job<'_>) -> bool {
    if job.blocks.is_empty() {
        return true;
    }
    parallel_for(WORKERS, ThreadsPriority::Initiated, |w| {
        let Some(mut buf) = AlignedBuf::uninit(BLOCK as usize) else {
            job.failed.store(true, Ordering::Relaxed);
            return;
        };
        let buf_ptr = buf.as_mut_ptr();
        let mut i = w;
        while i < job.blocks.len() && !job.failed.load(Ordering::Relaxed) {
            let b = &job.blocks[i];
            let len = b.len as usize;
            let span = aligned(u64::from(b.len));
            if job.writing {
                if shutdown_request_count() >= STOP_ABORT_REQUESTS {
                    job.failed.store(true, Ordering::Relaxed);
                    break;
                }
                // SAFETY: `b` addresses valid disjoint source bytes and `buf_ptr` holds `BLOCK` bytes.
                unsafe {
                    if !b.region.is_null() {
                        region_copy_bytes(&*b.region, b.region_off, buf_ptr, len, false);
                    } else {
                        stream_copy(job.parts, b.stream, buf_ptr, len, false);
                    }
                    ptr::write_bytes(buf_ptr.add(len), 0, span - len);
                    let payload = core::slice::from_raw_parts(buf_ptr, len);
                    let crc = crc32c_slice(0, payload);
                    job.out_crcs[i].store(crc, Ordering::Relaxed);
                    if !write_all(b.fd, buf_ptr, span, b.at) {
                        job.failed.store(true, Ordering::Relaxed);
                    }
                }
            } else {
                // SAFETY: `buf_ptr` holds `BLOCK >= span` bytes and destination ranges are disjoint.
                unsafe {
                    if !read_all(b.fd, buf_ptr, span, b.at) {
                        job.failed.store(true, Ordering::Relaxed);
                        break;
                    }
                    let payload = core::slice::from_raw_parts(buf_ptr, len);
                    if crc32c_slice(0, payload) != b.crc {
                        job.failed.store(true, Ordering::Relaxed);
                        break;
                    }
                    if !b.region.is_null() {
                        let copy_len = (b.hi - b.lo) as usize;
                        region_copy_bytes(
                            &*b.region,
                            b.region_off + u64::from(b.lo),
                            buf_ptr.add(b.lo as usize),
                            copy_len,
                            true,
                        );
                    } else {
                        stream_copy(job.parts, b.stream, buf_ptr, len, true);
                    }
                }
            }
            i += WORKERS;
        }
    });
    !job.failed.load(Ordering::Relaxed)
}

/// Stamps the header CRC32C at `crc_at` and writes the full aligned header at byte 0 of `fd`.
fn write_header(fd: c_int, header: &mut AlignedBuf, crc_at: usize) -> bool {
    // SAFETY: Callers allocate headers with `AlignedBuf::zeroed`.
    let bytes = unsafe { header.as_mut_slice() };
    put32(bytes, crc_at, 0);
    let crc = crc32c_slice(0, bytes);
    put32(bytes, crc_at, crc);
    // SAFETY: `header` holds `header.len` initialized readable bytes.
    unsafe { write_all(fd, header.as_ptr(), header.len, 0) }
}

/// Reads and verifies an aligned file header with expected `magic`, version, size, and CRC32C.
fn read_header(fd: c_int, magic: [u8; 8], size_at: usize, crc_at: usize) -> Option<AlignedBuf> {
    let first_span = ALIGN as usize;
    let mut header = AlignedBuf::zeroed(first_span)?;
    // SAFETY: `header` holds `first_span` writable bytes.
    if !unsafe { read_all(fd, header.as_mut_ptr(), first_span, 0) } {
        return None;
    }
    // SAFETY: `header` was just populated by `read_all`.
    let (magic_ok, version_ok, total_bytes) = unsafe {
        let s = header.as_slice();
        (
            s[..magic.len()] == magic,
            get32(s, magic.len()) == VERSION,
            get32(s, size_at) as usize,
        )
    };
    if !magic_ok
        || !version_ok
        || total_bytes < first_span
        || (total_bytes as u64) > HEADER_MAX
        || !total_bytes.is_multiple_of(first_span)
    {
        return None;
    }
    if total_bytes > first_span {
        let mut full = AlignedBuf::zeroed(total_bytes)?;
        // SAFETY: `full` holds `total_bytes` writable bytes.
        if !unsafe { read_all(fd, full.as_mut_ptr(), total_bytes, 0) } {
            return None;
        }
        header = full;
    }
    // SAFETY: Full header was filled by `read_all`.
    let s = unsafe { header.as_mut_slice() };
    let stored_crc = get32(s, crc_at);
    put32(s, crc_at, 0);
    if crc32c_slice(0, s) != stored_crc {
        return None;
    }
    Some(header)
}

/// Writes one saved state part covering rows from `from` through `to` to `fd`.
///
/// With `fd < 0`, writes nothing and returns the byte count the file would occupy. Returns `-1`
/// on invalid arguments, write failure, or a second shutdown request.
///
/// # Safety
/// `ops` must point to a valid `ModelOps`, and `s` must be valid for `ops.write_state_regions`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn state_file_write(
    ops: *const ModelOps,
    s: *mut ModelState,
    from: c_int,
    to: c_int,
    fd: c_int,
) -> i64 {
    if ops.is_null() || from < 0 || to < from {
        return -1;
    }
    // SAFETY: Non-null `ops` validated above.
    let Some(write_regions) = (unsafe { (*ops).write_state_regions }) else {
        return -1;
    };
    let mut regions = [StateRegion::default(); STATE_REGIONS_MAX];
    // SAFETY: `regions` holds `STATE_REGIONS_MAX` writable descriptors.
    let n_raw = unsafe { write_regions(s, 0, to, 0, regions.as_mut_ptr()) };
    if n_raw < 0 || (n_raw as usize) > STATE_REGIONS_MAX {
        return -1;
    }
    let n = n_raw as usize;
    let mut first = [0i64; STATE_REGIONS_MAX];
    let mut rows = [0i64; STATE_REGIONS_MAX];
    let mut first_block = [0u32; STATE_REGIONS_MAX];
    let mut total_blocks = 0u64;
    for i in 0..n {
        first[i] = region_stable(&regions[i], from);
        rows[i] = region_rows(&regions[i], to) - first[i];
        first_block[i] = total_blocks as u32;
        total_blocks += ((rows[i] as u64) * u64::from(regions[i].unit)).div_ceil(BLOCK);
    }
    let header_len = aligned(ROWS_FIXED + ROWS_REGION * (n as u64) + 4 * total_blocks);
    if (header_len as u64) > HEADER_MAX {
        return -1;
    }
    if fd < 0 {
        let mut size = header_len as u64;
        for i in 0..n {
            size += aligned((rows[i] as u64) * u64::from(regions[i].unit)) as u64;
        }
        return size as i64;
    }

    let mut header = AlignedBuf::zeroed(header_len)
        .unwrap_or_else(|| die_msg("out of memory for a saved state's header"));
    let mut blocks = Vec::with_capacity(total_blocks as usize);
    let mut at = header_len as u64;
    {
        // SAFETY: `header` was zero-initialized to `header_len`.
        let h = unsafe { header.as_mut_slice() };
        for i in 0..n {
            let bytes = (rows[i] as u64) * u64::from(regions[i].unit);
            let base_off = (first[i] as u64) * u64::from(regions[i].unit);
            let off = ROWS_FIXED as usize + (ROWS_REGION as usize) * i;
            put32(h, off, regions[i].unit);
            put32(h, off + 4, regions[i].ratio);
            put32(h, off + 8, regions[i].guard);
            put32(h, off + 12, regions[i].lag);
            put32(h, off + 16, first_block[i]);
            put64(h, off + 24, first[i] as u64);
            put64(h, off + 32, rows[i] as u64);
            put64(h, off + 40, at);
            let mut o = 0u64;
            while o < bytes {
                blocks.push(Block {
                    fd,
                    at: (at + o) as libc::off_t,
                    len: (bytes - o).min(BLOCK) as u32,
                    crc: 0,
                    lo: 0,
                    hi: 0,
                    region: &raw const regions[i],
                    region_off: base_off + o,
                    stream: 0,
                });
                o += BLOCK;
            }
            at += aligned(bytes) as u64;
        }
    }

    // SAFETY: `fd` is a valid caller-supplied open descriptor.
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
    }
    let out_crcs: Vec<AtomicU32> = (0..blocks.len()).map(|_| AtomicU32::new(0)).collect();
    let job = Job {
        blocks: &blocks,
        out_crcs: &out_crcs,
        writing: true,
        parts: &[],
        failed: AtomicBool::new(false),
    };
    if !run_job(&job) {
        return -1;
    }
    {
        // SAFETY: `header` is zero-initialized and covers `header_len`.
        let h = unsafe { header.as_mut_slice() };
        h[..ROWS_MAGIC.len()].copy_from_slice(&ROWS_MAGIC);
        put32(h, 8, VERSION);
        put32(h, HEADER_SIZE_AT, header_len as u32);
        put32(h, 16, from as u32);
        put32(h, 20, to as u32);
        put32(h, 24, n as u32);
        put32(h, 28, total_blocks as u32);
        let crc_base = ROWS_FIXED as usize + (ROWS_REGION as usize) * n;
        for (i, slot) in out_crcs.iter().enumerate() {
            put32(h, crc_base + 4 * i, slot.load(Ordering::Relaxed));
        }
    }
    if write_header(fd, &mut header, ROWS_CRC_AT) {
        at as i64
    } else {
        -1
    }
}

/// Validated metadata for one saved state part file during restore.
struct Part {
    /// Open descriptor for this part file.
    fd: c_int,
    /// Starting token position recorded in the part header.
    from: c_int,
    /// Ending token position recorded in the part header.
    to: c_int,
    /// Verified aligned header bytes.
    header: AlignedBuf,
    /// Region count declared in the part header.
    regions: usize,
    /// Block count declared in the part header.
    blocks: u32,
}

impl Part {
    /// Returns the 48-byte header slice describing region `index`.
    fn region_slice(&self, index: usize) -> &[u8] {
        let start = ROWS_FIXED as usize + (ROWS_REGION as usize) * index;
        // SAFETY: `self.header` was fully initialized and verified by `read_header`.
        let s = unsafe { self.header.as_slice() };
        &s[start..start + ROWS_REGION as usize]
    }

    /// Returns the stored CRC32C for block `block_index` given total region count `regions`.
    fn block_crc(&self, regions: usize, block_index: usize) -> u32 {
        let base = ROWS_FIXED as usize + (ROWS_REGION as usize) * regions;
        // SAFETY: `self.header` was fully initialized and verified by `read_header`.
        let s = unsafe { self.header.as_slice() };
        get32(s, base + 4 * block_index)
    }
}

/// Restores rows in `[keep, positions)` into `s` from ordered part descriptors `fds[..count]`.
///
/// Rows strictly before the stable row boundary of `keep` remain untouched in `s`. Returns `0` on
/// success or `-1` when any part is short, corrupt, out of order, differently shaped, or leaves a
/// gap.
///
/// # Safety
/// `ops` must point to a valid `ModelOps`, `s` must be valid for `ops.write_state_regions`, and
/// `fds` must point to `count` open file descriptors when `count > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn state_file_read_from(
    ops: *const ModelOps,
    s: *mut ModelState,
    keep: c_int,
    positions: c_int,
    fds: *const c_int,
    count: c_int,
) -> c_int {
    if ops.is_null()
        || fds.is_null()
        || !(1..=PARTS_MAX).contains(&count)
        || positions < 0
        || keep < 0
        || keep > positions
    {
        return -1;
    }
    // SAFETY: Non-null `ops` validated above.
    let Some(write_regions) = (unsafe { (*ops).write_state_regions }) else {
        return -1;
    };
    let part_count = count as usize;
    let mut parts = Vec::with_capacity(part_count);
    for j in 0..part_count {
        // SAFETY: `j < part_count` is within `fds`.
        let fd = unsafe { *fds.add(j) };
        let Some(header) = read_header(fd, ROWS_MAGIC, HEADER_SIZE_AT, ROWS_CRC_AT) else {
            return -1;
        };
        // SAFETY: `header` was fully initialized and verified.
        let (from, to, regions_raw, blocks) = unsafe {
            let h = header.as_slice();
            (
                get32(h, 16) as c_int,
                get32(h, 20) as c_int,
                get32(h, 24) as c_int,
                get32(h, 28),
            )
        };
        if regions_raw < 0
            || (regions_raw as usize) > STATE_REGIONS_MAX
            || from < 0
            || to < from
            || ROWS_FIXED + ROWS_REGION * (regions_raw as u64) + 4 * u64::from(blocks)
                > header.len as u64
        {
            return -1;
        }
        let prev_ok = if j > 0 {
            let prev: &Part = &parts[j - 1];
            from <= prev.to
        } else {
            from == 0
        };
        if !prev_ok {
            return -1;
        }
        // SAFETY: `fd` is a valid caller-supplied open descriptor.
        unsafe {
            libc::fcntl(fd, libc::F_NOCACHE, 1);
        }
        parts.push(Part {
            fd,
            from,
            to,
            header,
            regions: regions_raw as usize,
            blocks,
        });
    }
    if positions > parts[part_count - 1].to {
        return -1;
    }

    let mut regions = [StateRegion::default(); STATE_REGIONS_MAX];
    // SAFETY: `regions` holds `STATE_REGIONS_MAX` writable descriptors.
    let n_raw = unsafe { write_regions(s, keep, positions, 1, regions.as_mut_ptr()) };
    if n_raw < 0 || (n_raw as usize) > STATE_REGIONS_MAX {
        return -1;
    }
    let n = n_raw as usize;

    let mut need_from = [0i64; STATE_REGIONS_MAX];
    let mut covered = [0i64; STATE_REGIONS_MAX];
    for i in 0..n {
        need_from[i] = if keep > 0 {
            region_stable(&regions[i], keep)
        } else {
            0
        };
        covered[i] = region_rows(&regions[i], positions);
    }

    for part in &parts {
        if part.regions != n {
            return -1;
        }
        for (i, region) in regions[..n].iter().enumerate() {
            let e = part.region_slice(i);
            let expect_first = region_stable(region, part.from);
            let expect_rows = region_rows(region, part.to) - expect_first;
            if get32(e, 0) != region.unit
                || get32(e, 4) != region.ratio
                || get32(e, 8) != region.guard
                || get32(e, 12) != region.lag
                || (get64(e, 24) as i64) != expect_first
                || (get64(e, 32) as i64) != expect_rows
            {
                return -1;
            }
        }
    }

    let mut blocks = Vec::new();
    for part in parts.iter().rev() {
        for (i, region) in regions[..n].iter().enumerate() {
            let e = part.region_slice(i);
            let first = get64(e, 24) as i64;
            let rows = get64(e, 32) as i64;
            if covered[i] <= need_from[i] || covered[i] <= first {
                continue;
            }
            if first + rows < covered[i] {
                return -1;
            }
            let row_lo = first.max(need_from[i]);
            let unit = u64::from(region.unit);
            let lo_byte = ((row_lo - first) as u64) * unit;
            let hi_byte = ((covered[i] - first) as u64) * unit;
            let bytes = (rows as u64) * unit;
            let at = get64(e, 40);
            let first_blk = get32(e, 16);
            if u64::from(first_blk) + bytes.div_ceil(BLOCK) > u64::from(part.blocks) {
                return -1;
            }
            let first_off = (lo_byte / BLOCK) * BLOCK;
            let mut o = first_off;
            while o < hi_byte {
                let len = (bytes - o).min(BLOCK) as u32;
                let lo = if o < lo_byte { (lo_byte - o) as u32 } else { 0 };
                let hi = (hi_byte - o).min(u64::from(len)) as u32;
                let blk_idx = first_blk as usize + (o / BLOCK) as usize;
                blocks.push(Block {
                    fd: part.fd,
                    at: (at + o) as libc::off_t,
                    len,
                    crc: part.block_crc(n, blk_idx),
                    lo,
                    hi,
                    region: &raw const regions[i],
                    region_off: (first as u64) * unit + o,
                    stream: 0,
                });
                o += BLOCK;
            }
            covered[i] = row_lo;
        }
    }
    for i in 0..n {
        if covered[i] > need_from[i] {
            return -1;
        }
    }

    let job = Job {
        blocks: &blocks,
        out_crcs: &[],
        writing: false,
        parts: &[],
        failed: AtomicBool::new(false),
    };
    if run_job(&job) { 0 } else { -1 }
}

/// Restores all rows before `positions` into `s` from ordered part descriptors `fds[..count]`.
///
/// # Safety
/// `ops` must point to a valid `ModelOps`, `s` must be valid for `ops.write_state_regions`, and
/// `fds` must point to `count` open file descriptors when `count > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn state_file_read(
    ops: *const ModelOps,
    s: *mut ModelState,
    positions: c_int,
    fds: *const c_int,
    count: c_int,
) -> c_int {
    // SAFETY: Forwards caller-validated arguments with `keep = 0`.
    unsafe { state_file_read_from(ops, s, 0, positions, fds, count) }
}

/// Sums the byte lengths of all snapshot parts in `parts`.
fn parts_bytes(parts: &[SnapshotPart]) -> u64 {
    parts.iter().map(|p| p.bytes as u64).sum()
}

/// Writes snapshot `x` (or `s`'s rolling rows at `pos` when `x` is null) to `fd`.
///
/// With `fd < 0`, writes nothing and returns the byte count the file would occupy. Returns `-1` on
/// error or a second shutdown request.
///
/// # Safety
/// `ops` must point to a valid `ModelOps`, and `x` or `s` must be valid for `ops.write_snapshot_parts`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn snapshot_file_write(
    ops: *const ModelOps,
    x: *mut ModelSnapshot,
    s: *mut ModelState,
    pos: c_int,
    fd: c_int,
) -> i64 {
    if ops.is_null() {
        return -1;
    }
    // SAFETY: Non-null `ops` validated above.
    let (write_parts, snapshot_logits) =
        unsafe { ((*ops).write_snapshot_parts, (*ops).snapshot_logits) };
    let Some(write_parts) = write_parts else {
        return -1;
    };
    let mut parts = [SnapshotPart::default(); SNAPSHOT_PARTS_MAX];
    let mut meta = [0i32; SNAPSHOT_META_MAX];
    let mut nmeta: c_int = 0;
    // SAFETY: Output arrays match the documented maximum sizes.
    let n_raw = unsafe {
        write_parts(
            x,
            s,
            pos,
            parts.as_mut_ptr(),
            meta.as_mut_ptr(),
            &raw mut nmeta,
        )
    };
    if n_raw < 0
        || (n_raw as usize) > SNAPSHOT_PARTS_MAX
        || nmeta < 0
        || (nmeta as usize) > SNAPSHOT_META_MAX
    {
        return -1;
    }
    let n = n_raw as usize;
    let total = parts_bytes(&parts[..n]);
    let total_blocks = total.div_ceil(BLOCK);
    let header_len = aligned(SNAP_FIXED + 4 * total_blocks);
    if (header_len as u64) > HEADER_MAX {
        return -1;
    }
    let total_file_bytes = (header_len as u64) + (aligned(total) as u64);
    if fd < 0 {
        return total_file_bytes as i64;
    }

    let mut header = AlignedBuf::zeroed(header_len)
        .unwrap_or_else(|| die_msg("out of memory for a snapshot's header"));
    let mut blocks = Vec::with_capacity(total_blocks as usize);
    for i in 0..total_blocks {
        let off = i * BLOCK;
        blocks.push(Block {
            fd,
            at: (header_len as u64 + off) as libc::off_t,
            len: (total - off).min(BLOCK) as u32,
            crc: 0,
            lo: 0,
            hi: 0,
            region: ptr::null(),
            region_off: 0,
            stream: off,
        });
    }

    // SAFETY: `fd` is a valid caller-supplied open descriptor.
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
    }
    let out_crcs: Vec<AtomicU32> = (0..blocks.len()).map(|_| AtomicU32::new(0)).collect();
    let job = Job {
        blocks: &blocks,
        out_crcs: &out_crcs,
        writing: true,
        parts: &parts[..n],
        failed: AtomicBool::new(false),
    };
    if !run_job(&job) {
        return -1;
    }

    let has_logits = if !x.is_null()
        && let Some(get_logits) = snapshot_logits
    {
        // SAFETY: Non-null `x` is valid per caller contract.
        u32::from(!unsafe { get_logits(x) }.is_null())
    } else {
        0
    };
    {
        // SAFETY: `header` is zero-initialized and covers `header_len`.
        let h = unsafe { header.as_mut_slice() };
        h[..SNAP_MAGIC.len()].copy_from_slice(&SNAP_MAGIC);
        put32(h, 8, VERSION);
        put32(h, HEADER_SIZE_AT, header_len as u32);
        put64(h, 16, total);
        put32(h, 24, nmeta as u32);
        put32(h, 28, has_logits);
        for (i, &val) in meta[..nmeta as usize].iter().enumerate() {
            put32(h, 32 + 4 * i, val as u32);
        }
        put32(h, 64, total_blocks as u32);
        for (i, slot) in out_crcs.iter().enumerate() {
            put32(h, SNAP_FIXED as usize + 4 * i, slot.load(Ordering::Relaxed));
        }
    }
    if write_header(fd, &mut header, SNAP_CRC_AT) {
        total_file_bytes as i64
    } else {
        -1
    }
}

/// Reads and verifies a snapshot from `fd`, returning null on short, corrupt, or mismatched input.
///
/// # Safety
/// `ops` must point to a valid `ModelOps` whose snapshot callbacks match the model family.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn snapshot_file_read(ops: *const ModelOps, fd: c_int) -> *mut ModelSnapshot {
    if ops.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: Non-null `ops` validated above.
    let (new_empty, write_parts, free_snap) = unsafe {
        (
            (*ops).snapshot_new_empty,
            (*ops).write_snapshot_parts,
            (*ops).snapshot_free,
        )
    };
    let (Some(new_empty), Some(write_parts)) = (new_empty, write_parts) else {
        return ptr::null_mut();
    };
    let Some(header) = read_header(fd, SNAP_MAGIC, HEADER_SIZE_AT, SNAP_CRC_AT) else {
        return ptr::null_mut();
    };
    // SAFETY: `header` was fully initialized and verified.
    let (total, total_blocks, nmeta, logits_raw, meta) = unsafe {
        let h = header.as_slice();
        let total = get64(h, 16);
        let total_blocks = u64::from(get32(h, 64));
        let nmeta = get32(h, 24) as c_int;
        let logits_raw = get32(h, 28);
        let mut meta = [0i32; SNAPSHOT_META_MAX];
        if (0..=SNAPSHOT_META_MAX as c_int).contains(&nmeta) {
            for (i, slot) in meta[..nmeta as usize].iter_mut().enumerate() {
                *slot = get32(h, 32 + 4 * i) as i32;
            }
        }
        (total, total_blocks, nmeta, logits_raw, meta)
    };
    if !(0..=SNAPSHOT_META_MAX as c_int).contains(&nmeta)
        || logits_raw > 1
        || total_blocks != total.div_ceil(BLOCK)
        || SNAP_FIXED + 4 * total_blocks > header.len as u64
    {
        return ptr::null_mut();
    }
    // SAFETY: `meta` holds `nmeta` initialized entries.
    let snap = unsafe { new_empty(meta.as_ptr(), nmeta, logits_raw as c_int) };
    if snap.is_null() {
        return ptr::null_mut();
    }

    let mut parts = [SnapshotPart::default(); SNAPSHOT_PARTS_MAX];
    let mut again = [0i32; SNAPSHOT_META_MAX];
    let mut nagain: c_int = 0;
    // SAFETY: `snap` is live and output arrays match the documented bounds.
    let n_raw = unsafe {
        write_parts(
            snap,
            ptr::null_mut(),
            0,
            parts.as_mut_ptr(),
            again.as_mut_ptr(),
            &raw mut nagain,
        )
    };
    let shape_ok = n_raw >= 0
        && (n_raw as usize) <= SNAPSHOT_PARTS_MAX
        && parts_bytes(&parts[..n_raw as usize]) == total
        && nagain == nmeta
        && meta[..nmeta as usize] == again[..nmeta as usize];
    if !shape_ok {
        if let Some(release) = free_snap {
            // SAFETY: Releases the newly created snapshot on mismatch.
            unsafe { release(snap) };
        }
        return ptr::null_mut();
    }

    // SAFETY: `header` was fully initialized and verified.
    let h = unsafe { header.as_slice() };
    let mut blocks = Vec::with_capacity(total_blocks as usize);
    for i in 0..total_blocks {
        let off = i * BLOCK;
        blocks.push(Block {
            fd,
            at: (header.len as u64 + off) as libc::off_t,
            len: (total - off).min(BLOCK) as u32,
            crc: get32(h, SNAP_FIXED as usize + 4 * (i as usize)),
            lo: 0,
            hi: 0,
            region: ptr::null(),
            region_off: 0,
            stream: off,
        });
    }
    // SAFETY: `fd` is a valid caller-supplied open descriptor.
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
    }
    let job = Job {
        blocks: &blocks,
        out_crcs: &[],
        writing: false,
        parts: &parts[..n_raw as usize],
        failed: AtomicBool::new(false),
    };
    if !run_job(&job) {
        if let Some(release) = free_snap {
            // SAFETY: Releases the partially populated snapshot on read/CRC failure.
            unsafe { release(snap) };
        }
        return ptr::null_mut();
    }
    snap
}

/// Feeds `bytes` into CommonCrypto SHA-256 context `h`.
///
/// # Safety
/// `h` must point to an initialized `CcSha256Ctx`.
unsafe fn sha256_update(h: *mut CcSha256Ctx, bytes: &[u8]) {
    // SAFETY: `h` is initialized and `bytes` is readable for `bytes.len()`.
    unsafe {
        let _ = CC_SHA256_Update(h, bytes.as_ptr().cast::<c_void>(), bytes.len() as u32);
    }
}

/// Feeds a little-endian 64-bit signed integer into `h`.
///
/// # Safety
/// `h` must point to an initialized `CcSha256Ctx`.
unsafe fn identity_number(h: *mut CcSha256Ctx, value: i64) {
    // SAFETY: `h` is initialized.
    unsafe {
        sha256_update(h, &value.to_le_bytes());
    }
}

/// Returns whether `name` is `config.json`, a `.safetensors` file, or a `.gguf` file.
fn is_weights_file(name: &[u8]) -> bool {
    name == CONFIG_FILE
        || (name.len() > SAFETENSORS_SUFFIX.len() && name.ends_with(SAFETENSORS_SUFFIX))
        || (name.len() > GGUF_SUFFIX.len() && name.ends_with(GGUF_SUFFIX))
}

/// Hashes `name` (with trailing NUL), file size (`u64::MAX` when unreadable), and first/last 64 KiB.
///
/// # Safety
/// `h` must point to an initialized `CcSha256Ctx`.
unsafe fn identity_file(h: *mut CcSha256Ctx, path: &CStr, name: &[u8]) {
    let mut name_with_nul = Vec::with_capacity(name.len() + 1);
    name_with_nul.extend_from_slice(name);
    name_with_nul.push(0);
    // SAFETY: `h` is initialized.
    unsafe {
        sha256_update(h, &name_with_nul);
    }
    // SAFETY: `path` is a valid NUL-terminated path string.
    let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize.
    let mut st: libc::stat = unsafe { core::mem::zeroed() };
    let size = if fd >= 0 && unsafe { libc::fstat(fd, &raw mut st) } == 0 {
        st.st_size as u64
    } else {
        u64::MAX
    };
    // SAFETY: `h` is initialized.
    unsafe {
        sha256_update(h, &size.to_le_bytes());
    }
    if fd < 0 {
        return;
    }
    // SAFETY: `fd` is open and closed before returning.
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
    }
    let mut buf = vec![0u8; IDENTITY_EDGE_BYTES];
    let head = size.min(IDENTITY_EDGE_BYTES as u64) as usize;
    // SAFETY: `buf` holds `IDENTITY_EDGE_BYTES >= head` writable bytes.
    if unsafe { read_all(fd, buf.as_mut_ptr(), head, 0) } {
        // SAFETY: `h` is initialized.
        unsafe {
            sha256_update(h, &buf[..head]);
        }
    }
    if size > IDENTITY_EDGE_BYTES as u64 {
        let tail = (size - IDENTITY_EDGE_BYTES as u64).min(IDENTITY_EDGE_BYTES as u64) as usize;
        // SAFETY: `buf` holds `IDENTITY_EDGE_BYTES >= tail` writable bytes.
        if unsafe {
            read_all(
                fd,
                buf.as_mut_ptr(),
                tail,
                (size - tail as u64) as libc::off_t,
            )
        } {
            // SAFETY: `h` is initialized.
            unsafe {
                sha256_update(h, &buf[..tail]);
            }
        }
    }
    // SAFETY: `fd` is owned locally and closed once.
    unsafe {
        libc::close(fd);
    }
}

/// Joins two path segments with `/` into a NUL-terminated `CString` when neither contains NUL.
fn join_bytes(left: &[u8], right: &[u8]) -> Option<CString> {
    let mut buf = Vec::with_capacity(left.len() + 1 + right.len() + 1);
    buf.extend_from_slice(left);
    if !right.is_empty() {
        if !left.is_empty() {
            buf.push(b'/');
        }
        buf.extend_from_slice(right);
    }
    CString::new(buf).ok()
}

/// Recursively collects non-dot weight file paths relative to `root` up to `IDENTITY_MAX_DEPTH`.
fn collect_weight_files(root: &[u8], rel: &[u8], out: &mut Vec<Vec<u8>>, depth: i32) {
    let Some(dir_path) = join_bytes(root, rel) else {
        return;
    };
    // SAFETY: `dir_path` is a valid NUL-terminated directory path.
    let dir = unsafe { libc::opendir(dir_path.as_ptr()) };
    if dir.is_null() {
        return;
    }
    loop {
        // SAFETY: `dir` is a live directory stream opened above.
        let entry = unsafe { libc::readdir(dir) };
        if entry.is_null() {
            break;
        }
        // SAFETY: `d_name` is a NUL-terminated filename inside the returned directory entry.
        let name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()).to_bytes() };
        if name.first() == Some(&b'.') {
            continue;
        }
        let mut sub = Vec::with_capacity(rel.len() + 1 + name.len());
        if !rel.is_empty() {
            sub.extend_from_slice(rel);
            sub.push(b'/');
        }
        sub.extend_from_slice(name);
        let Some(full) = join_bytes(root, &sub) else {
            continue;
        };
        // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize.
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        // SAFETY: `full` is a valid NUL-terminated path and `st` is writable.
        if unsafe { libc::lstat(full.as_ptr(), &raw mut st) } != 0 {
            continue;
        }
        if (st.st_mode & libc::S_IFMT) == libc::S_IFDIR {
            if depth < IDENTITY_MAX_DEPTH {
                collect_weight_files(root, &sub, out, depth + 1);
            }
            continue;
        }
        if is_weights_file(name) {
            out.push(sub);
        }
    }
    // SAFETY: `dir` is owned locally and closed once.
    unsafe {
        libc::closedir(dir);
    }
}

/// Parses a five-digit ASCII decimal shard number.
fn parse_five_digits(bytes: &[u8]) -> Option<i32> {
    if bytes.len() != 5 {
        return None;
    }
    let mut value = 0i32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        value = value * 10 + i32::from(b - b'0');
    }
    Some(value)
}

/// Returns the total shard count when `base` ends with `-DDDDD-of-DDDDD.gguf`, or `None` otherwise.
fn parse_split_gguf_total(base: &[u8]) -> Option<i32> {
    if base.len() <= GGUF_SPLIT_SUFFIX_LEN {
        return None;
    }
    let tail = &base[base.len() - GGUF_SPLIT_SUFFIX_LEN..];
    if tail[0] != b'-' || &tail[6..10] != b"-of-" || &tail[15..20] != GGUF_SUFFIX {
        return None;
    }
    let _index = parse_five_digits(&tail[1..6])?;
    let total = parse_five_digits(&tail[10..15])?;
    if total > 0 && total < GGUF_SPLIT_MAX_TOTAL {
        Some(total)
    } else {
        None
    }
}

/// Hashes all non-dot `config.json`, `.safetensors`, and `.gguf` files under `dir` into `h`.
///
/// # Safety
/// `h` must point to an initialized `CcSha256Ctx` and `dir` must be a valid NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn identity_add_folder(h: *mut CcSha256Ctx, dir: *const c_char) {
    // SAFETY: Caller passes a valid NUL-terminated directory path.
    let root = unsafe { CStr::from_ptr(dir).to_bytes() };
    let mut names = Vec::new();
    collect_weight_files(root, &[], &mut names, 0);
    names.sort();
    let count = names.len() as c_int;
    // SAFETY: `h` is an initialized `CcSha256Ctx`.
    unsafe {
        sha256_update(h, &count.to_le_bytes());
    }
    for rel in &names {
        let Some(full) = join_bytes(root, rel) else {
            continue;
        };
        // SAFETY: `h` is initialized and `full` is NUL-terminated.
        unsafe {
            identity_file(h, &full, rel);
        }
    }
}

/// Hashes only `config.json` inside `dir` into `h`.
///
/// # Safety
/// `h` must point to an initialized `CcSha256Ctx` and `dir` must be a valid NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn identity_add_config(h: *mut CcSha256Ctx, dir: *const c_char) {
    // SAFETY: Caller passes a valid NUL-terminated directory path.
    let root = unsafe { CStr::from_ptr(dir).to_bytes() };
    if let Some(full) = join_bytes(root, CONFIG_FILE) {
        // SAFETY: `h` is initialized and `full` is NUL-terminated.
        unsafe {
            identity_file(h, &full, CONFIG_FILE);
        }
    }
}

/// Hashes a single GGUF file or every sibling shard of a split set named by `path` into `h`.
///
/// # Safety
/// `h` must point to an initialized `CcSha256Ctx` and `path` must be a valid NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn identity_add_gguf_set(h: *mut CcSha256Ctx, path: *const c_char) {
    // SAFETY: Caller passes a valid NUL-terminated path.
    let c_path = unsafe { CStr::from_ptr(path) };
    let bytes = c_path.to_bytes();
    let dir_len = match bytes.iter().rposition(|&b| b == b'/') {
        Some(pos) => pos + 1,
        None => 0,
    };
    let dir_prefix = &bytes[..dir_len];
    let base = &bytes[dir_len..];
    if let Some(total) = parse_split_gguf_total(base) {
        let stem = &base[..base.len() - GGUF_SPLIT_SUFFIX_LEN];
        for i in 1..=total {
            let suffix = format!("-{i:05}-of-{total:05}.gguf");
            let mut sibling_base = Vec::with_capacity(stem.len() + suffix.len());
            sibling_base.extend_from_slice(stem);
            sibling_base.extend_from_slice(suffix.as_bytes());
            let mut sibling_full = Vec::with_capacity(dir_prefix.len() + sibling_base.len() + 1);
            sibling_full.extend_from_slice(dir_prefix);
            sibling_full.extend_from_slice(&sibling_base);
            if let Ok(c_sibling) = CString::new(sibling_full) {
                // SAFETY: `h` is initialized and `c_sibling` is NUL-terminated.
                unsafe {
                    identity_file(h, &c_sibling, &sibling_base);
                }
            }
        }
    } else {
        // SAFETY: `h` is initialized and `c_path` is NUL-terminated.
        unsafe {
            identity_file(h, c_path, base);
        }
    }
}

/// Computes the 32-byte SHA-256 saved-state identity for `input` and writes it to `out`.
///
/// # Safety
/// `input` must point to a valid `StateIdentity` whose non-null string pointers are NUL-terminated
/// and whose `settings` covers `settings_count` entries; `out` must point to 32 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn state_identity_write(input: *const StateIdentity, out: *mut u8) {
    // SAFETY: Caller passes a valid `StateIdentity` descriptor.
    let desc = unsafe { &*input };
    let mut ctx = CcSha256Ctx::default();
    // SAFETY: `ctx` is a valid stack `CcSha256Ctx`.
    unsafe {
        let _ = CC_SHA256_Init(&raw mut ctx);
        sha256_update(&raw mut ctx, IDENTITY_MAGIC);
        let family = CStr::from_ptr(desc.family).to_bytes_with_nul();
        sha256_update(&raw mut ctx, family);
        identity_number(&raw mut ctx, i64::from(desc.state_version));
        if !desc.state_tag.is_null() {
            sha256_update(&raw mut ctx, IDENTITY_TAGGED);
            let tag = CStr::from_ptr(desc.state_tag).to_bytes_with_nul();
            sha256_update(&raw mut ctx, tag);
            identity_add_config(&raw mut ctx, desc.dir);
        } else {
            identity_add_folder(&raw mut ctx, desc.dir);
        }
        for i in 0..desc.settings_count as usize {
            identity_number(&raw mut ctx, *desc.settings.add(i));
        }
        if desc.takes_experts != 0 && desc.state_tag.is_null() {
            identity_number(&raw mut ctx, i64::from(!desc.experts.is_null()));
            if !desc.experts.is_null() {
                identity_add_gguf_set(&raw mut ctx, desc.experts);
            }
        }
        let _ = CC_SHA256_Final(out, &raw mut ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::request_shutdown;
    use crate::gpu::Buf;
    use crate::memory::MemorySlot;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// Number of synthetic regions in the flat test model family.
    const REGIONS: usize = 4;
    /// Rolling buffer byte length in the flat test model family.
    const ROLL: usize = 100_000;
    /// Vocabulary float count in the flat test snapshot logits.
    const VOCAB: usize = 250_000;
    /// Row byte widths for the four synthetic flat regions.
    const UNIT: [u32; REGIONS] = [24, 1024, 512, 64];
    /// Token-to-row ratios for the four synthetic flat regions.
    const RATIO: [u32; REGIONS] = [1, 2, 4, 1];
    /// Guard row counts for the four synthetic flat regions.
    const GUARD: [u32; REGIONS] = [0, 1, 0, 1];
    /// Position lags for the four synthetic flat regions.
    const LAG: [u32; REGIONS] = [0, 0, 0, 1];

    /// Number of slices per page in the paged and copy-on-write tests.
    const PAGED_SLICES: usize = 2;
    /// Token positions per page in the paged and copy-on-write tests.
    const PAGED_ROWS: usize = 256;
    /// Row byte width in the paged and copy-on-write tests.
    const PAGED_UNIT: usize = 1024;
    /// Sentinel fill for freshly allocated synthetic flat state storage.
    const UNINIT_ROW_FILL: u8 = 0xEE;
    /// Standard Castagnoli CRC32C check value for `"123456789"`.
    const CRC32C_CHECK_VALUE: u32 = 0xe306_9283;

    /// Removes a temporary directory tree when dropped.
    struct TempDir {
        /// Directory path removed recursively on drop.
        path: PathBuf,
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Creates a unique temporary directory under the system temp folder.
    fn make_temp_dir(tag: &str) -> TempDir {
        let path = std::env::temp_dir().join(format!(
            "eremite-state-file-test-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create state_file temp dir");
        TempDir { path }
    }

    /// Returns the full unit-test name passed to `--exact` for child re-execution.
    fn exact_test_name(name: &str) -> String {
        let prefix = module_path!().split_once("::").map_or("", |(_, rest)| rest);
        format!("{prefix}::{name}")
    }

    /// Deterministic hash byte generator for synthetic state rows and snapshots.
    const fn byte_of(region: i32, row: i64, generation: i32, k: usize) -> u8 {
        let mut x = (region as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (row as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (generation as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ (k as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
        x ^= x >> 31;
        x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
        x ^= x >> 32;
        x as u8
    }

    /// Returns the geometry of flat synthetic region `i` with a null data pointer.
    const fn flat_shape(i: usize) -> StateRegion {
        StateRegion {
            data: ptr::null_mut(),
            unit: UNIT[i],
            ratio: RATIO[i],
            guard: GUARD[i],
            lag: LAG[i],
            page_rows: 0,
            page_offset: 0,
        }
    }

    /// Returns allocated byte length for flat synthetic region `i` at capacity `cap`.
    const fn flat_region_bytes(i: usize, cap: c_int) -> usize {
        ((cap as u32 / RATIO[i] + GUARD[i] + 1) as usize) * (UNIT[i] as usize)
    }

    /// In-memory flat state imitating a four-region model family.
    struct FakeState {
        /// Row buffers per region.
        rows: [Vec<u8>; REGIONS],
        /// Advertised row widths (overridden to test shape mismatch rejection).
        units: [u32; REGIONS],
        /// Current reserved position capacity.
        cap: c_int,
        /// Current filled position count.
        pos: c_int,
        /// Monotonic write generation distinguishing overwritten rows.
        generation: c_int,
        /// Rolling non-row bytes stored in snapshots.
        roll: Vec<u8>,
    }

    impl FakeState {
        /// Allocates an empty flat test state with default region widths.
        fn new() -> Self {
            Self::with_units(UNIT)
        }

        /// Allocates an empty flat test state advertising custom `units`.
        fn with_units(units: [u32; REGIONS]) -> Self {
            Self {
                rows: core::array::from_fn(|_| Vec::new()),
                units,
                cap: 0,
                pos: 0,
                generation: 0,
                roll: vec![0u8; ROLL],
            }
        }

        /// Grows backing row vectors to cover at least `positions`.
        fn reserve(&mut self, positions: c_int) {
            let need = positions.max(1);
            if need <= self.cap {
                return;
            }
            for i in 0..REGIONS {
                self.rows[i].resize(flat_region_bytes(i, need), UNINIT_ROW_FILL);
            }
            self.cap = need;
        }

        /// Fills mutable rows from `from` through `to` using a fresh generation number.
        fn advance(&mut self, from: c_int, to: c_int) {
            self.reserve(to);
            self.generation += 1;
            for (i, &unit_raw) in UNIT.iter().enumerate().take(REGIONS) {
                let shape = flat_shape(i);
                let unit = unit_raw as usize;
                for r in region_stable(&shape, from)..region_rows(&shape, to) {
                    let base = (r as usize) * unit;
                    for k in 0..unit {
                        self.rows[i][base + k] = byte_of(i as i32, r, self.generation, k);
                    }
                }
            }
            for (k, slot) in self.roll.iter_mut().enumerate() {
                *slot = byte_of(9, i64::from(to), self.generation, k);
            }
            self.pos = to;
        }

        /// Returns whether all stored rows before `positions` match `other`.
        fn same_rows(&self, other: &Self, positions: c_int) -> bool {
            for (i, &unit_raw) in UNIT.iter().enumerate().take(REGIONS) {
                let shape = flat_shape(i);
                let bytes = (region_rows(&shape, positions) as usize) * (unit_raw as usize);
                if self.rows[i][..bytes] != other.rows[i][..bytes] {
                    return false;
                }
            }
            true
        }
    }

    /// In-memory snapshot matching `FakeState`.
    struct FakeSnap {
        /// Token position captured by this snapshot.
        pos: i32,
        /// Rolling bytes copied from the state.
        roll: Vec<u8>,
        /// Optional vocabulary logits buffer.
        logits: Option<Vec<f32>>,
    }

    /// Region callback for `FakeState`.
    unsafe extern "C" fn fake_regions(
        state: *mut ModelState,
        _keep: c_int,
        positions: c_int,
        fill: c_int,
        out: *mut StateRegion,
    ) -> c_int {
        // SAFETY: Test passes pointers to owned `FakeState` and `STATE_REGIONS_MAX` array.
        unsafe {
            let s = &mut *state.cast::<FakeState>();
            if fill != 0 {
                s.reserve(positions);
                s.pos = positions;
            }
            for i in 0..REGIONS {
                out.add(i).write(StateRegion {
                    data: s.rows[i].as_mut_ptr().cast::<c_void>(),
                    unit: s.units[i],
                    ratio: RATIO[i],
                    guard: GUARD[i],
                    lag: LAG[i],
                    page_rows: 0,
                    page_offset: 0,
                });
            }
        }
        REGIONS as c_int
    }

    /// Snapshot part callback for `FakeSnap` and `FakeState`.
    unsafe extern "C" fn fake_parts(
        snap: *mut ModelSnapshot,
        state: *mut ModelState,
        pos: c_int,
        out: *mut SnapshotPart,
        meta: *mut i32,
        nmeta: *mut c_int,
    ) -> c_int {
        // SAFETY: Test provides either a live `FakeSnap` or a live `FakeState`.
        unsafe {
            let mut count = 0usize;
            if !snap.is_null() {
                let x = &mut *snap.cast::<FakeSnap>();
                *meta = x.pos;
                *nmeta = 1;
                out.add(count).write(SnapshotPart {
                    data: x.roll.as_mut_ptr().cast::<c_void>(),
                    bytes: ROLL,
                });
                count += 1;
                if let Some(ref mut logits) = x.logits {
                    out.add(count).write(SnapshotPart {
                        data: logits.as_mut_ptr().cast::<c_void>(),
                        bytes: VOCAB * size_of::<f32>(),
                    });
                    count += 1;
                }
            } else {
                let s = &mut *state.cast::<FakeState>();
                *meta = pos;
                *nmeta = 1;
                out.add(count).write(SnapshotPart {
                    data: s.roll.as_mut_ptr().cast::<c_void>(),
                    bytes: ROLL,
                });
                count += 1;
            }
            count as c_int
        }
    }

    /// Empty snapshot allocator callback for `FakeSnap`.
    unsafe extern "C" fn fake_alloc(
        meta: *const i32,
        nmeta: c_int,
        with_logits: c_int,
    ) -> *mut ModelSnapshot {
        if nmeta != 1 {
            return ptr::null_mut();
        }
        // SAFETY: `nmeta == 1`, so `meta` holds one readable `i32`.
        let pos = unsafe { *meta };
        let snap = Box::new(FakeSnap {
            pos,
            roll: vec![0u8; ROLL],
            logits: (with_logits != 0).then(|| vec![0.0f32; VOCAB]),
        });
        Box::into_raw(snap).cast::<ModelSnapshot>()
    }

    /// Snapshot deallocator callback for `FakeSnap`.
    unsafe extern "C" fn fake_free(snap: *mut ModelSnapshot) {
        if !snap.is_null() {
            // SAFETY: Reclaims the boxed `FakeSnap` allocated by `fake_alloc`.
            unsafe {
                drop(Box::from_raw(snap.cast::<FakeSnap>()));
            }
        }
    }

    /// Snapshot logits accessor callback for `FakeSnap`.
    unsafe extern "C" fn fake_logits(snap: *const ModelSnapshot) -> *const f32 {
        // SAFETY: `snap` is a live `FakeSnap`.
        let x = unsafe { &*snap.cast::<FakeSnap>() };
        match &x.logits {
            Some(logits) => logits.as_ptr(),
            None => ptr::null(),
        }
    }

    /// Returns a `ModelOps` table wired to the flat synthetic state family.
    fn fake_ops() -> ModelOps {
        ModelOps {
            family: c"fake".as_ptr(),
            snapshot_free: Some(fake_free),
            snapshot_logits: Some(fake_logits),
            state_version: 1,
            write_state_regions: Some(fake_regions),
            write_snapshot_parts: Some(fake_parts),
            snapshot_new_empty: Some(fake_alloc),
            ..ModelOps::default()
        }
    }

    /// Opens a fresh read-write file inside `dir`.
    fn open_new(dir: &Path, name: &str) -> c_int {
        let full = CString::new(dir.join(name).to_str().expect("utf-8 path")).expect("cstr path");
        // SAFETY: Valid NUL-terminated path with `0o600` creation mode.
        let fd = unsafe {
            libc::open(
                full.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
                0o600 as c_int,
            )
        };
        assert!(fd >= 0, "open_new {name}");
        fd
    }

    /// Flips bit `0x40` at byte offset `at` inside `fd`.
    fn flip_byte(fd: c_int, at: libc::off_t) {
        let mut b = 0u8;
        // SAFETY: Reads and writes one byte in an open descriptor.
        unsafe {
            assert_eq!(libc::pread(fd, (&raw mut b).cast::<c_void>(), 1, at), 1);
            b ^= 0x40;
            assert_eq!(libc::pwrite(fd, (&raw const b).cast::<c_void>(), 1, at), 1);
        }
    }

    /// Writes `size` bytes repeating `pattern` to `dir/name`.
    fn write_repeating(dir: &Path, name: &str, pattern: &[u8], size: usize) {
        let data: Vec<u8> = (0..size).map(|i| pattern[i % pattern.len()]).collect();
        fs::write(dir.join(name), data).expect("write identity test file");
    }

    /// Reads a saved prefix into a fresh `FakeState` and checks exact row equality against `src`.
    fn prefix_ok(ops: &ModelOps, fds: &[c_int], positions: c_int, src: &FakeState) -> bool {
        let mut dst = FakeState::new();
        // SAFETY: Valid pointers for `ops`, `dst`, and `fds`.
        let rc = unsafe {
            state_file_read(
                ops,
                (&raw mut dst).cast::<ModelState>(),
                positions,
                fds.as_ptr(),
                fds.len() as c_int,
            )
        };
        rc == 0 && dst.pos == positions && dst.same_rows(src, positions)
    }

    /// Returns whether reading a saved prefix succeeds with the specified `units`.
    fn reads_with_units(
        ops: &ModelOps,
        fds: &[c_int],
        positions: c_int,
        units: [u32; REGIONS],
    ) -> bool {
        let mut dst = FakeState::with_units(units);
        // SAFETY: Valid pointers for `ops`, `dst`, and `fds`.
        let rc = unsafe {
            state_file_read(
                ops,
                (&raw mut dst).cast::<ModelState>(),
                positions,
                fds.as_ptr(),
                fds.len() as c_int,
            )
        };
        rc == 0
    }

    #[test]
    fn parts_write_append_rewind_partial_and_corruption() {
        let dir = make_temp_dir("parts");
        let ops = fake_ops();
        let mut s = FakeState::new();
        s.advance(0, 9000);
        let fds = [
            open_new(&dir.path, "rows-0"),
            open_new(&dir.path, "rows-1"),
            open_new(&dir.path, "rows-2"),
        ];

        // SAFETY: Valid `ops`, `s`, and file descriptors throughout.
        unsafe {
            let est = state_file_write(&ops, (&raw mut s).cast::<ModelState>(), 0, 9000, -1);
            let written =
                state_file_write(&ops, (&raw mut s).cast::<ModelState>(), 0, 9000, fds[0]);
            assert_eq!(est, written);
            assert!(written > 0 && (written as u64).is_multiple_of(ALIGN));
            assert_eq!(libc::lseek(fds[0], 0, libc::SEEK_END), written);
        }
        for pos in [0, 1, 2, 3, 4, 5, 4095, 4096, 8191, 8999, 9000] {
            assert!(prefix_ok(&ops, &fds[..1], pos, &s), "pos={pos}");
        }
        assert!(!prefix_ok(&ops, &fds[..1], 9001, &s));

        s.advance(9000, 12_001);
        // SAFETY: Valid `ops`, `s`, and descriptor.
        assert!(
            unsafe {
                state_file_write(
                    &ops,
                    (&raw mut s).cast::<ModelState>(),
                    9000,
                    12_001,
                    fds[1],
                )
            } > 0
        );
        for pos in [0, 5000, 8999, 9000, 9001, 9002, 11_999, 12_000, 12_001] {
            assert!(prefix_ok(&ops, &fds[..2], pos, &s), "appended pos={pos}");
        }

        s.advance(10_000, 11_003);
        // SAFETY: Valid `ops`, `s`, and descriptor.
        assert!(
            unsafe {
                state_file_write(
                    &ops,
                    (&raw mut s).cast::<ModelState>(),
                    10_000,
                    11_003,
                    fds[2],
                )
            } > 0
        );
        for pos in [0, 8999, 9500, 9999, 10_000, 10_001, 11_002, 11_003] {
            assert!(prefix_ok(&ops, &fds, pos, &s), "rewound pos={pos}");
        }
        assert!(!prefix_ok(&ops, &fds, 11_004, &s));

        let mut partial = FakeState::new();
        partial.advance(0, 8999);
        for (i, &unit_raw) in UNIT.iter().enumerate().take(REGIONS) {
            let shape = flat_shape(i);
            let stable = region_stable(&shape, 8999) as usize;
            let total = region_rows(&shape, 8999) as usize;
            let unit = unit_raw as usize;
            if total > stable {
                partial.rows[i][stable * unit..total * unit].fill(0xFF);
            }
        }
        // SAFETY: Valid pointers for partial restore.
        let partial_rc = unsafe {
            state_file_read_from(
                &ops,
                (&raw mut partial).cast::<ModelState>(),
                8999,
                11_003,
                fds.as_ptr(),
                fds.len() as c_int,
            )
        };
        assert_eq!(partial_rc, 0);
        assert!(partial.same_rows(&s, 11_003));

        let reordered = [fds[1], fds[0], fds[2]];
        assert!(!prefix_ok(&ops, &reordered, 100, &s));

        let mut hdr_buf = vec![0u8; ALIGN as usize];
        // SAFETY: Reads first header span of `fds[0]`.
        assert_eq!(
            unsafe {
                libc::pread(
                    fds[0],
                    hdr_buf.as_mut_ptr().cast::<c_void>(),
                    hdr_buf.len(),
                    0,
                )
            },
            ALIGN as isize
        );
        let region1 = get64(&hdr_buf, (ROWS_FIXED + ROWS_REGION + 40) as usize) as libc::off_t;
        assert!(reads_with_units(&ops, &fds[..1], 9000, UNIT));
        flip_byte(fds[0], region1 + (BLOCK as libc::off_t) + 1000);
        assert!(!reads_with_units(&ops, &fds[..1], 9000, UNIT));
        assert!(prefix_ok(&ops, &fds[..1], 4000, &s));
        flip_byte(fds[0], region1 + (BLOCK as libc::off_t) + 1000);
        flip_byte(fds[0], 100);
        assert!(!reads_with_units(&ops, &fds[..1], 10, UNIT));
        flip_byte(fds[0], 100);
        assert!(prefix_ok(&ops, &fds[..1], 8999, &s));

        // SAFETY: Shortens `fds[1]` by one sector to verify truncation rejection.
        unsafe {
            let end_off = libc::lseek(fds[1], 0, libc::SEEK_END);
            assert_eq!(libc::ftruncate(fds[1], end_off - ALIGN as libc::off_t), 0);
        }
        assert!(!reads_with_units(&ops, &fds[..2], 12_001, UNIT));

        let mut bad_units = UNIT;
        bad_units[2] = 256;
        assert!(!reads_with_units(&ops, &fds[..1], 100, bad_units));

        for fd in fds {
            // SAFETY: Closes each descriptor created by `open_new`.
            unsafe { libc::close(fd) };
        }
    }

    #[test]
    fn snapshots_round_trip_and_reject_damage() {
        let dir = make_temp_dir("snap");
        let ops = fake_ops();
        let mut s = FakeState::new();
        s.advance(0, 128);
        let snap_fd = open_new(&dir.path, "snap");
        let end_fd = open_new(&dir.path, "end");
        let pos_meta = [777i32];

        // SAFETY: Valid snapshot handles and descriptors throughout.
        unsafe {
            let x_raw = fake_alloc(pos_meta.as_ptr(), 1, 1);
            let x = &mut *x_raw.cast::<FakeSnap>();
            for (k, slot) in x.roll.iter_mut().enumerate() {
                *slot = byte_of(7, k as i64, 1, 0);
            }
            let x_logits = x.logits.as_mut().unwrap();
            for (k, slot) in x_logits.iter_mut().enumerate() {
                *slot = (k as f32) * 0.5;
            }
            let est = snapshot_file_write(&ops, x_raw, ptr::null_mut(), 0, -1);
            let written = snapshot_file_write(&ops, x_raw, ptr::null_mut(), 0, snap_fd);
            assert!(written > 0 && est == written);

            let y_raw = snapshot_file_read(&ops, snap_fd);
            assert!(!y_raw.is_null());
            let y = &*y_raw.cast::<FakeSnap>();
            assert_eq!(y.pos, 777);
            assert_eq!(y.roll, x.roll);
            assert_eq!(y.logits.as_deref(), x.logits.as_deref());
            fake_free(y_raw);

            assert!(
                snapshot_file_write(
                    &ops,
                    ptr::null_mut(),
                    (&raw mut s).cast::<ModelState>(),
                    s.pos,
                    end_fd,
                ) > 0
            );
            let end_raw = snapshot_file_read(&ops, end_fd);
            assert!(!end_raw.is_null());
            let end_snap = &*end_raw.cast::<FakeSnap>();
            assert_eq!(end_snap.pos, s.pos);
            assert_eq!(end_snap.roll, s.roll);
            assert!(end_snap.logits.is_none());
            fake_free(end_raw);

            flip_byte(snap_fd, (ALIGN + 4096) as libc::off_t);
            assert!(snapshot_file_read(&ops, snap_fd).is_null());

            fake_free(x_raw);
            libc::close(snap_fd);
            libc::close(end_fd);
        }
    }

    /// Computes the folder identity digest for `folder` under `base`.
    fn folder_digest(base: &Path, folder: &str) -> [u8; 32] {
        let p = CString::new(base.join(folder).to_str().unwrap()).unwrap();
        let mut h = CcSha256Ctx::default();
        let mut out = [0u8; 32];
        // SAFETY: Valid context, path, and 32-byte digest buffer.
        unsafe {
            CC_SHA256_Init(&raw mut h);
            identity_add_folder(&raw mut h, p.as_ptr());
            CC_SHA256_Final(out.as_mut_ptr(), &raw mut h);
        }
        out
    }

    /// Computes the split-GGUF-set identity digest for `first` under `base`.
    fn gguf_set_digest(base: &Path, first: &str) -> [u8; 32] {
        let p = CString::new(base.join(first).to_str().unwrap()).unwrap();
        let mut h = CcSha256Ctx::default();
        let mut out = [0u8; 32];
        // SAFETY: Valid context, path, and 32-byte digest buffer.
        unsafe {
            CC_SHA256_Init(&raw mut h);
            identity_add_gguf_set(&raw mut h, p.as_ptr());
            CC_SHA256_Final(out.as_mut_ptr(), &raw mut h);
        }
        out
    }

    /// Computes a full DeepSeek-style state identity digest for `folder` under `base`.
    fn model_digest(
        base: &Path,
        folder: &str,
        tag: Option<&str>,
        experts: Option<&str>,
        lookup: i64,
    ) -> [u8; 32] {
        let dir_c = CString::new(base.join(folder).to_str().unwrap()).unwrap();
        let tag_c = tag.map(|t| CString::new(t).unwrap());
        let exp_c = experts.map(|e| CString::new(base.join(e).to_str().unwrap()).unwrap());
        let settings = [0i64, lookup];
        let input = StateIdentity {
            family: c"DeepSeek".as_ptr(),
            state_version: 1,
            dir: dir_c.as_ptr(),
            state_tag: tag_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            takes_experts: 1,
            experts: exp_c.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            settings: settings.as_ptr(),
            settings_count: settings.len() as c_int,
        };
        let mut out = [0u8; 32];
        // SAFETY: All pointers in `input` live through this call and `out` is 32 writable bytes.
        unsafe {
            state_identity_write(&raw const input, out.as_mut_ptr());
        }
        out
    }

    #[test]
    fn identity_and_state_tag_follow_weights_and_config() {
        let dir = make_temp_dir("identity");
        fs::create_dir_all(dir.path.join("model/sub")).unwrap();
        fs::create_dir_all(dir.path.join("model/.cache")).unwrap();
        write_repeating(&dir.path, "model/config.json", br#"{"a": 1}"#, 8);
        write_repeating(&dir.path, "model/a.safetensors", b"weights-a", 300_000);
        write_repeating(&dir.path, "model/sub/b.safetensors", b"weights-b", 1000);
        write_repeating(&dir.path, "model/README.md", b"read me", 7);
        write_repeating(&dir.path, "model/.cache/c.safetensors", b"hidden", 6);

        let base = folder_digest(&dir.path, "model");
        write_repeating(&dir.path, "model/README.md", b"read me again", 13);
        write_repeating(
            &dir.path,
            "model/.cache/c.safetensors",
            b"hidden, changed",
            15,
        );
        write_repeating(&dir.path, "model/.DS_Store", b"finder", 6);
        assert_eq!(base, folder_digest(&dir.path, "model"));

        write_repeating(&dir.path, "model/a.safetensors", b"weights-A", 300_000);
        assert_ne!(base, folder_digest(&dir.path, "model"));
        write_repeating(&dir.path, "model/a.safetensors", b"weights-a", 300_000);
        assert_eq!(base, folder_digest(&dir.path, "model"));

        write_repeating(&dir.path, "model/sub/b.safetensors", b"weights-b", 1001);
        assert_ne!(base, folder_digest(&dir.path, "model"));
        write_repeating(&dir.path, "model/sub/b.safetensors", b"weights-b", 1000);
        write_repeating(&dir.path, "model/config.json", br#"{"a": 2}"#, 8);
        assert_ne!(base, folder_digest(&dir.path, "model"));

        write_repeating(&dir.path, "x-00001-of-00002.gguf", b"first", 5000);
        write_repeating(&dir.path, "x-00002-of-00002.gguf", b"second", 5000);
        let set_base = gguf_set_digest(&dir.path, "x-00001-of-00002.gguf");
        write_repeating(&dir.path, "x-00002-of-00002.gguf", b"SECOND", 5000);
        assert_ne!(
            set_base,
            gguf_set_digest(&dir.path, "x-00001-of-00002.gguf")
        );

        let experts = "x-00001-of-00002.gguf";
        let composed = model_digest(&dir.path, "model", None, Some(experts), 7);
        let dir_c = CString::new(dir.path.join("model").to_str().unwrap()).unwrap();
        let exp_c = CString::new(dir.path.join(experts).to_str().unwrap()).unwrap();
        let mut laid_out = [0u8; 32];
        // SAFETY: Valid SHA-256 context, paths, and output buffer.
        unsafe {
            let mut h = CcSha256Ctx::default();
            CC_SHA256_Init(&raw mut h);
            sha256_update(&raw mut h, b"eremite saved state\0");
            sha256_update(&raw mut h, b"DeepSeek\0");
            identity_number(&raw mut h, 1);
            identity_add_folder(&raw mut h, dir_c.as_ptr());
            identity_number(&raw mut h, 0);
            identity_number(&raw mut h, 7);
            identity_number(&raw mut h, 1);
            identity_add_gguf_set(&raw mut h, exp_c.as_ptr());
            CC_SHA256_Final(laid_out.as_mut_ptr(), &raw mut h);
        }
        assert_eq!(composed, laid_out);

        let tagged = model_digest(&dir.path, "model", Some("tag"), Some(experts), 7);
        assert_ne!(tagged, composed);
        assert_eq!(
            tagged,
            model_digest(&dir.path, "model", Some("tag"), None, 7)
        );
        write_repeating(&dir.path, "model/a.safetensors", b"weights-Z", 300_000);
        assert_eq!(
            tagged,
            model_digest(&dir.path, "model", Some("tag"), None, 7)
        );

        let untagged = model_digest(&dir.path, "model", None, None, 7);
        write_repeating(&dir.path, "model/a.safetensors", b"weights-a", 300_000);
        assert_ne!(untagged, model_digest(&dir.path, "model", None, None, 7));
        assert_ne!(
            tagged,
            model_digest(&dir.path, "model", Some("another tag"), None, 7)
        );
        assert_ne!(
            tagged,
            model_digest(&dir.path, "model", Some("tag"), None, 8)
        );
        write_repeating(&dir.path, "model/config.json", br#"{"a": 3}"#, 8);
        assert_ne!(
            tagged,
            model_digest(&dir.path, "model", Some("tag"), None, 7)
        );
    }

    #[test]
    fn crc32c_matches_standard_check_value() {
        // SAFETY: Byte literals are valid for their lengths; null with length 0 is untouched.
        unsafe {
            assert_eq!(
                crc32c(0, b"123456789".as_ptr().cast::<c_void>(), 9),
                CRC32C_CHECK_VALUE
            );
            let first = crc32c(0, b"1234".as_ptr().cast::<c_void>(), 4);
            assert_eq!(
                crc32c(first, b"56789".as_ptr().cast::<c_void>(), 5),
                CRC32C_CHECK_VALUE
            );
            assert_eq!(crc32c(0x1234_5678, ptr::null(), 0), 0x1234_5678);
        }
        assert_eq!(!crc32c_soft(!0, b"123456789"), CRC32C_CHECK_VALUE);
    }

    /// Simple paged synthetic state holding `PAGED_SLICES` slices per fixed-size page.
    struct PagedState {
        /// Owned page allocations.
        storage: Vec<Vec<u8>>,
        /// Raw base pointers mirroring `storage` for `StateRegion.data`.
        ptrs: Vec<*mut c_void>,
    }

    impl PagedState {
        /// Creates an empty paged state.
        fn new() -> Self {
            Self {
                storage: Vec::new(),
                ptrs: Vec::new(),
            }
        }

        /// Ensures enough pages exist to store `positions` rows.
        fn reserve(&mut self, positions: usize) {
            let need = positions.div_ceil(PAGED_ROWS);
            let page_bytes = PAGED_SLICES * PAGED_ROWS * PAGED_UNIT;
            while self.storage.len() < need {
                let mut page = vec![0xCCu8; page_bytes];
                let ptr = page.as_mut_ptr().cast::<c_void>();
                self.storage.push(page);
                self.ptrs.push(ptr);
            }
        }

        /// Returns a mutable slice for `slice` and token `pos`.
        fn row_mut(&mut self, slice: usize, pos: usize) -> &mut [u8] {
            let p = pos / PAGED_ROWS;
            let in_p = pos % PAGED_ROWS;
            let start = slice * PAGED_ROWS * PAGED_UNIT + in_p * PAGED_UNIT;
            &mut self.storage[p][start..start + PAGED_UNIT]
        }

        /// Returns an immutable slice for `slice` and token `pos`.
        fn row(&self, slice: usize, pos: usize) -> &[u8] {
            let p = pos / PAGED_ROWS;
            let in_p = pos % PAGED_ROWS;
            let start = slice * PAGED_ROWS * PAGED_UNIT + in_p * PAGED_UNIT;
            &self.storage[p][start..start + PAGED_UNIT]
        }
    }

    /// Region callback for `PagedState`.
    unsafe extern "C" fn paged_regions(
        state: *mut ModelState,
        _keep: c_int,
        positions: c_int,
        fill: c_int,
        out: *mut StateRegion,
    ) -> c_int {
        // SAFETY: Test provides a valid `PagedState` and `STATE_REGIONS_MAX` array.
        unsafe {
            let s = &mut *state.cast::<PagedState>();
            if fill != 0 {
                s.reserve(positions.max(0) as usize);
            }
            let slice_bytes = PAGED_ROWS * PAGED_UNIT;
            for i in 0..PAGED_SLICES {
                out.add(i).write(StateRegion {
                    data: s.ptrs.as_mut_ptr().cast::<c_void>(),
                    unit: PAGED_UNIT as u32,
                    ratio: 1,
                    guard: 0,
                    lag: 0,
                    page_rows: PAGED_ROWS as u32,
                    page_offset: i * slice_bytes,
                });
            }
        }
        PAGED_SLICES as c_int
    }

    #[test]
    fn paged_regions_round_trip_across_blocks_and_pages() {
        let dir = make_temp_dir("paged");
        let ops = ModelOps {
            family: c"paged".as_ptr(),
            state_version: 1,
            write_state_regions: Some(paged_regions),
            ..ModelOps::default()
        };
        let mut src = PagedState::new();
        src.reserve(5000);
        for pos in 0..5000 {
            for sl in 0..PAGED_SLICES {
                for (k, slot) in src.row_mut(sl, pos).iter_mut().enumerate() {
                    *slot = byte_of(sl as i32 + 10, pos as i64, 1, k);
                }
            }
        }
        let pfd = [
            open_new(&dir.path, "paged-0"),
            open_new(&dir.path, "paged-1"),
        ];
        // SAFETY: Valid `ops`, `src`, and open descriptors.
        assert!(
            unsafe { state_file_write(&ops, (&raw mut src).cast::<ModelState>(), 0, 5000, pfd[0]) }
                > 0
        );
        for pos in 3000..4600 {
            for sl in 0..PAGED_SLICES {
                for (k, slot) in src.row_mut(sl, pos).iter_mut().enumerate() {
                    *slot = byte_of(sl as i32 + 10, pos as i64, 2, k);
                }
            }
        }
        // SAFETY: Valid `ops`, `src`, and open descriptor.
        assert!(
            unsafe {
                state_file_write(
                    &ops,
                    (&raw mut src).cast::<ModelState>(),
                    3000,
                    4600,
                    pfd[1],
                )
            } > 0
        );

        let mut got = PagedState::new();
        // SAFETY: Valid `ops`, `got`, and open descriptors.
        assert_eq!(
            unsafe {
                state_file_read(
                    &ops,
                    (&raw mut got).cast::<ModelState>(),
                    4600,
                    pfd.as_ptr(),
                    pfd.len() as c_int,
                )
            },
            0
        );
        for pos in 0..4600 {
            for sl in 0..PAGED_SLICES {
                assert_eq!(got.row(sl, pos), src.row(sl, pos));
            }
        }
        for fd in pfd {
            // SAFETY: Closes descriptors created above.
            unsafe { libc::close(fd) };
        }
    }

    /// Capacity growth policy layout matching `StateGrowthPolicy`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct StateGrowthPolicy {
        /// Initial capacity in positions.
        start_cap: c_int,
        /// Geometric multiplier.
        factor: c_int,
        /// Linear growth cap per step.
        max_step: c_int,
        /// Alignment above `start_cap`.
        align: c_int,
        /// Maximum permitted capacity.
        max_cap: c_int,
    }

    /// Allocation backend matching `KvPageBackend`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KvPageBackend {
        /// Opaque backend context.
        ctx: *mut c_void,
        /// Accounting slot.
        slot: *mut MemorySlot,
        /// Buffer allocation callback.
        alloc: Option<unsafe extern "C" fn(*mut c_void, *mut MemorySlot, usize) -> Buf>,
        /// Buffer release callback.
        release: Option<unsafe extern "C" fn(*mut c_void, *mut Buf)>,
        /// Residency commit callback.
        commit: Option<unsafe extern "C" fn(*mut c_void)>,
        /// Granularity rounding callback.
        round_bytes: Option<unsafe extern "C" fn(usize) -> usize>,
    }

    /// Geometry layout matching `KvPageLayout`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct KvPageLayout {
        /// Power-of-two tokens per page.
        page_tokens: c_int,
        /// Log2 of `page_tokens`.
        page_shift: u32,
        /// Byte width of one slice per page.
        slice_bytes: usize,
        /// Number of slices per page.
        slice_count: c_int,
        /// Total byte size of one page buffer.
        page_bytes: usize,
        /// Table growth policy.
        table_growth: StateGrowthPolicy,
    }

    /// Reference-counted page matching `KvPage`.
    #[repr(C)]
    struct KvPage {
        /// Backing buffer.
        buf: Buf,
        /// Active table reference count.
        refs: u32,
    }

    /// Per-state page table matching `KvPageTable`.
    #[repr(C)]
    struct KvPageTable {
        /// Allocation backend.
        backend: KvPageBackend,
        /// Page geometry.
        layout: KvPageLayout,
        /// Active page pointer array.
        pages: *mut *mut KvPage,
        /// Mirrored host base pointer array.
        host_ptrs: *mut *mut c_void,
        /// Device page address buffer.
        gpu_addrs: Buf,
        /// Active page count.
        npages: c_int,
        /// Allocated capacity in pages.
        cap_pages: c_int,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(size_of::<StateGrowthPolicy>() == 20);
        assert!(size_of::<KvPageBackend>() == 48);
        assert!(size_of::<KvPageLayout>() == 56);
        assert!(size_of::<KvPage>() == 72);
        assert!(offset_of!(KvPage, refs) == 64);
        assert!(size_of::<KvPageTable>() == 192);
        assert!(offset_of!(KvPageTable, pages) == 104);
        assert!(offset_of!(KvPageTable, host_ptrs) == 112);
        assert!(offset_of!(KvPageTable, npages) == 184);
        assert!(offset_of!(KvPageTable, cap_pages) == 188);
    };

    unsafe extern "C" {
        /// Initializes a KV page layout.
        fn kv_page_layout_init(
            page_tokens: c_int,
            slice_bytes: usize,
            slice_count: c_int,
            table_growth: StateGrowthPolicy,
        ) -> KvPageLayout;
        /// Initializes an empty KV page table.
        fn kv_page_table_init(
            t: *mut KvPageTable,
            backend: KvPageBackend,
            layout: *const KvPageLayout,
        );
        /// Releases all page references owned by `t`.
        fn kv_page_table_free(t: *mut KvPageTable);
        /// Allocates and unshares pages covering `[pos, pos + count)`.
        fn kv_page_table_prepare_write(t: *mut KvPageTable, pos: c_int, count: c_int) -> c_int;
        /// Resets `t` to hold privately owned pages for `positions`.
        fn kv_page_table_reset_writable(t: *mut KvPageTable, positions: c_int) -> c_int;
        /// Forks `src` into `dst` across `positions` via copy-on-write.
        fn kv_page_table_fork(
            dst: *mut KvPageTable,
            src: *const KvPageTable,
            positions: c_int,
        ) -> c_int;
    }

    /// Host allocator callback backing the copy-on-write test page tables.
    unsafe extern "C" fn cow_test_alloc(
        _ctx: *mut c_void,
        _slot: *mut MemorySlot,
        bytes: usize,
    ) -> Buf {
        // SAFETY: Allocates zero-or-more bytes via `libc::malloc` and fills with sentinel `0xA5`.
        unsafe {
            let ptr = libc::malloc(bytes.max(1)).cast::<u8>();
            if ptr.is_null() {
                return Buf::default();
            }
            ptr::write_bytes(ptr, 0xA5, bytes);
            Buf {
                ptr,
                size: bytes,
                allocated: bytes,
                address: ptr as usize as u64,
                ..Buf::default()
            }
        }
    }

    /// Host release callback backing the copy-on-write test page tables.
    unsafe extern "C" fn cow_test_release(_ctx: *mut c_void, buf: *mut Buf) {
        // SAFETY: Frees memory allocated by `cow_test_alloc` and zeroes `*buf`.
        unsafe {
            libc::free((*buf).ptr.cast::<c_void>());
            *buf = Buf::default();
        }
    }

    /// Identity rounding callback for the copy-on-write test backend.
    unsafe extern "C" fn cow_test_round(bytes: usize) -> usize {
        bytes
    }

    /// Region callback exposing a `KvPageTable` for partial copy-on-write reloads.
    unsafe extern "C" fn cow_regions(
        state: *mut ModelState,
        keep: c_int,
        positions: c_int,
        fill: c_int,
        out: *mut StateRegion,
    ) -> c_int {
        // SAFETY: Test supplies a live `KvPageTable` and `STATE_REGIONS_MAX` array.
        unsafe {
            let t = state.cast::<KvPageTable>();
            if fill != 0 {
                if keep == 0 {
                    if kv_page_table_reset_writable(t, positions) == 0 {
                        return 0;
                    }
                } else if positions > keep
                    && kv_page_table_prepare_write(t, keep, positions - keep) == 0
                {
                    return 0;
                }
            }
            let slice_bytes = (*t).layout.slice_bytes;
            for i in 0..PAGED_SLICES {
                out.add(i).write(StateRegion {
                    data: (*t).host_ptrs.cast::<c_void>(),
                    unit: PAGED_UNIT as u32,
                    ratio: 1,
                    guard: 0,
                    lag: 0,
                    page_rows: PAGED_ROWS as u32,
                    page_offset: i * slice_bytes,
                });
            }
        }
        PAGED_SLICES as c_int
    }

    /// Returns a pointer to row `(slice, pos)` inside a `KvPageTable`.
    unsafe fn cow_row_ptr(t: &KvPageTable, slice: usize, pos: usize) -> *mut u8 {
        let p = pos / PAGED_ROWS;
        let in_p = pos % PAGED_ROWS;
        // SAFETY: Caller passes in-bounds `slice` and `pos`.
        unsafe {
            (*t.host_ptrs.add(p))
                .cast::<u8>()
                .add(slice * t.layout.slice_bytes + in_p * PAGED_UNIT)
        }
    }

    #[test]
    fn cow_shared_load_preserves_prefix_pages() {
        let dir = make_temp_dir("cow");
        let ops = ModelOps {
            family: c"cow".as_ptr(),
            state_version: 1,
            write_state_regions: Some(cow_regions),
            ..ModelOps::default()
        };
        let backend = KvPageBackend {
            ctx: ptr::null_mut(),
            slot: ptr::null_mut(),
            alloc: Some(cow_test_alloc),
            release: Some(cow_test_release),
            commit: None,
            round_bytes: Some(cow_test_round),
        };
        let growth = StateGrowthPolicy {
            start_cap: 8,
            factor: 2,
            max_step: 16,
            align: 8,
            max_cap: 256,
        };
        // SAFETY: Exercises `kv_page_*` C-ABI functions with valid table structs and descriptors.
        unsafe {
            let layout = kv_page_layout_init(
                PAGED_ROWS as c_int,
                PAGED_ROWS * PAGED_UNIT,
                PAGED_SLICES as c_int,
                growth,
            );
            let mut parent: KvPageTable = core::mem::zeroed();
            let mut branch: KvPageTable = core::mem::zeroed();
            let mut loaded: KvPageTable = core::mem::zeroed();
            let mut loaded_mid: KvPageTable = core::mem::zeroed();
            let mut loaded_exact: KvPageTable = core::mem::zeroed();
            kv_page_table_init(&raw mut parent, backend, &raw const layout);
            kv_page_table_init(&raw mut branch, backend, &raw const layout);
            kv_page_table_init(&raw mut loaded, backend, &raw const layout);
            kv_page_table_init(&raw mut loaded_mid, backend, &raw const layout);
            kv_page_table_init(&raw mut loaded_exact, backend, &raw const layout);

            assert_ne!(kv_page_table_prepare_write(&raw mut parent, 0, 5000), 0);
            for pos in 0..5000 {
                for sl in 0..PAGED_SLICES {
                    let row =
                        core::slice::from_raw_parts_mut(cow_row_ptr(&parent, sl, pos), PAGED_UNIT);
                    for (k, slot) in row.iter_mut().enumerate() {
                        *slot = byte_of(sl as i32 + 20, pos as i64, 1, k);
                    }
                }
            }
            let pfd = [open_new(&dir.path, "cow-0"), open_new(&dir.path, "cow-1")];
            assert!(
                state_file_write(
                    &ops,
                    (&raw mut parent).cast::<ModelState>(),
                    0,
                    5000,
                    pfd[0]
                ) > 0
            );

            assert_ne!(
                kv_page_table_fork(&raw mut branch, &raw const parent, 3000),
                0
            );
            assert_ne!(kv_page_table_prepare_write(&raw mut branch, 3000, 1600), 0);
            for pos in 3000..4600 {
                for sl in 0..PAGED_SLICES {
                    let row =
                        core::slice::from_raw_parts_mut(cow_row_ptr(&branch, sl, pos), PAGED_UNIT);
                    for (k, slot) in row.iter_mut().enumerate() {
                        *slot = byte_of(sl as i32 + 20, pos as i64, 2, k);
                    }
                }
            }
            assert!(
                state_file_write(
                    &ops,
                    (&raw mut branch).cast::<ModelState>(),
                    3000,
                    4600,
                    pfd[1]
                ) > 0
            );

            assert_ne!(
                kv_page_table_fork(&raw mut loaded, &raw const parent, 3000),
                0
            );
            assert_eq!(
                state_file_read_from(
                    &ops,
                    (&raw mut loaded).cast::<ModelState>(),
                    3000,
                    4600,
                    pfd.as_ptr(),
                    2,
                ),
                0
            );
            for p in 0..(3000 / PAGED_ROWS) {
                assert_eq!(*loaded.pages.add(p), *parent.pages.add(p));
                assert_eq!((**parent.pages.add(p)).refs, 3);
            }
            let boundary = 3000 / PAGED_ROWS;
            assert_ne!(*loaded.pages.add(boundary), *parent.pages.add(boundary));
            assert_eq!((**loaded.pages.add(boundary)).refs, 1);
            for pos in 0..4600 {
                for sl in 0..PAGED_SLICES {
                    let a = core::slice::from_raw_parts(cow_row_ptr(&loaded, sl, pos), PAGED_UNIT);
                    let b = core::slice::from_raw_parts(cow_row_ptr(&branch, sl, pos), PAGED_UNIT);
                    assert_eq!(a, b);
                }
            }

            assert_ne!(
                kv_page_table_fork(&raw mut loaded_mid, &raw const parent, 4200),
                0
            );
            assert_eq!(
                state_file_read_from(
                    &ops,
                    (&raw mut loaded_mid).cast::<ModelState>(),
                    4200,
                    5000,
                    pfd.as_ptr(),
                    1,
                ),
                0
            );
            for p in 0..(4200 / PAGED_ROWS) {
                assert_eq!(*loaded_mid.pages.add(p), *parent.pages.add(p));
            }
            for pos in 0..5000 {
                for sl in 0..PAGED_SLICES {
                    let a =
                        core::slice::from_raw_parts(cow_row_ptr(&loaded_mid, sl, pos), PAGED_UNIT);
                    let b = core::slice::from_raw_parts(cow_row_ptr(&parent, sl, pos), PAGED_UNIT);
                    assert_eq!(a, b);
                }
            }

            assert_ne!(
                kv_page_table_fork(&raw mut loaded_exact, &raw const parent, 3000),
                0
            );
            assert_eq!(
                state_file_read_from(
                    &ops,
                    (&raw mut loaded_exact).cast::<ModelState>(),
                    3000,
                    3000,
                    pfd.as_ptr(),
                    2,
                ),
                0
            );
            assert_eq!(*loaded_exact.pages, *parent.pages);

            libc::close(pfd[0]);
            libc::close(pfd[1]);
            kv_page_table_free(&raw mut loaded_exact);
            kv_page_table_free(&raw mut loaded_mid);
            kv_page_table_free(&raw mut loaded);
            kv_page_table_free(&raw mut branch);
            kv_page_table_free(&raw mut parent);
        }
    }

    #[test]
    fn second_stop_request_ends_write() {
        const ENV_KEY: &str = "EREMITE_TEST_STATE_FILE_STOP";
        if std::env::var_os(ENV_KEY).is_some() {
            let dir = make_temp_dir("stop-child");
            let ops = fake_ops();
            let mut s = FakeState::new();
            s.advance(0, 9000);
            request_shutdown();
            request_shutdown();
            let fd = open_new(&dir.path, "rows-stop");
            // SAFETY: Valid `ops`, `s`, and open descriptor inside isolated child process.
            let rc =
                unsafe { state_file_write(&ops, (&raw mut s).cast::<ModelState>(), 0, 9000, fd) };
            // SAFETY: Closes descriptor opened above.
            unsafe { libc::close(fd) };
            assert!(rc < 0, "expected aborted write, got {rc}");
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        let test_name = exact_test_name("second_stop_request_ends_write");
        let output = Command::new(exe)
            .args(["--exact", &test_name, "--test-threads=1"])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn stop-request child test");
        assert!(output.status.success(), "child failed: {output:?}");
    }
}
