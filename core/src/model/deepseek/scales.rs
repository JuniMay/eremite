//! Lossless scale storage for native DeepSeek MXFP4 experts.
//!
//! Each input block contains 32 FP4 weights per E8M0 scale. The Metal decoder
//! restores the exact bytes before the existing expert projections use them.
//! The two common codes are fixed at 120 and 121. There is no checkpoint rewrite.

use core::ffi::{c_int, c_void};
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::engine::expert_store::{FileSpan, rescan_layout};
use crate::engine::weights::weight_group_slot;
use crate::gpu::{Buf, ClaimedGpuBuf, gpu_find_kernel};
use crate::memory::{
    MemoryKind, MemorySlot, memory_ready, memory_set_ready, memory_slot_init, memory_usage,
};
use crate::model::abi::DeepSeekOptions;

use super::ops;
use super::state::{
    core_weights, expert_span, expert_spans, experts_store, gpu, layer_addr_gen, opt, work_slot,
};
use super::types::{
    CACHE_LAYERS, DRAFT_EXPERTS, DRAFTS, EMPTY_BUF, EXPERT_S, EXPERT_SPANS, EXPERT_W, EXPERTS,
    LAYERS, empty_memory_slot,
};

/// Storage for expert scales over the lifetime of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// Every slot holds the checkpoint's weights and scales.
    Separate,
    /// Initial load can still decline compression and keep both spans.
    Planned,
    /// Readers have weight-only slots, including on subsequent loads.
    Packed,
}

/// Active slot layout. Unloading buffers does not change the store's layout.
static mut LAYOUT: Layout = Layout::Separate;

/// Selects the initial layout before reader startup.
fn plan(options: DeepSeekOptions, minimum: u64, scales: u64, limit: u64) -> Layout {
    if options.experts.is_null()
        && options.substitute <= 0.0
        && minimum.checked_add(scales).is_some_and(|n| n <= limit)
    {
        Layout::Planned
    } else {
        Layout::Separate
    }
}

/// Registers the optional scale workspace before the first weight admission.
///
/// # Safety
/// The engine owns the unstarted store and its model memory account.
pub(super) unsafe fn configure(options: DeepSeekOptions, original_minimum: u64) {
    // SAFETY: All slots have stable addresses for the lifetime of the model.
    unsafe {
        let account = (*work_slot).account;
        let limit = (*account).limit.min(memory_usage((*account).memory).limit);
        LAYOUT = plan(
            options,
            original_minimum,
            storage_bytes(opt.draft != 0),
            limit,
        );
        if LAYOUT == Layout::Planned {
            let slot = &raw mut SCALE_SLOT;
            memory_slot_init(
                slot,
                account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"DeepSeek expert scales".as_ptr(),
                Some(unload_scales),
                weight_group_slot(core_weights).cast(),
            );
            (*slot).automatic = 1;
            (*slot).can_evict = Some(scales_evictable);
        }
    }
}

/// Reports whether the live expert slots contain only weight codes.
///
/// # Safety
/// Only the engine thread may inspect the current layout.
#[inline]
pub(super) unsafe fn packed() -> bool {
    // SAFETY: The engine publishes the layout once, before launching readers.
    unsafe { LAYOUT == Layout::Packed }
}

/// Reports whether the scale layout is usable for an inference pass.
///
/// # Safety
/// Only the engine thread may inspect the model's memory slot.
pub(super) unsafe fn ready() -> bool {
    // SAFETY: The scale slot is initialized when planning the packed layout.
    unsafe { LAYOUT == Layout::Separate || (packed() && memory_ready(&raw const SCALE_SLOT) != 0) }
}

/// Each scale tile stores one bit per scale plus a list of exact replacements.
const TILE_SCALES: usize = 4096;
/// One 16-byte expansion per lane in a 256-thread Metal group.
pub(super) const TILES_PER_EXPERT: usize = EXPERT_S as usize / TILE_SCALES;
/// Bitmap words plus the start and length of each replacement list.
const TILE_WORDS: usize = TILE_SCALES / u32::BITS as usize + 2;
/// Directory and bitmaps for every routed expert.
const BITMAP_WORDS: usize = LAYERS as usize * EXPERTS as usize * TILES_PER_EXPERT * TILE_WORDS;
/// Exception pool sized for one exception per 512 bytes of input.
const SPILL_WORDS: usize = LAYERS as usize * EXPERTS as usize * EXPERT_S as usize / 512;
/// Scales of the current layer, indexed by expert.
const LAYER_BYTES: usize = EXPERTS as usize * EXPERT_S as usize;
/// Eight low bits of eight successive bytes.
const LOW_BITS: u64 = 0x0101_0101_0101_0101;
/// Binary point multipliers for packing eight lane bits into the high byte.
const GATHER: u64 = 0x0102_0408_1020_4080;
/// The even member of the most common adjacent pair of E8M0 exponents.
const BASE: u8 = 120;
/// Four independent checkpoint reads overlap packing without occupying the dense weight pool.
const LANES: usize = 4;

const _: () = {
    assert!((LAYERS as usize * EXPERTS as usize).is_multiple_of(LANES));
    assert!((EXPERT_S as usize).is_multiple_of(TILE_SCALES));
    assert!(BITMAP_WORDS + SPILL_WORDS <= u32::MAX as usize);
};

/// Writes a scale tile, including exact replacements for every outlier.
fn pack_tile(src: &[u8; TILE_SCALES], dst: &mut [u32; TILE_WORDS], spill: &mut Vec<u32>) {
    let start = spill.len();
    dst[0] = start as u32;
    let base = u64::from_ne_bytes([BASE; 8]);
    for (block, chunk) in src.as_chunks::<32>().0.iter().enumerate() {
        let mut mask = 0_u32;
        for (i, bytes) in chunk.as_chunks::<8>().0.iter().enumerate() {
            let v = u64::from_le_bytes(*bytes) ^ base;
            mask |= (((v & LOW_BITS).wrapping_mul(GATHER) >> 56) as u32) << (8 * i);
            let mut different = v & !LOW_BITS;
            while different != 0 {
                let lane = different.trailing_zeros() as usize / 8;
                let offset = block * 32 + i * 8 + lane;
                spill.push((offset as u32) << 8 | u32::from(bytes[lane]));
                different &= !(0xff_u64 << (lane * 8));
            }
        }
        dst[block + 2] = mask;
    }
    // Dense exception lists cost more than raw bytes. The full tile length signals raw storage.
    if (spill.len() - start) * 4 >= TILE_SCALES {
        spill.truncate(start);
        spill.extend(
            src.as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b)),
        );
    }
    dst[1] = (spill.len() - start) as u32;
}

/// Shared append-only storage for exact exceptions and dense scale tiles.
struct Exceptions<'a> {
    /// Storage after the bitmaps, addressed in words.
    words: &'a mut [u32],
    /// Number of words assigned to completed experts.
    used: usize,
    /// Aligned input bytes read for completed experts.
    traffic: u64,
}
impl Exceptions<'_> {
    /// Commits a complete expert and returns its absolute offset in the Metal buffer.
    fn append(&mut self, values: &[u32], bytes: u64) -> Option<u32> {
        let start = self.used;
        let end = start.checked_add(values.len())?;
        let offset = u32::try_from(BITMAP_WORDS.checked_add(start)?).ok()?;
        self.words.get_mut(start..end)?.copy_from_slice(values);
        self.used = end;
        self.traffic += bytes;
        Some(offset)
    }
}

/// Reads the full, contiguous scale planes through the same bounded direct I/O as expert weights.
pub(super) fn read_planes(span: FileSpan, temp: &mut [u8]) -> (&[u8], u64) {
    use crate::engine::io::{IoPiece, io_read_piece, io_split_slice};
    assert_eq!(span.len, u64::from(EXPERT_S));
    let mut piece = [IoPiece::default()];
    let (count, offset) = io_split_slice(&mut piece, span.fd, span.off, span.len, temp).unwrap();
    assert_eq!(count, 1);
    // SAFETY: The splitter checked this exclusive buffer and produced exactly one piece.
    unsafe { io_read_piece(piece.as_mut_ptr().cast(), 0) };
    (&temp[offset as usize..][..EXPERT_S as usize], piece[0].len)
}

/// Populates the immutable scale bank before any command uses it.
fn prepare_scales(
    spans: &[[[FileSpan; EXPERT_SPANS]; EXPERTS as usize]],
    bank: &mut [u32],
    scratch: &mut [u8],
    stages: &mut [u8],
    report: bool,
) -> bool {
    let time = std::time::Instant::now();
    let (bitmaps, extra) = bank.split_at_mut(BITMAP_WORDS);
    let extra = Mutex::new(Exceptions {
        words: extra,
        used: 0,
        traffic: 0,
    });
    let overflow = AtomicBool::new(false);
    let jobs = LAYERS as usize * EXPERTS as usize / LANES;
    let size = crate::engine::io::io_region(u64::from(EXPERT_S)) as usize;
    assert!(scratch.len() >= LANES * size);
    std::thread::scope(|scope| {
        for (lane, (bits, tmp)) in bitmaps
            .chunks_exact_mut(jobs * TILE_WORDS * TILES_PER_EXPERT)
            .zip(scratch.chunks_exact_mut(size))
            .enumerate()
        {
            let extra = &extra;
            let overflow = &overflow;
            scope.spawn(move || {
                let mut exceptions = Vec::new();
                for (index, encoded) in bits
                    .as_chunks_mut::<{ TILE_WORDS * TILES_PER_EXPERT }>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    if overflow.load(Ordering::Relaxed) || crate::base::is_shutdown_requested() {
                        return;
                    }
                    let key = index + jobs * lane;
                    let p = spans[key / EXPERTS as usize][key % EXPERTS as usize][1];
                    let (scales, bytes) = read_planes(p, tmp);
                    exceptions.clear();
                    for (input, output) in scales
                        .as_chunks::<TILE_SCALES>()
                        .0
                        .iter()
                        .zip(encoded.as_chunks_mut::<TILE_WORDS>().0)
                    {
                        pack_tile(input, output, &mut exceptions);
                    }
                    let Some(offset) = extra
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .append(&exceptions, bytes)
                    else {
                        overflow.store(true, Ordering::Relaxed);
                        return;
                    };
                    for t in encoded.as_chunks_mut::<TILE_WORDS>().0 {
                        t[0] += offset;
                    }
                }
            });
        }
    });
    if overflow.into_inner() || crate::base::is_shutdown_requested() {
        return false;
    }
    let Exceptions {
        used: words,
        mut traffic,
        ..
    } = extra.into_inner().unwrap_or_else(|e| e.into_inner());
    for (key, dst) in stages
        .as_chunks_mut::<{ EXPERT_S as usize }>()
        .0
        .iter_mut()
        .enumerate()
    {
        if crate::base::is_shutdown_requested() {
            return false;
        }
        let p =
            spans[LAYERS as usize + key / DRAFT_EXPERTS as usize][key % DRAFT_EXPERTS as usize][1];
        let (src, bytes) = read_planes(p, &mut scratch[..size]);
        dst.copy_from_slice(src);
        traffic += bytes;
    }
    if report {
        eprintln!(
            "scale bank: {} bytes used, {} reserved including staging and drafts, {} bytes read in {:.3}s",
            (words + BITMAP_WORDS) * 4,
            bank.len() * 4 + stages.len() + scratch.len(),
            traffic,
            time.elapsed().as_secs_f64()
        );
    }
    true
}

/// Packed words and scratch space live as long as the loaded backbone.
struct ScaleStorage {
    /// Packed scale directory, bitmaps and exact replacements.
    bank: ClaimedGpuBuf,
    /// Expansion target for the default pass.
    layer: ClaimedGpuBuf,
    /// Untouched scales for the draft projections.
    stages: Option<ClaimedGpuBuf>,
}

/// Reclaimable scale workspace in the model memory account.
static mut SCALE_SLOT: MemorySlot = empty_memory_slot();
/// Owns the buffers referenced by the engine and its active pass.
static mut SCALE_STORAGE: Option<ScaleStorage> = None;

/// Maximum number of bytes in the packed scale table.
const BANK_BYTES: usize = (BITMAP_WORDS + SPILL_WORDS) * size_of::<u32>();
/// Uncompressed scales of all draft experts.
const STAGE_BYTES: usize = DRAFTS as usize * DRAFT_EXPERTS as usize * EXPERT_S as usize;

/// Account for each Metal buffer separately at page granularity.
fn storage_bytes(draft: bool) -> u64 {
    // SAFETY: The size conversion takes fixed plane lengths and accesses no GPU memory.
    unsafe {
        let stages = if draft {
            ops::gpu_round_up_to_pages(STAGE_BYTES)
        } else {
            0
        };
        (ops::gpu_round_up_to_pages(BANK_BYTES) + ops::gpu_round_up_to_pages(LAYER_BYTES) + stages)
            as u64
    }
}

/// Returns the fixed reservation even while the packed scales are unloaded.
///
/// # Safety
/// Only the engine thread may inspect the current layout and draft configuration.
pub(super) unsafe fn reserved_bytes() -> u64 {
    // SAFETY: The draft configuration persists through unload and reload.
    unsafe {
        if LAYOUT == Layout::Separate {
            0
        } else {
            storage_bytes(opt.draft != 0)
        }
    }
}

/// Active requests pin their scales. Required admission may count an idle
/// backbone and its scales together before evicting either.
///
/// # Safety
/// The context is the live backbone memory slot on the engine thread.
unsafe extern "C" fn scales_evictable(context: *mut c_void, needed: c_int) -> c_int {
    let backbone = context.cast::<MemorySlot>();
    // SAFETY: The backbone slot stays registered for the lifetime of these buffers.
    unsafe { c_int::from((*backbone).pins == 0 && (needed != 0 || memory_ready(backbone) == 0)) }
}

/// Releases the unreferenced bank and invalidates all indirect scale addresses.
///
/// # Safety
/// The backbone is unpinned, no pass is active and its commands have finished.
unsafe extern "C" fn unload_scales(_context: *mut c_void) {
    // SAFETY: The engine alone owns these non-owning descriptors and their backing allocations.
    unsafe {
        SCALE_BANK = EMPTY_BUF;
        SCALE_LAYER = EMPTY_BUF;
        SCALE_STAGE = EMPTY_BUF;
        layer_addr_gen = [u64::MAX; CACHE_LAYERS as usize];
        SCALE_STORAGE = None;
        ops::gpu_commit_residency(gpu);
    }
}

impl ScaleStorage {
    /// Allocates the full scale workspace or releases any partial claims.
    ///
    /// # Safety
    /// The registered scale slot and GPU must remain live until eviction.
    unsafe fn claim() -> Option<Self> {
        // SAFETY: The pinned backbone prevents eviction of this slot during admission.
        unsafe {
            let slot = &raw mut SCALE_SLOT;
            let bank = ClaimedGpuBuf::try_alloc_required(gpu, slot, BANK_BYTES)?;
            let layer = ClaimedGpuBuf::try_alloc_required(gpu, slot, LAYER_BYTES)?;
            let stages = if opt.draft != 0 {
                Some(ClaimedGpuBuf::try_alloc_required(gpu, slot, STAGE_BYTES)?)
            } else {
                None
            };
            Some(Self {
                bank,
                layer,
                stages,
            })
        }
    }

    /// Publishes the complete set after the worker joins.
    ///
    /// # Safety
    /// Only the pinned engine may install these buffers before inference.
    unsafe fn publish(self) {
        // SAFETY: The engine owns the pinned model and has not submitted work using these buffers.
        unsafe {
            self.bank.set_resident(true);
            self.layer.set_resident(true);
            if let Some(stages) = &self.stages {
                stages.set_resident(true);
            }
            SCALE_BANK = *self.bank.as_buf();
            SCALE_LAYER = *self.layer.as_buf();
            SCALE_STAGE = self.stages.as_ref().map_or(EMPTY_BUF, |s| *s.as_buf());
            SCALE_STORAGE = Some(self);
            memory_set_ready(&raw mut SCALE_SLOT, 1);
        }
    }
}

/// Loads the scale table alongside the dense weights on first use and after eviction.
///
/// # Safety
/// The engine owns the pinned backbone. The checkpoint and slot layout stay valid
/// until the worker joins. Only the initial load may change the slot layout.
pub(super) unsafe fn load_with_scales(load: impl FnOnce() -> bool) -> bool {
    // SAFETY: The engine has exclusive ownership of admission, layout and publication.
    unsafe {
        if ready() {
            return load();
        }
        let first = LAYOUT == Layout::Planned;
        let Some(mut storage) = ScaleStorage::claim() else {
            if !first || crate::base::is_shutdown_requested() {
                return false;
            }
            LAYOUT = Layout::Separate;
            return load();
        };
        let spans = core::slice::from_raw_parts(
            (&raw const expert_span).cast::<[[FileSpan; EXPERT_SPANS]; EXPERTS as usize]>(),
            CACHE_LAYERS as usize,
        );
        let bank = storage.bank.as_typed_slice_mut::<u32>();
        let scratch = storage.layer.as_mut_slice();
        let stage = storage
            .stages
            .as_mut()
            .map_or(&mut [][..], ClaimedGpuBuf::as_mut_slice);
        let report = opt.quiet == 0;
        let (loaded, packed) = std::thread::scope(|scope| {
            let worker = scope.spawn(move || prepare_scales(spans, bank, scratch, stage, report));
            let loaded = load();
            (loaded, worker.join().expect("scale reader"))
        });
        if !loaded || crate::base::is_shutdown_requested() {
            return false;
        }
        if !packed {
            // Only an unstarted store can still read scales from its original second span.
            if !first {
                return false;
            }
            LAYOUT = Layout::Separate;
            return true;
        }
        storage.publish();
        if first {
            K_SCALE_LAYER = gpu_find_kernel(gpu, c"expand_expert_scales".as_ptr());
            let layers = if opt.draft != 0 { CACHE_LAYERS } else { LAYERS };
            expert_spans = [1; CACHE_LAYERS as usize];
            // The middle of the three equal planes is the down projection.
            let matrix = u64::from(EXPERT_W / 3);
            rescan_layout(experts_store, layers, matrix..2 * matrix);
            LAYOUT = Layout::Packed;
        }
        true
    }
}

/// Packed native scale directory and pool.
pub(super) static mut SCALE_BANK: Buf = EMPTY_BUF;
/// Expanded scale bytes of the current backbone layer.
pub(super) static mut SCALE_LAYER: Buf = EMPTY_BUF;
/// Original scale bytes for the draft head.
pub(super) static mut SCALE_STAGE: Buf = EMPTY_BUF;
/// Metal expansion pipeline for the native scale cache.
pub(super) static mut K_SCALE_LAYER: c_int = 0;

/// Required admission can count an idle model's scales even before its backbone leaves.
#[test]
fn idle_scale_admission_preserves_active_weights() {
    use crate::memory::{
        MemoryAccount, MemoryAdmission, memory_account_init, memory_admit, memory_free, memory_new,
        memory_pin, memory_set_limit,
    };

    /// The controller releases these test reservations without a payload.
    unsafe extern "C" fn release(_: *mut c_void) {}

    // SAFETY: The local accounts and slots outlive all controller accesses and callbacks.
    unsafe {
        let memory = memory_new();
        let mut model = MemoryAccount::default();
        let mut other = MemoryAccount::default();
        let mut backbone = MemorySlot::default();
        let mut scales = MemorySlot::default();
        let mut request = MemorySlot::default();
        memory_account_init(memory, &raw mut model, c"model".as_ptr(), 0);
        memory_account_init(memory, &raw mut other, c"competitor".as_ptr(), 0);
        memory_set_limit(memory, 100);
        for slot in [&raw mut backbone, &raw mut scales, &raw mut request] {
            let account = if slot == &raw mut request {
                &raw mut other
            } else {
                &raw mut model
            };
            memory_slot_init(
                slot,
                account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"weights".as_ptr(),
                Some(release),
                ptr::null_mut(),
            );
        }
        scales.context = (&raw mut backbone).cast();
        scales.can_evict = Some(scales_evictable);
        let resident = [&raw mut backbone, &raw mut scales];
        let mode = MemoryAdmission::Required;
        assert_eq!(
            memory_admit(resident.as_ptr(), [80, 20].as_ptr(), 2, mode),
            1
        );
        memory_set_ready(&raw mut backbone, 1);
        memory_set_ready(&raw mut scales, 1);
        let wanted = [&raw mut request];
        memory_pin(&raw mut backbone, 1);
        assert_eq!(memory_admit(wanted.as_ptr(), &100, 1, mode), 0);
        assert_eq!(memory_ready(&raw const backbone), 1);
        assert_eq!(memory_ready(&raw const scales), 1);
        memory_pin(&raw mut backbone, 0);
        assert_eq!(memory_admit(wanted.as_ptr(), &100, 1, mode), 1);
        assert_eq!(memory_ready(&raw const backbone), 0);
        assert_eq!(memory_ready(&raw const scales), 0);
        assert_eq!(memory_usage(memory).committed, 100);
        memory_free(memory);
    }
}

/// Checks the native scale bitmap, exact exceptions and byte fallback at the size boundary.
#[test]
fn exact_scale_tile() {
    let mut encoded = [0u32; TILE_WORDS];
    let mut spill = Vec::new();
    let mut values = core::array::from_fn(|i| BASE + ((i ^ (i >> 2)) & 1) as u8);
    for count in [0, 1, TILE_SCALES / 4 - 1, TILE_SCALES / 4, TILE_SCALES] {
        for (i, b) in values[..count].iter_mut().rev().enumerate() {
            *b = (i % BASE as usize) as u8;
        }
        pack_tile(&values, &mut encoded, &mut spill);
        let start = encoded[0] as usize;
        let n = encoded[1] as usize;
        assert_eq!(n, count.min(TILE_SCALES / 4));
        let mut actual = [0u8; TILE_SCALES];
        if n == TILE_SCALES / 4 {
            for (chunk, word) in actual
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&spill[start..])
            {
                *chunk = word.to_le_bytes();
            }
        } else {
            for (i, b) in actual.iter_mut().enumerate() {
                *b = BASE + ((encoded[i / 32 + 2] >> (i % 32)) & 1) as u8;
            }
            for &entry in &spill[start..] {
                actual[(entry >> 8) as usize] = entry as u8;
            }
        }
        assert_eq!(values, actual);
    }
}

/// Tests that only exact native projections with enough room enter compression.
#[test]
fn scale_layout_eligibility() {
    let mut options = DeepSeekOptions {
        experts: ptr::null(),
        substitute: 0.,
        ced: 0,
        prefill_prune: 0,
        packed_state_rows: 0,
    };
    let minimum = 1024;
    let reservation = 4096;
    let total = minimum + reservation;
    assert_eq!(plan(options, minimum, reservation, total), Layout::Planned);
    assert_eq!(
        plan(options, minimum, reservation, total - 1),
        Layout::Separate
    );
    assert_eq!(
        plan(options, u64::MAX, reservation, u64::MAX),
        Layout::Separate
    );
    options.experts = c"override.gguf".as_ptr();
    assert_eq!(plan(options, minimum, reservation, total), Layout::Separate);
    options.experts = ptr::null();
    options.substitute = 0.1;
    assert_eq!(plan(options, minimum, reservation, total), Layout::Separate);
}

/// No partial expert can be published when the exception pool is exhausted.
#[test]
fn insufficient_exception_capacity() {
    let mut words = [0u32; 3];
    let mut pool = Exceptions {
        words: &mut words,
        used: 0,
        traffic: 0,
    };
    assert_eq!(pool.append(&[1, 2], 100), Some(BITMAP_WORDS as u32));
    assert_eq!(pool.append(&[3, 4], 100), None);
    assert_eq!((pool.used, pool.traffic), (2, 100));
    assert_eq!(pool.words, &[1, 2, 0]);
    assert_eq!(pool.append(&[5], 100), Some(BITMAP_WORDS as u32 + 2));
    assert_eq!(pool.append(&[], 100), Some(BITMAP_WORDS as u32 + 3));
}
