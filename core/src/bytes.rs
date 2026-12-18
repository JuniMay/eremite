//! Strongly typed byte counts and execution quantities.
//!
//! Each memory counter carries its own zero-cost newtype so the compiler
//! prevents mixing distinct meanings such as free RAM (`FreeBytes`), kept OS
//! file cache (`KeptFileCacheBytes`), reclaimable file cache
//! (`ReclaimableFileBytes`), guard-pool memory (`GuardPoolBytes`), external
//! availability (`ExternalAvailableBytes`), total usable memory
//! (`UsableBytes`), logical sizes (`LogicalBytes`), and sector-padded I/O
//! allocations (`AlignedIoBytes`).
//!
//! ```compile_fail
//! use eremite_core::bytes::{AlignedIoBytes, LogicalBytes};
//! let logical = LogicalBytes::new(4096);
//! let _: AlignedIoBytes = logical;
//! ```
//!
//! ```compile_fail
//! use eremite_core::bytes::{ExternalAvailableBytes, FreeBytes, ReclaimableFileBytes, ReserveBytes};
//! let free = FreeBytes::new(1024);
//! let file = eremite_core::bytes::FileCacheBytes::new(8192)
//!     .reclaimable_above(eremite_core::bytes::KeptFileCacheBytes::new(0));
//! let ext = ExternalAvailableBytes::new(free, file);
//! let reserve = ReserveBytes::new(4096);
//! // Reserve shortfall for synchronous guard release must inspect FreeBytes, not ExternalAvailableBytes.
//! let _ = reserve.shortfall_for_free(ext);
//! ```
//!
//! ```compile_fail
//! use eremite_core::bytes::{FreeBytes, ReclaimableFileBytes};
//! let _: ReclaimableFileBytes = FreeBytes::new(1024);
//! ```
//!
//! ```compile_fail
//! use eremite_core::bytes::MaxDrafts;
//! const TOO_MANY: MaxDrafts = MaxDrafts::exact::<16>();
//! let _ = TOO_MANY;
//! ```
//!
//! ```compile_fail
//! use eremite_core::bytes::{ActiveExpertsPerLayer, RouteSlotsPerRow};
//! let topk = ActiveExpertsPerLayer::exact::<8>();
//! let _: RouteSlotsPerRow = topk;
//! ```
//!
//! ```compile_fail
//! use eremite_core::bytes::RouteSlotsPerRow;
//! let _ = RouteSlotsPerRow(core::num::NonZeroUsize::new(8).unwrap());
//! ```

#![forbid(unsafe_code)]

use core::num::NonZeroUsize;

/// Bytes per mebibyte for fractional memory reports.
pub const MIB: f64 = (1_u64 << 20) as f64;
/// Bytes per gibibyte for fractional budgets and memory reports.
pub const GIB: f64 = (1_u64 << 30) as f64;

/// Direct-I/O sector size on Apple silicon (16 KiB).
pub const IO_SECTOR_BYTES: u64 = 16 * 1024;

/// Number of flanking sectors added around an unaligned direct-I/O read span.
const IO_REGION_PADDING_SECTORS: u64 = 2;

pub use crate::limits::MAX_DRAFT_CEILING;

/// Logical unpadded byte length of a tensor, buffer payload, or transfer.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct LogicalBytes(u64);

impl LogicalBytes {
    /// Wraps a raw logical byte count.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw logical byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Saturating addition of two logical byte lengths.
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }
}

/// Sector-padded byte length required for direct uncached disk I/O buffers.
///
/// Constructible only from [`LogicalBytes`] through padding helpers so callers
/// cannot accidentally admit a logical length while allocating a larger padded
/// buffer.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct AlignedIoBytes(u64);

impl AlignedIoBytes {
    /// Pads `logical` for an arbitrary unaligned direct-I/O read, adding two
    /// flanking sectors (`IO_REGION` semantics) and rounding up to
    /// [`IO_SECTOR_BYTES`].
    pub const fn region_for(logical: LogicalBytes) -> Self {
        let pad = IO_REGION_PADDING_SECTORS * IO_SECTOR_BYTES;
        let widened = logical.0.saturating_add(pad);
        let mask = IO_SECTOR_BYTES - 1;
        Self(widened.saturating_add(mask) & !mask)
    }

    /// Rounds `logical` up to the next multiple of [`IO_SECTOR_BYTES`].
    pub const fn round_up_sector(logical: LogicalBytes) -> Self {
        let mask = IO_SECTOR_BYTES - 1;
        Self(logical.0.saturating_add(mask) & !mask)
    }

    /// Returns the raw sector-padded byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Converts this padded allocation size into [`ModelBytes`].
    pub const fn as_model_bytes(self) -> ModelBytes {
        ModelBytes(self.0)
    }
}

/// Page-aligned GPU or virtual-memory allocation size in bytes.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct PageAlignedBytes(u64);

impl PageAlignedBytes {
    /// Rounds `logical` up to a multiple of `page_size` (which must be a
    /// non-zero power of two).
    pub const fn round_up(logical: LogicalBytes, page_size: u64) -> Option<Self> {
        if page_size == 0 || !page_size.is_power_of_two() {
            return None;
        }
        let mask = page_size - 1;
        Some(Self(logical.0.saturating_add(mask) & !mask))
    }

    /// Returns the raw page-aligned byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Converts this page-aligned allocation size into [`ModelBytes`].
    pub const fn as_model_bytes(self) -> ModelBytes {
        ModelBytes(self.0)
    }

    /// Converts this page-aligned allocation size into [`StateBytes`].
    pub const fn as_state_bytes(self) -> StateBytes {
        StateBytes(self.0)
    }
}

/// Immediately free physical memory reported by the OS (excludes file cache
/// and guard pool).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct FreeBytes(u64);

impl FreeBytes {
    /// Wraps a raw OS free-page byte count.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Saturating subtraction when accounting for bytes consumed since a read.
    pub const fn saturating_sub_raw(self, used: u64) -> Self {
        Self(self.0.saturating_sub(used))
    }

    /// Saturating addition when accounting for bytes freed since a read.
    pub const fn saturating_add_raw(self, freed: u64) -> Self {
        Self(self.0.saturating_add(freed))
    }
}

/// Total file-backed page cache reported by the OS.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct FileCacheBytes(u64);

impl FileCacheBytes {
    /// Wraps a raw OS file-cache byte count.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Computes the portion of file cache strictly above `kept`.
    pub const fn reclaimable_above(self, kept: KeptFileCacheBytes) -> ReclaimableFileBytes {
        ReclaimableFileBytes(self.0.saturating_sub(kept.0))
    }

    /// Promotes this observed file cache level into a kept floor when the OS
    /// refused to reclaim it.
    pub const fn as_kept_floor(self) -> KeptFileCacheBytes {
        KeptFileCacheBytes(self.0)
    }
}

/// File-cache floor retained for the operating system until macOS drains it.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct KeptFileCacheBytes(u64);

impl KeptFileCacheBytes {
    /// Wraps a raw kept file-cache floor in bytes.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the larger of two floors.
    pub const fn max(self, other: Self) -> Self {
        if self.0 >= other.0 { self } else { other }
    }

    /// Returns the smaller of two floors.
    pub const fn min(self, other: Self) -> Self {
        if self.0 <= other.0 { self } else { other }
    }
}

/// File-backed page cache above the kept floor considered reclaimable.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ReclaimableFileBytes(u64);

impl ReclaimableFileBytes {
    /// Zero reclaimable file cache.
    pub const ZERO: Self = Self(0);

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Incompressible anonymous memory currently held by the releasable guard pool.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct GuardPoolBytes(u64);

impl GuardPoolBytes {
    /// Zero occupied guard memory.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw guard-pool byte count.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Saturating addition of guard bytes.
    pub const fn saturating_add(self, rhs: u64) -> Self {
        Self(self.0.saturating_add(rhs))
    }
}

/// External memory available outside the guard pool: `free + reclaimable_file`.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ExternalAvailableBytes(u64);

impl ExternalAvailableBytes {
    /// Combines immediately free RAM and reclaimable file cache.
    pub const fn new(free: FreeBytes, reclaimable: ReclaimableFileBytes) -> Self {
        Self(free.0.saturating_add(reclaimable.0))
    }

    /// Wraps only `free` when a squeeze proves current file cache is kept.
    pub const fn free_only(free: FreeBytes) -> Self {
        Self(free.0)
    }

    /// Returns the raw external available byte count.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Total memory usable by eremite: `free + reclaimable_file + guard_pool`.
///
/// Decomposes explicitly rather than exposing untyped subtraction so callers
/// cannot mistake `usable - free` for reclaimable file cache alone.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct UsableBytes {
    /// Immediately free physical RAM.
    free: FreeBytes,
    /// Reclaimable OS file cache above the kept floor.
    reclaimable_file: ReclaimableFileBytes,
    /// Synchronously releasable guard-pool bytes.
    guard_pool: GuardPoolBytes,
}

impl UsableBytes {
    /// Builds a usable-memory reading from its three distinct components.
    pub const fn from_parts(
        free: FreeBytes,
        reclaimable_file: ReclaimableFileBytes,
        guard_pool: GuardPoolBytes,
    ) -> Self {
        Self {
            free,
            reclaimable_file,
            guard_pool,
        }
    }

    /// Returns the immediately free component.
    pub const fn free(self) -> FreeBytes {
        self.free
    }

    /// Returns the reclaimable file-cache component (excluding the guard pool).
    pub const fn reclaimable_file(self) -> ReclaimableFileBytes {
        self.reclaimable_file
    }

    /// Returns the guard-pool component.
    pub const fn guard_pool(self) -> GuardPoolBytes {
        self.guard_pool
    }

    /// Returns external available bytes (`free + reclaimable_file`).
    pub const fn external(self) -> ExternalAvailableBytes {
        ExternalAvailableBytes::new(self.free, self.reclaimable_file)
    }

    /// Returns the saturating total usable bytes across all three components.
    pub const fn total(self) -> u64 {
        self.free
            .0
            .saturating_add(self.reclaimable_file.0)
            .saturating_add(self.guard_pool.0)
    }
}

/// Memory reserve kept free for other programs on the machine.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ReserveBytes(u64);

impl ReserveBytes {
    /// Wraps a raw reserve size in bytes.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns how many bytes `free` falls below this reserve.
    ///
    /// Takes [`FreeBytes`] rather than [`ExternalAvailableBytes`] so guard-pool
    /// claims release guard chunks before pushing macOS to evict file cache.
    pub const fn shortfall_for_free(self, free: FreeBytes) -> u64 {
        self.0.saturating_sub(free.0)
    }

    /// Returns how many bytes `external` falls below this reserve.
    pub const fn shortfall_for_external(self, external: ExternalAvailableBytes) -> u64 {
        self.0.saturating_sub(external.0)
    }

    /// Returns how many bytes of total `usable` memory sit above this reserve.
    pub const fn room_in_total(self, usable_total: u64) -> u64 {
        usable_total.saturating_sub(self.0)
    }
}

/// Bytes counted toward a model's weights, expert cache, or pass workspace.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ModelBytes(u64);

impl ModelBytes {
    /// Zero model bytes.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw model byte count.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Checked addition of model byte counts.
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        match self.0.checked_add(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Saturating addition of model byte counts.
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    /// Saturating subtraction of model byte counts.
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

/// Bytes counted toward per-request or per-session state (such as KV pages).
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct StateBytes(u64);

impl StateBytes {
    /// Zero state bytes.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw state byte count.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Returns the raw byte count.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Saturating addition of state byte counts.
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }
}

/// Strictly positive number of token rows in one forward pass.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct PassRows(NonZeroUsize);

impl PassRows {
    /// Single-row decode pass count.
    pub const ONE: Self = Self(NonZeroUsize::MIN);

    /// Wraps `rows`, returning `None` when zero.
    pub const fn new(rows: usize) -> Option<Self> {
        match NonZeroUsize::new(rows) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Compile-time validated non-zero row count.
    pub const fn exact<const N: usize>() -> Self {
        match NonZeroUsize::new(N) {
            Some(nz) => Self(nz),
            None => panic!("PassRows must be at least 1"),
        }
    }

    /// Returns the raw positive row count.
    pub const fn get(self) -> usize {
        self.0.get()
    }

    /// Halves the row count rounding up, clamping at `1`.
    pub const fn halved(self) -> Self {
        let next = self.0.get().div_ceil(2);
        match NonZeroUsize::new(next) {
            Some(nz) => Self(nz),
            None => Self::ONE,
        }
    }

    /// Returns the smaller of two row counts.
    pub const fn min(self, other: Self) -> Self {
        if self.0.get() <= other.0.get() {
            self
        } else {
            other
        }
    }
}

/// Maximum draft-head proposals per pass supported by a model family (`0..=15`).
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct MaxDrafts(u8);

impl MaxDrafts {
    /// Family without a draft head.
    pub const NONE: Self = Self(0);

    /// Wraps `count` when within `0..=MAX_DRAFT_CEILING`.
    pub const fn new(count: u8) -> Option<Self> {
        if count <= MAX_DRAFT_CEILING {
            Some(Self(count))
        } else {
            None
        }
    }

    /// Compile-time validated family draft ceiling (`0..=15`).
    pub const fn exact<const N: u8>() -> Self {
        assert!(
            N <= MAX_DRAFT_CEILING,
            "MaxDrafts exceeds MAX_DRAFT_CEILING"
        );
        Self(N)
    }

    /// Returns the raw maximum draft count.
    pub const fn get(self) -> u8 {
        self.0
    }

    /// Clamps a requested draft count into `0..=self.get()`.
    pub const fn clamp_count(self, requested: u8) -> DraftCount {
        if requested <= self.0 {
            DraftCount(requested)
        } else {
            DraftCount(self.0)
        }
    }

    /// Validates `requested <= self.get()`.
    pub const fn try_count(self, requested: u8) -> Option<DraftCount> {
        if requested <= self.0 {
            Some(DraftCount(requested))
        } else {
            None
        }
    }
}

/// Draft-head proposal count already bounded against a model's [`MaxDrafts`].
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct DraftCount(u8);

impl DraftCount {
    /// Zero drafts (plain single-token decoding).
    pub const ZERO: Self = Self(0);

    /// Returns the validated draft count.
    pub const fn get(self) -> u8 {
        self.0
    }
}

/// Count of decoder or routed layers in a model or expert store.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct LayerCount(usize);

impl LayerCount {
    /// Wraps a raw layer count.
    pub const fn new(count: usize) -> Self {
        Self(count)
    }

    /// Returns the raw layer count.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Token identifier produced by a tokenizer or sampler.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct TokenId(pub i32);

/// Zero-based sequence position in tokens.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct TokenPos(pub usize);

/// Vocabulary size in tokens (strictly positive).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct VocabSize(NonZeroUsize);

impl VocabSize {
    /// Wraps `size`, returning `None` when zero.
    pub const fn new(size: usize) -> Option<Self> {
        match NonZeroUsize::new(size) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the raw positive vocabulary size.
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Number of layers containing routed MoE experts (strictly positive).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct RoutedLayers(NonZeroUsize);

impl RoutedLayers {
    /// Wraps `count`, returning `None` when zero.
    pub const fn new(count: usize) -> Option<Self> {
        match NonZeroUsize::new(count) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Compile-time validated positive routed-layer count.
    pub const fn exact<const N: usize>() -> Self {
        assert!(N > 0, "RoutedLayers must be >= 1");
        match NonZeroUsize::new(N) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    /// Returns the raw routed-layer count.
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Active routed experts selected per layer for one token (`topk`, strictly positive).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ActiveExpertsPerLayer(NonZeroUsize);

impl ActiveExpertsPerLayer {
    /// Wraps `count`, returning `None` when zero.
    pub const fn new(count: usize) -> Option<Self> {
        match NonZeroUsize::new(count) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Compile-time validated positive per-layer active expert count.
    pub const fn exact<const N: usize>() -> Self {
        assert!(N > 0, "ActiveExpertsPerLayer must be >= 1");
        match NonZeroUsize::new(N) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    /// Returns the raw active expert count per layer.
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Total routed experts defined in each routed layer (strictly positive).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ExpertsPerLayer(NonZeroUsize);

impl ExpertsPerLayer {
    /// Wraps `count`, returning `None` when zero.
    pub const fn new(count: usize) -> Option<Self> {
        match NonZeroUsize::new(count) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Compile-time validated positive per-layer expert pool size.
    pub const fn exact<const N: usize>() -> Self {
        assert!(N > 0, "ExpertsPerLayer must be >= 1");
        match NonZeroUsize::new(N) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    /// Returns the raw total expert count per layer.
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Total route slots recorded per decoded token across all routed layers
/// (`routed_layers * active_per_layer`).
///
/// Constructible only via [`RoutedGeometry::slots_per_row`] so callers cannot
/// pass a per-layer `topk` where full-model route slots are required.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct RouteSlotsPerRow(NonZeroUsize);

impl RouteSlotsPerRow {
    /// Returns the total route slots per decoded token.
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Complete static MoE routing geometry for one model family.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RoutedGeometry {
    /// Number of routed MoE layers.
    routed_layers: RoutedLayers,
    /// Active experts routed per layer per token (`topk`).
    active_per_layer: ActiveExpertsPerLayer,
    /// Total routed experts defined per layer.
    experts_per_layer: ExpertsPerLayer,
}

impl RoutedGeometry {
    /// Builds a validated routing geometry (`active_per_layer <= experts_per_layer`
    /// and non-overflowing `routed_layers * active_per_layer`).
    pub const fn new(
        routed_layers: RoutedLayers,
        active_per_layer: ActiveExpertsPerLayer,
        experts_per_layer: ExpertsPerLayer,
    ) -> Self {
        assert!(
            active_per_layer.get() <= experts_per_layer.get(),
            "ActiveExpertsPerLayer must not exceed ExpertsPerLayer"
        );
        assert!(
            routed_layers
                .get()
                .checked_mul(active_per_layer.get())
                .is_some(),
            "RoutedGeometry slots_per_row overflow"
        );
        Self {
            routed_layers,
            active_per_layer,
            experts_per_layer,
        }
    }

    /// Returns the number of routed MoE layers.
    pub const fn routed_layers(self) -> RoutedLayers {
        self.routed_layers
    }

    /// Returns the number of active experts selected per layer per token.
    pub const fn active_per_layer(self) -> ActiveExpertsPerLayer {
        self.active_per_layer
    }

    /// Returns the total experts defined in each routed layer.
    pub const fn experts_per_layer(self) -> ExpertsPerLayer {
        self.experts_per_layer
    }

    /// Computes the total route slots per decoded token (`routed_layers * active_per_layer`).
    pub const fn slots_per_row(self) -> RouteSlotsPerRow {
        let total = self.routed_layers.get() * self.active_per_layer.get();
        match NonZeroUsize::new(total) {
            Some(nz) => RouteSlotsPerRow(nz),
            None => unreachable!(),
        }
    }

    /// Compares two routing geometries in `const` evaluation.
    pub const fn equals(self, other: Self) -> bool {
        self.routed_layers.get() == other.routed_layers.get()
            && self.active_per_layer.get() == other.active_per_layer.get()
            && self.experts_per_layer.get() == other.experts_per_layer.get()
    }
}

/// Bounded mutable route-telemetry buffers sized strictly to a [`RoutedGeometry`].
pub struct RouteRowMut<'a> {
    /// Declared routing geometry sizing both slices.
    geometry: RoutedGeometry,
    /// Writable expert IDs (`len == geometry.slots_per_row().get()`).
    ids: &'a mut [u16],
    /// Writable residency source codes (`len == geometry.slots_per_row().get()`).
    sources: &'a mut [u8],
}

impl<'a> RouteRowMut<'a> {
    /// Wraps `ids` and `sources`, returning `None` unless both match `geometry.slots_per_row()`.
    pub fn new(
        geometry: RoutedGeometry,
        ids: &'a mut [u16],
        sources: &'a mut [u8],
    ) -> Option<Self> {
        let expected = geometry.slots_per_row().get();
        if ids.len() != expected || sources.len() != expected {
            return None;
        }
        Some(Self {
            geometry,
            ids,
            sources,
        })
    }

    /// Returns the routing geometry enforced by this view.
    pub const fn geometry(&self) -> RoutedGeometry {
        self.geometry
    }

    /// Returns the exact number of route slots in both slices.
    pub const fn len(&self) -> usize {
        self.geometry.slots_per_row().get()
    }

    /// Returns `false` because [`RouteSlotsPerRow`] is always non-zero.
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Copies flat `ids` and `sources` slices after verifying exact length match.
    pub fn copy_from(&mut self, ids: &[u16], sources: &[u8]) -> bool {
        if ids.len() != self.ids.len() || sources.len() != self.sources.len() {
            return false;
        }
        self.ids.copy_from_slice(ids);
        self.sources.copy_from_slice(sources);
        true
    }

    /// Copies `[layer][topk]` matrices into the flat output slices after verifying
    /// `L == routed_layers` and `K == active_per_layer`.
    pub fn copy_layers<const L: usize, const K: usize>(
        &mut self,
        ids: &[[u16; K]; L],
        sources: &[[u8; K]; L],
    ) -> bool {
        if L != self.geometry.routed_layers().get() || K != self.geometry.active_per_layer().get() {
            return false;
        }
        for (layer_idx, (src_ids, src_from)) in ids.iter().zip(sources.iter()).enumerate() {
            let start = layer_idx * K;
            let end = start + K;
            self.ids[start..end].copy_from_slice(src_ids);
            self.sources[start..end].copy_from_slice(src_from);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn io_alignment_pads_and_rounds_to_sector() {
        let logical = LogicalBytes::new(100);
        let region = AlignedIoBytes::region_for(logical);
        assert_eq!(region.get(), 3 * IO_SECTOR_BYTES);
        assert_eq!(
            AlignedIoBytes::round_up_sector(logical).get(),
            IO_SECTOR_BYTES
        );
        assert_eq!(
            AlignedIoBytes::round_up_sector(LogicalBytes::new(IO_SECTOR_BYTES)).get(),
            IO_SECTOR_BYTES
        );
    }

    #[test]
    fn usable_bytes_keeps_file_cache_and_guard_pool_distinct() {
        let free = FreeBytes::new(26);
        let file = FileCacheBytes::new(50);
        let kept = KeptFileCacheBytes::new(40);
        let reclaimable = file.reclaimable_above(kept);
        let guard = GuardPoolBytes::new(28);
        let usable = UsableBytes::from_parts(free, reclaimable, guard);
        assert_eq!(reclaimable.get(), 10);
        assert_eq!(usable.external().get(), 36);
        assert_eq!(usable.total(), 64);
        assert_eq!(usable.reclaimable_file().get(), 10);
        assert_eq!(usable.guard_pool().get(), 28);
    }

    #[test]
    fn reserve_shortfall_for_free_ignores_reclaimable_file_cache() {
        let reserve = ReserveBytes::new(2_000);
        let free = FreeBytes::new(500);
        let reclaimable = FileCacheBytes::new(10_000).reclaimable_above(KeptFileCacheBytes::new(0));
        let ext = ExternalAvailableBytes::new(free, reclaimable);
        assert_eq!(reserve.shortfall_for_external(ext), 0);
        assert_eq!(reserve.shortfall_for_free(free), 1_500);
    }

    #[test]
    fn pass_rows_and_draft_limits_enforce_bounds() {
        assert!(PassRows::new(0).is_none());
        let rows = PassRows::exact::<5>();
        assert_eq!(rows.halved().get(), 3);
        assert_eq!(PassRows::ONE.halved().get(), 1);

        assert!(MaxDrafts::new(16).is_none());
        let ds = MaxDrafts::exact::<5>();
        assert_eq!(ds.clamp_count(9).get(), 5);
        assert!(ds.try_count(6).is_none());
        assert_eq!(ds.try_count(5).unwrap().get(), 5);
    }

    #[test]
    fn routed_geometry_and_route_row_mut_enforce_slot_counts() {
        let geom = RoutedGeometry::new(
            RoutedLayers::exact::<40>(),
            ActiveExpertsPerLayer::exact::<8>(),
            ExpertsPerLayer::exact::<256>(),
        );
        assert_eq!(geom.slots_per_row().get(), 320);

        let mut short_ids = vec![0u16; 8];
        let mut short_src = vec![0u8; 8];
        assert!(RouteRowMut::new(geom, &mut short_ids, &mut short_src).is_none());

        let small = RoutedGeometry::new(
            RoutedLayers::exact::<2>(),
            ActiveExpertsPerLayer::exact::<3>(),
            ExpertsPerLayer::exact::<16>(),
        );
        let mut ids = vec![0u16; 6];
        let mut src = vec![0u8; 6];
        let mut row = RouteRowMut::new(small, &mut ids, &mut src).expect("exact slices");
        assert!(!row.copy_from(&[1, 2], &[0, 0]));
        assert!(row.copy_layers(&[[10, 11, 12], [20, 21, 22]], &[[0, 1, 2], [3, 0, 1]]));
        assert_eq!(ids, vec![10, 11, 12, 20, 21, 22]);
        assert_eq!(src, vec![0, 1, 2, 3, 0, 1]);
    }
}
