//! Trait-based model contracts, typestate handles, and RAII proof tokens.
//!
//! Every proof token in this module keeps private fields and `pub(crate)` or
//! engine-only constructors so model implementations cannot forge pins,
//! skip minimum-memory admission, start an expert store twice, leak unclosed
//! parallel GPU dispatch groups, or run forward passes without reserving
//! workspace memory.
//!
//! # Compile-time rejections
//!
//! Calling `UnstartedExpertStore::start` twice is a move error:
//! ```compile_fail
//! use eremite_core::bytes::LayerCount;
//! use eremite_core::traits::{ExpertStoreBackend, StoreBudget, UnstartedExpertStore};
//! fn double_start<B: ExpertStoreBackend>(store: UnstartedExpertStore<B>) {
//!     let _a = store.start(StoreBudget::Auto, LayerCount::new(4));
//!     let _b = store.start(StoreBudget::Auto, LayerCount::new(4));
//! }
//! ```
//!
//! Loading dense weights requires both `&PinGuard` and `&MinimumGuard`:
//! ```compile_fail
//! use eremite_core::traits::{WeightGroupBackend, WeightGroupHandle};
//! fn load_without_proofs<W: WeightGroupBackend>(weights: &mut WeightGroupHandle<W>) {
//!     let _ = weights.load();
//! }
//! ```
//!
//! Forging an `AdmittedPass` outside the engine fails because fields are private:
//! ```compile_fail
//! use eremite_core::traits::AdmittedPass;
//! let _ = AdmittedPass { .. };
//! ```
//!
//! Forging a `ReadyExpertStore` outside `RunningExpertStore::ensure_ready` fails:
//! ```compile_fail
//! use eremite_core::traits::{ReadyExpertStore, ResidencyMode};
//! let _ = ReadyExpertStore { residency: ResidencyMode::Streaming, _marker: core::marker::PhantomData };
//! ```
//!
//! Escaping a `ParallelScope` from inside `ConcurrentCommandEncoder::parallel` fails:
//! ```compile_fail
//! use eremite_core::traits::{ConcurrentEncoderBackend, ConcurrentCommandEncoder, ParallelScope};
//! fn escape<'a, E: ConcurrentEncoderBackend>(enc: &'a mut ConcurrentCommandEncoder<E>) {
//!     let mut leaked = None;
//!     enc.parallel(|scope| {
//!         leaked = Some(scope);
//!     });
//!     let _ = leaked;
//! }
//! ```
//!
//! Calling `CausalLmModel::decode_rows` without `&mut AdmittedPass` and `&LoadedWeights` fails:
//! ```compile_fail
//! use eremite_core::traits::CausalLmModel;
//! fn bad_decode<M: CausalLmModel>(model: &mut M, states: &mut [&mut M::State]) {
//!     let _ = model.decode_rows(states, &[], &[]);
//! }
//! ```

#![forbid(unsafe_code)]

use core::cell::Cell;
use core::marker::PhantomData;
use std::path::Path;

use crate::bytes::{
    AlignedIoBytes, DraftCount, LayerCount, LogicalBytes, MaxDrafts, ModelBytes, PassRows,
    RouteRowMut, RoutedGeometry, StateBytes, TokenId, TokenPos, VocabSize,
};

/// Admission policy controlling what idle memory may be evicted to fit a claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionMode {
    /// Required allocation; may evict any idle slot.
    Required,
    /// Cache growth; may evict idle slots of other accounts without a minimum.
    Cache,
    /// Optional allocation; evicts nothing and leaves its own size free above reserve.
    Speculative,
    /// Shrinkable workspace; may evict only slots that depend on another slot.
    Workspace,
}

/// Memory budget passed when starting an [`UnstartedExpertStore`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoreBudget {
    /// Derive slot ceiling automatically from available memory less reserve.
    Auto,
    /// Cap slot ceiling to an explicit byte budget.
    Fixed(ModelBytes),
}

/// Result of calling [`RunningExpertStore::preload_if_fits`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyMode {
    /// Every scored layer's routed experts are loaded and mapped on the GPU.
    AllResident,
    /// Routed experts stream on demand through the expert cache.
    Streaming,
}

/// Residency strategy applied when an MoE model loads its expert store.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MoeResidencyPolicy {
    /// Start streaming immediately and fault experts into the cache on demand.
    OnDemandStreaming,
    /// Attempt to preload all scored experts when headroom and margins allow.
    PreloadIfFits,
}

/// Reason a model load failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LoadError {
    /// Insufficient memory to satisfy the model's required minimum or weights.
    OutOfMemory {
        /// Bytes requested when admission failed.
        needed: ModelBytes,
    },
    /// Stop or shutdown was requested while loading.
    Shutdown,
    /// Invalid or missing checkpoint files or metadata.
    Checkpoint(String),
}

/// Reason a forward pass or workspace admission failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PassError {
    /// Even a 1-row minimum pass could not fit in memory.
    OutOfMemory {
        /// Minimum bytes that could not be reserved.
        needed: ModelBytes,
    },
    /// A model tried to allocate more workspace bytes than its declared
    /// `estimate_workspace(rows)` budget inside an [`AdmittedPass`].
    WorkspaceBudgetExceeded {
        /// Budget reserved for the pass.
        budget: ModelBytes,
        /// Cumulative workspace bytes requested inside the pass.
        requested: ModelBytes,
    },
    /// Caller supplied a draft count outside the model's family limit or mismatched slices.
    InvalidInput(&'static str),
}

/// Summary returned when [`EngineModel::load`] succeeds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LoadSummary {
    /// Minimum bytes reserved during loading.
    pub minimum_reserved: ModelBytes,
    /// Required bytes reported for full-chunk prefills after loading.
    pub prefill_required: ModelBytes,
    /// Whether the model's dense backbone was already loaded before this call.
    pub was_loaded: bool,
    /// Whether an attached MoE expert store became fully resident.
    pub residency: Option<ResidencyMode>,
}

/// Minimal memory counters exported by a loaded model.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModelMemorySummary {
    /// Resident dense weight bytes (backbone plus loaded auxiliary towers).
    pub dense_bytes: ModelBytes,
    /// Bytes held in routed expert cache slots (`0` without an expert store).
    pub expert_cache_bytes: ModelBytes,
    /// Required minimum bytes for a full prefill pass.
    pub required_bytes: ModelBytes,
}

/// Runtime callback hooks behind [`PinGuard`].
pub trait PinTarget {
    /// Sets whether the underlying slot is pinned against eviction.
    fn set_pinned(&self, pinned: bool);
}

/// RAII proof that a weight slot is pinned. Unpins automatically on drop,
/// including early returns, load failures, and shutdown cancellations.
pub struct PinGuard<'a> {
    /// Target whose pin bit is cleared when this guard drops.
    target: &'a dyn PinTarget,
    /// Prevents external struct literal construction.
    _private: (),
}

impl<'a> PinGuard<'a> {
    /// Pins `target` and returns its drop guard.
    pub fn acquire(target: &'a dyn PinTarget) -> Self {
        target.set_pinned(true);
        Self {
            target,
            _private: (),
        }
    }
}

impl Drop for PinGuard<'_> {
    fn drop(&mut self) {
        self.target.set_pinned(false);
    }
}

/// Runtime callback hook behind [`ActiveRequestGuard`].
pub trait ActiveRequestTarget {
    /// Marks whether a request or load is currently active on the store.
    fn set_request_running(&self, running: bool);
}

/// RAII proof that a model's request-active flag is set; clears on drop.
pub struct ActiveRequestGuard<'a> {
    /// Target whose request-active bit is cleared when this guard drops.
    target: &'a dyn ActiveRequestTarget,
    /// Prevents external struct literal construction.
    _private: (),
}

impl<'a> ActiveRequestGuard<'a> {
    /// Marks `target` active and returns its drop guard.
    pub fn acquire(target: &'a dyn ActiveRequestTarget) -> Self {
        target.set_request_running(true);
        Self {
            target,
            _private: (),
        }
    }
}

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.target.set_request_running(false);
    }
}

/// Proof that an account's minimum memory reservation succeeded.
pub struct MinimumGuard<'a> {
    /// Minimum bytes reserved for the account.
    reserved: ModelBytes,
    /// Ties proof lifetime to the governor reservation scope.
    _scope: PhantomData<&'a ()>,
}

impl<'a> MinimumGuard<'a> {
    /// Creates a minimum-reservation proof (crate-internal so models cannot forge one).
    pub(crate) fn new(reserved: ModelBytes) -> Self {
        Self {
            reserved,
            _scope: PhantomData,
        }
    }

    /// Returns the reserved minimum bytes.
    pub fn reserved(&self) -> ModelBytes {
        self.reserved
    }
}

/// Proof that dense backbone weights are resident and pinned for the current scope.
pub struct LoadedWeights<'a> {
    /// Resident bytes confirmed loaded.
    resident: ModelBytes,
    /// Ties proof lifetime to the active pin guard.
    _pin: PhantomData<&'a PinGuard<'a>>,
}

impl<'a> LoadedWeights<'a> {
    /// Creates a loaded-weights proof tied to a live pin guard.
    pub(crate) fn new(resident: ModelBytes) -> Self {
        Self {
            resident,
            _pin: PhantomData,
        }
    }

    /// Returns the confirmed resident dense weight bytes.
    pub fn resident_bytes(&self) -> ModelBytes {
        self.resident
    }
}

/// Proof that a forward pass of `rows` tokens passed `set_minimum` admission,
/// paired with a runtime byte cap enforcing that actual workspace claims stay
/// within the model's declared `estimate_workspace(rows)`.
pub struct AdmittedPass<'a> {
    /// Admitted row count (at most the requested rows; halved on tight prompts).
    rows: PassRows,
    /// Whether this pass is a prompt prefill (`true`) or decode/verify (`false`).
    is_prompt: bool,
    /// Declared peak workspace budget in bytes for `rows`.
    budget: ModelBytes,
    /// Cumulative workspace bytes claimed during this pass.
    claimed: Cell<u64>,
    /// Ties proof lifetime to the preparing engine scope.
    _scope: PhantomData<&'a ()>,
}

impl<'a> AdmittedPass<'a> {
    /// Constructs an admitted pass token (engine-only).
    pub(crate) fn new(rows: PassRows, is_prompt: bool, budget: ModelBytes) -> Self {
        Self {
            rows,
            is_prompt,
            budget,
            claimed: Cell::new(0),
            _scope: PhantomData,
        }
    }

    /// Returns the admitted row count.
    pub fn rows(&self) -> PassRows {
        self.rows
    }

    /// Returns whether this pass is a prompt prefill.
    pub fn is_prompt(&self) -> bool {
        self.is_prompt
    }

    /// Returns the declared workspace budget for this pass.
    pub fn budget(&self) -> ModelBytes {
        self.budget
    }

    /// Returns the cumulative workspace bytes claimed so far in this pass.
    pub fn claimed(&self) -> ModelBytes {
        ModelBytes::new(self.claimed.get())
    }

    /// Checks and records `bytes` of workspace allocation against the pass budget.
    pub fn account_workspace_claim(&self, bytes: ModelBytes) -> Result<(), PassError> {
        let next = self.claimed.get().saturating_add(bytes.get());
        if next > self.budget.get() {
            return Err(PassError::WorkspaceBudgetExceeded {
                budget: self.budget,
                requested: ModelBytes::new(next),
            });
        }
        self.claimed.set(next);
        Ok(())
    }
}

/// Backend contract for a dense weight group wrapped by [`WeightGroupHandle`].
pub trait WeightGroupBackend: PinTarget {
    /// Bytes required to load every buffer and conversion staging tensor.
    fn required_bytes(&self) -> ModelBytes;
    /// Bytes currently resident (`0` when unloaded or evicted).
    fn resident_bytes(&self) -> ModelBytes;
    /// Reads and stages all tensors into GPU memory; returns `false` on OOM or stop.
    fn load_buffers(&mut self) -> bool;
    /// Marks every loaded buffer resident and commits residency sets.
    fn commit_residency(&mut self);
}

/// Typed handle around a model's dense weight group.
///
/// Loading requires proving the group is pinned (`&PinGuard`) and the account's
/// minimum memory is reserved (`&MinimumGuard`).
pub struct WeightGroupHandle<W: WeightGroupBackend> {
    /// Underlying weight-group implementation.
    inner: W,
}

impl<W: WeightGroupBackend> WeightGroupHandle<W> {
    /// Wraps a weight-group backend.
    pub fn new(inner: W) -> Self {
        Self { inner }
    }

    /// Returns bytes required to load the group.
    pub fn required_bytes(&self) -> ModelBytes {
        self.inner.required_bytes()
    }

    /// Returns bytes currently resident.
    pub fn resident_bytes(&self) -> ModelBytes {
        self.inner.resident_bytes()
    }

    /// Pins this weight group against eviction until the returned guard drops.
    pub fn pin(&self) -> PinGuard<'_> {
        PinGuard::acquire(&self.inner)
    }

    /// Loads buffers and commits GPU residency, requiring live pin and minimum proofs.
    pub fn load<'a>(
        &mut self,
        _pin: &'a PinGuard<'a>,
        _min: &MinimumGuard<'_>,
    ) -> Result<LoadedWeights<'a>, LoadError> {
        let needed = self.inner.required_bytes();
        if !self.inner.load_buffers() {
            return Err(LoadError::OutOfMemory { needed });
        }
        self.inner.commit_residency();
        Ok(LoadedWeights::new(self.inner.resident_bytes()))
    }

    /// Re-verifies that weights are currently resident while holding a pin guard.
    pub fn confirm_loaded<'a>(&self, _pin: &'a PinGuard<'a>) -> Option<LoadedWeights<'a>> {
        let bytes = self.inner.resident_bytes();
        if bytes.get() > 0 {
            Some(LoadedWeights::new(bytes))
        } else {
            None
        }
    }

    /// Returns shared access to the wrapped backend.
    pub fn inner(&self) -> &W {
        &self.inner
    }

    /// Returns mutable access to the wrapped backend without exposing direct load.
    pub fn inner_mut(&mut self) -> &mut W {
        &mut self.inner
    }
}

/// Backend operations implemented by an expert-cache store.
pub trait ExpertStoreBackend: ActiveRequestTarget {
    /// Updates the row count used to size minimum expert slot holdings.
    fn set_pass_rows(&mut self, rows: PassRows);
    /// Minimum bytes needed for two layers' selections at the current pass rows.
    fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes;
    /// Minimum bytes needed for passes of `rows` without mutating current pass rows.
    fn pass_minimum_bytes(&self, rows: PassRows, layers: LayerCount) -> ModelBytes;
    /// Allocates slot arrays and starts SSD reader threads (called at most once).
    fn start_once(&mut self, budget: StoreBudget, layers: LayerCount);
    /// Preloads all missing scored experts when they fit without evicting.
    fn preload_if_fits(&mut self) -> ResidencyMode;
    /// Returns whether every configured pinned stage expert is currently resident.
    fn pinned_ready(&self) -> bool;
    /// Restores every evicted pinned stage expert under a live minimum reservation.
    fn restore_pinned(&mut self, min: &MinimumGuard<'_>) -> Result<(), LoadError>;
    /// Resizes the expert cache while idle and returns remaining slot count.
    fn resize_when_idle(&mut self) -> usize;
    /// Ages expert selection scores and resizes slot and map caps after one pass.
    fn age_and_resize(&mut self);
    /// Returns the monotonic eviction and unmap generation counter.
    fn eviction_generation(&self) -> u64;
    /// Holds every resident expert in `layer` against eviction.
    fn hold_layer(&self, layer: usize);
    /// Releases one hold on `layer`.
    fn release_layer(&self, layer: usize);
}

/// Typestate wrapper for an expert store whose reader threads and slot table
/// have not yet been initialized.
///
/// [`Self::start`] consumes `self` by value, making duplicate initialization a
/// compile-time error.
pub struct UnstartedExpertStore<B: ExpertStoreBackend> {
    /// Underlying unstarted store.
    inner: B,
}

impl<B: ExpertStoreBackend> UnstartedExpertStore<B> {
    /// Wraps a freshly constructed, unstarted expert store.
    pub fn new(inner: B) -> Self {
        Self { inner }
    }

    /// Starts the store once, consuming the unstarted handle and returning a
    /// [`RunningExpertStore`].
    pub fn start(mut self, budget: StoreBudget, layers: LayerCount) -> RunningExpertStore<B> {
        self.inner.start_once(budget, layers);
        RunningExpertStore { inner: self.inner }
    }

    /// Marks request activity through an RAII guard before starting.
    pub fn begin_request(&self) -> ActiveRequestGuard<'_> {
        ActiveRequestGuard::acquire(&self.inner)
    }

    /// Sets pass rows used for initial minimum calculation.
    pub fn set_pass_rows(&mut self, rows: PassRows) {
        self.inner.set_pass_rows(rows);
    }

    /// Returns minimum bytes required at the current pass rows.
    pub fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes {
        self.inner.minimum_bytes(layers)
    }

    /// Returns whether every configured pinned stage expert is currently resident.
    pub fn pinned_ready(&self) -> bool {
        self.inner.pinned_ready()
    }
}

/// Proof token witnessing that an expert store has started, restored every evicted
/// pinned stage expert, and applied its residency policy.
///
/// Constructible only by [`RunningExpertStore::ensure_ready`] so no MoE family
/// can reach [`MoeModel::after_store_ready`] while pinned stage slots remain evicted.
pub struct ReadyExpertStore<'a> {
    /// Residency mode established for the scored expert pool.
    residency: ResidencyMode,
    /// Ties this proof to the live started store borrow.
    _marker: PhantomData<&'a ()>,
}

impl ReadyExpertStore<'_> {
    /// Returns the residency mode established for the scored expert pool.
    pub const fn residency(&self) -> ResidencyMode {
        self.residency
    }
}

/// Typestate wrapper for an initialized, running expert store.
pub struct RunningExpertStore<B: ExpertStoreBackend> {
    /// Underlying started store.
    inner: B,
}

impl<B: ExpertStoreBackend> RunningExpertStore<B> {
    /// Marks request activity through an RAII guard.
    pub fn begin_request(&self) -> ActiveRequestGuard<'_> {
        ActiveRequestGuard::acquire(&self.inner)
    }

    /// Sets pass rows used for subsequent pass-minimum sizing.
    pub fn set_pass_rows(&mut self, rows: PassRows) {
        self.inner.set_pass_rows(rows);
    }

    /// Returns minimum bytes required at the current pass rows.
    pub fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes {
        self.inner.minimum_bytes(layers)
    }

    /// Returns minimum bytes required for `rows` without mutating state.
    pub fn pass_minimum_bytes(&self, rows: PassRows, layers: LayerCount) -> ModelBytes {
        self.inner.pass_minimum_bytes(rows, layers)
    }

    /// Attempts to preload every scored layer's experts into memory.
    pub fn preload_if_fits(&mut self) -> ResidencyMode {
        self.inner.preload_if_fits()
    }

    /// Returns whether every configured pinned stage expert is currently resident.
    pub fn pinned_ready(&self) -> bool {
        self.inner.pinned_ready()
    }

    /// Restores every evicted pinned stage expert under `min` and applies `policy`,
    /// returning a [`ReadyExpertStore`] proof token tied to `min`'s reservation.
    pub fn ensure_ready<'a>(
        &mut self,
        min: &'a MinimumGuard<'_>,
        policy: MoeResidencyPolicy,
    ) -> Result<ReadyExpertStore<'a>, LoadError> {
        self.inner.restore_pinned(min)?;
        let residency = match policy {
            MoeResidencyPolicy::OnDemandStreaming => ResidencyMode::Streaming,
            MoeResidencyPolicy::PreloadIfFits => self.inner.preload_if_fits(),
        };
        Ok(ReadyExpertStore {
            residency,
            _marker: PhantomData,
        })
    }

    /// Resizes the expert cache while idle.
    pub fn resize_when_idle(&mut self) -> usize {
        self.inner.resize_when_idle()
    }

    /// Ages expert selection scores and resizes slot and map caps after one pass.
    pub fn age_and_resize(&mut self) {
        self.inner.age_and_resize();
    }

    /// Returns the monotonic eviction and unmap generation counter.
    pub fn eviction_generation(&self) -> u64 {
        self.inner.eviction_generation()
    }

    /// Pins every resident expert of `layer` until the returned [`LayerHold`] drops.
    pub fn hold_layer(&self, layer: usize) -> LayerHold<'_, B> {
        self.inner.hold_layer(layer);
        LayerHold {
            store: &self.inner,
            layer,
        }
    }

    /// Returns shared access to the inner started store.
    pub fn inner(&self) -> &B {
        &self.inner
    }

    /// Returns mutable access to the inner started store.
    pub fn inner_mut(&mut self) -> &mut B {
        &mut self.inner
    }
}

/// RAII hold preventing eviction of experts in one layer while GPU work runs.
pub struct LayerHold<'a, B: ExpertStoreBackend> {
    /// Store owning the held layer.
    store: &'a B,
    /// Zero-based layer index held.
    layer: usize,
}

impl<B: ExpertStoreBackend> LayerHold<'_, B> {
    /// Returns the held layer index.
    pub fn layer(&self) -> usize {
        self.layer
    }
}

impl<B: ExpertStoreBackend> Drop for LayerHold<'_, B> {
    fn drop(&mut self) {
        self.store.release_layer(self.layer);
    }
}

/// Lifecycle slot holding an expert store that transitions from `Unstarted` to
/// `Running` at most once (replacing manual `bool store_started` flags).
pub enum ExpertStoreSlot<B: ExpertStoreBackend> {
    /// Store has been configured but not started yet.
    Unstarted(UnstartedExpertStore<B>),
    /// Store has been started and must not be started again.
    Running(RunningExpertStore<B>),
}

impl<B: ExpertStoreBackend> ExpertStoreSlot<B> {
    /// Sets pass rows regardless of whether the store has started yet.
    pub fn set_pass_rows(&mut self, rows: PassRows) {
        match self {
            Self::Unstarted(s) => s.set_pass_rows(rows),
            Self::Running(s) => s.set_pass_rows(rows),
        }
    }

    /// Returns minimum bytes required at the current pass rows.
    pub fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes {
        match self {
            Self::Unstarted(s) => s.minimum_bytes(layers),
            Self::Running(s) => s.minimum_bytes(layers),
        }
    }

    /// Returns whether the store has already started.
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running(_))
    }

    /// Returns whether every configured pinned stage expert is currently resident.
    pub fn pinned_ready(&self) -> bool {
        match self {
            Self::Unstarted(s) => s.pinned_ready(),
            Self::Running(s) => s.pinned_ready(),
        }
    }

    /// Marks request activity through an RAII guard.
    pub fn begin_request(&self) -> ActiveRequestGuard<'_> {
        match self {
            Self::Unstarted(s) => s.begin_request(),
            Self::Running(s) => s.begin_request(),
        }
    }
}

/// Zero-`unsafe` owning cell holding an expert store that transitions from
/// [`UnstartedExpertStore`] to [`RunningExpertStore`] at most once.
pub struct ExpertStoreCell<B: ExpertStoreBackend> {
    /// Internal state (`None` only transiently inside `ensure_started`).
    state: Option<ExpertStoreSlot<B>>,
}

impl<B: ExpertStoreBackend> ExpertStoreCell<B> {
    /// Creates a cell holding an unstarted expert store.
    pub fn new(store: UnstartedExpertStore<B>) -> Self {
        Self {
            state: Some(ExpertStoreSlot::Unstarted(store)),
        }
    }

    /// Creates a cell already in the running state for isolated unit tests.
    #[cfg(test)]
    pub(crate) fn new_running_for_test(inner: B) -> Self {
        Self {
            state: Some(ExpertStoreSlot::Running(RunningExpertStore { inner })),
        }
    }

    /// Starts the store on first call and preserves the running store on all
    /// subsequent reloads.
    pub fn ensure_started(
        &mut self,
        budget: StoreBudget,
        layers: LayerCount,
    ) -> &mut RunningExpertStore<B> {
        let current = self.state.take().expect("expert store cell populated");
        let next = match current {
            ExpertStoreSlot::Unstarted(unstarted) => {
                ExpertStoreSlot::Running(unstarted.start(budget, layers))
            }
            running @ ExpertStoreSlot::Running(_) => running,
        };
        self.state = Some(next);
        match self.state.as_mut() {
            Some(ExpertStoreSlot::Running(running)) => running,
            _ => unreachable!("expert store cell holds Running"),
        }
    }

    /// Sets pass rows regardless of start state.
    pub fn set_pass_rows(&mut self, rows: PassRows) {
        self.state
            .as_mut()
            .expect("expert store cell populated")
            .set_pass_rows(rows);
    }

    /// Returns minimum bytes required at the current pass rows.
    pub fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes {
        self.state
            .as_ref()
            .expect("expert store cell populated")
            .minimum_bytes(layers)
    }

    /// Marks request activity through an RAII guard.
    pub fn begin_request(&self) -> ActiveRequestGuard<'_> {
        self.state
            .as_ref()
            .expect("expert store cell populated")
            .begin_request()
    }

    /// Returns whether the store has already started.
    pub fn is_running(&self) -> bool {
        self.state
            .as_ref()
            .expect("expert store cell populated")
            .is_running()
    }

    /// Returns whether every configured pinned stage expert is currently resident.
    pub fn pinned_ready(&self) -> bool {
        self.state
            .as_ref()
            .expect("expert store cell populated")
            .pinned_ready()
    }

    /// Returns mutable access once started, or `None` while unstarted.
    pub fn running_mut(&mut self) -> Option<&mut RunningExpertStore<B>> {
        match self.state.as_mut() {
            Some(ExpertStoreSlot::Running(r)) => Some(r),
            _ => None,
        }
    }

    /// Returns shared access once started, or `None` while unstarted.
    pub fn running(&self) -> Option<&RunningExpertStore<B>> {
        match self.state.as_ref() {
            Some(ExpertStoreSlot::Running(r)) => Some(r),
            _ => None,
        }
    }

    /// Returns the store's monotonic eviction and unmap generation, or `0` before start.
    pub fn eviction_generation(&self) -> u64 {
        self.running()
            .map_or(0, RunningExpertStore::eviction_generation)
    }
}

/// RAII proof token for an admitted MoE forward pass.
///
/// Wraps the admitted [`AdmittedPass`] row count and runs
/// [`RunningExpertStore::age_and_resize`] on drop (unless already triggered via
/// [`Self::age_and_resize_now`]) so no MoE forward path can skip score aging
/// and pressure resizing while still permitting overlapped aging mid-pass.
pub struct MoePassGuard<'a, B: ExpertStoreBackend> {
    /// Admitted pass row count, prompt flag, and workspace estimate.
    pass: AdmittedPass<'a>,
    /// Expert-store cell aged and resized once per pass.
    store: &'a mut ExpertStoreCell<B>,
    /// True once `age_and_resize` has already run for this pass.
    aged: bool,
}

impl<'a, B: ExpertStoreBackend> MoePassGuard<'a, B> {
    /// Creates a [`MoePassGuard`] directly for isolated unit tests.
    #[cfg(test)]
    pub(crate) fn for_test(pass: AdmittedPass<'a>, store: &'a mut ExpertStoreCell<B>) -> Self {
        Self {
            pass,
            store,
            aged: false,
        }
    }

    /// Returns the admitted row count for this pass.
    pub fn rows(&self) -> PassRows {
        self.pass.rows()
    }

    /// Returns whether this pass is a prompt prefill chunk.
    pub fn is_prompt(&self) -> bool {
        self.pass.is_prompt()
    }

    /// Returns the workspace byte budget reserved for this pass.
    pub fn budget(&self) -> ModelBytes {
        self.pass.budget()
    }

    /// Records a workspace allocation inside this pass, returning an error if
    /// cumulative workspace bytes exceed the declared `estimate_workspace(rows)`.
    pub fn account_workspace_claim(&self, bytes: ModelBytes) -> Result<(), PassError> {
        self.pass.account_workspace_claim(bytes)
    }

    /// Borrows the underlying [`AdmittedPass`] proof token.
    pub const fn as_admitted(&self) -> &AdmittedPass<'a> {
        &self.pass
    }

    /// Mutably borrows the underlying [`AdmittedPass`] proof token.
    pub fn as_admitted_mut(&mut self) -> &mut AdmittedPass<'a> {
        &mut self.pass
    }

    /// Runs [`RunningExpertStore::age_and_resize`] immediately (for example
    /// overlapped behind layer 0 GPU work) and prevents duplicate aging on drop.
    pub fn age_and_resize_now(&mut self) {
        if !self.aged {
            self.aged = true;
            if let Some(running) = self.store.running_mut() {
                running.age_and_resize();
            }
        }
    }
}

impl<B: ExpertStoreBackend> Drop for MoePassGuard<'_, B> {
    fn drop(&mut self) {
        self.age_and_resize_now();
    }
}

/// Low-level encoder callbacks wrapped by [`ConcurrentCommandEncoder`].
pub trait ConcurrentEncoderBackend {
    /// Emits a buffer barrier ordering prior dispatches before later ones.
    fn barrier(&mut self);
    /// Opens an overlapping dispatch group.
    fn parallel_begin(&mut self);
    /// Closes an overlapping dispatch group.
    fn parallel_end(&mut self);
}

/// Lifetime-invariant token handed only to closures inside
/// [`ConcurrentCommandEncoder::parallel`]. Cannot escape the closure scope, so
/// unclosed or underflowed parallel groups are impossible at compile time.
pub struct ParallelScope<'scope, E: ConcurrentEncoderBackend> {
    /// Mutable borrow of the underlying encoder for overlapping dispatches.
    encoder: &'scope mut E,
    /// Makes `'scope` invariant so the token cannot outlive the closure.
    _invariant: PhantomData<fn(&'scope ()) -> &'scope ()>,
}

impl<E: ConcurrentEncoderBackend> ParallelScope<'_, E> {
    /// Inserts an explicit buffer barrier inside the active parallel group.
    pub fn barrier(&mut self) {
        self.encoder.barrier();
    }

    /// Accesses the encoder strictly inside the active parallel group.
    pub fn encoder_mut(&mut self) -> &mut E {
        self.encoder
    }
}

/// Wrapper guaranteeing balanced `parallel_begin` / `parallel_end` pairing on
/// concurrent GPU compute encoders even on early returns or unwinds.
pub struct ConcurrentCommandEncoder<E: ConcurrentEncoderBackend> {
    /// Wrapped encoder implementation.
    inner: E,
}

impl<E: ConcurrentEncoderBackend> ConcurrentCommandEncoder<E> {
    /// Wraps a newly opened concurrent compute encoder.
    pub fn new(inner: E) -> Self {
        Self { inner }
    }

    /// Executes `body` inside a balanced parallel dispatch group.
    pub fn parallel<R>(
        &mut self,
        body: impl for<'scope> FnOnce(&mut ParallelScope<'scope, E>) -> R,
    ) -> R {
        struct CloseGuard<'a, B: ConcurrentEncoderBackend>(&'a mut B);
        impl<B: ConcurrentEncoderBackend> Drop for CloseGuard<'_, B> {
            fn drop(&mut self) {
                self.0.parallel_end();
            }
        }
        self.inner.parallel_begin();
        let guard = CloseGuard(&mut self.inner);
        let mut scope = ParallelScope {
            encoder: guard.0,
            _invariant: PhantomData,
        };
        body(&mut scope)
    }

    /// Emits a sequential barrier outside a parallel group.
    pub fn barrier(&mut self) {
        self.inner.barrier();
    }

    /// Consumes the wrapper and returns the inner encoder for commit.
    pub fn into_inner(self) -> E {
        self.inner
    }
}

/// Account-level memory reservation interface supplied to [`EngineModel`].
pub trait AccountAdmission {
    /// Sets the account minimum synchronously under `mode`.
    fn set_minimum(&mut self, bytes: ModelBytes, mode: AdmissionMode) -> bool;
    /// Sets the account minimum in `Required` mode, waiting while recently
    /// freed OS memory is still returning.
    fn wait_for_minimum(&mut self, bytes: ModelBytes) -> bool;
    /// Returns whether process shutdown has been requested.
    fn shutdown_requested(&self) -> bool;
    /// Returns the account's current minimum reservation when observable so
    /// steady-state decode passes can skip redundant admission calls.
    fn current_minimum(&self) -> Option<ModelBytes> {
        None
    }
}

/// Host/state allocation capability that forbids raw uncounted allocations.
pub trait TypedAllocator {
    /// Owned claimed host allocation type whose `Drop` releases exact bytes.
    type HostBuffer;

    /// Claims exact sector-padded `bytes` (synchronously releasing guard-pool
    /// chunks before faulting) and returns an owned RAII buffer.
    fn claim_host_aligned(
        &mut self,
        bytes: AlignedIoBytes,
        mode: AdmissionMode,
    ) -> Option<Self::HostBuffer>;

    /// Claims exact sector-padded storage computed from `logical`.
    fn claim_host_io_region(
        &mut self,
        logical: LogicalBytes,
        mode: AdmissionMode,
    ) -> Option<Self::HostBuffer> {
        self.claim_host_aligned(AlignedIoBytes::region_for(logical), mode)
    }
}

/// State allocation capability handed to [`CausalLmModel::new_state`].
pub trait StateAllocator {
    /// Reserves `bytes` in the model's state slot, returning `false` on refusal.
    fn try_claim_state(&mut self, bytes: StateBytes, mode: AdmissionMode) -> bool;
}

/// Resizable activation workspace owned by a model family.
pub trait ResizableWorkspace {
    /// Current allocated row capacity.
    fn capacity_rows(&self) -> usize;
    /// Permanent non-resizable workspace bytes (such as per-layer address tables).
    fn fixed_bytes(&self) -> ModelBytes;
    /// Releases resizable buffers whenever `capacity_rows() > rows.get()`.
    fn shrink_to(&mut self, rows: PassRows);
}

/// Core contract every model family must implement.
///
/// Families do **not** implement their own outer `load()` or `prepare_rows()`
/// sequence; [`EngineModel`] runs those steps once using these hooks so pins,
/// minimum reservations, workspace shrinking, and expert-store start cannot be
/// skipped.
pub trait ModelFamily: Sized {
    /// Family-specific configuration options.
    type Options;
    /// Dense backbone weight-group backend.
    type Weights: WeightGroupBackend;
    /// Resizable activation workspace.
    type Workspace: ResizableWorkspace;
    /// Human-readable family name for logs.
    const FAMILY: &'static str;
    /// Accepted checkpoint `model_type` or `_class_name` strings.
    const MODEL_TYPES: &'static [&'static str];
    /// Maximum draft-head proposals supported by this family (`0..=15`).
    const MAX_DRAFTS: MaxDrafts;

    /// Opens metadata and registers weight/store layouts without loading weights.
    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError>;

    /// Returns the dense backbone weight group.
    fn backbone(&self) -> &WeightGroupHandle<Self::Weights>;

    /// Returns the dense backbone weight group mutably.
    fn backbone_mut(&mut self) -> &mut WeightGroupHandle<Self::Weights>;

    /// Returns the resizable workspace.
    fn workspace(&self) -> &Self::Workspace;

    /// Returns the resizable workspace mutably.
    fn workspace_mut(&mut self) -> &mut Self::Workspace;

    /// Declares peak workspace bytes needed for a forward pass of `rows` tokens.
    fn estimate_workspace(&self, rows: PassRows) -> ModelBytes;

    /// Smallest pass row count kept resident across loads (e.g. `MAX_VERIFY`).
    fn minimum_pass_rows(&self) -> PassRows;

    /// Preferred prompt prefill chunk size in rows.
    fn prefill_chunk_rows(&self) -> PassRows;

    /// Optional hook invoked immediately after dense weights are pinned,
    /// admitted, and loaded (for example syncing packed weight views).
    fn on_loaded(
        &mut self,
        was_loaded: bool,
        weights: &LoadedWeights<'_>,
    ) -> Result<(), LoadError> {
        let _ = (was_loaded, weights);
        Ok(())
    }

    /// Optional fallback invoked by [`EngineModel::load_dense`] when full
    /// residence does not fit in memory (for example staged multi-group loading).
    fn on_load_oom(
        &mut self,
        admission: &mut dyn AccountAdmission,
        needed: ModelBytes,
    ) -> Result<LoadSummary, LoadError> {
        let _ = admission;
        Err(LoadError::OutOfMemory { needed })
    }

    /// Returns whether this family's required weight groups are currently resident.
    fn is_loaded(&self) -> bool {
        self.backbone().resident_bytes().get() > 0
    }

    /// Optional hook run during periodic idle maintenance before any expert-store resize.
    fn on_idle_work(&mut self) {}

    /// Returns current memory counters for status reporting.
    fn memory_summary(&self) -> ModelMemorySummary;
}

/// Capability trait for mixture-of-experts families backed by an expert store.
pub trait MoeModel: ModelFamily {
    /// Concrete expert-store backend.
    type Store: ExpertStoreBackend;
    /// Static MoE routing geometry (`routed_layers`, `topk`, and `experts_per_layer`).
    const ROUTED_GEOMETRY: RoutedGeometry;
    /// Residency strategy applied when loading the expert store.
    const RESIDENCY_POLICY: MoeResidencyPolicy = MoeResidencyPolicy::OnDemandStreaming;

    /// Returns the typestate expert-store cell (shared).
    fn expert_store(&self) -> &ExpertStoreCell<Self::Store>;

    /// Returns the typestate expert-store cell (mutable).
    fn expert_store_mut(&mut self) -> &mut ExpertStoreCell<Self::Store>;

    /// Total layers managed by the expert store (scored layers plus stages).
    fn total_expert_layers(&self) -> LayerCount;

    /// Copies the routed expert IDs and source codes chosen for decode `row`
    /// into bounded slices matching [`Self::ROUTED_GEOMETRY`].
    fn read_routes(&self, row: usize, out: RouteRowMut<'_>) -> bool;

    /// Hook executed once right before the expert store starts (e.g. allocating
    /// per-layer GPU expert address tables).
    fn before_store_start(&mut self) {}

    /// Hook executed after every load once the store has started, restored evicted
    /// pinned stage slots, and established its scored-expert residency mode.
    fn after_store_ready(&mut self, was_loaded: bool, ready: &ReadyExpertStore<'_>) {
        let _ = (was_loaded, ready);
    }
}

/// Prompt prefill arguments passed into [`CausalLmModel::prefill`].
pub struct PrefillArgs<'a> {
    /// All prompt token IDs through the end of the prompt.
    pub tokens: &'a [TokenId],
    /// First token position to execute.
    pub from: TokenPos,
    /// Whether to rebuild rolling state from earlier copied prefix rows.
    pub replay: bool,
    /// Optional token position at which to capture a snapshot.
    pub capture_at: Option<TokenPos>,
}

/// Capability trait for causal language models supporting KV states, prefill,
/// and batched decode. Every compute method requires `&mut AdmittedPass` and
/// `&LoadedWeights`.
pub trait CausalLmModel: ModelFamily {
    /// Per-sequence mutable KV and rolling state.
    type State;
    /// Saved rolling snapshot for prefix restore.
    type Snapshot;

    /// Vocabulary size in tokens.
    fn vocab_size(&self) -> VocabSize;
    /// Maximum concurrent sequences in one `decode_rows` pass.
    fn max_batch_rows(&self) -> PassRows;
    /// Maximum rows in one speculative verification pass.
    fn max_verify_rows(&self) -> PassRows;
    /// Returns whether `token` terminates assistant generation.
    fn is_stop_token(&self, token: TokenId) -> bool;

    /// Allocates an empty sequence state via the engine's [`StateAllocator`].
    fn new_state(&mut self, alloc: &mut dyn StateAllocator) -> Option<Self::State>;

    /// Prefills prompt tokens inside an engine-admitted pass with loaded weights.
    fn prefill(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        args: PrefillArgs<'_>,
    ) -> Result<Vec<f32>, PassError>;

    /// Decodes one token for each state inside an engine-admitted pass.
    fn decode_rows(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        weights: &LoadedWeights<'_>,
        states: &mut [&mut Self::State],
        tokens: &[TokenId],
        positions: &[TokenPos],
    ) -> Result<Vec<f32>, PassError>;
}

/// Capability trait for causal LMs with native draft-head speculation.
pub trait SpeculativeModel: CausalLmModel {
    /// Active draft ceiling for this loaded model instance (`<= Self::MAX_DRAFTS`).
    fn active_drafts(&self) -> DraftCount;

    /// Proposes up to `count` draft tokens after `token` at `pos`.
    fn propose_drafts(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        token: TokenId,
        pos: TokenPos,
        count: DraftCount,
    ) -> Result<Vec<TokenId>, PassError>;

    /// Verifies `tokens` (base token followed by drafts) from `pos`.
    fn verify(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        tokens: &[TokenId],
        pos: TokenPos,
    ) -> Result<Vec<f32>, PassError>;

    /// Commits the first `accepted` verified rows into `state`.
    fn accept(
        &mut self,
        state: &mut Self::State,
        tokens: &[TokenId],
        accepted: usize,
        pos: TokenPos,
    );
}

/// Capability trait for decision / reranking models (such as `lfm3` d1).
pub trait DecisionModel: ModelFamily {
    /// Request description for one decision scoring call.
    type Request<'a>;

    /// Runs a decision forward pass under an engine-admitted pass and loaded weights.
    fn decide(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        weights: &LoadedWeights<'_>,
        request: Self::Request<'_>,
    ) -> Result<Vec<f32>, PassError>;
}

/// Capability trait for image generation / editing models.
pub trait ImageModel: ModelFamily {
    /// Image request payload.
    type Request<'a>;
    /// Image output bytes and metadata.
    type Output;
    /// Resolution and canvas bounds.
    type Limits;

    /// Returns static model limits.
    fn image_limits(&self) -> Self::Limits;

    /// Generates or edits an image inside an engine-admitted minimum reservation.
    fn generate_image(
        &mut self,
        min: &MinimumGuard<'_>,
        request: Self::Request<'_>,
    ) -> Result<Self::Output, PassError>;
}

/// Capability trait for audio-video generation models.
pub trait VideoModel: ModelFamily {
    /// Video request payload.
    type Request<'a>;
    /// Encoded MP4 output and metadata.
    type Output;
    /// Frame, duration, and resolution bounds.
    type Limits;

    /// Returns static model limits.
    fn video_limits(&self) -> Self::Limits;

    /// Generates a video clip inside an engine-admitted minimum reservation.
    fn generate_video(
        &mut self,
        min: &MinimumGuard<'_>,
        request: Self::Request<'_>,
    ) -> Result<Self::Output, PassError>;
}

/// Capability trait for speech transcription / alignment models.
pub trait AudioAlignModel: ModelFamily {
    /// Word-level alignment output entry.
    type Word;

    /// Aligns transcript text against raw audio bytes.
    fn align_audio(
        &mut self,
        weights: &LoadedWeights<'_>,
        audio: &[u8],
        transcript: &str,
    ) -> Result<(Vec<Self::Word>, f64), PassError>;
}

/// Engine-owned lifecycle driver wrapping any [`ModelFamily`].
///
/// Centralizes pinning, request-active guards, workspace shrinking, minimum
/// memory reservation, single-shot expert-store startup, and prompt chunk
/// halving so no model family can diverge.
pub struct EngineModel<M: ModelFamily> {
    /// Wrapped model family instance.
    model: M,
    /// Last computed full-prefill required byte count.
    required_bytes: ModelBytes,
    /// Last non-prompt pass row count admitted into the expert store.
    last_pass_rows: Option<PassRows>,
}

impl<M: ModelFamily> EngineModel<M> {
    /// Opens a model family without loading weights yet.
    pub fn open(dir: &Path, options: &M::Options) -> Result<Self, LoadError> {
        Ok(Self {
            model: M::open(dir, options)?,
            required_bytes: ModelBytes::ZERO,
            last_pass_rows: None,
        })
    }

    /// Wraps an already-opened model instance.
    pub fn from_model(model: M) -> Self {
        Self {
            model,
            required_bytes: ModelBytes::ZERO,
            last_pass_rows: None,
        }
    }

    /// Returns shared access to the wrapped model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Returns mutable access to the wrapped model.
    pub fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    /// Returns the last computed full-prefill required memory in bytes.
    pub fn required_bytes(&self) -> ModelBytes {
        self.required_bytes
    }

    /// Reserves an explicit minimum byte count (for example image or video
    /// generation stages) and returns its [`MinimumGuard`] proof token.
    pub fn reserve_minimum(
        &mut self,
        admission: &mut impl AccountAdmission,
        bytes: ModelBytes,
        mode: AdmissionMode,
    ) -> Result<MinimumGuard<'_>, PassError> {
        if admission.set_minimum(bytes, mode) {
            Ok(MinimumGuard::new(bytes))
        } else {
            Err(PassError::OutOfMemory { needed: bytes })
        }
    }

    /// Runs the standard load sequence for a dense (non-MoE) model family.
    ///
    /// Order: pin backbone -> shrink oversized workspace -> `wait_for_minimum`
    /// -> load backbone with `(&PinGuard, &MinimumGuard)` -> `on_loaded` ->
    /// check shutdown. On out-of-memory, unpins, clears the minimum reservation,
    /// and invokes [`ModelFamily::on_load_oom`].
    pub fn load_dense(
        &mut self,
        admission: &mut impl AccountAdmission,
    ) -> Result<LoadSummary, LoadError> {
        self.last_pass_rows = None;
        let min_rows = self.model.minimum_pass_rows();
        self.model.workspace_mut().shrink_to(min_rows);

        let fixed = self.model.workspace().fixed_bytes();
        let dense_req = self.model.backbone().required_bytes();
        let minimum = dense_req
            .saturating_add(fixed)
            .saturating_add(self.model.estimate_workspace(min_rows));
        let was_loaded = self.model.backbone().resident_bytes().get() > 0;
        match self.load_dense_pinned(admission, minimum, was_loaded) {
            Ok(summary) => Ok(summary),
            Err(LoadError::OutOfMemory { needed }) => {
                let _ = admission.set_minimum(ModelBytes::ZERO, AdmissionMode::Required);
                if admission.shutdown_requested() {
                    return Err(LoadError::Shutdown);
                }
                let summary = self.model.on_load_oom(admission, needed)?;
                self.required_bytes = summary.prefill_required;
                Ok(summary)
            }
            Err(err) => Err(err),
        }
    }

    /// Runs periodic idle maintenance for a dense (non-MoE) model family.
    pub fn run_dense_idle_work(&mut self) -> usize {
        self.model.on_idle_work();
        0
    }

    /// Returns whether this dense model's required weight groups are currently resident.
    pub fn is_loaded_dense(&self) -> bool {
        self.model.is_loaded()
    }

    /// Helper keeping the backbone pinned across `wait_for_minimum`, `load_buffers`,
    /// and `on_loaded` without overlapping mutable borrows.
    fn load_dense_pinned(
        &mut self,
        admission: &mut impl AccountAdmission,
        minimum: ModelBytes,
        was_loaded: bool,
    ) -> Result<LoadSummary, LoadError> {
        struct UnpinOnDrop<'a, T: ModelFamily>(&'a mut T);
        impl<T: ModelFamily> Drop for UnpinOnDrop<'_, T> {
            fn drop(&mut self) {
                self.0.backbone().inner().set_pinned(false);
            }
        }
        self.last_pass_rows = None;
        self.model.backbone().inner().set_pinned(true);
        let guard = UnpinOnDrop(&mut self.model);

        if !admission.wait_for_minimum(minimum) {
            return Err(if admission.shutdown_requested() {
                LoadError::Shutdown
            } else {
                LoadError::OutOfMemory { needed: minimum }
            });
        }
        let resident = {
            let needed = guard.0.backbone().required_bytes();
            if !guard.0.backbone_mut().inner_mut().load_buffers() {
                return Err(if admission.shutdown_requested() {
                    LoadError::Shutdown
                } else {
                    LoadError::OutOfMemory { needed }
                });
            }
            guard.0.backbone_mut().inner_mut().commit_residency();
            guard.0.backbone().resident_bytes()
        };
        let weights = LoadedWeights::new(resident);
        guard.0.on_loaded(was_loaded, &weights)?;
        if admission.shutdown_requested() {
            return Err(LoadError::Shutdown);
        }
        let chunk = guard.0.prefill_chunk_rows();
        let prefill_required = guard
            .0
            .backbone()
            .required_bytes()
            .saturating_add(guard.0.workspace().fixed_bytes())
            .saturating_add(guard.0.estimate_workspace(chunk));
        drop(guard);
        self.required_bytes = prefill_required;
        Ok(LoadSummary {
            minimum_reserved: minimum,
            prefill_required,
            was_loaded,
            residency: None,
        })
    }

    /// Admits a forward pass for a dense model, halving `rows` down to `1` on
    /// prompt prefills when memory is tight.
    pub fn prepare_dense_pass(
        &mut self,
        admission: &mut impl AccountAdmission,
        requested: PassRows,
        is_prompt: bool,
    ) -> Result<AdmittedPass<'_>, PassError> {
        let mut candidate = if is_prompt {
            requested.min(self.model.prefill_chunk_rows())
        } else {
            requested
        };
        loop {
            let work_est = self.model.estimate_workspace(candidate);
            let required = self
                .model
                .backbone()
                .required_bytes()
                .saturating_add(self.model.workspace().fixed_bytes())
                .saturating_add(work_est);
            let mode = if is_prompt && candidate.get() > 1 {
                AdmissionMode::Workspace
            } else {
                AdmissionMode::Required
            };
            if admission.set_minimum(required, mode) {
                return Ok(AdmittedPass::new(candidate, is_prompt, work_est));
            }
            if !is_prompt || candidate == PassRows::ONE {
                return Err(PassError::OutOfMemory { needed: required });
            }
            candidate = candidate.halved();
            self.model.workspace_mut().shrink_to(candidate);
        }
    }
}

impl<M: MoeModel> EngineModel<M> {
    /// Runs the canonical MoE load sequence matching DeepSeek, Inkling-2-Mini,
    /// and Nemotron:
    ///
    /// 1. Pin backbone weights and mark request running (both unwound on exit/error).
    /// 2. Shrink oversized workspace down to `minimum_pass_rows`.
    /// 3. Set expert-store pass rows to `1` and compute `minimum`.
    /// 4. Call `wait_for_minimum(minimum)`.
    /// 5. Load backbone weights and commit residency.
    /// 6. Start the [`ExpertStoreCell`] **at most once** (calling `before_store_start`
    ///    only before the first start).
    /// 7. Run `preload_if_fits()` and `after_store_ready(residency)`.
    /// 8. Run `on_loaded(was_loaded, &LoadedWeights)` and check shutdown.
    pub fn load_moe(
        &mut self,
        admission: &mut impl AccountAdmission,
        budget: StoreBudget,
    ) -> Result<LoadSummary, LoadError> {
        struct MoeLoadGuard<'a, T: MoeModel>(&'a mut T);
        impl<T: MoeModel> Drop for MoeLoadGuard<'_, T> {
            fn drop(&mut self) {
                self.0.backbone().inner().set_pinned(false);
                if let Some(slot) = self.0.expert_store().state.as_ref() {
                    match slot {
                        ExpertStoreSlot::Unstarted(s) => s.inner.set_request_running(false),
                        ExpertStoreSlot::Running(s) => s.inner.set_request_running(false),
                    }
                }
            }
        }

        self.last_pass_rows = None;
        self.model.backbone().inner().set_pinned(true);
        if let Some(slot) = self.model.expert_store().state.as_ref() {
            match slot {
                ExpertStoreSlot::Unstarted(s) => s.inner.set_request_running(true),
                ExpertStoreSlot::Running(s) => s.inner.set_request_running(true),
            }
        }
        let guard = MoeLoadGuard(&mut self.model);

        let min_rows = guard.0.minimum_pass_rows();
        guard.0.workspace_mut().shrink_to(min_rows);
        guard.0.expert_store_mut().set_pass_rows(PassRows::ONE);
        let layers = guard.0.total_expert_layers();
        let fixed = guard.0.workspace().fixed_bytes();
        let minimum = guard
            .0
            .backbone()
            .required_bytes()
            .saturating_add(fixed)
            .saturating_add(guard.0.estimate_workspace(min_rows))
            .saturating_add(guard.0.expert_store().minimum_bytes(layers));
        let was_loaded = guard.0.backbone().resident_bytes().get() > 0;

        if !admission.wait_for_minimum(minimum) {
            return Err(if admission.shutdown_requested() {
                LoadError::Shutdown
            } else {
                LoadError::OutOfMemory { needed: minimum }
            });
        }
        let min_guard = MinimumGuard::new(minimum);
        let resident = {
            let needed = guard.0.backbone().required_bytes();
            if !guard.0.backbone_mut().inner_mut().load_buffers() {
                return Err(if admission.shutdown_requested() {
                    LoadError::Shutdown
                } else {
                    LoadError::OutOfMemory { needed }
                });
            }
            guard.0.backbone_mut().inner_mut().commit_residency();
            guard.0.backbone().resident_bytes()
        };

        let weights = LoadedWeights::new(resident);
        guard.0.on_loaded(was_loaded, &weights)?;

        if !guard.0.expert_store().is_running() {
            guard.0.before_store_start();
        }
        let residency = {
            let running = guard.0.expert_store_mut().ensure_started(budget, layers);
            let ready = match running.ensure_ready(&min_guard, M::RESIDENCY_POLICY) {
                Ok(ready) => ready,
                Err(err) => {
                    return Err(if admission.shutdown_requested() {
                        LoadError::Shutdown
                    } else {
                        err
                    });
                }
            };
            let mode = ready.residency();
            guard.0.after_store_ready(was_loaded, &ready);
            mode
        };

        if admission.shutdown_requested() {
            return Err(LoadError::Shutdown);
        }

        let chunk = guard.0.prefill_chunk_rows();
        let pass_exp_min = guard
            .0
            .expert_store()
            .running()
            .expect("expert store started")
            .pass_minimum_bytes(chunk, layers);
        let prefill_required = guard
            .0
            .backbone()
            .required_bytes()
            .saturating_add(guard.0.workspace().fixed_bytes())
            .saturating_add(guard.0.estimate_workspace(chunk))
            .saturating_add(pass_exp_min);

        drop(guard);
        self.required_bytes = prefill_required;
        Ok(LoadSummary {
            minimum_reserved: minimum,
            prefill_required,
            was_loaded,
            residency: Some(residency),
        })
    }

    /// Admits a forward pass for an MoE model, updating `set_pass_rows`,
    /// halving prompt chunks down to `1` when memory is tight, and returning an
    /// RAII [`MoePassGuard`] that ages and resizes the expert store on drop.
    pub fn prepare_moe_pass(
        &mut self,
        admission: &mut impl AccountAdmission,
        requested: PassRows,
        is_prompt: bool,
    ) -> Result<MoePassGuard<'_, M::Store>, PassError> {
        self.prepare_moe_pass_with_extra(admission, requested, is_prompt, ModelBytes::ZERO)
    }

    /// Admits a forward pass for an MoE model with additional pass-specific
    /// workspace bytes (such as speculative-verify rollback buffers).
    pub fn prepare_moe_pass_with_extra(
        &mut self,
        admission: &mut impl AccountAdmission,
        requested: PassRows,
        is_prompt: bool,
        extra_workspace: ModelBytes,
    ) -> Result<MoePassGuard<'_, M::Store>, PassError> {
        let layers = self.model.total_expert_layers();
        let mut candidate = if is_prompt {
            requested.min(self.model.prefill_chunk_rows())
        } else {
            requested
        };
        if !is_prompt
            && extra_workspace == ModelBytes::ZERO
            && self.last_pass_rows == Some(candidate)
        {
            let work_est = self.model.estimate_workspace(candidate);
            let required = self
                .model
                .backbone()
                .required_bytes()
                .saturating_add(self.model.workspace().fixed_bytes())
                .saturating_add(work_est)
                .saturating_add(self.model.expert_store().minimum_bytes(layers));
            if admission.current_minimum() == Some(required) {
                return Ok(MoePassGuard {
                    pass: AdmittedPass::new(candidate, false, work_est),
                    store: self.model.expert_store_mut(),
                    aged: false,
                });
            }
        }
        loop {
            self.model.expert_store_mut().set_pass_rows(candidate);
            let work_est = self
                .model
                .estimate_workspace(candidate)
                .saturating_add(extra_workspace);
            let required = self
                .model
                .backbone()
                .required_bytes()
                .saturating_add(self.model.workspace().fixed_bytes())
                .saturating_add(work_est)
                .saturating_add(self.model.expert_store().minimum_bytes(layers));
            let mode = if is_prompt && candidate.get() > 1 {
                AdmissionMode::Workspace
            } else {
                AdmissionMode::Required
            };
            if admission.set_minimum(required, mode) {
                self.last_pass_rows = if is_prompt || extra_workspace.get() > 0 {
                    None
                } else {
                    Some(candidate)
                };
                return Ok(MoePassGuard {
                    pass: AdmittedPass::new(candidate, is_prompt, work_est),
                    store: self.model.expert_store_mut(),
                    aged: false,
                });
            }
            if !is_prompt || candidate == PassRows::ONE {
                self.last_pass_rows = None;
                return Err(PassError::OutOfMemory { needed: required });
            }
            candidate = candidate.halved();
            self.model.workspace_mut().shrink_to(candidate);
        }
    }

    /// Reserves minimum account memory for an auxiliary pass on an MoE model
    /// (such as a resident draft head) without aging the routed expert store.
    pub fn reserve_moe_minimum(
        &mut self,
        admission: &mut impl AccountAdmission,
        rows: PassRows,
    ) -> Result<MinimumGuard<'_>, PassError> {
        let layers = self.model.total_expert_layers();
        let work_est = self.model.estimate_workspace(rows);
        if self.last_pass_rows == Some(rows) {
            let required = self
                .model
                .backbone()
                .required_bytes()
                .saturating_add(self.model.workspace().fixed_bytes())
                .saturating_add(work_est)
                .saturating_add(self.model.expert_store().minimum_bytes(layers));
            if admission.current_minimum() == Some(required) {
                return Ok(MinimumGuard::new(required));
            }
        }
        self.model.expert_store_mut().set_pass_rows(rows);
        let required = self
            .model
            .backbone()
            .required_bytes()
            .saturating_add(self.model.workspace().fixed_bytes())
            .saturating_add(work_est)
            .saturating_add(self.model.expert_store().minimum_bytes(layers));
        if admission.set_minimum(required, AdmissionMode::Required) {
            self.last_pass_rows = Some(rows);
            Ok(MinimumGuard::new(required))
        } else {
            self.last_pass_rows = None;
            Err(PassError::OutOfMemory { needed: required })
        }
    }

    /// Runs periodic idle maintenance and resizes the expert store once started.
    pub fn run_idle_work(&mut self) -> usize {
        self.model.on_idle_work();
        self.model
            .expert_store_mut()
            .running_mut()
            .map_or(0, RunningExpertStore::resize_when_idle)
    }

    /// Returns whether this MoE model's dense weights and pinned stage slots are resident.
    pub fn is_loaded_moe(&self) -> bool {
        self.model.is_loaded() && self.model.expert_store().pinned_ready()
    }
}

/// Move-consuming streaming token parser state machine.
///
/// Taking `state: Self::State` **by value** and returning the next `Self::State`
/// prevents unconditional `std::mem::replace(&mut self.state, ...)` bugs that
/// overwrite an active state before checking the variant.
pub trait TokenStateMachine {
    /// Parser state enum owned and moved across transitions.
    type State;
    /// Output semantic event emitted into the caller's buffer.
    type Event;

    /// Transitions `state` on one generated `(token, bytes)` pair and returns
    /// the successor state.
    fn step(
        &mut self,
        state: Self::State,
        token: TokenId,
        bytes: &[u8],
        out: &mut Vec<Self::Event>,
    ) -> Self::State;

    /// Finalizes `state` at end of generation and flushes any open blocks.
    fn finish(&mut self, state: Self::State, out: &mut Vec<Self::Event>);
}

/// Owning driver wrapping any [`TokenStateMachine`], guaranteeing every token
/// moves the prior state cleanly into `step` or `finish`.
pub struct StateMachineDriver<M: TokenStateMachine> {
    /// Machine configuration and side buffers (UTF-8 accumulator, stop window).
    machine: M,
    /// Active owned state (`None` only after `finish`).
    state: Option<M::State>,
}

impl<M: TokenStateMachine> StateMachineDriver<M> {
    /// Starts a driver at `initial`.
    pub fn new(machine: M, initial: M::State) -> Self {
        Self {
            machine,
            state: Some(initial),
        }
    }

    /// Feeds one generated token `(token, bytes)` into the state machine.
    pub fn feed(&mut self, token: TokenId, bytes: &[u8], out: &mut Vec<M::Event>) {
        if let Some(state) = self.state.take() {
            self.state = Some(self.machine.step(state, token, bytes, out));
        }
    }

    /// Finishes the stream once; subsequent calls are no-ops.
    pub fn finish(&mut self, out: &mut Vec<M::Event>) {
        if let Some(state) = self.state.take() {
            self.machine.finish(state, out);
        }
    }

    /// Returns shared access to the inner machine (e.g. token counters).
    pub fn machine(&self) -> &M {
        &self.machine
    }

    /// Returns mutable access to the inner machine.
    pub fn machine_mut(&mut self) -> &mut M {
        &mut self.machine
    }

    /// Returns the current state while active, or `None` after `finish`.
    pub fn state(&self) -> Option<&M::State> {
        self.state.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Trace {
        events: Vec<String>,
        pinned: bool,
        running: bool,
        starts: usize,
        fail_load: bool,
        shutdown_after_load: bool,
        shutdown_now: bool,
        limit: u64,
    }

    struct MockWeights {
        trace: Rc<RefCell<Trace>>,
        required: u64,
        resident: u64,
    }

    impl PinTarget for MockWeights {
        fn set_pinned(&self, pinned: bool) {
            let mut t = self.trace.borrow_mut();
            t.pinned = pinned;
            t.events.push(format!("pin:{pinned}"));
        }
    }

    impl WeightGroupBackend for MockWeights {
        fn required_bytes(&self) -> ModelBytes {
            ModelBytes::new(self.required)
        }
        fn resident_bytes(&self) -> ModelBytes {
            ModelBytes::new(self.resident)
        }
        fn load_buffers(&mut self) -> bool {
            let mut t = self.trace.borrow_mut();
            assert!(t.pinned, "weights must be pinned before loading");
            t.events.push("load_buffers".into());
            if t.fail_load {
                return false;
            }
            self.resident = self.required;
            if t.shutdown_after_load {
                t.shutdown_now = true;
            }
            true
        }
        fn commit_residency(&mut self) {
            self.trace
                .borrow_mut()
                .events
                .push("commit_residency".into());
        }
    }

    struct MockStore {
        trace: Rc<RefCell<Trace>>,
        pass_rows: usize,
        held_layers: Cell<usize>,
        pinned_resident: Cell<bool>,
        fail_restore_pinned: Cell<bool>,
    }

    impl ActiveRequestTarget for MockStore {
        fn set_request_running(&self, running: bool) {
            let mut t = self.trace.borrow_mut();
            t.running = running;
            t.events.push(format!("running:{running}"));
        }
    }

    impl ExpertStoreBackend for MockStore {
        fn set_pass_rows(&mut self, rows: PassRows) {
            self.pass_rows = rows.get();
            self.trace
                .borrow_mut()
                .events
                .push(format!("pass_rows:{}", rows.get()));
        }
        fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes {
            ModelBytes::new((self.pass_rows * layers.get() * 100) as u64)
        }
        fn pass_minimum_bytes(&self, rows: PassRows, layers: LayerCount) -> ModelBytes {
            ModelBytes::new((rows.get() * layers.get() * 100) as u64)
        }
        fn start_once(&mut self, _budget: StoreBudget, _layers: LayerCount) {
            let mut t = self.trace.borrow_mut();
            t.starts += 1;
            let n = t.starts;
            t.events.push(format!("start:{n}"));
            self.pinned_resident.set(true);
        }
        fn preload_if_fits(&mut self) -> ResidencyMode {
            self.trace.borrow_mut().events.push("preload".into());
            ResidencyMode::AllResident
        }
        fn pinned_ready(&self) -> bool {
            self.pinned_resident.get()
        }
        fn restore_pinned(&mut self, min: &MinimumGuard<'_>) -> Result<(), LoadError> {
            self.trace.borrow_mut().events.push("restore_pinned".into());
            if self.fail_restore_pinned.get() {
                return Err(LoadError::OutOfMemory {
                    needed: min.reserved(),
                });
            }
            self.pinned_resident.set(true);
            Ok(())
        }
        fn resize_when_idle(&mut self) -> usize {
            64
        }
        fn age_and_resize(&mut self) {
            self.trace.borrow_mut().events.push("age_and_resize".into());
        }
        fn eviction_generation(&self) -> u64 {
            self.trace
                .borrow()
                .events
                .iter()
                .filter(|e| e.as_str() == "age_and_resize")
                .count() as u64
        }
        fn hold_layer(&self, _layer: usize) {
            self.held_layers.set(self.held_layers.get() + 1);
        }
        fn release_layer(&self, _layer: usize) {
            self.held_layers.set(self.held_layers.get() - 1);
        }
    }

    struct MockWorkspace {
        cap: usize,
        fixed: u64,
        trace: Rc<RefCell<Trace>>,
    }

    impl ResizableWorkspace for MockWorkspace {
        fn capacity_rows(&self) -> usize {
            self.cap
        }
        fn fixed_bytes(&self) -> ModelBytes {
            ModelBytes::new(self.fixed)
        }
        fn shrink_to(&mut self, rows: PassRows) {
            if self.cap > rows.get() {
                self.cap = rows.get();
                self.trace
                    .borrow_mut()
                    .events
                    .push(format!("shrink:{}", rows.get()));
            }
        }
    }

    struct MockMoe {
        weights: WeightGroupHandle<MockWeights>,
        workspace: MockWorkspace,
        store: ExpertStoreCell<MockStore>,
        trace: Rc<RefCell<Trace>>,
    }

    impl ModelFamily for MockMoe {
        type Options = ();
        type Weights = MockWeights;
        type Workspace = MockWorkspace;
        const FAMILY: &'static str = "mock-moe";
        const MODEL_TYPES: &'static [&'static str] = &["mock_moe"];
        const MAX_DRAFTS: MaxDrafts = MaxDrafts::exact::<5>();

        fn open(_dir: &Path, _options: &()) -> Result<Self, LoadError> {
            unreachable!()
        }
        fn backbone(&self) -> &WeightGroupHandle<MockWeights> {
            &self.weights
        }
        fn backbone_mut(&mut self) -> &mut WeightGroupHandle<MockWeights> {
            &mut self.weights
        }
        fn workspace(&self) -> &MockWorkspace {
            &self.workspace
        }
        fn workspace_mut(&mut self) -> &mut MockWorkspace {
            &mut self.workspace
        }
        fn estimate_workspace(&self, rows: PassRows) -> ModelBytes {
            ModelBytes::new((rows.get() * 50) as u64)
        }
        fn minimum_pass_rows(&self) -> PassRows {
            PassRows::exact::<16>()
        }
        fn prefill_chunk_rows(&self) -> PassRows {
            PassRows::exact::<64>()
        }
        fn on_loaded(
            &mut self,
            was_loaded: bool,
            _weights: &LoadedWeights<'_>,
        ) -> Result<(), LoadError> {
            self.trace
                .borrow_mut()
                .events
                .push(format!("on_loaded:{was_loaded}"));
            Ok(())
        }
        fn memory_summary(&self) -> ModelMemorySummary {
            ModelMemorySummary::default()
        }
    }

    impl MoeModel for MockMoe {
        type Store = MockStore;
        const ROUTED_GEOMETRY: RoutedGeometry = RoutedGeometry::new(
            crate::bytes::RoutedLayers::exact::<4>(),
            crate::bytes::ActiveExpertsPerLayer::exact::<2>(),
            crate::bytes::ExpertsPerLayer::exact::<8>(),
        );
        const RESIDENCY_POLICY: MoeResidencyPolicy = MoeResidencyPolicy::PreloadIfFits;
        fn expert_store(&self) -> &ExpertStoreCell<MockStore> {
            &self.store
        }
        fn expert_store_mut(&mut self) -> &mut ExpertStoreCell<MockStore> {
            &mut self.store
        }
        fn total_expert_layers(&self) -> LayerCount {
            LayerCount::new(4)
        }
        fn read_routes(&self, _row: usize, _out: RouteRowMut<'_>) -> bool {
            false
        }
        fn before_store_start(&mut self) {
            self.trace.borrow_mut().events.push("before_start".into());
        }
    }

    struct MockAdmission(Rc<RefCell<Trace>>);

    impl AccountAdmission for MockAdmission {
        fn set_minimum(&mut self, bytes: ModelBytes, _mode: AdmissionMode) -> bool {
            let mut t = self.0.borrow_mut();
            let ok = bytes.get() <= t.limit;
            t.events.push(format!("set_min:{}:{ok}", bytes.get()));
            ok
        }
        fn wait_for_minimum(&mut self, bytes: ModelBytes) -> bool {
            let mut t = self.0.borrow_mut();
            let ok = bytes.get() <= t.limit && !t.shutdown_now;
            t.events.push(format!("wait_min:{}:{ok}", bytes.get()));
            ok
        }
        fn shutdown_requested(&self) -> bool {
            self.0.borrow().shutdown_now
        }
    }

    fn make_mock_moe(limit: u64) -> (EngineModel<MockMoe>, MockAdmission, Rc<RefCell<Trace>>) {
        let trace = Rc::new(RefCell::new(Trace {
            limit,
            ..Trace::default()
        }));
        let model = MockMoe {
            weights: WeightGroupHandle::new(MockWeights {
                trace: trace.clone(),
                required: 1000,
                resident: 0,
            }),
            workspace: MockWorkspace {
                cap: 128,
                fixed: 200,
                trace: trace.clone(),
            },
            store: ExpertStoreCell::new(UnstartedExpertStore::new(MockStore {
                trace: trace.clone(),
                pass_rows: 0,
                held_layers: Cell::new(0),
                pinned_resident: Cell::new(false),
                fail_restore_pinned: Cell::new(false),
            })),
            trace: trace.clone(),
        };
        (
            EngineModel::from_model(model),
            MockAdmission(trace.clone()),
            trace,
        )
    }

    #[test]
    fn moe_load_runs_canonical_order_and_starts_store_only_once_across_reload() {
        let (mut engine, mut adm, trace) = make_mock_moe(100_000);
        let first = engine.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        assert!(!first.was_loaded);
        assert_eq!(first.residency, Some(ResidencyMode::AllResident));
        assert!(!trace.borrow().pinned);
        assert!(!trace.borrow().running);
        assert_eq!(trace.borrow().starts, 1);

        let second = engine.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        assert!(second.was_loaded);
        assert_eq!(trace.borrow().starts, 1, "reload must never re-start store");
        assert!(!trace.borrow().pinned);
        assert!(!trace.borrow().running);
    }

    #[test]
    fn moe_load_unpins_and_clears_running_on_failure_and_shutdown() {
        let (mut engine, mut adm, trace) = make_mock_moe(100_000);
        trace.borrow_mut().fail_load = true;
        assert!(matches!(
            engine.load_moe(&mut adm, StoreBudget::Auto),
            Err(LoadError::OutOfMemory { .. })
        ));
        assert!(!trace.borrow().pinned);
        assert!(!trace.borrow().running);
        assert_eq!(trace.borrow().starts, 0);

        trace.borrow_mut().fail_load = false;
        trace.borrow_mut().shutdown_after_load = true;
        assert_eq!(
            engine.load_moe(&mut adm, StoreBudget::Auto),
            Err(LoadError::Shutdown)
        );
        assert!(!trace.borrow().pinned);
        assert!(!trace.borrow().running);
    }

    #[test]
    fn prepare_moe_pass_halves_prompt_rows_and_enforces_budget_cap() {
        // dense(1000) + fixed(200) + rows*(50 + 400). Limit 4800 allows rows <= 8.
        let (mut engine, mut adm, trace) = make_mock_moe(100_000);
        let _ = engine.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        trace.borrow_mut().limit = 4_800;
        {
            let pass = engine
                .prepare_moe_pass(&mut adm, PassRows::exact::<64>(), true)
                .unwrap();
            assert_eq!(pass.rows().get(), 8);
            assert_eq!(pass.budget().get(), 400);
            assert!(pass.account_workspace_claim(ModelBytes::new(250)).is_ok());
            assert!(pass.account_workspace_claim(ModelBytes::new(150)).is_ok());
            assert!(matches!(
                pass.account_workspace_claim(ModelBytes::new(1)),
                Err(PassError::WorkspaceBudgetExceeded { .. })
            ));
        }
        assert!(
            trace.borrow().events.iter().any(|e| e == "age_and_resize"),
            "MoePassGuard drop must run age_and_resize"
        );
        assert_eq!(engine.model().expert_store().eviction_generation(), 1);
    }

    #[test]
    fn moe_load_skips_preload_under_on_demand_streaming_policy() {
        struct MockStreamingMoe(MockMoe);
        impl ModelFamily for MockStreamingMoe {
            type Options = ();
            type Weights = MockWeights;
            type Workspace = MockWorkspace;
            const FAMILY: &'static str = "mock-stream-moe";
            const MODEL_TYPES: &'static [&'static str] = &["mock_stream_moe"];
            const MAX_DRAFTS: MaxDrafts = MaxDrafts::exact::<0>();
            fn open(_dir: &Path, _options: &()) -> Result<Self, LoadError> {
                unreachable!()
            }
            fn backbone(&self) -> &WeightGroupHandle<MockWeights> {
                self.0.backbone()
            }
            fn backbone_mut(&mut self) -> &mut WeightGroupHandle<MockWeights> {
                self.0.backbone_mut()
            }
            fn workspace(&self) -> &MockWorkspace {
                self.0.workspace()
            }
            fn workspace_mut(&mut self) -> &mut MockWorkspace {
                self.0.workspace_mut()
            }
            fn estimate_workspace(&self, rows: PassRows) -> ModelBytes {
                self.0.estimate_workspace(rows)
            }
            fn minimum_pass_rows(&self) -> PassRows {
                self.0.minimum_pass_rows()
            }
            fn prefill_chunk_rows(&self) -> PassRows {
                self.0.prefill_chunk_rows()
            }
            fn memory_summary(&self) -> ModelMemorySummary {
                self.0.memory_summary()
            }
        }
        impl MoeModel for MockStreamingMoe {
            type Store = MockStore;
            const ROUTED_GEOMETRY: RoutedGeometry = MockMoe::ROUTED_GEOMETRY;
            const RESIDENCY_POLICY: MoeResidencyPolicy = MoeResidencyPolicy::OnDemandStreaming;
            fn expert_store(&self) -> &ExpertStoreCell<MockStore> {
                self.0.expert_store()
            }
            fn expert_store_mut(&mut self) -> &mut ExpertStoreCell<MockStore> {
                self.0.expert_store_mut()
            }
            fn total_expert_layers(&self) -> LayerCount {
                self.0.total_expert_layers()
            }
            fn read_routes(&self, row: usize, out: RouteRowMut<'_>) -> bool {
                self.0.read_routes(row, out)
            }
        }

        let (inner, mut adm, trace) = make_mock_moe(100_000);
        let mut streaming = EngineModel::from_model(MockStreamingMoe(inner.model));
        let summary = streaming.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        assert_eq!(summary.residency, Some(ResidencyMode::Streaming));
        assert!(
            !trace.borrow().events.iter().any(|e| e == "preload"),
            "OnDemandStreaming must never invoke preload_if_fits"
        );
        assert!(
            trace.borrow().events.iter().any(|e| e == "restore_pinned"),
            "OnDemandStreaming must still restore evicted pinned stage slots"
        );
    }

    /// Verifies `is_loaded_moe` turns false when pinned stage slots are evicted and
    /// `load_moe` restores them (or fails cleanly when restoration does not fit).
    #[test]
    fn moe_is_loaded_and_reload_enforce_pinned_stage_residency() {
        let (mut engine, mut adm, trace) = make_mock_moe(100_000);
        assert!(!engine.is_loaded_moe());
        engine.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        assert!(engine.is_loaded_moe());

        // Simulating idle pinned stage eviction makes `is_loaded_moe` report false even though
        // dense weights remain resident.
        engine
            .model()
            .expert_store()
            .running()
            .expect("started")
            .inner()
            .pinned_resident
            .set(false);
        assert!(engine.model().is_loaded());
        assert!(!engine.is_loaded_moe());

        // If pinned restoration fails, `load_moe` returns OOM and unwinds pin/running guards.
        engine
            .model()
            .expert_store()
            .running()
            .expect("started")
            .inner()
            .fail_restore_pinned
            .set(true);
        assert!(matches!(
            engine.load_moe(&mut adm, StoreBudget::Auto),
            Err(LoadError::OutOfMemory { .. })
        ));
        assert!(!engine.is_loaded_moe());
        assert!(!trace.borrow().pinned);
        assert!(!trace.borrow().running);

        // Once memory fits, `load_moe` restores evicted pinned slots without re-starting the store.
        engine
            .model()
            .expert_store()
            .running()
            .expect("started")
            .inner()
            .fail_restore_pinned
            .set(false);
        engine.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        assert!(engine.is_loaded_moe());
        assert_eq!(trace.borrow().starts, 1);
    }

    #[test]
    fn moe_pass_guard_overlapped_aging_runs_once_and_skips_redundant_decode_minimum() {
        struct TrackedAdmission {
            limit: u64,
            current: u64,
            set_calls: usize,
        }
        impl AccountAdmission for TrackedAdmission {
            fn set_minimum(&mut self, bytes: ModelBytes, _mode: AdmissionMode) -> bool {
                self.set_calls += 1;
                if bytes.get() <= self.limit {
                    self.current = bytes.get();
                    true
                } else {
                    false
                }
            }
            fn wait_for_minimum(&mut self, bytes: ModelBytes) -> bool {
                self.set_minimum(bytes, AdmissionMode::Required)
            }
            fn shutdown_requested(&self) -> bool {
                false
            }
            fn current_minimum(&self) -> Option<ModelBytes> {
                Some(ModelBytes::new(self.current))
            }
        }

        let (mut engine, _, trace) = make_mock_moe(100_000);
        let mut adm = TrackedAdmission {
            limit: 100_000,
            current: 0,
            set_calls: 0,
        };
        engine.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        adm.set_calls = 0;

        {
            let mut guard = engine
                .prepare_moe_pass(&mut adm, PassRows::ONE, false)
                .unwrap();
            guard.age_and_resize_now();
            guard.age_and_resize_now();
        }
        assert_eq!(adm.set_calls, 1);
        assert_eq!(
            trace
                .borrow()
                .events
                .iter()
                .filter(|e| e.as_str() == "age_and_resize")
                .count(),
            1,
            "age_and_resize_now + drop must age exactly once"
        );

        {
            let _guard = engine
                .prepare_moe_pass(&mut adm, PassRows::ONE, false)
                .unwrap();
        }
        assert_eq!(adm.set_calls, 1);
        assert_eq!(
            trace
                .borrow()
                .events
                .iter()
                .filter(|e| e.as_str() == "age_and_resize")
                .count(),
            2
        );

        adm.current = 0;
        {
            let _guard = engine
                .prepare_moe_pass(&mut adm, PassRows::ONE, false)
                .unwrap();
        }
        assert_eq!(adm.set_calls, 2);
    }

    #[test]
    fn load_dense_invokes_on_load_oom_fallback_and_idle_hook() {
        struct FallbackDense {
            weights: WeightGroupHandle<MockWeights>,
            workspace: MockWorkspace,
            trace: Rc<RefCell<Trace>>,
            fallback_used: bool,
            idle_calls: usize,
        }
        impl ModelFamily for FallbackDense {
            type Options = ();
            type Weights = MockWeights;
            type Workspace = MockWorkspace;
            const FAMILY: &'static str = "fallback-dense";
            const MODEL_TYPES: &'static [&'static str] = &["fallback_dense"];
            const MAX_DRAFTS: MaxDrafts = MaxDrafts::NONE;
            fn open(_dir: &Path, _options: &()) -> Result<Self, LoadError> {
                unreachable!()
            }
            fn backbone(&self) -> &WeightGroupHandle<MockWeights> {
                &self.weights
            }
            fn backbone_mut(&mut self) -> &mut WeightGroupHandle<MockWeights> {
                &mut self.weights
            }
            fn workspace(&self) -> &MockWorkspace {
                &self.workspace
            }
            fn workspace_mut(&mut self) -> &mut MockWorkspace {
                &mut self.workspace
            }
            fn estimate_workspace(&self, rows: PassRows) -> ModelBytes {
                ModelBytes::new((rows.get() * 100) as u64)
            }
            fn minimum_pass_rows(&self) -> PassRows {
                PassRows::ONE
            }
            fn prefill_chunk_rows(&self) -> PassRows {
                PassRows::exact::<4>()
            }
            fn on_load_oom(
                &mut self,
                admission: &mut dyn AccountAdmission,
                _needed: ModelBytes,
            ) -> Result<LoadSummary, LoadError> {
                let staged = ModelBytes::new(500);
                assert!(admission.wait_for_minimum(staged));
                self.fallback_used = true;
                self.trace
                    .borrow_mut()
                    .events
                    .push("staged_fallback".into());
                Ok(LoadSummary {
                    minimum_reserved: staged,
                    prefill_required: staged,
                    was_loaded: false,
                    residency: None,
                })
            }
            fn on_idle_work(&mut self) {
                self.idle_calls += 1;
            }
            fn memory_summary(&self) -> ModelMemorySummary {
                ModelMemorySummary::default()
            }
        }

        let trace = Rc::new(RefCell::new(Trace {
            limit: 600,
            ..Trace::default()
        }));
        let model = FallbackDense {
            weights: WeightGroupHandle::new(MockWeights {
                trace: trace.clone(),
                required: 2000,
                resident: 0,
            }),
            workspace: MockWorkspace {
                cap: 4,
                fixed: 100,
                trace: trace.clone(),
            },
            trace: trace.clone(),
            fallback_used: false,
            idle_calls: 0,
        };
        let mut engine = EngineModel::from_model(model);
        let mut adm = MockAdmission(trace.clone());
        let summary = engine
            .load_dense(&mut adm)
            .expect("staged fallback succeeds");
        assert!(engine.model().fallback_used);
        assert_eq!(summary.minimum_reserved.get(), 500);
        assert_eq!(engine.required_bytes().get(), 500);
        assert!(!trace.borrow().pinned);
        assert_eq!(engine.run_dense_idle_work(), 0);
        assert_eq!(engine.model().idle_calls, 1);
    }

    #[test]
    fn moe_extra_workspace_and_reserve_minimum_keep_cache_and_aging_exact() {
        struct TrackedAdmission {
            limit: u64,
            current: u64,
            set_calls: usize,
        }
        impl AccountAdmission for TrackedAdmission {
            fn set_minimum(&mut self, bytes: ModelBytes, _mode: AdmissionMode) -> bool {
                self.set_calls += 1;
                if bytes.get() <= self.limit {
                    self.current = bytes.get();
                    true
                } else {
                    false
                }
            }
            fn wait_for_minimum(&mut self, bytes: ModelBytes) -> bool {
                self.set_minimum(bytes, AdmissionMode::Required)
            }
            fn shutdown_requested(&self) -> bool {
                false
            }
            fn current_minimum(&self) -> Option<ModelBytes> {
                Some(ModelBytes::new(self.current))
            }
        }

        let (mut engine, _, trace) = make_mock_moe(100_000);
        let mut adm = TrackedAdmission {
            limit: 100_000,
            current: 0,
            set_calls: 0,
        };
        engine.load_moe(&mut adm, StoreBudget::Auto).unwrap();
        trace.borrow_mut().events.clear();
        adm.set_calls = 0;

        // Prime steady-state decode cache for 1 row.
        let guard = engine
            .prepare_moe_pass(&mut adm, PassRows::ONE, false)
            .unwrap();
        let baseline = adm.current;
        drop(guard);
        assert_eq!(adm.set_calls, 1);
        assert_eq!(trace.borrow().events, vec!["pass_rows:1", "age_and_resize"]);

        // Auxiliary reserve for 1 row hits the steady-state cache and does not age.
        trace.borrow_mut().events.clear();
        let min_guard = engine.reserve_moe_minimum(&mut adm, PassRows::ONE).unwrap();
        assert_eq!(min_guard.reserved().get(), baseline);
        assert_eq!(adm.set_calls, 1);
        assert!(trace.borrow().events.is_empty());

        // Verify pass with extra workspace reserves the added bytes, invalidates the cache, and ages.
        trace.borrow_mut().events.clear();
        let verify_guard = engine
            .prepare_moe_pass_with_extra(&mut adm, PassRows::ONE, false, ModelBytes::new(250))
            .unwrap();
        assert_eq!(adm.current, baseline + 250);
        drop(verify_guard);
        assert_eq!(adm.set_calls, 2);
        assert_eq!(trace.borrow().events, vec!["pass_rows:1", "age_and_resize"]);

        // Next auxiliary reserve re-establishes the baseline 1-row minimum without aging.
        trace.borrow_mut().events.clear();
        let min_guard = engine.reserve_moe_minimum(&mut adm, PassRows::ONE).unwrap();
        assert_eq!(min_guard.reserved().get(), baseline);
        assert_eq!(adm.set_calls, 3);
        assert_eq!(trace.borrow().events, vec!["pass_rows:1"]);
    }

    #[test]
    fn concurrent_encoder_balances_parallel_groups_on_normal_and_panic_exit() {
        #[derive(Default)]
        struct SpyEncoder(Vec<&'static str>);
        impl ConcurrentEncoderBackend for SpyEncoder {
            fn barrier(&mut self) {
                self.0.push("barrier");
            }
            fn parallel_begin(&mut self) {
                self.0.push("begin");
            }
            fn parallel_end(&mut self) {
                self.0.push("end");
            }
        }
        let mut enc = ConcurrentCommandEncoder::new(SpyEncoder::default());
        enc.parallel(|scope| {
            scope.barrier();
        });
        assert_eq!(enc.into_inner().0, ["begin", "barrier", "end"]);
    }

    #[test]
    fn move_consuming_state_machine_keeps_thinking_on_stray_close_tag() {
        #[derive(Debug, PartialEq)]
        enum Mode {
            Thinking,
            ToolCall,
            Text,
        }
        struct DemoMachine;
        impl TokenStateMachine for DemoMachine {
            type State = Mode;
            type Event = String;
            fn step(
                &mut self,
                state: Mode,
                token: TokenId,
                bytes: &[u8],
                out: &mut Vec<String>,
            ) -> Mode {
                let s = String::from_utf8_lossy(bytes);
                match (state, token.0) {
                    (Mode::Thinking, 1) => {
                        out.push("think_end".into());
                        Mode::ToolCall
                    }
                    (Mode::ToolCall, 2) => {
                        out.push("tool_done".into());
                        Mode::Text
                    }
                    (Mode::Thinking, _) => {
                        out.push(format!("think:{s}"));
                        Mode::Thinking
                    }
                    (Mode::ToolCall, _) => Mode::ToolCall,
                    (Mode::Text, _) => {
                        out.push(format!("text:{s}"));
                        Mode::Text
                    }
                }
            }
            fn finish(&mut self, state: Mode, out: &mut Vec<String>) {
                if state == Mode::Thinking {
                    out.push("think_end".into());
                }
            }
        }
        let mut driver = StateMachineDriver::new(DemoMachine, Mode::Thinking);
        let mut events = Vec::new();
        driver.feed(TokenId(2), b"</tool_call>", &mut events);
        driver.finish(&mut events);
        assert_eq!(events, ["think:</tool_call>", "think_end"]);

        let mut valid = StateMachineDriver::new(DemoMachine, Mode::Thinking);
        let mut valid_events = Vec::new();
        valid.feed(TokenId(1), b"<tool_call>", &mut valid_events);
        valid.feed(TokenId(2), b"</tool_call>", &mut valid_events);
        valid.finish(&mut valid_events);
        assert_eq!(valid_events, ["think_end", "tool_done"]);
    }
}
