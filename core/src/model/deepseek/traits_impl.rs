//! Safe typestate and trait wrappers over the DeepSeek V4.1 Flash engine.
//!
//! Exposes [`DeepSeekModel`] implementing [`ModelFamily`], [`MoeModel`], [`CausalLmModel`],
//! and [`SpeculativeModel`] with `MAX_DRAFTS = MaxDrafts::exact::<5>()`, along with
//! [`WeightGroupHandle`], [`ExpertStoreCell`], and [`MetalConcurrentBackend`] helpers.

use core::ffi::c_int;
use core::ptr::{self, NonNull};
use std::ffi::CString;
use std::fs;
use std::path::Path;

use crate::base::monotonic_seconds;
use crate::bytes::GIB;
use crate::bytes::{
    DraftCount, LayerCount, MaxDrafts, ModelBytes, PassRows, RouteRowMut, RoutedGeometry,
    StateBytes, TokenId, TokenPos, VocabSize,
};
use crate::engine::expert_store::{
    ExpertStore, expert_store_bytes, expert_store_eviction_generation, expert_store_minimum_bytes,
    expert_store_pass_minimum_bytes, expert_store_pinned_ready, expert_store_preload_if_fits,
    expert_store_restore_pinned, expert_store_set_pass_rows, expert_store_set_request_running,
    expert_store_start,
};
use crate::engine::pass::pass_current;
use crate::engine::weights::{
    WeightGroup, weight_group_load, weight_group_required_bytes, weight_group_resident_bytes,
    weight_group_set_resident, weight_group_slot,
};
use crate::gpu::{Gpu, MetalConcurrentBackend};
use crate::memory::{MemorySlot, memory_pin};
use crate::model::LiveEngineFamily;
use crate::model::abi::Options;
use crate::traits::{
    ActiveRequestTarget, AdmissionMode, AdmittedPass, CausalLmModel, ConcurrentCommandEncoder,
    EngineModel, ExpertStoreBackend, ExpertStoreCell, LoadError, LoadedWeights, MinimumGuard,
    ModelFamily, ModelMemorySummary, MoeModel, MoeResidencyPolicy, PassError, PinTarget,
    PrefillArgs, ReadyExpertStore, ResidencyMode, ResizableWorkspace, SpeculativeModel,
    StateAllocator, StoreBudget, UnstartedExpertStore, WeightGroupBackend, WeightGroupHandle,
};

use super::DEEPSEEK_ROUTED_GEOMETRY;
use super::kernels::{
    deepseek_accept, deepseek_decode_rows, deepseek_forward, deepseek_prefill,
    deepseek_propose_drafts, deepseek_read_routes, deepseek_verify,
};
use super::ops;
use super::state::{
    active, allocate_initial_buffers, base_state, core_weights, deepseek_dense_bytes,
    deepseek_set_state_in_use, deepseek_snapshot_extent, deepseek_snapshot_free,
    deepseek_snapshot_logits, deepseek_snapshot_pos, deepseek_state_bytes, deepseek_state_free,
    deepseek_state_new, dense_bytes, end_token, ensure_prepared, experts_store, fixed_plan,
    fixed_workspace_bytes, model_buffers_ready, note_required_bytes, opt, parked, pass_memory,
    pass_work_rows, prefill_chunk, request_capacity, request_rows, required_bytes,
    resize_shared_work, set_shared_work_demand, shared_work_target, small_work_rows,
    validate_mxfp4_ffn_norms, vision_weights, work_rows, work_slot,
};
use super::types::{
    BATCH_ROWS, BLOCK, CACHE_LAYERS, LAYERS, Snapshot, State, VERIFY_DRAFTS, VOCAB,
};

/// Maximum native DSpark speculative draft tokens (`BLOCK = 5`).
const DEEPSEEK_MAX_DRAFTS: u8 = BLOCK as u8;

/// Parses `eos_token_id` from `dir/config.json`, returning an error message on failure.
pub(super) fn read_eos_token_id(dir: &Path) -> Result<c_int, String> {
    let path = dir.join("config.json");
    let text = fs::read_to_string(&path).map_err(|_| format!("cannot open {}", path.display()))?;
    let root: serde_json::Value =
        serde_json::from_str(&text).map_err(|err| format!("invalid JSON: {err}"))?;
    let Some(num) = root.get("eos_token_id").and_then(serde_json::Value::as_f64) else {
        return Err(format!("{}: no eos_token_id", path.display()));
    };
    Ok(num as c_int)
}

/// Configuration passed into [`DeepSeekModel::open`].
#[derive(Clone, Copy)]
pub struct DeepSeekModelOptions {
    /// Active Metal GPU handle backing model execution.
    pub gpu: *mut Gpu,
    /// Workspace memory slot accounting buffers and host scratch.
    pub work: *mut MemorySlot,
    /// Runtime inference options (`ctx`, `draft`, `lookup`, `deepseek`, etc.).
    pub options: Options,
}

/// Non-dropping handle to the singleton global dense backbone [`WeightGroup`].
pub struct DeepSeekWeights {
    /// Global `core_weights` pointer managed by the C-ABI runtime.
    raw: NonNull<WeightGroup>,
    /// Metal GPU handle committed after residency updates.
    gpu: *mut Gpu,
    /// Wall-clock duration in seconds of the most recent `load_buffers` call.
    last_load_seconds: f64,
}

impl PinTarget for DeepSeekWeights {
    fn set_pinned(&self, pinned: bool) {
        // SAFETY: `self.raw` points to the live global `core_weights` group.
        unsafe {
            memory_pin(weight_group_slot(self.raw.as_ptr()), c_int::from(pinned));
        }
    }
}

impl WeightGroupBackend for DeepSeekWeights {
    fn required_bytes(&self) -> ModelBytes {
        // SAFETY: `self.raw` points to the live global `core_weights` group.
        ModelBytes::new(unsafe { weight_group_required_bytes(self.raw.as_ptr()) })
    }

    fn resident_bytes(&self) -> ModelBytes {
        // SAFETY: `self.raw` points to the live global `core_weights` group.
        ModelBytes::new(unsafe { weight_group_resident_bytes(self.raw.as_ptr()) })
    }

    fn load_buffers(&mut self) -> bool {
        let began = monotonic_seconds();
        // SAFETY: `self.raw` points to the live global `core_weights` group.
        let ok = unsafe {
            super::scales::load_with_scales(|| {
                // A cache hit returns the already packed head. Unloading clears
                // the descriptor, so a subsequent file read needs a new pack.
                let absent = super::state::head_q6.obj.is_null();
                if weight_group_load(self.raw.as_ptr()) == 0 {
                    return false;
                }
                if absent && !super::state::head_q6.obj.is_null() {
                    super::state::pack_q6_head();
                }
                true
            })
        };
        self.last_load_seconds = monotonic_seconds() - began;
        ok
    }

    fn commit_residency(&mut self) {
        // SAFETY: `self.raw` and `self.gpu` remain live for the process lifetime.
        unsafe {
            weight_group_set_resident(self.raw.as_ptr(), 1);
            ops::gpu_commit_residency(self.gpu);
        }
    }
}

/// Non-dropping handle to the singleton global routed [`ExpertStore`].
pub struct DeepSeekStore {
    /// Global `experts_store` pointer managed by the C-ABI runtime.
    raw: NonNull<ExpertStore>,
}

impl DeepSeekStore {
    /// Wraps a raw store pointer for isolated unit tests using mocked `ops::` hooks.
    #[cfg(test)]
    pub(super) const fn from_raw_for_test(raw: NonNull<ExpertStore>) -> Self {
        Self { raw }
    }
}

impl ActiveRequestTarget for DeepSeekStore {
    fn set_request_running(&self, running: bool) {
        // SAFETY: `self.raw` points to the live global `experts_store`.
        unsafe {
            expert_store_set_request_running(self.raw.as_ptr(), c_int::from(running));
        }
    }
}

impl ExpertStoreBackend for DeepSeekStore {
    fn set_pass_rows(&mut self, rows: PassRows) {
        // SAFETY: `self.raw` points to the live global `experts_store`.
        unsafe {
            expert_store_set_pass_rows(self.raw.as_ptr(), rows.get() as c_int);
        }
    }

    fn minimum_bytes(&self, layers: LayerCount) -> ModelBytes {
        // SAFETY: `self.raw` points to the live global `experts_store`.
        ModelBytes::new(unsafe {
            expert_store_minimum_bytes(self.raw.as_ptr(), layers.get() as c_int)
        })
    }

    fn pass_minimum_bytes(&self, rows: PassRows, layers: LayerCount) -> ModelBytes {
        // SAFETY: `self.raw` points to the live global `experts_store`.
        ModelBytes::new(unsafe {
            expert_store_pass_minimum_bytes(
                self.raw.as_ptr(),
                rows.get() as c_int,
                layers.get() as c_int,
            )
        })
    }

    fn start_once(&mut self, budget: StoreBudget, layers: LayerCount) {
        let limit = match budget {
            StoreBudget::Auto => 0,
            StoreBudget::Fixed(bytes) => bytes.get(),
        };
        // SAFETY: `UnstartedExpertStore::start` enforces single invocation.
        unsafe {
            expert_store_start(self.raw.as_ptr(), limit, layers.get() as c_int);
        }
    }

    fn preload_if_fits(&mut self) -> ResidencyMode {
        // SAFETY: `self.raw` points to the live started `experts_store`.
        if unsafe { expert_store_preload_if_fits(self.raw.as_ptr()) } != 0 {
            ResidencyMode::AllResident
        } else {
            ResidencyMode::Streaming
        }
    }

    fn pinned_ready(&self) -> bool {
        // SAFETY: `self.raw` points to the live `experts_store`.
        unsafe { expert_store_pinned_ready(self.raw.as_ptr()) != 0 }
    }

    fn restore_pinned(&mut self, min: &MinimumGuard<'_>) -> Result<(), LoadError> {
        // SAFETY: `self.raw` points to the live started `experts_store` with `min` admitted.
        if unsafe { expert_store_restore_pinned(self.raw.as_ptr()) != 0 } {
            Ok(())
        } else {
            Err(LoadError::OutOfMemory {
                needed: min.reserved(),
            })
        }
    }

    fn resize_when_idle(&mut self) -> usize {
        // SAFETY: `self.raw` points to the live started `experts_store`.
        unsafe {
            ops::expert_store_resize_when_idle(self.raw.as_ptr());
            ops::expert_store_slot_count(self.raw.as_ptr()).max(0) as usize
        }
    }

    fn age_and_resize(&mut self) {
        // SAFETY: `self.raw` points to the live started `experts_store`.
        unsafe { ops::expert_store_age_and_resize(self.raw.as_ptr()) };
    }

    fn eviction_generation(&self) -> u64 {
        // SAFETY: `self.raw` points to the live `experts_store`.
        unsafe { expert_store_eviction_generation(self.raw.as_ptr()) }
    }

    fn hold_layer(&self, layer: usize) {
        // SAFETY: `self.raw` points to the live started `experts_store`.
        unsafe {
            ops::expert_store_hold_layer(self.raw.as_ptr(), layer as c_int);
        }
    }

    fn release_layer(&self, layer: usize) {
        // SAFETY: Caller pairs each release with a matching `hold_layer`.
        unsafe {
            ops::expert_store_release_layer(self.raw.as_ptr(), layer as c_int);
        }
    }
}

/// Resizable activation workspace view over DeepSeek's per-pass and shared GPU buffers.
pub struct DeepSeekWorkspace {
    /// Non-empty marker ensuring construction goes through [`DeepSeekModel::open`].
    _private: (),
}

impl ResizableWorkspace for DeepSeekWorkspace {
    fn capacity_rows(&self) -> usize {
        // SAFETY: Single engine thread reads workspace row capacities.
        unsafe { request_rows.max(work_rows).max(0) as usize }
    }

    fn fixed_bytes(&self) -> ModelBytes {
        // SAFETY: Single engine thread inspects workspace payload and resizable buffers.
        let bytes = unsafe {
            if !work_slot.is_null() && model_buffers_ready != 0 {
                fixed_workspace_bytes()
            } else {
                fixed_plan(false)
            }
        };
        ModelBytes::new(bytes)
    }

    fn shrink_to(&mut self, rows: PassRows) {
        let target_rows = rows.get() as c_int;
        // SAFETY: Single engine thread shrinks idle per-pass and shared workspaces.
        unsafe {
            if model_buffers_ready == 0 {
                return;
            }
            if request_rows > target_rows || pass_work_rows > target_rows {
                request_capacity(target_rows);
            }
            let small = small_work_rows();
            set_shared_work_demand(pass_current(), target_rows.min(small));
            if work_rows > target_rows {
                let next = shared_work_target(small).max(target_rows);
                resize_shared_work(next, small, true);
            }
        }
    }
}

/// RAII-owned per-sequence DeepSeek KV cache and rolling state.
pub struct DeepSeekState {
    /// Live sequence state allocated by `deepseek_state_new`.
    raw: NonNull<State>,
}

impl DeepSeekState {
    /// Returns an immutable raw pointer to the underlying C-ABI [`State`].
    pub fn as_ptr(&self) -> *const State {
        self.raw.as_ptr().cast_const()
    }

    /// Returns a mutable raw pointer to the underlying C-ABI [`State`].
    pub fn as_mut_ptr(&mut self) -> *mut State {
        self.raw.as_ptr()
    }
}

impl Drop for DeepSeekState {
    fn drop(&mut self) {
        // SAFETY: Parks `active` if it matches `self.raw`, then releases KV pages and rings.
        unsafe {
            if active == self.raw.as_ptr() {
                deepseek_set_state_in_use(&raw mut parked);
            }
            deepseek_state_free(self.raw.as_ptr());
        }
    }
}

/// RAII-owned rolling state snapshot captured from a DeepSeek sequence.
pub struct DeepSeekSnapshot {
    /// Live snapshot allocated by `deepseek_snapshot_take` or `deepseek_prefill`.
    raw: NonNull<Snapshot>,
}

impl DeepSeekSnapshot {
    /// Wraps a non-null C-ABI snapshot pointer.
    ///
    /// # Safety
    /// `raw` must be an exclusively owned snapshot freed via `deepseek_snapshot_free`.
    pub unsafe fn from_raw(raw: NonNull<Snapshot>) -> Self {
        Self { raw }
    }

    /// Returns the continuation token position of this snapshot.
    pub fn pos(&self) -> TokenPos {
        // SAFETY: `self.raw` points to a live `Snapshot`.
        TokenPos(unsafe { deepseek_snapshot_pos(self.raw.as_ptr()) } as usize)
    }

    /// Returns the highest layer stored in this snapshot (`LAYERS - 1`, or `20` encoder-only).
    pub fn extent(&self) -> c_int {
        // SAFETY: `self.raw` points to a live `Snapshot`.
        unsafe { deepseek_snapshot_extent(self.raw.as_ptr()) }
    }

    /// Returns stored FP32 logits when the snapshot includes them.
    pub fn logits(&self) -> Option<&[f32]> {
        // SAFETY: When non-null, `logits` stays valid for `VOCAB` floats until `self` drops.
        unsafe {
            let ptr = deepseek_snapshot_logits(self.raw.as_ptr());
            if ptr.is_null() {
                None
            } else {
                Some(core::slice::from_raw_parts(ptr, VOCAB as usize))
            }
        }
    }
}

impl Drop for DeepSeekSnapshot {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is exclusively owned by this wrapper.
        unsafe {
            deepseek_snapshot_free(self.raw.as_ptr());
        }
    }
}

/// Live [`EngineModel`] singleton executing `load_moe`, `prepare_moe_pass`, and `run_idle_work`.
pub(super) static mut LIVE_ENGINE_MODEL: Option<EngineModel<DeepSeekModel>> = None;

/// Borrows the live [`EngineModel`] singleton mutably on the engine thread.
pub(super) unsafe fn live_engine_model_mut() -> Option<&'static mut EngineModel<DeepSeekModel>> {
    let slot = &raw mut LIVE_ENGINE_MODEL;
    // SAFETY: Accessed exclusively on the single engine thread.
    unsafe { (*slot).as_mut() }
}

impl LiveEngineFamily for DeepSeekModel {
    const ATTENTION_WINDOW: Option<c_int> = Some(super::WINDOW);

    fn open_options(
        gpu: *mut Gpu,
        work: *mut MemorySlot,
        options: &Options,
    ) -> DeepSeekModelOptions {
        DeepSeekModelOptions {
            gpu,
            work,
            options: *options,
        }
    }

    unsafe fn live_model_slot() -> *mut Option<EngineModel<Self>> {
        &raw mut LIVE_ENGINE_MODEL
    }
}

/// Typed DeepSeek V4.1 Flash model wrapper backed by the pure-Rust Metal engine.
pub struct DeepSeekModel {
    /// Typed handle around the dense backbone weight group.
    backbone: WeightGroupHandle<DeepSeekWeights>,
    /// Single-start typestate cell wrapping the routed expert cache.
    store: ExpertStoreCell<DeepSeekStore>,
    /// Resizable activation workspace interface.
    workspace: DeepSeekWorkspace,
    /// Active Metal GPU handle.
    gpu: *mut Gpu,
    /// Active workspace memory slot.
    work: *mut MemorySlot,
}

impl DeepSeekModel {
    /// Begins an in-queue concurrent Metal compute encoder on this model's GPU.
    ///
    /// # Safety
    /// The underlying [`Gpu`] handle must remain live until the returned encoder is committed.
    pub unsafe fn begin_concurrent_encoder(
        &self,
    ) -> ConcurrentCommandEncoder<MetalConcurrentBackend> {
        // SAFETY: Caller keeps `self.gpu` valid through commit.
        unsafe { MetalConcurrentBackend::begin(self.gpu) }
    }

    /// Begins a detached concurrent Metal compute encoder on this model's GPU.
    ///
    /// # Safety
    /// The underlying [`Gpu`] handle must remain live until the returned encoder is committed.
    pub unsafe fn begin_detached_concurrent_encoder(
        &self,
    ) -> ConcurrentCommandEncoder<MetalConcurrentBackend> {
        // SAFETY: Caller keeps `self.gpu` valid through commit.
        unsafe { MetalConcurrentBackend::begin_detached(self.gpu) }
    }

    /// Returns the underlying Metal GPU handle.
    pub fn gpu(&self) -> *mut Gpu {
        self.gpu
    }

    /// Returns the workspace memory slot accounting buffers and host scratch.
    pub fn work_slot(&self) -> *mut MemorySlot {
        self.work
    }

    /// Binds `state` as the active engine state if it is not already bound.
    unsafe fn bind_state(state: &mut DeepSeekState) {
        // SAFETY: Single engine thread manages `active` binding.
        unsafe {
            if active != state.raw.as_ptr() {
                deepseek_set_state_in_use(state.raw.as_ptr());
            }
        }
    }

    /// Copies `rows * VOCAB` floats out of `ptr` into an owned vector.
    unsafe fn copy_logits(ptr: *const f32, rows: usize) -> Vec<f32> {
        // SAFETY: Caller verifies `ptr` is non-null and holds `rows * VOCAB` initialized floats.
        unsafe { core::slice::from_raw_parts(ptr, rows * (VOCAB as usize)).to_vec() }
    }
}

impl ModelFamily for DeepSeekModel {
    type Options = DeepSeekModelOptions;
    type Weights = DeepSeekWeights;
    type Workspace = DeepSeekWorkspace;

    const FAMILY: &'static str = "DeepSeek V4.1";
    const MODEL_TYPES: &'static [&'static str] = &["deepseek_v41"];
    const MAX_DRAFTS: MaxDrafts = MaxDrafts::exact::<DEEPSEEK_MAX_DRAFTS>();

    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError> {
        if options.gpu.is_null() || options.work.is_null() {
            return Err(LoadError::Checkpoint(
                "gpu and workspace slot pointers must be non-null".to_string(),
            ));
        }
        let eos = read_eos_token_id(dir).map_err(LoadError::Checkpoint)?;
        let dir_str = dir.to_str().ok_or_else(|| {
            LoadError::Checkpoint("checkpoint path is not valid UTF-8".to_string())
        })?;
        let c_dir = CString::new(dir_str)
            .map_err(|_| LoadError::Checkpoint("checkpoint path contains NUL byte".to_string()))?;
        // SAFETY: `options.gpu` and `options.work` are non-null and validated above.
        unsafe {
            end_token = eos;
            ensure_prepared(
                options.gpu,
                options.work,
                c_dir.as_ptr(),
                &raw const options.options,
            );
            let weights_ptr = NonNull::new(core_weights).ok_or_else(|| {
                LoadError::Checkpoint("core weights failed to register".to_string())
            })?;
            let store_ptr = NonNull::new(experts_store).ok_or_else(|| {
                LoadError::Checkpoint("expert store failed to register".to_string())
            })?;
            let backbone = WeightGroupHandle::new(DeepSeekWeights {
                raw: weights_ptr,
                gpu: options.gpu,
                last_load_seconds: 0.0,
            });
            let store =
                ExpertStoreCell::new(UnstartedExpertStore::new(DeepSeekStore { raw: store_ptr }));
            Ok(Self {
                backbone,
                store,
                workspace: DeepSeekWorkspace { _private: () },
                gpu: options.gpu,
                work: options.work,
            })
        }
    }

    fn backbone(&self) -> &WeightGroupHandle<Self::Weights> {
        &self.backbone
    }

    fn backbone_mut(&mut self) -> &mut WeightGroupHandle<Self::Weights> {
        &mut self.backbone
    }

    fn workspace(&self) -> &Self::Workspace {
        &self.workspace
    }

    fn workspace_mut(&mut self) -> &mut Self::Workspace {
        &mut self.workspace
    }

    fn estimate_workspace(&self, rows: PassRows) -> ModelBytes {
        // SAFETY: Passes `fixed = 0` so `EngineModel` adds `workspace().fixed_bytes()` once.
        let bytes = unsafe {
            let total = pass_memory(rows.get() as c_int, 0);
            let dense = if core_weights.is_null() {
                0
            } else {
                weight_group_required_bytes(core_weights)
            };
            total.saturating_sub(dense)
        };
        ModelBytes::new(bytes)
    }

    fn minimum_pass_rows(&self) -> PassRows {
        // SAFETY: Single engine thread reads `small_work_rows()` (`>= BATCH_ROWS >= 1`).
        let rows = unsafe { small_work_rows().max(1) as usize };
        PassRows::new(rows).unwrap_or_else(PassRows::exact::<1>)
    }

    fn prefill_chunk_rows(&self) -> PassRows {
        // SAFETY: Single engine thread reads `prefill_chunk`.
        let rows = unsafe { prefill_chunk.max(1) as usize };
        PassRows::new(rows).unwrap_or_else(PassRows::exact::<1>)
    }

    fn on_loaded(
        &mut self,
        was_loaded: bool,
        _weights: &LoadedWeights<'_>,
    ) -> Result<(), LoadError> {
        // SAFETY: Dense weights are pinned and resident per `LoadedWeights` proof.
        unsafe {
            if !was_loaded {
                validate_mxfp4_ffn_norms();
            }
        }
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        // SAFETY: This engine owns the model and only publishes complete scale tables.
        self.backbone().resident_bytes().get() > 0 && unsafe { super::scales::ready() }
    }

    fn memory_summary(&self) -> ModelMemorySummary {
        // SAFETY: Single engine thread reads resident byte totals.
        unsafe {
            let dense = if !core_weights.is_null() || !vision_weights.is_null() {
                deepseek_dense_bytes()
            } else {
                0
            };
            let cache = if experts_store.is_null() {
                0
            } else {
                expert_store_bytes(experts_store)
            };
            ModelMemorySummary {
                dense_bytes: ModelBytes::new(dense),
                expert_cache_bytes: ModelBytes::new(cache),
                required_bytes: ModelBytes::new(required_bytes),
            }
        }
    }
}

impl MoeModel for DeepSeekModel {
    type Store = DeepSeekStore;
    const ROUTED_GEOMETRY: RoutedGeometry = DEEPSEEK_ROUTED_GEOMETRY;
    const RESIDENCY_POLICY: MoeResidencyPolicy = MoeResidencyPolicy::OnDemandStreaming;

    fn expert_store(&self) -> &ExpertStoreCell<Self::Store> {
        &self.store
    }

    fn expert_store_mut(&mut self) -> &mut ExpertStoreCell<Self::Store> {
        &mut self.store
    }

    fn total_expert_layers(&self) -> LayerCount {
        // SAFETY: Single engine thread reads `opt.draft`.
        let layers = unsafe { if opt.draft != 0 { CACHE_LAYERS } else { LAYERS } };
        LayerCount::new(layers as usize)
    }

    fn read_routes(&self, row: usize, out: RouteRowMut<'_>) -> bool {
        deepseek_read_routes(row, out)
    }

    fn before_store_start(&mut self) {
        // SAFETY: Executed once immediately before the routed expert store starts.
        unsafe {
            allocate_initial_buffers();
        }
    }

    fn after_store_ready(&mut self, was_loaded: bool, _ready: &ReadyExpertStore<'_>) {
        // SAFETY: Dense weights are resident and `experts_store` has started with pinned slots ready.
        unsafe {
            if model_buffers_ready == 0 {
                base_state();
                model_buffers_ready = 1;
            }
            dense_bytes = weight_group_resident_bytes(core_weights);
            note_required_bytes();
            if !was_loaded {
                eprintln!(
                    "loaded {:.1} GiB of dense weights in {:.1} s",
                    dense_bytes as f64 / GIB,
                    self.backbone.inner().last_load_seconds
                );
            }
        }
    }
}

impl CausalLmModel for DeepSeekModel {
    type State = DeepSeekState;
    type Snapshot = DeepSeekSnapshot;

    fn vocab_size(&self) -> VocabSize {
        VocabSize::new(VOCAB as usize).expect("VOCAB is non-zero")
    }

    fn max_batch_rows(&self) -> PassRows {
        PassRows::exact::<{ BATCH_ROWS as usize }>()
    }

    fn max_verify_rows(&self) -> PassRows {
        PassRows::exact::<{ (VERIFY_DRAFTS + 1) as usize }>()
    }

    fn is_stop_token(&self, token: TokenId) -> bool {
        // SAFETY: Single engine thread reads `end_token`.
        unsafe { token.0 == end_token }
    }

    fn new_state(&mut self, alloc: &mut dyn StateAllocator) -> Option<Self::State> {
        // SAFETY: Queries empty state byte requirement and allocates via `deepseek_state_new`.
        unsafe {
            let needed = StateBytes::new(deepseek_state_bytes(ptr::null(), 0) as u64);
            if !alloc.try_claim_state(needed, AdmissionMode::Required) {
                return None;
            }
            NonNull::new(deepseek_state_new()).map(|raw| DeepSeekState { raw })
        }
    }

    fn prefill(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        _weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        args: PrefillArgs<'_>,
    ) -> Result<Vec<f32>, PassError> {
        if args.tokens.is_empty() || args.from.0 >= args.tokens.len() {
            return Err(PassError::InvalidInput("invalid prefill token range"));
        }
        let capture_pos = match args.capture_at {
            Some(pos) => pos.0 as c_int,
            None => -1,
        };
        let raw_tokens: Vec<c_int> = args.tokens.iter().map(|t| t.0 as c_int).collect();
        let mut snap: *mut Snapshot = ptr::null_mut();
        // SAFETY: `pass` and `_weights` prove admission and pinned dense residency.
        unsafe {
            Self::bind_state(state);
            let lg = deepseek_prefill(
                raw_tokens.as_ptr(),
                raw_tokens.len() as c_int,
                args.from.0 as c_int,
                c_int::from(args.replay),
                capture_pos,
                if capture_pos >= 0 {
                    &raw mut snap
                } else {
                    ptr::null_mut()
                },
                ptr::null(),
            );
            if !snap.is_null() {
                deepseek_snapshot_free(snap);
            }
            if lg.is_null() {
                return Err(PassError::OutOfMemory {
                    needed: pass.budget(),
                });
            }
            Ok(Self::copy_logits(lg, 1))
        }
    }

    fn decode_rows(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        _weights: &LoadedWeights<'_>,
        states: &mut [&mut Self::State],
        tokens: &[TokenId],
        positions: &[TokenPos],
    ) -> Result<Vec<f32>, PassError> {
        let m = states.len();
        if m == 0 || m > BATCH_ROWS as usize || tokens.len() != m || positions.len() != m {
            return Err(PassError::InvalidInput("invalid decode_rows batch slices"));
        }
        let mut raw_tokens = [0 as c_int; BATCH_ROWS as usize];
        let mut raw_pos = [0 as c_int; BATCH_ROWS as usize];
        let mut raw_states = [ptr::null_mut::<State>(); BATCH_ROWS as usize];
        for i in 0..m {
            raw_tokens[i] = tokens[i].0 as c_int;
            raw_pos[i] = positions[i].0 as c_int;
            raw_states[i] = states[i].raw.as_ptr();
        }
        // SAFETY: `pass` and `_weights` prove admission and pinned dense residency.
        unsafe {
            Self::bind_state(states[0]);
            let lg = if m == 1 {
                deepseek_forward(raw_tokens.as_ptr(), 1, raw_pos[0])
            } else {
                deepseek_decode_rows(
                    raw_states.as_mut_ptr(),
                    raw_tokens.as_ptr(),
                    raw_pos.as_ptr(),
                    m as c_int,
                )
            };
            if lg.is_null() {
                return Err(PassError::OutOfMemory {
                    needed: pass.budget(),
                });
            }
            Ok(Self::copy_logits(lg, m))
        }
    }
}

impl SpeculativeModel for DeepSeekModel {
    fn active_drafts(&self) -> DraftCount {
        // SAFETY: Single engine thread reads `opt.draft`.
        let n = unsafe { opt.draft.clamp(0, BLOCK) as u8 };
        Self::MAX_DRAFTS.clamp_count(n)
    }

    fn propose_drafts(
        &mut self,
        _pass: &mut AdmittedPass<'_>,
        _weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        token: TokenId,
        pos: TokenPos,
        count: DraftCount,
    ) -> Result<Vec<TokenId>, PassError> {
        let n = count.get() as usize;
        if n == 0 || n > BLOCK as usize {
            return Err(PassError::InvalidInput("draft count must be in 1..=5"));
        }
        let mut out = [0 as c_int; BLOCK as usize];
        // SAFETY: `_pass` and `_weights` prove admission and pinned dense residency.
        unsafe {
            Self::bind_state(state);
            deepseek_propose_drafts(
                token.0 as c_int,
                pos.0 as c_int,
                out.as_mut_ptr(),
                n as c_int,
            );
        }
        Ok(out[..n].iter().map(|&id| TokenId(id)).collect())
    }

    fn verify(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        _weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        tokens: &[TokenId],
        pos: TokenPos,
    ) -> Result<Vec<f32>, PassError> {
        let m = tokens.len();
        if m == 0 || m > (VERIFY_DRAFTS + 1) as usize {
            return Err(PassError::InvalidInput("invalid verify token count"));
        }
        let raw_tokens: Vec<c_int> = tokens.iter().map(|t| t.0 as c_int).collect();
        // SAFETY: `pass` and `_weights` prove admission and pinned dense residency.
        unsafe {
            Self::bind_state(state);
            let lg = deepseek_verify(raw_tokens.as_ptr(), m as c_int, pos.0 as c_int);
            if lg.is_null() {
                return Err(PassError::OutOfMemory {
                    needed: pass.budget(),
                });
            }
            Ok(Self::copy_logits(lg, m))
        }
    }

    fn accept(
        &mut self,
        state: &mut Self::State,
        tokens: &[TokenId],
        accepted: usize,
        pos: TokenPos,
    ) {
        let n = accepted.min(tokens.len());
        let raw_tokens: Vec<c_int> = tokens[..n].iter().map(|t| t.0 as c_int).collect();
        // SAFETY: Single engine thread updates `state`'s Engram history and draft rings.
        unsafe {
            Self::bind_state(state);
            deepseek_accept(raw_tokens.as_ptr(), n as c_int, pos.0 as c_int);
        }
    }
}
