//! Typed trait wrappers (`ModelFamily`, `MoeModel`, `CausalLmModel`, and
//! `SpeculativeModel`) for Inkling-2-Mini.

use core::ffi::c_int;
use core::mem::size_of;
use core::ptr;
use std::ffi::CString;
use std::path::Path;

use crate::bytes::{
    DraftCount, LayerCount, MaxDrafts, ModelBytes, PassRows, RouteRowMut, RoutedGeometry, TokenId,
    TokenPos, VocabSize,
};
use crate::engine::expert_store::{
    ExpertStoreHandle, expert_store_bytes, expert_store_pass_minimum_bytes,
};
use crate::engine::weights::{
    WeightGroup, weight_group_load, weight_group_required_bytes, weight_group_resident_bytes,
    weight_group_set_resident, weight_group_slot,
};
use crate::gpu::{Gpu, gpu_commit_residency};
use crate::memory::{MemorySlot, memory_pin};
use crate::model::abi::{ModelSnapshot, ModelState, Options};
use crate::traits::{
    AdmittedPass, CausalLmModel, ExpertStoreCell, LoadError, LoadedWeights, ModelFamily,
    ModelMemorySummary, MoeModel, MoeResidencyPolicy, PassError, PinTarget, PrefillArgs,
    ResidencyMode, ResizableWorkspace, SpeculativeModel, StateAllocator, WeightGroupBackend,
    WeightGroupHandle,
};

use super::mtp::{INK2_MTP_MAX_DRAFTS, inkling2_mtp_active_drafts, inkling2_mtp_prepare_weights};
use super::vision::inkling2_vision_resident_bytes;
use super::{
    ExpertRef, INK2_EXPERTS, INK2_MAX_BATCH_ROWS, INK2_MAX_VERIFY, INK2_PHYS_LAYERS,
    INK2_ROUTED_GEOMETRY, INK2_VOCAB, PREFILL_CHUNK, estimate_work_bytes, free_work, global,
    init_once, ink2_accept, ink2_decode_rows, ink2_prefill, ink2_propose_drafts, ink2_read_routes,
    ink2_snapshot_free, ink2_snapshot_logits, ink2_state_free, ink2_state_new, ink2_verify,
    model_sync, pass_local, sync_packed_weight_views, work_alloc, work_resizable_bytes,
};

/// Compile-time draft ceiling matching [`INK2_MTP_MAX_DRAFTS`].
const INKLING2_MAX_DRAFTS_U8: u8 = 7;

const _: () = assert!(INK2_MTP_MAX_DRAFTS == INKLING2_MAX_DRAFTS_U8 as c_int);

/// Opening arguments passed to [`Inkling2Model::open`].
#[derive(Clone, Copy)]
pub struct Inkling2OpenOptions {
    /// Target Metal GPU handle.
    pub gpu: *mut Gpu,
    /// Workspace memory slot registered under the model's account.
    pub work_slot: *mut MemorySlot,
    /// Runtime execution and Inkling-2-Mini family options.
    pub options: Options,
}

/// Non-owning [`WeightGroupBackend`] referencing the process-wide dense backbone.
///
/// Dropping this handle leaves the underlying `WeightGroup` intact so any
/// started [`ExpertStoreHandle`] keeps its registered backbone slot valid.
pub struct Inkling2WeightBackend {
    /// Owning GPU handle used when committing residency sets.
    gpu: *mut Gpu,
    /// Underlying dense text and auxiliary weight group.
    group: *mut WeightGroup,
}

impl PinTarget for Inkling2WeightBackend {
    fn set_pinned(&self, pinned: bool) {
        // SAFETY: `self.group` points to the initialized global dense weight group.
        unsafe {
            let slot = weight_group_slot(self.group);
            if !slot.is_null() {
                memory_pin(slot, c_int::from(pinned));
            }
        }
    }
}

impl WeightGroupBackend for Inkling2WeightBackend {
    fn required_bytes(&self) -> ModelBytes {
        // SAFETY: `self.group` points to the initialized global dense weight group.
        ModelBytes::new(unsafe { weight_group_required_bytes(self.group) })
    }

    fn resident_bytes(&self) -> ModelBytes {
        // SAFETY: `self.group` points to the initialized global dense weight group.
        ModelBytes::new(unsafe { weight_group_resident_bytes(self.group) })
    }

    fn load_buffers(&mut self) -> bool {
        // SAFETY: `self.group` points to the initialized global dense weight group.
        unsafe { weight_group_load(self.group) != 0 }
    }

    fn commit_residency(&mut self) {
        // SAFETY: `self.group` and `self.gpu` remain valid while the model is open.
        unsafe {
            weight_group_set_resident(self.group, 1);
            gpu_commit_residency(self.gpu);
        }
    }
}

/// Resizable activation workspace adapter bound to the active pass's scratch buffers.
#[derive(Debug, Default)]
pub struct Inkling2Workspace;

impl ResizableWorkspace for Inkling2Workspace {
    fn capacity_rows(&self) -> usize {
        // SAFETY: Reads the current pass-local workspace row capacity via raw pointer.
        unsafe { (*pass_local()).work.cap_rows.max(0) as usize }
    }

    fn fixed_bytes(&self) -> ModelBytes {
        // SAFETY: Reads `work_slot.payload` and active pass's resizable bytes via raw pointers.
        unsafe {
            let ws = (*global()).work_slot;
            if ws.is_null() {
                ModelBytes::ZERO
            } else {
                ModelBytes::new((*ws).payload.saturating_sub(work_resizable_bytes()))
            }
        }
    }

    fn shrink_to(&mut self, rows: PassRows) {
        // SAFETY: Synchronizes GPU work before freeing pass-local scratch buffers.
        unsafe {
            let pl = pass_local();
            if ((*pl).work.cap_rows.max(0) as usize) > rows.get() {
                model_sync();
                free_work(&raw mut (*pl).work);
            }
        }
    }
}

/// Owned per-sequence Inkling-2-Mini KV and short-convolution state.
pub struct OwnedInk2State {
    /// Raw opaque state pointer freed on drop.
    raw: *mut ModelState,
}

impl OwnedInk2State {
    /// Returns the raw [`ModelState`] pointer for C-ABI interop.
    pub const fn as_ptr(&self) -> *mut ModelState {
        self.raw
    }

    /// Consumes this wrapper and returns the raw pointer without freeing it.
    pub fn into_raw(self) -> *mut ModelState {
        let raw = self.raw;
        core::mem::forget(self);
        raw
    }
}

impl Drop for OwnedInk2State {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `ink2_state_new` and is owned uniquely.
            unsafe { ink2_state_free(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Owned rolling Inkling-2-Mini snapshot with optional saved FP32 logits.
pub struct OwnedInk2Snapshot {
    /// Raw opaque snapshot pointer freed on drop.
    raw: *mut ModelSnapshot,
}

impl OwnedInk2Snapshot {
    /// Wraps a raw snapshot pointer returned by `snapshot_take` or `snapshot_new_empty`.
    ///
    /// # Safety
    /// `raw` must be null or a uniquely owned snapshot allocated by this module.
    pub unsafe fn from_raw(raw: *mut ModelSnapshot) -> Option<Self> {
        if raw.is_null() {
            None
        } else {
            Some(Self { raw })
        }
    }

    /// Returns the raw [`ModelSnapshot`] pointer for C-ABI interop.
    pub const fn as_ptr(&self) -> *mut ModelSnapshot {
        self.raw
    }

    /// Returns the saved vocabulary logits when captured with logits.
    pub fn logits(&self) -> Option<&[f32]> {
        // SAFETY: `self.raw` is a live snapshot; saved logits contain `INK2_VOCAB` floats.
        let ptr = unsafe { ink2_snapshot_logits(self.raw) };
        if ptr.is_null() {
            None
        } else {
            // SAFETY: Snapshot owns `INK2_VOCAB` initialized FP32 values until `Drop`.
            Some(unsafe { core::slice::from_raw_parts(ptr, INK2_VOCAB as usize) })
        }
    }
}

impl Drop for OwnedInk2Snapshot {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is uniquely owned by this wrapper.
            unsafe { ink2_snapshot_free(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Typed Inkling-2-Mini model family wrapper integrating with `EngineModel`.
pub struct Inkling2Model {
    /// Typed dense backbone weight-group handle.
    backbone: WeightGroupHandle<Inkling2WeightBackend>,
    /// Resizable activation workspace adapter.
    workspace: Inkling2Workspace,
    /// Typestate SSD-backed routed expert store cell.
    store: ExpertStoreCell<ExpertStoreHandle>,
}

/// Copies `rows * INK2_VOCAB` FP32 logits from a raw GPU-mapped output pointer.
unsafe fn copy_logits(ptr: *const f32, rows: usize) -> Vec<f32> {
    let total = rows * (INK2_VOCAB as usize);
    // SAFETY: Caller verified `ptr` is non-null and holds `total` initialized floats.
    unsafe { core::slice::from_raw_parts(ptr, total) }.to_vec()
}

/// Converts a `usize` count into `c_int`, returning [`PassError::InvalidInput`] on overflow.
fn checked_c_int(value: usize, message: &'static str) -> Result<c_int, PassError> {
    c_int::try_from(value).map_err(|_| PassError::InvalidInput(message))
}

impl ModelFamily for Inkling2Model {
    type Options = Inkling2OpenOptions;
    type Weights = Inkling2WeightBackend;
    type Workspace = Inkling2Workspace;

    const FAMILY: &'static str = "Inkling-2-Mini";
    const MODEL_TYPES: &'static [&'static str] = &["inkling2_loop", "inkling2_loop_text"];
    const MAX_DRAFTS: MaxDrafts = MaxDrafts::exact::<INKLING2_MAX_DRAFTS_U8>();

    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError> {
        if options.gpu.is_null() || options.work_slot.is_null() {
            return Err(LoadError::Checkpoint(
                "Inkling-2-Mini open requires non-null gpu and work_slot".to_owned(),
            ));
        }
        let dir_c = CString::new(dir.as_os_str().as_encoded_bytes()).map_err(|_| {
            LoadError::Checkpoint("Inkling-2-Mini checkpoint path contains NUL byte".to_owned())
        })?;
        // SAFETY: `options.gpu`, `options.work_slot`, and `dir_c` are valid for initialization.
        unsafe {
            init_once(
                options.gpu,
                options.work_slot,
                dir_c.as_ptr(),
                &raw const options.options,
            );
            let g = global();
            let Some(unstarted) = ExpertStoreHandle::from_unstarted_raw((*g).experts_store) else {
                return Err(LoadError::Checkpoint(
                    "Inkling-2-Mini expert store is already started".to_owned(),
                ));
            };
            Ok(Self {
                backbone: WeightGroupHandle::new(Inkling2WeightBackend {
                    gpu: (*g).gpu,
                    group: (*g).text_weights,
                }),
                workspace: Inkling2Workspace,
                store: ExpertStoreCell::new(unstarted),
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
        let clamped = rows.get().min(c_int::MAX as usize) as c_int;
        // SAFETY: Reads active `fp8_kv` option and computes page-rounded estimate.
        ModelBytes::new(unsafe { estimate_work_bytes(clamped) })
    }

    fn minimum_pass_rows(&self) -> PassRows {
        PassRows::exact::<{ INK2_MAX_VERIFY as usize }>()
    }

    fn prefill_chunk_rows(&self) -> PassRows {
        PassRows::exact::<{ PREFILL_CHUNK as usize }>()
    }

    fn on_loaded(
        &mut self,
        was_loaded: bool,
        _weights: &LoadedWeights<'_>,
    ) -> Result<(), LoadError> {
        // SAFETY: Dense weights are pinned and resident per `LoadedWeights` proof.
        unsafe {
            sync_packed_weight_views();
            if !was_loaded {
                let g = global();
                inkling2_mtp_prepare_weights((*g).gpu, &raw const (*g).unembed_w);
            }
        }
        Ok(())
    }

    fn memory_summary(&self) -> ModelMemorySummary {
        // SAFETY: Reads global weight-group, vision, and expert-store byte counters.
        unsafe {
            let g = global();
            let dense = if (*g).text_weights.is_null() {
                0
            } else {
                weight_group_resident_bytes((*g).text_weights)
            } + inkling2_vision_resident_bytes();
            let expert_cache = if (*g).experts_store.is_null() {
                0
            } else {
                expert_store_bytes((*g).experts_store)
            };
            ModelMemorySummary {
                dense_bytes: ModelBytes::new(dense),
                expert_cache_bytes: ModelBytes::new(expert_cache),
                required_bytes: ModelBytes::new((*g).required_bytes),
            }
        }
    }
}

impl MoeModel for Inkling2Model {
    type Store = ExpertStoreHandle;
    const ROUTED_GEOMETRY: RoutedGeometry = INK2_ROUTED_GEOMETRY;
    const RESIDENCY_POLICY: MoeResidencyPolicy = MoeResidencyPolicy::PreloadIfFits;

    fn expert_store(&self) -> &ExpertStoreCell<Self::Store> {
        &self.store
    }

    fn expert_store_mut(&mut self) -> &mut ExpertStoreCell<Self::Store> {
        &mut self.store
    }

    fn total_expert_layers(&self) -> LayerCount {
        LayerCount::new(INK2_PHYS_LAYERS as usize)
    }

    fn read_routes(&self, row: usize, out: RouteRowMut<'_>) -> bool {
        ink2_read_routes(row, out)
    }

    fn before_store_start(&mut self) {
        // SAFETY: Allocates one resident GPU address table per physical expert layer.
        unsafe {
            let g = global();
            for l in 0..INK2_PHYS_LAYERS as usize {
                (*g).layer_table[l] = work_alloc((INK2_EXPERTS as usize) * size_of::<ExpertRef>());
                (*g).layer_table_gen[l] = u64::MAX;
            }
        }
    }

    fn after_store_ready(&mut self, _residency: ResidencyMode) {
        // SAFETY: Expert store has started and `work_slot` / `text_weights` are live.
        unsafe {
            let g = global();
            (*g).store_started = 1;
            let load_fixed = (*(*g).work_slot)
                .payload
                .saturating_sub(work_resizable_bytes());
            (*g).required_bytes = weight_group_required_bytes((*g).text_weights)
                + load_fixed
                + estimate_work_bytes(PREFILL_CHUNK)
                + expert_store_pass_minimum_bytes(
                    (*g).experts_store,
                    PREFILL_CHUNK,
                    INK2_PHYS_LAYERS,
                );
            (*g).prepare_prev_rows = 0;
            (*g).prepare_prev_payload = 0;
        }
    }
}

impl CausalLmModel for Inkling2Model {
    type State = OwnedInk2State;
    type Snapshot = OwnedInk2Snapshot;

    fn vocab_size(&self) -> VocabSize {
        VocabSize::new(INK2_VOCAB as usize).expect("INK2_VOCAB is strictly positive")
    }

    fn max_batch_rows(&self) -> PassRows {
        PassRows::exact::<{ INK2_MAX_BATCH_ROWS as usize }>()
    }

    fn max_verify_rows(&self) -> PassRows {
        PassRows::exact::<{ INK2_MAX_VERIFY as usize }>()
    }

    fn is_stop_token(&self, token: TokenId) -> bool {
        // SAFETY: Reads the initialized global `eos_token` scalar.
        unsafe { token.0 == (*global()).eos_token }
    }

    fn new_state(&mut self, _alloc: &mut dyn StateAllocator) -> Option<Self::State> {
        // SAFETY: Allocates a fresh sequence state tracked in `state_slot`.
        let raw = unsafe { ink2_state_new() };
        if raw.is_null() {
            None
        } else {
            Some(OwnedInk2State { raw })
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
            return Err(PassError::InvalidInput(
                "invalid Inkling-2-Mini prefill range",
            ));
        }
        let n = checked_c_int(args.tokens.len(), "prefill length exceeds c_int")?;
        let from = checked_c_int(args.from.0, "prefill offset exceeds c_int")?;
        let capture = match args.capture_at {
            Some(pos) => checked_c_int(pos.0, "capture offset exceeds c_int")?,
            None => -1,
        };
        let ids: Vec<c_int> = args.tokens.iter().map(|t| t.0).collect();
        let mut captured: *mut ModelSnapshot = ptr::null_mut();
        let cap_out = if capture >= 0 {
            &raw mut captured
        } else {
            ptr::null_mut()
        };
        // SAFETY: Weights are resident, pass is admitted, and `ids` covers `n` tokens.
        unsafe {
            let lg = ink2_prefill(
                state.raw,
                ids.as_ptr(),
                n,
                from,
                c_int::from(args.replay),
                capture,
                cap_out,
                ptr::null_mut(),
                ptr::null(),
            );
            if !captured.is_null() {
                ink2_snapshot_free(captured);
            }
            if lg.is_null() {
                return Err(PassError::OutOfMemory {
                    needed: pass.budget(),
                });
            }
            Ok(copy_logits(lg, 1))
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
        if m == 0 || m > INK2_MAX_BATCH_ROWS as usize || tokens.len() != m || positions.len() != m {
            return Err(PassError::InvalidInput(
                "invalid Inkling-2-Mini decode batch dimensions",
            ));
        }
        let mut raw_states = [ptr::null_mut(); INK2_MAX_BATCH_ROWS as usize];
        let mut raw_tokens = [0 as c_int; INK2_MAX_BATCH_ROWS as usize];
        let mut raw_pos = [0 as c_int; INK2_MAX_BATCH_ROWS as usize];
        for i in 0..m {
            raw_states[i] = states[i].raw;
            raw_tokens[i] = tokens[i].0;
            raw_pos[i] = checked_c_int(positions[i].0, "decode position exceeds c_int")?;
        }
        // SAFETY: All state pointers and slice lengths are validated above.
        unsafe {
            let lg = ink2_decode_rows(
                raw_states.as_ptr(),
                raw_tokens.as_ptr(),
                raw_pos.as_ptr(),
                m as c_int,
            );
            if lg.is_null() {
                return Err(PassError::OutOfMemory {
                    needed: pass.budget(),
                });
            }
            Ok(copy_logits(lg, m))
        }
    }
}

impl SpeculativeModel for Inkling2Model {
    fn active_drafts(&self) -> DraftCount {
        let active = inkling2_mtp_active_drafts().clamp(0, INK2_MTP_MAX_DRAFTS) as u8;
        Self::MAX_DRAFTS.clamp_count(active)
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
        let n = usize::from(count.get());
        if n == 0 {
            return Ok(Vec::new());
        }
        if count > self.active_drafts() {
            return Err(PassError::InvalidInput(
                "requested draft count exceeds active MTP drafts",
            ));
        }
        let pos_i = checked_c_int(pos.0, "draft position exceeds c_int")?;
        let mut drafts = [0 as c_int; INK2_MTP_MAX_DRAFTS as usize];
        // SAFETY: `state.raw` is live and `drafts` holds at least `n` entries.
        unsafe {
            let _ = ink2_propose_drafts(
                state.raw,
                token.0,
                pos_i,
                drafts.as_mut_ptr(),
                n as c_int,
                ptr::null_mut(),
            );
        }
        Ok(drafts[..n].iter().map(|&t| TokenId(t)).collect())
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
        if m == 0 || m > INK2_MAX_VERIFY as usize {
            return Err(PassError::InvalidInput(
                "invalid Inkling-2-Mini verify length",
            ));
        }
        let pos_i = checked_c_int(pos.0, "verify position exceeds c_int")?;
        let mut raw_tokens = [0 as c_int; INK2_MAX_VERIFY as usize];
        for (dst, src) in raw_tokens.iter_mut().zip(tokens) {
            *dst = src.0;
        }
        // SAFETY: `state.raw` is live and `raw_tokens` holds `m` initialized token IDs.
        unsafe {
            let lg = ink2_verify(state.raw, raw_tokens.as_ptr(), m as c_int, pos_i);
            if lg.is_null() {
                return Err(PassError::OutOfMemory {
                    needed: pass.budget(),
                });
            }
            Ok(copy_logits(lg, m))
        }
    }

    fn accept(
        &mut self,
        state: &mut Self::State,
        tokens: &[TokenId],
        accepted: usize,
        pos: TokenPos,
    ) {
        let ids: Vec<c_int> = tokens.iter().map(|t| t.0).collect();
        let n = accepted.min(c_int::MAX as usize) as c_int;
        let pos_i = pos.0.min(c_int::MAX as usize) as c_int;
        // SAFETY: `ink2_accept` leaves `state` valid and accepts the committed count.
        unsafe {
            ink2_accept(state.raw, ids.as_ptr(), n, pos_i);
        }
    }
}
