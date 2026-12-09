//! Typed trait wrapper connecting Qwen4-35B-A3B to the core engine traits
//! (`ModelFamily`, `MoeModel`, `CausalLmModel`, and `SpeculativeModel`).

use core::ffi::c_int;
use core::mem::ManuallyDrop;
use core::ptr::{self, NonNull};
use std::ffi::CString;
use std::path::Path;

use crate::bytes::{
    DraftCount, LayerCount, MaxDrafts, ModelBytes, PassRows, RouteRowMut, RoutedGeometry,
    StateBytes, TokenId, TokenPos, VocabSize,
};
use crate::engine::expert_store::ExpertStoreHandle;
use crate::engine::weights::OwnedWeightGroup;
use crate::gpu::Gpu;
use crate::memory::MemorySlot;
use crate::model::abi::{ModelSnapshot, ModelState, Options};
use crate::traits::{
    AdmissionMode, AdmittedPass, CausalLmModel, ExpertStoreCell, LoadError, LoadedWeights,
    ModelFamily, ModelMemorySummary, MoeModel, MoeResidencyPolicy, PassError, PrefillArgs,
    ReadyExpertStore, ResidencyMode, ResizableWorkspace, SpeculativeModel, StateAllocator,
    WeightGroupHandle,
};

use super::params::{
    Q4_LAYERS, Q4_MAX_BATCH_ROWS, Q4_MAX_DRAFTS, Q4_MAX_VERIFY, Q4_PREFILL_CHUNK, Q4_VOCAB,
};
use super::{
    Q4_ROUTED_GEOMETRY, active_draft_count, allocate_expert_tables, estimate_work_bytes_pub,
    init_model_metadata, memory_summary_now, q4_accept, q4_decode_rows, q4_is_stop_token,
    q4_prefill, q4_propose_drafts, q4_read_routes, q4_snapshot_free, q4_snapshot_logits,
    q4_state_free, q4_state_new, q4_verify, refresh_after_load, restore_handles, shrink_work_to,
    state_rolling_bytes, take_handles, work_cap_rows, work_fixed_bytes,
};

/// Opening parameters required to initialize a [`Qwen4Model`] handle.
#[derive(Clone, Copy)]
pub struct Qwen4OpenOptions {
    /// Live Metal GPU handle executing the model.
    pub gpu: *mut Gpu,
    /// Automatic workspace memory slot registered in the model's account.
    pub work: *mut MemorySlot,
    /// Runtime options (`ctx`, `draft`, `lookup`, and flags).
    pub options: Options,
}

/// Resizable activation workspace view bound to the active cooperative pass.
#[derive(Debug, Default)]
pub struct Qwen4Workspace;

impl ResizableWorkspace for Qwen4Workspace {
    fn capacity_rows(&self) -> usize {
        work_cap_rows()
    }

    fn fixed_bytes(&self) -> ModelBytes {
        ModelBytes::new(work_fixed_bytes())
    }

    fn shrink_to(&mut self, rows: PassRows) {
        shrink_work_to(rows.get());
    }
}

/// Owning handle around a sequence's hybrid Gated DeltaNet, QSA KV, and PLE state.
pub struct Qwen4StateHandle {
    /// Non-null pointer allocated by the Qwen4 state allocator.
    raw: NonNull<ModelState>,
}

impl Qwen4StateHandle {
    /// Wraps an already-allocated raw state pointer, taking ownership.
    ///
    /// # Safety
    /// `raw` must come from Qwen4's state allocator and must not be freed elsewhere.
    pub const unsafe fn from_raw(raw: NonNull<ModelState>) -> Self {
        Self { raw }
    }

    /// Returns the raw mutable `ModelState` pointer for C-ABI interop.
    pub const fn as_ptr(&self) -> *mut ModelState {
        self.raw.as_ptr()
    }

    /// Releases ownership without freeing the state and returns its raw pointer.
    pub fn into_raw(self) -> *mut ModelState {
        let this = ManuallyDrop::new(self);
        this.raw.as_ptr()
    }
}

impl Drop for Qwen4StateHandle {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is uniquely owned by this handle.
        unsafe { q4_state_free(self.raw.as_ptr()) };
    }
}

/// Owning handle around a saved Qwen4 rolling state snapshot and optional logits.
pub struct Qwen4SnapshotHandle {
    /// Non-null pointer allocated by the Qwen4 snapshot allocator.
    raw: NonNull<ModelSnapshot>,
}

impl Qwen4SnapshotHandle {
    /// Wraps an already-allocated raw snapshot pointer, taking ownership.
    ///
    /// # Safety
    /// `raw` must come from Qwen4's snapshot allocator and must not be freed elsewhere.
    pub const unsafe fn from_raw(raw: NonNull<ModelSnapshot>) -> Self {
        Self { raw }
    }

    /// Returns the raw mutable `ModelSnapshot` pointer for C-ABI interop.
    pub const fn as_ptr(&self) -> *mut ModelSnapshot {
        self.raw.as_ptr()
    }

    /// Releases ownership without freeing the snapshot and returns its raw pointer.
    pub fn into_raw(self) -> *mut ModelSnapshot {
        let this = ManuallyDrop::new(self);
        this.raw.as_ptr()
    }

    /// Returns saved vocabulary logits when captured inside this snapshot.
    pub fn logits(&self) -> Option<&[f32]> {
        // SAFETY: `self.raw` is live; returned pointer holds `Q4_VOCAB` floats when non-null.
        unsafe {
            let ptr_lg = q4_snapshot_logits(self.raw.as_ptr());
            if ptr_lg.is_null() {
                None
            } else {
                Some(core::slice::from_raw_parts(ptr_lg, Q4_VOCAB))
            }
        }
    }
}

impl Drop for Qwen4SnapshotHandle {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is uniquely owned by this handle.
        unsafe { q4_snapshot_free(self.raw.as_ptr()) };
    }
}

/// Typed engine-contract wrapper around the Qwen4-35B-A3B model family.
pub struct Qwen4Model {
    /// Dense backbone weight-group handle returned to static storage on drop.
    backbone: Option<WeightGroupHandle<OwnedWeightGroup>>,
    /// Pass-local activation workspace adapter.
    workspace: Qwen4Workspace,
    /// Typestate routed expert-store cell returned to static storage on drop.
    store: Option<ExpertStoreCell<ExpertStoreHandle>>,
}

impl Drop for Qwen4Model {
    fn drop(&mut self) {
        restore_handles(self.backbone.take(), self.store.take());
    }
}

impl ModelFamily for Qwen4Model {
    type Options = Qwen4OpenOptions;
    type Weights = OwnedWeightGroup;
    type Workspace = Qwen4Workspace;

    const FAMILY: &'static str = "Qwen4";
    const MODEL_TYPES: &'static [&'static str] = &["qwen4_moe"];
    const MAX_DRAFTS: MaxDrafts = MaxDrafts::exact::<{ Q4_MAX_DRAFTS as u8 }>();

    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError> {
        if options.gpu.is_null() || options.work.is_null() {
            return Err(LoadError::Checkpoint(
                "qwen4 open requires non-null gpu and workspace slot".to_owned(),
            ));
        }
        let cdir = CString::new(dir.as_os_str().as_encoded_bytes())
            .map_err(|_| LoadError::Checkpoint("checkpoint path contains NUL byte".to_owned()))?;
        // SAFETY: Caller supplies live `gpu` and `work` pointers in `options`.
        unsafe {
            init_model_metadata(
                options.gpu,
                options.work,
                cdir.as_ptr(),
                &raw const options.options,
            );
        }
        let Some((backbone, store)) = take_handles() else {
            return Err(LoadError::Checkpoint(
                "qwen4 model handles are already owned by an active instance".to_owned(),
            ));
        };
        Ok(Self {
            backbone: Some(backbone),
            workspace: Qwen4Workspace,
            store: Some(store),
        })
    }

    fn backbone(&self) -> &WeightGroupHandle<Self::Weights> {
        self.backbone
            .as_ref()
            .expect("qwen4 backbone handle populated")
    }

    fn backbone_mut(&mut self) -> &mut WeightGroupHandle<Self::Weights> {
        self.backbone
            .as_mut()
            .expect("qwen4 backbone handle populated")
    }

    fn workspace(&self) -> &Self::Workspace {
        &self.workspace
    }

    fn workspace_mut(&mut self) -> &mut Self::Workspace {
        &mut self.workspace
    }

    fn estimate_workspace(&self, rows: PassRows) -> ModelBytes {
        ModelBytes::new(estimate_work_bytes_pub(rows.get()))
    }

    fn minimum_pass_rows(&self) -> PassRows {
        PassRows::exact::<Q4_MAX_BATCH_ROWS>()
    }

    fn prefill_chunk_rows(&self) -> PassRows {
        PassRows::exact::<Q4_PREFILL_CHUNK>()
    }

    fn memory_summary(&self) -> ModelMemorySummary {
        memory_summary_now()
    }
}

impl MoeModel for Qwen4Model {
    type Store = ExpertStoreHandle;
    const ROUTED_GEOMETRY: RoutedGeometry = Q4_ROUTED_GEOMETRY;
    const RESIDENCY_POLICY: MoeResidencyPolicy = MoeResidencyPolicy::OnDemandStreaming;

    fn expert_store(&self) -> &ExpertStoreCell<Self::Store> {
        self.store.as_ref().expect("qwen4 expert store populated")
    }

    fn expert_store_mut(&mut self) -> &mut ExpertStoreCell<Self::Store> {
        self.store.as_mut().expect("qwen4 expert store populated")
    }

    fn total_expert_layers(&self) -> LayerCount {
        LayerCount::new(Q4_LAYERS)
    }

    fn read_routes(&self, row: usize, out: RouteRowMut<'_>) -> bool {
        q4_read_routes(row, out)
    }

    fn before_store_start(&mut self) {
        // SAFETY: Executed once immediately before the expert store starts.
        unsafe { allocate_expert_tables() };
    }

    fn after_store_ready(&mut self, _was_loaded: bool, ready: &ReadyExpertStore<'_>) {
        // SAFETY: Executed once weights and expert tables are initialized and ready.
        unsafe { refresh_after_load(ready.residency() == ResidencyMode::AllResident) };
    }
}

impl CausalLmModel for Qwen4Model {
    type State = Qwen4StateHandle;
    type Snapshot = Qwen4SnapshotHandle;

    fn vocab_size(&self) -> VocabSize {
        VocabSize::new(Q4_VOCAB).expect("Q4_VOCAB is non-zero")
    }

    fn max_batch_rows(&self) -> PassRows {
        PassRows::exact::<Q4_MAX_BATCH_ROWS>()
    }

    fn max_verify_rows(&self) -> PassRows {
        PassRows::exact::<Q4_MAX_VERIFY>()
    }

    fn is_stop_token(&self, token: TokenId) -> bool {
        // SAFETY: Pure read of static stop-token table.
        unsafe { q4_is_stop_token(token.0) != 0 }
    }

    fn new_state(&mut self, alloc: &mut dyn StateAllocator) -> Option<Self::State> {
        let rolling = StateBytes::new(state_rolling_bytes() as u64);
        if !alloc.try_claim_state(rolling, AdmissionMode::Required) {
            return None;
        }
        // SAFETY: Model metadata and GPU are initialized when `Qwen4Model` is live.
        let raw = unsafe { q4_state_new() };
        NonNull::new(raw).map(|nn| Qwen4StateHandle { raw: nn })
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
        let n_i = c_int::try_from(args.tokens.len())
            .map_err(|_| PassError::InvalidInput("prefill token count exceeds c_int"))?;
        let from_i = c_int::try_from(args.from.0)
            .map_err(|_| PassError::InvalidInput("prefill start position exceeds c_int"))?;
        let capture_i = match args.capture_at {
            Some(pos) => c_int::try_from(pos.0)
                .map_err(|_| PassError::InvalidInput("capture position exceeds c_int"))?,
            None => -1,
        };
        let remaining = PassRows::new(args.tokens.len() - args.from.0)
            .ok_or(PassError::InvalidInput("empty prefill span"))?;
        let claim_rows = pass.rows().min(remaining);
        let needed = self.estimate_workspace(claim_rows);
        pass.account_workspace_claim(needed)?;

        let raw_tokens: Vec<c_int> = args.tokens.iter().map(|t| t.0).collect();
        // SAFETY: `weights` proves backbone residency; `state` and `raw_tokens` are valid.
        let logits_ptr = unsafe {
            q4_prefill(
                state.as_ptr(),
                raw_tokens.as_ptr(),
                n_i,
                from_i,
                c_int::from(args.replay),
                capture_i,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            )
        };
        if logits_ptr.is_null() {
            return Err(PassError::OutOfMemory { needed });
        }
        // SAFETY: Non-null return holds `Q4_VOCAB` floats for the final prefilled token.
        let logits = unsafe { core::slice::from_raw_parts(logits_ptr, Q4_VOCAB) };
        Ok(logits.to_vec())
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
        if m == 0 || m > Q4_MAX_BATCH_ROWS || tokens.len() != m || positions.len() != m {
            return Err(PassError::InvalidInput(
                "decode batch size must be 1..=8 with matching slices",
            ));
        }
        if m > pass.rows().get() {
            return Err(PassError::InvalidInput(
                "decode batch exceeds admitted pass rows",
            ));
        }
        let rows_ty = PassRows::new(m).ok_or(PassError::InvalidInput("empty decode batch"))?;
        let needed = self.estimate_workspace(rows_ty);
        pass.account_workspace_claim(needed)?;

        let mut raw_states = [ptr::null_mut::<ModelState>(); Q4_MAX_BATCH_ROWS];
        let mut raw_tokens = [0 as c_int; Q4_MAX_BATCH_ROWS];
        let mut raw_pos = [0 as c_int; Q4_MAX_BATCH_ROWS];
        for i in 0..m {
            raw_states[i] = states[i].as_ptr();
            raw_tokens[i] = tokens[i].0;
            raw_pos[i] = c_int::try_from(positions[i].0)
                .map_err(|_| PassError::InvalidInput("decode position exceeds c_int"))?;
        }
        // SAFETY: `weights` proves backbone residency; all slices have length `m <= 8`.
        let logits_ptr = unsafe {
            q4_decode_rows(
                raw_states.as_ptr(),
                raw_tokens.as_ptr(),
                raw_pos.as_ptr(),
                m as c_int,
            )
        };
        if logits_ptr.is_null() {
            return Err(PassError::OutOfMemory { needed });
        }
        // SAFETY: Non-null return holds `m * Q4_VOCAB` floats.
        let logits = unsafe { core::slice::from_raw_parts(logits_ptr, m * Q4_VOCAB) };
        Ok(logits.to_vec())
    }
}

impl SpeculativeModel for Qwen4Model {
    fn active_drafts(&self) -> DraftCount {
        let count = active_draft_count().min(Q4_MAX_DRAFTS) as u8;
        Self::MAX_DRAFTS.clamp_count(count)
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
        let want = usize::from(count.get()).min(active_draft_count());
        if want == 0 {
            return Ok(Vec::new());
        }
        let pos_i = c_int::try_from(pos.0)
            .map_err(|_| PassError::InvalidInput("draft position exceeds c_int"))?;
        let mut out = vec![0 as c_int; want];
        // SAFETY: `state` is live and `out` has `want` writable slots.
        unsafe {
            q4_propose_drafts(
                state.as_ptr(),
                token.0,
                pos_i,
                out.as_mut_ptr(),
                want as c_int,
                ptr::null_mut(),
            );
        }
        Ok(out.into_iter().map(TokenId).collect())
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
        if m == 0 || m > Q4_MAX_VERIFY {
            return Err(PassError::InvalidInput("verify token count must be 1..=16"));
        }
        if m > pass.rows().get() {
            return Err(PassError::InvalidInput(
                "verify count exceeds admitted pass rows",
            ));
        }
        let rows_ty = PassRows::new(m).ok_or(PassError::InvalidInput("empty verify batch"))?;
        let needed = self.estimate_workspace(rows_ty);
        pass.account_workspace_claim(needed)?;

        let pos_i = c_int::try_from(pos.0)
            .map_err(|_| PassError::InvalidInput("verify position exceeds c_int"))?;
        let raw_tokens: Vec<c_int> = tokens.iter().map(|t| t.0).collect();
        // SAFETY: `weights` proves residency; `state` and `raw_tokens` are valid.
        let logits_ptr =
            unsafe { q4_verify(state.as_ptr(), raw_tokens.as_ptr(), m as c_int, pos_i) };
        if logits_ptr.is_null() {
            return Err(PassError::OutOfMemory { needed });
        }
        // SAFETY: Non-null return holds `m * Q4_VOCAB` floats.
        let logits = unsafe { core::slice::from_raw_parts(logits_ptr, m * Q4_VOCAB) };
        Ok(logits.to_vec())
    }

    fn accept(
        &mut self,
        state: &mut Self::State,
        tokens: &[TokenId],
        accepted: usize,
        pos: TokenPos,
    ) {
        let raw_tokens: Vec<c_int> = tokens.iter().map(|t| t.0).collect();
        let Ok(pos_i) = c_int::try_from(pos.0) else {
            return;
        };
        let Ok(acc_i) = c_int::try_from(accepted) else {
            return;
        };
        // SAFETY: `state` and `raw_tokens` are valid.
        unsafe { q4_accept(state.as_ptr(), raw_tokens.as_ptr(), acc_i, pos_i) };
    }
}
