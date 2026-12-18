//! Typed trait wrappers connecting the Nemotron backbone and aligner to the
//! core engine traits (`ModelFamily`, `MoeModel`, `CausalLmModel`,
//! `SpeculativeModel`, and `AudioAlignModel`).

use core::ffi::{CStr, c_char, c_double, c_int, c_void};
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
use crate::model::abi::{AudioWord, ModelSnapshot, ModelState, Options};
use crate::traits::{
    AdmissionMode, AdmittedPass, AudioAlignModel, CausalLmModel, ExpertStoreCell, LoadError,
    LoadedWeights, ModelFamily, ModelMemorySummary, MoeModel, MoeResidencyPolicy, PassError,
    PrefillArgs, ReadyExpertStore, ResizableWorkspace, SpeculativeModel, StateAllocator,
    WeightGroupHandle,
};

use super::params::{
    NEMO_MAX_BATCH_ROWS, NEMO_MAX_VERIFY, NEMO_MOE_LAYERS, NEMO_MTP_MAX_DRAFTS, NEMO_VOCAB,
};
use super::{
    NEMO_ROUTED_GEOMETRY, PREFILL_CHUNK, active_draft_count, allocate_expert_tables,
    asr_cache_clear, estimate_work_bytes_pub, init_model_metadata, memory_summary_now, nemo_accept,
    nemo_align_audio, nemo_decode_rows, nemo_is_stop_token, nemo_prefill, nemo_propose_drafts,
    nemo_read_routes, nemo_snapshot_free, nemo_snapshot_logits, nemo_state_free, nemo_state_new,
    nemo_verify, refresh_after_load, restore_handles, shrink_work_to, state_rolling_bytes,
    take_handles, work_cap_rows, work_fixed_bytes,
};

/// Stack buffer byte capacity for audio-alignment diagnostic messages.
const ALIGN_ERR_CAP: usize = 256;

/// Opening parameters required to initialize a [`NemotronModel`] handle.
#[derive(Clone, Copy)]
pub struct NemotronOpenOptions {
    /// Live Metal GPU handle executing the model.
    pub gpu: *mut Gpu,
    /// Automatic workspace memory slot registered in the model's account.
    pub work: *mut MemorySlot,
    /// Runtime options (`ctx`, `draft`, and flags).
    pub options: Options,
}

/// Resizable activation workspace view bound to the active cooperative pass.
#[derive(Debug, Default)]
pub struct NemotronWorkspace;

impl ResizableWorkspace for NemotronWorkspace {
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

/// Owning handle around a sequence's hybrid KV and Mamba-2 rolling state.
pub struct NemotronStateHandle {
    /// Non-null pointer allocated by the Nemotron state allocator.
    raw: NonNull<ModelState>,
}

impl NemotronStateHandle {
    /// Wraps an already-allocated raw state pointer, taking ownership.
    ///
    /// # Safety
    /// `raw` must have been returned by Nemotron's state allocator and must not be freed elsewhere.
    pub const unsafe fn from_raw(raw: NonNull<ModelState>) -> Self {
        Self { raw }
    }

    /// Returns the raw mutable `ModelState` pointer for C-ABI interop.
    pub const fn as_ptr(&self) -> *mut ModelState {
        self.raw.as_ptr()
    }

    /// Releases ownership without freeing the underlying state and returns its raw pointer.
    pub fn into_raw(self) -> *mut ModelState {
        let this = ManuallyDrop::new(self);
        this.raw.as_ptr()
    }
}

impl Drop for NemotronStateHandle {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is uniquely owned by this handle.
        unsafe { nemo_state_free(self.raw.as_ptr()) };
    }
}

/// Owning handle around a saved rolling Mamba-2 snapshot and optional logits.
pub struct NemotronSnapshotHandle {
    /// Non-null pointer allocated by the Nemotron snapshot allocator.
    raw: NonNull<ModelSnapshot>,
}

impl NemotronSnapshotHandle {
    /// Wraps an already-allocated raw snapshot pointer, taking ownership.
    ///
    /// # Safety
    /// `raw` must have been returned by Nemotron's snapshot allocator and must not be freed elsewhere.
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
        // SAFETY: `self.raw` is live; returned pointer holds `NEMO_VOCAB` floats when non-null.
        unsafe {
            let ptr_lg = nemo_snapshot_logits(self.raw.as_ptr());
            if ptr_lg.is_null() {
                None
            } else {
                Some(core::slice::from_raw_parts(ptr_lg, NEMO_VOCAB))
            }
        }
    }
}

impl Drop for NemotronSnapshotHandle {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is uniquely owned by this handle.
        unsafe { nemo_snapshot_free(self.raw.as_ptr()) };
    }
}

/// Typed engine-contract wrapper around the Nemotron-H / Nemotron-3.5 model family.
pub struct NemotronModel {
    /// Dense backbone weight-group handle returned to static storage on drop.
    backbone: Option<WeightGroupHandle<OwnedWeightGroup>>,
    /// Pass-local activation workspace adapter.
    workspace: NemotronWorkspace,
    /// Typestate routed expert-store cell returned to static storage on drop.
    store: Option<ExpertStoreCell<ExpertStoreHandle>>,
}

impl Drop for NemotronModel {
    fn drop(&mut self) {
        restore_handles(self.backbone.take(), self.store.take());
    }
}

impl ModelFamily for NemotronModel {
    type Options = NemotronOpenOptions;
    type Weights = OwnedWeightGroup;
    type Workspace = NemotronWorkspace;

    const FAMILY: &'static str = "Nemotron-H";
    const MODEL_TYPES: &'static [&'static str] = &["nemo_speechlm", "nemotron_h"];
    const MAX_DRAFTS: MaxDrafts = MaxDrafts::exact::<{ NEMO_MTP_MAX_DRAFTS as u8 }>();

    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError> {
        if options.gpu.is_null() || options.work.is_null() {
            return Err(LoadError::Checkpoint(
                "nemotron open requires non-null gpu and workspace slot".to_owned(),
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
                "nemotron model handles are already owned by an active instance".to_owned(),
            ));
        };
        Ok(Self {
            backbone: Some(backbone),
            workspace: NemotronWorkspace,
            store: Some(store),
        })
    }

    fn backbone(&self) -> &WeightGroupHandle<Self::Weights> {
        self.backbone
            .as_ref()
            .expect("nemotron backbone handle populated")
    }

    fn backbone_mut(&mut self) -> &mut WeightGroupHandle<Self::Weights> {
        self.backbone
            .as_mut()
            .expect("nemotron backbone handle populated")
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
        PassRows::exact::<NEMO_MAX_BATCH_ROWS>()
    }

    fn prefill_chunk_rows(&self) -> PassRows {
        PassRows::exact::<PREFILL_CHUNK>()
    }

    fn on_idle_work(&mut self) {
        if self.backbone().resident_bytes() == ModelBytes::ZERO {
            // SAFETY: Backbone weights are not resident; safe to drop cached ASR states.
            unsafe { asr_cache_clear() };
        }
    }

    fn memory_summary(&self) -> ModelMemorySummary {
        memory_summary_now()
    }
}

impl MoeModel for NemotronModel {
    type Store = ExpertStoreHandle;
    const ROUTED_GEOMETRY: RoutedGeometry = NEMO_ROUTED_GEOMETRY;
    const RESIDENCY_POLICY: MoeResidencyPolicy = MoeResidencyPolicy::PreloadIfFits;

    fn expert_store(&self) -> &ExpertStoreCell<Self::Store> {
        self.store
            .as_ref()
            .expect("nemotron expert store populated")
    }

    fn expert_store_mut(&mut self) -> &mut ExpertStoreCell<Self::Store> {
        self.store
            .as_mut()
            .expect("nemotron expert store populated")
    }

    fn total_expert_layers(&self) -> LayerCount {
        LayerCount::new(NEMO_MOE_LAYERS)
    }

    fn read_routes(&self, row: usize, out: RouteRowMut<'_>) -> bool {
        nemo_read_routes(row, out)
    }

    fn before_store_start(&mut self) {
        // SAFETY: Executed once immediately before the expert store starts.
        unsafe { allocate_expert_tables() };
    }

    fn after_store_ready(&mut self, _was_loaded: bool, _ready: &ReadyExpertStore<'_>) {
        // SAFETY: Executed once weights and expert tables are initialized and ready.
        unsafe { refresh_after_load() };
    }
}

impl CausalLmModel for NemotronModel {
    type State = NemotronStateHandle;
    type Snapshot = NemotronSnapshotHandle;

    fn vocab_size(&self) -> VocabSize {
        VocabSize::new(NEMO_VOCAB).expect("NEMO_VOCAB is non-zero")
    }

    fn max_batch_rows(&self) -> PassRows {
        PassRows::exact::<NEMO_MAX_BATCH_ROWS>()
    }

    fn max_verify_rows(&self) -> PassRows {
        PassRows::exact::<NEMO_MAX_VERIFY>()
    }

    fn is_stop_token(&self, token: TokenId) -> bool {
        // SAFETY: Pure read of initialized EOS token table.
        unsafe { nemo_is_stop_token(token.0) != 0 }
    }

    fn new_state(&mut self, alloc: &mut dyn StateAllocator) -> Option<Self::State> {
        let rolling = StateBytes::new(state_rolling_bytes() as u64);
        if !alloc.try_claim_state(rolling, AdmissionMode::Required) {
            return None;
        }
        // SAFETY: Model metadata and GPU are initialized when `NemotronModel` is live.
        let raw = unsafe { nemo_state_new() };
        NonNull::new(raw).map(|nn| NemotronStateHandle { raw: nn })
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
            nemo_prefill(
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
        // SAFETY: Non-null return holds `NEMO_VOCAB` floats for the final prefilled token.
        let logits = unsafe { core::slice::from_raw_parts(logits_ptr, NEMO_VOCAB) };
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
        if m == 0 || m > NEMO_MAX_BATCH_ROWS || tokens.len() != m || positions.len() != m {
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

        let mut raw_states = [ptr::null_mut::<ModelState>(); NEMO_MAX_BATCH_ROWS];
        let mut raw_tokens: [c_int; NEMO_MAX_BATCH_ROWS] = [0; NEMO_MAX_BATCH_ROWS];
        let mut raw_pos: [c_int; NEMO_MAX_BATCH_ROWS] = [0; NEMO_MAX_BATCH_ROWS];
        for i in 0..m {
            raw_states[i] = states[i].as_ptr();
            raw_tokens[i] = tokens[i].0;
            raw_pos[i] = c_int::try_from(positions[i].0)
                .map_err(|_| PassError::InvalidInput("decode position exceeds c_int"))?;
        }
        // SAFETY: `weights` proves backbone residency; all slices have length `m <= 8`.
        let logits_ptr = unsafe {
            nemo_decode_rows(
                raw_states.as_ptr(),
                raw_tokens.as_ptr(),
                raw_pos.as_ptr(),
                m as c_int,
            )
        };
        if logits_ptr.is_null() {
            return Err(PassError::OutOfMemory { needed });
        }
        // SAFETY: Non-null return holds `m * NEMO_VOCAB` floats.
        let logits = unsafe { core::slice::from_raw_parts(logits_ptr, m * NEMO_VOCAB) };
        Ok(logits.to_vec())
    }
}

impl SpeculativeModel for NemotronModel {
    fn active_drafts(&self) -> DraftCount {
        let count = active_draft_count().min(NEMO_MTP_MAX_DRAFTS as usize) as u8;
        Self::MAX_DRAFTS.clamp_count(count)
    }

    fn propose_drafts(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        _weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        token: TokenId,
        pos: TokenPos,
        count: DraftCount,
    ) -> Result<Vec<TokenId>, PassError> {
        let active = active_draft_count();
        let n = usize::from(count.get());
        if active == 0 {
            return Err(PassError::InvalidInput("MTP draft head is not active"));
        }
        if n == 0 || n > active {
            return Err(PassError::InvalidInput(
                "draft count out of active MTP range",
            ));
        }
        if pos.0 < 1 {
            return Err(PassError::InvalidInput("MTP propose requires pos >= 1"));
        }
        let pos_i = c_int::try_from(pos.0)
            .map_err(|_| PassError::InvalidInput("MTP position exceeds c_int"))?;
        if token.0 < 0 || (token.0 as usize) >= NEMO_VOCAB {
            return Err(PassError::InvalidInput("MTP token out of vocabulary range"));
        }
        pass.account_workspace_claim(self.estimate_workspace(PassRows::ONE))?;

        let mut raw_drafts: [c_int; NEMO_MTP_MAX_DRAFTS as usize] =
            [0; NEMO_MTP_MAX_DRAFTS as usize];
        // SAFETY: Inputs validated above; writes `n` greedy token IDs into `raw_drafts`.
        unsafe {
            let _ = nemo_propose_drafts(
                state.as_ptr(),
                token.0,
                pos_i,
                raw_drafts.as_mut_ptr(),
                n as c_int,
                ptr::null_mut(),
            );
        }
        Ok(raw_drafts[..n].iter().copied().map(TokenId).collect())
    }

    fn verify(
        &mut self,
        pass: &mut AdmittedPass<'_>,
        _weights: &LoadedWeights<'_>,
        state: &mut Self::State,
        tokens: &[TokenId],
        pos: TokenPos,
    ) -> Result<Vec<f32>, PassError> {
        let count = tokens.len();
        if count == 0 || count > NEMO_MAX_VERIFY {
            return Err(PassError::InvalidInput("verify length must be 1..=16"));
        }
        if count > pass.rows().get() {
            return Err(PassError::InvalidInput(
                "verify length exceeds admitted pass rows",
            ));
        }
        let pos_i = c_int::try_from(pos.0)
            .map_err(|_| PassError::InvalidInput("verify position exceeds c_int"))?;
        let rows_ty = PassRows::new(count).ok_or(PassError::InvalidInput("empty verify batch"))?;
        let needed = self.estimate_workspace(rows_ty);
        pass.account_workspace_claim(needed)?;

        let mut raw_tokens: [c_int; NEMO_MAX_VERIFY] = [0; NEMO_MAX_VERIFY];
        for (i, &t) in tokens.iter().enumerate() {
            raw_tokens[i] = t.0;
        }
        // SAFETY: `weights` proves residency; `raw_tokens[..count]` and `state` are valid.
        let logits_ptr =
            unsafe { nemo_verify(state.as_ptr(), raw_tokens.as_ptr(), count as c_int, pos_i) };
        if logits_ptr.is_null() {
            return Err(PassError::OutOfMemory { needed });
        }
        // SAFETY: Non-null return holds `count * NEMO_VOCAB` floats.
        let logits = unsafe { core::slice::from_raw_parts(logits_ptr, count * NEMO_VOCAB) };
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
        let accepted_i = c_int::try_from(accepted).unwrap_or(c_int::MAX);
        let pos_i = c_int::try_from(pos.0).unwrap_or(c_int::MAX);
        // SAFETY: Delegates validation and rewind to `nemo_accept`.
        unsafe { nemo_accept(state.as_ptr(), raw_tokens.as_ptr(), accepted_i, pos_i) };
    }
}

impl AudioAlignModel for NemotronModel {
    type Word = AudioWord;

    fn align_audio(
        &mut self,
        _weights: &LoadedWeights<'_>,
        audio: &[u8],
        transcript: &str,
    ) -> Result<(Vec<Self::Word>, f64), PassError> {
        if audio.is_empty() {
            return Err(PassError::InvalidInput("empty audio input"));
        }
        let mut words_ptr: *mut AudioWord = ptr::null_mut();
        let mut count: c_int = 0;
        let mut duration: c_double = 0.0;
        let mut err_buf: [c_char; ALIGN_ERR_CAP] = [0; ALIGN_ERR_CAP];

        // SAFETY: Passes valid audio/transcript byte slices and writable output pointers.
        let ok = unsafe {
            nemo_align_audio(
                audio.as_ptr().cast::<c_void>(),
                audio.len(),
                transcript.as_ptr().cast::<c_char>(),
                transcript.len(),
                ptr::null(),
                &raw mut words_ptr,
                &raw mut count,
                &raw mut duration,
                err_buf.as_mut_ptr(),
                ALIGN_ERR_CAP,
            )
        };
        if ok == 0 {
            // SAFETY: `err_buf` is zero-initialized and NUL-terminated by `nemo_align_audio`.
            let err_str = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
            let reason = if err_str.contains("model-ctc-bf16") {
                "checkpoint does not include CTC timestamp aligner"
            } else if err_str.contains("decode") {
                "failed to decode audio input"
            } else {
                "audio timestamp alignment failed"
            };
            return Err(PassError::InvalidInput(reason));
        }

        let words = if !words_ptr.is_null() && count > 0 {
            // SAFETY: `nemo_align_audio` allocated `count` `AudioWord` entries on the C heap.
            let slice = unsafe { core::slice::from_raw_parts(words_ptr, count as usize) };
            let vec = slice.to_vec();
            // SAFETY: Releases the C-heap allocation returned by `nemo_align_audio`.
            unsafe { libc::free(words_ptr.cast::<c_void>()) };
            vec
        } else {
            if !words_ptr.is_null() {
                // SAFETY: Releases any empty non-null C-heap allocation.
                unsafe { libc::free(words_ptr.cast::<c_void>()) };
            }
            Vec::new()
        };
        Ok((words, duration))
    }
}
