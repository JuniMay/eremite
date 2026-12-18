//! Typed [`ModelFamily`], [`ImageModel`], and [`VideoModel`] wrappers for
//! MiniMax-H3-Image and MiniMax-H3-Video.

use core::ffi::{c_double, c_int, c_void};
use core::mem::{self, size_of};
use core::ptr;
use core::sync::atomic::AtomicI32;
use std::ffi::CString;
use std::path::Path;

use crate::bytes::{MaxDrafts, ModelBytes, PassRows};
use crate::engine::pass::PassWait;
use crate::engine::weights::{
    WeightGroup, weight_group_load, weight_group_required_bytes, weight_group_resident_bytes,
    weight_group_set_resident, weight_group_slot,
};
use crate::gpu::{Gpu, gpu_commit_residency};
use crate::memory::{MemorySlot, memory_pin, memory_shrink};
use crate::model::LiveEngineFamily;
use crate::model::abi::{
    ImageLimits, ImageRequest, ImageResult, ModelCounters, Options, VideoLimits, VideoRequest,
    VideoResult,
};
use crate::traits::{
    AccountAdmission, EngineModel, ImageModel, LoadError, LoadSummary, LoadedWeights, MinimumGuard,
    ModelFamily, ModelMemorySummary, PassError, PinTarget, ResizableWorkspace, VideoModel,
    WeightGroupBackend, WeightGroupHandle,
};

use super::image_model;
use super::text_encoder::{
    MINIMAX_H3_TEXT_DIM, MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS, minimax_h3_text_encoder_workspace_bytes,
};
use super::video_model;

/// Non-owning [`WeightGroupBackend`] spanning a MiniMax-H3 model's core weight groups.
pub struct MinimaxH3CoreWeights {
    /// Owning GPU device used when committing residency sets, or null when empty.
    gpu: *mut Gpu,
    /// Core `WeightGroup` pointers owned by the singleton model instance.
    groups: Vec<*mut WeightGroup>,
}

impl MinimaxH3CoreWeights {
    /// Creates a backend wrapping `groups` on `gpu`.
    pub fn new(gpu: *mut Gpu, groups: Vec<*mut WeightGroup>) -> Self {
        Self { gpu, groups }
    }
}

impl PinTarget for MinimaxH3CoreWeights {
    fn set_pinned(&self, pinned: bool) {
        for &group in &self.groups {
            if group.is_null() {
                continue;
            }
            // SAFETY: Each non-null `group` belongs to the live opened singleton model.
            unsafe {
                let slot = weight_group_slot(group);
                if !slot.is_null() {
                    memory_pin(slot, c_int::from(pinned));
                }
            }
        }
    }
}

impl WeightGroupBackend for MinimaxH3CoreWeights {
    fn required_bytes(&self) -> ModelBytes {
        let mut total = 0u64;
        for &group in &self.groups {
            if !group.is_null() {
                // SAFETY: Each non-null `group` is a live `WeightGroup`.
                total = total.saturating_add(unsafe { weight_group_required_bytes(group) });
            }
        }
        ModelBytes::new(total)
    }

    fn resident_bytes(&self) -> ModelBytes {
        let mut total = 0u64;
        for &group in &self.groups {
            if !group.is_null() {
                // SAFETY: Each non-null `group` is a live `WeightGroup`.
                total = total.saturating_add(unsafe { weight_group_resident_bytes(group) });
            }
        }
        ModelBytes::new(total)
    }

    fn load_buffers(&mut self) -> bool {
        for &group in &self.groups {
            if group.is_null() {
                continue;
            }
            // SAFETY: Each non-null `group` is a live `WeightGroup` pinned by caller.
            if unsafe { weight_group_load(group) } == 0 {
                return false;
            }
        }
        true
    }

    fn commit_residency(&mut self) {
        for &group in &self.groups {
            if !group.is_null() {
                // SAFETY: Each non-null `group` is a live `WeightGroup`.
                unsafe { weight_group_set_resident(group, 1) };
            }
        }
        if !self.gpu.is_null() {
            // SAFETY: `self.gpu` remains valid while the model is open.
            unsafe { gpu_commit_residency(self.gpu) };
        }
    }
}

/// [`ResizableWorkspace`] adapter around a MiniMax-H3 model's transient workspace slot.
///
/// MiniMax-H3 allocates and releases stage-specific GPU scratch buffers inside each call, so the
/// persistent row capacity is zero and `shrink_to` trims the slot back to its current payload.
#[derive(Debug)]
pub struct MinimaxH3TransientWorkspace {
    /// Model workspace slot registered under its memory account, or null before open.
    work_slot: *mut MemorySlot,
}

impl MinimaxH3TransientWorkspace {
    /// Creates an adapter wrapping `work_slot`.
    pub const fn new(work_slot: *mut MemorySlot) -> Self {
        Self { work_slot }
    }
}

impl ResizableWorkspace for MinimaxH3TransientWorkspace {
    fn capacity_rows(&self) -> usize {
        0
    }

    fn fixed_bytes(&self) -> ModelBytes {
        if self.work_slot.is_null() {
            return ModelBytes::ZERO;
        }
        // SAFETY: `self.work_slot` remains live while the model is open.
        ModelBytes::new(unsafe { (*self.work_slot).payload })
    }

    fn shrink_to(&mut self, _rows: PassRows) {
        if !self.work_slot.is_null() {
            // SAFETY: `self.work_slot` remains live while the model is open.
            unsafe { memory_shrink(self.work_slot) };
        }
    }
}

/// Converts a checkpoint directory path into a NUL-terminated `CString`.
fn encode_dir_path(dir: &Path, family: &str) -> Result<CString, LoadError> {
    CString::new(dir.as_os_str().as_encoded_bytes())
        .map_err(|_| LoadError::Checkpoint(format!("{family} checkpoint path contains NUL byte")))
}

/// Estimates prompt-encoder workspace plus FP32 hidden rows for `rows`, floored by `baseline`.
fn estimate_prompt_workspace(rows: PassRows, baseline: u64) -> ModelBytes {
    let clamped = rows.get().min(MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as usize) as c_int;
    // SAFETY: `clamped` is bounded within `1..=MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS`.
    let text_ws = unsafe { minimax_h3_text_encoder_workspace_bytes(clamped, 0) };
    let hidden = (clamped as u64)
        .saturating_mul(MINIMAX_H3_TEXT_DIM as u64)
        .saturating_mul(size_of::<f32>() as u64);
    ModelBytes::new(text_ws.saturating_add(hidden).max(baseline))
}

/// Opening arguments passed to [`MinimaxH3ImageModel::open`].
#[derive(Clone, Copy)]
pub struct MinimaxH3ImageOpenOptions {
    /// Target Metal GPU handle.
    pub gpu: *mut Gpu,
    /// Workspace memory slot registered under the model's account.
    pub work_slot: *mut MemorySlot,
    /// Runtime execution and MiniMax-H3-Image family options.
    pub options: Options,
}

/// Request arguments passed to [`MinimaxH3ImageModel::generate_image`].
pub struct MinimaxH3ImageCall<'a> {
    /// C-ABI image generation or editing request descriptor.
    pub request: &'a ImageRequest,
    /// Optional cooperative yield wait hook for multi-model scheduling.
    pub wait: Option<&'a PassWait>,
    /// Optional atomic cancellation flag checked between GPU slices.
    pub cancelled: Option<&'a AtomicI32>,
}

/// Owned encoded image bytes and stage timings produced by [`MinimaxH3ImageModel`].
#[derive(Clone, Debug)]
pub struct OwnedImageOutput {
    /// Encoded PNG, JPEG, or WebP file bytes.
    pub data: Vec<u8>,
    /// Prompt tokens encoded, including reference image tokens.
    pub prompt_tokens: c_int,
    /// Wall seconds spent in prompt encoding.
    pub prefill_seconds: c_double,
    /// Wall seconds spent denoising, decoding, and encoding the image.
    pub image_seconds: c_double,
}

/// Live [`EngineModel`] singleton executing MiniMax-H3-Image `load_dense` and idle maintenance.
static mut LIVE_IMAGE_MODEL: Option<EngineModel<MinimaxH3ImageModel>> = None;

/// Live [`EngineModel`] singleton executing MiniMax-H3-Video `load_dense` and idle maintenance.
static mut LIVE_VIDEO_MODEL: Option<EngineModel<MinimaxH3VideoModel>> = None;

/// Typed MiniMax-H3-Image wrapper implementing [`ModelFamily`] and [`ImageModel`].
pub struct MinimaxH3ImageModel {
    /// Core text-to-image weight-group handle (text encoder, DiT, VAE decoder).
    backbone: WeightGroupHandle<MinimaxH3CoreWeights>,
    /// Transient stage workspace adapter.
    workspace: MinimaxH3TransientWorkspace,
    /// Peak default-canvas workspace above the core weight bytes.
    peak_workspace_bytes: u64,
    /// Full-residence requirement reported at open (for staged-fallback logs).
    full_required_bytes: u64,
    /// Staged-fallback baseline requirement reported at open.
    staged_required_bytes: u64,
    /// Display path label used in staged-fallback status messages.
    dir_label: String,
}

impl LiveEngineFamily for MinimaxH3ImageModel {
    fn open_options(
        gpu: *mut Gpu,
        work_slot: *mut MemorySlot,
        options: &Options,
    ) -> MinimaxH3ImageOpenOptions {
        MinimaxH3ImageOpenOptions {
            gpu,
            work_slot,
            options: *options,
        }
    }

    unsafe fn live_model_slot() -> *mut Option<EngineModel<Self>> {
        &raw mut LIVE_IMAGE_MODEL
    }
}

impl MinimaxH3ImageModel {
    /// Returns the baseline bytes needed for staged execution fallback.
    pub const fn staged_required_bytes(&self) -> ModelBytes {
        ModelBytes::new(self.staged_required_bytes)
    }
}

impl ModelFamily for MinimaxH3ImageModel {
    type Options = MinimaxH3ImageOpenOptions;
    type Weights = MinimaxH3CoreWeights;
    type Workspace = MinimaxH3TransientWorkspace;

    const FAMILY: &'static str = "MiniMax-H3-Image";
    const MODEL_TYPES: &'static [&'static str] = &["MiniMaxH3ImagePipeline", "minimax_h3_image"];
    const MAX_DRAFTS: MaxDrafts = MaxDrafts::NONE;

    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError> {
        if options.gpu.is_null() || options.work_slot.is_null() {
            return Err(LoadError::Checkpoint(
                "MiniMax-H3-Image open requires non-null gpu and work_slot".to_owned(),
            ));
        }
        // SAFETY: `options.options` holds `minimax_h3_image` for this model family.
        let img_opts = unsafe { options.options.family.minimax_h3_image };
        if img_opts.text_encoder.is_null() || img_opts.dit.is_null() || img_opts.vae.is_null() {
            return Err(LoadError::Checkpoint(
                "MiniMax-H3-Image requires text_encoder, dit and vae paths".to_owned(),
            ));
        }
        let dir_c = encode_dir_path(dir, Self::FAMILY)?;
        // SAFETY: Validated non-null GPU, workspace slot, checkpoint paths, and directory string.
        unsafe {
            let (full_bytes, staged_bytes) = image_model::open_submodels(
                options.gpu,
                options.work_slot,
                dir_c.as_ptr(),
                &raw const options.options,
            );
            let backbone = WeightGroupHandle::new(MinimaxH3CoreWeights::new(
                image_model::gpu_ptr(),
                image_model::core_weight_groups(),
            ));
            let peak_workspace_bytes = full_bytes.saturating_sub(backbone.required_bytes().get());
            Ok(Self {
                backbone,
                workspace: MinimaxH3TransientWorkspace::new(image_model::work_slot_ptr()),
                peak_workspace_bytes,
                full_required_bytes: full_bytes,
                staged_required_bytes: staged_bytes,
                dir_label: dir.to_string_lossy().into_owned(),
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
        estimate_prompt_workspace(rows, self.peak_workspace_bytes)
    }

    fn minimum_pass_rows(&self) -> PassRows {
        PassRows::ONE
    }

    fn prefill_chunk_rows(&self) -> PassRows {
        PassRows::exact::<{ MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as usize }>()
    }

    fn on_loaded(
        &mut self,
        _was_loaded: bool,
        _weights: &LoadedWeights<'_>,
    ) -> Result<(), LoadError> {
        // SAFETY: `EngineModel::load_dense` just loaded and committed all core weight groups.
        unsafe { image_model::set_full_resident(true) };
        Ok(())
    }

    fn on_load_oom(
        &mut self,
        admission: &mut dyn AccountAdmission,
        _needed: ModelBytes,
    ) -> Result<LoadSummary, LoadError> {
        // SAFETY: Runs on the engine thread after `open_submodels` succeeded.
        unsafe {
            image_model::load_staged_fallback(
                admission,
                &self.dir_label,
                self.full_required_bytes,
                self.staged_required_bytes,
            )
        }
    }

    fn is_loaded(&self) -> bool {
        // SAFETY: Runs on the engine thread against live MiniMax-H3-Image sub-models.
        unsafe { image_model::minimax_h3_image_is_loaded() != 0 }
    }

    fn memory_summary(&self) -> ModelMemorySummary {
        let mut counters = ModelCounters::default();
        // SAFETY: `counters` is a valid writable stack struct.
        unsafe { image_model::read_counters_into(&raw mut counters) };
        ModelMemorySummary {
            dense_bytes: ModelBytes::new(counters.dense_bytes),
            expert_cache_bytes: ModelBytes::ZERO,
            required_bytes: ModelBytes::new(counters.required_bytes),
        }
    }
}

impl ImageModel for MinimaxH3ImageModel {
    type Request<'a> = MinimaxH3ImageCall<'a>;
    type Output = OwnedImageOutput;
    type Limits = ImageLimits;

    fn image_limits(&self) -> Self::Limits {
        let mut limits = ImageLimits::default();
        // SAFETY: `limits` is a valid writable stack struct.
        unsafe { image_model::read_limits_into(&raw mut limits) };
        limits
    }

    fn generate_image(
        &mut self,
        min: &MinimumGuard<'_>,
        request: Self::Request<'_>,
    ) -> Result<Self::Output, PassError> {
        let wait_ptr = request.wait.map_or(ptr::null(), ptr::from_ref);
        let cancel_ptr = request.cancelled.map_or(ptr::null(), ptr::from_ref);
        // SAFETY: `request` borrows valid C-ABI descriptors; `res.data` is freed after copying.
        unsafe {
            let mut res: ImageResult = mem::zeroed();
            let ok = image_model::generate_raw(
                ptr::from_ref(request.request),
                wait_ptr,
                cancel_ptr,
                &raw mut res,
            );
            if ok == 0 || res.data.is_null() {
                if !res.data.is_null() {
                    libc::free(res.data.cast::<c_void>());
                }
                if res.invalid_input != 0 {
                    return Err(PassError::InvalidInput("invalid image generation request"));
                }
                return Err(PassError::OutOfMemory {
                    needed: min.reserved(),
                });
            }
            let data = if res.len == 0 {
                Vec::new()
            } else {
                core::slice::from_raw_parts(res.data, res.len).to_vec()
            };
            libc::free(res.data.cast::<c_void>());
            Ok(OwnedImageOutput {
                data,
                prompt_tokens: res.prompt_tokens,
                prefill_seconds: res.prefill_seconds,
                image_seconds: res.image_seconds,
            })
        }
    }
}

/// Opening arguments passed to [`MinimaxH3VideoModel::open`].
#[derive(Clone, Copy)]
pub struct MinimaxH3VideoOpenOptions {
    /// Target Metal GPU handle.
    pub gpu: *mut Gpu,
    /// Workspace memory slot registered under the model's account.
    pub work_slot: *mut MemorySlot,
    /// Runtime execution and MiniMax-H3-Video family options.
    pub options: Options,
}

/// Request arguments passed to [`MinimaxH3VideoModel::generate_video`].
pub struct MinimaxH3VideoCall<'a> {
    /// C-ABI video generation request descriptor (`T2VA`, `FL2VA`, or `REF2VA`).
    pub request: &'a VideoRequest,
    /// Optional cooperative yield wait hook for multi-model scheduling.
    pub wait: Option<&'a PassWait>,
    /// Optional atomic cancellation flag checked between GPU slices and muxing.
    pub cancelled: Option<&'a AtomicI32>,
}

/// Owned encoded MP4 clip and metadata produced by [`MinimaxH3VideoModel`].
#[derive(Clone, Debug)]
pub struct OwnedVideoOutput {
    /// Encoded H.264/AAC MP4 file bytes.
    pub data: Vec<u8>,
    /// Actual output frame width in pixels.
    pub width: c_int,
    /// Actual output frame height in pixels.
    pub height: c_int,
    /// Actual output frame count.
    pub frames: c_int,
    /// Actual output frame rate in frames per second.
    pub fps: c_int,
    /// Prompt tokens encoded, including reference media tokens.
    pub prompt_tokens: c_int,
    /// Wall seconds spent in prompt encoding.
    pub prefill_seconds: c_double,
    /// Wall seconds spent denoising, VAE decoding, and MP4 muxing.
    pub video_seconds: c_double,
}

/// Typed MiniMax-H3-Video wrapper implementing [`ModelFamily`] and [`VideoModel`].
pub struct MinimaxH3VideoModel {
    /// Core video weight-group handle (text encoder, DiT, optional LoRA, video and audio VAEs).
    backbone: WeightGroupHandle<MinimaxH3CoreWeights>,
    /// Transient stage workspace adapter.
    workspace: MinimaxH3TransientWorkspace,
    /// Peak default-clip workspace above the core weight bytes.
    peak_workspace_bytes: u64,
    /// Full-residence requirement reported at open (for staged-fallback logs).
    full_required_bytes: u64,
    /// Staged-fallback baseline requirement reported at open.
    staged_required_bytes: u64,
    /// Display path label used in staged-fallback status messages.
    dir_label: String,
}

impl LiveEngineFamily for MinimaxH3VideoModel {
    fn open_options(
        gpu: *mut Gpu,
        work_slot: *mut MemorySlot,
        options: &Options,
    ) -> MinimaxH3VideoOpenOptions {
        MinimaxH3VideoOpenOptions {
            gpu,
            work_slot,
            options: *options,
        }
    }

    unsafe fn live_model_slot() -> *mut Option<EngineModel<Self>> {
        &raw mut LIVE_VIDEO_MODEL
    }
}

impl MinimaxH3VideoModel {
    /// Returns the baseline bytes needed for staged execution fallback.
    pub const fn staged_required_bytes(&self) -> ModelBytes {
        ModelBytes::new(self.staged_required_bytes)
    }
}

impl ModelFamily for MinimaxH3VideoModel {
    type Options = MinimaxH3VideoOpenOptions;
    type Weights = MinimaxH3CoreWeights;
    type Workspace = MinimaxH3TransientWorkspace;

    const FAMILY: &'static str = "MiniMax-H3-Video";
    const MODEL_TYPES: &'static [&'static str] = &["MiniMaxH3ModularPipeline", "MiniMaxH3Pipeline"];
    const MAX_DRAFTS: MaxDrafts = MaxDrafts::NONE;

    fn open(dir: &Path, options: &Self::Options) -> Result<Self, LoadError> {
        if options.gpu.is_null() || options.work_slot.is_null() {
            return Err(LoadError::Checkpoint(
                "MiniMax-H3-Video open requires non-null gpu and work_slot".to_owned(),
            ));
        }
        // SAFETY: `options.options` holds `minimax_h3_video` for this model family.
        let vid_opts = unsafe { options.options.family.minimax_h3_video };
        if vid_opts.text_encoder.is_null()
            || vid_opts.dit.is_null()
            || vid_opts.vae.is_null()
            || vid_opts.audio_vae.is_null()
        {
            return Err(LoadError::Checkpoint(
                "MiniMax-H3-Video requires text_encoder, dit, vae and audio_vae paths".to_owned(),
            ));
        }
        let dir_c = encode_dir_path(dir, Self::FAMILY)?;
        // SAFETY: Validated non-null GPU, workspace slot, checkpoint paths, and directory string.
        unsafe {
            let (full_bytes, staged_bytes) = video_model::open_submodels(
                options.gpu,
                options.work_slot,
                dir_c.as_ptr(),
                &raw const options.options,
            );
            let backbone = WeightGroupHandle::new(MinimaxH3CoreWeights::new(
                video_model::gpu_ptr(),
                video_model::core_weight_groups(),
            ));
            let peak_workspace_bytes = full_bytes.saturating_sub(backbone.required_bytes().get());
            Ok(Self {
                backbone,
                workspace: MinimaxH3TransientWorkspace::new(video_model::work_slot_ptr()),
                peak_workspace_bytes,
                full_required_bytes: full_bytes,
                staged_required_bytes: staged_bytes,
                dir_label: dir.to_string_lossy().into_owned(),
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
        estimate_prompt_workspace(rows, self.peak_workspace_bytes)
    }

    fn minimum_pass_rows(&self) -> PassRows {
        PassRows::ONE
    }

    fn prefill_chunk_rows(&self) -> PassRows {
        PassRows::exact::<{ MINIMAX_H3_TEXT_MAX_PROMPT_TOKENS as usize }>()
    }

    fn on_loaded(
        &mut self,
        _was_loaded: bool,
        _weights: &LoadedWeights<'_>,
    ) -> Result<(), LoadError> {
        // SAFETY: `EngineModel::load_dense` just loaded and committed all core weight groups.
        unsafe { video_model::set_full_resident(true) };
        Ok(())
    }

    fn on_load_oom(
        &mut self,
        admission: &mut dyn AccountAdmission,
        _needed: ModelBytes,
    ) -> Result<LoadSummary, LoadError> {
        // SAFETY: Runs on the engine thread after `open_submodels` succeeded.
        unsafe {
            video_model::load_staged_fallback(
                admission,
                &self.dir_label,
                self.full_required_bytes,
                self.staged_required_bytes,
            )
        }
    }

    fn is_loaded(&self) -> bool {
        // SAFETY: Runs on the engine thread against live MiniMax-H3-Video sub-models.
        unsafe { video_model::minimax_h3_video_is_loaded() != 0 }
    }

    fn memory_summary(&self) -> ModelMemorySummary {
        let mut counters = ModelCounters::default();
        // SAFETY: `counters` is a valid writable stack struct.
        unsafe { video_model::read_counters_into(&raw mut counters) };
        ModelMemorySummary {
            dense_bytes: ModelBytes::new(counters.dense_bytes),
            expert_cache_bytes: ModelBytes::ZERO,
            required_bytes: ModelBytes::new(counters.required_bytes),
        }
    }
}

impl VideoModel for MinimaxH3VideoModel {
    type Request<'a> = MinimaxH3VideoCall<'a>;
    type Output = OwnedVideoOutput;
    type Limits = VideoLimits;

    fn video_limits(&self) -> Self::Limits {
        let mut limits = VideoLimits::default();
        // SAFETY: `limits` is a valid writable stack struct.
        unsafe { video_model::read_limits_into(&raw mut limits) };
        limits
    }

    fn generate_video(
        &mut self,
        min: &MinimumGuard<'_>,
        request: Self::Request<'_>,
    ) -> Result<Self::Output, PassError> {
        let wait_ptr = request.wait.map_or(ptr::null(), ptr::from_ref);
        let cancel_ptr = request.cancelled.map_or(ptr::null(), ptr::from_ref);
        // SAFETY: `request` borrows valid C-ABI descriptors; `res.data` is freed after copying.
        unsafe {
            let mut res: VideoResult = mem::zeroed();
            let ok = video_model::generate_raw(
                ptr::from_ref(request.request),
                wait_ptr,
                cancel_ptr,
                &raw mut res,
            );
            if ok == 0 || res.data.is_null() {
                if !res.data.is_null() {
                    libc::free(res.data.cast::<c_void>());
                }
                if res.invalid_input != 0 {
                    return Err(PassError::InvalidInput("invalid video generation request"));
                }
                return Err(PassError::OutOfMemory {
                    needed: min.reserved(),
                });
            }
            let data = if res.len == 0 {
                Vec::new()
            } else {
                core::slice::from_raw_parts(res.data, res.len).to_vec()
            };
            libc::free(res.data.cast::<c_void>());
            Ok(OwnedVideoOutput {
                data,
                width: res.width,
                height: res.height,
                frames: res.frames,
                fps: res.fps,
                prompt_tokens: res.prompt_tokens,
                prefill_seconds: res.prefill_seconds,
                video_seconds: res.video_seconds,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    use crate::memory::{
        MemoryAccount, MemoryKind, memory_account_init, memory_free, memory_new, memory_slot_init,
    };
    use crate::model::abi::{
        FamilyOptions, MinimaxH3ImageOptions, MinimaxH3VideoOptions, VideoVariant,
    };

    /// Compile-time helper asserting `ImageModel` implementation.
    fn assert_image_model<M: ModelFamily + ImageModel>() {}

    /// Compile-time helper asserting `VideoModel` implementation.
    fn assert_video_model<M: ModelFamily + VideoModel>() {}

    /// Returns a base zeroed `Options` holding `family`.
    fn make_options(family: FamilyOptions) -> Options {
        Options {
            ctx: 0,
            dump_fd: -1,
            routes_fd: -1,
            draft: 0,
            lookup: 0,
            quiet: 1,
            fp8_kv: 0,
            family,
        }
    }

    /// Verifies trait bounds and associated family metadata constants.
    #[test]
    fn trait_bounds_and_metadata() {
        assert_image_model::<MinimaxH3ImageModel>();
        assert_video_model::<MinimaxH3VideoModel>();

        assert_eq!(MinimaxH3ImageModel::FAMILY, "MiniMax-H3-Image");
        assert_eq!(
            MinimaxH3ImageModel::MODEL_TYPES,
            &["MiniMaxH3ImagePipeline", "minimax_h3_image"]
        );
        assert_eq!(MinimaxH3ImageModel::MAX_DRAFTS, MaxDrafts::NONE);

        assert_eq!(MinimaxH3VideoModel::FAMILY, "MiniMax-H3-Video");
        assert_eq!(
            MinimaxH3VideoModel::MODEL_TYPES,
            &["MiniMaxH3ModularPipeline", "MiniMaxH3Pipeline"]
        );
        assert_eq!(MinimaxH3VideoModel::MAX_DRAFTS, MaxDrafts::NONE);
    }

    /// Verifies `open` rejects null handles, missing checkpoint paths, and NUL directory bytes.
    #[test]
    fn open_rejects_invalid_arguments() {
        let non_null_gpu = core::ptr::dangling_mut::<Gpu>();
        let non_null_slot = core::ptr::dangling_mut::<MemorySlot>();
        let dummy_path = c"weights.safetensors".as_ptr();
        let bad_dir = Path::new(OsStr::from_bytes(b"bad\0dir"));

        let img_empty = MinimaxH3ImageOptions {
            text_encoder: ptr::null(),
            dit: ptr::null(),
            vae: ptr::null(),
        };
        let img_full = MinimaxH3ImageOptions {
            text_encoder: dummy_path,
            dit: dummy_path,
            vae: dummy_path,
        };
        let img_null_gpu = MinimaxH3ImageOpenOptions {
            gpu: ptr::null_mut(),
            work_slot: non_null_slot,
            options: make_options(FamilyOptions {
                minimax_h3_image: img_full,
            }),
        };
        assert!(matches!(
            MinimaxH3ImageModel::open(Path::new("model"), &img_null_gpu),
            Err(LoadError::Checkpoint(_))
        ));
        let img_null_slot = MinimaxH3ImageOpenOptions {
            gpu: non_null_gpu,
            work_slot: ptr::null_mut(),
            options: make_options(FamilyOptions {
                minimax_h3_image: img_full,
            }),
        };
        assert!(matches!(
            MinimaxH3ImageModel::open(Path::new("model"), &img_null_slot),
            Err(LoadError::Checkpoint(_))
        ));
        let img_missing_paths = MinimaxH3ImageOpenOptions {
            gpu: non_null_gpu,
            work_slot: non_null_slot,
            options: make_options(FamilyOptions {
                minimax_h3_image: img_empty,
            }),
        };
        assert!(matches!(
            MinimaxH3ImageModel::open(Path::new("model"), &img_missing_paths),
            Err(LoadError::Checkpoint(_))
        ));
        let img_nul_dir = MinimaxH3ImageOpenOptions {
            gpu: non_null_gpu,
            work_slot: non_null_slot,
            options: make_options(FamilyOptions {
                minimax_h3_image: img_full,
            }),
        };
        assert!(matches!(
            MinimaxH3ImageModel::open(bad_dir, &img_nul_dir),
            Err(LoadError::Checkpoint(_))
        ));

        let vid_empty = MinimaxH3VideoOptions {
            text_encoder: ptr::null(),
            dit: ptr::null(),
            vae: ptr::null(),
            audio_vae: ptr::null(),
            lora: ptr::null(),
            lora_strength: 1.0,
            default_steps: 0,
            shift_video: 0.0,
            shift_audio: 0.0,
            variant: VideoVariant::Fl2va,
        };
        let vid_full = MinimaxH3VideoOptions {
            text_encoder: dummy_path,
            dit: dummy_path,
            vae: dummy_path,
            audio_vae: dummy_path,
            ..vid_empty
        };
        let vid_null_gpu = MinimaxH3VideoOpenOptions {
            gpu: ptr::null_mut(),
            work_slot: non_null_slot,
            options: make_options(FamilyOptions {
                minimax_h3_video: vid_full,
            }),
        };
        assert!(matches!(
            MinimaxH3VideoModel::open(Path::new("model"), &vid_null_gpu),
            Err(LoadError::Checkpoint(_))
        ));
        let vid_missing_paths = MinimaxH3VideoOpenOptions {
            gpu: non_null_gpu,
            work_slot: non_null_slot,
            options: make_options(FamilyOptions {
                minimax_h3_video: vid_empty,
            }),
        };
        assert!(matches!(
            MinimaxH3VideoModel::open(Path::new("model"), &vid_missing_paths),
            Err(LoadError::Checkpoint(_))
        ));
        let vid_nul_dir = MinimaxH3VideoOpenOptions {
            gpu: non_null_gpu,
            work_slot: non_null_slot,
            options: make_options(FamilyOptions {
                minimax_h3_video: vid_full,
            }),
        };
        assert!(matches!(
            MinimaxH3VideoModel::open(bad_dir, &vid_nul_dir),
            Err(LoadError::Checkpoint(_))
        ));
    }

    /// Verifies empty core weight backend and transient workspace adapter behavior.
    #[test]
    fn empty_weights_and_transient_workspace() {
        let mut weights = MinimaxH3CoreWeights::new(ptr::null_mut(), vec![ptr::null_mut()]);
        assert_eq!(weights.required_bytes(), ModelBytes::ZERO);
        assert_eq!(weights.resident_bytes(), ModelBytes::ZERO);
        weights.set_pinned(true);
        weights.set_pinned(false);
        assert!(weights.load_buffers());
        weights.commit_residency();

        let mut null_ws = MinimaxH3TransientWorkspace::new(ptr::null_mut());
        assert_eq!(null_ws.capacity_rows(), 0);
        assert_eq!(null_ws.fixed_bytes(), ModelBytes::ZERO);
        null_ws.shrink_to(PassRows::ONE);

        // SAFETY: Stack account and slot stay live until after `memory_free`.
        unsafe {
            let mem = memory_new();
            let mut acct: MemoryAccount = mem::zeroed();
            let mut slot: MemorySlot = mem::zeroed();
            memory_account_init(mem, &raw mut acct, c"ws-test".as_ptr(), 0);
            memory_slot_init(
                &raw mut slot,
                &raw mut acct,
                MemoryKind::Model,
                ptr::null_mut(),
                c"work".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let mut ws = MinimaxH3TransientWorkspace::new(&raw mut slot);
            assert_eq!(ws.capacity_rows(), 0);
            assert_eq!(ws.fixed_bytes(), ModelBytes::ZERO);
            ws.shrink_to(PassRows::ONE);
            memory_free(mem);
        }
    }
}
