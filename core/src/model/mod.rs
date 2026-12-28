//! Model family registry, checkpoint type lookup, and shared ABI structures.
//!
//! External callers cannot forge an [`EngineLoadEntry`], [`EngineIdleEntry`],
//! or [`EngineIsLoadedEntry`] directly without going through [`engine_load_dense`],
//! [`engine_load_moe`], [`engine_idle_dense`], [`engine_idle_moe`],
//! [`engine_is_loaded_dense`], or [`engine_is_loaded_moe`]:
//!
//! ```compile_fail
//! use eremite_core::model::{EngineLoadEntry, EngineLoadKind};
//!
//! let _entry = EngineLoadEntry {
//!     kind: EngineLoadKind::Dense,
//!     run: unimplemented!(),
//! };
//! ```
//!
//! ```compile_fail
//! use eremite_core::model::{EngineIdleEntry, EngineLoadKind};
//!
//! let _entry = EngineIdleEntry {
//!     kind: EngineLoadKind::Dense,
//!     run: unimplemented!(),
//! };
//! ```
//!
//! ```compile_fail
//! use eremite_core::model::{EngineIsLoadedEntry, EngineLoadKind};
//!
//! let _entry = EngineIsLoadedEntry {
//!     kind: EngineLoadKind::Dense,
//!     run: unimplemented!(),
//! };
//! ```
//!
//! ```compile_fail
//! use core::ffi::{c_char, c_int};
//! use eremite_core::gpu::Gpu;
//! use eremite_core::memory::MemorySlot;
//! use eremite_core::model::{ModelOps, Options};
//!
//! unsafe extern "C" fn raw_loader(
//!     _: *mut Gpu,
//!     _: *mut MemorySlot,
//!     _: *const c_char,
//!     _: *const Options,
//! ) -> c_int {
//!     1
//! }
//!
//! let _ops = ModelOps {
//!     load: Some(raw_loader),
//!     ..ModelOps::empty()
//! };
//! ```
//!
//! ```compile_fail
//! use core::ffi::c_int;
//! use eremite_core::model::ModelOps;
//!
//! unsafe extern "C" fn raw_is_loaded() -> c_int {
//!     1
//! }
//!
//! let _ops = ModelOps {
//!     is_loaded: Some(raw_is_loaded),
//!     ..ModelOps::empty()
//! };
//! ```

use core::ffi::{CStr, c_char, c_int};
use core::ptr;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use crate::base::{die_msg, xmalloc};
use crate::bytes::RoutedGeometry;
use crate::engine::weights::weight_group_set_stop_on_quit;
use crate::gpu::Gpu;
use crate::memory::{
    Memory, MemoryAccount, MemoryAccountAdmission, MemoryAdmission, MemoryKind, MemorySlot,
    memory_account_init, memory_pin, memory_set_minimum, memory_slot_init,
};
use crate::traits::{EngineModel, LoadError, ModelFamily, MoeModel, StoreBudget};

/// Canonical `#[repr(C)]` model options, counters, media requests, and `ModelOps`.
pub mod abi;
/// DeepSeek V4.1 Flash sparse-attention MoE family, vision encoder, and Engram tables.
pub mod deepseek;
/// LFM3 (`d1`) decision model family and image preprocessing.
pub mod lfm3;
/// MiniMax-H3 image and video diffusion model family.
pub mod minimax_h3;
/// Nemotron-H hybrid Mamba/attention/MoE family, audio encoder, and CTC aligner.
pub mod nemotron;
/// Qwen4-35B-A3B hybrid Gated DeltaNet, sparse QSA attention, PLE, and FP8 or NVFP4 experts.
pub mod qwen4;

pub use abi::{Model, ModelOps, Options};

/// Raw C-ABI function signature executed when loading a registered family.
pub(crate) type RawLoadFn =
    unsafe extern "C" fn(*mut Gpu, *mut MemorySlot, *const c_char, *const Options) -> c_int;

/// Raw C-ABI function signature executed during periodic idle maintenance.
pub(crate) type RawIdleFn = unsafe extern "C" fn() -> c_int;

/// Raw C-ABI function signature reporting whether required weights and pinned stage slots are loaded.
pub(crate) type RawIsLoadedFn = unsafe extern "C" fn() -> c_int;

/// Lifecycle path bound into a sealed [`EngineLoadEntry`] or [`EngineIdleEntry`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EngineLoadKind {
    /// Dense or multi-stage family dispatched through [`EngineModel::load_dense`].
    Dense,
    /// Mixture-of-experts family dispatched through [`EngineModel::load_moe`].
    Moe,
}

/// Sealed loader entry point constructible only via [`engine_load_dense`] or [`engine_load_moe`].
#[derive(Clone, Copy)]
pub struct EngineLoadEntry {
    /// Whether this entry dispatches through `load_dense` or `load_moe`.
    kind: EngineLoadKind,
    /// Monomorphized `EngineModel` trampoline function pointer.
    run: RawLoadFn,
}

impl EngineLoadEntry {
    /// Returns whether this loader dispatches through `load_dense` or `load_moe`.
    pub const fn kind(&self) -> EngineLoadKind {
        self.kind
    }

    /// Invokes the underlying `EngineModel` loader trampoline.
    ///
    /// # Safety
    /// Caller supplies live `gpu`, `work`, `dir`, and `options` on the engine thread.
    pub unsafe fn call(
        &self,
        gpu: *mut Gpu,
        work: *mut MemorySlot,
        dir: *const c_char,
        options: *const Options,
    ) -> c_int {
        // SAFETY: `self.run` was created by `engine_load_dense` or `engine_load_moe`.
        unsafe { (self.run)(gpu, work, dir, options) }
    }

    /// Wraps a synthetic loader callback for unit tests inside `core::model`.
    #[cfg(test)]
    const fn test_stub(run: RawLoadFn) -> Self {
        Self {
            kind: EngineLoadKind::Dense,
            run,
        }
    }
}

/// Sealed idle-work entry point constructible only via [`engine_idle_dense`] or [`engine_idle_moe`].
#[derive(Clone, Copy)]
pub struct EngineIdleEntry {
    /// Whether this entry dispatches through dense or MoE idle maintenance.
    kind: EngineLoadKind,
    /// Monomorphized `EngineModel` idle trampoline function pointer.
    run: RawIdleFn,
}

impl EngineIdleEntry {
    /// Returns whether this idle handler targets a dense or MoE family.
    pub const fn kind(&self) -> EngineLoadKind {
        self.kind
    }

    /// Invokes the underlying `EngineModel` idle maintenance trampoline.
    ///
    /// # Safety
    /// Caller invokes exclusively on the engine thread.
    pub unsafe fn call(&self) -> c_int {
        // SAFETY: `self.run` was created by `engine_idle_dense` or `engine_idle_moe`.
        unsafe { (self.run)() }
    }
}

/// Sealed readiness entry point constructible only via [`engine_is_loaded_dense`] or
/// [`engine_is_loaded_moe`].
#[derive(Clone, Copy)]
pub struct EngineIsLoadedEntry {
    /// Whether this entry checks dense readiness or MoE readiness (including pinned stage slots).
    kind: EngineLoadKind,
    /// Monomorphized `EngineModel` readiness trampoline function pointer.
    run: RawIsLoadedFn,
}

impl EngineIsLoadedEntry {
    /// Returns whether this readiness entry targets a dense or MoE family.
    pub const fn kind(&self) -> EngineLoadKind {
        self.kind
    }

    /// Invokes the underlying `EngineModel` readiness trampoline.
    ///
    /// # Safety
    /// Caller invokes exclusively on the engine thread.
    pub unsafe fn call(&self) -> c_int {
        // SAFETY: `self.run` was created by `engine_is_loaded_dense` or `engine_is_loaded_moe`.
        unsafe { (self.run)() }
    }
}

/// Singleton engine-thread host binding a [`ModelFamily`] to its live [`EngineModel`] slot.
pub trait LiveEngineFamily: ModelFamily + 'static {
    /// Sliding attention window in tokens, if the family has one.
    const ATTENTION_WINDOW: Option<c_int> = None;

    /// Builds family open options from the runtime GPU, workspace slot, and options struct.
    fn open_options(gpu: *mut Gpu, work: *mut MemorySlot, options: &Options) -> Self::Options;

    /// Updates runtime options on an already-opened live model before reloading.
    fn refresh_options(&mut self, _options: &Options) {}

    /// Returns the engine-thread singleton slot storing this family's live [`EngineModel`].
    ///
    /// # Safety
    /// Accessed exclusively on the single engine thread.
    unsafe fn live_model_slot() -> *mut Option<EngineModel<Self>>;
}

/// Opens `M`'s live [`EngineModel`] singleton on first load and returns mutable access.
unsafe fn ensure_live_engine_model<M: LiveEngineFamily>(
    gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    options: *const Options,
) -> Option<&'static mut EngineModel<M>> {
    // SAFETY: Runs exclusively on the engine thread with valid pointers.
    unsafe {
        let slot = &mut *M::live_model_slot();
        if slot.is_none() {
            let path = Path::new(OsStr::from_bytes(CStr::from_ptr(dir).to_bytes()));
            let open_opts = M::open_options(gpu, work, &*options);
            match EngineModel::<M>::open(path, &open_opts) {
                Ok(em) => *slot = Some(em),
                Err(LoadError::Checkpoint(msg)) => die_msg(&msg),
                Err(_) => return None,
            }
        } else if let Some(em) = slot.as_mut() {
            em.model_mut().refresh_options(&*options);
        }
        slot.as_mut()
    }
}

/// Monomorphized `EngineModel::load_dense` trampoline for one [`LiveEngineFamily`].
unsafe extern "C" fn run_engine_load_dense<M: LiveEngineFamily>(
    gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    options: *const Options,
) -> c_int {
    if gpu.is_null() || work.is_null() || dir.is_null() || options.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies live `gpu`, `work`, `dir`, and `options` on the engine thread.
    unsafe {
        let Some(em) = ensure_live_engine_model::<M>(gpu, work, dir, options) else {
            return 0;
        };
        let Some(mut admission) = MemoryAccountAdmission::new((*work).account) else {
            return 0;
        };
        match em.load_dense(&mut admission) {
            Ok(_) => 1,
            Err(LoadError::Checkpoint(msg)) => die_msg(&msg),
            Err(_) => 0,
        }
    }
}

/// Monomorphized `EngineModel::load_moe` trampoline for one MoE [`LiveEngineFamily`].
unsafe extern "C" fn run_engine_load_moe<M: LiveEngineFamily + MoeModel>(
    gpu: *mut Gpu,
    work: *mut MemorySlot,
    dir: *const c_char,
    options: *const Options,
) -> c_int {
    if gpu.is_null() || work.is_null() || dir.is_null() || options.is_null() {
        return 0;
    }
    // SAFETY: Caller supplies live `gpu`, `work`, `dir`, and `options` on the engine thread.
    unsafe {
        let Some(em) = ensure_live_engine_model::<M>(gpu, work, dir, options) else {
            return 0;
        };
        let Some(mut admission) = MemoryAccountAdmission::new((*work).account) else {
            return 0;
        };
        match em.load_moe(&mut admission, StoreBudget::Auto) {
            Ok(_) => 1,
            Err(LoadError::Checkpoint(msg)) => die_msg(&msg),
            Err(_) => 0,
        }
    }
}

/// Monomorphized `EngineModel::run_dense_idle_work` trampoline for a dense [`LiveEngineFamily`].
unsafe extern "C" fn run_engine_idle_dense<M: LiveEngineFamily>() -> c_int {
    // SAFETY: Accessed exclusively on the engine thread.
    unsafe {
        let slot = &mut *M::live_model_slot();
        slot.as_mut()
            .map_or(0, |em| em.run_dense_idle_work() as c_int)
    }
}

/// Monomorphized `EngineModel::run_idle_work` trampoline for an MoE [`LiveEngineFamily`].
unsafe extern "C" fn run_engine_idle_moe<M: LiveEngineFamily + MoeModel>() -> c_int {
    // SAFETY: Accessed exclusively on the engine thread.
    unsafe {
        let slot = &mut *M::live_model_slot();
        slot.as_mut().map_or(0, |em| em.run_idle_work() as c_int)
    }
}

/// Monomorphized `EngineModel::is_loaded_dense` trampoline for a dense [`LiveEngineFamily`].
unsafe extern "C" fn run_engine_is_loaded_dense<M: LiveEngineFamily>() -> c_int {
    // SAFETY: Accessed exclusively on the engine thread.
    unsafe {
        let slot = &*M::live_model_slot();
        slot.as_ref()
            .map_or(0, |em| c_int::from(em.is_loaded_dense()))
    }
}

/// Monomorphized `EngineModel::is_loaded_moe` trampoline for an MoE [`LiveEngineFamily`].
unsafe extern "C" fn run_engine_is_loaded_moe<M: LiveEngineFamily + MoeModel>() -> c_int {
    // SAFETY: Accessed exclusively on the engine thread.
    unsafe {
        let slot = &*M::live_model_slot();
        slot.as_ref()
            .map_or(0, |em| c_int::from(em.is_loaded_moe()))
    }
}

/// Constructs a sealed [`EngineLoadEntry`] executing [`EngineModel::load_dense`] for `M`.
pub const fn engine_load_dense<M: LiveEngineFamily>() -> EngineLoadEntry {
    EngineLoadEntry {
        kind: EngineLoadKind::Dense,
        run: run_engine_load_dense::<M>,
    }
}

/// Constructs a sealed [`EngineLoadEntry`] executing [`EngineModel::load_moe`] for `M`.
pub const fn engine_load_moe<M: LiveEngineFamily + MoeModel>() -> EngineLoadEntry {
    EngineLoadEntry {
        kind: EngineLoadKind::Moe,
        run: run_engine_load_moe::<M>,
    }
}

/// Constructs a sealed [`EngineIdleEntry`] executing [`EngineModel::run_dense_idle_work`] for `M`.
pub const fn engine_idle_dense<M: LiveEngineFamily>() -> EngineIdleEntry {
    EngineIdleEntry {
        kind: EngineLoadKind::Dense,
        run: run_engine_idle_dense::<M>,
    }
}

/// Constructs a sealed [`EngineIdleEntry`] executing [`EngineModel::run_idle_work`] for `M`.
pub const fn engine_idle_moe<M: LiveEngineFamily + MoeModel>() -> EngineIdleEntry {
    EngineIdleEntry {
        kind: EngineLoadKind::Moe,
        run: run_engine_idle_moe::<M>,
    }
}

/// Constructs a sealed [`EngineIsLoadedEntry`] executing [`EngineModel::is_loaded_dense`] for `M`.
pub const fn engine_is_loaded_dense<M: LiveEngineFamily>() -> EngineIsLoadedEntry {
    EngineIsLoadedEntry {
        kind: EngineLoadKind::Dense,
        run: run_engine_is_loaded_dense::<M>,
    }
}

/// Constructs a sealed [`EngineIsLoadedEntry`] executing [`EngineModel::is_loaded_moe`] for `M`.
pub const fn engine_is_loaded_moe<M: LiveEngineFamily + MoeModel>() -> EngineIsLoadedEntry {
    EngineIsLoadedEntry {
        kind: EngineLoadKind::Moe,
        run: run_engine_is_loaded_moe::<M>,
    }
}

/// Report the persistent row and snapshot requirements for this family's options.
type StateLayout = unsafe fn(&Options, &mut crate::saved::Layout);

/// The draft head has its own KV pages and rolling buffers in these families.
fn paged_draft_layout(options: &Options, layout: &mut crate::saved::Layout) {
    layout.mtp_rows = options.draft > 0;
    layout.draft_buffers = layout.mtp_rows;
}

/// Model family registration tying a [`ModelFamily`] implementation to its [`ModelOps`] table.
struct RegisteredFamily {
    /// Required for every family that can save rows.
    state_layout: Option<StateLayout>,
    /// First position beyond the initial sliding attention window.
    attention_window: Option<c_int>,
    /// Human-readable family name declared by [`ModelFamily::FAMILY`].
    family: &'static str,
    /// Accepted checkpoint `model_type` or `_class_name` values declared by [`ModelFamily::MODEL_TYPES`].
    model_types: &'static [&'static str],
    /// Static MoE routing geometry declared by [`MoeModel::ROUTED_GEOMETRY`], or `None` for dense models.
    routed_geometry: Option<RoutedGeometry>,
    /// Static runtime operations table for this family.
    ops: &'static ModelOps,
}

/// Validates family metadata shared by dense and MoE registrations in `const` evaluation.
const fn validate_family_metadata<M: ModelFamily>(
    ops: &ModelOps,
    state_layout: Option<StateLayout>,
) {
    assert!(
        state_layout.is_some() == ops.write_state_regions.is_some()
            && state_layout.is_some() == (ops.state_version > 0),
        "persistent families must register their row layout, writer and format version together"
    );
    assert!(
        ops.max_drafts == M::MAX_DRAFTS.get() as c_int,
        "draft ceiling disagrees with family metadata"
    );
    assert!(
        ops.propose_drafts.is_some() == (ops.max_drafts > 0),
        "draft ceiling and proposal entry must agree"
    );
    if ops.max_drafts > 0 {
        assert!(
            ops.drafts_per_pass.is_some()
                && ops.max_verify.is_some()
                && ops.verify.is_some()
                && ops.accept.is_some(),
            "a draft head requires verification and acceptance"
        );
    }
    assert!(
        !M::FAMILY.is_empty(),
        "ModelFamily::FAMILY must be non-empty"
    );
    assert!(
        !M::MODEL_TYPES.is_empty(),
        "ModelFamily::MODEL_TYPES must list at least one type"
    );
    let mut i = 0;
    while i < M::MODEL_TYPES.len() {
        assert!(
            !M::MODEL_TYPES[i].is_empty(),
            "ModelFamily::MODEL_TYPES entries must be non-empty"
        );
        i += 1;
    }
}

/// Registers a non-MoE family operations table, verifying [`LiveEngineFamily`]
/// and dense [`EngineLoadEntry`] / [`EngineIdleEntry`] wiring at compile time.
const fn register_family<M: LiveEngineFamily>(
    ops: &'static ModelOps,
    state_layout: Option<StateLayout>,
) -> RegisteredFamily {
    validate_family_metadata::<M>(ops, state_layout);
    assert!(
        matches!(ops.load, Some(entry) if matches!(entry.kind(), EngineLoadKind::Dense)),
        "non-MoE family ModelOps::load must be constructed via engine_load_dense"
    );
    assert!(
        matches!(ops.run_idle_work, Some(entry) if matches!(entry.kind(), EngineLoadKind::Dense)),
        "non-MoE family ModelOps::run_idle_work must be constructed via engine_idle_dense"
    );
    assert!(
        matches!(ops.is_loaded, Some(entry) if matches!(entry.kind(), EngineLoadKind::Dense)),
        "non-MoE family ModelOps::is_loaded must be constructed via engine_is_loaded_dense"
    );
    assert!(
        ops.routed_geometry.is_none(),
        "non-MoE family ModelOps must not set routed_geometry"
    );
    assert!(
        ops.read_routes.is_none(),
        "non-MoE family ModelOps must not set read_routes"
    );
    RegisteredFamily {
        state_layout,
        attention_window: M::ATTENTION_WINDOW,
        family: M::FAMILY,
        model_types: M::MODEL_TYPES,
        routed_geometry: None,
        ops,
    }
}

/// Registers an MoE family operations table, checking [`LiveEngineFamily`],
/// MoE [`EngineLoadEntry`] / [`EngineIdleEntry`] wiring, [`MoeModel::ROUTED_GEOMETRY`],
/// and `read_routes` presence at compile time.
const fn register_moe_family<M: LiveEngineFamily + MoeModel>(
    ops: &'static ModelOps,
    state_layout: Option<StateLayout>,
) -> RegisteredFamily {
    validate_family_metadata::<M>(ops, state_layout);
    assert!(
        matches!(ops.load, Some(entry) if matches!(entry.kind(), EngineLoadKind::Moe)),
        "MoE family ModelOps::load must be constructed via engine_load_moe"
    );
    assert!(
        matches!(ops.run_idle_work, Some(entry) if matches!(entry.kind(), EngineLoadKind::Moe)),
        "MoE family ModelOps::run_idle_work must be constructed via engine_idle_moe"
    );
    assert!(
        matches!(ops.is_loaded, Some(entry) if matches!(entry.kind(), EngineLoadKind::Moe)),
        "MoE family ModelOps::is_loaded must be constructed via engine_is_loaded_moe"
    );
    match ops.routed_geometry {
        Some(geom) => assert!(
            geom.equals(M::ROUTED_GEOMETRY),
            "MoE family ModelOps::routed_geometry must match MoeModel::ROUTED_GEOMETRY"
        ),
        None => panic!("MoE family ModelOps must set routed_geometry"),
    }
    assert!(
        ops.read_routes.is_some(),
        "MoE family ModelOps must provide read_routes"
    );
    RegisteredFamily {
        state_layout,
        attention_window: M::ATTENTION_WINDOW,
        family: M::FAMILY,
        model_types: M::MODEL_TYPES,
        routed_geometry: Some(M::ROUTED_GEOMETRY),
        ops,
    }
}

/// Returns whether two byte slices hold identical bytes in `const` evaluation.
const fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// All registered model families compiled into this engine.
static REGISTERED_FAMILIES: &[RegisteredFamily] = &[
    register_moe_family::<deepseek::DeepSeekModel>(
        &deepseek::deepseek_ops,
        Some(deepseek::saved_layout),
    ),
    register_family::<lfm3::Lfm3Model>(&lfm3::lfm3_ops, None),
    register_family::<minimax_h3::traits_impl::MinimaxH3ImageModel>(
        &minimax_h3::image_model::minimax_h3_image_ops,
        None,
    ),
    register_family::<minimax_h3::traits_impl::MinimaxH3VideoModel>(
        &minimax_h3::video_model::minimax_h3_video_ops,
        None,
    ),
    register_moe_family::<nemotron::NemotronModel>(
        &nemotron::nemotron_ops,
        Some(paged_draft_layout),
    ),
    register_moe_family::<qwen4::Qwen4Model>(&qwen4::qwen4_ops, Some(paged_draft_layout)),
];

const _: () = {
    let mut fi = 0;
    while fi < REGISTERED_FAMILIES.len() {
        let mut ti = 0;
        while ti < REGISTERED_FAMILIES[fi].model_types.len() {
            let mut fj = fi;
            while fj < REGISTERED_FAMILIES.len() {
                let mut tj = if fj == fi { ti + 1 } else { 0 };
                while tj < REGISTERED_FAMILIES[fj].model_types.len() {
                    assert!(
                        !bytes_eq(
                            REGISTERED_FAMILIES[fi].model_types[ti].as_bytes(),
                            REGISTERED_FAMILIES[fj].model_types[tj].as_bytes()
                        ),
                        "duplicate ModelFamily::MODEL_TYPES entry across registered families"
                    );
                    tj += 1;
                }
                fj += 1;
            }
            ti += 1;
        }
        fi += 1;
    }
};

/// Returns the family window used to group prefill comparisons, if any.
pub fn prefill_window(ops: &ModelOps) -> Option<c_int> {
    registered(ops).and_then(|entry| entry.attention_window)
}

/// Look up internal metadata without changing the model operations ABI.
fn registered(ops: &ModelOps) -> Option<&'static RegisteredFamily> {
    REGISTERED_FAMILIES
        .iter()
        .find(|entry| ptr::eq(entry.ops, ops))
}

/// Describe the registered layout before loading any tensors.
///
/// # Safety
/// The family options must belong to the supplied operations table.
pub(crate) unsafe fn saved_layout(ops: &ModelOps, options: &Options) -> crate::saved::Layout {
    let Some(entry) = registered(ops) else {
        return crate::saved::Layout::default();
    };
    let mut layout = crate::saved::Layout {
        family: entry.family.to_owned(),
        version: ops.state_version,
        fp8: ops.supports_fp8_kv && options.fp8_kv != 0,
        ..Default::default()
    };
    if let Some(describe) = entry.state_layout {
        // SAFETY: Registration pairs the callback with the active family.
        unsafe {
            describe(options, &mut layout);
        }
    }
    layout
}

/// Resolves the [`ModelOps`] table matching `dir/config.json` (`model_type`) or
/// `dir/model_index.json` (`_class_name`), terminating if unsupported.
///
/// # Safety
/// `dir` must point to a valid NUL-terminated directory path string.
pub unsafe fn model_find_family(dir: *const c_char) -> *const ModelOps {
    // SAFETY: Caller passes a valid NUL-terminated path.
    let dir_str = unsafe { CStr::from_ptr(dir) }.to_string_lossy();
    let config_path = PathBuf::from(dir_str.as_ref()).join("config.json");
    let index_path = PathBuf::from(dir_str.as_ref()).join("model_index.json");
    let (path, key) = if fs::metadata(&config_path).is_ok() {
        (config_path, "model_type")
    } else if fs::metadata(&index_path).is_ok() {
        (index_path, "_class_name")
    } else {
        (config_path, "model_type")
    };
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|_| die_msg(&format!("cannot open {}", path.display())));
    let root: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
    let Some(model_type) = root.get(key).and_then(serde_json::Value::as_str) else {
        die_msg(&format!("{}: no {key}", path.display()));
    };
    for entry in REGISTERED_FAMILIES {
        if entry.model_types.contains(&model_type) {
            // SAFETY: `entry.ops.family` is a static NUL-terminated family label.
            let ops_family = unsafe { CStr::from_ptr(entry.ops.family) }.to_bytes();
            if ops_family != entry.family.as_bytes()
                || entry.ops.routed_geometry != entry.routed_geometry
            {
                die_msg(&format!(
                    "{}: ModelOps metadata disagrees with ModelFamily",
                    entry.family
                ));
            }
            return ptr::from_ref(entry.ops);
        }
    }
    die_msg(&format!(
        "{}: {key} {model_type} is not one this engine runs",
        path.display()
    ));
}

/// Allocates a [`Model`] record and initializes its memory account and workspace slot.
///
/// # Safety
/// `memory`, `gpu`, and `dir` must remain valid for the lifetime of the returned [`Model`].
pub unsafe fn model_create(
    memory: *mut Memory,
    gpu: *mut Gpu,
    dir: *const c_char,
    limit: u64,
) -> *mut Model {
    // SAFETY: Allocates zeroed `Model` via `xmalloc` and initializes intrusive memory nodes.
    unsafe {
        let m = xmalloc(core::mem::size_of::<Model>()).cast::<Model>();
        ptr::write(
            m,
            Model {
                ops: model_find_family(dir),
                dir,
                gpu,
                memory: MemoryAccount::default(),
                work: MemorySlot::default(),
            },
        );
        memory_account_init(memory, &raw mut (*m).memory, dir, limit);
        memory_slot_init(
            &raw mut (*m).work,
            &raw mut (*m).memory,
            MemoryKind::Model,
            ptr::null_mut(),
            c"model workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        (*m).work.automatic = 1;
        m
    }
}

/// Loads `model` weights while honoring shutdown requests during the load.
///
/// # Safety
/// `model` and `options` must point to live initialized structs.
pub unsafe fn model_load(model: *mut Model, options: *const Options) -> c_int {
    // SAFETY: Caller supplies valid `model` and `options`.
    unsafe {
        weight_group_set_stop_on_quit(1);
        let load = (*(*model).ops)
            .load
            .unwrap_or_else(|| die_msg("model family missing load callback"));
        let loaded = load.call((*model).gpu, &raw mut (*model).work, (*model).dir, options);
        weight_group_set_stop_on_quit(0);
        if loaded != 0 {
            model_set_request_running(model, 1);
        }
        loaded
    }
}

/// Pins/unpins `model`'s dense weights, toggles running status, and clears minimum on idle.
///
/// # Safety
/// `model` must point to a live [`Model`].
pub unsafe fn model_set_request_running(model: *mut Model, active: c_int) {
    // SAFETY: Caller supplies a valid `model`.
    unsafe {
        let ops = &*(*model).ops;
        if let Some(slot_fn) = ops.dense_weight_slot {
            let slot = slot_fn();
            if !slot.is_null() {
                memory_pin(slot, active);
            }
        }
        if let Some(set_fn) = ops.set_request_running {
            set_fn(active);
        }
        if active == 0 {
            memory_set_minimum(&raw mut (*model).memory, 0, MemoryAdmission::Required);
        }
    }
}

/// Creates, loads, and activates a [`Model`], returning null if loading fails.
///
/// # Safety
/// `memory`, `gpu`, `dir`, and `options` must point to valid live inputs.
pub unsafe fn model_open(
    memory: *mut Memory,
    gpu: *mut Gpu,
    dir: *const c_char,
    options: *const Options,
) -> *mut Model {
    // SAFETY: Delegates to `model_create`, `model_load`, and `model_set_request_running`.
    unsafe {
        let m = model_create(memory, gpu, dir, 0);
        if model_load(m, options) == 0 {
            return ptr::null_mut();
        }
        model_set_request_running(m, 1);
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytes::RouteRowMut;
    use crate::memory::{memory_free, memory_new};
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
    use std::ffi::CString;
    use std::process::Command;

    /// Count of stand-in loader invocations recorded during test execution.
    static STUB_LOADS: AtomicI32 = AtomicI32::new(0);
    /// Raw directory pointer address passed to `load_stub`.
    static STUB_LOADED_DIR: AtomicUsize = AtomicUsize::new(0);

    /// Stand-in model loader verifying dispatch and directory forwarding.
    unsafe extern "C" fn load_stub(
        _gpu: *mut Gpu,
        _work: *mut MemorySlot,
        dir: *const c_char,
        _options: *const Options,
    ) -> c_int {
        STUB_LOADS.fetch_add(1, Ordering::Relaxed);
        STUB_LOADED_DIR.store(dir as usize, Ordering::Relaxed);
        1
    }

    #[test]
    fn model_find_family_selects_deepseek_and_runs_loader() {
        let dir = std::env::temp_dir().join(format!("eremite-model-open-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        fs::write(
            dir.join("config.json"),
            r#"{"model_type": "deepseek_v41", "eos_token_id": 1}"#,
        )
        .expect("write config");
        let c_dir = CString::new(dir.to_string_lossy().as_bytes()).expect("cstr dir");
        // SAFETY: `c_dir` points to a valid NUL-terminated temp directory path.
        let found = unsafe { model_find_family(c_dir.as_ptr()) };
        assert_eq!(found, ptr::from_ref(&deepseek::deepseek_ops));

        static STUB_RUNNING: AtomicI32 = AtomicI32::new(-1);
        unsafe extern "C" fn running_stub(active: c_int) {
            STUB_RUNNING.store(active, Ordering::Relaxed);
        }

        let stub_types: [*const c_char; 2] = [c"deepseek_v41".as_ptr(), ptr::null()];
        let stub_ops = ModelOps {
            family: c"DeepSeek".as_ptr(),
            model_types: stub_types.as_ptr(),
            load: Some(EngineLoadEntry::test_stub(load_stub)),
            set_request_running: Some(running_stub),
            ..ModelOps::empty()
        };
        STUB_LOADS.store(0, Ordering::Relaxed);
        STUB_LOADED_DIR.store(0, Ordering::Relaxed);
        STUB_RUNNING.store(-1, Ordering::Relaxed);
        // SAFETY: Allocates a fresh `Memory` and `Model` record pointing to `stub_ops`.
        unsafe {
            let mem = memory_new();
            let model = model_create(mem, ptr::null_mut(), c_dir.as_ptr(), 0);
            assert_eq!((*model).ops, ptr::from_ref(&deepseek::deepseek_ops));
            assert_eq!((*model).dir, c_dir.as_ptr());
            (*model).ops = &raw const stub_ops;
            let opts: Options = core::mem::zeroed();
            assert_eq!(model_load(model, &raw const opts), 1);
            assert_eq!(STUB_LOADS.load(Ordering::Relaxed), 1);
            assert_eq!(STUB_RUNNING.load(Ordering::Relaxed), 1);
            assert_eq!(
                STUB_LOADED_DIR.load(Ordering::Relaxed),
                c_dir.as_ptr() as usize
            );
            model_set_request_running(model, 0);
            assert_eq!(STUB_RUNNING.load(Ordering::Relaxed), 0);
            libc::free(model.cast::<c_void>());
            memory_free(mem);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_find_family_exits_on_unknown_model_type() {
        const CHILD_ENV: &str = "EREMITE_MODEL_OPEN_UNKNOWN_CHILD";
        if let Ok(path) = std::env::var(CHILD_ENV) {
            let c_dir = CString::new(path).expect("cstr dir");
            // SAFETY: Child test process deliberately triggers `die_msg` exit.
            unsafe {
                let _ = model_find_family(c_dir.as_ptr());
            }
            return;
        }
        let dir =
            std::env::temp_dir().join(format!("eremite-model-unknown-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        fs::write(
            dir.join("config.json"),
            r#"{"model_type": "llama", "eos_token_id": 1}"#,
        )
        .expect("write config");
        let exe = std::env::current_exe().expect("current_exe");
        let status = Command::new(exe)
            .args([
                "--exact",
                "model::tests::model_find_family_exits_on_unknown_model_type",
                "--nocapture",
            ])
            .env(CHILD_ENV, dir.as_os_str())
            .output()
            .expect("spawn child");
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(status.status.code(), Some(1));
    }

    #[test]
    fn registered_families_match_model_family_metadata() {
        for entry in REGISTERED_FAMILIES {
            assert!(!entry.ops.family.is_null());
            assert!(!entry.ops.model_types.is_null());
            assert!(entry.ops.load.is_some());
            assert!(entry.ops.dense_weight_slot.is_some());
            assert_eq!(entry.ops.max_drafts > 0, entry.ops.propose_drafts.is_some());
            // SAFETY: Static NUL-terminated family label and null-terminated type list.
            unsafe {
                let family = CStr::from_ptr(entry.ops.family)
                    .to_str()
                    .expect("utf8 family");
                assert_eq!(family, entry.family);
                let mut ops_types = Vec::new();
                let mut cursor = entry.ops.model_types;
                while !(*cursor).is_null() {
                    ops_types.push(CStr::from_ptr(*cursor).to_str().expect("utf8 model_type"));
                    cursor = cursor.add(1);
                }
                assert_eq!(ops_types.as_slice(), entry.model_types);
            }
        }
    }

    #[test]
    fn registered_moe_families_report_consistent_routed_slots() {
        for entry in REGISTERED_FAMILIES {
            let mut c = abi::ModelCounters::default();
            if let Some(read_counters) = entry.ops.read_counters {
                // SAFETY: Every registered family's `read_counters` is safe before load.
                unsafe { read_counters(&raw mut c) };
            }
            if let Some(geom) = entry.routed_geometry {
                assert_eq!(entry.ops.routed_geometry, Some(geom));
                let read_routes = entry
                    .ops
                    .read_routes
                    .expect("MoE family must expose read_routes");
                assert_eq!(
                    c.routed_layers,
                    geom.routed_layers().get() as c_int,
                    "{}: routed_layers mismatch",
                    entry.family
                );
                assert_eq!(
                    c.experts_per_layer,
                    geom.experts_per_layer().get() as c_int,
                    "{}: experts_per_layer mismatch",
                    entry.family
                );
                assert_eq!(
                    c.experts_per_row,
                    geom.slots_per_row().get() as c_int,
                    "{}: experts_per_row mismatch",
                    entry.family
                );
                let mut ids = vec![0u16; geom.slots_per_row().get()];
                let mut sources = vec![0u8; geom.slots_per_row().get()];
                let row = RouteRowMut::new(geom, &mut ids, &mut sources).expect("exact slices");
                assert!(
                    !read_routes(0, row),
                    "{}: read_routes must return false before any decode step",
                    entry.family
                );
            } else {
                assert!(entry.ops.routed_geometry.is_none());
                assert!(entry.ops.read_routes.is_none());
                assert_eq!(c.routed_layers, 0);
                assert_eq!(c.experts_per_row, 0);
            }
        }
    }

    #[test]
    fn sealed_engine_load_and_idle_entries_match_family_kind() {
        for entry in REGISTERED_FAMILIES {
            let expected = if entry.routed_geometry.is_some() {
                EngineLoadKind::Moe
            } else {
                EngineLoadKind::Dense
            };
            let load = entry.ops.load.expect("registered family must set load");
            let idle = entry
                .ops
                .run_idle_work
                .expect("registered family must set run_idle_work");
            assert_eq!(
                load.kind(),
                expected,
                "{}: load kind mismatch",
                entry.family
            );
            assert_eq!(
                idle.kind(),
                expected,
                "{}: idle kind mismatch",
                entry.family
            );
            // SAFETY: Safe no-op returning `0` on every unopened family singleton.
            assert_eq!(
                unsafe { idle.call() },
                0,
                "{}: unopened idle must return 0",
                entry.family
            );
        }
    }

    /// Verifies every registered family wires a sealed `is_loaded` entry rather than falling back.
    #[test]
    fn every_registered_family_exposes_is_loaded_entry() {
        for entry in REGISTERED_FAMILIES {
            let expected = if entry.routed_geometry.is_some() {
                EngineLoadKind::Moe
            } else {
                EngineLoadKind::Dense
            };
            let is_loaded = entry
                .ops
                .is_loaded
                .expect("registered family must set ModelOps::is_loaded");
            assert_eq!(
                is_loaded.kind(),
                expected,
                "{}: is_loaded kind mismatch",
                entry.family
            );
            // SAFETY: Safe read returning `0` on every unopened family singleton.
            assert_eq!(
                unsafe { is_loaded.call() },
                0,
                "{}: unopened is_loaded must return 0",
                entry.family
            );
        }
    }
}
