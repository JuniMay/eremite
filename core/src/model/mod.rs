//! Model family registry, checkpoint type lookup, and shared ABI structures.

use core::ffi::{CStr, c_char, c_int};
use core::ptr;
use std::fs;
use std::path::PathBuf;

use crate::base::{die_msg, xmalloc};
use crate::bytes::RoutedGeometry;
use crate::engine::weights::weight_group_set_stop_on_quit;
use crate::gpu::Gpu;
use crate::memory::{
    Memory, MemoryAccount, MemoryAdmission, MemoryKind, MemorySlot, memory_account_init,
    memory_pin, memory_set_minimum, memory_slot_init,
};
use crate::traits::{ModelFamily, MoeModel};

/// Canonical `#[repr(C)]` model options, counters, media requests, and `ModelOps`.
pub mod abi;
/// DeepSeek V4.1 Flash sparse-attention MoE family, vision encoder, and Engram tables.
pub mod deepseek;
/// Inkling-2-Mini looped MoE model family, MTP draft head, and vision encoder.
pub mod inkling2;
/// LFM3 (`d1`) decision model family and image preprocessing.
pub mod lfm3;
/// MiniMax-H3 image and video diffusion model family.
pub mod minimax_h3;
/// Nemotron-H hybrid Mamba/attention/MoE family, audio encoder, and CTC aligner.
pub mod nemotron;
/// Qwen4-35B-A3B hybrid Gated DeltaNet, sparse QSA attention, PLE, and FP8 MoE family.
pub mod qwen4;

pub use abi::{Model, ModelOps, Options};

/// Number of compiled-in model families in [`REGISTERED_FAMILIES`].
const REGISTERED_FAMILY_COUNT: usize = 7;

/// Model family registration tying a [`ModelFamily`] implementation to its [`ModelOps`] table.
struct RegisteredFamily {
    /// Human-readable family name declared by [`ModelFamily::FAMILY`].
    family: &'static str,
    /// Accepted checkpoint `model_type` or `_class_name` values declared by [`ModelFamily::MODEL_TYPES`].
    model_types: &'static [&'static str],
    /// Maximum draft proposals per pass declared by [`ModelFamily::MAX_DRAFTS`].
    max_drafts: c_int,
    /// Static MoE routing geometry declared by [`MoeModel::ROUTED_GEOMETRY`], or `None` for dense models.
    routed_geometry: Option<RoutedGeometry>,
    /// Static runtime operations table for this family.
    ops: &'static ModelOps,
}

/// Validates family metadata shared by dense and MoE registrations in `const` evaluation.
const fn validate_family_metadata<M: ModelFamily>() {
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

/// Registers a non-MoE family operations table, requiring `M` to implement [`ModelFamily`].
const fn register_family<M: ModelFamily>(ops: &'static ModelOps) -> RegisteredFamily {
    validate_family_metadata::<M>();
    assert!(
        ops.routed_geometry.is_none(),
        "non-MoE family ModelOps must not set routed_geometry"
    );
    assert!(
        ops.read_routes.is_none(),
        "non-MoE family ModelOps must not set read_routes"
    );
    RegisteredFamily {
        family: M::FAMILY,
        model_types: M::MODEL_TYPES,
        max_drafts: M::MAX_DRAFTS.get() as c_int,
        routed_geometry: None,
        ops,
    }
}

/// Registers an MoE family operations table, checking [`MoeModel::ROUTED_GEOMETRY`]
/// and `read_routes` presence at compile time.
const fn register_moe_family<M: MoeModel>(ops: &'static ModelOps) -> RegisteredFamily {
    validate_family_metadata::<M>();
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
        family: M::FAMILY,
        model_types: M::MODEL_TYPES,
        max_drafts: M::MAX_DRAFTS.get() as c_int,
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
static REGISTERED_FAMILIES: [RegisteredFamily; REGISTERED_FAMILY_COUNT] = [
    register_moe_family::<deepseek::DeepSeekModel>(&deepseek::deepseek_ops),
    register_moe_family::<inkling2::Inkling2Model>(&inkling2::inkling2_ops),
    register_family::<lfm3::Lfm3Model>(&lfm3::lfm3_ops),
    register_family::<minimax_h3::traits_impl::MinimaxH3ImageModel>(
        &minimax_h3::image_model::minimax_h3_image_ops,
    ),
    register_family::<minimax_h3::traits_impl::MinimaxH3VideoModel>(
        &minimax_h3::video_model::minimax_h3_video_ops,
    ),
    register_moe_family::<nemotron::NemotronModel>(&nemotron::nemotron_ops),
    register_moe_family::<qwen4::Qwen4Model>(&qwen4::qwen4_ops),
];

const _: () = {
    let all_types: [&'static [&'static str]; REGISTERED_FAMILY_COUNT] = [
        deepseek::DeepSeekModel::MODEL_TYPES,
        inkling2::Inkling2Model::MODEL_TYPES,
        lfm3::Lfm3Model::MODEL_TYPES,
        minimax_h3::traits_impl::MinimaxH3ImageModel::MODEL_TYPES,
        minimax_h3::traits_impl::MinimaxH3VideoModel::MODEL_TYPES,
        nemotron::NemotronModel::MODEL_TYPES,
        qwen4::Qwen4Model::MODEL_TYPES,
    ];
    let mut fi = 0;
    while fi < all_types.len() {
        let mut ti = 0;
        while ti < all_types[fi].len() {
            let mut fj = fi;
            while fj < all_types.len() {
                let mut tj = if fj == fi { ti + 1 } else { 0 };
                while tj < all_types[fj].len() {
                    assert!(
                        !bytes_eq(all_types[fi][ti].as_bytes(), all_types[fj][tj].as_bytes()),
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

/// Returns all registered model families bound to their [`ModelFamily`] metadata.
fn registered_families() -> &'static [RegisteredFamily; REGISTERED_FAMILY_COUNT] {
    &REGISTERED_FAMILIES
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
    for entry in registered_families() {
        if entry.model_types.contains(&model_type) {
            // SAFETY: `entry.ops.family` is a static NUL-terminated family label.
            let ops_family = unsafe { CStr::from_ptr(entry.ops.family) }.to_bytes();
            if ops_family != entry.family.as_bytes()
                || entry.ops.max_drafts != entry.max_drafts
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
        let loaded = load((*model).gpu, &raw mut (*model).work, (*model).dir, options);
        weight_group_set_stop_on_quit(0);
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

        let stub_types: [*const c_char; 2] = [c"deepseek_v41".as_ptr(), ptr::null()];
        let stub_ops = ModelOps {
            family: c"DeepSeek".as_ptr(),
            model_types: stub_types.as_ptr(),
            load: Some(load_stub),
            ..// SAFETY: All-zero `ModelOps` initializes every optional callback to `None`.
            unsafe { core::mem::zeroed() }
        };
        STUB_LOADS.store(0, Ordering::Relaxed);
        STUB_LOADED_DIR.store(0, Ordering::Relaxed);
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
            assert_eq!(
                STUB_LOADED_DIR.load(Ordering::Relaxed),
                c_dir.as_ptr() as usize
            );
            model_set_request_running(model, 1);
            model_set_request_running(model, 0);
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
        for entry in registered_families() {
            assert!(!entry.ops.family.is_null());
            assert!(!entry.ops.model_types.is_null());
            assert!(entry.ops.load.is_some());
            assert!(entry.ops.dense_weight_slot.is_some());
            assert_eq!(entry.ops.max_drafts, entry.max_drafts);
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
        for entry in registered_families() {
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
}
