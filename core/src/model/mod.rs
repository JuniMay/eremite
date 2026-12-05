//! Model family registry, checkpoint type lookup, and shared ABI structures.

use core::ffi::{CStr, c_char, c_int};
use core::ptr;
use std::fs;
use std::path::PathBuf;

use crate::base::{die_msg, xmalloc};
use crate::engine::weights::weight_group_set_stop_on_quit;
use crate::gpu::Gpu;
use crate::memory::{
    Memory, MemoryAccount, MemoryAdmission, MemoryKind, MemorySlot, memory_account_init,
    memory_pin, memory_set_minimum, memory_slot_init,
};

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

pub use abi::{Model, ModelOps, Options};

/// Returns all registered model family operation tables.
fn registered_families() -> [&'static ModelOps; 6] {
    [
        &deepseek::deepseek_ops,
        &inkling2::inkling2_ops,
        &lfm3::lfm3_ops,
        &minimax_h3::image_model::minimax_h3_image_ops,
        &minimax_h3::video_model::minimax_h3_video_ops,
        &nemotron::nemotron_ops,
    ]
}

/// Resolves the [`ModelOps`] table matching `dir/config.json` (`model_type`) or
/// `dir/model_index.json` (`_class_name`), terminating if unsupported.
///
/// # Safety
/// `dir` must point to a valid NUL-terminated directory path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn model_find_family(dir: *const c_char) -> *const ModelOps {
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
    for ops in registered_families() {
        let mut cursor = ops.model_types;
        // SAFETY: `ops.model_types` is a null-terminated list of static NUL-terminated strings.
        unsafe {
            while !cursor.is_null() && !(*cursor).is_null() {
                if CStr::from_ptr(*cursor).to_bytes() == model_type.as_bytes() {
                    return ptr::from_ref(ops);
                }
                cursor = cursor.add(1);
            }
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn model_create(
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn model_load(model: *mut Model, options: *const Options) -> c_int {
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn model_set_request_running(model: *mut Model, active: c_int) {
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn model_open(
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
}
