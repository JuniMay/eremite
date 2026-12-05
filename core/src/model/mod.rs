//! Model family registry, checkpoint type lookup, and shared ABI structures.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr;
use std::fs;
use std::path::PathBuf;

use crate::base::die_msg;
use crate::engine::weights::weight_group_set_stop_on_quit;
use crate::gpu::Gpu;
use crate::memory::{
    Memory, MemoryAccount, MemoryAdmission, MemoryKind, MemorySlot, memory_account_init,
    memory_pin, memory_set_minimum, memory_slot_init,
};

/// Canonical `#[repr(C)]` model options, counters, media requests, and `ModelOps`.
pub mod abi;
/// Inkling-2-Mini looped MoE model family, MTP draft head, and vision encoder.
pub mod inkling2;
/// LFM3 (`d1`) decision model family and image preprocessing.
pub mod lfm3;
/// MiniMax-H3 image and video diffusion model family.
pub mod minimax_h3;
/// Nemotron-H hybrid Mamba/attention/MoE family, audio encoder, and CTC aligner.
pub mod nemotron;

pub use abi::{Model, ModelOps, Options};

unsafe extern "C" {
    fn xmalloc(n: usize) -> *mut c_void;
    static deepseek_ops: ModelOps;
    static minimax_h3_image_ops: ModelOps;
    static minimax_h3_video_ops: ModelOps;
}

/// Returns all registered model family operation tables.
fn registered_families() -> [&'static ModelOps; 6] {
    // SAFETY: Each symbol is an immutable static `ModelOps` table exported by its family.
    unsafe {
        [
            &deepseek_ops,
            &inkling2::inkling2_ops,
            &lfm3::lfm3_ops,
            &minimax_h3_image_ops,
            &minimax_h3_video_ops,
            &nemotron::nemotron_ops,
        ]
    }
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
