//! Shared helpers for checkpoint-backed integration tests.
//!
//! Ports the C test headers `tests/check.h`, `tests/bmp.h`, and
//! `tests/model/load.h`, plus environment lookup, temporary path generation,
//! subprocess re-execution, and macOS speech synthesis helpers.
#![allow(dead_code)]

use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Mutex, MutexGuard};

use eremite_core::engine::expert_store::{MemorySettings, expert_store_set_memory};
use eremite_core::gpu::{Gpu, gpu_new, gpu_return_freed_memory};
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{
    Memory, MemoryAccount, MemoryKind, MemorySlot, memory_account_init, memory_new,
    memory_set_eviction_callback, memory_slot_init,
};
use eremite_core::model::abi::Options;
use eremite_core::model::deepseek::deepseek_load;

/// BMP file header length in bytes.
const BMP_FILE_HEADER_BYTES: usize = 14;
/// BMP BITMAPINFOHEADER length in bytes.
const BMP_INFO_HEADER_BYTES: usize = 40;
/// Bits per pixel written by [`make_test_bmp`].
const BMP_BITS_PER_PIXEL: u16 = 24;
/// Color planes written in the BMP header.
const BMP_COLOR_PLANES: u16 = 1;
/// Horizontal and vertical print resolution (2835 pixels per meter, ~72 DPI).
const BMP_PIXELS_PER_METER: u32 = 2835;
/// Row alignment stride for 24-bit BMP scanlines in bytes.
const BMP_ROW_ALIGN: usize = 4;
/// Stack size in bytes used by engine checkpoint test threads (16 MiB).
pub const ENGINE_STACK_BYTES: usize = 16 << 20;
/// Bit shift promoting a BF16 word to the upper 16 bits of an FP32 word.
const BF16_SHIFT: u32 = 16;

/// Monotonic counter keeping temporary paths unique within one test process.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Serializes model tests when multiple ignored tests share one process.
static MODEL_LOCK: Mutex<()> = Mutex::new(());

/// Per-test check accumulator replacing `tests/check.h`.
#[derive(Default)]
pub struct Checker {
    /// Count of recorded failing checks.
    failures: usize,
}

impl Checker {
    /// Creates an empty check accumulator.
    pub const fn new() -> Self {
        Self { failures: 0 }
    }

    /// Prints `ok: <what>` or `FAIL: <what>` and records failures.
    pub fn check(&mut self, ok: bool, what: &str) {
        println!("{}: {what}", if ok { "ok" } else { "FAIL" });
        if !ok {
            self.failures += 1;
        }
    }

    /// Returns the number of failing checks recorded so far.
    pub const fn failure_count(&self) -> usize {
        self.failures
    }

    /// Panics when one or more checks failed.
    pub fn finish(&self) {
        assert_eq!(self.failures, 0, "{} check(s) failed", self.failures);
    }
}

/// Waits until no other test in this process holds the model lock.
pub fn one_model() -> MutexGuard<'static, ()> {
    MODEL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Runs `f` on a fresh thread with [`ENGINE_STACK_BYTES`] stack capacity.
pub fn run_on_engine_stack<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .stack_size(ENGINE_STACK_BYTES)
        .spawn(f)
        .expect("spawn engine test thread");
    if let Err(payload) = handle.join() {
        std::panic::resume_unwind(payload);
    }
}

/// Returns the non-empty value of environment variable `name`, if set.
pub fn opt_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Returns the first non-empty environment variable value among `names`.
pub fn opt_env_any(names: &[&str]) -> Option<String> {
    names.iter().copied().find_map(opt_env)
}

/// Returns the non-empty value of `name`, or prints a skip line and returns `None`.
pub fn require_env(name: &str) -> Option<String> {
    if let Some(value) = opt_env(name) {
        return Some(value);
    }
    eprintln!("skip: set {name}");
    None
}

/// Returns the first non-empty value among `names`, or prints a skip line and returns `None`.
pub fn require_env_any(names: &[&str]) -> Option<String> {
    if let Some(value) = opt_env_any(names) {
        return Some(value);
    }
    eprintln!("skip: set {}", names.join(" or "));
    None
}

/// Parses an optional environment variable as `f64`, returning `default` when unset or invalid.
pub fn opt_env_f64(name: &str, default: f64) -> f64 {
    opt_env(name)
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(default)
}

/// Parses an optional environment variable as `i32`, returning `default` when unset or invalid.
pub fn opt_env_i32(name: &str, default: i32) -> i32 {
    opt_env(name)
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(default)
}

/// Parses an optional environment variable as `u64`, returning `default` when unset or invalid.
pub fn opt_env_u64(name: &str, default: u64) -> u64 {
    opt_env(name)
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default)
}

/// Converts a Rust string into an owned NUL-terminated [`CString`].
pub fn to_cstring(text: &str) -> CString {
    CString::new(text).expect("string contains interior NUL byte")
}

/// Converts a nullable NUL-terminated C string pointer to an owned UTF-8 string.
///
/// # Safety
/// `ptr` must be null or point to a valid NUL-terminated C string.
pub unsafe fn cstr_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: Caller guarantees `ptr` is NUL-terminated.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Reads a NUL-terminated UTF-8 string from a fixed `c_char` buffer.
pub fn buf_cstr_lossy(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&ch| ch != 0)
        .map(|&ch| ch as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Returns `true` when `needle` appears inside `haystack`, ignoring ASCII case.
pub fn contains_ci(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    h.windows(n.len())
        .any(|window| window.eq_ignore_ascii_case(n))
}

/// Converts a raw BF16 bit pattern into its exact FP32 value.
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << BF16_SHIFT)
}

/// Returns the index of the maximum finite element in `logits`.
pub fn argmax_token(logits: &[f32]) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as i32
}

/// Returns a zero-initialized [`Options`] struct.
pub fn zeroed_options() -> Options {
    // SAFETY: All-zero representation is valid for every C-ABI `Options` field and union arm.
    unsafe { core::mem::zeroed() }
}

/// Returns the repository root folder above `core/`.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repository root above core/")
        .to_path_buf()
}

/// Resolves the `eremite` CLI binary from `EREMITE_CLI`, Cargo's compiled test binary path,
/// `build/cargo/release/eremite`, or `build/eremite`.
pub fn cli_binary() -> PathBuf {
    if let Some(path) = opt_env("EREMITE_CLI") {
        return PathBuf::from(path);
    }
    if let Some(path) = option_env!("CARGO_BIN_EXE_eremite") {
        let candidate = PathBuf::from(path);
        if candidate.is_file() {
            return candidate;
        }
    }
    let cargo_bin = repo_root().join("build/cargo/release/eremite");
    if cargo_bin.is_file() {
        return cargo_bin;
    }
    repo_root().join("build/eremite")
}

/// Creates and returns a unique temporary directory under `std::env::temp_dir()`.
pub fn unique_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("create temporary directory");
    path
}

/// Returns a unique temporary file path under `std::env::temp_dir()` without creating it.
pub fn unique_temp_file(prefix: &str, ext: &str) -> PathBuf {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}-{}-{seq}.{ext}", std::process::id()))
}

/// Environment variable naming the checkpoint test already isolated in a child process.
const ISOLATED_CHILD_ENV: &str = "EREMITE_MODEL_TEST_ISOLATED";

/// Re-executes the current integration test binary on one exact ignored test with extra env pairs.
pub fn spawn_test_subcase(test_name: &str, envs: &[(&str, &str)]) -> Output {
    let exe = std::env::current_exe().expect("locate current test executable");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test_name, "--ignored", "--nocapture"]);
    for &(key, value) in envs {
        cmd.env(key, value);
    }
    cmd.output().expect("spawn isolated test subprocess")
}

/// Re-executes `test_name` inside a dedicated child process when running in the parent harness.
///
/// Returns `true` after the child finishes so the parent exits early, and `false` inside the
/// child process so the test executes once with fresh process-global engine state.
pub fn run_isolated_if_parent(test_name: &str) -> bool {
    if opt_env(ISOLATED_CHILD_ENV).as_deref() == Some(test_name) {
        return false;
    }
    let _guard = one_model();
    let output = spawn_test_subcase(test_name, &[(ISOLATED_CHILD_ENV, test_name)]);
    if !output.stdout.is_empty() {
        print!("{}", String::from_utf8_lossy(&output.stdout));
    }
    if !output.stderr.is_empty() {
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
    }
    assert!(
        output.status.success(),
        "isolated checkpoint test {test_name} failed with status {:?}",
        output.status
    );
    true
}

/// Synthesizes 16 kHz 16-bit mono WAV audio using macOS `/usr/bin/say`.
pub fn synthesize_wav_with_say(phrase: &str) -> Option<Vec<u8>> {
    let path = unique_temp_file("eremite-say", "wav");
    let status = Command::new("/usr/bin/say")
        .arg("-o")
        .arg(&path)
        .args(["--file-format=WAVE", "--data-format=LEI16@16000", phrase])
        .status()
        .ok()?;
    if !status.success() {
        let _ = fs::remove_file(&path);
        return None;
    }
    let bytes = fs::read(&path).ok();
    let _ = fs::remove_file(&path);
    bytes
}

/// Builds a 24-bit deterministic test-pattern BMP matching `tests/bmp.h`.
///
/// Red rises left to right, green rises top to bottom, and blue carries a sharp-edged texture.
pub fn make_test_bmp(width: usize, height: usize) -> Vec<u8> {
    assert!(width > 1 && height > 1, "BMP dimensions must exceed 1x1");
    let row = (width * 3).div_ceil(BMP_ROW_ALIGN) * BMP_ROW_ALIGN;
    let data = row * height;
    let start = BMP_FILE_HEADER_BYTES + BMP_INFO_HEADER_BYTES;
    let total = start + data;
    let mut out = vec![0u8; total];
    out[0] = b'B';
    out[1] = b'M';
    out[2..6].copy_from_slice(&(total as u32).to_le_bytes());
    out[10..14].copy_from_slice(&(start as u32).to_le_bytes());
    let head = &mut out[BMP_FILE_HEADER_BYTES..start];
    head[0..4].copy_from_slice(&(BMP_INFO_HEADER_BYTES as u32).to_le_bytes());
    head[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    head[8..12].copy_from_slice(&(height as u32).to_le_bytes());
    head[12..14].copy_from_slice(&BMP_COLOR_PLANES.to_le_bytes());
    head[14..16].copy_from_slice(&BMP_BITS_PER_PIXEL.to_le_bytes());
    head[20..24].copy_from_slice(&(data as u32).to_le_bytes());
    head[24..28].copy_from_slice(&BMP_PIXELS_PER_METER.to_le_bytes());
    head[28..32].copy_from_slice(&BMP_PIXELS_PER_METER.to_le_bytes());
    for y in 0..height {
        let line_start = start + (height - 1 - y) * row;
        let line = &mut out[line_start..line_start + row];
        for x in 0..width {
            let blue = ((x / 7) * 37 + (y / 5) * 91 + (x * y) % 13 * 11) as u8;
            let green = (y * 255 / (height - 1)) as u8;
            let red = (x * 255 / (width - 1)) as u8;
            line[3 * x] = blue;
            line[3 * x + 1] = green;
            line[3 * x + 2] = red;
        }
    }
    out
}

/// Eviction callback returning freed GPU buffer memory to the operating system.
///
/// # Safety
/// `gpu` must point to a live [`Gpu`] handle.
pub unsafe extern "C" fn after_evictions(gpu: *mut c_void) {
    // SAFETY: Caller registered a live `Gpu` pointer with `memory_set_eviction_callback`.
    unsafe { gpu_return_freed_memory(gpu.cast::<Gpu>()) };
}

/// Compiles the embedded Metal kernel library and installs [`after_evictions`] on `memory`.
///
/// # Safety
/// `memory` must point to a live [`Memory`] controller.
pub unsafe fn open_gpu(memory: *mut Memory) -> *mut Gpu {
    // SAFETY: `kernel_library_source` returns static UTF-8 Metal source bytes and length.
    unsafe {
        let mut length: usize = 0;
        let source = kernel_library_source(&raw mut length);
        let gpu = gpu_new(source, length);
        memory_set_eviction_callback(memory, Some(after_evictions), gpu.cast::<c_void>());
        gpu
    }
}

/// Loads the DeepSeek model from `dir` with `model_gib` and `reserve_gib`, mirroring `load.h`.
///
/// # Safety
/// `dir` must point to a valid NUL-terminated path outliving the loaded model, and `options` must
/// point to an initialized [`Options`] struct.
pub unsafe fn load_deepseek(
    dir: *const c_char,
    options: *const Options,
    model_gib: f64,
    reserve_gib: f64,
) -> c_int {
    let settings = MemorySettings {
        model_gib,
        reserve_gib,
        ..MemorySettings::default()
    };
    let account = Box::into_raw(Box::new(MemoryAccount::default()));
    let work = Box::into_raw(Box::new(MemorySlot::default()));
    // SAFETY: `account` and `work` live at stable heap addresses for the test process lifetime.
    unsafe {
        let memory = memory_new();
        expert_store_set_memory(memory, settings);
        let gpu = open_gpu(memory);
        memory_account_init(memory, account, dir, u64::MAX);
        memory_slot_init(
            work,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"model workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        (*work).automatic = 1;
        deepseek_load(gpu, work, dir, options)
    }
}
