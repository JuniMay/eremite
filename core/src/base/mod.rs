//! Core base utilities: monotonic clock, file reading, JSON parsing (via
//! `serde_json`), signal-safe shutdown flags, and log/fatal adapters.

use core::ffi::{CStr, VaList, c_char, c_double, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicI32, Ordering};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Maximum line buffer capacity passed to [`log_hook`], matching `log.c`.
const LOG_LINE_CAP: usize = 1024;

/// Microseconds per millisecond for log timestamp formatting.
const USECS_PER_MSEC: i32 = 1000;

/// Growth factor applied when resizing a [`Str`] buffer.
const STR_GROWTH_FACTOR: usize = 2;

/// Maximum accumulated shutdown requests recorded by [`shutdown_request`].
const MAX_SHUTDOWN_REQUESTS: i32 = 1000;

/// Nanoseconds per second for monotonic timestamp conversion.
const NANOS_PER_SECOND: f64 = 1e-9;

/// Cumulative shutdown requests received from signals or callers.
static STOP_REQUESTED: AtomicI32 = AtomicI32::new(0);

/// Write end of the non-blocking signal notification pipe (`-1` when unset).
static REQUEST_WRITE_FD: AtomicI32 = AtomicI32::new(-1);

/// Registered callback invoked on the background hook thread for each request.
static SHUTDOWN_HOOK: OnceLock<extern "C" fn()> = OnceLock::new();

/// Optional hook executed before [`die`] prints its error line and exits.
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static mut die_hook: Option<unsafe extern "C" fn()> = None;

/// Optional hook receiving each formatted log line instead of `stderr`.
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static mut log_hook: Option<unsafe extern "C" fn(*const c_char)> = None;

/// Serializes timestamped log lines across threads.
static LOG_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" {
    /// Formats a NUL-terminated string into `s` up to `n` bytes using a C variable argument list.
    fn vsnprintf(s: *mut c_char, n: usize, fmt: *const c_char, ap: VaList<'_>) -> c_int;
}

/// Formats a C printf string and variadic argument list into a byte vector without trailing NUL.
///
/// # Safety
/// `fmt` must be a valid NUL-terminated printf format string matching `ap`.
unsafe fn format_va(fmt: *const c_char, ap: VaList<'_>) -> Vec<u8> {
    // SAFETY: Clones `ap` to measure length first, then formats into an exact buffer.
    unsafe {
        let measure = ap.clone();
        let needed = vsnprintf(ptr::null_mut(), 0, fmt, measure);
        if needed <= 0 {
            return Vec::new();
        }
        let len = needed as usize;
        let mut buf = vec![0u8; len + 1];
        let _ = vsnprintf(buf.as_mut_ptr().cast::<c_char>(), buf.len(), fmt, ap);
        buf.truncate(len);
        buf
    }
}

/// Runs [`die_hook`] if installed, writes `eremite: <bytes>\n` to `stderr`, and exits with code 1.
fn emit_die_bytes(bytes: &[u8]) -> ! {
    // SAFETY: Reads the global fatal hook pointer; caller expects process termination.
    unsafe {
        if let Some(hook) = ptr::read(&raw const die_hook) {
            hook();
        }
    }
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(b"eremite: ");
    let _ = err.write_all(bytes);
    let _ = err.write_all(b"\n");
    let _ = err.flush();
    // SAFETY: Matches C `exit(1)` semantics, flushing stdio buffers if any C code wrote to `stderr`.
    unsafe { libc::exit(1) }
}

/// Formats the current local wall-clock time prefix `HH:MM:SS.mmm ` into `out`.
fn format_log_timestamp() -> [u8; 13] {
    let mut tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    let mut tm: libc::tm = // SAFETY: Zeroed POD struct overwritten by `localtime_r`.
        unsafe { core::mem::zeroed() };
    // SAFETY: `gettimeofday` and `localtime_r` receive valid out pointers.
    unsafe {
        libc::gettimeofday(&mut tv, ptr::null_mut());
        libc::localtime_r(&tv.tv_sec, &mut tm);
    }
    let ms = (tv.tv_usec / USECS_PER_MSEC).clamp(0, 999);
    let text = format!(
        "{:02}:{:02}:{:02}.{:03} ",
        tm.tm_hour.clamp(0, 99),
        tm.tm_min.clamp(0, 99),
        tm.tm_sec.clamp(0, 99),
        ms,
    );
    let mut out = [b' '; 13];
    let src = text.as_bytes();
    let n = src.len().min(out.len());
    out[..n].copy_from_slice(&src[..n]);
    out
}

/// Writes one timestamped log line to [`log_hook`] or `stderr` under [`LOG_LOCK`].
fn emit_say_bytes(bytes: &[u8]) {
    let prefix = format_log_timestamp();
    let _guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: Synchronized under `LOG_LOCK`; forwards a valid NUL-terminated buffer to `log_hook`.
    let hook = unsafe { ptr::read(&raw const log_hook) };
    if let Some(cb) = hook {
        let mut line = [0u8; LOG_LINE_CAP];
        let p_len = prefix.len().min(LOG_LINE_CAP - 1);
        line[..p_len].copy_from_slice(&prefix[..p_len]);
        let body_max = (LOG_LINE_CAP - 1).saturating_sub(p_len);
        let b_len = bytes.len().min(body_max);
        line[p_len..p_len + b_len].copy_from_slice(&bytes[..b_len]);
        line[p_len + b_len] = 0;
        // SAFETY: `line` is NUL-terminated and lives across the synchronous callback.
        unsafe { cb(line.as_ptr().cast::<c_char>()) };
    } else {
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(&prefix);
        let _ = err.write_all(bytes);
        let _ = err.write_all(b"\n");
    }
}

/// Terminates the process with a formatted `eremite: ...` error message.
///
/// # Safety
/// `fmt` must be a valid NUL-terminated printf format string matching the trailing arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn die(fmt: *const c_char, ap: ...) -> ! {
    // SAFETY: Caller supplies a valid printf format string and matching variadic arguments.
    let bytes = unsafe { format_va(fmt, ap) };
    emit_die_bytes(&bytes)
}

/// Allocates `n` zeroed bytes on the C heap (or 1 byte when `n == 0`), calling [`die_msg`] on failure.
#[unsafe(no_mangle)]
pub extern "C" fn xmalloc(n: usize) -> *mut c_void {
    let count = if n == 0 { 1 } else { n };
    // SAFETY: Standard C heap allocation returning null only on exhaustion.
    let p = unsafe { libc::calloc(1, count) };
    if p.is_null() {
        die_msg(&format!("out of memory ({n} bytes)"));
    }
    p
}

/// Writes a formatted timestamped log line through [`log_hook`] or `stderr`.
///
/// # Safety
/// `fmt` must be a valid NUL-terminated printf format string matching the trailing arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn say(fmt: *const c_char, ap: ...) {
    // SAFETY: Caller supplies a valid printf format string and matching variadic arguments.
    let bytes = unsafe { format_va(fmt, ap) };
    emit_say_bytes(&bytes);
}

/// Growable NUL-terminated C string matching `Str` in `base/str.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Str {
    /// Heap-allocated NUL-terminated byte buffer, or null when empty.
    pub p: *mut c_char,
    /// Current string length in bytes excluding the trailing NUL.
    pub n: usize,
    /// Allocated buffer capacity in bytes including room for NUL.
    pub cap: usize,
}

impl Default for Str {
    fn default() -> Self {
        Self {
            p: ptr::null_mut(),
            n: 0,
            cap: 0,
        }
    }
}

/// Appends `n` bytes from `t` to `s`, keeping `s.p` NUL-terminated.
///
/// # Safety
/// `s` must be writable and `t` must point to at least `n` readable bytes when `n > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn str_put(s: *mut Str, t: *const c_char, n: usize) {
    // SAFETY: Caller guarantees `s` is valid and `t` has `n` readable bytes.
    unsafe {
        let need = (*s)
            .n
            .checked_add(n)
            .and_then(|v| v.checked_add(1))
            .unwrap_or_else(|| die_msg("out of memory"));
        if need > (*s).cap {
            let new_cap = need
                .checked_mul(STR_GROWTH_FACTOR)
                .unwrap_or_else(|| die_msg("out of memory"));
            let grown = libc::realloc((*s).p.cast::<c_void>(), new_cap).cast::<c_char>();
            if grown.is_null() {
                die_msg(&format!("out of memory ({new_cap} bytes)"));
            }
            (*s).p = grown;
            (*s).cap = new_cap;
        }
        if n > 0 {
            ptr::copy_nonoverlapping(t, (*s).p.add((*s).n), n);
            (*s).n += n;
        }
        *(*s).p.add((*s).n) = 0;
    }
}

/// Appends the NUL-terminated string `t` to `s`.
///
/// # Safety
/// `s` must be writable and `t` must be a valid NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn str_cat(s: *mut Str, t: *const c_char) {
    // SAFETY: Caller supplies valid `s` and NUL-terminated `t`.
    unsafe {
        let len = libc::strlen(t);
        str_put(s, t, len);
    }
}

/// Appends printf-formatted text to `s`, keeping `s.p` NUL-terminated.
///
/// # Safety
/// `s` must be writable and `fmt` must be a valid NUL-terminated printf string matching trailing arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn str_printf(s: *mut Str, fmt: *const c_char, ap: ...) {
    // SAFETY: Formats `fmt`/`ap` then appends exact bytes into `s`.
    unsafe {
        let bytes = format_va(fmt, ap);
        str_put(s, bytes.as_ptr().cast::<c_char>(), bytes.len());
    }
}

/// Terminates the process with `message` via the engine's fatal hook.
pub fn die_msg(message: &str) -> ! {
    emit_die_bytes(message.as_bytes())
}

/// Emits one timestamped engine log line.
pub fn say_msg(message: &str) {
    emit_say_bytes(message.as_bytes());
}

/// Returns monotonic seconds suitable for elapsed-time intervals and eviction ages.
pub fn monotonic_seconds() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid out-parameter for `CLOCK_MONOTONIC`.
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    ts.tv_sec as f64 + ts.tv_nsec as f64 * NANOS_PER_SECOND
}

/// Sleeps for `seconds` (no-op for zero, negative, or NaN values), retrying on `EINTR`.
pub fn sleep_secs(seconds: f64) {
    if seconds.is_nan() || seconds <= 0.0 {
        return;
    }
    let whole = seconds.trunc();
    let frac = (seconds - whole).max(0.0);
    let dur = Duration::new(whole as u64, (frac * 1_000_000_000.0) as u32);
    let mut left = libc::timespec {
        tv_sec: dur.as_secs() as libc::time_t,
        tv_nsec: dur.subsec_nanos() as libc::c_long,
    };
    loop {
        // SAFETY: `left` is valid for read and write across `nanosleep`.
        let rc = unsafe { libc::nanosleep(&left, &mut left) };
        if rc == 0 {
            break;
        }
        let err = std::io::Error::last_os_error().raw_os_error();
        if err != Some(libc::EINTR) {
            break;
        }
    }
}

/// Reads an entire file at `path` into memory.
pub fn read_file_bytes(path: &Path) -> Result<Vec<u8>, std::io::Error> {
    fs::read(path)
}

/// Records one shutdown request and wakes any installed hook thread (async-signal-safe).
pub fn request_shutdown() {
    let cur = STOP_REQUESTED.load(Ordering::Relaxed);
    if cur < MAX_SHUTDOWN_REQUESTS {
        let _ = STOP_REQUESTED.fetch_add(1, Ordering::Release);
    }
    let fd = REQUEST_WRITE_FD.load(Ordering::Acquire);
    if fd >= 0 {
        let byte: u8 = 0;
        // SAFETY: Preserve `errno` across async-signal-safe single-byte non-blocking write.
        unsafe {
            let err_ptr = libc::__error();
            let saved = *err_ptr;
            let _ = libc::write(fd, (&raw const byte).cast::<c_void>(), 1);
            *err_ptr = saved;
        }
    }
}

/// Returns whether a shutdown request has been recorded.
pub fn is_shutdown_requested() -> bool {
    STOP_REQUESTED.load(Ordering::Acquire) != 0
}

/// Returns the total count of recorded shutdown requests.
pub fn shutdown_request_count() -> i32 {
    STOP_REQUESTED.load(Ordering::Acquire)
}

/// Signal handler forwarding `SIGINT` and `SIGTERM` to [`request_shutdown`].
extern "C" fn handle_signal(_sig: c_int) {
    request_shutdown();
}

/// Installs `SIGINT`/`SIGTERM` handlers and optional asynchronous callback `hook`.
pub fn watch_shutdown(hook: Option<extern "C" fn()>) {
    if let Some(cb) = hook
        && SHUTDOWN_HOOK.set(cb).is_ok()
    {
        let mut fds = [-1 as c_int; 2];
        // SAFETY: Valid two-element pipe descriptor array and standard fcntl flags.
        let ok = unsafe {
            libc::pipe(fds.as_mut_ptr()) == 0
                && libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC) == 0
                && libc::fcntl(fds[1], libc::F_SETFD, libc::FD_CLOEXEC) == 0
                && libc::fcntl(fds[1], libc::F_SETFL, libc::O_NONBLOCK) == 0
        };
        if !ok {
            die_msg("cannot make the stop's pipe");
        }
        let read_fd = fds[0];
        let write_fd = fds[1];
        if std::thread::Builder::new()
            .name("eremite-stop".into())
            .spawn(move || {
                let mut byte: u8 = 0;
                loop {
                    // SAFETY: `read_fd` is owned exclusively by this thread.
                    let n = unsafe { libc::read(read_fd, (&raw mut byte).cast::<c_void>(), 1) };
                    if n == 1 {
                        if let Some(f) = SHUTDOWN_HOOK.get() {
                            f();
                        }
                    } else if n == 0
                        || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR)
                    {
                        break;
                    }
                }
            })
            .is_err()
        {
            die_msg("cannot start the stop's thread");
        }
        REQUEST_WRITE_FD.store(write_fd, Ordering::Release);
    }

    // SAFETY: Standard `sigaction` installation with `SA_RESTART`.
    unsafe {
        let mut action: libc::sigaction = core::mem::zeroed();
        action.sa_sigaction = handle_signal as *const () as usize;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        if libc::sigaction(libc::SIGINT, &action, ptr::null_mut()) != 0
            || libc::sigaction(libc::SIGTERM, &action, ptr::null_mut()) != 0
        {
            die_msg("cannot install clean shutdown handlers");
        }
    }
}

/// Tag values matching `struct Json::type` in `src/base/json.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CJsonType {
    /// JSON `null`.
    Null = 0,
    /// JSON boolean (`num` is `0.0` or `1.0`).
    Bool = 1,
    /// JSON number (`num` holds the IEEE-754 value).
    Num = 2,
    /// JSON string (`s` is NUL-terminated, `n` is byte length).
    Str = 3,
    /// JSON array (`kid` has `n` children).
    Arr = 4,
    /// JSON object (`kid` has `n` named children).
    Obj = 5,
}

/// ABI-compatible JSON tree node matching `struct Json` in `src/base/json.h`.
#[repr(C)]
pub struct CJson {
    /// Node kind tag.
    pub kind: CJsonType,
    /// Element count for arrays/objects, or byte length for strings.
    pub n: c_int,
    /// NUL-terminated object member name, or null.
    pub key: *const c_char,
    /// NUL-terminated string bytes, or null.
    pub s: *const c_char,
    /// Numeric or boolean value (`0.0`/`1.0`).
    pub num: c_double,
    /// Contiguous child node array, or null.
    pub kid: *mut CJson,
}

/// Owning JSON document whose `root` sits at offset 0 for C-pointer casting.
#[repr(C)]
struct CJsonDocument {
    /// Root node returned to C callers.
    root: CJson,
    /// Owned NUL-terminated byte buffers referenced by `key` and `s` pointers.
    strings: Vec<Box<[u8]>>,
    /// Owned contiguous child arrays referenced by `kid` pointers.
    arrays: Vec<Box<[CJson]>>,
}

impl CJsonDocument {
    /// Allocates an owned NUL-terminated byte slice (preserving embedded NULs).
    fn intern(&mut self, text: &str) -> (*const c_char, c_int) {
        let len =
            c_int::try_from(text.len()).unwrap_or_else(|_| die_msg("JSON string is too large"));
        let mut buf = Vec::with_capacity(text.len() + 1);
        buf.extend_from_slice(text.as_bytes());
        buf.push(0);
        let boxed = buf.into_boxed_slice();
        let ptr = boxed.as_ptr().cast::<c_char>();
        self.strings.push(boxed);
        (ptr, len)
    }

    /// Recursively materializes a `serde_json::Value` into `CJson`.
    fn build(&mut self, value: &serde_json::Value) -> CJson {
        match value {
            serde_json::Value::Null => empty_cjson(CJsonType::Null),
            serde_json::Value::Bool(b) => CJson {
                num: if *b { 1.0 } else { 0.0 },
                ..empty_cjson(CJsonType::Bool)
            },
            serde_json::Value::Number(num) => CJson {
                num: num.as_f64().unwrap_or(0.0),
                ..empty_cjson(CJsonType::Num)
            },
            serde_json::Value::String(s) => {
                let (ptr, len) = self.intern(s);
                CJson {
                    n: len,
                    s: ptr,
                    ..empty_cjson(CJsonType::Str)
                }
            }
            serde_json::Value::Array(items) => {
                let count = c_int::try_from(items.len())
                    .unwrap_or_else(|_| die_msg("JSON container is too large"));
                let mut kids: Vec<CJson> = items.iter().map(|item| self.build(item)).collect();
                let ptr = if kids.is_empty() {
                    ptr::null_mut()
                } else {
                    let mut boxed = kids.split_off(0).into_boxed_slice();
                    let p = boxed.as_mut_ptr();
                    self.arrays.push(boxed);
                    p
                };
                CJson {
                    n: count,
                    kid: ptr,
                    ..empty_cjson(CJsonType::Arr)
                }
            }
            serde_json::Value::Object(map) => {
                let count = c_int::try_from(map.len())
                    .unwrap_or_else(|_| die_msg("JSON container is too large"));
                let mut kids: Vec<CJson> = map
                    .iter()
                    .map(|(k, v)| {
                        let mut node = self.build(v);
                        let (kptr, _) = self.intern(k);
                        node.key = kptr;
                        node
                    })
                    .collect();
                let ptr = if kids.is_empty() {
                    ptr::null_mut()
                } else {
                    let mut boxed = kids.split_off(0).into_boxed_slice();
                    let p = boxed.as_mut_ptr();
                    self.arrays.push(boxed);
                    p
                };
                CJson {
                    n: count,
                    kid: ptr,
                    ..empty_cjson(CJsonType::Obj)
                }
            }
        }
    }
}

/// Returns a zeroed `CJson` node of kind `kind`.
const fn empty_cjson(kind: CJsonType) -> CJson {
    CJson {
        kind,
        n: 0,
        key: ptr::null(),
        s: ptr::null(),
        num: 0.0,
        kid: ptr::null_mut(),
    }
}

// ---- Temporary C-ABI compatibility exports (removed once C callers are ported) ----

/// C-ABI `now()`.
#[unsafe(no_mangle)]
pub extern "C" fn now() -> c_double {
    monotonic_seconds()
}

/// C-ABI `sleep_seconds()`.
#[unsafe(no_mangle)]
pub extern "C" fn sleep_seconds(seconds: c_double) {
    sleep_secs(seconds);
}

/// C-ABI `read_file()`.
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `len` may be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn read_file(path: *const c_char, len: *mut usize) -> *mut c_char {
    // SAFETY: Caller passes a valid NUL-terminated path string.
    let path_str = unsafe { CStr::from_ptr(path) }.to_string_lossy();
    let data =
        fs::read(path_str.as_ref()).unwrap_or_else(|_| die_msg(&format!("cannot open {path_str}")));
    let out = xmalloc(data.len() + 1).cast::<u8>();
    if !data.is_empty() {
        // SAFETY: `out` has capacity `data.len() + 1` and does not overlap `data`.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), out, data.len()) };
    }
    if !len.is_null() {
        // SAFETY: Caller passed a valid writable `len` pointer.
        unsafe { *len = data.len() };
    }
    out.cast::<c_char>()
}

/// C-ABI `json_parse()` backed by `serde_json`.
///
/// # Safety
/// `text` must point to a valid NUL-terminated UTF-8 JSON document.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn json_parse(text: *mut c_char) -> *mut CJson {
    // SAFETY: Caller passes a valid NUL-terminated JSON string.
    let bytes = unsafe { CStr::from_ptr(text) }.to_bytes();
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
    let mut doc = Box::new(CJsonDocument {
        root: empty_cjson(CJsonType::Null),
        strings: Vec::new(),
        arrays: Vec::new(),
    });
    doc.root = doc.build(&value);
    Box::into_raw(doc).cast::<CJson>()
}

/// C-ABI `json_get()`.
///
/// # Safety
/// `object` and `key` must each be null or valid pointers to live C data.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn json_get(object: *const CJson, key: *const c_char) -> *mut CJson {
    if object.is_null() || key.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `object` points to a live `CJson` node; `key` is NUL-terminated.
    unsafe {
        if (*object).kind != CJsonType::Obj || (*object).n <= 0 || (*object).kid.is_null() {
            return ptr::null_mut();
        }
        let wanted = CStr::from_ptr(key).to_bytes();
        let count = (*object).n as usize;
        for i in 0..count {
            let child = (*object).kid.add(i);
            if !(*child).key.is_null() && CStr::from_ptr((*child).key).to_bytes() == wanted {
                return child;
            }
        }
    }
    ptr::null_mut()
}

/// C-ABI `json_free()`.
///
/// # Safety
/// `root` must be null or a root pointer previously returned by [`json_parse`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn json_free(root: *mut CJson) {
    if root.is_null() {
        return;
    }
    // SAFETY: `root` was returned by `json_parse` where `root` is field 0 of `CJsonDocument`.
    unsafe {
        drop(Box::from_raw(root.cast::<CJsonDocument>()));
    }
}

/// C-ABI `shutdown_request()`.
#[unsafe(no_mangle)]
pub extern "C" fn shutdown_request() {
    request_shutdown();
}

/// C-ABI `shutdown_watch()`.
#[unsafe(no_mangle)]
pub extern "C" fn shutdown_watch(hook: Option<extern "C" fn()>) {
    watch_shutdown(hook);
}

/// C-ABI `shutdown_requested()`.
#[unsafe(no_mangle)]
pub extern "C" fn shutdown_requested() -> c_int {
    c_int::from(is_shutdown_requested())
}

/// C-ABI `shutdown_requests()`.
#[unsafe(no_mangle)]
pub extern "C" fn shutdown_requests() -> c_int {
    shutdown_request_count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn monotonic_clock_advances_across_short_sleep() {
        let mut last = monotonic_seconds();
        for _ in 0..10_000 {
            let cur = monotonic_seconds();
            assert!(cur >= last);
            last = cur;
        }
        let t0 = monotonic_seconds();
        sleep_secs(0.02);
        let slept = monotonic_seconds() - t0;
        assert!((0.015..0.5).contains(&slept), "slept={slept}");
        let z0 = monotonic_seconds();
        sleep_secs(0.0);
        sleep_secs(-1.0);
        sleep_secs(f64::NAN);
        assert!(monotonic_seconds() - z0 < slept / 2.0);
    }

    #[test]
    fn json_parse_get_and_free_handle_nested_objects_and_embedded_nul() {
        let mut raw = CString::new(r#"{"a":1,"b":true,"c":"hi\u0000x","d":[null,2.5]}"#)
            .unwrap()
            .into_bytes_with_nul();
        // SAFETY: Valid NUL-terminated JSON owned for the duration of `json_parse`.
        unsafe {
            let root = json_parse(raw.as_mut_ptr().cast::<c_char>());
            assert_eq!((*root).kind, CJsonType::Obj);
            assert_eq!((*json_get(root, c"a".as_ptr())).num, 1.0);
            assert_eq!((*json_get(root, c"b".as_ptr())).kind, CJsonType::Bool);
            assert_eq!((*json_get(root, c"b".as_ptr())).num, 1.0);
            let s = json_get(root, c"c".as_ptr());
            assert_eq!((*s).kind, CJsonType::Str);
            assert_eq!((*s).n, 4);
            let slice = core::slice::from_raw_parts((*s).s.cast::<u8>(), (*s).n as usize);
            assert_eq!(slice, b"hi\0x");
            let arr = json_get(root, c"d".as_ptr());
            assert_eq!((*arr).kind, CJsonType::Arr);
            assert_eq!((*arr).n, 2);
            assert_eq!((*(*arr).kid).kind, CJsonType::Null);
            assert_eq!((*(*arr).kid.add(1)).num, 2.5);
            assert!(json_get(root, c"missing".as_ptr()).is_null());
            assert!(json_get(arr, c"a".as_ptr()).is_null());
            json_free(root);
        }
    }

    #[test]
    fn read_file_returns_embedded_nul_and_trailing_nul() {
        let path =
            std::env::temp_dir().join(format!("eremite-file-test-{}.bin", std::process::id()));
        let bytes = [b'a', b'b', 0u8, b'c'];
        fs::write(&path, bytes).unwrap();
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let mut len: usize = 0;
        // SAFETY: Valid NUL-terminated path and writable `len`.
        unsafe {
            let ptr_buf = read_file(c_path.as_ptr(), &raw mut len);
            assert_eq!(len, bytes.len());
            assert_eq!(
                core::slice::from_raw_parts(ptr_buf.cast::<u8>(), len),
                &bytes
            );
            assert_eq!(*ptr_buf.add(len), 0);
            libc::free(ptr_buf.cast::<c_void>());
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn invalid_json_terminates_process() {
        const ENV_KEY: &str = "EREMITE_TEST_INVALID_JSON";
        if std::env::var_os(ENV_KEY).is_some() {
            let mut bad = CString::new("{\"layers\": ").unwrap().into_bytes_with_nul();
            // SAFETY: Valid NUL-terminated malformed JSON expected to call `die`.
            unsafe {
                let _ = json_parse(bad.as_mut_ptr().cast::<c_char>());
            }
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args(["--exact", "base::tests::invalid_json_terminates_process"])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn child test");
        assert_eq!(output.status.code(), Some(1));
    }

    #[test]
    fn shutdown_signal_sets_flag_counts_and_runs_hook_off_thread() {
        use std::sync::{Condvar, Mutex};
        const ENV_KEY: &str = "EREMITE_TEST_SHUTDOWN_SIG";
        if let Ok(sig_name) = std::env::var(ENV_KEY) {
            static HOOK_STATE: Mutex<(u32, Option<std::thread::ThreadId>)> = Mutex::new((0, None));
            static HOOK_CV: Condvar = Condvar::new();

            extern "C" fn record_hook() {
                let mut st = HOOK_STATE.lock().unwrap();
                st.0 += 1;
                st.1 = Some(std::thread::current().id());
                HOOK_CV.notify_all();
            }

            let sig = match sig_name.as_str() {
                "SIGINT" => libc::SIGINT,
                "SIGTERM" => libc::SIGTERM,
                other => panic!("unexpected signal: {other}"),
            };
            let main_tid = std::thread::current().id();
            shutdown_watch(Some(record_hook));
            assert_eq!(shutdown_requested(), 0);
            // SAFETY: Self-signal inside isolated re-exec child process.
            assert_eq!(unsafe { libc::raise(sig) }, 0);
            assert_eq!(shutdown_requested(), 1);
            {
                let mut st = HOOK_STATE.lock().unwrap();
                while st.0 < 1 {
                    st = HOOK_CV.wait(st).unwrap();
                }
                assert_ne!(st.1, Some(main_tid));
            }
            shutdown_watch(None);
            assert_eq!(shutdown_requested(), 1);
            shutdown_request();
            assert_eq!(shutdown_requests(), 2);
            let mut st = HOOK_STATE.lock().unwrap();
            while st.0 < 2 {
                st = HOOK_CV.wait(st).unwrap();
            }
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        for sig_name in ["SIGINT", "SIGTERM"] {
            let output = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "base::tests::shutdown_signal_sets_flag_counts_and_runs_hook_off_thread",
                    "--test-threads=1",
                ])
                .env(ENV_KEY, sig_name)
                .output()
                .expect("spawn signal child test");
            assert!(output.status.success(), "{sig_name} failed: {output:?}");
        }
    }

    #[test]
    fn die_runs_hook_prints_message_and_xmalloc_zeroes() {
        const ENV_KEY: &str = "EREMITE_TEST_DIE_HOOK";
        if std::env::var_os(ENV_KEY).is_some() {
            unsafe extern "C" fn hook() {
                let mut err = std::io::stderr().lock();
                let _ = err.write_all(b"hook\n");
                let _ = err.flush();
            }
            // SAFETY: Isolated child process testing fatal hook ordering.
            unsafe {
                ptr::write(&raw mut die_hook, Some(hook));
                die(c"bad layer %d".as_ptr(), 7 as c_int);
            }
        }
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "base::tests::die_runs_hook_prints_message_and_xmalloc_zeroes",
            ])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn die child");
        assert_eq!(output.status.code(), Some(1));
        assert_eq!(output.stderr, b"hook\neremite: bad layer 7\n");

        let p = xmalloc(64).cast::<u8>();
        // SAFETY: `xmalloc(64)` returns 64 zeroed heap bytes.
        unsafe {
            assert!(core::slice::from_raw_parts(p, 64).iter().all(|&b| b == 0));
            libc::free(p.cast::<c_void>());
        }
        let empty = xmalloc(0);
        assert!(!empty.is_null());
        // SAFETY: `xmalloc(0)` returns a non-null freeable allocation.
        unsafe { libc::free(empty) };
    }

    #[test]
    fn say_formats_timestamp_prefix_and_invokes_log_hook() {
        const ENV_KEY: &str = "EREMITE_TEST_LOG_HOOK";
        if std::env::var_os(ENV_KEY).is_some() {
            static LAST: Mutex<String> = Mutex::new(String::new());
            unsafe extern "C" fn keep(line: *const c_char) {
                // SAFETY: `emit_say_bytes` passes a valid NUL-terminated buffer.
                let s = unsafe { CStr::from_ptr(line) }
                    .to_string_lossy()
                    .into_owned();
                *LAST.lock().unwrap() = s;
            }
            // SAFETY: Isolated child process verifies `log_hook` format.
            unsafe {
                ptr::write(&raw mut log_hook, Some(keep));
                say(c"loaded %d layers".as_ptr(), 40 as c_int);
                ptr::write(&raw mut log_hook, None);
            }
            let got = LAST.lock().unwrap().clone();
            let b = got.as_bytes();
            assert_eq!(b.len(), 13 + "loaded 40 layers".len());
            assert_eq!(b[2], b':');
            assert_eq!(b[5], b':');
            assert_eq!(b[8], b'.');
            assert_eq!(b[12], b' ');
            assert_eq!(&got[13..], "loaded 40 layers");
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "base::tests::say_formats_timestamp_prefix_and_invokes_log_hook",
                "--test-threads=1",
            ])
            .env(ENV_KEY, "1")
            .output()
            .expect("spawn log child");
        assert!(output.status.success(), "log hook child failed: {output:?}");
    }

    #[test]
    fn str_appends_and_grows_with_nul_termination() {
        let mut s = Str::default();
        // SAFETY: Valid `Str` pointer and valid printf/C-string inputs.
        unsafe {
            str_cat(&raw mut s, c"layer".as_ptr());
            str_put(&raw mut s, c" 12 of 40".as_ptr(), 3);
            str_printf(&raw mut s, c": %d experts".as_ptr(), 6 as c_int);
            let head = CStr::from_ptr(s.p).to_str().unwrap();
            assert_eq!(head, "layer 12: 6 experts");
            assert_eq!(s.n, head.len());
            for i in 0..1000 as c_int {
                str_printf(&raw mut s, c"%d,".as_ptr(), i % 10);
            }
            assert_eq!(s.n, "layer 12: 6 experts".len() + 2000);
            assert_eq!(*s.p.add(s.n), 0);
            let bytes = core::slice::from_raw_parts(s.p.cast::<u8>(), s.n);
            for i in 0..1000usize {
                assert_eq!(bytes[19 + 2 * i], b'0' + (i % 10) as u8);
                assert_eq!(bytes[20 + 2 * i], b',');
            }
            libc::free(s.p.cast::<c_void>());
        }
    }
}
