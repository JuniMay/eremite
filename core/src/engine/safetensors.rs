//! Safetensors single-file and sharded checkpoint tensor index and byte readers.

use core::ffi::{CStr, VaList, c_char, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;
use std::collections::{HashMap, HashSet};
use std::ffi::{CString, OsStr};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use serde_json::{Map, Value};

use crate::base::die_msg;

/// Maximum number of dimensions stored in `Tensor.shape`.
pub const TENSOR_MAX_DIMS: usize = 5;

/// Byte width of the little-endian header length prefix in a safetensors file.
const SAFETENSORS_PREFIX_BYTES: u64 = 8;

/// Maximum permitted safetensors JSON header length in bytes (100 MiB).
const SAFETENSORS_MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Largest integer represented exactly by an IEEE 754 binary64 value (`2^53`).
const MAX_EXACT_JSON_U64: u64 = 1u64 << 53;

/// Floating-point form of `MAX_EXACT_JSON_U64`.
const MAX_EXACT_JSON_F64: f64 = MAX_EXACT_JSON_U64 as f64;

/// Maximum path buffer length in bytes when joining shard paths under a directory.
const SHARD_PATH_CAP: usize = 4096;

/// Stack buffer length in bytes for formatted tensor lookup names.
const TENSOR_NAME_CAP: usize = 256;

/// Required element count of a safetensors `data_offsets` array.
const DATA_OFFSETS_LEN: usize = 2;

/// Descriptor for one tensor inside an open safetensors file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Tensor {
    /// Open uncached file descriptor holding this tensor.
    pub fd: c_int,
    /// Byte offset where the tensor's payload starts in the file.
    pub off: u64,
    /// Byte length of the tensor's payload.
    pub size: u64,
    /// Single-character numeric type code (`b`, `h`, `f`, `8`, `e`, `i`, `u`, `U`, `l`, or `?`).
    pub dtype: c_int,
    /// Tensor dimensions, slowest varying first.
    pub shape: [i64; TENSOR_MAX_DIMS],
    /// Total number of dimensions declared for this tensor.
    pub ndim: c_int,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Tensor>() == 80);
    assert!(offset_of!(Tensor, fd) == 0);
    assert!(offset_of!(Tensor, off) == 8);
    assert!(offset_of!(Tensor, size) == 16);
    assert!(offset_of!(Tensor, dtype) == 24);
    assert!(offset_of!(Tensor, shape) == 32);
    assert!(offset_of!(Tensor, ndim) == 72);
};

/// Open checkpoint tensor index mapping names to descriptors, owning file descriptors and metadata.
pub struct TensorIndex {
    /// Indexed tensors keyed by NUL-free tensor name bytes.
    tensors: HashMap<Vec<u8>, Tensor>,
    /// Open file descriptors for every opened safetensors file.
    fds: Vec<c_int>,
    /// String entries from `__metadata__` keyed by NUL-free key bytes, values NUL-terminated.
    metadata: HashMap<Vec<u8>, Box<[u8]>>,
}

impl Tensor {
    /// Reads all bytes of this tensor into `dst`, exiting when the length does not match.
    pub fn read_exact(&self, dst: &mut [u8]) {
        if self.size != dst.len() as u64 {
            die_msg(&format!(
                "tensor byte count {} does not match expected {}",
                self.size,
                dst.len()
            ));
        }
        if !dst.is_empty() {
            // SAFETY: `dst` provides `dst.len()` writable bytes.
            unsafe {
                pread_exact(
                    self.fd,
                    dst.as_mut_ptr(),
                    dst.len(),
                    self.off,
                    "tensor bytes",
                );
            }
        }
    }

    /// Reads all bytes of this tensor into `dst`, exiting when `dst` is too small.
    pub fn read_into(&self, dst: &mut [u8]) {
        if self.size > dst.len() as u64 {
            die_msg(&format!(
                "tensor byte count {} exceeds buffer capacity {}",
                self.size,
                dst.len()
            ));
        }
        if self.size > 0 {
            // SAFETY: `self.size <= dst.len()` and `dst` is writable.
            unsafe {
                pread_exact(
                    self.fd,
                    dst.as_mut_ptr(),
                    self.size as usize,
                    self.off,
                    "tensor bytes",
                );
            }
        }
    }
}

impl TensorIndex {
    /// Returns the descriptor for `name`, if present.
    pub fn find(&self, name: &str) -> Option<Tensor> {
        self.tensors.get(name.as_bytes()).copied()
    }

    /// Returns the descriptor for `name`, exiting when it is absent.
    pub fn get(&self, name: &[u8]) -> Tensor {
        match self.tensors.get(name) {
            Some(&tensor) => tensor,
            None => {
                let missing = String::from_utf8_lossy(name);
                die_msg(&format!("checkpoint has no tensor {missing}"));
            }
        }
    }

    /// Returns whether `name` is present in this index.
    pub fn has(&self, name: &[u8]) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns the `__metadata__` string bytes for `key`, excluding the trailing NUL byte.
    pub fn metadata_bytes(&self, key: &[u8]) -> Option<&[u8]> {
        self.metadata
            .get(key)
            .map(|value| value.strip_suffix(b"\0").unwrap_or(value))
    }
}

impl Drop for TensorIndex {
    fn drop(&mut self) {
        for &fd in &self.fds {
            // SAFETY: Each descriptor in `self.fds` is owned solely by this `TensorIndex`.
            unsafe {
                libc::close(fd);
            }
        }
    }
}

unsafe extern "C" {
    /// Formats a NUL-terminated string into `s` up to `n` bytes using a C variable argument list.
    fn vsnprintf(s: *mut c_char, n: usize, fmt: *const c_char, ap: VaList<'_>) -> c_int;
}

/// Returns the prefix of `bytes` preceding the first NUL byte.
fn c_prefix(bytes: &[u8]) -> &[u8] {
    match bytes.iter().position(|&b| b == 0) {
        Some(pos) => &bytes[..pos],
        None => bytes,
    }
}

/// Joins `dir` and `child` with `/`, exiting with `limit_msg` when the length meets `SHARD_PATH_CAP`.
fn join_path(dir: &[u8], child: &[u8], limit_msg: &str) -> CString {
    let total = dir.len().saturating_add(1).saturating_add(child.len());
    if total >= SHARD_PATH_CAP {
        die_msg(limit_msg);
    }
    let mut joined = Vec::with_capacity(total + 1);
    joined.extend_from_slice(dir);
    joined.push(b'/');
    joined.extend_from_slice(child);
    CString::new(joined).unwrap_or_else(|_| die_msg(limit_msg))
}

/// Parses a non-negative exact integer JSON number at most `2^53` into `u64`.
fn parse_u64_json(value: &Value, path: &str, what: &str) -> u64 {
    if let Value::Number(num) = value {
        if let Some(u) = num.as_u64() {
            if u <= MAX_EXACT_JSON_U64 {
                return u;
            }
        } else if let Some(f) = num.as_f64()
            && f.is_finite()
            && (0.0..=MAX_EXACT_JSON_F64).contains(&f)
            && f.fract() == 0.0
        {
            return f as u64;
        }
    }
    die_msg(&format!("{path}: invalid {what}"));
}

/// Maps a safetensors dtype string to its single-character type code and element byte width.
fn parse_dtype(dt: &str, path: &str, name: &str) -> (c_int, u64) {
    match dt {
        "BF16" => (c_int::from(b'b'), 2),
        "F16" => (c_int::from(b'h'), 2),
        "F32" => (c_int::from(b'f'), 4),
        "F8_E4M3" => (c_int::from(b'8'), 1),
        "F8_E8M0" => (c_int::from(b'e'), 1),
        "I8" => (c_int::from(b'i'), 1),
        "U8" => (c_int::from(b'u'), 1),
        "U32" => (c_int::from(b'U'), 4),
        "I64" => (c_int::from(b'l'), 8),
        "BOOL" | "F8_E5M2" => (c_int::from(b'?'), 1),
        "I16" | "U16" => (c_int::from(b'?'), 2),
        "I32" => (c_int::from(b'?'), 4),
        "F64" | "U64" => (c_int::from(b'?'), 8),
        _ => die_msg(&format!("{path}: unsupported dtype {dt} for tensor {name}")),
    }
}

/// Reads exact `len` bytes starting at `off` from `fd` into `dst`, retrying `EINTR`.
///
/// # Safety
/// `dst` must point to at least `len` writable bytes.
unsafe fn pread_exact(fd: c_int, dst: *mut u8, len: usize, off: u64, what: &str) {
    let mut done = 0usize;
    while done < len {
        // SAFETY: `dst` has capacity `len` and `done < len`.
        let n = unsafe {
            libc::pread(
                fd,
                dst.add(done).cast::<c_void>(),
                len - done,
                (off + done as u64) as libc::off_t,
            )
        };
        if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if n <= 0 {
            die_msg(&format!("cannot read {what}"));
        }
        done += n as usize;
    }
}

/// Opens a safetensors file, validates and parses its JSON header object, and sets `F_NOCACHE`.
fn read_tensor_header(path: &CStr) -> (Map<String, Value>, c_int, u64, u64) {
    let path_str = path.to_string_lossy();
    // SAFETY: `path` is a valid NUL-terminated path string.
    let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY) };
    if fd < 0 {
        die_msg(&format!("cannot read {path_str}"));
    }
    // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize.
    let mut st: libc::stat = unsafe { core::mem::zeroed() };
    // SAFETY: `fd` is open and `st` is writable.
    let stat_ok = unsafe { libc::fstat(fd, &raw mut st) == 0 };
    if !stat_ok
        || (st.st_mode & libc::S_IFMT) != libc::S_IFREG
        || st.st_size < SAFETENSORS_PREFIX_BYTES as libc::off_t
    {
        die_msg(&format!("cannot read {path_str}"));
    }
    let file_size = st.st_size as u64;
    let mut prefix = [0u8; SAFETENSORS_PREFIX_BYTES as usize];
    // SAFETY: `prefix` is an 8-byte writable stack array.
    unsafe {
        pread_exact(fd, prefix.as_mut_ptr(), prefix.len(), 0, &path_str);
    }
    let header_len = u64::from_le_bytes(prefix);
    if header_len == 0
        || header_len > SAFETENSORS_MAX_HEADER_BYTES
        || header_len > file_size - SAFETENSORS_PREFIX_BYTES
    {
        die_msg(&format!("{path_str}: invalid safetensors header length"));
    }
    let mut raw = Vec::new();
    if raw.try_reserve_exact(header_len as usize).is_err() {
        die_msg(&format!("out of memory ({} bytes)", header_len + 1));
    }
    raw.resize(header_len as usize, 0);
    // SAFETY: `raw` is allocated to `header_len` writable bytes.
    unsafe {
        pread_exact(
            fd,
            raw.as_mut_ptr(),
            raw.len(),
            SAFETENSORS_PREFIX_BYTES,
            &path_str,
        );
    }
    let parsed: Value =
        serde_json::from_slice(&raw).unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
    let Value::Object(map) = parsed else {
        die_msg(&format!("{path_str}: safetensors header is not an object"));
    };
    // SAFETY: `fd` is a valid open file descriptor.
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
    }
    (map, fd, header_len, file_size)
}

/// Records string entries from a header's `__metadata__` object, keeping earlier values on clash.
fn index_metadata(index: &mut TensorIndex, meta: &Value) {
    let Value::Object(map) = meta else {
        return;
    };
    for (key, value) in map {
        let Value::String(text) = value else {
            continue;
        };
        let key_bytes = c_prefix(key.as_bytes());
        if index.metadata.contains_key(key_bytes) {
            continue;
        }
        let mut owned = Vec::with_capacity(text.len() + 1);
        owned.extend_from_slice(text.as_bytes());
        owned.push(0);
        index
            .metadata
            .insert(key_bytes.to_vec(), owned.into_boxed_slice());
    }
}

/// Adds validated tensor entries from one file's header, keeping earlier entries on name clash.
fn index_tensors(
    index: &mut TensorIndex,
    header: Map<String, Value>,
    fd: c_int,
    header_len: u64,
    file_size: u64,
    path: &str,
) {
    index.fds.push(fd);
    let data_start = SAFETENSORS_PREFIX_BYTES + header_len;
    let data_bytes = file_size - data_start;
    for (name, entry) in header {
        let key_bytes = c_prefix(name.as_bytes());
        if key_bytes == b"__metadata__" {
            index_metadata(index, &entry);
            continue;
        }
        let Value::Object(fields) = entry else {
            die_msg(&format!("{path}: tensor {name} is not an object"));
        };
        if index.tensors.contains_key(key_bytes) {
            continue;
        }
        let Some(dt_str) = fields.get("dtype").and_then(Value::as_str) else {
            die_msg(&format!("{path}: tensor {name} missing dtype"));
        };
        let Some(shape_arr) = fields.get("shape").and_then(Value::as_array) else {
            die_msg(&format!("{path}: tensor {name} missing shape"));
        };
        let Some(offsets) = fields
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == DATA_OFFSETS_LEN)
        else {
            die_msg(&format!("{path}: tensor {name} invalid data_offsets"));
        };

        let start = parse_u64_json(&offsets[0], path, "data_offsets[0]");
        let end = parse_u64_json(&offsets[1], path, "data_offsets[1]");
        if start > end || end > data_bytes {
            die_msg(&format!("{path}: tensor {name} data_offsets out of range"));
        }

        let (dtype, elem_bytes) = parse_dtype(dt_str, path, &name);
        let ndim = c_int::try_from(shape_arr.len())
            .unwrap_or_else(|_| die_msg(&format!("{path}: tensor {name} shape overflow")));
        let mut shape = [0i64; TENSOR_MAX_DIMS];
        let mut elem_count = 1u64;
        for (d, dim_val) in shape_arr.iter().enumerate() {
            let dim = parse_u64_json(dim_val, path, "shape dimension");
            if dim > i64::MAX as u64 {
                die_msg(&format!("{path}: tensor {name} shape dimension too large"));
            }
            if d < TENSOR_MAX_DIMS {
                shape[d] = dim as i64;
            }
            elem_count = elem_count
                .checked_mul(dim)
                .unwrap_or_else(|| die_msg(&format!("{path}: tensor {name} shape overflow")));
        }

        let size = end - start;
        let expected_bytes = elem_count.checked_mul(elem_bytes);
        if expected_bytes != Some(size) {
            let expected = expected_bytes.unwrap_or(0);
            die_msg(&format!(
                "{path}: tensor {name} size {size} does not match shape and dtype ({expected})"
            ));
        }

        index.tensors.insert(
            key_bytes.to_vec(),
            Tensor {
                fd,
                off: data_start + start,
                size,
                dtype,
                shape,
                ndim,
            },
        );
    }
}

/// Opens one safetensors file at `path` and returns its populated index.
fn open_single_file(path: &CStr) -> TensorIndex {
    let (header, fd, header_len, file_size) = read_tensor_header(path);
    let mut index = TensorIndex {
        tensors: HashMap::with_capacity(header.len()),
        fds: Vec::with_capacity(1),
        metadata: HashMap::new(),
    };
    let path_str = path.to_string_lossy();
    index_tensors(&mut index, header, fd, header_len, file_size, &path_str);
    index
}

/// Formats `fmt` with `ap` into a fixed stack buffer and returns the buffer plus byte length.
///
/// # Safety
/// `fmt` must be a valid NUL-terminated printf format string matching the arguments in `ap`.
unsafe fn format_name(fmt: *const c_char, ap: VaList<'_>) -> ([c_char; TENSOR_NAME_CAP], usize) {
    let mut buf = [0 as c_char; TENSOR_NAME_CAP];
    // SAFETY: `buf` is writable for `TENSOR_NAME_CAP` bytes and `fmt`/`ap` follow caller contract.
    unsafe {
        let _ = vsnprintf(buf.as_mut_ptr(), buf.len(), fmt, ap);
    }
    buf[TENSOR_NAME_CAP - 1] = 0;
    // SAFETY: `buf` is guaranteed NUL-terminated.
    let len = unsafe { CStr::from_ptr(buf.as_ptr()).to_bytes().len() };
    (buf, len)
}

/// Opens a single safetensors file at `path` and exits if it cannot be read or validated.
///
/// # Safety
/// `path` must be a valid NUL-terminated filesystem path string.
pub unsafe extern "C" fn tensor_index_open_file(path: *const c_char) -> *mut TensorIndex {
    // SAFETY: Caller passes a valid NUL-terminated path.
    let c_path = unsafe { CStr::from_ptr(path) };
    Box::into_raw(Box::new(open_single_file(c_path)))
}

/// Opens the checkpoint in `dir` from `model.safetensors.index.json` or `model.safetensors`.
///
/// # Safety
/// `dir` must be a valid NUL-terminated directory path string.
pub unsafe extern "C" fn tensor_index_open(dir: *const c_char) -> *mut TensorIndex {
    // SAFETY: Caller passes a valid NUL-terminated directory path.
    let dir_bytes = unsafe { CStr::from_ptr(dir).to_bytes() };
    let index_path = join_path(
        dir_bytes,
        b"model.safetensors.index.json",
        "checkpoint path too long",
    );
    // SAFETY: `index_path` is a valid NUL-terminated path string.
    if unsafe { libc::access(index_path.as_ptr(), libc::R_OK) } != 0 {
        let model_path = join_path(dir_bytes, b"model.safetensors", "checkpoint path too long");
        return Box::into_raw(Box::new(open_single_file(&model_path)));
    }
    let index_path_str = index_path.to_string_lossy().into_owned();
    let index_bytes = fs::read(Path::new(OsStr::from_bytes(index_path.as_bytes())))
        .unwrap_or_else(|_| die_msg(&format!("cannot open {index_path_str}")));
    let root: Value = serde_json::from_slice(&index_bytes)
        .unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
    let Some(weight_map) = root
        .as_object()
        .and_then(|obj| obj.get("weight_map"))
        .and_then(Value::as_object)
    else {
        die_msg(&format!("{index_path_str} has no weight_map"));
    };

    let mut index = TensorIndex {
        tensors: HashMap::with_capacity(weight_map.len()),
        fds: Vec::with_capacity(4),
        metadata: HashMap::new(),
    };
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    for val in weight_map.values() {
        let Some(file) = val.as_str() else {
            die_msg(&format!("{index_path_str} has non-string weight_map entry"));
        };
        let file_bytes = c_prefix(file.as_bytes());
        if !seen.insert(file_bytes.to_vec()) {
            continue;
        }
        let shard_path = join_path(dir_bytes, file_bytes, "shard path too long");
        let (header, fd, header_len, file_size) = read_tensor_header(&shard_path);
        let shard_str = shard_path.to_string_lossy();
        index_tensors(&mut index, header, fd, header_len, file_size, &shard_str);
    }
    Box::into_raw(Box::new(index))
}

/// Returns the tensor named by printf format `fmt`, exiting if it is absent.
///
/// # Safety
/// `index` must point to a live `TensorIndex`, and `fmt` must be a valid NUL-terminated printf
/// format string matching the supplied variadic arguments.
pub unsafe extern "C" fn tensor_index_get(
    index: *const TensorIndex,
    fmt: *const c_char,
    ap: ...
) -> Tensor {
    // SAFETY: Caller supplies a live `TensorIndex` and valid printf arguments.
    let (index, (buf, len)) = unsafe { (&*index, format_name(fmt, ap)) };
    // SAFETY: `buf` holds `len` valid initialized bytes before its NUL terminator.
    let key = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len) };
    index.get(key)
}

/// Returns `1` when the tensor named by printf format `fmt` exists in `index`, or `0` otherwise.
///
/// # Safety
/// `index` must point to a live `TensorIndex`, and `fmt` must be a valid NUL-terminated printf
/// format string matching the supplied variadic arguments.
pub unsafe extern "C" fn tensor_index_has(
    index: *const TensorIndex,
    fmt: *const c_char,
    ap: ...
) -> c_int {
    // SAFETY: Caller supplies a live `TensorIndex` and valid printf arguments.
    let (index, (buf, len)) = unsafe { (&*index, format_name(fmt, ap)) };
    // SAFETY: `buf` holds `len` valid initialized bytes before its NUL terminator.
    let key = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len) };
    c_int::from(index.has(key))
}

/// Returns the NUL-terminated string value for `key` from `__metadata__`, or null if absent.
///
/// # Safety
/// `index` must point to a live `TensorIndex` and `key` must be a valid NUL-terminated string.
pub unsafe extern "C" fn tensor_index_metadata(
    index: *const TensorIndex,
    key: *const c_char,
) -> *const c_char {
    // SAFETY: Caller passes valid `index` and NUL-terminated `key`.
    let (index, wanted) = unsafe { (&*index, CStr::from_ptr(key).to_bytes()) };
    match index.metadata.get(wanted) {
        Some(value) => value.as_ptr().cast::<c_char>(),
        None => ptr::null(),
    }
}

/// Reads all bytes of `tensor` into `dst`, requiring `tensor.size == expected_bytes`.
///
/// # Safety
/// When `expected_bytes > 0`, `dst` must point to at least `expected_bytes` writable bytes.
pub unsafe extern "C" fn tensor_read_exact(
    tensor: Tensor,
    dst: *mut c_void,
    expected_bytes: usize,
) {
    if tensor.size != expected_bytes as u64 {
        die_msg(&format!(
            "tensor byte count {} does not match expected {expected_bytes}",
            tensor.size
        ));
    }
    if expected_bytes > 0 {
        // SAFETY: Caller guarantees `dst` holds `expected_bytes` writable bytes.
        let slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u8>(), expected_bytes) };
        tensor.read_exact(slice);
    }
}

/// Reads all bytes of `tensor` into `dst`, requiring `tensor.size <= capacity`.
///
/// # Safety
/// When `tensor.size > 0`, `dst` must point to at least `capacity` writable bytes.
pub unsafe extern "C" fn tensor_read_into(tensor: Tensor, dst: *mut c_void, capacity: usize) {
    if tensor.size > capacity as u64 {
        die_msg(&format!(
            "tensor byte count {} exceeds buffer capacity {capacity}",
            tensor.size
        ));
    }
    if tensor.size > 0 {
        // SAFETY: `tensor.size <= capacity` and caller guarantees `dst` holds `capacity` bytes.
        let slice =
            unsafe { core::slice::from_raw_parts_mut(dst.cast::<u8>(), tensor.size as usize) };
        tensor.read_into(slice);
    }
}

/// Closes all open file descriptors held by `index` and frees its memory.
///
/// # Safety
/// `index` must be null or a pointer returned by opening a tensor index, with no further uses.
pub unsafe extern "C" fn tensor_index_close(index: *mut TensorIndex) {
    if !index.is_null() {
        // SAFETY: Reclaims the owned `TensorIndex` and closes its file descriptors in `Drop`.
        unsafe {
            drop(Box::from_raw(index));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    /// Sentinel byte checking that trailing buffer bytes stay untouched during `tensor_read_into`.
    const PAD_SENTINEL: u8 = 0xAA;

    /// Removes a temporary directory tree when dropped.
    struct TempDir {
        /// Directory path removed recursively on drop.
        path: PathBuf,
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Creates a unique temporary directory under the system temp folder.
    fn make_temp_dir(tag: &str) -> TempDir {
        let path = std::env::temp_dir().join(format!(
            "eremite-safetensors-test-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create safetensors temp dir");
        TempDir { path }
    }

    /// Returns the full unit-test name passed to `--exact` for child re-execution.
    fn exact_test_name(name: &str) -> String {
        let prefix = module_path!().split_once("::").map_or("", |(_, rest)| rest);
        format!("{prefix}::{name}")
    }

    /// Writes a safetensors file containing an 8-byte header length, JSON header, and payload bytes.
    fn write_safetensors(dir: &Path, name: &str, header: &str, data: &[u8]) {
        let mut out = Vec::with_capacity(8 + header.len() + data.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        fs::write(dir.join(name), &out).expect("write safetensors file");
    }

    /// Converts a path into a NUL-terminated `CString`.
    fn c_path(path: &Path) -> CString {
        CString::new(path.to_str().expect("utf-8 path")).expect("cstr path")
    }

    #[test]
    fn opens_single_standalone_and_sharded_checkpoints_independently() {
        let dir = make_temp_dir("valid");
        let single_hdr = concat!(
            r#"{"__metadata__":{"format":"pt"},"#,
            r#""a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"#,
            r#""b":{"dtype":"F32","shape":[4],"data_offsets":[12,28]}}"#
        );
        let data: Vec<u8> = (0..28u8).map(|i| i.wrapping_mul(7)).collect();
        write_safetensors(&dir.path, "model.safetensors", single_hdr, &data);

        let dir_c = c_path(&dir.path);
        // SAFETY: Valid paths, indexes, format strings, and destination buffers.
        unsafe {
            let index = tensor_index_open(dir_c.as_ptr());
            let a = tensor_index_get(index, c"a".as_ptr());
            let b = tensor_index_get(index, c"%s".as_ptr(), c"b".as_ptr());
            let start = SAFETENSORS_PREFIX_BYTES + single_hdr.len() as u64;
            assert_eq!(a.dtype, c_int::from(b'b'));
            assert_eq!(a.ndim, 2);
            assert_eq!(a.shape[0], 2);
            assert_eq!(a.shape[1], 3);
            assert_eq!(a.off, start);
            assert_eq!(a.size, 12);
            assert_eq!(b.dtype, c_int::from(b'f'));
            assert_eq!(b.ndim, 1);
            assert_eq!(b.off, start + 12);
            assert_eq!(b.size, 16);
            assert_eq!(tensor_index_has(index, c"a".as_ptr()), 1);
            assert_eq!(tensor_index_has(index, c"c".as_ptr()), 0);

            let fmt_ptr = tensor_index_metadata(index, c"format".as_ptr());
            assert!(!fmt_ptr.is_null());
            assert_eq!(CStr::from_ptr(fmt_ptr).to_str().unwrap(), "pt");
            assert!(tensor_index_metadata(index, c"missing".as_ptr()).is_null());

            let mut read_back = [0u8; 16];
            tensor_read_exact(b, read_back.as_mut_ptr().cast::<c_void>(), read_back.len());
            assert_eq!(&read_back, &data[12..28]);

            let mut padded = [PAD_SENTINEL; 20];
            tensor_read_into(b, padded.as_mut_ptr().cast::<c_void>(), padded.len());
            assert_eq!(&padded[..16], &data[12..28]);
            assert_eq!(padded[16], PAD_SENTINEL);

            let standalone_hdr = concat!(
                r#"{"__metadata__":{"config":"{\"steps\":6}"},"#,
                r#""conv":{"dtype":"F16","shape":[2,1,1,2,3],"data_offsets":[0,24]}}"#
            );
            write_safetensors(
                &dir.path,
                "weights.safetensors",
                standalone_hdr,
                &data[..24],
            );
            let direct_c = c_path(&dir.path.join("weights.safetensors"));
            let direct = tensor_index_open_file(direct_c.as_ptr());
            let conv = tensor_index_get(direct, c"conv".as_ptr());
            assert_eq!(conv.dtype, c_int::from(b'h'));
            assert_eq!(conv.ndim, 5);
            assert_eq!(conv.shape, [2, 1, 1, 2, 3]);
            assert_eq!(conv.size, 24);
            let cfg_ptr = tensor_index_metadata(direct, c"config".as_ptr());
            assert!(!cfg_ptr.is_null());
            assert_eq!(CStr::from_ptr(cfg_ptr).to_str().unwrap(), r#"{"steps":6}"#);
            tensor_index_close(direct);

            let sharded = dir.path.join("sharded");
            fs::create_dir_all(&sharded).expect("create sharded dir");
            fs::write(
                sharded.join("model.safetensors.index.json"),
                r#"{"metadata":{},"weight_map":{"x":"one.safetensors","y":"two.safetensors","z":"one.safetensors"}}"#,
            )
            .expect("write index json");
            write_safetensors(
                &sharded,
                "one.safetensors",
                concat!(
                    r#"{"x":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"#,
                    r#""z":{"dtype":"I64","shape":[1],"data_offsets":[4,12]}}"#
                ),
                &data[..12],
            );
            write_safetensors(
                &sharded,
                "two.safetensors",
                r#"{"y":{"dtype":"U32","shape":[2],"data_offsets":[0,8]}}"#,
                &data[..8],
            );
            let sharded_c = c_path(&sharded);
            let shards = tensor_index_open(sharded_c.as_ptr());
            let x = tensor_index_get(shards, c"x".as_ptr());
            let y = tensor_index_get(shards, c"y".as_ptr());
            let z = tensor_index_get(shards, c"z".as_ptr());
            assert_eq!(x.dtype, c_int::from(b'u'));
            assert_eq!(z.dtype, c_int::from(b'l'));
            assert_eq!(y.dtype, c_int::from(b'U'));
            assert_eq!(x.fd, z.fd);
            assert_ne!(x.fd, y.fd);
            assert_eq!(tensor_index_has(shards, c"a".as_ptr()), 0);
            assert_eq!(tensor_index_has(index, c"x".as_ptr()), 0);
            tensor_index_close(shards);

            let again = tensor_index_get(index, c"b".as_ptr());
            assert_eq!(again.fd, b.fd);
            assert_eq!(again.off, b.off);
            let mut verify = [0u8; 16];
            let got = libc::pread(
                again.fd,
                verify.as_mut_ptr().cast::<c_void>(),
                verify.len(),
                again.off as libc::off_t,
            );
            assert_eq!(got, 16);
            assert_eq!(&verify, &data[12..28]);
            tensor_index_close(index);

            let extra = dir.path.join("extra_shard");
            fs::create_dir_all(&extra).expect("create extra shard dir");
            fs::write(
                extra.join("model.safetensors.index.json"),
                r#"{"weight_map":{"a":"s.safetensors"}}"#,
            )
            .expect("write small weight_map");
            write_safetensors(
                &extra,
                "s.safetensors",
                concat!(
                    r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"#,
                    r#""b":{"dtype":"U8","shape":[1],"data_offsets":[1,2]},"#,
                    r#""c":{"dtype":"U8","shape":[1],"data_offsets":[2,3]},"#,
                    r#""d":{"dtype":"U8","shape":[1],"data_offsets":[3,4]}}"#
                ),
                &data[..4],
            );
            let extra_c = c_path(&extra);
            let extra_idx = tensor_index_open(extra_c.as_ptr());
            assert_eq!(tensor_index_has(extra_idx, c"d".as_ptr()), 1);
            tensor_index_close(extra_idx);
        }
    }

    #[test]
    fn invalid_safetensors_and_short_buffers_exit_with_one() {
        const MODE_ENV: &str = "EREMITE_TEST_ST_DIE_MODE";
        const PATH_ENV: &str = "EREMITE_TEST_ST_DIE_PATH";
        if let Ok(mode) = std::env::var(MODE_ENV) {
            let path = std::env::var(PATH_ENV).expect("test path env");
            let c_p = CString::new(path).expect("cstr path");
            // SAFETY: Child process intentionally triggers fatal validation checks.
            unsafe {
                match mode.as_str() {
                    "open_file" => {
                        let idx = tensor_index_open_file(c_p.as_ptr());
                        tensor_index_close(idx);
                    }
                    "missing" => {
                        let idx = tensor_index_open(c_p.as_ptr());
                        let _ = tensor_index_get(idx, c"missing".as_ptr());
                    }
                    "read_exact" => {
                        let idx = tensor_index_open(c_p.as_ptr());
                        let b = tensor_index_get(idx, c"b".as_ptr());
                        let mut small = [0u8; 4];
                        tensor_read_exact(b, small.as_mut_ptr().cast::<c_void>(), small.len());
                    }
                    "read_into" => {
                        let idx = tensor_index_open(c_p.as_ptr());
                        let b = tensor_index_get(idx, c"b".as_ptr());
                        let mut small = [0u8; 4];
                        tensor_read_into(b, small.as_mut_ptr().cast::<c_void>(), small.len());
                    }
                    other => panic!("unexpected mode: {other}"),
                }
            }
            return;
        }

        let dir = make_temp_dir("corrupt");
        let data = [0u8; 28];
        write_safetensors(
            &dir.path,
            "model.safetensors",
            r#"{"b":{"dtype":"F32","shape":[4],"data_offsets":[12,28]}}"#,
            &data,
        );
        write_safetensors(
            &dir.path,
            "bad_oob.safetensors",
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            &data[..8],
        );
        write_safetensors(
            &dir.path,
            "bad_rev.safetensors",
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#,
            &data[..16],
        );
        write_safetensors(
            &dir.path,
            "bad_shape.safetensors",
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,16]}}"#,
            &data[..16],
        );
        write_safetensors(
            &dir.path,
            "bad_neg_dim.safetensors",
            r#"{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#,
            &data[..4],
        );
        write_safetensors(
            &dir.path,
            "bad_fields.safetensors",
            r#"{"a":{"dtype":"F32"}}"#,
            &data[..4],
        );
        fs::write(
            dir.path.join("bad_hdr_len.safetensors"),
            u64::MAX.to_le_bytes(),
        )
        .expect("write bad_hdr_len");

        let exe = std::env::current_exe().expect("current test binary");
        let test_name = exact_test_name("invalid_safetensors_and_short_buffers_exit_with_one");
        let cases = [
            ("missing", dir.path.clone()),
            ("read_exact", dir.path.clone()),
            ("read_into", dir.path.clone()),
            ("open_file", dir.path.join("bad_oob.safetensors")),
            ("open_file", dir.path.join("bad_rev.safetensors")),
            ("open_file", dir.path.join("bad_shape.safetensors")),
            ("open_file", dir.path.join("bad_neg_dim.safetensors")),
            ("open_file", dir.path.join("bad_fields.safetensors")),
            ("open_file", dir.path.join("bad_hdr_len.safetensors")),
        ];
        for (mode, target) in cases {
            let output = Command::new(&exe)
                .args(["--exact", &test_name, "--test-threads=1"])
                .env(MODE_ENV, mode)
                .env(PATH_ENV, &target)
                .output()
                .expect("spawn child test");
            assert_eq!(
                output.status.code(),
                Some(1),
                "mode={mode} target={} output={output:?}",
                target.display()
            );
        }
    }
}
