//! GGUF version 3 tensor directory reader for single files and split shard sets.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::mem::{offset_of, size_of};
use std::ffi::CString;

use crate::base::die_msg;

/// ggml type code for `Q2_K` (84 bytes per 256-value block).
pub const GG_Q2_K: c_int = 10;

/// ggml type code for `Q6_K` (210 bytes per 256-value block).
pub const GG_Q6_K: c_int = 14;

/// ggml type code for `IQ2_XXS` (66 bytes per 256-value block).
pub const GG_IQ2_XXS: c_int = 16;

/// ggml type code for `IQ2_XS` (74 bytes per 256-value block).
pub const GG_IQ2_XS: c_int = 17;

/// ggml type code for `IQ3_XXS` (98 bytes per 256-value block).
pub const GG_IQ3_XXS: c_int = 18;

/// ggml type code for `IQ1_S` (50 bytes per 256-value block).
pub const GG_IQ1_S: c_int = 19;

/// ggml type code for `IQ2_S` (82 bytes per 256-value block).
pub const GG_IQ2_S: c_int = 22;

/// ggml type code for `IQ1_M` (56 bytes per 256-value block).
pub const GG_IQ1_M: c_int = 29;

/// Magic header prefix of a GGUF file.
const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Supported GGUF format version number.
const GGUF_VERSION: u32 = 3;

/// Number of defined GGUF metadata value types (`0..13`).
const GGUF_TYPE_COUNT: u32 = 13;

/// GGUF metadata value tag for an unsigned 32-bit integer.
const GGUF_TYPE_UINT32: u32 = 4;

/// GGUF metadata value tag for a length-prefixed string.
const GGUF_TYPE_STRING: u32 = 8;

/// GGUF metadata value tag for a typed array.
const GGUF_TYPE_ARRAY: u32 = 9;

/// Scalar byte width for each GGUF metadata value tag (`0` for variable-length strings and arrays).
const GGUF_TYPE_SIZE: [u8; GGUF_TYPE_COUNT as usize] = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

/// Default tensor data alignment in bytes when `general.alignment` is unset.
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Initial header read buffer size in bytes (1 MiB).
const GGUF_INITIAL_BUFFER: u64 = 1u64 << 20;

/// Maximum permitted GGUF header size in bytes (256 MiB).
const GGUF_MAX_HEADER_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum nesting depth permitted for GGUF array metadata values.
const GGUF_MAX_ARRAY_DEPTH: u32 = 32;

/// Maximum tensor rank stored in `GgufTensor.ne`.
const GGUF_MAX_DIMS: u32 = 4;

/// Minimum encoded size of one tensor descriptor (name length, rank, type, and offset).
const GGUF_MIN_TENSOR_DESC_BYTES: u64 = 8 + 4 + 4 + 8;

/// Maximum path buffer length in bytes when expanding split shard names.
const GGUF_PATH_CAP: usize = 4096;

/// Digit width of the zero-padded shard index before `-of-`.
const GGUF_SHARD_DIGITS: usize = 5;

/// Separator marking a split GGUF shard name.
const GGUF_SPLIT_MARKER: &[u8] = b"-of-";

/// Number of values packed into one quantized block of each supported ggml type.
const GGUF_QUANT_BLOCK: u64 = 256;

/// Bytes per 256-value block for `Q2_K`.
const GG_Q2_K_BYTES: u64 = 84;

/// Bytes per 256-value block for `Q6_K`.
const GG_Q6_K_BYTES: u64 = 210;

/// Bytes per 256-value block for `IQ2_XXS`.
const GG_IQ2_XXS_BYTES: u64 = 66;

/// Bytes per 256-value block for `IQ2_XS`.
const GG_IQ2_XS_BYTES: u64 = 74;

/// Bytes per 256-value block for `IQ3_XXS`.
const GG_IQ3_XXS_BYTES: u64 = 98;

/// Bytes per 256-value block for `IQ1_S`.
const GG_IQ1_S_BYTES: u64 = 50;

/// Bytes per 256-value block for `IQ2_S`.
const GG_IQ2_S_BYTES: u64 = 82;

/// Bytes per 256-value block for `IQ1_M`.
const GG_IQ1_M_BYTES: u64 = 56;

/// Location, type, file length, and shape of one tensor in a GGUF file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GgufTensor {
    /// Open uncached file descriptor containing this tensor.
    pub fd: c_int,
    /// ggml tensor data type code.
    pub ggml_type: c_int,
    /// Byte offset of the tensor payload from the start of the file.
    pub off: u64,
    /// Total byte length of the containing file.
    pub file_size: u64,
    /// Tensor dimensions, fastest varying first.
    pub ne: [u64; GGUF_MAX_DIMS as usize],
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<GgufTensor>() == 56);
    assert!(offset_of!(GgufTensor, fd) == 0);
    assert!(offset_of!(GgufTensor, ggml_type) == 4);
    assert!(offset_of!(GgufTensor, off) == 8);
    assert!(offset_of!(GgufTensor, file_size) == 16);
    assert!(offset_of!(GgufTensor, ne) == 24);
};

/// Result of computing exact byte length for a tensor entry.
enum KnownTensorSize {
    /// Type code is outside the supported quantized block table.
    Unknown,
    /// Supported type whose shape is not block-aligned or overflows `u64`.
    Invalid,
    /// Valid supported quantized tensor with exact payload byte count.
    Known(u64),
}

/// Stored tensor entry with its header name and declared rank.
struct GgEntry {
    /// Raw name bytes read from the GGUF header.
    name: Vec<u8>,
    /// Tensor descriptor.
    tensor: GgufTensor,
    /// Declared dimension count (`0..=GGUF_MAX_DIMS`).
    nd: u32,
}

/// Collection of tensor descriptors added from one or more GGUF files.
///
/// Dropping this collection frees only the descriptor list; opened file descriptors remain open
/// so previously returned tensors can still read from them.
#[derive(Default)]
pub struct GgufFiles {
    /// Added tensor entries in insertion order.
    entries: Vec<GgEntry>,
}

impl GgufTensor {
    /// Returns whether `bytes` starting at `self.off` fit within `self.file_size`.
    pub fn fits(&self, bytes: u64) -> bool {
        self.off <= self.file_size && bytes <= self.file_size - self.off
    }
}

impl GgufFiles {
    /// Returns an empty GGUF tensor set.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the first added tensor whose NUL-delimited name equals `wanted`.
    pub fn find(&self, wanted: &[u8]) -> Option<GgufTensor> {
        self.entries
            .iter()
            .find(|entry| c_prefix(&entry.name) == wanted)
            .map(|entry| entry.tensor)
    }
}

/// Incremental header byte reader backed by a growing heap buffer.
struct HeaderReader {
    /// Open GGUF file descriptor.
    fd: c_int,
    /// Total file size reported by `fstat`.
    file_size: u64,
    /// Buffered header prefix bytes.
    buf: Vec<u8>,
    /// Number of valid bytes populated at the front of `buf`.
    filled: u64,
    /// Current read cursor inside the header.
    at: u64,
}

impl HeaderReader {
    /// Creates a reader positioned at byte 0 of `fd`.
    fn new(fd: c_int, file_size: u64) -> Self {
        Self {
            fd,
            file_size,
            buf: Vec::new(),
            filled: 0,
            at: 0,
        }
    }

    /// Reads and returns the next `n` header bytes, exiting on truncation, limit breach, or OOM.
    fn take_bytes(&mut self, n: u64) -> &[u8] {
        if n > self.file_size - self.at {
            die_msg("GGUF header truncated");
        }
        let need = self.at + n;
        if need > GGUF_MAX_HEADER_BYTES {
            die_msg("GGUF header exceeds limit");
        }
        let cur_cap = self.buf.len() as u64;
        if need > cur_cap {
            let mut want = if cur_cap > 0 {
                cur_cap
            } else {
                GGUF_INITIAL_BUFFER
            };
            while want < need {
                if want > GGUF_MAX_HEADER_BYTES / 2 {
                    want = GGUF_MAX_HEADER_BYTES;
                    break;
                }
                want *= 2;
            }
            let target = want.min(self.file_size).max(need) as usize;
            let extra = target - self.buf.len();
            if self.buf.try_reserve_exact(extra).is_err() {
                die_msg("out of memory reading GGUF header");
            }
            self.buf.resize(target, 0);
        }
        while self.filled < need {
            let off = self.filled as usize;
            let avail = self.buf.len() - off;
            // SAFETY: `self.buf[off..off + avail]` is valid writable memory for `pread`.
            let got = unsafe {
                libc::pread(
                    self.fd,
                    self.buf.as_mut_ptr().add(off).cast::<c_void>(),
                    avail,
                    self.filled as libc::off_t,
                )
            };
            if got < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            if got <= 0 {
                die_msg("GGUF header truncated");
            }
            self.filled += got as u64;
        }
        let start = self.at as usize;
        self.at = need;
        &self.buf[start..need as usize]
    }

    /// Reads one little-endian `u32` from the header.
    fn read_u32(&mut self) -> u32 {
        let mut raw = [0u8; size_of::<u32>()];
        raw.copy_from_slice(self.take_bytes(size_of::<u32>() as u64));
        u32::from_le_bytes(raw)
    }

    /// Reads one little-endian `u64` from the header.
    fn read_u64(&mut self) -> u64 {
        let mut raw = [0u8; size_of::<u64>()];
        raw.copy_from_slice(self.take_bytes(size_of::<u64>() as u64));
        u64::from_le_bytes(raw)
    }

    /// Reads one length-prefixed GGUF string into an owned byte vector.
    fn read_string(&mut self) -> Vec<u8> {
        let len = self.read_u64();
        let bytes = self.take_bytes(len);
        let mut out = Vec::new();
        if out.try_reserve_exact(bytes.len()).is_err() {
            die_msg(&format!("out of memory ({} bytes)", bytes.len() + 1));
        }
        out.extend_from_slice(bytes);
        out
    }

    /// Skips one metadata value of `value_type` at nesting `depth`.
    fn skip_value(&mut self, value_type: u32, depth: u32) {
        if depth >= GGUF_MAX_ARRAY_DEPTH {
            die_msg("GGUF: array nesting too deep");
        }
        if value_type == GGUF_TYPE_STRING {
            let len = self.read_u64();
            let _ = self.take_bytes(len);
        } else if value_type == GGUF_TYPE_ARRAY {
            let elem_type = self.read_u32();
            let count = self.read_u64();
            if elem_type >= GGUF_TYPE_COUNT {
                die_msg(&format!("GGUF: unknown array element type {elem_type}"));
            }
            if elem_type == GGUF_TYPE_STRING || elem_type == GGUF_TYPE_ARRAY {
                for _ in 0..count {
                    self.skip_value(elem_type, depth + 1);
                }
            } else {
                let elem_size = u64::from(GGUF_TYPE_SIZE[elem_type as usize]);
                let total = count
                    .checked_mul(elem_size)
                    .unwrap_or_else(|| die_msg("GGUF: array byte count overflow"));
                let _ = self.take_bytes(total);
            }
        } else if value_type < GGUF_TYPE_COUNT {
            let _ = self.take_bytes(u64::from(GGUF_TYPE_SIZE[value_type as usize]));
        } else {
            die_msg(&format!("GGUF: unknown value type {value_type}"));
        }
    }
}

/// Returns the prefix of `bytes` preceding the first NUL byte.
fn c_prefix(bytes: &[u8]) -> &[u8] {
    match bytes.iter().position(|&b| b == 0) {
        Some(pos) => &bytes[..pos],
        None => bytes,
    }
}

/// Returns bytes per 256-value block for a supported quantized ggml type, or `0` otherwise.
const fn gguf_block_bytes(ggml_type: c_int) -> u64 {
    match ggml_type {
        GG_Q2_K => GG_Q2_K_BYTES,
        GG_Q6_K => GG_Q6_K_BYTES,
        GG_IQ2_XXS => GG_IQ2_XXS_BYTES,
        GG_IQ2_XS => GG_IQ2_XS_BYTES,
        GG_IQ3_XXS => GG_IQ3_XXS_BYTES,
        GG_IQ1_S => GG_IQ1_S_BYTES,
        GG_IQ2_S => GG_IQ2_S_BYTES,
        GG_IQ1_M => GG_IQ1_M_BYTES,
        _ => 0,
    }
}

/// Computes the exact payload byte length for a supported 256-element block quantized tensor.
fn gguf_known_tensor_bytes(entry: &GgEntry) -> KnownTensorSize {
    let block_bytes = gguf_block_bytes(entry.tensor.ggml_type);
    if block_bytes == 0 {
        return KnownTensorSize::Unknown;
    }
    if entry.nd == 0 {
        return KnownTensorSize::Known(0);
    }
    if !entry.tensor.ne[0].is_multiple_of(GGUF_QUANT_BLOCK) {
        return KnownTensorSize::Invalid;
    }
    let mut blocks = entry.tensor.ne[0] / GGUF_QUANT_BLOCK;
    for &dim in &entry.tensor.ne[1..entry.nd as usize] {
        let Some(next) = blocks.checked_mul(dim) else {
            return KnownTensorSize::Invalid;
        };
        blocks = next;
    }
    match blocks.checked_mul(block_bytes) {
        Some(bytes) => KnownTensorSize::Known(bytes),
        None => KnownTensorSize::Invalid,
    }
}

/// Opens `path`, validates its GGUF version 3 header, appends its tensors, and sets `F_NOCACHE`.
fn add_file(files: &mut GgufFiles, path: &CStr) {
    let path_str = path.to_string_lossy();
    // SAFETY: `path` is a valid NUL-terminated path string.
    let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY) };
    if fd < 0 {
        die_msg(&format!("cannot open {path_str}"));
    }
    // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize.
    let mut st: libc::stat = unsafe { core::mem::zeroed() };
    // SAFETY: `fd` is open and `st` is writable.
    let stat_ok = unsafe { libc::fstat(fd, &raw mut st) == 0 };
    if !stat_ok || (st.st_mode & libc::S_IFMT) != libc::S_IFREG || st.st_size < 0 {
        die_msg(&format!("cannot inspect {path_str}"));
    }
    let file_size = st.st_size as u64;
    let mut reader = HeaderReader::new(fd, file_size);
    if reader.take_bytes(GGUF_MAGIC.len() as u64) != GGUF_MAGIC || reader.read_u32() != GGUF_VERSION
    {
        die_msg(&format!("{path_str}: not a GGUF file of version 3"));
    }
    let nt = reader.read_u64();
    let nkv = reader.read_u64();
    let mut align = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..nkv {
        let key = reader.read_string();
        let value_type = reader.read_u32();
        if c_prefix(&key) == b"general.alignment" && value_type == GGUF_TYPE_UINT32 {
            align = u64::from(reader.read_u32());
            if align == 0 || !align.is_power_of_two() {
                die_msg(&format!("{path_str}: invalid GGUF alignment {align}"));
            }
        } else {
            reader.skip_value(value_type, 0);
        }
    }

    let max_tensors = (reader.file_size - reader.at) / GGUF_MIN_TENSOR_DESC_BYTES;
    let remaining_slots = (c_int::MAX as usize).saturating_sub(files.entries.len()) as u64;
    if nt > max_tensors || nt > remaining_slots {
        die_msg(&format!("{path_str}: invalid tensor count {nt}"));
    }
    if nt > 0 && files.entries.try_reserve(nt as usize).is_err() {
        die_msg(&format!("out of memory for the tensors of {path_str}"));
    }

    let first_index = files.entries.len();
    for _ in 0..nt {
        let name = reader.read_string();
        let nd = reader.read_u32();
        if nd > GGUF_MAX_DIMS {
            let label = String::from_utf8_lossy(c_prefix(&name));
            die_msg(&format!("{path_str}: tensor {label} has invalid rank {nd}"));
        }
        let mut ne = [0u64; GGUF_MAX_DIMS as usize];
        for dim in &mut ne[..nd as usize] {
            *dim = reader.read_u64();
        }
        let ggml_type = reader.read_u32() as c_int;
        let off = reader.read_u64();
        files.entries.push(GgEntry {
            name,
            tensor: GgufTensor {
                fd,
                ggml_type,
                off,
                file_size,
                ne,
            },
            nd,
        });
    }

    if nt > 0 {
        let rem = reader.at % align;
        let pad = if rem != 0 { align - rem } else { 0 };
        let Some(data) = reader
            .at
            .checked_add(pad)
            .filter(|&d| d <= reader.file_size)
        else {
            die_msg(&format!(
                "{path_str}: GGUF data section starts past end of file"
            ));
        };
        let data_bytes = reader.file_size - data;
        for entry in &mut files.entries[first_index..] {
            if entry.tensor.off > data_bytes {
                let label = String::from_utf8_lossy(c_prefix(&entry.name));
                die_msg(&format!(
                    "{path_str}: tensor {label} offset past end of file"
                ));
            }
            match gguf_known_tensor_bytes(entry) {
                KnownTensorSize::Unknown => {}
                KnownTensorSize::Invalid => {
                    let label = String::from_utf8_lossy(c_prefix(&entry.name));
                    die_msg(&format!(
                        "{path_str}: tensor {label} has invalid quantized shape"
                    ));
                }
                KnownTensorSize::Known(tensor_bytes) => {
                    if tensor_bytes > data_bytes - entry.tensor.off {
                        let label = String::from_utf8_lossy(c_prefix(&entry.name));
                        die_msg(&format!(
                            "{path_str}: tensor {label} extends past end of file"
                        ));
                    }
                }
            }
            entry.tensor.off += data;
        }
    }
    drop(reader);
    // SAFETY: `fd` is a valid open file descriptor.
    unsafe {
        libc::fcntl(fd, libc::F_NOCACHE, 1);
    }
}

/// Allocates and returns an empty `GgufFiles` tensor set.
pub extern "C" fn gguf_files_new() -> *mut GgufFiles {
    Box::into_raw(Box::new(GgufFiles::new()))
}

/// Adds tensors from `path`, or from every readable shard in the split set `path` names.
///
/// # Safety
/// `files` must point to a live `GgufFiles` instance and `path` must be a valid NUL-terminated string.
pub unsafe extern "C" fn gguf_files_add(files: *mut GgufFiles, path: *const c_char) {
    // SAFETY: Caller passes valid pointers for `files` and `path`.
    let (files, c_path) = unsafe { (&mut *files, CStr::from_ptr(path)) };
    let bytes = c_path.to_bytes();
    let of_pos = bytes
        .windows(GGUF_SPLIT_MARKER.len())
        .position(|w| w == GGUF_SPLIT_MARKER);
    let shard_count = match of_pos {
        Some(pos) => {
            // SAFETY: `pos + GGUF_SPLIT_MARKER.len()` stays within the NUL-terminated `path`.
            unsafe { libc::atoi(path.add(pos + GGUF_SPLIT_MARKER.len())) }
        }
        None => 0,
    };
    let Some(pos) = of_pos.filter(|&p| p >= GGUF_SHARD_DIGITS && shard_count > 0) else {
        add_file(files, c_path);
        return;
    };
    let prefix = &bytes[..pos - GGUF_SHARD_DIGITS];
    let suffix = &bytes[pos..];
    for shard in 1..=shard_count {
        let digits = format!("{shard:05}");
        let total_len = prefix.len() + digits.len() + suffix.len();
        if total_len >= GGUF_PATH_CAP {
            die_msg("GGUF shard path too long");
        }
        let mut candidate = Vec::with_capacity(total_len + 1);
        candidate.extend_from_slice(prefix);
        candidate.extend_from_slice(digits.as_bytes());
        candidate.extend_from_slice(suffix);
        let Ok(c_candidate) = CString::new(candidate) else {
            continue;
        };
        // SAFETY: `c_candidate` is a valid NUL-terminated path string.
        if unsafe { libc::access(c_candidate.as_ptr(), libc::R_OK) } == 0 {
            add_file(files, &c_candidate);
        }
    }
}

/// Finds the first added tensor named `name`, writes it to `*t`, and returns `1`, or `0` if absent.
///
/// # Safety
/// `files` must point to a live `GgufFiles`, `name` must be a valid NUL-terminated string, and `t`
/// must be writable when a matching tensor exists.
pub unsafe extern "C" fn gguf_files_find(
    files: *const GgufFiles,
    name: *const c_char,
    t: *mut GgufTensor,
) -> c_int {
    // SAFETY: Caller passes valid `files` and NUL-terminated `name`.
    let (files, wanted) = unsafe { (&*files, CStr::from_ptr(name).to_bytes()) };
    if let Some(found) = files.find(wanted) {
        // SAFETY: Caller provides a writable output descriptor `t`.
        unsafe {
            *t = found;
        }
        return 1;
    }
    0
}

/// Returns `1` when `bytes` starting at `t.off` fit within `t.file_size`, or `0` otherwise.
///
/// # Safety
/// `t` must be null or point to a valid `GgufTensor`.
pub unsafe extern "C" fn gguf_tensor_fits(t: *const GgufTensor, bytes: u64) -> c_int {
    if t.is_null() {
        return 0;
    }
    // SAFETY: Non-null pointer validated above; caller guarantees it points to a `GgufTensor`.
    c_int::from(unsafe { (&*t).fits(bytes) })
}

/// Frees `files` while leaving its opened shard file descriptors open.
///
/// # Safety
/// `files` must be null or a pointer previously returned by `gguf_files_new`.
pub unsafe extern "C" fn gguf_files_free(files: *mut GgufFiles) {
    if !files.is_null() {
        // SAFETY: Reclaims the allocation created in `gguf_files_new`.
        unsafe {
            drop(Box::from_raw(files));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// Custom alignment written into synthetic test GGUF files.
    const TEST_ALIGNMENT: u64 = 64;
    /// Relative payload offset written into synthetic test GGUF files.
    const TEST_TENSOR_OFFSET: u64 = 128;
    /// Second dimension of synthetic test GGUF tensors.
    const TEST_ROWS: u64 = 3;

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
        let path =
            std::env::temp_dir().join(format!("eremite-gguf-test-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create gguf temp dir");
        TempDir { path }
    }

    /// Returns the full unit-test name passed to `--exact` for child re-execution.
    fn exact_test_name(name: &str) -> String {
        let prefix = module_path!().split_once("::").map_or("", |(_, rest)| rest);
        format!("{prefix}::{name}")
    }

    /// Appends a little-endian `u32` to `out`.
    fn put_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a little-endian `u64` to `out`.
    fn put_u64(out: &mut Vec<u8>, v: u64) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a length-prefixed UTF-8 string to `out`.
    fn put_string(out: &mut Vec<u8>, text: &str) {
        put_u64(out, text.len() as u64);
        out.extend_from_slice(text.as_bytes());
    }

    /// Writes a synthetic version 3 GGUF file with 64-byte alignment and one `256 x 3` tensor.
    fn write_gguf(dir: &Path, file: &str, name: &str, ggml_type: c_int) {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        put_u32(&mut buf, GGUF_VERSION);
        put_u64(&mut buf, 1);
        put_u64(&mut buf, 3);
        put_string(&mut buf, "general.name");
        put_u32(&mut buf, GGUF_TYPE_STRING);
        put_string(&mut buf, "a test");
        put_string(&mut buf, "general.list");
        put_u32(&mut buf, GGUF_TYPE_ARRAY);
        put_u32(&mut buf, GGUF_TYPE_UINT32);
        put_u64(&mut buf, 3);
        for i in 0..3u32 {
            put_u32(&mut buf, i);
        }
        put_string(&mut buf, "general.alignment");
        put_u32(&mut buf, GGUF_TYPE_UINT32);
        put_u32(&mut buf, TEST_ALIGNMENT as u32);
        put_string(&mut buf, name);
        put_u32(&mut buf, 2);
        put_u64(&mut buf, GGUF_QUANT_BLOCK);
        put_u64(&mut buf, TEST_ROWS);
        put_u32(&mut buf, ggml_type as u32);
        put_u64(&mut buf, TEST_TENSOR_OFFSET);
        let block_bytes = gguf_block_bytes(ggml_type);
        let aligned = (buf.len() as u64).div_ceil(TEST_ALIGNMENT) * TEST_ALIGNMENT;
        let total = (aligned + TEST_TENSOR_OFFSET + TEST_ROWS * block_bytes) as usize;
        buf.resize(total, 0);
        fs::write(dir.join(file), &buf).expect("write gguf test file");
    }

    /// Computes the aligned start offset of the tensor data section for `name`.
    fn data_start(name: &str) -> u64 {
        let mut header = 4 + 4 + 8 + 8;
        header += 8 + "general.name".len() + 4 + 8 + "a test".len();
        header += 8 + "general.list".len() + 4 + 4 + 8 + 3 * 4;
        header += 8 + "general.alignment".len() + 4 + 4;
        header += 8 + name.len() + 4 + 2 * 8 + 4 + 8;
        (header as u64).div_ceil(TEST_ALIGNMENT) * TEST_ALIGNMENT
    }

    /// Converts a filesystem path into a NUL-terminated `CString`.
    fn c_path(path: &Path) -> CString {
        CString::new(path.to_str().expect("utf-8 path")).expect("cstr path")
    }

    #[test]
    fn reads_single_split_and_metadata_only_files_and_keeps_fds_open() {
        let dir = make_temp_dir("valid");
        write_gguf(
            &dir.path,
            "single.gguf",
            "blk.0.ffn_up_exps.weight",
            GG_IQ2_XXS,
        );
        write_gguf(&dir.path, "set-00001-of-00003.gguf", "first", GG_IQ1_M);
        write_gguf(&dir.path, "set-00003-of-00003.gguf", "third", GG_Q2_K);

        let single_path = c_path(&dir.path.join("single.gguf"));
        let set_path = c_path(&dir.path.join("set-00001-of-00003.gguf"));
        // SAFETY: Valid `GgufFiles` handles, NUL-terminated paths, and writable outputs.
        unsafe {
            let files = gguf_files_new();
            gguf_files_add(files, single_path.as_ptr());
            let mut t = GgufTensor::default();
            assert_eq!(
                gguf_files_find(files, c"blk.0.ffn_up_exps.weight".as_ptr(), &raw mut t),
                1
            );
            assert_eq!(t.ggml_type, GG_IQ2_XXS);
            assert_eq!(t.ne[0], GGUF_QUANT_BLOCK);
            assert_eq!(t.ne[1], TEST_ROWS);
            assert_eq!(t.ne[2], 0);
            assert_eq!(
                gguf_tensor_fits(&raw const t, TEST_ROWS * GG_IQ2_XXS_BYTES),
                1
            );
            assert_eq!(
                gguf_tensor_fits(&raw const t, TEST_ROWS * GG_IQ2_XXS_BYTES + 1),
                0
            );
            assert_eq!(gguf_tensor_fits(core::ptr::null(), 0), 0);
            assert_eq!(
                t.off,
                data_start("blk.0.ffn_up_exps.weight") + TEST_TENSOR_OFFSET
            );
            assert_eq!(gguf_files_find(files, c"missing".as_ptr(), &raw mut t), 0);
            let single_fd = t.fd;

            gguf_files_add(files, set_path.as_ptr());
            let mut first = GgufTensor::default();
            let mut third = GgufTensor::default();
            assert_eq!(gguf_files_find(files, c"first".as_ptr(), &raw mut first), 1);
            assert_eq!(gguf_files_find(files, c"third".as_ptr(), &raw mut third), 1);
            assert_eq!(first.ggml_type, GG_IQ1_M);
            assert_eq!(third.ggml_type, GG_Q2_K);
            assert_ne!(first.fd, third.fd);
            assert_eq!(third.off, data_start("third") + TEST_TENSOR_OFFSET);
            assert_eq!(
                gguf_files_find(files, c"blk.0.ffn_up_exps.weight".as_ptr(), &raw mut t),
                1
            );

            let other = gguf_files_new();
            gguf_files_add(other, single_path.as_ptr());
            let mut other_t = GgufTensor::default();
            assert_eq!(
                gguf_files_find(
                    other,
                    c"blk.0.ffn_up_exps.weight".as_ptr(),
                    &raw mut other_t
                ),
                1
            );
            assert_eq!(gguf_files_find(other, c"first".as_ptr(), &raw mut t), 0);
            gguf_files_free(other);
            gguf_files_free(files);
            assert_ne!(libc::fcntl(third.fd, libc::F_GETFD), -1);

            libc::close(single_fd);
            libc::close(first.fd);
            libc::close(third.fd);
            libc::close(other_t.fd);
        }

        let mut meta_buf = Vec::new();
        meta_buf.extend_from_slice(GGUF_MAGIC);
        put_u32(&mut meta_buf, GGUF_VERSION);
        put_u64(&mut meta_buf, 0);
        put_u64(&mut meta_buf, 1);
        put_string(&mut meta_buf, "general.name");
        put_u32(&mut meta_buf, GGUF_TYPE_STRING);
        put_string(&mut meta_buf, "meta");
        assert!(
            !meta_buf
                .len()
                .is_multiple_of(GGUF_DEFAULT_ALIGNMENT as usize)
        );
        let meta_file = dir.path.join("meta_only.gguf");
        fs::write(&meta_file, &meta_buf).expect("write metadata-only gguf");
        let meta_c = c_path(&meta_file);
        // SAFETY: Valid `GgufFiles` handle and path.
        unsafe {
            let meta = gguf_files_new();
            gguf_files_add(meta, meta_c.as_ptr());
            let mut t = GgufTensor::default();
            assert_eq!(gguf_files_find(meta, c"anything".as_ptr(), &raw mut t), 0);
            gguf_files_free(meta);
        }
    }

    #[test]
    fn corrupt_gguf_files_exit_with_one() {
        const PATH_ENV: &str = "EREMITE_TEST_GGUF_BAD_PATH";
        if let Ok(path) = std::env::var(PATH_ENV) {
            let c_p = CString::new(path).expect("cstr path");
            // SAFETY: Child process tests fatal validation errors on corrupt input files.
            unsafe {
                let files = gguf_files_new();
                gguf_files_add(files, c_p.as_ptr());
                gguf_files_free(files);
            }
            return;
        }

        let dir = make_temp_dir("corrupt");
        fs::write(dir.path.join("not.gguf"), b"GGML....").expect("write not.gguf");

        let mut bad_arr = Vec::new();
        bad_arr.extend_from_slice(GGUF_MAGIC);
        put_u32(&mut bad_arr, GGUF_VERSION);
        put_u64(&mut bad_arr, 0);
        put_u64(&mut bad_arr, 1);
        put_string(&mut bad_arr, "bad.array");
        put_u32(&mut bad_arr, GGUF_TYPE_ARRAY);
        put_u32(&mut bad_arr, 9999);
        put_u64(&mut bad_arr, 1);
        put_u64(&mut bad_arr, 0);
        fs::write(dir.path.join("bad_arr_type.gguf"), &bad_arr).expect("write bad_arr_type");

        let mut bad_align = Vec::new();
        bad_align.extend_from_slice(GGUF_MAGIC);
        put_u32(&mut bad_align, GGUF_VERSION);
        put_u64(&mut bad_align, 0);
        put_u64(&mut bad_align, 1);
        put_string(&mut bad_align, "general.alignment");
        put_u32(&mut bad_align, GGUF_TYPE_UINT32);
        put_u32(&mut bad_align, 0);
        fs::write(dir.path.join("bad_align.gguf"), &bad_align).expect("write bad_align");

        let mut bad_off = Vec::new();
        bad_off.extend_from_slice(GGUF_MAGIC);
        put_u32(&mut bad_off, GGUF_VERSION);
        put_u64(&mut bad_off, 1);
        put_u64(&mut bad_off, 0);
        put_string(&mut bad_off, "t");
        put_u32(&mut bad_off, 1);
        put_u64(&mut bad_off, 4);
        put_u32(&mut bad_off, GG_Q2_K as u32);
        put_u64(&mut bad_off, 1_000_000);
        let aligned = bad_off.len().div_ceil(GGUF_DEFAULT_ALIGNMENT as usize)
            * GGUF_DEFAULT_ALIGNMENT as usize;
        bad_off.resize(aligned, 0);
        fs::write(dir.path.join("bad_off.gguf"), &bad_off).expect("write bad_off");

        let mut trunc = Vec::new();
        trunc.extend_from_slice(GGUF_MAGIC);
        put_u32(&mut trunc, GGUF_VERSION);
        put_u64(&mut trunc, 1);
        put_u64(&mut trunc, 0);
        put_string(&mut trunc, "trunc");
        put_u32(&mut trunc, 2);
        put_u64(&mut trunc, GGUF_QUANT_BLOCK);
        put_u64(&mut trunc, 4);
        put_u32(&mut trunc, GG_IQ1_M as u32);
        put_u64(&mut trunc, 0);
        let trunc_aligned =
            trunc.len().div_ceil(GGUF_DEFAULT_ALIGNMENT as usize) * GGUF_DEFAULT_ALIGNMENT as usize;
        trunc.resize(trunc_aligned + 100, 0);
        fs::write(dir.path.join("trunc_tensor.gguf"), &trunc).expect("write trunc_tensor");

        let mut bad_str = Vec::new();
        bad_str.extend_from_slice(GGUF_MAGIC);
        put_u32(&mut bad_str, GGUF_VERSION);
        put_u64(&mut bad_str, 0);
        put_u64(&mut bad_str, 1);
        put_u64(&mut bad_str, u64::MAX);
        fs::write(dir.path.join("bad_strlen.gguf"), &bad_str).expect("write bad_strlen");

        let exe = std::env::current_exe().expect("current test binary");
        let test_name = exact_test_name("corrupt_gguf_files_exit_with_one");
        for file in [
            "not.gguf",
            "bad_arr_type.gguf",
            "bad_align.gguf",
            "bad_off.gguf",
            "trunc_tensor.gguf",
            "bad_strlen.gguf",
        ] {
            let output = Command::new(&exe)
                .args(["--exact", &test_name, "--test-threads=1"])
                .env(PATH_ENV, dir.path.join(file))
                .output()
                .expect("spawn child test");
            assert_eq!(
                output.status.code(),
                Some(1),
                "file={file} output={output:?}"
            );
        }
    }
}
