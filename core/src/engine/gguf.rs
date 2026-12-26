//! GGUF version 3 tensor directory reader for single files and split shard sets.

use core::ffi::{CStr, c_int, c_void};
use core::mem::{offset_of, size_of};
use std::ffi::{CString, OsStr};
use std::fs::File;
use std::os::fd::{AsRawFd, IntoRawFd};
use std::os::unix::{ffi::OsStrExt, fs::OpenOptionsExt};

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

/// ggml type code for `IQ3_S` (110 bytes per 256-value block).
pub const GG_IQ3_S: c_int = 21;

/// ggml type code for `IQ1_M` (56 bytes per 256-value block).
pub const GG_IQ1_M: c_int = 29;

/// ggml type code for `MXFP4` (17 bytes per 32-value block, 136 per 256 values).
pub const GG_MXFP4: c_int = 39;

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

/// Bytes per 256-value block for `IQ3_S`.
const GG_IQ3_S_BYTES: u64 = 110;

/// Bytes per 256-value block for `IQ1_M`.
const GG_IQ1_M_BYTES: u64 = 56;

/// MXFP4 stores one scale and 16 packed bytes for every 32 elements.
const GG_MXFP4_BLOCK: u64 = 32;
/// Bytes in one MXFP4 block.
const GG_MXFP4_BYTES: u64 = 17;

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
/// Rust owns the files until the engine takes the descriptors it keeps reading.
#[derive(Default)]
pub struct GgufFiles {
    /// Added tensor entries in insertion order.
    entries: Vec<GgEntry>,
    /// Open tensor files, automatically closed on failure or after a validation pass.
    files: Vec<File>,
}

impl GgufTensor {
    /// Returns whether `bytes` starting at `self.off` fit within `self.file_size`.
    pub fn fits(&self, bytes: u64) -> bool {
        self.off <= self.file_size && bytes <= self.file_size - self.off
    }
}

impl GgufFiles {
    /// Reads a file or a split set without terminating the caller on a bad header.
    pub fn open(path: &CStr) -> Result<Self, String> {
        let mut files = Self::default();
        files.add(path)?;
        Ok(files)
    }

    /// Scans all readable siblings, allowing absent shards with unused tensors.
    fn add(&mut self, path: &CStr) -> Result<(), String> {
        let Some(shards) = split_shards(path) else {
            return add_file(self, path);
        };
        if path.to_bytes().len() >= GGUF_PATH_CAP {
            return Err("GGUF shard path too long".into());
        }
        for shard in shards {
            // SAFETY: The candidate path is a live NUL-terminated string.
            if unsafe { libc::access(shard.as_ptr(), libc::R_OK) } == 0 {
                add_file(self, &shard)?;
            }
        }
        Ok(())
    }

    /// Transfers selected descriptors to long-lived tensor spans and closes the rest.
    pub(crate) fn keep_descriptors(self, used: impl Fn(c_int) -> bool) {
        for file in self.files {
            if used(file.as_raw_fd()) {
                let _ = file.into_raw_fd();
            }
        }
    }

    /// Returns the first exact name match. Its file descriptor belongs to this set.
    pub fn find(&self, wanted: &[u8]) -> Option<GgufTensor> {
        self.entries
            .iter()
            .find(|entry| entry.name.as_slice() == wanted)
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

    /// Reads and returns the next `n` header bytes, reporting truncation, limit breach, or OOM.
    fn take_bytes(&mut self, n: u64) -> Result<&[u8], String> {
        if n > self.file_size - self.at {
            return Err("GGUF header truncated".into());
        }
        let need = self.at + n;
        if need > GGUF_MAX_HEADER_BYTES {
            return Err("GGUF header exceeds limit".into());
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
                return Err("out of memory reading GGUF header".into());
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
                return Err("GGUF header truncated".into());
            }
            self.filled += got as u64;
        }
        let start = self.at as usize;
        self.at = need;
        Ok(&self.buf[start..need as usize])
    }

    /// Reads one little-endian `u32` from the header.
    fn read_u32(&mut self) -> Result<u32, String> {
        let mut raw = [0u8; size_of::<u32>()];
        raw.copy_from_slice(self.take_bytes(size_of::<u32>() as u64)?);
        Ok(u32::from_le_bytes(raw))
    }

    /// Reads one little-endian `u64` from the header.
    fn read_u64(&mut self) -> Result<u64, String> {
        let mut raw = [0u8; size_of::<u64>()];
        raw.copy_from_slice(self.take_bytes(size_of::<u64>() as u64)?);
        Ok(u64::from_le_bytes(raw))
    }

    /// Reads one length-prefixed GGUF string into an owned byte vector.
    fn read_string(&mut self) -> Result<Vec<u8>, String> {
        let len = self.read_u64()?;
        let bytes = self.take_bytes(len)?;
        let mut out = Vec::new();
        if out.try_reserve_exact(bytes.len()).is_err() {
            return Err(format!("out of memory ({} bytes)", bytes.len()));
        }
        out.extend_from_slice(bytes);
        Ok(out)
    }

    /// Skips one metadata value of `value_type` at nesting `depth`.
    fn skip_value(&mut self, value_type: u32, depth: u32) -> Result<(), String> {
        if depth >= GGUF_MAX_ARRAY_DEPTH {
            return Err("GGUF: array nesting too deep".into());
        }
        if value_type == GGUF_TYPE_STRING {
            let len = self.read_u64()?;
            let _ = self.take_bytes(len)?;
        } else if value_type == GGUF_TYPE_ARRAY {
            let elem_type = self.read_u32()?;
            let count = self.read_u64()?;
            if elem_type >= GGUF_TYPE_COUNT {
                return Err(format!("GGUF: unknown array element type {elem_type}"));
            }
            if elem_type == GGUF_TYPE_STRING || elem_type == GGUF_TYPE_ARRAY {
                for _ in 0..count {
                    self.skip_value(elem_type, depth + 1)?;
                }
            } else {
                let elem_size = u64::from(GGUF_TYPE_SIZE[elem_type as usize]);
                let total = count
                    .checked_mul(elem_size)
                    .ok_or("GGUF: array byte count overflow")?;
                let _ = self.take_bytes(total)?;
            }
        } else if value_type < GGUF_TYPE_COUNT {
            let _ = self.take_bytes(u64::from(GGUF_TYPE_SIZE[value_type as usize]))?;
        } else {
            return Err(format!("GGUF: unknown value type {value_type}"));
        }
        Ok(())
    }
}

/// Returns the element and byte counts of one supported GGUF block.
const fn quant_block(ggml_type: c_int) -> Option<(u64, u64)> {
    let bytes = match ggml_type {
        GG_Q2_K => GG_Q2_K_BYTES,
        GG_Q6_K => GG_Q6_K_BYTES,
        GG_IQ2_XXS => GG_IQ2_XXS_BYTES,
        GG_IQ2_XS => GG_IQ2_XS_BYTES,
        GG_IQ3_XXS => GG_IQ3_XXS_BYTES,
        GG_IQ1_S => GG_IQ1_S_BYTES,
        GG_IQ3_S => GG_IQ3_S_BYTES,
        GG_IQ2_S => GG_IQ2_S_BYTES,
        GG_IQ1_M => GG_IQ1_M_BYTES,
        GG_MXFP4 => return Some((GG_MXFP4_BLOCK, GG_MXFP4_BYTES)),
        _ => return None,
    };
    Some((GGUF_QUANT_BLOCK, bytes))
}

/// Returns the byte count for one supported matrix, including block scales.
pub(crate) fn matrix_bytes(ggml_type: c_int, columns: u64, rows: u64) -> Option<u64> {
    match quantized_bytes(ggml_type, &[columns, rows]) {
        KnownTensorSize::Known(bytes) => Some(bytes),
        KnownTensorSize::Unknown | KnownTensorSize::Invalid => None,
    }
}

/// GGUF blocks run along the innermost dimension and cannot cross rows.
fn quantized_bytes(ggml_type: c_int, shape: &[u64]) -> KnownTensorSize {
    let Some((width, bytes)) = quant_block(ggml_type) else {
        return KnownTensorSize::Unknown;
    };
    let Some((&columns, rows)) = shape.split_first() else {
        return KnownTensorSize::Known(0);
    };
    if !columns.is_multiple_of(width) {
        return KnownTensorSize::Invalid;
    }
    match rows
        .iter()
        .copied()
        .chain([bytes])
        .try_fold(columns / width, u64::checked_mul)
    {
        Some(size) => KnownTensorSize::Known(size),
        None => KnownTensorSize::Invalid,
    }
}

/// Opens `path`, validates its GGUF version 3 header, appends its tensors, and sets `F_NOCACHE`.
fn add_file(files: &mut GgufFiles, path: &CStr) -> Result<(), String> {
    let path_str = path.to_string_lossy();
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(OsStr::from_bytes(path.to_bytes()))
        .map_err(|e| format!("cannot open {path_str}: {e}"))?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("cannot inspect {path_str}: {e}"))?;
    if !metadata.is_file() {
        return Err(format!("{path_str} is not a regular file"));
    }
    let fd = file.as_raw_fd();
    let file_size = metadata.len();
    let mut reader = HeaderReader::new(fd, file_size);
    if reader.take_bytes(GGUF_MAGIC.len() as u64)? != GGUF_MAGIC
        || reader.read_u32()? != GGUF_VERSION
    {
        return Err(format!("{path_str}: not a GGUF file of version 3"));
    }
    let nt = reader.read_u64()?;
    let nkv = reader.read_u64()?;
    let mut align = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..nkv {
        let key = reader.read_string()?;
        let value_type = reader.read_u32()?;
        if key == b"general.alignment" && value_type == GGUF_TYPE_UINT32 {
            align = u64::from(reader.read_u32()?);
            if align == 0 || !align.is_power_of_two() {
                return Err(format!("{path_str}: invalid GGUF alignment {align}"));
            }
        } else {
            reader.skip_value(value_type, 0)?;
        }
    }

    let max_tensors =
        (reader.file_size.min(GGUF_MAX_HEADER_BYTES) - reader.at) / GGUF_MIN_TENSOR_DESC_BYTES;
    let remaining_slots = (c_int::MAX as usize).saturating_sub(files.entries.len()) as u64;
    if nt > max_tensors || nt > remaining_slots {
        return Err(format!("{path_str}: invalid tensor count {nt}"));
    }
    if nt > 0 && files.entries.try_reserve(nt as usize).is_err() {
        return Err(format!("out of memory for the tensors of {path_str}"));
    }

    let first_index = files.entries.len();
    for _ in 0..nt {
        let name = reader.read_string()?;
        let nd = reader.read_u32()?;
        if nd > GGUF_MAX_DIMS {
            let label = String::from_utf8_lossy(&name);
            return Err(format!("{path_str}: tensor {label} has invalid rank {nd}"));
        }
        let mut ne = [0u64; GGUF_MAX_DIMS as usize];
        for dim in &mut ne[..nd as usize] {
            *dim = reader.read_u64()?;
        }
        let ggml_type = reader.read_u32()? as c_int;
        let off = reader.read_u64()?;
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
            return Err(format!(
                "{path_str}: GGUF data section starts past end of file"
            ));
        };
        let data_bytes = reader.file_size - data;
        for entry in &mut files.entries[first_index..] {
            if !entry.tensor.off.is_multiple_of(align) {
                let label = String::from_utf8_lossy(&entry.name);
                return Err(format!(
                    "{path_str}: tensor {label} offset violates {align}-byte alignment"
                ));
            }
            if entry.tensor.off > data_bytes {
                let label = String::from_utf8_lossy(&entry.name);
                return Err(format!(
                    "{path_str}: tensor {label} offset past end of file"
                ));
            }
            match quantized_bytes(
                entry.tensor.ggml_type,
                &entry.tensor.ne[..entry.nd as usize],
            ) {
                KnownTensorSize::Unknown => {}
                KnownTensorSize::Invalid => {
                    let label = String::from_utf8_lossy(&entry.name);
                    return Err(format!(
                        "{path_str}: tensor {label} has invalid quantized shape"
                    ));
                }
                KnownTensorSize::Known(tensor_bytes) => {
                    if tensor_bytes > data_bytes - entry.tensor.off {
                        let label = String::from_utf8_lossy(&entry.name);
                        return Err(format!(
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
    if nt != 0 {
        files.files.push(file);
    }
    Ok(())
}

/// Parses a positive, fixed-width GGUF shard number.
fn shard_number(bytes: &[u8]) -> Option<u32> {
    if bytes.len() != GGUF_SHARD_DIGITS || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let number = bytes.iter().fold(0, |n, b| n * 10 + u32::from(b - b'0'));
    (number > 0).then_some(number)
}

/// Expands only a complete, in-range shard suffix. Other paths name a single file.
pub(super) fn split_shards(path: &CStr) -> Option<impl Iterator<Item = CString> + '_> {
    let bytes = path.to_bytes();
    let mut parts = bytes.strip_suffix(b".gguf")?.rsplitn(4, |&b| b == b'-');
    let total = shard_number(parts.next()?)?;
    if parts.next()? != b"of" {
        return None;
    }
    let index = shard_number(parts.next()?)?;
    let stem = parts.next()?;
    if index > total || stem.is_empty() || stem.ends_with(b"/") {
        return None;
    }
    Some((1..=total).map(move |shard| {
        let mut candidate = bytes.to_vec();
        let start = stem.len() + 1;
        candidate[start..start + GGUF_SHARD_DIGITS]
            .copy_from_slice(format!("{shard:0GGUF_SHARD_DIGITS$}").as_bytes());
        CString::new(candidate).expect("only ASCII digits replace bytes of a C string")
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};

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
        let (width, block_bytes) = quant_block(ggml_type).expect("supported test format");
        put_u64(&mut buf, width);
        put_u64(&mut buf, TEST_ROWS);
        put_u32(&mut buf, ggml_type as u32);
        put_u64(&mut buf, TEST_TENSOR_OFFSET);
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

    /// Only canonical suffixes after a nonempty filename select sibling files.
    #[test]
    fn split_shards_require_complete_positive_numbers() {
        for literal in [
            c"mixture-of-2.gguf",
            c"x-00000-of-00003.gguf",
            c"x-00001-of-00000.gguf",
            c"x-00001-of-000003.gguf",
            c"x-00001-of-00002.gguf.bak",
            c"x/-00001-of-00002.gguf",
        ] {
            assert!(split_shards(literal).is_none(), "{literal:?}");
        }
        let shards: Vec<_> = split_shards(c"\xff-of-2/model-of-4-00002-of-00002.gguf")
            .unwrap()
            .collect();
        assert_eq!(shards.len(), 2);
        assert_eq!(
            shards[0].as_c_str(),
            c"\xff-of-2/model-of-4-00001-of-00002.gguf"
        );
        assert_eq!(
            shards[1].as_c_str(),
            c"\xff-of-2/model-of-4-00002-of-00002.gguf"
        );
    }

    /// MXFP4 has 32 codes per block even in a tensor narrower than an expert row.
    #[test]
    fn mxfp4_blocks_use_their_native_width() {
        assert_eq!(matrix_bytes(GG_MXFP4, 32, 3), Some(51));
        assert_eq!(matrix_bytes(GG_MXFP4, 31, 3), None);
        assert_eq!(matrix_bytes(GG_MXFP4, 256, 3), Some(408));
        assert_eq!(matrix_bytes(GG_IQ2_XXS, 32, 3), None);
        assert_eq!(matrix_bytes(GG_Q6_K, 256, u64::MAX), None);
    }

    /// Opening one shard also loads readable siblings and retains their descriptors.
    #[test]
    fn reads_single_split_and_metadata_only_files_and_keeps_fds_open() {
        // A directory name containing the marker must not obscure a real shard suffix.
        let dir = make_temp_dir("mix-of-experts");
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
        let mut files = GgufFiles::open(&single_path).unwrap();
        let tensor = files.find(b"blk.0.ffn_up_exps.weight").unwrap();
        assert_eq!(tensor.ggml_type, GG_IQ2_XXS);
        assert_eq!(tensor.ne, [GGUF_QUANT_BLOCK, TEST_ROWS, 0, 0]);
        assert!(tensor.fits(TEST_ROWS * GG_IQ2_XXS_BYTES));
        assert!(!tensor.fits(TEST_ROWS * GG_IQ2_XXS_BYTES + 1));
        assert_eq!(
            tensor.off,
            data_start("blk.0.ffn_up_exps.weight") + TEST_TENSOR_OFFSET
        );
        assert!(files.find(b"missing").is_none());

        files.add(&set_path).unwrap();
        let first = files.find(b"first").unwrap();
        let third = files.find(b"third").unwrap();
        assert_eq!(first.ggml_type, GG_IQ1_M);
        assert_eq!(third.ggml_type, GG_Q2_K);
        assert_ne!(first.fd, third.fd);
        assert_eq!(third.off, data_start("third") + TEST_TENSOR_OFFSET);
        assert_eq!(files.find(b"blk.0.ffn_up_exps.weight"), Some(tensor));
        let other = GgufFiles::open(&single_path).unwrap();
        assert!(other.find(b"blk.0.ffn_up_exps.weight").is_some());
        assert!(other.find(b"first").is_none());
        drop(other);

        files.keep_descriptors(|fd| fd == third.fd);
        // SAFETY: Only this descriptor was transferred out of the set.
        let kept = unsafe { <File as std::os::fd::FromRawFd>::from_raw_fd(third.fd) };
        assert_eq!(kept.metadata().unwrap().len(), third.file_size);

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
        let meta = GgufFiles::open(&meta_c).unwrap();
        assert!(meta.find(b"anything").is_none());
        assert!(meta.files.is_empty());
    }

    /// Bad headers and truncated tensors fail before any model allocation.
    #[test]
    fn corrupt_gguf_files_return_errors() {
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

        for file in [
            "not.gguf",
            "bad_arr_type.gguf",
            "bad_align.gguf",
            "bad_off.gguf",
            "trunc_tensor.gguf",
            "bad_strlen.gguf",
        ] {
            assert!(GgufFiles::open(&c_path(&dir.path.join(file))).is_err());
        }
    }

    /// Length-prefixed tensor names cannot alias a shorter name at a NUL byte.
    #[test]
    fn gguf_tensor_names_match_all_bytes() {
        let dir = make_temp_dir("names");
        let name = "output.weight\0extra";
        write_gguf(&dir.path, "names.gguf", name, GG_Q6_K);
        let files = GgufFiles::open(&c_path(&dir.path.join("names.gguf"))).unwrap();
        assert!(files.find(b"output.weight").is_none());
        assert!(files.find(name.as_bytes()).is_some());
    }

    /// The payload must start at a multiple of the declared alignment.
    #[test]
    fn gguf_rejects_misaligned_tensor_offsets() {
        let dir = make_temp_dir("misaligned");
        let path = dir.path.join("offset.gguf");
        let mut file = GGUF_MAGIC.to_vec();
        put_u32(&mut file, GGUF_VERSION);
        put_u64(&mut file, 1);
        put_u64(&mut file, 0);
        put_string(&mut file, "weight");
        put_u32(&mut file, 1);
        put_u64(&mut file, GGUF_QUANT_BLOCK);
        put_u32(&mut file, GG_Q6_K as u32);
        put_u64(&mut file, 1);
        let align = GGUF_DEFAULT_ALIGNMENT as usize;
        file.resize(
            file.len().next_multiple_of(align) + 1 + GG_Q6_K_BYTES as usize,
            0,
        );
        fs::write(&path, file).unwrap();
        assert!(matches!(GgufFiles::open(&c_path(&path)), Err(e) if e.contains("alignment")));
    }
}
