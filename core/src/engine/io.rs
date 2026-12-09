//! Uncached file reads aligned to 16 KiB sectors and coalesced random row reads.
//!
//! Destination buffers for split direct reads must carry their length as a
//! mutable byte slice so no piece can point past the backing allocation:
//!
//! ```compile_fail
//! use eremite_core::engine::io::{IoPiece, io_split_slice};
//!
//! let mut pieces = [IoPiece::default(); 2];
//! let mut raw = [0u8; 32768];
//! let ptr: *mut u8 = raw.as_mut_ptr();
//! let _ = io_split_slice(&mut pieces, 0, 0, 16384, ptr);
//! ```

use core::ffi::{c_int, c_void};
use core::mem::{MaybeUninit, align_of, offset_of, size_of};
use core::ptr;

use crate::base::die_msg;
use crate::bytes::{AlignedIoBytes, IO_SECTOR_BYTES, LogicalBytes};
use crate::gpu::Buf;
use crate::platform::threads::{ThreadsPriority, parallel_for};

/// Sector size in bytes for uncached reads.
pub const IO_SECTOR: u64 = IO_SECTOR_BYTES;

/// Maximum length in bytes of one split read piece (2 MiB).
pub const IO_PIECE: u64 = 2u64 << 20;

/// File-system block size in bytes used when aligning small row reads (4 KiB).
const FILE_BLOCK: u64 = 4096;

/// Maximum coalesced read span in bytes per row-read call (four 16 KiB sectors).
const COALESCE_MAX: u64 = 4 * IO_SECTOR;

/// Bit shift separating the row index from its original position inside a packed sort key.
const KEY_ROW_SHIFT: u32 = 20;

/// Bit mask extracting the original batch position (below 2^20) from a packed sort key.
const KEY_POS_MASK: u64 = (1u64 << KEY_ROW_SHIFT) - 1;

/// Maximum row count supported by 20-bit position packing.
const MAX_ROW_BATCH: c_int = 1 << KEY_ROW_SHIFT;

/// Radix digit width in bits for least-significant-digit radix sort of row keys.
const RADIX_BITS: u32 = 8;

/// Number of histogram buckets per radix sort pass.
const RADIX_BUCKETS: usize = 1 << RADIX_BITS;

/// Bit mask selecting one radix digit from a shifted sort key.
const RADIX_MASK: u64 = (RADIX_BUCKETS - 1) as u64;

/// Maximum concurrent worker lanes issuing random row reads in parallel.
const LANES: usize = 64;

/// Maximum row count handled on the stack with insertion sort instead of heap buffers.
const SMALL_ROW_BATCH: usize = 64;

/// macOS `QOS_CLASS_USER_INITIATED` value for Grand Central Dispatch queues.
#[cfg(not(threads_pthread))]
const QOS_CLASS_USER_INITIATED: isize = 25;

/// Infinite wait timeout matching `DISPATCH_TIME_FOREVER`.
#[cfg(not(threads_pthread))]
const DISPATCH_TIME_FOREVER: u64 = u64::MAX;

/// Returns the maximum bytes covered by sectors holding `len` payload bytes.
pub const fn io_region(len: u64) -> u64 {
    AlignedIoBytes::region_for(LogicalBytes::new(len)).get()
}

/// Sector-aligned piece of a larger uncached file read.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IoPiece {
    /// Open file descriptor to read from.
    pub fd: c_int,
    /// Sector-aligned byte offset in the file.
    pub off: u64,
    /// Total sector-aligned byte length of this piece.
    pub len: u64,
    /// Required payload bytes within `len` that must arrive before end of file.
    pub min_len: u64,
    /// Destination buffer for this piece's bytes.
    pub dst: *mut u8,
}

impl Default for IoPiece {
    fn default() -> Self {
        Self {
            fd: 0,
            off: 0,
            len: 0,
            min_len: 0,
            dst: ptr::null_mut(),
        }
    }
}

/// One unique row offset paired with its destination pointer.
#[repr(C)]
#[derive(Clone, Copy)]
struct Row {
    /// Byte offset of the row in the file.
    off: u64,
    /// Destination buffer pointer for the row's bytes.
    dst: *mut u8,
}

/// Run of sorted unique rows whose 4 KiB blocks overlap or touch.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RowSpan {
    /// Index of the first row in the sorted unique row array.
    first: u32,
    /// Number of consecutive unique rows read together.
    count: u32,
}

/// Sector-aligned stack staging buffer holding one coalesced row span.
#[repr(C, align(16384))]
struct AlignedSpanBuf([u8; COALESCE_MAX as usize]);

/// Per-worker slice of coalesced row spans.
struct Lane {
    /// File descriptor shared by every row in the batch.
    fd: c_int,
    /// Byte length of each row.
    rowbytes: u32,
    /// Pointer to the sorted unique row array.
    rows: *const Row,
    /// Pointer to the coalesced span array.
    spans: *const RowSpan,
    /// Total number of coalesced spans.
    count: usize,
    /// First span index assigned to this lane.
    lane: usize,
    /// Stride between spans assigned to this lane.
    lanes: usize,
}

/// Wrapper allowing a raw mutable pointer to be shared across parallel workers on disjoint indices.
struct SyncMutPtr<T>(*mut T);

// SAFETY: Callers access strictly disjoint array elements from each worker index.
unsafe impl<T> Sync for SyncMutPtr<T> {}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<IoPiece>() == 40);
    assert!(offset_of!(IoPiece, fd) == 0);
    assert!(offset_of!(IoPiece, off) == 8);
    assert!(offset_of!(IoPiece, len) == 16);
    assert!(offset_of!(IoPiece, min_len) == 24);
    assert!(offset_of!(IoPiece, dst) == 32);
    assert!(size_of::<Row>() == 16);
    assert!(size_of::<RowSpan>() == 8);
    assert!(size_of::<Row>() >= size_of::<u64>());
    assert!(align_of::<Row>() >= align_of::<u64>());
};

/// Reads piece `i` of `pieces` into its destination buffer, exiting on failure or short payload.
///
/// # Safety
/// `pieces` must point to a valid array of `IoPiece` values with index `i` in bounds, and the
/// destination slice of that piece must be writable for `len` bytes without aliasing other writes.
pub unsafe extern "C" fn io_read_piece(pieces: *mut c_void, i: usize) {
    // SAFETY: Caller guarantees `pieces` holds a valid `IoPiece` at index `i`.
    let piece = unsafe { *pieces.cast::<IoPiece>().add(i) };
    let mut got: u64 = 0;
    while got < piece.len {
        // SAFETY: `piece.dst` is writable for `piece.len` bytes and `got < piece.len`.
        let r = unsafe {
            libc::pread(
                piece.fd,
                piece.dst.add(got as usize).cast::<c_void>(),
                (piece.len - got) as usize,
                (piece.off + got) as libc::off_t,
            )
        };
        if r < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            die_msg(&format!("read failed at offset {}: {err}", piece.off + got));
        }
        if r == 0 {
            if got < piece.min_len {
                die_msg(&format!(
                    "truncated read at offset {}: got {} of {} required bytes",
                    piece.off, got, piece.min_len
                ));
            }
            // SAFETY: Trailing padding bytes within `piece.len` are owned and writable.
            unsafe {
                ptr::write_bytes(piece.dst.add(got as usize), 0, (piece.len - got) as usize);
            }
            break;
        }
        got += r as u64;
    }
}

/// Computes sector-aligned bounds `(aligned_start, aligned_end, payload_end)` for `(off, len)`.
fn aligned_bounds(off: u64, len: u64) -> (u64, u64, u64) {
    let payload_end = off
        .checked_add(len)
        .unwrap_or_else(|| die_msg("io_split: offset overflow"));
    let start = off & !(IO_SECTOR - 1);
    let padded_end = payload_end
        .checked_add(IO_SECTOR - 1)
        .unwrap_or_else(|| die_msg("io_split: sector alignment overflow"));
    let end = padded_end & !(IO_SECTOR - 1);
    (start, end, payload_end)
}

/// Failure returned when a destination slice or piece slice is too small for a split read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IoSplitError {
    /// Destination buffer holds fewer bytes than the sector-aligned read span requires.
    BufferTooSmall {
        /// Aligned byte span required for the read.
        need: usize,
        /// Available bytes in the destination slice.
        have: usize,
    },
    /// Output piece slice holds fewer slots than the split requires.
    PiecesTooSmall {
        /// Piece slots required for the aligned read span.
        need: usize,
        /// Available slots in the output piece slice.
        have: usize,
    },
}

/// Splits the sectors covering `len` bytes at `off` into bounded pieces of at most 2 MiB.
///
/// Writes each piece into `out`, verifying `dst` holds the full sector-aligned span, and returns
/// `(piece_count, payload_offset_in_first_sector)`.
pub fn io_split_slice(
    out: &mut [IoPiece],
    fd: c_int,
    off: u64,
    len: u64,
    dst: &mut [u8],
) -> Result<(usize, u32), IoSplitError> {
    let (start, end, payload_end) = aligned_bounds(off, len);
    let span = usize::try_from(end - start).unwrap_or(usize::MAX);
    if dst.len() < span {
        return Err(IoSplitError::BufferTooSmall {
            need: span,
            have: dst.len(),
        });
    }
    let need_pieces = (end - start).div_ceil(IO_PIECE) as usize;
    if out.len() < need_pieces {
        return Err(IoSplitError::PiecesTooSmall {
            need: need_pieces,
            have: out.len(),
        });
    }
    let mut count = 0usize;
    let mut pos = start;
    let mut remaining = dst;
    while pos < end {
        let plen = (end - pos).min(IO_PIECE);
        let min_len = if payload_end > pos {
            (payload_end - pos).min(plen)
        } else {
            0
        };
        let (piece_dst, rest) = remaining.split_at_mut(plen as usize);
        remaining = rest;
        out[count] = IoPiece {
            fd,
            off: pos,
            len: plen,
            min_len,
            dst: piece_dst.as_mut_ptr(),
        };
        count += 1;
        pos += plen;
    }
    Ok((count, (off - start) as u32))
}

/// Splits the sectors covering `len` bytes at `off` into pieces of at most 2 MiB.
///
/// Writes each piece to `out`, writes the payload start offset inside the first sector to `*at`,
/// and returns the piece count.
///
/// # Safety
/// `at` must be a valid writable pointer, and `out` must have space for every generated piece.
pub unsafe extern "C" fn io_split(
    out: *mut IoPiece,
    fd: c_int,
    off: u64,
    len: u64,
    dst: *mut u8,
    at: *mut u32,
) -> c_int {
    let (start, end, payload_end) = aligned_bounds(off, len);
    // SAFETY: Caller passes a valid writable `at` pointer.
    unsafe {
        *at = (off - start) as u32;
    }
    let mut count: c_int = 0;
    let mut pos = start;
    while pos < end {
        let plen = (end - pos).min(IO_PIECE);
        let min_len = if payload_end > pos {
            (payload_end - pos).min(plen)
        } else {
            0
        };
        let piece = IoPiece {
            fd,
            off: pos,
            len: plen,
            min_len,
            dst: dst.wrapping_add((pos - start) as usize),
        };
        // SAFETY: Caller provides capacity in `out` for all pieces spanning `start..end`.
        unsafe {
            out.add(count as usize).write(piece);
        }
        count += 1;
        pos += plen;
    }
    count
}

/// Reads `len` bytes at `off` in `fd` into `dst` in parallel and sets `dst.off` to the start.
///
/// # Safety
/// `dst` must point to a valid `Buf` whose `ptr` covers at least `dst.size` writable bytes.
pub unsafe extern "C" fn io_read(fd: c_int, off: u64, len: u64, dst: *mut Buf) {
    let (start, end, _) = aligned_bounds(off, len);
    let cap = (end - start).div_ceil(IO_PIECE) as usize;
    let mut pieces = vec![IoPiece::default(); cap];
    // SAFETY: Caller guarantees `dst.ptr` covers `dst.size` writable bytes when `size > 0`.
    let dst_slice = unsafe {
        if (*dst).size == 0 {
            &mut []
        } else if (*dst).ptr.is_null() {
            die_msg("io_read: buffer too small");
        } else {
            core::slice::from_raw_parts_mut((*dst).ptr, (*dst).size)
        }
    };
    let (count, payload_off) = match io_split_slice(&mut pieces, fd, off, len, dst_slice) {
        Ok(split) => split,
        Err(IoSplitError::BufferTooSmall { .. }) => die_msg("io_read: buffer too small"),
        Err(IoSplitError::PiecesTooSmall { .. }) => die_msg("io_read: piece buffer too small"),
    };
    // SAFETY: `dst` is valid for writing `off`.
    unsafe {
        (*dst).off = payload_off;
    }
    let shared = SyncMutPtr(pieces.as_mut_ptr());
    parallel_for(count, ThreadsPriority::Initiated, |i| {
        let base = &shared;
        // SAFETY: Each index `i` operates on a unique piece and disjoint slice of `dst.ptr`.
        unsafe {
            io_read_piece(base.0.cast::<c_void>(), i);
        }
    });
}

/// Returns the temporary host memory bytes needed to read `rows` rows.
pub extern "C" fn io_read_rows_memory(rows: c_int) -> u64 {
    let per_row = (size_of::<u64>() + size_of::<Row>() + size_of::<RowSpan>()) as u64;
    (rows as i64 as u64).wrapping_mul(per_row)
}

/// Reads one coalesced span of sorted unique rows using a single aligned staging buffer.
///
/// # Safety
/// `rows` must stay valid through `span.first + span.count - 1`, and each row's `dst` must be
/// writable for `rowbytes` bytes without overlapping other rows in the batch.
unsafe fn read_span(fd: c_int, rowbytes: u32, rows: *const Row, span: RowSpan) {
    let mut tmp = MaybeUninit::<AlignedSpanBuf>::uninit();
    let tmp_ptr = tmp.as_mut_ptr().cast::<u8>();
    // SAFETY: Caller guarantees `span` is non-empty and within `rows`.
    let (first, last) = unsafe {
        (
            *rows.add(span.first as usize),
            *rows.add((span.first + span.count - 1) as usize),
        )
    };
    let start = first.off & !(FILE_BLOCK - 1);
    let end_byte = last.off + u64::from(rowbytes);
    let end = (end_byte + FILE_BLOCK - 1) & !(FILE_BLOCK - 1);
    if end - start > COALESCE_MAX {
        die_msg("io_read_rows: row too long");
    }
    let need = end_byte - start;
    let mut got: u64 = 0;
    while got < need {
        // SAFETY: `end - start <= COALESCE_MAX`, so `tmp_ptr` fits `end - start - got` bytes.
        let nread = unsafe {
            libc::pread(
                fd,
                tmp_ptr.add(got as usize).cast::<c_void>(),
                (end - start - got) as usize,
                (start + got) as libc::off_t,
            )
        };
        if nread < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            die_msg(&format!("read failed at offset {}: {err}", start + got));
        }
        if nread == 0 {
            die_msg(&format!(
                "truncated row read at offset {start}: got {got} of {need} required bytes"
            ));
        }
        got += nread as u64;
    }
    for j in 0..span.count as usize {
        // SAFETY: Every row in `span` lies within `start..end_byte` which was just read into `tmp`.
        unsafe {
            let row = *rows.add(span.first as usize + j);
            ptr::copy_nonoverlapping(
                tmp_ptr.add((row.off - start) as usize),
                row.dst,
                rowbytes as usize,
            );
        }
    }
}

/// Worker entry point reading every span assigned to one lane.
extern "C" fn read_lane(ctx: *mut c_void) {
    // SAFETY: `ctx` points to a live `Lane` owned by the caller until the group wait returns.
    let lane = unsafe { &*ctx.cast::<Lane>() };
    let mut i = lane.lane;
    while i < lane.count {
        // SAFETY: Distinct lanes read disjoint span indices whose destination buffers do not overlap.
        unsafe {
            let span = *lane.spans.add(i);
            read_span(lane.fd, lane.rowbytes, lane.rows, span);
        }
        i += lane.lanes;
    }
}

/// Runs `lanes` asynchronously and waits until every lane completes.
///
/// # Safety
/// Every `Lane` in `lanes` must reference valid rows and spans that remain alive until return.
#[cfg(not(threads_pthread))]
unsafe fn run_lanes(lanes: &mut [Lane]) {
    unsafe extern "C" {
        /// Creates a Grand Central Dispatch group.
        fn dispatch_group_create() -> *mut c_void;
        /// Returns a global concurrent dispatch queue for `identifier`.
        fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
        /// Submits `work(context)` onto `queue` tracked by `group`.
        fn dispatch_group_async_f(
            group: *mut c_void,
            queue: *mut c_void,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void),
        );
        /// Waits until all tasks in `group` complete or `timeout` expires.
        fn dispatch_group_wait(group: *mut c_void, timeout: u64) -> isize;
        /// Releases a Grand Central Dispatch object.
        fn dispatch_release(object: *mut c_void);
    }
    // SAFETY: Submits all lanes to a group and blocks until completion before releasing or returning.
    unsafe {
        let group = dispatch_group_create();
        let queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        for lane in lanes.iter_mut() {
            dispatch_group_async_f(
                group,
                queue,
                (lane as *mut Lane).cast::<c_void>(),
                read_lane,
            );
        }
        let _ = dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        dispatch_release(group);
    }
}

/// Runs `lanes` asynchronously on the POSIX thread pool and waits until every lane completes.
///
/// # Safety
/// Every `Lane` in `lanes` must reference valid rows and spans that remain alive until return.
#[cfg(threads_pthread)]
unsafe fn run_lanes(lanes: &mut [Lane]) {
    use crate::platform::threads::{
        threads_async, threads_group_free, threads_group_new, threads_group_wait,
    };
    // SAFETY: Submits all lanes to `group` and blocks until completion before freeing or returning.
    unsafe {
        let group = threads_group_new();
        for lane in lanes.iter_mut() {
            threads_async(
                group,
                ThreadsPriority::Initiated,
                (lane as *mut Lane).cast::<c_void>(),
                read_lane,
            );
        }
        threads_group_wait(group);
        threads_group_free(group);
    }
}

/// Sorts small key slices in ascending order in place using insertion sort.
fn sort_small(keys: &mut [u64]) {
    for i in 1..keys.len() {
        let v = keys[i];
        let mut j = i;
        while j > 0 && keys[j - 1] > v {
            keys[j] = keys[j - 1];
            j -= 1;
        }
        keys[j] = v;
    }
}

/// Stably sorts `keys` by the row index above `KEY_ROW_SHIFT` using `scratch` of equal length.
fn sort_keys(keys: &mut [u64], scratch: &mut [u64], key_or: u64) {
    let mut from_keys = true;
    let mut shift = KEY_ROW_SHIFT;
    while shift < u64::BITS {
        if ((key_or >> shift) & RADIX_MASK) != 0 {
            let (src, dst): (&[u64], &mut [u64]) = if from_keys {
                (keys, scratch)
            } else {
                (scratch, keys)
            };
            let mut counts = [0usize; RADIX_BUCKETS];
            for &k in src {
                counts[((k >> shift) & RADIX_MASK) as usize] += 1;
            }
            let mut sum = 0usize;
            for c in &mut counts {
                let n = *c;
                *c = sum;
                sum += n;
            }
            for &k in src {
                let bucket = ((k >> shift) & RADIX_MASK) as usize;
                dst[counts[bucket]] = k;
                counts[bucket] += 1;
            }
            from_keys = !from_keys;
        }
        shift += RADIX_BITS;
    }
    if !from_keys {
        keys.copy_from_slice(scratch);
    }
}

/// Coalesces sorted unique `unique_rows` into contiguous 4 KiB block spans up to 64 KiB each.
fn coalesce_spans(unique_rows: &[Row], rowbytes: u32, spans: &mut [RowSpan]) -> usize {
    let mut nspan = 0usize;
    let mut i = 0usize;
    while i < unique_rows.len() {
        let start = unique_rows[i].off & !(FILE_BLOCK - 1);
        let mut end =
            (unique_rows[i].off + u64::from(rowbytes) + FILE_BLOCK - 1) & !(FILE_BLOCK - 1);
        if end - start > COALESCE_MAX {
            die_msg("io_read_rows: row too long");
        }
        let mut j = i + 1;
        while j < unique_rows.len() {
            let next_start = unique_rows[j].off & !(FILE_BLOCK - 1);
            let next_end =
                (unique_rows[j].off + u64::from(rowbytes) + FILE_BLOCK - 1) & !(FILE_BLOCK - 1);
            if next_start > end || next_end - start > COALESCE_MAX {
                break;
            }
            if next_end > end {
                end = next_end;
            }
            j += 1;
        }
        spans[nspan] = RowSpan {
            first: i as u32,
            count: (j - i) as u32,
        };
        nspan += 1;
        i = j;
    }
    nspan
}

/// Reads `n` rows of `rowbytes` bytes each from a table at `base` in `fd` into `dst`.
///
/// Row `rows[i]` is stored at `dst + i * rowbytes`. Duplicate row indices are read once and copied.
///
/// # Safety
/// When `n > 0`, `rows` must point to `n` readable row indices and `dst` must point to
/// `n * rowbytes` writable bytes.
pub unsafe extern "C" fn io_read_rows(
    fd: c_int,
    base: u64,
    rowbytes: u32,
    rows: *const i64,
    n: c_int,
    dst: *mut u8,
) {
    if n <= 0 {
        return;
    }
    if n == 1 {
        // SAFETY: `n == 1`, so `rows` holds one index and `dst` holds `rowbytes` bytes.
        unsafe {
            let row = Row {
                off: base.wrapping_add((*rows as u64).wrapping_mul(u64::from(rowbytes))),
                dst,
            };
            read_span(fd, rowbytes, &raw const row, RowSpan { first: 0, count: 1 });
        }
        return;
    }
    if n >= MAX_ROW_BATCH {
        die_msg("io_read_rows: too many rows");
    }
    let count = n as usize;
    let mut key_stack = [0u64; SMALL_ROW_BATCH];
    let mut key_heap = if count <= SMALL_ROW_BATCH {
        Vec::new()
    } else {
        vec![0u64; count]
    };
    let keys: &mut [u64] = if count <= SMALL_ROW_BATCH {
        &mut key_stack[..count]
    } else {
        &mut key_heap[..count]
    };

    let mut row_stack = [MaybeUninit::<Row>::zeroed(); SMALL_ROW_BATCH];
    let mut row_heap = if count <= SMALL_ROW_BATCH {
        Vec::new()
    } else {
        vec![MaybeUninit::<Row>::zeroed(); count]
    };
    let row_storage: &mut [MaybeUninit<Row>] = if count <= SMALL_ROW_BATCH {
        &mut row_stack[..count]
    } else {
        &mut row_heap[..count]
    };

    let mut key_or = 0u64;
    for (i, slot) in keys.iter_mut().enumerate() {
        // SAFETY: `i < count` is within `rows`.
        let row_id = unsafe { *rows.add(i) as u64 };
        let k = row_id.wrapping_shl(KEY_ROW_SHIFT) | (i as u64);
        *slot = k;
        key_or |= k;
    }

    if count <= SMALL_ROW_BATCH {
        sort_small(keys);
    } else {
        // SAFETY: `row_storage` is zero-initialized with size and alignment at least `u64` per element.
        let scratch = unsafe {
            core::slice::from_raw_parts_mut(row_storage.as_mut_ptr().cast::<u64>(), count)
        };
        sort_keys(keys, scratch, key_or);
    }

    let mut unique = 0usize;
    for i in 0..count {
        if i == 0 || (keys[i] >> KEY_ROW_SHIFT) != (keys[i - 1] >> KEY_ROW_SHIFT) {
            let at = keys[i] & KEY_POS_MASK;
            // SAFETY: `at < count` is within `rows` and `dst`.
            let row = unsafe {
                let row_id = *rows.add(at as usize) as u64;
                Row {
                    off: base.wrapping_add(row_id.wrapping_mul(u64::from(rowbytes))),
                    dst: dst.add((at * u64::from(rowbytes)) as usize),
                }
            };
            row_storage[unique].write(row);
            unique += 1;
        }
    }
    // SAFETY: `row_storage[..unique]` was just initialized element by element.
    let unique_rows =
        unsafe { core::slice::from_raw_parts(row_storage.as_ptr().cast::<Row>(), unique) };

    let mut span_stack = [RowSpan::default(); SMALL_ROW_BATCH];
    let mut span_heap = if unique <= SMALL_ROW_BATCH {
        Vec::new()
    } else {
        vec![RowSpan::default(); unique]
    };
    let span_buf: &mut [RowSpan] = if unique <= SMALL_ROW_BATCH {
        &mut span_stack[..unique]
    } else {
        &mut span_heap[..unique]
    };
    let nspan = coalesce_spans(unique_rows, rowbytes, span_buf);

    if nspan == 1 {
        // SAFETY: Single span covers valid unique rows with disjoint destinations.
        unsafe {
            read_span(fd, rowbytes, unique_rows.as_ptr(), span_buf[0]);
        }
    } else {
        let lane_count = nspan.min(LANES);
        let mut lanes: [Lane; LANES] = core::array::from_fn(|lane| Lane {
            fd,
            rowbytes,
            rows: unique_rows.as_ptr(),
            spans: span_buf.as_ptr(),
            count: nspan,
            lane,
            lanes: lane_count,
        });
        // SAFETY: `unique_rows` and `span_buf` remain live until `run_lanes` waits for all workers.
        unsafe {
            run_lanes(&mut lanes[..lane_count]);
        }
    }

    let mut first = keys[0] & KEY_POS_MASK;
    for i in 1..count {
        let at = keys[i] & KEY_POS_MASK;
        if (keys[i] >> KEY_ROW_SHIFT) == (keys[i - 1] >> KEY_ROW_SHIFT) {
            // SAFETY: `first` and `at` are distinct indices below `count` within `dst`.
            unsafe {
                ptr::copy_nonoverlapping(
                    dst.add((first * u64::from(rowbytes)) as usize),
                    dst.add((at * u64::from(rowbytes)) as usize),
                    rowbytes as usize,
                );
            }
        } else {
            first = at;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::ffi::CString;
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;

    /// Length of the synthetic test file: slightly over 6 MiB so reads cross multiple pieces and end mid-sector.
    const FILE_BYTES: usize = (6 << 20) + 12_345;
    /// Byte length of each test row in the standard row table.
    const ROW_BYTES: u32 = 300;
    /// Unaligned starting offset of the test row table.
    const TABLE_START: u64 = 4096 + 17;
    /// Large batch size exercising heap storage and radix sort.
    const LARGE_ROWS: usize = 512;
    /// Small row width exercising heavy coalescing inside shared 4 KiB blocks.
    const SMALL_ROW: u32 = 8;
    /// Sentinel byte verifying zero-row reads leave destination memory untouched.
    const UNTOUCHED_FILL: u8 = 0xa5;
    /// Multiplier for deterministic synthetic file contents.
    const PATTERN_MUL: u64 = 131;
    /// High-bit shift mixed into synthetic file contents.
    const PATTERN_SHIFT: u32 = 13;

    /// Removes a temporary file when dropped.
    struct TempFile {
        /// File path removed on drop.
        path: PathBuf,
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    /// Returns the deterministic test byte stored at `offset`.
    const fn byte_at(offset: u64) -> u8 {
        offset
            .wrapping_mul(PATTERN_MUL)
            .wrapping_add(offset >> PATTERN_SHIFT) as u8
    }

    /// Returns the full unit-test name passed to `--exact` for child re-execution.
    fn exact_test_name(name: &str) -> String {
        let prefix = module_path!().split_once("::").map_or("", |(_, rest)| rest);
        format!("{prefix}::{name}")
    }

    /// Creates a unique temporary file populated with `FILE_BYTES` synthetic bytes.
    fn create_test_file(tag: &str) -> (TempFile, c_int) {
        let path =
            std::env::temp_dir().join(format!("eremite-io-test-{}-{tag}.bin", std::process::id()));
        let bytes: Vec<u8> = (0..FILE_BYTES).map(|i| byte_at(i as u64)).collect();
        fs::write(&path, &bytes).expect("write io test file");
        let c_path = CString::new(path.to_str().expect("utf-8 temp path")).expect("cstr path");
        // SAFETY: Valid NUL-terminated path opened read-only with `F_NOCACHE`.
        let fd = unsafe {
            let fd = libc::open(c_path.as_ptr(), libc::O_RDONLY);
            assert!(fd >= 0, "open io test file");
            libc::fcntl(fd, libc::F_NOCACHE, 1);
            fd
        };
        (TempFile { path }, fd)
    }

    /// Reads `len` bytes at `off` with `io_read` and checks they match `byte_at`.
    fn read_matches(fd: c_int, off: u64, len: u64) -> bool {
        let size = io_region(len) as usize;
        let layout = Layout::from_size_align(size, IO_SECTOR as usize).expect("sector layout");
        // SAFETY: Allocates a sector-aligned buffer of `size` bytes for `io_read` and frees it below.
        unsafe {
            let ptr = alloc_zeroed(layout);
            assert!(!ptr.is_null());
            let mut dst = Buf {
                ptr,
                size,
                ..Buf::default()
            };
            io_read(fd, off, len, &raw mut dst);
            let slice = core::slice::from_raw_parts(dst.ptr.add(dst.off as usize), len as usize);
            let same = slice
                .iter()
                .enumerate()
                .all(|(i, &b)| b == byte_at(off + i as u64));
            dealloc(ptr, layout);
            same
        }
    }

    #[test]
    fn split_and_memory_estimate_match_sector_rules() {
        let off = 3 * IO_SECTOR + 100;
        let len = 5u64 << 20;
        let start = 3 * IO_SECTOR;
        let end = (off + len).div_ceil(IO_SECTOR) * IO_SECTOR;
        let mut pieces = [IoPiece::default(); 8];
        let mut region = vec![0u8; io_region(len) as usize];
        let mut at = 0u32;
        // SAFETY: `pieces` holds 8 slots (5 MiB takes 3 pieces) and `at` is writable.
        let count = unsafe {
            io_split(
                pieces.as_mut_ptr(),
                7,
                off,
                len,
                region.as_mut_ptr(),
                &raw mut at,
            )
        };
        assert!(count > 0);
        let mut covered = 0u64;
        for piece in &pieces[..count as usize] {
            let p_end = start + covered + piece.len;
            let expected_min = if off + len <= start + covered {
                0
            } else if off + len < p_end {
                off + len - (start + covered)
            } else {
                piece.len
            };
            assert_eq!(piece.fd, 7);
            assert!(piece.len <= IO_PIECE);
            assert_eq!(piece.off, start + covered);
            assert_eq!(piece.min_len, expected_min);
            assert_eq!(
                piece.dst,
                region.as_mut_ptr().wrapping_add(covered as usize)
            );
            covered += piece.len;
        }
        assert_eq!(covered, end - start);
        assert_eq!(at, 100);
        assert!(end - start <= io_region(len));
        assert_eq!(io_read_rows_memory(10), 10 * 32);
    }

    #[test]
    fn uncached_reads_and_row_batches_match_file_bytes() {
        let (_tmp, fd) = create_test_file("reads");
        assert!(read_matches(fd, 0, 1));
        assert!(read_matches(fd, 12_345, (5 << 20) + 777));
        assert!(read_matches(fd, (FILE_BYTES - 1000) as u64, 1000));

        let rows = [5i64, 2, 5, 9, 2, 0];
        let mut got = vec![0u8; rows.len() * ROW_BYTES as usize];
        // SAFETY: `rows` and `got` match the passed count and byte width.
        unsafe {
            io_read_rows(
                fd,
                TABLE_START,
                ROW_BYTES,
                rows.as_ptr(),
                rows.len() as c_int,
                got.as_mut_ptr(),
            );
        }
        for (i, &row_id) in rows.iter().enumerate() {
            for b in 0..ROW_BYTES as usize {
                let expected =
                    byte_at(TABLE_START + row_id as u64 * u64::from(ROW_BYTES) + b as u64);
                assert_eq!(got[i * ROW_BYTES as usize + b], expected);
            }
        }

        got.fill(UNTOUCHED_FILL);
        // SAFETY: Zero count reads nothing.
        unsafe {
            io_read_rows(
                fd,
                TABLE_START,
                ROW_BYTES,
                rows.as_ptr(),
                0,
                got.as_mut_ptr(),
            );
        }
        assert!(got.iter().all(|&b| b == UNTOUCHED_FILL));

        let single_row = 7i64;
        let mut single = [0u8; ROW_BYTES as usize];
        // SAFETY: Single row pointer and output buffer are valid.
        unsafe {
            io_read_rows(
                fd,
                TABLE_START,
                ROW_BYTES,
                &raw const single_row,
                1,
                single.as_mut_ptr(),
            );
        }
        for (b, &actual) in single.iter().enumerate() {
            assert_eq!(
                actual,
                byte_at(TABLE_START + single_row as u64 * u64::from(ROW_BYTES) + b as u64)
            );
        }

        let large_ids: Vec<i64> = (0..LARGE_ROWS as i64)
            .map(|i| {
                if i % 7 == 0 {
                    i / 7
                } else {
                    (i * 97 + 13) % 4096
                }
            })
            .collect();
        let mut large_got = vec![0u8; LARGE_ROWS * ROW_BYTES as usize];
        // SAFETY: `large_ids` and `large_got` have matching capacity.
        unsafe {
            io_read_rows(
                fd,
                TABLE_START,
                ROW_BYTES,
                large_ids.as_ptr(),
                LARGE_ROWS as c_int,
                large_got.as_mut_ptr(),
            );
        }
        for (i, &row_id) in large_ids.iter().enumerate() {
            for b in 0..ROW_BYTES as usize {
                let expected =
                    byte_at(TABLE_START + row_id as u64 * u64::from(ROW_BYTES) + b as u64);
                assert_eq!(large_got[i * ROW_BYTES as usize + b], expected);
            }
        }

        let mut small_got = vec![0u8; LARGE_ROWS * SMALL_ROW as usize];
        // SAFETY: `large_ids` and `small_got` have matching capacity.
        unsafe {
            io_read_rows(
                fd,
                TABLE_START,
                SMALL_ROW,
                large_ids.as_ptr(),
                LARGE_ROWS as c_int,
                small_got.as_mut_ptr(),
            );
        }
        for (i, &row_id) in large_ids.iter().enumerate() {
            for b in 0..SMALL_ROW as usize {
                let expected =
                    byte_at(TABLE_START + row_id as u64 * u64::from(SMALL_ROW) + b as u64);
                assert_eq!(small_got[i * SMALL_ROW as usize + b], expected);
            }
        }

        // SAFETY: `fd` was opened above and is closed once here.
        unsafe {
            libc::close(fd);
        }
    }

    #[test]
    fn small_buffer_and_truncated_read_exit_with_one() {
        const MODE_ENV: &str = "EREMITE_TEST_IO_DIE_MODE";
        const PATH_ENV: &str = "EREMITE_TEST_IO_DIE_PATH";
        if let Ok(mode) = std::env::var(MODE_ENV) {
            let path = std::env::var(PATH_ENV).expect("test path env");
            let c_path = CString::new(path).expect("cstr path");
            // SAFETY: Child process intentionally triggers fatal `io_read` checks.
            unsafe {
                let fd = libc::open(c_path.as_ptr(), libc::O_RDONLY);
                assert!(fd >= 0);
                libc::fcntl(fd, libc::F_NOCACHE, 1);
                match mode.as_str() {
                    "small" => {
                        let mut small = vec![0u8; IO_SECTOR as usize];
                        let mut buf = Buf {
                            ptr: small.as_mut_ptr(),
                            size: small.len(),
                            ..Buf::default()
                        };
                        io_read(fd, 100, IO_SECTOR, &raw mut buf);
                    }
                    "eof" => {
                        let size = io_region(2000) as usize;
                        let layout = Layout::from_size_align(size, IO_SECTOR as usize).unwrap();
                        let ptr = alloc_zeroed(layout);
                        let mut buf = Buf {
                            ptr,
                            size,
                            ..Buf::default()
                        };
                        io_read(fd, (FILE_BYTES - 1000) as u64, 2000, &raw mut buf);
                    }
                    other => panic!("unexpected mode: {other}"),
                }
            }
            return;
        }
        let (tmp, fd) = create_test_file("die");
        // SAFETY: Parent closes its descriptor while the temp file stays on disk until `tmp` drops.
        unsafe {
            libc::close(fd);
        }
        let exe = std::env::current_exe().expect("current test binary");
        let test_name = exact_test_name("small_buffer_and_truncated_read_exit_with_one");
        for mode in ["small", "eof"] {
            let output = Command::new(&exe)
                .args(["--exact", &test_name, "--test-threads=1"])
                .env(MODE_ENV, mode)
                .env(PATH_ENV, &tmp.path)
                .output()
                .expect("spawn child test");
            assert_eq!(
                output.status.code(),
                Some(1),
                "mode={mode} output={output:?}"
            );
        }
    }

    /// Verifies failed direct reads include the OS error and short row reads report truncation.
    #[test]
    fn pread_failure_reports_os_error_and_eof() {
        const MODE_ENV: &str = "EREMITE_TEST_IO_ERR_MODE";
        const PATH_ENV: &str = "EREMITE_TEST_IO_ERR_PATH";
        if let Ok(mode) = std::env::var(MODE_ENV) {
            let path = std::env::var(PATH_ENV).expect("test path env");
            let c_path = CString::new(path).expect("cstr path");
            // SAFETY: Child process intentionally triggers fatal read diagnostics.
            unsafe {
                match mode.as_str() {
                    "bad_fd_piece" => {
                        let mut buf = vec![0u8; IO_SECTOR as usize];
                        let mut piece = IoPiece {
                            fd: -1,
                            off: 0,
                            len: IO_SECTOR,
                            min_len: IO_SECTOR,
                            dst: buf.as_mut_ptr(),
                        };
                        io_read_piece((&raw mut piece).cast::<c_void>(), 0);
                    }
                    "bad_fd_rows" => {
                        let row = 0i64;
                        let mut dst = [0u8; ROW_BYTES as usize];
                        io_read_rows(-1, 0, ROW_BYTES, &raw const row, 1, dst.as_mut_ptr());
                    }
                    "eof_rows" => {
                        let fd = libc::open(c_path.as_ptr(), libc::O_RDONLY);
                        assert!(fd >= 0);
                        let past_end = (FILE_BYTES as i64) / i64::from(ROW_BYTES) + 2;
                        let mut dst = [0u8; ROW_BYTES as usize];
                        io_read_rows(fd, 0, ROW_BYTES, &raw const past_end, 1, dst.as_mut_ptr());
                    }
                    other => panic!("unexpected mode: {other}"),
                }
            }
            return;
        }
        let (tmp, fd) = create_test_file("err");
        // SAFETY: Parent closes its descriptor while the temp file stays on disk until `tmp` drops.
        unsafe {
            libc::close(fd);
        }
        let exe = std::env::current_exe().expect("current test binary");
        let test_name = exact_test_name("pread_failure_reports_os_error_and_eof");
        let expected_ebadf = std::io::Error::from_raw_os_error(libc::EBADF).to_string();
        for (mode, expected) in [
            ("bad_fd_piece", expected_ebadf.as_str()),
            ("bad_fd_rows", expected_ebadf.as_str()),
            ("eof_rows", "truncated row read"),
        ] {
            let output = Command::new(&exe)
                .args(["--exact", &test_name, "--test-threads=1"])
                .env(MODE_ENV, mode)
                .env(PATH_ENV, &tmp.path)
                .output()
                .expect("spawn child test");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(1), "mode={mode} stderr={stderr}");
            assert!(
                stderr.contains(expected),
                "mode={mode} expected {expected:?} in stderr: {stderr:?}"
            );
        }
    }

    /// Verifies `io_split_slice` rejects undersized destination and piece slices without overflowing.
    #[test]
    fn io_split_slice_enforces_destination_and_piece_bounds() {
        let mut pieces = [IoPiece::default(); 4];
        let mut small = vec![0u8; IO_SECTOR as usize];
        let err = io_split_slice(&mut pieces, 3, 100, IO_SECTOR, &mut small).unwrap_err();
        assert_eq!(
            err,
            IoSplitError::BufferTooSmall {
                need: (2 * IO_SECTOR) as usize,
                have: IO_SECTOR as usize,
            }
        );

        let mut enough = vec![0u8; (3 * IO_PIECE) as usize];
        let mut few_pieces = [IoPiece::default(); 1];
        let err = io_split_slice(&mut few_pieces, 3, 0, 2 * IO_PIECE, &mut enough).unwrap_err();
        assert_eq!(err, IoSplitError::PiecesTooSmall { need: 2, have: 1 });

        let (count, at) =
            io_split_slice(&mut pieces, 3, IO_SECTOR + 128, IO_PIECE + 64, &mut enough)
                .expect("split fits");
        assert_eq!(count, 2);
        assert_eq!(at, 128);
        assert_eq!(pieces[0].dst, enough.as_mut_ptr());
        assert_eq!(pieces[1].dst, enough[IO_PIECE as usize..].as_mut_ptr());
    }
}
