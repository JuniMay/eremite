//! Prompt media items, negative prefix-cache span keys, and prompt expansion.
//!
//! Each image or audio item occupies a contiguous span of negative token keys
//! derived from the hash of its encoded source file bytes, allowing prefix
//! reuse to distinguish different media items.

use core::ffi::{c_int, c_void};
use core::ptr;

use crate::memory::{MemorySlot, memory_host_alloc_required, memory_host_free};

/// First right shift in the splitmix64 mixing finalizer.
const MIX_SHIFT_A: u32 = 30;
/// Second right shift in the splitmix64 mixing finalizer.
const MIX_SHIFT_B: u32 = 27;
/// Final right shift in the splitmix64 mixing finalizer.
const MIX_SHIFT_C: u32 = 31;
/// First odd multiplier in the splitmix64 mixing finalizer.
const MIX_MULT_A: u64 = 0xbf58_476d_1ce4_e5b9;
/// Second odd multiplier in the splitmix64 mixing finalizer.
const MIX_MULT_B: u64 = 0x94d0_49bb_1331_11eb;
/// Bit mask keeping derived negative keys inside `[-1_073_741_824, -1]`.
const KEY_MASK: u64 = 0x3fff_ffff;

/// Image patches or mono audio waveform in a prompt, plus its encoded feature rows.
#[repr(C)]
pub struct Media {
    /// Number of positions occupied by this item's prompt span.
    pub ntokens: c_int,
    /// Image patch grid height.
    pub vh: c_int,
    /// Image patch grid width.
    pub vw: c_int,
    /// Token grid height after spatial merging.
    pub th: c_int,
    /// Token grid width after spatial merging.
    pub tw: c_int,
    /// Patch pixel buffer stored in BF16, or null.
    pub patch: *mut u16,
    /// Decoded mono 16 kHz PCM samples for audio items, or null for images.
    pub pcm: *mut f32,
    /// Number of audio samples stored in `pcm`.
    pub pcm_samples: c_int,
    /// Hash of the encoded source file's bytes.
    pub hash: u64,
    /// Starting position of this item's span in the expanded prompt.
    pub start: c_int,
    /// Encoded BF16 feature rows, or null before encoding.
    pub rows: *mut u16,
    /// Memory slot counting the allocation behind `rows`.
    pub memory: *mut MemorySlot,
    /// Valid bytes for feature export. Prompt markers need no encoded rows.
    pub feature_bytes: usize,
}

impl Default for Media {
    fn default() -> Self {
        Self {
            ntokens: 0,
            vh: 0,
            vw: 0,
            th: 0,
            tw: 0,
            patch: ptr::null_mut(),
            pcm: ptr::null_mut(),
            pcm_samples: 0,
            hash: 0,
            start: 0,
            rows: ptr::null_mut(),
            memory: ptr::null_mut(),
            feature_bytes: 0,
        }
    }
}

/// Applies the splitmix64 finalizer to spread a 64-bit input across all bits.
const fn mix(mut x: u64) -> u64 {
    x ^= x >> MIX_SHIFT_A;
    x = x.wrapping_mul(MIX_MULT_A);
    x ^= x >> MIX_SHIFT_B;
    x = x.wrapping_mul(MIX_MULT_B);
    x ^ (x >> MIX_SHIFT_C)
}

/// Writes deterministic negative span keys derived from `hash` into `keys`.
pub fn write_span_keys(hash: u64, keys: &mut [c_int]) {
    for (j, slot) in keys.iter_mut().enumerate() {
        let offset = (mix(hash.wrapping_add(j as u64)) & KEY_MASK) as c_int;
        *slot = -1 - offset;
    }
}

impl Media {
    /// Allocates BF16 output and records its exact size for export.
    ///
    /// # Safety
    /// The caller owns an initialized item without feature storage. The memory
    /// slot must remain live until the item is freed.
    pub(crate) unsafe fn allocate_features(
        item: *mut Self,
        slot: *mut MemorySlot,
        bytes: usize,
    ) -> *mut u16 {
        // SAFETY: Do not borrow the item across memory admission callbacks.
        unsafe {
            let rows = memory_host_alloc_required(slot, bytes).cast::<u16>();
            (*item).rows = rows;
            (*item).feature_bytes = bytes;
            (*item).memory = slot;
            rows
        }
    }

    /// Returns the encoder's BF16 output bytes, excluding prompt markers.
    ///
    /// # Safety
    /// A non-null `rows` must contain `feature_bytes` initialized bytes that
    /// remain live and unchanged for the duration of the borrow.
    pub unsafe fn encoded_features(&self) -> Option<&[u8]> {
        if self.rows.is_null() || self.feature_bytes == 0 {
            return None;
        }
        // SAFETY: The encoder supplies the length of its live allocation.
        Some(unsafe { core::slice::from_raw_parts(self.rows.cast(), self.feature_bytes) })
    }

    /// Returns the number of prompt positions occupied by this item's span.
    pub const fn span_length(&self) -> c_int {
        self.ntokens
    }

    /// Writes negative span keys for this item into `keys`.
    pub fn write_keys(&self, keys: &mut [c_int]) {
        if self.ntokens <= 0 {
            return;
        }
        let len = (self.ntokens as usize).min(keys.len());
        write_span_keys(self.hash, &mut keys[..len]);
    }
}

/// Copies `input` into `output`, replacing each `media_token` placeholder with the next item's
/// negative key span and recording each item's `start` offset.
///
/// Returns the total expanded token count even when `output` is shorter, writing nothing past
/// `output.len()`. Returns `None` if the placeholder count differs from `items.len()`.
pub fn expand_prompt(
    input: &[c_int],
    items: &mut [Media],
    output: &mut [c_int],
    media_token: c_int,
) -> Option<c_int> {
    let mut k = 0usize;
    let mut m: c_int = 0;
    let max = output.len();
    for &tok in input {
        if tok != media_token {
            if m >= 0 && (m as usize) < max {
                output[m as usize] = tok;
            }
            m += 1;
            continue;
        }
        let item = items.get_mut(k)?;
        let span = item.span_length();
        item.start = m;
        if span > 0 && m >= 0 && (m as usize).saturating_add(span as usize) <= max {
            let start = m as usize;
            item.write_keys(&mut output[start..start + span as usize]);
        }
        m += span;
        k += 1;
    }
    (k == items.len()).then_some(m)
}

/// Returns the number of positions in `im`'s prompt span.
///
/// # Safety
/// `im` must point to a live, initialized `Media`.
pub unsafe extern "C" fn media_span_length(im: *const Media) -> c_int {
    // SAFETY: Caller supplies a valid `Media` pointer.
    unsafe { (*im).span_length() }
}

/// Expands `n` prompt tokens from `input` into `out` (up to `max` tokens), replacing each
/// `media_token` with the span of `im[i]` and setting `im[i].start`.
///
/// Returns the full expanded token count, or `-1` if the placeholder count does not equal `nim`.
///
/// # Safety
/// `input` must be readable for `n` elements when `n > 0`. `im` must be writable for `nim`
/// elements when `nim > 0`. `out` must be writable for `max` elements when `max > 0` and
/// non-null.
pub unsafe extern "C" fn media_expand_prompt(
    input: *const c_int,
    n: c_int,
    im: *mut Media,
    nim: c_int,
    out: *mut c_int,
    max: c_int,
    media_token: c_int,
) -> c_int {
    if nim < 0 {
        return -1;
    }
    let in_slice = if n > 0 {
        // SAFETY: Caller provides `n` readable prompt tokens.
        unsafe { core::slice::from_raw_parts(input, n as usize) }
    } else {
        &[]
    };
    let items = if nim > 0 {
        // SAFETY: Caller provides `nim` writable `Media` entries.
        unsafe { core::slice::from_raw_parts_mut(im, nim as usize) }
    } else {
        &mut []
    };
    let out_slice = if max > 0 && !out.is_null() {
        // SAFETY: Caller provides `max` writable output token slots.
        unsafe { core::slice::from_raw_parts_mut(out, max as usize) }
    } else {
        &mut []
    };
    expand_prompt(in_slice, items, out_slice, media_token).unwrap_or(-1)
}

/// Frees a media item's patches, PCM buffer, and accounted feature rows, then zeroes all fields.
///
/// # Safety
/// `im` must point to a live `Media`. Non-null `patch` and `pcm` pointers must come from the C
/// heap allocator, and a non-null `rows` pointer must belong to `im.memory`.
pub unsafe extern "C" fn media_free(im: *mut Media) {
    // SAFETY: Releases owned allocations per struct contract and resets fields to zero.
    unsafe {
        libc::free((*im).patch.cast::<c_void>());
        libc::free((*im).pcm.cast::<c_void>());
        if !(*im).rows.is_null() {
            memory_host_free((*im).memory, (*im).rows.cast::<c_void>());
        }
        *im = Media::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{
        memory_free, memory_host_alloc, memory_new, memory_set_limit, memory_shared, memory_usage,
    };

    /// Placeholder token replaced by each media span during expansion tests.
    const PLACEHOLDER: c_int = 99;
    /// Ordinary prompt token preceding the first placeholder.
    const BEFORE: c_int = 5;
    /// Ordinary prompt token separating the two placeholders.
    const BETWEEN: c_int = 6;
    /// Ordinary prompt token following the second placeholder.
    const AFTER: c_int = 7;

    /// Export exactly the allocated rows, even with extra prompt markers.
    #[test]
    fn feature_export_follows_allocation_and_free() {
        let mut image = Media {
            ntokens: 10,
            th: 2,
            tw: 3,
            ..Media::default()
        };
        let memory = memory_new();
        // SAFETY: The shared slot outlives the image. The test writes the
        // entire allocation and drops the slice before releasing it.
        unsafe {
            assert!(image.encoded_features().is_none());
            let data = [7u16; 6];
            let bytes = size_of_val(&data);
            let rows = Media::allocate_features(&raw mut image, memory_shared(memory), bytes);
            ptr::copy_nonoverlapping(data.as_ptr(), rows, data.len());
            assert_eq!(
                image.encoded_features().unwrap(),
                data.map(u16::to_ne_bytes).as_flattened()
            );
            assert_eq!(memory_usage(memory).allocated, bytes as u64);
            media_free(&raw mut image);
            assert!(image.encoded_features().is_none());
            assert_eq!(memory_usage(memory).allocated, 0);
            memory_free(memory);
        }
    }

    #[test]
    fn span_keys_prompt_expansion_and_free() {
        let mut images = [
            Media {
                ntokens: 3,
                hash: 1234,
                ..Media::default()
            },
            Media {
                ntokens: 2,
                hash: 99,
                ..Media::default()
            },
        ];

        // SAFETY: All pointers reference live stack arrays and memory-owned allocations.
        unsafe {
            assert_eq!(media_span_length(&raw const images[0]), 3);

            let mut first = [0 as c_int; 3];
            let mut again = [0 as c_int; 3];
            let mut other = [0 as c_int; 3];
            images[0].write_keys(&mut first);
            images[0].write_keys(&mut again);
            let same_count = Media {
                ntokens: 3,
                hash: 4321,
                ..Media::default()
            };
            same_count.write_keys(&mut other);
            assert!(first.iter().all(|&k| k < 0));
            assert!(first[0] != first[1] && first[1] != first[2] && first[0] != first[2]);
            assert_eq!(first, again);
            assert_ne!(first, other);

            let prompt = [BEFORE, PLACEHOLDER, BETWEEN, PLACEHOLDER, AFTER];
            let mut out = [0 as c_int; 16];
            let mut keys0 = [0 as c_int; 3];
            let mut keys1 = [0 as c_int; 2];
            let count = media_expand_prompt(
                prompt.as_ptr(),
                5,
                images.as_mut_ptr(),
                2,
                out.as_mut_ptr(),
                16,
                PLACEHOLDER,
            );
            images[0].write_keys(&mut keys0);
            images[1].write_keys(&mut keys1);
            assert_eq!(count, 8);
            assert_eq!(out[0], BEFORE);
            assert_eq!(&out[1..4], &keys0);
            assert_eq!(out[4], BETWEEN);
            assert_eq!(&out[5..7], &keys1);
            assert_eq!(out[7], AFTER);
            assert_eq!(images[0].start, 1);
            assert_eq!(images[1].start, 5);

            assert_eq!(
                media_expand_prompt(
                    prompt.as_ptr(),
                    5,
                    images.as_mut_ptr(),
                    1,
                    out.as_mut_ptr(),
                    16,
                    PLACEHOLDER,
                ),
                -1
            );
            assert_eq!(
                media_expand_prompt(
                    prompt.as_ptr(),
                    3,
                    images.as_mut_ptr(),
                    2,
                    out.as_mut_ptr(),
                    16,
                    PLACEHOLDER,
                ),
                -1
            );

            let mut small = [0 as c_int; 4];
            let needed = media_expand_prompt(
                prompt.as_ptr(),
                5,
                images.as_mut_ptr(),
                2,
                small.as_mut_ptr(),
                3,
                PLACEHOLDER,
            );
            assert_eq!(needed, 8);
            assert_eq!(small[3], 0);

            let memory = memory_new();
            memory_set_limit(memory, 1 << 20);
            let shared = memory_shared(memory);
            let mut image = Media {
                ntokens: 4,
                patch: libc::malloc(64).cast::<u16>(),
                pcm: libc::malloc(32).cast::<f32>(),
                rows: memory_host_alloc(shared, 4096).cast::<u16>(),
                memory: shared,
                ..Media::default()
            };
            let held = memory_usage(memory).allocated;
            media_free(&raw mut image);
            assert!(held > 0);
            assert_eq!(memory_usage(memory).allocated, 0);
            assert!(image.patch.is_null());
            assert!(image.pcm.is_null());
            assert!(image.rows.is_null());
            assert_eq!(image.ntokens, 0);
            memory_free(memory);
        }
    }
}
