//! Engram n-gram hashing layout and tokenizer-derived Unicode token normalization.

use core::ffi::{c_char, c_int, c_void};
use core::mem::{offset_of, size_of};
use core::ptr;
use std::collections::HashMap;

use crate::base::die_msg;
use crate::engine::tokenizer::{
    TokenKind, Tokenizer, tokenizer_close, tokenizer_open, tokenizer_token_bytes,
    tokenizer_token_kind, tokenizer_vocab_size,
};

/// Number of Engram multiplier constants (two layers times four n-gram positions).
const MULTIPLIER_COUNT: usize = 8;
/// Total prime moduli and table offsets (two layers times three n-gram orders times eight heads).
const PRIME_COUNT: usize = 48;
/// Prime entries belonging to one Engram layer (`3 * 8`).
const LAYER_PRIMES: usize = 24;
/// Required raw vocabulary size for the DeepSeek V4.1 Flash Engram layout.
const EXPECTED_VOCAB: c_int = 129_280;
/// Required compressed normalized vocabulary size for the supported checkpoint.
const EXPECTED_NORMALIZED_VOCAB: i32 = 99_092;
/// Token identifier whose normalized entry serves as the Engram pad ID.
const PAD_TOKEN_ID: usize = 2;
/// Starting integer immediately below the first searched Engram hash modulus.
const PRIME_SEARCH_START: i64 = 15_999_999;
/// ICU `U_BUFFER_OVERFLOW_ERROR` returned by preflight length queries.
const ICU_BUFFER_OVERFLOW: i32 = 15;
/// First ICU general-category code for combining marks (`U_NON_SPACING_MARK`).
const ICU_MARK_MIN: i8 = 6;
/// Last ICU general-category code for combining marks (`U_COMBINING_SPACING_MARK`).
const ICU_MARK_MAX: i8 = 8;
/// UTF-8 encoding of U+FFFD replacement character.
const UTF8_REPLACEMENT: [u8; 3] = [0xef, 0xbf, 0xbd];
/// Private-use sentinel codepoint mapped to ASCII space after trimming.
const SPACE_SENTINEL: i32 = 0xe000;
/// Start of UTF-16 high-surrogate code unit range.
const HIGH_SURROGATE_MIN: i32 = 0xd800;
/// End of UTF-16 high-surrogate code unit range.
const HIGH_SURROGATE_MAX: i32 = 0xdbff;
/// Start of UTF-16 low-surrogate code unit range.
const LOW_SURROGATE_MIN: i32 = 0xdc00;
/// First supplementary Unicode scalar value above the BMP.
const SUPPLEMENTARY_BASE: i32 = 0x10000;
/// Reference hash multipliers generated from seeds `10007 * layer_id`.
const REFERENCE_MULTIPLIERS: [i64; MULTIPLIER_COUNT] = [
    76_632_096_046_245,
    4_839_876_093_313,
    35_959_672_319_349,
    73_987_337_458_391,
    67_716_810_739_261,
    51_510_806_800_915,
    30_921_347_202_721,
    82_619_226_485_591,
];

/// Opaque ICU normalizer handle from macOS `libicucore`.
#[repr(C)]
struct UNormalizer2 {
    /// Prevents external construction.
    _private: [u8; 0],
}

unsafe extern "C" {
    /// Allocates zeroed C-heap memory or terminates the process on failure.
    fn xmalloc(n: usize) -> *mut c_void;
    /// Returns the singleton ICU NFKC normalizer instance.
    fn unorm2_getNFKCInstance(status: *mut i32) -> *const UNormalizer2;
    /// Returns the singleton ICU NFD normalizer instance.
    fn unorm2_getNFDInstance(status: *mut i32) -> *const UNormalizer2;
    /// Normalizes a UTF-16 input slice into `dest`, returning the needed length.
    fn unorm2_normalize(
        normalizer: *const UNormalizer2,
        src: *const u16,
        length: i32,
        dest: *mut u16,
        capacity: i32,
        status: *mut i32,
    ) -> i32;
    /// Decodes UTF-8 bytes into UTF-16 code units.
    fn u_strFromUTF8(
        dest: *mut u16,
        dest_capacity: i32,
        dest_length: *mut i32,
        src: *const c_char,
        src_length: i32,
        status: *mut i32,
    ) -> *mut u16;
    /// Returns the ICU general-category code for `codepoint`.
    fn u_charType(codepoint: i32) -> i8;
    /// Returns the simple lowercase mapping of `codepoint`.
    fn u_tolower(codepoint: i32) -> i32;
    /// Returns non-zero when `codepoint` has the Unicode `White_Space` property.
    fn u_isUWhiteSpace(codepoint: i32) -> i8;
}

/// Engram n-gram hashing parameters and raw-to-normalized token map.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Engram {
    /// Per-layer rolling-hash multipliers for n-gram positions `0..4`.
    pub multipliers: [i64; MULTIPLIER_COUNT],
    /// Prime moduli across both layers, three n-gram orders, and eight heads.
    pub primes: [i64; PRIME_COUNT],
    /// Cumulative table row offsets within each Engram layer's embedding table.
    pub offsets: [i64; PRIME_COUNT],
    /// Normalized pad identifier used for out-of-range or image-span positions.
    pub pad: i32,
    /// Number of raw vocabulary entries stored in `map`.
    pub count: i32,
    /// Heap-allocated mapping from raw token ID to normalized ID (`free`-able).
    pub map: *mut i32,
}

impl Engram {
    /// Returns an all-zero uninitialized [`Engram`] descriptor suitable for `static mut`.
    pub const fn zeroed() -> Self {
        Self {
            multipliers: [0; MULTIPLIER_COUNT],
            primes: [0; PRIME_COUNT],
            offsets: [0; PRIME_COUNT],
            pad: 0,
            count: 0,
            map: ptr::null_mut(),
        }
    }
}

impl Default for Engram {
    fn default() -> Self {
        Self::zeroed()
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(offset_of!(Engram, multipliers) == 0);
    assert!(offset_of!(Engram, primes) == 64);
    assert!(offset_of!(Engram, offsets) == 448);
    assert!(offset_of!(Engram, pad) == 832);
    assert!(offset_of!(Engram, count) == 836);
    assert!(offset_of!(Engram, map) == 840);
    assert!(size_of::<Engram>() == 848);
};

/// Encodes `c` into UTF-8 bytes matching the reference four-branch encoder.
fn append_codepoint(out: &mut Vec<u8>, c: u32) {
    if c < 128 {
        out.push(c as u8);
    } else if c < 2048 {
        out.push((0xc0 | (c >> 6)) as u8);
        out.push((0x80 | (c & 63)) as u8);
    } else if c < 65_536 {
        out.push((0xe0 | (c >> 12)) as u8);
        out.push((0x80 | ((c >> 6) & 63)) as u8);
        out.push((0x80 | (c & 63)) as u8);
    } else {
        out.push((0xf0 | (c >> 18)) as u8);
        out.push((0x80 | ((c >> 12) & 63)) as u8);
        out.push((0x80 | ((c >> 6) & 63)) as u8);
        out.push((0x80 | (c & 63)) as u8);
    }
}

/// Applies an ICU `UNormalizer2` transform to `input` and returns normalized UTF-16 units.
///
/// # Safety
/// `normalizer` must be a valid ICU `UNormalizer2` singleton pointer.
unsafe fn normalize_utf16(normalizer: *const UNormalizer2, input: &[u16]) -> Vec<u16> {
    let mut error = 0i32;
    let in_len = input.len() as i32;
    // SAFETY: Preflight query passes null destination and zero capacity.
    let size = unsafe {
        unorm2_normalize(
            normalizer,
            input.as_ptr(),
            in_len,
            ptr::null_mut(),
            0,
            &raw mut error,
        )
    };
    if error > 0 && error != ICU_BUFFER_OVERFLOW {
        die_msg("Engram normalization failed");
    }
    let mut out = vec![0u16; (size + 1) as usize];
    error = 0;
    // SAFETY: `out` has capacity `size + 1` matching the preflight length plus NUL.
    let written = unsafe {
        unorm2_normalize(
            normalizer,
            input.as_ptr(),
            in_len,
            out.as_mut_ptr(),
            size + 1,
            &raw mut error,
        )
    };
    if error > 0 {
        die_msg("Engram normalization failed");
    }
    out.truncate(written.max(0) as usize);
    out
}

/// Encodes non-UTF-8 or replacement-containing regular tokens through GPT-2 byte-level mapping.
///
/// # Safety
/// `tokenizer` must point to a live [`Tokenizer`].
unsafe fn original_key(tokenizer: *const Tokenizer, id: c_int, raw: &[u8]) -> Vec<u8> {
    // SAFETY: Caller supplies a live `Tokenizer`.
    if unsafe { tokenizer_token_kind(tokenizer, id) } != TokenKind::Regular {
        return raw.to_vec();
    }
    let mut map = [0u32; 256];
    let mut next = 256u32;
    for (b, slot) in map.iter_mut().enumerate() {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
        if printable {
            *slot = b as u32;
        } else {
            *slot = next;
            next += 1;
        }
    }
    let mut out = Vec::with_capacity(raw.len() * 2);
    for &byte in raw {
        append_codepoint(&mut out, map[usize::from(byte)]);
    }
    out
}

/// Computes the normalized UTF-8 lookup key for vocabulary token `id`.
///
/// # Safety
/// `tokenizer`, `nfkc`, and `nfd` must point to live initialized objects.
unsafe fn normalized_key(
    tokenizer: *const Tokenizer,
    id: c_int,
    nfkc: *const UNormalizer2,
    nfd: *const UNormalizer2,
) -> Vec<u8> {
    let mut length: c_int = 0;
    // SAFETY: Caller supplies a live `Tokenizer`; `length` is writable.
    let text = unsafe { tokenizer_token_bytes(tokenizer, id, &raw mut length) };
    let raw = if length > 0 {
        // SAFETY: `tokenizer_token_bytes` guarantees `length` readable bytes.
        unsafe { core::slice::from_raw_parts(text.cast::<u8>(), length as usize) }
    } else {
        &[]
    };

    let mut error = 0i32;
    let mut size = 0i32;
    // SAFETY: Preflight UTF-8 decoding query with null output buffer.
    unsafe {
        u_strFromUTF8(
            ptr::null_mut(),
            0,
            &raw mut size,
            text,
            length,
            &raw mut error,
        );
    }
    let has_replacement = raw
        .windows(UTF8_REPLACEMENT.len())
        .any(|w| w == UTF8_REPLACEMENT);
    if (error > 0 && error != ICU_BUFFER_OVERFLOW) || has_replacement {
        // SAFETY: Caller supplies a live `Tokenizer`.
        return unsafe { original_key(tokenizer, id, raw) };
    }

    let mut utf16 = vec![0u16; (size + 1) as usize];
    error = 0;
    // SAFETY: `utf16` holds `size + 1` writable code units.
    unsafe {
        u_strFromUTF8(
            utf16.as_mut_ptr(),
            size + 1,
            &raw mut size,
            text,
            length,
            &raw mut error,
        );
    }
    if error > 0 {
        die_msg("Engram token decoding failed");
    }
    utf16.truncate(size.max(0) as usize);

    // SAFETY: `nfkc` and `nfd` are valid ICU normalizer instances.
    let utf16 = unsafe {
        let after_nfkc = normalize_utf16(nfkc, &utf16);
        normalize_utf16(nfd, &after_nfkc)
    };

    let mut points = Vec::with_capacity(utf16.len());
    let mut i = 0usize;
    while i < utf16.len() {
        let mut c = i32::from(utf16[i]);
        if (HIGH_SURROGATE_MIN..=HIGH_SURROGATE_MAX).contains(&c) && i + 1 < utf16.len() {
            i += 1;
            c = SUPPLEMENTARY_BASE
                + ((c - HIGH_SURROGATE_MIN) << 10)
                + (i32::from(utf16[i]) - LOW_SURROGATE_MIN);
        }
        i += 1;
        // SAFETY: ICU character property helpers accept any 32-bit codepoint value.
        let category = unsafe { u_charType(c) };
        if (ICU_MARK_MIN..=ICU_MARK_MAX).contains(&category) {
            continue;
        }
        // SAFETY: `u_tolower` is a pure ICU lookup function.
        c = unsafe { u_tolower(c) };
        if c == i32::from(b' ')
            || c == i32::from(b'\t')
            || c == i32::from(b'\r')
            || c == i32::from(b'\n')
        {
            if points.last().copied() == Some(i32::from(b' ')) {
                continue;
            }
            c = i32::from(b' ');
        }
        points.push(c);
    }

    let mut first = 0usize;
    let mut last = points.len();
    if !(points.len() == 1 && points[0] == i32::from(b' ')) {
        // SAFETY: `u_isUWhiteSpace` is a pure ICU lookup function.
        unsafe {
            while first < last && u_isUWhiteSpace(points[first]) != 0 {
                first += 1;
            }
            while last > first && u_isUWhiteSpace(points[last - 1]) != 0 {
                last -= 1;
            }
        }
    }

    let mut out = Vec::with_capacity((last - first) * 2);
    for &pt in &points[first..last] {
        let cp = if pt == SPACE_SENTINEL {
            u32::from(b' ')
        } else {
            pt as u32
        };
        append_codepoint(&mut out, cp);
    }
    if out.is_empty() {
        out.extend_from_slice(raw);
    }
    out
}

/// Returns whether `n` is a prime integer.
fn is_prime(n: i64) -> bool {
    if n < 2 || (n & 1) == 0 {
        return n == 2;
    }
    let mut d = 3i64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// Computes the Engram normalization map and hash primes from `checkpoint`'s tokenizer.
///
/// # Safety
/// `layout` must be a valid writable pointer and `checkpoint` must be a valid NUL-terminated
/// directory path string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engram_init(layout: *mut Engram, checkpoint: *const c_char) {
    // SAFETY: Zeroes `*layout`, opens the checkpoint tokenizer, and allocates `layout.map`.
    unsafe {
        ptr::write(layout, Engram::zeroed());
        let tokenizer = tokenizer_open(checkpoint, ptr::null());
        let count = tokenizer_vocab_size(tokenizer);
        (*layout).count = count;
        if count != EXPECTED_VOCAB {
            die_msg("unsupported Engram vocabulary size");
        }
        let map = xmalloc((count as usize) * size_of::<i32>()).cast::<i32>();
        (*layout).map = map;

        let mut error = 0i32;
        let nfkc = unorm2_getNFKCInstance(&raw mut error);
        let nfd = unorm2_getNFDInstance(&raw mut error);
        if error > 0 {
            die_msg("Engram normalizers are unavailable");
        }

        let mut table: HashMap<Vec<u8>, i32> = HashMap::with_capacity((count as usize) * 2);
        let mut unique = 0i32;
        for id in 0..count {
            let key = normalized_key(tokenizer, id, nfkc, nfd);
            let assigned = *table.entry(key).or_insert_with(|| {
                let next_id = unique;
                unique += 1;
                next_id
            });
            *map.add(id as usize) = assigned;
        }
        drop(table);
        tokenizer_close(tokenizer);

        if unique != EXPECTED_NORMALIZED_VOCAB {
            die_msg(&format!(
                "Engram normalized vocabulary differs from the supported checkpoint: {unique}"
            ));
        }

        (*layout).multipliers = REFERENCE_MULTIPLIERS;
        let mut current = PRIME_SEARCH_START;
        for i in 0..PRIME_COUNT {
            loop {
                current += 1;
                if is_prime(current) {
                    break;
                }
            }
            (*layout).primes[i] = current;
            (*layout).offsets[i] = if !i.is_multiple_of(LAYER_PRIMES) {
                (*layout).offsets[i - 1] + (*layout).primes[i - 1]
            } else {
                0
            };
        }
        (*layout).pad = *map.add(PAD_TOKEN_ID);
    }
}

/// Releases `layout.map` and zeroes all fields of `*layout`.
///
/// # Safety
/// `layout` must point to a live [`Engram`] whose `map` is null or allocated by [`engram_init`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engram_free(layout: *mut Engram) {
    // SAFETY: Caller provides a valid `Engram` pointer owning `layout.map`.
    unsafe {
        libc::free((*layout).map.cast::<c_void>());
        ptr::write(layout, Engram::zeroed());
    }
}
