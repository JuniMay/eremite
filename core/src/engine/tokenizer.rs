//! Byte-level BPE tokenizer loaded from `tokenizer.json`.
//!
//! Input text passes through an optional NFC normalizer and a sequence of
//! isolating `Split` regular expressions executed by macOS `libicucore`, then
//! through heap-ordered byte-level BPE merges. Encoding locks internal regex
//! and scratch buffers so any thread may share a tokenizer safely.

use core::cmp::Reverse;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::sync::Mutex;

use serde_json::Value;

use crate::base::die_msg;

/// Byte marking a media item's position inside a rendered prompt.
pub const MEDIA_MARK_BYTE: u8 = 0xff;

/// Maximum number of isolating `Split` regular expressions supported per tokenizer.
const MAX_SPLITS: usize = 8;
/// Length of the inverse GPT-2 byte-level alphabet table (`256 + 68` remapped bytes).
const UNBYTE_LEN: usize = 324;
/// Number of distinct single-byte values that a byte-level vocabulary must cover.
const BYTE_COUNT: usize = 256;
/// ICU `U_BUFFER_OVERFLOW_ERROR` code returned during normalization preflight calls.
const ICU_BUFFER_OVERFLOW: i32 = 15;
/// SplitMix64 avalanche shift width used to hash BPE merge pairs.
const MIX_SHIFT: u32 = 33;
/// SplitMix64 odd multiplier used to hash BPE merge pairs.
const MIX_MULT: u64 = 0xff51_afd7_ed55_8ccd;
/// First Unicode scalar value requiring a UTF-16 surrogate pair.
const SUPPLEMENTAL_BASE: u32 = 0x10000;
/// Base code unit for UTF-16 high surrogates.
const HIGH_SURROGATE_BASE: u32 = 0xd800;
/// Base code unit for UTF-16 low surrogates.
const LOW_SURROGATE_BASE: u32 = 0xdc00;
/// Exclusive upper bound of UTF-16 surrogate code units.
const SURROGATE_END: u32 = 0xe000;
/// Mask extracting the low 10 bits of a supplemental scalar offset.
const SURROGATE_MASK: u32 = 0x03ff;
/// Bit shift selecting the high 10 bits of a supplemental scalar offset.
const SURROGATE_SHIFT: u32 = 10;
/// Unicode replacement character emitted for truncated trailing bytes.
const REPLACEMENT_CHAR: u32 = 0xfffd;
/// Exclusive upper bound of one-byte ASCII UTF-8 sequences.
const UTF8_1_LIMIT: u32 = 0x80;
/// Exclusive upper bound of two-byte UTF-8 sequences.
const UTF8_2_LIMIT: u32 = 0x800;
/// Two-byte UTF-8 lead threshold distinguishing 2-byte from 3-byte leaders.
const UTF8_2_LEAD_END: u8 = 0xe0;
/// Three-byte UTF-8 lead threshold distinguishing 3-byte from 4-byte leaders.
const UTF8_3_LEAD_END: u8 = 0xf0;
/// Mask for the 6 payload bits in a UTF-8 continuation byte.
const UTF8_CONT_MASK: u32 = 0x3f;
/// Prefix tag for a UTF-8 continuation byte.
const UTF8_CONT_TAG: u32 = 0x80;

/// Inverse GPT-2 byte-level alphabet mapping Unicode code points to raw bytes.
const UNBYTE: [u8; UNBYTE_LEN] = build_unbyte();

/// Builds the inverse GPT-2 byte-level alphabet table at compile time.
const fn build_unbyte() -> [u8; UNBYTE_LEN] {
    let mut table = [0u8; UNBYTE_LEN];
    let mut byte: usize = 0;
    let mut extra: usize = 0;
    while byte < BYTE_COUNT {
        let keep = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        if keep {
            table[byte] = byte as u8;
        } else {
            table[BYTE_COUNT + extra] = byte as u8;
            extra += 1;
        }
        byte += 1;
    }
    table
}

/// Selects how added token spellings and media markers are handled during encoding.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenizeMode {
    /// Encodes plain text; added token spellings remain literal text.
    Text = 0,
    /// Encodes added token spellings as their added token identifiers.
    Added = 1,
    /// Encodes added tokens except the image token, mapping `0xff` to the image token.
    Prompt = 2,
}

impl TokenizeMode {
    /// Converts a raw C integer into a validated encoding mode.
    fn from_raw(raw: c_int) -> Option<Self> {
        match raw {
            0 => Some(Self::Text),
            1 => Some(Self::Added),
            2 => Some(Self::Prompt),
            _ => None,
        }
    }
}

/// Classification of a token identifier in the tokenizer vocabulary.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenKind {
    /// Regular vocabulary token or unknown identifier.
    Regular = 0,
    /// Added token whose `special` flag is false.
    Added = 1,
    /// Added token whose `special` flag is true.
    Special = 2,
}

/// Opaque ICU regular expression handle from macOS `libicucore`.
#[repr(C)]
struct URegularExpression {
    /// Prevents external construction.
    _private: [u8; 0],
}

/// Opaque ICU normalizer handle from macOS `libicucore`.
#[repr(C)]
struct UNormalizer2 {
    /// Prevents external construction.
    _private: [u8; 0],
}

unsafe extern "C" {
    /// Compiles a UTF-16 regular expression pattern in `libicucore`.
    fn uregex_open(
        pattern: *const u16,
        length: i32,
        flags: u32,
        parse_error: *mut c_void,
        status: *mut i32,
    ) -> *mut URegularExpression;
    /// Releases a compiled ICU regular expression.
    fn uregex_close(regex: *mut URegularExpression);
    /// Attaches a UTF-16 input slice to a compiled ICU regular expression.
    fn uregex_setText(
        regex: *mut URegularExpression,
        text: *const u16,
        length: i32,
        status: *mut i32,
    );
    /// Advances the regular expression to the next match.
    fn uregex_findNext(regex: *mut URegularExpression, status: *mut i32) -> i8;
    /// Returns the starting UTF-16 unit index of the matched group.
    fn uregex_start(regex: *mut URegularExpression, group: i32, status: *mut i32) -> i32;
    /// Returns the exclusive ending UTF-16 unit index of the matched group.
    fn uregex_end(regex: *mut URegularExpression, group: i32, status: *mut i32) -> i32;
    /// Returns the singleton ICU NFC normalizer instance.
    fn unorm2_getNFCInstance(status: *mut i32) -> *const UNormalizer2;
    /// Normalizes a UTF-16 input slice into `dest`, returning the needed length.
    fn unorm2_normalize(
        normalizer: *const UNormalizer2,
        src: *const u16,
        length: i32,
        dest: *mut u16,
        capacity: i32,
        status: *mut i32,
    ) -> i32;
}

/// Aborts when an ICU status code represents an error (negative codes are warnings).
fn icu_check(status: i32, what: &str) {
    if status > 0 {
        die_msg(&format!("tokenizer: ICU {what} failed (error {status})"));
    }
}

/// Owned compiled ICU regular expression closed automatically on drop.
struct IcuRegex {
    /// Non-null compiled regex pointer from `libicucore`.
    raw: *mut URegularExpression,
}

// SAFETY: `IcuRegex` instances live inside a `Mutex` so only one thread uses them at once.
unsafe impl Send for IcuRegex {}

impl Drop for IcuRegex {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` came from `uregex_open` and is uniquely owned.
            unsafe { uregex_close(self.raw) };
        }
    }
}

/// Stored raw byte spelling of one vocabulary or added token with a trailing NUL.
struct Piece {
    /// Token bytes followed by one trailing NUL byte for C callers.
    bytes: Box<[u8]>,
    /// Logical byte count excluding the trailing NUL byte.
    len: c_int,
}

impl Piece {
    /// Creates an owned NUL-terminated piece preserving embedded NUL bytes.
    fn from_bytes(raw: &[u8]) -> Self {
        let len =
            c_int::try_from(raw.len()).unwrap_or_else(|_| die_msg("tokenizer: token too long"));
        let mut buf = Vec::with_capacity(raw.len() + 1);
        buf.extend_from_slice(raw);
        buf.push(0);
        Self {
            bytes: buf.into_boxed_slice(),
            len,
        }
    }
}

/// One entry from `added_tokens` in `tokenizer.json`.
struct AddedToken {
    /// Literal UTF-8 spelling of the added token.
    bytes: Box<[u8]>,
    /// Assigned token identifier.
    id: c_int,
    /// Whether `tokenizer.json` marks this added token as special.
    special: bool,
}

/// Slot in the open-addressed BPE merge lookup table.
#[derive(Clone, Copy, Default)]
struct MergeEntry {
    /// Packed `(left << 32 | right) + 1`, or `0` when unoccupied.
    pair: u64,
    /// Zero-based merge priority rank (lower ranks merge first).
    rank: i32,
    /// Token identifier produced by merging the pair.
    id: i32,
}

/// Open-addressed hash table mapping adjacent token pairs to merge ranks and outputs.
struct MergeTable {
    /// Power-of-two array of linear-probed merge slots.
    entries: Vec<MergeEntry>,
    /// Bitmask equal to `entries.len() - 1`.
    mask: usize,
}

impl MergeTable {
    /// Allocates an empty merge table sized for at least twice `count` entries.
    fn with_capacity(count: usize) -> Self {
        let mut cap = 1usize;
        let needed = count.saturating_mul(2);
        while cap < needed {
            cap = cap
                .checked_mul(2)
                .unwrap_or_else(|| die_msg("out of memory"));
        }
        Self {
            entries: vec![MergeEntry::default(); cap],
            mask: cap - 1,
        }
    }

    /// Inserts a merge mapping `(left, right) -> (rank, id)` keeping the first entry on duplicates.
    fn insert(&mut self, left: i32, right: i32, rank: i32, id: i32) {
        let key = pair_key(left, right);
        let stored = key + 1;
        let mut idx = (mix_u64(key) as usize) & self.mask;
        while self.entries[idx].pair != 0 {
            idx = (idx + 1) & self.mask;
        }
        self.entries[idx] = MergeEntry {
            pair: stored,
            rank,
            id,
        };
    }

    /// Returns `(rank, id)` for `(left, right)` if a merge exists.
    #[inline]
    fn get(&self, left: i32, right: i32) -> Option<(i32, i32)> {
        let key = pair_key(left, right);
        let stored = key + 1;
        let mut idx = (mix_u64(key) as usize) & self.mask;
        loop {
            let entry = self.entries[idx];
            if entry.pair == 0 {
                return None;
            }
            if entry.pair == stored {
                return Some((entry.rank, entry.id));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Packs two non-negative token identifiers into one 64-bit merge key.
#[inline]
fn pair_key(left: i32, right: i32) -> u64 {
    ((left as u32 as u64) << 32) | u64::from(right as u32)
}

/// Mixes a 64-bit integer key for open-addressed merge hashing.
#[inline]
fn mix_u64(mut x: u64) -> u64 {
    x ^= x >> MIX_SHIFT;
    x = x.wrapping_mul(MIX_MULT);
    x ^ (x >> MIX_SHIFT)
}

/// Mutable regex handles and reusable BPE buffers guarded by a mutex.
struct EncodeScratch {
    /// Compiled isolating `Split` regexes in pipeline order.
    splits: Vec<IcuRegex>,
    /// Active symbol identifier at each byte index (`-1` once merged away).
    sym: Vec<i32>,
    /// Previous active index in the intrusive doubly linked byte list (`-1` at head).
    prv: Vec<i32>,
    /// Next active index in the intrusive doubly linked byte list (`-1` at tail).
    nxt: Vec<i32>,
    /// Min-heap of candidate merges ordered by `(rank, position)`.
    heap: BinaryHeap<Reverse<(i32, i32)>>,
    /// Primary UTF-16 span buffer used during regex splitting.
    spans_a: Vec<(usize, usize)>,
    /// Secondary UTF-16 span buffer swapped with `spans_a` between regexes.
    spans_b: Vec<(usize, usize)>,
    /// Reusable UTF-8 buffer for decoding one regex-isolated span.
    piece: Vec<u8>,
}

/// Byte-level BPE tokenizer loaded from a checkpoint directory.
pub struct Tokenizer {
    /// Map from decoded raw token byte sequences to vocabulary identifiers.
    vocab: HashMap<Box<[u8]>, i32>,
    /// Direct lookup table for the 256 single-byte token identifiers.
    byte_ids: [i32; BYTE_COUNT],
    /// Open-addressed BPE merge rank table.
    merges: MergeTable,
    /// Per-id raw token byte spellings indexed by token id.
    pieces: Vec<Option<Piece>>,
    /// Added token spellings and flags in `tokenizer.json` order.
    added: Vec<AddedToken>,
    /// Token id emitted for `MEDIA_MARK_BYTE` in prompt mode, or `-1` when absent.
    image: c_int,
    /// Whether input text is normalized with ICU NFC before splitting.
    nfc: bool,
    /// Whether whole pre-tokenized pieces matching `vocab` skip BPE merges.
    ignore_merges: bool,
    /// Per-tokenizer mutex protecting ICU regex handles and scratch storage.
    scratch: Mutex<EncodeScratch>,
}

/// Returns whether a JSON field is a string equal to `expected`.
fn is_str(value: Option<&Value>, expected: &str) -> bool {
    matches!(value, Some(Value::String(actual)) if actual == expected)
}

/// Returns whether a JSON field is absent, `null`, or `false`.
fn is_false(value: Option<&Value>) -> bool {
    matches!(value, None | Some(Value::Null) | Some(Value::Bool(false)))
}

/// Returns whether a JSON field is absent, `null`, or an empty string.
fn is_empty(value: Option<&Value>) -> bool {
    matches!(value, None | Some(Value::Null))
        || matches!(value, Some(Value::String(text)) if text.is_empty())
}

/// Extracts a 32-bit signed token id from a JSON number or aborts.
fn json_id(value: Option<&Value>, message: &str) -> i32 {
    let Some(v) = value else {
        die_msg(message);
    };
    if let Some(i) = v.as_i64() {
        i32::try_from(i).unwrap_or_else(|_| die_msg(message))
    } else if let Some(f) = v.as_f64() {
        f as i32
    } else {
        die_msg(message)
    }
}

/// Decodes a GPT-2 byte-level token spelling into raw bytes.
fn decode_byte_alphabet(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let cp = ch as usize;
        if cp >= UNBYTE_LEN {
            die_msg("tokenizer: invalid byte-alphabet token");
        }
        out.push(UNBYTE[cp]);
    }
    out
}

/// Converts UTF-8 bytes into UTF-16 code units with bounds-checked fallback for invalid bytes.
fn utf8_to_utf16(bytes: &[u8]) -> Vec<u16> {
    if let Ok(text) = core::str::from_utf8(bytes) {
        return text.encode_utf16().collect();
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b0 = bytes[i];
        let (cp, step) = if u32::from(b0) < UTF8_1_LIMIT {
            (u32::from(b0), 1)
        } else if b0 < UTF8_2_LEAD_END && i + 1 < bytes.len() {
            (
                ((u32::from(b0) & 0x1f) << 6) | (u32::from(bytes[i + 1]) & UTF8_CONT_MASK),
                2,
            )
        } else if b0 < UTF8_3_LEAD_END && i + 2 < bytes.len() {
            (
                ((u32::from(b0) & 0x0f) << 12)
                    | ((u32::from(bytes[i + 1]) & UTF8_CONT_MASK) << 6)
                    | (u32::from(bytes[i + 2]) & UTF8_CONT_MASK),
                3,
            )
        } else if i + 3 < bytes.len() {
            (
                ((u32::from(b0) & 0x07) << 18)
                    | ((u32::from(bytes[i + 1]) & UTF8_CONT_MASK) << 12)
                    | ((u32::from(bytes[i + 2]) & UTF8_CONT_MASK) << 6)
                    | (u32::from(bytes[i + 3]) & UTF8_CONT_MASK),
                4,
            )
        } else {
            (REPLACEMENT_CHAR, 1)
        };
        i += step;
        if cp >= SUPPLEMENTAL_BASE {
            let offset = cp - SUPPLEMENTAL_BASE;
            out.push((HIGH_SURROGATE_BASE + (offset >> SURROGATE_SHIFT)) as u16);
            out.push((LOW_SURROGATE_BASE + (offset & SURROGATE_MASK)) as u16);
        } else {
            out.push(cp as u16);
        }
    }
    out
}

/// Converts UTF-16 code units into UTF-8 bytes inside `out`.
fn utf16_to_utf8(units: &[u16], out: &mut Vec<u8>) {
    out.clear();
    let mut i = 0usize;
    while i < units.len() {
        let mut code = u32::from(units[i]);
        if (HIGH_SURROGATE_BASE..LOW_SURROGATE_BASE).contains(&code) && i + 1 < units.len() {
            let next = u32::from(units[i + 1]);
            if (LOW_SURROGATE_BASE..SURROGATE_END).contains(&next) {
                code = SUPPLEMENTAL_BASE
                    + ((code - HIGH_SURROGATE_BASE) << SURROGATE_SHIFT)
                    + (next - LOW_SURROGATE_BASE);
                i += 1;
            }
        }
        i += 1;
        if code < UTF8_1_LIMIT {
            out.push(code as u8);
        } else if code < UTF8_2_LIMIT {
            out.push((0xc0 | (code >> 6)) as u8);
            out.push((UTF8_CONT_TAG | (code & UTF8_CONT_MASK)) as u8);
        } else if code < SUPPLEMENTAL_BASE {
            out.push((0xe0 | (code >> 12)) as u8);
            out.push((UTF8_CONT_TAG | ((code >> 6) & UTF8_CONT_MASK)) as u8);
            out.push((UTF8_CONT_TAG | (code & UTF8_CONT_MASK)) as u8);
        } else {
            out.push((0xf0 | (code >> 18)) as u8);
            out.push((UTF8_CONT_TAG | ((code >> 12) & UTF8_CONT_MASK)) as u8);
            out.push((UTF8_CONT_TAG | ((code >> 6) & UTF8_CONT_MASK)) as u8);
            out.push((UTF8_CONT_TAG | (code & UTF8_CONT_MASK)) as u8);
        }
    }
}

/// Compiles one UTF-8 regex string with ICU.
fn compile_regex(pattern: &str) -> IcuRegex {
    let mut units = utf8_to_utf16(pattern.as_bytes());
    let len = i32::try_from(units.len()).unwrap_or_else(|_| die_msg("tokenizer: regex too long"));
    units.push(0);
    let mut status: i32 = 0;
    // SAFETY: `units` holds `len` valid UTF-16 code units plus a trailing NUL.
    let raw = unsafe { uregex_open(units.as_ptr(), len, 0, ptr::null_mut(), &raw mut status) };
    icu_check(status, "regex compilation");
    IcuRegex { raw }
}

/// Validates the `tokenizer.json` pipeline and returns `(nfc, ignore_merges, splits)`.
fn parse_pipeline(root: &Value, path: &str) -> (bool, bool, Vec<IcuRegex>) {
    let mut nfc = false;
    if let Some(norm) = root.get("normalizer")
        && !norm.is_null()
    {
        if is_str(norm.get("type"), "NFC") {
            nfc = true;
        } else {
            let empty_seq = is_str(norm.get("type"), "Sequence")
                && matches!(norm.get("normalizers"), Some(Value::Array(items)) if items.is_empty());
            if !empty_seq {
                die_msg(&format!("{path}: a normalizer other than NFC"));
            }
        }
    }

    let pre = root.get("pre_tokenizer");
    let steps = pre
        .and_then(|p| p.get("pretokenizers"))
        .and_then(Value::as_array);
    let Some(steps) = steps
        .filter(|items| !items.is_empty() && is_str(pre.and_then(|p| p.get("type")), "Sequence"))
    else {
        die_msg(&format!(
            "{path}: a pre-tokenizer other than Split regexes and ByteLevel"
        ));
    };

    let mut splits = Vec::new();
    let last = steps.len() - 1;
    for (index, step) in steps.iter().enumerate() {
        if index == last {
            if !is_str(step.get("type"), "ByteLevel")
                || !is_false(step.get("add_prefix_space"))
                || !is_false(step.get("use_regex"))
            {
                die_msg(&format!(
                    "{path}: the pre-tokenizer does not end with ByteLevel (no prefix space, no regex)"
                ));
            }
            continue;
        }
        let pattern = step
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(Value::as_str);
        if !is_str(step.get("type"), "Split")
            || !is_str(step.get("behavior"), "Isolated")
            || !is_false(step.get("invert"))
            || splits.len() == MAX_SPLITS
        {
            die_msg(&format!(
                "{path}: pre-tokenizer step {} is not an isolating Split regex",
                index + 1
            ));
        }
        let Some(regex_text) = pattern else {
            die_msg(&format!(
                "{path}: pre-tokenizer step {} is not an isolating Split regex",
                index + 1
            ));
        };
        splits.push(compile_regex(regex_text));
    }

    let model = root.get("model");
    let ignore_merges = matches!(
        model.and_then(|m| m.get("ignore_merges")),
        Some(Value::Bool(true))
    );
    if !is_str(model.and_then(|m| m.get("type")), "BPE")
        || !is_false(model.and_then(|m| m.get("byte_fallback")))
        || !is_empty(model.and_then(|m| m.get("continuing_subword_prefix")))
        || !is_empty(model.and_then(|m| m.get("end_of_word_suffix")))
        || !is_false(model.and_then(|m| m.get("fuse_unk")))
        || !is_empty(model.and_then(|m| m.get("unk_token")))
    {
        die_msg(&format!("{path}: BPE settings this tokenizer does not run"));
    }

    (nfc, ignore_merges, splits)
}

impl Tokenizer {
    /// Opens and validates `dir/tokenizer.json` with an optional literal image token spelling.
    pub fn open(dir: &str, image: Option<&str>) -> Self {
        let path = format!("{dir}/tokenizer.json");
        let data = fs::read(&path).unwrap_or_else(|_| die_msg(&format!("cannot open {path}")));
        let root: Value = serde_json::from_slice(&data)
            .unwrap_or_else(|err| die_msg(&format!("invalid JSON: {err}")));
        let model = root.get("model");
        let vocab_obj = model
            .and_then(|m| m.get("vocab"))
            .and_then(Value::as_object);
        let merges_arr = model
            .and_then(|m| m.get("merges"))
            .and_then(Value::as_array);
        let added_arr = root.get("added_tokens").and_then(Value::as_array);
        let (Some(vocab_obj), Some(merges_arr), Some(added_arr)) =
            (vocab_obj, merges_arr, added_arr)
        else {
            die_msg(&format!("{path}: no vocabulary, merges or added tokens"));
        };

        let (nfc, ignore_merges, splits) = parse_pipeline(&root, &path);

        let mut nvocab: i32 = 0;
        for value in vocab_obj.values() {
            let id = json_id(Some(value), "tokenizer: vocabulary id out of range");
            if id >= nvocab {
                nvocab = id
                    .checked_add(1)
                    .unwrap_or_else(|| die_msg("tokenizer: vocabulary id out of range"));
            }
        }

        let mut added = Vec::with_capacity(added_arr.len());
        let mut image_id: c_int = -1;
        for entry in added_arr {
            let Some(content) = entry.get("content").and_then(Value::as_str) else {
                die_msg(&format!("{path}: added token missing content"));
            };
            let id = json_id(entry.get("id"), "tokenizer: added token id out of range");
            if !is_false(entry.get("lstrip"))
                || !is_false(entry.get("rstrip"))
                || !is_false(entry.get("single_word"))
                || (nfc && !is_false(entry.get("normalized")))
            {
                die_msg(&format!(
                    "{path}: added token {content} strips, matches words or is normalized"
                ));
            }
            let special = matches!(entry.get("special"), Some(Value::Bool(true)));
            if id >= nvocab {
                nvocab = id
                    .checked_add(1)
                    .unwrap_or_else(|| die_msg("tokenizer: vocabulary id out of range"));
            }
            if image == Some(content) {
                image_id = id;
            }
            added.push(AddedToken {
                bytes: content.as_bytes().to_vec().into_boxed_slice(),
                id,
                special,
            });
        }
        if let Some(wanted) = image
            && image_id < 0
        {
            die_msg(&format!("{path}: no image token {wanted}"));
        }

        let mut pieces: Vec<Option<Piece>> = Vec::with_capacity(nvocab as usize);
        pieces.resize_with(nvocab as usize, || None);
        for token in &added {
            if token.id >= 0 {
                pieces[token.id as usize] = Some(Piece::from_bytes(&token.bytes));
            }
        }

        let mut vocab: HashMap<Box<[u8]>, i32> = HashMap::with_capacity(vocab_obj.len());
        let mut byte_ids = [-1i32; BYTE_COUNT];
        for (key, value) in vocab_obj {
            let id = json_id(Some(value), "tokenizer: vocabulary id out of range");
            if id < 0 {
                die_msg("tokenizer: vocabulary id out of range");
            }
            if pieces[id as usize].is_some() {
                continue;
            }
            let decoded = decode_byte_alphabet(key);
            let piece = Piece::from_bytes(&decoded);
            if decoded.len() == 1 && byte_ids[decoded[0] as usize] < 0 {
                byte_ids[decoded[0] as usize] = id;
            }
            vocab.entry(decoded.into_boxed_slice()).or_insert(id);
            pieces[id as usize] = Some(piece);
        }

        let mut merges = MergeTable::with_capacity(merges_arr.len());
        let mut combined = Vec::new();
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (left, right) = match entry {
                Value::String(text) => text
                    .split_once(' ')
                    .unwrap_or_else(|| die_msg("tokenizer: a merge without a space")),
                Value::Array(pair) if pair.len() == 2 => {
                    match (pair[0].as_str(), pair[1].as_str()) {
                        (Some(l), Some(r)) => (l, r),
                        _ => die_msg("tokenizer: a merge of an unknown form"),
                    }
                }
                _ => die_msg("tokenizer: a merge of an unknown form"),
            };
            let left_raw = decode_byte_alphabet(left);
            let right_raw = decode_byte_alphabet(right);
            combined.clear();
            combined.extend_from_slice(&left_raw);
            combined.extend_from_slice(&right_raw);
            let ia = vocab.get(left_raw.as_slice()).copied();
            let ib = vocab.get(right_raw.as_slice()).copied();
            let id = vocab.get(combined.as_slice()).copied();
            let (Some(ia), Some(ib), Some(id)) = (ia, ib, id) else {
                die_msg(&format!("tokenizer: bad merge {left} {right}"));
            };
            let rank_i32 =
                i32::try_from(rank).unwrap_or_else(|_| die_msg("tokenizer: too many merges"));
            merges.insert(ia, ib, rank_i32, id);
        }

        for (byte, &id) in byte_ids.iter().enumerate() {
            if id < 0 {
                die_msg(&format!("{path}: no token for byte {byte}"));
            }
        }

        Self {
            vocab,
            byte_ids,
            merges,
            pieces,
            added,
            image: image_id,
            nfc,
            ignore_merges,
            scratch: Mutex::new(EncodeScratch {
                splits,
                sym: Vec::new(),
                prv: Vec::new(),
                nxt: Vec::new(),
                heap: BinaryHeap::new(),
                spans_a: Vec::new(),
                spans_b: Vec::new(),
                piece: Vec::new(),
            }),
        }
    }

    /// Runs heap-ordered byte-level BPE on `piece`, writing token ids into `out`.
    fn run_bpe(&self, scratch: &mut EncodeScratch, out: &mut [c_int]) -> usize {
        let len = scratch.piece.len();
        if len == 0 {
            return 0;
        }
        if self.ignore_merges
            && let Some(&id) = self.vocab.get(scratch.piece.as_slice())
        {
            if out.is_empty() {
                die_msg("prompt too long");
            }
            out[0] = id;
            return 1;
        }
        let len_i32 = i32::try_from(len).unwrap_or_else(|_| die_msg("prompt too long"));
        scratch.sym.clear();
        scratch.prv.clear();
        scratch.nxt.clear();
        scratch.heap.clear();
        scratch.sym.reserve(len);
        scratch.prv.reserve(len);
        scratch.nxt.reserve(len);
        for (i, &byte) in scratch.piece.iter().enumerate() {
            let idx = i as i32;
            scratch.sym.push(self.byte_ids[usize::from(byte)]);
            scratch.prv.push(idx - 1);
            scratch
                .nxt
                .push(if idx + 1 < len_i32 { idx + 1 } else { -1 });
        }
        for i in 0..len.saturating_sub(1) {
            let next = scratch.nxt[i];
            if next >= 0
                && let Some((rank, _)) = self.merges.get(scratch.sym[i], scratch.sym[next as usize])
            {
                scratch.heap.push(Reverse((rank, i as i32)));
            }
        }
        while let Some(Reverse((rank, pos))) = scratch.heap.pop() {
            let i = pos as usize;
            let left_sym = scratch.sym[i];
            let j = scratch.nxt[i];
            if left_sym < 0 || j < 0 {
                continue;
            }
            let ju = j as usize;
            let Some((cur_rank, merged_id)) = self.merges.get(left_sym, scratch.sym[ju]) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            scratch.sym[i] = merged_id;
            scratch.sym[ju] = -1;
            let after = scratch.nxt[ju];
            scratch.nxt[i] = after;
            if after >= 0 {
                scratch.prv[after as usize] = pos;
            }
            let prev = scratch.prv[i];
            if prev >= 0 {
                let pu = prev as usize;
                let pn = scratch.nxt[pu];
                if pn >= 0
                    && let Some((prank, _)) =
                        self.merges.get(scratch.sym[pu], scratch.sym[pn as usize])
                {
                    scratch.heap.push(Reverse((prank, prev)));
                }
            }
            if after >= 0
                && let Some((nrank, _)) =
                    self.merges.get(scratch.sym[i], scratch.sym[after as usize])
            {
                scratch.heap.push(Reverse((nrank, pos)));
            }
        }
        let mut written = 0usize;
        let mut cur: i32 = 0;
        while cur >= 0 {
            if written >= out.len() {
                die_msg("prompt too long");
            }
            let idx = cur as usize;
            out[written] = scratch.sym[idx];
            written += 1;
            cur = scratch.nxt[idx];
        }
        written
    }

    /// Normalizes, splits with ICU regexes, and BPE-encodes a plain text segment.
    fn encode_plain(&self, scratch: &mut EncodeScratch, text: &[u8], out: &mut [c_int]) -> usize {
        if text.is_empty() {
            return 0;
        }
        let mut units = utf8_to_utf16(text);
        if self.nfc {
            let src_len = i32::try_from(units.len()).unwrap_or_else(|_| die_msg("prompt too long"));
            let mut status: i32 = 0;
            // SAFETY: Calls ICU's singleton NFC getter and two-pass normalization preflight.
            unsafe {
                let normalizer = unorm2_getNFCInstance(&raw mut status);
                icu_check(status, "NFC");
                let need = unorm2_normalize(
                    normalizer,
                    units.as_ptr(),
                    src_len,
                    ptr::null_mut(),
                    0,
                    &raw mut status,
                );
                if status != ICU_BUFFER_OVERFLOW {
                    icu_check(status, "NFC");
                }
                let need_usize =
                    usize::try_from(need).unwrap_or_else(|_| die_msg("tokenizer: ICU NFC failed"));
                let mut normalized = vec![0u16; need_usize + 1];
                status = 0;
                let actual = unorm2_normalize(
                    normalizer,
                    units.as_ptr(),
                    src_len,
                    normalized.as_mut_ptr(),
                    need,
                    &raw mut status,
                );
                icu_check(status, "NFC");
                normalized.truncate(actual as usize);
                units = normalized;
            }
        }
        scratch.spans_a.clear();
        scratch.spans_a.push((0, units.len()));
        for split in &scratch.splits {
            let regex = split.raw;
            scratch.spans_b.clear();
            for &(base, end) in &scratch.spans_a {
                let size = end - base;
                if size == 0 {
                    continue;
                }
                let size_i32 = i32::try_from(size).unwrap_or_else(|_| die_msg("prompt too long"));
                let mut status: i32 = 0;
                let mut consumed = 0usize;
                // SAFETY: `units[base..base + size]` stays alive and immutable across matching.
                unsafe {
                    uregex_setText(regex, units.as_ptr().add(base), size_i32, &raw mut status);
                    icu_check(status, "regex input");
                    while uregex_findNext(regex, &raw mut status) != 0 {
                        let start = uregex_start(regex, 0, &raw mut status);
                        let stop = uregex_end(regex, 0, &raw mut status);
                        icu_check(status, "regex matching");
                        let start_u = start as usize;
                        let stop_u = stop as usize;
                        if start_u > consumed {
                            scratch.spans_b.push((base + consumed, base + start_u));
                        }
                        if stop_u > start_u {
                            scratch.spans_b.push((base + start_u, base + stop_u));
                        }
                        consumed = stop_u;
                    }
                    icu_check(status, "regex matching");
                }
                if consumed < size {
                    scratch.spans_b.push((base + consumed, base + size));
                }
            }
            core::mem::swap(&mut scratch.spans_a, &mut scratch.spans_b);
        }
        let spans = core::mem::take(&mut scratch.spans_a);
        let mut written = 0usize;
        for &(start, end) in &spans {
            utf16_to_utf8(&units[start..end], &mut scratch.piece);
            written += self.run_bpe(scratch, &mut out[written..]);
        }
        scratch.spans_a = spans;
        written
    }

    /// Returns the vocabulary size (highest token identifier plus one).
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Returns the raw byte slice for `id`, or an empty slice when unknown or empty.
    pub fn token_bytes(&self, id: c_int) -> &[u8] {
        if id >= 0
            && let Some(Some(piece)) = self.pieces.get(id as usize)
            && piece.len > 0
        {
            return &piece.bytes[..piece.len as usize];
        }
        &[]
    }

    /// Returns whether `id` is a regular, added, or special token.
    pub fn token_kind(&self, id: c_int) -> TokenKind {
        for entry in &self.added {
            if entry.id == id {
                return if entry.special {
                    TokenKind::Special
                } else {
                    TokenKind::Added
                };
            }
        }
        TokenKind::Regular
    }

    /// Returns the identifier of the added token matching `target`, if present.
    pub fn find_added(&self, target: &[u8]) -> Option<c_int> {
        self.added
            .iter()
            .find(|entry| entry.bytes.as_ref() == target)
            .map(|entry| entry.id)
    }

    /// Returns the identifier of the added token matching `special`, or exits the process.
    pub fn require_added(&self, special: &[u8]) -> c_int {
        match self.find_added(special) {
            Some(id) => id,
            None => {
                let label = String::from_utf8_lossy(special);
                die_msg(&format!("no special token {label}"));
            }
        }
    }

    /// Encodes `input` under `mode` into `out`, returning the count of token identifiers written.
    pub fn encode_slice(&self, input: &[u8], mode: TokenizeMode, out: &mut [c_int]) -> c_int {
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0usize;
        let mut start = 0usize;
        if mode != TokenizeMode::Text {
            let mut i = 0usize;
            while i < input.len() {
                let (id, skip) = if mode == TokenizeMode::Prompt && input[i] == MEDIA_MARK_BYTE {
                    if self.image < 0 {
                        die_msg("an image's place in a prompt for a model without images");
                    }
                    (self.image, 1usize)
                } else {
                    let rest = &input[i..];
                    let mut best: Option<&AddedToken> = None;
                    for token in &self.added {
                        if mode == TokenizeMode::Prompt && token.id == self.image {
                            continue;
                        }
                        if rest.starts_with(&token.bytes)
                            && best.is_none_or(|prev| token.bytes.len() > prev.bytes.len())
                        {
                            best = Some(token);
                        }
                    }
                    match best {
                        Some(token) => (token.id, token.bytes.len()),
                        None => {
                            i += 1;
                            continue;
                        }
                    }
                };
                written += self.encode_plain(&mut scratch, &input[start..i], &mut out[written..]);
                if written >= out.len() {
                    die_msg("prompt too long");
                }
                out[written] = id;
                written += 1;
                i += skip;
                start = i;
            }
        }
        written += self.encode_plain(&mut scratch, &input[start..], &mut out[written..]);
        written as c_int
    }
}

/// Opens `dir/tokenizer.json`, treating `image` (when non-null) as the image token spelling.
///
/// # Safety
/// `dir` must be a valid NUL-terminated UTF-8 path; `image` must be null or NUL-terminated UTF-8.
pub unsafe extern "C" fn tokenizer_open(
    dir: *const c_char,
    image: *const c_char,
) -> *mut Tokenizer {
    // SAFETY: Caller passes valid NUL-terminated strings.
    let dir_str = unsafe { CStr::from_ptr(dir) }.to_string_lossy();
    let image_owned = if image.is_null() {
        None
    } else {
        // SAFETY: Checked non-null; caller passes valid NUL-terminated string.
        Some(unsafe { CStr::from_ptr(image) }.to_string_lossy())
    };
    Box::into_raw(Box::new(Tokenizer::open(
        dir_str.as_ref(),
        image_owned.as_deref(),
    )))
}

/// Closes and frees a tokenizer created for a checkpoint.
///
/// # Safety
/// `tokenizer` must be null or a live pointer returned by `tokenizer_open` with no active callers.
pub unsafe extern "C" fn tokenizer_close(tokenizer: *mut Tokenizer) {
    if !tokenizer.is_null() {
        // SAFETY: Reclaims the owned `Tokenizer` box once.
        unsafe { drop(Box::from_raw(tokenizer)) };
    }
}

/// Returns the vocabulary size (highest token identifier plus one).
///
/// # Safety
/// `t` must point to a live `Tokenizer`.
pub unsafe extern "C" fn tokenizer_vocab_size(t: *const Tokenizer) -> c_int {
    // SAFETY: Caller supplies a live `Tokenizer`.
    unsafe { (*t).vocab_size() as c_int }
}

/// Encodes `len` raw bytes (including embedded NULs) under `mode` into at most `max` ids in `out`.
///
/// # Safety
/// `t` must be live; when `len > 0`, `text` must point to `len` readable bytes;
/// when `max > 0`, `out` must point to `max` writable `c_int` elements.
pub unsafe extern "C" fn tokenizer_encode_bytes(
    t: *mut Tokenizer,
    text: *const c_char,
    len: usize,
    mode: c_int,
    out: *mut c_int,
    max: c_int,
) -> c_int {
    let Some(parsed_mode) = TokenizeMode::from_raw(mode) else {
        die_msg(&format!("tokenizer: encode mode {mode}"));
    };
    let input = if len == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `text` points to `len` valid bytes.
        unsafe { core::slice::from_raw_parts(text.cast::<u8>(), len) }
    };
    let output = if max <= 0 {
        &mut []
    } else {
        // SAFETY: Caller guarantees `out` points to `max` writable ints.
        unsafe { core::slice::from_raw_parts_mut(out, max as usize) }
    };
    // SAFETY: Caller supplies a live `Tokenizer`; encoding acquires its internal mutex.
    unsafe { (&*t).encode_slice(input, parsed_mode, output) }
}

/// Encodes a NUL-terminated string while recognizing added token spellings.
///
/// # Safety
/// `t` must be live, `text` must be NUL-terminated, and `out` must hold `max` writable ints.
pub unsafe extern "C" fn tokenizer_encode_with_added(
    t: *mut Tokenizer,
    text: *const c_char,
    out: *mut c_int,
    max: c_int,
) -> c_int {
    // SAFETY: Caller passes valid NUL-terminated `text` and writable `out`.
    unsafe {
        let len = CStr::from_ptr(text).to_bytes().len();
        tokenizer_encode_bytes(t, text, len, TokenizeMode::Added as c_int, out, max)
    }
}

/// Encodes a rendered NUL-terminated prompt with added tokens and `0xff` media markers.
///
/// # Safety
/// `t` must be live, `text` must be NUL-terminated, and `out` must hold `max` writable ints.
pub unsafe extern "C" fn tokenizer_encode_prompt(
    t: *mut Tokenizer,
    text: *const c_char,
    out: *mut c_int,
    max: c_int,
) -> c_int {
    // SAFETY: Caller passes valid NUL-terminated `text` and writable `out`.
    unsafe {
        let len = CStr::from_ptr(text).to_bytes().len();
        tokenizer_encode_bytes(t, text, len, TokenizeMode::Prompt as c_int, out, max)
    }
}

/// Returns the raw byte pointer for `id` and writes its byte length to `*len`.
///
/// Unknown identifiers produce length `0` and an empty NUL-terminated string.
///
/// # Safety
/// `t` must point to a live `Tokenizer` and `len` must be a valid writable pointer.
pub unsafe extern "C" fn tokenizer_token_bytes(
    t: *const Tokenizer,
    id: c_int,
    len: *mut c_int,
) -> *const c_char {
    // SAFETY: Caller provides live `t` and writable `len`.
    unsafe {
        let tok = &*t;
        if id >= 0
            && let Some(Some(piece)) = tok.pieces.get(id as usize)
            && piece.len > 0
        {
            *len = piece.len;
            return piece.bytes.as_ptr().cast::<c_char>();
        }
        *len = 0;
        c"".as_ptr()
    }
}

/// Returns whether `id` is a regular, added, or special token.
///
/// # Safety
/// `t` must point to a live `Tokenizer`.
pub unsafe extern "C" fn tokenizer_token_kind(t: *const Tokenizer, id: c_int) -> TokenKind {
    // SAFETY: Caller provides a live `Tokenizer`.
    unsafe { (&*t).token_kind(id) }
}

/// Returns the identifier of the added token matching `text[..len]`, or `-1` if absent.
///
/// # Safety
/// `t` must point to a live `Tokenizer`; when `len > 0`, `text` must point to `len` readable bytes.
pub unsafe extern "C" fn tokenizer_find_added(
    t: *const Tokenizer,
    text: *const c_char,
    len: usize,
) -> c_int {
    let target = if len == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `text` holds `len` readable bytes.
        unsafe { core::slice::from_raw_parts(text.cast::<u8>(), len) }
    };
    // SAFETY: Caller provides a live `Tokenizer`.
    unsafe { (&*t).find_added(target).unwrap_or(-1) }
}

/// Returns the identifier of the added token spelled `special`, or terminates the process.
///
/// # Safety
/// `t` must point to a live `Tokenizer` and `special` must be a valid NUL-terminated string.
pub unsafe extern "C" fn tokenizer_require_added(
    t: *const Tokenizer,
    special: *const c_char,
) -> c_int {
    // SAFETY: Caller passes live `t` and valid NUL-terminated `special`.
    unsafe {
        let bytes = CStr::from_ptr(special).to_bytes();
        (&*t).require_added(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::path::PathBuf;

    /// Maximum run of spaces represented by a single merged token in the space-merge test.
    const MOST_SPACES: usize = 256;
    /// GPT-2 byte-level Unicode character encoding an ASCII space (`0x20`).
    const SPACE_GLYPH: char = '\u{0120}';

    /// Creates a unique temporary directory for one tokenizer test.
    fn make_temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("eremite-tokenizer-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp tokenizer dir");
        dir
    }

    /// Formats the GPT-2 byte-level vocabulary entries for bytes `0..256`.
    fn base_byte_vocab() -> serde_json::Map<String, Value> {
        let mut map = serde_json::Map::new();
        let mut extra: u32 = 0;
        for byte in 0u32..256 {
            let keep = matches!(byte, 33..=126 | 161..=172 | 174..=255);
            let cp = if keep {
                byte
            } else {
                let mapped = 256 + extra;
                extra += 1;
                mapped
            };
            let ch = char::from_u32(cp).expect("valid byte-level code point");
            map.insert(ch.to_string(), Value::from(byte));
        }
        map
    }

    #[test]
    fn space_run_merges_encode_and_decode_exact_bytes() {
        let dir = make_temp_dir("spaces");
        let mut vocab = base_byte_vocab();
        let mut spaces = 2usize;
        let mut next_id = 256u32;
        while spaces <= MOST_SPACES {
            let key: String = core::iter::repeat_n(SPACE_GLYPH, spaces).collect();
            vocab.insert(key, Value::from(next_id));
            spaces *= 2;
            next_id += 1;
        }
        let mut merges = Vec::new();
        let mut half = 1usize;
        while half < MOST_SPACES {
            let part: String = core::iter::repeat_n(SPACE_GLYPH, half).collect();
            merges.push(serde_json::json!([part, part]));
            half *= 2;
        }
        let doc = serde_json::json!({
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": "\\s+|\\S+" },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    }
                ]
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        fs::write(dir.join("tokenizer.json"), doc.to_string()).expect("write tokenizer.json");

        let run = " ".repeat(MOST_SPACES);
        let mut ids = [0 as c_int; 8];
        let tok = Tokenizer::open(dir.to_str().expect("utf8 path"), None);
        assert_eq!(tok.vocab_size(), 256 + 8);
        let n = tok.encode_slice(run.as_bytes(), TokenizeMode::Text, &mut ids);
        assert_eq!(n, 1);
        assert_eq!(ids[0], 256 + 7);

        let n = tok.encode_slice(b"a  b", TokenizeMode::Text, &mut ids);
        assert_eq!(n, 3);
        assert_eq!(&ids[..3], &[c_int::from(b'a'), 256, c_int::from(b'b')]);

        assert_eq!(tok.token_bytes(256 + 7), run.as_bytes());
        assert!(tok.token_bytes(9999).is_empty());

        let mut length: c_int = 0;
        // SAFETY: `tok` and `length` point to live stack values.
        unsafe {
            let bytes = tokenizer_token_bytes(&raw const tok, 256 + 7, &raw mut length);
            assert_eq!(length as usize, MOST_SPACES);
            let slice = core::slice::from_raw_parts(bytes.cast::<u8>(), length as usize);
            assert_eq!(slice, run.as_bytes());

            let empty = tokenizer_token_bytes(&raw const tok, 9999, &raw mut length);
            assert_eq!(length, 0);
            assert_eq!(*empty, 0);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nfc_added_tokens_prompt_mode_and_embedded_nul_work() {
        let dir = make_temp_dir("modes");
        let mut vocab = base_byte_vocab();
        vocab.insert("ab".to_string(), Value::from(256));
        vocab.insert("abc".to_string(), Value::from(257));
        // Duplicate added token entry inside `model.vocab` must remain literal UTF-8.
        vocab.insert("<|bos|>".to_string(), Value::from(258));
        let doc = serde_json::json!({
            "added_tokens": [
                {
                    "id": 258,
                    "content": "<|bos|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                },
                {
                    "id": 259,
                    "content": "<|img|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false
                },
                {
                    "id": 260,
                    "content": "<|img|><|x|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false
                }
            ],
            "normalizer": { "type": "NFC" },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": "\\s+|\\S+" },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "use_regex": false
                    }
                ]
            },
            "model": {
                "type": "BPE",
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": ["a b", "ab c"]
            }
        });
        fs::write(dir.join("tokenizer.json"), doc.to_string()).expect("write tokenizer.json");
        let c_dir = CString::new(dir.to_str().expect("utf8 path")).expect("cstr path");
        let mut ids = [0 as c_int; 64];

        // SAFETY: Valid C strings, writable output array, and live tokenizer pointer.
        unsafe {
            let tok = tokenizer_open(c_dir.as_ptr(), c"<|img|>".as_ptr());
            assert_eq!(tokenizer_token_kind(tok, 256), TokenKind::Regular);
            assert_eq!(tokenizer_token_kind(tok, 258), TokenKind::Special);
            assert_eq!(tokenizer_token_kind(tok, 259), TokenKind::Added);
            assert_eq!(tokenizer_require_added(tok, c"<|bos|>".as_ptr()), 258);
            assert_eq!(tokenizer_find_added(tok, c"missing".as_ptr(), 7), -1);

            // Added mode picks longest overlapping added token `<|img|><|x|>`.
            let n = tokenizer_encode_with_added(
                tok,
                c"<|bos|><|img|><|x|>abc".as_ptr(),
                ids.as_mut_ptr(),
                64,
            );
            assert_eq!(&ids[..n as usize], &[258, 260, 257]);

            // Prompt mode maps 0xff to `<|img|>` and keeps literal `<|img|>` as text.
            let n =
                tokenizer_encode_prompt(tok, c"<|bos|>\xff<|img|>".as_ptr(), ids.as_mut_ptr(), 64);
            assert_eq!(ids[0], 258);
            assert_eq!(ids[1], 259);
            assert!(n > 3);
            assert!(!ids[2..n as usize].contains(&259));

            // NFC normalizes decomposed `e + U+0301` identically to precomposed `U+00E9`.
            let decomposed = "e\u{0301}";
            let precomposed = "\u{00e9}";
            let mut ids_a = [0 as c_int; 8];
            let mut ids_b = [0 as c_int; 8];
            let na = tokenizer_encode_bytes(
                tok,
                decomposed.as_ptr().cast::<c_char>(),
                decomposed.len(),
                TokenizeMode::Text as c_int,
                ids_a.as_mut_ptr(),
                8,
            );
            let nb = tokenizer_encode_bytes(
                tok,
                precomposed.as_ptr().cast::<c_char>(),
                precomposed.len(),
                TokenizeMode::Text as c_int,
                ids_b.as_mut_ptr(),
                8,
            );
            assert_eq!(na, nb);
            assert_eq!(&ids_a[..na as usize], &ids_b[..nb as usize]);

            // Embedded NUL bytes survive `tokenizer_encode_bytes`.
            let with_nul = b"a\0b";
            let nn = tokenizer_encode_bytes(
                tok,
                with_nul.as_ptr().cast::<c_char>(),
                with_nul.len(),
                TokenizeMode::Text as c_int,
                ids.as_mut_ptr(),
                64,
            );
            assert_eq!(
                &ids[..nn as usize],
                &[c_int::from(b'a'), 0, c_int::from(b'b')]
            );

            tokenizer_close(tok);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_encode_mode_terminates_process() {
        const ENV_KEY: &str = "EREMITE_TEST_TOKENIZER_BAD_MODE_DIR";
        if let Ok(dir_str) = std::env::var(ENV_KEY) {
            let c_dir = CString::new(dir_str).expect("cstr path");
            let mut out = [0 as c_int; 4];
            // SAFETY: Intentionally passes invalid mode `99` in isolated child process.
            unsafe {
                let tok = tokenizer_open(c_dir.as_ptr(), ptr::null());
                let _ = tokenizer_encode_bytes(tok, c"a".as_ptr(), 1, 99, out.as_mut_ptr(), 4);
            }
            return;
        }
        let dir = make_temp_dir("bad-mode");
        let doc = serde_json::json!({
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "use_regex": false
                    }
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": base_byte_vocab(),
                "merges": []
            }
        });
        fs::write(dir.join("tokenizer.json"), doc.to_string()).expect("write tokenizer.json");
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "engine::tokenizer::tests::invalid_encode_mode_terminates_process",
            ])
            .env(ENV_KEY, &dir)
            .output()
            .expect("spawn child test");
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(output.status.code(), Some(1));
    }
}
