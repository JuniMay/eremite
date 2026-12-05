//! Context-lookup drafting from earlier occurrences of recent committed tokens.
//!
//! Two chained hash tables index 12-token and 4-token suffix keys across the
//! committed token history. Negative token identifiers mark media spans and
//! are never indexed, matched, or drafted.

use core::ffi::c_int;
use core::ptr;

use crate::bytes::MAX_DRAFT_CEILING;

/// Maximum number of draft tokens returned in one proposal.
pub const CONTEXT_LOOKUP_DRAFTS: usize = MAX_DRAFT_CEILING as usize;
/// Maximum backward suffix match length counted in tokens.
pub const CONTEXT_LOOKUP_MATCH: usize = 64;
/// Maximum earlier occurrences inspected per hash index.
pub const CONTEXT_LOOKUP_SEARCH: usize = 64;
/// Maximum supported token history capacity.
pub const CONTEXT_LOOKUP_MAX_CAPACITY: usize = 1_048_576;

/// Smallest hash-table bucket count (power of two).
const MIN_BUCKETS: usize = 64;
/// Largest hash-table bucket count (power of two).
const MAX_BUCKETS: usize = 65_536;
/// Suffix key width for the primary long-match index.
const LONG_KEY: usize = 12;
/// Suffix key width for the secondary short-match index.
const SHORT_KEY: usize = 4;
/// Required match length after two consecutive empty verifications.
const STRICT_MATCH_MIN: usize = 16;
/// Consecutive zero-acceptance verifications needed to trigger strict matching.
const MISS_STREAK_LIMIT: u8 = 2;
/// Number of parallel hash indexes (long and short).
const INDEX_COUNT: usize = 2;
/// Golden-ratio constant seeding and combining per-token hashes.
const HASH_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
/// Left bit shift used when folding a token into the running hash.
const HASH_SHIFT_LEFT: u32 = 6;
/// Right bit shift used when folding a token into the running hash.
const HASH_SHIFT_RIGHT: u32 = 2;
/// Bit shift used in the final 64-bit avalanche mix.
const MIX_SHIFT: u32 = 33;
/// First odd multiplier of the final 64-bit avalanche mix.
const MIX_MULT_A: u64 = 0xff51_afd7_ed55_8ccd;
/// Second odd multiplier of the final 64-bit avalanche mix.
const MIX_MULT_B: u64 = 0xc4ce_b9fe_1a85_ec53;
/// Sentinel indicating the end of a hash bucket chain.
const EMPTY_LINK: i32 = -1;

/// Draft proposal copied from a matched continuation in the token history.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContextDraft {
    /// Number of valid draft tokens stored in `tokens`.
    pub count: c_int,
    /// Length in tokens of the matched history suffix.
    pub matched: c_int,
    /// Start index in the history where the drafted continuation begins, or `-1`.
    pub source: c_int,
    /// Total candidate occurrences inspected while searching.
    pub examined: c_int,
    /// Drafted continuation tokens copied from the history.
    pub tokens: [i32; CONTEXT_LOOKUP_DRAFTS],
}

impl Default for ContextDraft {
    fn default() -> Self {
        Self {
            count: 0,
            matched: 0,
            source: -1,
            examined: 0,
            tokens: [0; CONTEXT_LOOKUP_DRAFTS],
        }
    }
}

/// History of committed tokens indexed by 12-token and 4-token hash chains.
pub struct ContextLookup {
    /// Maximum number of committed tokens that fit in `history`.
    capacity: usize,
    /// Current number of committed tokens stored in `history`.
    count: usize,
    /// Bucket count of each hash table (always a power of two).
    buckets: usize,
    /// True immediately after a non-empty proposal was accepted in full.
    hot: bool,
    /// Count of consecutive non-empty proposals with zero accepted tokens, capped at 2.
    misses: u8,
    /// Committed token sequence buffer of length `capacity`.
    history: Box<[i32]>,
    /// Previous-occurrence chain arrays for long (`0`) and short (`1`) keys.
    previous: [Box<[i32]>; INDEX_COUNT],
    /// Bucket head arrays for long (`0`) and short (`1`) keys.
    heads: [Box<[i32]>; INDEX_COUNT],
}

/// Allocates a boxed `i32` slice filled with `fill`, returning `None` if memory is exhausted.
fn try_alloc_i32(len: usize, fill: i32) -> Option<Box<[i32]>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, fill);
    Some(buf.into_boxed_slice())
}

/// Computes the hash bucket index for the `width` tokens ending at `end` inclusive.
fn hash_bucket(buckets: usize, tokens: &[i32], end: usize, width: usize) -> usize {
    let mut x = HASH_SEED;
    for &tok in &tokens[end + 1 - width..=end] {
        let term = u64::from(tok as u32)
            .wrapping_add(HASH_SEED)
            .wrapping_add(x << HASH_SHIFT_LEFT)
            .wrapping_add(x >> HASH_SHIFT_RIGHT);
        x ^= term;
    }
    x ^= x >> MIX_SHIFT;
    x = x.wrapping_mul(MIX_MULT_A);
    x ^= x >> MIX_SHIFT;
    x = x.wrapping_mul(MIX_MULT_B);
    x ^= x >> MIX_SHIFT;
    ((x as u32) & ((buckets - 1) as u32)) as usize
}

impl ContextLookup {
    /// Creates an empty lookup holding up to `capacity` tokens (`1..=1_048_576`).
    pub fn new(capacity: usize) -> Option<Self> {
        if !(1..=CONTEXT_LOOKUP_MAX_CAPACITY).contains(&capacity) {
            return None;
        }
        let mut buckets = MIN_BUCKETS;
        while buckets < capacity && buckets < MAX_BUCKETS {
            buckets *= 2;
        }
        let history = try_alloc_i32(capacity, 0)?;
        let prev_long = try_alloc_i32(capacity, EMPTY_LINK)?;
        let prev_short = try_alloc_i32(capacity, EMPTY_LINK)?;
        let heads_long = try_alloc_i32(buckets, EMPTY_LINK)?;
        let heads_short = try_alloc_i32(buckets, EMPTY_LINK)?;
        Some(Self {
            capacity,
            count: 0,
            buckets,
            hot: false,
            misses: 0,
            history,
            previous: [prev_long, prev_short],
            heads: [heads_long, heads_short],
        })
    }

    /// Clears the committed token history, hash tables, and verification feedback state.
    pub fn reset(&mut self) {
        self.count = 0;
        self.hot = false;
        self.misses = 0;
        self.heads[0].fill(EMPTY_LINK);
        self.heads[1].fill(EMPTY_LINK);
    }

    /// Appends `tokens` to the history, returning `false` without changes if they do not fit.
    pub fn append(&mut self, tokens: &[i32]) -> bool {
        if tokens.len() > self.capacity - self.count {
            return false;
        }
        for &tok in tokens {
            let at = self.count;
            self.count += 1;
            self.history[at] = tok;
            for (index, width) in [(0, LONG_KEY), (1, SHORT_KEY)] {
                self.previous[index][at] = EMPTY_LINK;
                let valid =
                    at + 1 >= width && self.history[at + 1 - width..=at].iter().all(|&t| t >= 0);
                if valid {
                    let h = hash_bucket(self.buckets, &self.history, at, width);
                    self.previous[index][at] = self.heads[index][h];
                    self.heads[index][h] = at as i32;
                }
            }
        }
        true
    }

    /// Searches the long index first, and the short index only when `allow_short` holds and the
    /// long index produced no draft.
    fn lookup_match(&self, max_drafts: c_int, minimum: usize, allow_short: bool) -> ContextDraft {
        let mut out = ContextDraft::default();
        if self.count < SHORT_KEY || max_drafts <= 0 {
            return out;
        }
        let limit = (max_drafts as usize).min(CONTEXT_LOOKUP_DRAFTS);
        let end = self.count - 1;
        for (index, width) in [(0, LONG_KEY), (1, SHORT_KEY)] {
            if index == 1 && (!allow_short || out.count > 0) {
                break;
            }
            if self.count < width || self.history[end + 1 - width..=end].iter().any(|&t| t < 0) {
                continue;
            }
            let previous = &self.previous[index];
            let heads = &self.heads[index];
            let mut at = heads[hash_bucket(self.buckets, &self.history, end, width)];
            if at == end as i32 {
                at = previous[at as usize];
            }
            let mut examined = 0usize;
            while at >= 0 && examined < CONTEXT_LOOKUP_SEARCH {
                let pos = at as usize;
                at = previous[pos];
                examined += 1;
                out.examined += 1;
                if self.history[pos + 1 - width..=pos] != self.history[end + 1 - width..=end] {
                    continue;
                }
                let mut matched = width;
                while matched < CONTEXT_LOOKUP_MATCH
                    && matched <= pos
                    && self.history[pos - matched] >= 0
                    && self.history[pos - matched] == self.history[end - matched]
                {
                    matched += 1;
                }
                if matched < minimum || matched < out.matched as usize {
                    continue;
                }
                let mut count = 0usize;
                while count < limit
                    && pos + 1 + count < self.count
                    && self.history[pos + 1 + count] >= 0
                {
                    count += 1;
                }
                if count == 0 || (matched == out.matched as usize && count <= out.count as usize) {
                    continue;
                }
                out.matched = matched as c_int;
                out.source = (pos + 1) as c_int;
                out.count = count as c_int;
                out.tokens[..count].copy_from_slice(&self.history[pos + 1..pos + 1 + count]);
            }
        }
        out
    }

    /// Proposes up to `max_drafts` tokens using the current feedback-adjusted match threshold.
    pub fn propose(&self, max_drafts: c_int) -> ContextDraft {
        let minimum = if self.hot {
            SHORT_KEY
        } else if self.misses >= MISS_STREAK_LIMIT {
            STRICT_MATCH_MIN
        } else {
            LONG_KEY
        };
        self.lookup_match(max_drafts, minimum, minimum == SHORT_KEY)
    }

    /// Records verification feedback for one pass, returning `false` on invalid counts.
    pub fn record_verification(&mut self, offered: c_int, accepted: c_int) -> bool {
        let max_drafts = CONTEXT_LOOKUP_DRAFTS as c_int;
        if !(0..=max_drafts).contains(&offered) || !(0..=offered).contains(&accepted) {
            return false;
        }
        if offered == 0 {
            return true;
        }
        self.hot = accepted == offered;
        self.misses = if accepted != 0 {
            0
        } else {
            (self.misses + 1).min(MISS_STREAK_LIMIT)
        };
        true
    }
}

/// Allocates a context lookup for up to `capacity` tokens, or returns null on invalid input or OOM.
#[unsafe(no_mangle)]
pub extern "C" fn context_lookup_new(capacity: c_int) -> *mut ContextLookup {
    if capacity < 1 {
        return ptr::null_mut();
    }
    match ContextLookup::new(capacity as usize) {
        Some(lookup) => Box::into_raw(Box::new(lookup)),
        None => ptr::null_mut(),
    }
}

/// Frees a context lookup allocation, ignoring null pointers.
///
/// # Safety
/// `lookup` must be null or a pointer previously allocated by the lookup constructor and not yet
/// freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn context_lookup_free(lookup: *mut ContextLookup) {
    if !lookup.is_null() {
        // SAFETY: Reclaims the allocation produced with `Box::into_raw`.
        unsafe { drop(Box::from_raw(lookup)) };
    }
}

/// Clears the history and hash indexes stored inside `lookup`.
///
/// # Safety
/// `lookup` must point to a live `ContextLookup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn context_lookup_reset(lookup: *mut ContextLookup) {
    if lookup.is_null() {
        return;
    }
    // SAFETY: Caller supplies a live, exclusively accessed `ContextLookup`.
    unsafe { (*lookup).reset() };
}

/// Appends `count` tokens to `lookup`, returning `1` on success or `0` on invalid input or full
/// capacity.
///
/// # Safety
/// `lookup` may be null. When `count > 0`, `tokens` must be null (rejected with `0`) or readable
/// for `count` contiguous `i32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn context_lookup_append(
    lookup: *mut ContextLookup,
    tokens: *const i32,
    count: c_int,
) -> c_int {
    if lookup.is_null() || count < 0 || (count > 0 && tokens.is_null()) {
        return 0;
    }
    let slice = if count == 0 {
        &[]
    } else {
        // SAFETY: `count > 0` and `tokens` is non-null and valid for `count` reads.
        unsafe { core::slice::from_raw_parts(tokens, count as usize) }
    };
    // SAFETY: `lookup` is non-null and valid for exclusive access.
    c_int::from(unsafe { (*lookup).append(slice) })
}

/// Proposes up to `max_drafts` continuation tokens from `lookup`.
///
/// # Safety
/// `lookup` must be null or point to a live `ContextLookup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn context_lookup_propose(
    lookup: *const ContextLookup,
    max_drafts: c_int,
) -> ContextDraft {
    if lookup.is_null() {
        return ContextDraft::default();
    }
    // SAFETY: `lookup` is non-null and valid for shared reads.
    unsafe { (*lookup).propose(max_drafts) }
}

/// Records how many drafted tokens were offered and accepted, returning `1` if valid or `0`
/// otherwise.
///
/// # Safety
/// `lookup` must be null or point to a live `ContextLookup`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn context_lookup_record_verification(
    lookup: *mut ContextLookup,
    offered: c_int,
    accepted: c_int,
) -> c_int {
    if lookup.is_null() {
        return 0;
    }
    // SAFETY: `lookup` is non-null and valid for exclusive access.
    c_int::from(unsafe { (*lookup).record_verification(offered, accepted) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a sequence containing a prefix of length `match_len`, 15 continuation tokens,
    /// a separator token, and a repeated copy of the prefix.
    fn build_pair(tokens: &mut [i32], match_len: usize) -> usize {
        for (i, slot) in tokens.iter_mut().enumerate().take(match_len) {
            *slot = 100 + i as i32;
        }
        for i in 0..15 {
            tokens[match_len + i] = 1000 + i as i32;
        }
        tokens[match_len + 15] = 9999;
        tokens.copy_within(0..match_len, match_len + 16);
        2 * match_len + 16
    }

    /// Reference direct backward scan over `tokens` using the default 12-token minimum match.
    fn direct_scan(tokens: &[i32], limit: usize) -> ContextDraft {
        let mut out = ContextDraft::default();
        let n = tokens.len();
        if n < 2 || tokens[n - 1] < 0 || tokens[n - 2] < 0 {
            return out;
        }
        let limit = limit.min(CONTEXT_LOOKUP_DRAFTS);
        for end in (1..=n - 2).rev() {
            let mut matched = 0usize;
            while matched < CONTEXT_LOOKUP_MATCH
                && matched <= end
                && tokens[end - matched] >= 0
                && tokens[end - matched] == tokens[n - 1 - matched]
            {
                matched += 1;
            }
            if matched < LONG_KEY || matched < out.matched as usize {
                continue;
            }
            let mut count = 0usize;
            while count < limit && end + 1 + count < n && tokens[end + 1 + count] >= 0 {
                count += 1;
            }
            if count == 0 || (matched == out.matched as usize && count <= out.count as usize) {
                continue;
            }
            out.matched = matched as c_int;
            out.count = count as c_int;
            out.source = (end + 1) as c_int;
            out.tokens[..count].copy_from_slice(&tokens[end + 1..end + 1 + count]);
        }
        out
    }

    /// Returns whether two proposals have identical metadata and drafted tokens.
    fn same_draft(a: ContextDraft, b: ContextDraft) -> bool {
        let len = a.count.max(0) as usize;
        a.count == b.count
            && a.matched == b.matched
            && a.source == b.source
            && a.tokens[..len] == b.tokens[..len]
    }

    #[test]
    fn limits_thresholds_media_places_and_bounds() {
        let mut tokens = [0i32; 512];
        assert!(context_lookup_new(0).is_null());
        assert!(context_lookup_new(1_048_577).is_null());
        let s = context_lookup_new(512);
        assert!(!s.is_null());

        // SAFETY: `s` is a valid non-null pointer owned by this test until freed below.
        unsafe {
            assert_eq!(context_lookup_propose(s, 15).count, 0);
            assert_eq!(context_lookup_append(s, ptr::null(), 1), 0);
            assert_eq!(context_lookup_append(s, tokens.as_ptr(), -1), 0);
            assert_eq!(context_lookup_append(s, ptr::null(), 0), 1);
            assert_eq!(context_lookup_propose(ptr::null(), 15).source, -1);

            let n = build_pair(&mut tokens, 12);
            assert_eq!(context_lookup_append(s, tokens.as_ptr(), n as c_int), 1);
            let p = context_lookup_propose(s, 15);
            assert_eq!(p.count, 15);
            assert_eq!(p.matched, 12);
            assert_eq!(p.source, 12);
            assert_eq!(&p.tokens[..15], &tokens[12..27]);
            assert_eq!(context_lookup_propose(s, 2).count, 2);
            assert_eq!(context_lookup_propose(s, 0).count, 0);
            assert_eq!(context_lookup_propose(s, 99).count, 15);

            assert_eq!(context_lookup_append(s, tokens.as_ptr(), 512), 0);
            assert!(same_draft(p, context_lookup_propose(s, 15)));

            assert_eq!(context_lookup_record_verification(s, 15, 0), 1);
            assert_eq!(context_lookup_record_verification(s, 15, 0), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 0);
            assert_eq!(context_lookup_record_verification(s, 15, 1), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 15);

            context_lookup_reset(s);
            let n4 = build_pair(&mut tokens, 4);
            assert_eq!(context_lookup_append(s, tokens.as_ptr(), n4 as c_int), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 0);
            assert_eq!(context_lookup_record_verification(s, 2, 3), 0);
            assert_eq!(context_lookup_record_verification(s, 16, 1), 0);
            assert_eq!(context_lookup_record_verification(s, 15, 15), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 15);
            assert_eq!(context_lookup_record_verification(s, 0, 0), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 15);

            context_lookup_reset(s);
            let n16 = build_pair(&mut tokens, 16);
            assert_eq!(context_lookup_append(s, tokens.as_ptr(), n16 as c_int), 1);
            assert_eq!(context_lookup_record_verification(s, 15, 0), 1);
            assert_eq!(context_lookup_record_verification(s, 15, 0), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 15);

            context_lookup_reset(s);
            let n12 = build_pair(&mut tokens, 12);
            tokens[14] = -7;
            assert_eq!(context_lookup_append(s, tokens.as_ptr(), n12 as c_int), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 2);
            let media_tok: i32 = -9;
            assert_eq!(context_lookup_append(s, &raw const media_tok, 1), 1);
            assert_eq!(context_lookup_propose(s, 15).count, 0);

            context_lookup_reset(s);
            tokens.fill(7);
            assert_eq!(context_lookup_append(s, tokens.as_ptr(), 512), 1);
            let bounded = context_lookup_propose(s, 15);
            assert_eq!(bounded.examined, 64);
            assert_eq!(bounded.matched, 64);
            assert_eq!(bounded.count, 15);
            assert_eq!(bounded.source, 497);
            assert!(bounded.source >= 0 && bounded.source + bounded.count <= 512);

            context_lookup_reset(s);
            assert_eq!(context_lookup_propose(s, 15).count, 0);
            context_lookup_free(s);
        }
    }

    #[test]
    fn indexed_proposals_match_direct_scan_and_prefer_long_suffixes() {
        let mut lookup = ContextLookup::new(512).expect("valid capacity");
        let mut tokens = [0i32; 512];
        let mut random: u32 = 1_234_567;
        for trial in 0..512usize {
            lookup.reset();
            for i in 0..64usize {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                tokens[i] = if i >= 32 {
                    tokens[i - 32]
                } else {
                    (random % 13) as i32
                };
                if trial % 7 == 0 && i == 15 {
                    tokens[i] = -1;
                }
                assert!(lookup.append(&tokens[i..=i]));
                let limit = 1 + trial % 15;
                assert!(same_draft(
                    lookup.propose(limit as c_int),
                    direct_scan(&tokens[..=i], limit),
                ));
            }
        }

        for suffix in [2usize, 4] {
            lookup.reset();
            let mut at = 0usize;
            for i in 0..16 {
                tokens[at] = 100 + i;
                at += 1;
            }
            for i in 0..15 {
                tokens[at] = 1000 + i;
                at += 1;
            }
            for i in 0..80 {
                tokens[at] = 2000 + i;
                at += 1;
                for j in (16 - suffix)..16 {
                    tokens[at] = 100 + j as i32;
                    at += 1;
                }
            }
            for i in 0..16 {
                tokens[at] = 100 + i;
                at += 1;
            }
            assert!(lookup.append(&tokens[..at]));
            let p = lookup.propose(15);
            assert_eq!(p.count, 15);
            assert_eq!(p.matched, 16);
            assert_eq!(p.source, 16);
            assert_eq!(p.tokens[0], 1000);
        }
    }
}
