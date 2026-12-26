//! Token sampling and speculative draft verification.
//!
//! Supports greedy decoding, temperature-scaled softmax, top-k, min-p,
//! presence and repetition penalties, and exact radix-sorted nucleus (top-p)
//! sampling backed by a per-thread reusable workspace. Draft verification keeps
//! only drafts confirmed by target draws so speculative execution preserves the
//! exact target token distribution.

use core::cell::RefCell;
use core::ffi::{c_double, c_int, c_ushort};
use core::ptr;

use crate::platform::threads::{ThreadsPriority, parallel_for};

/// Minimum vocabulary length before evaluating softmax exponentials in parallel.
const PARALLEL_EXP_MIN: usize = 16_384;
/// Number of work chunks used during parallel exponential evaluation.
const EXP_CHUNKS: usize = 8;
/// Number of binary order-of-magnitude buckets bounding nucleus mass.
const NUCLEUS_ORDERS: usize = 64;
/// IEEE-754 double-precision exponent bias.
const IEEE_F64_EXP_BIAS: i32 = 1023;
/// Bit shift locating the IEEE-754 double-precision biased exponent field.
const IEEE_F64_EXP_SHIFT: u32 = 52;
/// Bit mask extracting the 11-bit IEEE-754 double-precision exponent field.
const IEEE_F64_EXP_MASK: u64 = 0x7ff;
/// Number of byte radix buckets plus one prefix-sum slot for 8-bit LSD radix sort.
const RADIX_SLOTS: usize = 257;
/// Number of distinct byte values per radix pass.
const RADIX_VALUES: usize = 256;
/// Bit mask selecting one byte digit during radix sort.
const RADIX_MASK: u64 = 0xff;
/// Number of 16-bit words in the POSIX `erand48` state vector.
const SEED_WORDS: usize = 3;
/// Number of token bits stored inside one `u64` seen-token bitset word.
const BITSET_BITS: usize = 64;
/// Maximum absolute magnitude permitted for OpenAI-style `presence_penalty`.
pub const PRESENCE_PENALTY_LIMIT: f64 = 2.0;
/// Neutral multiplicative `repetition_penalty` value leaving logits unchanged.
pub const NEUTRAL_REPETITION_PENALTY: f64 = 1.0;
/// Minimum slice length for the 16-wide NEON greedy argmax loop.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
const NEON_GREEDY_MIN: usize = 16;

unsafe extern "C" {
    /// Returns a uniform double in `[0.0, 1.0)` and advances the 48-bit state array.
    fn erand48(xsubi: *mut c_ushort) -> c_double;
}

/// Optional C predicate returning non-zero for stop tokens during verification.
pub type StopTokenFn = unsafe extern "C" fn(c_int) -> c_int;

/// Sampling settings, optional penalty bitsets, and 48-bit random stream state.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    /// Softmax temperature divisor; `0.0` selects greedy decoding.
    pub temperature: c_double,
    /// Cumulative nucleus probability cutoff in `[0.0, 1.0]`.
    pub top_p: c_double,
    /// Random stream state passed to `erand48`.
    pub seed: [c_ushort; SEED_WORDS],
    /// Maximum ranked tokens drawn from, or `0` for the entire vocabulary.
    pub top_k: c_int,
    /// Relative probability floor in `[0.0, 1.0]` scaled by the top token's probability.
    pub min_p: c_double,
    /// Additive logit penalty in `[-2.0, 2.0]` subtracted once for each generated token.
    pub presence_penalty: c_double,
    /// Multiplicative logit penalty (`> 0.0`, `1.0` disabled) applied to seen tokens.
    pub repetition_penalty: c_double,
    /// Optional bitset marking generated token identifiers, or null when absent.
    pub seen_generated: *const u64,
    /// Optional bitset marking prompt token identifiers, or null when absent.
    pub seen_prompt: *const u64,
    /// Exclusive vocabulary bound covered by the seen-token bitsets.
    pub seen_vocab: c_int,
}

impl Default for Sampler {
    /// Returns a greedy zero-seeded sampler with neutral `min_p` and penalty settings.
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.0,
            seed: [0; SEED_WORDS],
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: NEUTRAL_REPETITION_PENALTY,
            seen_generated: ptr::null(),
            seen_prompt: ptr::null(),
            seen_vocab: 0,
        }
    }
}

impl Sampler {
    /// Returns whether all sampling thresholds and penalty parameters satisfy valid ranges.
    pub fn is_valid(&self) -> bool {
        self.temperature.is_finite()
            && self.temperature >= 0.0
            && self.top_p.is_finite()
            && (0.0..=1.0).contains(&self.top_p)
            && self.top_k >= 0
            && self.min_p.is_finite()
            && (0.0..=1.0).contains(&self.min_p)
            && self.presence_penalty.is_finite()
            && (-PRESENCE_PENALTY_LIMIT..=PRESENCE_PENALTY_LIMIT).contains(&self.presence_penalty)
            && self.repetition_penalty.is_finite()
            && self.repetition_penalty > 0.0
    }

    /// Returns whether either presence or repetition penalty modifies logits.
    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.repetition_penalty != NEUTRAL_REPETITION_PENALTY
    }

    /// Loads the low 48 bits of `seed` into the random stream state.
    pub fn set_seed(&mut self, seed: u64) {
        for (i, word) in self.seed.iter_mut().enumerate() {
            *word = (seed >> (16 * i)) as c_ushort;
        }
    }

    /// Advances the 48-bit random stream and returns one uniform sample in `[0.0, 1.0)`.
    fn next_uniform(&mut self) -> f64 {
        // SAFETY: `self.seed` is an initialized 3-element `c_ushort` array exclusively borrowed.
        unsafe { erand48(self.seed.as_mut_ptr()) }
    }
}

/// A private copy of the draw sequence for estimating draft acceptance.
/// It owns no references to the request's penalty bitsets.
pub(crate) struct DraftPreview(Sampler);

impl DraftPreview {
    /// Copies the random state only for unfiltered, positive-temperature sampling.
    pub(crate) fn new(source: &Sampler) -> Option<Self> {
        if !source.is_valid()
            || source.temperature == 0.0
            || source.top_p != 1.0
            || source.top_k != 0
            || source.min_p != 0.0
            || source.has_penalties()
        {
            return None;
        }
        Some(Self(Sampler {
            temperature: source.temperature,
            top_p: source.top_p,
            seed: source.seed,
            ..Sampler::default()
        }))
    }

    /// Count consecutive proposals that match the copied draws and meet the probability floor.
    pub(crate) fn prefix(self, rows: &[f32], tokens: &[c_int], min_probability: f64) -> usize {
        self.prefix_while(rows, tokens.len(), min_probability, |i, draw, _| {
            draw == tokens[i]
        })
    }

    /// Stop at the first unsupported draw. The model sees the row, token and
    /// probability only while the joint probability covers the cost of verification.
    pub(crate) fn prefix_while(
        mut self,
        rows: &[f32],
        count: usize,
        min_probability: f64,
        mut keep: impl FnMut(usize, c_int, f64) -> bool,
    ) -> usize {
        if count == 0 {
            return 0;
        }
        let vocab = rows.len() / count;
        assert!(vocab > 0 && vocab * count == rows.len());
        WORKSPACE.with_borrow_mut(|ws| {
            let mut joint = 1.0;
            for (i, row) in rows.chunks_exact(vocab).enumerate() {
                let dist = ws.distribution(row, &self.0);
                let draw = ws.draw(dist, &mut self.0);
                let probability = ws.probability[draw as usize] / dist.sum;
                joint *= probability;
                if !joint.is_finite() || joint < min_probability || !keep(i, draw, probability) {
                    return i;
                }
            }
            count
        })
    }
}

/// Unnormalized candidate token distribution stored inside a workspace.
#[derive(Clone, Copy)]
struct Distribution {
    /// Greedy token identifier (highest logit, lowest id on ties).
    best: c_int,
    /// Active token count in `order` when `ranked`, or full vocabulary length otherwise.
    count: usize,
    /// True when candidate indices are listed in `order[..count]`.
    ranked: bool,
    /// Sum of unnormalized probabilities across the active candidates.
    sum: f64,
}

/// Reusable scratch buffers sized to the largest vocabulary sampled on a thread.
pub struct SamplerWorkspace {
    /// Penalized logit copy allocated only when a sampler enables presence or repetition penalty.
    adjusted_logits: Vec<f32>,
    /// Unnormalized probabilities indexed by token id.
    probability: Vec<f64>,
    /// Normalized target probabilities used during sampled-draft verification.
    target_probability: Vec<f64>,
    /// Candidate token indices sorted by descending probability then ascending id.
    order: Vec<c_int>,
    /// Secondary token index buffer swapped during radix sort passes.
    order_moved: Vec<c_int>,
    /// Bitwise-inverted IEEE-754 probability keys for descending unsigned radix sort.
    rank_key: Vec<u64>,
    /// Secondary key buffer swapped during radix sort passes.
    rank_key_moved: Vec<u64>,
}

/// Wrapper allowing parallel workers to write strictly disjoint ranges of one `f64` buffer.
struct SharedF64Ptr(*mut f64);

impl SharedF64Ptr {
    /// Returns the base mutable pointer without triggering per-field closure capture.
    const fn as_ptr(&self) -> *mut f64 {
        self.0
    }
}

// SAFETY: Every parallel chunk accesses a pairwise-disjoint `[lo..hi)` sub-slice.
unsafe impl Sync for SharedF64Ptr {}

/// Evaluates `exp((logits[i] - max_logit) / temperature)` in parallel chunks.
fn eval_exp_parallel(logits: &[f32], out: &mut [f64], max_logit: f64, temperature: f64) {
    let count = logits.len();
    let out_ptr = SharedF64Ptr(out.as_mut_ptr());
    parallel_for(EXP_CHUNKS, ThreadsPriority::Interactive, |chunk| {
        let lo = count * chunk / EXP_CHUNKS;
        let hi = count * (chunk + 1) / EXP_CHUNKS;
        // SAFETY: Each `chunk` owns the unique index range `[lo..hi)` within `out[..count]`.
        let dst = unsafe { core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(lo), hi - lo) };
        for (slot, &logit) in dst.iter_mut().zip(&logits[lo..hi]) {
            *slot = ((f64::from(logit) - max_logit) / temperature).exp();
        }
    });
}

/// Returns whether token `a` precedes token `b` (higher logit first, then lower id).
fn ranks_before(logits: &[f32], a: usize, b: usize) -> bool {
    logits[a] > logits[b] || (logits[a] == logits[b] && a < b)
}

/// Computes `2^(-exp)` exactly as an IEEE-754 normal double for `exp` in `1..=62`.
const fn neg_pow2(exp: usize) -> f64 {
    f64::from_bits(((IEEE_F64_EXP_BIAS - exp as i32) as u64) << IEEE_F64_EXP_SHIFT)
}

/// Applies multiplicative `repetition_penalty` to one logit value in place.
#[inline]
fn apply_repetition_penalty(slot: &mut f32, penalty: f32) {
    if *slot > 0.0 {
        *slot /= penalty;
    } else {
        *slot *= penalty;
    }
}

/// Returns whether `token` is marked set inside `words`.
#[inline]
fn bitset_contains(words: &[u64], token: usize) -> bool {
    let wi = token / BITSET_BITS;
    let bit = 1u64 << (token % BITSET_BITS);
    words.get(wi).is_some_and(|&w| (w & bit) != 0)
}

/// Sets the bit for non-negative `token` inside a growable bitset, updating `vocab_bound`.
pub fn bitset_mark(words: &mut Vec<u64>, vocab_bound: &mut c_int, token: c_int) {
    if token < 0 {
        return;
    }
    let idx = token as usize;
    let wi = idx / BITSET_BITS;
    if wi >= words.len() {
        words.resize(wi + 1, 0);
    }
    words[wi] |= 1u64 << (idx % BITSET_BITS);
    if token >= *vocab_bound {
        *vocab_bound = token.saturating_add(1);
    }
}

impl SamplerWorkspace {
    /// Creates an empty workspace with zero heap allocation until first use.
    pub const fn new() -> Self {
        Self {
            adjusted_logits: Vec::new(),
            probability: Vec::new(),
            target_probability: Vec::new(),
            order: Vec::new(),
            order_moved: Vec::new(),
            rank_key: Vec::new(),
            rank_key_moved: Vec::new(),
        }
    }

    /// Copies `logits` into `adjusted_logits` and applies repetition and presence penalties.
    fn populate_penalized_logits(
        &mut self,
        logits: &[f32],
        sampler: &Sampler,
        extra_generated: &[c_int],
    ) {
        let count = logits.len();
        if self.adjusted_logits.len() < count {
            self.adjusted_logits.resize(count, 0.0);
        }
        let dst = &mut self.adjusted_logits[..count];
        dst.copy_from_slice(logits);

        let bound = (sampler.seen_vocab.max(0) as usize).min(count);
        let word_count = bound.div_ceil(BITSET_BITS);
        // SAFETY: Non-null bitset pointers cover at least `seen_vocab.div_ceil(64)` words.
        let gen_words: &[u64] = if !sampler.seen_generated.is_null() && word_count > 0 {
            unsafe { core::slice::from_raw_parts(sampler.seen_generated, word_count) }
        } else {
            &[]
        };
        // SAFETY: Non-null bitset pointers cover at least `seen_vocab.div_ceil(64)` words.
        let prompt_words: &[u64] = if !sampler.seen_prompt.is_null() && word_count > 0 {
            unsafe { core::slice::from_raw_parts(sampler.seen_prompt, word_count) }
        } else {
            &[]
        };

        let rep = sampler.repetition_penalty;
        if rep != NEUTRAL_REPETITION_PENALTY {
            let rep_f = rep as f32;
            let nwords = gen_words.len().max(prompt_words.len());
            for wi in 0..nwords {
                let gw = gen_words.get(wi).copied().unwrap_or(0);
                let pw = prompt_words.get(wi).copied().unwrap_or(0);
                let mut mask = gw | pw;
                let base = wi * BITSET_BITS;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let tok = base + bit;
                    if tok < count {
                        apply_repetition_penalty(&mut dst[tok], rep_f);
                    }
                }
            }
            for (ei, &tok_raw) in extra_generated.iter().enumerate() {
                if tok_raw < 0 {
                    continue;
                }
                let tok = tok_raw as usize;
                if tok >= count
                    || bitset_contains(gen_words, tok)
                    || bitset_contains(prompt_words, tok)
                    || extra_generated[..ei].contains(&tok_raw)
                {
                    continue;
                }
                apply_repetition_penalty(&mut dst[tok], rep_f);
            }
        }

        let pres = sampler.presence_penalty;
        if pres != 0.0 {
            let pres_f = pres as f32;
            for (wi, &word) in gen_words.iter().enumerate() {
                let mut mask = word;
                let base = wi * BITSET_BITS;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let tok = base + bit;
                    if tok < count {
                        dst[tok] -= pres_f;
                    }
                }
            }
            for (ei, &tok_raw) in extra_generated.iter().enumerate() {
                if tok_raw < 0 {
                    continue;
                }
                let tok = tok_raw as usize;
                if tok >= count
                    || bitset_contains(gen_words, tok)
                    || extra_generated[..ei].contains(&tok_raw)
                {
                    continue;
                }
                dst[tok] -= pres_f;
            }
        }
    }

    /// Grows all scratch buffers to hold at least `count` tokens.
    fn ensure_capacity(&mut self, count: usize) {
        if count <= self.probability.len() {
            return;
        }
        self.probability.resize(count, 0.0);
        self.target_probability.resize(count, 0.0);
        self.order.resize(count, 0);
        self.order_moved.resize(count, 0);
        self.rank_key.resize(count, 0);
        self.rank_key_moved.resize(count, 0);
    }

    /// Stably sorts `order[..n]` (initially ascending token ids with positive probabilities) by
    /// descending probability and ascending token id using 8-bit LSD radix sort.
    fn rank_by_probability(&mut self, n: usize) {
        let mut ids = &mut self.order[..n];
        let mut moved = &mut self.order_moved[..n];
        let mut key = &mut self.rank_key[..n];
        let mut key_moved = &mut self.rank_key_moved[..n];
        let probability = &self.probability;
        for (k, &id) in key.iter_mut().zip(ids.iter()) {
            *k = !probability[id as usize].to_bits();
        }
        if n <= 1 {
            return;
        }
        let mut swapped = false;
        for shift in (0..64).step_by(8) {
            let mut start = [0usize; RADIX_SLOTS];
            for &k in key.iter() {
                start[((k >> shift) & RADIX_MASK) as usize + 1] += 1;
            }
            if start[((key[0] >> shift) & RADIX_MASK) as usize + 1] == n {
                continue;
            }
            for d in 0..RADIX_VALUES {
                start[d + 1] += start[d];
            }
            for (&k, &id) in key.iter().zip(ids.iter()) {
                let bucket = ((k >> shift) & RADIX_MASK) as usize;
                let at = start[bucket];
                start[bucket] = at + 1;
                key_moved[at] = k;
                moved[at] = id;
            }
            core::mem::swap(&mut key, &mut key_moved);
            core::mem::swap(&mut ids, &mut moved);
            swapped = !swapped;
        }
        if swapped {
            moved.copy_from_slice(ids);
        }
    }

    /// Populates `order[..n]` with the highest-probability prefix covering `threshold`, falling
    /// back to sorting every positive-probability token if the magnitude-bucketed subset falls
    /// short due to summation order.
    fn nucleus(&mut self, count: usize, threshold: f64, mass: &[f64; NUCLEUS_ORDERS]) -> usize {
        let mut held = 0.0;
        let mut last = NUCLEUS_ORDERS;
        for (e, &bucket_mass) in mass.iter().enumerate() {
            held += bucket_mass;
            if held >= threshold {
                last = e;
                break;
            }
        }
        if last + 1 < NUCLEUS_ORDERS - 1 {
            let bound = neg_pow2(last + 1);
            let mut n = 0usize;
            for (i, &p) in self.probability[..count].iter().enumerate() {
                if p >= bound {
                    self.order[n] = i as c_int;
                    n += 1;
                }
            }
            self.rank_by_probability(n);
            if n > 0 {
                let mut kept = 0.0;
                let mut k = 0usize;
                loop {
                    kept += self.probability[self.order[k] as usize];
                    k += 1;
                    if k >= n || kept >= threshold {
                        break;
                    }
                }
                if kept >= threshold {
                    return n;
                }
            }
        }
        let mut n = 0usize;
        for (i, &p) in self.probability[..count].iter().enumerate() {
            if p > 0.0 {
                self.order[n] = i as c_int;
                n += 1;
            }
        }
        self.rank_by_probability(n);
        n
    }

    /// Builds the unnormalized candidate distribution filtered by `top_k` and `top_p`.
    fn distribution(&mut self, logits: &[f32], sampler: &Sampler) -> Distribution {
        let count = logits.len();
        let best = greedy_token(logits);
        self.ensure_capacity(count);
        let best_idx = best as usize;
        if sampler.top_p == 0.0 && logits[best_idx].is_finite() {
            self.probability[best_idx] = 1.0;
            self.order[0] = best;
            return Distribution {
                best,
                count: 1,
                ranked: true,
                sum: 1.0,
            };
        }

        let mut n = count;
        let mut ranked = false;
        let mut sum = 0.0;
        let max_logit = f64::from(logits[best_idx]);

        if sampler.top_k > 0 && (sampler.top_k as usize) < count {
            let k = sampler.top_k as usize;
            n = 0;
            for i in 0..count {
                if n == k && !ranks_before(logits, i, self.order[k - 1] as usize) {
                    continue;
                }
                let mut at = if n < k {
                    let pos = n;
                    n += 1;
                    pos
                } else {
                    k - 1
                };
                while at > 0 && ranks_before(logits, i, self.order[at - 1] as usize) {
                    self.order[at] = self.order[at - 1];
                    at -= 1;
                }
                self.order[at] = i as c_int;
            }
            let mut kept_min_p = 0usize;
            for &tok in &self.order[..n] {
                let t = tok as usize;
                let p = ((f64::from(logits[t]) - max_logit) / sampler.temperature).exp();
                if sampler.min_p > 0.0 && kept_min_p > 0 && p < sampler.min_p {
                    break;
                }
                self.probability[t] = p;
                sum += p;
                kept_min_p += 1;
            }
            n = kept_min_p;
            ranked = true;
        } else {
            if count >= PARALLEL_EXP_MIN {
                eval_exp_parallel(
                    logits,
                    &mut self.probability[..count],
                    max_logit,
                    sampler.temperature,
                );
            } else {
                for (slot, &logit) in self.probability[..count].iter_mut().zip(logits.iter()) {
                    *slot = ((f64::from(logit) - max_logit) / sampler.temperature).exp();
                }
            }
            if sampler.min_p > 0.0 {
                let floor = sampler.min_p;
                for (i, slot) in self.probability[..count].iter_mut().enumerate() {
                    if i != best_idx && *slot < floor {
                        *slot = 0.0;
                    }
                }
            }
            if sampler.top_p < 1.0 {
                let mut mass = [0.0_f64; NUCLEUS_ORDERS];
                for &p in &self.probability[..count] {
                    sum += p;
                    let exp_bits = ((p.to_bits() >> IEEE_F64_EXP_SHIFT) & IEEE_F64_EXP_MASK) as i32;
                    let e = IEEE_F64_EXP_BIAS - exp_bits;
                    let bucket = e.clamp(0, (NUCLEUS_ORDERS - 1) as i32) as usize;
                    mass[bucket] += p;
                }
                n = self.nucleus(count, sampler.top_p * sum, &mass);
                ranked = true;
            } else {
                for &p in &self.probability[..count] {
                    sum += p;
                }
            }
        }

        if ranked && n > 0 {
            let mut kept = 0.0;
            let threshold = sampler.top_p * sum;
            let mut k = 0usize;
            loop {
                kept += self.probability[self.order[k] as usize];
                k += 1;
                if k >= n || kept >= threshold {
                    break;
                }
            }
            n = k;
            sum = kept;
        }

        Distribution {
            best,
            count: n,
            ranked,
            sum,
        }
    }

    /// Draws one token identifier from `dist` using a single uniform random number.
    fn draw(&self, dist: Distribution, sampler: &mut Sampler) -> c_int {
        let mut r = sampler.next_uniform() * dist.sum;
        let mut last = dist.best;
        for i in 0..dist.count {
            let token = if dist.ranked {
                self.order[i]
            } else {
                i as c_int
            };
            let p = self.probability[token as usize];
            if p == 0.0 {
                continue;
            }
            last = token;
            if r < p {
                return token;
            }
            r -= p;
        }
        last
    }

    /// Writes normalized probabilities for `dist` into `out[..count]`.
    fn copy_distribution(&self, dist: Distribution, count: usize, out: &mut [f64]) {
        if dist.ranked {
            out[..count].fill(0.0);
            for &tok in &self.order[..dist.count] {
                let idx = tok as usize;
                out[idx] = self.probability[idx] / dist.sum;
            }
        } else {
            for (dst, &p) in out[..count].iter_mut().zip(&self.probability[..count]) {
                *dst = p / dist.sum;
            }
        }
    }

    /// Copies normalized probabilities for `dist` into the internal `target_probability` buffer.
    fn copy_to_target(&mut self, dist: Distribution, count: usize) {
        if dist.ranked {
            self.target_probability[..count].fill(0.0);
            for &tok in &self.order[..dist.count] {
                let idx = tok as usize;
                self.target_probability[idx] = self.probability[idx] / dist.sum;
            }
        } else {
            for (dst, &p) in self.target_probability[..count]
                .iter_mut()
                .zip(&self.probability[..count])
            {
                *dst = p / dist.sum;
            }
        }
    }

    /// Samples one token from `logits` using `sampler`, plus any pending draft tokens.
    pub fn sample_with_extra(
        &mut self,
        logits: &[f32],
        sampler: &mut Sampler,
        extra_generated: &[c_int],
    ) -> c_int {
        if logits.is_empty() {
            return 0;
        }
        if sampler.has_penalties() {
            self.populate_penalized_logits(logits, sampler, extra_generated);
            let count = logits.len();
            if sampler.temperature == 0.0 {
                return greedy_token(&self.adjusted_logits[..count]);
            }
            let buf = core::mem::take(&mut self.adjusted_logits);
            let dist = self.distribution(&buf[..count], sampler);
            self.adjusted_logits = buf;
            return self.draw(dist, sampler);
        }
        if sampler.temperature == 0.0 {
            return greedy_token(logits);
        }
        let dist = self.distribution(logits, sampler);
        self.draw(dist, sampler)
    }

    /// Samples one token from `logits` using `sampler`.
    pub fn sample(&mut self, logits: &[f32], sampler: &mut Sampler) -> c_int {
        self.sample_with_extra(logits, sampler, &[])
    }

    /// Samples one token from `logits` and writes its sampling distribution into `out`.
    pub fn sample_proposal(
        &mut self,
        logits: &[f32],
        sampler: &mut Sampler,
        out: &mut [f64],
    ) -> c_int {
        if logits.is_empty() {
            return 0;
        }
        if sampler.has_penalties() {
            self.populate_penalized_logits(logits, sampler, &[]);
            let count = logits.len();
            if sampler.temperature == 0.0 {
                return greedy_token(&self.adjusted_logits[..count]);
            }
            let buf = core::mem::take(&mut self.adjusted_logits);
            let dist = self.distribution(&buf[..count], sampler);
            self.adjusted_logits = buf;
            self.copy_distribution(dist, count, out);
            return self.draw(dist, sampler);
        }
        if sampler.temperature == 0.0 {
            return greedy_token(logits);
        }
        let dist = self.distribution(logits, sampler);
        self.copy_distribution(dist, logits.len(), out);
        self.draw(dist, sampler)
    }

    /// Runs one rejection-sampling verification step against `proposal`, returning `Ok(())` when
    /// `draft` is accepted or `Err(resampled)` when rejected.
    fn verify_sampled_step(
        &mut self,
        logits: &[f32],
        proposal: &[f64],
        draft: c_int,
        sampler: &mut Sampler,
        extra_generated: &[c_int],
    ) -> Result<(), c_int> {
        let count = logits.len();
        let dist = if sampler.has_penalties() {
            self.populate_penalized_logits(logits, sampler, extra_generated);
            let buf = core::mem::take(&mut self.adjusted_logits);
            let d = self.distribution(&buf[..count], sampler);
            self.adjusted_logits = buf;
            d
        } else {
            self.distribution(logits, sampler)
        };
        self.copy_to_target(dist, count);
        let tok = draft as usize;
        if sampler.next_uniform() * proposal[tok] < self.target_probability[tok] {
            return Ok(());
        }
        let mut sum = 0.0;
        for ((dst, &target), &prop) in self.probability[..count]
            .iter_mut()
            .zip(&self.target_probability[..count])
            .zip(&proposal[..count])
        {
            let diff = (target - prop).max(0.0);
            *dst = diff;
            sum += diff;
        }
        let residual = Distribution {
            best: dist.best,
            count,
            ranked: false,
            sum,
        };
        Err(self.draw(residual, sampler))
    }
}

impl Default for SamplerWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    /// Per-thread reusable scratch workspace backing the C-ABI sampling entry points.
    static WORKSPACE: RefCell<SamplerWorkspace> = const { RefCell::new(SamplerWorkspace::new()) };
}

/// 16-wide NEON argmax preserving strict `>` semantics (lowest index on ties, `0` on leading NaN).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn greedy_token_neon(logits: &[f32]) -> c_int {
    use core::arch::aarch64::{
        vbslq_f32, vceqq_f32, vcgtq_f32, vdupq_n_f32, vld1q_f32, vmaxvq_u32, vorrq_u32, vst1q_f32,
    };

    let count = logits.len();
    let ptr = logits.as_ptr();
    // SAFETY: Caller guarantees `count >= 16`; all vector loads stay strictly inside `logits` and
    // `vst1q_f32` writes 4 elements into `lanes`.
    unsafe {
        let mut m0 = vdupq_n_f32(logits[0]);
        let mut m1 = m0;
        let mut m2 = m0;
        let mut m3 = m0;
        let mut i = 0usize;
        while i + NEON_GREEDY_MIN <= count {
            let v0 = vld1q_f32(ptr.add(i));
            let v1 = vld1q_f32(ptr.add(i + 4));
            let v2 = vld1q_f32(ptr.add(i + 8));
            let v3 = vld1q_f32(ptr.add(i + 12));
            m0 = vbslq_f32(vcgtq_f32(v0, m0), v0, m0);
            m1 = vbslq_f32(vcgtq_f32(v1, m1), v1, m1);
            m2 = vbslq_f32(vcgtq_f32(v2, m2), v2, m2);
            m3 = vbslq_f32(vcgtq_f32(v3, m3), v3, m3);
            i += NEON_GREEDY_MIN;
        }
        m0 = vbslq_f32(vcgtq_f32(m1, m0), m1, m0);
        m2 = vbslq_f32(vcgtq_f32(m3, m2), m3, m2);
        m0 = vbslq_f32(vcgtq_f32(m2, m0), m2, m0);
        let mut lanes = [0.0_f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), m0);
        let mut best_v = lanes[0];
        for &lane in &lanes[1..] {
            if lane > best_v {
                best_v = lane;
            }
        }
        for &val in &logits[i..] {
            if val > best_v {
                best_v = val;
            }
        }
        if best_v.is_nan() {
            return 0;
        }
        let target = vdupq_n_f32(best_v);
        i = 0;
        while i + NEON_GREEDY_MIN <= count {
            let c0 = vceqq_f32(vld1q_f32(ptr.add(i)), target);
            let c1 = vceqq_f32(vld1q_f32(ptr.add(i + 4)), target);
            let c2 = vceqq_f32(vld1q_f32(ptr.add(i + 8)), target);
            let c3 = vceqq_f32(vld1q_f32(ptr.add(i + 12)), target);
            let any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
            if vmaxvq_u32(any) != 0 {
                for (k, &val) in logits[i..i + NEON_GREEDY_MIN].iter().enumerate() {
                    if val == best_v {
                        return (i + k) as c_int;
                    }
                }
            }
            i += NEON_GREEDY_MIN;
        }
        for (k, &val) in logits[i..].iter().enumerate() {
            if val == best_v {
                return (i + k) as c_int;
            }
        }
        0
    }
}

/// Returns the index of the highest logit in `logits`, choosing the lowest index on ties and `0`
/// when `logits.len() <= 1` or `logits[0]` is `NaN`.
pub fn greedy_token(logits: &[f32]) -> c_int {
    if logits.len() <= 1 {
        return 0;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if logits.len() >= NEON_GREEDY_MIN {
        return greedy_token_neon(logits);
    }
    let mut best = 0usize;
    for (i, &val) in logits.iter().enumerate() {
        if val > logits[best] {
            best = i;
        }
    }
    best as c_int
}

/// Returns `1` when `s` holds valid sampling settings, or `0` otherwise.
///
/// # Safety
/// `s` must point to a live, initialized `Sampler`.
pub unsafe extern "C" fn sampler_is_valid(s: *const Sampler) -> c_int {
    // SAFETY: Caller supplies a valid `Sampler` pointer.
    c_int::from(unsafe { (*s).is_valid() })
}

/// Seeds the 48-bit random stream inside `s` from the low 48 bits of `seed`.
///
/// # Safety
/// `s` must point to a live, writable `Sampler`.
pub unsafe extern "C" fn sampler_set_seed(s: *mut Sampler, seed: u64) {
    // SAFETY: Caller supplies an exclusively accessible `Sampler` pointer.
    unsafe { (*s).set_seed(seed) };
}

/// Returns the token with the highest logit among `count` entries, lowest index on ties.
///
/// # Safety
/// When `count > 1`, `logits` must be readable for `count` contiguous `f32` values.
pub unsafe extern "C" fn sample_greedy(logits: *const f32, count: c_int) -> c_int {
    if count <= 1 {
        return 0;
    }
    // SAFETY: Caller provides `count` readable logits.
    let slice = unsafe { core::slice::from_raw_parts(logits, count as usize) };
    greedy_token(slice)
}

/// Samples one token from `logits` using `sampler` and the thread-local workspace.
pub fn sample_from_logits(logits: &[f32], sampler: &mut Sampler) -> c_int {
    if logits.is_empty() {
        return 0;
    }
    if sampler.temperature == 0.0 && !sampler.has_penalties() {
        return greedy_token(logits);
    }
    WORKSPACE.with_borrow_mut(|ws| ws.sample(logits, sampler))
}

/// Samples one token from `logits` and writes the sampling distribution into `out` when
/// `sampler.temperature` is non-zero.
pub fn sample_proposal_from_logits(
    logits: &[f32],
    sampler: &mut Sampler,
    out: &mut [f64],
) -> c_int {
    if logits.is_empty() {
        return 0;
    }
    if sampler.temperature == 0.0 && !sampler.has_penalties() {
        return greedy_token(logits);
    }
    WORKSPACE.with_borrow_mut(|ws| ws.sample_proposal(logits, sampler, out))
}

/// Samples one token from `count` logits using `s`.
///
/// # Safety
/// `s` must point to a live `Sampler`. When `count > 0`, `logits` must be readable for `count`
/// contiguous `f32` values.
pub unsafe extern "C" fn sample_token(logits: *const f32, count: c_int, s: *mut Sampler) -> c_int {
    if count <= 0 {
        return 0;
    }
    // SAFETY: Caller provides readable `logits` and exclusive `s`.
    let (slice, sampler) =
        unsafe { (core::slice::from_raw_parts(logits, count as usize), &mut *s) };
    sample_from_logits(slice, sampler)
}

/// Verifies `ndraft` deterministic drafts against `ndraft + 1` rows of `count` logits, storing
/// the accepted count in `*accepted` and returning the next emitted token.
///
/// # Safety
/// `logits` must be readable for `(ndraft + 1) * count` floats when `count > 0` and `ndraft >= 0`.
/// `drafts` must be readable for `ndraft` ints when `ndraft > 0`. `s` and `accepted` must point
/// to live, writable values.
pub unsafe extern "C" fn sample_verify_drafts(
    logits: *const f32,
    count: c_int,
    drafts: *const c_int,
    ndraft: c_int,
    stop: Option<StopTokenFn>,
    s: *mut Sampler,
    accepted: *mut c_int,
) -> c_int {
    let mut n: c_int = 0;
    let stride = count.max(0) as usize;
    loop {
        // SAFETY: `n <= ndraft`; no `&mut Sampler` or workspace borrow is held across `stop`.
        unsafe {
            let next = if stride > 0 {
                let row = core::slice::from_raw_parts(logits.add((n as usize) * stride), stride);
                let extra = if n > 0 && !drafts.is_null() {
                    core::slice::from_raw_parts(drafts, n as usize)
                } else {
                    &[]
                };
                if extra.is_empty() || !(*s).has_penalties() {
                    sample_from_logits(row, &mut *s)
                } else {
                    WORKSPACE.with_borrow_mut(|ws| ws.sample_with_extra(row, &mut *s, extra))
                }
            } else {
                0
            };
            if n == ndraft
                || stop.is_some_and(|pred| pred(next) != 0)
                || next != *drafts.add(n as usize)
            {
                *accepted = n;
                return next;
            }
        }
        n += 1;
    }
}

/// Verifies `ndraft` sampled drafts with proposal rows `q` against `ndraft + 1` target logit
/// rows, storing the accepted count in `*accepted` and returning the next emitted token.
///
/// # Safety
/// `logits` must be readable for `(ndraft + 1) * count` floats when `count > 0` and `ndraft >= 0`.
/// `drafts` must be readable for `ndraft` ints when `ndraft > 0`. When non-null and `ndraft > 0`,
/// `q` must be readable for `ndraft * count` doubles, and each `drafts[i]` must lie in
/// `0..count`. `s` and `accepted` must point to live, writable values.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sample_verify_sampled_drafts(
    logits: *const f32,
    count: c_int,
    drafts: *const c_int,
    ndraft: c_int,
    q: *const c_double,
    stop: Option<StopTokenFn>,
    s: *mut Sampler,
    accepted: *mut c_int,
) -> c_int {
    // SAFETY: Caller satisfies all pointer lifetime and sizing requirements; neither `&mut Sampler`
    // nor the thread-local workspace borrow is held across `stop`.
    unsafe {
        if q.is_null() || (*s).temperature == 0.0 {
            return sample_verify_drafts(logits, count, drafts, ndraft, stop, s, accepted);
        }
        let stride = count.max(0) as usize;
        for i in 0..ndraft {
            let offset = (i as usize) * stride;
            let row = core::slice::from_raw_parts(logits.add(offset), stride);
            let proposal = core::slice::from_raw_parts(q.add(offset), stride);
            let token = *drafts.add(i as usize);
            let extra = if i > 0 {
                core::slice::from_raw_parts(drafts, i as usize)
            } else {
                &[]
            };
            let step = WORKSPACE
                .with_borrow_mut(|ws| ws.verify_sampled_step(row, proposal, token, &mut *s, extra));
            match step {
                Ok(()) => {
                    if let Some(pred) = stop
                        && pred(token) != 0
                    {
                        *accepted = i;
                        return token;
                    }
                }
                Err(resampled) => {
                    *accepted = i;
                    return resampled;
                }
            }
        }
        *accepted = ndraft;
        if stride == 0 {
            return 0;
        }
        let bonus_row =
            core::slice::from_raw_parts(logits.add((ndraft.max(0) as usize) * stride), stride);
        let extra = if ndraft > 0 && !drafts.is_null() {
            core::slice::from_raw_parts(drafts, ndraft as usize)
        } else {
            &[]
        };
        if extra.is_empty() || !(*s).has_penalties() {
            sample_from_logits(bonus_row, &mut *s)
        } else {
            WORKSPACE.with_borrow_mut(|ws| ws.sample_with_extra(bonus_row, &mut *s, extra))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::TAU;
    use core::ptr;
    use core::sync::atomic::{AtomicI32, Ordering};

    use crate::base::monotonic_seconds;

    /// Matching projected draws cannot consume a real draw, including after rejection.
    #[test]
    fn draft_preview_leaves_target_draws_unchanged() {
        const VOCAB: usize = 4;
        let mut sampler = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            ..Sampler::default()
        };
        sampler.set_seed(42);
        let saved = sampler;
        let logits = [0.0; 3 * VOCAB];
        let mut reference = sampler;
        let mut draws = [0; 3];
        for (token, row) in draws.iter_mut().zip(logits.as_chunks::<VOCAB>().0) {
            *token = sample_from_logits(row, &mut reference);
        }
        // Each token has a quarter of the mass. Two draws survive with probability 1/16.
        let preview = |ids: &[c_int], floor| {
            DraftPreview::new(&sampler)
                .unwrap()
                .prefix(&logits, ids, floor)
        };
        assert_eq!(preview(&draws, 0.0), 3);
        assert_eq!(preview(&draws, 1.0 / 16.0), 2);
        assert_eq!(preview(&draws, 0.5), 0);
        let mut rejected = draws;
        rejected[1] = (draws[1] + 1) % VOCAB as i32;
        assert_eq!(preview(&rejected, 0.0), 1);
        assert_eq!(sampler, saved);

        // The target takes a different second token. It must advance exactly two draws.
        let mut sequential = saved;
        let _ = sample_from_logits(&logits[..VOCAB], &mut sequential);
        let expected = sample_from_logits(&logits[VOCAB..2 * VOCAB], &mut sequential);
        let mut accepted = -1;
        // SAFETY: Three rows cover two proposals and the bonus token.
        let next = unsafe {
            sample_verify_drafts(
                logits.as_ptr(),
                VOCAB as i32,
                rejected.as_ptr(),
                2,
                None,
                &mut sampler,
                &mut accepted,
            )
        };
        assert_eq!(accepted, 1);
        assert_eq!(next, expected);
        assert_eq!(sampler, sequential);
    }

    /// A preview is unavailable if filters, penalties or greedy selection change the draw.
    #[test]
    fn draft_preview_requires_an_unfiltered_draw() {
        let plain = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            ..Sampler::default()
        };
        assert!(DraftPreview::new(&plain).is_some());
        for sampler in [
            Sampler {
                temperature: 0.0,
                ..plain
            },
            Sampler {
                top_p: 0.95,
                ..plain
            },
            Sampler { top_k: 5, ..plain },
            Sampler {
                min_p: 0.01,
                ..plain
            },
            Sampler {
                presence_penalty: 0.5,
                ..plain
            },
            Sampler {
                repetition_penalty: 1.2,
                ..plain
            },
        ] {
            assert!(DraftPreview::new(&sampler).is_none());
        }
    }

    /// Stop token inspected by the C callback helper during verification tests.
    static STOP_TOKEN: AtomicI32 = AtomicI32::new(-1);

    /// Standard POSIX `srand48` low-16-bit initializer constant.
    const SRAND48_LOW_WORD: c_ushort = 0x330e;

    /// C-ABI predicate matching `STOP_TOKEN`.
    unsafe extern "C" fn is_stop(token: c_int) -> c_int {
        c_int::from(token == STOP_TOKEN.load(Ordering::Relaxed))
    }

    /// Creates a thread-local `erand48` state matching `srand48(seed)`.
    const fn seed48_from(seed: u32) -> [c_ushort; SEED_WORDS] {
        [
            SRAND48_LOW_WORD,
            (seed & 0xffff) as c_ushort,
            ((seed >> 16) & 0xffff) as c_ushort,
        ]
    }

    /// Generates one Box-Muller standard normal sample from a thread-local `erand48` stream.
    fn next_normal(rng: &mut [c_ushort; SEED_WORDS]) -> f64 {
        // SAFETY: `rng` is a valid 3-element state array owned exclusively by this call.
        let (u1, u2) = unsafe { (erand48(rng.as_mut_ptr()), erand48(rng.as_mut_ptr())) };
        (-2.0 * (u1 + 1e-300).ln()).sqrt() * (TAU * u2).cos()
    }

    /// Reference top-p sampler computed by full sort over every positive-probability token.
    fn full_sort_top_p(
        logits: &[f32],
        temp: f64,
        top_p: f64,
        seed: &mut [c_ushort; SEED_WORDS],
        out: &mut [f64],
    ) -> c_int {
        let count = logits.len();
        let best = greedy_token(logits);
        let max_logit = f64::from(logits[best as usize]);
        let mut p = vec![0.0_f64; count];
        let mut sum = 0.0;
        for (slot, &logit) in p.iter_mut().zip(logits.iter()) {
            let val = ((f64::from(logit) - max_logit) / temp).exp();
            *slot = val;
            sum += val;
        }
        let mut order: Vec<usize> = p
            .iter()
            .enumerate()
            .filter_map(|(i, &val)| (val > 0.0).then_some(i))
            .collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then_with(|| a.cmp(&b)));
        let threshold = top_p * sum;
        let mut kept = 0.0;
        let mut k = 0usize;
        loop {
            kept += p[order[k]];
            k += 1;
            if k >= order.len() || kept >= threshold {
                break;
            }
        }
        out.fill(0.0);
        for &idx in &order[..k] {
            out[idx] = p[idx] / kept;
        }
        // SAFETY: `seed` is an initialized 3-element `c_ushort` array.
        let mut r = unsafe { erand48(seed.as_mut_ptr()) } * kept;
        let mut token = best;
        for &idx in &order[..k] {
            if p[idx] == 0.0 {
                continue;
            }
            token = idx as c_int;
            if r < p[idx] {
                break;
            }
            r -= p[idx];
        }
        token
    }

    /// Verifies empirical frequencies over 100,000 draws against analytic probabilities.
    fn assert_frequency(temp: f64, top_p: f64, expected: [f64; 3]) {
        let logits = [0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
        let mut sampler = Sampler {
            temperature: temp,
            top_p,
            seed: [0; SEED_WORDS],
            top_k: 0,
            ..Sampler::default()
        };
        sampler.set_seed(982_451_653);
        let mut counts = [0usize; 3];
        for _ in 0..100_000 {
            // SAFETY: Valid stack `logits` and `sampler`.
            let tok = unsafe { sample_token(logits.as_ptr(), 3, &raw mut sampler) };
            counts[tok as usize] += 1;
        }
        for (count, exp) in counts.into_iter().zip(expected) {
            assert!((count as f64 / 100_000.0 - exp).abs() < 0.006);
        }
    }

    #[test]
    fn validity_greedy_ties_nan_and_analytic_frequencies() {
        let mut s = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            seed: [0; SEED_WORDS],
            top_k: 0,
            ..Sampler::default()
        };
        assert!(s.is_valid());
        s.temperature = -1.0;
        assert!(!s.is_valid());
        s.temperature = f64::NAN;
        assert!(!s.is_valid());
        s.temperature = f64::INFINITY;
        assert!(!s.is_valid());
        s.temperature = 1.0;
        s.top_p = 1.1;
        assert!(!s.is_valid());
        s.top_p = -0.1;
        assert!(!s.is_valid());
        s.top_p = f64::NAN;
        assert!(!s.is_valid());
        s.top_p = 0.0;
        assert!(s.is_valid());
        s.top_k = -1;
        assert!(!s.is_valid());
        s.top_k = 0;

        let tie = [0.0_f32, 1.0, 1.0, -1.0];
        s.temperature = 0.0;
        s.set_seed(1234);
        let before = s.seed;
        // SAFETY: Valid stack buffers.
        unsafe {
            assert_eq!(sample_token(tie.as_ptr(), 4, &raw mut s), 1);
            assert_eq!(s.seed, before);
        }

        let mut wide = [-1.0_f32; 37];
        wide[17] = 3.5;
        wide[35] = 3.5;
        assert_eq!(greedy_token(&wide), 17);
        wide[36] = 4.0;
        assert_eq!(greedy_token(&wide), 36);
        wide[20] = f32::NAN;
        assert_eq!(greedy_token(&wide), 36);
        wide[0] = f32::NAN;
        assert_eq!(greedy_token(&wide), 0);

        s.temperature = 1.0;
        s.top_p = 1.0;
        s.set_seed(0);
        let tiny = [-30.5_f32, 0.0];
        // SAFETY: Valid stack buffers.
        assert_eq!(unsafe { sample_token(tiny.as_ptr(), 2, &raw mut s) }, 0);

        assert_frequency(1.0, 1.0, [0.6, 0.3, 0.1]);
        assert_frequency(1.0, 0.7, [2.0 / 3.0, 1.0 / 3.0, 0.0]);
        assert_frequency(1.0, 0.0, [1.0, 0.0, 0.0]);
        let sum = 0.6_f64.sqrt() + 0.3_f64.sqrt() + 0.1_f64.sqrt();
        assert_frequency(
            2.0,
            1.0,
            [
                0.6_f64.sqrt() / sum,
                0.3_f64.sqrt() / sum,
                0.1_f64.sqrt() / sum,
            ],
        );
    }

    #[test]
    fn verify_drafts_matches_serial_tokens_rng_and_stop() {
        const N: usize = 7;
        const VERIFY_DRAFTS: usize = 15;

        let mut logits = [0.0_f32; (VERIFY_DRAFTS + 1) * N];
        for r in 0..=VERIFY_DRAFTS {
            for t in 0..N {
                logits[r * N + t] = (((r * 17 + t * 13) % 19) as i32 - 9) as f32 / 3.0;
            }
        }

        for trial in 0..1000u64 {
            for k in 0..=VERIFY_DRAFTS {
                let mut original = Sampler {
                    temperature: if trial % 3 != 0 { 1.0 } else { 0.0 },
                    top_p: if trial % 2 != 0 { 1.0 } else { 0.8 },
                    seed: [0; SEED_WORDS],
                    top_k: 0,
                    ..Sampler::default()
                };
                original.set_seed(98_317 * trial + 12_457);
                let mut serial = original;
                let mut after = [original; VERIFY_DRAFTS + 1];
                let mut expected = [0 as c_int; VERIFY_DRAFTS + 1];
                for r in 0..=k {
                    // SAFETY: `r * N + N <= logits.len()`.
                    expected[r] = unsafe {
                        sample_token(logits.as_ptr().add(r * N), N as c_int, &raw mut serial)
                    };
                    after[r] = serial;
                }
                for mismatch in 0..=k {
                    let mut drafts = [0 as c_int; VERIFY_DRAFTS];
                    drafts[..k].copy_from_slice(&expected[..k]);
                    if mismatch < k {
                        drafts[mismatch] = (drafts[mismatch] + 1) % N as c_int;
                    }
                    let mut speculative = original;
                    let mut accepted: c_int = -1;
                    // SAFETY: `logits` holds `VERIFY_DRAFTS + 1` rows and `drafts` holds `k` items.
                    let next = unsafe {
                        sample_verify_drafts(
                            logits.as_ptr(),
                            N as c_int,
                            drafts.as_ptr(),
                            k as c_int,
                            None,
                            &raw mut speculative,
                            &raw mut accepted,
                        )
                    };
                    assert_eq!(accepted, mismatch as c_int);
                    assert_eq!(next, expected[mismatch]);
                    assert_eq!(speculative.seed, after[mismatch].seed);
                }
                if k > 0 {
                    let mut drafts = [0 as c_int; VERIFY_DRAFTS];
                    drafts[..k].copy_from_slice(&expected[..k]);
                    let mut speculative = original;
                    let mut accepted: c_int = -1;
                    STOP_TOKEN.store(expected[0], Ordering::Relaxed);
                    // SAFETY: Valid buffers and thread-safe atomic stop callback.
                    let next = unsafe {
                        sample_verify_drafts(
                            logits.as_ptr(),
                            N as c_int,
                            drafts.as_ptr(),
                            k as c_int,
                            Some(is_stop),
                            &raw mut speculative,
                            &raw mut accepted,
                        )
                    };
                    assert_eq!(next, expected[0]);
                    assert_eq!(accepted, 0);
                    assert_eq!(speculative.seed, after[0].seed);
                }
            }
        }

        for trial in 0..256u64 {
            let mut initial = Sampler {
                temperature: 1.0,
                top_p: if trial % 2 != 0 { 1.0 } else { 0.8 },
                seed: [0; SEED_WORDS],
                top_k: 0,
                ..Sampler::default()
            };
            initial.set_seed(98_317 * trial + 91);
            for changed in [false, true] {
                let mut proposal = initial;
                let mut target = initial;
                let mut reference = initial;
                let mut drafts = [0 as c_int; 5];
                let mut expected = [0 as c_int; 6];
                let mut after = [initial; 6];
                for r in 0..6 {
                    // SAFETY: Valid row slices within `logits`.
                    unsafe {
                        expected[r] = sample_token(
                            logits.as_ptr().add(r * N),
                            N as c_int,
                            &raw mut reference,
                        );
                        after[r] = reference;
                        if r < 5 {
                            let mut q = [0.0_f32; N];
                            for (i, slot) in q.iter_mut().enumerate() {
                                let src_i = if changed { (i + r + 1) % N } else { i };
                                *slot = logits[r * N + src_i];
                            }
                            drafts[r] = sample_token(q.as_ptr(), N as c_int, &raw mut proposal);
                        }
                    }
                }
                let mut accepted: c_int = -1;
                // SAFETY: Valid buffers for 5 drafts and 6 logit rows.
                let next = unsafe {
                    sample_verify_drafts(
                        logits.as_ptr(),
                        N as c_int,
                        drafts.as_ptr(),
                        5,
                        None,
                        &raw mut target,
                        &raw mut accepted,
                    )
                };
                if !changed {
                    assert_eq!(accepted, 5);
                }
                let acc = accepted as usize;
                assert_eq!(&drafts[..acc], &expected[..acc]);
                assert_eq!(next, expected[acc]);
                assert_eq!(target.seed, after[acc].seed);
            }
        }
    }

    #[test]
    fn top_k_and_sampled_draft_verification() {
        const V: usize = 300;
        let mut tied = [0.0_f32; V];
        for (i, slot) in tied.iter_mut().enumerate() {
            *slot = ((i * 7919) % 41) as f32 * 0.25;
        }
        let mut rank: [usize; V] = core::array::from_fn(|i| i);
        rank.sort_by(|&a, &b| tied[b].total_cmp(&tied[a]).then_with(|| a.cmp(&b)));

        let mut seen_last = false;
        for k in [1usize, 24] {
            let mut s = Sampler {
                temperature: 1.3,
                top_p: 1.0,
                seed: [0; SEED_WORDS],
                top_k: k as c_int,
                ..Sampler::default()
            };
            s.set_seed(1234 + k as u64);
            for _ in 0..4000 {
                // SAFETY: Valid stack buffers.
                let t = unsafe { sample_token(tied.as_ptr(), V as c_int, &raw mut s) } as usize;
                assert!(rank[..k].contains(&t));
                if k == 1 {
                    assert_eq!(t as c_int, greedy_token(&tied));
                } else if t == rank[k - 1] {
                    seen_last = true;
                }
            }
        }
        assert!(seen_last);

        for trial in 0..64u64 {
            let mut a = Sampler {
                temperature: 0.8,
                top_p: if trial % 2 != 0 { 1.0 } else { 0.9 },
                seed: [0; SEED_WORDS],
                top_k: 0,
                ..Sampler::default()
            };
            let mut b = Sampler {
                top_k: V as c_int,
                ..a
            };
            a.set_seed(77 + trial);
            b.set_seed(77 + trial);
            // SAFETY: Valid stack buffers.
            unsafe {
                assert_eq!(
                    sample_token(tied.as_ptr(), V as c_int, &raw mut a),
                    sample_token(tied.as_ptr(), V as c_int, &raw mut b),
                );
            }
        }

        let p_logits = [
            0.6_f32.ln(),
            0.3_f32.ln(),
            0.1_f32.ln(),
            0.6_f32.ln(),
            0.3_f32.ln(),
            0.1_f32.ln(),
        ];
        let q_logits = [0.2_f32.ln(), 0.7_f32.ln(), 0.1_f32.ln()];
        let mut sampled = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            seed: [0; SEED_WORDS],
            top_k: 0,
            ..Sampler::default()
        };
        sampled.set_seed(71_823);
        let mut freq = [0usize; 3];
        let mut accepts = 0usize;
        for _ in 0..100_000 {
            let mut q = [0.0_f64; 3];
            let mut kept: c_int = 0;
            let prop = sample_proposal_from_logits(&q_logits, &mut sampled, &mut q);
            // SAFETY: Valid stack buffers sized for 1 draft over a 3-token vocab.
            let next = unsafe {
                sample_verify_sampled_drafts(
                    p_logits.as_ptr(),
                    3,
                    &raw const prop,
                    1,
                    q.as_ptr(),
                    None,
                    &raw mut sampled,
                    &raw mut kept,
                )
            };
            let proposed = prop;
            let emitted = if kept != 0 { proposed } else { next };
            freq[emitted as usize] += 1;
            accepts += kept as usize;
        }
        assert!((freq[0] as f64 / 100_000.0 - 0.6).abs() < 0.006);
        assert!((freq[1] as f64 / 100_000.0 - 0.3).abs() < 0.006);
        assert!((freq[2] as f64 / 100_000.0 - 0.1).abs() < 0.006);
        assert!((accepts as f64 / 100_000.0 - 0.6).abs() < 0.006);

        for i in 0..1000u64 {
            let mut q = [0.0_f64; 3];
            let mut kept: c_int = 0;
            let prop = sample_proposal_from_logits(&p_logits[..3], &mut sampled, &mut q);
            // SAFETY: Valid stack buffers.
            unsafe {
                sample_verify_sampled_drafts(
                    p_logits.as_ptr(),
                    3,
                    &raw const prop,
                    1,
                    q.as_ptr(),
                    None,
                    &raw mut sampled,
                    &raw mut kept,
                );
            }
            assert_eq!(kept, 1);

            let mut restricted = Sampler {
                temperature: 1.0,
                top_p: 1.0,
                seed: [0; SEED_WORDS],
                top_k: 1,
                ..Sampler::default()
            };
            restricted.set_seed(1234 + i);
            let prop2 = sample_proposal_from_logits(&q_logits, &mut restricted, &mut q);
            // SAFETY: Valid stack buffers.
            let next2 = unsafe {
                sample_verify_sampled_drafts(
                    p_logits.as_ptr(),
                    3,
                    &raw const prop2,
                    1,
                    q.as_ptr(),
                    None,
                    &raw mut restricted,
                    &raw mut kept,
                )
            };
            assert_eq!((prop2, kept, next2), (1, 0, 0));
        }

        let mut kept_null_q: c_int = -1;
        // SAFETY: Null `q` falls back to deterministic verification and `ndraft == 0` never reads `drafts`.
        let fallback_tok = unsafe {
            sample_verify_sampled_drafts(
                p_logits.as_ptr(),
                3,
                ptr::null(),
                0,
                ptr::null(),
                None,
                &raw mut sampled,
                &raw mut kept_null_q,
            )
        };
        assert_eq!(kept_null_q, 0);
        assert!((0..3).contains(&fallback_tok));
    }

    #[test]
    fn full_vocab_top_p_matches_full_sort_and_speed_target() {
        const VOCAB: usize = 129_280;
        let spreads = [0.05, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0];
        let temps = [0.6, 1.0, 1.3];
        let top_ps = [0.0, 0.5, 0.9, 0.95, 0.99];

        let mut big = vec![0.0_f32; VOCAB];
        let mut got = vec![0.0_f64; VOCAB];
        let mut want = vec![0.0_f64; VOCAB];

        for trial in 0..40usize {
            let mut rng = seed48_from((trial + 1) as u32);
            let spread = spreads[trial % spreads.len()];
            for slot in &mut big {
                *slot = (spread * next_normal(&mut rng)) as f32;
            }
            if trial % 3 == 0 {
                for i in (0..VOCAB).step_by(7) {
                    big[i] = big[(i * 31 + 5) % VOCAB];
                }
            }
            big[(trial * 7919) % VOCAB] += ((trial % 5) * 3) as f32;
            let temp = temps[trial % temps.len()];
            let top_p = top_ps[trial % top_ps.len()];
            let mut s = Sampler {
                temperature: temp,
                top_p,
                seed: [0; SEED_WORDS],
                top_k: 0,
                ..Sampler::default()
            };
            s.set_seed(4242 + trial as u64);
            let mut ref_seed = s.seed;
            let drawn = sample_proposal_from_logits(&big, &mut s, &mut got);
            let expected = full_sort_top_p(&big, temp, top_p, &mut ref_seed, &mut want);
            assert_eq!(drawn, expected, "trial {trial} token mismatch");
            assert_eq!(s.seed, ref_seed, "trial {trial} seed mismatch");
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "trial {trial} distribution mismatch"
            );
        }

        let mut rng = seed48_from(99);
        for slot in &mut big {
            *slot = (3.0 * next_normal(&mut rng)) as f32;
        }
        let mut timed = Sampler {
            temperature: 1.0,
            top_p: 0.95,
            seed: [0; SEED_WORDS],
            top_k: 0,
            ..Sampler::default()
        };
        timed.set_seed(7);
        let mut fastest = f64::INFINITY;
        for _ in 0..12 {
            let t0 = monotonic_seconds();
            // SAFETY: Valid heap slice and stack sampler.
            let _ = unsafe { sample_token(big.as_ptr(), VOCAB as c_int, &raw mut timed) };
            let elapsed = monotonic_seconds() - t0;
            if elapsed < fastest {
                fastest = elapsed;
            }
        }
        #[cfg(not(debug_assertions))]
        assert!(
            fastest < 4e-3,
            "top-p over {VOCAB} tokens took {fastest:.6}s (limit 0.004s)"
        );
        #[cfg(debug_assertions)]
        assert!(fastest.is_finite());
    }

    #[test]
    fn min_p_filters_relative_to_top_token_with_and_without_top_k() {
        let logits = [2.0_f32, 1.0, -1.0, -4.0];
        let mut out_full = [0.0_f64; 4];
        let mut s_full = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.2,
            ..Sampler::default()
        };
        s_full.set_seed(1);
        let _ = sample_proposal_from_logits(&logits, &mut s_full, &mut out_full);
        assert!(out_full[0] > 0.0);
        assert!(out_full[1] > 0.0);
        assert_eq!(out_full[2], 0.0);
        assert_eq!(out_full[3], 0.0);
        assert!((out_full[0] + out_full[1] - 1.0).abs() < 1e-12);

        let mut out_k = [0.0_f64; 4];
        let mut s_k = Sampler { top_k: 3, ..s_full };
        s_k.set_seed(1);
        let _ = sample_proposal_from_logits(&logits, &mut s_k, &mut out_k);
        for i in 0..4 {
            assert!((out_full[i] - out_k[i]).abs() < 1e-12);
        }

        // Validation rejects out-of-range min_p and penalties.
        assert!(
            !Sampler {
                min_p: -0.01,
                ..Sampler::default()
            }
            .is_valid()
        );
        assert!(
            !Sampler {
                min_p: 1.01,
                ..Sampler::default()
            }
            .is_valid()
        );
        assert!(
            !Sampler {
                presence_penalty: 2.5,
                ..Sampler::default()
            }
            .is_valid()
        );
        assert!(
            !Sampler {
                repetition_penalty: 0.0,
                ..Sampler::default()
            }
            .is_valid()
        );
    }

    #[test]
    fn presence_and_repetition_penalties_match_seen_sets_and_verify_drafts() {
        let mut gen_bits = Vec::new();
        let mut prompt_bits = Vec::new();
        let mut vocab_bound = 0;
        bitset_mark(&mut prompt_bits, &mut vocab_bound, 0);
        bitset_mark(&mut gen_bits, &mut vocab_bound, 1);
        let words = (vocab_bound as usize).div_ceil(BITSET_BITS);
        gen_bits.resize(words, 0);
        prompt_bits.resize(words, 0);

        // presence_penalty penalizes generated token 1 only, leaving prompt token 0 untouched.
        let mut s_pres = Sampler {
            temperature: 0.0,
            top_p: 1.0,
            presence_penalty: 1.5,
            seen_generated: gen_bits.as_ptr(),
            seen_prompt: prompt_bits.as_ptr(),
            seen_vocab: vocab_bound,
            ..Sampler::default()
        };
        assert_eq!(sample_from_logits(&[2.0, 3.0, 1.8], &mut s_pres), 0);

        // repetition_penalty divides positive and multiplies negative logits for prompt | generated.
        let mut s_rep = Sampler {
            temperature: 0.0,
            top_p: 1.0,
            repetition_penalty: 2.0,
            seen_generated: gen_bits.as_ptr(),
            seen_prompt: prompt_bits.as_ptr(),
            seen_vocab: vocab_bound,
            ..Sampler::default()
        };
        assert_eq!(sample_from_logits(&[3.0, 3.0, 1.8], &mut s_rep), 2);
        assert_eq!(sample_from_logits(&[-1.0, -1.0, -1.5], &mut s_rep), 2);

        // Draft verification includes draft[0] when penalizing row 1.
        let rows = [
            0.5_f32, 0.0, 3.0, // row 0: picks draft 2
            2.2, 0.0,
            3.0, // row 1: draft 2 is now generated -> 3.0 - 1.5 = 1.5 < 2.2 -> picks 0
        ];
        let drafts = [2_i32];
        let mut accepted = -1_i32;
        // SAFETY: Valid stack buffers covering 2 rows of 3 logits and 1 draft.
        let next = unsafe {
            sample_verify_drafts(
                rows.as_ptr(),
                3,
                drafts.as_ptr(),
                1,
                None,
                &raw mut s_pres,
                &raw mut accepted,
            )
        };
        assert_eq!(accepted, 1);
        assert_eq!(next, 0);
    }
}
