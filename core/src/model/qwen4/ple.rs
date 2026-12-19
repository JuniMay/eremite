//! Per-layer n-gram embedding (PLE) hashing, direct SSD streaming, and
//! guard-pool-accounted host shard caching via [`ClaimedHostBuf`].
//!
//! All cached PLE shards are allocated through [`ClaimedHostBuf::alloc`] inside
//! an evictable [`MemorySlot`] registered under the model's [`MemoryAccount`].
//! When memory pressure or explicit budget limits refuse a shard, remaining
//! shards stream cleanly via coalesced uncached reads (`io_read_rows`).

use core::ffi::{c_int, c_void};
use std::sync::Mutex;

use crate::base::{die_msg, is_shutdown_requested};
use crate::bytes::{AlignedIoBytes, IO_SECTOR_BYTES, LogicalBytes};
use crate::engine::io::io_read_rows;
use crate::engine::safetensors::{Tensor, TensorIndex};
use crate::memory::{
    BackboneSlotRef, ClaimedHostBuf, MemoryAccount, MemoryKind, MemoryRole, MemorySlot,
    memory_shrink, memory_slot_init, memory_slot_remove, memory_slot_set_role, memory_touch,
};

use super::params::{
    Q4_PLE_CONTEXT_LEN, Q4_PLE_HEAD_DIM, Q4_PLE_HEADS, Q4_PLE_HEADS_PER_NGRAM, Q4_PLE_NGRAM_SIZE,
    Q4_PLE_SHARDS, bf16_to_f32,
};

/// Maximum single uncached `pread` chunk when caching a PLE shard (16 MiB).
const SHARD_READ_CHUNK: usize = 16 << 20;
/// Bit mask for 16 KiB direct-I/O sector alignment.
const SECTOR_MASK: u64 = IO_SECTOR_BYTES - 1;
/// Prefix shared by all layer-1 PLE tensors in safetensors shards.
const PLE_PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding";

/// File span of one `F8_E4M3 [rows_per_shard, 128]` PLE embedding shard.
#[derive(Clone, Copy, Debug, Default)]
pub struct PleShardSpan {
    /// Open file descriptor holding this shard tensor (owned by `TensorIndex`).
    pub fd: c_int,
    /// Byte offset of tensor element 0 inside `fd`.
    pub off: u64,
    /// Logical byte length of this shard tensor.
    pub len: u64,
}

/// Checkpoint metadata driving Qwen4 layer-1 PLE n-gram hashing and lookup.
#[derive(Clone, Debug)]
pub struct PleMetadata {
    /// Wrapping 64-bit token-hash multipliers for shifts `0..3`.
    pub multipliers: [i64; Q4_PLE_NGRAM_SIZE],
    /// Prime hash moduli for the 8 bigram heads followed by 8 trigram heads.
    pub head_vocab_sizes: [i64; Q4_PLE_HEADS],
    /// Cumulative row offsets for each of the 16 hash heads.
    pub head_offsets: [i64; Q4_PLE_HEADS],
    /// End-of-text token ID that pads before position 0 and resets segments.
    pub eos_token_id: i32,
    /// Global scalar dequantization factor (`weight_scale`) applied after FP8 decode.
    pub weight_scale: f32,
    /// Number of 128-byte rows stored inside every shard tensor.
    pub rows_per_shard: u64,
    /// File spans for all 128 shard tensors (`shard_0`..`shard_127`).
    pub shards: Vec<PleShardSpan>,
}

impl PleMetadata {
    /// Reads PLE hash constants, scalar scale, and all 128 shard spans from `index`.
    pub fn load(index: &TensorIndex, eos_token_id: i32) -> Self {
        let mut multipliers = [0i64; Q4_PLE_NGRAM_SIZE];
        read_i64_tensor(
            index,
            &format!("{PLE_PREFIX}.layer_multipliers"),
            &mut multipliers,
        );

        let mut head_vocab_sizes = [0i64; Q4_PLE_HEADS];
        read_i64_tensor(
            index,
            &format!("{PLE_PREFIX}.ngram_heads_vocab_sizes"),
            &mut head_vocab_sizes,
        );
        for (i, &sz) in head_vocab_sizes.iter().enumerate() {
            if sz <= 0 {
                die_msg(&format!("qwen4 PLE head {i} has non-positive vocab {sz}"));
            }
        }

        let mut head_offsets = [0i64; Q4_PLE_HEADS];
        read_i64_tensor(
            index,
            &format!("{PLE_PREFIX}.ngram_heads_offsets"),
            &mut head_offsets,
        );

        let scale_name = format!("{PLE_PREFIX}.ngram_embedding.weight_scale");
        let scale_t = index.get(scale_name.as_bytes());
        let weight_scale = match (scale_t.dtype, scale_t.size) {
            (dtype, 2) if dtype == i32::from(b'b') => {
                let mut raw = [0u8; 2];
                scale_t.read_exact(&mut raw);
                bf16_to_f32(u16::from_le_bytes(raw))
            }
            (dtype, 4) if dtype == i32::from(b'f') => {
                let mut raw = [0u8; 4];
                scale_t.read_exact(&mut raw);
                f32::from_le_bytes(raw)
            }
            _ => die_msg("qwen4 PLE needs one BF16 or FP32 weight scale"),
        };
        if !weight_scale.is_finite() || weight_scale <= 0.0 {
            die_msg("qwen4 PLE needs a positive finite weight scale");
        }

        let mut shards = Vec::with_capacity(Q4_PLE_SHARDS);
        let mut rows_per_shard = 0u64;
        for s in 0..Q4_PLE_SHARDS {
            let name = format!("{PLE_PREFIX}.ngram_embedding.shard_{s}.weight");
            let t = index.get(name.as_bytes());
            validate_shard_tensor(&t, s, &mut rows_per_shard);
            shards.push(PleShardSpan {
                fd: t.fd,
                off: t.off,
                len: t.size,
            });
        }

        Self {
            multipliers,
            head_vocab_sizes,
            head_offsets,
            eos_token_id,
            weight_scale,
            rows_per_shard,
            shards,
        }
    }

    /// Computes global embedding row indices for `tokens` preceded by `prev_ctx`.
    ///
    /// Writes `tokens.len() * Q4_PLE_HEADS` row indices into `out_rows` and
    /// returns the updated `[older, newer]` 2-token context history matching
    /// `Qwen4MoeTextNGramEmbedding.forward` and `_shift_right_ignore_eos`.
    pub fn compute_ngram_ids(
        &self,
        prev_ctx: [i32; Q4_PLE_CONTEXT_LEN],
        tokens: &[i32],
        out_rows: &mut [i64],
    ) -> [i32; Q4_PLE_CONTEXT_LEN] {
        debug_assert_eq!(out_rows.len(), tokens.len() * Q4_PLE_HEADS);
        let eos = self.eos_token_id;
        let m0 = self.multipliers[0];
        let m1 = self.multipliers[1];
        let m2 = self.multipliers[2];

        // Track `prev_eos`, the largest history index strictly before `pos` holding `eos`.
        let mut prev_eos: i64 = -1;
        let mut hist0 = prev_ctx[0];
        let mut hist1 = prev_ctx[1];
        if hist0 == eos {
            prev_eos = 0;
        }
        if hist1 == eos {
            prev_eos = 1;
        }

        for (t, &tok) in tokens.iter().enumerate() {
            let pos = (t + Q4_PLE_CONTEXT_LEN) as i64;
            let seg_start = prev_eos + 1;
            let in_seg = pos - seg_start;

            let s0 = i64::from(tok);
            let s1 = i64::from(if in_seg >= 1 { hist1 } else { eos });
            let s2 = i64::from(if in_seg >= 2 { hist0 } else { eos });

            let p0 = s0.wrapping_mul(m0);
            let p1 = s1.wrapping_mul(m1);
            let p2 = s2.wrapping_mul(m2);
            let mix2 = p0 ^ p1;
            let mix3 = mix2 ^ p2;

            let dst = &mut out_rows[t * Q4_PLE_HEADS..(t + 1) * Q4_PLE_HEADS];
            for (h, slot) in dst.iter_mut().enumerate().take(Q4_PLE_HEADS_PER_NGRAM) {
                let sz = self.head_vocab_sizes[h];
                *slot = mix2.rem_euclid(sz) + self.head_offsets[h];
            }
            for (h, slot) in dst
                .iter_mut()
                .enumerate()
                .take(Q4_PLE_HEADS)
                .skip(Q4_PLE_HEADS_PER_NGRAM)
            {
                let sz = self.head_vocab_sizes[h];
                *slot = mix3.rem_euclid(sz) + self.head_offsets[h];
            }

            if tok == eos {
                prev_eos = pos;
            }
            hist0 = hist1;
            hist1 = tok;
        }

        [hist0, hist1]
    }
}

/// Reads a little-endian `I64` safetensors vector of length `dst.len()`.
fn read_i64_tensor(index: &TensorIndex, name: &str, dst: &mut [i64]) {
    let t = index.get(name.as_bytes());
    let need = core::mem::size_of_val(dst) as u64;
    if t.size != need {
        die_msg(&format!(
            "qwen4 tensor {name}: expected {need} bytes, got {}",
            t.size
        ));
    }
    let mut raw = vec![0u8; need as usize];
    t.read_exact(&mut raw);
    let (chunks, _) = raw.as_chunks::<8>();
    for (slot, chunk) in dst.iter_mut().zip(chunks) {
        *slot = i64::from_le_bytes(*chunk);
    }
}

/// Validates shape and byte size of one `shard_s.weight` PLE tensor.
fn validate_shard_tensor(t: &Tensor, shard: usize, rows_per_shard: &mut u64) {
    if t.dtype != i32::from(b'8') {
        die_msg(&format!("qwen4 PLE shard_{shard} must be FP8 E4M3"));
    }
    if t.ndim != 2 || t.shape[1] != Q4_PLE_HEAD_DIM as i64 || t.shape[0] <= 0 {
        die_msg(&format!(
            "qwen4 PLE shard_{shard} unexpected shape ndim={} [{}, {}]",
            t.ndim, t.shape[0], t.shape[1]
        ));
    }
    let rows = t.shape[0] as u64;
    if *rows_per_shard == 0 {
        *rows_per_shard = rows;
    } else if *rows_per_shard != rows {
        die_msg(&format!(
            "qwen4 PLE shard_{shard} has {rows} rows, expected {}",
            *rows_per_shard
        ));
    }
    let expect_bytes = rows * (Q4_PLE_HEAD_DIM as u64);
    if t.size != expect_bytes {
        die_msg(&format!(
            "qwen4 PLE shard_{shard} expected {expect_bytes} FP8 bytes, got {}",
            t.size
        ));
    }
}

/// One PLE embedding shard cached inside a guard-pool-accounted host buffer.
struct CachedPleShard {
    /// Sector-aligned host buffer owned and released through [`MemorySlot`].
    buf: ClaimedHostBuf,
    /// Byte offset of tensor element 0 relative to `buf.as_ptr()`.
    head_off: usize,
    /// Logical tensor length in bytes.
    len: usize,
}

impl CachedPleShard {
    /// Returns the 128-byte FP8 slice for `local_row`.
    fn row(&self, local_row: usize) -> &[u8] {
        let start = self.head_off + local_row * Q4_PLE_HEAD_DIM;
        let end = start + Q4_PLE_HEAD_DIM;
        debug_assert!(end <= self.head_off + self.len);
        &self.buf.as_slice()[start..end]
    }
}

/// Reads sector-aligned bytes covering `[off, off + len)` from `fd` into `buf`.
fn pread_shard_sectors(
    fd: c_int,
    off: u64,
    len: u64,
    buf: &mut ClaimedHostBuf,
) -> Result<usize, i32> {
    let aligned_off = off & !SECTOR_MASK;
    let head = (off - aligned_off) as usize;
    let total = ((off + len - aligned_off) + SECTOR_MASK) & !SECTOR_MASK;
    let total_usize = total as usize;
    if total > buf.capacity().get() {
        return Err(libc::ENOMEM);
    }
    let dst = buf.as_mut_slice();
    let mut done = 0usize;
    while done < total_usize {
        let want = (total_usize - done).min(SHARD_READ_CHUNK);
        let file_pos = (aligned_off + done as u64) as libc::off_t;
        // SAFETY: `dst[done..done + want]` is writable and `fd` is open.
        let got = unsafe {
            libc::pread(
                fd,
                dst.as_mut_ptr().add(done).cast::<c_void>(),
                want,
                file_pos,
            )
        };
        if got < 0 {
            let err = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if err == libc::EINTR {
                continue;
            }
            return Err(err);
        }
        if got == 0 {
            // Trailing partial sector at EOF stays zero-filled beyond `head + len`.
            if done >= head + (len as usize) {
                break;
            }
            return Err(libc::EIO);
        }
        done += got as usize;
    }
    Ok(head)
}

/// Evictable host cache and SSD row reader for Qwen4 layer-1 PLE shards.
///
/// Must stay at a stable heap address (`Box<PleCache>`) because `slot` is linked
/// intrusively into the owning [`Memory`] list.
pub struct PleCache {
    /// Immutable hash parameters and safetensors file spans.
    pub meta: PleMetadata,
    /// Intrusive memory-governor slot accounting every cached [`ClaimedHostBuf`].
    slot: MemorySlot,
    /// Per-shard cached host buffers guarded for safe re-entrant eviction.
    shards: Mutex<Vec<Option<CachedPleShard>>>,
    /// Reusable flag recording whether `slot` was registered with `Memory`.
    registered: bool,
}

// SAFETY: `slot` pointers are managed under `Memory`'s internal mutex and `shards` uses `Mutex`.
unsafe impl Send for PleCache {}
// SAFETY: Shared access synchronizes shard state via `Mutex` and `Memory`'s internal mutex.
unsafe impl Sync for PleCache {}

/// Eviction callback registered on [`PleCache::slot`] to drop all cached shards under pressure.
///
/// # Safety
/// `ctx` must point to a live heap-pinned [`PleCache`].
unsafe extern "C" fn evict_ple_cache(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: Caller passes the exact `PleCache` pointer registered with `memory_slot_init`.
    let cache = unsafe { &*ctx.cast::<PleCache>() };
    cache.evict_all();
}

impl PleCache {
    /// Allocates a heap-pinned [`PleCache`] and registers its evictable slot
    /// inside `account` as a dependent child of `backbone`.
    ///
    /// # Safety
    /// `account` and `backbone` must point to live initialized memory nodes that
    /// outlive the returned box.
    pub unsafe fn new(
        meta: PleMetadata,
        account: *mut MemoryAccount,
        backbone: BackboneSlotRef,
    ) -> Box<Self> {
        let count = meta.shards.len();
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(None);
        }
        let mut boxed = Box::new(Self {
            meta,
            slot: MemorySlot::default(),
            shards: Mutex::new(slots),
            registered: false,
        });
        let self_ptr = (&raw mut *boxed).cast::<c_void>();
        // SAFETY: `boxed` lives at a stable heap address until `Drop` removes `slot`.
        unsafe {
            memory_slot_init(
                &raw mut boxed.slot,
                account,
                MemoryKind::Model,
                backbone.as_ptr(),
                c"qwen4 ple cache".as_ptr(),
                Some(evict_ple_cache),
                self_ptr,
            );
            memory_slot_set_role(&raw mut boxed.slot, MemoryRole::Experts as c_int);
            boxed.slot.automatic = 1;
        }
        boxed.registered = true;
        boxed
    }

    /// Returns the raw address of this cache's accounting [`MemorySlot`].
    pub fn slot_ptr(&self) -> *mut MemorySlot {
        (&raw const self.slot).cast_mut()
    }

    /// Returns how many PLE shards are currently resident in host memory.
    pub fn cached_shard_count(&self) -> usize {
        let guard = self.shards.lock().expect("ple cache mutex poisoned");
        guard.iter().filter(|s| s.is_some()).count()
    }

    /// Returns total sector-padded bytes currently claimed by cached PLE shards.
    pub fn cached_bytes(&self) -> u64 {
        let guard = self.shards.lock().expect("ple cache mutex poisoned");
        guard
            .iter()
            .filter_map(|s| s.as_ref().map(|c| c.buf.capacity().get()))
            .sum()
    }

    /// Drops every cached [`ClaimedHostBuf`], synchronously releasing its memory claims.
    pub fn evict_all(&self) {
        // Move buffers out under the lock, then drop outside so `memory_release`
        // never runs while holding `self.shards`.
        let released: Vec<Option<CachedPleShard>> = {
            let mut guard = self.shards.lock().expect("ple cache mutex poisoned");
            guard.iter_mut().map(Option::take).collect()
        };
        drop(released);
        if self.registered {
            // SAFETY: `self.slot` is registered and live; shrinks `bytes` down to `payload`.
            unsafe { memory_shrink(self.slot_ptr()) };
        }
    }

    /// Optionally caches PLE shards using `ClaimedHostBuf::alloc_optional`
    /// (`MemoryAdmission::Speculative`) until the first refusal or pressure signal.
    ///
    /// Stops immediately when `ClaimedHostBuf::alloc_optional` returns `None`,
    /// when `stop_on_quit` observes shutdown, or when an I/O read fails, leaving
    /// uncached shards streaming from SSD.
    pub fn try_preload_shards(&self, stop_on_quit: bool) -> usize {
        let slot = self.slot_ptr();
        let mut loaded = 0usize;
        for (idx, span) in self.meta.shards.iter().enumerate() {
            if stop_on_quit && is_shutdown_requested() {
                break;
            }
            {
                let guard = self.shards.lock().expect("ple cache mutex poisoned");
                if guard[idx].is_some() {
                    loaded += 1;
                    continue;
                }
            }
            let cap = AlignedIoBytes::region_for(LogicalBytes::new(span.len));
            // SAFETY: `slot` belongs to a live `Memory`, depends on `backbone`, and outlives `buf`.
            let Some(mut buf) = (unsafe { ClaimedHostBuf::alloc_optional(slot, cap) }) else {
                break;
            };
            let Ok(head_off) = pread_shard_sectors(span.fd, span.off, span.len, &mut buf) else {
                drop(buf);
                break;
            };
            let mut guard = self.shards.lock().expect("ple cache mutex poisoned");
            guard[idx] = Some(CachedPleShard {
                buf,
                head_off,
                len: span.len as usize,
            });
            loaded += 1;
        }
        loaded
    }

    /// Gathers `global_rows.len()` 128-byte FP8 rows into `dst` (length `global_rows.len() * 128`).
    ///
    /// Cached shards are copied directly from their [`ClaimedHostBuf`]; uncached
    /// shards are grouped and fetched via coalesced uncached `io_read_rows`.
    pub fn gather_rows(&self, global_rows: &[i64], dst: &mut [u8]) {
        let total = global_rows.len();
        debug_assert_eq!(dst.len(), total * Q4_PLE_HEAD_DIM);
        if total == 0 {
            return;
        }
        let rps = self.meta.rows_per_shard;
        let num_shards = self.meta.shards.len();

        // Collect SSD misses outside the lock to keep eviction re-entry non-blocking.
        let mut misses: Vec<(usize, i64, usize)> = Vec::new();
        {
            let guard = self.shards.lock().expect("ple cache mutex poisoned");
            let mut any_hit = false;
            for (out_i, &grow) in global_rows.iter().enumerate() {
                if grow < 0 {
                    die_msg(&format!("qwen4 PLE negative row index {grow}"));
                }
                let gu = grow as u64;
                let shard_idx = (gu / rps) as usize;
                let local_row = (gu % rps) as usize;
                if shard_idx >= num_shards {
                    die_msg(&format!(
                        "qwen4 PLE row {grow} maps to out-of-range shard {shard_idx}"
                    ));
                }
                if let Some(cached) = guard[shard_idx].as_ref() {
                    let out_off = out_i * Q4_PLE_HEAD_DIM;
                    dst[out_off..out_off + Q4_PLE_HEAD_DIM].copy_from_slice(cached.row(local_row));
                    any_hit = true;
                } else {
                    misses.push((shard_idx, local_row as i64, out_i));
                }
            }
            if any_hit {
                // SAFETY: `self.slot` is initialized and live inside `Memory`.
                unsafe { memory_touch(self.slot_ptr()) };
            }
        }

        if misses.is_empty() {
            return;
        }
        misses.sort_unstable_by_key(|&(s, r, _)| (s, r));

        let mut local_ids: Vec<i64> = Vec::new();
        let mut scratch: Vec<u8> = Vec::new();
        let mut pos = 0usize;
        while pos < misses.len() {
            let shard_idx = misses[pos].0;
            let mut end = pos + 1;
            while end < misses.len() && misses[end].0 == shard_idx {
                end += 1;
            }
            let n = end - pos;
            local_ids.clear();
            for &(_, local_row, _) in &misses[pos..end] {
                local_ids.push(local_row);
            }
            scratch.resize(n * Q4_PLE_HEAD_DIM, 0);
            let span = self.meta.shards[shard_idx];
            // SAFETY: `local_ids` has `n` valid row indices and `scratch` holds `n * 128` bytes.
            unsafe {
                io_read_rows(
                    span.fd,
                    span.off,
                    Q4_PLE_HEAD_DIM as u32,
                    local_ids.as_ptr(),
                    n as c_int,
                    scratch.as_mut_ptr(),
                );
            }
            for (k, &(_, _, out_i)) in misses[pos..end].iter().enumerate() {
                let src_off = k * Q4_PLE_HEAD_DIM;
                let dst_off = out_i * Q4_PLE_HEAD_DIM;
                dst[dst_off..dst_off + Q4_PLE_HEAD_DIM]
                    .copy_from_slice(&scratch[src_off..src_off + Q4_PLE_HEAD_DIM]);
            }
            pos = end;
        }
    }
}

impl Drop for PleCache {
    fn drop(&mut self) {
        self.evict_all();
        if self.registered {
            // SAFETY: `self.slot` was registered in `PleCache::new` and all buffers are dropped.
            unsafe { memory_slot_remove(&raw mut self.slot) };
            self.registered = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{memory_account_init, memory_free, memory_new, memory_set_limit};
    use core::ptr;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::unix::io::AsRawFd;

    /// Builds a synthetic `PleMetadata` using the checkpoint's actual multipliers and prime table.
    fn synthetic_meta(shards: Vec<PleShardSpan>, rows_per_shard: u64) -> PleMetadata {
        PleMetadata {
            multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_vocab_sizes: [
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ],
            head_offsets: [
                0,
                10_000_019,
                20_000_098,
                30_000_201,
                40_000_322,
                50_000_461,
                60_000_602,
                70_000_771,
                80_000_960,
                90_001_183,
                100_001_412,
                110_001_659,
                120_001_912,
                130_002_173,
                140_002_444,
                150_002_747,
            ],
            eos_token_id: 248_044,
            weight_scale: 21.0 / 4096.0,
            rows_per_shard,
            shards,
        }
    }

    #[test]
    fn ple_ngram_hash_matches_eos_reset_and_step_parity() {
        let meta = synthetic_meta(Vec::new(), 1_250_028);
        let eos = meta.eos_token_id;
        let seq = [10, 20, 30, eos, 40, 50, eos, eos, 60];
        let mut full = vec![0i64; seq.len() * Q4_PLE_HEADS];
        let ctx_full = meta.compute_ngram_ids([eos, eos], &seq, &mut full);

        // Single-token incremental hashing must match full-sequence hashing identically.
        let mut step_all = vec![0i64; seq.len() * Q4_PLE_HEADS];
        let mut ctx = [eos, eos];
        for (i, &tok) in seq.iter().enumerate() {
            ctx = meta.compute_ngram_ids(
                ctx,
                &[tok],
                &mut step_all[i * Q4_PLE_HEADS..(i + 1) * Q4_PLE_HEADS],
            );
        }
        assert_eq!(full, step_all);
        assert_eq!(ctx_full, ctx);
        assert_eq!(ctx, [eos, 60]);

        // Token right after `eos` (`40` at index 4) must match `40` at position 0.
        let mut fresh40 = [0i64; Q4_PLE_HEADS];
        meta.compute_ngram_ids([eos, eos], &[40], &mut fresh40);
        assert_eq!(&full[4 * Q4_PLE_HEADS..5 * Q4_PLE_HEADS], &fresh40);

        // Second token after `eos` (`50` at index 5) has bigram `(50, 40)` and trigram `(50, 40, eos)`.
        let mut fresh4050 = [0i64; 2 * Q4_PLE_HEADS];
        meta.compute_ngram_ids([eos, eos], &[40, 50], &mut fresh4050);
        assert_eq!(
            &full[5 * Q4_PLE_HEADS..6 * Q4_PLE_HEADS],
            &fresh4050[Q4_PLE_HEADS..]
        );

        // `eos` itself at index 3 still sees prior non-eos tokens `30` and `20`.
        let m = meta.multipliers;
        let want_mix3 = i64::from(eos).wrapping_mul(m[0])
            ^ i64::from(30).wrapping_mul(m[1])
            ^ i64::from(20).wrapping_mul(m[2]);
        let want_h8 = want_mix3.rem_euclid(meta.head_vocab_sizes[8]) + meta.head_offsets[8];
        assert_eq!(full[3 * Q4_PLE_HEADS + 8], want_h8);
    }

    #[test]
    fn ple_cache_uses_claimed_host_buf_respects_budget_and_evicts_cleanly() {
        let dir = std::env::temp_dir().join(format!("eremite-ple-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let file_path = dir.join("shards.bin");
        let rows_per_shard = 512usize;
        let shard_bytes = rows_per_shard * Q4_PLE_HEAD_DIM; // 64 KiB
        // Add an unaligned 10-byte prefix (matching checkpoint shard_0..11 offset % 16 == 10).
        let unaligned_prefix = 10usize;
        let num_shards = 4usize;
        let mut payload = vec![0u8; unaligned_prefix + num_shards * shard_bytes];
        for s in 0..num_shards {
            for r in 0..rows_per_shard {
                let off = unaligned_prefix + s * shard_bytes + r * Q4_PLE_HEAD_DIM;
                for c in 0..Q4_PLE_HEAD_DIM {
                    payload[off + c] = ((s * 53 + r * 7 + c) & 0xff) as u8;
                }
            }
        }
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&file_path)
                .expect("write shard file");
            f.write_all(&payload).expect("write payload");
        }
        let f = OpenOptions::new()
            .read(true)
            .open(&file_path)
            .expect("open shard file");
        let fd = f.as_raw_fd();
        let spans: Vec<PleShardSpan> = (0..num_shards)
            .map(|s| PleShardSpan {
                fd,
                off: (unaligned_prefix + s * shard_bytes) as u64,
                len: shard_bytes as u64,
            })
            .collect();
        let meta = synthetic_meta(spans, rows_per_shard as u64);

        let one_region = AlignedIoBytes::region_for(LogicalBytes::new(shard_bytes as u64)).get();
        // SAFETY: `memory` and `account` outlive `cache`.
        unsafe {
            let mem = memory_new();
            // Permit only 2 shards (`MemoryAdmission::Cache`), forcing shards 2 and 3 to stream.
            let limit = one_region * 2 + (one_region / 2);
            memory_set_limit(mem, limit);
            let mut account = MemoryAccount::default();
            memory_account_init(mem, &raw mut account, c"ple-test".as_ptr(), limit);
            let mut backbone = MemorySlot::default();
            memory_slot_init(
                &raw mut backbone,
                &raw mut account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"backbone".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let dep = BackboneSlotRef::new(&raw mut backbone).expect("non-null backbone");

            let cache = PleCache::new(meta, &raw mut account, dep);
            assert_eq!((*cache.slot_ptr()).dependency, dep.as_ptr());
            let cached = cache.try_preload_shards(false);
            assert!(
                cached <= 2,
                "expected at most 2 cached shards under budget, got {cached}"
            );
            assert_eq!(cache.cached_bytes(), (cached as u64) * one_region);
            assert_eq!((*cache.slot_ptr()).bytes, (cached as u64) * one_region);

            // Gather rows spanning both cached and SSD-streamed shards, including duplicates.
            let queries = [
                0i64,
                511,
                512 + 17,
                2 * 512 + 99,
                3 * 512 + 511,
                2 * 512 + 99,
            ];
            let mut got = vec![0u8; queries.len() * Q4_PLE_HEAD_DIM];
            cache.gather_rows(&queries, &mut got);
            for (i, &q) in queries.iter().enumerate() {
                let s = (q as usize) / rows_per_shard;
                let r = (q as usize) % rows_per_shard;
                let want_off = unaligned_prefix + s * shard_bytes + r * Q4_PLE_HEAD_DIM;
                assert_eq!(
                    &got[i * Q4_PLE_HEAD_DIM..(i + 1) * Q4_PLE_HEAD_DIM],
                    &payload[want_off..want_off + Q4_PLE_HEAD_DIM],
                    "mismatch for query {i} (row {q})"
                );
            }

            // Explicit eviction callback must release every byte cleanly back to zero.
            evict_ple_cache((&raw const *cache).cast_mut().cast::<c_void>());
            assert_eq!(cache.cached_shard_count(), 0);
            assert_eq!(cache.cached_bytes(), 0);
            assert_eq!((*cache.slot_ptr()).bytes, 0);

            drop(cache);
            memory_free(mem);
        }
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_cache_depends_on_backbone_and_refuses_preload_under_warning_pressure() {
        use crate::memory::{memory_set_policy, memory_set_reserve};
        use crate::platform::memory_policy::{
            PlatformMemoryMacosConfig, platform_memory_free, platform_memory_new_macos,
        };
        use crate::platform::system_memory::{SystemMemoryCounters, SystemMemoryPressure};

        extern "C" fn sim_counters() -> SystemMemoryCounters {
            SystemMemoryCounters {
                free: 32u64 << 30,
                file: 4u64 << 30,
                total: 128u64 << 30,
                ..SystemMemoryCounters::default()
            }
        }
        extern "C" fn sim_warning() -> SystemMemoryPressure {
            SystemMemoryPressure::Warning
        }
        extern "C" fn sim_compressed(_peak: c_int) -> u64 {
            0
        }

        let dir =
            std::env::temp_dir().join(format!("eremite-ple-pressure-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let file_path = dir.join("shards.bin");
        let rows_per_shard = 512usize;
        let shard_bytes = rows_per_shard * Q4_PLE_HEAD_DIM;
        let payload = vec![0x5au8; shard_bytes];
        std::fs::write(&file_path, &payload).expect("write shard");
        let f = OpenOptions::new()
            .read(true)
            .open(&file_path)
            .expect("open");
        let meta = synthetic_meta(
            vec![PleShardSpan {
                fd: f.as_raw_fd(),
                off: 0,
                len: shard_bytes as u64,
            }],
            rows_per_shard as u64,
        );

        unsafe {
            let cfg = PlatformMemoryMacosConfig {
                enable_occupy: 0,
                chunk_bytes: 64 << 20,
                hysteresis_bytes: 256 << 20,
                max_occupy_bytes: 0,
                read_counters: Some(sim_counters),
                read_pressure: Some(sim_warning),
                read_compressed: Some(sim_compressed),
                alloc_chunk: None,
                free_chunk: None,
            };
            let pm = platform_memory_new_macos(&raw const cfg);
            let mem = memory_new();
            memory_set_limit(mem, 64u64 << 30);
            memory_set_reserve(mem, 2u64 << 30, None, None);
            memory_set_policy(mem, pm);

            let mut account = MemoryAccount::default();
            memory_account_init(mem, &raw mut account, c"ple-pressure".as_ptr(), 0);
            let mut backbone = MemorySlot::default();
            memory_slot_init(
                &raw mut backbone,
                &raw mut account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"backbone".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let dep = BackboneSlotRef::new(&raw mut backbone).expect("non-null backbone");
            let cache = PleCache::new(meta, &raw mut account, dep);
            assert_eq!(
                (*cache.slot_ptr()).dependency,
                dep.as_ptr(),
                "PLE cache slot must depend on the model's backbone weight slot"
            );
            assert_eq!(
                cache.try_preload_shards(false),
                0,
                "PLE cache preload must refuse under OS Warning pressure"
            );

            let mut out = vec![0u8; Q4_PLE_HEAD_DIM];
            cache.gather_rows(&[17], &mut out);
            assert!(out.iter().all(|&b| b == 0x5a));

            drop(cache);
            platform_memory_free(pm);
            memory_free(mem);
        }
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
