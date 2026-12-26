//! White-box checkpoint tests for DeepSeek V4.1 Flash.
//!
//! Each test loads a full real checkpoint and must run one model process at a time.
//! Run a single test with `EREMITE_CHECKPOINT` set and `--ignored --nocapture`.

use core::ffi::{c_char, c_int, c_void};
use core::fmt::Write as _;
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::{AtomicI32, Ordering};
use std::env;
use std::ffi::{CStr, CString};
use std::fs;
use std::io::{self, Read, Write};
use std::sync::Mutex;

use crate::base::{is_shutdown_requested, monotonic_seconds};
use crate::engine::expert_store::{
    ExpertStore, ExpertStoreCounts, MemorySettings, expert_store_bytes, expert_store_counts,
    expert_store_set_memory, expert_store_set_prompt_layer as real_expert_store_set_prompt_layer,
    expert_store_unprotect_read_aheads as real_expert_store_unprotect_read_aheads,
};
use crate::engine::pass::{
    PASS_WAIT_OTHER, Pass, PassWait, pass_block, pass_free, pass_ready, pass_resume,
    pass_wait_for_any,
};
use crate::engine::sampling::{
    Sampler, sample_greedy, sample_token, sample_verify_drafts, sample_verify_sampled_drafts,
    sampler_set_seed,
};
use crate::engine::tokenizer::{
    Tokenizer, tokenizer_encode_prompt, tokenizer_encode_with_added, tokenizer_open,
    tokenizer_require_added,
};
use crate::gpu::{Buf, Gpu, gpu_new, gpu_return_freed_memory, gpu_sync, gpu_times};
use crate::kernels::kernel_library_source;
use crate::memory::{
    Memory, MemoryAccount, MemoryKind, MemorySlot, memory_account_init, memory_new,
    memory_set_eviction_callback, memory_slot_init,
};
use crate::model::abi::{
    DeepSeekOptions, FamilyOptions, ModelCounters, ModelOps, ModelState, Options,
};
use crate::model::{model_find_family, model_open};
use crate::platform::threads::{ThreadsEvent, threads_event_new};

use super::ops::{HookGuard, TestHooks};
use super::state::{
    CAND, EROW, GL, GP, H1, PR, PTOK, PW, RT, SHO, TILES, TP, WIN, XQ, active, cand_words,
    ced_active, ced_compact, ced_first, comp_row_bytes, decode_rows, draft_ptr, ds_opt,
    experts_store, forward_info, gpu, history, key_row_bytes, layer_ptr, logits, opt,
    prefill_chunk, prefill_n, prompt_pass, replay_margin, ring_rows, saved_bytes, work_buffer_ptrs,
};
use super::types::{
    BLOCK, CAND_TOP, DRAFTS, ENCODER_LAST_LAYER, HEAD_DIM, HISTORY_LEN, IDX_DIM, LAYERS, MB,
    RT_ROW_INTS, Snapshot, State, TOPK, VOCAB, WINDOW,
};
use super::{
    deepseek_accept, deepseek_continue_at, deepseek_decode_rows, deepseek_forward,
    deepseek_last_forward_info, deepseek_load, deepseek_ops, deepseek_prefill,
    deepseek_propose_drafts, deepseek_restore_rewind_point, deepseek_save_rewind_point,
    deepseek_set_state_in_use, deepseek_snapshot_extent, deepseek_snapshot_free,
    deepseek_snapshot_pos, deepseek_snapshot_restore, deepseek_snapshot_take, deepseek_state_copy,
    deepseek_state_free, deepseek_state_new, deepseek_verify, deepseek_zero_state,
};

/// Default memory in GiB reserved for other processes during checkpoint tests.
const DEFAULT_RESERVE_GIB: f64 = 4.0;
/// Length in bytes of a SHA-256 digest.
const SHA256_DIGEST_LEN: usize = 32;
/// Sentinel zero byte passed to SHA-256 when hashing empty slices.
const EMPTY_HASH_BYTE: u8 = 0;

/// Serializes checkpoint tests that mutate process-global DeepSeek engine state.
static CHECKPOINT_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Maximum input file size in bytes accepted by the CED check (2 MiB).
const CED_INPUT_LIMIT: usize = 2 * 1024 * 1024;
/// Context capacity in tokens used by the CED check.
const CED_CTX: c_int = 32_768;
/// Exclusive upper bound on encoded prompt tokens in the CED check.
const CED_MAX_PROMPT: c_int = 16_384;
/// Default number of teacher-forced steps in the CED numerical study.
const CED_DEFAULT_STEPS: c_int = 16;
/// Maximum number of teacher-forced steps in the CED numerical study.
const CED_MAX_STEPS: c_int = 64;
/// Maximum generated token count in a CED benchmark run.
const CED_MAX_BENCH: c_int = 4096;
/// Maximum accepted runtime CED replay depth in tokens.
const CED_MAX_DEPTH: c_int = 1 << 20;
/// Deterministic sampling seed used by the CED study and benchmark.
const CED_SEED: u64 = 12_345;
/// Default model memory budget in GiB for the CED check.
const CED_DEFAULT_MEMORY_GIB: f64 = 20.0;
/// Minimum allowed model memory budget in GiB for the CED check.
const CED_MIN_MEMORY_GIB: f64 = 16.0;
/// Maximum allowed model memory budget in GiB for the CED check.
const CED_MAX_MEMORY_GIB: f64 = 80.0;
/// Minimum allowed reserve memory budget in GiB for the CED check.
const CED_MIN_RESERVE_GIB: f64 = 2.0;
/// Maximum allowed reserve memory budget in GiB for the CED check.
const CED_MAX_RESERVE_GIB: f64 = 16.0;
/// First layer where CED restricts the sliding attention window.
const CED_CHECK_LAYER: c_int = ENCODER_LAST_LAYER;
/// Minimum elapsed seconds divisor preventing division by zero in decode rate.
const CED_MIN_SECONDS: f64 = 1e-9;

/// Default model memory budget in GiB for the batched draft-ring check.
const DRAFT_ROWS_MEMORY_GIB: f64 = 46.0;
/// Context capacity in tokens for the batched draft-ring check.
const DRAFT_ROWS_CTX: c_int = 4096;
/// Number of draft proposals enabled for the batched draft-ring check.
const DRAFT_ROWS_DEPTH: c_int = 2;
/// Token buffer capacity for the batched draft-ring prompt.
const DRAFT_ROWS_PROMPT_CAP: usize = 256;
/// Token length difference between the two sequences decoded together.
const DRAFT_ROWS_LEN_DELTA: c_int = 3;

/// Model memory budget in GiB for the DSpark verify-state check.
const DSPARK_STATE_MEMORY_GIB: f64 = 26.0;
/// Context capacity in tokens for the DSpark verify-state check.
const DSPARK_STATE_CTX: c_int = 2048;

/// Maximum draft proposals per pass accepted by the interleaved passes check.
const PASSES_MAX_DRAFTS: c_int = 15;
/// Maximum batched rows per pass accepted by the interleaved passes check.
const PASSES_MAX_ROWS: usize = 8;
/// Maximum concurrent passes interleaved in a single phase.
const PASSES_MAX_CONCURRENT: usize = 4;
/// Default model memory budget in GiB for the interleaved passes check.
const PASSES_DEFAULT_MEMORY_GIB: f64 = 40.0;
/// Context capacity in tokens for the interleaved passes check.
const PASSES_CTX: c_int = 32_768;
/// Default prompt token count per pass in the interleaved passes check.
const PASSES_DEFAULT_TOKENS: c_int = 600;
/// Default decoded token count per pass in the interleaved passes check.
const PASSES_DEFAULT_DECODE: c_int = 16;
/// Token offset between successive rows within a multi-row pass job.
const PASSES_ROW_STRIDE: usize = 211;
/// Length decrement between successive rows within a multi-row pass job.
const PASSES_ROW_LEN_STEP: c_int = 17;
/// Maximum bytes overwritten per shared work buffer between pass turns (1 MiB).
const PASSES_GARBAGE_LIMIT: usize = 1 << 20;
/// Sentinel byte written into shared work buffers between pass turns.
const PASSES_GARBAGE_BYTE: u8 = 0xAB;
/// Initial 64-bit FNV-1a offset basis for pass logit digests.
const FNV_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;
/// 64-bit FNV-1a prime multiplier for pass logit digests.
const FNV_PRIME: u64 = 1_099_511_628_211;
/// Bytes per gibibyte for reporting overwritten shared work volume.
const BYTES_PER_GIB: f64 = (1u64 << 30) as f64;
/// Number of per-pass temporary workspace buffers exempt from garbage fills.
const PASS_WORK_BUF_COUNT: usize = 13;

/// Default model memory budget in GiB for the prefill-pruning check.
const PRUNE_MEMORY_GIB: f64 = 26.0;
/// Context capacity in tokens for the prefill-pruning check.
const PRUNE_CTX: c_int = 131_072;
/// Default draft depth enabled in the prefill-pruning check.
const PRUNE_DEFAULT_DRAFT: c_int = 2;
/// Wide context-lookup proposal depth enabled by the wide flag.
const PRUNE_WIDE_LOOKUP: c_int = 15;
/// Default prefix snapshot position in the prefill-pruning check.
const PRUNE_DEFAULT_PREFIX: c_int = 1024;
/// Default synthetic prompt length in the prefill-pruning check.
const PRUNE_DEFAULT_TOKENS: c_int = 8192;
/// Extended synthetic prompt length crossing one 16,384-token chunk boundary.
const PRUNE_LONG_TOKENS: c_int = 16_384 + 137;
/// Standard prefill chunk size in tokens for the prefill-pruning check.
const PRUNE_CHUNK_16K: c_int = 16_384;
/// Large prefill chunk size in tokens when the 32k chunk option is enabled.
const PRUNE_CHUNK_32K: c_int = 32_768;
/// Maximum rendered input size in bytes accepted by the prefill-pruning check (512 KiB).
const PRUNE_INPUT_LIMIT: usize = 512 << 10;
/// Greedy continuation steps checked after each pruned prefill.
const PRUNE_STEPS: usize = 8;
/// Number of tokens encoded in each coarse candidate block bit.
const PRUNE_CAND_BLOCK: c_int = 8;
/// Token buffer capacity for the repeating pruning sample pattern.
const PRUNE_PATTERN_CAP: usize = 128;

/// Model memory budget in GiB for the prefill-state ring check.
const PREFILL_STATE_MEMORY_GIB: f64 = 20.0;
/// Context capacity in tokens for the prefill-state ring check.
const PREFILL_STATE_CTX: c_int = 2048;
/// Prompt length in tokens used by the prefill-state ring check.
const PREFILL_STATE_TOKENS: usize = 256;
/// Token buffer capacity for the repeating prefill-state pattern.
const PREFILL_STATE_PATTERN_CAP: usize = 64;

/// Allowed SNR drop in dB for a replay over decoded rows relative to the continued conversation.
const FORK_MARGIN_DB: f64 = 6.0;
/// SNR ceiling in dB treated as exact equality when comparing replays over decoded rows.
const FORK_EQUAL_DB: f64 = 40.0;
/// Default model memory budget in GiB for the prefix-fork check.
const FORK_DEFAULT_MEMORY_GIB: f64 = 40.0;
/// Context capacity in tokens for the prefix-fork check.
const FORK_CTX: c_int = 32_768;
/// Greedy tokens verified after every forked prefill.
const FORK_NEXT: usize = 16;
/// Length in tokens of the first decoded reply in the fork conversation.
const FORK_REPLY1: c_int = 256;
/// Length in tokens of the second decoded reply in the fork conversation.
const FORK_REPLY2: c_int = 128;
/// Maximum snapshots recorded along the source fork conversation.
const FORK_MAX_SAVED: usize = 16;
/// Maximum fork positions checked in one run.
const FORK_MAX_POSITIONS: usize = 64;
/// Default count of pseudo-random fork positions appended after class positions.
const FORK_DEFAULT_RANDOMS: usize = 16;
/// Prompt length in tokens used per unrendered sample in measure mode.
const FORK_MEASURE_PROMPT: usize = 2000;
/// Decoded reply length in tokens used in measure mode.
const FORK_MEASURE_DECODE: usize = 256;
/// Token buffer capacity for the synthetic tool-result turn.
const FORK_EXTRA_CAP: usize = 1024;
/// Token buffer capacity for the divergent fork suffix.
const FORK_SUFFIX_CAP: usize = 64;
/// Number of stale ring rows created in both rewind-room scenarios.
const FORK_STALE_ROWS: c_int = 3;
/// Number of rows passed to the verification call in the rewind-room check.
const FORK_VERIFY_ROWS: c_int = 4;
/// Initial xorshift64 seed selecting pseudo-random fork positions.
const FORK_RNG_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// First shift amount in the xorshift64 generator.
const XORSHIFT_A: u32 = 13;
/// Second shift amount in the xorshift64 generator.
const XORSHIFT_B: u32 = 7;
/// Third shift amount in the xorshift64 generator.
const XORSHIFT_C: u32 = 17;
/// Bytes per BF16 scalar element.
const BF16_BYTES: usize = size_of::<u16>();
/// Bytes per FP32 scalar element.
const F32_BYTES: usize = size_of::<f32>();

/// Full DeepSeek BOS token marker.
const TOK_BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
/// Full DeepSeek EOS token marker.
const TOK_EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
/// Full DeepSeek system turn marker.
const TOK_SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
/// Full DeepSeek user turn marker.
const TOK_USER: &str = "<\u{ff5c}User\u{ff5c}>";
/// Full DeepSeek assistant turn marker.
const TOK_ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";

unsafe extern "C" {
    /// Computes the 32-byte CommonCrypto SHA-256 digest of `data[..len]` into `md`.
    fn CC_SHA256(data: *const c_void, len: u32, md: *mut u8) -> *mut u8;
}

// =========================================================================
// Shared loader, environment, and comparison helpers
// =========================================================================

/// Eviction callback that returns freed GPU buffers back to the system.
unsafe extern "C" fn after_evictions(gpu_ctx: *mut c_void) {
    // SAFETY: Registered with a live `Gpu` pointer owned for the process lifetime.
    unsafe {
        gpu_return_freed_memory(gpu_ctx.cast::<Gpu>());
    }
}

/// Opens a Metal GPU with the embedded kernel library and binds its eviction callback.
unsafe fn open_gpu(memory: *mut Memory) -> *mut Gpu {
    // SAFETY: Initializes a process-lifetime GPU handle and attaches `after_evictions`.
    unsafe {
        let mut length: usize = 0;
        let source = kernel_library_source(&raw mut length);
        let handle = gpu_new(source, length);
        memory_set_eviction_callback(memory, Some(after_evictions), handle.cast::<c_void>());
        handle
    }
}

/// Loads the DeepSeek model from `dir` with `model_gib` of model memory and `reserve_gib` kept free.
unsafe fn load_deepseek(
    dir: *const c_char,
    o: *const Options,
    model_gib: f64,
    reserve_gib: f64,
) -> bool {
    // SAFETY: Account and workspace slot are leaked intentionally so the loaded model keeps
    // stable addresses for the process lifetime.
    unsafe {
        let memory = memory_new();
        expert_store_set_memory(
            memory,
            MemorySettings {
                model_gib,
                reserve_gib,
                ..MemorySettings::default()
            },
        );
        let handle = open_gpu(memory);
        let account = Box::into_raw(Box::new(MemoryAccount::default()));
        let work = Box::into_raw(Box::new(MemorySlot::default()));
        memory_account_init(memory, account, dir, u64::MAX);
        memory_slot_init(
            work,
            account,
            MemoryKind::Model,
            ptr::null_mut(),
            c"model workspace".as_ptr(),
            None,
            ptr::null_mut(),
        );
        (*work).automatic = 1;
        deepseek_load(handle, work, dir, o) != 0
    }
}

/// Builds a quiet DeepSeek [`Options`] record with dumps and route logs disabled.
fn deepseek_options(
    ctx: c_int,
    draft: c_int,
    lookup: c_int,
    ced: c_int,
    experts: Option<&CStr>,
) -> Options {
    Options {
        ctx,
        dump_fd: -1,
        routes_fd: -1,
        draft,
        lookup,
        quiet: 1,
        fp8_kv: 0,
        family: FamilyOptions {
            deepseek: DeepSeekOptions {
                substitute: 0.0,
                experts: experts.map_or(ptr::null(), CStr::as_ptr),
                ced,
                prefill_prune: 0,
                packed_state_rows: 0,
            },
        },
    }
}

/// Returns the non-empty value of environment variable `name`, or `None` when unset or empty.
fn env_nonempty(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.is_empty())
}

/// Parses a truthy boolean flag environment variable (`1`, `true`, `yes`, `on`).
fn env_flag(name: &str) -> bool {
    match env_nonempty(name) {
        None => false,
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => panic!("invalid boolean value for {name}: {raw}"),
        },
    }
}

/// Parses an optional `c_int` environment variable, falling back to `default` when unset.
fn env_i32(name: &str, default: c_int) -> c_int {
    match env_nonempty(name) {
        None => default,
        Some(raw) => raw
            .parse::<c_int>()
            .unwrap_or_else(|err| panic!("invalid integer for {name}={raw}: {err}")),
    }
}

/// Parses an optional `f64` environment variable, falling back to `default` when unset.
fn env_f64(name: &str, default: f64) -> f64 {
    match env_nonempty(name) {
        None => default,
        Some(raw) => raw
            .parse::<f64>()
            .unwrap_or_else(|err| panic!("invalid float for {name}={raw}: {err}")),
    }
}

/// Reads the model budget in GiB for a checkpoint test.
fn checkpoint_memory_gib(default: f64) -> f64 {
    let gib = env_f64("EREMITE_MEMORY_GIB", default);
    assert!(
        gib.is_finite() && gib > 0.0,
        "EREMITE_MEMORY_GIB must be positive"
    );
    gib
}

/// Owns the optional shard path for the lifetime of a checkpoint test.
fn checkpoint_experts() -> Option<CString> {
    env_nonempty("EREMITE_EXPERTS").map(|p| to_c_string(&p, "EREMITE_EXPERTS"))
}

/// Converts `text` into a NUL-terminated [`CString`], panicking with `label` on interior NULs.
fn to_c_string(text: &str, label: &str) -> CString {
    CString::new(text.as_bytes()).unwrap_or_else(|_| panic!("{label} contains an interior NUL"))
}

/// Reads an entire text file into a NUL-terminated [`CString`].
fn read_text_file_cstr(path: &str) -> CString {
    let bytes = fs::read(path).unwrap_or_else(|err| panic!("cannot read {path}: {err}"));
    CString::new(bytes).unwrap_or_else(|_| panic!("{path} contains an interior NUL"))
}

/// Counts differing bytes between two equal-length slices.
fn bytes_differ(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len(), "byte slice length mismatch");
    a.iter().zip(b.iter()).filter(|&(x, y)| x != y).count()
}

/// Views an FP32 slice as raw native-endian bytes.
fn f32_as_bytes(slice: &[f32]) -> &[u8] {
    let byte_len = slice.len() * F32_BYTES;
    // SAFETY: Every `f32` value has initialized representation bytes.
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) }
}

/// Flushes standard output, ignoring broken-pipe errors.
fn flush_stdout() {
    let _ = io::stdout().flush();
}

/// Copies all pages of layer `layer`'s compressed rows or index keys into one contiguous buffer.
unsafe fn copy_kv_page_slice(layer: c_int, is_keys: bool) -> Vec<u8> {
    // SAFETY: Caller ensures `active` and `layer` describe a loaded KV source layer.
    unsafe {
        let y = layer_ptr(layer);
        let rb = if is_keys {
            key_row_bytes()
        } else {
            comp_row_bytes()
        } as usize;
        let off = if is_keys { (*y).key_off } else { (*y).comp_off };
        let pbytes = ((*y).kv_page_rows as usize) * rb;
        let npages = (*active).kv.npages as usize;
        let mut out = vec![0u8; npages * pbytes];
        for p in 0..npages {
            let src = (*(*active).kv.host_ptrs.add(p)).cast::<u8>().add(off);
            let dst = out.as_mut_ptr().add(p * pbytes);
            ptr::copy_nonoverlapping(src, dst, pbytes);
        }
        out
    }
}

/// Copies completed compressed rows or index keys for `prompt_n` tokens into contiguous `u16` words.
unsafe fn copy_kv_prefix_rows(layer: c_int, is_keys: bool, prompt_n: c_int) -> Vec<u16> {
    // SAFETY: Caller ensures `active` and `layer` describe a loaded KV source layer with even row widths.
    unsafe {
        let y = layer_ptr(layer);
        let row_bytes = if is_keys {
            key_row_bytes()
        } else {
            comp_row_bytes()
        } as usize;
        let off = if is_keys { (*y).key_off } else { (*y).comp_off };
        let total_rows = (prompt_n / (*y).ratio) as usize;
        let page_rows = (*y).kv_page_rows as usize;
        let total_bytes = total_rows * row_bytes;
        let mut out = vec![0u16; total_bytes / BF16_BYTES];
        let dst_bytes = out.as_mut_ptr().cast::<u8>();
        let mut row = 0usize;
        let mut page = 0usize;
        while row < total_rows {
            let take = (total_rows - row).min(page_rows);
            let src = (*(*active).kv.host_ptrs.add(page)).cast::<u8>().add(off);
            ptr::copy_nonoverlapping(src, dst_bytes.add(row * row_bytes), take * row_bytes);
            row += take;
            page += 1;
        }
        out
    }
}

/// Computes the lowercase hex SHA-256 digest of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut digest = [0u8; SHA256_DIGEST_LEN];
    let len = u32::try_from(bytes.len()).expect("SHA-256 input exceeds u32::MAX bytes");
    let data = if bytes.is_empty() {
        ptr::from_ref(&EMPTY_HASH_BYTE).cast::<c_void>()
    } else {
        bytes.as_ptr().cast::<c_void>()
    };
    // SAFETY: `data` is readable for `len` bytes and `digest` holds 32 writable bytes.
    unsafe {
        let _ = CC_SHA256(data, len, digest.as_mut_ptr());
    }
    let mut hex = String::with_capacity(SHA256_DIGEST_LEN * 2);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Formats a finite floating-point number with up to nine significant digits for JSON output.
fn fmt_g9(x: f64) -> String {
    if !x.is_finite() {
        return "null".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let exp = x.abs().log10().floor() as i32;
    if (-4..9).contains(&exp) {
        let decimals = (8 - exp).max(0) as usize;
        let mut out = format!("{x:.decimals$}");
        if out.contains('.') {
            while out.ends_with('0') {
                out.pop();
            }
            if out.ends_with('.') {
                out.pop();
            }
        }
        out
    } else {
        let out = format!("{x:.8e}");
        if let Some((mantissa, exponent)) = out.split_once('e') {
            let trimmed = mantissa.trim_end_matches('0').trim_end_matches('.');
            format!("{trimmed}e{exponent}")
        } else {
            out
        }
    }
}

// =========================================================================
// 1. model_deepseek_ced (ported from tests/model/ced.c)
// =========================================================================

/// Running numerical difference accumulator between reference and trial tensors.
#[derive(Clone, Copy, Default)]
struct CedError {
    /// Total scalar comparisons added.
    count: u64,
    /// Number of comparisons whose raw bits differed.
    different: u64,
    /// Sum of squared reference values.
    signal: f64,
    /// Sum of squared differences.
    error: f64,
    /// Largest absolute difference observed.
    max_abs: f64,
}

/// Reference cache and route snapshot captured before CED replay trials.
struct CedSnapshot {
    /// Reference top-k expert selections over the final sliding window of every layer.
    routes: Vec<c_int>,
    /// Reference BF16 sliding-window key rings for every layer.
    rings: Vec<Vec<u16>>,
    /// Reference compressed KV rows and index keys for KV source layers.
    globals: Vec<[Vec<u16>; 2]>,
}

/// Per-run hook state injecting diagnostic CED mask bounds and recording prompt routes.
struct CedHookState {
    /// Total encoded prompt tokens for the active run.
    prompt_n: c_int,
    /// Diagnostic first unmasked global token position (`0` disables override).
    check_first: c_int,
    /// Non-zero skips decoder rows before `check_first` in layers above the encoder boundary.
    check_compact: c_int,
    /// Starting global token position of the active prefill chunk.
    chunk_pos0: c_int,
    /// Token count of the active prefill chunk (`0` outside prompt layers).
    chunk_n: c_int,
    /// Next chunk-relative batch start row inside the active layer.
    cur_row: c_int,
    /// Flat `[LAYERS][WINDOW][TOPK]` buffer recording observed prompt routing selections.
    observed: Vec<c_int>,
}

impl CedHookState {
    /// Creates an empty hook state with no active diagnostic mask.
    const fn empty() -> Self {
        Self {
            prompt_n: 0,
            check_first: 0,
            check_compact: 0,
            chunk_pos0: 0,
            chunk_n: 0,
            cur_row: 0,
            observed: Vec::new(),
        }
    }
}

/// End-of-sentence token ID consulted by the draft-verification stop predicate.
static CED_EOS_TOKEN: AtomicI32 = AtomicI32::new(0);
/// Global CED diagnostic hook state guarded by the checkpoint test mutex.
static mut CED_STATE: CedHookState = CedHookState::empty();

/// Stop-token predicate returning `1` when `token` matches the checkpoint EOS token.
unsafe extern "C" fn ced_is_eos(token: c_int) -> c_int {
    c_int::from(token == CED_EOS_TOKEN.load(Ordering::Relaxed))
}

/// Computes the chunk-relative first decoder row kept under active CED compaction.
fn ced_decoder_begin(n: c_int, pos: c_int, compact: c_int, first: u32) -> c_int {
    if compact == 0 || first <= pos as u32 {
        return 0;
    }
    let diff = first - pos as u32;
    if diff < n as u32 { diff as c_int } else { n }
}

/// Records top-k expert selections for rows falling inside the final prompt window.
unsafe fn ced_record_routes(layer: c_int, row: c_int, rows: c_int, routes: *const c_int) {
    // SAFETY: Protected by the checkpoint test mutex; `routes` has `rows * RT_ROW_INTS` entries.
    unsafe {
        let st = &raw mut CED_STATE;
        if (*st).observed.is_empty() {
            return;
        }
        let prompt_n = (*st).prompt_n;
        let first = (prompt_n - WINDOW).max(0);
        let topk = TOPK as usize;
        let win = WINDOW as usize;
        let dst_ptr = (*st).observed.as_mut_ptr();
        for r in 0..rows {
            let pos = row + r;
            if (first..prompt_n).contains(&pos) {
                let dst_off = ((layer as usize) * win + (pos - first) as usize) * topk;
                let src = routes.add((r as usize) * RT_ROW_INTS);
                ptr::copy_nonoverlapping(src, dst_ptr.add(dst_off), topk);
            }
        }
    }
}

/// Hook applying diagnostic CED bounds at layer 0 and tracking per-layer batch offsets.
unsafe fn ced_hook_set_prompt_layer(store: *mut ExpertStore, layer: c_int) {
    // SAFETY: Runs on the single engine thread during hooked prompt prefill calls.
    unsafe {
        let st = &raw mut CED_STATE;
        if layer == 0 {
            let chunk_n = prefill_n;
            let chunk_pos0 = (*st).chunk_pos0;
            (*st).chunk_n = chunk_n;
            if ds_opt().ced == 0 && (*st).check_first > 0 {
                ced_first = (*st).check_first as u32;
                ced_compact = (*st).check_compact;
                ced_active = 1;
                let skipped = ced_decoder_begin(chunk_n, chunk_pos0, ced_compact, ced_first);
                forward_info.decoder_tokens -= skipped;
                forward_info.ced_applied = c_int::from(ced_compact != 0 && ced_first > 0);
            }
            (*st).cur_row = 0;
        } else if layer > 0 {
            let chunk_n = (*st).chunk_n;
            let chunk_pos0 = (*st).chunk_pos0;
            (*st).cur_row = if ced_compact != 0 && layer > ENCODER_LAST_LAYER {
                ced_decoder_begin(chunk_n, chunk_pos0, ced_compact, ced_first)
            } else {
                0
            };
        } else {
            (*st).chunk_pos0 += (*st).chunk_n;
            (*st).chunk_n = 0;
            (*st).cur_row = 0;
        }
        real_expert_store_set_prompt_layer(store, layer);
    }
}

/// Hook capturing completed router selections before clearing read-ahead protection.
unsafe fn ced_hook_unprotect_read_aheads(store: *mut ExpertStore, layer: c_int) {
    // SAFETY: Runs on the single engine thread right after `RT` completes for the active batch.
    unsafe {
        let st = &raw mut CED_STATE;
        if prompt_pass != 0 && (*st).chunk_n > 0 && (0..LAYERS).contains(&layer) {
            let cur_row = (*st).cur_row;
            let batch_m = ((*st).chunk_n - cur_row).min(MB);
            let global_row = (*st).chunk_pos0 + cur_row;
            let rt_ptr = RT.ptr.cast::<c_int>().cast_const();
            ced_record_routes(layer, global_row, batch_m, rt_ptr);
            (*st).cur_row = cur_row + batch_m;
        }
        real_expert_store_unprotect_read_aheads(store, layer);
    }
}

/// Runs prompt prefill from position 0 with the diagnostic CED and route hooks active.
unsafe fn ced_forward_prompt(tokens: *const c_int, prompt_n: c_int) -> *const f32 {
    let hooks = TestHooks {
        es_set_prompt_layer: Some(ced_hook_set_prompt_layer),
        es_unprotect_read_aheads: Some(ced_hook_unprotect_read_aheads),
        ..TestHooks::default()
    };
    // SAFETY: Guard stays alive for the full prompt call on the test thread.
    unsafe {
        let st = &raw mut CED_STATE;
        (*st).chunk_pos0 = 0;
        (*st).chunk_n = 0;
        (*st).cur_row = 0;
        let _guard = HookGuard::install(&hooks);
        deepseek_forward(tokens, prompt_n, 0)
    }
}

/// Converts one raw BF16 bit pattern to FP32.
fn unpack_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Adds one scalar pair `(a, b)` to error accumulator `s`, panicking on non-finite values.
fn add_error(s: &mut CedError, a: f32, b: f32, different: bool) {
    assert!(
        a.is_finite() && b.is_finite(),
        "nonfinite numerical comparison"
    );
    let d = f64::from(b) - f64::from(a);
    s.count += 1;
    s.different += u64::from(different);
    s.signal += f64::from(a) * f64::from(a);
    s.error += d * d;
    let abs_d = d.abs();
    if abs_d > s.max_abs {
        s.max_abs = abs_d;
    }
}

/// Formats a [`CedError`] accumulator as a compact JSON object string.
fn format_error(s: &CedError) -> String {
    let rel_rms = if s.signal != 0.0 {
        (s.error / s.signal).sqrt()
    } else {
        0.0
    };
    let snr = if s.error > 0.0 && s.signal > 0.0 {
        fmt_g9(10.0 * (s.signal / s.error).log10())
    } else {
        "null".to_string()
    };
    format!(
        "{{\"values\":{},\"different_values\":{},\"relative_rms\":{},\"max_abs\":{},\"snr_db\":{snr}}}",
        s.count,
        s.different,
        fmt_g9(rel_rms),
        fmt_g9(s.max_abs),
    )
}

/// Captures a host snapshot of observed routes, window rings, and global KV rows.
unsafe fn ced_take_snapshot(prompt_n: c_int) -> CedSnapshot {
    // SAFETY: Synchronizes GPU before copying loaded model rings and KV page slices.
    unsafe {
        gpu_sync(gpu);
        let st = &raw const CED_STATE;
        let routes = (*st).observed.clone();
        let mut rings = Vec::with_capacity(LAYERS as usize);
        let mut globals = Vec::with_capacity(LAYERS as usize);
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            let ring_len = (*y).ring.size / BF16_BYTES;
            let ring_slice = core::slice::from_raw_parts((*y).ring.ptr.cast::<u16>(), ring_len);
            rings.push(ring_slice.to_vec());
            if (*y).kv_source != 0 {
                globals.push([
                    copy_kv_prefix_rows(l, false, prompt_n),
                    copy_kv_prefix_rows(l, true, prompt_n),
                ]);
            } else {
                globals.push([Vec::new(), Vec::new()]);
            }
        }
        CedSnapshot {
            routes,
            rings,
            globals,
        }
    }
}

/// Prints cache and route comparisons against `snap` and asserts encoder/global invariance.
unsafe fn ced_report_cache(snap: &CedSnapshot, prompt_n: c_int, keep: c_int) -> u64 {
    // SAFETY: Synchronizes GPU before reading live rings and KV pages.
    unsafe {
        gpu_sync(gpu);
        let ring_cap = ring_rows() as usize;
        let head_dim = HEAD_DIM as usize;
        let topk = TOPK as usize;
        let win = WINDOW as usize;
        let first = (prompt_n - WINDOW).max(0) as usize;
        let prompt_u = prompt_n as usize;
        let st = &raw const CED_STATE;
        let observed = (*st).observed.as_slice();

        let mut all_different = 0u64;
        let mut global_different = 0u64;
        let mut route_changed = 0u64;
        let mut route_total = 0u64;
        let mut encoder = CedError::default();
        let mut decoder = CedError::default();
        let mut line = format!(
            "{{\"ced_cache\":{{\"keep_tokens\":{keep},\"first_decoder_layer\":{CED_CHECK_LAYER},\"layers\":["
        );

        for l in 0..LAYERS {
            let lu = l as usize;
            let y = layer_ptr(l);
            let mut local = CedError::default();
            let actual = core::slice::from_raw_parts(
                (*y).ring.ptr.cast::<u16>(),
                (*y).ring.size / BF16_BYTES,
            );
            let reference = snap.rings[lu].as_slice();
            for p in first..prompt_u {
                let row_off = (p % ring_cap) * head_dim;
                for (&a, &b) in reference[row_off..row_off + head_dim]
                    .iter()
                    .zip(actual[row_off..row_off + head_dim].iter())
                {
                    let fa = unpack_bf16(a);
                    let fb = unpack_bf16(b);
                    let diff = a != b;
                    add_error(&mut local, fa, fb, diff);
                    if l < CED_CHECK_LAYER {
                        add_error(&mut encoder, fa, fb, diff);
                    } else {
                        add_error(&mut decoder, fa, fb, diff);
                    }
                }
            }
            if l != 0 {
                line.push(',');
            }
            let _ = write!(
                line,
                "{{\"layer\":{l},\"local_kv\":{}}}",
                format_error(&local)
            );
            all_different += local.different;

            if (*y).kv_source != 0 {
                for (k, ref_vals) in snap.globals[lu].iter().enumerate() {
                    let current = copy_kv_prefix_rows(l, k != 0, prompt_n);
                    global_different += ref_vals
                        .iter()
                        .zip(current.iter())
                        .filter(|&(a, b)| a != b)
                        .count() as u64;
                }
            }
            if l >= CED_CHECK_LAYER {
                for r in 0..(prompt_u - first) {
                    let base = (lu * win + r) * topk;
                    let ref_r = &snap.routes[base..base + topk];
                    let obs_r = &observed[base..base + topk];
                    for &expert in ref_r {
                        if !obs_r.contains(&expert) {
                            route_changed += 1;
                        }
                        route_total += 1;
                    }
                }
            }
        }

        let _ = write!(
            line,
            "],\"encoder_local_kv\":{},\"decoder_local_kv\":{},\"global_kv_and_index_different_values\":{global_different},\"decoder_route_selections_changed\":{route_changed},\"decoder_route_selections\":{route_total}}}}}",
            format_error(&encoder),
            format_error(&decoder),
        );
        println!("{line}");
        flush_stdout();
        assert!(
            global_different == 0 && encoder.different == 0,
            "CED mask changed encoder or global cache"
        );
        all_different + route_changed
    }
}

/// Computes the numerically stable log-sum-exp across one vocabulary logit slice.
fn logsum(logits_row: &[f32]) -> f64 {
    // SAFETY: `logits_row` holds `VOCAB` readable FP32 entries.
    let best_idx = unsafe { sample_greedy(logits_row.as_ptr(), VOCAB) } as usize;
    let top = f64::from(logits_row[best_idx]);
    let sum: f64 = logits_row.iter().map(|&v| (f64::from(v) - top).exp()).sum();
    top + sum.ln()
}

/// Reads prompt text under 2 MiB from `path`, or from standard input when `path` is `"-"`.
fn read_ced_input(path: &str) -> String {
    let mut buf = Vec::new();
    let max_read = (CED_INPUT_LIMIT + 1) as u64;
    if path == "-" {
        io::stdin()
            .take(max_read)
            .read_to_end(&mut buf)
            .expect("cannot read standard input");
    } else {
        let file =
            fs::File::open(path).unwrap_or_else(|err| panic!("cannot open input {path}: {err}"));
        file.take(max_read)
            .read_to_end(&mut buf)
            .unwrap_or_else(|err| panic!("cannot read input {path}: {err}"));
    }
    assert!(
        buf.len() < CED_INPUT_LIMIT && !buf.contains(&0),
        "input must be text smaller than 2 MiB"
    );
    String::from_utf8(buf).expect("input must be valid UTF-8 text")
}

/// Runs the matched prefill and decode throughput benchmark mode of the CED check.
unsafe fn ced_benchmark(
    tk: *const Tokenizer,
    tokens: &mut [c_int],
    prompt_n: c_int,
    generate: c_int,
    keep: c_int,
) {
    // SAFETY: Caller loaded the DeepSeek model and sized `tokens` for `prompt_n + generate`.
    unsafe {
        let st = &raw mut CED_STATE;
        (*st).check_first = if keep > 0 {
            (prompt_n - keep).max(0)
        } else {
            0
        };
        let c0 = expert_store_counts(experts_store);
        let g0 = gpu_times(gpu).busy_seconds;
        let t0 = monotonic_seconds();
        let mut lg = ced_forward_prompt(tokens.as_ptr(), prompt_n);
        let prefill_bytes =
            core::slice::from_raw_parts(lg.cast::<u8>(), (VOCAB as usize) * F32_BYTES);
        let prefill_digest = sha256_hex(prefill_bytes);
        let t1 = monotonic_seconds();
        let g1 = gpu_times(gpu).busy_seconds;
        let plan = deepseek_last_forward_info();
        let c1 = expert_store_counts(experts_store);
        let rows0 = decode_rows;
        let slots0 = expert_store_bytes(experts_store);
        let mut minimum = slots0;
        let mut maximum = slots0;

        let mut sampler = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            seed: [0; 3],
            top_k: 0,
            ..Sampler::default()
        };
        sampler_set_seed(&raw mut sampler, CED_SEED);
        let mut current = sample_token(lg, VOCAB, &raw mut sampler);
        let eos_cstr = to_c_string(TOK_EOS, "EOS token");
        let eos = tokenizer_require_added(tk, eos_cstr.as_ptr());
        let draft_depth = opt.draft;
        let configured_ced = ds_opt().ced;

        let mut generated: c_int = 0;
        let mut pos = prompt_n;
        let mut proposals: c_int = 0;
        let mut accepted: c_int = 0;
        let mut passes: c_int = 0;
        while generated < generate && current != eos && !is_shutdown_requested() {
            let mut rows = [0 as c_int; (BLOCK + 1) as usize];
            rows[0] = current;
            let k = draft_depth.min(generate - generated - 1);
            let mut a: c_int = 0;
            let next = if k > 0 {
                deepseek_propose_drafts(current, pos, rows.as_mut_ptr().add(1), k);
                lg = deepseek_verify(rows.as_ptr(), k + 1, pos);
                CED_EOS_TOKEN.store(eos, Ordering::Relaxed);
                let sampled = sample_verify_drafts(
                    lg,
                    VOCAB,
                    rows.as_ptr().add(1),
                    k,
                    Some(ced_is_eos),
                    &raw mut sampler,
                    &raw mut a,
                );
                deepseek_accept(rows.as_ptr(), a + 1, pos);
                passes += 1;
                proposals += k;
                accepted += a;
                sampled
            } else {
                lg = deepseek_forward(&raw const current, 1, pos);
                sample_token(lg, VOCAB, &raw mut sampler)
            };
            for (r, &tok) in rows[..=(a as usize)].iter().enumerate() {
                tokens[pos as usize + r] = tok;
            }
            generated += a + 1;
            pos += a + 1;
            current = next;
            let bytes = expert_store_bytes(experts_store);
            minimum = minimum.min(bytes);
            maximum = maximum.max(bytes);
        }

        let t2 = monotonic_seconds();
        let g2 = gpu_times(gpu).busy_seconds;
        let c2 = expert_store_counts(experts_store);
        let emitted_bytes = core::slice::from_raw_parts(
            tokens.as_ptr().add(prompt_n as usize).cast::<u8>(),
            (generated as usize) * size_of::<c_int>(),
        );
        let output_digest = sha256_hex(emitted_bytes);
        let ced_keep = if configured_ced != 0 {
            configured_ced
        } else {
            keep
        };
        let compact_str = if plan.ced_applied != 0 {
            "true"
        } else {
            "false"
        };
        let policy = if draft_depth != 0 { "dspark" } else { "none" };
        let decode_s = t2 - t1;
        let tps = f64::from(generated) / decode_s.max(CED_MIN_SECONDS);
        let computed_rows = decode_rows - rows0;
        println!(
            "{{\"inference_bench\":{{\"ced_keep\":{ced_keep},\"compact\":{compact_str},\"draft_depth\":{draft_depth},\"prompt_tokens\":{prompt_n},\"generated\":{generated},\"prefill_seconds\":{},\"prefill_gpu_seconds\":{},\"prefill_read_bytes\":{},\"prefill_read_wait_seconds\":{},\"decode_seconds\":{},\"decode_tokens_per_second\":{},\"decode_gpu_seconds\":{},\"decode_read_bytes\":{},\"decode_read_wait_seconds\":{},\"computed_rows\":{computed_rows},\"draft_passes\":{passes},\"proposed_tokens\":{proposals},\"accepted_tokens\":{accepted},\"cache_bytes_start\":{slots0},\"cache_bytes_min\":{minimum},\"cache_bytes_max\":{maximum},\"slots_released\":{},\"output_token_sha256\":\"{output_digest}\",\"configured_ced_depth\":{configured_ced},\"last_forward_chunks\":{},\"last_forward_decoder_tokens\":{},\"prefill_logits_sha256\":\"{prefill_digest}\",\"proposal_policy\":\"{policy}\",\"decode_remaps\":{}}}}}",
            fmt_g9(t1 - t0),
            fmt_g9(g1 - g0),
            c1.bytes - c0.bytes,
            fmt_g9(c1.read_s - c0.read_s),
            fmt_g9(decode_s),
            fmt_g9(tps),
            fmt_g9(g2 - g1),
            c2.bytes - c1.bytes,
            fmt_g9(c2.read_s - c1.read_s),
            c2.given_back - c1.given_back,
            plan.chunks,
            plan.decoder_tokens,
            c2.remaps - c1.remaps,
        );
        flush_stdout();
    }
}

/// Checks CED cache/route invariance and logit differences across replay windows, or benchmarks throughput.
///
/// Environment variables:
/// - `EREMITE_CHECKPOINT`: required DeepSeek checkpoint directory (skips when unset).
/// - `EREMITE_PROMPT_FILE`: required prompt file path, or `"-"` for standard input (skips when unset).
/// - `EREMITE_EXPERTS`: optional GGUF experts override file path.
/// - `EREMITE_CED_CHAT`: optional boolean; when true, encodes the prompt verbatim without the chat wrapper.
/// - `EREMITE_CED_STEPS`: optional teacher-forced step count in `1..=64` (default `16`).
/// - `EREMITE_CED_DESCRIBE`: optional boolean; when true, prints setup JSON and exits before loading.
/// - `EREMITE_CED_COMPARE_COMPACT`: optional compact-vs-mask replay window (`0` or `>= 128`, default `0`).
/// - `EREMITE_CED_BENCH`: optional generated token count for benchmark mode (`-1` or `0..=4096`, default `-1`).
/// - `EREMITE_CED_COMPACT`: optional boolean enabling diagnostic decoder compaction.
/// - `EREMITE_CED_KEEP`: optional diagnostic replay window in benchmark mode (`0` or `>= 128`, default `0`).
/// - `EREMITE_CED_DEPTH`: optional runtime CED replay depth (`"off"` or `128..=1048576`, default `0`).
/// - `EREMITE_CED_DSPARK`: optional DSpark draft depth in `0..=5` (default `0`).
/// - `EREMITE_MEMORY_GIB`: optional model memory budget in GiB in `16..=80` (default `20`).
/// - `EREMITE_RESERVE_GIB`: optional reserve memory budget in GiB in `2..=16` (default `4`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_ced() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT and EREMITE_PROMPT_FILE to run model_deepseek_ced");
        return;
    };
    let Some(prompt_path) = env_nonempty("EREMITE_PROMPT_FILE") else {
        eprintln!("skip: set EREMITE_PROMPT_FILE to run model_deepseek_ced");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let chat_mode = env_flag("EREMITE_CED_CHAT");
    let mut steps = env_i32("EREMITE_CED_STEPS", CED_DEFAULT_STEPS);
    let describe_only = env_flag("EREMITE_CED_DESCRIBE");
    let compare_compact = env_i32("EREMITE_CED_COMPARE_COMPACT", 0);
    let bench_tokens = env_i32("EREMITE_CED_BENCH", -1);
    let compact_flag = c_int::from(env_flag("EREMITE_CED_COMPACT"));
    let keep_setting = env_i32("EREMITE_CED_KEEP", 0);
    let dspark_depth = env_i32("EREMITE_CED_DSPARK", 0);
    let memory_gib = env_f64("EREMITE_MEMORY_GIB", CED_DEFAULT_MEMORY_GIB);
    let reserve_gib = env_f64("EREMITE_RESERVE_GIB", DEFAULT_RESERVE_GIB);
    let runtime_ced = match env_nonempty("EREMITE_CED_DEPTH") {
        None => 0,
        Some(raw) if raw == "off" => 0,
        Some(raw) => {
            let depth = raw.parse::<c_int>().unwrap_or_else(|_| {
                panic!("EREMITE_CED_DEPTH takes off or 128 to {CED_MAX_DEPTH}")
            });
            assert!(
                (WINDOW..=CED_MAX_DEPTH).contains(&depth),
                "EREMITE_CED_DEPTH takes off or 128 to {CED_MAX_DEPTH}"
            );
            depth
        }
    };
    let experts = checkpoint_experts();

    assert!(
        (1..=CED_MAX_STEPS).contains(&steps),
        "steps must be 1 to 64"
    );
    assert!(
        !(runtime_ced != 0 && (bench_tokens < 0 || compact_flag != 0 || keep_setting != 0)),
        "runtime CED requires benchmark mode without diagnostic mask settings"
    );
    assert!(
        (0..=BLOCK).contains(&dspark_depth) && !(dspark_depth != 0 && compact_flag != 0),
        "invalid or unsupported DSpark study combination"
    );
    assert!(
        (-1..=CED_MAX_BENCH).contains(&bench_tokens)
            && keep_setting >= 0
            && (keep_setting == 0 || keep_setting >= WINDOW)
            && compare_compact >= 0
            && (compare_compact == 0 || compare_compact >= WINDOW),
        "invalid benchmark or replay bounds"
    );
    assert!(
        memory_gib.is_finite()
            && (CED_MIN_MEMORY_GIB..=CED_MAX_MEMORY_GIB).contains(&memory_gib)
            && reserve_gib.is_finite()
            && (CED_MIN_RESERVE_GIB..=CED_MAX_RESERVE_GIB).contains(&reserve_gib),
        "invalid cache or reserve budget"
    );

    let input = read_ced_input(&prompt_path);
    let rendered = if chat_mode {
        input
    } else {
        format!(
            "{TOK_BOS}{TOK_SYSTEM}Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n{TOK_USER}{input}{TOK_ASSISTANT}<think>"
        )
    };
    let c_dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let c_text = to_c_string(&rendered, "prompt text");
    let mut tokens = vec![0 as c_int; CED_CTX as usize];

    // SAFETY: Serialized by `CHECKPOINT_TEST_LOCK`; all C strings outlive the model calls.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), deepseek_ops.media_token);
        let prompt_n =
            tokenizer_encode_prompt(tk, c_text.as_ptr(), tokens.as_mut_ptr(), CED_MAX_PROMPT);
        assert!(
            (2..CED_MAX_PROMPT).contains(&prompt_n)
                && prompt_n + steps < CED_CTX
                && prompt_n + bench_tokens < CED_CTX,
            "prompt is outside the diagnostic bounds"
        );
        let scope = if bench_tokens >= 0 {
            "matched prefill and emitted-token throughput"
        } else if compare_compact != 0 {
            "compact decoder execution versus the same full-shape attention mask"
        } else {
            "full-shape decoder attention mask; numerical study, not CED speed measurement"
        };
        println!(
            "{{\"ced_setup\":{{\"prompt_tokens\":{prompt_n},\"requested_steps\":{steps},\"temperature\":1,\"top_p\":1,\"seed\":{CED_SEED},\"memory_gib\":{},\"reserve_gib\":{},\"draft\":{dspark_depth},\"substitution\":false,\"scope\":\"{scope}\"}}}}",
            fmt_g9(memory_gib),
            fmt_g9(reserve_gib),
        );
        flush_stdout();
        if describe_only {
            return;
        }

        let o = deepseek_options(CED_CTX, dspark_depth, 0, runtime_ced, experts.as_deref());
        assert!(
            load_deepseek(c_dir.as_ptr(), &raw const o, memory_gib, reserve_gib),
            "the model does not fit in {memory_gib} GiB of model memory"
        );

        let st = &raw mut CED_STATE;
        (*st).prompt_n = prompt_n;
        (*st).check_first = 0;
        (*st).check_compact = compact_flag;
        (*st).observed.clear();

        if bench_tokens >= 0 {
            ced_benchmark(
                tk.cast_const(),
                &mut tokens,
                prompt_n,
                bench_tokens,
                keep_setting,
            );
            (*st).check_first = 0;
            (*st).check_compact = 0;
            return;
        }

        let route_len = (LAYERS as usize) * (WINDOW as usize) * (TOPK as usize);
        (*st).observed = vec![0 as c_int; route_len];
        if compare_compact != 0 {
            (*st).check_first = (prompt_n - compare_compact).max(0);
            (*st).check_compact = 0;
        }

        let vocab_u = VOCAB as usize;
        let mut reference_logits = vec![0.0f32; (steps as usize) * vocab_u];
        let mut continuation = [0 as c_int; CED_MAX_STEPS as usize];
        let mut draws = [Sampler::default(); CED_MAX_STEPS as usize];
        let eos_cstr = to_c_string(TOK_EOS, "EOS token");
        let eos = tokenizer_require_added(tk.cast_const(), eos_cstr.as_ptr());
        let mut sampler = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            seed: [0; 3],
            top_k: 0,
            ..Sampler::default()
        };
        sampler_set_seed(&raw mut sampler, CED_SEED);

        let mut lg = ced_forward_prompt(tokens.as_ptr(), prompt_n);
        let snap = ced_take_snapshot(prompt_n);
        let mut j: c_int = 0;
        while j < steps {
            let ju = j as usize;
            let row = core::slice::from_raw_parts(lg, vocab_u);
            reference_logits[ju * vocab_u..(ju + 1) * vocab_u].copy_from_slice(row);
            draws[ju] = sampler;
            continuation[ju] = sample_token(lg, VOCAB, &raw mut sampler);
            if continuation[ju] == eos {
                steps = j + 1;
            }
            if j + 1 < steps {
                lg = deepseek_forward(continuation.as_ptr().add(ju), 1, prompt_n + j);
            }
            j += 1;
        }
        println!("{{\"ced_reference\":{{\"teacher_forced_positions\":{steps}}}}}");
        flush_stdout();

        let mut keeps = [prompt_n, 128, 256, 512, 1024];
        let trials = if compare_compact != 0 {
            keeps[0] = compare_compact;
            1
        } else {
            keeps.len()
        };

        for (trial, &keep) in keeps[..trials].iter().enumerate() {
            if trial != 0 && keep >= prompt_n {
                continue;
            }
            deepseek_zero_state();
            if compare_compact != 0 {
                (*st).check_compact = 1;
            }
            (*st).check_first = (prompt_n - keep).max(0);
            (*st).observed.fill(0);
            lg = ced_forward_prompt(tokens.as_ptr(), prompt_n);
            let cache_different = ced_report_cache(&snap, prompt_n, keep);

            let mut errors = CedError::default();
            let mut kl_sum = 0.0f64;
            let mut kl_max = 0.0f64;
            let mut tv_sum = 0.0f64;
            let mut tv_max = 0.0f64;
            let mut nll_delta = 0.0f64;
            let mut argmax_equal: c_int = 0;
            let mut sampled_equal: c_int = 0;

            for step_idx in 0..steps {
                let su = step_idx as usize;
                let ref_row = &reference_logits[su * vocab_u..(su + 1) * vocab_u];
                let got_row = core::slice::from_raw_parts(lg, vocab_u);
                let za = logsum(ref_row);
                let zb = logsum(got_row);
                let mut kl = 0.0f64;
                let mut tv = 0.0f64;
                for (&rv, &gv) in ref_row.iter().zip(got_row.iter()) {
                    add_error(&mut errors, rv, gv, rv.to_bits() != gv.to_bits());
                    let la = f64::from(rv) - za;
                    let lb = f64::from(gv) - zb;
                    let p = la.exp();
                    let q = lb.exp();
                    kl += p * (la - lb);
                    tv += (p - q).abs() / 2.0;
                }
                kl_sum += kl;
                tv_sum += tv;
                if kl > kl_max {
                    kl_max = kl;
                }
                if tv > tv_max {
                    tv_max = tv;
                }
                let chosen = continuation[su];
                let cu = chosen as usize;
                nll_delta += (f64::from(ref_row[cu]) - za) - (f64::from(got_row[cu]) - zb);
                argmax_equal +=
                    c_int::from(sample_greedy(ref_row.as_ptr(), VOCAB) == sample_greedy(lg, VOCAB));
                let mut same_draw = draws[su];
                sampled_equal += c_int::from(sample_token(lg, VOCAB, &raw mut same_draw) == chosen);
                if step_idx + 1 < steps {
                    lg = deepseek_forward(continuation.as_ptr().add(su), 1, prompt_n + step_idx);
                }
            }

            let steps_f = f64::from(steps);
            println!(
                "{{\"ced_logits\":{{\"keep_tokens\":{keep},\"positions\":{steps},\"argmax_equal\":{argmax_equal},\"same_draw_sample_equal\":{sampled_equal},\"mean_kl_nats\":{},\"max_kl_nats\":{},\"mean_total_variation\":{},\"max_total_variation\":{},\"mean_reference_token_nll_delta\":{},\"logits\":{}}}}}",
                fmt_g9(kl_sum / steps_f),
                fmt_g9(kl_max),
                fmt_g9(tv_sum / steps_f),
                fmt_g9(tv_max),
                fmt_g9(nll_delta / steps_f),
                format_error(&errors),
            );
            flush_stdout();
            if trial == 0 && (cache_different != 0 || errors.different != 0) {
                (*st).observed.clear();
                (*st).check_first = 0;
                (*st).check_compact = 0;
                let msg = if compare_compact != 0 {
                    "compact replay did not match its full-shape mask"
                } else {
                    "full-window repeat did not match the reference"
                };
                panic!("{msg}");
            }
        }

        (*st).observed.clear();
        (*st).check_first = 0;
        (*st).check_compact = 0;
    }
}

// =========================================================================
// 2. model_deepseek_draft_rows (ported from tests/model/draft_rows.c)
// =========================================================================

/// Checks that batched decoding writes the exact same DSpark draft ring bytes as solo decoding.
///
/// Environment variables:
/// - `EREMITE_CHECKPOINT`: required DeepSeek checkpoint directory (skips when unset).
/// - `EREMITE_EXPERTS`: optional GGUF experts override file path.
/// - `EREMITE_MEMORY_GIB` sets an optional model budget in GiB.
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_draft_rows() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_draft_rows");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let memory_gib = checkpoint_memory_gib(DRAFT_ROWS_MEMORY_GIB);
    let c_dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let experts = checkpoint_experts();
    let o = deepseek_options(DRAFT_ROWS_CTX, DRAFT_ROWS_DEPTH, 0, 0, experts.as_deref());
    let prompt =
        c"Write a short story about a lighthouse keeper who discovers a message in a bottle.";
    let mut tokens = [0 as c_int; DRAFT_ROWS_PROMPT_CAP];

    // SAFETY: Serialized by `CHECKPOINT_TEST_LOCK`; all handles remain valid through the check.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), deepseek_ops.media_token);
        let n = tokenizer_encode_with_added(
            tk,
            prompt.as_ptr(),
            tokens.as_mut_ptr(),
            DRAFT_ROWS_PROMPT_CAP as c_int,
        );
        assert!(
            load_deepseek(
                c_dir.as_ptr(),
                &raw const o,
                memory_gib,
                DEFAULT_RESERVE_GIB,
            ),
            "the model does not fit in {memory_gib} GiB of model memory"
        );

        let mut st = [deepseek_state_new(), deepseek_state_new()];
        let len = [n, n - DRAFT_ROWS_LEN_DELTA];
        let mut next = [0 as c_int; 2];
        let mut alone: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
        for s in 0..2 {
            deepseek_set_state_in_use(st[s]);
            next[s] = sample_greedy(deepseek_forward(tokens.as_ptr(), len[s], 0), VOCAB);
            deepseek_save_rewind_point();
            let counters = deepseek_ops.read_counters.unwrap();
            let mut before = ModelCounters::default();
            let mut after = ModelCounters::default();
            counters(&raw mut before);
            let _ = deepseek_forward(&raw const next[s], 1, len[s]);
            counters(&raw mut after);
            let selections = after.cache.decode_uses - before.cache.decode_uses;
            assert_eq!(selections, (LAYERS * TOPK) as u64);
            assert_eq!(
                after.decode.decode_uses - before.decode.decode_uses,
                selections,
                "decode counters must include the same selections as the live store"
            );
            let mut stage_copies = Vec::with_capacity(DRAFTS as usize);
            for d in 0..DRAFTS {
                let ring = (*draft_ptr(d)).ring;
                let slice = core::slice::from_raw_parts(ring.ptr, ring.size);
                stage_copies.push(slice.to_vec());
            }
            alone[s] = stage_copies;
            deepseek_restore_rewind_point();
        }

        let _ = deepseek_decode_rows(st.as_mut_ptr(), next.as_ptr(), len.as_ptr(), 2);
        let mut bad = 0usize;
        for (s, (&state_ptr, expected_stages)) in st.iter().zip(alone.iter()).enumerate() {
            for (d, expected) in expected_stages.iter().enumerate() {
                let ring_size = (*draft_ptr(d as c_int)).ring.size;
                let got = core::slice::from_raw_parts((*state_ptr).dring[d].ptr, ring_size);
                let differ = bytes_differ(got, expected);
                if differ != 0 {
                    eprintln!(
                        "FAIL: sequence {s}, stage {d}: {differ} of {ring_size} draft ring bytes differ"
                    );
                    bad += 1;
                }
            }
        }
        let status = if bad != 0 { "FAIL" } else { "PASS" };
        println!("draft rings after decoding together against alone: {status}");
        assert_eq!(bad, 0, "draft ring bytes differed after batched decoding");
    }
}

// =========================================================================
// 3. model_deepseek_dspark_state (ported from tests/model/dspark_state.c)
// =========================================================================

/// Checks that DSpark rings after verify and accept match single-token decoding for every keep count.
///
/// Environment variables:
/// - `EREMITE_CHECKPOINT`: required DeepSeek checkpoint directory (skips when unset).
/// - `EREMITE_EXPERTS`: optional GGUF experts override file path.
/// - `EREMITE_MEMORY_GIB` sets an optional model budget in GiB.
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_dspark_state() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_dspark_state");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let memory_gib = checkpoint_memory_gib(DSPARK_STATE_MEMORY_GIB);
    let c_dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let experts = checkpoint_experts();
    let prompt_text = format!(
        "{TOK_BOS}{TOK_USER}Write a short deterministic task scheduler. Preserve dependency order and cancel queued work when a required input fails.{TOK_ASSISTANT}</think>"
    );
    let c_prompt = to_c_string(&prompt_text, "dspark prompt");
    let mut tokens = vec![0 as c_int; DSPARK_STATE_CTX as usize];
    let o = deepseek_options(DSPARK_STATE_CTX, 1, 0, 0, experts.as_deref());

    // SAFETY: Serialized by `CHECKPOINT_TEST_LOCK`; all pointers stay valid across verify passes.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), deepseek_ops.media_token);
        let n =
            tokenizer_encode_prompt(tk, c_prompt.as_ptr(), tokens.as_mut_ptr(), DSPARK_STATE_CTX);
        assert!(
            load_deepseek(
                c_dir.as_ptr(),
                &raw const o,
                memory_gib,
                DEFAULT_RESERVE_GIB,
            ),
            "the model does not fit in {memory_gib} GiB of model memory"
        );

        let mut lg = deepseek_forward(tokens.as_ptr(), n, 0);
        let mut rows = [0 as c_int; (BLOCK + 1) as usize];
        rows[0] = sample_greedy(lg, VOCAB);
        // Each proposal width keeps the full attention window. Check every returned
        // logit and conditional confidence against the full-block reference.
        let mut reference = [0; BLOCK as usize];
        deepseek_propose_drafts(rows[0], n, reference.as_mut_ptr(), BLOCK);
        let score_start = super::types::DRAFT_IDS;
        let full_logits =
            { super::state::DLOG }.as_slice::<u32>()[..BLOCK as usize * VOCAB as usize].to_vec();
        let full_confidence = (!super::state::confidence_head.obj.is_null()).then(|| {
            { super::state::DTOK }.as_slice::<u32>()[score_start..score_start + BLOCK as usize]
                .to_vec()
        });
        for width in 1..BLOCK as usize {
            let mut proposals = [0; BLOCK as usize];
            deepseek_propose_drafts(rows[0], n, proposals.as_mut_ptr(), width as c_int);
            assert_eq!(&proposals[..width], &reference[..width]);
            let span = width * VOCAB as usize;
            assert!(
                { super::state::DLOG }.as_slice::<u32>()[..span] == full_logits[..span],
                "draft logits changed at width {width}"
            );
            if let Some(scores) = &full_confidence {
                assert_eq!(
                    &{ super::state::DTOK }.as_slice::<u32>()[score_start..score_start + width],
                    &scores[..width]
                );
            }
        }
        deepseek_save_rewind_point();

        let bytes = (*draft_ptr(0)).ring.size;
        let vals = bytes / BF16_BYTES;
        let drafts_u = DRAFTS as usize;
        let mut expected = vec![0u16; ((BLOCK + 1) as usize) * drafts_u * vals];
        for r in 0..=(BLOCK as usize) {
            lg = deepseek_forward(rows.as_ptr().add(r), 1, n + r as c_int);
            if r < BLOCK as usize {
                rows[r + 1] = sample_greedy(lg, VOCAB);
            }
            for d in 0..drafts_u {
                let src = core::slice::from_raw_parts(
                    (*draft_ptr(d as c_int)).ring.ptr.cast::<u16>(),
                    vals,
                );
                let start = (r * drafts_u + d) * vals;
                expected[start..start + vals].copy_from_slice(src);
            }
        }

        let mut failed = false;
        for kept in 1..=((BLOCK + 1) as usize) {
            deepseek_restore_rewind_point();
            let _ = deepseek_verify(rows.as_ptr(), BLOCK + 1, n);
            deepseek_accept(rows.as_ptr(), kept as c_int, n);
            let mut different = 0u64;
            for d in 0..drafts_u {
                let start = ((kept - 1) * drafts_u + d) * vals;
                let ref_slice = &expected[start..start + vals];
                let actual = core::slice::from_raw_parts(
                    (*draft_ptr(d as c_int)).ring.ptr.cast::<u16>(),
                    vals,
                );
                different += actual
                    .iter()
                    .zip(ref_slice.iter())
                    .filter(|&(a, b)| a != b)
                    .count() as u64;
            }
            let compared = drafts_u * vals;
            println!(
                "{{\"dspark_state_check\":{{\"accepted_rows\":{kept},\"compared_values\":{compared},\"different_values\":{different}}}}}"
            );
            flush_stdout();
            failed |= different != 0;
        }
        assert!(
            !failed,
            "DSpark draft ring values differed after verify/accept"
        );
    }
}

/// Compares the proposed prefix, sampler state and continuation against single-row decoding.
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_draft_preview() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_draft_preview");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let experts = checkpoint_experts();
    let mut options = deepseek_options(DRAFT_ROWS_CTX, BLOCK, 0, 0, experts.as_deref());
    options.family.deepseek.packed_state_rows = 1;

    // SAFETY: The lock keeps all three prompts on the same exclusively owned model.
    unsafe {
        assert!(load_deepseek(
            dir.as_ptr(),
            &raw const options,
            checkpoint_memory_gib(DRAFT_ROWS_MEMORY_GIB),
            env_f64("EREMITE_RESERVE_GIB", DEFAULT_RESERVE_GIB)
        ));
        // Two tokens contribute each packed key in the sparse layers.
        let pos = 2 * super::types::IDX_TOPK;
        let tokens: Vec<c_int> = (0..pos).collect();
        let prompt = deepseek_forward(tokens.as_ptr(), pos, 0);
        assert!(!prompt.is_null());
        let first = sample_greedy(prompt, VOCAB);
        deepseek_save_rewind_point();
        check_preview(&options, pos, first);

        // Check another prompt after resetting the packed state.
        deepseek_zero_state();
        let repeats: Vec<_> = (0..WINDOW).map(|i| i % BLOCK).collect();
        let prompt = deepseek_forward(repeats.as_ptr(), WINDOW, 0);
        assert!(!prompt.is_null());
        let first = sample_greedy(prompt, VOCAB);
        deepseek_save_rewind_point();
        check_preview(&options, WINDOW, first);

        // A repeated word in an unfinished reply should exercise accepted proposals.
        deepseek_zero_state();
        let tk = tokenizer_open(dir.as_ptr(), deepseek_ops.media_token);
        let repeat = format!(
            "{TOK_BOS}{TOK_USER}Repeat the word orange one hundred times separated by spaces.{TOK_ASSISTANT}</think>orange{}",
            " orange".repeat(24)
        );
        let repeat = to_c_string(&repeat, "repeated word");
        let mut prompt_ids = vec![0; DRAFT_ROWS_CTX as usize];
        let count =
            tokenizer_encode_prompt(tk, repeat.as_ptr(), prompt_ids.as_mut_ptr(), DRAFT_ROWS_CTX);
        crate::engine::tokenizer::tokenizer_close(tk);
        assert!(count > 0);
        let prompt = deepseek_forward(prompt_ids.as_ptr(), count, 0);
        assert!(!prompt.is_null());
        let first = sample_greedy(prompt, VOCAB);
        deepseek_save_rewind_point();
        let accepted = check_preview(&options, count, first);
        assert!(
            accepted > 0,
            "the repeated sequence must exercise an accepted draft"
        );
    }

    /// Checks the accepted rows, random state and one continuation after a preview.
    ///
    /// # Safety
    /// The caller owns the loaded model and has saved a rewind point at `pos`.
    unsafe fn check_preview(options: &Options, pos: c_int, first: c_int) -> c_int {
        use crate::engine::draft_choice::DraftChoice;

        let mut sampler = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            ..Sampler::default()
        };
        sampler.set_seed(CED_SEED);
        let mut plain = sampler;
        let mut rows = [0; BLOCK as usize + 1];
        rows[0] = first;
        // SAFETY: The checkpoint test owns this state and each output is
        // copied or consumed before the next call can replace its buffer.
        unsafe {
            deepseek_restore_rewind_point();
            let policy = deepseek_ops.draft_policy(options, &sampler);
            let proposal = deepseek_ops.draft_proposer();
            let q = proposal(
                active.cast(),
                first,
                pos,
                rows.as_mut_ptr().add(1),
                BLOCK,
                &raw mut sampler,
            );
            assert!(q.is_null());
            let width = policy.verification_prefix(BLOCK, &DraftChoice::new());
            assert!((0..=BLOCK).contains(&width));
            assert_eq!(sampler, plain);
            let verified = deepseek_verify(rows.as_ptr(), width + 1, pos);
            assert!(!verified.is_null());
            let mut accepted = 0;
            let next = sample_verify_drafts(
                verified,
                VOCAB,
                rows.as_ptr().add(1),
                width,
                None,
                &raw mut sampler,
                &raw mut accepted,
            );
            let keep = accepted + 1;
            let bits = core::slice::from_raw_parts(verified.cast::<u32>(), (keep * VOCAB) as usize)
                .to_vec();
            deepseek_accept(rows.as_ptr(), keep, pos);
            let follow = deepseek_forward(&raw const next, 1, pos + keep);
            assert!(!follow.is_null());
            let after = core::slice::from_raw_parts(follow.cast::<u32>(), VOCAB as usize).to_vec();
            deepseek_restore_rewind_point();
            let mut token = first;
            for r in 0..keep {
                let out = deepseek_forward(&raw const token, 1, pos + r);
                assert!(!out.is_null());
                let offset = (r * VOCAB) as usize;
                assert!(
                    core::slice::from_raw_parts(out.cast::<u32>(), VOCAB as usize)
                        == &bits[offset..offset + VOCAB as usize],
                    "preview changed logits at row {r}"
                );
                token = sample_token(out, VOCAB, &raw mut plain);
            }
            assert_eq!(token, next);
            assert_eq!(plain, sampler);
            let follow = deepseek_forward(&raw const token, 1, pos + keep);
            assert!(!follow.is_null());
            assert!(
                core::slice::from_raw_parts(follow.cast::<u32>(), VOCAB as usize) == &after[..],
                "preview changed the continuation"
            );
            eprintln!(
                "DSpark preview offered {width}, accepted {accepted}, exact target and continuation logits"
            );
            accepted
        }
    }
}

/// Checks packed attention at the 512-key boundary and after rejecting a draft.
/// The wide reference reads from the original KV pages. Smaller blocks can
/// reuse the draft-logit buffer until the next proposal.
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_packed_verification() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_packed_verification");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let experts = checkpoint_experts();
    let mut options = deepseek_options(DRAFT_ROWS_CTX, BLOCK, 0, 0, experts.as_deref());
    options.family.deepseek.packed_state_rows = 1;
    // At 2:1 compression the first two target rows see 512 and 513 keys.
    let pos = 2 * super::types::IDX_TOPK;
    let tokens: Vec<c_int> = (0..pos).collect();
    let mut block = [0; BLOCK as usize + 1];
    let mut reference = Vec::new();
    let mut draft_reference = Vec::new();
    // SAFETY: The test owns the loaded model. Each result is copied or
    // compared before the next call can overwrite its buffer.
    unsafe {
        assert!(load_deepseek(
            dir.as_ptr(),
            &raw const options,
            checkpoint_memory_gib(DRAFT_ROWS_MEMORY_GIB),
            env_f64("EREMITE_RESERVE_GIB", DEFAULT_RESERVE_GIB)
        ));
        let prompt = deepseek_forward(tokens.as_ptr(), pos, 0);
        assert!(!prompt.is_null());
        block[0] = sample_greedy(prompt, VOCAB);
        deepseek_propose_drafts(block[0], pos, block[1..].as_mut_ptr(), BLOCK);
        deepseek_save_rewind_point();

        for width in [block.len(), 1, 2, 4] {
            deepseek_restore_rewind_point();
            let verified = deepseek_verify(block.as_ptr(), width as c_int, pos);
            assert!(!verified.is_null(), "verification refused {width} rows");
            let target =
                core::slice::from_raw_parts(verified.cast::<u32>(), width * VOCAB as usize);
            if reference.is_empty() {
                reference.extend_from_slice(target);
            } else {
                assert!(
                    target == &reference[..target.len()],
                    "target logits changed at width {width}"
                );
            }
            let next = sample_greedy(verified, VOCAB);
            deepseek_accept(block.as_ptr(), 1, pos);
            let mut drafts = [0; BLOCK as usize];
            deepseek_propose_drafts(next, pos + 1, drafts.as_mut_ptr(), BLOCK);
            let output = super::state::DLOG;
            let scores = &output.as_slice::<u32>()[..(BLOCK * VOCAB) as usize];
            if draft_reference.is_empty() {
                draft_reference.extend_from_slice(scores);
            } else {
                assert!(
                    scores == &draft_reference[..],
                    "next draft logits changed at width {width}"
                );
            }
        }
    }
}

// =========================================================================
// 4. model_deepseek_passes (ported from tests/model/passes.c)
// =========================================================================

/// Entry-point function signature executed on a cooperative pass stack.
type PassBodyFn = unsafe extern "C" fn(*mut c_void);

/// Shared configuration accessed by cooperative pass jobs during execution.
struct PassesConfig {
    /// Model operations table resolved for the loaded checkpoint.
    ops: *const ModelOps,
    /// Wake event waited on when all active passes are blocked.
    wake: *mut ThreadsEvent,
    /// Model vocabulary size in tokens.
    vocab: usize,
    /// Number of batched rows executed inside each job.
    rows_each: usize,
    /// Draft tokens proposed per step (`0` disables drafting).
    drafts_wanted: c_int,
    /// Whether to overwrite shared work buffers with sentinel bytes between turns.
    use_garbage: bool,
    /// Whether to release bound pass state between calls.
    release_between: bool,
}

/// Sequences, digests, wait state, and wall-clock timings for one cooperative pass job.
struct PassJob {
    /// Pointer to the immutable configuration shared across jobs.
    cfg: *const PassesConfig,
    /// Base token pointer for the job's sequences.
    tokens: *const c_int,
    /// Prompt length of the job's first sequence.
    n: c_int,
    /// Number of tokens decoded after prefill.
    decode: c_int,
    /// Per-row opaque model state handles.
    state: [*mut ModelState; PASSES_MAX_ROWS],
    /// Rolling 64-bit FNV-1a digest over all produced logit rows.
    digest: u64,
    /// Rolling 64-bit FNV-1a digest over proposed draft tokens.
    proposals: u64,
    /// Count of cooperative resumes executed for this job.
    resumes: c_int,
    /// Final greedy token emitted for sequence 0.
    last: c_int,
    /// Total draft tokens accepted across decode steps.
    accepted: c_int,
    /// Current token position for each sequence row.
    pos: [c_int; PASSES_MAX_ROWS],
    /// Next token ID feeding each sequence row.
    token: [c_int; PASSES_MAX_ROWS],
    /// Cooperative layer-boundary yield descriptor.
    layer_wait: PassWait,
    /// Toggle counting whether the current layer wait has already yielded once.
    looked: c_int,
    /// First wall-clock timestamp when this job began executing.
    started: Option<f64>,
    /// Total elapsed wall-clock seconds from start to finish.
    elapsed: f64,
}

impl PassJob {
    /// Creates an initialized job record for `tokens` with prompt length `n` and `decode` steps.
    fn new(cfg: *const PassesConfig, tokens: *const c_int, n: c_int, decode: c_int) -> Self {
        Self {
            cfg,
            tokens,
            n,
            decode,
            state: [ptr::null_mut(); PASSES_MAX_ROWS],
            digest: 0,
            proposals: 0,
            resumes: 0,
            last: 0,
            accepted: 0,
            pos: [0; PASSES_MAX_ROWS],
            token: [0; PASSES_MAX_ROWS],
            layer_wait: PassWait::default(),
            looked: 0,
            started: None,
            elapsed: 0.0,
        }
    }
}

/// Returns whether workspace buffer pointer `b` is one of the per-pass buffers.
fn is_pass_work_buf(b: *const Buf) -> bool {
    let per_pass: [*const Buf; PASS_WORK_BUF_COUNT] = [
        &raw const H1,
        &raw const XQ,
        &raw const SHO,
        &raw const super::state::MH,
        &raw const RT,
        &raw const GL,
        &raw const GP,
        &raw const PR,
        &raw const EROW,
        &raw const TILES,
        &raw const PTOK,
        &raw const PW,
        &raw const TP,
    ];
    per_pass.iter().any(|&p| ptr::eq(p, b))
}

/// Advances a 64-bit FNV-1a hash over `data`.
fn fnv1a(mut h: u64, data: &[u8]) -> u64 {
    for &byte in data {
        h = (h ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
    }
    h
}

/// Returns the index of the largest logit in `row`, keeping the lowest index on ties.
fn best_token(row: &[f32]) -> c_int {
    let mut best = 0usize;
    for (i, &val) in row.iter().enumerate().skip(1) {
        if val > row[best] {
            best = i;
        }
    }
    best as c_int
}

/// Releases bound pass resources between calls when configured.
unsafe fn between_calls(cfg: *const PassesConfig) {
    // SAFETY: `cfg` and `(*cfg).ops` live for the entire test run.
    unsafe {
        if (*cfg).release_between
            && let Some(release) = (*(*cfg).ops).pass_release
        {
            release();
        }
    }
}

/// Wait predicate yielding on the first poll and reporting ready on the second poll.
unsafe extern "C" fn is_second_look(context: *mut c_void) -> c_int {
    // SAFETY: `context` points to `PassJob::looked` while the pass runs.
    unsafe {
        let looked = context.cast::<c_int>();
        *looked = c_int::from(*looked == 0);
        c_int::from(*looked == 0)
    }
}

/// Prefills all configured rows of job `j` and hashes their returned logits.
unsafe fn job_prefill(j: *mut PassJob) {
    // SAFETY: `j` and its states remain live across cooperative yields on this pass.
    unsafe {
        let cfg = (*j).cfg;
        let ops = (*cfg).ops;
        let prefill_fn = (*ops).prefill.expect("model family missing prefill");
        let vocab = (*cfg).vocab;
        let rows_each = (*cfg).rows_each;
        (*j).digest = FNV_OFFSET_BASIS;
        (*j).looked = 0;
        (*j).layer_wait = PassWait {
            ready: Some(is_second_look),
            block: None,
            context: (&raw mut (*j).looked).cast::<c_void>(),
            kind: PASS_WAIT_OTHER,
            notify: None,
        };
        for r in 0..rows_each {
            (*j).pos[r] = (*j).n - (r as c_int) * PASSES_ROW_LEN_STEP;
            let row_tokens = (*j).tokens.add(r * PASSES_ROW_STRIDE);
            let lg = prefill_fn(
                (*j).state[r],
                row_tokens,
                (*j).pos[r],
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw const (*j).layer_wait,
            );
            assert!(!lg.is_null(), "the prefill did not fit in memory");
            between_calls(cfg);
            let bytes = core::slice::from_raw_parts(lg.cast::<u8>(), vocab * F32_BYTES);
            (*j).digest = fnv1a((*j).digest, bytes);
            let slice = core::slice::from_raw_parts(lg, vocab);
            (*j).token[r] = best_token(slice);
        }
    }
}

/// Decodes greedily (with or without drafts) for `(*j).decode` tokens and hashes outputs.
unsafe fn job_decode(j: *mut PassJob) {
    // SAFETY: `j` and its states remain live across cooperative yields on this pass.
    unsafe {
        let cfg = (*j).cfg;
        let ops = (*cfg).ops;
        let vocab = (*cfg).vocab;
        let rows_each = (*cfg).rows_each;
        let drafts_wanted = (*cfg).drafts_wanted;
        let mut greedy = Sampler {
            temperature: 0.0,
            top_p: 1.0,
            seed: [0; 3],
            top_k: 0,
            ..Sampler::default()
        };
        let mut done: c_int = 0;
        while done < (*j).decode {
            if drafts_wanted != 0 {
                let propose_fn = (*ops).draft_proposer();
                let verify_fn = (*ops).verify.expect("model family missing verify");
                let accept_fn = (*ops).accept.expect("model family missing accept");
                let mut rows = [0 as c_int; (PASSES_MAX_DRAFTS + 1) as usize];
                rows[0] = (*j).token[0];
                let mut kept: c_int = 0;
                let _ = propose_fn(
                    (*j).state[0],
                    (*j).token[0],
                    (*j).pos[0],
                    rows.as_mut_ptr().add(1),
                    drafts_wanted,
                    &raw mut greedy,
                );
                let prop_bytes = core::slice::from_raw_parts(
                    rows.as_ptr().add(1).cast::<u8>(),
                    (drafts_wanted as usize) * size_of::<c_int>(),
                );
                (*j).proposals = fnv1a((*j).proposals, prop_bytes);
                let lg = verify_fn((*j).state[0], rows.as_ptr(), drafts_wanted + 1, (*j).pos[0]);
                assert!(!lg.is_null(), "verification did not fit in memory");
                let next = sample_verify_sampled_drafts(
                    lg,
                    vocab as c_int,
                    rows.as_ptr().add(1),
                    drafts_wanted,
                    ptr::null(),
                    (*ops).is_stop_token,
                    &raw mut greedy,
                    &raw mut kept,
                );
                accept_fn((*j).state[0], rows.as_ptr(), kept + 1, (*j).pos[0]);
                between_calls(cfg);
                let lg_bytes = core::slice::from_raw_parts(
                    lg.cast::<u8>(),
                    ((kept + 1) as usize) * vocab * F32_BYTES,
                );
                (*j).digest = fnv1a((*j).digest, lg_bytes);
                (*j).accepted += kept;
                done += kept + 1;
                (*j).pos[0] += kept + 1;
                (*j).token[0] = next;
            } else {
                let decode_fn = (*ops)
                    .decode_rows
                    .expect("model family missing decode_rows");
                let lg = decode_fn(
                    (*j).state.as_ptr(),
                    (*j).token.as_ptr(),
                    (*j).pos.as_ptr(),
                    rows_each as c_int,
                );
                assert!(!lg.is_null(), "a decoded token did not fit in memory");
                between_calls(cfg);
                let lg_bytes =
                    core::slice::from_raw_parts(lg.cast::<u8>(), rows_each * vocab * F32_BYTES);
                (*j).digest = fnv1a((*j).digest, lg_bytes);
                for r in 0..rows_each {
                    (*j).pos[r] += 1;
                    let row = core::slice::from_raw_parts(lg.add(r * vocab), vocab);
                    (*j).token[r] = best_token(row);
                }
                done += 1;
            }
        }
        (*j).last = (*j).token[0];
    }
}

/// Cooperative pass entry point running both prefill and decode for a job.
unsafe extern "C" fn job_body(argument: *mut c_void) {
    let job = argument.cast::<PassJob>();
    // SAFETY: `job` points to a live `PassJob` for the duration of the pass.
    unsafe {
        let ops = (*(*job).cfg).ops;
        ((*ops).pass_begin.expect("missing pass_begin"))();
        job_prefill(job);
        job_decode(job);
        ((*ops).pass_end.expect("missing pass_end"))();
    }
}

/// Cooperative pass entry point running only prefill for a job.
unsafe extern "C" fn prefill_body(argument: *mut c_void) {
    let job = argument.cast::<PassJob>();
    // SAFETY: `job` points to a live `PassJob` for the duration of the pass.
    unsafe {
        let ops = (*(*job).cfg).ops;
        ((*ops).pass_begin.expect("missing pass_begin"))();
        job_prefill(job);
        ((*ops).pass_end.expect("missing pass_end"))();
    }
}

/// Cooperative pass entry point running only decode for a job.
unsafe extern "C" fn decode_body(argument: *mut c_void) {
    let job = argument.cast::<PassJob>();
    // SAFETY: `job` points to a live `PassJob` for the duration of the pass.
    unsafe {
        let ops = (*(*job).cfg).ops;
        ((*ops).pass_begin.expect("missing pass_begin"))();
        job_decode(job);
        ((*ops).pass_end.expect("missing pass_end"))();
    }
}

/// Syncs queued GPU work and fills DeepSeek's shared work buffers with sentinel bytes.
unsafe fn fill_shared_work_garbage(garbage_filled: &mut u64) {
    // SAFETY: GPU is idle after `gpu_sync`, and per-pass buffers are skipped.
    unsafe {
        gpu_sync(gpu);
        for b in work_buffer_ptrs() {
            if is_pass_work_buf(b.cast_const()) || (*b).obj.is_null() {
                continue;
            }
            let n = (*b).size.min(PASSES_GARBAGE_LIMIT);
            ptr::write_bytes((*b).ptr, PASSES_GARBAGE_BYTE, n);
            *garbage_filled += n as u64;
        }
    }
}

/// Interleaves `jobs` across their cooperative passes until every pass finishes.
unsafe fn interleave_passes(
    jobs: &[*mut PassJob],
    bodies: &[PassBodyFn],
    cfg: &PassesConfig,
    garbage_filled: &mut u64,
) {
    let count = jobs.len();
    assert_eq!(count, bodies.len());
    assert!(count <= PASSES_MAX_CONCURRENT);
    // SAFETY: All jobs stay pinned at their caller addresses until every pass is freed.
    unsafe {
        let ops = cfg.ops;
        let pass_new_fn = (*ops).pass_new.expect("model family missing pass_new");
        let mut passes = [ptr::null_mut::<Pass>(); PASSES_MAX_CONCURRENT];
        for (slot, (&body, &job)) in passes[..count]
            .iter_mut()
            .zip(bodies.iter().zip(jobs.iter()))
        {
            *slot = pass_new_fn(body, job.cast::<c_void>());
        }
        if let Some(set_other) = (*ops).set_other_passes {
            set_other((count as c_int) - 1);
        }
        let phase_start = monotonic_seconds();
        for &job in jobs {
            if (*job).started.is_none() {
                (*job).started = Some(phase_start);
            }
        }
        if count == 1 {
            while pass_resume(passes[0]) == 0 {
                (*jobs[0]).resumes += 1;
                pass_block(passes[0]);
            }
            (*jobs[0]).resumes += 1;
            let done_t = monotonic_seconds();
            (*jobs[0]).elapsed = done_t - (*jobs[0]).started.unwrap_or(phase_start);
        } else {
            let mut ended = [false; PASSES_MAX_CONCURRENT];
            let mut alive = count;
            let fill_ds_garbage = cfg.use_garbage && ptr::eq(ops, &raw const deepseek_ops);
            while alive > 0 {
                let mut ran = false;
                for ((&job, &pass), is_ended) in jobs
                    .iter()
                    .zip(passes[..count].iter())
                    .zip(ended[..count].iter_mut())
                {
                    if *is_ended || pass_ready(pass) == 0 {
                        continue;
                    }
                    if fill_ds_garbage {
                        fill_shared_work_garbage(garbage_filled);
                    }
                    (*job).resumes += 1;
                    let finished = pass_resume(pass) != 0;
                    *is_ended = finished;
                    if finished {
                        let done_t = monotonic_seconds();
                        (*job).elapsed = done_t - (*job).started.unwrap_or(phase_start);
                        alive -= 1;
                    }
                    ran = true;
                }
                if ran || alive == 0 {
                    continue;
                }
                let mut waiting = [ptr::null_mut::<Pass>(); PASSES_MAX_CONCURRENT];
                let mut n_wait = 0usize;
                for (&pass, &is_ended) in passes[..count].iter().zip(ended[..count].iter()) {
                    if !is_ended {
                        waiting[n_wait] = pass;
                        n_wait += 1;
                    }
                }
                assert!(
                    pass_wait_for_any(waiting.as_ptr(), n_wait as c_int, cfg.wake) != 0,
                    "the passes wait for each other"
                );
            }
        }
        for pass in &passes[..count] {
            pass_free(*pass);
        }
    }
}

/// Allocates fresh sequence states and resets counters on every job in `jobs`.
unsafe fn alloc_job_states(jobs: &mut [PassJob], cfg: &PassesConfig) {
    // SAFETY: `cfg.ops` refers to the loaded model family's operations table.
    unsafe {
        let state_new_fn = (*cfg.ops)
            .state_new
            .expect("model family missing state_new");
        for job in jobs {
            for slot in &mut job.state[..cfg.rows_each] {
                *slot = state_new_fn();
            }
            job.resumes = 0;
            job.accepted = 0;
            job.proposals = 0;
            job.started = None;
            job.elapsed = 0.0;
        }
    }
}

/// Frees every sequence state previously allocated for `jobs`.
unsafe fn free_job_states(jobs: &mut [PassJob], cfg: &PassesConfig) {
    // SAFETY: `cfg.ops` refers to the loaded model family's operations table.
    unsafe {
        let state_free_fn = (*cfg.ops)
            .state_free
            .expect("model family missing state_free");
        for job in jobs {
            for slot in &mut job.state[..cfg.rows_each] {
                state_free_fn(*slot);
                *slot = ptr::null_mut();
            }
        }
    }
}

/// Runs one or two jobs together from start to finish in a single interleaved phase.
unsafe fn run_jobs(jobs: &mut [PassJob], cfg: &PassesConfig, garbage_filled: &mut u64) {
    // SAFETY: Uses disjoint raw pointers derived from `jobs.as_mut_ptr()`.
    unsafe {
        alloc_job_states(jobs, cfg);
        let base = jobs.as_mut_ptr();
        if jobs.len() == 1 {
            interleave_passes(&[base], &[job_body], cfg, garbage_filled);
        } else {
            interleave_passes(
                &[base, base.add(1)],
                &[job_body, job_body],
                cfg,
                garbage_filled,
            );
        }
        free_job_states(jobs, cfg);
    }
}

/// Runs two jobs across three server-like phases: prefill 0, prefill 1 beside decode 0, decode 1.
unsafe fn run_jobs_phased(jobs: &mut [PassJob; 2], cfg: &PassesConfig, garbage_filled: &mut u64) {
    // SAFETY: Uses disjoint raw pointers derived from `jobs.as_mut_ptr()`.
    unsafe {
        alloc_job_states(jobs, cfg);
        let base = jobs.as_mut_ptr();
        let first = base;
        let second = base.add(1);
        interleave_passes(&[first], &[prefill_body], cfg, garbage_filled);
        interleave_passes(
            &[second, first],
            &[prefill_body, decode_body],
            cfg,
            garbage_filled,
        );
        interleave_passes(&[second], &[decode_body], cfg, garbage_filled);
        free_job_states(jobs, cfg);
    }
}

/// Checks that interleaved cooperative passes match solo passes byte for byte across logits and drafts.
///
/// Environment variables:
/// - `EREMITE_CHECKPOINT`: required checkpoint directory (skips when unset).
/// - `EREMITE_TEXT_FILE`: required input text file path (skips when unset).
/// - `EREMITE_EXPERTS`: optional GGUF experts override file path.
/// - `EREMITE_MEMORY_GIB`: optional model memory budget in GiB (default `40`).
/// - `EREMITE_PASSES_TOKENS`: optional prompt length per pass in tokens (default `600`).
/// - `EREMITE_PASSES_DECODE`: optional decode step count per pass (default `16`).
/// - `EREMITE_PASSES_ROWS`: optional batched rows per pass in `1..=8` (default `1`).
/// - `EREMITE_PASSES_DRAFT`: optional draft proposals per pass in `0..=15` (default `0`).
/// - `EREMITE_PASSES_NO_GARBAGE`: optional boolean disabling sentinel writes into shared buffers.
/// - `EREMITE_PASSES_RELEASE`: optional boolean releasing bound pass state between model calls.
/// - `EREMITE_PASSES_PHASES`: optional boolean splitting prefill and decode into server-like phases.
/// - `EREMITE_VERBOSE`: optional boolean enabling model progress logs.
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_passes() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!(
            "skip: set EREMITE_CHECKPOINT and EREMITE_TEXT_FILE to run model_deepseek_passes"
        );
        return;
    };
    let Some(text_path) = env_nonempty("EREMITE_TEXT_FILE") else {
        eprintln!("skip: set EREMITE_TEXT_FILE to run model_deepseek_passes");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let memory_gib = env_f64("EREMITE_MEMORY_GIB", PASSES_DEFAULT_MEMORY_GIB);
    let tokens_each = env_i32("EREMITE_PASSES_TOKENS", PASSES_DEFAULT_TOKENS);
    let decode = env_i32("EREMITE_PASSES_DECODE", PASSES_DEFAULT_DECODE);
    let drafts_wanted = env_i32("EREMITE_PASSES_DRAFT", 0);
    let rows_each = env_i32("EREMITE_PASSES_ROWS", 1);
    let use_garbage = !env_flag("EREMITE_PASSES_NO_GARBAGE");
    let release_between = env_flag("EREMITE_PASSES_RELEASE");
    let phases = env_flag("EREMITE_PASSES_PHASES");
    let verbose = env_flag("EREMITE_VERBOSE");

    assert!(
        (0..=PASSES_MAX_DRAFTS).contains(&drafts_wanted),
        "EREMITE_PASSES_DRAFT takes at most {PASSES_MAX_DRAFTS}"
    );
    assert!(
        (1..=(PASSES_MAX_ROWS as c_int)).contains(&rows_each)
            && !(drafts_wanted != 0 && rows_each > 1),
        "EREMITE_PASSES_ROWS takes 1 to {PASSES_MAX_ROWS}, and 1 with drafts"
    );

    let c_dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let c_text = read_text_file_cstr(&text_path);
    let experts = checkpoint_experts();
    let mut o = deepseek_options(PASSES_CTX, drafts_wanted, 0, 0, experts.as_deref());
    if verbose {
        o.quiet = 0;
    }

    // SAFETY: Serialized by `CHECKPOINT_TEST_LOCK`; `c_dir`, `tokens`, and `cfg` outlive all passes.
    unsafe {
        let wake = threads_event_new();
        let ops = model_find_family(c_dir.as_ptr());
        let tk = tokenizer_open(c_dir.as_ptr(), (*ops).media_token);
        let max_tokens = c_text.as_bytes().len() + 2;
        let mut tokens = vec![0 as c_int; max_tokens];
        let count = tokenizer_encode_with_added(
            tk,
            c_text.as_ptr(),
            tokens.as_mut_ptr(),
            max_tokens as c_int,
        );
        let needed = 2 * tokens_each + rows_each * (PASSES_ROW_STRIDE as c_int);
        assert!(
            count >= needed,
            "the text has {count} tokens; {needed} are needed"
        );

        let memory = memory_new();
        expert_store_set_memory(
            memory,
            MemorySettings {
                model_gib: memory_gib,
                reserve_gib: DEFAULT_RESERVE_GIB,
                ..MemorySettings::default()
            },
        );
        let model_gpu = open_gpu(memory);
        let opened = model_open(memory, model_gpu, c_dir.as_ptr(), &raw const o);
        assert!(!opened.is_null(), "the model did not load");
        let vocab = ((*ops).vocab_size.expect("model family missing vocab_size"))() as usize;

        let cfg = PassesConfig {
            ops,
            wake,
            vocab,
            rows_each: rows_each as usize,
            drafts_wanted,
            use_garbage,
            release_between,
        };
        let cfg_ptr = ptr::from_ref(&cfg);
        let mut alone = [
            PassJob::new(cfg_ptr, tokens.as_ptr(), tokens_each, decode),
            PassJob::new(
                cfg_ptr,
                tokens.as_ptr().add(tokens_each as usize),
                tokens_each - tokens_each / 3,
                decode,
            ),
        ];
        let mut together = [
            PassJob::new(cfg_ptr, tokens.as_ptr(), tokens_each, decode),
            PassJob::new(
                cfg_ptr,
                tokens.as_ptr().add(tokens_each as usize),
                tokens_each - tokens_each / 3,
                decode,
            ),
        ];
        let mut garbage_filled = 0u64;

        // Warm up with pass 1 so every timed run starts with a warm GPU and cached experts.
        run_jobs(&mut alone[1..2], &cfg, &mut garbage_filled);

        let t0 = monotonic_seconds();
        let busy0 = gpu_times(model_gpu).busy_seconds;
        run_jobs(&mut alone[0..1], &cfg, &mut garbage_filled);
        let a = monotonic_seconds() - t0;
        let a_busy = gpu_times(model_gpu).busy_seconds - busy0;

        let t1 = monotonic_seconds();
        let busy1 = gpu_times(model_gpu).busy_seconds;
        run_jobs(&mut alone[1..2], &cfg, &mut garbage_filled);
        let b = monotonic_seconds() - t1;
        let b_busy = gpu_times(model_gpu).busy_seconds - busy1;

        let t2 = monotonic_seconds();
        let busy2 = gpu_times(model_gpu).busy_seconds;
        let read_counters = (*ops)
            .read_counters
            .expect("model family missing read_counters");
        let mut before = ModelCounters::default();
        let mut after = ModelCounters::default();
        read_counters(&raw mut before);
        if phases {
            run_jobs_phased(&mut together, &cfg, &mut garbage_filled);
        } else {
            run_jobs(&mut together, &cfg, &mut garbage_filled);
        }
        read_counters(&raw mut after);
        let both = monotonic_seconds() - t2;
        let both_busy = gpu_times(model_gpu).busy_seconds - busy2;

        // Suspended calls share one store. Each selection belongs to one computed row.
        let selections =
            |s: ExpertStoreCounts| s.row_own + s.row_ahead + s.row_late + s.row_sub + s.row_ssd;
        let computed = after.decode_rows - before.decode_rows;
        let actual = selections(after.cache) - selections(before.cache);
        let reported = selections(after.decode) - selections(before.decode);
        let read = after.cache.bytes - before.cache.bytes;
        let decode_read = after.decode.bytes - before.decode.bytes;
        let prefill_read = after.prefill.bytes - before.prefill.bytes;
        println!(
            "interleaved {computed} rows, {reported} of {actual} selections, {decode_read} decode and {prefill_read} prefill bytes of {read} total"
        );
        assert_eq!(actual, computed * (LAYERS * TOPK) as u64);
        assert_eq!(
            reported, actual,
            "interleaved calls counted a selection more than once"
        );
        assert!(
            decode_read + prefill_read <= read,
            "phase totals exceeded completed reads"
        );
        assert_eq!(selections(after.prefill), selections(before.prefill));

        let mut worst_slowdown = 0.0f64;
        let mut worst_pass = 0usize;
        for (i, (solo, pair)) in alone.iter().zip(together.iter()).enumerate() {
            let ratio = if solo.elapsed > 0.0 {
                pair.elapsed / solo.elapsed
            } else {
                0.0
            };
            if i == 0 || ratio > worst_slowdown {
                worst_slowdown = ratio;
                worst_pass = i;
            }
        }
        println!(
            "alone: {a:.2} s and {b:.2} s (GPU busy {a_busy:.2} and {b_busy:.2} s), one after the other {:.2} s; interleaved {both:.2} s (GPU busy {both_busy:.2} s)",
            a + b
        );
        println!(
            "worst request slowdown: {worst_slowdown:.2}x (pass {worst_pass}: {:.2} s alone, {:.2} s together)",
            alone[worst_pass].elapsed, together[worst_pass].elapsed
        );
        println!(
            "while interleaved: {} experts evicted",
            after.cache.evictions - before.cache.evictions
        );

        let mut failures = 0usize;
        for (i, (solo, pair)) in alone.iter().zip(together.iter()).enumerate() {
            let ratio = if solo.elapsed > 0.0 {
                pair.elapsed / solo.elapsed
            } else {
                0.0
            };
            let mut summary = format!(
                "pass {i}: {} prompt tokens, {decode} decoded; {:.2} s alone, {:.2} s together ({ratio:.2}x)",
                solo.n, solo.elapsed, pair.elapsed
            );
            if drafts_wanted != 0 {
                let _ = write!(
                    summary,
                    " ({} drafts accepted alone, {} together; proposals {:016x} and {:016x})",
                    solo.accepted, pair.accepted, solo.proposals, pair.proposals
                );
            }
            let _ = write!(
                summary,
                "; alone {:016x} in {} resumes, together {:016x} in {} resumes; last token {}",
                solo.digest, solo.resumes, pair.digest, pair.resumes, solo.last
            );
            println!("{summary}");
            if solo.digest != pair.digest
                || solo.last != pair.last
                || solo.proposals != pair.proposals
            {
                println!("FAIL: pass {i}'s logits differ when interleaved");
                failures += 1;
            }
        }
        if use_garbage && ptr::eq(ops, &raw const deepseek_ops) {
            println!(
                "garbage written between passes: {:.1} GiB",
                (garbage_filled as f64) / BYTES_PER_GIB
            );
        }
        let verdict = if failures != 0 {
            "interleaved passes: FAILED"
        } else {
            "interleaved passes: every logit equal to the pass alone"
        };
        println!("{verdict}");
        assert_eq!(
            failures, 0,
            "interleaved pass outputs differed from solo runs"
        );
    }
}

// =========================================================================
// 5. model_deepseek_prefill_prune (ported from tests/model/prefill_prune_model.c)
// =========================================================================

/// Reads rendered prompt text under 512 KiB from `path`, or standard input when `path` is `"-"`.
fn read_prune_rendered_input(path: &str) -> CString {
    let mut buf = Vec::new();
    let max_read = (PRUNE_INPUT_LIMIT + 1) as u64;
    if path == "-" {
        io::stdin()
            .take(max_read)
            .read_to_end(&mut buf)
            .expect("invalid rendered input");
    } else {
        let file = fs::File::open(path).expect("invalid rendered input");
        file.take(max_read)
            .read_to_end(&mut buf)
            .expect("invalid rendered input");
    }
    assert!(
        !buf.is_empty() && buf.len() < PRUNE_INPUT_LIMIT,
        "invalid rendered input"
    );
    CString::new(buf).expect("invalid rendered input")
}

/// Checks that dependency-pruned prefill matches full prefill byte for byte across logits, state,
/// prefix snapshot, global KV rows, drafts, continuation, and optional resumed prefill.
///
/// Environment variables:
/// - `EREMITE_CHECKPOINT`: required DeepSeek checkpoint directory (skips when unset).
/// - `EREMITE_EXPERTS`: optional GGUF experts override file path.
/// - `EREMITE_PRUNE_INPUT`: optional rendered prompt path, or `"-"` for standard input.
/// - `EREMITE_MEMORY_GIB`: optional model memory budget in GiB (default `26`).
/// - `EREMITE_PRUNE_LONG`: optional boolean selecting the 16,521-token repeating prompt.
/// - `EREMITE_PRUNE_TOKENS`: optional prompt token count override.
/// - `EREMITE_PRUNE_CHUNK32`: optional boolean running the pruned prefill with 32,768-token chunks.
/// - `EREMITE_PRUNE_PREFIX`: optional prefix snapshot position override (default `1024`).
/// - `EREMITE_PRUNE_WIDE`: optional boolean setting context lookup width to `15`.
/// - `EREMITE_PRUNE_RESUME`: optional boolean verifying resumed prefill from each captured prefix.
/// - `EREMITE_PRUNE_NO_DRAFT`: optional boolean disabling DSpark drafts.
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_prefill_prune() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_prefill_prune");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let rendered_path = env_nonempty("EREMITE_PRUNE_INPUT");
    let memory_gib = checkpoint_memory_gib(PRUNE_MEMORY_GIB);
    let longer = env_flag("EREMITE_PRUNE_LONG");
    let count = env_i32("EREMITE_PRUNE_TOKENS", 0);
    let chunk32 = env_flag("EREMITE_PRUNE_CHUNK32");
    let prefix_env = env_nonempty("EREMITE_PRUNE_PREFIX");
    let prefix_set = prefix_env.is_some();
    let mut prefix = prefix_env.map_or(PRUNE_DEFAULT_PREFIX, |raw| {
        raw.parse::<c_int>()
            .unwrap_or_else(|err| panic!("invalid EREMITE_PRUNE_PREFIX={raw}: {err}"))
    });
    let wide = env_flag("EREMITE_PRUNE_WIDE");
    let resume = env_flag("EREMITE_PRUNE_RESUME");
    let no_draft = env_flag("EREMITE_PRUNE_NO_DRAFT");
    let experts = checkpoint_experts();

    let draft_depth = if no_draft { 0 } else { PRUNE_DEFAULT_DRAFT };
    let lookup_depth = if wide { PRUNE_WIDE_LOOKUP } else { 0 };
    let o = deepseek_options(PRUNE_CTX, draft_depth, lookup_depth, 0, experts.as_deref());

    let mut n = if count != 0 {
        count
    } else if longer {
        PRUNE_LONG_TOKENS
    } else {
        PRUNE_DEFAULT_TOKENS
    };
    assert!(
        n >= 2 && n + (PRUNE_STEPS as c_int) <= o.ctx,
        "invalid sample token count"
    );

    let c_dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let mut tokens = vec![0 as c_int; o.ctx as usize];
    let has_rendered = rendered_path.is_some();

    // SAFETY: Serialized by `CHECKPOINT_TEST_LOCK`; all snapshots and states stay live in scope.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), deepseek_ops.media_token);
        if let Some(ref path) = rendered_path {
            let c_text = read_prune_rendered_input(path);
            n = tokenizer_encode_prompt(tk, c_text.as_ptr(), tokens.as_mut_ptr(), o.ctx);
            if !prefix_set {
                let user_cstr = to_c_string(TOK_USER, "user token");
                let user = tokenizer_require_added(tk.cast_const(), user_cstr.as_ptr());
                prefix = 0;
                while prefix < n && tokens[prefix as usize] != user {
                    prefix += 1;
                }
            }
        } else {
            let mut pattern = [0 as c_int; PRUNE_PATTERN_CAP];
            let sample = c" Review this code, preserve cancellation order, and explain the tests. alpha beta gamma 12345.\n";
            let pn = tokenizer_encode_with_added(
                tk,
                sample.as_ptr(),
                pattern.as_mut_ptr(),
                PRUNE_PATTERN_CAP as c_int,
            );
            assert!(pn > 0, "empty sample pattern");
            let pn_u = pn as usize;
            for (i, slot) in tokens[..n as usize].iter_mut().enumerate() {
                *slot = pattern[i % pn_u];
            }
        }
        assert!(
            (1..n).contains(&prefix) && n + (PRUNE_STEPS as c_int) <= o.ctx,
            "invalid prefix or input length"
        );

        assert!(
            load_deepseek(
                c_dir.as_ptr(),
                &raw const o,
                memory_gib,
                DEFAULT_RESERVE_GIB,
            ),
            "the model does not fit in {memory_gib} GiB of model memory"
        );

        prefill_chunk = PRUNE_CHUNK_16K;
        opt.family.deepseek.prefill_prune = 0;
        let vocab_u = VOCAB as usize;
        let mut captured_reference: *mut Snapshot = ptr::null_mut();
        let mut captured: *mut Snapshot = ptr::null_mut();
        let ref_ptr = deepseek_prefill(
            tokens.as_ptr(),
            n,
            0,
            0,
            prefix,
            &raw mut captured_reference,
            ptr::null(),
        );
        let mut reference = core::slice::from_raw_parts(ref_ptr, vocab_u).to_vec();

        deepseek_save_rewind_point();
        let state_size = saved_bytes();
        let state = core::slice::from_raw_parts((*active).saved, state_size).to_vec();
        let mut globals: Vec<[Vec<u8>; 2]> = Vec::with_capacity(LAYERS as usize);
        for l in 0..LAYERS {
            if (*layer_ptr(l)).kv_source != 0 {
                globals.push([copy_kv_page_slice(l, false), copy_kv_page_slice(l, true)]);
            } else {
                globals.push([Vec::new(), Vec::new()]);
            }
        }

        let mut draft_reference = [0 as c_int; PRUNE_DEFAULT_DRAFT as usize];
        let first = sample_greedy(reference.as_ptr(), VOCAB);
        if o.draft != 0 {
            deepseek_propose_drafts(first, n, draft_reference.as_mut_ptr(), PRUNE_DEFAULT_DRAFT);
        }

        let mut continuation = [0 as c_int; PRUNE_STEPS];
        let mut future = vec![0.0f32; PRUNE_STEPS * vocab_u];
        let mut lg = reference.as_ptr();
        for i in 0..PRUNE_STEPS {
            continuation[i] = sample_greedy(lg, VOCAB);
            lg = deepseek_forward(continuation.as_ptr().add(i), 1, n + i as c_int);
            let row = core::slice::from_raw_parts(lg, vocab_u);
            future[i * vocab_u..(i + 1) * vocab_u].copy_from_slice(row);
        }

        deepseek_zero_state();
        opt.family.deepseek.prefill_prune = 1;
        let pruned_chunk = if chunk32 {
            PRUNE_CHUNK_32K
        } else {
            PRUNE_CHUNK_16K
        };
        prefill_chunk = pruned_chunk;
        lg = deepseek_prefill(
            tokens.as_ptr(),
            n,
            0,
            0,
            prefix,
            &raw mut captured,
            ptr::null(),
        );
        let encoder_only = c_int::from(deepseek_snapshot_extent(captured) != LAYERS - 1);
        let info = deepseek_last_forward_info();

        let mut candidates = n;
        if n > CAND_TOP * PRUNE_CAND_BLOCK {
            let row_idx = ((n - 1) % pruned_chunk) as usize;
            let stride = cand_words as usize;
            let bits = CAND.ptr.cast::<u32>().add(row_idx * stride);
            candidates = 0;
            for i in 0..(n as usize) {
                candidates += ((*bits.add(i >> 8) >> ((i >> 3) & 31)) & 1) as c_int;
            }
        }

        let got_row = core::slice::from_raw_parts(lg, vocab_u);
        let mut logit_diff = bytes_differ(f32_as_bytes(&reference), f32_as_bytes(got_row));
        for (&r, &g) in reference.iter().zip(got_row.iter()) {
            logit_diff += usize::from(!r.is_finite() || !g.is_finite());
        }

        deepseek_save_rewind_point();
        let state_diff = bytes_differ(
            &state,
            core::slice::from_raw_parts((*active).saved, state_size),
        );
        let prefix_diff = bytes_differ(
            core::slice::from_raw_parts((*captured_reference).rows, state_size),
            core::slice::from_raw_parts((*captured).rows, state_size),
        );

        let mut global_diff = 0usize;
        for (l, ref_pair) in globals.iter().enumerate() {
            if (*layer_ptr(l as c_int)).kv_source == 0 {
                continue;
            }
            for (k, ref_bytes) in ref_pair.iter().enumerate() {
                let current = copy_kv_page_slice(l as c_int, k != 0);
                assert_eq!(
                    ref_bytes.len(),
                    current.len(),
                    "global capacity changed between comparisons"
                );
                global_diff += bytes_differ(ref_bytes, &current);
            }
        }

        let mut drafts = [0 as c_int; PRUNE_DEFAULT_DRAFT as usize];
        let mut draft_diff: c_int = 0;
        if o.draft != 0 {
            deepseek_propose_drafts(first, n, drafts.as_mut_ptr(), PRUNE_DEFAULT_DRAFT);
            draft_diff = c_int::from(drafts != draft_reference);
        }

        let mut continuation_diff = 0usize;
        for (i, &tok) in continuation.iter().enumerate() {
            let step_lg = deepseek_forward(&raw const tok, 1, n + i as c_int);
            let step_slice = core::slice::from_raw_parts(step_lg, vocab_u);
            let ref_slice = &future[i * vocab_u..(i + 1) * vocab_u];
            continuation_diff += bytes_differ(f32_as_bytes(ref_slice), f32_as_bytes(step_slice));
        }

        if wide && o.draft != 0 && n + lookup_depth < o.ctx {
            // A wide lookup can verify more rows than a DSpark proposal. Keep
            // the sequential prefix and make sure speculative keys stay private.
            let mut rings = Vec::new();
            for d in 0..DRAFTS {
                let ring = (*draft_ptr(d)).ring;
                rings.push(ring.as_slice::<u8>().to_vec());
            }
            deepseek_restore_rewind_point();
            let rows = lookup_depth as usize + 1;
            let block: Vec<_> = continuation.iter().copied().cycle().take(rows).collect();
            let verified = deepseek_verify(block.as_ptr(), rows as c_int, n);
            assert!(!verified.is_null(), "wide verification was not admitted");
            let verified_logits = core::slice::from_raw_parts(verified, future.len());
            assert_eq!(
                bytes_differ(f32_as_bytes(&future), f32_as_bytes(verified_logits)),
                0,
                "wide verification changed target logits"
            );
            deepseek_accept(block.as_ptr(), PRUNE_STEPS as c_int, n);
            for (d, expected) in rings.iter().enumerate() {
                let ring = (*draft_ptr(d as c_int)).ring;
                assert_eq!(
                    bytes_differ(expected, ring.as_slice::<u8>()),
                    0,
                    "wide verification changed draft ring {d}"
                );
            }
        }

        let mut resume_diff = 0usize;
        if resume {
            opt.family.deepseek.prefill_prune = 0;
            prefill_chunk = PRUNE_CHUNK_16K;
            deepseek_snapshot_restore(active, captured_reference);
            let resumed_ref = deepseek_prefill(
                tokens.as_ptr(),
                n,
                prefix,
                0,
                -1,
                ptr::null_mut(),
                ptr::null(),
            );
            reference.copy_from_slice(core::slice::from_raw_parts(resumed_ref, vocab_u));

            opt.family.deepseek.prefill_prune = 1;
            prefill_chunk = pruned_chunk;
            deepseek_snapshot_restore(active, captured);
            let resumed_got = deepseek_prefill(
                tokens.as_ptr(),
                n,
                prefix,
                0,
                -1,
                ptr::null_mut(),
                ptr::null(),
            );
            let resumed_slice = core::slice::from_raw_parts(resumed_got, vocab_u);
            resume_diff = bytes_differ(f32_as_bytes(&reference), f32_as_bytes(resumed_slice));
        }

        deepseek_snapshot_free(captured_reference);
        deepseek_snapshot_free(captured);

        let rendered_str = if has_rendered { "true" } else { "false" };
        println!(
            "{{\"prefill_prune_check\":{{\"rendered_input\":{rendered_str},\"last_query_candidates\":{candidates},\"context\":{},\"prompt_tokens\":{n},\"prefix_tokens\":{prefix},\"decoder_tokens\":{},\"decoder_row_layers\":{},\"chunk_rows\":{pruned_chunk},\"chunks\":{},\"wide\":{},\"draft\":{},\"different_logit_bytes\":{logit_diff},\"different_state_bytes\":{state_diff},\"different_prefix_bytes\":{prefix_diff},\"different_global_bytes\":{global_diff},\"different_continuation_bytes\":{continuation_diff},\"different_drafts\":{draft_diff},\"different_resume_bytes\":{resume_diff},\"encoder_only\":{encoder_only}}}}}",
            o.ctx, info.decoder_tokens, info.decoder_row_layers, info.chunks, o.lookup, o.draft
        );

        assert_eq!(logit_diff, 0, "pruned prefill logits differed");
        assert_eq!(state_diff, 0, "pruned prefill state differed");
        assert_eq!(prefix_diff, 0, "pruned prefill prefix snapshot differed");
        assert_eq!(global_diff, 0, "pruned prefill global KV differed");
        assert_eq!(continuation_diff, 0, "pruned prefill continuation differed");
        assert_eq!(draft_diff, 0, "pruned prefill drafts differed");
        assert_eq!(resume_diff, 0, "pruned prefill resume differed");
        assert_eq!(encoder_only, 0, "captured snapshot was encoder-only");
        assert_ne!(info.prune_applied, 0, "prefill pruning did not apply");
        assert!(
            info.decoder_tokens < n,
            "pruned prefill ran {} decoder tokens for {n} prompt tokens",
            info.decoder_tokens
        );
    }
}

// =========================================================================
// 6. model_deepseek_prefill_state (ported from tests/model/prefill_state.c)
// =========================================================================

/// Checks that prefill keeps both the sliding window and the rewind margin in the last layer's ring.
///
/// Environment variables:
/// - `EREMITE_CHECKPOINT`: required DeepSeek checkpoint directory (skips when unset).
/// - `EREMITE_EXPERTS`: optional GGUF experts override file path.
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_prefill_state() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_prefill_state");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let c_dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let experts = checkpoint_experts();
    let o = deepseek_options(PREFILL_STATE_CTX, 0, 0, 0, experts.as_deref());

    let mut pattern = [0 as c_int; PREFILL_STATE_PATTERN_CAP];
    let mut tokens = [0 as c_int; PREFILL_STATE_TOKENS];

    // SAFETY: Serialized by `CHECKPOINT_TEST_LOCK`; `WIN` and last-layer `ring` remain valid after sync.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), deepseek_ops.media_token);
        let pn = tokenizer_encode_with_added(
            tk,
            c" alpha beta gamma delta epsilon".as_ptr(),
            pattern.as_mut_ptr(),
            PREFILL_STATE_PATTERN_CAP as c_int,
        );
        assert!(pn > 0, "empty pattern");
        let pn_u = pn as usize;
        for (i, slot) in tokens.iter_mut().enumerate() {
            *slot = pattern[i % pn_u];
        }
        assert!(
            load_deepseek(
                c_dir.as_ptr(),
                &raw const o,
                PREFILL_STATE_MEMORY_GIB,
                DEFAULT_RESERVE_GIB,
            ),
            "the model does not fit in {PREFILL_STATE_MEMORY_GIB} GiB of model memory"
        );

        let _ = deepseek_forward(tokens.as_ptr(), PREFILL_STATE_TOKENS as c_int, 0);
        let ring_cap = ring_rows() as usize;
        let head_dim = HEAD_DIM as usize;
        let all =
            core::slice::from_raw_parts(WIN.ptr.cast::<u16>(), PREFILL_STATE_TOKENS * head_dim);
        let ring = core::slice::from_raw_parts(
            (*layer_ptr(LAYERS - 1)).ring.ptr.cast::<u16>(),
            ring_cap * head_dim,
        );
        let mut bad_window = 0u64;
        let mut bad_margin = 0u64;
        for p in (PREFILL_STATE_TOKENS - ring_cap)..PREFILL_STATE_TOKENS {
            let ring_row = &ring[(p % ring_cap) * head_dim..][..head_dim];
            let all_row = &all[p * head_dim..][..head_dim];
            let diff = ring_row
                .iter()
                .zip(all_row.iter())
                .filter(|&(a, b)| a != b)
                .count() as u64;
            if p < PREFILL_STATE_TOKENS - WINDOW as usize {
                bad_margin += diff;
            } else {
                bad_window += diff;
            }
        }
        println!(
            "{{\"prefill_state_check\":{{\"window_rows\":{WINDOW},\"rewind_rows\":{BLOCK},\"window_differences\":{bad_window},\"rewind_differences\":{bad_margin}}}}}"
        );
        assert_eq!(bad_window, 0, "window ring rows differed from prompt rows");
        assert_eq!(
            bad_margin, 0,
            "rewind margin rows differed from prompt rows"
        );
    }
}

// =========================================================================
// 7. model_deepseek_prefix_fork (ported from tests/model/prefix_fork.c)
// =========================================================================

/// Signal and squared-error accumulator used to compute SNR in decibels.
#[derive(Clone, Copy, Default)]
struct Snr {
    /// Sum of squared reference values.
    sig: f64,
    /// Sum of squared differences.
    err: f64,
}

impl Snr {
    /// Accumulates one reference and observed scalar pair.
    fn add(&mut self, reference: f64, value: f64) {
        self.sig += reference * reference;
        let delta = reference - value;
        self.err += delta * delta;
    }

    /// Returns the accumulated signal-to-noise ratio in decibels (`inf` when error is zero).
    fn db(self) -> f64 {
        if self.err == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (self.sig / self.err).log10()
        }
    }
}

/// Decodes one little-endian BF16 byte pair to FP32.
fn bf16_le(lo: u8, hi: u8) -> f32 {
    let raw = u16::from_le_bytes([lo, hi]);
    f32::from_bits(u32::from(raw) << 16)
}

/// Computes BF16 SNR over two equal-length raw byte slices.
fn snr_bf16(reference: &[u8], actual: &[u8]) -> Snr {
    let mut s = Snr::default();
    let len = reference.len().min(actual.len());
    let mut i = 0usize;
    while i + 1 < len {
        s.add(
            f64::from(bf16_le(reference[i], reference[i + 1])),
            f64::from(bf16_le(actual[i], actual[i + 1])),
        );
        i += 2;
    }
    s
}

/// Computes FP32 SNR over two float slices.
fn snr_f32(reference: &[f32], actual: &[f32]) -> Snr {
    let mut s = Snr::default();
    for (&r, &x) in reference.iter().zip(actual.iter()) {
        s.add(f64::from(r), f64::from(x));
    }
    s
}

/// Computes FP32 SNR over two native-endian raw byte slices without alignment requirements.
fn snr_f32_bytes(reference: &[u8], actual: &[u8]) -> Snr {
    let mut s = Snr::default();
    let len = reference.len().min(actual.len());
    let mut i = 0usize;
    while i + 3 < len {
        let r = f32::from_ne_bytes([
            reference[i],
            reference[i + 1],
            reference[i + 2],
            reference[i + 3],
        ]);
        let x = f32::from_ne_bytes([actual[i], actual[i + 1], actual[i + 2], actual[i + 3]]);
        s.add(f64::from(r), f64::from(x));
        i += 4;
    }
    s
}

/// Returns whether every entry in `values` is finite.
fn all_finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// Owned host copy of the active DeepSeek state tensors and next-token logits.
struct Tensors {
    /// Per-layer sliding-window BF16 key rings.
    ring: Vec<Vec<u8>>,
    /// Per-layer contiguous compressed global KV rows (empty for non-source layers).
    comp: Vec<Vec<u8>>,
    /// Per-layer contiguous global index keys (empty for non-source layers).
    keys: Vec<Vec<u8>>,
    /// Per-layer compressor pending rows (empty for non-source layers).
    cstate: Vec<Vec<u8>>,
    /// Per-stage DSpark sliding-window key rings (populated when drafting is enabled).
    dring: Vec<Vec<u8>>,
    /// Three-token normalized Engram history.
    history: [i32; HISTORY_LEN],
    /// Next-token FP32 vocabulary logits.
    logits: Vec<f32>,
}

/// Lowest SNR across each tensor category between two state snapshots.
#[derive(Clone, Copy)]
struct Diff {
    /// Logits SNR in dB.
    logits: f64,
    /// Minimum compressed KV row SNR in dB across source layers.
    comp: f64,
    /// Minimum index key SNR in dB across source layers.
    keys: f64,
    /// Minimum sliding-window ring SNR in dB across all layers.
    ring: f64,
    /// Minimum compressor state SNR in dB across source layers.
    cstate: f64,
    /// Minimum DSpark draft ring SNR in dB across stages.
    dring: f64,
    /// Whether the 3-token Engram histories matched exactly.
    history_equal: bool,
    /// Whether the greedy argmax token matched.
    argmax_equal: bool,
}

/// One recorded rolling snapshot along the source conversation.
struct SavedSnapshot {
    /// Global token position where the snapshot was taken.
    pos: c_int,
    /// Owned DeepSeek snapshot handle.
    snap: *mut Snapshot,
}

/// A fork's full tensor state and the following 16 greedy tokens.
struct Outcome {
    /// Captured tensors and logits right after prefill.
    t: Tensors,
    /// Next 16 greedy tokens decoded after the fork prefill.
    next: [c_int; FORK_NEXT],
}

/// Parameters describing one branch-point snapshot check.
struct BranchCheck<'a> {
    /// State holding immutable KV rows produced by the first fork.
    state: *const State,
    /// Optional branch snapshot captured at `pos`, or null.
    branch: *const Snapshot,
    /// Full token sequence of the forked prompt.
    tokens: &'a [c_int],
    /// Global branch position where the snapshot was captured.
    pos: c_int,
    /// Reference outcome produced by the first fork.
    first: &'a Outcome,
    /// Label naming the resume path under test.
    what: &'a str,
}

/// Parameters describing one rewind-room resume assertion.
struct RoomCheck<'a> {
    /// Snapshot restored prior to continuation.
    snap: *mut Snapshot,
    /// Source state supplying immutable global KV rows before `pos`.
    rows: *const State,
    /// Token position where the state resumes.
    pos: c_int,
    /// Divergent suffix tokens appended after `pos`.
    suffix: &'a [c_int],
    /// Whether `pos` lies inside the valid rewind room.
    within: bool,
    /// Human-readable label describing the stale-row scenario.
    label: &'a str,
}

/// Copies the active state's rings, KV pages, compressor rows, draft rings, history, and logits.
unsafe fn take_tensors(lg: *const f32) -> Tensors {
    // SAFETY: Synchronizes GPU before copying loaded state buffers to host memory.
    unsafe {
        gpu_sync(gpu);
        let mut ring = Vec::with_capacity(LAYERS as usize);
        let mut comp = Vec::with_capacity(LAYERS as usize);
        let mut keys = Vec::with_capacity(LAYERS as usize);
        let mut cstate = Vec::with_capacity(LAYERS as usize);
        for l in 0..LAYERS {
            let y = layer_ptr(l);
            ring.push(core::slice::from_raw_parts((*y).ring.ptr, (*y).ring.size).to_vec());
            if (*y).kv_source != 0 {
                comp.push(copy_kv_page_slice(l, false));
                keys.push(copy_kv_page_slice(l, true));
                cstate
                    .push(core::slice::from_raw_parts((*y).cstate.ptr, (*y).cstate.size).to_vec());
            } else {
                comp.push(Vec::new());
                keys.push(Vec::new());
                cstate.push(Vec::new());
            }
        }
        let mut dring = Vec::new();
        if opt.draft != 0 {
            dring.reserve(DRAFTS as usize);
            for d in 0..DRAFTS {
                let b = (*draft_ptr(d)).ring;
                dring.push(core::slice::from_raw_parts(b.ptr, b.size).to_vec());
            }
        }
        let mut hist = [0i32; HISTORY_LEN];
        hist.copy_from_slice(core::slice::from_raw_parts(history, HISTORY_LEN));
        let lg_vec = core::slice::from_raw_parts(lg, VOCAB as usize).to_vec();
        Tensors {
            ring,
            comp,
            keys,
            cstate,
            dring,
            history: hist,
            logits: lg_vec,
        }
    }
}

/// Counts all differing bytes between two states at token position `n`.
unsafe fn differ_state(a: &Tensors, b: &Tensors, n: c_int) -> usize {
    // SAFETY: Reads loaded immutable layer geometry metadata and `opt.draft`.
    unsafe {
        let hist_a = core::slice::from_raw_parts(
            a.history.as_ptr().cast::<u8>(),
            HISTORY_LEN * size_of::<i32>(),
        );
        let hist_b = core::slice::from_raw_parts(
            b.history.as_ptr().cast::<u8>(),
            HISTORY_LEN * size_of::<i32>(),
        );
        let mut bad = bytes_differ(f32_as_bytes(&a.logits), f32_as_bytes(&b.logits))
            + bytes_differ(hist_a, hist_b);
        for l in 0..LAYERS {
            let lu = l as usize;
            let y = layer_ptr(l);
            bad += bytes_differ(&a.ring[lu], &b.ring[lu]);
            if (*y).kv_source == 0 {
                continue;
            }
            let rows = (n / (*y).ratio) as usize;
            let comp_bytes = rows * (HEAD_DIM as usize) * BF16_BYTES;
            let key_bytes = rows * (IDX_DIM as usize) * BF16_BYTES;
            bad += bytes_differ(&a.comp[lu][..comp_bytes], &b.comp[lu][..comp_bytes]);
            bad += bytes_differ(&a.keys[lu][..key_bytes], &b.keys[lu][..key_bytes]);
            bad += bytes_differ(&a.cstate[lu], &b.cstate[lu]);
        }
        if opt.draft != 0 {
            for (da, db) in a.dring.iter().zip(b.dring.iter()) {
                bad += bytes_differ(da, db);
            }
        }
        bad
    }
}

/// Prints a layer-by-layer summary explaining where two states at position `n` differ.
unsafe fn explain_state(a: &Tensors, b: &Tensors, n: c_int) {
    // SAFETY: Reads loaded layer metadata and active ring row count.
    unsafe {
        let ring_cap = ring_rows();
        let row_bytes = (HEAD_DIM as usize) * BF16_BYTES;
        println!(
            "    logits: {} bytes differ, SNR {:.1} dB",
            bytes_differ(f32_as_bytes(&a.logits), f32_as_bytes(&b.logits)),
            snr_f32(&a.logits, &b.logits).db(),
        );
        let q_start = (n - ring_cap).max(0);
        for l in 0..LAYERS {
            let lu = l as usize;
            let y = layer_ptr(l);
            let mut count: c_int = 0;
            let mut lo: c_int = -1;
            let mut hi: c_int = -1;
            for q in q_start..n {
                let off = ((q % ring_cap) as usize) * row_bytes;
                if a.ring[lu][off..off + row_bytes] != b.ring[lu][off..off + row_bytes] {
                    count += 1;
                    hi = q;
                    if lo < 0 {
                        lo = q;
                    }
                }
            }
            let mut line = format!(
                "    layer {l}: ring {count} positions ({lo}..{hi}), SNR {:.1} dB",
                snr_bf16(&a.ring[lu], &b.ring[lu]).db()
            );
            let mut bad = count > 0;
            if (*y).kv_source != 0 {
                let ratio = (*y).ratio;
                let rows = n / ratio;
                let kinds = [
                    (
                        "compressed",
                        (HEAD_DIM as usize) * BF16_BYTES,
                        &a.comp[lu],
                        &b.comp[lu],
                    ),
                    (
                        "keys",
                        (IDX_DIM as usize) * BF16_BYTES,
                        &a.keys[lu],
                        &b.keys[lu],
                    ),
                ];
                for (name, width, xa, xb) in kinds {
                    let mut first: c_int = -1;
                    let mut last: c_int = -1;
                    for r in 0..rows {
                        let off = (r as usize) * width;
                        if xa[off..off + width] != xb[off..off + width] {
                            last = r;
                            if first < 0 {
                                first = r;
                            }
                        }
                    }
                    if first >= 0 {
                        bad = true;
                    }
                    let _ = write!(line, "; {name} rows {}..{}", first * ratio, last * ratio);
                }
                let c_diff = bytes_differ(&a.cstate[lu], &b.cstate[lu]);
                if c_diff != 0 {
                    bad = true;
                }
                let _ = write!(line, "; compressor {c_diff} bytes");
            }
            if bad {
                println!("{line}");
            }
        }
    }
}

/// Computes minimum per-category SNRs between `a` and `b` over global rows completed in `[from, to)`.
unsafe fn compare_tensors(a: &Tensors, b: &Tensors, from: c_int, to: c_int) -> Diff {
    // SAFETY: Reads loaded layer geometry, `opt.draft`, and calls greedy argmax over `VOCAB` logits.
    unsafe {
        let mut d = Diff {
            logits: snr_f32(&a.logits, &b.logits).db(),
            comp: f64::INFINITY,
            keys: f64::INFINITY,
            ring: f64::INFINITY,
            cstate: f64::INFINITY,
            dring: f64::INFINITY,
            history_equal: a.history == b.history,
            argmax_equal: sample_greedy(a.logits.as_ptr(), VOCAB)
                == sample_greedy(b.logits.as_ptr(), VOCAB),
        };
        let comp_width = (HEAD_DIM as usize) * BF16_BYTES;
        let key_width = (IDX_DIM as usize) * BF16_BYTES;
        for l in 0..LAYERS {
            let lu = l as usize;
            let y = layer_ptr(l);
            d.ring = d.ring.min(snr_bf16(&a.ring[lu], &b.ring[lu]).db());
            if (*y).kv_source == 0 {
                continue;
            }
            let first = (from / (*y).ratio) as usize;
            let last = (to / (*y).ratio) as usize;
            let c0 = first * comp_width;
            let c1 = last * comp_width;
            let k0 = first * key_width;
            let k1 = last * key_width;
            d.comp = d
                .comp
                .min(snr_bf16(&a.comp[lu][c0..c1], &b.comp[lu][c0..c1]).db());
            d.keys = d
                .keys
                .min(snr_bf16(&a.keys[lu][k0..k1], &b.keys[lu][k0..k1]).db());
            d.cstate = d
                .cstate
                .min(snr_f32_bytes(&a.cstate[lu], &b.cstate[lu]).db());
        }
        if opt.draft != 0 {
            for (da, db) in a.dring.iter().zip(b.dring.iter()) {
                d.dring = d.dring.min(snr_bf16(da, db).db());
            }
        }
        d
    }
}

/// Returns whether replay diff `x` stays within `FORK_MARGIN_DB` of reference diff `ref_d`.
fn diff_is_near(x: Diff, ref_d: Diff, has_draft: bool) -> bool {
    let observed = [
        x.logits,
        x.comp,
        x.keys,
        x.ring,
        x.cstate,
        if has_draft { x.dring } else { f64::INFINITY },
    ];
    let baseline = [
        ref_d.logits,
        ref_d.comp,
        ref_d.keys,
        ref_d.ring,
        ref_d.cstate,
        if has_draft {
            ref_d.dring
        } else {
            f64::INFINITY
        },
    ];
    for (&ev, &rv) in observed.iter().zip(baseline.iter()) {
        if ev < rv.min(FORK_EQUAL_DB) - FORK_MARGIN_DB {
            return false;
        }
    }
    x.history_equal
}

/// Prints one formatted SNR diff line to standard output.
fn print_diff(what: &str, d: Diff) {
    let hist = if d.history_equal {
        "equal"
    } else {
        "DIFFERENT"
    };
    let next = if d.argmax_equal { "equal" } else { "different" };
    println!(
        "{what}: SNR dB logits {:.1}  compressed {:.1}  index keys {:.1}  rings {:.1}  compressor {:.1}  draft rings {:.1};  history {hist}  next token {next}",
        d.logits, d.comp, d.keys, d.ring, d.cstate, d.dring
    );
    flush_stdout();
}

/// Reads and tokenizes `path` using prompt encoding when `rendered` is true.
unsafe fn read_fork_tokens(tk: *mut Tokenizer, path: &str, rendered: bool) -> Vec<c_int> {
    let c_text = read_text_file_cstr(path);
    let cap = c_text.as_bytes().len() + 2;
    let mut tokens = vec![0 as c_int; cap];
    // SAFETY: `tk` is open and `c_text` is NUL-terminated.
    let count = unsafe {
        if rendered {
            tokenizer_encode_prompt(tk, c_text.as_ptr(), tokens.as_mut_ptr(), cap as c_int)
        } else {
            tokenizer_encode_with_added(tk, c_text.as_ptr(), tokens.as_mut_ptr(), cap as c_int)
        }
    };
    assert!(count >= 0, "tokenizer failed for {path}");
    tokens.truncate(count as usize);
    tokens
}

/// Measures SNR between decoding `m` tokens after `text[..n]` and prefilling all `n + m` tokens.
unsafe fn decoded_against_prefilled(text: &[c_int], n: usize, m: usize) -> Diff {
    let mut tokens = vec![0 as c_int; n + m];
    tokens[..n].copy_from_slice(&text[..n]);
    // SAFETY: Caller loaded DeepSeek; `a` stays bound when `b` is freed.
    unsafe {
        let a = deepseek_state_new();
        let b = deepseek_state_new();
        deepseek_set_state_in_use(a);
        deepseek_zero_state();
        let mut lg = deepseek_forward(tokens.as_ptr(), n as c_int, 0);
        for i in 0..m {
            let tok = sample_greedy(lg, VOCAB);
            tokens[n + i] = tok;
            lg = deepseek_forward(tokens.as_ptr().add(n + i), 1, (n + i) as c_int);
        }
        let decoded = take_tensors(lg);
        deepseek_set_state_in_use(b);
        deepseek_zero_state();
        lg = deepseek_forward(tokens.as_ptr(), (n + m) as c_int, 0);
        let prefilled = take_tensors(lg);
        deepseek_set_state_in_use(a);
        deepseek_state_free(b);
        compare_tensors(&prefilled, &decoded, n as c_int, (n + m) as c_int)
    }
}

/// Runs measure mode printing the rounding distance between decoded and prefilled replies.
unsafe fn run_fork_measure(tokens: &[c_int], rendered: bool) {
    let count = tokens.len();
    let n = if rendered { count } else { FORK_MEASURE_PROMPT };
    let iters = if rendered { 1 } else { 2 };
    let mut worst = Diff {
        logits: f64::INFINITY,
        comp: f64::INFINITY,
        keys: f64::INFINITY,
        ring: f64::INFINITY,
        cstate: f64::INFINITY,
        dring: f64::INFINITY,
        history_equal: true,
        argmax_equal: true,
    };
    for k in 0..iters {
        let start = if rendered {
            0
        } else if count / 2 > n {
            k * (count / 2)
        } else {
            0
        };
        assert!(
            start + n <= count,
            "the text has {count} tokens; it needs {}",
            start + n
        );
        // SAFETY: Caller loaded DeepSeek and validated `start + n <= count`.
        let d = unsafe { decoded_against_prefilled(&tokens[start..], n, FORK_MEASURE_DECODE) };
        let label = format!("prompt at token {start}, {FORK_MEASURE_DECODE} decoded");
        print_diff(&label, d);
        worst.logits = worst.logits.min(d.logits);
        worst.comp = worst.comp.min(d.comp);
        worst.keys = worst.keys.min(d.keys);
        worst.ring = worst.ring.min(d.ring);
        worst.cstate = worst.cstate.min(d.cstate);
        worst.dring = worst.dring.min(d.dring);
        worst.history_equal &= d.history_equal;
        worst.argmax_equal &= d.argmax_equal;
    }
    print_diff("lowest", worst);
}

/// Counts how many leading tokens of two [`Outcome`] continuations match.
fn same_next_count(a: &Outcome, b: &Outcome) -> usize {
    a.next
        .iter()
        .zip(b.next.iter())
        .take_while(|&(x, y)| x == y)
        .count()
}

/// State and snapshot collection driving prefix-fork verification over one conversation.
struct ForkRunner {
    /// Open checkpoint tokenizer handle.
    tk: *mut Tokenizer,
    /// Full conversation token sequence.
    conv: Vec<c_int>,
    /// Total tokens in `conv`.
    nconv: c_int,
    /// End position of the initial prompt.
    prompt1: c_int,
    /// End position of the first decoded reply.
    reply1: c_int,
    /// End position of the appended tool-result turn.
    prompt2: c_int,
    /// End position of the second decoded reply.
    reply2: c_int,
    /// Whether to skip decoded replies and test only the initial prompt.
    prompt_only: bool,
    /// Active source conversation state handle.
    source: *mut State,
    /// Host copies of source compressed KV rows for CED reuse checks.
    source_comp: Vec<Vec<u8>>,
    /// Host copies of source index keys for CED reuse checks.
    source_keys: Vec<Vec<u8>>,
    /// Rolling snapshots recorded along the source conversation.
    saved: Vec<SavedSnapshot>,
    /// Count of failed fork assertions accumulated so far.
    failures: usize,
    /// Optional explicit list of fork positions to check.
    only: Vec<c_int>,
    /// Optional truncation length applied to the divergent suffix.
    suffix_len: c_int,
}

impl ForkRunner {
    /// Creates a new fork runner configured with filter and suffix options.
    fn new(tk: *mut Tokenizer, prompt_only: bool, only: Vec<c_int>, suffix_len: c_int) -> Self {
        Self {
            tk,
            conv: Vec::new(),
            nconv: 0,
            prompt1: 0,
            reply1: 0,
            prompt2: 0,
            reply2: 0,
            prompt_only,
            source: ptr::null_mut(),
            source_comp: Vec::new(),
            source_keys: Vec::new(),
            saved: Vec::new(),
            failures: 0,
            only,
            suffix_len,
        }
    }

    /// Prints and counts one fork verification failure.
    fn fail(&mut self, msg: String) {
        println!("  FAIL: {msg}");
        flush_stdout();
        self.failures += 1;
    }

    /// Counts differing bytes in compressed rows and index keys completed before position `p`.
    unsafe fn differ_reused(&self, t: &Tensors, p: c_int) -> usize {
        // SAFETY: Reads loaded layer geometry for KV source layers.
        unsafe {
            let mut bad = 0usize;
            for l in 0..LAYERS {
                let y = layer_ptr(l);
                if (*y).kv_source == 0 {
                    continue;
                }
                let lu = l as usize;
                let rows = (p / (*y).ratio) as usize;
                let comp_bytes = rows * (HEAD_DIM as usize) * BF16_BYTES;
                let key_bytes = rows * (IDX_DIM as usize) * BF16_BYTES;
                bad += bytes_differ(
                    &t.comp[lu][..comp_bytes],
                    &self.source_comp[lu][..comp_bytes],
                );
                bad += bytes_differ(&t.keys[lu][..key_bytes], &self.source_keys[lu][..key_bytes]);
            }
            bad
        }
    }

    /// Captures tensors at `n` and greedily decodes the next 16 tokens on the active state.
    unsafe fn finish(mut lg: *const f32, n: c_int) -> Outcome {
        // SAFETY: Active state holds valid KV rows through position `n`.
        unsafe {
            let t = take_tensors(lg);
            let mut next = [0 as c_int; FORK_NEXT];
            for (i, slot) in next.iter_mut().enumerate() {
                let tok = sample_greedy(lg, VOCAB);
                *slot = tok;
                lg = deepseek_forward(&raw const tok, 1, n + i as c_int);
            }
            Outcome { t, next }
        }
    }

    /// Allocates and zeroes a fresh temporary state while keeping `self.source` bound.
    unsafe fn fresh(&self) -> *mut State {
        // SAFETY: Allocates and zeroes a temporary DeepSeek state.
        unsafe {
            let s = deepseek_state_new();
            deepseek_set_state_in_use(s);
            deepseek_zero_state();
            deepseek_set_state_in_use(self.source);
            s
        }
    }

    /// Rebinds `self.source` and frees temporary state `s`.
    unsafe fn done_with(&self, s: *mut State) {
        // SAFETY: `self.source` is distinct from `s` and stays live.
        unsafe {
            deepseek_set_state_in_use(self.source);
            deepseek_state_free(s);
        }
    }

    /// Runs a cold prefill of `f` from position 0 with no cached state.
    unsafe fn cold(&self, f: &[c_int]) -> Outcome {
        let n = f.len() as c_int;
        // SAFETY: Uses a fresh zeroed temporary state and frees it on completion.
        unsafe {
            let c = self.fresh();
            deepseek_set_state_in_use(c);
            let lg = deepseek_prefill(f.as_ptr(), n, 0, 0, -1, ptr::null_mut(), ptr::null());
            let out = Self::finish(lg, n);
            self.done_with(c);
            out
        }
    }

    /// Verifies that resuming from a branch snapshot reproduces `check.first` exactly.
    unsafe fn check_branch(&mut self, check: BranchCheck<'_>) {
        if check.branch.is_null() {
            return;
        }
        let n = check.tokens.len() as c_int;
        let p = check.pos;
        let what = check.what;
        // SAFETY: `check.state` and `check.branch` remain live for the duration of the check.
        unsafe {
            if deepseek_snapshot_extent(check.branch) != LAYERS - 1 {
                println!("  {what}: the branch snapshot at {p} holds the encoder layers only");
                return;
            }
            let q = self.fresh();
            deepseek_state_copy(q, check.state, p);
            deepseek_set_state_in_use(q);
            deepseek_snapshot_restore(q, check.branch);
            let lg = deepseek_prefill(
                check.tokens.as_ptr(),
                n,
                p,
                0,
                -1,
                ptr::null_mut(),
                ptr::null(),
            );
            let o = Self::finish(lg, n);
            self.done_with(q);
            let bad = differ_state(&o.t, &check.first.t, n);
            let same = o.next == check.first.next;
            let tok_status = if same { "equal" } else { "DIFFERENT" };
            println!(
                "  {what}: its branch snapshot at {p} resumed against the {what} itself: {bad} bytes differ, next tokens {tok_status}"
            );
            if bad != 0 {
                explain_state(&check.first.t, &o.t, n);
            }
            if bad != 0 || !same {
                self.fail(format!(
                    "a resume from the {what}'s branch snapshot at {p} differs from the {what}"
                ));
            }
        }
    }

    /// Replays rolling rows at `p` over copied source KV rows and checks its branch snapshot.
    unsafe fn replay(&mut self, f: &[c_int], p: c_int) -> Outcome {
        let n = f.len() as c_int;
        // SAFETY: Allocates, tests, and frees temporary state `r` and `branch`.
        unsafe {
            let r = self.fresh();
            deepseek_state_copy(r, self.source, p);
            deepseek_set_state_in_use(r);
            let mut branch: *mut Snapshot = ptr::null_mut();
            let cap_pos = if p > 0 { p } else { -1 };
            let lg = deepseek_prefill(f.as_ptr(), n, p, 1, cap_pos, &raw mut branch, ptr::null());
            let o = Self::finish(lg, n);
            self.check_branch(BranchCheck {
                state: r.cast_const(),
                branch: branch.cast_const(),
                tokens: f,
                pos: p,
                first: &o,
                what: "replay",
            });
            deepseek_snapshot_free(branch);
            self.done_with(r);
            o
        }
    }

    /// Resumes from saved snapshot index `k` at or before `p` and checks any branch snapshot at `p`.
    unsafe fn resume(&mut self, f: &[c_int], k: usize, p: c_int) -> Outcome {
        let b = self.saved[k].pos;
        let snap = self.saved[k].snap;
        let n = f.len() as c_int;
        // SAFETY: Allocates, tests, and frees temporary state `q` and optional `branch`.
        unsafe {
            let q = self.fresh();
            deepseek_state_copy(q, self.source, b);
            deepseek_set_state_in_use(q);
            deepseek_snapshot_restore(q, snap);
            let mut branch: *mut Snapshot = ptr::null_mut();
            let (cap_pos, cap_ptr) = if b < p {
                (p, &raw mut branch)
            } else {
                (-1, ptr::null_mut())
            };
            let lg = deepseek_prefill(f.as_ptr(), n, b, 0, cap_pos, cap_ptr, ptr::null());
            let o = Self::finish(lg, n);
            self.check_branch(BranchCheck {
                state: q.cast_const(),
                branch: branch.cast_const(),
                tokens: f,
                pos: p,
                first: &o,
                what: "snapshot resume",
            });
            deepseek_snapshot_free(branch);
            self.done_with(q);
            o
        }
    }

    /// Resumes at `p` by restoring saved snapshot index `k` captured within the rewind margin after `p`.
    unsafe fn rewound(&self, f: &[c_int], k: usize, p: c_int) -> Outcome {
        let snap = self.saved[k].snap;
        let n = f.len() as c_int;
        // SAFETY: Allocates, tests, and frees temporary state `q`.
        unsafe {
            let q = self.fresh();
            deepseek_state_copy(q, self.source, p);
            deepseek_set_state_in_use(q);
            deepseek_snapshot_restore(q, snap);
            let lg = deepseek_prefill(f.as_ptr(), n, p, 0, -1, ptr::null_mut(), ptr::null());
            let o = Self::finish(lg, n);
            self.done_with(q);
            o
        }
    }

    /// Recomputes the conversation up to `b` exactly as originally run, then prefills `f[b..]`.
    unsafe fn continued(&self, f: &[c_int], b: c_int) -> Outcome {
        let snap = self
            .saved
            .iter()
            .find(|entry| entry.pos == self.prompt1)
            .expect("missing snapshot at first prompt end")
            .snap;
        let n = f.len() as c_int;
        // SAFETY: Allocates, replays, and frees temporary state `c`.
        unsafe {
            let c = self.fresh();
            deepseek_state_copy(c, self.source, self.prompt1);
            deepseek_set_state_in_use(c);
            deepseek_snapshot_restore(c, snap);
            deepseek_continue_at(self.conv.as_ptr(), self.prompt1);
            for i in self.prompt1..b.min(self.reply1) {
                let _ = deepseek_forward(self.conv.as_ptr().add(i as usize), 1, i);
            }
            if b > self.reply1 {
                let _ = deepseek_prefill(
                    self.conv.as_ptr(),
                    b.min(self.prompt2),
                    self.reply1,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null(),
                );
            }
            for i in self.prompt2..b {
                let _ = deepseek_forward(self.conv.as_ptr().add(i as usize), 1, i);
            }
            let lg = deepseek_prefill(f.as_ptr(), n, b, 0, -1, ptr::null_mut(), ptr::null());
            let o = Self::finish(lg, n);
            self.done_with(c);
            o
        }
    }

    /// Saves host copies of the source state's compressed KV rows and index keys.
    unsafe fn keep_source_rows(&mut self) {
        // SAFETY: Synchronizes GPU before copying KV page slices from `active` (`self.source`).
        unsafe {
            gpu_sync(gpu);
            self.source_comp.clear();
            self.source_keys.clear();
            for l in 0..LAYERS {
                if (*layer_ptr(l)).kv_source != 0 {
                    self.source_comp.push(copy_kv_page_slice(l, false));
                    self.source_keys.push(copy_kv_page_slice(l, true));
                } else {
                    self.source_comp.push(Vec::new());
                    self.source_keys.push(Vec::new());
                }
            }
        }
    }

    /// Takes and stores a snapshot of `self.source` at `pos`, optionally including logits.
    unsafe fn snapshot_source(&mut self, pos: c_int, with_logits: bool) {
        assert!(self.saved.len() < FORK_MAX_SAVED, "too many snapshots");
        // SAFETY: `self.source` is live and `logits.ptr` holds `VOCAB` floats when `with_logits`.
        let snap = unsafe {
            let lg_ptr = if with_logits {
                logits.ptr.cast::<f32>().cast_const()
            } else {
                ptr::null()
            };
            deepseek_snapshot_take(self.source, pos, lg_ptr)
        };
        self.saved.push(SavedSnapshot { pos, snap });
    }

    /// Returns the index of the latest saved snapshot at or before `p`.
    fn latest_snapshot_at_or_before(&self, p: c_int) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, entry) in self.saved.iter().enumerate() {
            if entry.pos <= p && best.is_none_or(|b| entry.pos > self.saved[b].pos) {
                best = Some(i);
            }
        }
        best
    }

    /// Returns the index of the earliest saved snapshot strictly after `p` within `margin`.
    fn first_snapshot_within_margin(&self, p: c_int, margin: c_int) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, entry) in self.saved.iter().enumerate() {
            if ((p + 1)..=(p + margin)).contains(&entry.pos)
                && best.is_none_or(|b| entry.pos < self.saved[b].pos)
            {
                best = Some(i);
            }
        }
        best
    }

    /// Builds the multi-turn source conversation and captures snapshots along it.
    unsafe fn build(&mut self, prompt: &[c_int]) {
        let result = c"\n\nTool result:\n$ make -s server-check\ntest result: ok. 23 passed; 0 failed\n$ git status --short\n M core/src/model/deepseek/mod.rs\n M core/src/engine/io.rs\n?? core/src/model/deepseek/checkpoint_tests.rs\nThe build is clean. Summarize what changed and what is left to check, in two sentences.\n";
        let mut extra = [0 as c_int; FORK_EXTRA_CAP];
        let n = prompt.len() as c_int;
        // SAFETY: `self.tk` is open and DeepSeek is loaded.
        unsafe {
            let ne = tokenizer_encode_with_added(
                self.tk,
                result.as_ptr(),
                extra.as_mut_ptr(),
                FORK_EXTRA_CAP as c_int,
            );
            assert!(ne >= 0, "failed to tokenize synthetic tool result");
            let total = (n + FORK_REPLY1 + ne + FORK_REPLY2) as usize;
            self.conv = vec![0 as c_int; total];
            self.conv[..prompt.len()].copy_from_slice(prompt);

            self.source = deepseek_state_new();
            deepseek_set_state_in_use(self.source);
            deepseek_zero_state();
            let mut lg = deepseek_prefill(
                self.conv.as_ptr(),
                n,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null(),
            );
            self.prompt1 = n;
            self.snapshot_source(self.prompt1, true);
            if self.prompt_only {
                self.reply1 = self.prompt1;
                self.prompt2 = self.prompt1;
                self.reply2 = self.prompt1;
                self.nconv = self.prompt1;
                self.keep_source_rows();
                println!("conversation: prompt 0..{} only", self.prompt1);
                return;
            }

            let inside1 = [self.prompt1 + 1, self.prompt1 + FORK_REPLY1 / 2];
            let inside2 = [1, FORK_REPLY2 / 2];
            for i in 0..FORK_REPLY1 {
                let pos = self.prompt1 + i;
                self.conv[pos as usize] = sample_greedy(lg, VOCAB);
                lg = deepseek_forward(self.conv.as_ptr().add(pos as usize), 1, pos);
                if inside1.contains(&(pos + 1)) {
                    self.snapshot_source(pos + 1, false);
                }
            }
            self.reply1 = self.prompt1 + FORK_REPLY1;
            self.snapshot_source(self.reply1, false);

            let r1 = self.reply1 as usize;
            let ne_u = ne as usize;
            self.conv[r1..r1 + ne_u].copy_from_slice(&extra[..ne_u]);
            self.prompt2 = self.reply1 + ne;
            lg = deepseek_prefill(
                self.conv.as_ptr(),
                self.prompt2,
                self.reply1,
                0,
                -1,
                ptr::null_mut(),
                ptr::null(),
            );
            self.snapshot_source(self.prompt2, true);

            for i in 0..FORK_REPLY2 {
                let pos = self.prompt2 + i;
                self.conv[pos as usize] = sample_greedy(lg, VOCAB);
                lg = deepseek_forward(self.conv.as_ptr().add(pos as usize), 1, pos);
                if inside2.iter().any(|&off| pos + 1 == self.prompt2 + off) {
                    self.snapshot_source(pos + 1, false);
                }
            }
            self.reply2 = self.prompt2 + FORK_REPLY2;
            self.snapshot_source(self.reply2, false);
            self.nconv = self.reply2;
            self.keep_source_rows();
            println!(
                "conversation: prompt 0..{}, reply {}..{}, result {}..{}, reply {}..{}; {} snapshots",
                self.prompt1,
                self.prompt1,
                self.reply1,
                self.reply1,
                self.prompt2,
                self.prompt2,
                self.reply2,
                self.saved.len(),
            );
            flush_stdout();
        }
    }

    /// Checks bounded CED replay and snapshot resume at fork position `p`.
    unsafe fn check_fork_ced(&mut self, f: &[c_int], p: c_int) {
        let n = f.len() as c_int;
        // SAFETY: `self.source` and saved snapshots are initialized.
        unsafe {
            let c = self.cold(f);
            let r = self.replay(f, p);
            let kept = self.differ_reused(&r.t, p);
            print_diff(
                "  bounded replay against cold",
                compare_tensors(&c.t, &r.t, 0, n),
            );
            println!(
                "  bounded replay: {kept} bytes of the reused rows differ from the source's; {} of the next {FORK_NEXT} tokens equal to cold's",
                same_next_count(&r, &c),
            );
            if kept != 0 {
                self.fail(format!(
                    "the bounded replay at {p} changed the compressed rows or index keys before it"
                ));
            }
            if !all_finite(&r.t.logits) {
                self.fail(format!(
                    "the bounded replay at {p} gives logits that are not finite"
                ));
            }
            if let Some(k) = self.latest_snapshot_at_or_before(p) {
                let spos = self.saved[k].pos;
                if spos < n {
                    let q = self.resume(f, k, p);
                    let label = format!("  snapshot at {spos} against cold");
                    print_diff(&label, compare_tensors(&c.t, &q.t, 0, n));
                    println!(
                        "  snapshot at {spos}: {} of the next {FORK_NEXT} tokens equal to cold's",
                        same_next_count(&q, &c),
                    );
                    if !all_finite(&q.t.logits) {
                        self.fail(format!(
                            "the snapshot resume at {p} gives logits that are not finite"
                        ));
                    }
                }
            }
        }
    }

    /// Runs replay, snapshot-resume, and rewound-snapshot checks for a fork at `p`.
    unsafe fn check_fork(&mut self, p: c_int, suffix: &[c_int]) {
        let pu = p as usize;
        let mut f = Vec::with_capacity(pu + suffix.len());
        f.extend_from_slice(&self.conv[..pu]);
        f.extend_from_slice(suffix);
        let n = f.len() as c_int;
        let decoded = p > self.prompt1;
        let kind = if decoded {
            "after decoded rows"
        } else {
            "prompt rows only"
        };
        println!("fork at {p} ({kind}):");

        // SAFETY: `self.source` and saved snapshots are live.
        unsafe {
            if ds_opt().ced != 0 {
                self.check_fork_ced(&f, p);
                return;
            }
            let c = self.cold(&f);
            let r = self.replay(&f, p);
            let has_draft = opt.draft != 0;
            let mut cont_at_p: Option<Outcome> = None;

            if !decoded {
                let bad = differ_state(&r.t, &c.t, n);
                let same = r.next == c.next;
                let tok_status = if same { "equal" } else { "DIFFERENT" };
                println!(
                    "  replay against cold: {bad} bytes differ, next {FORK_NEXT} tokens {tok_status}"
                );
                if bad != 0 {
                    explain_state(&c.t, &r.t, n);
                }
                if bad != 0 || !same {
                    self.fail(format!("replay at {p} differs from the cold prefill"));
                }
            } else {
                let o = self.continued(&f, p);
                let dc = compare_tensors(&c.t, &o.t, self.prompt1, n);
                let dr = compare_tensors(&c.t, &r.t, self.prompt1, n);
                print_diff("  continued against cold", dc);
                print_diff("  replay against cold", dr);
                if !diff_is_near(dr, dc, has_draft) {
                    self.fail(format!(
                        "replay at {p} is further from the cold prefill than the conversation continued there"
                    ));
                }
                cont_at_p = Some(o);
            }

            if let Some(k) = self.latest_snapshot_at_or_before(p) {
                let spos = self.saved[k].pos;
                if spos < n {
                    let q = self.resume(&f, k, p);
                    if !decoded {
                        let bad = differ_state(&q.t, &c.t, n);
                        let same = q.next == c.next;
                        let tok_status = if same { "equal" } else { "DIFFERENT" };
                        println!(
                            "  snapshot at {spos} against cold: {bad} bytes differ, next tokens {tok_status}"
                        );
                        if bad != 0 {
                            explain_state(&c.t, &q.t, n);
                        }
                        if bad != 0 || !same {
                            self.fail(format!(
                                "snapshot resume at {p} differs from the cold prefill"
                            ));
                        }
                    } else {
                        let d = compare_tensors(&c.t, &q.t, self.prompt1, n);
                        let label = format!("  snapshot at {spos} against cold");
                        print_diff(&label, d);
                        let owned_b;
                        let b_ref = if spos == p {
                            cont_at_p.as_ref().expect("continued outcome recorded")
                        } else {
                            owned_b = self.continued(&f, spos);
                            &owned_b
                        };
                        let bad = differ_state(&q.t, &b_ref.t, n);
                        let same = q.next == b_ref.next;
                        let tok_status = if same { "equal" } else { "DIFFERENT" };
                        println!(
                            "  snapshot at {spos} against the conversation continued there: {bad} bytes differ, next tokens {tok_status}"
                        );
                        if bad != 0 {
                            explain_state(&b_ref.t, &q.t, n);
                        }
                        if bad != 0 || !same {
                            self.fail(format!(
                                "snapshot resume at {p} differs from the conversation continued there"
                            ));
                        }
                    }
                }
            }

            let margin = replay_margin();
            if let Some(j) = self.first_snapshot_within_margin(p, margin) {
                let spos = self.saved[j].pos;
                let q = self.rewound(&f, j, p);
                let ref_out = cont_at_p.as_ref().unwrap_or(&c);
                let what = if decoded {
                    "the conversation continued there"
                } else {
                    "the cold prefill"
                };
                let bad = differ_state(&q.t, &ref_out.t, n);
                let same = q.next == ref_out.next;
                let tok_status = if same { "equal" } else { "DIFFERENT" };
                println!(
                    "  snapshot at {spos} continued {} positions before it, against {what}: {bad} bytes differ, next tokens {tok_status}",
                    spos - p
                );
                if bad != 0 {
                    explain_state(&ref_out.t, &q.t, n);
                }
                if bad != 0 || !same {
                    self.fail(format!(
                        "the snapshot at {spos} continued at {p} differs from {what}"
                    ));
                }
            }
        }
    }

    /// Resumes a state with stale rows at `check.pos` and verifies exact equality when inside room.
    unsafe fn room_resume(&mut self, check: RoomCheck<'_>) {
        let ku = check.pos as usize;
        let mut f = Vec::with_capacity(ku + check.suffix.len());
        f.extend_from_slice(&self.conv[..ku]);
        f.extend_from_slice(check.suffix);
        let n = f.len() as c_int;
        // SAFETY: `check.snap` and `check.rows` remain live through the comparison.
        unsafe {
            let q = self.fresh();
            deepseek_state_copy(q, check.rows, check.pos);
            deepseek_set_state_in_use(q);
            deepseek_snapshot_restore(q, check.snap);
            let lg = deepseek_prefill(
                f.as_ptr(),
                n,
                check.pos,
                0,
                -1,
                ptr::null_mut(),
                ptr::null(),
            );
            let o = Self::finish(lg, n);
            self.done_with(q);
            let c = self.cold(&f);
            let bad = differ_state(&o.t, &c.t, n);
            let same = o.next == c.next;
            let where_str = if check.within { "within" } else { "past" };
            let tok_status = if same { "equal" } else { "DIFFERENT" };
            println!(
                "  {}, continued {} positions before it ({where_str} the room): {bad} bytes differ from the cold prefill, next tokens {tok_status}",
                check.label,
                deepseek_snapshot_pos(check.snap) - check.pos,
            );
            if check.within && (bad != 0 || !same) {
                self.fail(format!(
                    "{} continued at {}, within its room, differs from the cold prefill",
                    check.label, check.pos
                ));
            }
        }
    }

    /// Exercises rewind room bounds after a short prompt continuation and a rejected verify tail.
    unsafe fn check_room(&mut self, suffix: &[c_int]) {
        let prompt1_snap = self
            .saved
            .iter()
            .find(|entry| entry.pos == self.prompt1)
            .expect("missing snapshot at first prompt end")
            .snap;
        // SAFETY: Creates and frees temporary states and snapshots while leaving `self.source` bound.
        unsafe {
            let margin = replay_margin();
            println!("rewind room (margin {margin}):");

            let s = self.fresh();
            deepseek_state_copy(s, self.source, self.prompt1);
            deepseek_set_state_in_use(s);
            deepseek_snapshot_restore(s, prompt1_snap);
            for i in 0..FORK_STALE_ROWS {
                let pos = self.prompt1 + i;
                let _ = deepseek_forward(self.conv.as_ptr().add(pos as usize), 1, pos);
            }
            let mut g = self.conv[..self.prompt1 as usize].to_vec();
            g[(self.prompt1 - 1) as usize] = suffix[0];
            let _ = deepseek_prefill(
                g.as_ptr(),
                self.prompt1,
                self.prompt1 - 1,
                0,
                -1,
                ptr::null_mut(),
                ptr::null(),
            );
            let x = deepseek_snapshot_take(s, self.prompt1, ptr::null());
            for i in 0..FORK_STALE_ROWS {
                let pos = self.prompt1 + i;
                let _ = deepseek_forward(self.conv.as_ptr().add(pos as usize), 1, pos);
            }
            let y = deepseek_snapshot_take(s, self.prompt1 + FORK_STALE_ROWS, ptr::null());
            deepseek_set_state_in_use(self.source);
            self.room_resume(RoomCheck {
                snap: x,
                rows: s.cast_const(),
                pos: self.prompt1 - (margin - FORK_STALE_ROWS),
                suffix,
                within: true,
                label: "a short prompt's end, 3 stale rows",
            });
            self.room_resume(RoomCheck {
                snap: x,
                rows: s.cast_const(),
                pos: self.prompt1 - margin,
                suffix,
                within: false,
                label: "a short prompt's end, 3 stale rows",
            });
            self.room_resume(RoomCheck {
                snap: y,
                rows: s.cast_const(),
                pos: self.prompt1 + FORK_STALE_ROWS - margin,
                suffix,
                within: true,
                label: "3 tokens later, no stale rows",
            });
            deepseek_snapshot_free(x);
            deepseek_snapshot_free(y);
            deepseek_state_free(s);

            let v = self.fresh();
            deepseek_state_copy(v, self.source, self.prompt1);
            deepseek_set_state_in_use(v);
            deepseek_snapshot_restore(v, prompt1_snap);
            let tail_ptr = self.conv.as_ptr().add(self.prompt1 as usize);
            let _ = deepseek_verify(tail_ptr, FORK_VERIFY_ROWS, self.prompt1);
            deepseek_accept(tail_ptr, 1, self.prompt1);
            let z = deepseek_snapshot_take(v, self.prompt1 + 1, ptr::null());
            deepseek_set_state_in_use(self.source);
            self.room_resume(RoomCheck {
                snap: z,
                rows: v.cast_const(),
                pos: self.prompt1 + 1 - (margin - FORK_STALE_ROWS),
                suffix,
                within: true,
                label: "a verify pass keeping 1 of 4 rows, 3 stale rows",
            });
            self.room_resume(RoomCheck {
                snap: z,
                rows: v.cast_const(),
                pos: self.prompt1 + 1 - margin,
                suffix,
                within: false,
                label: "a verify pass keeping 1 of 4 rows, 3 stale rows",
            });
            deepseek_snapshot_free(z);
            deepseek_state_free(v);
        }
    }

    /// Encodes the divergent suffix question, truncated to `self.suffix_len` when set.
    unsafe fn fork_suffix(&self) -> Vec<c_int> {
        let mut suffix = vec![0 as c_int; FORK_SUFFIX_CAP];
        let text = c" Ignore the rest and answer in five words: what is this about?";
        // SAFETY: `self.tk` is open and `text` is NUL-terminated.
        let ns = unsafe {
            tokenizer_encode_with_added(
                self.tk,
                text.as_ptr(),
                suffix.as_mut_ptr(),
                FORK_SUFFIX_CAP as c_int,
            )
        };
        assert!(ns > 0, "empty divergent suffix");
        let keep = if (1..ns).contains(&self.suffix_len) {
            self.suffix_len
        } else {
            ns
        };
        suffix.truncate(keep as usize);
        suffix
    }

    /// Releases every snapshot recorded along the source conversation.
    unsafe fn free_snapshots(&mut self) {
        // SAFETY: Each snapshot handle is owned uniquely by `self.saved`.
        unsafe {
            for entry in self.saved.drain(..) {
                deepseek_snapshot_free(entry.snap);
            }
        }
    }

    /// Runs the full prefix-fork check suite and asserts zero failures.
    unsafe fn run(&mut self, prompt: &[c_int], randoms: usize) {
        // SAFETY: Caller loaded DeepSeek and holds the checkpoint test mutex.
        unsafe {
            self.build(prompt);
            let suffix = self.fork_suffix();
            if ds_opt().ced == 0 && !self.prompt_only {
                self.check_room(&suffix);
            }
            if !self.only.is_empty() {
                let explicit = self.only.clone();
                for &pos in &explicit {
                    if (1..=self.nconv).contains(&pos) {
                        self.check_fork(pos, &suffix);
                    }
                }
                println!("{} forks, {} failures", explicit.len(), self.failures);
                let failures = self.failures;
                self.free_snapshots();
                assert_eq!(failures, 0, "prefix fork check failed");
                return;
            }
            let margin = replay_margin();
            let classes = [
                1,
                2,
                100,
                MB - 1,
                MB,
                MB + 1,
                2 * MB - 1,
                2 * MB,
                2 * MB + 1,
                self.prompt1 / 2,
                self.prompt1 - margin - 1,
                self.prompt1 - margin,
                self.prompt1 - 1,
                self.prompt1,
                self.prompt1 + 1,
                self.prompt1 + FORK_REPLY1 / 2,
                self.reply1 - 1,
                self.reply1,
                self.reply1 + 1,
                (self.reply1 + self.prompt2) / 2,
                self.prompt2 - 1,
                self.prompt2,
                self.prompt2 + 1,
                self.prompt2 + FORK_REPLY2 / 2,
                self.reply2 - 1,
                self.reply2,
            ];
            let mut positions = Vec::with_capacity(FORK_MAX_POSITIONS);
            for pos in classes {
                if (1..=self.nconv).contains(&pos) && positions.len() < FORK_MAX_POSITIONS {
                    positions.push(pos);
                }
            }
            let mut rng = FORK_RNG_SEED;
            for _ in 0..randoms {
                if positions.len() >= FORK_MAX_POSITIONS {
                    break;
                }
                rng ^= rng << XORSHIFT_A;
                rng ^= rng >> XORSHIFT_B;
                rng ^= rng << XORSHIFT_C;
                let pos = 1 + (rng % (self.nconv as u64)) as c_int;
                positions.push(pos);
            }
            for &pos in &positions {
                self.check_fork(pos, &suffix);
            }
            println!("{} forks, {} failures", positions.len(), self.failures);
            let failures = self.failures;
            self.free_snapshots();
            assert_eq!(failures, 0, "prefix fork check failed");
        }
    }
}

/// Parses a comma-separated list of up to 64 explicit fork positions.
fn parse_fork_positions(raw: &str) -> Vec<c_int> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if out.len() >= FORK_MAX_POSITIONS {
            break;
        }
        let pos = trimmed
            .parse::<c_int>()
            .unwrap_or_else(|err| panic!("invalid fork position {trimmed}: {err}"));
        out.push(pos);
    }
    out
}

/// Verifies prefix-cache replay, snapshot resume, rewound snapshots, branch snapshots, and rewind
/// room bounds (or measures decoded-vs-prefilled rounding distance).
///
/// Environment variables:
/// - `EREMITE_CHECKPOINT`: required DeepSeek checkpoint directory (skips when unset).
/// - `EREMITE_TEXT_FILE`: required input text file path (skips when unset).
/// - `EREMITE_EXPERTS`: optional GGUF experts override file path.
/// - `EREMITE_MEMORY_GIB`: optional model memory budget in GiB (default `40`).
/// - `EREMITE_FORK_MODE`: optional mode `"fork"` or `"measure"` (default `"fork"`).
/// - `EREMITE_FORK_RENDERED`: optional boolean encoding the input as a rendered prompt.
/// - `EREMITE_FORK_DRAFT`: optional DSpark draft depth (default `0`).
/// - `EREMITE_FORK_CED`: optional runtime CED replay window in tokens (default `0`).
/// - `EREMITE_FORK_LIMIT`: optional cap keeping only the first N encoded tokens (default `0`).
/// - `EREMITE_FORK_RANDOM`: optional count of pseudo-random fork positions (default `16`).
/// - `EREMITE_FORK_AT`: optional comma-separated list of up to 64 explicit fork positions.
/// - `EREMITE_FORK_PROMPT_ONLY`: optional boolean testing forks over the initial prompt only.
/// - `EREMITE_FORK_SUFFIX`: optional truncation length for the divergent suffix (default `0`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_deepseek_prefix_fork() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!(
            "skip: set EREMITE_CHECKPOINT and EREMITE_TEXT_FILE to run model_deepseek_prefix_fork"
        );
        return;
    };
    let Some(text_path) = env_nonempty("EREMITE_TEXT_FILE") else {
        eprintln!("skip: set EREMITE_TEXT_FILE to run model_deepseek_prefix_fork");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let memory_gib = env_f64("EREMITE_MEMORY_GIB", FORK_DEFAULT_MEMORY_GIB);
    let rendered = env_flag("EREMITE_FORK_RENDERED");
    let draft = env_i32("EREMITE_FORK_DRAFT", 0);
    let ced = env_i32("EREMITE_FORK_CED", 0);
    let limit = env_i32("EREMITE_FORK_LIMIT", 0);
    let randoms = env_i32("EREMITE_FORK_RANDOM", FORK_DEFAULT_RANDOMS as c_int);
    assert!(randoms >= 0, "EREMITE_FORK_RANDOM must be non-negative");
    let prompt_only = env_flag("EREMITE_FORK_PROMPT_ONLY");
    let suffix_len = env_i32("EREMITE_FORK_SUFFIX", 0);
    let only = env_nonempty("EREMITE_FORK_AT")
        .map(|raw| parse_fork_positions(&raw))
        .unwrap_or_default();
    let mode = env_nonempty("EREMITE_FORK_MODE").unwrap_or_else(|| "fork".to_string());
    let measure_mode = match mode.as_str() {
        "fork" => false,
        "measure" => true,
        other => panic!("EREMITE_FORK_MODE must be fork or measure, got {other}"),
    };

    let c_dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let experts = checkpoint_experts();
    let o = deepseek_options(FORK_CTX, draft, 0, ced, experts.as_deref());

    // SAFETY: Serialized by `CHECKPOINT_TEST_LOCK`; `c_dir` and `experts` outlive all model calls.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), deepseek_ops.media_token);
        let mut tokens = read_fork_tokens(tk, &text_path, rendered);
        if limit > 0 && tokens.len() > limit as usize {
            tokens.truncate(limit as usize);
        }
        assert!(
            load_deepseek(
                c_dir.as_ptr(),
                &raw const o,
                memory_gib,
                DEFAULT_RESERVE_GIB,
            ),
            "the model does not fit in {memory_gib} GiB of model memory"
        );
        if measure_mode {
            run_fork_measure(&tokens, rendered);
        } else {
            let mut runner = ForkRunner::new(tk, prompt_only, only, suffix_len);
            runner.run(&tokens, randoms as usize);
        }
    }
}

/// Compares complete and repeated short-batch scale expansions to the checkpoint bytes.
#[test]
#[ignore = "requires a native MXFP4 checkpoint and Metal"]
fn model_deepseek_scale_bytes() {
    use super::scales::{SCALE_LAYER, SCALE_STAGE, read_planes};
    use super::state::expert_span;
    use super::types::{DRAFT_EXPERTS, EXPERT_S, EXPERTS};
    use crate::gpu::{gpu_begin, gpu_commit};
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_scale_bytes");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let options = deepseek_options(DSPARK_STATE_CTX, 1, 0, 0, None);
    let mut tmp = vec![0; crate::engine::io::io_region(u64::from(EXPERT_S)) as usize];
    // SAFETY: This test owns the engine and waits before reading or writing shared storage.
    unsafe {
        assert!(load_deepseek(
            dir.as_ptr(),
            &raw const options,
            DSPARK_STATE_MEMORY_GIB,
            DEFAULT_RESERVE_GIB
        ));
        assert!(super::scales::packed(), "scale expansion did not activate");
        let rows = EXPERTS / TOPK;
        super::state::work_capacity(rows);
        let mut total = 0;
        for layer in 0..LAYERS + DRAFTS {
            let n = if layer < LAYERS {
                EXPERTS
            } else {
                DRAFT_EXPERTS
            };
            if layer < LAYERS {
                let mut c = gpu_begin(gpu);
                super::kernels::expand_scales(&raw mut c, layer, rows);
                gpu_commit(&raw mut c);
                gpu_sync(gpu);
            }
            for expert in 0..n {
                let (raw, _) =
                    read_planes(expert_span[layer as usize][expert as usize][1], &mut tmp);
                let src = if layer < LAYERS {
                    SCALE_LAYER
                } else {
                    SCALE_STAGE
                };
                let offset =
                    (expert + (layer - LAYERS).max(0) * DRAFT_EXPERTS) as usize * EXPERT_S as usize;
                let actual = &src.as_slice::<u8>()[offset..][..raw.len()];
                if let Some(at) = actual.iter().zip(raw).position(|(x, y)| x != y) {
                    panic!(
                        "full layer {layer} expert {expert} offset {at}: expected {} got {}",
                        raw[at], actual[at]
                    );
                }
                total += raw.len();
            }
        }
        eprintln!("compared {total} raw checkpoint bytes");
        let partial = 46;
        for layer in [0, LAYERS / 2, LAYERS - 1] {
            let mut selected = [false; EXPERTS as usize];
            for r in 0..partial {
                for k in 0..TOPK {
                    let id = (r + k) % EXPERTS;
                    selected[id as usize] = true;
                    *RT.ptr
                        .cast::<c_int>()
                        .add(r as usize * RT_ROW_INTS + k as usize) = id;
                }
            }
            { SCALE_LAYER }.as_slice_mut::<u8>().fill(0);
            let mut c = gpu_begin(gpu);
            super::kernels::expand_scales(&raw mut c, layer, partial);
            gpu_commit(&raw mut c);
            gpu_sync(gpu);
            for (e, &needed) in selected.iter().enumerate() {
                let offset = e * EXPERT_S as usize;
                let expanded = SCALE_LAYER;
                let bytes = &expanded.as_slice::<u8>()[offset..][..EXPERT_S as usize];
                if needed {
                    let (expected, _) = read_planes(expert_span[layer as usize][e][1], &mut tmp);
                    if let Some(at) = bytes.iter().zip(expected).position(|(x, y)| x != y) {
                        panic!(
                            "partial layer {layer} expert {e} offset {at}: expected {} got {}",
                            expected[at], bytes[at]
                        );
                    }
                } else {
                    assert!(bytes.iter().all(|&b| b == 0));
                }
            }
        }
    }
}

/// Runs the same short prompt from an empty state for each weight layout.
///
/// # Safety
/// This test owns the loaded model, active writable state and GPU.
unsafe fn scale_test_logits() -> Vec<u8> {
    let input = [1, 2, 3, 4];
    // SAFETY: Tokens are valid for the entire call and the result holds one vocabulary row.
    unsafe {
        deepseek_zero_state();
        let result = deepseek_forward(input.as_ptr(), input.len() as c_int, 0);
        assert!(!result.is_null());
        let row = core::slice::from_raw_parts(result, VOCAB as usize);
        assert!(row.iter().any(|v| v.is_finite() && *v != 0.0));
        let bytes = f32_as_bytes(row).to_vec();
        eprintln!("scale-test logits SHA-256 {}", sha256_hex(&bytes));
        bytes
    }
}

/// A budget that admits the original store must still work without the packed table.
#[test]
#[ignore = "requires a native MXFP4 checkpoint and Metal"]
fn model_deepseek_scale_fallback() {
    // Covers dense weights, stage pins and a short pass, with too little room for packed scales.
    const FALLBACK_MEMORY_GIB: f64 = 17.0;
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_scale_fallback");
        return;
    };
    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let dir = to_c_string(&checkpoint, "EREMITE_CHECKPOINT");
    let options = deepseek_options(DSPARK_STATE_CTX, 1, 0, 0, None);
    // SAFETY: This test owns the engine, and the checkpoint and options stay live.
    unsafe {
        assert!(load_deepseek(
            dir.as_ptr(),
            &raw const options,
            FALLBACK_MEMORY_GIB,
            DEFAULT_RESERVE_GIB
        ));
        assert!(super::scales::ready());
        assert!(!super::scales::packed());
        assert!(super::scales::SCALE_BANK.obj.is_null());
        assert_eq!(super::state::expert_spans[0], 2);
        let _ = scale_test_logits();
    }
}

/// A resident load preserves the in-memory representation. Eviction must release it,
/// and a fresh load must rebuild it from the original checkpoint bytes.
fn check_weight_reload(checkpoint: &str, experts: Option<&CStr>) {
    use super::scales::{SCALE_BANK, SCALE_LAYER, SCALE_STAGE};
    use super::state::{core_weights, head_q6};
    use crate::engine::expert_store::expert_store_wait_for_all_reads;
    use crate::engine::weights::weight_group_resident_bytes;
    use crate::memory::memory_unload;
    use crate::model::{model_load, model_set_request_running};

    let _lock = CHECKPOINT_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let dir = to_c_string(checkpoint, "EREMITE_CHECKPOINT");
    let options = deepseek_options(DSPARK_STATE_CTX, 1, 0, 0, experts);
    // SAFETY: This process owns the model exclusively and drains all GPU
    // commands and expert transfers before the idle unload.
    unsafe {
        let memory = memory_new();
        expert_store_set_memory(
            memory,
            MemorySettings {
                model_gib: checkpoint_memory_gib(DSPARK_STATE_MEMORY_GIB),
                reserve_gib: env_f64("EREMITE_RESERVE_GIB", DEFAULT_RESERVE_GIB),
                ..MemorySettings::default()
            },
        );
        let model_gpu = open_gpu(memory);
        let model = model_open(memory, model_gpu, dir.as_ptr(), &raw const options);
        assert!(!model.is_null());
        let run = || {
            if experts.is_some() {
                assert!(!head_q6.obj.is_null(), "expected a Q6_K output head");
            } else {
                assert!(super::scales::packed() && super::scales::ready());
                assert!(!SCALE_BANK.obj.is_null() && !SCALE_STAGE.obj.is_null());
            }
            scale_test_logits()
        };
        let before = run();
        assert_ne!(model_load(model, &raw const options), 0);
        assert!(run() == before, "resident load changed the logits");

        gpu_sync(model_gpu);
        expert_store_wait_for_all_reads();
        model_set_request_running(model, 0);
        memory_unload(&raw mut (*model).memory);
        assert_eq!(weight_group_resident_bytes(core_weights), 0);
        assert!(head_q6.obj.is_null());
        if experts.is_none() {
            assert!(!super::scales::ready());
            assert!(
                SCALE_BANK.obj.is_null() && SCALE_STAGE.obj.is_null() && SCALE_LAYER.obj.is_null(),
                "idle unload kept the expert scales resident after releasing the backbone"
            );
        }

        assert_ne!(model_load(model, &raw const options), 0);
        assert!(run() == before, "reloading changed the logits");
    }
}

/// Check the native scale cache across loaded and evicted states.
#[test]
#[ignore = "requires a native MXFP4 checkpoint and Metal"]
fn model_deepseek_scale_reload() {
    let Some(checkpoint) = env_nonempty("EREMITE_CHECKPOINT") else {
        eprintln!("skip: set EREMITE_CHECKPOINT to run model_deepseek_scale_reload");
        return;
    };
    check_weight_reload(&checkpoint, None);
}

/// Check that each fresh Q6_K head is packed exactly once.
#[test]
#[ignore = "requires a DeepSeek checkpoint, Q6_K GGUF head and Metal"]
fn model_deepseek_gguf_head_reload() {
    let (Some(checkpoint), Some(experts)) =
        (env_nonempty("EREMITE_CHECKPOINT"), checkpoint_experts())
    else {
        eprintln!("skip: set EREMITE_CHECKPOINT and EREMITE_EXPERTS for the Q6_K head");
        return;
    };
    check_weight_reload(&checkpoint, Some(&experts));
}

/// Checks verification and rejection against the same serial continuation.
mod boundary {
    use super::super::{
        state::pending_rows,
        types::{KV_SOURCES, LAYER_RATIOS},
    };
    use super::*;

    /// Compares only live bytes. Rewind slots may still hold rejected rows.
    ///
    /// # Safety
    /// The active model must own the layout used by both snapshots.
    unsafe fn assert_live_cache(a: &Tensors, b: &Tensors, end: usize) {
        // SAFETY: The checkpoint test owns the model and both snapshots.
        let (ring, comp, key, pending) = unsafe {
            (
                ring_rows() as usize,
                comp_row_bytes() as usize,
                key_row_bytes() as usize,
                pending_rows() as usize,
            )
        };
        assert_eq!(a.history, b.history);
        let row = HEAD_DIM as usize * BF16_BYTES;
        let window = WINDOW as usize;
        // Draft rings wrap at the window length even when the backbone reserves extra rows.
        for (left, right, capacity) in [(&a.ring, &b.ring, ring), (&a.dring, &b.dring, window)] {
            assert_eq!(left.len(), right.len());
            for (layer, (x, y)) in left.iter().zip(right).enumerate() {
                for pos in end.saturating_sub(window)..end {
                    let start = pos % capacity * row;
                    assert!(
                        x[start..start + row] == y[start..start + row],
                        "window changed at layer {layer}, position {pos}"
                    );
                }
            }
        }
        for layer in KV_SOURCES.map(|l| l as usize) {
            let ratio = LAYER_RATIOS[layer] as usize;
            let rows = end / ratio;
            assert!(
                a.comp[layer][..rows * comp] == b.comp[layer][..rows * comp],
                "compressed rows changed at layer {layer}"
            );
            assert!(
                a.keys[layer][..rows * key] == b.keys[layer][..rows * key],
                "index keys changed at layer {layer}"
            );
            // An unpaired token remains live in both FP32 compressor rings.
            if !end.is_multiple_of(ratio) {
                let bytes = HEAD_DIM as usize * F32_BYTES;
                for half in [0, pending] {
                    let start = (half + (end - 1) % pending) * bytes;
                    let values = start..start + bytes;
                    assert!(
                        a.cstate[layer][values.clone()] == b.cstate[layer][values],
                        "pending compressor row changed at layer {layer}"
                    );
                }
            }
        }
    }

    /// Compares every width with serial sampling, then rejects the final proposal.
    ///
    /// The prefix ends just before a page boundary and the first 2:1 sparse
    /// selection. The sweep also covers the four-row and eight-row kernel cuts.
    #[test]
    #[ignore = "requires the native Flash-1214 checkpoint and Metal"]
    fn model_deepseek_verification_widths() {
        use super::super::types::{FEW, IDX_TOPK};

        let Some(path) = env_nonempty("EREMITE_CHECKPOINT") else {
            eprintln!("skip: set EREMITE_CHECKPOINT for the verification width sweep");
            return;
        };
        let _lock = CHECKPOINT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = to_c_string(&path, "EREMITE_CHECKPOINT");
        let experts = checkpoint_experts();
        let mut options = deepseek_options(
            DRAFT_ROWS_CTX,
            BLOCK,
            PRUNE_WIDE_LOOKUP,
            0,
            experts.as_deref(),
        );
        options.family.deepseek.packed_state_rows = 1;
        let mut pos = 2 * IDX_TOPK - 1;
        let prompt: Vec<_> = (0..pos).collect();
        let mut sampler = Sampler {
            temperature: 1.0,
            top_p: 1.0,
            ..Sampler::default()
        };
        sampler.set_seed(CED_SEED);
        // SAFETY: The lock guards the active model. Each forward completes
        // before the next call can overwrite its logits or cache rows.
        unsafe {
            assert!(load_deepseek(
                dir.as_ptr(),
                &raw const options,
                checkpoint_memory_gib(DRAFT_ROWS_MEMORY_GIB),
                env_f64("EREMITE_RESERVE_GIB", DEFAULT_RESERVE_GIB)
            ));
            let initial = deepseek_forward(prompt.as_ptr(), pos, 0);
            assert!(!initial.is_null());
            let mut next = sample_token(initial, VOCAB, &raw mut sampler);
            for width in 1..=FEW {
                deepseek_save_rewind_point();
                let mut replay = sampler;
                let mut tokens = Vec::with_capacity(width as usize);
                let mut expected = Vec::with_capacity(width as usize * VOCAB as usize);
                let mut last = ptr::null();
                for offset in 0..width {
                    tokens.push(next);
                    last = deepseek_forward(&next, 1, pos + offset);
                    assert!(!last.is_null());
                    let row = core::slice::from_raw_parts(last, VOCAB as usize);
                    assert!(all_finite(row));
                    expected.extend_from_slice(row);
                    next = sample_token(last, VOCAB, &raw mut sampler);
                }
                let serial = take_tensors(last);
                deepseek_restore_rewind_point();
                let verified = deepseek_verify(tokens.as_ptr(), width, pos);
                assert!(!verified.is_null());
                let actual = core::slice::from_raw_parts(verified, expected.len());
                let expected_rows = expected.as_chunks::<{ VOCAB as usize }>().0;
                let actual_rows = actual.as_chunks::<{ VOCAB as usize }>().0;
                for (offset, (a, b)) in expected_rows.iter().zip(actual_rows).enumerate() {
                    assert!(
                        f32_as_bytes(a) == f32_as_bytes(b),
                        "verification changed logits at width {width}, row {offset}"
                    );
                    let drawn = sample_token(b.as_ptr(), VOCAB, &raw mut replay);
                    assert_eq!(drawn, tokens.get(offset + 1).copied().unwrap_or(next));
                }
                assert_eq!(sampler, replay);
                deepseek_accept(tokens.as_ptr(), width, pos);
                let end = pos + width;
                let committed = take_tensors(verified.add(expected.len() - VOCAB as usize));
                assert_live_cache(&serial, &committed, end as usize);

                if width > 1 {
                    // A different last proposal must leave every earlier prediction intact.
                    let keep = width - 1;
                    let correct = tokens[keep as usize];
                    tokens[keep as usize] = (correct + 1) % VOCAB;
                    deepseek_restore_rewind_point();
                    let revised = deepseek_verify(tokens.as_ptr(), width, pos);
                    assert!(!revised.is_null());
                    let first = keep as usize * VOCAB as usize;
                    let prefix = core::slice::from_raw_parts(revised, first);
                    assert!(
                        f32_as_bytes(prefix) == f32_as_bytes(&expected[..first]),
                        "future proposal affected width {width}"
                    );
                    deepseek_accept(tokens.as_ptr(), keep, pos);
                    let corrected = deepseek_forward(&correct, 1, end - 1);
                    assert!(!corrected.is_null());
                    let restored = take_tensors(corrected);
                    assert!(
                        f32_as_bytes(&restored.logits) == f32_as_bytes(&serial.logits),
                        "correction changed logits at width {width}"
                    );
                    assert_live_cache(&serial, &restored, end as usize);
                }
                pos = end;
            }
        }
    }
}
