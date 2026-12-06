//! Public-API engine, DeepSeek, decision, state-file, image, video-turn, and Inkling-2 checkpoint tests.
//!
//! Ports 16 C model tests from `tests/model/`: `engram.c`, `load_room.c`,
//! `cli_decision.c`, `decode_pressure.c`, `memory.c`, `verification_model.c`,
//! `prompt_pressure.c`, `engine.c`, `tokenizer.c`, `engine_decide.c`,
//! `engine_run.c`, `decision_turns.c`, `video_llm_turns.c`, `state_file.c`,
//! `engine_image.c`, and `inkling2.c`.

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use std::fs::{self, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use eremite_core::base::monotonic_seconds;
use eremite_core::engine::expert_store::{
    EXPERT_STORE_RESERVE_GIB_MAX, MemorySettings, expert_store_set_memory,
};
use eremite_core::engine::media::{Media, media_expand_prompt, media_free};
use eremite_core::engine::runtime::{
    EREMITE_ABI, EREMITE_IMAGE_BACKGROUND_TRANSPARENT, EREMITE_IMAGE_ERROR_BYTES,
    EREMITE_IMAGE_JPEG, EREMITE_IMAGE_PNG, EREMITE_IMAGE_STAGE_NONE, EREMITE_VIDEO_VARIANT_FL2VA,
    EremiteConfig, EremiteDeepSeekConfig, EremiteImageInput, EremiteImageLimits,
    EremiteImageRequest, EremiteImageResult, EremiteInkling2Config, EremiteMinimaxH3Config,
    EremiteMinimaxH3VideoConfig, EremiteModel, EremiteProcess, EremiteSnapshot, EremiteState,
    EremiteStats, EremiteStream, EremiteVideoRequest, EremiteVideoResult, eremite_accept,
    eremite_decide, eremite_decode_rows, eremite_draft_choice_free, eremite_draft_choice_new,
    eremite_draft_choice_next_count, eremite_draft_choice_record_pass, eremite_drafts_per_pass,
    eremite_drain, eremite_find_added_token, eremite_generate_image,
    eremite_idle_work_interval_seconds, eremite_image_fit_size, eremite_image_model_limits,
    eremite_image_read_size, eremite_image_result_free, eremite_init, eremite_is_decision_model,
    eremite_is_image_model, eremite_is_loaded, eremite_is_stop_token, eremite_load,
    eremite_lookup_append, eremite_lookup_free, eremite_lookup_new, eremite_lookup_propose,
    eremite_max_rows, eremite_max_verify, eremite_media_close, eremite_media_encode,
    eremite_media_expand, eremite_media_open, eremite_model_tokenizer, eremite_open,
    eremite_prefill, eremite_propose_drafts, eremite_read_memory, eremite_read_stats,
    eremite_refresh_stats, eremite_rewind_margin, eremite_run_streams, eremite_sample,
    eremite_sample_verify_drafts, eremite_sampler_free, eremite_sampler_new,
    eremite_set_memory_limit, eremite_set_request_running, eremite_snapshot_bytes,
    eremite_snapshot_free, eremite_snapshot_restore, eremite_snapshot_take, eremite_state_bytes,
    eremite_state_copy, eremite_state_free, eremite_state_identity, eremite_state_new,
    eremite_stream_cancel, eremite_stream_decide, eremite_stream_decode_rows, eremite_stream_free,
    eremite_stream_generate_image, eremite_stream_generate_video, eremite_stream_image_result,
    eremite_stream_logits, eremite_stream_new, eremite_stream_prefill, eremite_stream_video_result,
    eremite_token_bytes, eremite_token_kind, eremite_tokenize, eremite_unload, eremite_verify,
    eremite_video_result_free, eremite_vocab_size, eremite_wake,
};
use eremite_core::engine::sampling::sample_greedy;
use eremite_core::engine::state_file::{
    ModelOps as StateFileModelOps, snapshot_file_read, snapshot_file_write, state_file_read,
    state_file_read_from, state_file_write,
};
use eremite_core::engine::tokenizer::{
    TokenKind, TokenizeMode, tokenizer_close, tokenizer_encode_bytes, tokenizer_encode_prompt,
    tokenizer_encode_with_added, tokenizer_open, tokenizer_require_added, tokenizer_token_bytes,
    tokenizer_token_kind,
};
use eremite_core::memory::{
    Memory, MemoryAccount, MemoryAdmission, MemoryKind, MemorySlot, memory_account_init,
    memory_admit, memory_new, memory_read_system, memory_ready, memory_reclaim, memory_set_limit,
    memory_set_minimum, memory_slot_init, memory_slot_remove, memory_unload, memory_usage,
};
use eremite_core::model::abi::{
    ModelCounters, ModelOps, ModelPlan, ModelSnapshot, ModelState, STATE_REGIONS_MAX, StateRegion,
    region_row_ptr, region_rows,
};
use eremite_core::model::deepseek::{
    BATCH_ROWS, Engram, VERIFY_DRAFTS, VOCAB, deepseek_accept, deepseek_forward, deepseek_load,
    deepseek_ops, deepseek_propose_drafts, deepseek_restore_rewind_point,
    deepseek_save_rewind_point, deepseek_verify, engram_free, engram_init,
};
use eremite_core::model::{model_load, model_open, model_set_request_running};
use eremite_core::platform::image::{
    image_decode_alpha, image_decode_rgb, image_encode_png, image_encode_png_rgba,
};
use eremite_core::platform::system_memory::system_memory_footprint;
use eremite_core::video::{VideoDecoded, video_decode_mp4_bounded, video_decoded_free};

use crate::common::{
    Checker, argmax_token, buf_cstr_lossy, cli_binary, contains_ci, cstr_lossy, load_deepseek,
    make_test_bmp, one_model, open_gpu, opt_env, opt_env_f64, opt_env_i32, require_env,
    require_env_any, run_isolated_if_parent, run_on_engine_stack, spawn_test_subcase, to_cstring,
    unique_temp_dir, zeroed_options,
};

/// Bytes per GiB used for memory arithmetic and logging.
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Bytes per MiB used for log reporting.
const MIB: f64 = 1024.0 * 1024.0;
/// Standard 64-bit FNV-1a prime multiplier.
const FNV_PRIME: u64 = 1_099_511_628_211;
/// Standard 64-bit FNV-1a offset basis used for logit hashing.
const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;
/// Initial hash value matching `tests/model/engram.c`'s reference digest.
const ENGRAM_DIGEST_INIT: u64 = 1_469_598_103_934_665_603;
/// Expected Engram layout digest for DeepSeek V4.1 Flash.
const ENGRAM_EXPECTED_DIGEST: u64 = 0x2566_2602_af90_df34;
/// Byte length of one SHA-256 saved-state identity digest.
const STATE_IDENTITY_BYTES: usize = 32;
/// Environment variables checked for a decision model (`d1-2B`) checkpoint directory.
const DECISION_MODEL_ENVS: &[&str] = &[
    "EREMITE_DECISION_MODEL",
    "EREMITE_LFM3_MODEL",
    "EREMITE_D1_CHECKPOINT",
];
/// Environment variables checked for the MiniMax-H3-Image DiT checkpoint.
const IMAGE_DIT_ENVS: &[&str] = &["EREMITE_MINIMAX_H3_DIT", "EREMITE_MINIMAX_H3_IMAGE_DIT"];
/// Environment variables checked for the MiniMax-H3-Image VAE checkpoint.
const IMAGE_VAE_ENVS: &[&str] = &["EREMITE_MINIMAX_H3_VAE", "EREMITE_MINIMAX_H3_IMAGE_VAE"];
/// Child sentinel env var for `model_engine` unpacked state identity subprocess.
const ENGINE_CHILD_ENV: &str = "EREMITE_TEST_ENGINE_CHILD";
/// Prefix printed by the `model_engine` subprocess carrying 64 lowercase hex chars.
const ENGINE_IDENTITY_PREFIX: &str = "EREMITE_IDENTITY:";
/// Child sentinel env var for `model_engine_decide` state refusal subprocess.
const ENGINE_DECIDE_CHILD_ENV: &str = "EREMITE_TEST_ENGINE_DECIDE_CHILD";

/// Short JSON state and yes-or-no question tokens shared by `engine_decide` and `decision_turns`.
const D1_SHORT_TOKENS: [i32; 89] = [
    124894, 124899, 5922, 207, 2718, 229, 496, 99489, 6380, 827, 360, 496, 6929, 6380, 496, 16308,
    52966, 278, 48505, 7285, 1917, 229, 10016, 229, 496, 3166, 6380, 827, 360, 496, 16414, 273,
    6380, 19843, 733, 229, 3255, 920, 733, 229, 3255, 22, 29, 207, 360, 40439, 360, 496, 37507,
    6380, 2846, 920, 360, 496, 14700, 6380, 3495, 207, 229, 1130, 64024, 63509, 833, 29088, 278,
    29936, 7986, 267, 48505, 7285, 7450, 467, 278, 2064, 64929, 57922, 415, 18171, 432, 794, 1049,
    22, 124900, 207, 124899, 63514, 207, 124901, 124902,
];
/// Leading state rows in [`D1_SHORT_TOKENS`].
const D1_SHORT_STATE: c_int = 63;
/// Answer token IDs (`yes`, `Yes`, `no`, `No`, `NO`).
const D1_YES_NO_IDS: [i32; 5] = [11683, 12447, 2243, 4547, 19598];
/// Reference FP32 logits for [`D1_SHORT_TOKENS`] at row 88.
const D1_SHORT_REF: [f64; 5] = [8.003815, 10.504749, 5.083753, 7.219336, 1.851632];
/// Maximum BF16 drift allowed on [`D1_SHORT_TOKENS`].
const D1_SHORT_BOUND: f64 = 0.0619;

/// Returns `true` when `name` is set to `"1"`, `"true"`, or `"yes"` (ASCII case-insensitive).
fn env_flag(name: &str) -> bool {
    opt_env(name).is_some_and(|v| {
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
    })
}

/// Folds raw bytes into a 64-bit FNV-1a accumulator using wrapping multiplication.
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Hashes a slice of FP32 logits by their native byte representation.
fn hash_logits_slice(logits: &[f32]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &v in logits {
        hash = fnv1a_update(hash, &v.to_ne_bytes());
    }
    hash
}

/// Returns `true` when two FP32 slices have identical IEEE-754 bit patterns.
fn floats_bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Returns the count of positions where `a` or `b` is non-finite or differs in raw bits.
fn count_different_logits(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|&(x, y)| !x.is_finite() || !y.is_finite() || x.to_bits() != y.to_bits())
        .count()
}

/// Returns the maximum absolute difference between two equal-length FP32 slices.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Sets the expert store reserve to `bytes` above the currently available system memory.
///
/// # Safety
/// `memory` must point to a live [`Memory`] controller.
unsafe fn raise_reserve(memory: *mut Memory, bytes: u64) {
    let mut available: u64 = 0;
    // SAFETY: Caller provides a valid `Memory` pointer.
    unsafe {
        memory_read_system(memory, &raw mut available);
        let gib = ((available as f64) + (bytes as f64)) / GIB;
        expert_store_set_memory(
            memory,
            MemorySettings {
                reserve_gib: gib,
                ..MemorySettings::default()
            },
        );
    }
}

/// Returns `true` when `logits` is non-null and all `vocab` entries are finite.
///
/// # Safety
/// When non-null, `logits` must point to at least `vocab` readable `f32` values.
unsafe fn all_finite_ptr(logits: *const f32, vocab: c_int) -> bool {
    if logits.is_null() || vocab <= 0 {
        return false;
    }
    // SAFETY: Caller guarantees `logits` has `vocab` readable entries when non-null.
    unsafe { core::slice::from_raw_parts(logits, vocab as usize) }
        .iter()
        .all(|v| v.is_finite())
}

/// Parses a 64-character hexadecimal string into a 32-byte digest.
fn parse_hex_32(hex: &str) -> Option<[u8; STATE_IDENTITY_BYTES]> {
    let bytes = hex.trim().as_bytes();
    if bytes.len() != STATE_IDENTITY_BYTES * 2 {
        return None;
    }
    let mut out = [0u8; STATE_IDENTITY_BYTES];
    for (dst, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        let s = core::str::from_utf8(pair).ok()?;
        *dst = u8::from_str_radix(s, 16).ok()?;
    }
    Some(out)
}

/// RAII temporary directory removed recursively on drop.
struct TempDirGuard {
    /// Owned temporary directory path.
    path: PathBuf,
}

impl TempDirGuard {
    /// Creates a unique temporary directory with the given prefix.
    fn new(prefix: &str) -> Self {
        Self {
            path: unique_temp_dir(prefix),
        }
    }

    /// Returns the directory path.
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Tests Engram's table layout digest on a DeepSeek V4.1 Flash checkpoint.
///
/// Ports `tests/model/engram.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
#[test]
#[ignore = "requires local checkpoint"]
fn model_engram() {
    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    let mut checks = Checker::new();
    let c_dir = to_cstring(&checkpoint);
    let mut layout = Engram::zeroed();

    // SAFETY: `engram_init` populates `layout` and `engram_free` releases `layout.map`.
    let hash = unsafe {
        engram_init(&raw mut layout, c_dir.as_ptr());
        let mut h = ENGRAM_DIGEST_INIT;
        for v in layout.multipliers {
            h = fnv1a_update(h, &v.to_ne_bytes());
        }
        for v in layout.primes {
            h = fnv1a_update(h, &v.to_ne_bytes());
        }
        for v in layout.offsets {
            h = fnv1a_update(h, &v.to_ne_bytes());
        }
        h = fnv1a_update(h, &layout.pad.to_ne_bytes());
        h = fnv1a_update(h, &layout.count.to_ne_bytes());
        let map_slice = core::slice::from_raw_parts(layout.map, layout.count.max(0) as usize);
        for &entry in map_slice {
            h = fnv1a_update(h, &entry.to_ne_bytes());
        }
        engram_free(&raw mut layout);
        h
    };
    println!("digest {hash:016x}");
    checks.check(
        hash == ENGRAM_EXPECTED_DIGEST,
        "the layout matches the reference table",
    );
    checks.finish();
}

/// Tests that `deepseek_load` fails gracefully when reserve leaves no room, then loads with room.
///
/// Ports `tests/model/load_room.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
/// Optional env var: `EREMITE_EXPERTS` (GGUF routed experts path).
#[test]
#[ignore = "requires local checkpoint"]
fn model_load_room() {
    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_load_room") {
        return;
    }
    let experts = opt_env("EREMITE_EXPERTS");
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);
        let c_experts = experts.as_deref().map(to_cstring);
        let mut options = zeroed_options();
        options.ctx = 4096;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;
        options.family.deepseek.experts = c_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        let account = Box::into_raw(Box::new(MemoryAccount::default()));
        let work = Box::into_raw(Box::new(MemorySlot::default()));

        // SAFETY: `account` and `work` live at stable heap addresses while the model is loaded.
        unsafe {
            let memory = memory_new();
            expert_store_set_memory(
                memory,
                MemorySettings {
                    model_gib: 0.0,
                    reserve_gib: f64::from(EXPERT_STORE_RESERVE_GIB_MAX),
                    ..MemorySettings::default()
                },
            );
            let gpu = open_gpu(memory);
            memory_account_init(memory, account, c_dir.as_ptr(), u64::MAX);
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
            checks.check(
                deepseek_load(gpu, work, c_dir.as_ptr(), &raw const options) == 0,
                "a load that finds no room fails, and the program goes on",
            );
            expert_store_set_memory(memory, MemorySettings::default());
            checks.check(
                deepseek_load(gpu, work, c_dir.as_ptr(), &raw const options) != 0,
                "the model loads once there is room",
            );
        }
        checks.finish();
    });
}

/// Tests that the `eremite` CLI refuses a decision model checkpoint cleanly with exit code 1.
///
/// Ports `tests/model/cli_decision.c`.
///
/// Required env var: `EREMITE_DECISION_MODEL` (or `EREMITE_LFM3_MODEL`, `EREMITE_D1_CHECKPOINT`).
/// Optional env var: `EREMITE_CLI` (overrides resolved `eremite` executable path).
#[test]
#[ignore = "requires local checkpoint"]
fn model_cli_decision() {
    let Some(checkpoint) = require_env_any(DECISION_MODEL_ENVS) else {
        return;
    };
    let cli = cli_binary();
    let output = Command::new(&cli)
        .args(["-m", &checkpoint, "--raw", "-p", "hi"])
        .output()
        .unwrap_or_else(|err| panic!("failed to run {}: {err}", cli.display()));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut checks = Checker::new();
    checks.check(
        output.status.code() == Some(1),
        "the command line ends with status 1, without a crash",
    );
    checks.check(
        stderr.contains("decision model"),
        "its message says that the checkpoint is a decision model's",
    );
    checks.finish();
}

/// Decodes one batched step for `model_decode_pressure` and advances `tokens` and `positions`.
///
/// # Safety
/// `ops` must provide a valid `decode_rows` callback, and every entry in `states` must be live.
unsafe fn decode_pressure_step<const N: usize>(
    ops: &ModelOps,
    vocab: c_int,
    states: &[*mut ModelState; N],
    tokens: &mut [c_int; N],
    positions: &mut [c_int; N],
) -> *const f32 {
    // SAFETY: Caller supplies live states and matching `vocab`.
    unsafe {
        let decode_rows = ops.decode_rows.expect("decode_rows");
        let rows = decode_rows(
            states.as_ptr(),
            tokens.as_ptr(),
            positions.as_ptr(),
            N as c_int,
        );
        if !rows.is_null() {
            for r in 0..N {
                tokens[r] = sample_greedy(rows.add(r * (vocab as usize)), vocab);
                positions[r] += 1;
            }
        }
        rows
    }
}

/// Tests that batched decoding yields expert cache slots under memory reserve pressure.
///
/// Ports `tests/model/decode_pressure.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
/// Optional env var: `EREMITE_EXPERTS` (GGUF routed experts path).
#[test]
#[ignore = "requires local checkpoint"]
fn model_decode_pressure() {
    /// Concurrent states decoded in each pressure step.
    const ROWS: usize = 4;
    /// Warm-up decoding steps before raising the reserve.
    const STEPS: usize = 8;

    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_decode_pressure") {
        return;
    }
    let experts = opt_env("EREMITE_EXPERTS");
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);
        let c_experts = experts.as_deref().map(to_cstring);
        let mut options = zeroed_options();
        options.ctx = 4096;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;
        options.family.deepseek.experts = c_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        // SAFETY: Runs batched decoding steps on a loaded checkpoint via `ModelOps`.
        unsafe {
            let memory = memory_new();
            expert_store_set_memory(memory, MemorySettings::default());
            let gpu = open_gpu(memory);
            let model = model_open(memory, gpu, c_dir.as_ptr(), &raw const options);
            checks.check(!model.is_null(), "the model loads");
            if model.is_null() {
                checks.finish();
                return;
            }
            let ops = &*(*model).ops;
            let state_new = ops.state_new.expect("state_new");
            let prefill = ops.prefill.expect("prefill");
            let read_counters = ops.read_counters.expect("read_counters");
            let vocab = (ops.vocab_size.expect("vocab_size"))();

            let tokenizer = tokenizer_open(c_dir.as_ptr(), ptr::null());
            let mut states = [ptr::null_mut::<ModelState>(); ROWS];
            let mut tokens = [0 as c_int; ROWS];
            let mut positions = [0 as c_int; ROWS];
            for r in 0..ROWS {
                let prompt = to_cstring(&format!("[{r}] Count from 1 to 100."));
                let mut ids = [0 as c_int; 64];
                let n = tokenizer_encode_with_added(
                    tokenizer,
                    prompt.as_ptr(),
                    ids.as_mut_ptr(),
                    ids.len() as c_int,
                );
                states[r] = state_new();
                let logits = prefill(
                    states[r],
                    ids.as_ptr(),
                    n,
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                tokens[r] = sample_greedy(logits, vocab);
                positions[r] = n;
            }

            for _ in 0..STEPS {
                let _ = decode_pressure_step(ops, vocab, &states, &mut tokens, &mut positions);
            }
            let mut full = ModelCounters::default();
            let mut small = ModelCounters::default();
            let mut last = ModelCounters::default();
            read_counters(&raw mut full);
            let layer_experts = (full.experts_per_row as u64) / (full.routed_layers as u64);
            let staying = 3 * 2 * (ROWS as u64) * layer_experts * full.slot_bytes;
            checks.check(
                full.cache_bytes > staying,
                "the cache holds more than stays",
            );
            raise_reserve(memory, full.cache_bytes.saturating_sub(staying));
            checks.check(
                !decode_pressure_step(ops, vocab, &states, &mut tokens, &mut positions).is_null(),
                "a step decodes while the cache gives slots back",
            );
            read_counters(&raw mut small);

            raise_reserve(memory, full.cache_bytes);
            let rows = decode_pressure_step(ops, vocab, &states, &mut tokens, &mut positions);
            let finite = all_finite_ptr(rows, (ROWS as c_int) * vocab);
            checks.check(finite, "a step after one that used every slot decodes");
            read_counters(&raw mut last);
            println!(
                "the cache held {:.2} GiB in {} slots, then {:.2} GiB in {}, then {:.2} GiB in {}",
                (full.cache_bytes as f64) / GIB,
                full.cache_slots,
                (small.cache_bytes as f64) / GIB,
                small.cache_slots,
                (last.cache_bytes as f64) / GIB,
                last.cache_slots
            );
            checks.check(
                small.cache_bytes < full.cache_bytes,
                "the cache gave slots back",
            );
            tokenizer_close(tokenizer);
        }
        checks.finish();
    });
}

/// Tests dense weight eviction for a competing model and bit-exact reload while keeping a state.
///
/// Ports `tests/model/memory.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
/// Optional env var: `EREMITE_MEMORY_GIB` (default `24.0`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_memory() {
    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_memory") {
        return;
    }
    let memory_gib = opt_env_f64("EREMITE_MEMORY_GIB", 24.0);
    let _guard = one_model();
    run_on_engine_stack(move || {
        let c_dir = to_cstring(&checkpoint);
        let mut options = zeroed_options();
        options.ctx = 4096;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;

        // SAFETY: Drives `Memory`, `Model`, and eviction admission on this dedicated thread.
        unsafe {
            let memory = memory_new();
            memory_set_limit(memory, (memory_gib * GIB) as u64);
            let gpu = open_gpu(memory);
            let model = model_open(memory, gpu, c_dir.as_ptr(), &raw const options);
            assert!(!model.is_null(), "memory model check failed: model loaded");
            let ops = &*(*model).ops;
            let dense_weight_slot = ops
                .dense_weight_slot
                .expect("memory model check failed: dense_weight_slot");
            let state_new = ops.state_new.expect("state_new");
            let state_free = ops.state_free.expect("state_free");
            let prefill = ops.prefill.expect("prefill");
            let decode_rows = ops.decode_rows.expect("decode_rows");
            let snapshot_take = ops.snapshot_take.expect("snapshot_take");
            let snapshot_restore = ops.snapshot_restore.expect("snapshot_restore");
            let snapshot_free = ops.snapshot_free.expect("snapshot_free");
            let set_history = ops.set_history.expect("set_history");
            let vocab = (ops.vocab_size.expect("vocab_size"))();
            let vocab_usize = vocab as usize;

            let state = state_new();
            assert!((*model).memory.state_bytes > 0, "state_bytes > 0");
            let tokenizer = tokenizer_open(c_dir.as_ptr(), ptr::null());
            let mut tokens = [0 as c_int; 128];
            let n = tokenizer_encode_with_added(
                tokenizer,
                c"Describe a blue triangle in one sentence.".as_ptr(),
                tokens.as_mut_ptr(),
                tokens.len() as c_int,
            );
            let prefill_logits = prefill(
                state,
                tokens.as_ptr(),
                n,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            assert!(!prefill_logits.is_null(), "prefill succeeded");
            if let Some(read_plan) = ops.read_last_plan {
                let mut plan = ModelPlan::default();
                read_plan(&raw mut plan);
                println!("prefill chunks: {} for {n} input tokens", plan.chunks);
            }
            let prefill_slice = core::slice::from_raw_parts(prefill_logits, vocab_usize);
            assert!(
                prefill_slice.iter().all(|v| v.is_finite()),
                "all prefill logits are finite"
            );
            let token = sample_greedy(prefill_logits, vocab);
            let position = n;
            let snapshot = snapshot_take(state, n, ptr::null());
            let row = decode_rows(&raw const state, &raw const token, &raw const position, 1);
            let expected = core::slice::from_raw_parts(row, vocab_usize).to_vec();
            snapshot_restore(state, snapshot);
            set_history(state, tokens.as_ptr(), n);

            let weights = dense_weight_slot();
            let state_bytes = (*model).memory.state_bytes;
            let weight_bytes = (*weights).bytes;
            let mut competitor = MemoryAccount::default();
            let mut competing_weights = MemorySlot::default();
            memory_account_init(
                memory,
                &raw mut competitor,
                c"synthetic competing model".as_ptr(),
                0,
            );
            memory_slot_init(
                &raw mut competing_weights,
                &raw mut competitor,
                MemoryKind::Model,
                ptr::null_mut(),
                c"dense weights".as_ptr(),
                None,
                ptr::null_mut(),
            );
            let usage = memory_usage(memory);
            let fixed = usage.allocated - (*model).memory.bytes
                + (*model).work.payload
                + (*model).memory.state_bytes;
            let amount = usage.limit - fixed;
            let request = [&raw mut competing_weights];
            assert_eq!(
                memory_admit(
                    request.as_ptr(),
                    &raw const amount,
                    1,
                    MemoryAdmission::Required
                ),
                0,
                "pinned dense weights must refuse competing admission"
            );
            assert_ne!(
                memory_ready(weights),
                0,
                "weights remain ready while pinned"
            );

            model_set_request_running(model, 0);
            let footprint_before = system_memory_footprint();
            assert_ne!(
                memory_admit(
                    request.as_ptr(),
                    &raw const amount,
                    1,
                    MemoryAdmission::Required
                ),
                0,
                "idle dense weights must evict for competing admission"
            );
            assert!(
                memory_ready(weights) == 0 && (*weights).payload == 0,
                "weights cleared on eviction"
            );
            assert_eq!(
                (*model).memory.state_bytes,
                state_bytes,
                "state bytes preserved across weight eviction"
            );

            let retained = footprint_before
                .saturating_sub(weight_bytes)
                .saturating_add(1u64 << 30);
            let mut footprint_after = system_memory_footprint();
            while footprint_after > retained {
                footprint_after = system_memory_footprint();
            }
            println!(
                "process footprint around eviction: {:.3} -> {:.3} GiB",
                (footprint_before as f64) / GIB,
                (footprint_after as f64) / GIB
            );
            assert!(footprint_after <= retained, "process footprint dropped");

            memory_slot_remove(&raw mut competing_weights);
            assert_ne!(model_load(model, &raw const options), 0, "model reloads");
            model_set_request_running(model, 1);
            assert!(
                memory_ready(weights) != 0 && (*model).memory.state_bytes == state_bytes,
                "weights ready again and state retained"
            );
            let reloaded = decode_rows(&raw const state, &raw const token, &raw const position, 1);
            assert!(
                !reloaded.is_null()
                    && floats_bit_equal(
                        core::slice::from_raw_parts(reloaded, vocab_usize),
                        &expected
                    ),
                "reloaded logits identical bit for bit"
            );
            println!(
                "weight reload: all {vocab} logits identical; {:.3} GiB weights evicted together; {:.3} GiB state retained",
                (weight_bytes as f64) / GIB,
                (state_bytes as f64) / GIB
            );
            snapshot_free(snapshot);
            state_free(state);
            tokenizer_close(tokenizer);
        }
    });
}

/// Tests a 16-row DeepSeek verify pass and rollback against sequential single-token decode.
///
/// Ports `tests/model/verification_model.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
/// Optional env vars:
/// - `EREMITE_EXPERTS`: GGUF routed experts path.
/// - `EREMITE_VERIFY_LONG`: set to `1` for the 16,521-token long context (`ctx = 32768`).
/// - `EREMITE_VERIFY_DRAFT`: set to `1` to check 2-stage MTP draft parity too.
#[test]
#[ignore = "requires local checkpoint"]
fn model_verification_model() {
    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_verification_model") {
        return;
    }
    let experts = opt_env("EREMITE_EXPERTS");
    let longer = env_flag("EREMITE_VERIFY_LONG");
    let with_draft = env_flag("EREMITE_VERIFY_DRAFT");
    let _guard = one_model();

    run_on_engine_stack(move || {
        let c_dir = to_cstring(&checkpoint);
        let c_experts = experts.as_deref().map(to_cstring);
        let mut model_memory_gib = 20.0;
        let model_reserve_gib = 4.0;
        let mut options = zeroed_options();
        options.ctx = if longer { 32_768 } else { 2048 };
        options.lookup = VERIFY_DRAFTS;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;
        if with_draft {
            options.draft = 2;
            model_memory_gib += 6.0;
        }
        options.family.deepseek.experts = c_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        let vocab = VOCAB as usize;
        let verify_drafts = VERIFY_DRAFTS as usize;
        let total_rows = verify_drafts + 2;

        // SAFETY: Loads DeepSeek and compares `deepseek_verify`/`deepseek_accept` against `deepseek_forward`.
        let failed = unsafe {
            let tk = tokenizer_open(c_dir.as_ptr(), deepseek_ops.media_token);
            let mut seed = [0 as c_int; 128];
            let n: usize = if longer { 16_521 } else { 257 };
            let length = tokenizer_encode_with_added(
                tk,
                c" Review the queue, keep duplicate jobs, and preserve cancellation order.\n"
                    .as_ptr(),
                seed.as_mut_ptr(),
                seed.len() as c_int,
            );
            assert!(length > 0, "empty sample prompt");
            let length_usize = length as usize;
            let tokens: Vec<c_int> = (0..n).map(|i| seed[i % length_usize]).collect();
            assert_ne!(
                load_deepseek(
                    c_dir.as_ptr(),
                    &raw const options,
                    model_memory_gib,
                    model_reserve_gib
                ),
                0,
                "the model does not fit in {model_memory_gib} GiB of model memory"
            );

            let mut rows = vec![0 as c_int; total_rows];
            rows[0] = sample_greedy(deepseek_forward(tokens.as_ptr(), n as c_int, 0), VOCAB);
            for (i, slot) in rows.iter_mut().enumerate().skip(1) {
                *slot = seed[(i * 7) % length_usize];
            }

            deepseek_save_rewind_point();
            let mut reference = vec![0.0f32; total_rows * vocab];
            let mut draft_reference = vec![[0 as c_int; 2]; total_rows];
            for r in 0..total_rows {
                if options.draft != 0 {
                    deepseek_propose_drafts(
                        rows[r],
                        (n + r) as c_int,
                        draft_reference[r].as_mut_ptr(),
                        2,
                    );
                }
                let fwd = deepseek_forward(rows[r..].as_ptr(), 1, (n + r) as c_int);
                reference[r * vocab..(r + 1) * vocab]
                    .copy_from_slice(core::slice::from_raw_parts(fwd, vocab));
            }

            deepseek_restore_rewind_point();
            let got = deepseek_verify(rows.as_ptr(), VERIFY_DRAFTS + 1, n as c_int);
            let mut any_failed = false;
            for r in 0..=verify_drafts {
                let got_row = core::slice::from_raw_parts(got.add(r * vocab), vocab);
                let ref_row = &reference[r * vocab..(r + 1) * vocab];
                let different = count_different_logits(got_row, ref_row);
                println!("{{\"verify_row\":{r},\"different_logits\":{different}}}");
                any_failed |= different != 0;
            }

            let kept_cases = [1usize, 2, 6, 15, 16];
            for kept in kept_cases {
                let mut drafts = [0 as c_int; 2];
                let mut draft_diff = 0i32;
                deepseek_restore_rewind_point();
                let _ = deepseek_verify(rows.as_ptr(), VERIFY_DRAFTS + 1, n as c_int);
                deepseek_accept(rows.as_ptr(), kept as c_int, n as c_int);
                if options.draft != 0 {
                    deepseek_propose_drafts(
                        rows[kept],
                        (n + kept) as c_int,
                        drafts.as_mut_ptr(),
                        2,
                    );
                    draft_diff = i32::from(drafts != draft_reference[kept]);
                }
                let after = deepseek_forward(rows[kept..].as_ptr(), 1, (n + kept) as c_int);
                let after_row = core::slice::from_raw_parts(after, vocab);
                let ref_row = &reference[kept * vocab..(kept + 1) * vocab];
                let different = count_different_logits(after_row, ref_row);
                println!(
                    "{{\"rollback_kept\":{kept},\"different_logits\":{different},\"different_drafts\":{draft_diff}}}"
                );
                any_failed |= different != 0 || draft_diff != 0;
            }
            tokenizer_close(tk);
            any_failed
        };
        assert!(
            !failed,
            "verification logits or drafts differed from sequential decode"
        );
    });
}

/// Tests prefill chunk sizing and state refusal when kept states compete under reserve pressure.
///
/// Ports `tests/model/prompt_pressure.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
/// Optional env var: `EREMITE_EXPERTS` (GGUF routed experts path).
#[test]
#[ignore = "requires local checkpoint"]
fn model_prompt_pressure() {
    /// Tokens stored in each kept state.
    const KEPT_TOKENS: usize = 64;
    /// Maximum number of states kept resident.
    const MOST_KEPT: usize = 128;
    /// Expert cache slots left resident after reclaim.
    const STAYING_SLOTS: u64 = 20;
    /// Short prompt length tested after reclaim.
    const SHORT_TOKENS: c_int = 8;
    /// Rows of a chunk whose minimum kept states would otherwise mask.
    const COVERED_ROWS: u64 = 4;

    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_prompt_pressure") {
        return;
    }
    let experts = opt_env("EREMITE_EXPERTS");
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);
        let c_experts = experts.as_deref().map(to_cstring);
        let mut options = zeroed_options();
        options.ctx = 4096;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;
        options.family.deepseek.experts = c_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        // SAFETY: Runs `model_open`, prefills states, adjusts reserve/reclaim, and checks refusal.
        unsafe {
            let memory = memory_new();
            expert_store_set_memory(memory, MemorySettings::default());
            let gpu = open_gpu(memory);
            let model = model_open(memory, gpu, c_dir.as_ptr(), &raw const options);
            checks.check(!model.is_null(), "the model loads");
            if model.is_null() {
                checks.finish();
                return;
            }
            let ops = &*(*model).ops;
            let state_new = ops.state_new.expect("state_new");
            let state_bytes_fn = ops.state_bytes.expect("state_bytes");
            let prefill = ops.prefill.expect("prefill");
            let read_counters = ops.read_counters.expect("read_counters");
            let set_running = ops.set_request_running.expect("set_request_running");
            let vocab = (ops.vocab_size.expect("vocab_size"))();

            let tokenizer = tokenizer_open(c_dir.as_ptr(), ptr::null());
            let mut line = [0 as c_int; 64];
            let n = tokenizer_encode_with_added(
                tokenizer,
                c"The river runs past the old mill. ".as_ptr(),
                line.as_mut_ptr(),
                line.len() as c_int,
            ) as usize;
            let mut ids = [0 as c_int; KEPT_TOKENS];
            for (i, slot) in ids.iter_mut().enumerate() {
                *slot = line[i % n];
            }

            let mut loaded = ModelCounters::default();
            read_counters(&raw mut loaded);
            let layer_experts = (loaded.experts_per_row as u64) / (loaded.routed_layers as u64);
            let staying = STAYING_SLOTS * loaded.slot_bytes;
            let covered = 2 * COVERED_ROWS * layer_experts * loaded.slot_bytes;
            let state_bytes = state_bytes_fn(ptr::null(), KEPT_TOKENS as c_int) as u64;
            let raw_kept = ((covered.saturating_sub(staying)) / state_bytes) as usize + 1;
            checks.check(
                COVERED_ROWS * layer_experts > STAYING_SLOTS && raw_kept <= MOST_KEPT,
                "a few kept states cover the minimum of a chunk that needs more slots than stay",
            );
            let kept_count = raw_kept.min(MOST_KEPT);
            let mut prefilled = true;
            for _ in 0..kept_count {
                let s = state_new();
                let logits = prefill(
                    s,
                    ids.as_ptr(),
                    KEPT_TOKENS as c_int,
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                prefilled &= all_finite_ptr(logits, vocab);
            }
            checks.check(prefilled, "the kept states' prompts prefill");

            let mut full = ModelCounters::default();
            let mut small = ModelCounters::default();
            read_counters(&raw mut full);
            let next = state_new();
            checks.check(!next.is_null(), "a new state fits while memory is free");

            set_running(0);
            memory_set_minimum(&raw mut (*model).memory, 0, MemoryAdmission::Required);
            let drop_bytes = full.cache_bytes.saturating_sub(staying);
            raise_reserve(memory, drop_bytes);
            memory_reclaim(memory, drop_bytes);
            set_running(1);
            read_counters(&raw mut small);
            println!(
                "{kept_count} kept states of {:.3} GiB; the cache held {} slots, then {}",
                (state_bytes as f64) / GIB,
                full.cache_slots,
                small.cache_slots
            );
            let short_logits = prefill(
                next,
                ids.as_ptr(),
                SHORT_TOKENS,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            checks.check(
                all_finite_ptr(short_logits, vocab),
                "a short prompt prefills beside the kept states with few slots",
            );

            raise_reserve(memory, full.cache_bytes);
            checks.check(
                state_new().is_null(),
                "a new state that does not fit is refused, and the program goes on",
            );

            expert_store_set_memory(memory, MemorySettings::default());
            let after = state_new();
            let after_ok = !after.is_null()
                && all_finite_ptr(
                    prefill(
                        after,
                        ids.as_ptr(),
                        SHORT_TOKENS,
                        0,
                        0,
                        -1,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null(),
                    ),
                    vocab,
                );
            checks.check(
                after_ok,
                "a state and its prompt fit once the reserve is back",
            );
            tokenizer_close(tokenizer);
        }
        checks.finish();
    });
}

/// Tests the public `eremite_*` interface on a DeepSeek checkpoint without loading weights.
///
/// Spawns an isolated re-exec child process (without POSIX process forking) to verify that
/// `unpacked_state_rows = 1` yields a different saved-state identity digest.
///
/// Ports `tests/model/engine.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
#[test]
#[ignore = "requires local checkpoint"]
fn model_engine() {
    if opt_env(ENGINE_CHILD_ENV).is_some() {
        let Some(checkpoint) = opt_env("EREMITE_CHECKPOINT") else {
            std::process::exit(1);
        };
        let c_dir = to_cstring(&checkpoint);
        run_on_engine_stack(move || {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                ..EremiteProcess::default()
            };
            let unpacked = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 4096,
                lookup: 15,
                deepseek: EremiteDeepSeekConfig {
                    draft: 2,
                    unpacked_state_rows: 1,
                    ..EremiteDeepSeekConfig::default()
                },
                ..EremiteConfig::default()
            };
            let mut ident = [0u8; STATE_IDENTITY_BYTES];
            // SAFETY: Isolated child process initializes the engine once and queries identity.
            let ok = unsafe {
                if eremite_init(&raw const proc_cfg) == 0 {
                    let p = eremite_open(&raw const unpacked);
                    if !p.is_null() {
                        eremite_state_identity(p, ident.as_mut_ptr());
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if !ok {
                std::process::exit(1);
            }
            print!("{ENGINE_IDENTITY_PREFIX}");
            for byte in ident {
                print!("{byte:02x}");
            }
            println!();
        });
        return;
    }

    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_engine") {
        return;
    }
    let _guard = one_model();

    let child_out = spawn_test_subcase(
        "engine_llm::model_engine",
        &[(ENGINE_CHILD_ENV, "1"), ("EREMITE_CHECKPOINT", &checkpoint)],
    );
    let child_stdout = String::from_utf8_lossy(&child_out.stdout);
    let unpacked_identity = child_out
        .status
        .success()
        .then(|| {
            child_stdout
                .lines()
                .find_map(|line| line.strip_prefix(ENGINE_IDENTITY_PREFIX))
                .and_then(parse_hex_32)
        })
        .flatten();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);

        // SAFETY: Exercises `eremite_*` initialization, validation, tokenizer, sampler, lookup, and stats.
        unsafe {
            let bad_proc = EremiteProcess {
                abi: EREMITE_ABI + 1,
                ..EremiteProcess::default()
            };
            checks.check(
                eremite_init(&raw const bad_proc) == -1,
                "a process of another ABI is refused",
            );
            checks.check(
                eremite_idle_work_interval_seconds().to_bits() == 0.0f64.to_bits(),
                "the idle work has no interval before the process starts",
            );
            let good_proc = EremiteProcess {
                abi: EREMITE_ABI,
                available_memory_reading_interval_seconds: 2.5,
                ..EremiteProcess::default()
            };
            checks.check(
                eremite_init(&raw const good_proc) == 0,
                "the process starts",
            );
            checks.check(
                eremite_idle_work_interval_seconds().to_bits() == 2.5f64.to_bits(),
                "the idle work runs once per available-memory reading interval",
            );
            let again_proc = EremiteProcess {
                abi: EREMITE_ABI,
                ..EremiteProcess::default()
            };
            checks.check(
                eremite_init(&raw const again_proc) == -1,
                "a second start is refused",
            );

            let base_cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 4096,
                ..EremiteConfig::default()
            };
            let bad = [
                EremiteConfig { ctx: 0, ..base_cfg },
                EremiteConfig {
                    deepseek: EremiteDeepSeekConfig {
                        draft: 6,
                        ..EremiteDeepSeekConfig::default()
                    },
                    ..base_cfg
                },
                EremiteConfig {
                    lookup: 16,
                    ..base_cfg
                },
                EremiteConfig {
                    deepseek: EremiteDeepSeekConfig {
                        ced: 100,
                        ..EremiteDeepSeekConfig::default()
                    },
                    ..base_cfg
                },
                EremiteConfig {
                    memory_gb: -1.0,
                    ..base_cfg
                },
                EremiteConfig {
                    abi: EREMITE_ABI + 1,
                    ..base_cfg
                },
            ];
            let mut refused = 0usize;
            for cfg in &bad {
                if eremite_open(ptr::from_ref(cfg)).is_null() {
                    refused += 1;
                }
            }
            checks.check(
                refused == 6,
                "a context of 0, 6 drafts, 16 lookups, a CED of 100, a memory limit below 0 and another ABI are refused",
            );

            let valid = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 4096,
                lookup: 15,
                deepseek: EremiteDeepSeekConfig {
                    draft: 2,
                    ..EremiteDeepSeekConfig::default()
                },
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const valid);
            checks.check(!m.is_null(), "a valid configuration registers the model");
            checks.check(
                eremite_open(&raw const valid).is_null(),
                "a second model of the same family is refused",
            );
            checks.check(
                !m.is_null() && eremite_is_loaded(m) == 0,
                "a registered model is not loaded",
            );
            if m.is_null() {
                checks.finish();
                return;
            }
            checks.check(
                eremite_vocab_size(m) == VOCAB
                    && eremite_max_rows(m) == BATCH_ROWS
                    && eremite_max_verify(m) == VERIFY_DRAFTS + 1
                    && eremite_drafts_per_pass(m) == 2,
                "the model's limits are known before it loads",
            );

            let t = eremite_model_tokenizer(m);
            let mut ids = [0i32; 64];
            let text = b"Hello, world";
            let n = eremite_tokenize(
                t,
                text.as_ptr().cast::<c_char>(),
                text.len(),
                0,
                ids.as_mut_ptr(),
                ids.len() as c_int,
            );
            let mut back = Vec::new();
            for &id in &ids[..n.max(0) as usize] {
                let mut len: usize = 0;
                let piece = eremite_token_bytes(t, id, &raw mut len);
                if !piece.is_null() && len > 0 {
                    back.extend_from_slice(core::slice::from_raw_parts(piece.cast::<u8>(), len));
                }
            }
            checks.check(
                n > 0 && back.as_slice() == text,
                "a text's pieces spell it again",
            );
            checks.check(
                eremite_tokenize(
                    t,
                    text.as_ptr().cast::<c_char>(),
                    text.len(),
                    0,
                    ids.as_mut_ptr(),
                    1,
                ) == -1,
                "a text with more tokens than places gives -1",
            );
            let bos = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
            let bos_id = eremite_find_added_token(t, bos.as_ptr().cast::<c_char>(), bos.len());
            checks.check(
                bos_id >= 0 && eremite_token_kind(t, bos_id) > 0,
                "the beginning of a sentence is an added token",
            );
            let mark = [0xffu8];
            checks.check(
                eremite_tokenize(
                    t,
                    mark.as_ptr().cast::<c_char>(),
                    mark.len(),
                    2,
                    ids.as_mut_ptr(),
                    ids.len() as c_int,
                ) == 1
                    && ids[0] == 129_264,
                "an image's place in a rendered prompt is the image token",
            );

            checks.check(
                eremite_sampler_new(-1.0, 1.0, 0, 0, 1).is_null()
                    && eremite_sampler_new(1.0, 1.5, 0, 0, 1).is_null()
                    && eremite_sampler_new(1.0, 1.0, -1, 0, 1).is_null(),
                "a negative temperature, a top-p above 1 and a negative top-k are refused",
            );
            let greedy = eremite_sampler_new(0.0, 1.0, 0, 0, 1);
            let mut logits = vec![0.0f32; 129_280];
            logits[1234] = 5.0;
            checks.check(
                !greedy.is_null() && eremite_sample(m, logits.as_ptr(), greedy) == 1234,
                "a greedy sampler takes the highest logit",
            );
            eremite_sampler_free(greedy);

            let mut pattern = [0i32; 20];
            for (i, slot) in pattern.iter_mut().enumerate() {
                *slot = 1000 + (i as i32) * 7;
            }
            let mut history = [0i32; 40];
            for (i, slot) in history.iter_mut().enumerate() {
                *slot = pattern[i % pattern.len()];
            }
            let mut drafts = [0i32; 15];
            let lookup = eremite_lookup_new(1024);
            let appended =
                !lookup.is_null() && eremite_lookup_append(lookup, history.as_ptr(), 40) != 0;
            let proposed = if appended {
                eremite_lookup_propose(lookup, 15, drafts.as_mut_ptr())
            } else {
                0
            };
            checks.check(
                proposed > 0 && drafts[0] == pattern[0],
                "a context lookup proposes what followed the last tokens before",
            );
            eremite_lookup_free(lookup);

            let choice = eremite_draft_choice_new();
            let count = eremite_draft_choice_next_count(choice, 2);
            eremite_draft_choice_record_pass(choice, count, count, 0.01);
            checks.check(
                (0..=2).contains(&count),
                "the draft-count chooser picks 0 to the most drafts",
            );
            eremite_draft_choice_free(choice);

            let mut first = [0u8; STATE_IDENTITY_BYTES];
            let mut second = [0u8; STATE_IDENTITY_BYTES];
            let zero = [0u8; STATE_IDENTITY_BYTES];
            eremite_state_identity(m, first.as_mut_ptr());
            eremite_state_identity(m, second.as_mut_ptr());
            checks.check(
                first == second && first != zero,
                "a saved state's identity is known and stable",
            );
            checks.check(
                unpacked_identity.is_some_and(|other| other != zero && other != first),
                "packed state rows give another identity",
            );

            eremite_refresh_stats();
            let mut s = EremiteStats::default();
            eremite_read_stats(m, &raw mut s);
            checks.check(
                s.total > 0 && s.gpu_limit == i64::MAX && s.decode_rows == 0,
                "before the GPU starts, the statistics hold the system's memory and no work",
            );
        }
        checks.finish();
    });
}

/// One reference tokenization case ported from `tests/model/tokenizer.c`.
struct TokenizerCase<'a> {
    /// Raw byte piece (may contain embedded NULs).
    piece: &'a [u8],
    /// Number of times `piece` repeats to form the input text.
    repeat: usize,
    /// Reference token ID slice.
    ids: &'a [c_int],
    /// Number of times `ids` repeats in the expected output.
    id_repeat: usize,
    /// When `true`, decoded token pieces must concatenate back to the exact input bytes.
    spells_text: bool,
    /// When `true`, the text must encode to a single non-regular added/special token.
    is_added: bool,
}

impl<'a> TokenizerCase<'a> {
    /// Builds a single-occurrence text case.
    const fn text(piece: &'a [u8], ids: &'a [c_int]) -> Self {
        Self {
            piece,
            repeat: 1,
            ids,
            id_repeat: 1,
            spells_text: false,
            is_added: false,
        }
    }

    /// Builds a repeated-piece case with repeated expected IDs.
    const fn repeat(piece: &'a [u8], repeat: usize, ids: &'a [c_int], id_repeat: usize) -> Self {
        Self {
            piece,
            repeat,
            ids,
            id_repeat,
            spells_text: false,
            is_added: false,
        }
    }

    /// Marks that decoded token bytes must spell the input exactly.
    const fn with_roundtrip(mut self) -> Self {
        self.spells_text = true;
        self
    }

    /// Marks that the case must match one added token.
    const fn with_added(mut self) -> Self {
        self.is_added = true;
        self
    }
}

/// Tests DeepSeek V4.1 Flash's tokenizer against 48 reference token ID sequences.
///
/// Ports `tests/model/tokenizer.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
#[test]
#[ignore = "requires local checkpoint"]
fn model_tokenizer() {
    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    let cases: &[TokenizerCase<'static>] = &[
        TokenizerCase::text(b"", &[]),
        TokenizerCase::text(b"Hello, world!", &[19923, 14, 2058, 3]),
        TokenizerCase::text(
            b"I'm I'M she'll we've it'd isn't",
            &[43, 4571, 342, 125845, 1225, 5922, 579, 5270, 436, 7485, 7367, 1664],
        ),
        TokenizerCase::text(
            b"print(\"hello\")\n    return 42\n",
            &[3098, 1698, 33310, 5225, 361, 1354, 223, 3180, 201],
        ),
        TokenizerCase::text(
            b"1234567890 1.25 -4e+10",
            &[6895, 18009, 25744, 18, 223, 19, 16, 1069, 565, 22, 71, 13, 553],
        ),
        TokenizerCase::text(
            "\u{4e2d}\u{6587}\u{6d4b}\u{8bd5} \u{65e5}\u{672c}\u{8a9e} \u{d55c}\u{ad6d}\u{c5b4} \u{0627}\u{0644}\u{0639}\u{0631}\u{0628}\u{064a}\u{0629} \u{0939}\u{093f}\u{0928}\u{094d}\u{0926}\u{0940}".as_bytes(),
            &[21134, 10251, 223, 88768, 51345, 9227, 55595, 17278, 112789, 8714],
        ),
        TokenizerCase::text(
            "Caf\u{00e9} e\u{0301} \u{00c5} A\u{030a} \u{212b} \u{d55c}\u{1100}\u{1173}\u{11af}".as_bytes(),
            &[
                37, 2797, 619, 312, 17793, 28000, 334, 139, 235, 14508, 107, 17382, 91669, 225,
                160, 230, 114, 77738, 110,
            ],
        ),
        TokenizerCase::text(
            "a\u{0323}\u{0301} \u{0301}mark combining\u{034f}".as_bytes(),
            &[67, 100819, 17793, 223, 17793, 7747, 26179, 140, 240],
        ),
        TokenizerCase::text(
            "\u{1f642}\u{1f680} \u{1f469}\u{1f3fd}\u{200d}\u{1f4bb} \u{1f1fa}\u{1f1f8}".as_bytes(),
            &[
                80300, 227, 74287, 225, 52780, 105, 40965, 124, 46088, 23903, 122, 77579, 121,
                43754, 119,
            ],
        ),
        TokenizerCase::text(
            b"\r\n\t  \n\n\r end\t",
            &[204, 201, 200, 6776, 204, 1522, 200],
        ),
        TokenizerCase::text(b" \t x  y\n  ", &[49293, 1527, 223, 383, 201, 262]),
        TokenizerCase::text(
            "\x00\x01\x7f\u{0085}\u{00a0}\u{2028}\u{2029}".as_bytes(),
            &[191, 192, 224, 129, 230, 2162, 300, 104, 300, 105],
        ),
        TokenizerCase::text(
            b"<|im_start|>user\nhi<|im_end|>\n",
            &[30, 94, 328, 37864, 94, 32, 5265, 201, 6366, 30, 94, 328, 42616, 94, 1018],
        ),
        TokenizerCase::text(
            b"<think>reason</think><tool_call>{}</tool_call>",
            &[128821, 86512, 128822, 30, 72461, 112042, 31923, 24568, 72461, 112042, 32],
        ),
        TokenizerCase::text(
            b"<|im_start|><|im_start|>",
            &[30, 94, 328, 37864, 94, 5451, 94, 328, 37864, 94, 32],
        ),
        TokenizerCase::text(b"  <|im_end|>  ", &[223, 818, 94, 328, 42616, 94, 32, 262]),
        TokenizerCase::text(
            b"a<|endoftext|>b",
            &[67, 30, 94, 523, 2154, 2067, 94, 32, 68],
        ),
        TokenizerCase::text(
            b"<tool_response>done</tool_response>",
            &[30, 72461, 64469, 32, 44629, 1718, 72461, 64469, 32],
        ),
        TokenizerCase::text(
            "\u{2200}x\u{2208}\u{211d}: x\u{00b2} \u{2265} 0. \u{00b1}\u{221e} \u{2260} NaN".as_bytes(),
            &[
                78728, 90, 20954, 119659, 28, 1527, 1628, 24985, 223, 18, 16, 10663, 24219, 63014,
                81409,
            ],
        ),
        TokenizerCase::text(
            "\u{10400}\u{10428} \u{13080} \u{20000} \u{a66e} \u{16a0}".as_bytes(),
            &[
                120577, 241, 225, 120577, 241, 104, 86387, 244, 227, 225, 86387, 257, 225, 225,
                2297, 250, 109, 8751, 251, 257,
            ],
        ),
        TokenizerCase::repeat(b"a", 512, &[89086], 64),
        TokenizerCase::repeat(b" ", 512, &[69933], 4),
        TokenizerCase::repeat("\u{1f916}".as_bytes(), 100, &[62377, 247], 100),
        TokenizerCase::repeat(b"\n", 256, &[93614], 16),
        TokenizerCase::text(
            "\r\x00? a2\u{0323}c-1\r".as_bytes(),
            &[204, 191, 33, 260, 20, 100819, 69, 15, 19, 204],
        ),
        TokenizerCase::text("2\u{00a0}\ra//".as_bytes(), &[20, 2162, 204, 67, 835]),
        TokenizerCase::text(
            "\u{0301}\x00\u{4e2d}\n\u{0085}".as_bytes(),
            &[17793, 191, 525, 201, 129, 230],
        ),
        TokenizerCase::text("3\u{2028}".as_bytes(), &[21, 300, 104]),
        TokenizerCase::text("X\u{00e9}\r\t\u{00e9}".as_bytes(), &[58, 619, 204, 200, 619]),
        TokenizerCase::text("\u{20b9}\n".as_bytes(), &[94296, 201]),
        TokenizerCase::text(
            "a\u{0345}b \u{0345} 1\u{0345}!".as_bytes(),
            &[67, 140, 230, 68, 223, 140, 230, 223, 19, 140, 230, 3],
        ),
        TokenizerCase::text(
            "a\u{05b0}b \u{05b0} 1\u{05b0}!".as_bytes(),
            &[67, 18906, 68, 223, 18906, 223, 19, 18906, 3],
        ),
        TokenizerCase::text(
            "a\u{0661}b \u{0661} 1\u{0661}!".as_bytes(),
            &[67, 63468, 68, 223, 63468, 223, 19, 63468, 3],
        ),
        TokenizerCase::text(
            "a\u{00b2}b \u{00b2} 1\u{00b2}!".as_bytes(),
            &[67, 1628, 68, 223, 1628, 223, 19, 1628, 3],
        ),
        TokenizerCase::text(
            "a\u{2160}b \u{2160} 1\u{2160}!".as_bytes(),
            &[67, 61151, 68, 223, 61151, 223, 19, 61151, 3],
        ),
        TokenizerCase::text(
            "a\u{200c}b \u{200c} 1\u{200c}!".as_bytes(),
            &[67, 300, 237, 68, 223, 300, 237, 223, 19, 300, 237, 3],
        ),
        TokenizerCase::text(
            "a\u{2060}b \u{2060} 1\u{2060}!".as_bytes(),
            &[67, 15371, 257, 68, 223, 15371, 257, 223, 19, 15371, 257, 3],
        ),
        TokenizerCase::text(
            "a\u{202f}b \u{202f} 1\u{202f}!".as_bytes(),
            &[67, 300, 110, 68, 663, 110, 223, 19, 300, 110, 3],
        ),
        TokenizerCase::text(
            "a\u{3000}b \u{3000} 1\u{3000}!".as_bytes(),
            &[67, 18524, 68, 223, 18524, 223, 19, 18524, 3],
        ),
        TokenizerCase::text(
            "a\u{1c89}b \u{1c89} 1\u{1c89}!".as_bytes(),
            &[67, 160, 113, 234, 68, 8751, 113, 234, 223, 19, 160, 113, 234, 3],
        ),
        TokenizerCase::text(
            "a\u{1e4d0}b \u{1e4d0} 1\u{1e4d0}!".as_bytes(),
            &[
                67, 175, 255, 244, 241, 68, 86387, 255, 244, 241, 223, 19, 175, 255, 244, 241, 3,
            ],
        ),
        TokenizerCase::text(
            "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>".as_bytes(),
            &[0],
        )
        .with_roundtrip()
        .with_added(),
        TokenizerCase::text(
            "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>".as_bytes(),
            &[1],
        )
        .with_roundtrip()
        .with_added(),
        TokenizerCase::text("<\u{ff5c}\u{2581}pad\u{2581}\u{ff5c}>".as_bytes(), &[2])
            .with_roundtrip()
            .with_added(),
        TokenizerCase::text("\u{ff5c}DSML\u{ff5c}".as_bytes(), &[128825])
            .with_roundtrip()
            .with_added(),
        TokenizerCase::text(
            " Review the queue. \u{6587}\u{4ef6} 12345.\n".as_bytes(),
            &[6820, 270, 18505, 16, 223, 5791, 223, 6895, 1883, 603],
        )
        .with_roundtrip(),
        TokenizerCase::repeat("\u{4e2d}".as_bytes(), 400, &[525], 400).with_roundtrip(),
        TokenizerCase::repeat(
            b"thequickbrownfoxjumpsoverthelazydog",
            40,
            &[1805, 69582, 68, 4775, 47971, 76, 3798, 821, 432, 72016, 1521, 2628, 520],
            40,
        )
        .with_roundtrip(),
    ];

    let mut checks = Checker::new();
    let c_dir = to_cstring(&checkpoint);
    // SAFETY: Opens tokenizer on `checkpoint`, runs read-only encodes, and closes it.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), ptr::null());
        let mut failed = 0usize;
        for (idx, case) in cases.iter().enumerate() {
            let length = case.piece.len() * case.repeat;
            let mut text = Vec::with_capacity(length);
            for _ in 0..case.repeat {
                text.extend_from_slice(case.piece);
            }
            let mut got = vec![0 as c_int; length.max(1)];
            let n = tokenizer_encode_bytes(
                tk,
                text.as_ptr().cast::<c_char>(),
                length,
                TokenizeMode::Added as c_int,
                got.as_mut_ptr(),
                length as c_int,
            );
            let expected = (case.ids.len() * case.id_repeat) as c_int;
            let mut same = n == expected;
            if same && !case.ids.is_empty() {
                for (i, &id) in got[..n as usize].iter().enumerate() {
                    if id != case.ids[i % case.ids.len()] {
                        same = false;
                        break;
                    }
                }
            }
            if case.spells_text && same {
                let mut offset = 0usize;
                for &id in &got[..n as usize] {
                    let mut bytes: c_int = 0;
                    let piece = tokenizer_token_bytes(tk, id, &raw mut bytes);
                    let blen = bytes.max(0) as usize;
                    if offset + blen > length
                        || core::slice::from_raw_parts(piece.cast::<u8>(), blen)
                            != &text[offset..offset + blen]
                    {
                        same = false;
                        break;
                    }
                    offset += blen;
                }
                same &= offset == length;
            }
            if case.is_added {
                same &= n == 1 && tokenizer_token_kind(tk, got[0]) != TokenKind::Regular;
            }
            if !same {
                failed += 1;
                println!("case {idx} ({length} bytes): {n} ids, the reference's {expected}");
            }
        }
        println!("{} of {} cases match", cases.len() - failed, cases.len());
        checks.check(failed == 0, "every case's ids match the reference's");
        tokenizer_close(tk);
    }
    checks.finish();
}

/// One multimodal decision reference case for `model_engine_decide`.
struct DecideImageCase<'a> {
    /// Human-readable description printed in logs.
    what: &'a str,
    /// Unexpanded prompt tokens holding `<|image|>` placeholders.
    tokens: &'a [i32],
    /// `(width, height)` pairs of synthetic BMP images matching the placeholders.
    sizes: &'a [(usize, usize)],
    /// Expected expanded token length.
    expanded: c_int,
    /// State token count after expansion.
    state: c_int,
    /// Exclusive end indices for each question span.
    ends: &'a [i32],
    /// Row indices where answer token logits are sampled.
    rows: &'a [i32],
    /// Answer token IDs sampled at `rows`.
    ids: &'a [i32],
    /// Reference FP32 logits.
    logits: &'a [f64],
    /// Maximum allowed absolute logit difference.
    bound: f64,
}

/// Tests `d1-2B` through the public `eremite_*` decision API (text, streams, images, state refusal).
///
/// Spawns an isolated re-exec child process (without POSIX process forking) to verify
/// `eremite_state_new` exits with status 1 on a decision model.
///
/// Ports `tests/model/engine_decide.c`.
///
/// Required env var: `EREMITE_DECISION_MODEL` (or `EREMITE_LFM3_MODEL`, `EREMITE_D1_CHECKPOINT`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_engine_decide() {
    /// `<|im_end|>` token ID in LFM3's tokenizer.
    const TURN_END: i32 = 124_900;
    /// Maximum expanded token length for the image decision cases.
    const MOST_EXPANDED: usize = 256;
    /// Unexpanded prompt with one 400x208 image and three questions.
    const CARD_TOKENS: [i32; 114] = [
        124894, 124899, 5922, 207, 125009, 125030, 125010, 41, 1426, 4559, 34, 3599, 376, 11775,
        309, 267, 5322, 10590, 6542, 20242, 64673, 63509, 833, 4439, 278, 7628, 8286, 6542, 64929,
        57922, 415, 18171, 432, 794, 1049, 22, 124900, 207, 124899, 63514, 207, 124901, 124902,
        63509, 833, 28327, 3599, 355, 31211, 462, 278, 1583, 8527, 64929, 13314, 833, 41, 2959,
        207, 42, 4752, 207, 43, 6542, 8, 57922, 415, 278, 7331, 4713, 1049, 22, 124900, 207,
        124899, 63514, 207, 124901, 124902, 63509, 833, 3522, 34880, 355, 278, 7628, 64929, 24,
        37787, 207, 25, 15175, 207, 26, 9398, 8, 57922, 415, 267, 2936, 19763, 229, 24, 21, 26,
        1049, 22, 124900, 207, 124899, 63514, 207, 124901, 124902,
    ];
    /// Unexpanded prompt with a 200x150 image followed by a 400x208 image.
    const TWO_IMAGE_TOKENS: [i32; 37] = [
        124894, 124899, 5922, 207, 125009, 125030, 125010, 125009, 125030, 125010, 15279, 1426,
        13092, 64673, 63509, 833, 17464, 278, 1046, 11333, 278, 1542, 64929, 57922, 415, 18171,
        432, 794, 1049, 22, 124900, 207, 124899, 63514, 207, 124901, 124902,
    ];

    if let Some(child_checkpoint) = opt_env(ENGINE_DECIDE_CHILD_ENV) {
        let c_dir = to_cstring(&child_checkpoint);
        run_on_engine_stack(move || {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                ..EremiteProcess::default()
            };
            let cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 128_000,
                ..EremiteConfig::default()
            };
            // SAFETY: Isolated child process expects `eremite_state_new` to exit with code 1.
            unsafe {
                if eremite_init(&raw const proc_cfg) != 0 {
                    std::process::exit(2);
                }
                let m = eremite_open(&raw const cfg);
                if m.is_null() {
                    std::process::exit(3);
                }
                let _ = eremite_state_new(m);
                std::process::exit(0);
            }
        });
        return;
    }

    let Some(checkpoint) = require_env_any(DECISION_MODEL_ENVS) else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_engine_decide") {
        return;
    }
    let _guard = one_model();

    let image_cases = [
        DecideImageCase {
            what: "one image and three questions",
            tokens: &CARD_TOKENS,
            sizes: &[(400, 208)],
            expanded: 185,
            state: 94,
            ends: &[114, 150, 185],
            rows: &[
                113, 113, 113, 113, 113, 149, 149, 149, 149, 149, 149, 184, 184, 184,
            ],
            ids: &[
                11683, 12447, 2243, 4547, 19598, 41, 334, 42, 378, 43, 340, 24, 25, 26,
            ],
            logits: &[
                2.908662, 7.315761, 5.763090, 10.504194, 3.416532, 13.300821, 8.844008, 7.259619,
                2.441981, 8.001862, 3.481334, 6.407514, 7.811986, 12.584948,
            ],
            bound: 0.0583,
        },
        DecideImageCase {
            what: "two images in turn",
            tokens: &TWO_IMAGE_TOKENS,
            sizes: &[(200, 150), (400, 208)],
            expanded: 177,
            state: 156,
            ends: &[177],
            rows: &[176, 176, 176, 176, 176],
            ids: &[11683, 12447, 2243, 4547, 19598],
            logits: &[6.193096, 10.140717, 4.268310, 8.358241, 2.249351],
            bound: 0.1082,
        },
    ];

    let checkpoint_for_child = checkpoint.clone();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);

        // SAFETY: Runs decision API checks directly and via `eremite_run_streams`.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                ..EremiteProcess::default()
            };
            checks.check(eremite_init(&raw const proc_cfg) == 0, "the process starts");

            let base_cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 4096,
                ..EremiteConfig::default()
            };
            let bad = [
                EremiteConfig {
                    deepseek: EremiteDeepSeekConfig {
                        draft: 1,
                        ..EremiteDeepSeekConfig::default()
                    },
                    ..base_cfg
                },
                EremiteConfig {
                    lookup: 3,
                    ..base_cfg
                },
                EremiteConfig {
                    deepseek: EremiteDeepSeekConfig {
                        ced: 128,
                        ..EremiteDeepSeekConfig::default()
                    },
                    ..base_cfg
                },
                EremiteConfig {
                    deepseek: EremiteDeepSeekConfig {
                        unpacked_state_rows: 1,
                        ..EremiteDeepSeekConfig::default()
                    },
                    ..base_cfg
                },
            ];
            let mut refused = 0usize;
            for cfg in &bad {
                if eremite_open(ptr::from_ref(cfg)).is_null() {
                    refused += 1;
                }
            }
            checks.check(
                refused == 4,
                "a decision model refuses drafts, lookup, ced and packed state rows",
            );

            let open_cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 128_000,
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const open_cfg);
            checks.check(
                !m.is_null() && eremite_is_decision_model(m) != 0,
                "d1-2B opens as a decision model",
            );
            if m.is_null() {
                checks.finish();
                return;
            }
            checks.check(
                eremite_max_rows(m) == 0
                    && eremite_max_verify(m) == 0
                    && eremite_drafts_per_pass(m) == 0
                    && eremite_rewind_margin(m) == 0
                    && eremite_vocab_size(m) == 128_000
                    && eremite_is_stop_token(m, TURN_END) == 0,
                "its decoding limits are 0, its vocabulary 128,000 tokens, and no token ends a reply",
            );
            checks.check(
                eremite_load(m) != 0 && eremite_is_loaded(m) != 0,
                "it loads",
            );

            let rows_len = D1_SHORT_TOKENS.len() as c_int;
            let row_indices = [rows_len - 1; D1_YES_NO_IDS.len()];
            let question_ends = [rows_len];
            let direct = eremite_decide(
                m,
                D1_SHORT_TOKENS.as_ptr(),
                rows_len,
                D1_SHORT_STATE,
                question_ends.as_ptr(),
                1,
                row_indices.as_ptr(),
                D1_YES_NO_IDS.as_ptr(),
                D1_YES_NO_IDS.len() as c_int,
                ptr::null(),
            );
            checks.check(!direct.is_null(), "a decision runs");
            if direct.is_null() {
                checks.finish();
                return;
            }
            let first = core::slice::from_raw_parts(direct, D1_YES_NO_IDS.len()).to_vec();
            let diff = first
                .iter()
                .zip(D1_SHORT_REF)
                .map(|(&got, expected)| (f64::from(got) - expected).abs())
                .fold(0.0f64, f64::max);
            println!("the logits differ from FP32 by {diff:.4}");
            checks.check(
                diff <= D1_SHORT_BOUND,
                "its logits are as close to FP32 as LiquidAI's BF16 run",
            );

            let stream = eremite_stream_new(m);
            eremite_stream_decide(
                stream,
                D1_SHORT_TOKENS.as_ptr(),
                rows_len,
                D1_SHORT_STATE,
                question_ends.as_ptr(),
                1,
                row_indices.as_ptr(),
                D1_YES_NO_IDS.as_ptr(),
                D1_YES_NO_IDS.len() as c_int,
                ptr::null(),
            );
            let finished = eremite_run_streams(&raw const stream, 1);
            let streamed = eremite_stream_logits(stream);
            checks.check(
                finished == 0
                    && !streamed.is_null()
                    && floats_bit_equal(
                        core::slice::from_raw_parts(streamed, D1_YES_NO_IDS.len()),
                        &first,
                    ),
                "the same decision on a stream gives the same bits",
            );
            eremite_stream_free(stream);

            let mut stats = EremiteStats::default();
            eremite_read_stats(m, &raw mut stats);
            checks.check(
                stats.prefill_rows == (2 * D1_SHORT_TOKENS.len()) as u64
                    && stats.dense_bytes > 0
                    && stats.required_bytes > stats.dense_bytes,
                "the counters count both decisions' rows, the weights, and the memory a full block's pass needs",
            );

            for case in &image_cases {
                println!("{}:", case.what);
                let bmps: Vec<Vec<u8>> = case
                    .sizes
                    .iter()
                    .map(|&(w, h)| make_test_bmp(w, h))
                    .collect();
                let ptrs: Vec<*const u8> = bmps.iter().map(Vec::as_ptr).collect();
                let lens: Vec<usize> = bmps.iter().map(Vec::len).collect();
                let mut message = [0 as c_char; 256];
                let media = eremite_media_open(
                    m,
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    case.sizes.len() as c_int,
                    message.as_mut_ptr(),
                    message.len(),
                );
                checks.check(!media.is_null(), "its images open");
                if media.is_null() {
                    continue;
                }
                let mut expanded = [0i32; MOST_EXPANDED];
                let n = eremite_media_expand(
                    media,
                    case.tokens.as_ptr(),
                    case.tokens.len() as c_int,
                    expanded.as_mut_ptr(),
                    MOST_EXPANDED as c_int,
                );
                checks.check(
                    n == case.expanded,
                    "each image's place takes a row for each square of its patches",
                );
                checks.check(
                    eremite_media_encode(media, 0) == case.sizes.len() as c_int,
                    "its images are encoded",
                );
                let direct_img = if n == case.expanded {
                    eremite_decide(
                        m,
                        expanded.as_ptr(),
                        n,
                        case.state,
                        case.ends.as_ptr(),
                        case.ends.len() as c_int,
                        case.rows.as_ptr(),
                        case.ids.as_ptr(),
                        case.ids.len() as c_int,
                        media,
                    )
                } else {
                    ptr::null()
                };
                checks.check(!direct_img.is_null(), "its decision runs");
                if !direct_img.is_null() {
                    let count = case.ids.len();
                    let got_first = core::slice::from_raw_parts(direct_img, count).to_vec();
                    let img_diff = got_first
                        .iter()
                        .zip(case.logits)
                        .map(|(&g, &e)| (f64::from(g) - e).abs())
                        .fold(0.0f64, f64::max);
                    println!("the logits differ from FP32 by {img_diff:.4}");
                    checks.check(
                        img_diff <= case.bound,
                        "its logits are as close to FP32 as LiquidAI's BF16 run",
                    );
                    let sx = eremite_stream_new(m);
                    eremite_stream_decide(
                        sx,
                        expanded.as_ptr(),
                        n,
                        case.state,
                        case.ends.as_ptr(),
                        case.ends.len() as c_int,
                        case.rows.as_ptr(),
                        case.ids.as_ptr(),
                        count as c_int,
                        media,
                    );
                    let sfin = eremite_run_streams(&raw const sx, 1);
                    let slog = eremite_stream_logits(sx);
                    checks.check(
                        sfin == 0
                            && !slog.is_null()
                            && floats_bit_equal(
                                core::slice::from_raw_parts(slog, count),
                                &got_first,
                            ),
                        "the same decision on a stream gives the same bits",
                    );
                    eremite_stream_free(sx);
                }
                eremite_media_close(media);
            }
        }

        let child = spawn_test_subcase(
            "engine_llm::model_engine_decide",
            &[(ENGINE_DECIDE_CHILD_ENV, &checkpoint_for_child)],
        );
        checks.check(
            child.status.code() == Some(1),
            "asking a decision model for a state ends the program with a message",
        );
        checks.finish();
    });
}

/// Tests concurrent stream execution, wake cancellation, layer-granularity preemption, and stats.
///
/// Ports `tests/model/engine_run.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
/// Optional env var: `EREMITE_EXPERTS` (GGUF routed experts path).
#[test]
#[ignore = "requires local checkpoint"]
fn model_engine_run() {
    /// Tokens decoded after each prompt on the initial paired streams.
    const DECODE_STEPS: usize = 4;
    /// Number of interleaved streams.
    const STREAMS: usize = 2;
    /// Model context and long prefill length in tokens.
    const CONTEXT: usize = 4096;
    /// Engine thread state index for active pass execution.
    const THREAD_PASS: usize = 1;
    /// Prompts run on the two streams.
    const PROMPTS: [&str; STREAMS] = [
        "Write a short story about a lighthouse keeper.",
        "Explain in two sentences why the sky is blue.",
    ];

    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_engine_run") {
        return;
    }
    let experts = opt_env("EREMITE_EXPERTS");
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);
        let c_experts = experts.as_deref().map(to_cstring);

        // SAFETY: Runs all `eremite_*` direct and stream calls on this dedicated engine thread.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                memory_gb: 40.0,
                reserve_gb: 4.0,
                ..EremiteProcess::default()
            };
            checks.check(eremite_init(&raw const proc_cfg) == 0, "the process starts");

            let cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: CONTEXT as c_int,
                deepseek: EremiteDeepSeekConfig {
                    experts: c_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    ..EremiteDeepSeekConfig::default()
                },
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const cfg);
            checks.check(
                !m.is_null() && eremite_load(m) != 0 && eremite_is_loaded(m) != 0,
                "the model loads",
            );
            if m.is_null() || eremite_is_loaded(m) == 0 {
                checks.finish();
                return;
            }
            let vocab = eremite_vocab_size(m) as usize;
            let tk = eremite_model_tokenizer(m);

            // Direct baseline calls for both prompts.
            let mut tokens = [[0i32; 256]; STREAMS];
            let mut n = [0 as c_int; STREAMS];
            let mut expected: [Vec<f32>; STREAMS] = [Vec::new(), Vec::new()];
            for k in 0..STREAMS {
                n[k] = eremite_tokenize(
                    tk,
                    PROMPTS[k].as_ptr().cast::<c_char>(),
                    PROMPTS[k].len(),
                    0,
                    tokens[k].as_mut_ptr(),
                    256,
                );
                let mut rows_buf = vec![0.0f32; (DECODE_STEPS + 1) * vocab];
                let mut s = eremite_state_new(m);
                let mut logits = eremite_prefill(
                    m,
                    s,
                    tokens[k].as_ptr(),
                    n[k],
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                assert!(!logits.is_null(), "direct prefill did not fit in memory");
                rows_buf[..vocab].copy_from_slice(core::slice::from_raw_parts(logits, vocab));
                for i in 0..DECODE_STEPS {
                    let token = argmax_token(core::slice::from_raw_parts(logits, vocab));
                    let pos = n[k] + (i as c_int);
                    logits =
                        eremite_decode_rows(m, &raw mut s, &raw const token, &raw const pos, 1);
                    assert!(!logits.is_null(), "direct decode did not fit in memory");
                    rows_buf[(i + 1) * vocab..(i + 2) * vocab]
                        .copy_from_slice(core::slice::from_raw_parts(logits, vocab));
                }
                eremite_state_free(m, s);
                expected[k] = rows_buf;
            }

            // Same calls run together in two streams.
            let mut streams = [ptr::null_mut::<EremiteStream>(); STREAMS];
            let mut states = [ptr::null_mut::<EremiteState>(); STREAMS];
            let mut step = [0usize; STREAMS];
            for k in 0..STREAMS {
                streams[k] = eremite_stream_new(m);
                states[k] = eremite_state_new(m);
                eremite_stream_prefill(
                    streams[k],
                    states[k],
                    tokens[k].as_ptr(),
                    n[k],
                    0,
                    0,
                    -1,
                    ptr::null(),
                );
            }
            eremite_wake();
            checks.check(
                eremite_run_streams(streams.as_ptr(), STREAMS as c_int) == -1,
                "after a wake, the next run returns -1 before a call finishes",
            );

            let mut different = 0usize;
            let mut calls = 0usize;
            let mut left = STREAMS;
            while left > 0 {
                let k_raw = eremite_run_streams(streams.as_ptr(), STREAMS as c_int);
                assert!(
                    k_raw >= 0,
                    "a run returned -1 with calls posted and no wake"
                );
                let k = k_raw as usize;
                let logits = eremite_stream_logits(streams[k]);
                let want = &expected[k][step[k] * vocab..(step[k] + 1) * vocab];
                if logits.is_null()
                    || !floats_bit_equal(core::slice::from_raw_parts(logits, vocab), want)
                {
                    different += 1;
                }
                calls += 1;
                if step[k] == DECODE_STEPS {
                    left -= 1;
                    continue;
                }
                let token = argmax_token(core::slice::from_raw_parts(logits, vocab));
                let pos = n[k] + (step[k] as c_int);
                step[k] += 1;
                eremite_stream_decode_rows(
                    streams[k],
                    &raw mut states[k],
                    &raw const token,
                    &raw const pos,
                    1,
                );
            }
            println!("{calls} stream calls, {different} with logits other than the direct calls'");
            checks.check(
                calls == STREAMS * (DECODE_STEPS + 1) && different == 0,
                "every stream call gives the logits of the same call made directly",
            );
            for &state in &states {
                eremite_state_free(m, state);
            }

            // One stream decodes continuously while the other prefills a full-context prompt.
            let n1 = n[1] as usize;
            let long_tokens: Vec<i32> = (0..CONTEXT).map(|i| tokens[1][i % n1]).collect();
            let direct_long = eremite_state_new(m);
            let long_ptr = eremite_prefill(
                m,
                direct_long,
                long_tokens.as_ptr(),
                CONTEXT as c_int,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            assert!(!long_ptr.is_null(), "a call did not fit in memory");
            let long_expected = hash_logits_slice(core::slice::from_raw_parts(long_ptr, vocab));
            eremite_state_free(m, direct_long);

            for state in &mut states {
                *state = eremite_state_new(m);
            }
            eremite_stream_prefill(
                streams[0],
                states[0],
                tokens[0].as_ptr(),
                n[0],
                0,
                0,
                -1,
                ptr::null(),
            );
            let mut hashes = Vec::with_capacity(CONTEXT);
            let mut next_tokens = Vec::with_capacity(CONTEXT);
            let mut during = 0usize;
            let mut layers_done: c_int = 0;
            let mut most_layers: c_int = 0;
            let mut long_posted = false;
            let mut long_done = false;
            let mut long_got = 0u64;

            loop {
                let k = eremite_run_streams(streams.as_ptr(), STREAMS as c_int);
                assert!(k >= 0, "a run returned -1 during long prefill");
                let got = eremite_stream_logits(streams[k as usize]);
                assert!(!got.is_null(), "a call did not fit in memory");
                let got_slice = core::slice::from_raw_parts(got, vocab);
                if k == 1 {
                    long_got = hash_logits_slice(got_slice);
                    long_done = true;
                    let mut st = EremiteStats::default();
                    eremite_read_stats(m, &raw mut st);
                    most_layers = most_layers.max(st.layers - layers_done);
                    continue;
                }
                if long_posted && !long_done {
                    let mut st = EremiteStats::default();
                    eremite_read_stats(m, &raw mut st);
                    most_layers = most_layers.max(st.prefill_layer - layers_done);
                    layers_done = st.prefill_layer;
                    during += 1;
                }
                hashes.push(hash_logits_slice(got_slice));
                let tok = argmax_token(got_slice);
                next_tokens.push(tok);
                if long_done {
                    break;
                }
                let pos = n[0] + (hashes.len() as c_int) - 1;
                assert!(
                    (pos as usize) < CONTEXT,
                    "the decoding stream filled its context before the prefill ended"
                );
                let last_tok = next_tokens[next_tokens.len() - 1];
                eremite_stream_decode_rows(
                    streams[0],
                    &raw mut states[0],
                    &raw const last_tok,
                    &raw const pos,
                    1,
                );
                if !long_posted {
                    eremite_stream_prefill(
                        streams[1],
                        states[1],
                        long_tokens.as_ptr(),
                        CONTEXT as c_int,
                        0,
                        0,
                        -1,
                        ptr::null(),
                    );
                    long_posted = true;
                }
            }

            let mut conc_diff = usize::from(long_got != long_expected);
            let mut direct_dec = eremite_state_new(m);
            let mut dl = eremite_prefill(
                m,
                direct_dec,
                tokens[0].as_ptr(),
                n[0],
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            assert!(!dl.is_null(), "a call did not fit in memory");
            if hash_logits_slice(core::slice::from_raw_parts(dl, vocab)) != hashes[0] {
                conc_diff += 1;
            }
            for i in 1..hashes.len() {
                let pos = n[0] + (i as c_int) - 1;
                let t_in = next_tokens[i - 1];
                dl =
                    eremite_decode_rows(m, &raw mut direct_dec, &raw const t_in, &raw const pos, 1);
                assert!(!dl.is_null(), "a call did not fit in memory");
                if hash_logits_slice(core::slice::from_raw_parts(dl, vocab)) != hashes[i] {
                    conc_diff += 1;
                }
            }
            eremite_state_free(m, direct_dec);
            println!(
                "{during} decoding calls finished during a {CONTEXT}-token prefill, at most {most_layers} of its layers between two or after the last; {conc_diff} calls with logits other than the direct calls'"
            );
            checks.check(
                most_layers <= 1,
                "a prefill finishes at most one layer between two decoding calls",
            );
            checks.check(
                conc_diff == 0,
                "a prefill beside a stream that decodes without stopping finishes, and both give the direct calls' logits",
            );

            // A prefill runs alone while a decoding call waits in an unpolled stream.
            for state in &mut states {
                eremite_state_free(m, *state);
                *state = eremite_state_new(m);
            }
            eremite_stream_prefill(
                streams[0],
                states[0],
                tokens[0].as_ptr(),
                n[0],
                0,
                0,
                -1,
                ptr::null(),
            );
            let _ = eremite_run_streams(streams.as_ptr(), 1);
            let first_s0 = core::slice::from_raw_parts(eremite_stream_logits(streams[0]), vocab);
            let token = argmax_token(first_s0);
            let pos = n[0];
            eremite_stream_decode_rows(
                streams[0],
                &raw mut states[0],
                &raw const token,
                &raw const pos,
                1,
            );
            eremite_stream_prefill(
                streams[1],
                states[1],
                tokens[1].as_ptr(),
                n[1],
                0,
                0,
                -1,
                ptr::null(),
            );
            let _ = eremite_run_streams(streams[1..].as_ptr(), 1);
            let prefilled = eremite_stream_logits(streams[1]);
            let mut solo_diff = usize::from(
                prefilled.is_null()
                    || !floats_bit_equal(
                        core::slice::from_raw_parts(prefilled, vocab),
                        &expected[1][..vocab],
                    ),
            );
            let _ = eremite_run_streams(streams.as_ptr(), 1);
            let decoded = eremite_stream_logits(streams[0]);
            solo_diff += usize::from(
                decoded.is_null()
                    || !floats_bit_equal(
                        core::slice::from_raw_parts(decoded, vocab),
                        &expected[0][vocab..2 * vocab],
                    ),
            );
            checks.check(
                solo_diff == 0,
                "a prefill run alone, and the decoding call that waited for its stream, give the direct calls' logits",
            );

            eremite_refresh_stats();
            let mut s = EremiteStats::default();
            eremite_read_stats(m, &raw mut s);
            let mem_info = eremite_read_memory();
            println!(
                "engine thread in passes {:.2} s, GPU busy {:.2} s, state memory {:.1} MiB",
                s.thread_s[THREAD_PASS],
                s.gpu_busy_s,
                (mem_info.state_bytes as f64) / MIB
            );
            checks.check(
                s.thread_s[THREAD_PASS] > 0.0 && s.gpu_busy_s > 0.0 && s.gpu_limit < i64::MAX,
                "the statistics count the engine thread's passes and the GPU's work",
            );
            checks.check(
                mem_info.state_bytes > 0
                    && s.state_allocated == mem_info.state_bytes
                    && mem_info.model_bytes > mem_info.state_bytes,
                "the states' memory is counted, within the model memory",
            );
            for (&stream, &state) in streams.iter().zip(&states) {
                eremite_stream_free(stream);
                eremite_state_free(m, state);
            }
            eremite_drain();
        }
        checks.finish();
    });
}

/// Returns the calling thread's CPU time in seconds (`CLOCK_THREAD_CPUTIME_ID`).
fn read_thread_cpu_seconds() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid out-parameter for `clock_gettime`.
    unsafe {
        libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut ts);
    }
    (ts.tv_sec as f64) + (ts.tv_nsec as f64) * 1e-9
}

/// Prepared decision prompt with direct reference logits and fastest solo latency.
struct PreparedDecision<'a> {
    /// Human-readable label for diagnostics.
    what: &'a str,
    /// Full prompt token sequence.
    tokens: &'a [i32],
    /// Leading state token count.
    state: c_int,
    /// Direct baseline logits for [`D1_YES_NO_IDS`].
    expected: [f32; D1_YES_NO_IDS.len()],
    /// Fastest measured solo duration in seconds.
    alone: f64,
}

/// Active decoding stream state paired with its next token and position.
struct DecodingStream {
    /// Cooperative stream handle.
    stream: *mut EremiteStream,
    /// Sequence state owned by `stream`.
    state: *mut EremiteState,
    /// Next token ID to decode.
    token: i32,
    /// Position index of `token`.
    pos: i32,
}

/// Posts one prepared decision prompt on stream `stream`.
///
/// # Safety
/// `stream` must be a live decision model stream and `dec.tokens` must outlive the pass.
unsafe fn post_prepared_decision(stream: *mut EremiteStream, dec: &PreparedDecision<'_>) {
    let n = dec.tokens.len() as c_int;
    let end = n;
    let rows = [n - 1; D1_YES_NO_IDS.len()];
    // SAFETY: Caller supplies a live stream and valid decision token slice.
    unsafe {
        eremite_stream_decide(
            stream,
            dec.tokens.as_ptr(),
            n,
            dec.state,
            &raw const end,
            1,
            rows.as_ptr(),
            D1_YES_NO_IDS.as_ptr(),
            D1_YES_NO_IDS.len() as c_int,
            ptr::null(),
        );
    }
}

/// Evaluates `dec` directly to capture reference logits, then times `runs` solo executions.
///
/// # Safety
/// `d1_model` and `stream` must be live handles belonging to the loaded decision model.
unsafe fn prepare_decision_baseline(
    d1_model: *mut EremiteModel,
    stream: *mut EremiteStream,
    dec: &mut PreparedDecision<'_>,
    runs: usize,
) {
    let n = dec.tokens.len() as c_int;
    let end = n;
    let rows = [n - 1; D1_YES_NO_IDS.len()];
    // SAFETY: Caller supplies live `d1_model` and `stream` handles.
    unsafe {
        let direct = eremite_decide(
            d1_model,
            dec.tokens.as_ptr(),
            n,
            dec.state,
            &raw const end,
            1,
            rows.as_ptr(),
            D1_YES_NO_IDS.as_ptr(),
            D1_YES_NO_IDS.len() as c_int,
            ptr::null(),
        );
        assert!(!direct.is_null(), "{} did not fit in memory", dec.what);
        dec.expected
            .copy_from_slice(core::slice::from_raw_parts(direct, D1_YES_NO_IDS.len()));
        dec.alone = f64::INFINITY;
        for _ in 0..runs {
            post_prepared_decision(stream, dec);
            let start = monotonic_seconds();
            let _ = eremite_run_streams(&raw const stream, 1);
            dec.alone = dec.alone.min(monotonic_seconds() - start);
        }
    }
}

/// Posts the next single-token decode call on `decoding`.
///
/// # Safety
/// `decoding.stream` and `decoding.state` must point to live engine handles.
unsafe fn post_decoding_step(decoding: &mut DecodingStream, context: c_int) {
    assert!(
        decoding.pos < context,
        "the decoding stream filled its context"
    );
    // SAFETY: Caller provides valid `stream` and `state` handles.
    unsafe {
        eremite_stream_decode_rows(
            decoding.stream,
            &raw mut decoding.state,
            &raw const decoding.token,
            &raw const decoding.pos,
            1,
        );
    }
}

/// Reads the greedy next token from `decoding.stream` and increments `decoding.pos`.
///
/// # Safety
/// `decoding.stream` must hold finished logits of length `vocab`.
unsafe fn take_decoded_token(decoding: &mut DecodingStream, vocab: usize) {
    // SAFETY: Caller ensures `decoding.stream` completed a pass yielding `vocab` logits.
    unsafe {
        let logits = eremite_stream_logits(decoding.stream);
        assert!(!logits.is_null(), "a decoding call did not fit in memory");
        decoding.token = argmax_token(core::slice::from_raw_parts(logits, vocab));
        decoding.pos += 1;
    }
}

/// Runs `dec` on `x` alongside continuous decoding on `d` and returns finished decode call count.
///
/// # Safety
/// `x`, `d.stream`, and `d.state` must be live engine handles.
unsafe fn run_decision_beside_decoding(
    x: *mut EremiteStream,
    dec: &PreparedDecision<'_>,
    d: &mut DecodingStream,
    vocab: usize,
    context: c_int,
    checks: &mut Checker,
) -> usize {
    let pair = [d.stream, x];
    // SAFETY: Caller guarantees both streams and the decoding state are live on this thread.
    unsafe {
        post_prepared_decision(x, dec);
        let mut during = 0usize;
        loop {
            let k = eremite_run_streams(pair.as_ptr(), 2);
            if k == 0 {
                during += 1;
                take_decoded_token(d, vocab);
                post_decoding_step(d, context);
                continue;
            }
            assert_eq!(k, 1, "a run returned -1 with calls posted and no wake");
            break;
        }
        let got = eremite_stream_logits(x);
        checks.check(
            !got.is_null()
                && floats_bit_equal(
                    core::slice::from_raw_parts(got, D1_YES_NO_IDS.len()),
                    &dec.expected,
                ),
            "the decision beside decoding gives the direct call's logits",
        );
        during
    }
}

/// Refreshes global engine statistics and reads the snapshot for `model`.
///
/// # Safety
/// `model` must point to a live registered [`EremiteModel`].
unsafe fn read_fresh_stats(model: *const EremiteModel) -> EremiteStats {
    eremite_refresh_stats();
    let mut s = EremiteStats::default();
    // SAFETY: Caller supplies a live `EremiteModel`.
    unsafe {
        eremite_read_stats(model, &raw mut s);
    }
    s
}

/// Tests fair turn-taking between `d1-2B` decisions and DeepSeek decoding in one process.
///
/// Ports `tests/model/decision_turns.c`.
///
/// Required env vars:
/// - `EREMITE_CHECKPOINT` (DeepSeek checkpoint directory)
/// - `EREMITE_DECISION_MODEL` (or `EREMITE_LFM3_MODEL`, `EREMITE_D1_CHECKPOINT`)
///
/// Optional env var: `EREMITE_EXPERTS` (GGUF routed experts path).
#[test]
#[ignore = "requires local checkpoint"]
fn model_decision_turns() {
    /// DeepSeek context length.
    const CONTEXT: c_int = 4096;
    /// Solo decode calls timed before concurrent runs.
    const TIMED_DECODES: usize = 8;
    /// Solo decision runs timed (fastest kept).
    const TIMED_RUNS: usize = 3;
    /// Target rows for the long decision prompt.
    const LONG_ROWS: usize = 16_384;
    /// Opening chat turn tokens in [`D1_SHORT_TOKENS`].
    const TURN_OPEN: usize = 4;
    /// Engine thread state index while sleeping for SSD expert reads.
    const THREAD_WAIT_READ: usize = 3;
    /// Prompt decoded continuously by DeepSeek.
    const PROMPT: &str = "Write a short story about a lighthouse keeper.";

    let Some(deepseek_dir) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    let Some(d1_dir) = require_env_any(DECISION_MODEL_ENVS) else {
        return;
    };
    if run_isolated_if_parent("engine_llm::model_decision_turns") {
        return;
    }
    let experts = opt_env("EREMITE_EXPERTS");
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_ds = to_cstring(&deepseek_dir);
        let c_d1 = to_cstring(&d1_dir);
        let c_experts = experts.as_deref().map(to_cstring);

        // SAFETY: Runs DeepSeek and `d1-2B` cooperatively on this single engine thread.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                memory_gb: 48.0,
                reserve_gb: 4.0,
                ..EremiteProcess::default()
            };
            checks.check(eremite_init(&raw const proc_cfg) == 0, "the process starts");

            let ds_cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_ds.as_ptr(),
                ctx: CONTEXT,
                deepseek: EremiteDeepSeekConfig {
                    experts: c_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    ..EremiteDeepSeekConfig::default()
                },
                ..EremiteConfig::default()
            };
            let d1_cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_d1.as_ptr(),
                ctx: LONG_ROWS as c_int,
                ..EremiteConfig::default()
            };
            let deepseek = eremite_open(&raw const ds_cfg);
            let d1 = eremite_open(&raw const d1_cfg);
            checks.check(
                !deepseek.is_null()
                    && !d1.is_null()
                    && eremite_load(deepseek) != 0
                    && eremite_load(d1) != 0,
                "both models load",
            );
            if deepseek.is_null()
                || d1.is_null()
                || eremite_is_loaded(deepseek) == 0
                || eremite_is_loaded(d1) == 0
            {
                checks.finish();
                return;
            }
            let vocab = eremite_vocab_size(deepseek) as usize;

            let state_len = D1_SHORT_STATE as usize;
            let question_len = D1_SHORT_TOKENS.len() - state_len;
            let body_len = state_len - TURN_OPEN;
            let repeats = (LONG_ROWS - TURN_OPEN - question_len) / body_len;
            let long_state = TURN_OPEN + repeats * body_len;
            let mut long_tokens = Vec::with_capacity(long_state + question_len);
            long_tokens.extend_from_slice(&D1_SHORT_TOKENS[..TURN_OPEN]);
            for _ in 0..repeats {
                long_tokens.extend_from_slice(&D1_SHORT_TOKENS[TURN_OPEN..state_len]);
            }
            long_tokens.extend_from_slice(&D1_SHORT_TOKENS[state_len..]);

            let mut short_decision = PreparedDecision {
                what: "the short decision",
                tokens: &D1_SHORT_TOKENS,
                state: D1_SHORT_STATE,
                expected: [0.0; D1_YES_NO_IDS.len()],
                alone: 0.0,
            };
            let mut long_decision = PreparedDecision {
                what: "the long decision",
                tokens: &long_tokens,
                state: long_state as c_int,
                expected: [0.0; D1_YES_NO_IDS.len()],
                alone: 0.0,
            };
            let x = eremite_stream_new(d1);
            prepare_decision_baseline(d1, x, &mut short_decision, TIMED_RUNS);
            prepare_decision_baseline(d1, x, &mut long_decision, TIMED_RUNS);

            let mut tokens = [0i32; 256];
            let n = eremite_tokenize(
                eremite_model_tokenizer(deepseek),
                PROMPT.as_ptr().cast::<c_char>(),
                PROMPT.len(),
                0,
                tokens.as_mut_ptr(),
                256,
            );
            let mut decoding = DecodingStream {
                stream: eremite_stream_new(deepseek),
                state: eremite_state_new(deepseek),
                token: 0,
                pos: n - 1,
            };

            eremite_stream_prefill(
                decoding.stream,
                decoding.state,
                tokens.as_ptr(),
                n,
                0,
                0,
                -1,
                ptr::null(),
            );
            let _ = eremite_run_streams(&raw const decoding.stream, 1);
            take_decoded_token(&mut decoding, vocab);

            let mut fastest = f64::INFINITY;
            let mut slowest = 0.0f64;
            for _ in 0..TIMED_DECODES {
                post_decoding_step(&mut decoding, CONTEXT);
                let start = monotonic_seconds();
                let _ = eremite_run_streams(&raw const decoding.stream, 1);
                let took = monotonic_seconds() - start;
                take_decoded_token(&mut decoding, vocab);
                fastest = fastest.min(took);
                slowest = slowest.max(took);
            }
            println!(
                "alone: the short decision {:.1} ms, the long one {:.1} ms, a decoding call {:.1} to {:.1} ms",
                short_decision.alone * 1e3,
                long_decision.alone * 1e3,
                fastest * 1e3,
                slowest * 1e3
            );

            post_decoding_step(&mut decoding, CONTEXT);
            let during_short = run_decision_beside_decoding(
                x,
                &short_decision,
                &mut decoding,
                vocab,
                CONTEXT,
                &mut checks,
            );
            let before = read_fresh_stats(deepseek);
            let cpu_start = read_thread_cpu_seconds();
            let start = monotonic_seconds();
            let during_long = run_decision_beside_decoding(
                x,
                &long_decision,
                &mut decoding,
                vocab,
                CONTEXT,
                &mut checks,
            );
            let cpu = read_thread_cpu_seconds() - cpu_start;
            let took = monotonic_seconds() - start;
            let after = read_fresh_stats(deepseek);
            let expert_reads = after.demand_read_s - before.demand_read_s;
            let read_waits = after.thread_s[THREAD_WAIT_READ] - before.thread_s[THREAD_WAIT_READ];
            println!(
                "decoding calls that finished while a decision ran: {during_short} during the short one, {during_long} during the long one"
            );
            println!(
                "while the long decision ran: {took:.2} s, the engine thread's CPU time {cpu:.2} s, expert reads {expert_reads:.2} s, the engine thread's waits for reads {read_waits:.2} s"
            );
            checks.check(
                short_decision.alone < fastest,
                "the short decision takes less time alone than a decoding call",
            );
            checks.check(
                during_short <= 2,
                "at most two decoding calls finish while the short decision runs",
            );
            checks.check(
                long_decision.alone > 2.0 * slowest,
                "the long decision takes more time alone than two decoding calls",
            );
            checks.check(
                during_long >= 2,
                "decoding calls finish between the long decision's layers",
            );
            checks.check(
                expert_reads > 0.0,
                "decoding calls read experts while the long decision runs",
            );
            checks.check(
                read_waits > 0.0,
                "while the long decision waits for decoding calls that read experts, the engine thread sleeps until the reads end",
            );

            let _ = eremite_run_streams(&raw const decoding.stream, 1);
            eremite_stream_free(decoding.stream);
            eremite_state_free(deepseek, decoding.state);
            eremite_stream_free(x);
            eremite_drain();
        }
        checks.finish();
    });
}

/// Tests MiniMax-H3 Video fairness and accuracy beside concurrent LLM decode and prefill.
///
/// Ports `tests/model/video_llm_turns.c`.
///
/// Required env vars:
/// - `EREMITE_CHECKPOINT` (LLM checkpoint directory, e.g. DeepSeek or Inkling-2-Mini)
/// - `EREMITE_MINIMAX_H3_VIDEO_MODEL_DIR`
/// - `EREMITE_MINIMAX_H3_TEXT_ENCODER`
/// - `EREMITE_MINIMAX_H3_VIDEO_DIT`
/// - `EREMITE_MINIMAX_H3_VIDEO_VAE`
/// - `EREMITE_MINIMAX_H3_AUDIO_VAE`
///
/// Optional env vars:
/// - `EREMITE_EXPERTS`: optional GGUF routed experts path.
/// - `EREMITE_VIDEO_TURNS_WIDTH` (default `768`)
/// - `EREMITE_VIDEO_TURNS_HEIGHT` (default `448`)
/// - `EREMITE_VIDEO_TURNS_FRAMES` (default `22`)
/// - `EREMITE_VIDEO_TURNS_STEPS` (default `4`)
#[test]
#[ignore = "requires local checkpoint"]
fn model_video_llm_turns() {
    /// LLM context capacity.
    const CONTEXT: c_int = 4096;
    /// Combined memory budget in GiB fitting both LLM and video model.
    const MEMORY_GB: f64 = 96.0;
    /// System memory reserve in GiB.
    const RESERVE_GB: f64 = 4.0;
    /// Solo decode token count for baseline timing.
    const SOLO_DECODE_TOKENS: usize = 24;
    /// Long prefill length in tokens.
    const PREFILL_TOKENS: usize = 1024;
    /// Minimum concurrent LLM decode throughput ratio versus solo speed.
    const MIN_CONCURRENT_LLM_RATIO: f64 = 0.25;
    /// Maximum single-token decode latency multiplier over solo average.
    const MAX_CONCURRENT_TOKEN_MULTIPLE: f64 = 8.0;
    /// Maximum concurrent prefill wall-time multiple over solo prefill.
    const MAX_CONCURRENT_PREFILL_MULTIPLE: f64 = 4.0;
    /// Deterministic RNG seed for video generation.
    const VIDEO_SEED: u64 = 42;
    /// LLM prompt decoded during the fairness check.
    const DECODE_PROMPT: &str =
        "Write a detailed story about a lighthouse keeper watching a storm.";

    let Some(llm_dir) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    let Some(video_dir) = require_env("EREMITE_MINIMAX_H3_VIDEO_MODEL_DIR") else {
        return;
    };
    let Some(text_enc) = require_env("EREMITE_MINIMAX_H3_TEXT_ENCODER") else {
        return;
    };
    let Some(dit) = require_env("EREMITE_MINIMAX_H3_VIDEO_DIT") else {
        return;
    };
    let Some(vvae) = require_env("EREMITE_MINIMAX_H3_VIDEO_VAE") else {
        return;
    };
    let Some(avae) = require_env("EREMITE_MINIMAX_H3_AUDIO_VAE") else {
        return;
    };
    let experts = opt_env("EREMITE_EXPERTS");
    let video_w = opt_env_i32("EREMITE_VIDEO_TURNS_WIDTH", 768);
    let video_h = opt_env_i32("EREMITE_VIDEO_TURNS_HEIGHT", 448);
    let video_frames = opt_env_i32("EREMITE_VIDEO_TURNS_FRAMES", 22);
    let video_steps = opt_env_i32("EREMITE_VIDEO_TURNS_STEPS", 4);
    if run_isolated_if_parent("engine_llm::model_video_llm_turns") {
        return;
    }
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_llm = to_cstring(&llm_dir);
        let c_vid = to_cstring(&video_dir);
        let c_te = to_cstring(&text_enc);
        let c_dit = to_cstring(&dit);
        let c_vvae = to_cstring(&vvae);
        let c_avae = to_cstring(&avae);
        let c_experts = experts.as_deref().map(to_cstring);

        // SAFETY: Runs solo and concurrent LLM + video streams on this dedicated engine thread.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                memory_gb: MEMORY_GB,
                reserve_gb: RESERVE_GB,
                ..EremiteProcess::default()
            };
            checks.check(eremite_init(&raw const proc_cfg) == 0, "engine initializes");

            let llm_cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_llm.as_ptr(),
                ctx: CONTEXT,
                deepseek: EremiteDeepSeekConfig {
                    experts: c_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    ..EremiteDeepSeekConfig::default()
                },
                ..EremiteConfig::default()
            };
            let vid_cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_vid.as_ptr(),
                minimax_h3_video: EremiteMinimaxH3VideoConfig {
                    text_encoder: c_te.as_ptr(),
                    dit: c_dit.as_ptr(),
                    vae: c_vvae.as_ptr(),
                    audio_vae: c_avae.as_ptr(),
                    default_steps: video_steps,
                    variant: EREMITE_VIDEO_VARIANT_FL2VA,
                    ..EremiteMinimaxH3VideoConfig::default()
                },
                ..EremiteConfig::default()
            };
            let llm = eremite_open(&raw const llm_cfg);
            let vid = eremite_open(&raw const vid_cfg);
            checks.check(
                !llm.is_null()
                    && !vid.is_null()
                    && eremite_load(llm) != 0
                    && eremite_load(vid) != 0,
                "both models load",
            );
            if llm.is_null()
                || vid.is_null()
                || eremite_is_loaded(llm) == 0
                || eremite_is_loaded(vid) == 0
            {
                checks.finish();
                return;
            }
            let vocab = eremite_vocab_size(llm) as usize;
            let mut base_tokens = [0i32; 256];
            let base_n = eremite_tokenize(
                eremite_model_tokenizer(llm),
                DECODE_PROMPT.as_ptr().cast::<c_char>(),
                DECODE_PROMPT.len(),
                0,
                base_tokens.as_mut_ptr(),
                256,
            );
            let base_usize = base_n as usize;
            let long_tokens: Vec<i32> = (0..PREFILL_TOKENS)
                .map(|i| base_tokens[i % base_usize])
                .collect();

            let sl = eremite_stream_new(llm);
            let sv = eremite_stream_new(vid);
            let vreq = EremiteVideoRequest {
                prompt: c"A golden retriever running across a sunny green meadow with birds."
                    .as_ptr(),
                width: video_w,
                height: video_h,
                frames: video_frames,
                steps: video_steps,
                seed: VIDEO_SEED,
                ..EremiteVideoRequest::default()
            };

            // 1. Solo LLM prefill and decode baseline.
            let st_solo = eremite_state_new(llm);
            eremite_stream_prefill(
                sl,
                st_solo,
                long_tokens.as_ptr(),
                PREFILL_TOKENS as c_int,
                0,
                0,
                -1,
                ptr::null(),
            );
            let t0 = monotonic_seconds();
            checks.check(
                eremite_run_streams(&raw const sl, 1) == 0,
                "solo LLM prefill completes",
            );
            let solo_prefill_s = monotonic_seconds() - t0;
            let solo_prefill_tps = (PREFILL_TOKENS as f64) / solo_prefill_s;
            let solo_prefill_logits = eremite_stream_logits(sl);
            checks.check(
                !solo_prefill_logits.is_null(),
                "solo LLM prefill produced logits",
            );
            let expected_prefill_tok =
                argmax_token(core::slice::from_raw_parts(solo_prefill_logits, vocab));
            eremite_state_free(llm, st_solo);

            let mut st_dec = eremite_state_new(llm);
            eremite_stream_prefill(
                sl,
                st_dec,
                base_tokens.as_ptr(),
                base_n,
                0,
                0,
                -1,
                ptr::null(),
            );
            let _ = eremite_run_streams(&raw const sl, 1);
            let mut tok = argmax_token(core::slice::from_raw_parts(
                eremite_stream_logits(sl),
                vocab,
            ));
            let mut pos = base_n;
            // Warm-up step.
            eremite_stream_decode_rows(sl, &raw mut st_dec, &raw const tok, &raw const pos, 1);
            let _ = eremite_run_streams(&raw const sl, 1);
            tok = argmax_token(core::slice::from_raw_parts(
                eremite_stream_logits(sl),
                vocab,
            ));
            pos += 1;

            let solo_dec_start = monotonic_seconds();
            let mut solo_dec_max = 0.0f64;
            for _ in 0..SOLO_DECODE_TOKENS {
                let s0 = monotonic_seconds();
                eremite_stream_decode_rows(sl, &raw mut st_dec, &raw const tok, &raw const pos, 1);
                let _ = eremite_run_streams(&raw const sl, 1);
                solo_dec_max = solo_dec_max.max(monotonic_seconds() - s0);
                tok = argmax_token(core::slice::from_raw_parts(
                    eremite_stream_logits(sl),
                    vocab,
                ));
                pos += 1;
            }
            let solo_dec_s = monotonic_seconds() - solo_dec_start;
            let solo_dec_tps = (SOLO_DECODE_TOKENS as f64) / solo_dec_s;
            let solo_dec_ms = (solo_dec_s / (SOLO_DECODE_TOKENS as f64)) * 1e3;
            eremite_state_free(llm, st_dec);

            // 2. Solo video baseline.
            eremite_stream_generate_video(sv, &raw const vreq);
            let tv0 = monotonic_seconds();
            checks.check(
                eremite_run_streams(&raw const sv, 1) == 0,
                "solo video completes",
            );
            let solo_video_s = monotonic_seconds() - tv0;
            let mut solo_vres = EremiteVideoResult::default();
            checks.check(
                eremite_stream_video_result(sv, &raw mut solo_vres) != 0 && solo_vres.len > 0,
                "solo video produced MP4",
            );
            eremite_video_result_free(&raw mut solo_vres);

            println!(
                "SOLO: llm prefill {solo_prefill_s:.2} s ({solo_prefill_tps:.1} tok/s), llm decode {solo_dec_tps:.1} tok/s (avg {solo_dec_ms:.1} ms, max {:.1} ms), video {solo_video_s:.2} s",
                solo_dec_max * 1e3
            );

            // 3. Concurrent video + continuous LLM decode.
            st_dec = eremite_state_new(llm);
            eremite_stream_prefill(
                sl,
                st_dec,
                base_tokens.as_ptr(),
                base_n,
                0,
                0,
                -1,
                ptr::null(),
            );
            let _ = eremite_run_streams(&raw const sl, 1);
            tok = argmax_token(core::slice::from_raw_parts(
                eremite_stream_logits(sl),
                vocab,
            ));
            pos = base_n;

            eremite_stream_generate_video(sv, &raw const vreq);
            eremite_stream_decode_rows(sl, &raw mut st_dec, &raw const tok, &raw const pos, 1);
            let pair = [sv, sl];
            let mut conc_tokens = 0usize;
            let mut video_done = false;
            let mut llm_idle = false;
            let conc_start = monotonic_seconds();
            let mut tok_start = conc_start;
            let mut conc_tok_max = 0.0f64;
            loop {
                let done = eremite_run_streams(pair.as_ptr(), 2);
                if done == 0 {
                    video_done = true;
                    break;
                }
                if done == 1 {
                    let t1 = monotonic_seconds();
                    conc_tok_max = conc_tok_max.max(t1 - tok_start);
                    tok_start = t1;
                    conc_tokens += 1;
                    tok = argmax_token(core::slice::from_raw_parts(
                        eremite_stream_logits(sl),
                        vocab,
                    ));
                    pos += 1;
                    if pos < CONTEXT {
                        eremite_stream_decode_rows(
                            sl,
                            &raw mut st_dec,
                            &raw const tok,
                            &raw const pos,
                            1,
                        );
                    } else {
                        llm_idle = true;
                        break;
                    }
                }
            }
            let conc_video_s = monotonic_seconds() - conc_start;
            if !video_done {
                let _ = eremite_run_streams(&raw const sv, 1);
            }
            if !llm_idle {
                let _ = eremite_run_streams(&raw const sl, 1);
            }
            let mut conc_vres = EremiteVideoResult::default();
            checks.check(
                eremite_stream_video_result(sv, &raw mut conc_vres) != 0 && conc_vres.len > 0,
                "concurrent video produced MP4",
            );
            if !conc_vres.data.is_null() {
                let mut dec = VideoDecoded::default();
                let mut derr: *const c_char = ptr::null();
                let dok = video_decode_mp4_bounded(
                    conc_vres.data.cast::<c_void>(),
                    conc_vres.len,
                    24,
                    32_000,
                    ptr::null(),
                    &raw mut dec,
                    &raw mut derr,
                );
                checks.check(
                    dok != 0 && dec.frame_count == video_frames,
                    "concurrent video MP4 decodes cleanly",
                );
                video_decoded_free(&raw mut dec);
            }
            eremite_video_result_free(&raw mut conc_vres);
            eremite_state_free(llm, st_dec);

            let conc_dec_tps = (conc_tokens as f64) / conc_video_s;
            let dec_ratio = conc_dec_tps / solo_dec_tps;
            let max_tok_mult = (conc_tok_max * 1e3) / solo_dec_ms;
            println!(
                "CONCURRENT VIDEO+DECODE: {conc_tokens} tokens in {conc_video_s:.2} s ({conc_dec_tps:.1} tok/s, {:.1}% of solo, max tok {:.1} ms = {max_tok_mult:.1}x solo), video {conc_video_s:.2} s ({:.2}x solo)",
                dec_ratio * 100.0,
                conc_tok_max * 1e3,
                conc_video_s / solo_video_s
            );
            checks.check(
                dec_ratio >= MIN_CONCURRENT_LLM_RATIO,
                "LLM decode maintains balanced throughput during video generation",
            );
            checks.check(
                max_tok_mult <= MAX_CONCURRENT_TOKEN_MULTIPLE,
                "LLM decode per-token latency stays bounded during video generation",
            );

            // 4. Concurrent video + LLM prompt prefill.
            let st_pre = eremite_state_new(llm);
            eremite_stream_generate_video(sv, &raw const vreq);
            eremite_stream_prefill(
                sl,
                st_pre,
                long_tokens.as_ptr(),
                PREFILL_TOKENS as c_int,
                0,
                0,
                -1,
                ptr::null(),
            );
            let pre_start = monotonic_seconds();
            let mut conc_prefill_s = 0.0f64;
            let mut prefill_done_first = false;
            let mut pre_video_done = false;
            let mut conc_prefill_logits: *const f32 = ptr::null();
            let mut conc_prefill_tok: i32 = -1;
            loop {
                let done = eremite_run_streams(pair.as_ptr(), 2);
                if done == 1 {
                    conc_prefill_s = monotonic_seconds() - pre_start;
                    prefill_done_first = true;
                    conc_prefill_logits = eremite_stream_logits(sl);
                    if !conc_prefill_logits.is_null() {
                        conc_prefill_tok =
                            argmax_token(core::slice::from_raw_parts(conc_prefill_logits, vocab));
                    }
                    break;
                }
                if done == 0 {
                    pre_video_done = true;
                    let mut tmp = EremiteVideoResult::default();
                    let _ = eremite_stream_video_result(sv, &raw mut tmp);
                    eremite_video_result_free(&raw mut tmp);
                    break;
                }
            }
            if !prefill_done_first {
                let _ = eremite_run_streams(&raw const sl, 1);
                conc_prefill_s = monotonic_seconds() - pre_start;
                conc_prefill_logits = eremite_stream_logits(sl);
                if !conc_prefill_logits.is_null() {
                    conc_prefill_tok =
                        argmax_token(core::slice::from_raw_parts(conc_prefill_logits, vocab));
                }
            }
            let post_pre_video_start = monotonic_seconds();
            if !pre_video_done {
                let _ = eremite_run_streams(&raw const sv, 1);
            }
            let post_pre_video_s = monotonic_seconds() - post_pre_video_start;
            let mut pre_vres = EremiteVideoResult::default();
            let _ = eremite_stream_video_result(sv, &raw mut pre_vres);
            eremite_video_result_free(&raw mut pre_vres);
            eremite_state_free(llm, st_pre);

            let prefill_mult = conc_prefill_s / solo_prefill_s;
            println!(
                "CONCURRENT VIDEO+PREFILL: prefill {conc_prefill_s:.2} s ({:.1} tok/s, {prefill_mult:.2}x solo, finished_first={}), video finished {post_pre_video_s:.2} s later",
                (PREFILL_TOKENS as f64) / conc_prefill_s,
                i32::from(prefill_done_first)
            );
            checks.check(
                !conc_prefill_logits.is_null() && conc_prefill_tok == expected_prefill_tok,
                "concurrent LLM prefill matches solo prefill prediction",
            );
            checks.check(
                (prefill_done_first || solo_prefill_s > solo_video_s)
                    && prefill_mult <= MAX_CONCURRENT_PREFILL_MULTIPLE,
                "LLM prefill makes balanced progress during video generation",
            );

            eremite_stream_free(sv);
            eremite_stream_free(sl);
            eremite_drain();
        }
        checks.finish();
    });
}

/// Builds the 96x96 colored-stripe BMP used by `model_state_file` when `EREMITE_STATE_IMAGE=1`.
fn make_state_file_test_bmp() -> Vec<u8> {
    /// Width of the synthetic test BMP in pixels.
    const W: usize = 96;
    /// Height of the synthetic test BMP in pixels.
    const H: usize = 96;
    /// Byte stride of one 24-bit RGB scanline (`96 * 3`, already 4-byte aligned).
    const ROW: usize = W * 3;
    let total = 54 + ROW * H;
    let mut b = vec![0u8; total];
    b[0] = b'B';
    b[1] = b'M';
    b[2..6].copy_from_slice(&(total as u32).to_le_bytes());
    b[10..14].copy_from_slice(&54u32.to_le_bytes());
    b[14..18].copy_from_slice(&40u32.to_le_bytes());
    b[18..22].copy_from_slice(&(W as u32).to_le_bytes());
    b[22..26].copy_from_slice(&(H as u32).to_le_bytes());
    b[26..28].copy_from_slice(&1u16.to_le_bytes());
    b[28..30].copy_from_slice(&24u16.to_le_bytes());
    b[34..38].copy_from_slice(&((ROW * H) as u32).to_le_bytes());
    b[38..42].copy_from_slice(&2835u32.to_le_bytes());
    b[42..46].copy_from_slice(&2835u32.to_le_bytes());
    for y in 0..H {
        let row_start = 54 + y * ROW;
        let pixels = b[row_start..row_start + ROW].as_chunks_mut::<3>().0;
        for (x, px) in pixels.iter_mut().enumerate() {
            *px = [
                (x * 255 / W) as u8,
                (y * 255 / H) as u8,
                (((x / 16 + y / 16) % 2) * 200) as u8,
            ];
        }
    }
    b
}

/// Copies all immutable state region bytes before `positions` into a flat vector.
///
/// # Safety
/// `ops` and `state` must point to live model state and operation table descriptors.
unsafe fn flatten_state_rows(ops: &ModelOps, state: *mut ModelState, positions: c_int) -> Vec<u8> {
    let mut regions = [StateRegion::default(); STATE_REGIONS_MAX];
    // SAFETY: Caller supplies live `ops` and `state`.
    unsafe {
        let write_regions = ops.write_state_regions.expect("write_state_regions");
        let n = write_regions(state, 0, positions, 0, regions.as_mut_ptr()) as usize;
        let total: usize = regions[..n]
            .iter()
            .map(|r| (region_rows(r, positions) as usize) * (r.unit as usize))
            .sum();
        let mut out = Vec::with_capacity(total);
        for region in &regions[..n] {
            let rows = region_rows(region, positions);
            let unit = region.unit as usize;
            let mut row = 0i64;
            while row < rows {
                let mut contig = 0usize;
                let sp = region_row_ptr(region, row, Some(&mut contig));
                let rem = ((rows - row) as usize) * unit;
                let take = contig.min(rem);
                out.extend_from_slice(core::slice::from_raw_parts(sp, take));
                row += (take / unit) as i64;
            }
        }
        out
    }
}

/// Opens a new read/write truncated file inside `dir`.
fn open_temp_state_file(dir: &Path, name: &str) -> File {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(dir.join(name))
        .expect("create temporary state file")
}

/// Flips bit `0x40` at byte `offset` inside `file` to simulate block corruption.
fn flip_file_bit(file: &File, offset: u64) {
    let mut byte = [0u8; 1];
    file.read_exact_at(&mut byte, offset)
        .expect("read byte to flip");
    byte[0] ^= 0x40;
    file.write_all_at(&byte, offset)
        .expect("write flipped byte");
}

/// Returns `true` when states `a` and `b` hold identical immutable rows before `positions`.
///
/// # Safety
/// `ops`, `a`, and `b` must reference live model state handles.
unsafe fn states_have_same_rows(
    ops: &ModelOps,
    a: *mut ModelState,
    b: *mut ModelState,
    positions: c_int,
) -> bool {
    // SAFETY: Caller guarantees `ops`, `a`, and `b` are live.
    unsafe { flatten_state_rows(ops, a, positions) == flatten_state_rows(ops, b, positions) }
}

/// Allocates a larger-capacity state and reads serialized rows from `fds` before `positions`.
///
/// Returns null (after freeing the allocated state) when reading or CRC verification fails.
///
/// # Safety
/// `ops_ptr` must reference a loaded model's [`ModelOps`] table and every fd in `fds` must be open.
unsafe fn read_state_rows_resized(
    ops_ptr: *const ModelOps,
    fds: &[c_int],
    positions: c_int,
    capacity: c_int,
) -> *mut ModelState {
    // SAFETY: Caller supplies a valid `ModelOps` table and open file descriptors.
    unsafe {
        let ops = &*ops_ptr;
        let state_new = ops.state_new.expect("state_new");
        let state_free = ops.state_free.expect("state_free");
        let write_regions = ops.write_state_regions.expect("write_state_regions");
        let s = state_new();
        let mut regions = [StateRegion::default(); STATE_REGIONS_MAX];
        let _ = write_regions(s, 0, capacity, 1, regions.as_mut_ptr());
        if state_file_read(
            ops_ptr.cast::<StateFileModelOps>(),
            s,
            positions,
            fds.as_ptr(),
            fds.len() as c_int,
        ) != 0
        {
            state_free(s);
            return ptr::null_mut();
        }
        s
    }
}

/// Restores the serialized snapshot from `fd` into `state` at `pos`, optionally returning it.
///
/// # Safety
/// `ops_ptr` and `state` must be live and `fd` must reference a readable snapshot file.
unsafe fn restore_snapshot_from_fd(
    ops_ptr: *const ModelOps,
    state: *mut ModelState,
    fd: c_int,
    tokens: &[c_int],
    pos: c_int,
    keep: bool,
) -> *mut ModelSnapshot {
    // SAFETY: Caller supplies live `ops_ptr`, `state`, and open `fd`.
    unsafe {
        let ops = &*ops_ptr;
        let snap = snapshot_file_read(ops_ptr.cast::<StateFileModelOps>(), fd);
        assert!(!snap.is_null(), "snapshot_file_read succeeds");
        (ops.snapshot_restore.expect("snapshot_restore"))(state, snap);
        if let Some(set_hist) = ops.set_history {
            set_hist(state, tokens.as_ptr(), pos);
        }
        if keep {
            snap
        } else {
            (ops.snapshot_free.expect("snapshot_free"))(snap);
            ptr::null_mut()
        }
    }
}

/// Decodes `tokens[range]` starting at `start + i` and counts rows matching `expected` bit-for-bit.
///
/// # Safety
/// `ops` and `state` must be live, and `expected` must contain at least `range.end * vocab` floats.
unsafe fn count_matching_decoded_rows(
    ops: &ModelOps,
    state: *mut ModelState,
    tokens: &[c_int],
    start: c_int,
    range: core::ops::Range<usize>,
    expected: &[f32],
    vocab: usize,
) -> usize {
    // SAFETY: Caller ensures `ops`, `state`, and slice bounds are valid.
    unsafe {
        let decode_rows = ops.decode_rows.expect("decode_rows");
        let mut count = 0usize;
        for i in range {
            let pos = start + (i as c_int);
            let logits = decode_rows(&raw const state, &raw const tokens[i], &raw const pos, 1);
            assert!(!logits.is_null(), "decode_rows succeeds");
            if floats_bit_equal(
                core::slice::from_raw_parts(logits, vocab),
                &expected[i * vocab..(i + 1) * vocab],
            ) {
                count += 1;
            }
        }
        count
    }
}

/// Tests incremental state and snapshot serialization, rewinds, shared-prefix loads, and corruption checks.
///
/// Ports `tests/model/state_file.c`.
///
/// Required env var: `EREMITE_CHECKPOINT`.
/// Optional env vars:
/// - `EREMITE_EXPERTS`: GGUF routed experts path.
/// - `EREMITE_STATE_MEMORY_GIB`: model memory cap in GiB (default `32.0`).
/// - `EREMITE_STATE_DRAFT`: draft proposals per pass (default `0`).
/// - `EREMITE_STATE_LOOKUP`: context lookup drafts per pass (default `0`).
/// - `EREMITE_STATE_IMAGE`: set to `1` to include a 96x96 test image in the prompt.
/// - `EREMITE_STATE_LONG`: set to `1` to repeat the prompt sentence 48 times.
/// - `EREMITE_STATE_UNLOAD`: set to `1` to verify writing states while weights are unloaded.
/// - `EREMITE_STATE_PACKED_ROWS`: set to `1` for packed DeepSeek state rows.
/// - `EREMITE_STATE_FP8_KV`: set to `1` for Inkling-2-Mini FP8 KV cache (mutually exclusive with packed/experts).
#[test]
#[ignore = "requires local checkpoint"]
fn model_state_file() {
    /// Decoded rows verified across snapshot restore and appends.
    const ROWS: usize = 24;
    /// Maximum prompt token capacity for state-file verification.
    const MAX_PROMPT: usize = 4096;
    /// Byte offset inside the first state part flipped for CRC corruption testing.
    const CORRUPT_OFFSET: u64 = 16_384 + 8;

    let Some(checkpoint) = require_env("EREMITE_CHECKPOINT") else {
        return;
    };
    let experts = opt_env("EREMITE_EXPERTS");
    let memory_gib = opt_env_f64("EREMITE_STATE_MEMORY_GIB", 32.0);
    let draft = opt_env_i32("EREMITE_STATE_DRAFT", 0);
    let lookup = opt_env_i32("EREMITE_STATE_LOOKUP", 0);
    let with_image = env_flag("EREMITE_STATE_IMAGE");
    let long_prompt = env_flag("EREMITE_STATE_LONG");
    let with_unload = env_flag("EREMITE_STATE_UNLOAD");
    let packed = i32::from(env_flag("EREMITE_STATE_PACKED_ROWS"));
    let fp8_kv = env_flag("EREMITE_STATE_FP8_KV");
    assert!(
        !(fp8_kv && (packed != 0 || experts.is_some())),
        "EREMITE_STATE_FP8_KV cannot be combined with EREMITE_STATE_PACKED_ROWS or EREMITE_EXPERTS"
    );

    if run_isolated_if_parent("engine_llm::model_state_file") {
        return;
    }
    let _guard = one_model();
    run_on_engine_stack(move || {
        let temp_dir = TempDirGuard::new("eremite-state-file-model");
        let c_dir = to_cstring(&checkpoint);
        let c_experts = experts.as_deref().map(to_cstring);

        let mut options = zeroed_options();
        options.ctx = 8192;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;
        options.draft = draft;
        options.lookup = lookup;
        if fp8_kv {
            options.family.inkling2.fp8_kv = 1;
        } else {
            if let Some(ref exp) = c_experts {
                options.family.deepseek.experts = exp.as_ptr();
            }
            options.family.deepseek.packed_state_rows = packed;
        }

        // SAFETY: Runs state/snapshot disk serialization against live `ModelOps` handles.
        unsafe {
            let process_memory = memory_new();
            expert_store_set_memory(
                process_memory,
                MemorySettings {
                    model_gib: memory_gib,
                    reserve_gib: 10.0,
                    ..MemorySettings::default()
                },
            );
            let gpu = open_gpu(process_memory);
            let model = model_open(process_memory, gpu, c_dir.as_ptr(), &raw const options);
            assert!(!model.is_null(), "model loads for state_file check");
            let ops_ptr = (*model).ops;
            let sf_ops = ops_ptr.cast::<StateFileModelOps>();
            let ops = &*ops_ptr;
            let vocab = (ops.vocab_size.expect("vocab_size"))() as usize;
            assert!(
                ops.write_state_regions.is_some()
                    && ops.write_snapshot_parts.is_some()
                    && ops.snapshot_new_empty.is_some(),
                "model family implements state and snapshot serialization callbacks"
            );
            let state_new = ops.state_new.expect("state_new");
            let state_free = ops.state_free.expect("state_free");
            let state_copy = ops.state_copy.expect("state_copy");
            let prefill = ops.prefill.expect("prefill");
            let decode_rows = ops.decode_rows.expect("decode_rows");
            let snapshot_take = ops.snapshot_take.expect("snapshot_take");
            let snapshot_restore = ops.snapshot_restore.expect("snapshot_restore");
            let snapshot_free = ops.snapshot_free.expect("snapshot_free");
            let snapshot_logits = ops.snapshot_logits.expect("snapshot_logits");
            let render_chat_turn = ops.render_chat_turn.expect("render_chat_turn");
            let resized_cap = (3 * MAX_PROMPT / 2) as c_int;

            let tk = tokenizer_open(c_dir.as_ptr(), ops.media_token);
            let base_sentence =
                "Tell a short story about a lighthouse keeper who finds a letter in a bottle. ";
            let mut prompt_body = String::new();
            if long_prompt {
                for _ in 0..48 {
                    if prompt_body.len() + base_sentence.len() >= 4096 {
                        break;
                    }
                    prompt_body.push_str(base_sentence);
                }
            } else {
                prompt_body.push_str(base_sentence);
            }
            let c_body = to_cstring(&prompt_body);
            let mut text = vec![0 as c_char; 8192];
            render_chat_turn(
                text.as_mut_ptr(),
                text.len(),
                c_body.as_ptr(),
                c_int::from(with_image),
                0,
            );
            let mut tokens = vec![0 as c_int; MAX_PROMPT + ROWS + 1];
            let mut n = tokenizer_encode_prompt(
                tk,
                text.as_ptr(),
                tokens.as_mut_ptr(),
                MAX_PROMPT as c_int,
            );
            let mut im = Media::default();
            if with_image {
                let data = make_state_file_test_bmp();
                let mut error: *const c_char = c"".as_ptr();
                let prepare = ops.prepare_media.expect("prepare_media callback");
                assert_ne!(
                    prepare(
                        c_dir.as_ptr(),
                        &raw mut im,
                        data.as_ptr().cast::<c_void>(),
                        data.len(),
                        &raw mut error
                    ),
                    0,
                    "state file check: test image failed: {}",
                    cstr_lossy(error)
                );
                let mut expanded = vec![0 as c_int; MAX_PROMPT + ROWS + 1];
                let media_id = tokenizer_require_added(tk, ops.media_token);
                n = media_expand_prompt(
                    tokens.as_ptr(),
                    n,
                    &raw mut im,
                    1,
                    expanded.as_mut_ptr(),
                    MAX_PROMPT as c_int,
                    media_id,
                );
                assert!(n > 0, "media_expand_prompt succeeds");
                tokens = expanded;
                assert_ne!((ops.encode_media.expect("encode_media"))(&raw mut im), 0);
                (ops.set_prefill_media.expect("set_prefill_media"))(&raw const im, 1);
            }
            let n_usize = n as usize;
            assert!(n_usize > 8 && n_usize + ROWS <= MAX_PROMPT);
            println!(
                "{}: a prompt of {n} tokens{}",
                cstr_lossy(ops.family),
                if with_image { " with an image" } else { "" }
            );

            let live = state_new();
            let mut logits = prefill(
                live,
                tokens.as_ptr(),
                n,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            assert!(!logits.is_null(), "initial prefill succeeds");
            let prompt_end = snapshot_take(live, n, logits);

            let f_rows0 = open_temp_state_file(temp_dir.path(), "rows-0");
            let f_snap0 = open_temp_state_file(temp_dir.path(), "snap-0");
            let f_end0 = open_temp_state_file(temp_dir.path(), "end-0");
            assert!(state_file_write(sf_ops, live, 0, n, f_rows0.as_raw_fd()) > 0);
            assert!(
                snapshot_file_write(sf_ops, prompt_end, ptr::null_mut(), 0, f_snap0.as_raw_fd())
                    > 0
            );
            assert!(snapshot_file_write(sf_ops, ptr::null_mut(), live, n, f_end0.as_raw_fd()) > 0);

            let prefix = [1, n / 2, n - 1, n];
            let mut copy = [ptr::null_mut::<ModelState>(); 4];
            let mut later = [ptr::null_mut::<ModelState>(); 4];
            for (slot, &pref) in copy.iter_mut().zip(&prefix) {
                *slot = state_new();
                state_copy(*slot, live, pref);
            }

            let mut expected = vec![0.0f32; ROWS * vocab];
            tokens[n_usize] = argmax_token(core::slice::from_raw_parts(logits, vocab));
            let mut at6: *mut ModelSnapshot = ptr::null_mut();
            let f_rows1 = open_temp_state_file(temp_dir.path(), "rows-1");
            let f_end1 = open_temp_state_file(temp_dir.path(), "end-1");
            let prefix1 = [n, n + 1, n + 6, n + 12];
            for i in 0..ROWS {
                if i == 6 {
                    at6 = snapshot_take(live, n + 6, ptr::null());
                }
                if i == 12 {
                    assert!(state_file_write(sf_ops, live, n, n + 12, f_rows1.as_raw_fd()) > 0);
                    assert!(
                        snapshot_file_write(
                            sf_ops,
                            ptr::null_mut(),
                            live,
                            n + 12,
                            f_end1.as_raw_fd()
                        ) > 0
                    );
                    for (slot, &pref) in later.iter_mut().zip(&prefix1) {
                        *slot = state_new();
                        state_copy(*slot, live, pref);
                    }
                }
                let pos = n + (i as c_int);
                let tok = tokens[n_usize + i];
                logits = decode_rows(&raw const live, &raw const tok, &raw const pos, 1);
                assert!(!logits.is_null(), "decode step succeeds");
                let row = core::slice::from_raw_parts(logits, vocab);
                expected[i * vocab..(i + 1) * vocab].copy_from_slice(row);
                tokens[n_usize + i + 1] = argmax_token(row);
            }
            println!(
                "decoded {ROWS} rows: logits {:016x}",
                hash_logits_slice(&expected)
            );

            // Check prefix equivalence for 1 part and 2 appended parts.
            let mut same = 0usize;
            for (&pref, &copied) in prefix.iter().zip(&copy) {
                let s = read_state_rows_resized(ops_ptr, &[f_rows0.as_raw_fd()], pref, resized_cap);
                assert!(!s.is_null());
                same += usize::from(states_have_same_rows(ops, s, copied, pref));
                state_free(s);
                state_free(copied);
            }
            println!(
                "one part: {same} of 4 prefixes (1, {}, {}, {n}) hold state_copy's rows",
                n / 2,
                n - 1
            );
            assert_eq!(same, 4);

            let chain2 = [f_rows0.as_raw_fd(), f_rows1.as_raw_fd()];
            same = 0;
            for (&pref, &copied) in prefix1.iter().zip(&later) {
                let s = read_state_rows_resized(ops_ptr, &chain2, pref, resized_cap);
                assert!(!s.is_null());
                same += usize::from(states_have_same_rows(ops, s, copied, pref));
                state_free(s);
                state_free(copied);
            }
            println!(
                "an append: {same} of 4 prefixes ({n}, {}, {}, {}) hold state_copy's rows",
                n + 1,
                n + 6,
                n + 12
            );
            assert_eq!(same, 4);

            // Continue decoding from saved prompt-end snapshot, live end, and appended end.
            let decoded_toks = &tokens[n_usize..=n_usize + ROWS];
            let s = read_state_rows_resized(ops_ptr, &[f_rows0.as_raw_fd()], n, resized_cap);
            assert!(!s.is_null());
            let read_back =
                restore_snapshot_from_fd(ops_ptr, s, f_snap0.as_raw_fd(), &tokens, n, true);
            let saved_logits = snapshot_logits(read_back);
            let orig_logits = snapshot_logits(prompt_end);
            assert!(
                !saved_logits.is_null()
                    && floats_bit_equal(
                        core::slice::from_raw_parts(saved_logits, vocab),
                        core::slice::from_raw_parts(orig_logits, vocab)
                    )
            );
            same = count_matching_decoded_rows(ops, s, decoded_toks, n, 0..ROWS, &expected, vocab);
            println!(
                "from the saved prompt end: its logits as taken; {same} of {ROWS} decoded rows' logits identical"
            );
            assert_eq!(same, ROWS);
            snapshot_free(read_back);
            state_free(s);

            let s = read_state_rows_resized(ops_ptr, &[f_rows0.as_raw_fd()], n, resized_cap);
            assert!(!s.is_null());
            let _ = restore_snapshot_from_fd(ops_ptr, s, f_end0.as_raw_fd(), &tokens, n, false);
            same = count_matching_decoded_rows(ops, s, decoded_toks, n, 0..ROWS, &expected, vocab);
            println!("from the end written from the live state: {same} of {ROWS} rows identical");
            assert_eq!(same, ROWS);
            state_free(s);

            let s = read_state_rows_resized(ops_ptr, &chain2, n + 12, resized_cap);
            assert!(!s.is_null());
            let _ =
                restore_snapshot_from_fd(ops_ptr, s, f_end1.as_raw_fd(), &tokens, n + 12, false);
            same = count_matching_decoded_rows(ops, s, decoded_toks, n, 12..ROWS, &expected, vocab);
            println!(
                "from an append's end: {same} of {} rows identical",
                ROWS - 12
            );
            assert_eq!(same, ROWS - 12);
            state_free(s);

            // Rewind at n + 6 with a divergent branch.
            let other = read_state_rows_resized(ops_ptr, &chain2, n + 6, resized_cap);
            assert!(!other.is_null());
            snapshot_restore(other, at6);
            let mut u = decoded_toks.to_vec();
            for &cand in &decoded_toks[..6] {
                if u[6] == decoded_toks[6] {
                    u[6] = cand;
                }
            }
            if u[6] == decoded_toks[6] {
                u[6] = if decoded_toks[6] + 1 < (vocab as c_int) {
                    decoded_toks[6] + 1
                } else {
                    decoded_toks[6] - 1
                };
            }
            let f_rows2 = open_temp_state_file(temp_dir.path(), "rows-2");
            let f_end2 = open_temp_state_file(temp_dir.path(), "end-2");
            let other_copy = state_new();
            let other_early = state_new();
            let mut other_expected = vec![0.0f32; ROWS * vocab];
            for i in 6..16 {
                if i == 12 {
                    assert!(
                        state_file_write(sf_ops, other, n + 6, n + 12, f_rows2.as_raw_fd()) > 0
                    );
                    assert!(
                        snapshot_file_write(
                            sf_ops,
                            ptr::null_mut(),
                            other,
                            n + 12,
                            f_end2.as_raw_fd()
                        ) > 0
                    );
                    state_copy(other_copy, other, n + 12);
                    state_copy(other_early, other, n + 9);
                }
                let pos = n + (i as c_int);
                let tok = u[i];
                logits = decode_rows(&raw const other, &raw const tok, &raw const pos, 1);
                assert!(!logits.is_null());
                let row = core::slice::from_raw_parts(logits, vocab);
                other_expected[i * vocab..(i + 1) * vocab].copy_from_slice(row);
                u[i + 1] = argmax_token(row);
            }
            let chain3 = [
                f_rows0.as_raw_fd(),
                f_rows1.as_raw_fd(),
                f_rows2.as_raw_fd(),
            ];
            let s = read_state_rows_resized(ops_ptr, &chain3, n + 12, resized_cap);
            assert!(!s.is_null() && states_have_same_rows(ops, s, other_copy, n + 12));
            let early = read_state_rows_resized(ops_ptr, &chain3, n + 9, resized_cap);
            assert!(!early.is_null() && states_have_same_rows(ops, early, other_early, n + 9));
            let mut rewound = Vec::with_capacity(n_usize + u.len());
            rewound.extend_from_slice(&tokens[..n_usize]);
            rewound.extend_from_slice(&u);
            let _ =
                restore_snapshot_from_fd(ops_ptr, s, f_end2.as_raw_fd(), &rewound, n + 12, false);
            same = count_matching_decoded_rows(ops, s, &u, n, 12..16, &other_expected, vocab);
            println!(
                "a part from an earlier position: rows as state_copy's at {} and {}; {same} of 4 rows identical",
                n + 12,
                n + 9
            );
            assert_eq!(same, 4);

            // Shared-prefix load keeping live prefix pages in RAM.
            let shared_load = state_new();
            assert!(!shared_load.is_null());
            state_copy(shared_load, live, n);
            assert_eq!(
                state_file_read_from(
                    sf_ops,
                    shared_load,
                    n,
                    n + 12,
                    chain3.as_ptr(),
                    chain3.len() as c_int
                ),
                0
            );
            assert!(states_have_same_rows(ops, shared_load, other_copy, n + 12));
            if let (Some(copy_bytes), Some(state_bytes_fn)) =
                (ops.state_copy_bytes, ops.state_bytes)
                && copy_bytes(live, n, n + 12) < state_bytes_fn(ptr::null(), n + 12)
            {
                let full_bytes = state_bytes_fn(ptr::null(), n + 12);
                let shared_bytes = state_bytes_fn(shared_load, n + 12);
                assert!(shared_bytes < full_bytes);
                println!(
                    "shared-prefix load RAM: {:.2} MiB vs {:.2} MiB unshared",
                    (shared_bytes as f64) / MIB,
                    (full_bytes as f64) / MIB
                );
            }
            let _ = restore_snapshot_from_fd(
                ops_ptr,
                shared_load,
                f_end2.as_raw_fd(),
                &rewound,
                n + 12,
                false,
            );
            let same_shared = count_matching_decoded_rows(
                ops,
                shared_load,
                &u,
                n,
                12..16,
                &other_expected,
                vocab,
            );
            println!(
                "shared-prefix load from {n} to {}: {same_shared} of 4 rows identical",
                n + 12
            );
            assert_eq!(same_shared, 4);
            state_free(shared_load);
            state_free(s);
            state_free(early);
            state_free(other_copy);
            state_free(other_early);

            // Damaged block must be refused and recover when flipped back.
            flip_file_bit(&f_rows0, CORRUPT_OFFSET);
            assert!(
                read_state_rows_resized(ops_ptr, &[f_rows0.as_raw_fd()], n, resized_cap).is_null()
            );
            flip_file_bit(&f_rows0, CORRUPT_OFFSET);
            let repaired = read_state_rows_resized(ops_ptr, &[f_rows0.as_raw_fd()], n, resized_cap);
            assert!(!repaired.is_null());
            state_free(repaired);
            println!("a damaged block is refused");

            if with_unload {
                let length = n + (ROWS as c_int);
                let f_rows9 = open_temp_state_file(temp_dir.path(), "rows-9");
                let f_end9 = open_temp_state_file(temp_dir.path(), "end-9");
                let freed = memory_unload(&raw mut (*model).memory);
                println!("unloaded {:.2} GiB", (freed as f64) / GIB);
                assert!(state_file_write(sf_ops, live, 0, length, f_rows9.as_raw_fd()) > 0);
                assert!(
                    snapshot_file_write(sf_ops, ptr::null_mut(), live, length, f_end9.as_raw_fd())
                        > 0
                );
                assert_ne!(model_load(model, &raw const options), 0);
                let s_rel =
                    read_state_rows_resized(ops_ptr, &[f_rows9.as_raw_fd()], length, resized_cap);
                assert!(!s_rel.is_null());
                let _ = restore_snapshot_from_fd(
                    ops_ptr,
                    s_rel,
                    f_end9.as_raw_fd(),
                    &tokens,
                    length,
                    false,
                );
                let mut rel_same = 0usize;
                let mut w = tokens[n_usize + ROWS];
                for i in 0..4 {
                    let pos = length + i;
                    let live_lg = decode_rows(&raw const live, &raw const w, &raw const pos, 1);
                    assert!(!live_lg.is_null());
                    let want = core::slice::from_raw_parts(live_lg, vocab).to_vec();
                    let rel_lg = decode_rows(&raw const s_rel, &raw const w, &raw const pos, 1);
                    assert!(!rel_lg.is_null());
                    if floats_bit_equal(core::slice::from_raw_parts(rel_lg, vocab), &want) {
                        rel_same += 1;
                    }
                    w = argmax_token(&want);
                }
                println!("written while unloaded: {rel_same} of 4 rows identical after the reload");
                assert_eq!(rel_same, 4);
                state_free(s_rel);
            }

            if with_image {
                media_free(&raw mut im);
            }
            snapshot_free(prompt_end);
            snapshot_free(at6);
            state_free(other);
            state_free(live);
            tokenizer_close(tk);
            println!("state file checks passed");
        }
    });
}

/// Tracks intermediate partial images emitted during one image generation call.
struct PartialImages {
    /// Expected width of each decoded partial image in pixels.
    width: c_int,
    /// Expected height of each decoded partial image in pixels.
    height: c_int,
    /// Number of partial images received so far.
    count: c_int,
    /// Remains `true` while every partial image matches the next index and target dimensions.
    in_order_and_sized: bool,
}

/// Callback verifying each emitted partial image's sequential index and decoded size.
///
/// # Safety
/// `context` must point to a live [`PartialImages`] struct and `data` must hold `len` bytes.
unsafe extern "C" fn keep_partial_image(
    context: *mut c_void,
    data: *const u8,
    len: usize,
    index: c_int,
) {
    // SAFETY: Caller passes a valid `PartialImages` pointer and encoded image slice.
    unsafe {
        let partials = &mut *context.cast::<PartialImages>();
        let mut width: c_int = 0;
        let mut height: c_int = 0;
        let mut why: *const c_char = ptr::null();
        let pixels = image_decode_rgb(
            data.cast::<c_void>(),
            len,
            &raw mut width,
            &raw mut height,
            &raw mut why,
        );
        if pixels.is_null()
            || index != partials.count
            || width != partials.width
            || height != partials.height
        {
            partials.in_order_and_sized = false;
        }
        libc::free(pixels.cast::<c_void>());
        partials.count += 1;
    }
}

/// Tests MiniMax-H3-Image end-to-end through the public `eremite_*` runtime API.
///
/// Covers registration validation, limits, sync/stream T2I (PNG/JPEG), non-32 exact resizing,
/// long prompt truncation, cancellation, optional reference and masked editing, transparent
/// backgrounds, partial images, idle unload, and tight memory limit refusal.
///
/// Ports `tests/model/engine_image.c`.
///
/// Required env vars:
/// - `EREMITE_MINIMAX_H3_MODEL_DIR`
/// - `EREMITE_MINIMAX_H3_TEXT_ENCODER`
/// - `EREMITE_MINIMAX_H3_DIT` (or `EREMITE_MINIMAX_H3_IMAGE_DIT`)
/// - `EREMITE_MINIMAX_H3_VAE` (or `EREMITE_MINIMAX_H3_IMAGE_VAE`)
///
/// Optional env var: `EREMITE_MINIMAX_H3_REF_IMAGE` (enables reference and masked edit checks).
#[test]
#[ignore = "requires local checkpoint"]
fn model_engine_image() {
    /// Default square side length for automatic transparent background generation.
    const AUTO_SIDE: c_int = 2048;
    /// Repeat count producing ~4800 tokens (past the 4096-token limit).
    const LONG_REPEATS: usize = 1200;

    let Some(model_dir) = require_env("EREMITE_MINIMAX_H3_MODEL_DIR") else {
        return;
    };
    let Some(te_path) = require_env("EREMITE_MINIMAX_H3_TEXT_ENCODER") else {
        return;
    };
    let Some(dit_path) = require_env_any(IMAGE_DIT_ENVS) else {
        return;
    };
    let Some(vae_path) = require_env_any(IMAGE_VAE_ENVS) else {
        return;
    };
    let ref_path = opt_env("EREMITE_MINIMAX_H3_REF_IMAGE");
    if run_isolated_if_parent("engine_llm::model_engine_image") {
        return;
    }
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&model_dir);
        let c_te = to_cstring(&te_path);
        let c_dit = to_cstring(&dit_path);
        let c_vae = to_cstring(&vae_path);

        // SAFETY: Drives `eremite_*` image APIs on this dedicated engine thread and frees C outputs.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                reserve_gb: 4.0,
                ..EremiteProcess::default()
            };
            checks.check(
                eremite_init(&raw const proc_cfg) == 0,
                "eremite_init succeeds",
            );

            let full_paths = EremiteMinimaxH3Config {
                text_encoder: c_te.as_ptr(),
                dit: c_dit.as_ptr(),
                vae: c_vae.as_ptr(),
            };
            let bad_missing = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 4096,
                minimax_h3: EremiteMinimaxH3Config {
                    dit: ptr::null(),
                    ..full_paths
                },
                ..EremiteConfig::default()
            };
            checks.check(
                eremite_open(&raw const bad_missing).is_null(),
                "eremite_open rejects image model missing dit path",
            );

            let bad_draft = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 4096,
                deepseek: EremiteDeepSeekConfig {
                    draft: 2,
                    ..EremiteDeepSeekConfig::default()
                },
                minimax_h3: full_paths,
                ..EremiteConfig::default()
            };
            checks.check(
                eremite_open(&raw const bad_draft).is_null(),
                "eremite_open rejects image model with draft option",
            );

            let bad_ctx = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 4097,
                minimax_h3: full_paths,
                ..EremiteConfig::default()
            };
            checks.check(
                eremite_open(&raw const bad_ctx).is_null(),
                "eremite_open rejects image model ctx above max_prompt_tokens",
            );

            let cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: 0,
                minimax_h3: full_paths,
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const cfg);
            checks.check(
                !m.is_null(),
                "eremite_open registers MiniMax-H3-Image with default ctx",
            );
            if m.is_null() {
                checks.finish();
                return;
            }
            checks.check(
                eremite_is_image_model(m) == 1 && eremite_is_decision_model(m) == 0,
                "model reports image kind and not decision kind",
            );
            let mut lim = EremiteImageLimits::default();
            checks.check(
                eremite_image_model_limits(ptr::null(), &raw mut lim) == 0
                    && eremite_image_model_limits(m, &raw mut lim) == 1
                    && lim.max_prompt_tokens == 4096
                    && lim.inference_steps == 6
                    && lim.max_request_pixels == (32i64 << 20),
                "eremite_image_model_limits requires an opened image model",
            );
            checks.check(
                eremite_is_loaded(m) == 0,
                "weights are not loaded before eremite_load",
            );
            checks.check(
                !eremite_model_tokenizer(m).is_null(),
                "model tokenizer opens from tokenizer subfolder",
            );

            let t0 = monotonic_seconds();
            let loaded = eremite_load(m);
            println!(
                "eremite_load: {} in {:.2} s",
                if loaded != 0 { "ok" } else { "failed" },
                monotonic_seconds() - t0
            );
            checks.check(
                loaded == 1 && eremite_is_loaded(m) == 1,
                "eremite_load brings core T2I weights resident",
            );

            eremite_refresh_stats();
            let mut st = EremiteStats::default();
            eremite_read_stats(m, &raw mut st);
            println!(
                "loaded stats: dense={:.2} GiB required={:.2} GiB workspace={:.2} MiB",
                (st.dense_bytes as f64) / GIB,
                (st.required_bytes as f64) / GIB,
                (st.model_workspace as f64) / MIB
            );
            checks.check(
                st.dense_bytes > (13u64 << 30) && st.required_bytes > (20u64 << 30),
                "stats report resident weights and > 20 GiB minimum stage requirement",
            );

            // 1. Synchronous T2I at non-32 size 500x500 PNG.
            let req_png = EremiteImageRequest {
                prompt: c"A red ceramic mug on a white studio table.".as_ptr(),
                width: 500,
                height: 500,
                min_generation_area: 1024,
                format: EREMITE_IMAGE_PNG,
                seed: 11,
                ..EremiteImageRequest::default()
            };
            let mut res = EremiteImageResult::default();
            let t1 = monotonic_seconds();
            let ok_png = eremite_generate_image(m, &raw const req_png, &raw mut res);
            println!(
                "sync T2I 500x500 PNG: ok={ok_png} len={} in {:.2} s",
                res.len,
                monotonic_seconds() - t1
            );
            let mut dec_w: c_int = 0;
            let mut dec_h: c_int = 0;
            let mut derr: *const c_char = ptr::null();
            let dec = if ok_png != 0 {
                image_decode_rgb(
                    res.data.cast::<c_void>(),
                    res.len,
                    &raw mut dec_w,
                    &raw mut dec_h,
                    &raw mut derr,
                )
            } else {
                ptr::null_mut()
            };
            checks.check(
                ok_png != 0
                    && !dec.is_null()
                    && dec_w == 500
                    && dec_h == 500
                    && res.prompt_tokens > 0
                    && res.prefill_seconds > 0.0
                    && res.image_seconds > 0.0,
                "sync T2I PNG decodes to exact 500x500 with prompt tokens and timings",
            );
            let first_prompt_tokens = res.prompt_tokens;
            libc::free(dec.cast::<c_void>());
            eremite_image_result_free(&raw mut res);

            eremite_refresh_stats();
            eremite_read_stats(m, &raw mut st);
            checks.check(
                st.prefill_rows == (first_prompt_tokens as u64)
                    && st.generated_images == 1
                    && st.image_steps == 6
                    && st.image_seconds > 0.0
                    && st.image_stage == EREMITE_IMAGE_STAGE_NONE
                    && st.prefill_layer == 0
                    && st.image_step == 0
                    && st.decode_rows == 0,
                "stats separate prompt prefill tokens from image counts and steps",
            );

            // 2. Stream T2I at 512x512 JPEG (quality 90).
            let stream = eremite_stream_new(m);
            let req_jpg = EremiteImageRequest {
                prompt: c"A blue glass bottle in bright sunlight.".as_ptr(),
                width: 512,
                height: 512,
                min_generation_area: 1024,
                format: EREMITE_IMAGE_JPEG,
                quality: 90,
                seed: 22,
                ..EremiteImageRequest::default()
            };
            eremite_stream_generate_image(stream, &raw const req_jpg);
            let t2 = monotonic_seconds();
            let done = eremite_run_streams(&raw const stream, 1);
            let ok_jpg = eremite_stream_image_result(stream, &raw mut res);
            println!(
                "stream T2I 512x512 JPEG: done={done} ok={ok_jpg} len={} in {:.2} s",
                res.len,
                monotonic_seconds() - t2
            );
            dec_w = 0;
            dec_h = 0;
            derr = ptr::null();
            let dec_jpg = if ok_jpg != 0 {
                image_decode_rgb(
                    res.data.cast::<c_void>(),
                    res.len,
                    &raw mut dec_w,
                    &raw mut dec_h,
                    &raw mut derr,
                )
            } else {
                ptr::null_mut()
            };
            let has_soi =
                !res.data.is_null() && res.len > 2 && *res.data == 0xff && *res.data.add(1) == 0xd8;
            checks.check(
                done == 0
                    && ok_jpg != 0
                    && has_soi
                    && !dec_jpg.is_null()
                    && dec_w == 512
                    && dec_h == 512,
                "stream T2I JPEG has SOI marker and decodes to 512x512",
            );
            libc::free(dec_jpg.cast::<c_void>());
            eremite_image_result_free(&raw mut res);

            // 3. Invalid client input reports `invalid_input = 1`.
            let garbage = [0x00u8, 0x01, 0x02, 0x03];
            let bad_ref = EremiteImageInput {
                data: garbage.as_ptr(),
                len: garbage.len(),
            };
            let req_bad = EremiteImageRequest {
                prompt: c"edit".as_ptr(),
                width: 512,
                height: 512,
                min_generation_area: 1024,
                format: EREMITE_IMAGE_PNG,
                refs: &raw const bad_ref,
                ref_count: 1,
                ..EremiteImageRequest::default()
            };
            let ok_bad = eremite_generate_image(m, &raw const req_bad, &raw mut res);
            checks.check(
                ok_bad == 0 && res.data.is_null() && res.invalid_input == 1 && res.error[0] != 0,
                "corrupt reference image fails cleanly with invalid_input=1",
            );
            eremite_image_result_free(&raw mut res);

            // 4. Long prompt (> 4096 tokens) truncates cleanly.
            let long_prompt = to_cstring(&"warm sunlit wooden table ".repeat(LONG_REPEATS));
            let req_long = EremiteImageRequest {
                prompt: long_prompt.as_ptr(),
                width: 256,
                height: 256,
                min_generation_area: 1024,
                format: EREMITE_IMAGE_PNG,
                seed: 33,
                ..EremiteImageRequest::default()
            };
            let ok_long = eremite_generate_image(m, &raw const req_long, &raw mut res);
            checks.check(
                ok_long != 0 && !res.data.is_null() && res.len > 0,
                "prompt longer than 4096 tokens truncates and generates cleanly",
            );
            eremite_image_result_free(&raw mut res);

            // 5. Cooperative stream cancellation returns cleanly without `invalid_input`.
            eremite_stream_generate_image(stream, &raw const req_png);
            eremite_stream_cancel(stream);
            let done_c = eremite_run_streams(&raw const stream, 1);
            let ok_c = eremite_stream_image_result(stream, &raw mut res);
            checks.check(
                done_c == 0 && ok_c == 0 && res.data.is_null() && res.invalid_input == 0,
                "cancelled image stream returns cleanly without invalid_input",
            );
            eremite_image_result_free(&raw mut res);

            eremite_refresh_stats();
            eremite_read_stats(m, &raw mut st);
            println!(
                "idle workspace after the calls: {:.2} MiB",
                (st.model_workspace as f64) / MIB
            );
            checks.check(
                st.model_workspace == 0,
                "an idle image model counts no workspace after its calls",
            );

            // 6. Optional reference image editing and masked edits.
            if let Some(path) = &ref_path {
                let rdata = fs::read(path).expect("read reference image");
                let ref_in = EremiteImageInput {
                    data: rdata.as_ptr(),
                    len: rdata.len(),
                };
                let mut ref_w: c_int = 0;
                let mut ref_h: c_int = 0;
                let mut fit_w: c_int = 0;
                let mut fit_h: c_int = 0;
                let mut size_error = [0 as c_char; EREMITE_IMAGE_ERROR_BYTES];
                checks.check(
                    eremite_image_read_size(
                        rdata.as_ptr(),
                        rdata.len(),
                        &raw mut ref_w,
                        &raw mut ref_h,
                        size_error.as_mut_ptr(),
                        size_error.len(),
                    ) != 0
                        && eremite_image_fit_size(
                            m,
                            ref_w,
                            ref_h,
                            &raw mut fit_w,
                            &raw mut fit_h,
                            size_error.as_mut_ptr(),
                            size_error.len(),
                        ) != 0
                        && fit_w == ref_w
                        && fit_h == ref_h,
                    "the reference image's size reads and fits the model as it is",
                );

                let req_edit = EremiteImageRequest {
                    prompt: c"Keep <Picture 1> unchanged with warm golden lighting.".as_ptr(),
                    width: 512,
                    height: 512,
                    min_generation_area: 1024,
                    format: EREMITE_IMAGE_PNG,
                    seed: 42,
                    refs: &raw const ref_in,
                    ref_count: 1,
                    ..EremiteImageRequest::default()
                };
                eremite_stream_generate_image(stream, &raw const req_edit);
                let t3 = monotonic_seconds();
                let done_e = eremite_run_streams(&raw const stream, 1);
                let ok_e = eremite_stream_image_result(stream, &raw mut res);
                println!(
                    "stream edit 512x512 PNG: done={done_e} ok={ok_e} len={} in {:.2} s{}{}",
                    res.len,
                    monotonic_seconds() - t3,
                    if ok_e != 0 { "" } else { ": " },
                    buf_cstr_lossy(&res.error)
                );
                dec_w = 0;
                dec_h = 0;
                derr = ptr::null();
                let dec_e = if ok_e != 0 {
                    image_decode_rgb(
                        res.data.cast::<c_void>(),
                        res.len,
                        &raw mut dec_w,
                        &raw mut dec_h,
                        &raw mut derr,
                    )
                } else {
                    ptr::null_mut()
                };
                checks.check(
                    done_e == 0
                        && ok_e != 0
                        && !dec_e.is_null()
                        && dec_w == 512
                        && dec_h == 512
                        && res.prompt_tokens > 256
                        && res.prefill_seconds > 0.0
                        && res.image_seconds > 0.0,
                    "stream edit produces 512x512 PNG and counts reference vision tokens",
                );
                libc::free(dec_e.cast::<c_void>());
                eremite_image_result_free(&raw mut res);

                eremite_refresh_stats();
                eremite_read_stats(m, &raw mut st);
                println!(
                    "after edit dense={:.2} GiB prefill_rows={} images={} steps={}",
                    (st.dense_bytes as f64) / GIB,
                    st.prefill_rows,
                    st.generated_images,
                    st.image_steps
                );
                checks.check(
                    st.dense_bytes > (20u64 << 30)
                        && st.generated_images == 4
                        && st.image_steps == 24
                        && st.decode_rows == 0,
                    "stats report edit weights, 4 images, 24 steps and 0 decode rows",
                );

                // Opaque bottom-half masked edit.
                let mut orig_w: c_int = 0;
                let mut orig_h: c_int = 0;
                let mut orig_err: *const c_char = ptr::null();
                let orig = image_decode_rgb(
                    rdata.as_ptr().cast::<c_void>(),
                    rdata.len(),
                    &raw mut orig_w,
                    &raw mut orig_h,
                    &raw mut orig_err,
                );
                let ow = orig_w.max(0) as usize;
                let oh = orig_h.max(0) as usize;
                let mut mask_px = vec![0u8; ow * oh * 4];
                for y in 0..oh {
                    let alpha = if y < oh / 2 { 0u8 } else { 255u8 };
                    let row = &mut mask_px[y * ow * 4..(y + 1) * ow * 4];
                    for px in row.as_chunks_mut::<4>().0 {
                        px[3] = alpha;
                    }
                }
                let mut mask_len: usize = 0;
                let mut mask_err: *const c_char = ptr::null();
                let mask_png = image_encode_png_rgba(
                    mask_px.as_ptr(),
                    orig_w,
                    orig_h,
                    &raw mut mask_len,
                    &raw mut mask_err,
                );
                let mut req_masked = EremiteImageRequest {
                    prompt: c"Turn <Picture 1> into a pencil sketch.".as_ptr(),
                    width: orig_w,
                    height: orig_h,
                    min_generation_area: 1024,
                    format: EREMITE_IMAGE_PNG,
                    seed: 5,
                    refs: &raw const ref_in,
                    ref_count: 1,
                    mask: EremiteImageInput {
                        data: mask_png,
                        len: mask_len,
                    },
                    ..EremiteImageRequest::default()
                };
                let ok_masked = eremite_generate_image(m, &raw const req_masked, &raw mut res);
                let mut out_w: c_int = 0;
                let mut out_h: c_int = 0;
                let mut out_err: *const c_char = ptr::null();
                let out_px = if ok_masked != 0 {
                    image_decode_rgb(
                        res.data.cast::<c_void>(),
                        res.len,
                        &raw mut out_w,
                        &raw mut out_h,
                        &raw mut out_err,
                    )
                } else {
                    ptr::null_mut()
                };
                let top = ow * (oh / 2) * 3;
                let all = ow * oh * 3;
                println!(
                    "masked edit {orig_w}x{orig_h}: ok={ok_masked} {}",
                    if ok_masked != 0 {
                        String::new()
                    } else {
                        buf_cstr_lossy(&res.error)
                    }
                );
                let bottom_kept = !orig.is_null()
                    && !mask_png.is_null()
                    && ok_masked != 0
                    && !out_px.is_null()
                    && out_w == orig_w
                    && out_h == orig_h
                    && core::slice::from_raw_parts(out_px.add(top), all - top)
                        == core::slice::from_raw_parts(orig.add(top), all - top);
                checks.check(
                    bottom_kept,
                    "a masked edit keeps the reference's pixels where the mask is opaque",
                );
                libc::free(out_px.cast::<c_void>());
                eremite_image_result_free(&raw mut res);

                // Transparent masked edit.
                req_masked.background = EREMITE_IMAGE_BACKGROUND_TRANSPARENT;
                let ok_masked_clear =
                    eremite_generate_image(m, &raw const req_masked, &raw mut res);
                let out_px2 = if ok_masked_clear != 0 {
                    image_decode_rgb(
                        res.data.cast::<c_void>(),
                        res.len,
                        &raw mut out_w,
                        &raw mut out_h,
                        &raw mut out_err,
                    )
                } else {
                    ptr::null_mut()
                };
                let out_alpha = if ok_masked_clear != 0 {
                    image_decode_alpha(
                        res.data.cast::<c_void>(),
                        res.len,
                        &raw mut out_w,
                        &raw mut out_h,
                        &raw mut out_err,
                    )
                } else {
                    ptr::null_mut()
                };
                let pixels = ow * oh;
                let first_kept = ow * (oh / 2);
                let kept_opaque = if !out_alpha.is_null() {
                    core::slice::from_raw_parts(out_alpha.add(first_kept), pixels - first_kept)
                        .iter()
                        .filter(|&&a| a == 255)
                        .count()
                } else {
                    0
                };
                println!(
                    "transparent masked edit {orig_w}x{orig_h}: ok={ok_masked_clear} {}",
                    if ok_masked_clear != 0 {
                        String::new()
                    } else {
                        buf_cstr_lossy(&res.error)
                    }
                );
                let clear_masked_ok = !orig.is_null()
                    && !out_px2.is_null()
                    && !out_alpha.is_null()
                    && out_w == orig_w
                    && out_h == orig_h
                    && core::slice::from_raw_parts(out_px2.add(top), all - top)
                        == core::slice::from_raw_parts(orig.add(top), all - top)
                    && kept_opaque == pixels - first_kept
                    && *out_alpha == 0;
                checks.check(
                    clear_masked_ok,
                    "a transparent masked edit clears the edit's background and keeps the reference's pixels opaque under the mask",
                );
                libc::free(out_alpha.cast::<c_void>());
                libc::free(out_px2.cast::<c_void>());
                libc::free(mask_png.cast::<c_void>());
                libc::free(orig.cast::<c_void>());
                eremite_image_result_free(&raw mut res);
            }

            // Transparent background at default auto size (2048x2048).
            let mut req_clear = EremiteImageRequest {
                prompt: c"A red apple in the middle of the frame.".as_ptr(),
                width: AUTO_SIDE,
                height: AUTO_SIDE,
                format: EREMITE_IMAGE_PNG,
                background: EREMITE_IMAGE_BACKGROUND_TRANSPARENT,
                seed: 21,
                ..EremiteImageRequest::default()
            };
            let ok_clear = eremite_generate_image(m, &raw const req_clear, &raw mut res);
            let mut clear_w: c_int = 0;
            let mut clear_h: c_int = 0;
            let mut clear_err: *const c_char = ptr::null();
            let clear_alpha = if ok_clear != 0 {
                image_decode_alpha(
                    res.data.cast::<c_void>(),
                    res.len,
                    &raw mut clear_w,
                    &raw mut clear_h,
                    &raw mut clear_err,
                )
            } else {
                ptr::null_mut()
            };
            let (opaque_pixels, clear_pixels, corners_clear) =
                if !clear_alpha.is_null() && clear_w == AUTO_SIDE && clear_h == AUTO_SIDE {
                    let side = AUTO_SIDE as usize;
                    let total = side * side;
                    let slice = core::slice::from_raw_parts(clear_alpha, total);
                    let op = slice.iter().filter(|&&a| a == 255).count();
                    let cl = slice.iter().filter(|&&a| a == 0).count();
                    let last = total - 1;
                    let corners = slice[0] == 0
                        && slice[side - 1] == 0
                        && slice[last - (side - 1)] == 0
                        && slice[last] == 0;
                    (op, cl, corners)
                } else {
                    (0, 0, false)
                };
            println!(
                "transparent {clear_w}x{clear_h}: ok={ok_clear} clear pixels {clear_pixels}, opaque {opaque_pixels} {}",
                if ok_clear != 0 {
                    String::new()
                } else {
                    buf_cstr_lossy(&res.error)
                }
            );
            checks.check(
                !clear_alpha.is_null()
                    && clear_w == AUTO_SIDE
                    && clear_h == AUTO_SIDE
                    && corners_clear
                    && opaque_pixels > 0,
                "a transparent background clears the corners and keeps the subject",
            );
            libc::free(clear_alpha.cast::<c_void>());
            eremite_image_result_free(&raw mut res);

            // Transparent prompt past the 4096-token limit still preserves key sentence.
            let long_clear = to_cstring(&"a small red ball ".repeat(LONG_REPEATS));
            req_clear.prompt = long_clear.as_ptr();
            req_clear.width = 256;
            req_clear.height = 256;
            req_clear.min_generation_area = 1024;
            let ok_long_clear = eremite_generate_image(m, &raw const req_clear, &raw mut res);
            let long_alpha = if ok_long_clear != 0 {
                image_decode_alpha(
                    res.data.cast::<c_void>(),
                    res.len,
                    &raw mut clear_w,
                    &raw mut clear_h,
                    &raw mut clear_err,
                )
            } else {
                ptr::null_mut()
            };
            println!(
                "transparent with a long prompt: ok={ok_long_clear} {}",
                if ok_long_clear != 0 {
                    String::new()
                } else {
                    buf_cstr_lossy(&res.error)
                }
            );
            let long_corners_clear = !long_alpha.is_null()
                && clear_w == 256
                && clear_h == 256
                && *long_alpha == 0
                && *long_alpha.add(256 * 256 - 1) == 0;
            checks.check(
                long_corners_clear,
                "a transparent prompt past the token limit still clears the corners",
            );
            libc::free(long_alpha.cast::<c_void>());
            eremite_image_result_free(&raw mut res);

            // Partial images: 2 estimates in order at output size, final image identical to plain.
            let mut req_partial = req_png;
            let ok_plain = eremite_generate_image(m, &raw const req_partial, &raw mut res);
            let mut plain_w: c_int = 0;
            let mut plain_h: c_int = 0;
            let mut plain_err: *const c_char = ptr::null();
            let plain = if ok_plain != 0 {
                image_decode_rgb(
                    res.data.cast::<c_void>(),
                    res.len,
                    &raw mut plain_w,
                    &raw mut plain_h,
                    &raw mut plain_err,
                )
            } else {
                ptr::null_mut()
            };
            eremite_image_result_free(&raw mut res);

            let mut partials = PartialImages {
                width: req_png.width,
                height: req_png.height,
                count: 0,
                in_order_and_sized: true,
            };
            req_partial.partial_images = 2;
            req_partial.on_partial_image = Some(keep_partial_image);
            req_partial.partial_image_context = (&raw mut partials).cast::<c_void>();
            let ok_partial = eremite_generate_image(m, &raw const req_partial, &raw mut res);
            let mut partial_w: c_int = 0;
            let mut partial_h: c_int = 0;
            let mut partial_err: *const c_char = ptr::null();
            let with_partials = if ok_partial != 0 {
                image_decode_rgb(
                    res.data.cast::<c_void>(),
                    res.len,
                    &raw mut partial_w,
                    &raw mut partial_h,
                    &raw mut partial_err,
                )
            } else {
                ptr::null_mut()
            };
            println!(
                "partial images: ok={ok_partial} sent {} {}",
                partials.count,
                if ok_partial != 0 {
                    String::new()
                } else {
                    buf_cstr_lossy(&res.error)
                }
            );
            let partials_match = !plain.is_null()
                && !with_partials.is_null()
                && partials.count == 2
                && partials.in_order_and_sized
                && plain_w == partial_w
                && plain_h == partial_h
                && core::slice::from_raw_parts(plain, (plain_w as usize) * (plain_h as usize) * 3)
                    == core::slice::from_raw_parts(
                        with_partials,
                        (partial_w as usize) * (partial_h as usize) * 3,
                    );
            checks.check(
                partials_match,
                "two partial images come in order at the output size, and the image matches one without them",
            );
            libc::free(with_partials.cast::<c_void>());
            libc::free(plain.cast::<c_void>());
            eremite_image_result_free(&raw mut res);
            eremite_stream_free(stream);

            // 7. Idle unload releases all resident weight groups.
            let staged_required = st.required_bytes;
            eremite_set_request_running(m, 0);
            let freed = eremite_unload(m);
            println!(
                "eremite_unload freed {:.2} GiB, is_loaded={}",
                (freed as f64) / GIB,
                eremite_is_loaded(m)
            );
            checks.check(
                freed > (20u64 << 30) && eremite_is_loaded(m) == 0,
                "eremite_unload releases all weight groups cleanly",
            );

            // 8. Tight memory limit refuses oversized 4896x4896 canvas before text encoding.
            let tight_limit = staged_required + (512u64 << 20);
            eremite_set_memory_limit(tight_limit);
            let staged_loaded = eremite_load(m);
            checks.check(
                staged_loaded == 1 && eremite_is_loaded(m) == 1,
                "staged reload succeeds under tight memory limit",
            );
            eremite_refresh_stats();
            eremite_read_stats(m, &raw mut st);
            let prefill_before = st.prefill_rows;
            let req_huge = EremiteImageRequest {
                prompt: c"A wide mountain landscape.".as_ptr(),
                width: 4896,
                height: 4896,
                min_generation_area: 1024,
                format: EREMITE_IMAGE_PNG,
                seed: 55,
                ..EremiteImageRequest::default()
            };
            let ok_huge = eremite_generate_image(m, &raw const req_huge, &raw mut res);
            eremite_refresh_stats();
            eremite_read_stats(m, &raw mut st);
            let huge_err = buf_cstr_lossy(&res.error);
            println!(
                "huge canvas under {:.2} GiB limit: ok={ok_huge} prefill_delta={} err={huge_err}",
                (tight_limit as f64) / GIB,
                st.prefill_rows - prefill_before
            );
            checks.check(
                ok_huge == 0
                    && res.invalid_input == 1
                    && st.prefill_rows == prefill_before
                    && huge_err.contains("4896x4896")
                    && huge_err.contains("more than"),
                "a canvas over the memory limit is refused early as invalid input",
            );
            eremite_image_result_free(&raw mut res);
            eremite_set_request_running(m, 0);
            let _ = eremite_unload(m);
            eremite_set_memory_limit(0);
        }
        println!("engine_image checks: {} failures", checks.failure_count());
        checks.finish();
    });
}

/// Tests Inkling-2-Mini golden logits/completion, snapshots, sliding-window wrap, batching, MTP, and vision.
///
/// Ports `tests/model/inkling2.c`.
///
/// Required env var: `EREMITE_INKLING2_MODEL`.
/// Optional env var: `EREMITE_INKLING2_FP8_KV` (set to `1` to enable FP8 KV cache mode).
#[test]
#[ignore = "requires local checkpoint"]
fn model_inkling2() {
    /// Context length configured for Inkling-2-Mini.
    const CONTEXT: c_int = 4096;
    /// Memory cap in GiB.
    const MEMORY_GB: f64 = 32.0;
    /// Reserve in GiB.
    const RESERVE_GB: f64 = 2.0;
    /// Golden greedy completion length in tokens.
    const GOLDEN_STEPS: usize = 30;
    /// Leading logit count checked against the B200 reference.
    const GOLDEN_LOGIT_COUNT: usize = 5;
    /// Prompt length used for the throughput benchmark.
    const BENCH_PROMPT_TOKENS: usize = 512;
    /// Decode steps timed in the throughput benchmark.
    const BENCH_DECODE_STEPS: usize = 32;
    /// Token scratch buffer capacity.
    const MAX_TOKENS: usize = 1024;
    /// Batched decode row count.
    const BATCH_M: usize = 2;
    /// MTP draft head count per pass.
    const MTP_DRAFTS: usize = 7;
    /// Token target for the DraftChoice speculative code-generation benchmark.
    const BENCH_MTP_STEPS: usize = 256;
    /// Minimum mean drafts kept per speculative pass.
    const MIN_MTP_KEPT_PER_PASS: f64 = 1.5;
    /// BF16 cross-hardware first-step logit tolerance.
    const GOLDEN_LOGIT_TOL: f32 = 1.5;
    /// BF16 cross-schedule equivalence tolerance.
    const EQUIV_TOL: f32 = 1.5;
    /// Bit-exact snapshot and determinism tolerance.
    const EXACT_TOL: f32 = 1e-5;
    /// Reference first-step logits[:5] from B200 run.
    const GOLDEN_LOGITS: [f32; GOLDEN_LOGIT_COUNT] =
        [-12.755271, -11.535194, -16.171505, -17.790428, -19.750546];
    /// Golden prompt with system and user message tags.
    const GOLDEN_PROMPT: &str = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Explain in one sentence why the sky is usually blue.<|end_message|>";
    /// Expected 30-token BF16 greedy completion.
    const GOLDEN_COMPLETION: &str = "<|message_model|><|content_thinking|>The user asks for one sentence explanation why sky is usually blue. Need answer concise. Need ensure accuracy: Rayleigh scattering: shorter blue";
    /// Vision prompt checking color recognition on a solid red 160x160 PNG.
    const IMAGE_PROMPT: &str = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_text|>What color is this image? Answer in one word.<|end_message|>";
    /// Side length of the synthetic red vision image in pixels.
    const IMAGE_SIDE: usize = 160;
    /// Maximum tokens decoded for the vision color reply.
    const IMAGE_GEN_STEPS: usize = 48;

    let Some(checkpoint) = require_env("EREMITE_INKLING2_MODEL") else {
        return;
    };
    let fp8_kv = env_flag("EREMITE_INKLING2_FP8_KV");
    if run_isolated_if_parent("engine_llm::model_inkling2") {
        return;
    }
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);

        // SAFETY: Runs all `eremite_*` calls for Inkling-2-Mini on this dedicated engine thread.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                memory_gb: MEMORY_GB,
                reserve_gb: RESERVE_GB,
                ..EremiteProcess::default()
            };
            checks.check(eremite_init(&raw const proc_cfg) == 0, "engine initializes");

            let cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: CONTEXT,
                deepseek: EremiteDeepSeekConfig {
                    draft: MTP_DRAFTS as c_int,
                    ..EremiteDeepSeekConfig::default()
                },
                inkling2: EremiteInkling2Config {
                    fp8_kv: c_int::from(fp8_kv),
                },
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const cfg);
            let t_load0 = monotonic_seconds();
            let loaded = !m.is_null() && eremite_load(m) != 0 && eremite_is_loaded(m) != 0;
            let t_load = monotonic_seconds() - t_load0;
            checks.check(loaded, "Inkling-2-Mini loads");
            if !loaded {
                checks.finish();
                return;
            }
            let mut ident = [0u8; STATE_IDENTITY_BYTES];
            eremite_state_identity(m, ident.as_mut_ptr());
            println!(
                "loaded Inkling-2-Mini in {t_load:.2} s (drafts_per_pass={}, fp8_kv={}, state_id={:02x}{:02x}{:02x}{:02x})",
                eremite_drafts_per_pass(m),
                i32::from(fp8_kv),
                ident[0],
                ident[1],
                ident[2],
                ident[3]
            );
            checks.check(
                eremite_drafts_per_pass(m) == MTP_DRAFTS as c_int,
                "MTP draft head loads with 7 drafts per pass",
            );

            let vocab = eremite_vocab_size(m) as usize;
            let tk = eremite_model_tokenizer(m);

            // 1. Golden first-step logits and 30-token greedy completion.
            let mut prompt_ids = [0i32; MAX_TOKENS];
            let n_prompt = eremite_tokenize(
                tk,
                GOLDEN_PROMPT.as_ptr().cast::<c_char>(),
                GOLDEN_PROMPT.len(),
                TokenizeMode::Added as c_int,
                prompt_ids.as_mut_ptr(),
                MAX_TOKENS as c_int,
            );
            checks.check(n_prompt > 0, "golden prompt tokenizes");
            let n_prompt_usize = n_prompt as usize;

            let mut s = eremite_state_new(m);
            let ctx_bytes = eremite_state_bytes(m, s, CONTEXT);
            let snap_bytes = eremite_snapshot_bytes(m, 0);
            println!(
                "state@{CONTEXT}: {:.2} MiB, snapshot: {:.2} MiB",
                (ctx_bytes as f64) / MIB,
                (snap_bytes as f64) / MIB
            );
            if fp8_kv {
                checks.check(
                    ctx_bytes < 200 * 1024 * 1024 && snap_bytes < 120 * 1024 * 1024,
                    "fp8_kv halves KV cache and snapshot footprint",
                );
            }
            let mut lg = eremite_prefill(
                m,
                s,
                prompt_ids.as_ptr(),
                n_prompt,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            let first_logits = core::slice::from_raw_parts(lg, vocab).to_vec();

            let mut worst_golden = 0.0f32;
            print!("first logits[:5]:");
            for (&got, expected) in first_logits[..GOLDEN_LOGIT_COUNT].iter().zip(GOLDEN_LOGITS) {
                print!(" {got:.4} (ref {expected:.4})");
                worst_golden = worst_golden.max((got - expected).abs());
            }
            println!();
            let golden_tol = if fp8_kv { 2.5 } else { GOLDEN_LOGIT_TOL };
            checks.check(
                worst_golden < golden_tol,
                &format!(
                    "first-step logits[:5] match B200 golden (max diff {worst_golden:.4} < {golden_tol:.4})"
                ),
            );

            let mut generated = [0i32; GOLDEN_STEPS];
            let mut decoded_bytes = Vec::new();
            for (step, slot) in generated.iter_mut().enumerate() {
                *slot = argmax_token(core::slice::from_raw_parts(lg, vocab));
                let mut plen: usize = 0;
                let piece = eremite_token_bytes(tk, *slot, &raw mut plen);
                if !piece.is_null() && plen > 0 {
                    decoded_bytes
                        .extend_from_slice(core::slice::from_raw_parts(piece.cast::<u8>(), plen));
                }
                if step + 1 < GOLDEN_STEPS {
                    let pos = n_prompt + (step as c_int);
                    let tok_in = *slot;
                    lg = eremite_decode_rows(m, &raw mut s, &raw const tok_in, &raw const pos, 1);
                }
            }
            let decoded = String::from_utf8_lossy(&decoded_bytes);
            println!("greedy {GOLDEN_STEPS} tokens: {decoded}");
            if !fp8_kv {
                checks.check(
                    decoded == GOLDEN_COMPLETION,
                    "30-token greedy completion matches B200 golden verbatim",
                );
            } else {
                checks.check(
                    contains_ci(&decoded, "sky") && contains_ci(&decoded, "blue"),
                    "30-token FP8 KV greedy completion stays coherent on prompt",
                );
            }

            // 2. Stepwise decode vs prefill agreement.
            let mut s_step = eremite_state_new(m);
            let mut step_lg: *const f32 = ptr::null();
            for i in 0..n_prompt {
                let tok_in = prompt_ids[i as usize];
                step_lg =
                    eremite_decode_rows(m, &raw mut s_step, &raw const tok_in, &raw const i, 1);
            }
            let step_copy = core::slice::from_raw_parts(step_lg, vocab).to_vec();
            print!("step  logits[:5]:");
            for &v in &step_copy[..GOLDEN_LOGIT_COUNT] {
                print!(" {v:.4}");
            }
            let step_arg = argmax_token(&step_copy);
            println!(" (argmax {step_arg} vs prefill {})", generated[0]);
            let diff_step = max_abs_diff(&first_logits, &step_copy);
            let step_tol = if fp8_kv { 2.5 } else { EQUIV_TOL };
            checks.check(
                diff_step < step_tol && step_arg == generated[0],
                &format!(
                    "stepwise decode matches prefill (max diff {diff_step:.4} < {step_tol:.4})"
                ),
            );

            // 3. Snapshot capture during prefill + state_copy + snapshot_restore.
            let cap_pos = n_prompt / 2;
            let s_cap = eremite_state_new(m);
            let mut snap: *mut EremiteSnapshot = ptr::null_mut();
            let cap_full = eremite_prefill(
                m,
                s_cap,
                prompt_ids.as_ptr(),
                n_prompt,
                0,
                0,
                cap_pos,
                &raw mut snap,
                ptr::null_mut(),
                ptr::null(),
            );
            let cap_copy = core::slice::from_raw_parts(cap_full, vocab).to_vec();
            checks.check(!snap.is_null(), "prefill captures snapshot at mid-prompt");
            let diff_cap = max_abs_diff(&first_logits, &cap_copy);
            print!("cap   logits[:5]:");
            for &v in &cap_copy[..GOLDEN_LOGIT_COUNT] {
                print!(" {v:.4}");
            }
            println!(" (diff vs full {diff_cap:.4})");
            checks.check(
                diff_cap < EQUIV_TOL && argmax_token(&cap_copy) == generated[0],
                "prefill with capture matches full prefill",
            );

            let s_fork = eremite_state_new(m);
            eremite_state_copy(m, s_fork, s_cap, cap_pos);
            eremite_snapshot_restore(m, s_fork, snap);
            let fork_lg = eremite_prefill(
                m,
                s_fork,
                prompt_ids.as_ptr(),
                n_prompt,
                cap_pos,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            let fork_slice = core::slice::from_raw_parts(fork_lg, vocab);
            let diff_fork_cap = max_abs_diff(&cap_copy, fork_slice);
            print!("fork  logits[:5]:");
            for &v in &fork_slice[..GOLDEN_LOGIT_COUNT] {
                print!(" {v:.4}");
            }
            println!(" (diff vs cap {diff_fork_cap:.6})");
            checks.check(
                diff_fork_cap < EXACT_TOL,
                &format!(
                    "state_copy + snapshot_restore matches capture exactly ({diff_fork_cap:.6} < {EXACT_TOL:.6})"
                ),
            );

            // 3b. Sliding-window ring wrap-around during chunked prefill (pos > 1024).
            {
                /// Prefix length reaching the sliding-window ring boundary.
                const LONG_PREFIX: usize = 1024;
                /// Short wrap chunk exceeding the 16-slot rewind margin.
                const SHORT_WRAP: usize = 64;
                /// Long wrap chunk spanning 512 tokens across the boundary.
                const LONG_CHUNK: usize = 512;
                /// Safe verification step width used for the reference trajectory.
                const SAFE_STEP: usize = 8;
                /// Number of greedy continuation tokens checked after wrapping.
                const WRAP_CONT_STEPS: usize = 8;
                let wrap_text = "The sky looks blue because molecules in the atmosphere scatter shorter wavelengths of sunlight more strongly than longer red wavelengths. At sunset light travels through more air, leaving red and orange tones across the horizon. ";
                let mut wrap_toks = [0i32; 256];
                let n_wrap = eremite_tokenize(
                    tk,
                    wrap_text.as_ptr().cast::<c_char>(),
                    wrap_text.len(),
                    TokenizeMode::Text as c_int,
                    wrap_toks.as_mut_ptr(),
                    wrap_toks.len() as c_int,
                ) as usize;
                let mut long_ids = vec![0i32; LONG_PREFIX + LONG_CHUNK];
                for (i, slot) in long_ids[..LONG_PREFIX].iter_mut().enumerate() {
                    *slot = prompt_ids[i % n_prompt_usize];
                }
                for (i, slot) in long_ids[LONG_PREFIX..].iter_mut().enumerate() {
                    *slot = wrap_toks[i % n_wrap];
                }

                let mut s_long_a = eremite_state_new(m);
                let mut s_long_b = eremite_state_new(m);
                let _ = eremite_prefill(
                    m,
                    s_long_a,
                    long_ids.as_ptr(),
                    LONG_PREFIX as c_int,
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                let snap_1024 =
                    eremite_snapshot_take(m, s_long_a, LONG_PREFIX as c_int, ptr::null());
                eremite_state_copy(m, s_long_b, s_long_a, LONG_PREFIX as c_int);
                eremite_snapshot_restore(m, s_long_b, snap_1024);

                // 64-token wrap chunk check.
                let s_short_a = eremite_state_new(m);
                let s_short_b = eremite_state_new(m);
                eremite_state_copy(m, s_short_a, s_long_a, LONG_PREFIX as c_int);
                eremite_snapshot_restore(m, s_short_a, snap_1024);
                eremite_state_copy(m, s_short_b, s_long_a, LONG_PREFIX as c_int);
                eremite_snapshot_restore(m, s_short_b, snap_1024);
                let mut short_ref_last: *const f32 = ptr::null();
                let mut off = 0usize;
                while off < SHORT_WRAP {
                    let vl = eremite_verify(
                        m,
                        s_short_a,
                        long_ids[LONG_PREFIX + off..].as_ptr(),
                        SAFE_STEP as c_int,
                        (LONG_PREFIX + off) as c_int,
                    );
                    short_ref_last = vl.add((SAFE_STEP - 1) * vocab);
                    off += SAFE_STEP;
                }
                let short_ref = core::slice::from_raw_parts(short_ref_last, vocab).to_vec();
                let short_pref = eremite_prefill(
                    m,
                    s_short_b,
                    long_ids.as_ptr(),
                    (LONG_PREFIX + SHORT_WRAP) as c_int,
                    LONG_PREFIX as c_int,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                let short_pref_slice = core::slice::from_raw_parts(short_pref, vocab);
                let short_diff = max_abs_diff(&short_ref, short_pref_slice);
                let short_tol = if fp8_kv { 2.5 } else { EQUIV_TOL };
                checks.check(
                    short_diff < short_tol
                        && argmax_token(short_pref_slice) == argmax_token(&short_ref),
                    &format!(
                        "64-tok wrap prefill matches safe steps ({short_diff:.4} < {short_tol:.4})"
                    ),
                );
                eremite_state_free(m, s_short_a);
                eremite_state_free(m, s_short_b);

                // 512-token wrap chunk check + determinism + 8-token greedy continuation.
                let mut ref_last: *const f32 = ptr::null();
                off = 0;
                while off < LONG_CHUNK {
                    let vl = eremite_verify(
                        m,
                        s_long_a,
                        long_ids[LONG_PREFIX + off..].as_ptr(),
                        SAFE_STEP as c_int,
                        (LONG_PREFIX + off) as c_int,
                    );
                    ref_last = vl.add((SAFE_STEP - 1) * vocab);
                    off += SAFE_STEP;
                }
                let ref_copy = core::slice::from_raw_parts(ref_last, vocab).to_vec();
                let mut ref_cont = [0i32; WRAP_CONT_STEPS];
                ref_cont[0] = argmax_token(&ref_copy);
                for step in 1..WRAP_CONT_STEPS {
                    let p = (LONG_PREFIX + LONG_CHUNK + step - 1) as c_int;
                    let t_in = ref_cont[step - 1];
                    let dl =
                        eremite_decode_rows(m, &raw mut s_long_a, &raw const t_in, &raw const p, 1);
                    ref_cont[step] = argmax_token(core::slice::from_raw_parts(dl, vocab));
                }

                let s_long_c = eremite_state_new(m);
                eremite_state_copy(m, s_long_c, s_long_b, LONG_PREFIX as c_int);
                eremite_snapshot_restore(m, s_long_c, snap_1024);
                let pref_last_ptr = eremite_prefill(
                    m,
                    s_long_b,
                    long_ids.as_ptr(),
                    (LONG_PREFIX + LONG_CHUNK) as c_int,
                    LONG_PREFIX as c_int,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                let pref_copy = core::slice::from_raw_parts(pref_last_ptr, vocab).to_vec();
                let pref_c_ptr = eremite_prefill(
                    m,
                    s_long_c,
                    long_ids.as_ptr(),
                    (LONG_PREFIX + LONG_CHUNK) as c_int,
                    LONG_PREFIX as c_int,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                );
                let diff_det =
                    max_abs_diff(&pref_copy, core::slice::from_raw_parts(pref_c_ptr, vocab));
                eremite_state_free(m, s_long_c);

                let sum_abs: f64 = ref_copy
                    .iter()
                    .zip(&pref_copy)
                    .map(|(&a, &b)| f64::from((a - b).abs()))
                    .sum();
                let mean_wrap = sum_abs / (vocab as f64);
                let arg_ref = ref_cont[0];
                let arg_pref = argmax_token(&pref_copy);
                let top_diff = (pref_copy[arg_ref as usize] - ref_copy[arg_ref as usize]).abs();
                let mut pref_cont = [0i32; WRAP_CONT_STEPS];
                pref_cont[0] = arg_pref;
                for step in 1..WRAP_CONT_STEPS {
                    let p = (LONG_PREFIX + LONG_CHUNK + step - 1) as c_int;
                    let t_in = pref_cont[step - 1];
                    let dl =
                        eremite_decode_rows(m, &raw mut s_long_b, &raw const t_in, &raw const p, 1);
                    pref_cont[step] = argmax_token(core::slice::from_raw_parts(dl, vocab));
                }
                let cont_match = ref_cont == pref_cont;
                println!(
                    "sliding wrap pos=1024..1535: det {diff_det:.6}, mean {mean_wrap:.4}, top diff {top_diff:.4} ({:.4} vs {:.4}), 8-tok greedy match={}",
                    pref_copy[arg_ref as usize],
                    ref_copy[arg_ref as usize],
                    i32::from(cont_match)
                );
                checks.check(
                    diff_det < EXACT_TOL,
                    &format!(
                        "512-tok wrap prefill is deterministic ({diff_det:.6} < {EXACT_TOL:.6})"
                    ),
                );
                let mean_tol = if fp8_kv { 1.0 } else { 0.75 };
                checks.check(
                    mean_wrap < mean_tol && top_diff < EQUIV_TOL && arg_pref == arg_ref,
                    &format!(
                        "512-tok wrap prefill matches safe steps (mean {mean_wrap:.4} < {mean_tol:.4}, top {top_diff:.4} < {EQUIV_TOL:.4})"
                    ),
                );
                checks.check(
                    cont_match,
                    "8-token greedy continuation after 512-tok wrap matches safe steps",
                );
                eremite_snapshot_free(m, snap_1024);
                eremite_state_free(m, s_long_a);
                eremite_state_free(m, s_long_b);
            }

            // 4. Batched multi-state decode (m = 2) vs single-state decode.
            let mut pair = [s_step, s_fork];
            let pair_tok = [generated[0], generated[0]];
            let pair_pos = [n_prompt, n_prompt];
            let batched_lg = eremite_decode_rows(
                m,
                pair.as_mut_ptr(),
                pair_tok.as_ptr(),
                pair_pos.as_ptr(),
                BATCH_M as c_int,
            );
            let next0 = argmax_token(core::slice::from_raw_parts(batched_lg, vocab));
            let next1 = argmax_token(core::slice::from_raw_parts(batched_lg.add(vocab), vocab));
            checks.check(
                next0 == generated[1] && next1 == generated[1],
                "batched multi-state decode matches single-state argmax",
            );

            // 5. Speculative verify + accept vs sequential decode.
            let mut s_ver = eremite_state_new(m);
            let _ = eremite_prefill(
                m,
                s_ver,
                prompt_ids.as_ptr(),
                n_prompt,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            let vtoks = [generated[0], generated[1], generated[2], generated[3]];
            let vlg = eremite_verify(m, s_ver, vtoks.as_ptr(), 4, n_prompt);
            let mut ver_ok = true;
            for (i, &expected_tok) in generated[1..5].iter().enumerate() {
                if argmax_token(core::slice::from_raw_parts(vlg.add(i * vocab), vocab))
                    != expected_tok
                {
                    ver_ok = false;
                }
            }
            checks.check(
                ver_ok,
                "verify produces matching argmax for 4 speculative tokens",
            );
            eremite_accept(m, s_ver, vtoks.as_ptr(), 2, n_prompt);
            let p2 = n_prompt + 2;
            let t2_in = generated[2];
            let after_acc =
                eremite_decode_rows(m, &raw mut s_ver, &raw const t2_in, &raw const p2, 1);
            checks.check(
                argmax_token(core::slice::from_raw_parts(after_acc, vocab)) == generated[3],
                "accept + rewind continues with matching next token",
            );

            // 5b. Snapshot + state_copy fork yields identical MTP proposals.
            let greedy = eremite_sampler_new(0.0, 1.0, 0, 1, 0);
            let mut drafts_cap = [0i32; MTP_DRAFTS];
            let mut drafts_fork = [0i32; MTP_DRAFTS];
            let _ = eremite_propose_drafts(
                m,
                s_cap,
                generated[0],
                n_prompt,
                drafts_cap.as_mut_ptr(),
                MTP_DRAFTS as c_int,
                greedy,
            );
            let s_fork2 = eremite_state_new(m);
            eremite_state_copy(m, s_fork2, s_cap, cap_pos);
            eremite_snapshot_restore(m, s_fork2, snap);
            let _ = eremite_prefill(
                m,
                s_fork2,
                prompt_ids.as_ptr(),
                n_prompt,
                cap_pos,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            let _ = eremite_propose_drafts(
                m,
                s_fork2,
                generated[0],
                n_prompt,
                drafts_fork.as_mut_ptr(),
                MTP_DRAFTS as c_int,
                greedy,
            );
            checks.check(
                drafts_cap == drafts_fork,
                "MTP propose_drafts after snapshot fork matches original exactly",
            );
            eremite_state_free(m, s_fork2);

            // 5c. End-to-end speculative decoding across the 30-token golden completion.
            let s_spec = eremite_state_new(m);
            let slg = eremite_prefill(
                m,
                s_spec,
                prompt_ids.as_ptr(),
                n_prompt,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            let mut spec_gen = Vec::with_capacity(GOLDEN_STEPS);
            let mut spec_passes = 0usize;
            let mut spec_kept = 0usize;
            let mut t_prop = 0.0f64;
            let mut t_ver = 0.0f64;
            let mut cur_tok = argmax_token(core::slice::from_raw_parts(slg, vocab));
            let mut cur_pos = n_prompt;
            while spec_gen.len() < GOLDEN_STEPS {
                let room = GOLDEN_STEPS - spec_gen.len() - 1;
                let k = room.min(MTP_DRAFTS);
                if k == 0 {
                    spec_gen.push(cur_tok);
                    break;
                }
                let mut rows = [0i32; MTP_DRAFTS + 1];
                rows[0] = cur_tok;
                let tp0 = monotonic_seconds();
                let q = eremite_propose_drafts(
                    m,
                    s_spec,
                    cur_tok,
                    cur_pos,
                    rows.as_mut_ptr().add(1),
                    k as c_int,
                    greedy,
                );
                t_prop += monotonic_seconds() - tp0;
                let tv0 = monotonic_seconds();
                let vl = eremite_verify(m, s_spec, rows.as_ptr(), (k + 1) as c_int, cur_pos);
                t_ver += monotonic_seconds() - tv0;
                let mut kept: c_int = 0;
                let nxt = eremite_sample_verify_drafts(
                    m,
                    vl,
                    rows.as_ptr().add(1),
                    k as c_int,
                    q,
                    greedy,
                    &raw mut kept,
                );
                eremite_accept(m, s_spec, rows.as_ptr(), kept + 1, cur_pos);
                let take = ((kept + 1) as usize).min(GOLDEN_STEPS - spec_gen.len());
                spec_gen.extend_from_slice(&rows[..take]);
                cur_pos += kept + 1;
                cur_tok = nxt;
                spec_passes += 1;
                spec_kept += kept as usize;
            }
            let mean_kept = if spec_passes > 0 {
                (spec_kept as f64) / (spec_passes as f64)
            } else {
                0.0
            };
            let pass_div = (spec_passes.max(1)) as f64;
            println!(
                "MTP golden: {spec_passes} passes, {mean_kept:.2} of {MTP_DRAFTS} drafts kept/pass (propose {:.1} ms, verify {:.1} ms)",
                1000.0 * t_prop / pass_div,
                1000.0 * t_ver / pass_div
            );
            checks.check(
                spec_gen.as_slice() == generated,
                "MTP speculative decoding matches 30-token B200 golden verbatim",
            );
            checks.check(
                mean_kept >= MIN_MTP_KEPT_PER_PASS,
                "MTP draft head achieves healthy draft acceptance rate",
            );
            eremite_state_free(m, s_spec);

            // 6. Live multimodal vision check on a synthetic 160x160 solid red PNG.
            let mut red_rgb = vec![0u8; IMAGE_SIDE * IMAGE_SIDE * 3];
            for px in red_rgb.as_chunks_mut::<3>().0 {
                px[0] = 255;
            }
            let mut png_len: usize = 0;
            let mut ierr: *const c_char = ptr::null();
            let png = image_encode_png(
                red_rgb.as_ptr(),
                IMAGE_SIDE as c_int,
                IMAGE_SIDE as c_int,
                &raw mut png_len,
                &raw mut ierr,
            );
            checks.check(!png.is_null(), "synthetic red PNG encodes");
            let png_arr = [png.cast_const()];
            let len_arr = [png_len];
            let mut merr = [0 as c_char; 128];
            let med = eremite_media_open(
                m,
                png_arr.as_ptr(),
                len_arr.as_ptr(),
                1,
                merr.as_mut_ptr(),
                merr.len(),
            );
            checks.check(
                !med.is_null(),
                "eremite_media_open accepts PNG for Inkling-2-Mini",
            );
            if !med.is_null() {
                let mut img_raw = [0i32; MAX_TOKENS];
                let mut img_exp = [0i32; MAX_TOKENS];
                let n_iraw = eremite_tokenize(
                    tk,
                    IMAGE_PROMPT.as_ptr().cast::<c_char>(),
                    IMAGE_PROMPT.len(),
                    TokenizeMode::Added as c_int,
                    img_raw.as_mut_ptr(),
                    MAX_TOKENS as c_int,
                );
                let n_iexp = eremite_media_expand(
                    med,
                    img_raw.as_ptr(),
                    n_iraw,
                    img_exp.as_mut_ptr(),
                    MAX_TOKENS as c_int,
                );
                checks.check(
                    n_iexp == n_iraw + 15,
                    "160x160 image expands 1 placeholder into 16 (4x4) image tokens",
                );
                let tv0 = monotonic_seconds();
                let encoded = eremite_media_encode(med, 0);
                let tv = monotonic_seconds() - tv0;
                checks.check(
                    encoded == 1,
                    "eremite_media_encode runs 23-layer ViT + projector",
                );
                let mut s_vis = eremite_state_new(m);
                let mut v_lg = eremite_prefill(
                    m,
                    s_vis,
                    img_exp.as_ptr(),
                    n_iexp,
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    med,
                );
                let mut vbytes = Vec::new();
                for step in 0..IMAGE_GEN_STEPS {
                    let id = argmax_token(core::slice::from_raw_parts(v_lg, vocab));
                    if eremite_is_stop_token(m, id) != 0 {
                        break;
                    }
                    let mut plen: usize = 0;
                    let piece = eremite_token_bytes(tk, id, &raw mut plen);
                    if !piece.is_null() && plen > 0 {
                        vbytes.extend_from_slice(core::slice::from_raw_parts(
                            piece.cast::<u8>(),
                            plen,
                        ));
                    }
                    let pos = n_iexp + (step as c_int);
                    v_lg = eremite_decode_rows(m, &raw mut s_vis, &raw const id, &raw const pos, 1);
                }
                let vtext = String::from_utf8_lossy(&vbytes);
                println!("vision encode {tv:.3} s, reply: {vtext}");
                checks.check(
                    contains_ci(&vtext, "red"),
                    "multimodal vision reply identifies solid red image",
                );
                eremite_state_free(m, s_vis);
                eremite_media_close(med);
            }
            libc::free(png.cast::<c_void>());

            // 7. Measure 512-token prefill and 32-token single-stream decode speed.
            let bench_ids: Vec<i32> = (0..BENCH_PROMPT_TOKENS)
                .map(|i| prompt_ids[i % n_prompt_usize])
                .collect();
            let mut s_bench = eremite_state_new(m);
            let t0 = monotonic_seconds();
            let mut blg = eremite_prefill(
                m,
                s_bench,
                bench_ids.as_ptr(),
                BENCH_PROMPT_TOKENS as c_int,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            let t_prefill = monotonic_seconds() - t0;
            let mut tok = argmax_token(core::slice::from_raw_parts(blg, vocab));
            let td0 = monotonic_seconds();
            for step in 0..BENCH_DECODE_STEPS {
                let pos = (BENCH_PROMPT_TOKENS + step) as c_int;
                blg = eremite_decode_rows(m, &raw mut s_bench, &raw const tok, &raw const pos, 1);
                tok = argmax_token(core::slice::from_raw_parts(blg, vocab));
            }
            let t_decode = monotonic_seconds() - td0;
            let plain_tps = (BENCH_DECODE_STEPS as f64) / t_decode;
            println!(
                "measured speed: prefill {BENCH_PROMPT_TOKENS} tok in {t_prefill:.3} s ({:.1} tok/s), decode {BENCH_DECODE_STEPS} tok in {t_decode:.3} s ({plain_tps:.1} tok/s)",
                (BENCH_PROMPT_TOKENS as f64) / t_prefill
            );

            // 7b. Measure MTP speculative decoding with DraftChoice on code generation.
            let code_prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Write a complete Python implementation of merge sort with docstrings and example usage.<|end_message|>";
            let mut cids = [0i32; MAX_TOKENS];
            let nc = eremite_tokenize(
                tk,
                code_prompt.as_ptr().cast::<c_char>(),
                code_prompt.len(),
                TokenizeMode::Added as c_int,
                cids.as_mut_ptr(),
                MAX_TOKENS as c_int,
            );
            let mut sc = eremite_state_new(m);
            let clg = eremite_prefill(
                m,
                sc,
                cids.as_ptr(),
                nc,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            let choice = eremite_draft_choice_new();
            let mut ctok = argmax_token(core::slice::from_raw_parts(clg, vocab));
            let mut cpos = nc;
            let mut cgen = 0usize;
            let mut cpasses = 0usize;
            let mut ckept = 0usize;
            let tc0 = monotonic_seconds();
            while cgen < BENCH_MTP_STEPS {
                let room = BENCH_MTP_STEPS - cgen - 1;
                let most = room.min(MTP_DRAFTS) as c_int;
                let k = if most > 0 {
                    eremite_draft_choice_next_count(choice, most)
                } else {
                    0
                };
                let p0 = monotonic_seconds();
                let mut kept: c_int = 0;
                let nxt = if k > 0 {
                    let mut rows = [0i32; MTP_DRAFTS + 1];
                    rows[0] = ctok;
                    let q = eremite_propose_drafts(
                        m,
                        sc,
                        ctok,
                        cpos,
                        rows.as_mut_ptr().add(1),
                        k,
                        greedy,
                    );
                    let vl = eremite_verify(m, sc, rows.as_ptr(), k + 1, cpos);
                    let next_id = eremite_sample_verify_drafts(
                        m,
                        vl,
                        rows.as_ptr().add(1),
                        k,
                        q,
                        greedy,
                        &raw mut kept,
                    );
                    eremite_accept(m, sc, rows.as_ptr(), kept + 1, cpos);
                    cpasses += 1;
                    ckept += kept as usize;
                    next_id
                } else {
                    let dl =
                        eremite_decode_rows(m, &raw mut sc, &raw const ctok, &raw const cpos, 1);
                    argmax_token(core::slice::from_raw_parts(dl, vocab))
                };
                if most > 0 {
                    eremite_draft_choice_record_pass(choice, k, kept, monotonic_seconds() - p0);
                }
                cgen += (kept + 1) as usize;
                cpos += kept + 1;
                ctok = nxt;
            }
            let tc = monotonic_seconds() - tc0;
            let mtp_tps = (cgen as f64) / tc;
            let mean_code_kept = if cpasses > 0 {
                (ckept as f64) / (cpasses as f64)
            } else {
                0.0
            };
            println!(
                "measured MTP (DraftChoice): {cgen} tok in {tc:.3} s ({mtp_tps:.1} tok/s, {mean_code_kept:.2} kept/pass over {cpasses} spec passes)"
            );
            checks.check(
                mtp_tps > plain_tps,
                "MTP speculative decoding beats plain decode speed",
            );
            eremite_draft_choice_free(choice);
            eremite_state_free(m, sc);
            eremite_sampler_free(greedy);

            eremite_snapshot_free(m, snap);
            eremite_state_free(m, s);
            eremite_state_free(m, s_step);
            eremite_state_free(m, s_cap);
            eremite_state_free(m, s_fork);
            eremite_state_free(m, s_ver);
            eremite_state_free(m, s_bench);
        }
        checks.finish();
    });
}
