//! Nemotron-3.5-Transcribe checkpoint integration tests.
//!
//! Ports `tests/model/nemotron_audio.c`, `tests/model/nemotron_ctc.c`, and
//! `tests/model/nemotron_transcribe.c`.

use core::f64::consts::TAU;
use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use std::fs;

use eremite_core::base::monotonic_seconds;
use eremite_core::engine::runtime::{
    EREMITE_ABI, EremiteAudioWord, EremiteConfig, EremiteDeepSeekConfig, EremiteProcess,
    EremiteSnapshot, EremiteStats, eremite_accept, eremite_align_audio, eremite_audio_words_free,
    eremite_can_align_audio, eremite_decode_rows, eremite_drafts_per_pass, eremite_init,
    eremite_is_stop_token, eremite_load, eremite_media_close, eremite_media_encode,
    eremite_media_expand, eremite_media_open, eremite_model_tokenizer, eremite_open,
    eremite_prefill, eremite_propose_drafts, eremite_read_stats, eremite_refresh_stats,
    eremite_replay_rows, eremite_sample_verify_drafts, eremite_sampler_free, eremite_sampler_new,
    eremite_snapshot_free, eremite_snapshot_restore, eremite_snapshot_take, eremite_state_copy,
    eremite_state_free, eremite_state_new, eremite_token_bytes, eremite_tokenize, eremite_verify,
    eremite_vocab_size,
};
use eremite_core::engine::tokenizer::TokenizeMode;
use eremite_core::gpu::gpu_new;
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::{
    MemoryAccount, MemoryKind, MemorySlot, memory_account_init, memory_new, memory_slot_init,
};
use eremite_core::model::nemotron::audio::{
    NEMO_AUDIO_ONLINE_TOKENS, NEMO_AUDIO_OUT_DIM, NEMO_AUDIO_SAMPLE_RATE, nemo_audio_close,
    nemo_audio_encode, nemo_audio_encode_asr_only, nemo_audio_open, nemo_audio_pin,
    nemo_audio_token_count, nemo_audio_weight_bytes,
};
use eremite_core::model::nemotron::ctc::{
    NemoCtcWord, nemo_ctc_align, nemo_ctc_available, nemo_ctc_close, nemo_ctc_greedy_decode,
    nemo_ctc_open, nemo_ctc_pin, nemo_ctc_weight_bytes,
};
use eremite_core::video::audio_decode_pcm_mono;

use crate::common::{
    Checker, argmax_token, buf_cstr_lossy, contains_ci, cstr_lossy, one_model, opt_env,
    opt_env_any, opt_env_f64, opt_env_i32, require_env_any, run_on_engine_stack,
    synthesize_wav_with_say, to_cstring,
};

/// Environment variables checked for the Nemotron-3.5-Transcribe checkpoint directory.
const NEMOTRON_ENV_VARS: &[&str] = &[
    "EREMITE_NEMOTRON_MODEL",
    "EREMITE_NEMOTRON_TRANSCRIBE_MODEL_DIR",
];
/// Environment variables checked for an optional input audio file path.
const NEMOTRON_AUDIO_ENV_VARS: &[&str] =
    &["EREMITE_NEMOTRON_AUDIO", "EREMITE_NEMOTRON_TRANSCRIBE_WAV"];

/// Default spoken phrase synthesized via `/usr/bin/say` when no audio file is supplied.
const DEFAULT_PHRASE: &str = "The quick brown fox jumps over the lazy dog. Local speech recognition on Apple silicon runs reliably.";
/// Short synthetic perception test duration in seconds.
const SHORT_SECONDS: usize = 5;
/// Medium synthetic perception test duration in seconds (375 audio tokens).
const MEDIUM_SECONDS: usize = 30;
/// Long synthetic perception test duration in seconds (windowed + streaming cache).
const LONG_SECONDS: usize = 45;
/// Expected token count for a 30-second single-pass clip.
const MEDIUM_EXPECTED_TOKENS: c_int = 375;
/// Minimum acceptable RMS magnitude for non-degenerate audio embeddings.
const MIN_RMS: f32 = 1e-3;
/// Maximum acceptable absolute magnitude for audio embeddings.
const MAX_ABS_LIMIT: f32 = 1e4;
/// Maximum allowed difference between two identical 5-second perception passes.
const DETERMINISM_TOL: f32 = 1e-5;
/// Maximum decoded audio clip length passed to `audio_decode_pcm_mono` (1 hour).
const MAX_DECODE_SECONDS: c_int = 3600;
/// Repetitions tiled for the windowed long-form CTC alignment check.
const LONG_CTC_REPS: usize = 8;
/// Error buffer capacity in bytes for perception and CTC calls.
const ERR_CAP: usize = 256;
/// Bytes per MiB used for log reporting.
const MIB: f64 = 1024.0 * 1024.0;
/// Bytes per GiB used for log reporting.
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Acoustic RMS threshold identifying audible speech frames (10 ms hop).
const SPEECH_RMS_THRESHOLD: f64 = 0.01;
/// Duration of one acoustic RMS hop in seconds (10 ms).
const SPEECH_HOP_SECONDS: f64 = 0.01;
/// Maximum allowed error in seconds between aligned endpoints and acoustic speech span.
const BOUNDARY_TOL_SECONDS: f64 = 0.5;
/// Maximum allowed error in seconds between tiled repetition starts and `r * duration`.
const REP_START_TOL_SECONDS: f64 = 0.4;
/// Timestamp upper-bound slack in seconds.
const END_TIME_SLACK: f64 = 1e-6;
/// Timestamp monotonicity slack in seconds.
const MONO_TIME_SLACK: f64 = 1e-9;

/// Maximum prompt token capacity for end-to-end transcription.
const MAX_PROMPT_TOKENS: usize = 65_536;
/// Maximum generated transcript tokens.
const MAX_GEN_TOKENS: usize = 256;
/// Context capacity configured for Nemotron transcription.
const MODEL_CTX: c_int = 8192;
/// Expected Nemotron vocabulary size.
const EXPECTED_VOCAB: c_int = 131_072;
/// Maximum speculative verification row count (`1 + draft`).
const MAX_VERIFY_ROWS: usize = 16;
/// Maximum allowed logit difference after snapshot capture and restore.
const SNAP_LOGIT_TOL: f32 = 1e-4;
/// Prompt byte template embedding raw `0xff` (`MEDIA_MARK_BYTE`) placeholder.
const TRANSCRIBE_PROMPT: &[u8] =
    b"<|im_start|>system\n<|im_end|>\n<|im_start|>user\nTranscribe the following audio. \xff<|im_end|>\n<|im_start|>assistant\n<think></think>";

/// Generates a deterministic modulated multi-tone waveform of `seconds` at 16 kHz.
fn make_speech_like_pcm(seconds: usize) -> Vec<f32> {
    let n = seconds * NEMO_AUDIO_SAMPLE_RATE;
    let sr = NEMO_AUDIO_SAMPLE_RATE as f64;
    let mut pcm = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / sr;
        let env = 0.5 + 0.5 * (TAU * 2.5 * t).sin();
        let sig = 0.35 * (TAU * (180.0 + 40.0 * (TAU * 1.1 * t).sin()) * t).sin()
            + 0.25 * (TAU * 620.0 * t).sin()
            + 0.15 * (TAU * 1850.0 * t).sin();
        pcm.push((env * sig) as f32);
    }
    pcm
}

/// Checks that every value in `values` is finite, bounded, and non-degenerate.
fn check_embeddings(values: &[f32], label: &str, checks: &mut Checker) {
    let mut sq = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut all_finite = true;
    for &v in values {
        if !v.is_finite() {
            all_finite = false;
            break;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        sq += f64::from(v) * f64::from(v);
    }
    let rms = (sq / (values.len() as f64)).sqrt() as f32;
    checks.check(
        all_finite && rms > MIN_RMS && max_abs < MAX_ABS_LIMIT,
        &format!("{label} embeddings finite and well-scaled (rms={rms:.4} max={max_abs:.3})"),
    );
}

/// Returns whether all aligned CTC words stay monotonic and within `[0, duration]`.
fn ctc_words_monotonic(words: &[NemoCtcWord], duration: f64) -> bool {
    for (i, w) in words.iter().enumerate() {
        if w.start < 0.0 || w.end < w.start || w.end > duration + END_TIME_SLACK {
            return false;
        }
        if i > 0 && w.start < words[i - 1].end - MONO_TIME_SLACK {
            return false;
        }
    }
    true
}

/// Tests the Nemotron Parallel Expert Perception audio encoder (`perception.safetensors`).
///
/// Verifies 5 s single-pass encoding and determinism, 30 s single-pass encoding (375 tokens),
/// and 45 s windowed + streaming Sortformer encoding.
///
/// Ports `tests/model/nemotron_audio.c`.
///
/// Required env var: `EREMITE_NEMOTRON_MODEL` (or `EREMITE_NEMOTRON_TRANSCRIBE_MODEL_DIR`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_nemotron_audio() {
    let Some(dir) = require_env_any(NEMOTRON_ENV_VARS) else {
        return;
    };
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&dir);

        // SAFETY: Initializes `Memory`, `Gpu`, and `NemoAudioEncoder` on this thread and frees all C allocations.
        unsafe {
            let mem = memory_new();
            let mut account = MemoryAccount::default();
            let mut work = MemorySlot::default();
            memory_account_init(mem, &raw mut account, c_dir.as_ptr(), u64::MAX);
            memory_slot_init(
                &raw mut work,
                &raw mut account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"perception work".as_ptr(),
                None,
                ptr::null_mut(),
            );
            work.automatic = 1;

            let mut klen: usize = 0;
            let ksrc = kernel_library_source(&raw mut klen);
            let gpu = gpu_new(ksrc, klen);

            let t0 = monotonic_seconds();
            let enc = nemo_audio_open(gpu, &raw mut account, &raw mut work, c_dir.as_ptr());
            let weight_mib = if enc.is_null() {
                0.0
            } else {
                (nemo_audio_weight_bytes(enc) as f64) / MIB
            };
            checks.check(
                !enc.is_null(),
                &format!("opened perception encoder ({weight_mib:.1} MiB weights)"),
            );
            if enc.is_null() {
                checks.finish();
                return;
            }
            nemo_audio_pin(enc, 1);

            // 1. Short 5 s clip (single-pass) + determinism check.
            let pcm5 = make_speech_like_pcm(SHORT_SECONDS);
            let n5 = pcm5.len() as c_int;
            let mut emb5a: *mut f32 = ptr::null_mut();
            let mut emb5b: *mut f32 = ptr::null_mut();
            let mut tok5a: c_int = 0;
            let mut tok5b: c_int = 0;
            let mut err = [0 as c_char; ERR_CAP];

            let s0 = monotonic_seconds();
            let ok5a = nemo_audio_encode(
                enc,
                pcm5.as_ptr(),
                n5,
                ptr::null(),
                &raw mut emb5a,
                &raw mut tok5a,
                err.as_mut_ptr(),
                err.len(),
            );
            let dt5a = monotonic_seconds() - s0;
            checks.check(
                ok5a == 1,
                &format!(
                    "encoded 5s clip ({tok5a} tokens, {dt5a:.3}s incl load, err={})",
                    buf_cstr_lossy(&err)
                ),
            );
            checks.check(
                tok5a == nemo_audio_token_count(n5),
                &format!("5s token count exact ({tok5a})"),
            );
            if ok5a == 1 && !emb5a.is_null() && tok5a > 0 {
                let len5 = (tok5a as usize) * NEMO_AUDIO_OUT_DIM;
                let slice5a = core::slice::from_raw_parts(emb5a, len5);
                check_embeddings(slice5a, "5s", &mut checks);

                let s1 = monotonic_seconds();
                let ok5b = nemo_audio_encode(
                    enc,
                    pcm5.as_ptr(),
                    n5,
                    ptr::null(),
                    &raw mut emb5b,
                    &raw mut tok5b,
                    err.as_mut_ptr(),
                    err.len(),
                );
                let dt5b = monotonic_seconds() - s1;
                checks.check(
                    ok5b == 1,
                    &format!(
                        "re-encoded 5s clip warm ({dt5b:.3}s, {:.1}x realtime)",
                        (SHORT_SECONDS as f64) / dt5b
                    ),
                );
                if ok5b == 1 && !emb5b.is_null() && tok5b == tok5a {
                    let slice5b = core::slice::from_raw_parts(emb5b, len5);
                    let max_det = slice5a
                        .iter()
                        .zip(slice5b)
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    checks.check(
                        max_det <= DETERMINISM_TOL,
                        &format!("5s encoding deterministic (max_diff={max_det:.2e})"),
                    );
                } else {
                    checks.check(
                        false,
                        "5s encoding deterministic (token count or encode failed)",
                    );
                }
            }
            libc::free(emb5b.cast::<c_void>());
            libc::free(emb5a.cast::<c_void>());

            // 2. Medium 30 s clip (single-pass, 375 tokens).
            let pcm30 = make_speech_like_pcm(MEDIUM_SECONDS);
            let n30 = pcm30.len() as c_int;
            let mut emb30: *mut f32 = ptr::null_mut();
            let mut tok30: c_int = 0;
            let s30 = monotonic_seconds();
            let ok30 = nemo_audio_encode(
                enc,
                pcm30.as_ptr(),
                n30,
                ptr::null(),
                &raw mut emb30,
                &raw mut tok30,
                err.as_mut_ptr(),
                err.len(),
            );
            let dt30 = monotonic_seconds() - s30;
            checks.check(
                ok30 == 1,
                &format!(
                    "encoded 30s clip ({tok30} tokens, {dt30:.3}s, {:.1}x realtime)",
                    (MEDIUM_SECONDS as f64) / dt30
                ),
            );
            checks.check(
                tok30 == MEDIUM_EXPECTED_TOKENS,
                &format!("30s token count is {MEDIUM_EXPECTED_TOKENS} (got {tok30})"),
            );
            if ok30 == 1 && !emb30.is_null() && tok30 > 0 {
                let slice30 =
                    core::slice::from_raw_parts(emb30, (tok30 as usize) * NEMO_AUDIO_OUT_DIM);
                check_embeddings(slice30, "30s", &mut checks);
            }
            libc::free(emb30.cast::<c_void>());

            // 3. Long 45 s clip (windowed ASR + streaming Sortformer speaker cache).
            let pcm45 = make_speech_like_pcm(LONG_SECONDS);
            let n45 = pcm45.len() as c_int;
            let mut emb45: *mut f32 = ptr::null_mut();
            let mut tok45: c_int = 0;
            let s45 = monotonic_seconds();
            let ok45 = nemo_audio_encode(
                enc,
                pcm45.as_ptr(),
                n45,
                ptr::null(),
                &raw mut emb45,
                &raw mut tok45,
                err.as_mut_ptr(),
                err.len(),
            );
            let dt45 = monotonic_seconds() - s45;
            checks.check(
                ok45 == 1,
                &format!(
                    "encoded 45s long-form clip ({tok45} tokens, {dt45:.3}s, {:.1}x realtime)",
                    (LONG_SECONDS as f64) / dt45
                ),
            );
            checks.check(
                tok45 == nemo_audio_token_count(n45),
                &format!("45s token count exact ({tok45})"),
            );
            if ok45 == 1 && !emb45.is_null() && tok45 > 0 {
                let slice45 =
                    core::slice::from_raw_parts(emb45, (tok45 as usize) * NEMO_AUDIO_OUT_DIM);
                check_embeddings(slice45, "45s", &mut checks);
            }
            libc::free(emb45.cast::<c_void>());

            println!(
                "total perception test time: {:.2}s",
                monotonic_seconds() - t0
            );
            nemo_audio_pin(enc, 0);
            nemo_audio_close(enc);
        }
        checks.finish();
    });
}

/// Tests Nemotron-3.5-Transcribe's CTC greedy decoding, forced alignment, and windowed alignment.
///
/// Ports `tests/model/nemotron_ctc.c`.
///
/// Required env var: `EREMITE_NEMOTRON_MODEL` (or `EREMITE_NEMOTRON_TRANSCRIBE_MODEL_DIR`).
/// Optional env vars:
/// - `EREMITE_NEMOTRON_AUDIO` (or `EREMITE_NEMOTRON_TRANSCRIBE_WAV`): audio file path instead of `/usr/bin/say`.
/// - `EREMITE_NEMOTRON_SAY`: spoken phrase synthesized with `/usr/bin/say`.
#[test]
#[ignore = "requires local checkpoint"]
fn model_nemotron_ctc() {
    let Some(dir) = require_env_any(NEMOTRON_ENV_VARS) else {
        return;
    };
    let audio_path = opt_env_any(NEMOTRON_AUDIO_ENV_VARS);
    let phrase = opt_env("EREMITE_NEMOTRON_SAY").unwrap_or_else(|| DEFAULT_PHRASE.to_owned());
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&dir);

        // SAFETY: Manages `Memory`, `Gpu`, `NemoAudioEncoder`, `NemoCtcAligner`, and C heap outputs.
        unsafe {
            checks.check(
                nemo_ctc_available(c_dir.as_ptr()) == 1,
                "checkpoint includes model-ctc-bf16.safetensors",
            );

            let mem = memory_new();
            let mut account = MemoryAccount::default();
            let mut work = MemorySlot::default();
            memory_account_init(
                mem,
                &raw mut account,
                c"nemotron_ctc_test".as_ptr(),
                u64::MAX,
            );
            memory_slot_init(
                &raw mut work,
                &raw mut account,
                MemoryKind::Model,
                ptr::null_mut(),
                c"work".as_ptr(),
                None,
                ptr::null_mut(),
            );
            work.automatic = 1;

            let mut klen: usize = 0;
            let ksrc = kernel_library_source(&raw mut klen);
            let gpu = gpu_new(ksrc, klen);

            let aud = nemo_audio_open(gpu, &raw mut account, &raw mut work, c_dir.as_ptr());
            checks.check(!aud.is_null(), "opened perception audio encoder");
            let ctc = nemo_ctc_open(gpu, &raw mut account, &raw mut work, c_dir.as_ptr());
            let ctc_mib = if ctc.is_null() {
                0.0
            } else {
                (nemo_ctc_weight_bytes(ctc) as f64) / MIB
            };
            checks.check(
                !ctc.is_null(),
                &format!("opened CTC timestamp aligner ({ctc_mib:.1} MiB)"),
            );
            if aud.is_null() || ctc.is_null() {
                if !ctc.is_null() {
                    nemo_ctc_close(ctc);
                }
                if !aud.is_null() {
                    nemo_audio_close(aud);
                }
                checks.finish();
                return;
            }

            let wav = match &audio_path {
                Some(path) => fs::read(path).ok(),
                None => synthesize_wav_with_say(&phrase),
            };
            let wav_bytes = wav.unwrap_or_default();
            checks.check(
                !wav_bytes.is_empty(),
                &format!("loaded audio ({} bytes)", wav_bytes.len()),
            );
            if wav_bytes.is_empty() {
                nemo_ctc_close(ctc);
                nemo_audio_close(aud);
                checks.finish();
                return;
            }

            let mut pcm_samples: c_int = 0;
            let mut dec_err: *const c_char = ptr::null();
            let pcm_ptr = audio_decode_pcm_mono(
                wav_bytes.as_ptr().cast::<c_void>(),
                wav_bytes.len(),
                NEMO_AUDIO_SAMPLE_RATE as c_int,
                MAX_DECODE_SECONDS,
                &raw mut pcm_samples,
                &raw mut dec_err,
            );
            let duration = (pcm_samples as f64) / (NEMO_AUDIO_SAMPLE_RATE as f64);
            checks.check(
                !pcm_ptr.is_null() && pcm_samples > 0,
                &format!("decoded {pcm_samples} PCM samples ({duration:.2}s)"),
            );
            if pcm_ptr.is_null() || pcm_samples <= 0 {
                libc::free(pcm_ptr.cast::<c_void>());
                nemo_ctc_close(ctc);
                nemo_audio_close(aud);
                checks.finish();
                return;
            }
            let pcm = core::slice::from_raw_parts(pcm_ptr, pcm_samples as usize);

            let mut asr_bf16: *mut u16 = ptr::null_mut();
            let mut asr_tokens: c_int = 0;
            let mut err = [0 as c_char; ERR_CAP];
            let t0 = monotonic_seconds();
            nemo_audio_pin(aud, 1);
            let ok = nemo_audio_encode_asr_only(
                aud,
                pcm_ptr,
                pcm_samples,
                ptr::null(),
                &raw mut asr_bf16,
                &raw mut asr_tokens,
                err.as_mut_ptr(),
                err.len(),
            );
            nemo_audio_pin(aud, 0);
            let t_asr = monotonic_seconds() - t0;
            checks.check(
                ok == 1 && !asr_bf16.is_null() && asr_tokens > 0,
                &format!("ASR-only encode produced {asr_tokens} tokens in {t_asr:.3}s"),
            );

            // Measure first and last audible speech energy in 10 ms hops.
            let mut first_speech_s = duration;
            let mut last_speech_s = 0.0f64;
            let hop = NEMO_AUDIO_SAMPLE_RATE / 100;
            let mut offset = 0usize;
            while offset + hop <= pcm.len() {
                let energy: f64 = pcm[offset..offset + hop]
                    .iter()
                    .map(|&s| f64::from(s) * f64::from(s))
                    .sum();
                let rms = (energy / (hop as f64)).sqrt();
                if rms > SPEECH_RMS_THRESHOLD {
                    let ts = (offset as f64) / (NEMO_AUDIO_SAMPLE_RATE as f64);
                    first_speech_s = first_speech_s.min(ts);
                    last_speech_s = last_speech_s.max(ts + SPEECH_HOP_SECONDS);
                }
                offset += hop;
            }

            // 1. Greedy CTC decoding check.
            let mut greedy_ptr: *mut c_char = ptr::null_mut();
            let tg0 = monotonic_seconds();
            nemo_ctc_pin(ctc, 1);
            let greedy_ok = nemo_ctc_greedy_decode(
                ctc,
                asr_bf16,
                asr_tokens,
                ptr::null(),
                &raw mut greedy_ptr,
                err.as_mut_ptr(),
                err.len(),
            );
            let tg_cold = monotonic_seconds() - tg0;
            let greedy_text = if greedy_ptr.is_null() {
                String::new()
            } else {
                cstr_lossy(greedy_ptr)
            };
            println!(
                "CTC GREEDY (cold {tg_cold:.3}s): {}",
                if greedy_ptr.is_null() {
                    "(null)"
                } else {
                    &greedy_text
                }
            );
            checks.check(
                greedy_ok == 1 && !greedy_ptr.is_null() && !greedy_text.is_empty(),
                &format!("greedy CTC decode succeeded (err={})", buf_cstr_lossy(&err)),
            );
            if audio_path.is_none() {
                checks.check(
                    contains_ci(&greedy_text, "quick brown fox")
                        && contains_ci(&greedy_text, "apple silicon"),
                    "greedy CTC decode matches spoken words",
                );
            }
            libc::free(greedy_ptr.cast::<c_void>());

            // 2. Forced alignment check (warm weights).
            let mut words_ptr: *mut NemoCtcWord = ptr::null_mut();
            let mut n_words: c_int = 0;
            let ta0 = monotonic_seconds();
            let align_ok = nemo_ctc_align(
                ctc,
                asr_bf16,
                asr_tokens,
                duration,
                phrase.as_ptr().cast::<c_char>(),
                phrase.len(),
                ptr::null(),
                &raw mut words_ptr,
                &raw mut n_words,
                err.as_mut_ptr(),
                err.len(),
            );
            let ta_warm = monotonic_seconds() - ta0;
            checks.check(
                align_ok == 1 && !words_ptr.is_null() && n_words > 0,
                &format!(
                    "CTC forced alignment returned {n_words} words in {ta_warm:.4}s (err={})",
                    buf_cstr_lossy(&err)
                ),
            );
            println!(
                "ACOUSTIC SPEECH SPAN: [{first_speech_s:.3}s, {last_speech_s:.3}s] (duration={duration:.3}s)"
            );
            if !words_ptr.is_null() && n_words > 0 {
                let words = core::slice::from_raw_parts(words_ptr, n_words as usize);
                for (i, w) in words.iter().enumerate() {
                    let start = (w.byte_start.max(0) as usize).min(phrase.len());
                    let end = (w.byte_end.max(0) as usize).clamp(start, phrase.len());
                    let span = String::from_utf8_lossy(&phrase.as_bytes()[start..end]);
                    println!("  [{i:2}] {:6.3}s - {:6.3}s  {span}", w.start, w.end);
                }
                checks.check(
                    ctc_words_monotonic(words, duration),
                    &format!(
                        "all {n_words} word timestamps are monotonic within [0, {duration:.3}]"
                    ),
                );
                if first_speech_s < last_speech_s {
                    let start_diff = (words[0].start - first_speech_s).abs();
                    let end_diff = (words[words.len() - 1].end - last_speech_s).abs();
                    checks.check(
                        start_diff < BOUNDARY_TOL_SECONDS && end_diff < BOUNDARY_TOL_SECONDS,
                        &format!(
                            "aligned boundaries track acoustic speech (start_err={start_diff:.3}s, end_err={end_diff:.3}s)"
                        ),
                    );
                }
            }
            libc::free(words_ptr.cast::<c_void>());

            // 3. Long-form windowed (> 40 s, > 500 ASR tokens) alignment check.
            if audio_path.is_none() && pcm_samples > 0 {
                let mut long_pcm = Vec::with_capacity(pcm.len() * LONG_CTC_REPS);
                for _ in 0..LONG_CTC_REPS {
                    long_pcm.extend_from_slice(pcm);
                }
                let mut long_text = String::with_capacity(LONG_CTC_REPS * (phrase.len() + 1));
                for r in 0..LONG_CTC_REPS {
                    if r > 0 {
                        long_text.push(' ');
                    }
                    long_text.push_str(&phrase);
                }

                let mut long_asr: *mut u16 = ptr::null_mut();
                let mut long_toks: c_int = 0;
                let long_dur = (long_pcm.len() as f64) / (NEMO_AUDIO_SAMPLE_RATE as f64);
                let tl0 = monotonic_seconds();
                nemo_audio_pin(aud, 1);
                let lok_asr = nemo_audio_encode_asr_only(
                    aud,
                    long_pcm.as_ptr(),
                    long_pcm.len() as c_int,
                    ptr::null(),
                    &raw mut long_asr,
                    &raw mut long_toks,
                    err.as_mut_ptr(),
                    err.len(),
                );
                nemo_audio_pin(aud, 0);
                let tl_asr = monotonic_seconds() - tl0;
                checks.check(
                    lok_asr == 1 && long_toks > NEMO_AUDIO_ONLINE_TOKENS as c_int,
                    &format!(
                        "long-form ASR-only produced {long_toks} tokens ({long_dur:.1}s audio) in {tl_asr:.3}s"
                    ),
                );

                let mut lwords_ptr: *mut NemoCtcWord = ptr::null_mut();
                let mut ln_words: c_int = 0;
                let tlc0 = monotonic_seconds();
                let lok_ctc = nemo_ctc_align(
                    ctc,
                    long_asr,
                    long_toks,
                    long_dur,
                    long_text.as_ptr().cast::<c_char>(),
                    long_text.len(),
                    ptr::null(),
                    &raw mut lwords_ptr,
                    &raw mut ln_words,
                    err.as_mut_ptr(),
                    err.len(),
                );
                let tl_ctc = monotonic_seconds() - tlc0;
                let lwords = if !lwords_ptr.is_null() && ln_words > 0 {
                    core::slice::from_raw_parts(lwords_ptr, ln_words as usize)
                } else {
                    &[]
                };
                let lmono = ctc_words_monotonic(lwords, long_dur);
                let mut max_rep_err = 0.0f64;
                if n_words > 0 && ln_words == n_words * (LONG_CTC_REPS as c_int) {
                    let nw = n_words as usize;
                    for r in 0..LONG_CTC_REPS {
                        let expected_t = (r as f64) * duration;
                        let e = (lwords[r * nw].start - expected_t).abs();
                        max_rep_err = max_rep_err.max(e);
                    }
                } else {
                    max_rep_err = f64::INFINITY;
                }
                checks.check(
                    lok_ctc == 1 && lmono && max_rep_err < REP_START_TOL_SECONDS,
                    &format!(
                        "windowed long-form CTC aligned {ln_words} words in {tl_ctc:.4}s (max_rep_err={max_rep_err:.3}s)"
                    ),
                );
                libc::free(lwords_ptr.cast::<c_void>());
                libc::free(long_asr.cast::<c_void>());
            }

            nemo_ctc_pin(ctc, 0);
            libc::free(pcm_ptr.cast::<c_void>());
            libc::free(asr_bf16.cast::<c_void>());
            nemo_ctc_close(ctc);
            nemo_audio_close(aud);
        }
        checks.finish();
    });
}

/// Tests end-to-end Nemotron-3.5-Transcribe decoding, snapshots, verify/accept rollback, MTP, and CTC.
///
/// Ports `tests/model/nemotron_transcribe.c`.
///
/// Required env var: `EREMITE_NEMOTRON_MODEL` (or `EREMITE_NEMOTRON_TRANSCRIBE_MODEL_DIR`).
/// Optional env vars:
/// - `EREMITE_NEMOTRON_AUDIO` (or `EREMITE_NEMOTRON_TRANSCRIBE_WAV`): audio file path instead of `/usr/bin/say`.
/// - `EREMITE_NEMOTRON_SAY`: spoken phrase synthesized with `/usr/bin/say`.
/// - `EREMITE_NEMOTRON_MEMORY_GB`: float memory cap in GiB (`0` for automatic).
/// - `EREMITE_NEMOTRON_DRAFT`: integer MTP draft count per pass (`0` disables speculative decode check).
/// - `EREMITE_NEMOTRON_EXPECT`: case-insensitive substring expected in the decoded transcript.
#[test]
#[ignore = "requires local checkpoint"]
fn model_nemotron_transcribe() {
    let Some(dir) = require_env_any(NEMOTRON_ENV_VARS) else {
        return;
    };
    let audio_path = opt_env_any(NEMOTRON_AUDIO_ENV_VARS);
    let mut say_text = opt_env("EREMITE_NEMOTRON_SAY");
    let memory_gb = opt_env_f64("EREMITE_NEMOTRON_MEMORY_GB", 0.0);
    let draft = opt_env_i32("EREMITE_NEMOTRON_DRAFT", 0);
    let mut expect = opt_env("EREMITE_NEMOTRON_EXPECT");
    if audio_path.is_none() && say_text.is_none() {
        say_text = Some(DEFAULT_PHRASE.to_owned());
        if expect.is_none() {
            expect = Some("quick brown fox".to_owned());
        }
    }

    if crate::common::run_isolated_if_parent("nemotron::model_nemotron_transcribe") {
        return;
    }
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&dir);

        // SAFETY: Runs all `eremite_*` runtime calls on this dedicated 16 MiB engine thread.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                memory_gb,
                ..EremiteProcess::default()
            };
            checks.check(
                eremite_init(&raw const proc_cfg) == 0,
                &format!("initialized eremite (memory_gb={memory_gb:.1})"),
            );

            let cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: MODEL_CTX,
                deepseek: EremiteDeepSeekConfig {
                    draft,
                    ..EremiteDeepSeekConfig::default()
                },
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const cfg);
            checks.check(
                !m.is_null(),
                &format!("opened Nemotron-3.5-Transcribe model (draft={draft})"),
            );
            if m.is_null() {
                checks.finish();
                return;
            }

            let t_load0 = monotonic_seconds();
            let loaded = eremite_load(m);
            checks.check(
                loaded == 1,
                &format!(
                    "loaded model weights ({:.2}s)",
                    monotonic_seconds() - t_load0
                ),
            );
            let vocab = eremite_vocab_size(m);
            checks.check(
                vocab == EXPECTED_VOCAB,
                &format!("vocab_size is {EXPECTED_VOCAB} (got {vocab})"),
            );
            let actual_draft = eremite_drafts_per_pass(m);
            checks.check(
                actual_draft == draft,
                &format!("drafts_per_pass matches requested draft={draft} (got {actual_draft})"),
            );
            checks.check(
                eremite_replay_rows(m, 10) == -1,
                "replay_rows reports snapshot-only resume (-1)",
            );

            let audio_bytes = match &audio_path {
                Some(path) => fs::read(path).unwrap_or_default(),
                None => synthesize_wav_with_say(say_text.as_deref().unwrap_or(DEFAULT_PHRASE))
                    .unwrap_or_default(),
            };
            checks.check(
                !audio_bytes.is_empty(),
                &format!("loaded audio ({} bytes)", audio_bytes.len()),
            );
            if audio_bytes.is_empty() {
                checks.finish();
                return;
            }

            let mut err = [0 as c_char; ERR_CAP];
            let data_arr = [audio_bytes.as_ptr()];
            let len_arr = [audio_bytes.len()];
            let media = eremite_media_open(
                m,
                data_arr.as_ptr(),
                len_arr.as_ptr(),
                1,
                err.as_mut_ptr(),
                err.len(),
            );
            checks.check(
                !media.is_null(),
                &format!("decoded audio media (err={})", buf_cstr_lossy(&err)),
            );
            if media.is_null() {
                checks.finish();
                return;
            }

            let tk = eremite_model_tokenizer(m);
            let mut raw_toks = vec![0i32; MAX_PROMPT_TOKENS];
            let mut exp_toks = vec![0i32; MAX_PROMPT_TOKENS];
            let raw_n = eremite_tokenize(
                tk,
                TRANSCRIBE_PROMPT.as_ptr().cast::<c_char>(),
                TRANSCRIBE_PROMPT.len(),
                TokenizeMode::Prompt as c_int,
                raw_toks.as_mut_ptr(),
                MAX_PROMPT_TOKENS as c_int,
            );
            checks.check(
                raw_n > 0,
                &format!("tokenized prompt ({raw_n} base tokens)"),
            );
            let exp_n = eremite_media_expand(
                media,
                raw_toks.as_ptr(),
                raw_n,
                exp_toks.as_mut_ptr(),
                MAX_PROMPT_TOKENS as c_int,
            );
            checks.check(
                exp_n > raw_n,
                &format!("expanded audio span ({exp_n} total prompt tokens)"),
            );

            let t_enc0 = monotonic_seconds();
            let encoded = eremite_media_encode(media, 0);
            let enc_s = monotonic_seconds() - t_enc0;
            checks.check(
                encoded == 1,
                &format!("encoded audio with Perception ({enc_s:.3}s)"),
            );

            let mut st = eremite_state_new(m);
            checks.check(!st.is_null(), "allocated hybrid state");
            let mut snap: *mut EremiteSnapshot = ptr::null_mut();
            let snap_pos = exp_n - 1;
            let t_pre0 = monotonic_seconds();
            let logits = eremite_prefill(
                m,
                st,
                exp_toks.as_ptr(),
                exp_n,
                0,
                0,
                snap_pos,
                &raw mut snap,
                ptr::null_mut(),
                media,
            );
            let pre_s = monotonic_seconds() - t_pre0;
            checks.check(
                !logits.is_null() && !snap.is_null(),
                &format!(
                    "prefilled {exp_n} tokens in {pre_s:.3}s ({:.1} tok/s)",
                    (exp_n as f64) / pre_s
                ),
            );
            if logits.is_null() || snap.is_null() {
                if !snap.is_null() {
                    eremite_snapshot_free(m, snap);
                }
                eremite_media_close(media);
                if !st.is_null() {
                    eremite_state_free(m, st);
                }
                checks.finish();
                return;
            }

            let vocab_usize = vocab as usize;
            let ref_logits = core::slice::from_raw_parts(logits, vocab_usize).to_vec();
            let first_tok = argmax_token(&ref_logits);

            // Verify snapshot restore into a forked state reproduces identical logits.
            let mut st2 = eremite_state_new(m);
            checks.check(!st2.is_null(), "allocated second state for snapshot check");
            if !st2.is_null() {
                eremite_state_copy(m, st2, st, snap_pos);
                eremite_snapshot_restore(m, st2, snap);
                let last_id = exp_toks[snap_pos as usize];
                let last_pos = snap_pos;
                let logits2 = eremite_decode_rows(
                    m,
                    &raw mut st2,
                    &raw const last_id,
                    &raw const last_pos,
                    1,
                );
                checks.check(
                    !logits2.is_null(),
                    "re-decoded last token from restored snapshot",
                );
                if !logits2.is_null() {
                    let s2 = core::slice::from_raw_parts(logits2, vocab_usize);
                    let snap_max = s2
                        .iter()
                        .zip(&ref_logits)
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let first_tok2 = argmax_token(s2);
                    checks.check(
                        first_tok == first_tok2 && snap_max <= SNAP_LOGIT_TOL,
                        &format!(
                            "snapshot restore matches prefill logits (tok={first_tok} vs {first_tok2}, max={snap_max:.2e})"
                        ),
                    );
                }
                eremite_state_free(m, st2);
            }
            eremite_snapshot_free(m, snap);

            // Capture prompt-end snapshot before greedy decoding.
            let prompt_end_snap = eremite_snapshot_take(m, st, exp_n, ptr::null());
            checks.check(!prompt_end_snap.is_null(), "captured prompt-end snapshot");

            // Greedy decode full transcript from `st`.
            let mut text_bytes = Vec::new();
            let mut gen_toks = Vec::with_capacity(MAX_GEN_TOKENS);
            let mut cur_tok = first_tok;
            let mut cur_pos = exp_n;
            let t_dec0 = monotonic_seconds();
            while gen_toks.len() < MAX_GEN_TOKENS && eremite_is_stop_token(m, cur_tok) == 0 {
                gen_toks.push(cur_tok);
                let mut blen: usize = 0;
                let bytes = eremite_token_bytes(tk, cur_tok, &raw mut blen);
                if !bytes.is_null() && blen > 0 {
                    text_bytes
                        .extend_from_slice(core::slice::from_raw_parts(bytes.cast::<u8>(), blen));
                }
                let dl =
                    eremite_decode_rows(m, &raw mut st, &raw const cur_tok, &raw const cur_pos, 1);
                if dl.is_null() {
                    break;
                }
                cur_tok = argmax_token(core::slice::from_raw_parts(dl, vocab_usize));
                cur_pos += 1;
            }
            let dec_s = monotonic_seconds() - t_dec0;
            let gen_count = gen_toks.len();

            // Verify multi-token verify() + accept() on MV (count=5) and MM (count=12) paths.
            if gen_count >= 12 && !prompt_end_snap.is_null() {
                let mut sv = eremite_state_new(m);
                eremite_state_copy(m, sv, st, exp_n);
                eremite_snapshot_restore(m, sv, prompt_end_snap);
                let vrows5 = [gen_toks[0], gen_toks[1], gen_toks[2], 999, 1000];
                let vl5 = eremite_verify(m, sv, vrows5.as_ptr(), 5, exp_n);
                checks.check(!vl5.is_null(), "verify(count=5) MV path succeeded");
                if !vl5.is_null() {
                    let s5 = core::slice::from_raw_parts(vl5, 3 * vocab_usize);
                    let mv_ok = argmax_token(&s5[0..vocab_usize]) == gen_toks[1]
                        && argmax_token(&s5[vocab_usize..2 * vocab_usize]) == gen_toks[2]
                        && argmax_token(&s5[2 * vocab_usize..3 * vocab_usize]) == gen_toks[3];
                    checks.check(
                        mv_ok,
                        "verify(count=5) predicted exact next tokens for rows 0..2",
                    );
                }
                eremite_accept(m, sv, vrows5.as_ptr(), 3, exp_n);
                let next_tok = gen_toks[3];
                let next_pos = exp_n + 3;
                let after_rb = eremite_decode_rows(
                    m,
                    &raw mut sv,
                    &raw const next_tok,
                    &raw const next_pos,
                    1,
                );
                let rb_tok = if after_rb.is_null() {
                    -1
                } else {
                    argmax_token(core::slice::from_raw_parts(after_rb, vocab_usize))
                };
                checks.check(
                    !after_rb.is_null() && rb_tok == gen_toks[4],
                    &format!(
                        "partial accept(3/5) rewound Mamba-2 state accurately (next={rb_tok} vs {})",
                        gen_toks[4]
                    ),
                );

                // MM verify (count=12 > 8): 4 true tokens + 8 wrong tokens -> accept(4).
                eremite_state_copy(m, sv, st, exp_n);
                eremite_snapshot_restore(m, sv, prompt_end_snap);
                let mut vrows12 = [0i32; 12];
                vrows12[..4].copy_from_slice(&gen_toks[..4]);
                for (offset, slot) in vrows12[4..].iter_mut().enumerate() {
                    *slot = 504 + (offset as i32);
                }
                let vl12 = eremite_verify(m, sv, vrows12.as_ptr(), 12, exp_n);
                checks.check(!vl12.is_null(), "verify(count=12) MM path succeeded");
                if !vl12.is_null() {
                    let s12 = core::slice::from_raw_parts(vl12, 4 * vocab_usize);
                    let mm_ok = argmax_token(&s12[0..vocab_usize]) == gen_toks[1]
                        && argmax_token(&s12[vocab_usize..2 * vocab_usize]) == gen_toks[2]
                        && argmax_token(&s12[2 * vocab_usize..3 * vocab_usize]) == gen_toks[3]
                        && argmax_token(&s12[3 * vocab_usize..4 * vocab_usize]) == gen_toks[4];
                    checks.check(
                        mm_ok,
                        "verify(count=12) predicted exact next tokens for rows 0..3",
                    );
                }
                eremite_accept(m, sv, vrows12.as_ptr(), 4, exp_n);
                let p4 = exp_n + 4;
                let vl_full = eremite_verify(m, sv, gen_toks[4..].as_ptr(), 7, p4);
                let full_tok = if vl_full.is_null() {
                    -1
                } else {
                    argmax_token(core::slice::from_raw_parts(
                        vl_full.add(6 * vocab_usize),
                        vocab_usize,
                    ))
                };
                checks.check(
                    !vl_full.is_null() && full_tok == gen_toks[11],
                    &format!(
                        "post-MM-rewind full verify(7) matches sequential decode (tok={full_tok} vs {})",
                        gen_toks[11]
                    ),
                );
                eremite_accept(m, sv, gen_toks[4..].as_ptr(), 7, p4);
                let t11 = gen_toks[11];
                let p11 = exp_n + 11;
                let after_full =
                    eremite_decode_rows(m, &raw mut sv, &raw const t11, &raw const p11, 1);
                let after_tok = if after_full.is_null() {
                    -1
                } else {
                    argmax_token(core::slice::from_raw_parts(after_full, vocab_usize))
                };
                let expect12 = if gen_count > 12 {
                    gen_toks[12]
                } else {
                    cur_tok
                };
                checks.check(
                    !after_full.is_null() && after_tok == expect12,
                    &format!(
                        "full accept(7/7) leaves Mamba-2+KV state exact (tok={after_tok} vs {expect12})"
                    ),
                );
                eremite_state_free(m, sv);
            }

            // Optional MTP speculative decoding check when `EREMITE_NEMOTRON_DRAFT > 0`.
            if draft > 0 && gen_count > 0 && !prompt_end_snap.is_null() {
                let sm = eremite_state_new(m);
                checks.check(!sm.is_null(), "allocated state for MTP speculative decode");
                if !sm.is_null() {
                    eremite_state_copy(m, sm, st, exp_n);
                    eremite_snapshot_restore(m, sm, prompt_end_snap);
                    let greedy = eremite_sampler_new(0.0, 1.0, 0, 0, 0);
                    let mut spec_toks = Vec::with_capacity(MAX_GEN_TOKENS);
                    let mut tok = first_tok;
                    let mut pos = exp_n;
                    let mut total_proposed = 0i32;
                    let mut total_accepted = 0i32;
                    let mut passes = 0i32;
                    let mut t_prop = 0.0f64;
                    let mut t_ver = 0.0f64;
                    let mut t_acc = 0.0f64;
                    let t_spec0 = monotonic_seconds();
                    while spec_toks.len() < MAX_GEN_TOKENS && eremite_is_stop_token(m, tok) == 0 {
                        let mut vrows = [0i32; MAX_VERIFY_ROWS];
                        vrows[0] = tok;
                        let mut nd = draft.min((MAX_VERIFY_ROWS - 1) as c_int);
                        let rem = (MAX_GEN_TOKENS - spec_toks.len() - 1) as c_int;
                        if nd > rem {
                            nd = rem;
                        }
                        if nd <= 0 {
                            spec_toks.push(tok);
                            break;
                        }
                        let ts0 = monotonic_seconds();
                        let q = eremite_propose_drafts(
                            m,
                            sm,
                            tok,
                            pos,
                            vrows.as_mut_ptr().add(1),
                            nd,
                            greedy,
                        );
                        let ts1 = monotonic_seconds();
                        let vl = eremite_verify(m, sm, vrows.as_ptr(), nd + 1, pos);
                        let ts2 = monotonic_seconds();
                        if vl.is_null() {
                            break;
                        }
                        let mut accepted: c_int = 0;
                        let next = eremite_sample_verify_drafts(
                            m,
                            vl,
                            vrows.as_ptr().add(1),
                            nd,
                            q,
                            greedy,
                            &raw mut accepted,
                        );
                        eremite_accept(m, sm, vrows.as_ptr(), accepted + 1, pos);
                        let ts3 = monotonic_seconds();
                        t_prop += ts1 - ts0;
                        t_ver += ts2 - ts1;
                        t_acc += ts3 - ts2;
                        total_proposed += nd;
                        total_accepted += accepted;
                        passes += 1;
                        let take = ((accepted + 1) as usize).min(MAX_GEN_TOKENS - spec_toks.len());
                        spec_toks.extend_from_slice(&vrows[..take]);
                        pos += accepted + 1;
                        tok = next;
                    }
                    let spec_s = monotonic_seconds() - t_spec0;
                    let exact_match = spec_toks == gen_toks && tok == cur_tok;
                    let accept_pct = if total_proposed > 0 {
                        100.0 * (total_accepted as f64) / (total_proposed as f64)
                    } else {
                        0.0
                    };
                    let tok_per_pass = if passes > 0 {
                        (spec_toks.len() as f64) / (passes as f64)
                    } else {
                        0.0
                    };
                    let spec_tps = if spec_s > 0.0 {
                        (spec_toks.len() as f64) / spec_s
                    } else {
                        0.0
                    };
                    let base_tps = if dec_s > 0.0 {
                        (gen_count as f64) / dec_s
                    } else {
                        0.0
                    };
                    let speedup = if base_tps > 0.0 {
                        spec_tps / base_tps
                    } else {
                        0.0
                    };
                    println!(
                        "MTP (draft={draft}): {} tokens in {spec_s:.3}s ({spec_tps:.1} tok/s vs {base_tps:.1} tok/s baseline = {speedup:.2}x), {total_accepted}/{total_proposed} drafts accepted ({accept_pct:.1}%, {tok_per_pass:.2} tok/pass) [propose={t_prop:.3}s verify={t_ver:.3}s accept={t_acc:.3}s]",
                        spec_toks.len()
                    );
                    checks.check(
                        exact_match,
                        &format!(
                            "MTP speculative decode (draft={draft}) matches baseline token-for-token ({} vs {gen_count} tokens, stop={tok} vs {cur_tok})",
                            spec_toks.len()
                        ),
                    );
                    checks.check(
                        total_accepted > 0,
                        &format!(
                            "MTP draft head achieved non-zero draft acceptance ({total_accepted}/{total_proposed} = {accept_pct:.1}%)"
                        ),
                    );
                    eremite_sampler_free(greedy);
                    eremite_state_free(m, sm);
                }
            }
            if !prompt_end_snap.is_null() {
                eremite_snapshot_free(m, prompt_end_snap);
            }

            let text = String::from_utf8_lossy(&text_bytes);
            eremite_refresh_stats();
            let mut stats = EremiteStats::default();
            eremite_read_stats(m, &raw mut stats);
            let tps = if gen_count > 0 && dec_s > 0.0 {
                (gen_count as f64) / dec_s
            } else {
                0.0
            };
            println!("TRANSCRIPT ({gen_count} tokens, {dec_s:.3}s, {tps:.1} tok/s): {text}");
            println!(
                "STATS: dense={:.2} GiB cache={:.2} GiB ({}/{} slots, {} uncached) decode_hits={} decode_misses={} ssd={:.2} GiB read_s={:.3}s",
                (stats.dense_bytes as f64) / GIB,
                (stats.cache_bytes as f64) / GIB,
                stats.slots,
                stats.experts,
                stats.uncached,
                stats.decode.hits,
                stats.decode.misses,
                (stats.cache.bytes as f64) / GIB,
                stats.cache.read_s,
            );
            checks.check(
                gen_count > 0 && eremite_is_stop_token(m, cur_tok) != 0,
                &format!("decoded non-empty transcript ending cleanly at EOS (tok={cur_tok})"),
            );
            if let Some(needle) = &expect {
                checks.check(
                    contains_ci(&text, needle),
                    &format!("transcript contains expected text '{needle}'"),
                );
            }

            if eremite_can_align_audio(m) != 0 {
                let mut words_ptr: *mut EremiteAudioWord = ptr::null_mut();
                let mut n_words: c_int = 0;
                let mut clip_dur: f64 = 0.0;
                let mut align_err = [0 as c_char; ERR_CAP];
                let t_al0 = monotonic_seconds();
                let al_ok = eremite_align_audio(
                    m,
                    audio_bytes.as_ptr(),
                    audio_bytes.len(),
                    text_bytes.as_ptr().cast::<c_char>(),
                    text_bytes.len(),
                    &raw mut words_ptr,
                    &raw mut n_words,
                    &raw mut clip_dur,
                    align_err.as_mut_ptr(),
                    align_err.len(),
                );
                let al_s = monotonic_seconds() - t_al0;
                let mut mono = true;
                if !words_ptr.is_null() && n_words > 0 {
                    let words = core::slice::from_raw_parts(words_ptr, n_words as usize);
                    for (i, w) in words.iter().enumerate() {
                        if w.byte_start < 0
                            || w.byte_end <= w.byte_start
                            || (w.byte_end as usize) > text_bytes.len()
                            || w.start < 0.0
                            || w.end < w.start
                            || w.end > clip_dur + END_TIME_SLACK
                        {
                            mono = false;
                        }
                        if i > 0 && w.start < words[i - 1].end - MONO_TIME_SLACK {
                            mono = false;
                        }
                    }
                }
                checks.check(
                    al_ok == 1 && n_words > 0 && mono && clip_dur > 0.0,
                    &format!(
                        "eremite_align_audio aligned {n_words} words over {clip_dur:.2}s in {al_s:.4}s (err={})",
                        buf_cstr_lossy(&align_err)
                    ),
                );
                eremite_audio_words_free(words_ptr);
            }

            eremite_media_close(media);
            eremite_state_free(m, st);
        }
        checks.finish();
    });
}
