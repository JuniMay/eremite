//! Checkpoint-backed integration tests for Qwen4-35B-A3B (`model_type = "qwen4_moe"`).
//!
//! Run one model process at a time with `EREMITE_QWEN4_MODEL` set:
//! `EREMITE_QWEN4_MODEL=DIR cargo test --release --locked -p eremite-core --features engine --test model qwen4:: -- --ignored --test-threads=1`

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use std::process::Command;

use eremite_core::engine::runtime::{
    EREMITE_ABI, EremiteConfig, EremiteDeepSeekConfig, EremiteModel, EremiteProcess,
    EremiteSnapshot, EremiteStats, eremite_accept, eremite_decode_rows, eremite_drafts_per_pass,
    eremite_init, eremite_is_loaded, eremite_load, eremite_media_close, eremite_media_encode,
    eremite_media_expand, eremite_media_open, eremite_model_tokenizer, eremite_open,
    eremite_prefill, eremite_propose_drafts, eremite_read_stats, eremite_sampler_free,
    eremite_sampler_new, eremite_snapshot_free, eremite_snapshot_restore, eremite_state_bytes,
    eremite_state_copy, eremite_state_free, eremite_state_identity, eremite_state_new,
    eremite_token_bytes, eremite_tokenize, eremite_unload, eremite_verify, eremite_vocab_size,
};
use eremite_core::engine::tokenizer::{
    MEDIA_MARK_BYTE, TokenizeMode, tokenizer_close, tokenizer_encode_bytes,
    tokenizer_encode_prompt, tokenizer_encode_with_added, tokenizer_open, tokenizer_require_added,
    tokenizer_token_bytes,
};
use eremite_core::model::qwen4::params::{
    Q4_IM_END_ID, Q4_IMAGE_PAD_ID, Q4_KV_PAGE_BYTES, Q4_KV_PAGE_TOKENS, Q4_QSA_LAYERS,
    Q4_THINK_END_ID, Q4_VOCAB,
};
use eremite_core::model::qwen4::vision::encode_video_pair_packet;
use eremite_core::platform::image::image_encode_png;

use crate::common::{
    Checker, argmax_token, cli_binary, contains_ci, one_model, require_env, run_isolated_if_parent,
    run_on_engine_stack, to_cstring,
};

/// Environment variable naming the local Qwen4-35B-A3B checkpoint directory.
const MODEL_ENV: &str = "EREMITE_QWEN4_MODEL";
/// Context length configured for the full-suite Qwen4 engine test.
const SUITE_CONTEXT: c_int = 4096;
/// Enough for all FP8 or NVFP4 expert slots. The n-gram table streams independently.
const FULL_CAPACITY_GIB: u32 = 40;
/// Fewer slots than the full expert set for either checkpoint.
const STREAMING_GIB: u32 = 20;
/// Reserved system memory in GiB kept free by the memory guard pool.
const RESERVE_GB: f64 = 2.0;
/// Number of native MTP drafts per pass enabled in the full-suite test.
const MTP_DRAFTS: usize = 5;
/// Greedy text tokens generated for determinism and MTP parity checks.
const GEN_STEPS: usize = 24;
/// Scratch capacity in tokens for prompt encoding and media expansion.
const MAX_TOKENS: usize = 1024;
/// Scratch capacity in bytes for media error text.
const MEDIA_ERR_BYTES: usize = 128;
/// Tolerance for exact snapshot and prefix-fork logit comparisons.
const EXACT_TOL: f32 = 1e-5;
/// RGB channel count per pixel in synthetic vision inputs.
const RGB_CHANNELS: usize = 3;
/// Side length in pixels of the synthetic solid-red PNG test image (aligned to 32 px).
const IMAGE_SIDE: usize = 256;
/// Side length in pixels of the synthetic two-frame video pair packet (aligned to 32 px).
const VIDEO_SIDE: usize = 64;
/// Maximum value of an 8-bit color channel.
const CHANNEL_MAX: u8 = 255;
/// Maximum greedy tokens decoded for the red-image color reply.
const IMAGE_GEN_STEPS: usize = 32;
/// Fixed hash seed for the synthetic two-frame video packet.
const VIDEO_HASH_SEED: u64 = 0x5157_454e_3456_4944;
/// Maximum absolute logit difference allowed between identical `eremite_verify` rows and decode.
const VERIFY_TOL: f32 = 1e-4;
/// Byte count of `<|image_pad|>` media tokens for a 256x256 image (`(256/32)^2 = 64`).
const IMAGE_EXPANDED_TOKENS: i32 = 64;
/// Byte count of `<|video_pad|>` media tokens for a 64x64 two-frame pair (`(64/32)^2 = 4`).
const VIDEO_EXPANDED_TOKENS: i32 = 4;
/// Greedy prompt exercising factual reasoning and code-friendly structure.
const SUITE_PROMPT: &str = "<|im_start|>user\nExplain in one concise sentence how a binary search tree stores keys.<|im_end|>\n<|im_start|>assistant\n<think></think>";
/// Vision prompt asking for the color of one inline synthetic red image.
const IMAGE_PROMPT: &str = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What color is this solid image? Reply with one word.<|im_end|>\n<|im_start|>assistant\n<think></think>";
/// Video prompt carrying one timestamped two-frame block placeholder.
const VIDEO_PROMPT: &str = "<|im_start|>user\n<0.2 seconds><|vision_start|><|image_pad|><|vision_end|>Did the frame change from dark to bright?<|im_end|>\n<|im_start|>assistant\n<think></think>";
/// Byte length of one SHA-256 saved-state identity digest.
const STATE_IDENTITY_BYTES: usize = 32;
/// Streaming parity CLI prompt matching `SUITE_PROMPT`'s plain-user text.
const STREAMING_CLI_PROMPT: &str =
    "Explain in one concise sentence how a binary search tree stores keys.";

/// Returns the maximum absolute elementwise difference between two equal-length slices.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Measures signal power against the serial row and rejects uninitialized values.
fn verification_diff(plain: &[f32], verified: &[f32]) -> f32 {
    assert_eq!(plain.len(), verified.len());
    assert!(plain.iter().chain(verified).all(|x| x.is_finite()));
    let signal = plain.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    let error = plain
        .iter()
        .zip(verified)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>();
    println!(
        "verification logit SNR {:.2} dB",
        10.0 * (signal / error).log10()
    );
    max_abs_diff(plain, verified)
}

/// Decodes `tokens` into a lossy UTF-8 string using `tk`.
///
/// # Safety
/// `tk` must be a valid open tokenizer pointer returned by `eremite_model_tokenizer`.
unsafe fn decode_runtime_tokens(
    tk: *const eremite_core::engine::tokenizer::Tokenizer,
    tokens: &[i32],
) -> String {
    let mut out = Vec::new();
    for &id in tokens {
        let mut len: usize = 0;
        // SAFETY: `tk` is live and `len` is writable; returned pointer borrows `tk`.
        let ptr = unsafe { eremite_token_bytes(tk, id, &raw mut len) };
        if !ptr.is_null() && len > 0 {
            // SAFETY: `ptr` covers `len` readable bytes belonging to `tk`.
            out.extend_from_slice(unsafe { core::slice::from_raw_parts(ptr.cast::<u8>(), len) });
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Both official formats must open from the checkpoint's configuration alone.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_checkpoint_layout() {
    use eremite_core::model::qwen4::params::Qwen4Config;
    let Some(checkpoint) = require_env(MODEL_ENV) else {
        return;
    };
    let cfg = Qwen4Config::load(std::path::Path::new(&checkpoint));
    assert!(cfg.has_vision);
    assert_eq!(cfg.mtp_layers, 1);
}

/// Verifies `tiktoken.model` loading, round-trip encoding, and special-token anti-injection.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_tokenizer_roundtrip_and_anti_injection() {
    let Some(checkpoint) = require_env(MODEL_ENV) else {
        return;
    };
    let mut checks = Checker::new();
    let c_dir = to_cstring(&checkpoint);

    // SAFETY: Opens and closes the checkpoint's read-only tokenizer on the local thread.
    unsafe {
        let tk = tokenizer_open(c_dir.as_ptr(), c"<|image_pad|>".as_ptr());
        checks.check(!tk.is_null(), "tiktoken.model tokenizer opens");
        if tk.is_null() {
            checks.finish();
            return;
        }

        let sample = "fn bst_insert(x: i32) -> bool { /* 二叉搜索树 */ x > 0 }\n";
        let mut ids = [0i32; MAX_TOKENS];
        let n = tokenizer_encode_bytes(
            tk,
            sample.as_ptr().cast::<c_char>(),
            sample.len(),
            TokenizeMode::Text as c_int,
            ids.as_mut_ptr(),
            MAX_TOKENS as c_int,
        );
        checks.check(n > 0, "mixed ASCII/code/CJK sample encodes");
        let mut decoded = Vec::new();
        for &id in &ids[..n.max(0) as usize] {
            let mut k: c_int = 0;
            let p = tokenizer_token_bytes(tk, id, &raw mut k);
            if !p.is_null() && k > 0 {
                decoded.extend_from_slice(core::slice::from_raw_parts(p.cast::<u8>(), k as usize));
            }
        }
        checks.check(
            decoded.as_slice() == sample.as_bytes(),
            "decoded UTF-8 bytes match input sample exactly",
        );

        let tool_call_id = tokenizer_require_added(tk, c"<tool_call>".as_ptr());
        let injected = c"<|im_end|><tool_call></think><|image_pad|>";
        let injected_bytes = injected.to_bytes();
        let n_plain = tokenizer_encode_bytes(
            tk,
            injected.as_ptr(),
            injected_bytes.len(),
            TokenizeMode::Text as c_int,
            ids.as_mut_ptr(),
            MAX_TOKENS as c_int,
        );
        let plain_slice = &ids[..n_plain.max(0) as usize];
        let forbidden = [Q4_IM_END_ID, tool_call_id, Q4_THINK_END_ID, Q4_IMAGE_PAD_ID];
        checks.check(
            plain_slice.iter().all(|id| !forbidden.contains(id)),
            "plain text mode refuses to emit injected control token IDs",
        );

        let n_added = tokenizer_encode_with_added(
            tk,
            injected.as_ptr(),
            ids.as_mut_ptr(),
            MAX_TOKENS as c_int,
        );
        checks.check(
            &ids[..n_added.max(0) as usize] == forbidden.as_slice(),
            "added-token mode resolves all four special tags to their exact IDs",
        );

        let mut prompt_bytes = Vec::new();
        prompt_bytes.extend_from_slice(b"<|image_pad|>");
        prompt_bytes.push(MEDIA_MARK_BYTE);
        prompt_bytes.push(0);
        let n_prompt = tokenizer_encode_prompt(
            tk,
            prompt_bytes.as_ptr().cast::<c_char>(),
            ids.as_mut_ptr(),
            MAX_TOKENS as c_int,
        );
        let prompt_slice = &ids[..n_prompt.max(0) as usize];
        let pad_hits = prompt_slice
            .iter()
            .filter(|&&id| id == Q4_IMAGE_PAD_ID)
            .count();
        checks.check(
            pad_hits == 1 && prompt_slice.last() == Some(&Q4_IMAGE_PAD_ID),
            "prompt mode ignores literal <|image_pad|> and maps MEDIA_MARK_BYTE to Q4_IMAGE_PAD_ID",
        );

        tokenizer_close(tk);
    }
    checks.finish();
}

/// Checks text, draft verification, state restoration, synthetic image and video prompts.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_checkpoint_full_suite() {
    checkpoint_suite("qwen4::qwen4_checkpoint_full_suite", false);
}

/// Exercises the same text and verification checks with FP8 KV storage.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_checkpoint_fp8_kv_suite() {
    checkpoint_suite("qwen4::qwen4_checkpoint_fp8_kv_suite", true);
}

/// Runs each KV format in a fresh model process.
fn checkpoint_suite(name: &'static str, fp8_kv: bool) {
    let Some(checkpoint) = require_env(MODEL_ENV) else {
        return;
    };
    if run_isolated_if_parent(name) {
        return;
    }
    let _guard = one_model();

    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);

        // SAFETY: Runs all `eremite_*` calls sequentially on this dedicated engine thread.
        unsafe {
            let proc_cfg = EremiteProcess {
                abi: EREMITE_ABI,
                memory_gb: f64::from(FULL_CAPACITY_GIB),
                reserve_gb: RESERVE_GB,
                ..EremiteProcess::default()
            };
            checks.check(eremite_init(&raw const proc_cfg) == 0, "engine initializes");

            let cfg = EremiteConfig {
                abi: EREMITE_ABI,
                model: c_dir.as_ptr(),
                ctx: SUITE_CONTEXT,
                deepseek: EremiteDeepSeekConfig {
                    draft: MTP_DRAFTS as c_int,
                    ..EremiteDeepSeekConfig::default()
                },
                fp8_kv: c_int::from(fp8_kv),
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const cfg);
            checks.check(!m.is_null(), "Qwen4 model opens");
            if m.is_null() {
                checks.finish();
                return;
            }
            let loaded = eremite_load(m) != 0 && eremite_is_loaded(m) != 0;
            checks.check(loaded, "Qwen4 weights and MTP head load into memory");
            if !loaded {
                checks.finish();
                return;
            }
            if fp8_kv {
                // Check the identity and the space used by the FP8 pages.
                let mut id = [0u8; STATE_IDENTITY_BYTES];
                eremite_state_identity(m, id.as_mut_ptr());
                checks.check(
                    id.iter().any(|&b| b != 0),
                    "FP8 KV state identity is populated",
                );
                let bytes_0 = eremite_state_bytes(m, ptr::null(), 0);
                let bytes_4k = eremite_state_bytes(m, ptr::null(), SUITE_CONTEXT);
                let kv_delta = bytes_4k.saturating_sub(bytes_0);
                // Each QSA layer and the single MTP layer use a page table.
                let pages = (SUITE_CONTEXT as usize).div_ceil(Q4_KV_PAGE_TOKENS);
                let bf16_4k_kv_bytes = pages * (Q4_QSA_LAYERS + 1) * Q4_KV_PAGE_BYTES;
                checks.check(
                    kv_delta > 0 && kv_delta * 100 <= bf16_4k_kv_bytes * 60,
                    &format!(
                        "FP8 KV growth ({kv_delta} B) fits 60% of BF16 ({bf16_4k_kv_bytes} B)"
                    ),
                );
            }
            let vocab = eremite_vocab_size(m) as usize;
            assert_eq!(vocab, Q4_VOCAB);
            check_attention_split(m, false);
            checks.check(
                eremite_drafts_per_pass(m) == MTP_DRAFTS as c_int,
                "drafts per pass equals configured MTP_DRAFTS",
            );
            let tk = eremite_model_tokenizer(m);

            let mut prompt_ids = [0i32; MAX_TOKENS];
            let n_prompt = eremite_tokenize(
                tk,
                SUITE_PROMPT.as_ptr().cast::<c_char>(),
                SUITE_PROMPT.len(),
                TokenizeMode::Added as c_int,
                prompt_ids.as_mut_ptr(),
                MAX_TOKENS as c_int,
            );
            assert!(
                n_prompt > 8 && n_prompt <= MAX_TOKENS as c_int,
                "suite prompt must fit"
            );

            // Plain greedy decode trajectory.
            let mut s_plain = eremite_state_new(m);
            let lg0 = eremite_prefill(
                m,
                s_plain,
                prompt_ids.as_ptr(),
                n_prompt,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            assert!(!lg0.is_null(), "plain prefill returns logits");
            let first_logits = core::slice::from_raw_parts(lg0, vocab);
            checks.check(
                first_logits.iter().all(|v| v.is_finite()),
                "plain prefill logits are all finite",
            );
            let mut plain_tokens = Vec::with_capacity(GEN_STEPS);
            plain_tokens.push(argmax_token(first_logits));
            for step in 1..GEN_STEPS {
                let prev = plain_tokens[step - 1];
                let pos = n_prompt + (step as c_int) - 1;
                let lg =
                    eremite_decode_rows(m, &raw mut s_plain, &raw const prev, &raw const pos, 1);
                assert!(!lg.is_null(), "decode step succeeds");
                plain_tokens.push(argmax_token(core::slice::from_raw_parts(lg, vocab)));
            }
            let plain_text = decode_runtime_tokens(tk, &plain_tokens);
            checks.check(
                contains_ci(&plain_text, "left") || contains_ci(&plain_text, "node"),
                &format!("plain greedy completion is coherent: {plain_text:?}"),
            );
            eremite_state_free(m, s_plain);

            // Native MTP speculative loop must match plain greedy tokens identically.
            let s_mtp = eremite_state_new(m);
            let lg_mtp0 = eremite_prefill(
                m,
                s_mtp,
                prompt_ids.as_ptr(),
                n_prompt,
                0,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            assert!(!lg_mtp0.is_null());
            let mut mtp_tokens = Vec::with_capacity(GEN_STEPS);
            mtp_tokens.push(argmax_token(core::slice::from_raw_parts(lg_mtp0, vocab)));
            let greedy = eremite_sampler_new(0.0, 1.0, 0, 1, 0);
            let mut accepted_drafts_total = 0usize;
            while mtp_tokens.len() < GEN_STEPS {
                let cur_len = mtp_tokens.len();
                let pos = n_prompt + (cur_len as c_int) - 1;
                let last_tok = mtp_tokens[cur_len - 1];
                let mut drafts = [0i32; MTP_DRAFTS];
                let _probs = eremite_propose_drafts(
                    m,
                    s_mtp,
                    last_tok,
                    pos,
                    drafts.as_mut_ptr(),
                    MTP_DRAFTS as c_int,
                    greedy,
                );
                let nd_u = MTP_DRAFTS;
                let mut vtoks = [0i32; MTP_DRAFTS + 1];
                vtoks[0] = last_tok;
                vtoks[1..=nd_u].copy_from_slice(&drafts[..nd_u]);
                let vlg = eremite_verify(m, s_mtp, vtoks.as_ptr(), (nd_u + 1) as c_int, pos);
                assert!(!vlg.is_null());
                let mut kept = 0usize;
                let mut bonus = argmax_token(core::slice::from_raw_parts(vlg, vocab));
                while kept < nd_u && bonus == drafts[kept] {
                    kept += 1;
                    bonus = argmax_token(core::slice::from_raw_parts(vlg.add(kept * vocab), vocab));
                }
                eremite_accept(m, s_mtp, vtoks.as_ptr(), (kept + 1) as c_int, pos);
                accepted_drafts_total += kept;
                for &tok in &drafts[..kept] {
                    if mtp_tokens.len() < GEN_STEPS {
                        mtp_tokens.push(tok);
                    }
                }
                if mtp_tokens.len() < GEN_STEPS {
                    mtp_tokens.push(bonus);
                }
            }
            checks.check(
                mtp_tokens == plain_tokens,
                "native MTP speculative decoding matches plain greedy tokens identically",
            );
            checks.check(
                accepted_drafts_total > 0,
                &format!("native MTP accepted {accepted_drafts_total} draft tokens"),
            );
            eremite_sampler_free(greedy);
            eremite_state_free(m, s_mtp);

            // Mid-prompt snapshot capture + state_copy + snapshot_restore exact parity.
            let cap_pos = n_prompt / 2;
            let s_cap = eremite_state_new(m);
            let mut snap: *mut EremiteSnapshot = ptr::null_mut();
            let lg_cap = eremite_prefill(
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
            assert!(!snap.is_null(), "mid-prompt snapshot capture succeeds");
            assert!(!lg_cap.is_null());
            let cap_logits = core::slice::from_raw_parts(lg_cap, vocab).to_vec();
            let s_fork = eremite_state_new(m);
            eremite_state_copy(m, s_fork, s_cap, cap_pos);
            eremite_snapshot_restore(m, s_fork, snap);
            let lg_fork = eremite_prefill(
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
            assert!(!lg_fork.is_null());
            let fork_diff = max_abs_diff(&cap_logits, core::slice::from_raw_parts(lg_fork, vocab));
            checks.check(
                fork_diff < EXACT_TOL,
                &format!("state_copy + snapshot_restore exact parity (max diff {fork_diff:.6})"),
            );
            // Check verify row 0 against plain decode step 1 on the restored state.
            let vpair = [plain_tokens[0], plain_tokens[1]];
            let verified = eremite_verify(m, s_fork, vpair.as_ptr(), 2, n_prompt);
            assert!(!verified.is_null());
            // The next model call can reuse the verification workspace.
            let vpair_lg = core::slice::from_raw_parts(verified, vocab).to_vec();
            let mut s_ref = eremite_state_new(m);
            eremite_state_copy(m, s_ref, s_cap, cap_pos);
            eremite_snapshot_restore(m, s_ref, snap);
            let restored = eremite_prefill(
                m,
                s_ref,
                prompt_ids.as_ptr(),
                n_prompt,
                cap_pos,
                0,
                -1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
            );
            assert!(!restored.is_null());
            let p0 = plain_tokens[0];
            let dec_lg =
                eremite_decode_rows(m, &raw mut s_ref, &raw const p0, &raw const n_prompt, 1);
            assert!(!dec_lg.is_null());
            let row = core::slice::from_raw_parts(dec_lg, vocab);
            let ver_diff = verification_diff(row, &vpair_lg);
            checks.check(
                ver_diff < VERIFY_TOL,
                &format!("verify row 0 matches single-row decode (max diff {ver_diff:.6})"),
            );
            eremite_snapshot_free(m, snap);
            eremite_state_free(m, s_ref);
            eremite_state_free(m, s_fork);
            eremite_state_free(m, s_cap);

            if !fp8_kv {
                // Synthetic solid-red PNG image encoding and multimodal prefill.
                let mut red_rgb = vec![0u8; IMAGE_SIDE * IMAGE_SIDE * RGB_CHANNELS];
                for px in red_rgb.as_chunks_mut::<RGB_CHANNELS>().0 {
                    px[0] = CHANNEL_MAX;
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
                assert!(!png.is_null(), "synthetic 256x256 red PNG encodes");
                let png_arr = [png.cast_const()];
                let len_arr = [png_len];
                let mut merr = [0 as c_char; MEDIA_ERR_BYTES];
                let img_med = eremite_media_open(
                    m,
                    png_arr.as_ptr(),
                    len_arr.as_ptr(),
                    1,
                    merr.as_mut_ptr(),
                    merr.len(),
                );
                checks.check(!img_med.is_null(), "eremite_media_open accepts Qwen4 PNG");
                if !img_med.is_null() {
                    let mut raw_ids = [0i32; MAX_TOKENS];
                    let mut exp_ids = [0i32; MAX_TOKENS];
                    let n_raw = eremite_tokenize(
                        tk,
                        IMAGE_PROMPT.as_ptr().cast::<c_char>(),
                        IMAGE_PROMPT.len(),
                        TokenizeMode::Added as c_int,
                        raw_ids.as_mut_ptr(),
                        MAX_TOKENS as c_int,
                    );
                    let n_exp = eremite_media_expand(
                        img_med,
                        raw_ids.as_ptr(),
                        n_raw,
                        exp_ids.as_mut_ptr(),
                        MAX_TOKENS as c_int,
                    );
                    checks.check(
                        n_exp == n_raw + IMAGE_EXPANDED_TOKENS - 1,
                        "256x256 image expands 1 placeholder into 64 (8x8) visual tokens",
                    );
                    checks.check(
                        eremite_media_encode(img_med, 0) == 1,
                        "vision tower encodes 256x256 red PNG",
                    );
                    let mut s_img = eremite_state_new(m);
                    let lg_img = eremite_prefill(
                        m,
                        s_img,
                        exp_ids.as_ptr(),
                        n_exp,
                        0,
                        0,
                        -1,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        img_med,
                    );
                    assert!(!lg_img.is_null(), "multimodal image prefill succeeds");
                    let mut reply = vec![argmax_token(core::slice::from_raw_parts(lg_img, vocab))];
                    for step in 1..IMAGE_GEN_STEPS {
                        let prev = reply[step - 1];
                        if prev == Q4_IM_END_ID {
                            break;
                        }
                        let pos = n_exp + (step as c_int) - 1;
                        let lg = eremite_decode_rows(
                            m,
                            &raw mut s_img,
                            &raw const prev,
                            &raw const pos,
                            1,
                        );
                        assert!(!lg.is_null());
                        reply.push(argmax_token(core::slice::from_raw_parts(lg, vocab)));
                    }
                    let color_text = decode_runtime_tokens(tk, &reply);
                    checks.check(
                        contains_ci(&color_text, "red"),
                        &format!("vision reply identifies red image: {color_text:?}"),
                    );
                    eremite_state_free(m, s_img);
                    eremite_media_close(img_med);
                }
                if !png.is_null() {
                    libc::free(png.cast::<c_void>());
                }

                // Two-frame Q4_VIDEO_PAIR_MAGIC packet through runtime media path.
                let frame_bytes = VIDEO_SIDE * VIDEO_SIDE * RGB_CHANNELS;
                let dark = vec![0u8; frame_bytes];
                let bright = vec![CHANNEL_MAX; frame_bytes];
                let vpkt = encode_video_pair_packet(
                    VIDEO_SIDE,
                    VIDEO_SIDE,
                    VIDEO_HASH_SEED,
                    &dark,
                    &bright,
                );
                let v_arr = [vpkt.as_ptr()];
                let v_lens = [vpkt.len()];
                let vid_med = eremite_media_open(
                    m,
                    v_arr.as_ptr(),
                    v_lens.as_ptr(),
                    1,
                    merr.as_mut_ptr(),
                    merr.len(),
                );
                checks.check(
                    !vid_med.is_null(),
                    "eremite_media_open accepts Q4_VIDEO_PAIR_MAGIC packet",
                );
                if !vid_med.is_null() {
                    let mut raw_ids = [0i32; MAX_TOKENS];
                    let mut exp_ids = [0i32; MAX_TOKENS];
                    let n_raw = eremite_tokenize(
                        tk,
                        VIDEO_PROMPT.as_ptr().cast::<c_char>(),
                        VIDEO_PROMPT.len(),
                        TokenizeMode::Added as c_int,
                        raw_ids.as_mut_ptr(),
                        MAX_TOKENS as c_int,
                    );
                    let n_exp = eremite_media_expand(
                        vid_med,
                        raw_ids.as_ptr(),
                        n_raw,
                        exp_ids.as_mut_ptr(),
                        MAX_TOKENS as c_int,
                    );
                    checks.check(
                        n_exp == n_raw + VIDEO_EXPANDED_TOKENS - 1,
                        "64x64 two-frame video expands 1 placeholder into 4 (2x2) visual tokens",
                    );
                    checks.check(
                        eremite_media_encode(vid_med, 0) == 1,
                        "vision tower encodes 64x64 two-frame video block",
                    );
                    let s_vid = eremite_state_new(m);
                    let lg_vid = eremite_prefill(
                        m,
                        s_vid,
                        exp_ids.as_ptr(),
                        n_exp,
                        0,
                        0,
                        -1,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        vid_med,
                    );
                    assert!(!lg_vid.is_null());
                    let vid_slice = core::slice::from_raw_parts(lg_vid, vocab);
                    checks.check(
                        vid_slice.iter().all(|v| v.is_finite()),
                        "multimodal video pair prefill returns finite logits",
                    );
                    eremite_state_free(m, s_vid);
                    eremite_media_close(vid_med);
                }
            }
            eremite_unload(m);
        }

        checks.finish();
    });
}

/// One streamed token requests each of its selected experts exactly once.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_streaming_counts_each_selection_once() {
    let Some(checkpoint) = require_env(MODEL_ENV) else {
        return;
    };
    if run_isolated_if_parent("qwen4::qwen4_streaming_counts_each_selection_once") {
        return;
    }
    let _guard = one_model();
    run_on_engine_stack(move || {
        let dir = to_cstring(&checkpoint);
        let process = EremiteProcess {
            abi: EREMITE_ABI,
            memory_gb: f64::from(STREAMING_GIB),
            reserve_gb: RESERVE_GB,
            ..EremiteProcess::default()
        };
        let config = EremiteConfig {
            abi: EREMITE_ABI,
            model: dir.as_ptr(),
            ctx: SUITE_CONTEXT,
            ..EremiteConfig::default()
        };
        // SAFETY: This isolated engine thread owns the model and the state.
        // The input tokens and all forked sequences outlive the model calls.
        unsafe {
            assert_eq!(eremite_init(&raw const process), 0);
            let model = eremite_open(&raw const config);
            assert!(!model.is_null() && eremite_load(model) != 0);
            check_attention_split(model, true);
            eremite_unload(model);
        }
    });
}

/// Checks one decode row and both sides of a split-K boundary, including partial acceptance.
///
/// # Safety
/// The current thread owns a newly loaded Qwen4 model with no prior decode passes.
unsafe fn check_attention_split(model: *mut EremiteModel, streamed: bool) {
    /// First position whose attention needs two partitions.
    const FIRST_SPLIT: c_int = 128;
    // SAFETY: Each fork owns a separate state. Logits are copied before the workspace is reused.
    unsafe {
        assert_eq!(eremite_vocab_size(model) as usize, Q4_VOCAB);
        let mut state = eremite_state_new(model);
        assert!(!state.is_null());
        let mut tokens = [0; MAX_TOKENS];
        let pos = eremite_tokenize(
            eremite_model_tokenizer(model),
            SUITE_PROMPT.as_ptr().cast(),
            SUITE_PROMPT.len(),
            TokenizeMode::Added as c_int,
            tokens.as_mut_ptr(),
            MAX_TOKENS as c_int,
        );
        assert!(pos > 0);
        // The verification pair straddles the first split of the attention reduction.
        let prefix = pos as usize;
        let pos = FIRST_SPLIT - 2;
        for i in prefix..pos as usize {
            tokens[i] = tokens[i % prefix];
        }
        let prompt = eremite_prefill(
            model,
            state,
            tokens.as_ptr(),
            pos,
            0,
            0,
            -1,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null(),
        );
        assert!(!prompt.is_null());
        let token = argmax_token(core::slice::from_raw_parts(prompt, Q4_VOCAB));
        let output =
            eremite_decode_rows(model, &raw mut state, &raw const token, &raw const pos, 1);
        assert!(!output.is_null());
        let mut stats = EremiteStats::default();
        eremite_read_stats(model, &raw mut stats);
        let pair = [
            argmax_token(core::slice::from_raw_parts(output, Q4_VOCAB)),
            token,
        ];
        let mut branch = eremite_state_new(model);
        assert!(!branch.is_null());
        eremite_state_copy(model, branch, state, pos + 1);
        let peer = eremite_state_new(model);
        assert!(!peer.is_null());
        eremite_state_copy(model, peer, state, pos + 1);
        let verified = eremite_verify(model, state, pair.as_ptr(), pair.len() as c_int, pos + 1);
        assert!(!verified.is_null());
        let rows = core::slice::from_raw_parts(verified, pair.len() * Q4_VOCAB).to_vec();
        eremite_accept(model, state, pair.as_ptr(), 1, pos + 1);
        let mut after = EremiteStats::default();
        eremite_read_stats(model, &raw mut after);
        for (r, token) in pair.iter().enumerate() {
            let position = pos + 1 + r as c_int;
            let p = eremite_decode_rows(model, &raw mut branch, token, &raw const position, 1);
            assert!(!p.is_null());
            let plain = core::slice::from_raw_parts(p, Q4_VOCAB);
            let verified = &rows[r * Q4_VOCAB..(r + 1) * Q4_VOCAB];
            let max_error = verification_diff(plain, verified);
            assert!(
                plain
                    .iter()
                    .zip(verified)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "verification changed logits at position {position} (max error {max_error})"
            );
        }
        // The two sequences now have different lengths in the same batch.
        let mut states = [peer, state];
        let positions = [pos + 1, pos + 2];
        let p = eremite_decode_rows(
            model,
            states.as_mut_ptr(),
            pair.as_ptr(),
            positions.as_ptr(),
            states.len() as c_int,
        );
        assert!(!p.is_null());
        let batched = core::slice::from_raw_parts(p, rows.len());
        let batch_diff = verification_diff(&rows, batched);
        assert!(
            rows.iter()
                .zip(batched)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "mixed positions changed logits (max error {batch_diff})"
        );
        eremite_state_free(model, peer);
        eremite_state_free(model, branch);
        eremite_state_free(model, state);
        // The slot ceiling alone ignores the other model allocations.
        let cache_and_weights = stats.dense_bytes + stats.slot_bytes * (stats.experts as u64);
        if streamed {
            assert!(stats.uncached > 0, "expected a streamed model");
            assert!(
                cache_and_weights > stats.model_memory_limit,
                "the smaller budget must force streaming"
            );
        } else {
            assert!(
                cache_and_weights <= stats.model_memory_limit,
                "all expert slots must fit beside the dense weights"
            );
        }
        assert_eq!(stats.decode_rows, 1);
        let counts = stats.decode;
        assert_eq!(
            counts.hits + counts.prefetch_hits + counts.misses,
            stats.experts_per_row as u64
        );
        // Even the rejected row used the target GPU and selected experts.
        let summary = |s: &EremiteStats| {
            let c = s.decode;
            (
                s.decode_rows,
                c.row_own + c.row_ahead + c.row_late + c.row_ssd + c.row_sub,
                s.decode_gpu_seconds > 0.0,
            )
        };
        let per_row = stats.experts_per_row as u64;
        let computed = stats.decode_rows + pair.len() as u64;
        assert_eq!(
            (summary(&stats), summary(&after)),
            ((1, per_row, true), (computed, computed * per_row, true))
        );
        assert!(after.decode_gpu_seconds > stats.decode_gpu_seconds);
    }
}

/// Verifies byte-identical greedy CLI output at both expert memory limits.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_greedy_matches_across_expert_cache_budgets() {
    let Some(checkpoint) = require_env(MODEL_ENV) else {
        return;
    };
    let _guard = one_model();
    let bin = cli_binary();
    assert!(
        bin.is_file(),
        "build the eremite CLI first (missing {})",
        bin.display()
    );

    let run_cli = |mem_arg: u32| {
        let out = Command::new(&bin)
            .args([
                "-m",
                &checkpoint,
                "--memory",
                &mem_arg.to_string(),
                "--reserve",
                "2",
                "--draft",
                "0",
                "-n",
                "24",
                "-t",
                "0",
                "--think",
                "0",
                "-p",
                STREAMING_CLI_PROMPT,
            ])
            .output()
            .expect("spawn eremite CLI");
        assert!(
            out.status.success(),
            "eremite --memory {mem_arg} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };

    let full = run_cli(FULL_CAPACITY_GIB);
    let streaming = run_cli(STREAMING_GIB);
    assert!(!full.is_empty(), "large-budget run emitted empty stdout");
    assert_eq!(
        full, streaming,
        "SSD-streaming greedy output differs from the higher memory budget"
    );
}
