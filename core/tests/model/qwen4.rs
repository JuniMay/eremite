//! Checkpoint-backed integration tests for Qwen4-35B-A3B (`model_type = "qwen4_moe"`).
//!
//! Run one model process at a time with `EREMITE_QWEN4_MODEL` set:
//! `EREMITE_QWEN4_MODEL=DIR cargo test --release --locked -p eremite-core --features engine --test model qwen4:: -- --ignored --test-threads=1`

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use std::process::Command;

use eremite_core::engine::runtime::{
    EREMITE_ABI, EremiteConfig, EremiteDeepSeekConfig, EremiteInkling2Config, EremiteProcess,
    EremiteSnapshot, eremite_accept, eremite_decode_rows, eremite_drafts_per_pass, eremite_init,
    eremite_is_loaded, eremite_load, eremite_media_close, eremite_media_encode,
    eremite_media_expand, eremite_media_open, eremite_model_tokenizer, eremite_open,
    eremite_prefill, eremite_propose_drafts, eremite_sampler_free, eremite_sampler_new,
    eremite_snapshot_free, eremite_snapshot_restore, eremite_state_bytes, eremite_state_copy,
    eremite_state_free, eremite_state_identity, eremite_state_new, eremite_token_bytes,
    eremite_tokenize, eremite_unload, eremite_verify, eremite_vocab_size,
};
use eremite_core::engine::tokenizer::{
    MEDIA_MARK_BYTE, TokenizeMode, tokenizer_close, tokenizer_encode_bytes,
    tokenizer_encode_prompt, tokenizer_encode_with_added, tokenizer_open, tokenizer_require_added,
    tokenizer_token_bytes,
};
use eremite_core::model::qwen4::params::{
    Q4_IM_END_ID, Q4_IMAGE_PAD_ID, Q4_THINK_END_ID, Q4_VOCAB,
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
/// All-resident memory cap in GiB so all 10,240 experts and 128 PLE shards stay cached.
const RESIDENT_MEMORY_GB: f64 = 72.0;
/// Streaming memory cap in GiB forcing expert eviction and SSD-backed PLE streaming.
const STREAMING_MEMORY_GB_ARG: &str = "24";
/// Resident memory cap argument passed to the CLI binary for streaming parity checks.
const RESIDENT_MEMORY_GB_ARG: &str = "72";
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

/// Runs resident text determinism, MTP greedy parity, fork/snapshot restore, image OCR, and video pair prefill.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_checkpoint_full_suite() {
    let Some(checkpoint) = require_env(MODEL_ENV) else {
        return;
    };
    if run_isolated_if_parent("qwen4::qwen4_checkpoint_full_suite") {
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
                memory_gb: RESIDENT_MEMORY_GB,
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
            let vocab = eremite_vocab_size(m) as usize;
            checks.check(vocab == Q4_VOCAB, "vocab size matches Q4_VOCAB (248320)");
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
            checks.check(n_prompt > 8, "suite prompt tokenizes cleanly");

            // 1. Plain greedy decode trajectory.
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
            checks.check(!lg0.is_null(), "plain prefill returns logits");
            let first_logits = core::slice::from_raw_parts(lg0, vocab).to_vec();
            checks.check(
                first_logits.iter().all(|v| v.is_finite()),
                "plain prefill logits are all finite",
            );
            let mut plain_tokens = Vec::with_capacity(GEN_STEPS);
            plain_tokens.push(argmax_token(&first_logits));
            for step in 1..GEN_STEPS {
                let prev = plain_tokens[step - 1];
                let pos = n_prompt + (step as c_int) - 1;
                let lg =
                    eremite_decode_rows(m, &raw mut s_plain, &raw const prev, &raw const pos, 1);
                checks.check(!lg.is_null(), "decode step succeeds");
                plain_tokens.push(argmax_token(core::slice::from_raw_parts(lg, vocab)));
            }
            let plain_text = decode_runtime_tokens(tk, &plain_tokens);
            checks.check(
                contains_ci(&plain_text, "left") || contains_ci(&plain_text, "node"),
                &format!("plain greedy completion is coherent: {plain_text:?}"),
            );
            eremite_state_free(m, s_plain);

            // 2. Native MTP speculative loop must match plain greedy tokens identically.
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

            // 3. Mid-prompt snapshot capture + state_copy + snapshot_restore exact parity.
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
            checks.check(!snap.is_null(), "mid-prompt snapshot capture succeeds");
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
            let fork_diff = max_abs_diff(&cap_logits, core::slice::from_raw_parts(lg_fork, vocab));
            checks.check(
                fork_diff < EXACT_TOL,
                &format!("state_copy + snapshot_restore exact parity (max diff {fork_diff:.6})"),
            );
            // Check verify row 0 against plain decode step 1 on the restored state.
            let vpair = [plain_tokens[0], plain_tokens[1]];
            let vpair_lg = eremite_verify(m, s_fork, vpair.as_ptr(), 2, n_prompt);
            let mut s_ref = eremite_state_new(m);
            eremite_state_copy(m, s_ref, s_cap, cap_pos);
            eremite_snapshot_restore(m, s_ref, snap);
            let _ = eremite_prefill(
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
            let p0 = plain_tokens[0];
            let dec_lg =
                eremite_decode_rows(m, &raw mut s_ref, &raw const p0, &raw const n_prompt, 1);
            let ver_diff = max_abs_diff(
                core::slice::from_raw_parts(vpair_lg, vocab),
                core::slice::from_raw_parts(dec_lg, vocab),
            );
            checks.check(
                ver_diff < VERIFY_TOL,
                &format!("verify row 0 matches single-row decode (max diff {ver_diff:.6})"),
            );
            eremite_snapshot_free(m, snap);
            eremite_state_free(m, s_ref);
            eremite_state_free(m, s_fork);
            eremite_state_free(m, s_cap);

            // 4. Synthetic solid-red PNG image encoding and multimodal prefill.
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
            checks.check(!png.is_null(), "synthetic 256x256 red PNG encodes");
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
                checks.check(!lg_img.is_null(), "multimodal image prefill succeeds");
                let mut reply = vec![argmax_token(core::slice::from_raw_parts(lg_img, vocab))];
                for step in 1..IMAGE_GEN_STEPS {
                    let prev = reply[step - 1];
                    if prev == Q4_IM_END_ID {
                        break;
                    }
                    let pos = n_exp + (step as c_int) - 1;
                    let lg =
                        eremite_decode_rows(m, &raw mut s_img, &raw const prev, &raw const pos, 1);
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

            // 5. Two-frame Q4_VIDEO_PAIR_MAGIC packet through runtime media path.
            let frame_bytes = VIDEO_SIDE * VIDEO_SIDE * RGB_CHANNELS;
            let dark = vec![0u8; frame_bytes];
            let bright = vec![CHANNEL_MAX; frame_bytes];
            let vpkt =
                encode_video_pair_packet(VIDEO_SIDE, VIDEO_SIDE, VIDEO_HASH_SEED, &dark, &bright);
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
                let vid_slice = core::slice::from_raw_parts(lg_vid, vocab);
                checks.check(
                    !lg_vid.is_null() && vid_slice.iter().all(|v| v.is_finite()),
                    "multimodal video pair prefill returns finite logits",
                );
                eremite_state_free(m, s_vid);
                eremite_media_close(vid_med);
            }

            eremite_unload(m);
        }

        checks.finish();
    });
}

/// Verifies byte-identical greedy CLI output between all-resident (`72 GiB`) and SSD-streaming (`24 GiB`) runs.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_streaming_matches_resident_greedy() {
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

    let run_cli = |mem_arg: &str| {
        let out = Command::new(&bin)
            .args([
                "-m",
                &checkpoint,
                "--memory",
                mem_arg,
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

    let resident = run_cli(RESIDENT_MEMORY_GB_ARG);
    let streaming = run_cli(STREAMING_MEMORY_GB_ARG);
    assert!(!resident.is_empty(), "resident run emitted empty stdout");
    assert_eq!(
        resident, streaming,
        "24 GiB SSD-streaming greedy output differs from 72 GiB resident output"
    );
}

/// Verifies FP8 E4M3 KV cache memory reduction, coherent greedy decode, MTP parity,
/// and exact snapshot/fork parity against a live Qwen4-35B-A3B checkpoint.
#[test]
#[ignore = "requires local checkpoint"]
fn qwen4_checkpoint_fp8_kv_suite() {
    let Some(checkpoint) = require_env(MODEL_ENV) else {
        return;
    };
    if run_isolated_if_parent("qwen4::qwen4_checkpoint_fp8_kv_suite") {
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
                memory_gb: RESIDENT_MEMORY_GB,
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
                inkling2: EremiteInkling2Config { fp8_kv: 1 },
                ..EremiteConfig::default()
            };
            let m = eremite_open(&raw const cfg);
            checks.check(!m.is_null(), "Qwen4 FP8 KV model opens");
            if m.is_null() {
                checks.finish();
                return;
            }
            let loaded = eremite_load(m) != 0 && eremite_is_loaded(m) != 0;
            checks.check(loaded, "Qwen4 FP8 KV weights load into memory");
            if !loaded {
                checks.finish();
                return;
            }

            // 1. State identity is populated and KV growth is ~54.5% of BF16 (288 KiB vs 528 KiB per page).
            let mut id = [0u8; STATE_IDENTITY_BYTES];
            eremite_state_identity(m, id.as_mut_ptr());
            checks.check(
                id.iter().any(|&b| b != 0),
                "FP8 KV state identity is populated",
            );
            let bytes_0 = eremite_state_bytes(m, ptr::null(), 0);
            let bytes_4k = eremite_state_bytes(m, ptr::null(), SUITE_CONTEXT);
            let kv_delta = bytes_4k.saturating_sub(bytes_0);
            // 16 pages x 11 layers x 288 KiB = 51,896,320 B (vs BF16's 95,158,272 B), plus page tables.
            let bf16_4k_kv_bytes = 16 * 11 * 528 * 1024;
            checks.check(
                kv_delta > 0 && kv_delta * 100 <= bf16_4k_kv_bytes * 60,
                &format!(
                    "FP8 KV 4096-token delta ({kv_delta} B) stays under 60% of BF16 ({bf16_4k_kv_bytes} B)"
                ),
            );

            let vocab = eremite_vocab_size(m) as usize;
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
            checks.check(n_prompt > 8, "suite prompt tokenizes cleanly");

            // 2. Plain greedy decode trajectory under FP8 KV.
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
            checks.check(!lg0.is_null(), "FP8 KV prefill returns logits");
            let first_logits = core::slice::from_raw_parts(lg0, vocab).to_vec();
            checks.check(
                first_logits.iter().all(|v| v.is_finite()),
                "FP8 KV prefill logits are all finite",
            );
            let mut plain_tokens = Vec::with_capacity(GEN_STEPS);
            plain_tokens.push(argmax_token(&first_logits));
            for step in 1..GEN_STEPS {
                let prev = plain_tokens[step - 1];
                let pos = n_prompt + (step as c_int) - 1;
                let lg =
                    eremite_decode_rows(m, &raw mut s_plain, &raw const prev, &raw const pos, 1);
                checks.check(!lg.is_null(), "FP8 KV decode step succeeds");
                plain_tokens.push(argmax_token(core::slice::from_raw_parts(lg, vocab)));
            }
            let plain_text = decode_runtime_tokens(tk, &plain_tokens);
            checks.check(
                contains_ci(&plain_text, "left") || contains_ci(&plain_text, "node"),
                &format!("FP8 KV greedy completion is coherent: {plain_text:?}"),
            );
            eremite_state_free(m, s_plain);

            // 3. Native MTP speculative loop matches plain FP8 KV greedy trajectory identically.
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
                "FP8 KV native MTP speculative decoding matches plain greedy tokens identically",
            );
            checks.check(
                accepted_drafts_total > 0,
                &format!("FP8 KV native MTP accepted {accepted_drafts_total} draft tokens"),
            );
            eremite_sampler_free(greedy);
            eremite_state_free(m, s_mtp);

            // 4. Mid-prompt snapshot capture + state_copy + snapshot_restore exact parity under FP8 KV.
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
            checks.check(
                !snap.is_null(),
                "FP8 KV mid-prompt snapshot capture succeeds",
            );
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
            let fork_diff = max_abs_diff(&cap_logits, core::slice::from_raw_parts(lg_fork, vocab));
            checks.check(
                fork_diff < EXACT_TOL,
                &format!(
                    "FP8 KV state_copy + snapshot_restore exact parity (max diff {fork_diff:.6})"
                ),
            );
            let vpair = [plain_tokens[0], plain_tokens[1]];
            let vpair_lg = eremite_verify(m, s_fork, vpair.as_ptr(), 2, n_prompt);
            let mut s_ref = eremite_state_new(m);
            eremite_state_copy(m, s_ref, s_cap, cap_pos);
            eremite_snapshot_restore(m, s_ref, snap);
            let _ = eremite_prefill(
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
            let p0 = plain_tokens[0];
            let dec_lg =
                eremite_decode_rows(m, &raw mut s_ref, &raw const p0, &raw const n_prompt, 1);
            let ver_diff = max_abs_diff(
                core::slice::from_raw_parts(vpair_lg, vocab),
                core::slice::from_raw_parts(dec_lg, vocab),
            );
            checks.check(
                ver_diff < VERIFY_TOL,
                &format!("FP8 KV verify row 0 matches single-row decode (max diff {ver_diff:.6})"),
            );
            eremite_snapshot_free(m, snap);
            eremite_state_free(m, s_ref);
            eremite_state_free(m, s_fork);
            eremite_state_free(m, s_cap);

            eremite_unload(m);
        }

        checks.finish();
    });
}
