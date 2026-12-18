//! Command-line runner for local checkpoint text generation, tokenization,
//! kernel timing, prefill/batch parity checks, and perplexity scoring.

use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use core::ptr;
use std::ffi::CString;
use std::io::{self, Write};

use clap::Parser;

#[path = "eremite/args.rs"]
mod args;
use args::{Arguments, DEFAULT_TOP_P};

use eremite_core::base::{die_msg, monotonic_seconds, read_file, shutdown_requested};
use eremite_core::bytes::{GIB, MIB};
use eremite_core::engine::draft_choice::{DRAFT_CHOICE_MAX, DraftChoice};
use eremite_core::engine::expert_store::{
    ExpertStoreCounts, MemorySettings, expert_store_set_memory,
};
use eremite_core::engine::lookup::{ContextDraft, ContextLookup};
use eremite_core::engine::media::{Media, media_expand_prompt, media_span_length};
use eremite_core::engine::sampling::{
    Sampler, sample_greedy, sample_token, sample_verify_sampled_drafts, sampler_set_seed,
};
use eremite_core::engine::tokenizer::{
    tokenizer_encode_prompt, tokenizer_encode_with_added, tokenizer_open, tokenizer_require_added,
    tokenizer_token_bytes,
};
use eremite_core::gpu::{Gpu, gpu_new, gpu_return_freed_memory, gpu_set_signal_timeout, gpu_times};
use eremite_core::kernels::kernel_library_source;
use eremite_core::limits::{MAX_MEDIA_INPUTS, MAX_VERIFY_ROWS};
use eremite_core::memory::{memory_new, memory_read_system, memory_set_eviction_callback};
use eremite_core::model::abi::{
    Model, ModelCounters, ModelOps, ModelSnapshot, ModelState, Options,
};
use eremite_core::model::{model_find_family, model_open, prefill_window};
use eremite_core::platform::system_memory::{
    system_memory_compressed, system_memory_footprint, system_memory_gpu_driver,
    system_memory_read_counters,
};
use eremite_core::platform::threads::{ThreadsPriority, threads_set_priority};

/// Fixed extra padding in bytes reserved when rendering a chat prompt buffer.
const CHAT_BUFFER_PAD: usize = 512;
/// Extra bytes reserved per media placeholder when rendering a chat prompt buffer.
const CHAT_BUFFER_PER_MEDIA: usize = 128;
/// Minimum prompt token count required to compare two-batch and single-batch prefill.
const MIN_SPLIT_PREFILL_TOKENS: c_int = 4;
/// Minimum prompt token count required by `--check-batch`.
const MIN_CHECK_BATCH_TOKENS: c_int = 5;
/// Length offset between the two sequences compared by `--check-batch`.
const CHECK_BATCH_LEN_DELTA: c_int = 3;
/// Maximum snippet length in bytes shown in `--tokens` parse errors.
const TOKEN_ERR_SNIPPET_BYTES: usize = 20;
/// Bytes per decimal gigabyte (`10^9`) for SSD read report output.
const GB_DECIMAL: f64 = 1e9;
/// Decibel scale multiplier (`10 * log10(signal / noise)`) for `--check-prefill`.
const DB_SCALE: f64 = 10.0;

unsafe extern "C" {
    /// macOS C standard error stream pointer (`stderr`).
    static mut __stderrp: *mut libc::FILE;
    /// Fills `buf[..nbytes]` with cryptographically secure random bytes on macOS.
    fn arc4random_buf(buf: *mut c_void, nbytes: usize);
}

/// Converts raw argument bytes into a `CString`, stopping at any embedded NUL.
fn bytes_to_cstring(bytes: &[u8]) -> CString {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    CString::new(&bytes[..end]).expect("slice contains no NUL bytes")
}

/// Reads a file via `read_file` and returns bytes up to its first NUL terminator.
fn read_cstring_file(path: &CStr) -> CString {
    // SAFETY: `read_file` returns a NUL-terminated C-heap buffer or exits via `die`.
    unsafe {
        let raw = read_file(path.as_ptr(), ptr::null_mut());
        let owned = CStr::from_ptr(raw).to_owned();
        libc::free(raw.cast::<c_void>());
        owned
    }
}

/// Validates prefill logits, exiting `0` on shutdown or calling `die` on memory refusal.
fn prefilled(logits: *const f32) -> *const f32 {
    if !logits.is_null() {
        return logits;
    }
    if shutdown_requested() != 0 {
        std::process::exit(0);
    }
    die_msg("the prompt's working memory does not fit the free memory less --reserve, or --memory");
}

/// Reads current runtime counters from `model`.
unsafe fn read_model_counters(model: *const Model) -> ModelCounters {
    let mut c = ModelCounters::default();
    // SAFETY: Caller provides a loaded `Model`.
    unsafe {
        if let Some(read_fn) = (*(*model).ops).read_counters {
            read_fn(&raw mut c);
        }
    }
    c
}

/// Returns whether `model` reads routed experts through an expert cache.
unsafe fn is_cached(model: *const Model) -> bool {
    // SAFETY: Caller provides a loaded `Model`.
    unsafe { read_model_counters(model).experts_per_row > 0 }
}

/// Returns resident byte count of `model`'s expert cache, or `0` for dense models.
unsafe fn model_cache_bytes(model: *const Model) -> u64 {
    // SAFETY: Caller provides a loaded `Model`.
    unsafe { (*(*model).ops).expert_store_bytes.map_or(0, |f| f()) }
}

/// Memory eviction callback returning freed deferred Metal buffers to the OS.
unsafe extern "C" fn after_evictions(gpu: *mut c_void) {
    // SAFETY: `gpu` is the live `Gpu` registered in `open_model`.
    unsafe { gpu_return_freed_memory(gpu.cast::<Gpu>()) };
}

/// Allocates a new sequence state or exits via `die` when memory does not fit.
unsafe fn new_state(ops: *const ModelOps) -> *mut ModelState {
    // SAFETY: Caller supplies a loaded stateful `ModelOps`.
    unsafe {
        let state_fn = (*ops)
            .state_new
            .unwrap_or_else(|| die_msg("model family missing state_new callback"));
        let state = state_fn();
        if state.is_null() {
            die_msg("a state's memory does not fit the free memory less --reserve, or --memory");
        }
        state
    }
}

/// Initializes the memory controller and GPU, then opens and loads the checkpoint in `dir`.
unsafe fn open_model(
    dir: *const c_char,
    options: *const Options,
    settings: MemorySettings,
    gpu_timeout_seconds: f64,
) -> *mut Model {
    // SAFETY: Single main thread initializes memory, Metal device, and loads checkpoint.
    unsafe {
        let memory = memory_new();
        expert_store_set_memory(memory, settings);
        let mut length: usize = 0;
        let source = kernel_library_source(&raw mut length);
        let gpu = gpu_new(source, length);
        if gpu_timeout_seconds > 0.0 {
            gpu_set_signal_timeout(gpu, gpu_timeout_seconds);
        }
        memory_set_eviction_callback(memory, Some(after_evictions), gpu.cast::<c_void>());
        model_open(memory, gpu, dir, options)
    }
}

/// Invokes the model family's optional CLI report callback against C `stderr`.
unsafe fn emit_model_report(ops: *const ModelOps, stage: c_int, tokens: c_int) {
    // SAFETY: Flushes Rust `stderr` before calling `print_report` with macOS `__stderrp`.
    unsafe {
        if let Some(print_fn) = (*ops).print_report {
            let _ = io::stderr().flush();
            let err_stream = ptr::read(&raw const __stderrp);
            print_fn(err_stream, stage, tokens);
            let _ = libc::fflush(err_stream);
        }
    }
}

/// Fills the token buffer from a comma- or whitespace-separated list.
fn parse_tokens(input: &[u8], tokens: &mut [c_int]) -> Result<c_int, String> {
    let fields = input
        .split(|b| *b == b',' || b.is_ascii_whitespace())
        .filter(|field| !field.is_empty());
    let mut count = 0;
    for (target, field) in tokens.iter_mut().zip(fields) {
        *target = std::str::from_utf8(field)
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| {
                let snippet =
                    String::from_utf8_lossy(&field[..field.len().min(TOKEN_ERR_SNIPPET_BYTES)]);
                format!("--tokens: not a token id at \"{snippet}\"")
            })?;
        count += 1;
    }
    Ok(count)
}

/// Writes all feature bytes without taking ownership of the caller's descriptor.
fn write_features(fd: c_int, bytes: &[u8]) -> io::Result<()> {
    use std::os::fd::FromRawFd;
    // SAFETY: dup validates the supplied descriptor and returns a new, owned one.
    let copy = unsafe { libc::dup(fd) };
    if copy < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: The duplicate is live and has no other owner.
    unsafe { std::fs::File::from_raw_fd(copy) }.write_all(bytes)
}

/// Executes validated command-line options against a local model.
fn run_cli(args: Arguments) -> i32 {
    threads_set_priority(ThreadsPriority::Interactive);
    args.validate().unwrap_or_else(|e| die_msg(&e));
    let dir = &args.model;
    let dir_display = dir.to_string_lossy();
    let media_paths = &args.image;
    let nmedia = media_paths.len();
    let memory_settings = args.memory.settings();
    let gpu_timeout_seconds = args.memory.gpu_timeout;

    // SAFETY: The CLI owns the checkpoint and option strings for the whole run.
    // It executes model lifecycle and family callbacks on one engine thread.
    unsafe {
        let ops = model_find_family(dir.as_ptr());
        let ops_ref = &*ops;

        if ops_ref.decide.is_some() {
            die_msg(&format!(
                "{dir_display}: a decision model generates no text; eremite-server serves its decisions"
            ));
        }
        if ops_ref.generate_image.is_some() {
            die_msg(&format!(
                "{dir_display}: an image model generates no text; eremite-server serves its images"
            ));
        }
        if ops_ref.generate_video.is_some() {
            die_msg(&format!(
                "{dir_display}: a video model generates no text; eremite-server serves its videos"
            ));
        }
        let options = args.options(ops_ref).unwrap_or_else(|e| die_msg(&e));
        if nmedia > 0 && ops_ref.encode_media.is_none() {
            die_msg("this model does not encode images");
        }
        if args.bench {
            let Some(run_bench) = ops_ref.run_bench else {
                die_msg("--bench: this model has no kernel timings");
            };
            let model = open_model(
                dir.as_ptr(),
                &raw const options,
                memory_settings,
                gpu_timeout_seconds,
            );
            if shutdown_requested() != 0 {
                return 0;
            }
            if model.is_null() {
                die_msg("model weights do not fit the free memory less --reserve, or --memory");
            }
            run_bench();
            return 0;
        }

        let tk = tokenizer_open(dir.as_ptr(), ops_ref.media_token);
        let mut tokens = vec![0 as c_int; options.ctx as usize];
        let mut n = if let Some(spec) = &args.tokens {
            let file = spec
                .as_bytes()
                .strip_prefix(b"@")
                .map(|path| read_cstring_file(&bytes_to_cstring(path)));
            let input = file.as_ref().unwrap_or(spec);
            parse_tokens(input.as_bytes(), &mut tokens).unwrap_or_else(|e| die_msg(&e))
        } else {
            let prompt_file = args.file.as_deref().map(read_cstring_file);
            let prompt_c = args
                .prompt
                .as_deref()
                .or(prompt_file.as_deref())
                .unwrap_or_default();
            let raw = !args.rendered && (args.raw || args.tokenize || args.perplexity);
            let prompt_bytes = prompt_c.to_bytes();
            let buf_len = prompt_bytes.len() + CHAT_BUFFER_PAD + CHAT_BUFFER_PER_MEDIA * nmedia;
            let mut text_buf = vec![0u8; buf_len];
            if raw || args.rendered {
                text_buf[..prompt_bytes.len()].copy_from_slice(prompt_bytes);
                text_buf[prompt_bytes.len()] = 0;
            } else if let Some(render_fn) = ops_ref.render_chat_turn {
                render_fn(
                    text_buf.as_mut_ptr().cast::<c_char>(),
                    buf_len,
                    prompt_c.as_ptr(),
                    nmedia as c_int,
                    args.think,
                );
            } else {
                die_msg(
                    "-p and -f: this model's chat template is not in the CLI; use --raw or --tokens",
                );
            }
            let text_ptr = text_buf.as_ptr().cast::<c_char>();
            if raw {
                tokenizer_encode_with_added(tk, text_ptr, tokens.as_mut_ptr(), options.ctx)
            } else {
                tokenizer_encode_prompt(tk, text_ptr, tokens.as_mut_ptr(), options.ctx)
            }
        };

        let mut ims: [Media; MAX_MEDIA_INPUTS] = std::array::from_fn(|_| Media::default());

        if nmedia > 0 {
            let mut total = n;
            for (i, path) in media_paths.iter().enumerate() {
                let mut len: usize = 0;
                let mut err: *const c_char = ptr::null();
                let data = read_file(path.as_ptr(), &raw mut len);
                let ok = ops_ref.prepare_media.is_some_and(|prepare_fn| {
                    prepare_fn(
                        dir.as_ptr(),
                        &raw mut ims[i],
                        data.cast::<c_void>(),
                        len,
                        &raw mut err,
                    ) != 0
                });
                if !ok {
                    let path_text = path.to_string_lossy();
                    let reason = if ops_ref.prepare_media.is_none() {
                        "this model has no media processor".to_string()
                    } else if err.is_null() {
                        String::new()
                    } else {
                        CStr::from_ptr(err).to_string_lossy().into_owned()
                    };
                    die_msg(&format!("{path_text}: {reason}"));
                }
                libc::free(data.cast::<c_void>());
                total += media_span_length(&raw const ims[i]) - 1;
            }
            let mut expanded = vec![0 as c_int; (total + 1) as usize];
            let media_tok = tokenizer_require_added(tk, ops_ref.media_token);
            let m = media_expand_prompt(
                tokens.as_ptr(),
                n,
                ims.as_mut_ptr(),
                nmedia as c_int,
                expanded.as_mut_ptr(),
                total,
                media_tok,
            );
            if m < 0 {
                die_msg("the prompt placeholders and media inputs differ");
            }
            if m > options.ctx {
                die_msg(&format!(
                    "the prompt has {m} tokens with its media; --ctx holds {}",
                    options.ctx
                ));
            }
            tokens = expanded;
            n = m;
        }

        if args.tokenize {
            let mut out = io::stdout().lock();
            let count = n as usize;
            for (i, &tok) in tokens[..count].iter().enumerate() {
                let sep = if i + 1 < count { ',' } else { '\n' };
                let _ = write!(out, "{tok}{sep}");
            }
            return 0;
        }

        let model = open_model(
            dir.as_ptr(),
            &raw const options,
            memory_settings,
            gpu_timeout_seconds,
        );
        if shutdown_requested() != 0 {
            return 0;
        }
        if model.is_null() {
            die_msg("model weights do not fit the free memory less --reserve, or --memory");
        }

        let vocab = ops_ref
            .vocab_size
            .unwrap_or_else(|| die_msg("model family missing vocab_size callback"))(
        );
        let vocab_u = vocab as usize;
        let st = new_state(ops);

        for (i, path) in media_paths.iter().enumerate() {
            if shutdown_requested() != 0 {
                return 0;
            }
            let t = monotonic_seconds();
            let encode_fn = ops_ref
                .encode_media
                .unwrap_or_else(|| die_msg("model family missing encode_media callback"));
            if encode_fn(&raw mut ims[i]) == 0 {
                if shutdown_requested() != 0 {
                    return 0;
                }
                die_msg("media encoding failed");
            }
            let elapsed = monotonic_seconds() - t;
            eprintln!(
                "image {}: {} x {} patches, {} tokens, encoded in {elapsed:.2} s",
                path.to_string_lossy(),
                ims[i].vh,
                ims[i].vw,
                media_span_length(&raw const ims[i]),
            );
            if let Some(vision_fd) = args.features_fd {
                let data = ims[i]
                    .encoded_features()
                    .unwrap_or_else(|| die_msg("encoder returned no feature rows"));
                write_features(vision_fd, data)
                    .unwrap_or_else(|e| die_msg(&format!("vision: write failed: {e}")));
            }
        }
        if args.features_fd.is_some() {
            return 0;
        }
        if let Some(set_media) = ops_ref.set_prefill_media {
            set_media(ims.as_ptr(), nmedia as c_int);
        }

        let prefill_fn = ops_ref
            .prefill
            .unwrap_or_else(|| die_msg("model family missing prefill callback"));
        let decode_fn = ops_ref
            .decode_rows
            .unwrap_or_else(|| die_msg("model family missing decode_rows callback"));

        if args.check_prefill {
            let mut all = vec![0.0_f32; (n as usize) * vocab_u];
            let _ = prefilled(prefill_fn(
                st,
                tokens.as_ptr(),
                n,
                0,
                0,
                -1,
                ptr::null_mut(),
                all.as_mut_ptr(),
                ptr::null(),
            ));
            if shutdown_requested() != 0 {
                return 0;
            }
            if n >= MIN_SPLIT_PREFILL_TOKENS {
                let s2 = new_state(ops);
                let n1 = (n / 2) | 1;
                let _ = prefilled(prefill_fn(
                    s2,
                    tokens.as_ptr(),
                    n1,
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                ));
                let c = prefilled(prefill_fn(
                    s2,
                    tokens.as_ptr(),
                    n,
                    n1,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                ));
                let an = all.as_ptr().add(((n - 1) as usize) * vocab_u);
                let mut diff: c_int = 0;
                for k in 0..vocab_u {
                    if *c.add(k) != *an.add(k) {
                        diff += 1;
                    }
                }
                println!(
                    "two batches ({n1} + {}) against one: {diff} of {vocab} final logits differ",
                    n - n1
                );
            }
            if shutdown_requested() != 0 {
                return 0;
            }
            let s3 = new_state(ops);
            let window = prefill_window(ops_ref);
            let mut agree = [0 as c_int; 2];
            let mut count = [0 as c_int; 2];
            let mut snr = [0.0_f64; 2];
            for i in 0..n {
                if shutdown_requested() != 0 {
                    break;
                }
                let b = decode_fn(
                    &raw const s3,
                    tokens.as_ptr().add(i as usize),
                    &raw const i,
                    1,
                );
                let ai = all.as_ptr().add((i as usize) * vocab_u);
                let mut err = 0.0_f64;
                let mut ref_sum = 0.0_f64;
                for k in 0..vocab_u {
                    let d = f64::from(*ai.add(k) - *b.add(k));
                    let bv = f64::from(*b.add(k));
                    err += d * d;
                    ref_sum += bv * bv;
                }
                let part = usize::from(window.is_some_and(|w| i >= w));
                count[part] += 1;
                if sample_greedy(ai, vocab) == sample_greedy(b, vocab) {
                    agree[part] += 1;
                }
                snr[part] += DB_SCALE * (ref_sum / err).log10();
            }
            for part in 0..2 {
                if count[part] != 0 {
                    let label = match window {
                        Some(w) if part == 0 => format!("positions < {w}"),
                        Some(w) => format!("positions >= {w}"),
                        None => "all positions".to_owned(),
                    };
                    println!(
                        "{label}: argmax equal at {} of {}, \
                         mean logit SNR {:.1} dB",
                        agree[part],
                        count[part],
                        snr[part] / f64::from(count[part])
                    );
                }
            }
            return 0;
        }

        if args.check_batch {
            if n < MIN_CHECK_BATCH_TOKENS {
                die_msg("--check-batch needs a prompt of at least 5 tokens");
            }
            let snap_take = ops_ref
                .snapshot_take
                .unwrap_or_else(|| die_msg("model family missing snapshot_take callback"));
            let snap_restore = ops_ref
                .snapshot_restore
                .unwrap_or_else(|| die_msg("model family missing snapshot_restore callback"));
            let both_st: [*mut ModelState; 2] = [st, new_state(ops)];
            let mut at: [*mut ModelSnapshot; 2] = [ptr::null_mut(); 2];
            let len: [c_int; 2] = [n, n - CHECK_BATCH_LEN_DELTA];
            let mut next = [0 as c_int; 2];
            let mut alone = vec![0.0_f32; 2 * vocab_u];
            for s in 0..2 {
                if shutdown_requested() != 0 {
                    return 0;
                }
                let lg = prefilled(prefill_fn(
                    both_st[s],
                    tokens.as_ptr(),
                    len[s],
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                ));
                next[s] = sample_greedy(lg, vocab);
                at[s] = snap_take(both_st[s], len[s], ptr::null());
                let row = decode_fn(
                    &raw const both_st[s],
                    &raw const next[s],
                    &raw const len[s],
                    1,
                );
                ptr::copy_nonoverlapping(row, alone.as_mut_ptr().add(s * vocab_u), vocab_u);
                snap_restore(both_st[s], at[s]);
            }
            if shutdown_requested() != 0 {
                return 0;
            }
            let both = decode_fn(both_st.as_ptr(), next.as_ptr(), len.as_ptr(), 2);
            let mut diff = [0 as c_int; 2];
            for s in 0..2 {
                for k in 0..vocab_u {
                    if *both.add(s * vocab_u + k) != alone[s * vocab_u + k] {
                        diff[s] += 1;
                    }
                }
            }
            println!(
                "two sequences decoded together against alone: {} and {} of {vocab} logits differ",
                diff[0], diff[1]
            );
            let k = ops_ref.drafts_per_pass.map_or(0, |f| f());
            if k != 0 {
                if shutdown_requested() != 0 {
                    return 0;
                }
                snap_restore(st, at[0]);
                let mut rows = [0 as c_int; MAX_VERIFY_ROWS];
                rows[0] = next[0];
                let mut greedy = Sampler {
                    temperature: 0.0,
                    top_p: DEFAULT_TOP_P,
                    seed: [0; 3],
                    top_k: 0,
                    ..Sampler::default()
                };
                let propose_fn = ops_ref.draft_proposer();
                let verify_fn = ops_ref
                    .verify
                    .unwrap_or_else(|| die_msg("model family missing verify callback"));
                let _ = propose_fn(st, next[0], n, rows.as_mut_ptr().add(1), k, &raw mut greedy);
                let v = verify_fn(st, rows.as_ptr(), k + 1, n);
                let mut d: c_int = 0;
                for (j, &single) in alone.iter().enumerate().take(vocab_u) {
                    if *v.add(j) != single {
                        d += 1;
                    }
                }
                println!(
                    "a verify pass of {k} drafts against the token alone: \
                     {d} of {vocab} first-row logits differ"
                );
            }
            return 0;
        }

        if args.tokens.is_some() && !args.perplexity {
            for i in 0..n {
                if shutdown_requested() != 0 {
                    break;
                }
                let _ = decode_fn(
                    &raw const st,
                    tokens.as_ptr().add(i as usize),
                    &raw const i,
                    1,
                );
            }
            return 0;
        }

        if args.perplexity {
            let prefill = args.prefill;
            if prefill < 1 || prefill >= n {
                die_msg(&format!("--prefill takes 1 to {} tokens", n - 1));
            }
            let mut lg = if prefill > 1 {
                prefilled(prefill_fn(
                    st,
                    tokens.as_ptr(),
                    prefill,
                    0,
                    0,
                    -1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                ))
            } else {
                ptr::null()
            };
            let mut nll = 0.0_f64;
            let t0 = monotonic_seconds();
            let mut top: c_int = 0;
            let mut steps: c_int = 0;
            let mut scored: c_int = 0;
            let c0 = read_model_counters(model).cache;
            for i in prefill..n {
                if shutdown_requested() != 0 {
                    break;
                }
                let p = i - 1;
                if lg.is_null() {
                    lg = decode_fn(
                        &raw const st,
                        tokens.as_ptr().add(p as usize),
                        &raw const p,
                        1,
                    );
                    steps += 1;
                }
                if let Some(logits_fd) = args.logits_fd
                    && libc::write(logits_fd, lg.cast::<c_void>(), vocab_u * size_of::<f32>()) < 0
                {
                    die_msg("logits: write failed");
                }
                let mut mx = f64::from(*lg);
                for k in 1..vocab_u {
                    let val = f64::from(*lg.add(k));
                    if val > mx {
                        mx = val;
                    }
                }
                let mut sum = 0.0_f64;
                for k in 0..vocab_u {
                    sum += (f64::from(*lg.add(k)) - mx).exp();
                }
                let target = tokens[i as usize];
                nll += mx + sum.ln() - f64::from(*lg.add(target as usize));
                if sample_greedy(lg, vocab) == target {
                    top += 1;
                }
                scored += 1;
                lg = ptr::null();
            }
            if scored != 0 {
                println!(
                    "perplexity {:.4} over {scored} tokens; the next token is the most \
                     likely at {top} of them",
                    (nll / f64::from(scored)).exp()
                );
            } else if shutdown_requested() != 0 {
                eprintln!("perplexity interrupted before scoring");
            }
            let elapsed = monotonic_seconds() - t0;
            let sub_delta = read_model_counters(model).cache.substituted - c0.substituted;
            let denom = f64::from(if steps != 0 { steps } else { 1 });
            eprintln!(
                "{:.2} tokens/s; {:.1} experts substituted per token",
                f64::from(steps) / elapsed,
                sub_delta as f64 / denom
            );
            return 0;
        }

        let mut sampler = Sampler {
            temperature: args.temperature,
            top_p: args.top_p,
            seed: [0; 3],
            top_k: 0,
            ..Sampler::default()
        };
        if let Some(seed) = args.seed {
            sampler_set_seed(&raw mut sampler, seed);
        } else {
            arc4random_buf(
                (&raw mut sampler.seed).cast::<c_void>(),
                core::mem::size_of_val(&sampler.seed),
            );
        }

        let c0 = read_model_counters(model).cache;
        let m0 = system_memory_read_counters();
        let g0 = gpu_times((*model).gpu).busy_seconds;
        let t0 = monotonic_seconds();
        let logits = prefilled(prefill_fn(
            st,
            tokens.as_ptr(),
            n,
            0,
            0,
            -1,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null(),
        ));
        emit_model_report(ops, 0, n);
        let t1 = monotonic_seconds();
        let c1 = read_model_counters(model).cache;
        let g1 = gpu_times((*model).gpu).busy_seconds;

        let drafts = ops_ref.drafts_per_pass.map_or(0, |f| f());
        let verify_rows = ops_ref.max_verify.map_or(0, |f| f());
        let is_stop = ops_ref
            .is_stop_token
            .unwrap_or_else(|| die_msg("model family missing is_stop_token callback"));
        let mut pos = n;
        let mut generated: c_int = 0;
        let mut passes: c_int = 0;
        let mut accepted: c_int = 0;
        let mut cur_tok = sample_token(logits, vocab, &raw mut sampler);

        let mut lookup = if options.lookup != 0 {
            let mut table =
                ContextLookup::with_window(options.ctx as usize, ops_ref.lookup_window())
                    .unwrap_or_else(|| die_msg("cannot initialize context lookup"));
            if !table.append(&tokens[..n as usize]) {
                die_msg("cannot initialize context lookup");
            }
            Some(table)
        } else {
            None
        };
        let mut lookup_attempts: c_int = 0;
        let mut lookup_passes: c_int = 0;
        let mut lookup_offered: c_int = 0;
        let mut lookup_kept: c_int = 0;
        let mut choice = DraftChoice::new();
        let mut chosen = [0 as c_int; DRAFT_CHOICE_MAX + 1];
        let cache_start = model_cache_bytes(model);
        let mut cache_min = cache_start;
        let mut expert_store_slot_maximum = cache_start;

        let mut stdout = io::stdout().lock();
        while generated < args.generate
            && pos < options.ctx
            && is_stop(cur_tok) == 0
            && shutdown_requested() == 0
        {
            let mut rows = [0 as c_int; MAX_VERIFY_ROWS];
            rows[0] = cur_tok;
            let mut a: c_int = 0;
            let pass_start = monotonic_seconds();
            let mut drafted = false;
            let mut proposal_probabilities: *const c_double = ptr::null();
            let room = (args.generate - generated - 1)
                .min(options.ctx - pos - 1)
                .min(verify_rows - 1);
            let proposal = if let Some(table) = &mut lookup {
                if !table.append(&[cur_tok]) {
                    die_msg("context lookup exceeds the configured context");
                }
                lookup_attempts += 1;
                table.propose_for_pass(options.lookup.min(room))
            } else {
                ContextDraft::default()
            };
            let k = if proposal.count != 0 {
                let count_u = proposal.count as usize;
                rows[1..=count_u].copy_from_slice(proposal.as_slice());
                lookup_passes += 1;
                lookup_offered += proposal.count;
                proposal.count
            } else {
                let policy = ops_ref.draft_policy(&options, &sampler);
                let mut picked =
                    c_int::from(policy.next_draft_count(&mut choice, drafts.min(room)).get());
                if picked != 0 {
                    drafted = true;
                    let propose_fn = ops_ref.draft_proposer();
                    proposal_probabilities = propose_fn(
                        st,
                        cur_tok,
                        pos,
                        rows.as_mut_ptr().add(1),
                        picked,
                        &raw mut sampler,
                    );
                    picked = policy.verification_prefix(picked, &choice);
                }
                if drafts != 0 {
                    chosen[picked as usize] += 1;
                }
                picked
            };
            let next = if k > 0 {
                let verify_fn = ops_ref
                    .verify
                    .unwrap_or_else(|| die_msg("model family missing verify callback"));
                let accept_fn = ops_ref
                    .accept
                    .unwrap_or_else(|| die_msg("model family missing accept callback"));
                let step_logits = verify_fn(st, rows.as_ptr(), k + 1, pos);
                let sampled = sample_verify_sampled_drafts(
                    step_logits,
                    vocab,
                    rows.as_ptr().add(1),
                    k,
                    proposal_probabilities,
                    ops_ref.is_stop_token,
                    &raw mut sampler,
                    &raw mut a,
                );
                accept_fn(st, rows.as_ptr(), a + 1, pos);
                passes += 1;
                accepted += a;
                sampled
            } else {
                let step_logits = decode_fn(&raw const st, &raw const cur_tok, &raw const pos, 1);
                sample_token(step_logits, vocab, &raw mut sampler)
            };
            // The cost of discarding a proposal is not a plain decode measurement.
            if drafts != 0 && proposal.count == 0 && (!drafted || k > 0) {
                choice.record_pass(k, a, monotonic_seconds() - pass_start);
            }
            if let Some(table) = &mut lookup {
                if a > 0 && !table.append(&rows[1..=a as usize]) {
                    die_msg("context lookup exceeds the configured context");
                }
                if proposal.count != 0 {
                    table.record_verification(k, a);
                    lookup_kept += a;
                }
            }
            let current_cache = model_cache_bytes(model);
            if current_cache < cache_min {
                cache_min = current_cache;
            }
            if current_cache > expert_store_slot_maximum {
                expert_store_slot_maximum = current_cache;
            }
            let mut emitted: c_int = 0;
            while emitted <= a && is_stop(rows[emitted as usize]) == 0 {
                let mut len: c_int = 0;
                let s = tokenizer_token_bytes(tk, rows[emitted as usize], &raw mut len);
                if len > 0 && !s.is_null() {
                    let bytes = core::slice::from_raw_parts(s.cast::<u8>(), len as usize);
                    let _ = stdout.write_all(bytes);
                }
                emitted += 1;
                generated += 1;
            }
            let _ = stdout.flush();
            if emitted <= a {
                break;
            }
            pos += a + 1;
            cur_tok = next;
        }

        if generated == 0 && shutdown_requested() != 0 {
            eprintln!("generation interrupted before decoding");
            return 0;
        }

        let t2 = monotonic_seconds();
        let verify_limit = drafts.max(options.lookup);
        if passes != 0 {
            eprintln!(
                "speculative: {passes} passes, {:.2} of up to {verify_limit} drafts kept per pass",
                f64::from(accepted) / f64::from(passes)
            );
        }
        if drafts != 0 {
            eprint!("draft counts chosen:");
            let limit = drafts.min(DRAFT_CHOICE_MAX as c_int);
            for k in 0..=limit {
                let tail = if k < drafts { "," } else { "\n" };
                eprint!(" {k} drafts {} times{tail}", chosen[k as usize]);
            }
        }
        if options.lookup != 0 {
            eprintln!(
                "{{\"context_lookup\":{{\"attempts\":{lookup_attempts},\"passes\":{lookup_passes},\
                 \"offered\":{lookup_offered},\"accepted\":{lookup_kept}}}}}"
            );
        }

        let final_counts = read_model_counters(model);
        let c2 = final_counts.cache;
        let g2 = gpu_times((*model).gpu).busy_seconds;
        let mut available: u64 = 0;
        let m2 = memory_read_system((*model).memory.memory, &raw mut available);
        let _ = stdout.write_all(b"\n");
        let _ = stdout.flush();

        let prefill_dt = t1 - t0;
        let decode_dt = t2 - t1;
        if is_cached(model) {
            eprintln!(
                "{{\"decode_cache\":{{\"bytes_at_start\":{cache_start},\"min_bytes\":{cache_min},\
                 \"max_bytes\":{expert_store_slot_maximum},\"slots_released\":{}}}}}",
                c2.given_back - c1.given_back
            );
            let denom1 = ((c1.hits - c0.hits)
                + (c1.misses - c0.misses)
                + (c1.prefetch_hits - c0.prefetch_hits)) as f64;
            let denom2 = ((c2.hits - c1.hits)
                + (c2.misses - c1.misses)
                + (c2.prefetch_hits - c1.prefetch_hits)) as f64;
            let hit1 = 1.0 - (c1.misses - c0.misses) as f64 / denom1.max(1.0);
            let hit2 = 1.0 - (c2.misses - c1.misses) as f64 / denom2.max(1.0);
            eprint!(
                "prefill: {n} tokens in {prefill_dt:.2} s, {:.2} tok/s, expert hits {:.1}%, \
                 {:.2} GB read in {:.2} s, GPU {:.2} s\n\
                 decode:  {generated} tokens in {decode_dt:.2} s, {:.2} tok/s, expert hits {:.1}%, \
                 {:.2} GB read in {:.2} s, GPU {:.2} s\n\
                 cache:   {} slots, {:.1} GiB, {} evictions; available memory {:.1} GiB, \
                 footprint {:.1} GiB, GPU resident memory (all processes) {:.1} GiB; \
                 {} pages swapped out and {} compressed by the system meanwhile, \
                 this process's memory compressed at most {:.0} MiB\n",
                f64::from(n) / prefill_dt,
                100.0 * hit1,
                (c1.bytes - c0.bytes) as f64 / GB_DECIMAL,
                c1.read_s - c0.read_s,
                g1 - g0,
                f64::from(generated) / decode_dt,
                100.0 * hit2,
                (c2.bytes - c1.bytes) as f64 / GB_DECIMAL,
                c2.read_s - c1.read_s,
                g2 - g1,
                final_counts.cache_slots,
                final_counts.cache_bytes as f64 / GIB,
                c2.evictions,
                available as f64 / GIB,
                system_memory_footprint() as f64 / GIB,
                system_memory_gpu_driver() as f64 / GIB,
                m2.swapouts - m0.swapouts,
                m2.compressions - m0.compressions,
                system_memory_compressed(1) as f64 / MIB,
            );
            eprintln!("{}", format_decode_reads_per_token(&c1, &c2, generated));
        } else {
            eprint!(
                "prefill: {n} tokens in {prefill_dt:.2} s, {:.2} tok/s, GPU {:.2} s\n\
                 decode:  {generated} tokens in {decode_dt:.2} s, {:.2} tok/s, GPU {:.2} s\n\
                 memory:  available {:.1} GiB, footprint {:.1} GiB, GPU resident \
                 memory (all processes) {:.1} GiB\n",
                f64::from(n) / prefill_dt,
                g1 - g0,
                f64::from(generated) / decode_dt,
                g2 - g1,
                available as f64 / GIB,
                system_memory_footprint() as f64 / GIB,
                system_memory_gpu_driver() as f64 / GIB,
            );
        }
        emit_model_report(ops, 1, generated);
    }
    0
}

/// Formats average expert cache activity per decoded token between `before` and `after`.
fn format_decode_reads_per_token(
    before: &ExpertStoreCounts,
    after: &ExpertStoreCounts,
    generated: c_int,
) -> String {
    let rate = |delta: u64| {
        if generated > 0 {
            delta as f64 / f64::from(generated)
        } else {
            0.0
        }
    };
    format!(
        "decode reads per token: {:.1} on demand, {:.1} ahead ({:.1} used, \
         {:.1} of them late), {:.1} cancelled; \
         {:.1} experts substituted, {:.1} mapped for the GPU again",
        rate(after.misses - before.misses),
        rate(after.prefetches - before.prefetches),
        rate(after.prefetch_hits - before.prefetch_hits),
        rate(after.late - before.late),
        rate(after.cancelled - before.cancelled),
        rate(after.substituted - before.substituted),
        rate(after.remaps - before.remaps),
    )
}

/// Parses OS arguments so rendered prompts can contain non-UTF-8 markers.
fn main() {
    let args = Arguments::try_parse().unwrap_or_else(|error| {
        // Preserve the CLI's status for invalid option values. Clap handles
        // syntax errors and explicit help separately.
        if error.kind() == clap::error::ErrorKind::ValueValidation {
            let _ = error.print();
            std::process::exit(1);
        }
        error.exit();
    });
    std::process::exit(run_cli(args));
}

#[cfg(test)]
mod tests {
    use super::*;
    use eremite_core::model::{deepseek::deepseek_ops, inkling2::inkling2_ops, qwen4::qwen4_ops};

    /// Token lists preserve the context bound and reject malformed numbers.
    #[test]
    fn token_lists_are_bounded_and_checked() {
        let mut out = [0; 4];
        assert_eq!(parse_tokens(b"1, 2\n3\t4,5", &mut out), Ok(4));
        assert_eq!(out, [1, 2, 3, 4]);
        for invalid in ["17x", "2147483648", "3-1"] {
            assert!(parse_tokens(invalid.as_bytes(), &mut out).is_err());
        }
    }

    /// The image grid omits prompt delimiters and separators.
    #[test]
    fn feature_export_uses_only_the_deepseek_grid() {
        let mut features = vec![0u16; 6 * eremite_core::model::deepseek::DIM as usize];
        let image = Media {
            th: 2,
            tw: 3,
            ntokens: 10,
            rows: features.as_mut_ptr(),
            feature_bytes: size_of_val(features.as_slice()),
            ..Media::default()
        };
        // SAFETY: The image borrows the initialized feature array above.
        assert_eq!(unsafe { image.encoded_features() }.unwrap().len(), 61_440);
    }

    /// A Qwen4 feature row has the encoder's width.
    #[test]
    fn feature_export_uses_the_qwen4_width() {
        let mut features = vec![0u16; 6 * eremite_core::model::qwen4::params::Q4_HIDDEN];
        let image = Media {
            th: 2,
            tw: 3,
            ntokens: 6,
            rows: features.as_mut_ptr(),
            feature_bytes: size_of_val(features.as_slice()),
            ..Media::default()
        };
        // SAFETY: The image borrows the initialized feature array above.
        assert_eq!(unsafe { image.encoded_features() }.unwrap().len(), 24_576);
    }

    /// Diagnostics only split families that use a sliding attention window.
    #[test]
    fn prefill_diagnostics_use_the_model_window() {
        assert_eq!(prefill_window(&deepseek_ops), Some(128));
        assert_eq!(prefill_window(&qwen4_ops), None);
        assert_eq!(prefill_window(&inkling2_ops), Some(1024));
    }

    #[test]
    fn format_decode_reads_per_token_reports_zero_when_no_tokens_decoded() {
        let counts = ExpertStoreCounts::default();
        let line = format_decode_reads_per_token(&counts, &counts, 0);
        assert_eq!(
            line,
            "decode reads per token: 0.0 on demand, 0.0 ahead (0.0 used, 0.0 of them late), \
             0.0 cancelled; 0.0 experts substituted, 0.0 mapped for the GPU again"
        );
        let after = ExpertStoreCounts {
            misses: 5,
            prefetches: 10,
            prefetch_hits: 4,
            late: 2,
            cancelled: 1,
            substituted: 3,
            remaps: 6,
            ..ExpertStoreCounts::default()
        };
        assert_eq!(
            format_decode_reads_per_token(&counts, &after, 0),
            "decode reads per token: 0.0 on demand, 0.0 ahead (0.0 used, 0.0 of them late), \
             0.0 cancelled; 0.0 experts substituted, 0.0 mapped for the GPU again"
        );
        assert_eq!(
            format_decode_reads_per_token(&counts, &after, 2),
            "decode reads per token: 2.5 on demand, 5.0 ahead (2.0 used, 1.0 of them late), \
             0.5 cancelled; 1.5 experts substituted, 3.0 mapped for the GPU again"
        );
    }
}
