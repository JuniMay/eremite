//! Command-line runner for local checkpoint text generation, tokenization,
//! kernel timing, prefill/batch parity checks, and perplexity scoring.

use core::ffi::{CStr, c_char, c_double, c_int, c_void};
use core::ptr;
use std::ffi::CString;
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;

use eremite_core::base::{die_msg, monotonic_seconds, read_file, shutdown_requested};
use eremite_core::bytes::MAX_DRAFT_CEILING;
use eremite_core::engine::draft_choice::{DRAFT_CHOICE_MAX, DraftChoice};
use eremite_core::engine::expert_store::{
    EXPERT_STORE_RESERVE_GIB_DEFAULT, EXPERT_STORE_RESERVE_GIB_MAX, EXPERT_STORE_RESERVE_GIB_MIN,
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
use eremite_core::memory::{memory_new, memory_read_system, memory_set_eviction_callback};
use eremite_core::model::abi::{
    DeepSeekOptions, Inkling2Options, Model, ModelCounters, ModelOps, ModelSnapshot, ModelState,
    Options, Qwen4Options,
};
use eremite_core::model::deepseek::deepseek_ops;
use eremite_core::model::inkling2::inkling2_ops;
use eremite_core::model::qwen4::qwen4_ops;
use eremite_core::model::{model_find_family, model_open, prefill_window};
use eremite_core::platform::system_memory::{
    system_memory_compressed, system_memory_footprint, system_memory_gpu_driver,
    system_memory_read_counters,
};
use eremite_core::platform::threads::{ThreadsPriority, threads_set_priority};

/// Default number of tokens generated when `-n` is omitted.
const DEFAULT_GENERATE_TOKENS: c_int = 128;
/// Default context capacity in tokens when `--ctx` is omitted.
const DEFAULT_CONTEXT_TOKENS: c_int = 16_384;
/// Context capacity used when running `--bench`.
const BENCH_CONTEXT_TOKENS: c_int = 2_048;
/// Maximum accepted context window length in tokens.
const MAX_CONTEXT_TOKENS: c_int = 1 << 20;
/// Maximum configurable model memory ceiling in GiB for `--memory`.
const MAX_MEMORY_GIB: f64 = 1024.0;
/// Maximum accepted thinking effort percentage for `--think`.
const MAX_THINK_EFFORT: libc::c_long = 100;
/// Maximum prompt media inputs accepted on one command line.
const MAX_MEDIA_INPUTS: usize = 16;
/// Maximum speculative verification draft proposals.
const VERIFY_DRAFTS: usize = MAX_DRAFT_CEILING as usize;
/// DeepSeek sliding attention window size in tokens (minimum `--ced` replay).
const DEEPSEEK_WINDOW: c_int = 128;
/// Byte width of one FP32 logit value.
const F32_BYTES: usize = 4;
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
/// Exit code used for invalid command-line syntax or missing required flags.
const EXIT_USAGE: i32 = 2;
/// Bytes per gibibyte (`1024^3`) for memory report output.
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Bytes per mebibyte (`1024^2`) for memory report output.
const MIB: f64 = 1024.0 * 1024.0;
/// Bytes per decimal gigabyte (`10^9`) for SSD read report output.
const GB_DECIMAL: f64 = 1e9;
/// Decibel scale multiplier (`10 * log10(signal / noise)`) for `--check-prefill`.
const DB_SCALE: f64 = 10.0;
/// Full-distribution nucleus sampling cutoff (`1.0`).
const DEFAULT_TOP_P: f64 = 1.0;

/// Full CLI usage text written to `stderr` before exiting with code `2`.
const USAGE_TEXT: &str = "\
usage: eremite -m MODEL [-p PROMPT | -f FILE | --tokens IDS] [options]
  -m MODEL      a supported model checkpoint directory
  -n N          tokens to generate (default 128)
  -t T, --temperature T  sampling temperature, 0 = greedy (default 0)
  --top-p P     nucleus probability in [0, 1] (default 1, full distribution)
  --seed N      nonnegative integer sampling seed
  --raw         use the prompt as is, without the chat template
  --rendered    use a server-rendered chat prompt; preserve literal image-marker text
  --think N     thinking effort 1-100; 0 disables it (default off)
  --image FILE  an image (any format macOS reads) before the prompt's text, up to 16; with --raw
                each takes a <\u{ff5c}deepseek_image\u{ff5c}> of the prompt instead (models with a vision encoder)
  --features-fd FD  write encoded BF16 feature rows to FD and exit
  --ctx N       context capacity in tokens, at most 1048576 (default 16384)
  --no-prefill-prune  disable dependency-pruned prefills for benchmarking (pruning is on by
                default whenever CED and substitution are off)
  --unpacked-state-rows  store state compressed rows and index keys unpacked in BF16 for
                benchmarking (lossless FP4 + scales packing is on by default, ~28% of BF16)
  --fp8-kv      Inkling-2-Mini and Qwen4-35B-A3B: approximate state storing KV caches in FP8
                E4M3 with per-head scales instead of BF16, about half the KV bytes (default off)
  --ced off|N   approximate prefill: replay N decoder tokens, 128-1048576 (default off);
                keeps the verification rewind margin; decoding uses all layers
  --memory GB   upper limit of model memory, state memory included (default: none; the free
                memory decides)
  --reserve GB  memory kept available to other programs, 2-1024 (default 10)
  --gpu-timeout S  seconds a wait for the GPU may last before the program ends (default 60)
  --freed-memory-delay S  seconds that freed memory takes to show in the system's memory counts
                (default 1.5)
  --available-memory-reading-interval S  seconds between two readings of the system's available
                memory (default 1)
  --available-memory-reading-max-age S  seconds after which a reading is taken again, even right
                after memory was freed (default 5)
  --keep-recently-used-weights S  seconds that used weights count as recently used: a growing
                expert cache does not evict them (default 30)
  --free-pages-only-after-swapout S  seconds after macOS swaps memory out during which an expert
                cache grows only into free memory (default 300)
  --expert-cache-growth-margin GB  room that must stay free above the reserve for an expert cache
                to grow (default 4)
  --gpu-memory-limit-margin GB  headroom for new and recently removed GPU mappings
                (default: one eighth of the recommended working set)
  --tokens IDS  comma-separated token ids, or @FILE (commas, spaces or newlines between them); run
                without generation
  --dump-fd FD  write every layer's streams and the logits to FD
  --routes-fd FD  write every decoded token's selected experts, predictions and router logits to FD
                (per layer, int32: 6 selected, the top 16 predicted for each of the next two layers,
                the top 16 of this layer predicted from the residual before attention; 384 float32)
  --tokenize    print the prompt's token ids and exit
  --bench       time the kernels on the model's matrices
  --check-prefill  compare the prompt's batched prefill with token-by-token decoding
  --check-batch  compare a token decoded alone with the same token decoded beside another sequence
                (and, with --draft, in a verify pass): the logits must be equal
  --draft N     at most N draft-head proposals per pass (0 to the model's limit); each pass
                runs the count that has given the most tokens per second
  --lookup off|N  verify up to N (1-15) context-copy drafts; --draft supplies fallback (default off)
  --substitute D  for tests only (the server does not offer it); approximate: when decoding, replace
                selected experts that are not in memory by the resident experts with the highest selection
                keys at most D below theirs, the lowest-ranked first, never the two with the highest scores
  --experts GGUF  read the routed experts from a GGUF file, or a set of shards given by one
                (llama.cpp's layout, e.g. unsloth's UD-IQ2_XXS); approximate: smaller codes
  --perplexity  decode the text token by token; print the perplexity of each next token
  --prefill N   with --perplexity: prefill the text's first N tokens in one pass, then score the rest
  --logits-fd FD  with --perplexity: write the logits (the vocabulary's float32) each token is
                scored on to FD
";

unsafe extern "C" {
    /// macOS C standard error stream pointer (`stderr`).
    static mut __stderrp: *mut libc::FILE;
    /// Fills `buf[..nbytes]` with cryptographically secure random bytes on macOS.
    fn arc4random_buf(buf: *mut c_void, nbytes: usize);
}

/// Prints command-line usage to `stderr` and exits with code `2`.
fn usage() -> ! {
    let _ = io::stderr().write_all(USAGE_TEXT.as_bytes());
    std::process::exit(EXIT_USAGE);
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

/// Parses a base-10 integer following C `atoi` semantics.
fn parse_c_int(value: &CStr) -> c_int {
    // SAFETY: `value` is a valid NUL-terminated C string.
    unsafe { libc::strtol(value.as_ptr(), ptr::null_mut(), 10) as c_int }
}

/// Parses a finite non-negative floating-point option in `[0, upper]`, or exits via `die`.
fn parse_number_option(name: &str, value: &CStr, upper: f64) -> f64 {
    let mut end: *mut c_char = ptr::null_mut();
    // SAFETY: `value` is NUL-terminated; `__error` points to thread-local `errno`.
    let (n, err, empty, trailing) = unsafe {
        let err_ptr = libc::__error();
        *err_ptr = 0;
        let parsed = libc::strtod(value.as_ptr(), &raw mut end);
        let errno_val = *err_ptr;
        (
            parsed,
            errno_val,
            end == value.as_ptr().cast_mut(),
            *end != 0,
        )
    };
    if empty || trailing || err != 0 || !n.is_finite() || n < 0.0 || n > upper {
        if upper.is_finite() {
            die_msg(&format!("{name} must be finite and in [0, {upper}]"));
        }
        die_msg(&format!("{name} must be finite and in [0, infinity)"));
    }
    n
}

/// Parses a base-10 `c_long` strictly with `strtol`, returning `None` on syntax or range error.
fn parse_strict_long(value: &CStr) -> Option<libc::c_long> {
    let mut end: *mut c_char = ptr::null_mut();
    // SAFETY: `value` is NUL-terminated; `__error` points to thread-local `errno`.
    unsafe {
        let err_ptr = libc::__error();
        *err_ptr = 0;
        let parsed = libc::strtol(value.as_ptr(), &raw mut end, 10);
        if end == value.as_ptr().cast_mut() || *end != 0 || *err_ptr != 0 {
            None
        } else {
            Some(parsed)
        }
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

/// Returns whether `byte` separates token IDs in `--tokens`.
const fn is_token_sep(byte: u8) -> bool {
    matches!(byte, b',' | b' ' | b'\t' | b'\r' | b'\n')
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

/// Parses command-line arguments in `raw_args` and executes the requested CLI action.
fn run_cli(raw_args: &[CString]) -> i32 {
    threads_set_priority(ThreadsPriority::Interactive);

    let mut dir: Option<CString> = None;
    let mut prompt: Option<CString> = None;
    let mut ids: Option<CString> = None;
    let mut ntokens: c_int = DEFAULT_GENERATE_TOKENS;
    let mut raw: c_int = 0;
    let mut think: c_int = 0;
    let mut tokenize = false;
    let mut bench = false;
    let mut check = false;
    let mut check_batch = false;
    let mut perplexity = false;
    let mut prefill: c_int = 1;
    let mut logits_fd: c_int = -1;
    let mut temp: f64 = 0.0;
    let mut top_p: f64 = DEFAULT_TOP_P;
    let mut seed: u64 = 0;
    let mut seed_set = false;
    let mut gpu_timeout_seconds: f64 = 0.0;
    let mut memory_settings = MemorySettings {
        reserve_gib: f64::from(EXPERT_STORE_RESERVE_GIB_DEFAULT),
        ..MemorySettings::default()
    };
    let mut ctx: c_int = DEFAULT_CONTEXT_TOKENS;
    let mut dump_fd: c_int = -1;
    let mut routes_fd: c_int = -1;
    let mut draft: c_int = 0;
    let mut lookup_count: c_int = 0;
    let mut ds_ced: c_int = 0;
    let mut ds_substitute: f32 = 0.0;
    let mut ds_experts: Option<CString> = None;
    let mut ds_unpacked = false;
    let mut ds_no_prune = false;
    let mut ds_flags = false;
    let mut fp8_kv: c_int = 0;
    let mut vision_fd: c_int = -1;
    let mut media_paths: Vec<CString> = Vec::new();

    let mut arg_idx = 1usize;
    while arg_idx < raw_args.len() {
        let a = raw_args[arg_idx].as_bytes();
        match a {
            b"--raw" => {
                raw = 1;
                arg_idx += 1;
                continue;
            }
            b"--rendered" => {
                raw = 2;
                arg_idx += 1;
                continue;
            }
            b"--tokenize" => {
                tokenize = true;
                if raw == 0 {
                    raw = 1;
                }
                arg_idx += 1;
                continue;
            }
            b"--bench" => {
                bench = true;
                arg_idx += 1;
                continue;
            }
            b"--check-prefill" => {
                check = true;
                arg_idx += 1;
                continue;
            }
            b"--check-batch" => {
                check_batch = true;
                arg_idx += 1;
                continue;
            }
            b"--perplexity" => {
                perplexity = true;
                if raw == 0 {
                    raw = 1;
                }
                arg_idx += 1;
                continue;
            }
            b"--prefill-prune" => {
                ds_no_prune = false;
                ds_flags = true;
                arg_idx += 1;
                continue;
            }
            b"--no-prefill-prune" => {
                ds_no_prune = true;
                ds_flags = true;
                arg_idx += 1;
                continue;
            }
            b"--packed-state-rows" => {
                ds_unpacked = false;
                ds_flags = true;
                arg_idx += 1;
                continue;
            }
            b"--unpacked-state-rows" => {
                ds_unpacked = true;
                ds_flags = true;
                arg_idx += 1;
                continue;
            }
            b"--fp8-kv" => {
                fp8_kv = 1;
                arg_idx += 1;
                continue;
            }
            _ => {}
        }

        if arg_idx + 1 >= raw_args.len() {
            usage();
        }
        let v = &raw_args[arg_idx + 1];
        arg_idx += 2;

        match a {
            b"-m" => dir = Some(v.clone()),
            b"-p" => prompt = Some(v.clone()),
            b"-f" => prompt = Some(read_cstring_file(v)),
            b"-n" => ntokens = parse_c_int(v),
            b"-t" | b"--temperature" => temp = parse_number_option("temperature", v, f64::INFINITY),
            b"--top-p" => top_p = parse_number_option("top-p", v, DEFAULT_TOP_P),
            b"--seed" => {
                let bytes = v.as_bytes();
                let parsed = if bytes.first().is_some_and(u8::is_ascii_digit) {
                    core::str::from_utf8(bytes)
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok())
                } else {
                    None
                };
                match parsed {
                    Some(n) => {
                        seed = n;
                        seed_set = true;
                    }
                    None => die_msg("--seed needs a nonnegative integer"),
                }
            }
            b"--think" => match parse_strict_long(v) {
                Some(n) if (0..=MAX_THINK_EFFORT).contains(&n) => think = n as c_int,
                _ => die_msg("--think takes 0 (off) or 1 to 100"),
            },
            b"--ced" => {
                if v.as_bytes() == b"off" {
                    ds_ced = 0;
                } else {
                    match parse_strict_long(v) {
                        Some(n)
                            if (libc::c_long::from(DEEPSEEK_WINDOW)
                                ..=libc::c_long::from(MAX_CONTEXT_TOKENS))
                                .contains(&n) =>
                        {
                            ds_ced = n as c_int;
                        }
                        _ => die_msg("--ced takes off or 128 to 1048576 replay tokens"),
                    }
                }
            }
            b"--ctx" => ctx = parse_c_int(v),
            b"--memory" => {
                memory_settings.model_gib = parse_number_option("memory", v, MAX_MEMORY_GIB)
            }
            b"--gpu-timeout" => {
                gpu_timeout_seconds = parse_number_option("gpu-timeout", v, f64::INFINITY);
            }
            b"--freed-memory-delay" => {
                memory_settings.times.freed_memory_delay =
                    parse_number_option("freed-memory-delay", v, f64::INFINITY);
            }
            b"--available-memory-reading-interval" => {
                memory_settings.times.available_memory_reading_interval =
                    parse_number_option("available-memory-reading-interval", v, f64::INFINITY);
            }
            b"--available-memory-reading-max-age" => {
                memory_settings.times.available_memory_reading_max_age =
                    parse_number_option("available-memory-reading-max-age", v, f64::INFINITY);
            }
            b"--keep-recently-used-weights" => {
                memory_settings.times.keep_recently_used_weights =
                    parse_number_option("keep-recently-used-weights", v, f64::INFINITY);
            }
            b"--free-pages-only-after-swapout" => {
                memory_settings.free_pages_only_after_swapout =
                    parse_number_option("free-pages-only-after-swapout", v, f64::INFINITY);
            }
            b"--expert-cache-growth-margin" => {
                memory_settings.expert_cache_growth_margin_gib =
                    parse_number_option("expert-cache-growth-margin", v, f64::INFINITY);
            }
            b"--gpu-memory-limit-margin" => {
                memory_settings.gpu_memory_limit_margin_gib =
                    parse_number_option("gpu-memory-limit-margin", v, f64::INFINITY);
            }
            b"--reserve" => {
                let mut end: *mut c_char = ptr::null_mut();
                // SAFETY: `v` is NUL-terminated.
                let (gib, empty, trailing) = unsafe {
                    let g = libc::strtod(v.as_ptr(), &raw mut end);
                    (g, end == v.as_ptr().cast_mut(), *end != 0)
                };
                let min_r = f64::from(EXPERT_STORE_RESERVE_GIB_MIN);
                let max_r = f64::from(EXPERT_STORE_RESERVE_GIB_MAX);
                if empty || trailing || !(min_r..=max_r).contains(&gib) {
                    die_msg(&format!(
                        "--reserve takes {EXPERT_STORE_RESERVE_GIB_MIN} to \
                         {EXPERT_STORE_RESERVE_GIB_MAX} GiB"
                    ));
                }
                memory_settings.reserve_gib = gib;
            }
            b"--tokens" => ids = Some(v.clone()),
            b"--dump-fd" => dump_fd = parse_c_int(v),
            b"--routes-fd" => routes_fd = parse_c_int(v),
            b"--draft" => draft = parse_c_int(v),
            b"--lookup" => {
                if v.as_bytes() == b"off" {
                    lookup_count = 0;
                } else {
                    match parse_strict_long(v) {
                        Some(val) if (0..=(VERIFY_DRAFTS as libc::c_long)).contains(&val) => {
                            lookup_count = val as c_int;
                        }
                        _ => die_msg(&format!(
                            "--lookup takes off or 1 to {VERIFY_DRAFTS} drafts"
                        )),
                    }
                }
            }
            b"--substitute" => {
                // SAFETY: `v` is NUL-terminated (`strtod(v, NULL)` matches `atof(v)`).
                ds_substitute = unsafe { libc::strtod(v.as_ptr(), ptr::null_mut()) as f32 };
            }
            b"--experts" => ds_experts = Some(v.clone()),
            b"--prefill" => prefill = parse_c_int(v),
            b"--logits-fd" => logits_fd = parse_c_int(v),
            b"--image" => {
                if media_paths.len() == MAX_MEDIA_INPUTS {
                    die_msg("at most 16 media inputs");
                }
                media_paths.push(v.clone());
            }
            b"--features-fd" => vision_fd = parse_c_int(v),
            _ => usage(),
        }
    }

    if vision_fd >= 0 && prompt.is_none() {
        prompt = Some(CString::default());
    }
    let Some(dir) = dir else {
        usage();
    };
    if prompt.is_none() && ids.is_none() && !bench {
        usage();
    }
    let nmedia = media_paths.len();
    if nmedia > 0 && (ids.is_some() || bench || check || check_batch || perplexity || dump_fd >= 0)
    {
        die_msg("media inputs need generation or --features-fd");
    }
    if !(1..=MAX_CONTEXT_TOKENS).contains(&ctx) {
        die_msg(&format!(
            "--ctx takes 1 to {MAX_CONTEXT_TOKENS} tokens (the model's longest context)"
        ));
    }
    if !(0..=(VERIFY_DRAFTS as c_int)).contains(&draft) {
        die_msg(&format!("--draft takes 0 to {VERIFY_DRAFTS} drafts"));
    }
    if ds_ced != 0 && (dump_fd >= 0 || check) {
        die_msg("--dump-fd and --check-prefill require --ced off; they inspect every prompt row");
    }

    let dir_display = dir.to_string_lossy();

    // SAFETY: Single-threaded CLI executes model lifecycle and C-ABI family callbacks in order.
    unsafe {
        let mut options = Options {
            ctx,
            dump_fd,
            routes_fd,
            draft,
            lookup: lookup_count,
            quiet: 0,
            family: core::mem::zeroed(),
        };
        let ops = model_find_family(dir.as_ptr());
        let ops_ref = &*ops;
        let inkling2_ptr: *const ModelOps = &raw const inkling2_ops;
        let qwen4_ptr: *const ModelOps = &raw const qwen4_ops;
        let deepseek_ptr: *const ModelOps = &raw const deepseek_ops;

        if fp8_kv != 0 && ops != inkling2_ptr && ops != qwen4_ptr {
            die_msg("--fp8-kv applies to Inkling-2-Mini and Qwen4-35B-A3B models only");
        }
        if ops == inkling2_ptr {
            if ds_experts.is_some() || ds_ced != 0 || ds_substitute != 0.0 || ds_flags {
                die_msg("DeepSeek options do not apply to Inkling-2-Mini");
            }
            options.family.inkling2 = Inkling2Options { fp8_kv };
        } else if ops == qwen4_ptr {
            if ds_experts.is_some() || ds_ced != 0 || ds_substitute != 0.0 || ds_flags {
                die_msg("DeepSeek options do not apply to Qwen4-35B-A3B");
            }
            options.family.qwen4 = Qwen4Options { fp8_kv };
        } else if ops == deepseek_ptr {
            options.family.deepseek = DeepSeekOptions {
                substitute: ds_substitute,
                experts: ds_experts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                ced: ds_ced,
                prefill_prune: c_int::from(ds_ced == 0 && !ds_no_prune),
                packed_state_rows: c_int::from(!ds_unpacked),
            };
        }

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
        if options.draft > ops_ref.max_drafts {
            die_msg(&format!(
                "this model accepts at most {} proposals",
                ops_ref.max_drafts
            ));
        }
        if nmedia > 0 && ops_ref.encode_media.is_none() {
            die_msg("this model does not encode images");
        }
        if bench {
            let Some(run_bench) = ops_ref.run_bench else {
                die_msg("--bench: this model has no kernel timings");
            };
            options.ctx = BENCH_CONTEXT_TOKENS;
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
        let mut n: c_int = 0;

        if let Some(ref id_spec) = ids {
            let list_owned = if id_spec.as_bytes().first() == Some(&b'@') {
                let path = bytes_to_cstring(&id_spec.as_bytes()[1..]);
                read_cstring_file(&path)
            } else {
                id_spec.clone()
            };
            let bytes = list_owned.as_bytes();
            let base = list_owned.as_ptr();
            let mut offset = 0usize;
            while offset < bytes.len() && is_token_sep(bytes[offset]) {
                offset += 1;
            }
            while offset < bytes.len() && n < options.ctx {
                let mut end: *mut c_char = ptr::null_mut();
                let start_ptr = base.add(offset);
                let tok = libc::strtol(start_ptr, &raw mut end, 10) as c_int;
                if end == start_ptr.cast_mut() {
                    let snippet_len = (bytes.len() - offset).min(TOKEN_ERR_SNIPPET_BYTES);
                    let snippet = String::from_utf8_lossy(&bytes[offset..offset + snippet_len]);
                    die_msg(&format!("--tokens: not a token id at \"{snippet}\""));
                }
                tokens[n as usize] = tok;
                n += 1;
                offset = end.cast_const().offset_from(base) as usize;
                while offset < bytes.len() && is_token_sep(bytes[offset]) {
                    offset += 1;
                }
            }
        } else {
            let prompt_c = prompt.as_ref().expect("validated prompt presence");
            let prompt_bytes = prompt_c.as_bytes();
            let buf_len = prompt_bytes.len() + CHAT_BUFFER_PAD + CHAT_BUFFER_PER_MEDIA * nmedia;
            let mut text_buf = vec![0u8; buf_len];
            if raw != 0 {
                text_buf[..prompt_bytes.len()].copy_from_slice(prompt_bytes);
                text_buf[prompt_bytes.len()] = 0;
            } else if let Some(render_fn) = ops_ref.render_chat_turn {
                render_fn(
                    text_buf.as_mut_ptr().cast::<c_char>(),
                    buf_len,
                    prompt_c.as_ptr(),
                    nmedia as c_int,
                    think,
                );
            } else {
                die_msg(
                    "-p and -f: this model's chat template is not in the CLI; use --raw or --tokens",
                );
            }
            let text_ptr = text_buf.as_ptr().cast::<c_char>();
            n = if raw == 1 {
                tokenizer_encode_with_added(tk, text_ptr, tokens.as_mut_ptr(), options.ctx)
            } else {
                tokenizer_encode_prompt(tk, text_ptr, tokens.as_mut_ptr(), options.ctx)
            };
        }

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

        if tokenize {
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
            if vision_fd >= 0 {
                let data = ims[i]
                    .encoded_features()
                    .unwrap_or_else(|| die_msg("encoder returned no feature rows"));
                write_features(vision_fd, data)
                    .unwrap_or_else(|e| die_msg(&format!("vision: write failed: {e}")));
            }
        }
        if vision_fd >= 0 {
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

        if check {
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

        if check_batch {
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
                let mut rows = [0 as c_int; VERIFY_DRAFTS + 1];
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

        if ids.is_some() && !perplexity {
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

        if perplexity {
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
                if logits_fd >= 0
                    && libc::write(logits_fd, lg.cast::<c_void>(), vocab_u * F32_BYTES) < 0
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
            temperature: temp,
            top_p,
            seed: [0; 3],
            top_k: 0,
            ..Sampler::default()
        };
        if seed_set {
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
        while generated < ntokens
            && pos < options.ctx
            && is_stop(cur_tok) == 0
            && shutdown_requested() == 0
        {
            let mut rows = [0 as c_int; VERIFY_DRAFTS + 1];
            rows[0] = cur_tok;
            let mut a: c_int = 0;
            let pass_start = monotonic_seconds();
            let mut drafted = false;
            let mut proposal_probabilities: *const c_double = ptr::null();
            let room = (ntokens - generated - 1)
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

/// Entry point collecting raw OS argument bytes so `--rendered` `0xFF` markers stay intact.
fn main() {
    let args: Vec<CString> = std::env::args_os()
        .map(|arg| bytes_to_cstring(arg.as_bytes()))
        .collect();
    std::process::exit(run_cli(&args));
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Runs `run_cli` inside an isolated child test binary with `option` and `value`,
    /// returning what the child wrote to `stderr`.
    fn run_option_stderr(option: &str, value: &str) -> (Option<i32>, String) {
        let exe = std::env::current_exe().expect("current test binary");
        let output = std::process::Command::new(exe)
            .args(["--exact", "tests::cli_options_report_valid_ranges"])
            .env("EREMITE_TEST_CLI_OPTION", option)
            .env("EREMITE_TEST_CLI_VALUE", value)
            .output()
            .expect("spawn child test");
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    #[test]
    fn cli_options_report_valid_ranges() {
        if let (Ok(opt), Ok(val)) = (
            std::env::var("EREMITE_TEST_CLI_OPTION"),
            std::env::var("EREMITE_TEST_CLI_VALUE"),
        ) {
            let args = vec![
                CString::new("eremite").expect("arg"),
                CString::new("-m").expect("arg"),
                CString::new("/nonexistent").expect("arg"),
                CString::new(opt).expect("arg"),
                CString::new(val).expect("arg"),
                CString::new("-p").expect("arg"),
                CString::new("hi").expect("arg"),
            ];
            let _ = run_cli(&args);
            return;
        }

        let (code, said) = run_option_stderr("--memory", "2000");
        assert_eq!(code, Some(1));
        assert!(
            said.contains("[0, 1024]"),
            "--memory should report [0, 1024], got: {said}"
        );

        let (code, said) = run_option_stderr("--top-p", "2");
        assert_eq!(code, Some(1));
        assert!(
            said.contains("[0, 1]"),
            "--top-p should report [0, 1], got: {said}"
        );

        let (code, said) = run_option_stderr("--gpu-timeout", "-1");
        assert_eq!(code, Some(1));
        assert!(
            said.contains("[0, infinity)"),
            "--gpu-timeout should report [0, infinity), got: {said}"
        );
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
