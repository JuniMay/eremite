//! Command-line options for the local inference runner.

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::ptr;

use clap::builder::{OsStringValueParser, TypedValueParser};
use clap::{ArgGroup, Args, Parser, value_parser};
use eremite_core::engine::expert_store::{
    EXPERT_STORE_DEFAULT_SETTINGS as DEFAULTS, MemorySettings,
};
use eremite_core::limits::{
    MAX_CONTEXT_TOKENS, MAX_DRAFT_CEILING, MAX_MEDIA_INPUTS, MAX_MEMORY_GIB, MIN_RESERVE_GIB,
};
use eremite_core::memory::MemoryTimes;
use eremite_core::model::abi::{DeepSeekOptions, FamilyOptions, ModelOps, Options};
use eremite_core::model::deepseek;

/// User-facing thinking effort is a percentage, with zero disabling reasoning.
const MAX_THINK_EFFORT: i32 = 100;
/// Kernel timing needs only a small context.
const BENCH_CONTEXT: i32 = 2048;
/// Full-distribution nucleus sampling.
pub(super) const DEFAULT_TOP_P: f64 = 1.0;

/// Keep file names and rendered prompt markers as the original OS bytes.
fn bytes() -> impl TypedValueParser<Value = CString> {
    OsStringValueParser::new().map(|arg| super::bytes_to_cstring(arg.as_bytes()))
}

/// Parses a finite, nonnegative number.
fn nonnegative(text: &str) -> Result<f64, &'static str> {
    text.parse::<f64>()
        .ok()
        .filter(|n| n.is_finite() && *n >= 0.0)
        .ok_or("must be finite and in [0, infinity)")
}

/// Accepts the endpoints of a closed numeric interval.
fn bounded(low: f64, high: f64) -> impl Fn(&str) -> Result<f64, String> + Clone {
    move |text| {
        text.parse::<f64>()
            .ok()
            .filter(|n| (low..=high).contains(n))
            .ok_or_else(|| format!("must be finite and in [{low}, {high}]"))
    }
}

/// Parses an explicit bounded replay depth or disables replay.
fn ced(text: &str) -> Result<i32, String> {
    if text == "off" {
        return Ok(0);
    }
    text.parse::<i32>()
        .ok()
        .filter(|n| deepseek::CED_TOKENS.contains(n))
        .ok_or_else(deepseek::ced_error)
}

/// Zero and "off" both disable copying tokens from the context.
fn lookup(text: &str) -> Result<i32, String> {
    if text == "off" {
        return Ok(0);
    }
    text.parse::<i32>()
        .ok()
        .filter(|n| (0..=i32::from(MAX_DRAFT_CEILING)).contains(n))
        .ok_or_else(|| format!("lookup takes off or 1 to {MAX_DRAFT_CEILING} drafts"))
}

/// Run a local model, inspect its tokenization, or check inference.
#[derive(Parser)]
#[command(name = "eremite", args_override_self = true)]
#[command(group = ArgGroup::new("input")
    .args(["prompt", "file", "tokens", "bench", "features_fd"])
    .multiple(true)
    .required(true))]
pub(super) struct Arguments {
    /// Supported checkpoint directory.
    #[arg(short = 'm', value_name = "MODEL", value_parser = bytes())]
    pub model: CString,
    /// Supply the prompt directly.
    #[arg(
        short = 'p', value_name = "PROMPT", value_parser = bytes(), allow_hyphen_values = true,
        overrides_with = "file"
    )]
    pub prompt: Option<CString>,
    /// Read the prompt from a file.
    #[arg(short = 'f', value_name = "FILE", value_parser = bytes())]
    pub file: Option<CString>,
    /// Use token IDs without generation. Supply a comma-separated list or @FILE.
    #[arg(long, value_name = "IDS", value_parser = bytes(), allow_hyphen_values = true)]
    pub tokens: Option<CString>,
    /// Skip the chat template.
    #[arg(long, overrides_with = "rendered")]
    pub raw: bool,
    /// Read a server-rendered prompt, preserving literal image-marker text.
    #[arg(long)]
    pub rendered: bool,
    /// Add a media input before the prompt. Repeat for multiple inputs.
    #[arg(
        long, value_name = "FILE", value_parser = bytes(),
        help = format!(
            "Add a media input before the prompt (up to {MAX_MEDIA_INPUTS}). \
             Raw prompts need one model-specific marker per input."
        )
    )]
    pub image: Vec<CString>,
    /// Token capacity of the context.
    #[arg(
        long, value_name = "N", default_value_t = 16_384,
        value_parser = value_parser!(i32).range(1..=i64::from(MAX_CONTEXT_TOKENS)),
        help = format!("Context capacity in tokens (up to {MAX_CONTEXT_TOKENS})")
    )]
    pub ctx: i32,

    /// Maximum tokens to generate.
    #[arg(
        short = 'n', value_name = "N", default_value_t = 128,
        value_parser = value_parser!(i32).range(0..)
    )]
    pub generate: i32,
    /// Sampling temperature. Zero selects greedy decoding.
    #[arg(
        short, long, value_name = "T", default_value_t = 0.0, value_parser = nonnegative,
        allow_negative_numbers = true
    )]
    pub temperature: f64,
    /// Nucleus probability in [0, 1]. One uses the full distribution.
    #[arg(
        long, value_name = "P", default_value_t = DEFAULT_TOP_P,
        value_parser = bounded(0.0, DEFAULT_TOP_P), allow_negative_numbers = true
    )]
    pub top_p: f64,
    /// Nonnegative sampling seed.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,
    /// Thinking effort. Zero disables thinking.
    #[arg(
        long, value_name = "N", default_value_t = 0,
        value_parser = value_parser!(i32).range(0..=i64::from(MAX_THINK_EFFORT)),
        help = format!("Thinking effort from 1 to {MAX_THINK_EFFORT}. Zero disables thinking")
    )]
    pub think: i32,
    /// Maximum draft-head proposals per pass, up to the model's limit.
    #[arg(
        long, value_name = "N", default_value_t = 0,
        value_parser = value_parser!(i32).range(0..=i64::from(MAX_DRAFT_CEILING))
    )]
    pub draft: i32,
    /// Propose copies from the context with the draft head as fallback.
    #[arg(
        long, value_name = "off|N", default_value = "off", value_parser = lookup,
        help = format!("Verify up to {MAX_DRAFT_CEILING} context-copy proposals. Use --draft for fallback")
    )]
    pub lookup: i32,
    /// Store approximate FP8 key/value rows on supported models.
    #[arg(long)]
    pub fp8_kv: bool,

    /// Model-specific replay and expert options.
    #[command(flatten, next_help_heading = "DeepSeek")]
    deepseek: DeepSeekArgs,
    /// Process-wide memory settings.
    #[command(flatten, next_help_heading = "Memory and GPU")]
    pub memory: MemoryArgs,

    /// Print prompt token IDs and exit.
    #[arg(long, help_heading = "Diagnostics")]
    pub tokenize: bool,
    /// Time the model's matrix kernels.
    #[arg(long, help_heading = "Diagnostics")]
    pub bench: bool,
    /// Compare prefill logits with serial decode. Split results at the model's sliding window when present.
    #[arg(long, help_heading = "Diagnostics")]
    pub check_prefill: bool,
    /// Compare single-sequence and batched logits, including verification with --draft.
    #[arg(long, help_heading = "Diagnostics")]
    pub check_batch: bool,
    /// Score the text token by token.
    #[arg(long, help_heading = "Diagnostics")]
    pub perplexity: bool,
    /// With --perplexity, prefill the first N tokens before scoring.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        help_heading = "Diagnostics"
    )]
    pub prefill: i32,
    /// Write contiguous BF16 feature rows to a file descriptor and exit.
    /// Only encoded rows are written. Prompt markers have no feature data.
    #[arg(
        long, value_name = "FD", value_parser = value_parser!(i32).range(0..),
        help_heading = "Diagnostics"
    )]
    pub features_fd: Option<i32>,
    /// Write every layer's streams and logits to a file descriptor.
    #[arg(
        long, value_name = "FD", value_parser = value_parser!(i32).range(0..),
        help_heading = "Diagnostics"
    )]
    dump_fd: Option<i32>,
    /// Write selected experts, predictions and router logits.
    #[arg(
        long, value_name = "FD", value_parser = value_parser!(i32).range(0..),
        help_heading = "Diagnostics",
        long_help = format!(
            "Write per-layer routes to a file descriptor. DeepSeek writes {} selected i32 IDs, \
             {} predicted i32 IDs for each of the next two layers and the current layer, \
             then {} f32 logits.",
            deepseek::TOPK, deepseek::PREDICT, deepseek::EXPERTS
        )
    )]
    routes_fd: Option<i32>,
    /// With --perplexity, write each scored token's FP32 logits to a file descriptor.
    #[arg(
        long, value_name = "FD", value_parser = value_parser!(i32).range(0..),
        help_heading = "Diagnostics"
    )]
    pub logits_fd: Option<i32>,
}

/// Options specific to DeepSeek checkpoints.
#[derive(Args)]
struct DeepSeekArgs {
    /// Approximate prefill by replaying a bounded decoder suffix.
    #[arg(
        long, value_name = "off|N", default_value = "off", value_parser = ced,
        help = format!(
            "Approximate prefill by replaying {} to {} decoder tokens",
            deepseek::CED_TOKENS.start(), deepseek::CED_TOKENS.end()
        )
    )]
    ced: i32,
    /// Read routed experts from a GGUF file or one shard of a set.
    #[arg(long, value_name = "GGUF", value_parser = bytes())]
    experts: Option<CString>,
    /// Test approximate substitution of nonresident experts within a score gap.
    ///
    /// Try the lowest-ranked missing experts first. Keep the two highest scores.
    /// This option is only available for local testing.
    #[arg(
        long, value_name = "D", default_value_t = 0.0,
        value_parser = bounded(0.0, f32::MAX as f64)
    )]
    substitute: f64,
    /// Enable dependency pruning when replay and substitution are off.
    #[arg(long, overrides_with = "no_prefill_prune")]
    prefill_prune: bool,
    /// Disable dependency pruning for benchmarks.
    #[arg(long)]
    no_prefill_prune: bool,
    /// Pack state rows losslessly (default).
    #[arg(long, overrides_with = "unpacked_state_rows")]
    packed_state_rows: bool,
    /// Keep compressed rows and index keys in BF16 for benchmarking.
    #[arg(long)]
    unpacked_state_rows: bool,
}

/// Process memory limits and GPU wait policy.
#[derive(Args)]
pub(super) struct MemoryArgs {
    /// Model memory budget including session state, in GiB. Zero selects automatic sizing.
    #[arg(
        long, value_name = "GiB", default_value_t = DEFAULTS.model_gib,
        value_parser = bounded(0.0, MAX_MEMORY_GIB), allow_negative_numbers = true
    )]
    memory: f64,
    /// Keep this many GiB available for other programs.
    #[arg(
        long, value_name = "GiB", default_value_t = DEFAULTS.reserve_gib,
        value_parser = bounded(MIN_RESERVE_GIB, MAX_MEMORY_GIB), allow_negative_numbers = true
    )]
    reserve: f64,
    /// GPU wait limit in seconds. Zero uses the engine default.
    #[arg(
        long, value_name = "S", default_value_t = 0.0, value_parser = nonnegative,
        allow_negative_numbers = true
    )]
    pub gpu_timeout: f64,
    /// Seconds before freed memory appears in system counters.
    #[arg(
        long, value_name = "S", default_value_t = DEFAULTS.times.freed_memory_delay,
        value_parser = nonnegative, allow_negative_numbers = true
    )]
    freed_memory_delay: f64,
    /// Seconds between readings of available memory.
    #[arg(
        long, value_name = "S",
        default_value_t = DEFAULTS.times.available_memory_reading_interval,
        value_parser = nonnegative, allow_negative_numbers = true
    )]
    available_memory_reading_interval: f64,
    /// Maximum age in seconds of an available memory reading.
    #[arg(
        long, value_name = "S",
        default_value_t = DEFAULTS.times.available_memory_reading_max_age,
        value_parser = nonnegative, allow_negative_numbers = true
    )]
    available_memory_reading_max_age: f64,
    /// Seconds during which cache growth protects recently used weights.
    #[arg(
        long, value_name = "S", default_value_t = DEFAULTS.times.keep_recently_used_weights,
        value_parser = nonnegative, allow_negative_numbers = true
    )]
    keep_recently_used_weights: f64,
    /// Seconds after a swap-out during which cache growth uses only free pages.
    #[arg(
        long, value_name = "S", default_value_t = DEFAULTS.free_pages_only_after_swapout,
        value_parser = nonnegative, allow_negative_numbers = true
    )]
    free_pages_only_after_swapout: f64,
    /// Extra free GiB required for expert cache growth.
    #[arg(
        long, value_name = "GiB", default_value_t = DEFAULTS.expert_cache_growth_margin_gib,
        value_parser = nonnegative, allow_negative_numbers = true
    )]
    expert_cache_growth_margin: f64,
    /// GPU mapping headroom in GiB. Zero selects device-dependent headroom.
    #[arg(
        long, value_name = "GiB", default_value_t = DEFAULTS.gpu_memory_limit_margin_gib,
        value_parser = nonnegative, allow_negative_numbers = true
    )]
    gpu_memory_limit_margin: f64,
}

impl MemoryArgs {
    /// Builds the settings passed to the expert cache.
    pub fn settings(&self) -> MemorySettings {
        MemorySettings {
            model_gib: self.memory,
            reserve_gib: self.reserve,
            times: MemoryTimes {
                freed_memory_delay: self.freed_memory_delay,
                available_memory_reading_interval: self.available_memory_reading_interval,
                available_memory_reading_max_age: self.available_memory_reading_max_age,
                keep_recently_used_weights: self.keep_recently_used_weights,
            },
            free_pages_only_after_swapout: self.free_pages_only_after_swapout,
            expert_cache_growth_margin_gib: self.expert_cache_growth_margin,
            gpu_memory_limit_margin_gib: self.gpu_memory_limit_margin,
        }
    }
}

impl Arguments {
    /// Validates combinations before opening a checkpoint or reading prompt data.
    pub fn validate(&self) -> Result<(), String> {
        if self.image.len() > MAX_MEDIA_INPUTS {
            return Err(format!("at most {MAX_MEDIA_INPUTS} media inputs"));
        }
        if !self.image.is_empty()
            && (self.tokens.is_some()
                || self.bench
                || self.check_prefill
                || self.check_batch
                || self.perplexity
                || self.dump_fd.is_some())
        {
            return Err("media inputs need generation or --features-fd".into());
        }
        if self.deepseek.ced != 0 && (self.dump_fd.is_some() || self.check_prefill) {
            return Err(
                "--dump-fd and --check-prefill require --ced off to inspect every prompt row"
                    .into(),
            );
        }
        Ok(())
    }

    /// Builds family-specific options. The arguments own the expert path for the entire run.
    pub fn options(&self, ops: &ModelOps) -> Result<Options, String> {
        let ds = &self.deepseek;
        let fp8_kv = i32::from(self.fp8_kv);
        if self.fp8_kv && !ops.supports_fp8_kv {
            return Err("this model does not support --fp8-kv".into());
        }
        let uses_deepseek = ds.experts.is_some()
            || ds.ced != 0
            || ds.substitute != 0.0
            || ds.prefill_prune
            || ds.no_prefill_prune
            || ds.packed_state_rows
            || ds.unpacked_state_rows;
        if uses_deepseek && !ptr::eq(ops, &deepseek::deepseek_ops) {
            return Err(
                "experts, ced, substitution, pruning and state row packing require DeepSeek".into(),
            );
        }
        if self.draft > ops.max_drafts {
            return Err(format!(
                "this model accepts at most {} proposals",
                ops.max_drafts
            ));
        }
        let family = if ptr::eq(ops, &deepseek::deepseek_ops) {
            FamilyOptions {
                deepseek: DeepSeekOptions {
                    substitute: ds.substitute as f32,
                    experts: ds.experts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    ced: ds.ced,
                    prefill_prune: i32::from(ds.ced == 0 && !ds.no_prefill_prune),
                    packed_state_rows: i32::from(!ds.unpacked_state_rows),
                },
            }
        } else {
            // SAFETY: Unused family options contain only zeroable C fields.
            unsafe { std::mem::zeroed() }
        };
        Ok(Options {
            ctx: if self.bench { BENCH_CONTEXT } else { self.ctx },
            dump_fd: self.dump_fd.unwrap_or(-1),
            routes_fd: self.routes_fd.unwrap_or(-1),
            draft: self.draft,
            lookup: self.lookup,
            quiet: 0,
            fp8_kv,
            family,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use eremite_core::model::qwen4::qwen4_ops;
    use std::ffi::OsStr;

    /// Parses a prompt with additional command-line options.
    fn parse(extra: &[&str]) -> Arguments {
        Arguments::try_parse_from(
            ["eremite", "-m", "model", "-p", "hello"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .unwrap()
    }

    /// The standalone defaults differ from server defaults for context and lookup.
    #[test]
    fn cli_defaults_and_model_limits() {
        Arguments::command().debug_assert();
        let args = parse(&[]);
        assert_eq!(args.memory.settings(), DEFAULTS);
        assert_eq!((args.generate, args.think, args.seed), (128, 0, None));
        assert_eq!((args.temperature, args.top_p), (0.0, 1.0));
        let options = args.options(&deepseek::deepseek_ops).unwrap();
        assert_eq!((options.ctx, options.draft, options.lookup), (16_384, 0, 0));
        assert_eq!((options.dump_fd, options.routes_fd), (-1, -1));
        // SAFETY: The options were constructed for DeepSeek.
        let ds = unsafe { options.family.deepseek };
        assert!(ds.experts.is_null());
        assert_eq!((ds.ced, ds.prefill_prune, ds.packed_state_rows), (0, 1, 1));
        let options = parse(&["--draft", "6"]);
        assert!(options.options(&deepseek::deepseek_ops).is_err());
        assert!(options.options(&qwen4_ops).is_ok());
        assert_eq!(
            parse(&["--bench"]).options(&qwen4_ops).unwrap().ctx,
            BENCH_CONTEXT
        );
    }

    /// Preserve raw bytes in rendered prompts and Unix paths, including repeated images.
    #[test]
    fn preserves_os_bytes_and_repeated_images() {
        let raw = OsStr::from_bytes(b"-\xff");
        let args = Arguments::try_parse_from([
            OsStr::new("eremite"),
            OsStr::new("-m"),
            OsStr::from_bytes(b"m\xfa"),
            OsStr::new("--rendered"),
            OsStr::new("-p"),
            raw,
            OsStr::new("--image"),
            OsStr::from_bytes(b"i\xfe"),
            OsStr::new("--image"),
            OsStr::new("second"),
            OsStr::new("--experts"),
            OsStr::from_bytes(b"weights-\xff.gguf"),
        ])
        .unwrap();
        assert_eq!(args.model.as_bytes(), b"m\xfa");
        assert!(args.rendered);
        assert_eq!(args.prompt.as_ref().unwrap().as_bytes(), raw.as_bytes());
        assert_eq!(args.image.len(), 2);
        assert_eq!(args.image[0].as_bytes(), b"i\xfe");
        assert_eq!(args.image[1].as_bytes(), b"second");
        let path = args.deepseek.experts.as_ref().unwrap();
        assert_eq!(path.as_bytes(), b"weights-\xff.gguf");
        let options = args.options(&deepseek::deepseek_ops).unwrap();
        // SAFETY: The arguments own the path and these are DeepSeek options.
        assert_eq!(unsafe { options.family.deepseek.experts }, path.as_ptr());
        assert!(args.options(&qwen4_ops).is_err());
        let images = ["--image", "i"].repeat(MAX_MEDIA_INPUTS);
        assert!(parse(&images).validate().is_ok());
        assert!(
            parse(&["--image", "i"].repeat(MAX_MEDIA_INPUTS + 1))
                .validate()
                .is_err()
        );
    }

    /// Opposing flags retain their last setting and explicit zero is a valid seed.
    #[test]
    fn explicit_options_and_overrides() {
        let args = parse(&[
            "--raw",
            "--rendered",
            "--seed",
            "0",
            "--lookup",
            "0",
            "-t",
            "0.5",
            "--no-prefill-prune",
            "--prefill-prune",
            "--unpacked-state-rows",
            "--packed-state-rows",
        ]);
        assert!(!args.raw && args.rendered);
        assert_eq!(
            (args.seed, args.lookup, args.temperature),
            (Some(0), 0, 0.5)
        );
        assert!(args.options(&qwen4_ops).is_err());
        // SAFETY: The options are DeepSeek's in both cases.
        let ds =
            |a: &Arguments| unsafe { a.options(&deepseek::deepseek_ops).unwrap().family.deepseek };
        assert_eq!(
            (ds(&args).prefill_prune, ds(&args).packed_state_rows),
            (1, 1)
        );
        let replay = parse(&["--ced", "128", "--unpacked-state-rows", "--lookup", "15"]);
        assert_eq!(
            (
                ds(&replay).ced,
                ds(&replay).prefill_prune,
                ds(&replay).packed_state_rows
            ),
            (128, 0, 0)
        );
        assert_eq!(replay.lookup, i32::from(MAX_DRAFT_CEILING));
        assert!(
            parse(&["--ced", "128", "--check-prefill"])
                .validate()
                .is_err()
        );
        let fp8 = parse(&["--fp8-kv"]);
        assert!(fp8.options(&deepseek::deepseek_ops).is_err());
        assert_eq!(fp8.options(&qwen4_ops).unwrap().fp8_kv, 1);
        assert_eq!(parse(&[]).options(&qwen4_ops).unwrap().fp8_kv, 0);
        let other = ModelOps {
            supports_fp8_kv: true,
            ..ModelOps::empty()
        };
        assert_eq!(fp8.options(&other).unwrap().fp8_kv, 1);
    }

    /// Bound numeric settings and reject partial parses before loading any model.
    #[test]
    fn numeric_boundaries() {
        let args = parse(&[
            "--seed",
            "18446744073709551615",
            "--ctx",
            "1048576",
            "--think",
            "100",
            "--top-p",
            "0",
            "--temperature",
            "0.75",
            "--memory",
            "1024",
            "--reserve",
            "2",
            "--ced",
            "off",
            "--lookup",
            "off",
        ]);
        assert_eq!(args.seed, Some(u64::MAX));
        assert_eq!(
            (args.ctx, args.think, args.lookup),
            (MAX_CONTEXT_TOKENS, MAX_THINK_EFFORT, 0)
        );
        assert_eq!((args.temperature, args.top_p), (0.75, 0.0));
        assert_eq!(args.memory.settings().model_gib, MAX_MEMORY_GIB);
        assert_eq!(args.memory.settings().reserve_gib, MIN_RESERVE_GIB);
        for (flag, value) in [
            ("-n", "12tokens"),
            ("--draft", "2.5"),
            ("--ctx", "0"),
            ("--ctx", "1048577"),
            ("--think", "101"),
            ("--memory", "NaN"),
            ("--temperature", "inf"),
            ("--top-p", "-0.01"),
            ("--substitute", "bad"),
            ("--features-fd", "bad"),
            ("--seed", "18446744073709551616"),
            ("--ced", "0"),
            ("--ced", "1048577"),
        ] {
            assert!(
                Arguments::try_parse_from(["eremite", "-m", "model", "-p", "hi", flag, value])
                    .is_err(),
                "{flag} {value}"
            );
        }
    }
}
