//! LFM3 (`d1-2B`) checkpoint integration tests.
//!
//! Ports `tests/model/lfm3_load.c`, `tests/model/lfm3_vision.c`, and
//! `tests/model/lfm3_decide.c`.

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use std::fs;
use std::path::Path;

use eremite_core::engine::media::{Media, media_free};
use eremite_core::engine::tokenizer::{
    tokenizer_close, tokenizer_encode_with_added, tokenizer_open,
};
use eremite_core::gpu::gpu_new;
use eremite_core::kernels::kernel_library_source;
use eremite_core::memory::memory_new;
use eremite_core::model::abi::{Model, ModelCounters};
use eremite_core::model::lfm3::{LFM3_DIM, LFM3_LAYERS, LFM3_POSITIONS, LFM3_VOCAB, lfm3_ops};
use eremite_core::model::{model_create, model_find_family, model_load, model_open};

use crate::common::{
    Checker, bf16_to_f32, make_test_bmp, one_model, open_gpu, opt_env, require_env_any,
    run_on_engine_stack, spawn_test_subcase, to_cstring, unique_temp_dir, zeroed_options,
};

/// Environment variables checked for the LFM3 (`d1-2B`) checkpoint directory.
const LFM3_ENV_VARS: &[&str] = &["EREMITE_LFM3_MODEL", "EREMITE_D1_CHECKPOINT"];
/// Environment variable used by `model_lfm3_load` to execute its isolated refusal subprocess.
const LFM3_LOAD_CHILD_ENV: &str = "EREMITE_TEST_LFM3_LOAD_CHILD_DIR";

/// Expected byte count of d1-2B's 154 BF16 language matrices.
const MATRIX_BYTES: u64 = 3_456_827_392;
/// Expected byte count of d1-2B's 132 FP32 language vectors.
const VECTOR_BYTES: u64 = 1_551_360;
/// Total byte count across all checkpoint tensors, including the vision tower.
const CHECKPOINT_BYTES: u64 = 3_836_363_776;
/// Context capacity used by the vision checkpoint test.
const VISION_CTX: c_int = 4096;
/// Number of sampled BF16 values checked per vision test image.
const VISION_SAMPLES: usize = 128;
/// Maximum number of answer tokens checked per decision test case.
const MOST_DECISION_TOKENS: usize = 16;
/// Number of numbered parcel lines generated for the long decision prompt.
const LONG_STATE_LINES: usize = 600;
/// Token buffer capacity for encoding the long decision prompt.
const LONG_TOKENS_CAP: usize = 1 << 15;
/// Token buffer capacity for encoding the first question suffix.
const SUFFIX_TOKENS_CAP: usize = 256;
/// Expected total token count of the long decision prompt.
const LONG_EXPECTED_TOKENS: c_int = 10_867;
/// Expected state token count of the long decision prompt.
const LONG_EXPECTED_STATE_TOKENS: c_int = 10_806;

/// Reference answer token IDs used by `model_lfm3_decide`.
const TOK_YES: i32 = 11_683;
/// Capitalized `Yes` token ID.
const TOK_CAPITAL_YES: i32 = 12_447;
/// Lowercase `no` token ID.
const TOK_NO: i32 = 2_243;
/// Capitalized `No` token ID.
const TOK_CAPITAL_NO: i32 = 4_547;
/// Uppercase `NO` token ID.
const TOK_UPPER_NO: i32 = 19_598;
/// Plain `A` option code token ID.
const TOK_CODE_A: i32 = 41;
/// Space-prefixed ` A` option code token ID.
const TOK_SPACED_A: i32 = 334;
/// Plain `B` option code token ID.
const TOK_CODE_B: i32 = 42;
/// Space-prefixed ` B` option code token ID.
const TOK_SPACED_B: i32 = 378;
/// Plain `C` option code token ID.
const TOK_CODE_C: i32 = 43;
/// Space-prefixed ` C` option code token ID.
const TOK_SPACED_C: i32 = 340;
/// Digit `0` token ID.
const TOK_DIGIT_0: i32 = 24;
/// Digit `1` token ID.
const TOK_DIGIT_1: i32 = 25;
/// Digit `2` token ID.
const TOK_DIGIT_2: i32 = 26;

/// One synthetic vision reference image and its FP32 reference samples.
struct VisionImage {
    /// Image width in pixels.
    width: usize,
    /// Image height in pixels.
    height: usize,
    /// Expected merged token grid width.
    tokens_w: c_int,
    /// Expected merged token grid height.
    tokens_h: c_int,
    /// Stride in elements between consecutive sampled output values.
    stride: usize,
    /// Sampled FP32 reference output values.
    values: [f32; VISION_SAMPLES],
    /// Maximum allowed mean absolute difference against FP32 reference.
    mean_bound: f64,
    /// Maximum allowed worst absolute difference against FP32 reference.
    worst_bound: f64,
}

/// Reference vision images ported from `tests/model/lfm3_vision.c`.
const VISION_IMAGES: [VisionImage; 2] = [
    VisionImage {
        width: 400,
        height: 208,
        tokens_w: 12,
        tokens_h: 6,
        stride: 1152,
        values: [
            0.0135956,
            -0.00142571,
            -0.0166572,
            -0.015745,
            0.00666103,
            0.0240101,
            -0.014574,
            0.0282432,
            0.0320965,
            -0.00504347,
            0.00211777,
            -0.0192115,
            -0.0152688,
            -0.0341557,
            -0.0240451,
            0.0192181,
            0.0214213,
            -0.0210704,
            0.0014734,
            0.0119309,
            0.0296341,
            0.0272808,
            -0.00184461,
            -0.000630207,
            0.0321727,
            -0.0342847,
            -0.00703217,
            -0.0581535,
            -0.00942718,
            0.0448539,
            -0.0289145,
            -0.00151504,
            -0.0163352,
            0.0116225,
            -0.00733845,
            -0.0147432,
            -0.0263853,
            -0.0266061,
            -0.0289179,
            0.020789,
            -0.0018096,
            -0.047141,
            -0.0125086,
            -0.0498354,
            -0.00197609,
            -0.00862573,
            -0.0274051,
            -0.0147396,
            -0.0150996,
            0.0292988,
            -0.00662842,
            -0.0153306,
            -0.0152538,
            0.0318348,
            -0.00232759,
            0.0114768,
            0.00858574,
            -0.0250703,
            0.0111316,
            -0.0413127,
            -0.00981365,
            0.0274935,
            -0.0206068,
            -0.00951996,
            0.0157848,
            -0.00553557,
            -0.0230113,
            0.00567814,
            0.0223793,
            0.00047986,
            -0.031226,
            0.00872695,
            0.0148669,
            -0.0491887,
            0.0171234,
            -0.0731146,
            0.011745,
            0.0296879,
            -0.0238343,
            -0.00613105,
            0.00320364,
            -0.002642,
            -0.00873373,
            -0.00816775,
            -0.00723907,
            0.013409,
            -0.0153512,
            0.0288765,
            0.0535319,
            -0.0515078,
            -0.027573,
            -0.00746432,
            0.00100769,
            0.0244456,
            -0.0187997,
            -0.0235942,
            0.00397921,
            0.0164588,
            0.0136807,
            -0.0218048,
            -0.00717347,
            0.0170457,
            -0.035963,
            0.0298156,
            -0.000788522,
            0.00146942,
            0.0391224,
            -0.0341718,
            -0.00612441,
            -0.00611631,
            -0.0297398,
            0.0105893,
            0.0270152,
            -0.011686,
            -0.0221098,
            -0.0114495,
            0.000694203,
            -0.00904383,
            -0.0250264,
            0.0693601,
            0.0226454,
            -0.031453,
            0.0365996,
            -0.0359589,
            -0.00121637,
            0.0126883,
            -0.0184326,
            -0.0311431,
        ],
        mean_bound: 0.000824,
        worst_bound: 0.0256,
    },
    VisionImage {
        width: 200,
        height: 150,
        tokens_w: 10,
        tokens_h: 7,
        stride: 1120,
        values: [
            0.00679424,
            -0.00992905,
            -0.0202182,
            -0.0293853,
            -0.0416713,
            -0.0225678,
            0.0356307,
            -0.0105566,
            -0.0234326,
            0.0196551,
            0.0383293,
            0.00600307,
            0.0129947,
            -0.0292402,
            0.00612009,
            0.00221999,
            -0.00977436,
            0.0381125,
            -0.0575862,
            0.0738785,
            0.0322413,
            -0.0383559,
            0.0552693,
            0.0168121,
            0.00122484,
            -0.0115944,
            -0.0271575,
            0.0329451,
            -0.0354351,
            -0.0187192,
            0.0141671,
            -0.00148462,
            0.0299433,
            -0.0105274,
            -0.0146809,
            -0.0315299,
            -0.0107566,
            -0.0120732,
            -0.00892794,
            0.00779274,
            0.0174645,
            0.0077962,
            -0.0228686,
            0.0110745,
            -0.0281201,
            -0.0209616,
            0.0704084,
            0.0353973,
            0.0740411,
            0.0163236,
            0.0150959,
            0.00187357,
            0.00983706,
            0.0238406,
            0.00325731,
            0.0187169,
            0.0432997,
            0.0310887,
            0.0118104,
            0.0060274,
            -0.0271656,
            0.0269188,
            0.0711578,
            0.0530375,
            -0.00894031,
            -0.0289205,
            -0.0177039,
            -0.0303474,
            -0.0416749,
            -0.0148597,
            0.0310911,
            -0.0555991,
            -0.0216729,
            0.0037135,
            0.0922614,
            0.0637696,
            0.00116366,
            0.0260681,
            0.00660965,
            0.034935,
            0.020429,
            0.019134,
            -0.00172729,
            0.0482118,
            0.0485241,
            0.0183088,
            0.0320244,
            0.0316112,
            -0.00642096,
            -0.028559,
            -0.0369652,
            0.0427937,
            0.0314137,
            0.00213295,
            0.0148779,
            -0.040976,
            0.0358082,
            -0.0197259,
            -0.00790986,
            -0.0163662,
            -0.0458798,
            -0.0144456,
            -0.0165871,
            0.0253588,
            -0.0696044,
            0.0198342,
            0.00787061,
            0.0132858,
            -0.0542352,
            -0.0425308,
            -0.0277308,
            0.0441605,
            0.0113419,
            -0.0256224,
            -0.0393539,
            0.00656789,
            0.00553383,
            -0.0134886,
            0.0165252,
            0.0333178,
            0.0322991,
            -0.00717095,
            0.0122533,
            -0.0123991,
            0.0036433,
            0.0225503,
            0.0131558,
            -0.00940459,
        ],
        mean_bound: 0.000520,
        worst_bound: 0.0388,
    },
];

/// Tokenized JSON state with one yes-or-no question.
const JSON_STATE_TOKENS: [i32; 89] = [
    124894, 124899, 5922, 207, 2718, 229, 496, 99489, 6380, 827, 360, 496, 6929, 6380, 496, 16308,
    52966, 278, 48505, 7285, 1917, 229, 10016, 229, 496, 3166, 6380, 827, 360, 496, 16414, 273,
    6380, 19843, 733, 229, 3255, 920, 733, 229, 3255, 22, 29, 207, 360, 40439, 360, 496, 37507,
    6380, 2846, 920, 360, 496, 14700, 6380, 3495, 207, 229, 1130, 64024, 63509, 833, 29088, 278,
    29936, 7986, 267, 48505, 7285, 7450, 467, 278, 2064, 64929, 57922, 415, 18171, 432, 794, 1049,
    22, 124900, 207, 124899, 63514, 207, 124901, 124902,
];

/// Tokenized text state with three questions.
const THREE_QUESTION_TOKENS: [i32; 123] = [
    124894, 124899, 5922, 207, 49, 452, 14917, 10625, 309, 1226, 60525, 2966, 10922, 22, 13330,
    52966, 734, 7285, 64673, 63509, 833, 4439, 278, 13107, 13564, 374, 267, 52966, 64929, 57922,
    415, 18171, 432, 794, 1049, 22, 124900, 207, 124899, 63514, 207, 124901, 124902, 63509, 833,
    28327, 2909, 1252, 9435, 532, 64929, 13314, 833, 41, 120315, 20, 52966, 91, 20, 60326, 1363,
    207, 42, 57615, 309, 18830, 1205, 207, 43, 4634, 432, 2974, 49521, 8, 57922, 415, 278, 7331,
    4713, 1049, 22, 124900, 207, 124899, 63514, 207, 124901, 124902, 63509, 833, 3522, 30648, 355,
    532, 29936, 64929, 24, 2419, 207, 25, 8057, 207, 26, 1068, 8, 57922, 415, 267, 2936, 19763,
    229, 24, 21, 26, 1049, 22, 124900, 207, 124899, 63514, 207, 124901, 124902,
];

/// One reference decision-pass case with expected FP32 logits and option probabilities.
struct DecisionCase<'a> {
    /// Human-readable description of the test case.
    what: &'a str,
    /// Full prompt token IDs (state followed by question spans).
    tokens: &'a [i32],
    /// Number of leading state tokens.
    state: c_int,
    /// Exclusive end offsets for each question span.
    ends: &'a [i32],
    /// Output row indices where answer token logits are read.
    rows: &'a [i32],
    /// Answer token IDs evaluated at `rows`.
    ids: &'a [i32],
    /// Zero-based option index per entry in `ids` within its question.
    options: &'a [usize],
    /// Reference FP32 logits matching `ids`.
    logits: &'a [f64],
    /// Reference FP32 option probabilities concatenated across questions.
    probabilities: &'a [f64],
    /// Maximum allowed absolute logit difference.
    logit_bound: f64,
    /// Maximum allowed absolute probability difference.
    probability_bound: f64,
}

/// Copies `checkpoint/config.json` into `dir/config.json` omitting any `d1_attention` line.
fn write_config_without_layout(checkpoint: &Path, dir: &Path) {
    let raw =
        fs::read_to_string(checkpoint.join("config.json")).expect("read checkpoint config.json");
    let mut filtered = String::with_capacity(raw.len());
    for line in raw.split_inclusive('\n') {
        if !line.contains("\"d1_attention\"") {
            filtered.push_str(line);
        }
    }
    fs::write(dir.join("config.json"), filtered).expect("write filtered config.json");
}

/// Reads the default calibration temperature from `dir/calibration.json`.
fn read_temperature(dir: &Path) -> f64 {
    let path = dir.join("calibration.json");
    let text = fs::read_to_string(&path).expect("read calibration.json");
    let root: serde_json::Value = serde_json::from_str(&text).expect("parse calibration.json");
    root.get("default")
        .and_then(serde_json::Value::as_f64)
        .expect("calibration.json has numeric default temperature")
}

/// Prepares and encodes one synthetic vision BMP image into `im`.
///
/// # Safety
/// `model`, `dir`, and `im` must point to live initialized values.
unsafe fn encode_vision_image(
    model: *mut Model,
    dir: *const c_char,
    image: &VisionImage,
    im: *mut Media,
) -> bool {
    let bmp = make_test_bmp(image.width, image.height);
    let mut error: *const c_char = ptr::null();
    // SAFETY: Caller provides live `model`, `dir`, and `im`; `bmp` stays alive across `prepare_media`.
    unsafe {
        let ops = &*(*model).ops;
        let prepare = ops.prepare_media.expect("prepare_media callback");
        let encode = ops.encode_media.expect("encode_media callback");
        prepare(
            dir,
            im,
            bmp.as_ptr().cast::<c_void>(),
            bmp.len(),
            &raw mut error,
        ) != 0
            && encode(im) != 0
    }
}

/// Runs one decision case on `model` and verifies its logits and calibrated option probabilities.
///
/// # Safety
/// `model` must point to a loaded LFM3 [`Model`].
unsafe fn run_decision_case(
    model: *const Model,
    case: &DecisionCase<'_>,
    temperature: f64,
    checks: &mut Checker,
) {
    let count = case.ids.len();
    // SAFETY: Caller supplies a loaded `Model` and slice pointers match their lengths.
    let got_slice = unsafe {
        let decide = (*(*model).ops).decide.expect("decide callback");
        let ptr = decide(
            case.tokens.as_ptr(),
            case.tokens.len() as c_int,
            case.state,
            case.ends.as_ptr(),
            case.ends.len() as c_int,
            case.rows.as_ptr(),
            case.ids.as_ptr(),
            count as c_int,
            ptr::null(),
            0,
            ptr::null(),
        );
        assert!(
            !ptr.is_null(),
            "{}: the pass did not fit in memory",
            case.what
        );
        core::slice::from_raw_parts(ptr, count)
    };

    let mut logit_diff = 0.0f64;
    for (&got, &expected) in got_slice.iter().zip(case.logits) {
        logit_diff = logit_diff.max((f64::from(got) - expected).abs());
    }

    let mut prob_diff = 0.0f64;
    let mut i = 0usize;
    let mut option_cursor = 0usize;
    while i < count {
        let mut j = i;
        while j < count && case.rows[j] == case.rows[i] {
            j += 1;
        }
        let num_options = case.options[j - 1] + 1;
        let mut best = [f64::NEG_INFINITY; MOST_DECISION_TOKENS];
        for (&opt_idx, &logit) in case.options[i..j].iter().zip(&got_slice[i..j]) {
            best[opt_idx] = best[opt_idx].max(f64::from(logit) / temperature);
        }
        let most = best[..num_options]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = best[..num_options].iter().map(|&v| (v - most).exp()).sum();
        for &score in &best[..num_options] {
            let prob = (score - most).exp() / sum;
            prob_diff = prob_diff.max((prob - case.probabilities[option_cursor]).abs());
            option_cursor += 1;
        }
        i = j;
    }

    println!(
        "{}: logits differ by {logit_diff:.4}, probabilities by {prob_diff:.5}",
        case.what
    );
    checks.check(
        logit_diff <= case.logit_bound && prob_diff <= case.probability_bound,
        &format!(
            "{}: the logits and probabilities are as close to FP32 as LiquidAI's BF16 run",
            case.what
        ),
    );
}

/// Builds the 600-line parcel state string for the long decision prompt.
fn build_long_state() -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(1 << 16);
    for i in 0..LONG_STATE_LINES {
        let _ = writeln!(
            out,
            "Line {i}: the parcel number {} left the depot on day {}.",
            (i * 7) % 1000,
            (i % 31) + 1
        );
    }
    out
}

/// Tests loading d1-2B's language model and refusing configs without `d1_attention`.
///
/// Ports `tests/model/lfm3_load.c`.
///
/// Required env var: `EREMITE_LFM3_MODEL` (or `EREMITE_D1_CHECKPOINT`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_lfm3_load() {
    if let Some(child_dir) = opt_env(LFM3_LOAD_CHILD_ENV) {
        let c_dir = to_cstring(&child_dir);
        let mut opts = zeroed_options();
        opts.ctx = 1;
        // SAFETY: Runs inside an isolated subprocess expecting `model_load` to exit with status 1.
        unsafe {
            let memory = memory_new();
            let mut length: usize = 0;
            let source = kernel_library_source(&raw mut length);
            let model = model_create(memory, gpu_new(source, length), c_dir.as_ptr(), 0);
            let loaded = model_load(model, &raw const opts);
            std::process::exit(if loaded != 0 { 0 } else { 2 });
        }
    }

    let Some(checkpoint) = require_env_any(LFM3_ENV_VARS) else {
        return;
    };
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);

        // SAFETY: `c_dir` points to a valid NUL-terminated checkpoint directory path.
        let family = unsafe { model_find_family(c_dir.as_ptr()) };
        checks.check(
            family == ptr::from_ref(&lfm3_ops),
            "the checkpoint's model_type lfm3_vl is LFM3's family",
        );

        let temp_dir = unique_temp_dir("eremite-lfm3-load");
        write_config_without_layout(Path::new(&checkpoint), &temp_dir);
        let child_out = spawn_test_subcase(
            "lfm3::model_lfm3_load",
            &[(LFM3_LOAD_CHILD_ENV, &temp_dir.to_string_lossy())],
        );
        let _ = fs::remove_dir_all(&temp_dir);
        checks.check(
            child_out.status.code() == Some(1),
            "a config.json without d1's question layout ends the load with a message",
        );

        let mut options = zeroed_options();
        options.ctx = LFM3_POSITIONS as c_int;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;

        // SAFETY: Opens `Memory`, `Gpu`, and the LFM3 checkpoint on the dedicated engine thread.
        unsafe {
            let memory = memory_new();
            let gpu = open_gpu(memory);
            let model = model_open(memory, gpu, c_dir.as_ptr(), &raw const options);
            checks.check(!model.is_null(), "the language model loads");
            if !model.is_null() {
                let mut counters = ModelCounters::default();
                let ops = &*(*model).ops;
                (ops.read_counters.expect("read_counters"))(&raw mut counters);
                let vocab = (ops.vocab_size.expect("vocab_size"))();
                checks.check(
                    counters.layers == LFM3_LAYERS as c_int && vocab == LFM3_VOCAB as c_int,
                    "the model has 24 layers and a vocabulary of 128,000 tokens",
                );
                checks.check(
                    counters.dense_bytes >= MATRIX_BYTES + VECTOR_BYTES
                        && counters.dense_bytes < CHECKPOINT_BYTES,
                    "its matrices and FP32 vectors are counted, and the vision tower's weights are not loaded",
                );
            }
        }
        checks.finish();
    });
}

/// Tests d1-2B's vision tower and projector against FP32 reference samples and determinism.
///
/// Ports `tests/model/lfm3_vision.c`.
///
/// Required env var: `EREMITE_LFM3_MODEL` (or `EREMITE_D1_CHECKPOINT`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_lfm3_vision() {
    let Some(checkpoint) = require_env_any(LFM3_ENV_VARS) else {
        return;
    };
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);
        let mut options = zeroed_options();
        options.ctx = VISION_CTX;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;

        // SAFETY: Opens `Memory`, `Gpu`, and the LFM3 checkpoint, then encodes two BMP images.
        unsafe {
            let memory = memory_new();
            let gpu = open_gpu(memory);
            let model = model_open(memory, gpu, c_dir.as_ptr(), &raw const options);
            assert!(!model.is_null(), "{checkpoint}: not loaded");

            for image in &VISION_IMAGES {
                println!("a {} x {} image:", image.width, image.height);
                let mut im = Media::default();
                let encoded = encode_vision_image(model, c_dir.as_ptr(), image, &raw mut im);
                checks.check(encoded, "it is encoded");
                if !encoded {
                    continue;
                }
                checks.check(
                    im.tw == image.tokens_w && im.th == image.tokens_h,
                    "it takes a row for each square of patches",
                );
                let mut sum = 0.0f64;
                let mut worst = 0.0f64;
                for (k, &expected) in image.values.iter().enumerate() {
                    let raw = *im.rows.add(k * image.stride);
                    let diff = f64::from((bf16_to_f32(raw) - expected).abs());
                    sum += diff;
                    worst = worst.max(diff);
                }
                let mean = sum / (VISION_SAMPLES as f64);
                println!(
                    "mean difference {mean:.6} (BF16 run {:.6}), largest {worst:.5}",
                    image.mean_bound
                );
                checks.check(
                    mean <= image.mean_bound && worst <= image.worst_bound,
                    "its rows are as close to FP32 as LiquidAI's BF16 run",
                );
                let mut again = Media::default();
                let total_elems = (im.th as usize) * (im.tw as usize) * LFM3_DIM;
                let re_encoded = encode_vision_image(model, c_dir.as_ptr(), image, &raw mut again);
                let same_bits = re_encoded
                    && core::slice::from_raw_parts(again.rows, total_elems)
                        == core::slice::from_raw_parts(im.rows, total_elems);
                checks.check(same_bits, "the same image gives the same bits again");
                media_free(&raw mut again);
                media_free(&raw mut im);
            }
        }
        checks.finish();
    });
}

/// Tests d1-2B's decision pass on short, multi-question, and 10,806-token state prompts.
///
/// Ports `tests/model/lfm3_decide.c`.
///
/// Required env var: `EREMITE_LFM3_MODEL` (or `EREMITE_D1_CHECKPOINT`).
#[test]
#[ignore = "requires local checkpoint"]
fn model_lfm3_decide() {
    let Some(checkpoint) = require_env_any(LFM3_ENV_VARS) else {
        return;
    };
    let _guard = one_model();
    run_on_engine_stack(move || {
        let mut checks = Checker::new();
        let c_dir = to_cstring(&checkpoint);
        let mut options = zeroed_options();
        options.ctx = LFM3_POSITIONS as c_int;
        options.dump_fd = -1;
        options.routes_fd = -1;
        options.quiet = 1;

        let short_cases = [
            DecisionCase {
                what: "a JSON state and one question",
                tokens: &JSON_STATE_TOKENS,
                state: 63,
                ends: &[89],
                rows: &[88, 88, 88, 88, 88],
                ids: &[
                    TOK_YES,
                    TOK_CAPITAL_YES,
                    TOK_NO,
                    TOK_CAPITAL_NO,
                    TOK_UPPER_NO,
                ],
                options: &[0, 0, 1, 1, 1],
                logits: &[8.003815, 10.504749, 5.083753, 7.219336, 1.851632],
                probabilities: &[0.921041, 0.078959],
                logit_bound: 0.0619,
                probability_bound: 0.0037,
            },
            DecisionCase {
                what: "a text state and three questions",
                tokens: &THREE_QUESTION_TOKENS,
                state: 21,
                ends: &[43, 88, 123],
                rows: &[42, 42, 42, 42, 42, 87, 87, 87, 87, 87, 87, 122, 122, 122],
                ids: &[
                    TOK_YES,
                    TOK_CAPITAL_YES,
                    TOK_NO,
                    TOK_CAPITAL_NO,
                    TOK_UPPER_NO,
                    TOK_CODE_A,
                    TOK_SPACED_A,
                    TOK_CODE_B,
                    TOK_SPACED_B,
                    TOK_CODE_C,
                    TOK_SPACED_C,
                    TOK_DIGIT_0,
                    TOK_DIGIT_1,
                    TOK_DIGIT_2,
                ],
                options: &[0, 0, 1, 1, 1, 0, 0, 1, 1, 2, 2, 0, 1, 2],
                logits: &[
                    10.752959, 15.612402, 3.119531, 7.634193, 1.623971, 11.242476, 7.2931,
                    9.904803, 5.925263, 7.652206, 3.69891, 10.271042, 12.042607, 10.583084,
                ],
                probabilities: &[
                    0.997441, 0.002559, 0.696351, 0.256121, 0.047529, 0.166014, 0.624347, 0.20964,
                ],
                logit_bound: 0.0665,
                probability_bound: 0.00485,
            },
        ];

        let temperature = read_temperature(Path::new(&checkpoint));

        // SAFETY: Loads LFM3 checkpoint and runs decision passes over valid token buffers.
        unsafe {
            let memory = memory_new();
            let gpu = open_gpu(memory);
            let model = model_open(memory, gpu, c_dir.as_ptr(), &raw const options);
            assert!(!model.is_null(), "{checkpoint}: not loaded");

            let mut counters = ModelCounters::default();
            ((*(*model).ops).read_counters.expect("read_counters"))(&raw mut counters);
            checks.check(
                counters.required_bytes > counters.dense_bytes,
                "a pass over a full block of rows needs memory beyond the weights",
            );

            for case in &short_cases {
                run_decision_case(model, case, temperature, &mut checks);
            }

            let state_text = build_long_state();
            let head = "<|startoftext|><|im_start|>user\n";
            let question =
                "Did any parcel leave the depot on day 31?\n\nReply with yes or no only.";
            let turn = "<|im_end|>\n<|im_start|>assistant\n<think></think>";
            let second = "QUESTION:\nHow many lines are there?\n\n0 few\n1 some\n2 many\n\nReply with a single digit 0-2 only.";
            let first = to_cstring(&format!(
                "{head}{state_text}\n\n\nQUESTION:\n{question}{turn}"
            ));
            let rest = to_cstring(&format!("{second}{turn}"));
            let suffix = to_cstring(&format!("{question}{turn}"));

            let tok = tokenizer_open(c_dir.as_ptr(), ptr::null());
            let mut tokens = vec![0i32; LONG_TOKENS_CAP];
            let n1 = tokenizer_encode_with_added(
                tok,
                first.as_ptr(),
                tokens.as_mut_ptr(),
                LONG_TOKENS_CAP as c_int,
            );
            let n2 = tokenizer_encode_with_added(
                tok,
                rest.as_ptr(),
                tokens.as_mut_ptr().add(n1 as usize),
                (LONG_TOKENS_CAP as c_int) - n1,
            );
            let n = n1 + n2;
            let mut suffix_tokens = [0i32; SUFFIX_TOKENS_CAP];
            let suffix_n = tokenizer_encode_with_added(
                tok,
                suffix.as_ptr(),
                suffix_tokens.as_mut_ptr(),
                SUFFIX_TOKENS_CAP as c_int,
            );
            let state_rows = n1 - suffix_n;
            checks.check(
                n == LONG_EXPECTED_TOKENS && state_rows == LONG_EXPECTED_STATE_TOKENS,
                "the long case's prompt takes the reference's 10,867 tokens, 10,806 of them the state's",
            );

            let long_ends = [n1, n];
            let long_rows = [n1 - 1, n1 - 1, n1 - 1, n1 - 1, n1 - 1, n - 1, n - 1, n - 1];
            let long_case = DecisionCase {
                what: "a state of 10,806 tokens and two questions",
                tokens: &tokens[..n as usize],
                state: state_rows,
                ends: &long_ends,
                rows: &long_rows,
                ids: &[
                    TOK_YES,
                    TOK_CAPITAL_YES,
                    TOK_NO,
                    TOK_CAPITAL_NO,
                    TOK_UPPER_NO,
                    TOK_DIGIT_0,
                    TOK_DIGIT_1,
                    TOK_DIGIT_2,
                ],
                options: &[0, 0, 1, 1, 1, 0, 1, 2],
                logits: &[
                    6.883955, 13.150933, 3.107337, 9.147763, 2.858903, 2.619674, 5.131567, 7.250163,
                ],
                probabilities: &[0.952268, 0.047732, 0.02536, 0.165897, 0.808744],
                logit_bound: 0.0314,
                probability_bound: 0.00259,
            };
            run_decision_case(model, &long_case, temperature, &mut checks);
            tokenizer_close(tok);
        }
        checks.finish();
    });
}
