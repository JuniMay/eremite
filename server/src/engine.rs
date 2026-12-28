//! Thin safe wrappers over `eremite_core::engine::runtime`:
//! the process's settings, its log and its stop; a model's settings; a model
//! with its tokenizer; the model's states, snapshots, saved states, calls,
//! drafts, media and sampling; and the statistics and memory. A
//! [`Model`] is one registered checkpoint, whose weights load on demand. Its
//! functions and its streams run on the engine's thread only; the tokenizer's
//! run on any thread.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr::{self, NonNull};

use deepseek_recipe::stream::StreamTokenizer;
use eremite_core::engine::draft_choice::DraftChoice as CoreDraftChoice;
use eremite_core::engine::lookup::{ContextDraft, ContextLookup};
use eremite_core::engine::runtime::{
    EREMITE_ABI as ABI, EremiteConfig as RawConfig, EremiteDeepSeekConfig as RawDeepSeekConfig,
    EremiteImageInput as RawImageInput, EremiteImageRequest as RawImageRequest,
    EremiteMinimaxH3Config as RawMinimaxH3Config,
    EremiteMinimaxH3VideoConfig as RawMinimaxH3VideoConfig,
    EremitePartialImageFn as PartialImageFn, EremiteProcess as RawProcess,
    EremiteSnapshot as RawSnapshot, EremiteState as RawState,
    EremiteVideoMediaInput as RawVideoMediaInput, EremiteVideoRequest as RawVideoRequest,
    MediaHandle, ModelHandle, SamplerHandle, StreamHandle, eremite_count_stop_requests,
    eremite_drain, eremite_idle_work_interval_seconds, eremite_is_stopping,
    eremite_maintain_memory, eremite_read_memory, eremite_reclaim, eremite_refresh_stats,
    eremite_request_stop, eremite_set_memory_limit, eremite_wake,
    eremite_yield_memory_if_pressured, init_process, log_line,
    read_image_size as runtime_read_image_size, run_streams as runtime_run_streams,
};
pub use eremite_core::engine::runtime::{
    EremiteCacheCounts as CacheCounts, EremiteImageLimits as ImageLimits,
    EremiteMemoryInfo as MemoryInfo, EremitePrefillInfo as PrefillInfo, EremiteStats as Stats,
    EremiteVideoLimits as VideoLimits,
};
use eremite_core::engine::tokenizer::{TokenKind, TokenizeMode, Tokenizer as CoreTokenizer};

/// Receives each partial image of an image call: its encoded bytes and its
/// 0-based index. It runs inside the call, on the thread that runs the
/// streams.
pub type PartialImageReceiver = Box<dyn Fn(&[u8], usize) + Send>;

/// Passes one partial image from the engine to the call's receiver, which
/// `context` points to.
unsafe extern "C" fn receive_partial_image(
    context: *mut c_void,
    data: *const u8,
    len: usize,
    index: c_int,
) {
    let receiver = unsafe { &*(context as *const PartialImageReceiver) };
    let image = unsafe { std::slice::from_raw_parts(data, len) };
    receiver(image, index as usize);
}

/// Returns the width and height of the first image of the encoded `image`,
/// read without decoding its pixels. Err holds why it cannot be read.
pub fn read_image_size(image: &[u8]) -> Result<(i32, i32), String> {
    runtime_read_image_size(image)
}

/// Returns `s` as a C string. A NUL byte would end the string early, so the
/// NUL bytes are left out.
fn c_string(s: &str) -> CString {
    CString::new(s.replace('\0', "")).expect("no NUL bytes left")
}

/// The process's settings for the engine (eremite_process). A setting of 0
/// takes the engine's default. The engine's memory policy always keeps its
/// defaults here.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessSettings {
    /// GiB of model memory at most, state memory included; 0: no limit.
    pub memory_gb: f64,
    /// GiB kept available to other programs.
    pub reserve_gb: f64,
    /// Seconds that a wait for the GPU may last before the process ends.
    pub gpu_timeout_seconds: f64,
    /// Seconds that MP4 video encoding may wait before timing out; 0 uses the
    /// engine default (120 s).
    pub video_encode_timeout_seconds: f64,
    /// Seconds that audio or video track discovery may wait before timing out;
    /// 0 uses the engine default (30 s).
    pub media_track_timeout_seconds: f64,
}

/// Installs the log (on_log receives its lines, with their time, under the
/// log's lock, and must not call [`log`]), the stop's signal handlers and the
/// failure hook, on this thread, which from then on is the engine's (it
/// needs a 16 MiB stack), with `settings`. on_stop runs after each stop
/// request, on a thread of its own. False when called twice, and for settings
/// the engine refuses.
pub fn init(
    settings: &ProcessSettings,
    on_log: Option<extern "C" fn(*const c_char)>,
    on_die: Option<extern "C" fn()>,
    on_stop: Option<extern "C" fn()>,
) -> bool {
    let p = RawProcess {
        abi: ABI,
        memory_gb: settings.memory_gb,
        reserve_gb: settings.reserve_gb,
        gpu_timeout_seconds: settings.gpu_timeout_seconds,
        video_encode_timeout_seconds: settings.video_encode_timeout_seconds,
        media_track_timeout_seconds: settings.media_track_timeout_seconds,
        freed_memory_delay_seconds: 0.0,
        available_memory_reading_interval_seconds: 0.0,
        available_memory_reading_max_age_seconds: 0.0,
        keep_recently_used_weights_seconds: 0.0,
        free_pages_only_after_swapout_seconds: 0.0,
        expert_cache_growth_margin_gb: 0.0,
        gpu_memory_limit_margin_gb: 0.0,
        occupy_free_memory: 1,
        on_log: None,
        on_die: None,
        on_stop: None,
    };
    init_process(p, on_log, on_die, on_stop)
}

/// Returns the seconds between two runs of a model's idle work: the engine's
/// available-memory reading interval after [`init`], or 0 before it.
pub fn idle_work_interval_seconds() -> f64 {
    eremite_idle_work_interval_seconds()
}

/// Whether a stop was requested: SIGINT, SIGTERM or [`request_stop`].
pub fn is_stopping() -> bool {
    eremite_is_stopping() != 0
}

/// Requests the stop as SIGINT does: init's on_stop runs after it.
pub fn request_stop() {
    eremite_request_stop()
}

/// Returns how many stops were requested.
pub fn count_stop_requests() -> u32 {
    eremite_count_stop_requests().max(0) as u32
}

/// Waits for the GPU's work and the expert reads to finish.
pub fn drain() {
    eremite_drain();
}

/// Reads the process's memory once, for every model's statistics.
pub fn refresh_stats() {
    eremite_refresh_stats();
}

/// Maintains the platform policy's releasable guard pool: yields under
/// pressure or below reserve, or occupies idle headroom above reserve +
/// hysteresis within the limit, growing by at most `max_grow_bytes` (0:
/// unbounded). Returns occupied bytes afterward.
pub fn maintain_memory(max_grow_bytes: u64) -> u64 {
    eremite_maintain_memory(max_grow_bytes)
}

/// Yields guard-pool memory when pressured or below reserve without growing the
/// guard pool. Returns the bytes freed.
pub fn yield_memory_if_pressured() -> u64 {
    eremite_yield_memory_if_pressured()
}

/// Evicts idle memory until `bytes` are freed or none is left. Returns the
/// bytes freed.
pub fn reclaim(bytes: u64) -> u64 {
    eremite_reclaim(bytes)
}

/// Returns the memory limit, the bytes counted for the models and their state
/// memory's bytes.
pub fn read_memory() -> MemoryInfo {
    eremite_read_memory()
}

/// Sets the memory limit in bytes.
pub fn set_memory_limit(bytes: u64) {
    eremite_set_memory_limit(bytes);
}

/// Makes run_streams return None soon. Any thread may call it.
pub fn wake() {
    eremite_wake()
}

/// Writes a line to the log, with the time: on stderr, or to init's on_log.
pub fn log(line: &str) {
    if line.contains('\0') {
        log_line(&line.replace('\0', ""));
    } else {
        log_line(line);
    }
}

/// Which format a checkpoint's requests take: its family, from config.json's
/// model_type or model_index.json's _class_name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    /// DeepSeek V4.1, model_type deepseek_v41.
    DeepSeek,
    /// Qwen4-35B-A3B multimodal hybrid MoE model, model_type qwen4_moe.
    Qwen4,
    /// LiquidAI's d1 decision models: model_type lfm3_vl, with d1's question
    /// layout (d1_attention "set").
    D1,
    /// MiniMax-H3-Image text-to-image and image editing model
    /// (_class_name MiniMaxH3ImagePipeline or model_type minimax_h3_image).
    MinimaxH3Image,
    /// MiniMax-H3 Video audio-video generation model
    /// (_class_name MiniMaxH3ModularPipeline, MiniMaxH3Pipeline or model_type
    /// minimax_h3_video).
    MinimaxH3Video,
    /// NVIDIA Nemotron-3.5-Transcribe audio transcription and translation model
    /// (model_type nemo_speechlm).
    NemotronTranscribe,
}

impl Architecture {
    /// Returns the engine capabilities for this checkpoint family.
    pub(crate) fn ops(self) -> &'static eremite_core::model::ModelOps {
        use eremite_core::model::{deepseek, lfm3, minimax_h3, nemotron, qwen4};
        match self {
            Self::DeepSeek => &deepseek::deepseek_ops,
            Self::Qwen4 => &qwen4::qwen4_ops,
            Self::D1 => &lfm3::lfm3_ops,
            Self::MinimaxH3Image => &minimax_h3::image_model::minimax_h3_image_ops,
            Self::MinimaxH3Video => &minimax_h3::video_model::minimax_h3_video_ops,
            Self::NemotronTranscribe => &nemotron::nemotron_ops,
        }
    }

    /// Returns the family of the checkpoint in `dir`, or why there is none.
    pub fn of(dir: &str) -> Result<Architecture, String> {
        let root = std::path::Path::new(dir);
        let config_path = root.join("config.json");
        let (path, key) = match std::fs::read(&config_path) {
            Ok(text) => (config_path, Some((text, "model_type"))),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let index_path = root.join("model_index.json");
                match std::fs::read(&index_path) {
                    Ok(text) => (index_path, Some((text, "_class_name"))),
                    Err(_) => {
                        return Err(format!("cannot read {}: {err}", config_path.display()));
                    }
                }
            }
            Err(err) => return Err(format!("cannot read {}: {err}", config_path.display())),
        };
        let (text, key) = key.expect("read succeeded");
        let config: serde_json::Value =
            serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        match config.get(key).and_then(serde_json::Value::as_str) {
            Some("deepseek_v41") => Ok(Architecture::DeepSeek),
            Some("qwen4_moe") => Ok(Architecture::Qwen4),
            Some("lfm3_vl") if config["d1_attention"] == "set" => Ok(Architecture::D1),
            Some("MiniMaxH3ImagePipeline" | "minimax_h3_image") => Ok(Architecture::MinimaxH3Image),
            Some("MiniMaxH3ModularPipeline" | "MiniMaxH3Pipeline" | "minimax_h3_video") => {
                Ok(Architecture::MinimaxH3Video)
            }
            Some("nemo_speechlm") => Ok(Architecture::NemotronTranscribe),
            Some(t) => Err(format!(
                "{}: {key} {t} is not one this server runs",
                path.display()
            )),
            None => Err(format!("{}: no {key}", path.display())),
        }
    }
}

/// The settings of a model: the ones every family shares, and its family's
/// own.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Options {
    /// The checkpoint's directory.
    pub model: String,
    /// The context's capacity in tokens.
    pub ctx: i32,
    /// The model's own memory limit in GiB, its states included; 0: none.
    pub memory_gb: f64,
    /// The visible label used to group a model's saved states.
    pub state_tag: Option<String>,
    /// The most proposals of the model's draft head that a pass verifies; 0:
    /// none.
    pub draft: i32,
    /// The most context-copy proposals that a pass verifies; 0: none.
    pub lookup: i32,
    /// Whether a state stores KV caches in approximate FP8 E4M3 with per-head
    /// scales instead of BF16 on supported models. Unset by default.
    pub fp8_kv: Option<bool>,
    /// The family's own settings.
    pub backend: BackendOptions,
}

/// A family's own settings.
#[derive(Default, Clone, Debug, PartialEq)]
pub enum BackendOptions {
    /// None set yet: the checkpoint's family decides which settings apply.
    #[default]
    Unspecified,
    /// DeepSeek's settings.
    DeepSeek(DeepSeekOptions),
    /// MiniMax-H3 image or video checkpoint paths and sampling defaults.
    MinimaxH3(MinimaxH3Options),
}

/// Task variant of a MiniMax-H3 Video checkpoint (EREMITE_VIDEO_VARIANT_*).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoVariant {
    /// First/last keyframe-to-video-and-audio (and text-to-video-and-audio).
    #[default]
    Fl2va = 0,
    /// Reference image, video and audio conditioning (and
    /// text-to-video-and-audio).
    Ref2va = 1,
}

impl VideoVariant {
    /// Converts a raw C variant code from `VideoLimits::variant`.
    pub fn from_raw(raw: c_int) -> VideoVariant {
        match raw {
            1 => VideoVariant::Ref2va,
            _ => VideoVariant::Fl2va,
        }
    }

    /// Returns the configuration and API name of this variant.
    pub fn name(self) -> &'static str {
        match self {
            VideoVariant::Fl2va => "fl2va",
            VideoVariant::Ref2va => "ref2va",
        }
    }
}

/// MiniMax-H3 image and video settings.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct MinimaxH3Options {
    /// Safetensors file of the Qwen3-VL text and vision encoder.
    pub text_encoder: Option<String>,
    /// Safetensors file of the pruned INT8-ConvRot DiT.
    pub dit: Option<String>,
    /// Safetensors file of the image or video VAE.
    pub vae: Option<String>,
    /// Safetensors file of the FP32 stereo Audio VAE (video models only).
    pub audio_vae: Option<String>,
    /// Optional safetensors file of a BF16 LoRA adapter (video models only).
    pub lora: Option<String>,
    /// Optional LoRA scaling multiplier (video models only).
    pub lora_strength: Option<f32>,
    /// Optional default Euler denoising steps (video models only).
    pub steps: Option<i32>,
    /// Optional default video flow-matching shift factor (video models only).
    pub shift_video: Option<f64>,
    /// Optional default audio flow-matching shift factor (video models only).
    pub shift_audio: Option<f64>,
    /// Optional checkpoint task variant (video models only).
    pub variant: Option<VideoVariant>,
}

impl MinimaxH3Options {
    /// Returns whether any video-only setting is populated.
    pub fn has_video_settings(&self) -> bool {
        self.audio_vae.is_some()
            || self.lora.is_some()
            || self.lora_strength.is_some()
            || self.steps.is_some()
            || self.shift_video.is_some()
            || self.shift_audio.is_some()
            || self.variant.is_some()
    }
}

/// DeepSeek's own settings.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct DeepSeekOptions {
    /// A GGUF file or shard whose routed experts replace the checkpoint's.
    pub experts: Option<String>,
    /// The decoder replay tokens of an approximate prefill, or 0 for none.
    pub ced: i32,
}

impl DeepSeekOptions {
    /// Returns whether a prefill skips the decoder batches that no later row
    /// needs: always enabled when ced is 0.
    pub fn prunes_prefill(&self) -> bool {
        self.ced == 0
    }
}

impl Options {
    /// Build the index metadata from the same settings and layout used by the running model.
    pub(crate) fn saved_profile(
        &self,
        id: &str,
        layout: eremite_core::saved::Layout,
        token_map: [u8; 32],
    ) -> eremite_core::saved::Profile {
        let routed = self.deepseek();
        let variant = eremite_core::saved::tag::Variant {
            checkpoint: &self.model,
            native_format: routed.map(|_| eremite_core::saved::tag::FLASH_NATIVE),
            experts: routed.and_then(|d| d.experts.as_deref()),
        };
        eremite_core::saved::Profile {
            model: id.to_owned(),
            context_length: self.ctx.max(0) as u64,
            tag: variant.resolve(self.state_tag.as_deref()),
            checkpoint: self.model.clone(),
            experts: variant.experts.map(str::to_owned),
            token_map,
            layout,
        }
    }

    /// Sets the family's own settings to the checkpoint's family. Returns an
    /// error if they were set for another family, or if required media paths
    /// are missing, or for a decision/image/video model with drafts or lookup.
    pub fn configure(&mut self, architecture: Architecture) -> Result<(), String> {
        if self.fp8_kv.is_some() && !architecture.ops().supports_fp8_kv {
            return Err(format!(
                "{}: this model does not support fp8_kv",
                self.model
            ));
        }
        self.backend = match (&self.backend, architecture) {
            (BackendOptions::Unspecified, Architecture::DeepSeek) => {
                BackendOptions::DeepSeek(DeepSeekOptions::default())
            }
            (BackendOptions::DeepSeek(d), Architecture::DeepSeek) => {
                BackendOptions::DeepSeek(d.clone())
            }
            (BackendOptions::MinimaxH3(_), Architecture::DeepSeek) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths do not apply to DeepSeek",
                    self.model
                ));
            }
            (BackendOptions::Unspecified, Architecture::D1) => {
                if self.draft != 0 || self.lookup != 0 {
                    return Err(format!(
                        "{}: a decision model takes no drafts and no lookup",
                        self.model
                    ));
                }
                BackendOptions::Unspecified
            }
            (BackendOptions::DeepSeek(_), Architecture::D1) => {
                return Err(format!(
                    "{}: DeepSeek's settings for a decision model",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(_), Architecture::D1) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths for a decision model",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(h3), Architecture::MinimaxH3Image) => {
                if self.draft != 0 || self.lookup != 0 {
                    return Err(format!(
                        "{}: an image model takes no drafts and no lookup",
                        self.model
                    ));
                }
                if h3.has_video_settings() {
                    return Err(format!(
                        "{}: video settings do not apply to MiniMax-H3-Image",
                        self.model
                    ));
                }
                if h3.text_encoder.is_none() || h3.dit.is_none() || h3.vae.is_none() {
                    return Err(format!(
                        "{}: MiniMax-H3-Image requires text_encoder, dit and vae paths",
                        self.model
                    ));
                }
                BackendOptions::MinimaxH3(h3.clone())
            }
            (BackendOptions::Unspecified, Architecture::MinimaxH3Image) => {
                return Err(format!(
                    "{}: MiniMax-H3-Image requires text_encoder, dit and vae paths",
                    self.model
                ));
            }
            (BackendOptions::DeepSeek(_), Architecture::MinimaxH3Image) => {
                return Err(format!(
                    "{}: DeepSeek's settings for an image model",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(h3), Architecture::MinimaxH3Video) => {
                if self.draft != 0 || self.lookup != 0 {
                    return Err(format!(
                        "{}: a video model takes no drafts and no lookup",
                        self.model
                    ));
                }
                if h3.text_encoder.is_none()
                    || h3.dit.is_none()
                    || h3.vae.is_none()
                    || h3.audio_vae.is_none()
                {
                    return Err(format!(
                        "{}: MiniMax-H3 Video requires text_encoder, dit, vae and audio_vae paths",
                        self.model
                    ));
                }
                BackendOptions::MinimaxH3(h3.clone())
            }
            (BackendOptions::Unspecified, Architecture::MinimaxH3Video) => {
                return Err(format!(
                    "{}: MiniMax-H3 Video requires text_encoder, dit, vae and audio_vae paths",
                    self.model
                ));
            }
            (BackendOptions::DeepSeek(_), Architecture::MinimaxH3Video) => {
                return Err(format!(
                    "{}: DeepSeek's settings for a video model",
                    self.model
                ));
            }
            (BackendOptions::Unspecified, Architecture::NemotronTranscribe) => {
                BackendOptions::Unspecified
            }
            (BackendOptions::DeepSeek(_), Architecture::NemotronTranscribe) => {
                return Err(format!(
                    "{}: DeepSeek's settings do not apply to Nemotron-3.5-Transcribe",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(_), Architecture::NemotronTranscribe) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths do not apply to Nemotron-3.5-Transcribe",
                    self.model
                ));
            }
            (BackendOptions::Unspecified, Architecture::Qwen4) => BackendOptions::Unspecified,
            (BackendOptions::DeepSeek(_), Architecture::Qwen4) => {
                return Err(format!(
                    "{}: DeepSeek's settings do not apply to Qwen4-35B-A3B",
                    self.model
                ));
            }
            (BackendOptions::MinimaxH3(_), Architecture::Qwen4) => {
                return Err(format!(
                    "{}: MiniMax-H3 checkpoint paths do not apply to Qwen4-35B-A3B",
                    self.model
                ));
            }
        };
        Ok(())
    }

    /// Returns whether approximate FP8 KV cache storage is enabled.
    pub fn fp8_kv(&self) -> bool {
        self.fp8_kv.unwrap_or(false)
    }

    /// Sets the FP8 KV switch. Rejects combining it with DeepSeek or MiniMax-H3 settings.
    pub fn set_fp8_kv(&mut self, on: bool) -> Result<(), String> {
        match &self.backend {
            BackendOptions::Unspecified => {
                self.fp8_kv = Some(on);
                Ok(())
            }
            BackendOptions::DeepSeek(_) => {
                Err("fp8_kv cannot be combined with DeepSeek's settings".into())
            }
            BackendOptions::MinimaxH3(_) => {
                Err("fp8_kv cannot be combined with MiniMax-H3 paths".into())
            }
        }
    }

    /// Returns DeepSeek's settings, or None for another family.
    pub fn deepseek(&self) -> Option<&DeepSeekOptions> {
        match &self.backend {
            BackendOptions::DeepSeek(d) => Some(d),
            BackendOptions::Unspecified | BackendOptions::MinimaxH3(_) => None,
        }
    }

    /// Returns DeepSeek's settings to change. Settings not set yet become
    /// DeepSeek's.
    pub fn deepseek_mut(&mut self) -> Result<&mut DeepSeekOptions, String> {
        if self.fp8_kv.is_some() {
            return Err("DeepSeek's settings cannot be combined with fp8_kv".into());
        }
        if matches!(self.backend, BackendOptions::Unspecified) {
            self.backend = BackendOptions::DeepSeek(DeepSeekOptions::default());
        }
        match &mut self.backend {
            BackendOptions::DeepSeek(d) => Ok(d),
            BackendOptions::MinimaxH3(_) => {
                Err("DeepSeek's settings cannot be combined with MiniMax-H3 paths".into())
            }
            BackendOptions::Unspecified => unreachable!("set above"),
        }
    }

    /// Returns MiniMax-H3's settings, or None for another family.
    pub fn minimax_h3(&self) -> Option<&MinimaxH3Options> {
        match &self.backend {
            BackendOptions::MinimaxH3(h3) => Some(h3),
            BackendOptions::Unspecified | BackendOptions::DeepSeek(_) => None,
        }
    }

    /// Returns MiniMax-H3's settings to change. Settings not set yet become
    /// MiniMax-H3's.
    pub fn minimax_h3_mut(&mut self) -> Result<&mut MinimaxH3Options, String> {
        if self.fp8_kv.is_some() {
            return Err("MiniMax-H3 paths cannot be combined with fp8_kv".into());
        }
        if matches!(self.backend, BackendOptions::Unspecified) {
            self.backend = BackendOptions::MinimaxH3(MinimaxH3Options::default());
        }
        match &mut self.backend {
            BackendOptions::MinimaxH3(h3) => Ok(h3),
            BackendOptions::DeepSeek(_) => {
                Err("MiniMax-H3 paths cannot be combined with DeepSeek's settings".into())
            }
            BackendOptions::Unspecified => unreachable!("set above"),
        }
    }
}

/// The handle of a state that Model::state_new made. It stays valid until
/// Model::state_free frees the state.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateHandle(NonNull<RawState>);

/// The handle of a snapshot that the engine took or read. It stays valid
/// until Model::snapshot_free frees the snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotHandle(NonNull<RawSnapshot>);

/// Logits of one row or more, from a finished call or a snapshot. A call's
/// logits stay valid until the stream's next call, and a snapshot's until the
/// snapshot is freed.
#[derive(Clone, Copy, Debug)]
pub struct Logits(NonNull<f32>);

impl Logits {
    /// Returns the logits of row `row`, where each row holds `vocab` floats.
    ///
    /// # Safety
    ///
    /// The logits hold more than `row` rows of `vocab` floats.
    pub unsafe fn row(self, row: usize, vocab: usize) -> Logits {
        Logits(unsafe { self.0.add(row * vocab) })
    }

    /// Returns a copy of the first row's `vocab` floats.
    ///
    /// # Safety
    ///
    /// The logits hold a row of `vocab` floats.
    pub unsafe fn copy_row(self, vocab: usize) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(self.0.as_ptr(), vocab) }.to_vec()
    }
}

/// A registered model whose weights may still be unloaded. It stays on the
/// engine's thread.
pub struct Model {
    /// Registration metadata, populated once when the server owns a disk store.
    profile: std::cell::OnceCell<eremite_core::saved::Profile>,
    /// Registered runtime model handle on the engine thread.
    raw: ModelHandle,
    /// The checkpoint's directory.
    directory: String,
    /// Explicit safetensors files for multi-file models (MiniMax-H3-Image);
    /// empty for directory-indexed checkpoints.
    weight_files: Vec<String>,
    /// Optional auxiliary safetensors file to validate alongside a
    /// directory-indexed checkpoint for the Nemotron draft head.
    extra_weight_file: Option<String>,
    /// DeepSeek's optional GGUF expert file or shard.
    experts: Option<CString>,
    /// Whether the weight files passed validation.
    validated: std::cell::Cell<bool>,
}

/// The largest safetensors header that validate_weight_files reads. A larger
/// one is taken as damaged. The reason for this value is unknown.
const MAX_WEIGHT_HEADER_BYTES: u64 = 64 << 20;

/// Checks that every tensor in the safetensors file at `path` (or those listed
/// in `required_tensors` when non-empty) lies inside the file.
fn validate_safetensors_file(
    path: &std::path::Path,
    label: &str,
    required_tensors: &[&str],
) -> Result<(), String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("model weight shard {label} is unavailable: {e}"))?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    // A safetensors file starts with its header's length, 8 bytes.
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)
        .map_err(|e| format!("cannot read weight shard {label}: {e}"))?;
    let header = u64::from_le_bytes(prefix);
    if header > MAX_WEIGHT_HEADER_BYTES || header > size.saturating_sub(8) {
        return Err(format!("invalid weight header in {label}"));
    }
    let mut data = vec![0; header as usize];
    file.read_exact(&mut data)
        .map_err(|e| format!("cannot read weight header {label}: {e}"))?;
    let values: serde_json::Value =
        serde_json::from_slice(&data).map_err(|e| format!("invalid weight header {label}: {e}"))?;
    let owned: Vec<&str>;
    let tensors: &[&str] = if required_tensors.is_empty() {
        owned = values
            .as_object()
            .ok_or("weight header is not an object")?
            .keys()
            .filter(|key| key.as_str() != "__metadata__")
            .map(String::as_str)
            .collect();
        &owned
    } else {
        required_tensors
    };
    for &tensor in tensors {
        let offsets = values
            .get(tensor)
            .and_then(|v| v.get("data_offsets"))
            .and_then(serde_json::Value::as_array)
            .filter(|v| v.len() == 2)
            .ok_or_else(|| format!("missing weight {tensor} in {label}"))?;
        let start = offsets[0].as_u64().ok_or("invalid weight offset")?;
        let end = offsets[1].as_u64().ok_or("invalid weight offset")?;
        if start > end || end > size - header - 8 {
            return Err(format!("weight {tensor} extends past {label}"));
        }
    }
    Ok(())
}

/// Checks that every weight of the checkpoint in `directory` lies inside its
/// safetensors file: the files of model.safetensors.index.json's weight_map,
/// or model.safetensors alone. Also checks a configured DeepSeek GGUF override.
fn validate_weight_files(directory: &str, experts: Option<&CStr>) -> Result<(), String> {
    if let Some(experts) = experts {
        eremite_core::model::deepseek::validate_gguf_experts(experts)?;
    }
    let root = std::path::Path::new(directory);
    let index = root.join("model.safetensors.index.json");
    let bytes = if index.exists() {
        std::fs::read(&index).map_err(|e| format!("model weight index is unavailable: {e}"))?
    } else {
        b"null".to_vec()
    };
    let json: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid model weight index: {e}"))?;
    let mut files = std::collections::BTreeMap::<&str, Vec<&str>>::new();
    if json.is_null() {
        files.insert("model.safetensors", Vec::new());
    } else {
        let weights = json
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .filter(|m| !m.is_empty())
            .ok_or("model weight index has no weight_map")?;
        for (name, file) in weights {
            files
                .entry(file.as_str().ok_or("weight shard name is not text")?)
                .or_default()
                .push(name);
        }
    }
    for (name, tensors) in files {
        validate_safetensors_file(&root.join(name), name, &tensors)?;
    }
    Ok(())
}

impl Model {
    /// Registers the checkpoint's model with settings `o`: its metadata and
    /// its tokenizer, without its weights. None, with the reason in the log,
    /// for a checkpoint or settings the engine refuses.
    pub fn open(o: &Options) -> Option<Model> {
        let architecture = match Architecture::of(&o.model) {
            Ok(architecture) => architecture,
            Err(error) => {
                log(&error);
                return None;
            }
        };
        let mut o = o.clone();
        if let Err(error) = o.configure(architecture) {
            log(&error);
            return None;
        }
        let deepseek = o.deepseek().cloned().unwrap_or_default();
        let fp8_kv = o.fp8_kv();
        let minimax_h3 = o.minimax_h3().cloned().unwrap_or_default();
        let model = c_string(&o.model);
        let state_tag = o.state_tag.as_deref().map(c_string);
        let experts = deepseek.experts.as_deref().map(c_string);
        let text_encoder = minimax_h3.text_encoder.as_deref().map(c_string);
        let dit = minimax_h3.dit.as_deref().map(c_string);
        let vae = minimax_h3.vae.as_deref().map(c_string);
        let audio_vae = minimax_h3.audio_vae.as_deref().map(c_string);
        let lora = minimax_h3.lora.as_deref().map(c_string);
        let is_video = architecture == Architecture::MinimaxH3Video;
        let is_image = architecture == Architecture::MinimaxH3Image;
        let raw = RawConfig {
            abi: ABI,
            model: model.as_ptr(),
            ctx: o.ctx,
            lookup: o.lookup,
            memory_gb: o.memory_gb,
            state_tag: state_tag.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            deepseek: RawDeepSeekConfig {
                experts: experts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                // The engine's approximate substitution stays off: it is for
                // the engine's tests only.
                substitute: 0.0,
                draft: o.draft,
                ced: deepseek.ced,
                // Lossless optimizations are always enabled in the server.
                no_prefill_prune: 0,
                unpacked_state_rows: 0,
            },
            fp8_kv: fp8_kv.into(),
            minimax_h3: if is_image {
                RawMinimaxH3Config {
                    text_encoder: text_encoder.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    dit: dit.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    vae: vae.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                }
            } else {
                RawMinimaxH3Config {
                    text_encoder: ptr::null(),
                    dit: ptr::null(),
                    vae: ptr::null(),
                }
            },
            minimax_h3_video: if is_video {
                RawMinimaxH3VideoConfig {
                    text_encoder: text_encoder.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    dit: dit.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    vae: vae.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    audio_vae: audio_vae.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    lora: lora.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                    lora_strength: minimax_h3.lora_strength.unwrap_or(0.0),
                    default_steps: minimax_h3.steps.unwrap_or(0) as c_int,
                    shift_video: minimax_h3.shift_video.unwrap_or(0.0),
                    shift_audio: minimax_h3.shift_audio.unwrap_or(0.0),
                    variant: minimax_h3.variant.unwrap_or_default() as c_int,
                }
            } else {
                RawMinimaxH3VideoConfig {
                    text_encoder: ptr::null(),
                    dit: ptr::null(),
                    vae: ptr::null(),
                    audio_vae: ptr::null(),
                    lora: ptr::null(),
                    lora_strength: 0.0,
                    default_steps: 0,
                    shift_video: 0.0,
                    shift_audio: 0.0,
                    variant: 0,
                }
            },
        };
        let mut weight_files = Vec::new();
        if let Some(h3) = o.minimax_h3() {
            for path in [&h3.text_encoder, &h3.dit, &h3.vae, &h3.audio_vae, &h3.lora]
                .into_iter()
                .flatten()
            {
                weight_files.push(path.clone());
            }
        }
        let extra_weight_file = if o.draft > 0 {
            let file = match architecture {
                Architecture::NemotronTranscribe => Some("model-mtp-fp8.safetensors"),
                _ => None,
            };
            file.and_then(|name| {
                let path = std::path::Path::new(&o.model).join(name);
                path.exists().then(|| path.to_string_lossy().into_owned())
            })
        } else {
            None
        };
        // Safety: every non-null C string pointer in `raw` borrows a local `CString` above.
        let m = unsafe { ModelHandle::open(&raw) }?;
        Some(Model {
            raw: m,
            profile: std::cell::OnceCell::new(),
            directory: o.model.clone(),
            weight_files,
            extra_weight_file,
            experts,
            validated: std::cell::Cell::new(false),
        })
    }

    /// Loads the model's weights, or loads them again after they were given
    /// back. The first load checks the weight files first. After a load, the
    /// model runs admitted requests. Returns why the model did not load.
    pub fn load(&self) -> Result<(), String> {
        if !self.validated.get() {
            if self.weight_files.is_empty() {
                validate_weight_files(&self.directory, self.experts.as_deref())?;
            } else {
                for path in &self.weight_files {
                    validate_safetensors_file(std::path::Path::new(path), path, &[])?;
                }
            }
            if let Some(ref extra) = self.extra_weight_file {
                validate_safetensors_file(std::path::Path::new(extra), extra, &[])?;
            }
            self.validated.set(true);
        }
        if self.raw.load() {
            Ok(())
        } else {
            Err("the model could not be loaded".into())
        }
    }

    /// Returns whether the model is loaded and its weights are in memory.
    pub fn is_loaded(&self) -> bool {
        self.raw.is_loaded()
    }

    /// Sets whether the model runs admitted requests. While it does, its
    /// weights stay in memory.
    pub fn set_request_running(&self, active: bool) {
        self.raw.set_request_running(active);
    }

    /// Gives the model's expert cache and weights back to the system while
    /// the model runs no request. Its states stay, and the next load reads
    /// the weights again. Returns the bytes given back.
    pub fn unload(&self) -> u64 {
        self.raw.unload()
    }

    /// Returns how many rows of different states one decoding call takes at
    /// most.
    pub fn max_rows(&self) -> usize {
        self.raw.max_rows()
    }

    /// Gives memory back to other programs if they need it, while the model
    /// runs no request. Returns the model's expert cache slots after that, or
    /// 0 without a cache.
    pub fn run_idle_work(&self) -> i32 {
        self.raw.run_idle_work()
    }

    /// Returns the model's counters and the process's memory, as
    /// refresh_stats last read it.
    pub fn read_stats(&self) -> Stats {
        self.raw.read_stats()
    }

    /// Returns the experts that row `row` of the model's latest decoding pass
    /// chose in each layer with routed experts, layer by layer, `count` of
    /// them. With them, it returns where each one was: 0 in memory, 1 read
    /// ahead, 2 late, 3 substituted, 4 from the SSD. Returns None for a model
    /// without routed experts, when `count` is below the model's experts per
    /// row, and for a row that did not run every layer.
    pub fn read_routes(&self, row: usize, count: usize) -> Option<(Vec<u16>, Vec<u8>)> {
        self.raw.read_routes(row, count)
    }

    /// Returns how many drafts the model makes itself for one pass: the
    /// draft setting, at most its draft head's.
    pub fn drafts_per_pass(&self) -> usize {
        self.raw.drafts_per_pass()
    }

    /// Chooses how many proposals fit this request using the registered model's policy.
    pub(crate) fn next_draft_count(
        &self,
        choice: &mut DraftChoice,
        room: usize,
        sampler: &Sampler,
    ) -> usize {
        self.raw
            .next_draft_count_for_sampler(&mut choice.0, room, &sampler.0)
    }

    /// Returns how many rows one verify call takes at most: the token and its
    /// drafts.
    pub fn max_verify(&self) -> usize {
        self.raw.max_verify()
    }

    /// Returns the most rows that one prefill call takes, or None when one
    /// call takes the whole prompt, as it does for every family the engine
    /// runs.
    pub fn prefill_rows(&self) -> Option<usize> {
        None
    }

    /// Returns the number of floats in a row of logits: the vocabulary's size.
    pub fn vocab_size(&self) -> usize {
        self.raw.vocab_size()
    }

    /// Returns whether a token ends a reply. The loaded model knows its end
    /// token.
    pub fn is_stop_token(&self, token: i32) -> bool {
        self.raw.is_stop_token(token)
    }

    /// Returns whether the model is a decision model: it answers questions in
    /// one pass each, and keeps no states.
    pub fn is_decision_model(&self) -> bool {
        self.raw.is_decision_model()
    }

    /// Returns whether the model is an image generation model.
    pub fn is_image_model(&self) -> bool {
        self.raw.is_image_model()
    }

    /// Returns whether the model is a video generation model.
    pub fn is_video_model(&self) -> bool {
        self.raw.is_video_model()
    }

    /// Returns this model's video generation limits, or None when the model
    /// generates no videos.
    pub fn video_limits(&self) -> Option<VideoLimits> {
        self.raw.video_limits()
    }

    /// Returns this model's image generation limits, or None when the model
    /// generates no images.
    pub fn image_limits(&self) -> Option<ImageLimits> {
        self.raw.image_limits()
    }

    /// Returns the largest size of a `width` by `height` image's shape that
    /// the model generates: the size itself when it fits. Err holds why no
    /// size of that shape fits.
    pub fn fit_image_size(&self, width: i32, height: i32) -> Result<(i32, i32), String> {
        self.raw.fit_image_size(width, height)
    }

    /// Makes a new state, or returns None when its memory does not fit.
    pub fn state_new(&self) -> Option<StateHandle> {
        self.raw.state_new().map(StateHandle)
    }

    /// Frees a state that no call uses.
    pub fn state_free(&self, s: StateHandle) {
        // Safety: `StateHandle` is live, belongs to this model, and is unused.
        unsafe { self.raw.state_free(s.0) }
    }

    /// Returns the bytes that `s`, or a new state for None, takes when it
    /// holds `positions` positions.
    pub fn state_bytes(&self, s: Option<StateHandle>, positions: usize) -> u64 {
        // Safety: any `StateHandle` passed in is live and belongs to this model.
        unsafe { self.raw.state_bytes(s.map(|h| h.0), positions) }
    }

    /// Returns the extra bytes allocated when copying `positions` tokens from
    /// `src` into a new state that grows to `target_positions`.
    pub fn state_copy_bytes(
        &self,
        src: StateHandle,
        positions: usize,
        target_positions: usize,
    ) -> u64 {
        // Safety: `src` is a live state owned by this model.
        unsafe {
            self.raw
                .state_copy_bytes(src.0, positions, target_positions)
        }
    }

    /// Copies the rows of `src` before `positions` that later positions do
    /// not change into `dst`. `src` may be a running request's state.
    pub fn state_copy(&self, dst: StateHandle, src: StateHandle, positions: usize) {
        // Safety: `dst` and `src` are live states owned by this model.
        unsafe { self.raw.state_copy(dst.0, src.0, positions) }
    }

    /// Returns how many positions before a snapshot's position a state may
    /// continue at.
    pub fn rewind_margin(&self) -> usize {
        self.raw.rewind_margin()
    }

    /// Returns a snapshot of the rolling rows of `s` as they are at `pos`,
    /// with the logits that `pos`'s token is sampled from, if given.
    pub fn snapshot_take(
        &self,
        s: StateHandle,
        pos: usize,
        logits: Option<Logits>,
    ) -> SnapshotHandle {
        // Safety: `s` belongs to this model and optional `logits` covers one row.
        let x = unsafe { self.raw.snapshot_take(s.0, pos, logits.map(|lg| lg.0)) };
        SnapshotHandle(x.expect("the engine takes every snapshot asked for"))
    }

    /// Restores the rolling rows of snapshot `x` into `s`, which then
    /// continues at the snapshot's position.
    pub fn snapshot_restore(&self, s: StateHandle, x: SnapshotHandle) {
        // Safety: `s` and `x` are live and belong to this model.
        unsafe { self.raw.snapshot_restore(s.0, x.0) }
    }

    /// Frees a snapshot.
    pub fn snapshot_free(&self, x: SnapshotHandle) {
        // Safety: `x` belongs to this model and is freed once.
        unsafe { self.raw.snapshot_free(x.0) }
    }

    /// Returns the bytes that a snapshot takes, with its logits or without.
    pub fn snapshot_bytes(&self, with_logits: bool) -> u64 {
        self.raw.snapshot_bytes(with_logits)
    }

    /// Returns the logits that a snapshot keeps, if it keeps any.
    pub fn snapshot_logits(&self, x: SnapshotHandle) -> Option<Logits> {
        // Safety: `x` is live and belongs to this model.
        unsafe { self.raw.snapshot_logits(x.0) }.map(Logits)
    }

    /// Returns how many rows before position `k` a replay at `k` computes
    /// again, per layer on average. Returns None for a model that resumes
    /// only from snapshots.
    pub fn replay_rows(&self, k: usize) -> Option<usize> {
        self.raw.replay_rows(k)
    }

    /// Returns the first position that a replay at `k` computes again.
    pub fn replay_start(&self, k: usize) -> usize {
        self.raw.replay_start(k)
    }

    /// Sets the token history of `s` at `pos` from `tokens`, the tokens
    /// before `pos`, for a state that continues without a prefill.
    pub fn set_history(&self, s: StateHandle, tokens: &[i32], pos: usize) {
        // Safety: `s` is a live state belonging to this model.
        unsafe { self.raw.set_history(s.0, tokens, pos) }
    }

    /// Writes one part of a saved state into `fd`: the rows of `s` that
    /// positions from `from` on wrote, up to `to`. Returns the bytes written,
    /// or None when a write failed or a second stop request ended it. With
    /// `fd` -1, it writes nothing and returns the bytes it would write.
    pub fn state_write(&self, s: StateHandle, from: usize, to: usize, fd: c_int) -> Option<u64> {
        // Safety: `s` belongs to this model and holds at least `to` positions.
        unsafe { self.raw.state_write(s.0, from, to, fd) }
    }

    /// Fills `s`, a new state, with the rows before `positions` from a saved
    /// state's parts in `fds`, the first written first. Returns false when a
    /// part is short, damaged or of another shape; `s` is then of no use.
    pub fn state_read(&self, s: StateHandle, positions: usize, fds: &[c_int]) -> bool {
        // Safety: `s` is a live state belonging to this model.
        unsafe { self.raw.state_read(s.0, positions, fds) }
    }

    /// Like `state_read`, except rows before `keep` are already populated in `s`
    /// (for example via `state_copy` from an in-RAM prefix) and remain untouched
    /// while only `keep..positions` is read from `fds`.
    pub fn state_read_from(
        &self,
        s: StateHandle,
        keep: usize,
        positions: usize,
        fds: &[c_int],
    ) -> Result<(), eremite_core::engine::state_file::RowReadError> {
        // Safety: `s` belongs to this model and is populated up to `keep`.
        unsafe { self.raw.try_state_read_from(s.0, keep, positions, fds) }
    }

    /// Writes snapshot `x` without its logits into `fd`, or for None, the
    /// rolling rows of `s` as they are at its end, `pos`. Returns the bytes
    /// written, or None when a write failed.
    pub fn snapshot_write(
        &self,
        x: Option<SnapshotHandle>,
        s: StateHandle,
        pos: usize,
        fd: c_int,
    ) -> Option<u64> {
        // Safety: `s` and optional `x` belong to this model.
        unsafe { self.raw.snapshot_write(x.map(|h| h.0), s.0, pos, fd) }
    }

    /// Returns the snapshot that snapshot_write wrote into `fd`, or None when
    /// the file is short, damaged or of another shape.
    pub fn snapshot_read(&self, fd: c_int) -> Option<SnapshotHandle> {
        self.raw.snapshot_read(fd).map(SnapshotHandle)
    }

    /// Engine-format query retained for native callers. Contains no weights or counts.
    pub fn state_identity(&self) -> [u8; 32] {
        self.raw.state_identity()
    }
    /// Whether this engine can regenerate a rolling snapshot from persisted rows.
    pub fn supports_replay(&self) -> bool {
        self.raw.supports_replay()
    }

    /// Only the actual mapping and storage layout govern reuse within the user's tag.
    pub fn register_cache(&self, id: &str, o: &Options) -> &eremite_core::saved::Profile {
        self.profile.get_or_init(|| {
            let layout = self.raw.saved_layout();
            let token_map = if layout.version > 0 {
                self.tokenizer().0.mapping()
            } else {
                [0; 32]
            };
            o.saved_profile(id, layout, token_map)
        })
    }
    /// Only workers with an initialized store can write a state.
    pub fn cache_profile(&self) -> &eremite_core::saved::Profile {
        self.profile.get().expect("cache registered before writing")
    }

    /// Returns a token sampled from one row of logits.
    pub fn sample(&self, logits: Logits, sampler: &mut Sampler) -> i32 {
        // Safety: `logits` points to one live vocabulary row from this model.
        unsafe { self.raw.sample(logits.0, &mut sampler.0) }
    }

    /// Decodes a prompt's media files, in the prompt's order, for this
    /// model's encoder. Returns why a file cannot be decoded.
    pub fn open_media(&self, media: &[Vec<u8>]) -> Result<Media, String> {
        self.raw.open_media(media).map(Media)
    }

    /// Returns whether this model supports CTC word-level audio timestamp
    /// alignment.
    pub fn can_align_audio(&self) -> bool {
        self.raw.can_align_audio()
    }

    /// Aligns UTF-8 `transcript` against encoded `audio` bytes using the
    /// model's CTC timestamp head.
    pub fn align_audio(&self, audio: &[u8], transcript: &str) -> Result<AudioAlignment, String> {
        let (raw_words, duration) = self.raw.align_audio(audio, transcript)?;
        let mut words = Vec::with_capacity(raw_words.len());
        let max_len = c_int::try_from(transcript.len()).unwrap_or(c_int::MAX);
        for item in raw_words {
            let byte_start = item.byte_start.max(0) as usize;
            let byte_end = item.byte_end.max(item.byte_start).min(max_len) as usize;
            if byte_start < byte_end
                && transcript.is_char_boundary(byte_start)
                && transcript.is_char_boundary(byte_end)
            {
                words.push(AudioWord {
                    byte_start,
                    byte_end,
                    start: item.start,
                    end: item.end,
                });
            }
        }
        Ok(AudioAlignment { words, duration })
    }

    /// Returns the model's tokenizer.
    pub fn tokenizer(&self) -> Tokenizer {
        Tokenizer(self.raw.tokenizer())
    }
}

/// A checkpoint's tokenizer. It lives as long as the process, and any thread
/// may use it.
#[derive(Clone, Copy)]
pub struct Tokenizer(
    /// Shared process-lifetime reference to the internally locked tokenizer.
    &'static CoreTokenizer,
);

impl Tokenizer {
    /// Opens the tokenizer of the checkpoint in `dir` without its model, for
    /// the tests. `image` is the spelling of its model's image token, if it
    /// has one. A tokenizer that the engine cannot run ends the process with
    /// a message.
    #[cfg(test)]
    pub fn open(dir: &str, image: Option<&str>) -> Tokenizer {
        Tokenizer(Box::leak(Box::new(CoreTokenizer::open(dir, image))))
    }

    /// Opens a synthetic byte-level BPE tokenizer containing all 256 single
    /// bytes (ids 0..=255) plus `added` tokens (`(spelling, id, special)`),
    /// for self-contained tests that do not need a checkpoint on disk.
    #[cfg(test)]
    pub fn open_synthetic(
        name: &str,
        added: &[(&str, i32, bool)],
        image: Option<&str>,
    ) -> Tokenizer {
        let dir = TestDir::new(name);
        let mut vocab = serde_json::Map::new();
        let mut extra = 0u32;
        for byte in 0u32..=255 {
            let keep = (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174;
            let codepoint = if keep {
                byte
            } else {
                let cp = 256 + extra;
                extra += 1;
                cp
            };
            let ch = char::from_u32(codepoint).expect("valid GPT-2 byte-level char");
            vocab.insert(ch.to_string(), serde_json::json!(byte));
        }
        let added_tokens: Vec<serde_json::Value> = added
            .iter()
            .map(|&(content, id, special)| {
                serde_json::json!({
                    "id": id,
                    "content": content,
                    "special": special,
                })
            })
            .collect();
        let document = serde_json::json!({
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": "\\s+|\\S+"},
                        "behavior": "Isolated",
                        "invert": false,
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false,
                    },
                ],
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": [],
            },
        });
        std::fs::write(
            dir.0.join("tokenizer.json"),
            serde_json::to_vec(&document).expect("synthetic tokenizer serializes"),
        )
        .expect("write synthetic tokenizer");
        Tokenizer::open(dir.0.to_str().expect("UTF-8 test dir"), image)
    }

    /// Returns the token ids of `text` under `mode`.
    fn tokenize_in_mode(&self, text: &[u8], mode: TokenizeMode) -> Vec<i32> {
        // A token holds one byte at least, and the tokenizer may add one
        // token before the text and one after it.
        let cap = text.len().checked_add(2).expect("prompt length overflow");
        let mut out = vec![0i32; cap];
        let n = self.0.encode_slice(text, mode, &mut out);
        out.truncate(n.max(0) as usize);
        out
    }

    /// Returns the token ids of `text` as ordinary text, without recognizing
    /// added-token spellings.
    pub fn tokenize_text(&self, text: &[u8]) -> Vec<i32> {
        self.tokenize_in_mode(text, TokenizeMode::Text)
    }

    /// Returns the token ids of `text`, in which the added tokens' spellings
    /// are those tokens.
    pub fn tokenize(&self, text: &str) -> Vec<i32> {
        self.tokenize_in_mode(text.as_bytes(), TokenizeMode::Added)
    }

    /// Returns the token ids of a rendered prompt: the added tokens'
    /// spellings are those tokens, and the byte 0xFF is an image's place.
    pub fn tokenize_prompt(&self, prompt: &[u8]) -> Vec<i32> {
        self.tokenize_in_mode(prompt, TokenizeMode::Prompt)
    }

    /// Returns the token ids of `prompt`, encoding each byte range in
    /// `special_ranges` with added-token lookup and every other byte range as
    /// ordinary text. `special_ranges` must be sorted and non-overlapping.
    pub fn tokenize_spans(
        &self,
        prompt: &[u8],
        special_ranges: &[std::ops::Range<usize>],
    ) -> Vec<i32> {
        let mut tokens = Vec::with_capacity(prompt.len() / 2 + special_ranges.len());
        let mut at = 0usize;
        for range in special_ranges {
            let start = range.start.max(at).min(prompt.len());
            let end = range.end.max(start).min(prompt.len());
            if start > at {
                tokens.extend(self.tokenize_text(&prompt[at..start]));
            }
            let special = &prompt[start..end];
            if !special.is_empty() {
                if let Some(id) = self.0.find_added(special) {
                    tokens.push(id);
                } else {
                    tokens.extend(self.tokenize_in_mode(special, TokenizeMode::Added));
                }
            }
            at = end;
        }
        if at < prompt.len() {
            tokens.extend(self.tokenize_text(&prompt[at..]));
        }
        tokens
    }

    /// Returns the id of the added token spelled `text`, if there is one.
    pub fn find_added_token(&self, text: &str) -> Option<i32> {
        self.0.find_added(text.as_bytes())
    }

    /// Returns whether a token is one of the tokenizer's added tokens.
    pub fn is_added(&self, id: i32) -> bool {
        self.0.token_kind(id) != TokenKind::Regular
    }

    /// Returns whether a token is one of the tokenizer's added tokens that
    /// tokenizer.json marks special.
    pub fn is_special(&self, id: i32) -> bool {
        self.0.token_kind(id) == TokenKind::Special
    }

    /// Returns a token's bytes, or none for an unknown id.
    pub fn token_bytes(&self, id: i32) -> &'static [u8] {
        self.0.token_bytes(id)
    }
}

/// How a model picks a token from a row of logits.
pub struct Sampler(
    /// Owned runtime sampler handle.
    SamplerHandle,
);

impl Sampler {
    /// Returns a sampler, or None for settings the engine refuses. A
    /// temperature of 0 is greedy, top_k 0 takes every token, and no seed
    /// gives a random one.
    pub fn new(temperature: f64, top_p: f64, top_k: u32, seed: Option<u64>) -> Option<Sampler> {
        SamplerHandle::new(temperature, top_p, top_k, seed).map(Sampler)
    }

    /// Configures `min_p`, `presence_penalty`, and `repetition_penalty`.
    /// Returns false when any parameter is outside its allowed range.
    pub fn set_penalties(
        &mut self,
        min_p: f64,
        presence_penalty: f64,
        repetition_penalty: f64,
    ) -> bool {
        self.0
            .set_penalties(min_p, presence_penalty, repetition_penalty)
    }

    /// Records prompt token identifiers for repetition-penalty tracking.
    pub fn note_prompt(&mut self, tokens: &[i32]) {
        self.0.note_prompt(tokens);
    }

    /// Records one generated token identifier for presence and repetition penalties.
    pub fn note_token(&mut self, token: i32) {
        self.0.note_token(token);
    }
}

/// The tokenizer as deepseek-recipe's stream processor reads it: a token's text
/// is its bytes, and the special tokens are the tokenizer's added tokens.
impl StreamTokenizer for Tokenizer {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.is_special_token(id) {
                continue;
            }
            bytes.extend_from_slice(self.token_bytes(id as i32));
        }
        // An unfinished character at the end becomes U+FFFD, so the processor
        // waits for the token that finishes it.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(self.tokenize(text).len())
    }

    fn is_special_token(&self, id: u32) -> bool {
        self.is_added(id as i32)
    }
}

/// Context-copy proposals: drafts copied from where the context's last tokens
/// appeared before.
pub struct Lookup(ContextLookup);

impl Lookup {
    /// Returns a lookup for `capacity` tokens, or None if it cannot hold that
    /// many.
    pub fn new(capacity: usize) -> Option<Lookup> {
        ContextLookup::new(capacity).map(Lookup)
    }

    /// Creates a lookup with the model's verification policy for a fresh request.
    pub(crate) fn for_model(capacity: usize, model: &Model) -> Option<Lookup> {
        ContextLookup::with_window(capacity, model.raw.lookup_window()).map(Lookup)
    }

    /// Appends `tokens` to the context. Returns false when the lookup is full.
    pub fn append(&mut self, tokens: &[i32]) -> bool {
        self.0.append(tokens)
    }

    /// Returns the next position in committed history.
    pub(crate) fn position(&self) -> usize {
        self.0.position()
    }

    /// Writes up to `max` context matches into the caller's buffer.
    pub fn propose(&self, max: usize, drafts: &mut [i32]) -> usize {
        let limit = c_int::try_from(max.min(drafts.len())).unwrap_or(c_int::MAX);
        let proposal = self.0.propose(limit);
        let tokens = proposal.as_slice();
        drafts[..tokens.len()].copy_from_slice(tokens);
        tokens.len()
    }

    /// Chooses the continuation and limits the work of this verification pass.
    pub(crate) fn propose_for_pass(&mut self, max: usize) -> ContextDraft {
        self.0
            .propose_for_pass(c_int::try_from(max).unwrap_or(c_int::MAX))
    }

    /// Records the accepted prefix for one context match.
    pub fn record_verification(&mut self, offered: usize, accepted: usize) {
        if let (Ok(offered), Ok(accepted)) = (c_int::try_from(offered), c_int::try_from(accepted)) {
            self.0.record_verification(offered, accepted);
        }
    }
}

/// How many of the draft head's drafts each pass of one request runs: the
/// count with the most expected tokens per second, from the drafts kept and
/// the times of earlier passes. The tokens do not depend on it.
pub struct DraftChoice(
    /// Owned adaptive speculative draft-count policy.
    CoreDraftChoice,
);

impl DraftChoice {
    /// Returns a choice with no passes recorded.
    pub fn new() -> DraftChoice {
        DraftChoice(CoreDraftChoice::new())
    }

    /// Returns how many drafts the next pass runs, 0 to `most`.
    pub fn next_count(&mut self, most: usize) -> usize {
        let limit = c_int::try_from(most).unwrap_or(c_int::MAX);
        self.0.next_count(limit).max(0) as usize
    }

    /// Records a pass with `count` drafts that kept the first `kept` of them
    /// and took `seconds`, with no other call beside it.
    pub fn record_pass(&mut self, count: usize, kept: usize, seconds: f64) {
        if let (Ok(count), Ok(kept)) = (c_int::try_from(count), c_int::try_from(kept)) {
            self.0.record_pass(count, kept, seconds);
        }
    }
}

impl Default for DraftChoice {
    fn default() -> DraftChoice {
        DraftChoice::new()
    }
}

/// A prompt's decoded media. Dropping it closes them and gives their memory
/// back.
pub struct Media(
    /// Owned runtime media handle.
    MediaHandle,
);

/// Why the media's spans could not be put in a prompt.
#[derive(Debug, PartialEq, Eq)]
pub enum ExpandError {
    /// The prompt has another number of image places than there are media.
    PlacesAndMediaDiffer,
    /// With the spans, the prompt has this many tokens, more than allowed.
    TooLong(usize),
}

impl Media {
    /// Returns the prompt with each image place replaced by its image's span,
    /// at most `max` tokens.
    pub fn expand(&mut self, prompt: &[i32], max: usize) -> Result<Vec<i32>, ExpandError> {
        let mut out = vec![0i32; max];
        let Some(n) = self.0.expand(prompt, &mut out) else {
            return Err(ExpandError::PlacesAndMediaDiffer);
        };
        if n > max {
            return Err(ExpandError::TooLong(n));
        }
        out.truncate(n);
        Ok(out)
    }

    /// Encodes the media at positions from `from` on, for the next prefill.
    /// Returns how many it encoded, or why the encoder does not fit.
    pub fn encode(&mut self, from: usize) -> Result<usize, String> {
        self.0.encode(from).ok_or_else(|| {
            "the global model-memory budget cannot fit the media encoder and its workspace".into()
        })
    }
}

/// One transcript word aligned to an audio clip by the CTC timestamp head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioWord {
    /// Start byte offset (inclusive) of this word in the input transcript.
    pub byte_start: usize,
    /// End byte offset (exclusive) of this word in the input transcript.
    pub byte_end: usize,
    /// Aligned word start time in seconds within `[0, duration]`.
    pub start: f64,
    /// Aligned word end time in seconds within `[start, duration]`.
    pub end: f64,
}

/// Result of aligning a transcript against an audio recording.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioAlignment {
    /// Aligned words in temporal order referencing byte spans in the transcript.
    pub words: Vec<AudioWord>,
    /// Decoded audio duration in seconds.
    pub duration: f64,
}

/// Running stage of an image generation call (EREMITE_IMAGE_STAGE_*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageStage {
    /// No image call is running.
    None = 0,
    /// The prompt encoder runs over text and reference media tokens.
    Prefill = 1,
    /// The denoiser and image decoder generate pixels.
    Generating = 2,
}

impl ImageStage {
    /// Converts a raw C stage code from `Stats::image_stage`.
    pub fn from_raw(raw: c_int) -> ImageStage {
        match raw {
            1 => ImageStage::Prefill,
            2 => ImageStage::Generating,
            _ => ImageStage::None,
        }
    }
}

/// Output bytes and per-stage measurements from one image generation call.
#[derive(Clone, Debug)]
pub struct ImageCallOutput {
    /// Encoded PNG, JPEG or WebP image bytes.
    pub bytes: Vec<u8>,
    /// Encoded prompt tokens processed by the text encoder, including
    /// reference image tokens.
    pub prompt_tokens: usize,
    /// Seconds spent in the prompt encoder stage.
    pub prefill_seconds: f64,
    /// Seconds spent denoising, decoding and encoding the output image.
    pub image_seconds: f64,
}

/// Encoded image output format for image generation models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    /// Lossless PNG encoding (EREMITE_IMAGE_PNG).
    Png = 0,
    /// Lossy JPEG encoding (EREMITE_IMAGE_JPEG).
    Jpeg = 1,
    /// Lossy WebP encoding (EREMITE_IMAGE_WEBP).
    Webp = 2,
}

impl ImageFormat {
    /// Returns the format's name in OpenAI's output_format: png, jpeg or webp.
    pub fn name(self) -> &'static str {
        match self {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpeg",
            ImageFormat::Webp => "webp",
        }
    }
}

/// The background of an image generation model's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageBackground {
    /// The model's own background, which is opaque
    /// (EREMITE_IMAGE_BACKGROUND_AUTO).
    Auto = 0,
    /// An opaque background (EREMITE_IMAGE_BACKGROUND_OPAQUE).
    Opaque = 1,
    /// A transparent background, made from a flat key-colored one
    /// (EREMITE_IMAGE_BACKGROUND_TRANSPARENT).
    Transparent = 2,
}

impl ImageBackground {
    /// Returns the background's name in OpenAI's response: transparent, or
    /// opaque for auto and opaque.
    pub fn response_name(self) -> &'static str {
        match self {
            ImageBackground::Transparent => "transparent",
            ImageBackground::Auto | ImageBackground::Opaque => "opaque",
        }
    }
}

/// Scalar parameters of one image generation or editing call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageCallParams {
    /// Exact requested output width in pixels.
    pub width: i32,
    /// Exact requested output height in pixels.
    pub height: i32,
    /// Minimum generation canvas area in pixels; 0 uses the model default.
    pub min_generation_area: i32,
    /// Encoded output image format.
    pub format: ImageFormat,
    /// JPEG or WebP quality in 0..=100; PNG ignores it.
    pub quality: i32,
    /// Output background.
    pub background: ImageBackground,
    /// Deterministic RNG seed for initial latent noise.
    pub seed: u64,
    /// Partial images to send while the image generates; 0 sends none.
    pub partial_images: usize,
}

/// Error returned when an image generation call fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageError {
    /// Human-readable error message from the engine.
    pub message: String,
    /// True when the client supplied invalid inputs (HTTP 400); false for
    /// runtime, memory or cancellation errors.
    pub invalid_input: bool,
}

/// Owned prompt C string and reference image bytes kept alive across an
/// asynchronous image stream call.
pub struct ImageInputs {
    /// NUL-terminated UTF-8 prompt passed to C.
    prompt: CString,
    /// Reference image byte buffers pointed into by `raw_refs`.
    _references: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors whose address stays stable across moves.
    raw_refs: Box<[RawImageInput]>,
    /// An edit's mask bytes, pointed into by `raw_mask`.
    _mask: Option<Vec<u8>>,
    /// The mask's C descriptor, with null data for no mask.
    raw_mask: RawImageInput,
    /// Receives the calls' partial images, boxed again so that C holds a
    /// thin pointer to it; None when the calls ask for none.
    partial_receiver: Option<Box<PartialImageReceiver>>,
}

impl ImageInputs {
    /// Packages `prompt`, `references`, an edit's `mask` and the receiver of
    /// partial images into stable memory for C FFI.
    pub fn new(
        prompt: &str,
        references: Vec<Vec<u8>>,
        mask: Option<Vec<u8>>,
        partial_receiver: Option<PartialImageReceiver>,
    ) -> ImageInputs {
        let raw_refs: Vec<RawImageInput> = references
            .iter()
            .map(|bytes| RawImageInput {
                data: bytes.as_ptr(),
                len: bytes.len(),
            })
            .collect();
        let raw_mask = RawImageInput {
            data: mask.as_ref().map_or(ptr::null(), |bytes| bytes.as_ptr()),
            len: mask.as_ref().map_or(0, Vec::len),
        };
        ImageInputs {
            prompt: c_string(prompt),
            _references: references,
            raw_refs: raw_refs.into_boxed_slice(),
            _mask: mask,
            raw_mask,
            partial_receiver: partial_receiver.map(Box::new),
        }
    }
}

/// Running stage of a video generation call (EREMITE_VIDEO_STAGE_*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoStage {
    /// No video call is running.
    None = 0,
    /// The prompt encoder runs over text and reference media tokens.
    Prefill = 1,
    /// Conditioning VAEs, DiT denoiser, Video/Audio VAEs and MP4 muxer run.
    Generating = 2,
}

impl VideoStage {
    /// Converts a raw C stage code from `Stats::video_stage`.
    pub fn from_raw(raw: c_int) -> VideoStage {
        match raw {
            1 => VideoStage::Prefill,
            2 => VideoStage::Generating,
            _ => VideoStage::None,
        }
    }
}

/// Output MP4 bytes, actual geometry and per-stage timings from one video call.
#[derive(Clone, Debug)]
pub struct VideoCallOutput {
    /// Encoded H.264/AAC MP4 bytes.
    pub bytes: Vec<u8>,
    /// Actual generated video width in pixels.
    pub width: i32,
    /// Actual generated video height in pixels.
    pub height: i32,
    /// Actual generated video frame count.
    pub frames: i32,
    /// Actual generated video frame rate in frames per second.
    pub fps: i32,
    /// Encoded prompt tokens processed by the text encoder, including
    /// reference media tokens.
    pub prompt_tokens: usize,
    /// Seconds spent in the prompt encoder stage.
    pub prefill_seconds: f64,
    /// Seconds spent denoising, VAE decoding and MP4 muxing.
    pub video_seconds: f64,
}

/// Scalar parameters of one audio-video generation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoCallParams {
    /// Requested output width in pixels; 0 adapts or uses the default.
    pub width: i32,
    /// Requested output height in pixels; 0 adapts or uses the default.
    pub height: i32,
    /// Requested duration in whole seconds; 0 uses frames or the default.
    pub seconds: i32,
    /// Requested frame count; 0 uses seconds or the default.
    pub frames: i32,
    /// Requested denoising step count; 0 uses the model's default.
    pub steps: i32,
    /// Video flow-matching shift override; 0.0 uses the model's default.
    pub shift_video: f64,
    /// Audio flow-matching shift override; 0.0 uses the model's default.
    pub shift_audio: f64,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// True in REF2VA to size reference images to a 2048 short edge.
    pub ref_image_max: bool,
}

/// Error returned when a video generation call fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoError {
    /// Human-readable error message from the engine.
    pub message: String,
    /// True when the client supplied invalid inputs (HTTP 400); false for
    /// runtime, memory or cancellation errors.
    pub invalid_input: bool,
}

/// Owned prompt C string and encoded conditioning media kept alive across an
/// asynchronous video stream call.
pub struct VideoInputs {
    /// NUL-terminated UTF-8 prompt passed to C.
    prompt: CString,
    /// Optional FL2VA first keyframe bytes pointed into by `raw_first_frame`.
    _first_frame: Option<Vec<u8>>,
    /// C descriptor for `first_frame`.
    raw_first_frame: RawVideoMediaInput,
    /// Optional FL2VA last keyframe bytes pointed into by `raw_last_frame`.
    _last_frame: Option<Vec<u8>>,
    /// C descriptor for `last_frame`.
    raw_last_frame: RawVideoMediaInput,
    /// REF2VA reference image buffers pointed into by `raw_ref_images`.
    _ref_images: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors for `ref_images`.
    raw_ref_images: Box<[RawVideoMediaInput]>,
    /// REF2VA reference video buffers pointed into by `raw_ref_videos`.
    _ref_videos: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors for `ref_videos`.
    raw_ref_videos: Box<[RawVideoMediaInput]>,
    /// Optional explicit soundtracks paired with `ref_videos`.
    _ref_video_audios: Vec<Option<Vec<u8>>>,
    /// Heap-allocated C descriptors for `ref_video_audios`.
    raw_ref_video_audios: Box<[RawVideoMediaInput]>,
    /// REF2VA standalone reference audio buffers pointed into by
    /// `raw_ref_audios`.
    _ref_audios: Vec<Vec<u8>>,
    /// Heap-allocated C descriptors for `ref_audios`.
    raw_ref_audios: Box<[RawVideoMediaInput]>,
}

/// Builds a C media descriptor for an optional owned byte vector.
fn media_input_from_opt(bytes: &Option<Vec<u8>>) -> RawVideoMediaInput {
    RawVideoMediaInput {
        data: bytes.as_ref().map_or(ptr::null(), |b| b.as_ptr()),
        len: bytes.as_ref().map_or(0, Vec::len),
    }
}

/// Builds a boxed slice of C media descriptors from owned byte vectors.
fn media_inputs_from_vec(items: &[Vec<u8>]) -> Box<[RawVideoMediaInput]> {
    items
        .iter()
        .map(|b| RawVideoMediaInput {
            data: b.as_ptr(),
            len: b.len(),
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

impl VideoInputs {
    /// Packages prompt and conditioning media into stable heap memory for C FFI.
    pub fn new(
        prompt: &str,
        first_frame: Option<Vec<u8>>,
        last_frame: Option<Vec<u8>>,
        ref_images: Vec<Vec<u8>>,
        ref_videos: Vec<Vec<u8>>,
        mut ref_video_audios: Vec<Option<Vec<u8>>>,
        ref_audios: Vec<Vec<u8>>,
    ) -> VideoInputs {
        ref_video_audios.resize(ref_videos.len(), None);
        let raw_first_frame = media_input_from_opt(&first_frame);
        let raw_last_frame = media_input_from_opt(&last_frame);
        let raw_ref_images = media_inputs_from_vec(&ref_images);
        let raw_ref_videos = media_inputs_from_vec(&ref_videos);
        let raw_ref_video_audios = ref_video_audios
            .iter()
            .map(media_input_from_opt)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let raw_ref_audios = media_inputs_from_vec(&ref_audios);
        VideoInputs {
            prompt: c_string(prompt),
            _first_frame: first_frame,
            raw_first_frame,
            _last_frame: last_frame,
            raw_last_frame,
            _ref_images: ref_images,
            raw_ref_images,
            _ref_videos: ref_videos,
            raw_ref_videos,
            _ref_video_audios: ref_video_audios,
            raw_ref_video_audios,
            _ref_audios: ref_audios,
            raw_ref_audios,
        }
    }
}

/// One model's calls, one after another, on their own stack and working
/// buffers (eremite_stream). The calls of several streams run at the same
/// time. A posted call runs when run_streams advances its stream. What the
/// call was given must stay valid until it finishes.
pub struct Stream(
    /// Owned runtime stream handle.
    StreamHandle,
);

impl Stream {
    /// Makes a stream for `model`'s calls.
    pub fn new(model: &Model) -> Stream {
        Stream(model.raw.new_stream())
    }

    /// Posts the prefill of a prompt's `tokens` from position `from` on, in
    /// `s`. Without `replay`, `s` holds every position before `from`. With
    /// it, `s` holds only the rows that Model::state_copy copies, and the
    /// prefill computes the rest again. With `capture`, the prefill also takes
    /// a snapshot at that position, from `from` on and before the prompt's
    /// end. `media` gives the encoded media of the prompt's images.
    pub fn prefill(
        &self,
        s: StateHandle,
        tokens: &[i32],
        from: usize,
        replay: bool,
        capture: Option<usize>,
        media: Option<&Media>,
    ) {
        // Safety: caller keeps `s`, `tokens`, and `media` alive until the call completes.
        unsafe {
            self.0
                .prefill(s.0, tokens, from, replay, capture, media.map(|m| &m.0));
        }
    }

    /// Posts one decoding call: for each state, its token at its position.
    pub fn decode_rows(&self, states: &[StateHandle], tokens: &[i32], pos: &[i32]) {
        // Safety: `StateHandle` is `#[repr(transparent)]` over `NonNull<RawState>`, and caller
        // keeps every state alive until the call completes.
        unsafe {
            let handles = std::slice::from_raw_parts(
                states.as_ptr().cast::<NonNull<RawState>>(),
                states.len(),
            );
            self.0.decode_rows(handles, tokens, pos);
        }
    }

    /// Posts one verify call in `s`: the token `rows[0]` at `pos` and its
    /// drafts in the other rows, decoded together and sampled with
    /// `sampler`. Without `proposed`, the model's draft head fills the other
    /// rows; with it, they hold the caller's proposals.
    pub fn verify(
        &self,
        s: StateHandle,
        rows: &mut [i32],
        proposed: bool,
        pos: usize,
        sampler: &mut Sampler,
    ) {
        // SAFETY: The caller keeps all arguments live until the posted call completes.
        unsafe { self.0.verify(s.0, rows, proposed, pos, &mut sampler.0) }
    }

    /// Posts model-generated proposals with the request's measured acceptance and timing.
    pub(crate) fn verify_with_choice(
        &self,
        state: StateHandle,
        rows: &mut [i32],
        pos: usize,
        sampler: &mut Sampler,
        choice: &DraftChoice,
    ) {
        // SAFETY: The call owns the state, rows and sampler until it finishes.
        unsafe {
            self.0
                .verify_with_choice(state.0, rows, false, pos, &mut sampler.0, &choice.0)
        }
    }

    /// Returns how many proposals the model verified in its latest call.
    pub(crate) fn verified_drafts(&self) -> usize {
        self.0.verified_drafts()
    }

    /// Posts one pass of a decision model: `tokens`, a state's first
    /// `state_tokens` tokens and questions after it that end at
    /// `question_ends`. The pass reads the logit of token `ids[i]` at row
    /// `rows[i]` for each i. `media` gives its encoded images, whose spans
    /// the tokens hold.
    pub fn decide(
        &self,
        tokens: &[i32],
        state_tokens: usize,
        question_ends: &[i32],
        rows: &[i32],
        ids: &[i32],
        media: Option<&Media>,
    ) {
        // Safety: caller keeps all slices and `media` alive until the call completes.
        unsafe {
            self.0.decide(
                tokens,
                state_tokens,
                question_ends,
                rows,
                ids,
                media.map(|m| &m.0),
            );
        }
    }

    /// Returns a copy of the finished decision pass's `count` logits, or None
    /// when the pass did not fit in memory.
    pub fn copy_decision_logits(&self, count: usize) -> Option<Vec<f32>> {
        let logits = self.logits()?;
        Some(unsafe { std::slice::from_raw_parts(logits.0.as_ptr(), count) }.to_vec())
    }

    /// Posts one image generation or editing call on this stream. `inputs`
    /// must remain alive until the call finishes.
    pub fn generate_image(&self, inputs: &ImageInputs, params: ImageCallParams) {
        let ref_count = c_int::try_from(inputs.raw_refs.len()).expect("image ref count fits");
        let partial_images = c_int::try_from(params.partial_images).expect("partial count fits");
        let req = RawImageRequest {
            prompt: inputs.prompt.as_ptr(),
            width: params.width as c_int,
            height: params.height as c_int,
            min_generation_area: params.min_generation_area as c_int,
            format: params.format as c_int,
            quality: params.quality as c_int,
            background: params.background as c_int,
            seed: params.seed,
            refs: if inputs.raw_refs.is_empty() {
                ptr::null()
            } else {
                inputs.raw_refs.as_ptr()
            },
            ref_count,
            mask: inputs.raw_mask,
            partial_images,
            on_partial_image: inputs
                .partial_receiver
                .is_some()
                .then_some(receive_partial_image as PartialImageFn),
            partial_image_context: inputs
                .partial_receiver
                .as_deref()
                .map_or(ptr::null_mut(), |receiver| {
                    receiver as *const PartialImageReceiver as *mut c_void
                }),
        };
        // Safety: caller keeps `inputs` alive until the stream call completes.
        unsafe { self.0.generate_image(&req) }
    }

    /// Requests cooperative cancellation of the call running on this stream at
    /// its next layer boundary.
    pub fn cancel(&self) {
        self.0.cancel();
    }

    /// Takes the finished image call's encoded bytes and timings, or its error.
    pub fn take_image_result(&self) -> Result<ImageCallOutput, ImageError> {
        self.0
            .take_image_result()
            .map(|out| ImageCallOutput {
                bytes: out.bytes,
                prompt_tokens: out.prompt_tokens,
                prefill_seconds: out.prefill_seconds,
                image_seconds: out.image_seconds,
            })
            .map_err(|err| ImageError {
                message: err.message,
                invalid_input: err.invalid_input,
            })
    }

    /// Posts one audio-video generation call on this stream. `inputs` must
    /// remain alive until the call finishes.
    pub fn generate_video(&self, inputs: &VideoInputs, params: VideoCallParams) {
        let ref_image_count =
            c_int::try_from(inputs.raw_ref_images.len()).expect("video ref image count fits");
        let ref_video_count =
            c_int::try_from(inputs.raw_ref_videos.len()).expect("video ref video count fits");
        let ref_audio_count =
            c_int::try_from(inputs.raw_ref_audios.len()).expect("video ref audio count fits");
        let req = RawVideoRequest {
            prompt: inputs.prompt.as_ptr(),
            width: params.width as c_int,
            height: params.height as c_int,
            seconds: params.seconds as c_int,
            frames: params.frames as c_int,
            steps: params.steps as c_int,
            shift_video: params.shift_video,
            shift_audio: params.shift_audio,
            seed: params.seed,
            first_frame: inputs.raw_first_frame,
            last_frame: inputs.raw_last_frame,
            ref_images: if inputs.raw_ref_images.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_images.as_ptr()
            },
            ref_image_count,
            ref_videos: if inputs.raw_ref_videos.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_videos.as_ptr()
            },
            ref_video_audios: if inputs.raw_ref_video_audios.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_video_audios.as_ptr()
            },
            ref_video_count,
            ref_audios: if inputs.raw_ref_audios.is_empty() {
                ptr::null()
            } else {
                inputs.raw_ref_audios.as_ptr()
            },
            ref_audio_count,
            ref_image_max: params.ref_image_max.into(),
        };
        // Safety: caller keeps `inputs` alive until the stream call completes.
        unsafe { self.0.generate_video(&req) }
    }

    /// Takes the finished video call's encoded MP4 bytes and timings, or its
    /// error.
    pub fn take_video_result(&self) -> Result<VideoCallOutput, VideoError> {
        self.0
            .take_video_result()
            .map(|out| VideoCallOutput {
                bytes: out.bytes,
                width: out.width,
                height: out.height,
                frames: out.frames,
                fps: out.fps,
                prompt_tokens: out.prompt_tokens,
                prefill_seconds: out.prefill_seconds,
                video_seconds: out.video_seconds,
            })
            .map_err(|err| VideoError {
                message: err.message,
                invalid_input: err.invalid_input,
            })
    }

    /// Returns the finished verify call's next token, and how many of its
    /// drafts it kept.
    pub fn next_token(&self) -> (i32, usize) {
        self.0.next_token()
    }

    /// Returns the finished call's logits, or None when the call did not fit
    /// in memory.
    pub fn logits(&self) -> Option<Logits> {
        self.0.logits().map(Logits)
    }

    /// Returns the snapshot that the finished prefill captured, if it took
    /// one.
    pub fn captured_snapshot(&self) -> Option<SnapshotHandle> {
        self.0.captured_snapshot().map(SnapshotHandle)
    }

    /// Returns what the finished prefill ran.
    pub fn prefill_info(&self) -> PrefillInfo {
        self.0.prefill_info()
    }

    /// Sets the prompt position at which a running prefill yields for an SSD
    /// checkpoint, or disables mid-call checkpoint yields when None.
    pub fn set_checkpoint_after(&self, pos: Option<usize>) {
        self.0.set_checkpoint_after(pos);
    }

    /// Returns the highest prompt position completed across all layers on this
    /// stream.
    pub fn prefill_completed(&self) -> usize {
        self.0.prefill_completed()
    }

    /// Returns the elapsed prefill wall seconds when the latest all-layer chunk
    /// completed on this stream.
    pub fn prefill_completed_seconds(&self) -> f64 {
        self.0.prefill_completed_seconds()
    }

    /// Returns whether this stream is yielded at a completed chunk waiting for
    /// an SSD checkpoint.
    pub fn checkpoint_pending(&self) -> bool {
        self.0.checkpoint_pending()
    }

    /// Resumes a checkpoint-paused stream and sets its next checkpoint target.
    pub fn ack_checkpoint(&self, next_pos: Option<usize>) {
        self.0.ack_checkpoint(next_pos);
    }
}

/// Advances the streams until a call finishes, and returns that stream's
/// index. Returns None when no stream has a call posted, and when wake asks
/// it to return.
pub fn run_streams(streams: &[&Stream]) -> Option<usize> {
    let handles: Vec<&StreamHandle> = streams.iter().map(|x| &x.0).collect();
    runtime_run_streams(&handles)
}

#[cfg(test)]
pub(crate) use tests::TestDir;

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder for one test. It is removed when the test ends.
    pub(crate) struct TestDir(
        /// The path owned by this test.
        pub(crate) std::path::PathBuf,
    );

    impl TestDir {
        /// Makes an empty folder named after `name` and the process.
        pub(crate) fn new(name: &str) -> TestDir {
            let dir =
                std::env::temp_dir().join(format!("eremite-engine-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            TestDir(dir)
        }

        /// Returns the folder's path as text.
        fn path(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_checkpoint_s_family_comes_from_its_model_type() {
        let dir = TestDir::new("family");
        let config = dir.0.join("config.json");
        let error = Architecture::of(dir.path()).unwrap_err();
        assert!(error.starts_with("cannot read"), "{error}");
        std::fs::write(&config, r#"{"model_type": "deepseek_v41"}"#).unwrap();
        assert_eq!(Architecture::of(dir.path()), Ok(Architecture::DeepSeek));
        std::fs::write(&config, r#"{"model_type": "qwen4_moe"}"#).unwrap();
        assert_eq!(Architecture::of(dir.path()), Ok(Architecture::Qwen4));
        std::fs::write(&config, r#"{"model_type": "nemo_speechlm"}"#).unwrap();
        assert_eq!(
            Architecture::of(dir.path()),
            Ok(Architecture::NemotronTranscribe)
        );
        std::fs::write(
            &config,
            r#"{"model_type": "lfm3_vl", "d1_attention": "set"}"#,
        )
        .unwrap();
        assert_eq!(Architecture::of(dir.path()), Ok(Architecture::D1));
        std::fs::write(&config, r#"{"model_type": "lfm3_vl"}"#).unwrap();
        assert!(
            Architecture::of(dir.path()).is_err(),
            "an LFM3-VL checkpoint without d1's layout"
        );
        std::fs::write(&config, r#"{"model_type": "llama"}"#).unwrap();
        let error = Architecture::of(dir.path()).unwrap_err();
        assert!(
            error.ends_with("model_type llama is not one this server runs"),
            "{error}"
        );
        std::fs::write(&config, "{}").unwrap();
        let error = Architecture::of(dir.path()).unwrap_err();
        assert!(error.ends_with("no model_type"), "{error}");
        std::fs::write(&config, "{").unwrap();
        assert!(Architecture::of(dir.path()).is_err(), "not JSON");
        std::fs::remove_file(&config).unwrap();
        let index = dir.0.join("model_index.json");
        std::fs::write(&index, r#"{"_class_name": "MiniMaxH3ImagePipeline"}"#).unwrap();
        assert_eq!(
            Architecture::of(dir.path()),
            Ok(Architecture::MinimaxH3Image)
        );
        for class in ["MiniMaxH3ModularPipeline", "MiniMaxH3Pipeline"] {
            std::fs::write(&index, format!(r#"{{"_class_name": "{class}"}}"#)).unwrap();
            assert_eq!(
                Architecture::of(dir.path()),
                Ok(Architecture::MinimaxH3Video)
            );
        }
    }

    #[test]
    fn a_video_model_requires_paths_and_rejects_drafts_lookup_and_wrong_family() {
        let mut options = Options::default();
        assert!(options.configure(Architecture::MinimaxH3Video).is_err());
        let h3 = options.minimax_h3_mut().unwrap();
        h3.text_encoder = Some("/m/te.safetensors".into());
        h3.dit = Some("/m/dit.safetensors".into());
        h3.vae = Some("/m/vvae.safetensors".into());
        assert!(
            options.configure(Architecture::MinimaxH3Video).is_err(),
            "audio_vae is required"
        );
        options.minimax_h3_mut().unwrap().audio_vae = Some("/m/avae.safetensors".into());
        options.minimax_h3_mut().unwrap().lora = Some("/m/lora.safetensors".into());
        options.minimax_h3_mut().unwrap().steps = Some(4);
        options.minimax_h3_mut().unwrap().variant = Some(VideoVariant::Ref2va);
        options.configure(Architecture::MinimaxH3Video).unwrap();

        assert!(
            options
                .clone()
                .configure(Architecture::MinimaxH3Image)
                .is_err(),
            "video-only fields must not apply to image models"
        );
        assert!(options.clone().configure(Architecture::DeepSeek).is_err());
        assert!(options.clone().configure(Architecture::D1).is_err());
        for change in [
            |o: &mut Options| o.draft = 1,
            |o: &mut Options| o.lookup = 3,
        ] {
            let mut bad = options.clone();
            change(&mut bad);
            assert!(bad.configure(Architecture::MinimaxH3Video).is_err());
        }
    }

    #[test]
    fn an_image_model_requires_paths_and_rejects_drafts_lookup_and_deepseek_settings() {
        let mut options = Options::default();
        assert!(options.configure(Architecture::MinimaxH3Image).is_err());
        let h3 = options.minimax_h3_mut().unwrap();
        h3.text_encoder = Some("/m/te.safetensors".into());
        h3.dit = Some("/m/dit.safetensors".into());
        h3.vae = Some("/m/vae.safetensors".into());
        options.configure(Architecture::MinimaxH3Image).unwrap();
        assert!(options.minimax_h3().is_some());
        assert!(options.deepseek().is_none());

        for change in [
            |o: &mut Options| o.draft = 1,
            |o: &mut Options| o.lookup = 3,
        ] {
            let mut bad = options.clone();
            change(&mut bad);
            assert!(bad.configure(Architecture::MinimaxH3Image).is_err());
        }
        let mut wrong_family = options.clone();
        assert!(wrong_family.configure(Architecture::DeepSeek).is_err());
        assert!(wrong_family.configure(Architecture::D1).is_err());
    }

    #[test]
    fn a_decision_model_takes_no_drafts_lookup_or_deepseek_settings() {
        let mut options = Options::default();
        options.configure(Architecture::D1).unwrap();
        assert_eq!(options.backend, BackendOptions::Unspecified);
        for change in [
            |o: &mut Options| o.draft = 1,
            |o: &mut Options| o.lookup = 3,
            |o: &mut Options| o.deepseek_mut().unwrap().ced = 512,
        ] {
            let mut options = Options::default();
            change(&mut options);
            assert!(options.configure(Architecture::D1).is_err(), "{options:?}");
        }
    }

    #[test]
    fn nemotron_transcribe_rejects_other_family_settings() {
        let mut options = Options {
            ctx: 65_536,
            memory_gb: 5.0,
            ..Default::default()
        };
        options.configure(Architecture::NemotronTranscribe).unwrap();
        assert_eq!(options.backend, BackendOptions::Unspecified);

        let mut ds = Options::default();
        ds.deepseek_mut().unwrap().ced = 512;
        assert!(ds.configure(Architecture::NemotronTranscribe).is_err());

        let mut h3 = Options::default();
        h3.minimax_h3_mut().unwrap().dit = Some("/m/dit.safetensors".into());
        assert!(h3.configure(Architecture::NemotronTranscribe).is_err());
    }

    #[test]
    fn qwen4_allows_drafts_lookup_fp8_kv_and_rejects_other_family_settings() {
        let mut options = Options {
            draft: 8,
            lookup: 15,
            ..Default::default()
        };
        options.configure(Architecture::Qwen4).unwrap();
        assert_eq!(options.backend, BackendOptions::Unspecified);
        assert!(!options.fp8_kv());

        let mut fp8 = Options::default();
        fp8.set_fp8_kv(true).unwrap();
        fp8.configure(Architecture::Qwen4).unwrap();
        assert!(fp8.fp8_kv());
        for arch in [
            Architecture::DeepSeek,
            Architecture::D1,
            Architecture::MinimaxH3Image,
            Architecture::MinimaxH3Video,
            Architecture::NemotronTranscribe,
        ] {
            assert!(fp8.clone().configure(arch).is_err(), "{arch:?}");
        }
        assert!(fp8.deepseek_mut().is_err());
        assert!(fp8.minimax_h3_mut().is_err());

        let mut ds = Options::default();
        ds.deepseek_mut().unwrap().ced = 512;
        assert!(ds.set_fp8_kv(true).is_err());
        assert!(ds.configure(Architecture::Qwen4).is_err());

        let mut h3 = Options::default();
        h3.minimax_h3_mut().unwrap().dit = Some("/m/dit.safetensors".into());
        assert!(h3.set_fp8_kv(true).is_err());
        assert!(h3.configure(Architecture::Qwen4).is_err());
    }

    #[test]
    fn deepseek_settings_are_kept_when_the_family_is_deepseek() {
        let mut options = Options::default();
        assert_eq!(options.deepseek(), None, "no family's settings yet");
        options.deepseek_mut().unwrap().ced = 512;
        options.configure(Architecture::DeepSeek).unwrap();
        assert_eq!(options.deepseek().map(|d| d.ced), Some(512));
        let mut unset = Options::default();
        unset.configure(Architecture::DeepSeek).unwrap();
        assert_eq!(unset.deepseek(), Some(&DeepSeekOptions::default()));
    }

    /// Writes a safetensors file `name` in `dir`: its header's length, the
    /// header `header`, then `data_bytes` bytes of data.
    fn write_safetensors(dir: &TestDir, name: &str, header: &str, data_bytes: usize) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + data_bytes, 0);
        std::fs::write(dir.0.join(name), bytes).unwrap();
    }

    /// A missing or broken override must fail before inference enters the raw loader.
    #[test]
    fn reject_invalid_gguf_before_loading_the_model() {
        let dir = TestDir::new("gguf-weights");
        let header = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        write_safetensors(&dir, "model.safetensors", header, 4);
        let shard = dir.0.join("experts.gguf");
        let path = c_string(shard.to_str().unwrap());
        let check = || validate_weight_files(dir.path(), Some(&path));
        assert!(check().unwrap_err().contains("experts.gguf"));
        std::fs::write(&shard, b"GGUF").unwrap();
        assert!(check().unwrap_err().contains("truncated"));
        // A valid, empty GGUF header has no routed matrices.
        let mut empty = b"GGUF".to_vec();
        empty.extend(3u32.to_le_bytes());
        empty.extend(0u64.to_le_bytes());
        empty.extend(0u64.to_le_bytes());
        std::fs::write(&shard, empty).unwrap();
        assert!(check().unwrap_err().contains("blk.0.ffn_gate_exps.weight"));
        assert_eq!(validate_weight_files(dir.path(), None), Ok(()));
    }

    #[test]
    fn every_weight_must_lie_inside_its_file() {
        let dir = TestDir::new("weights");
        let error = validate_weight_files(dir.path(), None).unwrap_err();
        assert!(
            error.contains("model.safetensors is unavailable"),
            "{error}"
        );
        let header = r#"{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}"#;
        write_safetensors(&dir, "model.safetensors", header, 8);
        assert_eq!(validate_weight_files(dir.path(), None), Ok(()));
        write_safetensors(&dir, "model.safetensors", header, 4);
        let error = validate_weight_files(dir.path(), None).unwrap_err();
        assert_eq!(error, "weight w extends past model.safetensors");
        std::fs::write(dir.0.join("model.safetensors"), 1u64.to_le_bytes()).unwrap();
        let error = validate_weight_files(dir.path(), None).unwrap_err();
        assert_eq!(error, "invalid weight header in model.safetensors");
        // With an index, each shard holds the weights the index names.
        write_safetensors(&dir, "part.safetensors", header, 8);
        let index = r#"{"weight_map": {"w": "part.safetensors", "v": "part.safetensors"}}"#;
        std::fs::write(dir.0.join("model.safetensors.index.json"), index).unwrap();
        let error = validate_weight_files(dir.path(), None).unwrap_err();
        assert_eq!(error, "missing weight v in part.safetensors");
        let index = r#"{"weight_map": {"w": "part.safetensors"}}"#;
        std::fs::write(dir.0.join("model.safetensors.index.json"), index).unwrap();
        assert_eq!(validate_weight_files(dir.path(), None), Ok(()));
    }

    /// The test reads the tokenizer of the checkpoint that EREMITE_CHECKPOINT
    /// names. Without it, the test returns at once without checking.
    #[test]
    fn the_stream_processor_reads_tokens_as_their_bytes() {
        let Ok(dir) = std::env::var("EREMITE_CHECKPOINT") else {
            return;
        };
        let tokenizer = Tokenizer::open(&dir, Some("<｜deepseek_image｜>"));
        let image = tokenizer.find_added_token("<｜deepseek_image｜>").unwrap();
        let mut ids: Vec<u32> = tokenizer
            .tokenize("Hello")
            .iter()
            .map(|&t| t as u32)
            .collect();
        ids.push(image as u32);
        assert!(tokenizer.is_special_token(image as u32));
        assert_eq!(tokenizer.decode_ids(&ids, true), Ok("Hello".into()));
        assert_eq!(
            tokenizer.decode_ids(&ids, false),
            Ok("Hello<｜deepseek_image｜>".into())
        );
        assert_eq!(
            tokenizer.count_tokens("Hello, world"),
            Some(tokenizer.tokenize("Hello, world").len())
        );
    }

    #[test]
    fn a_lookup_proposes_what_followed_the_last_tokens_before() {
        // A match needs the last 12 tokens.
        let repeated: Vec<i32> = (1..=12).collect();
        let mut lookup = Lookup::new(32).expect("a lookup for 32 tokens");
        assert!(lookup.append(&repeated));
        assert!(lookup.append(&[100, 101, 102]));
        let mut drafts = [0; 4];
        assert_eq!(lookup.propose(3, &mut drafts), 0, "no earlier match yet");
        assert!(lookup.append(&repeated));
        let count = lookup.propose(3, &mut drafts);
        assert_eq!(&drafts[..count], &[100, 101, 102], "what followed 1 to 12");
        lookup.record_verification(count, 2);
        assert!(!lookup.append(&[1; 6]), "33 tokens do not fit");
    }

    /// An exact continuation grows the stream's verification width independently of sampling.
    #[test]
    fn lookup_for_pass_doubles_rows_on_a_continuing_copy() {
        let mut lookup = Lookup(ContextLookup::with_window(80, Some(Default::default())).unwrap());
        let text: Vec<i32> = (1..=48).collect();
        assert!(lookup.append(&text));
        assert!(lookup.append(&text[..12]));
        assert_eq!(lookup.propose_for_pass(15).as_slice(), &[13]);
        assert!(lookup.append(&[13, 14]));
        lookup.record_verification(1, 1);
        assert_eq!(lookup.propose_for_pass(15).as_slice(), &[15, 16, 17]);
        lookup.record_verification(3, 3);
        assert!(lookup.append(&text[14..18]));
        assert_eq!(lookup.propose_for_pass(15).as_slice(), &text[18..25]);
        lookup.record_verification(7, 7);
        assert!(lookup.append(&text[18..26]));
        assert_eq!(lookup.propose_for_pass(15).as_slice(), &text[26..41]);
        lookup.record_verification(15, 0);
        assert_eq!(lookup.propose_for_pass(15).count, 1);
    }

    #[test]
    fn the_draft_choice_stays_within_its_most() {
        let mut choice = DraftChoice::new();
        for most in 0..4 {
            assert!(choice.next_count(most) <= most);
        }
        for _ in 0..8 {
            choice.record_pass(2, 2, 0.05);
        }
        assert!(choice.next_count(2) <= 2);
    }

    #[test]
    fn a_model_stays_on_its_thread() {
        // Resolves to the first impl unless T is Send; then both impls apply
        // and the call is ambiguous, which fails to compile.
        trait NotSend<Marker> {
            fn check() {}
        }
        impl<T: ?Sized> NotSend<()> for T {}
        struct SendMarker;
        impl<T: ?Sized + Send> NotSend<SendMarker> for T {}
        let _ = <Model as NotSend<_>>::check;

        // The same for Sync.
        trait NotSync<Marker> {
            fn check() {}
        }
        impl<T: ?Sized> NotSync<()> for T {}
        struct SyncMarker;
        impl<T: ?Sized + Sync> NotSync<SyncMarker> for T {}
        let _ = <Model as NotSync<_>>::check;
    }
}
