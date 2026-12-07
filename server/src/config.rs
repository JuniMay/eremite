//! The server's settings, from two JSON files. The settings file holds the
//! server-wide settings. The models file beside it holds the list of the
//! models that the server serves, each with its own options.

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

use crate::engine;
use crate::ui::terminal::ThemeChoice;

/// The most tokens that a context holds. A model also takes at most its own
/// context.
const MAX_CONTEXT_TOKENS: i32 = 1 << 20;
/// Default token spacing between periodic interval snapshots when enabled.
const DEFAULT_SNAPSHOT_INTERVAL: usize = 8192;
/// The fewest decoder tokens that a bounded replay (ced) computes again.
/// The reason for this value is unknown.
const MIN_CED_TOKENS: i32 = 128;
/// The most GiB that a memory budget takes. The reason for this value is
/// unknown.
const MAX_MEMORY_GIB: f64 = 1024.0;
/// The fewest GiB that the reserve takes. The reason for this value is unknown.
const MIN_RESERVE_GIB: f64 = 2.0;
/// The most GiB that saved states may take on the SSD. The reason for this
/// value is unknown.
const MAX_STATE_DISK_GIB: f64 = 65536.0;
/// The most requests, states or tokens that a count setting takes. The reason
/// for this value is unknown.
const MAX_COUNT: f64 = 65536.0;
/// The most seconds that a time setting takes. The reason for this value is
/// unknown.
const MAX_SECONDS: f64 = 1e6;
/// The most context-copy proposals of one pass: a verify pass takes its token
/// and up to 15 more rows. A model's lookup gives up to this many unless its
/// entry says otherwise.
const MOST_LOOKUP_PROPOSALS: i32 = 15;
/// The most draft-head proposals per pass that DeepSeek V4.1 supports.
const MAX_DEEPSEEK_DRAFTS: usize = 5;
/// The most draft-head proposals per pass that Inkling-2-Mini supports.
const MAX_INKLING2_DRAFTS: usize = 7;
/// The most draft-head proposals per pass that Nemotron-3.5-Transcribe supports.
const MAX_NEMOTRON_DRAFTS: usize = 8;
/// The most draft-head proposals per pass that Qwen4-35B-A3B supports.
const MAX_QWEN4_DRAFTS: usize = 8;
/// Default context capacity in tokens for Nemotron-3.5-Transcribe when `ctx`
/// is omitted (matches the checkpoint's trained context size, fitting 1-hour
/// recordings plus transcripts).
const DEFAULT_NEMOTRON_CONTEXT_TOKENS: i32 = 65_536;
/// Keys of a model entry that belong only to DeepSeek models.
const DEEPSEEK_ONLY_KEYS: [&str; 2] = ["experts", "ced"];
/// Keys of a model entry that belong only to FP8-KV families (Inkling-2-Mini and Qwen4-35B-A3B).
const FP8_KV_KEYS: [&str; 1] = ["fp8_kv"];

/// One model's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    /// The name that requests give in `model`; None: the family's default name.
    pub id: Option<String>,
    /// The engine's options for the model.
    pub engine: engine::Options,
    /// The seconds without requests before the model's weights and experts
    /// unload, 0 for never; None: the server-wide setting.
    pub idle_unload: Option<f64>,
    /// The most states of the model that the state cache keeps.
    pub max_cached_states: usize,
    /// Whether the model takes a prompt-end snapshot after every prefill;
    /// None: the server-wide setting.
    pub snapshot_prefill: Option<bool>,
    /// Positions between periodic interval snapshots, or None inside Some for
    /// off; outer None: the server-wide setting.
    pub snapshot_interval: Option<Option<usize>>,
    /// An image model's output width and height for text-to-image requests
    /// whose size is auto; None: the model's own default.
    pub default_size: Option<(i32, i32)>,
    /// The keys that the model's entry gives, in the file's order.
    pub keys: Vec<String>,
}

/// The keys of a model's entry that only a model that generates text takes.
const GENERATING_KEYS: [&str; 9] = [
    "experts",
    "ced",
    "fp8_kv",
    "draft",
    "lookup",
    "max_cached_states",
    "snapshot_prefill",
    "snapshot_interval",
    "state_tag",
];

/// The keys of a model's entry that only an image generation model takes.
pub const IMAGE_KEYS: [&str; 4] = ["text_encoder", "dit", "vae", "default_size"];

/// The keys of a model's entry that only a video generation model takes.
pub const VIDEO_ONLY_KEYS: [&str; 7] = [
    "audio_vae",
    "lora",
    "lora_strength",
    "steps",
    "shift_video",
    "shift_audio",
    "variant",
];

/// The keys of a model's entry that apply to image or video models only.
pub const MEDIA_MODEL_KEYS: [&str; 11] = [
    "text_encoder",
    "dit",
    "vae",
    "default_size",
    "audio_vae",
    "lora",
    "lora_strength",
    "steps",
    "shift_video",
    "shift_audio",
    "variant",
];

/// The keys that every model's entry takes.
const COMMON_MODEL_KEYS: [&str; 5] = ["model", "id", "ctx", "memory", "idle_unload"];

/// Returns the keys that the entry of a model of `family` takes: those that
/// every model's entry takes, then its family's own.
pub fn list_model_keys(family: engine::Architecture) -> Vec<&'static str> {
    use engine::Architecture as Family;
    let generating_without = |left_out: &[&str]| -> Vec<&'static str> {
        GENERATING_KEYS
            .iter()
            .filter(|key| !left_out.contains(key))
            .copied()
            .collect()
    };
    let own = match family {
        Family::DeepSeek => generating_without(&FP8_KV_KEYS),
        Family::Inkling2 | Family::Qwen4 => generating_without(&DEEPSEEK_ONLY_KEYS),
        Family::NemotronTranscribe => {
            generating_without(&[DEEPSEEK_ONLY_KEYS.as_slice(), &FP8_KV_KEYS].concat())
        }
        Family::D1 => Vec::new(),
        Family::MinimaxH3Image => IMAGE_KEYS.to_vec(),
        Family::MinimaxH3Video => IMAGE_KEYS
            .iter()
            .filter(|key| **key != "default_size")
            .chain(&VIDEO_ONLY_KEYS)
            .copied()
            .collect(),
    };
    COMMON_MODEL_KEYS.iter().copied().chain(own).collect()
}

/// Returns the most draft-head proposals per pass supported by `family`, or 0
/// when the family has no draft head.
pub fn max_drafts_for_family(family: engine::Architecture) -> usize {
    match family {
        engine::Architecture::DeepSeek => MAX_DEEPSEEK_DRAFTS,
        engine::Architecture::Inkling2 => MAX_INKLING2_DRAFTS,
        engine::Architecture::Qwen4 => MAX_QWEN4_DRAFTS,
        engine::Architecture::NemotronTranscribe => MAX_NEMOTRON_DRAFTS,
        engine::Architecture::D1
        | engine::Architecture::MinimaxH3Image
        | engine::Architecture::MinimaxH3Video => 0,
    }
}

impl ModelConfig {
    /// Fits the settings to a model of `family`, as the fit of its kind does,
    /// and refuses image and video settings for a model that generates text.
    /// `read_context` reads a decision model's context from its checkpoint.
    /// Returns the message about the first setting that does not fit.
    pub fn fit_family(
        &mut self,
        family: engine::Architecture,
        read_context: impl FnOnce() -> Result<i32, String>,
    ) -> Result<(), String> {
        use engine::Architecture as Family;
        match family {
            Family::D1 => self.fit_decision_model(read_context()?),
            Family::MinimaxH3Image => self.fit_image_model(),
            Family::MinimaxH3Video => self.fit_video_model(),
            Family::NemotronTranscribe => self.fit_nemotron_model(),
            Family::DeepSeek | Family::Inkling2 | Family::Qwen4 => match self
                .keys
                .iter()
                .find(|key| MEDIA_MODEL_KEYS.contains(&key.as_str()))
            {
                Some(key) => Err(format!(
                    "{}: {key} is a setting of an image or video model",
                    self.engine.model
                )),
                None => Ok(()),
            },
        }
    }

    /// Creates the settings of the model in the directory `model`. The context
    /// holds the most tokens, the context lookup gives up to the most
    /// proposals per pass, and the state cache keeps up to 256 of its states.
    /// No other option is set.
    pub fn new(model: &str) -> ModelConfig {
        ModelConfig {
            id: None,
            engine: engine::Options {
                model: model.into(),
                ctx: MAX_CONTEXT_TOKENS,
                lookup: MOST_LOOKUP_PROPOSALS,
                ..Default::default()
            },
            idle_unload: None,
            max_cached_states: 256,
            snapshot_prefill: None,
            snapshot_interval: None,
            default_size: None,
            keys: Vec::new(),
        }
    }

    /// Fits the settings to a decision model whose checkpoint holds `context`
    /// tokens in one pass. A decision model generates no text, so its entry
    /// takes none of the keys that only such a model takes, and it looks up
    /// no proposals. Its context is `context`, or the entry's smaller ctx.
    /// Returns the message about the first setting that does not fit.
    pub fn fit_decision_model(&mut self, context: i32) -> Result<(), String> {
        let model = &self.engine.model;
        if let Some(key) = self.keys.iter().find(|key| {
            GENERATING_KEYS.contains(&key.as_str()) || MEDIA_MODEL_KEYS.contains(&key.as_str())
        }) {
            return Err(format!(
                "{model}: {key} is not a setting of a decision model"
            ));
        }
        if !self.keys.iter().any(|key| key == "ctx") {
            self.engine.ctx = context;
        } else if self.engine.ctx > context {
            return Err(format!(
                "{model}: ctx {} is more than the model's context of {context} tokens",
                self.engine.ctx
            ));
        }
        self.engine.lookup = 0;
        Ok(())
    }

    /// Fits the settings to an image generation model. Rejects
    /// text-generation-only and video-only keys, requires `text_encoder`,
    /// `dit` and `vae`, leaves an omitted `ctx` as 0 so the engine uses the
    /// model's prompt limit, and disables context lookup.
    pub fn fit_image_model(&mut self) -> Result<(), String> {
        let model = &self.engine.model;
        if let Some(key) = self.keys.iter().find(|key| {
            GENERATING_KEYS.contains(&key.as_str()) || VIDEO_ONLY_KEYS.contains(&key.as_str())
        }) {
            return Err(format!("{model}: {key} is not a setting of an image model"));
        }
        if !self.keys.iter().any(|key| key == "ctx") {
            self.engine.ctx = 0;
        }
        let h3 = self.engine.minimax_h3();
        if h3.is_none_or(|o| o.text_encoder.is_none() || o.dit.is_none() || o.vae.is_none()) {
            return Err(format!(
                "{model}: an image model requires text_encoder, dit and vae paths"
            ));
        }
        self.engine.lookup = 0;
        Ok(())
    }

    /// Fits the settings to a video generation model. Rejects
    /// text-generation-only and image-only keys, requires `text_encoder`,
    /// `dit`, `vae` and `audio_vae`, leaves an omitted `ctx` as 0 so the
    /// engine uses the model's prompt limit, and disables context lookup.
    pub fn fit_video_model(&mut self) -> Result<(), String> {
        let model = &self.engine.model;
        if let Some(key) = self
            .keys
            .iter()
            .find(|key| GENERATING_KEYS.contains(&key.as_str()) || key.as_str() == "default_size")
        {
            return Err(format!("{model}: {key} is not a setting of a video model"));
        }
        if !self.keys.iter().any(|key| key == "ctx") {
            self.engine.ctx = 0;
        }
        let h3 = self.engine.minimax_h3();
        if h3.is_none_or(|o| {
            o.text_encoder.is_none() || o.dit.is_none() || o.vae.is_none() || o.audio_vae.is_none()
        }) {
            return Err(format!(
                "{model}: a video model requires text_encoder, dit, vae and audio_vae paths"
            ));
        }
        self.engine.lookup = 0;
        Ok(())
    }

    /// Fits the settings to a Nemotron-3.5-Transcribe audio model. Rejects
    /// DeepSeek-only, FP8-KV and image/video-only keys, defaults an omitted
    /// `ctx` to 65,536 tokens, and disables context lookup unless explicitly
    /// set.
    pub fn fit_nemotron_model(&mut self) -> Result<(), String> {
        let model = &self.engine.model;
        if let Some(key) = self.keys.iter().find(|key| {
            DEEPSEEK_ONLY_KEYS.contains(&key.as_str())
                || FP8_KV_KEYS.contains(&key.as_str())
                || MEDIA_MODEL_KEYS.contains(&key.as_str())
        }) {
            return Err(format!(
                "{model}: {key} is not a setting of a Nemotron-3.5-Transcribe model"
            ));
        }
        if !self.keys.iter().any(|key| key == "ctx") {
            self.engine.ctx = DEFAULT_NEMOTRON_CONTEXT_TOKENS;
        }
        if !self.keys.iter().any(|key| key == "lookup") {
            self.engine.lookup = 0;
        }
        Ok(())
    }

    /// Sets the option `name`, a key of the model's entry in the configuration
    /// file, to `value`. Returns the option's message when the name or the
    /// value is invalid.
    pub fn set(&mut self, name: &str, value: &Value) -> Result<(), String> {
        let options = &mut self.engine;
        let integer = || {
            value
                .as_i64()
                .filter(|integer| i32::try_from(*integer).is_ok())
                .map(|integer| integer as i32)
                .ok_or(format!("{name} takes an integer"))
        };
        let switch = || value.as_bool().ok_or(format!("{name} takes true or false"));
        let text = || {
            value
                .as_str()
                .filter(|text| !text.is_empty())
                .map(String::from)
                .ok_or(format!("{name} takes a nonempty string"))
        };
        match name {
            "model" => options.model = text()?,
            "id" => self.id = Some(text()?),
            "experts" => options.deepseek_mut()?.experts = Some(text()?),
            "state_tag" => options.state_tag = Some(text()?),
            "text_encoder" => options.minimax_h3_mut()?.text_encoder = Some(text()?),
            "dit" => options.minimax_h3_mut()?.dit = Some(text()?),
            "vae" => options.minimax_h3_mut()?.vae = Some(text()?),
            "audio_vae" => options.minimax_h3_mut()?.audio_vae = Some(text()?),
            "lora" => options.minimax_h3_mut()?.lora = Some(text()?),
            "lora_strength" => {
                let s = value
                    .as_f64()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .ok_or("lora_strength takes a positive number")?;
                options.minimax_h3_mut()?.lora_strength = Some(s as f32);
            }
            "steps" => {
                let n = integer()?;
                if n < 1 {
                    return Err("steps takes a positive integer".into());
                }
                options.minimax_h3_mut()?.steps = Some(n);
            }
            "shift_video" => {
                let s = value
                    .as_f64()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .ok_or("shift_video takes a positive number")?;
                options.minimax_h3_mut()?.shift_video = Some(s);
            }
            "shift_audio" => {
                let s = value
                    .as_f64()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .ok_or("shift_audio takes a positive number")?;
                options.minimax_h3_mut()?.shift_audio = Some(s);
            }
            "variant" => {
                let v = match value.as_str() {
                    Some("fl2va") => engine::VideoVariant::Fl2va,
                    Some("ref2va") => engine::VideoVariant::Ref2va,
                    _ => return Err("variant takes \"fl2va\" or \"ref2va\"".into()),
                };
                options.minimax_h3_mut()?.variant = Some(v);
            }
            "ctx" => options.ctx = integer()?,
            "ced" => options.deepseek_mut()?.ced = match value {
                Value::String(text) if text == "off" => 0,
                _ => integer()
                    .ok()
                    .filter(|tokens| (MIN_CED_TOKENS..=MAX_CONTEXT_TOKENS).contains(tokens))
                    .ok_or(format!(
                        "ced takes off or {MIN_CED_TOKENS} to {MAX_CONTEXT_TOKENS} replay tokens"
                    ))?,
            },
            "draft" => options.draft = integer()?,
            "lookup" => {
                options.lookup = match value {
                    Value::String(text) if text == "off" => 0,
                    _ => integer()?,
                }
            }
            "fp8_kv" => options.set_fp8_kv(switch()?)?,
            "memory" => {
                options.memory_gb = value
                    .as_f64()
                    .filter(|gib| (0.0..=MAX_MEMORY_GIB).contains(gib))
                    .ok_or(format!(
                        "memory takes 0 (none) or a GiB limit up to {MAX_MEMORY_GIB}"
                    ))?
            }
            "reserve"
            | "gpu_timeout"
            | "video_encode_timeout"
            | "media_track_timeout"
            | "progress_log"
            | "state_disk"
            | "state_disk_tokens"
            | "max_waiting_requests"
            | "state_dir"
            | "search_dir"
            | "video_dir"
            | "port"
            | "host"
            | "api_key_file"
            | "http_timeout"
            | "keepalive"
            | "search_timeout"
            | "searxng_idle"
            | "search_session_idle"
            | "search_ranking_model" => {
                return Err(format!("{name} is server-wide; move it outside models"));
            }
            "idle_unload" => self.idle_unload = Some(read_idle_seconds(value)?),
            "default_size" => self.default_size = Some(read_size(value)?),
            "max_cached_states" => {
                self.max_cached_states = value
                    .as_u64()
                    .filter(|states| (1..=MAX_COUNT as u64).contains(states))
                    .ok_or(format!("max_cached_states takes 1 to {MAX_COUNT} states"))?
                    as usize
            }
            "snapshot_prefill" => self.snapshot_prefill = Some(switch()?),
            "snapshot_interval" => self.snapshot_interval = Some(read_snapshot_interval(value)?),
            _ => return Err(format!("no option {name}")),
        }
        Ok(())
    }
}

/// The server-wide settings besides the budgets.
#[derive(Clone, Debug, PartialEq)]
pub struct Server {
    /// The port that the server listens on. The server needs one.
    pub port: Option<u16>,
    /// The IPv4 address that the server listens on, or localhost.
    pub host: String,
    /// The file that holds the API key; None: the key is in EREMITE_API_KEY.
    pub api_key_file: Option<String>,
    /// The folder of the states saved on the SSD (disk.rs); None:
    /// [`default_state_dir`].
    pub state_dir: Option<String>,
    /// The folder for the web tool's turn counters. None uses the default.
    pub search_dir: Option<String>,
    /// The folder where generated video MP4 files are stored. None uses the
    /// default under HOME.
    pub video_dir: Option<String>,
    /// The SearXNG for Codex's web tool (codex/search.rs), as
    /// scripts/setup-searxng.sh sets it up; None: [`default_searxng_dir`].
    pub searxng_dir: Option<String>,
    /// The Unix socket that the server starts SearXNG on; None: eremite.sock in
    /// the SearXNG folder.
    pub searxng_socket: Option<String>,
    /// The seconds that a request's head, each part of its body and a stalled
    /// write may take (http.rs).
    pub http_timeout_s: f64,
    /// The seconds between the comment lines that a streamed response sends
    /// while it waits for its first event.
    pub keepalive_s: f64,
    /// The seconds that each fetch, query and health check of the web tool may
    /// take, and SearXNG's start (codex/search.rs).
    pub search_timeout_s: f64,
    /// The seconds without a search after which SearXNG stops.
    pub searxng_idle_s: f64,
    /// The seconds without a call after which the web tool forgets a session's
    /// references.
    pub search_session_idle_s: f64,
    /// The id of the served decision model that ranks each query's search
    /// results (codex/search.rs); None: the results keep SearXNG's order.
    pub search_ranking_model: Option<String>,
    /// Whether the terminal UI (ui/) shows on stderr's terminal instead of the
    /// log.
    pub tui: bool,
    /// How the terminal UI chooses its colors.
    pub tui_theme: ThemeChoice,
    /// The seconds that the terminal UI waits for the terminal's answer about
    /// its background color.
    pub tui_background_answer_wait_s: f64,
    /// The seconds that the terminal UI's "now" figures average.
    pub tui_now_window_s: f64,
    /// The seconds that the terminal UI's "recent" figures average.
    pub tui_recent_window_s: f64,
    /// The seconds that the terminal UI's history charts span, one sample a
    /// column.
    pub tui_history_window_s: f64,
    /// The latest tokens of a decoding request whose experts the terminal
    /// UI's expert map shows.
    pub tui_expert_map_tokens: usize,
}

impl Default for Server {
    fn default() -> Self {
        Self {
            port: None,
            host: "127.0.0.1".into(),
            api_key_file: None,
            state_dir: None,
            search_dir: None,
            video_dir: None,
            searxng_dir: None,
            searxng_socket: None,
            http_timeout_s: 60.0,
            keepalive_s: 15.0,
            search_timeout_s: 30.0,
            searxng_idle_s: 600.0,
            search_session_idle_s: 7200.0,
            search_ranking_model: None,
            tui: false,
            tui_theme: ThemeChoice::Auto,
            tui_background_answer_wait_s: 1.0,
            tui_now_window_s: 5.0,
            tui_recent_window_s: 60.0,
            tui_history_window_s: 60.0,
            tui_expert_map_tokens: 12,
        }
    }
}

/// Returns $HOME/.eremite/states: the folder of the saved states unless
/// state_dir sets another one. Returns None when HOME is unset.
pub fn default_state_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".eremite/states"))
}

/// Returns $HOME/.eremite/searxng: the folder of eremite's own
/// SearXNG unless searxng_dir sets another one. scripts/setup-searxng.sh sets
/// it up there by default. Returns None when HOME is unset.
pub fn default_searxng_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".eremite/searxng"))
}

impl Server {
    /// Returns the configured search folder or its default under HOME.
    pub fn search_folder(&self, home: Option<std::ffi::OsString>) -> Option<PathBuf> {
        self.search_dir.as_ref().map(PathBuf::from).or_else(|| {
            let home = home.filter(|home| !home.is_empty())?;
            Some(PathBuf::from(home).join(".eremite/web-search"))
        })
    }

    /// Returns the configured generated-videos folder or its default under
    /// HOME (`~/.eremite/videos`).
    pub fn video_folder(&self, home: Option<std::ffi::OsString>) -> Option<PathBuf> {
        self.video_dir.as_ref().map(PathBuf::from).or_else(|| {
            let home = home.filter(|home| !home.is_empty())?;
            Some(PathBuf::from(home).join(".eremite/videos"))
        })
    }

    /// Sets the server setting `name` to `value`. Returns the setting's message
    /// when either is invalid.
    pub fn set(&mut self, name: &str, value: &Value) -> Result<(), String> {
        let text = || {
            value
                .as_str()
                .filter(|text| !text.is_empty())
                .ok_or(format!("{name} takes nonempty text"))
        };
        match name {
            "port" => {
                self.port = Some(
                    value
                        .as_u64()
                        .and_then(|port| u16::try_from(port).ok())
                        .ok_or("port takes an integer from 0 to 65535")?,
                )
            }
            "host" => {
                let host = text()?;
                if host != "localhost" && host.parse::<std::net::Ipv4Addr>().is_err() {
                    return Err("host takes an IPv4 address or localhost".into());
                }
                self.host = host.into();
            }
            "api_key_file" => self.api_key_file = Some(text()?.into()),
            "state_dir" => self.state_dir = Some(text()?.into()),
            "search_dir" => self.search_dir = Some(text()?.into()),
            "video_dir" => self.video_dir = Some(text()?.into()),
            "searxng_dir" => self.searxng_dir = Some(text()?.into()),
            "searxng_socket" => self.searxng_socket = Some(text()?.into()),
            "search_ranking_model" => self.search_ranking_model = Some(text()?.into()),
            "tui" => self.tui = value.as_bool().ok_or("tui takes true or false")?,
            "tui_theme" => {
                self.tui_theme = match value.as_str() {
                    Some("auto") => ThemeChoice::Auto,
                    Some("light") => ThemeChoice::Light,
                    Some("dark") => ThemeChoice::Dark,
                    _ => return Err("tui_theme takes auto, light or dark".into()),
                }
            }
            "tui_expert_map_tokens" => {
                self.tui_expert_map_tokens = value
                    .as_u64()
                    .filter(|tokens| (1..=MAX_COUNT as u64).contains(tokens))
                    .ok_or(format!(
                        "tui_expert_map_tokens takes 1 to {MAX_COUNT} tokens"
                    ))? as usize
            }
            "http_timeout"
            | "keepalive"
            | "search_timeout"
            | "searxng_idle"
            | "search_session_idle"
            | "tui_background_answer_wait"
            | "tui_now_window"
            | "tui_recent_window"
            | "tui_history_window" => {
                let seconds = value
                    .as_f64()
                    .filter(|seconds| *seconds > 0.0 && *seconds <= MAX_SECONDS)
                    .ok_or(format!(
                        "{name} takes more than 0 and up to {MAX_SECONDS} seconds"
                    ))?;
                *match name {
                    "http_timeout" => &mut self.http_timeout_s,
                    "keepalive" => &mut self.keepalive_s,
                    "search_timeout" => &mut self.search_timeout_s,
                    "searxng_idle" => &mut self.searxng_idle_s,
                    "search_session_idle" => &mut self.search_session_idle_s,
                    "tui_background_answer_wait" => &mut self.tui_background_answer_wait_s,
                    "tui_now_window" => &mut self.tui_now_window_s,
                    "tui_recent_window" => &mut self.tui_recent_window_s,
                    _ => &mut self.tui_history_window_s,
                } = seconds;
            }
            _ => return Err(format!("no server setting {name}")),
        }
        Ok(())
    }
}

/// Reads an image model's default_size: WIDTHxHEIGHT, two positive pixel
/// counts.
fn read_size(value: &Value) -> Result<(i32, i32), String> {
    let message = "default_size takes WIDTHxHEIGHT, two positive pixel counts";
    let (width, height) = value
        .as_str()
        .and_then(|text| text.split_once(['x', 'X']))
        .ok_or(message)?;
    match (width.trim().parse::<i32>(), height.trim().parse::<i32>()) {
        (Ok(width), Ok(height)) if width > 0 && height > 0 => Ok((width, height)),
        _ => Err(message.into()),
    }
}

/// Reads the seconds without requests before a model unloads: 0 for never, up
/// to MAX_SECONDS.
fn read_idle_seconds(value: &Value) -> Result<f64, String> {
    value
        .as_f64()
        .filter(|seconds| (0.0..=MAX_SECONDS).contains(seconds))
        .ok_or(format!(
            "idle_unload takes 0 (never) to {MAX_SECONDS} seconds"
        ))
}

/// Reads the positions between periodic interval snapshots: "off" for none, or
/// 1 to MAX_CONTEXT_TOKENS positions.
fn read_snapshot_interval(value: &Value) -> Result<Option<usize>, String> {
    if value.as_str() == Some("off") {
        return Ok(None);
    }
    value
        .as_u64()
        .filter(|positions| (1..=MAX_CONTEXT_TOKENS as u64).contains(positions))
        .map(|positions| Some(positions as usize))
        .ok_or(format!(
            "snapshot_interval takes off or 1 to {MAX_CONTEXT_TOKENS} positions"
        ))
}

/// The server-wide budgets and limits. The engine's memory policy keeps its
/// defaults. Settings that can slow the server stay out of the configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct Budgets {
    /// The GiB of model memory at most, for all models together, state memory
    /// included; 0: no limit.
    pub memory_gb: f64,
    /// The GiB of memory kept available to other programs.
    pub reserve_gb: f64,
    /// A wait for the GPU that lasts this many seconds ends the server. Only a
    /// failed command buffer or a stopped GPU takes that long.
    pub gpu_timeout_s: f64,
    /// The seconds that MP4 video encoding may wait before timing out.
    pub video_encode_timeout_s: f64,
    /// The seconds that audio or video track discovery may wait before timing
    /// out.
    pub media_track_timeout_s: f64,
    /// The seconds between a decoding request's progress lines in the log; 0:
    /// none.
    pub progress_log_s: f64,
    /// The seconds without requests before a model unloads; 0: never. A model's
    /// own idle_unload setting overrides it.
    pub idle_unload_s: f64,
    /// The GiB that saved states may take on the SSD; 0: none are saved or
    /// read.
    pub state_disk_gb: f64,
    /// A state is saved when it holds at least this many tokens that no other
    /// kept state holds.
    pub state_disk_tokens: usize,
    /// The most requests that wait for one model. Another request then gets
    /// HTTP 429, too many requests.
    pub max_waiting_requests: usize,
    /// Whether a text model takes a prompt-end snapshot after every prefill. A
    /// model's own snapshot_prefill setting overrides it.
    pub snapshot_prefill: bool,
    /// Positions between periodic interval snapshots, or None when disabled. A
    /// model's own snapshot_interval setting overrides it.
    pub snapshot_interval: Option<usize>,
}

impl Default for Budgets {
    fn default() -> Self {
        Self {
            memory_gb: 0.0,
            reserve_gb: 10.0,
            gpu_timeout_s: 60.0,
            video_encode_timeout_s: 120.0,
            media_track_timeout_s: 30.0,
            progress_log_s: 10.0,
            idle_unload_s: 600.0,
            state_disk_gb: 32.0,
            state_disk_tokens: 8192,
            max_waiting_requests: 16,
            snapshot_prefill: false,
            snapshot_interval: Some(DEFAULT_SNAPSHOT_INTERVAL),
        }
    }
}

impl Budgets {
    /// Sets the budget `name` to `value`. Returns the budget's message when
    /// either is invalid.
    pub fn set(&mut self, name: &str, value: &Value) -> Result<(), String> {
        if name == "idle_unload" {
            self.idle_unload_s = read_idle_seconds(value)?;
            return Ok(());
        }
        if name == "snapshot_prefill" {
            self.snapshot_prefill = value
                .as_bool()
                .ok_or("snapshot_prefill takes true or false")?;
            return Ok(());
        }
        if name == "snapshot_interval" {
            self.snapshot_interval = read_snapshot_interval(value)?;
            return Ok(());
        }
        let number = value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or(format!("{name} takes a finite number"))?;
        let is_count = |most: f64| (1.0..=most).contains(&number) && number.fract() == 0.0;
        match name {
            "memory" if (0.0..=MAX_MEMORY_GIB).contains(&number) => self.memory_gb = number,
            "memory" => {
                return Err(format!(
                    "memory takes 0 (automatic) or a positive GiB budget up to {MAX_MEMORY_GIB}"
                ));
            }
            "reserve" if (MIN_RESERVE_GIB..=MAX_MEMORY_GIB).contains(&number) => {
                self.reserve_gb = number
            }
            "reserve" => {
                return Err(format!(
                    "reserve takes {MIN_RESERVE_GIB} to {MAX_MEMORY_GIB} GiB"
                ));
            }
            "gpu_timeout" if number > 0.0 => self.gpu_timeout_s = number,
            "gpu_timeout" => return Err("gpu_timeout takes a positive number of seconds".into()),
            "video_encode_timeout" if (0.0..=MAX_SECONDS).contains(&number) && number > 0.0 => {
                self.video_encode_timeout_s = number
            }
            "video_encode_timeout" => {
                return Err(format!(
                    "video_encode_timeout takes more than 0 and up to {MAX_SECONDS} seconds"
                ));
            }
            "media_track_timeout" if (0.0..=MAX_SECONDS).contains(&number) && number > 0.0 => {
                self.media_track_timeout_s = number
            }
            "media_track_timeout" => {
                return Err(format!(
                    "media_track_timeout takes more than 0 and up to {MAX_SECONDS} seconds"
                ));
            }
            "progress_log" if (0.0..=MAX_SECONDS).contains(&number) => self.progress_log_s = number,
            "progress_log" => {
                return Err(format!(
                    "progress_log takes 0 (none) to {MAX_SECONDS} seconds"
                ));
            }
            "state_disk" if (0.0..=MAX_STATE_DISK_GIB).contains(&number) => {
                self.state_disk_gb = number
            }
            "state_disk" => {
                return Err(format!(
                    "state_disk takes 0 (off) or a GiB budget up to {MAX_STATE_DISK_GIB}"
                ));
            }
            "state_disk_tokens" if is_count(MAX_CONTEXT_TOKENS as f64) => {
                self.state_disk_tokens = number as usize
            }
            "state_disk_tokens" => {
                return Err(format!(
                    "state_disk_tokens takes 1 to {MAX_CONTEXT_TOKENS} tokens"
                ));
            }
            "max_waiting_requests" if is_count(MAX_COUNT) => {
                self.max_waiting_requests = number as usize
            }
            "max_waiting_requests" => {
                return Err(format!(
                    "max_waiting_requests takes 1 to {MAX_COUNT} requests"
                ));
            }
            _ => return Err(format!("no server budget {name}")),
        }
        Ok(())
    }

    /// Returns the engine's process settings that these budgets give.
    pub fn process_settings(&self) -> engine::ProcessSettings {
        engine::ProcessSettings {
            memory_gb: self.memory_gb,
            reserve_gb: self.reserve_gb,
            gpu_timeout_seconds: self.gpu_timeout_s,
            video_encode_timeout_seconds: self.video_encode_timeout_s,
            media_track_timeout_seconds: self.media_track_timeout_s,
        }
    }
}

/// The server's settings and the models it serves.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The server-wide settings besides the budgets.
    pub server: Server,
    /// The server-wide budgets and limits.
    pub budgets: Budgets,
    /// The models, in the file's order.
    pub models: Vec<ModelConfig>,
}

/// Returns $HOME/.eremite/server.json: the settings file that the
/// server reads without --config. Returns an error when HOME is unset.
pub fn default_path() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".eremite/server.json"))
        .ok_or("HOME is unset; give the settings file with --config FILE".into())
}

/// The name of the models file, beside the settings file: the models that the
/// server serves, in a list under `models`.
pub const MODELS_FILE: &str = "models.json";

/// Returns the JSON object in the file at `path`.
fn read_object(path: &Path) -> Result<Map<String, Value>, String> {
    let name = path.display();
    let text = std::fs::read(path).map_err(|error| format!("cannot read {name}: {error}"))?;
    match serde_json::from_slice(&text).map_err(|error| format!("{name}: {error}"))? {
        Value::Object(object) => Ok(object),
        _ => Err(format!("{name}: not a JSON object")),
    }
}

/// Reads the server settings from the JSON file at `path`, and the models
/// that they serve from the models file beside it, whose object holds only
/// their list under `models`. An error names the file that holds the mistake.
pub fn read(path: &Path) -> Result<Config, String> {
    let name = path.display();
    let mut root = read_object(path)?;
    if root.contains_key("models") {
        return Err(format!("{name}: the models go in {MODELS_FILE} beside it"));
    }
    let models_path = path.with_file_name(MODELS_FILE);
    let models_name = models_path.display();
    let mut models = read_object(&models_path)?;
    if let Some(key) = models.keys().find(|key| *key != "models") {
        return Err(format!("{models_name}: no models setting {key}"));
    }
    if let Some(list) = models.shift_remove("models") {
        root.insert("models".into(), list);
    }
    // The list of models, and each entry's settings, are the models file's.
    parse(&Value::Object(root)).map_err(|error| match error.starts_with("models") {
        true => format!("{models_name}: {error}"),
        false => format!("{name}: {error}"),
    })
}

/// Parses the server settings and the models they serve from the JSON object
/// `root`. Returns an error for an unknown setting, an invalid value or a
/// missing model list.
pub fn parse(root: &Value) -> Result<Config, String> {
    let Some(object) = root.as_object() else {
        return Err("not a JSON object".into());
    };
    if let Some(key) = object.keys().find(|key| {
        ![
            "models",
            "memory",
            "reserve",
            "gpu_timeout",
            "video_encode_timeout",
            "media_track_timeout",
            "progress_log",
            "state_disk",
            "state_disk_tokens",
            "max_waiting_requests",
            "snapshot_prefill",
            "snapshot_interval",
            "state_dir",
            "search_dir",
            "video_dir",
            "idle_unload",
            "port",
            "host",
            "api_key_file",
            "searxng_dir",
            "searxng_socket",
            "http_timeout",
            "keepalive",
            "search_timeout",
            "searxng_idle",
            "search_session_idle",
            "search_ranking_model",
            "tui",
            "tui_theme",
            "tui_background_answer_wait",
            "tui_now_window",
            "tui_recent_window",
            "tui_history_window",
            "tui_expert_map_tokens",
        ]
        .contains(&key.as_str())
    }) {
        return Err(format!("no server setting {key}"));
    }
    let mut budgets = Budgets::default();
    for name in [
        "memory",
        "reserve",
        "gpu_timeout",
        "video_encode_timeout",
        "media_track_timeout",
        "progress_log",
        "state_disk",
        "state_disk_tokens",
        "max_waiting_requests",
        "snapshot_prefill",
        "snapshot_interval",
        "idle_unload",
    ] {
        if let Some(value) = object.get(name) {
            budgets.set(name, value)?;
        }
    }
    let mut server = Server::default();
    for name in [
        "port",
        "host",
        "api_key_file",
        "state_dir",
        "search_dir",
        "video_dir",
        "searxng_dir",
        "searxng_socket",
        "http_timeout",
        "keepalive",
        "search_timeout",
        "searxng_idle",
        "search_session_idle",
        "search_ranking_model",
        "tui",
        "tui_theme",
        "tui_background_answer_wait",
        "tui_now_window",
        "tui_recent_window",
        "tui_history_window",
        "tui_expert_map_tokens",
    ] {
        if let Some(value) = object.get(name) {
            server.set(name, value)?;
        }
    }
    let list = object
        .get("models")
        .and_then(Value::as_array)
        .filter(|list| !list.is_empty())
        .ok_or("models must be a nonempty list")?;
    let mut models = Vec::new();
    for (i, entry) in list.iter().enumerate() {
        let entry: &Map<String, Value> = entry
            .as_object()
            .ok_or(format!("models[{i}] is not an object"))?;
        let dir = entry
            .get("model")
            .and_then(Value::as_str)
            .ok_or(format!("models[{i}] has no model directory"))?;
        let mut model = ModelConfig::new(dir);
        for (name, value) in entry {
            model
                .set(name, value)
                .map_err(|error| format!("models[{i}]: {error}"))?;
            model.keys.push(name.clone());
        }
        models.push(model);
    }
    Ok(Config {
        server,
        budgets,
        models,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_default_folders_are_eremite_s_own_under_home() {
        let settings = Server::default();
        assert_eq!(settings.search_folder(None), None);
        assert_eq!(settings.search_folder(Some("".into())), None);
        let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) else {
            return;
        };
        let home = PathBuf::from(home);
        assert_eq!(default_state_dir(), Some(home.join(".eremite/states")));
        assert_eq!(default_searxng_dir(), Some(home.join(".eremite/searxng")));
        assert_eq!(
            settings.search_folder(Some(home.clone().into())),
            Some(home.join(".eremite/web-search"))
        );
    }

    /// The server reads its models from the models file beside its settings
    /// file, refuses a models list in the settings file, and names the file
    /// that holds a mistake.
    #[test]
    fn the_models_come_from_the_models_file_beside_the_settings() {
        let folder =
            std::env::temp_dir().join(format!("eremite-models-file-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let settings = folder.join("server.json");
        let models = folder.join(MODELS_FILE);
        std::fs::write(&settings, r#"{"port": 8008}"#).unwrap();
        std::fs::write(&models, r#"{"models": [{"model": "/m/a"}]}"#).unwrap();
        let served = read(&settings).map(|config| config.models.len());
        std::fs::write(
            &models,
            r#"{"models": [{"model": "/m/a", "no_such_key": 1}]}"#,
        )
        .unwrap();
        let wrong_model = read(&settings).err().unwrap_or_default();
        std::fs::write(&settings, r#"{"port": 8008, "models": []}"#).unwrap();
        let models_in_settings = read(&settings).err().unwrap_or_default();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(served, Ok(1));
        assert!(
            wrong_model.starts_with(&models.display().to_string()),
            "{wrong_model}"
        );
        assert!(
            models_in_settings.contains("the models go in models.json beside it"),
            "{models_in_settings}"
        );
    }

    #[test]
    fn a_budget_takes_values_in_its_range_only() {
        let mut budgets = Budgets::default();
        assert_eq!(
            (budgets.memory_gb, budgets.reserve_gb, budgets.gpu_timeout_s),
            (0.0, 10.0, 60.0)
        );
        budgets.set("memory", &json!(64)).unwrap();
        budgets.set("reserve", &json!(12)).unwrap();
        budgets.set("gpu_timeout", &json!(120)).unwrap();
        budgets.set("video_encode_timeout", &json!(45)).unwrap();
        assert_eq!(
            budgets.process_settings().video_encode_timeout_seconds,
            45.0
        );
        assert_eq!(budgets.process_settings().media_track_timeout_seconds, 30.0);
        budgets.set("media_track_timeout", &json!(15)).unwrap();
        assert_eq!(budgets.process_settings().media_track_timeout_seconds, 15.0);
        budgets.set("max_waiting_requests", &json!(4)).unwrap();
        assert_eq!(budgets.max_waiting_requests, 4);
        let settings = budgets.process_settings();
        assert_eq!(
            (
                settings.memory_gb,
                settings.reserve_gb,
                settings.gpu_timeout_seconds
            ),
            (64.0, 12.0, 120.0)
        );
        for (name, value) in [
            ("memory", json!(-1)),
            ("memory", json!(2048)),
            ("reserve", json!(1)),
            ("gpu_timeout", json!(0)),
            ("gpu_timeout", json!("long")),
            ("video_encode_timeout", json!(0)),
            ("video_encode_timeout", json!(-5)),
            ("media_track_timeout", json!(0)),
            ("media_track_timeout", json!(-5)),
            ("max_waiting_requests", json!(0)),
            ("max_waiting_requests", json!(1.5)),
            ("cache", json!(8)),
        ] {
            assert!(budgets.set(name, &value).is_err(), "{name} {value}");
        }
    }

    #[test]
    fn idle_unload_is_server_wide_and_a_model_can_set_its_own() {
        let config = parse(&json!({"idle_unload": 120, "models": [
            {"model": "/models/deepseek"}, {"model": "/models/second", "idle_unload": 0}
        ]}))
        .unwrap();
        assert_eq!(config.budgets.idle_unload_s, 120.0);
        assert_eq!(
            (config.models[0].idle_unload, config.models[1].idle_unload),
            (None, Some(0.0))
        );
        // Ten minutes when nothing sets it.
        let config = parse(&json!({"models": [{"model": "/models/deepseek"}]})).unwrap();
        assert_eq!(config.budgets.idle_unload_s, 600.0);
        for bad in [json!(-1), json!(2e6), json!("soon")] {
            assert!(parse(&json!({"idle_unload": bad, "models": [{"model": "/m"}]})).is_err());
            assert!(parse(&json!({"models": [{"model": "/m", "idle_unload": bad}]})).is_err());
        }
    }

    #[test]
    fn memory_limits_all_models_and_each_model_can_have_its_own() {
        let config = parse(&json!({"memory": 64, "reserve": 10, "models": [
            {"model": "/models/deepseek", "memory": 40}, {"model": "/models/second"}
        ]}))
        .unwrap();
        assert_eq!(config.budgets.memory_gb, 64.0);
        assert_eq!(
            (
                config.models[0].engine.memory_gb,
                config.models[1].engine.memory_gb
            ),
            (40.0, 0.0)
        );
        for bad in [json!(-1), json!(2048), json!("all")] {
            let entry = json!({"models": [{"model": "/models/any-model", "memory": bad}]});
            assert!(parse(&entry).is_err(), "memory {bad}");
        }
        let cache = json!({"models": [{"model": "/models/any-model", "cache": 32}]});
        assert!(parse(&cache).is_err());
    }

    #[test]
    fn model_entries_cannot_set_server_wide_settings() {
        for setting in [
            "reserve",
            "gpu_timeout",
            "video_encode_timeout",
            "media_track_timeout",
            "progress_log",
            "http_timeout",
            "keepalive",
            "search_timeout",
            "searxng_idle",
            "search_session_idle",
            "search_dir",
            "search_ranking_model",
        ] {
            let mut model = json!({"model": "/models/second"});
            model[setting] = json!(8);
            assert!(
                parse(&json!({"models": [model]})).is_err(),
                "{setting} belongs at the server level"
            );
        }
    }

    #[test]
    fn server_settings_take_values_in_their_range_only() {
        let mut config = parse(
            &json!({"port": 8008, "host": "localhost", "api_key_file": "key-file", "search_dir": "search-data",
                    "models": [{"model": "/models/deepseek"}]}),
        )
        .unwrap();
        assert_eq!(
            config.server.search_folder(None),
            Some(PathBuf::from("search-data"))
        );
        assert_eq!(
            (
                config.server.port,
                config.server.host.as_str(),
                config.server.api_key_file.as_deref()
            ),
            (Some(8008), "localhost", Some("key-file"))
        );
        config.server.set("port", &json!(9008)).unwrap();
        assert_eq!(config.server.port, Some(9008));
        assert_eq!(
            (config.server.http_timeout_s, config.server.keepalive_s),
            (60.0, 15.0)
        );
        config.server.set("http_timeout", &json!(120)).unwrap();
        config.server.set("keepalive", &json!(2.5)).unwrap();
        assert_eq!(
            (config.server.http_timeout_s, config.server.keepalive_s),
            (120.0, 2.5)
        );
        assert_eq!(
            (
                config.server.search_timeout_s,
                config.server.searxng_idle_s,
                config.server.search_session_idle_s
            ),
            (30.0, 600.0, 7200.0)
        );
        config.server.set("searxng_idle", &json!(60)).unwrap();
        assert_eq!(config.server.searxng_idle_s, 60.0);
        assert_eq!(config.server.search_ranking_model, None);
        config
            .server
            .set("search_ranking_model", &json!("d1-2b"))
            .unwrap();
        assert_eq!(config.server.search_ranking_model.as_deref(), Some("d1-2b"));
        for (name, value) in [
            ("port", json!(-1)),
            ("port", json!(65536)),
            ("port", json!(1.5)),
            ("port", json!("8008")),
            ("host", json!("not-an-address")),
            ("api_key_file", json!("")),
            ("http_timeout", json!(0)),
            ("keepalive", json!(-1)),
            ("keepalive", json!("15")),
            ("search_timeout", json!(0)),
            ("search_session_idle", json!(2e6)),
            ("search_ranking_model", json!("")),
            ("search_ranking_model", json!(1)),
            ("tui", json!("yes")),
            ("tui_theme", json!("blue")),
            ("tui_now_window", json!(0)),
            ("tui_expert_map_tokens", json!(0)),
        ] {
            assert!(config.server.set(name, &value).is_err(), "{name} {value}");
        }
        // the terminal UI's settings
        let mut config = parse(&json!({"tui": true, "tui_theme": "dark",
            "tui_history_window": 120, "models": [{"model": "/models/deepseek"}]}))
        .unwrap();
        assert_eq!(
            (
                config.server.tui,
                config.server.tui_theme,
                config.server.tui_history_window_s
            ),
            (true, ThemeChoice::Dark, 120.0)
        );
        assert_eq!(
            (
                config.server.tui_background_answer_wait_s,
                config.server.tui_now_window_s,
                config.server.tui_recent_window_s
            ),
            (1.0, 5.0, 60.0)
        );
        config.server.set("tui", &json!(false)).unwrap();
        config
            .server
            .set("tui_expert_map_tokens", &json!(20))
            .unwrap();
        assert_eq!(
            (config.server.tui, config.server.tui_expert_map_tokens),
            (false, 20)
        );
    }

    #[test]
    fn a_file_gives_each_model_its_own_options() {
        let config = parse(&json!({"memory": 72, "models": [
            {"model": "/m/deepseek", "ced": 128, "max_cached_states": 32},
            {"model": "/m/small", "id": "small", "draft": 1, "ctx": 32768}
        ]}))
        .unwrap();
        let models = config.models;
        assert_eq!(models.len(), 2);
        let (deepseek, small) = (&models[0], &models[1]);
        assert_eq!(
            (
                deepseek.engine.model.as_str(),
                config.budgets.memory_gb,
                deepseek.engine.deepseek().unwrap().ced,
                deepseek.max_cached_states
            ),
            ("/m/deepseek", 72.0, 128, 32)
        );
        assert_eq!(small.max_cached_states, 256);
        assert_eq!((deepseek.engine.draft, deepseek.id.as_deref()), (0, None));
        assert_eq!(
            (small.id.as_deref(), small.engine.draft, small.engine.ctx),
            (Some("small"), 1, 32768)
        );
        assert!(small.engine.deepseek().is_none());
    }

    /// A model's entry may name a state tag, which reaches the engine's
    /// settings. An empty tag is refused.
    #[test]
    fn a_model_entry_names_its_state_tag() {
        let models = parse(&json!({"models": [
            {"model": "/m/a", "state_tag": "deepseek-v4.1-flash"},
            {"model": "/m/b"}
        ]}))
        .unwrap()
        .models;
        let tags: Vec<Option<&str>> = models
            .iter()
            .map(|model| model.engine.state_tag.as_deref())
            .collect();
        assert_eq!(tags, [Some("deepseek-v4.1-flash"), None]);
        assert!(parse(&json!({"models": [{"model": "/m", "state_tag": ""}]})).is_err());
    }

    #[test]
    fn prefill_prune_is_on_unless_ced_is_on() {
        let models = parse(&json!({"models": [
            {"model": "/m/a", "experts": "/m/a.gguf"},
            {"model": "/m/b", "ced": 128}
        ]}))
        .unwrap()
        .models;
        let prunes: Vec<bool> = models
            .iter()
            .map(|model| model.engine.deepseek().unwrap().prunes_prefill())
            .collect();
        assert_eq!(prunes, [true, false]);
        assert!(parse(&json!({"models": [{"model": "/m", "prefill_prune": false}]})).is_err());
    }

    #[test]
    fn the_queue_is_server_wide_and_each_model_counts_its_own_states() {
        let defaults = Budgets::default();
        assert_eq!(
            (
                defaults.max_waiting_requests,
                defaults.snapshot_prefill,
                defaults.snapshot_interval
            ),
            (16, false, Some(8192))
        );
        let config = parse(&json!({"max_waiting_requests": 8, "snapshot_prefill": true,
                                   "snapshot_interval": 512,
                                   "models": [{"model": "/m", "max_cached_states": 64,
                                               "snapshot_prefill": false,
                                               "snapshot_interval": "off"}]}))
        .unwrap();
        assert_eq!(
            (
                config.budgets.max_waiting_requests,
                config.budgets.snapshot_prefill,
                config.budgets.snapshot_interval,
                config.models[0].max_cached_states,
                config.models[0].snapshot_prefill,
                config.models[0].snapshot_interval,
            ),
            (8, true, Some(512), 64, Some(false), Some(None))
        );
        let off = parse(&json!({"snapshot_interval": "off",
                                "models": [{"model": "/m", "snapshot_interval": 4096}]}))
        .unwrap();
        assert_eq!(off.budgets.snapshot_interval, None);
        assert_eq!(off.models[0].snapshot_interval, Some(Some(4096)));
        for (name, value) in [
            ("max_waiting_requests", json!(0)),
            ("snapshot_prefill", json!(1)),
            ("snapshot_interval", json!(0)),
            ("snapshot_interval", json!(-1)),
            ("snapshot_interval", json!("never")),
        ] {
            let mut root = json!({"models": [{"model": "/m"}]});
            root[name] = value;
            assert!(parse(&root).is_err(), "{name}");
        }
        for bad in [json!(0), json!(1.5)] {
            let entry = json!({"models": [{"model": "/m", "max_cached_states": bad}]});
            assert!(parse(&entry).is_err(), "max_cached_states {bad}");
        }
        for (name, bad) in [
            ("snapshot_prefill", json!("on")),
            ("snapshot_interval", json!(0)),
            ("snapshot_interval", json!("every")),
        ] {
            let entry = json!({"models": [{"model": "/m", name: bad}]});
            assert!(parse(&entry).is_err(), "{name} {bad}");
        }
        let root = json!({"max_cached_states": 64, "models": [{"model": "/m"}]});
        assert!(parse(&root).is_err(), "a model's setting");
    }

    #[test]
    fn lossless_deepseek_switches_are_not_exposed_in_server_config() {
        assert!(parse(&json!({"models": [{"model": "/m", "packed_state_rows": true}]})).is_err());
        assert!(parse(&json!({"models": [{"model": "/m", "packed_state_rows": false}]})).is_err());
        assert!(parse(&json!({"models": [{"model": "/m", "prefill_prune": true}]})).is_err());
    }

    #[test]
    fn fp8_kv_is_an_inkling2_and_qwen4_switch() {
        let models = parse(&json!({"models": [
            {"model": "/m/inkling2", "fp8_kv": true},
            {"model": "/m/qwen4", "fp8_kv": true}
        ]}))
        .unwrap()
        .models;
        assert!(models[0].engine.fp8_kv());
        assert!(models[1].engine.fp8_kv());
        let mut qwen = models[1].engine.clone();
        qwen.configure(engine::Architecture::Qwen4).unwrap();
        assert!(qwen.fp8_kv());

        let models = parse(&json!({"models": [{"model": "/m/qwen4"}]}))
            .unwrap()
            .models;
        assert!(!models[0].engine.fp8_kv());
        assert!(parse(&json!({"models": [{"model": "/m", "fp8_kv": 1}]})).is_err());
        assert!(
            parse(&json!({"models": [
                {"model": "/m", "fp8_kv": true, "ced": 128}
            ]}))
            .is_err()
        );
    }

    #[test]
    fn deepseek_options_stay_through_the_family_check() {
        let mut models = parse(&json!({"models": [
            {"model": "/models/deepseek", "ced": 128}, {"model": "/models/plain"}
        ]}))
        .unwrap()
        .models;
        models[0]
            .engine
            .configure(engine::Architecture::DeepSeek)
            .unwrap();
        assert_eq!(models[0].engine.deepseek().unwrap().ced, 128);
        assert!(models[1].engine.deepseek().is_none());
        models[1]
            .engine
            .configure(engine::Architecture::DeepSeek)
            .unwrap();
        assert_eq!(
            models[1].engine.deepseek(),
            Some(&engine::DeepSeekOptions::default())
        );
    }

    #[test]
    fn unknown_or_invalid_options_are_refused() {
        assert!(parse(&json!({"models": []})).is_err());
        assert!(parse(&json!({"models": [{"cache": 1}]})).is_err());
        assert!(
            parse(&json!({"models": [{"model": "/m", "cahce": 1}]}))
                .unwrap_err()
                .contains("cahce")
        );
        assert!(parse(&json!({"models": [{"model": "/m", "ced": 64}]})).is_err());
        assert!(parse(&json!({"prt": 8008, "models": [{"model": "/m"}]})).is_err());
        for timeout in [json!(0), json!(-1), json!("long")] {
            assert!(
                parse(&json!({"gpu_timeout": timeout, "models": [{"model": "/m"}]})).is_err(),
                "gpu_timeout {timeout} is refused"
            );
        }
        for period in [json!(-1), json!(2e6)] {
            assert!(
                parse(&json!({"progress_log": period, "models": [{"model": "/m"}]})).is_err(),
                "progress_log {period} is refused"
            );
        }
        assert_eq!(
            parse(&json!({"progress_log": 0, "models": [{"model": "/m"}]}))
                .unwrap()
                .budgets
                .progress_log_s,
            0.0,
            "progress_log 0 logs no progress lines"
        );
        let timeout = |root: Value| parse(&root).unwrap().budgets.gpu_timeout_s;
        assert_eq!(timeout(json!({"models": [{"model": "/m"}]})), 60.0);
        assert_eq!(
            timeout(json!({"gpu_timeout": 120, "models": [{"model": "/m"}]})),
            120.0
        );
        assert_eq!(
            parse(&json!({"models": [{"model": "/m", "ced": "off", "lookup": "off"}]}))
                .unwrap()
                .models[0]
                .engine
                .deepseek()
                .unwrap()
                .ced,
            0
        );
    }

    #[test]
    fn lookup_gives_the_most_proposals_unless_the_entry_says_otherwise() {
        let lookup = |model: Value| {
            parse(&json!({"models": [model]})).unwrap().models[0]
                .engine
                .lookup
        };
        assert_eq!(lookup(json!({"model": "/m"})), 15);
        assert_eq!(lookup(json!({"model": "/m", "lookup": "off"})), 0);
        assert_eq!(lookup(json!({"model": "/m", "lookup": 4})), 4);
    }

    /// Each entry that the desktop app's Library adds to the settings file,
    /// from the catalog in scripts/models.json, reads as a model's entry.
    #[test]
    fn the_library_adds_entries_that_read() {
        let catalog: Value =
            serde_json::from_str(include_str!("../../scripts/models.json")).unwrap();
        let mut count = 0;
        for family in catalog["families"].as_array().unwrap() {
            for model in family["models"].as_array().unwrap() {
                let mut entry = model["entry"].clone();
                // A path lies under a models folder, a * stands for a name.
                for value in entry.as_object_mut().unwrap().values_mut() {
                    if let Some(path) = value.as_str().filter(|path| path.contains('/')) {
                        *value = Value::from(format!("/m/{}", path.replace('*', "x")));
                    }
                }
                let parsed = parse(&json!({"port": 8000, "models": [entry]}));
                assert!(parsed.is_ok(), "{}: {parsed:?}", family["name"]);
                count += 1;
            }
        }
        assert!(count > 0, "the catalog names no model");
    }

    /// A family's list of keys holds the keys that its entry takes and no
    /// other: each listed key fits the family, and each other key of a
    /// model's entry is refused.
    #[test]
    fn a_familys_keys_are_those_that_fit_it() {
        use engine::Architecture as Family;
        // A value that each key of a model's entry takes, but model.
        let values = json!({
            "id": "a", "ctx": 4096, "memory": 1, "idle_unload": 10,
            "experts": "/m/experts.gguf", "ced": 4096, "fp8_kv": true, "draft": 1,
            "lookup": 4, "max_cached_states": 8, "snapshot_prefill": true,
            "snapshot_interval": 4096, "text_encoder": "/m/encoder",
            "dit": "/m/dit", "vae": "/m/vae", "default_size": "512x512",
            "audio_vae": "/m/audio", "lora": "/m/lora", "lora_strength": 1.0,
            "steps": 10, "shift_video": 1.0, "shift_audio": 1.0, "variant": "fl2va"
        });
        let families = [
            Family::DeepSeek,
            Family::Inkling2,
            Family::Qwen4,
            Family::D1,
            Family::MinimaxH3Image,
            Family::MinimaxH3Video,
            Family::NemotronTranscribe,
        ];
        for family in families {
            let keys = list_model_keys(family);
            // An image or a video model needs the paths of its checkpoint.
            let needed: &[&str] = match family {
                Family::MinimaxH3Image => &["text_encoder", "dit", "vae"],
                Family::MinimaxH3Video => &["text_encoder", "dit", "vae", "audio_vae"],
                _ => &[],
            };
            for (key, value) in values.as_object().unwrap() {
                let mut entry = json!({"model": "/m/x"});
                for needed in needed {
                    entry[*needed] = values[*needed].clone();
                }
                entry[key] = value.clone();
                let fits = parse(&json!({"models": [entry]})).and_then(|config| {
                    let mut model = config.models[0].clone();
                    model.fit_family(family, || Ok(4096))?;
                    model.engine.configure(family)
                });
                assert_eq!(
                    fits.is_ok(),
                    keys.contains(&key.as_str()),
                    "{family:?} {key}: {fits:?}"
                );
            }
        }
    }

    #[test]
    fn a_decision_model_takes_its_checkpoints_context_and_no_generating_keys() {
        let fit = |model: Value| {
            let mut model = parse(&json!({"models": [model]})).unwrap().models[0].clone();
            model.fit_decision_model(128000).map(|()| model)
        };
        let model = fit(json!({"model": "/m/d1", "idle_unload": 60, "memory": 8})).unwrap();
        assert_eq!(
            (model.engine.ctx, model.engine.lookup, model.engine.draft),
            (128000, 0, 0)
        );
        assert_eq!(
            fit(json!({"model": "/m/d1", "ctx": 4096}))
                .unwrap()
                .engine
                .ctx,
            4096
        );
        let error = fit(json!({"model": "/m/d1", "ctx": 128001})).unwrap_err();
        assert_eq!(
            error,
            "/m/d1: ctx 128001 is more than the model's context of 128000 tokens"
        );
        for key in GENERATING_KEYS {
            let value = match key {
                "experts" => json!("/m/experts.gguf"),
                "state_tag" => json!("deepseek-v4.1-flash"),
                "fp8_kv" | "snapshot_prefill" => json!(false),
                "ced" | "lookup" | "snapshot_interval" => json!("off"),
                _ => json!(1),
            };
            let error = fit(json!({"model": "/m/d1", key: value})).unwrap_err();
            assert_eq!(
                error,
                format!("/m/d1: {key} is not a setting of a decision model")
            );
        }
    }

    #[test]
    fn an_image_model_requires_its_three_checkpoints_and_no_generating_keys() {
        let fit = |model: Value| {
            let mut model = parse(&json!({"models": [model]})).unwrap().models[0].clone();
            model.fit_image_model().map(|()| model)
        };
        let model = fit(json!({
            "model": "/m/minimax-h3-image",
            "text_encoder": "/m/te.safetensors",
            "dit": "/m/dit.safetensors",
            "vae": "/m/vae.safetensors",
            "idle_unload": 120,
            "memory": 40
        }))
        .unwrap();
        assert_eq!(
            (model.engine.ctx, model.engine.lookup, model.engine.draft),
            (0, 0, 0)
        );
        let h3 = model.engine.minimax_h3().unwrap();
        assert_eq!(h3.text_encoder.as_deref(), Some("/m/te.safetensors"));
        assert_eq!(h3.dit.as_deref(), Some("/m/dit.safetensors"));
        assert_eq!(h3.vae.as_deref(), Some("/m/vae.safetensors"));

        assert_eq!(
            fit(json!({
                "model": "/m/h3",
                "text_encoder": "/m/te.st",
                "dit": "/m/dit.st",
                "vae": "/m/vae.st",
                "ctx": 2048
            }))
            .unwrap()
            .engine
            .ctx,
            2048
        );
        assert!(fit(json!({"model": "/m/h3", "text_encoder": "/m/te.st"})).is_err());
        for key in ["draft", "lookup", "max_cached_states"] {
            assert!(
                fit(json!({
                    "model": "/m/h3",
                    "text_encoder": "/m/te.st",
                    "dit": "/m/dit.st",
                    "vae": "/m/vae.st",
                    key: 1
                }))
                .is_err()
            );
        }
    }

    #[test]
    fn an_image_model_takes_a_default_size() {
        let entry = |size: Value| {
            json!({"models": [{
                "model": "/m/h3",
                "text_encoder": "/m/te.st",
                "dit": "/m/dit.st",
                "vae": "/m/vae.st",
                "default_size": size
            }]})
        };
        let models = parse(&entry(json!("1024x768"))).unwrap().models;
        assert_eq!(models[0].default_size, Some((1024, 768)));
        assert_eq!(
            parse(&json!({"models": [{"model": "/m/h3"}]}))
                .unwrap()
                .models[0]
                .default_size,
            None
        );
        for bad in [json!("big"), json!("0x768"), json!("1024x"), json!(1024)] {
            let error = parse(&entry(bad.clone())).unwrap_err();
            assert!(
                error.contains("default_size takes WIDTHxHEIGHT"),
                "{bad}: {error}"
            );
        }
        let mut decision =
            parse(&json!({"models": [{"model": "/m/d1", "default_size": "512x512"}]}))
                .unwrap()
                .models[0]
                .clone();
        assert!(decision.fit_decision_model(4096).is_err());
    }

    #[test]
    fn a_video_model_requires_its_four_checkpoints_and_accepts_video_options() {
        let fit = |model: Value| {
            let mut model = parse(&json!({"models": [model]})).unwrap().models[0].clone();
            model.fit_video_model().map(|()| model)
        };
        let model = fit(json!({
            "model": "/m/minimax-h3",
            "text_encoder": "/m/te.safetensors",
            "dit": "/m/dit.safetensors",
            "vae": "/m/vvae.safetensors",
            "audio_vae": "/m/avae.safetensors",
            "lora": "/m/adapter.safetensors",
            "lora_strength": 1.0,
            "steps": 4,
            "shift_video": 12.0,
            "shift_audio": 3.0,
            "variant": "ref2va"
        }))
        .unwrap();
        assert_eq!(
            (model.engine.ctx, model.engine.lookup, model.engine.draft),
            (0, 0, 0)
        );
        let h3 = model.engine.minimax_h3().unwrap();
        assert_eq!(h3.audio_vae.as_deref(), Some("/m/avae.safetensors"));
        assert_eq!(h3.lora.as_deref(), Some("/m/adapter.safetensors"));
        assert_eq!(h3.steps, Some(4));
        assert_eq!(h3.variant, Some(engine::VideoVariant::Ref2va));

        assert!(
            fit(json!({
                "model": "/m/minimax-h3",
                "text_encoder": "/m/te.st",
                "dit": "/m/dit.st",
                "vae": "/m/vvae.st"
            }))
            .is_err(),
            "audio_vae is required"
        );
        assert!(
            fit(json!({
                "model": "/m/minimax-h3",
                "text_encoder": "/m/te.st",
                "dit": "/m/dit.st",
                "vae": "/m/vvae.st",
                "audio_vae": "/m/avae.st",
                "default_size": "1024x576"
            }))
            .is_err(),
            "image-only default_size is rejected on video models"
        );
        for (k, v) in [
            ("variant", json!("t2v")),
            ("steps", json!(0)),
            ("lora_strength", json!(0.0)),
            ("shift_video", json!(-1.0)),
            ("shift_audio", json!(0.0)),
        ] {
            assert!(
                parse(&json!({"models": [{"model": "/m/h3", k: v}]})).is_err(),
                "{k}={v} should be rejected"
            );
        }
        let cfg = parse(&json!({
            "video_dir": "/tmp/videos",
            "models": [{"model": "/m/h3"}]
        }))
        .unwrap();
        assert_eq!(cfg.server.video_dir.as_deref(), Some("/tmp/videos"));
        assert_eq!(
            Server::default().video_folder(Some("/home/user".into())),
            Some(PathBuf::from("/home/user/.eremite/videos"))
        );
    }

    #[test]
    fn a_nemotron_model_defaults_context_and_lookup_and_rejects_other_family_keys() {
        let fit = |entry: Value| -> Result<ModelConfig, String> {
            let mut config = parse(&json!({"models": [entry]}))?;
            let mut model = config.models.remove(0);
            model.fit_nemotron_model()?;
            Ok(model)
        };
        let model = fit(json!({"model": "/m/nemotron", "memory": 5})).unwrap();
        assert_eq!(
            (
                model.engine.ctx,
                model.engine.lookup,
                model.engine.draft,
                model.engine.memory_gb
            ),
            (DEFAULT_NEMOTRON_CONTEXT_TOKENS, 0, 0, 5.0)
        );
        let custom = fit(json!({"model": "/m/nemotron", "ctx": 32768, "idle_unload": 30})).unwrap();
        assert_eq!(custom.engine.ctx, 32_768);
        assert_eq!(custom.idle_unload, Some(30.0));
        for bad in [
            json!({"model": "/m/nemotron", "ced": 512}),
            json!({"model": "/m/nemotron", "experts": "/m/e.gguf"}),
            json!({"model": "/m/nemotron", "fp8_kv": true}),
            json!({"model": "/m/nemotron", "dit": "/m/dit.safetensors"}),
            json!({"model": "/m/nemotron", "audio_vae": "/m/avae.safetensors"}),
        ] {
            assert!(fit(bad).is_err());
        }
    }

    /// Each model family reports its supported draft-head proposal ceiling.
    #[test]
    fn family_max_drafts_matches_model_limits() {
        assert_eq!(max_drafts_for_family(engine::Architecture::DeepSeek), 5);
        assert_eq!(max_drafts_for_family(engine::Architecture::Inkling2), 7);
        assert_eq!(max_drafts_for_family(engine::Architecture::Qwen4), 8);
        assert_eq!(
            max_drafts_for_family(engine::Architecture::NemotronTranscribe),
            8
        );
        assert_eq!(max_drafts_for_family(engine::Architecture::D1), 0);
        assert_eq!(
            max_drafts_for_family(engine::Architecture::MinimaxH3Image),
            0
        );
        assert_eq!(
            max_drafts_for_family(engine::Architecture::MinimaxH3Video),
            0
        );
    }
}
