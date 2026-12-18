//! What the terminal UI reads of a model's status: the parts of the JSON of
//! worker::build_model_status_json that its views show. The memory of the
//! system and of all models is the same in every model's status.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// What a model does, as its status says.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    /// The model loads its weights.
    Loading,
    /// A prompt prefills.
    Prefill,
    /// Requests decode, and no prompt prefills.
    Decode,
    /// An image model denoises or decodes an image.
    Generating,
    /// A yield holds the model: the server yields, has yielded, or resumes.
    #[serde(alias = "yielding", alias = "yielded", alias = "resuming")]
    Held,
    /// No request runs. A phase that the view does not know reads as idle.
    #[default]
    #[serde(other)]
    Idle,
}

/// What a request does.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Activity {
    /// It waits for its prefill.
    #[default]
    Waiting,
    /// Its prompt prefills.
    Prefill,
    /// It decodes its reply.
    Decoding,
    /// It denoises or decodes an image.
    Generating,
}

/// A model's status.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct ModelStatus {
    /// Whether the model's weights are in memory.
    pub loaded: bool,
    /// Why the model's last load failed. None after a load that worked.
    pub load_error: Option<String>,
    /// What the model does.
    pub phase: Phase,
    /// The seconds that the model has been in its phase.
    pub phase_seconds: f64,
    /// The model's requests that run, then those that wait.
    pub requests: Vec<Request>,
    /// The model's sessions, in the order of their tokens.
    pub sessions: Vec<Session>,
    /// The GiB that the state cache counts for this model's states.
    pub state_cache_gib: f64,
    /// The GiB that the model's states may take.
    pub state_cache_limit_gib: f64,
    /// The states saved on the SSD, or None without them.
    pub state_disk: Option<StateDisk>,
    /// The GiB kept available to other programs.
    pub reserve_gib: f64,
    /// The setting of the models' memory limit in GiB, or 0 without one.
    pub memory_gib: f64,
    /// The memory of every model.
    pub model_memory: Vec<ModelMemory>,
    /// The limit of all models' memory now.
    pub model_memory_budget: MemoryBudget,
    /// The counts of the model's ended requests and prefills.
    pub totals: Totals,
    /// Elapsed text generation time. Older servers only report target calls.
    pub timing: Option<Timing>,
    /// Elapsed text generation time across the server, repeated in each status.
    pub server_timing: Option<Timing>,
    /// The number of requests that started with each kind of plan, by the
    /// plan's word.
    pub plans: BTreeMap<String, u64>,
    /// The model's decoding counters since the start.
    pub model_decode: Decode,
    /// The maximum draft-head proposals per pass active on the model, or 0.
    pub drafts: u64,
    /// The configured context-copy lookup depth, or 0 when off.
    pub lookup_depth: u64,
    /// Live cumulative speculative verification counters since the start.
    pub speculation: Speculation,
    /// The engine's other counters and the system's memory.
    pub engine_counters: Counters,
}

/// A request of a model.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Request {
    /// The request's number in the log.
    #[serde(rename = "request")]
    pub id: u64,
    /// What the request does.
    pub status: Activity,
    /// The number of its session. None while it waits.
    pub session: Option<u64>,
    /// Its prompt's tokens.
    pub prompt_tokens: u64,
    /// The prompt's tokens that came from the state cache.
    pub reused_tokens: u64,
    /// Prompt tokens of this request that completed all layers during prefill.
    pub prefilled_tokens: u64,
    /// Wall-clock prefill seconds elapsed when `prefilled_tokens` completed.
    pub prefill_seconds: f64,
    /// The tokens that its reply generated.
    pub generated_tokens: u64,
    /// Seconds since prefill finished for this decoding request.
    pub decode_seconds: Option<f64>,
    /// The images requested by an image request; 0 for text and decision
    /// requests.
    pub images_requested: u64,
    /// The images finished so far for an image request.
    pub generated_images: u64,
    /// The videos requested by a video request; 0 for other requests.
    pub videos_requested: u64,
    /// The videos finished so far for a video request.
    pub generated_videos: u64,
    /// The experts of its latest tokens, the oldest first.
    pub routes: Vec<Route>,
}

impl Request {
    /// Returns this request's completed all-layer prefill throughput in tokens
    /// per second, or None until at least one chunk finishes all layers.
    pub fn prefill_speed(&self) -> Option<f64> {
        (self.prefilled_tokens > 0 && self.prefill_seconds > 0.0)
            .then(|| self.prefilled_tokens as f64 / self.prefill_seconds)
    }
}

/// The experts that one token chose in each layer with routed experts, and
/// where each one was.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Route {
    /// The experts, layer by layer.
    pub experts: Vec<u16>,
    /// Where each expert was: 0 in memory, 1 read ahead, 2 late, 3
    /// substituted, 4 from the SSD.
    pub sources: Vec<u8>,
}

/// A session of a model: a state that the state cache keeps, or a saved state
/// on the SSD that no state in memory holds.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Session {
    /// The session's number in the log.
    #[serde(rename = "session")]
    pub number: u64,
    /// Where its state is.
    pub place: Place,
    /// The tokens whose rows its state holds.
    pub tokens: u64,
    /// The seconds since a request last used it.
    pub idle_seconds: f64,
    /// Whether a request runs in it.
    pub busy: bool,
    /// The bytes of its state: those that the state cache counts, or those
    /// of its files on the SSD.
    pub bytes: u64,
    /// The position of its latest prompt-end snapshot, if it has one.
    pub prompt_end: Option<u64>,
    /// Its snapshots, in position order.
    pub snapshots: Vec<Snapshot>,
    /// The tokens that it shares from position 0 with the next session.
    pub shared_with_next: u64,
}

/// Where a session's state is.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Place {
    /// In memory: a state that the state cache keeps.
    #[default]
    Memory,
    /// On the SSD only: a saved state that no state in memory holds in full.
    Ssd,
    /// A place that this reader does not know.
    #[serde(other)]
    Other,
}

/// A snapshot of a session's state: where a prompt can resume.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Snapshot {
    /// The position whose rows it holds.
    pub position: u64,
    /// Where it was taken.
    pub kind: SnapshotKind,
}

/// Where a snapshot was taken.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotKind {
    /// At a prompt's end, with the logits that its next token comes from.
    PromptEnd,
    /// At a generation's end.
    GenerationEnd,
    /// At a branch point: where a prompt parts from what it shares with a
    /// state, or where a replay starts.
    Branch,
    /// A kind that this reader does not know.
    #[serde(other)]
    Other,
}

/// The states saved on the SSD.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct StateDisk {
    /// Their folder.
    pub dir: String,
    /// The GiB that they take.
    pub gib: f64,
    /// The GiB that they may take.
    pub limit_gib: f64,
}

/// A model's memory, in bytes.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct ModelMemory {
    /// The model's name.
    pub model: String,
    /// Its dense weights.
    pub weights: u64,
    /// Its expert cache.
    pub experts: u64,
    /// Its working buffers.
    pub workspace: u64,
    /// Its states and their snapshots.
    pub states: u64,
}

/// The limit of all models' memory.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct MemoryBudget {
    /// The bytes that the models may take now.
    pub limit: u64,
}

/// Cumulative wall time with simultaneous requests counted once per phase.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct Timing {
    /// Elapsed time through the last finished prefill, excluding full reuse.
    pub prefill_seconds: f64,
    /// Time with at least one reply decoding, including live requests.
    pub decode_seconds: f64,
    /// Time with any prefill or decode in progress, including mixed work only once.
    pub active_seconds: f64,
}

impl Timing {
    /// Returns the time counted between two readings from the same server.
    pub fn since(self, before: Self) -> Self {
        Self {
            prefill_seconds: (self.prefill_seconds - before.prefill_seconds).max(0.0),
            decode_seconds: (self.decode_seconds - before.decode_seconds).max(0.0),
            active_seconds: (self.active_seconds - before.active_seconds).max(0.0),
        }
    }
}

/// The counts of a model's ended requests and prefills.
#[derive(Deserialize, Serialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Totals {
    /// The requests that ended.
    pub requests: u64,
    /// Their prompts' tokens.
    pub prompt_tokens: u64,
    /// The tokens that they generated.
    pub generated_tokens: u64,
    /// Their prompts' tokens that came from the state cache.
    pub reused_tokens: u64,
    /// The prompt tokens that the ended prefills computed.
    pub prefilled_tokens: u64,
    /// The seconds that the ended prefills took.
    pub prefill_seconds: f64,
    /// The images that the ended requests generated.
    pub generated_images: u64,
    /// The seconds that the ended requests spent denoising, decoding and
    /// encoding images.
    pub image_seconds: f64,
    /// The videos that the ended requests generated.
    pub generated_videos: u64,
    /// The seconds that the ended requests spent denoising, VAE decoding and
    /// muxing videos.
    pub video_seconds: f64,
}

/// A model's decoding counters since the start.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Decode {
    /// The rows that decoding computed.
    pub computed_rows: u64,
    /// The seconds of decoding calls.
    pub seconds: f64,
    /// The seconds in which the GPU's main queue was busy with them.
    pub main_queue_gpu_seconds: f64,
    /// The GB of experts that the decoded rows read.
    pub requested_expert_gb: f64,
    /// The seconds that the decoded rows waited for expert reads.
    pub read_wait_seconds: f64,
}

/// A model's live cumulative speculative verification counters since the start.
#[derive(Deserialize, Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(default)]
pub struct Speculation {
    /// Verify passes proposed by the model's draft head.
    pub draft_passes: u64,
    /// Tokens proposed by the model's draft head.
    pub draft_offered: u64,
    /// Tokens accepted from the model's draft head.
    pub draft_accepted: u64,
    /// Verify passes proposed by context-copy lookup.
    pub lookup_passes: u64,
    /// Tokens proposed by context-copy lookup.
    pub lookup_offered: u64,
    /// Tokens accepted from context-copy lookup.
    pub lookup_accepted: u64,
}

impl Speculation {
    /// Completed passes, offered tokens and accepted tokens from the draft head.
    pub fn draft_counts(self) -> (u64, u64, u64) {
        (self.draft_passes, self.draft_offered, self.draft_accepted)
    }

    /// Completed passes, offered tokens and accepted tokens from context lookup.
    pub fn lookup_counts(self) -> (u64, u64, u64) {
        (
            self.lookup_passes,
            self.lookup_offered,
            self.lookup_accepted,
        )
    }

    /// Counts proposals verified between two status readings.
    pub fn since(self, before: Self) -> Self {
        Self {
            draft_passes: self.draft_passes.saturating_sub(before.draft_passes),
            draft_offered: self.draft_offered.saturating_sub(before.draft_offered),
            draft_accepted: self.draft_accepted.saturating_sub(before.draft_accepted),
            lookup_passes: self.lookup_passes.saturating_sub(before.lookup_passes),
            lookup_offered: self.lookup_offered.saturating_sub(before.lookup_offered),
            lookup_accepted: self.lookup_accepted.saturating_sub(before.lookup_accepted),
        }
    }

    /// Records one completed verify pass that offered `offered` candidate
    /// tokens and kept `accepted` of them.
    pub fn record_verify(&mut self, offered: usize, accepted: usize, is_lookup: bool) {
        if offered == 0 {
            return;
        }
        if is_lookup {
            self.lookup_passes += 1;
            self.lookup_offered += offered as u64;
            self.lookup_accepted += accepted as u64;
        } else {
            self.draft_passes += 1;
            self.draft_offered += offered as u64;
            self.draft_accepted += accepted as u64;
        }
    }
}

/// The engine's counters of a model, and the system's memory.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Counters {
    /// The model's layers. It is 0 while the model is not loaded.
    pub layers: u64,
    /// The experts that a decoded row chooses in all layers together. It is
    /// 0 for a model without routed experts.
    pub experts_per_row: u64,
    /// The layers with routed experts.
    pub routed_layers: u64,
    /// The experts of each such layer.
    pub experts_per_layer: u64,
    /// The decoded rows' experts by where each one was: in memory, read
    /// ahead, late, substituted, from the SSD.
    pub decode_expert_sources: [u64; 5],
    /// The prompt rows computed.
    pub prefill_rows: u64,
    /// The bytes of experts that the prompt rows read.
    pub prefill_read_bytes: u64,
    /// Exact expert payload bytes requested by target decode and verification.
    pub decode_read_bytes: Option<u64>,
    /// The running prefill's layer, or 0 without one.
    pub prefill_layer: u64,
    /// The running prefill's rows.
    pub prefill_rows_now: u64,
    /// Images generated since the model opened.
    pub generated_images: u64,
    /// Denoising steps finished since the model opened.
    pub image_steps: u64,
    /// Seconds spent denoising, decoding and encoding images.
    pub image_seconds: f64,
    /// Active image generation stage (0 none, 1 prefill, 2 generating).
    pub image_stage: u64,
    /// Active 1-based denoising step, or 0 outside denoising.
    pub image_step: u64,
    /// Total denoising steps in the active image call, or 0 outside denoising.
    pub image_steps_total: u64,
    /// Videos generated since the model opened.
    pub generated_videos: u64,
    /// Video denoising steps finished since the model opened.
    pub video_steps: u64,
    /// Seconds spent denoising, VAE decoding and muxing videos.
    pub video_seconds: f64,
    /// Active video generation stage (0 none, 1 prefill, 2 generating).
    pub video_stage: u64,
    /// Active 1-based video denoising step, or 0 outside denoising.
    pub video_step: u64,
    /// Total denoising steps in the active video call, or 0 outside denoising.
    pub video_steps_total: u64,
    /// The bytes of experts read since the start, counted as each read ends.
    pub expert_read_bytes: u64,
    /// The bytes of the experts mapped for the GPU.
    pub mapped_expert_bytes: u64,
    /// The system's memory.
    pub memory: SystemMemory,
}

/// The system's memory, in bytes.
#[derive(Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct SystemMemory {
    /// The server's memory footprint.
    pub footprint: u64,
    /// The memory available to the server.
    pub available: u64,
    /// The GPU's memory in use by all programs.
    pub gpu_in_use: u64,
    /// The GPU's memory limit. None before the GPU starts.
    pub gpu_limit: Option<u64>,
    /// The memory installed.
    pub total: u64,
    /// The free memory.
    pub free: u64,
    /// The file cache.
    pub file: u64,
    /// The file cache from before the server started, which the server leaves
    /// to the system: the smallest file cache read since the start. The file
    /// cache above it counts as available.
    pub file_kept: u64,
    /// Bytes held by the platform policy's releasable guard pool.
    pub occupied: u64,
    /// The wired memory.
    pub wired: u64,
    /// The swap in use.
    pub swap_used: u64,
    /// The memory pressure: 1 normal, 2 warn, 4 critical.
    pub pressure: u64,
}

impl ModelStatus {
    /// Returns the tokens that the model's requests generated: the ended
    /// requests' and the running ones'.
    pub fn count_generated_tokens(&self) -> u64 {
        self.totals.generated_tokens
            + self
                .requests
                .iter()
                .map(|request| request.generated_tokens)
                .sum::<u64>()
    }

    /// Returns the prompt rows that completed all layers.
    pub fn count_prompt_rows(&self) -> f64 {
        self.engine_counters.prefill_rows as f64
    }

    /// Returns how many of the model's requests run, and how many wait.
    pub fn count_requests(&self) -> (usize, usize) {
        let waiting = self
            .requests
            .iter()
            .filter(|request| request.status == Activity::Waiting)
            .count();
        (self.requests.len() - waiting, waiting)
    }

    /// Keeps only the sessions whose states are in memory. Each one kept then
    /// shares with the next one kept the fewest tokens that it and the
    /// sessions between them share with their next ones: in the order of
    /// their tokens, that is the prefix that the two share.
    pub fn keep_sessions_in_memory(&mut self) {
        let mut kept: Vec<Session> = Vec::new();
        // The fewest tokens shared with their next ones by the sessions from
        // the last one kept on.
        let mut fewest_shared = 0;
        for session in std::mem::take(&mut self.sessions) {
            if session.place == Place::Memory {
                if let Some(last) = kept.last_mut() {
                    last.shared_with_next = fewest_shared;
                }
                fewest_shared = session.shared_with_next;
                kept.push(session);
            } else {
                fewest_shared = fewest_shared.min(session.shared_with_next);
            }
        }
        if let Some(last) = kept.last_mut() {
            last.shared_with_next = 0;
        }
        self.sessions = kept;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A status in the form that the worker builds: a decoding request and a
    /// waiting one, two sessions, and a prefill at layer 31 of 43.
    const STATUS: &str = r#"{
        "loaded": true, "load_error": null, "phase": "decode", "phase_seconds": 2.5,
        "decoding": 1, "waiting": 1,
        "requests": [
            {"request": 5, "status": "decoding", "session": 5, "prompt_tokens": 23,
             "reused_tokens": 2, "generated_tokens": 516,
             "routes": [{"experts": [3, 200], "sources": [0, 4]}]},
            {"request": 6, "status": "waiting", "session": null, "prompt_tokens": 12000,
             "reused_tokens": 0, "generated_tokens": 0, "routes": []}],
        "sessions": [
            {"session": 2, "tokens": 550, "idle_seconds": 23, "busy": false,
             "bytes": 53687091, "prompt_end": 518, "shared_with_next": 7,
             "snapshots": [{"position": 7, "kind": "branch"},
                           {"position": 518, "kind": "prompt_end"},
                           {"position": 550, "kind": "something new"}]},
            {"session": 5, "tokens": 604, "idle_seconds": 0, "busy": true,
             "bytes": 53687091, "prompt_end": null, "shared_with_next": 0}],
        "state_cache_gib": 0.33, "state_cache_limit_gib": 8.0,
        "state_disk": {"dir": "/home/me/.eremite/states", "states": 0, "gib": 0.0,
                       "limit_gib": 32.0, "loads": 0, "saves": 0, "written_gib": 0.0},
        "reserve_gib": 10.0, "memory_gib": 64.0,
        "model_memory": [{"model": "deepseek-v4.1-flash", "weights": 7730941132,
                          "experts": 47352328192, "workspace": 64424509, "states": 354334801}],
        "model_memory_budget": {"limit": 56264570880, "allocated": 1, "committed": 1, "peak": 1},
        "totals": {"requests": 4, "prompt_tokens": 1938, "generated_tokens": 192,
                   "reused_tokens": 12, "prefilled_tokens": 1926, "prefill_seconds": 24.7},
        "plans": {"cold": 1, "forked": 4},
        "model_decode": {"computed_rows": 708, "seconds": 30.5, "main_queue_gpu_seconds": 20.4,
                         "requested_expert_gb": 201.5, "read_wait_seconds": 8.6},
        "engine_counters": {"layers": 43, "experts_per_row": 240, "routed_layers": 40,
            "experts_per_layer": 384, "decode_expert_sources": [150000, 2000, 3000, 0, 9000],
            "prefill_rows": 1926, "prefill_read_bytes": 291000000000, "prefill_layer": 31,
            "prefill_rows_now": 430, "expert_read_bytes": 492500000000,
            "mapped_expert_bytes": 45742809088,
            "memory": {"footprint": 55942467584, "available": 11489037926,
                       "gpu_in_use": 56693760819, "gpu_limit": 115427033088,
                       "total": 137438953472, "free": 1181116006, "file": 7838315315,
                       "file_kept": 0, "wired": 60880148070, "swap_used": 0, "pressure": 1}},
        "engine_times": {"gpu_busy_seconds": 20.4}
    }"#;

    #[test]
    fn a_status_gives_the_requests_sessions_counters_and_memory() {
        let status: ModelStatus = serde_json::from_str(STATUS).expect("the worker's form");
        assert_eq!(status.phase, Phase::Decode);
        assert_eq!(status.requests[0].status, Activity::Decoding);
        assert_eq!(status.requests[0].routes[0].sources, [0, 4]);
        assert_eq!(status.requests[1].session, None);
        assert_eq!(status.count_requests(), (1, 1));
        assert_eq!(status.count_generated_tokens(), 192 + 516);
        assert_eq!(status.count_prompt_rows(), 1926.0);
        assert_eq!(status.requests[0].prefill_speed(), None);
        assert_eq!(
            Request {
                prefilled_tokens: 16384,
                prefill_seconds: 27.4,
                ..Request::default()
            }
            .prefill_speed(),
            Some(16384.0 / 27.4)
        );
        assert_eq!(status.sessions[0].prompt_end, Some(518));
        let snapshots: Vec<(u64, SnapshotKind)> = status.sessions[0]
            .snapshots
            .iter()
            .map(|snapshot| (snapshot.position, snapshot.kind))
            .collect();
        assert_eq!(
            snapshots,
            [
                (7, SnapshotKind::Branch),
                (518, SnapshotKind::PromptEnd),
                (550, SnapshotKind::Other)
            ]
        );
        assert!(status.sessions[1].snapshots.is_empty());
        assert_eq!(status.sessions[0].place, Place::Memory);
        assert_eq!(status.plans["forked"], 4);
        assert_eq!(status.engine_counters.memory.gpu_limit, Some(115427033088));
        assert_eq!(status.state_disk.map(|disk| disk.limit_gib), Some(32.0));
    }

    /// Keeping the sessions in memory drops those on the SSD only. Each one
    /// kept shares with the next one kept what the two share.
    #[test]
    fn the_sessions_in_memory_keep_the_prefixes_that_they_share() {
        let mut status: ModelStatus = serde_json::from_str(
            r#"{"sessions": [
                {"session": 1, "place": "memory", "shared_with_next": 5},
                {"session": 2, "place": "ssd", "shared_with_next": 3},
                {"session": 3, "place": "memory", "shared_with_next": 7},
                {"session": 4, "place": "ssd", "shared_with_next": 0}]}"#,
        )
        .unwrap();
        status.keep_sessions_in_memory();
        let kept: Vec<(u64, u64)> = status
            .sessions
            .iter()
            .map(|session| (session.number, session.shared_with_next))
            .collect();
        assert_eq!(kept, [(1, 3), (3, 0)]);
    }

    #[test]
    fn missing_parts_and_unknown_phases_take_their_defaults() {
        let status: ModelStatus =
            serde_json::from_str(r#"{"phase": "something new", "requests": []}"#).unwrap();
        assert_eq!(status.phase, Phase::Idle);
        assert_eq!(status.count_prompt_rows(), 0.0);
        for (phase, read) in [
            ("loading", Phase::Loading),
            ("generating", Phase::Generating),
            ("yielded", Phase::Held),
            ("resuming", Phase::Held),
        ] {
            let status: ModelStatus =
                serde_json::from_str(&format!(r#"{{"phase": "{phase}"}}"#)).unwrap();
            assert_eq!(status.phase, read, "{phase}");
        }
    }

    #[test]
    fn count_prompt_rows_ignores_unfinished_partial_layers() {
        let status: ModelStatus = serde_json::from_str(STATUS).expect("the worker's form");
        assert_eq!(status.count_prompt_rows(), 1926.0);
    }
}
